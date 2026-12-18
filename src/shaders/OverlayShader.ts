/**
 * OverlayShader - Screen-space billboards (entity points and text labels).
 *
 * Vertices are pre-projected on the CPU (world position → NDC → pixels) and
 * expressed in pixel coordinates; the vertex stage only converts pixels back
 * to NDC.  Occlusion is resolved in the fragment stage by loading the G-Buffer
 * depth (standard projection depth, 0..1) and discarding when the opaque scene
 * is closer than the billboard.  When TAA jitter is active the G-Buffer is
 * jitter-rendered, so the depth lookup is shifted by -j (params.yz) with a
 * 2×2 bilinear tap; with j = (0,0) it reduces bit-exactly to the pixel lookup.
 *
 * Vertex layout (36 bytes / vertex, one quad = 6 vertices):
 *   loc 0 - position : vec2<f32>  pixel coordinates (top-left origin)
 *   loc 1 - uv       : vec2<f32>  quad-space 0..1
 *   loc 2 - color    : vec4<f32>  tint colour (straight alpha)
 *   loc 3 - depth    : f32        projected clip z/w of the anchor position
 */
export const OVERLAY_SHADER = /* wgsl */ `
// Layout (uniform address space — every member offset must be a multiple of 16,
// so scalars are packed into vec4 fields rather than trailing loose f32s):
//   viewProj @0  (64 B)  unused on CPU-projected quads, kept for layout parity
//   viewport @64 (8 B)   canvas size in pixels
//   params   @80 (16 B)  x = depthBias (occlusion bias, normalised depth)
//                        y / z = 本帧 TAA 抖动 (jx, jy)，像素、y 向下；(0,0) = 未抖动
//   struct size 96 B — must match OverlayPass._cameraUBO size.
struct OverlayCamera {
  viewProj  : mat4x4<f32>,   // offset 0
  viewport  : vec2<f32>,     // offset 64
  params    : vec4<f32>,     // offset 80 (x = depthBias, yz = TAA jitter px)
};

@group(0) @binding(0) var<uniform> camera : OverlayCamera;
@group(1) @binding(0) var gbufDepth : texture_2d<f32>;
@group(1) @binding(1) var labelTex  : texture_2d<f32>;
@group(1) @binding(2) var labelSamp : sampler;

struct VSOut {
  @builtin(position) position : vec4<f32>,
  @location(0) uv             : vec2<f32>,
  @location(1) color          : vec4<f32>,
  @location(2) anchorDepth    : f32,
};

@vertex
fn vs_main(
  @location(0) pixelPos : vec2<f32>,
  @location(1) uv       : vec2<f32>,
  @location(2) color    : vec4<f32>,
  @location(3) depth    : f32,
) -> VSOut {
  var out : VSOut;
  let ndc = vec2<f32>(
    pixelPos.x / camera.viewport.x * 2.0 - 1.0,
    1.0 - pixelPos.y / camera.viewport.y * 2.0
  );
  // Constant z across the quad: billboards are depth-tested (against the
  // G-Buffer) as a flat disc at the anchor depth, not per-fragment geometry.
  out.position     = vec4<f32>(ndc, depth, 1.0);
  out.uv           = uv;
  out.color        = color;
  out.anchorDepth  = depth;
  return out;
}

/**
 * G-Buffer depth at the overlay pixel's un-jittered content position.
 *
 * 标注画在 TAA resolve 之后、按未抖动投影定位到像素 p；但 G-Buffer 是抖动渲染的：
 * 像素 i 中心存的是未抖动位置 i + 0.5 + j 的内容（j = 本帧抖动，像素、y 向下）。
 * 因此「未抖动连续坐标 u = fragCoord.xy」处的内容深度 = G-Buffer 在 u − j 处的双线性
 * 采样。texel 序号坐标 = u − j − 0.5 = fragCoord.xy − 0.5 − j；对 floor / frac 做 2×2
 * 加权，j = (0,0) 时 frac = 0、权重为 (1,0,0,0)，与旧实现「textureLoad(p)」逐位相同
 *（TAA 关 / 非时域帧必须走这条）。
 */
fn sampleSceneDepth(fragCoord : vec4<f32>) -> f32 {
  let hi = vec2<i32>(camera.viewport) - vec2<i32>(1);
  let lo = vec2<i32>(0);
  let g = fragCoord.xy - camera.params.yz - vec2<f32>(0.5);
  let i0 = vec2<i32>(floor(g));
  let f = g - floor(g);
  let d00 = textureLoad(gbufDepth, clamp(i0, lo, hi), 0).r;
  let d10 = textureLoad(gbufDepth, clamp(i0 + vec2<i32>(1, 0), lo, hi), 0).r;
  let d01 = textureLoad(gbufDepth, clamp(i0 + vec2<i32>(0, 1), lo, hi), 0).r;
  let d11 = textureLoad(gbufDepth, clamp(i0 + vec2<i32>(1, 1), lo, hi), 0).r;
  return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

/**
 * Load the G-Buffer depth at this pixel; true when the opaque scene is
 * closer than the billboard anchor (billboard is occluded).
 */
fn isOccluded(fragCoord : vec4<f32>, anchorDepth : f32) -> bool {
  let sceneDepth = sampleSceneDepth(fragCoord);
  return sceneDepth < anchorDepth - camera.params.x;
}

@fragment
fn fs_point(@builtin(position) fragCoord : vec4<f32>,
            @location(0) uv : vec2<f32>,
            @location(1) color : vec4<f32>,
            @location(2) anchorDepth : f32) -> @location(0) vec4<f32> {
  if (isOccluded(fragCoord, anchorDepth)) {
    discard;
  }

  // Round point: uv is quad-space 0..1, centre at 0.5.
  let d = distance(uv, vec2<f32>(0.5, 0.5)) * 2.0;
  let alpha = 1.0 - smoothstep(0.9, 1.0, d);
  if (alpha <= 0.004) {
    discard;
  }
  return vec4<f32>(color.rgb, color.a * alpha);
}

@fragment
fn fs_label(@builtin(position) fragCoord : vec4<f32>,
            @location(0) uv : vec2<f32>,
            @location(1) color : vec4<f32>,
            @location(2) anchorDepth : f32) -> @location(0) vec4<f32> {
  if (isOccluded(fragCoord, anchorDepth)) {
    discard;
  }

  // Text is baked white on transparent; tint with the entity fill colour.
  let texel = textureSample(labelTex, labelSamp, uv);
  let alpha = texel.a * color.a;
  if (alpha <= 0.004) {
    discard;
  }
  return vec4<f32>(color.rgb * texel.rgb, alpha);
}
`;

/** OverlayCamera 成员的字节偏移（与上方 WGSL struct 一致）。 */
export const OVERLAY_CAMERA_OFFSETS = { viewProj: 0, viewport: 64, params: 80 } as const;

/** OverlayCamera 的 uniform struct 大小；= OverlayPass 相机 UBO 的 createBuffer 大小。 */
export const OVERLAY_CAMERA_UBO_SIZE = 96;

/**
 * 线性输出版本（统一线性 HDR，设计 §2 / T6）：`OverlayPass.setOutputLinear(true)` 时使用。
 * `fs_point` / `fs_label` 在写线性场景 RT 前把标注色 `pow(max(c, 0), 2.2)`（alpha 不变）。
 * 由 {@link OVERLAY_SHADER} 经锚点精确替换派生——基础文本逐字节不变（LDR 零回归），锚点漂移抛错。
 */
function injectLinearOverlay(src: string): string {
  const replaceOnce = (anchor: string, replacement: string): void => {
    const first = src.indexOf(anchor);
    if (first < 0) throw new Error(`OverlayShader: linear anchor not found: ${anchor}`);
    if (src.indexOf(anchor, first + anchor.length) >= 0) {
      throw new Error(`OverlayShader: linear anchor is not unique: ${anchor}`);
    }
    src = src.slice(0, first) + replacement + src.slice(first + anchor.length);
  };
  replaceOnce(
    'return vec4<f32>(color.rgb, color.a * alpha);',
    'return vec4<f32>(pow(max(color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), color.a * alpha);',
  );
  replaceOnce(
    'return vec4<f32>(color.rgb * texel.rgb, alpha);',
    'return vec4<f32>(pow(max(color.rgb * texel.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), alpha);',
  );
  return src;
}

/** 线性输出标注着色器（HDR 路径专用；LDR 用 {@link OVERLAY_SHADER} 原文）。 */
export const OVERLAY_SHADER_LINEAR = injectLinearOverlay(OVERLAY_SHADER);

export default OVERLAY_SHADER;
