import { GROUND_DEPTH_BIAS_WGSL } from '../scene/groundDepthBias';

/**
 * 地球表面标记：`fs_globe` 片段入口写进法线 RT 的 w 通道（rgba16float）。
 * 约定（光照 pass LightingShader 据此分路）：1.0 = lit 图元（fs_main）、
 * 0.5 = 地球表面（本入口）、0.0 + 零向量 = unlit（fs_unlit）。
 */
export const GLOBE_SURFACE_MARKER = 0.5;

/**
 * 光照 pass 区分「地球表面」与「lit 图元」的法线 w 阈值——介于地表标记 0.5
 * 与 lit 的 1.0 之间。单一来源：LightingShader 的地表分支插值本常量。
 */
export const GLOBE_MARKER_THRESHOLD = 0.75;

/**
 * G-Buffer shader for opaque objects (Earth surface).
 * Outputs: albedo, normal (encoded), world position to G-Buffer render targets.
 */
export const GBUFFER_SHADER = /* wgsl */`
// ── Uniforms ──────────────────────────────────────────────────────────────────

// 336B 相机 UBO — 布局单一来源：src/renderer/CameraUniforms.ts
// nearFar 必须显式 @align(16)：WGSL 对 uniform 存储 vec2 的对齐规则随浏览器
// 版本漂移（本机 Chrome 157.0.8103.80 实测按 8B 自然对齐，此前版本 16B）。
// 不钉住则 nearFar 落到 @216，RTC 尾段（viewRotProj/camHi/camLo）整体前移
// 16B 读到错位数据——flag=1/2 RTC 图元（Model、带 origin 图元）裁剪坐标全错、
// 整片消失（2026-11-24 真机回读实锤）。viewportSize 紧随 vec4，两种规则下
// 都在 @208，无需钉。
// 2026-11-27 起 flag=0 世界坐标图元（影像 / 地形瓦片、实体线面）的裁剪同样走
// 尾段——三条裁剪路径全读它，相机缓冲（Scene / PickPass）必须写全尾段。
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B) world-space camera position (w = unused)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>,          // @224 (8B) x = near, y = far
  viewRotProj     : mat4x4<f32>,   // @240 (64B) RTC: proj·viewRot（view 平移置零）
  camHi           : vec4<f32>,     // @304 (16B) RTC: 相机位置 double-single 高位
  camLo           : vec4<f32>,     // @320 (16B) RTC: 低位
}

struct ModelUniforms {
  modelMatrix  : mat4x4<f32>,
  normalMatrix : mat4x4<f32>,  // upper-left 3x3 of inverse-transpose model matrix
  originHi     : vec4<f32>,    // @128 RTC: 几何中心高位（真 WGS84 归一化），w=flag(1=RTC)
  originLo     : vec4<f32>,    // @144 RTC: 中心低位；顶点 attribute = 相对中心偏移
}

@group(0) @binding(0) var<uniform> camera : CameraUniforms;
@group(1) @binding(0) var<uniform> model  : ModelUniforms;
@group(1) @binding(1) var baseColorTexture : texture_2d<f32>;
@group(1) @binding(2) var baseColorSampler : sampler;

${GROUND_DEPTH_BIAS_WGSL}

// ── Vertex I/O ────────────────────────────────────────────────────────────────

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) normal   : vec3<f32>,
  @location(2) uv       : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) clipPosition : vec4<f32>,
  @location(0) worldPosition      : vec3<f32>,
  @location(1) worldNormal        : vec3<f32>,
  @location(2) uv                 : vec2<f32>,
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  let worldPos4  = model.modelMatrix * vec4<f32>(in.position, 1.0);
  let worldNorm4 = model.normalMatrix * vec4<f32>(in.normal, 0.0);

  out.worldPosition = worldPos4.xyz;
  out.worldNormal   = normalize(worldNorm4.xyz);
  out.uv            = in.uv;
  if (model.originHi.w > 1.5) {
    // 矩阵 RTC（flag=2，须在 flag=1 分支之前——2.0 数值上 > 0.5）：
    // 小尺度模型 @ ECEF 归一化世界的 f32 抵消根治路径。顶点 attribute =
    // 模型局部坐标（幅度 ~1e-9-7.5e-7 × 模型单位），模型矩阵平移列已
    // hi/lo 拆分在 originHi/Lo 槽位。全部中间量保持小量级 → f32 无损：
    //   local        = 3×3(modelMatrix)·local  ~1e-9-7.5e-7
    //   originLo     = t − fround(t)：矩阵带 f64 精确平移旁车时 |lo| 至多 ½ ULP
    //                  ≈ 3e-8（0.19 m）；没有旁车时恒 0（原点钉在 f32 格点上）
    //   hi − camHi   ~6e-6（Sterbenz：同量级 f32 相减精确）
    //   camLo        ~6e-8
    // 相对量交给 viewRotProj（f64 CPU 预乘、平移列置零）→ 深度不再携带
    // ULP(1.0)≈0.76m 的顶点量化网格。worldPos 供光照（±0.38m 精度足够）。
    let p3 = vec3<f32>(in.position);
    let m3 = model.modelMatrix;
    let local = vec3<f32>(
      m3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,
      m3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,
      m3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);
    let pRelEye = local + model.originLo.xyz
                + (model.originHi.xyz - camera.camHi.xyz)
                - camera.camLo.xyz;
    out.worldPosition = model.originHi.xyz + model.originLo.xyz + local;
    out.clipPosition  = camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
  } else if (model.originHi.w > 0.5) {
    // RTC（相对相机渲染，encoded camera）：顶点 attribute = 相对几何中心的
    // 偏移（幅度小 → f32 量化亚毫米）。hi/lo 差值经 Sterbenz 精确相减，
    // δ 相互抵消 → 相对相机坐标 f32 无损；深度不再携带 ±0.38m 顶点量化。
    let dHi = model.originHi.xyz - camera.camHi.xyz;
    let dLo = model.originLo.xyz - camera.camLo.xyz;
    let pRelEye = in.position + dHi + dLo;
    out.worldPosition = model.originHi.xyz + in.position;  // worldPos RT（光照用）
    out.clipPosition  = camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
  } else {
    // 世界坐标图元的相机相对精度路径：worldPos 与 camHi 同量级，f32 相减精确（Sterbenz），
    // 再减低位、乘去掉平移的投影矩阵——不再有「约 1 的大数相乘相消」带来的米级深度噪声。
    let pRelEye = worldPos4.xyz - camera.camHi.xyz - camera.camLo.xyz;
    out.clipPosition  = camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
  }
  // 地表图元深度偏置（开关 = model.originLo.w > 0.5）：三条裁剪路径之后统一施加——
  // 只动裁剪 z，屏幕位置与 worldPosition 不变。
  out.clipPosition = groundDepthBiasClip(out.clipPosition, camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);
  return out;
}

// ── G-Buffer Fragment Output ───────────────────────────────────────────────────
// Target 0: albedo       (rgba8unorm)
// Target 1: normal       (rgba16float) — world-space normal in [−1,1]
// Target 2: worldPos     (rgba32float) — world-space position

struct GBufferOutput {
  @location(0) albedo   : vec4<f32>,
  @location(1) normal   : vec4<f32>,
  @location(2) worldPos : vec4<f32>,
}

@fragment
fn fs_main(in: VertexOutput) -> GBufferOutput {
  var out: GBufferOutput;

  // Sample base color texture
  let texColor = textureSample(baseColorTexture, baseColorSampler, in.uv);

  out.albedo   = texColor;
  out.normal   = vec4<f32>(normalize(in.worldNormal), 1.0);
  out.worldPos = vec4<f32>(in.worldPosition, 1.0);

  return out;
}

// ── 地球表面片段入口（影像 / 地形瓦片、底座椭球、极地填充专用管线）──────────
// 与 fs_main 同顶点阶段、同 G-Buffer 目标，仅在法线 RT 的 w 通道写地表标记
// （1.0 = lit、${GLOBE_SURFACE_MARKER} = 地表、0.0 + 零向量 = unlit）。
// 光照 pass 把地表像素与模型同口径走光照循环 / 雾，只有三处地表特例：无镜面
// （gGlobeSpecScale = 0）+ 循环后总系数下限 ≥ 反照率×0.3 + LDR 尾段跳过
// Reinhard/gamma——影像纹理是 sRGB 显示色数据，管线全程按显示色搬运，
// 正对光的平地画面 ≈ 反照率原样（±10% 曝光校准，见 LightingShader 的地表特例）。
@fragment
fn fs_globe(in: VertexOutput) -> GBufferOutput {
  var out: GBufferOutput;

  let texColor = textureSample(baseColorTexture, baseColorSampler, in.uv);

  out.albedo   = texColor;
  out.normal   = vec4<f32>(normalize(in.worldNormal), ${GLOBE_SURFACE_MARKER});
  out.worldPos = vec4<f32>(in.worldPosition, 1.0);

  return out;
}

// ── Unlit fragment entry (effect/emissive geometry, T3.1) ─────────────────────
// Same vertex stage, same G-Buffer targets as fs_main, but writes a
// zero-length normal as the "unlit" marker.  The lighting pass detects
// dot(N,N) < 0.5 and outputs raw albedo (no shading / haze / tonemap),
// so the primitive renders pure emissive colour.
@fragment
fn fs_unlit(in: VertexOutput) -> GBufferOutput {
  var out: GBufferOutput;

  let texColor = textureSample(baseColorTexture, baseColorSampler, in.uv);

  out.albedo   = texColor;
  out.normal   = vec4<f32>(vec3<f32>(0.0), 0.0);  // zero normal = unlit marker
  out.worldPos = vec4<f32>(in.worldPosition, 1.0);

  return out;
}
`;

/** Fragment entry point for the globe-surface G-Buffer pipeline variant. */
export const GBUFFER_GLOBE_ENTRY_POINT = 'fs_globe';

/** Fragment entry point for the unlit G-Buffer pipeline variant. */
export const GBUFFER_UNLIT_ENTRY_POINT = 'fs_unlit';

export default GBUFFER_SHADER;
