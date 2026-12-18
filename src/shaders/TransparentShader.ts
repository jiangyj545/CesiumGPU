import { GROUND_DEPTH_BIAS_WGSL } from '../scene/groundDepthBias';

/**
 * Transparent object rendering using Weighted Blended Order-Independent Transparency (WBOIT).
 *
 * Pass 1 (Accumulation): transparent objects write weighted color + alpha.
 * Pass 2 (Composite): blend accumulated result with opaque scene.
 *
 * Reference: McGuire & Bavoil (2013) "Weighted Blended Order-Independent Transparency"
 */

// ── Accumulation Pass ─────────────────────────────────────────────────────────
export const TRANSPARENT_ACCUMULATION_SHADER = /* wgsl */`
// 336B 相机 UBO — 布局单一来源：src/renderer/CameraUniforms.ts
// nearFar 必须显式 @align(16)：WGSL 对 uniform 存储 vec2 的对齐规则随浏览器
// 版本漂移（本机 Chrome 157.0.8103.80 实测按 8B 自然对齐，此前版本 16B）。
// 尾部三个成员（viewRotProj / camHi / camLo）与 GBufferShader 逐字相同；尾段的
// 起点被钉在 nearFar @224、mat4x4 对齐 16 → viewRotProj 恒在 @240，两种对齐
// 规则下偏移相同（不钉 nearFar 则尾段整体前移 16B 读到错位数据）。
// 本管线的世界坐标图元裁剪走相机相对精度路径，读的正是这段尾段：相机缓冲由
// TransparentPass.updateCamera 写全（尾段为 0 = 裁剪坐标全 0，半透明图元整片消失）。
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>,          // @224 (8B) x = near, y = far
  viewRotProj     : mat4x4<f32>,   // @240 (64B) RTC: proj·viewRot（view 平移置零）
  camHi           : vec4<f32>,     // @304 (16B) RTC: 相机位置 double-single 高位
  camLo           : vec4<f32>,     // @320 (16B) RTC: 低位
}

// 模型 UBO（192B）：尾段两个 vec4 与 GBufferShader / PickShader 同款声明（CPU 侧
// 一直在写）。originHi.w 是 RTC 标志（0 = 世界坐标图元 / 1 = origin RTC：顶点为相对
// 几何中心的偏移 / 2 = 矩阵 RTC：顶点为模型局部坐标、平移列拆在 originHi/Lo）；三条
// 裁剪路径与 GBufferShader.vs_main 逐式相同（2026-12-06 起分派 flag=1/2——此前本管线
// 不分派，带 origin 的半透明图元把「相对中心的偏移」当成世界坐标去投影，落到地心
// 附近 → 0 像素且零报错）。originLo.w 另作地表深度偏置开关。
struct ModelUniforms {
  modelMatrix  : mat4x4<f32>,
  normalMatrix : mat4x4<f32>,
  originHi     : vec4<f32>,    // @128 RTC: 几何中心高位，w=flag(1=origin RTC, 2=矩阵 RTC)
  originLo     : vec4<f32>,    // @144 RTC: 中心低位；顶点 = 相对中心偏移（flag=1）/ 矩阵平移低位（flag=2）
}

struct MaterialUniforms {
  baseColor         : vec4<f32>,   // RGBA; alpha < 1 means transparent
  roughness         : f32,
  metallic          : f32,
  // >0: screen-space ribbon half width in device pixels (polyline mode —
  // position = centreline, normal = unit side vector, uv.y = edge sign).
  // 0: ordinary world-space mesh.
  screenHalfWidthPx : f32,
  _pad1             : f32,
}

@group(0) @binding(0) var<uniform> camera   : CameraUniforms;
@group(1) @binding(0) var<uniform> model    : ModelUniforms;
@group(1) @binding(1) var<uniform> material : MaterialUniforms;

// 场景光（2026-12-07，TransparentPass 第 3 组）：场景首盏方向光（太阳）的传播方向，归一化 ECEF，
// = DirectionalLight.direction，与不透明通道 LightingShader 的 lights[0] 同源（Scene.render 每帧下发）。
// 此前 lit 半透明图元的光向写死为 (0.5, 1.0, 0.3)、与场景太阳无关：同一模型在地球不同位置明暗差
// 5 倍，页面用 CelestialClock 调太阳时间时半透明部分不跟着变。w ≤ 0.5 = 未提供 → 回退旧固定光向
//（其它 TransparentPass 使用方 / 测试桩逐像素不变）。
struct SceneLightUniforms {
  direction : vec4<f32>,   // xyz = 光传播方向（从光源指向被照物），w = 1 已提供 / 0 未提供
}
@group(2) @binding(0) var<uniform> sceneLight : SceneLightUniforms;

// 半透明 lit 图元的光向（指向光源）：场景光取反；未提供 / 退化向量回退固定光向 (0.5, 1.0, 0.3)。
fn transparentLightDir() -> vec3<f32> {
  let d = sceneLight.direction.xyz;
  if (sceneLight.direction.w > 0.5 && dot(d, d) > 1e-12) {
    return normalize(-d);
  }
  return normalize(vec3<f32>(0.5, 1.0, 0.3));
}

${GROUND_DEPTH_BIAS_WGSL}
struct VSIn {
  @location(0) position : vec3<f32>,
  @location(1) normal   : vec3<f32>,
  @location(2) uv       : vec2<f32>,
}

struct VSOut {
  @builtin(position) clipPos     : vec4<f32>,
  @location(0)       worldPos    : vec3<f32>,
  @location(1)       worldNormal : vec3<f32>,
  @location(2)       uv          : vec2<f32>,
}

@vertex
fn vs_main(in: VSIn) -> VSOut {
  var out: VSOut;
  let worldPos4 = model.modelMatrix * vec4<f32>(in.position, 1.0);
  let worldN4   = model.normalMatrix * vec4<f32>(in.normal, 0.0);
  var worldPos  = worldPos4.xyz;
  var clip      : vec4<f32>;

  if (model.originHi.w > 1.5) {
    // 矩阵 RTC（flag=2，须在 flag=1 分支之前——2.0 数值上 > 0.5）：顶点 = 模型局部坐标，
    // 线性部分在 modelMatrix 3×3，平移列拆在 originHi/Lo。与 GBufferShader.vs_main 的
    // flag=2 分支逐式相同。
    let m3    = model.modelMatrix;
    let p3    = in.position;
    let local = vec3<f32>(
      m3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,
      m3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,
      m3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);
    let pRelEye = local + model.originLo.xyz + (model.originHi.xyz - camera.camHi.xyz) - camera.camLo.xyz;
    worldPos = model.originHi.xyz + model.originLo.xyz + local;
    clip     = camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
  } else if (model.originHi.w > 0.5) {
    // origin RTC（flag=1）：顶点 = 相对几何中心的偏移（幅度小 → f32 量化亚毫米）；
    // hi/lo 差值经 Sterbenz 精确相减。与 GBufferShader.vs_main 的 flag=1 分支逐式相同。
    let dHi = model.originHi.xyz - camera.camHi.xyz;
    let dLo = model.originLo.xyz - camera.camLo.xyz;
    let pRelEye = in.position + dHi + dLo;
    worldPos = model.originHi.xyz + model.originLo.xyz + in.position;
    clip     = camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
  } else {
    // 世界坐标图元的相机相对精度路径：worldPos 与 camHi 同量级，f32 相减精确（Sterbenz），
    // 再减低位、乘去掉平移的投影矩阵——不再有「约 1 的大数相乘相消」带来的米级深度噪声。
    // 与 GBufferShader.vs_main 的 flag=0 分支同式：本管线拿这份裁剪深度去和 G-Buffer
    // 深度（主相机缓冲算的）做 depthCompare 'less'，两侧同一把尺子，贴地图元的
    // 深度偏置才真正够用。
    let pRelEye = worldPos4.xyz - camera.camHi.xyz - camera.camLo.xyz;
    clip = camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
  }
  out.worldPos    = worldPos;
  out.worldNormal = normalize(worldN4.xyz);
  out.uv          = in.uv;

  if (material.screenHalfWidthPx > 0.0) {
    // Screen-space constant pixel width (CesiumJS polyline semantics —
    // same technique as FlowArrowShader): project the side vector to
    // device pixels (perspective-correct — divide by this vertex's w),
    // normalise, scale to the uniform half width and offset the clip
    // position. The ribbon stays "width" px thick at ANY camera distance.
    let side     = normalize(worldN4.xyz);
    // 方向向量 w = 0：view 的平移列不参与，viewRotProj 与 viewProjMatrix 等价——
    // 与上面的 clip 用同一份矩阵。
    let sideClip = (camera.viewRotProj * vec4<f32>(side, 0.0)).xy;
    let w        = max(clip.w, 1e-6);
    let halfVp   = camera.viewportSize * 0.5;
    let dirPx    = sideClip / w * halfVp;
    let dirLen   = max(length(dirPx), 1e-6);
    let offPx    = dirPx / dirLen * material.screenHalfWidthPx;
    let sgn      = in.uv.y * 2.0 - 1.0;
    out.clipPos  = vec4<f32>(clip.xy + sgn * offPx / halfVp * w, clip.z, clip.w);
  } else {
    out.clipPos  = clip;
  }
  // 地表图元深度偏置（开关 = model.originLo.w > 0.5）：加在**最终**裁剪坐标上——
  // 屏幕空间宽度分支已在视图空间展开到恒定像素宽度，偏置只动 z，线宽 / 位置不变。
  out.clipPos = groundDepthBiasClip(out.clipPos, camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);
  return out;
}

// WBOIT accumulation outputs
// - accum (rgba16float): weighted sum of (color * alpha * weight)
// - reveal (r8unorm):    product of (1 - alpha), i.e. background visibility
struct FSOut {
  @location(0) accum  : vec4<f32>,
  @location(1) reveal : f32,
}

fn wboitWeight(depth: f32, alpha: f32) -> f32 {
  // McGuire & Bavoil weight function
  let z = depth;
  return alpha * max(1e-2, min(3e3, 10.0 / (1e-5 + pow(z / 5.0, 2.0) + pow(z / 200.0, 6.0))));
}

@fragment
fn fs_accum(in: VSOut) -> FSOut {
  var out: FSOut;

  let alpha     = material.baseColor.a;
  let color     = material.baseColor.rgb;

  // Screen-space ribbons (polylines) render unlit like CesiumJS Color
  // materials — their normal slot carries the side vector, not a shading
  // normal. Ordinary meshes keep the diffuse term.
  let L       = transparentLightDir();   // 场景首盏方向光（2026-12-07 起不再是写死的固定光向）
  let NdotL   = max(dot(normalize(in.worldNormal), L), 0.0) * 0.8 + 0.2;
  let litColor = select(color, color * NdotL, material.screenHalfWidthPx <= 0.0);

  // Depth used for weight (0 = near, 1 = far in clip space)
  let depth  = in.clipPos.z / in.clipPos.w;
  let weight = wboitWeight(depth, alpha);

  out.accum  = vec4<f32>(litColor * alpha * weight, alpha * weight);
  out.reveal = alpha;

  return out;
}

// 压顶混合入口（2026-12-07，Primitive.blendOnTop）：这类半透明图元**不进 WBOIT 加权平均**，
// TransparentPass 在半透明合成之后用普通 alpha 混合（src-alpha / one-minus-src-alpha）把它们画在
// 全部 WBOIT 层之上（见 TransparentPass._executeBlendOnTop）。
// 为什么需要：WBOIT 的合成是「按 α²·f(z) 加权求平均」（fs_accum 的 accum = c·α·weight，而 weight 本身
// 已含 α）——同深度的两层各按 α² 占比混色。一条 α = 0.95 的矢量线压在 α = 0.5 的面填充上，
// 合成色 = (0.5²·填充色 + 0.95²·线色) / (0.5² + 0.95²)，线色里掺了约 22% 的填充色
//（119 页河流线 (52,157,246) 被混成 (95,163,212)，真机实测 (93–97,162–165,210–214)，
// 肉眼即「被填充盖住」）；
// 线只比面高 1.5 m，权重函数 w(z) 在这个深度差上分不出先后，没法靠权重修。
// 颜色规则与 fs_accum 逐式相同（屏幕空间 ribbon 原色、普通网格乘场景首盏方向光的 Lambert），只是输出
// 普通 rgba 片元（α = material.baseColor.a），混合状态由管线决定。
@fragment
fn fs_blend(in: VSOut) -> @location(0) vec4<f32> {
  let alpha     = material.baseColor.a;
  let color     = material.baseColor.rgb;

  let L       = transparentLightDir();   // 场景首盏方向光（2026-12-07 起不再是写死的固定光向）
  let NdotL   = max(dot(normalize(in.worldNormal), L), 0.0) * 0.8 + 0.2;
  let litColor = select(color, color * NdotL, material.screenHalfWidthPx <= 0.0);

  return vec4<f32>(litColor, alpha);
}

// 压顶混合的 unlit 入口（Primitive.unlit === true 且 blendOnTop）：原色输出，不读法线 / 光向
//（与下面的 fs_accum_unlit 同一契约）。
@fragment
fn fs_blend_unlit(in: VSOut) -> @location(0) vec4<f32> {
  return material.baseColor;
}

// unlit 累积入口（2026-12-06，F 清单包 A）：Primitive.unlit === true 的半透明图元走
// TransparentPass 的 unlit 累积管线（同顶点阶段、同输出结构、同混合状态，只有片段入口不同）。
// 契约与不透明通道的 unlit 一致——「原色输出、不做任何明暗」。
// 根因（基线真机实测，122 页贴地细四边形）：fs_accum 对所有普通网格无条件乘一个
// Lambert 项，当时光向 L 是写死在 ECEF 世界系里的常量 (0.5, 1.0, 0.3)、与场景太阳无关
//（2026-12-07 起改读场景首盏方向光，见 transparentLightDir），且完全
// 无视 Primitive.unlit——武汉正俯视的贴地图元（法线 = 径向）系数 = 0.7255，线色
// (159, 208, 255) 被画成 (115, 151, 185)、半透明填充的有效混合色同样只剩 72.55%（「白色
// 50%」实际是 184.5 而不是 255）。片元一个没丢（透明 / 不透明两条路径像素集合逐点相同），
// 但暗 27% 的细线在亮影像上肉眼与像素分类器都判成「没画」。本入口不读法线、不读光向。
@fragment
fn fs_accum_unlit(in: VSOut) -> FSOut {
  var out: FSOut;

  let alpha  = material.baseColor.a;
  let color  = material.baseColor.rgb;

  let depth  = in.clipPos.z / in.clipPos.w;
  let weight = wboitWeight(depth, alpha);

  out.accum  = vec4<f32>(color * alpha * weight, alpha * weight);
  out.reveal = alpha;

  return out;
}
`;

/**
 * 线性输出版本（统一线性 HDR，设计 §2 / T6）：`TransparentPass.setOutputLinear(true)` 时
 * 累积 / 压顶管线改用这份 WGSL。四个片元入口在输出前做 `pow(max(c, 0), 2.2)`：
 *   - `fs_accum` / `fs_accum_unlit`：加权累积色转线性（累积 RT 是 rgba16float，线性加权更正确；
 *     合成 pass 的 avgColor 随之是线性值，再以 src-alpha 混到线性场景 RT 上）；
 *   - `fs_blend` / `fs_blend_unlit`：压顶直写场景色的颜色同样转线性（alpha 不变）。
 * 由 {@link TRANSPARENT_ACCUMULATION_SHADER} 经锚点精确替换派生——基础文本逐字节不变，
 * LDR / `toneMapping:'none'` 路径用原文本（显示域直写，零回归）。锚点漂移直接抛错。
 */
function injectLinearTransparent(src: string): string {
  const replaceOnce = (anchor: string, replacement: string): void => {
    const first = src.indexOf(anchor);
    if (first < 0) throw new Error(`TransparentShader: linear anchor not found: ${anchor}`);
    if (src.indexOf(anchor, first + anchor.length) >= 0) {
      throw new Error(`TransparentShader: linear anchor is not unique: ${anchor}`);
    }
    src = src.slice(0, first) + replacement + src.slice(first + anchor.length);
  };

  // fs_accum 与 fs_blend 共用的 litColor 语句：两处都追加线性化变量
  const litAnchor = 'let litColor = select(color, color * NdotL, material.screenHalfWidthPx <= 0.0);';
  const litCount = src.split(litAnchor).length - 1;
  if (litCount !== 2) {
    throw new Error(`TransparentShader: linear lit anchor expected twice, found ${litCount}`);
  }
  src = src.split(litAnchor).join(
    `${litAnchor}\n  let linearColor = pow(max(litColor, vec3<f32>(0.0)), vec3<f32>(2.2));`
  );

  replaceOnce(
    'out.accum  = vec4<f32>(litColor * alpha * weight, alpha * weight);',
    'out.accum  = vec4<f32>(linearColor * alpha * weight, alpha * weight);',
  );
  replaceOnce(
    'return vec4<f32>(litColor, alpha);',
    'return vec4<f32>(linearColor, alpha);',
  );
  replaceOnce(
    'out.accum  = vec4<f32>(color * alpha * weight, alpha * weight);',
    'out.accum  = vec4<f32>(pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2)) * alpha * weight, alpha * weight);',
  );
  replaceOnce(
    'return material.baseColor;',
    'return vec4<f32>(pow(max(material.baseColor.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), material.baseColor.a);',
  );
  return src;
}

/**
 * 线性输出累积着色器（HDR 路径专用；LDR 用 {@link TRANSPARENT_ACCUMULATION_SHADER} 原文）。
 */
export const TRANSPARENT_ACCUMULATION_SHADER_LINEAR = injectLinearTransparent(TRANSPARENT_ACCUMULATION_SHADER);

// ── Composite Pass ────────────────────────────────────────────────────────────
export const TRANSPARENT_COMPOSITE_SHADER = /* wgsl */`
@group(0) @binding(0) var accumTexture  : texture_2d<f32>;
@group(0) @binding(1) var revealTexture : texture_2d<f32>;
@group(0) @binding(2) var gSampler      : sampler;

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0)       uv  : vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: VSOut;
  out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  out.uv  = uvs[vid];
  return out;
}

@fragment
fn fs_composite(in: VSOut) -> @location(0) vec4<f32> {
  let accum  = textureSample(accumTexture,  gSampler, in.uv);
  let reveal = textureSample(revealTexture, gSampler, in.uv).r;

  // Background visibility = 1 - accumulated alpha products
  let backgroundVisibility = 1.0 - reveal;

  // Average colour of all transparent layers
  let avgColor = accum.rgb / max(accum.a, 1e-5);

  // Blend: transparent layers on top of already-composited opaque scene
  return vec4<f32>(avgColor, backgroundVisibility);
}
`;

/** lit 累积片段入口（普通网格乘场景首盏方向光的 Lambert、屏幕空间 ribbon 原色）。 */
export const TRANSPARENT_ACCUMULATION_ENTRY_POINT = 'fs_accum';

/**
 * unlit 累积片段入口（`Primitive.unlit === true` 的半透明图元）：原色输出，与不透明通道的
 * unlit 契约一致。TransparentPass 按图元的 `unlit` 选管线（见 TRANSPARENT_UNLIT_ENTRY_POINT
 * 的消费处 `_accumPipelineFor`）。
 */
export const TRANSPARENT_UNLIT_ENTRY_POINT = 'fs_accum_unlit';

/**
 * 压顶混合（`Primitive.blendOnTop === true` 的半透明图元）的片段入口：输出普通 rgba 片元，由
 * TransparentPass 在 WBOIT 合成**之后**用普通 alpha 混合绘制（见 {@link TRANSPARENT_BLEND_UNLIT_ENTRY_POINT}
 * 的 unlit 变体）。颜色规则与 {@link TRANSPARENT_ACCUMULATION_ENTRY_POINT} 逐式相同。
 */
export const TRANSPARENT_BLEND_ENTRY_POINT = 'fs_blend';

/** 压顶混合的 unlit 片段入口（`Primitive.unlit === true` 且 `blendOnTop`）：原色输出。 */
export const TRANSPARENT_BLEND_UNLIT_ENTRY_POINT = 'fs_blend_unlit';

export default TRANSPARENT_ACCUMULATION_SHADER;
