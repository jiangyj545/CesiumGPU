import { GROUND_DEPTH_BIAS_WGSL } from '../scene/groundDepthBias';
import { SHADOW_GROUND_BIAS_WGSL } from '../shadow/shadowGroundBias';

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
 * 地形多纹理披覆（terrain draping）的绑定组 2 参数 UBO 布局（单一来源；
 * 写入方 Globe._writeDrapeParams、着色器 struct DrapeParams 都按它对账）。
 *
 * 一块地形瓦片最多叠 DRAPE_SLOT_COUNT 张「更细的」影像子瓦片（CesiumJS
 * `u_dayTexture0..15` 的 WebGPU 等价物）：槽 0 复用组 1 的 baseColorTexture，
 * 槽 1..DRAPE_TEXTURE_COUNT 在组 2——片元阶段采样纹理合计 16 = WebGPU 默认
 * 上限 `maxSampledTexturesPerShaderStage`，不申请额外设备限制。
 *
 * struct 只用 vec4 成员：uniform 里 vec2 的对齐随浏览器版本漂移（见上文
 * CameraUniforms 注释），全 vec4 则两种规则下布局相同。
 */
export const DRAPE_SLOT_COUNT = 16;
/** 组 2 里的纹理数（槽 1..15；槽 0 = 组 1 的 baseColorTexture）。 */
export const DRAPE_TEXTURE_COUNT = 15;
/** DrapeParams 各成员的字节偏移：rect @0、grid @16、slots @32（16 × vec4）。 */
export const DRAPE_PARAMS_OFFSETS = { rect: 0, grid: 16, slots: 32 } as const;
/** DrapeParams UBO 大小：(1 + 1 + 16) × 16 B = 288 B。 */
export const DRAPE_PARAMS_UBO_SIZE = 288;

/**
 * `GBUFFER_SHADER` 与 `GBUFFER_PBR_SHADER` 共用的三段文本（提取后 `GBUFFER_SHADER` 的
 * 渲染结果逐字节不变）：`CameraUniforms` / `ModelUniforms` 必须与 `tests/shadow/shadowShader.spec.ts`
 * 逐字对账的段落完全一致（组 1 才能共享模型 bind group）；顶点裁剪主体（三条 RTC 裁剪分支 +
 * 地表深度偏置）两条顶点入口 `vs_main` / `vs_pbr` 逐字共用。
 */
const CAMERA_UNIFORMS_WGSL = /* wgsl */`// 336B 相机 UBO — 布局单一来源：src/renderer/CameraUniforms.ts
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
`;

const MODEL_UNIFORMS_WGSL = /* wgsl */`struct ModelUniforms {
  modelMatrix  : mat4x4<f32>,
  normalMatrix : mat4x4<f32>,  // upper-left 3x3 of inverse-transpose model matrix
  originHi     : vec4<f32>,    // @128 RTC: 几何中心高位（真 WGS84 归一化），w=flag(1=RTC)
  originLo     : vec4<f32>,    // @144 RTC: 中心低位；顶点 attribute = 相对中心偏移
}
`;

const GBUFFER_VS_CLIP_WGSL = /* wgsl */`  let worldPos4  = model.modelMatrix * vec4<f32>(in.position, 1.0);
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
  // 只动裁剪 z，屏幕位置与 worldPosition 不变。同时把本顶点的偏置量带出去（裁剪 w 不受偏置影响，
  // 放在施加偏置之前取）；开关关闭时 varying 恒 0（片元端 δ ≤ 0 → 位置纹理 w 写 1.0）。
  out.groundBiasDelta = select(0.0, groundDepthBiasStdWgsl(out.clipPosition.w, camera.nearFar.x, camera.nearFar.y), model.originLo.w > 0.5);
  out.clipPosition = groundDepthBiasClip(out.clipPosition, camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);
`;

/**
 * G-Buffer shader for opaque objects (Earth surface) — legacy 五入口。
 * Outputs: albedo, normal (encoded), world position to G-Buffer render targets.
 * （PBR 材质入口 vs_pbr / fs_pbr 在独立模块 {@link GBUFFER_PBR_SHADER}：本串逐字节
 * 不变，旧管线与钉旧文本的测试零回归。）
 */
export const GBUFFER_SHADER = /* wgsl */`
// ── Uniforms ──────────────────────────────────────────────────────────────────

${CAMERA_UNIFORMS_WGSL}
${MODEL_UNIFORMS_WGSL}
@group(0) @binding(0) var<uniform> camera : CameraUniforms;
@group(1) @binding(0) var<uniform> model  : ModelUniforms;
@group(1) @binding(1) var baseColorTexture : texture_2d<f32>;
@group(1) @binding(2) var baseColorSampler : sampler;

// ── 地形多纹理披覆（仅地形管线声明并绑定组 2；其它管线不声明、不绑定）────────
// 顶点 UV = 地形瓦片矩形相对的 mercator 归一化坐标（[0,1]²，与影像层级无关），
// 片元按参数 UBO 把它换算成「绑定层级 L 的瓦片单位」，落在哪个子瓦片格就采哪个
// 槽位；槽位所绑纹理是子瓦片自己的（own，子矩形 = [0,1]²）或某级祖先的（子矩形
// = 其中的 1/2^ancestorLevels 子块）。只用 vec4 成员——uniform 里 vec2 的对齐随
// 浏览器版本漂移（见 CameraUniforms 注释），全 vec4 则两种规则下布局相同。
// 布局单一来源：DRAPE_PARAMS_OFFSETS（TS）/ Globe._writeDrapeParams（写入方）。
struct DrapeParams {
  rect  : vec4<f32>,             // @0   地形矩形在 L 级「瓦片单位」下的 (u0, v0, u1, v1)，相对整数基点 base
  grid  : vec4<f32>,             // @16  (nx, ny, baseX, baseY)：子瓦片列数 / 行数 / 基点
  slots : array<vec4<f32>, 16>,  // @32  每槽 (originU, originV, size, valid)：所绑纹理原点(相对 base)、边长(2^祖先层数)、是否真纹理
}

@group(2) @binding(0) var drapeTex1 : texture_2d<f32>;
@group(2) @binding(1) var drapeTex2 : texture_2d<f32>;
@group(2) @binding(2) var drapeTex3 : texture_2d<f32>;
@group(2) @binding(3) var drapeTex4 : texture_2d<f32>;
@group(2) @binding(4) var drapeTex5 : texture_2d<f32>;
@group(2) @binding(5) var drapeTex6 : texture_2d<f32>;
@group(2) @binding(6) var drapeTex7 : texture_2d<f32>;
@group(2) @binding(7) var drapeTex8 : texture_2d<f32>;
@group(2) @binding(8) var drapeTex9 : texture_2d<f32>;
@group(2) @binding(9) var drapeTex10 : texture_2d<f32>;
@group(2) @binding(10) var drapeTex11 : texture_2d<f32>;
@group(2) @binding(11) var drapeTex12 : texture_2d<f32>;
@group(2) @binding(12) var drapeTex13 : texture_2d<f32>;
@group(2) @binding(13) var drapeTex14 : texture_2d<f32>;
@group(2) @binding(14) var drapeTex15 : texture_2d<f32>;
@group(2) @binding(15) var<uniform> drape : DrapeParams;

${GROUND_DEPTH_BIAS_WGSL}
${SHADOW_GROUND_BIAS_WGSL}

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
  // 本顶点施加的地表深度偏置量（深度单位；没偏置 = 0）。**必须 @interpolate(linear)**（屏幕线性，
  // 不做透视校正）：片元深度 = 屏幕线性插值的 depth − 屏幕线性插值的 δ，片元实际施加的偏置量就是
  // Σλ·δ——阴影接收端据此闭式精确反解（第③波第 3 轮末版）。透视校正会把近顶点的 δ 放大。
  @location(3) @interpolate(linear) groundBiasDelta : f32,
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
${GBUFFER_VS_CLIP_WGSL}  return out;
}

// ── G-Buffer Fragment Output ───────────────────────────────────────────────────
// Target 0: albedo       (rgba8unorm)
// Target 1: normal       (rgba16float) — world-space normal in [−1,1]
// Target 2: worldPos     (rgba32float) — world-space position（xyz）
//   w 通道 = 本片元实际施加的地表深度偏置量 δ 的编码（第③波第 3 轮末版）：没偏置 1.0；偏置像素
//   0.5 + min(δ·8, 0.37) ∈ (0.5, 0.87]（δ 来自 @interpolate(linear) 的 varying，见 VertexOutput；缩放 8 让
//   远场下限 4·ULP 的编码恰好精确，见 src/shadow/shadowGroundBias.ts）；
//   背景（没画到）的 w 是纹理清空值 0。**五个片元入口都写 gbufGroundBiasW(in.groundBiasDelta)**
//   ——漏一个，那种图元上的影子就整体错位约 1.5 m。按 0.5 分「有几何 / 背景」的消费者（光照 pass 的
//   worldPos4.w < 0.5、WeatherFx 的 wp.w > 0.5、VideoProjection 的 wp.w < 0.5）语义不变（偏置像素 ≥ 0.50006）。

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
  out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));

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
  out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));

  return out;
}

// ── 地形多纹理披覆片段入口（地形管线专用，绑定组 2）──────────────────────────
// 与 fs_globe 同顶点阶段、同 G-Buffer 目标、同输出约定：多纹理采样后的 albedo +
// 法线 RT w = 地表标记 + worldPos——光照 pass 的地表特例对地形照常生效。
// 槽位采样一律 textureSampleGrad（显式梯度）：它允许出现在按片元分支的 switch
// 里（textureSample 的隐式导数要求 uniform control flow）。梯度由片元入口在无
// 条件流里从「连续的地形相对 UV」求出、再按槽位缩放传入——子瓦片边界两侧导数
// 连续，不出 mip 接缝；各向异性过滤照常生效。采样器沿用组 1 的 baseColorSampler。
fn drapeSampleSlot(i: i32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
  switch (i) {
    case 0:  { return textureSampleGrad(baseColorTexture, baseColorSampler, uv, dx, dy); }
    case 1:  { return textureSampleGrad(drapeTex1, baseColorSampler, uv, dx, dy); }
    case 2:  { return textureSampleGrad(drapeTex2, baseColorSampler, uv, dx, dy); }
    case 3:  { return textureSampleGrad(drapeTex3, baseColorSampler, uv, dx, dy); }
    case 4:  { return textureSampleGrad(drapeTex4, baseColorSampler, uv, dx, dy); }
    case 5:  { return textureSampleGrad(drapeTex5, baseColorSampler, uv, dx, dy); }
    case 6:  { return textureSampleGrad(drapeTex6, baseColorSampler, uv, dx, dy); }
    case 7:  { return textureSampleGrad(drapeTex7, baseColorSampler, uv, dx, dy); }
    case 8:  { return textureSampleGrad(drapeTex8, baseColorSampler, uv, dx, dy); }
    case 9:  { return textureSampleGrad(drapeTex9, baseColorSampler, uv, dx, dy); }
    case 10: { return textureSampleGrad(drapeTex10, baseColorSampler, uv, dx, dy); }
    case 11: { return textureSampleGrad(drapeTex11, baseColorSampler, uv, dx, dy); }
    case 12: { return textureSampleGrad(drapeTex12, baseColorSampler, uv, dx, dy); }
    case 13: { return textureSampleGrad(drapeTex13, baseColorSampler, uv, dx, dy); }
    case 14: { return textureSampleGrad(drapeTex14, baseColorSampler, uv, dx, dy); }
    case 15: { return textureSampleGrad(drapeTex15, baseColorSampler, uv, dx, dy); }
    // idx 已按网格钳在 [0, nx·ny)，default 不可达；兜底回槽 0（绝不返回白色闪块）
    default: { return textureSampleGrad(baseColorTexture, baseColorSampler, uv, dx, dy); }
  }
}

// 子瓦片边界内缩半纹素（256 纹素瓦片）：双线性 + clamp-to-edge 会在每张纹理
// 边缘重复边缘纹素，内缩后边界两侧各采到自己纹理的最后一行 / 列，不被邻块渗色。
const DRAPE_HALF_TEXEL: f32 = 0.001953125; // = 0.5 / 256

fn drapeColor(uv: vec2<f32>, du: vec2<f32>, dv: vec2<f32>) -> vec4<f32> {
  let ext = drape.rect.zw - drape.rect.xy;
  let tu = drape.rect.xy + uv * ext;                       // L 级瓦片单位（相对 base）
  let nx = max(i32(drape.grid.x), 1);
  let ny = max(i32(drape.grid.y), 1);
  let ix = clamp(i32(floor(tu.x)), 0, nx - 1);
  let iy = clamp(i32(floor(tu.y)), 0, ny - 1);
  let idx = ix + iy * nx;
  let s = drape.slots[u32(idx)];
  // 该子瓦片格在所绑纹理内的子矩形（own = [0,1]²；祖先 = 其中的 1/size 子块），内缩半纹素
  let cell0 = vec2<f32>(f32(ix), f32(iy));
  let sub0 = (cell0 - s.xy) / s.z;
  let sub1 = (cell0 + vec2<f32>(1.0) - s.xy) / s.z;
  let inset = vec2<f32>(DRAPE_HALF_TEXEL);
  let loc = clamp((tu - s.xy) / s.z, sub0 + inset, sub1 - inset);
  // 兜底槽（valid = 0）绑的是 1×1 纹理：任意 uv 采到的都是同一个土色，无需特判
  return drapeSampleSlot(idx, loc, du * ext / s.z, dv * ext / s.z);
}

@fragment
fn fs_terrain(in: VertexOutput) -> GBufferOutput {
  var out: GBufferOutput;
  // dpdx / dpdy 在无条件流里求值（uniform control flow），结果传给按片元分支的采样
  let du = dpdx(in.uv);
  let dv = dpdy(in.uv);

  out.albedo   = drapeColor(in.uv, du, dv);
  out.normal   = vec4<f32>(normalize(in.worldNormal), ${GLOBE_SURFACE_MARKER});
  out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));

  return out;
}

// 无光照变体（enableLighting = false 时地形走它）：与 fs_unlit 同约定——零法线 =
// unlit 标记，光照 pass 原样输出反照率。
@fragment
fn fs_terrain_unlit(in: VertexOutput) -> GBufferOutput {
  var out: GBufferOutput;
  let du = dpdx(in.uv);
  let dv = dpdy(in.uv);

  out.albedo   = drapeColor(in.uv, du, dv);
  out.normal   = vec4<f32>(vec3<f32>(0.0), 0.0);  // zero normal = unlit marker
  out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));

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
  out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));

  return out;
}
`;

/** Fragment entry point for the globe-surface G-Buffer pipeline variant. */
export const GBUFFER_GLOBE_ENTRY_POINT = 'fs_globe';

/** Fragment entry point for the unlit G-Buffer pipeline variant. */
export const GBUFFER_UNLIT_ENTRY_POINT = 'fs_unlit';

/** 地形多纹理披覆管线的片段入口（有光照变体：输出与 fs_globe 完全一致，含地表标记）。 */
export const GBUFFER_TERRAIN_ENTRY_POINT = 'fs_terrain';

/** 地形多纹理披覆管线的片段入口（无光照变体：零法线标记，与 fs_unlit 同约定）。 */
export const GBUFFER_TERRAIN_UNLIT_ENTRY_POINT = 'fs_terrain_unlit';

// ── PBR 材质 G-Buffer 管线（材质与色彩 PBR 改造 W1 · T3）──────────────────────────
//
// 独立模块 `GBUFFER_PBR_SHADER`（不往 GBUFFER_SHADER 里加入口）：GBUFFER_SHADER 逐字节不变，
// 钉其文本的测试（shadowGroundBias 的 @vertex / 片元入口计数、groundDepthBias 的调用点数）
// 零回归。组 0 / 组 1 与 legacy 同布局（相机 UBO / 模型 UBO + baseColor 贴图 + 采样器），
// PBR 材质落在组 2：PbrMaterial UBO（64 B 全 vec4）+ 四张可选贴图（缺省绑 1×1 占位，flags
// 位跳过采样），采样器复用组 1。片元阶段采样纹理 5 张、绑定组 3 个。

/** PBR 材质参数 UBO（组 2 binding 0）大小：4 × vec4 = 64 B。 */
export const PBR_MATERIAL_UBO_SIZE = 64;
/** PbrMaterial 各成员字节偏移：baseColorFactor @0 / params0 @16 / emissiveFactor @32 / params1 @48。 */
export const PBR_MATERIAL_OFFSETS = Object.freeze({
  baseColorFactor: 0,
  params0: 16,
  emissiveFactor: 32,
  params1: 48,
});
/** 组 2（PbrMaterial）绑定号：UBO 0、metallicRoughness 1、normal 2、occlusion 3、emissive 4。 */
export const PBR_MATERIAL_GROUP2_BINDINGS = Object.freeze({
  materialUbo: 0,
  metallicRoughnessTexture: 1,
  normalTexture: 2,
  occlusionTexture: 3,
  emissiveTexture: 4,
});
/** `PbrMaterial.params1.y` 的位标志（f32 存整数位域）：有 metallicRoughness 贴图。 */
export const PBR_FLAG_MR_TEXTURE = 1;
/** 位标志：有法线贴图。 */
export const PBR_FLAG_NORMAL_TEXTURE = 2;
/** 位标志：有遮蔽贴图。 */
export const PBR_FLAG_OCCLUSION_TEXTURE = 4;
/** 位标志：有自发光贴图。 */
export const PBR_FLAG_EMISSIVE_TEXTURE = 8;
/** 位标志：alphaMode = MASK（alpha < alphaCutoff 裁掉）。 */
export const PBR_FLAG_ALPHA_MASK = 16;
/** material 通道 A 分量的着色模型 id（÷255 存入 rgba8unorm）：0 = legacy Blinn-Phong、1 = PBR。 */
export const GBUFFER_PBR_SHADING_MODEL_ID = 1;

/** PBR 顶点入口（vs_pbr：带切线顶点槽 1，输入含 @location(3)）。 */
export const GBUFFER_PBR_VERTEX_ENTRY_POINT = 'vs_pbr';

/**
 * PBR 无切线顶点入口（`PbrPipelineNoTangents` 变体）：输入**不含** `@location(3)`——
 * WebGPU 管线校验要求入口点静态用到的每个顶点输入 location 都在 VertexState 的
 * buffers 里提供（缺 location 不是零填充，而是 `CreateRenderPipeline` 报错
 * "Vertex attribute slot 3 used in vs_pbr is not present in the VertexState"）。所以
 * 无切线管线必须配一个只声明 location 0/1/2 的顶点入口；worldTangent 写占位 (0,0,0,1)。
 * 模块内导出（供 Primitive.buildPbrPipelines 引用），不进 `src/index.ts` barrel。
 */
export const GBUFFER_PBR_NO_TANGENT_VERTEX_ENTRY_POINT = 'vs_pbr_notangent';

/** PBR 片元入口（fs_pbr）。 */
export const GBUFFER_PBR_ENTRY_POINT = 'fs_pbr';

/**
 * PBR 材质 G-Buffer 模块（`Model.fromGltfAsync({ shadingModel: 'pbr' })` 的子图元走它）。
 * 两个顶点入口：`vs_pbr`（顶点槽 0 = [position, normal, uv] + 槽 1 切线 float32x4 @location(3)）
 * 与 `vs_pbr_notangent`（只用槽 0，不含 @location(3)；无切线管线 `PbrPipelineNoTangents` 用）；
 * 两条共用同一段裁剪主体 `GBUFFER_VS_CLIP_WGSL`（与 vs_main 逐字相同）。
 * 输出 5 个颜色目标：albedo（sRGB 编码的线性基色）/ normal（扰动后世界法线，w = 1）/
 * worldPos（同 legacy，w = 偏置编码）/ material（metallic, roughness, ao, id÷255）/
 * emissive（sRGB 编码自发光，A = 0）。双面由管线 cullMode 'none' + 本入口的
 * `@builtin(front_facing)` 翻转 N / T 实现。
 */
export const GBUFFER_PBR_SHADER = /* wgsl */`
// ── Uniforms（与 GBUFFER_SHADER 逐字相同：组 0 / 组 1 共享 bind group）──────────

${CAMERA_UNIFORMS_WGSL}
${MODEL_UNIFORMS_WGSL}
@group(0) @binding(0) var<uniform> camera : CameraUniforms;
@group(1) @binding(0) var<uniform> model  : ModelUniforms;
@group(1) @binding(1) var baseColorTexture : texture_2d<f32>;
@group(1) @binding(2) var baseColorSampler : sampler;

// ── PBR 材质参数（组 2）：布局单一来源 PBR_MATERIAL_OFFSETS / PBR_MATERIAL_UBO_SIZE ──
// 只用 vec4 成员——uniform 里 vec2 的对齐随浏览器版本漂移（见 CameraUniforms 注释）。
struct PbrMaterial {
  baseColorFactor : vec4<f32>,   // @0   线性 RGBA（glTF baseColorFactor）
  params0         : vec4<f32>,   // @16  (metallicFactor, roughnessFactor, occlusionStrength, normalScale)
  emissiveFactor  : vec4<f32>,   // @32  线性 RGB（w 未用）
  params1         : vec4<f32>,   // @48  (alphaCutoff, flags, 0, 0)
}

@group(2) @binding(0) var<uniform> pbrMaterial : PbrMaterial;
@group(2) @binding(1) var pbrMetallicRoughnessTexture : texture_2d<f32>;
@group(2) @binding(2) var pbrNormalTexture : texture_2d<f32>;
@group(2) @binding(3) var pbrOcclusionTexture : texture_2d<f32>;
@group(2) @binding(4) var pbrEmissiveTexture : texture_2d<f32>;

// params1.y 的位标志
const PBR_FLAG_MR_TEXTURE: u32 = 1u;
const PBR_FLAG_NORMAL_TEXTURE: u32 = 2u;
const PBR_FLAG_OCCLUSION_TEXTURE: u32 = 4u;
const PBR_FLAG_EMISSIVE_TEXTURE: u32 = 8u;
const PBR_FLAG_ALPHA_MASK: u32 = 16u;
const PBR_SHADING_MODEL_ID: f32 = 1.0;

${GROUND_DEPTH_BIAS_WGSL}
${SHADOW_GROUND_BIAS_WGSL}

// ── Vertex I/O ────────────────────────────────────────────────────────────────

struct PbrVertexInput {
  @location(0) position : vec3<f32>,
  @location(1) normal   : vec3<f32>,
  @location(2) uv       : vec2<f32>,
  @location(3) tangent  : vec4<f32>,   // xyz = 切线（沿 +U），w = sign(N × T · B)
}

// 无切线管线变体的输入：只有 location 0/1/2（绝不能有 @location(3)——管线 VertexState
// 只声明槽 0，入口用到未提供的 location 会被 WebGPU 校验拒绝）。
struct PbrVertexInputNoTangent {
  @location(0) position : vec3<f32>,
  @location(1) normal   : vec3<f32>,
  @location(2) uv       : vec2<f32>,
}

struct PbrVertexOutput {
  @builtin(position) clipPosition : vec4<f32>,
  @location(0) worldPosition      : vec3<f32>,
  @location(1) worldNormal        : vec3<f32>,
  @location(2) uv                 : vec2<f32>,
  @location(3) @interpolate(linear) groundBiasDelta : f32,
  @location(4) worldTangent       : vec4<f32>,   // xyz = 世界切线，w = 手性
}

// 裁剪主体与 vs_main 逐字相同（矩阵 RTC / origin RTC / 世界坐标三条分支 + 地表深度偏置）。
@vertex
fn vs_pbr(in: PbrVertexInput) -> PbrVertexOutput {
  var out: PbrVertexOutput;
${GBUFFER_VS_CLIP_WGSL}  out.worldTangent = vec4<f32>((model.normalMatrix * vec4<f32>(in.tangent.xyz, 0.0)).xyz, in.tangent.w);
  return out;
}

// 无切线顶点入口（PbrPipelineNoTangents 变体）：裁剪 / 输出与 vs_pbr 同构，worldTangent 写
// 占位 (0, 0, 0, 1)。该变体只给不携带切线的 PBR 图元用（GltfLoader / Model 保证有 normalTexture
// 才传 tangents）；即使 flags 意外带法线贴图，fs_pbr 的 TBN 退化回退（别名轴）也会兜底。
@vertex
fn vs_pbr_notangent(in: PbrVertexInputNoTangent) -> PbrVertexOutput {
  var out: PbrVertexOutput;
${GBUFFER_VS_CLIP_WGSL}  out.worldTangent = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}

// ── PBR 片元输出（5 个颜色目标）───────────────────────────────────────────────
// Target 0/1/2 与 legacy 同约定；3 = material（R metallic / G roughness / B ao /
// A shadingModel ÷ 255）；4 = emissive（sRGB 编码自发光，A = 0）。
struct PbrGBufferOutput {
  @location(0) albedo   : vec4<f32>,
  @location(1) normal   : vec4<f32>,
  @location(2) worldPos : vec4<f32>,
  @location(3) material : vec4<f32>,
  @location(4) emissive : vec4<f32>,
}

// 色彩域（与 src/math/ColorSpace.ts 同式；精确 sRGB EOTF / OETF）
fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
  let cl = max(c, vec3<f32>(0.0));
  let lo = cl * 12.92;
  let hi = 1.055 * pow(cl, vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, cl <= vec3<f32>(0.0031308));
}

@fragment
fn fs_pbr(in: PbrVertexOutput, @builtin(front_facing) frontFacing: bool) -> PbrGBufferOutput {
  var out: PbrGBufferOutput;
  let flags = u32(pbrMaterial.params1.y);

  // 基色：贴图（sRGB 编码数据）→ 线性 × 因子；albedo RT 回写 sRGB 编码（光照端解码）。
  let baseTexel = textureSample(baseColorTexture, baseColorSampler, in.uv);
  let baseLinear = srgbToLinear(baseTexel.rgb) * pbrMaterial.baseColorFactor.rgb;
  let baseAlpha = baseTexel.a * pbrMaterial.baseColorFactor.a;

  // metallicRoughness（glTF ORM 约定：B = metallic、G = roughness；线性数据）
  var mr = pbrMaterial.params0.xy;
  if ((flags & PBR_FLAG_MR_TEXTURE) != 0u) {
    mr = mr * textureSample(pbrMetallicRoughnessTexture, baseColorSampler, in.uv).bg;
  }
  mr = clamp(mr, vec2<f32>(0.0), vec2<f32>(1.0));

  // 遮蔽：ao = mix(1, tex.r, occlusionStrength)
  var ao = 1.0;
  if ((flags & PBR_FLAG_OCCLUSION_TEXTURE) != 0u) {
    ao = mix(1.0, textureSample(pbrOcclusionTexture, baseColorSampler, in.uv).r, clamp(pbrMaterial.params0.z, 0.0, 1.0));
  }

  // 世界法线 / 切线：双面管线的背面片元翻转 N 与 T（B = cross(N, T)·w 随之保持）
  var nWorld = normalize(in.worldNormal);
  var tWorld = in.worldTangent.xyz;
  if (!frontFacing) {
    nWorld = -nWorld;
    tWorld = -tWorld;
  }

  // TBN（glTF 规范）：T = normalize(T − N·(N·T))，B = cross(N, T)·w。退化（无切线属性 /
  // 与法线平行）回退确定性别名轴——与 src/math/TangentSpace.ts 同规则：N 不近 ±y 时
  // cross(N, ŷ)，否则 cross(N, x̂)。
  let tOrtho = tWorld - nWorld * dot(nWorld, tWorld);
  let tLen = length(tOrtho);
  var tangent = vec3<f32>(0.0);
  var handedness = 1.0;
  if (tLen > 1e-6) {
    tangent = tOrtho / tLen;
    handedness = select(-1.0, 1.0, in.worldTangent.w >= 0.0);
  } else {
    let aliasAxis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(nWorld.y) < 0.9);
    tangent = normalize(cross(nWorld, aliasAxis));
  }
  let bitangent = cross(nWorld, tangent) * handedness;

  // 法线贴图：切线空间 [0,1] → [−1,1]，xy 乘 normalScale，经 TBN 变换回世界
  var normal = nWorld;
  if ((flags & PBR_FLAG_NORMAL_TEXTURE) != 0u) {
    let nTex = textureSample(pbrNormalTexture, baseColorSampler, in.uv).xyz * 2.0 - vec3<f32>(1.0);
    let nScale = pbrMaterial.params0.w;
    let nLocal = normalize(nTex * vec3<f32>(nScale, nScale, 1.0));
    normal = normalize(tangent * nLocal.x + bitangent * nLocal.y + nWorld * nLocal.z);
  }

  // 自发光：glTF 语义 emissive = emissiveFactor × (emissiveTexture ?? 1)——初值 1（只有因子、
  // 没有贴图的材质照样发光；初值 0 会让这类材质自发光恒 0），有贴图时覆盖为采样值（sRGB 编码 → 线性）
  var emissiveLinear = vec3<f32>(1.0);
  if ((flags & PBR_FLAG_EMISSIVE_TEXTURE) != 0u) {
    emissiveLinear = srgbToLinear(textureSample(pbrEmissiveTexture, baseColorSampler, in.uv).rgb);
  }
  emissiveLinear = emissiveLinear * pbrMaterial.emissiveFactor.rgb;

  // alphaMode = MASK：alpha < cutoff 的片元裁掉（留在不透明通道、写深度）。放在全部
  // textureSample（隐式导数）之后——导数内建只在无条件流里用。
  if ((flags & PBR_FLAG_ALPHA_MASK) != 0u) {
    if (baseAlpha < pbrMaterial.params1.x) {
      discard;
    }
  }

  out.albedo   = vec4<f32>(linearToSrgb(baseLinear), baseAlpha);
  out.normal   = vec4<f32>(normal, 1.0);
  out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));
  out.material = vec4<f32>(mr.x, mr.y, ao, PBR_SHADING_MODEL_ID / 255.0);
  out.emissive = vec4<f32>(linearToSrgb(emissiveLinear), 0.0);

  return out;
}
`;

export default GBUFFER_SHADER;
