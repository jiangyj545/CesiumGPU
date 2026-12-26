/**
 * LightningBoltShader — 闪电本体（天气 W6 · 波 D 轨 B）的屏幕朝向条带 WGSL。
 *
 * 几何：CPU（`LightningBolt.ts` 的 `generateLightningBolt`，WGSL 无递归）生成主闪 + 一级分支 + 二级分支的
 * 3D 折线（落点局部 ENU 米）；`buildLightningBoltInstances(geometry, basis)` 用真东北天基把它旋到**世界 ECEF 轴**的米偏移
 * （`east·pE + north·pN + up·pU`，相对落点），每段 × {核心细亮线, 外发光带} = 2 个实例，随实例缓冲上传：
 *   [0..2] aPos（段起点世界轴米偏移） [3..5] bPos（段终点世界轴米偏移） [6] widthPx（条带半宽，像素）
 *   [7] gain（该段亮度：分支能量 × 沿枝衰减） [8..10] rgb（线性色） [11] falloff（横截面高斯指数）
 * 顶点：两端点取相机相对偏移 `aPos − camRel`（米；世界 ECEF 轴，两者同系），先 ÷ {@link LIGHTNING_BOLT_EARTH_SCALE_M}
 * 换成归一化 ECEF 偏移，再以相机相对投影 `viewProjRel`（viewProj 平移列换成投影矩阵自己的第 4 列 col3(P)，与 Weather 锚定路径同式）
 * 投到裁剪空间 —— ① 输入必须是**世界 ECEF 轴**下的相对米向量（真机教训一：顶点与 camRel 都留在 ENU 轴而矩阵是世界轴 →
 * 闪电整体投到视锥外不可见）；② 输入必须换算到**归一化 ECEF 单位**（真机教训二：col3 常量 B 是归一化单位，直接喂米会让
 * z_ndc = (A·z_m + B)/(−z_m) ≈ far/(far−near) = 1.000025 > 1 → 整条被远平面裁掉，只见闪白不见折线）→ 夹到近平面 →
 * 像素空间求段方向与垂线 → 按 widthPx 偏移（NDC 偏移 = 像素偏移 × 2 / 视口）→ 屏幕朝向条带。
 * 深度保持段上透视正确插值（z / w 取 baseClip 原值）→ 与只读 G-Buffer 深度附件同为 depth32float 同一尺度，
 * 硬件逐片元深度测试（less，不写深度）直接完成地形遮挡（被山体挡住的段被丢弃）。
 * 片元：高斯剖面 exp(−falloff·across²) 软边；加色混合（one / one）写入线性 HDR 目标；
 * 亮度 = 颜色 × gain × flashLevel（`bolt.camRel.w`）。
 *
 * 不声明 `taaLayer`（= 默认 `'post'` 层）：瞬时闪光不进 TAA 历史，避免拖尾残影（REPORT §3b）。
 * WGSL 硬规矩：uniform 结构只用 mat4x4 / vec4 成员；无递归；无三元（用 select）；无保留字；无数组。
 */

/** 闪电条带 UBO 大小（字节）：viewProjRel mat4x4 @0（64 B）+ camRel vec4 @64 + viewport vec4 @80。 */
export const LIGHTNING_BOLT_UBO_BYTES = 96;
/** 闪电条带 UBO 浮点数个数（= 96 / 4）。 */
export const LIGHTNING_BOLT_UBO_FLOATS = 24;
/**
 * 地球赤道半径（米；= `Cartographic.EARTH_SCALE` / `Camera.EARTH_SCALE`）：相机矩阵 `viewProj` / `projectionMatrix`
 * 以归一化 ECEF 为单位（1 = 6378137 m），第 4 列常量 B 也是归一化单位。顶点与 camRel 用米表达（便于数值可读），
 * 进 `viewProjRel` 前必须 ÷ 它（WGSL 同名 const `BOLT_EARTH_SCALE_M` 与此逐值一致，spec 对账）。
 */
export const LIGHTNING_BOLT_EARTH_SCALE_M = 6378137;
/**
 * 近平面夹取阈值 `epsW`（**归一化 ECEF 单位**，不是米）：`1e-8 × 6378137 m ≈ 0.064 m`（略低于常见相机 near 0.5–2.5 m）。
 * 单位陷阱（真机阻断 bug）：换算到归一化单位后 `clip.w = 视深 / EARTH_SCALE`，1–4.6 km 的闪电只有 ~1.6e-4–7.4e-4；
 * 旧值 `1e-3` 相当于 6378 m → 每个端点都被判「在近平面之后」→ 整条退化成屏外 `(0,0,2,1)` 被裁掉（pass / draw 照常、零报错、零像素）。
 * WGSL 同名 const `BOLT_CLIP_EPS_W` 与此逐值一致（spec 对账 + 上界断言）。
 */
export const LIGHTNING_BOLT_CLIP_EPS_W = 1e-8;
/** 每实例（一段折线 × 核 / 辉光）顶点步长（字节）与浮点数个数。 */
export const LIGHTNING_BOLT_INSTANCE_BYTES = 48;
export const LIGHTNING_BOLT_INSTANCE_FLOATS = 12;
/** 单闪最大实例数（核 + 辉光 × 段数；缺省 6–8 级 + 2–3 一级分支 + 二级分支 ≈ 300–900 段 → ≤ 1800 实例，余量充足）。 */
export const LIGHTNING_BOLT_MAX_INSTANCES = 8192;

/** 核心细亮线：冷白 (0.92, 0.96, 1.0)。 */
export const LIGHTNING_BOLT_CORE_COLOR: readonly [number, number, number] = [0.92, 0.96, 1.0];
/** 外发光带：蓝白 (0.55, 0.70, 1.0)。 */
export const LIGHTNING_BOLT_GLOW_COLOR: readonly [number, number, number] = [0.55, 0.70, 1.0];
/**
 * 条带横向剖面：alpha(across) = exp(−falloff·across²)，across = 像素偏移 / halfPx ∈ [−1, 1]。
 * 半高全宽 FWHM = 2·halfPx·sqrt(ln2 / falloff)：
 *  - 核：2 × 3.5 × sqrt(ln2 / 5) ≈ 2.61 px（2–3 px 等效细亮线），HDR 增益 2.4（线性域亮而不糊）；
 *  - 辉光：2 × 15 × sqrt(ln2 / 2.5) ≈ 15.80 px ≈ 6.06 × 核 FWHM（≈ ×6 宽），低增益 0.40 蓝白柔晕。
 */
export const LIGHTNING_BOLT_CORE_HALF_PX = 3.5;
export const LIGHTNING_BOLT_CORE_FALLOFF = 5.0;
export const LIGHTNING_BOLT_CORE_GAIN = 2.4;
export const LIGHTNING_BOLT_GLOW_HALF_PX = 15.0;
export const LIGHTNING_BOLT_GLOW_FALLOFF = 2.5;
export const LIGHTNING_BOLT_GLOW_GAIN = 0.4;

export const LIGHTNING_BOLT_SHADER = /* wgsl */`
struct BoltUniforms {
  // 相机相对投影：把 viewProj 的第 4 列（平移列，含 r15 = −f·eye）换成投影矩阵自己的第 4 列 col3(P) = (0, 0, B, 0)
  // （B = proj[14]）：viewProjRel·[camRel 偏移, 1] = P·[R·rel; 1]，与 P·V·[C + rel, 1] 数学相等但全程只乘小量级偏移
  // （没有 1.0 量级坐标的大数相消；f32 下 1 ULP ≈ 0.4–0.76 m）。与 Weather.ts 锚定雨雪的相机相对投影同式。
  viewProjRel : mat4x4<f32>,   // @0
  camRel      : vec4<f32>,     // @64 xyz = 相机相对落点的世界 ECEF 轴米坐标（(cam − origin)·E，与实例顶点同系）, w = 当前发光强度 0..1（flashLevel）
  viewport    : vec4<f32>,     // @80 xy = 渲染目标像素尺寸（宽, 高）
}

@group(0) @binding(0) var<uniform> bolt : BoltUniforms;

// 米 → 归一化 ECEF 单位（= LIGHTNING_BOLT_EARTH_SCALE_M；相机矩阵 col3 的 B 是归一化单位，输入必须是归一化相对偏移）
const BOLT_EARTH_SCALE_M: f32 = 6378137.0;
// 近平面夹取阈值（归一化 ECEF 单位；1e-8 × 6378137 m ≈ 0.064 m。切勿写成 1e-3 —— 那是 6378 m，会把 1–4.6 km 的闪电整条判到近平面后）
const BOLT_CLIP_EPS_W: f32 = 1e-8;

struct BoltOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) across : f32,       // 横向坐标 ∈ [-1, 1]（0 = 段中心线）
  @location(1) tint : vec4<f32>,   // rgb = 线性色, a = 增益（分支能量 × 沿枝衰减 × 颜色增益）
  @location(2) falloff : f32,      // 横向高斯剖面指数
}

// 顶点：slot 0 = 条带四角（across ∈ {-1, +1}, along ∈ {0, 1}），slot 1..5 = 每实例（一段折线 × 核 / 辉光）。
@vertex
fn vs_main(
  @location(0) corner : vec2<f32>,
  @location(1) aPos : vec3<f32>,
  @location(2) bPos : vec3<f32>,
  @location(3) widthPx : f32,
  @location(4) gain : f32,
  @location(5) tint : vec4<f32>,
) -> BoltOut {
  var out : BoltOut;
  out.across = corner.x;
  out.tint = vec4<f32>(tint.rgb, gain);
  out.falloff = tint.a;
  let camRel = bolt.camRel.xyz;
  // 相对落点的世界轴米偏移 − 相机偏移 = 相机相对米向量；÷ EARTH_SCALE → 归一化 ECEF 偏移（与 viewProjRel 同标定）
  let relA = (aPos - camRel) / BOLT_EARTH_SCALE_M;
  let relB = (bPos - camRel) / BOLT_EARTH_SCALE_M;
  let clipA = bolt.viewProjRel * vec4<f32>(relA, 1.0);
  let clipB = bolt.viewProjRel * vec4<f32>(relB, 1.0);
  // 近平面阈值：归一化 ECEF 单位（clip.w ≈ 视深 ÷ 6378137 m → km 级闪电只有 1e-4–1e-3 量级；旧值 1e-3 = 6378 m 会把整条裁没）
  let epsW = BOLT_CLIP_EPS_W;
  let behindA = clipA.w <= epsW;
  let behindB = clipB.w <= epsW;
  if (behindA && behindB) {
    out.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);   // 整段在近平面之后：退化到裁剪体外（被裁剪，不产生像素）
    return out;
  }
  // 一端在近平面之后：沿段把该端点夹到 w = epsW（同一参数同时作用于 xy / z → 仍落在原射线上）
  let denom = clipB.w - clipA.w;
  let tNear = (epsW - clipA.w) / denom;
  let tA = select(0.0, tNear, behindA);
  let tB = select(1.0, tNear, behindB);
  let cA = mix(clipA, clipB, tA);
  let cB = mix(clipA, clipB, tB);
  let res = max(bolt.viewport.xy, vec2<f32>(1.0));
  let ndcA = cA.xyz / cA.w;
  let ndcB = cB.xyz / cB.w;
  let spA = ndcA.xy * 0.5 * res;
  let spB = ndcB.xy * 0.5 * res;
  let seg = spB - spA;
  let segLen = length(seg);
  let segDir = select(seg / max(segLen, 1e-6), vec2<f32>(0.0, 1.0), segLen < 1e-4);
  let segNrm = vec2<f32>(-segDir.y, segDir.x);
  let baseClip = mix(cA, cB, corner.y);
  let baseNdc = baseClip.xyz / baseClip.w;
  let offPx = segNrm * (corner.x * max(widthPx, 0.0));
  let offNdc = offPx * 2.0 / res;
  out.pos = vec4<f32>((baseNdc.xy + offNdc) * baseClip.w, baseClip.z, baseClip.w);
  return out;
}

// 片元：高斯横向剖面 → 软边；加色写到线性 HDR 目标（rgb = 颜色 × 权重，a = 权重，混合 one / one）。
@fragment
fn fs_main(in: BoltOut) -> @location(0) vec4<f32> {
  let profile = exp(-in.falloff * in.across * in.across);
  let k = profile * in.tint.a * bolt.camRel.w;
  return vec4<f32>(in.tint.rgb * k, k);
}
`;
