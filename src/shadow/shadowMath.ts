/**
 * shadowMath — 第③波「阴影可用化」的纯数学与 CPU 参考（零依赖：不 import scene/ 与 renderer/）。
 *
 * 大白话：GPU 着色器里每一步都是 32 位浮点（f32），数字一大（地球半径 640 万米）小数
 * 部分就被吃掉。本文件把着色器里那几步算式用 JavaScript 再写一遍，逐步照样舍入到 f32
 * （{@link shadowCasterClipRel} 等），不出浏览器就能量出「着色器的误差有多大」，也给
 * 单测一个逐式对照的来源。
 *
 * 术语：
 *  - double-single：用两个 f32（高位 hi + 低位 lo）拼出一个数，hi + lo 在 f64 里精确
 *    还原原值（{@link splitDoubleSingle}，与相机 UBO 的 camHi / camLo 同款拆分）。
 *  - 级联（cascade）：把相机前方分成由近到远的几段，每段一张阴影图。
 *  - 光源空间：以太阳为参照、光传播方向为 z 轴的正交坐标系（基 = computeLightBasis）。
 *  - 纹素（texel）：阴影图上的一个像素；正交投影下它对应世界里一块固定大小的面积。
 *  - NDC：裁剪坐标除以 w 之后的取值，x / y ∈ [−1, 1]、z ∈ [0, 1]（WebGPU 约定）。
 *  - PCSS（Percentage-Closer Soft Shadows，按比例的软阴影）：按「接收点离遮挡体多远」
 *    决定阴影边多宽（半影，penumbra）；PCF（Percentage-Closer Filtering）是固定宽度的
 *    多次采样平均。
 *  - Vogel 盘：一圈按黄金角错开、半径按平方根分布的采样点，比均匀网格更不显噪。
 *  - IGN（interleaved gradient noise，交错梯度噪声）：由屏幕坐标算出、帧间不变的
 *    伪随机数 [0, 1)，用来旋转采样盘打散噪点。
 *  - 级联过渡混合（cascade blending）：级联远边界附近的一段带里同时采本级联与下一级联、按视距
 *    渐变，免得同一条影子边在级联边界两侧粗细 / 位置不同（{@link cascadeBlendWeight}）。
 *  - 纹素阶梯（texel ladder）：网格步长只取一串固定值（每级 +5.9%），相机的微小运动不再改变
 *    步长，阴影纹素在世界空间里不爬动（{@link snapCascadeBox}）。
 *
 * 着色器侧的对应文本：src/shaders/ShadowShader.ts；上传布局：src/shadow/ShadowMap.ts。
 */

/** 遮挡体搜索的采样数（PCSS 第 1 步）。WGSL 侧是循环上界字面量 12，与此同值。 */
export const SHADOW_BLOCKER_TAPS = 12;

/** PCF 求和的采样数（PCSS 第 3 步）。WGSL 侧是循环上界字面量 22，与此同值。 */
export const SHADOW_PCF_TAPS = 22;

/**
 * 每归一化单位对应的米数。与 `Camera.EARTH_SCALE`（src/scene/Camera.ts）同值同源——这里
 * 写常量而不 import：Camera 会把整个 scene 依赖图拉进本模块，而接收端着色器只需要它
 * 乘在 zRanges.w 上把「归一化深度差」换算成米（tests/shadow/shadowMath.spec.ts 钉住相等）。
 */
export const SHADOW_EARTH_SCALE_M = 6378137.0;

/**
 * 斜率缩放偏置里 tanθ 的夹取上限（θ = 法线与光传播方向的夹角，tanθ = √(1 − (N·L)²) / max(N·L, 0.1)，
 * N·L = 法线 · (−光传播方向)）。WGSL 侧写字面量 8.0（src/shaders/ShadowShader.ts 的
 * cssmCascadeFactor），与此同值（tests/shadow/shadowShader.spec 对账）。
 *
 * 第 2 轮修复 A：旧上限 3 只覆盖到 N·L ≥ 0.316（太阳高度角约 18°）。太阳 10° 时 tanθ = 5.67 被夹到
 * 3 → 偏置 0.05 + 3 × 纹素 ≈ 0.52 m，而逐点比较的 PCF（比较采样器是 nearest 过滤，见 ShadowShader）
 * 下实测需要约 1.0 × 纹素 × tanθ = 0.88 m → 把地面
 * 注册成 caster 后开阔地面出可见度 0.79–0.89 的条纹（20° 以上为 0）。8 覆盖到约 7° 的太阳高度角
 * （N·L ≥ 0.125；不夹的条件是 N·L ≥ 1/√65 ≈ 0.124）；更低的角度面已近乎无光。
 */
export const SHADOW_SLOPE_TAN_CLAMP = 8;

/**
 * 级联过渡带的宽度 = 该级联跨度（远边界 − 近边界）× 本值。带内同时采本级联与下一级联，按视距
 * smoothstep 混合（权重见 {@link cascadeBlendWeight}）。WGSL 侧写常量 cssmBlendFraction = 0.1
 * （src/shaders/ShadowShader.ts），与此同值。
 *
 * 第 2 轮修复 B：两个级联的纹素 / 最小半影 / 偏置都不同（级联 0 纹素约 0.18 m、级联 1 约 1.07 m，
 * PCSS 最小半影半径 = 1 纹素），不混合时同一条影子边在 250 m 边界两侧的可见度不连续（相距 2 px
 * 的可见度差 95 分位 0.381、最大 0.717）。0.1 → 缺省分割（250 m / 1.5 km / 10 km）下级联 0 的带是
 * 225–250 m、级联 1 是 1.375–1.5 km、级联 2 是 9.15–10 km（带 = 跨度 × 0.1，跨度从本级联近边界起算）。
 */
export const SHADOW_CASCADE_BLEND_FRACTION = 0.1;

/**
 * 纹素阶梯（texel ladder）：每个倍频程（octave，步长 ×2 的区间）分成的级数。相邻两级步长相差
 * 2^(1/12) − 1 ≈ 5.9%，所以向上取整到阶梯的最坏分辨率损失 < 6%。WGSL 不参与（纯 CPU）。
 */
export const SHADOW_TEXEL_LADDER_STEPS = 12;

/**
 * 纹素阶梯的基准步长 = 1 米（归一化单位）。与 `SHADOW_EARTH_SCALE_M` 同源（= Camera.EARTH_SCALE，
 * 见该常量的注释：本模块零依赖、不 import scene/）；阶梯上的步长恒为
 * 基准 × 2^(k / SHADOW_TEXEL_LADDER_STEPS)，k 为整数。
 */
export const SHADOW_TEXEL_LADDER_BASE = 1 / SHADOW_EARTH_SCALE_M;

/** 三分量（结构类型：Cartesian3 / 三元组 / Float32Array 片段都满足）。 */
export type Vec3Like = { x: number; y: number; z: number };
/** 三元组。 */
export type Vec3 = [number, number, number];
/** 四元组（齐次裁剪坐标 xyzw）。 */
export type Vec4 = [number, number, number, number];

/** 光源正交基：x / y / z 两两正交的单位向量，z = 光传播方向（太阳 → 场景）。 */
export interface LightBasis { x: Vec3Like; y: Vec3Like; z: Vec3Like }

const fr = Math.fround;

/**
 * double-single 拆分：高位 = 最近的 f32，低位 = 原值 − 高位（f64 里相减精确）。
 * 与 `buildCameraRtcTail` 的 positionHi / positionLo 同一写法。
 */
export function splitDoubleSingle(x: number): [number, number] {
  const hi = Math.fround(x);
  return [hi, x - hi];
}

/** S1 第 1–4 步的输出（全部 f64；光源空间的量都相对 `center`）。 */
export interface SnappedCascadeBox {
  /** 世界稳定对齐后的级联中心 c′。 */
  center: Vec3;
  /**
   * 盒边界（光源空间 x / y，相对 c′）：下沿向下取整到整格，上沿 = 下沿 + mapSize 格——比
   * 「外扩后」的边界短不到 1 格，必含全部（未外扩的）角点。
   */
  lxMin: number;
  lxMax: number;
  lyMin: number;
  lyMax: number;
  /** 光源空间深度范围（相对中心，不做取整；近 / 远平面的拉宽在 fitLightOrtho 里）。 */
  lzMin: number;
  lzMax: number;
  /**
   * 对齐网格步长（光源空间 x 向）：所需步长（外扩后的宽度 / mapSize）**向上取整到固定阶梯**
   * （{@link SHADOW_TEXEL_LADDER_BASE} × 2^(k / {@link SHADOW_TEXEL_LADDER_STEPS})，k 为整数）。
   */
  gridX: number;
  /** 同上，y 向（与 x 向各自量化，二者之比不再恰好等于跨度之比）。 */
  gridY: number;
  /** 纹素尺寸 = 盒宽 / mapSize，恒等于网格步长（上沿 = 下沿 + mapSize 格，跨度不随相机变）。 */
  texelX: number;
  texelY: number;
}

/**
 * 纹素阶梯：把所需步长 v 向上取整到 基准 × 2^(k / 级数)（k 为整数）。
 * 向上取整保证对齐后的盒仍盖住外扩后的范围；最坏比所需步长大 2^(1/12) − 1 ≈ 5.9%。
 */
function latticeStep(v: number): number {
  const k = Math.ceil(Math.log2(v / SHADOW_TEXEL_LADDER_BASE) * SHADOW_TEXEL_LADDER_STEPS);
  return SHADOW_TEXEL_LADDER_BASE * 2 ** (k / SHADOW_TEXEL_LADDER_STEPS);
}

/**
 * 纯几何 — 把 8 个视锥角点拟合到光源正交盒，并把纹素网格钉在世界空间上（设计稿 S1 第 1–4 步）。
 *
 * 1. 角点均值 = 中心 c；角点相对 c 投到光源基 → lxMin..lzMax；每侧外扩 5%（同旧）。
 * 2. 网格步长 gridX = 所需步长（外扩后的宽度 / mapSize）向上取整到固定阶梯（latticeStep）。
 * 3. 中心取整：光源空间中心坐标 lcx = c·basis.x 取整到网格 → 新中心 c′ = c + basis.x·shiftX
 *    + basis.y·shiftY（|shift| ≤ 半格；z 不对齐）。网格以世界原点为基准：相机纯平移时 c 与
 *    角点同步平移、跨度不变，取整结果只差整数格 → 阴影纹素在世界空间不动。
 * 4. 下沿相对 c′ 向下取整到整格（世界下沿 = c′·basis.x + lxMin = 整数格）；上沿 = 下沿 +
 *    mapSize 格，跨度恒为 mapSize × 网格步长 → 纹素恒等于网格步长（texelX === gridX）。
 *
 * 两次纠错（设计稿同步更正）：初稿的下沿带 `+ shift`，世界边界会跟着连续变化的 shift 滑动
 * （相机移 0.3 格、边界移 0.7 格）；随后下沿 floor / 上沿 ceil 各自取整的版本，跨度在
 * mapSize / mapSize + 1 格之间随相机的亚网格相位翻转，纹素尺寸抖 1 / mapSize（约 1 纹素的
 * 爬动）。现在跨度固定，相机平移时纹素尺寸不再跳（tests/shadow/cssm.spec 的 T1 钉住）。
 *
 * 第三次纠错（第 2 轮修复 C，S4「平移时影子爬动」的真根因）：跨度固定并不等于步长不变——
 * 网格以世界原点为基准，站点离原点约 1.76e7 个纹素，步长只要有 1.3e-8 的相对抖动（相机平移时
 * 朝向微旋 4.3e-8 rad/帧 → 视锥切片在光源空间的跨度微变），固定世界点的相位每帧就漂 0.23 纹素
 * （对齐本身成立：级联中心 / 步长 = 整数，误差 7.5e-9，但「格」自己在动）。所以把步长**量化到
 * 固定阶梯**（每级 +5.9%）：步长不变 → 网格真正世界稳定；只有视角变化使跨度跨过阶梯时才跳一级
 * ——那是一次 ≤ 0.5 纹素的整图相位跳变，远好于逐帧爬动。代价：纹素最多比所需的大 5.9%。
 */
export function snapCascadeBox(
  corners: readonly Vec3Like[],
  basis: LightBasis,
  mapSize: number,
): SnappedCascadeBox {
  const n = corners.length;
  let cx = 0, cy = 0, cz = 0;
  for (const c of corners) { cx += c.x; cy += c.y; cz += c.z; }
  cx /= n; cy /= n; cz /= n;

  let lxMin = Infinity, lxMax = -Infinity;
  let lyMin = Infinity, lyMax = -Infinity;
  let lzMin = Infinity, lzMax = -Infinity;
  for (const c of corners) {
    const dx = c.x - cx, dy = c.y - cy, dz = c.z - cz;
    const lx = basis.x.x * dx + basis.x.y * dy + basis.x.z * dz;
    const ly = basis.y.x * dx + basis.y.y * dy + basis.y.z * dz;
    const lz = basis.z.x * dx + basis.z.y * dy + basis.z.z * dz;
    if (lx < lxMin) lxMin = lx; if (lx > lxMax) lxMax = lx;
    if (ly < lyMin) lyMin = ly; if (ly > lyMax) lyMax = ly;
    if (lz < lzMin) lzMin = lz; if (lz > lzMax) lzMax = lz;
  }

  // 每侧外扩 5%（合计 10%）吸收 caster 半径与球面凸出。
  const padX = (lxMax - lxMin) * 0.05;
  const padY = (lyMax - lyMin) * 0.05;
  lxMin -= padX; lxMax += padX;
  lyMin -= padY; lyMax += padY;

  // 网格步长 = 所需步长（外扩后、取整前的纹素尺寸）向上取整到固定阶梯；x / y 各自量化。下限防退化成 NaN。
  // 量化后步长逐帧不变（见函数注释的第三次纠错）；只有跨度跨过阶梯时跳一级。
  const gridX = latticeStep(Math.max((lxMax - lxMin) / mapSize, 1e-16));
  const gridY = latticeStep(Math.max((lyMax - lyMin) / mapSize, 1e-16));

  // 第 3 步：中心取整到世界网格（只动光源空间的 x / y）。
  const lcx = basis.x.x * cx + basis.x.y * cy + basis.x.z * cz;
  const lcy = basis.y.x * cx + basis.y.y * cy + basis.y.z * cz;
  const shiftX = Math.round(lcx / gridX) * gridX - lcx;
  const shiftY = Math.round(lcy / gridY) * gridY - lcy;
  const center: Vec3 = [
    cx + basis.x.x * shiftX + basis.y.x * shiftY,
    cy + basis.x.y * shiftX + basis.y.y * shiftY,
    cz + basis.x.z * shiftX + basis.y.z * shiftY,
  ];

  // 第 4 步：下沿相对 c′ 向下取整到整格（世界稳定）；上沿 = 下沿 + mapSize 格 —— 跨度恒为
  // mapSize × 网格步长，纹素恒等于网格步长。（两边各自 floor / ceil 会让跨度在 mapSize /
  // mapSize + 1 格之间随相机的亚网格相位翻转，纹素尺寸跟着抖 1 / mapSize。）上沿最多比
  // 「外扩后」的边界短不到 1 格，而外扩每侧约 0.05 / 1.1 × mapSize ≈ 93 格（阶梯向上取整只会让
  // 盒更大），视锥角点仍在盒内。
  lxMin = Math.floor((lxMin - shiftX) / gridX) * gridX;
  lxMax = lxMin + mapSize * gridX;
  lyMin = Math.floor((lyMin - shiftY) / gridY) * gridY;
  lyMax = lyMin + mapSize * gridY;

  return {
    center,
    lxMin, lxMax, lyMin, lyMax, lzMin, lzMax,
    gridX, gridY,
    texelX: gridX,
    texelY: gridY,
  };
}

// ── f32 仿真（着色器算术的 CPU 镜像）──────────────────────────────────────────

/**
 * 列主序 4×4 矩阵 × vec4，逐乘逐加都舍入到 f32（行内按列 0 → 3 累加）。保守仿真：
 * 不假设 GPU 把乘加融合成 FMA（fused multiply-add，乘加一步到位、只在最后舍入一次）——
 * 融合只会让误差更小，所以这里量到的是误差上界。
 */
function mulVecF32(m: ArrayLike<number>, x: number, y: number, z: number, w: number): Vec4 {
  const v = [x, y, z, w];
  const out: Vec4 = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let c = 0; c < 4; c++) s = fr(s + fr(fr(m[c * 4 + r]) * fr(v[c])));
    out[r] = s;
  }
  return out;
}

/** caster 的模型 UBO（src/scene/Primitive._updateModelUBO 打包的那 48 float 中的后两段 + 矩阵）。 */
export interface ShadowCasterModel {
  /** @0：模型矩阵，列主序 16 元。 */
  modelMatrix: ArrayLike<number>;
  /** @128 originHi：xyz = RTC 中心高位，w = flag（0 = 世界坐标 / 1 = origin RTC / 2 = 矩阵 RTC）。 */
  originHi: ArrayLike<number>;
  /** @144 originLo：xyz = RTC 中心低位（w 是地表深度偏置开关，caster 不读）。 */
  originLo: ArrayLike<number>;
}

/** caster 的级联 UBO（ShadowMap 组 0，每级联 96 B）。 */
export interface ShadowCasterView {
  /** @0 lightRotProj：无平移的光源矩阵，列主序 16 元。 */
  lightRotProj: ArrayLike<number>;
  /** @64 centerHi：级联中心 double-single 高位（取 xyz）。 */
  centerHi: ArrayLike<number>;
  /** @80 centerLo：低位（取 xyz）。 */
  centerLo: ArrayLike<number>;
}

/**
 * CPU 参考 — SHADOW_DEPTH_SHADER.vs_main 的三条裁剪路径，逐步对着色器、逐步 f32 舍入。
 * 返回齐次裁剪坐标（xyzw；NDC = xyz / w，正交下 w = 1）。
 *
 *  - flag = 2（矩阵 RTC）：rel = 3×3(modelMatrix)·p + originLo + (originHi − centerHi) − centerLo；
 *  - flag = 1（origin RTC）：rel = p + (originHi − centerHi) + (originLo − centerLo)；
 *  - flag = 0（世界坐标）： rel = (modelMatrix × (p, 1)).xyz − centerHi − centerLo；
 *  - clip = lightRotProj × (rel, 1)。
 *
 * 精度的来由：originHi − centerHi 是两个同量级 f32 相减（Sterbenz 引理：相差不到 2 倍的
 * 两个 f32 相减结果精确），低位是小量、相加也精确；rel 只有米到公里量级，f32 相对精度
 * 6e-8 → 亚毫米。旧公式（{@link shadowCasterClipLegacy}）拿 O(1) 的绝对坐标乘上带 O(1)
 * 平移的矩阵，深度里带着约 0.4 m 的量化网格。
 */
export function shadowCasterClipRel(
  position: ArrayLike<number>,
  model: ShadowCasterModel,
  shadow: ShadowCasterView,
): Vec4 {
  const m = model.modelMatrix;
  const oHi = model.originHi;
  const oLo = model.originLo;
  const cHi = shadow.centerHi;
  const cLo = shadow.centerLo;
  const px = fr(position[0]);
  const py = fr(position[1]);
  const pz = fr(position[2]);
  const flag = fr(oHi[3]);
  let rx = 0, ry = 0, rz = 0;
  if (flag > 1.5) {
    // 与 GBufferShader.vs_main 的矩阵 RTC 分支同一运算顺序（逐分量 (a·x + b·y) + c·z）。
    const lx = fr(fr(fr(fr(m[0]) * px) + fr(fr(m[4]) * py)) + fr(fr(m[8]) * pz));
    const ly = fr(fr(fr(fr(m[1]) * px) + fr(fr(m[5]) * py)) + fr(fr(m[9]) * pz));
    const lz = fr(fr(fr(fr(m[2]) * px) + fr(fr(m[6]) * py)) + fr(fr(m[10]) * pz));
    // ((local + originLo) + (originHi − centerHi)) − centerLo
    rx = fr(fr(fr(lx + fr(oLo[0])) + fr(fr(oHi[0]) - fr(cHi[0]))) - fr(cLo[0]));
    ry = fr(fr(fr(ly + fr(oLo[1])) + fr(fr(oHi[1]) - fr(cHi[1]))) - fr(cLo[1]));
    rz = fr(fr(fr(lz + fr(oLo[2])) + fr(fr(oHi[2]) - fr(cHi[2]))) - fr(cLo[2]));
  } else if (flag > 0.5) {
    // (p + (originHi − centerHi)) + (originLo − centerLo)
    rx = fr(fr(px + fr(fr(oHi[0]) - fr(cHi[0]))) + fr(fr(oLo[0]) - fr(cLo[0])));
    ry = fr(fr(py + fr(fr(oHi[1]) - fr(cHi[1]))) + fr(fr(oLo[1]) - fr(cLo[1])));
    rz = fr(fr(pz + fr(fr(oHi[2]) - fr(cHi[2]))) + fr(fr(oLo[2]) - fr(cLo[2])));
  } else {
    // (modelMatrix × (p, 1)).xyz − centerHi − centerLo
    const w = mulVecF32(m, px, py, pz, 1);
    rx = fr(fr(w[0] - fr(cHi[0])) - fr(cLo[0]));
    ry = fr(fr(w[1] - fr(cHi[1])) - fr(cLo[1]));
    rz = fr(fr(w[2] - fr(cHi[2])) - fr(cLo[2]));
  }
  return mulVecF32(shadow.lightRotProj, rx, ry, rz, 1);
}

/**
 * 第③波之前的 caster 公式（绝对坐标 × 带平移的矩阵：lightViewProj × modelMatrix × (p, 1)）
 * 的 CPU 参考。引擎已不再使用，只作回归对照——tests/shadow/shadowMath.spec 的 T2 用它
 * 钉住「精度修复」本身：同输入下旧公式的 NDC 误差在 1e-4 – 2e-3 之间浮动（中位约 7.6e-4，
 * 本盒 ≈ 0.13 m，与最近级联的纹素同量级），新公式约 1e-8。
 */
export function shadowCasterClipLegacy(
  position: ArrayLike<number>,
  model: Pick<ShadowCasterModel, 'modelMatrix'>,
  lightViewProj: ArrayLike<number>,
): Vec4 {
  const w = mulVecF32(model.modelMatrix, fr(position[0]), fr(position[1]), fr(position[2]), 1);
  return mulVecF32(lightViewProj, w[0], w[1], w[2], w[3]);
}

// ── 接收端（光照着色器 LOOP_SHADOWED + cssmCascadeFactor 的精确路径）───────────

/**
 * CPU 参考 — 由 G-Buffer 深度纹素重建「相机 → 像素」的世界空间向量 relEye（设计稿 S3；
 * 着色器文本见 LightingShader 的 LOOP_SHADOWED）：
 *
 *   ndc    = (px·2 / W − 1, 1 − py·2 / H)           // 像素中心；y 翻转
 *   dirCam = (ndc.x / proj[0], ndc.y / proj[5], −1)  // 透视逆推：视空间射线
 *   dist   = proj[14] / (depth + proj[10])            // 线性化深度（标准透视、NDC z ∈ [0, 1]）
 *   relEye = transpose(视矩阵旋转部分) × (dirCam · dist)
 *
 * 下标是列主序扁平下标（WGSL 写法 projMatrix[3][2] / projMatrix[2][2]）：depth = −proj[10]
 * + proj[14] / dist，所以 dist = proj[14] / (depth + proj[10])。依赖标准透视矩阵
 * （Matrix4.perspective：proj[11] = −1、proj[14] = far·near / (near − far)）和**未抖动**的
 * projMatrix / viewMatrix / viewportSize（TAA 抖动只落在光栅化用的 viewRotProj）。
 * 误差 ≈ dist² / (near · 2²⁴)：100 m / near 1.5 m → 0.4 mm，10 km / near 100 m → 6 cm。
 * `proj` / `viewMatrix` 是列主序 16 元（上传 UBO 的 f32 值）；`depth` 是 depth32float 读数。
 */
export function shadowReceiverRelEye(
  pixelX: number,
  pixelY: number,
  viewportW: number,
  viewportH: number,
  depth: number,
  proj: ArrayLike<number>,
  viewMatrix: ArrayLike<number>,
): Vec3 {
  const ndcX = fr(fr(fr(fr(pixelX) * 2) / fr(viewportW)) - 1);
  const ndcY = fr(1 - fr(fr(fr(pixelY) * 2) / fr(viewportH)));
  const dirX = fr(ndcX / fr(proj[0]));
  const dirY = fr(ndcY / fr(proj[5]));
  const dist = fr(fr(proj[14]) / fr(fr(depth) + fr(proj[10])));
  const d0 = fr(dirX * dist);
  const d1 = fr(dirY * dist);
  const d2 = fr(-dist);
  // transpose(mat3(viewMatrix[0].xyz, [1].xyz, [2].xyz)) · d 的第 r 行 = 视矩阵第 r 列 · d。
  return [
    fr(fr(fr(fr(viewMatrix[0]) * d0) + fr(fr(viewMatrix[1]) * d1)) + fr(fr(viewMatrix[2]) * d2)),
    fr(fr(fr(fr(viewMatrix[4]) * d0) + fr(fr(viewMatrix[5]) * d1)) + fr(fr(viewMatrix[6]) * d2)),
    fr(fr(fr(fr(viewMatrix[8]) * d0) + fr(fr(viewMatrix[9]) * d1)) + fr(fr(viewMatrix[10]) * d2)),
  ];
}

/** {@link shadowReceiverLookup} 的输出。 */
export interface ShadowReceiverLookup {
  /** 阴影图 uv（x ∈ [0, 1]、y 翻转：NDC +1 = 帧缓冲顶行 = 纹理 v 0）。 */
  uv: [number, number];
  /** 比较参考深度（已减去深度偏置合计 biasM 换算成的归一化深度差）。 */
  refDepth: number;
  /** 投影是否落在级联的 NDC 盒内（出界 = 无阴影）。 */
  inBounds: boolean;
  /** 深度偏置合计（米）= depthBiasMeters + texelM · slopeBiasTexels · tanθ（texelM = texelW · EARTH_SCALE）。 */
  biasM: number;
}

/**
 * CPU 参考 — cssmShadowFactor 的精确路径：relEye → 光源 uv 与参考深度（逐步 f32）。
 *
 *   relC     = relEye + camToCenter                       // 相对级联中心（camToCenter = 相机 − 中心）
 *   p        = relC + normal · texelW · normalOffsetScale  // normal-offset（沿法线抬离表面）
 *   proj     = rotProj × (p, 1)，xyz / w
 *   uv       = (proj.x · 0.5 + 0.5, 0.5 − 0.5 · proj.y)
 *   lightZ   = normalize(lightDir)；NdotL = max(normal · (−lightZ), 0)
 *   tanTheta = min(sqrt(1 − NdotL²) / max(NdotL, 0.1), SHADOW_SLOPE_TAN_CLAMP = 8)
 *                                               // 斜率偏置：一个纹素跨过斜面的深度差；夹到 8 覆盖到
 *                                               // 约 7° 太阳高度角（N·L ≥ 0.125）
 *   biasM    = depthBiasMeters + texelW · EARTH_SCALE · slopeBiasTexels · tanTheta
 *   refDepth = proj.z − biasM / zRangeM                    // 世界单位偏置，三个级联一致
 *
 * `rotProj` 是无平移的光源矩阵（列主序 16）；`texelW` 归一化单位；`zRangeM` = 该级联
 * zFar − zNear 换成米（zRange · EARTH_SCALE）；`lightDir` = 光传播方向（世界单位向量，
 * fitLightOrtho 的 lightDir；着色器从 cascadeRotProj 第 3 行取同一个方向）。
 * 这是**单个级联**的评估（WGSL 的 cssmCascadeFactor）；级联过渡混合的权重另见
 * {@link cascadeBlendWeight}（WGSL 的 cssmShadowFactor 外层）。
 */
export function shadowReceiverLookup(
  relEye: ArrayLike<number>,
  normal: ArrayLike<number>,
  camToCenter: ArrayLike<number>,
  rotProj: ArrayLike<number>,
  texelW: number,
  normalOffsetScale: number,
  depthBiasMeters: number,
  zRangeM: number,
  lightDir: ArrayLike<number>,
  slopeBiasTexels: number,
): ShadowReceiverLookup {
  const k = fr(fr(texelW) * fr(normalOffsetScale));
  const p = [
    fr(fr(fr(relEye[0]) + fr(camToCenter[0])) + fr(fr(normal[0]) * k)),
    fr(fr(fr(relEye[1]) + fr(camToCenter[1])) + fr(fr(normal[1]) * k)),
    fr(fr(fr(relEye[2]) + fr(camToCenter[2])) + fr(fr(normal[2]) * k)),
  ];
  const lp = mulVecF32(rotProj, p[0], p[1], p[2], 1);
  const px = fr(lp[0] / lp[3]);
  const py = fr(lp[1] / lp[3]);
  const pz = fr(lp[2] / lp[3]);
  const inBounds = !(px < -1 || px > 1 || py < -1 || py > 1 || pz < 0 || pz >= 1);

  // 斜率偏置（与 WGSL 同序）：lightZ = normalize(lightDir)，NdotL = max(normal · (−lightZ), 0)。
  const lx = fr(lightDir[0]);
  const ly = fr(lightDir[1]);
  const lz = fr(lightDir[2]);
  const len = fr(Math.sqrt(fr(fr(fr(lx * lx) + fr(ly * ly)) + fr(lz * lz))));
  const zx = fr(lx / len);
  const zy = fr(ly / len);
  const zz = fr(lz / len);
  const dotL = fr(fr(fr(fr(fr(normal[0]) * -zx) + fr(fr(fr(normal[1]) * -zy)))) + fr(fr(fr(normal[2]) * -zz)));
  const ndotL = fr(Math.max(dotL, 0));
  const tanTheta = fr(Math.min(
    fr(fr(Math.sqrt(fr(Math.max(fr(1 - fr(ndotL * ndotL)), 0)))) / fr(Math.max(ndotL, fr(0.1)))),
    SHADOW_SLOPE_TAN_CLAMP,
  ));
  const texelM = fr(fr(texelW) * fr(SHADOW_EARTH_SCALE_M));
  const biasM = fr(fr(fr(depthBiasMeters)) + fr(fr(fr(texelM) * fr(slopeBiasTexels)) * tanTheta));
  return {
    uv: [fr(fr(px * 0.5) + 0.5), fr(0.5 - fr(0.5 * py))],
    refDepth: fr(pz - fr(fr(biasM) / fr(zRangeM))),
    inBounds,
    biasM,
  };
}

// ── 级联过渡混合（cascade blending）────────────────────────────────────────────

/**
 * CPU 参考 — cssmShadowFactor 外层的混合权重（第 2 轮修复 B）：
 *
 *   farEnd  = 级联 ci 的远边界 = splitEnds[ci]；nearEnd = 近边界（级联 0 从 0 起）= splitEnds[ci − 1]
 *   band    = (farEnd − nearEnd) × SHADOW_CASCADE_BLEND_FRACTION          // 过渡带宽度
 *   t       = clamp((viewDist − (farEnd − band)) / max(band, 1e-12), 0, 1)  // 带内 0 → 1
 *   w       = t² · (3 − 2t)                                               // smoothstep：两端导数为 0
 *   因子    = mix(本级联, 下一级联, w)                                     // 下一级联 = ci + 1；ci = 2 时为 1（全亮）
 *
 * `viewDist` / `splitEnds` 都是归一化单位（米 / EARTH_SCALE），同单位才可比。
 * 带外（viewDist < farEnd − band）权重为 0 → 只采本级联；带末端权重为 1 → 只剩下一级联。
 * WGSL 是 f32：`farEnd − band` 与 `farEnd` 在带端的舍入可能让 t 差 1 ulp，已由 clamp 兜住。
 */
export function cascadeBlendWeight(
  viewDist: number,
  ci: 0 | 1 | 2,
  splitEnds: readonly [number, number, number],
): number {
  const farEnd = ci === 0 ? splitEnds[0] : ci === 1 ? splitEnds[1] : splitEnds[2];
  const nearEnd = ci === 0 ? 0 : ci === 1 ? splitEnds[0] : splitEnds[1];
  const band = (farEnd - nearEnd) * SHADOW_CASCADE_BLEND_FRACTION;
  const t = Math.min(Math.max((viewDist - (farEnd - band)) / Math.max(band, 1e-12), 0), 1);
  return t * t * (3 - 2 * t);
}

// ── PCSS（接触硬化软阴影）────────────────────────────────────────────────────

/** Vogel 盘第 i / n 个采样点（单位圆内）再旋转 rot 弧度：半径 sqrt((i + 0.5) / n)、方位 i·黄金角。 */
export function cssmVogelOffset(i: number, n: number, rot: number): [number, number] {
  const r = Math.sqrt((i + 0.5) / n);
  const theta = i * 2.39996323 + rot; // 2.39996323 = 黄金角（弧度）
  return [Math.cos(theta) * r, Math.sin(theta) * r];
}

/** interleaved gradient noise：屏幕坐标 → [0, 1) 的伪随机数（帧间不变，用来旋转采样盘）。 */
export function cssmIgn(px: number, py: number): number {
  const s = 0.06711056 * px + 0.00583715 * py;
  const v = 52.9829189 * (s - Math.floor(s));
  return v - Math.floor(v);
}

/**
 * {@link pcssVisibility} 的输出：只建模「遮挡体搜索 → 半影宽度」，PCF 求和留给真机。
 * 没搜到遮挡体时**不代表全亮**——见 {@link PcssPenumbra.fallback}（第 4 轮 E）。
 */
export interface PcssPenumbra {
  /** 半影半宽（米）：钳在 [1 个纹素, maxRadiusTexels × 纹素]。无遮挡体时为 0。 */
  penumbraHalfM: number;
  /** 同上的纹素数。无遮挡体时为 0。 */
  radiusTexels: number;
  /** PCF 采样盘半径（uv 单位）= radiusTexels / mapSize。 */
  radiusUV: number;
  /** 搜索半径内有没有遮挡体。false = 着色器走 {@link fallback} 的退路（不是直接判全亮）。 */
  hasBlocker: boolean;
  /**
   * 没搜到遮挡体时着色器的退路：`'center-compare'` = 退回接收点中心（uv）的单次比较采样
   * （WGSL：`textureSampleCompareLevel(shadowTex, shadowCmp, uv, ci, refDepth)`）。搜到遮挡体时为
   * null（走「半影宽度 + PCF」）。
   *
   * 为什么不是全亮（第 4 轮 E，2026-12-10 真机）：影边 / 影尖处 12 个搜索点可能全部落在亮纹素上，
   * 早退返回 1 会把处在影里的个别像素点亮（250 m 级联边界行的孤立全亮像素，仅 PCSS）。中心比较
   * 的结果由真机深度图决定，本函数只建模半影宽度，所以这里只给出「走哪条退路」。
   */
  fallback: 'center-compare' | null;
}

/**
 * PCSS 第 1–2 步的 CPU 参考（着色器只对级联 0 / 1 做；级联 2 固定 3 纹素半径）。
 *
 *   遮挡体 = 搜索半径内深度小于 refDepth 的采样；没有 → fallback = 'center-compare'
 *            （着色器退回中心点的单次比较采样，不再判全亮）
 *   dSepM        = (refDepth − 平均遮挡体深度) · zRangeM      // 接收点离遮挡体的距离（米）
 *   penumbraHalf = clamp(softness · dSepM, texelM, maxRadiusTexels · texelM)
 *
 * `blockerDepths` 是搜索点的深度读数（0–1）；`texelM` / `zRangeM` 单位米。
 */
export function pcssVisibility(
  blockerDepths: readonly number[],
  refDepth: number,
  softness: number,
  texelM: number,
  zRangeM: number,
  maxRadiusTexels: number,
  mapSize: number,
): PcssPenumbra {
  let sum = 0;
  let count = 0;
  for (const d of blockerDepths) {
    if (d < refDepth) { sum += d; count++; }
  }
  if (count === 0) {
    return { penumbraHalfM: 0, radiusTexels: 0, radiusUV: 0, hasBlocker: false, fallback: 'center-compare' };
  }
  const dSepM = (refDepth - sum / count) * zRangeM;
  const lo = texelM;
  const hi = maxRadiusTexels * texelM;
  const penumbraHalfM = Math.min(Math.max(softness * dSepM, lo), hi);
  const radiusTexels = penumbraHalfM / texelM;
  return { penumbraHalfM, radiusTexels, radiusUV: radiusTexels / mapSize, hasBlocker: true, fallback: null };
}
