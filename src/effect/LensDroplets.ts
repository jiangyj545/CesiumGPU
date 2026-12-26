import type { IPass } from '../scene/passes/IPass';
import type { Context } from '../renderer/Context';
import {
  LENS_DROPLETS_SHADER,
  LENS_DROPLETS_UNIFORM_BYTES,
  LENS_DROPLETS_UNIFORM_FLOATS,
} from '../shaders/LensDropletsShader';

export { LENS_DROPLETS_SHADER, LENS_DROPLETS_UNIFORM_BYTES, LENS_DROPLETS_UNIFORM_FLOATS };

/**
 * LensDroplets – W7 镜头雨滴（镜头上的程序化雨滴 / 流痕全屏后处理）。
 *
 * 挂载：`implements IPass`，由 `WeatherSystem` 在 `options.lens === true` 时自建并在雾之后
 * `scene.effects.add(lens)`；缺省 `taaLayer = 'post'`（TAA resolve 之后、色调映射之前，与
 * FogEffect / LightningEffect 同域：输入输出都是线性 HDR rgba16float）。
 *
 * ── 折射源 = `scene.sceneColorHistory`（三个已知坑，接 W 轨前必读）──
 * 1. history 是「TAA 之前、Overlay/后处理特效之前」的干净场景色：**不含雾、不含雨丝（Weather
 *    粒子是 post 特效）、不含闪电闪白 / 镜头水滴自身**。水滴内部看到的是未被雾染色的清色；
 *    水滴外像素本 pass 不写（discard），目标上已有的雾 / 闪白原样保留。
 * 2. TAA 开启时 history 的底层是**带抖动（jitter）的帧**：水滴内折射采样会带亚像素抖动，属现状。
 * 3. 本 pass **不能**自己 `copyTextureToTexture(target)`：execute 只拿得到 `GPUTextureView` 拿不到
 *    texture，且 TAA 开 + HDR 时 target 是 TAA Resolve RT（RenderTexture 缺省无 COPY_SRC）。
 *    所以直接只读采样 Scene 拷好的 history，绝不回写 / 拷贝目标。
 *
 * ── 晴天零开销（三层保障）──
 * ① `WeatherSystemOptions.lens` 缺省 false → W 轨不建不 add，结构上零命令；
 * ② 已建时 `show = false` → EffectManager 跳过（不下发 setTargetFormat、不调 execute）；
 * ③ `execute` 首行按强度早退（`intensity <= 0` 直接 return：不取源、不写 uniform、不碰 encoder），
 *    全部 GPU 资源懒建在 `prepare()`（execute 仅在「强度 > 0 且 history 视图非空」时才调用它）→
 *    晴天一个 buffer / 管线都不分配。本类构造期不碰 GPU device。
 *
 * ── 强度（波 F-C：全视角可用）──
 * 由 `lensDropletIntensity({ rainIntensity, snowIntensity?, elevationDot? })` 纯函数给出：
 * `clamp01(rainIntensity × exposure)`，`exposure = smoothstep(-0.62, 0.30, elevationDot)`
 * （波 F-C 放宽区间：far 机位 pitch −10°≈ dot −0.17 → ~0.48·rain、地平线 dot 0 → ~0.75·rain、
 * 轻俯视 dot −0.3 → ~0.28·rain；强俯视 dot ≤ −0.7 → 趋 0，避免挡住近地操作）。
 * elevationDot = dot(normalize(camera.direction), normalize(camera.position))。雪系数
 * `LENS_DROPLET_SNOW_COEFFICIENT = 0`：雪不在镜头上结珠，并保证 `rainIntensity = 0` 恒为 0。
 * 观感（波 F-C R4「同域差值叠加」）：纯加色（dst 保留 100%，alpha 输出 0）：out = dst + deltaRefr + hl，
 * delta = clamp(refr×(REFR_GAIN 1.55 × grad) − base, ≥ −base×DARK_CLAMP 0.30) × lensW × cov，
 * grad = GRAD_BASE 1.10 + ny×0.08（下缘更亮、上缘略收）；lensW = smoothstep(0, CORE_SOFT 0.55, nz)；dst 的雾亮基线不丢 → 不再有烟色珠；鱼眼缩小采样
 * zoomUv = centerUv + rel×ZOOM_PULL 2.0；色散 ±0.35px 沿滴径向；Fresnel 亮环（pow 2.2 × 0.85）+ 柔主高光
 * （pow 28 × 0.8）+ 弱二次反射点（pow 42 × 0.32）；珠滴半径 0.09–0.30 格（sqrt(h3) 偏中大珠）、密度 ≤0.80；
 * 流痕为「头珠 + ≤2 颗渐小短泪珠」断续珠串（去蝌蚪拖尾）。W 轨每帧喂强度二选一：
 *   `lens.setIntensity(lensDropletIntensity({ rainIntensity, snowIntensity, elevationDot }))`
 * 或 `lens.setWeatherInfluence({ rainIntensity, snowIntensity })`（内部用 `updateCamera` 存下的
 * 相机仰角；Scene 每帧自动调用 `updateCamera`）。缺省 `intensity = 0`（未喂强度不渲染）。
 *
 * ── 确定性 ──
 * 画面只由 `execute(encoder, target, time)` 的 time（秒）驱动，可用 `setTimeOverride` 钉死；
 * 水滴布局的哈希 / 圆顶法线在 TS 侧有同式镜像（`lensHash21 / lensDropletCell / lensDomeNormal`）。
 */

// ── 强度纯函数（W 轨与测试用）────────────────────────────────────────────────

/** 强度纯函数输入：雨 / 雪强度（0..1）与相机仰角余弦（仰视 > 0，俯视 < 0）。 */
export interface LensDropletInput {
  rainIntensity?: number;
  snowIntensity?: number;
  elevationDot?: number;
}

/** 暴露度平滑阶跃下沿（波 F-C：elevationDot ≤ −0.62（约 −38°）exposure = 0 → 强俯视趋 0）。 */
export const LENS_DROPLET_ELEVATION_MIN = -0.62;
/** 暴露度平滑阶跃上沿（elevationDot ≥ 0.30（约 17.5°）exposure = 1：仰视淋满）。 */
export const LENS_DROPLET_ELEVATION_MAX = 0.30;
/** 雪天系数：雪不在镜头上结珠 → 0（同时保证 rainIntensity = 0 时恒 0）。 */
export const LENS_DROPLET_SNOW_COEFFICIENT = 0;
/** 1080p 基准最大折射偏移像素（uniform params.w 缺省 13；实际 × 屏高/1080 × (0.55 + 0.45·强度)）。 */
export const LENS_DROPLET_REFRACTION_PX = 13;

/** 数值钳制（非有限回退 fallback）。 */
function clampNum(v: unknown, lo: number, hi: number, fallback = 0): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < lo ? lo : v > hi ? hi : v;
}

/** GLSL/WGSL 同式 smoothstep（e0 < e1 时 0→1 单调；e0 ≥ e1 退化为阶跃）。 */
export function lensSmoothstep(e0: number, e1: number, x: number): number {
  if (!(e1 > e0)) return x >= e1 ? 1 : 0;
  const t = clampNum((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * 镜头雨滴强度 0..1（纯函数）：
 *   exposure = smoothstep(LENS_DROPLET_ELEVATION_MIN, LENS_DROPLET_ELEVATION_MAX, elevationDot)
 *   intensity = clamp01(rainIntensity × exposure + LENS_DROPLET_SNOW_COEFFICIENT × snowIntensity)
 * - `rainIntensity` 缺省 / 非有限 / ≤ 0 → 恒 0（即使 snowIntensity > 0）。
 * - `elevationDot` 缺省 / 非有限 → 按 1（全暴露）处理；越界钳 [-1, 1]。
 * - 性质（单测见 tests/effect/lensDroplets.spec.ts）：值域 [0,1]；对 rainIntensity、elevationDot 单调不减；
 *   波 F-C 机位期望（rain=1）：dot −0.62 → 0、−0.5 → ≈0.047、−0.3 → ≈0.279、−0.17 → ≈0.484、0 → ≈0.750、
 *   +0.24 → ≈0.988、≥0.30 → 1。
 */
export function lensDropletIntensity(input: LensDropletInput | null | undefined): number {
  if (!input) return 0;
  const rain = clampNum(input.rainIntensity, 0, 1, 0);
  const snow = clampNum(input.snowIntensity, 0, 1, 0);
  const dotRaw = input.elevationDot;
  const elevationDot = typeof dotRaw === 'number' && Number.isFinite(dotRaw) ? clampNum(dotRaw, -1, 1) : 1;
  const exposure = lensSmoothstep(LENS_DROPLET_ELEVATION_MIN, LENS_DROPLET_ELEVATION_MAX, elevationDot);
  return clampNum(rain * exposure + LENS_DROPLET_SNOW_COEFFICIENT * snow, 0, 1, 0);
}

/** 相机 / 方向的结构化三元组（Cartesian3 与 {x,y,z} 均满足）。 */
export interface LensDropletsVec3 {
  x: number;
  y: number;
  z: number;
}

/** updateCamera 的结构化子集（真实 Camera 满足；测试桩可只给 position / direction）。 */
export interface LensDropletsCameraLike {
  position?: LensDropletsVec3;
  direction?: LensDropletsVec3;
}

/**
 * 相机仰角余弦 = dot(normalize(direction), normalize(position))（与 FogEffect 天空仰角同口径：
 * position 为归一化 ECEF，其方向即当地大地法向）。缺字段 / 零长度 / 非有限 → 回退 1（全暴露）。
 */
export function lensCameraElevationDot(
  position: LensDropletsVec3 | null | undefined,
  direction: LensDropletsVec3 | null | undefined,
): number {
  if (!position || !direction) return 1;
  const p = [position.x, position.y, position.z];
  const d = [direction.x, direction.y, direction.z];
  if (!p.every((n) => typeof n === 'number' && Number.isFinite(n))) return 1;
  if (!d.every((n) => typeof n === 'number' && Number.isFinite(n))) return 1;
  const pn = Math.hypot(p[0], p[1], p[2]);
  const dn = Math.hypot(d[0], d[1], d[2]);
  if (pn <= 1e-12 || dn <= 1e-12) return 1;
  return clampNum((p[0] * d[0] + p[1] * d[1] + p[2] * d[2]) / (pn * dn), -1, 1, 1);
}

// ── 水滴布局纯函数（WGSL lensBeads / 圆顶法线的 TS 镜像，供单测对账；CPU float64 与 GPU f32 末位可差）──

/** 每屏高的珠滴网格格数（WGSL `LENS_GRID_CELLS`）。 */
export const LENS_DROPLET_GRID_CELLS = 12;
/** 珠滴半径下限（格单位；WGSL `LENS_BEAD_RMIN`）。 */
export const LENS_DROPLET_BEAD_RADIUS_MIN = 0.09;
/** 珠滴半径上限（格单位；WGSL `LENS_BEAD_RMAX`）。 */
export const LENS_DROPLET_BEAD_RADIUS_MAX = 0.3;
/** 滴心相对格心的静态随机偏移上限（格单位；WGSL `LENS_BEAD_OFFSET`）。 */
export const LENS_DROPLET_BEAD_OFFSET_MAX = 0.09;
/** 滴心微抖动幅度（格单位；WGSL `LENS_BEAD_WOBBLE`）。 */
export const LENS_DROPLET_BEAD_WOBBLE = 0.02;
/** 生命周期后半段的最大重力下滑量（格单位；WGSL `LENS_BEAD_SLIDE`）。 */
export const LENS_DROPLET_BEAD_SLIDE_MAX = 0.08;
/** 格占用概率下限 / 上限（intensity 0→1 线性插值；WGSL `LENS_BEAD_DENS_LO/HI`）。 */
export const LENS_DROPLET_BEAD_DENSITY_MIN = 0.2;
export const LENS_DROPLET_BEAD_DENSITY_MAX = 0.8;
/** 圆顶法线 xy 斜率（WGSL `LENS_DOME_SLOPE`）：n = (q.x·s, q.y·s, √(1 − |q_xy·s|²))，|q|≤1 时单位长。 */
export const LENS_DROPLET_DOME_SLOPE = 0.92;

// ── 波 F-C 观感常量（WGSL const 的 TS 镜像，规格守卫逐值钉住）──────────────────

/** 色散：R/B 通道沿滴径向各偏 ±0.35 px @1080p（G 直通；WGSL `LENS_DISPERSION_PX`）。 */
export const LENS_DROPLET_DISPERSION_PX = 0.35;
/** 同域差值增益（WGSL `LENS_REFR_GAIN`）：delta = refr×(GAIN×grad) − base，>1 → 均匀背景处净提亮（集光感）。 */
export const LENS_DROPLET_REFR_GAIN = 1.55;
/** 内部亮度梯度：基准（WGSL `LENS_GRAD_BASE`）与随法线 ny 的幅度（下缘更亮、上缘略收；`LENS_GRAD_NY`）。 */
export const LENS_DROPLET_GRAD_BASE = 1.1;
export const LENS_DROPLET_GRAD_NY = 0.08;
/** 负 delta 钳位（WGSL `LENS_DARK_CLAMP`）：每通道 ≥ −base×0.30 → 结构上不会出现整块黑珠。 */
export const LENS_DROPLET_DARK_CLAMP = 0.3;
/** 核心权重软边（WGSL `LENS_CORE_SOFT`）：lensW = smoothstep(0, 0.55, nz) → 滴内主体全权重、外缘经 cov 形状 AA 归零。 */
export const LENS_DROPLET_CORE_SOFT = 0.55;
/** 鱼眼缩小采样系数 K（WGSL `LENS_ZOOM_PULL`）：K = 2 > 1 → 滴内按 rel×K 向滴心外围取材（收进周围一大圈背景）。 */
export const LENS_DROPLET_ZOOM_PULL = 2;
/** 折射偏移像素上限（@1080p；WGSL `LENS_REFR_MAX_PX`；≥ REFRACTION_PX×DOME_SLOPE=11.96 → 仅护栏）。 */
export const LENS_DROPLET_REFR_MAX_PX = 12;
/** 原景基色 3-tap 对角轻模糊半径（px @1080p；WGSL `LENS_BLUR_PX`）。 */
export const LENS_DROPLET_BLUR_PX = 2.2;
/** 柔主高光指数 / 增益（WGSL `LENS_SPEC_POW/GAIN`）：pow 28 半径约为旧 pow 64 的 2 倍、边缘更柔。 */
export const LENS_DROPLET_SPEC_POW = 28;
export const LENS_DROPLET_SPEC_GAIN = 0.8;
/** 弱二次反射点指数 / 增益（WGSL `LENS_SPEC2_POW/GAIN`）：位于主高光对侧（右下），更小更弱。 */
export const LENS_DROPLET_SPEC2_POW = 42;
export const LENS_DROPLET_SPEC2_GAIN = 0.32;
/** Fresnel 边缘亮环指数 / 增益（WGSL `LENS_RIM_POW/FRESNEL_GAIN`）：R3 环稍粗更亮（外侧约 20% 半径）。 */
export const LENS_DROPLET_RIM_POW = 2.2;
export const LENS_DROPLET_FRESNEL_GAIN = 0.85;
/** 流痕列数 / 行周期（屏高单位；WGSL `LENS_STREAK_COLS/ROWS`）。 */
export const LENS_DROPLET_STREAK_COLS = 10;
export const LENS_DROPLET_STREAK_ROWS = 3.5;
/** 流痕头珠半径范围（屏高单位；WGSL `LENS_STREAK_RMIN/RMAX`）。 */
export const LENS_DROPLET_STREAK_RADIUS_MIN = 0.004;
export const LENS_DROPLET_STREAK_RADIUS_MAX = 0.0075;
/** 流痕列占用概率范围（WGSL `LENS_STREAK_DENS_LO/HI`）。 */
export const LENS_DROPLET_STREAK_DENSITY_MIN = 0.08;
export const LENS_DROPLET_STREAK_DENSITY_MAX = 0.55;
/** 尾珠串（去蝌蚪拖尾）：间距（×头半径）、两颗尾珠横径因子、椭圆纵径比、随机缺席门限（WGSL `LENS_STREAK_TAIL_*`）。 */
export const LENS_DROPLET_STREAK_TAIL_GAP = 2.2;
export const LENS_DROPLET_STREAK_TAIL_RX1 = 0.55;
export const LENS_DROPLET_STREAK_TAIL_RX2 = 0.38;
export const LENS_DROPLET_STREAK_TAIL_ELONG = 1.25;
export const LENS_DROPLET_STREAK_TAIL_GATE1 = 0.35;
export const LENS_DROPLET_STREAK_TAIL_GATE2 = 0.65;

/** 与 WGSL 字面值一致的 2π 近似（WGSL 内写 6.2832；不用 Math.PI*2 以保持同式）。 */
const LENS_TAU_FIXED = 6.2832;

function lensFrac(x: number): number {
  return x - Math.floor(x);
}

function lensMix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** 正弦哈希（与 WGSL `lensHash21` 同式）：确定性、值域 [0, 1)。 */
export function lensHash21(x: number, y: number): number {
  return lensFrac(Math.sin(x * 127.1 + y * 311.7) * 43758.5453123);
}

/** 单个网格单元在某一时刻的水滴状态（半径 / 偏移均为格单位，格边长 = 1）。 */
export interface LensDropletCell {
  /** 该格此刻是否可见（占用概率 gate × 生命周期包络 gate）。 */
  present: boolean;
  /** 滴心相对格心的横向偏移（格单位）。 */
  offsetX: number;
  /** 滴心相对格心的纵向偏移（格单位；屏幕向下为正，含生命周期后半段的下滑）。 */
  offsetY: number;
  /** 当前半径（格单位；absent 时为 0）。 */
  radius: number;
  /** 生命周期相位 0..1。 */
  life: number;
  /** 生命周期包络（淡入 → 停留 → 淡出）0..1。 */
  envelope: number;
}

/**
 * 珠滴网格布局（纯函数，WGSL `lensBeads` 的 CPU 镜像）：
 * - 确定性：同 (cellX, cellY, timeSec, intensity) → 同结果；
 * - 有界：present 时 |offsetX| ≤ OFFSET+WOBBLE、offsetY ∈ [−(OFFSET+WOBBLE), OFFSET+WOBBLE+SLIDE]、
 *   radius ∈ [RMIN·0.62·0.74, RMAX]；偏移 + 抖动 + 下滑 + 半径 ≤ 0.48 格 < 0.5 格（不跨格被裁）；
 * - 随强度：占格概率从 DENSITY_MIN 线性升到 DENSITY_MAX，尺寸因子 0.62→1.0；
 * - 随时间：相位不同步地淡入淡出 / 微抖动 / 下滑（timeSec 单调推进时同一格会运动）。
 */
export function lensDropletCell(
  cellX: number,
  cellY: number,
  timeSec: number,
  intensity: number,
): LensDropletCell {
  const inten = clampNum(intensity, 0, 1, 0);
  const t = typeof timeSec === 'number' && Number.isFinite(timeSec) ? timeSec : 0;
  const ix = Math.floor(Number.isFinite(cellX) ? cellX : 0);
  const iy = Math.floor(Number.isFinite(cellY) ? cellY : 0);
  const h0 = lensHash21(ix + 0.13, iy + 7.31);
  const h1 = lensHash21(ix + 11.7, iy + 1.93);
  const h2 = lensHash21(ix + 4.21, iy + 19.3);
  const h3 = lensHash21(ix + 23.9, iy + 5.11);
  const h4 = lensHash21(ix + 8.67, iy + 31.7);
  const density = lensMix(LENS_DROPLET_BEAD_DENSITY_MIN, LENS_DROPLET_BEAD_DENSITY_MAX, inten);
  const life = lensFrac(t * (0.045 + 0.05 * h1) + h2);
  const envelope = lensSmoothstep(0, 0.14, life) * (1 - lensSmoothstep(0.8, 1, life));
  const present = h0 <= density && envelope > 0.001;
  if (!present) {
    return { present: false, offsetX: 0, offsetY: 0, radius: 0, life, envelope };
  }
  const size = 0.62 + 0.38 * inten;
  const radius = lensMix(LENS_DROPLET_BEAD_RADIUS_MIN, LENS_DROPLET_BEAD_RADIUS_MAX, Math.sqrt(h3)) * size * (0.74 + 0.26 * envelope);
  const slide = lensSmoothstep(0.55, 1, life) * LENS_DROPLET_BEAD_SLIDE_MAX * (0.35 + 0.65 * h4);
  const wobbleX = Math.sin(t * 0.7 + h3 * LENS_TAU_FIXED) * LENS_DROPLET_BEAD_WOBBLE;
  const wobbleY = Math.cos(t * 0.53 + h4 * LENS_TAU_FIXED) * LENS_DROPLET_BEAD_WOBBLE;
  const offsetX = (h1 - 0.5) * 2 * LENS_DROPLET_BEAD_OFFSET_MAX + wobbleX;
  const offsetY = (h2 - 0.5) * 2 * LENS_DROPLET_BEAD_OFFSET_MAX + wobbleY + slide;
  return { present: true, offsetX, offsetY, radius, life, envelope };
}

/**
 * 圆顶法线（纯函数，WGSL 珠滴 / 流痕头部同式）：输入为归一化局部坐标 (rx, ry)（|r| < 1 在滴内）。
 * 返回单位向量 [nx, ny, nz]（长度 1）；|r| ≥ 1 或非有限输入返回 [0, 0, 0]（滴外无穹顶）。
 */
export function lensDomeNormal(rx: number, ry: number): [number, number, number] {
  if (!Number.isFinite(rx) || !Number.isFinite(ry)) return [0, 0, 0];
  const rr = rx * rx + ry * ry;
  if (rr >= 1) return [0, 0, 0];
  const nx = rx * LENS_DROPLET_DOME_SLOPE;
  const ny = ry * LENS_DROPLET_DOME_SLOPE;
  const nz = Math.sqrt(Math.max(1 - (nx * nx + ny * ny), 0));
  return [nx, ny, nz];
}

// ── 构造选项 ──────────────────────────────────────────────────────────────────

export interface LensDropletsOptions {
  /** 初始强度 0..1（缺省 0：未喂强度不渲染、不分配任何 GPU 资源）。 */
  intensity?: number;
  /** 1080p 基准最大折射偏移像素（缺省 LENS_DROPLET_REFRACTION_PX = 13；钳 [0, 32]）。 */
  refractionPx?: number;
  /** 流痕层强度 0..1（缺省 1；0 = 只留珠滴，不画长条流痕）。 */
  streakAmount?: number;
}

/**
 * LensDroplets – 镜头雨滴特效（IPass；缺省 'post' 层）。用法见文件头注释。
 */
export class LensDroplets implements IPass {
  readonly label = 'LensDroplets';
  /** 缺省 'post' 层：TAA resolve 之后、色调映射之前（与 FogEffect / LightningEffect 同域）。 */
  readonly taaLayer = 'post' as const;
  show = true;

  private readonly _context: Context | null;
  private _targetFormat: GPUTextureFormat;
  private _pipeline: GPURenderPipeline | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _sampler: GPUSampler | null = null;
  private _boundSource: GPUTextureView | null = null;
  private _historyGetter: (() => GPUTextureView | null) | null = null;
  private readonly _uniform: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(LENS_DROPLETS_UNIFORM_BYTES));
  private _intensity = 0;
  private _refractionPx: number = LENS_DROPLET_REFRACTION_PX;
  private _streakAmount = 1;
  private _width = 0;
  private _height = 0;
  private _timeOverride: number | null = null;
  private _elevationDot = 1;
  private _hasElevation = false;
  private _failed = false;
  private _destroyed = false;

  /** 构造期只存引用，不触碰 GPU device、不分配任何资源。 */
  constructor(context: Context | null, options?: LensDropletsOptions) {
    this._context = context;
    this._targetFormat = context?.preferredFormat ?? 'rgba16float';
    if (options) {
      if (options.intensity !== undefined) this.setIntensity(options.intensity);
      if (options.refractionPx !== undefined) {
        this._refractionPx = clampNum(options.refractionPx, 0, 32, LENS_DROPLET_REFRACTION_PX);
      }
      if (options.streakAmount !== undefined) this._streakAmount = clampNum(options.streakAmount, 0, 1, 1);
    }
  }

  /** 当前强度 0..1（0 = execute 零编码早退）。 */
  get intensity(): number {
    return this._intensity;
  }

  /** 设置强度（钳 [0, 1]；非有限 → 0）。W 轨每帧喂 `lensDropletIntensity(...)` 的结果。 */
  setIntensity(v: number): void {
    this._intensity = clampNum(v, 0, 1, 0);
  }

  /** 最近一次 `updateCamera` 得到的相机仰角余弦（仰视 > 0；无有效相机信息时 1）。 */
  get cameraElevationDot(): number {
    return this._elevationDot;
  }

  /**
   * 便捷入口：按 `lensDropletIntensity({ rainIntensity, snowIntensity?, elevationDot? })` 直接设强度
   * 并返回结果。未显式给 elevationDot 时用 `updateCamera` 最近一次存下的相机仰角（Scene 每帧自动
   * 调用 updateCamera）；尚无相机信息时按缺省 1（全暴露）。`null` → 强度 0。
   */
  setWeatherInfluence(input: LensDropletInput | null | undefined): number {
    if (!input) {
      this.setIntensity(0);
      return 0;
    }
    const elevationDot = input.elevationDot !== undefined
      ? input.elevationDot
      : (this._hasElevation ? this._elevationDot : undefined);
    this.setIntensity(lensDropletIntensity({
      rainIntensity: input.rainIntensity,
      snowIntensity: input.snowIntensity,
      elevationDot,
    }));
    return this._intensity;
  }

  /** 注入确定性时间（秒）；传 null / 非有限恢复用 `execute` 的 time。 */
  setTimeOverride(timeSec: number | null): void {
    this._timeOverride = typeof timeSec === 'number' && Number.isFinite(timeSec) ? timeSec : null;
  }

  /** 当前时间覆盖值（null = 用 execute 的 time）。 */
  get timeOverride(): number | null {
    return this._timeOverride;
  }

  /**
   * IPass 协议：每帧相机注入。只记录相机仰角余弦 `dot(normalize(direction), normalize(position))`
   * 供 `setWeatherInfluence` 使用，不写 GPU；缺字段 / 零向量 / 非有限的测试桩安全退化（仰角回退 1）。
   */
  updateCamera(camera: LensDropletsCameraLike): void {
    const p = camera?.position;
    const d = camera?.direction;
    if (!p || !d) {
      this._elevationDot = 1;
      this._hasElevation = false;
      return;
    }
    const pn = Math.hypot(p.x, p.y, p.z);
    const dn = Math.hypot(d.x, d.y, d.z);
    if (!Number.isFinite(pn) || !Number.isFinite(dn) || pn <= 1e-12 || dn <= 1e-12) {
      this._elevationDot = 1;
      this._hasElevation = false;
      return;
    }
    this._elevationDot = clampNum((p.x * d.x + p.y * d.y + p.z * d.z) / (pn * dn), -1, 1, 1);
    this._hasElevation = true;
  }

  /** IPass 可选协议：画布尺寸（像素偏移 / 网格密度随屏高缩放）。只记录宽高，不重建 GPU 资源。 */
  resize(width: number, height: number): void {
    if (typeof width === 'number' && Number.isFinite(width) && width > 0) this._width = Math.floor(width);
    if (typeof height === 'number' && Number.isFinite(height) && height > 0) this._height = Math.floor(height);
  }

  /**
   * 注入折射源 getter（`() => scene.sceneColorHistory`）：每帧 execute 惰性求值；
   * 返回 null（后处理关闭 / 未就绪）→ 本帧零编码早退；视图身份变化才重建 bind group。
   */
  setSourceHistory(getter: (() => GPUTextureView | null) | null): void {
    this._historyGetter = getter;
  }

  /** `setSourceHistory` 的别名（照 `OceanFFTWater.bindSceneHistory` 命名风格）。 */
  bindSceneHistory(source: (() => GPUTextureView | null) | null): void {
    this.setSourceHistory(source);
  }

  /**
   * TargetFormatAware 协议（tests/effect/targetFormatProtocol.spec.ts 守卫）：目标格式变化时只把
   * 管线置空，下一帧 prepare()/execute 惰性重建；UBO / BGL / 采样器 / bind group 不动。同格式幂等早退，
   * 未 prepare 时不分配任何资源。
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || this._failed || format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  /** 幂等惰性初始化（UBO / 采样器 / BGL / 管线）。失败置闸 `_failed` 并 console.error，之后不再重试。 */
  prepare(): void {
    if (this._destroyed || this._failed || this._pipeline) return;
    if (!this._context?.device) return;
    try {
      this._prepare();
    } catch (e) {
      this._failed = true;
      console.error('[LensDroplets] 初始化失败，效果已禁用:', e);
      this._releaseGpu();
    }
  }

  private _prepare(): void {
    const ctx = this._context;
    if (!ctx?.device) return;
    const device = ctx.device;
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'LensDroplets.UBO',
        size: LENS_DROPLETS_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._sampler) {
      this._sampler = device.createSampler({
        label: 'LensDroplets.LinearSampler',
        minFilter: 'linear',
        magFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'LensDroplets.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
    }
    this._buildPipeline();
  }

  private _buildPipeline(): void {
    const ctx = this._context;
    const bgl = this._bgl;
    if (!ctx?.device || !bgl) return;
    const device = ctx.device;
    const module = device.createShaderModule({ label: 'LensDroplets.WGSL', code: LENS_DROPLETS_SHADER });
    const layout = device.createPipelineLayout({ label: 'LensDroplets.PL', bindGroupLayouts: [bgl] });
    this._pipeline = device.createRenderPipeline({
      label: 'LensDroplets.Pipeline',
      layout,
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{
          format: this._targetFormat,
          // R4 纯加色（dst 原样保留 100%）：输出 deltaRefr + hl、alpha=0；alpha 槽 zero/one 保持目标 alpha 不变。
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  /** 折射源视图身份变化才重建 bind group（身份不变零开销）。 */
  private _ensureBindGroup(source: GPUTextureView): void {
    if (this._bindGroup && this._boundSource === source) return;
    const device = this._context?.device;
    if (!device || !this._bgl || !this._uniformBuffer || !this._sampler) return;
    this._bindGroup = device.createBindGroup({
      label: 'LensDroplets.BG',
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: source },
        { binding: 2, resource: this._sampler },
      ],
    });
    this._boundSource = source;
  }

  private _releaseGpu(): void {
    this._uniformBuffer?.destroy();
    this._uniformBuffer = null;
    this._bindGroup = null;
    this._boundSource = null;
    this._bgl = null;
    this._sampler = null;
    this._pipeline = null;
  }

  /** 释放 GPU 资源（幂等；之后 prepare / execute 均为空操作）。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._releaseGpu();
    this._historyGetter = null;
  }

  /**
   * 渲染一帧镜头雨滴。首行按强度早退（零编码命令：不取源、不 prepare、不写 uniform、不碰 encoder）；
   * 其次要求 show 且 history getter 返回非空视图。真正绘制：patch UBO(8 floats) → writeBuffer →
   * beginRenderPass(loadOp 'load'/store) → setPipeline / setBindGroup(0) / draw(3) / end。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed || this._failed) return;
    const inten = this._intensity;
    if (!(inten > 0)) return; // 强度 0 → 零开销早退（不分配任何 GPU 资源）
    if (!this.show) return;
    const ctx = this._context;
    if (!ctx?.device) return;
    const source = this._historyGetter?.() ?? null;
    if (!source) return; // history 不可用（后处理关闭 / 未就绪）→ 本帧不画
    if (!this._pipeline) this.prepare();
    if (this._failed || !this._pipeline) return;
    this._ensureBindGroup(source);
    if (!this._bindGroup || !this._uniformBuffer) return;

    const t = this._timeOverride !== null ? this._timeOverride : (Number.isFinite(time) ? time : 0);
    const w = this._width > 0 ? this._width : (ctx.drawingBufferWidth > 0 ? ctx.drawingBufferWidth : 1920);
    const h = this._height > 0 ? this._height : (ctx.drawingBufferHeight > 0 ? ctx.drawingBufferHeight : 1080);
    const d = this._uniform;
    d[0] = inten;
    d[1] = t;
    d[2] = w / h;
    d[3] = this._refractionPx;
    d[4] = w;
    d[5] = h;
    d[6] = this._streakAmount;
    d[7] = 0;
    ctx.device.queue.writeBuffer(this._uniformBuffer, 0, d);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3);
    pass.end();
  }
}


