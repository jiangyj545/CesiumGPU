import type { IPass } from '../scene/passes/IPass';
import type { Context } from '../renderer/Context';
import { Cartographic } from '../math/Cartographic';
import { Cartesian3 } from '../math/Cartesian3';
import { enuBasisFromNormalizedEcef, type WeatherEnuBasis } from './WeatherMath';
import {
  LIGHTNING_BOLT_CORE_COLOR,
  LIGHTNING_BOLT_CORE_FALLOFF,
  LIGHTNING_BOLT_CORE_GAIN,
  LIGHTNING_BOLT_CORE_HALF_PX,
  LIGHTNING_BOLT_GLOW_COLOR,
  LIGHTNING_BOLT_GLOW_FALLOFF,
  LIGHTNING_BOLT_GLOW_GAIN,
  LIGHTNING_BOLT_GLOW_HALF_PX,
  LIGHTNING_BOLT_INSTANCE_BYTES,
  LIGHTNING_BOLT_INSTANCE_FLOATS,
  LIGHTNING_BOLT_MAX_INSTANCES,
  LIGHTNING_BOLT_SHADER,
  LIGHTNING_BOLT_UBO_BYTES,
  LIGHTNING_BOLT_UBO_FLOATS,
} from '../shaders/LightningBoltShader';

/**
 * LightningBolt — 闪电本体（天气 W6 · 波 D 轨 B；实现 IPass + TargetFormatAware 协议）。
 *
 * 大白话：CPU 先算出一道闪电的「折线 + 分叉」（中点位移，WGSL 做不了递归）和一组「先导弱慢 + 2–4 次强回击」的时间表；
 * 渲染时把每段折线画成始终朝向屏幕的细亮带（冷白细核 + 蓝白外辉光），用只读 G-Buffer 深度做地形遮挡，
 * 每次回击把整条闪电的亮度拉起再衰减。它自己带随机数生成器，绝不碰 LightningEffect 的 rng / 包络。
 *
 * 坐标口径（与 Weather.ts 锚定雨雪同范式）：
 *  - 落点在 CPU 上由相机视锥前方 1.5–6 km 的随机方向选定，地面高程取 `scene.sampleTerrainHeight(lon, lat)`（拿不到 / 非有限 → 0）；
 *  - `generateLightningBolt` 的折线顶点是**落点锚点局部 ENU 的米坐标**（x 东 / y 北 / z 天，相对地面落点）；打包实例时用
 *    `placement.basis`（真东北天单位向量，归一化 ECEF 轴系）旋到**世界 ECEF 轴**的米偏移 `east·pE + north·pN + up·pU`，
 *    UBO `camRel` 同系 = `(cam − origin)·E` 的三个 ECEF 分量；着色器「相机相对投影」viewProjRel（平移列换成投影矩阵
 *    自己的第 4 列）贴 `aPos − camRel` 即得真实世界方向的相机相对米偏移，只乘米级小量、不把归一化 ECEF 当米。
 *    （真机教训：两边都留在 ENU 轴而 viewProjRel 是世界轴 → 折线被投到视锥外，整条不可见；见 spec 的投影回归用例。）
 *  - 顶端高度 ≤ 云底（`bottomM`，缺省 3900 m；可直接给数或给返回它的函数）：几何竖向跨度 = 云底高 − 地面高。
 * 渲染层：不声明 `taaLayer` → EffectManager 按 `'post'` 层执行（TAA resolve 之后、色调映射之前，线性 HDR 目标），
 * 瞬时闪光不进 TAA 历史、不留拖尾残影。`execute` 在无活闪光（flashLevel ≤ 0.001）时零编码命令早退。
 * GPU 资源一律在 `prepare()` 惰性创建（构造只存值：桩场景 / 测试构造期不碰 device）。
 *
 * 六属性：状态 = rng / 当前几何 / 时间表 / 强度；转移 = strike → step/autoStep 推进 → 衰减完失活；
 * 前置条件 = 相机 / 地形 / 参数净化；后置条件 = flashLevel ∈ [0,1]、lastStrikeOriginEcef 归一化 ECEF、onStrike 同步一次；
 * 不变量 = 折线端点不漂移、确定性、无 NaN、单闪实例数 ≤ 上限；活性 = 每次 strike 后至多 0.6 s 内必然衰减到 0 并停止编码。
 */

/** 云底缺省高度（椭球高，米；= VolumetricClouds 缺省 bottomM）。几何顶端不超过云底。 */
export const BOLT_DEFAULT_BOTTOM_M = 3900;
/** 落点距相机的 3D 距离范围（米；视锥前方）。 */
export const BOLT_MIN_DISTANCE_M = 1500;
export const BOLT_MAX_DISTANCE_M = 6000;
/** 落点地面到云底的净空下限（米）：地形贴着云底时放弃几何（仍照常计时 / 回调 / 云方位照明）。 */
export const BOLT_MIN_HEIGHT_M = 80;
/** autoStep 每帧推进上限（秒；防切后台回来一大跳）。 */
export const BOLT_AUTO_STEP_MAX_DT = 0.1;
/** 落点在画面内的横向范围：占横向半视场的比例（±0.62 → 不贴边，偏向画面内）。 */
export const BOLT_FRAME_LATERAL_FRAC = 0.62;
/** 分支末端亮度衰减（沿枝从根部到梢部线性降到此比例：gain × (1 − fade·u)）。 */
export const BOLT_BRANCH_TIP_FADE = 0.45;
/** 各级折线的条带宽度倍率（主闪 / 一级分支 / 二级分支）。 */
export const BOLT_WIDTH_SCALE_BY_LEVEL: readonly [number, number, number] = [1.0, 0.82, 0.64];
/** 中点位移竖向抖动系数（横向锯齿为主、竖向抖动收窄到 35%）。 */
export const BOLT_VERTICAL_JITTER = 0.35;
/**
 * 显式 `strike({ seed })` 时「落点」用独立确定性子流的派生盐（D6b 修复）：
 * `placementRng = createLightningRng((seed ^ BOLT_PLACEMENT_SEED_SALT) >>> 0)` —— 同 seed + 同相机/地形/云底 →
 * 落点、几何、时间表逐位一致；且**不消耗**实例自带 rng（自然自动雷击不传 seed 时仍用实例 rng，序列不变）。
 */
export const BOLT_PLACEMENT_SEED_SALT = 0x9e3779b9;

/** mulberry32 种子 PRNG（自带、可注入；与 LightningEffect 的 rng 完全独立）。 */
export function createLightningRng(seed: number): () => number {
  let a = (Number.isFinite(seed) ? Math.floor(seed) : 0) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 由主种子 + 盐派生独立子流（主闪几何 / 分支 / 时间表各用各的流 → 改一个不影响另一个的随机序列）。 */
function deriveSeed(seed: number, salt: number): number {
  let h = ((Number.isFinite(seed) ? Math.floor(seed) : 0) >>> 0) ^ salt;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

// ── 多闪时间表（先导 + 2–4 次回击）──────────────────────────────────────────────────────────

/** 单道闪的包络类型：`leader` 先导（弱、上升慢）/ `return` 回击（强、上升 4–8 ms）。 */
export type BoltStrokeKind = 'leader' | 'return';

/** 单道闪：起始时刻 t0（秒，相对 strike）、上升时间 attack、指数衰减常数 decay、峰值振幅 amplitude（0..1）。 */
export interface BoltStroke {
  readonly kind: BoltStrokeKind;
  readonly t0: number;
  readonly attack: number;
  readonly decay: number;
  readonly amplitude: number;
}

/** 一次 `strike()` 的时间表（纯函数 `buildStrokeSchedule(seed)` 的产物）。 */
export interface BoltSchedule {
  readonly seed: number;
  /** 第 0 道恒为先导，其后为回击（2–4 道）。 */
  readonly strokes: BoltStroke[];
  readonly returnCount: number;
  /** 总时长（秒）：所有道的包络完全归零的最晚时刻；恒落在 [0.25, 0.6]。 */
  readonly durationSec: number;
}

/** 包络尾部截断：dt − attack = decay × K 时归零（此时纯指数已衰到 e^-3.6 ≈ 2.7%，再乘平滑渐隐到 0）。 */
export const BOLT_STROKE_TAIL_K = 3.6;
/** 回击起始间隔（相邻两道回击的 t0 差，秒）：60–120 ms。 */
export const BOLT_RETURN_GAP_MIN_SEC = 0.06;
export const BOLT_RETURN_GAP_MAX_SEC = 0.12;
/** 一次闪的总时长范围（秒）。 */
export const BOLT_MIN_DURATION_SEC = 0.25;
export const BOLT_MAX_DURATION_SEC = 0.6;

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep01(a: number, b: number, x: number): number {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}

/**
 * 生成一次闪的多闪时间表（确定性纯函数：同 seed 同结果；不读任何外部 rng / 时钟）。
 * 结构：先导（t = 0，弱 0.10–0.18、慢 35–50 ms 上升）+ 2–4 次回击（首道最强 0.88–1.0，其后每道 × 0.68–0.82 严格递减；
 * 上升 4–8 ms；起始间隔 60–120 ms）；每道衰减常数 40–60 ms（受限使最后一道收尾时刻 ≤ 0.6 s）。
 * 总时长 durationSec = max(每道 t0 + attack + decay × 3.6) ∈ [0.25, 0.6]。
 */
export function buildStrokeSchedule(seed: number): BoltSchedule {
  const s = Number.isFinite(seed) ? Math.floor(seed) >>> 0 : 0;
  const rng = createLightningRng(deriveSeed(s, 0xc2b2ae35));
  const returnCount = 2 + Math.floor(rng() * 3); // 2..4
  const leader: BoltStroke = {
    kind: 'leader', t0: 0,
    attack: 0.035 + rng() * 0.015,
    decay: 0.045,
    amplitude: 0.10 + rng() * 0.08,
  };
  const starts: number[] = [];
  let t = 0.05 + rng() * 0.015;
  starts.push(t);
  for (let i = 1; i < returnCount; i++) {
    t += BOLT_RETURN_GAP_MIN_SEC + rng() * (BOLT_RETURN_GAP_MAX_SEC - BOLT_RETURN_GAP_MIN_SEC);
    starts.push(t);
  }
  const amps: number[] = [0.88 + rng() * 0.12];
  for (let i = 1; i < returnCount; i++) amps.push(amps[i - 1] * (0.68 + rng() * 0.14));
  const strokes: BoltStroke[] = [leader];
  for (let i = 0; i < returnCount; i++) {
    const t0 = starts[i];
    const attack = 0.004 + rng() * 0.004;
    const decayWanted = 0.04 + rng() * 0.02; // 0.040..0.060
    // 收尾不超过 BOLT_MAX_DURATION_SEC：每道的 decay 上限 = (0.6 − attack − t0) / 3.6（最紧的最后一道仍 ≥ 0.046 > 0.040）
    const decayCap = (BOLT_MAX_DURATION_SEC - attack - t0) / BOLT_STROKE_TAIL_K;
    const decay = Math.min(decayWanted, decayCap);
    strokes.push({ kind: 'return', t0, attack, decay, amplitude: amps[i] });
  }
  let durationSec = 0;
  for (const st of strokes) durationSec = Math.max(durationSec, st.t0 + st.attack + st.decay * BOLT_STROKE_TAIL_K);
  return { seed: s, strokes, returnCount, durationSec };
}

/** 单道闪在时刻 t（秒，相对 strike）的包络值：attack 段线性上升到 amplitude，随后指数衰减并在尾部平滑归零。 */
export function boltStrokeEnvelope(stroke: BoltStroke, t: number): number {
  const dt = t - stroke.t0;
  if (!(dt >= 0)) return 0;
  if (dt < stroke.attack) return stroke.amplitude * (dt / stroke.attack);
  const u = dt - stroke.attack;
  const tail = stroke.decay * BOLT_STROKE_TAIL_K;
  if (u >= tail) return 0;
  const fade = 1 - smoothstep01(0.75 * tail, tail, u);
  return stroke.amplitude * Math.exp(-u / stroke.decay) * fade;
}

/**
 * 整条闪电在时刻 t 的几何发光强度 0..1：各道包络之和 × strength（钳到 [0,1]）。
 * 回击峰值 > 先导峰值；t < 0 或超过时间表总时长为 0（活性：必然归零）。
 */
export function lightningBoltFlashLevel(schedule: BoltSchedule, t: number, strength: number = 1): number {
  const k = typeof strength === 'number' && Number.isFinite(strength) ? clamp01(strength) : 0;
  if (!(t >= 0) || k <= 0) return 0;
  let sum = 0;
  for (const st of schedule.strokes) sum += boltStrokeEnvelope(st, t);
  return clamp01(sum * k);
}

// ── 折线几何（中点位移，CPU 纯函数）────────────────────────────────────────────────────────

type Vec3Mut = [number, number, number];

/** 一条折线（主闪 / 一级分支 / 二级分支）。`points` 为锚点局部 ENU 米（x 东 / y 北 / z 天，相对落点 endM）。 */
export interface LightningPolyline {
  /** xyz 交错；主闪 [0..2] = startM（顶端，云底）、末三点 = endM（地面落点），生成后不再改动。 */
  readonly points: Float32Array<ArrayBuffer>;
  /** 折线弧长（米）。 */
  readonly lengthM: number;
  /** 相对主闪的亮度权重（主闪 = 1；一级分支 0.42–0.62；二级分支 = 父枝 × 0.55–0.75）。 */
  readonly energy: number;
  /** 0 = 主闪，1 = 一级分支，2 = 二级分支。 */
  readonly level: 0 | 1 | 2;
  /** 父折线在 `branches` 里的下标（主闪 = −1）。 */
  readonly parent: number;
  /** 从父折线弧长的该比例处出发（0..1；主闪 = 0）。 */
  readonly attachT: number;
}

/** `generateLightningBolt(seed, opts)` 的返回：主闪 + 一级分支（+ 二级分支）折线集合。 */
export interface LightningBoltGeometry {
  readonly seed: number;
  /** 主闪中点位移级数（缺省 7，钳到 1..10；设计区间 6–8）。 */
  readonly levels: number;
  /** 主闪顶端（云底；局部 ENU 米，相对 endM）。 */
  readonly startM: readonly [number, number, number];
  /** 主闪底端（地面落点；= [0, 0, 0]）。 */
  readonly endM: readonly [number, number, number];
  /** 折线列表：`branches[0]` 恒为主闪。 */
  readonly branches: LightningPolyline[];
  /** 一级分支条数（缺省 2–3，钳到 0..4）。 */
  readonly branchCount: number;
  /** 二级分支条数（0..branchCount）。 */
  readonly secondaryCount: number;
  /** 全部折线的线段总数。 */
  readonly segmentCount: number;
  /** 全部折线的弧长之和（米）。 */
  readonly totalLengthM: number;
}

/** `generateLightningBolt(seed, opts)` 选项（全部可选；缺省值 → 7 级主闪、2–3 条一级分支、5–6 级分支）。 */
export interface LightningBoltGenOptions {
  /** 主闪中点位移级数（1..10；缺省 7）。 */
  levels?: number;
  /** 一级分支条数（0..4；缺省按种子取 2–3）。 */
  branches?: number;
  /** 二级分支总条数上限（0..4）；缺省按种子对每条一级分支以约 60% 概率带一条。 */
  secondary?: number;
  /** 分支中点位移级数（2..8；缺省按种子取 5–6）。 */
  branchLevels?: number;
  /** 主闪竖向跨度（米；缺省 3900）。 */
  heightM?: number;
  /** 主闪中点位移粗糙度（首段偏移幅度 = 当前段长 × roughness；缺省 0.16，钳 ≤ 0.45）。 */
  roughness?: number;
  /** 分支中点位移粗糙度（缺省 0.17）。 */
  branchRoughness?: number;
  /** 顶端相对底端的横向漂移距离（米）；缺省 = heightM × (0.05..0.20) 随机方位。 */
  topDrift?: number;
}

/** 有限数取整并钳到 [lo, hi]（非有限 / 缺省用 fallback）。 */
function clampInt(v: number | undefined, lo: number, hi: number, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.round(v))) : fallback;
}

/**
 * 中点位移（迭代、逐级做，BFS 式）：每级对当前每条线段插入一个横向抖动的中点
 * （横向 jx/jy 各 ±seg·roughness，竖向 jz = ±seg·roughness·BOLT_VERTICAL_JITTER）。
 * 偏移幅度 ∝ 当前段长（段长每级减半 → 偏移随剩余长度衰减）；首尾端点原样保留（不漂移）。
 * 细化稳定（前缀级稳定）：先做第 0..L−1 级，再追加第 L 级 → 同一 seed 下 `levels = 6` 的每个顶点都原样保留在
 * `levels = 7, 8` 折线的偶数位（2^i 倍步长）上，新增级只在已有线段中间插点；每级只把线段替换成过非共线中点的两段
 * （三角不等式）→ 弧长随级数单调不减（几乎必然严格增）。
 */
function subdivideMidpoint(a: Vec3Mut, b: Vec3Mut, levels: number, roughness: number, rng: () => number): Float32Array<ArrayBuffer> {
  let pts: Vec3Mut[] = [[a[0], a[1], a[2]], [b[0], b[1], b[2]]];
  for (let lv = 0; lv < levels; lv++) {
    const next: Vec3Mut[] = [];
    for (let i = 0; i + 1 < pts.length; i++) {
      const p = pts[i], q = pts[i + 1];
      const seg = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
      const amp = seg * roughness;
      const jx = (rng() * 2 - 1) * amp;
      const jy = (rng() * 2 - 1) * amp;
      const jz = (rng() * 2 - 1) * amp * BOLT_VERTICAL_JITTER;
      next.push(p, [(p[0] + q[0]) * 0.5 + jx, (p[1] + q[1]) * 0.5 + jy, (p[2] + q[2]) * 0.5 + jz]);
    }
    next.push(pts[pts.length - 1]);
    pts = next;
  }
  const out = new Float32Array(pts.length * 3);
  for (let i = 0; i < pts.length; i++) {
    out[i * 3] = pts[i][0];
    out[i * 3 + 1] = pts[i][1];
    out[i * 3 + 2] = pts[i][2];
  }
  return out;
}

/** 折线弧长（米）。 */
export function lightningPolylineLength(points: Float32Array): number {
  let sum = 0;
  for (let i = 3; i < points.length; i += 3) {
    sum += Math.hypot(points[i] - points[i - 3], points[i + 1] - points[i - 2], points[i + 2] - points[i - 1]);
  }
  return sum;
}

/** 折线上弧长比例 t ∈ [0,1] 处的点与单位切向（沿点序方向，即顶端 → 落点方向）。 */
function polylineAt(points: Float32Array, t: number): { pos: Vec3Mut; tangent: Vec3Mut } {
  const n = points.length / 3;
  if (n < 2) return { pos: [points[0] ?? 0, points[1] ?? 0, points[2] ?? 0], tangent: [0, 0, -1] };
  const total = lightningPolylineLength(points);
  const target = clamp01(t) * total;
  let acc = 0;
  for (let i = 0; i + 1 < n; i++) {
    const o = i * 3;
    const dx = points[o + 3] - points[o], dy = points[o + 4] - points[o + 1], dz = points[o + 5] - points[o + 2];
    const seg = Math.hypot(dx, dy, dz);
    if (acc + seg >= target || i + 2 === n) {
      const u = seg > 1e-9 ? clamp01((target - acc) / seg) : 0;
      const inv = seg > 1e-9 ? 1 / seg : 0;
      return {
        pos: [points[o] + dx * u, points[o + 1] + dy * u, points[o + 2] + dz * u],
        tangent: [dx * inv, dy * inv, dz * inv],
      };
    }
    acc += seg;
  }
  return { pos: [points[points.length - 3], points[points.length - 2], points[points.length - 1]], tangent: [0, 0, -1] };
}

/** 把折线从原点按比例 k 缩放并平移到原点 pos（用于把分支长度精确调成目标弧长）。 */
function placeScaled(raw: Float32Array<ArrayBuffer>, k: number, pos: Vec3Mut): Float32Array<ArrayBuffer> {
  const out = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i += 3) {
    out[i] = pos[0] + raw[i] * k;
    out[i + 1] = pos[1] + raw[i + 1] * k;
    out[i + 2] = pos[2] + raw[i + 2] * k;
  }
  return out;
}

/** 归一化分支初始方向：父折线切向 + 水平横向外偏（随机方位 th、强度 reach），并保证整体朝下。 */
function branchDirection(tangent: Vec3Mut, th: number, reach: number, downBias: number): Vec3Mut {
  const dir: Vec3Mut = [
    tangent[0] + Math.cos(th) * reach,
    tangent[1] + Math.sin(th) * reach,
    Math.min(tangent[2] - downBias * 0.4, -downBias),
  ];
  const len = Math.hypot(dir[0], dir[1], dir[2]);
  if (len > 1e-9) { dir[0] /= len; dir[1] /= len; dir[2] /= len; } else { dir[0] = 0; dir[1] = 0; dir[2] = -1; }
  return dir;
}

/**
 * 程序化闪电几何（确定性纯函数：同 seed + 同 opts → 逐位相同结果；不读外部 rng / 时钟）。
 *  - 主闪：顶端 startM = [漂移 x, 漂移 y, heightM] → 底端 endM = [0, 0, 0]，`levels` 级中点位移（2^levels 段）；
 *  - 一级分支 2–3 条：从主闪弧长 30–70% 处出发，初始方向 = 主闪切向 + 水平横向外偏，长度 = 主闪弧长 30–60%；
 *  - 二级分支：约 60% 的一级分支自带一条，从该分支弧长 25–60% 处出发，长度 = 父枝 25–45%；级数比一级分支少一级。
 * 分支先生成再按目标弧长等比缩放（保持形状），保证长度比例精确落在区间内。
 */
export function generateLightningBolt(seed: number, opts: LightningBoltGenOptions = {}): LightningBoltGeometry {
  const s = Number.isFinite(seed) ? Math.floor(seed) >>> 0 : 0;
  const levels = clampInt(opts.levels, 1, 10, 7);
  const heightM = typeof opts.heightM === 'number' && Number.isFinite(opts.heightM) && opts.heightM > 0 ? opts.heightM : BOLT_DEFAULT_BOTTOM_M;
  const roughness = typeof opts.roughness === 'number' && Number.isFinite(opts.roughness) && opts.roughness > 0 ? Math.min(opts.roughness, 0.45) : 0.16;
  const branchRoughness = typeof opts.branchRoughness === 'number' && Number.isFinite(opts.branchRoughness) && opts.branchRoughness > 0
    ? Math.min(opts.branchRoughness, 0.45) : 0.17;
  const mainRng = createLightningRng(deriveSeed(s, 0x9e3779b9));
  // 顶（云底）相对地面落点的横向漂移：方位随机、距离 = 高度 × 5%..20%（斜劈感；端点一旦定下不再移动）
  const az = mainRng() * Math.PI * 2;
  const drift = typeof opts.topDrift === 'number' && Number.isFinite(opts.topDrift) && opts.topDrift >= 0
    ? opts.topDrift : heightM * (0.05 + mainRng() * 0.15);
  const endM: Vec3Mut = [0, 0, 0];
  const startM: Vec3Mut = [Math.cos(az) * drift, Math.sin(az) * drift, heightM];
  const mainPts = subdivideMidpoint(startM, endM, levels, roughness, mainRng);
  const mainLen = lightningPolylineLength(mainPts);
  const branches: LightningPolyline[] = [{ points: mainPts, lengthM: mainLen, energy: 1, level: 0, parent: -1, attachT: 0 }];

  const brRng = createLightningRng(deriveSeed(s, 0x85ebca6b));
  const branchCount = clampInt(opts.branches, 0, 4, 2 + Math.floor(brRng() * 2));
  const branchLevels = clampInt(opts.branchLevels, 2, 8, 5 + Math.floor(brRng() * 2));
  const secQuota = typeof opts.secondary === 'number' && Number.isFinite(opts.secondary) ? Math.max(0, Math.min(4, Math.floor(opts.secondary))) : -1;
  let secondaryCount = 0;
  for (let bi = 0; bi < branchCount; bi++) {
    const attachT = 0.30 + brRng() * 0.40; // 主闪弧长 30–70% 处
    const origin = polylineAt(mainPts, attachT);
    const targetLen = mainLen * (0.30 + brRng() * 0.30); // 30–60% 主闪弧长
    const dir = branchDirection(origin.tangent, brRng() * Math.PI * 2, 0.55 + brRng() * 0.60, 0.45);
    const raw = subdivideMidpoint([0, 0, 0], [dir[0] * targetLen, dir[1] * targetLen, dir[2] * targetLen], branchLevels, branchRoughness, brRng);
    const rawLen = lightningPolylineLength(raw);
    const pts = placeScaled(raw, rawLen > 1e-9 ? targetLen / rawLen : 1, origin.pos);
    const energy = 0.42 + brRng() * 0.20;
    const parentIdx = branches.length;
    branches.push({ points: pts, lengthM: targetLen, energy, level: 1, parent: 0, attachT });
    // 二级分支：缺省约 60% 概率带一条（每条一级分支至多一条）；opts.secondary 给定时按总数配额（每条一级分支至多一条）
    const wantsSecondary = secQuota < 0 ? brRng() < 0.6 : secondaryCount < secQuota;
    if (!wantsSecondary) continue;
    const attachT2 = 0.25 + brRng() * 0.35; // 一级分支弧长 25–60% 处
    const o2 = polylineAt(pts, attachT2);
    const targetLen2 = targetLen * (0.25 + brRng() * 0.20); // 25–45% 父枝弧长
    const dir2 = branchDirection(o2.tangent, brRng() * Math.PI * 2, 0.50 + brRng() * 0.60, 0.40);
    const raw2 = subdivideMidpoint([0, 0, 0], [dir2[0] * targetLen2, dir2[1] * targetLen2, dir2[2] * targetLen2], Math.max(2, branchLevels - 1), branchRoughness, brRng);
    const rawLen2 = lightningPolylineLength(raw2);
    const pts2 = placeScaled(raw2, rawLen2 > 1e-9 ? targetLen2 / rawLen2 : 1, o2.pos);
    branches.push({ points: pts2, lengthM: targetLen2, energy: energy * (0.55 + brRng() * 0.20), level: 2, parent: parentIdx, attachT: attachT2 });
    secondaryCount++;
  }
  let segmentCount = 0;
  let totalLengthM = 0;
  for (const b of branches) {
    segmentCount += Math.max(0, b.points.length / 3 - 1);
    totalLengthM += b.lengthM;
  }
  return {
    seed: s, levels,
    // 公开端点 = 实际折线的 f32 顶点（points[0..2] / 末三点）→ 「首尾端点不漂移」按 f32 逐位成立（不是 f64 原值）
    startM: [mainPts[0], mainPts[1], mainPts[2]],
    endM: [mainPts[mainPts.length - 3], mainPts[mainPts.length - 2], mainPts[mainPts.length - 1]],
    branches, branchCount, secondaryCount, segmentCount, totalLengthM,
  };
}

// ── 落点选取（相机视锥前方 1.5–6 km，地面取地形高程）─────────────────────────────────────────

/** 结构化相机子集（真实 Camera 满足；测试桩给出 position / direction / up / frustum 亦可）。 */
export interface BoltCameraLike {
  position: { readonly x: number; readonly y: number; readonly z: number };
  direction: { readonly x: number; readonly y: number; readonly z: number };
  up: { readonly x: number; readonly y: number; readonly z: number };
  frustum?: { readonly fov?: number; readonly aspectRatio?: number };
  viewProjectionMatrix?: { readonly values: ArrayLike<number> };
  projectionMatrix?: { readonly values: ArrayLike<number> };
}

/** 地形高程采样函数：经纬度（度）→ 椭球高（米）。 */
export type BoltTerrainSampler = (lonDeg: number, latDeg: number) => number;

/** 地形宿主（真实 Scene 满足：`sampleTerrainHeight(lonDeg, latDeg)` → 椭球高米，拿不到时返回 0）。 */
export interface BoltTerrainHost {
  sampleTerrainHeight?(lonDeg: number, latDeg: number): number;
}

/** `placeLightningStrike` 选项。 */
export interface LightningPlacementOptions {
  /** 云底高（椭球高，米；缺省 3900）。顶端不超过它。 */
  bottomM?: number;
  /** 地形高程采样；null / 缺省 → 地面高按 0 米。 */
  terrain?: BoltTerrainSampler | null;
  /** 3D 距离范围（米；缺省 1500–6000）。 */
  minDistanceM?: number;
  maxDistanceM?: number;
}

/** 一次落点选定的结果（锚点 = 地面落点；局部 ENU 基取该点的真东北天）。 */
export interface LightningStrikePlacement {
  /** 落点归一化 ECEF（与相机 position 同系；供云内方位照亮 / 事件）。 */
  readonly originEcef: readonly [number, number, number];
  /** 相机 → 落点的 3D 距离（米；目标区间 1500–6000，相机离地 > 6000 m 等几何上不可达时取实际值）。 */
  readonly distanceM: number;
  /** 落点地面椭球高（米；无地形采样 → 0）。 */
  readonly groundAltM: number;
  /** 闪电竖向跨度（米）= bottomM − groundAltM（可能 ≤ 0：地形贴着云底，调用方据此放弃几何）。 */
  readonly heightM: number;
  /** 顶端椭球高（米）= groundAltM + max(0, heightM) ≤ bottomM。 */
  readonly topAltM: number;
  /** 落点锚点局部 ENU 基（east / north / up，归一化 ECEF 单位向量）。 */
  readonly basis: WeatherEnuBasis;
  /** 相机在锚点 ENU 的坐标（米；诊断 / 对照）。 */
  readonly camRelEnuM: readonly [number, number, number];
}

function finite3(x: number, y: number, z: number): boolean {
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z);
}

/**
 * 选定一次闪电的落点（确定性由传入 rng 决定；纯 CPU、不碰 GPU）。
 *  - 方向：相机前向的水平分量 + 相机水平右向 × 横向偏移（偏移 ∈ ±0.62 横向半视场 → 落在画面内）；
 *  - 距离：先取 [min,max] 内随机的水平距离 → 落点经纬度 → 地形高程 → 贴地点；若 3D 距离越界，按
 *    sqrt(D² − Δh²) 修正水平距离后重采一次（地形高随之更新）；
 *  - 高度：地面 = terrain(lon, lat)（拿不到 / 非有限 → 0），顶端 = bottomM（竖向跨度 bottomM − 地面高）。
 * 相机缺失 / 非有限 → null（不抛错）。
 */
export function placeLightningStrike(
  camera: BoltCameraLike | null,
  rng: () => number,
  opts: LightningPlacementOptions = {},
): LightningStrikePlacement | null {
  if (camera === null || typeof camera !== 'object') return null;
  const pos = camera.position, dir = camera.direction, upIn = camera.up;
  if (!pos || !dir || !finite3(pos.x, pos.y, pos.z) || !finite3(dir.x, dir.y, dir.z)) return null;
  const fm = Math.hypot(dir.x, dir.y, dir.z);
  if (!(fm > 1e-9)) return null;
  const fx = dir.x / fm, fy = dir.y / fm, fz = dir.z / fm;
  // 相机基：right = normalize(cross(forward, up))；up = cross(right, forward)（与 WeatherFx.updateCamera 同式）。
  const enuC = enuBasisFromNormalizedEcef(pos.x, pos.y, pos.z);
  let rx = 0, ry = 0, rz = 0;
  if (upIn && finite3(upIn.x, upIn.y, upIn.z)) {
    rx = fy * upIn.z - fz * upIn.y;
    ry = fz * upIn.x - fx * upIn.z;
    rz = fx * upIn.y - fy * upIn.x;
    const rm = Math.hypot(rx, ry, rz);
    if (rm > 1e-9) { rx /= rm; ry /= rm; rz /= rm; } else { rx = 0; ry = 0; rz = 0; }
  }
  if (rx === 0 && ry === 0 && rz === 0) { rx = enuC.east[0]; ry = enuC.east[1]; rz = enuC.east[2]; }
  const dotV = (a: readonly [number, number, number], x: number, y: number, z: number): number => a[0] * x + a[1] * y + a[2] * z;
  // 相机局部 ENU 里的前向 / 右向水平分量
  let hfE = dotV(enuC.east as [number, number, number], fx, fy, fz);
  let hfN = dotV(enuC.north as [number, number, number], fx, fy, fz);
  let hl = Math.hypot(hfE, hfN);
  if (hl < 0.05) { hfE = 0; hfN = 1; hl = 1; } // 正俯视 / 正仰视退化：取正北为水平前向
  hfE /= hl; hfN /= hl;
  let hrE = dotV(enuC.east as [number, number, number], rx, ry, rz);
  let hrN = dotV(enuC.north as [number, number, number], rx, ry, rz);
  let rl = Math.hypot(hrE, hrN);
  if (rl < 0.05) { hrE = hfN; hrN = -hfE; rl = 1; } // right 水平投影退化：取前向右手垂线
  hrE /= rl; hrN /= rl;
  // 横向偏移：±0.62 横向半视场；前向 = 1（地面平面方向）
  const fr = camera.frustum;
  const fov = fr && typeof fr.fov === 'number' && Number.isFinite(fr.fov) && fr.fov > 0 && fr.fov < Math.PI ? fr.fov : Math.PI / 3;
  const aspect = fr && typeof fr.aspectRatio === 'number' && Number.isFinite(fr.aspectRatio) && fr.aspectRatio > 0 ? fr.aspectRatio : 16 / 9;
  const tanHalf = Math.tan(fov * 0.5);
  const tanX = aspect >= 1 ? tanHalf : tanHalf * aspect; // 横向半视场正切（fov 作用于较大边，与 Camera.tanHalfFovXY 同式）
  const lat = (rng() * 2 - 1) * BOLT_FRAME_LATERAL_FRAC * tanX;
  let de = hfE + hrE * lat, dn = hfN + hrN * lat;
  const dm = Math.hypot(de, dn);
  if (dm > 1e-9) { de /= dm; dn /= dm; } else { de = hfE; dn = hfN; }
  const E = Cartographic.EARTH_SCALE;
  const minD = typeof opts.minDistanceM === 'number' && Number.isFinite(opts.minDistanceM) && opts.minDistanceM > 0 ? opts.minDistanceM : BOLT_MIN_DISTANCE_M;
  const maxD = typeof opts.maxDistanceM === 'number' && Number.isFinite(opts.maxDistanceM) && opts.maxDistanceM >= minD ? opts.maxDistanceM : Math.max(minD, BOLT_MAX_DISTANCE_M);
  const sampler = typeof opts.terrain === 'function' ? opts.terrain : null;
  const bottomM = typeof opts.bottomM === 'number' && Number.isFinite(opts.bottomM) ? opts.bottomM : BOLT_DEFAULT_BOTTOM_M;
  const e = enuC.east, n = enuC.north;
  const carto = new Cartographic();
  const cart = new Cartesian3();
  const sampleAt = (distH: number): { alt: number; origin: [number, number, number] } => {
    const ce = de * distH, cn = dn * distH;
    // 候选点（公里级水平偏移，经度 / 纬度取自它；高度随后用地形高程替换）
    cart.x = (pos.x + (e[0] * ce + n[0] * cn) / E) * E;
    cart.y = (pos.y + (e[1] * ce + n[1] * cn) / E) * E;
    cart.z = (pos.z + (e[2] * ce + n[2] * cn) / E) * E;
    Cartographic.fromCartesian(cart, carto);
    const lonDeg = carto.longitude * 180 / Math.PI;
    const latDeg = carto.latitude * 180 / Math.PI;
    let alt = 0;
    if (sampler !== null) {
      const h = sampler(lonDeg, latDeg);
      if (typeof h === 'number' && Number.isFinite(h)) alt = h;
    }
    const g = Cartesian3.fromDegrees(lonDeg, latDeg, alt, cart);
    return { alt, origin: [g.x / E, g.y / E, g.z / E] };
  };
  const camAlt = Cartographic.fromCartesian(new Cartesian3(pos.x * E, pos.y * E, pos.z * E), carto).height * E;
  const distTo = (o: readonly [number, number, number]): number => Math.hypot(o[0] - pos.x, o[1] - pos.y, o[2] - pos.z) * E;
  let dH = minD + rng() * (maxD - minD);
  let s = sampleAt(dH);
  let D = distTo(s.origin);
  if (D > maxD) {
    const dh = s.alt - camAlt;
    const room = maxD * maxD - dh * dh;
    if (room > 1e4) {
      const hN = Math.sqrt(room);
      if (hN < dH) { dH = hN; s = sampleAt(dH); D = distTo(s.origin); }
    }
  } else if (D < minD) {
    const dh = s.alt - camAlt;
    const need = minD * minD - dh * dh;
    if (need > 0) {
      const hN = Math.sqrt(need);
      if (hN > dH) { dH = hN; s = sampleAt(dH); D = distTo(s.origin); }
    }
  }
  const origin = s.origin;
  const basis = enuBasisFromNormalizedEcef(origin[0], origin[1], origin[2]);
  const dx = pos.x - origin[0], dy = pos.y - origin[1], dz = pos.z - origin[2];
  const camRel: [number, number, number] = [
    (dx * basis.east[0] + dy * basis.east[1] + dz * basis.east[2]) * E,
    (dx * basis.north[0] + dy * basis.north[1] + dz * basis.north[2]) * E,
    (dx * basis.up[0] + dy * basis.up[1] + dz * basis.up[2]) * E,
  ];
  const heightM = bottomM - s.alt;
  return {
    originEcef: [origin[0], origin[1], origin[2]],
    distanceM: D,
    groundAltM: s.alt,
    heightM,
    topAltM: s.alt + Math.max(0, heightM),
    basis,
    camRelEnuM: camRel,
  };
}

// ── 实例打包（每段 × {核心, 辉光}）────────────────────────────────────────────────────────

/** `buildLightningBoltInstances` 的返回：扁平 Float32Array（每实例 12 floats = 48 B）与实例数。 */
export interface LightningBoltInstanceData {
  readonly instances: Float32Array<ArrayBuffer>;
  readonly count: number;
}

/**
 * 把几何折线打包成实例缓冲（纯函数）：每条折线每段产出 2 个实例（先核心、后辉光），
 * 实例布局（与 LightningBoltShader 的 @location(1..5) 对应）：[aPos xyz, bPos xyz, widthPx, gain, r, g, b, falloff]。
 * 宽度：halfPx × 级别倍率（主闪 1 / 一级分支 0.82 / 二级分支 0.64）；增益 = 该折线能量 × 沿枝衰减（主闪不衰减，
 * 分支从根部到梢部线性降到 1 − BOLT_BRANCH_TIP_FADE）再乘核心 / 辉光的 HDR 增益。实例数上限 LIGHTNING_BOLT_MAX_INSTANCES。
 *
 * 坐标轴（真机 bug 修复，重要）：`geometry` 的点是**落点局部 ENU 分量**（米）；着色器用相机相对投影 `viewProjRel`
 * （要求输入「与相机矩阵同轴的世界 ECEF 轴系下、相对落点的米向量」）。传入 `basis`（`placement.basis`：真东北天单位向量，
 * 归一化 ECEF 轴系）时，这里把每个点旋到世界轴：`pW = east·pE + north·pN + up·pU`（米；与 UBO 的 camRel 同系）；
 * 不传 / null → 按单位阵原样输出局部 ENU（纯几何诊断 / 旧测试兼容）。
 */
export function buildLightningBoltInstances(geometry: LightningBoltGeometry, basis?: WeatherEnuBasis | null): LightningBoltInstanceData {
  const F = LIGHTNING_BOLT_INSTANCE_FLOATS;
  let segTotal = 0;
  for (const b of geometry.branches) segTotal += Math.max(0, b.points.length / 3 - 1);
  const cap = Math.min(LIGHTNING_BOLT_MAX_INSTANCES, segTotal * 2);
  const data = new Float32Array(Math.max(0, cap) * F);
  const rot = basis ?? null;
  let n = 0;
  for (const b of geometry.branches) {
    const pts = b.points;
    const segs = pts.length / 3 - 1;
    if (segs <= 0) continue;
    const ws = BOLT_WIDTH_SCALE_BY_LEVEL[b.level] ?? BOLT_WIDTH_SCALE_BY_LEVEL[2];
    const tipFade = b.level === 0 ? 0 : BOLT_BRANCH_TIP_FADE;
    /** 写一个顶点（局部 ENU 米 → 世界轴米，或单位阵原样）到 data[k..k+2]，返回下一个写位。 */
    const put = (k: number, o: number): number => {
      const pe = pts[o], pn = pts[o + 1], pu = pts[o + 2];
      if (rot === null) {
        data[k] = pe; data[k + 1] = pn; data[k + 2] = pu;
      } else {
        data[k] = rot.east[0] * pe + rot.north[0] * pn + rot.up[0] * pu;
        data[k + 1] = rot.east[1] * pe + rot.north[1] * pn + rot.up[1] * pu;
        data[k + 2] = rot.east[2] * pe + rot.north[2] * pn + rot.up[2] * pu;
      }
      return k + 3;
    };
    for (let i = 0; i < segs && n + 2 <= cap; i++) {
      const o = i * 3;
      const g = b.energy * (1 - tipFade * ((i + 0.5) / segs));
      // 核心细亮线
      let k = n * F;
      k = put(k, o);
      k = put(k, o + 3);
      data[k++] = LIGHTNING_BOLT_CORE_HALF_PX * ws; data[k++] = LIGHTNING_BOLT_CORE_GAIN * g;
      data[k++] = LIGHTNING_BOLT_CORE_COLOR[0]; data[k++] = LIGHTNING_BOLT_CORE_COLOR[1]; data[k++] = LIGHTNING_BOLT_CORE_COLOR[2];
      data[k++] = LIGHTNING_BOLT_CORE_FALLOFF;
      n++;
      // 外发光带
      k = n * F;
      k = put(k, o);
      k = put(k, o + 3);
      data[k++] = LIGHTNING_BOLT_GLOW_HALF_PX * ws; data[k++] = LIGHTNING_BOLT_GLOW_GAIN * g;
      data[k++] = LIGHTNING_BOLT_GLOW_COLOR[0]; data[k++] = LIGHTNING_BOLT_GLOW_COLOR[1]; data[k++] = LIGHTNING_BOLT_GLOW_COLOR[2];
      data[k++] = LIGHTNING_BOLT_GLOW_FALLOFF;
      n++;
    }
  }
  return { instances: data, count: n };
}

// ── LightningBolt（IPass）────────────────────────────────────────────────────────────────

/** `LightningBolt.onStrike` 的事件载荷（`strike()` 当帧同步回调，供页面排雷声 / 宿主联动）。 */
export interface LightningStrikeEvent {
  /** 本次实际使用的种子（uint32）。 */
  readonly seed: number;
  /** 本次触发强度（钳到 0..1）。 */
  readonly strength: number;
  /** 相机 → 落点 3D 距离（米；无相机时为 0）。雷声延迟 = distanceM / 343。 */
  readonly distanceM: number;
  /** 落点归一化 ECEF（无相机时为 [0, 0, 0]）。 */
  readonly originEcef: readonly [number, number, number];
}

/** `strike(opts)` 选项。 */
export interface LightningStrikeOptions {
  /** 指定种子（缺省从自带 rng 抽 uint32）。给了 seed → 落点（独立确定性子流 `seed ^ BOLT_PLACEMENT_SEED_SALT`，不消耗实例 rng）、
   *  几何、时间表**全部**由它确定：同 seed + 同相机 / 地形 / 云底 → 两次 strike 逐位相同（D6b）。 */
  seed?: number;
  /** 触发强度（缺省 1；非有限按 1；负值钳 0、>1 钳 1）。0 → 不发光（仍回调 onStrike）。 */
  strength?: number;
}

/** `LightningBolt` 构造选项（全部可选；全部有缺省，构造不碰 device）。 */
export interface LightningBoltOptions {
  /** 初始种子（决定自带 mulberry32 PRNG 的起点；不传则用 Math.random 取一次初始种子）。 */
  seed?: number;
  /** 可注入的 rng（返回 [0,1)）；给出时优先于 seed。绝不与 LightningEffect 的 rng 共享。 */
  rng?: () => number;
  /** 云底高度（椭球高，米）或返回它的函数；缺省 3900（= BOLT_DEFAULT_BOTTOM_M）。非有限 → 缺省。 */
  bottomM?: number | (() => number);
  /** 地形高程采样（经纬度度 → 椭球高米）；缺省走 `scene.sampleTerrainHeight`；都没有 → 0 米。 */
  terrain?: BoltTerrainSampler | null;
  /** 场景宿主（结构化读 `sampleTerrainHeight`；`terrain` 显式给出时优先）。 */
  scene?: BoltTerrainHost | null;
  /** 落点距相机 3D 距离下限 / 上限（米；缺省 1500 / 6000）。 */
  minDistanceM?: number;
  maxDistanceM?: number;
  /** execute 是否用相邻帧 time 差自动推进时间表（缺省 true；测试可 false 后手动 step(dt)）。 */
  autoStep?: boolean;
  /**
   * 隐藏期间（show=false）推进时间表用的时钟（秒；缺省 `performance.now()/1000`）。仅隐藏期用：可见时 autoStep
   * 仍由 `execute(encoder, target, time)` 的 time 差驱动。注入固定时钟可确定性测试隐藏期衰减；非函数 → 缺省时钟。
   */
  nowSec?: () => number;
}

/**
 * LightningBolt — 闪电本体特效。公开 API：
 *  - `strike(opts?)`：当帧同步生成几何 + 时间表并触发 `onStrike`（不 beginRenderPass，回调里只做 CPU 记录 / 排程）；
 *  - `flashLevel`：当前几何发光强度 0..1（无活闪光 = 0）；
 *  - `lastStrikeOriginEcef`：最近一次落点（归一化 ECEF；未定 / 无相机 / destroy 后 = null）；
 *  - `onStrike`：事件回调（每次 strike 一次；自动推进 / step / 双闪都不会重复触发）；
 *  - `step(dt)` / `autoStep`：时间表推进（与 LightningEffect 同范式；测试可确定性推进）。
 */
export class LightningBolt implements IPass {
  readonly label = 'LightningBolt';
  /** 不声明 taaLayer → EffectManager 归入 'post' 层（瞬时闪光不进 TAA 历史、不留拖尾）。 */
  /** 内部显隐状态（`show` 访问器读写；见 show getter / setter）。 */
  private _show = true;
  /** 隐藏期间流逝时间的时钟锚点（秒，`_clock()` 读数；仅隐藏 + autoStep + 有活闪时非 null）。 */
  private _hiddenAnchor: number | null = null;
  /** 隐藏期间推进时间表用的时钟（秒；缺省 performance.now()/1000，可 `options.nowSec` 注入）。 */
  private readonly _clock: () => number;

  /** 闪击回调：`strike()` 内同步调用一次（同一帧、在 beginRenderPass 之前）。 */
  onStrike?: (ev: LightningStrikeEvent) => void;

  private readonly _context: Context;
  private readonly _rng: () => number;
  private readonly _bottomMOpt: number | (() => number) | undefined;
  private readonly _terrainHook: BoltTerrainSampler | null;
  private readonly _scene: BoltTerrainHost | null;
  private readonly _minDistanceM: number;
  private readonly _maxDistanceM: number;
  private _autoStep: boolean;
  private _autoPrevTime = Number.NaN;
  private _warnedTerrain = false;

  private _camera: BoltCameraLike | null = null;
  private _depthGetter: (() => GPUTextureView | null) | null = null;
  private _depthViewDirect: GPUTextureView | null = null;
  private _viewW = 0;
  private _viewH = 0;

  private _schedule: BoltSchedule | null = null;
  private _age = -1;
  private _strength = 1;
  private _geometry: LightningBoltGeometry | null = null;
  private _instanceData: Float32Array<ArrayBuffer> | null = null;
  private _instanceCount = 0;
  private _instancesDirty = false;
  private _placement: LightningStrikePlacement | null = null;
  private _lastOriginEcef: readonly [number, number, number] | null = null;

  // ── GPU 资源（prepare 惰性创建；destroy 全部释放）──
  private _uniformBuffer: GPUBuffer | null = null;
  private _instanceBuffer: GPUBuffer | null = null;
  private _cornerBuffer: GPUBuffer | null = null;
  private _module: GPUShaderModule | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _pipelineLayout: GPUPipelineLayout | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _pipelineDepth: GPURenderPipeline | null = null;
  private _pipelineNoDepth: GPURenderPipeline | null = null;
  private _targetFormat: GPUTextureFormat | null = null;
  private readonly _uniform = new Float32Array(LIGHTNING_BOLT_UBO_FLOATS);
  private _prepared = false;
  private _failed = false;
  private _destroyed = false;

  constructor(context: Context, options: LightningBoltOptions = {}) {
    this._context = context;
    const o = options ?? {};
    const seedOpt = typeof o.seed === 'number' && Number.isFinite(o.seed) ? o.seed : Math.floor(Math.random() * 4294967296);
    this._rng = typeof o.rng === 'function' ? o.rng : createLightningRng(seedOpt);
    this._bottomMOpt = o.bottomM;
    this._terrainHook = typeof o.terrain === 'function' ? o.terrain : null;
    this._scene = o.scene && typeof o.scene === 'object' ? o.scene : null;
    const mn = typeof o.minDistanceM === 'number' && Number.isFinite(o.minDistanceM) && o.minDistanceM > 0 ? o.minDistanceM : BOLT_MIN_DISTANCE_M;
    const mx = typeof o.maxDistanceM === 'number' && Number.isFinite(o.maxDistanceM) && o.maxDistanceM >= mn ? o.maxDistanceM : Math.max(mn, BOLT_MAX_DISTANCE_M);
    this._minDistanceM = mn;
    this._maxDistanceM = mx;
    this._autoStep = o.autoStep !== false;
    this._clock = typeof o.nowSec === 'function'
      ? o.nowSec
      : () => (typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now()) / 1000;
  }

  /**
   * Visibility switch consumed by EffectManager（Effect 契约）。**隐藏期间不渲染任何像素（零编码 / 零写入）**，
   * 但时间表仍按自身 autoStep 配合注入时钟继续走：`execute` 若仍被直接调用会同步推进；即使 EffectManager 因
   * `show=false` 跳过 `execute`，读取 `flashLevel`（宿主做云内方位照亮 `max(_lightning.flashLevel, bolt.flashLevel)`）
   * 也会惰性同步隐藏期间流逝的时间 → flashLevel 照常上升 / 衰减归零、绝不冻结；重新 `show=true` 时先把隐藏期
   * 流逝的时间补进年龄，不闪旧残光。手动模式（autoStep=false）由调用方 `step(dt)` 控制。
   */
  get show(): boolean {
    return this._show;
  }

  set show(v: boolean) {
    const next = !!v;
    if (next === this._show) return;
    if (next) {
      // 取消隐藏：把隐藏期间流逝的时间（时钟差）补进年龄（过期则失活）→ 不会闪旧残光；
      // 丢弃上一帧可见时间采样（隐藏期已按隐藏时钟结算，避免首帧 dt 把隐藏时长再算一遍）
      this._syncHiddenAge();
      this._hiddenAnchor = null;
      this._autoPrevTime = Number.NaN;
    } else {
      this._hiddenAnchor = this._autoStep && this._age >= 0 ? this._clock() : null;
    }
    this._show = next;
  }

  /** 推进年龄 dt 秒（不触碰时钟锚点）：超过时间表总时长 + 1 ms 即失活（`_age = -1`）。 */
  private _advanceAge(dt: number): void {
    if (this._destroyed || !(dt > 0) || !Number.isFinite(dt) || this._age < 0) return;
    this._age += dt;
    const sch = this._schedule;
    if (sch !== null && this._age > sch.durationSec + 0.001) this._age = -1;
  }

  /** 隐藏期间按 `_clock()` 把流逝时间补进年龄（幂等：每次把锚点挪到当前时钟读数）。 */
  private _syncHiddenAge(): void {
    if (this._destroyed || this._autoStep === false || this._age < 0 || this._hiddenAnchor === null) return;
    const now = this._clock();
    if (!Number.isFinite(now)) return;
    const dt = now - this._hiddenAnchor;
    if (!(dt > 0)) return;
    this._hiddenAnchor = now;
    this._advanceAge(dt);
  }

  /** 时间表自动推进（缺省 true）：可见时 execute 用相邻帧 time 差推进；隐藏时用注入时钟（见 {@link show}）。 */
  get autoStep(): boolean {
    return this._autoStep;
  }

  set autoStep(v: boolean) {
    const next = !!v;
    if (next === this._autoStep) return;
    this._autoStep = next;
    this._autoPrevTime = Number.NaN;
    // 隐藏中切换：重新起锚（开 → 从现在开始计；关 → 改由调用方 step(dt) 控制）
    this._hiddenAnchor = !this._show && next && this._age >= 0 ? this._clock() : null;
  }

  /** 当前几何发光强度 0..1（先导弱、回击强；无敌闪 / 衰减完 / strength=0 → 0）。隐藏期间读它也会推进衰减（不冻结）。 */
  get flashLevel(): number {
    if (!this._show) this._syncHiddenAge();
    const sch = this._schedule;
    if (sch === null || this._age < 0) return 0;
    return lightningBoltFlashLevel(sch, this._age, this._strength);
  }

  /** 最近一次 `strike()` 的落点（归一化 ECEF；尚未闪击 / 无相机不可定位 / destroy 后 → null）。 */
  get lastStrikeOriginEcef(): readonly [number, number, number] | null {
    return this._lastOriginEcef;
  }

  /** 已解析的云底高（米）：数值选项 → 有限值；函数 → 调用取有限值（抛错 / 非有限回落缺省 3900）。 */
  private _resolveBottomM(): number {
    const b = this._bottomMOpt;
    if (typeof b === 'number') return Number.isFinite(b) ? b : BOLT_DEFAULT_BOTTOM_M;
    if (typeof b === 'function') {
      try {
        const v = b();
        if (typeof v === 'number' && Number.isFinite(v)) return v;
        console.error(`[${this.label}] bottomM 回调返回非有限值，回落缺省 ${BOLT_DEFAULT_BOTTOM_M} m:`, v);
      } catch (e) {
        console.error(`[${this.label}] bottomM 回调抛错，回落缺省 ${BOLT_DEFAULT_BOTTOM_M} m:`, e);
      }
    }
    return BOLT_DEFAULT_BOTTOM_M;
  }

  /** 有效地形采样（显式 terrain 优先；否则结构化读 scene.sampleTerrainHeight）；没有 → null（地面按 0）。 */
  private _resolveTerrain(): BoltTerrainSampler | null {
    const hook = this._terrainHook;
    if (hook !== null) {
      return (lonDeg: number, latDeg: number): number => {
        try {
          const v = hook(lonDeg, latDeg);
          return typeof v === 'number' && Number.isFinite(v) ? v : 0;
        } catch (e) {
          if (!this._warnedTerrain) {
            this._warnedTerrain = true;
            console.error(`[${this.label}] terrain 回调抛错，落点地面高按 0 m 处理:`, e);
          }
          return 0;
        }
      };
    }
    const host = this._scene;
    const fn = host !== null ? host.sampleTerrainHeight : undefined;
    if (typeof fn === 'function') {
      return (lonDeg: number, latDeg: number): number => {
        try {
          const v = fn.call(host, lonDeg, latDeg);
          return typeof v === 'number' && Number.isFinite(v) ? v : 0;
        } catch (e) {
          if (!this._warnedTerrain) {
            this._warnedTerrain = true;
            console.error(`[${this.label}] scene.sampleTerrainHeight 抛错，落点地面高按 0 m 处理:`, e);
          }
          return 0;
        }
      };
    }
    return null;
  }

  /**
   * 手动触发一次完整闪电（先导 + 2–4 次回击）。当帧同步完成：定落点 → 生成几何 + 时间表 → 打包实例 → 回调 `onStrike`。
   * 只做 CPU 记录与写盘标记（不 beginRenderPass / 不碰 device）：几何在随后的 `execute` 里才上传。
   * `seed` 指定时**落点 / 几何 / 时间表全部**由它确定（落点走独立子流 `createLightningRng((seed ^ BOLT_PLACEMENT_SEED_SALT) >>> 0)`，
   * 不读也不消耗实例 rng → 同 seed + 同相机 / 地形 / 云底两次 strike 的落点与几何逐位相同）；未给 `seed` 时 seed 从实例 rng 抽，
   * 落点继续消耗同一实例 rng（自然闪电每次不同，且不改变 LightningEffect 的泊松序列）。
   * `strength` 缺省 1（非有限按 1，钳 0..1）。destroy 后为空操作。
   */
  strike(opts: LightningStrikeOptions = {}): void {
    if (this._destroyed) return;
    const o = opts ?? {};
    const rawS = o.strength;
    const strength = rawS === undefined ? 1 : (typeof rawS === 'number' && Number.isFinite(rawS) ? clamp01(rawS) : 1);
    const rawSeed = o.seed;
    const explicitSeed = typeof rawSeed === 'number' && Number.isFinite(rawSeed);
    const seed = explicitSeed ? Math.floor(rawSeed) >>> 0 : Math.floor(this._rng() * 4294967296) >>> 0;
    const schedule = buildStrokeSchedule(seed);
    // D6b：显式 seed → 落点用 seed 派生的独立子流（同机位可复现，不消耗实例 rng）；未给 seed → 继续用实例 rng（自动雷击每次不同）
    const placementRng = explicitSeed ? createLightningRng((seed ^ BOLT_PLACEMENT_SEED_SALT) >>> 0) : this._rng;
    const placement = placeLightningStrike(this._camera, placementRng, {
      bottomM: this._resolveBottomM(),
      terrain: this._resolveTerrain(),
      minDistanceM: this._minDistanceM,
      maxDistanceM: this._maxDistanceM,
    });
    let geometry: LightningBoltGeometry | null = null;
    let inst: LightningBoltInstanceData | null = null;
    if (placement !== null && placement.heightM >= BOLT_MIN_HEIGHT_M) {
      geometry = generateLightningBolt(seed, { heightM: placement.heightM });
      // 实例顶点旋到落点锚点的世界 ECEF 轴（placement.basis = 真东北天单位向量）；与 execute 的 camRel 同系
      inst = buildLightningBoltInstances(geometry, placement.basis);
      if (inst.count <= 0) { geometry = null; inst = null; }
    }
    this._schedule = schedule;
    this._age = 0;
    this._strength = strength;
    // 隐藏中触发：从现在起按隐藏时钟推进（宿主读 flashLevel 即衰减）；可见时由 execute 的 time 差推进
    this._hiddenAnchor = !this._show && this._autoStep ? this._clock() : null;
    this._geometry = geometry;
    this._instanceData = inst ? inst.instances : null;
    this._instanceCount = inst ? inst.count : 0;
    this._instancesDirty = inst !== null;
    this._placement = placement;
    this._lastOriginEcef = placement !== null ? placement.originEcef : null;
    const originEcef: readonly [number, number, number] = placement !== null ? placement.originEcef : [0, 0, 0];
    this.onStrike?.({ seed, strength, distanceM: placement !== null ? placement.distanceM : 0, originEcef });
  }

  /** 推进时间表 dt 秒（手动 / autoStep 都走这里）：累计到超过总时长 + 1 ms 即失活（flashLevel 回 0，execute 零编码）。 */
  step(dt: number): void {
    if (this._destroyed || !(dt > 0) || !Number.isFinite(dt) || this._age < 0) return;
    this._advanceAge(dt);
    // 手动步进后重置隐藏时钟锚点（避免隐藏期把同一段时间再按时钟算一遍）
    if (this._hiddenAnchor !== null) {
      const now = this._clock();
      this._hiddenAnchor = this._age >= 0 && Number.isFinite(now) ? now : null;
    }
  }

  /**
   * IPass：注入相机（Scene 每帧在 execute 之前调用）。落点在 `strike()` 里按此刻的相机基 / 视锥取定；
   * 渲染时再用当前相机位置把世界固定的闪电换到相机相对坐标（相机移动时闪电钉在世界上）。
   */
  updateCamera(camera: BoltCameraLike): void {
    if (this._destroyed) return;
    this._camera = camera ?? null;
  }

  /**
   * 只读 G-Buffer 深度视图（depth32float）：传视图本身或返回它的 getter（抗 resize 重建；推荐每帧读 getter）。
   * null / getter 返回 null → 以无深度测试管线绘制（仍可见，但不再被地形遮挡）。
   */
  setDepthView(view: GPUTextureView | (() => GPUTextureView | null) | null): void {
    if (this._destroyed) return;
    if (typeof view === 'function') {
      this._depthGetter = view;
      this._depthViewDirect = null;
    } else {
      this._depthGetter = null;
      this._depthViewDirect = view ?? null;
    }
  }

  /** IPass：画布尺寸变化 → 记录视口像素尺寸并丢弃直接传入的深度视图缓存（G-Buffer 深度纹理已重建）。 */
  resize(width: number, height: number): void {
    if (this._destroyed) return;
    if (typeof width === 'number' && Number.isFinite(width) && width > 0) this._viewW = Math.floor(width);
    if (typeof height === 'number' && Number.isFinite(height) && height > 0) this._viewH = Math.floor(height);
    this._depthViewDirect = null;
  }

  /**
   * T5 真 HDR 协议（EffectManager 每帧下发当前渲染目标格式）：格式变化 → 下一帧按新格式重建两条管线；
   * 同格式（或等于 preferredFormat）幂等早退；失败闸 / destroy 后空操作。缓冲 / 绑定组与格式无关，复用不重建。
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || this._failed || format === (this._targetFormat ?? this._context.preferredFormat)) return;
    this._targetFormat = format;
    this._pipelineDepth = null;
    this._pipelineNoDepth = null;
  }

  /** IPass：幂等惰性初始化（GPU 缓冲 / 模块 / BGL / 绑定组 + 两条管线）。失败置闸禁用并 console.error。 */
  prepare(): void {
    if (this._destroyed || this._failed) return;
    if (!this._prepared) {
      try {
        this._prepareResources();
        this._prepared = true;
      } catch (e) {
        this._failed = true;
        console.error(`[${this.label}] 初始化失败，效果已禁用:`, e);
        return;
      }
    }
    if (this._pipelineDepth === null || this._pipelineNoDepth === null) {
      try {
        this._buildPipelines();
      } catch (e) {
        this._failed = true;
        console.error(`[${this.label}] 管线构建失败，效果已禁用:`, e);
      }
    }
  }

  private _prepareResources(): void {
    const device = this._context.device;
    this._uniformBuffer = device.createBuffer({
      label: `${this.label}.UBO`, size: LIGHTNING_BOLT_UBO_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._instanceBuffer = device.createBuffer({
      label: `${this.label}.Instances`, size: LIGHTNING_BOLT_MAX_INSTANCES * LIGHTNING_BOLT_INSTANCE_BYTES,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this._cornerBuffer = device.createBuffer({
      label: `${this.label}.Corners`, size: 32, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    // 条带四角（triangle-strip）：(across, along) = (−1,0) (1,0) (−1,1) (1,1)
    this._context.writeBuffer(this._cornerBuffer, 0, new Float32Array([-1, 0, 1, 0, -1, 1, 1, 1]));
    this._module = this._context.createShaderModule(LIGHTNING_BOLT_SHADER, `${this.label}.Module`);
    this._bgl = device.createBindGroupLayout({
      label: `${this.label}.BGL`,
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
    });
    this._pipelineLayout = device.createPipelineLayout({ label: `${this.label}.Layout`, bindGroupLayouts: [this._bgl] });
    this._bindGroup = device.createBindGroup({
      label: `${this.label}.BG`, layout: this._bgl, entries: [{ binding: 0, resource: { buffer: this._uniformBuffer } }],
    });
  }

  /** 构建两条管线：深度版（只读 G-Buffer 深度深度测试 less、不写深度）与无深度版（未注入深度视图时兜底）。 */
  private _buildPipelines(): void {
    const module = this._module;
    const layout = this._pipelineLayout;
    if (module === null || layout === null) throw new Error('LightningBolt 资源尚未创建');
    const format = this._targetFormat ?? this._context.preferredFormat;
    const make = (withDepth: boolean): GPURenderPipeline => {
      const desc: GPURenderPipelineDescriptor = {
        label: withDepth ? `${this.label}.Pipeline` : `${this.label}.PipelineNoDepth`,
        layout,
        vertex: {
          module, entryPoint: 'vs_main',
          buffers: [
            { arrayStride: 8, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] },
            {
              arrayStride: LIGHTNING_BOLT_INSTANCE_BYTES, stepMode: 'instance',
              attributes: [
                { shaderLocation: 1, offset: 0, format: 'float32x3' },  // aPos
                { shaderLocation: 2, offset: 12, format: 'float32x3' }, // bPos
                { shaderLocation: 3, offset: 24, format: 'float32' },   // widthPx
                { shaderLocation: 4, offset: 28, format: 'float32' },   // gain
                { shaderLocation: 5, offset: 32, format: 'float32x4' }, // rgb + falloff
              ],
            },
          ],
        },
        fragment: {
          module, entryPoint: 'fs_main',
          targets: [{
            format,
            // 加色混合：发光叠在场景上（线性 HDR 目标；不写深度）
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-strip' },
      };
      if (withDepth) {
        // 只读深度：depthWriteEnabled: false + less；深度附件只写 { view, depthReadOnly: true }（见 execute）
        desc.depthStencil = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' };
      }
      return this._context.device.createRenderPipeline(desc);
    };
    this._pipelineDepth = make(true);
    this._pipelineNoDepth = make(false);
  }

  /**
   * IPass：渲染闪电条带（屏幕朝向、加色、只读 G-Buffer 深度测试）。早退链：
   * destroy → 直接返回；隐藏（show=false）→ **不编码任何 pass / 不写缓冲**，但 autoStep 时间表仍推进（按 `_clock()`
   * 同步隐藏期流逝时间；EffectManager 因 show=false 跳过 execute 时，`flashLevel` getter 也会做同一同步 → 不冻结）；
   * 无活闪光（flashLevel ≤ 0.001）→ 零编码命令早退；无相机 / 落点 / 几何 / 相机缺矩阵 → 返回。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed) return;
    if (!this._show) {
      // 隐藏：只推进隐藏时钟（幂等，与 flashLevel getter 共用 _hiddenAnchor），零编码 / 零写入
      this._syncHiddenAge();
      return;
    }
    // 可见 + 自动推进：相邻两帧 time 差（首帧 / 切回 dt = 0；钳 ≤ 0.1 s 防切后台爆跳）
    const prev = this._autoPrevTime;
    const dt = Number.isFinite(prev) && Number.isFinite(time) ? Math.min(BOLT_AUTO_STEP_MAX_DT, Math.max(0, time - prev)) : 0;
    this._autoPrevTime = time;
    if (this._autoStep && dt > 0) this.step(dt);
    const level = this.flashLevel;
    if (!(level > 0.001)) return; // 无活闪光 / 衰减完：零编码命令早退
    const cam = this._camera;
    const placement = this._placement;
    const data = this._instanceData;
    if (cam === null || placement === null || data === null || this._geometry === null || this._instanceCount <= 0) return;
    const vp = cam.viewProjectionMatrix?.values;
    const pm = cam.projectionMatrix?.values;
    if (!vp || vp.length < 16 || !pm || pm.length < 16) return;
    const depthView = this._resolveDepth();
    this.prepare();
    if (this._failed) return;
    const ub = this._uniformBuffer, ib = this._instanceBuffer, cb = this._cornerBuffer, bg = this._bindGroup;
    if (ub === null || ib === null || cb === null || bg === null) return;
    const pipeline = depthView !== null ? this._pipelineDepth : this._pipelineNoDepth;
    if (pipeline === null) return;
    const w = this._viewW > 0 ? this._viewW : this._context.drawingBufferWidth;
    const h = this._viewH > 0 ? this._viewH : this._context.drawingBufferHeight;
    // ── UBO：相机相对投影 + 相机相对落点的**世界 ECEF 轴**米坐标（每帧按当前相机重算：闪电世界固定）+ 发光强度 ──
    // 真机 bug 修复：实例顶点已按 placement.basis 旋到世界 ECEF 轴（buildLightningBoltInstances(geometry, basis)），
    // 这里 camRel 必须同系（直接 (cam − origin)·E 的三个 ECEF 分量），不要再投到 ENU 轴 —— 否则两边都留在 ENU 轴、
    // viewProjRel（相机世界矩阵）把折线投到错误方向，整条闪电落到视锥外（真机只见闪白、不见折线）。
    const E = Cartographic.EARTH_SCALE;
    const u = this._uniform;
    for (let i = 0; i < 16; i++) u[i] = vp[i];
    u[12] = 0; u[13] = 0; u[14] = pm[14]; u[15] = 0;
    const p = cam.position; const o = placement.originEcef;
    u[16] = (p.x - o[0]) * E;
    u[17] = (p.y - o[1]) * E;
    u[18] = (p.z - o[2]) * E;
    u[19] = level;
    u[20] = w; u[21] = h; u[22] = 0; u[23] = 0;
    this._context.writeBuffer(ub, 0, u);
    // 几何（实例缓冲）只在一次新的 strike 之后上传一次；后续帧只更新 UBO 里的发光强度 / 相机
    if (this._instancesDirty) {
      this._context.writeBuffer(ib, 0, data);
      this._instancesDirty = false;
    }
    const desc: GPURenderPassDescriptor = {
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    };
    if (depthView !== null) {
      // 只读深度附件：只写 { view, depthReadOnly: true }；规范硬约束 depthReadOnly 时不得写 depthLoadOp / depthStoreOp
      // （真机教训：并存必报 validation error、整帧命令作废）。硬件逐片元深度测试（less、不写深度）完成地形遮挡。
      desc.depthStencilAttachment = { view: depthView, depthReadOnly: true };
    }
    const pass = encoder.beginRenderPass(desc);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, cb);
    pass.setVertexBuffer(1, ib);
    pass.draw(4, this._instanceCount);
    pass.end();
  }

  /** 解析只读深度视图：getter 优先（抗 resize）；否则用 setDepthView 直接给的视图（resize 后清空）。 */
  private _resolveDepth(): GPUTextureView | null {
    return this._depthGetter !== null ? this._depthGetter() : this._depthViewDirect;
  }

  /** IPass：释放全部 GPU 资源并复位状态（幂等；之后 strike / step / execute / prepare / setTargetFormat 等入口均为安全空操作）。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._uniformBuffer?.destroy();
    this._instanceBuffer?.destroy();
    this._cornerBuffer?.destroy();
    this._uniformBuffer = null;
    this._instanceBuffer = null;
    this._cornerBuffer = null;
    this._bindGroup = null;
    this._bgl = null;
    this._pipelineLayout = null;
    this._module = null;
    this._pipelineDepth = null;
    this._pipelineNoDepth = null;
    this._prepared = false;
    this._schedule = null;
    this._age = -1;
    this._strength = 1;
    this._geometry = null;
    this._instanceData = null;
    this._instanceCount = 0;
    this._instancesDirty = false;
    this._placement = null;
    this._lastOriginEcef = null;
    this._camera = null;
    this._hiddenAnchor = null;
  }
}

