/**
 * AutoQuality — 自动画质的纯逻辑部分（无 GPU / DOM 依赖，node 可测）。
 *
 * 内容：`validateSseScale`（SSE 系数通路被四个选层模块共用，必须先于它们存在）、常量表
 * `AUTO_QUALITY_CONSTANTS`、纯函数（预算 / dpr / 画质阶梯 / URL 解析 / 中位数）与纯逻辑控制器
 * `AutoQualityController`（固定阶梯 + 死区 + 最小驻留 + 弹回抑制 + 分辨率试步）。
 * 设计文档：`.omc/plans/tier3/wave1-auto-quality.md`（4.1 节）。
 *
 * 本模块不得 import 任何引擎模块（TerrainLayer / ImageryLayer / Tileset3D / OsgbTilesetProvider
 * 都会引入它，形成环就麻烦了）。
 */

/**
 * 校验「屏幕空间误差缩放系数」（SSE scale）：选层比较阈值 = 基准 × 该系数。
 * 非有限（NaN / ±Infinity）或 ≤ 0 的值会让选层比较失去意义，直接抛 RangeError；
 * 合法值原样返回（系数为 1 时 `x × 1` 精确，缺省路径逐位不变）。
 */
export function validateSseScale(v: number): number {
  if (!Number.isFinite(v) || v <= 0) {
    throw new RangeError(`sseScale 必须是有限的正数，收到 ${String(v)}`);
  }
  return v;
}

// ── 导出类型 ─────────────────────────────────────────────────────────────────

/** 画质阶梯的一档：三个被控量的系数（1 = 原始基准）。 */
export interface QualityRung { sseScale: number; shadowScale: number; renderScale: number }

/** `ViewerOptions.autoQuality` / `scene.autoQuality.configure()` 的选项。 */
export interface AutoQualityOptions {
  /** 缺省 true（给了对象即视为想开）。 */
  enabled?: boolean;
  /** 预算（ms）：数值须有限且 > 0；'auto' = 按显示刷新率算（缺省）。 */
  budgetMs?: number | 'auto';
  /** SSE 系数上限，缺省 4；范围 (1, 16]。 */
  maxSseScale?: number;
  /** 渲染分辨率下限，缺省 0.5；范围 [0.25, 1)。 */
  minRenderScale?: number;
  /** 触屏（预算取 14 ms），缺省运行时探测。 */
  touch?: boolean;
  /** localStorage 记忆，缺省 false。 */
  remember?: boolean;
}

/** 生成画质阶梯所需的场景信息。 */
export interface AutoQualityLadderConfig {
  maxSseScale: number;
  minRenderScale: number;
  /** 阴影是否开启（关着就不生成阴影段）。 */
  shadowEnabled: boolean;
  /** 阴影图基准边长（px）。 */
  baseShadowSize: number;
}

/** 每个 rAF 一次的帧样本。未出帧时 `frameMs = null`、`cpuMs = NaN`。 */
export interface FrameSample { nowMs: number; frameMs: number | null; cpuMs: number }
/** GPU 时间戳到账。`frameNowMs` = 该样本所在帧的时间（不是到账时间，试步前后的窗口才对得上）。 */
export interface GpuSample { frameNowMs: number; gpuMs: number }
/** 「提交 → 完成」延迟到账。`nowMs` = 提交时刻。 */
export interface QueueSample { nowMs: number; queueMs: number }

export type StepReason = 'down' | 'down-hurry' | 'up' | 'probe-up' | 'trial-revert' | 'restore' | 'reset';

/** 一次调档决策（`from → to` 为阶梯下标；越靠后画质越低）。 */
export interface AutoQualityDecision {
  from: number;
  to: number;
  reason: StepReason;
  atMs: number;
  /** 目标档。 */
  rung: QualityRung;
}

/** 一次评估算出的指标（样本不足 = NaN）。 */
export interface AutoQualityMetrics {
  /** 显示帧估计（ms，只降不升）与生效预算（ms）。 */
  displayMs: number;
  budgetMs: number;
  /** 窗口中位数（ms），样本不足 = NaN。 */
  gpuMs: number;
  frameMs: number;
  cpuMs: number;
  queueMs: number;
  /** > 0 = 判定落后于显示刷新（用帧间隔折算出的等效成本）。 */
  behindMs: number;
  /** 生效成本与 `cost / 参照值`。 */
  costMs: number;
  ratio: number;
  /** GPU 时间戳可用且可信（否则走帧间隔模式）。 */
  timed: boolean;
  source: 'gpu' | 'frame' | 'behind' | 'none';
  /** 帧在排队或落后 → 禁止恢复。 */
  upBlocked: boolean;
}

/** 诊断快照（`debugSnapshot()`）。带 `?` 的四项由运行时（AutoQualityRuntime）补，控制器只填其余。 */
export interface AutoQualityDebugSnapshot {
  enabled?: boolean;
  timingSupported?: boolean;
  rung: number;
  rungCount: number;
  saturated: boolean;
  futileResolution: boolean;
  state: QualityRung;
  baseShadowSize?: number;
  measureWindowRemainingMs?: number;
  metrics: Readonly<AutoQualityMetrics>;
  trial: { fromRung: number; elapsedMs: number; before: number; pixelsSaved: number } | null;
  ladder: QualityRung[];
  log: string[];
}

/** 分辨率试步的进行态。 */
export interface AutoQualityTrial { fromRung: number; atMs: number; before: number; pixelsSaved: number }

// ── 常量表 ───────────────────────────────────────────────────────────────────

/**
 * 调节律常量，全部集中在这里便于真机标定（A3 / A4 不过时只调表、不改结构）。
 * 采样数组要留够一次试步的观察时长（2 × TRIAL_SETTLE_MS + TRIAL_SKIP_MS），所以存储时长 ≥ 4.3 s；
 * 常规指标只取最近 WINDOW_MS。
 */
export const AUTO_QUALITY_CONSTANTS = {
  WARMUP_MS: 2000,            // 开启后首个评估前的静默期
  EVAL_MS: 250,               // 评估节拍，只在出帧时推进
  WINDOW_MS: 1000,            // 取中位数的样本窗口
  POST_STEP_BLANK_MS: 500,    // 每次调档后丢弃样本的时长
  DWELL_MS: 1500,             // 正常降档的最小间隔
  HURRY_MS: 500,              // ratio > 2 时的最小间隔
  UP_DWELL_MS: 3000,          // 上调后的最小间隔（细瓦片流送需时）
  OVER: 1.10,                 // 死区上界（cost / 参照值）
  UNDER: 0.75,                // 死区下界
  FAR_OVER: 1.5,              // 超出即一次跨 2 档
  FAR_UNDER: 0.5,             // 低于即一次跨 2 档（并跳过确认 / 抑制）
  UP_CONFIRM: 2,              // 上调前需连续几次评估富余
  BOUNCE_WINDOW_MS: 10000,    // 上调后多久内又降档算弹回
  BOUNCE_HOLD_MS: 30000,      // 弹回后禁止再上调的时长
  CEILING_MS: 60000,          // 禁止重回「刚掉下来的那档」的时长
  TRIAL_SETTLE_MS: 2000,      // 分辨率试步观察时长
  TRIAL_SKIP_MS: 300,         // 试步后丢样本时长
  TRIAL_PAYS_DIV: 5,          // 省下的成本 ≥ 少掉的像素份额 ÷ 5 才算有效
  TRIAL_MIN_PIXELS: 0.2,      // 像素减少超过它才做试步
  FUTILE_HOLD_MS: 60000,      // 「分辨率无效」标记的有效期
  FUTILE_CHANGE: 0.5,         // 成本变化超过 ±50% …
  FUTILE_MIN_MS: 10000,       // … 且满 10 s 时提前解除
  PROBE_MS: 30000,            // 帧间隔模式的恢复探测间隔
  FRAME_KEEP_UP: 1.02,        // 帧间隔模式「跟得上显示」：ratio ≤ 它（留 2% 防 vsync 抖动）
  MEASURE_MS: 3000,           // 调档 / 开启后的测量窗（RRM 下强制出帧，运行时用）
  SSE_STEP: 1.3,              // SSE 系数每档倍率
  MAX_SSE_SCALE: 4.0,         // SSE 系数上限
  SHADOW_STEPS: [0.5, 0.25] as readonly number[],   // 阴影图尺寸档（相对基准）
  SHADOW_MIN_PX: 512,         // 阴影图下限（再经 setMapSize 的 256–8192 钳制）
  RES_STEPS: [0.85, 0.7, 0.6, 0.5] as readonly number[], // 渲染分辨率档
  BUDGET_FRACTION: 0.8,       // 预算 = 显示帧 × 0.8
  BUDGET_MIN_MS: 5.5,         // 预算下限
  BUDGET_TOUCH_MS: 14,        // 触屏预算下限
  DISPLAY_DEFAULT_MS: 16.667, // 刷新率估计初值（60 Hz）
  DISPLAY_MIN_MS: 4.0,        // 刷新率估计下限（240 Hz）
  DISPLAY_WINDOW: 30,         // 每积累 30 个有效帧样本取 1/8 分位更新估计
  DISPLAY_QUANTILE: 1 / 8,
  BEHIND_FACTOR: 1.2,         // 帧间隔 > 显示帧 × 1.2 …
  IDLE_CPU_FACTOR: 0.5,       // … 且主线程忙碌 < 显示帧 × 0.5 → 判落后
  BEHIND_MIN_SAMPLES: 20,     // 判落后所需窗口内帧样本数
  /*
   * 提交→完成延迟 > 显示帧 × 1.5 时禁止恢复画质。
   * 为什么不用 0.9：稳态流水线里一帧的「提交→完成」本来就可能接近一个显示帧——自动画质的稳态正是
   * GPU 成本 ≈ 0.8 × 显示帧，再加上提交 / 完成通知的固定开销，延迟轻松越过 0.9 帧（165 Hz 真机上
   * 97% 的采样超阈值 → 去负载后只回升一档就被永久挡死）。真「GPU 跟不上」时 Chrome 会把帧排进
   * 队列，延迟涨到几十上百毫秒，和稳态差得很远——所以阈值放在稳态之上、积压之下。
   * 计时可信时也保留这个信号（不只在帧间隔回退模式生效）：时间戳括号只包住被点名的那一次
   * render()，一帧内的额外渲染 / 其它 GPU 工作不计入，括号会低报——这部分积压会顶高队列延迟，由它兜底。
   */
  UP_BLOCK_QUEUE_FACTOR: 1.5,
  SLOW_FRAME_MS: 50,          // 帧间隔 > 50 ms（< 20 fps）无视计时直接按帧判
  TIMING_DISTRUST_MUL: 1.2,   // GPU 中位数 > 帧中位数 × 1.2 + 2 → 计时不可信
  TIMING_DISTRUST_ADD: 2,
  FRAME_MIN_MS: 2,            // 合法帧间隔范围 …
  FRAME_MAX_MS: 1000,         // … 超出按非法处理（frameMs 记 null）
  GAP_MS: 1000,               // 两帧间隔超过它视为时间线断裂（运行时用）
  QUEUE_SAMPLES: 15,          // 提交→完成延迟的中位数样本数
  LOG_SIZE: 16,               // 决策日志条数上限
  RING_SLOTS: 4,              // GPU 时间戳环形槽数（运行时用）
  REMEMBER_KEY: 'cesiumgpu:autoQuality:v1', // 记忆键名（运行时用）
  REMEMBER_STABLE_MS: 8000,   // 稳定多久后写入记忆（运行时用）
};

/** 控制器内部按「可被构造参数覆盖」的方式使用常量表。 */
export type AutoQualityConstants = Partial<typeof AUTO_QUALITY_CONSTANTS>;

// ── 纯函数 ───────────────────────────────────────────────────────────────────

/** 生效预算（ms）= max(下限, 0.8 × 显示帧)，保留一位小数。触屏下限更高（填不满像素、成本不随画质走）。 */
export function computeBudgetMs(displayFrameMs: number, touch: boolean): number {
  const c = AUTO_QUALITY_CONSTANTS;
  const scaled = Math.round(c.BUDGET_FRACTION * displayFrameMs * 10) / 10;
  return Math.max(touch ? c.BUDGET_TOUCH_MS : c.BUDGET_MIN_MS, scaled);
}

/** 画布 dpr = min(devicePixelRatio, dprCap) × renderScale。系数为 1 时乘法精确，缺省路径逐位不变。 */
export function effectiveDpr(devicePixelRatio: number, dprCap: number, renderScale: number): number {
  return Math.min(devicePixelRatio, dprCap) * renderScale;
}

/**
 * 生成固定画质阶梯（第 0 档恒为 `{1, 1, 1}`）：SSE 段 → 阴影段 → 分辨率段。
 * 越界配置直接抛 RangeError（先校验后生成，不产出半截阶梯）。
 */
export function buildQualityLadder(cfg: AutoQualityLadderConfig): QualityRung[] {
  const c = AUTO_QUALITY_CONSTANTS;
  if (!(cfg.maxSseScale > 1) || cfg.maxSseScale > 16) {
    throw new RangeError(`maxSseScale 须在 (1, 16] 内，收到 ${String(cfg.maxSseScale)}`);
  }
  if (!(cfg.minRenderScale >= 0.25) || !(cfg.minRenderScale < 1)) {
    throw new RangeError(`minRenderScale 须在 [0.25, 1) 内，收到 ${String(cfg.minRenderScale)}`);
  }
  const ladder: QualityRung[] = [{ sseScale: 1, shadowScale: 1, renderScale: 1 }];
  // ① SSE 段：SSE_STEP^k 中所有 < maxSseScale 的值依次入档，再补一个 maxSseScale
  for (let k = 1; ; k++) {
    const v = c.SSE_STEP ** k;
    if (!(v < cfg.maxSseScale)) break;
    ladder.push({ sseScale: v, shadowScale: 1, renderScale: 1 });
  }
  ladder.push({ sseScale: cfg.maxSseScale, shadowScale: 1, renderScale: 1 });
  // ② 阴影段（仅阴影开启时）：只保留 ≥ SHADOW_MIN_PX 且 < 上一档边长的尺寸
  let shadowScale = 1;
  if (cfg.shadowEnabled) {
    const base = Math.min(8192, Math.max(256, Math.round(cfg.baseShadowSize)));
    let prevSide = base;
    for (const f of c.SHADOW_STEPS) {
      const size = Math.round(base * f);
      if (size < c.SHADOW_MIN_PX || size >= prevSide) continue;
      shadowScale = size / base;
      ladder.push({ sseScale: cfg.maxSseScale, shadowScale, renderScale: 1 });
      prevSide = size;
    }
  }
  // ③ 分辨率段：≥ minRenderScale 的档依次入档；一个都没有就补 minRenderScale
  const res = c.RES_STEPS.filter((s) => s >= cfg.minRenderScale);
  if (res.length === 0) res.push(cfg.minRenderScale);
  for (const s of res) ladder.push({ sseScale: cfg.maxSseScale, shadowScale, renderScale: s });
  return ladder;
}

/**
 * 解析 URL 的自动画质参数：无 `autoq` → undefined；`autoq=1` → 开；`autoq=0` → 关（仍申请特性，
 * 专供零回归验收）；`autoqBudget=<有限正数>` → budgetMs（非法值忽略）；`autoqRemember=1` → 记忆。
 */
export function autoQualityFromUrl(search: string): AutoQualityOptions | undefined {
  const params = new URLSearchParams(search);
  const flag = params.get('autoq');
  if (flag === null) return undefined;
  const opts: AutoQualityOptions = { enabled: flag === '1' };
  const rawBudget = params.get('autoqBudget');
  if (rawBudget !== null) {
    const b = Number(rawBudget);
    if (Number.isFinite(b) && b > 0) opts.budgetMs = b;
  }
  if (params.get('autoqRemember') === '1') opts.remember = true;
  return opts;
}

/** 中位数：升序后取 `v[n >> 1]`；少于 3 个 → NaN（避免一两个样本就下结论）。不改入参。 */
export function medianAtLeast3(values: readonly number[]): number {
  if (values.length < 3) return NaN;
  const sorted = Array.from(values).sort((a, b) => a - b);
  const mid = sorted[sorted.length >> 1];
  return mid === undefined ? NaN : mid;
}

// ── 控制器 ───────────────────────────────────────────────────────────────────

/** 帧样本记录（`frameMs = null` = 未出帧或非法间隔）。 */
interface FrameRec { atMs: number; frameMs: number | null; cpuMs: number }
/** 带时间戳的标量样本（GPU 毫秒 / 队列毫秒）。 */
interface ValRec { atMs: number; v: number }
/** 「分辨率无效」标记：有效期内降档不再越过 `ceilingRung`。 */
interface Futile { cost: number; atMs: number; ceilingRung: number }

/**
 * 自动画质纯逻辑控制器：固定阶梯 + 单整数状态 + 死区 + 最小驻留 + 弹回抑制 + 分辨率试步。
 *
 * 大白话：每隔一小会儿看一眼「成本 / 预算」这个比值——太贵就沿阶梯往下降（贵的先降：先放松挑瓦片
 * 标准、再缩阴影图、最后降分辨率），很便宜就往回升一点；落在中间的「死区」里什么都不做。
 *
 * 使用顺序：`start(now)` → 每帧 `pushFrame`（+ 时间戳到账 `pushGpu`、队列到账 `pushQueue`）→
 * 出帧时 `evaluate(now)`。全部时间由调用方传入（`performance.now()`），本类不读时钟。
 */
export class AutoQualityController {
  /** 合并后的完整常量表（覆盖项是可选的，合并后每项都一定存在）。 */
  private readonly _c: typeof AUTO_QUALITY_CONSTANTS;
  private _ladder: QualityRung[];
  private _rung = 0;
  private _started = false;
  private _startedAt = 0;
  private _lastStepAt = Number.NEGATIVE_INFINITY;
  private _lastEvalAt = Number.NEGATIVE_INFINITY;
  private _lastProbeAt = Number.NEGATIVE_INFINITY;
  private _lastUpAt = Number.NEGATIVE_INFINITY;
  private _underCount = 0;
  private _holdUpUntil = 0;
  private _ceilingRung = Number.POSITIVE_INFINITY;
  private _ceilingUntil = 0;
  private _saturated = false;
  private _trial: AutoQualityTrial | null = null;
  /** 试步前的成本来源（after 必须与 before 同源）。 */
  private _trialSource: AutoQualityMetrics['source'] = 'none';
  private _futile: Futile | null = null;
  private readonly _log: string[] = [];
  private _frames: FrameRec[] = [];
  private _gpu: ValRec[] = [];
  private _queue: ValRec[] = [];
  /** 刷新率估计的累计样本（攒满 DISPLAY_WINDOW 个取一次 1/8 分位）。 */
  private _displayPending: number[] = [];
  private _displayMs: number;
  private _budgetOverride: number | 'auto' = 'auto';
  private _touch = false;
  private _distrustLogged = false;
  private _metrics: AutoQualityMetrics;

  /** @param constants 覆盖常量表里的若干项（测试 / 真机标定用）。 */
  constructor(constants: AutoQualityConstants = {}) {
    // 覆盖项全是可选的：合并后每项都一定存在（断言成完整表，省得每次读常量都要处理 undefined）
    this._c = { ...AUTO_QUALITY_CONSTANTS, ...constants } as typeof AUTO_QUALITY_CONSTANTS;
    this._displayMs = this._c.DISPLAY_DEFAULT_MS;
    // 缺省阶梯 = 阴影开、基准 2048、分辨率下限取 RES_STEPS 的最后一档；运行时开启时会按真实场景重建
    const res = this._c.RES_STEPS;
    const lastRes = res[res.length - 1];
    if (lastRes === undefined) throw new RangeError('AUTO_QUALITY_CONSTANTS.RES_STEPS 不能为空');
    this._ladder = buildQualityLadder({
      maxSseScale: this._c.MAX_SSE_SCALE,
      minRenderScale: lastRes,
      shadowEnabled: true,
      baseShadowSize: 2048,
    });
    this._metrics = this._computeMetrics(0, Number.NEGATIVE_INFINITY);
  }

  /** 当前档下标（越大画质越低）。 */
  get rung(): number { return this._rung; }
  get rungCount(): number { return this._ladder.length; }
  /** 当前档（副本）。 */
  get state(): QualityRung { return { ...this._rungAt(this._rung) }; }
  /** 最近一次评估的指标（只读引用）。 */
  get metrics(): Readonly<AutoQualityMetrics> { return this._metrics; }
  /** 决策日志（最新在末尾，副本）。 */
  get log(): readonly string[] { return [...this._log]; }
  /** 进行中的分辨率试步（副本）。 */
  get trial(): AutoQualityTrial | null { return this._trial ? { ...this._trial } : null; }
  /** 已在最后一档仍超预算，或被「分辨率无效」封顶。 */
  get saturated(): boolean { return this._saturated; }
  get futileResolution(): boolean { return this._futile !== null; }

  /**
   * 取第 i 档。下标由本类自己钳在 [0, length − 1]（start / setLadder / 各步长都经 Math.min / max），
   * 所以正常一定取得到；取不到说明内部状态被破坏，直接抛错而不是把 undefined 扩散出去。
   */
  private _rungAt(i: number): QualityRung {
    const r = this._ladder[i];
    if (r === undefined) {
      throw new Error(`AutoQualityController: 阶梯下标越界 ${i} / ${this._ladder.length}`);
    }
    return r;
  }

  // ── 配置 ───────────────────────────────────────────────────────────────────

  /** 换阶梯（maxSseScale / minRenderScale / 阴影开关变化时），下标钳到新长度。 */
  setLadder(ladder: QualityRung[], nowMs: number): void {
    if (!Array.isArray(ladder) || ladder.length === 0) {
      throw new RangeError('setLadder: 阶梯至少要有一档');
    }
    this._ladder = ladder.map((r) => ({ sseScale: r.sseScale, shadowScale: r.shadowScale, renderScale: r.renderScale }));
    this._rung = Math.min(Math.max(this._rung, 0), this._ladder.length - 1);
    // 档位含义变了，旧样本不再可比：等同一次时间线断裂
    if (this._started) this.noteDiscontinuity(nowMs);
  }

  /** 预算（ms）或 'auto'（按刷新率算）。非有限或 ≤ 0 → RangeError。 */
  setBudget(budgetMs: number | 'auto'): void {
    if (budgetMs !== 'auto' && (!Number.isFinite(budgetMs) || budgetMs <= 0)) {
      throw new RangeError(`budgetMs 须为有限正数或 'auto'，收到 ${String(budgetMs)}`);
    }
    this._budgetOverride = budgetMs;
  }

  setTouch(touch: boolean): void {
    this._touch = touch;
  }

  // ── 生命周期 ───────────────────────────────────────────────────────────────

  /** 开启：清测量、进预热、回到 `startRung`（记忆档位）。与当前档不同才返回决策（reason 'restore'）。 */
  start(nowMs: number, startRung = 0): AutoQualityDecision | null {
    if (!Number.isInteger(startRung) || startRung < 0) {
      throw new RangeError(`startRung 须为非负整数，收到 ${String(startRung)}`);
    }
    const from = this._rung;
    this._begin(nowMs, Math.min(startRung, this._ladder.length - 1));
    return from === this._rung ? null : this._decision(from, this._rung, 'restore', nowMs);
  }

  /** 关闭：恒回第 0 档（reason 'restore'）。 */
  stop(nowMs: number): AutoQualityDecision {
    const from = this._rung;
    this._begin(nowMs, 0);
    this._started = false;
    return this._decision(from, 0, 'restore', nowMs);
  }

  /** 保持开启，回第 0 档并重新预热。 */
  reset(nowMs: number): AutoQualityDecision {
    const from = this._rung;
    this._begin(nowMs, 0);
    return this._decision(from, 0, 'reset', nowMs);
  }

  /** 时间线断裂（画布尺寸变了 / 两帧间隔超过 GAP_MS）：清样本窗、重置驻留计时。 */
  noteDiscontinuity(nowMs: number): void {
    this._clearSamples();
    this._lastStepAt = nowMs;
    this._metrics = this._computeMetrics(nowMs, nowMs - this._c.WINDOW_MS);
  }

  /** 开启 / 关闭 / 重置的公共部分：清测量与全部抑制状态，回到 `rung`。 */
  private _begin(nowMs: number, rung: number): void {
    this._started = true;
    this._startedAt = nowMs;
    this._rung = rung;
    this._lastStepAt = nowMs;
    this._lastEvalAt = nowMs;
    this._lastProbeAt = nowMs;
    this._lastUpAt = Number.NEGATIVE_INFINITY;
    this._underCount = 0;
    this._holdUpUntil = 0;
    this._ceilingRung = Number.POSITIVE_INFINITY;
    this._ceilingUntil = 0;
    this._saturated = false;
    this._trial = null;
    this._trialSource = 'none';
    this._futile = null;
    this._clearSamples();
    this._metrics = this._computeMetrics(nowMs, nowMs - this._c.WINDOW_MS);
  }

  private _clearSamples(): void {
    this._frames = [];
    this._gpu = [];
    this._queue = [];
    this._displayPending = [];
  }

  // ── 样本入口 ───────────────────────────────────────────────────────────────

  /** 每个 rAF 一次（未出帧时 frameMs = null、cpuMs = NaN）。帧间隔不在 [MIN, MAX] 的按非法处理。 */
  pushFrame(sample: FrameSample): void {
    if (!this._started) return;
    const c = this._c;
    const now = sample.nowMs;
    if (now - this._lastStepAt < c.POST_STEP_BLANK_MS) return; // 调档后丢样本（含迟到的前帧样本）
    const fm = sample.frameMs;
    // 合法性判定与取值写在同一个表达式里，TS 才能把 fm 收窄成 number（不用断言）
    const frameMs = fm !== null && Number.isFinite(fm) && fm >= c.FRAME_MIN_MS && fm <= c.FRAME_MAX_MS ? fm : null;
    this._frames.push({ atMs: now, frameMs, cpuMs: Number.isFinite(sample.cpuMs) ? sample.cpuMs : NaN });
    if (frameMs !== null) this._noteDisplay(frameMs);
    this._trim(now);
  }

  /** 时间戳到账（`frameNowMs` = 样本所在帧的时间）。 */
  pushGpu(sample: GpuSample): void {
    if (!this._started) return;
    const t = sample.frameNowMs;
    if (t - this._lastStepAt < this._c.POST_STEP_BLANK_MS) return;
    if (!Number.isFinite(sample.gpuMs)) return;
    this._gpu.push({ atMs: t, v: sample.gpuMs });
    this._trim(t);
  }

  /** 提交→完成延迟到账（只留最近 QUEUE_SAMPLES 个）。 */
  pushQueue(sample: QueueSample): void {
    if (!this._started) return;
    if (sample.nowMs - this._lastStepAt < this._c.POST_STEP_BLANK_MS) return;
    if (!Number.isFinite(sample.queueMs) || sample.queueMs < 0) return;
    this._queue.push({ atMs: sample.nowMs, v: sample.queueMs });
    if (this._queue.length > this._c.QUEUE_SAMPLES) this._queue.splice(0, this._queue.length - this._c.QUEUE_SAMPLES);
    this._trim(sample.nowMs);
  }

  /** 刷新率估计（D6）：每攒满 DISPLAY_WINDOW 个有效帧间隔取 1/8 分位，只允许把估计往下拉。 */
  private _noteDisplay(frameMs: number): void {
    const c = this._c;
    this._displayPending.push(frameMs);
    if (this._displayPending.length < c.DISPLAY_WINDOW) return;
    const sorted = [...this._displayPending].sort((a, b) => a - b);
    const q = sorted[Math.floor(sorted.length * c.DISPLAY_QUANTILE)];
    this._displayPending = [];
    if (q === undefined) return; // 样本数 ≥ 1 时下标必然落在范围内，这里只是防御
    this._displayMs = Math.min(c.DISPLAY_DEFAULT_MS, Math.max(c.DISPLAY_MIN_MS, Math.min(this._displayMs, q)));
  }

  /** 样本只保留到「足够一次试步观察」的时长；常规指标另按 WINDOW_MS 取窗。 */
  private _trim(now: number): void {
    const c = this._c;
    const keepMs = Math.max(c.WINDOW_MS, 2 * c.TRIAL_SETTLE_MS + c.TRIAL_SKIP_MS);
    const cut = now - keepMs;
    while (this._frames.length > 0 && (this._frames[0] as FrameRec).atMs <= cut) this._frames.shift();
    while (this._gpu.length > 0 && (this._gpu[0] as ValRec).atMs <= cut) this._gpu.shift();
    while (this._queue.length > 0 && (this._queue[0] as ValRec).atMs <= cut) this._queue.shift();
  }

  // ── 指标 ───────────────────────────────────────────────────────────────────

  /**
   * 由样本窗算指标。`winFrom` = 窗口下界（不含）：常规评估传 now − WINDOW_MS；试步复核传
   * trial.at + TRIAL_SKIP_MS（after 必须与 before 同源，所以整份指标按同一窗口重算）。
   */
  private _computeMetrics(now: number, winFrom: number): AutoQualityMetrics {
    const c = this._c;
    const frameVals: number[] = [];
    const cpuVals: number[] = [];
    let frameCount = 0;
    for (const f of this._frames) {
      if (!(f.atMs > winFrom && f.atMs <= now)) continue;
      frameCount++;
      if (f.frameMs !== null) frameVals.push(f.frameMs);
      if (Number.isFinite(f.cpuMs)) cpuVals.push(f.cpuMs);
    }
    const gpuVals: number[] = [];
    for (const g of this._gpu) if (g.atMs > winFrom && g.atMs <= now) gpuVals.push(g.v);
    const frameMs = medianAtLeast3(frameVals);
    const cpuMs = medianAtLeast3(cpuVals);
    const gpuMs = medianAtLeast3(gpuVals);
    // 队列样本按「最近 N 个」取中位数（逐帧探针，旧样本已被挤出去）
    const queueMs = medianAtLeast3(this._queue.map((e) => e.v));
    const displayMs = this._displayMs;
    const budgetMs = this._budgetOverride === 'auto'
      ? computeBudgetMs(displayMs, this._touch) : this._budgetOverride;
    let timed = Number.isFinite(gpuMs);
    // 计时自检 ①：GPU 中位数不可能长期大于帧间隔，否则 timestampPeriod 不对 → 不信计时（只记一次日志）
    if (timed && Number.isFinite(frameMs) && gpuMs > frameMs * c.TIMING_DISTRUST_MUL + c.TIMING_DISTRUST_ADD) {
      timed = false;
      if (!this._distrustLogged) {
        this._distrustLogged = true;
        this._pushLog(`${this._sec(now)}s timing-distrust：gpu ${gpuMs.toFixed(1)} > frame ${frameMs.toFixed(1)}ms，改用帧间隔`);
      }
    }
    // 计时自检 ②：读数恒为 0（驱动不支持空 pass 时间戳）→ 同样弃用并记一次
    if (timed && gpuMs <= 0) {
      timed = false;
      if (!this._distrustLogged) {
        this._distrustLogged = true;
        this._pushLog(`${this._sec(now)}s timing-distrust：gpu 恒为 ${gpuMs.toFixed(1)}ms，改用帧间隔`);
      }
    }
    // behind：帧间隔明显慢于显示刷新、而主线程空闲 → GPU 跟不上（计时器可能低报），用帧折算等效成本
    const behind = frameCount >= c.BEHIND_MIN_SAMPLES && Number.isFinite(frameMs)
      && frameMs > displayMs * c.BEHIND_FACTOR && cpuMs < displayMs * c.IDLE_CPU_FACTOR
      ? (budgetMs * frameMs) / displayMs : 0;
    let cost = timed ? Math.max(gpuMs, behind) : (Number.isFinite(frameMs) ? Math.max(frameMs, behind) : NaN);
    // 低于 20 fps 一律认帧
    if (Number.isFinite(frameMs) && frameMs > c.SLOW_FRAME_MS) cost = Math.max(cost, frameMs);
    // 参照值：有可信计时时比预算；否则比显示帧（vsync 量化下刚好跟上的帧恒等于显示帧，按 80% 预算会恒判超载，D7）
    const reference = timed ? budgetMs : displayMs;
    const base = timed ? gpuMs : frameMs;
    const source: AutoQualityMetrics['source'] = !Number.isFinite(cost) ? 'none'
      : (behind > 0 && behind >= base ? 'behind' : (timed ? 'gpu' : 'frame'));
    const upBlocked = behind > 0 || (Number.isFinite(queueMs) && queueMs > displayMs * c.UP_BLOCK_QUEUE_FACTOR);
    return {
      displayMs, budgetMs, gpuMs, frameMs, cpuMs, queueMs,
      behindMs: behind, costMs: cost, ratio: cost / reference, timed, source, upBlocked,
    };
  }

  private _sec(now: number): string {
    return String(Math.round(now / 1000));
  }

  private _pushLog(line: string): void {
    this._log.push(line);
    while (this._log.length > this._c.LOG_SIZE) this._log.shift();
  }

  // ── 决策 ───────────────────────────────────────────────────────────────────

  /**
   * 评估一次（只在出帧时调用；内部按 EVAL_MS 节流）。返回 null = 本轮不调档。
   * 顺序：① 试步观察期优先 → ② 超预算降档 → ③ 富余恢复。
   */
  evaluate(nowMs: number): AutoQualityDecision | null {
    const c = this._c;
    if (!this._started || nowMs - this._lastEvalAt < c.EVAL_MS) return null;
    this._lastEvalAt = nowMs;
    const m = this._computeMetrics(nowMs, nowMs - c.WINDOW_MS);
    this._metrics = m;
    if (nowMs - this._startedAt < c.WARMUP_MS) return null;
    if (this._trial) return this._checkTrial(nowMs);
    const ratio = m.ratio;
    if (!Number.isFinite(ratio)) return null; // 样本不足
    const sinceStep = nowMs - this._lastStepAt;
    this._clearFutileIfExpired(nowMs, m);
    const last = this._ladder.length - 1;

    // ② 超预算 → 降档
    if (ratio > c.OVER) {
      this._underCount = 0;
      if (this._rung === last) { this._saturated = true; return null; } // 已在画质最低的最后一档
      if (sinceStep < (ratio > 2 ? c.HURRY_MS : c.DWELL_MS)) return null;
      if (nowMs - this._lastUpAt < c.BOUNCE_WINDOW_MS) {
        // 刚上调又掉下来 = 弹回：罚一段不许上调，并禁止重回正要离开的这一档
        this._holdUpUntil = Math.max(this._holdUpUntil, nowMs + c.BOUNCE_HOLD_MS);
        this._ceilingRung = this._rung;
        this._ceilingUntil = nowMs + c.CEILING_MS;
      }
      let to = Math.min(this._rung + (ratio > c.FAR_OVER ? 2 : 1), last);
      if (this._futile) to = Math.min(to, this._futile.ceilingRung); // 分辨率无效 → 不再往下
      if (to === this._rung) { this._saturated = true; return null; } // 被封顶，无处可降
      return this._stepTo(to, ratio > 2 ? 'down-hurry' : 'down', nowMs, m);
    }

    // ③ 富余 → 恢复。帧间隔模式看不到余量：跟得上显示即算「可恢复」，只走 30 s 探测（D7）
    const viaProbe = !m.timed;
    const canRestore = m.timed ? ratio < c.UNDER : ratio <= c.FRAME_KEEP_UP;
    this._underCount = canRestore ? this._underCount + 1 : 0;
    if (!canRestore || this._rung === 0 || m.upBlocked) return null;
    const farUnder = ratio < c.FAR_UNDER;
    if (!farUnder) {
      if (nowMs < this._holdUpUntil) return null;
      if (this._rung + 1 >= this._ceilingRung && nowMs < this._ceilingUntil) return null;
    }
    if (sinceStep < (farUnder ? c.DWELL_MS : c.UP_DWELL_MS)) return null;
    if (viaProbe) {
      if (nowMs - this._lastProbeAt < c.PROBE_MS) return null;
      this._lastProbeAt = nowMs;
    } else if (!farUnder && this._underCount < c.UP_CONFIRM) return null;
    return this._stepTo(Math.max(this._rung - (farUnder ? 2 : 1), 0), viaProbe && !farUnder ? 'probe-up' : 'up', nowMs, m);
  }

  /** 调到 `to` 档；常规降档且分辨率明显下降时建试步。 */
  private _stepTo(to: number, reason: StepReason, now: number, m: Readonly<AutoQualityMetrics>): AutoQualityDecision {
    const c = this._c;
    const fromRung = this._rungAt(this._rung);
    const toRung = this._rungAt(to);
    const pixelsSaved = toRung.renderScale < fromRung.renderScale
      ? 1 - (toRung.renderScale / fromRung.renderScale) ** 2 : 0;
    const d = this._decision(this._rung, to, reason, now, m);
    // 只有常规降档才试步：ratio > 2 的急降要尽快到底，而且此时量不出可信的前后差
    if (reason === 'down' && pixelsSaved > c.TRIAL_MIN_PIXELS) {
      this._trial = { fromRung: d.from, atMs: now, before: m.costMs, pixelsSaved };
      this._trialSource = m.source;
    }
    return d;
  }

  /** 落盘一次调档：改状态下标、重启测量、记日志。 */
  private _decision(from: number, to: number, reason: StepReason, now: number, m?: Readonly<AutoQualityMetrics>): AutoQualityDecision {
    this._rung = to;
    this._lastStepAt = now;
    if (reason === 'up' || reason === 'probe-up') this._lastUpAt = now;
    this._saturated = false;
    // 调档后的成本属于新档：旧样本清掉，之后 POST_STEP_BLANK_MS 内的样本照常丢弃
    this._frames = [];
    this._gpu = [];
    this._queue = [];
    let line = `${this._sec(now)}s ${reason} ${from}->${to}`;
    if (m) {
      line += ` cost ${m.costMs.toFixed(1)}/${(m.timed ? m.budgetMs : m.displayMs).toFixed(1)}ms ${m.source}`;
    }
    this._pushLog(line);
    return { from, to, reason, atMs: now, rung: { ...this._rungAt(to) } };
  }

  /**
   * 试步复核：满 TRIAL_SETTLE_MS 后取 [at + TRIAL_SKIP_MS, now] 内与 before 同源的中位数 `after`。
   * 省下的成本 < 少掉的像素份额 ÷ TRIAL_PAYS_DIV → 判「分辨率无效」，退回并封顶；否则留在新档。
   */
  private _checkTrial(now: number): AutoQualityDecision | null {
    const c = this._c;
    const trial = this._trial as AutoQualityTrial;
    if (now - trial.atMs < c.TRIAL_SETTLE_MS) return null;
    const m = this._computeMetrics(now, trial.atMs + c.TRIAL_SKIP_MS);
    const after = m.source === this._trialSource ? m.costMs : NaN;
    if (!Number.isFinite(after)) {
      // 取不到同源样本：等到 2 倍观察时长后放弃试步（保留当前档）
      if (now - trial.atMs < 2 * c.TRIAL_SETTLE_MS) return null;
      this._pushLog(`${this._sec(now)}s trial ${trial.fromRung}->${this._rung} 无同源样本，保留当前档`);
      this._trial = null;
      return null;
    }
    const costSaved = trial.before > 0 ? 1 - after / trial.before : 0;
    this._trial = null;
    if (costSaved < trial.pixelsSaved / c.TRIAL_PAYS_DIV) {
      this._futile = { cost: trial.before, atMs: now, ceilingRung: trial.fromRung };
      return this._stepTo(trial.fromRung, 'trial-revert', now, m);
    }
    this._pushLog(`${this._sec(now)}s trial ${trial.fromRung}->${this._rung} 省下 ${(costSaved * 100).toFixed(0)}%，保留新档`);
    return null;
  }

  /** 「分辨率无效」标记到期（满 FUTILE_HOLD_MS，或满 FUTILE_MIN_MS 且成本变化超过 ±FUTILE_CHANGE）即清除。 */
  private _clearFutileIfExpired(now: number, m: Readonly<AutoQualityMetrics>): void {
    const c = this._c;
    const f = this._futile;
    if (!f) return;
    const age = now - f.atMs;
    const changed = f.cost > 0 && Number.isFinite(m.costMs) && Math.abs(m.costMs / f.cost - 1) > c.FUTILE_CHANGE;
    if (age > c.FUTILE_HOLD_MS || (age > c.FUTILE_MIN_MS && changed)) this._futile = null;
  }

  /** 诊断快照（纯数据）。enabled / timingSupported / baseShadowSize / measureWindowRemainingMs 由运行时补。 */
  snapshot(nowMs: number): AutoQualityDebugSnapshot {
    const t = this._trial;
    return {
      rung: this._rung,
      rungCount: this._ladder.length,
      saturated: this._saturated,
      futileResolution: this._futile !== null,
      state: this.state,
      metrics: { ...this._metrics },
      trial: t ? { fromRung: t.fromRung, elapsedMs: nowMs - t.atMs, before: t.before, pixelsSaved: t.pixelsSaved } : null,
      ladder: this._ladder.map((r) => ({ ...r })),
      log: [...this._log],
    };
  }
}

// ── localStorage 记忆的纯逻辑（存储访问与 try / catch 在 AutoQualityRuntime）──────────

/** 屏幕指纹：画布 CSS 尺寸 + 设备像素比。不含 renderScale——分辨率档改的是后备缓冲，不是屏幕。 */
export interface AutoQualityScreen { w: number; h: number; dpr: number }

/** 记忆条目：稳定下来的档位 + 写入时的屏幕指纹。 */
export interface AutoQualityMemory extends AutoQualityScreen { rung: number }

/**
 * 解析 localStorage 里的记忆文本，得到开启时的起始档：
 * - 文本不是合法 JSON、形状不对、rung 不是非负整数 → 0（当作没有记忆）；
 * - 屏幕指纹（w / h / dpr）与当前不一致 → 0：记下的档位只对同样的像素负载有意义；
 * - 合法则钳到 [0, rungCount − 1]（之后阶梯配置变了也不会越界）。
 */
export function parseQualityMemory(raw: string | null, screen: AutoQualityScreen, rungCount: number): number {
  if (raw === null || !(rungCount > 0)) return 0;
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return 0; // 损坏 / 旧格式的文本：等同没有记忆（结构化结果，不是吞错）
  }
  if (typeof parsed !== 'object' || parsed === null) return 0;
  const m = parsed as Partial<AutoQualityMemory>;
  if (typeof m.rung !== 'number' || !Number.isInteger(m.rung) || m.rung < 0) return 0;
  if (m.w !== screen.w || m.h !== screen.h || m.dpr !== screen.dpr) return 0;
  return Math.min(m.rung, rungCount - 1);
}

/** 序列化记忆条目。字段顺序固定，所以「与已存不同」可以直接按文本比较。 */
export function serializeQualityMemory(entry: AutoQualityMemory): string {
  return JSON.stringify({ rung: entry.rung, w: entry.w, h: entry.h, dpr: entry.dpr });
}
