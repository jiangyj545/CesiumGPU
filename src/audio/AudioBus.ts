/**
 * AudioBus - WebAudio 音频基座模块（Saltline 技巧 9/11 提炼的基建）。
 *
 * 信号链：masterGain → DynamicsCompressorNode(threshold -10dB, ratio 6:1) → destination。
 * AudioContext 惰性创建：构造只保存工厂函数，首次 resume/play 时才 new
 * （页面加载即构造会触发 autoplay 警告，这里把创建推迟到用户手势时机）。
 *
 * token 节流（Saltline 语义 = 丢弃而非排队）：同名声源持有 {maxConcurrent,
 * minIntervalMs} 额度，超并发或间隔过短 → 直接拒绝（play 返回 null，不排队不积压）；
 * 活跃实例在 ended 信号上自动回收并发额度。完成信号异常会上报（不静默吞错）且照常回收。
 */

/** play() 的 token 节流参数（缺省均不节流）。 */
export interface PlayOptions {
  /** 同名声源最大并发实例数，达到即拒绝（按名声独立计数）。缺省 Infinity。 */
  maxConcurrent?: number;
  /** 同名声源两次播放的最小间隔（毫秒），低于即拒绝。缺省 0。 */
  minIntervalMs?: number;
}

/** 可发声实例：play() 成功返回值，调用方持有 node 可提前 stop()。 */
export interface StartedSound {
  /** 实例根音频节点。 */
  node: AudioNode;
  /** 播放完成信号：播放结束时 resolve，AudioBus 据此回收并发额度。 */
  ended: Promise<void>;
}

/**
 * 声源工厂：在给定 AudioContext 上构建并启动一个可发声实例，自行接线到总线输入。
 * 返回 null 表示构建失败（不计一次播放、不污染节流状态）；异常原样上抛。
 */
export type SoundFactory = (ctx: AudioContext, destination: AudioNode) => StartedSound | null;

/** AudioBus 构造选项。 */
export interface AudioBusOptions {
  /**
   * 上下文工厂：测试 / headless 环境注入缝（node 无真实 AudioContext）。
   * 缺省 () => new AudioContext()。
   */
  contextFactory?: () => AudioContext;
  /** token 节流用的单调时钟：测试注入缝。缺省 () => performance.now()。 */
  now?: () => number;
}

/** token 节流状态（按名声一条）。 */
interface ThrottleEntry {
  /** 当前活跃实例数。 */
  active: number;
  /** 上次成功播放时间戳；-Infinity = 从未播放（间隔检查恒通过）。 */
  lastPlayAt: number;
}

export class AudioBus {
  private readonly _contextFactory: () => AudioContext;
  /** token 节流用的单调时钟。 */
  private readonly _now: () => number;
  /** 惰性创建的上下文（null = 未创建或已 dispose）。 */
  private _context: AudioContext | null = null;
  /** 图输入端（masterGain），_ensureContext 时建立、dispose 时释放。 */
  private _masterGain: GainNode | null = null;
  /** 声源注册表：name → 工厂。 */
  private readonly _sounds = new Map<string, SoundFactory>();
  /** token 状态：name → 活跃实例数 / 上次播放时间戳。 */
  private readonly _throttle = new Map<string, ThrottleEntry>();
  private _disposed = false;

  constructor(options: AudioBusOptions = {}) {
    this._contextFactory = options.contextFactory ?? (() => new AudioContext());
    this._now = options.now ?? (() => performance.now());
  }

  /** 上下文状态：未创建 = suspended，已 dispose = closed，其余透传实时状态。 */
  get state(): AudioContextState {
    if (this._disposed) return 'closed';
    if (!this._context) return 'suspended';
    return this._context.state;
  }

  /**
   * 底层 AudioContext(惰性;未 resume 时为 null)。供连续声景类宿主
   * (OceanSoundscape)复用同一 context——每页一个 AudioContext,避免
   * 多 context 硬件开销与 autoplay 管理分叉。
   */
  get context(): AudioContext | null {
    return this._context;
  }

  /** 总线输入端(masterGain;未接线时 null)。声源/声景的 connect 目的地。 */
  get busInput(): AudioNode | null {
    return this._masterGain;
  }

  /**
   * 恢复音频图（幂等：running 态直接返回）。首次调用惰性创建上下文。
   * @throws dispose 之后（上下文已关闭，重启音频图应新建 AudioBus）。
   */
  async resume(): Promise<void> {
    if (this._disposed) {
      throw new Error('AudioBus.resume: 总线已 dispose（重启音频图请新建 AudioBus）');
    }
    if (this._context?.state === 'running') return; // 幂等短路
    const ctx = this._ensureContext();
    await ctx.resume();
  }

  /** 挂起音频图；上下文未创建或已 dispose 时为安全 no-op（无图可挂起）。 */
  async suspend(): Promise<void> {
    if (this._disposed || !this._context) return;
    await this._context.suspend();
  }

  /** 注册声源工厂（同名声源覆盖旧工厂）。 */
  register(name: string, factory: SoundFactory): void {
    if (this._disposed) {
      throw new Error(`AudioBus.register: 总线已 dispose（"${name}"）`);
    }
    this._sounds.set(name, factory);
  }

  /**
   * 播放已注册声源（token 节流：丢弃而非排队）。
   *
   * @returns 成功返回实例（node 可提前 stop）；策略性拒绝返回 null——
   * 超并发（active ≥ maxConcurrent）、间隔过短（now - lastPlayAt < minIntervalMs）、
   * 未知名、已 dispose、工厂构建失败。被拒的播放不排队不积压。
   * 工厂异常原样上抛（不静默吞错）；构建失败不计播放次数、不写节流状态。
   */
  play(name: string, opts: PlayOptions = {}): StartedSound | null {
    if (this._disposed) return null;
    const factory = this._sounds.get(name);
    if (!factory) return null;

    const entry = this._throttle.get(name) ?? { active: 0, lastPlayAt: Number.NEGATIVE_INFINITY };
    const maxConcurrent = opts.maxConcurrent ?? Infinity;
    const minIntervalMs = opts.minIntervalMs ?? 0;

    const now = this._now();
    if (entry.active >= maxConcurrent) return null;         // 并发额度耗尽
    if (now - entry.lastPlayAt < minIntervalMs) return null; // 间隔过短（首次 lastPlayAt=-Inf 恒通过）

    const ctx = this._ensureContext();
    const started = factory(ctx, this._masterGain!);
    if (!started) return null; // 构建失败：不计播放、节流状态不动

    entry.active += 1;
    entry.lastPlayAt = now;
    this._throttle.set(name, entry);

    // 实例结束 → 回收并发额度。ended 若 reject：上报（catch 不静默吞错）且照常回收——
    // 完成信号异常不改变"实例已结束"的事实。
    const recycle = () => {
      entry.active = Math.max(0, entry.active - 1);
    };
    started.ended.then(recycle, (err) => {
      console.error(`AudioBus.play: "${name}" 播放完成信号异常`, err);
      recycle();
    });
    return started;
  }

  /**
   * 销毁：关闭上下文、清空注册表与节流状态（幂等，可重复调用）。
   * @throws 上下文 close() 失败时上报并原样上抛。
   */
  async dispose(): Promise<void> {
    if (this._disposed) return;
    this._disposed = true;
    this._sounds.clear();
    this._throttle.clear();
    const ctx = this._context;
    this._context = null;
    this._masterGain = null;
    if (!ctx) return;
    try {
      await ctx.close();
    } catch (err) {
      console.error('AudioBus.dispose: 关闭 AudioContext 失败', err);
      throw err;
    }
  }

  /** 惰性创建上下文并接线主图 masterGain → compressor(-10dB, 6:1) → destination。 */
  private _ensureContext(): AudioContext {
    if (this._context) return this._context;
    const ctx = this._contextFactory();
    this._context = ctx;
    const masterGain = ctx.createGain();
    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -10;
    compressor.ratio.value = 6;
    masterGain.connect(compressor);
    compressor.connect(ctx.destination);
    this._masterGain = masterGain;
    return ctx;
  }
}

export default AudioBus;
