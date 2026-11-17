/**
 * Scheduler – 随机环境事件调度器（纯逻辑，node 可测）。
 *
 * 来源：Saltline 技巧 10（Saltline:5814 的 `A -= dt; A<=0 → A=30+rng()*30`
 * 模式）：具名事件按「区间内随机间隔」反复触发，每次触发后用新的随机
 * 间隔重排下一次。随机间隔天然去周期化，适合天气切换、随机特效、
 * 氛围事件等不希望出现固定节拍的环境行为。
 *
 * 时基由宿主驱动：每帧（或固定步进）调用 {@link Scheduler.update} 累积推进，
 * 到点触发回调。回调抛错只 console.error 并照常重排（不吞错、不中断
 * 其他事件）。rng 可注入以便测试确定性（默认 Math.random）。
 */

/** 触发回调签名（name = 注册时的事件名）。 */
export type SchedulerCallback = (name: string) => void;

/**
 * 间隔区间 `[minS, maxS]`（秒，含端点）。每次取
 * `minS + rng() * (maxS - minS)`，rng()=0 得 minS、rng()→1 逼近 maxS。
 */
export type IntervalRange = readonly [number, number];

export interface SchedulerScheduleOptions {
  /**
   * 首次立即触发：剩余时间置 0，下一次 {@link Scheduler.update} 即触发
   * （即使 dt=0 也视为到点）。之后的间隔仍按区间随机。
   */
  immediate?: boolean;
}

/** 内部事件条目。 */
interface ScheduledEvent {
  name: string;
  minS: number;
  maxS: number;
  callback: SchedulerCallback;
  /** 距下次触发的剩余秒数（<=0 视为到点）。 */
  remainingS: number;
}

export class Scheduler {
  private readonly _rng: () => number;
  private readonly _events = new Map<string, ScheduledEvent>();
  /** update 执行中标记：防回调内重入 update 破坏时基。 */
  private _updating = false;

  /**
   * @param rng 随机源，可注入以便测试确定性（默认 Math.random）。
   */
  constructor(rng: () => number = Math.random) {
    this._rng = rng;
  }

  /**
   * 注册具名事件。首次间隔在区间内随机；每次触发后自动以新的随机
   * 间隔重排下一次。同名重复注册为覆盖（沿用首次随机的时点语义）。
   *
   * @param name 事件名（cancel/pending 的键）。
   * @param intervalRange 间隔区间 `[minS, maxS]`（秒，需有限且 max >= min）。
   * @param callback 触发回调，收到事件名。
   * @param opts `immediate: true` 时首次立即触发。
   */
  schedule(
    name: string,
    intervalRange: IntervalRange,
    callback: SchedulerCallback,
    opts?: SchedulerScheduleOptions,
  ): void {
    // 先校验后写入：非法区间在注册时抛，而不是等到 update 才炸。
    const [minS, maxS] = intervalRange;
    if (!Number.isFinite(minS) || !Number.isFinite(maxS) || maxS < minS) {
      throw new TypeError(
        `Scheduler.schedule: "${name}" 的 intervalRange 无效（${minS}~${maxS}），需有限且 max >= min`,
      );
    }
    if (typeof callback !== 'function') {
      throw new TypeError(`Scheduler.schedule: "${name}" 的 callback 必须为函数`);
    }
    const immediate = opts?.immediate === true;
    this._events.set(name, {
      name,
      minS,
      maxS,
      callback,
      // immediate 用剩余 0 表示「下一帧到点」；否则首帧抽一个随机间隔。
      remainingS: immediate ? 0 : minS + this._rng() * (maxS - minS),
    });
  }

  /**
   * 时基推进：全部事件剩余时间减 dtS，到点触发并以新的随机间隔重排。
   * 过冲不结转（对齐 Saltline 的 `A=30+rng()*30` 直接重置语义）。
   *
   * 回调抛错：console.error 后照常重排、继续处理其余事件。回调内
   * cancel/重排同事件是安全的（按注册对象身份判定，旧条目不再重排）；
   * 回调内重入 update 会被忽略并告警。
   *
   * @param dtS 本帧经过的秒数（>=0）。
   */
  update(dtS: number): void {
    if (this._updating) {
      console.error('[Scheduler] update() 在回调中重入被忽略（会破坏时基累积）。');
      return;
    }
    this._updating = true;
    try {
      // 快照迭代：回调内 cancel/schedule 不影响本次遍历；身份比对保证
      // 被取消或被重新注册的旧条目不再触发/重排。
      const snapshot = Array.from(this._events.values());
      for (const ev of snapshot) {
        if (this._events.get(ev.name) !== ev) {
          continue; // 回调已 cancel 或覆盖本事件
        }
        ev.remainingS -= dtS;
        // 1e-9 容差：宿主分帧推进（如 29.9+0.1）在 IEEE754 下会过冲出
        // 4e-15 量级的浮点尘，严格 >0 判定会漏触发。
        if (ev.remainingS > 1e-9) {
          continue;
        }
        try {
          ev.callback(ev.name);
        } catch (err) {
          console.error(`[Scheduler] 事件 "${ev.name}" 回调抛错（已重排继续调度）:`, err);
        }
        // 仅当回调没有 cancel/覆盖本事件时才重排（新的随机间隔）。
        if (this._events.get(ev.name) === ev) {
          ev.remainingS = ev.minS + this._rng() * (ev.maxS - ev.minS);
        }
      }
    } finally {
      this._updating = false;
    }
  }

  /** 取消事件（不存在时静默无害）。 */
  cancel(name: string): void {
    this._events.delete(name);
  }

  /** 清空全部事件。 */
  clear(): void {
    this._events.clear();
  }

  /** 待触发事件名列表（注册顺序）。 */
  get pending(): string[] {
    return Array.from(this._events.keys());
  }
}

export default Scheduler;
