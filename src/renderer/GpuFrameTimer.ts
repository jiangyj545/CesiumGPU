/**
 * GpuFrameTimer — GPU 帧计时（WebGPU `timestamp-query` 环形回读）。
 *
 * 大白话：在每一帧的命令流最前面和最后面各插一个「空的中转站」，让 GPU 在这两个位置各盖一个
 * 时间戳章，两个章的差就是这一帧 GPU 实际忙了多久。结果要拷到一块 CPU 能读的小缓冲里再异步
 * 取回；为了不卡主线程，准备几块小缓冲轮着用（环形）。
 *
 * 专业版：需要可选特性 `timestamp-query`。帧首 / 帧尾各一个零 dispatch 的 compute pass，经
 * `timestampWrites` 写入同一个 `GPUQuerySet`（type `'timestamp'`）；帧尾在同一 encoder 内
 * `resolveQuerySet` → `copyBufferToBuffer` 到该槽的 staging 缓冲；**submit 之后**才 `mapAsync`
 * 回读（挂起映射的缓冲不能再当拷贝目的地，所以拷贝与回读必须分两处调用）。全程无同步等待。
 *
 * 为什么用两个空 pass 而不是取「第一个 / 最后一个真实 pass」：首末真实 pass 随阴影、后处理
 * 开关变化，夹不准；空 pass 零成本且位置固定。
 *
 * 设计文档：`.omc/plans/tier3/wave1-auto-quality.md` 4.2。本模块只依赖 WebGPU 类型。
 */

/** 时间戳刻度（读数 × 它 = 纳秒）。`timestampPeriod` 在 @webgpu/types 0.1.69 里未声明，需类型收窄。 */
function timestampPeriodNs(device: GPUDevice): number {
  const info = (device as GPUDevice & { adapterInfo?: { timestampPeriod?: number } }).adapterInfo;
  const period = info?.timestampPeriod;
  return period !== undefined && Number.isFinite(period) && period > 0 ? period : 1;
}

/**
 * resolve 缓冲里每个槽占的字节数。每槽其实只写 16 字节（两个 u64），但起点必须 256 对齐：
 * WebGPU 规范要求 `GPUCommandEncoder.resolveQuerySet` 的 `destinationOffset` 是 256 的倍数
 * （对齐校验，规范原文「destinationOffset must be a multiple of 256」）。
 * 曾经按「16 × 槽数」分配、偏移用 `slot × 16`，真机上报
 * `ResolveQuerySet destination offset (16|32|48) is not a multiple of 256` → 命令缓冲失效 →
 * 整帧作废，四个槽只有槽 0 能用。
 */
const QUERY_RESOLVE_ALIGNMENT = 256;

export class GpuFrameTimer {
  /** 适配器是否支持 `timestamp-query`；不支持时本类全部方法都是空操作（零回归）。 */
  readonly supported: boolean;
  /** 每帧 GPU 耗时（ms）到账回调：`(seq, ms)`。`seq` = 调 beginFrame / endFrame 时传入的帧序号。 */
  onSample: ((seq: number, gpuMs: number) => void) | null = null;

  private readonly _ringSlots: number;
  private readonly _periodNs: number;
  private _querySet: GPUQuerySet | null = null;
  /** resolve 缓冲：每槽 QUERY_RESOLVE_ALIGNMENT 字节（前 16 字节有效），槽起点才满足 256 对齐。 */
  private _resolve: GPUBuffer | null = null;
  /** 每槽一个 16 字节 staging 缓冲（两个 u64 时间戳）。 */
  private _staging: GPUBuffer[] = [];
  /** 该槽是否还有未完成的 mapAsync（同一槽同一时刻最多一个在途映射）。 */
  private _mapped: boolean[] = [];
  private _destroyed = false;
  /** 回读失败一次后停用后续回读（错误已上报，不反复刷屏）。 */
  private _readbackBroken = false;

  constructor(device: GPUDevice, ringSlots = 4) {
    if (!Number.isInteger(ringSlots) || ringSlots < 1) {
      throw new RangeError(`ringSlots 须为正整数，收到 ${String(ringSlots)}`);
    }
    // 防御性可选链：测试桩 device 可能没有 features（与 supported=false 同义）
    this.supported = device.features?.has('timestamp-query') === true;
    this._ringSlots = ringSlots;
    this._periodNs = timestampPeriodNs(device);
    if (!this.supported) return; // 不支持 = 不建任何 GPU 对象
    this._querySet = device.createQuerySet({ label: 'AutoQuality.FrameQuerySet', type: 'timestamp', count: 2 * ringSlots });
    const resolveUsage = GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    this._resolve = device.createBuffer({
      // 每槽 256 字节而不是 16：槽起点必须 256 对齐（见 QUERY_RESOLVE_ALIGNMENT）
      label: 'AutoQuality.FrameTsResolve', size: QUERY_RESOLVE_ALIGNMENT * ringSlots,
      usage: resolveUsage,
    });
    for (let i = 0; i < ringSlots; i++) {
      this._staging.push(device.createBuffer({
        label: `AutoQuality.FrameTsStaging${i}`, size: 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }));
      this._mapped.push(false);
    }
  }

  /** 帧首：空 compute pass 写 beginning 时间戳。须在整帧命令编码之前调用。 */
  beginFrame(encoder: GPUCommandEncoder, seq: number): void {
    const qs = this._querySet;
    if (!qs || this._destroyed) return;
    const begin = (seq % this._ringSlots) * 2;
    encoder.beginComputePass({
      label: 'AutoQuality.TimestampBegin',
      timestampWrites: { querySet: qs, beginningOfPassWriteIndex: begin },
    }).end();
  }

  /**
   * 帧尾：空 compute pass 写 end 时间戳 + resolve + 拷到该槽 staging。须在整帧命令编码之后、
   * submit 之前调用。返回本帧是否已拷贝——槽仍在上一次的映射中则跳过拷贝（该帧样本丢弃，
   * 不报错），调用方据此决定要不要调 readback。
   */
  endFrame(encoder: GPUCommandEncoder, seq: number): boolean {
    const qs = this._querySet;
    const resolve = this._resolve;
    if (!qs || !resolve || this._destroyed) return false;
    const slot = seq % this._ringSlots;
    const end = slot * 2 + 1;
    encoder.beginComputePass({
      label: 'AutoQuality.TimestampEnd',
      timestampWrites: { querySet: qs, endOfPassWriteIndex: end },
    }).end();
    // 槽在 resolve 缓冲里的起点：步距是 256（规范对齐要求），不是 16
    const resolveOffset = slot * QUERY_RESOLVE_ALIGNMENT;
    encoder.resolveQuerySet(qs, slot * 2, 2, resolve, resolveOffset);
    const staging = this._staging[slot];
    if (!staging || this._mapped[slot]) return false; // 槽仍在上一次的映射中（或槽缺失）→ 不拷贝
    // 只搬该槽的 16 字节到 staging（源 / 目的偏移与长度都是 4 的倍数，满足 copyBufferToBuffer 的对齐要求）
    encoder.copyBufferToBuffer(resolve, resolveOffset, staging, 0, 16);
    return true;
  }

  /**
   * 回读该帧的两个时间戳并异步回调 `onSample(seq, ms)`。必须在 `queue.submit` **之后**调用
   * （挂起映射的缓冲不能再当拷贝目的地，所以拷贝与回读分两处）。槽仍在上一次的映射中、已销毁、
   * 或回读已停用时为 no-op（该帧样本丢弃）。无同步等待：同一槽至多一个在途 mapAsync。
   */
  readback(seq: number): void {
    const staging = this._staging[seq % this._ringSlots];
    const slot = seq % this._ringSlots;
    if (!staging || this._destroyed || this._readbackBroken || this._mapped[slot]) return;
    this._mapped[slot] = true;
    const period = this._periodNs;
    staging
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        // destroy() 会解除映射并作废缓冲：此后不再读
        if (this._destroyed) return;
        const q = new BigUint64Array(staging.getMappedRange().slice(0));
        // 先解除映射再回调：回调方可能立刻复用本槽
        staging.unmap();
        this._mapped[slot] = false;
        const ticks = q[1] > q[0] ? q[1] - q[0] : 0n;
        this.onSample?.(seq, (Number(ticks) * period) / 1e6);
      })
      .catch((err: unknown) => {
        this._mapped[slot] = false;
        if (this._destroyed) return; // destroy() 中止在途映射属预期，静默返回
        // Invariant 1：不吞错——告警一次并停用后续回读（多槽同时失败也只报一次）
        if (!this._readbackBroken) {
          this._readbackBroken = true;
          console.warn('AutoQuality: GPU 时间戳回读失败，已停用后续回读', err);
        }
      });
  }

  /** 释放全部 GPU 资源；在途的 mapAsync 会随缓冲销毁被 reject，已按「静默返回」处理。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    for (const b of this._staging) b.destroy();
    this._resolve?.destroy();
    this._querySet?.destroy();
  }
}
