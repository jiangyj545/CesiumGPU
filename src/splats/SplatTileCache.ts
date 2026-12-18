// SplatTileCache：分块流送的状态机 / 加载队列 / 失败重试 / LRU 驱逐（零依赖，loader 可注入便于单测）。
//
// 状态机：pending → loading → resident（成功）；loading 失败在重试次数内回 pending 按退避重排，
// 耗尽 → failed（终态，不自动重试，须显式 retry(url)）。selected 集永不驱逐；resident 超出
// maxResidentSplats / maxResidentTiles 时按 lastSelectedFrame 升序（平局 url 升序）驱逐不在
// 保护集的 resident 条目（从表删除，条目对象保留 state/value 交给 onEvict 销毁 GPU 资源）。
//
// 并发：最多 maxConcurrentLoads 个 loader 在途；同 url 去重（同一条目、只加载一次）。
// 失败重试：共尝试 1 + loadRetries 次；第 k 次重试（k 从 0 起）前等待 retryDelayMs·2^k 毫秒，
// 等待 ≤ 0 时改走微任务。耗尽后 onError 只调一次。
// 销毁：abort 全部在途、清定时器与条目、此后忽略迟到结果且不再触发任何回调；不触发 onEvict。

/** 块加载状态。 */
export type SplatTileState = 'pending' | 'loading' | 'resident' | 'failed';

/** 缓存条目（url 键；value 由 loader 或 setResident 提供）。 */
export interface SplatTileCacheEntry<T = unknown> {
  /** 块 URL（键）。 */
  readonly url: string;
  /** 该块的高斯数（计入常驻预算）。 */
  count: number;
  /** 当前状态。 */
  state: SplatTileState;
  /** 就绪后的值（非 resident 时为 null；被驱逐后仍保留原值供 onEvict 清理）。 */
  value: T | null;
  /** 最近一次错误（pending/loading 重试中为上次失败原因；无错为 null）。 */
  error: Error | null;
  /** 已发起的加载尝试次数（每次 start 加 1；retry 重置为 0）。 */
  attempts: number;
  /** 最近一次被选中时的帧号（初始 −1；LRU 升序驱逐键）。 */
  lastSelectedFrame: number;
}

/** loader 回调：返回（或 resolve）就绪值；destroy/取消时 signal 会 abort。 */
export type SplatTileLoader<T = unknown> = (
  entry: SplatTileCacheEntry<T>,
  signal: AbortSignal,
) => Promise<T> | T;

/** SplatTileCache 构造选项。 */
export interface SplatTileCacheOptions<T = unknown> {
  /** 常驻高斯上限（非负安全整数或 Infinity，缺省 Infinity）。 */
  maxResidentSplats?: number;
  /** 常驻块数上限（非负安全整数或 Infinity，缺省 Infinity）。 */
  maxResidentTiles?: number;
  /** 同时在途加载上限（正整数，缺省 4）。 */
  maxConcurrentLoads?: number;
  /** 失败后重试次数（非负安全整数，缺省 2 → 总尝试 3 次）。 */
  loadRetries?: number;
  /** 首次重试退避毫秒（有限非负数，缺省 250；第 k 次重试等待 retryDelayMs·2^k）。 */
  retryDelayMs?: number;
  /** 加载函数；缺省时不自动加载（手动 setResident / markFailed 路径）。 */
  loader?: SplatTileLoader<T>;
  /** 条目转入 resident 后调用。 */
  onResident?: (entry: SplatTileCacheEntry<T>) => void;
  /** 条目被 LRU 驱逐时调用（destroy 不调用）。 */
  onEvict?: (entry: SplatTileCacheEntry<T>) => void;
  /** 重试耗尽转入 failed 后调用一次（或 markFailed 手动失败时调用）。 */
  onError?: (entry: SplatTileCacheEntry<T>, error: Error) => void;
}

interface InflightLoad {
  controller: AbortController;
  /** 本次加载的代次（start 时分配；过期结果丢弃）。 */
  gen: number;
}

function normalizeError(err: unknown): Error {
  if (err instanceof Error) return err;
  return new Error(String(err));
}

function fail(message: string): never {
  throw new Error(`SplatTileCache: ${message}`);
}

function assertPositiveCount(count: unknown, label: string): number {
  if (typeof count !== 'number' || !Number.isSafeInteger(count) || count < 1) {
    fail(`${label} 须为正安全整数，实际 ${String(count)}`);
  }
  return count;
}

function assertCap(v: unknown, label: string): number {
  if (v === Infinity) return Infinity;
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) {
    fail(`${label} 须为非负安全整数或 Infinity，实际 ${String(v)}`);
  }
  return v;
}

/**
 * 3DGS 分块流送缓存：选块结果驱动的加载队列 + 重试 + LRU 驱逐。
 *
 * 典型用法（SplatLayer）：
 *   const cache = new SplatTileCache({ loader, maxResidentSplats, onResident, onEvict, onError });
 *   cache.markSelected(visibleUrls, frame);          // 更新保护集 + touch
 *   for (const t of visibleTiles) cache.acquire(t.url, t.count);  // 入队/去重
 *   cache.evict();                                    // 超限时驱逐（保护集不驱逐）
 * 手动路径（无 loader）：acquire(url, count) 建 pending 条目 → setResident(url, value) / markFailed(url, err)。
 */
export class LruTileCache<T = unknown> {
  private readonly _entries = new Map<string, SplatTileCacheEntry<T>>();
  private readonly _queue: string[] = [];
  private readonly _queued = new Set<string>();
  private readonly _inflight = new Map<string, InflightLoad>();
  private readonly _retryTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private readonly _gen = new Map<string, number>();
  private _genSeq = 0;
  private _protected = new Set<string>();
  private _residentSplats = 0;
  private _residentTiles = 0;
  private _destroyed = false;

  private readonly _maxResidentSplats: number;
  private readonly _maxResidentTiles: number;
  private readonly _maxConcurrentLoads: number;
  private readonly _loadRetries: number;
  private readonly _retryDelayMs: number;
  private readonly _loader: SplatTileLoader<T> | undefined;
  private readonly _onResident: ((entry: SplatTileCacheEntry<T>) => void) | undefined;
  private readonly _onEvict: ((entry: SplatTileCacheEntry<T>) => void) | undefined;
  private readonly _onError: ((entry: SplatTileCacheEntry<T>, error: Error) => void) | undefined;

  constructor(options: SplatTileCacheOptions<T> = {}) {
    this._maxResidentSplats = assertCap(options.maxResidentSplats ?? Infinity, 'maxResidentSplats');
    this._maxResidentTiles = assertCap(options.maxResidentTiles ?? Infinity, 'maxResidentTiles');
    const maxConcurrent = options.maxConcurrentLoads ?? 4;
    if (!Number.isSafeInteger(maxConcurrent) || maxConcurrent < 1) {
      fail(`maxConcurrentLoads 须为正整数，实际 ${String(maxConcurrent)}`);
    }
    this._maxConcurrentLoads = maxConcurrent;
    const retries = options.loadRetries ?? 2;
    if (!Number.isSafeInteger(retries) || retries < 0) {
      fail(`loadRetries 须为非负安全整数，实际 ${String(retries)}`);
    }
    this._loadRetries = retries;
    const delay = options.retryDelayMs ?? 250;
    if (!Number.isFinite(delay) || delay < 0) {
      fail(`retryDelayMs 须为有限非负数，实际 ${String(delay)}`);
    }
    this._retryDelayMs = delay;
    if (options.loader !== undefined && typeof options.loader !== 'function') fail('loader 须为函数');
    this._loader = options.loader;
    if (options.onResident !== undefined && typeof options.onResident !== 'function') fail('onResident 须为函数');
    this._onResident = options.onResident;
    if (options.onEvict !== undefined && typeof options.onEvict !== 'function') fail('onEvict 须为函数');
    this._onEvict = options.onEvict;
    if (options.onError !== undefined && typeof options.onError !== 'function') fail('onError 须为函数');
    this._onError = options.onError;
  }

  /** 常驻高斯总数（Σcount）。 */
  get residentSplats(): number {
    return this._residentSplats;
  }

  /** 常驻块数。 */
  get residentTiles(): number {
    return this._residentTiles;
  }

  /** 正在加载的块数。 */
  get loadingCount(): number {
    let n = 0;
    for (const e of this._entries.values()) if (e.state === 'loading') n++;
    return n;
  }

  /** 等待加载的块数（含重试退避中的）。 */
  get pendingCount(): number {
    let n = 0;
    for (const e of this._entries.values()) if (e.state === 'pending') n++;
    return n;
  }

  /** 已失败块数。 */
  get failedCount(): number {
    let n = 0;
    for (const e of this._entries.values()) if (e.state === 'failed') n++;
    return n;
  }

  /** 缓存内条目总数。 */
  get size(): number {
    return this._entries.size;
  }

  /** 是否已销毁。 */
  get destroyed(): boolean {
    return this._destroyed;
  }

  /** 取条目（不存在返回 undefined）。 */
  get(url: string): SplatTileCacheEntry<T> | undefined {
    return this._entries.get(url);
  }

  /** 是否存在该 url 的条目（任意状态）。 */
  has(url: string): boolean {
    return this._entries.has(url);
  }

  /** 全部条目（插入顺序快照）。 */
  list(): SplatTileCacheEntry<T>[] {
    return Array.from(this._entries.values());
  }

  /**
   * 请求一块：不存在则建 pending 条目（有 loader 时入队）；已存在则按当前状态返回并可选更新 count。
   * failed 条目不会自动重试（须调用 retry(url)）；loading 条目只更新 count；resident 更新 count 会同步常驻计数。
   * 退避等待中的 pending 条目再 acquire 不会绕过退避（不立即重启加载，等退避定时器到点自然启动）。
   */
  acquire(url: string, count?: number): SplatTileCacheEntry<T> {
    this._assertAlive();
    if (typeof url !== 'string' || url.length === 0) fail(`url 须为非空字符串，实际 ${String(url)}`);
    const nextCount = count !== undefined ? assertPositiveCount(count, 'count') : undefined;
    let entry = this._entries.get(url);
    if (entry === undefined) {
      entry = {
        url,
        count: nextCount ?? 1,
        state: 'pending',
        value: null,
        error: null,
        attempts: 0,
        lastSelectedFrame: -1,
      };
      this._entries.set(url, entry);
      if (this._loader !== undefined) {
        this._enqueue(url);
        this._pump();
      }
      return entry;
    }
    if (nextCount !== undefined && nextCount !== entry.count) {
      if (entry.state === 'resident') {
        this._residentSplats += nextCount - entry.count;
      }
      entry.count = nextCount;
    }
    if (entry.state === 'pending' && this._loader !== undefined && !this._retryTimers.has(url)) {
      // 退避等待中的条目不因 acquire 而绕过退避：留在队列外，到点由退避定时器 fire() 入队启动。
      this._enqueue(url);
      this._pump();
    }
    return entry;
  }

  /** 更新条目的 lastSelectedFrame（帧号须为有限数；条目不存在则忽略）。 */
  touch(url: string, frame: number): void {
    this._assertAlive();
    if (typeof frame !== 'number' || !Number.isFinite(frame)) fail(`frame 须为有限数，实际 ${String(frame)}`);
    const entry = this._entries.get(url);
    if (entry !== undefined) entry.lastSelectedFrame = frame;
  }

  /**
   * 设置当前选中集（保护集，驱逐时永不驱逐）+ 对已有条目 touch(url, frame)。
   * 记住的保护集会在后续自动驱逐（成功提交后）与 evict() 无参时使用。
   */
  markSelected(urls: Iterable<string>, frame: number): void {
    this._assertAlive();
    if (typeof frame !== 'number' || !Number.isFinite(frame)) fail(`frame 须为有限数，实际 ${String(frame)}`);
    // 先把全部 url 校验完再落状态：校验失败不留下半更新的帧号（脏状态）。
    const next = new Set<string>();
    for (const url of urls) {
      if (typeof url !== 'string' || url.length === 0) fail(`选中集 url 须为非空字符串，实际 ${String(url)}`);
      next.add(url);
    }
    this._protected = next;
    for (const url of next) {
      const entry = this._entries.get(url);
      if (entry !== undefined) entry.lastSelectedFrame = frame;
    }
  }

  /**
   * 按常驻上限驱逐：当 residentSplats > maxResidentSplats 或 residentTiles > maxResidentTiles 时，
   * 反复挑 lastSelectedFrame 最小（平局 url 升序）的「非保护」resident 条目驱逐，直到不超限或无候选。
   * selected 给出时用它作本次保护集，否则用 markSelected 记住的集合。返回被驱逐条目数组（含原 value）。
   */
  evict(selected?: Iterable<string>): SplatTileCacheEntry<T>[] {
    this._assertAlive();
    const protect = selected !== undefined ? new Set<string>(selected) : this._protected;
    return this._evictOverflow(protect);
  }

  /** 手动路径：把条目置为 resident（+value；可选更新 count）。无 loader 或外部加载完成时用。 */
  setResident(url: string, value: T, count?: number): SplatTileCacheEntry<T> {
    this._assertAlive();
    if (typeof url !== 'string' || url.length === 0) fail(`url 须为非空字符串，实际 ${String(url)}`);
    const nextCount = count !== undefined ? assertPositiveCount(count, 'count') : undefined;
    let entry = this._entries.get(url);
    if (entry === undefined) {
      entry = {
        url,
        count: nextCount ?? 1,
        state: 'pending',
        value: null,
        error: null,
        attempts: 0,
        lastSelectedFrame: -1,
      };
      this._entries.set(url, entry);
    }
    this._cancelInFlight(url);
    const wasResident = entry.state === 'resident';
    if (wasResident) {
      this._residentSplats -= entry.count;
      this._residentTiles -= 1;
    }
    if (nextCount !== undefined) entry.count = nextCount;
    entry.value = value;
    entry.error = null;
    entry.state = 'resident';
    this._residentSplats += entry.count;
    this._residentTiles += 1;
    try {
      this._onResident?.(entry);
    } finally {
      this._evictOverflow(this._protected);
      this._pump();
    }
    return entry;
  }

  /** 手动路径：把条目置为 failed（不自动重试），取消其在途加载/退避定时器并触发 onError。 */
  markFailed(url: string, error: unknown): SplatTileCacheEntry<T> {
    this._assertAlive();
    if (typeof url !== 'string' || url.length === 0) fail(`url 须为非空字符串，实际 ${String(url)}`);
    let entry = this._entries.get(url);
    if (entry === undefined) {
      entry = {
        url,
        count: 1,
        state: 'pending',
        value: null,
        error: null,
        attempts: 0,
        lastSelectedFrame: -1,
      };
      this._entries.set(url, entry);
    }
    this._cancelInFlight(url);
    if (entry.state === 'resident') {
      this._residentSplats -= entry.count;
      this._residentTiles -= 1;
    }
    const err = normalizeError(error);
    entry.state = 'failed';
    entry.value = null;
    entry.error = err;
    entry.attempts += 1;
    try {
      this._onError?.(entry, err);
    } finally {
      this._pump();
    }
    return entry;
  }

  /** 把 failed 条目重置为 pending（attempts=0、error=null）并重新入队；返回是否重置成功。 */
  retry(url: string): boolean {
    this._assertAlive();
    const entry = this._entries.get(url);
    if (entry === undefined || entry.state !== 'failed') return false;
    entry.state = 'pending';
    entry.attempts = 0;
    entry.error = null;
    entry.value = null;
    if (this._loader !== undefined) {
      this._enqueue(url);
      this._pump();
    }
    return true;
  }

  /**
   * 销毁缓存：abort 在途加载、清定时器/队列/条目、归零计数、此后忽略迟到结果且不触发任何回调。
   * 不触发 onEvict（调用方自行销毁所有 GPU 模型）。幂等。
   */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    for (const load of this._inflight.values()) {
      load.controller.abort();
    }
    this._inflight.clear();
    for (const timer of this._retryTimers.values()) clearTimeout(timer);
    this._retryTimers.clear();
    this._queue.length = 0;
    this._queued.clear();
    this._gen.clear();
    this._entries.clear();
    this._protected = new Set();
    this._residentSplats = 0;
    this._residentTiles = 0;
  }

  private _assertAlive(): void {
    if (this._destroyed) fail('缓存已销毁');
  }

  private _nextGen(url: string): number {
    const gen = ++this._genSeq;
    this._gen.set(url, gen);
    return gen;
  }

  /** 取消某 url 的在途加载与退避定时器（setResident / markFailed 前调用），使其迟到结果失效。 */
  private _cancelInFlight(url: string): void {
    const load = this._inflight.get(url);
    if (load !== undefined) {
      this._inflight.delete(url);
      load.controller.abort();
      this._nextGen(url);
    }
    const timer = this._retryTimers.get(url);
    if (timer !== undefined) {
      clearTimeout(timer);
      this._retryTimers.delete(url);
      this._nextGen(url);
    }
    this._queued.delete(url);
  }

  private _enqueue(url: string): void {
    if (this._queued.has(url)) return;
    this._queued.add(url);
    this._queue.push(url);
  }

  private _pump(): void {
    while (
      !this._destroyed
      && this._loader !== undefined
      && this._inflight.size < this._maxConcurrentLoads
      && this._queue.length > 0
    ) {
      // 找第一个可启动的队列项：清掉过期项（已转 resident/failed/被删），跳过退避等待中的
      // 条目（留在队列里，等退避定时器到点后由 fire() 触发再次 _pump）。避免长退避的队头
      // 阻塞其它块。
      let picked = -1;
      for (let i = 0; i < this._queue.length; i++) {
        const url = this._queue[i];
        const entry = this._entries.get(url);
        if (entry === undefined || entry.state !== 'pending') {
          this._queue.splice(i, 1);
          this._queued.delete(url);
          i--;
          continue;
        }
        if (this._retryTimers.has(url)) continue;
        picked = i;
        break;
      }
      if (picked < 0) return;
      const url = this._queue.splice(picked, 1)[0];
      this._queued.delete(url);
      const entry = this._entries.get(url);
      if (entry === undefined || entry.state !== 'pending') continue;
      this._startLoad(url, entry);
    }
  }

  private _startLoad(url: string, entry: SplatTileCacheEntry<T>): void {
    const loader = this._loader;
    if (loader === undefined) return;
    entry.state = 'loading';
    entry.attempts += 1;
    entry.error = null;
    const controller = new AbortController();
    const gen = this._nextGen(url);
    this._inflight.set(url, { controller, gen });
    let result: Promise<T> | T;
    try {
      result = loader(entry, controller.signal);
    } catch (err) {
      this._onLoadFailure(url, gen, entry, err);
      return;
    }
    Promise.resolve(result).then(
      (value) => {
        this._onLoadSuccess(url, gen, entry, value);
      },
      (err: unknown) => {
        this._onLoadFailure(url, gen, entry, err);
      },
    );
  }

  private _isCurrent(url: string, gen: number, entry: SplatTileCacheEntry<T>): boolean {
    if (this._destroyed) return false;
    if (this._entries.get(url) !== entry) return false;
    const load = this._inflight.get(url);
    return load !== undefined && load.gen === gen;
  }

  private _onLoadSuccess(url: string, gen: number, entry: SplatTileCacheEntry<T>, value: T): void {
    if (!this._isCurrent(url, gen, entry)) return;
    this._inflight.delete(url);
    entry.value = value;
    entry.error = null;
    entry.state = 'resident';
    this._residentSplats += entry.count;
    this._residentTiles += 1;
    try {
      this._onResident?.(entry);
    } finally {
      this._evictOverflow(this._protected);
      this._pump();
    }
  }

  private _onLoadFailure(url: string, gen: number, entry: SplatTileCacheEntry<T>, rawError: unknown): void {
    if (!this._isCurrent(url, gen, entry)) return;
    this._inflight.delete(url);
    const error = normalizeError(rawError);
    if (entry.attempts <= this._loadRetries) {
      entry.state = 'pending';
      entry.error = error;
      entry.value = null;
      this._scheduleRetry(url, entry);
      this._pump();
      return;
    }
    entry.state = 'failed';
    entry.error = error;
    entry.value = null;
    try {
      this._onError?.(entry, error);
    } finally {
      this._pump();
    }
  }

  private _scheduleRetry(url: string, entry: SplatTileCacheEntry<T>): void {
    const retryGen = this._nextGen(url);
    // 第 k 次重试（k = attempts − 1，从 0 起）前等待 retryDelayMs·2^k。
    const delay = this._retryDelayMs * Math.pow(2, Math.max(0, entry.attempts - 1));
    const fire = (): void => {
      this._retryTimers.delete(url);
      if (this._destroyed || this._gen.get(url) !== retryGen) return;
      if (this._entries.get(url) !== entry || entry.state !== 'pending') return;
      if (this._loader === undefined) return;
      this._enqueue(url);
      this._pump();
    };
    if (delay <= 0) {
      queueMicrotask(fire);
    } else {
      this._retryTimers.set(url, setTimeout(fire, delay));
    }
  }

  private _evictOverflow(protectedSet: ReadonlySet<string>): SplatTileCacheEntry<T>[] {
    const evicted: SplatTileCacheEntry<T>[] = [];
    while (this._residentSplats > this._maxResidentSplats || this._residentTiles > this._maxResidentTiles) {
      let victim: SplatTileCacheEntry<T> | null = null;
      for (const entry of this._entries.values()) {
        if (entry.state !== 'resident') continue;
        if (protectedSet.has(entry.url)) continue;
        if (
          victim === null
          || entry.lastSelectedFrame < victim.lastSelectedFrame
          || (entry.lastSelectedFrame === victim.lastSelectedFrame && entry.url < victim.url)
        ) {
          victim = entry;
        }
      }
      if (victim === null) break;
      this._entries.delete(victim.url);
      this._residentSplats -= victim.count;
      this._residentTiles -= 1;
      evicted.push(victim);
      this._onEvict?.(victim);
    }
    return evicted;
  }
}
