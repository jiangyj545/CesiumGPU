import { afterEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

/**
 * sensorcam-page-record-statemachine.spec.ts – 90 页录制状态机行为测试（P2-18）。
 *
 * 把页面里「主视角跟随 → beginFinalize → tileLoadState → window.__SENSOR_RECORD」这一段
 * 真实源码原样抽出，用假的 recorder / viewer / engine / 定时器执行（不复制粘贴页面逻辑，
 * 测的就是线上那一段）。背景：P2-18 首版预飞把 `poseAt(0)` 的包装对象整个传给了设相机
 * 的函数（经纬高全是 undefined → 相机位置 NaN），而当时的文本契约测试把这个错误写法
 * 钉成了「契约」——独立审查抓出后才补这组行为测试。
 *
 * 覆盖：
 *   a. grid 预飞真的把主相机放到航线起点（经纬高有限且 = poseAt(0).pose），未放行前不开录；
 *   b. 预飞放行后开录，running 保持 true；
 *   c. 预飞期间 stop() 取消预飞：不再开录、running 归 false、定时器清掉；
 *   d. wall 缺省不预飞：start 立即开录、不碰相机；
 *   e. 预飞准备阶段抛错 → 回滚后再抛出（running false、按钮复位、自动化可见）；
 *   f. 页面级 settled 读的是 completeness（imagery.failed > 0 时 running 仍为 true，预飞继续等）。
 *
 * P2-20（采集失败上屏，状态栏 = 基础文本 + 失败提示）：
 *   g. start() 复位失败提示——第二段录制再次失败会重新提示；录制期间失败计数与最近错误持续显示；
 *   h. 失败后又一帧成功，失败提示仍在（onFrame 的 renderPreview 整体重写状态栏也不冲掉）；
 *   i. 收窗期间在飞帧的失败也上屏（stop() 之后补一次同步，看门狗已清也不丢）。
 * 为此夹具把页面里 onFrame 写状态栏的 renderPreview 也原样抽出、与状态机段放进同一个函数体执行。
 *
 * 2027-01-01（修 mock 兜底）：pose=sse 且 SSE 首帧未到时 start() 不再立刻开录——
 *   j. 等首帧期间不开录（running 保持 true、50ms 轮询在跑、状态栏提示等首帧）；
 *   k. 首帧到达（sseLatest 变为非 null）→ 下一拍自动开录，等待定时器清掉、收窗看门狗接上；
 *   l. 等首帧期间 stop()：取消等待、收窗 0 帧、running 归 false，之后首帧到了也不迟到开录；已有帧后再 start 立即开录；
 *   m. mock 航线（POSE_SSE=false）行为不变。
 * 录制路径拒绝 mock 位姿本身（poseAt 包装抛错、onFrame 配不上真值丢帧）见 sensorcam-page-sse-truth.spec.ts。
 *
 * 2027-01-01（修断流续录）：录制中 SSE 流出错（onerror）、静默卡住超过 SSE_STALE_MS(1 s) 没有新帧、或流自然结束（done）
 *   → 立即收窗并在状态栏写明原因，不再拿最后一帧旧位姿续录。页面里流状态由监听器写进 sseState
 *   （lastFrameAt / broken / ended）并经 onEnd / onBreak 钩子触发收窗，这里直接操作夹具暴露的 sseState：
 *   n. 流出错 → onBreak 钩子立即收窗（不等看门狗），状态栏「SSE 断流，提前收窗」，钩子摘除且幂等；
 *   o. 静默卡住：SSE_STALE_MS 内不误伤，超过后看门狗收窗（「SSE 真值超过 1000 ms 未更新」）；
 *   p. 流自然结束 → onEnd 钩子立即收窗且是正常「收窗完成」；没有钩子时看门狗 hitDone 仍兜底；
 *   q. 等首帧期间断流 / 结束 → 以 0 帧收窗；
 *   r. 断流收窗后帧再来也不自动重开；s. stop() 摘钩子；t. mock 航线不受 SSE 断流状态影响；
 *   u. 因断流收窗时去掉尾部沿用同一帧旧位姿的重复帧（sim_time_s 与前一帧相同），正常 done 收尾不裁。
 */

const PAGE = readFileSync(join(__dirname, '../../public/examples/90_sensorCam.html'), 'utf8');

function extractBlock(src: string, startMarker: string, endMarker: string): string {
  const s = src.indexOf(startMarker);
  if (s < 0) throw new Error(`页面里未找到起始标记：${startMarker}`);
  const e = src.indexOf(endMarker, s + startMarker.length);
  if (e < 0) throw new Error(`页面里未找到结束标记：${endMarker}`);
  return src.slice(s, e);
}

// 从「主视角跟随」到 btnStart.onclick 之前：跟随定时器 + 状态栏合成 + toJsonSafe +
// beginFinalize + tileLoadState + window.__SENSOR_RECORD = {start, stop, status, nFrames, take}
const SRC = extractBlock(PAGE, '// 主视角跟随（独立低频 setInterval', "document.getElementById('btnStart').onclick");
// onFrame 的预览回调（每帧整体重写状态栏的那一段）：函数体含带花括号的模板串，按行首标记截取
const RENDER_SRC = extractBlock(PAGE, 'function renderPreview(record, frame) {', 'const recorder = new SensorRecorder(sensorCam, {');

interface FakeTimer { fn: () => void; ms: number }
function fakeTimers() {
  const handles = new Map<number, FakeTimer>();
  let next = 1;
  return {
    setInterval: (fn: () => void, ms: number) => { const id = next++; handles.set(id, { fn, ms }); return id; },
    clearInterval: (id: unknown) => { if (typeof id === 'number') handles.delete(id); },
    tick: (ms: number) => { for (const h of [...handles.values()]) if (h.ms === ms) h.fn(); },
    tickAll: () => { for (const h of [...handles.values()]) h.fn(); },
    count: (ms: number) => [...handles.values()].filter((h) => h.ms === ms).length,
  };
}

type ViewArg = { destination: { x: number; y: number; z: number }; orientation: unknown };
/** 一次采集失败的摘要（引擎 SensorRecorder.status().lastCaptureError 的形状）。 */
interface CaptureFailure {
  failedFrames: number;
  lastCaptureError: { name: string; message: string } | null;
}
interface Harness {
  record: { start: (o?: Record<string, unknown>) => void; stop: () => Promise<unknown>; status: () => Record<string, unknown>; nFrames: () => number; take: (a: number, b: number) => unknown[] };
  /** 页面 renderPreview（抽出源码执行）：onFrame 每帧整体重写状态栏的那条路径。 */
  renderPreview: (record: { step_index: number; sim_time_s: number }, frame: unknown) => void;
  recorder: {
    started: number; stopped: number; recording: boolean; inFlight: boolean; maxInFlight: number;
    _opts: Record<string, unknown>;
    status: () => Record<string, unknown>;
    stop: () => Promise<unknown>;
  };
  views: ViewArg[];
  timers: ReturnType<typeof fakeTimers>;
  elements: Record<string, { disabled: boolean; value: string; textContent: string }>;
  statusEl: { textContent: string };
  completeness: Record<string, unknown>;
  /** 推进假墙钟（预飞放行要求至少观察 500ms；renderPreview 节流 200ms） */
  advance: (ms: number) => void;
  /** 设置页面闭包里的 sseLatest（null = SSE 首帧未到；对象 = 首帧已到）；同时像页面 frame 监听器那样刷新 sseState.lastFrameAt、清 broken */
  setSseLatest: (v: unknown) => void;
  /** 页面的 SSE 流状态（页面里由 frame / done / onerror 监听器维护；测试里直接改 broken / ended 并调钩子） */
  sseState: { lastFrameAt: number; broken: boolean; ended: boolean; onEnd: (() => void) | null; onBreak: (() => void) | null };
  /** 注入给页面的 window（__POSE_DONE） */
  window: Record<string, unknown>;
}

/** renderPreview 需要的最小帧（SensorFrame 的子集）。 */
const previewFrame = () => ({
  rgb: 'data:image/png;base64,PREVIEW', width: 4, height: 3,
  depth: new Float32Array(12).fill(120), seg: new Uint8Array(48),
  meta: { nearM: 12, farM: 145000, intrinsics: { fx: 857 }, hfovDeg: 84.9 },
});

afterEach(() => { vi.restoreAllMocks(); });

/** poseAt 与页面同形：返回包装对象 {pose, targetEnu, setpoint, velEnu, posEnu}。 */
const poseAt = (t: number) => ({
  pose: { lonDeg: 114 + t, latDeg: 30.5, heightM: 120, headingRad: 0, pitchRad: -Math.PI / 2, rollRad: 0 },
  targetEnu: [0, 0, -120], setpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 }, velEnu: [8, 0, 0], posEnu: [0, 0, 120],
});

function boot(opts: { clockMode?: string; brokenLayer?: boolean; sse?: boolean } = {}): Harness {
  const timers = fakeTimers();
  const views: ViewArg[] = [];
  const elements: Harness['elements'] = {};
  const statusEl = { textContent: '' };
  const completeness = { selected: 0, own: 0, fallback: 0, missing: 0, fallbackLevels: 0, inFlight: 0, pendingUploads: 0, failed: 0, drapePending: 0, settled: true };
  const recorder = {
    started: 0, stopped: 0, recording: false, inFlight: false, maxInFlight: 2, frames: [] as unknown[],
    _opts: { hz: 5, seed: 0n, episodeId: 'e', clockMode: opts.clockMode ?? 'wall' },
    status() {
      return { recording: recorder.recording, nFrames: recorder.frames.length, droppedMs: 0, hz: recorder._opts.hz, inFlight: 0, queueDepth: 0, timing: {}, tSim: recorder._opts.clockMode === 'grid' ? 0 : null };
    },
    start() { recorder.started += 1; recorder.recording = true; },
    async stop() { recorder.stopped += 1; recorder.recording = false; return { frames: [], stats: { nFrames: 0, droppedMs: 0 } }; },
  };
  const layer = { get completeness() { return completeness; } };
  const viewer = {
    camera: { setView(o: ViewArg) { views.push(o); }, setAspectRatio() {}, frustum: { fov: 60, aspectRatio: 16 / 9 } },
    globe: {
      layers: opts.brokenLayer
        ? { get renderLayer(): never { throw new Error('renderLayer boom'); } }
        : { renderLayer: layer },
      terrainLayer: null,
    },
    context: { drawingBufferWidth: 1568, drawingBufferHeight: 710 },
  };
  const engine = {
    Cartesian3: { fromDegrees: (lon: number, lat: number, h: number) => ({ x: lon, y: lat, z: h }) },
    Camera: { fovFromVerticalFov: (fy: number, a: number) => 2 * Math.atan(Math.tan(fy / 2) * a) },
    CesiumMath: { toRadians: (d: number) => (d * Math.PI) / 180 },
  };
  const win: Record<string, unknown> = { __POSE_DONE: false };
  // 假墙钟：页面源码用 performance.now() 算预飞观察时长
  let now = 1000;
  vi.spyOn(performance, 'now').mockImplementation(() => now);
  const deps: Record<string, unknown> = {
    recorder, viewer, engine, poseAt,
    poseAtSse: () => ({ pose: poseAt(0).pose }),
    POSE_SSE: !!opts.sse, SIM_URL: opts.sse ? 'http://localhost:8891' : '', TOTAL_LEN: 1400, SPEED_MS: 8,
    sseLatest: null,   // pose=sse 首帧缓存：测试里用 setSseLatest 推进（null → {sim_t_s}）
    sseState: { lastFrameAt: 0, broken: false, ended: false, onEnd: null, onBreak: null },   // 断流修复：流状态 + 收窗钩子
    SSE_STALE_MS: 1000,
    SENSOR_FOVY_DEG: 45,   // 页面里定义在 SensorCam 构造之前，不在抽取范围内
    document: { getElementById: (id: string) => (elements[id] ??= { disabled: false, value: '5', textContent: '' }) },
    statusEl,
    episode: null, recording: false, pendingSseQueue: [], watchHandle: null, watchT0: 0, durationCapS: 0, DR: null,
    setInterval: timers.setInterval, clearInterval: timers.clearInterval,
    // renderPreview 的依赖：预览画布替身（只需 createImageData / putImageData）与伪彩
    depthCv: previewCanvas(4, 3), segCv: previewCanvas(4, 3),
    turbo: () => [1, 2, 3, 255], DEPTH_DISPLAY_MAX: 400, lastPreviewMs: 0,
  };
  deps.window = win;   // 页面源码里写的是 `window.…`：注入一个名为 window 的参数遮蔽全局
  const names = Object.keys(deps);
  // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是页面里的这两段源码
  const factory = new Function(...names, `${RENDER_SRC}\n${SRC}\nreturn { record: window.__SENSOR_RECORD, renderPreview, __setSseLatest: (v) => { sseLatest = v; sseState.lastFrameAt = performance.now(); sseState.broken = false; } };`) as (...args: unknown[]) => Pick<Harness, 'record' | 'renderPreview'> & { __setSseLatest: (v: unknown) => void };
  const { record, renderPreview, __setSseLatest } = factory(...names.map((n) => deps[n]));
  return {
    record, renderPreview, recorder, views, timers, elements, statusEl, completeness,
    advance: (ms: number) => { now += ms; }, setSseLatest: __setSseLatest,
    sseState: deps.sseState as Harness['sseState'], window: win,
  };
}

/** 预览画布替身：renderPreview 只用到 width / height 与 2D 上下文的 createImageData / putImageData。 */
function previewCanvas(width: number, height: number): { width: number; height: number; getContext(): object } {
  return {
    width, height,
    getContext: () => ({
      createImageData: (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
      putImageData: () => {},
    }),
  };
}

const finiteView = (v: ViewArg) => [v.destination.x, v.destination.y, v.destination.z].every((n) => Number.isFinite(n));

describe('90 页录制状态机（P2-18，抽出页面源码执行）', () => {
  it('a. grid 预飞真的把主相机放到航线起点：经纬高有限且 = poseAt(0).pose；放行前不开录', () => {
    const h = boot({ clockMode: 'grid' });
    h.record.start({ hz: 5, durationS: 3, seed: 42, clockMode: 'grid' });
    // 预飞期间：没有开录，running 为 true，预飞定时器在跑
    expect(h.recorder.started).toBe(0);
    expect(h.record.status().running).toBe(true);
    expect(h.timers.count(50)).toBe(1);
    // 相机被放到了起点（poseAt(0).pose 的经纬高），且没有任何一次 setView 是 NaN
    expect(h.views.length).toBeGreaterThan(0);
    for (const v of h.views) expect(finiteView(v), JSON.stringify(v.destination)).toBe(true);
    const first = h.views[0].destination;
    expect([first.x, first.y, first.z]).toEqual([114, 30.5, 120]);
  });

  it('b. 预飞放行后开录，running 保持 true（观察不足 500ms 不放行）', () => {
    const h = boot({ clockMode: 'grid' });
    h.record.start({ hz: 5, durationS: 3, seed: 42, clockMode: 'grid' });
    h.timers.tick(50);
    expect(h.recorder.started).toBe(0);   // settled 且 failed=0，但观察时长不足 → 不放行
    h.advance(600);
    h.timers.tick(50);
    expect(h.recorder.started).toBe(1);
    expect(h.record.status().running).toBe(true);
    expect(h.timers.count(50)).toBe(0);   // 预飞定时器已清
    expect(h.timers.count(100)).toBe(1);  // 收窗看门狗在跑
  });

  it('c. 预飞期间 stop() 取消预飞：不再开录、running 归 false、定时器清掉', async () => {
    const h = boot({ clockMode: 'grid' });
    h.record.start({ hz: 5, durationS: 3, seed: 42, clockMode: 'grid' });
    await h.record.stop();
    expect(h.recorder.started).toBe(0);
    expect(h.record.status().running).toBe(false);
    expect(h.timers.count(50)).toBe(0);
    // 之后再怎么触发定时器也不会自己开录
    h.timers.tickAll();
    expect(h.recorder.started).toBe(0);
    expect(h.record.status().running).toBe(false);
  });

  it('d. wall 缺省不预飞：start 立即开录，不碰相机', () => {
    const h = boot({ clockMode: 'wall' });
    h.record.start({ hz: 5, durationS: 3, seed: 42 });   // 不传 clockMode
    expect(h.recorder.started).toBe(1);
    expect(h.views).toEqual([]);                          // 预飞没设相机；跟随定时器只注册未触发
    expect(h.timers.count(50)).toBe(0);
  });

  it('e. 预飞准备阶段抛错 → 回滚后再抛出：running false、按钮复位、状态栏提示、自动化可见', () => {
    const h = boot({ clockMode: 'grid', brokenLayer: true });
    expect(() => h.record.start({ hz: 5, durationS: 3, seed: 42, clockMode: 'grid' })).toThrow(/renderLayer boom/);
    expect(h.record.status().running).toBe(false);
    expect(h.elements.btnStart.disabled).toBe(false);
    expect(h.elements.btnStop.disabled).toBe(true);
    expect(h.statusEl.textContent).toContain('预飞准备失败');
    expect(h.timers.count(50)).toBe(0);
    // 回滚之后再点开始仍可用（没有卡成空操作）
    h.views.length = 0;
    expect(() => h.record.start({ hz: 5, durationS: 3, seed: 42, clockMode: 'grid' })).toThrow(/renderLayer boom/);
    expect(h.record.status().running).toBe(false);
  });

  it('f. 有冷却中的失败瓦片时预飞继续等（不会提前开录）', () => {
    const h = boot({ clockMode: 'grid' });
    h.completeness.failed = 3;
    h.record.start({ hz: 5, durationS: 3, seed: 42, clockMode: 'grid' });
    h.advance(600);
    h.timers.tick(50);
    h.timers.tick(50);
    expect(h.recorder.started).toBe(0);    // 观察时长已够，但 failed > 0 → 继续等
    h.completeness.failed = 0;
    h.timers.tick(50);
    expect(h.recorder.started).toBe(1);
  });

  it('g. 第二段录制再次失败会再提示（P2-20）：start() 复位失败提示；录制期间失败计数与最近错误持续显示', async () => {
    const h = boot({ clockMode: 'wall' });
    const baseStatus = h.recorder.status.bind(h.recorder);
    let failure: CaptureFailure = { failedFrames: 0, lastCaptureError: null };
    h.recorder.status = () => ({ ...baseStatus(), ...failure });

    // 第一段
    h.record.start({ hz: 5, durationS: 3, seed: 42 });        // wall：立即开录，收窗看门狗在跑
    expect(h.statusEl.textContent).toContain('录制中（5Hz）');
    h.timers.tick(100);                                        // 无失败：状态栏原样
    expect(h.statusEl.textContent).not.toContain('采集失败');

    failure = { failedFrames: 1, lastCaptureError: { name: 'SensorCamSizeMismatchError', message: '第一段：分辨率与传感器不一致' } };
    h.timers.tick(100);
    expect(h.statusEl.textContent).toContain('录制中（5Hz）');                       // 基础状态仍在
    expect(h.statusEl.textContent).toContain('采集失败 1 帧（最近一次）：第一段：分辨率与传感器不一致');
    // 失败计数增长 → 状态栏跟着更新，且始终只有一行提示（不是逐帧刷屏）
    failure = { failedFrames: 5, lastCaptureError: { name: 'SensorCamSizeMismatchError', message: '第一段：分辨率与传感器不一致' } };
    h.timers.tick(100);
    h.timers.tick(100);
    expect(h.statusEl.textContent).toContain('采集失败 5 帧（最近一次）');
    expect(h.statusEl.textContent.match(/采集失败/g)).toHaveLength(1);
    await h.record.stop();
    // 收窗后提示仍带在「收窗完成」后面（原因不因收窗而消失）
    expect(h.statusEl.textContent).toContain('收窗完成');
    expect(h.statusEl.textContent).toContain('采集失败 5 帧');

    // 第二段：start() 复位 → 开头不带上一段的提示；再次失败会重新提示
    failure = { failedFrames: 0, lastCaptureError: null };
    h.record.start({ hz: 5, durationS: 3, seed: 42 });
    expect(h.statusEl.textContent).toContain('录制中（5Hz）');
    expect(h.statusEl.textContent).not.toContain('采集失败');
    failure = { failedFrames: 1, lastCaptureError: { name: 'SensorCamSizeMismatchError', message: '第二段：又失败了' } };
    h.timers.tick(100);
    expect(h.statusEl.textContent).toContain('采集失败 1 帧（最近一次）：第二段：又失败了');
  });

  it('h. 失败后又一帧成功，失败提示仍在（P2-20）：onFrame 重写状态栏不冲掉；全部成功才回到原样', async () => {
    const h = boot({ clockMode: 'wall' });
    const baseStatus = h.recorder.status.bind(h.recorder);
    let failure: CaptureFailure = { failedFrames: 0, lastCaptureError: null };
    h.recorder.status = () => ({ ...baseStatus(), ...failure });
    h.record.start({ hz: 5, durationS: 3, seed: 42 });

    // 全部成功：状态栏只有帧状态
    h.renderPreview({ step_index: 0, sim_time_s: 0 }, previewFrame());
    expect(h.statusEl.textContent).toContain('帧 0');
    expect(h.statusEl.textContent).not.toContain('采集失败');

    // 一帧失败 → 看门狗把失败计数与原因同步到状态栏
    failure = { failedFrames: 1, lastCaptureError: { name: 'SensorCamSizeMismatchError', message: '分辨率与传感器不一致' } };
    h.timers.tick(100);
    expect(h.statusEl.textContent).toContain('采集失败 1 帧');

    // 之后又一帧成功：帧状态整体更新（帧号 0 → 2），失败提示与原因仍在
    h.advance(250);                                            // renderPreview 节流 200ms
    h.renderPreview({ step_index: 2, sim_time_s: 0.4 }, previewFrame());
    expect(h.statusEl.textContent).toContain('帧 2');
    expect(h.statusEl.textContent).not.toContain('帧 0');
    expect(h.statusEl.textContent).toContain('采集失败 1 帧');
    expect(h.statusEl.textContent).toContain('分辨率与传感器不一致');
    await h.record.stop();
  });

  it('i. 收窗期间在飞帧的失败也上屏：stop() 之后 failedFrames 才增长，状态栏计数跟着更新（看门狗已清也不丢）', async () => {
    const h = boot({ clockMode: 'wall' });
    const baseStatus = h.recorder.status.bind(h.recorder);
    let failure: CaptureFailure = { failedFrames: 0, lastCaptureError: null };
    h.recorder.status = () => ({ ...baseStatus(), ...failure });
    // 收窗期间才落地的在飞帧失败：此时看门狗已清，只能靠 stop() 之后的那次同步
    const realStop = h.recorder.stop.bind(h.recorder);
    h.recorder.stop = async () => {
      const res = await realStop();
      failure = { failedFrames: 2, lastCaptureError: { name: 'SensorCamSizeMismatchError', message: '收窗时才失败的在飞帧' } };
      return res;
    };
    h.record.start({ hz: 5, durationS: 3, seed: 42 });
    h.timers.tick(100);
    expect(h.statusEl.textContent).not.toContain('采集失败');
    await h.record.stop();
    expect(h.statusEl.textContent).toContain('收窗完成');
    expect(h.statusEl.textContent).toContain('采集失败 2 帧（最近一次）：收窗时才失败的在飞帧');
  });
});

describe('90 页 pose=sse 首帧门（2027-01-01 修 mock 兜底，抽出页面源码执行）', () => {
  it('j. SSE 首帧未到：start() 不开录（recorder 未启动、running 保持 true、50ms 等首帧轮询在跑、状态栏提示）', () => {
    const h = boot({ sse: true });
    h.record.start({ hz: 5, durationS: 3, seed: 42 });
    expect(h.recorder.started).toBe(0);
    expect(h.recorder.recording).toBe(false);
    expect(h.record.status().running).toBe(true);
    expect(h.record.status().recording).toBe(false);
    expect(h.timers.count(50)).toBe(1);    // 等首帧轮询
    expect(h.timers.count(100)).toBe(0);   // 还没起收窗看门狗
    expect(h.statusEl.textContent).toContain('等待 SSE 首帧');
    // 首帧一直不来：轮询空转多少拍都不开录、不出帧
    for (let i = 0; i < 12; i++) { h.advance(50); h.timers.tick(50); }
    expect(h.recorder.started).toBe(0);
    expect(h.recorder.frames.length).toBe(0);
    expect(h.record.status().running).toBe(true);
  });

  it('k. SSE 首帧到达 → 下一拍自动开录：recorder 启动、等待定时器清掉、收窗看门狗接上、running 连续为 true', () => {
    const h = boot({ sse: true });
    h.record.start({ hz: 5, durationS: 3, seed: 42 });
    expect(h.recorder.started).toBe(0);
    h.setSseLatest({ sim_t_s: 0.373 });
    h.advance(250);
    h.timers.tick(50);
    expect(h.recorder.started).toBe(1);
    expect(h.record.status().running).toBe(true);
    expect(h.record.status().recording).toBe(true);
    expect(h.timers.count(50)).toBe(0);    // 等待定时器已清
    expect(h.timers.count(100)).toBe(1);   // 收窗看门狗在跑
    expect(h.statusEl.textContent).toContain('录制中（5Hz');
    expect(h.statusEl.textContent).not.toContain('等待 SSE 首帧');
    // 再空转等待定时器也不会重复开录
    for (let i = 0; i < 5; i++) h.timers.tick(50);
    expect(h.recorder.started).toBe(1);
  });

  it('l. 等首帧期间 stop()：取消等待、收窗 0 帧、running 归 false；之后首帧到了也不迟到开录；已有帧后再 start 立即开录', async () => {
    const h = boot({ sse: true });
    h.record.start({ hz: 5, durationS: 3, seed: 42 });
    expect(h.record.status().running).toBe(true);
    const res = await h.record.stop() as { stats: { nFrames: number } };
    expect(res.stats.nFrames).toBe(0);
    expect(h.recorder.started).toBe(0);    // recorder 从未开录
    expect(h.recorder.stopped).toBe(1);    // 收窗仍走 recorder.stop()（返回空集）
    expect(h.record.status().running).toBe(false);
    expect(h.record.status().recording).toBe(false);
    expect(h.timers.count(50)).toBe(0);
    // 之后首帧到了：不得迟到开录
    h.setSseLatest({ sim_t_s: 0.373 });
    h.advance(300);
    h.timers.tickAll();
    expect(h.recorder.started).toBe(0);
    expect(h.record.status().running).toBe(false);
    expect(h.record.status().recording).toBe(false);
    expect(h.timers.count(100)).toBe(0);
    // 已有 SSE 帧后再 start()：立即开录，不等
    h.record.start({ hz: 5, durationS: 3, seed: 43 });
    expect(h.recorder.started).toBe(1);
    expect(h.record.status().running).toBe(true);
    expect(h.record.status().recording).toBe(true);
    expect(h.timers.count(50)).toBe(0);
    expect(h.timers.count(100)).toBe(1);
  });

  it('m. mock 航线（POSE_SSE=false）行为不变：start() 立即开录、不起等首帧轮询', () => {
    const h = boot({ clockMode: 'wall' });
    h.record.start({ hz: 5, durationS: 3, seed: 42 });
    expect(h.recorder.started).toBe(1);
    expect(h.timers.count(50)).toBe(0);
    expect(h.record.status().running).toBe(true);
  });
});

/** beginFinalize 里的 async 闭包要 await 一次 recorder.stop()：冲几次微任务让收窗跑完 */
async function flushFinalize(): Promise<void> { for (let i = 0; i < 6; i++) await Promise.resolve(); }

describe('90 页 pose=sse 断流即收窗（2027-01-01 修断流续录，抽出页面源码执行）', () => {
  const startRecording = (h: Harness) => {
    h.record.start({ hz: 5, durationS: 600, seed: 42 });   // durationS 给足：排除「时长上限收窗」
    h.setSseLatest({ sim_t_s: 1 });
    h.timers.tick(50);                                     // 等首帧轮询放行 → 开录
    expect(h.recorder.started).toBe(1);
  };

  it('n. 录制中流出错（onerror → broken + onBreak 钩子）：立即收窗、不等看门狗；状态栏写明断流；钩子摘除且幂等', async () => {
    const h = boot({ sse: true });
    startRecording(h);
    expect(h.timers.count(100)).toBe(1);
    h.sseState.broken = true;            // 页面 onerror 监听器做的事
    h.sseState.onBreak!();               // 监听器随后调的钩子
    await flushFinalize();
    expect(h.recorder.stopped).toBe(1);
    expect(h.timers.count(100)).toBe(0);
    expect(h.record.status().running).toBe(false);
    expect(h.statusEl.textContent).toContain('收窗完成');
    expect(h.statusEl.textContent).toContain('SSE 断流，提前收窗');
    expect(h.sseState.onBreak).toBeNull();
    expect(h.sseState.onEnd).toBeNull();
    // 迟到的重复 onerror / done / 看门狗都不再触发第二次收窗
    h.sseState.onEnd?.();
    h.sseState.onBreak?.();
    h.timers.tickAll();
    await flushFinalize();
    expect(h.recorder.stopped).toBe(1);
    expect(h.record.status().running).toBe(false);
  });

  it('o. 静默卡住（无 onerror、无 done）：SSE_STALE_MS 内不误伤；超过后看门狗收窗并写明「超过 1000 ms 未更新」', async () => {
    const h = boot({ sse: true });
    startRecording(h);
    h.advance(900);
    h.timers.tick(100);                  // 900 ms 没有新帧：未到阈值，照常录
    expect(h.recorder.stopped).toBe(0);
    expect(h.record.status().running).toBe(true);
    h.setSseLatest({ sim_t_s: 5 });      // 新帧到了：新鲜度刷新
    h.advance(900);
    h.timers.tick(100);
    expect(h.recorder.stopped).toBe(0);  // 仍然正常
    h.advance(150);                      // 距上一帧 1050 ms > 1000 ms
    h.timers.tick(100);
    await flushFinalize();
    expect(h.recorder.stopped).toBe(1);
    expect(h.record.status().running).toBe(false);
    expect(h.timers.count(100)).toBe(0);
    expect(h.statusEl.textContent).toContain('SSE 真值超过 1000 ms 未更新');
    expect(h.statusEl.textContent).not.toContain('SSE 断流');   // 没有出错事件，是超时
  });

  it('p. 流自然结束（done → ended + onEnd 钩子）：立即收窗且是正常「收窗完成」；没有钩子时看门狗 hitDone 仍兜底', async () => {
    const h = boot({ sse: true });
    startRecording(h);
    h.sseState.ended = true;
    h.window.__POSE_DONE = true;
    h.sseState.onEnd!();
    await flushFinalize();
    expect(h.recorder.stopped).toBe(1);
    expect(h.timers.count(100)).toBe(0);
    expect(h.record.status().running).toBe(false);
    expect(h.statusEl.textContent).toContain('收窗完成');
    expect(h.statusEl.textContent).not.toContain('断流');
    expect(h.statusEl.textContent).not.toContain('未更新');
    // 兜底路径：看门狗 100 ms 一拍自己看到 __POSE_DONE 也收窗（旧行为保留）
    const h2 = boot({ sse: true });
    startRecording(h2);
    h2.sseState.onEnd = null;
    h2.window.__POSE_DONE = true;
    h2.timers.tick(100);
    await flushFinalize();
    expect(h2.recorder.stopped).toBe(1);
    expect(h2.record.status().running).toBe(false);
    expect(h2.statusEl.textContent).toContain('收窗完成');
    expect(h2.statusEl.textContent).not.toContain('断流');
  });

  it('q. 等首帧期间流断开 / 流已结束：不再干等，以 0 帧收窗、running 归 false', async () => {
    for (const [flag, expectBreak] of [['broken', true], ['ended', false]] as const) {
      const h = boot({ sse: true });
      h.record.start({ hz: 5, durationS: 600, seed: 42 });   // 首帧未到 → 等首帧
      expect(h.recorder.started).toBe(0);
      h.sseState[flag] = true;
      h.timers.tick(50);                                     // 等首帧轮询看到流断了/结束了
      await flushFinalize();
      expect(h.recorder.started).toBe(0);                    // 从未开录
      expect(h.recorder.stopped).toBe(1);
      expect(h.timers.count(50)).toBe(0);
      expect(h.record.status().running).toBe(false);
      expect(h.statusEl.textContent).toContain('收窗完成：0 帧');
      if (expectBreak) expect(h.statusEl.textContent).toContain('SSE 断流，提前收窗');
      else expect(h.statusEl.textContent).not.toContain('断流');
    }
  });

  it('r. 断流收窗后帧再来（重连）也不会自动重新开录', async () => {
    const h = boot({ sse: true });
    startRecording(h);
    h.sseState.broken = true;
    h.sseState.onBreak!();
    await flushFinalize();
    expect(h.recorder.stopped).toBe(1);
    h.sseState.broken = false;           // EventSource 自动重连、新帧到达（页面监听器会这么做）
    h.setSseLatest({ sim_t_s: 0.02 });   // sim-kernel 重连后从 t=0 重放
    h.timers.tickAll();
    await flushFinalize();
    expect(h.recorder.started).toBe(1);  // 没有第二次开录
    expect(h.record.status().running).toBe(false);
    expect(h.recorder.stopped).toBe(1);
  });

  it('s. 录制中手动 stop()：收窗钩子被摘掉，之后的 done / onerror 不会再触发收窗', async () => {
    const h = boot({ sse: true });
    startRecording(h);
    expect(typeof h.sseState.onEnd).toBe('function');
    expect(typeof h.sseState.onBreak).toBe('function');
    await h.record.stop();
    expect(h.sseState.onEnd).toBeNull();
    expect(h.sseState.onBreak).toBeNull();
    expect(h.recorder.stopped).toBe(1);
    expect(h.statusEl.textContent).not.toContain('断流');
    expect(h.statusEl.textContent).not.toContain('未更新');
  });

  it('u. 因断流收窗时去掉尾部「沿用同一帧旧位姿」的重复帧（sim_time_s 与前一帧相同）；正常收尾（done）不裁', async () => {
    const frameList = () => [{ sim_time_s: 1 }, { sim_time_s: 2 }, { sim_time_s: 2 }, { sim_time_s: 2 }, { sim_time_s: 2.5 }, { sim_time_s: 2.5 }];
    const installFrames = (h: Harness) => {
      const fr = frameList();
      h.recorder.stop = async () => ({ frames: fr, stats: { nFrames: fr.length, droppedMs: 0 } });
      return fr;
    };
    // 断流（break）收窗：尾部连续两帧同为 2.5（后一帧沿用旧位姿）→ 裁到只剩一帧 2.5（去掉 1 帧）；中间那组 2、2、2 不动（只裁尾）
    const h = boot({ sse: true });
    startRecording(h);
    const fr = installFrames(h);
    h.sseState.broken = true;
    h.sseState.onBreak!();
    await flushFinalize();
    expect(fr.map((f) => f.sim_time_s)).toEqual([1, 2, 2, 2, 2.5]);
    expect(h.record.nFrames()).toBe(5);
    expect(h.record.take(0, 10).length).toBe(5);
    expect(h.statusEl.textContent).toContain('收窗完成：5 帧（SSE 断流，提前收窗）；已去掉 1 帧断流后沿用旧位姿的重复帧');
    // 正常收尾（done）：同样的帧列表一帧不裁
    const h2 = boot({ sse: true });
    startRecording(h2);
    const fr2 = installFrames(h2);
    h2.sseState.ended = true;
    h2.window.__POSE_DONE = true;
    h2.sseState.onEnd!();
    await flushFinalize();
    expect(fr2.length).toBe(6);
    expect(h2.record.nFrames()).toBe(6);
    expect(h2.statusEl.textContent).toContain('收窗完成：6 帧');
    expect(h2.statusEl.textContent).not.toContain('去掉');
  });

  it('t. mock 航线（POSE_SSE=false）不受 SSE 断流状态影响：broken / 陈旧都不收窗', async () => {
    const h = boot({ clockMode: 'wall' });
    h.record.start({ hz: 5, durationS: 600, seed: 42 });
    expect(h.recorder.started).toBe(1);
    h.sseState.broken = true;
    h.sseState.ended = true;
    h.sseState.lastFrameAt = -1e9;       // 早已「陈旧」
    h.advance(5000);
    h.timers.tick(100);
    await flushFinalize();
    expect(h.recorder.stopped).toBe(0);  // 时长上限没到、mock 航线与 SSE 无关：照常录
    expect(h.record.status().running).toBe(true);
  });
});
