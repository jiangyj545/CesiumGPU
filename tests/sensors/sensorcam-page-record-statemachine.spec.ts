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
 */

const PAGE = readFileSync(join(__dirname, '../../public/examples/90_sensorCam.html'), 'utf8');

function extractBlock(src: string, startMarker: string, endMarker: string): string {
  const s = src.indexOf(startMarker);
  if (s < 0) throw new Error(`页面里未找到起始标记：${startMarker}`);
  const e = src.indexOf(endMarker, s + startMarker.length);
  if (e < 0) throw new Error(`页面里未找到结束标记：${endMarker}`);
  return src.slice(s, e);
}

// 从「主视角跟随」到 btnStart.onclick 之前：跟随定时器 + toJsonSafe + beginFinalize +
// tileLoadState + window.__SENSOR_RECORD = {start, stop, status, nFrames, take}
const SRC = extractBlock(PAGE, '// 主视角跟随（独立低频 setInterval', "document.getElementById('btnStart').onclick");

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
interface Harness {
  record: { start: (o?: Record<string, unknown>) => void; stop: () => Promise<unknown>; status: () => Record<string, unknown>; nFrames: () => number; take: (a: number, b: number) => unknown[] };
  recorder: { started: number; stopped: number; recording: boolean; _opts: Record<string, unknown>; inFlight: boolean };
  views: ViewArg[];
  timers: ReturnType<typeof fakeTimers>;
  elements: Record<string, { disabled: boolean; value: string; textContent: string }>;
  statusEl: { textContent: string };
  completeness: Record<string, unknown>;
  /** 推进假墙钟（预飞放行要求至少观察 500ms） */
  advance: (ms: number) => void;
}

afterEach(() => { vi.restoreAllMocks(); });

/** poseAt 与页面同形：返回包装对象 {pose, targetEnu, setpoint, velEnu, posEnu}。 */
const poseAt = (t: number) => ({
  pose: { lonDeg: 114 + t, latDeg: 30.5, heightM: 120, headingRad: 0, pitchRad: -Math.PI / 2, rollRad: 0 },
  targetEnu: [0, 0, -120], setpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 }, velEnu: [8, 0, 0], posEnu: [0, 0, 120],
});

function boot(opts: { clockMode?: string; brokenLayer?: boolean } = {}): Harness {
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
    POSE_SSE: false, SIM_URL: '', TOTAL_LEN: 1400, SPEED_MS: 8,
    SENSOR_FOVY_DEG: 45,   // 页面里定义在 SensorCam 构造之前，不在抽取范围内
    document: { getElementById: (id: string) => (elements[id] ??= { disabled: false, value: '5', textContent: '' }) },
    statusEl,
    episode: null, recording: false, pendingSseQueue: [], watchHandle: null, watchT0: 0, durationCapS: 0, DR: null,
    setInterval: timers.setInterval, clearInterval: timers.clearInterval,
  };
  deps.window = win;   // 页面源码里写的是 `window.…`：注入一个名为 window 的参数遮蔽全局
  const names = Object.keys(deps);
  // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是页面里的这段源码
  const factory = new Function(...names, `${SRC}\nreturn window.__SENSOR_RECORD;`) as (...args: unknown[]) => Harness['record'];
  const record = factory(...names.map((n) => deps[n]));
  return { record, recorder, views, timers, elements, statusEl, completeness, advance: (ms) => { now += ms; } };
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
});
