import { describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

/**
 * sensorcam-page-sse-truth.spec.ts – 90 页 pose=sse 录制路径「绝不使用 mock 兜底位姿」的行为测试（2027-01-01）。
 *
 * 背景：pose=sse 且 SSE 首帧未到时，页面 poseAtSse 会退回内置 mock 航线位姿（只为预览/主视角渲染兜底画面）。
 * 修复前若此刻开录，SensorRecorder 拿到的就是 mock 位姿 → 录下 sim_time_s 倒退、电池 0、位置 780 m 的假帧。
 * 修复分三道闸，本文件用页面真实源码原样抽出执行来守后两道（第一道 start() 首帧门见
 * sensorcam-page-record-statemachine.spec.ts 的 j–m）：
 *   1. recorder 的 poseAt 包装：POSE_SSE 且返回值没有 sseFrame（= mock 兜底）→ 抛错拒采（SensorRecorder 按丢帧计，不出帧）；
 *   2. onFrame：POSE_SSE 却配不上 SSE 真值 → 从 recorder._frames 摘掉这一帧并计数告警，不回填、不预览、不出帧；
 *   3. mock 航线（POSE_SSE=false）与配上真值的正常路径行为不变。
 *
 * 2027-01-01（修断流续录）：poseAt 包装再加一道「真值新鲜度」闸——SSE 流出错（broken）、已结束（ended）、或超过
 * SSE_STALE_MS(1 s) 没收到新帧（陈旧）→ 同样抛错拒采，绝不拿最后一帧旧位姿续录：
 *   g. 流出错 → 抛错不入队；h. 流已结束 → 抛错不入队；i. 陈旧（> 阈值）→ 抛错不入队；
 *   j. 新鲜（≤ 阈值，正常 ~50 Hz 流）→ 照常返回并入队；mock 航线不看这些状态。
 */

const PAGE = readFileSync(join(__dirname, '../../public/examples/90_sensorCam.html'), 'utf8');

/** 抽出一截属性函数源码；includeEnd=true 表示结束标记本身是函数体的一部分（onFrame 的收尾两行） */
function sliceFn(src: string, startMarker: string, endMarker: string, propPrefix: string, includeEnd = false): string {
  const s = src.indexOf(startMarker);
  if (s < 0) throw new Error(`页面里未找到起始标记：${startMarker}`);
  const e = src.indexOf(endMarker, s + startMarker.length);
  if (e < 0) throw new Error(`页面里未找到结束标记：${endMarker}`);
  const raw = src.slice(s, includeEnd ? e + endMarker.length : e).trimEnd();
  if (!raw.startsWith(propPrefix) || !raw.endsWith(',')) throw new Error(`抽取片段形态不符（${startMarker}）`);
  return raw.slice(propPrefix.length, -1);
}

// 录参里的 poseAt 包装：(t) => { ... }
const POSE_FN_SRC = sliceFn(PAGE, 'poseAt: (t) => {', '        onFrame: (record, frame) => {', 'poseAt: ');
// 录参里的 onFrame：(record, frame) => { ... }
const ONFRAME_FN_SRC = sliceFn(PAGE, 'onFrame: (record, frame) => {', '\n          renderPreview(record, frame);\n        },', 'onFrame: ', true);
interface QueueEntry { tSim: number; sse: unknown }
const mockPose = () => ({ pose: { lonDeg: 114.4, latDeg: 30.5, heightM: 780, headingRad: 0, pitchRad: -1.57, rollRad: 0 }, targetEnu: [0, 0, 0], setpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 }, velEnu: [8, 0, 0], posEnu: [4, 0, 780] });
const ssePose = (t = 0.373) => ({ ...mockPose(), pose: { ...mockPose().pose, heightM: 155, posEcefM: [-2271351, 5009490, 3218273] }, sseFrame: { sim_t_s: t, pos_ecef: [-2271351, 5009490, 3218273], pos_enu: [0, 0, 0] } });

/**
 * 抽出页面里的 poseAt 包装（recorder 录参）用假依赖执行。
 * sseState / SSE_STALE_MS / performance 是断流修复后包装里引用的页面状态：默认「刚收到帧、流正常、墙钟 now=10000」。
 */
function makePoseAt(opts: {
  poseSse: boolean; poseAtSse: (t: number) => unknown; mock?: (t: number) => unknown;
  sse?: Partial<{ lastFrameAt: number; broken: boolean; ended: boolean; now: number; staleMs: number }>;
}) {
  const pendingSseQueue: QueueEntry[] = [];
  const now = opts.sse?.now ?? 10000;
  const sseState = {
    lastFrameAt: opts.sse?.lastFrameAt ?? now - 20, broken: opts.sse?.broken ?? false, ended: opts.sse?.ended ?? false,
    onEnd: null as null | (() => void), onBreak: null as null | (() => void),
  };
  const fn = new Function('POSE_SSE', 'poseAtSse', 'poseAt', 'pendingSseQueue', 'sseState', 'SSE_STALE_MS', 'performance', `return (${POSE_FN_SRC});`)(
    opts.poseSse, opts.poseAtSse, opts.mock ?? ((t: number) => mockPose()), pendingSseQueue,
    sseState, opts.sse?.staleMs ?? 1000, { now: () => now },
  ) as (t: number) => ReturnType<typeof mockPose> & { sseFrame?: unknown };
  return { fn, pendingSseQueue, sseState };
}

interface FakeFrame { width: number; height: number; depth: Float32Array; seg: Uint8Array; segIds: Uint32Array; instanceSegIds?: Uint32Array; meta: { tCaptureSim: number } }
const fakeFrame = (tCaptureSim = 0): FakeFrame => ({
  width: 2, height: 2, depth: new Float32Array(4).fill(50), seg: new Uint8Array(16).fill(3),
  segIds: new Uint32Array([1, 1, 2, 0]), meta: { tCaptureSim },
});
const fakeRecord = () => ({
  step_index: 7, sim_time_s: 0,
  action: { battery: {}, pos_ecef: [0, 0, 0], pos_enu: [0, 0, 0], quat: [1, 0, 0, 0], vel_e: [0, 0, 0], ang_rate_e: [0, 0, 0], motor_rpm: [0, 0, 0, 0] },
  environment: {}, vision: { depth: {}, seg: {} },
});

/** 抽出页面里的 onFrame 用假依赖执行；sseUnpairedDropped 是页面闭包变量，这里在生成函数里重建同名 let 并透出读值 */
function makeOnFrame(opts: { poseSse: boolean; pendingSseQueue: QueueEntry[]; recorder: { _frames: unknown[] } }) {
  const warn = vi.fn();
  const patchWithSse = vi.fn((rec: { sim_time_s: number }, sse: { sim_t_s: number }) => { rec.sim_time_s = sse.sim_t_s; });
  const previewCalls: Array<[unknown, unknown]> = [];
  const built = new Function(
    'POSE_SSE', 'pendingSseQueue', 'patchWithSse', 'recorder', 'console', 'renderPreview',
    `let sseUnpairedDropped = 0;
     return { fn: (${ONFRAME_FN_SRC}), get dropped() { return sseUnpairedDropped; } };`,
  )(
    opts.poseSse, opts.pendingSseQueue, patchWithSse, opts.recorder, { warn },
    (record: unknown, frame: unknown) => { previewCalls.push([record, frame]); },
  ) as { fn: (record: unknown, frame: unknown) => void; dropped: number };
  return { onFrame: built.fn, dropped: () => built.dropped, warn, patchWithSse, previewCalls };
}

describe('90 页 pose=sse 录制路径拒绝 mock 兜底位姿（2027-01-01）', () => {
  it('a. poseAt 包装：POSE_SSE 且 poseAtSse 只给得出 mock 位姿（无 sseFrame）→ 抛错拒采，且不入队', () => {
    const h = makePoseAt({ poseSse: true, poseAtSse: () => mockPose() });
    expect(() => h.fn(1.25)).toThrow(/SSE 位姿未就绪.*拒绝用 mock 兜底位姿采集/);
    expect(h.pendingSseQueue).toEqual([]);
    // 连调多次都拒（不是只拦第一次）
    expect(() => h.fn(1.75)).toThrow(/SSE 位姿未就绪/);
    expect(h.pendingSseQueue).toEqual([]);
  });

  it('b. poseAt 包装：POSE_SSE 且 SSE 真值在（有 sseFrame）→ 原样返回并连同真值入队', () => {
    const sse = ssePose(0.373);
    const h = makePoseAt({ poseSse: true, poseAtSse: () => sse });
    const m = h.fn(1.25);
    expect(m).toBe(sse);
    expect(m.sseFrame).toEqual(sse.sseFrame);
    expect(h.pendingSseQueue).toEqual([{ tSim: 1.25, sse: sse.sseFrame }]);
  });

  it('c. poseAt 包装：mock 航线（POSE_SSE=false）行为不变——不要求 sseFrame、照旧入队（sse:null）', () => {
    const h = makePoseAt({ poseSse: false, poseAtSse: () => mockPose() });
    const m = h.fn(2);
    expect(m.posEnu).toEqual([4, 0, 780]);
    expect(h.pendingSseQueue).toEqual([{ tSim: 2, sse: null }]);
  });

  it('d. onFrame：POSE_SSE 却配不上 SSE 真值（队列空 / 只有不匹配的残留项）→ 丢帧：从 _frames 摘掉、不回填、不预览、计数 +1 并告警', () => {
    for (const queue of [[] as QueueEntry[], [{ tSim: 9.999, sse: { sim_t_s: 9.9 } }] as QueueEntry[]]) {
      const record = fakeRecord();
      const recorder = { _frames: [record] as unknown[] };   // SensorRecorder 调 onFrame 之前刚 push 进本帧
      const h = makeOnFrame({ poseSse: true, pendingSseQueue: queue, recorder });
      expect(() => h.onFrame(record, fakeFrame(1.5))).not.toThrow();
      expect(recorder._frames).toEqual([]);                    // 已摘掉：这一帧不进 episode
      expect(h.dropped()).toBe(1);
      expect(h.patchWithSse).not.toHaveBeenCalled();
      expect(h.previewCalls.length).toBe(0);
      expect(h.warn).toHaveBeenCalledTimes(1);
      expect(String(h.warn.mock.calls[0]![0])).toMatch(/缺少配对的 SSE 真值，已丢弃/);
    }
  });

  it('e. onFrame：POSE_SSE 配上真值 → 走 patchWithSse 回填并正常完成出帧（保留在 _frames、不丢、填充 vision）', () => {
    const sseTruth = { sim_t_s: 0.373, pos_ecef: [1, 2, 3], pos_enu: [0, 0, 0] };
    const queue: QueueEntry[] = [{ tSim: 0.373, sse: sseTruth }];
    const record = fakeRecord();
    const recorder = { _frames: [record] as unknown[] };
    const h = makeOnFrame({ poseSse: true, pendingSseQueue: queue, recorder });
    h.onFrame(record, fakeFrame(0.373));
    expect(recorder._frames).toEqual([record]);
    expect(h.dropped()).toBe(0);
    expect(h.patchWithSse).toHaveBeenCalledTimes(1);
    expect(h.patchWithSse.mock.calls[0]![0]).toBe(record);
    expect(h.patchWithSse.mock.calls[0]![1]).toBe(sseTruth);
    expect(queue).toEqual([]);   // 队头已被取走配对
    expect(record.sim_time_s).toBe(0.373);
    expect(h.previewCalls.length).toBe(1);
    expect((record.vision.seg as { encoding?: string }).encoding).toBe('rle-palette');
    expect(h.warn).not.toHaveBeenCalled();
  });

  it('f. onFrame：mock 航线（POSE_SSE=false）行为不变——回填满电/晴空 GNSS 缺省、保留在 _frames、不调 patchWithSse', () => {
    const record = fakeRecord();
    const recorder = { _frames: [record] as unknown[] };
    const h = makeOnFrame({ poseSse: false, pendingSseQueue: [{ tSim: 0.5, sse: null }], recorder });
    h.onFrame(record, fakeFrame(0.5));
    expect(recorder._frames).toEqual([record]);
    expect(h.dropped()).toBe(0);
    expect(h.patchWithSse).not.toHaveBeenCalled();
    expect(record.action.battery).toEqual({ v: 22.2, a: 8.5, soc: 1 });
    expect(record.environment).toEqual({ gnss: { sv_visible: 18, hdop: 0.9, nlos_masked: [], noise_std_m: 1.5 } });
    expect(h.previewCalls.length).toBe(1);
  });

  it('g. poseAt 包装（断流修复）：流出错（broken）→ 即使 sseLatest 还在也抛错拒采、不入队', () => {
    const h = makePoseAt({ poseSse: true, poseAtSse: () => ssePose(0.373), sse: { broken: true, lastFrameAt: 9990 } });
    expect(() => h.fn(1.25)).toThrow(/SSE 真值已断流或陈旧.*拒绝用最后一帧旧位姿采集/);
    expect(h.pendingSseQueue).toEqual([]);
  });

  it('h. poseAt 包装（断流修复）：流已结束（ended）→ 抛错拒采、不入队', () => {
    const h = makePoseAt({ poseSse: true, poseAtSse: () => ssePose(0.373), sse: { ended: true, lastFrameAt: 9995 } });
    expect(() => h.fn(1.25)).toThrow(/SSE 真值已断流或陈旧/);
    expect(h.pendingSseQueue).toEqual([]);
  });

  it('i. poseAt 包装（断流修复）：静默陈旧——超过 SSE_STALE_MS 没收到新帧 → 抛错拒采、不入队（阈值边界：恰为 1000 ms 仍算新鲜）', () => {
    const stale = makePoseAt({ poseSse: true, poseAtSse: () => ssePose(0.373), sse: { now: 10000, lastFrameAt: 10000 - 1001 } });
    expect(() => stale.fn(1.25)).toThrow(/SSE 真值已断流或陈旧/);
    expect(stale.pendingSseQueue).toEqual([]);
    const edge = makePoseAt({ poseSse: true, poseAtSse: () => ssePose(0.373), sse: { now: 10000, lastFrameAt: 10000 - 1000 } });
    expect(() => edge.fn(1.25)).not.toThrow();
    expect(edge.pendingSseQueue.length).toBe(1);
  });

  it('j. poseAt 包装（断流修复）：新鲜真值（正常 ~50 Hz 流，20 ms 前刚到帧）照常返回并入队；mock 航线不看流状态', () => {
    const fresh = makePoseAt({ poseSse: true, poseAtSse: () => ssePose(0.5), sse: { now: 10000, lastFrameAt: 9980 } });
    expect(fresh.fn(1.25).sseFrame).toEqual(ssePose(0.5).sseFrame);
    expect(fresh.pendingSseQueue.length).toBe(1);
    // mock 航线：即便流状态是 broken/ended/陈旧，包装也不检查 SSE 状态
    const mockMode = makePoseAt({ poseSse: false, poseAtSse: () => mockPose(), sse: { broken: true, ended: true, now: 10000, lastFrameAt: 0 } });
    expect(() => mockMode.fn(1.25)).not.toThrow();
    expect(mockMode.pendingSseQueue).toEqual([{ tSim: 1.25, sse: null }]);
  });
});
