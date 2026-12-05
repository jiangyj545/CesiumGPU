// P2-15 v2 渲染确定性探针：SensorRecorder clockMode（'wall' | 'grid'）单测。
// fake-timer 手动驱动（无 WebGPU，同 sensorcam.spec.ts 先例）——grid 时钟把
// tSim 钉死在 i/hz 精确网格上，两次独立实例产出逐位相同的 tSim 序列，
// 隔离 v1 探针源 4（采集时刻墙钟抖动）；缺省 'wall' 语义逐位不变。
import { describe, expect, it } from 'vitest';
import {
  SensorRecorder,
  type SensorCam,
  type SensorFrame,
} from '../../src/sensors/SensorCam';

function makeMockFrame(t = 0): SensorFrame {
  return {
    width: 4,
    height: 3,
    rgb: 'data:image/png;base64,MOCK',
    depth: new Float32Array(12).fill(120),
    seg: new Uint8Array(48),
    segIds: new Uint32Array(12),
    meta: {
      intrinsics: { fx: 3.621, fy: 3.621, cx: 2, cy: 1.5 },
      hfovDeg: 95.0,
      tCaptureSim: t,
      camPosEcefM: [-2165334.1, 4733056.5, 3575300.2],
      camQuat: [0.7071, 0, 0, 0.7071],
      nearM: 63.78137,
      farM: 145421.5236,
      requestedNearM: 1,
      requestedFarM: 500,
      fovYDeg: 45,
      width: 4,
      height: 3,
    },
  };
}

function makeFakeTimers() {
  const pending: Array<{ fn: () => void; ms: number; cleared: boolean }> = [];
  return {
    pending,
    timers: {
      set: (fn: () => void, ms: number) => {
        const entry = { fn, ms, cleared: false };
        pending.push(entry);
        return entry;
      },
      clear: (h: unknown) => { (h as { cleared: boolean }).cleared = true; },
    },
  };
}

const poseMock = () => ({
  pose: { lonDeg: 114.393, latDeg: 30.5, heightM: 120, headingRad: 0, pitchRad: -Math.PI / 2, rollRad: 0 },
  targetEnu: [500, 0, -120] as [number, number, number],
  setpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 },
  velEnu: [8, 0, 0] as [number, number, number],
  posEnu: [0, 0, 120] as [number, number, number],
});

const tickOf = (rec: SensorRecorder) =>
  (rec as unknown as { _tick(): Promise<void> })._tick.bind(rec)();

function makeDeferredCam() {
  const captured: number[] = [];
  const cam = {
    captureDeferred: async (
      snapPose: () => { pose: unknown; tCaptureSim: number },
    ): Promise<SensorFrame> => {
      const { tCaptureSim } = snapPose();
      captured.push(tCaptureSim);
      return makeMockFrame(tCaptureSim);
    },
  } as unknown as SensorCam;
  return { cam, captured };
}

function makeLegacyCam() {
  const captureCalls: number[] = [];
  const cam = {
    capture: async (_pose: unknown, t: number) => {
      captureCalls.push(t);
      return makeMockFrame(t);
    },
  } as unknown as SensorCam;
  return { cam, captureCalls };
}

describe('SensorRecorder clockMode grid 时钟（P2-15 v2）', () => {
  it("grid: tSim = i/hz 精确网格（deferred 路径），逐帧 === 检查", async () => {
    const { cam, captured } = makeDeferredCam();
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers,
      clockMode: 'grid',
    });
    rec.start();
    for (let i = 0; i < 4; i++) await tickOf(rec);
    expect(captured).toEqual([0, 0.2, 0.4, 0.6]);
    const { frames } = await rec.stop();
    frames.forEach((f, i) => {
      expect(f.sim_time_s).toBe(i / 5);
      expect(f.step_index).toBe(i);
      expect(f.vision.rgb.uri).toBe('data:image/png;base64,MOCK');
    });
  });

  it("grid: 两次独立 recorder 实例 tSim 序列逐位一致（确定性核心断言）", async () => {
    const mk = async () => {
      const { cam, captured } = makeDeferredCam();
      const { timers } = makeFakeTimers();
      const rec = new SensorRecorder(cam, {
        hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers,
        clockMode: 'grid',
      });
      rec.start();
      for (let i = 0; i < 3; i++) await tickOf(rec);
      const { frames } = await rec.stop();
      return frames.map((f) => f.sim_time_s);
    };
    const seqA = await mk();
    const seqB = await mk();
    expect(seqA).toEqual([0, 0.2, 0.4]);
    expect(seqA).toEqual(seqB);
    seqA.forEach((t, i) => expect(seqB[i]).toBe(t));
  });

  it("缺省（不传 clockMode）wall 语义不变：tSim 来自墙钟差且 > 0", async () => {
    const { cam, captured } = makeDeferredCam();
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers,
    });
    rec.start();
    await tickOf(rec);
    expect(captured[0]).toBeGreaterThan(0);
    expect(captured[0]).not.toBe(0);
    await rec.stop();
  });

  it("grid: legacy 分支（无 captureDeferred）同样生效", async () => {
    const { cam, captureCalls } = makeLegacyCam();
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 10, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers,
      clockMode: 'grid',
    });
    rec.start();
    await tickOf(rec);
    await tickOf(rec);
    expect(captureCalls).toEqual([0, 0.1]);
    const { frames } = await rec.stop();
    expect(frames.map((f) => f.sim_time_s)).toEqual([0, 0.1]);
  });

  it("grid + maxInFlight=1 丢帧：丢帧 tick 不消费网格槽，下帧按序补位", async () => {
    const { cam, captured } = makeDeferredCam();
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers,
      clockMode: 'grid', maxInFlight: 1,
    });
    rec.start();
    const p1 = tickOf(rec);
    await tickOf(rec);
    await p1;
    await tickOf(rec);
    expect(captured).toEqual([0, 0.2]);
    const { frames } = await rec.stop();
    expect(frames.map((f) => f.sim_time_s)).toEqual([0, 0.2]);
    expect(rec.status().droppedMs).toBeGreaterThan(0);
  });

  it("grid: stop 后重启 start 网格重置回 0", async () => {
    const { cam, captured } = makeDeferredCam();
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers,
      clockMode: 'grid',
    });
    rec.start();
    await tickOf(rec);
    await tickOf(rec);
    await rec.stop();
    rec.start();
    await tickOf(rec);
    expect(captured).toEqual([0, 0.2, 0]);
    await rec.stop();
  });

  it("start 后改 _opts.clockMode/_opts.hz 起效（90 页 start() 透传契约）", async () => {
    const { cam, captured } = makeDeferredCam();
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers,
    });
    (rec as unknown as { _opts: { clockMode?: string; hz: number } })._opts.clockMode = 'grid';
    (rec as unknown as { _opts: { hz: number } })._opts.hz = 10;
    rec.start();
    await tickOf(rec);
    await tickOf(rec);
    expect(captured).toEqual([0, 0.1]);
    await rec.stop();
  });

  it("grid: poseAt 收到的 tSim 与帧 sim_time_s / meta.tCaptureSim 三方逐位一致", async () => {
    const { cam } = makeDeferredCam();
    const seen: number[] = [];
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e',
      poseAt: (t) => { seen.push(t); return poseMock(); },
      timers, clockMode: 'grid',
    });
    rec.start();
    for (let i = 0; i < 3; i++) await tickOf(rec);
    const { frames } = await rec.stop();
    expect(seen).toEqual([0, 0.2, 0.4]);
    frames.forEach((f, i) => {
      expect(f.sim_time_s).toBe(seen[i]);
      expect(f.align.t_capture_ns).toBe(Math.round(seen[i] * 1e9));
    });
  });

  it("status().tSim（P2-18）：grid 下 = 下一帧网格时间 stepIndex/hz；wall 下恒为 null", async () => {
    // 90 页录制期间用 status().tSim 把主视角对齐到采集网格位姿：它必须是「即将采集
    // 的下一帧」的 tSim（而不是墙钟），且逐帧按 1/hz 推进。
    const { cam } = makeDeferredCam();
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers, clockMode: 'grid',
    });
    expect(rec.status().tSim).toBe(0);            // 未开始：下一帧 = 第 0 槽
    rec.start();
    expect(rec.status().tSim).toBe(0);
    await tickOf(rec);                            // 消费第 0 槽
    expect(rec.status().tSim).toBe(1 / 5);
    await tickOf(rec);
    expect(rec.status().tSim).toBe(2 / 5);
    expect(rec.status().nFrames).toBe(2);
    await rec.stop();

    const wallCam = makeDeferredCam().cam;
    const wall = new SensorRecorder(wallCam, {
      hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers: makeFakeTimers().timers,
    });
    wall.start();
    expect(wall.status().tSim).toBeNull();        // wall：不适用，恒为 null（不掺墙钟）
    await tickOf(wall);
    expect(wall.status().tSim).toBeNull();
    expect(wall.status().nFrames).toBe(1);
    await wall.stop();
  });
});
