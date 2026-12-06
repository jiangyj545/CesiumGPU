/**
 * sensorcam-size-guard.spec.ts —— P2-20 SensorCam 分辨率校验（无 WebGPU，假场景整条采集路径）。
 *
 * 背景：SensorCam 尺寸在构造时固定；RGB 读回是 `drawImage(主画布, 0, 0)` 到 w×h 离屏画布，
 * 主画布之后改了尺寸（布局 / 面板高度变化、无头初始标签页视口矮 56px）会被静默裁剪或
 * 补边——帧尺寸 / 内参 / 深度长度与画面不一致却没有任何报错。P2-20 在渲染前校验
 * 「传感器 = 主画布 = G-Buffer 渲染目标」，不一致抛 SensorCamSizeMismatchError。
 *
 * 覆盖：
 *  1. 纯函数 sensorSizeMismatchError：一致不报；画布更大 / 更小 / 渲染目标不一致都报，
 *     错误名、三处尺寸、原因与处置信息完整，info 结构化；
 *  2. 两条采集路径（captureDeferred 与委托它的 capture）：一致 → 正常出帧；不一致 →
 *     抛同一个错误，且发生在创建拾取 pass / 读回缓冲、移动相机之前；GPU 锁正常释放，
 *     画布恢复后下一次采集照常成功；
 *  3. 缺省行为不变：不传新选项时 motionBlur 为 null、帧 timing 键集与历史一致、
 *     EpisodeResult.stats 键集不变；status() 新增 failedFrames / lastCaptureError 缺省 0 / null；
 *  4. SensorRecorder：采集抛错按丢帧计并留在 status()（自动化可见），不计入 droppedMs，
 *     start() 清零。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  SENSOR_CAM_SIZE_MISMATCH_ERROR,
  SensorCam,
  SensorRecorder,
  sensorSizeMismatchError,
} from '../../src/sensors/SensorCam';
import type { SensorCaptureError, SensorSizeMismatchInfo } from '../../src/sensors/SensorCam';
import { Cartesian3 } from '../../src/math/Cartesian3';
import {
  createFakeScene,
  installSensorCamNodeGlobals,
  poseAtLon,
} from './sensorcamFakeScene';

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const SENSOR = { width: 1568, height: 710 };

/** 从 capture 的 rejection 里取出结构化错误信息（断言失败时给出可读信息）。 */
const infoOf = (err: unknown): SensorSizeMismatchInfo => {
  expect(err).toBeInstanceOf(Error);
  const e = err as Error & { info?: SensorSizeMismatchInfo };
  expect(e.name).toBe(SENSOR_CAM_SIZE_MISMATCH_ERROR);
  expect(e.info).toBeDefined();
  return e.info!;
};

// ── 1. 纯函数 ─────────────────────────────────────────────────────────────────

describe('sensorSizeMismatchError（P2-20 分辨率校验纯函数）', () => {
  it('传感器 = 主画布 = G-Buffer → null（不报）', () => {
    expect(sensorSizeMismatchError(SENSOR, SENSOR, SENSOR)).toBeNull();
  });

  it('主画布更大（被裁剪的情形）→ 错误含三处尺寸 / 原因 / 处置，info 结构化；库代码里不写具体机器的数字', () => {
    const err = sensorSizeMismatchError(SENSOR, { width: 1920, height: 1080 }, SENSOR)!;
    expect(err).toBeInstanceOf(Error);
    expect(err.name).toBe(SENSOR_CAM_SIZE_MISMATCH_ERROR);
    expect(err.message).toContain('1568×710');
    expect(err.message).toContain('1920×1080');
    expect(err.message).toContain('不裁剪');
    // 通用描述：原因写成通用句式（布局 / 容器 / 自动化环境），不夹带某台机器的具体案例
    expect(err.message).toContain('页面布局 / 容器尺寸变化');
    expect(err.message).toContain('重建 SensorCam');
    expect(err.message).not.toContain('1568×654');
    expect(err.message).not.toContain('56px');
    expect(err.message).not.toContain('/json/new');
    expect((err as Error & { info?: SensorSizeMismatchInfo }).info).toEqual({
      sensor: { width: 1568, height: 710 },
      canvas: { width: 1920, height: 1080 },
      renderTarget: { width: 1568, height: 710 },
    });
  });

  it('主画布更小（补边的情形；无头初始标签页 654 高）→ 错误', () => {
    const err = sensorSizeMismatchError(SENSOR, { width: 1568, height: 654 }, SENSOR)!;
    expect(err.name).toBe(SENSOR_CAM_SIZE_MISMATCH_ERROR);
    expect(err.message).toContain('传感器 1568×710');
    expect(err.message).toContain('drawingBuffer 1568×654');
    expect(infoOf(err).canvas).toEqual({ width: 1568, height: 654 });
  });

  it('主画布与传感器一致、G-Buffer 渲染目标不同 → 错误指明没走 scene.resize', () => {
    const err = sensorSizeMismatchError(SENSOR, SENSOR, { width: 800, height: 600 })!;
    expect(err.name).toBe(SENSOR_CAM_SIZE_MISMATCH_ERROR);
    expect(err.message).toContain('G-Buffer 渲染目标 800×600');
    expect(err.message).toContain('scene.resize');
    expect(infoOf(err).renderTarget).toEqual({ width: 800, height: 600 });
  });

  it('主画布与 G-Buffer 同步变了尺寸、但 ≠ 构造时固定的传感器 → 错误指明「构造时固定」', () => {
    const err = sensorSizeMismatchError(SENSOR, { width: 1000, height: 600 }, { width: 1000, height: 600 })!;
    expect(err.name).toBe(SENSOR_CAM_SIZE_MISMATCH_ERROR);
    expect(err.message).toContain('构造时固定');
    expect(err.message).not.toContain('scene.resize');
  });
});

// ── 2 / 3. SensorCam 两条采集路径（假场景）────────────────────────────────────

function makeCam(w = 16, h = 9) {
  const handle = createFakeScene(w, h);
  const cam = new SensorCam(handle.scene, { fovYDeg: 45, width: w, height: h, nearM: 1, farM: 2000 });
  return { handle, cam };
}

describe('SensorCam 采集前分辨率校验（captureDeferred / capture 两条路径）', () => {
  it('尺寸一致：captureDeferred 正常出帧，渲染 1 次，相机还原', async () => {
    installSensorCamNodeGlobals();
    const { handle, cam } = makeCam();
    const posBefore = Cartesian3.clone(handle.camera.position);
    const frame = await cam.captureDeferred(() => ({ pose: poseAtLon(), tCaptureSim: 1.5 }));
    expect(frame.width).toBe(16);
    expect(frame.height).toBe(9);
    expect(frame.depth.length).toBe(16 * 9);
    expect(frame.meta.tCaptureSim).toBe(1.5);
    expect(handle.stats.renders).toBe(1);
    expect(handle.scene.frameHooks).toHaveLength(0);
    expect(Cartesian3.equals(handle.camera.position, posBefore)).toBe(true);
    cam.dispose();
  });

  it('尺寸一致：legacy capture(pose, t) 路径同样正常', async () => {
    installSensorCamNodeGlobals();
    const { handle, cam } = makeCam();
    const frame = await cam.capture(poseAtLon(), 2);
    expect(frame.width).toBe(16);
    expect(handle.stats.renders).toBe(1);
    cam.dispose();
  });

  it('主画布更大：capture 抛 SensorCamSizeMismatchError，渲染前即中止（未建拾取 pass / 缓冲、未动相机）', async () => {
    installSensorCamNodeGlobals();
    const { handle, cam } = makeCam();
    const posBefore = Cartesian3.clone(handle.camera.position);
    handle.canvas.width = 32;
    handle.canvas.height = 18;
    handle.canvas.pixels = new Uint8ClampedArray(32 * 18 * 4);

    const err = await cam.capture(poseAtLon(), 0).catch((e: unknown) => e);
    const info = infoOf(err);
    expect((err as Error).message).toContain('传感器 16×9');
    expect((err as Error).message).toContain('drawingBuffer 32×18');
    expect(info).toEqual({
      sensor: { width: 16, height: 9 },
      canvas: { width: 32, height: 18 },
      renderTarget: { width: 16, height: 9 },
    });
    // 校验发生在一切副作用之前
    expect(handle.stats.renders).toBe(0);
    expect(handle.stats.pickPassCreated).toBe(0);
    expect(handle.stats.buffersCreated).toBe(0);
    expect(Cartesian3.equals(handle.camera.position, posBefore)).toBe(true);
    expect(handle.scene.frameHooks).toHaveLength(0);
    cam.dispose();
  });

  it('主画布更小：captureDeferred 抛同一个错误；画布恢复后下一次采集成功（GPU 锁已释放）', async () => {
    installSensorCamNodeGlobals();
    const { handle, cam } = makeCam();
    handle.canvas.width = 8;
    handle.canvas.height = 4;
    handle.canvas.pixels = new Uint8ClampedArray(8 * 4 * 4);

    const err = await cam.captureDeferred(() => ({ pose: poseAtLon(), tCaptureSim: 0 })).catch((e: unknown) => e);
    expect(infoOf(err).canvas).toEqual({ width: 8, height: 4 });
    expect(handle.stats.renders).toBe(0);

    // 恢复画布尺寸 → 同一实例照常采集（finally 已释放 GPU 锁）
    handle.canvas.width = 16;
    handle.canvas.height = 9;
    handle.canvas.pixels = new Uint8ClampedArray(16 * 9 * 4);
    const frame = await cam.captureDeferred(() => ({ pose: poseAtLon(), tCaptureSim: 0.2 }));
    expect(frame.width).toBe(16);
    expect(handle.stats.renders).toBe(1);
    cam.dispose();
  });

  it('主画布没变、G-Buffer 渲染目标变了 → 同样抛错', async () => {
    installSensorCamNodeGlobals();
    const { handle, cam } = makeCam();
    handle.depthTexture = { width: 20, height: 9, data: new Float32Array(20 * 9) };
    const err = await cam.capture(poseAtLon(), 0).catch((e: unknown) => e);
    expect(infoOf(err).renderTarget).toEqual({ width: 20, height: 9 });
    expect(handle.stats.renders).toBe(0);
    cam.dispose();
  });

  it('缺省行为不变：motionBlur 为 null，帧 timing 键集与历史一致，status().failedFrames / lastCaptureError 缺省 0 / null', async () => {
    installSensorCamNodeGlobals();
    const { handle, cam } = makeCam();
    expect(cam.motionBlur).toBeNull();
    const frame = await cam.captureDeferred(() => ({ pose: poseAtLon(), tCaptureSim: 0 }));
    // 缺省：只渲染 1 次，名义渲染上只挂 depth 一个读回钩子，渲染后摘净
    expect(handle.stats.renders).toBe(1);
    expect(handle.renders[0]!.hooks).toBe(1);
    expect(handle.scene.frameHooks).toHaveLength(0);
    // 历史键集（P1-11）：不含任何运动模糊相关键
    expect(Object.keys(frame.timing!).sort()).toEqual([
      'base64', 'bufferCopy', 'depthLinearize', 'gpuWait', 'render', 'rgbEncode', 'rgbReadback',
      'segDecode', 'workerTotal', 'workerWall',
    ]);
    // SensorFrame 上不出现运动模糊相关键
    expect('motionBlur' in frame).toBe(false);

    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, { hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers });
    expect(rec.status().failedFrames).toBe(0);
    expect(rec.status().lastCaptureError).toBeNull();
    rec.start();
    await tickOf(rec);
    const res = await rec.stop();
    // EpisodeResult.stats 契约不变（dataset 产物里不新增键）
    expect(Object.keys(res.stats).sort()).toEqual(['droppedMs', 'nFrames']);
    expect(res.stats.nFrames).toBe(1);
    cam.dispose();
  });
});

// ── 4. SensorRecorder：采集抛错自动化可见 ─────────────────────────────────────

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
  pose: poseAtLon(),
  targetEnu: [500, 0, -120] as [number, number, number],
  setpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 },
  velEnu: [8, 0, 0] as [number, number, number],
  posEnu: [0, 0, 120] as [number, number, number],
});

const tickOf = (rec: SensorRecorder) =>
  (rec as unknown as { _tick(): Promise<void> })._tick.bind(rec)();

describe('SensorRecorder：采集抛错留在 status()（P2-20 自动化可见）', () => {
  it('分辨率不一致：每 tick 一次失败，failedFrames 累加、lastCaptureError 带错误名与尺寸；nFrames 不涨、droppedMs 不计', async () => {
    installSensorCamNodeGlobals();
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { handle, cam } = makeCam();
    handle.canvas.width = 8;
    handle.canvas.height = 4;
    const rec = new SensorRecorder(cam, { hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, clockMode: 'grid', timers: makeFakeTimers().timers });
    rec.start();
    await tickOf(rec);
    await tickOf(rec);

    const st = rec.status();
    expect(st.nFrames).toBe(0);
    expect(st.failedFrames).toBe(2);
    expect(st.droppedMs).toBe(0);            // 采集失败不是「队满丢帧」，不混进 droppedMs
    const last: SensorCaptureError | null = st.lastCaptureError;
    expect(last?.name).toBe(SENSOR_CAM_SIZE_MISMATCH_ERROR);
    expect(last?.message).toContain('传感器 16×9');
    expect(last?.message).toContain('drawingBuffer 8×4');
    expect(last?.stepIndex).toBe(1);         // grid：失败帧也消费网格槽
    expect(last?.tSim).toBe(1 / 5);
    expect(warnSpy).toHaveBeenCalledTimes(2);

    const res = await rec.stop();
    expect(res.frames).toHaveLength(0);
    expect(res.stats.nFrames).toBe(0);
    cam.dispose();
  });

  it('画布恢复后继续采集成功：failedFrames 保持累计、新帧正常落盘；start() 清零', async () => {
    installSensorCamNodeGlobals();
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { handle, cam } = makeCam();
    const w0 = handle.canvas.width, h0 = handle.canvas.height;
    handle.canvas.width = 4;
    const rec = new SensorRecorder(cam, { hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, timers: makeFakeTimers().timers });
    rec.start();
    await tickOf(rec);
    expect(rec.status().failedFrames).toBe(1);

    handle.canvas.width = w0;
    handle.canvas.height = h0;
    await tickOf(rec);
    expect(rec.status().failedFrames).toBe(1);     // 累计不清零
    expect(rec.status().nFrames).toBe(1);
    expect(rec.status().lastCaptureError?.name).toBe(SENSOR_CAM_SIZE_MISMATCH_ERROR);

    await rec.stop();
    rec.start();
    expect(rec.status().failedFrames).toBe(0);
    expect(rec.status().lastCaptureError).toBeNull();
    await rec.stop();
    cam.dispose();
  });

  it('位姿快照之前就抛错（scene 未 initialize）：lastCaptureError.stepIndex = −1，且不消费网格槽', async () => {
    installSensorCamNodeGlobals();
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const handle = createFakeScene(16, 9);
    handle.gbufferReady = false;                     // isReady() = false → captureDeferred 入口即抛
    const cam = new SensorCam(handle.scene, { fovYDeg: 45, width: 16, height: 9, nearM: 1, farM: 2000 });
    const rec = new SensorRecorder(cam, { hz: 5, scenarioId: 's', episodeId: 'e', poseAt: poseMock, clockMode: 'grid', timers: makeFakeTimers().timers });
    rec.start();
    await tickOf(rec);
    const last: SensorCaptureError | null = rec.status().lastCaptureError;
    expect(last?.stepIndex).toBe(-1);
    expect(last?.name).toBe('Error');
    expect(last?.message).toContain('尚未 initialize');
    expect(rec.status().tSim).toBe(0);               // 网格槽没被消费：下一帧仍是槽 0

    // 场景就绪后同一录制继续：首帧落在槽 0
    handle.gbufferReady = true;
    await tickOf(rec);
    expect(rec.status().nFrames).toBe(1);
    expect(rec.status().failedFrames).toBe(1);
    const res = await rec.stop();
    expect(res.frames[0]!.step_index).toBe(0);
    cam.dispose();
  });
});
