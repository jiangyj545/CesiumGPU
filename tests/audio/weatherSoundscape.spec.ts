import { describe, expect, it } from 'vitest';
import { AudioBus } from '../../src/audio/AudioBus';
import {
  WeatherSoundscape,
  RAIN_GAIN_EXPONENT,
  RAIN_HIGHPASS_MAX_HZ,
  RAIN_HIGHPASS_MIN_HZ,
  RAIN_LOWPASS_MAX_HZ,
  RAIN_LOWPASS_MIN_HZ,
  RAIN_MAX_GAIN,
  RAIN_SHIMMER_DEPTH,
  RAIN_SHIMMER_HZ,
  RAIN_SMOOTHING_SEC,
  SNOW_GAIN_EXPONENT,
  SNOW_LOWPASS_HZ,
  SNOW_LOWPASS_Q,
  SNOW_MAX_GAIN,
  SNOW_SMOOTHING_SEC,
  SOUNDSCAPE_NOISE_SEC,
  WIND_GAIN_SCALE_MS,
  WIND_GUST_HALF_MS,
  WIND_GUST_SPEED_WEIGHT,
  WIND_HIGHPASS_HZ,
  WIND_INPUT_MAX_MS,
  WIND_LFO_DEPTH_BASE,
  WIND_LFO_DEPTH_MAX,
  WIND_LFO_MAX_HZ,
  WIND_LFO_MIN_HZ,
  WIND_LOWPASS_MAX_HZ,
  WIND_LOWPASS_MIN_HZ,
  WIND_MAX_GAIN,
  WIND_SMOOTHING_SEC,
  effectiveWindSpeed,
  rainGainFor,
  rainHighpassHzFor,
  rainLowpassHzFor,
  snowGainFor,
  windGainFor,
  windGustDepthFor,
  windLfoHzFor,
  windLowpassHzFor,
} from '../../src/audio/WeatherSoundscape';
import type { WeatherSoundscapeState } from '../../src/audio/WeatherSoundscape';

/**
 * WeatherSoundscape 纯逻辑 + 假 AudioContext 节点图测试（node 环境，无真实 WebAudio）。
 *
 * 六属性清单（测试名 / 断言分组里逐项注明）：
 * - 状态：构造后总线无上下文、本类无节点；start 后 17 个节点常驻但增益目标 0（静音）；
 * - 转移：start() resume 并建图（幂等、并发共享同一 Promise）；update() 对 8 个参数发 setTargetAtTime；
 *   dispose() 停源 + 断接进入终态，之后 start/update 均 no-op；
 * - 前置条件：映射只接受有限输入（NaN / 负值 / 越界安全钳制）；update 在 start 前 / dispose 后为安全 no-op；
 * - 后置条件：建图节点数固定（2 缓冲 + 3 源 + 5 滤波 + 7 增益 + 2 LFO）；每次 update 恰好 8 次调度；
 * - 不变量：增益映射单调、钳 [0,max]、输入 0 → 增益 0；截频 / LFO 频率单调且在有界区间；风起伏深度 < 1；
 * - 活性：重复 update 每次都得到有限、非负的目标值；dispose 后不再产生任何调度或节点。
 */

interface ParamCall {
  node: FakeNode;
  param: string;
  method: string;
  value?: number;
  time: number;
  tc?: number;
}

interface FakeParam {
  value: number;
  setValueAtTime(v: number, t: number): FakeParam;
  setTargetAtTime(v: number, t: number, tc: number): FakeParam;
  exponentialRampToValueAtTime(v: number, t: number): FakeParam;
  linearRampToValueAtTime(v: number, t: number): FakeParam;
}

interface FakeBuffer {
  numberOfChannels: number;
  length: number;
  sampleRate: number;
  channels: Float32Array[];
  getChannelData(ch: number): Float32Array;
}

interface FakeNode {
  kind: string;
  connects: unknown[];
  type: string;
  buffer: FakeBuffer | null;
  loop: boolean;
  started: boolean;
  stoppedAt: number[];
  disconnectCount: number;
  gain: FakeParam;
  frequency: FakeParam;
  Q: FakeParam;
  threshold: { value: number };
  ratio: { value: number };
  connect(dest: unknown): unknown;
  start(t?: number): void;
  stop(t?: number): void;
  disconnect(): void;
}

/** 记录型假 AudioContext：可门控 resume（验证「start 挂起期间 dispose」）、记录全部参数调度。 */
function makeHarness() {
  const created: FakeNode[] = [];
  const calls: ParamCall[] = [];
  const buffers: FakeBuffer[] = [];
  const counts = { factory: 0, resume: 0, close: 0 };
  const hold: { resumeGate: Promise<void> | null } = { resumeGate: null };
  let state: AudioContextState = 'suspended';
  let now = 0;

  const makeParam = (node: FakeNode, param: string, initial: number): FakeParam => {
    const p: FakeParam = {
      value: initial,
      setValueAtTime: (v, t) => {
        calls.push({ node, param, method: 'setValueAtTime', value: v, time: t });
        p.value = v;
        return p;
      },
      setTargetAtTime: (v, t, tc) => {
        calls.push({ node, param, method: 'setTargetAtTime', value: v, time: t, tc });
        p.value = v;
        return p;
      },
      exponentialRampToValueAtTime: (v, t) => {
        calls.push({ node, param, method: 'exponentialRampToValueAtTime', value: v, time: t });
        p.value = v;
        return p;
      },
      linearRampToValueAtTime: (v, t) => {
        calls.push({ node, param, method: 'linearRampToValueAtTime', value: v, time: t });
        p.value = v;
        return p;
      },
    };
    return p;
  };

  const makeNode = (kind: string): FakeNode => {
    const node: FakeNode = {
      kind,
      connects: [],
      type: '',
      buffer: null,
      loop: false,
      started: false,
      stoppedAt: [],
      disconnectCount: 0,
      gain: null as unknown as FakeParam,
      frequency: null as unknown as FakeParam,
      Q: null as unknown as FakeParam,
      threshold: { value: 0 },
      ratio: { value: 1 },
      connect(dest) {
        node.connects.push(dest);
        return dest;
      },
      start() {
        node.started = true;
      },
      stop(t = 0) {
        node.stoppedAt.push(t);
      },
      disconnect() {
        node.disconnectCount += 1;
      },
    };
    node.gain = makeParam(node, 'gain', 1);
    node.frequency = makeParam(node, 'frequency', 350);
    node.Q = makeParam(node, 'Q', 1);
    created.push(node);
    return node;
  };

  const destination = {
    kind: 'destination',
    connects: [] as unknown[],
    connect(dest: unknown) {
      return dest;
    },
    disconnect() {},
  };
  const ctx = {
    get state() {
      return state;
    },
    get currentTime() {
      return now;
    },
    get sampleRate() {
      return 48000;
    },
    resume: async () => {
      counts.resume += 1;
      if (hold.resumeGate) await hold.resumeGate;
      state = 'running';
    },
    suspend: async () => {
      state = 'suspended';
    },
    close: async () => {
      counts.close += 1;
      state = 'closed';
    },
    createGain: () => makeNode('gain'),
    createDynamicsCompressor: () => makeNode('compressor'),
    createBiquadFilter: () => makeNode('biquad'),
    createBufferSource: () => makeNode('bufferSource'),
    createOscillator: () => makeNode('oscillator'),
    createBuffer: (ch: number, len: number, sr: number) => {
      const channels: Float32Array[] = [];
      for (let i = 0; i < ch; i++) channels.push(new Float32Array(len));
      const buf: FakeBuffer = { numberOfChannels: ch, length: len, sampleRate: sr, channels, getChannelData: (c: number) => channels[c] };
      buffers.push(buf);
      return buf;
    },
    destination: destination as unknown as AudioDestinationNode,
  } as unknown as AudioContext;

  return {
    ctx,
    created,
    calls,
    buffers,
    counts,
    hold,
    contextFactory: () => {
      counts.factory += 1;
      return ctx;
    },
    setTime: (t: number) => {
      now = t;
    },
  };
}

/** 取某节点某参数的 setTargetAtTime 唯一调度记录并断言恰好一次。 */
function singleTarget(calls: ParamCall[], node: FakeNode, param: string): ParamCall {
  const hit = calls.filter((c) => c.node === node && c.param === param && c.method === 'setTargetAtTime');
  expect(hit.length).toBe(1);
  return hit[0];
}

/** 单调性辅助：序列非减。 */
function expectNonDecreasing(seq: number[]): void {
  for (let i = 1; i < seq.length; i++) expect(seq[i]).toBeGreaterThanOrEqual(seq[i - 1]);
}

/** 单调性辅助：序列非增。 */
function expectNonIncreasing(seq: number[]): void {
  for (let i = 1; i < seq.length; i++) expect(seq[i]).toBeLessThanOrEqual(seq[i - 1]);
}

describe('WeatherSoundscape 纯映射（不变量 / 前置条件钳制）', () => {
  it('rainGainFor：0 → 0、单调增、钳 [0, RAIN_MAX_GAIN]', () => {
    expect(rainGainFor(0)).toBe(0);
    expect(rainGainFor(1)).toBe(RAIN_MAX_GAIN);
    expect(rainGainFor(0.5)).toBeCloseTo(RAIN_MAX_GAIN * Math.pow(0.5, RAIN_GAIN_EXPONENT), 12);
    const inputs = [0, 0.05, 0.1, 0.25, 0.4, 0.6, 0.8, 0.9, 1];
    const outs = inputs.map((r) => rainGainFor(r));
    expectNonDecreasing(outs);
    for (let i = 1; i < outs.length; i++) expect(outs[i]).toBeGreaterThan(outs[i - 1]);
    for (const v of outs) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(RAIN_MAX_GAIN);
    }
    // 钳制：越界 / 非有限
    expect(rainGainFor(2)).toBe(RAIN_MAX_GAIN);
    expect(rainGainFor(Number.POSITIVE_INFINITY)).toBe(RAIN_MAX_GAIN);
    expect(rainGainFor(-1)).toBe(0);
    expect(rainGainFor(Number.NaN)).toBe(0);
  });

  it('雨声高通随雨强单调不增、低通单调不减，均钳在各自区间内', () => {
    expect(rainHighpassHzFor(0)).toBe(RAIN_HIGHPASS_MAX_HZ);
    expect(rainHighpassHzFor(1)).toBe(RAIN_HIGHPASS_MIN_HZ);
    expect(rainLowpassHzFor(0)).toBe(RAIN_LOWPASS_MIN_HZ);
    expect(rainLowpassHzFor(1)).toBe(RAIN_LOWPASS_MAX_HZ);
    const inputs = [0, 0.1, 0.25, 0.5, 0.75, 1];
    const hp = inputs.map((r) => rainHighpassHzFor(r));
    const lp = inputs.map((r) => rainLowpassHzFor(r));
    expectNonIncreasing(hp);
    expectNonDecreasing(lp);
    expect(hp[0]).toBeGreaterThan(hp[hp.length - 1]);
    expect(lp[0]).toBeLessThan(lp[lp.length - 1]);
    for (let i = 0; i < inputs.length; i++) {
      expect(hp[i]).toBeGreaterThanOrEqual(RAIN_HIGHPASS_MIN_HZ);
      expect(hp[i]).toBeLessThanOrEqual(RAIN_HIGHPASS_MAX_HZ);
      expect(lp[i]).toBeGreaterThanOrEqual(RAIN_LOWPASS_MIN_HZ);
      expect(lp[i]).toBeLessThanOrEqual(RAIN_LOWPASS_MAX_HZ);
    }
    expect(rainHighpassHzFor(-2)).toBe(RAIN_HIGHPASS_MAX_HZ);
    expect(rainHighpassHzFor(Number.NaN)).toBe(RAIN_HIGHPASS_MAX_HZ);
    expect(rainHighpassHzFor(3)).toBe(RAIN_HIGHPASS_MIN_HZ);
    expect(rainLowpassHzFor(-2)).toBe(RAIN_LOWPASS_MIN_HZ);
    expect(rainLowpassHzFor(Number.NaN)).toBe(RAIN_LOWPASS_MIN_HZ);
    expect(rainLowpassHzFor(Number.POSITIVE_INFINITY)).toBe(RAIN_LOWPASS_MAX_HZ);
  });

  it('snowGainFor：0 → 0、单调增、钳 [0, SNOW_MAX_GAIN]', () => {
    expect(snowGainFor(0)).toBe(0);
    expect(snowGainFor(1)).toBe(SNOW_MAX_GAIN);
    expect(snowGainFor(0.6)).toBeCloseTo(SNOW_MAX_GAIN * Math.pow(0.6, SNOW_GAIN_EXPONENT), 12);
    const outs = [0, 0.1, 0.25, 0.5, 0.75, 1].map((s) => snowGainFor(s));
    expectNonDecreasing(outs);
    for (const v of outs) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(SNOW_MAX_GAIN);
    }
    expect(snowGainFor(5)).toBe(SNOW_MAX_GAIN);
    expect(snowGainFor(-1)).toBe(0);
    expect(snowGainFor(Number.NaN)).toBe(0);
    expect(outs[outs.length - 1]).toBeLessThan(rainGainFor(1)); // 雪比雨轻
  });
});

describe('WeatherSoundscape 纯映射（风的增益 / 截频 / 起伏深度 / 有效风速）', () => {
  it('windGainFor：0 → 0、单调增、饱和钳 [0, WIND_MAX_GAIN]、输入钳 60 m/s', () => {
    expect(windGainFor(0)).toBe(0);
    expect(windGainFor(1)).toBeCloseTo(WIND_MAX_GAIN * (1 - Math.exp(-1 / WIND_GAIN_SCALE_MS)), 12);
    expect(windGainFor(-5)).toBe(0);
    expect(windGainFor(Number.NaN)).toBe(0);
    expect(windGainFor(undefined as unknown as number)).toBe(0);
    const ws = [0, 0.5, 1, 2, 5, 10, 15, 20, 30, 45, 60];
    const gs = ws.map((w) => windGainFor(w));
    expectNonDecreasing(gs);
    for (let i = 1; i < gs.length; i++) expect(gs[i]).toBeGreaterThan(gs[i - 1]);
    for (const g of gs) {
      expect(g).toBeGreaterThanOrEqual(0);
      expect(g).toBeLessThanOrEqual(WIND_MAX_GAIN);
    }
    // 输入上限钳制：60 m/s 以上完全一致，输出仍 ≤ WIND_MAX_GAIN
    expect(windGainFor(120)).toBe(windGainFor(WIND_INPUT_MAX_MS));
    expect(windGainFor(Number.POSITIVE_INFINITY)).toBe(windGainFor(WIND_INPUT_MAX_MS));
    expect(windGainFor(WIND_INPUT_MAX_MS)).toBeLessThanOrEqual(WIND_MAX_GAIN);
    expect(windGainFor(WIND_INPUT_MAX_MS)).toBeGreaterThan(WIND_MAX_GAIN * 0.99);
    // 预设量级：轻风 4 m/s 明显小于雷暴 12 m/s，小于暴雪 14 m/s
    expect(windGainFor(4)).toBeLessThan(windGainFor(12));
    expect(windGainFor(12)).toBeLessThan(windGainFor(14));
  });

  it('windLowpassHzFor / windLfoHzFor：随风速单调不减，钳在各自区间内', () => {
    expect(windLowpassHzFor(0)).toBe(WIND_LOWPASS_MIN_HZ);
    expect(windLowpassHzFor(Number.NaN)).toBe(WIND_LOWPASS_MIN_HZ);
    expect(windLowpassHzFor(-3)).toBe(WIND_LOWPASS_MIN_HZ);
    expect(windLowpassHzFor(10)).toBeCloseTo(
      WIND_LOWPASS_MIN_HZ + (WIND_LOWPASS_MAX_HZ - WIND_LOWPASS_MIN_HZ) * (1 - Math.exp(-10 / WIND_GAIN_SCALE_MS)),
      12,
    );
    expect(windLfoHzFor(0)).toBe(WIND_LFO_MIN_HZ);
    expect(windLfoHzFor(Number.NaN)).toBe(WIND_LFO_MIN_HZ);
    expect(windLfoHzFor(10)).toBeCloseTo(
      WIND_LFO_MIN_HZ + (WIND_LFO_MAX_HZ - WIND_LFO_MIN_HZ) * (1 - Math.exp(-10 / WIND_GAIN_SCALE_MS)),
      12,
    );
    const ws = [0, 1, 3, 5, 8, 12, 20, 40, 60];
    const lp = ws.map((w) => windLowpassHzFor(w));
    const lfo = ws.map((w) => windLfoHzFor(w));
    expectNonDecreasing(lp);
    expectNonDecreasing(lfo);
    expect(lp[0]).toBeLessThan(lp[lp.length - 1]);
    expect(lfo[0]).toBeLessThan(lfo[lfo.length - 1]);
    for (let i = 0; i < ws.length; i++) {
      expect(lp[i]).toBeGreaterThanOrEqual(WIND_LOWPASS_MIN_HZ);
      expect(lp[i]).toBeLessThanOrEqual(WIND_LOWPASS_MAX_HZ);
      expect(lfo[i]).toBeGreaterThanOrEqual(WIND_LFO_MIN_HZ);
      expect(lfo[i]).toBeLessThanOrEqual(WIND_LFO_MAX_HZ);
    }
    // 极端输入钳制
    expect(windLowpassHzFor(500)).toBe(windLowpassHzFor(WIND_INPUT_MAX_MS));
    expect(windLowpassHzFor(Number.POSITIVE_INFINITY)).toBe(windLowpassHzFor(WIND_INPUT_MAX_MS));
    expect(windLowpassHzFor(Number.POSITIVE_INFINITY)).toBeGreaterThan(WIND_LOWPASS_MAX_HZ - 5);
    expect(windLfoHzFor(500)).toBe(windLfoHzFor(WIND_INPUT_MAX_MS));
    expect(windLfoHzFor(Number.POSITIVE_INFINITY)).toBeLessThanOrEqual(WIND_LFO_MAX_HZ);
    expect(windLfoHzFor(Number.POSITIVE_INFINITY)).toBeGreaterThan(WIND_LFO_MAX_HZ - 0.01);
  });

  it('effectiveWindSpeed：wind + 0.5·gust 钳 [0, 60]，对两者单调不减', () => {
    expect(effectiveWindSpeed(0)).toBe(0);
    expect(effectiveWindSpeed(10)).toBe(10);
    expect(effectiveWindSpeed(10, 0)).toBe(10);
    expect(effectiveWindSpeed(10, 4)).toBeCloseTo(10 + 4 * WIND_GUST_SPEED_WEIGHT, 12);
    expect(effectiveWindSpeed(0, 7)).toBeCloseTo(7 * WIND_GUST_SPEED_WEIGHT, 12);
    expect(WIND_GUST_SPEED_WEIGHT).toBe(0.5);
    const byWind = [0, 2, 5, 10, 20, 40, 60, 120].map((w) => effectiveWindSpeed(w, 5));
    expectNonDecreasing(byWind);
    const byGust = [0, 1, 3, 7, 12, 30, 80].map((g) => effectiveWindSpeed(6, g));
    expectNonDecreasing(byGust);
    expect(byGust[byGust.length - 1]).toBeGreaterThan(byGust[0]);
    expect(effectiveWindSpeed(100, 100)).toBe(WIND_INPUT_MAX_MS);
    expect(effectiveWindSpeed(Number.POSITIVE_INFINITY, 0)).toBe(WIND_INPUT_MAX_MS);
    expect(effectiveWindSpeed(0, Number.POSITIVE_INFINITY)).toBe(WIND_INPUT_MAX_MS);
    expect(effectiveWindSpeed(-3, -4)).toBe(0);
    expect(effectiveWindSpeed(Number.NaN, Number.NaN)).toBe(0);
    expect(effectiveWindSpeed(undefined as unknown as number, undefined)).toBe(0);
  });

  it('windGustDepthFor：基础 0.22、随风速与阵风不减、钳 [0.22, 0.55] 且恒 < 1', () => {
    expect(windGustDepthFor(0, 0)).toBe(WIND_LFO_DEPTH_BASE);
    expect(windGustDepthFor(0)).toBe(WIND_LFO_DEPTH_BASE);
    expect(windGustDepthFor(Number.NaN, Number.NaN)).toBe(WIND_LFO_DEPTH_BASE);
    expect(windGustDepthFor(-5, -5)).toBe(WIND_LFO_DEPTH_BASE);
    expect(windGustDepthFor(0, WIND_GUST_HALF_MS)).toBeCloseTo(
      WIND_LFO_DEPTH_BASE + (WIND_LFO_DEPTH_MAX - WIND_LFO_DEPTH_BASE) * 0.5,
      12,
    );
    // 固定风速：阵风越大起伏越深（小阵风被风速项盖住时不减；明显阵风严格加深）
    expect(windGustDepthFor(12, 7)).toBeGreaterThan(windGustDepthFor(12, 0));
    const gs = [0, 1, 2, 4, 8, 16, 40, 60].map((g) => windGustDepthFor(0, g));
    expectNonDecreasing(gs);
    expect(gs[gs.length - 1]).toBeGreaterThan(gs[0]);
    const gsWindy = [0, 2, 4, 7, 12, 30, 60].map((g) => windGustDepthFor(12, g));
    expectNonDecreasing(gsWindy);
    // 固定阵风：风速越大起伏不减
    const byWind = [0, 1, 5, 10, 20, 60].map((w) => windGustDepthFor(w, 0));
    expectNonDecreasing(byWind);
    expect(byWind[byWind.length - 1]).toBeGreaterThan(byWind[0]);
    for (const w of [0, 2, 12, 60, 500, Number.POSITIVE_INFINITY]) {
      for (const g of [0, 1, 7, 80, 500, Number.POSITIVE_INFINITY]) {
        const d = windGustDepthFor(w, g);
        expect(Number.isFinite(d)).toBe(true);
        expect(d).toBeGreaterThanOrEqual(WIND_LFO_DEPTH_BASE);
        expect(d).toBeLessThanOrEqual(WIND_LFO_DEPTH_MAX);
        expect(d).toBeLessThan(1); // 乘性 (1 ± d) 恒为正
      }
    }
  });
});

/** 本类建图创建的 17 个节点（按 _buildGraph 创建顺序）。 */
const OWN_KINDS = [
  'bufferSource', 'biquad', 'biquad', 'gain', 'gain', 'oscillator', 'gain', // 雨 7
  'bufferSource', 'biquad', 'gain', // 雪 3
  'bufferSource', 'biquad', 'biquad', 'gain', 'gain', 'oscillator', 'gain', // 风 7
];

/** 建 harness → 先 resume 总线（拿到 busInput）→ start 声景；own = 本类创建的 17 个节点。 */
async function startedHarness() {
  const h = makeHarness();
  const bus = new AudioBus({ contextFactory: h.contextFactory });
  const sc = new WeatherSoundscape(bus);
  await bus.resume();
  const mark = h.created.length;
  await sc.start();
  const own = h.created.slice(mark);
  return { h, bus, sc, own, mark };
}

describe('WeatherSoundscape 节点图（假 AudioContext · 状态 / 后置条件 / 不变量）', () => {
  it('构造不建 context；start() 惰性建图：2 缓冲 + 3 源 + 5 滤波 + 7 增益 + 2 LFO，全静音起步', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const sc = new WeatherSoundscape(bus);
    expect(h.counts.factory).toBe(0);
    expect(bus.context).toBeNull();
    expect(h.created.length).toBe(0);
    expect(h.buffers.length).toBe(0);
    expect(sc.started).toBe(false);
    expect(sc.disposed).toBe(false);
    await sc.start(); // 自己负责 bus.resume()
    expect(h.counts.factory).toBe(1);
    expect(sc.started).toBe(true);
    expect(h.created.slice(0, 2).map((n) => n.kind)).toEqual(['gain', 'compressor']); // AudioBus 主图
    const own = h.created.slice(2);
    expect(own.map((n) => n.kind)).toEqual(OWN_KINDS);
    expect(own.filter((n) => n.kind === 'gain').length).toBe(7);
    expect(own.filter((n) => n.kind === 'biquad').length).toBe(5);
    expect(own.filter((n) => n.kind === 'bufferSource').length).toBe(3);
    expect(own.filter((n) => n.kind === 'oscillator').length).toBe(2);
    expect(h.created.filter((n) => n.kind === 'gain').length).toBe(8); // 7 + 总线 masterGain
    expect(h.counts.resume).toBe(1);
    const createdAfterFirst = h.created.length;
    await sc.start(); // 幂等：不重建、不重复 resume
    await sc.start();
    expect(h.created.length).toBe(createdAfterFirst);
    expect(h.buffers.length).toBe(2);
    expect(h.counts.resume).toBe(1);
    // 噪声缓冲：白噪（rain/snow 共享）+ 粉噪（wind），各 2 s 立体声
    const [white, pink] = h.buffers;
    const len = Math.ceil(48000 * SOUNDSCAPE_NOISE_SEC);
    for (const b of [white, pink]) {
      expect(b.numberOfChannels).toBe(2);
      expect(b.length).toBe(len);
      expect(b.sampleRate).toBe(48000);
    }
    let whiteSq = 0;
    let whiteDiff = 0;
    let pinkSq = 0;
    let pinkDiff = 0;
    for (let i = 0; i < 512; i++) {
      const wl = white.channels[0][i];
      const pl = pink.channels[0][i];
      expect(Number.isFinite(wl)).toBe(true);
      expect(Math.abs(wl)).toBeLessThanOrEqual(1);
      expect(Number.isFinite(pl)).toBe(true);
      expect(Math.abs(pl)).toBeLessThanOrEqual(1.5);
      whiteSq += wl * wl;
      pinkSq += pl * pl;
      if (wl !== white.channels[1][i]) whiteDiff += 1;
      if (pl !== pink.channels[1][i]) pinkDiff += 1;
    }
    expect(Math.sqrt(whiteSq / 512)).toBeGreaterThan(0.3);
    expect(Math.sqrt(pinkSq / 512)).toBeGreaterThan(0.02);
    expect(Math.sqrt(pinkSq / 512)).toBeLessThan(0.6);
    expect(whiteDiff).toBeGreaterThan(450); // 左右声道独立随机
    expect(pinkDiff).toBeGreaterThan(450);
    sc.dispose();
    await bus.dispose();
  });

  it('接线与初值：雨 高通→低通→增益→颗粒 LFO；雪 低通轻沙；风 粉噪→高通→低通→增益→阵风 LFO', async () => {
    const { h, bus, sc, own } = await startedHarness();
    const input = bus.busInput;
    const [white, pink] = h.buffers;
    const [rainSrc, rainHP, rainLP, rainGain, rainMod, rainLfo, rainLfoDepth,
      snowSrc, snowLP, snowGain,
      windSrc, windHP, windLP, windGain, windMod, windLfo, windLfoDepth] = own;
    // 缓冲与源：循环噪声床全部已 start
    expect(rainSrc.buffer).toBe(white);
    expect(snowSrc.buffer).toBe(white);
    expect(windSrc.buffer).toBe(pink);
    for (const s of [rainSrc, snowSrc, windSrc]) {
      expect(s.loop).toBe(true);
      expect(s.started).toBe(true);
    }
    for (const l of [rainLfo, windLfo]) {
      expect(l.started).toBe(true);
      expect(l.type).toBe('sine');
    }
    expect(rainLfo.frequency.value).toBe(RAIN_SHIMMER_HZ);
    expect(rainLfoDepth.gain.value).toBe(RAIN_SHIMMER_DEPTH);
    expect(windLfo.frequency.value).toBe(windLfoHzFor(0));
    expect(windLfoDepth.gain.value).toBe(windGustDepthFor(0, 0));
    // 滤波类型与初值
    expect(rainHP.type).toBe('highpass');
    expect(rainHP.frequency.value).toBe(rainHighpassHzFor(0));
    expect(rainLP.type).toBe('lowpass');
    expect(rainLP.frequency.value).toBe(rainLowpassHzFor(0));
    expect(snowLP.type).toBe('lowpass');
    expect(snowLP.frequency.value).toBe(SNOW_LOWPASS_HZ);
    expect(snowLP.Q.value).toBe(SNOW_LOWPASS_Q);
    expect(windHP.type).toBe('highpass');
    expect(windHP.frequency.value).toBe(WIND_HIGHPASS_HZ);
    expect(windLP.type).toBe('lowpass');
    expect(windLP.frequency.value).toBe(windLowpassHzFor(0));
    // 增益初值：三层响度增益 0（静音），调制增益 1，LFO 深度见上
    expect(rainGain.gain.value).toBe(0);
    expect(snowGain.gain.value).toBe(0);
    expect(windGain.gain.value).toBe(0);
    expect(rainMod.gain.value).toBe(1);
    expect(windMod.gain.value).toBe(1);
    // 接线（对象身份）：三路最终都汇入总线输入
    expect(rainSrc.connects).toEqual([rainHP]);
    expect(rainHP.connects).toEqual([rainLP]);
    expect(rainLP.connects).toEqual([rainGain]);
    expect(rainGain.connects).toEqual([rainMod]);
    expect(rainMod.connects).toEqual([input]);
    expect(rainLfo.connects).toEqual([rainLfoDepth]);
    expect(rainLfoDepth.connects.length).toBe(1);
    expect(rainLfoDepth.connects[0]).toBe(rainMod.gain); // LFO 调的是增益参数（乘性）
    expect(snowSrc.connects).toEqual([snowLP]);
    expect(snowLP.connects).toEqual([snowGain]);
    expect(snowGain.connects).toEqual([input]);
    expect(windSrc.connects).toEqual([windHP]);
    expect(windHP.connects).toEqual([windLP]);
    expect(windLP.connects).toEqual([windGain]);
    expect(windGain.connects).toEqual([windMod]);
    expect(windMod.connects).toEqual([input]);
    expect(windLfo.connects).toEqual([windLfoDepth]);
    expect(windLfoDepth.connects.length).toBe(1);
    expect(windLfoDepth.connects[0]).toBe(windMod.gain);
    expect(h.calls.length).toBe(0); // 建图不发任何参数调度（起手静音，首次 update 才平滑调参）
    sc.dispose();
    await bus.dispose();
  });
});

describe('WeatherSoundscape 调参与生命周期（转移 / 活性 / 终态）', () => {
  it('update：恰好 8 次 setTargetAtTime，目标 = 纯映射值，时间 = ctx.currentTime，无负值/非有限', async () => {
    const { h, bus, sc, own } = await startedHarness();
    const rainHP = own[1];
    const rainLP = own[2];
    const rainGain = own[3];
    const rainMod = own[4];
    const snowGain = own[9];
    const windLP = own[12];
    const windGain = own[13];
    const windMod = own[14];
    const windLfo = own[15];
    const windLfoDepth = own[16];
    h.setTime(2.5);
    const from = h.calls.length;
    sc.update({ rainIntensity: 1, snowIntensity: 0.6, windSpeedMs: 12, gustMs: 7 });
    const recent = h.calls.slice(from);
    expect(recent.length).toBe(8);
    for (const c of recent) {
      expect(c.method).toBe('setTargetAtTime');
      expect(c.time).toBe(2.5);
      expect(Number.isFinite(c.value!)).toBe(true);
      expect(c.value!).toBeGreaterThanOrEqual(0);
    }
    const eff = effectiveWindSpeed(12, 7);
    expect(eff).toBeCloseTo(15.5, 12);
    let c = singleTarget(recent, rainGain, 'gain');
    expect(c.value).toBeCloseTo(rainGainFor(1), 12);
    expect(c.tc).toBe(RAIN_SMOOTHING_SEC);
    c = singleTarget(recent, rainHP, 'frequency');
    expect(c.value).toBeCloseTo(rainHighpassHzFor(1), 12);
    expect(c.tc).toBe(RAIN_SMOOTHING_SEC);
    c = singleTarget(recent, rainLP, 'frequency');
    expect(c.value).toBeCloseTo(rainLowpassHzFor(1), 12);
    expect(c.tc).toBe(RAIN_SMOOTHING_SEC);
    c = singleTarget(recent, snowGain, 'gain');
    expect(c.value).toBeCloseTo(snowGainFor(0.6), 12);
    expect(c.tc).toBe(SNOW_SMOOTHING_SEC);
    c = singleTarget(recent, windGain, 'gain');
    expect(c.value).toBeCloseTo(windGainFor(eff), 12);
    expect(c.value).toBeGreaterThan(windGainFor(12)); // 阵风 7 m/s 抬高有效风速 → 更大风噪
    expect(c.tc).toBe(WIND_SMOOTHING_SEC);
    c = singleTarget(recent, windLP, 'frequency');
    expect(c.value).toBeCloseTo(windLowpassHzFor(eff), 12);
    expect(c.tc).toBe(WIND_SMOOTHING_SEC);
    c = singleTarget(recent, windLfo, 'frequency');
    expect(c.value).toBeCloseTo(windLfoHzFor(eff), 12);
    expect(c.tc).toBe(WIND_SMOOTHING_SEC);
    c = singleTarget(recent, windLfoDepth, 'gain');
    expect(c.value).toBeCloseTo(windGustDepthFor(12, 7), 12);
    expect(c.tc).toBe(WIND_SMOOTHING_SEC);
    // 调制增益（rainMod / windMod）与噪声源 / 缓冲不参与参数调度
    expect(h.calls.filter((x) => x.node === rainMod || x.node === windMod).length).toBe(0);
    // 归零：增益目标 0（静音），截频 / LFO 回缺省
    h.setTime(5);
    const from2 = h.calls.length;
    sc.update({ rainIntensity: 0, snowIntensity: 0, windSpeedMs: 0 });
    const r2 = h.calls.slice(from2);
    expect(r2.length).toBe(8);
    for (const x of r2) expect(x.time).toBe(5);
    expect(singleTarget(r2, rainGain, 'gain').value).toBe(0);
    expect(singleTarget(r2, snowGain, 'gain').value).toBe(0);
    expect(singleTarget(r2, windGain, 'gain').value).toBe(0);
    expect(singleTarget(r2, rainHP, 'frequency').value).toBe(rainHighpassHzFor(0));
    expect(singleTarget(r2, rainLP, 'frequency').value).toBe(rainLowpassHzFor(0));
    expect(singleTarget(r2, windLP, 'frequency').value).toBe(windLowpassHzFor(0));
    expect(singleTarget(r2, windLfo, 'frequency').value).toBe(windLfoHzFor(0));
    expect(singleTarget(r2, windLfoDepth, 'gain').value).toBe(windGustDepthFor(0, 0));
    // 非法 / 缺失输入：不抛错、全部有限非负、等效于全 0
    h.setTime(6);
    const from3 = h.calls.length;
    expect(() => sc.update({ rainIntensity: Number.NaN, snowIntensity: -1, windSpeedMs: -5, gustMs: Number.NaN })).not.toThrow();
    expect(() => sc.update(undefined as unknown as WeatherSoundscapeState)).not.toThrow();
    const r3 = h.calls.slice(from3);
    expect(r3.length).toBe(16);
    for (const x of r3) {
      expect(Number.isFinite(x.value!)).toBe(true);
      expect(x.value!).toBeGreaterThanOrEqual(0);
      expect(x.time).toBe(6);
    }
    const r3a = r3.slice(0, 8);
    const r3b = r3.slice(8);
    expect(singleTarget(r3a, windGain, 'gain').value).toBe(0);
    expect(singleTarget(r3a, rainGain, 'gain').value).toBe(0);
    expect(singleTarget(r3a, snowGain, 'gain').value).toBe(0);
    expect(singleTarget(r3a, rainHP, 'frequency').value).toBe(rainHighpassHzFor(0));
    expect(singleTarget(r3b, windGain, 'gain').value).toBe(0);
    expect(singleTarget(r3b, rainHP, 'frequency').value).toBe(rainHighpassHzFor(0));
    // 越界输入钳到上限：等效于 (1, 1, 60, 60)
    h.setTime(7);
    const from4 = h.calls.length;
    sc.update({ rainIntensity: 5, snowIntensity: 2, windSpeedMs: 500, gustMs: 500 });
    const r4 = h.calls.slice(from4);
    expect(r4.length).toBe(8);
    expect(singleTarget(r4, rainGain, 'gain').value).toBe(rainGainFor(1));
    expect(singleTarget(r4, snowGain, 'gain').value).toBe(snowGainFor(1));
    expect(singleTarget(r4, windGain, 'gain').value).toBe(windGainFor(WIND_INPUT_MAX_MS));
    expect(singleTarget(r4, windLP, 'frequency').value).toBe(windLowpassHzFor(WIND_INPUT_MAX_MS));
    expect(singleTarget(r4, windLfo, 'frequency').value).toBe(windLfoHzFor(WIND_INPUT_MAX_MS));
    expect(singleTarget(r4, windLfoDepth, 'gain').value).toBe(windGustDepthFor(WIND_INPUT_MAX_MS, WIND_INPUT_MAX_MS));
    // 阵风可选：省略 gustMs 等效 gustMs = 0
    h.setTime(8);
    const from5 = h.calls.length;
    sc.update({ rainIntensity: 0.3, snowIntensity: 0.2, windSpeedMs: 8 });
    const r5 = h.calls.slice(from5);
    expect(r5.length).toBe(8);
    expect(singleTarget(r5, windGain, 'gain').value).toBe(windGainFor(8));
    expect(singleTarget(r5, windLfoDepth, 'gain').value).toBe(windGustDepthFor(8, 0));
    sc.dispose();
    await bus.dispose();
  });

  it('start() 并发幂等：共享同一 Promise，只建一次图、只 resume 一次', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const sc = new WeatherSoundscape(bus);
    const p1 = sc.start();
    const p2 = sc.start();
    expect(p2).toBe(p1);
    await Promise.all([p1, p2]);
    expect(sc.started).toBe(true);
    expect(h.counts.factory).toBe(1);
    expect(h.counts.resume).toBe(1);
    expect(h.buffers.length).toBe(2);
    expect(h.created.length).toBe(2 + 17);
    await sc.start();
    expect(h.created.length).toBe(2 + 17);
    expect(h.buffers.length).toBe(2);
    sc.dispose();
    await bus.dispose();
  });

  it('dispose 幂等：停 5 个可停源/LFO、断开 17 个节点；之后 update/start 均 no-op 且不抛错', async () => {
    const { h, bus, sc, own } = await startedHarness();
    h.setTime(1);
    sc.update({ rainIntensity: 0.8, snowIntensity: 0.3, windSpeedMs: 10, gustMs: 3 });
    const callsBefore = h.calls.length;
    const createdBefore = h.created.length;
    sc.dispose();
    expect(sc.disposed).toBe(true);
    expect(sc.started).toBe(false);
    for (const i of [0, 5, 7, 10, 15]) expect(own[i].stoppedAt.length).toBe(1); // 3 源 + 2 LFO
    for (const i of [1, 2, 3, 4, 6, 8, 9, 11, 12, 13, 14, 16]) expect(own[i].stoppedAt.length).toBe(0);
    for (const n of own) expect(n.disconnectCount).toBe(1);
    sc.dispose(); // 幂等：不重复 stop / disconnect
    for (const i of [0, 5, 7, 10, 15]) expect(own[i].stoppedAt.length).toBe(1);
    for (const n of own) expect(n.disconnectCount).toBe(1);
    // 终态：update 不抛错、不产生任何调度；start 解析为 undefined、不重建
    expect(() => sc.update({ rainIntensity: 1, snowIntensity: 1, windSpeedMs: 30, gustMs: 10 })).not.toThrow();
    expect(() => sc.update(undefined as unknown as WeatherSoundscapeState)).not.toThrow();
    await expect(sc.start()).resolves.toBeUndefined();
    expect(h.calls.length).toBe(callsBefore);
    expect(h.created.length).toBe(createdBefore);
    expect(h.buffers.length).toBe(2);
    expect(sc.started).toBe(false);
    await bus.dispose();
  });

  it('dispose 先于 start / start 挂起期间 dispose：均不建图，start 安全收尾', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const sc = new WeatherSoundscape(bus);
    sc.dispose();
    await expect(sc.start()).resolves.toBeUndefined();
    expect(h.counts.factory).toBe(0);
    expect(h.created.length).toBe(0);
    expect(sc.disposed).toBe(true);
    await bus.dispose();

    // start 挂在 bus.resume() 上时 dispose：resume 放行后 _doStart 见 _disposed 直接返回，不建图
    let release!: () => void;
    h.hold.resumeGate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const bus2 = new AudioBus({ contextFactory: h.contextFactory }); // 复用同一假 ctx
    const sc2 = new WeatherSoundscape(bus2);
    const p = sc2.start();
    const mark = h.created.length; // 此刻仅总线 masterGain + compressor（AudioBus._ensureContext 同步建）
    expect(sc2.started).toBe(false);
    sc2.dispose();
    release();
    await p;
    expect(sc2.started).toBe(false);
    expect(h.created.length).toBe(mark);
    expect(h.buffers.length).toBe(0);
    await expect(sc2.start()).resolves.toBeUndefined();
    expect(h.created.length).toBe(mark);
    await bus2.dispose();
  });
});
