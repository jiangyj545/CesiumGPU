import { afterEach, describe, expect, it, vi } from 'vitest';
import { AudioBus } from '../../src/audio/AudioBus';
import {
  ThunderSynth,
  THUNDER_ABSORPTION_M,
  THUNDER_AUDIBLE_GAIN_FLOOR,
  THUNDER_CUTOFF_DECAY_M,
  THUNDER_CUTOFF_FAR_HZ,
  THUNDER_CUTOFF_NEAR_HZ,
  THUNDER_DEFAULT_SEED,
  THUNDER_DISTANCE_REF_M,
  THUNDER_ENVELOPE_CURVE_HZ,
  THUNDER_MAX_CONCURRENT,
  THUNDER_MAX_DURATION_SEC,
  THUNDER_MIN_DURATION_SEC,
  THUNDER_NOISE_BUFFER_SEC,
  THUNDER_PEAK_GAIN,
  THUNDER_RUMBLE_CUTOFF_MAX_HZ,
  THUNDER_RUMBLE_CUTOFF_MIN_HZ,
  THUNDER_SPEED_OF_SOUND_MPS,
  crackLevelFor,
  crackTailCutoffHz,
  delaySec,
  envelopeDurationSec,
  gainForDistance,
  lowpassCutoffHz,
  rumbleCutoffHz,
  rumbleLevelFor,
  sanitizeStrength,
  synthesizeThunderNoise,
  thunderEnvelope,
  thunderPeakGain,
} from '../../src/audio/ThunderSynth';

/**
 * ThunderSynth 纯逻辑 + 假 AudioContext 节点图测试（node 环境，无真实 WebAudio）。
 *
 * 六属性清单（测试名 / 断言分组里逐项注明）：
 * - 状态：构造后总线无上下文、本类无节点；play 后进入「延迟中」或「发声」；
 * - 转移：play →（延迟 setTimeout）→ 建节点发声 → onended 回收；dispose 取消延迟并停掉在响的雷；
 * - 前置条件：总线已 resume 且 running、strength>0、距离有限；不满足时安全 no-op 或钳制；
 * - 后置条件：一次发声恰好 1 缓冲源 + 2 低通 + 3 增益；延迟雷在 delaySec×1000 ms 后才建节点；
 * - 不变量：延迟 = d/343、包络时长 ∈ [2,6] s、增益 ∈ [0, PEAK] 且随距离单调减 / 随强度单调增、
 *   截频越远越低、包络曲线 ∈ [0,1] 且首尾为 0；
 * - 活性：排程的延迟雷在时间推进后必然触发一次；dispose 后永远不再触发。
 */

interface ParamCall {
  node: FakeNode;
  param: string;
  method: string;
  value?: number;
  curve?: Float32Array;
  time: number;
  duration?: number;
  tc?: number;
}

interface FakeParam {
  value: number;
  setValueAtTime(v: number, t: number): FakeParam;
  setTargetAtTime(v: number, t: number, tc: number): FakeParam;
  exponentialRampToValueAtTime(v: number, t: number): FakeParam;
  linearRampToValueAtTime(v: number, t: number): FakeParam;
  setValueCurveAtTime(curve: Float32Array, t: number, d: number): FakeParam;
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
  onended: (() => void) | null;
  started: boolean;
  startedAt: number[];
  stopped: boolean;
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

/** 记录型假 AudioContext：统计工厂调用、节点创建、AudioParam 调度、缓冲写入。 */
function makeHarness() {
  const created: FakeNode[] = [];
  const calls: ParamCall[] = [];
  const buffers: FakeBuffer[] = [];
  const counts = { factory: 0, resume: 0, close: 0 };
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
      setValueCurveAtTime: (curve, t, d) => {
        calls.push({ node, param, method: 'setValueCurveAtTime', curve, time: t, duration: d });
        p.value = curve[curve.length - 1];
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
      onended: null,
      started: false,
      startedAt: [],
      stopped: false,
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
      start(t = 0) {
        node.started = true;
        node.startedAt.push(t);
      },
      stop(t = 0) {
        node.stopped = true;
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
    contextFactory: () => {
      counts.factory += 1;
      return ctx;
    },
    setTime: (t: number) => {
      now = t;
    },
  };
}

/** 取某节点某参数的调度记录（按调用序）。 */
function paramCalls(calls: ParamCall[], node: FakeNode, param: string): ParamCall[] {
  return calls.filter((c) => c.node === node && c.param === param);
}

afterEach(() => {
  vi.useRealTimers();
});

describe('ThunderSynth 纯函数（不变量 / 后置条件）', () => {
  it('delaySec = 距离 / 343（0 / 1000 / 5000 m），负值与 NaN 按 0 m', () => {
    expect(delaySec(0)).toBe(0);
    expect(delaySec(THUNDER_SPEED_OF_SOUND_MPS)).toBeCloseTo(1, 12);
    expect(delaySec(1000)).toBeCloseTo(1000 / 343, 12);
    expect(delaySec(1000)).toBeCloseTo(2.915452, 5);
    expect(delaySec(5000)).toBeCloseTo(5000 / 343, 12);
    expect(delaySec(5000)).toBeCloseTo(14.577259, 5);
    expect(delaySec(-10)).toBe(0);
    expect(delaySec(Number.NaN)).toBe(0);
    // 不变量：延迟随距离严格单调增
    let prev = -1;
    for (const d of [0, 100, 500, 1000, 3000, 5000, 20000]) {
      const cur = delaySec(d);
      expect(cur).toBeGreaterThan(prev);
      prev = cur;
    }
  });

  it('gainForDistance：0 m → 1，严格单调减并钳 [0,1]，+∞ → 0', () => {
    expect(gainForDistance(0)).toBe(1);
    expect(gainForDistance(-100)).toBe(1);
    expect(gainForDistance(Number.NaN)).toBe(1);
    expect(gainForDistance(1000)).toBeCloseTo(
      1 / ((1 + 1000 / THUNDER_DISTANCE_REF_M) * (1 + 1000 / THUNDER_ABSORPTION_M)),
      12,
    );
    expect(gainForDistance(1000)).toBeCloseTo(0.4102564, 6);
    expect(gainForDistance(Number.POSITIVE_INFINITY)).toBe(0);
    let prev = gainForDistance(0);
    for (const d of [50, 200, 500, 1000, 2000, 5000, 12000, 50000, 1e9]) {
      const cur = gainForDistance(d);
      expect(cur).toBeGreaterThan(0);
      expect(cur).toBeLessThan(prev);
      expect(cur).toBeLessThanOrEqual(1);
      prev = cur;
    }
  });

  it('envelopeDurationSec：恒落 [2, 6] s，随距离与强度单调不减', () => {
    for (const d of [0, 10, 100, 500, 1000, 2500, 5000, 10000, 50000, 1e9, Number.POSITIVE_INFINITY]) {
      for (const s of [0, 0.25, 0.5, 0.75, 1, 5, -3, Number.NaN]) {
        const v = envelopeDurationSec(d, s);
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThanOrEqual(THUNDER_MIN_DURATION_SEC);
        expect(v).toBeLessThanOrEqual(THUNDER_MAX_DURATION_SEC);
      }
    }
    expect(envelopeDurationSec(0)).toBe(THUNDER_MIN_DURATION_SEC);
    expect(envelopeDurationSec(0, 0)).toBe(THUNDER_MIN_DURATION_SEC);
    expect(envelopeDurationSec(5000, 1)).toBeCloseTo(2 + 4 * (1 - Math.exp(-2)), 6);
    // 距离 → 时长单调不减
    let prev = envelopeDurationSec(0, 1);
    for (const d of [100, 500, 1000, 2500, 5000, 10000, 100000]) {
      const cur = envelopeDurationSec(d, 1);
      expect(cur).toBeGreaterThanOrEqual(prev);
      prev = cur;
    }
    // 强度 → 时长单调不减（中距离时可感知）
    expect(envelopeDurationSec(1000, 0)).toBeLessThanOrEqual(envelopeDurationSec(1000, 1));
    expect(envelopeDurationSec(5000, 0.2)).toBeLessThan(envelopeDurationSec(5000, 1));
  });

  it('thunderPeakGain：强度→响度单调增、距离→单调减、钳 [0, THUNDER_PEAK_GAIN]', () => {
    expect(thunderPeakGain(0, 0)).toBe(0);
    expect(thunderPeakGain(1, 0)).toBe(THUNDER_PEAK_GAIN);
    expect(thunderPeakGain(5, 0)).toBe(THUNDER_PEAK_GAIN);
    expect(thunderPeakGain(-2, 0)).toBe(0);
    expect(thunderPeakGain(Number.NaN, 0)).toBe(0);
    expect(thunderPeakGain(1, Number.POSITIVE_INFINITY)).toBe(0);
    let prev = 0;
    for (const s of [0.05, 0.1, 0.25, 0.5, 0.75, 1]) {
      const cur = thunderPeakGain(s, 500);
      expect(cur).toBeGreaterThan(prev);
      expect(cur).toBeLessThanOrEqual(THUNDER_PEAK_GAIN);
      prev = cur;
    }
    prev = thunderPeakGain(1, 0);
    for (const d of [100, 500, 1000, 5000, 20000]) {
      const cur = thunderPeakGain(1, d);
      expect(cur).toBeLessThan(prev);
      expect(cur).toBeGreaterThanOrEqual(0);
      prev = cur;
    }
    // 可听下限按「输出峰值增益」(= THUNDER_PEAK_GAIN × gainForDistance) 比较：
    // THUNDER_PEAK_GAIN = 2.0 时阈界外推到约 440 km（400 km 仍可听，500 km 才低于 THUNDER_AUDIBLE_GAIN_FLOOR，play 不排程）
    expect(thunderPeakGain(1, 5000)).toBeGreaterThan(THUNDER_AUDIBLE_GAIN_FLOOR);
    expect(thunderPeakGain(1, 400000)).toBeGreaterThan(THUNDER_AUDIBLE_GAIN_FLOOR);
    expect(thunderPeakGain(1, 500000)).toBeLessThan(THUNDER_AUDIBLE_GAIN_FLOOR);
    expect(sanitizeStrength(0.5)).toBe(0.5);
    expect(sanitizeStrength(-1)).toBe(0);
    expect(sanitizeStrength(2)).toBe(1);
    expect(sanitizeStrength(Number.NaN)).toBe(0);
    expect(sanitizeStrength(Number.POSITIVE_INFINITY)).toBe(1);
  });
});

/** 曲线最大值下标（等长数组确定性的简单读数）。 */
function argmax(arr: Float32Array): number {
  let best = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[best]) best = i;
  }
  return best;
}

describe('ThunderSynth 纯函数（截频 / 层幅度 / 包络曲线 / 噪声缓冲）', () => {
  it('截频与层幅度：越远越低通（越闷），隆隆层截频恒低于脆响层', () => {
    const ds = [0, 100, 500, 1000, 2000, 5000, 10000, 50000];
    expect(lowpassCutoffHz(0)).toBe(THUNDER_CUTOFF_NEAR_HZ);
    expect(lowpassCutoffHz(Number.POSITIVE_INFINITY)).toBe(THUNDER_CUTOFF_FAR_HZ);
    expect(lowpassCutoffHz(1000)).toBeCloseTo(
      THUNDER_CUTOFF_FAR_HZ + (THUNDER_CUTOFF_NEAR_HZ - THUNDER_CUTOFF_FAR_HZ) * Math.exp(-1000 / THUNDER_CUTOFF_DECAY_M),
      9,
    );
    let lpPrev = Number.POSITIVE_INFINITY;
    let tailPrev = Number.POSITIVE_INFINITY;
    let rumblePrev = Number.POSITIVE_INFINITY;
    for (const d of ds) {
      const lp = lowpassCutoffHz(d);
      const tail = crackTailCutoffHz(d);
      const rum = rumbleCutoffHz(d);
      expect(lp).toBeGreaterThanOrEqual(THUNDER_CUTOFF_FAR_HZ);
      expect(lp).toBeLessThanOrEqual(THUNDER_CUTOFF_NEAR_HZ);
      expect(tail).toBeGreaterThanOrEqual(THUNDER_CUTOFF_FAR_HZ);
      expect(tail).toBeLessThanOrEqual(lp);
      expect(rum).toBeGreaterThanOrEqual(THUNDER_RUMBLE_CUTOFF_MIN_HZ);
      expect(rum).toBeLessThanOrEqual(THUNDER_RUMBLE_CUTOFF_MAX_HZ);
      expect(rum).toBeLessThan(tail);
      expect(lp).toBeLessThanOrEqual(lpPrev);
      expect(tail).toBeLessThanOrEqual(tailPrev);
      expect(rum).toBeLessThanOrEqual(rumblePrev);
      lpPrev = lp;
      tailPrev = tail;
      rumblePrev = rum;
    }
    expect(lowpassCutoffHz(5000)).toBeLessThan(lowpassCutoffHz(1000));
    expect(lowpassCutoffHz(5000)).toBeLessThan(lowpassCutoffHz(0));
    // 层幅度：脆响层越远越弱（→0.25 保底），隆隆层越远越主导（→1）
    expect(crackLevelFor(0)).toBeCloseTo(0.9, 12);
    expect(crackLevelFor(Number.POSITIVE_INFINITY)).toBe(0.25);
    expect(rumbleLevelFor(0)).toBeCloseTo(0.75, 12);
    expect(rumbleLevelFor(Number.POSITIVE_INFINITY)).toBe(1);
    let crackPrev = Number.POSITIVE_INFINITY;
    let rumblePrev2 = -1;
    for (const d of ds) {
      const c = crackLevelFor(d);
      const r = rumbleLevelFor(d);
      expect(c).toBeGreaterThanOrEqual(0.25);
      expect(c).toBeLessThanOrEqual(0.9);
      expect(r).toBeGreaterThanOrEqual(0.75);
      expect(r).toBeLessThanOrEqual(1);
      expect(c).toBeLessThan(crackPrev);
      expect(r).toBeGreaterThan(rumblePrev2);
      crackPrev = c;
      rumblePrev2 = r;
    }
  });

  it('thunderEnvelope：确定性、首尾 0、值域 [0,1]、峰值 1、脆响峰值早于隆隆峰值', () => {
    for (const d of [0, 1000, 5000]) {
      const e1 = thunderEnvelope(1, d);
      const e2 = thunderEnvelope(1, d);
      const dur = envelopeDurationSec(d, 1);
      expect(e1.durationSec).toBeCloseTo(dur, 12);
      const n = Math.max(2, Math.ceil(dur * THUNDER_ENVELOPE_CURVE_HZ) + 1);
      expect(e1.crack.length).toBe(n);
      expect(e1.rumble.length).toBe(n);
      expect(e1.crack[0]).toBe(0);
      expect(e1.crack[n - 1]).toBe(0);
      expect(e1.rumble[0]).toBe(0);
      expect(e1.rumble[n - 1]).toBe(0);
      let cMax = 0;
      let rMax = 0;
      for (let i = 0; i < n; i++) {
        expect(e1.crack[i]).toBe(e2.crack[i]); // 确定性：逐位相同
        expect(e1.rumble[i]).toBe(e2.rumble[i]);
        expect(Number.isFinite(e1.crack[i])).toBe(true);
        expect(Number.isFinite(e1.rumble[i])).toBe(true);
        expect(e1.crack[i]).toBeGreaterThanOrEqual(0);
        expect(e1.crack[i]).toBeLessThanOrEqual(1);
        expect(e1.rumble[i]).toBeGreaterThanOrEqual(0);
        expect(e1.rumble[i]).toBeLessThanOrEqual(1);
        if (e1.crack[i] > cMax) cMax = e1.crack[i];
        if (e1.rumble[i] > rMax) rMax = e1.rumble[i];
      }
      expect(cMax).toBeCloseTo(1, 6);
      expect(rMax).toBeCloseTo(1, 6);
      expect(argmax(e1.crack)).toBeLessThan(argmax(e1.rumble));
    }
  });

  it('synthesizeThunderNoise：确定性、值域 [-0.9,0.9]、非零能量、不同种子去相关', () => {
    expect(THUNDER_DEFAULT_SEED).toBeGreaterThan(0);
    const a = synthesizeThunderNoise(4096, 123);
    const b = synthesizeThunderNoise(4096, 123);
    const c = synthesizeThunderNoise(4096, 124);
    expect(a.length).toBe(4096);
    expect(synthesizeThunderNoise(-5, 1).length).toBe(0);
    let sumSq = 0;
    let peak = 0;
    let diff = 0;
    for (let i = 0; i < a.length; i++) {
      expect(a[i]).toBe(b[i]);
      expect(Number.isFinite(a[i])).toBe(true);
      expect(Math.abs(a[i])).toBeLessThanOrEqual(0.9 + 1e-6);
      sumSq += a[i] * a[i];
      if (Math.abs(a[i]) > peak) peak = Math.abs(a[i]);
      if (a[i] !== c[i]) diff += 1;
    }
    expect(Math.sqrt(sumSq / a.length)).toBeGreaterThan(0.03);
    expect(peak).toBeGreaterThan(0.1);
    expect(diff).toBeGreaterThan(1000);
  });
});

describe('ThunderSynth 节点图（假 AudioContext · 状态 / 转移 / 前置条件 / 后置条件）', () => {
  it('构造不建 context、不建节点；dispose 幂等且之后 play 不抛错', () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const th = new ThunderSynth(bus);
    expect(h.counts.factory).toBe(0);
    expect(bus.context).toBeNull();
    expect(h.created.length).toBe(0);
    expect(h.buffers.length).toBe(0);
    expect(th.activeCount).toBe(0);
    expect(th.pendingCount).toBe(0);
    th.dispose();
    th.dispose(); // 幂等
    expect(() => th.play(1, 0)).not.toThrow();
    expect(() => th.play(1, 5000)).not.toThrow();
    expect(h.counts.factory).toBe(0);
    expect(h.created.length).toBe(0);
    expect(th.activeCount).toBe(0);
    expect(th.pendingCount).toBe(0);
  });

  it('未 resume / suspended 时 play 不抛错且零副作用；resume 后恢复发声', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const th = new ThunderSynth(bus);
    expect(() => th.play(1, 0)).not.toThrow();
    expect(() => th.play(1, 1000)).not.toThrow();
    expect(h.counts.factory).toBe(0);
    expect(h.created.length).toBe(0);
    expect(th.pendingCount).toBe(0);
    expect(th.activeCount).toBe(0);
    await bus.resume();
    await bus.suspend();
    const mark = h.created.length;
    expect(() => th.play(1, 0)).not.toThrow();
    expect(() => th.play(1, 5000)).not.toThrow();
    expect(h.created.length).toBe(mark); // suspended：既不立即建节点，也不挂延迟定时器
    expect(th.pendingCount).toBe(0);
    expect(th.activeCount).toBe(0);
    await bus.resume();
    th.play(1, 0);
    expect(h.created.length).toBe(mark + 6);
    expect(th.activeCount).toBe(1);
    expect(th.pendingCount).toBe(0);
    th.dispose();
    expect(th.activeCount).toBe(0);
    await bus.dispose();
  });

  it('即时雷（0 m）：1 缓冲源 + 2 低通 + 3 增益；噪声缓冲惰性生成且二次触雷复用', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const th = new ThunderSynth(bus, { seed: 123 });
    await bus.resume();
    expect(h.buffers.length).toBe(0); // 惰性：resume 后、首次触雷前仍不生成噪声
    h.setTime(4);
    const mark = h.created.length;
    th.play(1, 0);
    const own = h.created.slice(mark);
    expect(own.map((n) => n.kind)).toEqual(['bufferSource', 'biquad', 'gain', 'biquad', 'gain', 'gain']);
    const [src, crackLP, crackGain, rumbleLP, rumbleGain, outGain] = own;
    const dur = envelopeDurationSec(0, 1);
    // 噪声缓冲：立体声、长度覆盖最长包络、左右声道写入不同种子噪声
    expect(h.buffers.length).toBe(1);
    const buf = h.buffers[0];
    const bufLen = Math.ceil(48000 * THUNDER_NOISE_BUFFER_SEC);
    expect(buf.numberOfChannels).toBe(2);
    expect(buf.length).toBe(bufLen);
    expect(buf.sampleRate).toBe(48000);
    expect(src.buffer).toBe(buf);
    expect(src.loop).toBe(false);
    const ref = synthesizeThunderNoise(bufLen, 123);
    let diffLR = 0;
    for (let i = 0; i < 256; i++) {
      expect(buf.channels[0][i]).toBe(ref[i]);
      if (buf.channels[0][i] !== buf.channels[1][i]) diffLR += 1;
    }
    expect(diffLR).toBeGreaterThan(200);
    // 滤波：两只 lowpass；脆响层截频从「亮」指数滑到「闷」，隆隆层恒低
    expect(crackLP.type).toBe('lowpass');
    expect(rumbleLP.type).toBe('lowpass');
    const crackFreq = paramCalls(h.calls, crackLP, 'frequency');
    expect(crackFreq.map((c) => c.method)).toEqual(['setValueAtTime', 'exponentialRampToValueAtTime']);
    expect(crackFreq[0].value).toBeCloseTo(lowpassCutoffHz(0), 9);
    expect(crackFreq[0].time).toBe(4);
    expect(crackFreq[1].value).toBeCloseTo(crackTailCutoffHz(0), 9);
    expect(crackFreq[1].time).toBeCloseTo(4 + dur, 9);
    const rumbleFreq = paramCalls(h.calls, rumbleLP, 'frequency');
    expect(rumbleFreq.map((c) => c.method)).toEqual(['setValueAtTime']);
    expect(rumbleFreq[0].value).toBeCloseTo(rumbleCutoffHz(0), 9);
    // 包络曲线：setValueCurveAtTime 一次，时长 = dur，首尾 0，值域 [0,1]，峰值 = 层幅度
    const crackCurve = paramCalls(h.calls, crackGain, 'gain').filter((c) => c.method === 'setValueCurveAtTime');
    const rumbleCurve = paramCalls(h.calls, rumbleGain, 'gain').filter((c) => c.method === 'setValueCurveAtTime');
    expect(crackCurve.length).toBe(1);
    expect(rumbleCurve.length).toBe(1);
    expect(crackCurve[0].time).toBe(4);
    expect(crackCurve[0].duration).toBeCloseTo(dur, 9);
    expect(rumbleCurve[0].duration).toBeCloseTo(dur, 9);
    const cv = crackCurve[0].curve!;
    const rv = rumbleCurve[0].curve!;
    expect(cv.length).toBe(Math.max(2, Math.ceil(dur * THUNDER_ENVELOPE_CURVE_HZ) + 1));
    expect(cv[0]).toBe(0);
    expect(cv[cv.length - 1]).toBe(0);
    expect(rv[0]).toBe(0);
    expect(rv[rv.length - 1]).toBe(0);
    let cvMax = 0;
    for (const v of cv) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
      if (v > cvMax) cvMax = v;
    }
    let rvMax = 0;
    for (const v of rv) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
      if (v > rvMax) rvMax = v;
    }
    expect(cvMax).toBeCloseTo(crackLevelFor(0), 6);
    expect(rvMax).toBeCloseTo(rumbleLevelFor(0), 6);
    // 总输出增益 = 强度 × 距离衰减 × PEAK；起停时间 t0 / t0+dur+0.05
    expect(outGain.gain.value).toBe(thunderPeakGain(1, 0));
    expect(outGain.gain.value).toBe(THUNDER_PEAK_GAIN);
    expect(src.started).toBe(true);
    expect(src.startedAt).toEqual([4]);
    expect(src.stoppedAt).toEqual([4 + dur + 0.05]);
    // 接线：源 → 两路低通 → 各自增益 → outGain → 总线输入
    expect(src.connects.length).toBe(2);
    expect(src.connects[0]).toBe(crackLP);
    expect(src.connects[1]).toBe(rumbleLP);
    expect(crackLP.connects.length).toBe(1);
    expect(crackLP.connects[0]).toBe(crackGain);
    expect(rumbleLP.connects.length).toBe(1);
    expect(rumbleLP.connects[0]).toBe(rumbleGain);
    expect(crackGain.connects.length).toBe(1);
    expect(crackGain.connects[0]).toBe(outGain);
    expect(rumbleGain.connects.length).toBe(1);
    expect(rumbleGain.connects[0]).toBe(outGain);
    expect(outGain.connects.length).toBe(1);
    expect(outGain.connects[0]).toBe(bus.busInput);
    expect(th.activeCount).toBe(1);
    expect(th.pendingCount).toBe(0);
    // 第二声：复用同一噪声缓冲，新建 6 个节点；自然 onended 回收并断开
    const mark2 = h.created.length;
    th.play(0.5, 0);
    const own2 = h.created.slice(mark2);
    expect(own2.length).toBe(6);
    expect(h.buffers.length).toBe(1);
    expect(th.activeCount).toBe(2);
    const src2 = own2[0];
    expect(typeof src2.onended).toBe('function');
    src2.onended!();
    expect(th.activeCount).toBe(1);
    for (const n of own2) expect(n.disconnectCount).toBe(1);
    src2.onended?.();
    expect(th.activeCount).toBe(1);
    // strength=0 / 远到低于可听下限：不建节点
    const mark3 = h.created.length;
    th.play(0, 0);
    th.play(1, 500000);
    expect(h.created.length).toBe(mark3);
    th.dispose();
    expect(th.activeCount).toBe(0);
    expect(src.stopped).toBe(true);
    for (const n of own) expect(n.disconnectCount).toBe(1);
    await bus.dispose();
  });
});

describe('ThunderSynth 延迟排程 / dispose / 并发上限（转移 / 活性）', () => {
  it('延迟雷：delay 前不建节点，到点恰好触发一次；越远越闷越小声', async () => {
    vi.useFakeTimers();
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const th = new ThunderSynth(bus);
    await bus.resume();
    const t = 3;
    h.setTime(t);
    const mark = h.created.length;
    th.play(1, 1000); // 1000 / 343 ≈ 2.915 s
    expect(th.pendingCount).toBe(1);
    expect(th.activeCount).toBe(0);
    expect(h.created.length).toBe(mark);
    vi.advanceTimersByTime(2900);
    expect(h.created.length).toBe(mark);
    expect(th.pendingCount).toBe(1);
    vi.advanceTimersByTime(100); // 累计 3000 ms ≥ 2915.45 ms → 活性：必然触发一次
    expect(h.created.length).toBe(mark + 6);
    expect(th.pendingCount).toBe(0);
    expect(th.activeCount).toBe(1);
    const own = h.created.slice(mark);
    expect(own[0].startedAt).toEqual([t]); // 响起时刻取当时的 ctx.currentTime
    expect(own[0].stoppedAt[0]).toBeCloseTo(t + envelopeDurationSec(1000, 1) + 0.05, 9);
    expect(own[1].frequency.value).toBeCloseTo(crackTailCutoffHz(1000), 9);
    expect(own[3].frequency.value).toBeCloseTo(rumbleCutoffHz(1000), 9);
    expect(own[5].gain.value).toBeCloseTo(thunderPeakGain(1, 1000), 12);
    // 1000 m 比 0 m：更闷（低通截频更低）且更小声
    expect(lowpassCutoffHz(1000)).toBeLessThan(lowpassCutoffHz(0));
    expect(rumbleCutoffHz(1000)).toBeLessThanOrEqual(rumbleCutoffHz(0));
    expect(own[5].gain.value).toBeLessThan(thunderPeakGain(1, 0));
    vi.advanceTimersByTime(10000);
    expect(h.created.length).toBe(mark + 6); // 不会再触发第二次
    // 5000 m ≈ 14.577 s
    const mark2 = h.created.length;
    th.play(0.8, 5000);
    expect(th.pendingCount).toBe(1);
    vi.advanceTimersByTime(14000);
    expect(h.created.length).toBe(mark2);
    vi.advanceTimersByTime(1000);
    expect(h.created.length).toBe(mark2 + 6);
    expect(th.pendingCount).toBe(0);
    expect(th.activeCount).toBe(2);
    const far = h.created.slice(mark2);
    expect(far[0].startedAt).toEqual([t]);
    expect(far[5].gain.value).toBeCloseTo(thunderPeakGain(0.8, 5000), 12);
    expect(far[5].gain.value).toBeLessThan(own[5].gain.value);
    th.dispose();
    expect(th.activeCount).toBe(0);
    await bus.dispose();
  });

  it('dispose 取消延迟中的雷、停掉在响的雷；总线 dispose 后排程到点安全跳过', async () => {
    vi.useFakeTimers();
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const th = new ThunderSynth(bus);
    await bus.resume();
    const busMark = h.created.length;
    th.play(1, 0); // 在响
    const mark = h.created.length;
    th.play(1, 2000); // 延迟中（≈ 5.83 s）
    expect(th.activeCount).toBe(1);
    expect(th.pendingCount).toBe(1);
    th.dispose();
    expect(th.activeCount).toBe(0);
    expect(th.pendingCount).toBe(0);
    const active = h.created.slice(busMark, mark);
    expect(active.length).toBe(6);
    expect(active[0].stoppedAt.length).toBeGreaterThanOrEqual(2); // 预排 stop + dispose 立即 stop
    for (const n of active) expect(n.disconnectCount).toBe(1);
    vi.advanceTimersByTime(30000);
    expect(h.created.length).toBe(mark); // 已取消的延迟雷永不触发
    th.dispose(); // 幂等
    th.play(1, 0);
    expect(h.created.length).toBe(mark);
    expect(th.activeCount).toBe(0);
    await bus.dispose();

    // 总线先 dispose：延迟中的雷到点时 ctx 已 closed / 总线 context 为 null → 安全跳过
    const h2 = makeHarness();
    const bus2 = new AudioBus({ contextFactory: h2.contextFactory });
    const th2 = new ThunderSynth(bus2);
    await bus2.resume();
    const mark2 = h2.created.length;
    th2.play(1, 1000);
    expect(th2.pendingCount).toBe(1);
    await bus2.dispose();
    expect(() => vi.advanceTimersByTime(5000)).not.toThrow();
    expect(h2.created.length).toBe(mark2);
    expect(th2.pendingCount).toBe(0);
    expect(th2.activeCount).toBe(0);
    expect(() => th2.play(1, 0)).not.toThrow();
    expect(h2.created.length).toBe(mark2);
    th2.dispose();
  });

  it('并发上限：在响 + 延迟中合计达到上限后丢弃新请求', async () => {
    expect(THUNDER_MAX_CONCURRENT).toBe(8);
    vi.useFakeTimers();
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const th = new ThunderSynth(bus, { maxConcurrent: 2 });
    await bus.resume();
    const mark = h.created.length;
    th.play(1, 0);
    th.play(1, 5000); // 延迟中，占 1 个额度
    expect(th.activeCount).toBe(1);
    expect(th.pendingCount).toBe(1);
    th.play(1, 0); // 已满（1 在响 + 1 延迟）→ 丢弃
    expect(th.activeCount).toBe(1);
    expect(h.created.length).toBe(mark + 6);
    vi.advanceTimersByTime(15000);
    expect(th.activeCount).toBe(2);
    expect(th.pendingCount).toBe(0);
    th.play(1, 0); // 两个都在响 → 丢弃
    expect(th.activeCount).toBe(2);
    expect(h.created.length).toBe(mark + 12);
    th.dispose();
    expect(th.activeCount).toBe(0);
    await bus.dispose();
  });
});
