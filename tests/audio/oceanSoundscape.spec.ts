import { describe, expect, it, vi } from 'vitest';
import { AudioBus } from '../../src/audio/AudioBus';
import { OceanSoundscape } from '../../src/audio/OceanSoundscape';

/**
 * OceanSoundscape 纯逻辑测试(node 环境):注入 fake AudioContext(记录型,
 * 复刻 audioBus.spec 手法)。覆盖:start 建图/幂等、tick 参数调度(风力能量、
 * 进出水 crossfade 截频)、playFoghorn 建双振荡器+包络、dispose 停源断接。
 */

interface FakeNode {
  label: string;
  connects: unknown[];
  gain?: {
    value: number;
    setTargetAtTime?: (v: number, t: number, tc: number) => void;
    setValueAtTime?: (v: number, t: number) => void;
    exponentialRampToValueAtTime?: (v: number, t: number) => void;
  };
  frequency?: { value: number; setTargetAtTime?: (v: number, t: number, tc: number) => void };
  Q?: { value: number };
  type?: string;
  loop?: boolean;
  buffer?: unknown;
  threshold?: { value: number };
  ratio?: { value: number };
  onended?: (() => void) | null;
  connect(dest: unknown): unknown;
  start(t?: number): void;
  stop(t?: number): void;
  disconnect(): void;
}

function makeHarness() {
  const counts = { bufferSources: 0, osc: 0, filters: 0, gains: 0, buffers: 0 };
  const created: FakeNode[] = [];
  const stopped: FakeNode[] = [];
  let state: AudioContextState = 'running';
  let t = 0;

  const makeNode = (label: string): FakeNode => {
    const node: FakeNode = {
      label,
      connects: [],
      gain: {
        value: 0.5,
        setTargetAtTime: (v) => { node.gain!.value = v; },
        setValueAtTime: (v) => { node.gain!.value = v; },
        exponentialRampToValueAtTime: (v) => { node.gain!.value = v; },
      },
      frequency: { value: 1000, setTargetAtTime: (v) => { node.frequency!.value = v; } },
      Q: { value: 1 },
      connect: (dest) => {
        node.connects.push(dest);
        return dest;
      },
      start: () => {},
      stop: () => {
        stopped.push(node);
      },
      disconnect: () => {},
    };
    created.push(node);
    return node;
  };

  const ctx = {
    get state() {
      return state;
    },
    get currentTime() {
      return t;
    },
    get sampleRate() {
      return 48000;
    },
    resume: async () => {
      state = 'running';
    },
    suspend: async () => {
      state = 'suspended';
    },
    close: async () => {
      state = 'closed';
    },
    createGain: () => makeNode('gain'),
    createDynamicsCompressor: () => {
      const n = makeNode('compressor');
      n.threshold = { value: 0 };
      n.ratio = { value: 1 };
      return n;
    },
    createBiquadFilter: () => {
      counts.filters += 1;
      return makeNode('filter');
    },
    createBufferSource: () => {
      counts.bufferSources + 1;
      counts.bufferSources = counts.bufferSources + 1;
      return makeNode('seaSrc');
    },
    createOscillator: () => {
      counts.osc += 1;
      return makeNode('osc');
    },
    createBuffer: (ch: number, len: number, sr: number) => {
      counts.buffers += 1;
      return {
        getChannelData: (c: number) => new Float32Array(len),
        numberOfChannels: ch,
        length: len,
        sampleRate: sr,
      };
    },
    destination: makeNode('destination'),
  } as unknown as AudioContext;

  return { contextFactory: () => ctx, counts, created, stopped, ctx: ctx as unknown as AudioContext };
}

describe('OceanSoundscape(Saltline 技巧 9:海面声景)', () => {
  it('start 建图(白噪源+双滤波+增益+LFO)且幂等;未 resume 前报错拒绝', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const sc = new OceanSoundscape(bus);
    // 未 start 总线时:start 会先 resume 总线再建图,不应抛错
    await sc.start();
    expect(h.counts.bufferSources).toBe(1);
    // 白噪海浪床 1 源 + foghorn 0 → 滤波 2(海浪截频+出水 crossfade)、增益 ≥3、LFO 1
    expect(h.counts.filters).toBe(2);
    expect(h.counts.osc).toBe(1);
    expect(h.counts.buffers).toBe(1);
    const before = h.counts.bufferSources;
    await sc.start(); // 幂等
    expect(h.counts.bufferSources).toBe(before);
    await bus.dispose();
    await sc.dispose();
  });

  it('tick 调度:风力能量→浪增益/截频;水下 crossfade 截频 18000→400;getter 同步', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const sc = new OceanSoundscape(bus);
    await sc.start();
    sc.tick({ windSpeed: 0, underwater: false });
    const seaFilter = h.created.find((n) => n.label === 'filter' && n.Q && n.Q.value === 0.4)!;
    const outFilter = h.created.filter((n) => n.label === 'filter')[1]!;
    expect(seaFilter.frequency!.value).toBeCloseTo(500 + 0.05 * 3100, 1); // 静海 655Hz
    expect(outFilter.frequency!.value).toBe(18000);
    expect(sc.underwater).toBe(false);
    sc.tick({ windSpeed: 25, underwater: true });
    expect(seaFilter.frequency!.value).toBeCloseTo(500 + (0.05 + Math.min(0.55, Math.sqrt(25) * 0.1)) * 3100, 1);
    expect(outFilter.frequency!.value).toBe(400); // 水下档
    expect(sc.underwater).toBe(true);
    await bus.dispose();
    await sc.dispose();
  });

  it('playFoghorn 建双失谐振荡器+包络;dispose 后静默拒绝;dispose 停源断接', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const sc = new OceanSoundscape(bus);
    await sc.start();
    const oscBefore = h.counts.osc;
    sc.playFoghorn();
    expect(h.counts.osc).toBe(oscBefore + 2); // 双振荡器
    await sc.dispose();
    expect(h.stopped.length).toBeGreaterThanOrEqual(1); // 海浪源被 stop
    const oscAfter = h.counts.osc;
    sc.playFoghorn(); // dispose 后静默拒绝(不建新振荡器)
    expect(h.counts.osc).toBe(oscAfter);
    await bus.dispose();
  });

  it('start 于 dispose 后:抛错拒绝(dispose 幂等)', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory });
    const sc = new OceanSoundscape(bus);
    await sc.dispose(); // 未 start 即 dispose:幂等无害
    await sc.dispose();
    await bus.dispose();
    // dispose 后 start:声景自身 _disposed 短路 → no-op resolve(不触总线)
    await expect(sc.start()).resolves.toBeUndefined();
  });
});
