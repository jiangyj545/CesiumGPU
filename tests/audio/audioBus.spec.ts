import { describe, expect, it } from 'vitest';
import { AudioBus } from '../../src/audio/AudioBus';
import type { SoundFactory } from '../../src/audio/AudioBus';

/**
 * AudioBus 纯逻辑测试（node 环境、无真实 WebAudio）：注入 fake AudioContext
 * （记录型 harness，复刻 underwaterFogUbo.spec 的 mock 手法）+ 可控单调时钟。
 * 覆盖：
 *   1. 惰性创建上下文 + resume 幂等（running 短路、suspend 后 resume 真调用）
 *   2. 主图接线：masterGain → compressor(-10dB / 6:1) → destination
 *   3. token 节流：超并发 / 间隔过短 / 未知名拒绝；ended 回收后额度释放
 *   4. dispose：play 安全拒绝（null）、resume/register 拒绝、幂等
 *   5. 工厂构建失败不污染节流状态、工厂异常上抛不吞错
 */

/** 记录型 fake 音频节点：connect 目的地记录 + AudioParam 值 + ended 触发口。 */
interface FakeNode {
  label: string;
  /** connect() 目的地记录（按调用序）。 */
  connects: unknown[];
  gain?: { value: number };
  threshold?: { value: number };
  ratio?: { value: number };
  /** buffer source 的结束触发口（测试侧驱动 ended promise resolve）。 */
  onended?: (() => void) | null;
  connect(dest: unknown): unknown;
  start(): void;
  stop(): void;
}

/** 记录型 fake AudioContext harness：记录工厂调用数、resume/suspend/close 次数、节点图与压缩器参数。 */
function makeHarness() {
  const counts = { factory: 0, resume: 0, suspend: 0, close: 0 };
  const created: FakeNode[] = [];
  let state: AudioContextState = 'suspended';

  const makeNode = (label: string): FakeNode => {
    const node: FakeNode = {
      label,
      connects: [],
      connect: (dest) => {
        node.connects.push(dest);
        return dest;
      },
      start: () => {},
      stop: () => {},
    };
    created.push(node);
    return node;
  };

  const destination = makeNode('destination');
  const ctx = {
    get state() {
      return state;
    },
    resume: async () => {
      if (state === 'closed') throw new Error('cannot resume closed context');
      counts.resume += 1;
      state = 'running';
    },
    suspend: async () => {
      counts.suspend += 1;
      state = 'suspended';
    },
    close: async () => {
      counts.close += 1;
    },
    // 图输出端:主图接线的终点(AudioBus 调 compressor.connect(ctx.destination))
    destination: destination as unknown as AudioDestinationNode,
    // createGain/createDynamicsCompressor 由 AudioBus 主图接线调用,
    // createBufferSource 由声源工厂(测试侧 makeBufferFactory)调用。
    createGain: () => makeNode('masterGain'),
    createDynamicsCompressor: () => {
      const n = makeNode('compressor');
      n.threshold = { value: 0 };
      n.ratio = { value: 1 };
      return n;
    },
    createBufferSource: () => makeNode('bufferSource'),
  } as unknown as AudioContext;

  const contextFactory = () => {
    counts.factory += 1;
    return ctx;
  };

  return { contextFactory, counts, created, destination };
}

/** 可控单调时钟：经 AudioBus 的 now 注入缝驱动间隔检查，确定性推进。 */
function makeClock() {
  let t = 0;
  return {
    now: () => t,
    advance: (ms: number) => {
      t += ms;
    },
  };
}

/** fake buffer source 声源工厂：实例入账本，ended 由 onended 触发。 */
function makeBufferFactory(ledger: { sources: FakeNode[] }): SoundFactory {
  return (ctx, dest) => {
    const src = ctx.createBufferSource() as unknown as FakeNode;
    ledger.sources.push(src);
    src.connect(dest);
    src.start();
    return {
      node: src as unknown as AudioNode,
      ended: new Promise<void>((res) => {
        src.onended = res;
      }),
    };
  };
}

describe('AudioBus WebAudio 音频基座（Saltline 技巧 9/11 基建）', () => {
  it('惰性创建上下文 + resume 幂等:构造不创建;首次 resume 创建一次;running 短路;suspend 后 resume 真调用', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory, now: () => 0 });
    expect(h.counts.factory).toBe(0); // 构造不创建

    await bus.resume();
    expect(h.counts.resume).toBe(1);
    expect(bus.state).toBe('running');

    await bus.resume(); // running 态幂等短路
    expect(h.counts.resume).toBe(1);

    await bus.suspend();
    expect(bus.state).toBe('suspended'); // fake suspend 置 suspended,resume 才会真调用
    await bus.resume(); // suspend 后 resume 真调用
    expect(h.counts.resume).toBe(2);
  });

  it('主图接线:masterGain→compressor(threshold -10dB / ratio 6:1)→destination', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory, now: () => 0 });
    await bus.resume();

    const gain = h.created.find((n) => n.label === 'masterGain')!;
    const comp = h.created.find((n) => n.label === 'compressor')!;
    expect(gain.connects).toContain(comp);
    expect(comp.connects).toContain(h.destination);
    expect(comp.threshold!.value).toBe(-10);
    expect(comp.ratio!.value).toBe(6);
  });

  it('token 节流：超并发拒绝 → ended 回收释放额度 → 间隔过短拒绝 → 过间隔放行 → 未知名拒绝', async () => {
    const h = makeHarness();
    const clock = makeClock();
    const bus = new AudioBus({ contextFactory: h.contextFactory, now: clock.now });
    await bus.resume();

    const sources: FakeNode[] = [];
    bus.register('shot', makeBufferFactory({ sources }));

    // 并发额度：maxConcurrent=1 → 第二实例拒绝（active=1 ≥ 1）
    const n1 = bus.play('shot', { maxConcurrent: 1, minIntervalMs: 0 });
    expect(n1 !== null).toBe(true);
    expect(bus.play('shot', { maxConcurrent: 1, minIntervalMs: 0 })).toBeNull();

    // ended 回收：实例结束后额度释放，可再次播放
    const src1 = sources[0];
    src1.onended!();
    await n1!.ended;
    const n3 = bus.play('shot', { maxConcurrent: 1, minIntervalMs: 0 });
    expect(n3 !== null).toBe(true);

    // 间隔节流：minIntervalMs=1000 → 50ms 后拒绝、1050ms 后放行
    const tickSources: FakeNode[] = [];
    bus.register('tick', makeBufferFactory({ sources: tickSources }));
    const ta = bus.play('tick', { maxConcurrent: 8, minIntervalMs: 1000 });
    expect(ta !== null).toBe(true);
    clock.advance(50);
    expect(bus.play('tick', { maxConcurrent: 8, minIntervalMs: 1000 })).toBeNull();
    clock.advance(1000);
    const tb = bus.play('tick', { maxConcurrent: 8, minIntervalMs: 1000 });
    expect(tb !== null).toBe(true);

    // 未知名 → 策略拒绝
    expect(bus.play('ghost')).toBeNull();
  });

  it('dispose：play 安全拒绝（null）、resume/register 拒绝、close 恰一次、幂等', async () => {
    const h = makeHarness();
    const bus = new AudioBus({ contextFactory: h.contextFactory, now: () => 0 });
    const sources: FakeNode[] = [];
    bus.register('shot', makeBufferFactory({ sources }));
    await bus.resume();
    await bus.dispose();
    expect(h.counts.close).toBe(1);
    expect(bus.state).toBe('closed');
    expect(bus.play('shot')).toBeNull();
    await expect(bus.resume()).rejects.toThrow(/dispose/);
    expect(() => bus.register('x', () => null)).toThrow(/dispose/);
    await bus.dispose(); // 幂等：重复 dispose 安全
    expect(h.counts.close).toBe(1); // close 不被重复调用
  });

  it('工厂边界：构建失败不计播放（同名声源重注册后同刻可播）、异常上抛不吞错', async () => {
    const h = makeHarness();
    const clock = makeClock();
    const bus = new AudioBus({ contextFactory: h.contextFactory, now: clock.now });
    await bus.resume();

    // 构建失败（工厂返回 null）：play 返回 null 且不写节流状态——同名声源重新注册为
    // 有效工厂后，同一时刻、同样 minIntervalMs=100 的间隔约束下仍能立即播放
    const sources: FakeNode[] = [];
    bus.register('flaky', () => null);
    expect(bus.play('flaky', { minIntervalMs: 100 })).toBeNull();
    bus.register('flaky', makeBufferFactory({ sources }));
    expect(bus.play('flaky', { minIntervalMs: 100 }) !== null).toBe(true);

    // 工厂抛异常：原样上抛（不静默吞错），节流状态同样不动
    const boom = new Error('boom');
    bus.register('boom', () => {
      throw boom;
    });
    expect(() => bus.play('boom')).toThrow(boom);
  });
});
