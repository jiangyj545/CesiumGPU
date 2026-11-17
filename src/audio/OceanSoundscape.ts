/**
 * OceanSoundscape - 海面环境声景(Saltline 技巧 9 提炼:5928 的合成音频
 * 手法——滤波噪声×慢 LFO 涌浪调制 + 程序化一次性事件)。
 *
 * 声学模型(全合成,零音频资产):
 *   海浪床 = 白噪 loop → lowpass(截频随风力) → gain(随风力),涌浪用
 *   慢 LFO(周期 8-12s)同时调制截频与增益,模拟浪涌起伏。
 *   foghorn = 双失谐振荡器 + 慢包络(攻 0.8s/持/释),一次性事件由页面
 *   Scheduler(Saltline 技巧 10)按随机间隔触发。
 *   进出水 = 总输出 lowpass crossfade(水上 18kHz ↔ 水下 400Hz,τ=0.8s,
 *   Saltline rain/rain_interior 同款内外交叉淡化思路)。
 *
 * 依赖注入缝:全部 WebAudio 节点经 AudioBus.context/busInput 获取,
 * 路由进总线(masterGain→compressor→destination)。
 */

import type AudioBus from './AudioBus';

/** tick() 入参:驱动声景的环境状态。 */
export interface OceanSoundscapeTick {
  /** 风速(m/s,≥0)。映射浪高/截频/LFO 速率。 */
  windSpeed: number;
  /** 是否水下(进出水 crossfade 目标)。 */
  underwater: boolean;
}

/** foghorn 的音色参数。 */
export interface FoghornOptions {
  /** 基频 Hz。默认 92(低音雾号)。 */
  freqHz?: number;
  /** 总时长 s。默认 3.2(攻 0.8+持+释)。 */
  durationS?: number;
  /** 峰值增益 0-1。默认 0.16。 */
  peakGain?: number;
}

export class OceanSoundscape {
  private readonly _bus: AudioBus;
  /** 已建节点表(dispose 逐个断开)。 */
  private readonly _nodes: AudioNode[] = [];
  private _seaGain: GainNode | null = null;
  private _seaFilter: BiquadFilterNode | null = null;
  private _seaSrc: AudioBufferSourceNode | null = null;
  private _lfo: OscillatorNode | null = null;
  private _outFilter: BiquadFilterNode | null = null;
  private _started = false;
  private _underwater = false;
  private _disposed = false;

  constructor(bus: AudioBus) {
    this._bus = bus;
  }

  /** resume 总线并建图启动(幂等)。 */
  async start(): Promise<void> {
    if (this._disposed || this._started) return;
    await this._bus.resume();
    const ctx = this._bus.context;
    const input = this._bus.busInput;
    if (!ctx || !input) {
      throw new Error('OceanSoundscape.start: AudioBus 未接线(context/busInput 为 null)');
    }
    this._buildGraph(ctx, input);
    this._started = true;
  }

  /** 对齐环境状态(风力/水下)。每帧或低频轮询调用皆可。 */
  tick(t: OceanSoundscapeTick): void {
    if (this._disposed || !this._started) return;
    const ctx = this._bus.context;
    if (!ctx) return;
    const now = ctx.currentTime;
    const wind = Math.max(0, t.windSpeed);
    // 风力→浪能:0.05 静海基线 + 风速开方档(30m/s 风暴≈0.55)
    const energy = 0.05 + Math.min(0.55, Math.sqrt(wind) * 0.1);
    this._seaGain!.gain.setTargetAtTime(energy, now, 0.6);
    // 截频随浪能:静海 ~500Hz 呢喃,风暴 ~2.2kHz 呼啸
    this._seaFilter!.frequency.setTargetAtTime(500 + energy * 3100, now, 0.6);
    // 涌浪速率随风:8-12s 慢涌 → 强风加快
    this._lfo!.frequency.setTargetAtTime(0.09 + Math.min(0.05, wind * 0.0017), now, 1.5);
    // 进出水 crossfade:水上 18kHz ↔ 水下 400Hz
    this._outFilter!.frequency.setTargetAtTime(t.underwater ? 400 : 18000, now, 0.8);
    this._underwater = t.underwater;
  }

  /** 当前水下标记(tick 最近一次设定)。 */
  get underwater(): boolean {
    return this._underwater;
  }

  /** 一次性 foghorn:双失谐振荡器+慢包络。 */
  playFoghorn(opts: FoghornOptions = {}): void {
    if (this._disposed) return;
    const ctx = this._bus.context;
    const input = this._bus.busInput;
    if (!ctx || !input) return;
    const freq = opts.freqHz ?? 92;
    const dur = opts.durationS ?? 3.2;
    const peak = opts.peakGain ?? 0.16;
    const t0 = ctx.currentTime;
    const oscA = ctx.createOscillator();
    oscA.type = 'sine';
    oscA.frequency.value = freq;
    const oscB = ctx.createOscillator();
    oscB.type = 'sine';
    oscB.frequency.value = freq * Math.pow(2, 3 / 1200);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.exponentialRampToValueAtTime(peak, t0 + 0.8);
    env.gain.setValueAtTime(peak, t0 + 1.4);
    env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    oscA.connect(env);
    oscB.connect(env);
    env.connect(input);
    oscA.start(t0);
    oscA.start(t0);
    oscB.start(t0);
    oscA.stop(t0 + dur + 0.1);
    oscB.stop(t0 + dur + 0.1);
    const done = new Promise<void>((res) => {
      oscA.onended = () => res();
    });
    done.then(
      () => {
        env.disconnect();
      },
      () => {
        try {
          env.disconnect();
        } catch (err) {
          console.error('OceanSoundscape.playFoghorn: 清理失败', err);
        }
      },
    );
  }

  /** dispose:停源、断接全部节点(幂等,不吞错)。 */
  dispose(): void {
    if (this._disposed) return;
    this._disposed = true;
    try {
      this._seaSrc?.stop();
    } catch (err) {
      console.error('OceanSoundscape.dispose: 停海浪源失败', err);
    }
    for (const n of this._nodes) {
      try {
        n.disconnect();
      } catch (err) {
        console.error('OceanSoundscape.dispose: 断接失败', err);
      }
    }
    this._nodes.length = 0;
    this._seaGain = null;
    this._started = false;
  }

  /** 建图:白噪 loop→lowpass→gain→outFilter→bus;LFO 双路调制。 */
  private _buildGraph(ctx: AudioContext, input: AudioNode): void {
    // 2s 白噪 loop buffer(立体声去相关:L/R 独立随机,听感更宽)
    const sr = ctx.sampleRate;
    const buf = ctx.createBuffer(2, sr * 2, sr);
    for (const ch of [0, 1]) {
      const d = buf.getChannelData(ch);
      for (let i = 0; i < d.length; i++) {
        d[i] = Math.random() * 2 - 1;
      }
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 1200;
    filter.Q.value = 0.4;
    const gain = ctx.createGain();
    gain.gain.value = 0.08;
    const outFilter = ctx.createBiquadFilter();
    outFilter.type = 'lowpass';
    outFilter.frequency.value = 18000;
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 0.09;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = 0.03;
    lfo.connect(lfoGain);
    lfoGain.connect(gain.gain);
    const lfoToCut = ctx.createGain();
    lfoToCut.gain.value = 400;
    lfo.connect(lfoToCut);
    lfoToCut.connect(filter.frequency);
    src.connect(filter);
    filter.connect(gain);
    gain.connect(outFilter);
    outFilter.connect(input);
    src.start();
    lfo.start();
    this._seaSrc = src;
    this._seaSrc = src;
    this._seaFilter = filter;
    this._seaGain = gain;
    this._lfo = lfo;
    this._outFilter = outFilter;
    this._nodes.push(src, filter, gain, outFilter, lfo, lfoGain, lfoToCut); // lfoToCut 已在链上,无需字段
  }
}

export default OceanSoundscape;
