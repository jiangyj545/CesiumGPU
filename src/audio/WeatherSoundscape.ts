/**
 * WeatherSoundscape - 天气连续声景（纯 WebAudio 合成，零音频资产）。
 *
 * 大白话：雨声 = 白噪声过「高通 + 低通」两道滤网（雨越大滤网越放开，声音越厚越响）；
 * 风声 = 粉噪声过低通 + 高通（只留「呼」的低频），再用一个很慢的振荡器让它一阵阵起伏
 * （阵风越大起伏越深）；雪声 = 白噪声闷闷的低通轻「沙」。所有参数变化都用
 * setTargetAtTime 平滑趋近，不会咔哒跳变。强度 0 → 对应增益目标 0（静音）。
 *
 * 信号图（start() 时一次建好；全部增益 0 静音起步，update() 起平滑调参）：
 *   whiteNoise ─┬─ rainHP(highpass) → rainLP(lowpass) → rainGain → rainMod → busInput
 *               │     rainLfo(0.43 Hz) → rainLfoDepth(0.16) → rainMod.gain （轻微颗粒起伏）
 *               └─ snowLP(lowpass 1600) → snowGain ───────────────────────→ busInput
 *   pinkNoise  ─── windHP(55 Hz) → windLP(lowpass) → windGain → windMod → busInput
 *                 windLfo(0.18..0.75 Hz) → windLfoDepth(0.22..0.55) → windMod.gain （阵风起伏）
 *
 * 依赖注入缝：只用 AudioBus 的 resume()/context/busInput（同 OceanSoundscape）；
 * 构造不建 context；start() 幂等并负责 bus.resume()；dispose() 幂等。
 * 页面用法：new WeatherSoundscape(bus).start() → 每帧/节流 update({ rainIntensity, ... })。
 */
import type AudioBus from './AudioBus';

/** update() 入参：页面从 WeatherSystem.state() 映射（rainIntensity/snowIntensity 0..1，风速/阵风 m/s）。 */
export interface WeatherSoundscapeState {
  /** 雨强 0..1（WeatherState.rainIntensity）。 */
  rainIntensity: number;
  /** 雪强 0..1（WeatherState.snowIntensity）。 */
  snowIntensity: number;
  /** 平均风速 m/s（WeatherState.windSpeedMs）。 */
  windSpeedMs: number;
  /** 阵风附加风速 m/s（WeatherState.gustMs，可选）：抬高风的瞬时风速与起伏深度。 */
  gustMs?: number;
}

/** 各层最大增益（线性，波 F-A 电平审计定档：雨床给雷/风让峰）。 */
export const RAIN_MAX_GAIN = 0.25;
export const SNOW_MAX_GAIN = 0.14;
export const WIND_MAX_GAIN = 0.3;
/** 雨强→增益指数（小雨更轻、大雨更满）。 */
export const RAIN_GAIN_EXPONENT = 1.3;
/** 雪强→增益指数。 */
export const SNOW_GAIN_EXPONENT = 1.2;
/** 风的饱和风速尺度（m/s）：windGainFor = MAX·(1 − e^(−w/SCALE))，w→∞ 钳到 MAX。 */
export const WIND_GAIN_SCALE_MS = 10;
/** 风速输入钳制上限（m/s）。 */
export const WIND_INPUT_MAX_MS = 60;
/** 雨声高通截频：小雨最「细」1100 Hz → 暴雨放开到 260 Hz（随雨强单调降）。 */
export const RAIN_HIGHPASS_MIN_HZ = 260;
export const RAIN_HIGHPASS_MAX_HZ = 1100;
/** 雨声低通截频：小雨 4200 Hz → 暴雨 12000 Hz（随雨强单调升）。 */
export const RAIN_LOWPASS_MIN_HZ = 4200;
export const RAIN_LOWPASS_MAX_HZ = 12000;
/** 雨声轻微颗粒起伏的 LFO：频率 Hz / 深度（乘性 1±0.16）。 */
export const RAIN_SHIMMER_HZ = 0.43;
export const RAIN_SHIMMER_DEPTH = 0.16;
/** 雪声低通截频与 Q（闷「沙」）。 */
export const SNOW_LOWPASS_HZ = 1600;
export const SNOW_LOWPASS_Q = 0.3;
/** 风声高通截频（去掉次声与直流）与低通截频下限/上限（随风速单调升）。 */
export const WIND_HIGHPASS_HZ = 55;
export const WIND_LOWPASS_MIN_HZ = 180;
export const WIND_LOWPASS_MAX_HZ = 1400;
/** 风起伏 LFO 频率区间（Hz，慢呼吸 → 急阵）。 */
export const WIND_LFO_MIN_HZ = 0.18;
export const WIND_LFO_MAX_HZ = 0.75;
/** 风起伏深度：基础 0.22，阵风越大越深，上限 0.55（乘性 1±depth，恒为正）。 */
export const WIND_LFO_DEPTH_BASE = 0.22;
export const WIND_LFO_DEPTH_MAX = 0.55;
/** 阵风深度半饱和（m/s）：gust/(gust+HALF)。 */
export const WIND_GUST_HALF_MS = 8;
/** 阵风计入瞬时风速的权重（effective = wind + 0.5·gust，钳 [0, WIND_INPUT_MAX_MS]）。 */
export const WIND_GUST_SPEED_WEIGHT = 0.5;
/** setTargetAtTime 平滑时间常数（秒）。 */
export const RAIN_SMOOTHING_SEC = 0.35;
export const SNOW_SMOOTHING_SEC = 0.5;
export const WIND_SMOOTHING_SEC = 0.6;
/** 噪声缓冲时长（秒，循环）：白噪 / 粉噪各 2 s 立体声。 */
export const SOUNDSCAPE_NOISE_SEC = 2;

/** 钳到 [0, 1]；NaN / 负值 → 0，≥1（含 +∞）→ 1。 */
function clamp01Finite(v: number): number {
  if (Number.isNaN(v) || v <= 0) return 0;
  return v >= 1 ? 1 : v;
}

/** 任意运行期输入 → 数字（undefined / 非数字 → 0；保留 ±∞ 交给调用方钳制）。 */
function toNumber(v: unknown): number {
  if (typeof v === 'number') return Number.isNaN(v) ? 0 : v;
  if (v === undefined || v === null) return 0;
  const n = Number(v);
  return Number.isNaN(n) ? 0 : n;
}

/** 雨强→雨声增益：0 → 0，1 → RAIN_MAX_GAIN，单调增；越界 / NaN 安全钳制在 [0, RAIN_MAX_GAIN]。 */
export function rainGainFor(rainIntensity: number): number {
  const r = clamp01Finite(toNumber(rainIntensity));
  return RAIN_MAX_GAIN * Math.pow(r, RAIN_GAIN_EXPONENT);
}

/** 雨强→雨声高通截频（Hz）：雨越大越放开（1100 → 260），单调不增，钳 [MIN, MAX]。 */
export function rainHighpassHzFor(rainIntensity: number): number {
  const r = clamp01Finite(toNumber(rainIntensity));
  return RAIN_HIGHPASS_MAX_HZ - (RAIN_HIGHPASS_MAX_HZ - RAIN_HIGHPASS_MIN_HZ) * r;
}

/** 雨强→雨声低通截频（Hz）：雨越大带宽越宽（4200 → 12000），单调不减，钳 [MIN, MAX]。 */
export function rainLowpassHzFor(rainIntensity: number): number {
  const r = clamp01Finite(toNumber(rainIntensity));
  return RAIN_LOWPASS_MIN_HZ + (RAIN_LOWPASS_MAX_HZ - RAIN_LOWPASS_MIN_HZ) * r;
}

/** 雪强→雪声增益：0 → 0，1 → SNOW_MAX_GAIN，单调增，钳 [0, SNOW_MAX_GAIN]。 */
export function snowGainFor(snowIntensity: number): number {
  const s = clamp01Finite(toNumber(snowIntensity));
  return SNOW_MAX_GAIN * Math.pow(s, SNOW_GAIN_EXPONENT);
}

/** 风速→风增益：0 → 0，饱和趋近 WIND_MAX_GAIN；单调增，钳 [0, WIND_MAX_GAIN]（NaN/负值 → 0）。 */
export function windGainFor(windSpeedMs: number): number {
  const w = toNumber(windSpeedMs);
  if (w <= 0) return 0;
  const capped = Math.min(w, WIND_INPUT_MAX_MS);
  const g = WIND_MAX_GAIN * (1 - Math.exp(-capped / WIND_GAIN_SCALE_MS));
  return Math.min(WIND_MAX_GAIN, Math.max(0, g));
}

/** 风速→风声低通截频（Hz）：180 → 1400 饱和；单调不减，钳 [WIND_LOWPASS_MIN_HZ, WIND_LOWPASS_MAX_HZ]。 */
export function windLowpassHzFor(windSpeedMs: number): number {
  const w = toNumber(windSpeedMs);
  const capped = w <= 0 ? 0 : Math.min(w, WIND_INPUT_MAX_MS);
  const k = 1 - Math.exp(-capped / WIND_GAIN_SCALE_MS);
  const f = WIND_LOWPASS_MIN_HZ + (WIND_LOWPASS_MAX_HZ - WIND_LOWPASS_MIN_HZ) * k;
  return Math.min(WIND_LOWPASS_MAX_HZ, Math.max(WIND_LOWPASS_MIN_HZ, f));
}

/** 风速→风起伏 LFO 频率（Hz）：0.18 → 0.75 饱和；单调不减，钳 [WIND_LFO_MIN_HZ, WIND_LFO_MAX_HZ]。 */
export function windLfoHzFor(windSpeedMs: number): number {
  const w = toNumber(windSpeedMs);
  const capped = w <= 0 ? 0 : Math.min(w, WIND_INPUT_MAX_MS);
  const k = 1 - Math.exp(-capped / WIND_GAIN_SCALE_MS);
  const f = WIND_LFO_MIN_HZ + (WIND_LFO_MAX_HZ - WIND_LFO_MIN_HZ) * k;
  return Math.min(WIND_LFO_MAX_HZ, Math.max(WIND_LFO_MIN_HZ, f));
}

/** 阵风 → 有效风速（m/s）= wind + 0.5·gust，钳 [0, WIND_INPUT_MAX_MS]；NaN / 负值按 0。 */
export function effectiveWindSpeed(windSpeedMs: number, gustMs = 0): number {
  const w = Math.max(0, toNumber(windSpeedMs));
  const g = Math.max(0, toNumber(gustMs));
  return Math.min(WIND_INPUT_MAX_MS, Math.max(0, w + g * WIND_GUST_SPEED_WEIGHT));
}

/** 风的起伏深度（0..1，乘性 ±depth）：基础 0.22，风速与阵风越大越深，钳 [BASE, MAX]。 */
export function windGustDepthFor(windSpeedMs: number, gustMs = 0): number {
  const w = toNumber(windSpeedMs);
  const g = toNumber(gustMs);
  const windPart = (1 - Math.exp(-(w <= 0 ? 0 : Math.min(w, WIND_INPUT_MAX_MS)) / WIND_GAIN_SCALE_MS)) * 0.5;
  const gustPart = g <= 0 ? 0 : Math.min(g, WIND_INPUT_MAX_MS) / (Math.min(g, WIND_INPUT_MAX_MS) + WIND_GUST_HALF_MS);
  const k = Math.max(windPart, gustPart);
  const raw = WIND_LFO_DEPTH_BASE + (WIND_LFO_DEPTH_MAX - WIND_LFO_DEPTH_BASE) * k;
  return Math.min(WIND_LFO_DEPTH_MAX, Math.max(WIND_LFO_DEPTH_BASE, raw));
}

/** 消毒后的内部状态（rain / snow ∈ [0,1]，wind / gust ≥ 0）。 */
interface SanitizedSoundscapeState {
  rain: number;
  snow: number;
  wind: number;
  gust: number;
}

function sanitizeState(state: WeatherSoundscapeState | null | undefined): SanitizedSoundscapeState {
  return {
    rain: clamp01Finite(toNumber(state?.rainIntensity)),
    snow: clamp01Finite(toNumber(state?.snowIntensity)),
    wind: Math.max(0, toNumber(state?.windSpeedMs)),
    gust: Math.max(0, toNumber(state?.gustMs ?? 0)),
  };
}

/** 白噪声填充（值域 [-1, 1]，立体声左右独立调用 → 去相关）。 */
function fillWhiteNoise(out: Float32Array): void {
  for (let i = 0; i < out.length; i++) out[i] = Math.random() * 2 - 1;
}

/** 粉噪声填充（Paul Kellet 三极点近似，幅度 ≈0.11 系数，值域约 [-1, 1]）。 */
function fillPinkNoise(out: Float32Array): void {
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let b3 = 0;
  let b4 = 0;
  let b5 = 0;
  let b6 = 0;
  for (let i = 0; i < out.length; i++) {
    const white = Math.random() * 2 - 1;
    b0 = 0.99886 * b0 + white * 0.0555179;
    b1 = 0.99332 * b1 + white * 0.0750759;
    b2 = 0.969 * b2 + white * 0.153852;
    b3 = 0.8665 * b3 + white * 0.3104856;
    b4 = 0.55 * b4 + white * 0.5329522;
    b5 = -0.7616 * b5 - white * 0.016898;
    out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
    b6 = white * 0.115926;
  }
}

/**
 * 连续天气声景（雨 / 雪 / 风三层）。状态机：
 * 未启动（构造后零副作用、无节点）→ start() 建图（幂等，并发调用共享同一 Promise）
 * → update() 平滑调参 → dispose() 终态（幂等，之后 start/update 均 no-op）。
 */
export class WeatherSoundscape {
  private readonly _bus: AudioBus;
  /** 本类创建的全部节点（dispose 逐个断开）。 */
  private readonly _nodes: AudioNode[] = [];
  /** 可持续 stop 的源与 LFO（dispose 停掉）。 */
  private _stoppables: AudioScheduledSourceNode[] = [];
  private _rainHP: BiquadFilterNode | null = null;
  private _rainLP: BiquadFilterNode | null = null;
  private _rainGain: GainNode | null = null;
  private _snowGain: GainNode | null = null;
  private _windLP: BiquadFilterNode | null = null;
  private _windGain: GainNode | null = null;
  private _windLfo: OscillatorNode | null = null;
  private _windLfoDepth: GainNode | null = null;
  private _started = false;
  private _disposed = false;
  private _startPending: Promise<void> | null = null;

  constructor(bus: AudioBus) {
    this._bus = bus;
  }

  /** 图是否已建好（start 成功之后为 true）。 */
  get started(): boolean {
    return this._started;
  }

  /** 是否已 dispose（终态）。 */
  get disposed(): boolean {
    return this._disposed;
  }

  /**
   * resume 总线并建图（幂等）。并发调用返回同一 Promise；失败后可重试。
   * dispose 之后调用：解析为 undefined 的安全 no-op（不触总线）。
   */
  start(): Promise<void> {
    if (this._disposed || this._started) return Promise.resolve();
    if (this._startPending) return this._startPending;
    const pending = this._doStart();
    this._startPending = pending;
    const clear = () => {
      if (this._startPending === pending) this._startPending = null;
    };
    pending.then(clear, clear);
    return pending;
  }

  private async _doStart(): Promise<void> {
    await this._bus.resume();
    if (this._disposed || this._started) return;
    const ctx = this._bus.context;
    const input = this._bus.busInput;
    if (!ctx || !input) {
      throw new Error('WeatherSoundscape.start: AudioBus 未接线(context/busInput 为 null)');
    }
    this._buildGraph(ctx, input);
    this._started = true;
  }

  /**
   * 对齐天气状态（每帧或节流 ~120 ms 调用皆可）：全部参数以 setTargetAtTime 平滑趋近，
   * 无跳变；缺省 / 非有限字段按 0 处理。start() 之前或 dispose() 之后为安全 no-op。
   */
  update(state: WeatherSoundscapeState): void {
    if (this._disposed || !this._started) return;
    const ctx = this._bus.context;
    if (!ctx) return;
    this._apply(ctx.currentTime, sanitizeState(state));
  }

  /** 把消毒后的状态写成 8 个 AudioParam 的 setTargetAtTime 目标（全部有限、非负）。 */
  private _apply(now: number, s: SanitizedSoundscapeState): void {
    const effWind = effectiveWindSpeed(s.wind, s.gust);
    this._rainGain!.gain.setTargetAtTime(rainGainFor(s.rain), now, RAIN_SMOOTHING_SEC);
    this._rainHP!.frequency.setTargetAtTime(rainHighpassHzFor(s.rain), now, RAIN_SMOOTHING_SEC);
    this._rainLP!.frequency.setTargetAtTime(rainLowpassHzFor(s.rain), now, RAIN_SMOOTHING_SEC);
    this._snowGain!.gain.setTargetAtTime(snowGainFor(s.snow), now, SNOW_SMOOTHING_SEC);
    this._windGain!.gain.setTargetAtTime(windGainFor(effWind), now, WIND_SMOOTHING_SEC);
    this._windLP!.frequency.setTargetAtTime(windLowpassHzFor(effWind), now, WIND_SMOOTHING_SEC);
    this._windLfo!.frequency.setTargetAtTime(windLfoHzFor(effWind), now, WIND_SMOOTHING_SEC);
    this._windLfoDepth!.gain.setTargetAtTime(windGustDepthFor(s.wind, s.gust), now, WIND_SMOOTHING_SEC);
  }

  /** 销毁：停源、断接全部节点（幂等，不吞错，失败只上报不影响渲染）。之后 update/start 为 no-op。 */
  dispose(): void {
    if (this._disposed) return;
    this._disposed = true;
    for (const s of this._stoppables) {
      try {
        s.stop();
      } catch (err) {
        console.error('WeatherSoundscape.dispose: 停止声源失败', err);
      }
    }
    this._stoppables = [];
    for (const n of this._nodes) {
      try {
        n.disconnect();
      } catch (err) {
        console.error('WeatherSoundscape.dispose: 断接失败', err);
      }
    }
    this._nodes.length = 0;
    this._rainHP = null;
    this._rainLP = null;
    this._rainGain = null;
    this._snowGain = null;
    this._windLP = null;
    this._windGain = null;
    this._windLfo = null;
    this._windLfoDepth = null;
    this._started = false;
  }

  /** 建图：2 个噪声缓冲 + 3 源（雨/雪共享白噪，风用粉噪）+ 5 滤波 + 7 增益 + 2 LFO（振荡器）。 */
  private _buildGraph(ctx: AudioContext, input: AudioNode): void {
    const sr = Number.isFinite(ctx.sampleRate) && ctx.sampleRate > 0 ? ctx.sampleRate : 48000;
    const length = Math.max(2, Math.ceil(sr * SOUNDSCAPE_NOISE_SEC));
    const white = ctx.createBuffer(2, length, sr);
    const pink = ctx.createBuffer(2, length, sr);
    for (let ch = 0; ch < 2; ch++) {
      fillWhiteNoise(white.getChannelData(ch));
      fillPinkNoise(pink.getChannelData(ch));
    }
    // ── 雨：白噪 → 高通 → 低通 → 增益 → 颗粒起伏 → 总线 ──
    const rainSrc = ctx.createBufferSource();
    rainSrc.buffer = white;
    rainSrc.loop = true;
    const rainHP = ctx.createBiquadFilter();
    rainHP.type = 'highpass';
    rainHP.Q.value = 0.5;
    rainHP.frequency.value = rainHighpassHzFor(0);
    const rainLP = ctx.createBiquadFilter();
    rainLP.type = 'lowpass';
    rainLP.Q.value = 0.5;
    rainLP.frequency.value = rainLowpassHzFor(0);
    const rainGain = ctx.createGain();
    rainGain.gain.value = 0;
    const rainMod = ctx.createGain();
    rainMod.gain.value = 1;
    const rainLfo = ctx.createOscillator();
    rainLfo.type = 'sine';
    rainLfo.frequency.value = RAIN_SHIMMER_HZ;
    const rainLfoDepth = ctx.createGain();
    rainLfoDepth.gain.value = RAIN_SHIMMER_DEPTH;
    rainLfo.connect(rainLfoDepth);
    rainLfoDepth.connect(rainMod.gain);
    rainSrc.connect(rainHP);
    rainHP.connect(rainLP);
    rainLP.connect(rainGain);
    rainGain.connect(rainMod);
    rainMod.connect(input);
    // ── 雪：白噪 → 低通 → 增益 → 总线 ──
    const snowSrc = ctx.createBufferSource();
    snowSrc.buffer = white;
    snowSrc.loop = true;
    const snowLP = ctx.createBiquadFilter();
    snowLP.type = 'lowpass';
    snowLP.Q.value = SNOW_LOWPASS_Q;
    snowLP.frequency.value = SNOW_LOWPASS_HZ;
    const snowGain = ctx.createGain();
    snowGain.gain.value = 0;
    snowSrc.connect(snowLP);
    snowLP.connect(snowGain);
    snowGain.connect(input);
    // ── 风：粉噪 → 高通 → 低通 → 增益 → 阵风起伏 → 总线 ──
    const windSrc = ctx.createBufferSource();
    windSrc.buffer = pink;
    windSrc.loop = true;
    const windHP = ctx.createBiquadFilter();
    windHP.type = 'highpass';
    windHP.Q.value = 0.5;
    windHP.frequency.value = WIND_HIGHPASS_HZ;
    const windLP = ctx.createBiquadFilter();
    windLP.type = 'lowpass';
    windLP.Q.value = 0.7;
    windLP.frequency.value = windLowpassHzFor(0);
    const windGain = ctx.createGain();
    windGain.gain.value = 0;
    const windMod = ctx.createGain();
    windMod.gain.value = 1;
    const windLfo = ctx.createOscillator();
    windLfo.type = 'sine';
    windLfo.frequency.value = windLfoHzFor(0);
    const windLfoDepth = ctx.createGain();
    windLfoDepth.gain.value = windGustDepthFor(0, 0);
    windLfo.connect(windLfoDepth);
    windLfoDepth.connect(windMod.gain);
    windSrc.connect(windHP);
    windHP.connect(windLP);
    windLP.connect(windGain);
    windGain.connect(windMod);
    windMod.connect(input);
    // 循环噪声床与 LFO 常驻运行，响度全由各级增益（起步 0）控制。
    const stoppables: AudioScheduledSourceNode[] = [rainSrc, snowSrc, windSrc, rainLfo, windLfo];
    for (const s of stoppables) s.start();
    this._stoppables = stoppables;
    this._nodes.push(
      rainSrc, rainHP, rainLP, rainGain, rainMod, rainLfo, rainLfoDepth,
      snowSrc, snowLP, snowGain,
      windSrc, windHP, windLP, windGain, windMod, windLfo, windLfoDepth,
    );
    this._rainHP = rainHP;
    this._rainLP = rainLP;
    this._rainGain = rainGain;
    this._snowGain = snowGain;
    this._windLP = windLP;
    this._windGain = windGain;
    this._windLfo = windLfo;
    this._windLfoDepth = windLfoDepth;
  }
}

export default WeatherSoundscape;

