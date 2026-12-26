/**
 * ThunderSynth - 程序化雷声合成（纯 WebAudio，零音频资产）。
 *
 * 大白话：一声雷 = 两路同时响的噪声——「脆响层」让近处雷带一点炸裂感，
 * 「隆隆层」是拖到 2–6 s 的低沉滚动尾巴；两路都先过低通滤波，越远的雷
 * 低通截频越低（越闷）、总音量越小、起声越晚（声速 343 m/s）。
 *
 * 信号图（每次 play 一套，响完自动断开回收）：
 *   noise(棕+粉立体声 buffer) ─┬─ crackLP(lowpass) → crackGain(曲线) ─┬→ outGain → busInput
 *                               └─ rumbleLP(lowpass) → rumbleGain(曲线) ─┘
 *   outGain.gain = thunderPeakGain(strength, distanceM)
 *
 * 依赖注入缝：只用 AudioBus 的 context / busInput（与 OceanSoundscape 同范式），
 * 本类不 new AudioContext；构造期零副作用，首次真正响雷才惰性生成噪声缓冲。
 * 未获用户手势（总线未 resume / context 非 running / 已 dispose）时 play()
 * 静默返回，绝不抛错，也不建任何节点。
 */
import type AudioBus from './AudioBus';

/** 声速（m/s，15 °C 海平面）：延迟 = 距离 / 声速。 */
export const THUNDER_SPEED_OF_SOUND_MPS = 343;
/** 包络最短时长（秒）：贴脸雷也至少拖 2 s。 */
export const THUNDER_MIN_DURATION_SEC = 2;
/** 包络最长时长（秒）：最远只拖 6 s。 */
export const THUNDER_MAX_DURATION_SEC = 6;
/** 强度 1、零距离时的输出峰值增益（线性，2.0 = 直击/贴脸档；超过 1 的部分由总线压缩器限幅，越远按 gainForDistance 衰减）。 */
export const THUNDER_PEAK_GAIN = 2.0;
/** 球面扩散参考距离（米）：gain = 1 / (1 + d / REF)。 */
export const THUNDER_DISTANCE_REF_M = 800;
/** 大气吸收特征距离（米）：gain 再乘 1 / (1 + d / ABS)，越远掉得越快。 */
export const THUNDER_ABSORPTION_M = 12000;
/** 距离→低通截频：近处最亮上限（Hz）。 */
export const THUNDER_CUTOFF_NEAR_HZ = 9000;
/** 距离→低通截频：远处最闷下限（Hz）。 */
export const THUNDER_CUTOFF_FAR_HZ = 220;
/** 距离→低通截频的衰减尺度（米）：cutoff = FAR + (NEAR−FAR)·e^(−d/SCALE)。 */
export const THUNDER_CUTOFF_DECAY_M = 1500;
/** 隆隆层低通截频钳制区间（Hz）。 */
export const THUNDER_RUMBLE_CUTOFF_MIN_HZ = 90;
export const THUNDER_RUMBLE_CUTOFF_MAX_HZ = 450;
/** 包络时长随距离拉长的尺度（米）：d→∞ 时逼近 6 s。 */
export const THUNDER_TAIL_SCALE_M = 2500;
/** 包络曲线采样率（点/秒，5 ms 一点）；setValueCurveAtTime 的数控采样。 */
export const THUNDER_ENVELOPE_CURVE_HZ = 200;
/** 噪声缓冲长度（秒）：覆盖最长包络 6 s 再留 0.1 s 余量。 */
export const THUNDER_NOISE_BUFFER_SEC = 6.1;
/** 多声雷同时存活上限（含延迟中的；超出丢弃新请求，避免无限堆节点）。 */
export const THUNDER_MAX_CONCURRENT = 8;
/** 低于该峰值的雷（约 430 km 以外；峰值增益 2.0 下独立现算阈界 ≈ 431.8 km）视为听不见，不排程。 */
export const THUNDER_AUDIBLE_GAIN_FLOOR = 1e-4;
/** 缺省噪声种子（mulberry32）。 */
export const THUNDER_DEFAULT_SEED = 0x7a3d1c5f;

/** 钳到 [0, 1]；NaN / 负值 → 0，≥1 → 1。 */
function clamp01(v: number): number {
  if (Number.isNaN(v) || v <= 0) return 0;
  return v >= 1 ? 1 : v;
}

/** 距离消毒：NaN / 负值按 0 m（最近）；+Infinity 保留（由公式自然得到 0 增益）。 */
function sanitizeDistance(distanceM: number): number {
  if (Number.isNaN(distanceM) || distanceM <= 0) return 0;
  return distanceM;
}

/** 雷声到达延迟（秒）= 距离 / 343；负值 / NaN 按 0 m 处理。 */
export function delaySec(distanceM: number): number {
  return sanitizeDistance(distanceM) / THUNDER_SPEED_OF_SOUND_MPS;
}

/**
 * 距离→线性音量（0..1，严格单调减）：球面扩散 1/(1+d/REF) × 大气吸收 1/(1+d/ABS)。
 * d=0 → 1；负值 / NaN 按 0 m；+∞ → 0。
 */
export function gainForDistance(distanceM: number): number {
  const d = sanitizeDistance(distanceM);
  if (!Number.isFinite(d)) return 0;
  const g = 1 / ((1 + d / THUNDER_DISTANCE_REF_M) * (1 + d / THUNDER_ABSORPTION_M));
  return clamp01(g);
}

/** 强度消毒：任意实数钳到 [0, 1]（NaN → 0，+∞ → 1）。 */
export function sanitizeStrength(strength: number): number {
  return clamp01(strength);
}

/**
 * 包络总时长（秒），恒在 [2, 6]：距离越远拖尾越长（回声 / 散射展宽），
 * 强度越大略长（0.88..1.0 倍系数），最后钳回 [2, 6]。
 */
export function envelopeDurationSec(distanceM: number, strength = 1): number {
  const d = sanitizeDistance(distanceM);
  const s = clamp01(strength);
  const span = Math.exp(-d / THUNDER_TAIL_SCALE_M); // d=0 → 1；d→∞ → 0
  const base = THUNDER_MIN_DURATION_SEC + (THUNDER_MAX_DURATION_SEC - THUNDER_MIN_DURATION_SEC) * (1 - span);
  const raw = base * (0.88 + 0.12 * s);
  return Math.min(THUNDER_MAX_DURATION_SEC, Math.max(THUNDER_MIN_DURATION_SEC, raw));
}

/** 一次雷击在总线输入前的峰值增益（0..THUNDER_PEAK_GAIN）：强度↑单调↑、距离↑单调↓。 */
export function thunderPeakGain(strength: number, distanceM: number): number {
  return THUNDER_PEAK_GAIN * clamp01(clamp01(strength) * gainForDistance(distanceM));
}

/** 距离→脆响层起始低通截频（Hz）：0 m → 9000，越远越低，下限 220；+∞ → 220。 */
export function lowpassCutoffHz(distanceM: number): number {
  const d = sanitizeDistance(distanceM);
  if (!Number.isFinite(d)) return THUNDER_CUTOFF_FAR_HZ;
  const c = THUNDER_CUTOFF_FAR_HZ + (THUNDER_CUTOFF_NEAR_HZ - THUNDER_CUTOFF_FAR_HZ) * Math.exp(-d / THUNDER_CUTOFF_DECAY_M);
  return Math.min(THUNDER_CUTOFF_NEAR_HZ, Math.max(THUNDER_CUTOFF_FAR_HZ, c));
}

/** 脆响层尾段截频（Hz）= 起始截频 × 0.3 钳 [FAR, NEAR]：从「炸」过渡到「闷」。 */
export function crackTailCutoffHz(distanceM: number): number {
  const c = lowpassCutoffHz(distanceM) * 0.3;
  return Math.min(THUNDER_CUTOFF_NEAR_HZ, Math.max(THUNDER_CUTOFF_FAR_HZ, c));
}

/** 隆隆层低通截频（Hz）= 起始截频 × 0.15 钳 [90, 450]：只留低沉滚动，越远越低。 */
export function rumbleCutoffHz(distanceM: number): number {
  const c = lowpassCutoffHz(distanceM) * 0.15;
  return Math.min(THUNDER_RUMBLE_CUTOFF_MAX_HZ, Math.max(THUNDER_RUMBLE_CUTOFF_MIN_HZ, c));
}

/** 脆响层幅度系数（0..1）：近处 0.9，越远越弱，远端保底 0.25（低通后只剩闷响）。 */
export function crackLevelFor(distanceM: number): number {
  const d = sanitizeDistance(distanceM);
  if (!Number.isFinite(d)) return 0.25;
  return 0.25 + 0.65 * Math.exp(-d / THUNDER_CUTOFF_DECAY_M);
}

/** 隆隆层幅度系数（0..1）：近处 0.75，越远越主导（→1）。 */
export function rumbleLevelFor(distanceM: number): number {
  const d = sanitizeDistance(distanceM);
  if (!Number.isFinite(d)) return 1;
  return 0.75 + 0.25 * (1 - Math.exp(-d / THUNDER_CUTOFF_DECAY_M));
}

/** 包络曲线集合（crack / rumble 等长；数值 0..1；首尾均为 0；峰值归一化）。 */
export interface ThunderEnvelope {
  /** 脆响层（快攻快衰）：归一化形状，峰值 = 1。 */
  crack: Float32Array;
  /** 隆隆层（慢起、滚动起伏、指数长衰、尾部收口）：归一化形状，峰值 = 1。 */
  rumble: Float32Array;
  /** 总时长（秒）= envelopeDurationSec(distanceM, strength)。 */
  durationSec: number;
}

/**
 * 生成一声雷的两路包络曲线（纯函数、确定性：同参数逐位相同）。
 * 相位只由距离决定；强度只影响时长（不改变归一化形状）。
 */
export function thunderEnvelope(strength: number, distanceM: number): ThunderEnvelope {
  const d = sanitizeDistance(distanceM);
  const s = clamp01(strength);
  const durationSec = envelopeDurationSec(d, s);
  const n = Math.max(2, Math.ceil(durationSec * THUNDER_ENVELOPE_CURVE_HZ) + 1);
  const crack = new Float32Array(n);
  const rumble = new Float32Array(n);
  const dd = Number.isFinite(d) ? d : 1e6;
  // 距离展宽：远处起声更缓（先导被大气散射抹平）、衰变更慢。
  const smear = 1 - Math.exp(-dd / THUNDER_TAIL_SCALE_M); // 0..1
  const crackAttack = 0.004 + 0.05 * smear;
  const crackDecay = 0.10 + 0.9 * smear;
  const rumbleRise = 0.025 + 0.35 * smear;
  const rumbleDecay = durationSec * (0.30 + 0.10 * smear);
  // 滚动起伏：两个低频正弦叠加（相位只由距离决定 → 同参数同曲线，可复现）。
  const phase1 = dd * 0.0013;
  const phase2 = dd * 0.0007 + 1.1;
  let crackMax = 0;
  let rumbleMax = 0;
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * durationSec;
    // 脆响：从 0 指数上升再指数衰减；末点强制 0。
    const cRaw = (1 - Math.exp(-t / crackAttack)) * Math.exp(-t / crackDecay);
    crack[i] = i === n - 1 ? 0 : cRaw;
    if (crack[i] > crackMax) crackMax = crack[i];
    // 隆隆：慢起 × 滚动起伏（0.10..1.0）× 指数长衰 × 尾部 20% 线性收口到 0。
    const rise = 1 - Math.exp(-t / rumbleRise);
    const roll = 0.55 + 0.25 * Math.sin(2 * Math.PI * 1.25 * t + phase1) + 0.20 * Math.sin(2 * Math.PI * 0.41 * t + phase2);
    const fadeOut = t > durationSec * 0.8 ? (durationSec - t) / (durationSec * 0.2) : 1;
    const rRaw = rise * roll * Math.exp(-t / rumbleDecay) * fadeOut;
    rumble[i] = i === n - 1 ? 0 : Math.max(0, rRaw);
    if (rumble[i] > rumbleMax) rumbleMax = rumble[i];
  }
  if (crackMax > 0) {
    for (let i = 0; i < n; i++) crack[i] /= crackMax;
  }
  if (rumbleMax > 0) {
    for (let i = 0; i < n; i++) rumble[i] /= rumbleMax;
  }
  return { crack, rumble, durationSec };
}

/**
 * 确定性合成一段「棕 + 粉」混合噪声（单声道，值域 [-0.9, 0.9]，软归一化防削波）。
 * 棕噪声（泄漏积分器）给雷的低频「轰」，粉噪声（Paul Kellet 三极点近似）填中频「沙」。
 * 同 (length, seed) 逐样本相同，供立体声左右声道去相关（不同种子）。
 */
export function synthesizeThunderNoise(length: number, seed: number): Float32Array {
  const out = new Float32Array(Math.max(0, Math.floor(length)));
  let state = (seed >>> 0) || 1;
  const rand = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let brown = 0;
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let peak = 0;
  for (let i = 0; i < out.length; i++) {
    const white = rand() * 2 - 1;
    brown = (brown + 0.02 * white) / 1.02;
    b0 = 0.99765 * b0 + white * 0.099046;
    b1 = 0.963 * b1 + white * 0.2965164;
    b2 = 0.57 * b2 + white * 1.0526913;
    const pink = (b0 + b1 + b2 + white * 0.1848) * 0.18;
    const v = brown * 3.2 + pink * 0.55;
    out[i] = v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  if (peak > 0.9) {
    const k = 0.9 / peak;
    for (let i = 0; i < out.length; i++) out[i] *= k;
  }
  return out;
}

/** ThunderSynth 构造选项。 */
export interface ThunderSynthOptions {
  /** 噪声缓冲 RNG 种子（缺省 THUNDER_DEFAULT_SEED）。 */
  seed?: number;
  /** 同时存活（含延迟中）的雷声上限（缺省 THUNDER_MAX_CONCURRENT）。 */
  maxConcurrent?: number;
}

/** 单个活跃雷声的节点账本（自然响完 / dispose 时断开）。 */
interface ActiveThunder {
  source: AudioBufferSourceNode;
  nodes: AudioNode[];
}

/** 把归一化包络按层幅度缩放成新数组（不修改入参）。 */
function scaleCurve(curve: Float32Array, level: number): Float32Array {
  const out = new Float32Array(curve.length);
  for (let i = 0; i < curve.length; i++) out[i] = curve[i] * level;
  return out;
}

/**
 * 雷声合成器：每次 play() 按「距离 → 延迟 / 衰减 / 低通截频」「强度 → 峰值」合成一声雷。
 * 构造不碰 WebAudio；play() 在总线未就绪时静默 no-op；dispose() 幂等。
 */
export class ThunderSynth {
  private readonly _bus: AudioBus;
  private readonly _seed: number;
  private readonly _maxConcurrent: number;
  private readonly _active = new Set<ActiveThunder>();
  private readonly _timers = new Set<ReturnType<typeof setTimeout>>();
  /** 惰性生成的噪声缓冲（与 _noiseCtx 绑定；上下文换了就重生成）。 */
  private _noiseBuffer: AudioBuffer | null = null;
  private _noiseCtx: BaseAudioContext | null = null;
  private _disposed = false;

  constructor(bus: AudioBus, opts: ThunderSynthOptions = {}) {
    this._bus = bus;
    this._seed = (opts.seed ?? THUNDER_DEFAULT_SEED) >>> 0;
    const cap = opts.maxConcurrent ?? THUNDER_MAX_CONCURRENT;
    this._maxConcurrent = Number.isFinite(cap) ? Math.max(1, Math.floor(cap)) : THUNDER_MAX_CONCURRENT;
  }

  /** 延迟中（尚未响）的雷声数。 */
  get pendingCount(): number {
    return this._timers.size;
  }

  /** 正在发声的雷声数。 */
  get activeCount(): number {
    return this._active.size;
  }

  /**
   * 触发一次雷击：distanceM 米外的雷在 delaySec(distanceM) 秒后响起。
   * 未 resume / suspended / 总线已 dispose / 本对象已 dispose / 强度 ≤0 → 静默 no-op，不抛错。
   * 超过并发上限的请求直接丢弃（不排队不积压）。
   */
  play(strength = 1, distanceM = 0): void {
    if (this._disposed) return;
    const ctx = this._bus.context;
    const input = this._bus.busInput;
    if (!ctx || !input || ctx.state !== 'running') return;
    const d = sanitizeDistance(distanceM);
    const s = clamp01(strength);
    const peak = thunderPeakGain(s, d);
    if (!(peak > THUNDER_AUDIBLE_GAIN_FLOOR)) return;
    if (this._active.size + this._timers.size >= this._maxConcurrent) return;
    const delayMs = delaySec(d) * 1000;
    if (!(delayMs > 0)) {
      this._fire(ctx, input, s, d);
      return;
    }
    const timer = setTimeout(() => {
      this._timers.delete(timer);
      if (this._disposed) return;
      const c = this._bus.context;
      const i = this._bus.busInput;
      if (!c || !i || c !== ctx || c.state !== 'running') return;
      if (this._active.size >= this._maxConcurrent) return;
      this._fire(c, i, s, d);
    }, delayMs);
    this._timers.add(timer);
  }

  /** 在 ctx 当前时间点铺一次雷声节点图并启动（调用前已确认 ctx 为 running 且有 busInput）。 */
  private _fire(ctx: AudioContext, input: AudioNode, strength: number, distanceM: number): void {
    if (this._disposed) return;
    const t0 = ctx.currentTime;
    const durationSec = envelopeDurationSec(distanceM, strength);
    const env = thunderEnvelope(strength, distanceM);
    const peak = thunderPeakGain(strength, distanceM);
    const tEnd = t0 + durationSec;
    // 噪声源（缓冲复用；首次触雷才生成，构造与首次手势前零开销）。
    const source = ctx.createBufferSource();
    source.buffer = this._ensureNoiseBuffer(ctx);
    source.loop = false;
    // 脆响层：低通从「亮」滑到「闷」（越远两端截频越低）。
    const crackLP = ctx.createBiquadFilter();
    crackLP.type = 'lowpass';
    crackLP.Q.value = 0.7;
    crackLP.frequency.setValueAtTime(lowpassCutoffHz(distanceM), t0);
    crackLP.frequency.exponentialRampToValueAtTime(crackTailCutoffHz(distanceM), tEnd);
    const crackGain = ctx.createGain();
    crackGain.gain.value = 0;
    crackGain.gain.setValueCurveAtTime(scaleCurve(env.crack, crackLevelFor(distanceM)), t0, durationSec);
    // 隆隆层：恒定低通 + 滚动包络（慢起、起伏、长衰）。
    const rumbleLP = ctx.createBiquadFilter();
    rumbleLP.type = 'lowpass';
    rumbleLP.Q.value = 0.9;
    rumbleLP.frequency.setValueAtTime(rumbleCutoffHz(distanceM), t0);
    const rumbleGain = ctx.createGain();
    rumbleGain.gain.value = 0;
    rumbleGain.gain.setValueCurveAtTime(scaleCurve(env.rumble, rumbleLevelFor(distanceM)), t0, durationSec);
    // 总输出增益 = 峰值（强度 × 距离衰减），两路在此汇合后进总线。
    const outGain = ctx.createGain();
    outGain.gain.value = peak;
    source.connect(crackLP);
    source.connect(rumbleLP);
    crackLP.connect(crackGain);
    rumbleLP.connect(rumbleGain);
    crackGain.connect(outGain);
    rumbleGain.connect(outGain);
    outGain.connect(input);
    source.start(t0);
    source.stop(tEnd + 0.05);
    const entry: ActiveThunder = { source, nodes: [source, crackLP, crackGain, rumbleLP, rumbleGain, outGain] };
    this._active.add(entry);
    source.onended = () => {
      source.onended = null;
      this._release(entry, false);
    };
  }

  /** 惰性生成（并按上下文缓存）立体声棕+粉噪声缓冲，长度覆盖最长包络。 */
  private _ensureNoiseBuffer(ctx: BaseAudioContext): AudioBuffer {
    if (this._noiseBuffer && this._noiseCtx === ctx) return this._noiseBuffer;
    const sr = Number.isFinite(ctx.sampleRate) && ctx.sampleRate > 0 ? ctx.sampleRate : 48000;
    const length = Math.max(2, Math.ceil(sr * THUNDER_NOISE_BUFFER_SEC));
    const buffer = ctx.createBuffer(2, length, sr);
    buffer.getChannelData(0).set(synthesizeThunderNoise(length, this._seed));
    buffer.getChannelData(1).set(synthesizeThunderNoise(length, (this._seed ^ 0x9e3779b9) >>> 0));
    this._noiseBuffer = buffer;
    this._noiseCtx = ctx;
    return buffer;
  }

  /** 回收一条雷声：从账本移除（重复调用 no-op），按需停源，断开全部节点。 */
  private _release(entry: ActiveThunder, forceStop: boolean): void {
    if (!this._active.delete(entry)) return;
    if (forceStop) {
      try {
        entry.source.stop();
      } catch (err) {
        // 已自然结束 / 已停止时重复 stop 才抛：记录后继续断开节点（不静默吞错）。
        console.error('ThunderSynth.dispose: 停止雷声源失败', err);
      }
    }
    for (const n of entry.nodes) {
      try {
        n.disconnect();
      } catch (err) {
        console.error('ThunderSynth: 断开雷声节点失败', err);
      }
    }
  }

  /** 销毁：取消所有延迟中的雷、停掉正在响的雷并断开节点（幂等）。之后 play() 静默 no-op。 */
  dispose(): void {
    if (this._disposed) return;
    this._disposed = true;
    for (const timer of this._timers) clearTimeout(timer);
    this._timers.clear();
    for (const entry of Array.from(this._active)) this._release(entry, true);
    this._noiseBuffer = null;
    this._noiseCtx = null;
  }
}

export default ThunderSynth;
