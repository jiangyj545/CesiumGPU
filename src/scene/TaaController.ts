import type { CameraJitter } from '../renderer/CameraUniforms';
import { buildCameraRtcTail } from '../renderer/CameraUniforms';
import { TAA_PARAMS_OFFSETS, TAA_PARAMS_UBO_SIZE } from '../shaders/TAAShader';
import { TAA_JITTER_PHASES, taaContentAgeCap, taaDepthCross, taaJitter } from './taaMath';

/**
 * TaaController — `scene.taa` 的状态机与参数打包（设计稿 `.omc/plans/tier3/wave2-taa.md`
 * §5.1 / §5.3 / §5.5）。纯 CPU：不建任何 GPU 对象，TAA 关闭时 Scene 只会访问
 * {@link TaaController.enabled}（CPU 字段），命令流与引入前逐条相同。
 *
 * 每帧调用顺序（Scene.render 的 TAA 分支）：
 *   `beginFrame(camera, W, H)` → 相机 UBO 上传（抖动用它的返回值）→ 场景绘制
 *   → `packParams(taaPass.resetPending)` → `TAAPass.execute` → `endFrame()`。
 *
 * prev 快照归本类所有（B 批的 `TAAPass.endFrame()` 已改为不收相机）：`endFrame` 把
 * 本帧相机快照移到 prev，于是重投影的 `prevViewRotProj / prevCamHi / prevCamLo`
 * 永远对应「上一帧真正渲染时」的相机。非时域帧（`render({ temporal: false })`）
 * 不调用本类任何方法，状态（帧号 / 相位 / 指纹 / 快照 / 内容年龄）一个字节不动。
 *
 * 内容年龄：影像 / 地形绘制集合变化时 Scene 调 {@link TaaController.notifyContentChange}
 * （`_contentAge = 0`），`beginFrame` 每帧 +1，`packParams` 把 `taaContentAgeCap(age, …)`
 * 写进 `movingLimits.y`——新内容按短历史采纳，之后上限每帧 ×1.1 恢复。
 */

/** 邻域形状：'3x3'（9 读，缺省）| 'cross'（5 读，省带宽）。 */
export type TaaNeighborhood = '3x3' | 'cross';
/**
 * 调试视图：0 无；1 重投影位移（|Δuv|·像素·0.1）；2 历史无效 / 被裁剪（红）；
 * 3 重投影位移 × 40（灰，偏蓝 = 被判成运动，用来查相机静止时的误判）；
 * 4 历史累积权重：灰阶 log2(kept + 1)/8 写进 G / B（255 → 1、19 → 0.54），R = 灰阶 × 0.65；
 *   历史不可用（出屏 / reset / 位移 > 8 px）的像素为暗红 (0.35, 0, 0)。
 */
export type TaaDebug = 0 | 1 | 2 | 3 | 4;

/** `scene.taa` 的公开设置（全部可原地修改；非法值在写 UBO 前夹到缺省）。 */
export interface TaaSettings {
  /** 总开关，缺省 false。 */
  enabled: boolean;
  /** 抖动幅度（像素），夹到 [0, 1]，缺省 1。 */
  jitterSpread: number;
  /** 静止像素的盒宽（σ 的倍数），夹到 [1, 8]，缺省 3。 */
  boxStill: number;
  /** 运动像素的盒宽，夹到 [1, 8]，缺省 1.5（位移 ≥ 0.25 px 视为运动，线性过渡）。 */
  boxMove: number;
  /**
   * 静止像素的历史累积上限（历史 alpha 的最大 kept + 1），夹到 [9, 4096]，缺省 255。
   * 对应 WGSL `p.misc.z`：静止像素走运行平均（新样本权重 1/(n+1)），帧数越多噪声越低。
   * 内容变化（{@link TaaController.notifyContentChange}）后实际上限从 9 帧起每帧 ×1.1
   * 恢复到本值（约 0.6 秒），新瓦片 / 新线不会被长历史压住。
   */
  historyMaxWeight: number;
  /**
   * 运动像素的历史累积上限（历史 alpha 的最大 kept + 1），夹到 [9, 64]，缺省 19。
   * 对应 WGSL `p.movingLimits.x`：静止像素用 {@link historyMaxWeight}（缺省 255），
   * 运动像素改用本值（缺省 19 ≈ 20 帧平均），**固定不放宽**——运动中历史每帧被重投影
   * 双线性重采样，稳态细节保持度 ≈ 1/(W+1)，拉长历史等于糊掉运动清晰度。新内容抑制
   * （历史贴在邻域极值而本像素中心样本明显偏离）时静止像素也退回本值。相机运动由重投影
   * 逐像素补偿（相机静止时重投影位移恒为 0，已真机验证），误对齐风险由着色器的大幅
   * 运动硬重置（逐像素位移 > 8 px 整帧丢弃）与 YCoCg 盒裁剪兜底。
   */
  movingMaxWeight: number;
  /** 邻域形状：'3x3'（9 读，缺省）| 'cross'（5 读，省带宽）。 */
  neighborhood: TaaNeighborhood;
  /** 轻度 unsharp，夹到 [0, 1]，缺省 0（关）。 */
  sharpen: number;
  /** requestRenderMode 下相机停下后至少再出多少帧，夹到 [0, 64]，缺省 16。 */
  settleFrames: number;
  /** 调试视图（0 / 1 / 2 / 3 / 4，含义见 {@link TaaDebug}）。 */
  debug: TaaDebug;
  /** 时域升采样（S5，本波不做）：参数位保留，缺省 false。 */
  upscale: boolean;
}

/** 只读诊断（{@link TaaController.stats}）。 */
export interface TaaStats {
  /** 单调递增的 TAA 帧号（只统计时域帧）。 */
  readonly frame: number;
  /** reset 帧计数（含首帧 / resize / 开关切换 / 手动 reset）。 */
  readonly resetCount: number;
  /** 自上次历史失效以来经过的 TAA 帧数（相机运动也会清零）。 */
  readonly framesSinceInvalidation: number;
  /** 距上次内容变化（影像 / 地形绘制集合变化、手动 notifyContentChange）经过的 TAA 帧数。 */
  readonly contentAge: number;
  /** 本帧抖动（像素，y 向下）。 */
  readonly jitterX: number;
  readonly jitterY: number;
}

/**
 * 相机最小结构（`scene/Camera` 实例直接满足）：快照只需位置 / 朝向 / 投影来源。
 * 用结构类型避免 TaaController 依赖 Camera 类（node 测试可传替身）。
 */
export interface TaaCameraSource {
  position: { x: number; y: number; z: number };
  direction: { x: number; y: number; z: number };
  up: { x: number; y: number; z: number };
  viewMatrix: { values: Float32Array };
  projectionMatrix: { values: Float32Array };
  frustum: { near: number; fov: number; aspectRatio: number };
}

/** 一帧相机快照（矩阵拷贝 + f64 位置原始值）；prev / cur 各存一份。 */
interface CameraSnapshot {
  view: Float32Array;
  proj: Float32Array;
  position: { x: number; y: number; z: number };
  fingerprint: number[];
}

/** 缺省值表（夹取与 `reset()` 之后的回退都用它）。 */
const DEFAULTS = {
  jitterSpread: 1,
  boxStill: 3,
  boxMove: 1.5,
  historyMaxWeight: 255,
  movingMaxWeight: 19,
  sharpen: 0,
  settleFrames: 16,
} as const;

/** 非有限 / 越界 → 缺省（仿 `sanitizeFxaaParams`：写 UBO 前夹，不在赋值时抛）。 */
function clampNumber(value: unknown, lo: number, hi: number, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.min(Math.max(value, lo), hi)
    : fallback;
}

/** 取整数并夹取（settleFrames 用）。 */
function clampInt(value: unknown, lo: number, hi: number, fallback: number): number {
  const v = clampNumber(value, lo, hi, fallback);
  return Math.floor(v);
}

function snapshotOf(camera: TaaCameraSource): CameraSnapshot {
  const p = camera.position;
  const d = camera.direction;
  const u = camera.up;
  return {
    view: Float32Array.from(camera.viewMatrix.values),
    proj: Float32Array.from(camera.projectionMatrix.values),
    position: { x: p.x, y: p.y, z: p.z },
    fingerprint: [
      p.x, p.y, p.z, d.x, d.y, d.z, u.x, u.y, u.z,
      camera.frustum.fov, camera.frustum.aspectRatio,
    ],
  };
}

function sameFingerprint(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * TAA 状态机 + `TaaParams`（288 B）CPU 打包。字段全部公开可变（与 `scene.ssao` /
 * `scene.postProcess` 同风格）；`enabled` 用访问器实现，只为在「关 → 开」时置
 * 历史失效（下一帧 reset = 1）。
 */
export class TaaController implements TaaSettings {
  /** 抖动幅度（像素，缺省 1）。 */
  jitterSpread = DEFAULTS.jitterSpread;
  /** 静止盒宽（缺省 3）。 */
  boxStill = DEFAULTS.boxStill;
  /** 运动盒宽（缺省 1.5）。 */
  boxMove = DEFAULTS.boxMove;
  /** 静止像素的历史累积上限（缺省 255）。 */
  historyMaxWeight = DEFAULTS.historyMaxWeight;
  /** 运动像素的历史累积上限（缺省 19，固定不放宽；新内容抑制时静止像素也退回它）。 */
  movingMaxWeight = DEFAULTS.movingMaxWeight;
  /** 邻域形状（缺省 '3x3'）。 */
  neighborhood: TaaNeighborhood = '3x3';
  /** unsharp（缺省 0 = 关）。 */
  sharpen = DEFAULTS.sharpen;
  /** 按需渲染收敛尾帧数（缺省 16）。 */
  settleFrames = DEFAULTS.settleFrames;
  /** 调试视图（缺省 0）。 */
  debug: TaaDebug = 0;
  /** S5 时域升采样参数位（本波不施工）。 */
  upscale = false;

  private _enabled = false;
  private _frame = 0;
  private _resetCount = 0;
  private _framesSinceInvalidation = 0;
  /** 距上次内容变化经过的 TAA 帧数（beginFrame +1；notifyContentChange 清零）。 */
  private _contentAge = 0;
  /** 被复位标志：首帧 / 手动 reset / 关→开 / RT 尺寸变化都置位。 */
  private _pendingReset = false;
  /** 本帧的 reset 位（`beginFrame` 固化，`packParams` 读取）。 */
  private _resetFlag = false;
  private _prev: CameraSnapshot | null = null;
  private _cur: CameraSnapshot | null = null;
  private _fingerprint: number[] | null = null;
  private _jitter: CameraJitter = { x: 0, y: 0, viewportWidth: 1, viewportHeight: 1 };
  private _width = 0;
  private _height = 0;
  private _modeKnown = false;
  /** 复用缓冲（72 × f32 = 288 B）；每次打包先清零再逐字段写。 */
  private _params: Float32Array<ArrayBuffer> | null = null;

  /** 总开关。false → true 时置 `_pendingReset`（历史是旧的，下一帧丢弃）。 */
  get enabled(): boolean {
    return this._enabled;
  }
  set enabled(value: boolean) {
    const on = value === true;
    if (on && !this._enabled) this._pendingReset = true;
    this._enabled = on;
  }

  /** 单调递增的 TAA 帧号（只统计时域帧）。 */
  get frame(): number {
    return this._frame;
  }

  /** 只读诊断快照（每次返回新对象，调用方不能改内部状态）。 */
  get stats(): TaaStats {
    return {
      frame: this._frame,
      resetCount: this._resetCount,
      framesSinceInvalidation: this._framesSinceInvalidation,
      contentAge: this._contentAge,
      jitterX: this._jitter.x,
      jitterY: this._jitter.y,
    };
  }

  /** 丢弃历史：下一帧 reset = 1（画面 = 当前帧原样）。 */
  reset(): void {
    this._pendingReset = true;
  }

  /**
   * 内容变化通知（影像 / 地形瓦片到位由 Scene 在 globe.update 之后按 `globe.contentVersion`
   * 自动调；换光照 / 换图层 / 大批实体增删后页面可手动调）：距上次内容变化的帧数清零
   * → 本次 packParams 起静止像素的历史权重上限从 9 开始每帧 ×1.1 恢复，新内容按短历史
   * 采纳。不丢历史（区别于 reset）。
   */
  notifyContentChange(): void {
    this._contentAge = 0;
  }

  /**
   * 本帧是否还需要收敛帧（Viewer 按需渲染的尾帧用）：
   * `enabled && framesSinceInvalidation < settleFrames`。
   */
  needsMoreFrames(): boolean {
    if (!this._enabled) return false;
    return this._framesSinceInvalidation < clampInt(this.settleFrames, 0, 64, DEFAULTS.settleFrames);
  }

  /**
   * 每帧开始：推进相位、算抖动、更新相机指纹与快照。
   *
   * @returns 本帧抖动（像素、y 向下；Scene 原样传给 `buildCameraRtcTail`）。
   *   相机指纹变化 → `framesSinceInvalidation = 0`（不 reset：靠逐像素盒裁剪拒绝
   *   旧历史）；首帧 / reset / 关→开 / 尺寸变化 → 本帧 reset，且 prev 快照 = 当前
   *   相机（重投影退化为恒等）。
   */
  beginFrame(camera: TaaCameraSource, width: number, height: number): CameraJitter {
    const w = Math.max(1, Math.floor(width) || 1);
    const h = Math.max(1, Math.floor(height) || 1);
    if (!this._modeKnown || w !== this._width || h !== this._height) this._pendingReset = true;
    this._modeKnown = true;
    this._width = w;
    this._height = h;

    const phase = this._frame % TAA_JITTER_PHASES;
    const spread = clampNumber(this.jitterSpread, 0, 1, DEFAULTS.jitterSpread);
    const j = taaJitter(phase, spread);
    this._jitter = { x: j.x, y: j.y, viewportWidth: w, viewportHeight: h };

    const fingerprint = snapshotOf(camera).fingerprint;
    if (this._fingerprint === null || !sameFingerprint(this._fingerprint, fingerprint)) {
      this._framesSinceInvalidation = 0;
    }
    this._fingerprint = fingerprint;

    this._cur = snapshotOf(camera);
    this._resetFlag = this._pendingReset;
    if (!this._prev || this._resetFlag) this._prev = this._cur;
    this._pendingReset = false;
    this._contentAge++;
    return this._jitter;
  }

  /** 帧结束：本帧相机快照移到 prev、帧号 +1、收敛计数 +1。 */
  endFrame(): void {
    if (!this._cur) return;
    this._prev = this._cur;
    this._cur = null;
    this._frame++;
    this._framesSinceInvalidation++;
  }

  /**
   * 打包 `TaaParams` 的 288 B 载荷（布局 = {@link TAA_PARAMS_OFFSETS}，单一来源
   * `shaders/TAAShader.ts`）。返回复用缓冲，下一次调用会覆盖。
   *
   * @param extraReset 调用方（Scene）把 `TAAPass.resetPending`（RT 尺寸 / postProcess
   *   模式翻转由 pass 侧检测）OR 进来；本类的 reset 位已由 `beginFrame` 固化。
   */
  packParams(extraReset = false): Float32Array<ArrayBuffer> {
    const out = this._params ?? (this._params = new Float32Array(TAA_PARAMS_UBO_SIZE / 4));
    out.fill(0);
    const reset = this._resetFlag || extraReset;
    const cur = this._cur;
    const prev = this._prev ?? cur;
    if (!cur || !prev) return out;

    // 上一帧（未抖动）Proj × R_prev：与 buildCameraRtcTail 同一算式，prev 快照是
    // 上一帧真正渲染时的相机（非时域帧不推进，见类注释）。
    const prevTail = buildCameraRtcTail({
      viewMatrix: { values: prev.view },
      projectionMatrix: { values: prev.proj },
      position: prev.position,
    });
    out.set(prevTail.viewRotProjMatrix, TAA_PARAMS_OFFSETS.prevViewRotProj >> 2);

    // R_cur 的转置嵌入 4×4（列主序）：out[c*4+r] = view[r*4+c]（r,c < 3），[15] = 1。
    const curBase = TAA_PARAMS_OFFSETS.curViewRotT >> 2;
    const v = cur.view;
    for (let c = 0; c < 3; c++) {
      for (let r = 0; r < 3; r++) out[curBase + c * 4 + r] = v[r * 4 + c];
    }
    out[curBase + 15] = 1;

    // 相机相对链：ΔC（f64 相减后进 f32）+ 上一帧位置 double-single 拆分。
    const delta = TAA_PARAMS_OFFSETS.camDelta >> 2;
    out[delta] = cur.position.x - prev.position.x;
    out[delta + 1] = cur.position.y - prev.position.y;
    out[delta + 2] = cur.position.z - prev.position.z;
    const hi = TAA_PARAMS_OFFSETS.prevCamHi >> 2;
    out[hi] = prevTail.positionHi.x;
    out[hi + 1] = prevTail.positionHi.y;
    out[hi + 2] = prevTail.positionHi.z;
    const lo = TAA_PARAMS_OFFSETS.prevCamLo >> 2;
    out[lo] = prevTail.positionLo.x;
    out[lo + 1] = prevTail.positionLo.y;
    out[lo + 2] = prevTail.positionLo.z;

    // 本帧未抖动投影的线性化参数（深度 → 视轴距离）。
    const proj = TAA_PARAMS_OFFSETS.projParams >> 2;
    out[proj] = cur.proj[0];
    out[proj + 1] = cur.proj[5];
    out[proj + 2] = cur.proj[10];
    out[proj + 3] = cur.proj[14];

    // 输出像素视口（本波 = 画布；S5 升采样后改画布尺寸）。
    const vp = TAA_PARAMS_OFFSETS.viewport >> 2;
    out[vp] = this._width;
    out[vp + 1] = this._height;
    out[vp + 2] = 1 / this._width;
    out[vp + 3] = 1 / this._height;

    // 抖动：(jx, jy, 2·jx/W, −2·jy/H)——后两项是 WGSL 直接加到未抖动 NDC 上的量。
    const jt = TAA_PARAMS_OFFSETS.jitter >> 2;
    out[jt] = this._jitter.x;
    out[jt + 1] = this._jitter.y;
    out[jt + 2] = (2 * this._jitter.x) / this._width;
    out[jt + 3] = (-2 * this._jitter.y) / this._height;

    // blend.x 保留（原 feedback，已由 movingMaxWeight / historyMaxWeight 取代），恒 0；
    // y = reset，z / w = 静止 / 运动盒宽，均夹到规范范围。
    const blend = TAA_PARAMS_OFFSETS.blend >> 2;
    out[blend] = 0;
    out[blend + 1] = reset ? 1 : 0;
    out[blend + 2] = clampNumber(this.boxStill, 1, 8, DEFAULTS.boxStill);
    out[blend + 3] = clampNumber(this.boxMove, 1, 8, DEFAULTS.boxMove);

    // misc = (depthCross, sharpen, historyMaxWeight, isCross)。historyMaxWeight 是静止像素
    // 的历史累积上限（缺省 255 ≈ 256 帧运行平均），也是内容年龄上限的封顶；运动像素的
    // 上限在 movingLimits.x（缺省 19）。
    // near 由未抖动投影反推（P[14] / P[10]），与深度线性化同源；非正 / 非有限值回退 1e-6。
    const nearRaw = cur.proj[10] !== 0 ? cur.proj[14] / cur.proj[10] : 0;
    const near = Number.isFinite(nearRaw) && nearRaw > 0 ? nearRaw : 1e-6;
    const historyMax = clampNumber(this.historyMaxWeight, 9, 4096, DEFAULTS.historyMaxWeight);
    const misc = TAA_PARAMS_OFFSETS.misc >> 2;
    out[misc] = taaDepthCross(near);
    out[misc + 1] = clampNumber(this.sharpen, 0, 1, DEFAULTS.sharpen);
    out[misc + 2] = historyMax;
    out[misc + 3] = this.neighborhood === 'cross' ? 1 : 0;

    // debugView = (debug, 0, 0, 0)。调试视图挪出 misc.z（该槽改承载 historyMaxWeight）；
    // 1–4 透传，其余（0 / 非法值）归 0。
    const dbg = TAA_PARAMS_OFFSETS.debugView >> 2;
    out[dbg] = this.debug === 1 || this.debug === 2 || this.debug === 3 || this.debug === 4
      ? this.debug
      : 0;

    // movingLimits = (movingMaxWeight, contentAgeCap, 0, 0)：运动像素的历史累积上限（缺省 19）
    // 与内容年龄上限（9 × 1.1^age，夹到已夹取的 historyMaxWeight）。
    const mw = TAA_PARAMS_OFFSETS.movingLimits >> 2;
    out[mw] = clampNumber(this.movingMaxWeight, 9, 64, DEFAULTS.movingMaxWeight);
    out[mw + 1] = taaContentAgeCap(this._contentAge, historyMax);

    if (reset) this._resetCount++;
    return out;
  }
}
