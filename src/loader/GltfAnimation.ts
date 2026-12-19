/**
 * GltfAnimation — glTF 节点 TRS 关键帧动画的纯函数求值（材质与色彩 W3 · R4）。
 *
 * 范围（与 `.omc/plans/w3-render-design.md` §3.1 一致）：
 *  - 通道：`translation` / `rotation` / `scale`（`weights` 形变通道忽略并 warn 一次）；
 *  - 插值：`LINEAR`（向量 lerp / 四元数 `Quaternion.slerp` 最短弧）、`STEP`、
 *    `CUBICSPLINE`（Hermite，按 glTF 规范 output 每关键帧 `[inTangent, value, outTangent]`；
 *    四元数分量逐分量求值后归一化）；
 *  - 时间：`loop` 取模（负数时间也折回 [0, duration)）、非循环夹取到 [0, duration]；
 *    退化时间轴（duration = 0 或相邻关键帧时间相同）不除零，取前一个关键帧的值。
 *
 * 纯函数（无 GPU / DOM 依赖），供 `Model` 播放时调用、单测直接验证（`tests/loader/gltfAnimation.spec.ts`）。
 * `trsToMatrix` / `multiplyMat4` 是 `GltfLoader` 既有静态实现的原样搬迁（逐式相同）：
 * loader 的 `nodeMatrix`（初始世界矩阵）与 Model 的动画节点世界矩阵共用同一实现，数值逐位一致。
 */
import { Quaternion } from '../math/Quaternion';
import type {
  ParsedGltfAnimation,
  ParsedGltfAnimationSampler,
} from './GltfLoader';

/** 单个节点的当前 TRS（evaluateAnimation 的读写状态；初值 = glTF 节点静态 TRS）。 */
export interface GltfNodeTrs {
  /** 平移 xyz。 */
  translation: [number, number, number];
  /** 旋转四元数 `[x, y, z, w]`（单位四元数）。 */
  rotation: [number, number, number, number];
  /** 缩放 xyz。 */
  scale: [number, number, number];
}

/**
 * TRS（平移 / 四元数旋转 [x,y,z,w] / 缩放）→ 列主序 4×4 矩阵（Float32Array）。
 * 与 `GltfLoader._trsToMatrix` 原实现逐式相同（含 Float32 运算顺序）。
 */
export function trsToMatrix(
  translation: [number, number, number],
  rotation: [number, number, number, number],
  scale: [number, number, number]
): Float32Array {
  const [tx, ty, tz] = translation;
  const [qx, qy, qz, qw] = rotation;
  const [sx, sy, sz] = scale;

  // Quaternion → rotation matrix
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
  const xx = qx * x2, xy = qx * y2, xz = qx * z2;
  const yy = qy * y2, yz = qy * z2, zz = qz * z2;
  const wx = qw * x2, wy = qw * y2, wz = qw * z2;

  const m = new Float32Array(16);
  // Column 0
  m[0] = (1 - (yy + zz)) * sx;
  m[1] = (xy + wz) * sx;
  m[2] = (xz - wy) * sx;
  m[3] = 0;
  // Column 1
  m[4] = (xy - wz) * sy;
  m[5] = (1 - (xx + zz)) * sy;
  m[6] = (yz + wx) * sy;
  m[7] = 0;
  // Column 2
  m[8]  = (xz + wy) * sz;
  m[9]  = (yz - wx) * sz;
  m[10] = (1 - (xx + yy)) * sz;
  m[11] = 0;
  // Column 3 (translation)
  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
  m[15] = 1;

  return m;
}

/** 列主序 4×4 矩阵乘法：result = a × b（与 `GltfLoader._multiplyMat4` 逐式相同）。 */
export function multiplyMat4(a: Float32Array, b: Float32Array): Float32Array {
  const r = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += a[k * 4 + row] * b[col * 4 + k];
      }
      r[col * 4 + row] = sum;
    }
  }
  return r;
}

/**
 * 动画时长（秒）= 全部 sampler 时间轴里的最大时间；无关键帧 / 空动画 → 0。
 * 与 sampler 顺序、通道是否引用无关（时间轴只看 input）。
 */
export function animationDuration(anim: ParsedGltfAnimation): number {
  let max = 0;
  for (const s of anim.samplers) {
    const times = s.input;
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      if (Number.isFinite(t) && t > max) max = t;
    }
  }
  return max;
}

/**
 * 时间夹取 / 取模：
 *  - `loop = true`：折回 [0, duration)（负数也折回，e.g. −0.5 → duration − 0.5）；
 *  - `loop = false`：夹到 [0, duration]。
 * 退化（duration ≤ 0 或非有限、timeSec 非有限）→ 0（时间轴为 0 的动画恒在起始关键帧）。
 */
export function wrapAnimationTime(timeSec: number, duration: number, loop = true): number {
  if (!(duration > 0) || !Number.isFinite(duration)) return 0;
  if (!Number.isFinite(timeSec)) return 0;
  if (loop) {
    const m = timeSec % duration;
    return m < 0 ? m + duration : m;
  }
  if (timeSec <= 0) return 0;
  if (timeSec >= duration) return duration;
  return timeSec;
}

/** 已 warn 过的动画（weights 通道只提醒一次；WeakSet 不阻止动画对象被回收）。 */
const warnedAnimations = new WeakSet<ParsedGltfAnimation>();

/** 返回 t 所在的关键帧区间下标 k（`times[k] <= t < times[k+1]`；越界夹到首 / 末关键帧）。 */
function keyIndexAt(times: Float32Array, keyCount: number, t: number): number {
  if (keyCount <= 1) return 0;
  if (t <= times[0]) return 0;
  const last = times[keyCount - 1];
  if (t >= last) return keyCount - 1;
  let lo = 0;
  let hi = keyCount - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** 读一个关键帧的 value 分量（CUBICSPLINE 跳过前面的 inTangent 切片）。 */
function readValue(
  output: Float32Array,
  stride: number,
  valueOffset: number,
  key: number,
  valueSize: number,
): number[] {
  const o = key * stride + valueOffset;
  const out = new Array<number>(valueSize);
  for (let c = 0; c < valueSize; c++) out[c] = output[o + c];
  return out;
}

function normalizeQuat(q: number[]): number[] {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(len > 1e-12)) return [0, 0, 0, 1];
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

/** 四元数 slerp（最短弧；`Quaternion.slerp` 同式，输入先归一化防非单位关键帧）。 */
function slerpQuat(a: number[], b: number[], t: number): number[] {
  const qa = normalizeQuat(a);
  const qb = normalizeQuat(b);
  const qs = new Quaternion(qa[0], qa[1], qa[2], qa[3]);
  const qe = new Quaternion(qb[0], qb[1], qb[2], qb[3]);
  const out = new Quaternion();
  Quaternion.slerp(qs, qe, t, out);
  return normalizeQuat([out.x, out.y, out.z, out.w]);
}

/**
 * 求值一个 channel sampler 在本地时间 t 处的值（返回 valueSize 个分量；无效采样器 → null）。
 * @param valueSize 3 = translation/scale，4 = rotation
 * @param isRotation rotation 通道：LINEAR 走 slerp、CUBICSPLINE 分量 Hermite 后归一化
 */
function sampleChannel(
  sampler: ParsedGltfAnimationSampler,
  t: number,
  valueSize: number,
  isRotation: boolean,
): number[] | null {
  const times = sampler.input;
  const output = sampler.output;
  const interpolation = sampler.interpolation;
  if (times.length === 0 || output.length === 0) return null;
  const stride = interpolation === 'CUBICSPLINE' ? valueSize * 3 : valueSize;
  const keyCount = Math.min(times.length, Math.floor(output.length / stride));
  if (keyCount <= 0) return null;
  const valueOffset = interpolation === 'CUBICSPLINE' ? valueSize : 0;

  if (interpolation === 'STEP') {
    return readValue(output, stride, valueOffset, keyIndexAt(times, keyCount, t), valueSize);
  }

  if (t <= times[0]) return readValue(output, stride, valueOffset, 0, valueSize);
  if (t >= times[keyCount - 1]) return readValue(output, stride, valueOffset, keyCount - 1, valueSize);

  const k = keyIndexAt(times, keyCount, t);
  const t0 = times[k];
  const t1 = times[k + 1];
  const dt = t1 - t0;
  // 退化时间轴（相邻关键帧时间相同 / 倒序）：不除零，取前一个关键帧的值
  if (!(dt > 0)) return readValue(output, stride, valueOffset, k, valueSize);
  const u = (t - t0) / dt;

  if (interpolation === 'LINEAR') {
    const v0 = readValue(output, stride, valueOffset, k, valueSize);
    const v1 = readValue(output, stride, valueOffset, k + 1, valueSize);
    if (isRotation) return slerpQuat(v0, v1, u);
    const out = new Array<number>(valueSize);
    for (let c = 0; c < valueSize; c++) out[c] = v0[c] + (v1[c] - v0[c]) * u;
    return out;
  }

  // CUBICSPLINE（Hermite，glTF 规范）：
  //   p(u) = (2u³−3u²+1)·v_k + (u³−2u²+u)·dt·outTangent_k
  //        + (−2u³+3u²)·v_{k+1} + (u³−u²)·dt·inTangent_{k+1}
  const o0 = k * stride;
  const o1 = (k + 1) * stride;
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;
  const out = new Array<number>(valueSize);
  for (let c = 0; c < valueSize; c++) {
    const p0 = output[o0 + valueSize + c];
    const b0 = output[o0 + 2 * valueSize + c]; // outTangent at key k
    const p1 = output[o1 + valueSize + c];
    const a1 = output[o1 + c];                 // inTangent at key k+1
    out[c] = h00 * p0 + h10 * dt * b0 + h01 * p1 + h11 * dt * a1;
  }
  return isRotation ? normalizeQuat(out) : out;
}

/**
 * 求值一条动画在 `timeSec` 处对节点 TRS 的影响（纯函数：直接改写 `trs[]` 里目标节点的
 * translation / rotation / scale；只有存在通道的属性被覆盖，未动画的属性保持原值）。
 *
 * @param anim    解析后的动画（`GltfLoader` 输出）
 * @param timeSec 原始时间（秒）；按 `loop` 取模 / 夹取到动画时长
 * @param trs     每节点当前 TRS（下标 = 节点下标；调用方负责初始化成节点静态 TRS）
 * @param loop    true = 循环（默认），false = 单次夹取
 * @returns 实际求值所用的本地时间（秒，已取模 / 夹取）
 */
export function evaluateAnimation(
  anim: ParsedGltfAnimation,
  timeSec: number,
  trs: GltfNodeTrs[],
  loop = true,
): number {
  const duration = animationDuration(anim);
  const t = wrapAnimationTime(timeSec, duration, loop);

  for (const channel of anim.channels) {
    if (channel.path !== 'translation' && channel.path !== 'rotation' && channel.path !== 'scale') {
      // weights（形变）通道：W3 不做形变，每个动画只 warn 一次并跳过
      if (!warnedAnimations.has(anim)) {
        warnedAnimations.add(anim);
        console.warn(
          `GltfAnimation: channel path "${String(channel.path)}" is not supported – ignored (only translation / rotation / scale)`
        );
      }
      continue;
    }
    const sampler = anim.samplers[channel.sampler];
    const target = trs[channel.node];
    if (!sampler || !target) continue;
    const isRotation = channel.path === 'rotation';
    const valueSize = isRotation ? 4 : 3;
    const value = sampleChannel(sampler, t, valueSize, isRotation);
    if (!value) continue;
    if (channel.path === 'translation') {
      target.translation[0] = value[0];
      target.translation[1] = value[1];
      target.translation[2] = value[2];
    } else if (channel.path === 'rotation') {
      target.rotation[0] = value[0];
      target.rotation[1] = value[1];
      target.rotation[2] = value[2];
      target.rotation[3] = value[3];
    } else {
      target.scale[0] = value[0];
      target.scale[1] = value[1];
      target.scale[2] = value[2];
    }
  }

  return t;
}
