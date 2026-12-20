/**
 * CameraUniforms — 单一来源（single source of truth）：所有 pass 共享的
 * 相机 uniform buffer 布局（CAMERA_UBO_SIZE = 336 字节）。
 *
 * WGSL 侧：每个 shader 声明相同的 `CameraUniforms` struct（不读 RTC 尾段的
 * shader 只声明前 6 个成员）：
 *
 *   struct CameraUniforms {
 *     viewMatrix      : mat4x4<f32>,   // @0   (64 B)
 *     projMatrix      : mat4x4<f32>,   // @64  (64 B)
 *     viewProjMatrix  : mat4x4<f32>,   // @128 (64 B)
 *     cameraPosition  : vec4<f32>,     // @192 (16 B) 世界空间相机位置，w 未用
 *     viewportSize    : vec2<f32>,     // @208 (8 B)
 *     @align(16) nearFar : vec2<f32>,  // @224 (8 B) x = near, y = far
 *     viewRotProj     : mat4x4<f32>,   // @240 (64 B) RTC 尾段，以下三段同
 *     camHi           : vec4<f32>,     // @304 (16 B)
 *     camLo           : vec4<f32>,     // @320 (16 B)
 *   }
 *
 * 对齐说明：本文件按「nearFar @224」布局写入。uniform 地址空间 `vec2<f32>` 的
 * 对齐规则随浏览器版本漂移（本机 Chrome 157.0.8103.80 实测按 8 B 自然对齐，
 * 与现行 WGSL 规范一致；此前版本 16 B；真机回读实锤 2026-11-24）。靠隐式对齐
 * 凑 @224 并不可靠，所以全部 13 份 `CameraUniforms` 副本都给 nearFar 显式
 * `@align(16)`，把偏移钉在 @224，布局与浏览器版本无关：
 *   - 读 RTC 尾段（viewRotProj / camHi / camLo）的 shader（GBufferShader、
 *     PickShader、TransparentShader）不钉则尾段整体前移 16 B：2026-11-24 起
 *     RTC 图元整片消失，2026-11-27 起世界坐标图元（三条裁剪路径全读尾段）一并消失；
 *   - 不读尾段的 shader 只用到 @208 及之前的成员（viewportSize 紧随 vec4，
 *     两种规则下同偏移），画面本来就不受影响——钉住是为了 13 份副本都与 CPU
 *     布局逐成员一致（tests/shaders/cameraUniformLayout.spec.ts 在两种规则下
 *     逐成员对账），不依赖「读没读尾段」这种会随改动失效的区分。
 *
 * 修改布局时：先改此文件与各 shader 的 struct（保持一致），再运行渲染验证。
 */

/** 共享相机 uniform buffer 的字节大小。 */
export const CAMERA_UBO_SIZE = 336;

/** 相机 UBO 各成员的字节偏移（必须与各 shader 的 CameraUniforms struct 一致）。 */
export const CAMERA_UBO_OFFSETS = {
  view: 0,
  proj: 64,
  viewProj: 128,
  position: 192,
  viewportSize: 208,
  nearFar: 224,
  // RTC（相对相机渲染，encoded camera）尾段：GBuffer / Pick / Transparent 三个
  // 图元着色器消费——flag=1/2 的 RTC 图元，以及 2026-11-27 起全部世界坐标图元的
  // 相机相对精度裁剪路径。这三个 pass 的相机缓冲必须写全尾段（Scene /
  // PickPass 内联写，TransparentPass 经 buildCameraRtcTail 写），缺了 = 裁剪
  // 坐标全 0、整片消失。其余 shader 的 CameraUniforms struct 未声明这些字段——
  // uniform 绑定允许 buffer 大于 struct，缺省写入 0 即可。
  viewRotProj: 240,
  camHi: 304,
  camLo: 320,
} as const;

/** 每帧写入相机 UBO 的字段值。矩阵为 16 元素列主序 Float32Array。 */
export interface CameraUniformValues {
  viewMatrix: Float32Array;
  projectionMatrix: Float32Array;
  viewProjectionMatrix: Float32Array;
  position: { x: number; y: number; z: number };
  viewportWidth: number;
  viewportHeight: number;
  near: number;
  far: number;
  /** RTC 深度路径：proj·viewRot（view 平移列置零，f64 预乘）。缺省写 0。 */
  viewRotProjMatrix?: Float32Array;
  /** RTC：相机位置 double-single 高/低位（f64 → fround 拆分）。缺省写 0。 */
  positionHi?: { x: number; y: number; z: number };
  positionLo?: { x: number; y: number; z: number };
}

/**
 * 将完整相机 UBO 载荷（336 B = 84 floats）写入 `data`。
 *
 * 调用方分配（或复用）Float32Array，连同本帧相机值一并传入；
 * 布局细节只存在于本模块，禁止在调用方手写偏移。
 */
export function writeCameraUniforms(data: Float32Array, camera: CameraUniformValues): void {
  data.set(camera.viewMatrix,           CAMERA_UBO_OFFSETS.view     >> 2);
  data.set(camera.projectionMatrix,     CAMERA_UBO_OFFSETS.proj     >> 2);
  data.set(camera.viewProjectionMatrix, CAMERA_UBO_OFFSETS.viewProj >> 2);

  const p = CAMERA_UBO_OFFSETS.position >> 2;
  data[p]     = camera.position.x;
  data[p + 1] = camera.position.y;
  data[p + 2] = camera.position.z;
  data[p + 3] = 1.0;

  const vp = CAMERA_UBO_OFFSETS.viewportSize >> 2;
  data[vp]     = camera.viewportWidth;
  data[vp + 1] = camera.viewportHeight;

  const nf = CAMERA_UBO_OFFSETS.nearFar >> 2; // = 56，见上方对齐说明
  data[nf]     = camera.near;
  data[nf + 1] = camera.far;

  // RTC 尾段（缺省 0）：f32 相对量在 ~1e-3 量级，深度绝对误差 ~亚毫米
  if (camera.viewRotProjMatrix) {
    data.set(camera.viewRotProjMatrix, CAMERA_UBO_OFFSETS.viewRotProj >> 2);
  }
  if (camera.positionHi) {
    const hi = CAMERA_UBO_OFFSETS.camHi >> 2;
    data[hi] = camera.positionHi.x;
    data[hi + 1] = camera.positionHi.y;
    data[hi + 2] = camera.positionHi.z;
    data[hi + 3] = 0.0;
  }
  if (camera.positionLo) {
    const lo = CAMERA_UBO_OFFSETS.camLo >> 2;
    data[lo] = camera.positionLo.x;
    data[lo + 1] = camera.positionLo.y;
    data[lo + 2] = camera.positionLo.z;
    data[lo + 3] = 0.0;
  }
}

/**
 * {@link buildCameraRtcTail} 的输入：相机的 view / proj 矩阵（列主序 16 元素
 * Float32Array）与位置（归一化 ECEF，f64）。结构类型——`Camera` 实例直接满足，
 * 本模块不依赖 scene/。
 */
export interface CameraRtcTailSource {
  viewMatrix: { values: Float32Array };
  projectionMatrix: { values: Float32Array };
  position: { x: number; y: number; z: number };
}

/** RTC 尾段的三个量：{@link CameraUniformValues} 的同名字段，必填。 */
export type CameraRtcTail = Required<
  Pick<CameraUniformValues, 'viewRotProjMatrix' | 'positionHi' | 'positionLo'>
>;

/**
 * TAA 相机抖动（亚像素样本偏移，第 ② 波）：`(x, y)` 单位 = **被抖动 pass 的视口像素**、y 向下，
 * 含义是「该帧像素 `(i, j)` 中心处的样本，取的是未抖动画面上 `(i + 0.5 + x, j + 0.5 + y)` 那个点」
 * （等价：抖动后的画面 = 未抖动画面整体平移 `(−x, −y)` 像素）。视口两项只用于把像素偏移
 * 换成 NDC 偏移（`2·x/viewportWidth`）。与 `scene/taaMath.ts` 的 `jitterProjection` 同口径
 * （那边按结构类型书写，不 import 本模块）。
 */
export type CameraJitter = {
  x: number;
  y: number;
  viewportWidth: number;
  viewportHeight: number;
};

/**
 * 给投影矩阵的副本加裁剪空间平移（f64；返回 16 元素列主序 `number[]`；不修改入参）。
 *
 * 与 `scene/taaMath.jitterProjection` 同一算式（本模块不依赖 scene/，所以各留一份；
 * `tests/scene/taaCameraJitter.spec.ts` 用逐位对账把两份钉在一起）。列主序通式：
 *   `P'[8]  −= jxNdc·P[11]`、`P'[9]  += jyNdc·P[11]`、
 *   `P'[12] −= jxNdc·P[15]`、`P'[13] += jyNdc·P[15]`，
 * `jxNdc = 2·x/W`、`jyNdc = 2·y/H`。本引擎 `P[11] = −1`、`P[15] = 0` → 只有 `[8]` / `[9]` 变。
 * 语义（世界点在抖动帧里的帧缓冲位置 = 未抖动位置 − `(x, y)` 像素）与 y 的符号推导见
 * `taaMath.jitterProjection` 的注释；该轴抖动为 0 / 非有限 / 视口非正 → 该轴元素原样复制。
 */
function applyJitterToProjection(proj: ArrayLike<number>, jitter: CameraJitter): number[] {
  const out = new Array<number>(16);
  for (let k = 0; k < 16; k++) out[k] = proj[k];
  if (jitter.x !== 0 && Number.isFinite(jitter.x) && jitter.viewportWidth > 0) {
    const jxNdc = (2 * jitter.x) / jitter.viewportWidth;
    out[8] -= jxNdc * proj[11];
    out[12] -= jxNdc * proj[15];
  }
  if (jitter.y !== 0 && Number.isFinite(jitter.y) && jitter.viewportHeight > 0) {
    const jyNdc = (2 * jitter.y) / jitter.viewportHeight;
    out[9] += jyNdc * proj[11];
    out[13] += jyNdc * proj[15];
  }
  return out;
}

/**
 * 复用壳：给 {@link buildCameraRtcTail} 传第三参 `out` 时按此形状就地重填（省掉每帧
 * `vr` / `m` / `new Float32Array(16)` / hi-lo / 返回对象共 6 个分配）。每个调用方
 * （Scene / TransparentPass）各持一份实例，不跨对象共享；返回值里的字段会被下一次
 * 调用覆盖，只可在调用后立即消费（写进 UBO / 拷贝），不可长期持有。
 */
export type CameraRtcTailScratch = CameraRtcTail;

/** 新建一份 {@link CameraRtcTailScratch}（16 + 3 + 3 个 f32，初值全 0）。 */
export function createCameraRtcTailScratch(): CameraRtcTailScratch {
  return {
    viewRotProjMatrix: new Float32Array(16),
    positionHi: { x: 0, y: 0, z: 0 },
    positionLo: { x: 0, y: 0, z: 0 },
  };
}

/**
 * 构造相机 UBO 的 RTC 尾段（@240 viewRotProj + @304 camHi + @320 camLo），供
 * {@link writeCameraUniforms} 的 `viewRotProjMatrix` / `positionHi` / `positionLo` 使用。
 *
 * 2026-11-27 从 `Scene._uploadCameraUBO()` 抽出（`PickPass._uploadCamera()` 是同一段
 * 的另一份内联副本，保持原样未改），供 `TransparentPass.updateCamera()` 使用：
 * 三个图元着色器的世界坐标图元裁剪都读尾段，半透明通道的相机缓冲不能再缺。
 * 2026-12-09（TAA 第 ② 波 A 批）起 `Scene._uploadCameraUBO()` 也改调本函数——不传抖动时
 * 输出与原内联写法逐位相同（`tests/scene/taaCameraJitter.spec.ts` 的 T2-4）。
 *   - viewRotProj = proj × viewRot：view 的平移列置零（只留旋转），f64 乘完再存 f32；
 *   - positionHi = fround(position)；positionLo = position − positionHi（double-single，
 *     hi + lo 在 f64 里精确还原 position）。
 * 累加顺序（k = 0..3 逐项相加）必须与 Scene / PickPass 那两处一致，三个 pass 的相机
 * 缓冲才逐位相同——半透明图元拿去和 G-Buffer 深度做 `depthCompare: 'less'` 的裁剪
 * 坐标才和不透明图元落在同一个网格上。改动这段算式时同步改那两处，并跑
 * tests/scene/transparentCameraRtcTail.spec.ts 与 taaCameraJitter.spec.ts（同帧逐位对账）。
 *
 * **可选第二参 `jitter`（TAA 抖动）只改 viewRotProj（@240），其余字段逐位不变**：
 * 抖动作用于光栅化入口的裁剪坐标（GBuffer 四条管线与 TransparentPass 必须用同一个抖动，
 * 半透明才拿得到与 G-Buffer 同一网格的深度）。`projectionMatrix`（@64）与
 * `viewProjectionMatrix`（@128）两段仍是**未抖动**相机（两个图元着色器都不读，§2.3）——
 * 新的读取者必须自己选：光栅化用抖动版，拾取 / 标注 / 视锥裁剪用未抖动版。
 * `PickPass._uploadCamera()` 的内联副本故意不抖动（拾取结果不能因抖动偏移）。
 * 省略 / `null` / 零抖动 → 与 2026-11-27 版逐位相同（零抖动走同一守卫路径，±0 也不动）。
 */
export function buildCameraRtcTail(
  camera: CameraRtcTailSource,
  jitter?: CameraJitter | null,
  out?: CameraRtcTailScratch,
): CameraRtcTail {
  const v = camera.viewMatrix.values;
  // 抖动只进投影的副本（f64）再参与同一个乘积；不传时直接用原 f32 数组，路径逐字未变。
  const pj = jitter ? applyJitterToProjection(camera.projectionMatrix.values, jitter) : camera.projectionMatrix.values;
  const m = out ? out.viewRotProjMatrix : new Float32Array(16);
  // vr = view 的平移列置零：前 3 列 = view 的旋转列（第 4 行 0），第 4 列 = (0, 0, 0, 1)。
  // 累加顺序 k = 0..3 与内联写法相同，结果逐位相同；直接落 f32（与「先存 f64 数组再
  // new Float32Array(m)」的舍入一致）。
  for (let c = 0; c < 4; c++) {
    const c0 = c === 3 ? 0 : v[c * 4];
    const c1 = c === 3 ? 0 : v[c * 4 + 1];
    const c2 = c === 3 ? 0 : v[c * 4 + 2];
    const c3 = c === 3 ? 1 : 0;
    const kc = c * 4;
    for (let r = 0; r < 4; r++) {
      let s = 0;
      s += pj[r] * c0;
      s += pj[4 + r] * c1;
      s += pj[8 + r] * c2;
      s += pj[12 + r] * c3;
      m[kc + r] = s;
    }
  }
  const px = camera.position.x, py = camera.position.y, pz = camera.position.z;
  const hx = Math.fround(px), hy = Math.fround(py), hz = Math.fround(pz);
  if (out) {
    out.positionHi.x = hx; out.positionHi.y = hy; out.positionHi.z = hz;
    out.positionLo.x = px - hx; out.positionLo.y = py - hy; out.positionLo.z = pz - hz;
    return out;
  }
  const positionHi = { x: hx, y: hy, z: hz };
  const positionLo = { x: px - hx, y: py - hy, z: pz - hz };
  return { viewRotProjMatrix: m, positionHi, positionLo };
}
