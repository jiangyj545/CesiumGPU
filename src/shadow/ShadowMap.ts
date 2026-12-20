import { Context } from '../renderer/Context';
import { Frustum } from '../renderer/Frustum';
import { Camera } from '../scene/Camera';
import { DirectionalLight } from '../scene/DirectionalLight';
import { Primitive, getPbrMaterialBindGroupLayout } from '../scene/Primitive';
import { Cartesian3 } from '../math/Cartesian3';
import { Matrix4 } from '../math/Matrix4';
import {
  SHADOW_CUTOUT_FRAGMENT_ENTRY_POINT,
  SHADOW_CUTOUT_VERTEX_ENTRY_POINT,
  SHADOW_DEPTH_CUTOUT_SHADER,
  SHADOW_DEPTH_SHADER,
} from '../shaders/ShadowShader';
import { snapCascadeBox, splitDoubleSingle } from './shadowMath';

/**
 * ShadowMap — A1 CSSM 级联阴影管理器（引擎首个阴影系统）。
 *
 * 职责：
 *  1. 级联分割（视锥自适应，米制约定 → 归一化世界换算 `/EARTH_SCALE`）。
 *  2. 太阳方向正交矩阵拟合（光源视锥角点拟合 + 世界稳定的纹素对齐 + 近平面沿太阳
 *     方向拉宽一个 span，防止高于地表的 caster 被近平面裁掉）。第③波起一份拟合出两套
 *     矩阵：绝对坐标的 `viewProjAbs`（裁剪视锥 + 接收端旧字段）和无平移的 `rotProj` +
 *     double-single 中心（caster / 接收端的精确路径，见 {@link fitLightOrtho}）。
 *  3. 深度渲染：3 层 depth32float 纹理数组，每级联一个 depth-only render
 *     pass（无颜色目标、无 fragment 阶段）；caster 按该级联的光源视锥裁剪
 *     （{@link ShadowMap.casterCulling}，缺省开；包围球完全在盒外的不进深度 pass）。
 *  4. receiver 绑定：uniform（v2 = 512 B：旧字段 3×view-proj + 分割 + 纹素 + 参数，
 *     新字段 3×无平移矩阵 + 相机到级联中心的向量 + 滤波参数 + 深度范围）、
 *     2d-array 视图、comparison 采样器，供 LightingPass 组 2 采样。
 *
 * 挂载（Scene.render，Lighting 之前）：
 *   shadow.updateFrame(camera, lights) → shadow.execute(encoder, getOpaquePipeline)
 *   → lightingPass.setShadowSource(shadow.receiverBinding())
 *
 * prepare 幂等 + `_failed` 闸（OceanFFTWater 模式）：任何 GPU 构建/校验
 * 失败仅记录并强制 `enabled = false`，整帧零污染（无阴影 = 零回归）。
 */

/**
 * Receiver 组 2 UBO 大小（v2 = 512 B）。前 240 B 是第③波之前的旧字段（@0..@239：海面特效
 * OceanFFTShader 里那份接收端拷贝与向后兼容都在读，取值算法不变），其后是精确路径 + PCSS
 * 的新字段。全部成员是 vec4 / mat4x4；布局单一来源 `SHADOW_RECEIVER_OFFSETS`，
 * 与 ShadowShader.SHADOW_RECEIVER_MODULE 的 ShadowUniforms 逐成员对应。
 */
export const SHADOW_RECEIVER_UBO_SIZE = 512;

/**
 * 组 0 每级联的 ShadowView 大小：lightRotProj（@0，64 B）+ centerHi（@64）+ centerLo（@80）。
 * bind group 按 size 绑定这一段；UBO 步长仍是 256 B（CAM_UBO_STRIDE），其后不写、保持 0。
 */
export const SHADOW_VIEW_UBO_SIZE = 96;

/**
 * Receiver UBO 各成员的字节偏移（必须与 SHADOW_RECEIVER_MODULE 的 ShadowUniforms 一致；
 * tests/shadow/shadowShader.spec 用 WGSL 布局计算器对账）。
 */
export const SHADOW_RECEIVER_OFFSETS = {
  cascadeMatrix: 0,    // array<mat4x4<f32>, 3>  绝对光源 view-proj（旧接收端 / 海面用）
  splitEnds: 192,      // vec4  级联远边界（归一化）
  texelSizes: 208,     // vec4  每级联纹素世界尺寸（归一化）
  params: 224,         // vec4  enabled / depthBias / normalOffsetScale / mapSize
  cascadeRotProj: 240, // array<mat4x4<f32>, 3>  无平移的光源矩阵（精确路径）
  camToCenter: 432,    // array<vec4<f32>, 3>     xyz = 相机位置 − 级联中心；w = slopeBiasTexels（三个级联同值）
  params2: 480,        // vec4  滤波 / softness / maxRadiusTexels / depthBiasMeters（**米**）
  zRanges: 496,        // vec4  xyz = 每级联 zFar − zNear（**归一化**）；w = EARTH_SCALE（米 / 归一化）
} as const;

/** 每级联光源矩阵在共享 UBO 中的步长（minUniformBufferOffsetAlignment 安全值）。 */
const CAM_UBO_STRIDE = 256;

/**
 * 裁切深度管线的顶点槽 0（W3 · R2）：与 G-Buffer 相同的 8 float 交错布局（arrayStride 32），
 * 只声明位置（0）与 uv（2）——uv 给片元阶段采样 baseColor 贴图（见 SHADOW_DEPTH_CUTOUT_SHADER）。
 */
const SHADOW_CUTOUT_VERTEX_SLOT0: GPUVertexBufferLayout = {
  arrayStride: 32,
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },  // position
    { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
  ],
};

/**
 * 第③波新增参数的缺省值：类属性的初值，也是 updateFrame 夹取时的回退值。
 * 设计稿 S4 / S5：位置精确后 0.05 m 的世界单位偏置只需盖住光栅化舍入；
 * softness 0.08 = 半影半宽约为接收点离遮挡体距离的 8%；maxRadiusTexels 16 = 搜索 / 滤波
 * 半径上限（纹素）；slopeBiasTexels 1.25 = 斜率偏置的纹素倍数（取值依据见类属性注释）。
 */
export const SHADOW_DEFAULTS = {
  depthBiasMeters: 0.05,
  softness: 0.08,
  maxRadiusTexels: 16,
  slopeBiasTexels: 1.25,
} as const;

/**
 * 旧数值字段的缺省值（`depthBias` / `normalOffsetScale`，第③波之前就有）：类属性的初值，也是
 * updateFrame 写 UBO 前的防护回退值（非有限 / 负数 → 缺省；不改用户设的属性、不抛）。
 */
export const SHADOW_LEGACY_DEFAULTS = {
  depthBias: 0.0006,
  normalOffsetScale: 1.0,
} as const;

/** 新增参数的夹取：非有限 / 越界 → 缺省值（只作用于写进 UBO 的值，不抛、不改用户属性）。 */
function paramOrDefault(value: number, min: number, max: number, fallback: number): number {
  return Number.isFinite(value) && value >= min && value <= max ? value : fallback;
}

export const SHADOW_CASCADE_COUNT = 3;

/**
 * LightingPass 组 2 的绑定载荷（解耦：LightingPass 只 import 本类型，
 * 不 import ShadowMap 类，避免 scene→shadow→scene 环）。
 */
export interface ShadowReceiverBinding {
  /** 级联矩阵/分割/参数 uniform buffer。 */
  ubo: GPUBuffer;
  /** 3 层 depth32float 纹理的 2d-array 视图。 */
  textureView: GPUTextureView;
  /**
   * 比较采样器：createSampler({ compare: 'less' })，没给 magFilter / minFilter → WebGPU 缺省
   * nearest。每次深度比较只有 0 / 1（没有硬件双线性插值）。改成 linear 过滤是后续项（会改变
   * 全部偏置调参，需重扫验收 S2）。
   */
  comparisonSampler: GPUSampler;
}

/** 纯几何 — 视锥自适应级联分割（米制）。默认远端 10 km 覆盖：250m/1.5km/10km。 */
export function computeCascadeSplitEnds(
  frustumNearM: number,
  frustumFarM: number,
  maxCoverM: number = 10000,
): [number, number, number] {
  const fractions = [0.025, 0.15, 1.0];
  const far = Math.max(Math.min(frustumFarM, maxCoverM), 1);
  let e0 = far * fractions[0];
  let e1 = far * fractions[1];
  let e2 = far * fractions[2];
  // 近平面抬升：级联起点不得落在相机近平面之前（否则整层深度图恒空）。
  const base = Math.max(frustumNearM, 0.5);
  e0 = Math.max(e0, base * 1.2);
  e1 = Math.max(e1, e0 * 3);
  e2 = Math.max(e2, e1 * 3);
  return [e0, e1, e2];
}

/**
 * 级联拟合输出（v2，第③波）。一份拟合出两套矩阵：
 *  - `viewProjAbs`：绝对坐标的 view-proj——caster 级联裁剪的视锥 + 接收端 UBO 的旧字段
 *    cascadeMatrix（算法语义同旧：同样的角点、同样的每侧 5% 外扩，区别只是中心被取整了
 *    不到半格）；
 *  - `rotProj` + `centerHi` / `centerLo`：无平移的光源矩阵 + double-single 中心，给 caster
 *    与接收端的精确路径（小量相乘，不再有「约 1 的大数相乘相消」的米级深度噪声）。
 */
export interface LightOrthoFit {
  /** 无平移的光源矩阵 = 正交投影 × 光源旋转（xy 偏移相对 c′；f64 相乘后转 f32）。 */
  rotProj: Matrix4;
  /** 绝对光源 view-proj = rotProj × T(−c′)（f64 相乘后转 f32；列主序，NDC z ∈ [0,1]）。 */
  viewProjAbs: Matrix4;
  /** 世界稳定对齐后的级联中心 c′（f64）。 */
  center: Cartesian3;
  /** c′ 的 double-single 高位（f32）。 */
  centerHi: [number, number, number];
  /** c′ 的低位（c′ − 高位；上传时再舍入到 f32）。 */
  centerLo: [number, number, number];
  /** 该级联 x 向一个纹素对应的世界尺寸（归一化单位，normal-offset 用）。 */
  texelWorld: number;
  /** y 向纹素尺寸（归一化单位；正交盒 x / y 跨度不同时与 texelWorld 略有差别）。 */
  texelWorldY: number;
  /** 归一化深度范围 zFar − zNear（世界单位偏置 / 深度差换算成米用）。 */
  zRange: number;
  /** 光传播方向（世界，单位向量）= 正交基的 z 轴；接收端算斜率偏置（N·L）用。 */
  lightDir: Cartesian3;
}

/** f64 的 4×4 矩阵乘（列主序 16 元；累加顺序 k = 0 → 3，与 buildCameraRtcTail 相同）。 */
function multiplyMatrices64(a: readonly number[], b: readonly number[]): number[] {
  const r = new Array<number>(16).fill(0);
  for (let c = 0; c < 4; c++) {
    for (let row = 0; row < 4; row++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + row] * b[c * 4 + k];
      r[c * 4 + row] = s;
    }
  }
  return r;
}

/**
 * 纯几何 — 把视锥角点拟合到光源正交盒（设计稿 S1）。
 *
 * 角点均值 / 每侧 5% 外扩 / 世界稳定的纹素对齐见 `snapCascadeBox`（纯数学，可单独
 * 测）：下沿向下取整到整格、上沿 = 下沿 + mapSize 格，跨度不随相机平移变，所以**纹素恒等于
 * 网格步长**（`texelWorld === snapCascadeBox().gridX`）；网格步长本身只取固定阶梯上的值
 * （每级 +5.9%，第 2 轮修复 C），相机的微小运动不再改变步长——阴影纹素在世界空间不爬动。
 * 近 / 远平面沿光轴的拉宽同旧：
 * `zNear = lzMin − spanZ`、`zFar = lzMax + 0.5·spanZ`（caster 头顶空间）。矩阵全部 f64 相乘后
 * 转 f32：
 *  - rotProj：光源视图（基向量作行、平移列 = 0）× 正交投影（偏移相对 c′，都是小数）；
 *  - viewProjAbs：rotProj × T(−c′)——线性 3×4 部分与 rotProj 逐位相同，平移列是 O(1e4) 的
 *    大数（绝对坐标路径固有的舍入，所以精确路径不读它）；
 *  - center：c′ 的 double-single 拆分（fround 高位 + f64 相减的低位）。
 */
export function fitLightOrtho(
  corners: Cartesian3[],
  basis: { x: Cartesian3; y: Cartesian3; z: Cartesian3 },
  mapSize: number,
): LightOrthoFit {
  const box = snapCascadeBox(corners, basis, mapSize);
  const { lxMin, lxMax, lyMin, lyMax, lzMin, lzMax } = box;

  // 近平面沿太阳方向拉宽一整个 span（caster 头顶空间），远平面再放宽半 span。
  const spanZ = Math.max(lzMax - lzMin, 1e-9);
  const zNear = lzMin - spanZ;
  const zFar  = lzMax + spanZ * 0.5;

  const wx = lxMax - lxMin;
  const wy = lyMax - lyMin;
  const wz = zFar - zNear;

  // 光源旋转（列主序）：基向量作行 → rot[col*4+row]；平移列 = 0。
  const rot = [
    basis.x.x, basis.y.x, basis.z.x, 0,
    basis.x.y, basis.y.y, basis.z.y, 0,
    basis.x.z, basis.y.z, basis.z.z, 0,
    0, 0, 0, 1,
  ];
  // 正交投影 → WebGPU NDC z ∈ [0,1]：z' = (lz − zNear)/(zFar − zNear)；xy 偏移相对 c′。
  const ortho = [
    2 / wx, 0, 0, 0,
    0, 2 / wy, 0, 0,
    0, 0, 1 / wz, 0,
    -(lxMax + lxMin) / wx, -(lyMax + lyMin) / wy, -zNear / wz, 1,
  ];

  const rotProj64 = multiplyMatrices64(ortho, rot);
  const [ccx, ccy, ccz] = box.center;
  // rotProj × T(−c′)：只有平移列变（= rotProj 的三行各自点乘 −c′）。
  const viewProjAbs64 = multiplyMatrices64(rotProj64, [
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -ccx, -ccy, -ccz, 1,
  ]);

  const [hiX, loX] = splitDoubleSingle(ccx);
  const [hiY, loY] = splitDoubleSingle(ccy);
  const [hiZ, loZ] = splitDoubleSingle(ccz);
  return {
    rotProj: Matrix4.fromArray(rotProj64),
    viewProjAbs: Matrix4.fromArray(viewProjAbs64),
    center: new Cartesian3(ccx, ccy, ccz),
    centerHi: [hiX, hiY, hiZ],
    centerLo: [loX, loY, loZ],
    texelWorld: box.texelX,
    texelWorldY: box.texelY,
    zRange: wz,
    lightDir: basis.z,
  };
}

/** 纯几何 — 太阳方向正交基。z = 光传播方向（太阳→场景，同 DirectionalLight.direction）。 */
export function computeLightBasis(lightDir: Cartesian3): {
  x: Cartesian3; y: Cartesian3; z: Cartesian3;
} {
  const z = Cartesian3.normalize(lightDir, new Cartesian3());
  // 光轴近竖直时辅助向上向量退化 → 换 X 轴。
  const helper = Math.abs(z.z) > 0.99 ? Cartesian3.UNIT_X : Cartesian3.UNIT_Z;
  const x = Cartesian3.normalize(Cartesian3.cross(helper, z, new Cartesian3()), new Cartesian3());
  const y = Cartesian3.cross(z, x, new Cartesian3());
  return { x, y, z };
}

const _csmDir   = new Cartesian3();
const _csmUp    = new Cartesian3();
const _csmRight = new Cartesian3();

/** 纯几何 — 相机视锥子块 [nearNorm, farNorm] 的 8 个世界角点（归一化 ECEF）。 */
export function computeCascadeCorners(
  camera: Camera,
  nearNorm: number,
  farNorm: number,
  out: Cartesian3[],
): void {
  const pos   = camera.position;
  const dir   = Cartesian3.normalize(camera.direction, _csmDir);
  const up    = Cartesian3.normalize(camera.up, _csmUp);
  const right = Cartesian3.normalize(
    Cartesian3.cross(dir, up, _csmRight), _csmRight);

  // 半视场角正切按 Cesium 规则走集中推导点（fov 作用于宽高较大边）
  const { x: tanHalfFovX, y: tanHalfFovY } = Camera.tanHalfFovXY(
    camera.frustum.fov, camera.frustum.aspectRatio);
  const dists   = [nearNorm, farNorm];
  let k = 0;
  for (const d of dists) {
    const hw = d * tanHalfFovX;
    const hh = d * tanHalfFovY;
    for (const sy of [-1, 1]) {
      for (const sx of [-1, 1]) {
        const c = out[k++];
        c.x = pos.x + dir.x * d + right.x * hw * sx + up.x * hh * sy;
        c.y = pos.y + dir.y * d + right.y * hw * sx + up.y * hh * sy;
        c.z = pos.z + dir.z * d + right.z * hw * sx + up.z * hh * sy;
      }
    }
  }
}

/**
 * caster 包围球的保守余量（归一化单位 = 4 m / EARTH_SCALE）。视锥平面存成 f32，归一化
 * 坐标下相对误差约 1e-7（≈0.6 m）；级联盒 10 km 时平面常数的舍入再差到米级。球测试
 * 把半径放大这一点：宁可多画（多一次 draw call），不能漏画（漏画 = 阴影消失）。
 */
export const SHADOW_CASTER_CULL_MARGIN = 4 / Camera.EARTH_SCALE;

/**
 * 级联 caster 的裁剪判定：
 *  - `'draw'`   ：进该级联的深度 pass（球在视锥内，或与视锥边界搭着——保守）；
 *  - `'culled'` ：会画，但包围球完全在该级联光源视锥之外——不进深度 pass；
 *  - `'skip'`   ：`Primitive.drawShadow` 自己会早退（隐藏 / 半透明）——既不画也不算「已裁」。
 */
export type ShadowCasterCull = 'draw' | 'culled' | 'skip';

/**
 * 纯几何 — 某个 caster 对某个级联视锥的去留（见 {@link ShadowCasterCull}）。
 *
 * 只做级联视锥裁剪：横向（光源 xy）完全在盒外的几何不可能在盒内留下影子（阴影图是沿
 * 光向的正交深度图，片元只落在自己的光源 xy 处），所以球完全在外就可以不画；深度方向
 * 上盒外（近平面之前 / 远平面之后）的几何本来就会被 GPU 裁掉。**不做**「影子能否落进
 * 主相机视锥」的 CastTest——那要对接收端在正交盒外的采样行为做假设，风险高。
 *
 * 包围球是图元世界空间的保守球（`Primitive.boundingSphere`，已含 origin RTC 回加与 5%
 * 外扩）；顶点数据事后被 `updateVertices` 改到初始包围球之外的动态图元不在此保护范围
 * （与 GBufferPass / TransparentPass 的视锥裁剪同一前提）。
 */
export function cullShadowCaster(
  caster: Pick<Primitive, 'show' | 'translucent' | 'boundingSphere'>,
  frustum: Frustum,
): ShadowCasterCull {
  // 与 Primitive.drawShadow 开头的两个早退条件同源：被它们挡下的 caster 既不画也不算裁。
  if (!caster.show || caster.translucent) return 'skip';
  const sphere = caster.boundingSphere; // 复用对象：只在这里读一次，不留引用
  return frustum.intersectsSphere(sphere.center, sphere.radius + SHADOW_CASTER_CULL_MARGIN)
    ? 'draw'
    : 'culled';
}

export class ShadowMap {
  /** 总开关（默认关 —— 关闭时全链路零开销、零回归）。 */
  enabled = false;

  /** 每级联阴影图边长（像素）。改动后下一次 prepare 重建纹理。 */
  mapSize = 2048;

  /**
   * 深度偏移（归一化深度单位，占级联 z 跨度比例）。只给读旧字段的接收端用（海面特效
   * OceanFFTShader 里那份拷贝）；光照 pass 的精确路径用 {@link ShadowMap.depthBiasMeters}。
   * updateFrame 写 UBO 前防护：非有限 / 负数 → 用 {@link SHADOW_LEGACY_DEFAULTS} 的缺省
   * （不改本属性、不抛）。
   */
  depthBias: number = SHADOW_LEGACY_DEFAULTS.depthBias;

  /**
   * 深度偏移（米，世界单位）——精确路径的偏置。三个级联口径一致；位置重建精确后只需盖住
   * 光栅化舍入，0.05 m 足够（设计稿 S4）。updateFrame 夹取：非有限 / 不在 [0, 100] → 缺省。
   */
  depthBiasMeters: number = SHADOW_DEFAULTS.depthBiasMeters;

  /**
   * Normal-offset 强度（纹素倍数）：沿地表法线把采样点抬离表面，斜面自阴影的主防线。
   * 第③波缺省 2 → 1：按 135 页机位的实测纹素（级联 0 约 0.155 m、级联 1 约 1.07 m），2 个纹素
   * 是 0.31 m / 2.1 m，接触处漏光明显（随视场与机位变，以所在级联的实际纹素为准）。
   * updateFrame 写 UBO 前防护：非有限 / 负数 → 用 {@link SHADOW_LEGACY_DEFAULTS} 的缺省
   * （不改本属性、不抛）。
   */
  normalOffsetScale: number = SHADOW_LEGACY_DEFAULTS.normalOffsetScale;

  /**
   * 软阴影滤波档：`'pcss'`（缺省，接触硬化：按接收点离遮挡体的距离定半影宽度）或
   * `'pcf3x3'`（低开销的 3×3 PCF）。updateFrame 只认这两个字面量，其余值按 `'pcss'`。
   */
  filter: 'pcf3x3' | 'pcss' = 'pcss';

  /**
   * PCSS 柔度：半影半宽 ≈ softness × 接收点离遮挡体的距离（米）。0.08 时 20 m 高的楼在
   * 45° 太阳下、离楼 20 m 处半影约 1.6 m。updateFrame 夹取：非有限 / 不在 [0, 1] → 缺省。
   */
  softness: number = SHADOW_DEFAULTS.softness;

  /**
   * PCSS 遮挡体搜索与滤波的半径上限（纹素）。updateFrame 夹取：非有限 / 不在 [1, 64] → 缺省。
   * 最坏 12 + 22 = 34 次采样 / 像素；没搜到遮挡体时早退为一次中心比较采样（第 4 轮 E：不再直接判全亮）。
   */
  maxRadiusTexels: number = SHADOW_DEFAULTS.maxRadiusTexels;

  /**
   * 斜率缩放的深度偏置（纹素倍数）：阴影图一个纹素跨过斜面产生的深度差 ≈ 纹素 × tanθ，受光面
   * 越斜自阴影越多——偏置里加「纹素米数 × slopeBiasTexels × tanθ」（tanθ 夹到 8，覆盖到约 7°
   * 太阳高度角；常量 SHADOW_SLOPE_TAN_CLAMP 在 shadowMath.ts），与恒定偏置、
   * 法线偏移叠加。打包在接收端 UBO 的 camToCenter[ci].w（三个级联同值）。updateFrame 夹取：
   * 非有限 / 不在 [0, 4] → 缺省。
   *
   * 缺省 1.25（第 4 轮 D；原 1.0）：真机上 1.0 时太阳 10° 的地面自投影麻点还剩 0.007%–0.017%，
   * 1.25–1.5 清干净；接触缝隙的代价 45° / 20° 为 0、10° ≤ 0.06 纹素。
   */
  slopeBiasTexels: number = SHADOW_DEFAULTS.slopeBiasTexels;

  /**
   * caster 级联视锥裁剪开关（缺省 true）：每个级联用本帧的光源正交 view-proj 提一次
   * 视锥，包围球完全在盒外的 caster 不进该级联的深度 pass（判定见 `cullShadowCaster`）。
   * false = 旧行为（逐 caster 全画），供 A/B 验证。
   */
  casterCulling = true;

  private readonly _context: Context;
  private readonly _casters = new Set<Primitive>();

  private _texture: GPUTexture | null = null;
  private _layerViews: (GPUTextureView | null)[] = [null, null, null];
  private _arrayView: GPUTextureView | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _preparedFor: GPURenderPipeline | null = null;
  private _camUBO: GPUBuffer | null = null;
  private _camBGs: (GPUBindGroup | null)[] = [null, null, null];
  private _receiverUBO: GPUBuffer | null = null;
  private _comparisonSampler: GPUSampler | null = null;
  private _binding: ShadowReceiverBinding | null = null;

  private _needsRebuild = false;
  private _prepared = false;
  private _failed = false;

  // ── Alpha 裁切阴影（材质与色彩 W3 · R2）──────────────────────────────────────
  /**
   * PBR 材质组 2 的 BGL 身份（`GBufferPass.getPbrMaterialBGL()` 或
   * `getPbrMaterialBindGroupLayout(device)` 同款缓存对象）。null = 尚未注入 / 尚无 PBR 图元：
   * 遇到 MASK caster 时再惰性取同一身份（`setPbrMaterialBGL` 幂等；同一身份不重建）。
   */
  private _pbrMaterialBGL: GPUBindGroupLayout | null = null;
  /** prepare 缓存的组 0 / 组 1 BGL 身份（裁切管线布局复用；teardown 置空）。 */
  private _camBGL: GPUBindGroupLayout | null = null;
  private _modelBGL: GPUBindGroupLayout | null = null;
  /** 惰性建的裁切深度管线对（单面 cull back / 双面 cull none）+ 构建时用的组 2 身份。 */
  private _cutoutSingle: GPURenderPipeline | null = null;
  private _cutoutDouble: GPURenderPipeline | null = null;
  private _cutoutPbrBGL: GPUBindGroupLayout | null = null;
  /** 裁切管线构建失败（记录一次后永久退回普通深度管线，不影响其它 caster）。 */
  private _cutoutFailed = false;
  /** 异步裁切管线构建在途（`createRenderPipelineAsync` 未 resolve 前不重复发起）。 */
  private _cutoutBuildPending = false;
  /** 在途构建所用的组 2 BGL 身份（与 `_cutoutBuildPending` 配套）。 */
  private _cutoutPendingBGL: GPUBindGroupLayout | null = null;
  /** 构建代际：teardown / 换 BGL 后递增，迟到的旧 Promise 结果（resolve / reject）一律丢弃。 */
  private _cutoutBuildToken = 0;

  /**
   * 每帧矩阵与参数（updateFrame 更新；execute / receiver UBO 消费）。`_viewProjs[i]` 是
   * 绝对坐标的 view-proj（fitLightOrtho 的 viewProjAbs）：裁剪视锥 + 接收端旧字段 cascadeMatrix；
   * `_camData` 每级联 64 float 里只有前 24 个有值（rotProj 16 + centerHi 4 + centerLo 4）。
   */
  private readonly _viewProjs: Matrix4[] = [
    new Matrix4(), new Matrix4(), new Matrix4(),
  ];
  private _splitEndsM: [number, number, number] = [250, 1500, 10000];
  private readonly _texelSizes = new Float32Array(3);
  private readonly _rxData = new Float32Array(SHADOW_RECEIVER_UBO_SIZE / 4);
  private readonly _camData = new Float32Array((CAM_UBO_STRIDE / 4) * SHADOW_CASCADE_COUNT);
  private readonly _corners: Cartesian3[] = Array.from(
    { length: 8 }, () => new Cartesian3());

  constructor(context: Context) {
    this._context = context;
  }

  // ── Caster 注册 API ─────────────────────────────────────────────────────────

  /** 注册阴影投射体（Primitive 系：Primitive / Model 子图元 / Tileset3D 图元 / 地形图元）。 */
  addCaster(primitive: Primitive): void {
    this._casters.add(primitive);
  }

  /** 取消注册。返回是否确实移除。 */
  removeCaster(primitive: Primitive): boolean {
    return this._casters.delete(primitive);
  }

  /** 当前 caster 数（验证 / 调试）。 */
  get casterCount(): number { return this._casters.size; }

  /**
   * 本帧三个级联的远边界（米制，验证 / 调试；`enabled=true` 时每帧 `updateFrame` 重算）。**仅 `enabled=true` 时随
   * 相机 / 级联更新**：总开关关闭时 `updateFrame` 早退，这里返回初值或最后一次开启时的旧值（同时
   * `execute` / `receiverBinding` 也本就早退，渲染与 GPU 输出不受影响；只影响调试读数、HUD）。
   */
  get splitEndsMetres(): readonly [number, number, number] { return this._splitEndsM; }

  /** 调试：深度 pass 累计执行次数与累计 draw 调用数（验证探针用）。 */
  debugDepthPassCount = 0;
  debugDrawCallCount = 0;

  /**
   * 调试：本帧实际调用 `drawShadow` 的 caster 次数（跨级联求和；`execute` 开头清零）。
   * 与 `debugDrawCallCount` 的口径相同（调用次数），只是按帧计——后者是累计值。
   */
  debugCastersDrawn = 0;

  /**
   * 调试：本帧被级联视锥裁掉的 caster 次数（跨级联求和；`execute` 开头清零）。只计
   * 「会画却被裁」的：隐藏 / 半透明的 caster 不算（它们本来就不画）。
   */
  debugCastersCulled = 0;

  /**
   * 改变阴影图分辨率（256–8192，四舍五入到整数）。只置「需要重建」标志：旧纹理要到下一次
   * execute → prepare 才退役并重建（同尺寸且本就不需要重建时早退，什么都不做）。
   */
  setMapSize(px: number): void {
    const s = Math.min(Math.max(Math.round(px), 256), 8192);
    if (s === this.mapSize && !this._needsRebuild) return;
    this.mapSize = s;
    this._needsRebuild = true;
  }

  /**
   * 下发 PBR 材质组 2 的 BGL 身份（alpha 裁切阴影，W3 · R2）。幂等：同一对象重复下发为 no-op；
   * 换了对象 → 作废已建的裁切管线（下一次遇到 MASK caster 时按新身份重建）。传 null = 清空。
   * Scene 可在 `GBufferPass.prepare()` 后调用；不调用也行——遇到 MASK caster 时按
   * `getPbrMaterialBindGroupLayout(device)` 取同一缓存身份（与 `buildPbrPipelines` 同源）。
   */
  setPbrMaterialBGL(layout: GPUBindGroupLayout | null): void {
    if (layout === this._pbrMaterialBGL) return;
    this._pbrMaterialBGL = layout;
    this._cutoutSingle = null;
    this._cutoutDouble = null;
    this._cutoutPbrBGL = null;
    // 在途异步构建按代际丢弃（旧 BGL 的 resolve/reject 不得写到新 BGL 的缓存/失败闸）。
    this._cutoutBuildPending = false;
    this._cutoutPendingBGL = null;
    this._cutoutBuildToken++;
  }

  // ── 帧驱动 ──────────────────────────────────────────────────────────────────

  /**
   * 每帧 CPU 侧：级联分割 + 光源正交矩阵拟合 + 两块 UBO 数据填充。
   * 纯数学，不触碰 device（GPU 资源由 execute 内 prepare 惰性创建）。
   */
  updateFrame(camera: Camera, lights: DirectionalLight[]): void {
    // 总开关关闭 → 跳过整套级联拟合与 UBO 打包（关闭时 execute / receiverBinding 本就早退，
    // CPU 侧数组没有消费者）。updateFrame 每帧全量重算、无增量缓存，所以重新 enabled=true
    // 后的第一帧（Scene.render 先 updateFrame 再 execute）就是完整结果。
    if (!this.enabled || lights.length === 0) return;
    const ld = lights[0].direction;
    const dir = new Cartesian3(ld[0], ld[1], ld[2]);

    // 米制 ↔ 归一化换算（约定：米制距离 / EARTH_SCALE）。
    const nearM = Math.max(camera.frustum.near * Camera.EARTH_SCALE, 0.5);
    const farM  = camera.frustum.far * Camera.EARTH_SCALE;
    this._splitEndsM = computeCascadeSplitEnds(nearM, farM);

    const basis = computeLightBasis(dir);

    // 第③波新增参数夹取：非有限 / 越界 → 缺省；filter 只认 'pcf3x3'，其余一律按 'pcss'。
    const filterMode = this.filter === 'pcf3x3' ? 0 : 1;
    const softness = paramOrDefault(this.softness, 0, 1, SHADOW_DEFAULTS.softness);
    const maxRadiusTexels = paramOrDefault(this.maxRadiusTexels, 1, 64, SHADOW_DEFAULTS.maxRadiusTexels);
    const depthBiasMeters = paramOrDefault(this.depthBiasMeters, 0, 100, SHADOW_DEFAULTS.depthBiasMeters);
    const slopeBiasTexels = paramOrDefault(this.slopeBiasTexels, 0, 4, SHADOW_DEFAULTS.slopeBiasTexels);

    // Receiver UBO 载荷（布局见 SHADOW_RECEIVER_MODULE 文档 / SHADOW_RECEIVER_OFFSETS）。
    // 先清零：新字段里的逐级联量在下面的循环里写，旧字段与 params2 / zRanges 在循环后写。
    const rx = this._rxData;
    rx.fill(0);
    const rotProj0 = SHADOW_RECEIVER_OFFSETS.cascadeRotProj / 4;
    const camToCenter0 = SHADOW_RECEIVER_OFFSETS.camToCenter / 4;
    const zRanges0 = SHADOW_RECEIVER_OFFSETS.zRanges / 4;
    const camPos = camera.position;

    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const nN = (i === 0 ? 0 : this._splitEndsM[i - 1]) / Camera.EARTH_SCALE;
      const fN = this._splitEndsM[i] / Camera.EARTH_SCALE;
      computeCascadeCorners(camera, nN, fN, this._corners);
      const fit = fitLightOrtho(this._corners, basis, this.mapSize);
      this._viewProjs[i] = fit.viewProjAbs;
      this._texelSizes[i] = fit.texelWorld;
      // 组 0（ShadowView，96 B）= rotProj 16 + centerHi 4 + centerLo 4。写入步长必须与 bind
      // group 的 256B 偏移一致（= 64 float），否则级联 1/2 的 bind group 读到零矩阵，深度图恒空。
      const cam0 = i * (CAM_UBO_STRIDE / 4);
      this._camData.set(fit.rotProj.values, cam0);
      this._camData.set(fit.centerHi, cam0 + 16);
      this._camData.set(fit.centerLo, cam0 + 20);
      // 接收端新字段：无平移的光源矩阵、相机 → 级联中心的向量（f64 相减后转 f32：小量，
      // 不带绝对坐标的量化噪声；w = 斜率偏置，三个级联同值）、该级联的归一化深度范围。
      rx.set(fit.rotProj.values, rotProj0 + i * 16);
      rx[camToCenter0 + i * 4]     = camPos.x - fit.center.x;
      rx[camToCenter0 + i * 4 + 1] = camPos.y - fit.center.y;
      rx[camToCenter0 + i * 4 + 2] = camPos.z - fit.center.z;
      rx[camToCenter0 + i * 4 + 3] = slopeBiasTexels;
      rx[zRanges0 + i] = fit.zRange;
    }

    // 旧字段（@0..@239）：索引与取值算法同第③波之前——海面特效里那份旧接收端
    // （OceanFFTShader 的 ShadowUniforms，240 B）还在读它们；合法入参下逐位不变。
    rx.set(this._viewProjs[0].values, 0);
    rx.set(this._viewProjs[1].values, 16);
    rx.set(this._viewProjs[2].values, 32);
    const es = Camera.EARTH_SCALE;
    rx[48] = this._splitEndsM[0] / es;
    rx[49] = this._splitEndsM[1] / es;
    rx[50] = this._splitEndsM[2] / es;
    rx[52] = this._texelSizes[0];
    rx[53] = this._texelSizes[1];
    rx[54] = this._texelSizes[2];
    rx[56] = 1.0; // params.x enabled（receiverBinding 已含开关闸，双保险）
    // 旧字段里的两个数值参数同样防护（非有限 / 负数 → 类属性初值；不改用户属性、不抛）：它们原先
    // 直接写入，赋 NaN / −1 会原样进 UBO——海面那份旧接收端拿 NaN 的 normalOffsetScale 算
    // offsetPos 会整片 NaN、阴影全丢。合法值（含 0）照写，旧字段对合法入参逐位不变。
    rx[57] = paramOrDefault(this.depthBias, 0, Number.POSITIVE_INFINITY, SHADOW_LEGACY_DEFAULTS.depthBias);
    rx[58] = paramOrDefault(this.normalOffsetScale, 0, Number.POSITIVE_INFINITY, SHADOW_LEGACY_DEFAULTS.normalOffsetScale);
    rx[59] = this.mapSize;

    // params2 = 滤波档 / 柔度 / 半径上限（纹素）/ 世界单位偏置（米）；
    // zRanges.w = EARTH_SCALE（着色器把归一化纹素尺寸换成米用）。
    rx[SHADOW_RECEIVER_OFFSETS.params2 / 4]     = filterMode;
    rx[SHADOW_RECEIVER_OFFSETS.params2 / 4 + 1] = softness;
    rx[SHADOW_RECEIVER_OFFSETS.params2 / 4 + 2] = maxRadiusTexels;
    rx[SHADOW_RECEIVER_OFFSETS.params2 / 4 + 3] = depthBiasMeters;
    rx[zRanges0 + 3] = es;
  }

  /**
   * 级联深度渲染：每级联一个 depth-only render pass（同 encoder）。
   * `getOpaquePipeline` 惰性取共享 G-Buffer 管线 —— 阴影管线组 1 必须
   * 按身份复用其 BGL1，Primitive 的模型 bind group 才能跨管线共用。
   *
   * caster 裁剪（`casterCulling`）：每个级联只提一次视锥（不是每个 caster 一次），矩阵
   * 就是本帧 `updateFrame` 拟合的绝对坐标 view-proj（`_viewProjs[i]` = fitLightOrtho 的
   * `viewProjAbs`）。深度 pass 的着色器画的是同一个盒的无平移版（组 0 的 `rotProj` +
   * double-single 中心），两者只差 f32 舍入。`updateFrame` 没跑过时 `_viewProjs` 是全零
   * 矩阵——提出来平面系数全 0，球测试恒真，只会多画。
   */
  execute(
    encoder: GPUCommandEncoder,
    getOpaquePipeline: () => GPURenderPipeline | null,
  ): void {
    // 本帧计数先清零：早退的帧（关 / 无 caster）读出来也是 0，探针不会拿到上一帧的数。
    this.debugCastersDrawn  = 0;
    this.debugCastersCulled = 0;
    if (!this.enabled || this._failed || this._casters.size === 0) return;
    const opaque = getOpaquePipeline();
    if (!opaque) return;

    this.prepare(opaque);
    if (!this._prepared || !this._pipeline || !this._camUBO || !this._receiverUBO) return;

    this._context.writeBuffer(this._camUBO, 0, this._camData);
    this._context.writeBuffer(this._receiverUBO, 0, this._rxData);

    for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
      const view = this._layerViews[i];
      const camBG = this._camBGs[i];
      if (!view || !camBG) continue;

      const frustum = this.casterCulling
        ? Frustum.fromViewProjection(this._viewProjs[i])
        : null;

      const pass = encoder.beginRenderPass({
        label: `Shadow.CascadeDepth[${i}]`,
        colorAttachments: [],
        depthStencilAttachment: {
          view,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      let currentPipeline: GPURenderPipeline = this._pipeline;
      pass.setPipeline(currentPipeline);
      pass.setBindGroup(0, camBG);
      for (const caster of this._casters) {
        if (frustum) {
          const decision = cullShadowCaster(caster, frustum);
          if (decision !== 'draw') {
            if (decision === 'culled') this.debugCastersCulled++;
            continue;
          }
        }
        // alpha 裁切阴影（W3 · R2）：PBR + MASK → 切裁切管线并绑组 2（PbrMaterial UBO + 贴图）。
        // 组 2 绑定未由 `drawPbr` 建出（首帧 / 从未进过主视锥的 caster）时按需调
        // `ensurePbrMaterialBindGroup` 即时建出；仍建不出 / 裁切管线仍在异步构建 → 普通深度管线。
        let cutout: GPURenderPipeline | null = null;
        let bindGroup2: GPUBindGroup | null = null;
        if (caster.isAlphaMask === true && !this._cutoutFailed) {
          bindGroup2 = caster.pbrMaterialBindGroup;
          if (bindGroup2 == null) {
            const bgl = this._pbrMaterialBGL ?? caster.pbrMaterialBindGroupLayout
              ?? getPbrMaterialBindGroupLayout(this._context.device);
            bindGroup2 = caster.ensurePbrMaterialBindGroup(bgl);
          }
          if (bindGroup2 != null) {
            cutout = this._cutoutPipelineFor(caster.doubleSided === true, caster.pbrMaterialBindGroupLayout);
          }
        }
        if (cutout !== null && bindGroup2 !== null) {
          if (currentPipeline !== cutout) {
            pass.setPipeline(cutout);
            currentPipeline = cutout;
          }
          pass.setBindGroup(2, bindGroup2);
        } else if (currentPipeline !== this._pipeline) {
          pass.setPipeline(this._pipeline);
          currentPipeline = this._pipeline;
        }
        // 逐 caster 绑定组 1（模型 UBO/纹理）+ 顶点索引缓冲并绘制。
        caster.drawShadow(pass, camBG);
        this.debugDrawCallCount++;
        this.debugCastersDrawn++;
      }
      pass.end();
      this.debugDepthPassCount++;
    }
  }

  /**
   * LightingPass 组 2 绑定载荷。null = 阴影未激活（LightingPass 走无阴影
   * 管线变体 —— 关灯零回归的根源）。开关关闭 / 未就绪 / 失败 / 无 caster
   * 均返回 null。
   */
  receiverBinding(): ShadowReceiverBinding | null {
    if (!this.enabled || this._failed || !this._prepared) return null;
    if (this._casters.size === 0) return null;
    return this._binding;
  }

  // ── GPU 资源 ────────────────────────────────────────────────────────────────

  /** 构建 / 重建 GPU 资源。幂等；失败置 `_failed` 并强制关阴影（OceanFFTWater 闸模式）。 */
  private prepare(opaquePipeline: GPURenderPipeline): void {
    if (this._prepared && !this._needsRebuild && this._preparedFor === opaquePipeline) return;
    try {
      this._teardownGpu();
      const device = this._context.device;
      const s = this.mapSize;

      // 3 层 depth32float 纹理数组。
      this._texture = device.createTexture({
        label: 'Shadow.CascadeAtlas',
        size: { width: s, height: s, depthOrArrayLayers: SHADOW_CASCADE_COUNT },
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
        this._layerViews[i] = this._texture.createView({
          label: `Shadow.CascadeAtlas.layer${i}`,
          dimension: '2d',
          baseArrayLayer: i,
          arrayLayerCount: 1,
        });
      }
      this._arrayView = this._texture.createView({
        label: 'Shadow.CascadeAtlas.array',
        dimension: '2d-array',
        baseArrayLayer: 0,
        arrayLayerCount: SHADOW_CASCADE_COUNT,
      });

      this._camUBO = device.createBuffer({
        label: 'Shadow.CascadeViewProjUBO',
        size: CAM_UBO_STRIDE * SHADOW_CASCADE_COUNT,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._receiverUBO = device.createBuffer({
        label: 'Shadow.ReceiverUBO',
        size: SHADOW_RECEIVER_UBO_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      // 比较采样器：没给 magFilter / minFilter → WebGPU 缺省 nearest，每次比较只有 0 / 1（不是
      // 硬件双线性比较）。改成 linear 过滤是后续项（会改变全部偏置调参，需重扫验收 S2）。
      this._comparisonSampler = this._context.createSampler({ compare: 'less' });

      const shader = device.createShaderModule({
        code: SHADOW_DEPTH_SHADER,
        label: 'ShadowDepthShader',
      });
      const camBGL = device.createBindGroupLayout({
        label: 'Shadow.BGL0',
        entries: [{
          binding: 0,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'uniform' },
        }],
      });
      // 组 1 按身份复用 G-Buffer 管线 BGL1 —— Primitive._opaqueModelBindGroup
      // 以该布局对象创建，跨管线共用必须同一身份（先例 buildUnlitPipeline）。
      const modelBGL = opaquePipeline.getBindGroupLayout(1);
      this._camBGL = camBGL;
      this._modelBGL = modelBGL;
      this._pipeline = device.createRenderPipeline({
        label: 'Shadow.CascadeDepthPipeline',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [camBGL, modelBGL],
        }),
        vertex: {
          module: shader,
          entryPoint: 'vs_main',
          buffers: [{
            arrayStride: 32, // 与 G-Buffer 相同的 8 float 交错布局
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' }, // position
            ],
          }],
        },
        // 无颜色目标 → fragment 阶段可省略（WebGPU 规范）。
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });

      // 每级联一个光源 bind group：同一 UBO 的 256B 对齐偏移，绑 96 B 的 ShadowView
      // （rotProj + centerHi + centerLo）。size 写小了着色器会读到零中心——RTC 图元整片跑偏。
      const layout = this._pipeline.getBindGroupLayout(0);
      for (let i = 0; i < SHADOW_CASCADE_COUNT; i++) {
        this._camBGs[i] = device.createBindGroup({
          label: `Shadow.CascadeBG${i}`,
          layout,
          entries: [{
            binding: 0,
            resource: { buffer: this._camUBO, offset: i * CAM_UBO_STRIDE, size: SHADOW_VIEW_UBO_SIZE },
          }],
        });
      }

      this._binding = {
        ubo: this._receiverUBO,
        textureView: this._arrayView,
        comparisonSampler: this._comparisonSampler,
      };

      this._prepared = true;
      this._preparedFor = opaquePipeline;
      this._needsRebuild = false;
      this._failed = false;
    } catch (e) {
      // 失败闸：整帧零污染（无阴影 = 无阴影管线 = 零回归）。
      this._failed = true;
      this.enabled = false;
      this._teardownGpu();
      console.error('ShadowMap.prepare failed, shadows disabled:', e);
    }
  }

  /**
   * 取（或惰性构建）alpha 裁切深度管线（W3 · R2）。布局 = `[camBGL, 组1=opaque BGL1, 组2=PbrMaterial BGL]`
   *（组 0 / 1 / 2 全部按身份复用：camBGL 来自本类 prepare，组 1 来自 opaquePipeline 的 BGL1，
   * 组 2 来自 `setPbrMaterialBGL` / caster / `getPbrMaterialBindGroupLayout(device)` 同一缓存对象）。
   * 两条变体：单面 cull back / 双面 cull none（`Primitive.doubleSided`）。
   *
   * 异步构建（审查 R2）：WebGPU 管线校验失败是「返回无效管线 / Promise reject」而非同步抛错，
   * 故优先 `device.createRenderPipelineAsync`：未 resolve 前返回 null（本帧走普通深度管线），
   * resolve 后缓存复用；reject 才置 `_cutoutFailed`（记录一次 `console.error`，后续 caster 永久
   * 退回普通深度管线，不动 `enabled`）。旧桩设备缺 `createRenderPipelineAsync` 时退回同步
   * `createRenderPipeline`（保留兼容）。返回 null = 当前不可用。
   */
  private _cutoutPipelineFor(
    doubleSided: boolean,
    casterBGL: GPUBindGroupLayout | null,
  ): GPURenderPipeline | null {
    if (this._cutoutFailed) return null;
    if (!this._camBGL || !this._modelBGL) return null;
    const pbrBGL = this._pbrMaterialBGL ?? casterBGL ?? getPbrMaterialBindGroupLayout(this._context.device);
    if (this._cutoutSingle && this._cutoutDouble && this._cutoutPbrBGL === pbrBGL) {
      return doubleSided ? this._cutoutDouble : this._cutoutSingle;
    }
    // 同一身份已有在途构建：等它 resolve（本帧继续走普通深度管线）。
    if (this._cutoutBuildPending && this._cutoutPendingBGL === pbrBGL) return null;

    // 开始新构建：作废旧缓存 / 旧在途构建（代际递增让迟到 Promise 的结果被丢弃）。
    const token = ++this._cutoutBuildToken;
    this._cutoutSingle = null;
    this._cutoutDouble = null;
    this._cutoutPbrBGL = null;
    this._cutoutBuildPending = true;
    this._cutoutPendingBGL = pbrBGL;
    const fail = (e: unknown): void => {
      if (token !== this._cutoutBuildToken) return; // 已被 teardown / 换 BGL 取代：忽略
      this._cutoutFailed = true;
      this._cutoutBuildPending = false;
      this._cutoutPendingBGL = null;
      this._cutoutSingle = null;
      this._cutoutDouble = null;
      this._cutoutPbrBGL = null;
      // 失败闸：只关裁切（普通深度管线继续），记录一次错误不静默吞掉。
      console.error('ShadowMap: alpha-cutout pipeline creation failed — falling back to opaque depth pipeline:', e);
    };

    const device = this._context.device;
    try {
      const shader = device.createShaderModule({
        code: SHADOW_DEPTH_CUTOUT_SHADER,
        label: 'ShadowDepthCutoutShader',
      });
      const layout = device.createPipelineLayout({
        label: 'Shadow.CascadeDepthCutoutLayout',
        bindGroupLayouts: [this._camBGL, this._modelBGL, pbrBGL],
      });
      const makeDesc = (label: string, cullMode: GPUCullMode): GPURenderPipelineDescriptor => ({
        label,
        layout,
        vertex: {
          module: shader,
          entryPoint: SHADOW_CUTOUT_VERTEX_ENTRY_POINT,
          buffers: [SHADOW_CUTOUT_VERTEX_SLOT0],
        },
        fragment: {
          module: shader,
          entryPoint: SHADOW_CUTOUT_FRAGMENT_ENTRY_POINT,
          targets: [],
        },
        primitive: { topology: 'triangle-list', cullMode },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });

      const createAsync = (device as {
        createRenderPipelineAsync?: (d: GPURenderPipelineDescriptor) => Promise<GPURenderPipeline>;
      }).createRenderPipelineAsync;
      if (typeof createAsync === 'function') {
        try {
          const pSingle = createAsync.call(device, makeDesc('Shadow.CascadeDepthCutoutPipeline', 'back'));
          const pDouble = createAsync.call(device, makeDesc('Shadow.CascadeDepthCutoutDoubleSidedPipeline', 'none'));
          Promise.all([pSingle, pDouble]).then(([single, double]) => {
            if (token !== this._cutoutBuildToken) return;
            this._cutoutSingle = single;
            this._cutoutDouble = double;
            this._cutoutPbrBGL = pbrBGL;
            this._cutoutBuildPending = false;
            this._cutoutPendingBGL = null;
          }).catch(fail);
        } catch (e) {
          fail(e);
        }
        return null; // 未 resolve 前：走普通深度管线，下一帧命中缓存
      }

      // 兼容旧桩设备（无 createRenderPipelineAsync）：同步创建。
      this._cutoutSingle = device.createRenderPipeline(makeDesc('Shadow.CascadeDepthCutoutPipeline', 'back'));
      this._cutoutDouble = device.createRenderPipeline(makeDesc('Shadow.CascadeDepthCutoutDoubleSidedPipeline', 'none'));
      this._cutoutPbrBGL = pbrBGL;
      this._cutoutBuildPending = false;
      this._cutoutPendingBGL = null;
      return doubleSided ? this._cutoutDouble : this._cutoutSingle;
    } catch (e) {
      fail(e);
      return null;
    }
  }

  /** 释放纹理 / 缓冲 / 视图（bind group、pipeline 随之失效一并置空）。 */
  private _teardownGpu(): void {
    this._texture?.destroy();
    this._texture = null;
    this._layerViews = [null, null, null];
    this._arrayView = null;
    this._camUBO?.destroy();
    this._camUBO = null;
    this._receiverUBO?.destroy();
    this._receiverUBO = null;
    this._pipeline = null;
    this._preparedFor = null;
    this._camBGs = [null, null, null];
    this._comparisonSampler = null;
    this._binding = null;
    this._camBGL = null;
    this._modelBGL = null;
    this._cutoutSingle = null;
    this._cutoutDouble = null;
    this._cutoutPbrBGL = null;
    this._cutoutFailed = false;
    this._cutoutBuildPending = false;
    this._cutoutPendingBGL = null;
    this._cutoutBuildToken++; // 作废旧设备 / 旧布局的在途异步构建
    this._prepared = false;
  }

  /** 终局清理（调用后本对象不可再用；caster 所有权归 Scene，不在此销毁）。 */
  destroy(): void {
    this._teardownGpu();
    this._casters.clear();
    this._failed = false;
  }

  /**
   * 释放全部 GPU 资源但保留配置与 caster 列表（`device.lost` 原地恢复用，见 `Scene.recover()`）：
   * 与 {@link destroy} 的区别是不清 `_casters`、不复位 `enabled`；`_failed` / 裁切失败闸与
   * 缓存的 BGL 身份一并复位（旧 device 的对象在恢复后不可再用），下一次 execute 会按新设备
   * 重新 `prepare`。
   */
  disposeGpu(): void {
    this._teardownGpu();
    this._failed = false;
    this._cutoutFailed = false;
    this._pbrMaterialBGL = null;
  }

  /**
   * 清空 caster 列表（不碰 GPU 资源、`enabled` 与其它配置）。`device.lost` 恢复后由
   * `Scene.recover()` 调用：旧 Primitive 的缓冲随设备丢失 / 场景释放而失效，继续按它们画深度 pass
   * 只会每帧校验失败；页面须在 `Viewer.onRecover` 里对重建的图元重新 {@link addCaster}。
   */
  clearCasters(): void {
    this._casters.clear();
  }
}

export default ShadowMap;
