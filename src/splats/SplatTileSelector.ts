// SplatTileSelector：3DGS 分块选块（视锥裁剪 + 相机后剔除 + 亚像素剔除 + 屏占/预算选块 + 滞后防抖）。
// 纯函数，无 GPU / 无 DOM 依赖；输入上一次选择结果时可做滞后防抖（上帧可见块 score × hysteresis）。
//
// 坐标与投影口径（与 SplatPass / SplatProjectReference 一致，不另起一套）：
//  · 块描述 center / radius 在源数据坐标系（SplatTiles / manifest 口径）。
//  · 世界（引擎归一化 ECEF）中心：c = T + scale · (M₃ · axisFix) · center，与
//    SplatPass._modelChunkMatrices 同一组合（T 优先取 Matrix4.exactTranslation）。
//  · 相机相对偏移（归一化单位）：pRelNorm = c − camera.position；米制距离 = |pRelNorm| · EARTH_SCALE。
//  · 视锥平面从 `proj · viewRot`（buildCameraRtcTail 的 viewRotProjMatrix，列主序）沿用例
//    SplatProjectReference 的 RTC 归一化坐标口径提取（Gribb–Hartmann，WebGPU NDC z∈[0,1]）。
//  · 投影半径：r_px = radius_m / max(|pRel_m|, radius_m) · focalPx，focalPx = 0.5 · viewportH · proj[5]。
//  · 权重：areaFraction = clamp(π r_px² / (w·h), 0, 1)，score = areaFraction / count。
//
// 球半径对非正交 M₃·axisFix 取保守上界（线性映射谱范数；正交旋转时恰为 1，与设计稿公式一致），
// 宁可多留一块也不误剔。

import { Matrix4 } from '../math/Matrix4';
import { Camera } from '../scene/Camera';
import { buildCameraRtcTail, type CameraJitter } from '../renderer/CameraUniforms';
import type { SplatTileDescriptor } from './SplatTiles';

/** 选择器视口（像素）。 */
export interface SplatViewport {
  readonly width: number;
  readonly height: number;
}

/** 优先队列中的一个可见块及其评分。 */
export interface SplatTileSelection {
  /** 块描述（原对象引用）。 */
  tile: SplatTileDescriptor;
  /** 块 id（= tile.id 的缓存副本，便于排序与比较）。 */
  id: string;
  /** 投影到屏幕的包围球半径（像素）。 */
  projectedRadiusPx: number;
  /** 屏占比例：clamp(π r_px² / (w·h), 0, 1)。 */
  areaFraction: number;
  /** 原始权重：areaFraction / count（每单位预算换多少屏幕面积）。 */
  score: number;
  /** 参与排序的权重：上帧可见的块乘 hysteresis，否则等于 score。 */
  effectiveScore: number;
  /** 块心到相机的米制距离。 */
  distanceMeters: number;
  /** 本帧是否因滞后被加分（上帧在可见集中且 hysteresis ≠ 1 时为 true）。 */
  hysteresisBoosted: boolean;
}

/** 选块结果：visible 按优先级降序（= 预算前缀顺序）。 */
export interface SplatTileSelectionResult {
  visible: SplatTileSelection[];
  visibleTiles: number;
  visibleSplats: number;
  totalTiles: number;
  totalSplats: number;
  dropped: number;
  droppedByFrustum: number;
  droppedByTiny: number;
  droppedByBudget: number;
}

/** 选块选项（缺省值见各字段；镜头/预算参数须与 SplatModel 的 modelMatrix / scale / axisFix 一致）。 */
export interface SplatTileSelectorOptions {
  /** 模型矩阵（源数据坐标系 → 归一化世界坐标），缺省单位阵。 */
  modelMatrix?: Matrix4 | readonly number[];
  /** 均匀缩放（归一化世界单位 / 源数据单位）；缺省 1 / EARTH_SCALE（源单位 = 米），与 SplatModel 同。 */
  scale?: number;
  /** 坐标系修正 3×3（行主序，resolveAxisFix 的结果）；缺省单位阵。 */
  axisFix?: readonly number[];
  /** 可见高斯预算（正整数或 Infinity，缺省 Infinity = 不设预算，只做视锥/亚像素裁剪）。 */
  maxVisibleSplats?: number;
  /** 亚像素剔除阈值：投影半径（px）小于它即剔除（有限数 ≥ 0，缺省 1）。 */
  minProjectedRadiusPx?: number;
  /** 滞后系数：上帧可见块的 score 乘它参与排序（有限数 ≥ 0，缺省 1.25；1 = 关闭滞后）。 */
  hysteresis?: number;
  /** TAA 投影抖动（可选；与 SplatPass 指纹同一份抖动，缺省不抖动）。 */
  jitter?: CameraJitter | null;
  /** 上一次选择结果（或上一次可见块 id 列表），用于滞后防抖；缺省无滞后。 */
  previous?: SplatTileSelectionResult | readonly string[] | null;
}

/** 归一化 RTC 坐标下的视锥平面（inside ⇔ a·x + b·y + c·z + d ≥ 0，法线已归一化）。 */
export interface SplatFrustumPlane {
  a: number;
  b: number;
  c: number;
  d: number;
}

/** 视锥平面提取结果；valid = false 表示输入矩阵退化（非有限 / 某平面法线为零）。 */
export interface SplatFrustumPlanes {
  planes: readonly SplatFrustumPlane[];
  valid: boolean;
}

const IDENTITY_3X3: readonly number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const IDENTITY_MATRIX: readonly number[] = [
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
];

/**
 * 估计块包围球投影半径（像素）：`radius / max(|distance|, radius) · focalPx`。
 * radius ≤ 0、focalPx ≤ 0 或输入非有限时返回 0。
 */
export function estimateProjectedRadiusPx(
  distanceMeters: number,
  radiusMeters: number,
  focalPx: number,
): number {
  if (!(radiusMeters > 0) || !(focalPx > 0) || !Number.isFinite(distanceMeters)) return 0;
  const denom = Math.max(Math.abs(distanceMeters), radiusMeters);
  if (!(denom > 0) || !Number.isFinite(denom)) return 0;
  return (radiusMeters / denom) * focalPx;
}

/**
 * 从 `proj · viewRotProj`（列主序 4×4，buildCameraRtcTail 的 viewRotProjMatrix）提取视锥平面。
 * 坐标口径与 SplatProjectReference 一致：输入 q = pRelNorm（归一化 RTC 世界偏移），clip = M·[q,1]；
 * 约束 cx∈[−cw,cw]、cy∈[−cw,cw]、cz∈[0,cw]（WebGPU 深度 z∈[0,1]）。
 * 矩阵任一分量非有限 → 返回 `{ planes: [], valid: false }`。法线退化为零的平面（典型：f32 矩阵里
 * near ≪ far 时 m10 舍入成 −1，远平面 normal = row3 − row2 归零，此时该相机实际也没有远裁剪）
 * 会被跳过；剩余平面少于 4 个（含全零矩阵）→ 返回 `{ planes: [], valid: false }`。
 */
export function extractFrustumPlanes(viewRotProj: ArrayLike<number>): SplatFrustumPlanes {
  if (viewRotProj.length < 16) {
    throw new Error(`SplatTileSelector: 4×4 矩阵分量不足 16（实际 ${viewRotProj.length}）`);
  }
  const m: number[] = new Array<number>(16);
  for (let i = 0; i < 16; i++) {
    const v = viewRotProj[i];
    if (!Number.isFinite(v)) return { planes: [], valid: false };
    m[i] = v;
  }
  // 列主序：第 r 行 = [m[r], m[4+r], m[8+r], m[12+r]]。
  const r00 = m[0], r01 = m[4], r02 = m[8], r03 = m[12];
  const r10 = m[1], r11 = m[5], r12 = m[9], r13 = m[13];
  const r20 = m[2], r21 = m[6], r22 = m[10], r23 = m[14];
  const r30 = m[3], r31 = m[7], r32 = m[11], r33 = m[15];
  const raw: readonly (readonly [number, number, number, number])[] = [
    [r00 + r30, r01 + r31, r02 + r32, r03 + r33], // cx + cw ≥ 0
    [r30 - r00, r31 - r01, r32 - r02, r33 - r03], // cw − cx ≥ 0
    [r10 + r30, r11 + r31, r12 + r32, r13 + r33], // cy + cw ≥ 0
    [r30 - r10, r31 - r11, r32 - r12, r33 - r13], // cw − cy ≥ 0
    [r20, r21, r22, r23],                          // cz ≥ 0（近面）
    [r30 - r20, r31 - r21, r32 - r22, r33 - r23], // cw − cz ≥ 0（远面）
  ];
  const planes: SplatFrustumPlane[] = [];
  for (const p of raw) {
    const len = Math.hypot(p[0], p[1], p[2]);
    if (!(len > 0) || !Number.isFinite(len)) continue; // 退化平面（如 f32 near≪far 的远平面）跳过
    const d = p[3] / len;
    if (!Number.isFinite(d)) return { planes: [], valid: false };
    planes.push({ a: p[0] / len, b: p[1] / len, c: p[2] / len, d });
  }
  if (planes.length < 4) return { planes: [], valid: false };
  return { planes, valid: true };
}

/** 3×3 行主序矩阵乘：M₃（列主序 4×4 的左上 3×3）· axisFix。返回 9 个行主序分量。 */
function m3TimesAxis(m3Values: ArrayLike<number>, axis: ArrayLike<number>): [number, number, number, number, number, number, number, number, number] {
  const out: number[] = new Array<number>(9);
  for (let r = 0; r < 3; r++) {
    const m0 = m3Values[0 * 4 + r];
    const m1 = m3Values[1 * 4 + r];
    const m2 = m3Values[2 * 4 + r];
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] = m0 * axis[c] + m1 * axis[3 + c] + m2 * axis[6 + c];
    }
  }
  return out as [number, number, number, number, number, number, number, number, number];
}

/**
 * 3×3 线性映射的谱范数（最大奇异值，保守上界用）：MᵀM 的最大特征值平方根。
 * 确定性幂迭代（3 个基向量起点各 24 次），对 3×3 对称矩阵收敛充分；零矩阵返回 0。
 */
function mat3SpectralNorm(m: readonly number[]): number {
  const a00 = m[0] * m[0] + m[3] * m[3] + m[6] * m[6];
  const a01 = m[0] * m[1] + m[3] * m[4] + m[6] * m[7];
  const a02 = m[0] * m[2] + m[3] * m[5] + m[6] * m[8];
  const a11 = m[1] * m[1] + m[4] * m[4] + m[7] * m[7];
  const a12 = m[1] * m[2] + m[4] * m[5] + m[7] * m[8];
  const a22 = m[2] * m[2] + m[5] * m[5] + m[8] * m[8];
  const starts: readonly (readonly [number, number, number])[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  let best = 0;
  for (const start of starts) {
    let x = start[0], y = start[1], z = start[2];
    for (let it = 0; it < 24; it++) {
      const nx = a00 * x + a01 * y + a02 * z;
      const ny = a01 * x + a11 * y + a12 * z;
      const nz = a02 * x + a12 * y + a22 * z;
      const len = Math.hypot(nx, ny, nz);
      if (!(len > 0) || !Number.isFinite(len)) {
        x = 0; y = 0; z = 0;
        break;
      }
      x = nx / len;
      y = ny / len;
      z = nz / len;
    }
    const q = a00 * x * x + a11 * y * y + a22 * z * z
      + 2 * (a01 * x * y + a02 * x * z + a12 * y * z);
    if (q > best) best = q;
  }
  return Math.sqrt(Math.max(0, best));
}

interface ResolvedTransform {
  /** 归一化世界平移（f64；优先 exactTranslation）。 */
  tx: number;
  ty: number;
  tz: number;
  /** L = M₃ · axisFix（行主序 3×3）。 */
  linear: readonly number[];
  /** 源数据单位 → 归一化世界单位 的均匀缩放（可为负，半径用 |scale|）。 */
  scale: number;
  /** 每源数据单位对应的米制半径系数：|scale| · EARTH_SCALE · spectralNorm(L)。 */
  radiusScaleMeters: number;
}

function resolveTransform(options: SplatTileSelectorOptions): ResolvedTransform {
  const scale = options.scale ?? 1 / Camera.EARTH_SCALE;
  if (!Number.isFinite(scale) || scale === 0) {
    throw new Error(`SplatTileSelector: scale 须为有限非零数，实际 ${String(scale)}`);
  }
  const axisFix = options.axisFix ?? IDENTITY_3X3;
  if (axisFix.length !== 9) {
    throw new Error(`SplatTileSelector: axisFix 须为 9 个分量（3×3 行主序），实际 ${axisFix.length}`);
  }
  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(axisFix[i])) {
      throw new Error(`SplatTileSelector: axisFix[${i}] 非有限（${String(axisFix[i])}）`);
    }
  }
  let values: ArrayLike<number> = IDENTITY_MATRIX;
  let exact: readonly [number, number, number] | null = null;
  const mm = options.modelMatrix;
  if (mm !== undefined) {
    if (mm instanceof Matrix4) {
      values = mm.values;
      exact = mm.exactTranslation;
    } else {
      values = mm;
    }
    if (values.length !== 16) {
      throw new Error(`SplatTileSelector: modelMatrix 须为 16 个分量（列主序 4×4），实际 ${values.length}`);
    }
    for (let i = 0; i < 16; i++) {
      if (!Number.isFinite(values[i])) {
        throw new Error(`SplatTileSelector: modelMatrix[${i}] 非有限（${String(values[i])}）`);
      }
    }
  }
  const tx = exact !== null && Number.isFinite(exact[0]) ? exact[0] : values[12];
  const ty = exact !== null && Number.isFinite(exact[1]) ? exact[1] : values[13];
  const tz = exact !== null && Number.isFinite(exact[2]) ? exact[2] : values[14];
  const linear = m3TimesAxis(values, axisFix);
  const linearNorm = mat3SpectralNorm(linear);
  return {
    tx,
    ty,
    tz,
    linear,
    scale,
    radiusScaleMeters: Math.abs(scale) * Camera.EARTH_SCALE * linearNorm,
  };
}

/** 校验选择器配置（与数据无关的残留项）。 */
function validateBudget(options: SplatTileSelectorOptions): {
  maxVisibleSplats: number;
  minProjectedRadiusPx: number;
  hysteresis: number;
} {
  const maxVisibleSplats = options.maxVisibleSplats ?? Infinity;
  if (maxVisibleSplats !== Infinity && (!Number.isSafeInteger(maxVisibleSplats) || maxVisibleSplats < 1)) {
    throw new Error(
      `SplatTileSelector: maxVisibleSplats 须为正整数或 Infinity，实际 ${String(maxVisibleSplats)}`,
    );
  }
  const minProjectedRadiusPx = options.minProjectedRadiusPx ?? 1;
  if (!Number.isFinite(minProjectedRadiusPx) || minProjectedRadiusPx < 0) {
    throw new Error(
      `SplatTileSelector: minProjectedRadiusPx 须为有限非负数，实际 ${String(minProjectedRadiusPx)}`,
    );
  }
  const hysteresis = options.hysteresis ?? 1.25;
  if (!Number.isFinite(hysteresis) || hysteresis < 0) {
    throw new Error(`SplatTileSelector: hysteresis 须为有限非负数，实际 ${String(hysteresis)}`);
  }
  return { maxVisibleSplats, minProjectedRadiusPx, hysteresis };
}

/** 校验块描述（id / count / center / radius）与 id 唯一性；错误信息带块下标与 id。 */
function validateTiles(tiles: readonly SplatTileDescriptor[]): number {
  const ids = new Set<string>();
  let totalSplats = 0;
  for (let i = 0; i < tiles.length; i++) {
    const t = tiles[i];
    if (typeof t.id !== 'string' || t.id.length === 0) {
      throw new Error(`SplatTileSelector: tiles[${i}].id 须为非空字符串`);
    }
    if (ids.has(t.id)) {
      throw new Error(`SplatTileSelector: tiles[${i}].id 重复（${t.id}）`);
    }
    ids.add(t.id);
    if (!Number.isSafeInteger(t.count) || t.count < 1) {
      throw new Error(
        `SplatTileSelector: 块 ${t.id} 的 count 须为正整数，实际 ${String(t.count)}`,
      );
    }
    if (t.center.length !== 3 || !Number.isFinite(t.center[0]) || !Number.isFinite(t.center[1]) || !Number.isFinite(t.center[2])) {
      throw new Error(`SplatTileSelector: 块 ${t.id} 的 center 须为 3 个有限数`);
    }
    if (!Number.isFinite(t.radius) || t.radius < 0) {
      throw new Error(`SplatTileSelector: 块 ${t.id} 的 radius 须为有限非负数，实际 ${String(t.radius)}`);
    }
    totalSplats += t.count;
  }
  return totalSplats;
}

function previousIds(previous: SplatTileSelectionResult | readonly string[] | null | undefined): Set<string> | null {
  if (previous === null || previous === undefined) return null;
  if (Array.isArray(previous)) {
    const set = new Set<string>();
    for (const id of previous as readonly string[]) if (typeof id === 'string') set.add(id);
    return set;
  }
  const res = previous as SplatTileSelectionResult;
  if (!Array.isArray(res.visible)) return null;
  const set = new Set<string>();
  for (const sel of res.visible) set.add(sel.tile.id);
  return set;
}

/** 构造空结果（退化输入时全部丢入指定桶）。 */
function emptyResult(
  totalTiles: number,
  totalSplats: number,
  bucket: 'frustum' | 'tiny',
): SplatTileSelectionResult {
  return {
    visible: [],
    visibleTiles: 0,
    visibleSplats: 0,
    totalTiles,
    totalSplats,
    dropped: totalTiles,
    droppedByFrustum: bucket === 'frustum' ? totalTiles : 0,
    droppedByTiny: bucket === 'tiny' ? totalTiles : 0,
    droppedByBudget: 0,
  };
}

/**
 * 从块描述列表中选出本帧可见块（纯函数、确定性）。
 *
 * 流程：块球投影/视锥裁剪（含相机后剔除）→ 亚像素剔除 → 权重（areaFraction / count）+
 * 滞后加分（上帧可见 × hysteresis）→ 降序排序（平局 areaFraction 降、id 升）→ 预算前缀
 * （maxVisibleSplats；首个块超预算仍保留并停止，其余计入 droppedByBudget）。
 *
 * 运行期退化（不抛错）：viewport 非正/非有限、焦距非正 → 全部计入 droppedByTiny；
 * 相机/矩阵退化（视锥平面无效等）或块心偏移非有限 → 全部计入 droppedByFrustum。
 * 配置/块描述非法（scale、axisFix、modelMatrix、maxVisibleSplats、minProjectedRadiusPx、
 * hysteresis 或块 id/count/center/radius）→ 抛 `SplatTileSelector: ...`。
 *
 * 不变量：visibleSplats ≤ maxVisibleSplats，除非首个（权重最高的）块自身 count 超过预算；
 * dropped = droppedByFrustum + droppedByTiny + droppedByBudget = totalTiles − visibleTiles。
 */
export function selectSplatTiles(
  tiles: readonly SplatTileDescriptor[],
  camera: Camera,
  viewport: SplatViewport,
  options: SplatTileSelectorOptions = {},
): SplatTileSelectionResult {
  const { maxVisibleSplats, minProjectedRadiusPx, hysteresis } = validateBudget(options);
  const transform = resolveTransform(options);
  const totalSplats = validateTiles(tiles);
  const totalTiles = tiles.length;
  const prevSet = previousIds(options.previous);
  if (totalTiles === 0) return emptyResult(0, 0, 'tiny');

  // 视口/面积分母有效性 → 否则无法投影，全部按亚像素丢失。
  const w = viewport.width;
  const h = viewport.height;
  const area = w * h;
  if (!Number.isFinite(w) || !Number.isFinite(h) || !(w > 0) || !(h > 0) || !Number.isFinite(area) || !(area > 0)) {
    return emptyResult(totalTiles, totalSplats, 'tiny');
  }

  // 视锥平面（RTC 归一化坐标口径，与投影内核 / SplatProjectReference 相同）。
  const tail = buildCameraRtcTail(camera, options.jitter ?? undefined);
  const frustum = extractFrustumPlanes(tail.viewRotProjMatrix);
  if (!frustum.valid) return emptyResult(totalTiles, totalSplats, 'frustum');
  const planes = frustum.planes;

  const proj = camera.projectionMatrix.values;
  const focalPx = 0.5 * h * proj[5];
  if (!(focalPx > 0) || !Number.isFinite(focalPx)) {
    return emptyResult(totalTiles, totalSplats, 'tiny');
  }

  // 相机朝向（归一化；与视矩阵一致；非有限 → 无法做相机后剔除，保守全剔）。
  const dirX = camera.direction.x, dirY = camera.direction.y, dirZ = camera.direction.z;
  const dirLen = Math.hypot(dirX, dirY, dirZ);
  if (!(dirLen > 0) || !Number.isFinite(dirLen)) {
    return emptyResult(totalTiles, totalSplats, 'frustum');
  }
  const fx = dirX / dirLen, fy = dirY / dirLen, fz = dirZ / dirLen;

  const camX = camera.position.x, camY = camera.position.y, camZ = camera.position.z;
  const { tx, ty, tz, linear, scale, radiusScaleMeters } = transform;
  const invEarthScale = 1 / Camera.EARTH_SCALE;

  let droppedByFrustum = 0;
  let droppedByTiny = 0;
  const candidates: SplatTileSelection[] = [];

  for (let i = 0; i < totalTiles; i++) {
    const tile = tiles[i];
    const tc = tile.center;
    const lx = linear[0] * tc[0] + linear[1] * tc[1] + linear[2] * tc[2];
    const ly = linear[3] * tc[0] + linear[4] * tc[1] + linear[5] * tc[2];
    const lz = linear[6] * tc[0] + linear[7] * tc[1] + linear[8] * tc[2];
    const wx = tx + scale * lx;
    const wy = ty + scale * ly;
    const wz = tz + scale * lz;
    const px = wx - camX;
    const py = wy - camY;
    const pz = wz - camZ;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
      droppedByFrustum++;
      continue;
    }
    const distNorm = Math.hypot(px, py, pz);
    const distMeters = distNorm * Camera.EARTH_SCALE;
    const radiusMeters = tile.radius * radiusScaleMeters;
    const rNorm = radiusMeters * invEarthScale;

    // ① 球全在相机后（法向朝向 · 偏移 < −r）。
    if (fx * px + fy * py + fz * pz < -rNorm) {
      droppedByFrustum++;
      continue;
    }
    // ② 球 vs 视锥平面（常为 6 个；f32 下远平面退化时可能只有 5 个）：任一平面外（dist < −r）即出；相交保守保留。
    let outside = false;
    for (let p = 0; p < planes.length; p++) {
      const pl = planes[p];
      if (pl.a * px + pl.b * py + pl.c * pz + pl.d < -rNorm) {
        outside = true;
        break;
      }
    }
    if (outside) {
      droppedByFrustum++;
      continue;
    }
    // ③ 亚像素剔除。
    const radiusPx = estimateProjectedRadiusPx(distMeters, radiusMeters, focalPx);
    if (radiusPx < minProjectedRadiusPx) {
      droppedByTiny++;
      continue;
    }
    const areaFraction = Math.min(1, Math.max(0, (Math.PI * radiusPx * radiusPx) / area));
    const score = areaFraction / tile.count;
    const boosted = prevSet !== null && hysteresis !== 1 && prevSet.has(tile.id);
    candidates.push({
      tile,
      id: tile.id,
      projectedRadiusPx: radiusPx,
      areaFraction,
      score,
      effectiveScore: boosted ? score * hysteresis : score,
      distanceMeters: distMeters,
      hysteresisBoosted: boosted,
    });
  }

  // 降序：effectiveScore → areaFraction → id（码元升序，确定性、与 locale 无关）。
  candidates.sort((a, b) => {
    if (b.effectiveScore !== a.effectiveScore) return b.effectiveScore - a.effectiveScore;
    if (b.areaFraction !== a.areaFraction) return b.areaFraction - a.areaFraction;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });

  // 预算前缀：按排序累加 count；不超预算即取，首个块超预算仍保一个并停止。
  const visible: SplatTileSelection[] = [];
  let visibleSplats = 0;
  let droppedByBudget = 0;
  let budgetClosed = false;
  for (const sel of candidates) {
    if (budgetClosed) {
      droppedByBudget++;
      continue;
    }
    const add = sel.tile.count;
    if (visible.length === 0) {
      visible.push(sel);
      visibleSplats += add;
      if (visibleSplats > maxVisibleSplats) budgetClosed = true;
    } else if (visibleSplats + add <= maxVisibleSplats) {
      visible.push(sel);
      visibleSplats += add;
    } else {
      droppedByBudget++;
      budgetClosed = true;
    }
  }

  const dropped = droppedByFrustum + droppedByTiny + droppedByBudget;
  return {
    visible,
    visibleTiles: visible.length,
    visibleSplats,
    totalTiles,
    totalSplats,
    dropped,
    droppedByFrustum,
    droppedByTiny,
    droppedByBudget,
  };
}
