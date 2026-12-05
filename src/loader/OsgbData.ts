/**
 * OsgbData – 解析后的 OSGB 对象树 → 引擎几何。
 *
 *   parseOsgb(buffer)                → OsgbNode（即 OsgbBinary 的对象树根）
 *   extractOsgbScene(root)           → { meshes, lods }：遍历 Group/MatrixTransform/Geode
 *                                      累计 MatrixTransform（米制），收集 Geometry 的
 *                                      顶点/法线/UV/三角索引 + StateSet 材质/纹理引用，
 *                                      以及 PagedLOD 的 Center/Radius/RangeList/FileNameList
 *   buildPrimitiveFromOsgb(ctx, …)   → Primitive（交错 8 float：pos3+normal3+uv2，RTC origin 路径）
 *
 * 坐标约定：OSGB 顶点为**局部米制**，经 MatrixTransform 链得到**米制 ECEF**；
 * 引擎世界 = 归一化 ECEF（÷ 6378137）。Primitive.origin 给归一化 ECEF 的 f64 中心，
 * 顶点写「归一化世界坐标 − origin」的小偏移（f32 亚毫米精度，引擎已验证路径）。
 * 法线经 3×3 的逆转置（inverse-transpose）变换，兼容带缩放的矩阵。
 * UV：OSG/GL 约定 v=0 在贴图底部，引擎按 glTF 约定（v=0 顶部、上传 flipY:false）
 * 采样，故这里做 v' = 1 − v。
 */

import type { Context } from '../renderer/Context';
import { Primitive } from '../scene/Primitive';
import { Color } from '../math/Color';
import { TILESET_EARTH_SCALE } from '../tileset/TilesetContentLoader';
import {
  OsgbError,
  OSGB_PRIMITIVE_MODE,
  OSGB_RANGE_MODE,
  OSGB_DATA_TYPE,
  OSGB_PIXEL_FORMAT,
  readOsgbObject,
  osgbIsA,
} from './OsgbBinary';
import type {
  OsgbImageData,
  OsgbNumericArray,
  OsgbObject,
  OsgbValue,
  OsgbVec3,
  OsgbVec4,
} from './OsgbBinary';

/** 解析后的 OSGB 对象树节点（= OsgbBinary 的对象模型根）。 */
export type OsgbNode = OsgbObject;

/** 解析 .osgb 文件字节为对象树。文本变体 / 非法 magic / 截断抛 OsgbError。 */
export function parseOsgb(buffer: ArrayBuffer): OsgbNode {
  return readOsgbObject(buffer);
}

// ── 属性访问 ─────────────────────────────────────────────────────────────────

export function osgbGet(obj: OsgbObject | null | undefined, name: string): OsgbValue | undefined {
  if (!obj) return undefined;
  for (const p of obj.properties) if (p.name === name) return p.value;
  return undefined;
}

export function osgbGetNumber(obj: OsgbObject | null | undefined, name: string, fallback = 0): number {
  const v = osgbGet(obj, name);
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

export function osgbGetString(obj: OsgbObject | null | undefined, name: string, fallback = ''): string {
  const v = osgbGet(obj, name);
  return typeof v === 'string' ? v : fallback;
}

export function osgbGetVec3(obj: OsgbObject | null | undefined, name: string): OsgbVec3 | null {
  const v = osgbGet(obj, name);
  return Array.isArray(v) && v.length === 3 ? (v as OsgbVec3) : null;
}

export function osgbGetVec4(obj: OsgbObject | null | undefined, name: string): OsgbVec4 | null {
  const v = osgbGet(obj, name);
  return Array.isArray(v) && v.length === 4 ? (v as OsgbVec4) : null;
}

export function osgbGetObject(obj: OsgbObject | null | undefined, name: string): OsgbObject | null {
  const v = osgbGet(obj, name);
  return typeof v === 'object' && v !== null && !Array.isArray(v) && !ArrayBuffer.isView(v) ? (v as OsgbObject) : null;
}

/** 普通数组型属性（Children / FileNameList / PrimitiveSetList / TexCoordArray …）。 */
export function osgbGetList(obj: OsgbObject | null | undefined, name: string): OsgbValue[] | null {
  const v = osgbGet(obj, name);
  return Array.isArray(v) ? (v as OsgbValue[]) : null;
}

/** 扁平数值数组型属性（VertexArray / Indices / RangeList …）。 */
export function osgbGetNumeric(obj: OsgbObject | null | undefined, name: string): OsgbNumericArray | null {
  const v = osgbGet(obj, name);
  return ArrayBuffer.isView(v) && !(v instanceof DataView) ? (v as OsgbNumericArray) : null;
}

/** 子节点（Group.Children 或 Geode.Drawables）。 */
export function osgbChildren(node: OsgbObject | null | undefined): OsgbObject[] {
  const kids = osgbGetList(node, 'Children') ?? osgbGetList(node, 'Drawables') ?? [];
  const out: OsgbObject[] = [];
  for (const k of kids) if (typeof k === 'object' && k !== null && !Array.isArray(k) && !ArrayBuffer.isView(k)) out.push(k as OsgbObject);
  return out;
}

/** 深度优先遍历（Children / Drawables 边）。回调返回 false 则不进入该节点的子树。 */
export function osgbTraverse(root: OsgbNode, visit: (node: OsgbObject, depth: number) => boolean | void): void {
  const stack: Array<{ node: OsgbObject; depth: number }> = [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: OsgbObject; depth: number };
    if (visit(node, depth) === false) continue;
    const kids = osgbChildren(node);
    for (let i = kids.length - 1; i >= 0; i--) stack.push({ node: kids[i], depth: depth + 1 });
  }
}

/** 所有属于 `className`（含派生）的节点，深度优先序。 */
export function osgbFindAll(root: OsgbNode, className: string): OsgbObject[] {
  const out: OsgbObject[] = [];
  osgbTraverse(root, (node) => {
    if (osgbIsA(node, className)) out.push(node);
  });
  return out;
}

/** 首个属于 `className`（含派生）的节点；无则 null。 */
export function osgbFindFirst(root: OsgbNode, className: string): OsgbObject | null {
  let found: OsgbObject | null = null;
  osgbTraverse(root, (node) => {
    if (!found && osgbIsA(node, className)) {
      found = node;
      return false;
    }
  });
  return found;
}

// ── f64 列主序 4×4 矩阵工具（米制累计，避免 f32 大数相消）────────────────────

export function osgbMatrixIdentity(): Float64Array {
  const m = new Float64Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

/** out = a·b（列主序，列向量约定 p' = a·(b·p)）。 */
export function osgbMatrixMultiply(a: Float64Array, b: Float64Array, out = new Float64Array(16)): Float64Array {
  for (let c = 0; c < 4; c++) {
    const o = c * 4;
    const b0 = b[o], b1 = b[o + 1], b2 = b[o + 2], b3 = b[o + 3];
    out[o]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    out[o + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    out[o + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[o + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

/** 仿射变换点（上 3×3 + 平移列）。 */
export function osgbMatrixTransformPoint(m: Float64Array, x: number, y: number, z: number, out: OsgbVec3): OsgbVec3 {
  out[0] = m[0] * x + m[4] * y + m[8]  * z + m[12];
  out[1] = m[1] * x + m[5] * y + m[9]  * z + m[13];
  out[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
  return out;
}

/** 上 3×3 的逆转置（法线矩阵）；奇异时返回 null。 */
export function osgbNormalMatrix(m: Float64Array): Float64Array | null {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];
  const det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-30) return null;
  const inv = 1 / det;
  // 逆矩阵（列主序）
  const i00 = (a11 * a22 - a12 * a21) * inv;
  const i01 = (a02 * a21 - a01 * a22) * inv;
  const i02 = (a01 * a12 - a02 * a11) * inv;
  const i10 = (a12 * a20 - a10 * a22) * inv;
  const i11 = (a00 * a22 - a02 * a20) * inv;
  const i12 = (a02 * a10 - a00 * a12) * inv;
  const i20 = (a10 * a21 - a11 * a20) * inv;
  const i21 = (a01 * a20 - a00 * a21) * inv;
  const i22 = (a00 * a11 - a01 * a10) * inv;
  // 转置 → 逆转置
  const out = new Float64Array(9);
  out[0] = i00; out[1] = i10; out[2] = i20;
  out[3] = i01; out[4] = i11; out[5] = i21;
  out[6] = i02; out[7] = i12; out[8] = i22;
  return out;
}

/** 上 3×3 各列模的最大值（米制球半径缩放用）。 */
export function osgbMatrixMaxScale(m: Float64Array): number {
  return Math.max(
    Math.hypot(m[0], m[1], m[2]),
    Math.hypot(m[4], m[5], m[6]),
    Math.hypot(m[8], m[9], m[10])
  );
}

// ── 场景抽取 ─────────────────────────────────────────────────────────────────

export interface OsgbGeometryData {
  /** 顶点数。 */
  vertexCount: number;
  /** 局部米制坐标（3/顶点）。 */
  positions: Float32Array;
  /** 单位法线（3/顶点；源文件无则按面法线累加生成）。 */
  normals: Float32Array;
  /** UV（2/顶点，v 已翻转为引擎约定）；无则全 0。 */
  uvs: Float32Array;
  /** 顶点色 RGBA（4/顶点）；无则 null。 */
  colors: Float32Array | null;
  /** 三角形索引（已把 strip/fan/DrawArrays 展开成独立三角形）。 */
  indices: Uint32Array;
  /** 被跳过的非三角形 PrimitiveSet 数（POINTS/LINES…）。 */
  skippedPrimitiveSets: number;
}

export interface OsgbMaterial {
  ambient: OsgbVec4;
  diffuse: OsgbVec4;
  specular: OsgbVec4;
  emission: OsgbVec4;
  shininess: number;
}

export interface OsgbTextureRef {
  /** 外部纹理文件名（相对 .osgb 所在目录；内嵌时为 ''）。 */
  fileName: string;
  /** 内嵌像素；压缩纹理只保留字节不解码。 */
  image: OsgbImageData | null;
  wrapS: number;
  wrapT: number;
  minFilter: number;
  magFilter: number;
}

export interface OsgbMeshEntry {
  geometry: OsgbGeometryData;
  /** 局部米制 → 文件根坐标系（通常即米制 ECEF）的累计矩阵，列主序。 */
  matrix: Float64Array;
  material: OsgbMaterial;
  texture: OsgbTextureRef | null;
}

export interface OsgbLodInfo {
  /** PagedLOD 节点本身。 */
  node: OsgbObject;
  /** 到该 PagedLOD 的累计矩阵（米制）。 */
  matrix: Float64Array;
  /** LOD Center（局部坐标）；缺省 null。 */
  center: OsgbVec3 | null;
  radius: number;
  rangeMode: number;
  /** RangeList：[min, max] 对（局部 / 距离米或像素，取决于 rangeMode）。 */
  ranges: Array<[number, number]>;
  /** 与 ranges 同序的外部文件名（空串 = 该 range 的子节点在本文件内）。 */
  fileNames: string[];
  databasePath: string;
}

export interface OsgbScene {
  root: OsgbNode;
  meshes: OsgbMeshEntry[];
  lods: OsgbLodInfo[];
}

const DEFAULT_MATERIAL: OsgbMaterial = {
  ambient: [0.2, 0.2, 0.2, 1],
  diffuse: [0.8, 0.8, 0.8, 1],
  specular: [0, 0, 0, 1],
  emission: [0, 0, 0, 1],
  shininess: 0,
};

/**
 * 遍历对象树抽取网格与 LOD 信息。每个 Geometry 一条 OsgbMeshEntry，
 * 矩阵 = 根到该 Geometry 的 MatrixTransform 连乘（无 MatrixTransform 时为单位阵，
 * 即顶点已在文件根坐标系）。
 */
export function extractOsgbScene(root: OsgbNode): OsgbScene {
  const meshes: OsgbMeshEntry[] = [];
  const lods: OsgbLodInfo[] = [];

  const walk = (node: OsgbObject, matrix: Float64Array, inheritedState: OsgbObject | null): void => {
    if (osgbIsA(node, 'osg::MatrixTransform')) {
      const local = osgbGetNumeric(node, 'Matrix');
      if (local instanceof Float64Array && local.length === 16) {
        matrix = osgbMatrixMultiply(matrix, local);
      } else {
        throw new OsgbError('OsgbData: osg::MatrixTransform 缺少合法 Matrix(16×double)');
      }
    }
    const ownState = osgbGetObject(node, 'StateSet');
    const stateSet = ownState ?? inheritedState;

    if (osgbIsA(node, 'osg::PagedLOD')) {
      lods.push(readLodInfo(node, matrix));
    }

    if (osgbIsA(node, 'osg::Geometry') || (osgbIsA(node, 'osg::Drawable') && osgbGetNumeric(node, 'VertexArray'))) {
      meshes.push(readMesh(node, matrix, stateSet));
    }

    for (const child of osgbChildren(node)) walk(child, matrix, stateSet);
  };
  walk(root, osgbMatrixIdentity(), null);
  return { root, meshes, lods };
}

function readLodInfo(node: OsgbObject, matrix: Float64Array): OsgbLodInfo {
  const rangeArray = osgbGetNumeric(node, 'RangeList');
  const ranges: Array<[number, number]> = [];
  if (rangeArray && rangeArray.length % 2 === 0) {
    for (let i = 0; i < rangeArray.length; i += 2) ranges.push([rangeArray[i], rangeArray[i + 1]]);
  }
  const fileNames: string[] = [];
  for (const f of osgbGetList(node, 'FileNameList') ?? []) {
    fileNames.push(typeof f === 'string' ? f : '');
  }
  return {
    node,
    matrix,
    center: osgbGetVec3(node, 'Center'),
    radius: osgbGetNumber(node, 'Radius', 0),
    rangeMode: osgbGetNumber(node, 'RangeMode', OSGB_RANGE_MODE.DISTANCE_FROM_EYE_POINT),
    ranges,
    fileNames,
    databasePath: osgbGetString(node, 'DatabasePath'),
  };
}

function readMesh(geometry: OsgbObject, matrix: Float64Array, stateSet: OsgbObject | null): OsgbMeshEntry {
  const data = extractGeometry(geometry);
  const material = readMaterial(stateSet);
  const texture = readTexture(stateSet);
  return { geometry: data, matrix, material, texture };
}

/** 从 StateSet 的 AttributeList / TextureAttributeList 读材质与首个 2D 纹理。 */
function readMaterial(stateSet: OsgbObject | null): OsgbMaterial {
  const material: OsgbMaterial = { ...DEFAULT_MATERIAL };
  const attrs = osgbGetList(stateSet, 'AttributeList');
  if (!attrs) return material;
  for (let i = 1; i < attrs.length; i += 2) {
    const attr = attrs[i];
    if (typeof attr === 'object' && attr !== null && osgbIsA(attr as OsgbObject, 'osg::Material')) {
      const m = attr as OsgbObject;
      const ambient = osgbGetVec4(m, 'Ambient');
      const diffuse = osgbGetVec4(m, 'Diffuse');
      const specular = osgbGetVec4(m, 'Specular');
      const emission = osgbGetVec4(m, 'Emission');
      if (ambient) material.ambient = ambient;
      if (diffuse) material.diffuse = diffuse;
      if (specular) material.specular = specular;
      if (emission) material.emission = emission;
      material.shininess = osgbGetNumber(m, 'Shininess', 0);
    }
  }
  return material;
}

function readTexture(stateSet: OsgbObject | null): OsgbTextureRef | null {
  const units = osgbGetList(stateSet, 'TextureAttributeList');
  if (!units) return null;
  for (const unit of units) {
    if (!Array.isArray(unit)) continue;
    for (let i = 1; i < unit.length; i += 2) {
      const attr = unit[i];
      if (typeof attr === 'object' && attr !== null && osgbIsA(attr as OsgbObject, 'osg::Texture')) {
        const tex = attr as OsgbObject;
        const image = osgbGetObject(tex, 'Image');
        const imageData = image ? osgbGet(image, 'ImageData') : undefined;
        return {
          fileName: image ? osgbGetString(image, 'FileName') : '',
          image: isImageData(imageData) ? imageData : null,
          wrapS: osgbGetNumber(tex, 'WrapS', 1),
          wrapT: osgbGetNumber(tex, 'WrapT', 1),
          minFilter: osgbGetNumber(tex, 'MinFilter', 1),
          magFilter: osgbGetNumber(tex, 'MagFilter', 1),
        };
      }
    }
  }
  return null;
}

function isImageData(v: OsgbValue | undefined): v is OsgbImageData {
  return typeof v === 'object' && v !== null && !Array.isArray(v) && !ArrayBuffer.isView(v)
    && typeof (v as OsgbImageData).width === 'number' && (v as OsgbImageData).data instanceof Uint8Array;
}

/**
 * Geometry → 三角化几何数据。索引类 PrimitiveSet（UShort/UInt）直接拼接；
 * TRIANGLE_STRIP / TRIANGLE_FAN / DrawArrays 展开成独立三角形；非三角形模式跳过并计数。
 */
export function extractGeometry(geometry: OsgbObject): OsgbGeometryData {
  const positionsArray = osgbGetNumeric(geometry, 'VertexArray');
  if (!(positionsArray instanceof Float32Array) || positionsArray.length % 3 !== 0 || positionsArray.length === 0) {
    throw new OsgbError('OsgbData: osg::Geometry 缺少合法 VertexArray（Vec3Array）');
  }
  const vertexCount = positionsArray.length / 3;
  const positions = positionsArray;

  const normals = readPerVertex(geometry, 'NormalArray', vertexCount, 3);
  const colors = readPerVertex(geometry, 'ColorArray', vertexCount, 4);
  const uvSets = osgbGetList(geometry, 'TexCoordArray');
  const uv0 = uvSets && uvSets.length > 0 ? uvSets[0] : null;
  const uvs = (ArrayBuffer.isView(uv0) && !(uv0 instanceof DataView) ? (uv0 as OsgbNumericArray) : null);
  const uvOut = new Float32Array(vertexCount * 2);
  if (uvs && uvs.length >= vertexCount * 2) {
    for (let i = 0; i < vertexCount; i++) {
      uvOut[i * 2] = uvs[i * 2];
      uvOut[i * 2 + 1] = 1 - uvs[i * 2 + 1]; // GL → glTF v 约定
    }
  }

  const indices: number[] = [];
  let skippedPrimitiveSets = 0;
  for (const set of osgbGetList(geometry, 'PrimitiveSetList') ?? []) {
    if (typeof set !== 'object' || set === null || Array.isArray(set)) continue;
    const ps = set as OsgbObject;
    const mode = osgbGetNumber(ps, 'DrawMode', OSGB_PRIMITIVE_MODE.TRIANGLES);
    if (osgbIsA(ps, 'osg::DrawArrays')) {
      const first = osgbGetNumber(ps, 'First', 0);
      const count = osgbGetNumber(ps, 'Count', 0);
      appendTriangles(indices, null, first, count, mode, vertexCount, () => { skippedPrimitiveSets++; });
    } else {
      const arr = osgbGetNumeric(ps, 'Indices');
      if (!arr) { skippedPrimitiveSets++; continue; }
      appendTriangles(indices, arr, 0, arr.length, mode, vertexCount, () => { skippedPrimitiveSets++; });
    }
  }

  const normalOut = normals ?? computeSmoothNormals(positions, indices);
  return {
    vertexCount,
    positions,
    normals: normalOut,
    uvs: uvOut,
    colors,
    indices: new Uint32Array(indices),
    skippedPrimitiveSets,
  };
}

/** BIND_PER_VERTEX（长度 = vertexCount×width）或 BIND_OVERALL（长度 = width，复制到每个顶点）。 */
function readPerVertex(
  geometry: OsgbObject,
  name: string,
  vertexCount: number,
  width: number
): Float32Array | null {
  const arr = osgbGetNumeric(geometry, name);
  if (!arr || arr.length === 0) return null;
  const bytes = arr instanceof Uint8Array; // Vec4ubArray：0..255 → 0..1
  const scale = bytes ? 1 / 255 : 1;
  const len = bytes ? arr.length : arr.length;
  if (len === vertexCount * width) {
    const out = new Float32Array(len);
    for (let i = 0; i < len; i++) out[i] = arr[i] * scale;
    return out;
  }
  if (len === width) {
    const out = new Float32Array(vertexCount * width);
    for (let i = 0; i < vertexCount; i++) for (let k = 0; k < width; k++) out[i * width + k] = arr[k] * scale;
    return out;
  }
  return null; // 长度不匹配（BIND_OFF / 非法）→ 当作无此属性
}

function appendTriangles(
  out: number[],
  indices: OsgbNumericArray | null,
  first: number,
  count: number,
  mode: number,
  vertexCount: number,
  onSkip: () => void
): void {
  const at = (i: number): number => (indices ? indices[first + i] : first + i);
  const push = (a: number, b: number, c: number): void => {
    if (a < vertexCount && b < vertexCount && c < vertexCount && a >= 0 && b >= 0 && c >= 0) out.push(a, b, c);
  };
  switch (mode) {
    case OSGB_PRIMITIVE_MODE.TRIANGLES:
      for (let i = 0; i + 2 < count; i += 3) push(at(i), at(i + 1), at(i + 2));
      return;
    case OSGB_PRIMITIVE_MODE.TRIANGLE_STRIP:
      for (let i = 0; i + 2 < count; i++) {
        // 奇数位翻转绕序保持朝向一致
        if (i % 2 === 0) push(at(i), at(i + 1), at(i + 2)); else push(at(i + 1), at(i), at(i + 2));
      }
      return;
    case OSGB_PRIMITIVE_MODE.TRIANGLE_FAN:
      for (let i = 1; i + 1 < count; i++) push(at(0), at(i), at(i + 1));
      return;
    default:
      onSkip();
  }
}

/** 顶点法线 = 该顶点所属三角形面法线（面积加权）之和归一化。 */
export function computeSmoothNormals(positions: Float32Array, indices: ArrayLike<number>): Float32Array {
  const vertexCount = positions.length / 3;
  const out = new Float32Array(vertexCount * 3);
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const abx = positions[b] - positions[a], aby = positions[b + 1] - positions[a + 1], abz = positions[b + 2] - positions[a + 2];
    const acx = positions[c] - positions[a], acy = positions[c + 1] - positions[a + 1], acz = positions[c + 2] - positions[a + 2];
    const nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
    for (const v of [indices[i], indices[i + 1], indices[i + 2]]) {
      out[v * 3] += nx; out[v * 3 + 1] += ny; out[v * 3 + 2] += nz;
    }
  }
  for (let v = 0; v < vertexCount; v++) {
    const len = Math.hypot(out[v * 3], out[v * 3 + 1], out[v * 3 + 2]);
    if (len > 1e-20) { out[v * 3] /= len; out[v * 3 + 1] /= len; out[v * 3 + 2] /= len; }
    else { out[v * 3 + 2] = 1; }
  }
  return out;
}

// ── 世界包围球（米制 ECEF）──────────────────────────────────────────────────

export interface OsgbBoundsMeters {
  min: OsgbVec3;
  max: OsgbVec3;
  /** 包围盒中心（米制 ECEF）。 */
  center: OsgbVec3;
  /** 包围球半径（米）。 */
  radius: number;
}

/** 网格经 `matrix` 变换后的米制 AABB 与包围球。 */
export function computeOsgbMeshBounds(mesh: OsgbMeshEntry): OsgbBoundsMeters {
  const { positions, matrix } = { positions: mesh.geometry.positions, matrix: mesh.matrix };
  const min: OsgbVec3 = [Infinity, Infinity, Infinity];
  const max: OsgbVec3 = [-Infinity, -Infinity, -Infinity];
  const p: OsgbVec3 = [0, 0, 0];
  for (let i = 0; i < positions.length; i += 3) {
    osgbMatrixTransformPoint(matrix, positions[i], positions[i + 1], positions[i + 2], p);
    for (let k = 0; k < 3; k++) {
      if (p[k] < min[k]) min[k] = p[k];
      if (p[k] > max[k]) max[k] = p[k];
    }
  }
  if (!Number.isFinite(min[0])) throw new OsgbError('OsgbData: 网格含非有限顶点，无法计算包围球');
  const center: OsgbVec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
  const radius = 0.5 * Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
  return { min, max, center, radius };
}

/** 米制 ECEF → 归一化 ECEF（引擎世界单位）。 */
export function osgbToNormalized(p: OsgbVec3, out: [number, number, number] = [0, 0, 0]): [number, number, number] {
  out[0] = p[0] / TILESET_EARTH_SCALE;
  out[1] = p[1] / TILESET_EARTH_SCALE;
  out[2] = p[2] / TILESET_EARTH_SCALE;
  return out;
}

// ── Primitive 组装 ───────────────────────────────────────────────────────────

/** 纹理加载器：同步 / 异步返回 GPUTexture 或 ImageBitmap；null = 无纹理（退回材质色）。 */
export type OsgbTextureLoader = (
  ref: OsgbTextureRef,
  baseUrl: string
) => GPUTexture | ImageBitmap | null | undefined | Promise<GPUTexture | ImageBitmap | null | undefined>;

export interface BuildPrimitiveOptions {
  /** RTC 中心（归一化 ECEF f64）；缺省取网格世界包围球中心。 */
  origin?: [number, number, number];
  /** 纹理加载器；缺省 = 内嵌 rgba 直传 + 外部文件 fetch→createImageBitmap。传 null 不加载纹理。 */
  textureLoader?: OsgbTextureLoader | null;
  /** 外部纹理相对路径的解析基准（通常为 .osgb 的 URL）。 */
  baseUrl?: string;
  /** 入参是 OsgbNode 时取第几个网格（缺省 0）。 */
  meshIndex?: number;
}

/**
 * 组装引擎 Primitive（不注册场景）。顶点 = 「归一化世界坐标 − origin」，
 * 布局 pos3 + normal3 + uv2；索引 Uint32；颜色取材质 diffuse。
 * 纹理按 `textureLoader` 结果经 `primitive.setTexture` 挂上（异步结果到达时再挂）。
 */
export function buildPrimitiveFromOsgb(
  context: Context,
  osgb: OsgbNode | OsgbMeshEntry | OsgbScene,
  options?: BuildPrimitiveOptions
): Primitive {
  const mesh = resolveMesh(osgb, options?.meshIndex ?? 0);
  const origin = options?.origin ?? defaultOrigin(mesh);
  const vertices = buildInterleavedVertices(mesh, origin);
  const indices = new Uint32Array(mesh.geometry.indices);
  const d = mesh.material.diffuse;
  const primitive = new Primitive(context, {
    vertices,
    indices,
    color: new Color(d[0], d[1], d[2], d[3]),
    origin: [origin[0], origin[1], origin[2]],
  });

  const loader: OsgbTextureLoader | null = options?.textureLoader === undefined
    ? (ref, baseUrl) => defaultOsgbTextureLoader(context, ref, baseUrl)
    : options.textureLoader;
  if (loader && mesh.texture) {
    void loadOsgbTexture(context, loader, mesh.texture, options?.baseUrl ?? '').then((tex) => {
      // 纹理到达前 Primitive 已被销毁（tex 为 null 或图元已卸载）时不再挂接
      if (tex) primitive.setTexture(tex);
    }).catch((error: unknown) => {
      console.warn('OsgbData: 纹理加载失败（保持材质色）', error);
    });
  }
  return primitive;
}

/**
 * 调用纹理加载器并归一成 Promise<GPUTexture | null>：
 * 同步 / 异步结果均可，ImageBitmap 自动上传为纹理；加载器抛错 → Promise 拒绝（调用方决定是否降级）。
 */
export function loadOsgbTexture(
  context: Context,
  loader: OsgbTextureLoader | null | undefined,
  ref: OsgbTextureRef,
  baseUrl: string
): Promise<GPUTexture | null> {
  if (!loader) return Promise.resolve(null);
  try {
    const result = loader(ref, baseUrl);
    if (result === null || result === undefined) return Promise.resolve(null);
    return Promise.resolve(result).then((tex) => (tex ? toGpuTexture(context, tex) : null));
  } catch (error) {
    return Promise.reject(error);
  }
}

function isImageBitmap(tex: GPUTexture | ImageBitmap): tex is ImageBitmap {
  return typeof ImageBitmap !== 'undefined' && tex instanceof ImageBitmap;
}

function toGpuTexture(context: Context, tex: GPUTexture | ImageBitmap): GPUTexture {
  return isImageBitmap(tex) ? uploadImageBitmap(context, tex) : tex;
}

function resolveMesh(osgb: OsgbNode | OsgbMeshEntry | OsgbScene, meshIndex: number): OsgbMeshEntry {
  if ('geometry' in osgb && 'matrix' in osgb) return osgb as OsgbMeshEntry;
  const scene = 'meshes' in osgb && 'lods' in osgb ? (osgb as OsgbScene) : extractOsgbScene(osgb as OsgbNode);
  const mesh = scene.meshes[meshIndex];
  if (!mesh) throw new OsgbError(`OsgbData: 对象树中没有第 ${meshIndex} 个网格`);
  return mesh;
}

/** 缺省 RTC 中心 = 网格世界包围球中心（归一化）。 */
export function defaultOrigin(mesh: OsgbMeshEntry): [number, number, number] {
  return osgbToNormalized(computeOsgbMeshBounds(mesh).center);
}

/**
 * 交错顶点（8 float/顶点）：pos = M·p/R − origin，normal = normalize(N·n)，uv 已翻转 v。
 * 纯函数，测试直接调用。
 */
export function buildInterleavedVertices(mesh: OsgbMeshEntry, origin: [number, number, number]): Float32Array<ArrayBuffer> {
  const g = mesh.geometry;
  const out = new Float32Array(new ArrayBuffer(g.vertexCount * 8 * 4));
  const normalMatrix = osgbNormalMatrix(mesh.matrix);
  const p: OsgbVec3 = [0, 0, 0];
  for (let v = 0; v < g.vertexCount; v++) {
    const o = v * 8;
    osgbMatrixTransformPoint(mesh.matrix, g.positions[v * 3], g.positions[v * 3 + 1], g.positions[v * 3 + 2], p);
    out[o]     = p[0] / TILESET_EARTH_SCALE - origin[0];
    out[o + 1] = p[1] / TILESET_EARTH_SCALE - origin[1];
    out[o + 2] = p[2] / TILESET_EARTH_SCALE - origin[2];
    let nx = g.normals[v * 3], ny = g.normals[v * 3 + 1], nz = g.normals[v * 3 + 2];
    if (normalMatrix) {
      const tx = normalMatrix[0] * nx + normalMatrix[1] * ny + normalMatrix[2] * nz;
      const ty = normalMatrix[3] * nx + normalMatrix[4] * ny + normalMatrix[5] * nz;
      const tz = normalMatrix[6] * nx + normalMatrix[7] * ny + normalMatrix[8] * nz;
      nx = tx; ny = ty; nz = tz;
    }
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-20) { nx /= len; ny /= len; nz /= len; } else { nx = 0; ny = 0; nz = 1; }
    out[o + 3] = nx; out[o + 4] = ny; out[o + 5] = nz;
    out[o + 6] = g.uvs[v * 2];
    out[o + 7] = g.uvs[v * 2 + 1];
  }
  return out;
}

/** ImageBitmap → rgba8unorm 纹理（同 TilesetPrimitive.uploadBaseColorTexture）。 */
export function uploadImageBitmap(context: Context, bitmap: ImageBitmap): GPUTexture {
  const device = context.device;
  const texture = device.createTexture({
    label: 'Osgb.Texture',
    size: { width: bitmap.width, height: bitmap.height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture(
    { source: bitmap, flipY: false },
    { texture },
    { width: bitmap.width, height: bitmap.height }
  );
  return texture;
}

/** 内嵌 RGBA8 像素 → 纹理（queue.writeTexture，不经 ImageBitmap）。非 RGBA8 返回 null。 */
export function uploadInlineImage(context: Context, image: OsgbImageData): GPUTexture | null {
  if (image.compressed || image.pixelFormat !== OSGB_PIXEL_FORMAT.RGBA || image.dataType !== OSGB_DATA_TYPE.UNSIGNED_BYTE) {
    return null;
  }
  const expected = image.width * image.height * (image.depth > 0 ? image.depth : 1) * 4;
  if (image.data.byteLength < expected) {
    throw new OsgbError(`OsgbData: 内嵌图像数据不足（${image.data.byteLength} < ${expected} 字节）`);
  }
  const texture = context.device.createTexture({
    label: 'Osgb.InlineTexture',
    size: { width: image.width, height: image.height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  context.device.queue.writeTexture(
    { texture },
    image.data,
    { bytesPerRow: image.width * 4, rowsPerImage: image.height },
    { width: image.width, height: image.height }
  );
  return texture;
}

/** 解析外部纹理 URL：相对 `baseUrl`（.osgb 的 URL）所在目录；fileName 自身是 URL / 根相对路径时原样返回。 */
export function resolveOsgbTextureUrl(fileName: string, baseUrl: string): string {
  if (!fileName) return '';
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(fileName) || fileName.startsWith('/')) return fileName;
  const slash = baseUrl.lastIndexOf('/');
  const joined = (slash >= 0 ? baseUrl.slice(0, slash + 1) : '') + fileName;
  if (typeof URL === 'undefined' || !/^[a-z][a-z0-9+.-]*:\/\//i.test(baseUrl)) return joined;
  try {
    return new URL(joined).href;
  } catch {
    return joined;
  }
}

/**
 * 缺省纹理加载器：内嵌 rgba8 → 直传纹理；压缩内嵌 → 只记录不解码（warn + null）；
 * 外部文件 → fetch → createImageBitmap → 纹理（无 createImageBitmap 的环境降级为 null）。
 */
export function defaultOsgbTextureLoader(
  context: Context,
  ref: OsgbTextureRef,
  baseUrl: string
): GPUTexture | null | Promise<GPUTexture | null> {
  if (ref.image) {
    if (ref.image.compressed) {
      console.warn(`OsgbData: 压缩内嵌纹理（${ref.image.width}×${ref.image.height}）暂不解码，使用材质色`);
      return null;
    }
    const inline = uploadInlineImage(context, ref.image);
    if (inline) return inline;
  }
  if (!ref.fileName) return null;
  return loadExternalTexture(context, resolveOsgbTextureUrl(ref.fileName, baseUrl));
}

/** 外部纹理文件 → 纹理（fetch → Blob → createImageBitmap → 上传）。 */
export async function loadExternalTexture(context: Context, url: string): Promise<GPUTexture | null> {
  if (typeof createImageBitmap === 'undefined') {
    console.warn(`OsgbData: 当前环境无 createImageBitmap，外部纹理 ${url} 未加载`);
    return null;
  }
  const res = await fetch(url);
  if (!res.ok) throw new OsgbError(`OsgbData: 纹理请求失败 ${url}（${res.status} ${res.statusText}）`);
  const bitmap = await createImageBitmap(await res.blob());
  return uploadImageBitmap(context, bitmap);
}
