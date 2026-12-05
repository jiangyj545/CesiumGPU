/**
 * OsgbWriter – OSGB 测试写出器（与 OsgbBinary 读入器配对做双向往返）+ 合成样本生成器。
 *
 * 本模块不是运行时依赖（页面 / 调度层不引用）：供 tests/loader/osgb.spec.ts 与
 * scripts/buildOsgbSample.mjs 使用（落盘与 PNG 编码在脚本侧——src/ 不依赖 node 内建模块）。
 * 二进制编码全部委托 OsgbBinary.writeOsgbObject，
 * 这里只负责按类 schema 摆放属性、生成白模城市几何与 CC/Smart3D 目录约定：
 *
 *   Tile_+000_+000/Tile_+000_+000.osgb        根 PagedLOD（无几何；RangeList → L0）
 *   Tile_+000_+000/Tile_+000_+000_L0_0.osgb   L0：全城体块（内嵌 rgba 纹理）+ RangeList → 4 个 L1
 *   Tile_+000_+000/Tile_+000_+000_L1_{0..3}.osgb  L1：四象限细节（坡屋顶 + 屋顶设备盒，外部 facade.png）
 *
 * 坐标：顶点为各瓦片自身 ENU 帧下的米制坐标，MatrixTransform（列主序 = ENU 基 + ECEF 米制平移）
 * 上球——每个文件自带绝对放置矩阵（CC 约定），不依赖父文件。
 */

import {
  OSGB_CENTER_MODE,
  OSGB_DATA_TYPE,
  OSGB_DATA_VARIANCE,
  OSGB_PIXEL_FORMAT,
  OSGB_PRIMITIVE_MODE,
  OSGB_RANGE_MODE,
  writeOsgbObject,
} from './OsgbBinary';
import type { OsgbImageData, OsgbObject, OsgbProperty, OsgbValue, OsgbVec4 } from './OsgbBinary';

// ── 对象构造辅助 ─────────────────────────────────────────────────────────────

/** 按键插入顺序造属性表（对象字面量保序）。 */
export function osgbObject(className: string, props: Record<string, OsgbValue> | OsgbProperty[]): OsgbObject {
  const properties: OsgbProperty[] = Array.isArray(props)
    ? props
    : Object.keys(props).map((name) => ({ name, value: props[name] as OsgbValue }));
  return { className, properties };
}

export interface OsgbGeometryInput {
  /** 局部米制坐标（3/顶点）。 */
  positions: Float32Array;
  /** 单位法线（3/顶点）；缺省全 (0,0,1)。 */
  normals?: Float32Array;
  /** UV（2/顶点，OSG/GL 约定 v 向上）；缺省全 0。 */
  uvs?: Float32Array;
  /** 顶点色 RGBA（float 0..1 或 uint8 0..255 → Vec4Array / Vec4ubArray）。 */
  colors?: Float32Array | Uint8Array;
  /** 三角形索引；Uint16Array → DrawElementsUShort，Uint32Array/number[] → DrawElementsUInt。 */
  indices: Uint16Array | Uint32Array | number[];
  /** 缺省 TRIANGLES。 */
  drawMode?: number;
}

/** osg::Geometry（含 osg::Drawable 的 VertexArray/NormalArray/ColorArray/TexCoordArray）。 */
export function createGeometryObject(input: OsgbGeometryInput, name = ''): OsgbObject {
  const vertexCount = input.positions.length / 3;
  const normals = input.normals ?? filled(vertexCount * 3, [0, 0, 1]);
  const uvs = input.uvs ?? new Float32Array(vertexCount * 2);
  let indicesObj: OsgbObject;
  if (input.indices instanceof Uint16Array) {
    indicesObj = osgbObject('osg::DrawElementsUShort', {
      Name: '', DataVariance: OSGB_DATA_VARIANCE.STATIC,
      DrawMode: input.drawMode ?? OSGB_PRIMITIVE_MODE.TRIANGLES,
      Indices: input.indices,
    });
  } else {
    const arr = input.indices instanceof Uint32Array ? input.indices : new Uint32Array(input.indices);
    indicesObj = osgbObject('osg::DrawElementsUInt', {
      Name: '', DataVariance: OSGB_DATA_VARIANCE.STATIC,
      DrawMode: input.drawMode ?? OSGB_PRIMITIVE_MODE.TRIANGLES,
      Indices: arr,
    });
  }
  const props: Record<string, OsgbValue> = {
    Name: name,
    DataVariance: OSGB_DATA_VARIANCE.STATIC,
    InitialBound: null,
    CullingActive: true,
    NodeMask: 0xffffffff,
    StateSet: null,
    Descriptions: [],
    VertexArray: input.positions,
    NormalArray: normals,
    ColorArray: input.colors ?? null,
    TexCoordArray: [uvs],
    PrimitiveSetList: [indicesObj],
  };
  return osgbObject('osg::Geometry', props);
}

function filled(n: number, pattern: number[]): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = pattern[i % pattern.length];
  return out;
}

export function createGeode(drawables: OsgbObject[], name = ''): OsgbObject {
  return osgbObject('osg::Geode', {
    Name: name, DataVariance: OSGB_DATA_VARIANCE.STATIC, InitialBound: null, CullingActive: true,
    NodeMask: 0xffffffff, StateSet: null, Descriptions: [], Drawables: drawables,
  });
}

export function createMatrixTransform(matrix: Float64Array, children: OsgbObject[], name = ''): OsgbObject {
  return osgbObject('osg::MatrixTransform', {
    Name: name, DataVariance: OSGB_DATA_VARIANCE.STATIC, InitialBound: null, CullingActive: true,
    NodeMask: 0xffffffff, StateSet: null, Descriptions: [], Children: children,
    ReferenceFrame: 0, Matrix: matrix,
  });
}

export function createGroup(children: OsgbObject[], name = ''): OsgbObject {
  return osgbObject('osg::Group', {
    Name: name, DataVariance: OSGB_DATA_VARIANCE.STATIC, InitialBound: null, CullingActive: true,
    NodeMask: 0xffffffff, StateSet: null, Descriptions: [], Children: children,
  });
}

export interface OsgbMaterialInput {
  ambient?: OsgbVec4;
  diffuse?: OsgbVec4;
  specular?: OsgbVec4;
  emission?: OsgbVec4;
  shininess?: number;
}

export function createMaterial(input: OsgbMaterialInput = {}): OsgbObject {
  return osgbObject('osg::Material', {
    Name: '', DataVariance: OSGB_DATA_VARIANCE.STATIC, ColorMode: 1,
    Ambient: input.ambient ?? [0.2, 0.2, 0.2, 1],
    Diffuse: input.diffuse ?? [0.85, 0.82, 0.78, 1],
    Specular: input.specular ?? [0.1, 0.1, 0.1, 1],
    Emission: input.emission ?? [0, 0, 0, 1],
    Shininess: input.shininess ?? 10,
  });
}

export interface OsgbImageInput {
  fileName?: string;
  /** 内嵌像素（RGBA8）。 */
  width?: number;
  height?: number;
  rgba?: Uint8Array<ArrayBuffer>;
  /** WriteHint：0 未指定 / 1 内嵌 / 2 外部文件。 */
  writeHint?: number;
}

export function createTexture2D(image: OsgbImageInput, name = ''): OsgbObject {
  const rgba = image.rgba;
  const width = image.width;
  const height = image.height;
  const hasInline = rgba !== undefined && width !== undefined && height !== undefined;
  const imageData: OsgbImageData | null = hasInline
    ? {
        width: width as number,
        height: height as number,
        depth: 1,
        pixelFormat: OSGB_PIXEL_FORMAT.RGBA,
        dataType: OSGB_DATA_TYPE.UNSIGNED_BYTE,
        packing: 1,
        compressed: false,
        blockWidth: 0,
        blockHeight: 0,
        data: rgba,
        mipLevels: 0,
      }
    : null;
  const imageObj = osgbObject('osg::Image', {
    Name: '',
    DataVariance: OSGB_DATA_VARIANCE.STATIC,
    FileName: image.fileName ?? '',
    WriteHint: image.writeHint ?? (hasInline ? 1 : image.fileName ? 2 : 0),
    ImageData: imageData,
  });
  return osgbObject('osg::Texture2D', {
    Name: name, DataVariance: OSGB_DATA_VARIANCE.STATIC,
    WrapS: 1, WrapT: 1, WrapR: 1,           // REPEAT
    MinFilter: 3, MagFilter: 1,             // LINEAR_MIPMAP_LINEAR / LINEAR
    InternalFormat: 0, SourceFormat: 0, SourceType: 0,
    UnrefImageDataAfterApply: false,
    Image: imageObj,
  });
}

/** osg::StateSet：可选材质 + 0 号纹理单元的一张 2D 纹理。 */
export function createStateSet(material: OsgbObject | null, texture: OsgbObject | null, name = ''): OsgbObject {
  return osgbObject('osg::StateSet', {
    Name: name,
    DataVariance: OSGB_DATA_VARIANCE.STATIC,
    RenderingHint: 0,
    ModeList: [0x0b50, 1],                                  // GL_LIGHTING on
    AttributeList: material ? [0x1200, material] : [],       // GL_LIGHTING_BIT → Material
    TextureAttributeList: texture ? [[0x1701, texture]] : [], // GL_TEXTURE_2D @ unit 0
  });
}

export function withStateSet(node: OsgbObject, stateSet: OsgbObject | null): OsgbObject {
  for (const p of node.properties) if (p.name === 'StateSet') p.value = stateSet;
  return node;
}

export interface OsgbPagedLodInput {
  name?: string;
  /** ENU / ECEF 米制中心。 */
  center: [number, number, number];
  radius: number;
  /** [min, max] 列表；与 fileNames 同序。 */
  ranges: Array<[number, number]>;
  /** 与 ranges 同序的外部文件名；'' = 该 range 的子节点在本文件内。 */
  fileNames: string[];
  children?: OsgbObject[];
  databasePath?: string;
  rangeMode?: number;
  userData?: Array<{ name: string; value: OsgbObject | null }>;
}

/** osg::PagedLOD（含 osg::LOD 的 Center/Radius/RangeList）。 */
export function createPagedLOD(input: OsgbPagedLodInput): OsgbObject {
  const rangeList = new Float64Array(input.ranges.length * 2);
  input.ranges.forEach(([lo, hi], i) => { rangeList[i * 2] = lo; rangeList[i * 2 + 1] = hi; });
  const props: Record<string, OsgbValue> = {
    Name: input.name ?? '',
    DataVariance: OSGB_DATA_VARIANCE.STATIC,
    UserDataContainer: input.userData ? osgbObject('osg::UserDataContainer', {
      Name: '', DataVariance: OSGB_DATA_VARIANCE.UNSPECIFIED, Values: input.userData,
    }) : null,
    InitialBound: null,
    CullingActive: true,
    NodeMask: 0xffffffff,
    StateSet: null,
    Descriptions: [],
    Children: input.children ?? [],
    CenterMode: OSGB_CENTER_MODE.USER_DEFINED_CENTER,
    Center: input.center,
    Radius: input.radius,
    RangeMode: input.rangeMode ?? OSGB_RANGE_MODE.DISTANCE_FROM_EYE_POINT,
    RangeList: rangeList,
    DatabasePath: input.databasePath ?? '',
    FileNameList: input.fileNames,
    NumChildrenThatCannotBeExpired: 0,
    DisableExternalChildrenPaging: false,
  };
  return osgbObject('osg::PagedLOD', props);
}

// ── WGS84 / ENU（与引擎 ecefFromLonLatHeight 同系：米制 ECEF = 归一化 × a）────

const WGS84_A = 6378137.0;
const WGS84_B = 6356752.3142;
const WGS84_E2 = 1 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);

/** 大地坐标 → 米制 ECEF。 */
export function geodeticToEcefMeters(lonDeg: number, latDeg: number, heightM: number): [number, number, number] {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const sLat = Math.sin(lat), cLat = Math.cos(lat);
  const n = WGS84_A / Math.sqrt(1 - WGS84_E2 * sLat * sLat);
  return [
    (n + heightM) * cLat * Math.cos(lon),
    (n + heightM) * cLat * Math.sin(lon),
    (n * (1 - WGS84_E2) + heightM) * sLat,
  ];
}

/**
 * 以 (lon, lat, h) 为原点的 ENU → 米制 ECEF 矩阵（列主序：列 0 东、列 1 北、列 2 天、列 3 平移）。
 */
export function enuToEcefMatrix(lonDeg: number, latDeg: number, heightM = 0): Float64Array {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const sLon = Math.sin(lon), cLon = Math.cos(lon);
  const sLat = Math.sin(lat), cLat = Math.cos(lat);
  const [x, y, z] = geodeticToEcefMeters(lonDeg, latDeg, heightM);
  const m = new Float64Array(16);
  m[0] = -sLon;          m[1] = cLon;           m[2] = 0;    m[3] = 0;   // East
  m[4] = -sLat * cLon;   m[5] = -sLat * sLon;   m[6] = cLat; m[7] = 0;   // North
  m[8] = cLat * cLon;    m[9] = cLat * sLon;    m[10] = sLat; m[11] = 0; // Up
  m[12] = x;             m[13] = y;             m[14] = z;   m[15] = 1;  // 原点
  return m;
}

// ── 合成白模城市 ─────────────────────────────────────────────────────────────

export interface SampleOsgbOptions {
  /** 城市中心经度（度）。 */
  lonDeg?: number;
  /** 城市中心纬度（度）。 */
  latDeg?: number;
  /** 每边街区数（缺省 16 → 256 栋）。 */
  cells?: number;
  /** 街区边长（米，缺省 40）。 */
  cellSizeM?: number;
  /** L0 → L1 的细化距离（米，缺省 3000：相机距中心 < 3 km 细化到 L1）。 */
  refineDistanceM?: number;
  /** 固定种子（幂等）。 */
  seed?: number;
  /** L0 内嵌纹理边长（像素，缺省 8）。 */
  inlineTextureSize?: number;
  /** L1 外部纹理边长（像素，缺省 64）。 */
  facadeTextureSize?: number;
}

export interface SampleTexture {
  width: number;
  height: number;
  rgba: Uint8Array<ArrayBuffer>;
}

export interface SampleOsgbTileset {
  /** 相对路径（POSIX 分隔符）→ .osgb 字节。 */
  files: Map<string, Uint8Array>;
  /** 相对路径 → 外部纹理像素（由脚本编码为 PNG 落盘）。 */
  textures: Map<string, SampleTexture>;
  /** 根文件相对路径。 */
  rootFile: string;
  origin: { lonDeg: number; latDeg: number; heightM: number };
  /** 城市边长（米）。 */
  extentM: number;
  refineDistanceM: number;
  buildingCount: number;
  /** 全城最大建筑高度（米）。 */
  maxHeightM: number;
}

interface Building {
  e0: number; n0: number; e1: number; n1: number;
  height: number;
}

/** mulberry32 固定种子 PRNG。 */
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 可增长三角网格（局部 ENU 米制，平面法线，面内平面 UV）。 */
class MeshBuilder {
  positions: number[] = [];
  normals: number[] = [];
  uvs: number[] = [];
  indices: number[] = [];
  private _vertexCount = 0;

  get vertexCount(): number { return this._vertexCount; }

  /**
   * 三角形 (a, b, c)：ENU 坐标 [e, n, u]；外向由绕序决定，法线按叉积算。
   * uv 轴：`uAxis` 沿单位向量（缺省 = 面内水平方向），每 `uvScale` 米重复一次贴图。
   */
  tri(a: number[], b: number[], c: number[], uvScale = 8): void {
    const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let nx = ab[1] * ac[2] - ab[2] * ac[1];
    let ny = ab[2] * ac[0] - ab[0] * ac[2];
    let nz = ab[0] * ac[1] - ab[1] * ac[0];
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    // 面内 u 轴 = 天顶方向与法线的叉积（墙面为水平方向）；法线朝天时退化为东向
    let ux = ny * 1 - nz * 0, uy = nz * 0 - nx * 1, uz = 0;   // n × up
    if (Math.hypot(ux, uy, uz) < 1e-6) { ux = 1; uy = 0; uz = 0; }
    const ul = Math.hypot(ux, uy, uz); ux /= ul; uy /= ul; uz /= ul;
    // v 轴 = 法线 × u（墙面为竖直向上）
    const vx = ny * uz - nz * uy, vy = nz * ux - nx * uz, vz = nx * uy - ny * ux;
    const base = this._vertexCount;
    for (const p of [a, b, c]) {
      this.positions.push(p[0], p[1], p[2]);
      this.normals.push(nx, ny, nz);
      this.uvs.push((p[0] * ux + p[1] * uy + p[2] * uz) / uvScale, (p[0] * vx + p[1] * vy + p[2] * vz) / uvScale);
      this._vertexCount++;
    }
    this.indices.push(base, base + 1, base + 2);
  }

  quad(a: number[], b: number[], c: number[], d: number[], uvScale = 8): void {
    this.tri(a, b, c, uvScale);
    this.tri(a, c, d, uvScale);
  }

  /** 轴对齐盒（无底面）：4 墙 + 顶 = 10 三角。 */
  box(e0: number, n0: number, u0: number, e1: number, n1: number, u1: number): void {
    this.quad([e0, n0, u0], [e1, n0, u0], [e1, n0, u1], [e0, n0, u1]); // 南
    this.quad([e1, n0, u0], [e1, n1, u0], [e1, n1, u1], [e1, n0, u1]); // 东
    this.quad([e1, n1, u0], [e0, n1, u0], [e0, n1, u1], [e1, n1, u1]); // 北
    this.quad([e0, n1, u0], [e0, n0, u0], [e0, n0, u1], [e0, n1, u1]); // 西
    this.quad([e0, n0, u1], [e1, n0, u1], [e1, n1, u1], [e0, n1, u1]); // 顶
  }

  toGeometry(): OsgbGeometryInput {
    return {
      positions: new Float32Array(this.positions),
      normals: new Float32Array(this.normals),
      uvs: new Float32Array(this.uvs),
      indices: this.indices,
    };
  }
}

function generateBuildings(cells: number, cell: number, seed: number): Building[] {
  const rng = makeRng(seed);
  const out: Building[] = [];
  const half = (cells * cell) / 2;
  for (let r = 0; r < cells; r++) {
    for (let c = 0; c < cells; c++) {
      const cx = -half + (c + 0.5) * cell;
      const cy = -half + (r + 0.5) * cell;
      const w = cell * (0.45 + 0.25 * rng());
      const d = cell * (0.45 + 0.25 * rng());
      const tower = rng() < 0.18;
      const height = tower ? 45 + 45 * rng() : 9 + 24 * rng();
      out.push({ e0: cx - w / 2, n0: cy - d / 2, e1: cx + w / 2, n1: cy + d / 2, height });
    }
  }
  return out;
}

/** L0 体块：每栋 10 三角。 */
function buildCoarseMesh(buildings: Building[]): MeshBuilder {
  const m = new MeshBuilder();
  for (const b of buildings) m.box(b.e0, b.n0, 0, b.e1, b.n1, b.height);
  return m;
}

/** L1 细节：墙体 8 + 双坡屋顶 4 + 屋顶设备盒 10 = 22 三角/栋。 */
function buildDetailedMesh(buildings: Building[]): MeshBuilder {
  const m = new MeshBuilder();
  for (const b of buildings) {
    const { e0, n0, e1, n1, height: h } = b;
    m.quad([e0, n0, 0], [e1, n0, 0], [e1, n0, h], [e0, n0, h]);
    m.quad([e1, n0, 0], [e1, n1, 0], [e1, n1, h], [e1, n0, h]);
    m.quad([e1, n1, 0], [e0, n1, 0], [e0, n1, h], [e1, n1, h]);
    m.quad([e0, n1, 0], [e0, n0, 0], [e0, n0, h], [e0, n1, h]);
    const rise = Math.min(3.5, (n1 - n0) / 6);
    const ridgeN = (n0 + n1) / 2;
    const r0 = [e0, ridgeN, h + rise], r1 = [e1, ridgeN, h + rise];
    m.tri([e0, n0, h], [e1, n0, h], r1); m.tri([e0, n0, h], r1, r0);   // 南坡
    m.tri([e1, n1, h], [e0, n1, h], r0); m.tri([e1, n1, h], r0, r1);   // 北坡
    const bx0 = e0 + (e1 - e0) * 0.3, bx1 = bx0 + (e1 - e0) * 0.25;
    const by0 = n0 + (n1 - n0) * 0.35, by1 = by0 + (n1 - n0) * 0.3;
    m.box(bx0, by0, h + rise, bx1, by1, h + rise + 2.6);               // 设备盒
  }
  return m;
}

/** 简单立面贴图：米色底 + 窗格（深蓝灰），4×4 窗。 */
export function makeFacadeTexture(size: number): SampleTexture {
  const rgba = new Uint8Array(size * size * 4);
  const cell = size / 4;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cx = x % cell, cy = y % cell;
      const frame = cell * 0.22;
      const window_ = cx >= frame && cx < cell - frame && cy >= frame * 0.8 && cy < cell - frame * 0.8;
      const lit = window_ && ((Math.floor(x / cell) + Math.floor(y / cell)) % 3 === 0);
      const o = (y * size + x) * 4;
      if (window_) {
        rgba[o] = lit ? 232 : 70; rgba[o + 1] = lit ? 226 : 96; rgba[o + 2] = lit ? 190 : 128; rgba[o + 3] = 255;
      } else {
        const shade = 196 + ((x * 7 + y * 13) % 12);
        rgba[o] = shade; rgba[o + 1] = shade - 10; rgba[o + 2] = shade - 28; rgba[o + 3] = 255;
      }
    }
  }
  return { width: size, height: size, rgba };
}

/** L0 内嵌小贴图：浅灰底 + 细网格线。 */
export function makeInlineTexture(size: number): SampleTexture {
  const rgba = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const line = x === 0 || y === 0;
      const o = (y * size + x) * 4;
      const v = line ? 150 : 222 - ((x + y) % 2) * 10;
      rgba[o] = v; rgba[o + 1] = v; rgba[o + 2] = v - 4; rgba[o + 3] = 255;
    }
  }
  return { width: size, height: size, rgba };
}

const ROOT_DIR = 'Tile_+000_+000';
const ROOT_FILE = `${ROOT_DIR}/Tile_+000_+000.osgb`;
const FACADE_FILE = `${ROOT_DIR}/facade.png`;
/** OSG 约定的「无限远」上界。 */
const FAR_RANGE = 1e30;

/**
 * 生成一套 2 级 LOD 的合成白模城市（CC/Smart3D 目录约定）。
 * 返回 .osgb 字节表与外部纹理像素表；`writeSampleOsgbTileset` 负责落盘。
 */
export function createSampleOsgbTileset(options: SampleOsgbOptions = {}): SampleOsgbTileset {
  const lonDeg = options.lonDeg ?? 114.30;
  const latDeg = options.latDeg ?? 30.54;
  const cells = options.cells ?? 16;
  const cell = options.cellSizeM ?? 40;
  const refine = options.refineDistanceM ?? 3000;
  const seed = options.seed ?? 20261205;
  const extent = cells * cell;
  const half = extent / 2;
  const buildings = generateBuildings(cells, cell, seed);
  const maxHeight = buildings.reduce((m, b) => Math.max(m, b.height), 0);
  const rootRadius = Math.hypot(half, half) + maxHeight;
  const inlineSize = options.inlineTextureSize ?? 8;
  const facadeSize = options.facadeTextureSize ?? 64;

  const files = new Map<string, Uint8Array>();
  const textures = new Map<string, SampleTexture>();
  textures.set(FACADE_FILE, makeFacadeTexture(facadeSize));

  const centerM = geodeticToEcefMeters(lonDeg, latDeg, 0);

  // ── 根：只负责分页，无几何 ────────────────────────────────────────────────
  const root = createPagedLOD({
    name: 'root',
    center: centerM,
    radius: rootRadius,
    ranges: [[0, FAR_RANGE]],
    fileNames: ['Tile_+000_+000_L0_0.osgb'],
    userData: [
      { name: 'dimensions', value: osgbObject('osg::RefMatrixd', {
          Name: '', DataVariance: OSGB_DATA_VARIANCE.UNSPECIFIED,
          Matrix: diagMatrix(extent, extent, maxHeight),
        }) },
      { name: 'nodetype', value: osgbObject('osg::UserObject', { Name: '', DataVariance: 0, Value: 'root' }) },
    ],
  });
  files.set(ROOT_FILE, writeOsgbObject(root));

  // ── L0：全城体块 + 内嵌纹理 ───────────────────────────────────────────────
  const coarse = buildCoarseMesh(buildings);
  const l0Mesh = withStateSet(createGeometryObject(coarse.toGeometry(), 'L0'), createStateSet(
    createMaterial({ diffuse: [0.9, 0.88, 0.84, 1] }),
    createTexture2D(makeInlineTexture(inlineSize), 'inline'),
  ));
  const l0 = createPagedLOD({
    name: 'L0',
    center: centerM,
    radius: rootRadius,
    ranges: [[0, refine], [0, refine], [0, refine], [0, refine], [refine, FAR_RANGE]],
    fileNames: ['Tile_+000_+000_L1_0.osgb', 'Tile_+000_+000_L1_1.osgb', 'Tile_+000_+000_L1_2.osgb', 'Tile_+000_+000_L1_3.osgb', ''],
    children: [createMatrixTransform(enuToEcefMatrix(lonDeg, latDeg, 0), [createGeode([l0Mesh], 'L0')], 'L0')],
  });
  files.set(`${ROOT_DIR}/Tile_+000_+000_L0_0.osgb`, writeOsgbObject(l0));

  // ── L1：四象限细节 + 外部 facade.png（bit0 = 东、bit1 = 北：0 西南、1 东南、2 西北、3 东北）──
  const quadrants: Building[][] = [[], [], [], []];
  for (const b of buildings) {
    const idx = (b.e0 >= 0 ? 1 : 0) + (b.n0 >= 0 ? 2 : 0);
    quadrants[idx].push(b);
  }
  quadrants.forEach((list, i) => {
    const qe = (i % 2 === 0 ? -half : 0) + half / 2;
    const qn = (i < 2 ? -half : 0) + half / 2;
    // 象限 ENU 原点的经纬度（等距近似：320 m 量级内误差 < 1 m）
    const qLon = lonDeg + qe / (111320 * Math.cos((latDeg * Math.PI) / 180));
    const qLat = latDeg + qn / 111320;
    const qCenter = geodeticToEcefMeters(qLon, qLat, 0);
    const local = list.map((b) => ({ ...b, e0: b.e0 - qe, e1: b.e1 - qe, n0: b.n0 - qn, n1: b.n1 - qn }));
    const mesh = withStateSet(createGeometryObject(buildDetailedMesh(local).toGeometry(), `L1_${i}`), createStateSet(
      createMaterial({ diffuse: [1, 1, 1, 1] }),
      createTexture2D({ fileName: 'facade.png', writeHint: 2 }, 'facade'),
    ));
    const qRadius = Math.hypot(half / 2, half / 2) + maxHeight + 6;
    const l1 = createPagedLOD({
      name: `L1_${i}`,
      center: qCenter,
      radius: qRadius,
      ranges: [[0, FAR_RANGE]],
      fileNames: [''],
      children: [createMatrixTransform(enuToEcefMatrix(qLon, qLat, 0), [createGeode([mesh], `L1_${i}`)], `L1_${i}`)],
    });
    files.set(`${ROOT_DIR}/Tile_+000_+000_L1_${i}.osgb`, writeOsgbObject(l1));
  });

  return {
    files,
    textures,
    rootFile: ROOT_FILE,
    origin: { lonDeg, latDeg, heightM: 0 },
    extentM: extent,
    refineDistanceM: refine,
    buildingCount: buildings.length,
    maxHeightM: maxHeight,
  };
}

function diagMatrix(x: number, y: number, z: number): Float64Array {
  const m = new Float64Array(16);
  m[0] = x; m[5] = y; m[10] = z; m[15] = 1;
  return m;
}
