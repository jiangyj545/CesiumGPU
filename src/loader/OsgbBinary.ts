/**
 * OsgbBinary – OSG 二进制（`.osgb`，osgDB::ObjectStream）读写。原创实现，
 * 仅参考 OpenSceneGraph 公开的 ObjectStream 格式描述，不复制其代码。
 *
 * ── 字节约定（读写两侧对称；交接文档逐条说明）────────────────────────────
 * 文件头（16 字节）：
 *   u32  magic = 0x0DBDF7EE（固定大端，与后续字节序无关）
 *   u8   byteOrder：0 = 小端、1 = 大端（其后所有多字节数值按此序；写出默认小端）
 *   u8×3 保留 0
 *   u32  version = OSGB_STREAM_VERSION（161，OSG 3.6 系 ObjectStream 版本号约定；读取不校验）
 *   u32  FIELDS  特性位：bit0 = 带 Options 字符串、bit1 = 带 PixelSize；本实现写 0
 *   [string options] [u32 pixelSize]（仅 FIELDS 对应位为 1 时出现）
 *   u32  BEGIN_BRACKET（0）  ← 根对象之前
 *   OBJECT
 *   u32  END_BRACKET（1）    ← 根对象之后
 *
 * 标记（MARKER）：OSG_BEGIN_BRACKET = u32 0、OSG_END_BRACKET = u32 1、
 *   OSGB_MARK_END = u32 0xFFFFFFFF（OSG 的 int -1 MARKER，终止属性列表）。
 *
 * 字符串（writeWrappedString）：u32 字节长度 + UTF-8 字节 + '\0' 补到 4 的倍数
 *   （按自身长度补齐，不对齐到流绝对位置）。字节块（图像数据）同规则。
 *
 * 标量：bool 1 字节、char/uchar 1、short/ushort 2、int/uint/float/enum 4、
 *   longlong/double 8；vec2/vec3/vec4 = float×N、vec2d/vec3d/vec4d/quat/plane = double×N、
 *   matrixd = BEGIN_BRACKET + 16×double（列主序，p' = M·p，同引擎 Matrix4.values）
 *   + END_BRACKET。（OSG 的 LOD Center / InitialBound 为 Vec3d，顶点数组为 Vec3f。）
 *
 * 对象（writeObject）：u8 useClassAlias(0) + string className + 属性序列 + MARK_END。
 *   属性 = string name + value。首个属性固定为 `UniqueID`(u32)：写出器给每个
 *   首次出现的对象分配递增 id；再次引用同一对象时只写 `UniqueID` + MARK_END
 *   （回引），读取器据 id 查缓存直接返回已读对象。
 *   未知类名 / 未知属性名 → 抛 OsgbError（无类型信息无法跳过，不静默吞）。
 *
 * 复合值：
 *   object    ：u32 present(0|1) + OBJECT
 *   list<T>   ：u32 count + BEGIN_BRACKET + 元素 + END_BRACKET。T 为数值标量 /
 *               vecN 时元素读成**扁平类型化数组**（Float32Array 等，百万级顶点
 *               友好）；T 为 object/string/嵌套 list/map 时读成普通数组。
 *   map<K,V>  ：u32 count + BEGIN_BRACKET + (K, V)×count + END_BRACKET → 扁平 [k0,v0,k1,v1…]
 *   sphere    ：u32 present + vec3d center + double radius（缺省 null）
 *   image     ：u32 present + u32 w,h,depth + i32 pixelFormat + i32 dataType + u32 packing
 *               + u32 compressed [+ u32 blockW, blockH] + u32 dataSize + bytes(补 4) + u32 mipLevels
 *   uservalues：u32 count + BEGIN_BRACKET + (string name, u32 present, OBJECT?)×count + END_BRACKET
 *   colorarray：颜色数组（Vec4Array / Vec4ubArray）：u32 componentType（0 = float32×4，1 = uint8×4）
 *               + u32 count + BEGIN_BRACKET + 元素 + END_BRACKET
 *
 * 文本 `.osg` / `.osgt` 变体：首 4 字节不是 magic 且可解码为可打印文本 → 抛
 *   OsgbError（识别但不解析）。
 */

export const OSGB_MAGIC = 0x0dbdf7ee;
export const OSGB_STREAM_VERSION = 161;
export const OSGB_BEGIN_BRACKET = 0x00000000;
export const OSGB_END_BRACKET = 0x00000001;
export const OSGB_MARK_END = 0xffffffff;
export const OSGB_UNIQUE_ID = 'UniqueID';

/** 字符串 / 字节块的 '\0' 补齐粒度。 */
const BYTE_ALIGNMENT = 4;
/** 字符串长度上限（防损坏数据触发巨量分配）。 */
const MAX_STRING_BYTES = 1 << 24;
const FILE_HEADER_BYTES = 16;

let textEncoder: TextEncoder | undefined;
let textDecoder: TextDecoder | undefined;
function getTextEncoder(): TextEncoder {
  if (textEncoder === undefined) {
    textEncoder = new TextEncoder();
  }
  return textEncoder;
}
function getTextDecoder(): TextDecoder {
  if (textDecoder === undefined) {
    textDecoder = new TextDecoder('utf-8');
  }
  return textDecoder;
}

export class OsgbError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'OsgbError';
  }
}

// ── 枚举（与 OSG / GL 常量一致）──────────────────────────────────────────────

export const OSGB_DATA_VARIANCE = {
  UNSPECIFIED: 0,
  STATIC: 1,
  DYNAMIC: 2,
} as const;

export const OSGB_PRIMITIVE_MODE = {
  POINTS: 0,
  LINES: 1,
  LINE_STRIP: 3,
  TRIANGLES: 4,
  TRIANGLE_STRIP: 5,
  TRIANGLE_FAN: 6,
} as const;

export const OSGB_RANGE_MODE = {
  /** 范围值 = 视点到 LOD 中心的距离（米）。 */
  DISTANCE_FROM_EYE_POINT: 0,
  /** 范围值 = 包围球在屏幕上的像素尺寸。 */
  PIXEL_SIZE_ON_SCREEN: 1,
} as const;

export const OSGB_CENTER_MODE = {
  USE_BOUNDING_SPHERE_CENTER: 0,
  USER_DEFINED_CENTER: 1,
  UNION_BOUNDING_SPHERE_CENTER: 2,
} as const;

/** osg::Image 像素格式（GL 枚举）。 */
export const OSGB_PIXEL_FORMAT = {
  ALPHA: 0x1906,
  RGB: 0x1907,
  RGBA: 0x1908,
  BGR: 0x80e0,
  BGRA: 0x80e1,
} as const;

/** osg::Image 数据类型（GL 枚举）。 */
export const OSGB_DATA_TYPE = {
  UNSIGNED_BYTE: 0x1401,
  UNSIGNED_SHORT: 0x1403,
  FLOAT: 0x1406,
} as const;

// ── 值模型 ───────────────────────────────────────────────────────────────────

export type OsgbVec2 = [number, number];
export type OsgbVec3 = [number, number, number];
export type OsgbVec4 = [number, number, number, number];
export type OsgbQuat = [number, number, number, number];
export type OsgbPlane = [number, number, number, number];
export type OsgbNumericArray =
  | Float32Array | Float64Array | Int8Array | Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array;

export interface OsgbSphere {
  center: OsgbVec3;
  radius: number;
}

export interface OsgbImageData {
  width: number;
  height: number;
  depth: number;
  /** GL 像素格式（OSGB_PIXEL_FORMAT）。 */
  pixelFormat: number;
  /** GL 数据类型（OSGB_DATA_TYPE）。 */
  dataType: number;
  packing: number;
  /** 压缩纹理（DXT/ETC 等）：只保留字节与块尺寸，不解码。 */
  compressed: boolean;
  blockWidth: number;
  blockHeight: number;
  data: Uint8Array<ArrayBuffer>;
  mipLevels: number;
}

export interface OsgbObject {
  className: string;
  properties: OsgbProperty[];
}

export interface OsgbProperty {
  name: string;
  value: OsgbValue;
}

export interface OsgbUserValue {
  name: string;
  value: OsgbObject | null;
}

export type OsgbValue =
  | boolean
  | number
  | string
  | OsgbNumericArray
  | OsgbVec2
  | OsgbVec3
  | OsgbVec4
  | OsgbQuat
  | OsgbPlane
  | OsgbSphere
  | OsgbImageData
  | OsgbUserValue[]
  | OsgbObject
  | null
  | OsgbValue[];

// ── 类注册表（schema）────────────────────────────────────────────────────────

export type OsgbPropertyType =
  | 'bool' | 'char' | 'uchar' | 'short' | 'ushort' | 'int' | 'uint' | 'longlong'
  | 'float' | 'double' | 'string' | 'vec2' | 'vec3' | 'vec4' | 'vec2d' | 'vec3d' | 'vec4d'
  | 'quat' | 'plane' | 'matrixd'
  | 'enum' | 'object' | 'list' | 'map' | 'sphere' | 'image' | 'uservalues' | 'colorarray';

export interface OsgbPropertySpec {
  name: string;
  type: OsgbPropertyType;
  /** list 的元素类型（缺省 float）。 */
  of?: OsgbPropertyType;
  /** map 的键 / 值类型；list 嵌套 list 时 `of: 'list'` + `value` 为内层元素类型。 */
  key?: OsgbPropertyType;
  value?: OsgbPropertyType;
}

export interface OsgbClassSchema {
  /** 完整类名（如 "osg::PagedLOD"）。 */
  className: string;
  /** 基类完整类名（属性按「基类在前」顺序序列化）。 */
  base?: string;
  properties: OsgbPropertySpec[];
}

interface ResolvedProperty extends OsgbPropertySpec {
  adapter: Adapter;
}

interface ResolvedSchema {
  className: string;
  base: string | null;
  byName: Map<string, ResolvedProperty>;
}

const REGISTRY = new Map<string, ResolvedSchema>();
const RAW_SCHEMAS = new Map<string, OsgbClassSchema>();

// ── 流 ───────────────────────────────────────────────────────────────────────

class Reader {
  private _pos = 0;
  private readonly _view: DataView;
  /** 整个文件共享的回引缓存（UniqueID → 对象）。 */
  readonly ctx = new ReadContext();

  constructor(buffer: ArrayBuffer, private readonly _littleEndian: boolean) {
    this._view = new DataView(buffer);
  }

  get position(): number { return this._pos; }
  get remaining(): number { return this._view.byteLength - this._pos; }

  private _need(bytes: number, what: string): void {
    if (this._pos + bytes > this._view.byteLength) {
      throw new OsgbError(
        `OsgbBinary: 缓冲截断——读取 ${what} 需要 ${bytes} 字节，偏移 ${this._pos} 处仅剩 ${this.remaining} 字节`
      );
    }
  }

  u8(): number { this._need(1, 'u8'); return this._view.getUint8(this._pos++); }
  i8(): number { this._need(1, 'char'); return this._view.getInt8(this._pos++); }
  bool(): boolean { return this.u8() !== 0; }
  u16(): number { this._need(2, 'ushort'); const v = this._view.getUint16(this._pos, this._littleEndian); this._pos += 2; return v; }
  i16(): number { this._need(2, 'short'); const v = this._view.getInt16(this._pos, this._littleEndian); this._pos += 2; return v; }
  u32(): number { this._need(4, 'uint'); const v = this._view.getUint32(this._pos, this._littleEndian); this._pos += 4; return v; }
  i32(): number { this._need(4, 'int'); const v = this._view.getInt32(this._pos, this._littleEndian); this._pos += 4; return v; }
  f32(): number { this._need(4, 'float'); const v = this._view.getFloat32(this._pos, this._littleEndian); this._pos += 4; return v; }
  f64(): number { this._need(8, 'double'); const v = this._view.getFloat64(this._pos, this._littleEndian); this._pos += 8; return v; }
  i64(): number { this._need(8, 'longlong'); const v = this._view.getBigInt64(this._pos, this._littleEndian); this._pos += 8; return Number(v); }

  /** 不推进地窥视 u32。 */
  peekU32(): number {
    this._need(4, 'uint');
    return this._view.getUint32(this._pos, this._littleEndian);
  }

  mark(expected: number, what: string): void {
    const at = this._pos;
    const actual = this.u32();
    if (actual !== expected) {
      throw new OsgbError(
        `OsgbBinary: 标记错误（${what}）——偏移 ${at} 处期望 0x${hex(expected)}，实得 0x${hex(actual)}`
      );
    }
  }

  bytes(count: number, what: string): Uint8Array<ArrayBuffer> {
    if (count < 0) throw new OsgbError(`OsgbBinary: 负长度（${what}）`);
    this._need(count, what);
    const out = new Uint8Array(count);
    out.set(new Uint8Array(this._view.buffer, this._view.byteOffset + this._pos, count));
    this._pos += count;
    return out;
  }

  /** writeWrappedString：长度 + UTF-8 + '\0' 补齐到 4。 */
  string(): string {
    const length = this.u32();
    if (length > MAX_STRING_BYTES) {
      throw new OsgbError(`OsgbBinary: 字符串长度 ${length} 超上限（疑似损坏）`);
    }
    const raw = this.bytes(length, 'string');
    this.skipPadding(length);
    return getTextDecoder().decode(raw);
  }

  /** 长度为 `length` 的字节块之后的 '\0' 补齐。 */
  skipPadding(length: number): void {
    const pad = (BYTE_ALIGNMENT - (length % BYTE_ALIGNMENT)) % BYTE_ALIGNMENT;
    if (pad > 0) this.bytes(pad, 'padding');
  }
}

class Writer {
  private _buffer: ArrayBuffer;
  private _view: DataView;
  private _pos = 0;
  /** 整个文件共享的 id 分配表（对象 → UniqueID）。 */
  readonly ctx = new WriteContext();

  constructor(private readonly _littleEndian: boolean) {
    this._buffer = new ArrayBuffer(1 << 16);
    this._view = new DataView(this._buffer);
  }

  private _ensure(bytes: number): void {
    if (this._pos + bytes <= this._buffer.byteLength) return;
    let next = this._buffer.byteLength;
    while (next < this._pos + bytes) next *= 2;
    const grown = new ArrayBuffer(next);
    new Uint8Array(grown).set(new Uint8Array(this._buffer, 0, this._pos));
    this._buffer = grown;
    this._view = new DataView(grown);
  }

  u8(v: number): void { this._ensure(1); this._view.setUint8(this._pos, v & 0xff); this._pos += 1; }
  i8(v: number): void { this._ensure(1); this._view.setInt8(this._pos, v); this._pos += 1; }
  bool(v: boolean): void { this.u8(v ? 1 : 0); }
  u16(v: number): void { this._ensure(2); this._view.setUint16(this._pos, v, this._littleEndian); this._pos += 2; }
  i16(v: number): void { this._ensure(2); this._view.setInt16(this._pos, v, this._littleEndian); this._pos += 2; }
  u32(v: number): void { this._ensure(4); this._view.setUint32(this._pos, v >>> 0, this._littleEndian); this._pos += 4; }
  i32(v: number): void { this._ensure(4); this._view.setInt32(this._pos, v, this._littleEndian); this._pos += 4; }
  f32(v: number): void { this._ensure(4); this._view.setFloat32(this._pos, v, this._littleEndian); this._pos += 4; }
  f64(v: number): void { this._ensure(8); this._view.setFloat64(this._pos, v, this._littleEndian); this._pos += 8; }
  i64(v: number): void { this._ensure(8); this._view.setBigInt64(this._pos, BigInt(Math.trunc(v)), this._littleEndian); this._pos += 8; }

  bytes(data: Uint8Array): void {
    this._ensure(data.byteLength);
    new Uint8Array(this._buffer, this._pos, data.byteLength).set(data);
    this._pos += data.byteLength;
  }

  /** 写入字节块并补 '\0' 到 4 的倍数。 */
  bytesAligned(data: Uint8Array): void {
    this.bytes(data);
    const pad = (BYTE_ALIGNMENT - (data.byteLength % BYTE_ALIGNMENT)) % BYTE_ALIGNMENT;
    if (pad > 0) this.bytes(new Uint8Array(pad));
  }

  string(value: string): void {
    const raw = getTextEncoder().encode(value);
    this.u32(raw.byteLength);
    this.bytesAligned(raw);
  }

  toUint8Array(): Uint8Array {
    return new Uint8Array(this._buffer, 0, this._pos).slice();
  }
}

// ── 类型适配器 ───────────────────────────────────────────────────────────────

interface Adapter {
  read(r: Reader, path: string): OsgbValue;
  write(w: Writer, v: OsgbValue, path: string): void;
}

function hex(n: number): string {
  return (n >>> 0).toString(16).padStart(8, '0');
}

function typeError(path: string, expected: string, actual: unknown): OsgbError {
  let kind: string;
  if (actual === null) kind = 'null';
  else if (typeof actual === 'object') kind = actual.constructor.name;
  else kind = typeof actual;
  return new OsgbError(`OsgbBinary: 属性 ${path} 期望 ${expected}，实得 ${kind}`);
}

function num(path: string, expected: string, v: OsgbValue): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) throw typeError(path, expected, v);
  return v;
}

function tuple(path: string, expected: string, v: OsgbValue, size: number): number[] {
  if (!Array.isArray(v) || v.length !== size) throw typeError(path, expected, v);
  for (const x of v as OsgbValue[]) {
    if (typeof x !== 'number' || !Number.isFinite(x)) throw typeError(path, expected, v);
  }
  return v as number[];
}

function readVec(r: Reader, size: number, width: 4 | 8): number[] {
  const out: number[] = [];
  for (let i = 0; i < size; i++) out.push(width === 8 ? r.f64() : r.f32());
  return out;
}

function writeVec(w: Writer, v: number[], width: 4 | 8): void {
  for (const x of v) {
    if (width === 8) w.f64(x); else w.f32(x);
  }
}

function isTypedArray(v: unknown): v is OsgbNumericArray {
  return ArrayBuffer.isView(v) && !(v instanceof DataView);
}

function isObject(v: OsgbValue): v is OsgbObject {
  return typeof v === 'object' && v !== null && !Array.isArray(v) && !ArrayBuffer.isView(v)
    && typeof (v as OsgbObject).className === 'string' && Array.isArray((v as OsgbObject).properties);
}

const SCALAR: Record<string, Adapter> = {
  bool: {
    read: (r) => r.bool(),
    write: (w, v, p) => { if (typeof v !== 'boolean') throw typeError(p, 'bool', v); w.bool(v); },
  },
  char: { read: (r) => r.i8(), write: (w, v, p) => w.i8(num(p, 'char', v)) },
  uchar: { read: (r) => r.u8(), write: (w, v, p) => w.u8(num(p, 'uchar', v)) },
  short: { read: (r) => r.i16(), write: (w, v, p) => w.i16(num(p, 'short', v)) },
  ushort: { read: (r) => r.u16(), write: (w, v, p) => w.u16(num(p, 'ushort', v)) },
  int: { read: (r) => r.i32(), write: (w, v, p) => w.i32(num(p, 'int', v)) },
  uint: { read: (r) => r.u32(), write: (w, v, p) => w.u32(num(p, 'uint', v)) },
  longlong: { read: (r) => r.i64(), write: (w, v, p) => w.i64(num(p, 'longlong', v)) },
  float: { read: (r) => r.f32(), write: (w, v, p) => w.f32(num(p, 'float', v)) },
  double: { read: (r) => r.f64(), write: (w, v, p) => w.f64(num(p, 'double', v)) },
  string: {
    read: (r) => r.string(),
    write: (w, v, p) => { if (typeof v !== 'string') throw typeError(p, 'string', v); w.string(v); },
  },
  vec2: { read: (r) => readVec(r, 2, 4) as OsgbVec2, write: (w, v, p) => writeVec(w, tuple(p, 'vec2', v, 2), 4) },
  vec3: { read: (r) => readVec(r, 3, 4) as OsgbVec3, write: (w, v, p) => writeVec(w, tuple(p, 'vec3', v, 3), 4) },
  vec4: { read: (r) => readVec(r, 4, 4) as OsgbVec4, write: (w, v, p) => writeVec(w, tuple(p, 'vec4', v, 4), 4) },
  vec2d: { read: (r) => readVec(r, 2, 8) as OsgbVec2, write: (w, v, p) => writeVec(w, tuple(p, 'vec2d', v, 2), 8) },
  vec3d: { read: (r) => readVec(r, 3, 8) as OsgbVec3, write: (w, v, p) => writeVec(w, tuple(p, 'vec3d', v, 3), 8) },
  vec4d: { read: (r) => readVec(r, 4, 8) as OsgbVec4, write: (w, v, p) => writeVec(w, tuple(p, 'vec4d', v, 4), 8) },
  quat: { read: (r) => readVec(r, 4, 8) as OsgbQuat, write: (w, v, p) => writeVec(w, tuple(p, 'quat', v, 4), 8) },
  plane: { read: (r) => readVec(r, 4, 8) as OsgbPlane, write: (w, v, p) => writeVec(w, tuple(p, 'plane', v, 4), 8) },
  enum: { read: (r) => r.i32(), write: (w, v, p) => w.i32(num(p, 'enum', v)) },
  matrixd: {
    read: (r, p) => {
      r.mark(OSGB_BEGIN_BRACKET, `${p} Matrix BEGIN_BRACKET`);
      const out = new Float64Array(16);
      for (let i = 0; i < 16; i++) out[i] = r.f64();
      r.mark(OSGB_END_BRACKET, `${p} Matrix END_BRACKET`);
      return out;
    },
    write: (w, v, p) => {
      if (!(v instanceof Float64Array) || v.length !== 16) throw typeError(p, 'matrixd(Float64Array[16])', v);
      w.u32(OSGB_BEGIN_BRACKET);
      for (const x of v) w.f64(x);
      w.u32(OSGB_END_BRACKET);
    },
  },
};

interface NumericListKind {
  ctor: new (n: number) => OsgbNumericArray;
  width: number;
  bytes: number;
  put: (arr: OsgbNumericArray, i: number, v: number) => void;
  get: (r: Reader) => number;
  set: (w: Writer, v: number) => void;
}

const NUMERIC_LIST: Record<string, NumericListKind> = {
  char: { ctor: Int8Array, width: 1, bytes: 1, put: (a, i, v) => { (a as Int8Array)[i] = v; }, get: (r) => r.i8(), set: (w, v) => w.i8(v) },
  uchar: { ctor: Uint8Array, width: 1, bytes: 1, put: (a, i, v) => { (a as Uint8Array)[i] = v; }, get: (r) => r.u8(), set: (w, v) => w.u8(v) },
  short: { ctor: Int16Array, width: 1, bytes: 2, put: (a, i, v) => { (a as Int16Array)[i] = v; }, get: (r) => r.i16(), set: (w, v) => w.i16(v) },
  ushort: { ctor: Uint16Array, width: 1, bytes: 2, put: (a, i, v) => { (a as Uint16Array)[i] = v; }, get: (r) => r.u16(), set: (w, v) => w.u16(v) },
  int: { ctor: Int32Array, width: 1, bytes: 4, put: (a, i, v) => { (a as Int32Array)[i] = v; }, get: (r) => r.i32(), set: (w, v) => w.i32(v) },
  uint: { ctor: Uint32Array, width: 1, bytes: 4, put: (a, i, v) => { (a as Uint32Array)[i] = v; }, get: (r) => r.u32(), set: (w, v) => w.u32(v) },
  float: { ctor: Float32Array, width: 1, bytes: 4, put: (a, i, v) => { (a as Float32Array)[i] = v; }, get: (r) => r.f32(), set: (w, v) => w.f32(v) },
  double: { ctor: Float64Array, width: 1, bytes: 8, put: (a, i, v) => { (a as Float64Array)[i] = v; }, get: (r) => r.f64(), set: (w, v) => w.f64(v) },
  vec2: { ctor: Float32Array, width: 2, bytes: 8, put: (a, i, v) => { (a as Float32Array)[i] = v; }, get: (r) => r.f32(), set: (w, v) => w.f32(v) },
  vec3: { ctor: Float32Array, width: 3, bytes: 12, put: (a, i, v) => { (a as Float32Array)[i] = v; }, get: (r) => r.f32(), set: (w, v) => w.f32(v) },
  vec4: { ctor: Float32Array, width: 4, bytes: 16, put: (a, i, v) => { (a as Float32Array)[i] = v; }, get: (r) => r.f32(), set: (w, v) => w.f32(v) },
  vec2d: { ctor: Float64Array, width: 2, bytes: 16, put: (a, i, v) => { (a as Float64Array)[i] = v; }, get: (r) => r.f64(), set: (w, v) => w.f64(v) },
  vec3d: { ctor: Float64Array, width: 3, bytes: 24, put: (a, i, v) => { (a as Float64Array)[i] = v; }, get: (r) => r.f64(), set: (w, v) => w.f64(v) },
  vec4d: { ctor: Float64Array, width: 4, bytes: 32, put: (a, i, v) => { (a as Float64Array)[i] = v; }, get: (r) => r.f64(), set: (w, v) => w.f64(v) },
  quat: { ctor: Float64Array, width: 4, bytes: 32, put: (a, i, v) => { (a as Float64Array)[i] = v; }, get: (r) => r.f64(), set: (w, v) => w.f64(v) },
  plane: { ctor: Float64Array, width: 4, bytes: 32, put: (a, i, v) => { (a as Float64Array)[i] = v; }, get: (r) => r.f64(), set: (w, v) => w.f64(v) },
};

/** 把用户给的值归一成目标元素类型的扁平类型化数组。 */
function toNumericArray(path: string, kind: NumericListKind, v: OsgbValue): OsgbNumericArray {
  const ctor = kind.ctor;
  if (isTypedArray(v)) {
    if (v.length % kind.width !== 0) throw typeError(path, `扁平数组（长度为 ${kind.width} 的倍数）`, v);
    const out = new ctor(v.length);
    for (let i = 0; i < v.length; i++) kind.put(out, i, v[i]);
    return out;
  }
  if (!Array.isArray(v)) throw typeError(path, '数值数组', v);
  if (kind.width === 1) {
    const out = new ctor(v.length);
    for (let i = 0; i < v.length; i++) kind.put(out, i, num(`${path}[${i}]`, 'number', v[i] as OsgbValue));
    return out;
  }
  const out = new ctor(v.length * kind.width);
  for (let i = 0; i < v.length; i++) {
    const elem = tuple(`${path}[${i}]`, `vec${kind.width}`, v[i] as OsgbValue, kind.width);
    for (let k = 0; k < kind.width; k++) kind.put(out, i * kind.width + k, elem[k]);
  }
  return out;
}

function createAdapter(spec: OsgbPropertySpec): Adapter {
  if (spec.type === 'list') {
    const of = spec.of ?? 'float';
    const numeric = NUMERIC_LIST[of];
    const element = numeric ? null : createAdapter({ name: spec.name, type: of, of: spec.value, key: spec.key, value: spec.value });
    return {
      read: (r, p) => {
        const count = r.u32();
        r.mark(OSGB_BEGIN_BRACKET, `${p} BEGIN_BRACKET`);
        const minBytes = numeric ? numeric.bytes : 4;
        if (count * minBytes > r.remaining) {
          throw new OsgbError(`OsgbBinary: 列表 ${p} 声明 ${count} 元素 × ${minBytes} 字节超出剩余缓冲`);
        }
        if (numeric) {
          const arr = new numeric.ctor(count * numeric.width);
          for (let i = 0; i < arr.length; i++) numeric.put(arr, i, numeric.get(r));
          r.mark(OSGB_END_BRACKET, `${p} END_BRACKET`);
          return arr;
        }
        const out: OsgbValue[] = [];
        for (let i = 0; i < count; i++) out.push((element as Adapter).read(r, `${p}[${i}]`));
        r.mark(OSGB_END_BRACKET, `${p} END_BRACKET`);
        return out;
      },
      write: (w, v, p) => {
        if (numeric) {
          // 缺省数组（OSGB 不写 NormalArray/ColorArray 等）按 0 元素写出；读回为空数组
          const arr = v === null || v === undefined ? new numeric.ctor(0) : toNumericArray(p, numeric, v);
          w.u32(arr.length / numeric.width);
          w.u32(OSGB_BEGIN_BRACKET);
          for (let i = 0; i < arr.length; i++) numeric.set(w, arr[i]);
          w.u32(OSGB_END_BRACKET);
          return;
        }
        if (!Array.isArray(v) || ArrayBuffer.isView(v)) throw typeError(p, `list<${of}>`, v);
        w.u32(v.length);
        w.u32(OSGB_BEGIN_BRACKET);
        for (let i = 0; i < v.length; i++) (element as Adapter).write(w, v[i] as OsgbValue, `${p}[${i}]`);
        w.u32(OSGB_END_BRACKET);
      },
    };
  }

  if (spec.type === 'map') {
    const keyAdapter = createAdapter({ name: spec.name, type: spec.key ?? 'uint' });
    const valueAdapter = createAdapter({ name: spec.name, type: spec.value ?? 'object' });
    return {
      read: (r, p) => {
        const count = r.u32();
        r.mark(OSGB_BEGIN_BRACKET, `${p} BEGIN_BRACKET`);
        if (count * 4 > r.remaining) {
          throw new OsgbError(`OsgbBinary: 映射表 ${p} 声明 ${count} 项超出剩余缓冲`);
        }
        const out: OsgbValue[] = [];
        for (let i = 0; i < count; i++) {
          out.push(keyAdapter.read(r, `${p}.key[${i}]`));
          out.push(valueAdapter.read(r, `${p}[${i}]`));
        }
        r.mark(OSGB_END_BRACKET, `${p} END_BRACKET`);
        return out;
      },
      write: (w, v, p) => {
        if (!Array.isArray(v) || ArrayBuffer.isView(v) || v.length % 2 !== 0) throw typeError(p, 'map（扁平 [k0,v0,k1,v1…]）', v);
        w.u32(v.length / 2);
        w.u32(OSGB_BEGIN_BRACKET);
        for (let i = 0; i < v.length; i += 2) {
          keyAdapter.write(w, v[i] as OsgbValue, `${p}.key[${i / 2}]`);
          valueAdapter.write(w, v[i + 1] as OsgbValue, `${p}[${i / 2}]`);
        }
        w.u32(OSGB_END_BRACKET);
      },
    };
  }

  if (spec.type === 'object') {
    return {
      read: (r, p) => {
        const present = r.u32();
        if (present === 0) return null;
        if (present !== 1) throw new OsgbError(`OsgbBinary: 属性 ${p} 的对象存在标记非法（${present}，期望 0/1）`);
        return readObject(r, p);
      },
      write: (w, v, p) => {
        if (v === null || v === undefined) { w.u32(0); return; }
        if (!isObject(v)) throw typeError(p, 'OsgbObject | null', v);
        w.u32(1);
        writeObject(w, v, p);
      },
    };
  }

  if (spec.type === 'sphere') {
    return {
      read: (r) => {
        if (r.u32() === 0) return null;
        const center = readVec(r, 3, 8) as OsgbVec3;
        const sphere: OsgbSphere = { center, radius: r.f64() };
        return sphere;
      },
      write: (w, v, p) => {
        if (v === null || v === undefined) { w.u32(0); return; }
        if (typeof v !== 'object' || Array.isArray(v) || !('center' in v) || !('radius' in v)) throw typeError(p, 'OsgbSphere | null', v);
        const sphere = v as unknown as OsgbSphere;
        w.u32(1);
        writeVec(w, tuple(`${p}.center`, 'vec3', sphere.center as OsgbValue, 3), 8);
        w.f64(num(`${p}.radius`, 'number', sphere.radius as OsgbValue));
      },
    };
  }

  if (spec.type === 'image') {
    return {
      read: (r, p) => {
        if (r.u32() === 0) return null;
        const width = r.u32();
        const height = r.u32();
        const depth = r.u32();
        const pixelFormat = r.i32();
        const dataType = r.i32();
        const packing = r.u32();
        const compressed = r.u32() !== 0;
        const blockWidth = compressed ? r.u32() : 0;
        const blockHeight = compressed ? r.u32() : 0;
        const dataSize = r.u32();
        if (dataSize > r.remaining) throw new OsgbError(`OsgbBinary: 图像 ${p} 数据 ${dataSize} 字节超出剩余缓冲`);
        const data = r.bytes(dataSize, `${p} data`);
        r.skipPadding(dataSize);
        const mipLevels = r.u32();
        const image: OsgbImageData = {
          width, height, depth, pixelFormat, dataType, packing,
          compressed, blockWidth, blockHeight, data, mipLevels,
        };
        return image;
      },
      write: (w, v, p) => {
        if (v === null || v === undefined) { w.u32(0); return; }
        if (typeof v !== 'object' || Array.isArray(v) || !('data' in v)) throw typeError(p, 'OsgbImageData | null', v);
        const img = v as unknown as OsgbImageData;
        if (!(img.data instanceof Uint8Array)) throw typeError(`${p}.data`, 'Uint8Array', img.data);
        // Reader 产出的字节数组恒为 ArrayBuffer 背书（非 SharedArrayBuffer）
        const data = img.data as Uint8Array<ArrayBuffer>;
        w.u32(1);
        w.u32(num(`${p}.width`, 'number', img.width as OsgbValue));
        w.u32(num(`${p}.height`, 'number', img.height as OsgbValue));
        w.u32(num(`${p}.depth`, 'number', img.depth as OsgbValue));
        w.i32(num(`${p}.pixelFormat`, 'number', img.pixelFormat as OsgbValue));
        w.i32(num(`${p}.dataType`, 'number', img.dataType as OsgbValue));
        w.u32(num(`${p}.packing`, 'number', img.packing as OsgbValue));
        w.u32(img.compressed ? 1 : 0);
        if (img.compressed) {
          w.u32(img.blockWidth);
          w.u32(img.blockHeight);
        }
        w.u32(data.byteLength);
        w.bytesAligned(data);
        w.u32(img.mipLevels);
      },
    };
  }

  if (spec.type === 'uservalues') {
    return {
      read: (r, p) => {
        const count = r.u32();
        r.mark(OSGB_BEGIN_BRACKET, `${p} BEGIN_BRACKET`);
        if (count * 8 > r.remaining) throw new OsgbError(`OsgbBinary: 列表 ${p} 声明 ${count} 项超出剩余缓冲`);
        const out: OsgbUserValue[] = [];
        for (let i = 0; i < count; i++) {
          const name = r.string();
          const present = r.u32();
          if (present !== 0 && present !== 1) throw new OsgbError(`OsgbBinary: ${p}[${i}] 对象存在标记非法（${present}）`);
          out.push({ name, value: present === 1 ? readObject(r, `${p}[${i}]`) : null });
        }
        r.mark(OSGB_END_BRACKET, `${p} END_BRACKET`);
        return out;
      },
      write: (w, v, p) => {
        if (!Array.isArray(v) || ArrayBuffer.isView(v)) throw typeError(p, 'OsgbUserValue[]', v);
        w.u32(v.length);
        w.u32(OSGB_BEGIN_BRACKET);
        for (let i = 0; i < v.length; i++) {
          const entry = v[i] as OsgbUserValue;
          if (typeof entry !== 'object' || entry === null || typeof entry.name !== 'string') throw typeError(`${p}[${i}]`, 'OsgbUserValue', entry as unknown as OsgbValue);
          w.string(entry.name);
          if (entry.value === null) { w.u32(0); continue; }
          w.u32(1);
          writeObject(w, entry.value, `${p}[${i}]`);
        }
        w.u32(OSGB_END_BRACKET);
      },
    };
  }

  if (spec.type === 'colorarray') {
    // 颜色数组（osg::Vec4Array / osg::Vec4ubArray）：u32 componentType(0 = float32×4, 1 = uint8×4)
    // + u32 count + BEGIN_BRACKET + 元素 + END_BRACKET
    return {
      read: (r, p) => {
        const componentType = r.u32();
        const count = r.u32();
        r.mark(OSGB_BEGIN_BRACKET, `${p} BEGIN_BRACKET`);
        if (componentType === 0) {
          if (count * 16 > r.remaining) throw new OsgbError(`OsgbBinary: 数组 ${p} 声明 ${count} 元素超出剩余缓冲`);
          const arr = new Float32Array(count * 4);
          for (let i = 0; i < arr.length; i++) arr[i] = r.f32();
          r.mark(OSGB_END_BRACKET, `${p} END_BRACKET`);
          return arr;
        }
        if (componentType === 1) {
          if (count * 4 > r.remaining) throw new OsgbError(`OsgbBinary: 数组 ${p} 声明 ${count} 元素超出剩余缓冲`);
          const out = r.bytes(count * 4, `${p} data`);
          r.mark(OSGB_END_BRACKET, `${p} END_BRACKET`);
          return out;
        }
        throw new OsgbError(`OsgbBinary: 颜色数组 ${p} 的分量类型非法（${componentType}，期望 0=float32 / 1=uint8）`);
      },
      write: (w, v, p) => {
        if (v === null || v === undefined) { w.u32(0); w.u32(0); w.u32(OSGB_BEGIN_BRACKET); w.u32(OSGB_END_BRACKET); return; }
        if (v instanceof Uint8Array) {
          if (v.length % 4 !== 0) throw typeError(p, 'Uint8Array（长度为 4 的倍数）', v);
          w.u32(1); w.u32(v.length / 4); w.u32(OSGB_BEGIN_BRACKET); w.bytes(v); w.u32(OSGB_END_BRACKET);
          return;
        }
        const arr = toNumericArray(p, NUMERIC_LIST.vec4, v);
        w.u32(0); w.u32(arr.length / 4); w.u32(OSGB_BEGIN_BRACKET);
        for (const x of arr) w.f32(x);
        w.u32(OSGB_END_BRACKET);
      },
    };
  }

  const scalar = SCALAR[spec.type];
  if (!scalar) throw new OsgbError(`OsgbBinary: 未知属性类型 ${String(spec.type)}`);
  return scalar;
}

// ── 对象读写（带 UniqueID 回引缓存）──────────────────────────────────────────

/** 读取侧缓存：已出现的 UniqueID → 对象。 */
class ReadContext {
  readonly objects = new Map<number, OsgbObject>();
}

/** 写出侧缓存：对象 → 已分配的 UniqueID。 */
class WriteContext {
  readonly ids = new Map<OsgbObject, number>();
  readonly used = new Set<number>();
  private _nextId = 1;

  /** 为 `obj` 分配（或沿用其自带的）id。 */
  allocate(obj: OsgbObject): number {
    const existing = this.ids.get(obj);
    if (existing !== undefined) return existing;
    const first = obj.properties[0];
    let id: number;
    if (first && first.name === OSGB_UNIQUE_ID && typeof first.value === 'number' && !this.used.has(first.value)) {
      id = first.value;
    } else {
      while (this.used.has(this._nextId)) this._nextId++;
      id = this._nextId++;
    }
    this.used.add(id);
    this.ids.set(obj, id);
    return id;
  }

  /** `obj` 之前是否已完整写出过（可回引）。 */
  wasWritten(obj: OsgbObject): number | undefined {
    return this.ids.get(obj);
  }
}

function readObject(r: Reader, path: string): OsgbObject {
  const ctx = r.ctx;
  // 对象头：useClassAlias 字节（本实现只写 0；读到 1 也不影响后续解析，忽略）
  r.u8();
  const className = r.string();
  const schema = REGISTRY.get(className);
  if (!schema) throw new OsgbError(`OsgbBinary: 未注册的类 "${className}"（属性 ${path}）——需先 registerOsgbClass`);

  const obj: OsgbObject = { className, properties: [] };
  let first = true;
  for (;;) {
    if (r.peekU32() === OSGB_MARK_END) {
      r.u32();
      break;
    }
    const name = r.string();
    const prop = schema.byName.get(name);
    if (!prop) {
      throw new OsgbError(`OsgbBinary: 类 ${className} 的属性 "${name}" 未在注册表中定义（属性 ${path}）`);
    }
    const value = prop.adapter.read(r, `${path}.${name}`);
    obj.properties.push({ name, value });
    if (first) {
      first = false;
      if (name === OSGB_UNIQUE_ID && typeof value === 'number') {
        const cached = ctx.objects.get(value);
        if (cached) {
          // 回引：写出器只写了 UniqueID + MARK_END，读完即返回缓存对象
          if (r.peekU32() !== OSGB_MARK_END) {
            throw new OsgbError(`OsgbBinary: 回引对象（${className}#${value}）后仍有属性，流可能已错位`);
          }
          r.u32();
          return cached;
        }
        ctx.objects.set(value, obj);
      }
    }
  }
  return obj;
}

function writeObject(w: Writer, obj: OsgbObject, path: string): void {
  const ctx = w.ctx;
  const schema = REGISTRY.get(obj.className);
  if (!schema) throw new OsgbError(`OsgbBinary: 未注册的类 "${obj.className}"（属性 ${path}）`);

  w.u8(0);
  w.string(obj.className);

  const written = ctx.wasWritten(obj);
  if (written !== undefined) {
    w.string(OSGB_UNIQUE_ID);
    w.u32(written);
    w.u32(OSGB_MARK_END);
    return;
  }
  const id = ctx.allocate(obj);
  w.string(OSGB_UNIQUE_ID);
  w.u32(id);

  for (const prop of obj.properties) {
    if (prop.name === OSGB_UNIQUE_ID) continue;
    const spec = schema.byName.get(prop.name);
    if (!spec) throw new OsgbError(`OsgbBinary: 类 ${obj.className} 的属性 "${prop.name}" 未在注册表中定义（属性 ${path}）`);
    w.string(prop.name);
    spec.adapter.write(w, prop.value, `${path}.${prop.name}`);
  }
  w.u32(OSGB_MARK_END);
}

// ── 注册 ─────────────────────────────────────────────────────────────────────

/**
 * 注册（或覆盖）一个类的属性 schema。属性沿基类链展开（基类在前、本类在后，
 * 同名以子类为准）；基类须已注册。可在运行期扩展以支持更多 OSG 类。
 */
export function registerOsgbClass(schema: OsgbClassSchema): void {
  if (!schema.className) throw new OsgbError('OsgbBinary: registerOsgbClass 缺少 className');
  RAW_SCHEMAS.set(schema.className, schema);
  const resolved: ResolvedSchema = {
    className: schema.className,
    base: schema.base ?? null,
    byName: new Map(),
  };
  REGISTRY.set(schema.className, resolved);

  const chain: OsgbClassSchema[] = [];
  const seen = new Set<string>();
  let cursor: OsgbClassSchema | undefined = schema;
  while (cursor) {
    if (seen.has(cursor.className)) throw new OsgbError(`OsgbBinary: 类 ${schema.className} 的基类链成环`);
    seen.add(cursor.className);
    chain.unshift(cursor);
    cursor = cursor.base ? RAW_SCHEMAS.get(cursor.base) : undefined;
  }
  for (const cls of chain) {
    for (const spec of cls.properties) {
      resolved.byName.set(spec.name, { ...spec, adapter: createAdapter(spec) });
    }
  }
}

/** 类是否已注册。 */
export function isOsgbClassRegistered(className: string): boolean {
  return REGISTRY.has(className);
}

/** `obj` 是否属于 `className` 或其派生类（沿 base 链判定）。 */
export function osgbIsA(obj: OsgbObject | null | undefined, className: string): boolean {
  if (!obj) return false;
  let cursor: string | undefined = obj.className;
  while (cursor) {
    if (cursor === className) return true;
    cursor = REGISTRY.get(cursor)?.base ?? undefined;
  }
  return false;
}

// ── 文件级读写 ───────────────────────────────────────────────────────────────

export interface WriteOsgbOptions {
  /** 字节序，默认 'little'。 */
  byteOrder?: 'little' | 'big';
}

/** 把根对象序列化成完整的 .osgb 文件字节。 */
export function writeOsgbObject(root: OsgbObject, options?: WriteOsgbOptions): Uint8Array {
  const littleEndian = (options?.byteOrder ?? 'little') !== 'big';
  const w = new Writer(littleEndian);
  // 头 16 字节：magic 固定大端
  w.u8((OSGB_MAGIC >>> 24) & 0xff);
  w.u8((OSGB_MAGIC >>> 16) & 0xff);
  w.u8((OSGB_MAGIC >>> 8) & 0xff);
  w.u8(OSGB_MAGIC & 0xff);
  w.u8(littleEndian ? 0 : 1);
  w.u8(0); w.u8(0); w.u8(0);
  w.u32(OSGB_STREAM_VERSION);
  w.u32(0); // FIELDS
  w.u32(OSGB_BEGIN_BRACKET);
  writeObject(w, root, 'root');
  w.u32(OSGB_END_BRACKET);
  return w.toUint8Array();
}

/** 从文件字节解析出根对象。文本变体 / 非法 magic / 截断均抛 OsgbError。 */
export function readOsgbObject(buffer: ArrayBuffer): OsgbObject {
  if (!(buffer instanceof ArrayBuffer)) throw new OsgbError('OsgbBinary: readOsgbObject 需要 ArrayBuffer');
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength < FILE_HEADER_BYTES) throw new OsgbError(detectTextOrTruncated(bytes));
  const magic = ((bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3]) >>> 0;
  if (magic !== OSGB_MAGIC) throw new OsgbError(detectTextOrTruncated(bytes));

  const byteOrderFlag = bytes[4];
  if (byteOrderFlag > 1) throw new OsgbError(`OsgbBinary: 字节序标志非法（${byteOrderFlag}，期望 0=小端 / 1=大端）`);
  const littleEndian = byteOrderFlag === 0;

  const r = new Reader(buffer, littleEndian);
  r.u32(); // magic
  r.u8();  // byteOrder
  r.u8(); r.u8(); r.u8(); // reserved
  r.u32(); // version（读取不校验）
  const fields = r.u32();
  if (fields & 0x1) r.string();
  if (fields & 0x2) r.u32();
  r.mark(OSGB_BEGIN_BRACKET, 'root BEGIN_BRACKET');
  const root = readObject(r, 'root');
  r.mark(OSGB_END_BRACKET, 'root END_BRACKET');
  return root;
}

/** 识别文本 `.osg` / `.osgt` 变体，否则按截断 / 非 OSGB 报错。 */
function detectTextOrTruncated(bytes: Uint8Array): string {
  const head = getTextDecoder().decode(bytes.subarray(0, Math.min(16, bytes.byteLength)));
  if (head.length > 0 && /^[\x20-\x7e\r\n\t«»]+$/.test(head)) {
    const shown = head.replace(/\s+/g, ' ').trim();
    return `OsgbBinary: 疑似文本 .osg / .osgt 变体（开头 "${shown}"），本读取器只解析二进制 .osgb——请用 osgconv 转为 .osgb`;
  }
  return `OsgbBinary: 不是 OSGB 文件（magic 应为 0x0DBDF7EE）或缓冲不足 ${FILE_HEADER_BYTES} 字节头`;
}

// ── osg::NodePath（节点对象列表；独立于文件头的 list<object> 编码）───────────

/** 读一个 osg::NodePath 编码片段。 */
export function readNodePath(buffer: ArrayBuffer): OsgbObject[] {
  const r = new Reader(buffer, true);
  const count = r.u32();
  r.mark(OSGB_BEGIN_BRACKET, 'NodePath BEGIN_BRACKET');
  if (count * 4 > r.remaining) throw new OsgbError(`OsgbBinary: NodePath 声明 ${count} 项超出剩余缓冲`);
  const out: OsgbObject[] = [];
  for (let i = 0; i < count; i++) {
    if (r.u32() !== 1) throw new OsgbError(`OsgbBinary: NodePath[${i}] 为空引用`);
    out.push(readObject(r, `NodePath[${i}]`));
  }
  r.mark(OSGB_END_BRACKET, 'NodePath END_BRACKET');
  return out;
}

/**
 * 写一个 osg::NodePath 编码片段（小端）。同一对象在路径中重复出现时第二次
 * 起按 UniqueID 回引写出。
 */
export function writeNodePath(path: OsgbObject[]): Uint8Array {
  const w = new Writer(true);
  w.u32(path.length);
  w.u32(OSGB_BEGIN_BRACKET);
  for (let i = 0; i < path.length; i++) {
    const node = path[i];
    if (node === undefined || node === null) throw new OsgbError(`OsgbBinary: NodePath[${i}] 为空`);
    w.u32(1);
    writeObject(w, node, `NodePath[${i}]`);
  }
  w.u32(OSGB_END_BRACKET);
  return w.toUint8Array();
}

// ── 内置类 schema（osg:: 场景图核心子集）───────────────────────────────────

const BUILTIN_SCHEMAS: OsgbClassSchema[] = [
  { className: 'osg::Object', properties: [
    { name: 'UniqueID', type: 'uint' },
    { name: 'Name', type: 'string' },
    { name: 'DataVariance', type: 'enum' },
    { name: 'UserDataContainer', type: 'object' },
  ] },
  { className: 'osg::UserDataContainer', base: 'osg::Object', properties: [{ name: 'Values', type: 'uservalues' }] },
  { className: 'osg::RefMatrixd', base: 'osg::Object', properties: [{ name: 'Matrix', type: 'matrixd' }] },
  { className: 'osg::UserObject', base: 'osg::Object', properties: [{ name: 'Value', type: 'string' }] },

  { className: 'osg::Node', base: 'osg::Object', properties: [
    { name: 'InitialBound', type: 'sphere' },
    { name: 'CullingActive', type: 'bool' },
    { name: 'NodeMask', type: 'uint' },
    { name: 'StateSet', type: 'object' },
    { name: 'Descriptions', type: 'list', of: 'string' },
  ] },
  { className: 'osg::Group', base: 'osg::Node', properties: [{ name: 'Children', type: 'list', of: 'object' }] },
  { className: 'osg::Transform', base: 'osg::Group', properties: [{ name: 'ReferenceFrame', type: 'enum' }] },
  { className: 'osg::MatrixTransform', base: 'osg::Transform', properties: [{ name: 'Matrix', type: 'matrixd' }] },
  { className: 'osg::LOD', base: 'osg::Group', properties: [
    { name: 'CenterMode', type: 'enum' },
    { name: 'Center', type: 'vec3d' },
    { name: 'Radius', type: 'double' },
    { name: 'RangeMode', type: 'enum' },
    { name: 'RangeList', type: 'list', of: 'vec2' },
  ] },
  { className: 'osg::PagedLOD', base: 'osg::LOD', properties: [
    { name: 'DatabasePath', type: 'string' },
    { name: 'FileNameList', type: 'list', of: 'string' },
    { name: 'NumChildrenThatCannotBeExpired', type: 'int' },
    { name: 'DisableExternalChildrenPaging', type: 'bool' },
  ] },
  { className: 'osg::Geode', base: 'osg::Group', properties: [{ name: 'Drawables', type: 'list', of: 'object' }] },

  { className: 'osg::Drawable', base: 'osg::Node', properties: [
    { name: 'VertexArray', type: 'list', of: 'vec3' },
    { name: 'NormalArray', type: 'list', of: 'vec3' },
    { name: 'ColorArray', type: 'colorarray' },
    { name: 'TexCoordArray', type: 'list', of: 'list', value: 'vec2' },
  ] },
  { className: 'osg::Geometry', base: 'osg::Drawable', properties: [{ name: 'PrimitiveSetList', type: 'list', of: 'object' }] },
  { className: 'osg::PrimitiveSet', base: 'osg::Object', properties: [{ name: 'DrawMode', type: 'enum' }] },
  { className: 'osg::DrawArrays', base: 'osg::PrimitiveSet', properties: [
    { name: 'First', type: 'int' }, { name: 'Count', type: 'int' },
  ] },
  { className: 'osg::DrawElementsUShort', base: 'osg::PrimitiveSet', properties: [{ name: 'Indices', type: 'list', of: 'ushort' }] },
  { className: 'osg::DrawElementsUInt', base: 'osg::PrimitiveSet', properties: [{ name: 'Indices', type: 'list', of: 'uint' }] },

  { className: 'osg::StateSet', base: 'osg::Object', properties: [
    { name: 'RenderingHint', type: 'int' },
    { name: 'ModeList', type: 'map', key: 'uint', value: 'uint' },
    { name: 'AttributeList', type: 'map', key: 'uint', value: 'object' },
    { name: 'TextureAttributeList', type: 'list', of: 'map', key: 'uint', value: 'object' },
  ] },
  { className: 'osg::StateAttribute', base: 'osg::Object', properties: [] },
  { className: 'osg::Material', base: 'osg::StateAttribute', properties: [
    { name: 'ColorMode', type: 'enum' },
    { name: 'Ambient', type: 'vec4' },
    { name: 'Diffuse', type: 'vec4' },
    { name: 'Specular', type: 'vec4' },
    { name: 'Emission', type: 'vec4' },
    { name: 'Shininess', type: 'float' },
  ] },
  { className: 'osg::Texture', base: 'osg::StateAttribute', properties: [
    { name: 'WrapS', type: 'int' },
    { name: 'WrapT', type: 'int' },
    { name: 'WrapR', type: 'int' },
    { name: 'MinFilter', type: 'int' },
    { name: 'MagFilter', type: 'int' },
    { name: 'InternalFormat', type: 'int' },
    { name: 'SourceFormat', type: 'int' },
    { name: 'SourceType', type: 'int' },
    { name: 'UnrefImageDataAfterApply', type: 'bool' },
  ] },
  { className: 'osg::Texture2D', base: 'osg::Texture', properties: [{ name: 'Image', type: 'object' }] },
  { className: 'osg::Image', base: 'osg::Object', properties: [
    { name: 'FileName', type: 'string' },
    { name: 'WriteHint', type: 'uint' },
    { name: 'ImageData', type: 'image' },
  ] },
];

for (const schema of BUILTIN_SCHEMAS) {
  registerOsgbClass(schema);
}
