/**
 * FeatureTable – pnts / i3dm 共用的特征表（Feature Table）与批次表（Batch Table）纯解析函数。
 *
 * 规范依据（3D Tiles 1.0，CesiumGS/3d-tiles `specification/TileFormats/{FeatureTable,BatchTable}/README.adoc`，
 * 2026-12-18 对照 main 分支核实）：
 * - 表 = JSON 头 + 可选二进制体（小端）。JSON 头用空格 0x20 补齐到 8 字节边界；二进制体起止也在 8 字节
 *   边界；二进制属性 byteOffset 须为分量大小的整数倍（本模块经 DataView 读，非对齐也能读，但会拷贝）。
 * - JSON 值两种写法：直接内嵌（全局语义，如 `"INSTANCES_LENGTH": 4`、`"RTC_CENTER": [x,y,z]`）或引用
 *   二进制体 `{"byteOffset": 24}`（`componentType` 覆盖仅规范对 BATCH_ID 开放）。逐点/逐实例语义按规范
 *   必须引用二进制体；本模块宽容接受内嵌数组（与 CesiumJS 一致）。
 * - 批次表：JSON 数组属性（长度 = batchLength，元素可为任意 JSON 含 null）或二进制属性
 *   `{byteOffset, componentType, type}`；componentType ∈ BYTE / UNSIGNED_BYTE / SHORT / UNSIGNED_SHORT /
 *   INT / UNSIGNED_INT / FLOAT / DOUBLE；type ∈ SCALAR / VEC2 / VEC3 / VEC4（规范无 STRING 二进制类型）。
 * - 与 `B3dmDecoder` 的关系：b3dm 旧函数用 glTF 数字分量码且吞错返回 null，原样保留（零回归）；
 *   本模块按规范用字符串分量名，越界 / 非法定义一律抛错（不吞）。
 */

/** 特征表 / 批次表 JSON 对象。 */
export type FeatureTableJson = Record<string, unknown>;

/** 批次表 / 特征表二进制分量类型名（规范字符串，非 glTF 数字码）。 */
export type ComponentTypeName =
  | 'BYTE'
  | 'UNSIGNED_BYTE'
  | 'SHORT'
  | 'UNSIGNED_SHORT'
  | 'INT'
  | 'UNSIGNED_INT'
  | 'FLOAT'
  | 'DOUBLE';

/** 分量类型 → 字节数（Batch Table spec「Sizes of component types」）。 */
export const COMPONENT_TYPE_BYTES: Readonly<Record<ComponentTypeName, number>> = {
  BYTE: 1,
  UNSIGNED_BYTE: 1,
  SHORT: 2,
  UNSIGNED_SHORT: 2,
  INT: 4,
  UNSIGNED_INT: 4,
  FLOAT: 4,
  DOUBLE: 8,
};

const COMPONENT_TYPE_NAMES = Object.keys(COMPONENT_TYPE_BYTES) as ComponentTypeName[];

/** 判断任意值是否为规范分量类型名。 */
export function isComponentTypeName(value: unknown): value is ComponentTypeName {
  return typeof value === 'string' && (COMPONENT_TYPE_NAMES as string[]).includes(value);
}

/** 各分量类型对应的定型数组。 */
export type NumericArray =
  | Int8Array
  | Uint8Array
  | Int16Array
  | Uint16Array
  | Int32Array
  | Uint32Array
  | Float32Array
  | Float64Array;

/** 展开后的批次表：属性名 → 每批次值数组（SCALAR 为 number，VECN 为 number[]，JSON 属性原样）。 */
export type ExpandedBatchTable = Record<string, unknown[]>;

/** 解码器入参：ArrayBuffer 或任意字节视图（子视图会先切片归一）。 */
export type InputBuffer = ArrayBuffer | ArrayBufferView;

/**
 * 把 ArrayBuffer / 视图归一成 ArrayBuffer：
 * 整段 ArrayBuffer 视图零拷贝直接复用底层 buffer，带 byteOffset 的子视图拷贝切片。
 */
export function toArrayBuffer(data: InputBuffer): ArrayBuffer {
  if (data instanceof ArrayBuffer) return data;
  const { buffer, byteOffset, byteLength } = data;
  if (byteOffset === 0 && byteLength === buffer.byteLength && buffer instanceof ArrayBuffer) {
    return buffer;
  }
  return buffer.slice(byteOffset, byteOffset + byteLength) as ArrayBuffer;
}

/**
 * 解析一段表 JSON（特征表或批次表）：去掉尾部 0x20 空格（规范填充）与 0x00 后 JSON.parse。
 * length === 0 → 空对象；越界或非法 JSON / 根不是对象 → 抛错。
 */
export function parseTableJson(
  buffer: ArrayBuffer,
  start: number,
  length: number,
  label: string
): FeatureTableJson {
  if (length === 0) return {};
  if (!Number.isInteger(start) || !Number.isInteger(length) || start < 0 || length < 0) {
    throw new Error(`${label}: JSON chunk start/length must be non-negative integers (got ${start}/${length})`);
  }
  if (start + length > buffer.byteLength) {
    throw new Error(`${label}: JSON chunk [${start}, ${start + length}) exceeds buffer size ${buffer.byteLength}`);
  }
  const raw = new Uint8Array(buffer, start, length);
  let end = raw.length;
  while (end > 0 && (raw[end - 1] === 0x20 || raw[end - 1] === 0x00)) end--;
  if (end === 0) return {};
  const text = new TextDecoder().decode(raw.subarray(0, end));
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new Error(`${label}: invalid JSON (${reason})`);
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`${label}: JSON root must be an object`);
  }
  return parsed as FeatureTableJson;
}

/** 切出二进制体 DataView（越界抛错；length === 0 → null）。 */
export function sliceTableBinary(
  buffer: ArrayBuffer,
  start: number,
  length: number,
  label: string
): DataView | null {
  if (length === 0) return null;
  if (!Number.isInteger(start) || !Number.isInteger(length) || start < 0 || length < 0) {
    throw new Error(`${label}: binary chunk start/length must be non-negative integers (got ${start}/${length})`);
  }
  if (start + length > buffer.byteLength) {
    throw new Error(`${label}: binary chunk [${start}, ${start + length}) exceeds buffer size ${buffer.byteLength}`);
  }
  return new DataView(buffer, start, length);
}

/** 校验 [byteOffset, byteOffset + byteLength) 落在二进制体内，否则抛错。 */
function checkBinaryRange(bin: DataView, byteOffset: number, byteLength: number, what: string): void {
  if (!Number.isSafeInteger(byteOffset) || byteOffset < 0 || !Number.isSafeInteger(byteLength) || byteLength < 0) {
    throw new Error(
      `FeatureTable: ${what} byteOffset/byteLength must be non-negative integers (got ${byteOffset}/${byteLength})`
    );
  }
  if (byteOffset + byteLength > bin.byteLength) {
    throw new Error(
      `FeatureTable: ${what} binary range [${byteOffset}, ${byteOffset + byteLength}) ` +
        `exceeds binary body size ${bin.byteLength}`
    );
  }
}

function readComponent(view: DataView, offset: number, componentType: ComponentTypeName): number {
  switch (componentType) {
    case 'BYTE': return view.getInt8(offset);
    case 'UNSIGNED_BYTE': return view.getUint8(offset);
    case 'SHORT': return view.getInt16(offset, true);
    case 'UNSIGNED_SHORT': return view.getUint16(offset, true);
    case 'INT': return view.getInt32(offset, true);
    case 'UNSIGNED_INT': return view.getUint32(offset, true);
    case 'FLOAT': return view.getFloat32(offset, true);
    default: return view.getFloat64(offset, true);
  }
}

function allocateArray(componentType: ComponentTypeName, length: number): NumericArray {
  switch (componentType) {
    case 'BYTE': return new Int8Array(length);
    case 'UNSIGNED_BYTE': return new Uint8Array(length);
    case 'SHORT': return new Int16Array(length);
    case 'UNSIGNED_SHORT': return new Uint16Array(length);
    case 'INT': return new Int32Array(length);
    case 'UNSIGNED_INT': return new Uint32Array(length);
    case 'FLOAT': return new Float32Array(length);
    default: return new Float64Array(length);
  }
}

/**
 * 从二进制体读 length 个分量成定型数组。已按分量大小对齐时返回零拷贝视图，
 * 否则（规范要求对齐，但视图起点可能不齐）逐值拷贝兜底。
 */
function createTypedArray(
  bin: DataView,
  byteOffset: number,
  componentType: ComponentTypeName,
  length: number
): NumericArray {
  const size = COMPONENT_TYPE_BYTES[componentType];
  const abs = bin.byteOffset + byteOffset;
  if (abs % size === 0) {
    switch (componentType) {
      case 'BYTE': return new Int8Array(bin.buffer, abs, length);
      case 'UNSIGNED_BYTE': return new Uint8Array(bin.buffer, abs, length);
      case 'SHORT': return new Int16Array(bin.buffer, abs, length);
      case 'UNSIGNED_SHORT': return new Uint16Array(bin.buffer, abs, length);
      case 'INT': return new Int32Array(bin.buffer, abs, length);
      case 'UNSIGNED_INT': return new Uint32Array(bin.buffer, abs, length);
      case 'FLOAT': return new Float32Array(bin.buffer, abs, length);
      default: return new Float64Array(bin.buffer, abs, length);
    }
  }
  const copy = allocateArray(componentType, length);
  for (let i = 0; i < length; i++) {
    copy[i] = readComponent(bin, byteOffset + i * size, componentType);
  }
  return copy;
}

function numericArrayFromJson(values: unknown[], componentType: ComponentTypeName, what: string): NumericArray {
  const out = allocateArray(componentType, values.length);
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`FeatureTable: ${what}[${i}] must be a finite number`);
    }
    out[i] = value;
  }
  return out;
}

/** 解析可选的 componentType 覆盖（仅部分语义允许；非法值抛错）。 */
function resolveComponentType(
  ref: Record<string, unknown>,
  fallback: ComponentTypeName,
  what: string
): ComponentTypeName {
  if (ref.componentType === undefined) return fallback;
  if (!isComponentTypeName(ref.componentType)) {
    throw new Error(`FeatureTable: ${what} has unknown componentType ${JSON.stringify(ref.componentType)}`);
  }
  return ref.componentType;
}

/**
 * 读逐 feature（逐点 / 逐实例）属性数组。
 *
 * - `json[name]` 缺失 → undefined；
 * - 内嵌数组 → 校验长度 = count × componentCount 后转定型数组（规范要求逐 feature 语义走二进制，宽容路径）；
 * - `{byteOffset, componentType?}` → 从二进制体读 count × componentCount 个分量；越界 / 缺 byteOffset 抛错。
 *
 * @param componentType  默认分量类型（语义隐式类型，如 POSITION=FLOAT、BATCH_ID=UNSIGNED_SHORT）
 * @param componentCount 每 feature 分量数（如 POSITION=3、BATCH_ID=1）
 * @param count          特征数（POINTS_LENGTH / INSTANCES_LENGTH）
 */
export function getPropertyArray(
  json: FeatureTableJson,
  bin: DataView | null,
  name: string,
  componentType: ComponentTypeName,
  componentCount: number,
  count: number
): NumericArray | undefined {
  const entry = json[name];
  if (entry === undefined || entry === null) return undefined;
  const what = `"${name}"`;
  if (Array.isArray(entry)) {
    if (entry.length !== count * componentCount) {
      throw new Error(
        `FeatureTable: ${what} inline array has ${entry.length} entries, expected ${count * componentCount}`
      );
    }
    return numericArrayFromJson(entry, componentType, what);
  }
  if (typeof entry !== 'object') {
    throw new Error(`FeatureTable: ${what} must be an array or a binary reference object`);
  }
  const ref = entry as Record<string, unknown>;
  const byteOffset = ref.byteOffset;
  if (typeof byteOffset !== 'number') {
    throw new Error(`FeatureTable: ${what} binary reference is missing byteOffset`);
  }
  const resolvedType = resolveComponentType(ref, componentType, what);
  if (bin === null) {
    throw new Error(`FeatureTable: ${what} references the binary body, but the binary body is empty`);
  }
  const total = count * componentCount;
  checkBinaryRange(bin, byteOffset, total * COMPONENT_TYPE_BYTES[resolvedType], what);
  return createTypedArray(bin, byteOffset, resolvedType, total);
}

/**
 * 读全局属性：内嵌数字 → number；内嵌数组或二进制引用 → number[]；缺失 → undefined。
 * 二进制引用按 (componentType, componentCount) 读（默认 UNSIGNED_INT × 1）。
 */
export function getGlobalProperty(
  json: FeatureTableJson,
  bin: DataView | null,
  name: string,
  componentType: ComponentTypeName = 'UNSIGNED_INT',
  componentCount = 1
): number | number[] | undefined {
  const entry = json[name];
  if (entry === undefined || entry === null) return undefined;
  const what = `global "${name}"`;
  if (typeof entry === 'number') {
    if (componentCount !== 1) {
      throw new Error(`FeatureTable: ${what} must be a ${componentCount}-component vector`);
    }
    if (!Number.isFinite(entry)) {
      throw new Error(`FeatureTable: ${what} must be a finite number`);
    }
    return entry;
  }
  if (Array.isArray(entry)) {
    if (entry.length !== componentCount) {
      throw new Error(`FeatureTable: ${what} has ${entry.length} components, expected ${componentCount}`);
    }
    const values = numericArrayFromJson(entry, componentType, what);
    return Array.from(values, (v) => v);
  }
  if (typeof entry === 'object') {
    const ref = entry as Record<string, unknown>;
    const byteOffset = ref.byteOffset;
    if (typeof byteOffset !== 'number') {
      throw new Error(`FeatureTable: ${what} binary reference is missing byteOffset`);
    }
    if (bin === null) {
      throw new Error(`FeatureTable: ${what} references the binary body, but the binary body is empty`);
    }
    checkBinaryRange(bin, byteOffset, componentCount * COMPONENT_TYPE_BYTES[componentType], what);
    const values = createTypedArray(bin, byteOffset, componentType, componentCount);
    return Array.from(values, (v) => v);
  }
  throw new Error(`FeatureTable: ${what} has unsupported value type ${typeof entry}`);
}

/** 读全局整数（uint32；内嵌数字或二进制引用）；缺失 → undefined；非整数抛错。 */
export function getGlobalNumber(
  json: FeatureTableJson,
  bin: DataView | null,
  name: string
): number | undefined {
  const value = getGlobalProperty(json, bin, name, 'UNSIGNED_INT', 1);
  if (value === undefined) return undefined;
  const num = typeof value === 'number' ? value : value[0];
  if (!Number.isInteger(num) || num < 0) {
    throw new Error(`FeatureTable: global "${name}" must be a non-negative integer (got ${num})`);
  }
  return num;
}

/** 读全局 float32[3]（内嵌数组或二进制引用）；缺失 → undefined。 */
export function getGlobalVec3(
  json: FeatureTableJson,
  bin: DataView | null,
  name: string
): [number, number, number] | undefined {
  const value = getGlobalProperty(json, bin, name, 'FLOAT', 3);
  if (value === undefined) return undefined;
  if (typeof value === 'number') {
    throw new Error(`FeatureTable: global "${name}" must be a 3-component vector`);
  }
  return [value[0], value[1], value[2]];
}

const TYPE_COMPONENTS: Readonly<Record<string, number>> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
};

/** 读批次表二进制列：batchCount 个值（SCALAR→number，VECN→number[]）；非法定义 / 越界抛错。 */
function readBinaryBatchColumn(
  name: string,
  def: Record<string, unknown>,
  bin: DataView | null,
  batchCount: number
): unknown[] {
  const what = `batch table property "${name}"`;
  const byteOffset = def.byteOffset;
  if (typeof byteOffset !== 'number') {
    throw new Error(`FeatureTable: ${what} is neither an array nor a binary reference (missing byteOffset)`);
  }
  const componentType = def.componentType;
  if (!isComponentTypeName(componentType)) {
    throw new Error(`FeatureTable: ${what} has invalid componentType ${JSON.stringify(componentType)}`);
  }
  const type = def.type;
  if (typeof type !== 'string' || !(type in TYPE_COMPONENTS)) {
    throw new Error(`FeatureTable: ${what} has invalid type ${JSON.stringify(type)}`);
  }
  if (bin === null) {
    throw new Error(`FeatureTable: ${what} requires the batch table binary body`);
  }
  const components = TYPE_COMPONENTS[type];
  const total = batchCount * components;
  checkBinaryRange(bin, byteOffset, total * COMPONENT_TYPE_BYTES[componentType], what);
  const data = createTypedArray(bin, byteOffset, componentType, total);
  const out: unknown[] = new Array(batchCount);
  if (components === 1) {
    for (let i = 0; i < batchCount; i++) out[i] = data[i];
    return out;
  }
  for (let i = 0; i < batchCount; i++) {
    const vec: number[] = new Array(components);
    for (let c = 0; c < components; c++) vec[c] = data[i * components + c];
    out[i] = vec;
  }
  return out;
}

/**
 * 展开批次表（Batch Table spec）：
 *
 * - `json` 为 null 或 `batchCount <= 0` → null；
 * - JSON 数组属性（元素可为任意 JSON，含 null / 对象 / 嵌套数组）→ 复制数组；
 * - 二进制属性 `{byteOffset, componentType, type}` → 读 batchCount 个值（SCALAR→number、VECN→number[]）；
 * - `extensions` / `extras` 不是属性，跳过；
 * - JSON 数组属性长度必须等于 batchCount（规范：「The length of each array is equal to batchLength」），
 *   否则按 batchId 取值会越界得到 undefined → 抛错；
 * - 其余非法定义（缺 componentType/type、未知名字、二进制越界）一律抛错。
 *
 * @param batchCount 特征数：pnts 有 BATCH_ID 时 = BATCH_LENGTH、否则 = POINTS_LENGTH；
 *                   i3dm = INSTANCES_LENGTH（若给了非标准 BATCH_LENGTH 则以它为准）
 */
export function parseBatchTable(
  json: FeatureTableJson | null,
  bin: DataView | null,
  batchCount: number
): ExpandedBatchTable | null {
  if (json === null) return null;
  if (!Number.isInteger(batchCount) || batchCount < 0) {
    throw new Error(`FeatureTable: batchCount must be a non-negative integer (got ${batchCount})`);
  }
  if (batchCount === 0) return null;
  const table: ExpandedBatchTable = {};
  for (const [name, value] of Object.entries(json)) {
    if (name === 'extensions' || name === 'extras') continue;
    if (Array.isArray(value)) {
      if (value.length !== batchCount) {
        throw new Error(
          `FeatureTable: batch table property "${name}" has ${value.length} entries, expected batchCount ${batchCount}`
        );
      }
      table[name] = value.slice();
      continue;
    }
    if (value !== null && typeof value === 'object') {
      table[name] = readBinaryBatchColumn(name, value as Record<string, unknown>, bin, batchCount);
      continue;
    }
    throw new Error(`FeatureTable: batch table property "${name}" must be an array or a binary reference`);
  }
  return table;
}

/**
 * 校验表 JSON 的 `extensionsRequired`：含 `supported` 之外的扩展名 → 抛错并列出（防静默画错）。
 * `extensionsUsed` 不校验（规范语义：用到但非必需，可忽略）。
 */
export function checkExtensionsRequired(
  json: FeatureTableJson,
  supported: readonly string[],
  label: string
): void {
  const required = json.extensionsRequired;
  if (required === undefined) return;
  if (!Array.isArray(required) || required.some((item) => typeof item !== 'string')) {
    throw new Error(`${label}: extensionsRequired must be an array of strings`);
  }
  const unsupported = (required as string[]).filter((name) => !supported.includes(name));
  if (unsupported.length > 0) {
    throw new Error(`${label}: unsupported required extension(s): ${unsupported.join(', ')}`);
  }
}

/**
 * 解码 oct 编码单位向量（*_OCT16P 用 rangeMax 255，*_OCT32P 用 65535）。
 * 算法同 CesiumJS `AttributeCompression.octDecodeInRange`：
 * 分量先映射到 [-1, 1]，z = 1 − |x| − |y|；z < 0 时折叠 x = (1 − |y|)·sign(x)、y = (1 − |x|)·sign(y)；最后归一化。
 */
export function decodeOctNormal(x: number, y: number, rangeMax: number): [number, number, number] {
  if (!(rangeMax > 0)) {
    throw new Error(`FeatureTable: oct normal rangeMax must be positive (got ${rangeMax})`);
  }
  let nx = (x / rangeMax) * 2 - 1;
  let ny = (y / rangeMax) * 2 - 1;
  const nz = 1 - (Math.abs(nx) + Math.abs(ny));
  if (nz < 0) {
    const oldX = nx;
    const oldY = ny;
    nx = (1 - Math.abs(oldY)) * (oldX >= 0 ? 1 : -1);
    ny = (1 - Math.abs(oldX)) * (oldY >= 0 ? 1 : -1);
  }
  const length = Math.hypot(nx, ny, nz) || 1;
  return [nx / length, ny / length, nz / length];
}

/**
 * 校验所有 batchId 都落在 `[0, batchLength)` 内。
 * 规范：batchId 用于索引长度为 batchLength 的批次表；越界 id 会让拾取串到相邻 feature / 得到 undefined，
 * 所以按严格错误处理抛错（label 形如 'PntsDecoder' / 'I3dmDecoder'）。
 */
export function checkBatchIdRange(ids: ArrayLike<number>, batchLength: number, label: string): void {
  let max = -1;
  for (let i = 0; i < ids.length; i++) {
    const value = ids[i];
    if (value > max) max = value;
  }
  if (max >= batchLength) {
    throw new Error(
      `${label}: BATCH_ID ${max} exceeds batchLength ${batchLength} (every batchId must be < batchLength)`
    );
  }
}


