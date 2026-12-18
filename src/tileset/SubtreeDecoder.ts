/**
 * SubtreeDecoder – 3D Tiles 1.1 隐式瓦片子树文件（二进 `.subtree` / JSON）纯解码器。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/ImplicitTiling/README.adoc`「Subtree Binary Format / Subtree JSON
 * Format」与 3D Metadata spec「Booleans」，2026-12-18 对照 main 核实）：
 * - 二进制子树头 **24 字节**：magic `'subt'`（u32 小端 0x74627573：字节 s u b t）/ **version u32 = 1**（位于
 *   字节 4–7，不是 u8+features u8——以规范为准）/ JSON byteLength u64（字节 8–15，含尾部空格填充）/
 *   binary byteLength u64（字节 16–23，含尾部 0 填充）。JSON 块紧随头部，用空格 0x20 补齐到 8 字节边界；
 *   二进制块（内部 buffer）紧随 JSON 块。CesiumJS `parseSubtreeChunks` 同样从偏移 8、16 读低 32 位长度。
 * - 同时支持纯 JSON 子树文件（首字节 `{`）：无内部 buffer，所有 buffer 均需外部提供。
 * - `buffers[0]` 无 `uri` → 指二进制块（internal buffer）；其余 buffer 的 `uri` 相对子树文件解析（数据
 *   URI 规范不允许）。`bufferViews[i] = {buffer, byteOffset, byteLength}`，byteOffset 须 8 对齐（读取不强制校验）。
 * - `tileAvailability` / `childSubtreeAvailability` 必有，`contentAvailability` 为数组（长度 = contents 数，
 *   可缺省）。每项或 `{constant: 0|1}` 或 `{bitstream: bufferView 下标, availableCount?}`（兼容旧名 `bufferView`）。
 * - 位流按 3D Metadata Booleans：**字节内 LSB 先**，第 i 位 = `(bytes[i >> 3] >> (i & 7)) & 1`；
 *   尾字节未用位须为 0（本模块不校验尾位）。
 * - 位流长度：tile/content = `(N^subtreeLevels − 1)/(N − 1)` 位；childSubtree = `N^subtreeLevels` 位。
 * - 未知 `extensionsRequired` → 抛错列名；已支持的扩展：无（W1 不解析 metadata 扩展）。
 */
import {
  type FeatureTableJson,
  type InputBuffer,
  checkExtensionsRequired,
  parseTableJson,
  toArrayBuffer,
} from './FeatureTable';
import {
  type SubdivisionScheme,
  childSubtreeCount,
  subtreeNodeCount,
} from './ImplicitTiling';

/** 可用性位流（tile / content / childSubtree 共用；位序 LSB 先）。 */
export interface Availability {
  /** 常量形式：true = 全 1、false = 全 0；位流形式为 null。 */
  readonly constant: boolean | null;
  /** 位流字节（LSB 先）；常量形式为 null。 */
  readonly bitstream: Uint8Array | null;
  /** 位流有效位数。 */
  readonly lengthBits: number;
  /** 1 的个数（JSON 给了 availableCount 用给定值，否则由位流统计）。 */
  readonly availableCount: number;
  /** 第 index 位是否可用；index 越界抛错。 */
  isAvailable(index: number): boolean;
}

/** subtree JSON 里的可用性描述。 */
export interface AvailabilityJson {
  constant?: number;
  bitstream?: number;
  /** 旧 schema 名称（CesiumJS 兼容读法）。 */
  bufferView?: number;
  availableCount?: number;
}

/** subtree JSON（只列出本模块消费的字段，其余原样保留在 `Subtree.json`）。 */
export interface SubtreeJson {
  buffers?: { uri?: string; byteLength?: number }[];
  bufferViews?: { buffer?: number; byteOffset?: number; byteLength?: number }[];
  tileAvailability?: AvailabilityJson;
  contentAvailability?: AvailabilityJson | AvailabilityJson[];
  childSubtreeAvailability?: AvailabilityJson;
  extensionsRequired?: string[];
  [key: string]: unknown;
}

/** 已解析的 buffer 头。 */
export interface SubtreeBuffer {
  /** 外部 buffer 的 uri；内部 buffer（二进制块）为 null。 */
  readonly uri: string | null;
  /** JSON 声明的字节数（含填充）；可选。 */
  readonly byteLength: number | null;
}

/** 已解析的 bufferView 头。 */
export interface SubtreeBufferView {
  readonly buffer: number;
  readonly byteOffset: number;
  readonly byteLength: number;
}

/** `decodeSubtree` 选项（subtree 文件不含细分方案与层数，须由 tileset.json 的 implicitTiling 传入）。 */
export interface SubtreeDecodeOptions {
  readonly subdivisionScheme: SubdivisionScheme;
  readonly subtreeLevels: number;
  /** 外部 buffer 预取内容（键 = buffer.uri 原样）。未提供而可用性位流引用了它 → 抛错。 */
  readonly externalBuffers?: Readonly<Record<string, ArrayBuffer | ArrayBufferView>>;
}

/** 解码后的子树。 */
export interface Subtree {
  /** subtree JSON 原文。 */
  readonly json: SubtreeJson;
  /** 瓦片可用性（位长 (N^L−1)/(N−1)）。 */
  readonly tileAvailability: Availability;
  /** 各内容层可用性（长度 = contents 数；可为 0）。 */
  readonly contentAvailability: readonly Availability[];
  /** 子子树可用性（位长 N^L，无层偏移）。 */
  readonly childSubtreeAvailability: Availability;
  readonly buffers: readonly SubtreeBuffer[];
  readonly bufferViews: readonly SubtreeBufferView[];
  readonly extensionsRequired: readonly string[];
}

const SUBTREE_MAGIC_STRING = 'subt';
const SUBTREE_HEADER_LENGTH = 24;

function readUint64(view: DataView, offset: number, label: string): number {
  const low = view.getUint32(offset, true);
  const high = view.getUint32(offset + 4, true);
  const value = high * 0x100000000 + low;
  if (!Number.isSafeInteger(value)) {
    throw new Error(`SubtreeDecoder: ${label} ${value} exceeds safe integer range`);
  }
  return value;
}

/**
 * 解码子树文件（二进制 `subt` 或纯 JSON）。
 *
 * 坏 magic / 版本不符 / 长度越界 / 缺 tileAvailability 或 childSubtreeAvailability / 未知
 * `extensionsRequired` / 位流不足 / 引用未提供的外部 buffer → 抛 `SubtreeDecoder: ...`。
 */
export function decodeSubtree(data: InputBuffer, options: SubtreeDecodeOptions): Subtree {
  if (!options || (options.subdivisionScheme !== 'QUADTREE' && options.subdivisionScheme !== 'OCTREE')) {
    throw new Error('SubtreeDecoder: options.subdivisionScheme must be QUADTREE or OCTREE');
  }
  if (!Number.isInteger(options.subtreeLevels) || options.subtreeLevels < 1) {
    throw new Error(`SubtreeDecoder: options.subtreeLevels must be a positive integer (got ${options.subtreeLevels})`);
  }
  const buffer = toArrayBuffer(data);
  if (buffer.byteLength < 4) {
    throw new Error(`SubtreeDecoder: buffer too small (${buffer.byteLength}B)`);
  }
  const bytes = new Uint8Array(buffer);
  let json: SubtreeJson;
  let internalBuffer: Uint8Array | null = null;

  const head = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (head === SUBTREE_MAGIC_STRING) {
    if (buffer.byteLength < SUBTREE_HEADER_LENGTH) {
      throw new Error(
        `SubtreeDecoder: buffer too small (${buffer.byteLength}B) for a ${SUBTREE_HEADER_LENGTH}-byte subtree header`
      );
    }
    const view = new DataView(buffer);
    const version = view.getUint32(4, true);
    if (version !== 1) {
      throw new Error(`SubtreeDecoder: unsupported subtree version ${version}`);
    }
    const jsonByteLength = readUint64(view, 8, 'JSON byte length');
    const binaryByteLength = readUint64(view, 16, 'binary byte length');
    const jsonStart = SUBTREE_HEADER_LENGTH;
    const binaryStart = jsonStart + jsonByteLength;
    const end = binaryStart + binaryByteLength;
    if (jsonByteLength === 0 || end > buffer.byteLength) {
      throw new Error(
        `SubtreeDecoder: JSON/binary chunks [${jsonStart}, ${end}) out of range ` +
          `(buffer ${buffer.byteLength}B, json ${jsonByteLength}B, binary ${binaryByteLength}B)`
      );
    }
    json = parseTableJson(buffer, jsonStart, jsonByteLength, 'SubtreeDecoder') as SubtreeJson;
    if (binaryByteLength > 0) {
      internalBuffer = bytes.subarray(binaryStart, end);
    }
  } else {
    // 纯 JSON 子树文件（首个非空白字符为 '{'）；否则报坏 magic
    let first = 0;
    if (bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) first = 3; // UTF-8 BOM
    while (first < bytes.length && (bytes[first] === 0x20 || bytes[first] === 0x0a || bytes[first] === 0x0d || bytes[first] === 0x09)) {
      first++;
    }
    if (first >= bytes.length || bytes[first] !== 0x7b) {
      throw new Error(
        `SubtreeDecoder: bad magic "${head}" (expected 'subt' binary subtree or a JSON subtree object)`
      );
    }
    json = parseTableJson(buffer, first, buffer.byteLength - first, 'SubtreeDecoder') as SubtreeJson;
  }
  return buildSubtree(json, internalBuffer, options);
}

// ── buffers / bufferViews ─────────────────────────────────────────────────────

interface ResolvedBuffer {
  readonly uri: string | null;
  readonly byteLength: number | null;
  /** 实际字节；外部 buffer 未提供时为 null（用到时才报错）。 */
  readonly bytes: Uint8Array | null;
}

function resolveBuffers(
  json: SubtreeJson,
  internalBuffer: Uint8Array | null,
  external: Readonly<Record<string, ArrayBuffer | ArrayBufferView>> | undefined
): ResolvedBuffer[] {
  if (json.buffers === undefined) return [];
  if (!Array.isArray(json.buffers)) {
    throw new Error('SubtreeDecoder: buffers must be an array');
  }
  return json.buffers.map((raw, index) => {
    if (raw === null || typeof raw !== 'object') {
      throw new Error(`SubtreeDecoder: buffers[${index}] must be an object`);
    }
    const byteLength =
      typeof raw.byteLength === 'number' && Number.isInteger(raw.byteLength) && raw.byteLength >= 0
        ? raw.byteLength
        : null;
    if (raw.uri === undefined) {
      // 规范：二进制格式里无 uri 的首 buffer 指向子树二进制块（internal buffer）
      if (index !== 0) {
        throw new Error(`SubtreeDecoder: buffers[${index}] has no uri; only the first buffer may be the internal buffer`);
      }
      return { uri: null, byteLength, bytes: internalBuffer };
    }
    if (typeof raw.uri !== 'string' || raw.uri.length === 0) {
      throw new Error(`SubtreeDecoder: buffers[${index}].uri must be a non-empty string`);
    }
    const provided = external?.[raw.uri];
    let bytes: Uint8Array | null = null;
    if (provided !== undefined) {
      const ab = toArrayBuffer(provided);
      bytes = new Uint8Array(ab);
    } else if (raw.uri.startsWith('data:')) {
      throw new Error(`SubtreeDecoder: buffers[${index}] uses a data URI, which the spec disallows`);
    }
    return { uri: raw.uri, byteLength, bytes };
  });
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function resolveBufferViews(json: SubtreeJson): { buffer: number; byteOffset: number; byteLength: number }[] {
  if (json.bufferViews === undefined) return [];
  if (!Array.isArray(json.bufferViews)) {
    throw new Error('SubtreeDecoder: bufferViews must be an array');
  }
  return json.bufferViews.map((raw, index) => {
    if (raw === null || typeof raw !== 'object') {
      throw new Error(`SubtreeDecoder: bufferViews[${index}] must be an object`);
    }
    const { buffer, byteLength } = raw;
    const byteOffset = raw.byteOffset === undefined ? 0 : raw.byteOffset;
    if (!isNonNegativeInteger(buffer)) {
      throw new Error(`SubtreeDecoder: bufferViews[${index}].buffer must be a non-negative integer`);
    }
    if (!isNonNegativeInteger(byteOffset) || !isNonNegativeInteger(byteLength)) {
      throw new Error(
        `SubtreeDecoder: bufferViews[${index}] byteOffset/byteLength must be non-negative integers ` +
          `(got ${byteOffset}/${byteLength})`
      );
    }
    return { buffer, byteOffset, byteLength };
  });
}

/** 取 bufferView 的字节切片；外部 buffer 未提供 / 越界 → 抛错。 */
function bufferViewBytes(buffers: ResolvedBuffer[], views: SubtreeBufferView[], index: number, what: string): Uint8Array {
  if (!Number.isInteger(index) || index < 0 || index >= views.length) {
    throw new Error(`SubtreeDecoder: ${what} references bufferView ${index}, but only ${views.length} are defined`);
  }
  const view = views[index];
  const buffer = buffers[view.buffer];
  if (buffer === undefined) {
    throw new Error(`SubtreeDecoder: ${what} bufferView ${index} references undefined buffer ${view.buffer}`);
  }
  if (buffer.bytes === null) {
    if (buffer.uri === null) {
      throw new Error(
        `SubtreeDecoder: ${what} bufferView ${index} references the internal buffer, but the subtree has no binary chunk`
      );
    }
    throw new Error(
      `SubtreeDecoder: ${what} bufferView ${index} references external buffer "${buffer.uri}" ` +
        'that was not provided in options.externalBuffers'
    );
  }
  if (view.byteOffset + view.byteLength > buffer.bytes.byteLength) {
    throw new Error(
      `SubtreeDecoder: ${what} bufferView ${index} range [${view.byteOffset}, ${view.byteOffset + view.byteLength}) ` +
        `exceeds buffer size ${buffer.bytes.byteLength}`
    );
  }
  return buffer.bytes.subarray(view.byteOffset, view.byteOffset + view.byteLength);
}

// ── 可用性位流 ─────────────────────────────────────────────────────────────────

function countBits(bytes: Uint8Array, lengthBits: number): number {
  let count = 0;
  for (let i = 0; i < lengthBits; i++) {
    count += (bytes[i >> 3] >> (i & 7)) & 1;
  }
  return count;
}

function makeAvailability(
  constant: boolean | null,
  bitstream: Uint8Array | null,
  lengthBits: number,
  availableCount: number
): Availability {
  if ((constant === null) === (bitstream === null)) {
    throw new Error('SubtreeDecoder: availability must be either a constant or a bitstream');
  }
  const stream = bitstream as Uint8Array | null;
  return {
    constant,
    bitstream,
    lengthBits,
    availableCount,
    isAvailable(index: number): boolean {
      if (!Number.isInteger(index) || index < 0 || index >= lengthBits) {
        throw new RangeError(`SubtreeDecoder: availability index ${index} out of range (0..${lengthBits - 1})`);
      }
      if (stream === null) return constant === true;
      // 3D Metadata Booleans：字节内 LSB 先
      return ((stream[index >> 3] >> (index & 7)) & 1) === 1;
    },
  };
}

/**
 * 解析一段可用性：`{constant: 0|1}` 或 `{bitstream: bufferView 下标}`（兼容旧名 `bufferView`）。
 * 位流长度（字节）不得少于 ceil(lengthBits / 8)。
 */
function parseAvailability(
  source: unknown,
  kind: 'tile' | 'content' | 'childSubtree',
  ordinal: number,
  lengthBits: number,
  buffers: ResolvedBuffer[],
  views: SubtreeBufferView[]
): Availability {
  const what = `${kind}Availability${kind === 'content' ? `[${ordinal}]` : ''}`;
  if (source === null || typeof source !== 'object' || Array.isArray(source)) {
    throw new Error(`SubtreeDecoder: ${what} must be an object with constant or bitstream`);
  }
  const obj = source as AvailabilityJson;
  const bitstreamIndex = obj.bitstream !== undefined ? obj.bitstream : obj.bufferView;
  if (obj.constant !== undefined && bitstreamIndex !== undefined) {
    throw new Error(`SubtreeDecoder: ${what} must not define both constant and bitstream`);
  }
  const given = obj.availableCount;
  if (given !== undefined && (!Number.isInteger(given) || given < 0 || given > lengthBits)) {
    throw new Error(`SubtreeDecoder: ${what} availableCount ${given} out of range (0..${lengthBits})`);
  }
  if (obj.constant !== undefined) {
    if (obj.constant !== 0 && obj.constant !== 1) {
      throw new Error(`SubtreeDecoder: ${what} constant must be 0 or 1 (got ${obj.constant})`);
    }
    const constant = obj.constant === 1;
    return makeAvailability(constant, null, lengthBits, given ?? (constant ? lengthBits : 0));
  }
  if (bitstreamIndex === undefined) {
    throw new Error(`SubtreeDecoder: ${what} must define constant (0/1) or bitstream (bufferView index)`);
  }
  const data = bufferViewBytes(buffers, views, bitstreamIndex, what);
  const neededBytes = Math.ceil(lengthBits / 8);
  if (data.byteLength < neededBytes) {
    throw new Error(
      `SubtreeDecoder: ${what} bitstream (bufferView ${bitstreamIndex}) has ${data.byteLength}B, ` +
        `needs ${neededBytes}B for ${lengthBits} bits`
    );
  }
  return makeAvailability(null, data, lengthBits, given ?? countBits(data, lengthBits));
}

function buildSubtree(json: SubtreeJson, internalBuffer: Uint8Array | null, options: SubtreeDecodeOptions): Subtree {
  checkExtensionsRequired(json as FeatureTableJson, [], 'SubtreeDecoder');
  const { subdivisionScheme, subtreeLevels } = options;
  const tileBits = subtreeNodeCount(subtreeLevels, subdivisionScheme);
  const childBits = childSubtreeCount(subtreeLevels, subdivisionScheme);

  const buffers = resolveBuffers(json, internalBuffer, options.externalBuffers);
  const views = resolveBufferViews(json);

  if (json.tileAvailability === undefined) {
    throw new Error('SubtreeDecoder: tileAvailability is required');
  }
  if (json.childSubtreeAvailability === undefined) {
    throw new Error('SubtreeDecoder: childSubtreeAvailability is required');
  }
  const tileAvailability = parseAvailability(json.tileAvailability, 'tile', 0, tileBits, buffers, views);
  // 规范：contentAvailability 是数组（每个 content 一段）；兼容旧数据的单对象写法
  const rawContent = json.contentAvailability;
  const contentList =
    rawContent === undefined ? [] : Array.isArray(rawContent) ? rawContent : [rawContent];
  const contentAvailability = contentList.map((item, i) =>
    parseAvailability(item, 'content', i, tileBits, buffers, views)
  );
  const childSubtreeAvailability = parseAvailability(
    json.childSubtreeAvailability,
    'childSubtree',
    0,
    childBits,
    buffers,
    views
  );

  const required = Array.isArray(json.extensionsRequired) ? (json.extensionsRequired as string[]) : [];
  return {
    json,
    tileAvailability,
    contentAvailability,
    childSubtreeAvailability,
    buffers: buffers.map((b) => ({ uri: b.uri, byteLength: b.byteLength })),
    bufferViews: views.map((v) => ({ ...v })),
    extensionsRequired: required.slice(),
  };
}
