/**
 * BufferViewReader – glTF bufferView 读取（含 EXT_meshopt_compression 解码）。
 *
 * 大白话：glTF 把顶点 / 索引数据放在一段段「缓冲视图」里；开了 meshopt 压缩后，视图里存的
 * 不是原始字节而是压缩流。这里按 bufferView 下标把「真正的字节」取出来，上层读取器
 * （GltfLoader 的 accessor 读取）不必关心是否压缩。
 *
 * 术语：bufferView = 对某个 buffer 的一段切片描述；EXT_meshopt_compression = 把顶点 / 索引
 * 用 meshoptimizer 压缩的 glTF 扩展（扩展字段里的 buffer 才是压缩数据所在，顶层的
 * bufferView.buffer 指向一个无 uri 的「回退缓冲」，只声明未压缩长度）。
 *
 * - 未压缩：返回源 buffer 的子视图（零拷贝）；校验 byteOffset / byteLength 为非负整数、
 *   byteStride 为正整数、区间不越界（否则给明确错误，而不是 Uint8Array 静默截断 / RangeError）；
 * - meshopt：校验 mode / filter 与字段类型，`await MeshoptDecoder.ready` 后同步解码到新数组；
 *   `count × byteStride` 超过 2^31−1 字节时提前报错；载荷损坏时 meshopt 自身抛
 *   `Malformed buffer data`，原样向上抛（不静默）。
 */

import { MeshoptDecoder } from 'meshoptimizer/decoder';

/** EXT_meshopt_compression 的 mode 取值（与 meshopt_decoder 的 decoders 表一致）。 */
const MESHOPT_MODES: readonly string[] = ['ATTRIBUTES', 'TRIANGLES', 'INDICES'];

/** EXT_meshopt_compression 的 filter 取值（与 meshopt_decoder 的 filters 表一致；
 *  未知的 filter 会被 meshopt 静默当作不过滤，所以这里必须显式拒绝）。 */
const MESHOPT_FILTERS: readonly string[] = ['NONE', 'OCTAHEDRAL', 'QUATERNION', 'EXPONENTIAL', 'COLOR'];

/** EXT_meshopt_compression 的 bufferView 扩展字段（glTF 扩展规范）。 */
export interface GltfMeshoptCompressionExtension {
  /** 压缩数据所在 buffer 下标（可以是无 uri 的 GLB 内嵌 buffer 之外的那个回退缓冲）。 */
  buffer: number;
  byteOffset: number;
  byteLength: number;
  /** 解码后每个元素的字节数（顶点 = 顶点字节数，索引 = 2 或 4）。 */
  byteStride: number;
  /** 元素个数。 */
  count: number;
  /** 'ATTRIBUTES' | 'TRIANGLES' | 'INDICES'。 */
  mode: string;
  /** 'NONE' | 'OCTAHEDRAL' | 'QUATERNION' | 'EXPONENTIAL' | 'COLOR'。 */
  filter?: string;
}

/** glTF bufferView 的最小类型面（与 GltfLoader 内部 JSON 类型结构兼容）。 */
export interface GltfBufferViewLike {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
  target?: number;
  extensions?: {
    EXT_meshopt_compression?: GltfMeshoptCompressionExtension;
  };
}

/** glTF buffer 的最小类型面。 */
export interface GltfBufferLike {
  byteLength: number;
  uri?: string;
}

/** 只含 buffer / bufferView 表的 glTF JSON 片段。 */
export interface GltfBufferTableJson {
  buffers?: GltfBufferLike[];
  bufferViews?: GltfBufferViewLike[];
}

/** readBufferView 的结果。 */
export interface BufferViewData {
  /** bufferView 的实际字节：未压缩时是源 buffer 的子视图，meshopt 时是新分配的解码结果。 */
  bytes: Uint8Array;
  /** 声明的元素步长（字节）；未声明时为 undefined（紧密排列）。 */
  byteStride?: number;
}

/** meshopt 解码后字节数上限（与典型引擎 TypedArray 长度上限一致，超出给明确错误而非原生 RangeError）。 */
const MAX_DECODED_BYTES = 0x7fffffff;

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0;
}

/** 取 buffer 下标对应的 ArrayBuffer，缺失即抛错（不静默给空数据）。 */
function requireBuffer(buffers: readonly ArrayBuffer[], bufferIndex: number, what: string): ArrayBuffer {
  const buffer = buffers[bufferIndex];
  if (!buffer) {
    throw new Error(`GltfLoader: ${what} references missing buffer ${bufferIndex}`);
  }
  return buffer;
}

/** 解码一个带 EXT_meshopt_compression 的 bufferView。 */
async function readMeshoptBufferView(
  extension: GltfMeshoptCompressionExtension,
  buffers: readonly ArrayBuffer[],
  bufferViewIndex: number,
): Promise<BufferViewData> {
  const what = `bufferView ${bufferViewIndex} EXT_meshopt_compression`;
  if (!MeshoptDecoder.supported) {
    throw new Error(`GltfLoader: ${what} requires WebAssembly (MeshoptDecoder unsupported in this environment)`);
  }
  const { buffer, byteOffset, byteLength, byteStride, count, mode, filter } = extension;
  if (!isNonNegativeInteger(buffer) || !isNonNegativeInteger(byteOffset) || !isNonNegativeInteger(byteLength)
    || !isPositiveInteger(byteStride) || !isNonNegativeInteger(count)) {
    throw new Error(
      `GltfLoader: ${what} has invalid fields `
      + `(buffer=${String(buffer)}, byteOffset=${String(byteOffset)}, byteLength=${String(byteLength)}, `
      + `byteStride=${String(byteStride)}, count=${String(count)})`,
    );
  }
  if (!MESHOPT_MODES.includes(mode)) {
    throw new Error(`GltfLoader: ${what} has unsupported mode "${String(mode)}" (expected ATTRIBUTES | TRIANGLES | INDICES)`);
  }
  if (filter !== undefined && !MESHOPT_FILTERS.includes(filter)) {
    throw new Error(`GltfLoader: ${what} has unsupported filter "${String(filter)}" (expected NONE | OCTAHEDRAL | QUATERNION | EXPONENTIAL | COLOR)`);
  }
  const source = requireBuffer(buffers, buffer, what);
  const sourceEnd = byteOffset + byteLength;
  if (sourceEnd > source.byteLength) {
    throw new Error(
      `GltfLoader: ${what} read out of bounds (byteOffset ${byteOffset} + ${byteLength} bytes exceeds buffer size ${source.byteLength})`,
    );
  }
  // 解码目标长度 count × byteStride：超大会让 new Uint8Array 抛原生 RangeError / 分配失败，提前给明确错误
  const decodedBytes = count * byteStride;
  if (!Number.isSafeInteger(decodedBytes) || decodedBytes > MAX_DECODED_BYTES) {
    throw new Error(
      `GltfLoader: ${what} decoded size ${decodedBytes} bytes (count ${count} × byteStride ${byteStride}) `
      + `exceeds the supported maximum ${MAX_DECODED_BYTES} bytes`,
    );
  }

  await MeshoptDecoder.ready;
  const target = new Uint8Array(decodedBytes);
  await MeshoptDecoder.decodeGltfBuffer(
    target, count, byteStride,
    new Uint8Array(source, byteOffset, byteLength),
    mode, filter ?? 'NONE',
  );
  return { bytes: target, byteStride };
}

/**
 * 按下标读取一个 bufferView 的实际字节（EXT_meshopt_compression 自动解码）。
 *
 * @param json glTF JSON（只需 buffers / bufferViews 表）
 * @param buffers 已解析的 buffer 列表（GLB 内嵌 chunk / data URI / 外链 / 回退零缓冲）
 * @param bufferViewIndex bufferView 下标
 * @returns 字节与步长；bufferView / buffer 缺失、越界、扩展字段非法或载荷损坏时抛错
 */
export async function readBufferView(
  json: GltfBufferTableJson,
  buffers: readonly ArrayBuffer[],
  bufferViewIndex: number,
): Promise<BufferViewData> {
  const bv = json.bufferViews?.[bufferViewIndex];
  if (!bv) {
    throw new Error(
      `GltfLoader: bufferView ${bufferViewIndex} does not exist in glTF (glTF declares ${json.bufferViews?.length ?? 0} bufferViews)`,
    );
  }
  const meshopt = bv.extensions?.EXT_meshopt_compression;
  if (meshopt) {
    return readMeshoptBufferView(meshopt, buffers, bufferViewIndex);
  }

  const buffer = requireBuffer(buffers, bv.buffer, `bufferView ${bufferViewIndex}`);
  const byteOffset = bv.byteOffset ?? 0;
  const byteLength = bv.byteLength;
  // 非整数 / 负数会被 Uint8Array 构造器静默截断或抛原生 RangeError，这里给明确错误
  if (!isNonNegativeInteger(byteOffset) || !isNonNegativeInteger(byteLength)) {
    throw new Error(
      `GltfLoader: bufferView ${bufferViewIndex} has invalid byteOffset / byteLength `
      + `(byteOffset=${String(bv.byteOffset)}, byteLength=${String(byteLength)}); non-negative integers expected`,
    );
  }
  if (bv.byteStride !== undefined && !isPositiveInteger(bv.byteStride)) {
    throw new Error(
      `GltfLoader: bufferView ${bufferViewIndex} has invalid byteStride ${String(bv.byteStride)}; a positive integer expected`,
    );
  }
  if (byteOffset + byteLength > buffer.byteLength) {
    throw new Error(
      `GltfLoader: bufferView ${bufferViewIndex} read out of bounds (byteOffset ${byteOffset} + ${byteLength} bytes exceeds buffer size ${buffer.byteLength})`,
    );
  }
  return { bytes: new Uint8Array(buffer, byteOffset, byteLength), byteStride: bv.byteStride };
}
