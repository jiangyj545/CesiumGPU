/**
 * PntsDecoder – 3D Tiles 1.0 点云瓦片（pnts）纯解码器。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/TileFormats/PointCloud/README.adoc`，2026-12-18 对照 main 核实）：
 * - 头部 **28 字节 = 7 × uint32**：magic `'pnts'` / version 1 / byteLength / featureTableJSONByteLength /
 *   featureTableBinaryByteLength / batchTableJSONByteLength / batchTableBinaryByteLength。
 *   （设计稿写 24 字节是笔误，以规范为准。）头后紧接特征表 + 批次表，无其它段。
 * - 全局语义：`POINTS_LENGTH`（必填，必须 > 0）、`RTC_CENTER` float32[3]、`QUANTIZED_VOLUME_OFFSET` /
 *   `QUANTIZED_VOLUME_SCALE` float32[3]（`POSITION_QUANTIZED` 时必填）、`CONSTANT_RGBA` uint8[4]、
 *   `BATCH_LENGTH`（`BATCH_ID` 时必填）。
 * - 逐点语义：`POSITION` float32[3] / `POSITION_QUANTIZED` uint16[3]（二者都有取高精度 `POSITION`）；
 *   `RGBA` uint8[4] / `RGB` uint8[3] / `RGB565` uint16 / `NORMAL` float32[3] / `NORMAL_OCT16P` uint8[2] /
 *   `BATCH_ID` uint8、uint16（缺省）或 uint32。
 * - 反量化：`POSITION = POSITION_QUANTIZED * QUANTIZED_VOLUME_SCALE / 65535 + QUANTIZED_VOLUME_OFFSET`。
 * - 颜色优先级 `RGBA > RGB > RGB565 > CONSTANT_RGBA`；都无时实现自定（本模块 = 不透明白 255）。
 *   `RGB565` 位布局：红 5 位（bit 15–11）、绿 6 位（bit 10–5）、蓝 5 位（bit 4–0），同 CesiumJS
 *   `AttributeCompression.decodeRGB565`。
 * - 规范：`POSITION` 与 `POSITION_QUANTIZED` 都缺时「瓦片无需渲染」；本模块按严格错误处理抛错
 *   （与 CesiumJS `PntsParser` 抛 "Either POSITION or POSITION_QUANTIZED must be defined." 一致）。
 * - `RTC_CENTER` 已加进 `positions`（设计 §2.3 约定）；需要精度的上层（绝对 ECEF 变换）请用
 *   `localPositions`（未加 RTC 的局部坐标）在 f64 里自行 `rtcCenter + local`，避免把 RTC 折进 f32 的舍入
 *   （保留 `positions` / `rtcCenter` 仅为兼容；相机相对 hi/lo 精度列 W2）。
 * - `BATCH_ID` 每个值必须 `< BATCH_LENGTH`（越界抛错，防拾取按 batchId 索引批次表时串到相邻 feature）。
 */
import {
  type ExpandedBatchTable,
  type FeatureTableJson,
  type InputBuffer,
  checkBatchIdRange,
  checkExtensionsRequired,
  decodeOctNormal,
  getGlobalNumber,
  getGlobalProperty,
  getGlobalVec3,
  getPropertyArray,
  parseBatchTable,
  parseTableJson,
  sliceTableBinary,
  toArrayBuffer,
} from './FeatureTable';

/** 点云颜色来源（决定 `colors` 的产生方式）。 */
export type PntsColorSource = 'RGBA' | 'RGB' | 'RGB565' | 'CONSTANT_RGBA' | 'DEFAULT';

/** pnts 解码结果（瓦片局部坐标系，单位米；positions 已含 RTC_CENTER 与反量化）。 */
export interface PntsTile {
  /** 点数（POINTS_LENGTH）。 */
  readonly pointsLength: number;
  /**
   * 每点 3 个 float32 的瓦片局部坐标（米）：反量化后、**未加 RTC_CENTER**。
   * 与 `positions` 等长；无 RTC_CENTER 时与 `positions` 是同一数组引用。
   * 绝对 ECEF 变换请用本字段在 f64 里加 `rtcCenter`，避免 f32 折叠误差。
   */
  readonly localPositions: Float32Array;
  /** 每点 3 个 float32 的局部坐标（米）= `localPositions + rtcCenter`（已加 RTC，兼容字段）。 */
  readonly positions: Float32Array;
  /** 相对中心平移 RTC_CENTER（已加进 positions）；未定义时 null。 */
  readonly rtcCenter: [number, number, number] | null;
  /** 每点 RGBA8（4 字节 × pointsLength）；无颜色语义时为全白（255,255,255,255）。 */
  readonly colors: Uint8Array;
  /** 颜色来自哪个语义（DEFAULT = 无颜色语义，全白）。 */
  readonly colorSource: PntsColorSource;
  /** 每点单位法线（NORMAL 或 NORMAL_OCT16P 解码）；无则 null。W1 不用于光照。 */
  readonly normals: Float32Array | null;
  /** 每点 batchId（BATCH_ID）；无则 null。 */
  readonly batchIds: Uint8Array | Uint16Array | Uint32Array | null;
  /** BATCH_LENGTH（有 BATCH_ID 时必有）；无 BATCH_ID 时 null。 */
  readonly batchLength: number | null;
  /** 展开后的批次表（有 BATCH_ID 按 BATCH_LENGTH 行，否则按 POINTS_LENGTH 行）；无批次表 null。 */
  readonly batchTable: ExpandedBatchTable | null;
  /** 原始特征表 JSON（上层按需读取其它语义）。 */
  readonly featureTableJson: FeatureTableJson;
}

const PNTS_MAGIC = 0x73746e70; // 'pnts' 小端
const PNTS_HEADER_LENGTH = 28;

/**
 * 解码 pnts 瓦片。
 *
 * 坏 magic / 版本不符 / 长度越界 / 缺必填字段 / 未知 `extensionsRequired` → 抛 `PntsDecoder: ...`。
 */
export function parsePnts(data: InputBuffer): PntsTile {
  const buffer = toArrayBuffer(data);
  if (buffer.byteLength < PNTS_HEADER_LENGTH) {
    throw new Error(`PntsDecoder: buffer too small (${buffer.byteLength}B) for a pnts header`);
  }
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== PNTS_MAGIC) {
    throw new Error(`PntsDecoder: bad magic 0x${magic.toString(16)} (expected 'pnts')`);
  }
  const version = view.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`PntsDecoder: unsupported pnts version ${version}`);
  }
  const byteLength = view.getUint32(8, true);
  if (byteLength < PNTS_HEADER_LENGTH || byteLength > buffer.byteLength) {
    throw new Error(
      `PntsDecoder: byteLength ${byteLength} out of range (buffer ${buffer.byteLength}B, header ${PNTS_HEADER_LENGTH}B)`
    );
  }
  const featureTableJsonLength = view.getUint32(12, true);
  const featureTableBinaryLength = view.getUint32(16, true);
  const batchTableJsonLength = view.getUint32(20, true);
  const batchTableBinaryLength = view.getUint32(24, true);
  if (batchTableJsonLength === 0 && batchTableBinaryLength !== 0) {
    throw new Error(
      `PntsDecoder: batchTableBinaryByteLength ${batchTableBinaryLength} must be 0 ` +
        'when batchTableJSONByteLength is 0'
    );
  }

  const featureTableJsonStart = PNTS_HEADER_LENGTH;
  const featureTableBinaryStart = featureTableJsonStart + featureTableJsonLength;
  const batchTableJsonStart = featureTableBinaryStart + featureTableBinaryLength;
  const batchTableBinaryStart = batchTableJsonStart + batchTableJsonLength;
  const bodyEnd = batchTableBinaryStart + batchTableBinaryLength;
  if (bodyEnd > byteLength) {
    throw new Error(
      `PntsDecoder: feature/batch table sections end at ${bodyEnd}, beyond tile byteLength ${byteLength}`
    );
  }

  const featureTableJson = parseTableJson(buffer, featureTableJsonStart, featureTableJsonLength, 'PntsDecoder');
  const featureTableBin = sliceTableBinary(buffer, featureTableBinaryStart, featureTableBinaryLength, 'PntsDecoder');
  const batchTableJson =
    batchTableJsonLength > 0
      ? parseTableJson(buffer, batchTableJsonStart, batchTableJsonLength, 'PntsDecoder')
      : null;
  const batchTableBin = sliceTableBinary(buffer, batchTableBinaryStart, batchTableBinaryLength, 'PntsDecoder');

  checkExtensionsRequired(featureTableJson, [], 'PntsDecoder');

  const pointsLength = getGlobalNumber(featureTableJson, featureTableBin, 'POINTS_LENGTH');
  if (pointsLength === undefined) {
    throw new Error('PntsDecoder: feature table is missing required POINTS_LENGTH');
  }
  if (pointsLength === 0) {
    throw new Error('PntsDecoder: POINTS_LENGTH must be greater than zero');
  }

  const rtcCenter = getGlobalVec3(featureTableJson, featureTableBin, 'RTC_CENTER') ?? null;
  const { localPositions, positions } = decodePositions(featureTableJson, featureTableBin, pointsLength, rtcCenter);
  const { colors, colorSource } = decodeColors(featureTableJson, featureTableBin, pointsLength);
  const normals = decodeNormals(featureTableJson, featureTableBin, pointsLength);
  const { batchIds, batchLength } = decodeBatchIds(featureTableJson, featureTableBin, pointsLength);
  // 规范：有 BATCH_ID 时批次表按 BATCH_LENGTH 行，否则按逐点 POINTS_LENGTH 行
  const batchCount = batchIds !== null && batchLength !== null ? batchLength : pointsLength;
  const batchTable = parseBatchTable(batchTableJson, batchTableBin, batchCount);

  return {
    pointsLength,
    localPositions,
    positions,
    rtcCenter,
    colors,
    colorSource,
    normals,
    batchIds,
    batchLength,
    batchTable,
    featureTableJson,
  };
}

type Vec3 = [number, number, number];

function decodePositions(
  json: FeatureTableJson,
  bin: DataView | null,
  pointsLength: number,
  rtcCenter: Vec3 | null
): { localPositions: Float32Array; positions: Float32Array } {
  // 二者都有时取高精度 POSITION（规范）
  if (json.POSITION !== undefined) {
    const raw = getPropertyArray(json, bin, 'POSITION', 'FLOAT', 3, pointsLength);
    if (!(raw instanceof Float32Array)) {
      throw new Error('PntsDecoder: POSITION must decode to float32[3]');
    }
    // raw 即局部坐标（零拷贝视图或内嵌数组转换结果）
    if (rtcCenter === null) return { localPositions: raw, positions: raw }; // 同一数组引用
    const positions = new Float32Array(raw.length);
    for (let i = 0; i < pointsLength; i++) {
      positions[i * 3] = raw[i * 3] + rtcCenter[0];
      positions[i * 3 + 1] = raw[i * 3 + 1] + rtcCenter[1];
      positions[i * 3 + 2] = raw[i * 3 + 2] + rtcCenter[2];
    }
    return { localPositions: raw, positions };
  }
  if (json.POSITION_QUANTIZED === undefined) {
    throw new Error('PntsDecoder: feature table must define POSITION or POSITION_QUANTIZED');
  }
  const quantized = getPropertyArray(json, bin, 'POSITION_QUANTIZED', 'UNSIGNED_SHORT', 3, pointsLength);
  const offset = getGlobalVec3(json, bin, 'QUANTIZED_VOLUME_OFFSET');
  const scale = getGlobalVec3(json, bin, 'QUANTIZED_VOLUME_SCALE');
  if (offset === undefined || scale === undefined) {
    throw new Error('PntsDecoder: POSITION_QUANTIZED requires QUANTIZED_VOLUME_OFFSET and QUANTIZED_VOLUME_SCALE');
  }
  if (!(quantized instanceof Uint16Array)) {
    throw new Error('PntsDecoder: POSITION_QUANTIZED must decode to uint16[3]');
  }
  const localPositions = new Float32Array(pointsLength * 3);
  const positions = rtcCenter === null ? localPositions : new Float32Array(pointsLength * 3);
  const rtc = rtcCenter ?? [0, 0, 0];
  for (let i = 0; i < pointsLength; i++) {
    // POSITION = Q * SCALE / 65535 + OFFSET（规范公式）；RTC_CENTER 仅进 positions，localPositions 保持未加
    const x = (quantized[i * 3] * scale[0]) / 65535 + offset[0];
    const y = (quantized[i * 3 + 1] * scale[1]) / 65535 + offset[1];
    const z = (quantized[i * 3 + 2] * scale[2]) / 65535 + offset[2];
    localPositions[i * 3] = x;
    localPositions[i * 3 + 1] = y;
    localPositions[i * 3 + 2] = z;
    if (positions !== localPositions) {
      positions[i * 3] = x + rtc[0];
      positions[i * 3 + 1] = y + rtc[1];
      positions[i * 3 + 2] = z + rtc[2];
    }
  }
  return { localPositions, positions };
}

function decodeColors(
  json: FeatureTableJson,
  bin: DataView | null,
  pointsLength: number
): { colors: Uint8Array; colorSource: PntsColorSource } {
  // 优先级 RGBA > RGB > RGB565 > CONSTANT_RGBA（规范）
  if (json.RGBA !== undefined) {
    const rgba = getPropertyArray(json, bin, 'RGBA', 'UNSIGNED_BYTE', 4, pointsLength);
    if (!(rgba instanceof Uint8Array)) throw new Error('PntsDecoder: RGBA must decode to uint8[4]');
    return { colors: rgba, colorSource: 'RGBA' };
  }
  if (json.RGB !== undefined) {
    const rgb = getPropertyArray(json, bin, 'RGB', 'UNSIGNED_BYTE', 3, pointsLength);
    if (!(rgb instanceof Uint8Array)) throw new Error('PntsDecoder: RGB must decode to uint8[3]');
    const out = new Uint8Array(pointsLength * 4);
    for (let i = 0; i < pointsLength; i++) {
      out[i * 4] = rgb[i * 3];
      out[i * 4 + 1] = rgb[i * 3 + 1];
      out[i * 4 + 2] = rgb[i * 3 + 2];
      out[i * 4 + 3] = 255;
    }
    return { colors: out, colorSource: 'RGB' };
  }
  if (json.RGB565 !== undefined) {
    const packed = getPropertyArray(json, bin, 'RGB565', 'UNSIGNED_SHORT', 1, pointsLength);
    if (!(packed instanceof Uint16Array)) throw new Error('PntsDecoder: RGB565 must decode to uint16');
    const out = new Uint8Array(pointsLength * 4);
    for (let i = 0; i < pointsLength; i++) {
      const value = packed[i];
      // RGB565：红 5 位（bit15–11）、绿 6 位（bit10–5）、蓝 5 位（bit4–0），同 CesiumJS decodeRGB565
      out[i * 4] = Math.round(((value >> 11) & 31) * (255 / 31));
      out[i * 4 + 1] = Math.round(((value >> 5) & 63) * (255 / 63));
      out[i * 4 + 2] = Math.round((value & 31) * (255 / 31));
      out[i * 4 + 3] = 255;
    }
    return { colors: out, colorSource: 'RGB565' };
  }
  if (json.CONSTANT_RGBA !== undefined) {
    const constant = getGlobalProperty(json, bin, 'CONSTANT_RGBA', 'UNSIGNED_BYTE', 4);
    if (constant === undefined || typeof constant === 'number') {
      throw new Error('PntsDecoder: CONSTANT_RGBA must be a 4-component uint8 vector');
    }
    const out = new Uint8Array(pointsLength * 4);
    for (let i = 0; i < pointsLength; i++) {
      out[i * 4] = constant[0];
      out[i * 4 + 1] = constant[1];
      out[i * 4 + 2] = constant[2];
      out[i * 4 + 3] = constant[3];
    }
    return { colors: out, colorSource: 'CONSTANT_RGBA' };
  }
  // 规范：无颜色语义时由实现自定 → 不透明白
  return { colors: new Uint8Array(pointsLength * 4).fill(255), colorSource: 'DEFAULT' };
}

function decodeNormals(
  json: FeatureTableJson,
  bin: DataView | null,
  pointsLength: number
): Float32Array | null {
  if (json.NORMAL !== undefined) {
    const normals = getPropertyArray(json, bin, 'NORMAL', 'FLOAT', 3, pointsLength);
    if (!(normals instanceof Float32Array)) throw new Error('PntsDecoder: NORMAL must decode to float32[3]');
    return normals;
  }
  if (json.NORMAL_OCT16P !== undefined) {
    const packed = getPropertyArray(json, bin, 'NORMAL_OCT16P', 'UNSIGNED_BYTE', 2, pointsLength);
    if (!(packed instanceof Uint8Array)) throw new Error('PntsDecoder: NORMAL_OCT16P must decode to uint8[2]');
    const out = new Float32Array(pointsLength * 3);
    for (let i = 0; i < pointsLength; i++) {
      const n = decodeOctNormal(packed[i * 2], packed[i * 2 + 1], 255);
      out[i * 3] = n[0];
      out[i * 3 + 1] = n[1];
      out[i * 3 + 2] = n[2];
    }
    return out;
  }
  return null;
}

function decodeBatchIds(
  json: FeatureTableJson,
  bin: DataView | null,
  pointsLength: number
): { batchIds: Uint8Array | Uint16Array | Uint32Array | null; batchLength: number | null } {
  if (json.BATCH_ID === undefined) return { batchIds: null, batchLength: null };
  // 默认 UNSIGNED_SHORT；只允许 uint8 / uint16 / uint32（规范）
  const raw = getPropertyArray(json, bin, 'BATCH_ID', 'UNSIGNED_SHORT', 1, pointsLength);
  if (!(raw instanceof Uint8Array || raw instanceof Uint16Array || raw instanceof Uint32Array)) {
    throw new Error('PntsDecoder: BATCH_ID componentType must be UNSIGNED_BYTE, UNSIGNED_SHORT or UNSIGNED_INT');
  }
  const batchLength = getGlobalNumber(json, bin, 'BATCH_LENGTH');
  if (batchLength === undefined) {
    throw new Error('PntsDecoder: BATCH_LENGTH must be defined when BATCH_ID is defined');
  }
  // batchId 必须 < BATCH_LENGTH（否则拾取索引会越出批次表 / 串到相邻 feature）
  checkBatchIdRange(raw, batchLength, 'PntsDecoder');
  return { batchIds: raw, batchLength };
}

