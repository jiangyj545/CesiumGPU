/**
 * I3dmDecoder – 3D Tiles 1.0 实例化模型瓦片（i3dm）纯解码器。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/TileFormats/Instanced3DModel/README.adoc`，2026-12-18 对照 main 核实）：
 * - 头部 **32 字节 = 8 × uint32**：magic `'i3dm'` / version 1 / byteLength / featureTableJSONByteLength /
 *   featureTableBinaryByteLength / batchTableJSONByteLength / batchTableBinaryByteLength / **gltfFormat**。
 * - **gltfFormat：0 = UTF-8 URI 字符串（外链 glTF/GLB，相对 .i3dm 文件解析；尾部空格 0x20 补齐须去掉），
 *   1 = 内嵌二进制 glTF（GLB 紧随批次表；按 GLB 头 byteLength 取实际长度，不含尾部填充）**。
 *   （设计稿把 0/1 写反了，以规范为准。）
 * - 全局语义：`INSTANCES_LENGTH`（必填）、`RTC_CENTER` float32[3]、`QUANTIZED_VOLUME_OFFSET` /
 *   `QUANTIZED_VOLUME_SCALE` float32[3]（`POSITION_QUANTIZED` 时必填）、`EAST_NORTH_UP` boolean。
 * - 逐实例语义：`POSITION` float32[3] / `POSITION_QUANTIZED` uint16[3]（二者都有取高精度 `POSITION`）；
 *   `NORMAL_UP` + `NORMAL_RIGHT` float32[3]（正交基：x→right、y→up、z→right×up，转为四元数）/
 *   `NORMAL_UP_OCT32P` + `NORMAL_RIGHT_OCT32P` uint16[2]；`SCALE` float32；`SCALE_NON_UNIFORM` float32[3]
 *   （二者都有则都生效）；`BATCH_ID` uint8、uint16（缺省）或 uint32。
 * - 规范**没有** `ROTATION` 语义（设计稿列出的 ROTATION 不存在；朝向只由 NORMAL_* 给出）。
 * - 批次表长度：规范口径 i3dm 的 batchLength = 实例数；若数据给了非标准全局 `BATCH_LENGTH` 则以它为准。
 * - `RTC_CENTER` 已加进 `positions`（同 PntsDecoder 约定）；需要精度的上层（绝对 ECEF 变换）请用
 *   `localPositions`（未加 RTC 的实例局部坐标）在 f64 里自行 `rtcCenter + local`（`positions` / `rtcCenter` 仅为兼容）。
 * - `BATCH_ID` 每个值必须 `< batchLength`（越界抛错，防拾取按 batchId 索引批次表时串到相邻 feature）。
 */
import {
  type ExpandedBatchTable,
  type FeatureTableJson,
  type InputBuffer,
  checkBatchIdRange,
  checkExtensionsRequired,
  decodeOctNormal,
  getGlobalNumber,
  getGlobalVec3,
  getPropertyArray,
  parseBatchTable,
  parseTableJson,
  sliceTableBinary,
  toArrayBuffer,
} from './FeatureTable';

/** i3dm 解码结果（实例位置为瓦片局部坐标，单位米；positions 已含 RTC_CENTER 与反量化）。 */
export interface I3dmTile {
  /** 实例数（INSTANCES_LENGTH）。 */
  readonly instancesLength: number;
  /**
   * 每实例 3 个 float32 的瓦片局部位置（米）：反量化后、**未加 RTC_CENTER**。
   * 与 `positions` 等长；无 RTC_CENTER 时与 `positions` 是同一数组引用。
   * 绝对 ECEF 变换请用本字段在 f64 里加 `rtcCenter`，避免 f32 折叠误差。
   */
  readonly localPositions: Float32Array;
  /** 每实例 3 个 float32 的位置（米）= `localPositions + rtcCenter`（已加 RTC，兼容字段）。 */
  readonly positions: Float32Array;
  /** 相对中心平移 RTC_CENTER（已加进 positions）；未定义时 null。 */
  readonly rtcCenter: [number, number, number] | null;
  /** EAST_NORTH_UP 全局标志：为 true 且无逐实例朝向时，朝向取 WGS84 当地东-北-天。 */
  readonly eastNorthUp: boolean;
  /** 每实例四元数 [x, y, z, w]（由 NORMAL_UP / NORMAL_RIGHT 或 OCT32P 构造）；均未定义时 null。 */
  readonly rotations: Float32Array | null;
  /** 每实例 1 个 float32 的均匀缩放（SCALE）；未定义时 null。 */
  readonly scales: Float32Array | null;
  /** 每实例 3 个 float32 的非均匀缩放（SCALE_NON_UNIFORM）；未定义时 null。 */
  readonly scalesNonUniform: Float32Array | null;
  /** 每实例 batchId（BATCH_ID）；无则 null。 */
  readonly batchIds: Uint8Array | Uint16Array | Uint32Array | null;
  /** 批次表行数（非标准 BATCH_LENGTH 优先，否则 INSTANCES_LENGTH）；无 BATCH_ID 时 null。 */
  readonly batchLength: number | null;
  /** 展开后的批次表；无批次表 null。 */
  readonly batchTable: ExpandedBatchTable | null;
  /** glTF 字段形态：0 = 外链 URI，1 = 内嵌 GLB（规范 header.gltfFormat 语义）。 */
  readonly gltfFormat: 0 | 1;
  /** gltfFormat = 0 时的外链 URI（已去尾部空格）；否则 null。 */
  readonly gltfUri: string | null;
  /** gltfFormat = 1 时的内嵌 GLB 切片（按 GLB 头 byteLength 截取）；否则 null。 */
  readonly glb: ArrayBuffer | null;
  /** 原始特征表 JSON。 */
  readonly featureTableJson: FeatureTableJson;
}

const I3DM_MAGIC = 0x6d643369; // 'i3dm' 小端
const I3DM_HEADER_LENGTH = 32;
const GLB_MAGIC = 0x46546c67; // 'glTF' 小端

/**
 * 解码 i3dm 瓦片。
 *
 * 坏 magic / 版本不符 / 长度越界 / 缺必填字段 / 非法 gltfFormat / 未知 `extensionsRequired`
 * → 抛 `I3dmDecoder: ...`。
 */
export function parseI3dm(data: InputBuffer): I3dmTile {
  const buffer = toArrayBuffer(data);
  if (buffer.byteLength < I3DM_HEADER_LENGTH) {
    throw new Error(`I3dmDecoder: buffer too small (${buffer.byteLength}B) for an i3dm header`);
  }
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== I3DM_MAGIC) {
    throw new Error(`I3dmDecoder: bad magic 0x${magic.toString(16)} (expected 'i3dm')`);
  }
  const version = view.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`I3dmDecoder: unsupported i3dm version ${version}`);
  }
  const byteLength = view.getUint32(8, true);
  if (byteLength < I3DM_HEADER_LENGTH || byteLength > buffer.byteLength) {
    throw new Error(
      `I3dmDecoder: byteLength ${byteLength} out of range (buffer ${buffer.byteLength}B, header ${I3DM_HEADER_LENGTH}B)`
    );
  }
  const featureTableJsonLength = view.getUint32(12, true);
  const featureTableBinaryLength = view.getUint32(16, true);
  const batchTableJsonLength = view.getUint32(20, true);
  const batchTableBinaryLength = view.getUint32(24, true);
  const gltfFormatRaw = view.getUint32(28, true);
  if (gltfFormatRaw !== 0 && gltfFormatRaw !== 1) {
    throw new Error(`I3dmDecoder: unsupported gltfFormat ${gltfFormatRaw} (expected 0 = URI or 1 = embedded GLB)`);
  }
  const gltfFormat: 0 | 1 = gltfFormatRaw;
  if (batchTableJsonLength === 0 && batchTableBinaryLength !== 0) {
    throw new Error(
      `I3dmDecoder: batchTableBinaryByteLength ${batchTableBinaryLength} must be 0 ` +
        'when batchTableJSONByteLength is 0'
    );
  }

  const featureTableJsonStart = I3DM_HEADER_LENGTH;
  const featureTableBinaryStart = featureTableJsonStart + featureTableJsonLength;
  const batchTableJsonStart = featureTableBinaryStart + featureTableBinaryLength;
  const batchTableBinaryStart = batchTableJsonStart + batchTableJsonLength;
  const gltfStart = batchTableBinaryStart + batchTableBinaryLength;
  if (gltfStart > byteLength) {
    throw new Error(
      `I3dmDecoder: feature/batch table sections end at ${gltfStart}, beyond tile byteLength ${byteLength}`
    );
  }

  const featureTableJson = parseTableJson(buffer, featureTableJsonStart, featureTableJsonLength, 'I3dmDecoder');
  const featureTableBin = sliceTableBinary(buffer, featureTableBinaryStart, featureTableBinaryLength, 'I3dmDecoder');
  const batchTableJson =
    batchTableJsonLength > 0
      ? parseTableJson(buffer, batchTableJsonStart, batchTableJsonLength, 'I3dmDecoder')
      : null;
  const batchTableBin = sliceTableBinary(buffer, batchTableBinaryStart, batchTableBinaryLength, 'I3dmDecoder');

  checkExtensionsRequired(featureTableJson, [], 'I3dmDecoder');

  const { gltfUri, glb } = parseGltfField(buffer, view, gltfFormat, gltfStart, byteLength);

  const instancesLength = getGlobalNumber(featureTableJson, featureTableBin, 'INSTANCES_LENGTH');
  if (instancesLength === undefined) {
    throw new Error('I3dmDecoder: feature table is missing required INSTANCES_LENGTH');
  }

  const rtcCenter = getGlobalVec3(featureTableJson, featureTableBin, 'RTC_CENTER') ?? null;
  const { localPositions, positions } = decodeInstancePositions(
    featureTableJson,
    featureTableBin,
    instancesLength,
    rtcCenter
  );
  const rotations = decodeRotations(featureTableJson, featureTableBin, instancesLength);
  const scales = decodeFloatArray(featureTableJson, featureTableBin, 'SCALE', 1, instancesLength);
  const scalesNonUniform = decodeFloatArray(featureTableJson, featureTableBin, 'SCALE_NON_UNIFORM', 3, instancesLength);
  const { batchIds, batchLength } = decodeBatchIds(featureTableJson, featureTableBin, instancesLength);
  const batchCount = batchIds !== null && batchLength !== null ? batchLength : instancesLength;
  const batchTable = parseBatchTable(batchTableJson, batchTableBin, batchCount);
  const eastNorthUpRaw = featureTableJson.EAST_NORTH_UP;
  if (eastNorthUpRaw !== undefined && typeof eastNorthUpRaw !== 'boolean') {
    throw new Error('I3dmDecoder: EAST_NORTH_UP must be a boolean');
  }
  const eastNorthUp = eastNorthUpRaw === true;

  return {
    instancesLength,
    localPositions,
    positions,
    rtcCenter,
    eastNorthUp,
    rotations,
    scales,
    scalesNonUniform,
    batchIds,
    batchLength,
    batchTable,
    gltfFormat,
    gltfUri,
    glb,
    featureTableJson,
  };
}

type Vec3 = [number, number, number];

/** 解析 glTF 字段：format 1 = 内嵌 GLB 切片（按 GLB 头 byteLength）；format 0 = 去尾部空格的外链 URI。 */
function parseGltfField(
  buffer: ArrayBuffer,
  view: DataView,
  gltfFormat: 0 | 1,
  gltfStart: number,
  byteLength: number
): { gltfUri: string | null; glb: ArrayBuffer | null } {
  if (gltfFormat === 1) {
    if (gltfStart + 12 > byteLength) {
      throw new Error(
        `I3dmDecoder: embedded glTF truncated (need 12B GLB header at ${gltfStart}, tile byteLength ${byteLength})`
      );
    }
    const glbMagic = view.getUint32(gltfStart, true);
    if (glbMagic !== GLB_MAGIC) {
      throw new Error(`I3dmDecoder: gltfFormat=1 but embedded data has bad GLB magic 0x${glbMagic.toString(16)}`);
    }
    const glbLength = view.getUint32(gltfStart + 8, true);
    if (glbLength < 12 || gltfStart + glbLength > byteLength) {
      throw new Error(
        `I3dmDecoder: embedded GLB length ${glbLength} out of range (gltfStart ${gltfStart}, tile byteLength ${byteLength})`
      );
    }
    return { gltfUri: null, glb: buffer.slice(gltfStart, gltfStart + glbLength) };
  }
  const length = byteLength - gltfStart;
  if (length <= 0) {
    throw new Error('I3dmDecoder: gltfFormat=0 but the URI field is empty');
  }
  const raw = new Uint8Array(buffer, gltfStart, length);
  let end = raw.length;
  while (end > 0 && (raw[end - 1] === 0x20 || raw[end - 1] === 0x00)) end--;
  if (end === 0) {
    throw new Error('I3dmDecoder: gltfFormat=0 but the URI field is blank');
  }
  return { gltfUri: new TextDecoder().decode(raw.subarray(0, end)), glb: null };
}

function decodeInstancePositions(
  json: FeatureTableJson,
  bin: DataView | null,
  instancesLength: number,
  rtcCenter: Vec3 | null
): { localPositions: Float32Array; positions: Float32Array } {
  // 二者都有时取高精度 POSITION（规范）
  if (json.POSITION !== undefined) {
    const raw = getPropertyArray(json, bin, 'POSITION', 'FLOAT', 3, instancesLength);
    if (!(raw instanceof Float32Array)) {
      throw new Error('I3dmDecoder: POSITION must decode to float32[3]');
    }
    // raw 即局部坐标（零拷贝视图或内嵌数组转换结果）
    if (rtcCenter === null) return { localPositions: raw, positions: raw }; // 同一数组引用
    const positions = new Float32Array(raw.length);
    for (let i = 0; i < instancesLength; i++) {
      positions[i * 3] = raw[i * 3] + rtcCenter[0];
      positions[i * 3 + 1] = raw[i * 3 + 1] + rtcCenter[1];
      positions[i * 3 + 2] = raw[i * 3 + 2] + rtcCenter[2];
    }
    return { localPositions: raw, positions };
  }
  if (json.POSITION_QUANTIZED === undefined) {
    throw new Error('I3dmDecoder: feature table must define POSITION or POSITION_QUANTIZED');
  }
  const quantized = getPropertyArray(json, bin, 'POSITION_QUANTIZED', 'UNSIGNED_SHORT', 3, instancesLength);
  const offset = getGlobalVec3(json, bin, 'QUANTIZED_VOLUME_OFFSET');
  const scale = getGlobalVec3(json, bin, 'QUANTIZED_VOLUME_SCALE');
  if (offset === undefined || scale === undefined) {
    throw new Error('I3dmDecoder: POSITION_QUANTIZED requires QUANTIZED_VOLUME_OFFSET and QUANTIZED_VOLUME_SCALE');
  }
  if (!(quantized instanceof Uint16Array)) {
    throw new Error('I3dmDecoder: POSITION_QUANTIZED must decode to uint16[3]');
  }
  const localPositions = new Float32Array(instancesLength * 3);
  const positions = rtcCenter === null ? localPositions : new Float32Array(instancesLength * 3);
  const rtc = rtcCenter ?? [0, 0, 0];
  for (let i = 0; i < instancesLength; i++) {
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

/**
 * 逐实例朝向 → 四元数 [x, y, z, w]。
 * 规范：x→right、y→up、z→right×up；NORMAL_UP/NORMAL_RIGHT 成对必需，OCT32P 成对必需；
 * 高精度 NORMAL_* 与 OCT32P 并存时取 NORMAL_*。两者都无 → null。
 */
function decodeRotations(json: FeatureTableJson, bin: DataView | null, count: number): Float32Array | null {
  const hasPlain = json.NORMAL_UP !== undefined || json.NORMAL_RIGHT !== undefined;
  const hasOct = json.NORMAL_UP_OCT32P !== undefined || json.NORMAL_RIGHT_OCT32P !== undefined;
  if (!hasPlain && !hasOct) return null;
  if (hasPlain && (json.NORMAL_UP === undefined || json.NORMAL_RIGHT === undefined)) {
    throw new Error('I3dmDecoder: NORMAL_UP and NORMAL_RIGHT must be defined together');
  }
  if (hasOct && (json.NORMAL_UP_OCT32P === undefined || json.NORMAL_RIGHT_OCT32P === undefined)) {
    throw new Error('I3dmDecoder: NORMAL_UP_OCT32P and NORMAL_RIGHT_OCT32P must be defined together');
  }
  const out = new Float32Array(count * 4);
  if (hasPlain) {
    const up = getPropertyArray(json, bin, 'NORMAL_UP', 'FLOAT', 3, count);
    const right = getPropertyArray(json, bin, 'NORMAL_RIGHT', 'FLOAT', 3, count);
    if (!(up instanceof Float32Array) || !(right instanceof Float32Array)) {
      throw new Error('I3dmDecoder: NORMAL_UP / NORMAL_RIGHT must decode to float32[3]');
    }
    for (let i = 0; i < count; i++) writeQuaternionFromBasis(right, i * 3, up, i * 3, out, i * 4);
    return out;
  }
  const upPacked = getPropertyArray(json, bin, 'NORMAL_UP_OCT32P', 'UNSIGNED_SHORT', 2, count);
  const rightPacked = getPropertyArray(json, bin, 'NORMAL_RIGHT_OCT32P', 'UNSIGNED_SHORT', 2, count);
  if (!(upPacked instanceof Uint16Array) || !(rightPacked instanceof Uint16Array)) {
    throw new Error('I3dmDecoder: NORMAL_*_OCT32P must decode to uint16[2]');
  }
  const up: Vec3 = [0, 0, 0];
  const right: Vec3 = [0, 0, 0];
  for (let i = 0; i < count; i++) {
    const u = decodeOctNormal(upPacked[i * 2], upPacked[i * 2 + 1], 65535);
    const r = decodeOctNormal(rightPacked[i * 2], rightPacked[i * 2 + 1], 65535);
    up[0] = u[0]; up[1] = u[1]; up[2] = u[2];
    right[0] = r[0]; right[1] = r[1]; right[2] = r[2];
    writeQuaternionFromBasis(right, 0, up, 0, out, i * 4);
  }
  return out;
}

/**
 * 由正交基 (right, up) 写出单位四元数 (x, y, z, w)，存到 out[o..o+3]。
 * 先正交化：x = normalize(right)，z = normalize(right × up)，y = z × x（右手系）；
 * 旋转矩阵列 = [x, y, z]，按 Shepperd 法转四元数（同 CesiumJS Quaternion.fromRotationMatrix 口径）。
 */
function writeQuaternionFromBasis(
  right: ArrayLike<number>,
  r: number,
  up: ArrayLike<number>,
  u: number,
  out: Float32Array,
  o: number
): void {
  let rx = right[r];
  let ry = right[r + 1];
  let rz = right[r + 2];
  let len = Math.hypot(rx, ry, rz);
  if (len === 0) {
    throw new Error('I3dmDecoder: NORMAL_RIGHT is a zero-length vector');
  }
  rx /= len; ry /= len; rz /= len;
  const ux0 = up[u];
  const uy0 = up[u + 1];
  const uz0 = up[u + 2];
  let fx = ry * uz0 - rz * uy0;
  let fy = rz * ux0 - rx * uz0;
  let fz = rx * uy0 - ry * ux0;
  len = Math.hypot(fx, fy, fz);
  if (len === 0) {
    throw new Error('I3dmDecoder: NORMAL_UP and NORMAL_RIGHT are parallel; cannot build a rotation basis');
  }
  fx /= len; fy /= len; fz /= len;
  // y = forward × right（与给定 up 同向且严格正交）
  const ux = fy * rz - fz * ry;
  const uy = fz * rx - fx * rz;
  const uz = fx * ry - fy * rx;

  const m00 = rx, m01 = ux, m02 = fx;
  const m10 = ry, m11 = uy, m12 = fy;
  const m20 = rz, m21 = uz, m22 = fz;
  const trace = m00 + m11 + m22;
  let qx: number, qy: number, qz: number, qw: number;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    qw = 0.25 / s;
    qx = (m21 - m12) * s;
    qy = (m02 - m20) * s;
    qz = (m10 - m01) * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  const qLen = Math.hypot(qx, qy, qz, qw) || 1;
  out[o] = qx / qLen;
  out[o + 1] = qy / qLen;
  out[o + 2] = qz / qLen;
  out[o + 3] = qw / qLen;
}

function decodeFloatArray(
  json: FeatureTableJson,
  bin: DataView | null,
  name: string,
  componentCount: number,
  count: number
): Float32Array | null {
  if (json[name] === undefined) return null;
  const array = getPropertyArray(json, bin, name, 'FLOAT', componentCount, count);
  if (!(array instanceof Float32Array)) {
    throw new Error(`I3dmDecoder: ${name} must decode to float32[${componentCount}]`);
  }
  return array;
}

function decodeBatchIds(
  json: FeatureTableJson,
  bin: DataView | null,
  instancesLength: number
): { batchIds: Uint8Array | Uint16Array | Uint32Array | null; batchLength: number | null } {
  if (json.BATCH_ID === undefined) return { batchIds: null, batchLength: null };
  // 默认 UNSIGNED_SHORT；只允许 uint8 / uint16 / uint32（规范）
  const raw = getPropertyArray(json, bin, 'BATCH_ID', 'UNSIGNED_SHORT', 1, instancesLength);
  if (!(raw instanceof Uint8Array || raw instanceof Uint16Array || raw instanceof Uint32Array)) {
    throw new Error('I3dmDecoder: BATCH_ID componentType must be UNSIGNED_BYTE, UNSIGNED_SHORT or UNSIGNED_INT');
  }
  // 规范口径：i3dm 的 batchLength = 实例数；数据若给了 BATCH_LENGTH（非标准）则以它为准
  const batchLength = getGlobalNumber(json, bin, 'BATCH_LENGTH') ?? instancesLength;
  // batchId 必须 < batchLength（否则拾取索引会越出批次表 / 串到相邻 feature）
  checkBatchIdRange(raw, batchLength, 'I3dmDecoder');
  return { batchIds: raw, batchLength };
}

