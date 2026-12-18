/**
 * B3dmDecoder – 3DTiles b3dm 容器剥壳（Batched 3D Model）。
 *
 * ── 规范布局（3D Tiles 1.0 b3dm，2026-12-18 对照 CesiumGS/3d-tiles main 核实）──
 * | 偏移 | 长度 | 字段                            |
 * |------|------|---------------------------------|
 * | 0    | 4    | magic = 'b3dm' (0x6D643362)     |
 * | 4    | 4    | version = 1 (u32)               |
 * | 8    | 4    | byteLength（整瓦片字节数）       |
 * | 12   | 4    | featureTableJSONByteLength      |
 * | 16   | 4    | featureTableBinaryByteLength    |
 * | 20   | 4    | batchTableJSONByteLength        |
 * | 24   | 4    | batchTableBinaryByteLength      |
 * | 28   | ..   | featureTableJson + featureTableBin
 *              + batchTableJson + batchTableBin + GLB |
 * 头内**没有** gltfFormat 字段（只有 i3dm 头有）；GLB 载荷长度以 GLB 头偏移 8 的
 * length 字段为准（切片不含瓦片尾部 8 字节对齐填充的 0 字节）。
 *
 * ── 旧布局（仓内历史夹具 / 已提交的 sample-city 数据）──
 * | 8 | ftJsonLen | 12 | ftBinLen | 16 | btJsonLen | 20 | btBinLen | 24 | gltfFormat = 0 |
 * 旧布局缺 byteLength 字段，把四段表长整体前移了 4 字节。本模块**自动兼容**：
 *
 * ── 布局探测（为什么这样判）──
 * 1. 规范布局：`byteLength@8 ∈ [28, buffer]` 且四段表累加出的 `glbOffset` 不越界，
 *    `glbOffset` 处 4 字节 magic == `'glTF'`（末尾不足 4 字节视为截断同时拒绝），
 *    且特征表 JSON 可解析（为空也算合法）；
 * 2. 不通过再试旧布局：`gltfFormat@24 == 0`、表长不越界、同样做 magic（末尾不足
 *    4 字节的截断缓冲跳过 magic 校验，保留「偏移仍合法」的旧语义）与 JSON 校验；
 * 3. 两者都不成立 → 抛 `B3dmDecoder: unrecognized b3dm header layout`（附各自失败原因）。
 *
 * 为什么不可能误判：规范布局把 `byteLength` 当 ftJsonLen 解读时，旧偏移恒为
 * `28 + byteLength + ftJsonLen·… > byteLength`，必然越界；反向（旧布局被当规范）
 * 要么 `ftJsonLen < 28` 立刻被拒，要么 glbOffset 落在特征表 JSON 文本中间、magic
 * 与 JSON 双校验失败。真实世界数据里特征表 JSON 有时带尾部 0 填充；读取时同时
 * 容忍尾部 0x20 空格与 0x00。
 *
 * ── byteLength 容错（校验但不致死）──
 * 规范要求 `byteLength@8 == 文件字节数`。若二者不等（截断 / 多带尾部字节），本模块
 * `console.warn` 一次（同一 buffer 只警告一次）并把逻辑末尾夹到 `buffer.byteLength`；
 * 不因该字段单独抛错——GLB 自身按头内 length 截取，真正截断的数据由
 * `GltfLoader.parseGlbBuffer` 抛错（调用方计入 failed）。
 */

/** RTC_CENTER 结果（b3dm 局部坐标系，单位米）。 */
export interface RtcCenter {
  x: number;
  y: number;
  z: number;
}

/** b3dm 头布局：`'spec'` = 3D Tiles 1.0 规范（byteLength@8）；`'legacy'` = 仓内旧夹具（ftJson@8 …）。 */
export type B3dmHeaderLayout = 'spec' | 'legacy';

/** 解析后的 b3dm 头（各段偏移 / 长度 + 判定的布局）。 */
export interface B3dmHeader {
  /** 判定的头布局。 */
  readonly layout: B3dmHeaderLayout;
  /** 瓦片逻辑字节数（规范：header.byteLength；旧布局：buffer.byteLength）。 */
  readonly byteLength: number;
  /** 特征表 JSON 起始偏移（恒 28）。 */
  readonly featureTableJsonOffset: number;
  readonly featureTableJsonLength: number;
  readonly featureTableBinaryOffset: number;
  readonly featureTableBinaryLength: number;
  readonly batchTableJsonOffset: number;
  readonly batchTableJsonLength: number;
  readonly batchTableBinaryOffset: number;
  readonly batchTableBinaryLength: number;
  /** 内嵌 GLB 起始偏移（= 28 + 四段表长度之和；规范要求 8 字节对齐）。 */
  readonly glbOffset: number;
}

const HEADER_LENGTH = 28;
const B3DM_MAGIC = 0x6d643362; // 'b3dm' 小端
const GLB_MAGIC = 0x46546c67; // 'glTF' 小端
const FLOAT32_SIZE = 4;
const GLB_HEADER_LENGTH = 12;

/** 已警告过 byteLength 不一致的 buffer（同一 buffer 只警告一次，避免多层调用刷屏）。 */
const warnedLengthMismatch = new WeakSet<ArrayBuffer>();

type LayoutAttempt =
  | { readonly ok: true; readonly header: B3dmHeader }
  | { readonly ok: false; readonly reason: string };

/** 读表 JSON 字节：去尾部 0x20 空格 / 0x00 后 JSON.parse；空 → {}；根不是对象 / 非法 JSON → 抛错。 */
function parseTableJsonBytes(bytes: Uint8Array): Record<string, unknown> {
  let end = bytes.length;
  while (end > 0 && (bytes[end - 1] === 0x20 || bytes[end - 1] === 0x00)) end--;
  if (end === 0) return {};
  const parsed: unknown = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('table JSON root must be an object');
  }
  return parsed as Record<string, unknown>;
}

/** 试一种布局：结构 + 边界 + GLB magic + 特征表 JSON 可解析；失败给出人类可读原因。 */
function tryLayout(buffer: ArrayBuffer, view: DataView, layout: B3dmHeaderLayout): LayoutAttempt {
  let byteLength: number;
  let ftJsonLen: number;
  let ftBinLen: number;
  let btJsonLen: number;
  let btBinLen: number;

  if (layout === 'spec') {
    byteLength = view.getUint32(8, true);
    if (byteLength < HEADER_LENGTH) {
      return { ok: false, reason: `byteLength@8 = ${byteLength} < ${HEADER_LENGTH}` };
    }
    ftJsonLen = view.getUint32(12, true);
    ftBinLen = view.getUint32(16, true);
    btJsonLen = view.getUint32(20, true);
    btBinLen = view.getUint32(24, true);
  } else {
    const gltfFormat = view.getUint32(24, true);
    if (gltfFormat !== 0) {
      return { ok: false, reason: `gltfFormat@24 = ${gltfFormat} (only embedded GLB = 0)` };
    }
    ftJsonLen = view.getUint32(8, true);
    ftBinLen = view.getUint32(12, true);
    btJsonLen = view.getUint32(16, true);
    btBinLen = view.getUint32(20, true);
    byteLength = buffer.byteLength;
  }

  const featureTableJsonOffset = HEADER_LENGTH;
  const featureTableBinaryOffset = featureTableJsonOffset + ftJsonLen;
  const batchTableJsonOffset = featureTableBinaryOffset + ftBinLen;
  const batchTableBinaryOffset = batchTableJsonOffset + btJsonLen;
  const glbOffset = batchTableBinaryOffset + btBinLen;
  // 逻辑末尾：规范用 byteLength，但截断文件以实际长度为上限（不因该字段单独抛错）
  const end = layout === 'spec' ? Math.min(byteLength, buffer.byteLength) : buffer.byteLength;
  if (glbOffset > end) {
    const bound = layout === 'spec' ? `byteLength ${byteLength}` : `buffer size ${buffer.byteLength}`;
    return { ok: false, reason: `GLB offset ${glbOffset} exceeds ${bound} (truncated b3dm?)` };
  }
  // GLB magic 校验：末尾不足 4 字节时规范布局直接拒绝；旧布局保留截断偏移语义（旧测试「偏移仍合法」）
  if (glbOffset + 4 <= buffer.byteLength) {
    const magic = view.getUint32(glbOffset, true);
    if (magic !== GLB_MAGIC) {
      return { ok: false, reason: `no glTF magic at GLB offset ${glbOffset} (got 0x${magic.toString(16)})` };
    }
  } else if (layout === 'spec') {
    return { ok: false, reason: `GLB header at ${glbOffset} is truncated` };
  }
  // 特征表 JSON 可解析（空也算合法）：防止把另一布局的表区错位读成「看似合理」的 glbOffset
  if (ftJsonLen > 0 && featureTableJsonOffset + ftJsonLen <= buffer.byteLength) {
    try {
      parseTableJsonBytes(new Uint8Array(buffer, featureTableJsonOffset, ftJsonLen));
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      return { ok: false, reason: `feature table JSON is not parseable (${reason})` };
    }
  } else if (ftJsonLen > 0) {
    return { ok: false, reason: `feature table JSON [${featureTableJsonOffset}, ${featureTableJsonOffset + ftJsonLen}) is truncated` };
  }

  return {
    ok: true,
    header: {
      layout,
      byteLength,
      featureTableJsonOffset,
      featureTableJsonLength: ftJsonLen,
      featureTableBinaryOffset,
      featureTableBinaryLength: ftBinLen,
      batchTableJsonOffset,
      batchTableJsonLength: btJsonLen,
      batchTableBinaryOffset,
      batchTableBinaryLength: btBinLen,
      glbOffset,
    },
  };
}

/**
 * 读 b3dm 头并判定布局（规范优先、旧布局兼容，见文件头「布局探测」）。
 *
 * @throws 坏 magic / version ≠ 1 / 两种布局都不成立（附各自失败原因）。
 */
export function readB3dmHeader(buffer: ArrayBuffer): B3dmHeader {
  if (buffer.byteLength < HEADER_LENGTH) {
    throw new Error(`B3dmDecoder: buffer too small (${buffer.byteLength}B) for a b3dm header`);
  }
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== B3DM_MAGIC) {
    throw new Error(`B3dmDecoder: bad magic 0x${magic.toString(16)} (expected 'b3dm')`);
  }
  const version = view.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`B3dmDecoder: unsupported b3dm version ${version}`);
  }

  const spec = tryLayout(buffer, view, 'spec');
  if (spec.ok) return warnIfLengthMismatch(buffer, spec.header);
  const legacy = tryLayout(buffer, view, 'legacy');
  if (legacy.ok) return warnIfLengthMismatch(buffer, legacy.header);

  throw new Error(
    `B3dmDecoder: unrecognized b3dm header layout ` +
      `(spec: ${spec.reason}; legacy: ${legacy.reason})`
  );
}

/** 判定 b3dm 头布局（'spec' | 'legacy'）；坏头直接抛错。 */
export function detectB3dmLayout(buffer: ArrayBuffer): B3dmHeaderLayout {
  return readB3dmHeader(buffer).layout;
}

/** 规范要求 byteLength == 文件字节数；不符只 warn 一次（容错策略见文件头）。 */
function warnIfLengthMismatch(buffer: ArrayBuffer, header: B3dmHeader): B3dmHeader {
  if (header.byteLength !== buffer.byteLength) {
    if (!warnedLengthMismatch.has(buffer)) {
      warnedLengthMismatch.add(buffer);
      console.warn(
        `B3dmDecoder: byteLength ${header.byteLength} does not match buffer size ${buffer.byteLength} ` +
          `(layout=${header.layout}); using ${Math.min(header.byteLength, buffer.byteLength)}B as tile end`
      );
    }
  }
  return header;
}

/**
 * 解析 28B 头并返回 GLB 起始偏移（= 28 + 四段表长度之和；规范布局含 byteLength@8）。
 * 布局自动判定（规范优先、旧布局兼容）；坏 magic / version / 无法识别的布局抛错
 * （调用方捕获后计入 failed，单瓦片失败不炸整树）。
 */
export function computeGlbOffset(buffer: ArrayBuffer): number {
  return readB3dmHeader(buffer).glbOffset;
}

/**
 * 剥壳：返回 b3dm 内嵌 GLB 的 ArrayBuffer 拷贝切片。
 * 切片长度以 GLB 头偏移 8 的 length 字段为准（剔除瓦片尾部 8 字节对齐的填充 0 字节——
 * `GltfLoader._parseGlbHeader` 按 chunk 遍历，尾部填充会让它越界抛错）。
 * 若 length 字段越界（截断），退回「切到瓦片逻辑末尾」并 warn。
 */
export function extractGlb(buffer: ArrayBuffer): ArrayBuffer {
  const header = readB3dmHeader(buffer);
  const start = header.glbOffset;
  const end = Math.min(header.byteLength, buffer.byteLength);
  if (start >= end) return buffer.slice(start, end);
  if (start + GLB_HEADER_LENGTH <= end) {
    const glbLength = new DataView(buffer).getUint32(start + 8, true);
    if (glbLength >= GLB_HEADER_LENGTH && start + glbLength <= end) {
      return buffer.slice(start, start + glbLength);
    }
    console.warn(
      `B3dmDecoder: GLB length ${glbLength} at offset ${start} out of range (tile end ${end}); ` +
        'slicing to the tile end'
    );
  }
  return buffer.slice(start, end);
}

/** 解析特征表 JSON（按判定出的布局取长度；去尾部空格 / 0 填充后 JSON.parse）。 */
export function parseFeatureTableJson(buffer: ArrayBuffer): Record<string, unknown> {
  const header = readB3dmHeader(buffer);
  if (header.featureTableJsonLength === 0) return {};
  const bytes = new Uint8Array(buffer, header.featureTableJsonOffset, header.featureTableJsonLength);
  return parseTableJsonBytes(bytes);
}

/**
 * 解析 RTC_CENTER（b3dm 局部平移，单位米）；不存在时返回 null。
 *
 * 三种写法（按优先级）：
 * 1. 规范内嵌：`"RTC_CENTER": [x, y, z]`（3 个有限数）→ 直接使用；
 * 2. 规范二进制引用：`"RTC_CENTER": { "byteOffset": n }` → 特征表二进制区偏移 n 处读
 *    float32×3（越界 / 无二进制区 → console.error + null）；
 * 3. 旧夹具写法（兼容仓内历史 b3dm）：`"RTC_CENTER": [1]` 表示 1 个 VEC3，按特征表 JSON
 *    键插入顺序在二进制区累积偏移（非 RTC 的数组属性保守按 VEC3 FLOAT32 推进）——
 *    与旧实现逐值一致。
 */
export function parseRtcCenter(buffer: ArrayBuffer): RtcCenter | null {
  let header: B3dmHeader;
  let json: Record<string, unknown>;
  try {
    header = readB3dmHeader(buffer);
    json = parseFeatureTableJson(buffer);
  } catch (error) {
    console.error('B3dmDecoder: feature table JSON parse failed', error);
    return null;
  }

  const entry = json.RTC_CENTER;
  if (entry === undefined || entry === null) return null;

  // ① 规范内嵌 [x, y, z]
  if (Array.isArray(entry)) {
    if (entry.length === 3 && entry.every((v) => typeof v === 'number' && Number.isFinite(v))) {
      return { x: entry[0] as number, y: entry[1] as number, z: entry[2] as number };
    }
    // ③ 旧夹具 [count] 累积偏移
    return readLegacyBinaryRtc(json, header, buffer);
  }

  // ② 规范二进制引用 { byteOffset }
  if (typeof entry === 'object') {
    const ref = entry as Record<string, unknown>;
    const byteOffset = ref.byteOffset;
    if (typeof byteOffset !== 'number' || !Number.isInteger(byteOffset) || byteOffset < 0) {
      console.error('B3dmDecoder: RTC_CENTER binary reference is missing a valid byteOffset');
      return null;
    }
    const byteLength = 3 * FLOAT32_SIZE;
    if (byteOffset + byteLength > header.featureTableBinaryLength) {
      console.error('B3dmDecoder: RTC_CENTER exceeds feature table binary');
      return null;
    }
    return readVec3At(buffer, header.featureTableBinaryOffset + byteOffset);
  }

  console.error('B3dmDecoder: RTC_CENTER has an unsupported value type');
  return null;
}

/** 旧夹具 `[count]` 约定：按 JSON 键插入顺序累积二进制偏移，命中 RTC_CENTER 即读。 */
function readLegacyBinaryRtc(
  json: Record<string, unknown>,
  header: B3dmHeader,
  buffer: ArrayBuffer
): RtcCenter | null {
  let offset = 0;
  for (const [key, value] of Object.entries(json)) {
    if (!Array.isArray(value)) continue; // 纯 JSON 标量 / 二进制引用对象不占（旧约定下的）偏移
    const count = Number(value[0]) || 0;
    if (key === 'RTC_CENTER') {
      const byteLength = 3 * FLOAT32_SIZE;
      if (offset + byteLength > header.featureTableBinaryLength) {
        console.error('B3dmDecoder: RTC_CENTER exceeds feature table binary');
        return null;
      }
      return readVec3At(buffer, header.featureTableBinaryOffset + offset);
    }
    offset += count * 3 * FLOAT32_SIZE; // 保守按 VEC3 FLOAT32 推进旧约定偏移
  }
  return null;
}

/** 在指定字节偏移读 3 个 float32（小端，不依赖对齐）。 */
function readVec3At(buffer: ArrayBuffer, offset: number): RtcCenter {
  const view = new DataView(buffer);
  return {
    x: view.getFloat32(offset, true),
    y: view.getFloat32(offset + FLOAT32_SIZE, true),
    z: view.getFloat32(offset + 2 * FLOAT32_SIZE, true),
  };
}

/** 展开后的批次表：属性名 → 每批次值数组。 */
export type ExpandedBatchTable = Record<string, unknown[]>;

/**
 * 解析并展开 batch table（P1-E feature 挑拣）：
 *
 * - JSON 数组属性 → 原样取列；
 * - 二进制属性 `{byteOffset, type, componentType}` → 从 batchTableBinary
 *   按分量类型读出 batchCount 个值（SCALAR→number、VECN→number[]、STRING→UTF-8 字符串）；
 *   `componentType` 同时接受规范字符串名（`FLOAT` / `DOUBLE` / `UNSIGNED_SHORT` …）与
 *   仓内旧夹具的 glTF 数字码（5126 / 5123 …），缺省 = FLOAT；
 * - `batchCount = 0` / 头无法解析 / JSON 解析失败 / 无表 → null（tile 级降级）。
 *
 * @param buffer     完整 b3dm ArrayBuffer
 * @param batchCount BATCH_LENGTH（0 或缺失时返回 null）
 */
export function parseBatchTable(
  buffer: ArrayBuffer,
  batchCount: number
): ExpandedBatchTable | null {
  if (!Number.isFinite(batchCount) || batchCount <= 0) return null;
  let header: B3dmHeader;
  try {
    header = readB3dmHeader(buffer);
  } catch (error) {
    console.error('B3dmDecoder: batch table header parse failed', error);
    return null;
  }
  if (header.batchTableJsonLength === 0) return null;

  let json: Record<string, unknown>;
  try {
    json = parseTableJsonBytes(
      new Uint8Array(buffer, header.batchTableJsonOffset, header.batchTableJsonLength)
    );
  } catch (error) {
    console.error('B3dmDecoder: batch table JSON parse failed', error);
    return null;
  }

  const bin =
    header.batchTableBinaryLength > 0
      ? new DataView(buffer, header.batchTableBinaryOffset, header.batchTableBinaryLength)
      : null;
  const table: ExpandedBatchTable = {};
  for (const [name, value] of Object.entries(json)) {
    if (name === 'extensions' || name === 'extras') continue;
    if (Array.isArray(value)) {
      table[name] = value;
      continue;
    }
    if (value && typeof value === 'object' && bin) {
      const column = readBinaryBatchProperty(value as Record<string, unknown>, bin, batchCount);
      if (column) table[name] = column;
    }
  }
  return table;
}

/** glTF 数字分量码 → 字节数（旧夹具写法）。 */
const COMPONENT_BYTES: Record<number, number> = {
  5120: 1, // BYTE
  5121: 1, // UNSIGNED_BYTE
  5122: 2, // SHORT
  5123: 2, // UNSIGNED_SHORT
  5125: 4, // UNSIGNED_INT
  5126: 4, // FLOAT
};

/** Batch Table 规范字符串分量名 → 字节数。 */
const COMPONENT_BYTES_BY_NAME: Record<string, number> = {
  BYTE: 1,
  UNSIGNED_BYTE: 1,
  SHORT: 2,
  UNSIGNED_SHORT: 2,
  INT: 4,
  UNSIGNED_INT: 4,
  FLOAT: 4,
  DOUBLE: 8,
};

const TYPE_COUNT: Record<string, number> = {
  SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4,
};

/** 读一个二进制批次属性列为 batchCount 个 JS 值；非法定义返回 null。 */
function readBinaryBatchProperty(
  def: Record<string, unknown>,
  bin: DataView,
  batchCount: number
): unknown[] | null {
  const byteOffset = Number(def.byteOffset);
  const type = typeof def.type === 'string' ? def.type : 'SCALAR';
  const componentType = def.componentType === undefined ? 5126 : def.componentType;
  if (!Number.isFinite(byteOffset) || byteOffset < 0) return null;
  if (type === 'STRING') {
    // 字符串列：每批一段 NUL 结尾 UTF-8（spec 允许定长/变长，取 NUL 终止读法）
    const out: string[] = [];
    for (let b = 0; b < batchCount; b++) {
      let end = byteOffset;
      while (end < bin.byteLength && bin.getUint8(end) !== 0) end++;
      out.push(new TextDecoder().decode(new Uint8Array(bin.buffer, bin.byteOffset + byteOffset, end - byteOffset)));
    }
    return out;
  }
  const components = TYPE_COUNT[type];
  if (!components) return null;
  const bytes = resolveComponentBytes(componentType);
  if (bytes === null) return null;
  const out: unknown[] = [];
  for (let b = 0; b < batchCount; b++) {
    const values: number[] = [];
    for (let c = 0; c < components; c++) {
      const o = byteOffset + (b * components + c) * bytes;
      if (o + bytes > bin.byteLength) return null; // 越界：整列丢弃
      values.push(readComponent(bin, o, componentType));
    }
    out.push(components === 1 ? values[0] : values);
  }
  return out;
}

/** 分量类型（数字码或规范字符串名）→ 字节数；不认识返回 null。 */
function resolveComponentBytes(componentType: unknown): number | null {
  if (typeof componentType === 'number') {
    return Object.prototype.hasOwnProperty.call(COMPONENT_BYTES, componentType)
      ? COMPONENT_BYTES[componentType]
      : null;
  }
  if (typeof componentType === 'string' && Object.prototype.hasOwnProperty.call(COMPONENT_BYTES_BY_NAME, componentType)) {
    return COMPONENT_BYTES_BY_NAME[componentType];
  }
  return null;
}

function readComponent(bin: DataView, offset: number, componentType: unknown): number {
  if (typeof componentType === 'string') {
    switch (componentType) {
      case 'BYTE': return bin.getInt8(offset);
      case 'UNSIGNED_BYTE': return bin.getUint8(offset);
      case 'SHORT': return bin.getInt16(offset, true);
      case 'UNSIGNED_SHORT': return bin.getUint16(offset, true);
      case 'INT': return bin.getInt32(offset, true);
      case 'UNSIGNED_INT': return bin.getUint32(offset, true);
      case 'DOUBLE': return bin.getFloat64(offset, true);
      default: return bin.getFloat32(offset, true);
    }
  }
  const code = typeof componentType === 'number' ? componentType : -1;
  switch (code) {
    case 5120: return bin.getInt8(offset);
    case 5121: return bin.getUint8(offset);
    case 5122: return bin.getInt16(offset, true);
    case 5123: return bin.getUint16(offset, true);
    case 5125: return bin.getUint32(offset, true);
    default:   return bin.getFloat32(offset, true);
  }
}
