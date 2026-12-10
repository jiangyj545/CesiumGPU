// 移植自 sparkjsdev/radix `src/core/ply.ts`，MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.
/**
 * 标准 3DGS PLY 解析器（Task 3）：把 binary_little_endian / ascii PLY 解成 SplatData。
 *
 * 与 Radix 的差异（均为收窄，标准 3DGS 文件行为一致）：
 * - 只支持标准 3DGS 必需属性（x/y/z、scale、rot、opacity、f_dc），Radix 另
 *   支持点云 PLY 与压缩 PLY；
 * - binary_big_endian 直接抛错；属性类型只收 float/double/uchar/int/uint。
 * - ascii 路径为新增（Radix ply.ts 不收 ascii），算式与二进制路径共用。
 * - 每解码 65536 个高斯让出事件循环并回调 onProgress(done, total)。
 */

import { buildSplatData, type SplatData, type SplatDecodeOptions, type SplatShDegree } from './SplatData';

/** 每解码多少个高斯让出一次事件循环并回调 onProgress。 */
const PROGRESS_TICK = 65536;
/** 基色 = 0.5 + SH_C0 · f_dc（与 Radix 同值）。 */
const SH_C0 = 0.28209479177387814;
/** 头部扫描窗口（字节）。 */
const HEADER_MAX_BYTES = 64 * 1024;

/** 标准 3DGS PLY 顶点必需属性（Radix ply.ts:116-131 的 standard 列表）。 */
const REQUIRED_PROPS: readonly string[] = [
  'x', 'y', 'z',
  'scale_0', 'scale_1', 'scale_2',
  'rot_0', 'rot_1', 'rot_2', 'rot_3',
  'opacity',
  'f_dc_0', 'f_dc_1', 'f_dc_2',
];

/** PLY 文件格式。 */
export type SplatPlyFormat = 'ascii' | 'binary_little_endian' | 'binary_big_endian';

export interface SplatPlyHeader {
  format: SplatPlyFormat;
  vertexCount: number;
  properties: string[];
  shDegree: SplatShDegree;
  headerBytes: number;
}

/** 单属性：按名字定位，offset = 属性在记录内的字节偏移。 */
interface PlyProperty {
  name: string;
  type: string;
  offset: number;
}

/** 单 element：定长记录属性表 + 记录字节数；hasList 标记 list 属性。 */
interface PlyElement {
  name: string;
  count: number;
  properties: PlyProperty[];
  recordSize: number;
  hasList: boolean;
}

/** 头解析完整产物（对外只暴露 SplatPlyHeader 五字段）。 */
interface ParsedHead extends SplatPlyHeader {
  vertex: PlyElement;
  elements: PlyElement[];
  shRest: number;
}

/** 解析头文本（`ply` 到 `end_header` 行含行尾），抛 /ply/ /end_header/ /opacity/ /类型/。 */
export function readSplatPlyHeader(head: string): SplatPlyHeader {
  const p = parsePlyHead(head);
  return { format: p.format, vertexCount: p.vertexCount, properties: p.properties, shDegree: p.shDegree, headerBytes: p.headerBytes };
}

/** 逐行解析头；类型不在 PLY_TYPES 里的 property、缺 format / vertex / 必需属性都抛错。 */
function parsePlyHead(head: string): ParsedHead {
  if (!head.startsWith('ply')) throw new Error('PLY 文件头必须以 "ply" 开头');
  if (!/end_header\r?\n/.test(head)) throw new Error('PLY 文件头缺少 end_header 行');
  const headerBytes = new TextEncoder().encode(head).byteLength;
  let format: SplatPlyFormat | null = null;
  const elements: PlyElement[] = [];
  for (const line of head.split(/\r?\n/)) {
    const f = line.trim().split(/\s+/);
    if (f[0] === 'end_header') break;
    if (f[0] === 'format') {
      if (f[1] !== 'ascii' && f[1] !== 'binary_little_endian' && f[1] !== 'binary_big_endian') {
        throw new Error(`不支持的 PLY 格式: ${f[1]}`);
      }
      format = f[1];
    } else if (f[0] === 'element') {
      // I2：计数必须是非负安全整数，否则 Number() 得 NaN 会静默产出空数据、报错拖到 SplatPass
      const raw = f[2];
      const count = Number(raw);
      if (!Number.isSafeInteger(count) || count < 0) {
        throw new Error(`PLY element ${f[1]} 的数量 "${raw}" 不是非负安全整数`);
      }
      elements.push({ name: f[1] as string, count, properties: [], recordSize: 0, hasList: false });
    } else if (f[0] === 'property') {
      const el = elements[elements.length - 1];
      if (el === undefined) throw new Error('PLY property 出现在任何 element 之前');
      if (f[1] === 'list') {
        el.hasList = true;
      } else {
        const size = PLY_TYPES[f[1]];
        if (size === undefined) throw new Error(`不支持的 PLY 属性类型: ${f[1]}`);
        el.properties.push({ name: f[2], type: f[1], offset: el.recordSize });
        el.recordSize += size;
      }
    }
  }
  if (format === null) throw new Error('PLY 文件头缺少 format 行');
  const vertex = elements.find((e) => e.name === 'vertex');
  if (vertex === undefined) throw new Error('PLY 文件缺少 vertex element');
  const missing = REQUIRED_PROPS.filter((n) => !vertex.properties.some((p) => p.name === n));
  if (missing.length > 0) throw new Error(`PLY vertex 缺少必需属性: ${missing.join(', ')}`);
  if (vertex.hasList) throw new Error('PLY vertex element 不支持列表属性');
  let shRest = 0;
  while (vertex.properties.some((p) => p.name === `f_rest_${shRest}`)) shRest += 1;
  // 阶数阈值照抄 Radix ply.ts:611-621 的 shDegree
  const shDegree = (shRest >= 72 ? 4 : shRest >= 45 ? 3 : shRest >= 24 ? 2 : shRest > 0 ? 1 : 0) as SplatShDegree;
  return { format, vertexCount: vertex.count, properties: vertex.properties.map((p) => p.name), shDegree, headerBytes, vertex, elements, shRest };
}

/** PLY_TYPES 表（支持的类型 → 字节数；表外类型在 parsePlyHead 抛错）。 */
const PLY_TYPES: Readonly<Record<string, number>> = {
  float: 4,
  double: 8,
  uchar: 1,
  int: 4,
  uint: 4,
};

/** 从字节流截出头文本（`ply` → `end_header` 行含行尾；\r?\n 均可），窗口 64 KB。 */
function extractHead(bytes: Uint8Array): string {
  const text = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.byteLength, HEADER_MAX_BYTES)));
  if (!text.startsWith('ply')) throw new Error('PLY 文件头必须以 "ply" 开头');
  const m = /end_header\r?\n/.exec(text);
  if (m === null) throw new Error('PLY 文件头缺少 end_header 行');
  return text.slice(0, m.index + m[0].length);
}

/** 二进制读函数：`base + splat·记录宽 + 属性偏移` 处按类型取数（仅 little-endian）。 */
type SplatPropReader = (splat: number) => number;

function makeBinaryReader(view: DataView, prop: PlyProperty, dataOffset: number, recordSize: number): SplatPropReader {
  const { offset, type } = prop;
  switch (type) {
    case 'float': return (s) => view.getFloat32(dataOffset + s * recordSize + offset, true);
    case 'double': return (s) => view.getFloat64(dataOffset + s * recordSize + offset, true);
    case 'uchar': return (s) => view.getUint8(dataOffset + s * recordSize + offset);
    case 'int': return (s) => view.getInt32(dataOffset + s * recordSize + offset, true);
    case 'uint': return (s) => view.getUint32(dataOffset + s * recordSize + offset, true);
  }
  throw new Error(`不支持的 PLY 属性类型: ${type}`);
}

/**
 * 解析标准 3DGS PLY：binary_little_endian / ascii → SplatData。
 * 属性按名字定位（与文件内出现顺序无关）；球谐阶数被 options.maxShDegree 封顶
 * （缺省 min(文件阶数, 3)），丢掉的高阶带不进 sh；每 65536 个高斯让出一次事件循环。
 */
export async function parseSplatPly(buffer: ArrayBuffer, options?: SplatDecodeOptions): Promise<SplatData> {
  const bytes = new Uint8Array(buffer);
  const head = extractHead(bytes);
  const parsed = parsePlyHead(head);
  const { format, headerBytes, vertex, elements, shRest } = parsed;
  if (format === 'binary_big_endian') throw new Error('暂不支持 binary_big_endian 的 PLY 文件');
  const count = vertex.count;
  const cap = options?.maxShDegree ?? Math.min(parsed.shDegree, 3);
  const degree = Math.min(parsed.shDegree, cap) as SplatShDegree;

  // —— 按名字定位每个属性的读函数（ascii 按 token 下标，binary 按字节偏移）——
  const ascii = format === 'ascii';
  let dataOffset = headerBytes;
  let tokenBase = 0;
  let tokens: string[] = [];
  if (ascii) {
    tokens = new TextDecoder().decode(bytes.subarray(headerBytes)).trim().split(/\s+/);
    for (const e of elements) {
      if (e === vertex) break;
      tokenBase += e.count * e.properties.length;
    }
  } else {
    for (const e of elements) {
      if (e === vertex) break;
      if (e.hasList) throw new Error(`PLY vertex 之前的 ${e.name} element 含列表属性，暂不支持`);
      dataOffset += e.count * e.recordSize;
    }
  }

  const view = ascii ? null : new DataView(buffer);
  const read = new Map<string, SplatPropReader>();
  const props = vertex.properties;
  for (let j = 0; j < props.length; j++) {
    const p = props[j];
    read.set(p.name, ascii
      ? (s) => Number(tokens[tokenBase + s * props.length + j])
      : makeBinaryReader(view!, p, dataOffset, vertex.recordSize));
  }
  const readerFor = (name: string): SplatPropReader => {
    const r = read.get(name);
    if (r === undefined) throw new Error(`PLY vertex 缺少属性 ${name}`);
    return r;
  };

  // 截断检查：数据段必须容纳 vertex 的全部记录（binary 按字节、ascii 按 token 数）
  if (ascii) {
    const need = tokenBase + count * props.length;
    if (need > tokens.length) throw new Error(`PLY ascii 数据段被截断（unexpected end）：需要 ${need} 个值，实际 ${tokens.length} 个`);
  } else if (dataOffset + count * vertex.recordSize > bytes.byteLength) {
    throw new Error(`PLY 数据段被截断（unexpected end）：需要 ${dataOffset + count * vertex.recordSize} 字节，实际 ${bytes.byteLength} 字节`);
  }

  // 解码循环（算式与 Radix ply.ts:203-215 逐行对齐）
  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const rgb = new Float32Array(count * 3);
  const opacity = new Float32Array(count);
  const kept = 3 * ((degree + 1) ** 2 - 1);
  const shOut = degree > 0 ? new Float32Array(count * kept) : null;
  const restReaders = Array.from({ length: kept }, (_, v) => readerFor(`f_rest_${(v % 3) * (shRest / 3) + Math.floor(v / 3)}`));

  for (let s = 0; s < count; s++) {
    positions[s * 3] = readerFor('x')(s);
    positions[s * 3 + 1] = readerFor('y')(s);
    positions[s * 3 + 2] = readerFor('z')(s);
    scales[s * 3] = Math.exp(readerFor('scale_0')(s));
    scales[s * 3 + 1] = Math.exp(readerFor('scale_1')(s));
    scales[s * 3 + 2] = Math.exp(readerFor('scale_2')(s));
    rotations[s * 4] = readerFor('rot_1')(s); // rot_1 → x
    rotations[s * 4 + 1] = readerFor('rot_2')(s); // rot_2 → y
    rotations[s * 4 + 2] = readerFor('rot_3')(s); // rot_3 → z
    rotations[s * 4 + 3] = readerFor('rot_0')(s); // rot_0 → w
    opacity[s] = 1 / (1 + Math.exp(-readerFor('opacity')(s)));
    rgb[s * 3] = 0.5 + SH_C0 * readerFor('f_dc_0')(s);
    rgb[s * 3 + 1] = 0.5 + SH_C0 * readerFor('f_dc_1')(s);
    rgb[s * 3 + 2] = 0.5 + SH_C0 * readerFor('f_dc_2')(s);
    for (let v = 0; v < kept; v++) shOut![s * kept + v] = restReaders[v](s);
    if ((s + 1) % PROGRESS_TICK === 0) {
      options?.onProgress?.(s + 1, count);
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
  }
  options?.onProgress?.(count, count);

  return buildSplatData(count, {
    positions, scales, rotations, rgb, opacity,
    shDegree: degree,
    shRest: shOut,
  }, { coordinateSystem: null, source: { format: 'ply' } });
}

