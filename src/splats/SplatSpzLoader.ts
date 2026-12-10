// 移植自 sparkjsdev/radix `src/core/spz.ts`，MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.
/**
 * SPZ 解析器（Task 4）：gzip 容器 SPZ v1–v4 → SplatData。
 *
 * 与 Radix 的差异（均为收窄）：
 * - 只支持 gzip 容器；文件开头即未压缩 NGSP（SPZ 4 的 zstd 列压缩容器）时抛错。
 * - 坐标系扩展记录（0xadbe0003）：RDF / RUB（含无记录缺省）原样存进
 *   coordinateSystem；其它系名本期不做坐标转换，抛错。
 * - 每解码 65536 个高斯让出一次事件循环并回调 onProgress(done, total)。
 */

import { buildSplatData, f16BitsToF32, type SplatData, type SplatDecodeOptions, type SplatShDegree } from './SplatData';

/** 每解码多少个高斯让出一次事件循环并回调 onProgress。 */
const PROGRESS_TICK = 65536;
/** 文件魔数 "NGSP"（little-endian u32 0x5053474e）。 */
const SPZ_MAGIC = 0x5053474e;
const GZIP_LATEST = 4;
/** 扩展记录标志位。 */
const FLAG_EXTENSIONS = 0x02;
/** 坐标系扩展记录类型。 */
const RECORD_COORDINATE_SYSTEM = 0xadbe0003;
/** DC 颜色 = (b/255 − 0.5)·COLOR_SCALE + 0.5（SH_C0/0.15，与 Radix 同值）。 */
const COLOR_SCALE = 0.28209479177387814 / 0.15;
/** 下标 = 阶数：每高斯 SH 向量数（照抄 Radix SH_VECTORS）。 */
const SH_VECTORS: Readonly<Record<number, number>> = { 0: 0, 1: 3, 2: 8, 3: 15, 4: 24 };
/** SPZ 坐标系名表，code = 下标 + 1（照抄 nianticlabs/spz，经 Radix axes.ts:28-45）。 */
const SPZ_SYSTEMS: readonly string[] = [
  'LDB', 'RDB', 'LUB', 'RUB', 'LDF', 'RDF', 'LUF', 'RUF',
  'LFD', 'RFD', 'LFU', 'RFU', 'LBD', 'RBD', 'LBU', 'RBU',
];

/** little-endian u32。 */
function le32(bytes: Uint8Array, at: number): number {
  return (bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16) | (bytes[at + 3] << 24)) >>> 0;
}

/** gzip 解包（浏览器与 Node 18+ 通用的 DecompressionStream 路径）。 */
async function gunzip(bytes: Uint8Array<ArrayBuffer>): Promise<Uint8Array<ArrayBuffer>> {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** 顺序读段；不足即抛（照 Radix ByteReader 的语义，报错带 SPZ）。 */
class SpzReader {
  at = 0;
  constructor(private readonly raw: Uint8Array) {}

  read(n: number, what: string): Uint8Array {
    if (n > this.raw.byteLength - this.at) {
      throw new Error(`SPZ 数据段被截断：${what} 需要 ${n} 字节，只剩 ${this.raw.byteLength - this.at} 字节`);
    }
    const piece = this.raw.subarray(this.at, this.at + n);
    this.at += n;
    return piece;
  }

  rest(): Uint8Array {
    return this.raw.subarray(this.at, this.raw.byteLength);
  }
}

export async function parseSplatSpz(buffer: ArrayBuffer, options?: SplatDecodeOptions): Promise<SplatData> {
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength >= 4 && le32(bytes, 0) === SPZ_MAGIC) {
    throw new Error('检测到未压缩的 NGSP（SPZ 4，zstd 列压缩）容器，本实现只支持 gzip 容器');
  }
  if (!(bytes[0] === 0x1f && bytes[1] === 0x8b)) {
    throw new Error('不是 SPZ 文件：开头既不是 gzip 魔数 1f 8b，也不是 NGSP 魔数');
  }
  let raw: Uint8Array;
  try {
    raw = await gunzip(bytes);
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    throw new Error(`SPZ gzip 解压失败：${msg}`);
  }
  const r = new SpzReader(raw);

  // —— 16 字节头与各段顺序读（照抄 Radix unpackGzip，spz.ts:138-174）——
  const head = r.read(16, '文件头');
  if (le32(head, 0) !== SPZ_MAGIC) {
    throw new Error('SPZ 文件头魔数错误');
  }
  const version = le32(head, 4);
  const count = le32(head, 8);
  const shDegree = head[12];
  const fractionalBits = head[13];
  const flags = head[14];
  if (version < 1 || version > GZIP_LATEST || !(shDegree in SH_VECTORS)) {
    throw new Error(`不支持的 SPZ 版本 ${version} 或球谐阶数 ${shDegree}`);
  }
  const centers = r.read(count * (version === 1 ? 6 : 9), 'centers 段');
  const alphas = r.read(count, 'alphas 段');
  const colors = r.read(count * 3, 'colors 段');
  const scales = r.read(count * 3, 'scales 段');
  const rotations = r.read(count * (version >= 3 ? 4 : 3), 'rotations 段');
  const shBytes = count * SH_VECTORS[shDegree] * 3;
  const sh = r.read(shBytes, 'SH 段');
  // 扩展记录区：[u32 type][u32 byteLength][payload]，到流末尾（照 Radix parseRecords）
  const extensions: Array<{ type: number; data: Uint8Array }> = [];
  if ((flags & FLAG_EXTENSIONS) !== 0) {
    const rest = r.rest();
    let rec = 0;
    while (rec + 8 <= rest.byteLength) {
      const type = le32(rest, rec);
      const length = le32(rest, rec + 4);
      if (rec + 8 + length > rest.byteLength) {
        throw new Error(`SPZ 扩展记录 0x${type.toString(16)} 越过文件末尾`);
      }
      extensions.push({ type, data: rest.subarray(rec + 8, rec + 8 + length) });
      rec += 8 + length;
    }
  }

  // —— 坐标系记录：RDF / RUB 直读，其它系名本期抛错（不做坐标转换）——
  let coordinateSystem = 'RUB';
  for (const { type, data } of extensions) {
    if (type !== RECORD_COORDINATE_SYSTEM || data.byteLength < 4) continue;
    const code = le32(data, 0);
    if (code > SPZ_SYSTEMS.length) {
      throw new Error(`未知 SPZ 坐标系代码 ${code}`);
    }
    const name = code === 0 ? 'RUB' : SPZ_SYSTEMS[code - 1];
    if (name !== 'RDF' && name !== 'RUB') {
      throw new Error(`暂不支持的 SPZ 坐标系 ${name}（本期只直读 RDF / RUB，不做坐标转换）`);
    }
    coordinateSystem = name;
  }

  // —— 解码循环（算式逐行对齐 Radix readSpz，spz.ts:345-392）——
  const cap = options?.maxShDegree ?? Math.min(shDegree, 3);
  const degree = Math.min(shDegree, cap) as SplatShDegree;
  const fixed = 1 / (1 << fractionalBits);
  const int24 = (o: number): number =>
    ((centers[o] | (centers[o + 1] << 8) | (centers[o + 2] << 16)) << 8) >> 8;
  const color = (b: number): number => (b / 255 - 0.5) * COLOR_SCALE + 0.5;
  const scale = (b: number): number => Math.exp(b / 16 - 10);
  const rotationView = new DataView(rotations.buffer, rotations.byteOffset, rotations.byteLength);
  const centerView = new DataView(centers.buffer, centers.byteOffset, centers.byteLength);

  const positions = new Float32Array(count * 3);
  const splatScales = new Float32Array(count * 3);
  const splatRotations = new Float32Array(count * 4);
  const rgb = new Float32Array(count * 3);
  const opacity = new Float32Array(count);
  const kept = 3 * ((degree + 1) ** 2 - 1);
  const shRest = degree > 0 ? new Float32Array(count * kept) : null;
  const fileShValues = SH_VECTORS[shDegree] * 3;

  for (let i = 0; i < count; i++) {
    if (version === 1) {
      positions[i * 3] = f16BitsToF32(centerView.getUint16(i * 6, true));
      positions[i * 3 + 1] = f16BitsToF32(centerView.getUint16(i * 6 + 2, true));
      positions[i * 3 + 2] = f16BitsToF32(centerView.getUint16(i * 6 + 4, true));
    } else {
      positions[i * 3] = int24(i * 9) * fixed;
      positions[i * 3 + 1] = int24(i * 9 + 3) * fixed;
      positions[i * 3 + 2] = int24(i * 9 + 6) * fixed;
    }
    opacity[i] = alphas[i] / 255;
    rgb[i * 3] = color(colors[i * 3]);
    rgb[i * 3 + 1] = color(colors[i * 3 + 1]);
    rgb[i * 3 + 2] = color(colors[i * 3 + 2]);
    splatScales[i * 3] = scale(scales[i * 3]);
    splatScales[i * 3 + 1] = scale(scales[i * 3 + 1]);
    splatScales[i * 3 + 2] = scale(scales[i * 3 + 2]);
    if (version >= 3) {
      decodeSmallestThree(rotationView.getUint32(i * 4, true), i, splatRotations);
    } else {
      const x = rotations[i * 3] / 127.5 - 1;
      const y = rotations[i * 3 + 1] / 127.5 - 1;
      const z = rotations[i * 3 + 2] / 127.5 - 1;
      splatRotations[i * 4] = x;
      splatRotations[i * 4 + 1] = y;
      splatRotations[i * 4 + 2] = z;
      splatRotations[i * 4 + 3] = Math.sqrt(Math.max(0, 1 - x * x - y * y - z * z));
    }
    for (let v = 0; v < kept; v++) {
      shRest![i * kept + v] = (sh[i * fileShValues + v] - 128) / 128;
    }
    if ((i + 1) % PROGRESS_TICK === 0) {
      options?.onProgress?.(i + 1, count);
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
  }
  options?.onProgress?.(count, count);

  return buildSplatData(count, {
    positions,
    scales: splatScales,
    rotations: splatRotations,
    rgb,
    opacity,
    shDegree: degree,
    shRest,
  }, { coordinateSystem, source: { format: 'spz', version } });
}

/** smallest-three 四元数解码（照抄 Radix decodeSmallestThree，spz.ts:634-650）。 */
function decodeSmallestThree(packed: number, i: number, out: Float32Array): void {
  const largest = packed >>> 30;
  const q = [0, 0, 0, 0];
  let rest = packed;
  let sum = 0;
  for (let k = 3; k >= 0; k--) {
    if (k !== largest) {
      const value = Math.SQRT1_2 * ((rest & 511) / 511) * ((rest >>> 9) & 1 ? -1 : 1);
      rest >>>= 10;
      q[k] = value;
      sum += value * value;
    }
  }
  q[largest] = Math.sqrt(Math.max(1 - sum, 0));
  out[i * 4] = q[0];
  out[i * 4 + 1] = q[1];
  out[i * 4 + 2] = q[2];
  out[i * 4 + 3] = q[3];
}