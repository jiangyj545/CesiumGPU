// SplatLoader（Task 5）：3DGS 文件格式识别与解码分派 + 带 fetch 的便捷入口。
// 识别顺序：开头字节 ply / gzip 魔数 / NGSP 容器；都不认识时看 url 扩展名。
// .spz 本体是 gzip、扩展名非 .gz，故 fetchSplatData 不传 forceGzip，
// 压缩本体原样交给 parseSplatSpz 内部解压。

import { fetchArrayBuffer } from '../loader/fetchWithGzip';
import { type SplatData, type SplatDecodeOptions } from './SplatData';
import { parseSplatPly } from './SplatPlyLoader';
import { parseSplatSpz } from './SplatSpzLoader';

/** 识别与报错展示的头部探测字节数。 */
const HEAD_BYTES = 16;

/** 开头字节 → 十六进制文本（空格分隔，供报错）。 */
function headHex(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += (i > 0 ? ' ' : '') + bytes[i].toString(16).padStart(2, '0');
  }
  return out;
}

/**
 * 按开头字节识别泼溅文件格式；字节不匹配时回退到 url 扩展名（忽略查询串）。
 * 返回 null 表示格式未知。
 */
export function detectSplatFormat(head: Uint8Array, url?: string): 'ply' | 'spz' | 'spz-ngsp' | null {
  if (head.length >= 3 && head[0] === 0x70 && head[1] === 0x6c && head[2] === 0x79) return 'ply';
  if (head.length >= 2 && head[0] === 0x1f && head[1] === 0x8b) return 'spz';
  if (head.length >= 4 && head[0] === 0x4e && head[1] === 0x47 && head[2] === 0x53 && head[3] === 0x50) return 'spz-ngsp';
  if (url !== undefined) {
    const path = url.split(/[?#]/)[0];
    if (/\.ply$/i.test(path)) return 'ply';
    if (/\.spz$/i.test(path)) return 'spz';
  }
  return null;
}

/**
 * 解码分派：识别格式后交给对应解析器；options 原样透传（含 onProgress / maxShDegree）。
 * NGSP（SPZ 4 zstd 列压缩）与未知格式抛错；未知格式的报错带 url 与前 16 字节十六进制。
 */
export async function decodeSplatBuffer(
  buffer: ArrayBuffer,
  options?: SplatDecodeOptions & { url?: string }
): Promise<SplatData> {
  const head = new Uint8Array(buffer, 0, Math.min(HEAD_BYTES, buffer.byteLength));
  const format = detectSplatFormat(head, options?.url);
  if (format === 'ply') return parseSplatPly(buffer, options);
  if (format === 'spz') return parseSplatSpz(buffer, options);
  if (format === 'spz-ngsp') {
    throw new Error('检测到未压缩的 NGSP 容器（SPZ 4，zstd 列压缩），本实现只支持 gzip 容器');
  }
  throw new Error(`无法识别的泼溅格式：url ${options?.url ?? '未提供'}，开头字节 ${headHex(head)}`);
}

/** fetch → 解码的便捷入口；url 供扩展名回退与报错。 */
export async function fetchSplatData(url: string, options?: SplatDecodeOptions): Promise<SplatData> {
  const buffer = await fetchArrayBuffer(url);
  return decodeSplatBuffer(buffer, { ...options, url });
}
