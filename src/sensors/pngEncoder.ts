/**
 * pngEncoder.ts —— 零依赖 PNG 编码纯模块（Node / 浏览器 Worker 同源）。
 *
 * 管线：RGBA/BGRA 像素（支持 256B 对齐 stride 剥离）
 *     → PNG 扫描行滤波（filter 0..4：None / Sub / Up / Average / Paeth）
 *     → 原生 Web Streams CompressionStream('deflate')（RFC 1950 zlib）
 *     → PNG chunk 组装（签名 + IHDR + IDAT + IEND + IEEE CRC32）
 *     → 高性能查表法 base64（无 String.fromCharCode 爆栈）。
 */

export type PngFilterType = 0 | 1 | 2 | 3 | 4;

export interface EncodePngOptions {
  /** PNG 扫描行滤波算法（0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth；缺省 1）。 */
  filter?: PngFilterType;
  /** 源缓冲区每行字节跨度（≥ width*4；GPU readback 常为 256 对齐）。 */
  bytesPerRow?: number;
  /** 源像素字节序（缺省 'rgba'；'bgra' 时在滤波前交换 R/B 通道）。 */
  pixelFormat?: 'rgba' | 'bgra';
}

const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

/** IEEE 802.3 CRC32 查表（256 项，多项式 0xedb88320）。 */
const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[n] = c >>> 0;
  }
  return table;
})();

/** 计算字节切片的 CRC32（无符号 32 位）。 */
export function crc32(data: Uint8Array, start = 0, length = data.length - start): number {
  let c = 0xffffffff;
  const end = start + length;
  for (let i = start; i < end; i++) {
    c = CRC32_TABLE[(c ^ data[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/** PNG 规范 Paeth 预测器（RFC 2083 §6.6）。 */
function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p >= a ? p - a : a - p;
  const pb = p >= b ? p - b : b - p;
  const pc = p >= c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/**
 * 将原始像素按行剥离 stride（可选 BGRA→RGBA）并施加指定 PNG 行滤波。
 * 返回紧凑扫描行缓冲，长度 = height * (1 + width * 4)。
 */
export function applyPngFilter(
  src: Uint8Array,
  width: number,
  height: number,
  filter: PngFilterType = 1,
  bytesPerRow = width * 4,
  pixelFormat: 'rgba' | 'bgra' = 'rgba',
): Uint8Array {
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1) {
    throw new RangeError(`applyPngFilter: 非法尺寸 ${width}×${height}`);
  }
  const rowBytes = width * 4;
  if (bytesPerRow < rowBytes) {
    throw new RangeError(`applyPngFilter: bytesPerRow(${bytesPerRow}) < width*4(${rowBytes})`);
  }
  const minBytes = (height - 1) * bytesPerRow + rowBytes;
  if (src.length < minBytes) {
    throw new RangeError(`applyPngFilter: src.length(${src.length}) < 所需字节(${minBytes})`);
  }

  const outStride = rowBytes + 1;
  const out = new Uint8Array(height * outStride);
  const swapRB = pixelFormat === 'bgra';

  // 若需要 BGRA→RGBA 且非 filter 0，先准备两行当前/上一行 RGBA 复用缓冲（避免改写调用方 src）
  if (!swapRB && filter === 0) {
    for (let y = 0; y < height; y++) {
      const dst = y * outStride;
      out[dst] = 0;
      const srcOff = y * bytesPerRow;
      out.set(src.subarray(srcOff, srcOff + rowBytes), dst + 1);
    }
    return out;
  }

  if (swapRB && filter === 0) {
    for (let y = 0; y < height; y++) {
      const dst = y * outStride;
      out[dst] = 0;
      const srcOff = y * bytesPerRow;
      for (let i = 0; i < rowBytes; i += 4) {
        out[dst + 1 + i] = src[srcOff + i + 2]!;
        out[dst + 1 + i + 1] = src[srcOff + i + 1]!;
        out[dst + 1 + i + 2] = src[srcOff + i]!;
        out[dst + 1 + i + 3] = src[srcOff + i + 3]!;
      }
    }
    return out;
  }

  if (!swapRB && filter === 1) {
    // Sub 滤波快路径（无 BGRA 交换，热路径）
    for (let y = 0; y < height; y++) {
      const dst = y * outStride;
      const srcOff = y * bytesPerRow;
      out[dst] = 1;
      // 首像素 a=0
      out[dst + 1] = src[srcOff]!;
      out[dst + 2] = src[srcOff + 1]!;
      out[dst + 3] = src[srcOff + 2]!;
      out[dst + 4] = src[srcOff + 3]!;
      for (let i = 4; i < rowBytes; i++) {
        out[dst + 1 + i] = (src[srcOff + i]! - src[srcOff + i - 4]!) & 0xff;
      }
    }
    return out;
  }

  // 通用路径（支持全部 filter 1/2/3/4 以及可选 BGRA→RGBA）
  let prevRow = new Uint8Array(rowBytes);
  let curRow = new Uint8Array(rowBytes);

  for (let y = 0; y < height; y++) {
    const srcOff = y * bytesPerRow;
    if (swapRB) {
      for (let i = 0; i < rowBytes; i += 4) {
        curRow[i] = src[srcOff + i + 2]!;
        curRow[i + 1] = src[srcOff + i + 1]!;
        curRow[i + 2] = src[srcOff + i]!;
        curRow[i + 3] = src[srcOff + i + 3]!;
      }
    } else {
      curRow.set(src.subarray(srcOff, srcOff + rowBytes));
    }

    const dst = y * outStride;
    out[dst] = filter;
    if (filter === 1) {
      for (let i = 0; i < 4; i++) out[dst + 1 + i] = curRow[i]!;
      for (let i = 4; i < rowBytes; i++) {
        out[dst + 1 + i] = (curRow[i]! - curRow[i - 4]!) & 0xff;
      }
    } else if (filter === 2) {
      for (let i = 0; i < rowBytes; i++) {
        out[dst + 1 + i] = (curRow[i]! - prevRow[i]!) & 0xff;
      }
    } else if (filter === 3) {
      for (let i = 0; i < 4; i++) {
        out[dst + 1 + i] = (curRow[i]! - (prevRow[i]! >>> 1)) & 0xff;
      }
      for (let i = 4; i < rowBytes; i++) {
        out[dst + 1 + i] = (curRow[i]! - ((curRow[i - 4]! + prevRow[i]!) >>> 1)) & 0xff;
      }
    } else {
      // filter === 4 (Paeth)
      for (let i = 0; i < 4; i++) {
        out[dst + 1 + i] = (curRow[i]! - paethPredictor(0, prevRow[i]!, 0)) & 0xff;
      }
      for (let i = 4; i < rowBytes; i++) {
        out[dst + 1 + i] =
          (curRow[i]! - paethPredictor(curRow[i - 4]!, prevRow[i]!, prevRow[i - 4]!)) & 0xff;
      }
    }

    // 交换当前行与上一行缓冲
    const tmp = prevRow;
    prevRow = curRow;
    curRow = tmp;
  }

  return out;
}

/**
 * 使用 Web 标准 CompressionStream('deflate') 将字节压缩为 RFC 1950 zlib 流。
 */
export async function deflateZlib(raw: Uint8Array): Promise<Uint8Array> {
  if (typeof CompressionStream === 'undefined') {
    throw new Error('deflateZlib: 当前运行环境不支持 CompressionStream');
  }
  const cs = new CompressionStream('deflate');
  const writer = cs.writable.getWriter();
  const reader = cs.readable.getReader();

  // 读写并行：避免大缓冲（>64KB）写端因内部队列背压死锁
  const writePromise = (async () => {
    await writer.write(raw as unknown as BufferSource);
    await writer.close();
  })();

  const chunks: Uint8Array[] = [];
  let totalLen = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      totalLen += value.byteLength;
    }
  }
  await writePromise;

  if (chunks.length === 1) return chunks[0]!;
  const merged = new Uint8Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  return merged;
}

/** 写入一个 PNG chunk（4B 长度 + 4B 类型 + data + 4B CRC32），返回新偏移。 */
function writeChunk(
  out: Uint8Array,
  view: DataView,
  offset: number,
  t0: number,
  t1: number,
  t2: number,
  t3: number,
  data: Uint8Array,
): number {
  const len = data.byteLength;
  view.setUint32(offset, len, false);
  out[offset + 4] = t0;
  out[offset + 5] = t1;
  out[offset + 6] = t2;
  out[offset + 7] = t3;
  if (len > 0) out.set(data, offset + 8);
  const crc = crc32(out, offset + 4, 4 + len);
  view.setUint32(offset + 8 + len, crc, false);
  return offset + 12 + len;
}

/**
 * 将原始 RGBA/BGRA 像素编码为标准 PNG 字节流（colorType=6, bitDepth=8）。
 */
export async function encodePngRgba(
  rgba: Uint8Array,
  width: number,
  height: number,
  opts: EncodePngOptions = {},
): Promise<Uint8Array> {
  const filter: PngFilterType = opts.filter ?? 1;
  const bytesPerRow = opts.bytesPerRow ?? width * 4;
  const pixelFormat = opts.pixelFormat ?? 'rgba';

  const filtered = applyPngFilter(rgba, width, height, filter, bytesPerRow, pixelFormat);
  const compressed = await deflateZlib(filtered);

  // IHDR 数据（13 字节）
  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type: Truecolour with alpha (RGBA)
  ihdr[10] = 0; // compression method: deflate
  ihdr[11] = 0; // filter method: adaptive
  ihdr[12] = 0; // interlace: none

  const totalSize =
    PNG_SIGNATURE.byteLength +
    (12 + ihdr.byteLength) +
    (12 + compressed.byteLength) +
    12; // IEND

  const out = new Uint8Array(totalSize);
  const view = new DataView(out.buffer);
  out.set(PNG_SIGNATURE, 0);

  let off = PNG_SIGNATURE.byteLength;
  // 'IHDR' = 73, 72, 68, 82
  off = writeChunk(out, view, off, 73, 72, 68, 82, ihdr);
  // 'IDAT' = 73, 68, 65, 84
  off = writeChunk(out, view, off, 73, 68, 65, 84, compressed);
  // 'IEND' = 73, 69, 78, 68
  writeChunk(out, view, off, 73, 69, 78, 68, new Uint8Array(0));

  return out;
}

// ── 高性能 Uint8Array → Base64（查表写入 ASCII 字节 + TextDecoder）───────────

const B64_CODES = new Uint8Array(64);
{
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  for (let i = 0; i < 64; i++) B64_CODES[i] = alphabet.charCodeAt(i);
}
const EQ_CODE = 61; // '='
let asciiDecoder: TextDecoder | undefined;
function getAsciiDecoder(): TextDecoder {
  if (asciiDecoder === undefined) {
    asciiDecoder = new TextDecoder('ascii');
  }
  return asciiDecoder;
}

/**
 * 高性能 Uint8Array → Base64 字符串（零临时字符串拼接、无参数栈溢出）。
 * 对 5MB 深度缓冲较 `String.fromCharCode.apply + btoa` 快 ~10×。
 */
export function bytesToBase64(bytes: Uint8Array): string {
  const len = bytes.byteLength;
  if (len === 0) return '';
  const outLen = Math.ceil(len / 3) * 4;
  const out = new Uint8Array(outLen);

  let si = 0;
  let di = 0;
  const fullEnd = len - (len % 3);
  while (si < fullEnd) {
    const n = (bytes[si++]! << 16) | (bytes[si++]! << 8) | bytes[si++]!;
    out[di++] = B64_CODES[(n >>> 18) & 63]!;
    out[di++] = B64_CODES[(n >>> 12) & 63]!;
    out[di++] = B64_CODES[(n >>> 6) & 63]!;
    out[di++] = B64_CODES[n & 63]!;
  }

  const rem = len - fullEnd;
  if (rem === 1) {
    const n = bytes[si]!;
    out[di++] = B64_CODES[n >>> 2]!;
    out[di++] = B64_CODES[(n & 3) << 4]!;
    out[di++] = EQ_CODE;
    out[di++] = EQ_CODE;
  } else if (rem === 2) {
    const n = (bytes[si]! << 8) | bytes[si + 1]!;
    out[di++] = B64_CODES[n >>> 10]!;
    out[di++] = B64_CODES[(n >>> 4) & 63]!;
    out[di++] = B64_CODES[(n & 15) << 2]!;
    out[di++] = EQ_CODE;
  }

  return getAsciiDecoder().decode(out);
}

/** 将 RGBA/BGRA 像素编码为 `data:image/png;base64,...`。 */
export async function encodePngDataUrl(
  rgba: Uint8Array,
  width: number,
  height: number,
  opts?: EncodePngOptions,
): Promise<string> {
  const png = await encodePngRgba(rgba, width, height, opts);
  return `data:image/png;base64,${bytesToBase64(png)}`;
}
