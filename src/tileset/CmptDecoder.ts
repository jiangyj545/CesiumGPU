/**
 * CmptDecoder – 3D Tiles 1.0 组合瓦片（cmpt）纯切片器。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/TileFormats/Composite/README.adoc`，2026-12-18 对照 main 核实）：
 * - 头部 16 字节 = 4 × uint32：magic `'cmpt'` / version 1 / byteLength（整瓦片，含头与所有内瓦片）/ tilesLength。
 * - **内瓦片紧随头部、没有额外前缀**：每个内瓦片就是一份完整瓦片；任何 1 版瓦片格式的前 12 字节都是
 *   magic(4) / version(4) / byteLength(4)，遍历用「内瓦片自身偏移 8 处的 byteLength（含其头）」推进。
 *   （设计稿写的 `[magic u32][byteLength u32][瓦片体]` 8 字节前缀并不存在，byteLength 必然含头——以规范与
 *   CesiumJS `Composite3DTileContent` 为准：`view.getUint32(byteOffset + 4, true)` 读版本、
 *   `byteOffset + 8` 读 byteLength，然后 `byteOffset += tileByteLength`。）
 * - 瓦片 byteLength 须 8 字节对齐（含填充）；cmpt 内可嵌套 cmpt；每个内瓦片 magic 须可识别。
 * - 本模块只做切片与结构校验，不解析内瓦片（由 parsePnts / parseI3dm / B3dmDecoder 等按 magic 分派）。
 * - 已知仓内偏差：既有 `B3dmDecoder.ts` 的 28 字节头布局没有 `byteLength` 字段（与 sample-city 夹具一致，
 *   但与规范不符）；本模块按规范在偏移 8 读 byteLength，内嵌 b3dm 的解析交由上层处理。
 */
import { type InputBuffer, toArrayBuffer } from './FeatureTable';

/** cmpt 中的一个叶子内瓦片（嵌套 cmpt 已递归展开，不出现在结果里）。 */
export interface CompositeInnerTile {
  /** 内瓦片 magic（4 字节 ANSI，如 'b3dm' / 'i3dm' / 'pnts' / 'glTF'）。 */
  readonly magic: string;
  /** 内瓦片自身头里的 byteLength（含其头；规范：须 8 字节对齐）。 */
  readonly byteLength: number;
  /** 完整内瓦片字节（视图，共享入参缓冲区）。 */
  readonly data: Uint8Array;
  /** 内瓦片在 cmpt 中的字节偏移（相对 cmpt 起点）。 */
  readonly byteOffset: number;
  /** 嵌套路径：顶层序号用 '_' 连接（如 "0_1_1"，同 CesiumJS compositeIndex 口径）。 */
  readonly path: string;
}

/** 可出现在 cmpt 内的 1.0 瓦片格式 magic（+ 1.1 的 glTF）。geom / vctr 仅放行切片，本仓不解码。 */
const KNOWN_INNER_MAGICS: readonly string[] = ['b3dm', 'i3dm', 'pnts', 'cmpt', 'geom', 'vctr', 'glTF'];

const CMPT_MAGIC = 'cmpt';
const CMPT_HEADER_LENGTH = 16;
const COMMON_HEADER_LENGTH = 12; // magic + version + byteLength（所有 1 版瓦片格式共有）

/** 读前 4 字节 ANSI magic（不足 4 字节抛错）。供上层做字节级分派。 */
export function readTileMagic(data: InputBuffer): string {
  const buffer = toArrayBuffer(data);
  if (buffer.byteLength < 4) {
    throw new Error(`CmptDecoder: buffer too small (${buffer.byteLength}B) to read a tile magic`);
  }
  const bytes = new Uint8Array(buffer, 0, 4);
  return String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
}

function magicAt(buffer: ArrayBuffer, offset: number): string {
  const b = new Uint8Array(buffer, offset, 4);
  return String.fromCharCode(b[0], b[1], b[2], b[3]);
}

/**
 * 切片 cmpt 瓦片：按 tilesLength 逐个取内瓦片，嵌套 cmpt 递归展开（深度优先）。
 *
 * 坏 magic / 版本不符 / byteLength 或内瓦片越界 / 未知内 magic / 嵌套超过 maxDepth
 * → 抛 `CmptDecoder: ...`（报第几个内瓦片与其路径）。
 *
 * @param maxDepth 允许的 cmpt 嵌套层数（顶层 = 1）
 */
export function parseCmpt(data: InputBuffer, maxDepth = 4): CompositeInnerTile[] {
  if (!Number.isInteger(maxDepth) || maxDepth < 1) {
    throw new Error(`CmptDecoder: maxDepth must be a positive integer (got ${maxDepth})`);
  }
  const buffer = toArrayBuffer(data);
  const out: CompositeInnerTile[] = [];
  parseCompositeAt(buffer, 0, buffer.byteLength, maxDepth, 1, '', out);
  return out;
}

function parseCompositeAt(
  buffer: ArrayBuffer,
  start: number,
  available: number,
  maxDepth: number,
  depth: number,
  path: string,
  out: CompositeInnerTile[]
): void {
  const where = path === '' ? '' : ` (nested cmpt "${path}")`;
  const view = new DataView(buffer);
  if (available < CMPT_HEADER_LENGTH) {
    throw new Error(
      `CmptDecoder${where}: composite tile too small (${available}B) for a ${CMPT_HEADER_LENGTH}-byte header`
    );
  }
  const magic = magicAt(buffer, start);
  if (magic !== CMPT_MAGIC) {
    throw new Error(`CmptDecoder${where}: bad magic "${magic}" (expected 'cmpt')`);
  }
  const version = view.getUint32(start + 4, true);
  if (version !== 1) {
    throw new Error(`CmptDecoder${where}: unsupported cmpt version ${version}`);
  }
  const byteLength = view.getUint32(start + 8, true);
  const tilesLength = view.getUint32(start + 12, true);
  if (byteLength < CMPT_HEADER_LENGTH || byteLength > available) {
    throw new Error(
      `CmptDecoder${where}: byteLength ${byteLength} out of range (available ${available}B, header ${CMPT_HEADER_LENGTH}B)`
    );
  }
  const end = start + byteLength;
  let offset = start + CMPT_HEADER_LENGTH;
  for (let i = 0; i < tilesLength; i++) {
    const innerPath = path === '' ? String(i) : `${path}_${i}`;
    const relative = offset - start;
    if (offset + COMMON_HEADER_LENGTH > end) {
      throw new Error(
        `CmptDecoder${where}: inner tile ${i} of ${tilesLength} at offset ${relative} is truncated ` +
          `(cmpt byteLength ${byteLength})`
      );
    }
    const innerMagic = magicAt(buffer, offset);
    if (!KNOWN_INNER_MAGICS.includes(innerMagic)) {
      throw new Error(
        `CmptDecoder${where}: inner tile ${i} ("${innerPath}") at offset ${relative} has unknown magic "${innerMagic}"`
      );
    }
    const innerVersion = view.getUint32(offset + 4, true);
    if (innerVersion !== 1) {
      throw new Error(
        `CmptDecoder${where}: inner tile ${i} ("${innerPath}", magic "${innerMagic}") has unsupported version ${innerVersion}`
      );
    }
    // 规范：内瓦片 byteLength 在其自身偏移 8 处，含其头
    const innerByteLength = view.getUint32(offset + 8, true);
    if (innerByteLength < COMMON_HEADER_LENGTH || offset + innerByteLength > end) {
      throw new Error(
        `CmptDecoder${where}: inner tile ${i} ("${innerPath}", magic "${innerMagic}") byteLength ${innerByteLength} ` +
          `out of range (offset ${relative}, cmpt byteLength ${byteLength})`
      );
    }
    if (innerMagic === CMPT_MAGIC) {
      if (depth + 1 > maxDepth) {
        throw new Error(
          `CmptDecoder${where}: nested composite "${innerPath}" exceeds maxDepth ${maxDepth}`
        );
      }
      parseCompositeAt(buffer, offset, innerByteLength, maxDepth, depth + 1, innerPath, out);
    } else {
      out.push({
        magic: innerMagic,
        byteLength: innerByteLength,
        data: new Uint8Array(buffer, offset, innerByteLength),
        byteOffset: offset,
        path: innerPath,
      });
    }
    offset += innerByteLength;
  }
}
