import { describe, it, expect, vi, afterEach } from 'vitest';
import { gzipSync } from 'node:zlib';
import {
  zigzagDecode,
  decompressGzip,
  decodeQuantizedMesh,
  isGzipBytes,
} from '../../src/terrain/QuantizedMeshDecoder';
import { LocalQuantizedMeshProvider } from '../../src/terrain/LocalQuantizedMeshProvider';
import {
  geographicTileBounds,
  ecefFromLonLatHeight,
  sampleWaterMask,
} from '../../src/terrain/TerrainProvider';
import type { TerrainMeshData } from '../../src/terrain/TerrainProvider';

/** 与解码器互逆的 zigzag 编码（delta 编码前的单值变换）。 */
function zigzagEncode(value: number): number {
  return (value << 1) ^ (value >> 31);
}

interface SyntheticTile {
  center: [number, number, number];
  /** 量化 u/v/h 值（u/v ∈ [0,32767]，h 为量化高度码）。 */
  vertices: Array<{ u: number; v: number; h: number }>;
  /** 实际索引值（写入时会按高水位规则编码）。 */
  indices: number[];
  minH: number;
  maxH: number;
  /** 宣称的索引数（默认 = indices.length；真实服务只写第一段）。 */
  declaredIndexCount?: number;
  /** 覆写 +24/+28 官方 f32 对的原始值（缺省写 minH/maxH，可写 99999、NaN、颠倒顺序）。 */
  headerMinH?: number;
  headerMaxH?: number;
  /** +56 包围球半径（缺省 1234.5）。 */
  bsRadius?: number;
  /** +64/+72/+80 水平遮挡点 3×f64（缺省 0.5）。 */
  occluder?: [number, number, number];
  /**
   * 可选规范边缘索引区（west/south/east/north，每段 u32 count + count × u16 索引）。
   * 缺省 = 旧占位边缘区（4×u32 计数 4、无索引载荷），既有断言零回归。
   */
  edges?: { west: number[]; south: number[]; east: number[]; north: number[] };
  /**
   * 可选扩展块（写在边缘区之后；规范 5 字节头：u8 id + u32 extensionLength(LE)）。
   * `declaredLength` 覆写头里的长度，用于「声明长度越界」反例。
   */
  extensions?: Array<{ id: number; declaredLength?: number; bytes: Uint8Array }>;
}

/**
 * 将索引按 CesiumJS 高水位规则编码：
 * idx == highest 时写 0 并推进 highest；否则写 highest - idx。
 */
function hwmEncode(indices: number[]): number[] {
  let highest = 0;
  const out: number[] = [];
  for (const idx of indices) {
    if (idx === highest) {
      out.push(0);
      highest++;
    } else {
      out.push(highest - idx);
    }
  }
  return out;
}

/** 按官方 CesiumJS 88 字节头布局手工打包一个合成瓦片（未压缩）。 */
function packTile(tile: SyntheticTile): Uint8Array {
  const vCount = tile.vertices.length;
  const enc = hwmEncode(tile.indices);
  const declared = tile.declaredIndexCount ?? tile.indices.length;
  const edges = tile.edges;
  const edgeBytes = edges === undefined
    ? 16
    : 16 + 2 * (edges.west.length + edges.south.length + edges.east.length + edges.north.length);
  const extBytes = (tile.extensions ?? []).reduce((sum, e) => sum + 5 + e.bytes.length, 0);
  // 88 头 + 顶点 + u32 declared + 索引 + 边缘区（旧占位 16B / 规范段）+ 扩展块
  const size = 92 + vCount * 6 + 4 + edgeBytes + enc.length * 2 + extBytes;
  const buffer = new ArrayBuffer(size);
  const view = new DataView(buffer);
  const u8 = new Uint8Array(buffer);

  // +0  center 3 x f64
  view.setFloat64(0, tile.center[0], true);
  view.setFloat64(8, tile.center[1], true);
  view.setFloat64(16, tile.center[2], true);
  // +24 minHeight / maxHeight（官方规范的 f32 对；header* 可覆写原始值）
  view.setFloat32(24, tile.headerMinH ?? tile.minH, true);
  view.setFloat32(28, tile.headerMaxH ?? tile.maxH, true);
  // +32 boundingSphere center 3 x f64 + radius f64
  view.setFloat64(32, tile.center[0], true);
  view.setFloat64(40, tile.center[1], true);
  view.setFloat64(48, tile.center[2], true);
  view.setFloat64(56, tile.bsRadius ?? 1234.5, true);
  // +64 horizonOcclusion 3 x f64
  view.setFloat64(64, tile.occluder?.[0] ?? 0.5, true);
  view.setFloat64(72, tile.occluder?.[1] ?? 0.5, true);
  view.setFloat64(80, tile.occluder?.[2] ?? 0.5, true);
  // +88 vertexCount
  view.setUint32(88, vCount, true);

  // +92 zigzag-delta u / v / h 三通道
  let off = 92;
  for (const channel of ['u', 'v', 'h'] as const) {
    let prev = 0;
    for (const vertex of tile.vertices) {
      const value = vertex[channel];
      view.setUint16(off, zigzagEncode(value - prev), true);
      prev = value;
      off += 2;
    }
  }

  // u32 declaredIndexCount + 连续 HWM 编码 u16 流
  view.setUint32(off, declared, true);
  off += 4;
  for (const code of enc) {
    view.setUint16(off, code, true);
    off += 2;
  }
  if (edges === undefined) {
    // 旧占位边缘区：4 个 u32 计数（1..200）、无索引载荷，供边界探测识别
    for (let e = 0; e < 4; e++) {
      view.setUint32(off, 4, true);
      off += 4;
    }
  } else {
    // 规范边缘索引段：u32 count + count × u16 索引，顺序 west/south/east/north
    for (const seg of [edges.west, edges.south, edges.east, edges.north]) {
      view.setUint32(off, seg.length, true);
      off += 4;
      for (const idx of seg) {
        view.setUint16(off, idx, true);
        off += 2;
      }
    }
  }
  // 扩展块循环：u8 id + u32 extensionLength(LE) + 载荷（5 字节紧排无填充）
  for (const ext of tile.extensions ?? []) {
    view.setUint8(off, ext.id);
    view.setUint32(off + 1, ext.declaredLength ?? ext.bytes.length, true);
    off += 5;
    u8.set(ext.bytes, off);
    off += ext.bytes.length;
  }
  return u8;
}

/** oct 8 位编码（CesiumJS octEncodeInRange：先 L1 归一化，z<0 折叠，toSNorm 量化）。 */
function octEncodeUnit(v: [number, number, number]): [number, number] {
  const l1 = Math.abs(v[0]) + Math.abs(v[1]) + Math.abs(v[2]);
  let s = v[0] / l1;
  let t = v[1] / l1;
  const z = v[2] / l1;
  if (z < 0) {
    const oldS = s;
    const oldT = t;
    s = (1 - Math.abs(oldT)) * (oldS >= 0 ? 1 : -1);
    t = (1 - Math.abs(oldS)) * (oldT >= 0 ? 1 : -1);
  }
  const toU8 = (n: number): number =>
    Math.round((Math.min(1, Math.max(-1, n)) * 0.5 + 0.5) * 255);
  return [toU8(s), toU8(t)];
}

/** 把一组法线编码为 octvertexnormals 载荷（vertexCount × 2 字节）。 */
function octNormalsBytes(vectors: Array<[number, number, number]>): Uint8Array {
  const out = new Uint8Array(vectors.length * 2);
  for (let i = 0; i < vectors.length; i++) {
    const xy = octEncodeUnit(vectors[i]);
    out[i * 2] = xy[0];
    out[i * 2 + 1] = xy[1];
  }
  return out;
}

describe('quantizedMeshDecoder', () => {
  describe('zigzag-delta 往返', () => {
    it('单值往返：decode(encode(v)) === v（含负数与边界）', () => {
      const values = [0, 1, -1, 2, -2, 32767, -32768, 65535, -65535, 123456];
      for (const value of values) {
        expect(zigzagDecode(zigzagEncode(value))).toBe(value);
      }
    });

    it('delta 序列往返：累积解码还原原始 u/v/h 通道', () => {
      // 模拟一条真实顶点轨迹（含负增量）
      const raw = [100, 200, 150, 140, 300];
      const deltas: number[] = [];
      let prev = 0;
      for (const value of raw) {
        deltas.push(value - prev);
        prev = value;
      }
      let acc = 0;
      const decoded = deltas.map((d) => (acc += zigzagDecode(zigzagEncode(d))));
      expect(decoded).toEqual(raw);
    });
  });

  describe('合成小端变体瓦片解码', () => {
    // 四角顶点瓦片：minH=100, maxH=1100（跨度 1000m）
    const cornerTile: SyntheticTile = {
      center: [1.5, 2.5, 3.5],
      vertices: [
        { u: 0, v: 0, h: 0 }, // 西南角，h = 100m
        { u: 32767, v: 0, h: 16383 }, // 东南角
        { u: 0, v: 32767, h: 32767 }, // 西北角，h = 1100m
        { u: 32767, v: 32767, h: 16383 },
      ],
      indices: [0, 1, 2, 1, 3, 2],
      minH: 100,
      maxH: 1100,
    };

    it('gzip 解压 + 解码：positions/minMax/center 正确', async () => {
      const plain = packTile(cornerTile);
      const gz = gzipSync(Buffer.from(plain));
      const raw = await decompressGzip(new Uint8Array(gz));
      expect(Array.from(raw)).toEqual(Array.from(plain));

      // z=10, x=100, y=200（geographic TMS south-up）
      const mesh = decodeQuantizedMesh(raw, 10, 100, 200);
      expect(mesh.minHeight).toBeCloseTo(100, 3);
      expect(mesh.maxHeight).toBeCloseTo(1100, 3);
      expect(mesh.center).toEqual([1.5, 2.5, 3.5]);

      // 4 顶点全在边缘 → 每个复制一个裙边顶点：8 顶点 24 floats
      expect(mesh.positions.length).toBe(8 * 3);

      // 主网格顶点位置 = ECEF(lon(u 边界), lat(v 边界), h)——真椭球约定
      // （ecefFromLonLatHeight，2026-10-22）：x=n·nx, y=n·ny, z=n(1−e²)·nz。
      const bounds = geographicTileBounds(10, 100, 200);
      const rad = Math.PI / 180;
      const ratio = 6356752.3142 / 6378137;
      const e2 = 1 - ratio * ratio;
      const ell = (latDeg: number) => {
        const sinLat = Math.sin(latDeg * rad);
        return 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
      };
      const scale0 = 1 + 100 / 6378137; // hq=0 → h = minH = 100m
      const nS = ell(bounds.south);
      const nx = Math.cos(bounds.south * rad) * Math.cos(bounds.west * rad);
      const ny = Math.cos(bounds.south * rad) * Math.sin(bounds.west * rad);
      const nz = Math.sin(bounds.south * rad);
      expect(mesh.positions[0]).toBeCloseTo(nS * nx * scale0, 5);
      expect(mesh.positions[1]).toBeCloseTo(nS * ny * scale0, 5);
      expect(mesh.positions[2]).toBeCloseTo(nS * (1 - e2) * nz * scale0, 5);

      // 顶点 2（u=0, v=32767, hq=32767）→ 西北角、最高处
      const scale2 = 1 + 1100 / 6378137;
      const nN = ell(bounds.north);
      const nx2 = Math.cos(bounds.north * rad) * Math.cos(bounds.west * rad);
      const ny2 = Math.cos(bounds.north * rad) * Math.sin(bounds.west * rad);
      const nz2 = Math.sin(bounds.north * rad);
      const p2 = Array.from(mesh.positions.slice(2 * 3, 2 * 3 + 3));
      expect(p2[0]).toBeCloseTo(nN * nx2 * scale2, 5);
      expect(p2[1]).toBeCloseTo(nN * ny2 * scale2, 5);
      expect(p2[2]).toBeCloseTo(nN * (1 - e2) * nz2 * scale2, 5);
    });

    it('基础索引高水位解码还原原始索引', () => {
      const mesh = decodeQuantizedMesh(packTile(cornerTile), 10, 100, 200);
      // 6 个基础索引 + 4 条边 × 2 三角形 × 3 索引 = 30
      expect(mesh.indices.length).toBe(30);
      expect(Array.from(mesh.indices.slice(0, 6))).toEqual([0, 1, 2, 1, 3, 2]);
    });

    it('declaredIndexCount 只覆盖第一段时仍解出全量索引（边界探测）', () => {
      const tile: SyntheticTile = {
        center: [0, 0, 0],
        vertices: [
          { u: 0, v: 0, h: 0 },
          { u: 32767, v: 0, h: 16383 },
          { u: 0, v: 32767, h: 32767 },
          { u: 32767, v: 32767, h: 16383 },
        ],
        indices: [0, 1, 2, 1, 3, 2],
        minH: 0,
        maxH: 1000,
        declaredIndexCount: 3, // 真实服务只声明第一段
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);
      expect(Array.from(mesh.indices.slice(0, 6))).toEqual([0, 1, 2, 1, 3, 2]);
    });

    it('declared 为三角形数（真实服务布局）：解出 3×declared 全量索引', () => {
      // 3×3 网格 8 个三角形；索引流按「首次出现顺序」编号（高水位可编码）。
      // 真实 8888 服务在顶点区后写的是**三角形数**（如 10/1650/690：
      // declared=5518 → 16554 个 u16 值）。旧读法只取前 1/3，瓦片近半
      // 无三角形 → sampleHeight 覆盖 ~50%（63 页实测 33%）。
      const stream = [
        0, 1, 2, 0, 2, 3, // cellA
        1, 4, 5, 1, 5, 2, // cellB
        3, 2, 6, 3, 6, 7, // cellC
        2, 5, 8, 2, 8, 6, // cellD
      ];
      const tile: SyntheticTile = {
        center: [0, 0, 0],
        vertices: [
          { u: 0, v: 0, h: 0 },
          { u: 16383, v: 0, h: 4095 },
          { u: 16383, v: 16383, h: 8191 },
          { u: 0, v: 16383, h: 2047 },
          { u: 32767, v: 0, h: 6143 },
          { u: 32767, v: 16383, h: 10239 },
          { u: 16383, v: 32767, h: 14335 },
          { u: 0, v: 32767, h: 3071 },
          { u: 32767, v: 32767, h: 12287 },
        ],
        indices: stream,
        minH: 0,
        maxH: 2000,
        declaredIndexCount: 8, // 三角形数（非值数）
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 1650, 690);
      // 基础索引 = 3×declared = 24，全部 < vertexCount 且还原原始流
      const base = Array.from(mesh.indices.slice(0, 24));
      expect(base).toEqual(stream);
      expect(Math.max(...base)).toBeLessThan(9);
    });

    it('min == max 是合法的常量高程瓦片：不告警、顶点全部落在 200m 高度', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      // h 码故意取 0 / 16383 / 32767：常量跨度下任何 hq 都还原为同一高程
      const tile: SyntheticTile = {
        center: [0, 0, 0],
        vertices: [
          { u: 0, v: 0, h: 0 },
          { u: 32767, v: 0, h: 16383 },
          { u: 0, v: 32767, h: 32767 },
          { u: 32767, v: 32767, h: 16383 },
        ],
        indices: [0, 1, 2, 1, 3, 2],
        minH: 200,
        maxH: 200,
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);
      expect(mesh.minHeight).toBe(200);
      expect(mesh.maxHeight).toBe(200);

      // 四个主顶点的 |p| / |p0| ≈ 1 + 200/6378137（p0 = h=0 的椭球位置）
      const bounds = geographicTileBounds(10, 100, 200);
      const fUs = [0, 1, 0, 1];
      const fVs = [0, 0, 1, 1];
      const expected = 1 + 200 / 6378137;
      const p0: [number, number, number] = [0, 0, 0];
      for (let i = 0; i < 4; i++) {
        const lon = bounds.west + (bounds.east - bounds.west) * fUs[i];
        const lat = bounds.south + (bounds.north - bounds.south) * fVs[i];
        ecefFromLonLatHeight(lon, lat, 0, p0);
        const norm0 = Math.hypot(p0[0], p0[1], p0[2]);
        const norm = Math.hypot(
          mesh.positions[i * 3],
          mesh.positions[i * 3 + 1],
          mesh.positions[i * 3 + 2]
        );
        expect(norm / norm0).toBeCloseTo(expected, 5);
      }
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });

    it('服务端无数据瓦片（min==max==0、真包围球半径/遮挡点）解为 0/0 且不告警', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      // 内网地形服务实测形态：全 0 高程增量、+56=包围球半径、+64=遮挡点 x
      const makeTile = (bsRadius: number): SyntheticTile => ({
        center: [0, 0, 0],
        vertices: [
          { u: 0, v: 0, h: 0 },
          { u: 32767, v: 0, h: 0 },
          { u: 0, v: 32767, h: 0 },
          { u: 32767, v: 32767, h: 0 },
        ],
        indices: [0, 1, 2, 1, 3, 2],
        minH: 0,
        maxH: 0,
        bsRadius,
        occluder: [-0.3, 0.5, 0.5],
      });
      const mesh12 = decodeQuantizedMesh(packTile(makeTile(3219.98)), 12, 6553, 2707);
      expect(mesh12.minHeight).toBe(0);
      expect(mesh12.maxHeight).toBe(0);
      const mesh11 = decodeQuantizedMesh(packTile(makeTile(6440.2)), 11, 3276, 1353);
      expect(mesh11.minHeight).toBe(0);
      expect(mesh11.maxHeight).toBe(0);
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });

    it('f32 对写 99999：告警一次并落回 0/0，包围球半径 1234.5 不漏进高程', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const tile: SyntheticTile = {
        ...cornerTile,
        headerMinH: 99999,
        headerMaxH: 99999,
        bsRadius: 1234.5,
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0][0])).toContain(
        'implausible elevation range'
      );
      expect(mesh.minHeight).toBe(0);
      expect(mesh.maxHeight).toBe(0);

      // 主顶点半径 = h=0 的椭球半径（+56 的 1234.5 若被当高程读会差 ~1.9e-4）
      const bounds = geographicTileBounds(10, 100, 200);
      const p0: [number, number, number] = [0, 0, 0];
      ecefFromLonLatHeight(bounds.west, bounds.south, 0, p0);
      const norm0 = Math.hypot(p0[0], p0[1], p0[2]);
      const norm = Math.hypot(
        mesh.positions[0],
        mesh.positions[1],
        mesh.positions[2]
      );
      expect(norm / norm0).toBeCloseTo(1, 5);
      warnSpy.mockRestore();
    });

    it('f32 对写 NaN：告警一次并落回 0/0', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const tile: SyntheticTile = {
        ...cornerTile,
        headerMinH: NaN,
        headerMaxH: NaN,
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0][0])).toContain(
        'implausible elevation range'
      );
      expect(mesh.minHeight).toBe(0);
      expect(mesh.maxHeight).toBe(0);
      warnSpy.mockRestore();
    });

    it('f32 对写等高的 99999：常量瓦片也要过物理窗口，告警一次并落回 0/0', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const tile: SyntheticTile = {
        ...cornerTile,
        headerMinH: 99999,
        headerMaxH: 99999,
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(mesh.minHeight).toBe(0);
      expect(mesh.maxHeight).toBe(0);
      warnSpy.mockRestore();
    });

    it('f32 对顺序颠倒（+24=1100、+28=100）：取较小者为 min、较大者为 max', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const tile: SyntheticTile = {
        ...cornerTile,
        headerMinH: 1100,
        headerMaxH: 100,
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);
      expect(mesh.minHeight).toBeCloseTo(100, 3);
      expect(mesh.maxHeight).toBeCloseTo(1100, 3);
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });
  });

  describe('skirt 裙边生成', () => {
    it('边缘顶点被复制且索引数增加；裙边顶点半径更小', () => {
      const tile: SyntheticTile = {
        center: [0, 0, 0],
        vertices: [
          { u: 0, v: 0, h: 0 },
          { u: 32767, v: 0, h: 16383 },
          { u: 0, v: 32767, h: 32767 },
          { u: 32767, v: 32767, h: 16383 },
        ],
        indices: [0, 1, 2, 1, 3, 2],
        minH: 100,
        maxH: 1100, // skirtDepth = max(50, 1000) = 1000m
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);

      // 4 个边缘顶点 → 4 个裙边副本：顶点数 8
      expect(mesh.positions.length).toBe(8 * 3);
      // 索引：基础 6 + 裙边 4 条边 × 2 三角形 × 3 = 30（索引数增加）
      expect(mesh.indices.length).toBe(6 + 24);

      // 裙边顶点 4（顶点 0 的副本）半径 = 原半径 × (1 - 1000/6378137)
      const norm = (i: number): number =>
        Math.hypot(
          mesh.positions[i * 3],
          mesh.positions[i * 3 + 1],
          mesh.positions[i * 3 + 2]
        );
      const ratio = norm(4) / norm(0);
      expect(ratio).toBeCloseTo(1 - 1000 / 6378137, 5);
    });

    it('近平瓦片使用最小裙深 400m（2026-10-30 提升以盖过影像壳 300m 下沉）', () => {
      const tile: SyntheticTile = {
        center: [0, 0, 0],
        vertices: [
          { u: 0, v: 0, h: 0 },
          { u: 32767, v: 32767, h: 3 },
        ],
        indices: [],
        minH: 0,
        maxH: 10, // 跨度 10 < 400 → skirtDepth = 400
      };
      const mesh = decodeQuantizedMesh(packTile(tile), 10, 100, 200);
      const norm = (i: number): number =>
        Math.hypot(
          mesh.positions[i * 3],
          mesh.positions[i * 3 + 1],
          mesh.positions[i * 3 + 2]
        );
      expect(norm(2) / norm(0)).toBeCloseTo(1 - 400 / 6378137, 5);
    });
  });

  describe('v 方向结论（south-up TMS）自检', () => {
    it('z12/x6553/y2707 中心落在湖北（lat≈+28.98, lon≈108）', () => {
      const b = geographicTileBounds(12, 6553, 2707);
      const centerLon = (b.west + b.east) / 2;
      const centerLat = (b.south + b.north) / 2;
      // south-up：lat = (2707.5)/4096*180-90 = +28.98193359375（湖北边界）
      expect(centerLat).toBeCloseTo(28.98193359375, 6);
      // north-up 解释会得到 -28.98（南半球，非湖北）——排除
      expect(centerLat).toBeGreaterThan(28.9);
      expect(centerLat).toBeLessThan(34);
      // lon = (6553.5)/8192*360-180 = 107.99560546875
      expect(centerLon).toBeCloseTo(107.99560546875, 6);
    });

    it('z0 = 2×1（EPSG:4326 geographic TMS）', () => {
      // z0 每瓦 180° 经度 × 180° 纬度（2 列 × 1 行，行跨满南北方）
      const b = geographicTileBounds(0, 0, 0);
      expect(b.west).toBe(-180);
      expect(b.east).toBe(0);
      expect(b.south).toBe(-90);
      expect(b.north).toBe(90);
      const b1 = geographicTileBounds(0, 1, 0);
      expect(b1.west).toBe(0);
      expect(b1.east).toBe(180);
      expect(b1.north).toBe(90);
    });
  });

  // 2026-12-15：7777 服务改为带 Content-Encoding: gzip（fetch 透明解压）→
  // decodeTile 若仍无条件 gunzip 会二次解压失败（Chrome 报 TypeError: Failed to fetch）。
  describe('decodeTile 按 gzip 魔数判定是否解压（Content-Encoding 双重解压回归）', () => {
    const tile: SyntheticTile = {
      center: [1.5, 2.5, 3.5],
      vertices: [
        { u: 0, v: 0, h: 0 },
        { u: 32767, v: 0, h: 16383 },
        { u: 0, v: 32767, h: 32767 },
        { u: 32767, v: 32767, h: 16383 },
      ],
      indices: [0, 1, 2, 1, 3, 2],
      minH: 100,
      maxH: 1100,
    };
    const plain = () => packTile(tile);

    function stubFetch(bodyForTile: Uint8Array, headers: Record<string, string>): void {
      vi.stubGlobal('fetch', vi.fn(async (input: unknown) => {
        const url = String(input);
        if (url.endsWith('layer.json')) {
          return new Response(JSON.stringify({ available: [] }), {
            status: 200, headers: { 'content-type': 'application/json' },
          });
        }
        return new Response(bodyForTile as unknown as BodyInit, { status: 200, headers });
      }));
    }

    it('isGzipBytes：必须看满三字节 1f 8b 08（CM=deflate）；不足三字节为 false', () => {
      const gz = new Uint8Array(gzipSync(Buffer.from(plain())));
      expect(isGzipBytes(gz)).toBe(true);
      expect(isGzipBytes(plain())).toBe(false);
      expect(isGzipBytes(new Uint8Array([0x1f, 0x8b, 0x00]))).toBe(false); // 第 3 字节不是 deflate → 不是 gzip
      expect(isGzipBytes(new Uint8Array([0x1f, 0x8b, 0x08]))).toBe(true);
      expect(isGzipBytes(new Uint8Array([0x1f, 0x8b]))).toBe(false);
      expect(isGzipBytes(new Uint8Array([0x1f]))).toBe(false);
      expect(isGzipBytes(new Uint8Array([]))).toBe(false);
    });

    it('审查反例：明文瓦片头两字节恰为 1f 8b（centerX 低 16 位尾数）不得被误判为 gzip', async () => {
      // 小端 f64 的前两字节 = 尾数低 16 位：构造首字节 0x1f、次字节 0x8b 的 centerX
      const centerX = Buffer.from([0x1f, 0x8b, 0x00, 0, 0, 0, 0, 0x40]).readDoubleLE(0);
      const colliding = packTile({ ...tile, center: [centerX, 2.5, 3.5] });
      expect(colliding[0]).toBe(0x1f);
      expect(colliding[1]).toBe(0x8b);
      expect(isGzipBytes(colliding)).toBe(false);
      expect(decodeQuantizedMesh(colliding, 10, 100, 200).minHeight).toBeCloseTo(100, 3);

      // 走 provider 全链路：带 Content-Encoding: gzip（fetch 已解压）时必须解码成功而不是 null
      stubFetch(colliding, { 'content-encoding': 'gzip' });
      const provider = new LocalQuantizedMeshProvider({ url: 'http://test.local/{z}/{x}/{y}.terrain' });
      const mesh = await provider.requestTileGeometry(10, 100, 200);
      expect(mesh).not.toBeNull();
      expect(mesh!.maxHeight).toBeCloseTo(1100, 3);
      provider.destroy();
    });

    it('服务端带 Content-Encoding: gzip（fetch 已透明解压）：明文直接解码成功', async () => {
      stubFetch(plain(), { 'content-encoding': 'gzip' });
      // 注意：这里用 native Response 模拟「fetch 已解压后的明文」；显式加 content-encoding 头
      // 只是证明 decodeTile 不再依赖该头，而是按字节魔数判定。
      const provider = new LocalQuantizedMeshProvider({ url: 'http://test.local/{z}/{x}/{y}.terrain' });
      const mesh = await provider.requestTileGeometry(10, 100, 200);
      expect(mesh).not.toBeNull();
      expect(mesh!.minHeight).toBeCloseTo(100, 3);
      expect(mesh!.maxHeight).toBeCloseTo(1100, 3);
      provider.destroy();
    });

    it('旧服务形态（无 Content-Encoding，裸 gzip 字节）：仍会解压并解码成功', async () => {
      stubFetch(new Uint8Array(gzipSync(Buffer.from(plain()))), {});
      const provider = new LocalQuantizedMeshProvider({ url: 'http://test.local/{z}/{x}/{y}.terrain' });
      const mesh = await provider.requestTileGeometry(10, 100, 200);
      expect(mesh).not.toBeNull();
      expect(mesh!.minHeight).toBeCloseTo(100, 3);
      provider.destroy();
    });

    it('反例（修复前必红）：对已解压明文再 gunzip 会失败 → 证明魔数判定不是空转', async () => {
      await expect(decompressGzip(plain())).rejects.toThrow();
    });

    afterEach(() => {
      vi.unstubAllGlobals();
    });
  });

  // octvertexnormals (id=1) / watermask (id=2) —— quantized-mesh spec v1
  // 规范核实（CesiumGS/quantized-mesh README + CesiumJS CesiumTerrainProvider）：
  //  - 扩展头 5 字节紧排：u8 extensionId + u32 extensionLength(LE)；
  //  - octvertexnormals：vertexCount × 2 字节（u8 x, u8 y，rangeMax=255）；
  //  - watermask：1 字节（0 陆 / 255 水）或 256×256 字节，行序北→南、列西→东
  //    （首字节 = 西北角）。
  describe('octvertexnormals / watermask 扩展', () => {
    const baseTile: SyntheticTile = {
      center: [0, 0, 0],
      vertices: [
        { u: 0, v: 0, h: 0 },
        { u: 32767, v: 0, h: 16383 },
        { u: 0, v: 32767, h: 32767 },
        { u: 32767, v: 32767, h: 16383 },
      ],
      indices: [0, 1, 2, 1, 3, 2],
      minH: 0,
      maxH: 1000,
      edges: { west: [0, 2], south: [0, 1], east: [1, 3], north: [2, 3] },
    };

    it('oct 编码往返：格点向量精确还原；(0,0,1) 8 位量化误差 > 1e-3（物理下限）', () => {
      // 编码器对齐 CesiumJS：L1 归一化 + z<0 折叠 + toSNorm 8 位。
      expect(octEncodeUnit([0, 0, -1])).toEqual([255, 255]);
      expect(octEncodeUnit([1, 1, 1])).toEqual([170, 170]);
      expect(octEncodeUnit([0, 0, 1])).toEqual([128, 128]);
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const vecs: Array<[number, number, number]> = [
        [0, 0, -1], // z<0 折叠区：u8(255,255) → 精确还原
        [1, 1, 1],  // s=t=z=1/3 → u8(170,170)
        [0, 0, 1],  // u8(128,128)：量化误差 ~5.5e-3（8 位固有下限，设计 <1e-3 不可达）
        [0, 1, 0],
      ];
      const mesh = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 1, bytes: octNormalsBytes(vecs) }] }),
        10, 100, 200
      );
      expect(warnSpy).not.toHaveBeenCalled();
      expect(mesh.positions.length).toBe(8 * 3); // 4 主顶点 + 4 裙边副本
      expect(mesh.normals).toBeDefined();
      const n = mesh.normals!;
      expect(n.length).toBe(mesh.positions.length);
      expect(n[0]).toBeCloseTo(0, 6);
      expect(n[1]).toBeCloseTo(0, 6);
      expect(n[2]).toBeCloseTo(-1, 6);
      const d = 1 / Math.sqrt(3);
      expect(n[3]).toBeCloseTo(d, 6);
      expect(n[4]).toBeCloseTo(d, 6);
      expect(n[5]).toBeCloseTo(d, 6);
      // (0,0,1) 误差可证伪：编码→解码不再是精确轴向量（误差 ~5.5e-3 > 1e-3）
      const axisErr = Math.hypot(n[6], n[7], n[8] - 1);
      expect(axisErr).toBeGreaterThan(1e-3);
      expect(axisErr).toBeLessThan(0.01);
      warnSpy.mockRestore();
    });

    it('octvertexnormals：任意单位向量往返误差 < 0.02，裙边副本法线为 0', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const vecs: Array<[number, number, number]> = [
        [0.3, -0.5, 0.8],
        [-0.6, 0.2, -0.77],
        [-1, -1, -1],
        [0.9, 0.1, -0.4],
      ];
      const mesh = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 1, bytes: octNormalsBytes(vecs) }] }),
        10, 100, 200
      );
      expect(warnSpy).not.toHaveBeenCalled();
      const n = mesh.normals!;
      expect(n.length).toBe(8 * 3);
      for (let i = 0; i < vecs.length; i++) {
        const len = Math.hypot(vecs[i][0], vecs[i][1], vecs[i][2]);
        const ex = vecs[i][0] / len;
        const ey = vecs[i][1] / len;
        const ez = vecs[i][2] / len;
        const dx = n[i * 3] - ex;
        const dy = n[i * 3 + 1] - ey;
        const dz = n[i * 3 + 2] - ez;
        // 8 位 oct 每分量量化 ≤ 1/255 ≈ 3.9e-3，向量往返实测 ≤ ~1.7e-2
        expect(Math.abs(dx), `vec ${i} x`).toBeLessThan(0.02);
        expect(Math.abs(dy), `vec ${i} y`).toBeLessThan(0.02);
        expect(Math.abs(dz), `vec ${i} z`).toBeLessThan(0.02);
        expect(Math.hypot(dx, dy, dz), `vec ${i} norm`).toBeLessThan(0.02);
        expect(Math.hypot(n[i * 3], n[i * 3 + 1], n[i * 3 + 2])).toBeCloseTo(1, 5);
      }
      for (let i = 4; i < 8; i++) {
        expect([n[i * 3], n[i * 3 + 1], n[i * 3 + 2]]).toEqual([0, 0, 0]);
      }
      warnSpy.mockRestore();
    });

    it('watermask 1 字节：0=all-land / 255=all-water，阈值 ≥128，sampleWaterMask 采样', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const land = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 2, bytes: Uint8Array.of(0) }] }),
        10, 100, 200
      );
      expect(land.waterMask).toEqual({ kind: 'all-land' });
      expect(land.waterMask!.pixels).toBeUndefined();
      expect(sampleWaterMask(land, 10, 100, 200, 108, 30)).toBe(false);

      const water = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 2, bytes: Uint8Array.of(255) }] }),
        10, 100, 200
      );
      expect(water.waterMask).toEqual({ kind: 'all-water' });
      expect(sampleWaterMask(water, 10, 100, 200, 108, 30)).toBe(true);

      // 抗锯齿中间值按 ≥128 判水
      const edge = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 2, bytes: Uint8Array.of(128) }] }),
        10, 100, 200
      );
      expect(edge.waterMask).toEqual({ kind: 'all-water' });
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });

    it('watermask 256×256 位图：行序北→南（首字节=西北角）、阈值 128、越界钳边', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const pixels = new Uint8Array(256 * 256);
      // 西北象限（行 0..127 = 北半、列 0..127 = 西半）置水
      for (let r = 0; r < 128; r++) {
        for (let c = 0; c < 128; c++) pixels[r * 256 + c] = 255;
      }
      // 阈值反例：像素 (col=100,row=200)=128 → 水；(col=100,row=201)=127 → 陆
      pixels[200 * 256 + 100] = 128;
      pixels[201 * 256 + 100] = 127;
      const mesh = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 2, bytes: pixels }] }),
        0, 0, 0
      );
      expect(mesh.waterMask?.kind).toBe('bitmap');
      expect(mesh.waterMask?.pixels?.length).toBe(65536);
      expect(Array.from(mesh.waterMask!.pixels!.slice(0, 4))).toEqual([255, 255, 255, 255]);
      // 西北角（lon -170, lat 80 → 行 ~14、列 ~14）→ 水
      expect(sampleWaterMask(mesh, 0, 0, 0, -170, 80)).toBe(true);
      // 同经度、南半球（行 ~241）→ 陆：若行序写反（南→北）这里会是水
      expect(sampleWaterMask(mesh, 0, 0, 0, -170, -80)).toBe(false);
      // 东北角（列 ~241）→ 陆：验证列序西→东
      expect(sampleWaterMask(mesh, 0, 0, 0, -10, 80)).toBe(false);
      // 阈值：像素 (100,200)=128 → 水；(100,201)=127 → 陆
      const lon = -180 + ((100 + 0.5) / 256) * 180;
      const lat200 = 90 - ((200 + 0.5) / 256) * 180;
      const lat201 = 90 - ((201 + 0.5) / 256) * 180;
      expect(sampleWaterMask(mesh, 0, 0, 0, lon, lat200)).toBe(true);
      expect(sampleWaterMask(mesh, 0, 0, 0, lon, lat201)).toBe(false);
      // 越界经纬度钳到边缘（不返回 null、不抛错）：lon=-200/lat=200 → 西北角 = 水
      expect(sampleWaterMask(mesh, 0, 0, 0, -200, 200)).toBe(true);
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });

    it('无扩展：normals/waterMask 不设字段（键集合不变）、sampleWaterMask 返回 null、不告警', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const oldLayout = decodeQuantizedMesh(packTile({ ...baseTile, edges: undefined }), 10, 100, 200);
      const specEdges = decodeQuantizedMesh(packTile(baseTile), 10, 100, 200);
      for (const mesh of [oldLayout, specEdges]) {
        expect(mesh.normals).toBeUndefined();
        expect(mesh.waterMask).toBeUndefined();
        expect(Object.keys(mesh).sort()).toEqual(
          ['center', 'indices', 'maxHeight', 'minHeight', 'positions', 'skirtVertexStart']
        );
        expect(sampleWaterMask(mesh, 10, 100, 200, 108, 30)).toBeNull();
      }
      // 规范边缘区只用于定位扩展起点，不改变网格几何
      expect(Array.from(specEdges.positions)).toEqual(Array.from(oldLayout.positions));
      expect(Array.from(specEdges.indices)).toEqual(Array.from(oldLayout.indices));
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });

    it('同一瓦片多个扩展（oct 后接 watermask）都解析；未知 id 按长度跳过', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const mesh = decodeQuantizedMesh(
        packTile({
          ...baseTile,
          extensions: [
            { id: 4, bytes: Uint8Array.of(1, 2, 3, 4, 5, 6, 7) }, // metadata：未知 → 跳过
            { id: 1, bytes: octNormalsBytes([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1]]) },
            { id: 2, bytes: Uint8Array.of(0) },
          ],
        }),
        10, 100, 200
      );
      expect(mesh.normals?.length).toBe(8 * 3);
      expect(mesh.waterMask).toEqual({ kind: 'all-land' });
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });

    it('反例：extensionLength 越界 → 告警一次、丢弃该扩展，网格仍正常解码', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const bytes = octNormalsBytes([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1]]);
      const mesh = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 1, declaredLength: 999999, bytes }] }),
        10, 100, 200
      );
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0][0])).toContain('declares length');
      expect(mesh.normals).toBeUndefined();
      expect(mesh.positions.length).toBe(8 * 3);
      expect(mesh.indices.length).toBe(6 + 24);
      expect(mesh.minHeight).toBe(0);
      expect(mesh.maxHeight).toBe(1000);
      warnSpy.mockRestore();
    });

    it('反例：octvertexnormals 载荷短于 vertexCount×2 → 告警一次并丢弃', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const mesh = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 1, bytes: new Uint8Array(7) }] }),
        10, 100, 200
      );
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0][0])).toContain('octvertexnormals');
      expect(mesh.normals).toBeUndefined();
      expect(mesh.positions.length).toBe(8 * 3);
      warnSpy.mockRestore();
    });

    it('反例：watermask 长度非法（3 字节）→ 告警一次并丢弃', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const mesh = decodeQuantizedMesh(
        packTile({ ...baseTile, extensions: [{ id: 2, bytes: Uint8Array.of(0, 0, 0) }] }),
        10, 100, 200
      );
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0][0])).toContain('watermask');
      expect(mesh.waterMask).toBeUndefined();
      expect(mesh.positions.length).toBe(8 * 3);
      warnSpy.mockRestore();
    });

    it('同瓦片多个损坏扩展 → 每瓦片仅告警一次（不刷屏）', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const mesh = decodeQuantizedMesh(
        packTile({
          ...baseTile,
          extensions: [
            { id: 1, bytes: new Uint8Array(2) },
            { id: 2, bytes: Uint8Array.of(1, 2, 3) },
          ],
        }),
        10, 100, 200
      );
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(mesh.normals).toBeUndefined();
      expect(mesh.waterMask).toBeUndefined();
      warnSpy.mockRestore();
    });

    it('反例：边缘区后截断的扩展头（剩 2 字节）→ 告警一次，网格成功', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const base = packTile(baseTile);
      const withTail = new Uint8Array(base.length + 2);
      withTail.set(base, 0);
      withTail[base.length] = 2;     // 只有 id + 1 字节，缺 u32 length
      withTail[base.length + 1] = 0;
      const mesh = decodeQuantizedMesh(withTail, 10, 100, 200);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0][0])).toContain('truncated extension header');
      expect(mesh.normals).toBeUndefined();
      expect(mesh.waterMask).toBeUndefined();
      expect(mesh.positions.length).toBe(8 * 3);
      warnSpy.mockRestore();
    });

    it('扩展区尾部 0 填充（对齐补零）→ 静默结束，不告警，已解析扩展保留', () => {
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const vecs: Array<[number, number, number]> = [[0, 0, -1], [0, 1, 0], [1, 0, 0], [0, 0, 1]];
      const base = packTile({ ...baseTile, extensions: [{ id: 1, bytes: octNormalsBytes(vecs) }] });
      // 3 字节（旧实现 <5 判截断头）、8/16 字节（旧实现读成 id=0/len=0 后余数判截断）都要静默
      for (const pad of [3, 8, 16]) {
        const withPad = new Uint8Array(base.length + pad); // 尾部字节默认全 0
        withPad.set(base, 0);
        const mesh = decodeQuantizedMesh(withPad, 10, 100, 200);
        expect(mesh.positions.length).toBe(8 * 3);
        expect(mesh.normals).toBeDefined();
        expect(mesh.normals![0]).toBeCloseTo(0, 6);
        expect(mesh.normals![2]).toBeCloseTo(-1, 6);
        expect(mesh.waterMask).toBeUndefined();
      }
      // 无扩展瓦片 + 尾部 0 填充同样静默
      const plain = packTile(baseTile);
      const plainPad = new Uint8Array(plain.length + 8);
      plainPad.set(plain, 0);
      const meshPlain = decodeQuantizedMesh(plainPad, 10, 100, 200);
      expect(meshPlain.positions.length).toBe(8 * 3);
      expect(meshPlain.normals).toBeUndefined();
      expect(warnSpy).not.toHaveBeenCalled();
      warnSpy.mockRestore();
    });

    it('sampleWaterMask：无 waterMask / 位图缺失 / 位图不足 65536 字节 → null', () => {
      const empty: TerrainMeshData = {
        positions: new Float32Array(0),
        indices: new Uint16Array(0),
        minHeight: 0,
        maxHeight: 0,
        center: [0, 0, 0],
      };
      expect(sampleWaterMask(empty, 0, 0, 0, 0, 0)).toBeNull();
      expect(sampleWaterMask({ ...empty, waterMask: { kind: 'bitmap' } }, 0, 0, 0, 0, 0)).toBeNull();
      expect(
        sampleWaterMask({ ...empty, waterMask: { kind: 'bitmap', pixels: new Uint8Array(10) } }, 0, 0, 0, 0, 0)
      ).toBeNull();
    });
  });
});
