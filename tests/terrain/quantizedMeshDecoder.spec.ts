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
} from '../../src/terrain/TerrainProvider';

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
  // 88 头 + 顶点 + u32 declared + 索引 + 边缘区(4×u32 计数 1..200 占位)
  const size = 92 + vCount * 6 + 4 + enc.length * 2 + 16;
  const buffer = new ArrayBuffer(size);
  const view = new DataView(buffer);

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
  // 边缘区特征：4 个 u32 计数（1..200），供边界探测识别
  for (let e = 0; e < 4; e++) {
    view.setUint32(off, 4, true);
    off += 4;
  }
  return new Uint8Array(buffer);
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
});
