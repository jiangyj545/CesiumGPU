/**
 * fixtures.spec.ts —— bench 夹具生成器（scripts/bench/lib/fixtures.mjs + synth-splats.mjs）
 * 与 buildSampleCityTileset.mjs 新 CLI 参数的验收测试。纯 Node（vitest node 环境），
 * 只做小规模生成（点 ≤ 4×8192、高斯 ≤ 16384、城市 scale 1），不写 16/56 MB 全量夹具。
 *
 * 覆盖：
 * ① 合成 splats：同 seed 确定性（字节级）、数量/范围/有限性、grid 布局、PLY 编码逆变换与布局。
 * ② pnts：28B 头（magic/version/byteLength/表长）、8 字节对齐、二进表布局、字节确定性、
 *    非法长度抛错；象限分布（2×2 覆盖、范围、色带、确定性）。
 * ③ points tileset.json：ENU→ECEF transform（独立公式复算）+ 4 象限瓦片。
 * ④ 城市脚本 CLI：parseCliArgs 默认/覆写/非法抛错；planForScale 网格/瓦片数；scale 1 实跑端到端。
 * ⑤ manifest：walkFiles 排序、readManifest 缺失→null、write/verify 全等、篡改/参变不通过、
 *    ensureFixture 复用/重建/force/异常传播；夹具 CLI 参数解析。
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULTS, FIXTURE_NAMES, POINTS_SITE, buildPntsBuffer, buildPointsTileset, cityFixtureParams,
  ensureCityFixture, ensureFixture, enuToEcefMatrix, fixtureDir, makePointsQuadrant,
  parseCliArgs as parseFixtureCli, readManifest, verifyFixture, walkFiles, writeManifest,
} from '../../scripts/bench/lib/fixtures.mjs';
import {
  SH_C0, encodeSplatPly, makeSyntheticSplats, mulberry32, summarizeSplatRaw,
} from '../../scripts/bench/lib/synth-splats.mjs';
import {
  parseCliArgs as parseCityCli, planForScale,
} from '../../scripts/buildSampleCityTileset.mjs';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const CITY_SCRIPT = join(REPO, 'scripts', 'buildSampleCityTileset.mjs');
const sha256 = (buf: Buffer) => createHash('sha256').update(buf).digest('hex');

const tmpDirs: string[] = [];
function makeTmp(prefix: string): string {
  const d = mkdtempSync(join(tmpdir(), prefix));
  tmpDirs.push(d);
  return d;
}
afterAll(() => {
  for (const d of tmpDirs) rmSync(d, { recursive: true, force: true });
});

describe('synth-splats（确定性合成 3DGS 数据）', () => {
  it('同 seed 两次生成逐元素完全一致，不同 seed 不同', () => {
    const a = makeSyntheticSplats({ count: 4096, seed: 42 });
    const b = makeSyntheticSplats({ count: 4096, seed: 42 });
    const c = makeSyntheticSplats({ count: 4096, seed: 43 });
    for (const key of ['positions', 'scales', 'rotations', 'rgb', 'opacity'] as const) {
      expect(Array.from(a[key])).toEqual(Array.from(b[key]));
    }
    expect(a.positions[0]).not.toBe(c.positions[0]);
    expect(sha256(Buffer.from(encodeSplatPly(a)))).toBe(sha256(Buffer.from(encodeSplatPly(b))));
  });

  it('PLY 同 seed 字节一致（4096 高斯完整编码哈希）', () => {
    const raw = makeSyntheticSplats({ count: 1024, seed: 7, layout: 'grid' });
    expect(sha256(Buffer.from(encodeSplatPly(raw)))).toBe(sha256(Buffer.from(encodeSplatPly(raw))));
  });

  it('数量 / 范围 / 有限性（mixed 与 grid 两种布局）', () => {
    for (const layout of ['mixed', 'grid'] as const) {
      const raw = makeSyntheticSplats({ count: 8192, seed: 20261218, layout });
      const s = summarizeSplatRaw(raw);
      expect(s.count).toBe(8192);
      expect(s.finite).toBe(true);
      // x / z 在 ±145 m 内；y ≥ 0.05（外围/团块/地形均不低于地面）
      expect(s.bounds.min[0]).toBeGreaterThanOrEqual(-145.01);
      expect(s.bounds.max[0]).toBeLessThanOrEqual(145.01);
      expect(s.bounds.min[1]).toBeGreaterThanOrEqual(0.049);
      expect(s.bounds.min[2]).toBeGreaterThanOrEqual(-145.01);
      // 尺度 2~15 cm、不透明度 0.55~0.95（闭区间，浮点容差）
      expect(s.scale.min).toBeGreaterThanOrEqual(0.02 - 1e-6);
      expect(s.scale.max).toBeLessThanOrEqual(0.15 + 1e-6);
      expect(s.opacity.min).toBeGreaterThanOrEqual(0.55 - 1e-6);
      expect(s.opacity.max).toBeLessThanOrEqual(0.95 + 1e-6);
      expect(s.rgb.min).toBeGreaterThanOrEqual(0.05 - 1e-6);
      expect(s.rgb.max).toBeLessThanOrEqual(0.98 + 1e-6);
      // 四元数单位长度
      for (let i = 0; i < 64; i++) {
        const o = i * 4;
        const len = Math.hypot(raw.rotations[o], raw.rotations[o + 1], raw.rotations[o + 2], raw.rotations[o + 3]);
        expect(Math.abs(len - 1)).toBeLessThan(1e-5);
      }
      if (layout === 'grid') {
        // grid 只铺地形片：|x|,|z| ≤ 100
        expect(Math.abs(s.bounds.min[0])).toBeLessThanOrEqual(100.01);
        expect(Math.abs(s.bounds.max[0])).toBeLessThanOrEqual(100.01);
        expect(Math.abs(s.bounds.min[2])).toBeLessThanOrEqual(100.01);
        expect(Math.abs(s.bounds.max[2])).toBeLessThanOrEqual(100.01);
      }
    }
  });

  it('mixed 布局三段配额按索引区间：前 55% 地形片 / 中 25% 团块 / 后 20% 外围环', () => {
    const n = 10000;
    const raw = makeSyntheticSplats({ count: n, seed: 20261218, layout: 'mixed' });
    const nTerrain = Math.floor(n * 0.55);
    const nCluster = Math.floor(n * 0.25);
    const px = (i: number, k: number) => raw.positions[i * 3 + k];
    // 前 55%：地形片 |x|,|z| ≤ 100、y ∈ [0.5, 14]（terrainHeight 夹 [0.5,14]）
    for (let i = 0; i < nTerrain; i++) {
      expect(Math.abs(px(i, 0))).toBeLessThanOrEqual(100);
      expect(Math.abs(px(i, 2))).toBeLessThanOrEqual(100);
      expect(px(i, 1)).toBeGreaterThanOrEqual(0.5 - 1e-6);
      expect(px(i, 1)).toBeLessThanOrEqual(14 + 1e-6);
    }
    // 中 25%：团块（拉高斯）|x|,|z| ≤ 140、y ≥ 0.05
    for (let i = nTerrain; i < nTerrain + nCluster; i += 37) {
      expect(Math.abs(px(i, 0))).toBeLessThanOrEqual(140);
      expect(Math.abs(px(i, 2))).toBeLessThanOrEqual(140);
      expect(px(i, 1)).toBeGreaterThanOrEqual(0.05 - 1e-6);
    }
    // 后 20%：外围环 r ∈ [100, 145)、y ∈ [0.5, 12.5)
    for (let i = nTerrain + nCluster; i < n; i += 3) {
      const r = Math.hypot(px(i, 0), px(i, 2));
      expect(r).toBeGreaterThanOrEqual(100 - 1e-3);
      expect(r).toBeLessThanOrEqual(145 + 1e-3);
      expect(px(i, 1)).toBeGreaterThanOrEqual(0.5);
      expect(px(i, 1)).toBeLessThan(12.5);
    }
  });

  it('PLY 编码：头/步长/逆变换（rot_0=w、scale=ln、opacity logit、f_dc=(rgb−0.5)/SH_C0）', () => {
    const raw = makeSyntheticSplats({ count: 16, seed: 5, layout: 'grid' });
    const ply = encodeSplatPly(raw);
    const text = Buffer.from(ply.subarray(0, 512)).toString('latin1');
    expect(text.startsWith('ply\nformat binary_little_endian 1.0\nelement vertex 16\n')).toBe(true);
    for (const prop of ['x', 'y', 'z', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'opacity', 'f_dc_0', 'f_dc_1', 'f_dc_2']) {
      expect(text).toContain(`property float ${prop}\n`);
    }
    const headerLen = text.indexOf('end_header\n') + 'end_header\n'.length;
    expect(ply.length).toBe(headerLen + 16 * 14 * 4);
    expect(SH_C0).toBeCloseTo(0.28209479177387814, 15);
    const dv = new DataView(ply.buffer, ply.byteOffset + headerLen, 16 * 56);
    const logit = (p: number) => { const c = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(c / (1 - c)); };
    for (const i of [0, 7, 15]) {
      const o = i * 56;
      expect(dv.getFloat32(o, true)).toBeCloseTo(raw.positions[i * 3], 5);
      expect(dv.getFloat32(o + 4, true)).toBeCloseTo(raw.positions[i * 3 + 1], 5);
      expect(dv.getFloat32(o + 8, true)).toBeCloseTo(raw.positions[i * 3 + 2], 5);
      expect(dv.getFloat32(o + 12, true)).toBeCloseTo(Math.log(raw.scales[i * 3]), 5);
      expect(dv.getFloat32(o + 16, true)).toBeCloseTo(Math.log(raw.scales[i * 3 + 1]), 5);
      expect(dv.getFloat32(o + 20, true)).toBeCloseTo(Math.log(raw.scales[i * 3 + 2]), 5);
      // rot_0..3 = w,x,y,z
      for (let k = 0; k < 4; k++) {
        const src = raw.rotations[i * 4 + ((k + 3) % 4)];
        expect(dv.getFloat32(o + 24 + k * 4, true)).toBeCloseTo(src, 5);
      }
      expect(dv.getFloat32(o + 40, true)).toBeCloseTo(logit(raw.opacity[i]), 4);
      expect(dv.getFloat32(o + 44, true)).toBeCloseTo((raw.rgb[i * 3] - 0.5) / SH_C0, 4);
      expect(dv.getFloat32(o + 48, true)).toBeCloseTo((raw.rgb[i * 3 + 1] - 0.5) / SH_C0, 4);
      expect(dv.getFloat32(o + 52, true)).toBeCloseTo((raw.rgb[i * 3 + 2] - 0.5) / SH_C0, 4);
    }
  });

  it('数组长度不自洽时 encodeSplatPly 抛错', () => {
    const raw = makeSyntheticSplats({ count: 4, seed: 1 });
    expect(() => encodeSplatPly({ ...raw, scales: raw.scales.subarray(3) })).toThrow(/长度不自洽/);
    expect(() => makeSyntheticSplats({ count: -1 })).toThrow();
    expect(() => makeSyntheticSplats({ count: 4, layout: 'nope' as never })).toThrow();
  });

  it('mulberry32 确定性序列在 [0,1)', () => {
    const r1 = mulberry32(123);
    const r2 = mulberry32(123);
    for (let i = 0; i < 100; i++) {
      const v = r1();
      expect(v).toBe(r2());
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
    }
  });
});

describe('pnts 容器与象限点（points-1m）', () => {
  it('buildPntsBuffer 头/对齐/二进表布局', () => {
    const n = 1000;
    const positions = new Float32Array(n * 3);
    const colors = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) {
      positions[i * 3] = i;
      positions[i * 3 + 1] = -i;
      positions[i * 3 + 2] = i * 0.5;
      colors[i * 4] = 10; colors[i * 4 + 1] = 20; colors[i * 4 + 2] = 30; colors[i * 4 + 3] = 255;
    }
    const { buffer, byteLength, pointsLength, featureTableJson } = buildPntsBuffer({ positions, colors });
    const dv = new DataView(buffer);
    expect(pointsLength).toBe(n);
    expect(dv.getUint32(0, true)).toBe(0x73746e70); // 'pnts' LE
    expect(dv.getUint32(4, true)).toBe(1);
    expect(dv.getUint32(8, true)).toBe(byteLength);
    const ftLen = dv.getUint32(12, true);
    const ftBinLen = dv.getUint32(16, true);
    const btJsonLen = dv.getUint32(20, true);
    const btBinLen = dv.getUint32(24, true);
    expect(ftBinLen).toBe(n * 16);
    expect(btJsonLen).toBe(0);
    expect(btBinLen).toBe(0);
    expect(byteLength).toBe(28 + ftLen + ftBinLen);
    expect(byteLength % 8).toBe(0);
    expect((28 + ftLen) % 8).toBe(0);
    // JSON 表：可解析、与返回对象一致、尾部空格补齐
    const jsonBytes = new Uint8Array(buffer, 28, ftLen);
    const parsed = JSON.parse(new TextDecoder().decode(jsonBytes).trimEnd());
    expect(parsed).toEqual(featureTableJson);
    expect(parsed.POINTS_LENGTH).toBe(n);
    expect(parsed.POSITION.byteOffset).toBe(0);
    expect(parsed.RGBA.byteOffset).toBe(n * 12);
    for (let k = 28 + new TextEncoder().encode(JSON.stringify(featureTableJson)).length; k < 28 + ftLen; k++) {
      expect(new Uint8Array(buffer)[k]).toBe(0x20);
    }
    // 二进表：POSITION f32×3 在 0 起，RGBA u8×4 在 12n 起
    const binStart = 28 + ftLen;
    expect(binStart + n * 16).toBe(byteLength);
    const f = new Float32Array(buffer, binStart, n * 3);
    expect(f[0]).toBe(0);
    expect(f[1]).toBe(-0);
    expect(f[5]).toBe(0.5);
    const c = new Uint8Array(buffer, binStart + n * 12, n * 4);
    expect(Array.from(c.subarray(0, 4))).toEqual([10, 20, 30, 255]);
    expect(Array.from(c.subarray((n - 1) * 4, n * 4))).toEqual([10, 20, 30, 255]);
  });

  it('buildPntsBuffer 字节确定性 & 非法长度抛错', () => {
    const q = makePointsQuadrant({ count: 64, seed: 9, tileIndex: 0 });
    const a = buildPntsBuffer(q);
    const b = buildPntsBuffer(q);
    expect(sha256(Buffer.from(a.buffer))).toBe(sha256(Buffer.from(b.buffer)));
    expect(() => buildPntsBuffer({ positions: new Float32Array(6), colors: new Uint8Array(7) })).toThrow(/RGBA/);
    expect(() => buildPntsBuffer({ positions: new Float32Array(4), colors: new Uint8Array(0) })).toThrow(/3 的倍数/);
    expect(() => buildPntsBuffer({ positions: new Float32Array(0), colors: new Uint8Array(0) })).toThrow(/POINTS_LENGTH/);
  });

  it('4 象限确定性分布：2×2 覆盖、范围、色带、tileIndex 隔离', () => {
    const count = 2048;
    const quads = [0, 1, 2, 3].map((tileIndex) => makePointsQuadrant({ count, seed: 20261218, tileIndex }));
    for (let k = 0; k < 4; k++) {
      const { positions, colors } = quads[k];
      const xMin = k & 1 ? 0 : -50;
      const yMin = (k >> 1) & 1 ? 0 : -50;
      for (let i = 0; i < count; i++) {
        const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
        expect(x).toBeGreaterThanOrEqual(xMin);
        expect(x).toBeLessThanOrEqual(xMin + 50);
        expect(y).toBeGreaterThanOrEqual(yMin);
        expect(y).toBeLessThanOrEqual(yMin + 50);
        expect(z).toBeGreaterThanOrEqual(0);
        expect(z).toBeLessThanOrEqual(20);
        expect(colors[i * 4 + 3]).toBe(255);
      }
      // 色带随高度（亮度必须随 z 强变化，探针亮度方差判据依赖它）：
      // r = 20+235·t、g = 60+170·t、b = 220−60·t（±1 舍入）
      for (const i of [0, 500, count - 1]) {
        const t = positions[i * 3 + 2] / 20;
        expect(Math.abs(colors[i * 4] - Math.round(20 + 235 * t))).toBeLessThanOrEqual(1);
        expect(Math.abs(colors[i * 4 + 1] - Math.round(60 + 170 * t))).toBeLessThanOrEqual(1);
        expect(Math.abs(colors[i * 4 + 2] - Math.round(220 - 60 * t))).toBeLessThanOrEqual(1);
      }
    }
    // 同参数再生成逐字节一致；不同 tileIndex 不同
    const again = makePointsQuadrant({ count, seed: 20261218, tileIndex: 3 });
    expect(Array.from(again.positions)).toEqual(Array.from(quads[3].positions));
    expect(quads[0].positions[0]).not.toBe(quads[1].positions[0]);
  });

  it('buildPointsTileset：4 象限子瓦片 + ENU→ECEF 根 transform', () => {
    const ts = buildPointsTileset(POINTS_SITE.lon, POINTS_SITE.lat);
    expect(ts.asset.version).toBe('1.1');
    expect(ts.root.refine).toBe('REPLACE');
    expect(ts.root.geometricError).toBe(10000);
    expect(ts.root.children).toHaveLength(4);
    expect(ts.root.boundingVolume.box).toHaveLength(12);
    expect(ts.root.transform).toHaveLength(16);
    for (let k = 0; k < 4; k++) {
      const c = ts.root.children[k];
      expect(c.geometricError).toBe(0);
      expect(c.content.uri).toBe(`tiles/pnts_${k}.pnts`);
      expect(c.boundingVolume.box).toHaveLength(12);
      const bx = c.boundingVolume.box!;
      // 象限中心：x = (k&1) ? 25 : -25；y = ((k>>1)&1) ? 25 : -25
      expect(bx[0]).toBe(k & 1 ? 25 : -25);
      expect(bx[1]).toBe((k >> 1) & 1 ? 25 : -25);
      // 子瓦片 2×2 应覆盖根盒 [-50,50]×[-50,50]：中心 ± 半宽 = [-51, 51] 覆盖 root 半宽 51
      expect(bx[3]).toBeGreaterThanOrEqual(25);
    }
    // transform 前三列正交单位（旋转块），末列为 ECEF 位置；与独立公式复算一致
    const m = enuToEcefMatrix(POINTS_SITE.lon, POINTS_SITE.lat, 0);
    const lon = POINTS_SITE.lon * Math.PI / 180, lat = POINTS_SITE.lat * Math.PI / 180;
    const a = 6378137.0, e2 = 1 - (6356752.3142 ** 2) / (a * a);
    const N = a / Math.sqrt(1 - e2 * Math.sin(lat) ** 2);
    expect(m[12]).toBeCloseTo(N * Math.cos(lat) * Math.cos(lon), 6);
    expect(m[13]).toBeCloseTo(N * Math.cos(lat) * Math.sin(lon), 6);
    expect(m[14]).toBeCloseTo(N * (1 - e2) * Math.sin(lat), 6);
    // 东向列 = m[0..2] 应与位置水平分量同向（与 site 经度一致）
    expect(m[0]).toBeCloseTo(-Math.sin(lon), 12);
    expect(m[1]).toBeCloseTo(Math.cos(lon), 12);
    expect(m[2]).toBe(0);
    // 列 0/1/2 单位长度 + 两两正交
    const col = (i: number) => [m[i * 4], m[i * 4 + 1], m[i * 4 + 2]];
    for (let i = 0; i < 3; i++) {
      expect(Math.hypot(...col(i))).toBeCloseTo(1, 12);
      for (let j = i + 1; j < 3; j++) {
        const d = col(i)[0] * col(j)[0] + col(i)[1] * col(j)[1] + col(i)[2] * col(j)[2];
        expect(Math.abs(d)).toBeLessThan(1e-12);
      }
    }
  });
});

describe('buildSampleCityTileset CLI（--out / --scale / --gltf-content）', () => {
  it('parseCliArgs：缺省 / 覆写 / 非法抛错', () => {
    expect(parseCityCli([])).toEqual({ out: null, scale: 1, gltfContent: false });
    expect(parseCityCli(['--out', 'tmp/x', '--scale', '2'])).toEqual({ out: 'tmp/x', scale: 2, gltfContent: false });
    expect(parseCityCli(['--scale', '3', '--gltf-content'])).toEqual({ out: null, scale: 3, gltfContent: true });
    expect(parseCityCli(['--unknown', 'zzz', '--scale', '1'])).toEqual({ out: null, scale: 1, gltfContent: false });
    expect(() => parseCityCli(['--out'])).toThrow(/--out/);
    expect(() => parseCityCli(['--scale'])).toThrow(/--scale/);
    expect(() => parseCityCli(['--scale', '0'])).toThrow(/--scale/);
    expect(() => parseCityCli(['--scale', '17'])).toThrow(/--scale/);
    expect(() => parseCityCli(['--scale', '1.5'])).toThrow(/--scale/);
    expect(() => parseCityCli(['--scale', 'abc'])).toThrow(/--scale/);
  });

  it('planForScale：scale 1 与原布局一致，scale 2 → 160 瓦片 / 5120 栋', () => {
    expect(planForScale(1)).toMatchObject({
      gridCols: 32, gridRows: 40, tilesX: 4, tilesY: 5, buildings: 1280, tileCount: 40,
      eastMeters: 3200, northMeters: 4000,
    });
    expect(planForScale(2)).toMatchObject({
      gridCols: 64, gridRows: 80, tilesX: 8, tilesY: 10, buildings: 5120, tileCount: 160,
      eastMeters: 6400, northMeters: 8000,
    });
    expect(() => planForScale(0)).toThrow();
    expect(() => planForScale(17)).toThrow();
  });

  it('scale 1 实跑（b3dm）：规范 28B 头 + 40 瓦片子树 + 幂等字节一致', () => {
    const outA = join(makeTmp('city-b3dm-a-'), 'city');
    const r1 = spawnSync(process.execPath, [CITY_SCRIPT, '--out', outA, '--scale', '1'], { encoding: 'utf8' });
    expect(r1.status, r1.stderr).toBe(0);
    expect(r1.stdout).toContain('scale=1');
    expect(r1.stdout).toContain('content=b3dm');
    const tilesetPath = join(outA, 'tileset.json');
    expect(existsSync(tilesetPath)).toBe(true);
    const ts = JSON.parse(readFileSync(tilesetPath, 'utf8'));
    expect(ts.asset.version).toBe('1.1');
    expect(ts.root.refine).toBe('REPLACE');
    expect(ts.root.transform).toHaveLength(16);
    expect(ts.root.children).toHaveLength(20); // 4×5 L0
    for (let i = 0; i < 20; i++) {
      const l0 = ts.root.children[i];
      expect(l0.content.uri).toMatch(/^tiles\/l0_\d+_\d+\.b3dm$/);
      expect(l0.children).toHaveLength(1);
      expect(l0.children[0].content.uri).toMatch(/^tiles\/l1_\d+_\d+\.b3dm$/);
    }
    // 抽查一个 b3dm：magic/version/byteLength == 文件长、28B 规范头（btBinLen@24=0）
    const b3dmPath = join(outA, ts.root.children[0].content.uri);
    const buf = readFileSync(b3dmPath);
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    expect(dv.getUint32(0, true)).toBe(0x6d643362); // 'b3dm'
    expect(dv.getUint32(4, true)).toBe(1);
    expect(dv.getUint32(8, true)).toBe(buf.length);
    expect(buf.length % 8).toBe(0);
    const ftJsonLen = dv.getUint32(12, true);
    expect(dv.getUint32(16, true)).toBe(0);
    const btJsonLen = dv.getUint32(20, true);
    expect(dv.getUint32(24, true)).toBe(0);
    expect((28 + ftJsonLen) % 8).toBe(0);
    expect((28 + ftJsonLen + btJsonLen) % 8).toBe(0);
    expect(JSON.parse(buf.subarray(28, 28 + ftJsonLen).toString('utf8')).BATCH_LENGTH).toBeGreaterThan(0);
    // 同参数再生成一次 → 全部瓦片字节一致
    const outB = join(makeTmp('city-b3dm-b-'), 'city');
    const r2 = spawnSync(process.execPath, [CITY_SCRIPT, '--out', outB, '--scale', '1'], { encoding: 'utf8' });
    expect(r2.status, r2.stderr).toBe(0);
    expect(readFileSync(join(outB, 'tileset.json')).equals(readFileSync(tilesetPath))).toBe(true);
    expect(readFileSync(join(outB, ts.root.children[0].content.uri)).equals(buf)).toBe(true);
  });

  it('scale 1 实跑（--gltf-content）：写 3D Tiles 1.1 .glb 直链、不写 b3dm', () => {
    const out = join(makeTmp('city-gltf-'), 'city');
    const r = spawnSync(process.execPath, [CITY_SCRIPT, '--out', out, '--scale', '1', '--gltf-content'], { encoding: 'utf8' });
    expect(r.status, r.stderr).toBe(0);
    expect(r.stdout).toContain('glb (3D Tiles 1.1)');
    const ts = JSON.parse(readFileSync(join(out, 'tileset.json'), 'utf8'));
    expect(ts.root.children).toHaveLength(20);
    expect(ts.root.children[0].content.uri).toMatch(/^tiles\/l0_\d+_\d+\.glb$/);
    const glb = readFileSync(join(out, ts.root.children[0].content.uri));
    expect(glb.readUInt32LE(0)).toBe(0x46546c67); // 'glTF'
    expect(glb.readUInt32LE(4)).toBe(2);
    expect(glb.readUInt32LE(8)).toBe(glb.length);
    expect(existsSync(join(out, 'tiles', 'l0_0_0.b3dm'))).toBe(false);
  });
});

describe('manifest 与 ensureFixture（夹具缓存与校验）', () => {
  const params = { a: 1, nested: { z: 2, b: 3 }, arr: [3, 1, 2] };
  const dirName = 'demo-fixture';
  const makeDir = () => {
    const dir = join(makeTmp('fx-'), dirName);
    mkdirSync(join(dir, 'sub'), { recursive: true });
    writeFileSync(join(dir, 'b.txt'), 'bravo');
    writeFileSync(join(dir, 'sub', 'a.bin'), Buffer.from([0, 1, 2, 3]));
    return dir;
  };

  it('walkFiles 递归且排序稳定（posix 相对路径）', () => {
    const dir = makeDir();
    expect(walkFiles(dir)).toEqual(['b.txt', 'sub/a.bin']);
    expect(walkFiles(join(dir, 'missing'))).toEqual([]);
  });

  it('readManifest：缺失 → null；writeManifest → verifyFixture 全等', () => {
    const dir = makeDir();
    expect(readManifest(dir)).toBeNull();
    expect(verifyFixture(dir, params, dirName).ok).toBe(false);
    const { manifest, totalBytes } = writeManifest(dir, dirName, params);
    expect(totalBytes).toBe(5 + 4);
    expect(Object.keys(manifest.files).sort()).toEqual(['b.txt', 'sub/a.bin']);
    expect(manifest.files['b.txt']).toEqual({ bytes: 5, sha256: sha256(Buffer.from('bravo')) });
    expect(readManifest(dir)).toEqual(manifest);
    const v = verifyFixture(dir, params, dirName);
    expect(v.ok).toBe(true);
    // 键顺序不同的等价 params 仍命中
    expect(verifyFixture(dir, { arr: [3, 1, 2], nested: { b: 3, z: 2 }, a: 1 }, dirName).ok).toBe(true);
  });

  it('verifyFixture 失败路径：params 变、多文件、改内容、坏 manifest，均返回 reason', () => {
    const dir = makeDir();
    writeManifest(dir, dirName, params);
    expect(verifyFixture(dir, { ...params, a: 2 }, dirName).reason).toContain('params');
    expect(verifyFixture(dir, params, 'other-name').reason).toContain('name');
    writeFileSync(join(dir, 'extra.txt'), 'x');
    expect(verifyFixture(dir, params, dirName).reason).toContain('文件集合');
    rmSync(join(dir, 'extra.txt'));
    writeFileSync(join(dir, 'b.txt'), 'BRAVO');
    expect(verifyFixture(dir, params, dirName).reason).toContain('b.txt');
    writeFileSync(join(dir, 'manifest.json'), '{not json');
    const bad = verifyFixture(dir, params, dirName);
    expect(bad.ok).toBe(false);
    expect(bad.reason).toContain('解析失败');
  });

  it('ensureFixture：首次生成、命中复用、params 变重建、force 重建、异步 generate', async () => {
    const dir = join(makeTmp('ensure-'), 'x');
    let calls = 0;
    const generate = async (d: string) => {
      calls += 1;
      await new Promise((r) => setTimeout(r, 5));
      writeFileSync(join(d, 'f.txt'), `gen-${calls}`);
    };
    const r1 = await ensureFixture({ name: 'x', dir, params: { v: 1 }, generate });
    expect(r1.generated).toBe(true);
    expect(r1.fileCount).toBe(1);
    expect(calls).toBe(1);
    const r2 = await ensureFixture({ name: 'x', dir, params: { v: 1 }, generate });
    expect(r2.generated).toBe(false);
    expect(r2.reason).toBeNull();
    expect(calls).toBe(1);
    const r3 = await ensureFixture({ name: 'x', dir, params: { v: 2 }, generate });
    expect(r3.generated).toBe(true);
    expect(calls).toBe(2);
    expect(readFileSync(join(dir, 'f.txt'), 'utf8')).toBe('gen-2');
    const r4 = await ensureFixture({ name: 'x', dir, params: { v: 2 }, force: true, generate });
    expect(r4.generated).toBe(true);
    expect(calls).toBe(3);
    // 生成抛错 → 错误向上传播（不吞）
    await expect(ensureFixture({
      name: 'x', dir, params: { v: 3 }, force: true,
      generate: () => { throw new Error('boom'); },
    })).rejects.toThrow('boom');
  });

  it('ensureCityFixture：format 决定目录名/params（gltf → <runDir>/fixtures/city-gltf）', async () => {
    const runDir = makeTmp('city-gltf-ensure-');
    const r = await ensureCityFixture({ runDir, scale: 1, format: 'gltf', log: () => {} });
    expect(r.name).toBe('city-gltf');
    expect(r.dir).toBe(join(runDir, 'fixtures', 'city-gltf'));
    expect(r.generated).toBe(true);
    expect(verifyFixture(r.dir, cityFixtureParams({ scale: 1, format: 'gltf' }), 'city-gltf').ok).toBe(true);
    expect(existsSync(join(r.dir, 'tileset.json'))).toBe(true);
    expect(existsSync(join(r.dir, 'tiles', 'l0_0_0.glb'))).toBe(true);
    // 同参数再次 ensure → 命中缓存不重建
    const r2 = await ensureCityFixture({ runDir, scale: 1, format: 'gltf', log: () => {} });
    expect(r2.generated).toBe(false);
    expect(r2.fileCount).toBe(r.fileCount);
    // b3dm 版与 gltf 版目录互不覆盖
    const b = await ensureCityFixture({ runDir, scale: 1, format: 'b3dm', log: () => {} });
    expect(b.name).toBe('city-b3dm');
    expect(b.dir).toBe(join(runDir, 'fixtures', 'city-b3dm'));
    expect(existsSync(join(r.dir, 'tileset.json'))).toBe(true);
  });

  it('夹具常量与路径助手', () => {
    expect(FIXTURE_NAMES).toEqual(['city-b3dm', 'city-gltf', 'points-1m', 'splats-1m']);
    expect(DEFAULTS.cityScale).toBe(2);
    expect(DEFAULTS.pointsPerTile).toBe(262144);
    expect(DEFAULTS.splatCount).toBe(1048576);
    expect(fixtureDir('R', 'points-1m')).toBe(join('R', 'fixtures', 'points-1m'));
  });

  it('夹具 CLI parseCliArgs：run-dir / force / only / help / 未知参数抛错', () => {
    expect(parseFixtureCli(['--run-dir', 'out', '--force', '--only', 'city-b3dm,points-1m'])).toEqual({
      help: false, runDir: 'out', force: true, only: ['city-b3dm', 'points-1m'],
    });
    expect(parseFixtureCli(['--run-dir=out'])).toMatchObject({ help: false });
    expect(parseFixtureCli(['--help']).help).toBe(true);
    expect(() => parseFixtureCli(['--run-dir'])).toThrow(/--run-dir/);
    expect(() => parseFixtureCli(['--bogus'])).toThrow(/未知参数/);
  });
});



