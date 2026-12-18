// scripts/splats-chunk.mjs（T6 · perf-splat-lod）：CLI 参数校验、切块产物 manifest + 块 PLY
// 的守恒（Σ块数 = N、每高斯恰属一块）、重定心还原、确定性（两次运行逐字节相同）、错误退出码。
// 直接以子进程跑真实 CLI（走 esbuild 内联打包）；产物只写系统临时目录，结束即清理。
import { describe, expect, it } from 'vitest';
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { decodeSplatBuffer } from '../../src/splats/SplatLoader';
import { parseSplatManifest } from '../../src/splats/SplatManifest';
import { buildSplatPly, buildSplatSpz, SAMPLE_SPZ, type RawSplat } from './splatFixtures';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const SCRIPT = join(REPO, 'scripts', 'splats-chunk.mjs');
const SH_C0 = 0.28209479177387814;

/** 300 个位置互异的高斯（PLY 原始值：scale = ln(s)、opacity = logit(p)）。 */
function makeSourceSplats(count = 300): RawSplat[] {
  const out: RawSplat[] = [];
  for (let i = 0; i < count; i++) {
    out.push({
      pos: [(i % 10) * 2 - 10, ((i * 7) % 13) * 0.5, ((i * 3) % 11) * 0.25],
      dc: [0.2, -0.1, 0.4],
      opacity: 0.3,
      scale: [Math.log(0.05), Math.log(0.02), Math.log(0.03)],
      rot: [1, 0, 0, 0],
    });
  }
  return out;
}

/** 跑 CLI 并返回 manifest + 各块解码结果；caller 负责在 finally 清理 dir。 */
async function runChunk(outDir: string, inputPath: string, extra: string[] = []): Promise<{
  manifestJson: string;
  tiles: Array<{ id: string; url: string; data: Awaited<ReturnType<typeof decodeSplatBuffer>> }>;
}> {
  execFileSync(process.execPath, [
    SCRIPT, '--in', inputPath, '--out', outDir, '--tile-target', '64', '--seed', '7', ...extra,
  ], { encoding: 'utf8', timeout: 55_000 });
  const manifestJson = readFileSync(join(outDir, 'manifest.json'), 'utf8');
  const manifest = parseSplatManifest(manifestJson);
  const tiles: Array<{ id: string; url: string; data: Awaited<ReturnType<typeof decodeSplatBuffer>> }> = [];
  for (const tile of manifest.tiles) {
    const raw = readFileSync(join(outDir, tile.url));
    const buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
    tiles.push({ id: tile.id, url: tile.url, data: await decodeSplatBuffer(buffer, { url: tile.url }) });
  }
  return { manifestJson, tiles };
}

describe('scripts/splats-chunk.mjs', () => {
  it('切块产物：manifest 合法、守恒 300 / 300、重定心还原、直流逆变换精度达标', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'splats-chunk-spec-'));
    try {
      const splats = makeSourceSplats(300);
      const inputPath = join(dir, 'in.ply');
      writeFileSync(inputPath, new Uint8Array(buildSplatPly({ format: 'binary_little_endian', splats })));
      const outDir = join(dir, 'out');
      const { manifestJson, tiles } = await runChunk(outDir, inputPath);
      const manifest = parseSplatManifest(manifestJson);

      expect(manifest.format).toBe('cesiumgpu-splat-tiles');
      expect(manifest.version).toBe(1);
      expect(manifest.source).toEqual({ format: 'ply', coordinateSystem: null, shDegree: 0 });
      expect(manifest.tiles.length).toBeGreaterThan(1);
      expect(tiles.length).toBe(manifest.tiles.length);
      expect(manifest.tiles.reduce((sum, t) => sum + t.count, 0)).toBe(300);
      expect(manifest.totalCount).toBe(300);
      expect(manifest.generator).toMatchObject({ tool: 'scripts/splats-chunk.mjs', sourceFormat: 'ply', sourceShDegree: 0, seed: 7 });
      for (const tile of manifest.tiles) {
        expect(tile.url).toBe(`${tile.id}.ply`);
        expect(existsSync(join(outDir, tile.url))).toBe(true);
        expect(tile.bbox).toBeDefined();
        expect(tile.level).toBe(0);
      }

      // 每块解码：count 与 manifest 一致、重定心中心 / 半径与 manifest 一致、只含直流色
      const decodedAll: Array<{ pos: [number, number, number]; opacity: number; scale: [number, number, number]; rgb: [number, number, number] }> = [];
      for (let ti = 0; ti < tiles.length; ti++) {
        const { data } = tiles[ti];
        const tile = manifest.tiles[ti];
        expect(data.count).toBe(tile.count);
        expect(data.coordinateSystem).toBeNull(); // PLY 恒 null；坐标系由 manifest.source 记录
        expect(data.maxShDegree).toBe(0); // W1 切块只写直流色
        for (let a = 0; a < 3; a++) {
          expect(Math.abs(data.center[a] - tile.center[a])).toBeLessThan(1e-2);
        }
        expect(Math.abs(data.boundsRadius - tile.radius)).toBeLessThan(1e-2);
        for (let i = 0; i < data.count; i++) {
          const o = i * 16;
          decodedAll.push({
            pos: [data.center[0] + data.statics[o], data.center[1] + data.statics[o + 1], data.center[2] + data.statics[o + 2]],
            opacity: data.statics[o + 3],
            scale: [data.statics[o + 4], data.statics[o + 5], data.statics[o + 6]],
            rgb: [data.statics[o + 12], data.statics[o + 13], data.statics[o + 14]],
          });
        }
      }
      // 守恒：所有块合起来恰是原 300 个高斯（位置 2 位小数分组 + 逐项精度）
      expect(decodedAll).toHaveLength(300);
      const byPos = new Map<string, typeof decodedAll>();
      for (const item of decodedAll) {
        const key = item.pos.map((v) => v.toFixed(2)).join('|');
        const list = byPos.get(key) ?? [];
        list.push(item);
        byPos.set(key, list);
      }
      const expectedOpacity = 1 / (1 + Math.exp(-0.3));
      for (const s of splats) {
        const key = s.pos.map((v) => v.toFixed(2)).join('|');
        const list = byPos.get(key);
        expect(list, `位置 ${key} 缺失`).toBeDefined();
        expect(list!.length).toBeGreaterThanOrEqual(1);
        const got = list!.pop()!;
        expect(Math.abs(got.opacity - expectedOpacity)).toBeLessThan(1e-4);
        const expScale = s.scale.map((v) => Math.exp(v));
        for (let a = 0; a < 3; a++) {
          expect(Math.abs(got.scale[a] - expScale[a]) / expScale[a]).toBeLessThan(1e-4);
          expect(Math.abs(got.rgb[a] - (0.5 + SH_C0 * s.dc[a]))).toBeLessThan(1e-4);
        }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  it('确定性：同输入同参数两次运行 → manifest 与块文件逐字节相同', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'splats-chunk-det-'));
    try {
      const inputPath = join(dir, 'in.ply');
      writeFileSync(inputPath, new Uint8Array(buildSplatPly({ format: 'binary_little_endian', splats: makeSourceSplats(200) })));
      const a = await runChunk(join(dir, 'a'), inputPath);
      const b = await runChunk(join(dir, 'b'), inputPath);
      expect(a.manifestJson).toBe(b.manifestJson);
      const manifest = parseSplatManifest(a.manifestJson);
      for (const tile of manifest.tiles) {
        expect(readFileSync(join(dir, 'a', tile.url)).equals(readFileSync(join(dir, 'b', tile.url)))).toBe(true);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  it('源含高阶球谐（SPZ 阶 1）：块只写直流色、stderr 显式告警、manifest 记录原阶数与坐标系', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'splats-chunk-sh-'));
    try {
      const spz = await buildSplatSpz(SAMPLE_SPZ); // 2 个高斯、球谐 1 阶、无坐标系记录（= RUB）
      const inputPath = join(dir, 'in.spz');
      writeFileSync(inputPath, new Uint8Array(spz));
      const outDir = join(dir, 'out');
      const r = spawnSync(process.execPath, [SCRIPT, '--in', inputPath, '--out', outDir, '--tile-target', '64'], {
        encoding: 'utf8', timeout: 55_000,
      });
      expect(r.status).toBe(0);
      expect(r.stderr).toMatch(/球谐 1 阶/); // 高阶被丢弃不静默
      const manifest = parseSplatManifest(readFileSync(join(outDir, 'manifest.json'), 'utf8'));
      expect(manifest.source).toEqual({ format: 'ply', coordinateSystem: 'RUB', shDegree: 0 });
      expect(manifest.generator).toMatchObject({ sourceFormat: 'spz', sourceShDegree: 1 });
      const raw = readFileSync(join(outDir, manifest.tiles[0].url));
      const buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
      const data = await decodeSplatBuffer(buffer, { url: manifest.tiles[0].url });
      expect([data.count, data.maxShDegree]).toEqual([2, 0]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  it('CLI 参数错误：未知参数 / 缺 --in / 非法 --tile-target → 非零退出并给出清晰报错', () => {
    const run = (args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: 'utf8', timeout: 30_000 });
    const unknown = run(['--bogus']);
    expect(unknown.status).toBe(1);
    expect(unknown.stderr).toMatch(/未知参数 --bogus/);
    const missingIn = run(['--out', join(tmpdir(), 'never-written-splats-chunk')]);
    expect(missingIn.status).toBe(1);
    expect(missingIn.stderr).toMatch(/缺少 --in/);
    const badTarget = run(['--in', 'a.ply', '--out', 'x', '--tile-target', '0']);
    expect(badTarget.status).toBe(1);
    expect(badTarget.stderr).toMatch(/tile-target/);
  });
});
