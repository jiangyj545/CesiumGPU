#!/usr/bin/env node
/**
 * buildOsgbSample.mjs – 生成 OSGB 倾斜摄影合成样本（白模城市，2 级 LOD）。
 *
 * 用 esbuild 把 src/loader/OsgbWriter.ts 打成单文件 ESM 后调用
 * createSampleOsgbTileset()，把 .osgb 与外部纹理 PNG 写到 public/data/osgb/sample/
 * （供 114 页与手工检查；单测直接用内存产物，不依赖本脚本）。
 *
 * 用法：node scripts/buildOsgbSample.mjs   （幂等：固定种子、覆盖输出，总体 ≤ 2 MB）
 *
 * 目录（ContextCapture / Smart3D 约定）：
 *   Tile_+000_+000/Tile_+000_+000.osgb             根 PagedLOD（RangeList → L0，无几何）
 *   Tile_+000_+000/Tile_+000_+000_L0_0.osgb        全城 256 栋体块（10 三角/栋，内嵌 8×8 rgba 纹理）
 *   Tile_+000_+000/Tile_+000_+000_L1_{0..3}.osgb   四象限细节（22 三角/栋：墙体 + 双坡屋顶 + 设备盒，
 *                                                  外部 facade.png）
 *   Tile_+000_+000/facade.png                      64×64 立面贴图（4×4 窗格）
 *
 * LOD 判定（DISTANCE_FROM_EYE_POINT，视点 → LOD 中心距离 < 3000 m 细化到 L1）：
 *   1 km 俯视 → L1；20 km 俯视 → 只 L0。
 */

import { mkdirSync, writeFileSync, statSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { deflateSync } from 'node:zlib';
import { build } from 'esbuild';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const OUT_DIR = join(REPO_ROOT, 'public/data/osgb/sample');
const BUNDLE = join(REPO_ROOT, '.omc/tmp/c-list/osgb-writer.mjs');
const MAX_TOTAL_BYTES = 2 * 1024 * 1024;

// ── 最小 PNG 编码器（RGBA8，无滤波，zlib deflate）────────────────────────────

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (const b of bytes) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const typeBytes = [...type].map((ch) => ch.charCodeAt(0));
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.byteLength, 0);
  const body = Buffer.concat([Buffer.from(typeBytes), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([length, body, crc]);
}

/** RGBA8 像素 → PNG 字节。 */
export function encodePngRgba(width, height, rgba) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;   // bit depth
  ihdr[9] = 6;   // color type RGBA
  ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0; // filter: None
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  return Buffer.concat([
    Buffer.from(PNG_SIGNATURE),
    chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw, { level: 9 })),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

// ── 主流程 ───────────────────────────────────────────────────────────────────

async function main() {
  const t0 = Date.now();
  // 1. esbuild 打包写出器（单文件 ESM，node 平台）
  await build({
    entryPoints: [join(REPO_ROOT, 'src/loader/OsgbWriter.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    target: 'es2020',
    outfile: BUNDLE,
    logLevel: 'error',
  });
  const { createSampleOsgbTileset } = await import(pathToFileURL(BUNDLE).href);

  // 2. 生成 + 落盘（整体重建，避免残留旧文件）
  const sample = createSampleOsgbTileset();
  rmSync(OUT_DIR, { recursive: true, force: true });
  let total = 0;
  for (const [rel, bytes] of sample.files) {
    const target = join(OUT_DIR, ...rel.split('/'));
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, bytes);
    total += statSync(target).size;
  }
  for (const [rel, texture] of sample.textures) {
    const target = join(OUT_DIR, ...rel.split('/'));
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, encodePngRgba(texture.width, texture.height, texture.rgba));
    total += statSync(target).size;
  }
  if (total > MAX_TOTAL_BYTES) {
    throw new Error(`样本总量 ${(total / 1024 / 1024).toFixed(2)} MB 超过上限 2 MB`);
  }

  // 3. 汇报
  const files = [...sample.files.keys(), ...sample.textures.keys()];
  console.log(`[buildOsgbSample] 城市 ${sample.buildingCount} 栋（${sample.extentM} m 见方，最高 ${sample.maxHeightM.toFixed(1)} m）@ ` +
    `${sample.origin.lonDeg}°E ${sample.origin.latDeg}°N，L0→L1 细化距离 ${sample.refineDistanceM} m`);
  console.log(`[buildOsgbSample] 文件 ${files.length} 个，共 ${(total / 1024).toFixed(0)} KB → ${OUT_DIR}`);
  for (const rel of files) {
    const size = statSync(join(OUT_DIR, ...rel.split('/'))).size;
    console.log(`  ${rel.padEnd(46)} ${(size / 1024).toFixed(1).padStart(8)} KB`);
  }
  console.log(`[buildOsgbSample] 耗时 ${Date.now() - t0} ms`);
}

main().catch((error) => {
  console.error('[buildOsgbSample] 失败', error);
  process.exit(1);
});
