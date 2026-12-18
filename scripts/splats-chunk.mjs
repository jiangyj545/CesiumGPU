#!/usr/bin/env node
/**
 * splats-chunk.mjs —— 3DGS 离线切块工具（第二波 · perf-splat-lod · T6）。
 *
 * 把单个 `.spz` / `.ply` 读成 SplatData，按与运行时 `SplatLayer.fromDataAsync` 相同的
 * 分区规则（`src/splats/SplatTiles.ts` 的 `partitionSplats`）切成多块，每块写一个
 * `binary_little_endian` PLY，并写 `manifest.json`（`SplatManifest.serializeSplatManifest`）
 * 供 `SplatLayer.fromManifestAsync({ url })` 懒加载。
 *
 * 用法：
 *   node scripts/splats-chunk.mjs --in <file.spz|file.ply> --out <dir>
 *        [--tile-target 65536] [--seed 0]
 *
 * `--seed` 为兼容基准 / 后续分块变体预留：W1 分区算法（均匀网格 + Morton + 贪心装箱）
 * 完全确定性，当前不消费该值；传任意有限数都会接受。
 *
 * 说明：
 * - 解码与分区复用 `src/splats` 的 TS 实现：用 esbuild（node_modules 内）打成单文件 ESM
 *   （内存 outputFiles + data: URL 动态 import，不落临时文件），失败时给出清晰报错。
 * - PLY 是标准 3DGS 属性布局的逆变换（`SplatPlyLoader.ts:224-234` 的逆）：
 *   scale = ln(s)、opacity = logit(p)、f_dc = (rgb − 0.5) / 0.28209479、rot_0..3 = w,x,y,z。
 *   位置写「块中心 + 块内相对位置」的绝对源坐标（f64 相加后落 f32）。
 * - W1 只写直流色（SH 阶 0，不写 f_rest）：高阶球谐不随块文件透传，源含高阶球谐时 stderr 告警
 *   （见 docs/guides/splat.md）。
 * - 不联网、不修改输入；产物全部写到 --out 目录（调用方自行决定是否入库/清理）。
 */
import { readFileSync, writeFileSync, mkdirSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const USAGE = 'node scripts/splats-chunk.mjs --in <file.spz|file.ply> --out <dir> [--tile-target 65536] [--seed 0]';

/** 解析 CLI 参数；未知参数 / 缺必填项直接抛错并附用法。 */
export function parseArgs(argv) {
  const args = { in: null, out: null, tileTarget: 65536, seed: undefined };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const next = () => {
      const value = argv[i + 1];
      if (value === undefined || value.startsWith('--')) throw new Error(`参数 ${flag} 缺少取值\n用法：${USAGE}`);
      i++;
      return value;
    };
    if (flag === '--in') args.in = next();
    else if (flag === '--out') args.out = next();
    else if (flag === '--tile-target') {
      const raw = next();
      const n = Number(raw);
      if (!Number.isInteger(n) || n < 1) throw new Error(`--tile-target 须为正整数（收到 ${raw}）`);
      args.tileTarget = n;
    } else if (flag === '--seed') {
      const raw = next();
      const n = Number(raw);
      if (!Number.isFinite(n)) throw new Error(`--seed 须为有限数（收到 ${raw}）`);
      args.seed = n;
    } else if (flag === '--help' || flag === '-h') {
      console.log(USAGE);
      process.exit(0);
    } else {
      throw new Error(`未知参数 ${flag}\n用法：${USAGE}`);
    }
  }
  if (args.in === null) throw new Error(`缺少 --in\n用法：${USAGE}`);
  if (args.out === null) throw new Error(`缺少 --out\n用法：${USAGE}`);
  return args;
}

/**
 * 内联打包入口源码：esbuild 以 `resolveDir = REPO_ROOT` 解析 `./src/...`，
 * 只依赖 src/splats 的解码 / 分区 / manifest 模块（不引入 scene / WebGPU）。
 */
const ENTRY_SOURCE = `
import { decodeSplatBuffer } from './src/splats/SplatLoader';
import { partitionSplatsIntoChunks } from './src/splats/SplatTiles';
import { serializeSplatManifest } from './src/splats/SplatManifest';

const SH_C0 = 0.28209479177387814;
const PLY_PROPS = [
  'x', 'y', 'z',
  'scale_0', 'scale_1', 'scale_2',
  'rot_0', 'rot_1', 'rot_2', 'rot_3',
  'opacity',
  'f_dc_0', 'f_dc_1', 'f_dc_2',
];

/** SplatData → binary_little_endian 标准 3DGS PLY 字节（直流色；位置 = 块中心 + 相对量）。 */
export function encodeSplatPly(data) {
  const n = data.count;
  const header = 'ply\\nformat binary_little_endian 1.0\\nelement vertex ' + n + '\\n'
    + PLY_PROPS.map((p) => 'property float ' + p).join('\\n') + '\\nend_header\\n';
  const headerBytes = new TextEncoder().encode(header);
  const recordFloats = PLY_PROPS.length;
  const out = new Uint8Array(headerBytes.length + n * recordFloats * 4);
  out.set(headerBytes);
  const view = new DataView(out.buffer);
  let at = headerBytes.length;
  const w = (value) => { view.setFloat32(at, value, true); at += 4; };
  const cx = data.center[0];
  const cy = data.center[1];
  const cz = data.center[2];
  const st = data.statics;
  for (let s = 0; s < n; s++) {
    const o = s * 16;
    w(cx + st[o]);
    w(cy + st[o + 1]);
    w(cz + st[o + 2]);
    for (let k = 0; k < 3; k++) {
      const sc = st[o + 4 + k];
      w(sc > 0 ? Math.log(sc) : -30);
    }
    // PLY rot_0..3 = (w, x, y, z)；statics 存 (x, y, z, w)
    w(st[o + 11]);
    w(st[o + 8]);
    w(st[o + 9]);
    w(st[o + 10]);
    const p = Math.min(1 - 1e-6, Math.max(1e-6, st[o + 3]));
    w(Math.log(p / (1 - p)));
    w((st[o + 12] - 0.5) / SH_C0);
    w((st[o + 13] - 0.5) / SH_C0);
    w((st[o + 14] - 0.5) / SH_C0);
  }
  return out;
}

/** 解码 → 分区 → 每块 PLY 字节 + manifest 对象（不碰文件系统，便于单测）。 */
export async function chunkSplatBuffer(buffer, options) {
  const data = await decodeSplatBuffer(buffer, { maxShDegree: 4 });
  // 分区规则与 SplatLayer.fromDataAsync 完全相同（确定性：同输入同块序 / 同成员；seed 不参与）。
  const parts = partitionSplatsIntoChunks(data, { tileTarget: options.tileTarget });
  const files = [];
  const tiles = [];
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    const fileName = part.id + '.ply';
    files.push({ fileName, bytes: encodeSplatPly(part.data) });
    tiles.push({
      id: part.id,
      count: part.count,
      center: [part.center[0], part.center[1], part.center[2]],
      radius: part.radius,
      level: part.level,
      bbox: { min: [part.bounds.min[0], part.bounds.min[1], part.bounds.min[2]],
        max: [part.bounds.max[0], part.bounds.max[1], part.bounds.max[2]] },
      url: fileName,
    });
  }
  const manifest = {
    format: 'cesiumgpu-splat-tiles',
    version: 1,
    // 块文件恒为本工具写出的 binary_little_endian PLY、只含直流色（SH 阶 0）；
    // 原始输入的格式 / 球谐阶 / 坐标系分别记在 generator 与 source.coordinateSystem。
    source: {
      format: 'ply',
      coordinateSystem: data.coordinateSystem,
      shDegree: 0,
    },
    bounds: { center: [data.center[0], data.center[1], data.center[2]], radius: data.boundsRadius },
    tiles,
    totalCount: data.count,
    generator: {
      tool: 'scripts/splats-chunk.mjs',
      sourceFormat: data.source.format,
      sourceShDegree: data.maxShDegree,
      ...(options.seed === undefined ? {} : { seed: options.seed }),
    },
  };
  return { manifest, files, sourceCount: data.count, sourceShDegree: data.maxShDegree };
}

export function serializeManifest(manifest) {
  return serializeSplatManifest(manifest);
}
`;

/** esbuild 打包内联入口 → 动态 import 的单文件 ESM 模块（data: URL，不落盘）。 */
async function loadChunkModule() {
  let result;
  try {
    result = await build({
      stdin: { contents: ENTRY_SOURCE, resolveDir: REPO_ROOT, loader: 'ts', sourcefile: 'splats-chunk-entry.ts' },
      bundle: true,
      format: 'esm',
      platform: 'node',
      target: 'es2020',
      write: false,
      logLevel: 'silent',
    });
  } catch (error) {
    const detail = error && error.errors
      ? error.errors.map((e) => `${e.location ? `${e.location.file}:${e.location.line}: ` : ''}${e.text}`).join('; ')
      : String(error && error.message ? error.message : error);
    throw new Error(
      `splats-chunk: esbuild 打包 src/splats 模块失败（需要 node_modules/esbuild 与可编译的 src/splats）: ${detail}`
    );
  }
  const code = result.outputFiles && result.outputFiles[0] && result.outputFiles[0].text;
  if (!code) throw new Error('splats-chunk: esbuild 没有产出打包结果');
  const url = `data:text/javascript;base64,${Buffer.from(code, 'utf8').toString('base64')}`;
  return import(url);
}

/** 主流程：读入 → 打包 → 解码 / 分区 / 编码 → 写 out 目录（manifest.json + 每块 .ply）。 */
async function main() {
  const args = parseArgs(process.argv.slice(2));
  const inPath = resolve(args.in);
  const outDir = resolve(args.out);
  const raw = readFileSync(inPath);
  // 拷成独立 ArrayBuffer（Node Buffer 可能挂在共享池上，slice 出精确区间）
  const buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const mod = await loadChunkModule();
  const { manifest, files, sourceCount, sourceShDegree } = await mod.chunkSplatBuffer(buffer, {
    tileTarget: args.tileTarget,
    seed: args.seed,
  });
  if (sourceShDegree > 0) {
    // W1 块 PLY 只写直流色：高阶球谐被丢弃是设计取舍，但不能静默——显式告警（stderr）。
    console.warn(
      `[splats-chunk] 警告：源球谐 ${sourceShDegree} 阶的高阶系数不随块文件写出（块 PLY 只含直流色，回读为 0 阶）；`
      + `需要高阶球谐请自行按 manifest 块划分导出 .spz / .ply`
    );
  }
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'manifest.json'), `${mod.serializeManifest(manifest)}\n`);
  let totalBytes = 0;
  for (const file of files) {
    writeFileSync(join(outDir, file.fileName), file.bytes);
    totalBytes += file.bytes.byteLength;
  }
  const manifestBytes = statSync(join(outDir, 'manifest.json')).size;
  console.log(
    `[splats-chunk] ${sourceCount} 个高斯 → ${files.length} 块（tileTarget=${args.tileTarget}），`
    + `输出 ${outDir}（manifest ${manifestBytes} B + 块共 ${(totalBytes / 1024).toFixed(1)} KB）`
  );
}

// 仅作为 CLI 直接运行时执行（被 import 时只导出 parseArgs，供测试复用）。
const isDirectRun = process.argv[1] !== undefined
  && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectRun) {
  main().catch((error) => {
    console.error('[splats-chunk] 失败：', error && error.message ? error.message : error);
    process.exit(1);
  });
}

export { loadChunkModule, ENTRY_SOURCE, USAGE };
