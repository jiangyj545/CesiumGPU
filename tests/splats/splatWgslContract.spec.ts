import { describe, expect, it } from 'vitest';
import { SPLAT_WGSL_COMMON } from '../../src/shaders/SplatCommon';
import {
  SPLAT_CHUNK_PARAM_BYTES,
  SPLAT_DEFAULT_PARAMS,
  SPLAT_QUADS_PER_INSTANCE,
  SPLAT_SORT_BLOCK,
} from '../../src/splats/SplatParams';
import { entries, resources } from './wgslHelpers';

// 契约表 19 条（组 / 绑定 / 名字 / 类型）——计划 §绑定契约逐项照抄；2026-12-10 裁定 R26 压到 4 组：
// dispatchArgs/drawArgs 并入组 2 的 binding 8/9，分块三条（原组 4）整组挪到组 3。
// resources() 按（组, 绑定）排序对账；SPLAT_WGSL_COMMON 的声明顺序也照表（裁定 3）。
const COMPUTE_EXPECTED: Array<[number, number, string, string]> = [
  [0, 0, 'camera', 'uniform'], [1, 0, 'frame', 'uniform'], [1, 1, 'words', 'rw'], [1, 2, 'keysRaw', 'rw'],
  [1, 3, 'order', 'rw'], [1, 4, 'splatCount', 'rw'], [2, 0, 'srcKeys', 'rw'], [2, 1, 'srcValues', 'rw'],
  [2, 2, 'dstKeys', 'rw'], [2, 3, 'dstValues', 'rw'], [2, 4, 'blockHistograms', 'rw'], [2, 5, 'digitTotals', 'rw'],
  [2, 6, 'blockOffsets', 'rw'], [2, 7, 'passShift', 'ro'], [2, 8, 'dispatchArgs', 'rw'], [2, 9, 'drawArgs', 'rw'],
  [3, 0, 'chunkStatics', 'ro'], [3, 1, 'chunkSh', 'ro'], [3, 2, 'chunk', 'uniform'],
];

describe('WGSL 绑定契约', () => {
  it('公共段的资源声明与契约表逐项一致', () => {
    expect(resources(SPLAT_WGSL_COMMON)).toEqual(COMPUTE_EXPECTED);
  });

  it('不用管线常量；除相机结构体的 nearFar 外，uniform 里没有裸 vec2', () => {
    expect(SPLAT_WGSL_COMMON).not.toMatch(/\boverride\b/);
    const own = SPLAT_WGSL_COMMON.slice(SPLAT_WGSL_COMMON.indexOf('struct SplatFrameParams'));
    expect(own).not.toMatch(/vec2</);
  });

  it('参数缺省值与 Radix 一致', () => {
    expect(SPLAT_DEFAULT_PARAMS).toEqual({
      blurAmount: 0.3, maxStdDev: Math.sqrt(8), minAlpha: 0.5 / 255, falloff: 1,
      clipXY: 1.4, minPixelRadius: 0, maxPixelRadius: 512, sortBits: 24,
    });
    expect([SPLAT_CHUNK_PARAM_BYTES, SPLAT_QUADS_PER_INSTANCE, SPLAT_SORT_BLOCK]).toEqual([256, 1024, 2048]);
  });
});

// resources / entries 是 Task 10–12 要复用的测试辅助。解析器本身没有别的测试兜底——
// 它若坏了，契约用例会假绿（resources 漏报声明 = 契约检查失效）。这里用合成 WGSL
// 钉住解析行为：注释容忍、排序、kind 判别、非法声明抛错、入口点输出格式。
describe('wgslHelpers 解析自检（Task 10–12 复用）', () => {
  it('resources：容忍声明间注释与空行，输出按（组, 绑定）排序', () => {
    const wgsl = [
      '// 头注释',
      '@group(1) @binding(1) var<storage, read_write> words : array<vec4<u32>>; // 行尾注释',
      '',
      '/* 块注释 */',
      '@group(1) // 帧参数与投影产物',
      '@binding(0) var<uniform> frame : SplatFrameParams; // 64 B',
    ].join('\n');
    expect(resources(wgsl)).toEqual([
      [1, 0, 'frame', 'uniform'],
      [1, 1, 'words', 'rw'],
    ]);
  });

  it('resources：句柄声明与缺访问模式的 storage 抛错（契约只认三种 kind）', () => {
    expect(() => resources('@group(0) @binding(0) var t : texture_2d<f32>;')).toThrow(/句柄/);
    expect(() => resources('@group(0) @binding(0) var<storage> x : array<u32>;')).toThrow(/缺显式访问模式/);
    expect(() => resources('@group(0) @binding(0) var<private> x : u32;')).toThrow(/无法识别的地址空间/);
  });

  it('entries：compute 报三元工作组大小（省略维度按 WGSL 语义补 1）；vertex / fragment 只报名字', () => {
    const wgsl = [
      '@compute @workgroup_size(256) fn compact_counts(a: u32) { }',
      '@compute',
      '@workgroup_size(1)',
      'fn write_dispatch_args() { }',
      '// 中间注释',
      '@vertex fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(pos, 1.0); }',
      '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
    ].join('\n');
    expect(entries(wgsl)).toEqual([
      'compute compact_counts 256 1 1',
      'compute write_dispatch_args 1 1 1',
      'vertex vs_main',
      'fragment fs_main',
    ]);
    // 省略的维 = 1（WGSL 语义）
    expect(entries('@compute @workgroup_size(4) fn t() { }')).toEqual(['compute t 4 1 1']);
  });
});

// ── Task 10：投影内核（SPLAT_PROJECT_WGSL = SPLAT_WGSL_COMMON + 投影内核）──
// import 写在文件末尾也可以：ESM 导入声明会提升到模块顶部，行为与写在最前面一致。
import { SPLAT_PROJECT_WGSL } from '../../src/shaders/SplatProjectShader';
import { SPLAT_SH_WORDS } from '../../src/splats/SplatData';

describe('投影内核 WGSL（Task 10）', () => {
  // 公共段之后的内核文本（公共段自己由上面的用例兜底）
  const kernel = SPLAT_PROJECT_WGSL.slice(SPLAT_WGSL_COMMON.length);

  it('资源声明与契约表逐项一致；唯一入口 project_main @workgroup_size(256)', () => {
    expect(resources(SPLAT_PROJECT_WGSL)).toEqual(COMPUTE_EXPECTED);
    expect(entries(SPLAT_PROJECT_WGSL)).toEqual(['compute project_main 256 1 1']);
  });

  it('内核紧跟在公共段之后，且不另起全局资源 / 管线常量 / 工作组共享内存', () => {
    expect(SPLAT_PROJECT_WGSL.startsWith(SPLAT_WGSL_COMMON), '内核必须拼在公共段之后（绑定契约单一来源）').toBe(true);
    expect(kernel).not.toMatch(/@group\(/);
    expect(kernel).not.toMatch(/\boverride\b/);
    expect(kernel).not.toMatch(/var<workgroup>|var<private>/);
  });

  it('球谐字数表字面量与 SplatData.SPLAT_SH_WORDS 同值（下标 = 阶数）', () => {
    const m = /const SH_WORDS = array<u32, 5>\(([^)]*)\);/.exec(kernel);
    const words = m?.[1].split(',').map((s) => Number(s.trim().replace(/u$/, '')));
    expect(words, 'WGSL 的 SH_WORDS 字面量必须与 src/splats/SplatData.ts 同值，否则按阶数取系数会错位').toEqual(SPLAT_SH_WORDS);
  });

  it('越界线程守卫在入口点最前：先 return，再读缓冲（真实越界行为由真机探针把关，这里钉结构）', () => {
    const body = /fn project_main\([\s\S]*?\n\}/.exec(kernel)?.[0] ?? '';
    const guard = body.search(/local >= chunk\.info\.y/);
    expect(guard, '入口点里要有「块内下标 ≥ 块内高斯数」守卫').toBeGreaterThanOrEqual(0);
    // 守卫之后才能出现 projectSplat 调用与 words / keysRaw 写入
    expect(body.search(/projectSplat\(/)).toBeGreaterThan(guard);
    expect(body.search(/words\[|keysRaw\[/)).toBeGreaterThan(guard);
  });
});

// ── Task 11：压缩 + LSD 基数排序内核（SPLAT_SORT_WGSL = SPLAT_WGSL_COMMON + 8 个入口）──
import { SPLAT_SORT_WGSL } from '../../src/shaders/SplatSortShader';

describe('压缩与基数排序内核 WGSL（Task 11）', () => {
  // 公共段之后的内核文本（公共段自己由上面的用例兜底）
  const kernel = SPLAT_SORT_WGSL.slice(SPLAT_WGSL_COMMON.length);

  it('资源声明与契约表逐项一致；8 个入口点的名字与工作组大小逐字照简报', () => {
    expect(resources(SPLAT_SORT_WGSL)).toEqual(COMPUTE_EXPECTED);
    expect(entries(SPLAT_SORT_WGSL)).toEqual([
      'compute compact_counts 256 1 1', 'compute compact_scan 256 1 1', 'compute compact_scatter 256 1 1',
      'compute radix_histogram 256 1 1', 'compute radix_block_scan 256 1 1', 'compute radix_scatter 256 1 1',
      'compute write_dispatch_args 1 1 1', 'compute write_draw_args 1 1 1',
    ]);
  });

  it('内核拼在公共段之后，不另起全局资源 / 管线常量；工作组共享内存 ≤ 16 KB', () => {
    expect(SPLAT_SORT_WGSL.startsWith(SPLAT_WGSL_COMMON), '内核必须拼在公共段之后（绑定契约单一来源）').toBe(true);
    expect(kernel).not.toMatch(/@group\(/);
    expect(kernel).not.toMatch(/\boverride\b/);
    // 模块里全部 var<workgroup> 数组的字节合计（按入口点静态使用量只会更小）：
    // 缓冲长度写的是 const 名，先解析 const 表再换算。
    // 缺省上限 16 KB；散射内核用到 2048×4 + 3×256×4 = 11,264 B
    const consts = new Map(
      [...kernel.matchAll(/const (\w+): u32 = (\d+)u;/g)].map((m) => [m[1], Number(m[2])]),
    );
    const bytes = [...kernel.matchAll(/var<workgroup>\s+\w+\s*:\s*array<[^;]*,\s*(\w+)>/g)]
      .reduce((sum, m) => sum + 4 * (consts.get(m[1]) ?? Number(m[1])), 0);
    expect(bytes).toBeGreaterThan(0);
    expect(bytes).toBeLessThanOrEqual(16 * 1024);
  });

  it('每块 2048 键、移位只读 passShift、压缩与参数内核的写出照简报', () => {
    const block = /const BLOCK_KEYS: u32 = (\d+)u;/.exec(kernel)?.[1];
    expect(Number(block), 'BLOCK_KEYS 必须等于 SPLAT_SORT_BLOCK（256 线程 × 每线程 8 键）').toBe(SPLAT_SORT_BLOCK);
    // 直方图与散射各读一次；写死 0 / 8 / 16 会让三趟排同一个字节
    expect(kernel.match(/passShift\[0\]/g) ?? []).toHaveLength(2);
    expect(kernel).toMatch(/splatCount\[0\] = carry;/);   // compact_scan 的 0 号线程写压缩后的可见数
    expect(kernel).toMatch(/dstKeys\[at\] = keysRaw\[i\];/);
    expect(kernel).toMatch(/dstValues\[at\] = i;/);         // 保持输入顺序
    const quads = /const QUADS_PER_INSTANCE: u32 = (\d+)u;/.exec(kernel)?.[1];
    expect(Number(quads)).toBe(SPLAT_QUADS_PER_INSTANCE);   // drawArgs = [6144, ceil(count / 1024), 0, 0, 0]
  });

  it('三个不变量各有对应行：直方图布局、散射目标公式、稳定的块内拆分', () => {
    // 直方图布局 blockHistograms[digit * numBlocks + block]（rank = digit）
    expect(kernel).toMatch(/blockHistograms\[lid \* numBlocks \+ wid\.x\] = atomicLoad\(&digitCounts\[lid\]\);/);
    // 散射目标 dst = binOffsets[digit] + blockHistograms[digit * numBlocks + block] + 块内名次
    expect(kernel).toMatch(
      /let dst = binOffsets\[digit\] \+ blockHistograms\[digit \* numBlocks \+ wid\.x\] \+ \(p - digitStart\[digit\]\);/);
    // 块内名次来自 8 次稳定的一位拆分（低位到高位、0 在前），所以散射入口里不该有原子操作
    const scatter = /fn radix_scatter\([\s\S]*?\n\}/.exec(kernel)?.[0] ?? '';
    expect(scatter).toMatch(/for \(var bit = 0u; bit < RADIX_BITS; bit = bit \+ 1u\)/);
    expect(scatter).not.toMatch(/atomic/);
  });

  it('输入总数 N 走 frame.flags.y（裁定 R34）；压缩内核不碰 splatCount[0] 以外的计数与 dispatchArgs', () => {
    // Radix 用独立的 n uniform 当输入总数（WgpuCompact.ts:39）；本仓按 R34 用 SplatFrameParams.flags.y 的
    // 保留分量，SplatPass 每帧写 uniform 时一并写（flags.x 的 bit0 仍是线性输出）。三个压缩内核统一从那里读。
    expect(kernel.match(/let n = frame\.flags\.y;/g) ?? [], '压缩三内核各读一次 frame.flags.y').toHaveLength(3);
    // 只解析代码、不看注释里的叙述
    const code = kernel.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
    const compact = /fn compact_counts\([\s\S]*?fn radix_histogram/.exec(code)?.[0] ?? '';
    // splatCount[0] 在压缩内核里只被写一次（compact_scan 的输出），不再当输入
    expect(compact.match(/splatCount\[0\]/g) ?? [], '压缩内核里 splatCount[0] 只当输出').toHaveLength(1);
    expect(compact).toMatch(/splatCount\[0\] = carry;/);
    expect(compact).not.toMatch(/dispatchArgs/);   // R34：不再用 dispatchArgs[3] 暂存输入总数
    // 间接参数内核只写 dispatchArgs[0..2]
    const args = /fn write_dispatch_args\(\)[\s\S]*?\n\}/.exec(code)?.[0] ?? '';
    expect(args).not.toMatch(/dispatchArgs\[3\]/);
    expect(args).toMatch(/dispatchArgs\[0\] = \(count \+ BLOCK_KEYS - 1u\) \/ BLOCK_KEYS;/);
    expect(args).toMatch(/dispatchArgs\[1\] = 1u;/);
    expect(args).toMatch(/dispatchArgs\[2\] = 1u;/);
    const draw = /fn write_draw_args\(\)[\s\S]*?\n\}/.exec(code)?.[0] ?? '';
    expect(draw).toMatch(/drawArgs\[0\] = QUADS_PER_INSTANCE \* 6u;/);
    expect(draw).toMatch(/drawArgs\[1\] = \(count \+ QUADS_PER_INSTANCE - 1u\) \/ QUADS_PER_INSTANCE;/);
  });
});

// ── Task 12：绘制着色器（SPLAT_DRAW_WGSL 自声明组 0 / 组 1 的只读资源，不拼公共段）──
import { SPLAT_DRAW_WGSL } from '../../src/shaders/SplatDrawShader';

describe('绘制着色器 WGSL（Task 12）', () => {
  it('资源声明与契约表逐项一致（组 1 的 storage 只读）；入口 vs_main / fs_main', () => {
    expect(resources(SPLAT_DRAW_WGSL)).toEqual([
      [0, 0, 'camera', 'uniform'], [1, 0, 'frame', 'uniform'],
      [1, 1, 'words', 'ro'], [1, 3, 'order', 'ro'], [1, 4, 'splatCount', 'ro'],
    ]);
    expect(entries(SPLAT_DRAW_WGSL)).toEqual(['vertex vs_main', 'fragment fs_main']);
  });
});
