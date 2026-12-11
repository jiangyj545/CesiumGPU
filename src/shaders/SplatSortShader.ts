// 移植自 sparkjsdev/radix（`src/wgpu/WgpuCompact.ts`、`WgpuRadixSort.ts`、`WgpuSplatSorter.ts`、
// `workgroupScan.ts`），MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.
// SplatSortShader：3DGS 的压缩 + 三趟 LSD 基数排序 compute 内核（波 1B Task 11）。
// 全程零回读：压缩丢掉无效键 → 每趟「直方图 / 块间扫描 / 散射」→ 写绘制参数；派发尺寸由
// write_dispatch_args 在 GPU 上给出。算法出处：.omc/plans/3dgs/wave1-3dgs-radix-port.md §4.6
// （每个内核的 WGSL 注释里注明 Radix 行号）。资源全部来自 SPLAT_WGSL_COMMON（绑定契约单一来源），
// 本文件不声明任何全局资源；组 0（相机）与组 3（分块）本模块用不到。
// 正确性由波 2 的真机探针 P1 验证；这里只保证结构与契约、并逐行对回参考实现。

import { SPLAT_WGSL_COMMON } from './SplatCommon';

/**
 * 常量与工作组内 exclusive scan（可移植档：Hillis-Steele，256 宽，
 * Radix `src/wgpu/workgroupScan.ts:78-94`）。
 */
const SPLAT_SORT_SCAN = /* wgsl */`
// ═══ 3DGS 压缩与基数排序内核（Task 11）═══
// 移植自 sparkjsdev/radix（src/wgpu/WgpuCompact.ts、WgpuRadixSort.ts、WgpuSplatSorter.ts、
// workgroupScan.ts），MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.

// 输入总数 N 的来路（裁定 R34）：SplatFrameParams.flags.y 存本帧可见总数 N，SplatPass 每帧写 uniform 时
// 一并写入（flags.x 的 bit0 仍是「线性输出」；y 原为保留分量，契约表 SplatCommon.ts 的注释随 R34 改为「y = N」）。
// Radix 用独立的 n uniform 当输入总数、count 缓冲当输出（WgpuCompact.ts:39），这里用 uniform 的保留分量做同一件事：
//   1. compact_counts / compact_scan / compact_scatter 都从 frame.flags.y 读 N；
//   2. splatCount[0] 只当输出：compact_scan 的 0 号线程写压缩后的可见数（简报要求），压缩内核不再读它；
//   3. 基数排序的三个内核与两个参数内核从 splatCount[0] 取压缩后的 count；
//   4. dispatchArgs 只由 write_dispatch_args 写 [ceil(count/2048), 1, 1]；它在被当作间接参数的那两个
//      dispatch 里不绑（R34 的裁剪布局），压缩内核也不碰它。

const SCAN_WORKGROUP: u32 = 256u;      // workgroupScan.ts:18
const KEYS_PER_THREAD: u32 = 8u;       // WgpuCompact.ts:15、WgpuRadixSort.ts:39（8 | 16，取 8）
const BLOCK_KEYS: u32 = 2048u;         // 256 × 8（= src/splats/SplatParams.ts SPLAT_SORT_BLOCK）
const RADIX_BITS: u32 = 8u;            // WgpuRadixSort.ts:41
const BINS: u32 = 256u;                // 1 << RADIX_BITS（:42）
const PACK_SHIFT: u32 = 12u;           // :44-45 打包字的低 12 位放块内位置（至多 4096）
const PAD_DIGIT: u32 = 255u;           // :46-47 块尾填充排进 255 号桶的末尾
const INVALID_KEY: u32 = 0xffffffffu;  // WgpuCompact.ts:36
const QUADS_PER_INSTANCE: u32 = 1024u; // WgpuSplatSorter.ts:17

struct ScanResult {
  exclusive: u32,   // 本线程之前（不含自己）的和
  total: u32,       // 整个工作组的和
}

// 工作组扫描的暂存，各入口点共用：每次调用自己写、读完 total 后落一道屏障，调用之间可复用
// （workgroupScan.ts:44「scratch is a 256-entry workgroup array, reusable after the call」）。
var<workgroup> scanScratch: array<u32, SCAN_WORKGROUP>;

// 工作组内 exclusive scan，可移植档（workgroupScan.ts:78-94）：工作组内存里的 Hillis-Steele。
// 调用点必须在均匀控制流里（内部有屏障）；rank = local_invocation_index。
fn workgroupExclusiveScan(rank: u32, value: u32) -> ScanResult {
  scanScratch[rank] = value;
  workgroupBarrier();
  // inclusive scan（:81-90）：partner = rank ≥ stride ? scratch[rank − stride] : 0
  for (var stride = 1u; stride < SCAN_WORKGROUP; stride = stride << 1u) {
    let partner = select(0u, scanScratch[rank - stride], rank >= stride);
    workgroupBarrier();
    scanScratch[rank] = scanScratch[rank] + partner;
    workgroupBarrier();
  }
  let inclusive = scanScratch[rank];
  let total = scanScratch[SCAN_WORKGROUP - 1u];
  workgroupBarrier();
  return ScanResult(inclusive - value, total);
}
`;

const SPLAT_SORT_COMPACT = /* wgsl */`
// ── 压缩（WgpuCompact.ts:96-181；3 个内核、无原子操作、保持输入顺序）──
// 有效 = 下标 < N 且键 ≠ 0xffffffff（WgpuCompact.ts:82）；无效键恰为全 1（core/sort.ts:31）。

// 每线程 8 键里有效键的个数（:83-89 threadCount）
fn compactThreadCount(base: u32, n: u32) -> u32 {
  var sum = 0u;
  for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
    let i = base + j;
    if (i < n && keysRaw[i] != INVALID_KEY) {
      sum = sum + 1u;
    }
  }
  return sum;
}

// 每块一个工作组（:96-112 blockCounts）：块内有效数 → 工作组扫描 → 0 号线程写 blockOffsets[block]
@compute @workgroup_size(256)
fn compact_counts(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let n = frame.flags.y;   // 输入总数 N（裁定 R34）
  let count = compactThreadCount(wid.x * BLOCK_KEYS + lid * KEYS_PER_THREAD, n);
  let scan = workgroupExclusiveScan(lid, count);
  if (lid == 0u) {
    blockOffsets[wid.x] = scan.total;
  }
}

// 单个工作组带进位顺序扫各块（:114-153 scan）：blockOffsets[block] 变成块首的压缩前缀；
// 0 号线程写 splatCount[0] = 压缩后的可见数（简报要求）。N 来自 frame.flags.y，本内核不读 splatCount[0]。
@compute @workgroup_size(256)
fn compact_scan(@builtin(local_invocation_index) lid: u32) {
  let n = frame.flags.y;   // 输入总数 N（裁定 R34）
  let numBlocks = (n + BLOCK_KEYS - 1u) / BLOCK_KEYS;
  // 屏障循环的上界必须是均匀值：Radix 用 uniform maxBlocks（WgpuRadixSort.ts:288 loopBlocks；
  // SortCounts 注释「loops with barriers need one」，:57-58）。本仓没有这个 uniform，取 blockOffsets
  // 的容量块数——缓冲按容量建、逐帧恒定，WGSL 把它算作一致值；真实块数 numBlocks 只进 select / If
  // （里面没有屏障）。容量块数 ≥ 真实块数，多出来的迭代每项取 0、不写任何东西。
  let loopBlocks = arrayLength(&blockOffsets);
  var carry = 0u;
  for (var i = 0u; i < loopBlocks; i = i + SCAN_WORKGROUP) {
    let index = i + lid;
    let inRange = index < numBlocks;
    let value = select(0u, blockOffsets[index], inRange);
    let scan = workgroupExclusiveScan(lid, value);
    if (inRange) {
      blockOffsets[index] = carry + scan.exclusive;
    }
    carry = carry + scan.total;
  }
  if (lid == 0u) {
    splatCount[0] = carry;
  }
}

// 重算线程计数，按输入顺序写（:155-179 scatter）：dstKeys[at] = keysRaw[i]、dstValues[at] = i。
// 稳定性：工作组扫描给出每线程之前的有效数，线程内 8 键按下标升序，所以整体保持输入顺序。
@compute @workgroup_size(256)
fn compact_scatter(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let n = frame.flags.y;   // 输入总数 N（裁定 R34；splatCount[0] 此时已是压缩后的可见数）
  let base = wid.x * BLOCK_KEYS + lid * KEYS_PER_THREAD;
  let scan = workgroupExclusiveScan(lid, compactThreadCount(base, n));
  var at = blockOffsets[wid.x] + scan.exclusive;
  for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
    let i = base + j;
    if (i < n && keysRaw[i] != INVALID_KEY) {
      dstKeys[at] = keysRaw[i];
      dstValues[at] = i;
      at = at + 1u;
    }
  }
}
`;

/**
 * 直方图与块间扫描（Radix `src/wgpu/WgpuRadixSort.ts:320-412`）。
 */
const SPLAT_SORT_RADIX_COUNTS = /* wgsl */`
// ── 三趟 LSD 基数排序（WgpuRadixSort.ts:320-541；8 位 / 趟、256 个桶、每块 2048 键）──
// 三个内核都从 splatCount[0] 取压缩后的 count、numBlocks = ceil(count / 2048) 在核内算；
// 本趟移位从 passShift 读（三趟各绑一个内容为 0 / 8 / 16 的 4 字节缓冲，不用管线常量）。

var<workgroup> digitCounts: array<atomic<u32>, BINS>;   // 直方图（:332；setAtomic）

// 每块一个工作组（:320-360 makeHistogram）：按 digit = (key >> shift) & 255 计数，
// 写 blockHistograms[digit * numBlocks + block]。rank 恰好把 256 个 digit 各覆盖一次。
@compute @workgroup_size(256)
fn radix_histogram(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let shift = passShift[0];
  let count = splatCount[0];
  let numBlocks = (count + BLOCK_KEYS - 1u) / BLOCK_KEYS;
  atomicStore(&digitCounts[lid], 0u);
  workgroupBarrier();
  let base = wid.x * BLOCK_KEYS + lid * KEYS_PER_THREAD;
  for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
    let i = base + j;
    if (i < count) {
      let digit = (srcKeys[i] >> shift) & (BINS - 1u);
      atomicAdd(&digitCounts[digit], 1u);
    }
  }
  workgroupBarrier();
  blockHistograms[lid * numBlocks + wid.x] = atomicLoad(&digitCounts[lid]);
}

// 每位数字一个工作组（:363-412 makeScanBlocks）：带进位就地 exclusive scan——
// blockHistograms[digit * numBlocks + block] 变成「该 digit 在此块之前的全局个数」；
// 0 号线程写 digitTotals[digit]。
@compute @workgroup_size(256)
fn radix_block_scan(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let count = splatCount[0];
  let numBlocks = (count + BLOCK_KEYS - 1u) / BLOCK_KEYS;
  let rowBase = wid.x * numBlocks;   // wid.x = digit
  // 屏障循环的上界同 compact_scan：取容量块数（均匀），真实块数只进 select / If
  let loopBlocks = arrayLength(&blockOffsets);
  var carry = 0u;
  for (var i = 0u; i < loopBlocks; i = i + SCAN_WORKGROUP) {
    let index = i + lid;
    let inRange = index < numBlocks;
    // 容量块数 ≥ 真实块数，所以 rowBase + index 始终落在 256 × 容量块数 的缓冲内
    let value = select(0u, blockHistograms[rowBase + index], inRange);
    let scan = workgroupExclusiveScan(lid, value);
    if (inRange) {
      blockHistograms[rowBase + index] = carry + scan.exclusive;
    }
    carry = carry + scan.total;
  }
  if (lid == 0u) {
    digitTotals[wid.x] = carry;
  }
}
`;

/**
 * 散射（Radix `src/wgpu/WgpuRadixSort.ts:414-541`）：每个工作组重复一次 digitTotals 的扫描
 * （省一次派发），块内 8 次稳定的一位拆分，然后按全局偏移散射。
 */
const SPLAT_SORT_RADIX_SCATTER = /* wgsl */`
var<workgroup> packedWords: array<u32, BLOCK_KEYS>;   // digit << 12 | 块内位置（:433）
var<workgroup> digitStart: array<u32, BINS>;          // 每个 digit 在块内的首位置（:435）
var<workgroup> binOffsets: array<u32, BINS>;          // digitTotals 的 exclusive scan（:436）
// 本入口点的工作组共享内存 = packedWords 2048×4 + scanScratch / digitStart / binOffsets 各 256×4
// = 11,264 B，低于缺省 16 KB 上限（WgpuRadixSort.ts:49-51 scatterWorkgroupBytes）

@compute @workgroup_size(256)
fn radix_scatter(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let shift = passShift[0];
  let n = splatCount[0];   // count
  let numBlocks = (n + BLOCK_KEYS - 1u) / BLOCK_KEYS;
  let blockBase = wid.x * BLOCK_KEYS;
  let blockCount = min(n - blockBase, BLOCK_KEYS);   // 实际元素在块内排序后占 [0, blockCount)（:448-453）
  let threadBase = lid * KEYS_PER_THREAD;

  // 各桶的全局起点（:439-446）：rank 把每个 digit 各覆盖一次，所以扫描按下标 = digit
  let binScan = workgroupExclusiveScan(lid, digitTotals[lid]);
  binOffsets[lid] = binScan.exclusive;

  // 打包（:456-470）：高位 digit、低 12 位块内位置；越界的键记 PAD_DIGIT（排进 255 号桶的末尾）
  for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
    let p = threadBase + j;
    let i = blockBase + p;
    let digit = select(PAD_DIGIT, (srcKeys[i] >> shift) & (BINS - 1u), i < n);
    packedWords[p] = (digit << PACK_SHIFT) | p;
  }

  // 8 次稳定的一位拆分、0 在前（:472-502）：低位到高位，结果 = 块内按 digit 的稳定排序
  for (var bit = 0u; bit < RADIX_BITS; bit = bit + 1u) {
    workgroupBarrier();
    var myWords: array<u32, KEYS_PER_THREAD>;
    var myBits: array<u32, KEYS_PER_THREAD>;
    var ones = 0u;
    for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
      myWords[j] = packedWords[threadBase + j];
      myBits[j] = (myWords[j] >> (PACK_SHIFT + bit)) & 1u;
      ones = ones + myBits[j];
    }
    let onesScan = workgroupExclusiveScan(lid, ones);
    let totalZeros = BLOCK_KEYS - onesScan.total;
    var onesSoFar = onesScan.exclusive;
    for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
      let p = threadBase + j;
      // 0 → 前面有 (p − onesSoFar) 个 0；1 → 排在全部 0 之后（:493-499）
      let dst = select(p - onesSoFar, totalZeros + onesSoFar, myBits[j] == 1u);
      packedWords[dst] = myWords[j];
      onesSoFar = onesSoFar + myBits[j];
    }
  }
  workgroupBarrier();

  // 每个 digit 的首位置（:505-521）：与前一位置的 digit 不同即是首位置
  for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
    let p = threadBase + j;
    let digit = packedWords[p] >> PACK_SHIFT;
    let previous = select(packedWords[p - 1u] >> PACK_SHIFT, digit + 1u, p == 0u);
    if (digit != previous) {
      digitStart[digit] = p;
    }
  }
  workgroupBarrier();

  // 散射（:523-538）：dst = binOffsets[digit] + blockHistograms[digit * numBlocks + block] + 块内名次。
  // 稳定性：块内名次来自上面的稳定拆分，块偏移按输入顺序——键相同的元素保持原下标升序。
  // 只搬 p < blockCount 的真实元素；填充（PAD_DIGIT）排在 255 号桶里真实元素之后，不会被搬。
  let posMask = (1u << PACK_SHIFT) - 1u;
  for (var j = 0u; j < KEYS_PER_THREAD; j = j + 1u) {
    let p = threadBase + j;
    if (p < blockCount) {
      let word = packedWords[p];
      let digit = word >> PACK_SHIFT;
      let src = blockBase + (word & posMask);
      let dst = binOffsets[digit] + blockHistograms[digit * numBlocks + wid.x] + (p - digitStart[digit]);
      dstKeys[dst] = srcKeys[src];
      dstValues[dst] = srcValues[src];
    }
  }
}
`;

/**
 * 两个 1 线程参数内核：间接派发尺寸（Radix `WgpuRadixSort.ts:279-317`）与绘制参数
 * （`WgpuSplatSorter.ts:55-67`）。都读压缩后的 splatCount[0]。
 */
const SPLAT_SORT_ARGS = /* wgsl */`
// ── 间接定尺寸（WgpuRadixSort.ts:279-317；WgpuSplatSorter.ts:55-67）──

// dispatchArgs = [ceil(count / 2048), 1, 1] → radix_histogram / radix_scatter 的
// dispatchWorkgroupsIndirect。只写 [0..2]；这块缓冲在被当作间接参数的那两个 dispatch 里不绑（R34 的裁剪布局），
// 压缩内核也不再碰它。
@compute @workgroup_size(1)
fn write_dispatch_args() {
  let count = splatCount[0];
  dispatchArgs[0] = (count + BLOCK_KEYS - 1u) / BLOCK_KEYS;
  dispatchArgs[1] = 1u;
  dispatchArgs[2] = 1u;
}

// drawArgs = [6144 = 1024 × 6 索引, ceil(count / 1024) 个实例, 0, 0, 0] → drawIndexedIndirect
@compute @workgroup_size(1)
fn write_draw_args() {
  let count = splatCount[0];
  drawArgs[0] = QUADS_PER_INSTANCE * 6u;
  drawArgs[1] = (count + QUADS_PER_INSTANCE - 1u) / QUADS_PER_INSTANCE;
  drawArgs[2] = 0u;
  drawArgs[3] = 0u;
  drawArgs[4] = 0u;
}
`;

/**
 * 排序阶段的完整 WGSL：SPLAT_WGSL_COMMON（绑定契约单一来源）+ 工作组扫描 + 压缩三内核
 * + 基数排序三内核 + 两个参数内核，共 8 个入口点（工作组大小见计划 §入口点与派发表）。
 */
export const SPLAT_SORT_WGSL =
  SPLAT_WGSL_COMMON +
  SPLAT_SORT_SCAN +
  SPLAT_SORT_COMPACT +
  SPLAT_SORT_RADIX_COUNTS +
  SPLAT_SORT_RADIX_SCATTER +
  SPLAT_SORT_ARGS;
