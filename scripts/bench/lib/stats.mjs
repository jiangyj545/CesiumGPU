/**
 * stats.mjs — 纯统计函数（均值 / 中位 / p95 / 极值 / 离散度）。
 *
 * 口径：
 * - 所有函数先过滤非有限数（NaN / ±Infinity / 非 number）——坏样本不参与统计；
 * - `median` 用标准定义：奇数长度取中间；偶数长度取中间两数平均；
 * - `percentile(values, p)` 用 nearest-rank 定义：排序后取第 ceil(p/100 × n) 个（1 起），
 *   p ∈ [0,100]，越界夹紧；空数组或 p 非有限 → null；
 * - 空（或全坏）输入返回 null，不抛、不返回 NaN；
 * - `spreadPct` = (max - min) / median × 100（median <= 0 或样本 < 2 时为 0）。
 */

export function finiteValues(values) {
  if (!Array.isArray(values)) return [];
  const out = [];
  for (const v of values) {
    if (typeof v === 'number' && Number.isFinite(v)) out.push(v);
  }
  return out;
}

function sortedFinite(values) {
  return finiteValues(values).sort((a, b) => a - b);
}

export function mean(values) {
  const a = finiteValues(values);
  if (a.length === 0) return null;
  let sum = 0;
  for (const v of a) sum += v;
  return sum / a.length;
}

function medianSorted(sorted) {
  const n = sorted.length;
  if (n === 0) return null;
  const mid = n >> 1;
  return n % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function median(values) {
  return medianSorted(sortedFinite(values));
}

function percentileSorted(sorted, p) {
  const n = sorted.length;
  if (n === 0 || typeof p !== 'number' || Number.isNaN(p)) return null;
  const q = Math.min(100, Math.max(0, p));
  const rank = Math.ceil((q / 100) * n);
  const idx = Math.min(n, Math.max(1, rank)) - 1;
  return sorted[idx];
}

export function percentile(values, p) {
  return percentileSorted(sortedFinite(values), p);
}

export function p95(values) {
  return percentile(values, 95);
}

export function min(values) {
  const s = sortedFinite(values);
  return s.length ? s[0] : null;
}

export function max(values) {
  const s = sortedFinite(values);
  return s.length ? s[s.length - 1] : null;
}

/**
 * 汇总一组逐帧样本（ms）。空输入返回 samples:0 与各分位 null。
 * @returns {{ samples: number, meanMs: number|null, medianMs: number|null,
 *   p95Ms: number|null, minMs: number|null, maxMs: number|null }}
 */
export function summarize(values) {
  const s = sortedFinite(values);
  const n = s.length;
  if (n === 0) {
    return { samples: 0, meanMs: null, medianMs: null, p95Ms: null, minMs: null, maxMs: null };
  }
  let sum = 0;
  for (const v of s) sum += v;
  return {
    samples: n,
    meanMs: sum / n,
    medianMs: medianSorted(s),
    p95Ms: percentileSorted(s, 95),
    minMs: s[0],
    maxMs: s[n - 1],
  };
}

/**
 * 离散度（百分比）：(max - min) / median × 100。
 * 样本 < 2 或 median <= 0 时返回 0（无抖动可谈）。
 */
export function spreadPct(values) {
  const s = sortedFinite(values);
  if (s.length < 2) return 0;
  const med = medianSorted(s);
  if (!(med > 0)) return 0;
  return ((s[s.length - 1] - s[0]) / med) * 100;
}
