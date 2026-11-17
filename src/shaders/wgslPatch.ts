/**
 * wgslPatch - WGSL 源串运行时补丁工具(Saltline 技巧 8,源 :4295-4338 的
 * chunk 补丁+校验+回滚范式)。
 *
 * 设计(失败即弃用,天然回滚):
 *   1. expectHash 提供时,先校验**原始源串**的 FNV-1a 哈希——不匹配抛错
 *      (上游 shader 文本已变,补丁假设失效,拒绝盲改);
 *   2. anchor 在源串中必须**恰好出现一次**(多次=歧义,零次=过时,均抛);
 *   3. 全部校验通过后才替换。任何失败点原串未被触碰——调用方 catch 后
 *      用原串继续(= 回滚),或上报禁用相关特性。
 *
 * 用途限定:shader 变体切换与 A/B 诊断开关(如 dither on/off 对照截图),
 * 不用于常规参数通道(运行时可调走 uniform)。
 */

/** 单条补丁定义。 */
export interface WgslPatch {
  /** 锚点串(源串中必须恰好出现一次)。 */
  anchor: string;
  /** 替换串(整段替换锚点)。 */
  replacement: string;
  /**
   * 预期的原始源串 FNV-1a 哈希(hex)。提供时先校验,不匹配抛错——
   * 防「上游 shader 已重构,锚点仍碰巧命中但语义已变」的静默错补。
   */
  expectHash?: string;
}

/** FNV-1a 32 位哈希(hex 串)。无 crypto 依赖,纯字符串。 */
export function fnv1aHex(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16);
}

/**
 * 对源串应用单条补丁(见类型注释的校验次序)。返回补丁后源串;
 * 任何校验失败抛 Error,原串不受影响。
 */
export function applyWgslPatch(source: string, patch: WgslPatch): string {
  if (patch.expectHash !== undefined && fnv1aHex(source) !== patch.expectHash) {
    throw new Error(
      `wgslPatch: expectHash 不匹配(实际 ${fnv1aHex(source)} ≠ 期望 ${patch.expectHash})——上游 shader 已变,拒绝应用`,
    );
  }
  const first = source.indexOf(patch.anchor);
  if (first < 0) {
    throw new Error('wgslPatch: anchor 未命中(上游 shader 已变?)——拒绝应用');
  }
  const second = source.indexOf(patch.anchor, first + patch.anchor.length);
  if (second >= 0) {
    throw new Error('wgslPatch: anchor 命中多次(歧义)——拒绝应用');
  }
  return source.slice(0, first) + patch.replacement + source.slice(first + patch.anchor.length);
}
