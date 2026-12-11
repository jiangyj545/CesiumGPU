// wgslHelpers：3DGS 着色器契约测试的 WGSL 解析辅助（Task 8 创建，Task 10–12 复用）。
// resources 提取 @group/@binding 资源声明，entries 提取入口点，供契约 spec 逐项对账。
// 两个函数都先去 WGSL 注释再正则解析，容忍声明之间穿插注释与换行。

/** 去掉 WGSL 注释（行注释与块注释）——只用于解析，不改变声明内容。 */
function blankComments(wgsl: string): string {
  return wgsl.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

/** 契约里的资源 kind：uniform / 读写 storage（rw）/ 只读 storage（ro）。 */
export type WgslResourceKind = 'uniform' | 'rw' | 'ro';

/** 一条资源声明：[group, binding, name, kind]。 */
export type WgslResource = readonly [number, number, string, WgslResourceKind];

/**
 * 全部 @group/@binding 资源声明，按（组, 绑定）升序。
 *
 * kind 判别：`var<uniform>` → 'uniform'；`var<storage, read_write>` → 'rw'；
 * `var<storage, read>` → 'ro'。其余一律抛错——契约只定义这三种（句柄声明、
 * 未写显式访问模式的 storage、其他地址空间都不在契约里，静默归类会掩盖漂移）。
 */
export function resources(wgsl: string): WgslResource[] {
  const text = blankComments(wgsl);
  const re = /@group\((\d+)\)\s+@binding\((\d+)\)\s+var(?:<([^>]+)>)?\s+([A-Za-z_]\w*)\s*:\s*([^;]+);/g;
  const out: WgslResource[] = [];
  for (const m of text.matchAll(re)) {
    const [group, binding, name] = [Number(m[1]), Number(m[2]), m[4]];
    const addr = m[3]?.replace(/\s+/g, '');
    let kind: WgslResourceKind;
    if (addr === 'uniform') {
      kind = 'uniform';
    } else if (addr === 'storage,read_write') {
      kind = 'rw';
    } else if (addr === 'storage,read') {
      kind = 'ro';
    } else if (addr === undefined) {
      throw new Error(`句柄声明（texture / sampler）不产生契约 kind：${name}`);
    } else if (addr === 'storage') {
      throw new Error(`var<storage> 缺显式访问模式（契约要求写 read / read_write）：${name}`);
    } else {
      throw new Error(`无法识别的地址空间 <${addr}>：${name}`);
    }
    out.push([group, binding, name, kind]);
  }
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return out;
}

/**
 * 入口点列表（声明顺序）：compute 输出 `'compute <名> <x> <y> <z>'`（三个数；
 * 省略的维度按 WGSL 语义补 1，未写 @workgroup_size 的入口按 (1,1,1) 报告，
 * WGSL 合法性由 naga 闸把关）；vertex / fragment 输出 `'vertex <名>'` / `'fragment <名>'`。
 */
export function entries(wgsl: string): string[] {
  const text = blankComments(wgsl);
  const re = /@(compute|vertex|fragment)\b([\s\S]{0,120}?)\bfn\s+([A-Za-z_]\w*)\s*\(/g;
  const out: string[] = [];
  for (const m of text.matchAll(re)) {
    const [stage, between, name] = [m[1], m[2], m[3]];
    if (stage === 'compute') {
      const size = /@workgroup_size\(([^)]*)\)/.exec(between);
      const dims = size
        ? size[1].split(',').map((s) => Number(s.trim()))
        : [1, 1, 1];
      if (!dims.every((d) => Number.isFinite(d))) {
        throw new Error(`@workgroup_size 参数非数值：${size?.[1]}`);
      }
      if (dims.length > 3) {
        throw new Error(`@workgroup_size 参数多于 3 个：${size?.[1]}`);
      }
      while (dims.length < 3) dims.push(1);
      out.push(['compute', name, ...dims].join(' '));
    } else {
      out.push(`${stage} ${name}`);
    }
  }
  return out;
}
