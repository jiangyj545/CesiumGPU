import { describe, expect, it } from 'vitest';
import {
  computeImagerySkipKeys,
  readyTerrainSkipKeys,
  resolvedTextureKey,
  staleTextureLive,
  terrainPrimitiveAction,
  tilePrimitiveAction,
} from '../../src/scene/Globe';
import { TileTextureCache } from '../../src/imagery/TileTextureCache';
import { TileKey } from '../../src/imagery/TileKey';
import { MIN_SKIRT_DEPTH } from '../../src/terrain/TerrainProvider';

/**
 * no-void-window 回归闸门（2026-10-30，14_terrain 页 CDP 取证修复）：
 *
 * ① 影像壳无空窗：resolveTexture=null 时不再删除 stale primitive（旧行为在
 *    换代窗口暴露整块太空黑，CDP 实测 [0,0,13] 区域 2-12s 不收敛）；无
 *    stale 时用 1×1 土色 fallback 保底，任何帧任何 selected 区域都有表面。
 * ② skip 集逐瓦片就绪：挂 fallback 纹理的地形块不进 skip 贡献集，但也不再
 *    像旧的全局 drapingReady 开关那样把整个 skip 集清空（实测 4↔73 振荡）。
 * ③ 地形裙边下限 400m：覆盖影像壳 IMAGERY_LIFT=-300m，消除 coverage 边界
 *    ~267m 垂直凹槽（掠射黑缝带）。
 * ④ 地形 keep-stale 宽限：mesh LRU 在缓存压力下会以帧率把渲染集中的近瓦片
 *    驱逐→重取（CDP rAF 实测视中心 6 块瓦片 3 帧周期旋转，每帧 295/300 帧
 *    render 集变化）；旧逻辑首帧出集即销毁 primitive，而影像壳低于抬升地形
 *    数百米且被周边山体遮挡，兜不住地形洞 → 太空色缝隙逐帧闪烁。
 *    terrainPrimitiveAction 钉死：在集内归零计数；出集宽限期内保留 stale
 *    primitive（纹理有 pin 保护、区域留在 skip 集）；超宽限才退役。
 * ⑤⑥ keep-stale 保活 pin（2026-10-30 第三轮，"Destroyed texture [Imagery.Tile.*]
 *    used in a submit" 回归点）：保留中的 stale primitive 绑定纹理不再受
 *    renderProtectionKeys 背书（resolved=null ⇒ 保护集没有该缓存槽位）——
 *    保留期 pin 其实际缓存 key（祖先回退=父级 key），退役/重建/出清单点
 *    unpin（_destroyTilePrimitive）；绑定纹理已被逐出/被 put() 同 key 替换
 *    （替换无视 pin）时 staleTextureLive=false ⇒ 立即退役，绝不 submit 死纹理。
 *
 * node 环境无 WebGPU：验证纯策略函数（与 computeImagerySkipKeys /
 * renderProtectionKeys 同一套「导出纯函数 + 单测钉行为」闸门模式）。
 */

/** 影像瓦片（mercator）的经纬矩形（同 globeSingleLayer.spec 互逆公式）。 */
function mercRect(key: string): { w: number; s: number; e: number; n: number } {
  const [z, x, y] = key.split('/').map(Number);
  const n2 = 2 ** z;
  return {
    w: (x / n2) * 360 - 180,
    e: ((x + 1) / n2) * 360 - 180,
    n: (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n2))) * 180) / Math.PI,
    s: (Math.atan(Math.sinh(Math.PI * (1 - (2 * (y + 1)) / n2))) * 180) / Math.PI,
  };
}

/** 完全覆盖影像瓦片矩形的地理 z 级 tile key 集。 */
function coveringTerrainKeys(imgKey: string, z: number): string[] {
  const r = mercRect(imgKey);
  const cols = 2 ** (z + 1);
  const rows = 2 ** z;
  const x0 = Math.floor(((r.w + 180) / 360) * cols);
  const x1 = Math.ceil(((r.e + 180) / 360) * cols) - 1;
  const y0 = Math.floor(((r.s + 90) / 180) * rows);
  const y1 = Math.ceil(((r.n + 90) / 180) * rows) - 1;
  const out: string[] = [];
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) out.push(`${z}/${x}/${y}`);
  }
  return out;
}

/** 最小 GPUTexture 替身（只带 readyTerrainSkipKeys 读的 width）。 */
function tex(width: number): GPUTexture {
  return { width } as unknown as GPUTexture;
}

describe('no-void-window 回归闸门（2026-10-30 三项修复）', () => {
  it('① resolveTexture=null：有 stale → keep-stale 不删；无 stale → create-fallback 保底', () => {
    // 旧行为钉死检查：null 分支绝不允许回到「删除 stale」。
    expect(tilePrimitiveAction(false, true)).toBe('keep-stale');
    expect(tilePrimitiveAction(false, false)).toBe('create-fallback');
    // 非 null 一律走正常绑定/重建路径。
    expect(tilePrimitiveAction(true, true)).toBe('bind-or-rebuild');
    expect(tilePrimitiveAction(true, false)).toBe('bind-or-rebuild');
  });

  it('② 挂 fallback 的地形块不进 skip 贡献集，且不清空其它真实块的压制（逐瓦片局部性）', () => {
    const fallback = tex(1);
    // IMG（湖北内）由真实纹理块完整覆盖；IMG2（远隔经度）只被 fallback 块覆盖。
    const IMG = '8/205/104';
    const IMG2 = '8/100/104';
    const realKeys = coveringTerrainKeys(IMG, 8);
    const fallbackKeys = coveringTerrainKeys(IMG2, 8);
    const entries = new Map<string, { texture: GPUTexture }>();
    for (const k of realKeys) entries.set(k, { texture: tex(256) });
    for (const k of fallbackKeys) entries.set(k, { texture: fallback });

    const ready = readyTerrainSkipKeys(entries, fallback);
    // 全局 drapingReady 旧行为回归点：一条 fallback 不再清空整个贡献集。
    expect(ready.size).toBe(realKeys.length);
    for (const k of realKeys) expect(ready.has(k)).toBe(true);
    for (const k of fallbackKeys) expect(ready.has(k)).toBe(false);

    // 覆盖数学随贡献集联动：真实块区域照常压制，fallback 独占区域由影像壳垫底。
    const skip = computeImagerySkipKeys(ready, [IMG, IMG2]);
    expect(skip.has(IMG)).toBe(true);
    expect(skip.has(IMG2)).toBe(false);

    // width≤1 守卫：非 fallback 引用的一像素占位纹理同样不算真实 draping。
    const placeholder = new Map([['8/1/1', { texture: tex(1) }]]);
    expect(readyTerrainSkipKeys(placeholder, null).size).toBe(0);
  });

  it('③ 地形裙边深度下限 400m（深于影像壳 300m 下沉，封死 coverage 边界凹槽）', () => {
    expect(MIN_SKIRT_DEPTH).toBe(400.0);
    expect(MIN_SKIRT_DEPTH).toBeGreaterThan(300); // IMAGERY_LIFT 的绝对值
  });

  it('④ 地形 keep-stale：在集内归零；出集宽限期内保留；超宽限退役（旧行为回归点=首帧出集即退役）', () => {
    const GRACE = 6;
    // 在集内：无条件 keep（调用方将计数归零）。
    expect(terrainPrimitiveAction(true, 0, GRACE)).toBe('keep');
    expect(terrainPrimitiveAction(true, 99, GRACE)).toBe('keep');
    // 出集第一帧（staleFrames=0）必须 keep-stale —— 旧的立即销毁行为
    // 正是 3 帧周期 LRU 旋转下逐帧太空色缝隙的成因。
    expect(terrainPrimitiveAction(false, 0, GRACE)).toBe('keep-stale');
    // 宽限期内逐帧递增仍保留：覆盖实测 3 帧旋转周期 + 调度抖动。
    for (let f = 1; f < GRACE; f++) {
      expect(terrainPrimitiveAction(false, f, GRACE)).toBe('keep-stale');
    }
    // 超过宽限才退役：真正离开视域的瓦片至多多留 ~0.1s。
    expect(terrainPrimitiveAction(false, GRACE, GRACE)).toBe('retire');
    expect(terrainPrimitiveAction(false, GRACE + 1, GRACE)).toBe('retire');
    // 宽限=0 退化为旧行为（立即退役），保证参数语义自洽。
    expect(terrainPrimitiveAction(false, 0, 0)).toBe('retire');
  });

  it('⑤ keep-stale 保活 pin：pinKey=绑定纹理的实际缓存 key；pin 期免疫 LRU 逐出，unpin 后恢复可逐', () => {
    // pinKey 必须是绑定纹理对应的实际缓存 key（祖先回退时=父级 key，不是瓦片自身 key）
    expect(resolvedTextureKey(new TileKey(5, 3, 7), 0)).toBe('5/3/7');
    expect(resolvedTextureKey(new TileKey(5, 3, 7), 1)).toBe('4/1/3');
    expect(resolvedTextureKey(new TileKey(5, 3, 7), 2)).toBe('3/0/1');

    // 逐出语义须用高于 PIN_LEVEL=4 的 key（粗层固有豁免，见 renderGuard spec）
    const cache = new TileTextureCache({ capacity: 1 });
    const bound = tex(256);
    cache.put('13/0/1', bound);
    // keep-stale 保留帧：记录 pinKey 并 pin → 容量压力不再逐出绑定纹理
    cache.pin('13/0/1');
    cache.put('14/9/9', tex(256)); // effective = 1 + 1(pinned) = 2，全员驻留
    expect(cache.get('13/0/1')).toBe(bound);
    expect(staleTextureLive('13/0/1', bound, cache)).toBe(true);
    // retire 帧：_destroyTilePrimitive 单点 unpin → 豁免额度如数归还（不泄漏）
    cache.unpin('13/0/1');
    cache.put('14/8/8', tex(256)); // size 3 > effective 1 → 逐出最旧的 13/0/1
    expect(cache.has('13/0/1')).toBe(false);
    // 已逐出 ⇒ 绑定纹理排队延迟销毁 ⇒ staleTextureLive=false ⇒ 必须退役，
    // 绝不允许继续 submit（"Destroyed texture used in a submit" 回归点）。
    expect(staleTextureLive('13/0/1', bound, cache)).toBe(false);
  });

  it('⑥ put() 替换/无缓存/fallback 裁决 + grace=0 立即退役（pin 挡不住同 key 替换）', () => {
    const cache = new TileTextureCache({ capacity: 4 });
    const oldTex = tex(256);
    cache.put('8/1/2', oldTex);
    // put() 同 key 重传（重合成/重取）：替换无视 pin，旧纹理排队销毁 → retire
    const newTex = tex(256);
    cache.put('8/1/2', newTex);
    expect(staleTextureLive('8/1/2', oldTex, cache)).toBe(false);
    expect(staleTextureLive('8/1/2', newTex, cache)).toBe(true);
    // pinKey=undefined（Globe 自有 1×1 fallback/冰盖纹理）→ 恒可保留
    expect(staleTextureLive(undefined, oldTex, null)).toBe(true);
    // 有 pinKey 但缓存不可达（影像层已卸载的 stale 地形块）→ fail-closed retire
    expect(staleTextureLive('8/1/2', newTex, null)).toBe(false);
    // grace=0：出集首帧即 retire → 退役路径立即 unpin（对账：无宽限=无保留 pin）
    expect(terrainPrimitiveAction(false, 0, 0)).toBe('retire');
  });
});
