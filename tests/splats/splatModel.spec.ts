// SplatCollection / SplatModel / GPU 分块上传的行为锚点（Task 13）。
import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { SPLAT_CHUNK, SPLAT_SH_WORDS, buildSplatData } from '../../src/splats/SplatData';
import { SplatModel, resolveAxisFix, uploadSplatData } from '../../src/splats/SplatModel';
import { SAMPLE_SPZ, asContext, buildSplatSpz, makeContext, makeHost, synthRaw } from './splatFixtures';

describe('SplatModel 生命周期', () => {
  it('缺省 scale = 1 / EARTH_SCALE；加载后进入集合、可见；show 翻转让版本递增', async () => {
    const host = makeHost();
    const m = await SplatModel.fromBufferAsync({
      buffer: await buildSplatSpz(SAMPLE_SPZ),
      fileName: 'a.spz',
      scene: host,
    });
    expect(m.scale).toBe(1 / Camera.EARTH_SCALE);
    expect([m.splatCount, m.isReady]).toEqual([2, true]);
    expect(host.splats.visible()).toEqual([m]);
    expect(m.axisFix).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]); // SPZ 缺省 RUB
    const gpu = m.gpu;
    expect(gpu).not.toBeNull();
    expect(gpu!.chunks.map((c) => c.count)).toEqual([2]);
    expect(gpu!.chunks[0].statics.size).toBe(2 * 64);
    expect(gpu!.chunks[0].sh.size).toBe(2 * SPLAT_SH_WORDS[1] * 4);
    const v = host.splats.version;
    m.show = false;
    expect([host.splats.version, host.splats.visible()]).toEqual([v + 1, []]);
    expect(host.taaCalls).toBe(2); // 就绪一次、show 翻转一次
    m.applyModelMatrix();
    expect(host.taaCalls).toBe(3); // modelMatrix 变更
    m.destroy();
    expect(host.taaCalls).toBe(4); // 模型从场景移除
  });

  it('show 设成同值不递增版本、不重复通知 TAA；显式 scale 覆盖缺省', async () => {
    const host = makeHost();
    const m = await SplatModel.fromBufferAsync({
      buffer: await buildSplatSpz(SAMPLE_SPZ),
      fileName: 'a.spz',
      scene: host,
      scale: 0.5,
    });
    expect(m.scale).toBe(0.5);
    const v = host.splats.version;
    m.show = true; // 已是 true
    expect(host.splats.version).toBe(v);
    expect(host.taaCalls).toBe(1);
  });

  it('show: false 的模型仍在集合里、不可见；就绪仍通知一次 TAA', async () => {
    const host = makeHost();
    const m = await SplatModel.fromBufferAsync({
      buffer: await buildSplatSpz(SAMPLE_SPZ),
      fileName: 'a.spz',
      scene: host,
      show: false,
    });
    expect(host.splats.list).toEqual([m]);
    expect(host.splats.visible()).toEqual([]);
    expect(host.taaCalls).toBe(1);
  });

  it('applyModelMatrix 递增集合版本并通知 TAA', async () => {
    const host = makeHost();
    await SplatModel.fromBufferAsync({
      buffer: await buildSplatSpz(SAMPLE_SPZ),
      fileName: 'a.spz',
      scene: host,
    });
    const v = host.splats.version;
    host.splats.list[0].applyModelMatrix();
    expect(host.splats.version).toBe(v + 1);
    expect(host.taaCalls).toBe(2); // 就绪一次 + matrix 变更一次
  });

  it('destroy：缓冲全部销毁、从集合移除、幂等', async () => {
    const host = makeHost();
    const m = await SplatModel.fromBufferAsync({
      buffer: await buildSplatSpz(SAMPLE_SPZ),
      fileName: 'a.spz',
      scene: host,
    });
    const buffers = host.device.buffers;
    expect(buffers).toHaveLength(2);
    const v = host.splats.version;
    m.destroy();
    expect(buffers.every((b) => b.destroyed)).toBe(true);
    expect(host.splats.list).toEqual([]);
    expect(host.splats.version).toBe(v + 1);
    expect(m.gpu).toBeNull();
    expect(m.isReady).toBe(false);
    expect(host.taaCalls).toBe(2); // 就绪一次 + destroy 一次
    expect(() => m.destroy()).not.toThrow();
    expect(host.taaCalls).toBe(2); // 幂等：重复 destroy 不再通知
  });

  it('fromUrlAsync 缺 url / fromBufferAsync 缺 buffer → reject', async () => {
    const host = makeHost();
    await expect(SplatModel.fromUrlAsync({ scene: host })).rejects.toThrow(/url/);
    await expect(SplatModel.fromBufferAsync({ scene: host })).rejects.toThrow(/buffer/);
  });
});

describe('uploadSplatData', () => {
  it('分块：SPLAT_CHUNK + 5 个高斯 → 2 块，缓冲字节数精确', () => {
    const n = SPLAT_CHUNK + 5;
    const data = buildSplatData(n, synthRaw(n, 1), { coordinateSystem: null, source: { format: 'ply' } });
    const { chunks } = uploadSplatData(asContext(makeContext()), data);
    expect(chunks.map((c) => c.count)).toEqual([SPLAT_CHUNK, 5]);
    expect(chunks.map((c) => c.statics.size)).toEqual([SPLAT_CHUNK * 64, 5 * 64]);
    expect(chunks.map((c) => c.sh.size)).toEqual([
      SPLAT_CHUNK * SPLAT_SH_WORDS[1] * 4,
      5 * SPLAT_SH_WORDS[1] * 4,
    ]);
  });

  it('阶 0：sh 是每块 4 字节占位缓冲；用途 STORAGE | COPY_DST；占位不上传', () => {
    const data = buildSplatData(3, synthRaw(3, 0), { coordinateSystem: null, source: { format: 'ply' } });
    const ctx = makeContext();
    const { chunks } = uploadSplatData(asContext(ctx), data);
    expect(chunks.map((c) => c.sh.size)).toEqual([4]);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    expect(chunks.every((c) => c.statics.usage === usage)).toBe(true);
    expect(chunks.every((c) => c.sh.usage === usage)).toBe(true);
    expect(ctx.device.writes).toEqual([
      { label: 'Splat.chunkStatics#0', offset: 0, byteLength: 3 * 64 },
    ]);
  });

  it('空模型：chunks = []，不创建任何缓冲', () => {
    const ctx = makeContext();
    const data = buildSplatData(0, synthRaw(0, 0), { coordinateSystem: null, source: { format: 'ply' } });
    const { chunks } = uploadSplatData(asContext(ctx), data);
    expect(chunks).toEqual([]);
    expect(ctx.device.buffers).toHaveLength(0);
    expect(ctx.device.writes).toHaveLength(0);
  });

  it('超上限 → throw，报错写明上限，且不创建任何缓冲', () => {
    const ctx = makeContext({ maxStorageBufferBindingSize: 1024 });
    const data = buildSplatData(100, synthRaw(100, 0), { coordinateSystem: null, source: { format: 'ply' } });
    expect(() => uploadSplatData(asContext(ctx), data)).toThrow(/1024/);
    expect(ctx.device.buffers).toHaveLength(0);
  });
});

describe('resolveAxisFix', () => {
  it('RUB → 单位阵；RDF 与 PLY 的 auto → 绕 X 轴 180°；显式 y-up 覆盖；别的坐标系 throw', () => {
    expect([...resolveAxisFix('auto', 'RUB')]).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    expect([...resolveAxisFix('auto', 'RDF')]).toEqual([1, 0, 0, 0, -1, 0, 0, 0, -1]);
    expect([...resolveAxisFix('auto', null)]).toEqual([1, 0, 0, 0, -1, 0, 0, 0, -1]);
    expect([...resolveAxisFix('y-up', 'RDF')]).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    expect([...resolveAxisFix('y-down', 'RUB')]).toEqual([1, 0, 0, 0, -1, 0, 0, 0, -1]);
    expect(() => resolveAxisFix('auto', 'RDB')).toThrow(/坐标系/);
  });
});
