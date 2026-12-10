// SplatPass 骨架（Task 14）：空集合零命令、生命周期、帧缓冲容量与布局契约。
import { describe, expect, it } from 'vitest';
import type { SplatModel } from '../../src/splats/SplatModel';
import {
  makeSplatHarness,
  makeStubModel,
  type BGLRecord,
  type PipelineLayoutRecord,
  type PipelineRecord,
  type SplatHarness,
} from './splatPassHelpers';

const model = (count: number) => makeStubModel(count, 0) as unknown as SplatModel;

function storageInStage(layout: PipelineLayoutRecord): number {
  let total = 0;
  for (const bgl of layout.bindGroupLayouts as readonly BGLRecord[]) {
    for (const entry of bgl.entries) {
      const type = entry.buffer?.type;
      if (type === 'storage' || type === 'read-only-storage') total++;
    }
  }
  return total;
}

function shortName(pipeline: PipelineRecord): string {
  return pipeline.label.replace(/^Splat\./, '');
}

function bufferLabel(entry: GPUBindGroupEntry): string | undefined {
  return (entry.resource as { buffer?: { label?: string } }).buffer?.label;
}

function sizeOf(h: SplatHarness, label: string): number | undefined {
  return h.buffers.find((b) => b.label === label)?.size;
}

describe('SplatPass 生命周期与空集合', () => {
  it('集合为空：execute 对 encoder 零调用，不创建任何 GPU 资源', () => {
    const h = makeSplatHarness();
    h.pass.execute(h.encoder, h.target, 0);
    expect([h.calls, h.buffers, h.pipelines]).toEqual([[], [], []]);
  });

  it('构造 / prepare / updateCamera 不建任何 GPU 资源、不写缓冲', () => {
    const h = makeSplatHarness();
    h.pass.prepare();
    h.pass.updateCamera(h.camera);
    expect([h.calls, h.buffers, h.pipelines, h.bindGroups, h.writes.size])
      .toEqual([[], [], [], [], 0]);
  });

  it('destroy 之后 execute：零调用、不抛', () => {
    const h = makeSplatHarness();
    h.pass.destroy();
    expect(() => h.pass.execute(h.encoder, h.target, 0)).not.toThrow();
    expect(h.calls).toEqual([]);
  });

  it('destroy 销毁全部自建缓冲，幂等', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    const created = h.buffers.map((b) => b.buffer);
    expect(created.length).toBeGreaterThan(0);
    h.pass.destroy();
    expect(created.every((b) => b.destroyed)).toBe(true);
    expect(() => h.pass.destroy()).not.toThrow();
  });

  it('设备丢失视同已销毁：零调用、零资源', () => {
    const h = makeSplatHarness({ deviceLost: true });
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    expect([h.calls, h.buffers, h.pipelines]).toEqual([[], [], []]);
  });
});

describe('SplatPass 帧缓冲容量', () => {
  it('有可见模型：按容量 2048 建帧缓冲，字节数精确；重复 execute 不重建', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    expect(sizeOf(h, 'Splat.words')).toBe(2048 * 16);
    expect(sizeOf(h, 'Splat.keysRaw')).toBe(2048 * 4);
    expect(sizeOf(h, 'Splat.blockHistograms')).toBe(256 * 1 * 4);
    expect(sizeOf(h, 'Splat.blockOffsets')).toBe(1 * 4);
    expect(sizeOf(h, 'Splat.quadIndex')).toBe(6144 * 2);
    const n = h.buffers.length;
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.buffers).toHaveLength(n);
  });

  it('容量只增不减：更大的模型按新容量重建；换回小模型不缩', () => {
    const h = makeSplatHarness();
    const big = model(5000);
    h.collection.add(big);
    h.pass.execute(h.encoder, h.target, 0);
    const words = () => {
      const list = h.buffers.filter((b) => b.label === 'Splat.words');
      return list[list.length - 1].size;
    };
    expect(words()).toBe(6144 * 16);
    expect(h.pass.debugStats()).toEqual({ visibleModels: 1, visibleSplats: 5000, capacity: 6144 });
    h.collection.remove(big);
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    expect(words()).toBe(6144 * 16);
    expect(h.pass.debugStats()).toEqual({ visibleModels: 1, visibleSplats: 100, capacity: 6144 });
  });

  it('debugStats：未 execute 时 capacity = 0；资源建好后报已分配容量', () => {
    const h = makeSplatHarness();
    expect(h.pass.debugStats()).toEqual({ visibleModels: 0, visibleSplats: 0, capacity: 0 });
    h.collection.add(model(100));
    expect(h.pass.debugStats()).toEqual({ visibleModels: 1, visibleSplats: 100, capacity: 0 });
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats()).toEqual({ visibleModels: 1, visibleSplats: 100, capacity: 2048 });
  });

  it('words 超过 maxStorageBufferBindingSize：抛错且报错含数值与上限，不建任何缓冲', () => {
    const h = makeSplatHarness({ maxStorageBufferBindingSize: 1024 });
    h.collection.add(model(100)); // 容量 2048 → words 32768 B
    expect(() => h.pass.execute(h.encoder, h.target, 0)).toThrow(/32768.*1024/);
    expect([h.calls, h.buffers, h.pipelines]).toEqual([[], [], []]);
  });
});

describe('SplatPass 帧缓冲标签与字节数', () => {
  it('标签逐项正确（容量 2048 块），占位缓冲是两块不同的 4 B 缓冲', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    const expected: Record<string, number> = {
      'Splat.words': 2048 * 16,
      'Splat.keysRaw': 2048 * 4,
      'Splat.cKeys': 2048 * 4,
      'Splat.cValues': 2048 * 4,
      'Splat.sortedKeys': 2048 * 4,
      'Splat.order': 2048 * 4,
      'Splat.blockHistograms': 256 * 1 * 4,
      'Splat.digitTotals': 256 * 4,
      'Splat.blockOffsets': 1 * 4,
      'Splat.splatCount': 4,
      'Splat.dispatchArgs': 16,
      'Splat.drawArgs': 20,
      'Splat.passShift0': 4,
      'Splat.passShift8': 4,
      'Splat.passShift16': 4,
      'Splat.quadIndex': 6144 * 2,
      'Splat.frameParams': 64,
      'Splat.chunkParams': 256,
    };
    for (const [label, size] of Object.entries(expected)) {
      expect([label, sizeOf(h, label)]).toEqual([label, size]);
    }
    const placeholders = h.buffers.filter((b) => b.label === 'Splat.placeholder');
    expect(placeholders.map((b) => b.size)).toEqual([4, 4]);
    expect(placeholders[0].buffer).not.toBe(placeholders[1].buffer);
  });

  it('quadIndex 内容 = 1024 个四边形的 [0,1,2,2,1,3] 拼装；passShift 写 0 / 8 / 16', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    const bytes = h.writes.get('Splat.quadIndex')!;
    const idx = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    expect(idx.length).toBe(6144);
    expect(Array.from(idx.slice(0, 12))).toEqual([0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]);
    expect(Array.from(idx.slice(-6))).toEqual([4092, 4093, 4094, 4094, 4093, 4095]);
    const shift = (label: string) => new Uint32Array(h.writes.get(label)!.buffer)[0];
    expect([shift('Splat.passShift0'), shift('Splat.passShift8'), shift('Splat.passShift16')])
      .toEqual([0, 8, 16]);
  });
});

describe('SplatPass 布局契约（R26 / R34 按类裁剪）', () => {
  function prepared(): SplatHarness {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    return h;
  }

  it('9 条 compute 管线齐全；每条 ≤ 4 个组槽、每阶段存储 ≤ 8', () => {
    const h = prepared();
    const compute = h.pipelines.filter((p) => p.kind === 'compute');
    expect(compute.map(shortName).sort()).toEqual([
      'compact_counts', 'compact_scan', 'compact_scatter', 'project',
      'radix_block_scan', 'radix_histogram', 'radix_scatter',
      'write_dispatch_args', 'write_draw_args',
    ].sort());
    for (const pipeline of compute) {
      expect(pipeline.layout.bindGroupLayouts.length, pipeline.label).toBeLessThanOrEqual(4);
      expect(storageInStage(pipeline.layout), pipeline.label).toBeLessThanOrEqual(8);
    }
  });

  it('各管线每阶段存储数符合裁剪表（compact 7 含占位槽 / radix 8 顶格）', () => {
    const h = prepared();
    const counts = Object.fromEntries(
      h.pipelines.filter((p) => p.kind === 'compute').map((p) => [shortName(p), storageInStage(p.layout)]),
    );
    expect(counts).toEqual({
      project: 4,
      compact_counts: 7,
      compact_scan: 7,
      compact_scatter: 7,
      radix_histogram: 8,
      radix_block_scan: 4,
      radix_scatter: 8,
      write_dispatch_args: 3,
      write_draw_args: 3,
    });
  });

  it('绘制管线用单独一份只读组 1 BGL；order 只出现在绘制组 1', () => {
    const h = prepared();
    const drawG1 = h.bindGroupLayouts.find((b) => b.label === 'Splat.BG.G1.draw')!;
    const types = new Map(drawG1.entries.map((e) => [e.binding, e.buffer?.type]));
    expect(types.get(0)).toBe('uniform');
    expect([types.get(1), types.get(3), types.get(4)])
      .toEqual(['read-only-storage', 'read-only-storage', 'read-only-storage']);
    const orderOwners = h.bindGroups
      .filter((bg) => (bg.label ?? '').startsWith('Splat.BG.G1'))
      .filter((bg) => bg.entries.some((e) => bufferLabel(e) === 'Splat.order'))
      .map((bg) => bg.label);
    expect(orderOwners).toEqual(['Splat.BG.G1.draw']);
  });

  it('压缩组 2 的 srcKeys / srcValues 绑两块不同的占位缓冲（不可写别名）', () => {
    const h = prepared();
    const compact = h.bindGroups.find((b) => b.label === 'Splat.BG.G2.compact')!;
    const labels = new Map(compact.entries.map((e) => [e.binding, bufferLabel(e)]));
    expect([labels.get(0), labels.get(1)]).toEqual(['Splat.placeholder', 'Splat.placeholder']);
    expect([labels.get(2), labels.get(3), labels.get(6)])
      .toEqual(['Splat.cKeys', 'Splat.cValues', 'Splat.blockOffsets']);
    const src0 = compact.entries.find((e) => e.binding === 0)!.resource as { buffer: unknown };
    const src1 = compact.entries.find((e) => e.binding === 1)!.resource as { buffer: unknown };
    expect(src0.buffer).not.toBe(src1.buffer);
  });

  it('三趟排序的组 2 依次带 passShift0 / 8 / 16；排序管线不绑 8 / 9', () => {
    const h = prepared();
    const shifts = ['Splat.BG.G2.radix0', 'Splat.BG.G2.radix8', 'Splat.BG.G2.radix16'].map((label) => {
      const bg = h.bindGroups.find((b) => b.label === label)!;
      return bufferLabel(bg.entries.find((e) => e.binding === 7)!);
    });
    expect(shifts).toEqual(['Splat.passShift0', 'Splat.passShift8', 'Splat.passShift16']);
    const radix = h.bindGroupLayouts.find((b) => b.label === 'Splat.BG.G2.radix')!;
    const bindings = radix.entries.map((e) => e.binding);
    expect(bindings).toEqual([0, 1, 2, 3, 4, 5, 7]);
  });
});

