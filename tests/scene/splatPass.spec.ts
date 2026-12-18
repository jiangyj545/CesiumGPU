// SplatPass 骨架（Task 14）：空集合零命令、生命周期、帧缓冲容量与布局契约。
// Task 15：投影 / 绘制参数 / 绘制编码、静态相机短路、线性输出三态与绘制管线缓存。
// Task 16：压缩三内核 + 三趟基数排序的派发次序与组 2 绑定轮换。
// perf-splat-lod（T5）：O1 投影派发按 ceil(count/256)、O2 组 3 绑定组按分块缓存、O4 容量回收
// opt-in、collection.update 挂点在 visible() 之前。红-proof（先看它红）：
//   · O1 改回写死 1024 → 「O1：投影派发按 ceil(count / 256)」红（期望 [2,3] / [1024,1]）；
//   · O2 缓存不在缓冲重建时作废 → 「O2：…容量重建后换新」红（旧 chunkParams 已 destroyed）；
//   · O4 缺省打开 → 「容量只增不减」与「O4：缺省关闭」红；
//   · 挂点挪到 visible() 之后 / 未 updateCamera 也调层 → 「挂点」用例红（seenWhileUpdating 应为 [0]）；
//   · 层每帧翻 show（即使块集不变）→ 「静态短路在分块层挂接时仍生效」红。
import { describe, expect, it } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import type { SplatModel } from '../../src/splats/SplatModel';
import { SPLAT_CHUNK } from '../../src/splats/SplatData';
import { SPLAT_CHUNK_PARAM_BYTES, SPLAT_DEFAULT_PARAMS } from '../../src/splats/SplatParams';
import {
  makeSplatHarness,
  makeStubModel,
  type BGLRecord,
  type DispatchRecord,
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

/** 一次 execute 的全部 compute 派发（跨 compute pass 展平）。 */
function dispatchList(h: SplatHarness): DispatchRecord[] {
  return h.computePasses.flatMap((p) => p.dispatches);
}

/** 按「缓冲标签 + 字节偏移」取最近一次 writeBuffer 的内容副本。 */
function writeAt(h: SplatHarness, label: string, offset: number): Uint8Array {
  for (let i = h.writeCalls.length - 1; i >= 0; i--) {
    const call = h.writeCalls[i];
    if (call.label === label && call.offset === offset) return call.data;
  }
  throw new Error(`没有 ${label}@${offset} 的 writeBuffer 记录`);
}

/** 标签为 Splat.draw 的渲染管线（按格式 × 线性缓存）。 */
function drawPipelines(h: SplatHarness): PipelineRecord[] {
  return h.pipelines.filter((p) => p.label === 'Splat.draw');
}

type Vec3 = readonly [number, number, number];

/** 列主序 4×4 的 3×3 部分乘向量（测试侧独立实现，不 import 被测公式）。 */
function mulMat4(m: Float32Array, p: Vec3): Vec3 {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2],
  ];
}

/** 行主序 3×3 乘向量。 */
function mulAxis(axis: readonly number[], p: Vec3): Vec3 {
  return [
    axis[0] * p[0] + axis[1] * p[1] + axis[2] * p[2],
    axis[3] * p[0] + axis[4] * p[1] + axis[5] * p[2],
    axis[6] * p[0] + axis[7] * p[1] + axis[8] * p[2],
  ];
}

/**
 * 独立真值（裁定 R42）：world = T + scale · M₃ · axisFix · (center + p)，
 * p_rel（米）= (world − camPos) × EARTH_SCALE。T 优先 exactTranslation。
 */
function expectedPrelMeters(
  modelMatrix: Matrix4,
  axisFix: readonly number[],
  center: Vec3,
  scale: number,
  camPos: Vec3,
  p: Vec3,
): Vec3 {
  const v = modelMatrix.values;
  const exact = modelMatrix.exactTranslation;
  const t = exact ?? [v[12], v[13], v[14]];
  const local = mulAxis(axisFix, [center[0] + p[0], center[1] + p[1], center[2] + p[2]]);
  const world = mulMat4(v, [local[0] * scale, local[1] * scale, local[2] * scale]);
  const out: number[] = [];
  for (let i = 0; i < 3; i++) {
    out.push((t[i] + world[i] - camPos[i]) * 6378137);
  }
  return out as unknown as Vec3;
}

/** A·p + offsetM（从写出的分块参数读取；aRows = 3 行 × 4 分量）。 */
function gotPrelMeters(aRows: number[][], offsetM: number[], p: Vec3): Vec3 {
  return [
    aRows[0][0] * p[0] + aRows[0][1] * p[1] + aRows[0][2] * p[2] + offsetM[0],
    aRows[1][0] * p[0] + aRows[1][1] * p[1] + aRows[1][2] * p[2] + offsetM[1],
    aRows[2][0] * p[0] + aRows[2][1] * p[1] + aRows[2][2] * p[2] + offsetM[2],
  ];
}

/** 逐分量相对误差 < tol（offsetM 是 f32，绝对值大，用相对口径）。 */
function expectCloseRel(got: Vec3, expected: Vec3, tol: number): void {
  for (let i = 0; i < 3; i++) {
    const scale = Math.max(1, Math.abs(expected[i]));
    expect(Math.abs(got[i] - expected[i]) / scale).toBeLessThan(tol);
  }
}

describe('SplatPass 生命周期与空集合', () => {
  it('集合为空：execute 对 encoder 零调用，不创建任何 GPU 资源', () => {
    const h = makeSplatHarness();
    h.pass.execute(h.encoder, h.target, 0);
    expect([h.calls, h.buffers, h.bindGroupLayouts, h.pipelines]).toEqual([[], [], [], []]);
  });

  it('构造 / prepare / updateCamera 不建任何 GPU 资源、不写缓冲', () => {
    const h = makeSplatHarness();
    h.pass.prepare();
    h.pass.updateCamera(h.camera);
    expect([h.calls, h.buffers, h.bindGroupLayouts, h.pipelines, h.bindGroups, h.writes.size])
      .toEqual([[], [], [], [], [], 0]);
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
    // 跨缓冲不变量：blockHistograms 每块 256 个 u32，块数由 blockOffsets（块数 × 4 B）给出。
    expect(sizeOf(h, 'Splat.blockHistograms')).toBe(sizeOf(h, 'Splat.blockOffsets')! * 256);
  });

  it('间接参数缓冲带 INDIRECT、quadIndex 带 INDEX（绘制 / 派发编码的前提）', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    const usageOf = (label: string) => h.buffers.find((b) => b.label === label)!.usage;
    // node 环境枚举值照 harness 的桩：INDIRECT = 256、INDEX = 16。
    expect(usageOf('Splat.dispatchArgs') & 256).toBe(256);
    expect(usageOf('Splat.drawArgs') & 256).toBe(256);
    expect(usageOf('Splat.quadIndex') & 16).toBe(16);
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

describe('SplatPass 生命周期补充（Task 15）', () => {
  it('destroy 后 capacity 归零（帧缓冲与容量一起重置）', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats().capacity).toBe(2048);
    h.pass.destroy();
    expect(h.pass.debugStats().capacity).toBe(0);
  });
});

describe('SplatPass 投影 / 绘制编码（Task 15）', () => {
  function encoded(addModel = true): SplatHarness {
    const h = makeSplatHarness();
    if (addModel) h.collection.add(model(100));
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    return h;
  }

  it('一个可见模型：投影一次派发（首，工作组数 = ceil(100 / 256) = 1，O1）→ 绘制参数一次（末）→ 只读深度重挂的渲染 pass → 间接绘制一次', () => {
    const h = encoded();
    const ds = h.computePasses[0].dispatches.map((d) => [d.pipeline, d.kind, d.x]);
    // O1：按块内实际高斯数派发（旧版写死 1024）；越界线程在 project_main 入口即返回，逐字节等价
    expect(ds[0]).toEqual(['project', 'direct', 1]);
    expect(ds[ds.length - 1]).toEqual(['write_draw_args', 'direct', 1]);
    // 组 3 的动态偏移：statics / sh 偏移 0，chunk uniform = 块序号 × 256
    const g3 = h.computePasses[0].boundGroups.filter((b) => b.index === 3);
    expect(g3.map((b) => b.offsets)).toEqual([[0, 0, 0]]);
    const chunkGroup = g3[0].group as { entries: readonly GPUBindGroupEntry[] };
    expect(chunkGroup.entries.map(bufferLabel))
      .toEqual(['Splat.chunkStatics#0', 'Splat.chunkSh#0', 'Splat.chunkParams']);
    expect(chunkGroup.entries[2].resource).toMatchObject({
      buffer: h.bufferByLabel('Splat.chunkParams'), offset: 0, size: 128,
    });

    const rp = h.renderPasses[0];
    expect(rp.descriptor.depthStencilAttachment).toEqual({ view: h.depthView, depthReadOnly: true });
    const colorAttachments = Array.from(rp.descriptor.colorAttachments);
    expect(colorAttachments[0]).toMatchObject({ view: h.target, loadOp: 'load', storeOp: 'store' });
    expect(rp.draws).toEqual([
      { kind: 'drawIndexedIndirect', buffer: h.bufferByLabel('Splat.drawArgs'), offset: 0 },
    ]);
    // harness 的渲染 pass 记录去掉 'Splat.' 前缀（与 compute 派发同名约定）
    expect(rp.pipeline).toBe('draw');
    expect(drawPipelines(h)[0].label).toBe('Splat.draw');
    expect(rp.indexBuffer).toEqual({ buffer: h.bufferByLabel('Splat.quadIndex'), format: 'uint16' });

    // 绘制管线状态：深度只读不写、不剔除、预乘 over 混合
    const draw = drawPipelines(h);
    expect(draw).toHaveLength(1);
    const desc = draw[0].descriptor as unknown as {
      depthStencil: Record<string, unknown>;
      primitive: { cullMode: string };
      fragment: { targets: Array<{ blend: { color: Record<string, unknown>; alpha: Record<string, unknown> } }> };
    };
    expect(desc.depthStencil)
      .toEqual({ format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' });
    expect(desc.primitive.cullMode).toBe('none');
    expect(desc.fragment.targets[0].blend.color)
      .toMatchObject({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha' });
    expect(desc.fragment.targets[0].blend.alpha)
      .toMatchObject({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha' });
  });

  it('两分块模型：每块一次投影，组 3 动态偏移按块序号 × 256 递增', () => {
    const h = makeSplatHarness();
    h.collection.add(makeStubModel(SPLAT_CHUNK + 1, 0) as unknown as SplatModel);
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.computePasses[0].dispatches.filter((d) => d.pipeline === 'project')).toHaveLength(2);
    const offsets = h.computePasses[0].boundGroups
      .filter((b) => b.index === 3)
      .map((b) => b.offsets);
    expect(offsets).toEqual([[0, 0, 0], [0, 0, SPLAT_CHUNK_PARAM_BYTES]]);
    expect(sizeOf(h, 'Splat.chunkParams')).toBe(2 * SPLAT_CHUNK_PARAM_BYTES);
    // 第二块的全局起始下标 = 第一块的高斯数
    const bytes = writeAt(h, 'Splat.chunkParams', SPLAT_CHUNK_PARAM_BYTES);
    const info = new Uint32Array(bytes.buffer, bytes.byteOffset, 32).slice(28, 32);
    expect(Array.from(info)).toEqual([SPLAT_CHUNK, 1, 0, 0]);
  });

  it('帧参数 64 B：viewport / params / params2 / flags.y = 本帧可见总数 N', () => {
    const h = encoded();
    const bytes = writeAt(h, 'Splat.frameParams', 0);
    const f = new Float32Array(bytes.buffer, bytes.byteOffset, 16);
    expect(f[0]).toBe(1000);
    expect(f[1]).toBe(1000);
    expect(f[2]).toBeCloseTo(2 / 1000, 6); // f32 存储，2 / w 有舍入
    expect(f[3]).toBeCloseTo(2 / 1000, 6);
    expect(f[4]).toBeCloseTo(SPLAT_DEFAULT_PARAMS.blurAmount, 6);
    expect(f[5]).toBeCloseTo(SPLAT_DEFAULT_PARAMS.maxStdDev, 6);
    expect(f[6]).toBeCloseTo(SPLAT_DEFAULT_PARAMS.minAlpha, 9);
    expect(f[7]).toBeCloseTo(SPLAT_DEFAULT_PARAMS.falloff, 6);
    expect(f[8]).toBeCloseTo(SPLAT_DEFAULT_PARAMS.clipXY, 6);
    expect(f[9]).toBeCloseTo(SPLAT_DEFAULT_PARAMS.minPixelRadius, 6);
    expect(f[10]).toBeCloseTo(SPLAT_DEFAULT_PARAMS.maxPixelRadius, 6);
    expect(f[11]).toBeCloseTo(1 / 6378137, 12);
    const u = new Uint32Array(bytes.buffer, bytes.byteOffset, 16);
    expect(u[12]).toBe(0);   // bgra8unorm ≠ HDR → 线性输出 0
    expect(u[13]).toBe(100); // flags.y = N
  });

  it('分块参数：A 行 = scale·M₃·axisFix、nRow = A⁻¹、offsetM 米制、info = (base,count,shDegree,0)', () => {
    const h = makeSplatHarness();
    const modelMatrix = Matrix4.fromUniformScale(2);
    h.collection.add(makeStubModel(100, 2, { modelMatrix, center: [10, 20, 30] }) as unknown as SplatModel);
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    const bytes = writeAt(h, 'Splat.chunkParams', 0);
    const f = new Float32Array(bytes.buffer, bytes.byteOffset, 32);
    // A = (scale × EARTH_SCALE) · M₃ · axisFix = 2·I；nRow = A⁻¹ 的行 = 0.5·I
    expect(f[0]).toBeCloseTo(2, 9); expect(f[1]).toBe(0); expect(f[2]).toBe(0); expect(f[3]).toBe(0);
    expect(f[5]).toBeCloseTo(2, 9);
    expect(f[10]).toBeCloseTo(2, 9);
    expect(f[12]).toBeCloseTo(0.5, 9); expect(f[13]).toBe(0);
    expect(f[17]).toBeCloseTo(0.5, 9);
    expect(f[22]).toBeCloseTo(0.5, 9);
    // offsetM = (M₃ · (center · scale)) × EARTH_SCALE ≈ 2 × center（相机在原点）
    expect(f[24]).toBeCloseTo(20, 9);
    expect(f[25]).toBeCloseTo(40, 9);
    expect(f[26]).toBeCloseTo(60, 9);
    expect(f[27]).toBe(0);
    const info = new Uint32Array(bytes.buffer, bytes.byteOffset, 32).slice(28, 32);
    expect(Array.from(info)).toEqual([0, 100, 2, 0]);
  });

  it('R42：A = s·M₃·axisFix、中心项也过 axisFix——A·p + offsetM 与独立公式逐分量一致', () => {
    // 与 axisFix = diag(1,−1,−1) 不对易的旋转：绕 z 45° × 绕 x 30°
    const rotation = Matrix4.multiply(
      Matrix4.fromRotationZ(Math.PI / 4),
      Matrix4.fromRotationX(Math.PI / 6),
      new Matrix4(),
    );
    const axisFix = [1, 0, 0, 0, -1, 0, 0, 0, -1] as const;
    const center = [1000, 2000, 3000] as const;
    const cam = [0.001, -0.002, 0.003] as const;
    const h = makeSplatHarness();
    h.collection.add(makeStubModel(100, 0, { modelMatrix: rotation, axisFix, center }) as unknown as SplatModel);
    h.camera.position.x = cam[0];
    h.camera.position.y = cam[1];
    h.camera.position.z = cam[2];
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    const f = new Float32Array(writeAt(h, 'Splat.chunkParams', 0).buffer.slice(0));
    const aRows = [
      Array.from(f.slice(0, 4)), Array.from(f.slice(4, 8)), Array.from(f.slice(8, 12)),
    ];
    const offsetM = Array.from(f.slice(24, 28));
    const scale = 1 / 6378137;
    for (const p of [[1, 2, 3], [-4, 5, 6]] as const) {
      expectCloseRel(
        gotPrelMeters(aRows, offsetM, p),
        expectedPrelMeters(rotation, axisFix, center, scale, cam, p),
        1e-5,
      );
    }
  });

  it('modelMatrix.exactTranslation：自洽旁车用精确值；不自洽时退回 f32 平移列', () => {
    // (a) 自洽旁车：values 存 fround(exact)，相机也放在 fround 处。offsetM 应等于
    //     (exact − fround(exact)) × EARTH_SCALE（米级非零）——回退 f32 会得到 0。
    const exact: Vec3 = [0.1, 0.2, 0.3];
    const rounded = exact.map((t) => Math.fround(t)) as unknown as Vec3;
    const precise = Matrix4.identity();
    precise.values[12] = rounded[0]; precise.values[13] = rounded[1]; precise.values[14] = rounded[2];
    precise.setExactTranslation(exact);
    const h = makeSplatHarness();
    h.collection.add(makeStubModel(100, 0, { modelMatrix: precise }) as unknown as SplatModel);
    h.camera.position.x = rounded[0];
    h.camera.position.y = rounded[1];
    h.camera.position.z = rounded[2];
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    const f = new Float32Array(writeAt(h, 'Splat.chunkParams', 0).buffer.slice(0));
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(f[24 + i] - (exact[i] - rounded[i]) * 6378137)).toBeLessThan(1e-3);
    }

    // (b) 旁车与平移列不自洽 → getter 自校验返回 null → 退回 f32 平移列（9）
    const stale = Matrix4.identity();
    stale.values[12] = 9; stale.values[13] = 9; stale.values[14] = 9;
    stale.setExactTranslation(exact);
    const h2 = makeSplatHarness();
    h2.collection.add(makeStubModel(100, 0, { modelMatrix: stale }) as unknown as SplatModel);
    h2.pass.updateCamera(h2.camera);
    h2.pass.execute(h2.encoder, h2.target, 0);
    const g = new Float32Array(writeAt(h2, 'Splat.chunkParams', 0).buffer.slice(0));
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(g[24 + i] - 9 * 6378137)).toBeLessThan(8); // f32 在 ~5.7e7 处 ULP = 4
    }
  });

  it('nRow = A⁻¹ 而不是转置逆：非正交 A 下 nRow·A = I，且 nRow ≠ Aᵀ', () => {
    // M₃ = Rz45° · diag(2,3,0.5)：非正交，A⁻¹ ≠ Aᵀ
    const m = Matrix4.multiply(
      Matrix4.fromRotationZ(Math.PI / 4),
      Matrix4.fromScale(new Cartesian3(2, 3, 0.5)),
      new Matrix4(),
    );
    const axisFix = [1, 0, 0, 0, -1, 0, 0, 0, -1] as const;
    const h = makeSplatHarness();
    h.collection.add(makeStubModel(100, 0, { modelMatrix: m, axisFix }) as unknown as SplatModel);
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    const f = new Float32Array(writeAt(h, 'Splat.chunkParams', 0).buffer.slice(0));
    const a = [0, 1, 2].map((r) => [f[r * 4], f[r * 4 + 1], f[r * 4 + 2]]);
    const n = [0, 1, 2].map((r) => [f[12 + r * 4], f[12 + r * 4 + 1], f[12 + r * 4 + 2]]);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < 3; k++) sum += n[r][k] * a[k][c];
        expect(Math.abs(sum - (r === c ? 1 : 0))).toBeLessThan(1e-4);
      }
    }
    const transposeDiffers = [0, 1, 2].some((r) =>
      [0, 1, 2].some((c) => Math.abs(n[r][c] - a[c][r]) > 0.1));
    expect(transposeDiffers).toBe(true);
  });

  it('多模型：chunkParams 的 info.base 跨模型累加；每模型每块各一次投影', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.collection.add(makeStubModel(50, 3) as unknown as SplatModel);
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.computePasses[0].dispatches.filter((d) => d.pipeline === 'project')).toHaveLength(2);
    const offsets = h.computePasses[0].boundGroups.filter((b) => b.index === 3).map((b) => b.offsets);
    expect(offsets).toEqual([[0, 0, 0], [0, 0, SPLAT_CHUNK_PARAM_BYTES]]);
    const second = writeAt(h, 'Splat.chunkParams', SPLAT_CHUNK_PARAM_BYTES);
    const info = new Uint32Array(second.buffer, second.byteOffset, 32).slice(28, 32);
    expect(Array.from(info)).toEqual([100, 50, 3, 0]); // base 跨模型累加 + shDegree ≠ 0
    expect(new Uint32Array(writeAt(h, 'Splat.frameParams', 0).buffer)[13]).toBe(150);
  });

  it('静态相机短路：相机与模型集不变 → 第二帧零 compute 派发，但仍重画且照写参数', () => {
    const h = encoded();
    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h)).toHaveLength(0);
    expect(h.renderPasses).toHaveLength(1);
    expect(h.renderPasses[0].draws).toHaveLength(1);
    // 短路只跳过 compute：帧参数与分块参数仍然每帧重写
    expect(h.writeCalls.some((c) => c.label === 'Splat.frameParams' && c.offset === 0)).toBe(true);
    expect(h.writeCalls.some((c) => c.label === 'Splat.chunkParams' && c.offset === 0)).toBe(true);
  });

  it('相机或模型集变了 → 重新投影', () => {
    const h = encoded();
    // Task 16 会在 project 与 write_draw_args 之间插入排序派发（数量会变多），
    // 这里只钉「首 project、末 write_draw_args」与「变化前后派发数相同」。
    const shape = () => {
      const list = dispatchList(h);
      return [list[0].pipeline, list[list.length - 1].pipeline];
    };
    const n = dispatchList(h).length;
    expect(n).toBeGreaterThan(0);
    expect(shape()).toEqual(['project', 'write_draw_args']);

    h.resetRecords();
    h.camera.position.x = 0.25;
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h)).toHaveLength(n);
    expect(shape()).toEqual(['project', 'write_draw_args']);

    h.resetRecords();
    const splatModel = h.collection.list[0];
    splatModel.show = false;
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h)).toHaveLength(0); // 零可见模型：不动 encoder
    h.resetRecords();
    splatModel.show = true; // 版本递增 → 必须重投影
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h)).toHaveLength(n);
  });

  it('TAA 抖动改变 viewRotProj → 重新投影；同抖动复用', () => {
    const h = encoded();
    const n = dispatchList(h).length;
    h.resetRecords();
    h.pass.setCameraJitter({ x: 0.25, y: 0, viewportWidth: 1000, viewportHeight: 1000 });
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h)).toHaveLength(n);
    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h)).toHaveLength(0);
  });

  it('线性输出判据：线性域目标 + 色调映射 → flags.x = 1；无色调映射 / LDR → 0', () => {
    const h = makeSplatHarness({ preferredFormat: 'bgra8unorm' });
    h.collection.add(model(100));
    h.pass.updateCamera(h.camera);
    const flags = () => new Uint32Array(writeAt(h, 'Splat.frameParams', 0).buffer)[12];
    h.pass.setTargetFormat('rgba16float');
    h.pass.setToneMapped(true);
    h.pass.execute(h.encoder, h.target, 0);
    expect(flags()).toBe(1);
    h.pass.setToneMapped(false);
    h.pass.execute(h.encoder, h.target, 0);
    expect(flags()).toBe(0);
    h.pass.setTargetFormat('bgra8unorm');
    h.pass.setToneMapped(true);
    h.pass.execute(h.encoder, h.target, 0);
    expect(flags()).toBe(0);
    // 非 sRGB 的 8 位 LDR（rgba8unorm）即使 ≠ preferredFormat 也不是线性域（isLinearColorTarget）
    h.pass.setTargetFormat('rgba8unorm');
    h.pass.setToneMapped(true);
    h.pass.execute(h.encoder, h.target, 0);
    expect(flags()).toBe(0);
  });

  it('绘制管线按「格式 × 线性」缓存：同键复用、换键新建', () => {
    const h = makeSplatHarness({ preferredFormat: 'bgra8unorm' });
    h.collection.add(model(100));
    h.pass.updateCamera(h.camera);
    expect(drawPipelines(h)).toHaveLength(0);
    h.pass.execute(h.encoder, h.target, 0); // bgra8unorm:0
    expect(drawPipelines(h)).toHaveLength(1);
    h.pass.setTargetFormat('rgba16float');
    h.pass.setToneMapped(true);
    h.pass.execute(h.encoder, h.target, 0); // rgba16float:1
    expect(drawPipelines(h)).toHaveLength(2);
    h.pass.setTargetFormat('bgra8unorm');
    h.pass.setToneMapped(false);
    h.pass.execute(h.encoder, h.target, 0); // 回到 bgra8unorm:0 —— 复用，不新建
    expect(drawPipelines(h)).toHaveLength(2);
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

  it('三趟排序的 binding 0–3 实际缓冲轮换：cKeys/cValues ↔ sortedKeys/order', () => {
    const h = prepared();
    const chain = ['Splat.BG.G2.radix0', 'Splat.BG.G2.radix8', 'Splat.BG.G2.radix16'].map((label) => {
      const bg = h.bindGroups.find((b) => b.label === label)!;
      return [0, 1, 2, 3].map((binding) => bufferLabel(bg.entries.find((e) => e.binding === binding)!));
    });
    expect(chain).toEqual([
      ['Splat.cKeys', 'Splat.cValues', 'Splat.sortedKeys', 'Splat.order'],
      ['Splat.sortedKeys', 'Splat.order', 'Splat.cKeys', 'Splat.cValues'],
      ['Splat.cKeys', 'Splat.cValues', 'Splat.sortedKeys', 'Splat.order'],
    ]);
  });

  it('投影组 3 的三个绑定都带动态偏移（statics / sh / chunk uniform，步长 256 B）', () => {
    const h = prepared();
    const g3 = h.bindGroupLayouts.find((b) => b.label === 'Splat.BG.G3.chunk')!;
    expect(g3.entries.map((e) => e.binding)).toEqual([0, 1, 2]);
    expect(g3.entries.map((e) => e.buffer?.hasDynamicOffset)).toEqual([true, true, true]);
  });
});

describe('SplatPass 压缩与基数排序编码（Task 16）', () => {
  function encodedWith(count: number): SplatHarness {
    const h = makeSplatHarness();
    h.collection.add(model(count));
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    return h;
  }

  it('排序编码次序固定：投影 → 压缩 3 → 写派发尺寸 → 三趟 → 写绘制尺寸；只有直方图与散射间接派发', () => {
    const h = encodedWith(5000); // 容量 6144 = 3 × 2048
    const ds = dispatchList(h).map((d) => `${d.pipeline}:${d.kind === 'indirect' ? 'I' : d.x}`);
    expect(ds).toEqual([
      'project:20', // ceil(5000 / 256)：O1 按块内实际数派发
      'compact_counts:3', 'compact_scan:1', 'compact_scatter:3', 'write_dispatch_args:1',
      'radix_histogram:I', 'radix_block_scan:256', 'radix_scatter:I',
      'radix_histogram:I', 'radix_block_scan:256', 'radix_scatter:I',
      'radix_histogram:I', 'radix_block_scan:256', 'radix_scatter:I',
      'write_draw_args:1',
    ]);
    // 间接派发的目标缓冲只能是 dispatchArgs（R34：它不绑进直方图 / 散射的绑定组）
    const indirect = dispatchList(h).filter((d) => d.kind === 'indirect');
    expect(indirect.map((d) => d.pipeline)).toEqual([
      'radix_histogram', 'radix_scatter', 'radix_histogram', 'radix_scatter',
      'radix_histogram', 'radix_scatter',
    ]);
    expect(indirect.every((d) => d.buffer === h.bufferByLabel('Splat.dispatchArgs'))).toBe(true);
  });

  it('压缩按 ceil(N / 2048) 定尺寸：N = 100 时压缩三派发都是 1 个工作组', () => {
    const h = encodedWith(100);
    const compact = dispatchList(h)
      .filter((d) => d.pipeline.startsWith('compact_') || d.pipeline === 'write_dispatch_args');
    expect(compact.map((d) => [d.pipeline, d.kind, d.x])).toEqual([
      ['compact_counts', 'direct', 1],
      ['compact_scan', 'direct', 1],
      ['compact_scatter', 'direct', 1],
      ['write_dispatch_args', 'direct', 1],
    ]);
  });

  it('三趟的组 2 绑定组依次带 passShift0 / 8 / 16；压缩那一步 dst 是 cKeys / cValues', () => {
    const h = encodedWith(100);
    // 组 2 的绑定次序：投影（空组）→ 压缩（一次复用）→ 写派发尺寸 → 三趟各（直方图 / 块间扫描 / 散射）→ 写绘制尺寸
    const g2 = h.computePasses[0].boundGroups
      .filter((b) => b.index === 2)
      .map((b) => (b.group as { label?: string }).label);
    expect(g2).toEqual([
      'Splat.BG.Empty',
      'Splat.BG.G2.compact',
      'Splat.BG.G2.args',
      'Splat.BG.G2.radix0', 'Splat.BG.G2.blockScan', 'Splat.BG.G2.radix0',
      'Splat.BG.G2.radix8', 'Splat.BG.G2.blockScan', 'Splat.BG.G2.radix8',
      'Splat.BG.G2.radix16', 'Splat.BG.G2.blockScan', 'Splat.BG.G2.radix16',
      'Splat.BG.G2.args',
    ]);
    const bindingLabel = (bgLabel: string, binding: number): string | undefined => {
      const bg = h.bindGroups.find((b) => b.label === bgLabel)!;
      return bufferLabel(bg.entries.find((e) => e.binding === binding)!);
    };
    expect(['radix0', 'radix8', 'radix16'].map((s) => bindingLabel(`Splat.BG.G2.${s}`, 7)))
      .toEqual(['Splat.passShift0', 'Splat.passShift8', 'Splat.passShift16']);
    expect([2, 3].map((binding) => bindingLabel('Splat.BG.G2.compact', binding)))
      .toEqual(['Splat.cKeys', 'Splat.cValues']);
    // 第 1 / 3 趟 dst = sortedKeys / order；第 2 趟 dst 回到 cKeys / cValues（与表一致）
    expect([2, 3].map((b) => bindingLabel('Splat.BG.G2.radix0', b)))
      .toEqual(['Splat.sortedKeys', 'Splat.order']);
    expect([2, 3].map((b) => bindingLabel('Splat.BG.G2.radix8', b)))
      .toEqual(['Splat.cKeys', 'Splat.cValues']);
    expect([2, 3].map((b) => bindingLabel('Splat.BG.G2.radix16', b)))
      .toEqual(['Splat.sortedKeys', 'Splat.order']);
  });

  it('dispatchArgs 只被参数组绑定；静态短路帧整段 compute（含排序）跳过', () => {
    const h = encodedWith(5000);
    const owners = h.bindGroups
      .filter((bg) => (bg.label ?? '').startsWith('Splat.BG.G2')
        && bg.entries.some((e) => bufferLabel(e) === 'Splat.dispatchArgs'))
      .map((bg) => bg.label);
    expect(owners).toEqual(['Splat.BG.G2.args']);

    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0); // 相机与集合不变 → 投影 / 压缩 / 排序全部不派发
    expect(dispatchList(h)).toHaveLength(0);
    expect(h.renderPasses).toHaveLength(1);
    expect(h.renderPasses[0].draws).toHaveLength(1);
  });
});

describe('SplatPass O1/O2/O4 与分块层挂点（perf-splat-lod）', () => {
  /** 第 n 次绑到组 3 的绑定组对象（按 compute pass 内 setBindGroup 记录顺序）。 */
  function g3Groups(h: SplatHarness): unknown[] {
    return h.computePasses.flatMap((p) =>
      p.boundGroups.filter((b) => b.index === 3).map((b) => b.group));
  }

  /** 同名标签最近一次创建的缓冲字节数（重建后看新缓冲，不看已销毁的旧缓冲）。 */
  function lastSizeOf(h: SplatHarness, label: string): number | undefined {
    const list = h.buffers.filter((b) => b.label === label);
    return list[list.length - 1]?.size;
  }

  it('O1：投影派发按 ceil(count / 256)；同一模型多块各按块内数派发（含不满一组与满 1024 组）', () => {
    const h = makeSplatHarness();
    // 300 → 1 块，ceil(300/256) = 2；600 → 1 块，ceil(600/256) = 3
    h.collection.add(model(300));
    h.collection.add(model(600));
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    const project = dispatchList(h).filter((d) => d.pipeline === 'project');
    expect(project.map((d) => [d.kind, d.x])).toEqual([['direct', 2], ['direct', 3]]);

    // SPLAT_CHUNK + 1 → 块 0（262144 个）= 1024 组，块 1（1 个）= 1 组
    const h2 = makeSplatHarness();
    h2.collection.add(model(SPLAT_CHUNK + 1));
    h2.pass.updateCamera(h2.camera);
    h2.pass.execute(h2.encoder, h2.target, 0);
    expect(dispatchList(h2).filter((d) => d.pipeline === 'project').map((d) => d.x))
      .toEqual([1024, 1]);
  });

  it('O2：同一分块的组 3 绑定组跨帧复用（相机变化重算也不新建）；容量重建后换新且指向新 chunkParams', () => {
    const h = makeSplatHarness();
    h.collection.add(model(100));
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    const first = g3Groups(h);
    expect(first).toHaveLength(1);
    const firstGroup = first[0] as { entries: readonly GPUBindGroupEntry[] };
    const firstChunkParams = h.bufferByLabel('Splat.chunkParams');
    expect((firstGroup.entries[2].resource as { buffer: unknown }).buffer).toBe(firstChunkParams);
    const bgCountAfterFirst = h.bindGroups.length;

    // 第二帧：相机移动强制重算 → 同一块复用同一个绑定组对象，不新建
    h.resetRecords();
    h.camera.position.x = 0.001;
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h).filter((d) => d.pipeline === 'project')).toHaveLength(1);
    expect(g3Groups(h)[0]).toBe(first[0]);
    expect(h.bindGroups.length).toBe(bgCountAfterFirst);

    // 容量增长（+5000 个 → 6144）：缓冲整体重建，绑定组缓存作废；新组 3 不指向已销毁的旧 chunkParams
    h.resetRecords();
    h.collection.add(model(5000));
    h.pass.execute(h.encoder, h.target, 0);
    const after = g3Groups(h);
    expect(after).toHaveLength(2);
    expect(after[0]).not.toBe(first[0]);
    expect((firstGroup.entries[2].resource as { buffer: { destroyed?: boolean } }).buffer.destroyed).toBe(true);
    const newChunkParams = h.bufferByLabel('Splat.chunkParams');
    expect(newChunkParams).not.toBe(firstChunkParams);
    for (const group of after) {
      const entries = (group as { entries: readonly GPUBindGroupEntry[] }).entries;
      expect(entries[2].resource).toMatchObject({ buffer: newChunkParams, offset: 0, size: 128 });
    }

    // 重建后再次跨帧复用（新缓存生效）
    h.resetRecords();
    h.camera.position.x = 0.002;
    h.pass.execute(h.encoder, h.target, 0);
    const again = g3Groups(h);
    expect(again[0]).toBe(after[0]);
    expect(again[1]).toBe(after[1]);
  });

  it('O4：缺省关闭——即使稳定多帧低占用也不缩容；opt-in 后连续 stableFrames 帧才缩并重建', () => {
    const h = makeSplatHarness();
    const big = model(5000);
    h.collection.add(big);
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats().capacity).toBe(6144);
    h.collection.remove(big);
    h.collection.add(model(100)); // 需要 2048 ≤ 6144 × 0.5

    // 缺省关闭：10 帧后仍不缩
    for (let i = 0; i < 10; i++) h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats().capacity).toBe(6144);

    // opt-in（但只设 enabled:false 也不行）
    h.pass.setCapacityReclaim({ enabled: false, stableFrames: 1, shrinkRatio: 0.9 });
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats().capacity).toBe(6144);
  });

  it('O4 opt-in：连续 stableFrames 帧低占用 → 缩到当前需求、重建缓冲/绑定组、当帧重算', () => {
    const h = makeSplatHarness();
    const big = model(5000);
    h.collection.add(big);
    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    const oldWords = h.bufferByLabel('Splat.words')!;
    const oldChunkParams = h.bufferByLabel('Splat.chunkParams')!;
    expect(h.pass.debugStats().capacity).toBe(6144);

    h.collection.remove(big);
    h.collection.add(model(100));
    h.pass.setCapacityReclaim({ enabled: true, stableFrames: 3, shrinkRatio: 0.5 });

    // 第 1 帧（集合变了 → 重算）：低占用计数 1/3，容量不变
    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats().capacity).toBe(6144);
    expect(dispatchList(h).length).toBeGreaterThan(0);
    // 第 2 帧（静态短路）：计数 2/3，仍不缩、零 compute
    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats().capacity).toBe(6144);
    expect(dispatchList(h)).toHaveLength(0);
    // 第 3 帧：缩到 2048，整组重建（旧缓冲销毁），容量变化使指纹失效 → 当帧重算
    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats()).toEqual({ visibleModels: 1, visibleSplats: 100, capacity: 2048 });
    expect(lastSizeOf(h, 'Splat.words')).toBe(2048 * 16);
    expect(oldWords.destroyed).toBe(true);
    expect(oldChunkParams.destroyed).toBe(true);
    expect(h.bufferByLabel('Splat.words')).not.toBe(oldWords);
    expect(dispatchList(h).filter((d) => d.pipeline === 'project')).toHaveLength(1);
    expect(h.renderPasses).toHaveLength(1);
    // 新 chunk 绑定组指向新 chunkParams
    const group = g3Groups(h)[0] as { entries: readonly GPUBindGroupEntry[] };
    expect((group.entries[2].resource as { buffer: unknown }).buffer).toBe(h.bufferByLabel('Splat.chunkParams'));

    // 之后不再缩（2048 不大于 2048 × 0.5）
    h.resetRecords();
    for (let i = 0; i < 5; i++) h.pass.execute(h.encoder, h.target, 0);
    expect(h.pass.debugStats().capacity).toBe(2048);
    expect(lastSizeOf(h, 'Splat.words')).toBe(2048 * 16);
  });

  it('O4 setCapacityReclaim 非法参数直接抛错', () => {
    const h = makeSplatHarness();
    expect(() => h.pass.setCapacityReclaim({ enabled: true, stableFrames: 0 })).toThrow(/stableFrames/);
    expect(() => h.pass.setCapacityReclaim({ enabled: true, stableFrames: 1.5 })).toThrow(/stableFrames/);
    expect(() => h.pass.setCapacityReclaim({ enabled: true, shrinkRatio: 0 })).toThrow(/shrinkRatio/);
    expect(() => h.pass.setCapacityReclaim({ enabled: true, shrinkRatio: 1 })).toThrow(/shrinkRatio/);
    expect(() => h.pass.setCapacityReclaim({ enabled: true, shrinkRatio: Number.NaN })).toThrow(/shrinkRatio/);
  });

  it('挂点：collection.update 在 visible() 之前被调用（首帧 0 可见也能被层选出块）；无相机不调', () => {
    const h = makeSplatHarness();
    const tile = makeStubModel(100, 0);
    const seenWhileUpdating: number[] = [];
    const viewports: Array<{ width: number; height: number }> = [];
    h.collection.addLayer({
      update(_camera, viewport) {
        seenWhileUpdating.push(h.collection.visible().length);
        viewports.push(viewport);
        // 模拟流式块就绪：在 update 内加入集合，本帧就应可见
        if (h.collection.list.length === 0) h.collection.add(tile as unknown as SplatModel);
      },
    });
    // 尚未 updateCamera：execute 只做资源准备，不调层
    h.pass.execute(h.encoder, h.target, 0);
    expect(seenWhileUpdating).toEqual([]);
    expect(h.calls).toEqual([]);

    h.pass.updateCamera(h.camera);
    h.pass.execute(h.encoder, h.target, 0);
    expect(seenWhileUpdating).toEqual([0]); // 选块时集合还空 → 层已先被调用
    expect(viewports).toEqual([{ width: 1000, height: 1000 }]);
    expect(h.computePasses).toHaveLength(1); // 首帧即画出来
    expect(h.renderPasses).toHaveLength(1);
    expect(h.collection.visible()).toEqual([tile]);
  });

  it('静态短路在分块层挂接时仍生效：相机静止 + 块集不变 → 零 compute；层翻 show → 重算', () => {
    const h = makeSplatHarness();
    const tile = makeStubModel(100, 0);
    h.collection.add(tile as unknown as SplatModel);
    h.pass.updateCamera(h.camera);
    let updates = 0;
    let flips = 0;
    h.collection.addLayer({
      update() {
        updates++;
        if (flips > 0) { flips--; tile.show = !tile.show; }
      },
    });
    h.pass.execute(h.encoder, h.target, 0);
    expect(dispatchList(h).length).toBeGreaterThan(0);

    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(updates).toBe(2); // 层每帧都被调
    expect(dispatchList(h)).toHaveLength(0); // 块集不变 → 短路
    expect(h.renderPasses).toHaveLength(1);

    // 层翻转块 show（模拟选块变化）→ 版本递增 → 必须重算
    flips = 1;
    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(tile.show).toBe(false);
    expect(dispatchList(h)).toHaveLength(0); // 翻成不可见 → 零可见早退
    expect(h.renderPasses).toHaveLength(0);

    flips = 1;
    h.resetRecords();
    h.pass.execute(h.encoder, h.target, 0);
    expect(tile.show).toBe(true);
    expect(dispatchList(h).filter((d) => d.pipeline === 'project')).toHaveLength(1);
    expect(h.renderPasses).toHaveLength(1);
  });

  it('collection.destroy 级联销毁分块层；layers 同步清空', () => {
    const h = makeSplatHarness();
    let destroyed = 0;
    h.collection.addLayer({ update() { /* noop */ }, destroy() { destroyed++; } });
    expect(h.collection.layers).toHaveLength(1);
    h.collection.destroy();
    expect(destroyed).toBe(1);
    expect(h.collection.layers).toEqual([]);
    expect(h.collection.list).toEqual([]);
  });
});

