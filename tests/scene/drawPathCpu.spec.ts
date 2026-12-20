import { afterEach, describe, expect, it, vi } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { Transforms } from '../../src/math/Transforms';
import { Primitive } from '../../src/scene/Primitive';
import type { PrimitiveOptions, TerrainPipelines } from '../../src/scene/Primitive';
import { Globe } from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { ecefFromLonLatHeight, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';
import type { TerrainLayer } from '../../src/terrain/TerrainLayer';
import type { Context } from '../../src/renderer/Context';

/**
 * drawPathCpu.spec.ts – 第四波 D：地形 / 图元绘制热路径 CPU 优化回归。
 *
 * 覆盖三件事：
 *   A. `Primitive._updateModelUBO` 输入版早退（P5a）：输入未变 → 不重打包（法线矩阵拷贝 /
 *      48 槽位打包比对全跳过）、不 writeBuffer；任一输入变一位 → 重传且字节与旧算法
 *      逐位相同；「输入变了但输出比特恰同」的免上传分支也记录输入快照（下帧直接早退）。
 *      红-proof：去掉输入早退，稳态 drawOpaque 会重算法线矩阵 scratch / 重走打包的 Math.fround
 *      （矩阵 RTC 稳态 fround 次数从 6 变 ≥12；origin RTC 不再为 0）→ 断言必红。
 *      注：`Matrix4.exactTranslation` getter 自己每读一次做 3 次 Math.fround 校验旁车自洽，
 *      所以矩阵 RTC 稳态仍有「每帧 3 次」getter 校验开销，测试按此精确计数。
 *   B. `Primitive.drawOpaque` 组 0 复用（P5b）：缺省两参调用仍每次绑组 0（老调用回归）；
 *      `Globe.drawTiles` 下同一管线段只绑一次组 0、`setPipeline` 切换后保守重绑、drape 组 2
 *      顺序不变；早退图元不虚报「组 0 已绑」。
 *   C. `Globe` 顺序缓存 / 稳态守卫按 Map 版本自校验（P3）：稳态零 `map.get`、集合不变
 *      复用同一排序数组；绕过 sync 直接注入 / 同 key 换对象同样自愈。
 *      红-proof：去掉版本核对，稳态 `map.get` 调用数 > 0、同 key 换对象仍画旧图元。
 *
 * 搭台照 tests/scene/modelUboDirtyCheck.spec.ts 与 globeFastPath.spec.ts。
 */

// node 环境无 WebGPU 全局（Primitive 构造只读 usage 位标志；先例 modelRtcPrecision.spec）。
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { VERTEX: 1, INDEX: 2, UNIFORM: 4, COPY_DST: 8, COPY_SRC: 16 };
g.GPUTextureUsage ??= { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };

const EARTH = Cartesian3.EARTH_RADIUS;
const PIPELINE = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;
const CAMERA_BG = { label: 'cam' } as unknown as GPUBindGroup;

// ── A：记录型桩（照 modelUboDirtyCheck.spec.ts）───────────────────────────────

interface RecordedWrite { data: Float32Array<ArrayBuffer>; count: number }
type Writes = Map<object, RecordedWrite>;

function recordingContext(): { context: Context; writes: Writes } {
  const writes: Writes = new Map();
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', destroy: () => undefined }),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createBindGroup: (d: GPUBindGroupDescriptor) => ({ label: d.label ?? '' }),
    queue: { writeTexture: () => undefined },
  };
  const context = {
    device,
    writeBuffer: (buffer: object, _offset: number, data: Float32Array | Uint32Array) => {
      const previous = writes.get(buffer);
      writes.set(buffer, {
        data: data.slice() as Float32Array<ArrayBuffer>,
        count: (previous?.count ?? 0) + 1,
      });
    },
    createSampler: () => ({}),
  } as unknown as Context;
  return { context, writes };
}

interface PassRec { bindGroups: string[]; draws: number[] }
function makePass(): { pass: GPURenderPassEncoder; rec: PassRec } {
  const rec: PassRec = { bindGroups: [], draws: [] };
  const pass = {
    setBindGroup: (index: number, bindGroup: { label?: string }) => { rec.bindGroups.push(`${index}:${bindGroup.label ?? ''}`); },
    setVertexBuffer: () => undefined,
    setIndexBuffer: () => undefined,
    drawIndexed: (count: number) => { rec.draws.push(count); },
  } as unknown as GPURenderPassEncoder;
  return { pass, rec };
}

interface PrimitiveInternals {
  _modelUniformBuffer: object;
  _origin: [number, number, number] | null;
  _transSplit: boolean;
  _groundDepthBias: boolean;
  _updateModelUBO(): void;
}
const internals = (prim: Primitive): PrimitiveInternals => prim as unknown as PrimitiveInternals;

/** 图元模型 UBO 的最终写入载荷与次数（没记到就抛：测试写错）。 */
function modelWrite(prim: Primitive, writes: Writes): RecordedWrite {
  const write = writes.get(internals(prim)._modelUniformBuffer);
  if (!write) throw new Error('Primitive 没有写模型 UBO（桩 Context 没记到 writeBuffer）');
  return write;
}
const writeCount = (prim: Primitive, writes: Writes): number => modelWrite(prim, writes).count;
/** 48 × f32 的 32 位比特模式——「逐位相同」用（+0 / −0、NaN 载荷都区分）。 */
const bitsOf = (data: Float32Array<ArrayBuffer>): number[] => Array.from(new Uint32Array(data.buffer));

/** 改动前 `Primitive._updateModelUBO` 的逐字抄本（打包基准，不调用被测方法；照 modelUboDirtyCheck.spec）。 */
function legacyModelUbo(prim: Primitive): Float32Array<ArrayBuffer> {
  const { modelMatrix, _origin: o, _transSplit, _groundDepthBias } = internals(prim);
  const m = modelMatrix.values;
  const nm = new Float32Array(16);
  nm[0] = m[0]; nm[1] = m[1]; nm[2] = m[2]; nm[3] = 0;
  nm[4] = m[4]; nm[5] = m[5]; nm[6] = m[6]; nm[7] = 0;
  nm[8] = m[8]; nm[9] = m[9]; nm[10] = m[10]; nm[11] = 0;
  nm[12] = 0; nm[13] = 0; nm[14] = 0; nm[15] = 1;
  const data = new Float32Array(48);
  data.set(m, 0);
  data.set(nm, 16);
  if (o) {
    data[32] = Math.fround(o[0]); data[33] = Math.fround(o[1]); data[34] = Math.fround(o[2]);
    data[35] = 1.0;
    data[36] = o[0] - Math.fround(o[0]); data[37] = o[1] - Math.fround(o[1]); data[38] = o[2] - Math.fround(o[2]);
  } else if (_transSplit) {
    const exact = modelMatrix.exactTranslation;
    const tx = exact ? exact[0] : m[12];
    const ty = exact ? exact[1] : m[13];
    const tz = exact ? exact[2] : m[14];
    const ftx = Math.fround(tx), fty = Math.fround(ty), ftz = Math.fround(tz);
    data[32] = ftx; data[33] = fty; data[34] = ftz; data[35] = 2.0;
    data[36] = tx - ftx; data[37] = ty - fty; data[38] = tz - ftz;
  }
  data[39] = _groundDepthBias ? 1 : 0;
  return data;
}

const TRIANGLE = {
  vertices: new Float32Array([
    0, 0, 0, 0, 0, 1, 0, 0,
    2, 0, 0, 0, 0, 1, 1, 0,
    0, 1, 0, 0, 0, 1, 0, 1,
  ]),
  indices: new Uint32Array([0, 1, 2]),
};
const GROUND = Cartesian3.fromDegrees(116.4, 39.9, 0);
const GROUND_NORMALIZED: [number, number, number] = [GROUND.x / EARTH, GROUND.y / EARTH, GROUND.z / EARTH];

interface Mode {
  name: string;
  options: Pick<PrimitiveOptions, 'origin' | 'transSplit'>;
  flag: number;
  place?: () => Matrix4;
}
const MODES: Mode[] = [
  { name: '无 RTC（flag=0）', options: {}, flag: 0 },
  {
    name: 'origin RTC（flag=1）',
    options: { origin: [GROUND_NORMALIZED[0], GROUND_NORMALIZED[1], GROUND_NORMALIZED[2]] },
    flag: 1,
  },
  { name: '矩阵 RTC（flag=2）', options: { transSplit: true }, flag: 2, place: () => Transforms.eastNorthUpToFixedFrame(GROUND) },
];

function build(mode: Mode) {
  const { context, writes } = recordingContext();
  const origin = mode.options.origin ? ([...mode.options.origin] as [number, number, number]) : undefined;
  const prim = new Primitive(context, { ...TRIANGLE, ...mode.options, ...(origin ? { origin } : {}) });
  prim.buildOpaqueBindGroup(PIPELINE);
  const { pass, rec } = makePass();
  return { prim, writes, pass, rec };
}
function place(mode: Mode, prim: Primitive): void {
  if (mode.place) prim.modelMatrix = mode.place();
}

interface PrimitiveInternals2 {
  _normalMatrixScratch: Float32Array;
}

// ── A：`_updateModelUBO` 输入版早退（P5a）──────────────────────────────────────

describe('A. Primitive._updateModelUBO 输入版早退（P5a）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each(MODES)('$name：稳态不重打包（法线矩阵 scratch 未被重写、fround 零调用）、不重传；每步字节与旧算法逐位相同', (mode) => {
    const { prim, writes, pass } = build(mode);
    expect(writeCount(prim, writes)).toBe(1);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));

    place(mode, prim);
    prim.drawOpaque(pass, CAMERA_BG);
    const afterPlace = mode.place ? 2 : 1;
    expect(writeCount(prim, writes)).toBe(afterPlace);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));

    // 稳态：输入一位未变 → 早退，连打包 scratch 都不碰（红-proof：去掉早退，nm[3] 会被写回 0）
    const nm = (internals(prim) as unknown as PrimitiveInternals2)._normalMatrixScratch;
    const fround = vi.spyOn(Math, 'fround');
    nm[3] = 99;
    prim.drawOpaque(pass, CAMERA_BG);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes), '稳态不重传').toBe(afterPlace);
    expect(nm[3], '稳态不重算法线矩阵 scratch').toBe(99);
    nm[3] = 0;
    // flag=2：Matrix4.exactTranslation getter 自己会做 3 次 Math.fround 校验旁车自洽（每帧 3 次），
    // 稳态早退最多付这 6 次（两帧），不付打包分支的另 3 次/帧（若打包跑了：两帧 ≥12 次 → 本断言红）。
    // 用上界而非精确值：日后优化 getter（缓存校验等）在零行为变化下不应把本测试弄红。
    expect(fround.mock.calls.length, '稳态只付 getter 校验的 fround，不重打包').toBeLessThanOrEqual(mode.flag === 2 ? 6 : 0);
  });

  it.each(MODES)('$name：输入逐项变一位 → 恰多传一次、载荷 = 当前输入的旧算法打包', (mode) => {
    const { prim, writes, pass } = build(mode);
    place(mode, prim);
    prim.drawOpaque(pass, CAMERA_BG);
    const base = writeCount(prim, writes);
    expect(base).toBe(mode.place ? 2 : 1);

    // 1) 模型矩阵线性项（f32）
    prim.modelMatrix.values[5] *= 2;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(base + 1);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes), '同输入再画不新增').toBe(base + 1);

    // 2) 地表偏置开关
    prim.groundDepthBias = true;
    expect(writeCount(prim, writes)).toBe(base + 2);
    expect(modelWrite(prim, writes).data[39]).toBe(1);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));

    // 3) 分支特有输入：origin 原地改分量 / 矩阵 RTC 清旁车（values 不动）
    if (mode.flag === 1) {
      const origin = internals(prim)._origin;
      if (!origin) throw new Error('origin RTC 图元应有 _origin');
      origin[0] += 1 / EARTH;
      prim.drawOpaque(pass, CAMERA_BG);
      expect(writeCount(prim, writes)).toBe(base + 3);
      expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));
    } else if (mode.flag === 2) {
      prim.modelMatrix.setExactTranslation(null);
      prim.drawOpaque(pass, CAMERA_BG);
      expect(writeCount(prim, writes)).toBe(base + 3);
      expect(Array.from(modelWrite(prim, writes).data.slice(36, 39))).toEqual([0, 0, 0]);
      expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));
      prim.drawOpaque(pass, CAMERA_BG);
      expect(writeCount(prim, writes), '清旁车后稳态不再新增').toBe(base + 3);
    }
  });

  it('矩阵 RTC：旁车 f64 变了一丁点（fround 与 lo 的 f32 都相同的免上传分支）也记录输入快照 → 下帧早退', () => {
    const mode = MODES[2];
    const { prim, writes, pass } = build(mode);
    // 直接造一份旁车自洽（fround(t) === values[12..14]）的模型矩阵：平移 = 0.5 + 2e-8 等
    // → |lo| ≈ 2e-8，它的 f32 ULP ≈ 1.8e-15（半个 ≈ 8.9e-16）≫ f64 ULP(0.5) = 1.11e-16：
    // 旁车加 4e-16（几个 f64 ULP）时 fround 不变、lo 的 f32 也不变 → 48 槽位输出逐位相同。
    // Matrix4 构造参数按行主序给：(column3Row0, column3Row1, column3Row2) 是第 4 / 8 / 12 个入参
    prim.modelMatrix = new Matrix4(1, 0, 0, 0.5 + 2e-8, 0, 1, 0, 0.5 + 2e-8, 0, 0, 1, 0.5 + 3e-8, 0, 0, 0, 1);
    prim.drawOpaque(pass, CAMERA_BG);
    const base = writeCount(prim, writes);
    const exact = prim.modelMatrix.exactTranslation;
    if (!exact) throw new Error('矩阵 RTC 图元应带精确平移旁车');
    const fround = vi.spyOn(Math, 'fround');

    prim.modelMatrix.setExactTranslation([exact[0] + 4e-16, exact[1], exact[2]]);
    expect(prim.modelMatrix.exactTranslation?.[0], '旁车 f64 真变了且 getter 校验仍通过').not.toBe(exact[0]);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes), '输出比特相同 → 不重传').toBe(base);
    expect(fround, '输入变了 → 走了一次打包').toHaveBeenCalled();

    fround.mockClear();
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes), '免上传分支也记了输入快照 → 下帧不重传').toBe(base);
    // 下帧直接早退：最多只剩 getter 校验的 3 次 fround（打包会再多 3 次 = 6+）
    expect(fround.mock.calls.length, '免上传分支也记了输入快照 → 下帧直接早退').toBeLessThanOrEqual(3);
  });

  it('NaN / −0 位级稳定：各传一次，之后不再重打包/重传', () => {
    const { prim, writes, pass } = build(MODES[1]);
    const base = writeCount(prim, writes);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(base);

    prim.modelMatrix.values[5] = -0;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(base + 1);
    const negZeroBits = new Uint32Array(modelWrite(prim, writes).data.buffer);
    expect(negZeroBits[5]).toBe(0x80000000);
    expect(negZeroBits[16 + 5]).toBe(0x80000000);

    prim.modelMatrix.values[0] = Number.NaN;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(base + 2);

    const fround = vi.spyOn(Math, 'fround');
    prim.drawOpaque(pass, CAMERA_BG);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes), 'NaN 位姿不变 → 不重传').toBe(base + 2);
    expect(fround, '也不重打包').not.toHaveBeenCalled();
  });
});

// ── B：drawOpaque 组 0 复用（P5b）──────────────────────────────────────────────

/** Globe / Primitive 构造用 Proxy device 桩（照 globeFastPath.spec.ts；bind group 带 label）。 */
function stubGlobeContext(): Context {
  const device = new Proxy({}, {
    get: (_target, prop) => {
      if (typeof prop === 'symbol') return undefined;
      if (prop === 'queue') {
        return { writeBuffer: () => undefined, copyExternalImageToTexture: () => undefined, writeTexture: () => undefined };
      }
      if (prop === 'createTexture') {
        return (desc: GPUTextureDescriptor) => {
          const size = desc.size as GPUExtent3DDict;
          return { label: desc.label, width: size.width, height: size.height, mipLevelCount: 1, createView: () => ({}), destroy: () => undefined };
        };
      }
      if (prop === 'createBindGroup') {
        return (desc: GPUBindGroupDescriptor) => ({ label: desc.label ?? '' });
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return {
    device, drawingBufferHeight: 805, writeBuffer: () => undefined, createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

function recordingPass(): { calls: string[]; pass: GPURenderPassEncoder } {
  const calls: string[] = [];
  const pass = {
    setPipeline: (p: { label?: string }) => { calls.push(`pipeline:${p.label}`); },
    setBindGroup: (index: number, bg: { label?: string }) => { calls.push(`bind:${index}:${bg.label ?? ''}`); },
    setVertexBuffer: () => undefined,
    setIndexBuffer: () => undefined,
    drawIndexed: (n: number) => { calls.push(`draw:${n}`); },
  } as unknown as GPURenderPassEncoder;
  return { calls, pass };
}

interface GlobeDrawInternals {
  _terrainPrimitives: Map<string, unknown>;
  _tilePrimitives: Map<string, unknown>;
  _polarFills: { north: unknown[] | null; south: unknown[] | null };
}
const drawInternals = (globe: Globe): GlobeDrawInternals => globe as unknown as GlobeDrawInternals;

function makeEntryPrimitive(ctx: Context): Primitive {
  const prim = new Primitive(ctx, TRIANGLE);
  prim.buildOpaqueBindGroup(PIPELINE);
  return prim;
}

describe('B. drawOpaque 组 0 复用（P5b）', () => {
  it('缺省两参调用仍每次绑组 0（老调用回归）；cameraBound=true 跳过组 0；早退如实返回绑定状态', () => {
    const { prim, pass, rec } = build(MODES[0]);
    expect(prim.drawOpaque(pass, CAMERA_BG), '画了 → true').toBe(true);
    expect(rec.bindGroups).toEqual(['0:cam', '1:Primitive.OpaqueBG']);
    expect(prim.drawOpaque(pass, CAMERA_BG), '老调用（GBufferPass / PickPass）每次仍绑组 0').toBe(true);
    expect(rec.bindGroups).toEqual(['0:cam', '1:Primitive.OpaqueBG', '0:cam', '1:Primitive.OpaqueBG']);

    expect(prim.drawOpaque(pass, CAMERA_BG, true), '调用方已绑 → 仍 true').toBe(true);
    expect(rec.bindGroups.slice(-1)[0]).toBe('1:Primitive.OpaqueBG');
    expect(rec.bindGroups.filter((s) => s === '0:cam')).toHaveLength(2);
    expect(rec.draws).toEqual([3, 3, 3]);

    // 早退（show=false）：不绘制、不动绑定；返回调用前的绑定状态
    prim.show = false;
    expect(prim.drawOpaque(pass, CAMERA_BG, false), '未绑且早退 → false').toBe(false);
    expect(prim.drawOpaque(pass, CAMERA_BG, true), '已绑且早退 → true').toBe(true);
    expect(rec.bindGroups.filter((s) => s === '0:cam')).toHaveLength(2);
    expect(rec.draws).toHaveLength(3);
  });

  it('Globe.drawTiles：同一管线段组 0 只绑一次；setPipeline 切换后保守重绑；drape 组 2 顺序不变；影像/极地续用已绑组 0', () => {
    const ctx = stubGlobeContext();
    const globe = new Globe(ctx);
    globe.setOpaquePipeline(PIPELINE);
    globe.setTerrainPipelines({
      lit: { label: 'terrain-lit' },
      unlit: { label: 'terrain-unlit' },
      drapeBindGroupLayout: { label: 'drape-bgl' },
    } as unknown as TerrainPipelines);
    const gi = drawInternals(globe);
    const p1 = makeEntryPrimitive(ctx);
    const p2 = makeEntryPrimitive(ctx);
    const p3 = makeEntryPrimitive(ctx);
    const p4 = makeEntryPrimitive(ctx);
    const p5 = makeEntryPrimitive(ctx);
    gi._terrainPrimitives.set('5/25/12', { primitive: p1, texture: {} });
    gi._terrainPrimitives.set('5/26/12', { primitive: p2, texture: {}, drape: { bindGroup: { label: 'drape-a' }, slots: [] } });
    gi._terrainPrimitives.set('5/27/12', { primitive: p3, texture: {}, drape: { bindGroup: { label: 'drape-b' }, slots: [] } });
    gi._tilePrimitives.set('6/0/0', { primitive: p4, texture: {} });
    gi._polarFills.north = [{ primitive: p5, texture: {} }];

    const { calls, pass } = recordingPass();
    const surface = { label: 'surface' } as GPURenderPipeline;
    globe.drawTiles(pass, CAMERA_BG, surface);
    expect(calls).toEqual([
      // 无 drape 的地形（当前 surface 管线）：首次绑组 0
      'bind:0:cam', 'bind:1:Primitive.OpaqueBG', 'draw:3',
      // 切入地形管线：保守重绑组 0，然后两块 drape 共用该绑定（第二块不再绑组 0）
      'pipeline:terrain-lit', 'bind:2:drape-a', 'bind:0:cam', 'bind:1:Primitive.OpaqueBG', 'draw:3',
      'bind:2:drape-b', 'bind:1:Primitive.OpaqueBG', 'draw:3',
      // 恢复 surface 管线（重置绑定状态）
      'pipeline:surface',
      // 影像瓦片：重绑一次组 0
      'bind:0:cam', 'bind:1:Primitive.OpaqueBG', 'draw:3',
      // 极地填充：沿用影像段已绑的组 0
      'bind:1:Primitive.OpaqueBG', 'draw:3',
    ]);
    globe.destroy();
  });

  it('Globe.drawTiles：首条图元早退（show=false）不虚报组 0 已绑 → 下一条可见图元必须自己绑组 0', () => {
    const ctx = stubGlobeContext();
    const globe = new Globe(ctx);
    globe.setOpaquePipeline(PIPELINE);
    const gi = drawInternals(globe);
    const hidden = makeEntryPrimitive(ctx);
    hidden.show = false;
    const visible = makeEntryPrimitive(ctx);
    gi._terrainPrimitives.set('5/24/12', { primitive: hidden, texture: {} });
    gi._terrainPrimitives.set('5/25/12', { primitive: visible, texture: {} });

    const { calls, pass } = recordingPass();
    globe.drawTiles(pass, CAMERA_BG, { label: 'surface' } as GPURenderPipeline);
    expect(calls).toEqual(['bind:0:cam', 'bind:1:Primitive.OpaqueBG', 'draw:3']);
    globe.destroy();
  });
});

// ── C：Globe 顺序缓存 / 稳态守卫按 Map 版本自校验（P3）─────────────────────────

/** 最小 Primitive 替身：drawOpaque 往 pass 上记自己的标签（照 globeTerrainDrawOrder.spec）。 */
function mockPrim(label: string): Primitive {
  return {
    label,
    drawOpaque(pass: GPURenderPassEncoder) {
      (pass as unknown as { draw(l: string): void }).draw(label);
    },
  } as unknown as Primitive;
}
function labelPass(): { drawn: string[]; pass: GPURenderPassEncoder } {
  const drawn: string[] = [];
  const pass = { draw(label: string) { drawn.push(label); } } as unknown as GPURenderPassEncoder;
  return { drawn, pass };
}
interface EntryFace { primitive: Primitive; texture: object }
interface CacheInternals {
  _terrainPrimitives: Map<string, EntryFace>;
  _tilePrimitives: Map<string, EntryFace>;
  _terrainDrawOrder: Array<[string, EntryFace]> | null;
  _imageryDrawOrder: Array<[string, EntryFace]> | null;
}
const cacheInternals = (globe: Globe): CacheInternals => globe as unknown as CacheInternals;

describe('C1. 顺序缓存按 Map 版本自校验：稳态零 map.get、复用同一数组；绕过 sync 的注入自愈', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('地形 / 影像：稳态复用缓存且不 map.get；同 key 换对象（大小不变）与删增同大小都重排', () => {
    const globe = new Globe({ device: {} } as never);
    const gi = cacheInternals(globe);
    gi._terrainPrimitives.set('12/6698/2745', { primitive: mockPrim('T-a'), texture: {} });
    gi._terrainPrimitives.set('12/6695/2744#s', { primitive: mockPrim('T-b'), texture: {} });
    gi._tilePrimitives.set('18/2/0', { primitive: mockPrim('I-a'), texture: {} });

    const first = labelPass();
    globe.drawTiles(first.pass, {} as GPUBindGroup);
    expect(first.drawn).toEqual(['T-b', 'T-a', 'I-a']); // 地形 key 升序在前，影像在后
    const cachedTerrain = gi._terrainDrawOrder;
    const cachedImagery = gi._imageryDrawOrder;
    expect(cachedTerrain).not.toBeNull();
    expect(cachedImagery).not.toBeNull();

    // 稳态：集合没变 → 复用同一数组，零 map.get（红-proof：去掉版本核对，旧自校验每帧 map.get 2×N）
    const tGet = vi.spyOn(gi._terrainPrimitives, 'get');
    const second = labelPass();
    globe.drawTiles(second.pass, {} as GPUBindGroup);
    expect(second.drawn).toEqual(['T-b', 'T-a', 'I-a']);
    expect(gi._terrainDrawOrder, '地形顺序缓存原样复用').toBe(cachedTerrain);
    expect(gi._imageryDrawOrder, '影像顺序缓存原样复用').toBe(cachedImagery);
    expect(tGet, '稳态不逐 key map.get').not.toHaveBeenCalled();

    // 同 key 换条目（Map 大小不变）：版本变化 → 重排，画新图元
    gi._terrainPrimitives.set('12/6698/2745', { primitive: mockPrim('T-a2'), texture: {} });
    const third = labelPass();
    globe.drawTiles(third.pass, {} as GPUBindGroup);
    expect(third.drawn).toEqual(['T-b', 'T-a2', 'I-a']);
    expect(gi._terrainDrawOrder, '同 key 换对象 → 重排').not.toBe(cachedTerrain);

    // 影像同 key 换条目（大小仍不变）：只有版本能发现（红-proof：旧实现只比长度 → 仍画 I-a）
    const imageryBefore = gi._imageryDrawOrder;
    gi._tilePrimitives.set('18/2/0', { primitive: mockPrim('I-a2'), texture: {} });
    const fourth = labelPass();
    globe.drawTiles(fourth.pass, {} as GPUBindGroup);
    expect(fourth.drawn).toEqual(['T-b', 'T-a2', 'I-a2']);
    expect(gi._imageryDrawOrder, '影像同 key 换对象 → 重排').not.toBe(imageryBefore);

    // 删一块 + 加一块（大小回到原值）：版本变化 → 重排为新集合
    const terrainBefore = gi._terrainDrawOrder;
    gi._terrainPrimitives.delete('12/6698/2745');
    gi._terrainPrimitives.set('12/6696/2745', { primitive: mockPrim('T-a3'), texture: {} });
    expect(gi._terrainPrimitives.size).toBe(2);
    const fifth = labelPass();
    globe.drawTiles(fifth.pass, {} as GPUBindGroup);
    expect(fifth.drawn).toEqual(['T-b', 'T-a3', 'I-a2']);
    expect(gi._terrainDrawOrder, '删增同大小 → 重排').not.toBe(terrainBefore);
  });
  it('Globe.update 层循环：单个隐藏层仍 tick（预热根瓦片）；单个可见层只走 renderLayer 不重复 tick', () => {
    const globe = new Globe(stubGlobeContext());
    globe.setOpaquePipeline(PIPELINE);
    const updateHidden = vi.fn();
    const updateVisible = vi.fn();
    const layers = (globe.layers as unknown as { _layers: unknown[] })._layers;
    const hidden = { show: false, update: updateHidden, destroy: () => undefined };
    layers.push(hidden);
    const camera = new Camera();
    camera.setView({ destination: CAM });
    globe.update(camera);
    expect(updateHidden, '隐藏层照常 tick').toHaveBeenCalledTimes(1);

    // 单个可见层：renderLayer 就是它本身，循环不重复调它的 update（只经 layer.update 一次）
    const visible = {
      show: true,
      update: updateVisible,
      destroy: () => undefined,
      selectedTiles: [],
      provider: { maximumLevel: 18 },
    };
    layers[0] = visible;
    globe.update(camera);
    expect(updateVisible, '可见层只由 renderLayer 分支 update 一次').toHaveBeenCalledTimes(1);
    globe.destroy();
  });
});

// ── C2：真 TerrainLayer 稳态：快路径守卫 + 顺序缓存零 map.get ────────────────────

const CAM = { lon: 112, lat: 31, height: 300_000 };
const TERRAIN_Z = 7;

class FlatWebMercatorProvider implements TerrainProvider {
  readonly ready = true;
  readonly maximumLevel = TERRAIN_Z;
  readonly tilingScheme = 'webmercator' as const;

  async requestTileGeometry(z: number, x: number, y: number): Promise<TerrainMeshData | null> {
    return flatMesh(z, x, y);
  }

  getTileDataAvailable(z: number): boolean {
    return z <= TERRAIN_Z;
  }

  destroy(): void { /* 桩：无在途资源 */ }
}

function flatMesh(z: number, x: number, y: number, n = 5): TerrainMeshData {
  const b = webmercatorTileBounds(z, x, y);
  const positions = new Float32Array(n * n * 3);
  const tmp: [number, number, number] = [0, 0, 0];
  for (let iy = 0; iy < n; iy++) {
    for (let ix = 0; ix < n; ix++) {
      const lon = b.west + (ix / (n - 1)) * (b.east - b.west);
      const lat = b.south + (iy / (n - 1)) * (b.north - b.south);
      ecefFromLonLatHeight(lon, lat, 0, tmp);
      const i = (iy * n + ix) * 3;
      positions[i] = tmp[0];
      positions[i + 1] = tmp[1];
      positions[i + 2] = tmp[2];
    }
  }
  const indices = new Uint32Array((n - 1) * (n - 1) * 6);
  let o = 0;
  for (let iy = 0; iy < n - 1; iy++) {
    for (let ix = 0; ix < n - 1; ix++) {
      const r0 = iy * n;
      const r1 = (iy + 1) * n;
      indices[o++] = r0 + ix;
      indices[o++] = r1 + ix;
      indices[o++] = r0 + ix + 1;
      indices[o++] = r0 + ix + 1;
      indices[o++] = r1 + ix;
      indices[o++] = r1 + ix + 1;
    }
  }
  return { positions, indices, minHeight: 0, maxHeight: 0, center: [0, 0, 0] };
}

const tick = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

interface Rig {
  globe: Globe;
  g: CacheInternals;
  camera: Camera;
  terrain: TerrainLayer;
}

/** 单纹理路径：无影像层、未接入地形管线（兜底纹理）；照 globeFastPath.spec.ts makeSingleTextureRig。 */
function makeSingleTextureRig(): Rig {
  const globe = new Globe(stubGlobeContext());
  globe.setOpaquePipeline(PIPELINE);
  globe.setTerrainProvider(new FlatWebMercatorProvider());
  const terrain = globe.terrainLayer as TerrainLayer;
  const camera = new Camera();
  camera.setView({ destination: CAM });
  return { globe, g: cacheInternals(globe), camera, terrain };
}

/** 泵到稳态：地形条目非空、在途 0，contentVersion / 条目数 / 渲染集版本连续 stableFrames 帧不变。 */
async function settle(rig: Rig, stableFrames = 5): Promise<void> {
  let stable = 0;
  let previous = '';
  for (let i = 0; i < 300 && stable < stableFrames; i++) {
    rig.globe.update(rig.camera);
    await tick();
    const s = rig.terrain.stats;
    const sig = `${s.inFlightRequests}|${rig.globe.contentVersion}|${rig.g._terrainPrimitives.size}|${rig.terrain.renderSetVersion}`;
    if (rig.g._terrainPrimitives.size > 0 && s.inFlightRequests === 0 && sig === previous) stable++;
    else stable = 0;
    previous = sig;
  }
  expect(stable, `未进入稳态：${JSON.stringify(rig.terrain.stats)}`).toBeGreaterThanOrEqual(stableFrames);
  rig.globe.update(rig.camera);
  await tick();
  rig.globe.update(rig.camera);
}

describe('C2. 真 TerrainLayer 稳态：快路径守卫 + 顺序缓存零 map.get', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('稳态帧 update + drawTiles：不 getMesh、不 map.get、复用同一排序数组、contentVersion 不变；直接删条目后自愈', async () => {
    const rig = makeSingleTextureRig();
    await settle(rig);
    const keys = [...rig.g._terrainPrimitives.keys()];
    expect(keys.length, '300 km 机位下应有多块地形').toBeGreaterThan(1);
    rig.globe.update(rig.camera);
    const cached = rig.g._terrainDrawOrder;
    expect(cached).not.toBeNull();
    const contentBefore = rig.globe.contentVersion;

    const getMesh = vi.spyOn(rig.terrain, 'getMesh');
    const mapGet = vi.spyOn(rig.g._terrainPrimitives, 'get');
    const tolerant = new Proxy({}, {
      get: (_target, prop) => (typeof prop === 'symbol' ? undefined : () => undefined),
    }) as unknown as GPURenderPassEncoder;

    for (let frame = 0; frame < 3; frame++) {
      rig.globe.update(rig.camera);
      rig.globe.drawTiles(tolerant, CAMERA_BG);
    }
    expect(getMesh, '稳态快路径不逐块 getMesh').not.toHaveBeenCalled();
    // 红-proof：旧实现 `_canSkipTerrainSync` + `_sortedTerrain` 每帧逐 key map.get（3×N 次）
    expect(mapGet, '稳态守卫 / 顺序缓存不逐 key map.get').not.toHaveBeenCalled();
    expect(rig.g._terrainDrawOrder, '集合不变 → 复用同一排序数组').toBe(cached);
    expect(rig.globe.contentVersion, '内容版本不变').toBe(contentBefore);

    // 绕过 sync 直接删条目（Map API）：版本变化 → 下一帧必须走全量同步重建
    const key = keys[0] as string;
    rig.g._terrainPrimitives.delete(key);
    getMesh.mockClear();
    rig.globe.update(rig.camera);
    expect(getMesh, '条目被直接删 → 版本变化 → 全量同步').toHaveBeenCalled();
    expect(rig.g._terrainPrimitives.has(key), '条目被重新建回').toBe(true);
    rig.globe.destroy();
  });
});
