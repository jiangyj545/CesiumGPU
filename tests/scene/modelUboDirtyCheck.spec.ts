import { describe, expect, it } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { Transforms } from '../../src/math/Transforms';
import { Primitive } from '../../src/scene/Primitive';
import type { PrimitiveOptions } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';

/**
 * modelUboDirtyCheck.spec.ts – Primitive 模型 UBO（192 B）的脏检查（不碰 GPU）。
 *
 * 背景（2026-12-08）：`_updateModelUBO()` 每次调用都新分配两个数组并无条件
 * `writeBuffer`（192 B），调用点有四个（构造 / drawOpaque / drawShadow / drawTransparent /
 * groundDepthBias setter）。千级瓦片 = 每帧千次 writeBuffer + 2000 次数组分配，而位姿
 * 绝大多数帧不变。改法：打包进复用缓冲，与「上次已上传的 48 × f32」按 32 位比特比对，
 * 相同直接返回，不同才更新快照并上传；上传字节与旧算法逐位相同。
 *
 * 四件事（桩范式照 tests/scene/groundDepthBias.spec.ts 的 recordingContext）：
 *   ① 构造后模型 UBO 恰上传一次；位姿不变时反复 drawOpaque 不再 writeBuffer，但每次都
 *      真的 drawIndexed、绑定组照常下发（脏检查不影响绘制）；
 *   ② 输入变化 → 恰多传一次、载荷反映新值；同值再赋不新增。输入逐个覆盖：
 *      modelMatrix.values 平移列、groundDepthBias、origin RTC 的 _origin、矩阵 RTC 的
 *      f64 精确平移旁车；
 *   ③ 三个分支（无 RTC / origin RTC / 矩阵 RTC）上传的数据与「旧算法」逐位相同；
 *   ④ 比较是位级的：载荷里写进 NaN / −0 后位姿不变不再上传（数值比较 NaN !== NaN
 *      会每帧误判为「变了」）；四条调用路径共用同一份快照。
 */

// node 环境无 WebGPU 全局枚举（Primitive 构造只读 usage 位标志；先例 modelRtcPrecision.spec）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { VERTEX: 1, INDEX: 2, UNIFORM: 4, COPY_DST: 8, COPY_SRC: 16 };
g.GPUTextureUsage ??= { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };

const EARTH = Cartesian3.EARTH_RADIUS;

// ── 记录型桩 ──────────────────────────────────────────────────────────────────

/** buffer 对象 → 最近一次 writeBuffer 载荷快照 + 累计写入次数。 */
interface RecordedWrite { data: Float32Array<ArrayBuffer>; count: number }
type Writes = Map<object, RecordedWrite>;

/** 记录型桩 Context：只含 Primitive 构造 / 建绑定组 / _updateModelUBO 需要的成员（载荷拷贝留存——实现复用同一块缓冲）。 */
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

/** 桩管线：buildOpaqueBindGroup / buildTransparentBindGroups 只用到 getBindGroupLayout。 */
const pipelineStub = (): GPURenderPipeline =>
  ({ label: 'pipeline', getBindGroupLayout: () => ({}) }) as unknown as GPURenderPipeline;
const CAMERA_BG = { label: 'CameraBG' } as unknown as GPUBindGroup;

/** 记录型桩 render pass encoder：记绑定组标签与 drawIndexed 次数。 */
interface PassRec { bindGroups: string[]; draws: number[] }
function makePass(): { pass: GPURenderPassEncoder; rec: PassRec } {
  const rec: PassRec = { bindGroups: [], draws: [] };
  const pass = {
    setBindGroup: (_index: number, bindGroup: { label?: string }) => { rec.bindGroups.push(bindGroup.label ?? ''); },
    setVertexBuffer: () => undefined,
    setIndexBuffer: () => undefined,
    drawIndexed: (count: number) => { rec.draws.push(count); },
  } as unknown as GPURenderPassEncoder;
  return { pass, rec };
}

// ── 读回工具 ─────────────────────────────────────────────────────────────────

interface PrimitiveInternals {
  _modelUniformBuffer: object;
  _origin: [number, number, number] | null;
  _transSplit: boolean;
  _groundDepthBias: boolean;
  _updateModelUBO(): void;
}
const internals = (prim: Primitive): PrimitiveInternals => prim as unknown as PrimitiveInternals;

/** 图元模型 UBO 的写入记录（没有就抛：桩没记到 = 测试写错）。 */
function modelWrite(prim: Primitive, writes: Writes): RecordedWrite {
  const write = writes.get(internals(prim)._modelUniformBuffer);
  if (!write) throw new Error('Primitive 没有写模型 UBO（桩 Context 没记到 writeBuffer）');
  return write;
}
const writeCount = (prim: Primitive, writes: Writes): number => modelWrite(prim, writes).count;

/** 48 × f32 的 32 位比特模式——「逐位相同」用（+0 / −0、NaN 载荷都区分）。 */
const bitsOf = (data: Float32Array<ArrayBuffer>): number[] => Array.from(new Uint32Array(data.buffer));

/**
 * 改动前 `Primitive._updateModelUBO` 的逐字抄本（每次新分配、无条件上传）——这里只取它
 * 算出的 48 × f32 载荷当对拍基准，不调用被测方法。
 */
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
    data[32] = Math.fround(o[0]);
    data[33] = Math.fround(o[1]);
    data[34] = Math.fround(o[2]);
    data[35] = 1.0;
    data[36] = o[0] - Math.fround(o[0]);
    data[37] = o[1] - Math.fround(o[1]);
    data[38] = o[2] - Math.fround(o[2]);
  } else if (_transSplit) {
    const exact = modelMatrix.exactTranslation;
    const tx = exact ? exact[0] : m[12];
    const ty = exact ? exact[1] : m[13];
    const tz = exact ? exact[2] : m[14];
    const ftx = Math.fround(tx), fty = Math.fround(ty), ftz = Math.fround(tz);
    data[32] = ftx;
    data[33] = fty;
    data[34] = ftz;
    data[35] = 2.0;
    data[36] = tx - ftx;
    data[37] = ty - fty;
    data[38] = tz - ftz;
  }
  data[39] = _groundDepthBias ? 1 : 0;
  return data;
}

// ── 夹具 ─────────────────────────────────────────────────────────────────────

const TRIANGLE = {
  // 交错 [position(3), normal(3), uv(2)]：一个直角三角形，3 个索引
  vertices: new Float32Array([
    0, 0, 0, 0, 0, 1, 0, 0,
    2, 0, 0, 0, 0, 1, 1, 0,
    0, 1, 0, 0, 0, 1, 0, 1,
  ]),
  indices: new Uint32Array([0, 1, 2]),
};
/** 北京地面（米制 ECEF）；归一化 = / R（与 Transforms.eastNorthUpToFixedFrame 同一算式）。 */
const GROUND = Cartesian3.fromDegrees(116.4, 39.9, 0);
const GROUND_NORMALIZED: [number, number, number] = [GROUND.x / EARTH, GROUND.y / EARTH, GROUND.z / EARTH];

/** 模型 UBO 的三个分支（同 tests/scene/groundDepthBias.spec.ts）。 */
interface Mode {
  name: string;
  options: Pick<PrimitiveOptions, 'origin' | 'transSplit'>;
  flag: number;
  /** 矩阵 RTC 需要一份带位置的模型矩阵（f64 精确平移旁车）；给出时构造后换上。 */
  place?: () => Matrix4;
}
const MODES: Mode[] = [
  { name: '无 RTC（flag=0）', options: {}, flag: 0 },
  { name: 'origin RTC（flag=1）', options: { origin: [GROUND_NORMALIZED[0], GROUND_NORMALIZED[1], GROUND_NORMALIZED[2]] }, flag: 1 },
  { name: '矩阵 RTC（flag=2）', options: { transSplit: true }, flag: 2, place: () => Transforms.eastNorthUpToFixedFrame(GROUND) },
];

/** 按分支建图元（构造 = 第一次上传，矩阵还是单位阵）、建好不透明绑定组，再给一套桩 pass。 */
function build(mode: Mode, extra: Partial<PrimitiveOptions> = {}) {
  const { context, writes } = recordingContext();
  // origin 拷一份：Primitive 按引用保存 `_origin`，② 里会原地改它，不能动共享的 MODES
  const origin = mode.options.origin ? ([...mode.options.origin] as [number, number, number]) : undefined;
  const prim = new Primitive(context, { ...TRIANGLE, ...mode.options, ...(origin ? { origin } : {}), ...extra });
  prim.buildOpaqueBindGroup(pipelineStub());
  const { pass, rec } = makePass();
  return { prim, writes, pass, rec };
}

/** 矩阵 RTC 分支：构造之后、下一次上传之前换上带 f64 旁车的 ENU 模型矩阵（其余分支不动）。 */
function place(mode: Mode, prim: Primitive): void {
  if (mode.place) prim.modelMatrix = mode.place();
}

// ── ① 构造后一次；位姿不变不重传 ─────────────────────────────────────────────

describe('① 构造后恰上传一次；位姿不变时 drawOpaque 不再重传，但每次都真的绘制', () => {
  it.each(MODES)('$name：构造 1 次；换位姿后第一次 drawOpaque 只多 1 次、之后再画不新增；drawIndexed 每次都发、绑定组照常', (mode) => {
    const { prim, writes, pass, rec } = build(mode);
    // 构造函数里那次下发：48 × f32 = 192 B，与旧算法逐位相同，flag 槽是本分支的值
    expect(writeCount(prim, writes)).toBe(1);
    const data = modelWrite(prim, writes).data;
    expect(data).toHaveLength(48);
    expect(data.byteLength).toBe(192);
    expect(data[35]).toBe(mode.flag);
    expect(bitsOf(data)).toEqual(bitsOf(legacyModelUbo(prim)));

    place(mode, prim); // 只有矩阵 RTC 分支真的换矩阵（位姿变了）
    prim.drawOpaque(pass, CAMERA_BG);
    // 换过矩阵 → 第一次绘制重传一次；另两个分支位姿没变 → 不新增。
    const expected = mode.place ? 2 : 1;
    expect(writeCount(prim, writes), '第一次 drawOpaque 之后').toBe(expected);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes), '第二次 drawOpaque 之后').toBe(expected);

    // 脏检查只管上传，绘制不受影响：两次 drawIndexed(3)，每次先组 0（相机）再组 1（模型）
    expect(rec.draws).toEqual([3, 3]);
    expect(rec.bindGroups).toEqual(['CameraBG', 'Primitive.OpaqueBG', 'CameraBG', 'Primitive.OpaqueBG']);
    // 最近一次上传 = 当前位姿（旧算法逐位相同）
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));
  });

  it('show = false：drawOpaque 早退——不绘制也不上传', () => {
    const { prim, writes, pass, rec } = build(MODES[0]);
    prim.show = false;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(rec.draws).toEqual([]);
    expect(rec.bindGroups).toEqual([]);
    expect(writeCount(prim, writes)).toBe(1);
  });
});

// ── ② 输入变化 → 恰多传一次 ─────────────────────────────────────────────────

describe('② 输入变化 → 恰多传一次、载荷反映新值；同值再赋不新增', () => {
  it('模型矩阵平移列 values[12] += 1：drawOpaque → +1，data[12] 逐位等于新值；再画不新增', () => {
    const { prim, writes, pass } = build(MODES[0], { position: Cartesian3.fromDegreesNormalized(116.4, 39.9, 0) });
    const before = prim.modelMatrix.values[12];
    expect(writeCount(prim, writes)).toBe(1);
    prim.drawOpaque(pass, CAMERA_BG); // 没变
    expect(writeCount(prim, writes)).toBe(1);

    prim.modelMatrix.values[12] += 1;
    const after = prim.modelMatrix.values[12]; // Float32Array 里已是 f32
    expect(after).toBe(Math.fround(before + 1));
    expect(after).not.toBe(before);

    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(2);
    expect(modelWrite(prim, writes).data[12]).toBe(after);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(2);
  });

  it('模型矩阵线性部分 values[5] *= 2：+1，模型矩阵与法线矩阵两个槽都跟着变', () => {
    const { prim, writes, pass } = build(MODES[0]);
    prim.modelMatrix.values[5] *= 2;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(2);
    const data = modelWrite(prim, writes).data;
    expect(data[5]).toBe(2);
    expect(data[16 + 5]).toBe(2);
  });

  it('groundDepthBias：true → +1 且 data[39] = 1；false → +1 且 data[39] = 0；同值再赋 false → 不新增', () => {
    const { prim, writes } = build(MODES[0]);
    const initial = writeCount(prim, writes); // 构造时那一次
    expect(modelWrite(prim, writes).data[39]).toBe(0);

    prim.groundDepthBias = true;
    expect(writeCount(prim, writes)).toBe(initial + 1);
    expect(modelWrite(prim, writes).data[39]).toBe(1);

    prim.groundDepthBias = false;
    expect(writeCount(prim, writes)).toBe(initial + 2);
    expect(modelWrite(prim, writes).data[39]).toBe(0);

    prim.groundDepthBias = false; // 既有的「值没变直接 return」+ 脏检查都成立
    expect(writeCount(prim, writes)).toBe(initial + 2);
  });

  it('origin RTC：改 _origin 的一个分量（无公开入口，经内部字段）→ drawOpaque +1，hi/lo 反映新中心；再画不新增', () => {
    const { prim, writes, pass } = build(MODES[1]);
    const origin = internals(prim)._origin;
    if (!origin) throw new Error('origin RTC 图元应有 _origin');
    const initial = writeCount(prim, writes);
    expect(modelWrite(prim, writes).data[32]).toBe(Math.fround(origin[0]));

    origin[0] += 1 / EARTH; // 几何中心沿 x 挪 1 m
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 1);
    const data = modelWrite(prim, writes).data;
    expect(data[32]).toBe(Math.fround(origin[0])); // hi = fround(新中心)
    expect(data[35]).toBe(1);
    expect(data[36]).toBe(Math.fround(origin[0] - Math.fround(origin[0]))); // lo
    expect(bitsOf(data)).toEqual(bitsOf(legacyModelUbo(prim)));
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 1);

    // 模型矩阵平移列也是输入（origin 图元要求单位阵，这里只为钉住「输出变了就传」）
    prim.modelMatrix.values[12] += 1;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 2);
    expect(modelWrite(prim, writes).data[12]).toBe(prim.modelMatrix.values[12]);
  });

  it('矩阵 RTC：换带 f64 旁车的矩阵 → +1（lo ≠ 0）；清掉旁车（values 不变）→ 再 +1（lo → 0）；之后不新增', () => {
    const { prim, writes, pass } = build(MODES[2]); // 构造时上传的是单位阵
    const initial = writeCount(prim, writes); // 1
    place(MODES[2], prim); // 换上 ENU 矩阵，还没上传
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 1);
    const placed = modelWrite(prim, writes).data;
    const m = prim.modelMatrix.values;
    expect(placed[35]).toBe(2);
    expect([placed[32], placed[33], placed[34]]).toEqual([m[12], m[13], m[14]]);
    // 旁车带来的低位列：北京处 |lo| ~3e-8（≈0.2 m），不全为 0
    expect(Math.hypot(placed[36], placed[37], placed[38])).toBeGreaterThan(0);
    expect(bitsOf(placed)).toEqual(bitsOf(legacyModelUbo(prim)));

    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 1);

    // 只清旁车、values 不动：hi 不变、lo 归零 → 输出变了 → 重传
    prim.modelMatrix.setExactTranslation(null);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 2);
    const cleared = modelWrite(prim, writes).data;
    expect(Array.from(cleared.slice(36, 39))).toEqual([0, 0, 0]);
    expect(Array.from(cleared.slice(32, 36))).toEqual(Array.from(placed.slice(32, 36)));
    expect(bitsOf(cleared)).toEqual(bitsOf(legacyModelUbo(prim)));
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 2);
  });
});

// ── ③ 上传字节 = 旧算法（三分支、每一步）─────────────────────────────────────

describe('③ 上传的数据逐位等于旧算法算出的 48 × f32（无 RTC / origin RTC / 矩阵 RTC）', () => {
  it.each(MODES)('$name：构造、换位姿、开偏置、关偏置——每一步最近一次上传都与旧算法逐位相同', (mode) => {
    const { prim, writes, pass } = build(mode);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));

    place(mode, prim);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));

    prim.groundDepthBias = true;
    expect(modelWrite(prim, writes).data[39]).toBe(1);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));

    prim.groundDepthBias = false;
    expect(modelWrite(prim, writes).data[39]).toBe(0);
    expect(bitsOf(modelWrite(prim, writes).data)).toEqual(bitsOf(legacyModelUbo(prim)));

    // 三分支之间 flag 槽互相区分，其余尾段布局一致
    expect(modelWrite(prim, writes).data[35]).toBe(mode.flag);
    expect(Array.from(modelWrite(prim, writes).data.slice(40, 48))).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
  });
});

// ── ④ 位级比较 / 四条调用路径 ────────────────────────────────────────────────

describe('④ 位级比较：NaN / −0 不变时不重复上传', () => {
  it('载荷里写进 −0 与 NaN：各上传一次；之后反复 drawOpaque 不再上传（NaN !== NaN 的数值比较会每帧误判）', () => {
    const { prim, writes, pass, rec } = build(MODES[0]);
    const initial = writeCount(prim, writes);

    prim.modelMatrix.values[5] = -0;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 1);
    const negZeroBits = new Uint32Array(modelWrite(prim, writes).data.buffer);
    expect(negZeroBits[5]).toBe(0x80000000);
    expect(negZeroBits[16 + 5]).toBe(0x80000000); // 法线矩阵同一个 −0

    prim.modelMatrix.values[0] = Number.NaN;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(initial + 2);
    const nanBits = new Uint32Array(modelWrite(prim, writes).data.buffer);
    expect((nanBits[0] >>> 23) & 0xff, 'data[0] 是 NaN 的比特模式').toBe(0xff);
    expect(nanBits[0] & 0x7fffff).not.toBe(0);

    prim.drawOpaque(pass, CAMERA_BG);
    prim.drawOpaque(pass, CAMERA_BG);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes), 'NaN 位姿不变 → 不重复上传').toBe(initial + 2);
    // 五次调用每次都真的绘制
    expect(rec.draws).toEqual([3, 3, 3, 3, 3]);
  });
});

describe('⑤ 四条调用路径共用一份快照', () => {
  it('drawOpaque → drawShadow：输入不变 → 后者 0 新增；输入变了 → 先到的 +1、后到的 0', () => {
    const { prim, writes, pass, rec } = build(MODES[0]);
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(1);
    prim.drawShadow(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(1);
    expect(rec.bindGroups).toEqual(['CameraBG', 'Primitive.OpaqueBG', 'CameraBG', 'Primitive.OpaqueBG']);

    prim.modelMatrix.values[12] += 1;
    prim.drawOpaque(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(2);
    prim.drawShadow(pass, CAMERA_BG);
    expect(writeCount(prim, writes)).toBe(2);
    expect(rec.draws).toEqual([3, 3, 3, 3]);
  });

  it('drawTransparent（半透明图元）：构造 1 次；画两次不新增；开关切换各 +1', () => {
    const { context, writes } = recordingContext();
    const prim = new Primitive(context, { ...TRIANGLE, translucent: true });
    prim.buildTransparentBindGroups(pipelineStub(), {} as GPUBuffer, {} as GPUBindGroupLayout);
    const { pass, rec } = makePass();
    const initial = writeCount(prim, writes);
    expect(initial).toBe(1);
    prim.drawTransparent(pass);
    prim.drawTransparent(pass);
    expect(writeCount(prim, writes)).toBe(1);
    expect(rec.draws).toEqual([3, 3]);
    expect(rec.bindGroups).toEqual(['Primitive.TranspCameraBG', 'Primitive.TranspModelBG', 'Primitive.TranspCameraBG', 'Primitive.TranspModelBG']);

    prim.groundDepthBias = true;
    expect(writeCount(prim, writes)).toBe(2);
    prim.drawTransparent(pass);
    expect(writeCount(prim, writes)).toBe(2);
  });
});
