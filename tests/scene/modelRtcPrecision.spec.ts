import { describe, expect, it } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { Quaternion } from '../../src/math/Quaternion';
import { Transforms } from '../../src/math/Transforms';
import { composeEntityFrameMatrix, composeEntityModelMatrix } from '../../src/scene/EntityModelMatrix';
import { Model } from '../../src/scene/Model';
import type { ModelSceneHost } from '../../src/scene/Model';
import { Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import { buildGlb } from '../loader/helpers';

// node 环境无 WebGPU 全局枚举（先例：tests/scene/modelShow.spec.ts）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { VERTEX: 1, INDEX: 2, UNIFORM: 4, COPY_DST: 8, COPY_SRC: 16 };
g.GPUTextureUsage ??= { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };

/**
 * 矩阵 RTC（flag=2）模型位置精度回归测试。
 *
 * 背景 bug：不透明 Model 图元的模型矩阵是 f32（`Matrix4.values`），而
 * `Primitive._updateModelUBO` 对已经是 f32 的平移列再做 fround → hi = 原值、
 * lo 恒 0：模型原点被钉在归一化 ECEF 的 f32 格点上（北京偏 0.196 m），近景
 * 悬空 / 错位，运动模型按 0.19–0.38 m 的台阶跳（每帧走 1 cm、100 帧只跳 6 次）。
 *
 * 修法：Matrix4 另带一份可选的 f64 精确平移旁车（`exactTranslation`）——在存进
 * f32 之前记下原值，`multiply` / `clone` 传播，`_updateModelUBO` 有则用它拆
 * hi/lo；没有（或已过期）则退回旧行为，逐位兼容。
 *
 * 桩：记录型 Context 按 buffer 对象保留最后一次 `writeBuffer`，取回 192 B 模型
 * UBO（48 × f32）：0–15 modelMatrix、16–31 normalMatrix、32–35 originHi(xyz,
 * w = flag)、36–39 originLo。
 */

type V3 = [number, number, number];
/** buffer 对象 → 最后一次 writeBuffer 的载荷快照。 */
type UboWrites = Map<object, Float32Array>;

const EARTH = Cartesian3.EARTH_RADIUS;
const METRE = 1 / EARTH;
const f32 = Math.fround;

/** 北京地面（米制 ECEF）。归一化真值与 Transforms.eastNorthUpToFixedFrame 同一算式（× 1/R）。 */
const BEIJING = Cartesian3.fromDegrees(116.4, 39.9, 0);
/** 模型局部顶点（glTF 单位 = 米；scale = 1/R 时约 2.4e-7 归一化）。 */
const VERTEX: V3 = [1.5, 0.75, -0.25];
/** 近景机位：模型 local ENU 下东 30 m、北 −20 m、天 10 m（约 37 m）。 */
const NEAR_CAMERA: V3 = [30, -20, 10];

const TRIANGLE = {
  // 交错 [position(3), normal(3), uv(2)]：一个米制直角三角形
  vertices: new Float32Array([
    0, 0, 0, 0, 0, 1, 0, 0,
    2, 0, 0, 0, 0, 1, 1, 0,
    0, 1, 0, 0, 0, 1, 0, 1,
  ]),
  indices: new Uint32Array([0, 1, 2]),
};

// ── 桩与小工具 ────────────────────────────────────────────────────────────────

/** 记录型桩 Context：只含 Primitive / Model 构造路径需要的成员。 */
function recordingContext(): { context: Context; lastWrite: UboWrites } {
  const lastWrite: UboWrites = new Map();
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', destroy() { /* stub */ } }),
    createTexture: () => ({ destroy() { /* stub */ } }),
    queue: { writeTexture() { /* stub */ } },
  };
  const context = {
    device,
    writeBuffer: (buffer: object, _offset: number, data: Float32Array) => {
      lastWrite.set(buffer, new Float32Array(data));
    },
    createSampler: () => ({}),
  } as unknown as Context;
  return { context, lastWrite };
}

interface PrimitiveInternals {
  _updateModelUBO(): void;
  _modelUniformBuffer: object;
}

/** 矩阵 RTC 图元（Model 子图元的同款构造）。 */
function rtcPrimitive(): { prim: Primitive; lastWrite: UboWrites } {
  const { context, lastWrite } = recordingContext();
  const prim = new Primitive(context, { vertices: TRIANGLE.vertices, indices: TRIANGLE.indices, transSplit: true });
  return { prim, lastWrite };
}

/** 让图元重传模型 UBO，取回 48 × f32 载荷。 */
function modelUbo(prim: Primitive, lastWrite: UboWrites): Float32Array {
  const internals = prim as unknown as PrimitiveInternals;
  internals._updateModelUBO();
  const data = lastWrite.get(internals._modelUniformBuffer);
  if (!data) throw new Error('Primitive 没有写模型 UBO');
  return data;
}

/** UBO 尾段重建的模型原点：hi、lo 都是 f32，在 f64 里相加。 */
function positionOf(ubo: Float32Array): V3 {
  return [ubo[32] + ubo[36], ubo[33] + ubo[37], ubo[34] + ubo[38]];
}

/** ECEF 米 → 归一化（× 1/R，与 Transforms.eastNorthUpToFixedFrame 同一算式）。 */
function normalised(p: Cartesian3): V3 {
  return [p.x * METRE, p.y * METRE, p.z * METRE];
}

function metresBetween(a: V3, b: V3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * EARTH;
}

function expectWithin(actual: V3, expected: V3, tolerance: number): void {
  for (let i = 0; i < 3; i++) expect(Math.abs(actual[i] - expected[i])).toBeLessThan(tolerance);
}

/** 读旁车；没有就是测试写错了，直接抛。 */
function exactOf(m: Matrix4): V3 {
  const t = m.exactTranslation;
  if (t === null) throw new Error('矩阵应带 f64 精确平移旁车');
  return [t[0], t[1], t[2]];
}

/** 页面通用写法：ENU(位置) × glTF Y-up 修正（× 均匀缩放，可选）。 */
function placeMatrix(positionMetres: Cartesian3, scale?: number): Matrix4 {
  const enu = Transforms.eastNorthUpToFixedFrame(positionMetres);
  const placed = Matrix4.multiply(enu, Matrix4.fromRotationX(Math.PI / 2), new Matrix4());
  return scale === undefined ? placed : Matrix4.multiply(placed, Matrix4.fromUniformScale(scale), new Matrix4());
}

/** 修复前的 multiply（f32 入参相加再舍入）——不带旁车时的参考实现。 */
function legacyMultiply(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  }
  return out;
}

/** 仿射积的平移列（f64）：A 的 3×3（f32）× b 的平移 + a 的平移。 */
function affineTranslation(a: Float32Array, aTranslation: V3, bTranslation: V3): V3 {
  return [
    a[0] * bTranslation[0] + a[4] * bTranslation[1] + a[8] * bTranslation[2] + aTranslation[0],
    a[1] * bTranslation[0] + a[5] * bTranslation[1] + a[9] * bTranslation[2] + aTranslation[1],
    a[2] * bTranslation[0] + a[6] * bTranslation[1] + a[10] * bTranslation[2] + aTranslation[2],
  ];
}

// ── shader 算式模拟 ───────────────────────────────────────────────────────────

interface CameraSplit { hi: V3; lo: V3 }

/** Scene._uploadCameraUBO 的相机 hi/lo 拆分：hi = fround(c)，lo = f32(c − hi)。 */
function cameraSplit(c: V3): CameraSplit {
  const hi: V3 = [f32(c[0]), f32(c[1]), f32(c[2])];
  return { hi, lo: [f32(c[0] - hi[0]), f32(c[1] - hi[1]), f32(c[2] - hi[2])] };
}

/** 相机放在 base 的 local ENU 偏移（米）处：f64 累加，基向量取 f32 ENU 矩阵的三列。 */
function cameraPosition(base: Cartesian3, offsetMetres: V3): V3 {
  const e = Transforms.eastNorthUpToFixedFrame(base).values;
  const t = normalised(base);
  const [o0, o1, o2] = offsetMetres;
  return [
    t[0] + (e[0] * o0 + e[4] * o1 + e[8] * o2) * METRE,
    t[1] + (e[1] * o0 + e[5] * o1 + e[9] * o2) * METRE,
    t[2] + (e[2] * o0 + e[6] * o1 + e[10] * o2) * METRE,
  ];
}

/** GBufferShader / PickShader flag=2 分支的 local = 3×3(modelMatrix)·p，逐项 f32。 */
function shaderLocal(m: Float32Array, p: V3): V3 {
  return [
    f32(f32(f32(m[0] * p[0]) + f32(m[4] * p[1])) + f32(m[8] * p[2])),
    f32(f32(f32(m[1] * p[0]) + f32(m[5] * p[1])) + f32(m[9] * p[2])),
    f32(f32(f32(m[2] * p[0]) + f32(m[6] * p[1])) + f32(m[10] * p[2])),
  ];
}

/** 同一 local 的 f64 值（线性元已是 f32，乘加在 f64 里做）——对拍基准。 */
function exactLocal(m: Float32Array, p: V3): V3 {
  return affineTranslation(m, [0, 0, 0], p);
}

/**
 * flag=2 分支逐步 f32：pRelEye = local + lo + (hi − camHi) − camLo（WGSL 从左
 * 到右结合，每一步都舍入到 f32）。
 */
function shaderRelEye(ubo: Float32Array, cam: CameraSplit, local: V3): V3 {
  const out: V3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const withLo = f32(local[i] + ubo[36 + i]);
    const hiDelta = f32(ubo[32 + i] - cam.hi[i]);
    out[i] = f32(f32(withLo + hiDelta) - cam.lo[i]);
  }
  return out;
}

/** 顶点 VERTEX 的相机相对坐标：shader 模拟值，与「原点真值 + local − 相机」的 f64 值。 */
function relativeEye(
  prim: Primitive,
  lastWrite: UboWrites,
  origin: V3,
  camera: V3
): { sim: V3; exact: V3 } {
  const ubo = modelUbo(prim, lastWrite);
  const m = prim.modelMatrix.values;
  const local = exactLocal(m, VERTEX);
  return {
    sim: shaderRelEye(ubo, cameraSplit(camera), shaderLocal(m, VERTEX)),
    exact: [origin[0] + local[0] - camera[0], origin[1] + local[1] - camera[1], origin[2] + local[2] - camera[2]],
  };
}

/** f32 在 x 处的 ULP；x = 0 → 0。 */
function f32Ulp(x: number): number {
  return x === 0 ? 0 : 2 ** (Math.floor(Math.log2(Math.abs(x))) - 23);
}

// ── ① UBO 载荷 ────────────────────────────────────────────────────────────────

describe('① Primitive._updateModelUBO：矩阵 RTC 的 hi/lo 拆分', () => {
  const beijingEcef = normalised(BEIJING);

  it('ENU 模型矩阵：flag=2，hi+lo 与 f64 真值差 < 1 mm；旁车清掉后回到分米级', () => {
    const { prim, lastWrite } = rtcPrimitive();
    prim.modelMatrix = placeMatrix(BEIJING, METRE);
    const fixed = modelUbo(prim, lastWrite);

    expect(fixed[35]).toBe(2);
    // hi 与 f32 矩阵的平移列逐位相同：阴影 / 半透明等仍读 f32 矩阵的通道与主通道共用同一个 hi
    expect([fixed[32], fixed[33], fixed[34]]).toEqual([
      prim.modelMatrix.values[12], prim.modelMatrix.values[13], prim.modelMatrix.values[14],
    ]);
    expect(metresBetween(positionOf(fixed), beijingEcef)).toBeLessThan(1e-3);

    // 对照：旁车置「没有」→ 退回 f32 平移列，lo 恒 0
    prim.modelMatrix.setExactTranslation(null);
    const legacy = modelUbo(prim, lastWrite);
    expect([legacy[36], legacy[37], legacy[38]]).toEqual([0, 0, 0]);
    // 两次载荷只有 lo 三个分量不同
    expect([...legacy.slice(0, 36), legacy[39]]).toEqual([...fixed.slice(0, 36), fixed[39]]);
    // 偏差 = 原点到最近 f32 格点的距离：北京实测 0.196 m（修复后 4.5e-9 m）
    const legacyError = metresBetween(positionOf(legacy), beijingEcef);
    expect(legacyError).toBeGreaterThan(0.05);
    expect(legacyError).toBe(
      Math.hypot(
        f32(beijingEcef[0]) - beijingEcef[0],
        f32(beijingEcef[1]) - beijingEcef[1],
        f32(beijingEcef[2]) - beijingEcef[2]
      ) * EARTH
    );
  });
});

// ── ② shader 算式对拍 ─────────────────────────────────────────────────────────

describe('② shader 算式对拍（flag=2 分支逐步 f32）', () => {
  const beijingEcef = normalised(BEIJING);

  it.each([
    ['37 m', NEAR_CAMERA],
    ['50 km', [50_000, 0, 0]],
  ] as Array<[string, V3]>)('相机距模型 %s：模拟值与 f64 真值差 < 1 cm', (_label, offset) => {
    const { prim, lastWrite } = rtcPrimitive();
    prim.modelMatrix = placeMatrix(BEIJING, METRE);
    const { sim, exact } = relativeEye(prim, lastWrite, beijingEcef, cameraPosition(BEIJING, offset));
    expect(metresBetween(sim, exact)).toBeLessThan(0.01);
  });

  it('对照：同一近景机位下，没有旁车的载荷把顶点放偏分米级', () => {
    const { prim, lastWrite } = rtcPrimitive();
    prim.modelMatrix = placeMatrix(BEIJING, METRE);
    const camera = cameraPosition(BEIJING, NEAR_CAMERA);
    const fixed = relativeEye(prim, lastWrite, beijingEcef, camera);
    expect(metresBetween(fixed.sim, fixed.exact)).toBeLessThan(0.01);

    prim.modelMatrix.setExactTranslation(null);
    const legacy = relativeEye(prim, lastWrite, beijingEcef, camera);
    expect(metresBetween(legacy.sim, legacy.exact)).toBeGreaterThan(0.05);
  });

  it('相机距模型约 6000 km：误差不超出 f32 相对坐标的分辨率', () => {
    const { prim, lastWrite } = rtcPrimitive();
    prim.modelMatrix = placeMatrix(BEIJING, METRE);
    const { sim, exact } = relativeEye(prim, lastWrite, beijingEcef, cameraPosition(BEIJING, [6.0e6, 0, 0]));
    // 这个距离上相对坐标约 0.94，f32 的 ULP 就是 0.38 m：「< 1 cm」在物理上不成立，
    // 没有旁车时那 0.196 m 的静态偏差也沉在量化噪声里。hi / lo 把模型与相机位置
    // 的表示误差各自补回，剩下的只有三步算式的舍入（每步 ≤ ½ ULP；实测 0.085 m）。
    // 近机位的 < 1 cm 断言能覆盖到多远：50 km 处 ULP 5.9 mm（实测 1.4 mm），
    // 再远就由 f32 分辨率主导。
    for (let i = 0; i < 3; i++) {
      expect(Math.abs(sim[i] - exact[i])).toBeLessThanOrEqual(2 * f32Ulp(exact[i]) + 1e-12);
    }
  });

  it('模型每帧东移 1 cm、共 100 帧：每步偏差 < 1 cm，沿轨坐标严格单调', () => {
    const enu = Transforms.eastNorthUpToFixedFrame(BEIJING).values;
    const east: V3 = [enu[0], enu[1], enu[2]]; // 第 0 列 = East
    const camera = cameraPosition(BEIJING, NEAR_CAMERA);
    const alongEast = (v: V3): number => v[0] * east[0] + v[1] * east[1] + v[2] * east[2];

    const run = (legacy: boolean) => {
      const { prim, lastWrite } = rtcPrimitive();
      let maxError = 0;
      let minStep = Infinity;
      let maxStep = -Infinity;
      let steps = 0;
      let previous = 0;
      for (let frame = 0; frame < 100; frame++) {
        const metres = frame * 0.01;
        const at = new Cartesian3(
          BEIJING.x + east[0] * metres, BEIJING.y + east[1] * metres, BEIJING.z + east[2] * metres
        );
        const placed = placeMatrix(at, METRE);
        // 对照组用同一份 f32 矩阵、不带旁车（fromArray 清空）
        prim.modelMatrix = legacy ? Matrix4.fromArray(placed.values) : placed;
        const { sim, exact } = relativeEye(prim, lastWrite, normalised(at), camera);
        maxError = Math.max(maxError, metresBetween(sim, exact));
        const track = alongEast(sim);
        if (frame > 0) {
          const step = (track - previous) * EARTH;
          minStep = Math.min(minStep, step);
          maxStep = Math.max(maxStep, step);
          if (step > 0) steps++;
        }
        previous = track;
      }
      return { maxError, minStep, maxStep, steps };
    };

    const fixed = run(false);
    expect(fixed.maxError).toBeLessThan(0.01);
    expect(fixed.steps).toBe(99);
    expect(fixed.minStep).toBeGreaterThan(0.009);
    expect(fixed.maxStep).toBeLessThan(0.011);

    // 对照：原点钉在 f32 格点上——实测 100 帧只跳 6 次台阶、只有 7 个互不相同的位置
    const legacy = run(true);
    expect(legacy.steps).toBeLessThan(20);
    expect(legacy.maxError).toBeGreaterThan(0.05);
  });
});

// ── ③ 旁车的生产 / 传播 / 清空 ────────────────────────────────────────────────

describe('③ Matrix4 精确平移旁车：生产 / 传播 / 清空', () => {
  const beijingEcef = normalised(BEIJING);
  const elsewhere = Cartesian3.fromDegrees(-73.5, 40.7, 12);
  const model = placeMatrix(BEIJING); // ENU × Y-up 修正
  /** 节点：先平移（米制）再绕 Z 转 0.7——乘积的平移要经模型线性部分之后再加。 */
  const nodeTranslation: V3 = [3 * METRE, -2 * METRE, 1.5 * METRE];
  const node = Matrix4.multiply(
    Matrix4.fromTranslation(new Cartesian3(...nodeTranslation)),
    Matrix4.fromRotationZ(0.7),
    new Matrix4()
  );

  it('生产：eastNorthUpToFixedFrame / fromTranslation / identity / 构造函数记下 f64 原值', () => {
    const enu = Transforms.eastNorthUpToFixedFrame(BEIJING);
    expect(enu.exactTranslation).toEqual(beijingEcef);
    expect(enu.values[12]).not.toBe(beijingEcef[0]); // f32 平移列确实丢了精度
    expect(Matrix4.fromTranslation(new Cartesian3(0.1, -0.2, 0.3)).exactTranslation).toEqual([0.1, -0.2, 0.3]);
    expect(Matrix4.identity().exactTranslation).toEqual([0, 0, 0]);
    expect(Matrix4.IDENTITY.exactTranslation).toEqual([0, 0, 0]);
    expect(new Matrix4(1, 0, 0, 0.1234567890123, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1).exactTranslation)
      .toEqual([0.1234567890123, 0, 0]);
    // 复用 result：旁车跟着换
    Transforms.eastNorthUpToFixedFrame(elsewhere, enu);
    expect(enu.exactTranslation).toEqual(normalised(elsewhere));
  });

  it('传播：ENU × Y-up 修正 × 带平移的节点矩阵之后，旁车等于 f64 列式，且与 values 平移列自洽', () => {
    expect(exactOf(model)).toEqual(beijingEcef);
    const world = Matrix4.multiply(model, node, new Matrix4());
    expectWithin(exactOf(world), affineTranslation(model.values, beijingEcef, nodeTranslation), 1e-15);
    // 不变量：values[12..14] === fround(旁车)
    const w = exactOf(world);
    expect([world.values[12], world.values[13], world.values[14]]).toEqual([f32(w[0]), f32(w[1]), f32(w[2])]);
  });

  it('传播：result 与 left 是同一个对象（composeEntityModelMatrix 的写法）时旁车不串', () => {
    const aliased = Transforms.eastNorthUpToFixedFrame(BEIJING);
    Matrix4.multiply(aliased, Matrix4.fromRotationX(Math.PI / 2), aliased);
    expect(aliased.values).toEqual(model.values);
    expect(exactOf(aliased)).toEqual(beijingEcef);
  });

  it('clone 带上旁车（含拷进已有矩阵）', () => {
    const world = Matrix4.multiply(model, node, new Matrix4());
    const copy = world.clone();
    expect(copy.values).toEqual(world.values);
    expect(exactOf(copy)).toEqual(exactOf(world));
    const into = Transforms.eastNorthUpToFixedFrame(elsewhere);
    world.clone(into);
    expect(exactOf(into)).toEqual(exactOf(world));
  });

  it('清空：fromArray / inverse / transpose / 旋转·缩放·四元数·投影·lookAt 构造之后旁车为 null', () => {
    const world = Matrix4.multiply(model, node, new Matrix4());
    const cleared = [
      Matrix4.fromArray(world.values),
      Matrix4.inverse(world, new Matrix4()),
      Matrix4.transpose(world, new Matrix4()),
      Matrix4.fromRotationY(0.3),
      Matrix4.fromScale(new Cartesian3(1, 2, 3)),
      Matrix4.fromQuaternion(Quaternion.IDENTITY),
      Matrix4.perspective(Math.PI / 3, 1.5, 0.1, 10),
      Matrix4.perspectiveFieldOfView(Math.PI / 3, 1.5, 0.1, 10),
      Matrix4.lookAt(new Cartesian3(1, 0, 0), Cartesian3.ZERO, Cartesian3.UNIT_Z),
    ];
    for (const m of cleared) expect(m.exactTranslation).toBeNull();
    // 复用带旁车的 result 同样被清
    const reused = world.clone();
    Matrix4.fromArray(world.values, reused);
    expect(reused.exactTranslation).toBeNull();
    Matrix4.identity(reused);
    expect(reused.exactTranslation).toEqual([0, 0, 0]);
  });

  it('不带旁车的矩阵：multiply 的 values 与修复前逐位相同，UBO 载荷只差 lo 三个分量', () => {
    const legacyModel = Matrix4.fromArray(model.values);
    const legacyNode = Matrix4.fromArray(node.values);
    const legacyWorld = Matrix4.multiply(legacyModel, legacyNode, new Matrix4());
    expect(legacyWorld.exactTranslation).toBeNull();
    expect(legacyWorld.values).toEqual(legacyMultiply(model.values, node.values));

    const world = Matrix4.multiply(model, node, new Matrix4());
    const { prim, lastWrite } = rtcPrimitive();
    prim.modelMatrix = world;
    const fixed = modelUbo(prim, lastWrite);
    prim.modelMatrix = Matrix4.fromArray(world.values);
    const legacy = modelUbo(prim, lastWrite);
    expect([...legacy.slice(0, 36), legacy[39]]).toEqual([...fixed.slice(0, 36), fixed[39]]);
  });

  it('过期防护：绕过入口直接改写 values，或不自洽的旁车，读出来都是 null', () => {
    const m = Transforms.eastNorthUpToFixedFrame(BEIJING);
    m.values.set(Transforms.eastNorthUpToFixedFrame(elsewhere).values);
    expect(m.exactTranslation).toBeNull();
    const n = Transforms.eastNorthUpToFixedFrame(BEIJING);
    n.values[12] += 1e-3;
    expect(n.exactTranslation).toBeNull();
    n.setExactTranslation([1, 2, 3]);
    expect(n.exactTranslation).toBeNull();
  });

  it('Object.freeze 过的矩阵（IDENTITY / ZERO 常量）上读写旁车不抛错', () => {
    const frozen = Object.freeze(Transforms.eastNorthUpToFixedFrame(BEIJING));
    expect(exactOf(frozen)).toEqual(beijingEcef);
    expect(() => Matrix4.multiply(model, node, frozen)).not.toThrow();
    expect(exactOf(frozen)).toEqual(exactOf(Matrix4.multiply(model, node, new Matrix4())));
    expect(() => Transforms.eastNorthUpToFixedFrame(Cartesian3.fromDegrees(0, 0), frozen)).not.toThrow();
    expect(() => frozen.setExactTranslation(null)).not.toThrow();
    expect(frozen.exactTranslation).toBeNull();
  });

  it('实体模型链路（composeEntityModelMatrix：ENU × 朝向 × 缩放 × Y-up 修正）旁车仍在，等于实体位置', () => {
    const at = Cartesian3.fromDegreesNormalized(116.4, 39.9, 25);
    const orientation = Transforms.headingPitchRollQuaternion(at, 1.1, -0.2, 0.3);
    const m = composeEntityModelMatrix(at, orientation, 2 * METRE);
    expect(metresBetween(exactOf(m), [at.x, at.y, at.z])).toBeLessThan(1e-3);
  });

  it('composeEntityFrameMatrix / composeEntityModelMatrix 传 result：旁车随整体拷贝带走（复用的旧旁车被覆盖）', () => {
    const at = Cartesian3.fromDegreesNormalized(116.4, 39.9, 25);
    const atEcef: V3 = [at.x, at.y, at.z];
    const orientation = Transforms.headingPitchRollQuaternion(at, 1.1, -0.2, 0.3);

    // result 是一张带别处旧旁车的矩阵（复用场景）
    const reused = Transforms.eastNorthUpToFixedFrame(elsewhere);
    const viaResult = composeEntityModelMatrix(at, orientation, 1.0, reused);
    expect(viaResult).toBe(reused);
    // 与不传 result 的结果逐位一致（values 与旁车），且是实体位置而不是旧旁车
    const fresh = composeEntityModelMatrix(at, orientation);
    expect(viaResult.values).toEqual(fresh.values);
    expect(exactOf(viaResult)).toEqual(exactOf(fresh));
    expect(metresBetween(exactOf(viaResult), atEcef)).toBeLessThan(1e-3);

    // 带缩放的 frame 矩阵（Entity.cylinder 路径）：平移不随缩放变
    const frameInto = Matrix4.identity();
    expect(composeEntityFrameMatrix(at, orientation, 2 * METRE, frameInto)).toBe(frameInto);
    const frameFresh = composeEntityFrameMatrix(at, orientation, 2 * METRE);
    expect(frameInto.values).toEqual(frameFresh.values);
    expect(exactOf(frameInto)).toEqual(exactOf(frameFresh));
    expect(metresBetween(exactOf(frameInto), atEcef)).toBeLessThan(1e-3);

    // 模型 RTC 消费方拿到的 hi+lo 同样精确（传 result 的结果直接喂给图元）
    const { prim, lastWrite } = rtcPrimitive();
    prim.modelMatrix = viaResult;
    expect(metresBetween(positionOf(modelUbo(prim, lastWrite)), atEcef)).toBeLessThan(1e-3);
  });
});

// ── ④ 端到端 ──────────────────────────────────────────────────────────────────

describe('④ 端到端：真 Model.fromGltfAsync + 本地 GLB', () => {
  /** 每个节点一个三角形 mesh + 一个平移（glTF 单位 = 米，全部 f32 可精确表示）。 */
  const NODE_TRANSLATIONS: V3[] = [[0.5, 0.25, -1], [3, -2, 1.5], [16.125, -7.5, 0.25]];

  function translatedNodesGlb(): ArrayBuffer {
    const triangle = new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer);
    const bin = new Uint8Array(NODE_TRANSLATIONS.length * triangle.length);
    const views = NODE_TRANSLATIONS.map((_, i) => {
      bin.set(triangle, i * triangle.length);
      return { buffer: 0, byteOffset: i * triangle.length, byteLength: triangle.length };
    });
    return buildGlb({
      asset: { version: '2.0' },
      scene: 0,
      scenes: [{ nodes: NODE_TRANSLATIONS.map((_, i) => i) }],
      nodes: NODE_TRANSLATIONS.map((translation, i) => ({ mesh: i, translation })),
      meshes: NODE_TRANSLATIONS.map((_, i) => ({ primitives: [{ attributes: { POSITION: i }, mode: 4 }] })),
      accessors: NODE_TRANSLATIONS.map((_, i) => ({ bufferView: i, componentType: 5126, count: 3, type: 'VEC3' })),
      bufferViews: views,
      buffers: [{ byteLength: bin.length }],
    }, bin);
  }

  async function loadPlacedModel(position: Cartesian3): Promise<{ model: Model; prims: Primitive[]; lastWrite: UboWrites }> {
    const { context, lastWrite } = recordingContext();
    const host = {
      _context: context,
      primitives: { remove() { /* stub */ } },
      addPrimitive() { /* stub */ },
      addTransparentPrimitive() { /* stub */ },
    } as unknown as ModelSceneHost & { _context: Context };
    const url = URL.createObjectURL(new Blob([translatedNodesGlb()]));
    const model = await Model.fromGltfAsync({ url, scene: host, modelMatrix: placeMatrix(position), scale: METRE });
    const prims = (model as unknown as { _primitives: Primitive[] })._primitives;
    return { model, prims, lastWrite };
  }

  /** 子图元应有的原点（全 f64）：ENU 平移 + 模型线性部分（× scale）· 节点平移。 */
  function expectedOrigins(position: Cartesian3): V3[] {
    const m = placeMatrix(position).values;
    return NODE_TRANSLATIONS.map((t) => {
      const scaled: V3 = [t[0] * METRE, t[1] * METRE, t[2] * METRE];
      return affineTranslation(m, normalised(position), scaled);
    });
  }

  it('子图元 UBO 的 hi+lo 与 f64 真值一致（< 1 mm），hi 与各自 f32 平移列逐位相同', async () => {
    const { prims, lastWrite } = await loadPlacedModel(BEIJING);
    expect(prims).toHaveLength(NODE_TRANSLATIONS.length);
    const expected = expectedOrigins(BEIJING);
    for (const [i, prim] of prims.entries()) {
      const ubo = modelUbo(prim, lastWrite);
      expect(ubo[35]).toBe(2);
      expect(metresBetween(positionOf(ubo), expected[i])).toBeLessThan(1e-3);
      expect([ubo[32], ubo[33], ubo[34]]).toEqual([
        prim.modelMatrix.values[12], prim.modelMatrix.values[13], prim.modelMatrix.values[14],
      ]);
    }
    // 对照：清掉子图元矩阵的旁车 → 回到分米级
    prims[0].modelMatrix.setExactTranslation(null);
    expect(metresBetween(positionOf(modelUbo(prims[0], lastWrite)), expected[0])).toBeGreaterThan(0.05);
  });

  it('applyModelMatrix() 换位后旁车跟着更新', async () => {
    const { model, prims, lastWrite } = await loadPlacedModel(BEIJING);
    const elsewhere = Cartesian3.fromDegrees(-73.5, 40.7, 12);
    model.modelMatrix = placeMatrix(elsewhere);
    model.applyModelMatrix();
    const expected = expectedOrigins(elsewhere);
    for (const [i, prim] of prims.entries()) {
      expect(metresBetween(positionOf(modelUbo(prim, lastWrite)), expected[i])).toBeLessThan(1e-3);
    }
  });
});
