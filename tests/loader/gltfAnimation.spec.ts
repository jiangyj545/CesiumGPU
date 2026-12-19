import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  animationDuration,
  evaluateAnimation,
  multiplyMat4,
  trsToMatrix,
  wrapAnimationTime,
  type GltfNodeTrs,
} from '../../src/loader/GltfAnimation';
import type {
  ParsedGltfAnimation,
  ParsedGltfAnimationChannel,
  ParsedGltfAnimationSampler,
} from '../../src/loader/GltfLoader';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { buildGlb, buildMinimalGlb, packParts, f32Bytes } from './helpers';

/**
 * W3 · R4：GltfAnimation 纯函数 + GltfLoader 动画解析。
 *
 * 契约（对照 `.omc/plans/w3-render-design.md` §3.1）：
 *  - LINEAR（向量 lerp / 四元数 slerp 最短弧）、STEP、CUBICSPLINE（glTF 规范 Hermite：
 *    `[inTangent, value, outTangent]`；四元数逐分量求值后归一化）；
 *  - 时间：loop 取模（含负时间）、非循环夹取；零时长 / 等时刻退化不除零；
 *  - 只覆盖有通道的属性（未动画属性保持绑定值）；weights 通道忽略且每个动画只 warn 一次；
 *  - GltfLoader：节点表 / 动画表 / `nodeIndex` 解析；无动画 glb 不出现 animations 字段，
 *    顶点 / 索引 / nodeMatrix 输出逐字节不变。
 *  红-proof：把 slerp 换成 nlerp / 线性 → 90° 关键帧中点用例必红（线性插值结果
 *  (0,0,0.9239,0.3827) ≠ 最短弧 (0,0,-0.3827,0.9239)）。
 */

afterEach(() => {
  vi.restoreAllMocks();
});

const trsIdentity = (): GltfNodeTrs => ({
  translation: [0, 0, 0],
  rotation: [0, 0, 0, 1],
  scale: [1, 1, 1],
});

function makeSampler(
  times: number[],
  values: number[],
  interpolation: ParsedGltfAnimationSampler['interpolation'] = 'LINEAR',
): ParsedGltfAnimationSampler {
  return { input: new Float32Array(times), output: new Float32Array(values), interpolation };
}

function makeAnim(
  channels: ParsedGltfAnimationChannel[],
  samplers: ParsedGltfAnimationSampler[],
  name?: string,
): ParsedGltfAnimation {
  return { ...(name !== undefined ? { name } : {}), channels, samplers };
}

// ── 1. 矩阵 / 时间纯函数 ───────────────────────────────────────────────────────

describe('R4 trsToMatrix / multiplyMat4 / 时间函数', () => {
  it('trsToMatrix：单位 TRS → 单位阵；旋转 90° 绕 Z + 非均匀缩放 + 平移的列主序值', () => {
    expect(Array.from(trsToMatrix([0, 0, 0], [0, 0, 0, 1], [1, 1, 1])))
      .toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const s = Math.SQRT1_2;
    const m = trsToMatrix([5, 6, 7], [0, 0, s, s], [2, 3, 4]);
    // Rz(90°): x' = -y, y' = x；列主序：列 0 = R·(sx,0,0)，列 1 = R·(0,sy,0)
    expect(m[0]).toBeCloseTo(0, 6);
    expect(m[1]).toBeCloseTo(2, 6);
    expect(m[4]).toBeCloseTo(-3, 6);
    expect(m[5]).toBeCloseTo(0, 6);
    expect(m[10]).toBeCloseTo(4, 6);
    expect([m[12], m[13], m[14], m[15]]).toEqual([5, 6, 7, 1]);
  });

  it('multiplyMat4：列主序 a × b（平移/旋转复合逐项正确）', () => {
    const T = trsToMatrix([1, 2, 3], [0, 0, 0, 1], [1, 1, 1]);
    const s = Math.SQRT1_2;
    const R = trsToMatrix([0, 0, 0], [0, 0, s, s], [1, 1, 1]);
    const M = multiplyMat4(T, R); // T × R：平移列仍 (1,2,3)，旋转为 Rz(90°)
    expect([M[12], M[13], M[14]]).toEqual([1, 2, 3]);
    expect(M[0]).toBeCloseTo(0, 6);
    expect(M[1]).toBeCloseTo(1, 6);
    expect(M[4]).toBeCloseTo(-1, 6);
    expect(M[5]).toBeCloseTo(0, 6);
    // R × T：Rz90° 把平移 (1,2,3) 转成 (-2,1,3)
    const N = multiplyMat4(R, T);
    expect([N[12], N[13], N[14]].map((v) => Math.round(v * 1e6) / 1e6)).toEqual([-2, 1, 3]);
  });

  it('animationDuration = 所有 sampler 时间轴最大值；空动画 / 空 input → 0', () => {
    expect(animationDuration(makeAnim([], []))).toBe(0);
    const anim = makeAnim([], [
      makeSampler([0, 1], [0, 0, 0, 0, 0, 0]),
      makeSampler([0, 2.5], [1, 1, 1, 1, 1, 1]),
      makeSampler([], []),
    ]);
    expect(animationDuration(anim)).toBe(2.5);
  });

  it('wrapAnimationTime：loop 取模（负时间折回）、非循环夹取、退化 duration → 0、非有限 → 0', () => {
    expect(wrapAnimationTime(2.5, 2, true)).toBeCloseTo(0.5, 12);
    expect(wrapAnimationTime(-0.5, 2, true)).toBeCloseTo(1.5, 12);
    expect(wrapAnimationTime(2, 2, true)).toBeCloseTo(0, 12);
    expect(wrapAnimationTime(5, 2, false)).toBe(2);
    expect(wrapAnimationTime(-5, 2, false)).toBe(0);
    expect(wrapAnimationTime(0.7, 2, false)).toBe(0.7);
    expect(wrapAnimationTime(3, 0, true)).toBe(0);
    expect(wrapAnimationTime(3, 0, false)).toBe(0);
    expect(wrapAnimationTime(Number.NaN, 2, true)).toBe(0);
    expect(wrapAnimationTime(Number.POSITIVE_INFINITY, 2, false)).toBe(0);
    expect(wrapAnimationTime(1, Number.NaN, true)).toBe(0);
  });
});

// ── 2. evaluateAnimation：三种路径 × 三种插值 ─────────────────────────────────

describe('R4 evaluateAnimation：LINEAR / STEP / CUBICSPLINE', () => {
  it('LINEAR translation：t=0 / 中点 / 末帧精确；未动画的 rotation / scale 保持绑定值', () => {
    const samples = makeSampler([0, 2], [0, 0, 0, 4, 2, -2]);
    const anim = makeAnim([{ node: 0, path: 'translation', sampler: 0 }], [samples]);
    const trs = [trsIdentity()];
    trs[0].rotation = [0.1, 0.2, 0.3, 0.9];
    trs[0].scale = [2, 3, 4];

    expect(evaluateAnimation(anim, 0, trs, false)).toBe(0);
    expect(trs[0].translation).toEqual([0, 0, 0]);
    const applied = evaluateAnimation(anim, 1, trs, false);
    expect(applied).toBe(1);
    expect(trs[0].translation[0]).toBeCloseTo(2, 12);
    expect(trs[0].translation[1]).toBeCloseTo(1, 12);
    expect(trs[0].translation[2]).toBeCloseTo(-1, 12);
    evaluateAnimation(anim, 2, trs, false);
    expect(trs[0].translation).toEqual([4, 2, -2]);
    // 未动画属性保持绑定值
    expect(trs[0].rotation).toEqual([0.1, 0.2, 0.3, 0.9]);
    expect(trs[0].scale).toEqual([2, 3, 4]);
  });

  it('LINEAR rotation：四元数 slerp 最短弧（非 nlerp/线性）', () => {
    const s = Math.SQRT1_2;
    // 到 (0,0,s,-s) = 绕 -Z 转 90°（相对 identity 走最短弧），而不是绕 +Z 转 270°
    const anim = makeAnim(
      [{ node: 0, path: 'rotation', sampler: 0 }],
      [makeSampler([0, 2], [0, 0, 0, 1, 0, 0, s, -s])],
    );
    const trs = [trsIdentity()];
    evaluateAnimation(anim, 1, trs, false);
    const expected = [0, 0, -Math.sin(Math.PI / 8), Math.cos(Math.PI / 8)];
    for (let i = 0; i < 4; i++) expect(trs[0].rotation[i]).toBeCloseTo(expected[i], 6);
    // 反例：线性（nlerp 不翻号）中点 ≈ (0, 0, +0.9239, 0.3827) —— 本测试必须与它明显不同
    const nlerpZ = s / 2;
    const nlerpW = (1 - s) / 2;
    const len = Math.hypot(nlerpZ, nlerpW);
    expect(trs[0].rotation[2]).not.toBeCloseTo(nlerpZ / len, 2);
    expect(trs[0].rotation[3]).not.toBeCloseTo(nlerpW / len, 2);
    // 端点 = 关键帧（归一化后）
    evaluateAnimation(anim, 2, trs, false);
    expect(trs[0].rotation[2]).toBeCloseTo(s, 6);
    expect(trs[0].rotation[3]).toBeCloseTo(-s, 6);
  });

  it('STEP：区间内保持前一个关键帧值（含精确落在关键帧时刻）', () => {
    const anim = makeAnim(
      [{ node: 0, path: 'scale', sampler: 0 }],
      [makeSampler([0, 1, 2], [1, 1, 1, 2, 2, 2, 3, 3, 3], 'STEP')],
    );
    const trs = [trsIdentity()];
    evaluateAnimation(anim, 0, trs, false);
    expect(trs[0].scale).toEqual([1, 1, 1]);
    evaluateAnimation(anim, 0.999, trs, false);
    expect(trs[0].scale).toEqual([1, 1, 1]);
    evaluateAnimation(anim, 1, trs, false);
    expect(trs[0].scale).toEqual([2, 2, 2]);
    evaluateAnimation(anim, 1.5, trs, false);
    expect(trs[0].scale).toEqual([2, 2, 2]);
    evaluateAnimation(anim, 2, trs, false);
    expect(trs[0].scale).toEqual([3, 3, 3]);
  });

  it('CUBICSPLINE translation：Hermite 值逐式对账（t=0 / u=0.5 / 末帧），含 dt 非均匀', () => {
    // 关键帧：t=[0, 2]；triple 布局 = [inTangent, value, outTangent] × 2
    //   k0: in=(9,9,9) value=(0,0,0) out=(1,0,0)
    //   k1: in=(0,1,0) value=(4,0,0) out=(9,9,9)
    const output = [
      9, 9, 9,  0, 0, 0,  1, 0, 0,
      0, 1, 0,  4, 0, 0,  9, 9, 9,
    ];
    const anim = makeAnim(
      [{ node: 0, path: 'translation', sampler: 0 }],
      [makeSampler([0, 2], output, 'CUBICSPLINE')],
    );
    const trs = [trsIdentity()];
    evaluateAnimation(anim, 0, trs, false);
    expect(trs[0].translation).toEqual([0, 0, 0]);
    evaluateAnimation(anim, 2, trs, false);
    expect(trs[0].translation).toEqual([4, 0, 0]);
    evaluateAnimation(anim, 1, trs, false); // u = 0.5, dt = 2
    // 手工：h00=0.5, h10=0.125, h01=0.5, h11=-0.125
    // x = 0.5*0 + 0.125*2*1 + 0.5*4 + (-0.125)*2*0 = 2.25
    // y = 0.5*0 + 0.125*2*0 + 0.5*0 + (-0.125)*2*1 = -0.25
    expect(trs[0].translation[0]).toBeCloseTo(2.25, 12);
    expect(trs[0].translation[1]).toBeCloseTo(-0.25, 12);
    expect(trs[0].translation[2]).toBeCloseTo(0, 12);
    // 非均匀时间：t=[0, 1, 3] 时 dt=2 的区间 u = (2-1)/(3-1) = 0.5
    const anim2 = makeAnim(
      [{ node: 0, path: 'translation', sampler: 0 }],
      [makeSampler([0, 1, 3], [
        0, 0, 0,  0, 0, 0,  1, 0, 0,
        0, 0, 0,  1, 0, 0,  1, 0, 0,
        0, 0, 0,  5, 0, 0,  0, 0, 0,
      ], 'CUBICSPLINE')],
    );
    evaluateAnimation(anim2, 2, trs, false);
    // k=1→2, dt=2, u=0.5：x = 0.5*1 + 0.125*2*1 + 0.5*5 + (-0.125)*2*0 = 3.25
    expect(trs[0].translation[0]).toBeCloseTo(3.25, 12);
  });

  it('CUBICSPLINE rotation：逐分量 Hermite 后归一化（结果单位长度）', () => {
    const s = Math.SQRT1_2;
    const output = [
      0, 0, 0, 0,   0, 0, 0, 1,   0, 0, 0, 0,
      0, 0, 0, 0,   0, 0, s, s,   0, 0, 0, 0,
    ];
    const anim = makeAnim(
      [{ node: 0, path: 'rotation', sampler: 0 }],
      [makeSampler([0, 1], output, 'CUBICSPLINE')],
    );
    const trs = [trsIdentity()];
    evaluateAnimation(anim, 0.5, trs, false);
    const len = Math.hypot(...trs[0].rotation);
    expect(len).toBeCloseTo(1, 8);
    // 零切线 + 端点单位四元数 → 分量中点 (0,0,s/2,(1+s)/2) 归一化 = 绕 Z 22.5°
    expect(trs[0].rotation[2]).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(trs[0].rotation[3]).toBeCloseTo(Math.cos(Math.PI / 8), 6);
  });

  it('时间越界：非循环夹到 [0, duration]；循环取模（含负时间）；loop 透传返回值', () => {
    const anim = makeAnim(
      [{ node: 0, path: 'translation', sampler: 0 }],
      [makeSampler([0, 2], [0, 0, 0, 4, 0, 0])],
    );
    const trs = [trsIdentity()];
    evaluateAnimation(anim, 99, trs, false);
    expect(trs[0].translation[0]).toBeCloseTo(4, 12);
    evaluateAnimation(anim, -3, trs, false);
    expect(trs[0].translation[0]).toBeCloseTo(0, 12);
    // loop：2.5 → 0.5（= 1/4 处）
    expect(evaluateAnimation(anim, 2.5, trs, true)).toBeCloseTo(0.5, 12);
    expect(trs[0].translation[0]).toBeCloseTo(1, 12);
    // loop：负时间 -0.5 → 1.5（= 3/4 处）
    expect(evaluateAnimation(anim, -0.5, trs, true)).toBeCloseTo(1.5, 12);
    expect(trs[0].translation[0]).toBeCloseTo(3, 12);
  });

  it('退化输入：零时长 / 相邻关键帧时间相同 / 空 sampler / 越界节点 都不除零、不 NaN', () => {
    // 时间轴全 0：始终取首关键帧
    const zeroDur = makeAnim(
      [{ node: 0, path: 'translation', sampler: 0 }],
      [makeSampler([0, 0], [1, 2, 3, 9, 9, 9])],
    );
    const trs = [trsIdentity()];
    expect(evaluateAnimation(zeroDur, 5, trs, false)).toBe(0);
    expect(trs[0].translation).toEqual([1, 2, 3]);
    expect(trs[0].translation.every(Number.isFinite)).toBe(true);
    // 中间重复时刻 [0, 1, 1, 2]：t=1 取「≤ t 的最后一个关键帧」为区间起点（u=0 → 该帧值），不 NaN
    const dupTimes = makeAnim(
      [{ node: 0, path: 'translation', sampler: 0 }],
      [makeSampler([0, 1, 1, 2], [0, 0, 0, 2, 0, 0, 3, 0, 0, 5, 0, 0])],
    );
    evaluateAnimation(dupTimes, 1, trs, false);
    expect(trs[0].translation[0]).toBeCloseTo(3, 12);
    expect(trs[0].translation.every(Number.isFinite)).toBe(true);
    // 空 sampler / 越界节点：跳过且不抛
    const empty = makeAnim([{ node: 7, path: 'scale', sampler: 0 }, { node: 0, path: 'scale', sampler: 1 }], [makeSampler([], []), makeSampler([], [])]);
    const before = trs[0].scale.slice();
    expect(() => evaluateAnimation(empty, 1, trs, false)).not.toThrow();
    expect(trs[0].scale).toEqual(before);
  });

  it('weights（形变）通道：忽略且每个动画只 warn 一次；其它 TRS 通道照常生效', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const anim = makeAnim(
      [
        { node: 0, path: 'weights', sampler: 0 },
        { node: 0, path: 'translation', sampler: 1 },
      ],
      [
        makeSampler([0, 1], [0, 1], 'LINEAR'),
        makeSampler([0, 1], [0, 0, 0, 4, 0, 0]),
      ],
    );
    const trs = [trsIdentity()];
    evaluateAnimation(anim, 0.5, trs, false);
    evaluateAnimation(anim, 0.75, trs, false);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0][0])).toContain('weights');
    expect(trs[0].translation[0]).toBeCloseTo(3, 12);
    // 另一条动画对象各自 warn 一次（WeakSet 按动画计）
    const anim2 = makeAnim([{ node: 0, path: 'weights', sampler: 0 }], [makeSampler([0, 1], [0, 1])]);
    evaluateAnimation(anim2, 0, trs, false);
    expect(warn).toHaveBeenCalledTimes(2);
  });
});

// ── 3. GltfLoader：节点表 / 动画表 / nodeIndex 解析 ───────────────────────────

/** 2 节点（父 0 → 子 1 带 mesh）+ 一条动画（node0 rotation + node1 translation）的最小 GLB。 */
function buildAnimGlb(): ArrayBuffer {
  const pos = f32Bytes([0, 0, 0]);
  const times = f32Bytes([0, 2]);
  const rot = f32Bytes([0, 0, 0, 1, 0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  const trans = f32Bytes([0, 2, 0, 0, 4, 0]);
  const { bin, views } = packParts([pos, times, rot, trans]);
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [
      { name: 'parent', translation: [1, 0, 0], children: [1] },
      { name: 'child', mesh: 0, translation: [0, 2, 0] },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' },
      { bufferView: 1, componentType: 5126, count: 2, type: 'SCALAR' },
      { bufferView: 2, componentType: 5126, count: 2, type: 'VEC4' },
      { bufferView: 3, componentType: 5126, count: 2, type: 'VEC3' },
    ],
    bufferViews: views.map((v) => ({ buffer: 0, byteOffset: v.byteOffset, byteLength: v.byteLength })),
    buffers: [{ byteLength: bin.length }],
    animations: [{
      name: 'spin',
      channels: [
        { sampler: 0, target: { node: 0, path: 'rotation' } },
        { sampler: 1, target: { node: 1, path: 'translation' } },
      ],
      samplers: [
        { input: 1, output: 2, interpolation: 'LINEAR' },
        { input: 1, output: 3 },
      ],
    }],
  };
  return buildGlb(json, bin);
}

describe('R4 GltfLoader：nodes / animations / nodeIndex（无动画 glb 零变化）', () => {
  it('解析节点表（原序 TRS / children / mesh）与动画（channels / samplers / Float32Array 值 / 缺省 LINEAR）', async () => {
    const model = await GltfLoader.parseGlbBuffer(buildAnimGlb());
    expect(model.nodes).toBeDefined();
    expect(model.nodes).toHaveLength(2);
    expect(model.nodes![0]).toMatchObject({
      index: 0, name: 'parent', children: [1], translation: [1, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1],
    });
    expect(model.nodes![1]).toMatchObject({
      index: 1, name: 'child', children: [], translation: [0, 2, 0], mesh: 0,
    });
    expect(model.animations).toBeDefined();
    expect(model.animations).toHaveLength(1);
    const anim = model.animations![0];
    expect(anim.name).toBe('spin');
    expect(anim.channels).toEqual([
      { node: 0, path: 'rotation', sampler: 0 },
      { node: 1, path: 'translation', sampler: 1 },
    ]);
    expect(anim.samplers).toHaveLength(2);
    expect(anim.samplers[0].interpolation).toBe('LINEAR');
    expect(anim.samplers[1].interpolation).toBe('LINEAR'); // 缺省 LINEAR
    expect(Array.from(anim.samplers[0].input)).toEqual([0, 2]);
    expect(Array.from(anim.samplers[0].output).map((v) => Math.round(v * 1e6) / 1e6))
      .toEqual([0, 0, 0, 1, 0, 0, 0.707107, 0.707107]);
    expect(Array.from(anim.samplers[1].output)).toEqual([0, 2, 0, 0, 4, 0]);
    // 初始世界矩阵（nodeMatrix）= 父 × 子 = 平移 (1,2,0)；nodeIndex 指向所属节点
    expect(model.primitives).toHaveLength(1);
    expect(model.primitives[0].nodeIndex).toBe(1);
    const m = model.primitives[0].nodeMatrix;
    expect([m[12], m[13], m[14]]).toEqual([1, 2, 0]);
    // 解析结果可直接交给 evaluateAnimation（端到端对账）
    const trs = model.nodes!.map((n) => ({
      translation: [...n.translation] as [number, number, number],
      rotation: [...n.rotation] as [number, number, number, number],
      scale: [...n.scale] as [number, number, number],
    }));
    evaluateAnimation(anim, 1, trs, false);
    expect(trs[1].translation[0]).toBeCloseTo(0, 12);
    expect(trs[1].translation[1]).toBeCloseTo(3, 12);
  });

  it('STEP / 非法插值（warn + 回退 LINEAR）/ weights 通道保留', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const pos = f32Bytes([0, 0, 0]);
    const times = f32Bytes([0, 1]);
    const transStep = f32Bytes([0, 0, 0, 1, 0, 0]);
    const transLinear = f32Bytes(new Array(18).fill(0));
    const weights = f32Bytes([0, 1]);
    const { bin, views } = packParts([pos, times, transStep, transLinear, weights]);
    const json = {
      asset: { version: '2.0' },
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' },
        { bufferView: 1, componentType: 5126, count: 2, type: 'SCALAR' },
        { bufferView: 2, componentType: 5126, count: 2, type: 'VEC3' },
        { bufferView: 3, componentType: 5126, count: 2, type: 'VEC3' },
        { bufferView: 4, componentType: 5126, count: 2, type: 'SCALAR' },
      ],
      bufferViews: views.map((v) => ({ buffer: 0, byteOffset: v.byteOffset, byteLength: v.byteLength })),
      buffers: [{ byteLength: bin.length }],
      animations: [{
        channels: [
          { sampler: 0, target: { node: 0, path: 'translation' } },
          { sampler: 1, target: { node: 0, path: 'scale' } },
          { sampler: 2, target: { node: 0, path: 'weights' } },
          { sampler: 0, target: { node: 0, path: 'bogus' } },
        ],
        samplers: [
          { input: 1, output: 2, interpolation: 'STEP' },
          { input: 1, output: 3, interpolation: 'WEIRD' },
          { input: 1, output: 4 },
        ],
      }],
    };
    const model = await GltfLoader.parseGlbBuffer(buildGlb(json, bin));
    const anim = model.animations![0];
    expect(anim.samplers.map((s) => s.interpolation)).toEqual(['STEP', 'LINEAR', 'LINEAR']);
    expect(anim.channels.map((c) => c.path)).toEqual(['translation', 'scale', 'weights']);
    expect(warn).toHaveBeenCalledTimes(2); // 非法插值 1 次 + 非法 path 1 次
  });

  it('CUBICSPLINE：loader 保留插值、按 3×keyframe 布局读 output（accessor count = 3 × input count），evaluateAnimation 端到端 Hermite 对账', async () => {
    const pos = f32Bytes([0, 0, 0]);
    const times = f32Bytes([0, 2]);
    // glTF 规范：CUBICSPLINE 每关键帧 3 个 VEC3 = [inTangent, value, outTangent]；2 帧 → 6 个 VEC3（18 float）
    const transCubic = f32Bytes([
      9, 9, 9,   0, 0, 0,   1, 0, 0,   // k0: in=(9,9,9) value=(0,0,0) out=(1,0,0)
      0, 1, 0,   4, 0, 0,   9, 9, 9,   // k1: in=(0,1,0) value=(4,0,0) out=(9,9,9)
    ]);
    const { bin, views } = packParts([pos, times, transCubic]);
    const json = {
      asset: { version: '2.0' },
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' },
        { bufferView: 1, componentType: 5126, count: 2, type: 'SCALAR' },
        { bufferView: 2, componentType: 5126, count: 6, type: 'VEC3' }, // 3 × input count
      ],
      bufferViews: views.map((v) => ({ buffer: 0, byteOffset: v.byteOffset, byteLength: v.byteLength })),
      buffers: [{ byteLength: bin.length }],
      animations: [{
        channels: [{ sampler: 0, target: { node: 0, path: 'translation' } }],
        samplers: [{ input: 1, output: 2, interpolation: 'CUBICSPLINE' }],
      }],
    };
    const model = await GltfLoader.parseGlbBuffer(buildGlb(json, bin));
    const anim = model.animations![0];
    expect(anim.samplers[0].interpolation).toBe('CUBICSPLINE');
    expect(Array.from(anim.samplers[0].input)).toEqual([0, 2]);
    expect(Array.from(anim.samplers[0].output)).toEqual([
      9, 9, 9, 0, 0, 0, 1, 0, 0,
      0, 1, 0, 4, 0, 0, 9, 9, 9,
    ]);
    const trs = model.nodes!.map((n) => ({
      translation: [...n.translation] as [number, number, number],
      rotation: [...n.rotation] as [number, number, number, number],
      scale: [...n.scale] as [number, number, number],
    }));
    // t=0 取 k0 的 value（跳过 inTangent）；t=2 取 k1 的 value
    evaluateAnimation(anim, 0, trs, false);
    expect(trs[0].translation).toEqual([0, 0, 0]);
    evaluateAnimation(anim, 2, trs, false);
    expect(trs[0].translation).toEqual([4, 0, 0]);
    // t=1：u=0.5、dt=2 → x = 0.5*0 + 0.125*2*1 + 0.5*4 + (-0.125)*2*0 = 2.25；y = -0.125*2*1 = -0.25
    evaluateAnimation(anim, 1, trs, false);
    expect(trs[0].translation[0]).toBeCloseTo(2.25, 12);
    expect(trs[0].translation[1]).toBeCloseTo(-0.25, 12);
    expect(trs[0].translation[2]).toBe(0);
  });

  it('零回归：无动画 glb（buildMinimalGlb）不出现 animations 字段，nodeMatrix / 顶点 / 索引不变，零 warn', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const model = await GltfLoader.parseGlbBuffer(buildMinimalGlb());
    expect(model.animations).toBeUndefined();
    expect(model.nodes).toHaveLength(1);
    expect(model.nodes![0].index).toBe(0);
    const p = model.primitives[0];
    expect(p.nodeIndex).toBe(0);
    expect(p.vertices.length).toBe(8);
    expect(Array.from(p.vertices.subarray(0, 3))).toEqual([0, 0, 0]);
    expect(Array.from(p.vertices.subarray(6, 8))).toEqual([0, 0]);
    expect(p.indices).toEqual(new Uint32Array([0]));
    expect(Array.from(p.nodeMatrix)).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(warn).not.toHaveBeenCalled();
  });

  it('节点 matrix 优先于 TRS（matrix 原样保留为 Float32Array；TRS 缺省仍填规范缺省值）', async () => {
    const glb = buildGlb({
      asset: { version: '2.0' },
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, matrix: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 3, 4, 5, 1] }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 12 }],
      buffers: [{ byteLength: 12 }],
    }, f32Bytes([1, 2, 3]));
    const model = await GltfLoader.parseGlbBuffer(glb);
    const node = model.nodes![0];
    expect(node.matrix).toBeInstanceOf(Float32Array);
    expect(Array.from(node.matrix!)).toEqual([2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 3, 4, 5, 1]);
    expect(node.translation).toEqual([0, 0, 0]);
    expect(node.rotation).toEqual([0, 0, 0, 1]);
    expect(node.scale).toEqual([1, 1, 1]);
    const m = model.primitives[0].nodeMatrix;
    expect([m[0], m[5], m[10], m[12], m[13], m[14]]).toEqual([2, 2, 2, 3, 4, 5]);
  });
});
