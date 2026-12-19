import { afterEach, describe, expect, it, vi } from 'vitest';
import { Model } from '../../src/scene/Model';
import type { ModelSceneHost, PreFrameUpdater } from '../../src/scene/Model';
import type { Primitive } from '../../src/scene/Primitive';
import { buildGlb, buildMinimalGlb, f32Bytes, packParts } from '../loader/helpers';

/**
 * W3 · R4：Model 节点动画（playAnimation / pauseAnimation / updateAnimation）。
 *
 * 契约：
 *  - `animations` = [{ name, duration }]；`playAnimation(index|name, { loop, speed, startTime })`
 *    播放时向 host 的可选 `addPreFrameUpdater` 注册逐帧回调，`pauseAnimation` / `destroy` 摘除；
 *  - `updateAnimation(t)`：本地时间 = wrap(startTime + t·speed)，重算受影响节点子树 →
 *    `prim.modelMatrix = modelMatrix × scale × world[nodeIndex]`（与 CPU 期望 ≤ 1e-6）；
 *  - 父节点旋转带动子节点；loop 取模（t=T 回到 t=0 姿态，闭合）；非循环夹到末帧；
 *  - `fromGltfAsync({ animation })` 自动播放；无动画模型：`playAnimation` 返回 false、不注册回调、
 *    静态 nodeMatrix 路径零变化。
 */

// node 环境无 WebGPU 全局枚举（先例：tests/scene/modelPbr.spec.ts）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { VERTEX: 1, INDEX: 2, UNIFORM: 4, COPY_DST: 8, COPY_SRC: 16 };
g.GPUTextureUsage ??= { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

interface RecordingHost extends ModelSceneHost {
  _context: unknown;
  opaque: Primitive[];
  transparent: Primitive[];
  updaters: PreFrameUpdater[];
}
interface ModelInternals { _primitives: Primitive[] }

function stubHost(): RecordingHost {
  const device = {
    createBuffer: () => ({ label: '', destroy() { /* stub */ } }),
    createTexture: (d: { label?: string }) => ({ label: d.label ?? '', createView: () => ({}), destroy() { /* stub */ } }),
    queue: { writeTexture() { /* stub */ }, copyExternalImageToTexture() { /* stub */ } },
  };
  const host = {
    _context: { device, writeBuffer() { /* stub */ }, createSampler: () => ({}) },
    opaque: [],
    transparent: [],
    updaters: [],
    addPrimitive(p: Primitive) { host.opaque.push(p); },
    addTransparentPrimitive(p: Primitive) { host.transparent.push(p); },
    primitives: { remove() { /* stub */ } },
    addPreFrameUpdater(fn: PreFrameUpdater) {
      if (!host.updaters.includes(fn)) host.updaters.push(fn);
    },
    removePreFrameUpdater(fn: PreFrameUpdater) {
      const i = host.updaters.indexOf(fn);
      if (i >= 0) host.updaters.splice(i, 1);
    },
  } as RecordingHost;
  return host;
}

afterEach(() => {
  vi.restoreAllMocks();
});

/** 父节点 0（平移 (1,0,0)，rotation 通道 0→90° 绕 Z，2 s）+ 子节点 1（mesh，translation 通道 (0,2,0)→(0,4,0)）。 */
function animatedGlb(): ArrayBuffer {
  const pos = f32Bytes([0, 0, 0, 1, 0, 0, 0, 1, 0]);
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
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: 5126, count: 2, type: 'SCALAR' },
      { bufferView: 2, componentType: 5126, count: 2, type: 'VEC4' },
      { bufferView: 3, componentType: 5126, count: 2, type: 'VEC3' },
    ],
    bufferViews: views.map((v) => ({ buffer: 0, byteOffset: v.byteOffset, byteLength: v.byteLength })),
    buffers: [{ byteLength: bin.length }],
    animations: [
      {
        name: 'spin',
        channels: [
          { sampler: 0, target: { node: 0, path: 'rotation' } },
          { sampler: 1, target: { node: 1, path: 'translation' } },
        ],
        samplers: [
          { input: 1, output: 2, interpolation: 'LINEAR' },
          { input: 1, output: 3, interpolation: 'LINEAR' },
        ],
      },
      {
        name: 'noop',
        channels: [{ sampler: 0, target: { node: 1, path: 'scale' } }],
        samplers: [{ input: 1, output: 3, interpolation: 'LINEAR' }],
      },
    ],
  };
  return buildGlb(json, bin);
}

async function loadAnimated(host: RecordingHost, animation?: number | string): Promise<Model> {
  const url = URL.createObjectURL(new Blob([animatedGlb()]));
  return Model.fromGltfAsync(animation !== undefined ? { url, scene: host, animation } : { url, scene: host });
}
const primsOf = (model: Model): Primitive[] => (model as unknown as ModelInternals)._primitives;
const translationOf = (p: Primitive): [number, number, number] => {
  const v = p.modelMatrix.values;
  return [v[12], v[13], v[14]];
};
const expectClose = (a: number, b: number, tol = 1e-6, msg = ''): void => {
  expect(Math.abs(a - b), `${msg} ${a} vs ${b}`).toBeLessThanOrEqual(tol);
};

describe('R4 Model 动画：animations 元数据 / play / pause / updateAnimation / 逐帧回调', () => {
  it('animations 元数据：name + duration；初始 prim.modelMatrix = 父 × 子 静态世界矩阵', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    expect(model.animations).toEqual([{ name: 'spin', duration: 2 }, { name: 'noop', duration: 2 }]);
    expect(model.activeAnimationIndex).toBe(-1);
    expect(model.animationTime).toBe(0);
    expect(model.animationPlaying).toBe(false);
    expect(host.updaters).toHaveLength(0);
    const [prim] = primsOf(model);
    expect(translationOf(prim)).toEqual([1, 2, 0]);
  });

  it("playAnimation('spin')：注册逐帧回调、t=0 姿态 = 初始；updateAnimation(1)：父转 45° 带动子节点（CPU 期望 ≤ 1e-6）", async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    expect(model.playAnimation('spin')).toBe(true);
    expect(model.animationPlaying).toBe(true);
    expect(model.activeAnimationIndex).toBe(0);
    expect(host.updaters).toHaveLength(1);
    const [prim] = primsOf(model);
    expect(translationOf(prim)).toEqual([1, 2, 0]);   // playAnimation 立即求值 t=0

    model.updateAnimation(1);
    expect(model.animationTime).toBe(1);
    // world = T(1,0,0)·Rz(45°)·T(0,3,0)：平移 = (1 − 3·sin45°, 3·cos45°, 0)，旋转列 0 = (cos45°, sin45°)
    const s45 = Math.SQRT1_2;
    const [tx, ty, tz] = translationOf(prim);
    expectClose(tx, 1 - 3 * s45, 1e-6, 'tx');
    expectClose(ty, 3 * s45, 1e-6, 'ty');
    expectClose(tz, 0, 1e-6, 'tz');
    expectClose(prim.modelMatrix.values[0], s45, 1e-6, 'm00');
    expectClose(prim.modelMatrix.values[1], s45, 1e-6, 'm10');

    // loop：t = 2（整周期）回到 t=0 姿态；t = 2.5 等价 t = 0.5
    model.updateAnimation(2);
    expect(model.animationTime).toBe(0);
    expect(translationOf(prim)).toEqual([1, 2, 0]);
    model.updateAnimation(2.5);
    expect(model.animationTime).toBe(0.5);
    model.updateAnimation(0.5);
    const atHalf = translationOf(prim);
    model.updateAnimation(2.5);
    expect(translationOf(prim)).toEqual(atHalf);
  });

  it('逐帧回调：首帧只建立时间基准，之后按帧间增量推进（100 → 101 → 101.5）', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    model.playAnimation(0);
    const tick = host.updaters[0];
    expect(tick).toBeTypeOf('function');
    tick(100);                                    // 基准
    expect(model.animationTime).toBe(0);
    tick(101);                                    // +1 s
    expect(model.animationTime).toBe(1);
    tick(101.5);                                  // +0.5 s
    expect(model.animationTime).toBe(1.5);
    tick(101.2);                                  // 倒退帧：忽略
    expect(model.animationTime).toBe(1.5);
    tick(Number.NaN);                             // 非有限：忽略
    expect(model.animationTime).toBe(1.5);
  });

  it('非循环：t ≥ duration 夹到末帧并自动暂停（animationPlaying=false、摘回调）；负时间夹到 0', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    model.playAnimation(0, { loop: false });
    expect(host.updaters).toHaveLength(1);
    const [prim] = primsOf(model);
    model.updateAnimation(5);
    expect(model.animationTime).toBe(2);
    expect(model.animationPlaying).toBe(false); // 播到末帧自动暂停（R5）
    expect(host.updaters).toHaveLength(0);
    // 末帧：父转 90°、子平移 (0,4,0) → world 平移 = (1 − 4, 0, 0)
    expect(translationOf(prim)[0]).toBeCloseTo(-3, 6);
    expect(translationOf(prim)[1]).toBeCloseTo(0, 6);
    model.updateAnimation(-1);
    expect(model.animationTime).toBe(0);
    expect(translationOf(prim)).toEqual([1, 2, 0]);
  });

  it('切动画复位节点 TRS（R3）：通道集合不同的两条动画切换后，未驱动通道回到静态姿态', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    const [prim] = primsOf(model);
    model.playAnimation('spin');
    model.updateAnimation(1);
    // spin 驱动父旋转 45° + 子平移 (0,3,0)：先确认动画确实改动了静态矩阵 / 平移
    expectClose(prim.modelMatrix.values[0], Math.SQRT1_2, 1e-6, 'spun m00');
    expect(translationOf(prim)[0]).toBeLessThan(0.9);

    // noop 只驱动子节点 scale，不碰父节点 rotation / 子节点 translation → 切过去必须回到静态姿态
    expect(model.playAnimation('noop')).toBe(true);
    expect(model.activeAnimationIndex).toBe(1);
    expect(model.animationTime).toBe(0);
    // 父平移 (1,0,0) + 子平移 (0,2,0) → world 平移 (1,2,0)；父旋转复位为 identity：
    // 列 1 = 父R × (0, scale.y, 0) = (0, 2, 0)（若残留 45° 旋转则 m[4] ≈ −1.414、m[5] ≈ 1.414）。
    expect(translationOf(prim)).toEqual([1, 2, 0]);
    expectClose(prim.modelMatrix.values[4], 0, 1e-6, 'reset m01');
    expectClose(prim.modelMatrix.values[5], 2, 1e-6, 'reset m11');

    // 切回 spin：t=0 仍是静态姿态（不复用上条动画的残留 TRS）
    expect(model.playAnimation('spin')).toBe(true);
    expect(translationOf(prim)).toEqual([1, 2, 0]);
    expectClose(prim.modelMatrix.values[4], 0, 1e-6, 'spin0 m01');
    expectClose(prim.modelMatrix.values[5], 1, 1e-6, 'spin0 m11');
    model.pauseAnimation();
  });

  it('destroy 后：playAnimation 返回 false、不注册逐帧回调（R5 生命周期守卫）', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    model.destroy();
    expect(model.playAnimation(0)).toBe(false);
    expect(model.animationPlaying).toBe(false);
    expect(host.updaters).toHaveLength(0);
    expect(() => model.destroy()).not.toThrow(); // 幂等
  });

  it('speed / startTime：本地时间 = wrap(startTime + t·speed)', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    model.playAnimation('spin', { speed: 2, startTime: 0.5 });
    model.updateAnimation(0.25);
    expect(model.animationTime).toBeCloseTo(1.0, 12);
    model.updateAnimation(0.75);              // 0.5 + 1.5 = 2.0 → loop → 0
    expect(model.animationTime).toBe(0);
    // speed = 0：冻结在 startTime
    model.playAnimation('spin', { speed: 0, startTime: 1 });
    model.updateAnimation(10);
    expect(model.animationTime).toBe(1);
  });

  it('pauseAnimation：摘除逐帧回调、animationPlaying=false；手动 updateAnimation 仍生效；再 play 重新注册', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    model.playAnimation(0);
    expect(host.updaters).toHaveLength(1);
    model.pauseAnimation();
    expect(host.updaters).toHaveLength(0);
    expect(model.animationPlaying).toBe(false);
    model.updateAnimation(1.5);
    expect(model.animationTime).toBe(1.5);
    model.playAnimation(0);
    expect(host.updaters).toHaveLength(1);
    expect(model.animationPlaying).toBe(true);
    expect(model.animationTime).toBe(0);     // 重新播放从 startTime 起算
    model.pauseAnimation();
  });

  it('按名字找不到 / 下标越界：返回 false 并 warn，模型不受影响（不注册回调）', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    expect(model.playAnimation('nope')).toBe(false);
    expect(model.playAnimation(7)).toBe(false);
    expect(model.playAnimation(1.5)).toBe(false);
    expect(model.activeAnimationIndex).toBe(-1);
    expect(host.updaters).toHaveLength(0);
    expect(warn).toHaveBeenCalledTimes(3);
    // 按下标 / 名字都能命中第二条
    expect(model.playAnimation(1)).toBe(true);
    expect(model.activeAnimationIndex).toBe(1);
    model.pauseAnimation();
    expect(model.playAnimation('noop')).toBe(true);
    expect(model.activeAnimationIndex).toBe(1);
    model.pauseAnimation();
  });

  it('动画姿态上改 scale / modelMatrix 仍成立：modelMatrix × scale × 当前节点世界矩阵', async () => {
    const host = stubHost();
    const model = await loadAnimated(host);
    model.playAnimation(0);
    model.updateAnimation(1);
    const [prim] = primsOf(model);
    const before = translationOf(prim);
    model.scale = 2;
    const after = translationOf(prim);
    expectClose(after[0], 2 * before[0], 1e-6);
    expectClose(after[1], 2 * before[1], 1e-6);
    // 改 modelMatrix（平移 +1 x）后 applyModelMatrix：动画世界矩阵照常叠加
    model.modelMatrix.values[12] += 1;
    model.applyModelMatrix();
    expectClose(translationOf(prim)[0], 2 * before[0] + 1, 1e-6);
  });

  it('fromGltfAsync({ animation })：载入后自动播放（已注册回调、t=0 姿态）；destroy 摘除回调并清空动画状态', async () => {
    const host = stubHost();
    const model = await loadAnimated(host, 'spin');
    expect(model.animationPlaying).toBe(true);
    expect(model.activeAnimationIndex).toBe(0);
    expect(host.updaters).toHaveLength(1);
    const [prim] = primsOf(model);
    expect(translationOf(prim)).toEqual([1, 2, 0]);
    model.destroy();
    expect(host.updaters).toHaveLength(0);
    expect(model.animationPlaying).toBe(false);
    expect(model.animations).toEqual([]);
    expect(model.activeAnimationIndex).toBe(-1);
    // 找不到的 animation 选项：warn 并忽略，模型照常加载
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const host2 = stubHost();
    const m2 = await loadAnimated(host2, 'missing');
    expect(warn).toHaveBeenCalledTimes(1);
    expect(host2.updaters).toHaveLength(0);
    expect(primsOf(m2)).toHaveLength(1);
  });

  it('无动画模型：animations 为空、playAnimation 返回 false、不注册回调、静态 nodeMatrix 路径不变', async () => {
    const host = stubHost();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const url = URL.createObjectURL(new Blob([buildMinimalGlb()]));
    const model = await Model.fromGltfAsync({ url, scene: host, animation: 0 });
    expect(model.animations).toEqual([]);
    expect(host.updaters).toHaveLength(0);
    expect(model.playAnimation(0)).toBe(false);
    model.updateAnimation(3);
    expect(model.animationTime).toBe(3);
    const [prim] = primsOf(model);
    expect(Array.from(prim.modelMatrix.values)).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(host.updaters).toHaveLength(0);
    expect(warn).toHaveBeenCalledTimes(2); // animation: 0 自动播放 1 次 + 手动 1 次
  });

  it('host 不提供 addPreFrameUpdater（旧 ModelSceneHost 桩）：播放不报错、warn 一次、手动 updateAnimation 照常', async () => {
    const host = stubHost();
    delete (host as Partial<RecordingHost>).addPreFrameUpdater;
    delete (host as Partial<RecordingHost>).removePreFrameUpdater;
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const model = await loadAnimated(host);
    expect(model.playAnimation(0)).toBe(true);
    expect(host.updaters).toHaveLength(0);
    expect(warn).toHaveBeenCalledTimes(1); // 缺 addPreFrameUpdater 只提醒一次
    expect(model.playAnimation(0)).toBe(true);
    expect(warn).toHaveBeenCalledTimes(1); // 再播不重复刷屏
    model.updateAnimation(1);
    expect(model.animationTime).toBe(1);
    expect(() => model.pauseAnimation()).not.toThrow();
    expect(() => model.destroy()).not.toThrow();
  });
});
