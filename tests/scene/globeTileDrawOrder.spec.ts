import { afterEach, describe, expect, it, vi } from 'vitest';
import { Globe, compareTileKeys } from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { TileKey } from '../../src/imagery/TileKey';
import { TileTextureCache } from '../../src/imagery/TileTextureCache';
import { Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';

/**
 * globeTileDrawOrder.spec.ts – 影像瓦片绘制顺序与上传时序无关（P2-21 根因修复）。
 *
 * 背景：`_tilePrimitives` 是 Map，迭代顺序 = 插入顺序 = 瓦片纹理上传完成的先后。
 * 相邻瓦片在公共边上有亚像素级重叠，落在像素中心的那个像素由「谁后画谁赢」决定
 * （真机实测：人为重排该 Map 即可任意翻转 (1125, y) 处的像素；同页重渲染逐位
 * 确定）。结果：grid 时钟 + 完成门下仍按网络时序出现两种稳定画面（固定位置 1px
 * 残差，12~24 次独立录制里约 1/6）。修复后绘制顺序固定为 tile key 升序。
 *
 * a–d：node 环境无 WebGPU，mock Primitive + 记录型 pass（照 globePickSet.spec.ts）。
 * e–f：真实同步路径——真 `Globe.update()` 链路 + 桩影像层 + 真 Primitive（搭台照
 * globeImagerySkipReset.spec.ts），专门保护「顺序缓存何时作废」。
 *
 * 覆盖：
 *   a. 插入顺序不同 → 绘制顺序相同（key 升序）；
 *   b. 拾取用的 tilePrimitives 与 drawTiles 同序；
 *   c. 顺序缓存：集合变大后（绕过 sync 直接注入）仍能跟上；
 *   d. compareTileKeys 是稳定的全序（反对称、相等才为 0、与 Array.sort 结果一致）；
 *   e. 同 key 换纹理重建（Map 大小不变，长度守卫管不到）→ 画的是新图元、旧图元不再被画；
 *   f. 绘制后直接从 Map 删一块（绕过 sync，没人置空缓存）→ 下一次绘制不含它。
 */

function mockPrimitive(label: string): Primitive {
  return {
    label,
    drawOpaque(pass: GPURenderPassEncoder) {
      (pass as unknown as { draw(l: string): void }).draw(label);
    },
  } as unknown as Primitive;
}
function makePassRecorder() {
  const drawn: string[] = [];
  const pass = { draw(label: string) { drawn.push(label); } } as unknown as GPURenderPassEncoder;
  return { drawn, pass };
}
function inject(globe: Globe, labels: string[]): void {
  const g = globe as unknown as Record<string, { set(k: string, v: unknown): void }>;
  for (const label of labels) g._tilePrimitives.set(label, { primitive: mockPrimitive(label), texture: {} });
}
function labelsOf(primitives: Primitive[]): string[] {
  return primitives.map((p) => (p as unknown as { label: string }).label);
}
const KEYS = ['18/214372/107733', '18/214370/107731', '18/214371/107732', '18/214372/107731', '18/214370/107733', '2/0/0'];
const SORTED = [...KEYS].sort(compareTileKeys);

describe('影像瓦片绘制顺序与上传时序无关（P2-21）', () => {
  it('a. 任意插入顺序 → drawTiles 的影像绘制顺序都是 key 升序', () => {
    const orders = [KEYS, [...KEYS].reverse(), ['2/0/0', ...KEYS.slice(1), KEYS[0]]];
    for (const order of orders) {
      const globe = new Globe({ device: {} } as never);
      inject(globe, order);
      const { drawn, pass } = makePassRecorder();
      globe.drawTiles(pass, {} as GPUBindGroup);
      expect(drawn, `插入顺序 ${order.join(' ')}`).toEqual(SORTED);
    }
  });

  it('b. 拾取用的 tilePrimitives 与 drawTiles 同序', () => {
    const globe = new Globe({ device: {} } as never);
    inject(globe, [...KEYS].reverse());
    const { drawn, pass } = makePassRecorder();
    globe.drawTiles(pass, {} as GPUBindGroup);
    expect(labelsOf(globe.tilePrimitives)).toEqual(drawn);
  });

  it('c. 顺序缓存：绘制后再往 Map 里加一块（绕过 sync）→ 下一次绘制包含它且仍有序', () => {
    const globe = new Globe({ device: {} } as never);
    inject(globe, ['18/214370/107731', '18/214372/107733']);
    const first = makePassRecorder();
    globe.drawTiles(first.pass, {} as GPUBindGroup);
    expect(first.drawn).toEqual(['18/214370/107731', '18/214372/107733']);
    inject(globe, ['18/214371/107732']);   // 应排到两者之间
    const second = makePassRecorder();
    globe.drawTiles(second.pass, {} as GPUBindGroup);
    expect(second.drawn).toEqual(['18/214370/107731', '18/214371/107732', '18/214372/107733']);
  });

  it('d. compareTileKeys 是稳定的全序', () => {
    expect(compareTileKeys('a', 'a')).toBe(0);
    for (let i = 0; i < KEYS.length; i++) {
      for (let j = 0; j < KEYS.length; j++) {
        const s = Math.sign(compareTileKeys(KEYS[i], KEYS[j]));
        const r = Math.sign(compareTileKeys(KEYS[j], KEYS[i]));
        expect(s === -r || (s === 0 && r === 0), `${KEYS[i]} vs ${KEYS[j]}：反对称`).toBe(true);
        // 与 String 的默认序一致（< / >）
        expect(s).toBe(KEYS[i] < KEYS[j] ? -1 : KEYS[i] > KEYS[j] ? 1 : 0);
      }
    }
    // 传递性（样本集）：排序结果与任意起点无关
    expect([...KEYS].sort(compareTileKeys)).toEqual(SORTED);
    expect(([...KEYS].reverse() as string[]).sort(compareTileKeys)).toEqual(SORTED);
  });
});

// ── e / f：真实同步路径（真 Globe.update 链路 + 桩影像层 + 真 Primitive） ─────────────
// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，补桩即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

const EARTH = 6378137.0;
/** key 升序在前 / 在后的两块影像瓦片（照 globeImagerySkipReset.spec 的两块）。 */
const KEY_SMALL = new TileKey(12, 1251, 2419);
const KEY_LARGE = new TileKey(12, 3322, 1676);
const ASCENDING = [KEY_SMALL.key, KEY_LARGE.key];
/** 管线桩：图元创建末尾要 buildOpaqueBindGroup（取 layout）。 */
const PIPELINE = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;

interface TileEntry { primitive: Primitive; texture: GPUTexture }
interface GlobeInternals {
  _tilePrimitives: Map<string, TileEntry>;
  _imageryDrawOrder: Array<[string, TileEntry]> | null;
}
interface RealRig {
  globe: Globe;
  g: GlobeInternals;
  camera: Camera;
  /** 让某块瓦片下次解析到另一张纹理对象（模拟「自己的纹理到了，替换掉祖先凑数图」）。 */
  swapTexture(key: string): void;
}

/** Proxy device：任意方法返回可 destroy 的空对象；纹理带上宽高与 createView。 */
function stubContext(): Context {
  const device = new Proxy({}, {
    get: (_target, prop) => {
      if (typeof prop === 'symbol') return undefined;
      if (prop === 'queue') {
        return { writeBuffer: () => undefined, copyExternalImageToTexture: () => undefined, writeTexture: () => undefined };
      }
      if (prop === 'createTexture') {
        return (desc: GPUTextureDescriptor) => {
          const size = desc.size as GPUExtent3DDict;
          return {
            label: desc.label, width: size.width, height: size.height, mipLevelCount: 1,
            createView: () => ({}), destroy: () => undefined,
          };
        };
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return {
    device, drawingBufferHeight: 1080, writeBuffer: () => undefined, createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

/** 挂影像层桩（选定瓦片固定、纹理解析同步）的 Globe；不挂地形。 */
function makeRealRig(): RealRig {
  const globe = new Globe(stubContext());
  globe.setOpaquePipeline(PIPELINE);
  const textures = new Map<string, GPUTexture>();
  const makeTexture = (): GPUTexture =>
    ({ width: 256, height: 256, createView: () => ({}), destroy: () => undefined }) as unknown as GPUTexture;
  const textureOf = (key: string): GPUTexture => {
    let texture = textures.get(key);
    if (texture === undefined) { texture = makeTexture(); textures.set(key, texture); }
    return texture;
  };
  const layer = {
    show: true,
    provider: { maximumLevel: 18 },
    textureCache: new TileTextureCache({ capacity: 64 }),
    update() { /* 桩：选择集由用例给定，无流送 */ },
    destroy() { /* 桩：无 GPU 资源 */ },
    selectedTiles: [KEY_SMALL, KEY_LARGE],
    resolveTexture: (tile: TileKey) => ({ texture: textureOf(tile.key), ancestorLevels: 0 }),
  };
  (globe.layers as unknown as { _layers: unknown[] })._layers.push(layer);
  const camera = new Camera();
  // 只给 destination → 相机正对地心（nadir）；height 为米。
  camera.setView({ destination: { lon: 112, lat: 31, height: 0.05 * EARTH } });
  return {
    globe, g: globe as unknown as GlobeInternals, camera,
    swapTexture: (key) => { textures.set(key, makeTexture()); },
  };
}

/** 同步 update() 若干帧直到谓词成立（影像桩同步解析纹理，不需要跨宏任务）。 */
function updateUntil(rig: RealRig, done: () => boolean): void {
  for (let frame = 0; frame < 10 && !done(); frame++) rig.globe.update(rig.camera);
  expect(done(), 'update() 若干帧后谓词应成立').toBe(true);
}

/** 真 Primitive 的原型方法（任何探针都没碰过它）：探针里直接调它，避免「绑定的原方法」其实是上一支探针。 */
const REAL_DRAW_OPAQUE = Primitive.prototype.drawOpaque;

/**
 * 给「此刻 Map 里」的影像图元装记录（仍调真方法 → 桩 pass）。
 * 同一个图元对象被第二次装记录时，vitest 复用原探针、只换实现——之后的绘制记进新数组；
 * 而已经不在 Map 里的旧图元身上还挂着旧探针：旧探针数组再变长 = 画了过期图元。
 */
function spyDraws(rig: RealRig): { drawn: string[]; pass: GPURenderPassEncoder } {
  const pass = new Proxy({}, {
    get: (_target, prop) => (typeof prop === 'symbol' ? undefined : () => undefined),
  }) as unknown as GPURenderPassEncoder;
  const drawn: string[] = [];
  for (const [key, entry] of rig.g._tilePrimitives) {
    vi.spyOn(entry.primitive, 'drawOpaque').mockImplementation((p, group) => {
      drawn.push(key);
      REAL_DRAW_OPAQUE.call(entry.primitive, p, group);
    });
  }
  return { drawn, pass };
}

/** 顺序缓存此刻持有的图元对象（按序列出）：应与 Map 里的条目逐一对应。 */
function cachedPrimitives(rig: RealRig): Array<[string, Primitive | undefined]> {
  return (rig.g._imageryDrawOrder ?? []).map(([key, entry]) => [key, entry.primitive]);
}

describe('影像瓦片绘制顺序：顺序缓存在真实同步路径上正确作废', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('e. 同 key 换纹理重建（Map 大小不变，长度守卫管不到）→ 画的是新图元对象，旧图元不再被画，顺序仍为 key 升序', () => {
    const rig = makeRealRig();
    updateUntil(rig, () => rig.g._tilePrimitives.size === 2);
    const oldSmall = rig.g._tilePrimitives.get(KEY_SMALL.key)?.primitive;
    const primLarge = rig.g._tilePrimitives.get(KEY_LARGE.key)?.primitive;
    expect(oldSmall).toBeDefined();
    expect(primLarge).toBeDefined();

    // 先画一次：让顺序缓存落地（之后才谈得上「缓存过期」）
    const first = spyDraws(rig);
    rig.globe.drawTiles(first.pass, {} as GPUBindGroup);
    expect(first.drawn).toEqual(ASCENDING);
    expect(cachedPrimitives(rig)).toEqual([[KEY_SMALL.key, oldSmall], [KEY_LARGE.key, primLarge]]);

    // 同 key、换一张纹理 → _syncTilePrimitives 走「绑定纹理变了」分支：删旧建新，Map 大小不变
    rig.swapTexture(KEY_SMALL.key);
    rig.globe.update(rig.camera);
    const rebuilt = rig.g._tilePrimitives.get(KEY_SMALL.key)?.primitive;
    expect(rebuilt).toBeDefined();
    expect(rebuilt, '同 key 换纹理应重建图元').not.toBe(oldSmall);
    expect(rig.g._tilePrimitives.get(KEY_LARGE.key)?.primitive, '没换纹理的那块原样保留').toBe(primLarge);
    expect(rig.g._tilePrimitives.size).toBe(2);

    // 画的是新图元：拾取清单含新图元、不含已销毁的旧图元
    const pick = rig.globe.tilePrimitives;
    expect(pick).toContain(rebuilt);
    expect(pick).not.toContain(oldSmall);
    // 绘制序列仍是 key 升序；缓存重建为「新图元对象」；旧图元（第一支探针仍挂着）没有被再画一次
    const second = spyDraws(rig);
    rig.globe.drawTiles(second.pass, {} as GPUBindGroup);
    expect(second.drawn).toEqual(ASCENDING);
    expect(cachedPrimitives(rig)).toEqual([[KEY_SMALL.key, rebuilt], [KEY_LARGE.key, primLarge]]);
    expect(first.drawn, '过期的旧图元不得再被绘制').toEqual(ASCENDING);
    rig.globe.destroy();
  });

  it('f. 画过之后直接从 Map 删掉一块（绕过 sync，没人来置空缓存）→ 下一次绘制不含它', () => {
    const rig = makeRealRig();
    updateUntil(rig, () => rig.g._tilePrimitives.size === 2);
    const primLarge = rig.g._tilePrimitives.get(KEY_LARGE.key)?.primitive;
    expect(primLarge).toBeDefined();
    const first = spyDraws(rig);
    rig.globe.drawTiles(first.pass, {} as GPUBindGroup);
    expect(first.drawn).toEqual(ASCENDING);
    expect(cachedPrimitives(rig).length).toBe(2);

    rig.g._tilePrimitives.delete(KEY_LARGE.key);
    const second = spyDraws(rig);
    rig.globe.drawTiles(second.pass, {} as GPUBindGroup);
    expect(second.drawn).toEqual([KEY_SMALL.key]);
    expect(cachedPrimitives(rig).length, '长度不等 → 缓存应已重建').toBe(1);
    // 被删那块的旧探针仍挂在它身上：缓存若过期就会把它再画一次（记进第一支探针的数组）
    expect(first.drawn, '已从 Map 删除的图元不得再被绘制').toEqual(ASCENDING);
    expect(rig.globe.tilePrimitives).not.toContain(primLarge);
    rig.globe.destroy();
  });
});
