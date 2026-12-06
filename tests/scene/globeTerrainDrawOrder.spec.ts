import { afterEach, describe, expect, it, vi } from 'vitest';
import { Globe, compareTileKeys } from '../../src/scene/Globe';
import { Camera } from '../../src/scene/Camera';
import { Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import { ecefFromLonLatHeight, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';
import type { TerrainMeshData, TerrainProvider } from '../../src/terrain/TerrainProvider';

/**
 * globeTerrainDrawOrder.spec.ts – 地形图元绘制顺序与网格上传时序无关（P2-22 根因修复）。
 *
 * 背景（与影像瓦片 P2-21 同类，见 globeTileDrawOrder.spec.ts）：`_terrainPrimitives`
 * 是 Map，迭代顺序 = 插入顺序 = 网格上传完成的先后。实测近处 / 天底视角下重排不改
 * 变画面；但远场像素上实测到两块相邻地形瓦片写出逐位相同的 depth32float 值（成因
 * 未定），深度测试分不出先后（地形与拾取管线都是 `depthCompare: 'less'`，深度相同则
 * 后到的片元被拒、先画的赢）。
 * 真机实测：7 km 高度、俯角 35° 的斜视里，约 17 km 处上下相邻的两块 z12 瓦片
 * （`12/6696/2745` 与 `12/6696/2746#s`）在像素 (358, 76) 深度逐位相同；人为重排该 Map
 * 即可翻转该像素的 RGB / 拾取 id / 法向（两次运行上传顺序不同，翻转的排列集合也
 * 不同）。修复后绘制顺序固定为 tile key 升序（段后缀 `#n` / `#s` 一并参与排序）。
 *
 * 顺序缓存**自校验**（见 Globe._sortedTerrain 的注释）：地形 Map 的写入点分散在异步回调
 * （onTileReady）、退役循环与两处「先建后拆」的原子换画里，所以不靠「逐点置空」，而是
 * 取用时核对每个缓存条目仍是该 key 的当前值。c–f 全部走「绕过 sync 直接改 Map」的替身
 * 注入——这正是自校验要兜住的情形。
 *
 * a–h：node 环境无 WebGPU，mock Primitive + 记录型 pass（照 globeTileDrawOrder.spec.ts）。
 * R1–R3：真实同步路径——真 TerrainLayer（脚本化 webmercator provider）+ 真 Primitive，
 *        不挂影像层、不接地形管线（单纹理路径 + 兜底纹理），验证缓存跟上真实写入点。
 *
 * 覆盖：
 *   a. 插入顺序不同 → 地形绘制顺序相同（key 升序，期望值写死）；
 *   b. 拾取用的 tilePrimitives 与 drawTiles 的地形段同序；
 *   c. 绘制后集合变大 → 下一次绘制包含新块且仍有序；
 *   d. 绘制后同 key 换条目（Map 大小不变，长度守卫管不到）→ 画的是新图元、旧图元不再被画；
 *   e. 绘制后删一块 → 不再画它；
 *   f. 一删一加后大小回到原值 → 画的是新集合；
 *   g. 集合没变时不重排（两次绘制拿到同一个数组），变了才换；
 *   h. compareTileKeys 对带段后缀的地形 key 是全序；
 *   R1. 真实路径落地的图元：绘制顺序 = 字典序，拾取清单逐项是同一图元，缓存持有的就是 Map 里的当前条目；
 *   R2. setTerrainProvider(null) 同步清空 Map（没人置空缓存）→ 下一次绘制不含任何地形图元；
 *   R3. 相机移走后旧瓦片经退役循环删除 → 只画当前集合，旧图元不再被画。
 */

// ── 替身注入部分 ────────────────────────────────────────────────────────────

interface EntryFace { primitive: Primitive; texture: object }
interface GlobeInternals {
  _terrainPrimitives: Map<string, EntryFace>;
  _terrainDrawOrder: Array<[string, EntryFace]> | null;
}
const internals = (globe: Globe): GlobeInternals => globe as unknown as GlobeInternals;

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
/** 绕过 sync 直接往 Map 里注入（替身条目）。 */
function injectTerrain(globe: Globe, labels: string[]): void {
  const g = internals(globe);
  for (const label of labels) g._terrainPrimitives.set(label, { primitive: mockPrimitive(label), texture: {} });
}
function labelOf(p: Primitive): string {
  return (p as unknown as { label: string }).label;
}

/** 真机 7 km 斜视视角里出现过的地形 key（含 `#n` / `#s` 段后缀）+ 一块层级位数不同的。 */
const KEYS = ['12/6696/2746#s', '12/6696/2744#n', '12/6698/2745', '12/6695/2744#s', '12/6696/2745', '12/6696/2746#n', '9/3/1'];
/** 字典序的期望值写死，不用被测比较器算。 */
const SORTED = ['12/6695/2744#s', '12/6696/2744#n', '12/6696/2745', '12/6696/2746#n', '12/6696/2746#s', '12/6698/2745', '9/3/1'];

describe('地形图元绘制顺序与网格上传时序无关（P2-22）', () => {
  it('a. 任意插入顺序 → drawTiles 的地形绘制顺序都是 key 升序（期望值写死）', () => {
    const orders = [KEYS, [...KEYS].reverse(), ['9/3/1', ...KEYS.slice(1), KEYS[0]], SORTED];
    for (const order of orders) {
      const globe = new Globe({ device: {} } as never);
      injectTerrain(globe, order);
      const { drawn, pass } = makePassRecorder();
      globe.drawTiles(pass, {} as GPUBindGroup);
      expect(drawn, `插入顺序 ${order.join(' ')}`).toEqual(SORTED);
    }
  });

  it('b. 拾取用的 tilePrimitives 与 drawTiles 的地形段同序', () => {
    const globe = new Globe({ device: {} } as never);
    injectTerrain(globe, [...KEYS].reverse());
    const { drawn, pass } = makePassRecorder();
    globe.drawTiles(pass, {} as GPUBindGroup);
    expect(globe.tilePrimitives.map(labelOf)).toEqual(drawn);
    expect(drawn).toEqual(SORTED);
  });

  it('c. 绘制后集合变大（绕过 sync）→ 下一次绘制包含新块且仍有序', () => {
    const globe = new Globe({ device: {} } as never);
    injectTerrain(globe, ['12/6698/2745', '12/6695/2744#s']);
    const first = makePassRecorder();
    globe.drawTiles(first.pass, {} as GPUBindGroup);
    expect(first.drawn).toEqual(['12/6695/2744#s', '12/6698/2745']);
    injectTerrain(globe, ['12/6696/2745']); // 应排到两者之间
    const second = makePassRecorder();
    globe.drawTiles(second.pass, {} as GPUBindGroup);
    expect(second.drawn).toEqual(['12/6695/2744#s', '12/6696/2745', '12/6698/2745']);
  });

  it('d. 绘制后同 key 换条目（Map 大小不变，长度守卫管不到）→ 画的是新图元，旧图元不再被画', () => {
    const globe = new Globe({ device: {} } as never);
    injectTerrain(globe, KEYS.slice(0, 3)); // 12/6696/2746#s、12/6696/2744#n、12/6698/2745
    const subset = ['12/6696/2744#n', '12/6696/2746#s', '12/6698/2745'];
    const rec = makePassRecorder();
    globe.drawTiles(rec.pass, {} as GPUBindGroup);
    expect(rec.drawn).toEqual(subset);
    const firstDrawLength = rec.drawn.length;

    const g = internals(globe);
    const key = '12/6696/2746#s';
    const old = g._terrainPrimitives.get(key)?.primitive;
    expect(old).toBeDefined();
    // 「先建后拆」的原子换画：同一个 key 换成新条目，Map 大小不变
    g._terrainPrimitives.set(key, { primitive: mockPrimitive(`${key}@v2`), texture: {} });
    expect(g._terrainPrimitives.size).toBe(3);

    // 第二次绘制记进同一个录制器：紧接其后的这一段恰为「新图元的升序」——旧图元的标签没有再出现
    globe.drawTiles(rec.pass, {} as GPUBindGroup);
    expect(rec.drawn.slice(firstDrawLength)).toEqual(['12/6696/2744#n', '12/6696/2746#s@v2', '12/6698/2745']);
    const pick = globe.tilePrimitives;
    expect(pick.map(labelOf)).toEqual(['12/6696/2744#n', '12/6696/2746#s@v2', '12/6698/2745']);
    expect(pick).not.toContain(old);
  });

  it('e. 绘制后删一块（绕过 sync）→ 下一次绘制不含它', () => {
    const globe = new Globe({ device: {} } as never);
    injectTerrain(globe, KEYS.slice(0, 3));
    const rec = makePassRecorder();
    globe.drawTiles(rec.pass, {} as GPUBindGroup);
    expect(rec.drawn).toEqual(['12/6696/2744#n', '12/6696/2746#s', '12/6698/2745']);
    const firstDrawLength = rec.drawn.length;
    const gone = internals(globe)._terrainPrimitives.get('12/6698/2745')?.primitive;
    internals(globe)._terrainPrimitives.delete('12/6698/2745');
    // 同一个录制器接着记：紧随其后的这一段不含被删的那块
    globe.drawTiles(rec.pass, {} as GPUBindGroup);
    expect(rec.drawn.slice(firstDrawLength)).toEqual(['12/6696/2744#n', '12/6696/2746#s']);
    expect(globe.tilePrimitives).not.toContain(gone);
  });

  it('f. 一删一加后大小回到原值 → 画的是新集合（缓存里那块已不在 Map 里，必须重排）', () => {
    const globe = new Globe({ device: {} } as never);
    injectTerrain(globe, KEYS.slice(0, 3));
    const first = makePassRecorder();
    globe.drawTiles(first.pass, {} as GPUBindGroup);
    const g = internals(globe);
    g._terrainPrimitives.delete('12/6698/2745');
    injectTerrain(globe, ['12/6695/2744#s']);
    expect(g._terrainPrimitives.size).toBe(3);
    const second = makePassRecorder();
    globe.drawTiles(second.pass, {} as GPUBindGroup);
    expect(second.drawn).toEqual(['12/6695/2744#s', '12/6696/2744#n', '12/6696/2746#s']);
  });

  it('g. 集合没变时不重排（两次绘制拿到同一个数组），变了才换', () => {
    const globe = new Globe({ device: {} } as never);
    injectTerrain(globe, KEYS.slice(0, 3));
    const g = internals(globe);
    const one = makePassRecorder();
    globe.drawTiles(one.pass, {} as GPUBindGroup);
    const cached = g._terrainDrawOrder;
    expect(cached).not.toBeNull();
    const two = makePassRecorder();
    globe.drawTiles(two.pass, {} as GPUBindGroup);
    expect(g._terrainDrawOrder, '集合没变 → 复用缓存').toBe(cached);
    void globe.tilePrimitives; // 拾取清单同样复用
    expect(g._terrainDrawOrder).toBe(cached);
    injectTerrain(globe, ['9/3/1']);
    globe.drawTiles(two.pass, {} as GPUBindGroup);
    expect(g._terrainDrawOrder, '集合变了 → 重排').not.toBe(cached);
  });

  it('h. compareTileKeys 对带段后缀的地形 key 是全序', () => {
    expect(compareTileKeys('12/6696/2746#n', '12/6696/2746#n')).toBe(0);
    for (let i = 0; i < KEYS.length; i++) {
      for (let j = 0; j < KEYS.length; j++) {
        const s = Math.sign(compareTileKeys(KEYS[i], KEYS[j]));
        const r = Math.sign(compareTileKeys(KEYS[j], KEYS[i]));
        expect(s === -r || (s === 0 && r === 0), `${KEYS[i]} vs ${KEYS[j]}：反对称`).toBe(true);
        expect(s, `${KEYS[i]} vs ${KEYS[j]}：与字符串的 < / > 一致`).toBe(KEYS[i] < KEYS[j] ? -1 : KEYS[i] > KEYS[j] ? 1 : 0);
      }
    }
    // 整块 < #n 段 < #s 段（同 base key）；与起点顺序无关
    expect(['12/1/1#s', '12/1/1', '12/1/1#n'].sort(compareTileKeys)).toEqual(['12/1/1', '12/1/1#n', '12/1/1#s']);
    expect([...KEYS].sort(compareTileKeys)).toEqual(SORTED);
    expect(([...KEYS].reverse() as string[]).sort(compareTileKeys)).toEqual(SORTED);
  });
});

// ── 真实同步路径（真 TerrainLayer + 真 Primitive + 假 device） ─────────────────
// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，补桩即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

/** 相机天底点与机位：湖北一带上空约 300 km（height 为米），正对地心。 */
const CAM = { lon: 112, lat: 31, height: 300_000 };
/** 管线桩：图元创建末尾要 buildOpaqueBindGroup（取 layout）。 */
const PIPELINE = { getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline;

/** Proxy device：任意方法返回可销毁的空对象；纹理带宽高与 createView。 */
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
          return { label: desc.label, width: size.width, height: size.height, mipLevelCount: 1, createView: () => ({}), destroy: () => undefined };
        };
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return {
    device, drawingBufferHeight: 805, writeBuffer: () => undefined, createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

/** 地形最大层级 z7（300 km 机位下 z7 瓦片在 31°N 约 270 km 宽、视场地表幅宽约 350 km → 渲染集有多块）。 */
const TERRAIN_Z = 7;

/** 脚本化 webmercator 地形 provider：每块 ≤ z7 的瓦片给一块 5×5 平面网格；请求立即落地。 */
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

/** n×n 规则网格（无裙边），顶点均匀覆盖瓦片、高度 0，位置按引擎约定（归一化 ECEF）。 */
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

interface RealRig {
  globe: Globe;
  g: GlobeInternals;
  camera: Camera;
}

/** 真 TerrainLayer（脚本化 provider）+ 已设管线的 Globe；不挂影像层、不接地形管线。 */
function makeTerrainRig(): RealRig {
  const globe = new Globe(stubContext());
  globe.setOpaquePipeline(PIPELINE);
  globe.setTerrainProvider(new FlatWebMercatorProvider());
  const camera = new Camera();
  // 只给 destination → 相机正对地心（nadir）；height 为米。
  camera.setView({ destination: { lon: CAM.lon, lat: CAM.lat, height: CAM.height } });
  return { globe, g: internals(globe), camera };
}

/** 反复 update() 直到谓词成立（网格异步落地，要跨微任务；先例 stitching.spec 的 vi.waitFor）。 */
async function pumpUntil(rig: RealRig, done: () => boolean): Promise<void> {
  await vi.waitFor(
    () => {
      rig.globe.update(rig.camera);
      expect(done()).toBe(true);
    },
    { timeout: 5_000, interval: 10 },
  );
}

/** 反复 update() 直到地形条目集合连续 stableFrames 帧不变（网格陆续落地时集合会变）。 */
async function settleTerrain(rig: RealRig, stableFrames = 6): Promise<void> {
  let previous = '';
  let stable = 0;
  await vi.waitFor(
    () => {
      rig.globe.update(rig.camera);
      const keys = [...rig.g._terrainPrimitives.keys()].sort().join('|');
      stable = keys === previous && keys !== '' ? stable + 1 : 0;
      previous = keys;
      expect(stable).toBeGreaterThanOrEqual(stableFrames);
    },
    { timeout: 5_000, interval: 10 },
  );
}

/** 真 Primitive 的原型方法：探针里直接调它，避免「绑定的原方法」其实是上一支探针。 */
const REAL_DRAW_OPAQUE = Primitive.prototype.drawOpaque;

/**
 * 给「此刻 Map 里」的地形图元装记录（仍调真方法 → 桩 pass）。
 * 已经不在 Map 里的旧图元身上还挂着旧探针：旧探针数组再变长 = 画了过期图元。
 */
function spyDraws(rig: RealRig): { drawn: string[]; pass: GPURenderPassEncoder } {
  const pass = new Proxy({}, {
    get: (_target, prop) => (typeof prop === 'symbol' ? undefined : () => undefined),
  }) as unknown as GPURenderPassEncoder;
  const drawn: string[] = [];
  for (const [key, entry] of rig.g._terrainPrimitives) {
    vi.spyOn(entry.primitive, 'drawOpaque').mockImplementation((p, group) => {
      drawn.push(key);
      REAL_DRAW_OPAQUE.call(entry.primitive, p, group);
    });
  }
  return { drawn, pass };
}

/** 字典序的独立参照：JS 对字符串数组的默认 sort（不经被测比较器）。 */
function defaultSorted(keys: string[]): string[] {
  return [...keys].sort();
}

describe('地形图元绘制顺序：顺序缓存在真实同步路径上正确作废', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('R1 真实路径落地的图元：绘制顺序 = 字典序，拾取清单逐项是同一图元，缓存持有的就是 Map 里的当前条目', async () => {
    const rig = makeTerrainRig();
    await pumpUntil(rig, () => rig.g._terrainPrimitives.size > 0);
    await settleTerrain(rig);
    const keys = [...rig.g._terrainPrimitives.keys()];
    expect(keys.length, '300 km 机位下渲染集应有多块地形').toBeGreaterThan(1);
    const expected = defaultSorted(keys);
    // Map 的插入顺序与字典序确实不同（否则这条用例没有区分力）
    expect(keys, '原始插入顺序应与字典序不同').not.toEqual(expected);

    const { drawn, pass } = spyDraws(rig);
    rig.globe.drawTiles(pass, {} as GPUBindGroup);
    expect(drawn).toEqual(expected);

    const pick = rig.globe.tilePrimitives;
    expect(pick).toHaveLength(expected.length);
    for (let i = 0; i < expected.length; i++) {
      expect(pick[i], `拾取清单第 ${i} 项应为 ${expected[i]} 的图元`).toBe(rig.g._terrainPrimitives.get(expected[i])?.primitive);
    }

    const cached = rig.g._terrainDrawOrder;
    expect(cached).not.toBeNull();
    expect((cached as Array<[string, EntryFace]>).map(([k]) => k)).toEqual(expected);
    for (const [k, e] of cached as Array<[string, EntryFace]>) {
      expect(rig.g._terrainPrimitives.get(k), `缓存里 ${k} 应是 Map 的当前条目`).toBe(e);
    }
    rig.globe.destroy();
  });

  it('R2 setTerrainProvider(null) 同步清空 Map（没人置空缓存）→ 下一次绘制不含任何地形图元', async () => {
    const rig = makeTerrainRig();
    await pumpUntil(rig, () => rig.g._terrainPrimitives.size > 0);
    await settleTerrain(rig);
    const first = spyDraws(rig);
    rig.globe.drawTiles(first.pass, {} as GPUBindGroup);
    expect(first.drawn.length).toBeGreaterThan(0);
    expect(rig.g._terrainDrawOrder?.length ?? 0, '先让顺序缓存落地').toBeGreaterThan(0);
    const drawnBefore = first.drawn.length;

    rig.globe.setTerrainProvider(null);
    expect(rig.g._terrainPrimitives.size).toBe(0);

    // 第二次绘制用 spyDraws 那个容忍任意方法调用的 pass（真 Primitive 会调 setPipeline /
    // setBindGroup / drawIndexed）：已清空的图元若再被画，挂在它身上的探针就会把 key 记进 first.drawn
    rig.globe.drawTiles(first.pass, {} as GPUBindGroup);
    expect(first.drawn, '已清空的图元不得再被绘制').toHaveLength(drawnBefore);
    expect(rig.globe.tilePrimitives).toEqual([]);
    rig.globe.destroy();
    expect(rig.g._terrainDrawOrder, '销毁后不再持有已销毁条目的引用').toBeNull();
  });

  it('R3 相机移走后旧瓦片经退役循环删除 → 只画当前集合，旧图元不再被画', async () => {
    const rig = makeTerrainRig();
    await pumpUntil(rig, () => rig.g._terrainPrimitives.size > 0);
    await settleTerrain(rig);
    const first = spyDraws(rig);
    rig.globe.drawTiles(first.pass, {} as GPUBindGroup);
    const firstDrawn = [...first.drawn];
    expect(firstDrawn.length).toBeGreaterThan(1);

    // 机位搬到南太平洋上空：原视锥里的瓦片全部离开渲染集 → 宽限帧后退役
    rig.camera.setView({ destination: { lon: -120, lat: -40, height: CAM.height } });
    const oldKeys = new Set(firstDrawn);
    await vi.waitFor(
      () => {
        rig.globe.update(rig.camera);
        const current = [...rig.g._terrainPrimitives.keys()];
        expect(current.length).toBeGreaterThan(0);
        expect(current.every((k) => !oldKeys.has(k)), '旧瓦片应全部退役').toBe(true);
      },
      { timeout: 5_000, interval: 10 },
    );
    await settleTerrain(rig);

    const second = spyDraws(rig);
    rig.globe.drawTiles(second.pass, {} as GPUBindGroup);
    expect(second.drawn).toEqual(defaultSorted([...rig.g._terrainPrimitives.keys()]));
    expect(first.drawn, '已退役的旧图元不得再被绘制').toEqual(firstDrawn);
    rig.globe.destroy();
  });
});
