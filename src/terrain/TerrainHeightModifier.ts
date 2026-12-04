/**
 * TerrainHeightModifier —— {@link TerrainLayer.setHeightModifier} 的现成修改器工厂。
 *
 * 修改器本身是纯函数 `(lonDeg, latDeg, baseHeightM) => 修改后高程（米）`（类型见
 * `./TerrainLayer`）。本模块把纯算法模块 `analysis/TerrainModification`（压平管理器 /
 * 点在多边形内 / 到多边形边的距离 / 高程夸张）接成这种函数，不重复实现几何逻辑：
 *
 * - {@link createModificationHeightModifier}：多个压平 / 开挖区组合成一个修改器；
 * - {@link collectModifierBounds}：受影响的经纬度包围盒，喂给
 *   `TerrainLayer.refreshHeightModifier(bounds)` 只重建相交瓦片；
 * - {@link composeHeightModifiers}：把多个修改器串起来（前一个的输出是后一个的原始高程）；
 * - {@link createExaggerationModifier}：地形夸张（`applyTerrainExaggeration` 的函数形态）。
 *
 * 滑杆 / 开关这类「只改参数、不改范围」的实时调整走局部重建（示例 105 的写法）：
 * ```ts
 * const manager = new TerrainFlattenManager();
 * const regions: TerrainHeightRegion[] = [
 *   { id: 'pad', kind: 'flatten', polygon: PAD, targetHeight: 320, featherMeters: 200 },
 * ];
 * terrainLayer.setHeightModifier(
 *   composeHeightModifiers(exaggeration, createModificationHeightModifier(regions, { manager })));
 * manager.setTargetHeight('pad', 350);                                 // 滑杆：只改参数
 * terrainLayer.refreshHeightModifier(collectModifierBounds(regions));  // 只重建相交瓦片
 * ```
 * 范围变了（增删区域 / 换多边形 / 改夸张倍率）才重新创建修改器并 `setHeightModifier`
 * （那条路径是全量重建）。
 */

import { Measure } from '../analysis/Measure';
import {
  TerrainFlattenManager,
  applyTerrainExaggeration,
  computePolygonBounds,
  type TerrainBoundsDeg,
  type TerrainFlattenRegion,
} from '../analysis/TerrainModification';
import type { TerrainHeightModifier } from './TerrainLayer';

export type { TerrainHeightModifier };

/**
 * 高度修改区域：在压平区定义（`TerrainFlattenRegion`）上加 `kind`。
 *
 * - `polygon`：经纬度环 `[lon, lat][]`（度，凸 / 凹多边形皆可，首尾重复点自动去掉）；
 * - `targetHeight`：目标高程（米，绝对高程）——压平的目标面 / 开挖的坑底；
 * - `featherMeters`：区域外的羽化带宽度（米），0 = 硬边；
 * - `enabled`：`false` 的区域保留在表里但不参与（之后可经管理器 `setEnabled` 打开）。
 */
export interface TerrainHeightRegion extends TerrainFlattenRegion {
  /**
   * `flatten`（缺省）压平：区域内压到 `targetHeight`，`featherMeters` > 0 时区域外
   * 逐级羽化过渡到原地貌；`excavate` 开挖：区域内压到坑底高程 `targetHeight`，
   * 按硬边处理（忽略 `featherMeters`——坑壁是竖直面，带羽化的坑不是开挖）。
   */
  kind?: 'flatten' | 'excavate';
}

/** {@link createModificationHeightModifier} 的选项。 */
export interface ModificationHeightModifierOptions {
  /**
   * 复用调用方自己持有的压平管理器：`regions` 写进它（同 id 的区域被覆盖），修改器
   * **实时读它**——之后用 `manager.setTargetHeight(id, h)` / `manager.setEnabled(id, on)`
   * 改参数，再调 `terrainLayer.refreshHeightModifier(bounds)` 即生效，不必重建修改器、
   * 不必全量重建。创建后仍可对它 `addRegion` / `removeRegion` / `clear`（修改器每次
   * 求值前按 `manager.version` 判断预筛表是否过期并自动重编）。
   *
   * 缺省 = 内部新建一个管理器，区域表在创建时拷贝，之后改表不影响已返回的修改器。
   */
  manager?: TerrainFlattenManager;
}

/**
 * 修改器的求值状态（闭包持有）：管理器 + 与某个 `manager.version` 对应的预筛表。
 * 预筛表随区域成员变化重编（`version` 不同即重编），改目标高程 / 开关不触发。
 */
interface ModifierState {
  manager: TerrainFlattenManager;
  version: number;
  /** 管理器里每个区域（不论是否启用）的包围盒（度，含羽化带）。 */
  boxes: TerrainBoundsDeg[];
}

/** 羽化带折算成纬度方向度数时的余量（与 `TerrainFlattenManager.buildFlattenedSurfaceMesh` 同取 1.2）。 */
const FEATHER_PAD_FACTOR = 1.2;

/** 每米对应的纬度度数（平均半径；经度方向按纬度余弦更短，同一度数只会更保守）。 */
const DEG_PER_METER = 180 / (Math.PI * Measure.MEAN_RADIUS);

/** 区域的包围盒向外扩出羽化带并夹到全球范围（度）。 */
function padPolygonBounds(region: TerrainFlattenRegion): TerrainBoundsDeg {
  const raw = computePolygonBounds(region.polygon);
  const padDeg = (region.featherMeters ?? 0) * FEATHER_PAD_FACTOR * DEG_PER_METER;
  return {
    west: Math.max(-180, raw.west - padDeg),
    south: Math.max(-90, raw.south - padDeg),
    east: Math.min(180, raw.east + padDeg),
    north: Math.min(90, raw.north + padDeg),
  };
}

/**
 * 管理器里每个区域（不论是否启用）的包围盒——启用的区域才改高程，但预筛只决定
 * 「要不要进管理器」，把停用区域的盒子也算进去只是少筛一点，无害；这样之后经
 * `setEnabled` 打开一个区域也不必重编。
 */
function regionBoxes(manager: TerrainFlattenManager): TerrainBoundsDeg[] {
  const boxes: TerrainBoundsDeg[] = [];
  for (const region of manager.listRegions()) boxes.push(padPolygonBounds(region));
  return boxes;
}

/**
 * 校验区域表并写入压平管理器：每个区域经 {@link TerrainFlattenManager.addRegion}
 * 的既有校验（id / targetHeight / 多边形 / 羽化宽度不合法即抛错，错误信息同源），
 * `excavate` 强制硬边。入参不是数组、含 `null` / `undefined` 项、`kind` 非法或
 * `options.manager` 不是压平管理器时抛 `TypeError`。
 *
 * 先用一个一次性的探针管理器把全部区域校验一遍，再写入目标管理器——目标管理器
 * 不会出现「靠后的区域不合法、前面的已写入」的半写入状态。
 */
function writeRegions(
  regions: readonly TerrainHeightRegion[],
  options: ModificationHeightModifierOptions | undefined
): TerrainFlattenManager {
  if (!Array.isArray(regions)) {
    throw new TypeError('TerrainHeightModifier: regions 必须是数组');
  }
  const items: TerrainFlattenRegion[] = [];
  for (const region of regions) {
    if (region === null || region === undefined) {
      throw new TypeError('TerrainHeightModifier: regions 含 null / undefined 项');
    }
    if (region.kind !== undefined && region.kind !== 'flatten' && region.kind !== 'excavate') {
      throw new TypeError(
        `TerrainHeightModifier: 区域 "${String(region.id)}" 的 kind 只能是 'flatten' | 'excavate'，收到 ${String(region.kind)}`
      );
    }
    items.push({
      ...region,
      // 开挖 = 硬边：忽略羽化宽度（非法值一并忽略，反正不参与）。
      featherMeters: region.kind === 'excavate' ? 0 : region.featherMeters,
    });
  }
  const target = options?.manager ?? new TerrainFlattenManager();
  if (!(target instanceof TerrainFlattenManager)) {
    throw new TypeError('TerrainHeightModifier: options.manager 必须是 TerrainFlattenManager 实例');
  }
  const probe = new TerrainFlattenManager();
  for (const item of items) probe.addRegion(item);
  for (const item of items) target.addRegion(item);
  return target;
}

/**
 * 把多个压平 / 开挖区组合成一个 {@link TerrainHeightModifier} 纯函数。
 *
 * 求值即 `TerrainFlattenManager.sampleModifiedHeight` 的语义（按区域表顺序逐个套用）：
 * 区域内 → `targetHeight`；区域外但离边界 < `featherMeters` → Hermite smoothstep
 * 与当前高程混合（只对 `flatten`）；都不命中 → 原始高程。外加一层包围盒预筛：点不在
 * 任何「多边形 + 羽化带」的包围盒里时直接返回原始高程，不进多边形判定——逐顶点求值
 * 时绝大多数顶点走这条 fast path，结果与不预筛逐位相同（包围盒外不可能命中多边形，
 * 也不可能落在羽化带里）。
 *
 * 非有限入参（经度 / 纬度 / 原始高程为 NaN 或 ±∞）原样返回，不进区域判定。
 * 管理器里没有任何区域时返回恒等修改器。
 *
 * @param regions 区域表（校验后写入管理器；未传 `options.manager` 时为内部拷贝）
 * @param options 见 {@link ModificationHeightModifierOptions}
 */
export function createModificationHeightModifier(
  regions: readonly TerrainHeightRegion[],
  options?: ModificationHeightModifierOptions
): TerrainHeightModifier {
  const manager = writeRegions(regions, options);
  const state: ModifierState = { manager, version: manager.version, boxes: regionBoxes(manager) };
  if (state.boxes.length === 0) {
    return (_lonDeg, _latDeg, baseHeightM) => baseHeightM;
  }
  // 共享的「原始高程」读数口：每次求值先写进 holder，再交给管理器（不逐顶点建闭包）。
  const base = { height: 0 };
  const baseSampler = (): number => base.height;

  return (lonDeg, latDeg, baseHeightM) => {
    if (!Number.isFinite(lonDeg) || !Number.isFinite(latDeg) || !Number.isFinite(baseHeightM)) {
      return baseHeightM;
    }
    const version = manager.version;
    if (version !== state.version) {
      state.boxes = regionBoxes(manager);
      state.version = version;
    }
    let near = false;
    const boxes = state.boxes;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (lonDeg >= b.west && lonDeg <= b.east && latDeg >= b.south && latDeg <= b.north) {
        near = true;
        break;
      }
    }
    if (!near) return baseHeightM;
    base.height = baseHeightM;
    return manager.sampleModifiedHeight(lonDeg, latDeg, baseSampler);
  };
}

/**
 * 受影响的经纬度包围盒：`regions` 中**启用**区域的多边形包围盒（各向外扩出羽化带）
 * 之并集，供 `TerrainLayer.refreshHeightModifier(bounds)` 只重建相交瓦片。
 *
 * 只按传入的 `regions` 算（不读、不改任何管理器）——调用方改了哪些区域就传哪些。
 * 没有任何生效区域（空表 / 全部 `enabled: false`）时返回 `null`，即没有要重建的地方。
 * 区域不合法时与 {@link createModificationHeightModifier} 抛同一批错。
 */
export function collectModifierBounds(
  regions: readonly TerrainHeightRegion[]
): TerrainBoundsDeg | null {
  const probe = writeRegions(regions, undefined);
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  for (const region of probe.listRegions()) {
    if (region.enabled === false) continue;
    const b = padPolygonBounds(region);
    west = Math.min(west, b.west);
    south = Math.min(south, b.south);
    east = Math.max(east, b.east);
    north = Math.max(north, b.north);
  }
  if (!Number.isFinite(west) || !Number.isFinite(south) || !Number.isFinite(east) || !Number.isFinite(north)) {
    return null;
  }
  return { west, south, east, north };
}

/**
 * 串起多个修改器：后一个以前一个的输出作为原始高程（左 → 右），经纬度原样传递。
 * `null` / `undefined` 项跳过（便于按开关传 `enabled ? modifier : null`）；一个都不剩
 * 时返回 `null`（= 不修改，可直接喂给 `setHeightModifier`）；只剩一个时原样返回。
 * 其余非函数项抛 `TypeError`。
 */
export function composeHeightModifiers(
  ...modifiers: ReadonlyArray<TerrainHeightModifier | null | undefined>
): TerrainHeightModifier | null {
  const chain: TerrainHeightModifier[] = [];
  for (const modifier of modifiers) {
    if (modifier === null || modifier === undefined) continue;
    if (typeof modifier !== 'function') {
      throw new TypeError('composeHeightModifiers: 只接受修改器函数、null 或 undefined');
    }
    chain.push(modifier);
  }
  if (chain.length === 0) return null;
  if (chain.length === 1) return chain[0];
  return (lonDeg, latDeg, baseHeightM) => {
    let height = baseHeightM;
    for (const modifier of chain) height = modifier(lonDeg, latDeg, height);
    return height;
  };
}

/**
 * 地形夸张修改器：`referenceHeightM + (h − referenceHeightM) × factor`
 * （即 {@link applyTerrainExaggeration}）。`factor === 1` 返回恒等修改器（地形层
 * 据此判定「没有变化」，不重建任何瓦片）；`factor` 须为有限非负数、参考高程须为
 * 有限数，否则抛 `Error`（构造时校验，不等到逐顶点求值才炸）。
 *
 * @param factor 夸张倍率（0 = 全部压到参考高程，2 = 起伏翻倍）
 * @param referenceHeightM 参考高程（米，缺省 0 = 海平面）：该高程处的地形不动
 */
export function createExaggerationModifier(
  factor: number,
  referenceHeightM: number = 0
): TerrainHeightModifier {
  if (!Number.isFinite(factor) || factor < 0) {
    throw new Error(
      `createExaggerationModifier: factor 必须是有限非负数，收到 ${factor}`
    );
  }
  if (!Number.isFinite(referenceHeightM)) {
    throw new Error(
      `createExaggerationModifier: referenceHeightM 必须是有限数，收到 ${referenceHeightM}`
    );
  }
  if (factor === 1) {
    return (_lonDeg, _latDeg, baseHeightM) => baseHeightM;
  }
  return (_lonDeg, _latDeg, baseHeightM) =>
    Number.isFinite(baseHeightM)
      ? applyTerrainExaggeration(baseHeightM, factor, referenceHeightM)
      : baseHeightM;
}
