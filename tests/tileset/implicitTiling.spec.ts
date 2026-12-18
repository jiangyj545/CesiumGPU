/**
 * implicitTiling.spec.ts – 隐式瓦片纯函数单测：模板 URL / 莫顿序 / 可用性下标 / 坐标 / 包围体细分 / 几何误差。
 *
 * 规范依据（CesiumGS/3d-tiles `specification/ImplicitTiling/{README,AVAILABILITY}.adoc`，2026-12-18 核实）：
 * - 莫顿序 interleaveBits：quad 偶数位 x、奇数位 y；oct 3i=x、3i+1=y、3i+2=z（AVAILABILITY 节给了 5 个示例）；
 * - levelOffset = (N^level − 1)/(N − 1)；子树节点数 (N^L − 1)/(N − 1)，子子树数 N^L；
 * - 子序号 childIndex = (x&1) | ((y&1)<<1) | ((z&1)<<2)，与 CesiumJS ImplicitTileCoordinates 一致；
 * - box 子包围体：中心 = 根中心 + hx·mx + hy·my + hz·mz，m = −1 + (2i+1)/2^level，半轴 × 2^-level；
 * - region 子包围体：经/纬对半；octree 再切高度；sphere 不允许隐式细分；
 * - 子瓦片 geometricError = 父 / 2；模板占位符 {level}{x}{y}（octree 及 {z}）。
 */
import { describe, expect, it } from 'vitest';
import {
  availabilityIndex,
  branchingFactor,
  childCoordinates,
  childGeometricError,
  childSubtreeCount,
  deriveBoundingVolume,
  expandTileTemplate,
  mortonIndex,
  subdivideBoundingVolume,
  subtreeNodeCount,
  type BoundingVolume,
} from '../../src/tileset/ImplicitTiling';

describe('ImplicitTiling.expandTileTemplate', () => {
  it('替换 {level} {x} {y}；octree 再替换 {z}；重复占位符全部替换', () => {
    expect(expandTileTemplate('content/{level}/{x}/{y}.glb', { level: 2, x: 3, y: 1 })).toBe('content/2/3/1.glb');
    expect(
      expandTileTemplate('subtrees/{level}/{x}/{y}/{z}.subtree', { level: 4, x: 11, y: 2, z: 7 })
    ).toBe('subtrees/4/11/2/7.subtree');
    expect(expandTileTemplate('{x}-{x}/{level}/{y}-{level}', { level: 0, x: 0, y: 0 })).toBe('0-0/0/0-0');
  });

  it('z = 0 视为有效值；未给 z 时模板里的 {z} 原样保留（同 CesiumJS）；未知占位符不动', () => {
    expect(expandTileTemplate('{level}/{x}/{y}/{z}', { level: 1, x: 0, y: 0, z: 0 })).toBe('1/0/0/0');
    expect(expandTileTemplate('{level}/{x}/{y}/{z}', { level: 1, x: 0, y: 0 })).toBe('1/0/0/{z}');
    expect(expandTileTemplate('tiles/{level}/{x}/{y}/{feature}.b3dm', { level: 1, x: 1, y: 0 })).toBe(
      'tiles/1/1/0/{feature}.b3dm'
    );
  });

  it('非法坐标 → 抛错', () => {
    expect(() => expandTileTemplate('{x}', { level: 0, x: -1, y: 0 })).toThrow(/x must be a non-negative integer/);
    expect(() => expandTileTemplate('{level}', { level: 1.5, x: 0, y: 0 })).toThrow(/level must be a non-negative integer/);
    expect(() => expandTileTemplate('{z}', { level: 0, x: 0, y: 0, z: -2 })).toThrow(/z must be a non-negative integer/);
  });
});

describe('ImplicitTiling.mortonIndex（AVAILABILITY.adoc 示例逐条核对）', () => {
  it('四叉树 interleaveBits 规范示例', () => {
    expect(mortonIndex(0b11, 0b00)).toBe(0b0101);
    expect(mortonIndex(0b1010, 0b0011)).toBe(0b01001110);
    expect(mortonIndex(0b0110, 0b0101)).toBe(0b00110110);
    expect(mortonIndex(0, 0)).toBe(0);
  });

  it('八叉树 interleaveBits 规范示例（x→3i, y→3i+1, z→3i+2）', () => {
    expect(mortonIndex(0b001, 0b010, 0b100)).toBe(0b100010001);
    expect(mortonIndex(0b111, 0b000, 0b111)).toBe(0b101101101);
    expect(mortonIndex(0, 0, 0)).toBe(0);
  });

  it('非法输入与超出精确范围 → 抛错', () => {
    expect(() => mortonIndex(-1, 0)).toThrow(/non-negative integer/);
    expect(() => mortonIndex(0.5, 0)).toThrow(/non-negative integer/);
    // 2D：26 位 × 2 = 52 位可精确；27 位 × 2 = 54 位超 53
    expect(mortonIndex(2 ** 25, 0)).toBe(2 ** 50);
    expect(() => mortonIndex(2 ** 26, 0)).toThrow(/too large/);
    // 3D：17 位 × 3 = 51 位可精确；18 位 × 3 = 54 位超 53
    expect(() => mortonIndex(2 ** 18, 0, 0)).toThrow(/too large/);
  });
});

describe('ImplicitTiling.availabilityIndex / 计数', () => {
  it('levelOffset + morton 下标（QUADTREE）', () => {
    expect(availabilityIndex({ level: 0, x: 0, y: 0 }, 'QUADTREE')).toBe(0);
    // level 1：levelOffset = 1
    expect(availabilityIndex({ level: 1, x: 0, y: 0 }, 'QUADTREE')).toBe(1);
    expect(availabilityIndex({ level: 1, x: 1, y: 0 }, 'QUADTREE')).toBe(2);
    expect(availabilityIndex({ level: 1, x: 0, y: 1 }, 'QUADTREE')).toBe(3);
    expect(availabilityIndex({ level: 1, x: 1, y: 1 }, 'QUADTREE')).toBe(4);
    // level 2：levelOffset = 5；morton(3,3) = 15
    expect(availabilityIndex({ level: 2, x: 3, y: 3 }, 'QUADTREE')).toBe(20);
  });

  it('levelOffset + morton 下标（OCTREE）与越界抛错', () => {
    expect(availabilityIndex({ level: 0, x: 0, y: 0, z: 0 }, 'OCTREE')).toBe(0);
    expect(availabilityIndex({ level: 1, x: 0, y: 0, z: 0 }, 'OCTREE')).toBe(1);
    expect(availabilityIndex({ level: 1, x: 1, y: 0, z: 0 }, 'OCTREE')).toBe(2);
    expect(availabilityIndex({ level: 1, x: 0, y: 1, z: 0 }, 'OCTREE')).toBe(3);
    expect(availabilityIndex({ level: 1, x: 0, y: 0, z: 1 }, 'OCTREE')).toBe(5);
    expect(availabilityIndex({ level: 1, x: 1, y: 1, z: 1 }, 'OCTREE')).toBe(8);
    expect(() => availabilityIndex({ level: 1, x: 2, y: 0 }, 'QUADTREE')).toThrow(/out of range/);
    expect(() => availabilityIndex({ level: 1, x: 0, y: 0 }, 'OCTREE')).toThrow(/out of range/);
  });

  it('子树节点数 (N^L−1)/(N−1) 与子子树数 N^L', () => {
    expect(branchingFactor('QUADTREE')).toBe(4);
    expect(branchingFactor('OCTREE')).toBe(8);
    expect(subtreeNodeCount(1, 'QUADTREE')).toBe(1);
    expect(subtreeNodeCount(2, 'QUADTREE')).toBe(5);
    expect(subtreeNodeCount(3, 'QUADTREE')).toBe(21);
    expect(subtreeNodeCount(7, 'QUADTREE')).toBe(5461);
    expect(subtreeNodeCount(2, 'OCTREE')).toBe(9);
    expect(subtreeNodeCount(3, 'OCTREE')).toBe(73);
    expect(subtreeNodeCount(4, 'OCTREE')).toBe(585);
    expect(childSubtreeCount(2, 'QUADTREE')).toBe(16);
    expect(childSubtreeCount(2, 'OCTREE')).toBe(64);
    expect(childSubtreeCount(0, 'OCTREE')).toBe(1);
    expect(() => subtreeNodeCount(-1, 'QUADTREE')).toThrow(/non-negative integer/);
    expect(() => childSubtreeCount(27, 'QUADTREE')).toThrow(/too large/);
    expect(() => branchingFactor('BINARY' as unknown as 'QUADTREE')).toThrow(/unknown subdivisionScheme/);
  });
});

describe('ImplicitTiling.childCoordinates / childGeometricError', () => {
  it('四叉树子坐标：x 取 childIndex bit0、y 取 bit1', () => {
    const parent = { level: 0, x: 0, y: 0 };
    expect([0, 1, 2, 3].map((i) => childCoordinates(parent, i, 'QUADTREE'))).toEqual([
      { level: 1, x: 0, y: 0 },
      { level: 1, x: 1, y: 0 },
      { level: 1, x: 0, y: 1 },
      { level: 1, x: 1, y: 1 },
    ]);
    expect(childCoordinates({ level: 1, x: 1, y: 1 }, 2, 'QUADTREE')).toEqual({ level: 2, x: 2, y: 3 });
  });

  it('八叉树子坐标：z 取 bit2', () => {
    expect(childCoordinates({ level: 0, x: 0, y: 0, z: 0 }, 5, 'OCTREE')).toEqual({ level: 1, x: 1, y: 0, z: 1 });
    expect(childCoordinates({ level: 1, x: 1, y: 0, z: 1 }, 6, 'OCTREE')).toEqual({ level: 2, x: 2, y: 1, z: 3 });
    expect(() => childCoordinates({ level: 0, x: 0, y: 0 }, 4, 'QUADTREE')).toThrow(/childIndex 4 out of range/);
    expect(() => childCoordinates({ level: 0, x: 0, y: 0, z: 0 }, -1, 'OCTREE')).toThrow(/out of range/);
  });

  it('子几何误差 = 父 / 2；非法父值抛错', () => {
    expect(childGeometricError(100)).toBe(50);
    expect(childGeometricError(5)).toBe(2.5);
    expect(childGeometricError(0)).toBe(0);
    expect(() => childGeometricError(-1)).toThrow(/geometricError/);
    expect(() => childGeometricError(Number.NaN)).toThrow(/geometricError/);
  });
});

describe('ImplicitTiling 包围体细分', () => {
  const boxRoot: BoundingVolume = {
    box: [0, 0, 0, 10, 0, 0, 0, 20, 0, 0, 0, 30], // 中心 0；半轴 x=(10,0,0) y=(0,20,0) z=(0,0,30)
  };
  const regionRoot: BoundingVolume = {
    region: [-1, 0.5, -0.5, 1, 0, 100], // west, south, east, north, minH, maxH
  };

  it('box：quadtree 只切 x/y（z 半轴不变），子中心按半格偏移', () => {
    expect(subdivideBoundingVolume(boxRoot, 0, 'QUADTREE')).toEqual({
      box: [-5, -10, 0, 5, 0, 0, 0, 10, 0, 0, 0, 30],
    });
    expect(subdivideBoundingVolume(boxRoot, 3, 'QUADTREE')).toEqual({
      box: [5, 10, 0, 5, 0, 0, 0, 10, 0, 0, 0, 30],
    });
    // level 2 (x=1, y=0)：scale 0.25 → mx = -0.25、my = -0.75
    expect(deriveBoundingVolume(boxRoot, { level: 2, x: 1, y: 0 }, 'QUADTREE')).toEqual({
      box: [-2.5, -15, 0, 2.5, 0, 0, 0, 5, 0, 0, 0, 30],
    });
    // level 0 → 原样拷贝
    const root = deriveBoundingVolume(boxRoot, { level: 0, x: 0, y: 0 }, 'QUADTREE');
    expect(root).toEqual({ box: boxRoot.box });
    expect(root.box).not.toBe(boxRoot.box);
  });

  it('box：octree 三轴都切；subdivide(childIndex) 与 derive(level 1, bits) 等价', () => {
    const expected = { box: [5, -10, 15, 5, 0, 0, 0, 10, 0, 0, 0, 15] }; // child 5 → x=1,y=0,z=1
    expect(subdivideBoundingVolume(boxRoot, 5, 'OCTREE')).toEqual(expected);
    expect(deriveBoundingVolume(boxRoot, { level: 1, x: 1, y: 0, z: 1 }, 'OCTREE')).toEqual(expected);
  });

  it('box：旋转半轴（非轴对齐）也按半轴向量线性偏移', () => {
    const rotated: BoundingVolume = { box: [100, 200, 300, 1, 1, 0, -1, 1, 0, 0, 0, 2] };
    // child 1 → x=1, y=0：中心 = C + hx·0.5 + hy·(−0.5)
    expect(subdivideBoundingVolume(rotated, 1, 'QUADTREE')).toEqual({
      box: [101, 200, 300, 0.5, 0.5, 0, -0.5, 0.5, 0, 0, 0, 2],
    });
  });

  it('region：quadtree 切经/纬、高度不变；octree 再切高度', () => {
    expect(subdivideBoundingVolume(regionRoot, 0, 'QUADTREE')).toEqual({
      region: [-1, 0.5, -0.75, 0.75, 0, 100],
    });
    expect(subdivideBoundingVolume(regionRoot, 3, 'QUADTREE')).toEqual({
      region: [-0.75, 0.75, -0.5, 1, 0, 100],
    });
    expect(subdivideBoundingVolume(regionRoot, 5, 'OCTREE')).toEqual({
      region: [-0.75, 0.5, -0.5, 0.75, 50, 100],
    });
    expect(deriveBoundingVolume(regionRoot, { level: 2, x: 3, y: 2 }, 'QUADTREE')).toEqual({
      region: [-0.625, 0.75, -0.5, 0.875, 0, 100],
    });
  });

  it('sphere 不允许 / 多选或缺失包围体 / 非法 region / 非法坐标 → 抛错', () => {
    expect(() =>
      subdivideBoundingVolume({ sphere: [0, 0, 0, 10] }, 0, 'QUADTREE')
    ).toThrow(/sphere bounding volumes cannot be subdivided/);
    expect(() =>
      deriveBoundingVolume({ box: boxRoot.box, region: regionRoot.region }, { level: 0, x: 0, y: 0 }, 'QUADTREE')
    ).toThrow(/exactly one of box \/ region/);
    expect(() => deriveBoundingVolume({}, { level: 0, x: 0, y: 0 }, 'QUADTREE')).toThrow(/exactly one/);
    expect(() => deriveBoundingVolume({ box: [0, 0, 0] }, { level: 0, x: 0, y: 0 }, 'QUADTREE')).toThrow(/12 finite/);
    expect(() =>
      deriveBoundingVolume({ region: [0.5, 0, -0.5, 1, 0, 100] }, { level: 0, x: 0, y: 0 }, 'QUADTREE')
    ).toThrow(/west <= east/);
    expect(() => deriveBoundingVolume(boxRoot, { level: 1, x: 2, y: 0 }, 'QUADTREE')).toThrow(/out of range/);
    expect(() => subdivideBoundingVolume(boxRoot, 8, 'OCTREE')).toThrow(/out of range/);
    expect(() =>
      deriveBoundingVolume(boxRoot, { level: 0, x: 0, y: 0 }, 'BINARY' as unknown as 'QUADTREE')
    ).toThrow(/unknown subdivisionScheme/);
  });
});
