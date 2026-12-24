/**
 * proceduralTree.spec.ts – 程序化树（纯 CPU，不碰 GPU）：3 个变体（0 阔叶 / 1 高窄阔叶 / 2 云杉）。
 *  - 状态 / 确定性：同 seed 逐字节相同、不同 seed 不同；buildTreeVariants 的种子序列 seed / seed+101 / seed+202；
 *  - 不变量：顶点数 = 索引最大值 + 1、索引数是 3 的倍数条、三角形数 ∈ [8k, 48k]、全部数值有限；
 *  - 第 6 轮叶片：半长 0.12~0.20 m（云杉 0.10~0.17）、叶数 20000、每叶 = 沿中脉折起的菱形（6 顶点 / 2 三角形、
 *    折痕 15~25°、叶基 → 叶尖明度渐变）；低位侧枝 1.2~2.2 m；
 *  - 变体规格（G5）：枝下高 1.8~2.4 m（云杉轮生枝从 ~1.4 m 起）、树冠顶 = 名义树高、轮廓半径、树高表；
 *  - 包围盒含全部顶点、`center` 为包围盒中心、`radius` 覆盖全部顶点；
 *  - 画幅覆盖：144 个上半球方向的正交投影（帧右轴 / 帧上轴）全部落在 [−frameHalf, +frameHalf]² 内；
 *  - 属性合法：法线单位长度、颜色非负、ao ∈ [0, 1]（树干 = TREE_BARK_AO）；
 *  - 主干解析圆台（第 5 轮）：根颈外扩倍率公式、地下延伸圈（最低顶点 y = −0.3）、圈半径 = 笔直段半径 × 根颈倍率、
 *    trunkCone[0] = 最底一圈半径；
 *  - 入参校验（前置条件）：非法种子 / 变体 / 尺寸 / 叶数抛 RangeError。
 */
import { describe, expect, it } from 'vitest';
import {
  buildProceduralTree,
  buildTreeVariants,
  FOREST_VARIANT_WEIGHTS,
  TREE_BARK_AO,
  TREE_BARK_COLOR,
  TREE_CONIFER_ASPECT_RANGE,
  TREE_LEAF_ASPECT_RANGE,
  TREE_LEAF_BASE_SHADE,
  TREE_LEAF_FOLD_MAX_DEG,
  TREE_LEAF_FOLD_MIN_DEG,
  TREE_LEAF_MID_SHADE,
  TREE_LEAF_TIP_SHADE,
  TREE_LEAF_TRIS,
  TREE_LEAF_VERTS,
  TREE_LOW_BRANCH_REACH_M,
  TREE_LOW_BRANCH_Y_M,
  TREE_ROOT_DEPTH_M,
  TREE_ROOT_FLARE,
  TREE_ROOT_FLARE_RING_YS,
  TREE_VARIANT_COUNT,
  TREE_VARIANTS,
  TREE_VERTEX_BYTES,
  TREE_VERTEX_FLOATS,
  treeRootFlare,
  type TreeMesh,
} from '../../src/effect/ProceduralTree';

type V3 = [number, number, number];

/** 上半球八面体解码（与烘焙着色器同一公式；独立副本，避免测被测代码自己）。 */
function hemiOctDecode(ux: number, uy: number): V3 {
  const ox = ux * 2 - 1;
  const oy = uy * 2 - 1;
  const px = (ox + oy) / 2;
  const py = (ox - oy) / 2;
  const y = 1 - Math.abs(px) - Math.abs(py);
  const l = Math.hypot(px, y, py);
  return [px / l, y / l, py / l];
}

/** 帧基：r 帧右轴（水平）、u 帧上轴，f 从植物指向观察者。 */
function frameBasis(f: V3): { r: V3; u: V3 } {
  const up: V3 = Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
  let r: V3 = [up[1] * f[2] - up[2] * f[1], up[2] * f[0] - up[0] * f[2], up[0] * f[1] - up[1] * f[0]];
  const rl = Math.hypot(r[0], r[1], r[2]);
  r = [r[0] / rl, r[1] / rl, r[2] / rl];
  const u: V3 = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
  return { r, u };
}

/** 索引最大值 + 1（网格自洽检查用）。 */
function maxIndexPlusOne(t: TreeMesh): number {
  let maxIndex = 0;
  for (let i = 0; i < t.indices.length; i++) if (t.indices[i] > maxIndex) maxIndex = t.indices[i];
  return maxIndex + 1;
}

const same = (a: Float32Array | Uint32Array, b: Float32Array | Uint32Array): boolean =>
  Buffer.compare(Buffer.from(a.buffer, a.byteOffset, a.byteLength), Buffer.from(b.buffer, b.byteOffset, b.byteLength)) === 0;

describe('buildProceduralTree（程序化树：阔叶 / 高窄阔叶 / 云杉）', () => {
  const trees = buildTreeVariants(7);
  const tree = trees[0];

  it('确定性（状态）：同 seed 逐字节相同、不同 seed 不同；三变体种子 = seed / seed+101 / seed+202', () => {
    const again = buildProceduralTree(7);
    expect(again.variant).toBe(0);
    expect(again.vertexCount).toBe(tree.vertexCount);
    expect(again.triangleCount).toBe(tree.triangleCount);
    expect(same(again.vertices, tree.vertices)).toBe(true);
    expect(same(again.indices, tree.indices)).toBe(true);
    expect(again.center).toEqual(tree.center);
    expect(again.radius).toBe(tree.radius);
    expect(again.frameHalf).toBe(tree.frameHalf);
    expect(same(buildProceduralTree(8).vertices, tree.vertices)).toBe(false);
    expect(trees.map((t) => t.variant)).toEqual([0, 1, 2]);
    expect(trees.map((t) => t.seed)).toEqual([7, 108, 209]);
    expect(TREE_VARIANT_COUNT).toBe(3);
    expect(trees).toHaveLength(3);
  });

  it('三个变体的网格自洽：顶点数 = 索引最大值 + 1、索引数是 3 的倍数、三角形数 ∈ [8k, 48k]、全部有限', () => {
    for (const t of trees) {
      expect(t.vertexCount).toBeGreaterThan(0);
      expect(t.vertices.length).toBe(t.vertexCount * TREE_VERTEX_FLOATS);
      expect(t.vertices.byteLength).toBe(t.vertexCount * TREE_VERTEX_BYTES);
      expect(t.indices.length % 3).toBe(0);
      expect(t.triangleCount).toBe(t.indices.length / 3);
      expect(t.triangleCount).toBeGreaterThanOrEqual(8000);
      // 第 6 轮：叶数 9000 → 20000、每叶 2 三角形（折痕菱形）→ 每棵约 4 万三角形（实测 40.7k / 40.7k / 41.8k）
      expect(t.triangleCount).toBeLessThanOrEqual(48000);
      expect(maxIndexPlusOne(t)).toBe(t.vertexCount);
      for (let i = 0; i < t.vertices.length; i++) expect(Number.isFinite(t.vertices[i])).toBe(true);
      expect(t.leafCount).toBe(20000);
      expect(t.bmax[1] - t.bmin[1]).toBeGreaterThan(t.heightM - 0.1);
      expect(t.bmax[1] - t.bmin[1]).toBeLessThan(t.heightM + 0.7);
    }
    // 云杉（轮生枝）与阔叶的三角形数不同 → 三个变体是各自独立构建的
    expect(trees[2].triangleCount).not.toBe(trees[0].triangleCount);
  });

  it('第 6 轮叶片新常量（前置条件）：半长 0.12~0.20 m（云杉针叶 0.10~0.17）、折痕 15~25°、每叶 6 顶点 / 2 三角形、叶基→叶尖明度渐变', () => {
    // 半长范围收窄到 0.09~0.20 m（原 0.24~0.40 → 折纸大平片）；叶数 9000 → 20000
    for (const s of TREE_VARIANTS) {
      expect(s.leafHalf[0]).toBeGreaterThanOrEqual(0.09);
      expect(s.leafHalf[1]).toBeLessThanOrEqual(0.2);
      expect(s.leafHalf[1]).toBeGreaterThan(s.leafHalf[0]);
      expect(s.leafCount).toBe(20000);
    }
    expect(TREE_VARIANTS[0].leafHalf).toEqual([0.12, 0.2]);
    expect(TREE_VARIANTS[1].leafHalf).toEqual([0.12, 0.2]);
    expect(TREE_VARIANTS[2].leafHalf).toEqual([0.1, 0.17]);
    expect(TREE_LEAF_FOLD_MIN_DEG).toBe(15);
    expect(TREE_LEAF_FOLD_MAX_DEG).toBe(25);
    expect(TREE_LEAF_FOLD_MAX_DEG).toBeGreaterThan(TREE_LEAF_FOLD_MIN_DEG);
    expect(TREE_LEAF_VERTS).toBe(6);
    expect(TREE_LEAF_TRIS).toBe(2);
    // 沿叶长：叶基 < 翼中点 < 叶尖（明度渐变单调向上）
    expect(TREE_LEAF_BASE_SHADE).toBeLessThan(TREE_LEAF_MID_SHADE);
    expect(TREE_LEAF_MID_SHADE).toBeLessThan(TREE_LEAF_TIP_SHADE);
    expect(TREE_LEAF_BASE_SHADE).toBeGreaterThan(0.6);
    expect(TREE_LEAF_TIP_SHADE).toBeLessThan(1.3);
    for (const r of [TREE_LEAF_ASPECT_RANGE, TREE_CONIFER_ASPECT_RANGE]) {
      expect(r[0]).toBeGreaterThan(0);
      expect(r[1]).toBeGreaterThan(r[0]);
    }
    expect(TREE_LEAF_ASPECT_RANGE[0]).toBeGreaterThan(TREE_CONIFER_ASPECT_RANGE[0]);   // 阔叶菱形比云杉针叶宽
    // 低位侧枝范围：主干 1.2~2.2 m 处伸出 0.55~1.1 m 的短枝
    expect(TREE_LOW_BRANCH_Y_M).toEqual([1.2, 2.2]);
    expect(TREE_LOW_BRANCH_REACH_M).toEqual([0.55, 1.1]);
  });

  it('第 6 轮每片叶子 6 顶点 / 2 三角形（状态增量）：leafCount 每加 1，顶点数 +6、三角形数 +2；两翼法线各自偏折（不共面）', () => {
    for (const variant of [0, 2]) {
      const a = buildProceduralTree(11, { variant, leafCount: 12 });
      const b = buildProceduralTree(11, { variant, leafCount: 13 });
      expect(b.vertexCount - a.vertexCount).toBe(TREE_LEAF_VERTS);
      expect(b.triangleCount - a.triangleCount).toBe(TREE_LEAF_TRIS);
      // 多出来的 6 个顶点 = 两翼各 3 个：同一片叶的 6 个顶点里存在两组不同法线（折痕两侧），且各自单位长度
      const v = b.vertices;
      const start = a.vertexCount;
      expect(b.vertexCount).toBe(start + 6);
      const normals: number[][] = [];
      for (let k = 0; k < 6; k++) {
        const o = (start + k) * TREE_VERTEX_FLOATS;
        const n = [v[o + 3], v[o + 4], v[o + 5]];
        expect(Math.hypot(n[0], n[1], n[2])).toBeCloseTo(1, 3);
        normals.push(n);
      }
      // 左翼 (0,1,2) 共法线、右翼 (3,4,5) 共法线，两翼法线不同（折角 → 受光有起伏）
      const sameNormal = (p: number[], q: number[]): boolean => Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2]) < 1e-6;
      expect(sameNormal(normals[0], normals[1])).toBe(true);
      expect(sameNormal(normals[0], normals[2])).toBe(true);
      expect(sameNormal(normals[3], normals[5])).toBe(true);
      expect(sameNormal(normals[0], normals[3])).toBe(false);
      // 叶基比叶尖暗（顶点色随叶长渐变）
      const lumAt = (k: number): number => {
        const o = (start + k) * TREE_VERTEX_FLOATS;
        return v[o + 6] + v[o + 7] + v[o + 8];
      };
      expect(lumAt(0)).toBeLessThan(lumAt(1));
      expect(lumAt(1)).toBeLessThan(lumAt(2));
      expect(lumAt(0)).toBeCloseTo(lumAt(3), 4);    // 两翼叶基同色
      expect(lumAt(2)).toBeCloseTo(lumAt(4), 4);    // 两翼叶尖同色
    }
  });

  it('变体规格（G5）：树高 10.2 / 13.6 / 13.0、枝下高 1.8~2.4 m、树冠顶 = 名义树高、混栽比例 60/25/15', () => {
    expect(TREE_VARIANTS.map((s) => s.kind)).toEqual(['broadleaf', 'tall', 'conifer']);
    expect(TREE_VARIANTS.map((s) => s.heightM)).toEqual([10.2, 13.6, 13.0]);
    expect(TREE_VARIANTS.map((s) => s.boleM)).toEqual([2.2, 2.0, 1.8]);
    expect(TREE_VARIANTS.map((s) => s.crownRadius)).toEqual([2.1, 1.55, 2.3]);
    expect(TREE_VARIANTS.map((s) => s.trunkBaseR)).toEqual([0.24, 0.22, 0.2]);
    expect([...FOREST_VARIANT_WEIGHTS]).toEqual([0.6, 0.25, 0.15]);
    expect(FOREST_VARIANT_WEIGHTS.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    for (const t of trees) {
      // 树种在地面原点；第 5 轮起主干向下延伸到 y = −0.3（树根下沉后不露平切）→ 最低顶点在 −0.3
      expect(t.bmin[1]).toBeLessThanOrEqual(-0.25);
      expect(t.bmin[1]).toBeGreaterThanOrEqual(-TREE_ROOT_DEPTH_M - 1e-6);
      expect(t.crown.top).toBeCloseTo(t.heightM, 6);
      expect(t.crown.top).toBeLessThanOrEqual(t.bmax[1] + 0.05);
      expect(t.crown.bottom).toBeGreaterThanOrEqual(1.2);
      expect(t.crown.bottom).toBeLessThanOrEqual(2.4);
      expect(t.crown.radius).toBeGreaterThan(1.5);   // 轮廓半径（高窄型 ~1.7、阔叶 ~2.4、云杉 ~2.8）
      expect(t.crown.radius).toBeLessThan(3.2);
      expect(t.bmax[1]).toBeGreaterThan(t.crown.top - 0.75); // 冠顶叶片探出名义树高一点
    }
    // 阔叶 / 高窄：枝下高在 1.8~2.4 m；云杉轮生枝从 ~1.4 m 起
    expect(trees[0].crown.bottom).toBeGreaterThanOrEqual(1.8);
    expect(trees[1].crown.bottom).toBeGreaterThanOrEqual(1.8);
    expect(trees[2].crown.bottom).toBeGreaterThanOrEqual(1.2);
  });

  it('常量与属性合法：法线单位长度、颜色非负、ao ∈ [0, 1]，树干 = TREE_BARK_AO，叶顶点远多于叶数（每叶 > 2 顶点）', () => {
    expect(TREE_BARK_AO).toBe(0.5);
    for (const c of TREE_BARK_COLOR) expect(c).toBeGreaterThan(0);
    for (const s of TREE_VARIANTS) for (const c of s.leafColor) expect(c).toBeGreaterThan(0);
    for (const t of trees) {
      let leafVerts = 0;
      let barkVerts = 0;
      let aoMin = 1;
      for (let i = 0; i < t.vertexCount; i++) {
        const o = i * TREE_VERTEX_FLOATS;
        const nl = Math.hypot(t.vertices[o + 3], t.vertices[o + 4], t.vertices[o + 5]);
        expect(nl).toBeGreaterThan(0.999);
        expect(nl).toBeLessThan(1.001);
        for (let k = 6; k < 9; k++) expect(t.vertices[o + k]).toBeGreaterThan(0);
        const ao = t.vertices[o + 9];
        expect(ao).toBeGreaterThanOrEqual(0.25);
        expect(ao).toBeLessThanOrEqual(1.0001);
        if (ao > TREE_BARK_AO + 0.001) leafVerts++;
        if (Math.abs(ao - TREE_BARK_AO) < 1e-6) barkVerts++;
        if (ao < aoMin) aoMin = ao;
      }
      // 第 6 轮：每片叶子 = 折痕菱形 6 个独立顶点（两翼法线不同）→ 叶顶点 ≥ 2×叶数（内层 AO ≤ 0.5 的那批不计入）、≤ 6×叶数
      expect(leafVerts).toBeGreaterThanOrEqual(t.leafCount * 2);
      expect(leafVerts).toBeLessThanOrEqual(t.leafCount * TREE_LEAF_VERTS);
      expect(barkVerts).toBeGreaterThan(100);
      expect(aoMin).toBeGreaterThanOrEqual(0.25);
    }
  });

  it('包围盒 / 包围球 / 树高：含全部顶点，center 为盒心，radius 覆盖全部顶点', () => {
    for (const t of trees) {
      const v = t.vertices;
      let maxD = 0;
      for (let i = 0; i < t.vertexCount; i++) {
        const o = i * TREE_VERTEX_FLOATS;
        const x = v[o], y = v[o + 1], z = v[o + 2];
        expect(x).toBeGreaterThanOrEqual(t.bmin[0]);
        expect(x).toBeLessThanOrEqual(t.bmax[0]);
        expect(y).toBeGreaterThanOrEqual(t.bmin[1]);
        expect(y).toBeLessThanOrEqual(t.bmax[1]);
        expect(z).toBeGreaterThanOrEqual(t.bmin[2]);
        expect(z).toBeLessThanOrEqual(t.bmax[2]);
        maxD = Math.max(maxD, Math.hypot(x - t.center[0], y - t.center[1], z - t.center[2]));
      }
      for (let k = 0; k < 3; k++) expect(t.center[k]).toBeCloseTo((t.bmin[k] + t.bmax[k]) / 2, 5);
      expect(t.radius).toBeCloseTo(maxD, 4);
      expect(t.radius).toBeGreaterThan(5);
      // 宽 / 深：阔叶小树冠 ~3.7 m 宽、云杉基宽 ~4.9 m；高窄型最窄 ~2.87 m（第 6 轮叶片半长缩到 0.12~0.20 后叶尖外扩变小）
      expect(t.bmax[0] - t.bmin[0]).toBeGreaterThan(2.7);
      expect(t.bmax[0] - t.bmin[0]).toBeLessThan(6.5);
    }
  });

  it('画幅覆盖（不变量）：144 个方向的投影全部落在 [−frameHalf, +frameHalf]² 内', () => {
    for (const t of [trees[0], trees[2]]) {
      const v = t.vertices;
      const hx = (t.bmax[0] - t.bmin[0]) / 2;
      const hz = (t.bmax[2] - t.bmin[2]) / 2;
      const hy = (t.bmax[1] - t.bmin[1]) / 2;
      expect(t.frameHalf).toBeGreaterThanOrEqual(hx * 1.02 - 1e-6);
      expect(t.frameHalf).toBeGreaterThanOrEqual(hz * 1.02 - 1e-6);
      expect(t.frameHalf).toBeGreaterThanOrEqual(hy * 1.02 - 1e-6);
      let worst = 0;
      for (let j = 0; j < 12; j++) {
        for (let i = 0; i < 12; i++) {
          const f = hemiOctDecode(i / 11, j / 11);
          const { r, u } = frameBasis(f);
          for (let k = 0; k < t.vertexCount; k++) {
            const o = k * TREE_VERTEX_FLOATS;
            const qx = v[o] - t.center[0], qy = v[o + 1] - t.center[1], qz = v[o + 2] - t.center[2];
            const x = Math.abs(qx * r[0] + qy * r[1] + qz * r[2]);
            const y = Math.abs(qx * u[0] + qy * u[1] + qz * u[2]);
            if (x > worst) worst = x;
            if (y > worst) worst = y;
          }
        }
      }
      // 绝不越界，且最远投影用满至少 80% 画幅（画幅没有离谱浪费）
      expect(worst).toBeLessThanOrEqual(t.frameHalf + 1e-3);
      expect(worst).toBeGreaterThan(t.frameHalf * 0.8);
    }
  });

  it('叶数可配：leafCount = 0 仍有树干与枝条且网格自洽；高度缩放不改确定性', () => {
    for (const variant of [0, 2]) {
      const bare = buildProceduralTree(3, { variant, leafCount: 0 });
      expect(bare.leafCount).toBe(0);
      expect(bare.triangleCount).toBeGreaterThan(20);
      // 只剩树干 + 枝管 + 第 6 轮低位短枝（每根 20 三角形）：云杉轮生枝最多 15 层 × 7 根 × 16 + 主干 384 + 低位枝 ≤ 40 ≈ 2100
      expect(bare.triangleCount).toBeLessThan(2600);
      expect(bare.indices.length % 3).toBe(0);
      expect(maxIndexPlusOne(bare)).toBe(bare.vertexCount);
    }
    const small = buildProceduralTree(7, { heightM: 6 });
    expect(small.bmax[1] - small.bmin[1]).toBeLessThan(7);
    expect(small.frameHalf).toBeLessThan(tree.frameHalf);
    expect(small.crown.top).toBeCloseTo(6, 6);
  });

  it('主干解析圆台（R1/R5）：根颈外扩 + 地下延伸圈，圈半径 = 笔直段半径 × 根颈倍率，圆台根部 = 最底一圈', () => {
    // TREE_BARK_COLOR 第 3 轮提亮到 (0.26, 0.19, 0.13)（原 0.135/0.09/0.055 叠 AO 后近黑）
    expect([...TREE_BARK_COLOR]).toEqual([0.26, 0.19, 0.13]);
    // 根颈倍率公式（不变量）：y = 0 为 1.7，单调收敛到 1；地下取 y = 0 的值
    expect(treeRootFlare(0)).toBeCloseTo(1 + TREE_ROOT_FLARE, 12);
    expect(treeRootFlare(-0.3)).toBeCloseTo(treeRootFlare(0), 12);
    expect(treeRootFlare(0.5)).toBeCloseTo(1 + 0.7 * Math.exp(-0.5 / 0.35), 12);
    expect(treeRootFlare(5)).toBeLessThan(1.01);
    expect(TREE_ROOT_FLARE).toBe(0.7);
    expect(TREE_ROOT_DEPTH_M).toBe(0.3);
    for (let v = 0; v < 3; v++) {
      const t = trees[v];
      const spec = TREE_VARIANTS[v];
      const [r0, rTop, yTop] = t.trunkCone;
      // 根部半径 = 笔直段底部半径 × 1.7（根颈外扩）；最底一圈半径 > 笔直段（未外扩）半径
      expect(r0).toBeCloseTo(spec.trunkBaseR * (1 + TREE_ROOT_FLARE), 5);
      expect(r0).toBeGreaterThan(spec.trunkBaseR * 1.5);
      expect(rTop).toBeGreaterThan(0.05);
      expect(rTop).toBeLessThan(r0 * 0.85);         // 自下而上收分
      expect(yTop).toBeGreaterThan(3);              // 笔直段至少到 3 m 以上
      expect(yTop).toBeLessThan(6);
      // 未外扩的笔直段半径（独立公式；默认名义高度 k = 1）：阔叶 / 高窄 yEnd = 0.8H、指数 0.85；云杉 yEnd = H、指数 0.75
      const conifer = spec.kind === 'conifer';
      const yEnd = (conifer ? 1.0 : 0.80) * t.heightM;
      const exp = conifer ? 0.75 : 0.85;
      const straight = (y: number): number =>
        spec.trunkBaseR + (spec.trunkTopR - spec.trunkBaseR) * Math.pow(Math.min(1, Math.max(0, y / yEnd)), exp);
      const expectR = (y: number): number => straight(y) * treeRootFlare(y);
      // 树干最先写入网格：地下延伸 1 圈 + 地面 1 圈 + 根颈加密圈（只留低于第 2 个控制点的）+ 原控制点 pts[1..5] 5 圈
      const yStep = yTop / 2;                        // pts[1] 高度（0.16H / 0.2H），pts[2] = yTop
      const flareCount = TREE_ROOT_FLARE_RING_YS.filter((y) => y < yStep * 0.95).length;
      expect(flareCount).toBe(6);
      const rings = 2 + flareCount + 5;              // 13 圈 × 16 棱
      // 前 2 + flareCount + 2 圈（地下 / 地面 / 加密圈 / pts[1] / pts[2]）严格落在「笔直段 × 根颈倍率」剖面上
      const exactRings = 2 + flareCount + 2;
      for (let ring = 0; ring < exactRings; ring++) {
        const yRing = ring === 0 ? -TREE_ROOT_DEPTH_M
          : ring === 1 ? 0
            : ring - 2 < flareCount ? TREE_ROOT_FLARE_RING_YS[ring - 2]
              : yStep * (ring - 1 - flareCount);
        for (let k = 0; k < 16; k++) {
          const o = (ring * 16 + k) * TREE_VERTEX_FLOATS;
          const x = t.vertices[o], y = t.vertices[o + 1], z = t.vertices[o + 2];
          expect(Math.abs(y - yRing)).toBeLessThan(0.01);
          // 半径与公式差 < 1.2 cm（第 3 控制点处的法平面随主干切线略倾 → ±3 mm 起伏）：解析圆台与网格一致
          expect(Math.abs(Math.hypot(x, z) - expectR(yRing))).toBeLessThan(0.012);
          // 法线径向朝外
          const nl = Math.hypot(t.vertices[o + 3], t.vertices[o + 5]);
          expect(nl).toBeGreaterThan(0.98);
          expect(Math.abs(t.vertices[o + 4])).toBeLessThan(0.05);
          expect(t.vertices[o + 9]).toBe(TREE_BARK_AO);
        }
      }
      // 最底一圈（顶点 0..15）半径 = trunkCone[0]（解析圆台的根部半径与网格一致）；地下段是等径圆柱（同 y = 0 那圈）
      for (let k = 0; k < 16; k++) {
        const o = k * TREE_VERTEX_FLOATS;
        expect(Math.hypot(t.vertices[o], t.vertices[o + 2])).toBeCloseTo(r0, 5);
        expect(t.vertices[o + 1]).toBeCloseTo(-TREE_ROOT_DEPTH_M, 5);
      }
      // 笔直段顶端半径 = 未外扩顶端半径 × 根颈倍率（≈ 1，远处锥形几乎不变粗）
      expect(rTop).toBeCloseTo(straight(yTop) * treeRootFlare(yTop), 5);
      expect(t.vertexCount).toBeGreaterThanOrEqual(rings * 16);
    }
  });

  it('入参校验（前置条件）：非法 seed / 变体 / 尺寸 / 叶数抛 RangeError', () => {
    expect(() => buildProceduralTree(1.5)).toThrow(RangeError);
    expect(() => buildProceduralTree(1, { variant: 3 })).toThrow(RangeError);
    expect(() => buildProceduralTree(1, { variant: -1 })).toThrow(RangeError);
    expect(() => buildProceduralTree(1, { variant: 1.5 })).toThrow(RangeError);
    expect(() => buildProceduralTree(1, { heightM: 0 })).toThrow(RangeError);
    expect(() => buildProceduralTree(1, { leafCount: -1 })).toThrow(RangeError);
    expect(() => buildProceduralTree(1, { leafCount: 2.5 })).toThrow(RangeError);
    expect(() => buildProceduralTree(1, { heightM: Number.NaN })).toThrow(RangeError);
  });
});
