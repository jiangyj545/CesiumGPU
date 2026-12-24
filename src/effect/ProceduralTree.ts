/**
 * ProceduralTree - 程序化树网格（确定性，3 个变体），供替身图集烘焙（`ForestAtlas`）使用。
 *
 * 大白话：用「固定种子的随机数」种树。第 2 轮起一棵树不再是「光杆 + 绿球」：枝下高（树干没有被
 * 树叶遮住的那一段）2 m 出头，树冠由 5~7 个「鼓包」拼成不规则轮廓，从 2.2 m 一直包到树顶；
 * 另外加两个变体——高窄型阔叶树、云杉类针叶树——三个变体烘成图集的 3 层，布点按 60/25/15 混栽。
 *
 * 专业版：
 * - 坐标系 = 植物空间：y 向上、地面在原点、单位米。第 5 轮起主干带根颈外扩（`treeRootFlare`）并向下延伸到
 *   y = −`TREE_ROOT_DEPTH_M`（树根下沉后不露平切）；同一份网格既烘图集，也直接作为「近景真网格」画（`ForestScene`）；
 * - 顶点交错 `pos3 + normal3 + color3 + ao1`（40 B）+ `Uint32Array` 索引。`color` 是**线性反照率**
 *   （albedo，材质自身颜色，不含光照），`ao` 是烘焙用的环境光遮蔽（Ambient Occlusion）；
 * - 叶片 = 沿中脉折起的菱形（第 6 轮重做：两翼各一个三角形 = 2 三角形 / 6 顶点；半长 0.12~0.20 m；两翼法线各自
 *   偏折 15~25°、叶基 → 叶尖明度渐变）；烘焙时不剔除背面，所以单面网格就是双面叶片；
 * - 第 6 轮另加：主干 1.2~2.2 m 处 1~2 根低位短侧枝（根粗梢细的短管 + 2~4 片小叶）——近景树干不再是一根光杆；
 * - 元数据给运行时着色 / 落影用：`center / radius / frameHalf`（画幅与深度归一）、`crownCenter`
 *   （树冠球面法线的中心）、`crownRadius`（落影半轴基准）、`crownBottom / crownTop`（AO 随高度衰减）；
 * - `frameHalf` 是「正方形正交画幅」的半边长：图集 144 个烘焙方向上整棵树的投影都落在
 *   `[-frameHalf, +frameHalf]²` 里（顶点在帧右轴 / 帧上轴上的最大投影 × 1.02）；
 * - 全部随机数来自种子 LCG（`createLcg`，线性同余发生器），同 seed 逐字节相同。
 */

import { createLcg } from './VegetationPlacement';

/** 三维向量（植物空间，米）。 */
export type TreeVec3 = [number, number, number];

/** 每顶点浮点数：pos3 + normal3 + color3 + ao1。 */
export const TREE_VERTEX_FLOATS = 10;
/** 每顶点字节数。 */
export const TREE_VERTEX_BYTES = TREE_VERTEX_FLOATS * 4;
/**
 * 树皮线性反照率基色（暖褐；逐段再乘 0.85~1.15 的噪声、逐纵向棱乘 0.72~1.28 的条纹噪声）。
 * 第 3 轮从 (0.135, 0.09, 0.055) 提亮：再叠 AO / 环境光后林内近景的树干几乎是黑色剪影。
 */
export const TREE_BARK_COLOR: Readonly<TreeVec3> = [0.26, 0.19, 0.13];
/** 树干的环境光遮蔽。 */
export const TREE_BARK_AO = 0.5;
/** 变体数（= 图集层数）。 */
export const TREE_VARIANT_COUNT = 3;
/** 混栽比例：阔叶 / 高窄阔叶 / 云杉（和为 1）。 */
export const FOREST_VARIANT_WEIGHTS: readonly number[] = [0.60, 0.25, 0.15];

/** 变体种类。 */
export type TreeVariantKind = 'broadleaf' | 'tall' | 'conifer';

/** 变体尺寸表（名义值，米；`heightM` 选项整体等比缩放）。 */
export interface TreeVariantSpec {
  kind: TreeVariantKind;
  /** 名义树高。 */
  heightM: number;
  /** 枝下高（树冠底部）。 */
  boleM: number;
  /** 树冠水平半径。 */
  crownRadius: number;
  /** 树干基部 / 顶端半径。 */
  trunkBaseR: number;
  trunkTopR: number;
  /** 叶片半长范围（米）：第 6 轮从 0.28~0.40 缩到 0.12~0.20（折纸大平片 → 细碎小叶），叶数同步翻倍。 */
  leafHalf: readonly [number, number];
  /** 叶片数（第 6 轮 9000 → 20000：每叶 2 三角形 → 每棵约 4 万三角形）。 */
  leafCount: number;
  /** 叶片线性反照率基色。 */
  leafColor: TreeVec3;
}

/** 0 = 阔叶树（圆冠、鼓包轮廓）、1 = 高窄型阔叶树、2 = 云杉类针叶树（圆锥冠）。 */
export const TREE_VARIANTS: readonly TreeVariantSpec[] = [
  {
    kind: 'broadleaf', heightM: 10.2, boleM: 2.2, crownRadius: 2.1, trunkBaseR: 0.24, trunkTopR: 0.07,
    leafHalf: [0.12, 0.20], leafCount: 20000, leafColor: [0.054, 0.20, 0.024],
  },
  {
    kind: 'tall', heightM: 13.6, boleM: 2.0, crownRadius: 1.55, trunkBaseR: 0.22, trunkTopR: 0.05,
    leafHalf: [0.12, 0.20], leafCount: 20000, leafColor: [0.051, 0.185, 0.029],
  },
  {
    kind: 'conifer', heightM: 13.0, boleM: 1.8, crownRadius: 2.3, trunkBaseR: 0.20, trunkTopR: 0.02,
    leafHalf: [0.10, 0.17], leafCount: 20000, leafColor: [0.036, 0.125, 0.037],
  },
];

/** 叶片折痕角范围（度）：菱形叶片沿中脉折起，两翼各抬 15~25°（两翼法线各自偏折 → 同一片叶两面受光不同）。 */
export const TREE_LEAF_FOLD_MIN_DEG = 15;
export const TREE_LEAF_FOLD_MAX_DEG = 25;
/** 每片叶子的顶点数（两翼各 3 个独立顶点：折痕两侧法线不同，不共享顶点）。 */
export const TREE_LEAF_VERTS = 6;
/** 每片叶子的三角形数（沿中脉两条）。 */
export const TREE_LEAF_TRIS = 2;
/** 沿叶长（叶基 → 翼中点 → 叶尖）的明度倍率：叶基偏暗、叶尖偏亮。 */
export const TREE_LEAF_BASE_SHADE = 0.78;
export const TREE_LEAF_MID_SHADE = 0.97;
export const TREE_LEAF_TIP_SHADE = 1.12;
/** 每片叶子的宽度比范围（半宽 = half · aspect）。 */
export const TREE_LEAF_ASPECT_RANGE: readonly [number, number] = [0.62, 0.92];
/** 云杉针叶的宽度比范围（更窄）。 */
export const TREE_CONIFER_ASPECT_RANGE: readonly [number, number] = [0.36, 0.66];
/** 低位侧枝（第 6 轮）：主干上 1~2 根短枝管的高度范围（米）与长度范围（米）。 */
export const TREE_LOW_BRANCH_Y_M: readonly [number, number] = [1.2, 2.2];
export const TREE_LOW_BRANCH_REACH_M: readonly [number, number] = [0.55, 1.10];

/** 构建选项（全部可选）。 */
export interface TreeMeshOptions {
  /** 随机种子（整数，缺省 1）。 */
  seed?: number;
  /** 变体序号 0 / 1 / 2（缺省 0）。 */
  variant?: number;
  /** 名义树高（米，> 0；缺省取变体表，整体等比缩放）。 */
  heightM?: number;
  /** 叶片数（≥ 0 的整数，缺省取变体表）。 */
  leafCount?: number;
}

/** 树冠形状（着色 / 落影用的解析描述，植物空间）。 */
export interface TreeCrownShape {
  /** 树冠中心（树冠球面法线的中心）。 */
  center: TreeVec3;
  /** 树冠底部 / 顶部高度（米）。 */
  bottom: number;
  top: number;
  /** 树冠水平最大半径（米）。 */
  radius: number;
}

/** 程序化树网格 + 替身图集需要的元数据。 */
export interface TreeMesh {
  /** 交错顶点：`pos3 + normal3 + color3 + ao1`（40 B/顶点）。 */
  vertices: Float32Array<ArrayBuffer>;
  /** 三角形列表索引（uint32）。 */
  indices: Uint32Array<ArrayBuffer>;
  /** 顶点数 = `indices` 最大值 + 1。 */
  vertexCount: number;
  /** 三角形数。 */
  triangleCount: number;
  /** 包围盒中心（植物空间，米）——替身画幅的中心。 */
  center: TreeVec3;
  /** 包围球半径（米，以 `center` 为心）——图集深度以它归一到 [-1, 1]。 */
  radius: number;
  /** 正方形正交画幅的半边长（米）。 */
  frameHalf: number;
  /** 包围盒最小角 / 最大角（含全部顶点）。 */
  bmin: TreeVec3;
  bmax: TreeVec3;
  /** 名义树高（米）。 */
  heightM: number;
  /** 叶片数。 */
  leafCount: number;
  /** 本次构建用的种子 / 变体序号。 */
  seed: number;
  variant: number;
  /** 树冠形状。 */
  crown: TreeCrownShape;
  /** 主干解析圆台（近景着色器据此把树干修成光滑圆柱——替身图集只有 4 cm 纹素做不到）：
   *  `[0]` y = 0（根部，含根颈外扩）处半径 = 网格最底一圈的半径、`[1]` y = `[2]` 处半径、`[2]` 笔直段的
   *  顶端高度（米）。`[0] → [1]` 只是线性近似：真实半径 = 笔直段半径 × 根颈倍率（`treeRootFlare`），
   *  着色器按同一倍率分成根颈 / 笔直两段求交。主干的前 3 个控制点（含这一段）严格落在植物 y 轴上。 */
  trunkCone: readonly [number, number, number];
}

type V = number[];

function sub3(a: V, b: V): V {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross3(a: V, b: V): V {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize3(a: V): V {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 1, 0];
}

/** smoothstep 阶跃：`x ≤ e0` → 0，`x ≥ e1` → 1。 */
function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/** 两点线性插值（t ∈ [0, 1]）。 */
function lerp3(a: V, b: V, t: number): V {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** 球面均匀随机单位向量（y 向上）。 */
function randomUnit(rng: () => number): V {
  const y = rng() * 2 - 1;
  const a = rng() * Math.PI * 2;
  const rr = Math.sqrt(Math.max(0, 1 - y * y));
  return [rr * Math.cos(a), y, rr * Math.sin(a)];
}

/** 主干棱数（16：近景替身放大后圆柱法线够圆滑；枝条仍用 4~5 棱）。 */
const TRUNK_SIDES = 16;

/**
 * 根颈外扩（第 5 轮）：笔直段半径乘 `1 + TREE_ROOT_FLARE·exp(−y / TREE_ROOT_FLARE_SCALE_M)`
 * ——离地越近越粗（y = 0 处 1.7 倍，0.5 m 处 1.17 倍，1.5 m 外 ≤ 1.03 倍）。公式本身连续收敛，
 * 所以对整段笔直树干施加（只在 0.5 m 内截断会出现台阶）。
 */
export const TREE_ROOT_FLARE = 0.7;
/** 根颈外扩的衰减尺度（米）。 */
export const TREE_ROOT_FLARE_SCALE_M = 0.35;
/** 主干向下延伸的深度（米）：树根下沉后不露平切，最低一圈在 y = −0.3。 */
export const TREE_ROOT_DEPTH_M = 0.3;
/** 根颈段加密圈的高度（米，绝对值；只保留低于第 2 个控制点的那些）。 */
export const TREE_ROOT_FLARE_RING_YS: readonly number[] = [0.08, 0.18, 0.32, 0.5, 0.8, 1.15];

/** 根颈外扩倍率：`y < 0`（地下延伸段）取 `y = 0` 的值 → 最底一圈与地面一圈同粗。 */
export function treeRootFlare(y: number): number {
  return 1 + TREE_ROOT_FLARE * Math.exp(-Math.max(y, 0) / TREE_ROOT_FLARE_SCALE_M);
}

/** 树干管的圈（植物空间，自下而上）+ 解析圆台参数。 */
interface TrunkRings {
  pts: V[];
  radii: number[];
  shades: number[];
  /** `[根部（y = 0）处半径 = 最底一圈半径, 笔直段顶端半径, 笔直段顶端高度]`。 */
  cone: [number, number, number];
}

/**
 * 在原 6 个主干控制点之下铺「地下延伸圈 + 根颈加密圈」，全部控制点半径乘根颈外扩倍率。
 * `pts[0]`（y = 0）由地面一圈替代；`pts[1..]` 原样接在加密圈之后（高度必须高于加密圈，故加密圈
 * 只保留低于 `pts[1]` 的那些）。`radiusAt` = 未外扩的笔直段半径（按高度）。
 */
function buildTrunkRings(
  pts: V[], radii: number[], shades: number[], radiusAt: (y: number) => number,
): TrunkRings {
  const rootR = radii[0] * treeRootFlare(0);
  const ringPts: V[] = [];
  const ringR: number[] = [];
  const ringS: number[] = [];
  ringPts.push([0, -TREE_ROOT_DEPTH_M, 0], [0, 0, 0]);
  ringR.push(rootR, rootR);
  ringS.push(shades[0], shades[0]);
  for (const y of TREE_ROOT_FLARE_RING_YS) {
    if (!(y < pts[1][1] * 0.95)) break;
    ringPts.push([0, y, 0]);
    ringR.push(radiusAt(y) * treeRootFlare(y));
    ringS.push(shades[0]);
  }
  let topR = radii[radii.length - 1];
  for (let i = 1; i < pts.length; i++) {
    ringPts.push(pts[i]);
    ringR.push(radii[i] * treeRootFlare(pts[i][1]));
    ringS.push(shades[i]);
    if (i === 2) topR = ringR[ringR.length - 1];
  }
  return { pts: ringPts, radii: ringR, shades: ringS, cone: [rootR, topR, pts[2][1]] };
}

/**
 * 沿折线铺一根「管」（树干 / 枝）：每个控制点处按切向建立正交基、生成一圈顶点，相邻两圈拼成
 * `sides` 个四边形。顶点法线 = 径向朝外；颜色 = 树皮基色 × 倍率（× `columnShade[k]`：该纵向棱的
 * 条纹倍率，只有主干给）；ao = `TREE_BARK_AO`。
 */
function addTube(
  verts: number[], indices: number[], pts: V[], radii: number[], shades: number[], sides: number,
  columnShade?: readonly number[],
): void {
  const rings = pts.length;
  const base = verts.length / TREE_VERTEX_FLOATS;
  const bark = TREE_BARK_COLOR;
  for (let i = 0; i < rings; i++) {
    const a = pts[Math.max(0, i - 1)];
    const b = pts[Math.min(rings - 1, i + 1)];
    const t = normalize3(sub3(b, a));
    const ref: V = Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const u = normalize3(cross3(t, ref));
    const v = cross3(t, u);
    const r = radii[i];
    const sh = shades[i];
    for (let k = 0; k < sides; k++) {
      const ang = (Math.PI * 2 * k) / sides;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const nx = u[0] * ca + v[0] * sa;
      const ny = u[1] * ca + v[1] * sa;
      const nz = u[2] * ca + v[2] * sa;
      const cs = columnShade ? columnShade[k] : 1;
      verts.push(
        pts[i][0] + nx * r, pts[i][1] + ny * r, pts[i][2] + nz * r,
        nx, ny, nz,
        bark[0] * sh * cs, bark[1] * sh * cs, bark[2] * sh * cs,
        TREE_BARK_AO,
      );
    }
  }
  for (let i = 0; i < rings - 1; i++) {
    for (let k = 0; k < sides; k++) {
      const k1 = (k + 1) % sides;
      const a0 = base + i * sides + k;
      const a1 = base + i * sides + k1;
      const b0 = a0 + sides;
      const b1 = a1 + sides;
      indices.push(a0, b0, a1, a1, b0, b1);
    }
  }
}

/**
 * 一片叶子 = 沿中脉折起的菱形（第 6 轮重做；两翼各一个三角形 → 2 三角形 / 6 顶点）：
 * - 中心 `p`、外法线 `n`、半长 `half`（叶基 p − ax·half → 叶尖 p + ax·half）、宽比 `aspect`（翼半宽 hb = half·aspect）；
 * - 折痕：翼中点 L / R 在叶中点两侧沿翼方向伸 hb·cosθ、并沿法线抬 hb·sinθ（θ = `foldDeg` ∈ 15~25°）→ 叶片成 V 形；
 * - 两翼法线各自绕中脉偏折 θ：nL = n·cosθ − bx·sinθ、nR = n·cosθ + bx·sinθ（受光有起伏，不再是一张平纸）；
 * - 沿叶长渐变明度：叶基 `TREE_LEAF_BASE_SHADE` → 翼中点 `TREE_LEAF_MID_SHADE` → 叶尖 `TREE_LEAF_TIP_SHADE`；
 * - 顶点顺序：左翼 (B, L, T) + 右翼 (B, T, R)，共 6 顶点 + 6 索引（折痕两侧法线不同，不共享顶点）。
 */
function addLeaf(
  verts: number[], indices: number[], p: V, n: V, half: number, aspect: number, spin: number,
  r: number, g: number, b: number, ao: number, foldDeg: number,
): void {
  const ref: V = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
  const e1 = normalize3(cross3(n, ref));
  const e2 = cross3(n, e1);
  const c = Math.cos(spin);
  const s = Math.sin(spin);
  // 叶片平面内的两条半轴单位向量：ax = 叶长方向（中脉），bx = 叶宽方向
  const ax: V = [e1[0] * c + e2[0] * s, e1[1] * c + e2[1] * s, e1[2] * c + e2[2] * s];
  const bx: V = [e2[0] * c - e1[0] * s, e2[1] * c - e1[1] * s, e2[2] * c - e1[2] * s];
  const hb = half * aspect;
  const th = (foldDeg * Math.PI) / 180;
  const cs = Math.cos(th);
  const sn = Math.sin(th);
  // 翼中点：沿翼方向 hb·cosθ + 沿法线 hb·sinθ（两翼同向抬起 → V 形折痕，中脉是谷底）
  const wxa = bx[0] * hb * cs, wya = bx[1] * hb * cs, wza = bx[2] * hb * cs;
  const nxa = n[0] * hb * sn, nya = n[1] * hb * sn, nza = n[2] * hb * sn;
  const P = (axv: V, av: number, bxv: V, bv: number): V => [
    p[0] + axv[0] * av + bxv[0] * bv, p[1] + axv[1] * av + bxv[1] * bv, p[2] + axv[2] * av + bxv[2] * bv,
  ];
  const B = P(ax, -half, bx, 0);
  const T = P(ax, half, bx, 0);
  const L: V = [p[0] + wxa + nxa, p[1] + wya + nya, p[2] + wza + nza];
  const R: V = [p[0] - wxa + nxa, p[1] - wya + nya, p[2] - wza + nza];
  // 两翼法线：n·cosθ ∓ bx·sinθ（左翼朝 −bx 倾、右翼朝 +bx 倾）
  const nL: V = normalize3([n[0] * cs - bx[0] * sn, n[1] * cs - bx[1] * sn, n[2] * cs - bx[2] * sn]);
  const nR: V = normalize3([n[0] * cs + bx[0] * sn, n[1] * cs + bx[1] * sn, n[2] * cs + bx[2] * sn]);
  const base = verts.length / TREE_VERTEX_FLOATS;
  const push = (q: V, nn: V, sh: number): void => {
    verts.push(q[0], q[1], q[2], nn[0], nn[1], nn[2], r * sh, g * sh, b * sh, ao);
  };
  push(B, nL, TREE_LEAF_BASE_SHADE);
  push(L, nL, TREE_LEAF_MID_SHADE);
  push(T, nL, TREE_LEAF_TIP_SHADE);
  push(B, nR, TREE_LEAF_BASE_SHADE);
  push(T, nR, TREE_LEAF_TIP_SHADE);
  push(R, nR, TREE_LEAF_MID_SHADE);
  indices.push(base, base + 1, base + 2, base + 3, base + 4, base + 5);
}

/** 构建上下文：随机源、输出数组、变体尺寸表、等比缩放、叶片数、主干折线（枝条定位用）、解析圆台。 */
interface BuildCtx {
  rng: () => number;
  verts: number[];
  indices: number[];
  spec: TreeVariantSpec;
  k: number;
  leafCount: number;
  /** 主干 6 个等距控制点（buildBroadleaf / buildConifer 填；枝条按高度比例在它上面取起点）。 */
  trunk: { pts: V[] };
  /** 主干解析圆台（buildTrunkRings 填）。 */
  trunkCone: [number, number, number];
}

/** 把叶片预算按权重分给各鼓包（取整后余数依次补）。 */
function shareCounts(weights: readonly number[], total: number): number[] {
  const wSum = weights.reduce((s, w) => s + w, 0);
  const counts = weights.map((w) => Math.floor((total * w) / wSum));
  let placed = counts.reduce((s, c) => s + c, 0);
  for (let i = 0; placed < total; i++, placed++) counts[i % counts.length]++;
  return counts;
}

/** 折线控制点上按比例 t ∈ [0, 1] 取点（线性插值）。 */
function tubePoint(pts: V[], t: number): V {
  const seg = Math.min(pts.length - 2, Math.max(0, Math.floor(t * (pts.length - 1))));
  const f = t * (pts.length - 1) - seg;
  return lerp3(pts[seg], pts[seg + 1], f);
}

/**
 * 低位侧枝（第 6 轮）：在主干 1.2~2.2 m 处加 1~2 根短枝管（斜向上伸 0.55~1.1 m，根粗梢细），枝梢带 2~4 片小叶。
 * 近景真网格里树干不再是「一根等直光杆」；替身图集的低层帧也同步烘进去（远处只是几个像素的细枝）。
 */
function addLowBranches(
  ctx: BuildCtx, trunkPts: V[], trunkEnd: number, base: TreeVec3, aspect: readonly [number, number],
): void {
  const { rng, verts, indices, spec, k } = ctx;
  const count = 1 + Math.floor(rng() * 2);
  for (let b = 0; b < count; b++) {
    const y0 = (TREE_LOW_BRANCH_Y_M[0] + (TREE_LOW_BRANCH_Y_M[1] - TREE_LOW_BRANCH_Y_M[0]) * (0.55 * rng() + 0.35 * b)) * k;
    const az = rng() * Math.PI * 2;
    const dx = Math.cos(az);
    const dz = Math.sin(az);
    const reach = (TREE_LOW_BRANCH_REACH_M[0] + (TREE_LOW_BRANCH_REACH_M[1] - TREE_LOW_BRANCH_REACH_M[0]) * rng()) * k;
    const lift = (0.18 + 0.34 * rng()) * k;
    const t0 = tubePoint(trunkPts, Math.min(1, Math.max(0, y0 / trunkEnd)));
    const mid: V = [t0[0] + dx * reach * 0.5, t0[1] + lift * 0.45, t0[2] + dz * reach * 0.5];
    const tip: V = [t0[0] + dx * reach, t0[1] + lift, t0[2] + dz * reach];
    const sh = (): number => 0.88 + 0.24 * rng();
    addTube(verts, indices, [t0, mid, tip], [0.05 * k, 0.03 * k, 0.013 * k], [sh(), sh(), sh()], 5);
    const leavesHere = 2 + Math.floor(rng() * 3);
    for (let li = 0; li < leavesHere; li++) {
      const tt = 0.5 + 0.5 * rng();
      const lp: V = [
        t0[0] + dx * reach * tt + (rng() - 0.5) * 0.16 * k,
        t0[1] + lift * tt + (rng() - 0.5) * 0.14 * k,
        t0[2] + dz * reach * tt + (rng() - 0.5) * 0.16 * k,
      ];
      const ln = normalize3([dx * 0.3 + (rng() - 0.5) * 1.4, 0.35 + (rng() - 0.5) * 1.0, dz * 0.3 + (rng() - 0.5) * 1.4]);
      const half = (spec.leafHalf[0] + (spec.leafHalf[1] - spec.leafHalf[0]) * rng()) * k;
      const foldDeg = TREE_LEAF_FOLD_MIN_DEG + (TREE_LEAF_FOLD_MAX_DEG - TREE_LEAF_FOLD_MIN_DEG) * rng();
      const br = 0.82 + 0.36 * rng();
      const hs = (rng() * 2 - 1) * 0.20;
      addLeaf(verts, indices, lp, ln, half, aspect[0] + (aspect[1] - aspect[0]) * rng(), rng() * Math.PI * 2,
        base[0] * (1 + hs) * br * 0.93, base[1] * (1 + 0.08 * (rng() * 2 - 1)) * br * 0.93, base[2] * (1 - 0.8 * hs) * br * 0.93,
        0.45, foldDeg);
    }
  }
}

/**
 * 阔叶树（variant 0）与高窄型阔叶树（variant 1）：直干 + 5~7 个鼓包（4~6 个侧鼓包 + 1 个顶鼓包）。
 * 每个侧鼓包配一根从树干伸出的枝和 2 根小枝；叶片铺在各鼓包椭球壳（径向因子 0.68~1.0）上，
 * 鼓包错落伸出 → 轮廓不规则、有 5~7 个鼓包。
 */
function buildBroadleaf(ctx: BuildCtx): TreeCrownShape {
  const { rng, verts, indices, spec, k, leafCount } = ctx;
  const H = spec.heightM * k;
  const bole = spec.boleM * k;
  const crownH = H - bole;
  const Rc = spec.crownRadius * k;
  const tall = spec.kind === 'tall';

  // ── 树干：0 → 0.80H，6 个控制点（枝下高以内笔直：解析圆柱近景修边要求轴与植物 y 轴重合；其上轻微摆动）──
  const trunkPts: V[] = [];
  const trunkR: number[] = [];
  const trunkShade: number[] = [];
  for (let i = 0; i < 6; i++) {
    const t = i / 5;
    const rx = rng() * 2 - 1;
    const rz = rng() * 2 - 1;
    const amp = i <= 2 ? 0 : (t === 1 ? 0.15 : 0.10 * t) * k;
    trunkPts.push([rx * amp, 0.80 * H * t, rz * amp]);
    trunkR.push((spec.trunkBaseR + (spec.trunkTopR - spec.trunkBaseR) * Math.pow(t, 0.85)) * k);
    trunkShade.push(0.85 + 0.30 * rng());
  }
  // 树皮纵向条纹：每一条棱一个明暗倍率（细的竖向纹理；烘进顶点色，中远景由图集平均进去）
  const trunkCols: number[] = [];
  for (let s = 0; s < TRUNK_SIDES; s++) trunkCols.push(0.72 + 0.56 * rng());
  // 地下延伸圈 + 根颈外扩（加密圈半径 = 未外扩的笔直段半径 × 倍率）
  const trunkEnd = 0.80 * H;
  const rings = buildTrunkRings(trunkPts, trunkR, trunkShade, (y) =>
    (spec.trunkBaseR + (spec.trunkTopR - spec.trunkBaseR) * Math.pow(Math.min(1, Math.max(0, y / trunkEnd)), 0.85)) * k);
  addTube(verts, indices, rings.pts, rings.radii, rings.shades, TRUNK_SIDES, trunkCols);
  ctx.trunk.pts = trunkPts;              // 枝条定位仍用 6 个等距控制点（tubePoint 按下标比例取点）
  ctx.trunkCone = rings.cone;

  // ── 鼓包：方位均分加抖动、高度错落 ──
  const sideLobes = 4 + Math.floor(rng() * 3);
  const lobes: Array<{ c: V; rH: number; rV: number; w: number }> = [];
  const az0 = rng() * Math.PI * 2;
  for (let i = 0; i < sideLobes; i++) {
    const az = az0 + (i * Math.PI * 2) / sideLobes + (rng() - 0.5) * 0.8;
    let u = 0.14 + 0.56 * ((i * 0.618 + rng() * 0.25) % 1) + (rng() - 0.5) * 0.10;
    u = Math.min(0.76, Math.max(0.08, u));
    const rho = Rc * (0.56 - 0.26 * u) * (0.86 + 0.28 * rng());
    const rH = Rc * (0.40 + 0.10 * rng()) * (1 - 0.15 * u);
    const rV = rH * (tall ? 1.35 : 0.95) * (0.90 + 0.20 * rng());
    const c: V = [Math.cos(az) * rho, bole + u * crownH, Math.sin(az) * rho];
    lobes.push({ c, rH, rV, w: rH * rV });
    // 枝：树干 → 鼓包心（中点略下坠再翘起）；再从鼓包心伸出 2 根小枝撑开轮廓
    const y0 = Math.min(0.76 * H, Math.max(0.35 * bole, c[1] - 0.14 * crownH));
    const start = tubePoint(trunkPts, y0 / (0.80 * H));
    const mid = lerp3(start, c, 0.5);
    mid[1] -= 0.08 * rH;
    const sh = (): number => 0.88 + 0.24 * rng();
    addTube(verts, indices, [start, mid, c], [0.07 * k, 0.045 * k, 0.025 * k], [sh(), sh(), sh()], 5);
    for (let tw = 0; tw < 2; tw++) {
      const tip: V = [
        c[0] + Math.cos(az) * (0.2 + 0.4 * rng()) * rH + (rng() - 0.5) * 1.1 * rH,
        c[1] + (rng() - 0.25) * 0.7 * rV,
        c[2] + Math.sin(az) * (0.2 + 0.4 * rng()) * rH + (rng() - 0.5) * 1.1 * rH,
      ];
      addTube(verts, indices, [c, lerp3(c, tip, 0.5), tip], [0.024 * k, 0.016 * k, 0.008 * k], [sh(), sh(), sh()], 4);
    }
  }
  const topRV = (tall ? 0.16 : 0.17) * crownH;
  const topRH = Rc * 0.46;
  const topC: V = [trunkPts[5][0], bole + crownH - topRV, trunkPts[5][2]];
  lobes.push({ c: topC, rH: topRH, rV: topRV, w: topRH * topRV * 1.35 });

  // ── 叶片：每个鼓包一层壳（第 6 轮：半长 0.12~0.20 m 的折痕菱形小叶、叶数 20000；明度 ±20% / 色相 ±20%，
  //    外层向阳叶更亮、里层更暗；叶基 → 叶尖的明度渐变与两翼法线偏折在 addLeaf 里）──
  const crownCenter: TreeVec3 = [0, bole + 0.5 * crownH, 0];
  const ellR: V = [Rc, crownH * 0.5, Rc];
  const base = spec.leafColor;
  addLowBranches(ctx, trunkPts, 0.80 * H, base, TREE_LEAF_ASPECT_RANGE);
  const counts = shareCounts(lobes.map((l) => l.w), leafCount);
  let crownRadius = Rc;
  for (let li = 0; li < lobes.length; li++) {
    const { c, rH, rV } = lobes[li];
    crownRadius = Math.max(crownRadius, Math.hypot(c[0], c[2]) + rH + 0.3 * k);
    for (let i = 0; i < counts[li]; i++) {
      const d = randomUnit(rng);
      const rf = 0.68 + 0.32 * Math.sqrt(rng()); // 偏向壳层
      const p: V = [c[0] + d[0] * rH * rf, c[1] + d[1] * rV * rf, c[2] + d[2] * rH * rf];
      const n = normalize3([
        d[0] * 0.6 + (rng() - 0.5) * 1.4, d[1] * 0.6 + 0.45 + (rng() - 0.5) * 1.4, d[2] * 0.6 + (rng() - 0.5) * 1.4,
      ]);
      const dx = (p[0] - crownCenter[0]) / ellR[0];
      const dy = (p[1] - crownCenter[1]) / ellR[1];
      const dz = (p[2] - crownCenter[2]) / ellR[2];
      const rho = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const ao = 0.30 + 0.70 * smoothstep(0.25, 1.0, Math.min(rho, 1));
      const br = (0.80 + 0.40 * rng()) * (0.84 + 0.24 * rf);
      const hs = (rng() * 2 - 1) * 0.20;
      const high = 1 + 0.12 * Math.min(1, Math.max(0, (p[1] - bole) / crownH));
      const cr = base[0] * (1 + hs) * br * high;
      const cg = base[1] * (1 + 0.08 * (rng() * 2 - 1)) * br * high;
      const cb = base[2] * (1 - 0.8 * hs) * br * high;
      const half = (spec.leafHalf[0] + (spec.leafHalf[1] - spec.leafHalf[0]) * rng()) * k;
      const foldDeg = TREE_LEAF_FOLD_MIN_DEG + (TREE_LEAF_FOLD_MAX_DEG - TREE_LEAF_FOLD_MIN_DEG) * rng();
      addLeaf(verts, indices, p, n, half, TREE_LEAF_ASPECT_RANGE[0] + (TREE_LEAF_ASPECT_RANGE[1] - TREE_LEAF_ASPECT_RANGE[0]) * rng(),
        rng() * Math.PI * 2, cr, cg, cb, ao, foldDeg);
    }
  }
  return { center: crownCenter, bottom: bole, top: H, radius: crownRadius };
}

/** 云杉类针叶树（variant 2）：直干 + 15 层轮生枝 + 沿枝撒开的针叶簇（圆锥冠、略下垂的不规则轮廓）。 */
function buildConifer(ctx: BuildCtx): TreeCrownShape {
  const { rng, verts, indices, spec, k, leafCount } = ctx;
  const H = spec.heightM * k;
  const bole = spec.boleM * k;
  const Rc = spec.crownRadius * k;
  // ── 树干：0 → H ──
  const trunkPts: V[] = [];
  const trunkR: number[] = [];
  const trunkShade: number[] = [];
  for (let i = 0; i < 6; i++) {
    const t = i / 5;
    const rx = (rng() - 0.5) * 0.06 * t * k;
    const rz = (rng() - 0.5) * 0.06 * t * k;
    trunkPts.push([i <= 2 ? 0 : rx, H * t, i <= 2 ? 0 : rz]);
    trunkR.push((spec.trunkBaseR + (spec.trunkTopR - spec.trunkBaseR) * Math.pow(t, 0.75)) * k);
    trunkShade.push(0.85 + 0.30 * rng());
  }
  const trunkCols: number[] = [];
  for (let s = 0; s < TRUNK_SIDES; s++) trunkCols.push(0.72 + 0.56 * rng());
  // 地下延伸圈 + 根颈外扩（同阔叶树；云杉笔直段到 0.4H）
  const rings = buildTrunkRings(trunkPts, trunkR, trunkShade, (y) =>
    (spec.trunkBaseR + (spec.trunkTopR - spec.trunkBaseR) * Math.pow(Math.min(1, Math.max(0, y / H)), 0.75)) * k);
  addTube(verts, indices, rings.pts, rings.radii, rings.shades, TRUNK_SIDES, trunkCols);
  ctx.trunk.pts = trunkPts;
  ctx.trunkCone = rings.cone;

  // ── 轮生枝：15 层，半径自下而上收敛到顶 ──
  const levels = 15;
  const crownH = H - bole - 0.4 * k;
  const branches: Array<{ s: V; tip: V; side: V; r: number; t: number }> = [];
  let maxR = 0;
  for (let j = 0; j < levels; j++) {
    const tj = j / (levels - 1);
    const y = bole + crownH * tj;
    const r = Rc * Math.pow(1 - tj, 0.82) * (0.86 + 0.26 * rng()) + 0.06 * k;
    maxR = Math.max(maxR, r);
    const nb = 5 + Math.floor(rng() * 3);
    const axis = tubePoint(trunkPts, y / H);
    const sh = (): number => 0.88 + 0.24 * rng();
    for (let b = 0; b < nb; b++) {
      const az = (b * Math.PI * 2) / nb + j * 2.39996 + (rng() - 0.5) * 0.55;
      const droop = r * (0.12 + 0.14 * rng());
      const ca = Math.cos(az);
      const sa = Math.sin(az);
      const tip: V = [axis[0] + ca * r, y - droop, axis[2] + sa * r];
      const mid: V = [axis[0] + ca * r * 0.5, y + 0.05 * r - droop * 0.25, axis[2] + sa * r * 0.5];
      addTube(verts, indices, [axis, mid, tip], [0.04 * k, 0.022 * k, 0.01 * k], [sh(), sh(), sh()], 4);
      branches.push({ s: axis, tip, side: [-sa, 0, ca], r, t: tj });
    }
  }

  // ── 针叶：沿枝（t ∈ [0.12, 1.06]）撒针叶簇，内宽外窄、上下散开 → 毛茸、略下垂的轮廓 ──
  const base = spec.leafColor;
  addLowBranches(ctx, trunkPts, H, base, TREE_CONIFER_ASPECT_RANGE);
  const counts = shareCounts(branches.map((b) => b.r + 0.2 * k), leafCount);
  for (let bi = 0; bi < branches.length; bi++) {
    const br = branches[bi];
    const dir = normalize3(sub3(br.tip, br.s));
    for (let i = 0; i < counts[bi]; i++) {
      const t = 0.12 + 0.94 * rng();
      const q = lerp3(br.s, br.tip, t);
      const spread = (0.34 * (1 - 0.6 * Math.min(1, t)) + 0.10) * k;
      const along = (rng() - 0.5) * 0.5 * spread;
      const p: V = [
        q[0] + br.side[0] * (rng() - 0.5) * 2 * spread + dir[0] * along,
        q[1] + (rng() - 0.5) * 2 * (0.42 * spread) - 0.10 * spread * Math.max(0, t - 0.3),
        q[2] + br.side[2] * (rng() - 0.5) * 2 * spread + dir[2] * along,
      ];
      const n = normalize3([
        dir[0] * 0.5 + (rng() - 0.5) * 1.1, 0.35 + (rng() - 0.5) * 1.6, dir[2] * 0.5 + (rng() - 0.5) * 1.1,
      ]);
      // AO：贴近树干的里层更暗、下层更暗
      const rel = Math.min(1, Math.hypot(p[0], p[2]) / Math.max(br.r * (1.0 - 0.3 * br.t) + 0.25 * k, 1e-3));
      const ao = (0.34 + 0.66 * smoothstep(0.25, 0.95, rel))
        * (0.80 + 0.20 * Math.min(1, (p[1] - bole) / Math.max(crownH, 1e-3)));
      const brF = (0.80 + 0.40 * rng()) * (0.86 + 0.26 * Math.min(1, t)); // 枝梢更亮
      const hs = (rng() * 2 - 1) * 0.18;
      const half = (spec.leafHalf[0] + (spec.leafHalf[1] - spec.leafHalf[0]) * rng()) * k;
      const foldDeg = TREE_LEAF_FOLD_MIN_DEG + (TREE_LEAF_FOLD_MAX_DEG - TREE_LEAF_FOLD_MIN_DEG) * rng();
      addLeaf(verts, indices, p, n, half,
        TREE_CONIFER_ASPECT_RANGE[0] + (TREE_CONIFER_ASPECT_RANGE[1] - TREE_CONIFER_ASPECT_RANGE[0]) * rng(),
        rng() * Math.PI * 2,
        base[0] * (1 + hs) * brF, base[1] * (1 + 0.08 * (rng() * 2 - 1)) * brF, base[2] * (1 - 0.7 * hs) * brF, ao, foldDeg);
    }
  }
  return { center: [0, bole + 0.40 * crownH, 0], bottom: bole - 0.4 * k, top: H, radius: maxR + 0.3 * k };
}

/** 图集每边帧数（12×12 = 144 个上半球方向，与 `ForestAtlas` / 烘焙着色器一致）。 */
const ATLAS_GRID = 12;

/**
 * 构建一棵程序化树（确定性：同 seed + 同选项 → 逐字节相同的网格）。
 *
 * @throws RangeError seed / variant / 尺寸 / 叶数非法
 */
export function buildProceduralTree(seed = 1, options?: TreeMeshOptions): TreeMesh {
  if (!Number.isInteger(seed)) throw new RangeError(`buildProceduralTree: seed 须为整数，收到 ${seed}`);
  const variant = options?.variant ?? 0;
  if (!Number.isInteger(variant) || variant < 0 || variant >= TREE_VARIANT_COUNT) {
    throw new RangeError(`buildProceduralTree: variant 须为 [0, ${TREE_VARIANT_COUNT - 1}] 内的整数，收到 ${variant}`);
  }
  const spec = TREE_VARIANTS[variant];
  const heightM = options?.heightM ?? spec.heightM;
  if (!(heightM > 0) || !Number.isFinite(heightM)) {
    throw new RangeError(`buildProceduralTree: heightM 须为正有限数，收到 ${heightM}`);
  }
  const leafCount = options?.leafCount ?? spec.leafCount;
  if (!Number.isInteger(leafCount) || leafCount < 0) {
    throw new RangeError(`buildProceduralTree: leafCount 须为 ≥ 0 的整数，收到 ${leafCount}`);
  }
  const ctx: BuildCtx = {
    rng: createLcg(seed), verts: [], indices: [], spec, k: heightM / spec.heightM, leafCount,
    trunk: { pts: [] }, trunkCone: [0, 0, 0],
  };
  const crown = spec.kind === 'conifer' ? buildConifer(ctx) : buildBroadleaf(ctx);
  const { verts, indices } = ctx;
  const trunkCone = ctx.trunkCone;

  // ── 输出 + 元数据 ────────────────────────────────────────────────────────
  const vertices = new Float32Array(verts);
  const indexArray = new Uint32Array(indices);
  const vertexCount = vertices.length / TREE_VERTEX_FLOATS;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vertices.length; i += TREE_VERTEX_FLOATS) {
    const x = vertices[i], y = vertices[i + 1], z = vertices[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  if (vertexCount === 0) { minX = minY = minZ = 0; maxX = maxY = maxZ = 0; }
  const center: TreeVec3 = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
  let maxD2 = 0;
  for (let i = 0; i < vertices.length; i += TREE_VERTEX_FLOATS) {
    const dx = vertices[i] - center[0];
    const dy = vertices[i + 1] - center[1];
    const dz = vertices[i + 2] - center[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > maxD2) maxD2 = d2;
  }
  const hx = (maxX - minX) / 2;
  const hy = (maxY - minY) / 2;
  const hz = (maxZ - minZ) / 2;
  // 画幅半边长：144 个烘焙方向里顶点在帧右轴 / 帧上轴上的最大投影，再与包围盒半宽 / 半高取大、放大 2%
  const frameHalf = Math.max(frameExtent(vertices, center), hx, hy, hz) * 1.02;
  return {
    vertices,
    indices: indexArray,
    vertexCount,
    triangleCount: indexArray.length / 3,
    center,
    radius: Math.sqrt(maxD2),
    frameHalf,
    bmin: [minX, minY, minZ],
    bmax: [maxX, maxY, maxZ],
    heightM,
    leafCount,
    seed,
    variant,
    crown,
    trunkCone,
  };
}

/**
 * 一次构建全部 3 个变体（种子依次为 seed、seed + 101、seed + 202，互不相同）。
 * 顺序 = 图集层数 / 实例记录里的 variant 位：0 阔叶、1 高窄阔叶、2 云杉。
 */
export function buildTreeVariants(seed = 1): TreeMesh[] {
  return TREE_VARIANTS.map((_spec, variant) => buildProceduralTree(seed + variant * 101, { variant }));
}

/**
 * 144 个烘焙帧方向上，顶点相对 `center` 的最大 |帧右轴投影|、|帧上轴投影|
 * （方向 `hemi_oct_decode((i, j)/(grid−1))`、基 `frame_basis`，与 WGSL 逐式一致）。
 */
function frameExtent(vertices: Float32Array, center: TreeVec3): number {
  const n = ATLAS_GRID - 1;
  const count = vertices.length / TREE_VERTEX_FLOATS;
  // 每顶点到 center 的距离：|投影| ≤ 距离，距离不超过当前最大值的顶点直接跳过
  const dist = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const o = i * TREE_VERTEX_FLOATS;
    dist[i] = Math.hypot(vertices[o] - center[0], vertices[o + 1] - center[1], vertices[o + 2] - center[2]);
  }
  let worst = 0;
  for (let j = 0; j < ATLAS_GRID; j++) {
    for (let i = 0; i < ATLAS_GRID; i++) {
      const ux = (i / n) * 2 - 1;
      const uy = (j / n) * 2 - 1;
      const px = (ux + uy) / 2;
      const py = (ux - uy) / 2;
      let fy = 1 - Math.abs(px) - Math.abs(py);
      const fl = Math.hypot(px, fy, py);
      const fx = px / fl;
      fy /= fl;
      const fz = py / fl;
      // r = normalize(cross(up, f))；|f.y| > 0.999 时 up 取 (0, 0, −1)（与 WGSL frame_basis 同一分支）
      let rx: number;
      let ry: number;
      let rz: number;
      if (Math.abs(fy) > 0.999) {
        rx = fy; ry = -fx; rz = 0;
      } else {
        rx = fz; ry = 0; rz = -fx;
      }
      const rl = Math.hypot(rx, ry, rz);
      rx /= rl; ry /= rl; rz /= rl;
      // u = cross(f, r)
      const uxv = fy * rz - fz * ry;
      const uyv = fz * rx - fx * rz;
      const uzv = fx * ry - fy * rx;
      for (let k = 0; k < count; k++) {
        if (dist[k] <= worst) continue;
        const o = k * TREE_VERTEX_FLOATS;
        const qx = vertices[o] - center[0];
        const qy = vertices[o + 1] - center[1];
        const qz = vertices[o + 2] - center[2];
        const x = Math.abs(qx * rx + qy * ry + qz * rz);
        const y = Math.abs(qx * uxv + qy * uyv + qz * uzv);
        if (x > worst) worst = x;
        if (y > worst) worst = y;
      }
    }
  }
  return worst;
}
