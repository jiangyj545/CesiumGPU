/**
 * ForestScene - 一片森林的运行时数据 + 每帧可调参数（页面写、`VegetationPass` 读）。
 *
 * 大白话：把「种好的树」（`ForestData`）、「烤好的相册」（`ForestAtlas`）和「那几个原型树」
 * （`TreeMesh[]`，每个变体一层）装在一起，并把 20 字节一株的记录一次性传到显卡；页面只管改几个
 * 旋钮（太阳、天光、雾、画多远、落影），渲染 pass 每帧来读。
 *
 * 专业版：
 * - 构造建三类 GPU 资源：① 实例缓冲（`VERTEX | COPY_DST`，`stepMode:'instance'` 的槽 1），分块 `writeBuffer`
 *   （单块 ≤ 64 MiB）；② 逐变体近景网格的顶点 / 索引缓冲（`VERTEX|COPY_DST` / `INDEX|COPY_DST`，直接来自
 *   `TreeMesh.vertices/indices`）；③ 近景实例缓冲（`FOREST_NEAR_CAPACITY × 20 B`，pass 每帧写入本帧选中的近景记录）；
 * - 位置全部是「相对森林锚点的归一化 ECEF 偏移」，锚点 ENU 基在 `data.anchor.enu`；
 * - 图集与 CPU 网格只持引用：图集可在多次重建之间复用，生命周期归页面；
 * - 光照口径与引擎 `LightingShader` 一致（无 /π）：`sunColor × sunIntensity` 直接乘反照率与 N·L，
 *   所以缺省强度在 1 量级；雾密度 = 1/e 距离（1/米），1.5 km 以外才起作用（见 `ForestMarchShader.FOREST_FOG_START_M`）；
 * - `destroy()` 释放全部缓冲（幂等）；设备丢失后本对象的 GPU 缓冲失效，页面须重建。
 */

import type { Context } from '../renderer/Context';
import type { ForestAtlas } from './ForestAtlas';
import {
  FOREST_NEAR_CAPACITY,
  FOREST_RECORD_BYTES,
  type ForestAnchor,
  type ForestCell,
  type ForestClearing,
  type ForestData,
} from './ForestInstances';
import { TREE_VARIANT_COUNT, type TreeMesh, type TreeVec3 } from './ProceduralTree';
import {
  FOREST_FLOOR_LUM_REF_LINEAR,
  FOREST_MASK_STRENGTH,
  FOREST_NEAR_MESH_BAND_M,
  FOREST_NEAR_MESH_M,
} from '../shaders/ForestMarchShader';

/** 单次 `writeBuffer` 的最大字节数（浏览器实现上限不一，留足余量）。 */
const WRITE_CHUNK_BYTES = 64 * 1024 * 1024;

/** `VegetationPass` 每帧写的统计（页面 HUD 读）。 */
export interface ForestStats {
  /** 本帧实际送进 draw call 的株数（过视锥 + 画距剔除后的格内记录总数；落影 / 近景网格的逐株判定在着色器里做，不另计）。 */
  drawnTrees: number;
  /** 本帧 draw call 数（替身树 + 近景真网格 + 林荫遮罩：相邻同格段已合并；遮罩另含全屏地被与合成各 1 次）。 */
  drawCalls: number;
  /** 本帧 CPU 剔除 + 近景实例选择 + 排序 + 编码耗时（毫秒）。 */
  cpuMs: number;
  /** 已执行的渲染帧序号（随机阈值的时域种子）。 */
  frame: number;
}

/**
 * 一片森林：`new ForestScene(context, data, atlas, trees)` 后交给 `scene.setVegetation(forest)`。
 * 下列公开字段页面可随时改（下一帧生效）。
 */
export class ForestScene {
  readonly data: ForestData;
  readonly atlas: ForestAtlas;
  /** 树变体（下标 = 图集层 = 实例记录里的 variant 位）。 */
  readonly trees: readonly TreeMesh[];
  /** 实例缓冲（`count × 20 B`）。 */
  readonly instanceBuffer: GPUBuffer;
  /**
   * 近景真网格带（第 5 轮）：逐变体的程序化树网格顶点缓冲（`VERTEX | COPY_DST`，交错 pos3+normal3+color3+ao1，
   * 40 B/顶点，直接来自 `TreeMesh.vertices`）与索引缓冲（`INDEX | COPY_DST`，uint32），下标 = 变体。
   */
  readonly vertexBuffers: readonly GPUBuffer[];
  readonly indexBuffers: readonly GPUBuffer[];
  /** 逐变体索引条数（`TreeMesh.indices.length`）。 */
  readonly indexCounts: readonly number[];
  /** 近景实例缓冲（`FOREST_NEAR_CAPACITY × 20 B`，`VERTEX | COPY_DST`，格式同 `instanceBuffer`）：pass 每帧写入选中的近景记录。 */
  readonly nearInstanceBuffer: GPUBuffer;
  /** 株数。 */
  readonly count: number;
  /** 锚点（经纬度 / ENU 基 / 绝对归一化 ECEF）。 */
  readonly anchor: ForestAnchor;
  /** 剔除格表（`nearM` 由 pass 每帧写）。 */
  readonly cells: readonly ForestCell[];

  /** 是否绘制（false → pass 零命令）。 */
  show = true;
  /** 是否画林下遮罩（椭圆落影 + 树根接触暗化 + 地被斑驳；false → 零遮罩命令，树照画）。 */
  showShadows = true;
  /**
   * 近景真网格带的半径（米，缺省 30）：相机到树冠中心距离小于 `nearMeshM·(0.92 + 0.16·hash(种子))` 的近景树
   * 不再走替身 march，直接画程序化树网格（真几何，叶片是实心四边形）。远景 LOD 环的巨型替身（尺度 > 1.6）不适用。
   */
  nearMeshM = FOREST_NEAR_MESH_M;
  /** 近景交接抖动带（米，缺省 14）：CPU 选近景实例的半径 = `nearMeshM + nearMeshBandM`（覆盖抖动阈值的上限）。 */
  nearMeshBandM = FOREST_NEAR_MESH_BAND_M;
  /** 林下遮罩强度（缺省 0.85）：合成时场景色乘 `1 − maskStrength·s`，s ∈ [0, 1] 是遮罩量。 */
  maskStrength = FOREST_MASK_STRENGTH;
  /**
   * 地表程序化林地着色（第 6 轮，缺省开）：合成 pass 读回场景色 + G-Buffer 深度，把地形像素的颜色换成程序化
   * 苔藓 / 枯叶 / 草地色板（保留场景亮度作宏观明暗、落影照乘）。要求场景颜色目标可被纹理采样——TAA 或后处理
   * 开启时成立（两者都会把场景画进带 TEXTURE_BINDING 的离屏 RT）；若目标是交换链本身，页面须置 false（退回旧乘法合成）。
   */
  groundShading = true;
  /** 林间空地圆（相对锚点 ENU 米，最多 4 个）：圆内铺偏亮的受光草地色并压低林下斑驳。 */
  clearings: readonly ForestClearing[] = [];
  /** 地表程序化着色的地面平均亮度参考 lRef（线性域；显示域输出时自动按 pow(1/2.2) 换算）。 */
  groundLumRef = FOREST_FLOOR_LUM_REF_LINEAR;
  /**
   * 第 8 轮：相机离地高度（米，调用方每帧写）→ 着色器里「俯瞰调色档」权重 `aerK = smoothstep(170, 250, cameraAglM)`：
   * 低机位（山坡 52 m / 林内 1.7 m）→ 0，保持第 6 轮观感；空中（300 m 机位）/ 700 m 俯瞰 → 1。
   * 用「相机自身离地高」而不是「相机高出各株树根多少」—— 后者的树根高度随地形起伏（空中机位与山脊同高时，
   * 山脊上的树 camH 只有几十米 → 被判成低机位，远脊发亮成带）。缺省 / 非有限 = 0。
   */
  cameraAglM = Number.NaN;
  /** 指向太阳的单位向量（世界 / ECEF）。 */
  sunDir: TreeVec3 = [0, 0, 1];
  /** 太阳颜色（线性 RGB）。 */
  sunColor: TreeVec3 = [1.0, 0.96, 0.88];
  /** 太阳强度（与 `sunColor` 相乘后直接乘 albedo × N·L，引擎 `LightingShader` 同口径，无 /π）。 */
  sunIntensity = 1.12;
  /** 半球环境光·天端（线性 RGB；取偏中性的天光色——太蓝会把叶子的绿洗成薄荷绿）。 */
  skyColor: TreeVec3 = [0.36, 0.44, 0.38];
  /** 半球环境光·地端（线性 RGB；偏绿 = 林下地面 / 树冠之间的叶绿回弹光，决定从树下仰望时叶底的亮度）。 */
  groundColor: TreeVec3 = [0.20, 0.24, 0.12];
  /** 距离雾颜色（线性 RGB；取地平线天空色）。 */
  fogColor: TreeVec3 = [0.375, 0.563, 0.755];
  /** 雾密度（每米）：透射率 = exp(−density·(距离 − 300 m))；1/9000 ≈ 9 km 处 1/e。 */
  fogDensity = 1 / 9000;
  /** 最大画距（米）：超出剔除，末段 20% 按种子逐株溶解。 */
  maxDistanceM = 7000;
  /** 深度分组数（由近到远各拷一次深度副本；1~8）。 */
  slabs = 3;
  /** 近于它（米）画 36 顶点包围盒，远于它画 6 顶点朝相机矩形。 */
  boxNearM = 160;
  /** 整体亮度倍率（调观感用）。 */
  brightness = 1;
  /** 落影中心把场景色乘到的系数（显示域；1 = 不暗）。遮罩量中心 = `(1 − shadowStrength) / maskStrength`，与其它遮蔽取 max。 */
  shadowStrength = 0.62;
  /** 落影贴地四边形相对树根的抬升（米；盖住树根下沉量与地形网格插值误差）。 */
  shadowLiftM = 0.2;
  /**
   * 落影顺阳拉伸倍率（38° 太阳时 ≈ 1）；`≤ 0` = 自动 `0.8 / tan(太阳高度角)`（夹到 [0.55, 2.4]），
   * 太阳越低影子越长。
   */
  shadowStretch = 0;
  /** 每帧统计（pass 写）。 */
  readonly stats: ForestStats = { drawnTrees: 0, drawCalls: 0, cpuMs: 0, frame: 0 };

  private _destroyed = false;

  constructor(context: Context, data: ForestData, atlas: ForestAtlas, trees: readonly TreeMesh[]) {
    if (!context || !context.device) throw new TypeError('ForestScene: 缺少渲染上下文（context.device）');
    if (!data || !atlas || !trees) throw new TypeError('ForestScene: 缺少 data / atlas / trees');
    if (!Array.isArray(trees) || trees.length === 0 || trees.length > TREE_VARIANT_COUNT) {
      throw new RangeError(`ForestScene: trees 须为 1~${TREE_VARIANT_COUNT} 个变体的数组，收到 ${trees.length}`);
    }
    if (trees.length > atlas.layers) {
      throw new RangeError(`ForestScene: 变体数 ${trees.length} 超过图集层数 ${atlas.layers}`);
    }
    if (data.records.byteLength !== data.count * FOREST_RECORD_BYTES) {
      throw new RangeError(
        `ForestScene: 记录字节数 ${data.records.byteLength} 与株数 ${data.count} × ${FOREST_RECORD_BYTES} 不符`,
      );
    }
    this.data = data;
    this.atlas = atlas;
    this.trees = trees;
    this.count = data.count;
    this.anchor = data.anchor;
    this.cells = data.cells;
    const bytes = data.records.byteLength;
    const buffer = context.device.createBuffer({
      label: 'ForestScene.instances',
      size: Math.max(16, bytes),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    for (let offset = 0; offset < bytes; offset += WRITE_CHUNK_BYTES) {
      const size = Math.min(WRITE_CHUNK_BYTES, bytes - offset);
      context.device.queue.writeBuffer(buffer, offset, data.records, offset, size);
    }
    this.instanceBuffer = buffer;
    // 近景真网格带：逐变体上传网格 VB / IB + 一个每帧重写的近景实例缓冲
    const device = context.device;
    const vertexBuffers: GPUBuffer[] = [];
    const indexBuffers: GPUBuffer[] = [];
    const indexCounts: number[] = [];
    for (let v = 0; v < trees.length; v++) {
      const tree = trees[v];
      if (!tree || !tree.vertices || !tree.indices || tree.indices.length === 0) {
        throw new RangeError(`ForestScene: trees[${v}] 缺少网格（vertices / indices）`);
      }
      const vb = device.createBuffer({
        label: `ForestScene.treeVertices${v}`,
        size: Math.max(16, tree.vertices.byteLength),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(vb, 0, tree.vertices);
      const ib = device.createBuffer({
        label: `ForestScene.treeIndices${v}`,
        size: Math.max(16, tree.indices.byteLength),
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(ib, 0, tree.indices);
      vertexBuffers.push(vb);
      indexBuffers.push(ib);
      indexCounts.push(tree.indices.length);
    }
    this.vertexBuffers = vertexBuffers;
    this.indexBuffers = indexBuffers;
    this.indexCounts = indexCounts;
    this.nearInstanceBuffer = device.createBuffer({
      label: 'ForestScene.nearInstances',
      size: FOREST_NEAR_CAPACITY * FOREST_RECORD_BYTES,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
  }

  /** 释放本类的全部 GPU 缓冲（实例 / 近景实例 / 逐变体网格；幂等）；之后 `show` 置 false，不得再挂到场景。图集 / CPU 数据不归本类释放。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this.show = false;
    this.instanceBuffer.destroy();
    this.nearInstanceBuffer.destroy();
    for (const b of this.vertexBuffers) b.destroy();
    for (const b of this.indexBuffers) b.destroy();
  }
}
