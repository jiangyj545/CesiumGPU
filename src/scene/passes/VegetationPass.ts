/**
 * VegetationPass - 森林「替身图集步进」（Impostor March）渲染 pass（`scene.setVegetation()` 的绘制者，
 * 插在 Background 之后、Splat 之前）。
 *
 * 大白话：每帧先在 CPU 上把森林的 128 m 大格按「相机近不近、在不在视野里」筛一遍，由近到远分成
 * 几组；每组先把此刻的深度缓冲拷一份，再让每棵树的「盒子 / 朝相机矩形」进片元着色器，沿视线
 * 在图集里走到第一片叶子——自己写深度，所以树与树、树与地形互相遮挡。
 *
 * 专业版：
 * - `IPass + TargetFormatAware`：懒创建——没有挂 `ForestScene`、或 `forest.show === false`、
 *   或已销毁 / 设备丢失 / 无相机时 `execute` 首行早退，不建任何 GPU 资源、不编码任何命令
 *   （没调用 `setVegetation` 的页面零回归：`Scene._renderPasses` 仍是原 7 个 pass）；
 * - 每帧：① 抽取视锥 6 平面（逐式同 `PointCloudPass._extractFrustumPlanes`）→ 逐格球测试 +
 *   画距测试，`nearM` = 相机到格包围球的最近距离（米）；② 按 `nearM` 升序排序，按距离几何等分
 *   成 `slabs` 组（边界 `d0·(d1/d0)^(g/slabs)`）；③ 相邻且在记录数组里连续、同组同类（盒 / 矩形）
 *   的格合并成一个 run；④ 林下遮罩（第 5 轮，`forest.showShadows` 时）：拷一份 G-Buffer 深度（只有地形）→
 *   遮罩 render pass 写离屏 r8unorm（清 0 → 全屏地被三角形按深度反投影到地面取噪声 → 全部 run 各画一遍
 *   6 顶点贴地四边形：椭圆落影 + 树根接触暗化；一律 max 混合、只读挂 G-Buffer 深度）→ 合成 render pass：
 *   第 6 轮起默认走「程序化林地着色」（`groundShading`）——读回场景色目标 + 深度副本 + 遮罩量，写离屏地表色纹理
 *   （`_floorRT`，同格式），再在第一个深度分组 render pass 的开头用 `fs_floorBlit` 原样回写场景色目标（传统乘法合成
 *   `fs_maskComposite` 保留为 `groundShading = false` / 目标不可采样时的退路）；⑤ 近景真网格带：CPU 选出相机周围
 *   `nearMeshM + nearMeshBandM` 内的实例（第 6 轮再加视锥 + 3D 近景判据两道 CPU 剔除），写进 `forest.nearInstanceBuffer`，
 *   在第一个深度分组 render pass 的开头按变体 `drawIndexed` 程序化树网格（与替身共用 WGSL 判据 `nearMeshGone`，不重不漏）；⑥ 每组
 *   `copyTextureToTexture`（G-Buffer 深度 → 深度副本）→ 一个 render pass：颜色 = `target`
 *   （load/store），深度 = G-Buffer 深度（load/store），逐 run `draw(36 | 6, count, 0, first)`；
 *   注意 `depthCompare / depthWriteEnabled` 是**管线状态**（见各 `_get*Pipeline`），
 *   不写在 render pass 的深度附件上；
 * - 深度副本让后一组的片元在着色器开头就能对「地形 + 前面各组已画的树」提前剔除；组内仍靠
 *   硬件深度测试（写 `frag_depth` 后深度测试在着色之后做）；
 * - 目标格式 / 线性输出判据与 PointCloudPass 同源（`isLinearColorTarget` + 下游色调映射），
 *   管线按 `${format}:${linear}:${box}` 缓存；遮罩 / 近景网格管线见各 `_get*Pipeline`（遮罩目标固定 r8unorm）；
 * - 图集是 3 层 `texture_2d_array`（层 = 树变体 0 阔叶 / 1 高窄阔叶 / 2 云杉），逐变体元数据走
 *   `ForestU` 里的 uniform 数组（592 B；第 6 轮追加 groundParams + clearings[4] → 752 B）；
 * - 相机：共享相机 UBO（含 TAA 抖动后的 `viewRotProj`、`camHi/camLo`）；实例位置是相对森林锚点
 *   的归一化 ECEF 偏移，着色器全程算相机相对量再投影——深度与 G-Buffer 落在同一网格；
 * - 本 pass 画在 TAA 之前的场景色上，并把树深度写进 G-Buffer 深度：TAA 能重投影累积随机覆盖率，
 *   之后的 Splat / PointCloud / Overlay / Transparent 只读同一深度 → 自动被树遮挡。
 *
 * 分层：`scene` 层；只依赖 `renderer` / `shaders` / `effect` 的类型与 `TargetFormatAware`。
 */

import type { Context } from '../../renderer/Context';
import type { ForestScene } from '../../effect/ForestScene';
import type { TargetFormatAware } from '../../effect/EffectManager';
import type { GBufferPass } from './GBufferPass';
import type { IPass } from './IPass';
import type { Camera } from '../Camera';
import { isLinearColorTarget } from './BackgroundPass';
import { buildCameraRtcTail, createCameraRtcTailScratch, type CameraRtcTailScratch } from '../../renderer/CameraUniforms';
import {
  FOREST_NEAR_CAPACITY,
  FOREST_NEAR_VARIANTS,
  FOREST_RECORD_BYTES,
  selectNearInstances,
} from '../../effect/ForestInstances';
import {
  FOREST_FLOOR_LUM_REF_LINEAR,
  FOREST_INSTANCE_BYTES,
  FOREST_MARCH_WGSL,
  FOREST_MAX_CLEARINGS,
  FOREST_MAX_VARIANTS,
  FOREST_SHADOW_FADE_END_M,
  FOREST_UNIFORM_BYTES,
  FOREST_UNIFORM_OFFSETS,
} from '../../shaders/ForestMarchShader';

/** 包围盒顶点数（6 面 × 2 三角形 × 3）。 */
const BOX_VERTEX_COUNT = 36;
/** 朝相机矩形顶点数（2 三角形 × 3）。落影贴地四边形复用同一份角点。 */
const RECT_VERTEX_COUNT = 6;
const EARTH_RADIUS_M = 6378137.0;
/** 深度分组数夹取范围。 */
const MIN_SLABS = 1;
const MAX_SLABS = 8;
/** 林下遮罩纹理格式（r8unorm：1 字节遮蔽量 s ∈ [0, 1]，每帧清 0）。 */
const SHADE_MASK_FORMAT: GPUTextureFormat = 'r8unorm';
/**
 * 视锥 6 平面的矩阵行 / 符号（Gribb-Hartmann，顺序 left/right/bottom/top/near/far），
 * 与 `renderer/Frustum.ts` 的 `_extract` 完全同序；模块级常量避免每帧分配。
 */
const FRUSTUM_ROWS: readonly number[] = [0, 0, 1, 1, 2, 2];
const FRUSTUM_SIGNS: readonly number[] = [1, -1, 1, -1, 1, -1];

/** 盒角点 `c ∈ {0, 1}³`（与 WGSL `boxCorner` 逐式一致：六面统一外向绕序）。 */
function boxCorner(vi: number): [number, number, number] {
  const face = Math.floor(vi / 6);
  const k = [0, 1, 2, 0, 2, 3][vi % 6] as number;
  const axis = Math.floor(face / 2);
  const positive = (face & 1) === 1;
  const quad = [[0, 0], [1, 0], [1, 1], [0, 1]][k] as number[];
  const uv = positive ? quad : [quad[1], quad[0]];
  const c: [number, number, number] = [positive ? 1 : 0, positive ? 1 : 0, positive ? 1 : 0];
  c[(axis + 1) % 3] = uv[0];
  c[(axis + 2) % 3] = uv[1];
  return c;
}

/** 朝相机矩形角点 (x, y) ∈ {−1, 1}²：两个三角形 (0,1,2) 与 (3,4,5)。落影四边形复用同一份角点。 */
const RECT_CORNERS: ReadonlyArray<readonly [number, number]> = [
  [-1, -1], [1, -1], [-1, 1],
  [1, -1], [1, 1], [-1, 1],
];

/** 槽 1：每实例 20 B（posRel f32×3 | yawScale u32 | data u32）——树 / 落影 / 近景网格管线共用。 */
const INSTANCE_LAYOUT: GPUVertexBufferLayout = {
  arrayStride: FOREST_INSTANCE_BYTES,
  stepMode: 'instance',
  attributes: [
    { shaderLocation: 1, offset: 0, format: 'float32x3' },
    { shaderLocation: 2, offset: 12, format: 'uint32' },
    { shaderLocation: 3, offset: 16, format: 'uint32' },
  ],
};

/**
 * 槽 0（近景真网格管线）：程序化树网格 VB，每顶点 40 B 交错 `pos3 + normal3 + color3 + ao1`
 * （= `ProceduralTree.TREE_VERTEX_BYTES`）。location 0 / 8 / 9 / 10——与实例记录的 1 / 2 / 3 不冲突。
 */
const MESH_LAYOUT: GPUVertexBufferLayout = {
  arrayStride: 40,
  stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 8, offset: 12, format: 'float32x3' },
    { shaderLocation: 9, offset: 24, format: 'float32x3' },
    { shaderLocation: 10, offset: 36, format: 'float32' },
  ],
};

/** 槽 0（矩形 / 落影贴地四边形）：6 个 2D 角点（RECT_CORNERS 拼成单位方块，复用给贴地四边形）。 */
const RECT_CORNER_LAYOUT: GPUVertexBufferLayout = {
  arrayStride: 8,
  attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
};

/** 林下遮罩目标状态（r8unorm + max 混合）：遮蔽量取各来源最大值。 */
const MASK_TARGET_MAX: GPUColorTargetState = {
  format: SHADE_MASK_FORMAT,
  blend: {
    color: { srcFactor: 'one', dstFactor: 'one', operation: 'max' },
    alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'max' },
  },
};

/**
 * 4×4 列主序矩阵求逆（增广矩阵 Gauss-Jordan + 部分选主元，f64 计算后落 f32）。
 * 地被遮罩用它把（屏幕像素 + G-Buffer 深度）反投影成相机相对世界点；奇异矩阵输出全 0（fs_groundMask 见 w≈0 返回 0）。
 * `a` 为 32 元素 f64 暂存（调用方复用，避免每帧分配）。
 */
function invert4x4ColumnMajor(m: ArrayLike<number>, out: Float32Array, a: Float64Array): void {
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      a[r * 8 + c] = m[c * 4 + r];
      a[r * 8 + 4 + c] = r === c ? 1 : 0;
    }
  }
  for (let col = 0; col < 4; col++) {
    let piv = col;
    for (let r = col + 1; r < 4; r++) if (Math.abs(a[r * 8 + col]) > Math.abs(a[piv * 8 + col])) piv = r;
    if (!(Math.abs(a[piv * 8 + col]) > 1e-30)) { out.fill(0); return; }
    if (piv !== col) {
      for (let c = 0; c < 8; c++) {
        const t = a[piv * 8 + c];
        a[piv * 8 + c] = a[col * 8 + c];
        a[col * 8 + c] = t;
      }
    }
    const inv = 1 / a[col * 8 + col];
    for (let c = 0; c < 8; c++) a[col * 8 + c] *= inv;
    for (let r = 0; r < 4; r++) {
      if (r === col) continue;
      const f = a[r * 8 + col];
      if (f === 0) continue;
      for (let c = 0; c < 8; c++) a[r * 8 + c] -= f * a[col * 8 + c];
    }
  }
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) out[c * 4 + r] = a[r * 8 + 4 + c];
}

/** WGSL `pcg(v)` 的 u32 版（同一常数与移位）：近景实例 3D 距离阈值用，与 `nearMeshGone` 逐式一致。 */
function pcgU32(v: number): number {
  const state = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

/**
 * 森林替身图集步进 pass（IPass + TargetFormatAware）。
 * 构造 `(context, gbuffer, cameraBuffer, outputFormat)`；`Scene.setVegetation()` 懒创建并注入 `ForestScene`。
 */
export class VegetationPass implements IPass, TargetFormatAware {
  readonly label = 'VegetationPass';

  private readonly _context: Context;
  private readonly _gbuffer: GBufferPass;
  private readonly _cameraBuffer: GPUBuffer;
  private _outputFormat: GPUTextureFormat;
  private _toneMapped = true;
  private _forest: ForestScene | null = null;
  private _camera: Camera | null = null;
  private _destroyed = false;

  // ── 共享资源（首次真正绘制时才建；与具体 ForestScene 无关）──────────────────
  private _module: GPUShaderModule | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _layout: GPUPipelineLayout | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _boxBuffer: GPUBuffer | null = null;
  private _rectBuffer: GPUBuffer | null = null;
  /** 管线按 `${format}:${linear}:${box}` 缓存。 */
  private readonly _pipelines = new Map<string, GPURenderPipeline>();
  /** 绑定组随（forest, 深度副本）身份变化重建。 */
  private _bindGroup: GPUBindGroup | null = null;
  private _bindGroupForest: ForestScene | null = null;
  private _bindGroupDepth: GPUTexture | null = null;
  /** G-Buffer 深度副本（`depth32float`，TEXTURE_BINDING | COPY_DST）；尺寸跟随 G-Buffer。 */
  private _depthCopy: GPUTexture | null = null;
  /** 林下遮罩纹理（r8unorm，RENDER_ATTACHMENT | TEXTURE_BINDING；尺寸跟随 G-Buffer，resize 重建）。 */
  private _shadeMask: GPUTexture | null = null;
  private _shadeMaskView: GPUTextureView | null = null;
  /** 合成 pass 的专用绑定组布局 / 管线布局 / 绑定组（随遮罩视图身份重建）。 */
  private _bglComposite: GPUBindGroupLayout | null = null;
  private _layoutComposite: GPUPipelineLayout | null = null;
  private _compositeBindGroup: GPUBindGroup | null = null;
  private _compositeMask: GPUTextureView | null = null;
  /**
   * 第 6 轮地表程序化着色：离屏地表色纹理（与输出同格式；合成 pass 写它、回写 pass 读它——场景色目标在合成 pass 里
   * 只作采样、在回写 pass 里只作附件，不出现「同一同步范围内既作附件又被采样」）。
   */
  private _floorRT: GPUTexture | null = null;
  private _floorView: GPUTextureView | null = null;
  private _floorFormat: GPUTextureFormat | null = null;
  /** 地表合成 / 回写共用的绑定组布局 + 管线布局（绑定 1 ForestU、6 深度副本、7 遮罩、8 场景色 / 地表色）。 */
  private _bglFloor: GPUBindGroupLayout | null = null;
  private _layoutFloor: GPUPipelineLayout | null = null;
  private _floorSampleType: GPUTextureSampleType | null = null;
  /** 地表合成的绑定组（8 = 场景色目标）与回写的绑定组（8 = 离屏地表色）；随（遮罩 / 深度副本 / 目标 / 地表色 / 布局）身份重建。 */
  private _floorCompositeBindGroup: GPUBindGroup | null = null;
  private _floorBlitBindGroup: GPUBindGroup | null = null;
  private _floorDepth: GPUTexture | null = null;
  private _floorTarget: GPUTextureView | null = null;
  private _floorMask: GPUTextureView | null = null;
  private _floorViewUsed: GPUTextureView | null = null;
  private _floorBglUsed: GPUBindGroupLayout | null = null;
  /** 近景真网格：CPU 选中下标、每变体段起止 `[start, end)`、拷贝暂存（`FOREST_NEAR_CAPACITY × 20 B`）。 */
  private readonly _nearOut = new Uint32Array(FOREST_NEAR_CAPACITY);
  private readonly _nearSeg = new Uint32Array(2 * FOREST_NEAR_VARIANTS);
  private readonly _nearStage = new ArrayBuffer(FOREST_NEAR_CAPACITY * FOREST_RECORD_BYTES);
  private readonly _nearStageU32 = new Uint32Array(this._nearStage);
  private readonly _nearStageU8 = new Uint8Array(this._nearStage);
  /** 地被反投影矩阵：未抖动相机相对投影的逆（f32 列主序）+ Gauss-Jordan 暂存 + 相机尾段 scratch。 */
  private readonly _invViewRotProj = new Float32Array(16);
  private readonly _invScratch = new Float64Array(32);
  private readonly _rtcScratch: CameraRtcTailScratch = createCameraRtcTailScratch();

  /** `ForestU` CPU 打包缓冲（752 B，复用）。 */
  private readonly _uniformData = new Float32Array(FOREST_UNIFORM_BYTES / 4);

  // ── 剔除 / 分组复用缓冲（按格数扩容，不每帧分配）───────────────────────────
  /** 视锥 6 平面（24 floats）。 */
  private readonly _frustumPlanes = new Float32Array(24);
  /** 每格：相机到格包围球的最近距离（米），−1 = 已剔除。 */
  private _near = new Float32Array(0);
  /** 每格：所属深度组（−1 = 剔除）。 */
  private _slab = new Int8Array(0);
  /** 每格：0 = 盒，1 = 矩形。 */
  private _kind = new Uint8Array(0);
  /** 可见格排序键 = nearM·2³² + 格下标（升序 = 距离升序；尾部填 +Infinity）。 */
  private _keys = new Float64Array(0);
  /** 合并后的 run：深度组 / 类型 / 起始记录 / 记录数 / 首格的相机最近距离（米；遮罩 pass 按它跳过落影已淡出的远格）。 */
  private _runSlab = new Uint8Array(0);
  private _runKind = new Uint8Array(0);
  private _runFirst = new Uint32Array(0);
  private _runCount = new Uint32Array(0);
  private _runNear = new Float32Array(0);
  private _runTotal = 0;
  private _drawnTrees = 0;
  /** 深度组边界（米）：`_slabBounds[g]` = 第 g 组下界（0 = −∞，slabs = +∞）。 */
  private readonly _slabBounds = new Float64Array(MAX_SLABS + 1);

  constructor(context: Context, gbuffer: GBufferPass, cameraBuffer: GPUBuffer, outputFormat: GPUTextureFormat) {
    this._context = context;
    this._gbuffer = gbuffer;
    this._cameraBuffer = cameraBuffer;
    this._outputFormat = outputFormat;
  }

  /** 幂等初始化：资源在首次真正绘制时惰性创建（未挂植被的页面零资源）。 */
  prepare(): void { /* 资源惰性创建，见 _ensureShared */ }

  /** 记录本帧相机（视锥剔除 + 共享相机 UBO 由 Scene 统一上传）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** 注入 / 摘除森林数据源（null = 摘除；下一帧起零命令）。 */
  setForest(forest: ForestScene | null): void {
    this._forest = forest;
  }

  /** 目标格式下发（同格式幂等；换格式后下次绘制按新键取 / 建管线）。 */
  setTargetFormat(format: GPUTextureFormat): void {
    this._outputFormat = format;
  }

  /** 线性目标下游是否还有色调映射 + gamma（缺省 true；postProcess 开且 toneMapping='none' 时 Scene 传 false）。 */
  setToneMapped(toneMapped: boolean): void {
    this._toneMapped = toneMapped;
  }

  /** 画布尺寸变化：深度副本在下一帧按 G-Buffer 实际尺寸重建。 */
  resize(_width: number, _height: number): void { /* 尺寸以 G-Buffer 深度纹理为准（_ensureDepthCopy） */ }

  /**
   * @inheritdoc IPass
   * 已销毁 / 设备丢失 / 无相机 / 未挂森林 / 隐藏 / 空森林 → 零命令、零资源创建。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || this._context.deviceLost) return;
    const forest = this._forest;
    const camera = this._camera;
    if (!forest || !forest.show || !camera || forest.count === 0) {
      // 不绘制：统计归零（避免 HUD 残留上一帧 / 隐藏前的数字）；不改 frame 序号
      if (forest) {
        forest.stats.drawnTrees = 0;
        forest.stats.drawCalls = 0;
        forest.stats.cpuMs = 0;
      }
      return;
    }
    const stats = forest.stats;

    const t0 = performance.now();
    const gbufferDepth = this._gbuffer.textures.depth;
    const width = gbufferDepth.width;
    const height = gbufferDepth.height;
    const device = this._context.device;
    this._ensureShared(device);
    this._ensureDepthCopy(device, width, height);
    this._ensureShadeMask(device, width, height);
    const depthCopy = this._depthCopy as GPUTexture;
    const bindGroup = this._ensureBindGroup(device, forest, depthCopy);

    // ① 视锥 + 画距剔除 ② 按距离排序分组的 run 表
    this._cull(camera, forest);
    const slabsUsed = this._group(forest);
    if (this._runTotal === 0) {
      stats.drawnTrees = 0;
      stats.drawCalls = 0;
      stats.cpuMs = performance.now() - t0;
      stats.frame++;
      return;
    }

    // 每帧 uniform（752 B）+ 管线（pass 外取好）
    this._writeUniform(forest, camera, height);
    device.queue.writeBuffer(this._uniformBuffer as GPUBuffer, 0, this._uniformData);
    const linear = this._linearOutput();
    const pipelineBox = this._getPipeline(device, true, linear);
    const pipelineRect = this._getPipeline(device, false, linear);
    const depthView = this._gbuffer.getDepthView();
    const instanceBuffer = forest.instanceBuffer;
    const boxBuffer = this._boxBuffer as GPUBuffer;
    const rectBuffer = this._rectBuffer as GPUBuffer;

    // ③ 近景真网格带：CPU 选出相机周围 nearMeshM + nearMeshBandM 内的实例 → 20 B 原样拷进近景实例缓冲
    //    （与替身端共用 WGSL 判据 nearMeshGone：替身整株剔除、真网格接手，不重不漏）
    const nearTotal = this._writeNearInstances(device, forest, camera);

    let drawCalls = 0;
    // 地表合成后的回写绑定组（非 null = 本帧第一个深度分组 render pass 开头先把离屏地表色回写进场景色目标）
    let floorBlit: GPUBindGroup | null = null;
    if (forest.showShadows) {
      // ④ 林下遮罩（在画任何树之前）：先把此刻的 G-Buffer 深度（只有地形）拷进深度副本 →
      //    a) 遮罩 render pass：清 0 → 全屏地被（按深度反投影到地面取噪声）→ 逐株贴地四边形（椭圆落影 +
      //       树根接触暗化，只读挂 G-Buffer 深度做遮挡）；全部 max 混合 → 取最暗处记进遮罩，重叠处不再越乘越黑；
      //    b) 合成 render pass：场景色 × (1 − maskStrength·s)（乘法混合，画一次）。之后画的树盖住自己脚下的影子
      encoder.copyTextureToTexture({ texture: gbufferDepth }, { texture: depthCopy }, [width, height, 1]);
      const maskPass = encoder.beginRenderPass({
        label: 'Vegetation ShadeMask Pass',
        colorAttachments: [{
          view: this._shadeMaskView as GPUTextureView, loadOp: 'clear', storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
        // depthReadOnly 时不许给 depthLoadOp / depthStoreOp；比较模式是管线状态
        depthStencilAttachment: { view: depthView, depthReadOnly: true },
      });
      maskPass.setBindGroup(0, bindGroup);
      maskPass.setPipeline(this._getMaskGroundPipeline(device));
      maskPass.draw(3);
      maskPass.setPipeline(this._getMaskPipeline(device));
      maskPass.setVertexBuffer(0, rectBuffer);
      maskPass.setVertexBuffer(1, instanceBuffer);
      const runNear = this._runNear;
      // 椭圆落影 / 接触暗化在相机 55 m 外已淡出到 0 → 最近树都在 60 m 外的 run 直接跳过（省掉山坡 / 空中机位几十万株的遮罩绘制）
      const maskReachM = FOREST_SHADOW_FADE_END_M + 5;
      let maskRuns = 0;
      for (let r = 0; r < this._runTotal; r++) {
        if (runNear[r] > maskReachM) continue;
        maskPass.draw(RECT_VERTEX_COUNT, this._runCount[r], 0, this._runFirst[r]);
        maskRuns++;
      }
      maskPass.end();
      if (forest.groundShading) {
        // 第 6 轮：地表合成 = 程序化林地着色。合成 pass 读「场景色目标（此刻只有地形 + 天空）+ 深度副本 + 遮罩量」
        // 写进同格式的离屏地表色；回写 pass 再把离屏地表色逐像素原样写回场景色目标（loadOp clear：全屏三角形全覆盖）。
        this._ensureFloorRT(device, width, height);
        const floorView = this._floorView as GPUTextureView;
        const floorGroups = this._ensureFloorBindGroups(device, depthCopy, target);
        const comp = encoder.beginRenderPass({
          label: 'Vegetation Ground Composite',
          colorAttachments: [{
            view: floorView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        });
        comp.setPipeline(this._getFloorCompositePipeline(device));
        comp.setBindGroup(0, floorGroups.composite);
        comp.draw(3);
        comp.end();
        // 回写不单开 render pass：并入第一个深度分组 render pass 的开头（省一次附件状态切换；全屏三角形无深度状态）
        floorBlit = floorGroups.blit;
      } else {
        // 旧路径（地面着色关闭，或场景色目标是交换链本身、不可作纹理采样）：场景色 × (1 − maskStrength·s) 乘法合成（画一次）
        const composite = encoder.beginRenderPass({
          label: 'Vegetation ShadeMask Composite',
          colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
        });
        composite.setPipeline(this._getMaskCompositePipeline(device));
        composite.setBindGroup(0, this._ensureCompositeBindGroup(device));
        composite.draw(3);
        composite.end();
      }
      drawCalls += maskRuns + 2;
    }
    const pipelineMesh = nearTotal > 0 ? this._getMeshPipeline(device) : null;
    const nearSegments = this._nearSeg;
    for (let s = 0; s < slabsUsed; s++) {
      // 本组绘制前把 G-Buffer 深度整块拷一份（含地形 + 之前各组已画的树），供本组片元提前剔除
      encoder.copyTextureToTexture(
        { texture: gbufferDepth },
        { texture: depthCopy },
        [width, height, 1],
      );
      const pass = encoder.beginRenderPass({
        label: 'Vegetation Pass',
        colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
        // 同一份 G-Buffer 深度：load/store、可写——片元写 frag_depth，后面的 pass 自动被树遮挡
        // （depthCompare / depthWriteEnabled 是管线状态，见 _getPipeline 的 depthStencil，不在附件上）
        depthStencilAttachment: {
          view: depthView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
      });
      pass.setBindGroup(0, bindGroup);
      if (s === 0 && floorBlit) {
        // 地表程序化着色的回写：离屏地表色逐像素原样写回场景色目标（本 pass 的第一个 draw；之后画的树盖在它上面）
        pass.setPipeline(this._getFloorBlitPipeline(device));
        pass.setBindGroup(0, floorBlit);
        pass.draw(3);
        pass.setBindGroup(0, bindGroup);       // 回写用的是地表合成专用布局；后面的树画在共享绑定组上，重新绑定
      }
      if (s === 0 && pipelineMesh) {
        // ⑤ 近景真网格：画在第一个深度分组 render pass 的开头——深度写进同一张 G-Buffer 深度，
        //    之后的替身片元靠硬件深度测试被它挡住；近景网格为 0 棵时零命令。按变体各一次 drawIndexed
        //    （instance_index = 段首 + 段内序号，逐帧稳定）
        pass.setPipeline(pipelineMesh);
        pass.setVertexBuffer(1, forest.nearInstanceBuffer);
        const variantCount = Math.min(forest.trees.length, FOREST_NEAR_VARIANTS);
        for (let v = 0; v < variantCount; v++) {
          const first = nearSegments[v * 2];
          const count = nearSegments[v * 2 + 1] - first;
          if (count <= 0) continue;
          pass.setVertexBuffer(0, forest.vertexBuffers[v]);
          pass.setIndexBuffer(forest.indexBuffers[v], 'uint32');
          pass.drawIndexed(forest.indexCounts[v], count, 0, 0, first);
          drawCalls++;
        }
      }
      pass.setVertexBuffer(1, instanceBuffer);
      // 先画本组全部盒 run、再画全部矩形 run（同类连续 → 管线与槽 0 角点缓冲各绑一次；组内先后
      // 由硬件深度测试决定，与提交顺序无关）
      for (let kind = 0; kind < 2; kind++) {
        const box = kind === 0;
        pass.setPipeline(box ? pipelineBox : pipelineRect);
        pass.setVertexBuffer(0, box ? boxBuffer : rectBuffer);
        for (let r = 0; r < this._runTotal; r++) {
          if (this._runSlab[r] !== s || this._runKind[r] !== kind) continue;
          // draw(vertexCount, instanceCount, firstVertex, firstInstance)：首实例 = 该 run 的首条记录
          // （槽 1 实例缓冲整块绑定一次，firstInstance 跳过前面的记录）
          pass.draw(box ? BOX_VERTEX_COUNT : RECT_VERTEX_COUNT, this._runCount[r], 0, this._runFirst[r]);
          drawCalls++;
        }
      }
      pass.end();
    }
    stats.drawnTrees = this._drawnTrees;
    stats.drawCalls = drawCalls;
    stats.cpuMs = performance.now() - t0;
    stats.frame++;
  }

  /** 释放全部 GPU 资源（`Scene.destroy` / `setVegetation(null)` 调用）。之后 execute 静默早退；重复调用安全。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._forest = null;
    this._uniformBuffer?.destroy();
    this._uniformBuffer = null;
    this._boxBuffer?.destroy();
    this._boxBuffer = null;
    this._rectBuffer?.destroy();
    this._rectBuffer = null;
    this._depthCopy?.destroy();
    this._depthCopy = null;
    this._shadeMask?.destroy();
    this._shadeMask = null;
    this._shadeMaskView = null;
    this._bglComposite = null;
    this._layoutComposite = null;
    this._compositeBindGroup = null;
    this._compositeMask = null;
    this._floorRT?.destroy();
    this._floorRT = null;
    this._floorView = null;
    this._floorFormat = null;
    this._bglFloor = null;
    this._layoutFloor = null;
    this._floorSampleType = null;
    this._floorCompositeBindGroup = null;
    this._floorBlitBindGroup = null;
    this._floorDepth = null;
    this._floorTarget = null;
    this._floorMask = null;
    this._floorViewUsed = null;
    this._floorBglUsed = null;
    this._module = null;
    this._bgl = null;
    this._layout = null;
    this._bindGroup = null;
    this._bindGroupForest = null;
    this._bindGroupDepth = null;
    this._pipelines.clear();
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /** 线性输出：线性域目标（浮点 RT / *-srgb）+ 下游做色调映射（同 PointCloudPass 判据）。 */
  private _linearOutput(): boolean {
    return isLinearColorTarget(this._outputFormat) && this._toneMapped;
  }

  /** 共享资源（着色器模块 / 绑定组布局 / uniform / 盒与矩形角点缓冲）按需创建。 */
  private _ensureShared(device: GPUDevice): void {
    if (!this._module) {
      this._module = device.createShaderModule({ label: 'VegetationPass.Module', code: FOREST_MARCH_WGSL });
    }
    if (!this._bgl) {
      const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
      const F = GPUShaderStage.FRAGMENT;
      this._bgl = device.createBindGroupLayout({
        label: 'VegetationPass.BGL',
        entries: [
          { binding: 0, visibility: VF, buffer: { type: 'uniform' } },        // 共享相机 UBO
          { binding: 1, visibility: VF, buffer: { type: 'uniform' } },        // ForestU
          { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },    // albedoAO（层 = 变体）
          { binding: 3, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },    // normal
          { binding: 4, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },    // depthCov
          { binding: 5, visibility: F, sampler: { type: 'filtering' } },      // 线性 clamp-to-edge
          { binding: 6, visibility: F, texture: { sampleType: 'depth' } },    // depthCopy
        ],
      });
    }
    if (!this._bglComposite) {
      // 合成 pass 专用布局：只含它静态用到的两个绑定（ForestU @1 + 遮罩纹理 @7）。
      // 不能把遮罩纹理放进共享绑定组：遮罩 render pass 写它（RenderAttachment）时，若同一绑定组还引用它作
      // TextureBinding，WebGPU 判「同一同步范围里既可写又被绑定」→ 整帧作废
      this._bglComposite = device.createBindGroupLayout({
        label: 'VegetationPass.BGL.composite',
        entries: [
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        ],
      });
    }
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'VegetationPass.Uniforms',
        size: FOREST_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._boxBuffer) {
      const corners = new Float32Array(BOX_VERTEX_COUNT * 3);
      for (let i = 0; i < BOX_VERTEX_COUNT; i++) {
        const c = boxCorner(i);
        corners[i * 3] = c[0];
        corners[i * 3 + 1] = c[1];
        corners[i * 3 + 2] = c[2];
      }
      this._boxBuffer = device.createBuffer({
        label: 'VegetationPass.BoxCorners',
        size: corners.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._boxBuffer, 0, corners);
    }
    if (!this._rectBuffer) {
      const corners = new Float32Array(RECT_VERTEX_COUNT * 2);
      RECT_CORNERS.forEach(([x, y], i) => {
        corners[i * 2] = x;
        corners[i * 2 + 1] = y;
      });
      this._rectBuffer = device.createBuffer({
        label: 'VegetationPass.RectCorners',
        size: corners.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._rectBuffer, 0, corners);
    }
  }

  /** G-Buffer 深度副本：尺寸跟随深度纹理（resize 重建 G-Buffer 后自动重建）。 */
  private _ensureDepthCopy(device: GPUDevice, width: number, height: number): void {
    const cur = this._depthCopy;
    if (cur && cur.width === width && cur.height === height) return;
    cur?.destroy();
    this._depthCopy = device.createTexture({
      label: 'VegetationPass.DepthCopy',
      size: [width, height],
      format: 'depth32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
  }

  /** 林下遮罩纹理（r8unorm，尺寸 = G-Buffer；resize 重建 → 绑定组随视图身份重建）。同时用作 render attachment 与合成采样。 */
  private _ensureShadeMask(device: GPUDevice, width: number, height: number): void {
    const cur = this._shadeMask;
    if (cur && cur.width === width && cur.height === height && this._shadeMaskView) return;
    cur?.destroy();
    const tex = device.createTexture({
      label: 'VegetationPass.ShadeMask',
      size: [width, height],
      format: SHADE_MASK_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._shadeMask = tex;
    this._shadeMaskView = tex.createView({ label: 'VegetationPass.ShadeMask.view' });
  }

  /** 绑定组：随（forest, 深度副本）身份重建（换森林 / 换图集 / 尺寸变化）。 */
  private _ensureBindGroup(device: GPUDevice, forest: ForestScene, depthCopy: GPUTexture): GPUBindGroup {
    const cur = this._bindGroup;
    if (cur && this._bindGroupForest === forest && this._bindGroupDepth === depthCopy) return cur;
    const atlas = forest.atlas;
    const bg = device.createBindGroup({
      label: 'VegetationPass.BindGroup',
      layout: this._bgl as GPUBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this._cameraBuffer } },
        { binding: 1, resource: { buffer: this._uniformBuffer as GPUBuffer } },
        { binding: 2, resource: atlas.albedoAOView },
        { binding: 3, resource: atlas.normalView },
        { binding: 4, resource: atlas.depthCovView },
        { binding: 5, resource: atlas.sampler },
        { binding: 6, resource: depthCopy.createView({ label: 'VegetationPass.DepthCopy.view' }) },
      ],
    });
    this._bindGroup = bg;
    this._bindGroupForest = forest;
    this._bindGroupDepth = depthCopy;
    return bg;
  }

  /** 合成 pass 的绑定组（ForestU + 遮罩视图；遮罩纹理 resize 重建后随之重建）。 */
  private _ensureCompositeBindGroup(device: GPUDevice): GPUBindGroup {
    const maskView = this._shadeMaskView as GPUTextureView;
    const cur = this._compositeBindGroup;
    if (cur && this._compositeMask === maskView) return cur;
    const bg = device.createBindGroup({
      label: 'VegetationPass.BindGroup.composite',
      layout: this._bglComposite as GPUBindGroupLayout,
      entries: [
        { binding: 1, resource: { buffer: this._uniformBuffer as GPUBuffer } },
        { binding: 7, resource: maskView },
      ],
    });
    this._compositeBindGroup = bg;
    this._compositeMask = maskView;
    return bg;
  }

  /** 离屏地表色纹理（第 6 轮；与输出同格式、尺寸 = G-Buffer；格式 / 尺寸变化时重建 → 绑定组随之重建）。 */
  private _ensureFloorRT(device: GPUDevice, width: number, height: number): void {
    const format = this._outputFormat;
    const cur = this._floorRT;
    if (cur && cur.width === width && cur.height === height && this._floorFormat === format && this._floorView) return;
    cur?.destroy();
    const tex = device.createTexture({
      label: 'VegetationPass.FloorColor',
      size: [width, height],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._floorRT = tex;
    this._floorView = tex.createView({ label: 'VegetationPass.FloorColor.view' });
    this._floorFormat = format;
  }

  /**
   * 地表合成 / 回写共用布局：绑定 0（共享相机 UBO：合成片元反投影要视口尺寸与相机位置）、1（ForestU）、6（深度副本）、
   * 7（遮罩）、8（场景色 / 离屏地表色，2D 浮点纹理）。绑定 8 的 sampleType 随输出格式（`…32float` 这类不可过滤格式用
   * 'unfilterable-float'；着色器只用 textureLoad）。
   */
  private _getFloorLayout(device: GPUDevice): GPUPipelineLayout {
    const sampleType: GPUTextureSampleType = this._outputFormat.includes('32float') ? 'unfilterable-float' : 'float';
    if (this._bglFloor && this._layoutFloor && this._floorSampleType === sampleType) return this._layoutFloor;
    const F = GPUShaderStage.FRAGMENT;
    const bgl = device.createBindGroupLayout({
      label: 'VegetationPass.BGL.floor',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, buffer: { type: 'uniform' } },
        { binding: 6, visibility: F, texture: { sampleType: 'depth' } },
        { binding: 7, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 8, visibility: F, texture: { sampleType, viewDimension: '2d' } },
      ],
    });
    this._bglFloor = bgl;
    this._floorSampleType = sampleType;
    this._layoutFloor = device.createPipelineLayout({
      label: 'VegetationPass.PipelineLayout.floor',
      bindGroupLayouts: [bgl],
    });
    return this._layoutFloor;
  }

  /** 地表合成的两个绑定组：composite（8 = 场景色目标：读它）+ blit（8 = 离屏地表色：读它）。按对象身份缓存。 */
  private _ensureFloorBindGroups(
    device: GPUDevice, depthCopy: GPUTexture, target: GPUTextureView,
  ): { composite: GPUBindGroup; blit: GPUBindGroup } {
    this._getFloorLayout(device);
    const bgl = this._bglFloor as GPUBindGroupLayout;
    const maskView = this._shadeMaskView as GPUTextureView;
    const floorView = this._floorView as GPUTextureView;
    const shared = this._floorDepth === depthCopy && this._floorMask === maskView && this._floorBglUsed === bgl;
    if (!shared || this._floorCompositeBindGroup === null || this._floorTarget !== target) {
      this._floorCompositeBindGroup = device.createBindGroup({
        label: 'VegetationPass.BindGroup.floorComposite',
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: this._cameraBuffer } },
          { binding: 1, resource: { buffer: this._uniformBuffer as GPUBuffer } },
          { binding: 6, resource: depthCopy.createView({ label: 'VegetationPass.Floor.DepthCopy.view' }) },
          { binding: 7, resource: maskView },
          { binding: 8, resource: target },
        ],
      });
      this._floorTarget = target;
    }
    if (!shared || this._floorBlitBindGroup === null || this._floorViewUsed !== floorView) {
      this._floorBlitBindGroup = device.createBindGroup({
        label: 'VegetationPass.BindGroup.floorBlit',
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: this._cameraBuffer } },
          { binding: 1, resource: { buffer: this._uniformBuffer as GPUBuffer } },
          { binding: 6, resource: depthCopy.createView({ label: 'VegetationPass.Floor.DepthCopy.view.blit' }) },
          { binding: 7, resource: maskView },
          { binding: 8, resource: floorView },
        ],
      });
      this._floorViewUsed = floorView;
    }
    this._floorDepth = depthCopy;
    this._floorMask = maskView;
    this._floorBglUsed = bgl;
    return { composite: this._floorCompositeBindGroup as GPUBindGroup, blit: this._floorBlitBindGroup as GPUBindGroup };
  }

  /** 把一片森林 + 本帧相机打成 `ForestU`（752 B；偏移与 WGSL 结构体逐成员对账）。 */
  private _writeUniform(forest: ForestScene, camera: Camera, height: number): void {
    const u = this._uniformData;
    const put = (name: keyof typeof FOREST_UNIFORM_OFFSETS, x: number, y: number, z: number, w: number): void => {
      const o = FOREST_UNIFORM_OFFSETS[name] >> 2;
      u[o] = x; u[o + 1] = y; u[o + 2] = z; u[o + 3] = w;
    };
    // 锚点 double-single：hi = fround(center)，lo = center − hi（f64 相减后再落 f32）
    const anchor = forest.anchor.center;
    const hx = Math.fround(anchor[0]);
    const hy = Math.fround(anchor[1]);
    const hz = Math.fround(anchor[2]);
    put('anchorHi', hx, hy, hz, 0);
    put('anchorLo', anchor[0] - hx, anchor[1] - hy, anchor[2] - hz, 0);
    const enu = forest.anchor.enu;
    put('enuE', enu.east[0], enu.east[1], enu.east[2], 0);
    put('enuN', enu.north[0], enu.north[1], enu.north[2], 0);
    put('enuU', enu.up[0], enu.up[1], enu.up[2], 0);
    // 太阳方向单位化（零向量回退天顶）
    let sx = forest.sunDir[0];
    let sy = forest.sunDir[1];
    let sz = forest.sunDir[2];
    const sl = Math.hypot(sx, sy, sz);
    if (sl > 1e-9 && Number.isFinite(sl)) {
      sx /= sl; sy /= sl; sz /= sl;
    } else {
      sx = 0; sy = 0; sz = 1;
    }
    put('sunDir', sx, sy, sz, 0);
    put('sunColor', forest.sunColor[0], forest.sunColor[1], forest.sunColor[2], forest.sunIntensity);
    put('sky', forest.skyColor[0], forest.skyColor[1], forest.skyColor[2], 0);
    put('ground', forest.groundColor[0], forest.groundColor[1], forest.groundColor[2], 0);
    put('fog', forest.fogColor[0], forest.fogColor[1], forest.fogColor[2], forest.fogDensity);
    const atlas = forest.atlas;
    // 每像素张角（rad）= 2·tan(fovy/2) / 高 = 2 / (P[1][1]·H)
    const proj = camera.projectionMatrix.values;
    const pixelAngle = 2 / (Math.max(proj[5], 1e-6) * Math.max(height, 1));
    put('atlas', atlas.grid, atlas.baseRes, atlas.levels, pixelAngle);
    // w = 帧号·2 + 线性输出标志（着色器取低 1 位判输出域、右移 1 位得帧号）
    const linear = this._linearOutput();
    put('params', forest.maxDistanceM, forest.boxNearM, forest.brightness,
      forest.stats.frame * 2 + (linear ? 1 : 0));
    // 落影：强度 / 抬升 / 顺阳拉伸（≤ 0 = 自动：0.8 / tan(太阳高度角)，夹到 [0.55, 2.4]——太阳越低影子越长）
    const sinEl = sx * enu.up[0] + sy * enu.up[1] + sz * enu.up[2];
    const cosEl = Math.sqrt(Math.max(0, 1 - sinEl * sinEl));
    // 第 6 轮：拉伸系数 0.8 → 1.0、上限 2.4 → 3.4（38° 太阳 ≈ 1.28 倍、8° 太阳 ≈ 3.4 倍）→ 低太阳时林下落影明显拉长
    const autoStretch = Math.min(3.4, Math.max(0.55, (1.0 * cosEl) / Math.max(sinEl, 1e-3)));
    put('shadow', forest.shadowStrength, forest.shadowLiftM,
      forest.shadowStretch > 0 ? forest.shadowStretch : autoStretch, 0);
    // 第 5 轮：近景真网格带参数（nearMeshM / 抖动带）与林下遮罩强度
    put('near', forest.nearMeshM, forest.nearMeshBandM, forest.maskStrength, 0);
    // 第 6 轮：地表程序化着色 —— 地面平均亮度参考 lRef 按场景色所在域换算（线性输出用线性值，显示域用 pow(·, 1/2.2)）；
    // 空地圆最多 FOREST_MAX_CLEARINGS 个（非法 / 缺项槽位填 0 = 空槽，着色器只认 radiusM > 0）
    const lRefLin = Number.isFinite(forest.groundLumRef) ? Math.max(forest.groundLumRef, 1e-4) : FOREST_FLOOR_LUM_REF_LINEAR;
    // groundParams.y = 相机离地高度（米；第 8 轮：俯瞰调色档门限，见 ForestScene.cameraAglM）
    const camAgl = Number.isFinite(forest.cameraAglM) ? Math.max(0, forest.cameraAglM) : 0;
    put('groundParams', linear ? lRefLin : Math.pow(lRefLin, 1 / 2.2), camAgl, 0, 0);
    const aClear = FOREST_UNIFORM_OFFSETS.clearings >> 2;
    for (let i = 0; i < FOREST_MAX_CLEARINGS; i++) {
      const c = forest.clearings[i];
      const o = aClear + i * 4;
      const ok = !!c && Number.isFinite(c.eM) && Number.isFinite(c.nM) && Number.isFinite(c.radiusM) && c.radiusM > 0;
      u[o] = ok ? c.eM : 0;
      u[o + 1] = ok ? c.nM : 0;
      u[o + 2] = ok ? c.radiusM : 0;
      u[o + 3] = 0;
    }
    // 地被遮罩的反投影矩阵 = 未抖动相机相对投影（proj·viewRot，与 Scene 写进相机 UBO 的同一个算式）的逆。
    // 相机 UBO 里的是含 TAA 抖动的版本：两者只差 ≤ 0.5 px 的 NDC 平移，反投影出的地面位置误差是亚像素级
    //（35 m 处 ≈ 2 cm，远小于 0.25 m 的最细噪声尺度），TAA 累积后无感；pass 拿不到本帧抖动值，故不补
    const tail = buildCameraRtcTail(camera, null, this._rtcScratch);
    invert4x4ColumnMajor(tail.viewRotProjMatrix, this._invViewRotProj, this._invScratch);
    u.set(this._invViewRotProj, FOREST_UNIFORM_OFFSETS.invViewRotProj >> 2);
    // 逐变体数组（下标 = variant；没有的槽位沿用最后一个变体，着色器把 variant 位夹在实际变体数内）
    const trees = forest.trees;
    const last = trees.length - 1;
    const aCenter = FOREST_UNIFORM_OFFSETS.varCenterRadius >> 2;
    const aBmin = FOREST_UNIFORM_OFFSETS.varBminFrame >> 2;
    const aBmax = FOREST_UNIFORM_OFFSETS.varBmaxHeight >> 2;
    const aCrown = FOREST_UNIFORM_OFFSETS.varCrown >> 2;
    const aSpan = FOREST_UNIFORM_OFFSETS.varCrownSpan >> 2;
    const aTrunk = FOREST_UNIFORM_OFFSETS.varTrunk >> 2;
    for (let v = 0; v < FOREST_MAX_VARIANTS; v++) {
      const t = trees[Math.min(v, last)];
      const c = t.crown;
      const o = v * 4;
      u[aCenter + o] = t.center[0]; u[aCenter + o + 1] = t.center[1]; u[aCenter + o + 2] = t.center[2]; u[aCenter + o + 3] = t.radius;
      u[aBmin + o] = t.bmin[0]; u[aBmin + o + 1] = t.bmin[1]; u[aBmin + o + 2] = t.bmin[2]; u[aBmin + o + 3] = t.frameHalf;
      u[aBmax + o] = t.bmax[0]; u[aBmax + o + 1] = t.bmax[1]; u[aBmax + o + 2] = t.bmax[2]; u[aBmax + o + 3] = t.heightM;
      u[aCrown + o] = c.center[0]; u[aCrown + o + 1] = c.center[1]; u[aCrown + o + 2] = c.center[2]; u[aCrown + o + 3] = c.radius;
      u[aSpan + o] = c.bottom; u[aSpan + o + 1] = c.top; u[aSpan + o + 2] = 0; u[aSpan + o + 3] = 0;
      u[aTrunk + o] = t.trunkCone[0]; u[aTrunk + o + 1] = t.trunkCone[1]; u[aTrunk + o + 2] = t.trunkCone[2]; u[aTrunk + o + 3] = 0;
    }
  }

  /** 绘制管线按 `${format}:${linear}:${box}` 缓存：写深度 + `less-equal`；盒只画背面、矩形不剔除。 */
  private _getPipeline(device: GPUDevice, box: boolean, linear: boolean): GPURenderPipeline {
    const format = this._outputFormat;
    const key = `${format}:${linear ? 1 : 0}:${box ? 1 : 0}`;
    const cached = this._pipelines.get(key);
    if (cached) return cached;
    const module = this._module as GPUShaderModule;
    const cornerLayout: GPUVertexBufferLayout = box
      ? { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }
      : RECT_CORNER_LAYOUT;
    const pipeline = device.createRenderPipeline({
      label: box ? 'VegetationPass.Pipeline.box' : 'VegetationPass.Pipeline.rect',
      layout: this._pipelineLayout(device),
      vertex: {
        module,
        entryPoint: box ? 'vs_box' : 'vs_rect',
        buffers: [cornerLayout, INSTANCE_LAYOUT],
      },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list', cullMode: box ? 'front' : 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal' },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /** 管线布局（组 0 = 共享绑定组布局；懒建并缓存）。 */
  private _pipelineLayout(device: GPUDevice): GPUPipelineLayout {
    if (!this._layout) {
      this._layout = device.createPipelineLayout({
        label: 'VegetationPass.PipelineLayout',
        bindGroupLayouts: [this._bgl as GPUBindGroupLayout],
      });
    }
    return this._layout;
  }

  /**
   * 林下遮罩·逐株贴地四边形管线（写遮罩纹理 r8unorm）：`vs_shadow` / `fs_shadow`，6 顶点四边形 + 实例槽 1；
   * 混合 **max**（color/alpha 都是 `one × src + one × dst, max`：重叠处取遮蔽量最大者，不越乘越黑）；
   * 不写深度、`less-equal` 只读挂 G-Buffer 深度做遮挡。
   */
  private _getMaskPipeline(device: GPUDevice): GPURenderPipeline {
    const key = 'SM';
    const cached = this._pipelines.get(key);
    if (cached) return cached;
    const module = this._module as GPUShaderModule;
    const pipeline = device.createRenderPipeline({
      label: 'VegetationPass.Pipeline.shadeMask',
      layout: this._pipelineLayout(device),
      vertex: { module, entryPoint: 'vs_shadow', buffers: [RECT_CORNER_LAYOUT, INSTANCE_LAYOUT] },
      fragment: { module, entryPoint: 'fs_shadow', targets: [MASK_TARGET_MAX] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /**
   * 林下遮罩·全屏地被管线：`vs_fullscreen` / `fs_groundMask` 写 r8unorm 遮罩（与清 0 的目标做 max 混合 = 覆盖）；
   * 深度 `always`（全屏三角形 NDC z = 1，不能被地形深度挡掉）、不写深度。
   */
  private _getMaskGroundPipeline(device: GPUDevice): GPURenderPipeline {
    const key = 'SG';
    const cached = this._pipelines.get(key);
    if (cached) return cached;
    const module = this._module as GPUShaderModule;
    const pipeline = device.createRenderPipeline({
      label: 'VegetationPass.Pipeline.shadeMaskGround',
      layout: this._pipelineLayout(device),
      vertex: { module, entryPoint: 'vs_fullscreen' },
      fragment: { module, entryPoint: 'fs_groundMask', targets: [MASK_TARGET_MAX] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /**
   * 林下遮罩·合成管线：`vs_fullscreen` / `fs_maskComposite` → 场景色目标（`_outputFormat`）。
   * 颜色乘法混合 `zero × src + src × dst` = 片元输出的 `1 − maskStrength·s` × 场景色，alpha 保持目标不变；
   * 无深度附件（render pass 不挂深度）。
   */
  private _getMaskCompositePipeline(device: GPUDevice): GPURenderPipeline {
    const format = this._outputFormat;
    const key = `SC:${format}`;
    const cached = this._pipelines.get(key);
    if (cached) return cached;
    const module = this._module as GPUShaderModule;
    if (!this._layoutComposite) {
      this._layoutComposite = device.createPipelineLayout({
        label: 'VegetationPass.PipelineLayout.composite',
        bindGroupLayouts: [this._bglComposite as GPUBindGroupLayout],
      });
    }
    const pipeline = device.createRenderPipeline({
      label: 'VegetationPass.Pipeline.shadeMaskComposite',
      layout: this._layoutComposite,
      vertex: { module, entryPoint: 'vs_fullscreen' },
      fragment: {
        module,
        entryPoint: 'fs_maskComposite',
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'zero', dstFactor: 'src', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /**
   * 地表程序化着色·合成管线（第 6 轮）：`fs_floorComposite` → 离屏地表色纹理（`_outputFormat`，不混合、整像素替换）。
   * 渲染目标 = `_floorRT`（同尺寸同格式），场景色目标只作绑定 8 采样。
   */
  private _getFloorCompositePipeline(device: GPUDevice): GPURenderPipeline {
    const format = this._outputFormat;
    const key = `FC:${format}`;
    const cached = this._pipelines.get(key);
    if (cached) return cached;
    const module = this._module as GPUShaderModule;
    const pipeline = device.createRenderPipeline({
      label: 'VegetationPass.Pipeline.floorComposite',
      layout: this._getFloorLayout(device),
      vertex: { module, entryPoint: 'vs_fullscreen' },
      fragment: { module, entryPoint: 'fs_floorComposite', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /** 地表程序化着色·回写管线：`fs_floorBlit` 把离屏地表色原样写回场景色目标（`target`，不混合）。
   *  它画在第一个深度分组 render pass 的开头 → 深度状态必须与该 pass 的附件状态一致（只读、`always`，不写深度）。 */
  private _getFloorBlitPipeline(device: GPUDevice): GPURenderPipeline {
    const format = this._outputFormat;
    const key = `FB:${format}`;
    const cached = this._pipelines.get(key);
    if (cached) return cached;
    const module = this._module as GPUShaderModule;
    const pipeline = device.createRenderPipeline({
      label: 'VegetationPass.Pipeline.floorBlit',
      layout: this._getFloorLayout(device),
      vertex: { module, entryPoint: 'vs_fullscreen' },
      fragment: { module, entryPoint: 'fs_floorBlit', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /**
   * 近景真网格管线：`vs_mesh` / `fs_mesh`，槽 0 = 网格 VB（40 B 交错，location 0/8/9/10），槽 1 = 近景实例缓冲；
   * 双面（`cullMode: 'none'`：叶片背面 / 开管树干都画，片元里法线翻向观察者）、写深度 `less-equal`。
   * 片元不写 frag_depth（深度来自光栅化，与 G-Buffer 同一抖动投影）。
   */
  private _getMeshPipeline(device: GPUDevice): GPURenderPipeline {
    const format = this._outputFormat;
    const key = `M:${format}`;
    const cached = this._pipelines.get(key);
    if (cached) return cached;
    const module = this._module as GPUShaderModule;
    const pipeline = device.createRenderPipeline({
      label: 'VegetationPass.Pipeline.mesh',
      layout: this._pipelineLayout(device),
      vertex: { module, entryPoint: 'vs_mesh', buffers: [MESH_LAYOUT, INSTANCE_LAYOUT] },
      fragment: { module, entryPoint: 'fs_mesh', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less-equal' },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /**
   * 近景真网格带的每帧准备：相机角点 EN（相对锚点，米）→ `selectNearInstances` 选半径
   * `max(nearMeshM + nearMeshBandM, nearMeshM·1.08)`（1.08 = 抖动阈值上限，防止参数配小后漏树）内的记录 →
   * **第 6 轮两道 CPU 剔除**（只剪 GPU 本来就不画的实例，画面不变）：
   *  ① 视锥剔除：以「树根 + rot·center·scale」为心、`radius·scale` 为半径的包围球与视锥 6 平面测试
   *     （山坡机位下方、空中机位正下方的树不在视锥里，不再白白跑每棵 4 万顶点的顶点着色器）；
   *  ② 与 WGSL `nearMeshGone` 同式的 3D 判据：相机到树冠中心距离 < `nearMeshM·(0.92 + 0.16·hash(色调种子))`
   *     的才进缓冲（CPU 选的是水平圆，比 3D 判据多出外层一圈；多选的实例在顶点着色器里退化，白白耗顶点）。
   * → 按变体段顺序把 20 B 记录原样拷进暂存 → `writeBuffer` 到近景实例缓冲。返回写入条数（0 = 零绘制）。
   */
  private _writeNearInstances(device: GPUDevice, forest: ForestScene, camera: Camera): number {
    const nearM = forest.nearMeshM;
    const radius = Math.max(nearM + forest.nearMeshBandM, nearM * 1.08);
    if (!(radius > 0) || forest.trees.length === 0) return 0;
    const anchor = forest.anchor;
    const enu = anchor.enu;
    const p = camera.position;
    const ox = p.x - anchor.center[0];
    const oy = p.y - anchor.center[1];
    const oz = p.z - anchor.center[2];
    const camE = (ox * enu.east[0] + oy * enu.east[1] + oz * enu.east[2]) * EARTH_RADIUS_M;
    const camN = (ox * enu.north[0] + oy * enu.north[1] + oz * enu.north[2]) * EARTH_RADIUS_M;
    const total = selectNearInstances(forest.data, camE, camN, radius, this._nearOut, this._nearSeg);
    if (total <= 0) return 0;
    const src = new Uint32Array(forest.data.records);
    const f32r = new Float32Array(forest.data.records);   // posRel 三通道的浮点视图（位拷贝仍走 src）
    const dst = this._nearStageU32;
    const out = this._nearOut;
    const seg = this._nearSeg;
    const trees = forest.trees;
    const variants = Math.min(trees.length, FOREST_NEAR_VARIANTS);
    const invR = 1 / EARTH_RADIUS_M;
    const ac = anchor.center;
    const [ex, ey, ez] = enu.east;
    const [nx, ny, nz] = enu.north;
    const [ux, uy, uz] = enu.up;
    let w = 0;
    for (let v = 0; v < variants; v++) {
      const t = trees[v];
      const cc = t.crown.center;         // 树冠中心（植物空间，米）——与 WGSL plantBegin 的 varCenterRadius 同一值
      const tcx = t.center[0], tcy = t.center[1], tcz = t.center[2], trad = t.radius;
      const first = w;
      for (let k = seg[v * 2]; k < seg[v * 2 + 1]; k++) {
        const r = out[k] * 5;
        const fx = f32r[r], fy = f32r[r + 1], fz = f32r[r + 2];
        const packed = src[r + 3];
        const dataWord = src[r + 4];
        const seed = dataWord >>> 24;
        const yaw = (packed & 0xffff) * (2 * Math.PI / 65536);
        const cy = Math.cos(yaw), sy = Math.sin(yaw);
        const scale = (packed >>> 16) * (4 / 65535);
        const sc = scale * invR;
        // 植物 x 轴 = 东·c + 北·s、y 轴 = 天、z 轴 = 北·c − 东·s（同 WGSL place）
        // ① 包围球（树心 = 树根 + rot·center·scale）与视锥
        const bxw = (ex * cy + nx * sy) * tcx + ux * tcy + (nx * cy - ex * sy) * tcz;
        const byw = (ey * cy + ny * sy) * tcx + uy * tcy + (ny * cy - ey * sy) * tcz;
        const bzw = (ez * cy + nz * sy) * tcx + uz * tcy + (nz * cy - ez * sy) * tcz;
        const sphX = ac[0] + fx + bxw * sc;
        const sphY = ac[1] + fy + byw * sc;
        const sphZ = ac[2] + fz + bzw * sc;
        if (!this._sphereIntersectsFrustum(sphX, sphY, sphZ, trad * sc * 1.05 + 1e-9)) continue;
        // ② 相机到树冠中心 3D 距离（相机相对树根 + rot·crown.center·scale）
        const cwx = (ex * cy + nx * sy) * cc[0] + ux * cc[1] + (nx * cy - ex * sy) * cc[2];
        const cwy = (ey * cy + ny * sy) * cc[0] + uy * cc[1] + (ny * cy - ey * sy) * cc[2];
        const cwz = (ez * cy + nz * sy) * cc[0] + uz * cc[1] + (nz * cy - ez * sy) * cc[2];
        const dxm = fx + cwx * sc - ox;
        const dym = fy + cwy * sc - oy;
        const dzm = fz + cwz * sc - oz;
        const distM = Math.hypot(dxm, dym, dzm) * EARTH_RADIUS_M;
        // 与 WGSL nearMeshGone 同式：阈值 = nearMeshM·(0.92 + 0.16·rnd01(pcg(seed·1973 + 77)))；+2 cm 余量吸收 f32 舍入
        const limit = nearM * (0.92 + 0.16 * this._nearRand(pcgU32((Math.imul(seed, 1973) + 77) >>> 0))) + 0.02;
        if (distM >= limit) continue;
        dst[w] = src[r];
        dst[w + 1] = src[r + 1];
        dst[w + 2] = src[r + 2];
        dst[w + 3] = packed;
        dst[w + 4] = dataWord;
        w += 5;
      }
      seg[v * 2] = first / 5;
      seg[v * 2 + 1] = w / 5;
    }
    if (w === 0) return 0;
    device.queue.writeBuffer(forest.nearInstanceBuffer, 0, this._nearStageU8, 0, w * 4);
    return w / 5;
  }

  /** rnd01(pcg(v))（与 WGSL `rnd01(pcg(v))` 同式；2^32 归一）。 */
  private _nearRand(v: number): number {
    return v * (1 / 4294967296);
  }

  /**
   * 视锥 + 画距剔除：写 `_near[i]`（相机到格包围球的最近距离，米；−1 = 剔除）、同步
   * `cell.nearM`，把可见格的排序键写进 `_keys`（`round(max(nearM, 1)·8)·2³² + i`：升序即
   * 距离升序（1/8 m 量化，近于 1 m 并列按格下标）；尾部填 +Infinity 沉底）。
   * 复用缓冲按格数扩容，不每帧分配。
   */
  private _cull(camera: Camera, forest: ForestScene): void {
    const cells = forest.cells;
    const n = cells.length;
    if (this._near.length < n) {
      this._near = new Float32Array(n);
      this._slab = new Int8Array(n);
      this._kind = new Uint8Array(n);
      this._keys = new Float64Array(n);
      this._runSlab = new Uint8Array(n);
      this._runKind = new Uint8Array(n);
      this._runFirst = new Uint32Array(n);
      this._runCount = new Uint32Array(n);
      this._runNear = new Float32Array(n);
    }
    this._extractFrustumPlanes(camera.viewProjectionMatrix.values);
    const cx = camera.position.x;
    const cy = camera.position.y;
    const cz = camera.position.z;
    const maxDist = forest.maxDistanceM;
    const invR = 1 / EARTH_RADIUS_M;
    const near = this._near;
    const keys = this._keys;
    const slab = this._slab;
    let visible = 0;
    for (let i = 0; i < n; i++) {
      const cell = cells[i];
      const c = cell.center;
      const rN = cell.radiusM * invR;
      if (!this._sphereIntersectsFrustum(c[0], c[1], c[2], rN)) {
        near[i] = -1;
        slab[i] = -1;
        continue;
      }
      const dx = c[0] - cx;
      const dy = c[1] - cy;
      const dz = c[2] - cz;
      // 相机到格包围球的最近距离（米）= 球心距 − 半径；球比盒更保守，不会漏画
      const dM = Math.sqrt(dx * dx + dy * dy + dz * dz) * EARTH_RADIUS_M - cell.radiusM;
      cell.nearM = dM;
      if (dM > maxDist) {
        near[i] = -1;
        slab[i] = -1;
        continue;
      }
      near[i] = dM;
      // 排序键 = 距离（1/8 m 量化，近于 1 m 钳到 1 m）× 2³² + 格下标。必须是「整数 × 2³² + 下标」：
      // 下标占低 32 位原样取出（`key >>> 0`），距离若是带小数的浮点数，小数部分会把低 32 位搅乱。
      // 量程：7000 m × 8 = 56000 < 2²¹ → key < 2^48 < 2^53，f64 精确。
      keys[visible++] = Math.round(Math.max(dM, 1) * 8) * 4294967296 + i;
    }
    for (let k = visible; k < n; k++) keys[k] = Infinity;
    keys.sort(); // 数值升序；Infinity 沉底
  }

  /**
   * 把可见格按 nearM 升序分成 `slabs` 个几何等距组（边界 `d0·(d1/d0)^(g/slabs)`，d0 下限 1 m），
   * 再按记录数组顺序合并「同组、同类、记录首尾相接」的格为一个 run。写 `_run*` 缓冲与
   * `_drawnTrees`，返回用到的组数（最高非空组下标 + 1）。
   */
  private _group(forest: ForestScene): number {
    const cells = forest.cells;
    const n = cells.length;
    const keys = this._keys;
    const near = this._near;
    const slab = this._slab;
    const kind = this._kind;
    const slabs = Math.min(MAX_SLABS, Math.max(MIN_SLABS, Math.round(forest.slabs) || MIN_SLABS));
    let visible = 0;
    while (visible < n && keys[visible] < Infinity) visible++;
    this._runTotal = 0;
    this._drawnTrees = 0;
    if (visible === 0) return 0;
    const dFirst = near[keys[0] >>> 0];
    const dLast = near[keys[visible - 1] >>> 0];
    const base = Math.max(dFirst, 1);
    const ratio = dLast > base ? dLast / base : 1;
    const bounds = this._slabBounds;
    bounds[0] = -Infinity;
    for (let g = 1; g < slabs; g++) bounds[g] = base * Math.pow(ratio, g / slabs);
    bounds[slabs] = Infinity;
    const boxNear = forest.boxNearM;
    let g = 0;
    for (let k = 0; k < visible; k++) {
      const i = keys[k] >>> 0;
      const d = near[i];
      while (g < slabs - 1 && d >= bounds[g + 1]) g++;
      slab[i] = g;
      kind[i] = d < boxNear ? 0 : 1;
    }
    // 按记录数组顺序（= 格下标顺序）合并连续 run
    const runSlab = this._runSlab;
    const runKind = this._runKind;
    const runFirst = this._runFirst;
    const runCount = this._runCount;
    const runNear = this._runNear;
    let total = 0;
    let drawn = 0;
    let slabMax = 0;
    let open = false;
    let curSlab = -1;
    let curKind = -1;
    let curFirst = 0;
    let curCount = 0;
    let curNear = 0;
    for (let i = 0; i < n; i++) {
      const s = slab[i];
      if (s < 0) {
        if (open) {
          runSlab[total] = curSlab;
          runKind[total] = curKind;
          runFirst[total] = curFirst;
          runCount[total] = curCount;
          runNear[total] = curNear;
          total++;
          drawn += curCount;
          if (curSlab + 1 > slabMax) slabMax = curSlab + 1;
          open = false;
        }
        continue;
      }
      const cell = cells[i];
      const k = kind[i];
      if (open && s === curSlab && k === curKind && curFirst + curCount === cell.first) {
        curCount += cell.count;
        if (near[i] < curNear) curNear = near[i];      // run 取各格里最近的距离（跳远格时要保守：宁可多画不可漏影）
        continue;
      }
      if (open) {
        runSlab[total] = curSlab;
        runKind[total] = curKind;
        runFirst[total] = curFirst;
        runCount[total] = curCount;
        runNear[total] = curNear;
        total++;
        drawn += curCount;
        if (curSlab + 1 > slabMax) slabMax = curSlab + 1;
      }
      curSlab = s;
      curKind = k;
      curFirst = cell.first;
      curCount = cell.count;
      curNear = near[i];
      open = true;
    }
    if (open) {
      runSlab[total] = curSlab;
      runKind[total] = curKind;
      runFirst[total] = curFirst;
      runCount[total] = curCount;
      runNear[total] = curNear;
      total++;
      drawn += curCount;
      if (curSlab + 1 > slabMax) slabMax = curSlab + 1;
    }
    this._runTotal = total;
    this._drawnTrees = drawn;
    return slabMax;
  }

  /**
   * 从 viewProj 矩阵（列主序）抽取 6 平面到 `_frustumPlanes`。
   * 与 `renderer/Frustum.ts` 的 `_extract` 逐式一致（同样的行 / 符号顺序、`Math.sqrt` 归一化与
   * `len > 1e-12` 分支），与 `PointCloudPass._extractFrustumPlanes` 同款：省掉每帧新建对象。
   */
  private _extractFrustumPlanes(values: Float32Array): void {
    const planes = this._frustumPlanes;
    for (let p = 0; p < 6; p++) {
      const k = FRUSTUM_ROWS[p];
      const sign = FRUSTUM_SIGNS[p];
      const o = p * 4;
      const a = values[3] + sign * values[k];
      const b = values[7] + sign * values[4 + k];
      const c = values[11] + sign * values[8 + k];
      const d = values[15] + sign * values[12 + k];
      const len = Math.sqrt(a * a + b * b + c * c);
      if (len > 1e-12) {
        planes[o] = a / len;
        planes[o + 1] = b / len;
        planes[o + 2] = c / len;
        planes[o + 3] = d / len;
      } else {
        planes[o] = a;
        planes[o + 1] = b;
        planes[o + 2] = c;
        planes[o + 3] = d;
      }
    }
  }

  /** 保守球体视锥测试（逐式复刻 `Frustum.intersectsSphere`）：任一平面 `n·c + d < −r` 判锥外。 */
  private _sphereIntersectsFrustum(x: number, y: number, z: number, radius: number): boolean {
    const planes = this._frustumPlanes;
    for (let i = 0; i < 6; i++) {
      const o = i * 4;
      const distance = planes[o] * x + planes[o + 1] * y + planes[o + 2] * z + planes[o + 3];
      if (distance < -radius) return false;
    }
    return true;
  }
}

export default VegetationPass;
