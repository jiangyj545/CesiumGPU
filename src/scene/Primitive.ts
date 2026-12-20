import { Context } from '../renderer/Context';
import { Matrix4 } from '../math/Matrix4';
import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import {
  DRAPE_TEXTURE_COUNT,
  GBUFFER_SHADER,
  GBUFFER_GLOBE_ENTRY_POINT,
  GBUFFER_PBR_ENTRY_POINT,
  GBUFFER_PBR_NO_TANGENT_VERTEX_ENTRY_POINT,
  GBUFFER_PBR_SHADER,
  GBUFFER_PBR_VERTEX_ENTRY_POINT,
  GBUFFER_TERRAIN_ENTRY_POINT,
  GBUFFER_TERRAIN_UNLIT_ENTRY_POINT,
  GBUFFER_UNLIT_ENTRY_POINT,
  PBR_FLAG_ALPHA_MASK,
  PBR_FLAG_EMISSIVE_TEXTURE,
  PBR_FLAG_MR_TEXTURE,
  PBR_FLAG_NORMAL_TEXTURE,
  PBR_FLAG_OCCLUSION_TEXTURE,
  PBR_MATERIAL_GROUP2_BINDINGS,
  PBR_MATERIAL_OFFSETS,
  PBR_MATERIAL_UBO_SIZE,
} from '../shaders/GBufferShader';

/**
 * PBR 材质输入（材质与色彩 PBR 改造 W1 · T3）：`PrimitiveOptions.pbr`。
 * 只给 `shadingModel: 'pbr'` 的不透明子图元（OPAQUE / MASK）用；BLEND 走透明旧路径。
 *
 * 口径 = glTF 2.0 metallic-roughness：
 *  - 因子全为线性值；缺省 metallic 1 / roughness 1 / emissive [0,0,0] / occlusionStrength 1 /
 *    normalScale 1（glTF 规范缺省，≠ legacy 的 0 / 0.5）；
 *  - 基色因子缺省取 `PrimitiveOptions.color` / `alpha`（Model 已把 glTF baseColorFactor 写进
 *    color / alpha；两者都给出时 `baseColorFactor` 优先，并写入 `_color` / `_alpha`，此后
 *    `primitive.color` / `alpha` 的改写照常同步到 PBR 材质 UBO）；
 *  - 四张辅助贴图（ORM 约定：metallicRoughness.b/.g、occlusion.r）缺省不采样（flags 位跳过），
 *    绑定用 1×1 白占位纹理；采样器复用组 1 的 baseColor 采样器；**贴图归调用方所有
 *    （Model 持有并在 destroy 时释放），`Primitive.destroy()` 不释放它们**；
 *  - `alphaCutoff` 给出即启用 alphaMode = MASK（`alpha < cutoff` discard，仍在不透明通道写深度）；
 *  - `doubleSided` → 双面管线（cullMode 'none'，背面片元翻转 N / T）；
 *  - `tangents` 长度须 = 顶点数 × 4，不符则构造期 warn 并忽略（走无切线管线）。
 */
export interface PbrMaterialInput {
  /** 线性基色因子 RGBA（glTF baseColorFactor）；缺省取 PrimitiveOptions.color / alpha。 */
  baseColorFactor?: readonly [number, number, number, number];
  /** 金属度因子（缺省 1）。 */
  metallicFactor?: number;
  /** 粗糙度因子（缺省 1）。 */
  roughnessFactor?: number;
  /** 自发光因子（线性 RGB，缺省 [0, 0, 0]）。 */
  emissiveFactor?: readonly [number, number, number];
  /** 遮蔽强度（缺省 1）：`ao = mix(1, tex.r, occlusionStrength)`。 */
  occlusionStrength?: number;
  /** 法线贴图 xy 缩放（缺省 1）。 */
  normalScale?: number;
  /** alpha 裁切阈值：给出即 alphaMode = MASK（缺省 undefined = OPAQUE）。 */
  alphaCutoff?: number;
  /** 双面渲染（缺省 false）。 */
  doubleSided?: boolean;
  metallicRoughnessTexture?: GPUTexture;
  normalTexture?: GPUTexture;
  occlusionTexture?: GPUTexture;
  emissiveTexture?: GPUTexture;
}

export interface PrimitiveOptions {
  /** Interleaved vertex buffer: [position(3), normal(3), uv(2)] per vertex */
  vertices: Float32Array;
  indices:  Uint32Array;
  /** World-space position (normalised ECEF, Earth radius = 1) */
  position?: Cartesian3;
  /** Uniform scale in world units */
  scale?: number;
  /** Base colour if no texture */
  color?: Color;
  /** Whether this primitive should be rendered as transparent */
  translucent?: boolean;
  /** Alpha for transparent primitives */
  alpha?: number;
  /**
   * PBR 材质（材质与色彩 PBR 改造 W1 · T3；见 {@link PbrMaterialInput}）。给出即本图元
   * 走 PBR G-Buffer 管线（`isPbr === true`），写 material / emissive 两个新 MRT 通道，光照端
   * 走 GGX + IBL；缺省 undefined = legacy Blinn-Phong 路径（零变化）。
   */
  pbr?: PbrMaterialInput;
  /**
   * 逐顶点切线（4 float / 顶点：xyz 切线 + w 手性），供 PBR 法线贴图 TBN 用。仅 PBR 图元
   * 且带法线贴图时需要（无切线时管线不声明切线顶点槽，片元端回退确定性别名轴）。
   */
  tangents?: Float32Array;
  /**
   * Unlit (emissive) rendering: draw with the unlit G-Buffer pipeline variant.
   * The G-Buffer fragment writes a zero-length normal marker which the
   * lighting pass detects to output raw albedo (no shading).  pickId and
   * bind-group structure are identical to lit primitives.
   */
  unlit?: boolean;
  /**
   * Per-vertex pick id override (u32, one entry per vertex) — F12 instance-level
   * picking. Stored in a SECOND vertex buffer (stride 4, format 'uint32') that
   * only the pick pipeline binds (see PickPass); the G-Buffer path is untouched.
   * A value of 0 means "no instance" and falls back to the primitive pickId.
   * Ids must stay below 0x800000: the pick shader emits `0x800000 | instanceId`
   * so the instance id space never collides with primitive pickIds.
   */
  instanceIds?: Uint32Array;
  /**
   * Screen-space constant ribbon half width in CSS pixels (>0 opts this
   * primitive into the polyline screen-space path of the transparent
   * pipeline: the vertex shader expands it to `× dpr` device pixels —
   * CesiumJS polyline semantics). The geometry must be a centreline ribbon
   * from `PolylineGeometry` with `screenSpaceWidth: true`. 0/undefined =
   * ordinary world-space mesh. Default: 0.
   */
  screenSpaceHalfWidthCssPx?: number;
  /**
   * RTC（relative-to-center）几何中心：真 WGS84 归一化 ECEF [x,y,z]（f64 JS
   * 数值）。给出时，顶点 attribute 解释为**相对该中心的偏移**（幅度小 → f32
   * 量化亚毫米），GBuffer/Pick 深度走 encoded-camera 精确路径；缺省 undefined
   * = 顶点即世界坐标（旧行为逐位兼容）。modelMatrix 必须为单位阵（纯平移
   * 语义已并入中心）。
   */
  origin?: [number, number, number];
  /**
   * 矩阵 RTC（flag=2）：顶点 = 模型局部小坐标，模型矩阵平移列在 UBO 尾段
   * 做 f64→hi/lo 拆分，shader 内与 encoded camera 相减出相机相对坐标——
   * 全程小量级运算，消除「世界坐标 ~1.0 的 f32 ULP(1.0)≈0.76m 网格」对
   * 亚米级图元的灾难性量化（小尺度 Model/米级小图元 @ ECEF 归一化世界）。
   * 与 origin（flag=1，顶点即中心相对偏移）互斥；缺省 false = 旧路径逐位兼容。
   */
  transSplit?: boolean;
  /**
   * 地表图元深度偏置（缺省 false）：为 true 时顶点着色器把裁剪空间深度朝相机
   * 方向挪「几个深度量化步长」（见 src/scene/groundDepthBias.ts），**不做任何
   * 几何位移**——屏幕位置一个像素不动，但与同处地表的影像 / 地形壳做深度测试
   * （`depthCompare: 'less'`）时一定赢，贴着地表画的线 / 面不再被吃掉或闪烁。
   *
   * 只给「贴着地表」的图元开：线、面，以及原点在地表附近的模型（`Model` 每次设
   * 矩阵后自行判定并写访问器）；瓦片 / 空中目标不要开——偏置会让图元压过近处约
   * 0.6 m、远处 K 个深度刻度（随距离平方增长）视深度内的近处遮挡关系。开关经模型
   * UBO 的闲置槽 `originLo.w`（`data[39]`，此前恒 0）传给
   * GBuffer / Transparent / Pick 三个着色器，不改变 UBO 布局；阴影管线共用同一份
   * 模型 UBO，但不施加偏置。
   */
  groundDepthBias?: boolean;
  /**
   * 压顶混合（缺省 false；`translucent` 图元专用，初值也可事后改字段 {@link Primitive.blendOnTop}）：
   * 为 true 时该半透明图元**不进 WBOIT 加权平均**，TransparentPass 在半透明合成之后按普通 alpha
   * 混合（src-alpha / one-minus-src-alpha）把它画在全部 WBOIT 层之上；深度仍按 G-Buffer 只读测试
   * （`alwaysPassDepth` 时恒过），不写深度。
   *
   * 为什么需要：WBOIT（加权混合的顺序无关透明）的合成色 = 各层按 α²·f(z) 加权平均（fs_accum 的
   * accum = c·α·weight，weight 自身已含 α）——同深度的两层各按 α² 占比混色。一条 α = 0.95 的
   * 矢量线压在 α = 0.5 的面填充上只比面高 1.5 m，权重函数在这个深度差上分不出先后，结果 =
   * 22% 填充色 + 78% 线色，线被冲淡成「被填充盖住」（119 页河流线 (52,157,246) → (95,163,212)）。
   * CesiumJS 的半透明通道按距离排序做普通 alpha 混合，没有这个问题。
   *
   * 契约：声明压顶 = 断言「本图元在所有半透明层之上」。几何上比它更近的 WBOIT 图元（不写深度）
   * 压不住它；压顶图元之间按加入顺序混合、不排序。只给确实浮在半透明面之上的矢量线 / 描边开
   * （河流线、分区边界、格网描边）；水下的线、被体积包住的线不要开。不透明图元不受影响。
   */
  blendOnTop?: boolean;
}

/**
 * BoundingSphere - Simple centre + radius sphere in world space, used for
 * frustum culling (see {@link Primitive.boundingSphere} / renderer/Frustum).
 */
export interface BoundingSphere {
  /** World-space centre. */
  center: Cartesian3;
  /** World-space radius (local radius × model scale, inflated 5%). */
  radius: number;
}

/**
 * Primitive - A renderable mesh in the scene.
 * Matches Cesium's Primitive API (simplified).
 */
export class Primitive {
  /** Global 24-bit pick-id allocator (id 0 is reserved for background). */
  private static _nextPickId = 1;

  show: boolean = true;
  /**
   * Draw with depth testing disabled (P2-4 `disableDepthTestDistance`):
   * translucent primitives render through geometry. Read each frame by the
   * TransparentPass pipeline switch (`depthCompare: 'always'`).
   */
  alwaysPassDepth = false;
  /**
   * 压顶混合开关（语义与契约见 `PrimitiveOptions.blendOnTop`）：true = 本半透明图元不进
   * WBOIT 加权平均，TransparentPass 在合成之后按普通 alpha 混合把它画在全部半透明层之上。
   * 逐帧由 TransparentPass.execute 读取（分组）；可写（实体可视化器建图元后按 polyline 声明置位）。
   */
  blendOnTop = false;
  modelMatrix: Matrix4;

  private readonly _pickId: number;

  /** 24-bit GPU pick id (readonly, assigned once at construction). */
  get pickId(): number { return this._pickId; }

  private _context: Context;
  private _vertexBuffer: GPUBuffer;
  /** Optional per-vertex instance id buffer (pick pipeline slot 1); null otherwise. */
  private _instanceIdBuffer: GPUBuffer | null = null;
  private _indexBuffer: GPUBuffer;
  private _indexCount: number;
  private _translucent: boolean;
  private readonly _unlit: boolean;
  /** Screen-space ribbon half width in CSS px (0 = ordinary mesh). */
  private _screenHalfWidthCssPx: number;
  /** CSS→device pixel ratio used to resolve the ribbon half width. */
  private _screenDpr = 1;
  /** Last device-px half width written to the material UBO (write coalescing). */
  private _screenHalfWidthDevicePx = 0;
  /** RTC 几何中心（顶点相对它存储）；null = 顶点即世界坐标（旧路径）。 */
  private readonly _origin: [number, number, number] | null;
  /** 矩阵 RTC（flag=2）：矩阵平移列 hi/lo 拆分 + encoded camera 相对化（见 options 注释）。 */
  private readonly _transSplit: boolean;
  /** 地表图元深度偏置开关的私有字段（见 groundDepthBias 访问器）。 */
  private _groundDepthBias: boolean;

  /**
   * 模型 UBO（192 B）。只在构造函数里创建一次、此后不换（destroy 只释放不重建）——
   * 脏检查的「已上传」快照 `_modelUboUploaded` 与它同生命周期，所以 null 快照 = 换缓冲后
   * 的首次必传，是唯一的失效点。
   */
  private readonly _modelUniformBuffer: GPUBuffer;
  private _materialUniformBuffer: GPUBuffer;
  private _opaquePipeline: GPURenderPipeline | null = null;
  private _opaqueModelBindGroup: GPUBindGroup | null = null;

  // ── PBR 材质（PrimitiveOptions.pbr；null = legacy 图元）──────────────────────
  /** PBR 材质输入（null = legacy）；因子缺省值 = glTF 规范缺省，在 `_updatePbrMaterialUBO` 里补全。 */
  private readonly _pbr: PbrMaterialInput | null;
  /** PBR 材质 UBO（64 B：baseColorFactor / params0 / emissiveFactor / params1）。 */
  private readonly _pbrUniformBuffer: GPUBuffer | null;
  /** PBR 组 2 绑定（PbrMaterial UBO + 4 张贴图），按 BGL 身份缓存。 */
  private _pbrBindGroup: GPUBindGroup | null = null;
  private _pbrBindGroupLayout: GPUBindGroupLayout | null = null;
  /** 缺省贴图占位（1×1 白，rgba8unorm）：PBR 图元恒建（4 B），缺某张辅助贴图时绑它（flags 位跳过采样）。 */
  private _pbrPlaceholderTexture: GPUTexture | null = null;
  /** 切线顶点缓冲（slot 1，float32x4 交错 stride 16），无切线为 null。 */
  private readonly _tangentBuffer: GPUBuffer | null;

  /** 模型 UBO 打包复用缓冲（48 × f32 = 192 B）——每次绘制都要打包，不再逐次分配。 */
  private readonly _modelUboData = new Float32Array(48);
  /** 同一块缓冲的 32 位视图：脏检查按比特模式比对（NaN / −0 也稳定，不会每帧误判成「变了」）。 */
  private readonly _modelUboBits = new Uint32Array(this._modelUboData.buffer);
  /** 法线矩阵打包 scratch（16 × f32，每次整体重写）。 */
  private readonly _normalMatrixScratch = new Float32Array(16);
  /** 上次真正上传的 48 × f32 比特快照；null = 当前 `_modelUniformBuffer` 还没收到过上传。 */
  private _modelUboUploaded: Uint32Array<ArrayBuffer> | null = null;

  // ── P5a 输入版早退快照（见 `_modelInputsChanged`）────────────────────────────
  /** 当前模型矩阵的 16 × f32 位暂存 + 上次打包时的同一份比特快照。 */
  private readonly _modelInMatrixScratch = new Float32Array(16);
  private readonly _modelInMatrixBits = new Uint32Array(this._modelInMatrixScratch.buffer);
  private readonly _modelInMatrixPrev = new Uint32Array(16);
  /** RTC 尾段输入（`_origin` 或矩阵 RTC 的 `exactTranslation`）的 3 × f64 位暂存与快照。 */
  private readonly _modelInTailScratch = new Float64Array(3);
  private readonly _modelInTailBits = new Uint32Array(this._modelInTailScratch.buffer);
  private readonly _modelInTailPrev = new Uint32Array(6);
  /** 上次打包时尾段输入是否为 null（无 RTC 图元 / 矩阵 RTC 无旁车）。 */
  private _modelInTailNull = true;
  /** 上次打包时的地表深度偏置开关。 */
  private _modelInGroundDepthBias = false;

  private _color: Color;
  private _alpha: number;

  /** Local-space bounding sphere from the vertex min/max corners. */
  private readonly _localBoundingSphere: BoundingSphere;
  /** Reused world-space sphere (mutated in place by the getter — no per-frame allocation). */
  private readonly _worldBoundingSphere: BoundingSphere = {
    center: new Cartesian3(0, 0, 0),
    radius: 0,
  };

  // Base-colour texture (1×1 solid color if none supplied)
  private _texture:  GPUTexture;
  private _sampler:  GPUSampler;
  /** true = 仍使用构造时的 1×1 默认纯色纹理；调 setTexture 后置 false。 */
  private _usesDefaultColorTexture = true;

  constructor(context: Context, options: PrimitiveOptions) {
    this._context    = context;
    this._translucent = options.translucent ?? false;
    this._unlit      = options.unlit ?? false;
    // PBR 材质输入（与 legacy 互斥语义：给 pbr 即走 PBR 管线）
    this._pbr        = options.pbr ?? null;
    const bcf = options.pbr?.baseColorFactor;
    this._color      = bcf ? new Color(bcf[0], bcf[1], bcf[2], bcf[3]) : (options.color ?? Color.WHITE);
    this._alpha      = bcf ? bcf[3] : (options.alpha ?? 1.0);
    this._screenHalfWidthCssPx = options.screenSpaceHalfWidthCssPx ?? 0;
    this._origin = options.origin ?? null;
    this._transSplit = options.transSplit ?? false;
    this._groundDepthBias = options.groundDepthBias ?? false;
    this.blendOnTop = options.blendOnTop ?? false;

    // Allocate the 24-bit GPU pick id (0 = background / no hit)
    if (Primitive._nextPickId > 0xFFFFFF) {
      throw new Error('Primitive: 24-bit pick id space exhausted');
    }
    this._pickId = Primitive._nextPickId++;

    const device = context.device;

    // Vertex buffer
    this._vertexBuffer = device.createBuffer({
      label: 'Primitive.VBO',
      size:  options.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, // COPY_SRC: RTC 诊断回读
    });
    // Copy through the view (not .buffer) so subarray() views upload exactly
    // their own range instead of the whole underlying ArrayBuffer.
    context.writeBuffer(this._vertexBuffer, 0, new Float32Array(options.vertices));

    // Optional per-vertex instance id buffer (F12) — bound only by the pick
    // pipeline's second vertex slot; never touched by the G-Buffer path.
    if (options.instanceIds && options.instanceIds.length > 0) {
      this._instanceIdBuffer = device.createBuffer({
        label: 'Primitive.InstanceIdVBO',
        size:  options.instanceIds.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      context.writeBuffer(this._instanceIdBuffer, 0, new Uint32Array(options.instanceIds));
    }

    // Index buffer
    this._indexBuffer = device.createBuffer({
      label: 'Primitive.IBO',
      size:  options.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    context.writeBuffer(this._indexBuffer, 0, new Uint32Array(options.indices));
    this._indexCount = options.indices.length;

    // Model uniform buffer: modelMatrix (64) + normalMatrix (64)
    // + RTC originHi/Lo（2×16）= 192 bytes（旧 shader 只读前 128B，兼容）
    this._modelUniformBuffer = device.createBuffer({
      label: 'Primitive.ModelUBO',
      size:  192,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, // COPY_SRC: RTC 诊断回读
    });

    // Material uniform buffer: baseColor(16) + roughness(4) + metallic(4)
    // + screenHalfWidthPx(4) + pad(4) = 32 bytes
    this._materialUniformBuffer = device.createBuffer({
      label: 'Primitive.MaterialUBO',
      size:  32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // PBR 材质 UBO（64 B 全 vec4，布局 = PBR_MATERIAL_OFFSETS）与缺省贴图占位：只在 PBR 图元上创建。
    if (this._pbr) {
      this._pbrUniformBuffer = device.createBuffer({
        label: 'Primitive.PbrMaterialUBO',
        size:  PBR_MATERIAL_UBO_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._pbrPlaceholderTexture = device.createTexture({
        label:  'Primitive.PbrPlaceholder',
        size:   { width: 1, height: 1 },
        format: 'rgba8unorm',
        usage:  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      device.queue.writeTexture(
        { texture: this._pbrPlaceholderTexture },
        new Uint8Array([255, 255, 255, 255]),
        { bytesPerRow: 4 },
        { width: 1, height: 1 }
      );
    } else {
      this._pbrUniformBuffer = null;
    }

    // 切线顶点缓冲（PBR 图元的顶点槽 1，float32x4）：只给 PBR 图元且给出切线时创建。
    // 长度必须 = 顶点数 × 4（顶点数 = vertices.length / 8）：错长的顶点缓冲会在绘制期触发
    // WebGPU「vertex buffer too small」整条 draw 作废 → 构造期 warn 并忽略（走无切线管线）。
    const tangents = this._pbr ? options.tangents : undefined;
    const expectedTangentFloats = (options.vertices.length / 8) * 4;
    if (tangents && tangents.length > 0 && tangents.length !== expectedTangentFloats) {
      console.warn(
        `Primitive: tangents 长度 ${tangents.length} ≠ 顶点数 × 4（${expectedTangentFloats}），已忽略切线（PBR 图元走无切线管线）`
      );
      this._tangentBuffer = null;
    } else if (tangents && tangents.length > 0) {
      this._tangentBuffer = device.createBuffer({
        label: 'Primitive.TangentVBO',
        size:  tangents.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      context.writeBuffer(this._tangentBuffer, 0, new Float32Array(tangents));
    } else {
      this._tangentBuffer = null;
    }

    // Model matrix
    this.modelMatrix = Matrix4.identity();
    if (options.position) {
      Matrix4.fromTranslation(options.position, this.modelMatrix);
    }
    if (options.scale !== undefined) {
      const s = options.scale;
      this.modelMatrix.values[0]  *= s;
      this.modelMatrix.values[5]  *= s;
      this.modelMatrix.values[10] *= s;
    }

    // 1×1 white texture (placeholder)
    // PBR 图元写白：基色因子（线性值）走 PBR 材质 UBO 的 baseColorFactor，fs_pbr 做
    // `srgbToLinear(baseTexel) × baseColorFactor`——默认纹理若也写 _color 会把因子乘两次
    //（无 baseColor 贴图的 glTF 材质 / 程序化 PBR 球都会偏暗偏饱和）。legacy 图元仍写
    // _color（旧契约：颜色烘进默认纹理，fs_main 直接采样）。
    this._texture = device.createTexture({
      label:  'Primitive.BaseColor',
      size:   { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage:  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const defaultTexel = this._pbr
      ? new Uint8Array([255, 255, 255, 255])
      : new Uint8Array([
          Math.round(this._color.red   * 255),
          Math.round(this._color.green * 255),
          Math.round(this._color.blue  * 255),
          255,
        ]);
    device.queue.writeTexture(
      { texture: this._texture },
      defaultTexel,
      { bytesPerRow: 4 },
      { width: 1, height: 1 }
    );

    this._sampler = context.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });

    this._updateModelUBO();
    this._updateMaterialUBO();
    if (this._pbr) this._updatePbrMaterialUBO();

    this._localBoundingSphere = this._computeBoundingSphere(options.vertices);
  }

  get translucent(): boolean { return this._translucent; }

  /** True when this primitive carries a per-vertex instance id buffer (F12). */
  get hasInstanceIds(): boolean { return this._instanceIdBuffer !== null; }

  /** Per-vertex instance id buffer (pick pipeline vertex slot 1), or null. */
  get instanceIdBuffer(): GPUBuffer | null { return this._instanceIdBuffer; }

  /** True when this primitive draws through the unlit (emissive) pipeline. */
  get unlit(): boolean { return this._unlit; }

  /** True when this primitive draws through the PBR G-Buffer pipeline（`PrimitiveOptions.pbr`）。 */
  get isPbr(): boolean { return this._pbr !== null; }

  /** PBR 图元是否带切线顶点缓冲（决定 PBR 管线变体是否声明顶点槽 1）。 */
  get hasTangents(): boolean { return this._tangentBuffer !== null; }

  /** PBR 图元的双面标志（非 PBR 图元恒 false）。 */
  get doubleSided(): boolean { return this._pbr?.doubleSided === true; }

  /**
   * PBR 图元是否为 alphaMode = MASK（`PrimitiveOptions.pbr.alphaCutoff` 给出；材质与色彩 W3 · R2）。
   * 阴影 depth pass 对这类图元切到 alpha 裁切管线（`ShadowShader.SHADOW_DEPTH_CUTOUT_SHADER`）：
   * 片元 alpha < alphaCutoff 不写深度，投影带孔。legacy 图元（`baseColorFactor.a < 1` 走透明旧路径）
   * 恒 false，行为不变。
   */
  get isAlphaMask(): boolean { return this._pbr !== null && this._pbr.alphaCutoff !== undefined; }

  /**
   * PBR 组 2 绑定（PbrMaterial UBO + 4 张贴图）或 null：首次 `drawPbr` 时按 PBR 管线的组 2 BGL
   * 身份建出（阴影裁切管线按同一身份建，直接复用本绑定）；也可由 `ShadowMap.execute` 经
   * {@link ensurePbrMaterialBindGroup} 按需建出（图元从未进过主视锥时）。null = 非 PBR /
   * 还没建 → 阴影退回普通深度管线。
   */
  get pbrMaterialBindGroup(): GPUBindGroup | null { return this._pbrBindGroup; }

  /** PBR 组 2 绑定所用的 BGL 身份（与 `pbrMaterialBindGroup` 同时产生；null = 尚未建）。 */
  get pbrMaterialBindGroupLayout(): GPUBindGroupLayout | null { return this._pbrBindGroupLayout; }

  /**
   * 取（或按给定 BGL 身份惰性建出）PBR 组 2 绑定：PbrMaterial UBO + 四张辅助贴图（缺省绑
   * 1×1 白占位）。不依赖任何管线对象——`ShadowMap` 的 alpha 裁切深度管线在图元尚未被
   * `drawPbr` 画过（首帧、或被主相机视锥剔除从未入镜）时，用同一份 BGL 身份
   * （`getPbrMaterialBindGroupLayout(device)`）按需建出绑定，再直接 `setBindGroup(2, ...)`。
   *
   * @param layout 组 2 BGL 身份（`pipeline.getBindGroupLayout(2)` / `getPbrMaterialBindGroupLayout`）
   * @returns 已缓存且身份一致时原样返回；否则新建并缓存；非 PBR 图元 / 缺 PBR 资源返回 null
   */
  ensurePbrMaterialBindGroup(layout: GPUBindGroupLayout): GPUBindGroup | null {
    if (!this._pbr || !this._pbrUniformBuffer || !this._pbrPlaceholderTexture) return null;
    if (!this._pbrBindGroup || this._pbrBindGroupLayout !== layout) {
      const binds = PBR_MATERIAL_GROUP2_BINDINGS;
      const placeholder = this._pbrPlaceholderTexture;
      const view = (t: GPUTexture | undefined) => (t ?? placeholder).createView();
      this._pbrBindGroup = this._context.device.createBindGroup({
        label: 'Primitive.PbrMaterialBG',
        layout,
        entries: [
          { binding: binds.materialUbo, resource: { buffer: this._pbrUniformBuffer } },
          { binding: binds.metallicRoughnessTexture, resource: view(this._pbr.metallicRoughnessTexture) },
          { binding: binds.normalTexture, resource: view(this._pbr.normalTexture) },
          { binding: binds.occlusionTexture, resource: view(this._pbr.occlusionTexture) },
          { binding: binds.emissiveTexture, resource: view(this._pbr.emissiveTexture) },
        ],
      });
      this._pbrBindGroupLayout = layout;
    }
    return this._pbrBindGroup;
  }

  /**
   * 地表图元深度偏置开关（语义见 PrimitiveOptions.groundDepthBias）。可写：模型改
   * 位姿后按「原点是否在地表附近」整体切换。值没变时直接返回（不写 UBO），变了才
   * 重传模型 UBO——逐帧调用的模型不会多出下发。
   */
  get groundDepthBias(): boolean { return this._groundDepthBias; }
  set groundDepthBias(value: boolean) {
    if (value === this._groundDepthBias) return;
    this._groundDepthBias = value;
    this._updateModelUBO();
  }

  /**
   * World-space bounding sphere (local vertex sphere transformed by the
   * current modelMatrix), used for frustum culling. The returned object is
   * reused between calls — treat it as read-only and do not store it.
   */
  get boundingSphere(): BoundingSphere {
    const m  = this.modelMatrix.values;
    const lc = this._localBoundingSphere.center;
    const wc = this._worldBoundingSphere.center;

    // Transform the centre (upper-left 3×3 + translation column).
    wc.x = m[0] * lc.x + m[4] * lc.y + m[8]  * lc.z + m[12];
    wc.y = m[1] * lc.x + m[5] * lc.y + m[9]  * lc.z + m[13];
    wc.z = m[2] * lc.x + m[6] * lc.y + m[10] * lc.z + m[14];
    // RTC：局部球在相对中心坐标系里——回世界系要加回几何中心。
    if (this._origin) {
      wc.x += this._origin[0];
      wc.y += this._origin[1];
      wc.z += this._origin[2];
    }

    // Radius scales with the largest basis-column magnitude (uniform scale
    // in this engine, but the max keeps the sphere safe under any scaling).
    const s0 = Math.sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    const s1 = Math.sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
    const s2 = Math.sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
    this._worldBoundingSphere.radius =
      this._localBoundingSphere.radius * Math.max(s0, s1, s2);

    return this._worldBoundingSphere;
  }

  get color(): Color { return this._color; }

  set color(c: Color) {
    this._color = c;
    this._updateMaterialUBO();
    if (this._pbr) this._updatePbrMaterialUBO();
    // 不透明管线（GBufferShader.fs_main）从 baseColorTexture 采样颜色、不读材质 UBO 的
    // baseColor；无贴图图元（如 3DTiles 白模）仍用构造时的 1×1 默认纯色纹理，
    // 故同步刷新该 texel 才能真正改色。透明/unlit 管线读 UBO，不触碰（零额外 GPU 流量）。
    // PBR 图元不刷新：默认纹理恒白，基色因子在 PBR 材质 UBO（上面已重传），否则会被乘两次。
    if (!this._translucent && !this._pbr && this._usesDefaultColorTexture) {
      const clampByte = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));
      const texel: Uint8Array<ArrayBuffer> = new Uint8Array([
        clampByte(c.red),
        clampByte(c.green),
        clampByte(c.blue),
        255,
      ]);
      this._context.device.queue.writeTexture(
        { texture: this._texture },
        texel,
        { bytesPerRow: 4 },
        { width: 1, height: 1 }
      );
    }
  }

  set alpha(a: number) {
    this._alpha = a;
    this._updateMaterialUBO();
    if (this._pbr) this._updatePbrMaterialUBO();
  }

  /**
   * Update the CSS→device pixel ratio used to resolve the screen-space
   * ribbon half width (canvas resize / display moves). No-op for ordinary
   * meshes and when the resolved device-pixel width is unchanged.
   */
  setScreenSpaceDpr(dpr: number): void {
    if (!Number.isFinite(dpr) || dpr <= 0) return;
    const device = this._screenHalfWidthCssPx * dpr;
    if (this._screenHalfWidthCssPx > 0 && device === this._screenHalfWidthDevicePx) return;
    this._screenDpr = dpr;
    this._updateMaterialUBO();
  }

  /**
   * Upload an earth texture image.
   */
  setTexture(texture: GPUTexture, sampler?: GPUSampler): void {
    this._texture = texture;
    this._usesDefaultColorTexture = false;
    if (sampler) this._sampler = sampler;
    // Rebuild the bind group immediately so the new texture takes effect
    if (this._opaquePipeline) {
      this.buildOpaqueBindGroup(this._opaquePipeline);
    }
  }

  // ── G-Buffer (opaque) rendering ─────────────────────────────────────────────

  /**
   * Build the per-model bind group for the G-Buffer pass.
   */
  buildOpaqueBindGroup(pipeline: GPURenderPipeline): void {
    this._opaquePipeline = pipeline;
    const device = this._context.device;
    this._opaqueModelBindGroup = device.createBindGroup({
      label:  'Primitive.OpaqueBG',
      layout: pipeline.getBindGroupLayout(1),
      entries: [
        { binding: 0, resource: { buffer: this._modelUniformBuffer } },
        { binding: 1, resource: this._texture.createView() },
        { binding: 2, resource: this._sampler },
      ],
    });
  }

  /**
   * Bind and draw this primitive in the G-Buffer pass.
   * @param pass         - active render pass encoder
   * @param cameraGroup  - bind group 0 (camera uniforms)
   * @param cameraBound  - true = 调用方已在本 pass 当前管线下把 `cameraGroup` 绑到组 0
   *                       （同 layout 下 `setPipeline` 不重置已绑定的组）→ 跳过冗余的
   *                       `setBindGroup(0)`。缺省 false = 历史行为（每次都绑）。
   * @returns 本次调用结束后组 0 是否已绑定：true = 本次画了或调用方已绑；false = 早退
   *          未绘制且调用方也没绑（调用方据此不得假设组 0 已绑）。
   */
  drawOpaque(pass: GPURenderPassEncoder, cameraGroup: GPUBindGroup, cameraBound = false): boolean {
    if (!this.show || this._translucent) return cameraBound;
    if (!this._opaqueModelBindGroup) return cameraBound;

    this._updateModelUBO();

    if (!cameraBound) pass.setBindGroup(0, cameraGroup);
    pass.setBindGroup(1, this._opaqueModelBindGroup);
    pass.setVertexBuffer(0, this._vertexBuffer);
    pass.setIndexBuffer(this._indexBuffer, 'uint32');
    pass.drawIndexed(this._indexCount);
    return true;
  }

  /**
   * Bind and draw this PBR primitive in the G-Buffer pass（材质与色彩 PBR 改造 W1 · T3）。
   * 绑定：组 0 相机 / 组 1 模型 UBO + baseColor 纹理 + 采样器 / 组 2 PbrMaterial UBO +
   * 四张辅助贴图（缺省绑 1×1 白占位，flags 位跳过采样）；顶点槽 1 = 切线（有切线变体）。
   * 组 1 与 opaque 管线共用同一份 BGL 身份（`buildOpaqueBindGroup`），未建时按 PBR 管线兜底。
   */
  drawPbr(pass: GPURenderPassEncoder, cameraGroup: GPUBindGroup, pipeline: GPURenderPipeline): void {
    if (!this.show || this._translucent || !this._pbr) return;
    if (!this._opaqueModelBindGroup) this.buildOpaqueBindGroup(pipeline);

    const layout = pipeline.getBindGroupLayout(2);
    const pbrBindGroup = this.ensurePbrMaterialBindGroup(layout);
    if (!pbrBindGroup) return;

    this._updateModelUBO();

    pass.setBindGroup(0, cameraGroup);
    pass.setBindGroup(1, this._opaqueModelBindGroup!);
    pass.setBindGroup(2, pbrBindGroup);
    pass.setVertexBuffer(0, this._vertexBuffer);
    if (this._tangentBuffer) pass.setVertexBuffer(1, this._tangentBuffer);
    pass.setIndexBuffer(this._indexBuffer, 'uint32');
    pass.drawIndexed(this._indexCount);
  }

  /**
   * A1 CSSM：把本图元绘制进级联深度 pass（depth-only，无颜色目标）。
   * 组 1 复用 `_opaqueModelBindGroup` —— 阴影管线必须以
   * `opaquePipeline.getBindGroupLayout(1)`（同一身份）构建管线，本方法
   * 才能跨管线共用该 bind group（先例 buildUnlitPipeline）。
   *
   * @param pass              - 激活中的级联深度 render pass encoder
   * @param shadowCameraGroup - 该级联的光源 view-proj bind group（组 0）
   */
  drawShadow(pass: GPURenderPassEncoder, shadowCameraGroup: GPUBindGroup): void {
    if (!this.show || this._translucent) return;
    if (!this._opaqueModelBindGroup) return;

    this._updateModelUBO();

    pass.setBindGroup(0, shadowCameraGroup);
    pass.setBindGroup(1, this._opaqueModelBindGroup);
    pass.setVertexBuffer(0, this._vertexBuffer);
    pass.setIndexBuffer(this._indexBuffer, 'uint32');
    pass.drawIndexed(this._indexCount);
  }

  // ── Transparent rendering ──────────────────────────────────────────────────

  private _transparentModelBindGroup: GPUBindGroup | null = null;
  private _cameraBindGroup: GPUBindGroup | null = null;

  buildTransparentBindGroups(
    pipeline: GPURenderPipeline,
    cameraUBO: GPUBuffer,
    cameraBGL: GPUBindGroupLayout
  ): void {
    const device = this._context.device;

    this._cameraBindGroup = device.createBindGroup({
      label:  'Primitive.TranspCameraBG',
      layout: cameraBGL,
      entries: [{ binding: 0, resource: { buffer: cameraUBO } }],
    });

    this._transparentModelBindGroup = device.createBindGroup({
      label:  'Primitive.TranspModelBG',
      layout: pipeline.getBindGroupLayout(1),
      entries: [
        { binding: 0, resource: { buffer: this._modelUniformBuffer } },
        { binding: 1, resource: { buffer: this._materialUniformBuffer } },
      ],
    });
  }

  drawTransparent(pass: GPURenderPassEncoder): void {
    if (!this.show || !this._translucent) return;
    if (!this._transparentModelBindGroup || !this._cameraBindGroup) return;

    this._updateModelUBO();

    pass.setBindGroup(0, this._cameraBindGroup);
    pass.setBindGroup(1, this._transparentModelBindGroup);
    pass.setVertexBuffer(0, this._vertexBuffer);
    pass.setIndexBuffer(this._indexBuffer, 'uint32');
    pass.drawIndexed(this._indexCount);
  }

  /**
   * 每帧动态顶点更新（CPU 平流粒子等动态几何）：把 `data` 的字节原位写入
   * 本 Primitive 的 VBO（`queue.writeBuffer`，buffer 对象不变 → 既有
   * bind group / drawOpaque 路径零改动）。`data` 可为 subarray 视图
   * （只上传视图自身范围，同构造器约定）。越界由 WebGPU 校验抛错。
   * @param data       新顶点数据（8 float/顶点交错布局，同构造器；
   *                   `Float32Array<ArrayBuffer>` —— 非 SAB 视图才可 writeBuffer）
   * @param byteOffset VBO 内字节偏移（默认 0）
   */
  updateVertices(data: Float32Array<ArrayBuffer>, byteOffset = 0): void {
    this._context.writeBuffer(this._vertexBuffer, byteOffset, data);
  }

  destroy(): void {
    this._vertexBuffer.destroy();
    this._instanceIdBuffer?.destroy();
    this._indexBuffer.destroy();
    this._modelUniformBuffer.destroy();
    this._materialUniformBuffer.destroy();
    this._texture.destroy();
    this._pbrUniformBuffer?.destroy();
    this._pbrPlaceholderTexture?.destroy();
    this._tangentBuffer?.destroy();
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * Compute the local-space bounding sphere from vertex positions (interleaved
   * layout: 8 floats per vertex, position at offset 0). Min/max corners give
   * centre + half-diagonal radius; the radius is inflated by 5% to absorb the
   * sphere-vs-AABB corner slack so culling stays conservative.
   */
  private _computeBoundingSphere(vertices: Float32Array): BoundingSphere {
    const stride = 8; // position(3) + normal(3) + uv(2)

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < vertices.length; i += stride) {
      const x = vertices[i];
      const y = vertices[i + 1];
      const z = vertices[i + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }

    if (!Number.isFinite(minX)) {
      // Empty vertex data: degenerate sphere at the origin.
      return { center: new Cartesian3(0, 0, 0), radius: 0 };
    }

    const center = new Cartesian3(
      (minX + maxX) * 0.5,
      (minY + maxY) * 0.5,
      (minZ + maxZ) * 0.5
    );
    const dx = maxX - minX;
    const dy = maxY - minY;
    const dz = maxZ - minZ;
    // 5% margin over the exact half-diagonal (sphere fitting an AABB).
    const radius = 0.5 * Math.sqrt(dx * dx + dy * dy + dz * dz) * 1.05;
    return { center, radius };
  }

  /**
   * 打包模型 UBO（192 B：modelMatrix / normalMatrix / RTC 尾段 / 地表偏置开关），内容变了
   * 才上传。调用点有四个（drawOpaque / drawShadow / drawTransparent / groundDepthBias
   * setter），每帧最多各来一次，而位姿绝大多数帧不变——此前每次都新分配两个数组并无条件
   * writeBuffer（千级瓦片 = 每帧千次 192 B 下发 + 2000 次分配）。
   *
   * P5a 输入版早退：输入（modelMatrix.values、RTC 尾段、_groundDepthBias）与上次打包时
   * 逐位相同就直接返回，省掉整段法线矩阵拷贝 / fround / 48 槽位比对；首帧（尚未上传）必走
   * 打包。输入不同才走原算法，再按**输出数据**的 32 位比特判要不要真的 writeBuffer——
   * 上传的字节与旧算法逐位相同（NaN / −0 稳定）。复用的缓冲可以安全地交给 writeBuffer——
   * GPUQueue.writeBuffer 在调用时就拷走数据（Scene 局部光 UBO 同款先例）。
   */
  private _updateModelUBO(): void {
    if (this._modelUboUploaded !== null && !this._modelInputsChanged()) return;
    const m = this.modelMatrix.values;

    // Compute the normal matrix = transpose(inverse(upper-left 3x3 of model))
    // For uniform-scaled objects, the normal matrix = model matrix (upper-left 3×3).
    const nm = this._normalMatrixScratch;
    nm[0]  = m[0]; nm[1]  = m[1]; nm[2]  = m[2];  nm[3]  = 0;
    nm[4]  = m[4]; nm[5]  = m[5]; nm[6]  = m[6];  nm[7]  = 0;
    nm[8]  = m[8]; nm[9]  = m[9]; nm[10] = m[10]; nm[11] = 0;
    nm[12] = 0;    nm[13] = 0;    nm[14] = 0;      nm[15] = 1;

    // 复用缓冲：尾段（32–39）按分支整体重写——走哪个分支由 readonly 的 _origin / _transSplit
    // 决定，图元生命周期内不变，不会残留上一分支的值；40–47 恒 0、从不写。
    const data = this._modelUboData; // 192 bytes / 4
    data.set(m, 0);
    data.set(nm, 16);
    // RTC 尾段：originHi(xyz, w=flag)/originLo（f64 → fround 拆分）。
    // 非 RTC 图元 flag=0，shader 走旧 worldPos 路径（尾段除 data[39] 外为 0）。
    const o = this._origin;
    if (o) {
      data[32] = Math.fround(o[0]);
      data[33] = Math.fround(o[1]);
      data[34] = Math.fround(o[2]);
      data[35] = 1.0; // RTC flag
      data[36] = o[0] - Math.fround(o[0]);
      data[37] = o[1] - Math.fround(o[1]);
      data[38] = o[2] - Math.fround(o[2]);
    } else if (this._transSplit) {
      // 矩阵 RTC（flag=2）：平移列 f64→hi/lo 拆分入 UBO 尾段（槽位复用）。
      // 线性部分仍在 model.modelMatrix 3×3 里（shader 端 mat3x3 取用）。
      // 优先用矩阵旁车里的 f64 精确平移（eastNorthUpToFixedFrame / fromTranslation
      // 生产，multiply / clone 传播）：lo = t − fround(t)，|lo| ≤ ½ ULP ≈ 0.19 m，
      // hi + lo 与真值差 ~1e-8 m。没有旁车（fromArray / inverse / 外部直接改写
      // values 等）→ 退回 f32 平移列：fround 恒等、lo 恒 0，模型被钉在 0.19–0.38 m
      // 的量化格点上（旧行为，逐位兼容）。
      const exact = this.modelMatrix.exactTranslation;
      const tx = exact ? exact[0] : m[12];
      const ty = exact ? exact[1] : m[13];
      const tz = exact ? exact[2] : m[14];
      const ftx = Math.fround(tx), fty = Math.fround(ty), ftz = Math.fround(tz);
      data[32] = ftx;
      data[33] = fty;
      data[34] = ftz;
      data[35] = 2.0; // 矩阵 RTC flag
      data[36] = tx - ftx;
      data[37] = ty - fty;
      data[38] = tz - ftz;
    }
    // 地表深度偏置开关：占用 RTC 尾段的闲置槽 originLo.w（= data[39]，此前恒 0）。
    // 无 RTC / origin RTC / 矩阵 RTC 三个分支统一在这里写——开关与走哪条裁剪路径
    // 无关，shader 里读 model.originLo.w > 0.5；其余 47 个数逐位不变。
    data[39] = this._groundDepthBias ? 1 : 0;

    // 与上次上传的快照逐位比对（NaN / −0 也稳定）；相同就不重传。
    const bits = this._modelUboBits;
    const uploaded = this._modelUboUploaded;
    if (uploaded) {
      let same = true;
      for (let i = 0; i < 48; i++) {
        if (uploaded[i] !== bits[i]) { same = false; break; }
      }
      if (!same) {
        uploaded.set(bits);
        this._context.writeBuffer(this._modelUniformBuffer, 0, data);
      }
    } else {
      this._modelUboUploaded = new Uint32Array(bits); // 当前缓冲的首次上传
      this._context.writeBuffer(this._modelUniformBuffer, 0, data);
    }
    // 输入快照紧跟打包（含「输入变了但输出比特恰同」而免上传的分支）：下次同输入直接早退。
    this._recordModelInputs();
  }

  /** 打包时取的 RTC 尾段输入：`_origin` 优先，其次矩阵 RTC 的精确平移旁车（可能为 null）。 */
  private _modelTailInput(): ArrayLike<number> | null {
    if (this._origin) return this._origin;
    return this._transSplit ? this.modelMatrix.exactTranslation : null;
  }

  /**
   * P5a：当前输入是否与上次打包时逐位不同。输入全集 = `modelMatrix.values`（16 × f32）、
   * 尾段（`_origin` 或 `exactTranslation` 的 3 × f64 / null）、`_groundDepthBias`；全部按
   * 比特比较（NaN 稳定、+0 与 −0 区分）。相同 ⇒ 打包输出必然逐位相同，可整段跳过。
   */
  private _modelInputsChanged(): boolean {
    this._modelInMatrixScratch.set(this.modelMatrix.values);
    const cur = this._modelInMatrixBits;
    const prev = this._modelInMatrixPrev;
    for (let i = 0; i < 16; i++) {
      if (cur[i] !== prev[i]) return true;
    }
    const tail = this._modelTailInput();
    if (tail === null) {
      if (!this._modelInTailNull) return true;
    } else {
      if (this._modelInTailNull) return true;
      const s = this._modelInTailScratch;
      s[0] = tail[0]; s[1] = tail[1]; s[2] = tail[2];
      const bits = this._modelInTailBits;
      const tailPrev = this._modelInTailPrev;
      for (let i = 0; i < 6; i++) {
        if (bits[i] !== tailPrev[i]) return true;
      }
    }
    return this._groundDepthBias !== this._modelInGroundDepthBias;
  }

  /** 把当前输入记入快照（紧跟在一次真正打包之后调用；与 `_updateModelUBO` 读的输入在调用内不变）。 */
  private _recordModelInputs(): void {
    this._modelInMatrixScratch.set(this.modelMatrix.values);
    this._modelInMatrixPrev.set(this._modelInMatrixBits);
    const tail = this._modelTailInput();
    if (tail === null) {
      this._modelInTailNull = true;
    } else {
      this._modelInTailNull = false;
      const s = this._modelInTailScratch;
      s[0] = tail[0]; s[1] = tail[1]; s[2] = tail[2];
      this._modelInTailPrev.set(this._modelInTailBits);
    }
    this._modelInGroundDepthBias = this._groundDepthBias;
  }

  private _updateMaterialUBO(): void {
    const data = new Float32Array(8); // 32 bytes / 4
    data[0] = this._color.red;
    data[1] = this._color.green;
    data[2] = this._color.blue;
    data[3] = this._alpha;
    data[4] = 0.5; // roughness
    data[5] = 0.0; // metallic
    this._screenHalfWidthDevicePx = this._screenHalfWidthCssPx * this._screenDpr;
    data[6] = this._screenHalfWidthDevicePx; // screenHalfWidthPx (device px)
    this._context.writeBuffer(this._materialUniformBuffer, 0, data);
  }

  /**
   * 打包 PBR 材质 UBO（64 B，布局 = PBR_MATERIAL_OFFSETS / fs_pbr 的 struct PbrMaterial）：
   * baseColorFactor 取 `_color` / `_alpha`（Model 把 glTF baseColorFactor 写进 color / alpha，
   * `primitive.color` / `alpha` 改写照常重传）；因子缺省 = glTF 规范缺省；params1.y = 位标志。
   */
  private _updatePbrMaterialUBO(): void {
    const pbr = this._pbr;
    const buffer = this._pbrUniformBuffer;
    if (!pbr || !buffer) return;
    const o = PBR_MATERIAL_OFFSETS;
    const data = new Float32Array(PBR_MATERIAL_UBO_SIZE / 4); // 16 floats
    data[o.baseColorFactor / 4 + 0] = this._color.red;
    data[o.baseColorFactor / 4 + 1] = this._color.green;
    data[o.baseColorFactor / 4 + 2] = this._color.blue;
    data[o.baseColorFactor / 4 + 3] = this._alpha;
    data[o.params0 / 4 + 0] = pbr.metallicFactor ?? 1;      // glTF 规范缺省 1（≠ legacy 0）
    data[o.params0 / 4 + 1] = pbr.roughnessFactor ?? 1;     // glTF 规范缺省 1（≠ legacy 0.5）
    data[o.params0 / 4 + 2] = pbr.occlusionStrength ?? 1;
    data[o.params0 / 4 + 3] = pbr.normalScale ?? 1;
    const emissive = pbr.emissiveFactor ?? [0, 0, 0];
    data[o.emissiveFactor / 4 + 0] = emissive[0];
    data[o.emissiveFactor / 4 + 1] = emissive[1];
    data[o.emissiveFactor / 4 + 2] = emissive[2];
    data[o.params1 / 4 + 0] = pbr.alphaCutoff ?? 0.5;
    data[o.params1 / 4 + 1] = this._pbrFlags();
    this._context.writeBuffer(buffer, 0, data);
  }

  /** PbrMaterial.params1.y 的位标志：四张贴图的存在位 + alphaMode = MASK 位（见 GBufferShader）。 */
  private _pbrFlags(): number {
    const pbr = this._pbr;
    if (!pbr) return 0;
    let flags = 0;
    if (pbr.metallicRoughnessTexture) flags |= PBR_FLAG_MR_TEXTURE;
    if (pbr.normalTexture) flags |= PBR_FLAG_NORMAL_TEXTURE;
    if (pbr.occlusionTexture) flags |= PBR_FLAG_OCCLUSION_TEXTURE;
    if (pbr.emissiveTexture) flags |= PBR_FLAG_EMISSIVE_TEXTURE;
    if (pbr.alphaCutoff !== undefined) flags |= PBR_FLAG_ALPHA_MASK;
    return flags;
  }
}

/**
 * PrimitiveCollection - A collection of Primitive objects.
 * Matches Cesium's PrimitiveCollection API.
 */
export class PrimitiveCollection {
  private _primitives: Primitive[] = [];
  show: boolean = true;

  add(primitive: Primitive): Primitive {
    this._primitives.push(primitive);
    return primitive;
  }

  remove(primitive: Primitive): boolean {
    const idx = this._primitives.indexOf(primitive);
    if (idx === -1) return false;
    primitive.destroy();
    this._primitives.splice(idx, 1);
    return true;
  }

  contains(primitive: Primitive): boolean {
    return this._primitives.includes(primitive);
  }

  removeAll(): void {
    for (const p of this._primitives) p.destroy();
    this._primitives = [];
  }

  get length(): number { return this._primitives.length; }

  get(index: number): Primitive { return this._primitives[index]; }

  [Symbol.iterator](): Iterator<Primitive> {
    return this._primitives[Symbol.iterator]();
  }

  get opaque(): Primitive[] {
    return this._primitives.filter(p => p.show && !p.translucent);
  }

  get transparent(): Primitive[] {
    return this._primitives.filter(p => p.show && p.translucent);
  }

  /**
   * 集合里是否有会被绘制的 PBR **不透明**图元（`Primitive.isPbr && show && !translucent`）。
   * `Scene.render` 每帧传 `primitives.hasPbr && scene.pbr.enabled` 给 `LightingPass.setPbrActive`
   * （同值早退，零额外重建）；透明 PBR 图元（W2）不计。
   */
  get hasPbr(): boolean {
    return this._primitives.some(p => p.isPbr && p.show && !p.translucent);
  }
}

/**
 * G-Buffer 颜色目标表（材质与色彩 PBR 改造 W1 · T3）。
 * legacy 五条管线（opaque / unlit / globe / terrain×2）前 3 个目标同旧，target 3 / 4
 * （material / emissive，rgba8unorm）`writeMask: 0`——只有 pass 开头清空写 0（⇒ shadingModel
 * 0 = legacy），旧管线零额外带宽；PBR 管线（{@link buildPbrPipelines}）全开写。
 */
const LEGACY_GBUFFER_TARGETS: GPUColorTargetState[] = [
  { format: 'rgba8unorm'  }, // albedo
  { format: 'rgba16float' }, // normal
  { format: 'rgba32float' }, // worldPos
  { format: 'rgba8unorm', writeMask: 0 }, // material（legacy 不写）
  { format: 'rgba8unorm', writeMask: 0 }, // emissive（legacy 不写）
];

/** PBR 管线颜色目标表：5 个目标全写（见 GBUFFER_PBR_SHADER 的 PbrGBufferOutput）。 */
const PBR_GBUFFER_TARGETS: GPUColorTargetState[] = [
  { format: 'rgba8unorm'  }, // albedo（sRGB 编码的线性基色）
  { format: 'rgba16float' }, // normal（扰动后世界法线，w = 1）
  { format: 'rgba32float' }, // worldPos（w = 偏置编码）
  { format: 'rgba8unorm'  }, // material（m, r, ao, id ÷ 255）
  { format: 'rgba8unorm'  }, // emissive（sRGB 编码自发光，A = 0）
];

/**
 * Build a render pipeline for the G-Buffer pass.
 * Shared by all opaque Primitive objects.
 */
export function buildOpaquePipeline(context: Context, depthFormat: GPUTextureFormat): GPURenderPipeline {
  const device = context.device;
  const shader = device.createShaderModule({ code: GBUFFER_SHADER, label: 'GBufferShader' });

  const cameraBGL = device.createBindGroupLayout({
    label: 'GBuffer.BGL0',
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
  });

  const modelBGL = device.createBindGroupLayout({
    label: 'GBuffer.BGL1',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
    ],
  });

  return device.createRenderPipeline({
    label:  'OpaquePipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBGL, modelBGL] }),
    vertex: {
      module:     shader,
      entryPoint: 'vs_main',
      buffers: [{
        arrayStride: 32, // 8 floats × 4 bytes
        attributes: [
          { shaderLocation: 0, offset: 0,  format: 'float32x3' }, // position
          { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
          { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
        ],
      }],
    },
    fragment: {
      module:     shader,
      entryPoint: 'fs_main',
      targets: LEGACY_GBUFFER_TARGETS,
    },
    primitive:    { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' },
  });
}

/**
 * Build the unlit G-Buffer pipeline variant (T3.1) used by emissive effect
 * geometry.  Same vertex layout, same G-Buffer targets and — crucially — the
 * SAME bind group layouts as {@link buildOpaquePipeline}: the layouts are
 * extracted from the opaque pipeline, so per-primitive bind groups built via
 * `Primitive.buildOpaqueBindGroup` stay valid when Scene switches pipelines
 * mid-pass for unlit primitives (WebGPU compares bind group layouts by
 * object identity).
 *
 * @param context        - renderer context
 * @param depthFormat    - depth format of the G-Buffer ('depth32float')
 * @param opaquePipeline - the pipeline built by {@link buildOpaquePipeline}
 */
export function buildUnlitPipeline(
  context: Context,
  depthFormat: GPUTextureFormat,
  opaquePipeline: GPURenderPipeline
): GPURenderPipeline {
  const device = context.device;
  // Same shader module as the lit path; only the fragment entry differs
  // (WGSL has no preprocessor, so the variant is a second entry point).
  const shader = device.createShaderModule({ code: GBUFFER_SHADER, label: 'GBufferShader' });

  // Identity-preserving layout reuse (see doc comment above).
  const cameraBGL = opaquePipeline.getBindGroupLayout(0);
  const modelBGL  = opaquePipeline.getBindGroupLayout(1);

  return device.createRenderPipeline({
    label:  'UnlitPipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBGL, modelBGL] }),
    vertex: {
      module:     shader,
      entryPoint: 'vs_main',
      buffers: [{
        arrayStride: 32, // 8 floats × 4 bytes
        attributes: [
          { shaderLocation: 0, offset: 0,  format: 'float32x3' }, // position
          { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
          { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
        ],
      }],
    },
    fragment: {
      module:     shader,
      entryPoint: GBUFFER_UNLIT_ENTRY_POINT,
      targets: LEGACY_GBUFFER_TARGETS,
    },
    primitive:    { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' },
  });
}

/**
 * Build the globe-surface G-Buffer pipeline variant：影像 / 地形瓦片、底座椭球、
 * 极地填充在 `enableLighting = true` 时走的专用管线。与 {@link buildUnlitPipeline}
 * 同款「身份复用」套路：从 opaquePipeline 提取同一身份的 BGL（WebGPU 按对象
 * 身份比较 bind group layout）——瓦片图元用 opaque 管线建的绑定组对 globe 管线
 * 依然有效（先例 buildUnlitPipeline / ShadowMap）。片段入口 fs_globe 在法线 RT
 * 的 w 通道写地表标记（GLOBE_SURFACE_MARKER），光照 pass 据标记做三处地表特例
 * （与模型同口径走光照循环 / 雾，三处特例：无镜面 + 循环后总系数下限 ≥ 反照率×0.3 + LDR 尾段跳过 Reinhard/gamma，见 LightingShader 地表特例）。
 *
 * @param context        - renderer context
 * @param depthFormat    - depth format of the G-Buffer ('depth32float')
 * @param opaquePipeline - the pipeline built by {@link buildOpaquePipeline}
 */
export function buildGlobePipeline(
  context: Context,
  depthFormat: GPUTextureFormat,
  opaquePipeline: GPURenderPipeline
): GPURenderPipeline {
  const device = context.device;
  const shader = device.createShaderModule({ code: GBUFFER_SHADER, label: 'GBufferShader' });

  // Identity-preserving layout reuse (see doc comment above).
  const cameraBGL = opaquePipeline.getBindGroupLayout(0);
  const modelBGL  = opaquePipeline.getBindGroupLayout(1);

  return device.createRenderPipeline({
    label:  'GlobePipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBGL, modelBGL] }),
    vertex: {
      module:     shader,
      entryPoint: 'vs_main',
      buffers: [{
        arrayStride: 32, // 8 floats × 4 bytes
        attributes: [
          { shaderLocation: 0, offset: 0,  format: 'float32x3' }, // position
          { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
          { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
        ],
      }],
    },
    fragment: {
      module:     shader,
      entryPoint: GBUFFER_GLOBE_ENTRY_POINT,
      targets: LEGACY_GBUFFER_TARGETS,
    },
    primitive:    { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' },
  });
}

/**
 * 地形多纹理披覆管线（CesiumJS `u_dayTexture0..15` 的 WebGPU 等价物）：地形瓦片
 * 图元多绑一个绑定组 2——槽 1..15 的子瓦片纹理 + `DrapeParams` 参数 UBO（槽 0 =
 * 组 1 的 baseColorTexture，组 1 原样复用）。两条变体：
 * - `lit`   ：片段入口 fs_terrain——多纹理采样后的输出与 fs_globe 完全一致
 *             （法线 RT w = 地表标记），光照 pass 的地表特例对地形照常生效；
 * - `unlit` ：片段入口 fs_terrain_unlit——零法线标记，与 fs_unlit 同约定。
 *
 * 布局 `[opaque BGL0, opaque BGL1, drapeBGL]`：前两组按对象身份复用 opaque 管线
 * 的 BGL（WebGPU 按身份比较 BGL），瓦片图元经 `Primitive.buildOpaqueBindGroup`
 * 建的组 1 对两条地形管线依然有效——拾取（走组 1）/ 阴影（不含地球瓦片）零改动。
 * drapeBGL 由两条变体共用（同一对象），Globe 用它建每块地形的组 2。
 * 片元阶段采样纹理合计 16 = 默认上限 `maxSampledTexturesPerShaderStage`。
 *
 * @param context        - renderer context
 * @param depthFormat    - depth format of the G-Buffer ('depth32float')
 * @param opaquePipeline - the pipeline built by {@link buildOpaquePipeline}
 */
export function buildTerrainPipelines(
  context: Context,
  depthFormat: GPUTextureFormat,
  opaquePipeline: GPURenderPipeline
): TerrainPipelines {
  const device = context.device;
  const shader = device.createShaderModule({ code: GBUFFER_SHADER, label: 'GBufferShader' });

  // Identity-preserving layout reuse (see buildUnlitPipeline).
  const cameraBGL = opaquePipeline.getBindGroupLayout(0);
  const modelBGL  = opaquePipeline.getBindGroupLayout(1);

  // 组 2：@binding(0..14) 15 张 texture_2d<f32>（采样器沿用组 1 的），
  // @binding(15) DrapeParams（288 B）。
  const drapeBindGroupLayout = device.createBindGroupLayout({
    label: 'GBuffer.DrapeBGL2',
    entries: [
      ...Array.from({ length: DRAPE_TEXTURE_COUNT }, (_, i) => ({
        binding: i,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {},
      })),
      { binding: DRAPE_TEXTURE_COUNT, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    ],
  });

  const build = (label: string, entryPoint: string): GPURenderPipeline =>
    device.createRenderPipeline({
      label,
      layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBGL, modelBGL, drapeBindGroupLayout] }),
      vertex: {
        module:     shader,
        entryPoint: 'vs_main',
        buffers: [{
          arrayStride: 32, // 8 floats × 4 bytes
          attributes: [
            { shaderLocation: 0, offset: 0,  format: 'float32x3' }, // position
            { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
            { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
          ],
        }],
      },
      fragment: {
        module:     shader,
        entryPoint,
        targets: LEGACY_GBUFFER_TARGETS,
      },
      primitive:    { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' },
    });

  return {
    lit:                 build('TerrainPipeline', GBUFFER_TERRAIN_ENTRY_POINT),
    unlit:               build('TerrainUnlitPipeline', GBUFFER_TERRAIN_UNLIT_ENTRY_POINT),
    drapeBindGroupLayout,
  };
}

/** {@link buildTerrainPipelines} 的产物：两条地形管线 + 共用的组 2 布局。 */
export interface TerrainPipelines {
  /** 有光照变体（fs_terrain，`Globe.enableLighting = true` 时走它）。 */
  lit: GPURenderPipeline;
  /** 无光照变体（fs_terrain_unlit）。 */
  unlit: GPURenderPipeline;
  /** 组 2 布局（15 张纹理 + DrapeParams UBO），两条变体共用同一对象。 */
  drapeBindGroupLayout: GPUBindGroupLayout;
}

/** 同一剔除模式下按「是否声明切线顶点槽 1」分的两条 PBR 管线。 */
export interface PbrCullPair {
  /** 顶点槽 1 = 切线 float32x4（图元 `hasTangents`）。 */
  tangents: GPURenderPipeline;
  /** 不声明顶点槽 1（无切线：法线贴图不可用，TBN 回退别名轴）。 */
  noTangents: GPURenderPipeline;
}

/** {@link buildPbrPipelines} 的产物：单面 / 双面 × 带切线 / 无切线 共四条 + 共用的组 2 布局。 */
export interface PbrPipelines {
  /** 单面（cullMode 'back'）。 */
  singleSided: PbrCullPair;
  /** 双面（cullMode 'none'，fs_pbr 按 front_facing 翻转 N / T）。 */
  doubleSided: PbrCullPair;
  /** 组 2 布局（PbrMaterial UBO + 四张贴图），四条管线共用同一身份（Primitive.drawPbr 按它建绑定组）。 */
  materialBindGroupLayout: GPUBindGroupLayout;
}

/** 顶点槽 0（[position, normal, uv] 8 float）的布局描述，legacy / PBR 管线同款。 */
const GBUFFER_VERTEX_SLOT0: GPUVertexBufferLayout = {
  arrayStride: 32, // 8 floats × 4 bytes
  attributes: [
    { shaderLocation: 0, offset: 0,  format: 'float32x3' }, // position
    { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
    { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
  ],
};

/** 顶点槽 1（切线 xyzw，PBR 管线 `tangents` 变体）。 */
const PBR_TANGENT_SLOT1: GPUVertexBufferLayout = {
  arrayStride: 16, // 4 floats × 4 bytes
  attributes: [{ shaderLocation: 3, offset: 0, format: 'float32x4' }], // tangent (xyz) + handedness (w)
};

/**
 * PbrMaterial 组 2 BGL 的按设备缓存（材质与色彩 W3 · R2）：`buildPbrPipelines` 与
 * `ShadowMap` 的 alpha 裁切深度管线都要用同一份组 2 布局身份（WebGPU 按身份比较 BGL——
 * `Primitive._pbrBindGroup` 由 PBR 管线组 2 布局建出，裁切深度管线必须拿同一布局对象才能
 * 直接 `setBindGroup(2, caster.pbrMaterialBindGroup)`）。缓存键 = `GPUDevice`（WeakMap），
 * 同设备恒返回同一对象；条目（UBO + 4 张贴图，全 FRAGMENT 可见）与
 * {@link PBR_MATERIAL_GROUP2_BINDINGS} 一一对应。
 */
const pbrMaterialBGLByDevice = new WeakMap<GPUDevice, GPUBindGroupLayout>();

/** 取（或首次创建）本设备的 PbrMaterial 组 2 BGL 身份（见 {@link pbrMaterialBGLByDevice}）。 */
export function getPbrMaterialBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  let bgl = pbrMaterialBGLByDevice.get(device);
  if (bgl) return bgl;
  const G2 = PBR_MATERIAL_GROUP2_BINDINGS;
  bgl = device.createBindGroupLayout({
    label: 'GBuffer.PbrMaterialBGL2',
    entries: [
      { binding: G2.materialUbo, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: G2.metallicRoughnessTexture, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: G2.normalTexture, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: G2.occlusionTexture, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: G2.emissiveTexture, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  pbrMaterialBGLByDevice.set(device, bgl);
  return bgl;
}

/**
 * Build the PBR G-Buffer pipelines（材质与色彩 PBR 改造 W1 · T3；入口 vs_pbr / fs_pbr，
 * 模块 {@link GBUFFER_PBR_SHADER}）。四条变体 = 单面（cullMode 'back'）/ 双面（'none'）×
 * 带切线顶点槽 1 / 不带。与 `buildUnlitPipeline` 同款「身份复用」：组 0 / 组 1 取
 * opaquePipeline 的同一 BGL（PBR 图元经 `Scene.addPrimitive` → `buildOpaqueBindGroup` 建的
 * 组 1 绑定对 PBR 管线同样有效，阴影 / 拾取复用它不受影响）；组 2 = PbrMaterial UBO +
 * 四张辅助贴图（{@link PBR_MATERIAL_GROUP2_BINDINGS}），采样器复用组 1。
 * 片元采样纹理 5 张、绑定组 3 个（≤ adapter 上限 16 / 4）。
 *
 * @param context        - renderer context
 * @param depthFormat    - depth format of the G-Buffer ('depth32float')
 * @param opaquePipeline - the pipeline built by `buildOpaquePipeline`
 */
export function buildPbrPipelines(
  context: Context,
  depthFormat: GPUTextureFormat,
  opaquePipeline: GPURenderPipeline
): PbrPipelines {
  const device = context.device;
  const shader = device.createShaderModule({ code: GBUFFER_PBR_SHADER, label: 'GBufferPbrShader' });

  // Identity-preserving layout reuse（见 buildUnlitPipeline）。
  const cameraBGL = opaquePipeline.getBindGroupLayout(0);
  const modelBGL  = opaquePipeline.getBindGroupLayout(1);
  // 组 2 = PbrMaterial UBO + 四张辅助贴图（按设备缓存身份：阴影 alpha 裁切管线 W3 · R2 复用同一布局）。
  const materialBindGroupLayout = getPbrMaterialBindGroupLayout(device);
  const layout = device.createPipelineLayout({ bindGroupLayouts: [cameraBGL, modelBGL, materialBindGroupLayout] });

  const build = (label: string, cullMode: GPUCullMode, withTangents: boolean): GPURenderPipeline =>
    device.createRenderPipeline({
      label,
      layout,
      vertex: {
        module: shader,
        // 顶点入口必须与 VertexState 配套：无切线变体只给槽 0，用不含 @location(3) 的
        // vs_pbr_notangent（WebGPU 校验：入口用到的每个 location 都要在 buffers 里提供，
        // 否则 CreateRenderPipeline 报 "attribute slot 3 ... not present in the VertexState"）。
        entryPoint: withTangents ? GBUFFER_PBR_VERTEX_ENTRY_POINT : GBUFFER_PBR_NO_TANGENT_VERTEX_ENTRY_POINT,
        buffers: withTangents ? [GBUFFER_VERTEX_SLOT0, PBR_TANGENT_SLOT1] : [GBUFFER_VERTEX_SLOT0],
      },
      fragment: {
        module:     shader,
        entryPoint: GBUFFER_PBR_ENTRY_POINT,
        targets:    PBR_GBUFFER_TARGETS,
      },
      primitive:    { topology: 'triangle-list', cullMode },
      depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' },
    });

  return {
    singleSided: {
      tangents:    build('PbrPipeline', 'back', true),
      noTangents:  build('PbrPipelineNoTangents', 'back', false),
    },
    doubleSided: {
      tangents:    build('PbrDoubleSidedPipeline', 'none', true),
      noTangents:  build('PbrDoubleSidedPipelineNoTangents', 'none', false),
    },
    materialBindGroupLayout,
  };
}

/**
 * 图元 → PBR 管线变体的选择（GBufferPass.execute 用）：按双面标志与是否带切线顶点缓冲。
 */
export function selectPbrPipeline(
  pipelines: PbrPipelines,
  doubleSided: boolean,
  hasTangents: boolean
): GPURenderPipeline {
  const pair = doubleSided ? pipelines.doubleSided : pipelines.singleSided;
  return hasTangents ? pair.tangents : pair.noTangents;
}

export default Primitive;
