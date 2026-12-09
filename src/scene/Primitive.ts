import { Context } from '../renderer/Context';
import { Matrix4 } from '../math/Matrix4';
import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import {
  DRAPE_TEXTURE_COUNT,
  GBUFFER_SHADER,
  GBUFFER_GLOBE_ENTRY_POINT,
  GBUFFER_TERRAIN_ENTRY_POINT,
  GBUFFER_TERRAIN_UNLIT_ENTRY_POINT,
  GBUFFER_UNLIT_ENTRY_POINT,
} from '../shaders/GBufferShader';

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
   * 压顶混合开关（语义与契约见 {@link PrimitiveOptions.blendOnTop}）：true = 本半透明图元不进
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

  /** 模型 UBO 打包复用缓冲（48 × f32 = 192 B）——每次绘制都要打包，不再逐次分配。 */
  private readonly _modelUboData = new Float32Array(48);
  /** 同一块缓冲的 32 位视图：脏检查按比特模式比对（NaN / −0 也稳定，不会每帧误判成「变了」）。 */
  private readonly _modelUboBits = new Uint32Array(this._modelUboData.buffer);
  /** 法线矩阵打包 scratch（16 × f32，每次整体重写）。 */
  private readonly _normalMatrixScratch = new Float32Array(16);
  /** 上次真正上传的 48 × f32 比特快照；null = 当前 `_modelUniformBuffer` 还没收到过上传。 */
  private _modelUboUploaded: Uint32Array<ArrayBuffer> | null = null;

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
    this._color      = options.color ?? Color.WHITE;
    this._alpha      = options.alpha ?? 1.0;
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
    this._texture = device.createTexture({
      label:  'Primitive.BaseColor',
      size:   { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage:  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const white = new Uint8Array([
      Math.round(this._color.red   * 255),
      Math.round(this._color.green * 255),
      Math.round(this._color.blue  * 255),
      255,
    ]);
    device.queue.writeTexture(
      { texture: this._texture },
      white,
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

    this._localBoundingSphere = this._computeBoundingSphere(options.vertices);
  }

  get translucent(): boolean { return this._translucent; }

  /** True when this primitive carries a per-vertex instance id buffer (F12). */
  get hasInstanceIds(): boolean { return this._instanceIdBuffer !== null; }

  /** Per-vertex instance id buffer (pick pipeline vertex slot 1), or null. */
  get instanceIdBuffer(): GPUBuffer | null { return this._instanceIdBuffer; }

  /** True when this primitive draws through the unlit (emissive) pipeline. */
  get unlit(): boolean { return this._unlit; }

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
    // 不透明管线（GBufferShader.fs_main）从 baseColorTexture 采样颜色、不读材质 UBO 的
    // baseColor；无贴图图元（如 3DTiles 白模）仍用构造时的 1×1 默认纯色纹理，
    // 故同步刷新该 texel 才能真正改色。透明/unlit 管线读 UBO，不触碰（零额外 GPU 流量）。
    if (!this._translucent && this._usesDefaultColorTexture) {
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
   */
  drawOpaque(pass: GPURenderPassEncoder, cameraGroup: GPUBindGroup): void {
    if (!this.show || this._translucent) return;
    if (!this._opaqueModelBindGroup) return;

    this._updateModelUBO();

    pass.setBindGroup(0, cameraGroup);
    pass.setBindGroup(1, this._opaqueModelBindGroup);
    pass.setVertexBuffer(0, this._vertexBuffer);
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
   * 判脏按**输出数据**的 32 位比特：modelMatrix.values、_origin、_transSplit、
   * modelMatrix.exactTranslation、_groundDepthBias 任一输入变了，打包结果必然不同，天然
   * 全覆盖；上传的字节与旧算法逐位相同。复用的缓冲可以安全地交给 writeBuffer——
   * GPUQueue.writeBuffer 在调用时就拷走数据（Scene 局部光 UBO 同款先例）。
   */
  private _updateModelUBO(): void {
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
      if (same) return;
      uploaded.set(bits);
    } else {
      this._modelUboUploaded = new Uint32Array(bits); // 当前缓冲的首次上传
    }
    this._context.writeBuffer(this._modelUniformBuffer, 0, data);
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
}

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
      targets: [
        { format: 'rgba8unorm'  }, // albedo
        { format: 'rgba16float' }, // normal
        { format: 'rgba32float' }, // worldPos
      ],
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
      targets: [
        { format: 'rgba8unorm'  }, // albedo   — base colour written as-is
        { format: 'rgba16float' }, // normal   — zero vector (unlit marker)
        { format: 'rgba32float' }, // worldPos — kept for picking / depth
      ],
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
      targets: [
        { format: 'rgba8unorm'  }, // albedo — 影像纹理原样（显示色数据）
        { format: 'rgba16float' }, // normal — 法线 + w=地表标记
        { format: 'rgba32float' }, // worldPos
      ],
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
        targets: [
          { format: 'rgba8unorm'  }, // albedo   — 多纹理采样的影像（显示色数据）
          { format: 'rgba16float' }, // normal   — 法线 + w = 地表标记 / 零法线
          { format: 'rgba32float' }, // worldPos
        ],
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

export default Primitive;
