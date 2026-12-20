import { Context } from '../../renderer/Context';
import { Frustum } from '../../renderer/Frustum';
import { Camera } from '../Camera';
import { GBufferPass } from './GBufferPass';
import { Primitive, PrimitiveCollection } from '../Primitive';
import type { IPass } from './IPass';
import {
  TRANSPARENT_ACCUMULATION_ENTRY_POINT,
  TRANSPARENT_ACCUMULATION_SHADER,
  TRANSPARENT_ACCUMULATION_SHADER_LINEAR,
  TRANSPARENT_BLEND_ENTRY_POINT,
  TRANSPARENT_BLEND_UNLIT_ENTRY_POINT,
  TRANSPARENT_COMPOSITE_SHADER,
  TRANSPARENT_UNLIT_ENTRY_POINT,
} from '../../shaders/TransparentShader';
import {
  CAMERA_UBO_SIZE,
  buildCameraRtcTail,
  createCameraRtcTailScratch,
  writeCameraUniforms,
  type CameraRtcTailScratch,
} from '../../renderer/CameraUniforms';
import type { CameraJitter } from '../../renderer/CameraUniforms';

/**
 * 累积 / 压顶两类管线共用的顶点输入布局：8 float / 顶点（位置 3 + 法线 3 + uv 2），
 * `GeometryPipeline.VERTEX_STRIDE`。屏幕空间 ribbon 的侧向量放在法线槽、`uv.y` = 边号。
 */
const TRANSPARENT_VERTEX_BUFFERS: GPUVertexBufferLayout[] = [{
  arrayStride: 32,
  attributes: [
    { shaderLocation: 0, offset: 0,  format: 'float32x3' }, // position
    { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
    { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
  ],
}];

/**
 * TransparentPass - Weighted Blended Order-Independent Transparency (WBOIT).
 *
 * Two sub-passes, both encapsulated in {@link execute}:
 *  1. Accumulation: transparent objects write weighted colour+alpha into two
 *     render targets (accum + reveal), depth-tested read-only against the
 *     G-Buffer depth.
 *  2. Composite: the accum/reveal textures are blended over the opaque scene.
 *
 * 加一个可选的第三段（2026-12-07，`Primitive.blendOnTop`）：声明「压顶」的半透明图元不进
 * WBOIT 加权平均，在合成之后按普通 alpha 混合画在全部 WBOIT 层之上（见
 * {@link _executeBlendOnTop}）。缺省关——没有压顶图元时三段退化为原来的两段，逐像素不变。
 *
 * lit 半透明图元的光向 = 场景首盏方向光（{@link setLightDirection}，第 3 组 UBO；2026-12-07 前是
 * 着色器里写死的 (0.5, 1.0, 0.3)），与不透明通道同源。
 *
 * No-ops when the scene has no transparent primitives.
 */
export class TransparentPass implements IPass {
  readonly label = 'TransparentPass';

  private _context: Context;
  private _gbufferPass: GBufferPass;
  private _primitives: PrimitiveCollection;
  private _width: number;
  private _height: number;

  private _accumTexture:  GPUTexture | null = null;
  private _revealTexture: GPUTexture | null = null;
  private _accumView:  GPUTextureView | null = null;
  private _revealView: GPUTextureView | null = null;

  private _accumPipeline:     GPURenderPipeline | null = null;
  /** Same layout, depthCompare 'always' — P2-4 穿深可见透明图元。 */
  private _accumPipelineAlways: GPURenderPipeline | null = null;
  /**
   * unlit 累积管线（2026-12-06，F 清单包 A）：`Primitive.unlit === true` 的半透明图元走它们——
   * 片段入口 {@link TRANSPARENT_UNLIT_ENTRY_POINT} 原色输出，与不透明通道的 unlit 契约一致。
   * 此前透明通道对普通网格无条件乘固定光向 (0.5, 1.0, 0.3) 的 Lambert（武汉正俯视系数 0.7255）
   * 且无视 `unlit`：贴地细线 (159, 208, 255) 被画成 (115, 151, 185)，被当成「不出片元」。
   * 四条累积管线（lit / unlit × less / always）共用同一个显式 GPUPipelineLayout 对象，
   * 图元的绑定组对任意一条都有效。lit 两条管线的着色器入口与状态逐项不变（缺省路径零回归）。
   */
  private _accumPipelineUnlit: GPURenderPipeline | null = null;
  private _accumPipelineUnlitAlways: GPURenderPipeline | null = null;
  /**
   * 压顶混合管线（2026-12-07，`Primitive.blendOnTop`）：lit / unlit × less / always 四条，与四条累积
   * 管线共用同一个显式 GPUPipelineLayout（图元绑定组无需重建）、同一个顶点阶段与图元状态；
   * 不同的是片段入口（{@link TRANSPARENT_BLEND_ENTRY_POINT} / {@link TRANSPARENT_BLEND_UNLIT_ENTRY_POINT}，
   * 输出普通 rgba）、目标格式（= 场景颜色输出 `_outputFormat`，随 `setTargetFormat` 重建）与混合状态
   * （普通 src-alpha / one-minus-src-alpha）。深度仍只读测试 G-Buffer，不写。
   */
  private _blendPipeline:           GPURenderPipeline | null = null;
  private _blendPipelineAlways:     GPURenderPipeline | null = null;
  private _blendPipelineUnlit:      GPURenderPipeline | null = null;
  private _blendPipelineUnlitAlways: GPURenderPipeline | null = null;
  private _compositePipeline: GPURenderPipeline | null = null;

  /** 累积 / 压顶管线共用的显式 layout 与着色器模块（`setTargetFormat` 重建压顶管线时复用）。 */
  private _pipelineLayout: GPUPipelineLayout | null = null;
  private _shaderModule: GPUShaderModule | null = null;
  /** 线性输出（HDR）版累积着色器模块（`setOutputLinear(true)` 时按需创建）。 */
  private _shaderModuleLinear: GPUShaderModule | null = null;
  /** 当前输出域：false = 显示域直写（缺省，LDR 旧路径）；true = 线性化输出（HDR）。 */
  private _outputLinear = false;

  /**
   * 场景光（2026-12-07，第 3 组）：16B UBO（vec4：xyz = 场景首盏方向光的传播方向，w = 提供标志）
   * + 它的 BGL / 绑定组。八条管线（累积四条 + 压顶四条）的 layout 都是
   * `[cameraBGL, modelBGL, sceneLightBGL]`；图元的绑定组只占 0 / 1 两组，不受影响。
   * `Scene.render` 每帧用 `lights[0].direction` 调 {@link setLightDirection}（与不透明通道
   * LightingShader 的 lights[0] 同源）；着色器在 w ≤ 0.5 时回退旧的固定光向。
   */
  readonly sceneLightUniformBuffer: GPUBuffer;
  private _sceneLightBGL: GPUBindGroupLayout | null = null;
  private _sceneLightBindGroup: GPUBindGroup | null = null;
  /** 上次写进 UBO 的值（x, y, z, w；f64 原值，同值早退要按原值比，不能比 f32 落盘值）。 */
  private _sceneLightWritten: number[] = [0, 0, 0, 0];
  /** 上传用 f32 视图（同值早退，只在变化时填）。 */
  private _sceneLightUpload = new Float32Array(4);

  private _compositeBindGroup: GPUBindGroup | null = null;
  private _nearestSampler: GPUSampler | null = null;

  // Shared camera UBO (written by Scene before each frame)
  readonly cameraUniformBuffer: GPUBuffer;
  private _cameraBindGroupLayout: GPUBindGroupLayout | null = null;

  private _outputFormat: GPUTextureFormat;
  private _depthFormat: GPUTextureFormat = 'depth32float';

  /** Camera reference (set each frame via updateCamera) for frustum culling. */
  private _camera: Camera | null = null;
  /**
   * 相机 UBO 打包复用缓冲 + 逐 32 位位快照（null = 尚未上传过 → 下一次必写）。打包结果与
   * 上次已上传载荷完全相同 → 跳过 `writeBuffer`（静止相机下每帧省一次 336 B 上传）；
   * 任何字段（含 RTC 尾段 / TAA 抖动 / 视口）变化都上传，字节逐位不变。
   */
  private readonly _cameraUboData: Float32Array<ArrayBuffer> = new Float32Array(CAMERA_UBO_SIZE / 4);
  private readonly _cameraUboBits: Uint32Array<ArrayBuffer> = new Uint32Array(
    this._cameraUboData.buffer, this._cameraUboData.byteOffset, CAMERA_UBO_SIZE / 4);
  private _cameraUboUploaded: Uint32Array<ArrayBuffer> | null = null;
  /** `buildCameraRtcTail` 就地重填壳（本 pass 自持，不与 Scene 共享）。 */
  private readonly _rtcTail: CameraRtcTailScratch = createCameraRtcTailScratch();
  /**
   * TAA 抖动（Scene 每帧下发；null = 未抖动）。与 G-Buffer 同一份抖动：半透明
   * 图元的裁剪坐标必须落在和不透明图元同一个像素网格上，WBOIT 的深度比较才对齐。
   */
  private _jitter: CameraJitter | null = null;
  /** Whether execute() frustum-culls the transparent primitives. */
  private readonly _frustumCullingEnabled: () => boolean;

  constructor(
    context: Context,
    gbufferPass: GBufferPass,
    primitives: PrimitiveCollection,
    width: number,
    height: number,
    outputFormat: GPUTextureFormat,
    frustumCullingEnabled: () => boolean = () => false
  ) {
    this._context      = context;
    this._gbufferPass  = gbufferPass;
    this._primitives   = primitives;
    this._width        = width;
    this._height       = height;
    this._outputFormat = outputFormat;
    this._frustumCullingEnabled = frustumCullingEnabled;

    this.cameraUniformBuffer = context.device.createBuffer({
      label: 'TransparentPass.CameraUBO',
      size:  CAMERA_UBO_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 场景光 UBO（SceneLightUniforms：vec4）。初始全 0 = 未提供 → 着色器回退固定光向。
    this.sceneLightUniformBuffer = context.device.createBuffer({
      label: 'TransparentPass.SceneLightUBO',
      size:  16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._nearestSampler = context.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
  }

  prepare(): void {
    this._createRenderTargets();
    this._createAccumPipeline();
    this._createBlendPipelines();
    this._createCompositePipeline();
  }

  resize(width: number, height: number): void {
    if (width === this._width && height === this._height) return;
    this._width  = width;
    this._height = height;
    this._destroyRenderTargets();
    this._createRenderTargets();
    this._rebuildCompositeBindGroup();
  }

  /**
   * T5 真 HDR：目标格式下发（Scene.render 逐帧调用，构造参 =
   * Scene._sceneColorFormat 单一来源）。格式变更时重建目标 = 场景颜色输出的两条管线：
   * composite（合成）与压顶混合四条（`Primitive.blendOnTop`）；accum/reveal 是内部纹理
   * （rgba16float / r8unorm），accumulation 管线不随场景目标变。同格式幂等早退。
   * rgba16float 为 FP16 可混合格式，WBOIT composite 与压顶混合的 src-alpha 混合都合法。
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._outputFormat) return;
    this._outputFormat = format;
    this._compositePipeline = null;
    this._blendPipeline = null;
    this._blendPipelineAlways = null;
    this._blendPipelineUnlit = null;
    this._blendPipelineUnlitAlways = null;
    this._createBlendPipelines();
    this._createCompositePipeline();
  }

  /**
   * 统一线性 HDR（设计 §2 / T6）：`true` 时累积 / 压顶管线（含 unlit）改用线性输出版本
   * （{@link TRANSPARENT_ACCUMULATION_SHADER_LINEAR}，输出前 `pow(2.2)`）；`false` 回到原文本
   * （显示域直写）。`Scene.render` 每帧下发 `postProcess.enabled && toneMapping !== 'none'`。
   * 值变化才重建管线（同值幂等早退）；layout / BGL / 图元绑定组不变（只换片元着色器模块），
   * 未 prepare 时只记状态（prepare 按 `_outputLinear` 选模块）。
   */
  setOutputLinear(linear: boolean): void {
    if (linear === this._outputLinear) return;
    this._outputLinear = linear;
    if (!this._pipelineLayout) return;
    this._buildAccumPipelines();
    this._createBlendPipelines();
  }

  /**
   * Returns the accumulation render pipeline for use by transparent Primitive objects.
   */
  get accumulationPipeline(): GPURenderPipeline | null {
    return this._accumPipeline;
  }

  get cameraBindGroupLayout(): GPUBindGroupLayout | null {
    return this._cameraBindGroupLayout;
  }

  /**
   * Wire a transparent primitive to this pass: build its per-primitive bind
   * groups against the accumulation pipeline and the shared camera UBO.
   *
   * @returns false when the pass is not prepared yet (no accumulation pipeline).
   */
  attachPrimitive(primitive: Primitive): boolean {
    if (!this._accumPipeline || !this._cameraBindGroupLayout) return false;
    primitive.buildTransparentBindGroups(
      this._accumPipeline,
      this.cameraUniformBuffer,
      this._cameraBindGroupLayout
    );
    return true;
  }

  /**
   * 下发本帧 TAA 抖动（Scene 在相机 UBO 上传后调用；null = 未抖动）。
   * 只影响 {@link updateCamera} 里 `buildCameraRtcTail` 的 viewRotProj 尾段——
   * 与 G-Buffer 的抖动逐位相同（Scene 与这里传的是同一个对象）。
   */
  setCameraJitter(jitter: CameraJitter | null): void {
    this._jitter = jitter;
  }

  /**
   * Update the camera UBO (called once per frame by Scene). The camera
   * reference is also kept for frustum culling in {@link execute}.
   *
   * RTC 尾段（@240 起）必须与 `Scene._uploadCameraUBO()` 写进主相机缓冲的逐位相同：
   * TransparentShader 的世界坐标图元裁剪走相机相对精度路径（viewRotProj ×
   * (worldPos − camHi − camLo)），半透明图元又拿这份裁剪深度去和 G-Buffer 深度
   * （主相机缓冲算的）做 `depthCompare: 'less'`——尾段为 0 时裁剪坐标全 0、半透明
   * 图元整片消失；与 Scene 差一个舍入则贴地图元的深度偏置又变成「噪声对噪声」。
   * accum（less / always）两条管线读同一个缓冲，写一次即可。
   *
   * TAA 抖动：{@link setCameraJitter} 下发的抖动只进 viewRotProj（与 G-Buffer 同一
   * 采样网格）；未下发（null）时逐位同引入前。
   */
  updateCamera(camera: Camera): void {
    this._camera = camera;
    // 复用缓冲（未用槽保持 0，与每次 new 的全零数组逐位一致）与尾段复用壳（只在本函数内消费）。
    const data = this._cameraUboData;
    const rtcTail = buildCameraRtcTail(camera, this._jitter ?? undefined, this._rtcTail);
    // Layout lives in src/renderer/CameraUniforms.ts (single source of truth).
    writeCameraUniforms(data, {
      viewMatrix:           camera.viewMatrix.values,
      projectionMatrix:     camera.projectionMatrix.values,
      viewProjectionMatrix: camera.viewProjectionMatrix.values,
      position:             camera.position,
      viewportWidth:        this._context.drawingBufferWidth,
      viewportHeight:       this._context.drawingBufferHeight,
      near:                 camera.frustum.near,
      far:                  camera.frustum.far,
      viewRotProjMatrix:    rtcTail.viewRotProjMatrix,
      positionHi:           rtcTail.positionHi,
      positionLo:           rtcTail.positionLo,
    });
    // 逐位去重：打包结果与上次已上传载荷的 32 位位完全相同 → 跳过上传
    const bits = this._cameraUboBits;
    const uploaded = this._cameraUboUploaded;
    let dirty = true;
    if (uploaded) {
      dirty = false;
      for (let i = 0; i < bits.length; i++) {
        if (bits[i] !== uploaded[i]) { dirty = true; break; }
      }
    }
    if (!dirty) return;
    this._context.writeBuffer(this.cameraUniformBuffer, 0, data);
    (this._cameraUboUploaded ??= new Uint32Array(bits.length)).set(bits);
  }

  /**
   * 下发场景首盏方向光的传播方向（归一化 ECEF，`DirectionalLight.direction`，指向被照物）——
   * lit 半透明图元的光向 = `-direction`，与不透明通道 LightingShader 的 `lights[0]` 同源
   * （2026-12-07 前是写死的 (0.5, 1.0, 0.3)）。`null` = 未提供（着色器回退固定光向）。
   * 同值早退（不产生 GPU 写入）；非有限分量按未提供处理。
   */
  setLightDirection(direction: readonly [number, number, number] | null): void {
    const w = this._sceneLightWritten;
    if (direction === null || !direction.every(Number.isFinite)) {
      if (w[3] === 0) return;
      w[0] = 0; w[1] = 0; w[2] = 0; w[3] = 0;
    } else {
      const [x, y, z] = direction;
      if (w[3] === 1 && w[0] === x && w[1] === y && w[2] === z) return;
      w[0] = x; w[1] = y; w[2] = z; w[3] = 1;
    }
    const upload = this._sceneLightUpload;
    upload[0] = w[0]; upload[1] = w[1]; upload[2] = w[2]; upload[3] = w[3];
    this._context.writeBuffer(this.sceneLightUniformBuffer, 0, upload);
  }

  /**
   * @inheritdoc IPass
   *
   * Encapsulates the WBOIT sub-passes: accumulation (clears accum/reveal and
   * draws every transparent primitive, reading the G-Buffer depth read-only)
   * followed by composite (blended over `target`, which carries the lit opaque
   * scene).  No-ops when there is nothing transparent to draw or the pass is
   * not prepared yet.
   * (`_time` is unused — WBOIT is stateless per frame; the optional parameter
   * keeps the {@link IPass} signature satisfied.)
   *
   * 2026-12-07 起按 `Primitive.blendOnTop` 分两组：未声明的进 WBOIT（累积 + 合成，与此前逐式
   * 相同）；声明的在合成之后按普通 alpha 混合压顶绘制。只有压顶图元时不开累积 / 合成
   * （合成对全屏做 src-alpha 混合，accum 为空时等价于不动）。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time?: number): void {
    const transparents = this._primitives.transparent;
    if (transparents.length === 0 || !this._accumPipeline) return;

    // Frustum culling (disable via Scene.debugFrustumCulling): skip
    // transparent primitives whose bounding sphere is entirely outside.
    const frustum =
      this._frustumCullingEnabled() && this._camera
        ? Frustum.fromViewProjection(this._camera.viewProjectionMatrix)
        : null;
    const drawn = frustum
      ? transparents.filter((prim) => {
          const bs = prim.boundingSphere;
          return frustum.intersectsSphere(bs.center, bs.radius);
        })
      : transparents;
    if (drawn.length === 0) return;

    // 分组保持 `drawn` 内的相对顺序（两组各自按加入顺序绘制）。
    const oit: Primitive[] = [];
    const onTop: Primitive[] = [];
    for (const prim of drawn) {
      if (prim.blendOnTop) onTop.push(prim);
      else oit.push(prim);
    }
    if (oit.length > 0) {
      this._executeAccumulation(encoder, oit);
      this._executeComposite(encoder, target);
    }
    if (onTop.length > 0) this._executeBlendOnTop(encoder, target, onTop);
  }

  destroy(): void {
    this.cameraUniformBuffer.destroy();
    this.sceneLightUniformBuffer.destroy();
    this._destroyRenderTargets();
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * Accumulation sub-pass: clears accum/reveal targets and draws all
   * transparent primitives, depth-tested read-only against the G-Buffer.
   */
  private _executeAccumulation(
    encoder: GPUCommandEncoder,
    transparents: readonly Primitive[]
  ): void {
    const pass = encoder.beginRenderPass({
      label: 'Transparent Accumulation Pass',
      colorAttachments: [
        {
          view:       this._accumView!,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp:  'clear',
          storeOp: 'store',
        },
        {
          view:       this._revealView!,
          clearValue: { r: 1, g: 0, b: 0, a: 0 }, // r8unorm: only the red channel is used; start at 1.0 (fully visible background)
          loadOp:  'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this._gbufferPass.getDepthView(),
        depthReadOnly: true,
        // depthLoadOp / depthStoreOp must NOT be set when depthReadOnly is true (WebGPU spec)
      },
    });

    // 场景光（第 2 组）整段设一次：四条累积管线同 layout，切换管线不用重设。
    if (this._sceneLightBindGroup) pass.setBindGroup(2, this._sceneLightBindGroup);
    let pipeline: GPURenderPipeline | null = null;
    for (const prim of transparents) {
      // P2-4：alwaysPassDepth 图元走「深度恒过」管线（同布局，bind group 兼容）。
      // 2026-12-06：unlit 图元走 unlit 累积管线（原色输出，同布局 / 同混合状态）。
      const target = this._accumPipelineFor(prim);
      if (!target) continue;
      if (pipeline !== target) {
        pass.setPipeline(target);
        pipeline = target;
      }
      prim.drawTransparent(pass);
    }
    pass.end();
  }

  /**
   * 半透明图元对应的累积管线：`unlit` × `alwaysPassDepth` 四选一。四条管线同布局，
   * 图元的绑定组无需重建。管线未就绪（pass 未 prepare）时返回 null（调用方跳过）。
   */
  private _accumPipelineFor(prim: Primitive): GPURenderPipeline | null {
    if (prim.unlit) {
      return prim.alwaysPassDepth ? this._accumPipelineUnlitAlways : this._accumPipelineUnlit;
    }
    return prim.alwaysPassDepth ? this._accumPipelineAlways : this._accumPipeline;
  }

  /**
   * Composite sub-pass: blends the transparent layer over the opaque output.
   */
  private _executeComposite(encoder: GPUCommandEncoder, outputView: GPUTextureView): void {
    if (!this._compositePipeline || !this._compositeBindGroup) return;

    const pass = encoder.beginRenderPass({
      label: 'Transparent Composite Pass',
      colorAttachments: [{
        view:    outputView,
        loadOp:  'load',   // blend ON TOP of opaque result
        storeOp: 'store',
      }],
    });

    pass.setPipeline(this._compositePipeline);
    pass.setBindGroup(0, this._compositeBindGroup);
    pass.draw(3);
    pass.end();
  }

  /**
   * 压顶混合子段（2026-12-07，`Primitive.blendOnTop`）：在合成之后，把声明压顶的半透明图元按
   * 普通 alpha 混合（src-alpha / one-minus-src-alpha，管线状态）画到 `outputView` 上——这些片元
   * 不进 accum / reveal，所以不受其它半透明层的加权平均影响，以本色压在全部 WBOIT 层之上。
   * 深度与累积段一样只读测试 G-Buffer（`alwaysPassDepth` 走恒过管线），不写深度：压顶图元之间
   * 按加入顺序混合，彼此不做排序；几何上比它们更近的 WBOIT 图元（不写深度）也压不住它们——
   * 所以只给「确实在最上面」的矢量线开（见 Primitive.blendOnTop 的契约）。
   */
  private _executeBlendOnTop(
    encoder: GPUCommandEncoder,
    outputView: GPUTextureView,
    onTop: readonly Primitive[],
  ): void {
    const drawable = onTop.filter((prim) => this._blendPipelineFor(prim) !== null);
    if (drawable.length === 0) return;
    const pass = encoder.beginRenderPass({
      label: 'Transparent Blend-On-Top Pass',
      colorAttachments: [{
        view:    outputView,
        loadOp:  'load',   // blend ON TOP of opaque + WBOIT composite
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this._gbufferPass.getDepthView(),
        depthReadOnly: true,
      },
    });
    if (this._sceneLightBindGroup) pass.setBindGroup(2, this._sceneLightBindGroup);
    let pipeline: GPURenderPipeline | null = null;
    for (const prim of drawable) {
      const target = this._blendPipelineFor(prim)!;
      if (pipeline !== target) {
        pass.setPipeline(target);
        pipeline = target;
      }
      prim.drawTransparent(pass);
    }
    pass.end();
  }

  /**
   * 压顶图元对应的混合管线：`unlit` × `alwaysPassDepth` 四选一（与累积段同款路由）。管线未就绪
   * （pass 未 prepare / 目标格式重建中）时返回 null（调用方跳过）。
   */
  private _blendPipelineFor(prim: Primitive): GPURenderPipeline | null {
    if (prim.unlit) {
      return prim.alwaysPassDepth ? this._blendPipelineUnlitAlways : this._blendPipelineUnlit;
    }
    return prim.alwaysPassDepth ? this._blendPipelineAlways : this._blendPipeline;
  }

  private _createRenderTargets(): void {
    const device = this._context.device;
    const w = this._width, h = this._height;

    this._accumTexture = device.createTexture({
      label:  'Transparent.Accum',
      size:   { width: w, height: h },
      format: 'rgba16float',
      usage:  GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._revealTexture = device.createTexture({
      label:  'Transparent.Reveal',
      size:   { width: w, height: h },
      format: 'r8unorm',
      usage:  GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._accumView  = this._accumTexture.createView();
    this._revealView = this._revealTexture.createView();
  }

  private _destroyRenderTargets(): void {
    this._accumTexture?.destroy();
    this._revealTexture?.destroy();
    this._accumTexture  = null;
    this._revealTexture = null;
    this._accumView  = null;
    this._revealView = null;
  }

  /** 当前输出域对应的累积着色器模块：线性版按需创建（LDR 只建原版）。 */
  private _getAccumShaderModule(): GPUShaderModule {
    if (!this._shaderModule) {
      this._shaderModule = this._context.device.createShaderModule({
        code: TRANSPARENT_ACCUMULATION_SHADER, label: 'TransparentAccumShader',
      });
    }
    if (!this._outputLinear) return this._shaderModule;
    if (!this._shaderModuleLinear) {
      this._shaderModuleLinear = this._context.device.createShaderModule({
        code: TRANSPARENT_ACCUMULATION_SHADER_LINEAR, label: 'TransparentAccumShaderLinear',
      });
    }
    return this._shaderModuleLinear;
  }

  private _createAccumPipeline(): void {
    const device = this._context.device;
    if (!this._pipelineLayout) {
      this._cameraBindGroupLayout = device.createBindGroupLayout({
        label: 'Transparent.BGL0',
        entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
      });

      const modelBGL = device.createBindGroupLayout({
        label: 'Transparent.BGL1',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ],
      });

      // 场景光（第 2 组，只有片段阶段读）：BGL / 绑定组在本 pass 里建一次，所有管线的 layout 都带它；
      // 图元的绑定组只占 0 / 1 两组，不需要重建。
      this._sceneLightBGL = device.createBindGroupLayout({
        label: 'Transparent.BGL2',
        entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
      });
      this._sceneLightBindGroup = device.createBindGroup({
        label:  'Transparent.SceneLightBG',
        layout: this._sceneLightBGL,
        entries: [{ binding: 0, resource: { buffer: this.sceneLightUniformBuffer } }],
      });

      // 四条累积管线（lit / unlit × less / always）共用同一个显式 layout 对象：图元的绑定组按
      // accumulationPipeline 的 BGL 建，对另外三条同样有效（管线切换不重建绑定组）。
      // 压顶混合四条（_createBlendPipelines）也用它。
      this._pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [this._cameraBindGroupLayout, modelBGL, this._sceneLightBGL],
      });
    }
    this._buildAccumPipelines();
  }

  /**
   * 建/重建四条累积管线（lit / unlit × less / always）：复用已建好的 layout，只按当前输出域
   * 选着色器模块（{@link _getAccumShaderModule}）——`setOutputLinear` 切换时调用。
   */
  private _buildAccumPipelines(): void {
    const device = this._context.device;
    const shader = this._getAccumShaderModule();
    const layout = this._pipelineLayout!;

    const descriptor: GPURenderPipelineDescriptor = {
      label:  'TransparentAccumPipeline',
      layout,
      vertex: {
        module:     shader,
        entryPoint: 'vs_main',
        buffers:    TRANSPARENT_VERTEX_BUFFERS,
      },
      fragment: {
        module:     shader,
        entryPoint: TRANSPARENT_ACCUMULATION_ENTRY_POINT,
        targets: [
          // Accum: additive blending
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          },
          // Reveal: multiplicative (product of (1-alpha))
          {
            format: 'r8unorm',
            blend: {
              color: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' },
              alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' },
            },
            writeMask: GPUColorWrite.RED,
          },
        ],
      },
      // Ribbons are single-sided geometry whose screen-space expansion gives
      // view-dependent winding — culling would drop whole lines at grazing
      // or reversed view angles.
      primitive:    { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: this._depthFormat, depthWriteEnabled: false, depthCompare: 'less' },
    };

    this._accumPipeline = device.createRenderPipeline(descriptor);
    this._accumPipelineAlways = device.createRenderPipeline({
      ...descriptor,
      label: 'TransparentAccumPipelineAlways',
      depthStencil: { format: this._depthFormat, depthWriteEnabled: false, depthCompare: 'always' },
    });

    // unlit 两条：与 lit 逐项相同（顶点阶段 / 混合状态 / 深度状态 / 图元状态 / layout），
    // 只有片段入口不同（原色输出）。
    const unlitDescriptor: GPURenderPipelineDescriptor = {
      ...descriptor,
      label: 'TransparentUnlitAccumPipeline',
      fragment: { ...descriptor.fragment!, entryPoint: TRANSPARENT_UNLIT_ENTRY_POINT },
    };
    this._accumPipelineUnlit = device.createRenderPipeline(unlitDescriptor);
    this._accumPipelineUnlitAlways = device.createRenderPipeline({
      ...unlitDescriptor,
      label: 'TransparentUnlitAccumPipelineAlways',
      depthStencil: { format: this._depthFormat, depthWriteEnabled: false, depthCompare: 'always' },
    });
  }

  /**
   * 压顶混合四条管线（lit / unlit × less / always）：顶点阶段 / 图元状态 / 深度状态 / layout 与
   * 四条累积管线逐项相同，只有片段入口、目标格式（= 场景颜色输出）与混合状态不同——普通 alpha
   * 混合（颜色 src-alpha / one-minus-src-alpha，覆盖度 α 累加 one / one-minus-src-alpha），
   * 单目标。依赖 `_createAccumPipeline` 建好的 layout 与当前输出域的着色器模块；目标格式变更时由
   * {@link setTargetFormat}、输出域变更时由 {@link setOutputLinear} 重建。
   */
  private _createBlendPipelines(): void {
    if (!this._pipelineLayout || !this._shaderModule) return;
    const device = this._context.device;
    const blendTarget: GPUColorTargetState = {
      format: this._outputFormat,
      blend: {
        color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      },
    };
    const module = this._getAccumShaderModule();
    const vertex: GPUVertexState = { module, entryPoint: 'vs_main', buffers: TRANSPARENT_VERTEX_BUFFERS };
    const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'none' };
    const less: GPUDepthStencilState = { format: this._depthFormat, depthWriteEnabled: false, depthCompare: 'less' };
    const always: GPUDepthStencilState = { format: this._depthFormat, depthWriteEnabled: false, depthCompare: 'always' };
    this._blendPipeline = device.createRenderPipeline({
      label: 'TransparentBlendPipeline',
      layout: this._pipelineLayout,
      vertex,
      fragment: { module, entryPoint: TRANSPARENT_BLEND_ENTRY_POINT, targets: [blendTarget] },
      primitive,
      depthStencil: less,
    });
    this._blendPipelineAlways = device.createRenderPipeline({
      label: 'TransparentBlendPipelineAlways',
      layout: this._pipelineLayout,
      vertex,
      fragment: { module, entryPoint: TRANSPARENT_BLEND_ENTRY_POINT, targets: [blendTarget] },
      primitive,
      depthStencil: always,
    });
    this._blendPipelineUnlit = device.createRenderPipeline({
      label: 'TransparentUnlitBlendPipeline',
      layout: this._pipelineLayout,
      vertex,
      fragment: { module, entryPoint: TRANSPARENT_BLEND_UNLIT_ENTRY_POINT, targets: [blendTarget] },
      primitive,
      depthStencil: less,
    });
    this._blendPipelineUnlitAlways = device.createRenderPipeline({
      label: 'TransparentUnlitBlendPipelineAlways',
      layout: this._pipelineLayout,
      vertex,
      fragment: { module, entryPoint: TRANSPARENT_BLEND_UNLIT_ENTRY_POINT, targets: [blendTarget] },
      primitive,
      depthStencil: always,
    });
  }

  private _createCompositePipeline(): void {
    const device = this._context.device;
    const shader = device.createShaderModule({ code: TRANSPARENT_COMPOSITE_SHADER, label: 'TransparentCompositeShader' });

    const bgl = device.createBindGroupLayout({
      label: 'Composite.BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
      ],
    });

    this._compositePipeline = device.createRenderPipeline({
      label:  'TransparentCompositePipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex:   { module: shader, entryPoint: 'vs_main' },
      fragment: {
        module:     shader,
        entryPoint: 'fs_composite',
        targets: [{
          format: this._outputFormat,
          blend: {
            // src = transparent colour; dst = opaque scene
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one',       dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    this._rebuildCompositeBindGroup();
  }

  private _rebuildCompositeBindGroup(): void {
    if (!this._compositePipeline || !this._accumView || !this._revealView) return;
    const device = this._context.device;
    this._compositeBindGroup = device.createBindGroup({
      label:  'Composite.BG',
      layout: this._compositePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this._accumView },
        { binding: 1, resource: this._revealView },
        { binding: 2, resource: this._nearestSampler! },
      ],
    });
  }
}

export default TransparentPass;
