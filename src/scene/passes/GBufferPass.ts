import { Cartesian3 } from '../../math/Cartesian3';
import { Context } from '../../renderer/Context';
import { Frustum } from '../../renderer/Frustum';
import { Camera } from '../Camera';
import { Globe } from '../Globe';
import {
  PrimitiveCollection,
  buildPbrPipelines,
  selectPbrPipeline,
  type PbrPipelines,
} from '../Primitive';
import type { IPass } from './IPass';

/**
 * G-Buffer 渲染目标表（材质与色彩 PBR 改造 W1 · T3）：
 *   Attachment 0 – albedo    (rgba8unorm)
 *   Attachment 1 – normal    (rgba16float) world-space normals
 *   Attachment 2 – worldPos  (rgba32float) world-space positions（w = 偏置编码）
 *   Attachment 3 – material  (rgba8unorm) R metallic / G roughness / B ao / A shadingModel÷255
 *   Attachment 4 – emissive  (rgba8unorm) sRGB 编码自发光，A = 0
 *   Depth        – depth32float
 * legacy 五条管线对 3 / 4 `writeMask: 0`（清空 0 ⇒ shadingModel 0 = legacy），PBR 管线全写。
 */
export const GBUFFER_ATTACHMENT_COUNT = 5;

/** G-Buffer 深度格式（_create 与 PBR 管线构建同源；Scene 建 legacy 管线时传同值）。 */
const GBUFFER_DEPTH_FORMAT: GPUTextureFormat = 'depth32float';

export interface GBufferTextures {
  albedo:   GPUTexture;
  normal:   GPUTexture;
  worldPos: GPUTexture;
  /** 材质通道（metallic / roughness / ao / shadingModel），rgba8unorm + COPY_SRC（真机回读验收）。 */
  material: GPUTexture;
  /** 自发光通道（sRGB 编码，A = 0），rgba8unorm + COPY_SRC。 */
  emissive: GPUTexture;
  depth:    GPUTexture;

  albedoView:   GPUTextureView;
  normalView:   GPUTextureView;
  worldPosView: GPUTextureView;
  materialView: GPUTextureView;
  emissiveView: GPUTextureView;
  depthView:    GPUTextureView;
}

/**
 * Scene-provided inputs the G-Buffer pass rasterises into its render targets.
 * Injected via the constructor (OverlayPass-style) — Scene builds the shared
 * pipelines and camera bind group before creating its passes, so they are
 * fully initialised by the time the pass is constructed.
 */
export interface GBufferDrawInputs {
  /** Base sphere + per-tile imagery primitives (drawn first, when shown). */
  globe: Globe;
  /** Additional opaque primitives (pipeline switched per `prim.unlit`). */
  primitives: PrimitiveCollection;
  /** Shared per-frame camera bind group (bind group 0). */
  cameraBindGroup: GPUBindGroup;
  /** Opaque G-Buffer pipeline. */
  opaquePipeline: GPURenderPipeline;
  /** Unlit (emissive) G-Buffer pipeline variant, or null when unused. */
  unlitPipeline: GPURenderPipeline | null;
  /**
   * 地球表面专用 G-Buffer 管线（fs_globe 入口，法线 w 通道写地表标记）。
   * `enableLighting = true`（新默认）时球面（底座 + 瓦片 + 极地填充）走它，
   * 光照 pass 据标记做三处地表特例（无镜面 + 循环后下限 + 跳过 Reinhard/gamma）；`false` 仍走 unlit 管线（原始反照率）。
   */
  globePipeline: GPURenderPipeline;
  /** Whether execute() frustum-culls the opaque primitives (Scene.debugFrustumCulling). */
  frustumCullingEnabled: () => boolean;
}

/**
 * GBufferPass - Manages the G-Buffer render targets for deferred shading and
 * rasterises all opaque geometry into them.
 *
 * G-Buffer layout:
 *   Attachment 0 – albedo    (rgba8unorm)
 *   Attachment 1 – normal    (rgba16float) world-space normals
 *   Attachment 2 – worldPos  (rgba32float) world-space positions
 *   Attachment 3 – material  (rgba8unorm)  metallic / roughness / ao / shadingModel（W1 PBR）
 *   Attachment 4 – emissive  (rgba8unorm)  自发光（W1 PBR）
 *   Depth        – depth32float
 *
 * Implements {@link IPass}: `execute` opens the G-Buffer render pass and draws
 * the globe plus every opaque primitive (switching to the unlit pipeline for
 * emissive geometry, or to a PBR pipeline variant for `prim.isPbr` primitives
 * — built lazily by {@link buildPbrPipelines} the first time one is drawn).
 * Downstream passes consume the targets through
 * {@link getDepthView} / `textures` instead of Scene reaching into internals.
 */
export class GBufferPass implements IPass {
  readonly label = 'GBufferPass';

  private _context: Context;
  private _width: number;
  private _height: number;
  private _inputs: GBufferDrawInputs;
  private _camera: Camera | null = null;
  private _textures: GBufferTextures | null = null;
  private _sampler: GPUSampler | null = null;
  /**
   * PBR 管线四变体 + 组 2 布局（材质与色彩 PBR 改造 W1）：惰性——`prepare()` 见到集合里有
   * PBR 图元才建（`primitives.hasPbr`），无 PBR 图元的页面零成本（不编译 PBR 着色器模块）。
   */
  private _pbrPipelines: PbrPipelines | null = null;
  /**
   * G-Buffer render pass 描述符复用：首次 execute 建好描述符 + 5 个颜色附件（含 clearValue）
   * + 深度附件，之后只把各 `view` 指向当前 textures（resize 重建纹理后自动跟上新视图）。
   * WebGPU 在 beginRenderPass 调用时同步读取描述符字典，复用同一对象与原每次新建等价。
   */
  private _passDescriptor: GPURenderPassDescriptor | null = null;
  private _passColorAttachments: GPURenderPassColorAttachment[] | null = null;
  private _passDepthAttachment: GPURenderPassDepthStencilAttachment | null = null;
  /**
   * 视锥提取缓存：相机 viewProjection 的 16 个 f32 位未变 → 复用上次的 Frustum（静止相机下
   * 省掉每帧 `Frustum.fromViewProjection` 的新 Frustum + Float32Array(24) + 两个数组与
   * 6 平面提取）；矩阵任一位变化即重新提取（行为与每帧重建逐位相同）。
   */
  private _cullFrustum: Frustum | null = null;
  private readonly _cullProbe: Float32Array<ArrayBuffer> = new Float32Array(16);
  private readonly _cullProbeBits: Uint32Array<ArrayBuffer> = new Uint32Array(this._cullProbe.buffer);
  private readonly _cullFrustumBits: Uint32Array<ArrayBuffer> = new Uint32Array(16);

  constructor(context: Context, width: number, height: number, inputs: GBufferDrawInputs) {
    this._context = context;
    this._width   = width;
    this._height  = height;
    this._inputs  = inputs;
  }

  /** Idempotent: G-Buffer targets and the sampler are built on first use; PBR pipelines on first PBR primitive. */
  prepare(): void {
    if (!this._textures) this._create();
    if (!this._sampler) {
      this._sampler = this._context.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
    }
    if (!this._pbrPipelines && this._inputs.primitives.hasPbr) {
      this._pbrPipelines = buildPbrPipelines(this._context, GBUFFER_DEPTH_FORMAT, this._inputs.opaquePipeline);
    }
  }

  get textures(): GBufferTextures {
    if (!this._textures) this._create();
    return this._textures!;
  }

  get sampler(): GPUSampler {
    if (!this._sampler) {
      this._sampler = this._context.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
    }
    return this._sampler!;
  }

  /** Depth view for downstream depth-tested passes (WBOIT accumulation, overlay/effects sampling). */
  getDepthView(): GPUTextureView {
    return this.textures.depthView;
  }

  /** World-position texture for GPU-pick readback (carries COPY_SRC usage). */
  getWorldPosTexture(): GPUTexture {
    return this.textures.worldPos;
  }

  /** Material texture（W1 PBR 材质通道，carries COPY_SRC for real-machine readback）。 */
  getMaterialTexture(): GPUTexture {
    return this.textures.material;
  }

  /** Emissive texture（W1 PBR 自发光通道，carries COPY_SRC for real-machine readback）。 */
  getEmissiveTexture(): GPUTexture {
    return this.textures.emissive;
  }

  /**
   * PBR 材质组 2 的 BGL 身份（材质与色彩 W3 · R2：阴影 alpha 裁切深度管线与
   * `Primitive._pbrBindGroup` 共用同一布局），或 null = 本 pass 尚未建 PBR 管线
   * （惰性：集合里还没有 PBR 图元）。Scene 可在 `prepare()` 后经
   * `shadow.setPbrMaterialBGL(...)` 下发；ShadowMap 自身也会按 caster 惰性取同一身份，不依赖时序。
   */
  getPbrMaterialBGL(): GPUBindGroupLayout | null {
    return this._pbrPipelines?.materialBindGroupLayout ?? null;
  }

  /**
   * Depth texture for the synthetic-sensor channel (F3 SensorCam full-frame
   * metric-depth readback). Carries COPY_SRC; depth/stencil formats only
   * allow full-subresource copies, so the copy must span the whole texture.
   */
  getDepthTexture(): GPUTexture {
    return this.textures.depth;
  }

  /** Resize G-Buffer (e.g., on canvas resize). */
  resize(width: number, height: number): void {
    if (width === this._width && height === this._height) return;
    this._width  = width;
    this._height = height;
    this._destroyTextures();
    this._create();
  }

  /**
   * @inheritdoc IPass
   * Keeps the camera reference for frustum culling in {@link execute}.
   */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /**
   * @inheritdoc IPass
   * `_target` / `_time` are unused — this pass owns its colour attachments;
   * the optional parameters keep the {@link IPass} signature satisfied.
   */
  execute(encoder: GPUCommandEncoder, _target?: GPUTextureView, _time?: number): void {
    const inputs = this._inputs;
    const pass = this._beginRenderPass(encoder);
    pass.setPipeline(inputs.opaquePipeline);

    // Globe surface. While imagery layers are active (surfaceIsQuadtree) the
    // tile quadtree IS the globe surface — the base sphere is skipped so it
    // cannot compete in the depth buffer beneath the tiles (CesiumJS
    // architecture; a drawn base sphere would force lift offsets at every
    // tile seam, which previously showed as polar/level-boundary seam rings).
    // The base sphere still draws for the legacy single-texture / procedural
    // path (no layers), and while tiles stream in the pinned L2 roots cover
    // the planet (TileTextureCache PIN_LEVEL), so nothing flashes through.
    // Not frustum-culled here: the base mesh is a single planet-wide sphere
    // and tile visibility is already decided by the imagery quadtree
    // 水下相机跳过球体（2026-09-30 视觉模型实锤）：四叉树瓦片的弦高
    // 下垂几何会沉到真实地表之下，水下相机的下半球视线把这些公里级
    // 远几何拍成铺满全屏的放射状扫帚纹（米色/绿色条纹），盖在所有水
    // 下效果之下。水下世界语义上不应看到海面处的地表 imagery——跳过
    // 后背景由天空 pass 与海洋/水底效果接管。
    const camUnder = this._camera !== null
      && Cartesian3.magnitude(this._camera.position)
        < Camera.surfaceRadius(this._camera.position);
    if (inputs.globe.show && !camUnder) {
      const gp = inputs.globe.primitive;
      // 地球表面管线选择：enableLighting=true → globe 专用管线（fs_globe 地表
      // 标记，光照 pass 地表分支：N·L + 环境光 + 夜面下限，无镜面/雾/色调映射/
      // gamma）；false → unlit 管线（原始反照率，与旧行为一致）。unlit 为 null
      //（未就绪）时回退 opaque，保持旧回退语义（不崩溃）。
      const globePipeline = inputs.globe.enableLighting
        ? inputs.globePipeline
        : (inputs.unlitPipeline ?? inputs.opaquePipeline);
      pass.setPipeline(globePipeline);
      if (gp && !inputs.globe.surfaceIsQuadtree) {
        gp.drawOpaque(pass, inputs.cameraBindGroup);
      }
      // 第三参 = 调用方当前管线：多纹理披覆的地形条目在 drawTiles 里切到地形管线
      // （fs_terrain / fs_terrain_unlit，按 enableLighting 选变体，与本处选球面管线
      // 的判据一致）画完恢复它，平面影像瓦片 / 极地填充继续走 globePipeline。
      inputs.globe.drawTiles(pass, inputs.cameraBindGroup, globePipeline);
      // Restore the lit pipeline for the primitives loop below (it assumes
      // `currentPipeline` starts at the lit pipeline).
      pass.setPipeline(inputs.opaquePipeline);
    }

    // Frustum culling (disable via Scene.debugFrustumCulling). The frustum is
    // rebuilt from the camera's cached view-projection matrix whenever any bit
    // of it changes; unchanged frames reuse the previous extraction (same planes).
    const frustum = this._resolveCullFrustum(inputs);

    // Other opaque primitives (switch to the unlit pipeline for emissive
    // geometry, or to a PBR pipeline variant for PBR primitives — bind groups
    // are layout-compatible with all of them: group 0/1 share the opaque BGLs)
    const opaquePipeline = inputs.opaquePipeline;
    const unlitPipeline  = inputs.unlitPipeline;
    let currentPipeline  = opaquePipeline;
    for (const prim of inputs.primitives.opaque) {
      if (frustum) {
        const bs = prim.boundingSphere;
        if (!frustum.intersectsSphere(bs.center, bs.radius)) continue;
      }
      if (prim.isPbr) {
        // PBR 管线（材质与色彩 PBR 改造 W1）：prepare() 已按 hasPbr 建好；图元后加时这里兜底
        if (!this._pbrPipelines) {
          this._pbrPipelines = buildPbrPipelines(this._context, GBUFFER_DEPTH_FORMAT, opaquePipeline);
        }
        const wanted = selectPbrPipeline(this._pbrPipelines, prim.doubleSided, prim.hasTangents);
        if (wanted !== currentPipeline) {
          pass.setPipeline(wanted);
          currentPipeline = wanted;
        }
        prim.drawPbr(pass, inputs.cameraBindGroup, wanted);
        continue;
      }
      const wanted = prim.unlit && unlitPipeline ? unlitPipeline : opaquePipeline;
      if (wanted !== currentPipeline) {
        pass.setPipeline(wanted);
        currentPipeline = wanted;
      }
      prim.drawOpaque(pass, inputs.cameraBindGroup);
    }

    pass.end();
  }

  destroy(): void {
    this._destroyTextures();
  }

  // ── Private ────────────────────────────────────────────────────────────────

  private _create(): void {
    const device = this._context.device;
    const w = this._width;
    const h = this._height;

    const makeRT = (format: GPUTextureFormat, label: string, extraUsage: GPUFlagsConstant = 0) => {
      return device.createTexture({
        label,
        size:   { width: w, height: h },
        format,
        usage:  GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | extraUsage,
      });
    };

    const albedo   = makeRT('rgba8unorm',    'GBuffer.Albedo');
    // normal carries COPY_SRC for the synthetic-sensor normal channel (F74
    // SensorCam.exportNormal): full-subresource copyTextureToBuffer readback,
    // same pattern as worldPos/depth below.
    const normal   = makeRT('rgba16float',   'GBuffer.Normal', GPUTextureUsage.COPY_SRC);
    // worldPos carries COPY_SRC so GPU picking can read back 1×1 texels
    // (depth32float cannot: WebGPU only allows full-subresource copies of
    // depth/stencil formats, so a 1×1 depth readback is not possible)
    const worldPos = makeRT('rgba32float',  'GBuffer.WorldPos', GPUTextureUsage.COPY_SRC);
    // W1 PBR 材质通道：R metallic / G roughness / B ao / A shadingModel ÷ 255；COPY_SRC 供真机回读验收
    const material = makeRT('rgba8unorm',   'GBuffer.Material', GPUTextureUsage.COPY_SRC);
    // W1 PBR 自发光通道：sRGB 编码自发光，A = 0；COPY_SRC 供真机回读验收
    const emissive = makeRT('rgba8unorm',   'GBuffer.Emissive', GPUTextureUsage.COPY_SRC);
    // depth carries COPY_SRC for the synthetic-sensor channel (F3 SensorCam):
    // full-subresource copyTextureToBuffer → linearised metric depth per frame.
    const depth    = makeRT('depth32float', 'GBuffer.Depth', GPUTextureUsage.COPY_SRC);

    this._textures = {
      albedo, normal, worldPos, material, emissive, depth,
      albedoView:   albedo.createView(),
      normalView:   normal.createView(),
      worldPosView: worldPos.createView(),
      materialView: material.createView(),
      emissiveView: emissive.createView(),
      depthView:    depth.createView(),
    };
  }

  /** 本帧视锥：viewProjection 任一位变则重提取，未变复用上次结果；关闭裁剪 → null。 */
  private _resolveCullFrustum(inputs: GBufferDrawInputs): Frustum | null {
    if (!inputs.frustumCullingEnabled() || !this._camera) return null;
    const vp = this._camera.viewProjectionMatrix.values;
    this._cullProbe.set(vp);
    let same = this._cullFrustum !== null;
    if (same) {
      for (let i = 0; i < 16; i++) {
        if (this._cullProbeBits[i] !== this._cullFrustumBits[i]) { same = false; break; }
      }
    }
    if (!same) {
      this._cullFrustum = Frustum.fromViewProjection(this._camera.viewProjectionMatrix);
      this._cullFrustumBits.set(this._cullProbeBits);
    }
    return this._cullFrustum;
  }

  /** Build the render pass descriptor for filling the G-Buffer (descriptor / attachments reused across frames). */
  private _beginRenderPass(encoder: GPUCommandEncoder): GPURenderPassEncoder {
    const tex = this.textures;
    let desc = this._passDescriptor;
    if (!desc) {
      this._passColorAttachments = [
        // W1 材质 / 自发光通道清空 (0,0,0,0) ⇒ shadingModel 0 = legacy（legacy 管线 writeMask: 0 不写）
        {
          view: tex.albedoView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp:  'clear',
          storeOp: 'store',
        },
        {
          view: tex.normalView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp:  'clear',
          storeOp: 'store',
        },
        {
          view: tex.worldPosView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp:  'clear',
          storeOp: 'store',
        },
        {
          view: tex.materialView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp:  'clear',
          storeOp: 'store',
        },
        {
          view: tex.emissiveView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp:  'clear',
          storeOp: 'store',
        },
      ];
      this._passDepthAttachment = {
        view:              tex.depthView,
        depthClearValue:   1.0,
        depthLoadOp:       'clear',
        depthStoreOp:      'store',
      };
      desc = this._passDescriptor = {
        label: 'GBuffer Pass',
        colorAttachments: this._passColorAttachments,
        depthStencilAttachment: this._passDepthAttachment,
      };
      return encoder.beginRenderPass(desc);
    }
    // 复用：只更新各附件视图（resize 后 textures 换新，视图必须跟着换）
    const colors = this._passColorAttachments!;
    colors[0].view = tex.albedoView;
    colors[1].view = tex.normalView;
    colors[2].view = tex.worldPosView;
    colors[3].view = tex.materialView;
    colors[4].view = tex.emissiveView;
    this._passDepthAttachment!.view = tex.depthView;
    return encoder.beginRenderPass(desc);
  }

  private _destroyTextures(): void {
    if (!this._textures) return;
    this._textures.albedo.destroy();
    this._textures.normal.destroy();
    this._textures.worldPos.destroy();
    this._textures.material.destroy();
    this._textures.emissive.destroy();
    this._textures.depth.destroy();
    this._textures = null;
  }
}

export default GBufferPass;
