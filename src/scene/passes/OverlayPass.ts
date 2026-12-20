import { Context } from '../../renderer/Context';
import { Camera } from '../Camera';
import { GBufferPass } from './GBufferPass';
import type { IPass } from './IPass';
import { Color } from '../../math/Color';
import { EntityCollection } from '../../dataSource/EntityCollection';
import { resolveProperty } from '../../dataSource/CallbackProperty';
import {
  LabelStyle,
  HorizontalOrigin,
  VerticalOrigin,
  billboardScreenOffset,
  depthTestDisabled,
  applyHeightReference,
  normalizePixelOffset,
  type TerrainHeightSampler,
} from '../../dataSource/BillboardStyle';
import { Cartesian3 } from '../../math/Cartesian3';
import type { JulianDate } from '../../math/JulianDate';
import {
  OVERLAY_CAMERA_OFFSETS,
  OVERLAY_CAMERA_UBO_SIZE,
  OVERLAY_SHADER,
  OVERLAY_SHADER_LINEAR,
} from '../../shaders/OverlayShader';

/** Maximum number of billboards (points + labels) drawn per frame. */
const MAX_QUADS = 4096;
/** Floats per vertex: pixelPos(2) + uv(2) + color(4) + depth(1). */
const FLOATS_PER_VERTEX = 9;
const BYTES_PER_VERTEX  = FLOATS_PER_VERTEX * 4;
const VERTICES_PER_QUAD = 6;

/** Baked label font (canvas pixels == screen pixels at devicePixelRatio 1). */
const LABEL_FONT = '600 24px "Microsoft YaHei", "PingFang SC", Arial, sans-serif';
const LABEL_PAD_X = 8;
const LABEL_PAD_Y = 4;
/** Vertical gap between the projected anchor and the label bottom edge (px). */
const LABEL_LIFT_PX = 12;
/** LRU capacity for baked label textures. */
const LABEL_CACHE_LIMIT = 128;
/** Max characters of a billboard URL echoed in warnings / GPU labels. */
const BILLBOARD_URL_LOG_LIMIT = 80;

/**
 * Safe URL summary for warnings and debug labels: strips query/hash (signed
 * tokens stay out of logs), shortens data URIs to their media-type prefix, and
 * caps the length at 80 characters.
 */
function summarizeBillboardUrl(url: string): string {
  if (/^data:/i.test(url)) {
    const comma = url.indexOf(',');
    const prefix = comma >= 0 ? url.slice(0, comma) : url.slice(0, 40);
    const shortPrefix = prefix.length > 40 ? `${prefix.slice(0, 40)}…` : prefix;
    return `${shortPrefix},…(data URI, ${url.length} chars)`;
  }
  const cut = url.search(/[?#]/);
  const base = cut >= 0 ? url.slice(0, cut) : url;
  return base.length > BILLBOARD_URL_LOG_LIMIT
    ? `${base.slice(0, BILLBOARD_URL_LOG_LIMIT - 3)}...`
    : base;
}

/**
 * Frames an evicted label texture stays alive before destroy(), so previous
 * frames' in-flight submits never touch a destroyed texture (a WebGPU
 * uncaptured error invalidates the whole submit → black frame).
 */
const RETIRE_GRACE_FRAMES = 3;
/**
 * Occlusion bias in normalised depth: billboards whose anchor depth is within
 * this margin of the G-Buffer depth are considered ON the surface and drawn.
 * 1e-4 ≈ a few hundred metres of surface offset at globe viewing distances.
 */
const DEPTH_BIAS = 1e-4;
/** 8 向描边偏移单位向量（× outlineWidth 像素）。 */
const OUTLINE_OFFSETS: ReadonlyArray<readonly [number, number]> = [
  [1, 0], [-1, 0], [0, 1], [0, -1],
  [0.7071, 0.7071], [-0.7071, 0.7071], [0.7071, -0.7071], [-0.7071, -0.7071],
];

interface LabelEntry {
  texture: GPUTexture;
  /** Baked size in pixels (== quad size on screen). */
  width: number;
  height: number;
}

/** Image sources accepted by `queue.copyExternalImageToTexture` that expose `width`/`height`. */
export type BillboardImage = ImageBitmap | HTMLCanvasElement | OffscreenCanvas;

/** Loads a billboard image from its URL (`entity.billboard.image`). */
export type BillboardImageLoader = (url: string) => Promise<BillboardImage>;

/** Optional OverlayPass configuration (6th constructor argument). */
export interface OverlayPassOptions {
  /**
   * Override how billboard images are fetched (default: `fetch` → `blob` →
   * `createImageBitmap`). Tests inject a stub so no network / DOM is needed.
   */
  loadBillboardImage?: BillboardImageLoader;
}

/** State of one URL-keyed billboard texture in the overlay cache. */
interface BillboardEntry {
  state: 'loading' | 'ready' | 'failed';
  texture: GPUTexture | null;
  width: number;
  height: number;
}

/** Default billboard image loader: fetch → blob → createImageBitmap. */
async function defaultLoadBillboardImage(url: string): Promise<BillboardImage> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`billboard image request failed with HTTP ${response.status}: ${url}`);
  }
  return createImageBitmap(await response.blob());
}

interface DrawSegment {
  pipeline: GPURenderPipeline;
  bindGroup: GPUBindGroup;
  firstVertex: number;
  vertexCount: number;
}

/**
 * OverlayPass - Screen-space overlay for entity billboards (points, labels).
 *
 * Unlike {@link Primitive}s these visuals keep a constant pixel size on
 * screen, so they cannot live in the G-Buffer.  Every frame
 * {@link updateCamera} projects each entity anchor (world → clip → pixels)
 * on the CPU, culls anchors behind the camera (w <= 0) or off-screen, and
 * appends a camera-facing quad to a dynamic vertex buffer.
 * {@link execute} then draws the quads straight onto the swap-chain (after
 * Lighting, before the Transparent composite) blending over the lit scene.
 *
 * Depth-vs-globe occlusion is resolved in the fragment stage by loading the
 * G-Buffer depth texture (standard projection depth, 0..1) and discarding
 * fragments where the opaque surface is closer than the billboard anchor.
 */
export class OverlayPass implements IPass {
  readonly label = 'OverlayPass';

  private _context: Context;
  private _entities: EntityCollection;
  /** Terrain height sampler for entity HeightReference (P2-4); null = none. */
  private _terrainSampler: TerrainHeightSampler | null = null;
  private _gbufferPass: GBufferPass;
  private _format: GPUTextureFormat;

  /**
   * 场景时钟（W3）：`Scene.clock` 绑定后由 `Scene.render` 每帧经 {@link setTime}
   * 下发；`undefined` = 未绑定 → `resolveProperty` 收到 `undefined`，与引入前逐位一致。
   */
  private _time: JulianDate | undefined = undefined;

  /**
   * 回调：billboard 图片异步加载到位时触发（`Scene` 接到 `scene.requestRender()`，
   * 按需渲染模式下出一帧）。未设置 = 忽略。
   */
  onBillboardLoaded: (() => void) | null = null;

  /** URL → billboard texture cache (lazy fetch; failed URLs stay failed). */
  private _billboards = new Map<string, BillboardEntry>();
  private _loadBillboardImage: BillboardImageLoader = defaultLoadBillboardImage;

  private _width  = 1;
  private _height = 1;

  /**
   * 本帧 TAA 抖动（像素、y 向下；y 同屏幕方向）。Scene 在时域帧经
   * {@link setCameraJitter} 下发；关闭 / 非时域帧 = (0,0)，深度取样与引入前逐位相同。
   */
  private _jitterX = 0;
  private _jitterY = 0;

  private _pipelinePoint: GPURenderPipeline | null = null;
  private _pipelineLabel: GPURenderPipeline | null = null;
  private _cameraBGL: GPUBindGroupLayout | null = null;
  private _textureBGL: GPUBindGroupLayout | null = null;
  /** 输出域：false = 显示域直写（缺省，LDR 旧路径）；true = 线性化输出（HDR，T6）。 */
  private _outputLinear = false;

  private _cameraUBO: GPUBuffer | null = null;
  private _cameraBindGroup: GPUBindGroup | null = null;
  private _vertexBuffer: GPUBuffer | null = null;
  private readonly _vertexCapacity = MAX_QUADS * VERTICES_PER_QUAD * BYTES_PER_VERTEX;

  /** 1×1 white texture bound for point segments (label binding is unused). */
  private _whiteTexture: GPUTexture | null = null;
  private _labelSampler: GPUSampler | null = null;

  /** LRU cache of baked label textures, keyed by unique text. */
  private _labelCache = new Map<string, LabelEntry>();

  /**
   * Label textures evicted from the LRU awaiting destruction, plus the frame
   * (see {@link _frameIndex}) at which they become safe to destroy. A texture
   * evicted this frame may still be referenced by the previous frame's
   * in-flight GPU submit; destroying it immediately raises a WebGPU
   * uncaptured error that invalidates the whole submit (frame goes black).
   */
  private _retiredTextures: { texture: GPUTexture; retireAtFrame: number }[] = [];

  /** Monotonic frame counter driving deferred texture retirement. */
  private _frameIndex = 0;
  /**
   * 相机 UBO 打包复用缓冲 + 逐 32 位位快照（null = 尚未上传过 → 下一次必写）。打包结果与
   * 上次已上传载荷完全相同 → 跳过 `writeBuffer`（静止相机 / 关 TAA 时每帧省一次 96 B 上传）；
   * viewProj / 视口 / 抖动任一变化都上传，字节与每次新建数组的旧写法逐位一致。
   */
  private readonly _cameraUboData: Float32Array<ArrayBuffer> = new Float32Array(OVERLAY_CAMERA_UBO_SIZE >> 2);
  private readonly _cameraUboBits: Uint32Array<ArrayBuffer> = new Uint32Array(
    this._cameraUboData.buffer, this._cameraUboData.byteOffset, OVERLAY_CAMERA_UBO_SIZE >> 2);
  private _cameraUboUploaded: Uint32Array<ArrayBuffer> | null = null;
  private _labelCanvas: HTMLCanvasElement | null = null;

  /** CPU-built quad data for the current frame. */
  private readonly _scratch = new Float32Array(MAX_QUADS * VERTICES_PER_QUAD * FLOATS_PER_VERTEX);
  private _quadCount = 0;
  private _segments: DrawSegment[] = [];

  /** Depth view the bind-group cache was built against (invalidated on resize). */
  private _cachedDepthView: GPUTextureView | null = null;
  private _bindGroupCache = new Map<GPUTexture, GPUBindGroup>();

  constructor(
    context: Context,
    entities: EntityCollection,
    gbufferPass: GBufferPass,
    format: GPUTextureFormat,
    /** Terrain height sampler for entity HeightReference (P2-4); nullable. */
    terrainSampler?: TerrainHeightSampler | null,
    /** Optional overrides (billboard image loader for tests). */
    options?: OverlayPassOptions
  ) {
    this._context     = context;
    this._entities    = entities;
    this._gbufferPass = gbufferPass;
    this._format      = format;
    this._terrainSampler = terrainSampler ?? null;
    if (options?.loadBillboardImage) this._loadBillboardImage = options.loadBillboardImage;
  }

  /**
   * Create all GPU resources (pipelines, buffers, sampler, bind groups).
   * Call once after context.initialize().
   */
  prepare(): void {
    const device = this._context.device;

    this._cameraBGL = device.createBindGroupLayout({
      label: 'Overlay.BGL0',
      // NOTE: VERTEX | FRAGMENT — Chrome validates every entry point in the
      // module against group 0, so a vertex-only visibility fails pipeline
      // validation even though only vs_main statically uses the uniform.
      entries: [{
        binding:    0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer:     { type: 'uniform' },
      }],
    });

    this._textureBGL = device.createBindGroupLayout({
      label: 'Overlay.BGL1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } }, // G-Buffer depth
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },              // label texture
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler:  { type: 'filtering' } },
      ],
    });

    this._buildPipelines();

    this._cameraUBO = device.createBuffer({
      label: 'Overlay.CameraUBO',
      // Must match OverlayCamera in OverlayShader (minBindingSize):
      // viewProj @0 (64 B) + viewport @64 (8 B) + params @80 (16 B：x = depthBias，
      // yz = 本帧 TAA 抖动 jx / jy 像素；zw 保留)。
      size:  OVERLAY_CAMERA_UBO_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // 新缓冲：作废「上次已上传」快照（prepare 可重复调用，新缓冲首帧必须真正写一次）
    this._cameraUboUploaded = null;

    this._cameraBindGroup = device.createBindGroup({
      label:  'Overlay.CameraBG',
      layout: this._cameraBGL,
      entries: [{ binding: 0, resource: { buffer: this._cameraUBO } }],
    });

    this._vertexBuffer = device.createBuffer({
      label: 'Overlay.VBO',
      size:  this._vertexCapacity,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    this._labelSampler = this._context.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this._whiteTexture = device.createTexture({
      label:  'Overlay.White',
      size:   { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage:  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this._whiteTexture },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 },
      { width: 1, height: 1 }
    );
  }

  /**
   * 下发本帧 TAA 抖动（像素、y 向下）。标注画在 TAA resolve 之后、按未抖动投影定位，
   * 而 G-Buffer 深度是抖动渲染的；片元按 `p − j` 双线性取样以取回「内容在 p」的深度。
   * null（TAA 关 / 非时域帧）→ (0,0)：取样坐标逐位回到未抖动位置。
   */
  setCameraJitter(jitter: { x: number; y: number } | null): void {
    this._jitterX = jitter ? jitter.x : 0;
    this._jitterY = jitter ? jitter.y : 0;
  }

  /**
   * 下发本帧场景时间（W3 时间通路）：`Scene.render` 在 pass 更新前把 `scene.clock?.currentTime`
   * 传进来；`null` / `undefined` = 未绑定 → `resolveProperty` 收到 `undefined`（旧契约）。
   */
  setTime(time: JulianDate | null | undefined): void {
    this._time = time ?? undefined;
  }

  /** Number of quads (points / billboards / labels + outline passes) emitted by the last {@link updateCamera}. */
  get quadCount(): number {
    return this._quadCount;
  }

  /**
   * Per-frame CPU stage: upload camera uniforms, project every visible
   * point/label entity to pixel space and fill the dynamic vertex buffer.
   * Must be called once per frame before {@link execute}.
   */
  updateCamera(camera: Camera): void {
    if (!this._cameraUBO || !this._cameraBindGroup || !this._vertexBuffer) return;

    // Retire expired label textures (see RETIRE_GRACE_FRAMES).
    this._frameIndex++;
    if (this._retiredTextures.length > 0) {
      this._retiredTextures = this._retiredTextures.filter((r) => {
        if (r.retireAtFrame <= this._frameIndex) {
          r.texture.destroy();
          return false;
        }
        return true;
      });
    }

    this._width  = this._context.drawingBufferWidth  || 1;
    this._height = this._context.drawingBufferHeight || 1;

    // Mirrors OverlayCamera — offsets single source: OVERLAY_CAMERA_OFFSETS
    // (byte offset >> 2 = index). 复用缓冲：只写固定下标（18 / 19 / 23 槽保持 0），与每次 new 的
    // 全零数组逐位一致。
    const uniform = this._cameraUboData;
    const o = OVERLAY_CAMERA_OFFSETS;
    uniform.set(camera.viewProjectionMatrix.values, o.viewProj >> 2);
    uniform[o.viewport >> 2]       = this._width;
    uniform[(o.viewport >> 2) + 1] = this._height;
    uniform[o.params >> 2]         = DEPTH_BIAS; // params.x
    uniform[(o.params >> 2) + 1]   = this._jitterX; // params.y：TAA 抖动 jx（像素）
    uniform[(o.params >> 2) + 2]   = this._jitterY; // params.z：TAA 抖动 jy（像素）
    // 逐位去重：与上次已上传载荷的 32 位位完全相同 → 跳过上传
    const bits = this._cameraUboBits;
    const uploaded = this._cameraUboUploaded;
    let dirty = true;
    if (uploaded) {
      dirty = false;
      for (let i = 0; i < bits.length; i++) {
        if (bits[i] !== uploaded[i]) { dirty = true; break; }
      }
    }
    if (dirty) {
      this._context.writeBuffer(this._cameraUBO, 0, uniform);
      (this._cameraUboUploaded ??= new Uint32Array(bits.length)).set(bits);
    }

    this._quadCount = 0;
    this._segments.length = 0; // 原地清空（execute 只读本次 updateCamera 产出的段），不再每帧新建数组
    // Contiguous run of point quads sharing one bind group → drawn in one call.
    let pointSegment: DrawSegment | null = null;

    const vp = camera.viewProjectionMatrix.values;

    for (const entity of this._entities.values) {
      // 实体总开关 + availability（W3）：无时钟 / 无区间时 isAvailable 恒真，旧行为不变。
      if (!entity.show || !entity.isAvailable(this._time)) continue;
      // Dynamic position Property (CallbackProperty, ...): sampled per frame,
      // then re-scaled for CLAMP/RELATIVE_TO_GROUND height references (P2-4).
      const raw = resolveProperty(entity.position, this._time);
      if (!raw) continue;
      const p = applyHeightReference(raw, entity.heightReference, this._terrainSampler);

      // Anchor projection: world → clip → pixels (column-major mat4; NDC y
      // flips to top-left-origin screen y).
      const x  = p.x, y = p.y, z = p.z;
      const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
      if (cw <= 1e-6) continue; // behind the camera (w <= 0)
      const sx = (vp[0] * x + vp[4] * y + vp[8]  * z + vp[12]) / cw;
      const sy = (vp[1] * x + vp[5] * y + vp[9]  * z + vp[13]) / cw;
      const sz = (vp[2] * x + vp[6] * y + vp[10] * z + vp[14]) / cw;
      if (sz <= 0 || sz >= 1) continue; // near/far clipped
      const px = (sx * 0.5 + 0.5) * this._width;
      const py = (0.5 - sy * 0.5) * this._height;
      const depth = sz;
      // Camera distance in metres (DDC / disableDepthTestDistance 判定).
      const distanceMetres = Cartesian3.distance(camera.position, p) * 6378137.0;

      const point = entity.point;
      if (
        point &&
        point.pixelSize &&
        point.pixelSize > 0 &&
        (point.distanceDisplayCondition?.isVisible(distanceMetres) ?? true)
      ) {
        const bg = this._getBindGroup(this._whiteTexture!);
        // P2-4 anchors (default CENTER/CENTER → 零偏移，行为不变) +
        // pixelOffset 逐像素偏移叠加 + 深度穿视。
        const { dx, dy } = billboardScreenOffset(
          point.horizontalOrigin ?? HorizontalOrigin.CENTER,
          point.verticalOrigin ?? VerticalOrigin.CENTER,
          point.pixelSize,
          point.pixelSize,
          resolveProperty(point.pixelOffset, this._time)
        );
        const quadDepth = depthTestDisabled(point.disableDepthTestDistance, distanceMetres)
          ? 0 // depth 属性 0 → 场景深度永不可能更近 → 片元永不裁弃
          : depth;
        if (bg && this._appendQuad(px + dx, py + dy, point.pixelSize, point.color ?? Color.WHITE, quadDepth)) {
          if (pointSegment && pointSegment.firstVertex + pointSegment.vertexCount === (this._quadCount - 1) * VERTICES_PER_QUAD) {
            pointSegment.vertexCount += VERTICES_PER_QUAD;
          } else {
            pointSegment = {
              pipeline: this._pipelinePoint!,
              bindGroup: bg,
              firstVertex: (this._quadCount - 1) * VERTICES_PER_QUAD,
              vertexCount: VERTICES_PER_QUAD,
            };
            this._segments.push(pointSegment);
          }
        }
      }

      // Image billboard (W3): drawn with the label texture pipeline; the texture
      // is cached per URL and skipped until its image has loaded.
      const billboard = entity.billboard;
      if (
        billboard &&
        typeof billboard.image === 'string' &&
        billboard.image.length > 0 &&
        billboard.show !== false &&
        this._quadCount < MAX_QUADS &&
        (billboard.distanceDisplayCondition?.isVisible(distanceMetres) ?? true)
      ) {
        const billboardEntry = this._getOrCreateBillboard(billboard.image);
        if (billboardEntry && billboardEntry.state === 'ready' && billboardEntry.texture) {
          const bg = this._getBindGroup(billboardEntry.texture);
          const scale = typeof billboard.scale === 'number' && Number.isFinite(billboard.scale) && billboard.scale > 0
            ? billboard.scale
            : 1;
          const baseWidth = typeof billboard.width === 'number' && Number.isFinite(billboard.width) && billboard.width > 0
            ? billboard.width
            : billboardEntry.width;
          const baseHeight = typeof billboard.height === 'number' && Number.isFinite(billboard.height) && billboard.height > 0
            ? billboard.height
            : billboardEntry.height;
          const quadWidth = baseWidth * scale;
          const quadHeight = baseHeight * scale;
          if (bg && quadWidth > 0 && quadHeight > 0) {
            const { dx, dy } = billboardScreenOffset(
              billboard.horizontalOrigin ?? HorizontalOrigin.CENTER,
              billboard.verticalOrigin ?? VerticalOrigin.CENTER,
              quadWidth,
              quadHeight,
              resolveProperty(billboard.pixelOffset, this._time)
            );
            const quadDepth = depthTestDisabled(billboard.disableDepthTestDistance, distanceMetres)
              ? 0
              : depth;
            if (this._appendSizedQuad(
              px + dx - quadWidth / 2,
              py + dy - quadHeight / 2,
              quadWidth,
              quadHeight,
              billboard.color ?? Color.WHITE,
              quadDepth
            )) {
              this._segments.push({
                pipeline: this._pipelineLabel!,
                bindGroup: bg,
                firstVertex: (this._quadCount - 1) * VERTICES_PER_QUAD,
                vertexCount: VERTICES_PER_QUAD,
              });
            }
          }
        }
      }

      const label = entity.label;
      if (
        label &&
        this._quadCount < MAX_QUADS &&
        (label.distanceDisplayCondition?.isVisible(distanceMetres) ?? true)
      ) {
        const labelText = resolveProperty(label.text, this._time);
        if (!labelText) continue;
        const style = label.style ?? LabelStyle.FILL;
        const entry = this._getOrCreateLabel(labelText, style);
        const bg    = this._getBindGroup(entry.texture);
        if (!bg) continue;

        // P2-4 锚点：显式 origin 时以 (px,py) 为锚做九宫偏移（+
        // pixelOffset）；未指定时保留旧行为（点上方 + LABEL_LIFT_PX），
        // pixelOffset 仍叠加。`[x, y]` 数组写法同样生效（2026-12-07 前被静默忽略：
        // 119 / 122 / 128–131 页的 `pixelOffset: [0, -18]` 之类的偏移此前从未起作用）。
        const pixelOffset = normalizePixelOffset(resolveProperty(label.pixelOffset, this._time));
        const explicit =
          label.horizontalOrigin !== undefined || label.verticalOrigin !== undefined;
        const { dx, dy } = explicit
          ? billboardScreenOffset(
              label.horizontalOrigin ?? HorizontalOrigin.CENTER,
              label.verticalOrigin ?? VerticalOrigin.CENTER,
              entry.width,
              entry.height,
              pixelOffset ?? undefined
            )
          : { dx: pixelOffset?.x ?? 0, dy: -(LABEL_LIFT_PX + entry.height / 2) + (pixelOffset?.y ?? 0) };
        const cx = px + dx;
        const cy = py + dy;
        const quadDepth = depthTestDisabled(label.disableDepthTestDistance, distanceMetres)
          ? 0
          : depth;

        // 描边（OUTLINE / FILL_AND_OUTLINE）：8 向偏移重绘字形剪影。
        const outlineWidth = label.outlineWidth ?? 2;
        const outlineColor = label.outlineColor ?? Color.BLACK;
        if (style !== LabelStyle.FILL && this._quadCount < MAX_QUADS) {
          for (const [ox, oy] of OUTLINE_OFFSETS) {
            if (this._quadCount >= MAX_QUADS) break;
            if (this._appendSizedQuad(
              cx - entry.width / 2 + ox * outlineWidth,
              cy - entry.height / 2 + oy * outlineWidth,
              entry.width,
              entry.height,
              outlineColor,
              quadDepth
            )) {
              this._segments.push({
                pipeline: this._pipelineLabel!,
                bindGroup: bg,
                firstVertex: (this._quadCount - 1) * VERTICES_PER_QUAD,
                vertexCount: VERTICES_PER_QUAD,
              });
            }
          }
        }

        // 填充（FILL / FILL_AND_OUTLINE；纯 OUTLINE 用描边色单次平铺）。
        if (this._quadCount < MAX_QUADS && this._appendSizedQuad(
          cx - entry.width / 2,
          cy - entry.height / 2,
          entry.width,
          entry.height,
          style === LabelStyle.OUTLINE ? outlineColor : label.fillColor ?? Color.WHITE,
          quadDepth
        )) {
          // Each label texture owns its segment (own bind group).
          this._segments.push({
            pipeline: this._pipelineLabel!,
            bindGroup: bg,
            firstVertex: (this._quadCount - 1) * VERTICES_PER_QUAD,
            vertexCount: VERTICES_PER_QUAD,
          });
        }
      }
    }

    if (this._quadCount > 0) {
      const view = this._scratch.subarray(0, this._quadCount * VERTICES_PER_QUAD * FLOATS_PER_VERTEX);
      this._context.writeBuffer(this._vertexBuffer, 0, view);
    }
  }

  /**
   * Draw the overlay onto `colorAttachmentView` (the swap-chain).
   * Uses `loadOp: 'load'` so it blends over the lit opaque scene.
   * (`_time` is unused — overlay billboards are stateless per frame; the
   * optional parameter keeps the {@link IPass} signature satisfied while
   * preserving the two-argument call sites in Scene.render.)
   */
  execute(encoder: GPUCommandEncoder, colorAttachmentView: GPUTextureView, _time?: number): void {
    if (this._quadCount === 0 || !this._cameraBindGroup || !this._vertexBuffer) return;

    const pass = encoder.beginRenderPass({
      label: 'Overlay Pass',
      colorAttachments: [{
        view:    colorAttachmentView,
        loadOp:  'load',
        storeOp: 'store',
      }],
    });

    pass.setVertexBuffer(0, this._vertexBuffer);
    pass.setBindGroup(0, this._cameraBindGroup);

    let currentPipeline: GPURenderPipeline | null = null;
    for (const segment of this._segments) {
      if (segment.pipeline !== currentPipeline) {
        pass.setPipeline(segment.pipeline);
        currentPipeline = segment.pipeline;
      }
      pass.setBindGroup(1, segment.bindGroup);
      pass.draw(segment.vertexCount, 1, segment.firstVertex);
    }

    pass.end();
  }

  /** Handle canvas resize (viewport uniform is refreshed every frame anyway). */
  resize(width: number, height: number): void {
    this._width  = width;
    this._height = height;
  }

  /**
   * T5 真 HDR：目标格式下发（Scene.render 逐帧调用，构造参 =
   * Scene._sceneColorFormat 单一来源）。格式变更时重建两条 billboard 管线
   * （bind group 缓存与目标格式无关，沿用）；prepare() 未跑过时只记录格式
   * （prepare 按 _format 建管线）。同格式幂等早退。
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._format) return;
    this._format = format;
    if (!this._cameraBGL || !this._textureBGL) return;
    this._buildPipelines();
  }

  /**
   * 统一线性 HDR（设计 §2 / T6）：`true` 时两条 billboard 管线改用线性输出版本
   * （{@link OVERLAY_SHADER_LINEAR}：标注色输出前 `pow(2.2)`，写线性场景 RT）；`false` 回到
   * 原文本（显示域直写）。`Scene.render` 每帧下发 `postProcess.enabled && toneMapping !== 'none'`。
   * 与 {@link setTargetFormat} 同款：值变更（且 BGL 已建）才重建管线（同值幂等早退），
   * 绑定组缓存与目标格式无关、沿用；prepare() 前只记录状态。
   */
  setOutputLinear(linear: boolean): void {
    if (linear === this._outputLinear) return;
    this._outputLinear = linear;
    if (!this._cameraBGL || !this._textureBGL) return;
    this._buildPipelines();
  }

  destroy(): void {
    for (const entry of this._labelCache.values()) entry.texture.destroy();
    this._labelCache.clear();
    for (const entry of this._billboards.values()) entry.texture?.destroy();
    this._billboards.clear();
    for (const r of this._retiredTextures) r.texture.destroy();
    this._retiredTextures = [];
    this._bindGroupCache.clear();
    this._vertexBuffer?.destroy();
    this._cameraUBO?.destroy();
    this._whiteTexture?.destroy();
    this._quadCount = 0;
    this._segments  = [];
  }

  // ── Private ─────────────────────────────────────────────────────────────────

  /**
   * 建/重建两条 billboard 管线（prepare 与 setTargetFormat / setOutputLinear 共用；目标格式
   * 取 {@link _format}，着色器文本按 {@link _outputLinear} 选线性版）。要求
   * _cameraBGL/_textureBGL 已就绪（prepare 先建）。
   */
  private _buildPipelines(): void {
    const device = this._context.device;
    if (!this._cameraBGL || !this._textureBGL) return;

    const module = device.createShaderModule({
      code: this._outputLinear ? OVERLAY_SHADER_LINEAR : OVERLAY_SHADER,
      label: this._outputLinear ? 'OverlayShaderLinear' : 'OverlayShader',
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this._cameraBGL, this._textureBGL] });

    const vertexBuffers: GPUVertexBufferLayout[] = [{
      arrayStride: BYTES_PER_VERTEX,
      attributes: [
        { shaderLocation: 0, offset: 0,  format: 'float32x2' }, // pixel position
        { shaderLocation: 1, offset: 8,  format: 'float32x2' }, // uv
        { shaderLocation: 2, offset: 16, format: 'float32x4' }, // tint colour
        { shaderLocation: 3, offset: 32, format: 'float32'   }, // anchor depth (z/w)
      ],
    }];

    const blend: GPUBlendState = {
      color: {
        srcFactor: 'src-alpha',
        dstFactor: 'one-minus-src-alpha',
        operation: 'add',
      },
      alpha: {
        srcFactor: 'one',
        dstFactor: 'one-minus-src-alpha',
        operation: 'add',
      },
    };

    const common = {
      layout,
      vertex:    { module, entryPoint: 'vs_main', buffers: vertexBuffers },
      primitive: { topology: 'triangle-list' as GPUPrimitiveTopology, cullMode: 'none' as GPUCullMode },
    };

    this._pipelinePoint = device.createRenderPipeline({
      ...common,
      label: 'OverlayPointPipeline',
      fragment: {
        module,
        entryPoint: 'fs_point',
        targets: [{ format: this._format, blend }],
      },
    });

    this._pipelineLabel = device.createRenderPipeline({
      ...common,
      label: 'OverlayLabelPipeline',
      fragment: {
        module,
        entryPoint: 'fs_label',
        targets: [{ format: this._format, blend }],
      },
    });
  }

  /**
   * Append one axis-aligned quad centred at pixel (px, py) to the CPU scratch
   * buffer.  Corner order (screen space, y down): TL, BL, BR / TL, BR, TR.
   */
  private _appendQuad(
    px: number, py: number, size: number,
    color: Color, depth: number
  ): boolean {
    if (this._quadCount >= MAX_QUADS) return false;

    const half = size * 0.5;
    const left = px - half, top = py - half;
    if (left > this._width || top > this._height || left + size < 0 || top + size < 0) return false;

    const right  = left + size;
    const bottom = top + size;
    const r = color.red, g = color.green, b = color.blue, a = color.alpha;
    const base = this._quadCount * VERTICES_PER_QUAD * FLOATS_PER_VERTEX;
    const s    = this._scratch;

    //             px            py             u              v
    s[base]      = left;  s[base + 1]  = top;    s[base + 2] = 0; s[base + 3] = 0;
    s[base + 9]  = left;  s[base + 10] = bottom; s[base + 11] = 0; s[base + 12] = 1;
    s[base + 18] = right; s[base + 19] = bottom; s[base + 20] = 1; s[base + 21] = 1;
    s[base + 27] = left;  s[base + 28] = top;    s[base + 29] = 0; s[base + 30] = 0;
    s[base + 36] = right; s[base + 37] = bottom; s[base + 38] = 1; s[base + 39] = 1;
    s[base + 45] = right; s[base + 46] = top;    s[base + 47] = 1; s[base + 48] = 0;

    for (let v = 0; v < VERTICES_PER_QUAD; v++) {
      const o = base + v * FLOATS_PER_VERTEX;
      s[o + 4] = r;
      s[o + 5] = g;
      s[o + 6] = b;
      s[o + 7] = a;
      s[o + 8] = depth;
    }

    this._quadCount++;
    return true;
  }

  /**
   * Append a sized (w×h) quad whose top-left corner is at (left, top).
   * Used for labels, which have non-square baked dimensions.
   */
  private _appendSizedQuad(
    left: number, top: number, width: number, height: number,
    color: Color, depth: number
  ): boolean {
    if (this._quadCount >= MAX_QUADS) return false;
    if (left > this._width || top > this._height || left + width < 0 || top + height < 0) return false;

    const right  = left + width;
    const bottom = top + height;
    const r = color.red, g = color.green, b = color.blue, a = color.alpha;
    const base = this._quadCount * VERTICES_PER_QUAD * FLOATS_PER_VERTEX;
    const s    = this._scratch;

    s[base]      = left;  s[base + 1]  = top;    s[base + 2] = 0; s[base + 3] = 0;
    s[base + 9]  = left;  s[base + 10] = bottom; s[base + 11] = 0; s[base + 12] = 1;
    s[base + 18] = right; s[base + 19] = bottom; s[base + 20] = 1; s[base + 21] = 1;
    s[base + 27] = left;  s[base + 28] = top;    s[base + 29] = 0; s[base + 30] = 0;
    s[base + 36] = right; s[base + 37] = bottom; s[base + 38] = 1; s[base + 39] = 1;
    s[base + 45] = right; s[base + 46] = top;    s[base + 47] = 1; s[base + 48] = 0;

    for (let v = 0; v < VERTICES_PER_QUAD; v++) {
      const o = base + v * FLOATS_PER_VERTEX;
      s[o + 4] = r;
      s[o + 5] = g;
      s[o + 6] = b;
      s[o + 7] = a;
      s[o + 8] = depth;
    }

    this._quadCount++;
    return true;
  }

  /**
   * Begin (or look up) the billboard texture for `url`. Kicked off lazily on
   * the first frame the billboard is visible; the entry stays `'loading'`
   * until the image arrives (frames skip the quad meanwhile) and `'failed'`
   * when loading fails (logged once, never retried). On success
   * {@link onBillboardLoaded} is invoked so render-on-demand schedules a frame.
   */
  private _getOrCreateBillboard(url: string): BillboardEntry {
    const existing = this._billboards.get(url);
    if (existing) {
      if (existing.state === 'ready') {
        // LRU touch: re-insert to move to the most-recently-used end.
        this._billboards.delete(url);
        this._billboards.set(url, existing);
      }
      return existing;
    }
    const entry: BillboardEntry = { state: 'loading', texture: null, width: 0, height: 0 };
    this._billboards.set(url, entry);
    const loader = this._loadBillboardImage;
    const closeImage = (image: BillboardImage): void => {
      const closeable = image as { close?: () => void };
      if (typeof closeable.close === 'function') closeable.close();
    };
    Promise.resolve()
      .then(() => loader(url))
      .then((image) => {
        if (this._billboards.get(url) !== entry) {
          // Pass destroyed / cache cleared while the image was in flight.
          closeImage(image);
          return;
        }
        const width = Math.max(1, Math.round(image.width || 1));
        const height = Math.max(1, Math.round(image.height || 1));
        const device = this._context.device;
        const texture = device.createTexture({
          label: `Overlay.Billboard[${summarizeBillboardUrl(url).slice(0, 24)}]`,
          size: { width, height },
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        device.queue.copyExternalImageToTexture(
          { source: image },
          { texture },
          { width, height }
        );
        closeImage(image);
        entry.texture = texture;
        entry.width = width;
        entry.height = height;
        entry.state = 'ready';
        this.onBillboardLoaded?.();
      })
      .catch((error: unknown) => {
        if (this._billboards.get(url) !== entry) return;
        entry.state = 'failed';
        console.warn(
          `[OverlayPass] billboard image load failed, quad stays hidden: ${summarizeBillboardUrl(url)}`,
          error
        );
      });
    // Capacity eviction beyond the label cache limit: the oldest entries that
    // are not in flight go first (ready entries retire their texture; failed
    // entries hold no texture). Loading entries stay — their promise writes
    // back into them.
    if (this._billboards.size > LABEL_CACHE_LIMIT) {
      for (const [key, value] of this._billboards) {
        if (this._billboards.size <= LABEL_CACHE_LIMIT) break;
        if (key === url || value.state === 'loading') continue;
        if (value.texture) {
          this._bindGroupCache.delete(value.texture);
          this._retiredTextures.push({
            texture: value.texture,
            retireAtFrame: this._frameIndex + RETIRE_GRACE_FRAMES,
          });
        }
        this._billboards.delete(key);
      }
    }
    return entry;
  }

  /** Bind group for a label (or white) texture, sampling the current G-Buffer depth. */
  private _getBindGroup(texture: GPUTexture): GPUBindGroup | null {
    const depthView = this._gbufferPass.textures.depthView;
    if (depthView !== this._cachedDepthView) {
      // G-Buffer resized: cached bind groups reference the dead depth view.
      this._bindGroupCache.clear();
      this._cachedDepthView = depthView;
    }

    const cached = this._bindGroupCache.get(texture);
    if (cached) return cached;

    if (!this._textureBGL || !this._labelSampler) return null;

    const group = this._context.device.createBindGroup({
      label: 'Overlay.TextureBG',
      layout: this._textureBGL,
      entries: [
        { binding: 0, resource: depthView },
        { binding: 1, resource: texture.createView() },
        { binding: 2, resource: this._labelSampler },
      ],
    });
    this._bindGroupCache.set(texture, group);
    return group;
  }

  /** Bake `text` into a GPU texture (Canvas2D), LRU-capped at 128 entries. */
  private _getOrCreateLabel(text: string, style: LabelStyle = LabelStyle.FILL): LabelEntry {
    const cacheKey = `${text}\u0000${style}`;
    const existing = this._labelCache.get(cacheKey);
    if (existing) {
      // LRU touch: re-insert to move to the most-recently-used end.
      this._labelCache.delete(cacheKey);
      this._labelCache.set(cacheKey, existing);
      return existing;
    }
    if (!this._labelCanvas) this._labelCanvas = document.createElement('canvas');
    const canvas = this._labelCanvas;
    const ctx2d  = canvas.getContext('2d');
    ctx2d?.clearRect(0, 0, canvas.width, canvas.height);

    let width  = 1;
    let height = 32;
    if (ctx2d) {
      ctx2d.font = LABEL_FONT;
      const metrics = ctx2d.measureText(text);
      width  = Math.max(1, Math.ceil(metrics.width) + LABEL_PAD_X * 2);
      height = Math.max(1, Math.ceil(metrics.actualBoundingBoxAscent + metrics.actualBoundingBoxDescent) + LABEL_PAD_Y * 2);
    }
    canvas.width  = width;
    canvas.height = height;

    if (ctx2d) {
      ctx2d.font      = LABEL_FONT;
      ctx2d.textAlign = 'center';
      ctx2d.textBaseline = 'middle';
      ctx2d.lineJoin  = 'round';
      if (style === LabelStyle.OUTLINE) {
        // 纯描边样式：白色描边（tint 上 outlineColor），不画填充——偏移
        // 平铺时字形剪影即描边体。
        ctx2d.strokeStyle = '#ffffff';
        ctx2d.lineWidth   = 4;
        ctx2d.strokeText(text, width / 2, height / 2);
      } else {
        // Dark outline for contrast against bright imagery, then white fill
        // (the entity fill colour is applied as the shader tint).
        ctx2d.strokeStyle = 'rgba(0, 0, 0, 0.85)';
        ctx2d.lineWidth   = 4;
        ctx2d.strokeText(text, width / 2, height / 2);
        ctx2d.fillStyle   = '#ffffff';
        ctx2d.fillText(text, width / 2, height / 2);
      }
    }

    const device  = this._context.device;
    const texture = device.createTexture({
      label: `Overlay.Label[${text.slice(0, 16)}]`,
      size:  { width, height },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    device.queue.copyExternalImageToTexture(
      { source: canvas },
      { texture },
      { width, height }
    );

    const entry: LabelEntry = { texture, width, height };
    this._labelCache.set(cacheKey, entry);

    // LRU eviction. Destroying is deferred by RETIRE_GRACE_FRAMES: a texture
    // can still be referenced by the previous frame's in-flight submit, and
    // destroying it early raises a WebGPU uncaptured error that invalidates
    // the whole submit — the frame renders black (seen on cluster re-binning
    // during zooms).
    while (this._labelCache.size > LABEL_CACHE_LIMIT) {
      const oldestKey = this._labelCache.keys().next().value as string | undefined;
      if (oldestKey === undefined) break;
      const oldest = this._labelCache.get(oldestKey);
      if (oldest) {
        this._bindGroupCache.delete(oldest.texture);
        this._retiredTextures.push({ texture: oldest.texture, retireAtFrame: this._frameIndex + RETIRE_GRACE_FRAMES });
      }
      this._labelCache.delete(oldestKey);
    }
    return entry;
  }
}

export default OverlayPass;
