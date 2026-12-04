import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';
import type { Camera } from '../scene/Camera';
import type { CfdWindField, CfdGeoBounds } from '../effect/CfdWindField';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { CFD_GEO_SLICE_WGSL } from '../shaders/LbmComputeShader';

/**
 * CfdGeoSlice - LBM 风场**贴地**切片（任务 B，2026-12-04）。
 *
 * 把 `CfdWindField` 的二维速度场铺到经纬度矩形 `bounds`（度）上：几何 =
 * `(nx × ny)` 顶点网格（每格 2 三角，nx/ny = LBM 格子数），每顶点经
 * `ecefFromLonLatHeight(lon, lat, heightM)` 投到归一化 ECEF 地表 + `heightM`，
 * 由 `viewProj`（`camera.viewProjectionMatrix`，Scene 在 execute 前经
 * `updateCamera` 注入——同 CircleScan / OceanFFTWater 的可选协议）投影。
 * 片元不读 storage，而是从 `rgba32float` 纹理 `textureSampleLevel` 宏观场
 * （每帧 `CfdWindField.copyMacroToTexture` 自带行距的 `_bufMacro` 拷来；纹素
 * 16 B = vec4<f32>，与 storage 同布局），色带 / 固壁灰 / alpha 公式与全屏
 * `CFD_SLICE_RENDER_WGSL` 一致。
 *
 * 挂载顺序：先 `effects.add(wind)`（fullscreenSlice=false，只跑 compute）再
 * `effects.add(geoSlice)`——EffectManager 按挂载序执行，同一 encoder 内拷贝
 * 排在 compute 之后即读到本帧结果。
 *
 * ```ts
 * const wind = new CfdWindField(ctx, { nx: 64, ny: 36, fullscreenSlice: false });
 * wind.setObstacles([{ x0: 18, y0: 12, x1: 26, y1: 24 }]);
 * const geo = wind.createGeoSlice({ west: 114.30, south: 30.54, east: 114.32, north: 30.56 }, 20);
 * scene.effects.add(wind);
 * scene.effects.add(geo);
 * ```
 *
 * 已知限制：Effect 协议只给颜色目标、无深度附件，切片不做深度测试（被前景
 * 地物遮挡关系不正确）；大范围 / 高海拔下未做几何加密（格距 = 经纬差 / nx）。
 */

export interface CfdGeoSliceOptions {
  /** 宏观场来源风场（决定网格 nx×ny；null = 不拷纹理、纹理恒 0）。 */
  source?: CfdWindField | null;
  /** 经纬度矩形（度），须 west < east、south < north。 */
  bounds?: CfdGeoBounds;
  /** 切片离地高度（米）。默认 0。 */
  heightM?: number;
  /** 速度色带缩放倍率。默认取 source.speedScale，再退 8。 */
  speedScale?: number;
  /** 切片透明度。默认取 source.opacity，再退 0.55。 */
  opacity?: number;
  /** 固壁格颜色（线性 RGB）。默认与全屏切片同款深灰蓝 (0.22, 0.25, 0.30)。 */
  color?: [number, number, number];
}

const FLOATS_PER_VERTEX = 5;        // [x, y, z, u, v] = 20 字节
const UNIFORM_BYTES = 96;           // mat4x4(viewProj) + vec4(color) + vec4(params)
const DEFAULT_BOUNDS: CfdGeoBounds = { west: -0.5, south: -0.5, east: 0.5, north: 0.5 };
const DEFAULT_SOLID_COLOR: [number, number, number] = [0.22, 0.25, 0.30];

function validateBounds(bounds: CfdGeoBounds): void {
  const { west, south, east, north } = bounds;
  if (![west, south, east, north].every(Number.isFinite)) {
    throw new Error(`CfdGeoSlice: bounds 须为有限数，got ${JSON.stringify(bounds)}`);
  }
  if (west >= east || south >= north) {
    throw new Error(`CfdGeoSlice: bounds 须 west < east 且 south < north，got ${JSON.stringify(bounds)}`);
  }
  if (west < -180 || east > 180 || south < -90 || north > 90) {
    throw new Error(`CfdGeoSlice: bounds 超出经纬度范围，got ${JSON.stringify(bounds)}`);
  }
}

export class CfdGeoSlice implements IPass, TargetFormatAware {
  readonly label = 'CfdGeoSlice';
  show = true;

  /** 网格列数（= LBM nx，每列一个顶点）。 */
  readonly nx: number;
  /** 网格行数（= LBM ny）。 */
  readonly ny: number;
  speedScale: number;
  opacity: number;

  private _context: Context | null;
  private readonly _source: CfdWindField | null;
  private _camera: Camera | null = null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _bounds: CfdGeoBounds;
  private _heightM: number;
  private _color: [number, number, number];

  private _vertexBuffer: GPUBuffer | null = null;
  private _indexBuffer: GPUBuffer | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _texture: GPUTexture | null = null;
  private _textureView: GPUTextureView | null = null;
  private _sampler: GPUSampler | null = null;
  /** rgba32float 在本设备是否可过滤（float32-filterable）→ 决定 BGL / 采样器类型。 */
  private _filterable = false;
  private _bgl: GPUBindGroupLayout | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _indexCount = 0;
  private _destroyed = false;
  /** 精确（f64）烘焙几何 [x, y, z]×(nx·ny)，setBounds / setHeightM 后重建。 */
  private _positions: Float64Array<ArrayBuffer> = new Float64Array(0);
  /** 每帧上传的 uniform 暂存：[viewProj(16), color(4), params(4)]。 */
  private _uniformData = new Float32Array(UNIFORM_BYTES / 4);

  constructor(context: Context | null, options?: CfdGeoSliceOptions) {
    this._context = context;
    if (context?.preferredFormat) this._targetFormat = context.preferredFormat;
    this._source = options?.source ?? null;
    this.nx = Math.max(2, Math.floor(this._source?.cpuSolver.nx ?? 2));
    this.ny = Math.max(2, Math.floor(this._source?.cpuSolver.ny ?? 2));
    const bounds = options?.bounds ?? DEFAULT_BOUNDS;
    validateBounds(bounds);
    this._bounds = { west: bounds.west, south: bounds.south, east: bounds.east, north: bounds.north };
    const heightM = options?.heightM ?? 0;
    if (!Number.isFinite(heightM)) {
      throw new Error(`CfdGeoSlice: heightM 须为有限数，got ${heightM}`);
    }
    this._heightM = heightM;
    this.speedScale = options?.speedScale ?? this._source?.speedScale ?? 8.0;
    this.opacity = options?.opacity ?? this._source?.opacity ?? 0.55;
    const c = options?.color ?? DEFAULT_SOLID_COLOR;
    this._color = [c[0], c[1], c[2]];

    // 静态部分预填，execute 中只更新 viewProj 与 speedScale / opacity。
    const d = this._uniformData;
    d[16] = this._color[0];
    d[17] = this._color[1];
    d[18] = this._color[2];
    d[19] = 1;
  }

  get bounds(): Readonly<CfdGeoBounds> {
    return this._bounds;
  }

  get heightM(): number {
    return this._heightM;
  }

  get source(): CfdWindField | null {
    return this._source;
  }

  /** 宏观场纹理（rgba32float [nx, ny]，COPY_DST；无 GPU 时 null）。 */
  get texture(): GPUTexture | null {
    return this._texture;
  }

  /** 本设备上宏观场纹理是否可线性过滤（float32-filterable）；false = 最近邻。 */
  get filterable(): boolean {
    return this._filterable;
  }

  /** 精确烘焙的顶点位置（f64，归一化 ECEF，已含 heightM）；prepare 前为空。 */
  get positions(): Readonly<Float64Array<ArrayBuffer>> {
    return this._positions;
  }

  /** 设置经纬度矩形（度）；非法值抛错、不改状态。下次 prepare 重建顶点。 */
  setBounds(bounds: CfdGeoBounds): void {
    validateBounds(bounds);
    this._bounds = { west: bounds.west, south: bounds.south, east: bounds.east, north: bounds.north };
    this._invalidateVertices();
  }

  /** 设置离地高度（米）。下次 prepare 重建顶点。 */
  setHeightM(m: number): void {
    if (!Number.isFinite(m)) {
      throw new Error(`CfdGeoSlice: heightM 须为有限数，got ${m}`);
    }
    this._heightM = m;
    this._invalidateVertices();
  }

  /**
   * 格子 (ix, iy) 顶点的经纬度（度）：ix 0 → west、nx−1 → east；iy 0 → south、
   * ny−1 → north（与 `lonLatToCell` 互逆）。
   */
  cellToLonLat(ix: number, iy: number, out: [number, number] = [0, 0]): [number, number] {
    out[0] = this._bounds.west + (this._bounds.east - this._bounds.west) * (ix / (this.nx - 1));
    out[1] = this._bounds.south + (this._bounds.north - this._bounds.south) * (iy / (this.ny - 1));
    return out;
  }

  /** 经纬度（度）→ 分数格子坐标（[fx, fy]，0..nx−1 / 0..ny−1；越界不钳）。 */
  lonLatToCell(lon: number, lat: number, out: [number, number] = [0, 0]): [number, number] {
    out[0] = ((lon - this._bounds.west) / (this._bounds.east - this._bounds.west)) * (this.nx - 1);
    out[1] = ((lat - this._bounds.south) / (this._bounds.north - this._bounds.south)) * (this.ny - 1);
    return out;
  }

  /** IPass 可选协议：Scene 在 execute 前注入相机（viewProj 每帧重传）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** TargetFormatAware：目标格式变更 → 只重建管线（BGL / bind group 与格式无关）。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed || format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  /** 幂等初始化（几何 / 纹理 / 管线 / bindGroup）。 */
  prepare(): void {
    if (!this._destroyed) this._prepare();
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || !this.show) return;
    this._prepare();
    const ctx = this._context;
    const pipeline = this._pipeline;
    const bindGroup = this._bindGroup;
    const vertexBuffer = this._vertexBuffer;
    const indexBuffer = this._indexBuffer;
    const uniformBuffer = this._uniformBuffer;
    const texture = this._texture;
    if (!ctx || !pipeline || !bindGroup || !vertexBuffer || !indexBuffer || !uniformBuffer || !texture) return;
    // 无相机 = 无投影矩阵，画出来没有意义
    if (!this._camera) return;

    const d = this._uniformData;
    d.set(this._camera.viewProjectionMatrix.values, 0); // viewProj @ offset 0
    d[20] = this.speedScale; // params.x
    d[21] = this.opacity;    // params.y
    ctx.device.queue.writeBuffer(uniformBuffer, 0, d);

    // 本帧宏观场 → 纹理（同 encoder 内排在风场 compute 之后）
    if (this._source) this._source.copyMacroToTexture(encoder, texture);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target,        // swap-chain，叠加在已合成的场景之上
        loadOp: 'load',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    pass.drawIndexed(this._indexCount);
    pass.end();
  }

  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._vertexBuffer?.destroy();
    this._indexBuffer?.destroy();
    this._uniformBuffer?.destroy();
    this._texture?.destroy();
    this._vertexBuffer = null;
    this._indexBuffer = null;
    this._uniformBuffer = null;
    this._texture = null;
    this._textureView = null;
    this._sampler = null;
    this._bgl = null;
    this._pipeline = null;
    this._bindGroup = null;
  }

  // ── Internals ─────────────────────────────────────────────────────────────

  private _invalidateVertices(): void {
    this._vertexBuffer?.destroy();
    this._vertexBuffer = null;
    this._positions = new Float64Array(0);
  }

  private _prepare(): void {
    const ctx = this._context;
    if (!ctx) return;
    const device = ctx.device;
    if (!this._indexBuffer) this._buildIndices(device);
    if (!this._vertexBuffer) this._buildVertices(device);
    if (!this._texture) {
      // 纹素须与 _bufMacro 的 vec4<f32> 同为 16 B：copyBufferToTexture 不做格式转换、
      // 按目标格式自身的纹素布局解读字节（rgba16float 是 8 B 的 4×f16，拷进去只会
      // 得到错位乱码且校验照过），所以用 rgba32float。它只在 float32-filterable
      // 特性下可过滤（Context 可用时已申请）：否则退 unfilterable + 最近邻采样器。
      this._texture = device.createTexture({
        label: 'CfdGeoSlice.MacroTex',
        size: [this.nx, this.ny, 1],
        format: 'rgba32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this._textureView = this._texture.createView({ label: 'CfdGeoSlice.MacroTex.View' });
      this._filterable = device.features?.has('float32-filterable') ?? false;
      const filter = this._filterable ? 'linear' : 'nearest';
      this._sampler = device.createSampler({
        label: 'CfdGeoSlice.Sampler',
        magFilter: filter,
        minFilter: filter,
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
    }
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'CfdGeoSlice.Uniforms',
        size: UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._bgl) {
      const FRAG = GPUShaderStage.FRAGMENT;
      this._bgl = device.createBindGroupLayout({
        label: 'CfdGeoSlice.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | FRAG, buffer: { type: 'uniform' } },
          { binding: 1, visibility: FRAG, texture: { sampleType: this._filterable ? 'float' : 'unfilterable-float' } },
          { binding: 2, visibility: FRAG, sampler: { type: this._filterable ? 'filtering' : 'non-filtering' } },
        ],
      });
    }
    if (!this._bindGroup && this._bgl && this._uniformBuffer && this._textureView && this._sampler) {
      this._bindGroup = device.createBindGroup({
        label: 'CfdGeoSlice.BindGroup',
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: this._uniformBuffer } },
          { binding: 1, resource: this._textureView },
          { binding: 2, resource: this._sampler },
        ],
      });
    }
    if (!this._pipeline && this._bgl) {
      const module = device.createShaderModule({ code: CFD_GEO_SLICE_WGSL, label: 'CfdGeoSlice.Module' });
      this._pipeline = device.createRenderPipeline({
        label: 'CfdGeoSlice.Pipeline',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: {
          module,
          entryPoint: 'vs_main',
          buffers: [{
            arrayStride: FLOATS_PER_VERTEX * 4,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },  // position（归一化 ECEF）
              { shaderLocation: 1, offset: 12, format: 'float32x2' }, // uv（纹素中心坐标）
            ],
          }],
        },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{
            format: this._targetFormat,
            // 与全屏 CFD_SLICE_RENDER_WGSL 同款 alpha 混合
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    }
  }

  /** 索引只随 nx/ny 变（构造后固定），建一次。 */
  private _buildIndices(device: GPUDevice): void {
    const nx = this.nx;
    const ny = this.ny;
    const cells = (nx - 1) * (ny - 1);
    const indices = new Uint32Array(new ArrayBuffer(cells * 6 * 4));
    let ii = 0;
    for (let iy = 0; iy < ny - 1; iy++) {
      for (let ix = 0; ix < nx - 1; ix++) {
        const a = iy * nx + ix;
        const b = a + 1;
        const c = a + nx;
        const d = c + 1;
        indices[ii++] = a;
        indices[ii++] = c;
        indices[ii++] = b;
        indices[ii++] = b;
        indices[ii++] = c;
        indices[ii++] = d;
      }
    }
    this._indexCount = indices.length;
    const indexBuffer = device.createBuffer({
      label: 'CfdGeoSlice.Indices',
      size: indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(indexBuffer, 0, indices);
    this._indexBuffer = indexBuffer;
  }

  /**
   * 顶点 (ix, iy)：经纬度线性插值 → `ecefFromLonLatHeight(lon, lat, heightM)`；
   * uv = ((ix + 0.5)/nx, (iy + 0.5)/ny) 纹素中心——顶点恰采到第 (ix, iy) 格。
   */
  private _buildVertices(device: GPUDevice): void {
    const nx = this.nx;
    const ny = this.ny;
    const count = nx * ny;
    const positions = new Float64Array(new ArrayBuffer(count * 3 * 8));
    const vertices = new Float32Array(new ArrayBuffer(count * FLOATS_PER_VERTEX * 4));
    const { west, south, east, north } = this._bounds;
    const p: [number, number, number] = [0, 0, 0];
    let vi = 0;
    for (let iy = 0; iy < ny; iy++) {
      const v = (iy + 0.5) / ny;
      const lat = south + (north - south) * (iy / (ny - 1));
      for (let ix = 0; ix < nx; ix++) {
        const u = (ix + 0.5) / nx;
        const lon = west + (east - west) * (ix / (nx - 1));
        ecefFromLonLatHeight(lon, lat, this._heightM, p);
        const i3 = (iy * nx + ix) * 3;
        positions[i3] = p[0];
        positions[i3 + 1] = p[1];
        positions[i3 + 2] = p[2];
        vertices[vi++] = p[0];
        vertices[vi++] = p[1];
        vertices[vi++] = p[2];
        vertices[vi++] = u;
        vertices[vi++] = v;
      }
    }
    this._positions = positions;
    const vertexBuffer = device.createBuffer({
      label: 'CfdGeoSlice.Vertices',
      size: vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vertexBuffer, 0, vertices);
    this._vertexBuffer = vertexBuffer;
  }
}

export default CfdGeoSlice;
