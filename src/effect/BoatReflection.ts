import type { IPass } from '../scene/passes/IPass';
import type { Camera } from '../scene/Camera';
import type { Context } from '../renderer/Context';
import { Matrix4 } from '../math/Matrix4';

/**
 * BoatReflection - 船体平面倒影（R8，仿 Three.js Reflector 思路）。
 *
 * 持有独立 render target（rgba8unorm + depth24plus）与「镜像相机」：把主相机
 * view 关于水面平面（归一化 ECEF 中过 planeCenter、法线 planeUp 的局部平面）
 * 镜像（mirrorView = view · R），只把注册的船体图元（复用 96 页 boxGeo 顶点
 * 缓冲布局）渲进 RT——rgb = 船壳纯色，a = 船体 mask（清屏 alpha=0 哨兵）。
 *
 * 海面侧（OceanFFTWater.bindBoatReflection）拿 {@link binding}（RT 视图 +
 * textureMatrix = projMirror·viewMirror 列主序 16 f32）：FS 把水面 worldPos
 * 过 textureMatrix 得倒影 uv（vMirror 风格投影），alpha 即 objectReflection
 * 权重——无船体处 0 → 纯大气反射，与参考深度权重语义等价。
 *
 * 水面以下几何在倒影 FS 里按「原始世界高度 dot(n,P)+d < 0」discard（镜像后
 * 它会出现在水面上方，形成船底穿帮）。
 *
 * 作为 IPass 挂进 scene.effects，执行顺序须在 OceanFFTWater **之前**
 * （同帧纹理；96 页挂载在 clouds 之后 ocean 之前）。show=false 时 execute
 * 跳过且 {@link binding} 返回 null → 海面 reflEnable=0 短路（零回归）。
 *
 * TargetFormatAware 协议豁免：渲染目标是**自持离屏纹理**（rgba8unorm 固定
 * 格式 RT，execute 忽略 Scene 下发的场景 target）——管线格式与 targetFormat
 * 无关，不接 setTargetFormat 是正确行为（OceanCaustics 同款豁免）。
 */

/** 单个倒影图元（顶点布局与 96 页 boxGeo / 引擎 Primitive 一致）。 */
export interface BoatReflectionMeshOptions {
  /** 顶点数据，stride 32B：[pos3, normal3, uv2]（本 pass 只读 pos）。 */
  vertices: Float32Array<ArrayBuffer>;
  indices: Uint32Array<ArrayBuffer>;
  /** 船壳色（线性 rgb，倒影 RT 直写）。 */
  color: [number, number, number];
}

export interface BoatReflectionOptions {
  /** WebGPU 上下文（通常 `viewer.context`）。 */
  context: Context;
  /** 水面平面中心（归一化 ECEF；通常海面中心、水位折入模长）。 */
  planeCenter: [number, number, number];
  /** 水面平面法线（单位归一化 ECEF；通常海面 ENU up）。 */
  planeUp: [number, number, number];
  /** 倒影 RT 边长（正方形）。Default: `512` */
  size?: number;
}

/** 单 mesh 的 GPU 资源 + 每帧矩阵。 */
interface ReflMesh {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
  ubo: GPUBuffer;
  bindGroup: GPUBindGroup | null;
  /** 载荷 160B：mvp @0 / model @64 / plane @128 / color @144（f32 ×40）。 */
  payload: Float32Array<ArrayBuffer>;
  model: Matrix4;
  color: [number, number, number];
}

/** 倒影 pass WGSL：VS 输出 mvp 投影 + 原始世界坐标；FS 裁掉水面以下部分。 */
const BOAT_REFLECTION_SHADER = /* wgsl */`
// 160B：mvp @0（projMirror·viewMirror·model）/ model @64（原始世界系，
// 供水面以上裁剪）/ plane @128（xyz=法线单位归一化 ECEF，w=d=-dot(n,C)）/
// color @144（rgb 船壳色，a=1）。布局单一来源：本文件 ReflMesh.payload。
struct ReflUniforms {
  mvp   : mat4x4<f32>,   // @0   (64B)
  model : mat4x4<f32>,   // @64  (64B)
  plane : vec4<f32>,     // @128 (16B)
  color : vec4<f32>,     // @144 (16B)
}

@group(0) @binding(0) var<uniform> u : ReflUniforms;

struct VSOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
}

@vertex
fn vs_main( @location(0) pos : vec3<f32> ) -> VSOut {
  var out : VSOut;
  out.clipPos = u.mvp * vec4<f32>( pos, 1.0 );
  out.worldPos = ( u.model * vec4<f32>( pos, 1.0 ) ).xyz;
  return out;
}

@fragment
fn fs_main( input : VSOut ) -> @location(0) vec4<f32> {
  // 水面以下部分不进倒影：镜像世界里它会出现在水面上方（船底穿帮）。
  if ( dot( u.plane.xyz, input.worldPos ) + u.plane.w < 0.0 ) { discard; }
  return vec4<f32>( u.color.rgb, 1.0 );
}
`;

/**
 * 船体平面倒影 pass。用法（96 页）：
 * ```js
 * const boatRefl = new engine.BoatReflection(context, { planeCenter, planeUp });
 * scene.effects.add(boatRefl);            // 必须先于 ocean
 * boatRefl.addMesh({ vertices, indices, color });
 * ocean.bindBoatReflection(() => boatRefl.binding);
 * // tick 内：boatRefl.setMeshMatrix(0, hullMatrix);
 * ```
 */
export class BoatReflection implements IPass {
  readonly label = 'BoatReflection';

  /** 可见性开关（EffectManager 每帧检查；false 时 binding 返回 null → 海面短路）。 */
  show = true;

  private _context: Context;
  private _camera: Camera | null = null;
  private readonly _size: number;
  private readonly _planeUp: [number, number, number];
  /** 平面方程 d = -dot(n, C)（FS 裁剪 + 反射矩阵共用）。 */
  private readonly _planeD: number;
  private _failed = false;

  private _meshes: ReflMesh[] = [];

  // ── 倒影 RT ──
  private _rt: GPUTexture | null = null;
  private _rtView: GPUTextureView | null = null;
  private _depth: GPUTexture | null = null;
  private _depthView: GPUTextureView | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _bgl: GPUBindGroupLayout | null = null;

  // ── 每帧矩阵（scratch，execute 内复用）──
  private readonly _reflectMat = new Matrix4();
  private readonly _mirrorView = new Matrix4();
  private readonly _texMatrix = new Matrix4();
  private readonly _mvp = new Matrix4();
  /** textureMatrix 列主序 16 f32（{@link binding} 暴露给海面 UBO 写入端）。 */
  private readonly _texMatrixF32 = new Float32Array(16);

  constructor(context: Context, options: BoatReflectionOptions) {
    this._context = context;
    this._size = Math.max(64, Math.floor(options.size ?? 512));
    const n = options.planeUp;
    const m = Math.hypot(n[0], n[1], n[2]);
    if (!Number.isFinite(m) || m < 1e-9) {
      throw new Error('BoatReflection: planeUp 须为非零向量');
    }
    // 单位化（页面 enuBasis 已是单位向量，这里防御性再归一）
    this._planeUp = [n[0] / m, n[1] / m, n[2] / m];
    const c = options.planeCenter;
    this._planeD = -(this._planeUp[0] * c[0] + this._planeUp[1] * c[1] + this._planeUp[2] * c[2]);
  }

  /** 注册倒影图元（96 页 boxGeo 顶点布局；返回 mesh 句柄供 setMeshMatrix）。 */
  addMesh(opts: BoatReflectionMeshOptions): number {
    if (this._failed) return -1;
    const device = this._context.device;
    const vertices = opts.vertices;
    const indices = opts.indices;
    if (!vertices || vertices.byteLength === 0 || !indices || indices.byteLength === 0) {
      throw new Error('BoatReflection.addMesh: vertices/indices 不能为空');
    }
    const vertexBuffer = device.createBuffer({
      label: `${this.label}.VBO`,
      size: vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this._context.writeBuffer(vertexBuffer, 0, vertices);
    const indexBuffer = device.createBuffer({
      label: `${this.label}.IBO`,
      size: indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this._context.writeBuffer(indexBuffer, 0, indices);
    const ubo = device.createBuffer({
      label: `${this.label}.UBO`,
      size: 160,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const mesh: ReflMesh = {
      vertexBuffer,
      indexBuffer,
      indexCount: indices.length,
      ubo,
      bindGroup: null,
      payload: new Float32Array(40),
      model: Matrix4.identity(),
      color: [opts.color[0], opts.color[1], opts.color[2]],
    };
    this._meshes.push(mesh);
    return this._meshes.length - 1;
  }

  /** 每帧同步船体 modelMatrix（列主序 Matrix4，与主场景 Primitive 同源）。 */
  setMeshMatrix(handle: number, matrix: Matrix4): void {
    const mesh = this._meshes[handle];
    if (!mesh) return;
    mesh.model.values.set(matrix.values);
  }

  /** @inheritdoc IPass - Scene 每帧注入相机（镜像矩阵在 execute 时计算）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** 倒影 RT 采样源（海面 OceanFFTWater.bindBoatReflection 消费）。
   * show=false / 无 mesh / 初始化失败 → null（海面走原路径零回归）。 */
  get binding(): { view: GPUTextureView; textureMatrix: Float32Array } | null {
    if (!this.show || !this._rtView || this._meshes.length === 0 || this._failed) return null;
    return { view: this._rtView, textureMatrix: this._texMatrixF32 };
  }

  /** @inheritdoc IPass - 幂等初始化（RT + 管线）。 */
  prepare(): void {
    this._ensureResources();
  }

  /**
   * 每帧执行：计算镜像矩阵（R 反射矩阵 → mirrorView = view·R →
   * textureMatrix = proj·mirrorView），逐 mesh 写 UBO 后把船体渲进倒影 RT。
   * `target` 忽略（自持目标，与 GBufferPass 同款）。
   */
  execute(encoder: GPUCommandEncoder, _target: GPUTextureView, _time: number): void {
    if (this._failed || !this._camera || this._meshes.length === 0) return;
    this._ensureResources();
    if (this._failed) return;

    const cam = this._camera;
    const n = this._planeUp;
    const d = this._planeD;
    // 平面反射矩阵（列主序）：P' = P - 2·n·(n·P + d)；镜像视 = view·R
    //（矩阵积应用顺序：先反射后进主 view，与 Three.js Reflector 同构）。
    const v = this._reflectMat.values;
    v[0] = 1 - 2 * n[0] * n[0]; v[1] = -2 * n[0] * n[1]; v[2] = -2 * n[0] * n[2]; v[3] = 0;
    v[4] = -2 * n[1] * n[0]; v[5] = 1 - 2 * n[1] * n[1]; v[6] = -2 * n[1] * n[2]; v[7] = 0;
    v[8] = -2 * n[2] * n[0]; v[9] = -2 * n[2] * n[1]; v[10] = 1 - 2 * n[2] * n[2]; v[11] = 0;
    v[12] = -2 * n[0] * d; v[13] = -2 * n[1] * d; v[14] = -2 * n[2] * d; v[15] = 1;
    Matrix4.multiply(cam.viewMatrix, this._reflectMat, this._mirrorView);
    Matrix4.multiply(cam.projectionMatrix, this._mirrorView, this._texMatrix);
    this._texMatrixF32.set(this._texMatrix.values);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [
        // 清屏 alpha=0 哨兵：海面 FS 采样 a 通道即船体 mask（objectReflection）
        { view: this._rtView!, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      ],
      depthStencilAttachment: {
        view: this._depthView!,
        depthLoadOp: 'clear',
        depthClearValue: 1.0,
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(this._pipeline!);
    // 镜像翻转绕序 → cullMode none（管线侧）；逐 mesh：mvp = texMatrix·model
    for (const mesh of this._meshes) {
      Matrix4.multiply(this._texMatrix, mesh.model, this._mvp);
      const p = mesh.payload;
      p.set(this._mvp.values, 0);
      p.set(mesh.model.values, 16);
      p[32] = n[0]; p[33] = n[1]; p[34] = n[2]; p[35] = d;
      p[36] = mesh.color[0]; p[37] = mesh.color[1]; p[38] = mesh.color[2]; p[39] = 1;
      this._context.writeBuffer(mesh.ubo, 0, p);
      if (!mesh.bindGroup) {
        mesh.bindGroup = this._context.device.createBindGroup({
          layout: this._bgl!,
          entries: [{ binding: 0, resource: { buffer: mesh.ubo } }],
        });
      }
      pass.setBindGroup(0, mesh.bindGroup);
      pass.setVertexBuffer(0, mesh.vertexBuffer);
      pass.setIndexBuffer(mesh.indexBuffer, 'uint32');
      pass.drawIndexed(mesh.indexCount);
    }
    pass.end();
  }

  /** @inheritdoc IPass - 释放全部 GPU 资源；调用后本 pass 不可再用。 */
  destroy(): void {
    this._rt?.destroy();
    this._depth?.destroy();
    for (const mesh of this._meshes) {
      mesh.vertexBuffer.destroy();
      mesh.indexBuffer.destroy();
      mesh.ubo.destroy();
    }
    this._meshes = [];
    this._rt = null;
    this._rtView = null;
    this._depth = null;
    this._depthView = null;
    this._pipeline = null;
    this._bgl = null;
  }

  /** 幂等创建 RT + 管线（失败置 _failed 停用，与 OceanFFTWater 同款守卫）。 */
  private _ensureResources(): void {
    if (this._pipeline || this._failed) return;
    try {
      const device = this._context.device;
      this._rt ??= device.createTexture({
        label: `${this.label}.RT`,
        size: [this._size, this._size],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this._rtView ??= this._rt.createView();
      this._depth ??= device.createTexture({
        label: `${this.label}.Depth`,
        size: [this._size, this._size],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this._depthView ??= this._depth.createView();

      if (!this._bgl) {
        this._bgl = device.createBindGroupLayout({
          label: `${this.label}.BGL`,
          entries: [{
            binding: 0,
            visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
            buffer: { type: 'uniform', minBindingSize: 160 },
          }],
        });
      }

      const module = this._context.createShaderModule(BOAT_REFLECTION_SHADER, `${this.label}.Shader`);
      this._pipeline = device.createRenderPipeline({
        label: `${this.label}.Pipeline`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: {
          module,
          entryPoint: 'vs_main',
          // 96 页 boxGeo 布局：stride 32B = [pos3, normal3, uv2]，只读 pos
          buffers: [{
            arrayStride: 32,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          }],
        },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{ format: 'rgba8unorm' }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' }, // 镜像翻转绕序
        depthStencil: {
          format: 'depth24plus',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });
    } catch (e) {
      this._failed = true;
      console.error(`[${this.label}] 初始化失败，倒影已禁用:`, e);
    }
  }
}

export default BoatReflection;
