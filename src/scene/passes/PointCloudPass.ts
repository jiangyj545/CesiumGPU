/**
 * PointCloudPass – 点云渲染 pass（`scene.pointClouds` 的绘制者，插在 SplatPass 之后、Overlay 之前）。
 *
 * 大白话：把 `PointCloudCollection` 里可见的点云批次画进场景颜色目标；每个点是一个
 * 面向屏幕的小方块（quad instancing，和 `PointBatchGeometry` 同一思路：WebGPU point-list
 * 的 `maxPointSize` 缺省 1.0，画不出大于 1 像素的点）。画的时候只读挂载 G-Buffer 的
 * 深度缓冲做深度测试（`depthReadOnly: true` + `less-equal`，同 SplatPass 写法）——
 * 被地形 / 建筑挡住的部分自动不可见；不写深度（后面的半透明 / 标注照旧）。
 *
 * 专业版：
 * - 顶点着色器走「相机相对（RTC）精度路径」：点位置 = 批次中心（f64 归一化 ECEF 拆
 *   hi/lo，与相机 UBO 的 camHi/camLo 同源）+ 相对中心米制偏移 / R；先做
 *   `(centerHi − camHi) + (centerLo − camLo) + rel/R`（同量级相减精确），再乘
 *   `viewRotProj`（f64 预乘、view 平移列置零的投影）——与 GBufferShader 世界坐标
 *   路径逐式一致，深度与不透明几何落在同一网格上；
 * - 颜色目标 / 深度附件 / 管线布局：
 *   · 组 0 = 共享相机 UBO（Scene 每帧上传，含 TAA 抖动后的 viewRotProj：点云与
 *     G-Buffer 用同一抖动，投影对齐）；
 *   · 组 1 = 每批参数（动态偏移 256 B 步长：centerHi / centerLo / params）；
 *   · 组 2 = 每帧参数（flags.x = 线性目标标志、viewProj 零点等）；
 * - 缺省 `PointCloudCollection` 为空 → `execute` 首行早退，不建任何 GPU 资源、不编码
 *   任何命令（无点云页面零回归）；
 * - 尺寸：`attenuation = false` 用固定像素（`batch.pointSizePx`）；`true` 时尺寸 =
 *   该批几何误差的屏幕空间像素数 `baseResolution × viewportHeight × proj[1][1] /
 *   (2 × dist)` 并夹在 [minPx, maxPx]（同 SSE 公式，见 `PointCloudBatch`）。
 *
 * 分层：本文件属于 `scene` 层；只依赖 `renderer`（Context / CameraUniforms 的
 * 布局约定）、`math`、`effect` 的 `TargetFormatAware` 与同层文件，不 import `tileset`。
 * 视锥平面抽取内联复刻 `renderer/Frustum.ts` 的算式（逐步一致，见 `_extractFrustumPlanes`），
 * 以便用复用缓冲代替每帧新建 Frustum / 平面数组 / Cartesian3。
 */

import type { Context } from '../../renderer/Context';
import type { Camera } from '../Camera';
import type { GBufferPass } from './GBufferPass';
import type { IPass } from './IPass';
import type { TargetFormatAware } from '../../effect/EffectManager';
import { isLinearColorTarget } from './BackgroundPass';
import {
  type PointCloudBatch,
  type PointCloudCollection,
} from '../PointCloudCollection';

/** 每批参数结构体字节数（3 × vec4 = 48 B；动态偏移步长 256 B，见下）。 */
export const POINT_CLOUD_PARAMS_STRUCT_BYTES = 48;
/** 每批参数在动态 uniform 缓冲里的步长（≥ 设备 minUniformBufferOffsetAlignment 常见的 256 B）。 */
export const POINT_CLOUD_PARAMS_STRIDE = 256;
/** 每帧参数（flags）字节数。 */
export const POINT_CLOUD_FRAME_PARAMS_BYTES = 16;
/** 共享 quad 顶点数（两个三角形，各带独立角点）。 */
const QUAD_VERTEX_COUNT = 6;
/** 每实例记录字节数（位置 float32×3 + 颜色 uint32×1）——与 PointCloudCollection 一致。 */
const INSTANCE_BYTES = 16;
/** 动态参数缓冲的最小批次数容量。 */
const MIN_BATCH_CAPACITY = 16;
/**
 * 视锥 6 平面的矩阵行 / 符号（Gribb-Hartmann，顺序 left/right/bottom/top/near/far）。
 * 与 `renderer/Frustum.ts` 的 `_extract` 完全同序；模块级常量避免每帧分配。
 */
const FRUSTUM_ROWS: readonly number[] = [0, 0, 1, 1, 2, 2];
const FRUSTUM_SIGNS: readonly number[] = [1, -1, 1, -1, 1, -1];

/** 6 个 quad 顶点的角点 (x, y) ∈ {−1, 1}²：两个三角形 (0,1,2) 与 (3,4,5)。 */
const QUAD_CORNERS: ReadonlyArray<readonly [number, number]> = [
  [-1, -1], [1, -1], [1, 1],
  [-1, -1], [1, 1], [-1, 1],
];

/**
 * 点云 WGSL。
 *
 * 布局对账（`src/renderer/CameraUniforms.ts` 单一来源，336 B）：所有 uniform 成员
 * 用 vec4 / mat4x4（`nearFar` 显式 @align(16)，同 GBufferShader 的 13 份副本口径）。
 */
export const POINT_CLOUD_WGSL = /* wgsl */`
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>,  // @224 (8B)
  viewRotProj     : mat4x4<f32>,   // @240 (64B) RTC: proj·viewRot（view 平移置零）
  camHi           : vec4<f32>,     // @304 (16B) 相机位置 double-single 高位
  camLo           : vec4<f32>,     // @320 (16B) 低位
}

struct PointCloudBatchParams {
  centerHi : vec4<f32>,   // @0  fround(批次中心，归一化 ECEF)
  centerLo : vec4<f32>,   // @16 批次中心 − centerHi
  params   : vec4<f32>,   // @32 x = 固定像素尺寸, y = baseResolution 米（>0 走衰减）, z = minPx, w = maxPx
}

struct PointCloudFrameParams {
  flags : vec4<f32>,      // x = 1 → 线性目标（sRGB 显示色 pow(2.2)）
}

@group(0) @binding(0) var<uniform> camera : CameraUniforms;
@group(1) @binding(0) var<uniform> batch  : PointCloudBatchParams;
@group(2) @binding(0) var<uniform> frame  : PointCloudFrameParams;

struct QuadVertex {
  @location(0) corner : vec2<f32>,
}

struct PointInstance {
  @location(1) positionRel : vec3<f32>,   // 相对批次中心的米制偏移
  @location(2) color       : u32,         // rgba8 打包（unpack4x8unorm）
}

struct PointVsOut {
  @builtin(position) pos    : vec4<f32>,
  @location(0)       color  : vec4<f32>,
  @location(1)       corner : vec2<f32>,
}

const EARTH_RADIUS : f32 = 6378137.0;

@vertex
fn vs_main(q: QuadVertex, inst: PointInstance) -> PointVsOut {
  var out: PointVsOut;
  out.color = vec4<f32>(0.0);
  out.corner = q.corner;

  // 相机相对坐标（同 GBufferShader 世界坐标路径）：
  // (centerHi − camHi) 与 (centerLo − camLo) 都是同量级 f32 相减（Sterbenz 精确），
  // 再加米制小偏移 / R —— 深度不携带归一化大数的 f32 量化网格。
  let rel = inst.positionRel * (1.0 / EARTH_RADIUS);
  let pRelEye = (batch.centerHi.xyz - camera.camHi.xyz)
              + (batch.centerLo.xyz - camera.camLo.xyz)
              + rel;
  let clip = camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
  if (clip.w <= 0.0) {
    // 相机背后：挪到裁剪体外，整块 quad 被裁掉
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return out;
  }

  let rgba = unpack4x8unorm(inst.color);
  var sizePx = batch.params.x;
  if (batch.params.y > 0.0) {
    // 衰减：尺寸 = 基准分辨率（米）在屏幕上的像素数（SSE 同式），
    // projMatrix[1][1] = 1 / tan(fovy / 2)
    let distMeters = max(length(pRelEye) * EARTH_RADIUS, 1e-3);
    let atten = batch.params.y * camera.viewportSize.y * camera.projMatrix[1][1] / (2.0 * distMeters);
    sizePx = clamp(atten, batch.params.z, batch.params.w);
  }
  // 像素 → NDC（2/w, 2/h）再乘 clip.w：透视除法后 quad 半径恒为 sizePx 像素
  let ndc = vec2<f32>(2.0 / max(camera.viewportSize.x, 1.0), 2.0 / max(camera.viewportSize.y, 1.0));
  out.pos = vec4<f32>(clip.xy + q.corner * sizePx * ndc * clip.w, clip.z, clip.w);
  out.color = rgba;
  return out;
}

@fragment
fn fs_main(in: PointVsOut) -> @location(0) vec4<f32> {
  // 软边圆点：r ≤ 0.55 实心，0.55–1 线性淡出（同 PointBatchGeometry）
  let alpha = in.color.a * (1.0 - smoothstep(0.55, 1.0, length(in.corner)));
  if (alpha <= 0.004) {
    discard;
  }
  var rgb = in.color.rgb;
  if (frame.flags.x > 0.5) {
    rgb = pow(rgb, vec3<f32>(2.2));
  }
  return vec4<f32>(rgb, alpha);
}
`;

/** `PointCloudPass` 的统计快照（调试 / 单测用）。 */
export interface PointCloudPassStats {
  /** 可见（show 且过视锥）且非空的批次数。 */
  visibleBatches: number;
  /** 可见批次的点数合计。 */
  visiblePoints: number;
}

/**
 * 点云渲染 pass（IPass + TargetFormatAware）。
 *
 * - 空集合 / 无相机 / 全部被剔除 / 设备丢失 / destroy 之后：`execute` 对 encoder
 *   零命令、不建 GPU 资源；
 * - 每帧只开一个 render pass：颜色目标 `load/store`（叠加在已光照的场景色上）、
 *   深度附件只读挂 GBuffer 深度；逐可见批次 `setVertexBuffer(1)` + 动态偏移组 1 +
 *   `drawIndexed(6, pointCount)`；
 * - 颜色：显示域 sRGB 色在 HDR 线性目标（且下游做色调映射）时 `pow(rgb, 2.2)` 转线性
 *   （与 BackgroundPass / SplatPass 的判据同源），混合 = 普通 src-alpha 混合。
 */
export class PointCloudPass implements IPass, TargetFormatAware {
  readonly label = 'PointCloudPass';

  private readonly _context: Context;
  private readonly _gbuffer: GBufferPass;
  private readonly _cameraBuffer: GPUBuffer;
  private readonly _collection: PointCloudCollection;
  private _outputFormat: GPUTextureFormat;
  private _toneMapped = true;

  private _camera: Camera | null = null;
  private _destroyed = false;

  // 共享资源（首次有可见批次时才建）
  private _cameraBGL: GPUBindGroupLayout | null = null;
  private _batchBGL: GPUBindGroupLayout | null = null;
  private _frameBGL: GPUBindGroupLayout | null = null;
  private _cameraBindGroup: GPUBindGroup | null = null;
  private _frameBuffer: GPUBuffer | null = null;
  private _frameBindGroup: GPUBindGroup | null = null;
  private _batchParamsBuffer: GPUBuffer | null = null;
  private _batchBindGroup: GPUBindGroup | null = null;
  private _batchCapacity = 0;
  private _quadBuffer: GPUBuffer | null = null;
  private _indexBuffer: GPUBuffer | null = null;
  private _shaderModule: GPUShaderModule | null = null;
  /** 管线按 `${format}:${linear ? 1 : 0}` 缓存（目标格式 / 线性开关变化自动换键）。 */
  private readonly _pipelines = new Map<string, GPURenderPipeline>();
  /** 最近一次使用的管线键分量（命中缓存时不再拼 key 字符串 / 查 Map）。 */
  private _pipelineFormat: GPUTextureFormat | null = null;
  private _pipelineLinear = false;
  private _pipeline: GPURenderPipeline | null = null;
  /** 每批参数 CPU 打包缓冲（复用；按需扩容）。 */
  private _paramsPack: Float32Array<ArrayBuffer> | null = null;
  /** 每批参数写视图（同一批次数跨帧复用，避免每帧 subarray 分配；缓冲重建时失效）。 */
  private _paramsView: Float32Array<ArrayBuffer> | null = null;
  private _paramsViewBatchCount = -1;
  /** 视锥 6 平面复用缓冲（24 floats；每次 `_visibleBatches` 重写）。 */
  private readonly _frustumPlanes = new Float32Array(24);
  /**
   * 可见批次复用数组（每次 `_visibleBatches` 先清空再填充）。
   * 调用方（`execute` / `debugStats`）只能当次调用内使用，不得跨帧持有引用。
   */
  private readonly _visibleScratch: PointCloudBatch[] = [];
  /** 每帧参数 CPU 打包缓冲（64 字节足够：仅 16 B flags）。 */
  private readonly _framePack: Float32Array<ArrayBuffer> =
    new Float32Array(new ArrayBuffer(POINT_CLOUD_FRAME_PARAMS_BYTES));

  /**
   * @param context      渲染上下文（只用 `device` / `deviceLost`）
   * @param gbuffer      G-Buffer pass：深度视图来源（只读挂载；每帧经 `getDepthView()` 现取）
   * @param cameraBuffer 共享相机 UBO（Scene 每帧上传，含 RTC 尾段与 TAA 抖动）
   * @param collection   点云批次集合（`scene.pointClouds`）
   * @param outputFormat 初始场景颜色目标格式
   */
  constructor(
    context: Context,
    gbuffer: GBufferPass,
    cameraBuffer: GPUBuffer,
    collection: PointCloudCollection,
    outputFormat: GPUTextureFormat,
  ) {
    this._context = context;
    this._gbuffer = gbuffer;
    this._cameraBuffer = cameraBuffer;
    this._collection = collection;
    this._outputFormat = outputFormat;
  }

  /** 幂等初始化：本 pass 的资源按需在首次 execute 建（空集合路径零资源）。 */
  prepare(): void { /* 资源在首次可见 execute 里惰性创建 */ }

  /** 记录本帧相机（视锥剔除 + 相机 UBO 由 Scene 统一上传）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /** 目标格式下发（同格式幂等；换格式后下次绘制按新键取 / 建管线）。 */
  setTargetFormat(format: GPUTextureFormat): void {
    this._outputFormat = format;
  }

  /** 线性目标下游是否还有色调映射 + gamma（缺省 true；postProcess 开且 toneMapping='none' 时 Scene 传 false）。 */
  setToneMapped(toneMapped: boolean): void {
    this._toneMapped = toneMapped;
  }

  /** 本帧可见批次统计（不建资源、不编码；无相机时按不剔除统计）。 */
  debugStats(): PointCloudPassStats {
    const visible = this._visibleBatches();
    let visiblePoints = 0;
    for (const batch of visible) visiblePoints += batch.pointCount;
    return { visibleBatches: visible.length, visiblePoints };
  }

  /**
   * @inheritdoc IPass
   * 设备丢失 / 已销毁 / 无相机 / 无可见批次 → 零命令。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (this._destroyed || this._context.deviceLost) return;
    const visible = this._visibleBatches();
    if (visible.length === 0) return;

    const device = this._context.device;
    this._ensureResources(visible.length, device);
    // 绘制管线在 beginRenderPass 之前取（pass 内不再建管线对象）
    const pipeline = this._getPipeline();

    // 每批参数：center hi/lo + params
    const pack = this._paramsPack as Float32Array<ArrayBuffer>;
    for (let i = 0; i < visible.length; i++) {
      const batch = visible[i];
      const base = Math.floor((i * POINT_CLOUD_PARAMS_STRIDE) / 4);
      const cx = batch.center.x;
      const cy = batch.center.y;
      const cz = batch.center.z;
      const hx = Math.fround(cx);
      const hy = Math.fround(cy);
      const hz = Math.fround(cz);
      pack[base] = hx; pack[base + 1] = hy; pack[base + 2] = hz; pack[base + 3] = 0;
      pack[base + 4] = cx - hx; pack[base + 5] = cy - hy; pack[base + 6] = cz - hz; pack[base + 7] = 0;
      pack[base + 8] = batch.pointSizePx;
      pack[base + 9] = batch.attenuation ? batch.baseResolutionMeters : 0;
      pack[base + 10] = batch.minPointSizePx;
      pack[base + 11] = batch.maxPointSizePx;
    }
    this._context.writeBuffer(
      this._batchParamsBuffer as GPUBuffer,
      0,
      this._paramsViewFor(visible.length),
    );

    // 每帧参数：线性目标标志
    this._framePack[0] = isLinearColorTarget(this._outputFormat) && this._toneMapped ? 1 : 0;
    this._framePack[1] = 0;
    this._framePack[2] = 0;
    this._framePack[3] = 0;
    this._context.writeBuffer(this._frameBuffer as GPUBuffer, 0, this._framePack);

    const pass = encoder.beginRenderPass({
      label: 'Point Cloud Pass',
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
      // 只读挂 GBuffer 深度（depthReadOnly 时不许给 depthLoadOp / depthStoreOp）
      depthStencilAttachment: {
        view: this._gbuffer.getDepthView(),
        depthReadOnly: true,
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this._cameraBindGroup as GPUBindGroup);
    pass.setBindGroup(2, this._frameBindGroup as GPUBindGroup);
    pass.setVertexBuffer(0, this._quadBuffer as GPUBuffer);
    pass.setIndexBuffer(this._indexBuffer as GPUBuffer, 'uint16');
    for (let i = 0; i < visible.length; i++) {
      const batch = visible[i];
      const instanceBuffer = batch.getInstanceBuffer();
      pass.setBindGroup(1, this._batchBindGroup as GPUBindGroup, [i * POINT_CLOUD_PARAMS_STRIDE]);
      pass.setVertexBuffer(1, instanceBuffer);
      pass.drawIndexed(QUAD_VERTEX_COUNT, batch.pointCount);
    }
    pass.end();
  }

  /** 释放全部 GPU 资源（`Scene.destroy` 调用）。之后 execute 静默早退；重复调用安全。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._quadBuffer?.destroy(); this._quadBuffer = null;
    this._indexBuffer?.destroy(); this._indexBuffer = null;
    this._frameBuffer?.destroy(); this._frameBuffer = null;
    this._batchParamsBuffer?.destroy(); this._batchParamsBuffer = null;
    this._cameraBGL = null;
    this._batchBGL = null;
    this._frameBGL = null;
    this._cameraBindGroup = null;
    this._frameBindGroup = null;
    this._batchBindGroup = null;
    this._shaderModule = null;
    this._paramsPack = null;
    this._paramsView = null;
    this._paramsViewBatchCount = -1;
    this._batchCapacity = 0;
    this._pipelines.clear();
    this._pipelineFormat = null;
    this._pipelineLinear = false;
    this._pipeline = null;
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * 可见批次：show 且有点，且在相机视锥内（无相机时不剔除）。
   *
   * 结果写入复用数组 `_visibleScratch`（不分配数组 / Frustum / Cartesian3）；
   * 下次调用会清空重写，调用方只能在当次调用内消费（`execute` / `debugStats` 均即刻用完）。
   */
  private _visibleBatches(): PointCloudBatch[] {
    const out = this._visibleScratch;
    out.length = 0;
    const batches = this._collection.list;
    if (batches.length === 0) return out;
    const camera = this._camera;
    if (!camera) {
      for (const batch of batches) {
        if (batch.show && batch.pointCount > 0) out.push(batch);
      }
      return out;
    }
    this._extractFrustumPlanes(camera.viewProjectionMatrix.values);
    for (const batch of batches) {
      if (!batch.show || batch.pointCount === 0) continue;
      if (this._sphereIntersectsFrustum(batch.center.x, batch.center.y, batch.center.z, batch.radius)) {
        out.push(batch);
      }
    }
    return out;
  }

  /**
   * 从 viewProj 矩阵（列主序）抽取 6 平面到 `_frustumPlanes`。
   * 与 `renderer/Frustum.ts` 的 `_extract` 逐式一致（同样的行 / 符号顺序、`Math.sqrt`
   * 归一化与 `len > 1e-12` 分支），保证剔除判定逐位不变；只是省掉每帧新建对象。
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

  /**
   * 保守球体视锥测试（逐式复刻 `Frustum.intersectsSphere`）：
   * 任一平面 `n·center + d < -radius` 判为锥外；对边界相等的输入结果与参考实现完全一致。
   */
  private _sphereIntersectsFrustum(x: number, y: number, z: number, radius: number): boolean {
    const planes = this._frustumPlanes;
    for (let i = 0; i < 6; i++) {
      const o = i * 4;
      const distance =
        planes[o] * x +
        planes[o + 1] * y +
        planes[o + 2] * z +
        planes[o + 3];
      if (distance < -radius) return false;
    }
    return true;
  }

  /**
   * 取本批次数对应的参数写视图（缓存复用）：批次数不变时返回同一 subarray，
   * 变化时重建。`_ensureResources` 重建 `_paramsPack` 时已同步清空缓存。
   */
  private _paramsViewFor(batchCount: number): Float32Array<ArrayBuffer> {
    if (this._paramsView === null || this._paramsViewBatchCount !== batchCount) {
      const pack = this._paramsPack as Float32Array<ArrayBuffer>;
      this._paramsView = pack.subarray(0, Math.ceil((batchCount * POINT_CLOUD_PARAMS_STRIDE) / 4));
      this._paramsViewBatchCount = batchCount;
    }
    return this._paramsView;
  }

  /** 线性输出：线性域目标（浮点 RT / *-srgb）+ 下游做色调映射（同 BackgroundPass 判据）。 */
  private _linearOutput(): boolean {
    return isLinearColorTarget(this._outputFormat) && this._toneMapped;
  }

  /** 共享资源（布局 / 绑定组 / quad / 索引 / 参数缓冲，按批次数扩容）按需创建。 */
  private _ensureResources(batchCount: number, device: GPUDevice): void {
    if (!this._shaderModule) {
      this._shaderModule = device.createShaderModule({ label: 'PointCloud.Module', code: POINT_CLOUD_WGSL });
    }
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    if (!this._cameraBGL) {
      this._cameraBGL = device.createBindGroupLayout({
        label: 'PointCloud.BGL.camera',
        entries: [{ binding: 0, visibility: VF, buffer: { type: 'uniform' } }],
      });
      this._cameraBindGroup = device.createBindGroup({
        label: 'PointCloud.BG.camera',
        layout: this._cameraBGL,
        entries: [{ binding: 0, resource: { buffer: this._cameraBuffer } }],
      });
    }
    if (!this._batchBGL) {
      this._batchBGL = device.createBindGroupLayout({
        label: 'PointCloud.BGL.batch',
        entries: [{ binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true } }],
      });
    }
    if (!this._frameBGL) {
      this._frameBGL = device.createBindGroupLayout({
        label: 'PointCloud.BGL.frame',
        entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
      });
      const frameBuffer = device.createBuffer({
        label: 'PointCloud.FrameParams',
        size: POINT_CLOUD_FRAME_PARAMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._frameBuffer = frameBuffer;
      this._frameBindGroup = device.createBindGroup({
        label: 'PointCloud.BG.frame',
        layout: this._frameBGL,
        entries: [{ binding: 0, resource: { buffer: frameBuffer } }],
      });
    }
    if (!this._quadBuffer) {
      const corners = new Float32Array(new ArrayBuffer(QUAD_CORNERS.length * 2 * 4));
      QUAD_CORNERS.forEach(([x, y], i) => { corners[i * 2] = x; corners[i * 2 + 1] = y; });
      this._quadBuffer = device.createBuffer({
        label: 'PointCloud.Quad',
        size: corners.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._quadBuffer, 0, corners);
    }
    if (!this._indexBuffer) {
      const indices = new Uint16Array(QUAD_VERTEX_COUNT);
      for (let i = 0; i < QUAD_VERTEX_COUNT; i++) indices[i] = i;
      this._indexBuffer = device.createBuffer({
        label: 'PointCloud.Indices',
        size: indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(this._indexBuffer, 0, indices);
    }
    if (batchCount > this._batchCapacity) {
      let capacity = Math.max(MIN_BATCH_CAPACITY, this._batchCapacity * 2);
      while (capacity < batchCount) capacity *= 2;
      this._batchCapacity = capacity;
      this._batchParamsBuffer?.destroy();
      const batchParamsBuffer = device.createBuffer({
        label: 'PointCloud.BatchParams',
        size: capacity * POINT_CLOUD_PARAMS_STRIDE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._batchParamsBuffer = batchParamsBuffer;
      this._batchBindGroup = device.createBindGroup({
        label: 'PointCloud.BG.batch',
        layout: this._batchBGL,
        entries: [{
          binding: 0,
          // uniform 绑定显式给 48 B：动态偏移按 256 B 走，缺省 size 会按整块缓冲校验越界
          resource: { buffer: batchParamsBuffer, offset: 0, size: POINT_CLOUD_PARAMS_STRUCT_BYTES },
        }],
      });
      this._paramsPack = new Float32Array(new ArrayBuffer(capacity * POINT_CLOUD_PARAMS_STRIDE));
      // 打包缓冲换了新对象：旧的 subarray 视图指向旧缓冲，必须失效
      this._paramsView = null;
      this._paramsViewBatchCount = -1;
    }
  }

  /** 绘制管线按 `${format}:${linear ? 1 : 0}` 缓存：深度只读不写、普通 alpha 混合、不剔除。 */
  private _getPipeline(): GPURenderPipeline {
    const format = this._outputFormat;
    const linear = this._linearOutput();
    const last = this._pipeline;
    if (last !== null && this._pipelineFormat === format && this._pipelineLinear === linear) {
      return last;
    }
    const key = `${format}:${linear ? 1 : 0}`;
    const cached = this._pipelines.get(key);
    if (cached) {
      this._pipeline = cached;
      this._pipelineFormat = format;
      this._pipelineLinear = linear;
      return cached;
    }
    const device = this._context.device;
    const module = this._shaderModule;
    if (!module || !this._cameraBGL || !this._batchBGL || !this._frameBGL) {
      throw new Error('PointCloudPass: 内部错误——共享资源未就绪');
    }
    const layout = device.createPipelineLayout({
      label: 'PointCloud.PipelineLayout',
      bindGroupLayouts: [this._cameraBGL, this._batchBGL, this._frameBGL],
    });
    const blend: GPUBlendState = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
    const pipeline = device.createRenderPipeline({
      label: 'PointCloudPipeline',
      layout,
      vertex: {
        module,
        entryPoint: 'vs_main',
        buffers: [
          {
            // slot 0：共享 quad（每顶点 corner）
            arrayStride: 8,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
          },
          {
            // slot 1：每实例 16 B（相对中心位置 float32x3 + rgba8 打包颜色 uint32）
            arrayStride: INSTANCE_BYTES,
            stepMode: 'instance',
            attributes: [
              { shaderLocation: 1, offset: 0, format: 'float32x3' },
              { shaderLocation: 2, offset: 12, format: 'uint32' },
            ],
          },
        ],
      },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format: this._outputFormat, blend }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });
    this._pipelines.set(key, pipeline);
    this._pipeline = pipeline;
    this._pipelineFormat = format;
    this._pipelineLinear = linear;
    return pipeline;
  }
}

export default PointCloudPass;
