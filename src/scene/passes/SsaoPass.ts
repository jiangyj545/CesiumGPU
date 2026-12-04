import { Context } from '../../renderer/Context';
import { Camera } from '../Camera';
import type { IPass } from './IPass';
import type { GBufferPass } from './GBufferPass';
import {
  CAMERA_UBO_SIZE,
  buildCameraRtcTail,
  writeCameraUniforms,
} from '../../renderer/CameraUniforms';
import { generateSsaoKernel, generateSsaoNoise } from '../../postprocessing/ScreenSpaceEffects';
import {
  SSAO_AO_FORMAT,
  SSAO_AO_WGSL,
  SSAO_DEFAULTS,
  SSAO_DENOISE_PARAMS_UBO_BYTES,
  SSAO_DENOISE_WGSL,
  SSAO_KERNEL_SAMPLES,
  SSAO_KERNEL_UBO_BYTES,
  SSAO_NOISE_SIZE,
  SSAO_PARAMS_UBO_BYTES,
  SSAO_RAW_FORMAT,
} from '../../shaders/SsaoShader';

/**
 * SSAO AO 纹理绑定（LightingPass.setSsaoSource 的入参契约）：`view` = 去噪后的 AO
 * 纹理（rgba8unorm：R = AO，G = 预览标志），`sampler` = 线性 clamp 采样器。
 * AO 纹理随画布尺寸重建 → `view` 身份变化；本对象仅在纹理重建时换新。
 */
export interface SsaoBinding {
  /** AO 纹理视图。 */
  view: GPUTextureView;
  /** 线性过滤 clamp-to-edge 采样器。 */
  sampler: GPUSampler;
}

/** SsaoPass / `scene.ssao` 的可调参数（米制；pass 内部换算成归一化 ECEF）。 */
export interface SsaoOptions {
  /** 采样半径（米，≥ 0）。楼根 / 楼间转角可见的尺度。 */
  radius?: number;
  /** 遮蔽强度倍率（0 = 不压暗，上限 4）。 */
  intensity?: number;
  /** 沿落点表面法线的深度偏置（米，≥ 0）：吸收 GBuffer 法线与光栅化面的倾斜误差。 */
  bias?: number;
  /** AO 预览：光照 pass 直接输出 AO 灰度。 */
  preview?: boolean;
  /** 去噪：视轴深度差高斯的 σ（按中心视轴深度的比例，默认 0.01）。 */
  denoiseDepthSigma?: number;
  /** 去噪：法线相似度权重幂（≥ 0.5，默认 4）。 */
  denoiseNormalPower?: number;
  /** 去噪：AO 相似度高斯的 σ（边缘保持，默认 0.2；越小越保边、越不平滑）。 */
  denoiseAoSigma?: number;
}

/** `scene.ssao` 配置对象：{@link SsaoOptions} + 总开关（默认关，零回归）。 */
export interface SsaoSettings extends SsaoOptions {
  /** 总开关。false = Scene 不建 pass、不喂 LightingPass（原管线逐字节不变）。 */
  enabled: boolean;
}

/** `scene.ssao` 的默认值（SSAO_DEFAULTS 单一来源 + enabled=false）。 */
export function createDefaultSsaoSettings(): SsaoSettings {
  return {
    enabled: false,
    radius: SSAO_DEFAULTS.radiusM,
    intensity: SSAO_DEFAULTS.intensity,
    bias: SSAO_DEFAULTS.biasM,
    preview: SSAO_DEFAULTS.preview,
  };
}

/** 噪声纹理上传行宽（字节）：writeTexture 多行拷贝要求 bytesPerRow 是 256 的倍数。 */
const NOISE_UPLOAD_BYTES_PER_ROW = 256;

/** 非有限 / 负数归零的下限工具（配置来自 UI 滑杆，按边界做防御）。 */
function finiteOr(v: number | undefined, fallback: number): number {
  return v !== undefined && Number.isFinite(v) ? v : fallback;
}

/**
 * SsaoPass - 屏幕空间环境光遮蔽（implements {@link IPass}）。
 *
 * 位置：GBufferPass 之后、LightingPass 之前（Scene.render 在 pass 循环里于 GBuffer
 * 执行后调用）。两个全屏 pass：
 *   1. AO（{@link SSAO_AO_WGSL}）：读 GBuffer 的 gDepth + gNormal，深度重建视图空间位置，
 *      32 核 × 4×4 旋转噪声半球采样，按「样本相对落点表面沿法线的高度」判遮蔽 → rawAO（r8unorm）；
 *   2. 去噪（{@link SSAO_DENOISE_WGSL}）：4×4 双边滤波（深度差高斯 × 法线相似度 × AO 相似度）
 *      → AO 纹理（rgba8unorm：R = AO，G = 预览标志）。
 * LightingPass 经 {@link binding} 以组 3 binding 9/10 采样，把 AO 乘到环境光项上。
 *
 * 资源惰性：构造不碰 device 之外的任何东西，`prepare()` 幂等建管线 / UBO / 噪声
 * 纹理；RT 尺寸跟随 `context.drawingBufferWidth/Height`（每帧比对，变化即重建，
 * `resize` 只是提前标记）；GBuffer 纹理重建（view 身份变化）时重建采样 bind group。
 */
export class SsaoPass implements IPass {
  readonly label = 'SsaoPass';

  private readonly _context: Context;
  private readonly _gbufferPass: GBufferPass;

  private _paramsUBO: GPUBuffer | null = null;
  private _kernelUBO: GPUBuffer | null = null;
  private _denoiseUBO: GPUBuffer | null = null;
  private _cameraUBO: GPUBuffer | null = null;
  private _noiseTexture: GPUTexture | null = null;
  private _noiseView: GPUTextureView | null = null;
  private _rawTexture: GPUTexture | null = null;
  private _rawView: GPUTextureView | null = null;
  private _aoTexture: GPUTexture | null = null;
  private _aoView: GPUTextureView | null = null;
  private _sampler: GPUSampler | null = null;

  private _aoPipeline: GPURenderPipeline | null = null;
  private _denoisePipeline: GPURenderPipeline | null = null;
  private _aoBGL0: GPUBindGroupLayout | null = null;
  private _aoBGL1: GPUBindGroupLayout | null = null;
  private _dnBGL0: GPUBindGroupLayout | null = null;
  private _dnBGL1: GPUBindGroupLayout | null = null;
  private _aoBG0: GPUBindGroup | null = null;
  private _aoBG1: GPUBindGroup | null = null;
  private _dnBG0: GPUBindGroup | null = null;
  private _dnBG1: GPUBindGroup | null = null;

  /** 当前 RT 尺寸（0 = 尚未创建；resize 置 −1 强制下帧按 drawingBuffer 重建）。 */
  private _width = 0;
  private _height = 0;
  /** 上次建 bind group 时的 GBuffer 深度 view 身份（纹理重建即不同）。 */
  private _lastDepthView: GPUTextureView | null = null;
  private _binding: SsaoBinding | null = null;

  private _radiusM: number = SSAO_DEFAULTS.radiusM;
  private _intensity: number = SSAO_DEFAULTS.intensity;
  private _biasM: number = SSAO_DEFAULTS.biasM;
  private _preview: boolean = SSAO_DEFAULTS.preview;
  private _denoiseDepthSigma: number = SSAO_DEFAULTS.denoiseDepthSigma;
  private _denoiseNormalPower: number = SSAO_DEFAULTS.denoiseNormalPower;
  private _denoiseAoSigma: number = SSAO_DEFAULTS.denoiseAoSigma;
  /** destroy 后置位：prepare / binding / execute 不再分配（防 destroy 后被访问而复活泄漏）。 */
  private _destroyed = false;

  private readonly _paramsData = new Float32Array(SSAO_PARAMS_UBO_BYTES / 4);
  private readonly _denoiseData = new Float32Array(SSAO_DENOISE_PARAMS_UBO_BYTES / 4);

  constructor(context: Context, gbufferPass: GBufferPass) {
    this._context = context;
    this._gbufferPass = gbufferPass;
  }

  /**
   * 更新参数（Scene.render 每帧同步 `scene.ssao`）。非有限值回退默认，负值钳 0；
   * 去噪法线幂下限 0.5（避免 pow(0, 0)）。只存值——UBO 在 execute 时写。
   */
  setOptions(options: SsaoOptions): void {
    this._radiusM = Math.max(0, finiteOr(options.radius, this._radiusM));
    this._intensity = Math.min(4, Math.max(0, finiteOr(options.intensity, this._intensity)));
    this._biasM = Math.max(0, finiteOr(options.bias, this._biasM));
    this._preview = options.preview ?? this._preview;
    this._denoiseDepthSigma = Math.max(1e-6, finiteOr(options.denoiseDepthSigma, this._denoiseDepthSigma));
    this._denoiseNormalPower = Math.max(0.5, finiteOr(options.denoiseNormalPower, this._denoiseNormalPower));
    this._denoiseAoSigma = Math.max(0.05, finiteOr(options.denoiseAoSigma, this._denoiseAoSigma));
  }

  /** 每帧相机 UBO（含 RTC 尾段；AO pass 读 view / proj 重建视图空间位置与线性深度）。 */
  updateCamera(camera: Camera): void {
    if (this._destroyed) return;
    this.prepare();
    if (!this._cameraUBO) return;
    const data = new Float32Array(CAMERA_UBO_SIZE / 4);
    const rtcTail = buildCameraRtcTail(camera);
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
    this._context.writeBuffer(this._cameraUBO, 0, data);
  }

  /** 幂等初始化：UBO / 噪声纹理 / 采样器 / BGL / 两条管线。RT 与依赖 GBuffer view 的 bind group 延后到 execute。 */
  prepare(): void {
    if (this._destroyed || this._aoPipeline) return;
    const device = this._context.device;
    const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    this._paramsUBO = device.createBuffer({
      label: 'SsaoPass.ParamsUBO', size: SSAO_PARAMS_UBO_BYTES, usage: UNIFORM,
    });
    this._kernelUBO = device.createBuffer({
      label: 'SsaoPass.KernelUBO', size: SSAO_KERNEL_UBO_BYTES, usage: UNIFORM,
    });
    this._denoiseUBO = device.createBuffer({
      label: 'SsaoPass.DenoiseUBO', size: SSAO_DENOISE_PARAMS_UBO_BYTES, usage: UNIFORM,
    });
    this._cameraUBO = device.createBuffer({
      label: 'SsaoPass.CameraUBO', size: CAMERA_UBO_SIZE, usage: UNIFORM,
    });
    // 采样核只写一次（常量）
    this._context.writeBuffer(this._kernelUBO, 0, generateSsaoKernel(SSAO_KERNEL_SAMPLES));

    // 4×4 旋转噪声（cosφ, sinφ, 0, 1）：rgba32float，行宽按 256 B 对齐填充后上传
    this._noiseTexture = device.createTexture({
      label: 'SsaoPass.Noise',
      size:  { width: SSAO_NOISE_SIZE, height: SSAO_NOISE_SIZE },
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._noiseView = this._noiseTexture.createView({ label: 'SsaoPass.NoiseView' });
    const noise = generateSsaoNoise(SSAO_NOISE_SIZE);
    const rowFloats = NOISE_UPLOAD_BYTES_PER_ROW / 4;
    const upload = new Float32Array(SSAO_NOISE_SIZE * rowFloats);
    for (let row = 0; row < SSAO_NOISE_SIZE; row++) {
      upload.set(noise.subarray(row * SSAO_NOISE_SIZE * 4, (row + 1) * SSAO_NOISE_SIZE * 4), row * rowFloats);
    }
    device.queue.writeTexture(
      { texture: this._noiseTexture },
      upload,
      { bytesPerRow: NOISE_UPLOAD_BYTES_PER_ROW, rowsPerImage: SSAO_NOISE_SIZE },
      { width: SSAO_NOISE_SIZE, height: SSAO_NOISE_SIZE, depthOrArrayLayers: 1 },
    );

    this._sampler = device.createSampler({
      label:         'SsaoPass.LinearClamp',
      magFilter:     'linear',
      minFilter:     'linear',
      addressModeU:  'clamp-to-edge',
      addressModeV:  'clamp-to-edge',
    });

    const FRAG = GPUShaderStage.FRAGMENT;
    const uniformEntries = (count: number): GPUBindGroupLayoutEntry[] =>
      Array.from({ length: count }, (_, binding) => ({ binding, visibility: FRAG, buffer: { type: 'uniform' } }));
    // AO 组 1：gNormal（rgba16float，可过滤）、gDepth（depth32float）、噪声（rgba32float，不可过滤）
    this._aoBGL0 = device.createBindGroupLayout({ label: 'SsaoPass.AO.BGL0', entries: uniformEntries(3) });
    this._aoBGL1 = device.createBindGroupLayout({
      label: 'SsaoPass.AO.BGL1',
      entries: [
        { binding: 0, visibility: FRAG, texture: { sampleType: 'float' } },
        { binding: 1, visibility: FRAG, texture: { sampleType: 'depth' } },
        { binding: 2, visibility: FRAG, texture: { sampleType: 'unfilterable-float' } },
      ],
    });
    // 去噪组 1：rawAO（r8unorm）、gDepth、gNormal
    this._dnBGL0 = device.createBindGroupLayout({ label: 'SsaoPass.Denoise.BGL0', entries: uniformEntries(2) });
    this._dnBGL1 = device.createBindGroupLayout({
      label: 'SsaoPass.Denoise.BGL1',
      entries: [
        { binding: 0, visibility: FRAG, texture: { sampleType: 'float' } },
        { binding: 1, visibility: FRAG, texture: { sampleType: 'depth' } },
        { binding: 2, visibility: FRAG, texture: { sampleType: 'float' } },
      ],
    });

    const aoModule = device.createShaderModule({ code: SSAO_AO_WGSL, label: 'SsaoPass.AO' });
    this._aoPipeline = device.createRenderPipeline({
      label:  'SsaoPass.AOPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._aoBGL0, this._aoBGL1] }),
      vertex:   { module: aoModule, entryPoint: 'vs_main' },
      fragment: {
        module:  aoModule,
        entryPoint: 'fs_ao',
        targets: [{ format: SSAO_RAW_FORMAT }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const dnModule = device.createShaderModule({ code: SSAO_DENOISE_WGSL, label: 'SsaoPass.Denoise' });
    this._denoisePipeline = device.createRenderPipeline({
      label:  'SsaoPass.DenoisePipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._dnBGL0, this._dnBGL1] }),
      vertex:   { module: dnModule, entryPoint: 'vs_main' },
      fragment: {
        module:  dnModule,
        entryPoint: 'fs_denoise',
        targets: [{ format: SSAO_AO_FORMAT }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
  }

  /** AO 纹理 + 采样器（喂 LightingPass.setSsaoSource）；destroy 后或 prepare 未完成时 null。 */
  get binding(): SsaoBinding | null {
    if (this._destroyed) return null;
    this.prepare();
    if (!this._sampler) return null;
    this._ensureTargets();
    return this._binding;
  }

  /**
   * IPass：画布尺寸变化。只标记——RT 在下一帧 execute 时按 drawingBuffer 实际尺寸
   * 重建（VideoRecorder 等不经 Scene.resize 的 canvas 改尺寸也能跟上）。
   */
  resize(_width: number, _height: number): void {
    this._width = -1;
  }

  /**
   * IPass：执行 AO + 去噪两个 render pass（自持 RT，`_target` 忽略；`_time` 未用）。
   * 调用前应由 Scene 先 `updateCamera`（相机 UBO）与 `setOptions`。
   */
  execute(encoder: GPUCommandEncoder, _target?: GPUTextureView, _time?: number): void {
    if (this._destroyed) return;
    this.prepare();
    this._ensureTargets();
    this._syncBindGroups();
    if (!this._aoPipeline || !this._denoisePipeline || !this._aoBG0 || !this._aoBG1 ||
        !this._dnBG0 || !this._dnBG1 || !this._rawView || !this._aoView) {
      console.warn('SsaoPass.execute: not prepared yet');
      return;
    }
    this._writeParams();

    const aoPass = encoder.beginRenderPass({
      label: 'SSAO AO Pass',
      colorAttachments: [{
        view: this._rawView,
        clearValue: { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }, // 1 = 不遮蔽
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    aoPass.setPipeline(this._aoPipeline);
    aoPass.setBindGroup(0, this._aoBG0);
    aoPass.setBindGroup(1, this._aoBG1);
    aoPass.draw(3);
    aoPass.end();

    const dnPass = encoder.beginRenderPass({
      label: 'SSAO Denoise Pass',
      colorAttachments: [{
        view: this._aoView,
        clearValue: { r: 1.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    dnPass.setPipeline(this._denoisePipeline);
    dnPass.setBindGroup(0, this._dnBG0);
    dnPass.setBindGroup(1, this._dnBG1);
    dnPass.draw(3);
    dnPass.end();
  }

  /** 释放全部 GPU 资源；调用后本 pass 不可再用（prepare / binding / execute 均不再分配）。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._destroyTargets();
    this._noiseTexture?.destroy();
    this._noiseTexture = null;
    this._noiseView = null;
    this._paramsUBO?.destroy();
    this._kernelUBO?.destroy();
    this._denoiseUBO?.destroy();
    this._cameraUBO?.destroy();
    this._paramsUBO = null;
    this._kernelUBO = null;
    this._denoiseUBO = null;
    this._cameraUBO = null;
    this._aoPipeline = null;
    this._denoisePipeline = null;
    this._aoBGL0 = this._aoBGL1 = this._dnBGL0 = this._dnBGL1 = null;
    this._aoBG0 = this._aoBG1 = this._dnBG0 = this._dnBG1 = null;
    this._binding = null;
    this._lastDepthView = null;
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /** RT 尺寸跟随 drawingBuffer（每帧比对）；重建后 raw / AO view 身份变化，采样 bind group 失效。 */
  private _ensureTargets(): void {
    const w = Math.max(1, Math.floor(this._context.drawingBufferWidth || 1));
    const h = Math.max(1, Math.floor(this._context.drawingBufferHeight || 1));
    if (this._aoTexture && this._rawTexture && this._width === w && this._height === h) return;
    this._destroyTargets();
    const device = this._context.device;
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this._rawTexture = device.createTexture({
      label: 'SsaoPass.RawAO', size: { width: w, height: h }, format: SSAO_RAW_FORMAT, usage,
    });
    this._rawView = this._rawTexture.createView({ label: 'SsaoPass.RawAOView' });
    this._aoTexture = device.createTexture({
      label: 'SsaoPass.AO', size: { width: w, height: h }, format: SSAO_AO_FORMAT, usage,
    });
    this._aoView = this._aoTexture.createView({ label: 'SsaoPass.AOView' });
    this._width = w;
    this._height = h;
    this._binding = this._sampler ? { view: this._aoView, sampler: this._sampler } : null;
    this._dnBG1 = null;
  }

  private _destroyTargets(): void {
    this._rawTexture?.destroy();
    this._aoTexture?.destroy();
    this._rawTexture = null;
    this._rawView = null;
    this._aoTexture = null;
    this._aoView = null;
  }

  /** 依赖 GBuffer view / RT view 的 bind group：任一身份变化即重建（组 0 的 UBO 身份恒定）。 */
  private _syncBindGroups(): void {
    if (!this._aoPipeline || !this._denoisePipeline) return;
    const device = this._context.device;
    if (!this._aoBG0 && this._aoBGL0 && this._paramsUBO && this._kernelUBO && this._cameraUBO) {
      this._aoBG0 = device.createBindGroup({
        label: 'SsaoPass.AO.BG0',
        layout: this._aoBGL0,
        entries: [
          { binding: 0, resource: { buffer: this._paramsUBO } },
          { binding: 1, resource: { buffer: this._kernelUBO } },
          { binding: 2, resource: { buffer: this._cameraUBO } },
        ],
      });
    }
    if (!this._dnBG0 && this._dnBGL0 && this._denoiseUBO && this._cameraUBO) {
      this._dnBG0 = device.createBindGroup({
        label: 'SsaoPass.Denoise.BG0',
        layout: this._dnBGL0,
        entries: [
          { binding: 0, resource: { buffer: this._denoiseUBO } },
          { binding: 1, resource: { buffer: this._cameraUBO } },
        ],
      });
    }
    const gb = this._gbufferPass.textures;
    if (gb.depthView !== this._lastDepthView) {
      this._lastDepthView = gb.depthView;
      this._aoBG1 = null;
      this._dnBG1 = null;
    }
    if (!this._aoBG1 && this._aoBGL1 && gb.normalView && gb.depthView && this._noiseView) {
      this._aoBG1 = device.createBindGroup({
        label: 'SsaoPass.AO.BG1',
        layout: this._aoBGL1,
        entries: [
          { binding: 0, resource: gb.normalView },
          { binding: 1, resource: gb.depthView },
          { binding: 2, resource: this._noiseView },
        ],
      });
    }
    if (!this._dnBG1 && this._dnBGL1 && this._rawView && gb.depthView && gb.normalView) {
      this._dnBG1 = device.createBindGroup({
        label: 'SsaoPass.Denoise.BG1',
        layout: this._dnBGL1,
        entries: [
          { binding: 0, resource: this._rawView },
          { binding: 1, resource: gb.depthView },
          { binding: 2, resource: gb.normalView },
        ],
      });
    }
  }

  /** 每帧写 params / denoise UBO：米 → 归一化 ECEF（÷ EARTH_SCALE），屏幕尺寸取 RT。 */
  private _writeParams(): void {
    if (!this._paramsUBO || !this._denoiseUBO) return;
    const S = Camera.EARTH_SCALE;
    const p = this._paramsData;
    p[0] = this._radiusM / S;
    p[1] = this._biasM / S;
    p[2] = this._intensity;
    p[3] = SSAO_KERNEL_SAMPLES;
    p[4] = this._width;
    p[5] = this._height;
    p[6] = 1 / this._width;
    p[7] = 1 / this._height;
    this._context.writeBuffer(this._paramsUBO, 0, p);

    const d = this._denoiseData;
    d[0] = this._denoiseDepthSigma;
    d[1] = this._denoiseNormalPower;
    d[2] = this._preview ? 1 : 0;
    d[3] = this._denoiseAoSigma;
    d[4] = p[4];
    d[5] = p[5];
    d[6] = p[6];
    d[7] = p[7];
    this._context.writeBuffer(this._denoiseUBO, 0, d);
  }
}

export default SsaoPass;
