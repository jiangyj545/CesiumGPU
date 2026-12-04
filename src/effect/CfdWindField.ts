import { LBM_D2Q9_STEP_WGSL, CFD_SLICE_RENDER_WGSL, cfdMacroStride, cfdMacroBytesPerRow } from '../shaders/LbmComputeShader';
import { CfdGeoSlice, type CfdGeoSliceOptions } from '../effect/CfdGeoSlice';
import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';

const EX = [0, 1, 0, -1, 0, 1, -1, -1, 1] as const;
const EY = [0, 0, 1, 0, -1, 1, 1, -1, -1] as const;
const W = [
  4 / 9,
  1 / 9, 1 / 9, 1 / 9, 1 / 9,
  1 / 36, 1 / 36, 1 / 36, 1 / 36,
] as const;
const OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6] as const;

/** 贴地切片的经纬度矩形（度）。 */
export interface CfdGeoBounds {
  west: number;
  south: number;
  east: number;
  north: number;
}

/** 矩形障碍物（格子索引闭区间，格子坐标 x 向东 / y 向北）。 */
export interface CfdObstacleBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface LbmSolverOptions {
  nx?: number;
  ny?: number;
  /** BGK 松弛时间 τ（须 > 0.52 以保证数值稳定）。Default: 0.65 */
  tau?: number;
  /** 入口 X 速度（格子单位，<= 0.15）。Default: 0.08 */
  inletUx?: number;
  /** 入口 Y 速度（格子单位）。Default: 0 */
  inletUy?: number;
  /** 是否开启全周期封闭盒（用于严格质量守恒测试）。Default: false */
  periodic?: boolean;
}

export interface LbmMacroscopicField {
  nx: number;
  ny: number;
  density: Float32Array;
  ux: Float32Array;
  uy: Float32Array;
  speed: Float32Array;
  vorticity: Float32Array;
  totalMass: number;
  maxSpeed: number;
}

function feqD2Q9(q: number, rho: number, ux: number, uy: number): number {
  const cu = EX[q] * ux + EY[q] * uy;
  const u2 = ux * ux + uy * uy;
  return W[q] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * u2);
}

/**
 * 确定性 D2Q9 格子玻尔兹曼（LBM）CPU 参考求解器：
 * 用于城市绕流 CFD 仿真验证、无 WebGPU 回退计算与质量守恒单测。
 */
export class LbmCpuSolver {
  readonly nx: number;
  readonly ny: number;
  tau: number;
  inletUx: number;
  inletUy: number;
  periodic: boolean;

  readonly solidMask: Uint8Array;
  private _fA: Float32Array<ArrayBuffer>;
  private _fB: Float32Array<ArrayBuffer>;
  private _stepCount = 0;

  constructor(options?: LbmSolverOptions) {
    const nx = Math.max(8, Math.min(256, Math.floor(options?.nx ?? 64)));
    const ny = Math.max(8, Math.min(256, Math.floor(options?.ny ?? 32)));
    const tau = options?.tau ?? 0.65;
    if (!Number.isFinite(tau) || tau <= 0.52) {
      throw new Error(`LbmCpuSolver: tau must be > 0.52 for numerical stability, got ${tau}`);
    }
    this.nx = nx;
    this.ny = ny;
    this.tau = tau;
    this.inletUx = Math.max(-0.15, Math.min(0.15, options?.inletUx ?? 0.08));
    this.inletUy = Math.max(-0.15, Math.min(0.15, options?.inletUy ?? 0));
    this.periodic = options?.periodic ?? false;

    this.solidMask = new Uint8Array(nx * ny);
    this._fA = new Float32Array(nx * ny * 9);
    this._fB = new Float32Array(nx * ny * 9);
    this.reset();
  }

  get stepCount(): number {
    return this._stepCount;
  }

  /** 将流场重置为均匀平衡态。 */
  reset(): void {
    this._stepCount = 0;
    const total = this.nx * this.ny;
    for (let i = 0; i < total; i++) {
      const base = i * 9;
      const ux = this.solidMask[i] ? 0 : this.inletUx;
      const uy = this.solidMask[i] ? 0 : this.inletUy;
      for (let q = 0; q < 9; q++) {
        const v = feqD2Q9(q, 1.0, ux, uy);
        this._fA[base + q] = v;
        this._fB[base + q] = v;
      }
    }
  }

  /** 添加矩形建筑障碍物（格子索引闭区间）。 */
  addBoxObstacle(x0: number, y0: number, x1: number, y1: number): void {
    const minX = Math.max(0, Math.min(this.nx - 1, Math.floor(Math.min(x0, x1))));
    const maxX = Math.max(0, Math.min(this.nx - 1, Math.floor(Math.max(x0, x1))));
    const minY = Math.max(0, Math.min(this.ny - 1, Math.floor(Math.min(y0, y1))));
    const maxY = Math.max(0, Math.min(this.ny - 1, Math.floor(Math.max(y0, y1))));
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const idx = y * this.nx + x;
        this.solidMask[idx] = 1;
        const base = idx * 9;
        for (let q = 0; q < 9; q++) {
          this._fA[base + q] = W[q];
          this._fB[base + q] = W[q];
        }
      }
    }
  }

  /**
   * 批量替换全部障碍物：`solidMask` 先清零、再取 `boxes` 的并集（闭区间，
   * 越界钳到网格内，与 `addBoxObstacle` 同一规则）；固壁格分布函数置为静止
   * 平衡 W[q]，流体格不动——**不**重置流场，调用方（`CfdWindField.setObstacles`）
   * 决定是否 `reset()` 并重传 GPU。空数组 = 清空全部障碍物。
   */
  setObstacles(boxes: readonly CfdObstacleBox[]): void {
    this.solidMask.fill(0);
    for (const b of boxes) this._markBox(b.x0, b.y0, b.x1, b.y1);
    for (let i = 0; i < this.solidMask.length; i++) {
      if (!this.solidMask[i]) continue;
      const base = i * 9;
      for (let q = 0; q < 9; q++) {
        this._fA[base + q] = W[q];
        this._fB[base + q] = W[q];
      }
    }
  }

  private _markBox(x0: number, y0: number, x1: number, y1: number): void {
    const minX = Math.max(0, Math.min(this.nx - 1, Math.floor(Math.min(x0, x1))));
    const maxX = Math.max(0, Math.min(this.nx - 1, Math.floor(Math.max(x0, x1))));
    const minY = Math.max(0, Math.min(this.ny - 1, Math.floor(Math.min(y0, y1))));
    const maxY = Math.max(0, Math.min(this.ny - 1, Math.floor(Math.max(y0, y1))));
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        this.solidMask[y * this.nx + x] = 1;
      }
    }
  }

  /** 推进 `steps` 个 LBM 碰撞-迁移时间步。 */
  step(steps: number = 1): void {
    const nSteps = Math.max(0, Math.floor(steps));
    const nx = this.nx;
    const ny = this.ny;
    const omega = 1.0 / Math.max(0.52, this.tau);

    for (let s = 0; s < nSteps; s++) {
      const fIn = this._fA;
      const fOut = this._fB;

      // 1) Streaming（含固壁反弹）
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const idx = y * nx + x;
          const base = idx * 9;
          if (this.solidMask[idx]) {
            for (let q = 0; q < 9; q++) fOut[base + q] = fIn[base + OPP[q]];
            continue;
          }

          for (let q = 0; q < 9; q++) {
            const sx = (x - EX[q] + nx) % nx;
            const sy = (y - EY[q] + ny) % ny;
            const sIdx = sy * nx + sx;
            if (this.solidMask[sIdx]) {
              fOut[base + q] = fIn[base + OPP[q]];
            } else {
              fOut[base + q] = fIn[sIdx * 9 + q];
            }
          }
        }
      }

      // 2) 非周期边界条件（西入口恒定风速、东出口零梯度）
      if (!this.periodic) {
        for (let y = 0; y < ny; y++) {
          const inIdx = y * nx;
          if (!this.solidMask[inIdx]) {
            const b = inIdx * 9;
            for (let q = 0; q < 9; q++) {
              fOut[b + q] = feqD2Q9(q, 1.0, this.inletUx, this.inletUy);
            }
          }
          const outIdx = y * nx + (nx - 1);
          const prevIdx = y * nx + (nx - 2);
          if (!this.solidMask[outIdx] && !this.solidMask[prevIdx]) {
            const bOut = outIdx * 9;
            const bPrev = prevIdx * 9;
            for (let q = 0; q < 9; q++) fOut[bOut + q] = fOut[bPrev + q];
          }
        }
      }

      // 3) BGK Collision
      for (let i = 0; i < nx * ny; i++) {
        if (this.solidMask[i]) continue;
        const base = i * 9;
        let rho = 0;
        let ux = 0;
        let uy = 0;
        for (let q = 0; q < 9; q++) {
          const fq = fOut[base + q];
          rho += fq;
          ux += EX[q] * fq;
          uy += EY[q] * fq;
        }
        const safeRho = Math.max(0.2, rho);
        ux /= safeRho;
        uy /= safeRho;
        for (let q = 0; q < 9; q++) {
          fOut[base + q] += omega * (feqD2Q9(q, safeRho, ux, uy) - fOut[base + q]);
        }
      }

      // Swap buffers
      this._fA = fOut;
      this._fB = fIn;
      this._stepCount++;
    }
  }

  /** 计算宏观密度、速度向量、速率、涡度与总质量。 */
  computeMacroscopic(): LbmMacroscopicField {
    const nx = this.nx;
    const ny = this.ny;
    const total = nx * ny;
    const density = new Float32Array(total);
    const ux = new Float32Array(total);
    const uy = new Float32Array(total);
    const speed = new Float32Array(total);
    const vorticity = new Float32Array(total);

    let totalMass = 0;
    let maxSpeed = 0;

    for (let i = 0; i < total; i++) {
      if (this.solidMask[i]) {
        density[i] = 1;
        continue;
      }
      const base = i * 9;
      let rho = 0;
      let vx = 0;
      let vy = 0;
      for (let q = 0; q < 9; q++) {
        const fq = this._fA[base + q];
        rho += fq;
        vx += EX[q] * fq;
        vy += EY[q] * fq;
      }
      const safeRho = Math.max(1e-6, rho);
      const uxi = vx / safeRho;
      const uyi = vy / safeRho;
      const spd = Math.hypot(uxi, uyi);
      density[i] = rho;
      ux[i] = uxi;
      uy[i] = uyi;
      speed[i] = spd;
      totalMass += rho;
      if (spd > maxSpeed) maxSpeed = spd;
    }

    // 中心差分涡度 ω = ∂uy/∂x - ∂ux/∂y
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 1; x < nx - 1; x++) {
        const idx = y * nx + x;
        if (this.solidMask[idx]) continue;
        const duyDx = 0.5 * (uy[idx + 1] - uy[idx - 1]);
        const duxDy = 0.5 * (ux[idx + nx] - ux[idx - nx]);
        vorticity[idx] = duyDx - duxDy;
      }
    }

    return { nx, ny, density, ux, uy, speed, vorticity, totalMass, maxSpeed };
  }

  getDistributionBuffer(): Float32Array<ArrayBuffer> {
    return this._fA;
  }

  /**
   * 按 GPU `_bufMacro` 的行距布局打包宏观场（每格 vec4 = 密度, ux, uy, 固壁标记），
   * 公式与 `LBM_D2Q9_STEP_WGSL` 一致（safeRho = max(0.2, ρ)、速度钳 ±0.25）——
   * CPU 参考与 compute 输出同布局，供首帧上传 / 单测对账。行尾按 stride 填 0。
   */
  packMacroscopic(out?: Float32Array<ArrayBuffer>): Float32Array<ArrayBuffer> {
    const nx = this.nx;
    const ny = this.ny;
    const stride = cfdMacroStride(nx);
    const dst = out ?? new Float32Array(stride * ny * 4);
    const f = this._fA;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = y * nx + x;
        const o = (y * stride + x) * 4;
        if (this.solidMask[i]) {
          dst[o] = 1;
          dst[o + 1] = 0;
          dst[o + 2] = 0;
          dst[o + 3] = 1;
          continue;
        }
        const base = i * 9;
        let rho = 0;
        let mx = 0;
        let my = 0;
        for (let q = 0; q < 9; q++) {
          const fq = f[base + q];
          rho += fq;
          mx += EX[q] * fq;
          my += EY[q] * fq;
        }
        const safeRho = Math.max(0.2, rho);
        dst[o] = safeRho;
        dst[o + 1] = Math.max(-0.25, Math.min(0.25, mx / safeRho));
        dst[o + 2] = Math.max(-0.25, Math.min(0.25, my / safeRho));
        dst[o + 3] = 0;
      }
    }
    return dst;
  }
}

export interface CfdWindFieldOptions extends LbmSolverOptions {
  /** 每渲染帧执行的 LBM 子步数。Default: 4 */
  substepsPerFrame?: number;
  /** 切片透明度。Default: 0.55 */
  opacity?: number;
  /** 速度色带缩放倍率。Default: 8 */
  speedScale?: number;
  /**
   * 是否绘制全屏切片（旧路径）。Default: true。置 false 时每帧只跑 compute
   * （宏观场写 `_bufMacro`），由 `CfdGeoSlice` 贴地显示——`show=false` 会让
   * EffectManager 整体跳过 execute、compute 也停，所以不能用它来关全屏。
   */
  fullscreenSlice?: boolean;
}

/**
 * CfdWindField - WebGPU Compute 实时 CFD 风场绕流特效（支持无 GPU 回退 CPU 求解）。
 */
export class CfdWindField implements IPass, TargetFormatAware {
  readonly label = 'CfdWindField';
  show = true;

  /** 是否绘制全屏切片（见 {@link CfdWindFieldOptions.fullscreenSlice}）。 */
  fullscreenSlice: boolean;

  readonly cpuSolver: LbmCpuSolver;
  substepsPerFrame: number;
  opacity: number;
  speedScale: number;

  private readonly _context: Context | null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _computePipeline: GPUComputePipeline | null = null;
  private _renderPipeline: GPURenderPipeline | null = null;
  private _bufF0: GPUBuffer | null = null;
  private _bufF1: GPUBuffer | null = null;
  private _bufSolid: GPUBuffer | null = null;
  private _bufMacro: GPUBuffer | null = null;
  private _bufComputeUbo: GPUBuffer | null = null;
  private _bufRenderUbo: GPUBuffer | null = null;
  private _computeBg0: GPUBindGroup | null = null;
  private _computeBg1: GPUBindGroup | null = null;
  private _renderBg: GPUBindGroup | null = null;
  private _ping = 0;

  constructor(context: Context | null, options?: CfdWindFieldOptions) {
    this._context = context;
    if (context?.preferredFormat) {
      this._targetFormat = context.preferredFormat;
    }
    this.cpuSolver = new LbmCpuSolver(options);
    this.substepsPerFrame = Math.max(1, Math.min(16, Math.floor(options?.substepsPerFrame ?? 4)));
    this.opacity = options?.opacity ?? 0.55;
    this.speedScale = options?.speedScale ?? 8.0;
    this.fullscreenSlice = options?.fullscreenSlice ?? true;
  }

  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._targetFormat) return;
    this._targetFormat = format;
    this._renderPipeline = null;
  }

  /** `_bufMacro` 行距（每行多少个 vec4；行尾填充不读）。 */
  get macroStride(): number {
    return cfdMacroStride(this.cpuSolver.nx);
  }

  /** `_bufMacro` 一行的字节数（= 256 对齐后的 `bytesPerRow`）。 */
  get macroBytesPerRow(): number {
    return cfdMacroBytesPerRow(this.cpuSolver.nx);
  }

  /** 宏观场 storage buffer（`COPY_SRC`，`CfdGeoSlice` 拷纹理的源）；无 GPU 时 null。 */
  get macroBuffer(): GPUBuffer | null {
    return this._bufMacro;
  }

  /**
   * 批量替换障碍物：solidMask 先清零再取 `boxes` 并集 → 重置分布函数 →
   * 立即重传 `_bufSolid` / `_bufF0` / `_bufF1`（GPU 尚未 prepare 时下次 prepare
   * 自然读到新状态）。ping-pong 归零。
   */
  setObstacles(boxes: readonly CfdObstacleBox[]): void {
    this.cpuSolver.setObstacles(boxes);
    this.cpuSolver.reset();
    this._ping = 0;
    const device = this._context?.device;
    if (!device) return;
    if (this._bufSolid) {
      device.queue.writeBuffer(this._bufSolid, 0, new Uint32Array(this.cpuSolver.solidMask));
    }
    const dist = this.cpuSolver.getDistributionBuffer();
    if (this._bufF0) device.queue.writeBuffer(this._bufF0, 0, dist);
    if (this._bufF1) device.queue.writeBuffer(this._bufF1, 0, dist);
  }

  /**
   * 把 `_bufMacro` 拷进 `texture`（须 rgba32float、尺寸 [nx, ny, 1]——纹素 16 B 与
   * vec4<f32> 同布局，`copyBufferToTexture` 不做格式转换）：同一 encoder 内排在
   * compute 之后即读到本帧结果。返回 false = 无 GPU 源（未拷）。
   */
  copyMacroToTexture(encoder: GPUCommandEncoder, texture: GPUTexture): boolean {
    const buf = this._bufMacro;
    if (!buf) return false;
    encoder.copyBufferToTexture(
      { buffer: buf, bytesPerRow: this.macroBytesPerRow, rowsPerImage: this.cpuSolver.ny },
      { texture },
      [this.cpuSolver.nx, this.cpuSolver.ny, 1],
    );
    return true;
  }

  /** 工厂：以本风场为源创建贴地切片（不自动 `effects.add`，调用方按序挂载）。 */
  createGeoSlice(bounds: CfdGeoBounds, heightM: number, options?: CfdGeoSliceOptions): CfdGeoSlice {
    return new CfdGeoSlice(this._context, {
      source: this,
      bounds,
      heightM,
      speedScale: this.speedScale,
      opacity: this.opacity,
      ...options,
    });
  }

  prepare(): void {
    if (!this._context?.device) return;
    const device = this._context.device;
    const total = this.cpuSolver.nx * this.cpuSolver.ny;
    const stride = this.macroStride;

    if (!this._bufF0) {
      const fBytes = total * 9 * 4;
      this._bufF0 = device.createBuffer({
        label: 'CfdWindField.F0',
        size: fBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this._bufF1 = device.createBuffer({
        label: 'CfdWindField.F1',
        size: fBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this._bufSolid = device.createBuffer({
        label: 'CfdWindField.Solid',
        size: total * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      // 行距布局（stride × ny 个 vec4）：copyBufferToTexture 的源须 COPY_SRC，
      // bytesPerRow = stride × 16 恒 256 对齐。
      this._bufMacro = device.createBuffer({
        label: 'CfdWindField.Macro',
        size: stride * this.cpuSolver.ny * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this._bufComputeUbo = device.createBuffer({
        label: 'CfdWindField.ComputeUBO',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._bufRenderUbo = device.createBuffer({
        label: 'CfdWindField.RenderUBO',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      device.queue.writeBuffer(this._bufF0, 0, this.cpuSolver.getDistributionBuffer());
      device.queue.writeBuffer(this._bufF1, 0, this.cpuSolver.getDistributionBuffer());
      const solidU32 = new Uint32Array(this.cpuSolver.solidMask);
      device.queue.writeBuffer(this._bufSolid, 0, solidU32);
      device.queue.writeBuffer(this._bufMacro, 0, this.cpuSolver.packMacroscopic());
    }

    if (!this._computePipeline && this._bufF0 && this._bufF1 && this._bufSolid && this._bufMacro && this._bufComputeUbo) {
      const csMod = device.createShaderModule({ label: 'LBM.CS', code: LBM_D2Q9_STEP_WGSL });
      const csBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      this._computePipeline = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [csBgl] }),
        compute: { module: csMod, entryPoint: 'cs_main' },
      });
      this._computeBg0 = device.createBindGroup({
        layout: csBgl,
        entries: [
          { binding: 0, resource: { buffer: this._bufComputeUbo } },
          { binding: 1, resource: { buffer: this._bufF0 } },
          { binding: 2, resource: { buffer: this._bufF1 } },
          { binding: 3, resource: { buffer: this._bufSolid } },
          { binding: 4, resource: { buffer: this._bufMacro } },
        ],
      });
      this._computeBg1 = device.createBindGroup({
        layout: csBgl,
        entries: [
          { binding: 0, resource: { buffer: this._bufComputeUbo } },
          { binding: 1, resource: { buffer: this._bufF1 } },
          { binding: 2, resource: { buffer: this._bufF0 } },
          { binding: 3, resource: { buffer: this._bufSolid } },
          { binding: 4, resource: { buffer: this._bufMacro } },
        ],
      });
    }

    if (!this._renderPipeline && this._bufRenderUbo && this._bufMacro) {
      const rsMod = device.createShaderModule({ label: 'CFD.Slice', code: CFD_SLICE_RENDER_WGSL });
      const rsBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        ],
      });
      this._renderPipeline = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [rsBgl] }),
        vertex: { module: rsMod, entryPoint: 'vs_main' },
        fragment: {
          module: rsMod,
          entryPoint: 'fs_main',
          targets: [
            {
              format: this._targetFormat,
              blend: {
                color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              },
            },
          ],
        },
        primitive: { topology: 'triangle-list' },
      });
      this._renderBg = device.createBindGroup({
        layout: rsBgl,
        entries: [
          { binding: 0, resource: { buffer: this._bufRenderUbo } },
          { binding: 1, resource: { buffer: this._bufMacro } },
        ],
      });
    }
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (!this.show || !this._context?.device) return;
    if (!this._computePipeline) this.prepare();
    if (!this._computePipeline || !this._computeBg0 || !this._computeBg1 || !this._bufComputeUbo) {
      return;
    }

    const device = this._context.device;
    const csUbo = new Float32Array([
      this.cpuSolver.nx,
      this.cpuSolver.ny,
      1.0 / Math.max(0.52, this.cpuSolver.tau),
      this.cpuSolver.inletUx,
      this.cpuSolver.inletUy,
      this.cpuSolver.periodic ? 1 : 0,
      this.macroStride,
      0,
    ]);
    device.queue.writeBuffer(this._bufComputeUbo, 0, csUbo);

    const wgX = Math.ceil(this.cpuSolver.nx / 8);
    const wgY = Math.ceil(this.cpuSolver.ny / 8);
    for (let s = 0; s < this.substepsPerFrame; s++) {
      const cpass = encoder.beginComputePass({ label: 'CfdWindField.Step' });
      cpass.setPipeline(this._computePipeline);
      cpass.setBindGroup(0, this._ping === 0 ? this._computeBg0 : this._computeBg1);
      cpass.dispatchWorkgroups(wgX, wgY, 1);
      cpass.end();
      this._ping = 1 - this._ping;
    }

    // 贴地模式：只跑 compute，宏观场由 CfdGeoSlice 拷纹理后显示
    if (!this.fullscreenSlice) return;

    if (!this._renderPipeline || !this._renderBg || !this._bufRenderUbo) this.prepare();
    if (!this._renderPipeline || !this._renderBg || !this._bufRenderUbo) return;

    const rsUbo = new Float32Array([
      this.cpuSolver.nx, this.cpuSolver.ny, this.speedScale, this.opacity,
      this.macroStride, 0, 0, 0,
    ]);
    device.queue.writeBuffer(this._bufRenderUbo, 0, rsUbo);

    const rpass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
    });
    rpass.setPipeline(this._renderPipeline);
    rpass.setBindGroup(0, this._renderBg);
    rpass.draw(3);
    rpass.end();
  }

  destroy(): void {
    this._bufF0?.destroy();
    this._bufF1?.destroy();
    this._bufSolid?.destroy();
    this._bufMacro?.destroy();
    this._bufComputeUbo?.destroy();
    this._bufRenderUbo?.destroy();
    this._bufF0 = null;
    this._bufF1 = null;
    this._bufSolid = null;
    this._bufMacro = null;
    this._bufComputeUbo = null;
    this._bufRenderUbo = null;
    this._computePipeline = null;
    this._renderPipeline = null;
  }
}
