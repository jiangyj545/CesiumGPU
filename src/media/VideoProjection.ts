import { Cartesian3 } from '../math/Cartesian3';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { Measure } from '../analysis/Measure';
import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';

/** 3D 投影视频机位姿态与光学参数。 */
export interface VideoProjectorPose {
  lon: number;
  lat: number;
  height: number;
  /** 顺时针正北偏航角（度）。 */
  headingDeg: number;
  /** 俯仰角（度，负值朝下，如 -35）。 */
  pitchDeg: number;
  /** 滚转角（度）。Default: 0 */
  rollDeg?: number;
  /** 垂直视场角（度）。Default: 45 */
  fovYDeg?: number;
  /** 宽高比 width / height。Default: 16/9 */
  aspect?: number;
  /** 近裁剪距离（米）。Default: 10 */
  nearM?: number;
  /** 远裁剪距离（米）。Default: 1500 */
  farM?: number;
  /** 四周边缘羽化宽度（UV 比例 0..0.45）。Default: 0.12 */
  feather?: number;
}

export interface VideoUvProjectionResult {
  u: number;
  v: number;
  depth01: number;
  inFrustum: boolean;
  /** 羽化透明度权重 `[0, 1]`（视锥中心 1，边缘平滑衰减到 0）。 */
  featherAlpha: number;
}

export interface ProjectorBasis {
  origin: Cartesian3;
  right: Cartesian3;
  up: Cartesian3;
  forward: Cartesian3;
  tanHalfFovY: number;
  tanHalfFovX: number;
  nearNorm: number;
  farNorm: number;
}

const DEG2RAD = Math.PI / 180;
const EARTH_SCALE = Measure.EARTH_SCALE;

function normalizeVec(x: number, y: number, z: number): Cartesian3 {
  const m = Math.hypot(x, y, z);
  if (m < 1e-15) return new Cartesian3(0, 0, 1);
  return new Cartesian3(x / m, y / m, z / m);
}

function crossVec(a: Cartesian3, b: Cartesian3): Cartesian3 {
  return new Cartesian3(
    a.y * b.z - a.z * b.y,
    a.z * b.x - a.x * b.z,
    a.x * b.y - a.y * b.x,
  );
}

function dotVec(a: Cartesian3, b: Cartesian3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/** 计算投影机位在归一化 ECEF 下的正交基向量与光学视锥参数。 */
export function buildProjectorBasis(pose: VideoProjectorPose): ProjectorBasis {
  const outOrigin: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(pose.lon, pose.lat, pose.height, outOrigin);
  const origin = new Cartesian3(outOrigin[0], outOrigin[1], outOrigin[2]);

  // 局部 ENU 正交基
  const lonR = pose.lon * DEG2RAD;
  const latR = pose.lat * DEG2RAD;
  const east = new Cartesian3(-Math.sin(lonR), Math.cos(lonR), 0);
  const north = new Cartesian3(
    -Math.sin(latR) * Math.cos(lonR),
    -Math.sin(latR) * Math.sin(lonR),
    Math.cos(latR),
  );
  const upEnu = new Cartesian3(
    Math.cos(latR) * Math.cos(lonR),
    Math.cos(latR) * Math.sin(lonR),
    Math.sin(latR),
  );

  // Heading（顺时针正北）+ Pitch（负值向下）
  const h = pose.headingDeg * DEG2RAD;
  const p = pose.pitchDeg * DEG2RAD;
  const r = (pose.rollDeg ?? 0) * DEG2RAD;

  const horizX = Math.sin(h);
  const horizY = Math.cos(h);
  const cosP = Math.cos(p);
  const sinP = Math.sin(p);

  const fE = horizX * cosP;
  const fN = horizY * cosP;
  const fU = sinP;
  const forward = normalizeVec(
    east.x * fE + north.x * fN + upEnu.x * fU,
    east.y * fE + north.y * fN + upEnu.y * fU,
    east.z * fE + north.z * fN + upEnu.z * fU,
  );

  let rightRaw = crossVec(forward, upEnu);
  if (Cartesian3.magnitude(rightRaw) < 1e-8) {
    // 垂直向下看时用东方/北方兜底
    rightRaw = new Cartesian3(
      east.x * Math.cos(h) - north.x * Math.sin(h),
      east.y * Math.cos(h) - north.y * Math.sin(h),
      east.z * Math.cos(h) - north.z * Math.sin(h),
    );
  }
  let right = normalizeVec(rightRaw.x, rightRaw.y, rightRaw.z);
  let up = normalizeVec(
    crossVec(right, forward).x,
    crossVec(right, forward).y,
    crossVec(right, forward).z,
  );

  if (Math.abs(r) > 1e-9) {
    const cr = Math.cos(r);
    const sr = Math.sin(r);
    const r2 = new Cartesian3(
      right.x * cr + up.x * sr,
      right.y * cr + up.y * sr,
      right.z * cr + up.z * sr,
    );
    const u2 = new Cartesian3(
      -right.x * sr + up.x * cr,
      -right.y * sr + up.y * cr,
      -right.z * sr + up.z * cr,
    );
    right = normalizeVec(r2.x, r2.y, r2.z);
    up = normalizeVec(u2.x, u2.y, u2.z);
  }

  const fovYRad = Math.max(5, Math.min(140, pose.fovYDeg ?? 45)) * DEG2RAD;
  const aspect = Math.max(0.25, Math.min(4, pose.aspect ?? 16 / 9));
  const tanHalfFovY = Math.tan(fovYRad * 0.5);
  const tanHalfFovX = tanHalfFovY * aspect;
  const nearNorm = Math.max(1, pose.nearM ?? 10) / EARTH_SCALE;
  const farNorm = Math.max((pose.nearM ?? 10) + 10, pose.farM ?? 1500) / EARTH_SCALE;

  return { origin, right, up, forward, tanHalfFovY, tanHalfFovX, nearNorm, farNorm };
}

/**
 * 构建从归一化 ECEF 世界坐标到投影机裁剪空间的 4×4 列主序矩阵（WebGPU 深度 [0, 1]）。
 */
export function buildProjectiveViewProj(pose: VideoProjectorPose): Float32Array {
  const b = buildProjectorBasis(pose);
  const f = 1 / b.tanHalfFovY;
  const fx = 1 / b.tanHalfFovX;
  const n = b.nearNorm;
  const far = b.farNorm;

  // View matrix rows: R, U, -F
  const r = b.right;
  const u = b.up;
  const z = new Cartesian3(-b.forward.x, -b.forward.y, -b.forward.z);
  const tx = -dotVec(r, b.origin);
  const ty = -dotVec(u, b.origin);
  const tz = -dotVec(z, b.origin);

  // WebGPU 透视矩阵 P (clipZ ∈ [0, 1], viewZ = -depth)
  const p22 = far / (n - far);
  const p23 = (far * n) / (n - far);

  // M = P * V（列主序 16 floats）
  const m = new Float32Array(16);
  m[0] = fx * r.x;
  m[1] = f * u.x;
  m[2] = p22 * z.x;
  m[3] = -z.x;

  m[4] = fx * r.y;
  m[5] = f * u.y;
  m[6] = p22 * z.y;
  m[7] = -z.y;

  m[8] = fx * r.z;
  m[9] = f * u.z;
  m[10] = p22 * z.z;
  m[11] = -z.z;

  m[12] = fx * tx;
  m[13] = f * ty;
  m[14] = p22 * tz + p23;
  m[15] = -tz;

  return m;
}

function smoothstep(e0: number, e1: number, x: number): number {
  if (e1 <= e0) return x >= e1 ? 1 : 0;
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * 将任意归一化 ECEF 世界点投影到视频帧 UV 空间，并计算双轴平滑边缘羽化权重 `featherAlpha`。
 */
export function projectWorldPointToVideoUv(
  worldEcef: Cartesian3,
  pose: VideoProjectorPose,
): VideoUvProjectionResult {
  const b = buildProjectorBasis(pose);
  const dx = worldEcef.x - b.origin.x;
  const dy = worldEcef.y - b.origin.y;
  const dz = worldEcef.z - b.origin.z;

  const depth = dx * b.forward.x + dy * b.forward.y + dz * b.forward.z;
  if (depth <= b.nearNorm || depth >= b.farNorm) {
    return { u: -1, v: -1, depth01: -1, inFrustum: false, featherAlpha: 0 };
  }

  const localX = dx * b.right.x + dy * b.right.y + dz * b.right.z;
  const localY = dx * b.up.x + dy * b.up.y + dz * b.up.z;

  const ndcX = localX / (depth * b.tanHalfFovX);
  const ndcY = localY / (depth * b.tanHalfFovY);
  const u = ndcX * 0.5 + 0.5;
  const v = 0.5 - ndcY * 0.5; // 视频纹理 v=0 在顶部
  const depth01 = (depth - b.nearNorm) / (b.farNorm - b.nearNorm);

  const inFrustum = u >= 0 && u <= 1 && v >= 0 && v <= 1;
  if (!inFrustum) {
    return { u, v, depth01, inFrustum: false, featherAlpha: 0 };
  }

  const feather = Math.max(0, Math.min(0.45, pose.feather ?? 0.12));
  if (feather <= 1e-6) {
    return { u, v, depth01, inFrustum: true, featherAlpha: 1 };
  }

  const edgeX = Math.min(u, 1 - u);
  const edgeY = Math.min(v, 1 - v);
  const featherAlpha = smoothstep(0, feather, edgeX) * smoothstep(0, feather, edgeY);
  return { u, v, depth01, inFrustum: true, featherAlpha };
}

/**
 * 构建投影视锥的 12 条线框（每条为 `[p0, p1]` 归一化 ECEF），便于在三维地球上可视化投影锥。
 */
export function buildFrustumWireframePositions(
  pose: VideoProjectorPose,
): Array<[Cartesian3, Cartesian3]> {
  const b = buildProjectorBasis(pose);
  const corner = (dist: number, sx: number, sy: number): Cartesian3 => {
    const hw = dist * b.tanHalfFovX * sx;
    const hh = dist * b.tanHalfFovY * sy;
    return new Cartesian3(
      b.origin.x + b.forward.x * dist + b.right.x * hw + b.up.x * hh,
      b.origin.y + b.forward.y * dist + b.right.y * hw + b.up.y * hh,
      b.origin.z + b.forward.z * dist + b.right.z * hw + b.up.z * hh,
    );
  };

  const nTL = corner(b.nearNorm, -1, 1);
  const nTR = corner(b.nearNorm, 1, 1);
  const nBR = corner(b.nearNorm, 1, -1);
  const nBL = corner(b.nearNorm, -1, -1);

  const fTL = corner(b.farNorm, -1, 1);
  const fTR = corner(b.farNorm, 1, 1);
  const fBR = corner(b.farNorm, 1, -1);
  const fBL = corner(b.farNorm, -1, -1);

  return [
    [nTL, nTR], [nTR, nBR], [nBR, nBL], [nBL, nTL],
    [fTL, fTR], [fTR, fBR], [fBR, fBL], [fBL, fTL],
    [nTL, fTL], [nTR, fTR], [nBR, fBR], [nBL, fBL],
  ];
}

/** 真·3D 投影纹理映射与双轴羽化 WGSL 着色器。 */
export const VIDEO_PROJECTION_WGSL = /* wgsl */ `
struct VideoProjUniforms {
  projViewProj: mat4x4<f32>,
  // x=opacity, y=feather, z=brightness, w=contrast
  params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> vp: VideoProjUniforms;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;
@group(0) @binding(2) var videoTex: texture_2d<f32>;
@group(0) @binding(3) var linSampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
  );
  let uv = uvs[vid];
  var out: VsOut;
  out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let wp = textureSampleLevel(worldPosTex, linSampler, in.uv, 0.0);
  if (wp.w < 0.5) {
    discard;
  }
  let clip = vp.projViewProj * vec4<f32>(wp.xyz, 1.0);
  if (clip.w <= 0.0) {
    discard;
  }
  let ndc = clip.xyz / clip.w;
  if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
    discard;
  }
  let vUv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let feather = clamp(vp.params.y, 0.001, 0.45);
  let edgeX = min(vUv.x, 1.0 - vUv.x);
  let edgeY = min(vUv.y, 1.0 - vUv.y);
  let alphaFeather = smoothstep(0.0, feather, edgeX) * smoothstep(0.0, feather, edgeY);
  let texel = textureSampleLevel(videoTex, linSampler, vUv, 0.0).rgb;
  let graded = clamp((texel - vec3<f32>(0.5)) * vp.params.w + vec3<f32>(0.5) + vec3<f32>(vp.params.z - 1.0), vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(graded, alphaFeather * clamp(vp.params.x, 0.0, 1.0));
}
`;

export interface VideoProjectionEffectOptions {
  pose: VideoProjectorPose;
  opacity?: number;
  brightness?: number;
  contrast?: number;
}

/**
 * VideoProjectionEffect - 真·3D 投影视频融合特效（实现 `IPass` + `TargetFormatAware`）。
 */
export class VideoProjectionEffect implements IPass, TargetFormatAware {
  readonly label = 'VideoProjectionEffect';
  show = true;

  pose: VideoProjectorPose;
  opacity: number;
  brightness: number;
  contrast: number;

  private readonly _context: Context | null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _worldPosView: GPUTextureView | null = null;
  private _videoView: GPUTextureView | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _sampler: GPUSampler | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private readonly _ubo = new Float32Array(20); // mat4 (16) + vec4 (4) = 80B

  constructor(context: Context | null, options: VideoProjectionEffectOptions) {
    this._context = context;
    if (context?.preferredFormat) {
      this._targetFormat = context.preferredFormat;
    }
    this.pose = { ...options.pose };
    this.opacity = options.opacity ?? 0.85;
    this.brightness = options.brightness ?? 1.0;
    this.contrast = options.contrast ?? 1.0;
  }

  bindTextures(worldPosView: GPUTextureView, videoView: GPUTextureView): void {
    this._worldPosView = worldPosView;
    this._videoView = videoView;
    this._bindGroup = null;
  }

  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
  }

  prepare(): void {
    if (!this._context?.device) return;
    const device = this._context.device;
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'VideoProjection.UBO',
        size: 80,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._sampler) {
      this._sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'VideoProjection.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
    }
    if (!this._pipeline) {
      const module = device.createShaderModule({ label: 'VideoProjection.WGSL', code: VIDEO_PROJECTION_WGSL });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [this._bgl] });
      this._pipeline = device.createRenderPipeline({
        label: 'VideoProjection.Pipeline',
        layout,
        vertex: { module, entryPoint: 'vs_main' },
        fragment: {
          module,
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
    }
    if (!this._bindGroup && this._worldPosView && this._videoView && this._bgl && this._uniformBuffer && this._sampler) {
      this._bindGroup = device.createBindGroup({
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: this._uniformBuffer } },
          { binding: 1, resource: this._worldPosView },
          { binding: 2, resource: this._videoView },
          { binding: 3, resource: this._sampler },
        ],
      });
    }
  }

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time: number): void {
    if (!this.show || !this._context?.device || !this._worldPosView || !this._videoView) return;
    if (!this._pipeline || !this._bindGroup) this.prepare();
    if (!this._pipeline || !this._bindGroup || !this._uniformBuffer) return;

    const mat = buildProjectiveViewProj(this.pose);
    this._ubo.set(mat, 0);
    this._ubo[16] = this.opacity;
    this._ubo[17] = this.pose.feather ?? 0.12;
    this._ubo[18] = this.brightness;
    this._ubo[19] = this.contrast;
    this._context.device.queue.writeBuffer(this._uniformBuffer, 0, this._ubo);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this._uniformBuffer?.destroy();
    this._uniformBuffer = null;
    this._pipeline = null;
    this._bindGroup = null;
    this._bgl = null;
  }
}
