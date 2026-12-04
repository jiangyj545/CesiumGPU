import type { Context } from '../renderer/Context';
import type { Camera } from '../scene/Camera';
import type { Effect, TargetFormatAware } from './EffectManager';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import {
  VOLUME_SHADER,
  VOLUME_UBO_OFFSETS,
  VOLUME_UBO_SIZE,
} from '../shaders/VolumeShader';

/** 3D 体渲染模式。 */
export type VolumeRenderMode = 'raymarch' | 'isosurface' | 'slice' | 'cloud';

/** 地理经纬高包围盒（经纬度单位：度，高度单位：米）。 */
export interface VolumeBounds {
  minLon: number;
  maxLon: number;
  minLat: number;
  maxLat: number;
  minHeight: number;
  maxHeight: number;
}

/** 3D 标量体数据，按 (iz * ny + iy) * nx + ix 紧密排列（X=东，Y=北，Z=上）。 */
export interface VolumeData3D {
  nx: number;
  ny: number;
  nz: number;
  values: Float32Array;
  minVal?: number;
  maxVal?: number;
}

/** 内置科学/视觉传递函数色带名称。 */
export type VolumeColorMapName = 'ocean' | 'radar' | 'plume' | 'cloud' | 'viridis';

/** 可动态调节的体渲染参数。 */
export interface VolumeParams {
  /** 光线步进采样步数（16..256，默认 96）。 */
  steps: number;
  /** 不透明度/密度倍率（默认 1.2）。 */
  opacityScale: number;
  /** 等值面阈值或低值截断阈值（0..1，默认 0.30）。 */
  isoThreshold: number;
  /** X 轴切片位置（0..1，默认 0.5）。 */
  sliceX: number;
  /** Y 轴切片位置（0..1，默认 0.5）。 */
  sliceY: number;
  /** Z 轴切片位置（0..1，默认 0.5）。 */
  sliceZ: number;
  /** 正交切片轴位掩码：bit0=X, bit1=Y, bit2=Z（默认 7=三向全开）。 */
  sliceAxisMask: number;
  /** 局部 ENU 空间太阳方向（自动归一化，默认 [0.5, 0.4, 0.76]）。 */
  sunDirection: [number, number, number];
  /** 是否开启像素级步进抖动减轻分层条带（默认 true）。 */
  stepJitter: boolean;
}

/** VolumeRenderer 构造选项。 */
export interface VolumeRendererOptions extends Partial<VolumeParams> {
  bounds: VolumeBounds;
  data?: VolumeData3D;
  mode?: VolumeRenderMode;
  colorMap?: VolumeColorMapName;
  show?: boolean;
}

/** 相机最小结构契约（兼容真实 Camera 实例与单测轻量对象）。 */
export interface VolumeCameraLike {
  viewProjectionMatrix: { values: Float32Array };
  position: { x: number; y: number; z: number };
}

/* ── 物理与地理常数（对齐 TerrainProvider / EllipsoidGeometry） ── */
const EARTH_SCALE = 6378137.0;
const WGS84_SEMI_MINOR = 6356752.3142;
const WGS84_E2 = 1.0 - (WGS84_SEMI_MINOR * WGS84_SEMI_MINOR) / (EARTH_SCALE * EARTH_SCALE);
const DEG2RAD = Math.PI / 180.0;

const TF_WIDTH = 256;
const TEXTURE_ROW_ALIGNMENT = 256;

const MODE_TO_INDEX: Record<VolumeRenderMode, number> = {
  raymarch: 0,
  isosurface: 1,
  slice: 2,
  cloud: 3,
};

/* ── WebGPU 位标志安全读取（支持纯 Node 环境无 WebGPU 全局变量） ── */
const BUFFER_USAGE_VERTEX = (): number =>
  typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.VERTEX : 0x0020;
const BUFFER_USAGE_INDEX = (): number =>
  typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.INDEX : 0x0010;
const BUFFER_USAGE_UNIFORM = (): number =>
  typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.UNIFORM : 0x0040;
const BUFFER_USAGE_COPY_DST = (): number =>
  typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_DST : 0x0008;
const TEXTURE_USAGE_BINDING = (): number =>
  typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.TEXTURE_BINDING : 0x04;
const TEXTURE_USAGE_COPY_DST = (): number =>
  typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.COPY_DST : 0x02;
const SHADER_STAGE_VERTEX = (): number =>
  typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.VERTEX : 0x1;
const SHADER_STAGE_FRAGMENT = (): number =>
  typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.FRAGMENT : 0x2;

/* ── 单位立方体 [-0.5, 0.5]^3 顶点与 CCW 朝外索引（cullMode: 'front' 绘背面） ── */
const UNIT_CUBE_VERTICES = new Float32Array([
  -0.5, -0.5, -0.5, // 0
   0.5, -0.5, -0.5, // 1
   0.5,  0.5, -0.5, // 2
  -0.5,  0.5, -0.5, // 3
  -0.5, -0.5,  0.5, // 4
   0.5, -0.5,  0.5, // 5
   0.5,  0.5,  0.5, // 6
  -0.5,  0.5,  0.5, // 7
]);

const UNIT_CUBE_INDICES = new Uint16Array([
  4, 5, 6, 4, 6, 7, // +Z
  0, 3, 2, 0, 2, 1, // -Z
  1, 2, 6, 1, 6, 5, // +X
  0, 4, 7, 0, 7, 3, // -X
  3, 7, 6, 3, 6, 2, // +Y
  0, 1, 5, 0, 5, 4, // -Y
]);

interface ColorStop {
  t: number;
  r: number;
  g: number;
  b: number;
  a: number;
}

const COLORMAP_STOPS: Record<VolumeColorMapName, readonly ColorStop[]> = {
  ocean: [
    { t: 0.00, r: 8,   g: 28,  b: 92,  a: 38  },
    { t: 0.25, r: 16,  g: 98,  b: 176, a: 88  },
    { t: 0.50, r: 32,  g: 186, b: 196, a: 145 },
    { t: 0.75, r: 242, g: 204, b: 68,  a: 205 },
    { t: 1.00, r: 235, g: 64,  b: 38,  a: 245 },
  ],
  radar: [
    { t: 0.00, r: 0,   g: 0,   b: 0,   a: 0   },
    { t: 0.10, r: 42,  g: 178, b: 245, a: 28  },
    { t: 0.28, r: 30,  g: 214, b: 102, a: 96  },
    { t: 0.50, r: 250, g: 232, b: 42,  a: 168 },
    { t: 0.72, r: 255, g: 124, b: 22,  a: 220 },
    { t: 0.88, r: 236, g: 24,  b: 40,  a: 248 },
    { t: 1.00, r: 214, g: 36,  b: 224, a: 255 },
  ],
  plume: [
    { t: 0.00, r: 40,  g: 68,  b: 92,  a: 0   },
    { t: 0.14, r: 86,  g: 168, b: 196, a: 45  },
    { t: 0.40, r: 238, g: 204, b: 78,  a: 132 },
    { t: 0.70, r: 244, g: 104, b: 36,  a: 208 },
    { t: 1.00, r: 168, g: 22,  b: 96,  a: 250 },
  ],
  cloud: [
    { t: 0.00, r: 118, g: 136, b: 166, a: 0   },
    { t: 0.18, r: 168, g: 184, b: 208, a: 52  },
    { t: 0.50, r: 228, g: 234, b: 244, a: 158 },
    { t: 0.82, r: 248, g: 250, b: 254, a: 230 },
    { t: 1.00, r: 255, g: 255, b: 255, a: 255 },
  ],
  viridis: [
    { t: 0.00, r: 68,  g: 1,   b: 84,  a: 32  },
    { t: 0.25, r: 59,  g: 82,  b: 139, a: 96  },
    { t: 0.50, r: 33,  g: 145, b: 140, a: 158 },
    { t: 0.75, r: 94,  g: 201, b: 98,  a: 214 },
    { t: 1.00, r: 253, g: 231, b: 37,  a: 252 },
  ],
};

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampByte(v: number): number {
  if (!Number.isFinite(v)) return 0;
  const r = Math.round(v);
  return r < 0 ? 0 : r > 255 ? 255 : r;
}

/**
 * 构建 1D 传递函数 RGBA 查找表（默认 256×4 = 1024 字节）。
 * 供片元着色器将归一化标量场映射为颜色与不透明度。
 */
export function buildTransferFunctionRGBA(
  colormap: VolumeColorMapName,
  width = TF_WIDTH,
): Uint8Array<ArrayBuffer> {
  const w = Math.max(1, Math.floor(width));
  const stops = COLORMAP_STOPS[colormap] ?? COLORMAP_STOPS.viridis;
  const out = new Uint8Array(w * 4);

  for (let i = 0; i < w; i++) {
    const t = w === 1 ? 0 : i / (w - 1);
    let seg = 0;
    while (seg < stops.length - 2 && t > stops[seg + 1].t) {
      seg++;
    }
    const s0 = stops[seg];
    const s1 = stops[seg + 1];
    const span = s1.t - s0.t;
    const f = span > 1e-9 ? clamp01((t - s0.t) / span) : 0;

    const base = i * 4;
    out[base]     = clampByte(s0.r + (s1.r - s0.r) * f);
    out[base + 1] = clampByte(s0.g + (s1.g - s0.g) * f);
    out[base + 2] = clampByte(s0.b + (s1.b - s0.b) * f);
    out[base + 3] = clampByte(s0.a + (s1.a - s0.a) * f);
  }
  return out;
}

/**
 * 将 3D 浮点标量场归一化并打包为 8-bit R8UNORM 数组（0..255）。
 * 自动过滤 NaN / ±Infinity；当 minVal == maxVal 或全非有限值时安全归零，不产生 NaN。
 */
export function packVolumeToR8(
  data: VolumeData3D,
  minVal?: number,
  maxVal?: number,
): Uint8Array<ArrayBuffer> {
  const count = Math.max(0, Math.floor(data.nx) * Math.floor(data.ny) * Math.floor(data.nz));
  const out = new Uint8Array(count);
  const src = data.values;
  const len = Math.min(count, src.length);
  if (len === 0) return out;

  let lo = minVal !== undefined && Number.isFinite(minVal) ? minVal : Infinity;
  let hi = maxVal !== undefined && Number.isFinite(maxVal) ? maxVal : -Infinity;

  if (lo === Infinity || hi === -Infinity) {
    let autoLo = Infinity;
    let autoHi = -Infinity;
    for (let i = 0; i < len; i++) {
      const v = src[i];
      if (!Number.isFinite(v)) continue;
      if (v < autoLo) autoLo = v;
      if (v > autoHi) autoHi = v;
    }
    if (lo === Infinity) lo = autoLo;
    if (hi === -Infinity) hi = autoHi;
  }

  const range = hi - lo;
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || range <= 1e-12) {
    return out;
  }

  const invRange = 255.0 / range;
  for (let i = 0; i < len; i++) {
    const v = src[i];
    if (!Number.isFinite(v)) {
      out[i] = 0;
      continue;
    }
    const scaled = (v - lo) * invRange;
    out[i] = scaled <= 0 ? 0 : scaled >= 255 ? 255 : Math.round(scaled);
  }
  return out;
}

/** 内部 ENU 局部标架与尺度（用于 f64 精确计算相机局部位置与模型矩阵）。 */
interface EnuBoxFrame {
  center: [number, number, number];
  east: [number, number, number];
  north: [number, number, number];
  up: [number, number, number];
  scale: [number, number, number]; // 归一化 ECEF 轴长 (east, north, up)
}

function computeEnuBoxFrame(bounds: VolumeBounds): EnuBoxFrame {
  const centerLon = 0.5 * (bounds.minLon + bounds.maxLon);
  const centerLat = 0.5 * (bounds.minLat + bounds.maxLat);
  const centerHeight = 0.5 * (bounds.minHeight + bounds.maxHeight);

  const center: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(centerLon, centerLat, centerHeight, center);

  const lonRad = centerLon * DEG2RAD;
  const latRad = centerLat * DEG2RAD;
  const sinLon = Math.sin(lonRad);
  const cosLon = Math.cos(lonRad);
  const sinLat = Math.sin(latRad);
  const cosLat = Math.cos(latRad);

  const east: [number, number, number]  = [-sinLon,           cosLon,            0];
  const north: [number, number, number] = [-sinLat * cosLon, -sinLat * sinLon,   cosLat];
  const up: [number, number, number]    = [ cosLat * cosLon,  cosLat * sinLon,   sinLat];

  // WGS84 卯酉圈曲率半径 N 与子午圈曲率半径 M（米）
  const oneMinusE2Sin2 = Math.max(1e-9, 1.0 - WGS84_E2 * sinLat * sinLat);
  const sqrtTerm = Math.sqrt(oneMinusE2Sin2);
  const N = EARTH_SCALE / sqrtTerm;
  const M = (EARTH_SCALE * (1.0 - WGS84_E2)) / (oneMinusE2Sin2 * sqrtTerm);

  const dLonRad = Math.abs(bounds.maxLon - bounds.minLon) * DEG2RAD;
  const dLatRad = Math.abs(bounds.maxLat - bounds.minLat) * DEG2RAD;
  const cosLatClamped = Math.max(1e-6, Math.abs(cosLat));

  const sizeEastMeters  = Math.max(1.0, (N + centerHeight) * cosLatClamped * dLonRad);
  const sizeNorthMeters = Math.max(1.0, (M + centerHeight) * dLatRad);
  const sizeUpMeters    = Math.max(1.0, Math.abs(bounds.maxHeight - bounds.minHeight));

  const scale: [number, number, number] = [
    sizeEastMeters / EARTH_SCALE,
    sizeNorthMeters / EARTH_SCALE,
    sizeUpMeters / EARTH_SCALE,
  ];
  return { center, east, north, up, scale };
}

/**
 * 基于局部大地 ENU 坐标系构建 4×4 列主序模型矩阵，将单位立方体 `[-0.5, 0.5]^3`
 * 映射到归一化 ECEF 地理包围盒（赤道半长轴 = 1.0，对齐 TerrainProvider 约定）。
 */
export function buildVolumeBoxModelMatrix(bounds: VolumeBounds): Float32Array {
  const { center, east, north, up, scale } = computeEnuBoxFrame(bounds);
  const [sx, sy, sz] = scale;
  const m = new Float32Array(16);

  // Col 0: East * sx
  m[0]  = east[0] * sx;
  m[1]  = east[1] * sx;
  m[2]  = east[2] * sx;
  m[3]  = 0;
  // Col 1: North * sy
  m[4]  = north[0] * sy;
  m[5]  = north[1] * sy;
  m[6]  = north[2] * sy;
  m[7]  = 0;
  // Col 2: Up * sz
  m[8]  = up[0] * sz;
  m[9]  = up[1] * sz;
  m[10] = up[2] * sz;
  m[11] = 0;
  // Col 3: Center
  m[12] = center[0];
  m[13] = center[1];
  m[14] = center[2];
  m[15] = 1;

  return m;
}

/**
 * 3D 标量场三线性插值（供 CPU 剖面提取与点查询）。
 * 归一化坐标 `u, v, w ∈ [0, 1]` 分别对应 X（东）、Y（北）、Z（上），越界自动钳制。
 */
export function sampleVolumeTrilinear(
  data: VolumeData3D,
  u: number,
  v: number,
  w: number,
): number {
  const { nx, ny, nz, values } = data;
  if (nx <= 0 || ny <= 0 || nz <= 0 || values.length < nx * ny * nz) {
    return 0;
  }

  const uc = clamp01(u);
  const vc = clamp01(v);
  const wc = clamp01(w);

  const fx = nx > 1 ? uc * (nx - 1) : 0;
  const fy = ny > 1 ? vc * (ny - 1) : 0;
  const fz = nz > 1 ? wc * (nz - 1) : 0;

  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const z0 = Math.floor(fz);
  const x1 = x0 + 1 < nx ? x0 + 1 : x0;
  const y1 = y0 + 1 < ny ? y0 + 1 : y0;
  const z1 = z0 + 1 < nz ? z0 + 1 : z0;

  const tx = fx - x0;
  const ty = fy - y0;
  const tz = fz - z0;

  const strideZ = nx * ny;
  const z0Off = z0 * strideZ;
  const z1Off = z1 * strideZ;
  const y0Off = y0 * nx;
  const y1Off = y1 * nx;

  const c000 = values[z0Off + y0Off + x0];
  const c100 = values[z0Off + y0Off + x1];
  const c010 = values[z0Off + y1Off + x0];
  const c110 = values[z0Off + y1Off + x1];
  const c001 = values[z1Off + y0Off + x0];
  const c101 = values[z1Off + y0Off + x1];
  const c011 = values[z1Off + y1Off + x0];
  const c111 = values[z1Off + y1Off + x1];

  const c00 = c000 + (c100 - c000) * tx;
  const c10 = c010 + (c110 - c010) * tx;
  const c01 = c001 + (c101 - c001) * tx;
  const c11 = c011 + (c111 - c011) * tx;

  const c0 = c00 + (c10 - c00) * ty;
  const c1 = c01 + (c11 - c01) * ty;

  return c0 + (c1 - c0) * tz;
}

/* ── 确定性 3D 值噪声（用于云团与科学场自然起伏，零随机数） ── */

function hash3i(ix: number, iy: number, iz: number, seed: number): number {
  let h = Math.imul(ix, 374761393)
        ^ Math.imul(iy, 668265263)
        ^ Math.imul(iz, 2147483647)
        ^ Math.imul(seed, 1274126177);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295.0;
}

function smoothstep01(t: number): number {
  return t * t * (3.0 - 2.0 * t);
}

function valueNoise3D(x: number, y: number, z: number, seed: number): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const z0 = Math.floor(z);
  const tx = smoothstep01(x - x0);
  const ty = smoothstep01(y - y0);
  const tz = smoothstep01(z - z0);

  const n000 = hash3i(x0,     y0,     z0,     seed);
  const n100 = hash3i(x0 + 1, y0,     z0,     seed);
  const n010 = hash3i(x0,     y0 + 1, z0,     seed);
  const n110 = hash3i(x0 + 1, y0 + 1, z0,     seed);
  const n001 = hash3i(x0,     y0,     z0 + 1, seed);
  const n101 = hash3i(x0 + 1, y0,     z0 + 1, seed);
  const n011 = hash3i(x0,     y0 + 1, z0 + 1, seed);
  const n111 = hash3i(x0 + 1, y0 + 1, z0 + 1, seed);

  const n00 = n000 + (n100 - n000) * tx;
  const n10 = n010 + (n110 - n010) * tx;
  const n01 = n001 + (n101 - n001) * tx;
  const n11 = n011 + (n111 - n011) * tx;

  const n0 = n00 + (n10 - n00) * ty;
  const n1 = n01 + (n11 - n01) * ty;
  return n0 + (n1 - n0) * tz;
}

function fbm3D(x: number, y: number, z: number, seed: number, octaves = 4): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += amp * valueNoise3D(x * freq, y * freq, z * freq, seed + o * 101);
    norm += amp;
    amp *= 0.5;
    freq *= 2.02;
  }
  return norm > 0 ? sum / norm : 0;
}

/**
 * 确定性 3D 海洋温盐深（TSD）体场生成器。
 * 特征：近岸→外海陆架坡折（u ≈ 0.36）、次表层温跃层/盐跃层、中尺度暖核涡旋与南北纬度梯度。
 * 垂直约定：iz = nz - 1（w = 1）为海表，iz = 0（w = 0）为深海底层。
 */
export function generateOceanTsdVolume(
  nx: number,
  ny: number,
  nz: number,
  field: 'temperature' | 'salinity' | 'density' = 'temperature',
): VolumeData3D {
  const values = new Float32Array(nx * ny * nz);
  const invX = nx > 1 ? 1 / (nx - 1) : 0;
  const invY = ny > 1 ? 1 / (ny - 1) : 0;
  const invZ = nz > 1 ? 1 / (nz - 1) : 0;

  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let iz = 0; iz < nz; iz++) {
    const w = iz * invZ;          // 0 = 深层, 1 = 表层
    const depthNorm = 1.0 - w;    // 0 = 表层, 1 = 深层
    for (let iy = 0; iy < ny; iy++) {
      const v = iy * invY;
      for (let ix = 0; ix < nx; ix++) {
        const u = ix * invX;

        // 陆架坡折：近岸（小 u）跃层更浅，外海（大 u）跃层更深
        const shelf = 1.0 / (1.0 + Math.exp(-(u - 0.36) * 11.0));
        const thermoclineDepth = 0.16 + 0.16 * shelf;

        // 中尺度涡旋（暖核中心 (0.62, 0.54) 压深温跃层）
        const du = u - 0.62;
        const dv = v - 0.54;
        const eddy = Math.exp(-(du * du + dv * dv) / 0.032);
        const effDepth = thermoclineDepth + 0.09 * eddy;

        // 温度（°C）：表层 ~24-27°C → 温跃层急降 → 深层 ~3-5°C
        const latGrad = (0.5 - v) * 3.2;
        const tSurface = 25.5 + latGrad + 1.8 * eddy - 1.2 * (1.0 - shelf);
        const tDeep = 3.2 + 0.6 * (1.0 - shelf);
        const thermoFactor = 0.5 * (1.0 - Math.tanh((depthNorm - effDepth) / 0.12));
        const ripple = 0.45 * Math.sin(u * Math.PI * 3.0 + v * 2.0) * Math.exp(-depthNorm * 2.5);
        const temp = tDeep + (tSurface - tDeep) * thermoFactor + ripple;

        // 盐度（PSU）：近岸冲淡水偏低（~31.8），次表层高盐核（~35.2），深海 ~34.65
        const coastalFresh = Math.exp(-u * 6.5) * Math.exp(-depthNorm * 4.5);
        const subSurfaceMax = Math.exp(-Math.pow((depthNorm - 0.28) / 0.16, 2));
        const sal = 34.65 - 2.6 * coastalFresh + 0.55 * subSurfaceMax * shelf + 0.2 * eddy;

        // 海水密度（kg/m³）：线性化状态方程 + 静水压缩项，保证深层密度 > 表层（静力稳定）
        const density = 1025.0 + 0.78 * (sal - 35.0) - 0.22 * (temp - 10.0) + 1.8 * depthNorm;

        const out = field === 'temperature' ? temp : field === 'salinity' ? sal : density;
        const idx = (iz * ny + iy) * nx + ix;
        values[idx] = out;
        if (out < minVal) minVal = out;
        if (out > maxVal) maxVal = out;
      }
    }
  }

  return { nx, ny, nz, values, minVal, maxVal };
}

/**
 * 确定性 3D 气象雷达回波（dBZ，范围 0..70）体场生成器。
 * 特征：主强对流单体（带高空风切变倾斜与云砧）+ 次对流单体 + 外围层状云降水区。
 */
export function generateRadarEchoVolume(
  nx: number,
  ny: number,
  nz: number,
): VolumeData3D {
  const values = new Float32Array(nx * ny * nz);
  const invX = nx > 1 ? 1 / (nx - 1) : 0;
  const invY = ny > 1 ? 1 / (ny - 1) : 0;
  const invZ = nz > 1 ? 1 / (nz - 1) : 0;

  for (let iz = 0; iz < nz; iz++) {
    const w = iz * invZ;
    // 垂直风切变使回波核随高度向东北轻度倾斜
    const tiltX = 0.08 * w;
    const tiltY = 0.06 * w;

    for (let iy = 0; iy < ny; iy++) {
      const v = iy * invY;
      for (let ix = 0; ix < nx; ix++) {
        const u = ix * invX;

        // 主强对流单体（强回波核 ~66 dBZ）
        const dx1 = (u - (0.44 + tiltX)) / 0.14;
        const dy1 = (v - (0.46 + tiltY)) / 0.13;
        const dz1 = (w - 0.34) / 0.25;
        const core1 = 66.0 * Math.exp(-(dx1 * dx1 + dy1 * dy1 + dz1 * dz1));

        // 次对流单体（~48 dBZ）
        const dx2 = (u - (0.68 + tiltX * 0.7)) / 0.12;
        const dy2 = (v - (0.34 + tiltY * 0.7)) / 0.11;
        const dz2 = (w - 0.28) / 0.20;
        const core2 = 48.0 * Math.exp(-(dx2 * dx2 + dy2 * dy2 + dz2 * dz2));

        // 高空云砧（向东北方向展开）
        const dxa = (u - 0.62) / 0.26;
        const dya = (v - 0.60) / 0.22;
        const dza = (w - 0.72) / 0.12;
        const anvil = 30.0 * Math.exp(-(dxa * dxa + dya * dya + dza * dza));

        // 外围层状降水区
        const dxs = (u - 0.52) / 0.34;
        const dys = (v - 0.48) / 0.32;
        const dzs = (w - 0.26) / 0.22;
        const stratiform = 20.0 * Math.exp(-(dxs * dxs + dys * dys + dzs * dzs));

        // 确定性精细湍流调制
        const turb = 0.85 + 0.30 * fbm3D(u * 4.5, v * 4.5, w * 4.5, 409, 3);
        const raw = Math.max(core1, core2, anvil, stratiform) * turb;
        // 盒体边缘平滑归零，避免硬切面
        const edgeX = Math.min(u, 1.0 - u) * 10.0;
        const edgeY = Math.min(v, 1.0 - v) * 10.0;
        const edgeZ = Math.min(1.0 - w, 1.0) * 8.0;
        const mask = clamp01(Math.min(edgeX, edgeY, edgeZ));

        const dbz = Math.min(70.0, Math.max(0.0, raw * mask));
        values[(iz * ny + iy) * nx + ix] = dbz;
      }
    }
  }

  return { nx, ny, nz, values, minVal: 0, maxVal: 70 };
}

/**
 * 确定性 3D 高斯烟羽扩散浓度场生成器（单位 µg/m³，范围 0..300）。
 * `windDirDeg` 为风吹向的地理方位角（0°=正北 +Y，90°=正东 +X，默认 45°=东北）。
 */
export function generatePlumeVolume(
  nx: number,
  ny: number,
  nz: number,
  windDirDeg = 45,
): VolumeData3D {
  const values = new Float32Array(nx * ny * nz);
  const invX = nx > 1 ? 1 / (nx - 1) : 0;
  const invY = ny > 1 ? 1 / (ny - 1) : 0;
  const invZ = nz > 1 ? 1 / (nz - 1) : 0;

  const rad = windDirDeg * DEG2RAD;
  const wx = Math.sin(rad); // 东向分量
  const wy = Math.cos(rad); // 北向分量
  // 垂直于风向的横风单位向量
  const px = wy;
  const py = -wx;

  // 排放源位于盒体上风侧，确保烟羽主体完整落入盒内
  const srcU = 0.5 - wx * 0.34;
  const srcV = 0.5 - wy * 0.34;
  const srcW = 0.16;

  let maxVal = 0;
  for (let iz = 0; iz < nz; iz++) {
    const w = iz * invZ;
    for (let iy = 0; iy < ny; iy++) {
      const v = iy * invY;
      for (let ix = 0; ix < nx; ix++) {
        const u = ix * invX;

        const du = u - srcU;
        const dv = v - srcV;
        const xDown = du * wx + dv * wy;
        const yCross = du * px + dv * py;

        let conc = 0;
        if (xDown > -0.04) {
          const dEff = Math.max(xDown, 0.0);
          // 随下风距离平滑展开的 Pasquill-Gifford 风格扩散系数
          const sigmaY = 0.032 + 0.17 * Math.pow(dEff, 0.85);
          const sigmaZ = 0.026 + 0.13 * Math.pow(dEff, 0.80);
          // 热烟羽浮力抬升
          const hEff = srcW + 0.22 * Math.pow(dEff, 0.62);

          const lateral = Math.exp(-(yCross * yCross) / (2.0 * sigmaY * sigmaY));
          const vertDirect = Math.exp(-Math.pow(w - hEff, 2) / (2.0 * sigmaZ * sigmaZ));
          const vertReflect = Math.exp(-Math.pow(w + hEff, 2) / (2.0 * sigmaZ * sigmaZ));
          const upwindSmooth = xDown >= 0 ? 1.0 : Math.exp(-Math.pow(xDown / 0.018, 2));

          // 归一化排放通量 Q，使源头近区约 260..300 µg/m³、下风平滑衰减
          const dilution = 0.28 / (sigmaY * sigmaZ + 0.0009);
          const turb = 0.86 + 0.28 * fbm3D(u * 5.0, v * 5.0, w * 5.0, 919, 3);
          conc = Math.min(300.0, dilution * lateral * (vertDirect + 0.65 * vertReflect) * upwindSmooth * turb);
        }

        const idx = (iz * ny + iy) * nx + ix;
        values[idx] = conc;
        if (conc > maxVal) maxVal = conc;
      }
    }
  }

  return { nx, ny, nz, values, minVal: 0, maxVal: Math.max(maxVal, 1.0) };
}

/**
 * 确定性 3D 多八度值噪声积云密度场生成器（归一化范围 0..1）。
 */
export function generateVoxelCloudVolume(
  nx: number,
  ny: number,
  nz: number,
  seed = 1337,
): VolumeData3D {
  const values = new Float32Array(nx * ny * nz);
  const invX = nx > 1 ? 1 / (nx - 1) : 0;
  const invY = ny > 1 ? 1 / (ny - 1) : 0;
  const invZ = nz > 1 ? 1 / (nz - 1) : 0;

  for (let iz = 0; iz < nz; iz++) {
    const w = iz * invZ;
    // 积云垂直剖面：平底（w ≈ 0.16..0.28 急升）+ 蓬松圆顶（w ≈ 0.55..0.92 渐薄）
    const baseGrad = clamp01((w - 0.12) / 0.16);
    const topGrad = clamp01((0.94 - w) / 0.38);
    const heightProfile = smoothstep01(baseGrad) * smoothstep01(topGrad);

    for (let iy = 0; iy < ny; iy++) {
      const v = iy * invY;
      for (let ix = 0; ix < nx; ix++) {
        const u = ix * invX;

        // 两个主云团包络，赋予立体轮廓
        const r1 = Math.hypot((u - 0.44) / 0.34, (v - 0.48) / 0.32, (w - 0.46) / 0.34);
        const r2 = Math.hypot((u - 0.66) / 0.25, (v - 0.58) / 0.26, (w - 0.42) / 0.28);
        const envelope = Math.max(clamp01(1.0 - r1), 0.85 * clamp01(1.0 - r2));

        // 4 八度低频塑造 + 高频侵蚀（Billowy Cumulus）
        const baseNoise = fbm3D(u * 3.4, v * 3.4, w * 3.2, seed, 4);
        const detailNoise = fbm3D(u * 8.0 + 3.1, v * 8.0 + 1.7, w * 8.0, seed + 577, 3);

        const shape = envelope * heightProfile;
        const density = clamp01((shape * 1.15 + (baseNoise - 0.44) * 0.85 - (1.0 - detailNoise) * 0.22) * 1.35);

        values[(iz * ny + iy) * nx + ix] = density * heightProfile;
      }
    }
  }

  return { nx, ny, nz, values, minVal: 0, maxVal: 1 };
}

/** 将紧密的 R8 3D 字节数组按 WebGPU 256 字节行对齐规范重排。 */
function alignVolumeR8ForUpload(
  packed: Uint8Array<ArrayBuffer>,
  nx: number,
  ny: number,
  nz: number,
): { buffer: Uint8Array<ArrayBuffer>; bytesPerRow: number } {
  const bytesPerRow = Math.ceil(nx / TEXTURE_ROW_ALIGNMENT) * TEXTURE_ROW_ALIGNMENT;
  if (bytesPerRow === nx) {
    return { buffer: packed, bytesPerRow };
  }
  const aligned = new Uint8Array(bytesPerRow * ny * nz);
  for (let iz = 0; iz < nz; iz++) {
    const srcSlice = iz * nx * ny;
    const dstSlice = iz * bytesPerRow * ny;
    for (let iy = 0; iy < ny; iy++) {
      const srcRow = srcSlice + iy * nx;
      const dstRow = dstSlice + iy * bytesPerRow;
      aligned.set(packed.subarray(srcRow, srcRow + nx), dstRow);
    }
  }
  return { buffer: aligned, bytesPerRow };
}

/**
 * VolumeRenderer - WebGPU 3D 体渲染统一底座（Effect + TargetFormatAware）。
 *
 * 支持在无 WebGPU 环境下做纯配置构造，GPU 资源全部在 `prepare()` 懒建。
 * 通过 `viewer.scene.effects.add(volume)` 挂载，自动接入 Scene 帧循环的
 * `updateCamera`、HDR `setTargetFormat` 与 `execute`。
 */
export class VolumeRenderer implements Effect, TargetFormatAware {
  readonly label = 'VolumeRenderer';

  /** 可见性开关（Effect 协议要求）。 */
  show: boolean;

  private _context: Context | null;
  private _bounds: VolumeBounds;
  private _frame: EnuBoxFrame;
  private _modelMatrix: Float32Array;
  private _mode: VolumeRenderMode;
  private _colorMap: VolumeColorMapName;
  private _params: VolumeParams;

  private _data: VolumeData3D;
  private _packedVolume: Uint8Array<ArrayBuffer>;
  private _tfRGBA: Uint8Array<ArrayBuffer>;
  private _volumeDirty = true;
  private _tfDirty = true;
  private _volumeDimsChanged = false;

  // 相机状态（在 updateCamera 中以 f64 计算局部空间相机位置）
  private _viewProj = new Float32Array(16);
  private _cameraLocalPos: [number, number, number] = [0, -2, 1.5];
  private _hasCamera = false;

  // GPU 资源（全部在 prepare() 懒建）
  private _vertexBuffer: GPUBuffer | null = null;
  private _indexBuffer: GPUBuffer | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _volumeTexture: GPUTexture | null = null;
  private _tfTexture: GPUTexture | null = null;
  private _volumeSampler: GPUSampler | null = null;
  private _tfSampler: GPUSampler | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _shaderModule: GPUShaderModule | null = null;
  private _pipeline: GPURenderPipeline | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _targetFormat: GPUTextureFormat | null = null;
  private _destroyed = false;

  private _uniformData = new Float32Array(VOLUME_UBO_SIZE / 4);

  constructor(context: Context | null, options: VolumeRendererOptions) {
    this._context = context;
    this.show = options.show ?? true;
    this._bounds = { ...options.bounds };
    this._frame = computeEnuBoxFrame(this._bounds);
    this._modelMatrix = buildVolumeBoxModelMatrix(this._bounds);
    this._mode = options.mode ?? 'raymarch';
    this._colorMap = options.colorMap ?? 'ocean';

    const sunRaw = options.sunDirection ?? [0.5, 0.4, 0.76];
    this._params = {
      steps: this._clampSteps(options.steps ?? 96),
      opacityScale: Math.max(0.01, options.opacityScale ?? 1.2),
      isoThreshold: clamp01(options.isoThreshold ?? 0.25),
      sliceX: clamp01(options.sliceX ?? 0.5),
      sliceY: clamp01(options.sliceY ?? 0.5),
      sliceZ: clamp01(options.sliceZ ?? 0.5),
      sliceAxisMask: (options.sliceAxisMask ?? 7) & 7,
      sunDirection: this._normalizeVec3(sunRaw),
      stepJitter: options.stepJitter ?? true,
    };

    // 默认给一个轻量 4×4×4 占位体场，确保不传 data 也可安全构造与上传
    this._data = options.data ?? generateOceanTsdVolume(4, 4, 4, 'temperature');
    this._packedVolume = packVolumeToR8(this._data, this._data.minVal, this._data.maxVal);
    this._tfRGBA = buildTransferFunctionRGBA(this._colorMap, TF_WIDTH);

    // 单位矩阵初始化 viewProj，避免未调用 updateCamera 时 UBO 全零
    this._viewProj[0] = 1;
    this._viewProj[5] = 1;
    this._viewProj[10] = 1;
    this._viewProj[15] = 1;
  }

  get mode(): VolumeRenderMode { return this._mode; }
  get colorMap(): VolumeColorMapName { return this._colorMap; }
  get bounds(): VolumeBounds { return { ...this._bounds }; }
  get data(): VolumeData3D { return this._data; }
  get params(): VolumeParams {
    return {
      ...this._params,
      sunDirection: [...this._params.sunDirection] as [number, number, number],
    };
  }
  get modelMatrix(): Float32Array { return this._modelMatrix; }
  get destroyed(): boolean { return this._destroyed; }

  /** 设置新的 3D 标量体数据（支持不同维度，自动触发纹理重建与上传）。 */
  setData(data: VolumeData3D, minVal?: number, maxVal?: number): void {
    if (data.nx <= 0 || data.ny <= 0 || data.nz <= 0) {
      throw new Error(`Invalid volume dimensions: ${data.nx}x${data.ny}x${data.nz}`);
    }
    const dimsChanged =
      data.nx !== this._data.nx ||
      data.ny !== this._data.ny ||
      data.nz !== this._data.nz;
    this._data = data;
    this._packedVolume = packVolumeToR8(
      data,
      minVal ?? data.minVal,
      maxVal ?? data.maxVal,
    );
    this._volumeDirty = true;
    if (dimsChanged) {
      this._volumeDimsChanged = true;
    }
  }

  /** 更新地理包围盒并重算局部 ENU 模型矩阵。 */
  setBounds(bounds: VolumeBounds): void {
    this._bounds = { ...bounds };
    this._frame = computeEnuBoxFrame(this._bounds);
    this._modelMatrix = buildVolumeBoxModelMatrix(this._bounds);
  }

  /** 切换传递函数色带。 */
  setColorMap(name: VolumeColorMapName): void {
    if (name === this._colorMap && !this._tfDirty) return;
    this._colorMap = name;
    this._tfRGBA = buildTransferFunctionRGBA(name, TF_WIDTH);
    this._tfDirty = true;
  }

  /** 切换渲染模式（raymarch / isosurface / slice / cloud）。 */
  setMode(mode: VolumeRenderMode): void {
    this._mode = mode;
  }

  /** 增量更新步数、阈值、不透明度、切片位置与光照参数。 */
  setParams(partial: Partial<VolumeParams>): void {
    if (partial.steps !== undefined) {
      this._params.steps = this._clampSteps(partial.steps);
    }
    if (partial.opacityScale !== undefined && Number.isFinite(partial.opacityScale)) {
      this._params.opacityScale = Math.max(0.01, partial.opacityScale);
    }
    if (partial.isoThreshold !== undefined) {
      this._params.isoThreshold = clamp01(partial.isoThreshold);
    }
    if (partial.sliceX !== undefined) {
      this._params.sliceX = clamp01(partial.sliceX);
    }
    if (partial.sliceY !== undefined) {
      this._params.sliceY = clamp01(partial.sliceY);
    }
    if (partial.sliceZ !== undefined) {
      this._params.sliceZ = clamp01(partial.sliceZ);
    }
    if (partial.sliceAxisMask !== undefined) {
      this._params.sliceAxisMask = Math.round(partial.sliceAxisMask) & 7;
    }
    if (partial.sunDirection !== undefined) {
      this._params.sunDirection = this._normalizeVec3(partial.sunDirection);
    }
    if (partial.stepJitter !== undefined) {
      this._params.stepJitter = Boolean(partial.stepJitter);
    }
  }

  /** 注入每帧相机状态（Scene.render 自动调用；也可手动调用）。 */
  updateCamera(camera: Camera | VolumeCameraLike): void {
    this._viewProj.set(camera.viewProjectionMatrix.values);
    // 在 f64 下精确将相机 ECEF 位置变换到局部单位立方体空间，消除大坐标 f32 相消
    const { center, east, north, up, scale } = this._frame;
    const dx = camera.position.x - center[0];
    const dy = camera.position.y - center[1];
    const dz = camera.position.z - center[2];
    this._cameraLocalPos = [
      (dx * east[0]  + dy * east[1]  + dz * east[2])  / scale[0],
      (dx * north[0] + dy * north[1] + dz * north[2]) / scale[1],
      (dx * up[0]    + dy * up[1]    + dz * up[2])    / scale[2],
    ];
    this._hasCamera = true;
  }

  /**
   * T5 真 HDR 目标格式协议：渲染目标格式变化时重建渲染管线；同格式幂等早退。
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._destroyed) return;
    const current = this._targetFormat ?? this._context?.preferredFormat ?? null;
    if (format === current) return;
    this._targetFormat = format;
    if (this._pipeline) {
      this._pipeline = null;
      this._buildPipeline();
    }
  }

  /** 幂等初始化 GPU 缓冲、纹理、采样器、管线与 BindGroup。 */
  prepare(): void {
    if (this._destroyed) return;
    const device = this._context?.device;
    if (!device) return;

    if (!this._vertexBuffer) {
      this._vertexBuffer = device.createBuffer({
        label: 'VolumeRenderer.CubeVertices',
        size: UNIT_CUBE_VERTICES.byteLength,
        usage: BUFFER_USAGE_VERTEX() | BUFFER_USAGE_COPY_DST(),
      });
      this._writeBuffer(this._vertexBuffer, 0, UNIT_CUBE_VERTICES);
    }

    if (!this._indexBuffer) {
      this._indexBuffer = device.createBuffer({
        label: 'VolumeRenderer.CubeIndices',
        size: UNIT_CUBE_INDICES.byteLength,
        usage: BUFFER_USAGE_INDEX() | BUFFER_USAGE_COPY_DST(),
      });
      this._writeBuffer(this._indexBuffer, 0, UNIT_CUBE_INDICES);
    }

    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'VolumeRenderer.Uniforms',
        size: VOLUME_UBO_SIZE,
        usage: BUFFER_USAGE_UNIFORM() | BUFFER_USAGE_COPY_DST(),
      });
    }

    if (!this._volumeSampler) {
      this._volumeSampler = device.createSampler({
        label: 'VolumeRenderer.VolumeSampler',
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
        addressModeW: 'clamp-to-edge',
      });
    }

    if (!this._tfSampler) {
      this._tfSampler = device.createSampler({
        label: 'VolumeRenderer.TFSampler',
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
    }

    if (!this._bgl) {
      const stageVF = SHADER_STAGE_VERTEX() | SHADER_STAGE_FRAGMENT();
      const stageF = SHADER_STAGE_FRAGMENT();
      this._bgl = device.createBindGroupLayout({
        label: 'VolumeRenderer.BGL',
        entries: [
          { binding: 0, visibility: stageVF, buffer: { type: 'uniform' } },
          { binding: 1, visibility: stageF,  texture: { viewDimension: '3d', sampleType: 'float' } },
          { binding: 2, visibility: stageF,  sampler: { type: 'filtering' } },
          { binding: 3, visibility: stageF,  texture: { viewDimension: '2d', sampleType: 'float' } },
          { binding: 4, visibility: stageF,  sampler: { type: 'filtering' } },
        ],
      });
    }

    if (!this._shaderModule) {
      const ctx = this._context!;
      this._shaderModule =
        typeof ctx.createShaderModule === 'function'
          ? ctx.createShaderModule(VOLUME_SHADER, 'VolumeRenderer.Shader')
          : device.createShaderModule({ code: VOLUME_SHADER, label: 'VolumeRenderer.Shader' });
    }

    if (!this._tfTexture) {
      this._tfTexture = device.createTexture({
        label: 'VolumeRenderer.TFTexture',
        size: [TF_WIDTH, 1, 1],
        format: 'rgba8unorm',
        dimension: '2d',
        usage: TEXTURE_USAGE_BINDING() | TEXTURE_USAGE_COPY_DST(),
      });
      this._tfDirty = true;
    }

    if (!this._volumeTexture || this._volumeDimsChanged) {
      this._volumeTexture?.destroy();
      this._volumeTexture = device.createTexture({
        label: 'VolumeRenderer.VolumeTexture3D',
        size: [this._data.nx, this._data.ny, this._data.nz],
        format: 'r8unorm',
        dimension: '3d',
        usage: TEXTURE_USAGE_BINDING() | TEXTURE_USAGE_COPY_DST(),
      });
      this._volumeDimsChanged = false;
      this._volumeDirty = true;
      this._bindGroup = null;
    }

    if (this._volumeDirty) {
      this._uploadVolumeTexture(device);
    }

    if (this._tfDirty) {
      this._uploadTFTexture(device);
    }

    if (!this._pipeline) {
      this._buildPipeline();
    }

    if (!this._bindGroup) {
      this._rebuildBindGroup(device);
    }
  }

  /** 执行单帧 3D 体渲染 Pass，以预乘 Alpha 叠加到场景渲染目标上。 */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed || !this.show) return;
    if (!this._context?.device) return;

    this.prepare();

    const pipeline = this._pipeline;
    const bindGroup = this._bindGroup;
    const vertexBuffer = this._vertexBuffer;
    const indexBuffer = this._indexBuffer;
    const uniformBuffer = this._uniformBuffer;
    if (!pipeline || !bindGroup || !vertexBuffer || !indexBuffer || !uniformBuffer) {
      return;
    }

    this._packUniforms(time);
    this._writeBuffer(uniformBuffer, 0, this._uniformData);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [
        {
          view: target,
          loadOp: 'load',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint16');
    pass.drawIndexed(UNIT_CUBE_INDICES.length);
    pass.end();
  }

  /** 幂等销毁全部 GPU 资源。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._vertexBuffer?.destroy();
    this._indexBuffer?.destroy();
    this._uniformBuffer?.destroy();
    this._volumeTexture?.destroy();
    this._tfTexture?.destroy();
    this._vertexBuffer = null;
    this._indexBuffer = null;
    this._uniformBuffer = null;
    this._volumeTexture = null;
    this._tfTexture = null;
    this._volumeSampler = null;
    this._tfSampler = null;
    this._bgl = null;
    this._shaderModule = null;
    this._pipeline = null;
    this._bindGroup = null;
  }

  /* ── 内部实现 ── */

  private _writeBuffer(buffer: GPUBuffer, offset: number, data: BufferSource): void {
    const ctx = this._context;
    if (!ctx) return;
    if (typeof ctx.writeBuffer === 'function') {
      ctx.writeBuffer(buffer, offset, data);
    } else {
      ctx.device.queue.writeBuffer(buffer, offset, data);
    }
  }

  private _uploadVolumeTexture(device: GPUDevice): void {
    if (!this._volumeTexture) return;
    const { nx, ny, nz } = this._data;
    const { buffer, bytesPerRow } = alignVolumeR8ForUpload(this._packedVolume, nx, ny, nz);
    device.queue.writeTexture(
      { texture: this._volumeTexture },
      buffer,
      { bytesPerRow, rowsPerImage: ny },
      [nx, ny, nz],
    );
    this._volumeDirty = false;
  }

  private _uploadTFTexture(device: GPUDevice): void {
    if (!this._tfTexture) return;
    device.queue.writeTexture(
      { texture: this._tfTexture },
      this._tfRGBA,
      { bytesPerRow: TF_WIDTH * 4, rowsPerImage: 1 },
      [TF_WIDTH, 1, 1],
    );
    this._tfDirty = false;
  }

  private _buildPipeline(): void {
    const device = this._context?.device;
    if (!device || !this._bgl || !this._shaderModule) return;
    const format = this._targetFormat ?? this._context!.preferredFormat;
    this._pipeline = device.createRenderPipeline({
      label: 'VolumeRenderer.Pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
      vertex: {
        module: this._shaderModule,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 12,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          },
        ],
      },
      fragment: {
        module: this._shaderModule,
        entryPoint: 'fs_main',
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: {
        topology: 'triangle-list',
        frontFace: 'ccw',
        cullMode: 'front', // 绘背面：兼容相机在盒外与盒内两种视角
      },
    });
  }

  private _rebuildBindGroup(device: GPUDevice): void {
    if (
      !this._bgl ||
      !this._uniformBuffer ||
      !this._volumeTexture ||
      !this._volumeSampler ||
      !this._tfTexture ||
      !this._tfSampler
    ) {
      return;
    }
    this._bindGroup = device.createBindGroup({
      label: 'VolumeRenderer.BindGroup',
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: this._volumeTexture.createView({ dimension: '3d' }) },
        { binding: 2, resource: this._volumeSampler },
        { binding: 3, resource: this._tfTexture.createView({ dimension: '2d' }) },
        { binding: 4, resource: this._tfSampler },
      ],
    });
  }

  private _packUniforms(time: number): void {
    const d = this._uniformData;
    d.set(this._viewProj, VOLUME_UBO_OFFSETS.viewProj >> 2);
    d.set(this._modelMatrix, VOLUME_UBO_OFFSETS.modelMatrix >> 2);

    const camOff = VOLUME_UBO_OFFSETS.cameraLocalPos >> 2;
    d[camOff]     = this._cameraLocalPos[0];
    d[camOff + 1] = this._cameraLocalPos[1];
    d[camOff + 2] = this._cameraLocalPos[2];
    d[camOff + 3] = Number.isFinite(time) ? time : 0;

    const p0 = VOLUME_UBO_OFFSETS.params0 >> 2;
    d[p0]     = MODE_TO_INDEX[this._mode];
    d[p0 + 1] = this._params.steps;
    d[p0 + 2] = this._params.opacityScale;
    d[p0 + 3] = this._params.isoThreshold;

    const p1 = VOLUME_UBO_OFFSETS.params1 >> 2;
    d[p1]     = this._params.sliceX;
    d[p1 + 1] = this._params.sliceY;
    d[p1 + 2] = this._params.sliceZ;
    d[p1 + 3] = this._params.sliceAxisMask;

    const sun = VOLUME_UBO_OFFSETS.sunDir >> 2;
    d[sun]     = this._params.sunDirection[0];
    d[sun + 1] = this._params.sunDirection[1];
    d[sun + 2] = this._params.sunDirection[2];
    d[sun + 3] = this._params.stepJitter ? 1.0 : 0.0;

    const vs = VOLUME_UBO_OFFSETS.volumeSize >> 2;
    d[vs]     = this._data.nx;
    d[vs + 1] = this._data.ny;
    d[vs + 2] = this._data.nz;
    d[vs + 3] = 0.015;

    const ba = VOLUME_UBO_OFFSETS.boxAspect >> 2;
    const maxAxis = Math.max(this._frame.scale[0], this._frame.scale[1], this._frame.scale[2], 1e-9);
    d[ba]     = this._frame.scale[0] / maxAxis;
    d[ba + 1] = this._frame.scale[1] / maxAxis;
    d[ba + 2] = this._frame.scale[2] / maxAxis;
    d[ba + 3] = this._hasCamera ? 1.0 : 0.0;
  }

  private _clampSteps(steps: number): number {
    if (!Number.isFinite(steps)) return 96;
    return Math.max(16, Math.min(256, Math.round(steps)));
  }

  private _normalizeVec3(v: [number, number, number]): [number, number, number] {
    const len = Math.hypot(v[0], v[1], v[2]);
    if (!Number.isFinite(len) || len < 1e-6) {
      return [0.5, 0.4, 0.76811457];
    }
    return [v[0] / len, v[1] / len, v[2] / len];
  }
}

export default VolumeRenderer;
