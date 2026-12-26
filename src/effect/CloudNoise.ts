/**
 * CloudNoise — 体积云 3D 噪声体素（W2 波 B，纯 CPU、确定性、可单测）。
 *
 * 为什么在 CPU 生成：WebGPU Core 不保证 3D 存储纹理可写（3D storage 属可选能力），
 * 而 64³ + 32³ 只在启动时算一次（实测数十~数百 ms），之后作为 `texture_3d<f32>`
 * 常驻显存，被 raymarch / light march / 云影 compute 三处共用。
 *
 * 两份体素（RGBA8；所有频率取整数周期 → 三轴无缝平铺，采样器 repeat + linear）：
 *  - 形状 64³（CLOUD_SHAPE_NOISE_SIZE）：
 *      R = Perlin-Worley：低频 Perlin fbm（4 倍频，周期 4/8/16/32）用低频 Worley fbm
 *          重映射：remap(perlin, 0, 1, worleyFbm, 1)（Schneider 2015《Horizon Zero Dawn》）；
 *      G/B/A = 倒置 Worley（1 − F1）三个倍频：周期 4 / 8 / 16（每级 ×2）。
 *  - 细节 32³（CLOUD_DETAIL_NOISE_SIZE）：
 *      R/G/B/A = 倒置 Worley 四个倍频：周期 4 / 8 / 16 / 32。
 *
 * 与任务书的一处口径说明：任务书把「remap(perlin, worley − 1, 1, 0, 1)」写在 R 通道的生成上；
 * 该式（= remap(r, lowFbm − 1, 1, 0, 1)）在 Schneider 原文里是**着色器**把 shape.r 转成形状
 * SDF 的那一步（见 VolumetricCloudShader.ts 的 vcShapeDensity），纹理 R 通道本体是 Perlin-Worley
 * （remap(perlin, 0, 1, worleyFbm, 1)）。两处按原文分工：若 R 也用 −1 下界式生成，值域会挤在
 * [0.5, 1] 窄带、云形缺空隙与对比。
 *
 * 确定性：全部特征点 / 梯度取自整数格点哈希（mix32 + Math.imul），不用 Math.random；同 seed
 * 逐字节相同。周期平铺 = 格点坐标对周期取模，跨边界距离仍按未取模的邻格坐标求。
 */

export const CLOUD_SHAPE_NOISE_SIZE = 64;
export const CLOUD_DETAIL_NOISE_SIZE = 32;

/** 一份 RGBA8 体素：data 长度 = size³ × 4（索引 = ((z·size + y)·size + x)·4 + 通道）。 */
export interface CloudNoiseVolume { readonly data: Uint8Array; readonly size: number; }
/** 形状 + 细节两份体素。 */
export interface CloudNoiseSet { readonly shape: CloudNoiseVolume; readonly detail: CloudNoiseVolume; }

/** 缺省种子（固定；换种子 = 另一套云形，分布统计不变）。 */
const DEFAULT_SEED = 0x51c10d5;
/** 倒置 Worley 的距离归一：w = clamp(1 − F1·WORLEY_DIST_SCALE, 0, 1)（F1 为格单位）。 */
const WORLEY_DIST_SCALE = 1.05;
/** Perlin fbm 增益：把 3D 梯度噪声的窄分布（σ≈0.16）拉伸到铺满 0..1。 */
const PERLIN_GAIN = 1.6;
/** 形状通道 Worley 倍频周期 / 细节通道 Worley 倍频周期。 */
const SHAPE_WORLEY_PERIODS = [4, 8, 16] as const;
const DETAIL_WORLEY_PERIODS = [4, 8, 16, 32] as const;
/** Perlin fbm 倍频周期与幅度（4 倍频，标准 1/2 衰减）。 */
const PERLIN_PERIODS = [4, 8, 16, 32] as const;
const PERLIN_AMPS = [0.5, 0.25, 0.125, 0.0625] as const;

/** 12 个标准 Perlin 梯度方向（12 项表；取 16 取模索引到表尾重复项亦可，这里用 16 项展开避免取模）。 */
const GRAD3 = new Float32Array([
  1, 1, 0, -1, 1, 0, 1, -1, 0, -1, -1, 0,
  1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, -1,
  0, 1, 1, 0, -1, 1, 0, 1, -1, 0, -1, -1,
  1, 1, 0, -1, 1, 0, 0, -1, 1, 0, -1, -1,
]);

/** 32 位整数雪崩混合（lowbias32，C. Wellons）→ uint32。 */
function mix32(h: number): number {
  let x = h | 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

/** 整数格点 (cx,cy,cz) 的哈希（salt 区分通道 / 倍频；seed 区分整套噪声）。 */
function cellHash(cx: number, cy: number, cz: number, seed: number, salt: number): number {
  const k = (Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)
    ^ Math.imul(seed | 0, 2654435761) ^ Math.imul(salt | 0, 40503)) | 0;
  return mix32(k);
}

/**
 * Worley 特征点格：period³ 个格，每格一点 (fx,fy,fz) ∈ [0,1)³（各取哈希的 10 bit，精度 1/1024）。
 * 预生成成平铺数组——热循环里只读内存、不再做哈希。
 */
function makeWorleyLattice(period: number, seed: number, salt: number): Float32Array {
  const pts = new Float32Array(period * period * period * 3);
  let o = 0;
  for (let z = 0; z < period; z++) {
    for (let y = 0; y < period; y++) {
      for (let x = 0; x < period; x++) {
        const h = cellHash(x, y, z, seed, salt);
        pts[o++] = (h & 0x3ff) / 1024;
        pts[o++] = ((h >>> 10) & 0x3ff) / 1024;
        pts[o++] = ((h >>> 20) & 0x3ff) / 1024;
      }
    }
  }
  return pts;
}

/**
 * 倒置 Worley（1 − F1·scale，钳 0..1）。u 为格坐标（[0, period)）；对 3×3×3 邻格取最近特征点，
 * 邻格索引对 period 取模（周期平铺），距离用未取模的 (dx,dy,dz) 偏移 → 跨边界连续。
 */
function worleyInverted(pts: Float32Array, period: number, ux: number, uy: number, uz: number): number {
  const cx = Math.floor(ux), cy = Math.floor(uy), cz = Math.floor(uz);
  const fx = ux - cx, fy = uy - cy, fz = uz - cz;
  let best = 9;
  for (let dz = -1; dz <= 1; dz++) {
    let nz = cz + dz;
    if (nz < 0) nz += period; else if (nz >= period) nz -= period;
    const baseZ = nz * period * period;
    for (let dy = -1; dy <= 1; dy++) {
      let ny = cy + dy;
      if (ny < 0) ny += period; else if (ny >= period) ny -= period;
      const baseZY = baseZ + ny * period;
      for (let dx = -1; dx <= 1; dx++) {
        let nx = cx + dx;
        if (nx < 0) nx += period; else if (nx >= period) nx -= period;
        const o = (baseZY + nx) * 3;
        const px = pts[o] + dx - fx;
        const py = pts[o + 1] + dy - fy;
        const pz = pts[o + 2] + dz - fz;
        const d2 = px * px + py * py + pz * pz;
        if (d2 < best) best = d2;
      }
    }
  }
  const w = 1 - Math.sqrt(best) * WORLEY_DIST_SCALE;
  return w < 0 ? 0 : w > 1 ? 1 : w;
}

/** Perlin 梯度格：period³ 个格，每格一个 GRAD3 方向（预生成）。 */
function makeGradientLattice(period: number, seed: number, salt: number): Float32Array {
  const g = new Float32Array(period * period * period * 3);
  let o = 0;
  for (let z = 0; z < period; z++) {
    for (let y = 0; y < period; y++) {
      for (let x = 0; x < period; x++) {
        const gi = (cellHash(x, y, z, seed, salt) & 15) * 3;
        g[o++] = GRAD3[gi];
        g[o++] = GRAD3[gi + 1];
        g[o++] = GRAD3[gi + 2];
      }
    }
  }
  return g;
}

/** 周期 Perlin 梯度噪声（五次 fade；返回值约在 [−0.8, 0.8]）。u 为格坐标（[0, period)）。 */
function perlinAt(grads: Float32Array, period: number, ux: number, uy: number, uz: number): number {
  const cx = Math.floor(ux), cy = Math.floor(uy), cz = Math.floor(uz);
  const fx = ux - cx, fy = uy - cy, fz = uz - cz;
  const tx = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const ty = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
  const tz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  let acc = 0;
  for (let dz = 0; dz < 2; dz++) {
    let nz = cz + dz; if (nz >= period) nz -= period;
    const wz = dz === 0 ? 1 - tz : tz;
    const baseZ = nz * period * period;
    for (let dy = 0; dy < 2; dy++) {
      let ny = cy + dy; if (ny >= period) ny -= period;
      const wyz = (dy === 0 ? 1 - ty : ty) * wz;
      const baseZY = baseZ + ny * period;
      for (let dx = 0; dx < 2; dx++) {
        let nx = cx + dx; if (nx >= period) nx -= period;
        const o = (baseZY + nx) * 3;
        const w = (dx === 0 ? 1 - tx : tx) * wyz;
        acc += w * (grads[o] * (fx - dx) + grads[o + 1] * (fy - dy) + grads[o + 2] * (fz - dz));
      }
    }
  }
  return acc;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** 体素 → 字节：钳 0..1 后四舍五入到 0..255。 */
function toByte(v: number): number {
  const c = clamp01(v);
  return (c * 255 + 0.5) | 0;
}

/**
 * 形状体素（size³ RGBA8）：R = Perlin-Worley，G/B/A = 倒置 Worley 三倍频。
 * 热循环内不分配对象（格 / 梯度表与输出都在外面建好）。
 */
function buildShapeVolume(size: number, seed: number): Uint8Array {
  const data = new Uint8Array(size * size * size * 4);
  const wp = SHAPE_WORLEY_PERIODS;
  const worley = [makeWorleyLattice(wp[0], seed, 0x101), makeWorleyLattice(wp[1], seed, 0x102), makeWorleyLattice(wp[2], seed, 0x103)];
  const grads = PERLIN_PERIODS.map((p, k) => makeGradientLattice(p, seed, 0x201 + k * 17));
  const ampSum = PERLIN_AMPS.reduce((a, b) => a + b, 0);
  const inv = 1 / size;
  let o = 0;
  for (let z = 0; z < size; z++) {
    const uz = (z + 0.5) * inv;
    for (let y = 0; y < size; y++) {
      const uy = (y + 0.5) * inv;
      for (let x = 0; x < size; x++) {
        const ux = (x + 0.5) * inv;
        const g = worleyInverted(worley[0], wp[0], ux * wp[0], uy * wp[0], uz * wp[0]);
        const b = worleyInverted(worley[1], wp[1], ux * wp[1], uy * wp[1], uz * wp[1]);
        const a = worleyInverted(worley[2], wp[2], ux * wp[2], uy * wp[2], uz * wp[2]);
        let fbm = 0;
        for (let k = 0; k < PERLIN_PERIODS.length; k++) {
          const p = PERLIN_PERIODS[k];
          fbm += PERLIN_AMPS[k] * perlinAt(grads[k], p, ux * p, uy * p, uz * p);
        }
        // Perlin fbm → [0,1]（增益拉伸窄分布），再用低频 Worley fbm 重映射 = Perlin-Worley。
        const perlin = clamp01(0.5 + (fbm / ampSum) * PERLIN_GAIN);
        const wLow = clamp01(g * 0.625 + b * 0.25 + a * 0.125);
        data[o++] = toByte(wLow + perlin * (1 - wLow));
        data[o++] = toByte(g);
        data[o++] = toByte(b);
        data[o++] = toByte(a);
      }
    }
  }
  return data;
}

/** 细节体素（size³ RGBA8）：四个倒置 Worley 倍频各占一通道。 */
function buildDetailVolume(size: number, seed: number): Uint8Array {
  const data = new Uint8Array(size * size * size * 4);
  const dp = DETAIL_WORLEY_PERIODS;
  const worley = dp.map((p, k) => makeWorleyLattice(p, seed, 0x301 + k * 29));
  const inv = 1 / size;
  let o = 0;
  for (let z = 0; z < size; z++) {
    const uz = (z + 0.5) * inv;
    for (let y = 0; y < size; y++) {
      const uy = (y + 0.5) * inv;
      for (let x = 0; x < size; x++) {
        const ux = (x + 0.5) * inv;
        for (let k = 0; k < dp.length; k++) {
          const p = dp[k];
          data[o++] = toByte(worleyInverted(worley[k], p, ux * p, uy * p, uz * p));
        }
      }
    }
  }
  return data;
}

/**
 * 生成体积云噪声集（确定性：同 seed 逐字节相同；缺省种子固定）。
 * @param seed 整数种子（非整数 / 非有限值抛 RangeError——先校验再生成）
 */
export function createCloudNoise(seed: number = DEFAULT_SEED): CloudNoiseSet {
  if (!Number.isInteger(seed)) {
    throw new RangeError(`createCloudNoise: seed 须为整数，收到 ${seed}`);
  }
  return {
    shape: { data: buildShapeVolume(CLOUD_SHAPE_NOISE_SIZE, seed), size: CLOUD_SHAPE_NOISE_SIZE },
    detail: { data: buildDetailVolume(CLOUD_DETAIL_NOISE_SIZE, seed), size: CLOUD_DETAIL_NOISE_SIZE },
  };
}
