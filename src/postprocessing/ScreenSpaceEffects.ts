import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from '../effect/EffectManager';
import type { Context } from '../renderer/Context';

/** 屏幕后期/传感器成像风格预设。 */
export type PostFilterPreset =
  | 'none'
  | 'thermal'
  | 'nightvision'
  | 'film'
  | 'tiltshift'
  | 'drone_osd'
  | 'cinematic_lut'
  | 'ssao_preview';

/** 自动曝光配置。 */
export interface AutoExposureOptions {
  /** 目标中间灰亮度（经典值 0.18）。 */
  targetKey?: number;
  /** 亮部适应速度（1/s）。 */
  adaptSpeedUp?: number;
  /** 暗部适应速度（1/s）。 */
  adaptSpeedDown?: number;
  minExposure?: number;
  maxExposure?: number;
}

/** 确定性线性同余伪随机数（用于 SSAO 采样核与旋转噪声）。 */
function lcg(seed: number): () => number {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/**
 * 生成切线空间单位半球内 SSAO 采样核（长度 `sampleCount * 4` 便于直接写入 `array<vec4<f32>>`）。
 * 样本全部满足 `z >= 0`、`length <= 1` 且采用二次加速分布使更多样本聚集在原点附近。
 * 返回类型钉 `Float32Array<ArrayBuffer>`（TS 5.7 泛型 TypedArray）：可直接作
 * `queue.writeBuffer` 的 BufferSource 上传（SsaoPass 采样核 UBO）。
 */
export function generateSsaoKernel(sampleCount: number = 16, seed: number = 42): Float32Array<ArrayBuffer> {
  const n = Math.max(4, Math.min(64, Math.floor(sampleCount)));
  const rand = lcg(seed);
  const out = new Float32Array(n * 4);

  for (let i = 0; i < n; i++) {
    let x = rand() * 2 - 1;
    let y = rand() * 2 - 1;
    let z = rand(); // 严格上半球 [0, 1)
    const len = Math.hypot(x, y, z) || 1;
    x /= len;
    y /= len;
    z /= len;

    // 加速缩放：越靠前的样本越靠近核心
    const t = i / n;
    const scale = 0.1 + 0.9 * t * t;
    const mag = scale * (0.3 + 0.7 * rand());
    // 压扁系数：法线分量取平方根（z ∈ [0,1) → √z 更大？否——这里取 z 的 1.6 次幂把样本
    // 推向切平面（近地平线方向），因为楼群场景的遮蔽体几乎都在地平线方向（墙面、邻楼），
    // 朝天的样本在屏幕空间里只会落到更远的地面、永远测不到遮蔽（2026-12-04 真机 CPU 参考：
    // 均匀半球核贴墙 1 px 带平均 AO 0.85，压扁后同等样本数暗带明显加宽）。
    const flat = 1.6;

    out[i * 4 + 0] = x * mag;
    out[i * 4 + 1] = y * mag;
    out[i * 4 + 2] = Math.pow(z, flat) * mag;
    out[i * 4 + 3] = 0;
  }
  return out;
}

/**
 * 生成 `size × size` 的 SSAO 切线空间随机旋转向量（RGBA float32，z=0）。
 */
export function generateSsaoNoise(size: number = 4, seed: number = 1337): Float32Array {
  const s = Math.max(2, Math.min(16, Math.floor(size)));
  const rand = lcg(seed);
  const out = new Float32Array(s * s * 4);
  for (let i = 0; i < s * s; i++) {
    const angle = rand() * Math.PI * 2;
    out[i * 4 + 0] = Math.cos(angle);
    out[i * 4 + 1] = Math.sin(angle);
    out[i * 4 + 2] = 0;
    out[i * 4 + 3] = 1;
  }
  return out;
}

/**
 * 物理自动曝光纯函数：根据当前画面平均亮度平滑调节曝光倍率。
 * 亮场景降低曝光、暗场景提升曝光；对 0 / NaN / 负 dt 做安全钳制。
 */
export function computeAutoExposure(
  avgLuminance: number,
  currentExposure: number,
  dtSec: number,
  options?: AutoExposureOptions,
): number {
  const key = options?.targetKey ?? 0.18;
  const speedUp = options?.adaptSpeedUp ?? 2.5;
  const speedDown = options?.adaptSpeedDown ?? 1.2;
  const minExp = options?.minExposure ?? 0.25;
  const maxExp = options?.maxExposure ?? 4.0;

  const safeCur = Number.isFinite(currentExposure)
    ? Math.max(minExp, Math.min(maxExp, currentExposure))
    : 1.0;
  if (!Number.isFinite(avgLuminance) || !Number.isFinite(dtSec) || dtSec <= 0) {
    return safeCur;
  }

  const clampedLum = Math.max(1e-3, avgLuminance);
  const targetExposure = Math.max(minExp, Math.min(maxExp, key / clampedLum));
  const rate = targetExposure < safeCur ? speedUp : speedDown;
  const alpha = 1 - Math.exp(-Math.max(0, dtSec) * Math.max(0, rate));
  return safeCur + (targetExposure - safeCur) * alpha;
}

/**
 * 生成 3D LUT（`size × size × size × 4` RGBA Uint8Array）用于颜色分级与传感器成像风格映射。
 */
export function buildColorGradingLut(
  preset: PostFilterPreset,
  size: number = 16,
): Uint8Array {
  const n = Math.max(4, Math.min(32, Math.floor(size)));
  const out = new Uint8Array(n * n * n * 4);

  const clamp255 = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));

  for (let bz = 0; bz < n; bz++) {
    const b = bz / (n - 1);
    for (let gy = 0; gy < n; gy++) {
      const g = gy / (n - 1);
      for (let rx = 0; rx < n; rx++) {
        const r = rx / (n - 1);
        const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let or = r;
        let og = g;
        let ob = b;

        switch (preset) {
          case 'thermal': {
            // 铁红热成像调色板：深紫 → 橙红 → 亮黄 → 炽白
            or = Math.min(1, Math.max(0, luma * 1.85));
            og = Math.min(1, Math.max(0, (luma - 0.35) * 1.7));
            ob = Math.min(1, Math.max(0, luma < 0.35 ? 0.15 + luma * 1.2 : (luma - 0.75) * 4.0));
            break;
          }
          case 'nightvision': {
            // 绿荧光夜视仪增强暗部
            const boosted = Math.pow(luma, 0.75);
            or = boosted * 0.16;
            og = Math.min(1, boosted * 1.15);
            ob = boosted * 0.22;
            break;
          }
          case 'film': {
            // 胶片暖高光 + 轻微青暗部 + S 曲线对比
            const sCurve = (x: number) => x * x * (3 - 2 * x);
            or = Math.min(1, sCurve(r) * 1.04 + 0.02);
            og = Math.min(1, sCurve(g) * 1.0);
            ob = Math.min(1, sCurve(b) * 0.92 + 0.04 * (1 - luma));
            break;
          }
          case 'cinematic_lut': {
            // Teal & Orange 电影感色调分离
            or = Math.min(1, r * (0.94 + 0.18 * luma));
            og = Math.min(1, g * 0.99);
            ob = Math.min(1, b * (1.12 - 0.22 * luma));
            break;
          }
          default:
            break;
        }

        const idx = ((bz * n + gy) * n + rx) * 4;
        out[idx + 0] = clamp255(or);
        out[idx + 1] = clamp255(og);
        out[idx + 2] = clamp255(ob);
        out[idx + 3] = 255;
      }
    }
  }
  return out;
}

/** SSAO 屏幕空间环境光遮蔽 WGSL 着色器（深度+法线半球采样，uv→NDC 严格竖直翻转）。 */
export const SSAO_WGSL = /* wgsl */ `
struct SsaoParams {
  // x=radius, y=bias, z=intensity, w=sampleCount
  cfg: vec4<f32>,
  // x=invWidth, y=invHeight, z=near, w=far
  screen: vec4<f32>,
  kernel: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> params: SsaoParams;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
@group(0) @binding(2) var normalTex: texture_2d<f32>;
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
  // uv.y = 0 在屏顶（NDC +1），uv.y = 1 在屏底（NDC -1）
  out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let centerDepth = textureSampleLevel(depthTex, linSampler, in.uv, 0.0).r;
  let nRaw = textureSampleLevel(normalTex, linSampler, in.uv, 0.0).xyz;
  if (length(nRaw) < 1e-4) {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
  }
  let N = normalize(nRaw);
  let radius = params.cfg.x;
  let bias = params.cfg.y;
  let count = min(16u, u32(max(1.0, params.cfg.w)));
  var occlusion = 0.0;

  let hashAngle = fract(sin(dot(in.uv * 1024.0, vec2<f32>(12.9898, 78.233))) * 43758.5453) * 6.2831853;
  let ca = cos(hashAngle);
  let sa = sin(hashAngle);

  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let k = params.kernel[i].xyz;
    let rx = k.x * ca - k.y * sa;
    let ry = k.x * sa + k.y * ca;
    let sampleUv = clamp(in.uv + vec2<f32>(rx, ry) * radius * params.screen.xy * 64.0, vec2<f32>(0.0), vec2<f32>(1.0));
    let sampleDepth = textureSampleLevel(depthTex, linSampler, sampleUv, 0.0).r;
    let dz = centerDepth - sampleDepth;
    let rangeCheck = smoothstep(0.0, 1.0, radius / max(abs(dz), 1e-5));
    if (dz > bias) {
      occlusion += rangeCheck * (0.5 + 0.5 * max(0.0, dot(N, normalize(vec3<f32>(rx, ry, max(0.1, k.z))))));
    }
  }
  let ao = clamp(1.0 - (occlusion / f32(count)) * params.cfg.z, 0.0, 1.0);
  return vec4<f32>(ao, ao, ao, 1.0);
}
`;

const PRESET_TO_ID: Record<PostFilterPreset, number> = {
  none: 0,
  thermal: 1,
  nightvision: 2,
  film: 3,
  tiltshift: 4,
  drone_osd: 5,
  cinematic_lut: 6,
  ssao_preview: 7,
};

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** 铁红热成像 5 段调色板（与 SENSOR_POST_WGSL 中 thermalIronbow 完全一致）：暗→深紫，亮→橙红→炽白。 */
function evalThermalIronbow(tIn: number): [number, number, number] {
  const t = clamp01(tIn);
  const c0: [number, number, number] = [0.10, 0.02, 0.28];
  const c1: [number, number, number] = [0.62, 0.08, 0.42];
  const c2: [number, number, number] = [0.96, 0.44, 0.06];
  const c3: [number, number, number] = [1.00, 0.90, 0.25];
  const c4: [number, number, number] = [1.00, 1.00, 0.96];
  if (t < 0.30) {
    const k = t / 0.30;
    return [lerp(c0[0], c1[0], k), lerp(c0[1], c1[1], k), lerp(c0[2], c1[2], k)];
  }
  if (t < 0.62) {
    const k = (t - 0.30) / 0.32;
    return [lerp(c1[0], c2[0], k), lerp(c1[1], c2[1], k), lerp(c1[2], c2[2], k)];
  }
  if (t < 0.85) {
    const k = (t - 0.62) / 0.23;
    return [lerp(c2[0], c3[0], k), lerp(c2[1], c3[1], k), lerp(c2[2], c3[2], k)];
  }
  const k = (t - 0.85) / 0.15;
  return [lerp(c3[0], c4[0], k), lerp(c3[1], c4[1], k), lerp(c3[2], c4[2], k)];
}

/**
 * 纯函数：基于场景 RGB 执行传感器成像/电影色彩分级（与 SENSOR_POST_WGSL 场景色分支同一套数学）。
 *
 * - `thermal`：按亮度映射铁红调色板（0 → 深紫，1 → 炽白）；
 * - `nightvision`：绿荧光 × 亮度增强；
 * - `film`：三通道胶片 S 曲线 + 暖高光 + 颗粒；
 * - `tiltshift` / `drone_osd` / `cinematic_lut` / `ssao_preview`：叠加场景亮度分级；
 * - `none` 或 `intensity <= 0`：返回钳制非负后的原色。
 */
export function applySensorGrade(
  preset: PostFilterPreset,
  sceneRgb: readonly [number, number, number],
  intensity: number = 1,
  exposure: number = 1,
  noise: number = 0,
): [number, number, number] {
  const baseR = Number.isFinite(sceneRgb[0]) ? Math.max(0, sceneRgb[0]) : 0;
  const baseG = Number.isFinite(sceneRgb[1]) ? Math.max(0, sceneRgb[1]) : 0;
  const baseB = Number.isFinite(sceneRgb[2]) ? Math.max(0, sceneRgb[2]) : 0;
  const inten = Number.isFinite(intensity) ? clamp01(intensity) : 0;
  if (preset === 'none' || inten <= 1e-4) {
    return [baseR, baseG, baseB];
  }

  const expScale = Number.isFinite(exposure) ? Math.max(0.25, Math.min(4.0, exposure)) : 1.0;
  const nVal = Number.isFinite(noise) ? noise : 0;
  const er = baseR * expScale;
  const eg = baseG * expScale;
  const eb = baseB * expScale;
  const rawLuma = 0.2126 * er + 0.7152 * eg + 0.0722 * eb;
  const luma = clamp01((rawLuma / (rawLuma + 0.35)) * 1.35);

  let gr = er;
  let gg = eg;
  let gb = eb;

  switch (preset) {
    case 'thermal': {
      const thermalT = clamp01(luma + nVal * 0.35);
      [gr, gg, gb] = evalThermalIronbow(thermalT);
      break;
    }
    case 'nightvision': {
      const boosted = clamp01(Math.pow(Math.max(luma, 0), 0.68) * 1.15 + nVal * 0.25);
      gr = boosted * 0.14;
      gg = Math.min(1.0, boosted * 1.05 + 0.04);
      gb = boosted * 0.20;
      break;
    }
    case 'film': {
      const cr = clamp01((er / (er + 0.35)) * 1.35);
      const cg = clamp01((eg / (eg + 0.35)) * 1.35);
      const cb = clamp01((eb / (eb + 0.35)) * 1.35);
      const sr = cr * cr * (3 - 2 * cr);
      const sg = cg * cg * (3 - 2 * cg);
      const sb = cb * cb * (3 - 2 * cb);
      gr = clamp01(sr * 1.08 + 0.03 + nVal * 0.18);
      gg = clamp01(sg * 1.00 + 0.01 + nVal * 0.15);
      gb = clamp01(sb * 0.86 + 0.02 * (1 - luma) + nVal * 0.12);
      break;
    }
    case 'tiltshift': {
      const boost = 0.95 + 0.12 * luma;
      gr = Math.min(1.5, Math.max(0, er * boost + 0.04 * luma));
      gg = Math.min(1.5, Math.max(0, eg * boost + 0.05 * luma));
      gb = Math.min(1.5, Math.max(0, eb * boost + 0.07 * luma));
      break;
    }
    case 'drone_osd': {
      gr = Math.min(1.5, Math.max(0, lerp(luma, er, 0.65) * 0.92 + nVal * 0.15));
      gg = Math.min(1.5, Math.max(0, lerp(luma, eg, 0.65) * 1.04 + nVal * 0.15));
      gb = Math.min(1.5, Math.max(0, lerp(luma, eb, 0.65) * 0.98 + nVal * 0.15));
      break;
    }
    case 'cinematic_lut': {
      const cr = clamp01((er / (er + 0.35)) * 1.35);
      const cg = clamp01((eg / (eg + 0.35)) * 1.35);
      const cb = clamp01((eb / (eb + 0.35)) * 1.35);
      gr = clamp01(cr * (0.90 + 0.24 * luma) + nVal * 0.08);
      gg = clamp01(cg * 0.98 + nVal * 0.08);
      gb = clamp01(cb * (1.16 - 0.30 * luma) + nVal * 0.08);
      break;
    }
    case 'ssao_preview': {
      const v = clamp01(luma * (0.85 + 0.15 * luma) + nVal * 0.05);
      gr = v;
      gg = v;
      gb = v;
      break;
    }
  }

  return [
    lerp(baseR, gr, inten),
    lerp(baseG, gg, inten),
    lerp(baseB, gb, inten),
  ];
}

/** 传感器成像与电影感屏幕后期 WGSL（严格 16B vec4 对齐 + 正确的 uv→NDC 竖直翻转 + 场景色采样双分支）。 */
export const SENSOR_POST_WGSL = /* wgsl */ `
struct SensorFxUniforms {
  // x=presetId, y=intensity, z=timeSec, w=exposure
  p0: vec4<f32>,
  // x=vignette, y=scanline, z=grain, w=focusCenterY
  p1: vec4<f32>,
  // x=hasSceneColor (>=0.5 采样 colorTexture 做场景亮度分级), y/z/w 保留
  p2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SensorFxUniforms;
@group(0) @binding(1) var colorTexture: texture_2d<f32>;
@group(0) @binding(2) var colorSampler: sampler;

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

fn hash21(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn thermalIronbow(tIn: f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3<f32>(0.10, 0.02, 0.28);
  let c1 = vec3<f32>(0.62, 0.08, 0.42);
  let c2 = vec3<f32>(0.96, 0.44, 0.06);
  let c3 = vec3<f32>(1.00, 0.90, 0.25);
  let c4 = vec3<f32>(1.00, 1.00, 0.96);
  if (t < 0.30) {
    return mix(c0, c1, t / 0.30);
  } else if (t < 0.62) {
    return mix(c1, c2, (t - 0.30) / 0.32);
  } else if (t < 0.85) {
    return mix(c2, c3, (t - 0.62) / 0.23);
  }
  return mix(c3, c4, (t - 0.85) / 0.15);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let preset = u32(u.p0.x + 0.5);
  let intensity = clamp(u.p0.y, 0.0, 1.0);
  if (preset == 0u || intensity <= 1e-4) {
    discard;
  }

  let uv = in.uv;
  let centered = uv - vec2<f32>(0.5, 0.5);
  let dist = length(centered);
  let vig = smoothstep(0.32, 0.78, dist) * u.p1.x;
  let noise = (hash21(floor(uv * 512.0) + vec2<f32>(u.p0.z * 37.0, u.p0.z * 19.0)) - 0.5) * u.p1.z;
  let scan = sin(uv.y * 420.0 + u.p0.z * 4.0) * 0.5 + 0.5;
  let hasSceneColor = u.p2.x;

  // ── 旧 overlay 分支（未绑定场景色 / getter 返回 null → 逐位一致零回归）──
  if (hasSceneColor < 0.5) {
    var color = vec3<f32>(0.0);
    var alpha = 0.0;

    if (preset == 1u) {
      // 红外热成像：暖色梯度染色 + 测温十字准星 + 轻微噪声
      let grad = clamp(1.0 - dist * 1.15 + noise * 0.6, 0.0, 1.0);
      color = mix(vec3<f32>(0.22, 0.05, 0.35), vec3<f32>(1.0, 0.58, 0.08), grad);
      let crossX = step(abs(centered.y), 0.002) * step(abs(centered.x), 0.035);
      let crossY = step(abs(centered.x), 0.0014) * step(abs(centered.y), 0.05);
      let reticle = max(crossX, crossY);
      color = mix(color, vec3<f32>(1.0, 0.96, 0.8), reticle);
      alpha = clamp(0.28 + vig * 0.45 + reticle * 0.65, 0.0, 0.9) * intensity;
    } else if (preset == 2u) {
      // 夜视仪：绿荧光 + 圆形目镜暗角 + 扫描线颗粒
      let scopeEdge = smoothstep(0.42, 0.52, dist);
      color = vec3<f32>(0.08, 0.82, 0.24) * (0.75 + 0.25 * scan + noise);
      color = mix(color, vec3<f32>(0.0, 0.04, 0.01), scopeEdge);
      alpha = clamp(0.24 + scopeEdge * 0.72 + u.p1.y * 0.08 * scan, 0.0, 0.95) * intensity;
    } else if (preset == 3u) {
      // 胶片风格：暖色高光压边 + 细腻胶片颗粒 + 上下宽银幕暗带
      let letterbox = step(0.43, abs(centered.y));
      color = mix(vec3<f32>(0.96, 0.82, 0.62) * (0.35 + noise), vec3<f32>(0.02, 0.02, 0.03), letterbox);
      alpha = clamp(0.14 + vig * 0.42 + letterbox * 0.85, 0.0, 0.95) * intensity;
    } else if (preset == 4u) {
      // 移轴微缩：焦平面上下柔和微光虚化提示
      let band = smoothstep(0.12, 0.44, abs(uv.y - u.p1.w));
      color = vec3<f32>(0.85, 0.92, 1.0) * 0.25;
      alpha = band * 0.48 * intensity;
    } else if (preset == 5u) {
      // 无人机图传 OSD：框线 + 中心准星 + 扫描线干扰
      let frameX = step(0.42, abs(centered.x)) * step(abs(centered.y), 0.40);
      let frameY = step(0.38, abs(centered.y)) * step(abs(centered.x), 0.44);
      let hudBorder = clamp(frameX * frameY, 0.0, 1.0);
      let tickH = step(abs(centered.y), 0.0018) * step(0.012, abs(centered.x)) * step(abs(centered.x), 0.055);
      let tickV = step(abs(centered.x), 0.0012) * step(0.018, abs(centered.y)) * step(abs(centered.y), 0.065);
      let hud = max(max(tickH, tickV), hudBorder * 0.5);
      color = mix(vec3<f32>(0.05, 0.22, 0.18), vec3<f32>(0.35, 1.0, 0.72), hud);
      alpha = clamp(hud * 0.85 + scan * u.p1.y * 0.14 + abs(noise) * 0.25, 0.0, 0.9) * intensity;
    } else if (preset == 6u) {
      // 电影感 Teal & Orange LUT 色调叠加
      color = mix(vec3<f32>(0.06, 0.34, 0.42), vec3<f32>(0.95, 0.56, 0.22), clamp(1.0 - uv.y, 0.0, 1.0));
      alpha = clamp(0.16 + vig * 0.35, 0.0, 0.75) * intensity;
    } else {
      // SSAO 轮廓暗角预览
      let aoMask = smoothstep(0.2, 0.85, dist);
      color = vec3<f32>(0.04, 0.06, 0.09);
      alpha = clamp(aoMask * 0.55 + u.p1.y * 0.05, 0.0, 0.85) * intensity;
    }

    return vec4<f32>(color * clamp(u.p0.w, 0.25, 4.0), alpha);
  }

  // ── 场景颜色分级分支（hasSceneColor >= 0.5：采样底层场景做真·成像滤镜）──
  let sceneColor = max(textureSampleLevel(colorTexture, colorSampler, uv, 0.0).rgb, vec3<f32>(0.0));
  let expScale = clamp(u.p0.w, 0.25, 4.0);
  let exposed = sceneColor * expScale;
  let rawLuma = dot(exposed, vec3<f32>(0.2126, 0.7152, 0.0722));
  let luma = clamp(rawLuma / (rawLuma + 0.35) * 1.35, 0.0, 1.0);

  var graded = exposed;
  var outAlpha = intensity;

  if (preset == 1u) {
    // 红外热成像：按场景亮度映射铁红调色板（暗→深紫，亮→橙红→炽白）+ 准星 + 噪声
    let thermalT = clamp(luma * (1.0 - vig * 0.45) + noise * 0.35, 0.0, 1.0);
    graded = thermalIronbow(thermalT);
    let crossX = step(abs(centered.y), 0.002) * step(abs(centered.x), 0.035);
    let crossY = step(abs(centered.x), 0.0014) * step(abs(centered.y), 0.05);
    let reticle = max(crossX, crossY);
    graded = mix(graded, vec3<f32>(1.0, 0.98, 0.90), reticle);
    outAlpha = clamp(0.92 * intensity + reticle * 0.65 * intensity, 0.0, 1.0);
  } else if (preset == 2u) {
    // 夜视仪：绿荧光 × 亮度增强 + 圆形目镜暗角 + 扫描线颗粒
    let scopeEdge = smoothstep(0.42, 0.52, dist);
    let boosted = clamp(pow(max(luma, 0.0), 0.68) * 1.15 + noise * 0.25, 0.0, 1.0);
    let nvCore = vec3<f32>(boosted * 0.14, min(1.0, boosted * 1.05 + 0.04), boosted * 0.20) * (0.88 + 0.12 * scan);
    graded = mix(nvCore, vec3<f32>(0.0, 0.03, 0.01), scopeEdge);
    outAlpha = clamp((0.88 + scopeEdge * 0.12 + u.p1.y * 0.06 * scan) * intensity, 0.0, 1.0);
  } else if (preset == 3u) {
    // 胶片风格：三通道 S 曲线 + 暖高光 + 颗粒 + 上下宽银幕暗带
    let letterbox = step(0.43, abs(centered.y));
    let c = clamp(exposed / (exposed + vec3<f32>(0.35)) * 1.35, vec3<f32>(0.0), vec3<f32>(1.0));
    let s = c * c * (vec3<f32>(3.0) - 2.0 * c);
    let filmCol = clamp(
      vec3<f32>(
        s.r * 1.08 + 0.03 + noise * 0.18,
        s.g * 1.00 + 0.01 + noise * 0.15,
        s.b * 0.86 + 0.02 * (1.0 - luma) + noise * 0.12,
      ),
      vec3<f32>(0.0),
      vec3<f32>(1.0),
    ) * (1.0 - vig * 0.35);
    graded = mix(filmCol, vec3<f32>(0.01, 0.01, 0.015), letterbox);
    outAlpha = clamp((0.85 + letterbox * 0.15) * intensity, 0.0, 1.0);
  } else if (preset == 4u) {
    // 移轴微缩：焦平面上下 4 点软虚化并叠加场景亮度提亮
    let band = smoothstep(0.12, 0.44, abs(uv.y - u.p1.w));
    let blurStep = band * 0.0045;
    let s1 = max(textureSampleLevel(colorTexture, colorSampler, clamp(uv + vec2<f32>(blurStep, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let s2 = max(textureSampleLevel(colorTexture, colorSampler, clamp(uv - vec2<f32>(blurStep, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let s3 = max(textureSampleLevel(colorTexture, colorSampler, clamp(uv + vec2<f32>(0.0, blurStep), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let s4 = max(textureSampleLevel(colorTexture, colorSampler, clamp(uv - vec2<f32>(0.0, blurStep), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let blurred = (s1 + s2 + s3 + s4) * 0.25 * expScale;
    graded = clamp(blurred * (0.95 + 0.12 * luma) + vec3<f32>(0.04, 0.05, 0.07) * luma, vec3<f32>(0.0), vec3<f32>(1.5));
    outAlpha = clamp(band * 0.78 * intensity, 0.0, 0.95);
  } else if (preset == 5u) {
    // 无人机图传 OSD：冷绿降饱和场景底色 + 框线 + 准星 + 扫描线干扰
    let frameX = step(0.42, abs(centered.x)) * step(abs(centered.y), 0.40);
    let frameY = step(0.38, abs(centered.y)) * step(abs(centered.x), 0.44);
    let hudBorder = clamp(frameX * frameY, 0.0, 1.0);
    let tickH = step(abs(centered.y), 0.0018) * step(0.012, abs(centered.x)) * step(abs(centered.x), 0.055);
    let tickV = step(abs(centered.x), 0.0012) * step(0.018, abs(centered.y)) * step(abs(centered.y), 0.065);
    let hud = max(max(tickH, tickV), hudBorder * 0.5);
    let osdBase = clamp(
      mix(vec3<f32>(luma), exposed, 0.65) * vec3<f32>(0.92, 1.04, 0.98) + vec3<f32>(noise * 0.15),
      vec3<f32>(0.0),
      vec3<f32>(1.5),
    );
    graded = mix(osdBase, vec3<f32>(0.35, 1.0, 0.72), hud);
    outAlpha = clamp(max(hud * 0.88, 0.38 + scan * u.p1.y * 0.12 + abs(noise) * 0.22) * intensity, 0.0, 0.95);
  } else if (preset == 6u) {
    // 电影感 Teal & Orange LUT：按场景亮度做暗青亮橙分离
    let c = clamp(exposed / (exposed + vec3<f32>(0.35)) * 1.35, vec3<f32>(0.0), vec3<f32>(1.0));
    graded = clamp(
      vec3<f32>(c.r * (0.90 + 0.24 * luma), c.g * 0.98, c.b * (1.16 - 0.30 * luma)) + vec3<f32>(noise * 0.08),
      vec3<f32>(0.0),
      vec3<f32>(1.0),
    ) * (1.0 - vig * 0.28);
    outAlpha = clamp((0.75 + vig * 0.20) * intensity, 0.0, 0.95);
  } else {
    // SSAO 轮廓暗角预览：基于场景亮度的灰度轮廓对比 + 边缘暗角
    let aoMask = smoothstep(0.2, 0.85, dist);
    let g = clamp(luma * (0.85 + 0.15 * luma) + noise * 0.05, 0.0, 1.0) * (1.0 - aoMask * 0.65);
    graded = vec3<f32>(g, g, g);
    outAlpha = clamp((0.55 + aoMask * 0.35 + u.p1.y * 0.05) * intensity, 0.0, 0.90);
  }

  return vec4<f32>(graded, outAlpha);
}
`;

export interface SensorPostEffectOptions {
  preset?: PostFilterPreset;
  intensity?: number;
  exposure?: number;
  vignette?: number;
  scanline?: number;
  grain?: number;
  focusCenterY?: number;
}

/**
 * SensorPostEffect - 可直接挂入 `scene.effects.add(...)` 的传感器成像 / 电影感全屏后期特效。
 * 支持红外热成像、夜视仪、胶片、移轴、无人机 OSD 图传、电影 LUT 与 SSAO 预览；
 * 通过 {@link bindSceneColor} 绑定场景颜色视图后切换为基于场景亮度的真·成像色彩分级。
 */
export class SensorPostEffect implements IPass, TargetFormatAware {
  readonly label = 'SensorPostEffect';
  show = true;

  preset: PostFilterPreset;
  intensity: number;
  exposure: number;
  vignette: number;
  scanline: number;
  grain: number;
  focusCenterY: number;

  private readonly _context: Context | null;
  private _targetFormat: GPUTextureFormat = 'bgra8unorm';
  private _pipeline: GPURenderPipeline | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _fallbackTex: GPUTexture | null = null;
  private _fallbackView: GPUTextureView | null = null;
  private _sampler: GPUSampler | null = null;
  private _boundColorView: GPUTextureView | null = null;
  private _sceneColorSource: (() => GPUTextureView | null) | null = null;
  private readonly _uboData: Float32Array<ArrayBuffer> = new Float32Array(12);

  constructor(context: Context | null, options?: SensorPostEffectOptions) {
    this._context = context;
    if (context?.preferredFormat) {
      this._targetFormat = context.preferredFormat;
    }
    this.preset = options?.preset ?? 'none';
    this.intensity = options?.intensity ?? 1.0;
    this.exposure = options?.exposure ?? 1.0;
    this.vignette = options?.vignette ?? 0.65;
    this.scanline = options?.scanline ?? 0.5;
    this.grain = options?.grain ?? 0.18;
    this.focusCenterY = options?.focusCenterY ?? 0.5;
  }

  /**
   * 注入场景颜色来源（惰性 getter，如 `() => scene.sceneColorHistory`）。
   * 每帧 execute 时求值：返回非 null 时采样场景色做成像分级（`p2.x = 1`）；
   * 未绑定或 getter 返回 null 时绑定 1×1 黑占位纹理且走旧 overlay 分支（`p2.x = 0`）。
   */
  bindSceneColor(source: (() => GPUTextureView | null) | null): void {
    this._sceneColorSource = source;
  }

  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
    if (this._uniformBuffer) {
      this._buildPipeline();
    }
  }

  prepare(): void {
    if (!this._context?.device) return;
    const device = this._context.device;
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'SensorPostEffect.UBO',
        size: 48,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._fallbackTex) {
      this._fallbackTex = device.createTexture({
        label: 'SensorPostEffect.FallbackColor',
        size: [1, 1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const zeroPixel: Uint8Array<ArrayBuffer> = new Uint8Array(4);
      device.queue.writeTexture(
        { texture: this._fallbackTex },
        zeroPixel,
        { bytesPerRow: 4, rowsPerImage: 1 },
        [1, 1, 1],
      );
      this._fallbackView = this._fallbackTex.createView();
    }
    if (!this._sampler) {
      this._sampler = device.createSampler({
        label: 'SensorPostEffect.LinearSampler',
        minFilter: 'linear',
        magFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'SensorPostEffect.BGL',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type: 'uniform' },
          },
          {
            binding: 1,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: 'float' },
          },
          {
            binding: 2,
            visibility: GPUShaderStage.FRAGMENT,
            sampler: { type: 'filtering' },
          },
        ],
      });
    }
    if (!this._bindGroup && this._fallbackView) {
      this._rebuildBindGroup(this._fallbackView);
    }
    if (!this._pipeline) {
      this._buildPipeline();
    }
  }

  private _rebuildBindGroup(colorView: GPUTextureView): void {
    if (!this._context?.device || !this._bgl || !this._uniformBuffer || !this._sampler) return;
    this._bindGroup = this._context.device.createBindGroup({
      label: 'SensorPostEffect.BG',
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuffer } },
        { binding: 1, resource: colorView },
        { binding: 2, resource: this._sampler },
      ],
    });
    this._boundColorView = colorView;
  }

  private _buildPipeline(): void {
    if (!this._context?.device || !this._bgl) return;
    const device = this._context.device;
    const module = device.createShaderModule({
      label: 'SensorPostEffect.WGSL',
      code: SENSOR_POST_WGSL,
    });
    const layout = device.createPipelineLayout({
      label: 'SensorPostEffect.PL',
      bindGroupLayouts: [this._bgl],
    });
    this._pipeline = device.createRenderPipeline({
      label: 'SensorPostEffect.Pipeline',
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

  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (!this.show || this.preset === 'none' || this.intensity <= 1e-4) return;
    if (!this._context?.device) return;
    if (!this._pipeline) this.prepare();
    if (!this._pipeline || !this._uniformBuffer || !this._fallbackView || !this._sampler) return;

    const sceneView = this._sceneColorSource ? this._sceneColorSource() : null;
    const hasSceneColor = sceneView !== null;
    const activeView = sceneView ?? this._fallbackView;
    if (!this._bindGroup || activeView !== this._boundColorView) {
      this._rebuildBindGroup(activeView);
    }
    if (!this._bindGroup) return;

    this._uboData[0] = PRESET_TO_ID[this.preset] ?? 0;
    this._uboData[1] = Math.max(0, Math.min(1, this.intensity));
    this._uboData[2] = Number.isFinite(time) ? time : 0;
    this._uboData[3] = Math.max(0.25, Math.min(4.0, this.exposure));
    this._uboData[4] = Math.max(0, Math.min(1, this.vignette));
    this._uboData[5] = Math.max(0, Math.min(1, this.scanline));
    this._uboData[6] = Math.max(0, Math.min(1, this.grain));
    this._uboData[7] = Math.max(0.1, Math.min(0.9, this.focusCenterY));
    this._uboData[8] = hasSceneColor ? 1.0 : 0.0;
    this._uboData[9] = 0;
    this._uboData[10] = 0;
    this._uboData[11] = 0;

    this._context.device.queue.writeBuffer(this._uniformBuffer, 0, this._uboData);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [
        {
          view: target,
          loadOp: 'load',
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this._uniformBuffer?.destroy();
    this._uniformBuffer = null;
    this._fallbackTex?.destroy();
    this._fallbackTex = null;
    this._fallbackView = null;
    this._sampler = null;
    this._boundColorView = null;
    this._pipeline = null;
    this._bindGroup = null;
    this._bgl = null;
  }
}
