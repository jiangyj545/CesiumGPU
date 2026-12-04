import { Cartesian3 } from '../math/Cartesian3';

/** 局部光源类型编码（与 WGSL 侧一致）。 */
export const enum LocalLightKind {
  Point = 0,
  Spot = 1,
  RectArea = 2,
}

/** 单个 UBO 支持的最大局部光源数量。 */
export const MAX_LOCAL_LIGHTS = 16;

/** 每盏局部光源占 4 个 vec4<f32>（16 floats = 64 字节，严格 16B 对齐）。 */
export const FLOATS_PER_LOCAL_LIGHT = 16;

/**
 * 头部 3 个 vec4<f32>：
 * - [0..3]: (lightCount, hemiEnabled, hemiIntensity, 0)
 * - [4..7]: (hemiSkyR, hemiSkyG, hemiSkyB, 0)
 * - [8..11]: (hemiGroundR, hemiGroundG, hemiGroundB, 0)
 */
export const LOCAL_LIGHT_HEADER_FLOATS = 12;

/** 完整局部光源 UBO 浮点数量与字节数。 */
export const LOCAL_LIGHT_UBO_FLOATS =
  LOCAL_LIGHT_HEADER_FLOATS + MAX_LOCAL_LIGHTS * FLOATS_PER_LOCAL_LIGHT;
export const LOCAL_LIGHT_UBO_BYTES = LOCAL_LIGHT_UBO_FLOATS * 4;

export type RgbColor = [number, number, number];

export interface PointLightOptions {
  position: Cartesian3;
  color?: RgbColor;
  intensity?: number;
  range?: number;
  decay?: number;
  enabled?: boolean;
}

/** 点光源：全向发射、平方反比平滑窗衰减。 */
export class PointLight {
  readonly kind: LocalLightKind = LocalLightKind.Point;
  position: Cartesian3;
  color: RgbColor;
  intensity: number;
  range: number;
  decay: number;
  enabled: boolean;

  constructor(options: PointLightOptions) {
    this.position = new Cartesian3(options.position.x, options.position.y, options.position.z);
    this.color = options.color ? [...options.color] : [1, 1, 1];
    this.intensity = Number.isFinite(options.intensity) ? Math.max(0, options.intensity!) : 1.0;
    this.range = Number.isFinite(options.range) ? Math.max(1e-6, options.range!) : 0.001;
    this.decay = Number.isFinite(options.decay) ? Math.max(0, options.decay!) : 2.0;
    this.enabled = options.enabled ?? true;
  }
}

export interface SpotLightOptions extends PointLightOptions {
  direction: Cartesian3;
  /** 内锥半角（弧度）。Default: 15° */
  innerConeRad?: number;
  /** 外锥半角（弧度，须 >= innerConeRad）。Default: 30° */
  outerConeRad?: number;
}

/** 聚光灯：沿指定方向锥形照射，支持内外锥角平滑过渡。 */
export class SpotLight extends PointLight {
  override readonly kind: LocalLightKind = LocalLightKind.Spot;
  direction: Cartesian3;
  innerConeRad: number;
  outerConeRad: number;

  constructor(options: SpotLightOptions) {
    super(options);
    const mag = Cartesian3.magnitude(options.direction);
    this.direction =
      mag > 1e-12
        ? new Cartesian3(options.direction.x / mag, options.direction.y / mag, options.direction.z / mag)
        : new Cartesian3(0, 0, -1);
    const inner = Number.isFinite(options.innerConeRad) ? Math.max(0, Math.min(Math.PI * 0.49, options.innerConeRad!)) : Math.PI / 12;
    const outer = Number.isFinite(options.outerConeRad) ? Math.max(inner + 1e-4, Math.min(Math.PI * 0.5, options.outerConeRad!)) : Math.PI / 6;
    this.innerConeRad = inner;
    this.outerConeRad = outer;
  }
}

export interface RectAreaLightOptions {
  position: Cartesian3;
  direction: Cartesian3;
  right?: Cartesian3;
  width: number;
  height: number;
  color?: RgbColor;
  intensity?: number;
  range?: number;
  enabled?: boolean;
}

/** 矩形面光源：适用于建筑幕墙灯箱、隧道灯带、展台面光照明。 */
export class RectAreaLight {
  readonly kind: LocalLightKind = LocalLightKind.RectArea;
  position: Cartesian3;
  direction: Cartesian3;
  right: Cartesian3;
  width: number;
  height: number;
  color: RgbColor;
  intensity: number;
  range: number;
  enabled: boolean;

  constructor(options: RectAreaLightOptions) {
    this.position = new Cartesian3(options.position.x, options.position.y, options.position.z);
    const dm = Cartesian3.magnitude(options.direction);
    this.direction =
      dm > 1e-12
        ? new Cartesian3(options.direction.x / dm, options.direction.y / dm, options.direction.z / dm)
        : new Cartesian3(0, 0, -1);
    const rawR = options.right ?? new Cartesian3(1, 0, 0);
    const rm = Cartesian3.magnitude(rawR);
    this.right =
      rm > 1e-12
        ? new Cartesian3(rawR.x / rm, rawR.y / rm, rawR.z / rm)
        : new Cartesian3(1, 0, 0);
    this.width = Number.isFinite(options.width) ? Math.max(1e-6, options.width) : 0.0001;
    this.height = Number.isFinite(options.height) ? Math.max(1e-6, options.height) : 0.0001;
    this.color = options.color ? [...options.color] : [1, 1, 1];
    this.intensity = Number.isFinite(options.intensity) ? Math.max(0, options.intensity!) : 1.0;
    this.range = Number.isFinite(options.range) ? Math.max(1e-6, options.range!) : 0.002;
    this.enabled = options.enabled ?? true;
  }
}

export interface HemisphereLightOptions {
  skyColor?: RgbColor;
  groundColor?: RgbColor;
  intensity?: number;
  enabled?: boolean;
}

/** 半球环境光：按法线与天顶夹角在天空色与地面反射色之间平滑插值。 */
export class HemisphereLight {
  skyColor: RgbColor;
  groundColor: RgbColor;
  intensity: number;
  enabled: boolean;

  constructor(options?: HemisphereLightOptions) {
    this.skyColor = options?.skyColor ? [...options.skyColor] : [0.55, 0.72, 1.0];
    this.groundColor = options?.groundColor ? [...options.groundColor] : [0.22, 0.18, 0.14];
    this.intensity = Number.isFinite(options?.intensity) ? Math.max(0, options!.intensity!) : 0.35;
    this.enabled = options?.enabled ?? true;
  }
}

export type LocalLight = PointLight | SpotLight | RectAreaLight;

/** 局部光源管理器：维护最多 16 盏局部光与 1 盏半球光，并打包为严格 16B 对齐的 GPU UBO。 */
export class LocalLightManager {
  private readonly _lights: LocalLight[] = [];
  hemisphere: HemisphereLight | null = null;

  get list(): readonly LocalLight[] {
    return this._lights;
  }

  add(light: LocalLight): LocalLight {
    if (this._lights.length >= MAX_LOCAL_LIGHTS) {
      throw new Error(`LocalLightManager: exceeded maximum ${MAX_LOCAL_LIGHTS} local lights`);
    }
    this._lights.push(light);
    return light;
  }

  remove(light: LocalLight): boolean {
    const idx = this._lights.indexOf(light);
    if (idx === -1) return false;
    this._lights.splice(idx, 1);
    return true;
  }

  clear(): void {
    this._lights.length = 0;
  }

  /**
   * 打包成严格 16B 对齐（全 vec4<f32>）的 Float32Array，可直接 `device.queue.writeBuffer`。
   * 每盏光 4×vec4：
   * - slot0: (pos.x, pos.y, pos.z, range)
   * - slot1: (color.r, color.g, color.b, intensity)
   * - slot2: (dir.x, dir.y, dir.z, kind)
   * - slot3: Point=(decay, 0, 0, 0) | Spot=(decay, cosInner, cosOuter, 0) | Rect=(width, height, right.x, right.y)
   */
  packUniformBuffer(target?: Float32Array): Float32Array {
    const out =
      target && target.length >= LOCAL_LIGHT_UBO_FLOATS
        ? target
        : new Float32Array(LOCAL_LIGHT_UBO_FLOATS);
    out.fill(0, 0, LOCAL_LIGHT_UBO_FLOATS);

    const active = this._lights.filter((l) => l.enabled && l.intensity > 0);
    const count = Math.min(MAX_LOCAL_LIGHTS, active.length);
    out[0] = count;
    if (this.hemisphere && this.hemisphere.enabled) {
      out[1] = 1;
      out[2] = this.hemisphere.intensity;
      out[4] = this.hemisphere.skyColor[0];
      out[5] = this.hemisphere.skyColor[1];
      out[6] = this.hemisphere.skyColor[2];
      out[8] = this.hemisphere.groundColor[0];
      out[9] = this.hemisphere.groundColor[1];
      out[10] = this.hemisphere.groundColor[2];
    }

    for (let i = 0; i < count; i++) {
      const l = active[i];
      const base = LOCAL_LIGHT_HEADER_FLOATS + i * FLOATS_PER_LOCAL_LIGHT;
      out[base + 0] = l.position.x;
      out[base + 1] = l.position.y;
      out[base + 2] = l.position.z;
      out[base + 3] = l.range;

      out[base + 4] = l.color[0];
      out[base + 5] = l.color[1];
      out[base + 6] = l.color[2];
      out[base + 7] = l.intensity;

      if (l instanceof SpotLight) {
        out[base + 8] = l.direction.x;
        out[base + 9] = l.direction.y;
        out[base + 10] = l.direction.z;
        out[base + 11] = LocalLightKind.Spot;
        out[base + 12] = l.decay;
        out[base + 13] = Math.cos(l.innerConeRad);
        out[base + 14] = Math.cos(l.outerConeRad);
        out[base + 15] = 0;
      } else if (l instanceof RectAreaLight) {
        out[base + 8] = l.direction.x;
        out[base + 9] = l.direction.y;
        out[base + 10] = l.direction.z;
        out[base + 11] = LocalLightKind.RectArea;
        out[base + 12] = l.width;
        out[base + 13] = l.height;
        out[base + 14] = l.right.x;
        out[base + 15] = l.right.y;
      } else {
        out[base + 11] = LocalLightKind.Point;
        out[base + 12] = l.decay;
      }
    }
    return out;
  }
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  if (Math.abs(edge1 - edge0) < 1e-12) return x >= edge1 ? 1 : 0;
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/** 物理平滑窗距离衰减因子（d=0 处有限无奇异，d>=range 处严格归 0）。 */
export function computeDistanceAttenuation(dist: number, range: number, decay: number = 2.0): number {
  if (!Number.isFinite(dist) || !Number.isFinite(range) || range <= 0 || dist >= range) {
    return 0;
  }
  const ratio = dist / range;
  const windowFactor = Math.pow(Math.max(0, 1 - Math.pow(ratio, 4)), 2);
  const denom = 1 + Math.pow(Math.max(0, dist) / Math.max(1e-6, range * 0.25), Math.max(0, decay));
  return windowFactor / denom;
}

/**
 * CPU 参考光照求值（与 WGSL 着色器同式，供单测和离线验证使用）。
 */
export function evaluateLocalLighting(
  worldPos: Cartesian3,
  normal: Cartesian3,
  viewDir: Cartesian3,
  albedo: RgbColor,
  lights: readonly LocalLight[],
  hemisphere?: HemisphereLight | null,
  upDir?: Cartesian3,
): RgbColor {
  const nMag = Cartesian3.magnitude(normal);
  const nx = nMag > 1e-12 ? normal.x / nMag : 0;
  const ny = nMag > 1e-12 ? normal.y / nMag : 0;
  const nz = nMag > 1e-12 ? normal.z / nMag : 1;

  const vMag = Cartesian3.magnitude(viewDir);
  const vx = vMag > 1e-12 ? viewDir.x / vMag : 0;
  const vy = vMag > 1e-12 ? viewDir.y / vMag : 0;
  const vz = vMag > 1e-12 ? viewDir.z / vMag : 1;

  let r = 0;
  let g = 0;
  let b = 0;

  // 1) 半球环境光
  if (hemisphere && hemisphere.enabled && hemisphere.intensity > 0) {
    const up = upDir ?? worldPos;
    const uMag = Cartesian3.magnitude(up);
    const ux = uMag > 1e-12 ? up.x / uMag : 0;
    const uy = uMag > 1e-12 ? up.y / uMag : 0;
    const uz = uMag > 1e-12 ? up.z / uMag : 1;
    const hemiWeight = 0.5 * (nx * ux + ny * uy + nz * uz) + 0.5;
    const hr = hemisphere.groundColor[0] + (hemisphere.skyColor[0] - hemisphere.groundColor[0]) * hemiWeight;
    const hg = hemisphere.groundColor[1] + (hemisphere.skyColor[1] - hemisphere.groundColor[1]) * hemiWeight;
    const hb = hemisphere.groundColor[2] + (hemisphere.skyColor[2] - hemisphere.groundColor[2]) * hemiWeight;
    r += albedo[0] * hr * hemisphere.intensity;
    g += albedo[1] * hg * hemisphere.intensity;
    b += albedo[2] * hb * hemisphere.intensity;
  }

  // 2) 局部光源累加
  for (const light of lights) {
    if (!light.enabled || light.intensity <= 0) continue;

    let lx = light.position.x - worldPos.x;
    let ly = light.position.y - worldPos.y;
    let lz = light.position.z - worldPos.z;
    let dist = Math.hypot(lx, ly, lz);

    if (light instanceof RectAreaLight) {
      // 矩形面光源：将着色点投影到矩形平面内找最近代表点
      const rx = light.right.x;
      const ry = light.right.y;
      const rz = light.right.z;
      const dx = light.direction.x;
      const dy = light.direction.y;
      const dz = light.direction.z;
      const ux = dy * rz - dz * ry;
      const uy = dz * rx - dx * rz;
      const uz = dx * ry - dy * rx;
      const toPx = -lx;
      const toPy = -ly;
      const toPz = -lz;
      const projR = Math.max(-light.width * 0.5, Math.min(light.width * 0.5, toPx * rx + toPy * ry + toPz * rz));
      const projU = Math.max(-light.height * 0.5, Math.min(light.height * 0.5, toPx * ux + toPy * uy + toPz * uz));
      const cx = light.position.x + rx * projR + ux * projU;
      const cy = light.position.y + ry * projR + uy * projU;
      const cz = light.position.z + rz * projR + uz * projU;
      lx = cx - worldPos.x;
      ly = cy - worldPos.y;
      lz = cz - worldPos.z;
      dist = Math.hypot(lx, ly, lz);
    }

    if (dist >= light.range) continue;
    const invD = dist > 1e-12 ? 1 / dist : 0;
    const dirX = dist > 1e-12 ? lx * invD : nx;
    const dirY = dist > 1e-12 ? ly * invD : ny;
    const dirZ = dist > 1e-12 ? lz * invD : nz;

    const ndotl = Math.max(0, nx * dirX + ny * dirY + nz * dirZ);
    if (ndotl <= 0) continue;

    const decay = light instanceof PointLight ? light.decay : 2.0;
    let atten = computeDistanceAttenuation(dist, light.range, decay);

    if (light instanceof SpotLight) {
      // 光源出射方向与光源→着色点方向夹角余弦
      const cosAngle = -(dirX * light.direction.x + dirY * light.direction.y + dirZ * light.direction.z);
      const spotFactor = smoothstep(Math.cos(light.outerConeRad), Math.cos(light.innerConeRad), cosAngle);
      atten *= spotFactor;
    } else if (light instanceof RectAreaLight) {
      const facing = Math.max(0, -(dirX * light.direction.x + dirY * light.direction.y + dirZ * light.direction.z));
      atten *= facing;
    }

    if (atten <= 0) continue;

    // Blinn-Phong 高光
    const hx = dirX + vx;
    const hy = dirY + vy;
    const hz = dirZ + vz;
    const hMag = Math.hypot(hx, hy, hz);
    const ndoth = hMag > 1e-12 ? Math.max(0, (nx * hx + ny * hy + nz * hz) / hMag) : 0;
    const spec = 0.25 * Math.pow(ndoth, 32);

    const weight = light.intensity * atten;
    r += (albedo[0] * ndotl + spec) * light.color[0] * weight;
    g += (albedo[1] * ndotl + spec) * light.color[1] * weight;
    b += (albedo[2] * ndotl + spec) * light.color[2] * weight;
  }

  return [r, g, b];
}

/**
 * 配套 WGSL 局部光源计算模块（全部使用 vec4<f32> 数组，兼容 Chrome 157+ WGSL 对齐规范）。
 */
export const LOCAL_LIGHT_WGSL_MODULE = /* wgsl */ `
struct LocalLightBlock {
  header: vec4<f32>,      // x=count, y=hemiEnabled, z=hemiIntensity
  hemiSky: vec4<f32>,     // rgb
  hemiGround: vec4<f32>,  // rgb
  // 16 lights * 4 vec4 = 64 vec4
  slots: array<vec4<f32>, 64>,
};

fn computeLocalLightAtten(dist: f32, range: f32, decay: f32) -> f32 {
  if (range <= 0.0 || dist >= range) {
    return 0.0;
  }
  let r = dist / range;
  let r2 = r * r;
  let w = max(0.0, 1.0 - r2 * r2);
  let denom = 1.0 + pow(max(0.0, dist) / max(1e-6, range * 0.25), max(0.0, decay));
  return (w * w) / denom;
}

fn evaluateLocalLightsWGSL(
  worldPos: vec3<f32>,
  normal: vec3<f32>,
  viewDir: vec3<f32>,
  albedo: vec3<f32>,
  block: LocalLightBlock,
) -> vec3<f32> {
  var accum = vec3<f32>(0.0);
  let N = normalize(normal);
  let V = normalize(viewDir);

  if (block.header.y > 0.5) {
    let upDir = normalize(worldPos);
    let hw = 0.5 * dot(N, upDir) + 0.5;
    let hemiColor = mix(block.hemiGround.rgb, block.hemiSky.rgb, hw);
    accum += albedo * hemiColor * block.header.z;
  }

  let count = min(16u, u32(max(0.0, block.header.x)));
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let b = i * 4u;
    let s0 = block.slots[b + 0u];
    let s1 = block.slots[b + 1u];
    let s2 = block.slots[b + 2u];
    let s3 = block.slots[b + 3u];

    let toLight = s0.xyz - worldPos;
    let dist = length(toLight);
    let range = s0.w;
    if (dist >= range) { continue; }
    let L = select(N, toLight / dist, dist > 1e-6);
    let ndotl = max(0.0, dot(N, L));
    if (ndotl <= 0.0) { continue; }

    var atten = computeLocalLightAtten(dist, range, s3.x);
    let kind = u32(s2.w + 0.5);
    if (kind == 1u) {
      let cosA = dot(-L, normalize(s2.xyz));
      atten *= smoothstep(s3.z, s3.y, cosA);
    } else if (kind == 2u) {
      atten *= max(0.0, dot(-L, normalize(s2.xyz)));
    }
    let H = normalize(L + V);
    let spec = 0.25 * pow(max(0.0, dot(N, H)), 32.0);
    accum += (albedo * ndotl + vec3<f32>(spec)) * s1.rgb * (s1.w * atten);
  }
  return accum;
}
`;
