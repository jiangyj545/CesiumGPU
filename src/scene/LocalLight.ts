import { Cartesian3 } from '../math/Cartesian3';
import { fresnelSchlickRgb, ggxD, pbrAlpha, pbrF0, smithG } from '../math/Brdf';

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
 * - [0..3]: (lightCount, hemiEnabled, hemiIntensity, specularScale)
 * - [4..7]: (hemiSkyR, hemiSkyG, hemiSkyB, 0)
 * - [8..11]: (hemiGroundR, hemiGroundG, hemiGroundB, 0)
 *
 * 第 4 个浮点原为填充 0，2026-12-04 起写入 {@link LocalLightManager.specularScale}
 * （默认 1.0 = CPU 参考同款高光），字节布局不变。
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
  /**
   * 光源中心。单位 = **归一化 ECEF**（米 ÷ 6378137，与引擎世界空间一致；
   * `Cartesian3.fromDegreesNormalized(lon, lat, heightM)` 即得）。
   */
  position: Cartesian3;
  /** 矩形平面法线（发射方向），构造时归一化。 */
  direction: Cartesian3;
  /**
   * 矩形「右」方向（宽边方向）。构造时会先去掉沿法线的分量再归一化
   * （投影到矩形平面内）；与法线平行时改用 {@link rectAreaLightBasis} 的参考右方向。
   */
  right?: Cartesian3;
  /** 宽（归一化单位 = 米 ÷ 6378137）。 */
  width: number;
  /** 高（归一化单位 = 米 ÷ 6378137）。 */
  height: number;
  color?: RgbColor;
  intensity?: number;
  /** 作用半径（归一化单位 = 米 ÷ 6378137）。 */
  range?: number;
  enabled?: boolean;
}

/**
 * 矩形平面内的正交参考基：`right0` = normalize(法线 × 参考轴)，`up0` = 法线 × right0。
 * 参考轴取 |dir.z| < 0.9 时的地轴 (0,0,1)，否则取 (1,0,0)——叉积长度下界 0.436 / 0.9，
 * 任何法线方向都不退化。WGSL `localLightRectRight` 同式：UBO 的 slot3 只给「右」方向
 * 留了两个分量，所以传它在 (right0, up0) 上的角 (cosφ, sinφ)，三个分量都能精确还原。
 */
export function rectAreaLightBasis(direction: Cartesian3): {
  right0: Cartesian3;
  up0: Cartesian3;
} {
  const aZ = Math.abs(direction.z) < 0.9 ? 1 : 0;
  const aX = 1 - aZ;
  const dx = direction.x, dy = direction.y, dz = direction.z;
  // right0 = normalize(direction × refAxis)（refAxis = (0,0,1) 或 (1,0,0)）
  const cx = dy * aZ;
  const cy = dz * aX - dx * aZ;
  const cz = -dy * aX;
  const cm = Math.hypot(cx, cy, cz);
  const rx = cx / cm, ry = cy / cm, rz = cz / cm;
  // up0 = direction × right0
  return {
    right0: new Cartesian3(rx, ry, rz),
    up0: new Cartesian3(dy * rz - dz * ry, dz * rx - dx * rz, dx * ry - dy * rx),
  };
}

/** 矩形面光源：适用于建筑幕墙灯箱、隧道灯带、展台面光照明。 */
export class RectAreaLight {
  readonly kind: LocalLightKind = LocalLightKind.RectArea;
  position: Cartesian3;
  direction: Cartesian3;
  /** 平面内单位「右」方向（与 {@link direction} 正交）。 */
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
    // 把 right 投影到矩形平面内（去掉沿法线的分量）再归一化；与法线平行时退回参考右方向。
    const rawR = options.right ?? new Cartesian3(1, 0, 0);
    const along = rawR.x * this.direction.x + rawR.y * this.direction.y + rawR.z * this.direction.z;
    const rx = rawR.x - this.direction.x * along;
    const ry = rawR.y - this.direction.y * along;
    const rz = rawR.z - this.direction.z * along;
    const rm = Math.hypot(rx, ry, rz);
    if (rm > 1e-9) {
      this.right = new Cartesian3(rx / rm, ry / rm, rz / rm);
    } else {
      this.right = rectAreaLightBasis(this.direction).right0;
    }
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
  /**
   * 局部光 Blinn-Phong 高光倍率（写入 header.w）：1 = CPU/GPU 参考同款高光，
   * 0 = 关闭高光。地表像素的局部光高光另由光照着色器按地表标记置零。
   */
  specularScale = 1.0;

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
   * - slot3: Point=(decay, 0, 0, 0) | Spot=(decay, cosInner, cosOuter, 0)
   *          | Rect=(width, height, cosPhi, sinPhi)——phi 为 right 在平面正交基
   *            {@link rectAreaLightBasis} (right0, up0) 上的角，right = right0·cosPhi + up0·sinPhi
   *
   * 单位：position / range / width / height 均为**归一化 ECEF**（米 ÷ 6378137）。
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
    out[3] = Number.isFinite(this.specularScale) ? Math.max(0, this.specularScale) : 1.0;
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
        const { right0, up0 } = rectAreaLightBasis(l.direction);
        out[base + 14] = l.right.x * right0.x + l.right.y * right0.y + l.right.z * right0.z;
        out[base + 15] = l.right.x * up0.x + l.right.y * up0.y + l.right.z * up0.z;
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

/**
 * 物理平滑窗距离衰减因子（d=0 处有限无奇异，d>=range 处严格归 0）。
 * `dist` / `range` / 返回值与单位无关（同单位即可）：归一化 ECEF 下 range 量级
 * 1e-5（64 m）～1e-3（6.4 km），分母里的防零下限取 1e-12（= 6 µm，f32 可表示）
 * ——WGSL `computeLocalLightAtten` 同式。
 */
export function computeDistanceAttenuation(dist: number, range: number, decay: number = 2.0): number {
  if (!Number.isFinite(dist) || !Number.isFinite(range) || range <= 0 || dist >= range) {
    return 0;
  }
  const ratio = dist / range;
  const windowFactor = Math.pow(Math.max(0, 1 - Math.pow(ratio, 4)), 2);
  const denom = 1 + Math.pow(Math.max(0, dist) / Math.max(1e-12, range * 0.25), Math.max(0, decay));
  return windowFactor / denom;
}

/**
 * CPU 参考光照求值（与 WGSL 着色器 `evaluateLocalLightsWGSL` 同式，供单测和离线验证使用）。
 * @param worldPos 着色点（归一化 ECEF）
 * @param normal 表面法线（世界空间，内部归一化）
 * @param viewDir 指向相机的方向（内部归一化）
 * @param albedo 反照率
 * @param lights 局部光（`enabled=false` 或 `intensity<=0` 的跳过）
 * @param hemisphere 半球环境光（可省）
 * @param upDir 半球光天顶方向，缺省取地心方向 `worldPos`（WGSL 同款）
 * @param specularScale 高光倍率（= `LocalLightManager.specularScale`；地表像素由光照
 *   着色器传 0），默认 1
 * @returns 累加的 RGB 辐亮度（不含方向光）
 */
export function evaluateLocalLighting(
  worldPos: Cartesian3,
  normal: Cartesian3,
  viewDir: Cartesian3,
  albedo: RgbColor,
  lights: readonly LocalLight[],
  hemisphere?: HemisphereLight | null,
  upDir?: Cartesian3,
  specularScale = 1.0,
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
    const spec = 0.25 * Math.pow(ndoth, 32) * specularScale;

    const weight = light.intensity * atten;
    r += (albedo[0] * ndotl + spec) * light.color[0] * weight;
    g += (albedo[1] * ndotl + spec) * light.color[1] * weight;
    b += (albedo[2] * ndotl + spec) * light.color[2] * weight;
  }

  return [r, g, b];
}

/**
 * PBR 像素的局部光 CPU 参考（材质与色彩 W3 · R1；与 WGSL `evaluateLocalLightsPbrWGSL` 逐式同式）。
 * 与 {@link evaluateLocalLighting} 的差别只有两点：
 *  - 着色项换成 GGX 直射（与 `Brdf.directLight` / WGSL `pbrDirectLight` 同式，E = lightColor · π，
 *    lightColor = color · intensity · attenuation）；`specularScale` 乘在镜面项上；
 *  - **不计半球环境光**（PBR 像素的环境光由 IBL / `pbrIndirect` 独家提供，消除 W1 的双重半球光）。
 *
 * 几何 / 衰减 / 聚光内外锥 smoothstep / 矩形面最近点代表光源与 `evaluateLocalLighting` 逐式相同。
 * 与 `Brdf.directLight` 的关系：`specularScale === 1` 时逐通道恒等于
 * `directLight({ albedo, metallic, roughness, lightColor: color·intensity·atten }, { n, v, l })`。
 *
 * @param metallic 金属度（glTF metallicFactor，钳到 [0,1]）
 * @param roughness 感知粗糙度（glTF roughnessFactor，钳到 [0,1]；α = roughness² 带下限）
 * @param specularScale 高光总乘子（= UBO `header.w` × 着色器侧 `gGlobeSpecScale`；地表像素为 0）
 */
export function evaluateLocalLightingPbr(
  worldPos: Cartesian3,
  normal: Cartesian3,
  viewDir: Cartesian3,
  albedo: RgbColor,
  lights: readonly LocalLight[],
  metallic = 0.0,
  roughness = 0.5,
  specularScale = 1.0,
): RgbColor {
  const nMag = Cartesian3.magnitude(normal);
  const nx = nMag > 1e-12 ? normal.x / nMag : 0;
  const ny = nMag > 1e-12 ? normal.y / nMag : 0;
  const nz = nMag > 1e-12 ? normal.z / nMag : 1;

  const vMag = Cartesian3.magnitude(viewDir);
  const vx = vMag > 1e-12 ? viewDir.x / vMag : 0;
  const vy = vMag > 1e-12 ? viewDir.y / vMag : 0;
  const vz = vMag > 1e-12 ? viewDir.z / vMag : 1;

  const metallicC = clamp01(metallic);
  const alpha = pbrAlpha(roughness);
  const f0 = pbrF0(albedo, metallicC);
  const specScale = Number.isFinite(specularScale) ? Math.max(0, specularScale) : 1.0;
  const PI = Math.PI;

  let r = 0;
  let g = 0;
  let b = 0;

  for (const light of lights) {
    if (!light.enabled || light.intensity <= 0) continue;

    let lx = light.position.x - worldPos.x;
    let ly = light.position.y - worldPos.y;
    let lz = light.position.z - worldPos.z;
    let dist = Math.hypot(lx, ly, lz);

    if (light instanceof RectAreaLight) {
      // 矩形面光源：将着色点投影到矩形平面内找最近代表点（同 evaluateLocalLighting）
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

    const ndotlRaw = nx * dirX + ny * dirY + nz * dirZ;
    if (!(ndotlRaw > 0)) continue;

    const decay = light instanceof PointLight ? light.decay : 2.0;
    let atten = computeDistanceAttenuation(dist, light.range, decay);

    if (light instanceof SpotLight) {
      const cosAngle = -(dirX * light.direction.x + dirY * light.direction.y + dirZ * light.direction.z);
      atten *= smoothstep(Math.cos(light.outerConeRad), Math.cos(light.innerConeRad), cosAngle);
    } else if (light instanceof RectAreaLight) {
      const facing = Math.max(0, -(dirX * light.direction.x + dirY * light.direction.y + dirZ * light.direction.z));
      atten *= facing;
    }

    if (!(atten > 0)) continue;

    // GGX 直射（与 Brdf.directLight 同式）：half = normalize(L + V)，L ≈ −V 时回退 N
    const hx = dirX + vx;
    const hy = dirY + vy;
    const hz = dirZ + vz;
    const hLen = Math.hypot(hx, hy, hz);
    const hxN = hLen > 1e-6 ? hx / hLen : nx;
    const hyN = hLen > 1e-6 ? hy / hLen : ny;
    const hzN = hLen > 1e-6 ? hz / hLen : nz;
    const ndotv = Math.max(nx * vx + ny * vy + nz * vz, 0);
    const ndoth = Math.max(nx * hxN + ny * hyN + nz * hzN, 0);
    const vdoth = Math.max(vx * hxN + vy * hyN + vz * hzN, 0);
    const D = ggxD(ndoth, alpha);
    const G = smithG(ndotv, ndotlRaw, alpha);
    const F = fresnelSchlickRgb(vdoth, f0);
    const kd = (1 - metallicC) / PI;

    const weight = light.intensity * atten;
    const E = PI * ndotlRaw * weight;
    for (let c = 0; c < 3; c++) {
      const diffuse = (1 - F[c]) * albedo[c] * kd;
      const specular = D * G * F[c] * specScale;
      const lit = (diffuse + specular) * light.color[c] * E;
      if (c === 0) r += lit;
      else if (c === 1) g += lit;
      else b += lit;
    }
  }

  return [r, g, b];
}

/**
 * 配套 WGSL 局部光源计算模块（全部使用 vec4<f32> 数组，兼容 Chrome 157+ WGSL 对齐规范）。
 * 未绑定 group：由 LightingShader.injectLocalLightCore 以 `@group(3) @binding(8)` 绑定后
 * 注入光照核心。CPU/GPU 单位约定：position / range / width / height 均为归一化 ECEF
 * （米 ÷ 6378137）。
 */
export const LOCAL_LIGHT_WGSL_MODULE = /* wgsl */ `
// ══ 局部光源（点 / 聚光 / 矩形面）+ 半球环境光 ═════════════════════════════════
// UBO 布局 = LocalLightManager.packUniformBuffer（严格 16B 对齐，全 vec4<f32>）：
//   header     (lightCount, hemiEnabled, hemiIntensity, specularScale)
//   hemiSky    (skyR, skyG, skyB, 0)
//   hemiGround (groundR, groundG, groundB, 0)
//   slots[16]  每盏 4 个 vec4：
//     s0 (pos.xyz, range)
//     s1 (color.rgb, intensity)
//     s2 (dir.xyz, kind: 0 = Point, 1 = Spot, 2 = RectArea)
//     s3 Point = (decay, 0, 0, 0) | Spot = (decay, cosInner, cosOuter, 0)
//        RectArea = (width, height, cosPhi, sinPhi)
struct LocalLightBlock {
  header     : vec4<f32>,
  hemiSky    : vec4<f32>,
  hemiGround : vec4<f32>,
  slots      : array<vec4<f32>, 64>,
};

// 平滑窗距离衰减（与 CPU computeDistanceAttenuation 同式；防零下限 1e-12 = 6 µm）。
fn computeLocalLightAtten(dist: f32, range: f32, decay: f32) -> f32 {
  if (range <= 0.0 || dist >= range) {
    return 0.0;
  }
  let ratio = dist / range;
  let window = max(0.0, 1.0 - ratio * ratio * ratio * ratio);
  let denom = 1.0 + pow(max(0.0, dist) / max(1e-12, range * 0.25), max(0.0, decay));
  return (window * window) / denom;
}

// 矩形面光源的「右」方向：s3.zw = (cosPhi, sinPhi) 是 right 在平面正交基 (r0, u0)
// 上的角；r0 = normalize(法线 × 参考轴)，u0 = 法线 × r0（CPU rectAreaLightBasis 同式）。
// slot 布局只给 right 留了两个分量——传角而不是传向量，三个分量都能精确还原。
fn localLightRectRight(dir: vec3<f32>, s3: vec4<f32>) -> vec3<f32> {
  let refAxis = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.z) >= 0.9);
  let r0 = normalize(cross(dir, refAxis));
  let u0 = cross(dir, r0);
  return r0 * s3.z + u0 * s3.w;
}

// 局部光照求值（与 CPU evaluateLocalLighting 同式）：
//   hemiScale     乘在半球环境光项上（SSAO 只遮蔽环境光的约定；未接 SSAO 时为 1）
//   specularScale 乘在 Blinn-Phong 高光项上（地表像素传 0：地形 / 影像是漫反射表面）
fn evaluateLocalLightsWGSL(
  worldPos: vec3<f32>,
  normal: vec3<f32>,
  viewDir: vec3<f32>,
  albedo: vec3<f32>,
  block: LocalLightBlock,
  hemiScale: f32,
  specularScale: f32,
) -> vec3<f32> {
  let llN = normalize(normal);
  let llV = normalize(viewDir);
  var llAccum = vec3<f32>(0.0);

  // 1) 半球环境光：按法线与当地天顶（地心方向）夹角在地面色与天空色之间插值
  if (block.header.y > 0.5) {
    let llUp = normalize(worldPos);
    let llHemiW = 0.5 * dot(llN, llUp) + 0.5;
    let llHemiColor = mix(block.hemiGround.rgb, block.hemiSky.rgb, llHemiW);
    llAccum += albedo * llHemiColor * block.header.z * hemiScale;
  }

  let llCount = min(16u, u32(max(0.0, block.header.x)));
  for (var i: u32 = 0u; i < llCount; i = i + 1u) {
    let llBase = i * 4u;
    let llS0 = block.slots[llBase + 0u];
    let llS1 = block.slots[llBase + 1u];
    let llS2 = block.slots[llBase + 2u];
    let llS3 = block.slots[llBase + 3u];

    let llDir = normalize(llS2.xyz);
    let llKind = u32(llS2.w + 0.5);
    var llToLight = llS0.xyz - worldPos;

    // 矩形面光源：把着色点投影到矩形平面内，取最近点作为代表光源位置
    if (llKind == 2u) {
      let llRight = localLightRectRight(llDir, llS3);
      let llUp = cross(llDir, llRight);
      let llToP = worldPos - llS0.xyz;
      let llProjR = max(-llS3.x * 0.5, min(llS3.x * 0.5, dot(llToP, llRight)));
      let llProjU = max(-llS3.y * 0.5, min(llS3.y * 0.5, dot(llToP, llUp)));
      llToLight = llRight * llProjR + llUp * llProjU - llToP;
    }

    let llDist = length(llToLight);
    let llRange = llS0.w;
    if (llDist >= llRange) { continue; }
    // 阈值 1e-9（= 6 mm）：低于它才退化成沿法线，米级及以上与 CPU 参考（f64，1e-12）一致
    let llL = select(llN, llToLight / llDist, llDist > 1e-9);
    let llNdotL = max(0.0, dot(llN, llL));
    if (llNdotL <= 0.0) { continue; }

    // Point 的 decay 在 s3.x；Spot / RectArea 固定 2.0（与 CPU 参考一致）
    var llAtten = computeLocalLightAtten(llDist, llRange, select(2.0, llS3.x, llKind == 0u));
    if (llKind == 1u) {
      // 聚光：光源出射方向与光源→着色点方向夹角余弦，内外锥之间 smoothstep
      let llCosA = dot(-llL, llDir);
      llAtten *= smoothstep(llS3.z, llS3.y, llCosA);
    } else if (llKind == 2u) {
      // 矩形面：只从正面出射（近似）
      llAtten *= max(0.0, dot(-llL, llDir));
    }
    if (llAtten <= 0.0) { continue; }

    // Blinn-Phong 高光（可选：header.w × specularScale，任一为 0 即关）
    let llHalf = llL + llV;
    let llNdotH = max(0.0, dot(llN, llHalf / max(length(llHalf), 1e-6)));
    let llSpec = 0.25 * pow(llNdotH, 32.0) * block.header.w * specularScale;
    let llWeight = llS1.w * llAtten;
    llAccum += (albedo * llNdotL + vec3<f32>(llSpec)) * llS1.rgb * llWeight;
  }
  return llAccum;
}
`;

/**
 * PBR 像素的局部光源 WGSL 模块（材质与色彩 W3 · R1）：由
 * `LightingShader.injectPbrCore` 仅当变体同时含局部光累加行与 PBR 时追加进 PBR 模块。
 * 依赖 PBR 模块的 `gRoughness` / `gMetallic` / `pbrAlphaFromRoughness` / `pbrDggx` /
 * `pbrGsmith` / `pbrFschlick` / `PBR_DIELECTRIC_F0` / `PBR_PI`，以及局部光模块的
 * `LocalLightBlock` / `computeLocalLightAtten` / `localLightRectRight`（WGSL 模块作用域
 * 声明与顺序无关）。与 CPU `evaluateLocalLightingPbr` / `Brdf.directLight` 逐式同式：
 *  - 点 / 聚光走精确 GGX 直射（E = lightColor · π，lightColor = color · intensity · atten）；
 *  - 矩形面光沿用最近代表点投影 + GGX（无面积高光拉长；LTC 明确 defer W4）；
 *  - **忽略 `block.header.y/.z` 半球环境光**（PBR 像素环境光由 `pbrIndirect` 独家提供）；
 *  - `specularScale × block.header.w` = 高光总乘子（地表像素传统上为 0）。
 */
export const LOCAL_LIGHT_PBR_WGSL_MODULE = /* wgsl */ `
// ══ PBR 像素的局部光源（W3 · R1）：精确 GGX 直射，无半球环境光 ═══════════════════
// 与 CPU evaluateLocalLightingPbr / Brdf.directLight 同式；几何 / 衰减 / 聚光内外锥 /
// 矩形面最近点与 evaluateLocalLightsWGSL 逐式相同，只有着色项换成 GGX。
fn evaluateLocalLightsPbrWGSL(
  worldPos: vec3<f32>,
  normal: vec3<f32>,
  viewDir: vec3<f32>,
  albedo: vec3<f32>,
  block: LocalLightBlock,
  specularScale: f32,
) -> vec3<f32> {
  let lpN = normalize(normal);
  let lpV = normalize(viewDir);
  let lpAlpha = pbrAlphaFromRoughness(gRoughness);
  let lpF0 = mix(vec3<f32>(PBR_DIELECTRIC_F0), albedo, gMetallic);
  let lpSpecScale = block.header.w * specularScale;
  var lpAccum = vec3<f32>(0.0);

  let lpCount = min(16u, u32(max(0.0, block.header.x)));
  for (var lpI: u32 = 0u; lpI < lpCount; lpI = lpI + 1u) {
    let lpBase = lpI * 4u;
    let lpS0 = block.slots[lpBase + 0u];
    let lpS1 = block.slots[lpBase + 1u];
    let lpS2 = block.slots[lpBase + 2u];
    let lpS3 = block.slots[lpBase + 3u];

    let lpDir = normalize(lpS2.xyz);
    let lpKind = u32(lpS2.w + 0.5);
    var lpToLight = lpS0.xyz - worldPos;

    // 矩形面光源：把着色点投影到矩形平面内，取最近点作为代表光源位置
    if (lpKind == 2u) {
      let lpRight = localLightRectRight(lpDir, lpS3);
      let lpUp = cross(lpDir, lpRight);
      let lpToP = worldPos - lpS0.xyz;
      let lpProjR = max(-lpS3.x * 0.5, min(lpS3.x * 0.5, dot(lpToP, lpRight)));
      let lpProjU = max(-lpS3.y * 0.5, min(lpS3.y * 0.5, dot(lpToP, lpUp)));
      lpToLight = lpRight * lpProjR + lpUp * lpProjU - lpToP;
    }

    let lpDist = length(lpToLight);
    let lpRange = lpS0.w;
    if (lpDist >= lpRange) { continue; }
    let lpL = select(lpN, lpToLight / lpDist, lpDist > 1e-9);
    let lpNdotL = dot(lpN, lpL);
    if (lpNdotL <= 0.0) { continue; }

    var lpAtten = computeLocalLightAtten(lpDist, lpRange, select(2.0, lpS3.x, lpKind == 0u));
    if (lpKind == 1u) {
      let lpCosA = dot(-lpL, lpDir);
      lpAtten *= smoothstep(lpS3.z, lpS3.y, lpCosA);
    } else if (lpKind == 2u) {
      lpAtten *= max(0.0, dot(-lpL, lpDir));
    }
    if (lpAtten <= 0.0) { continue; }

    // GGX 直射（与 pbrDirectLight 同式；E = lightColor · π，lightColor = s1.rgb · intensity · atten）
    let lpNdotV = max(dot(lpN, lpV), 0.0);
    let lpHalfRaw = lpL + lpV;
    let lpHalfLen = length(lpHalfRaw);
    let lpHalf = select(lpN, lpHalfRaw / max(lpHalfLen, 1e-6), lpHalfLen > 1e-6);
    let lpNdotH = max(dot(lpN, lpHalf), 0.0);
    let lpVdotH = max(dot(lpV, lpHalf), 0.0);
    let lpD = pbrDggx(lpNdotH, lpAlpha);
    let lpG = pbrGsmith(lpNdotV, lpNdotL, lpAlpha);
    let lpF = pbrFschlick(lpVdotH, lpF0);
    let lpKd = (vec3<f32>(1.0) - lpF) * (1.0 - gMetallic);
    let lpDiffuse = lpKd * albedo / PBR_PI;
    let lpSpecular = lpD * lpG * lpF * lpSpecScale;
    let lpWeight = lpS1.w * lpAtten;
    lpAccum += (lpDiffuse + lpSpecular) * lpS1.rgb * lpWeight * PBR_PI * lpNdotL;
  }
  return lpAccum;
}
`;
