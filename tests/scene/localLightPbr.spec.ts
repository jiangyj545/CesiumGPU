import { describe, expect, it } from 'vitest';
import {
  LIGHTING_SHADER,
  LIGHTING_SHADER_AP,
  LIGHTING_SHADER_AP_HDR,
  LIGHTING_SHADER_HDR,
  injectPbrCore,
  injectLocalLightCore,
  selectLightingShader,
} from '../../src/shaders/LightingShader';
import {
  HemisphereLight,
  LOCAL_LIGHT_PBR_WGSL_MODULE,
  LOCAL_LIGHT_WGSL_MODULE,
  LocalLightManager,
  PointLight,
  RectAreaLight,
  SpotLight,
  computeDistanceAttenuation,
  evaluateLocalLighting,
  evaluateLocalLightingPbr,
  rectAreaLightBasis,
  type RgbColor,
} from '../../src/scene/LocalLight';
import { directLight, ggxD, pbrAlpha } from '../../src/math/Brdf';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Camera } from '../../src/scene/Camera';

/**
 * W3 · R1：PBR 像素的局部光 GGX（局部光 + PBR 交叉变体）。
 *
 * 契约：
 *  1. 零回归：旧模块 `LOCAL_LIGHT_WGSL_MODULE` / `evaluateLocalLighting` / 无局部光或
 *     pbr=false 的变体文本不变。
 *  2. pbr ∧ localLights 变体：PBR 模块追加 `evaluateLocalLightsPbrWGSL`，累加行拆成
 *     `if (gShadingModel >= PBR_SHADING_MODEL_ID) { GGX } else { 旧 Blinn-Phong }`；
 *     锚点漂移 / 重复注入抛错；花括号配平、@fragment 恰一次、缓存同引用。
 *  3. CPU 参考 `evaluateLocalLightingPbr`：specularScale=1 时逐通道 = `Brdf.directLight`
 *     之和（点 / 聚光 / 矩形面最近点），并与 UBO 打包镜像一致；金属 metallic=1 无漫反射；
 *     镜面峰 = D(N·H=1) = 1/(π·α²)（α = roughness²）——手工推导值对账：
 *     红证 = 把 WGSL `pbrDggx` 的 `a2` 改成 `alpha`（或把 CPU `ggxD` 换成 α）→ 本章节
 *     的镜面峰断言必红。
 */

const TAIL_LDR = `
  // Tone mapping (Reinhard) — 地表像素跳过（显示色数据直通，见 fs_main isGlobe 注释）
  if (!isGlobe) {
    color = color / (color + vec3<f32>(1.0));
  }

  // Gamma correction — 地表像素跳过
  if (!isGlobe) {
    color = pow(color, vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;
const TAIL_HDR = `
  // P2 HDR passthrough: tone mapping + gamma move to ToneMappingPass
  return vec4<f32>(color, 1.0);
}
`;
/** HDR 直通 + PBR 尾段（LightingShader.TAIL_PASSTHROUGH_PBR 的逐字节副本，见 pbrLighting.spec）。 */
const TAIL_PASSTHROUGH_PBR = `
  // toneMapping:'none' 调试直通 + PBR：PBR 像素（shadingModel 1）在线性域 → 输出前 gamma 2.2
  // 编码到显示域（不做色调映射）；legacy / 地表 / unlit 像素已是显示域，原样直通。
  if (gShadingModel >= PBR_SHADING_MODEL_ID) {
    color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;
/** pbr 变体尾段：LDR = TAIL_LDR；HDR（非 linear）= TAIL_PASSTHROUGH_PBR。 */
const pbrTail = (hdr: boolean): string => (hdr ? TAIL_PASSTHROUGH_PBR : TAIL_LDR);
const EXPECT_BASE = (hdr: boolean, aerial: boolean): string =>
  aerial ? (hdr ? LIGHTING_SHADER_AP_HDR : LIGHTING_SHADER_AP) : (hdr ? LIGHTING_SHADER_HDR : LIGHTING_SHADER);
function coreOf(variant: string, hdr: boolean): string {
  const tail = hdr ? TAIL_HDR : TAIL_LDR;
  if (!variant.endsWith(tail)) throw new Error('coreOf: variant does not end with its tail');
  return variant.slice(0, variant.length - tail.length);
}
function stripWgslComments(wgsl: string): string {
  return wgsl
    .split('\n')
    .map((l) => l.replace(/\/\/.*$/, ''))
    .join('\n')
    .replace(/\/\*[\s\S]*?\*\//g, '');
}
function braceBalanced(wgsl: string): boolean {
  let depth = 0;
  for (const ch of stripWgslComments(wgsl)) {
    if (ch === '{') depth++;
    else if (ch === '}') { depth--; if (depth < 0) return false; }
  }
  return depth === 0;
}
const count = (s: string, needle: string): number => s.split(needle).length - 1;
const maxGroup = (s: string): number => Math.max(...[...s.matchAll(/@group\((\d+)\)/g)].map((m) => Number(m[1])));

const ACCUM_LEGACY = 'color += evaluateLocalLightsWGSL(worldPos, normal, viewDir, albedo, localLights, gAmbientOcclusion, gGlobeSpecScale);';
const ACCUM_PBR_CALL = 'color += evaluateLocalLightsPbrWGSL(worldPos, normal, viewDir, albedo, localLights, gGlobeSpecScale);';

// ── 1. 零回归：旧模块 / 旧函数 / 无局部光 & pbr=false 变体 ────────────────────

describe('R1 零回归：旧局部光模块与不相关变体文本不变', () => {
  it('LOCAL_LIGHT_WGSL_MODULE 仍是旧 Blinn-Phong 公式，不含 PBR GGX 函数', () => {
    expect(LOCAL_LIGHT_WGSL_MODULE).toContain('evaluateLocalLightsWGSL');
    expect(LOCAL_LIGHT_WGSL_MODULE).toContain('pow(llNdotH, 32.0)');
    expect(LOCAL_LIGHT_WGSL_MODULE).toContain('block.hemiSky.rgb');
    expect(LOCAL_LIGHT_WGSL_MODULE).not.toContain('evaluateLocalLightsPbrWGSL');
    expect(LOCAL_LIGHT_WGSL_MODULE).not.toContain('pbrDggx');
  });

  it('旧 CPU 参考 evaluateLocalLighting 仍计半球环境光（行为不变）', () => {
    const hemi = new HemisphereLight({ skyColor: [0.4, 0.6, 1.0], groundColor: [0.2, 0.1, 0.05], intensity: 0.5 });
    const up = new Cartesian3(0, 0, 1);
    const lit = evaluateLocalLighting(new Cartesian3(0, 0, 1), up, up, [1, 1, 1], [], hemi, up);
    expect(lit[2]).toBeCloseTo(0.5, 6);
  });

  it('pbr 无局部光变体 = injectPbrCore(原核心)，不含任何局部光 PBR 痕迹', () => {
    for (const hdr of [false, true]) for (const aerial of [false, true]) {
      const core = coreOf(EXPECT_BASE(hdr, aerial), hdr);
      const src = selectLightingShader(hdr, false, false, aerial, false, { pbr: true });
      expect(src).toBe(injectPbrCore(core, { hasSky: aerial }) + pbrTail(hdr));
      expect(src).not.toContain('evaluateLocalLightsPbrWGSL');
      expect(src).not.toContain('localLights');
      expect(count(src, 'fn pbrDggx(')).toBe(1);
      expect(count(src, 'fn computeDirectionalLight(')).toBe(1);
    }
  });

  it('非 pbr 局部光变体保持旧累加行（无分派、无 GGX）', () => {
    for (const hdr of [false, true]) for (const aerial of [false, true]) {
      const src = selectLightingShader(hdr, false, false, aerial, true);
      expect(src).toContain(ACCUM_LEGACY);
      expect(src).not.toContain('evaluateLocalLightsPbrWGSL');
    }
  });
});

// ── 2. pbr + localLights 变体：注入、分派、锚点、守卫 ─────────────────────────

describe('R1 pbr + localLights 变体：GGX 模块追加 + 像素分派', () => {
  it('LOCAL_LIGHT_PBR_WGSL_MODULE 复用 PBR 基础函数且不含半球项', () => {
    expect(LOCAL_LIGHT_PBR_WGSL_MODULE).toContain('fn evaluateLocalLightsPbrWGSL(');
    for (const needle of [
      'pbrDggx(', 'pbrGsmith(', 'pbrFschlick(', 'pbrAlphaFromRoughness(',
      'gRoughness', 'gMetallic', 'PBR_DIELECTRIC_F0', 'PBR_PI',
      'computeLocalLightAtten(', 'localLightRectRight(',
      'block.header.w * specularScale',
    ]) {
      expect(LOCAL_LIGHT_PBR_WGSL_MODULE).toContain(needle);
    }
    // 无半球环境光（block.header.y / hemiSky / hemiGround）——避免与 pbrIndirect 双重计环境光
    expect(LOCAL_LIGHT_PBR_WGSL_MODULE).not.toContain('block.header.y');
    expect(LOCAL_LIGHT_PBR_WGSL_MODULE).not.toContain('hemiSky');
    expect(LOCAL_LIGHT_PBR_WGSL_MODULE).not.toContain('hemiGround');
  });

  it('16 组合 × {局部光, 局部光+SSAO}：GGX 定义 + if/else 分派、旧行保留在 else、配平、@fragment 恰一次、@group ≤ 3', () => {
    let n = 0;
    for (const hdr of [false, true]) for (const shadow of [false, true]) for (const cloud of [false, true]) for (const aerial of [false, true]) {
      for (const adv of [true, { localLights: true, ssao: true }] as const) {
        const src = selectLightingShader(hdr, shadow, cloud, aerial, adv, { pbr: true });
        expect(braceBalanced(src), `v${n}`).toBe(true);
        expect(maxGroup(src), `v${n}`).toBeLessThanOrEqual(3);
        expect(count(src, '@fragment'), `v${n}`).toBe(1);
        expect(count(src, 'fn evaluateLocalLightsPbrWGSL('), `v${n}`).toBe(1);
        expect(count(src, 'fn evaluateLocalLightsWGSL('), `v${n}`).toBe(1);
        expect(count(src, 'fn pbrDggx('), `v${n}`).toBe(1);
        expect(src, `v${n}`).toContain(ACCUM_PBR_CALL);
        expect(src, `v${n}`).toContain(ACCUM_LEGACY);
        const pbrIdx = src.indexOf(ACCUM_PBR_CALL);
        const legacyIdx = src.indexOf(ACCUM_LEGACY);
        const ifIdx = src.lastIndexOf('if (gShadingModel >= PBR_SHADING_MODEL_ID) {', pbrIdx);
        const elseIdx = src.indexOf('} else {', pbrIdx);
        expect(ifIdx, `v${n}`).toBeGreaterThan(0);
        expect(elseIdx, `v${n}`).toBeGreaterThan(pbrIdx);
        expect(legacyIdx, `v${n}`).toBeGreaterThan(elseIdx);
        // GGX 模块在 fs_main 之前（与 PBR 模块同段）
        expect(src.indexOf('fn evaluateLocalLightsPbrWGSL('), `v${n}`).toBeLessThan(src.indexOf('@fragment'));
        n++;
      }
    }
    expect(n).toBe(32);
  });

  it('pbr + localLights 变体 = injectPbrCore(injectLocalLightCore(核心)) + 同尾段；缓存同引用', () => {
    for (const hdr of [false, true]) for (const aerial of [false, true]) {
      const core = injectLocalLightCore(coreOf(EXPECT_BASE(hdr, aerial), hdr));
      const expected = injectPbrCore(core, { hasSky: aerial }) + pbrTail(hdr);
      const got = selectLightingShader(hdr, false, false, aerial, true, { pbr: true });
      expect(got).toBe(expected);
      expect(selectLightingShader(hdr, false, false, aerial, true, { pbr: true })).toBe(got);
    }
  });

  it('局部光累加行锚点漂移 / 重复注入抛错', () => {
    const base = injectLocalLightCore(coreOf(LIGHTING_SHADER, false));
    expect(() => injectPbrCore(base.replace(ACCUM_LEGACY, 'color += evaluateLocalLightsWGSL(other);'), { hasSky: false }))
      .toThrow(/local-light accumulation line/);
    expect(() => injectPbrCore(injectPbrCore(base))).toThrow(/already injected/);
    // 无局部光模块时仍正常注入（不受新锚点影响）
    const plain = injectPbrCore(coreOf(LIGHTING_SHADER, false));
    expect(plain).toContain('fn computeDirectionalLight(');
    expect(plain).not.toContain('evaluateLocalLightsPbrWGSL');
  });
});

// ── 3. CPU 参考 evaluateLocalLightingPbr 数值契约 ─────────────────────────────

const ES = Camera.EARTH_SCALE;
const toVec = (p: Cartesian3): [number, number, number] => [p.x, p.y, p.z];

describe('R1 CPU 参考 evaluateLocalLightingPbr：GGX 直射数值', () => {
  const p0 = new Cartesian3(1, 0, 0);
  const n0 = new Cartesian3(1, 0, 0);
  const v0 = new Cartesian3(1, 0, 0);
  const white: RgbColor = [1, 1, 1];

  /** 与「逐灯 directLight 求和」对照（specularScale = 1 应逐式相等；不经过 evaluateLocalLightingPbr）。 */
  function directSum(
    worldPos: Cartesian3, normal: Cartesian3, viewDir: Cartesian3, albedo: RgbColor,
    lights: PointLight[], metallic: number, roughness: number,
  ): RgbColor {
    const nv = Cartesian3.normalize(normal, new Cartesian3());
    const vv = Cartesian3.normalize(viewDir, new Cartesian3());
    const out: RgbColor = [0, 0, 0];
    for (const light of lights) {
      const to = Cartesian3.subtract(light.position, worldPos, new Cartesian3());
      const dist = Cartesian3.magnitude(to);
      if (dist >= light.range) continue;
      const l = Cartesian3.normalize(to, new Cartesian3());
      if (Cartesian3.dot(nv, l) <= 0) continue;
      const atten = computeDistanceAttenuation(dist, light.range, light.decay);
      if (atten <= 0) continue;
      const w = light.intensity * atten;
      const lightColor: RgbColor = [light.color[0] * w, light.color[1] * w, light.color[2] * w];
      const c = directLight(
        { albedo: [albedo[0], albedo[1], albedo[2]], metallic, roughness, lightColor },
        { n: toVec(nv), v: toVec(vv), l: toVec(l) },
      );
      out[0] += c[0]; out[1] += c[1]; out[2] += c[2];
    }
    return out;
  }

  it('正对点光白电介质：= directLight 之和；镜面峰 = 1/(π·α²) 解析值；≠ 旧 Blinn 公式', () => {
    const light = new PointLight({ position: new Cartesian3(1 + 40 / ES, 0, 0), color: [1, 0.8, 0.6], intensity: 3, range: 400 / ES });
    const roughness = 0.5;
    const pbr = evaluateLocalLightingPbr(p0, n0, v0, white, [light], 0, roughness, 1);
    const sum = directSum(p0, n0, v0, white, [light], 0, roughness);
    for (let c = 0; c < 3; c++) expect(pbr[c]).toBeCloseTo(sum[c], 10);

    // 解析值：镜面峰 D = 1/(π·α²)，α = roughness²；F = 0.04（V·H = 1）；G = 0.5/(1+1)
    const atten = computeDistanceAttenuation(40 / ES, 400 / ES, 2);
    const w = 3 * atten;
    const alpha = pbrAlpha(roughness);
    const D = ggxD(1, alpha);
    expect(D).toBeCloseTo(1 / (Math.PI * alpha * alpha), 8);
    const expectedR = ((1 - 0.04) + D * 0.25 * 0.04 * Math.PI) * 1 * w;
    expect(pbr[0]).toBeCloseTo(expectedR, 8);
    expect(pbr[1]).toBeCloseTo(expectedR * 0.8, 8);
    expect(pbr[2]).toBeCloseTo(expectedR * 0.6, 8);

    // 旧 Blinn 公式不同（albedo·N·L + 0.25·N·H^32 = 1.25 × w）
    const legacy = evaluateLocalLighting(p0, n0, v0, white, [light], null, undefined, 1);
    expect(Math.abs(pbr[0] - legacy[0])).toBeGreaterThan(0.05 * w);
  });

  it('金属 metallic = 1：无漫反射（正对镜面峰 = albedo × D·G·E，逐通道比例 = albedo 比例）', () => {
    const light = new PointLight({ position: new Cartesian3(1 + 40 / ES, 0, 0), color: [1, 1, 1], intensity: 2, range: 400 / ES });
    const albedo: RgbColor = [0.9, 0.7, 0.3];
    const roughness = 0.6;
    const metal = evaluateLocalLightingPbr(p0, n0, v0, albedo, [light], 1, roughness, 1);
    const sum = directSum(p0, n0, v0, albedo, [light], 1, roughness);
    for (let c = 0; c < 3; c++) expect(metal[c]).toBeCloseTo(sum[c], 10);

    // 手工：F0 = albedo；正对时 F = albedo，kd 项 = (1-metallic)/π = 0
    const atten = computeDistanceAttenuation(40 / ES, 400 / ES, 2);
    const w = 2 * atten;
    const alpha = pbrAlpha(roughness);
    const specFactor = ggxD(1, alpha) * 0.25 * Math.PI * w; // D·G·(π·N·L·w)
    for (let c = 0; c < 3; c++) expect(metal[c]).toBeCloseTo(albedo[c] * specFactor, 8);
    expect(metal[0] / metal[1]).toBeCloseTo(albedo[0] / albedo[1], 8);

    // 对照：非金属同点白介质 → 漫反射主导（明显高于纯镜面）
    const die = evaluateLocalLightingPbr(p0, n0, v0, white, [light], 0, roughness, 1);
    expect(die[0]).toBeCloseTo(
      ((1 - 0.04) + ggxD(1, alpha) * 0.25 * 0.04 * Math.PI) * w,
      8,
    );
    expect(die[0]).not.toBeCloseTo(metal[0], 1);
  });

  it('specularScale 只缩放镜面项（0 = 纯漫反射；随倍率线性变化）', () => {
    const light = new PointLight({ position: new Cartesian3(1 + 40 / ES, 0, 0), color: [1, 1, 1], intensity: 2, range: 400 / ES });
    const n45 = Cartesian3.normalize(new Cartesian3(1, 1, 0), new Cartesian3());
    const v45 = new Cartesian3(1, 0, 0);
    const r0 = evaluateLocalLightingPbr(p0, n45, v45, white, [light], 0, 0.4, 0);
    const r1 = evaluateLocalLightingPbr(p0, n45, v45, white, [light], 0, 0.4, 1);
    const r2 = evaluateLocalLightingPbr(p0, n45, v45, white, [light], 0, 0.4, 2);
    for (let c = 0; c < 3; c++) {
      expect(r0[c]).toBeGreaterThan(0);                       // 漫反射保留
      expect(r2[c] - r0[c]).toBeCloseTo(2 * (r1[c] - r0[c]), 10);
    }
  });

  it('聚光内外锥：外锥外 = 0；内锥内 = 同参数点光；过渡区 = 点光 × smoothstep(cosOuter, cosInner, cosA)', () => {
    const lightPos = new Cartesian3(0, 0, 1e-3);
    const dirDown = new Cartesian3(0, 0, -1);
    const inner = 0.2, outer = 0.5;
    const spot = new SpotLight({ position: lightPos, direction: dirDown, color: [1, 0.9, 0.8], intensity: 5, range: 0.01, innerConeRad: inner, outerConeRad: outer });
    const point = new PointLight({ position: lightPos, color: [1, 0.9, 0.8], intensity: 5, range: 0.01, decay: 2.0 });
    /** 沿与出射方向夹角 a 的光线放表面点；法线指向光源（N·L = 1），视线沿法线。 */
    const sampleAt = (angle: number): { pos: Cartesian3; lit: RgbColor } => {
      const d = 5e-4;
      const w = new Cartesian3(0, Math.sin(angle), -Math.cos(angle)); // 光 → 表面
      const pos = new Cartesian3(lightPos.x + w.x * d, lightPos.y + w.y * d, lightPos.z + w.z * d);
      const normal = new Cartesian3(-w.x, -w.y, -w.z);               // 表面 → 光
      return {
        pos,
        lit: evaluateLocalLightingPbr(pos, normal, normal, white, [spot], 0, 0.5, 1),
      };
    };
    const litPointAt = (angle: number): RgbColor => {
      const d = 5e-4;
      const w = new Cartesian3(0, Math.sin(angle), -Math.cos(angle));
      const pos = new Cartesian3(lightPos.x + w.x * d, lightPos.y + w.y * d, lightPos.z + w.z * d);
      const normal = new Cartesian3(-w.x, -w.y, -w.z);
      return evaluateLocalLightingPbr(pos, normal, normal, white, [point], 0, 0.5, 1);
    };

    // 内锥内（夹角 0）：spot = point
    const inside = sampleAt(0);
    expect(inside.lit[0]).toBeCloseTo(litPointAt(0)[0], 10);
    expect(inside.lit[0]).toBeGreaterThan(0);
    // 外锥外（夹角 1.0 rad > outer 0.5）：0（提前 continue，无 NaN）
    expect(sampleAt(1.0).lit).toEqual([0, 0, 0]);
    // 过渡区（0.35 rad）：smoothstep(cos(0.5), cos(0.2), cos(0.35))
    const t = (Math.cos(0.35) - Math.cos(outer)) / (Math.cos(inner) - Math.cos(outer));
    const factor = t * t * (3 - 2 * t);
    expect(factor).toBeGreaterThan(0);
    expect(factor).toBeLessThan(1);
    const mid = sampleAt(0.35);
    expect(mid.lit[0]).toBeCloseTo(litPointAt(0.35)[0] * factor, 10);
  });

  it('矩形面光：正对平面中心 = 同参数点光（最近代表点 = 中心，cosPhi = 1）', () => {
    const pos = new Cartesian3(1 + 60 / ES, 0, 0);
    const rect = new RectAreaLight({
      position: pos, direction: new Cartesian3(-1, 0, 0), right: new Cartesian3(0, 1, 0),
      width: 120 / ES, height: 30 / ES, color: [1, 0.9, 0.8], intensity: 2, range: 300 / ES,
    });
    const point = new PointLight({ position: pos, color: [1, 0.9, 0.8], intensity: 2, range: 300 / ES, decay: 2 });
    const r = evaluateLocalLightingPbr(p0, n0, v0, white, [rect], 0, 0.5, 1);
    const q = evaluateLocalLightingPbr(p0, n0, v0, white, [point], 0, 0.5, 1);
    const sum = directSum(p0, n0, v0, white, [point], 0, 0.5);
    for (let c = 0; c < 3; c++) {
      expect(r[c]).toBeCloseTo(q[c], 9);
      expect(r[c]).toBeCloseTo(sum[c], 9);
    }
  });

  it('PBR 参考无半球项：只有半球光（无局部光）时返回 0，而旧参考返回 > 0', () => {
    const hemi = new HemisphereLight({ skyColor: [0.4, 0.6, 1.0], groundColor: [0.2, 0.1, 0.05], intensity: 0.7 });
    expect(evaluateLocalLighting(p0, n0, v0, white, [], hemi)[0]).toBeGreaterThan(0);
    const inactive = [
      new PointLight({ position: new Cartesian3(1 + 40 / ES, 0, 0), enabled: false }),
      new PointLight({ position: new Cartesian3(1 + 40 / ES, 0, 0), intensity: 0 }),
    ];
    expect(evaluateLocalLightingPbr(p0, n0, v0, white, [], 0, 0.5, 1)).toEqual([0, 0, 0]);
    expect(evaluateLocalLightingPbr(p0, n0, v0, white, inactive, 0, 0.5, 1)).toEqual([0, 0, 0]);
  });
});

// ── 4. UBO 打包 → 镜像对账（点 / 聚光 / 矩形面 + 半球光被忽略）───────────────

describe('R1 CPU 参考与 UBO 打包镜像（按 LocalLightManager.packUniformBuffer 数据求值）同向', () => {
  function makeScene(): LocalLightManager {
    const mgr = new LocalLightManager();
    mgr.hemisphere = new HemisphereLight({ skyColor: [0.4, 0.6, 1.0], groundColor: [0.2, 0.15, 0.1], intensity: 0.6 });
    mgr.add(new PointLight({ position: new Cartesian3(1, 0, 40 / ES), color: [1, 0.7, 0.3], intensity: 3, range: 400 / ES }));
    mgr.add(new SpotLight({ position: new Cartesian3(1, 0.0005, 300 / ES), direction: new Cartesian3(0, 0, -1), color: [0.3, 0.85, 1], intensity: 4, range: 800 / ES, innerConeRad: 0.2, outerConeRad: 0.5 }));
    mgr.add(new RectAreaLight({ position: new Cartesian3(1, 0.002, 60 / ES), direction: new Cartesian3(0, -1, 0), right: new Cartesian3(0, 0, 1), width: 120 / ES, height: 30 / ES, color: [1, 0.9, 0.8], intensity: 2, range: 300 / ES }));
    return mgr;
  }
  const samples: Array<[Cartesian3, Cartesian3, Cartesian3]> = [];
  for (let i = 0; i < 24; i++) {
    const t = (i / 23) * 2 - 1;
    samples.push([
      new Cartesian3(1, t * 0.0004, (i % 5) * 30 / ES),
      new Cartesian3(i % 2, i % 3 === 0 ? 1 : 0, (i % 4) - 1.5),
      new Cartesian3(0.3, t * 0.5, 1),
    ]);
  }
  const albedo: RgbColor = [0.6, 0.65, 0.7];

  /** UBO → directLight 镜像（独立还原几何 / 衰减 / 矩形面代表点；specularScale = 1）。 */
  function evalPbrMirror(
    ubo: Float32Array, worldPos: Cartesian3, normal: Cartesian3, viewDir: Cartesian3,
    metal: number, roughness: number,
  ): RgbColor {
    const nn = Cartesian3.normalize(normal, new Cartesian3());
    const vv = Cartesian3.normalize(viewDir, new Cartesian3());
    const nv = toVec(nn);
    const vvT = toVec(vv);
    const out: RgbColor = [0, 0, 0];
    const countL = Math.min(16, Math.trunc(Math.max(0, ubo[0])));
    for (let i = 0; i < countL; i++) {
      const b = 12 + i * 16;
      const pos = new Cartesian3(ubo[b], ubo[b + 1], ubo[b + 2]);
      const range = ubo[b + 3];
      const color: RgbColor = [ubo[b + 4], ubo[b + 5], ubo[b + 6]];
      const intensity = ubo[b + 7];
      const dir = Cartesian3.normalize(new Cartesian3(ubo[b + 8], ubo[b + 9], ubo[b + 10]), new Cartesian3());
      const kind = Math.round(ubo[b + 11]);
      let toLight = Cartesian3.subtract(pos, worldPos, new Cartesian3());
      if (kind === 2) {
        const { right0, up0 } = rectAreaLightBasis(dir);
        const right = new Cartesian3(
          right0.x * ubo[b + 14] + up0.x * ubo[b + 15],
          right0.y * ubo[b + 14] + up0.y * ubo[b + 15],
          right0.z * ubo[b + 14] + up0.z * ubo[b + 15]);
        const upAxis = Cartesian3.cross(dir, right, new Cartesian3());
        const toP = Cartesian3.negate(toLight, new Cartesian3());
        const projR = Math.max(-ubo[b + 12] * 0.5, Math.min(ubo[b + 12] * 0.5, Cartesian3.dot(toP, right)));
        const projU = Math.max(-ubo[b + 13] * 0.5, Math.min(ubo[b + 13] * 0.5, Cartesian3.dot(toP, upAxis)));
        toLight = new Cartesian3(
          right.x * projR + upAxis.x * projU - toP.x,
          right.y * projR + upAxis.y * projU - toP.y,
          right.z * projR + upAxis.z * projU - toP.z);
      }
      const dist = Cartesian3.magnitude(toLight);
      if (dist >= range) continue;
      const l = dist > 1e-9 ? Cartesian3.multiplyByScalar(toLight, 1 / dist, new Cartesian3()) : nn;
      const ndotl = Cartesian3.dot(nn, l);
      if (ndotl <= 0) continue;
      let atten = computeDistanceAttenuation(dist, range, kind === 0 ? ubo[b + 12] : 2);
      const cosA = Cartesian3.dot(Cartesian3.negate(l, new Cartesian3()), dir);
      if (kind === 1) {
        const t = Math.min(1, Math.max(0, (cosA - ubo[b + 14]) / (ubo[b + 13] - ubo[b + 14])));
        atten *= t * t * (3 - 2 * t);
      } else if (kind === 2) {
        atten *= Math.max(0, cosA);
      }
      if (atten <= 0) continue;
      const w = intensity * atten;
      const lightColor: RgbColor = [color[0] * w, color[1] * w, color[2] * w];
      const c = directLight(
        { albedo: [albedo[0], albedo[1], albedo[2]], metallic: metal, roughness, lightColor },
        { n: nv, v: vvT, l: toVec(l) },
      );
      out[0] += c[0]; out[1] += c[1]; out[2] += c[2];
    }
    return out;
  }

  it('24 个采样点 × 3 组材质（电介质 / 半金属 / 金属）：CPU 参考与 UBO 镜像一致（相对误差 < 1e-6）', () => {
    const mgr = makeScene();
    const ubo = mgr.packUniformBuffer();
    expect(ubo[1]).toBe(1); // 半球光仍被打进 UBO（旧路径用）——PBR 端必须忽略它
    for (const [metal, rough] of [[0, 0.5], [0.5, 0.35], [1, 0.15]] as const) {
      for (const [pos, normal, view] of samples) {
        const cpu = evaluateLocalLightingPbr(pos, normal, view, albedo, mgr.list, metal, rough, 1);
        const mirror = evalPbrMirror(ubo, pos, normal, view, metal, rough);
        for (let c = 0; c < 3; c++) {
          const scale = Math.max(1, Math.abs(cpu[c]), Math.abs(mirror[c]));
          // CPU 参考用 f64 光源参数、镜像读 f32 UBO 字节：差异上界 = f32 打包输入舍入
          expect(Math.abs(cpu[c] - mirror[c]), `metal=${metal} rough=${rough} c=${c}`).toBeLessThanOrEqual(1e-6 * scale);
        }
      }
    }
  });
});
