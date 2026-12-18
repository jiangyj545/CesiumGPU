import { describe, expect, it } from 'vitest';
import {
  LEGACY_MATERIAL,
  PBR_DIELECTRIC_F0,
  PBR_SHADING_MODEL_ID,
  decodeMaterialTexel,
  directLight,
  encodeMaterialTexel,
  envBrdfApprox,
  fresnelSchlick,
  fresnelSchlickRoughness,
  ggxD,
  iblIrradiance6Tap,
  indirectLightHemisphere,
  indirectLightSky,
  packMaterialRgba8,
  pbrAlpha,
  pbrF0,
  smithG,
  smithG1,
  unpackMaterialRgba8,
} from '../../src/math/Brdf';

/**
 * PBR BRDF CPU 镜像（src/math/Brdf.ts）的不变量单测（材质与色彩 PBR 改造 W1 · T1）：
 *
 *  1. GGX D 归一：半球积分 ∫ D(N·H) (N·H) dω = 1（α ∈ {0.05, 0.2, 0.5, 1}）；
 *  2. Smith 高度相关 G：互易（对称）、G2 ≥ 不相干 G1·G1（两者 < 1 时严格 >，红证见下）
 *     ——不相干形式在 r=0.5/μo=0.3 的定向反照率 0.8298 比高度相关 0.8379 暗 1%，
 *     参考值断言 [0.834, 0.842] 会因改回不相干而变红；
 *  3. 能量守恒（定性反照率）：白金属全域 ≤ 1；电介质 / 半金属 N·V ≥ 0.5 ≤ 1.04；
 *     电介质掠射（N·V = 0.05）已知超出 1（(1−F(V·H)) 耦合的单次散射模型缺陷，特征化断言）；
 *  4. 互易：f(L,V)·(N·L 归一) = f(V,L) 逐通道差 ≤ 1e-12；
 *  5. metallic = 1 漫反射 = 0；白 Lambert 正对光 ≈ albedo（±6%，F = 0.04）；
 *  6. EnvBRDFApprox ∈ [0,1] 且随粗糙度单调不增；r=0/NoV=1 时 A+B = 1；
 *  7. IBL：向上白体 = sky（旧 ambient 口径）、向下 = 0.5·sky、iblScale=0 归零、金属有反射、
 *     ao 只乘间接光不乘自发光、6-tap 各向同性天空 = 原辐射；
 *  8. material RGBA8 打包 / 解包往返 ≤ 1/255；legacy 缺省 (0, 0.5, 1, 0)。
 */

const PI = Math.PI;

/** 半球网格求积（极角 θ ∈ [0, π/2]、方位 φ ∈ [0, 2π) 中点法）。 */
function integrateHemisphere(f: (theta: number, phi: number) => number, nTheta = 400, nPhi = 800): number {
  let sum = 0;
  for (let i = 0; i < nTheta; i++) {
    const theta = ((i + 0.5) / nTheta) * (PI / 2);
    const sinT = Math.sin(theta);
    let ring = 0;
    for (let j = 0; j < nPhi; j++) ring += f(theta, ((j + 0.5) / nPhi) * 2 * PI);
    sum += ring * sinT * (PI / 2 / nTheta) * ((2 * PI) / nPhi);
  }
  return sum;
}

/** Hammersley 低差异序列（QMC，确定性）。 */
function hammersley(i: number, n: number): [number, number] {
  let bits = i >>> 0;
  bits = ((bits << 16) | (bits >>> 16)) >>> 0;
  bits = (((bits & 0x55555555) << 1) | ((bits & 0xaaaaaaaa) >>> 1)) >>> 0;
  bits = (((bits & 0x33333333) << 2) | ((bits & 0xcccccccc) >>> 2)) >>> 0;
  bits = (((bits & 0x0f0f0f0f) << 4) | ((bits & 0xf0f0f0f0) >>> 4)) >>> 0;
  bits = (((bits & 0x00ff00ff) << 8) | ((bits & 0xff00ff00) >>> 8)) >>> 0;
  return [i / n, bits * 2.3283064365386963e-10];
}

/**
 * 定向反照率 E(μ_o) = ∫ f(μ_l, μ_o) · μ_l dω_l（albedo = 1，除以其白光色外全部量纲）：
 *  - 漫反射项：(1 − F(V·H))(1 − metallic)/π · μ_l，L 空间网格求积；
 *  - 镜面项：GGX NDF 重要性采样（h 的 pdf = D(n·h)，D 与 pdf 抵消）：E_spec = E[ V·F·4(V·h)·μ_l/(n·h) ]。
 * `correlated = false` 时把 V 换成不相干 Smith V_sep = G1(μ_o)·G1(μ_l)/(4 μ_o μ_l)——红证反例。
 */
function directionalAlbedo(
  metallic: number,
  roughness: number,
  muO: number,
  samples = 100_000,
  correlated = true,
): number[] {
  const alpha = pbrAlpha(roughness);
  const f0 = pbrF0([1, 1, 1], metallic);
  const sinO = Math.sqrt(1 - muO * muO);
  const v = [sinO, 0, muO];
  const out: number[] = [];
  for (let c = 0; c < 3; c++) {
    let diff = 0;
    const nT = 120, nP = 240;
    for (let i = 0; i < nT; i++) {
      const th = ((i + 0.5) / nT) * (PI / 2);
      const st = Math.sin(th), ct = Math.cos(th);
      for (let j = 0; j < nP; j++) {
        const ph = ((j + 0.5) / nP) * 2 * PI;
        const l = [st * Math.cos(ph), st * Math.sin(ph), ct];
        const hl = Math.hypot(l[0] + v[0], l[1] + v[1], l[2] + v[2]);
        const h = [(l[0] + v[0]) / hl, (l[1] + v[1]) / hl, (l[2] + v[2]) / hl];
        const vdh = Math.max(v[0] * h[0] + v[1] * h[1] + v[2] * h[2], 0);
        diff += ((1 - fresnelSchlick(vdh, f0[c])) * (1 - metallic) / PI) * ct * st;
      }
    }
    diff *= (PI / 2 / nT) * ((2 * PI) / nP);

    let spec = 0;
    for (let i = 0; i < samples; i++) {
      const [xi1, xi2] = hammersley(i, samples);
      const cosTheta = Math.sqrt((1 - xi1) / (xi1 * (alpha * alpha - 1) + 1));
      const sinTheta = Math.sqrt(1 - cosTheta * cosTheta);
      const phi = 2 * PI * xi2;
      const h = [sinTheta * Math.cos(phi), sinTheta * Math.sin(phi), cosTheta];
      const vdh = v[0] * h[0] + v[1] * h[1] + v[2] * h[2];
      if (vdh <= 0) continue;
      const l = [2 * vdh * h[0] - v[0], 2 * vdh * h[1] - v[1], 2 * vdh * h[2] - v[2]];
      const muL = l[2];
      if (muL <= 0) continue;
      const weight = (4 * vdh * muL) / cosTheta;
      const V = correlated
        ? smithG(muO, muL, alpha)
        : (smithG1(muO, alpha) * smithG1(muL, alpha)) / (4 * muO * muL);
      spec += V * fresnelSchlick(vdh, f0[c]) * weight;
    }
    out.push(spec / samples + diff);
  }
  return out;
}

describe('GGX D 归一化', () => {
  it.each([0.05, 0.2, 0.5, 1])('α = %s：∫ D(N·H)·(N·H) dω = 1 ± 1e-3', (alpha) => {
    const integral = integrateHemisphere((theta) => ggxD(Math.cos(theta), alpha) * Math.cos(theta));
    expect(Math.abs(integral - 1)).toBeLessThan(1e-3);
  });

  it('D 峰值在 N·H = 1：D(1, α) = 1/(π·α²)，且关于 N·H 单调递减', () => {
    for (const a of [0.05, 0.2, 0.5, 1]) {
      expect(ggxD(1, a)).toBeCloseTo(1 / (PI * a * a), 6);
      const seq = [0, 0.3, 0.6, 0.9, 1].map((h) => ggxD(h, a));
      for (let i = 1; i < seq.length; i++) expect(seq[i]).toBeGreaterThanOrEqual(seq[i - 1]);
    }
  });
});

describe('Smith 高度相关 G（Filament 可见度项）', () => {
  it('互易：G(μv, μl) = G(μl, μv)，逐点差 ≤ 1e-12', () => {
    for (const a of [0.05, 0.5, 1]) {
      for (const x of [0.05, 0.3, 0.6, 1]) {
        for (const y of [0.05, 0.3, 0.6, 1]) {
          expect(Math.abs(smithG(x, y, a) - smithG(y, x, a))).toBeLessThanOrEqual(1e-12);
        }
      }
    }
  });

  it('G2 = G·4·N·L·N·V ≥ 不相干 G1(μl)·G1(μv)；两者都 < 1 时严格更亮（红证）', () => {
    for (const a of [0.05, 0.3, 1]) {
      for (let xi = 1; xi <= 4; xi++) {
        for (let yi = 1; yi <= 4; yi++) {
          const nl = xi / 4, nv = yi / 4;
          const g2c = smithG(nv, nl, a) * 4 * nl * nv;
          const g2s = smithG1(nl, a) * smithG1(nv, a);
          if (nl < 1 && nv < 1) expect(g2c).toBeGreaterThan(g2s);
          else expect(Math.abs(g2c - g2s)).toBeLessThan(1e-9);
        }
      }
    }
    // 内部点 (μl=0.3, μv=0.6, α=0.5)：高度相关比不相干亮 ≥ 2%（换成不相干形式此断言必红）
    const g2c = smithG(0.6, 0.3, 0.5) * 4 * 0.3 * 0.6;
    const g2s = smithG1(0.3, 0.5) * smithG1(0.6, 0.5);
    expect((g2c - g2s) / g2s).toBeGreaterThanOrEqual(0.02);
  });
});

describe('Schlick 菲涅尔', () => {
  it('F(cosθ = 1) = F0；F(cosθ = 0) = 1；随 cosθ 单调递减', () => {
    for (const f0 of [PBR_DIELECTRIC_F0, 0.5, 1]) {
      expect(fresnelSchlick(1, f0)).toBeCloseTo(f0, 12);
      expect(fresnelSchlick(0, f0)).toBeCloseTo(1, 12);
      for (let i = 1; i <= 10; i++) {
        expect(fresnelSchlick(i / 10, f0)).toBeLessThanOrEqual(fresnelSchlick((i - 1) / 10, f0));
      }
    }
  });

  it('F_SchlickRoughness：粗糙度 1 时恒 F0（无掠射增亮）；r = 0 退化为 Schlick（F90 = 1）', () => {
    for (const cosT of [0, 0.3, 0.7, 1]) {
      expect(fresnelSchlickRoughness(cosT, PBR_DIELECTRIC_F0, 1)).toBeCloseTo(PBR_DIELECTRIC_F0, 12);
      expect(fresnelSchlickRoughness(cosT, PBR_DIELECTRIC_F0, 0)).toBeCloseTo(fresnelSchlick(cosT, PBR_DIELECTRIC_F0), 12);
    }
  });
});

describe('EnvBRDFApprox（Karis 2013 split-sum 近似）', () => {
  it('F0·A + B ∈ [0, 1]，且随粗糙度单调不增（NoV 与 F0 全扫描）', () => {
    for (const f0 of [PBR_DIELECTRIC_F0, 0.5, 1]) {
      for (const nDotV of [0.02, 0.1, 0.3, 0.6, 1]) {
        let prev = Infinity;
        for (let i = 0; i <= 100; i++) {
          const [a, b] = envBrdfApprox(i / 100, nDotV);
          expect(a).toBeGreaterThanOrEqual(0);
          expect(a).toBeLessThanOrEqual(1);
          expect(b).toBeGreaterThanOrEqual(0);
          expect(b).toBeLessThanOrEqual(1);
          const s = f0 * a + b;
          expect(s).toBeGreaterThanOrEqual(0);
          expect(s).toBeLessThanOrEqual(1 + 1e-9);
          expect(s).toBeLessThanOrEqual(prev + 1e-9);
          prev = s;
        }
      }
    }
  });

  it('理想镜面（r = 0, N·V = 1）：A + B = 1（全反射）', () => {
    const [a, b] = envBrdfApprox(0, 1);
    expect(a + b).toBeCloseTo(1, 6);
  });
});

describe('方向光直射 directLight', () => {
  const n: [number, number, number] = [0, 0, 1];

  it('白 Lambert 正对光 ≈ albedo × lightColor（±6%，F0 = 0.04 的漫反射扣减）', () => {
    const o = directLight(
      { albedo: [0.5, 0.5, 0.5], metallic: 0, roughness: 1, lightColor: [1, 1, 1] },
      { n, v: [0, 0, 1], l: [0, 0, 1] },
    );
    for (const c of o) {
      expect(c).toBeCloseTo(0.5, 1);
      expect(Math.abs(c - 0.5) / 0.5).toBeLessThan(0.06);
    }
  });

  it('metallic = 1 漫反射 = 0：输出恒等于 D·G·F·lightColor·π·N·L 的镜面分项', () => {
    const albedo: [number, number, number] = [0.9, 0.2, 0.5];
    const lightColor: [number, number, number] = [1.2, 0.8, 0.6];
    const v: [number, number, number] = [0.3, 0, Math.sqrt(1 - 0.09)];
    const l: [number, number, number] = [0.5, 0, Math.sqrt(0.75)];
    const o = directLight({ albedo, metallic: 1, roughness: 0.3, lightColor }, { n, v, l });
    const hRaw = [l[0] + v[0], l[1] + v[1], l[2] + v[2]];
    const hl = Math.hypot(hRaw[0], hRaw[1], hRaw[2]);
    const h = [hRaw[0] / hl, hRaw[1] / hl, hRaw[2] / hl];
    const nDotL = n[2] * l[2];
    const nDotV = n[2] * v[2];
    const nDotH = h[2];
    const vDotH = v[0] * h[0] + v[1] * h[1] + v[2] * h[2];
    const alpha = pbrAlpha(0.3);
    const D = ggxD(nDotH, alpha);
    const G = smithG(nDotV, nDotL, alpha);
    for (let c = 0; c < 3; c++) {
      const F = fresnelSchlick(vDotH, albedo[c]);
      const expected = D * G * F * lightColor[c] * PI * nDotL;
      expect(o[c]).toBeCloseTo(expected, 10);
    }
  });

  it('背光（N·L ≤ 0）直射 = 0', () => {
    expect(directLight({ albedo: [1, 1, 1], metallic: 0, roughness: 0.5, lightColor: [1, 1, 1] }, { n, v: [0, 0, 1], l: [0, 0, -1] }))
      .toEqual([0, 0, 0]);
  });

  it('互易：f(L,V) = f(V,L)（直接项 / (E·N·L) 逐通道差 ≤ 1e-12）', () => {
    const p = { albedo: [0.7, 0.5, 0.3] as [number, number, number], metallic: 0.4, roughness: 0.35, lightColor: [1, 1, 1] as [number, number, number] };
    const dirs = [[0.5, 0, Math.sqrt(0.75)], [0.2, 0.3, Math.sqrt(1 - 0.13)], [0.8, 0, 0.6]] as Array<[number, number, number]>;
    for (const a of dirs) {
      for (const b of dirs) {
        const nDotL = a[2]; // n·a
        const nDotV = b[2];
        const lab = directLight(p, { n, v: b, l: a });
        const lba = directLight(p, { n, v: a, l: b });
        for (let c = 0; c < 3; c++) {
          const fab = lab[c] / (PI * nDotL);
          const fba = lba[c] / (PI * nDotV);
          expect(Math.abs(fab - fba)).toBeLessThanOrEqual(1e-12);
        }
      }
    }
  });
});

describe('能量守恒（定向反照率 E(μo) = ∫ f·N·L dω ≤ 1）', () => {
  it('白金属（metallic = 1，纯镜面）：粗糙度 × N·V 全扫描 ≤ 1 + 1e-3', () => {
    for (const rough of [0.05, 0.2, 0.5, 1]) {
      for (const muO of [0.05, 0.2, 0.5, 1]) {
        const e = Math.max(...directionalAlbedo(1, rough, muO));
        expect(e, `r=${rough} μo=${muO}`).toBeLessThanOrEqual(1 + 1e-3);
      }
    }
  });

  it('电介质 / 半金属（metallic = 0 / 0.5）：N·V ≥ 0.5 时 ≤ 1.04', () => {
    for (const metallic of [0, 0.5]) {
      for (const rough of [0.05, 0.2, 0.5, 1]) {
        for (const muO of [0.5, 1]) {
          const e = Math.max(...directionalAlbedo(metallic, rough, muO));
          expect(e, `m=${metallic} r=${rough} μo=${muO}`).toBeLessThanOrEqual(1.04);
        }
      }
    }
  });

  it('红证：高度相关参考值 E(metallic=1, r=0.5, μo=0.3) ∈ [0.834, 0.842]；不相干 Smith 为 0.830 → 落在区间外', () => {
    const corr = directionalAlbedo(1, 0.5, 0.3, 200_000, true)[0];
    const sep = directionalAlbedo(1, 0.5, 0.3, 200_000, false)[0];
    expect(corr).toBeGreaterThanOrEqual(0.834);
    expect(corr).toBeLessThanOrEqual(0.842);
    expect(sep).toBeLessThan(0.834);
  });

  it('已知缺陷（特征化）：电介质掠射 N·V = 0.05 超出 1（(1−F(V·H)) 耦合 + 单次散射，W2 能量补偿）', () => {
    for (const rough of [0.05, 0.2, 0.5, 1]) {
      expect(Math.max(...directionalAlbedo(0, rough, 0.05))).toBeGreaterThan(1);
    }
  });
});

describe('IBL（间接光）', () => {
  const up: [number, number, number] = [0, 1, 0];
  const sky: [number, number, number] = [0.5, 0.6, 0.7];

  it('无 AP 半球环境光：向上白体 = sky（旧 ambient 逐值口径），向下白体 = 0.5·sky', () => {
    const upWhite = indirectLightHemisphere({ albedo: [1, 1, 1], metallic: 0, roughness: 0.5 }, up, { up, skyColor: sky });
    for (let c = 0; c < 3; c++) expect(upWhite[c]).toBeCloseTo(sky[c], 12);
    const downWhite = indirectLightHemisphere({ albedo: [1, 1, 1], metallic: 0, roughness: 0.5 }, [0, -1, 0], { up, skyColor: sky });
    for (let c = 0; c < 3; c++) expect(downWhite[c]).toBeCloseTo(sky[c] * 0.5, 12);
  });

  it('iblScale = 0 → 间接光归零（自发光保留）；ao 只乘间接光', () => {
    const env = { up, sunDir: up, radiance: () => [1, 1, 1] as [number, number, number] };
    const zero = indirectLightSky({ albedo: [1, 1, 1], metallic: 1, roughness: 0.1, iblScale: 0 }, up, up, env);
    expect(zero).toEqual([0, 0, 0]);
    const em = [0.2, 0.1, 0.05] as [number, number, number];
    const withEm = indirectLightSky({ albedo: [1, 1, 1], metallic: 1, roughness: 0.5, iblScale: 0, emissive: em }, up, up, env);
    expect(withEm).toEqual(em);
    const ao0 = indirectLightSky({ albedo: [0.8, 0.8, 0.8], metallic: 0, roughness: 0.5, ao: 0 }, up, up, env);
    expect(ao0).toEqual([0, 0, 0]);
    const ao1 = indirectLightSky({ albedo: [0.8, 0.8, 0.8], metallic: 0, roughness: 0.5, ao: 1 }, up, up, env);
    const aoHalf = indirectLightSky({ albedo: [0.8, 0.8, 0.8], metallic: 0, roughness: 0.5, ao: 0.5 }, up, up, env);
    for (let c = 0; c < 3; c++) expect(aoHalf[c]).toBeCloseTo(ao1[c] * 0.5, 12);
  });

  it('金属有天空色反射：光滑金属 = 反射方向辐射 × F90；粗糙金属趋近 6-tap 平均', () => {
    const reflDir: [number, number, number] = [0, 1, 0]; // V = N = up → reflect(-V, N) = up
    const radiance = (d: [number, number, number]) => (d[1] > 0.5 ? [1, 0, 0] as [number, number, number] : [0, 0, 1] as [number, number, number]);
    const smooth = indirectLightSky({ albedo: [1, 1, 1], metallic: 1, roughness: 0.05 }, up, up, { up, sunDir: up, radiance });
    expect(smooth[0]).toBeGreaterThan(0.9);  // 红通道占优（镜面探针 = 反射方向天空）
    expect(smooth[2]).toBeLessThan(0.01);
    const rough = indirectLightSky({ albedo: [1, 1, 1], metallic: 1, roughness: 1 }, up, up, { up, sunDir: up, radiance });
    const avg = iblIrradiance6Tap(up, up, radiance);
    const [a, b] = envBrdfApprox(1, 1);
    for (let c = 0; c < 3; c++) expect(rough[c]).toBeCloseTo(avg[c] * (a + b), 10);
    expect(reflDir[1]).toBe(1);
  });

  it('各向同性天空：6-tap 辐照 = 原辐射；天底不可见时只按上半球归一', () => {
    const iso = iblIrradiance6Tap([0, 1, 0], up, () => [0.3, 0.4, 0.5] as [number, number, number]);
    expect(iso[0]).toBeCloseTo(0.3, 12);
    expect(iso[1]).toBeCloseTo(0.4, 12);
    expect(iso[2]).toBeCloseTo(0.5, 12);
    const skyOnly = iblIrradiance6Tap([0, 1, 0], up, (d) => (d[1] >= -1e-9 ? [1, 1, 1] as [number, number, number] : [0, 0, 0] as [number, number, number]));
    expect(skyOnly[0]).toBeCloseTo(1, 12);
  });
});

describe('material RGBA8 打包 / 解包', () => {
  it('打包 → 解包往返 ≤ 1/255（metallic / roughness / ao）', () => {
    for (const [m, r, ao] of [[0, 0, 0], [0.3, 0.7, 0.5], [1, 1, 1], [0.123, 0.987, 0.5]]) {
      const bytes = packMaterialRgba8(m, r, ao, PBR_SHADING_MODEL_ID);
      expect(bytes).toHaveLength(4);
      expect(bytes[3]).toBe(PBR_SHADING_MODEL_ID);
      const v = unpackMaterialRgba8(bytes);
      expect(Math.abs(v.metallic - m)).toBeLessThanOrEqual(1 / 255);
      expect(Math.abs(v.roughness - r)).toBeLessThanOrEqual(1 / 255);
      expect(Math.abs(v.ao - ao)).toBeLessThanOrEqual(1 / 255);
      expect(v.shadingModel).toBe(PBR_SHADING_MODEL_ID);
    }
  });

  it('fs_pbr 纹素编码（id ÷ 255）→ 光照端解码（round(a·255)）id 精确往返；legacy 清空纹素 = id 0', () => {
    const texel = encodeMaterialTexel(0.25, 0.75, 0.5, PBR_SHADING_MODEL_ID);
    expect(texel[3]).toBeCloseTo(PBR_SHADING_MODEL_ID / 255, 12);
    // rgba8unorm 量化：round(x · 255) / 255
    const quantized = texel.map((x) => Math.round(x * 255) / 255) as [number, number, number, number];
    const dec = decodeMaterialTexel(quantized);
    expect(dec.shadingModel).toBe(PBR_SHADING_MODEL_ID);
    expect(dec.metallic).toBeCloseTo(0.25, 2);
    expect(decodeMaterialTexel([0, 0, 0, 0]).shadingModel).toBe(0);
  });

  it('legacy 缺省 = (0, 0.5, 1, 0)', () => {
    expect(LEGACY_MATERIAL).toEqual({ metallic: 0, roughness: 0.5, ao: 1, shadingModel: 0 });
  });
});
