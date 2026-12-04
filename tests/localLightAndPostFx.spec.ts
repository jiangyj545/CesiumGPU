import { describe, it, expect } from 'vitest';
import { Cartesian3 } from '../src/math/Cartesian3';
import {
  PointLight,
  SpotLight,
  RectAreaLight,
  HemisphereLight,
  LocalLightManager,
  LocalLightKind,
  LOCAL_LIGHT_UBO_FLOATS,
  LOCAL_LIGHT_UBO_BYTES,
  LOCAL_LIGHT_HEADER_FLOATS,
  FLOATS_PER_LOCAL_LIGHT,
  MAX_LOCAL_LIGHTS,
  computeDistanceAttenuation,
  evaluateLocalLighting,
  LOCAL_LIGHT_WGSL_MODULE,
} from '../src/scene/LocalLight';
import {
  generateSsaoKernel,
  generateSsaoNoise,
  computeAutoExposure,
  buildColorGradingLut,
  SensorPostEffect,
  SSAO_WGSL,
  SENSOR_POST_WGSL,
} from '../src/postprocessing/ScreenSpaceEffects';

describe('LocalLight & ScreenSpaceEffects', () => {
  it('PointLight 衰减在 d=0 最大、随距离递减、d>=range 严格为 0', () => {
    const a0 = computeDistanceAttenuation(0, 100, 2);
    const a50 = computeDistanceAttenuation(50, 100, 2);
    const a100 = computeDistanceAttenuation(100, 100, 2);
    const a150 = computeDistanceAttenuation(150, 100, 2);
    expect(a0).toBeCloseTo(1, 5);
    expect(a50).toBeGreaterThan(0);
    expect(a50).toBeLessThan(a0);
    expect(a100).toBe(0);
    expect(a150).toBe(0);
  });

  it('SpotLight 锥内受照、锥外衰减为 0', () => {
    const spot = new SpotLight({
      position: new Cartesian3(0, 0, 10),
      direction: new Cartesian3(0, 0, -1),
      color: [1, 0.8, 0.6],
      intensity: 2,
      range: 50,
      innerConeRad: Math.PI / 12,
      outerConeRad: Math.PI / 6,
    });
    const litCenter = evaluateLocalLighting(
      new Cartesian3(0, 0, 0),
      new Cartesian3(0, 0, 1),
      new Cartesian3(0, 0, 1),
      [1, 1, 1],
      [spot],
    );
    expect(litCenter[0]).toBeGreaterThan(0.1);

    // 偏离中心角 ~63° > 外锥 30° → 严格为 0
    const litOutside = evaluateLocalLighting(
      new Cartesian3(20, 0, 0),
      new Cartesian3(0, 0, 1),
      new Cartesian3(0, 0, 1),
      [1, 1, 1],
      [spot],
    );
    expect(litOutside[0]).toBe(0);
    expect(litOutside[1]).toBe(0);
    expect(litOutside[2]).toBe(0);
  });

  it('HemisphereLight 朝天取天空色、朝地取地面色', () => {
    const hemi = new HemisphereLight({
      skyColor: [0.2, 0.4, 1.0],
      groundColor: [0.8, 0.2, 0.1],
      intensity: 1.0,
    });
    const up = new Cartesian3(0, 0, 1);
    const topLit = evaluateLocalLighting(new Cartesian3(0, 0, 1), up, up, [1, 1, 1], [], hemi, up);
    const botLit = evaluateLocalLighting(
      new Cartesian3(0, 0, 1),
      new Cartesian3(0, 0, -1),
      up,
      [1, 1, 1],
      [],
      hemi,
      up,
    );
    expect(topLit[2]).toBeCloseTo(1.0, 5);
    expect(botLit[0]).toBeCloseTo(0.8, 5);
  });

  it('LocalLightManager 严格 16B 对齐打包 UBO 与上限保护', () => {
    expect(LOCAL_LIGHT_UBO_BYTES % 16).toBe(0);
    expect(LOCAL_LIGHT_WGSL_MODULE).toContain('evaluateLocalLightsWGSL');

    const mgr = new LocalLightManager();
    mgr.hemisphere = new HemisphereLight({ skyColor: [0.3, 0.6, 0.9], groundColor: [0.2, 0.1, 0.05], intensity: 0.5 });
    mgr.add(new PointLight({ position: new Cartesian3(1, 2, 3), range: 10, intensity: 2, color: [1, 0.5, 0.25] }));
    mgr.add(new RectAreaLight({ position: new Cartesian3(4, 5, 6), direction: new Cartesian3(0, 0, -1), width: 2, height: 1, range: 20, intensity: 3 }));

    const ubo = mgr.packUniformBuffer();
    expect(ubo.length).toBe(LOCAL_LIGHT_UBO_FLOATS);
    expect(ubo[0]).toBe(2); // count
    expect(ubo[1]).toBe(1); // hemiEnabled
    expect(ubo[2]).toBeCloseTo(0.5, 5);

    // 第 1 盏光：Point
    const b0 = LOCAL_LIGHT_HEADER_FLOATS;
    expect(ubo[b0 + 0]).toBe(1);
    expect(ubo[b0 + 3]).toBe(10);
    expect(ubo[b0 + 11]).toBe(LocalLightKind.Point);

    // 第 2 盏光：RectArea
    const b1 = LOCAL_LIGHT_HEADER_FLOATS + FLOATS_PER_LOCAL_LIGHT;
    expect(ubo[b1 + 11]).toBe(LocalLightKind.RectArea);
    expect(ubo[b1 + 12]).toBe(2);

    // 超出最大数量抛出错误
    for (let i = 2; i < MAX_LOCAL_LIGHTS; i++) {
      mgr.add(new PointLight({ position: new Cartesian3(i, 0, 0) }));
    }
    expect(() => mgr.add(new PointLight({ position: new Cartesian3(99, 0, 0) }))).toThrow();
  });

  it('generateSsaoKernel 全部样本位于上半球单位球内且噪声为单位向量', () => {
    const k = generateSsaoKernel(16, 42);
    expect(k.length).toBe(16 * 4);
    for (let i = 0; i < 16; i++) {
      const x = k[i * 4];
      const y = k[i * 4 + 1];
      const z = k[i * 4 + 2];
      expect(z).toBeGreaterThanOrEqual(0);
      expect(Math.hypot(x, y, z)).toBeLessThanOrEqual(1.0001);
    }

    const noise = generateSsaoNoise(4, 7);
    expect(noise.length).toBe(4 * 4 * 4);
    for (let i = 0; i < 16; i++) {
      expect(Math.hypot(noise[i * 4], noise[i * 4 + 1])).toBeCloseTo(1, 5);
      expect(noise[i * 4 + 2]).toBe(0);
    }
    expect(SSAO_WGSL).toContain('1.0 - uv.y * 2.0');
  });

  it('computeAutoExposure 亮场景降曝光、暗场景提曝光并防护 NaN', () => {
    const bright = computeAutoExposure(1.5, 1.0, 0.5);
    const dark = computeAutoExposure(0.03, 1.0, 0.5);
    expect(bright).toBeLessThan(1.0);
    expect(dark).toBeGreaterThan(1.0);
    expect(computeAutoExposure(Number.NaN, 1.2, 0.5)).toBeCloseTo(1.2, 5);
    expect(computeAutoExposure(0.5, 1.2, -1)).toBeCloseTo(1.2, 5);
  });

  it('buildColorGradingLut 正确生成 3D LUT 且 SensorPostEffect 支持无 GPU 安全构造', () => {
    const lut = buildColorGradingLut('thermal', 8);
    expect(lut.length).toBe(8 * 8 * 8 * 4);
    // 最高亮度 (7,7,7) 应近似炽白 (255,255,255)
    const maxIdx = ((7 * 8 + 7) * 8 + 7) * 4;
    expect(lut[maxIdx]).toBe(255);
    expect(lut[maxIdx + 1]).toBe(255);
    expect(lut[maxIdx + 2]).toBe(255);

    const nv = buildColorGradingLut('nightvision', 8);
    const midIdx = ((4 * 8 + 4) * 8 + 4) * 4;
    expect(nv[midIdx + 1]).toBeGreaterThan(nv[midIdx]); // 绿色通道主导

    const fx = new SensorPostEffect(null, { preset: 'drone_osd', intensity: 0.9 });
    expect(fx.preset).toBe('drone_osd');
    expect(() => fx.prepare()).not.toThrow();
    expect(() => fx.destroy()).not.toThrow();
    expect(SENSOR_POST_WGSL).toContain('1.0 - uv.y * 2.0');
  });
});
