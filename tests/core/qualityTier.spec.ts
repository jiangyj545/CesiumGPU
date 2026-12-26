import { describe, expect, it } from 'vitest';
import {
  tierFromAdapterInfo,
  qualityFromUrl,
  QUALITY_PRESETS,
  weatherQualityFromUrl,
  type QualityPreset,
  type QualityTierName,
  type WeatherQualityName,
} from '../../src/core/QualityTier';
import { WEATHER_QUALITY_PRESETS, type WeatherQuality } from '../../src/effect/WeatherSystem';

/**
 * QualityTier 纯函数测试(Saltline 技巧 7):GPU 信息串→档位判定
 * (low 关键词优先)、URL 覆盖解析、三档预设完整性/单调性。
 */

describe('QualityTier(GPU 串→档位)', () => {
  it('low 关键词优先:软件光栅器与核显判 low', () => {
    expect(tierFromAdapterInfo('SwiftShader')).toBe('low');
    expect(tierFromAdapterInfo('llvmpipe (LLVM 17)')).toBe('low');
    expect(tierFromAdapterInfo('Intel(R) UHD Graphics 770')).toBe('low');
    expect(tierFromAdapterInfo('Intel(R) Iris(R) Xe Graphics')).toBe('low');
    expect(tierFromAdapterInfo('Microsoft Basic Render Driver')).toBe('low');
  });

  it('high 关键词:独显判 high(大小写不敏感)', () => {
    expect(tierFromAdapterInfo('NVIDIA GeForce RTX 4090')).toBe('high');
    expect(tierFromAdapterInfo('AMD Radeon RX 7900 XTX')).toBe('high');
    expect(tierFromAdapterInfo('Apple M3 Pro')).toBe('high');
    expect(tierFromAdapterInfo('Intel(R) Arc A770 Graphics')).toBe('high');
    // low 优先于 high:带 RTX 字样的 SwiftShader(极端)仍 low
    expect(tierFromAdapterInfo('SwiftShader RTX simulator')).toBe('low');
  });

  it('缺省 mid:无关键词命中', () => {
    expect(tierFromAdapterInfo('Unknown Graphics Device')).toBe('mid');
    expect(tierFromAdapterInfo('')).toBe('mid');
  });

  it('?q= URL 覆盖:合法档名通过,非法/缺省返回 null', () => {
    expect(qualityFromUrl('?q=low')).toBe('low');
    expect(qualityFromUrl('?q=high&foo=bar')).toBe('high');
    expect(qualityFromUrl('?other=1')).toBeNull();
    expect(qualityFromUrl('?q=ultra')).toBeNull();
  });

  it('预设表完整性:三档齐全且字段单调(high>=mid>=low)', () => {
    const t = ['high', 'mid', 'low'] as const;
    for (const k of t) {
      const p = QUALITY_PRESETS[k]!;
      expect(p.tier).toBe(k);
      expect(p.dprCap).toBeGreaterThan(0);
      expect(p.oceanSegments).toBeGreaterThanOrEqual(2);
      expect(p.reflectionRtSize).toBeGreaterThanOrEqual(64);
      expect(p.particleCount).toBeGreaterThan(0);
    }
    expect(QUALITY_PRESETS.high!.dprCap).toBeGreaterThan(QUALITY_PRESETS.mid!.dprCap);
    expect(QUALITY_PRESETS.mid!.dprCap).toBeGreaterThan(QUALITY_PRESETS.low!.dprCap);
    expect(QUALITY_PRESETS.high!.oceanSegments).toBeGreaterThan(QUALITY_PRESETS.low!.oceanSegments);
    expect(QUALITY_PRESETS.high!.particleCount).toBeGreaterThan(QUALITY_PRESETS.low!.particleCount);
  });

  it('detectQualityPreset:?q= 强制覆盖(不触 requestAdapter)', async () => {
    const { detectQualityPreset } = await import('../../src/core/QualityTier');
    const p = await detectQualityPreset({ search: '?q=low', adapterString: undefined });
    expect(p.tier).toBe('low');
    expect(p.particleCount).toBe(400);
  });

  it('detectQualityPreset:注入 GPU 串判定;空串降 mid', async () => {
    const { detectQualityPreset } = await import('../../src/core/QualityTier');
    const hi = await detectQualityPreset({ search: '', adapterString: 'NVIDIA GeForce RTX 4090' });
    expect(hi.tier).toBe('high');
    const mid = await detectQualityPreset({ search: '', adapterString: '' });
    expect(mid.tier).toBe('mid');
  });
});

/**
 * W8：QualityPreset.weather 映射与 ?weather= URL 覆盖（core 不 import effect、effect 不 import core → 两侧同名
 * 字面量联合，下面用编译期双向赋值 + 运行时键集对账防漂移）。
 * 六属性：状态 = 三档 weather 值与 QUALITY_PRESETS；转移 = 无（纯函数）；前置条件 = weatherQualityFromUrl 只认四值小写；
 * 后置条件 = 非法 / 缺省回 null（调用方回落 ?q= 或 'high'）；不变量 = WeatherQualityName ≡ WeatherQuality；活性 = 纯函数恒返回。
 */
describe('QualityTier · W8 天气质量档映射与 ?weather= 解析', () => {
  it('【状态】三档预设的 weather 映射：high→high、mid→medium、low→low（off 不自动映射）；类型字段齐全', () => {
    expect(QUALITY_PRESETS.high.weather).toBe('high');
    expect(QUALITY_PRESETS.mid.weather).toBe('medium');
    expect(QUALITY_PRESETS.low.weather).toBe('low');
    const p: QualityPreset = QUALITY_PRESETS.mid;
    expect(p.tier).toBe('mid');
    expect(p.weather).toBe('medium');
    // detectQualityPreset 逻辑不变：?q= 选出的预设自然带 weather 映射
    expect(Object.values(QUALITY_PRESETS).map((r) => r.weather).sort()).toEqual(['high', 'low', 'medium']);
  });

  it('【前置条件 / 后置条件】weatherQualityFromUrl：?weather=off|low|medium|high 四值通过（含多参数）；非法 / 缺省 / 大小写不符 / 空串 → null', () => {
    expect(weatherQualityFromUrl('?weather=off')).toBe('off');
    expect(weatherQualityFromUrl('?weather=low')).toBe('low');
    expect(weatherQualityFromUrl('?weather=medium')).toBe('medium');
    expect(weatherQualityFromUrl('?weather=high')).toBe('high');
    expect(weatherQualityFromUrl('?foo=1&weather=medium&bar=2')).toBe('medium');
    for (const s of ['', '?foo=1', '?weather=ultra', '?weather=LOW', '?weather=', '?weather=mid', '?q=low']) {
      expect(weatherQualityFromUrl(s), JSON.stringify(s)).toBeNull();
    }
    // 与 ?q= 相互独立：两参数并存各解各的
    expect(weatherQualityFromUrl('?q=low&weather=high')).toBe('high');
    expect(qualityFromUrl('?q=low&weather=high')).toBe('low');
  });

  it('【不变量】core 的 WeatherQualityName 与 effect 的 WeatherQuality 是同一字面量联合（编译期双向赋值 + 运行时键集一致）', () => {
    const name: WeatherQualityName = 'medium';
    const toEffect: WeatherQuality = name;      // core → effect 编译期可赋值
    const back: WeatherQualityName = toEffect;  // effect → core 编译期可赋值
    expect(back).toBe('medium');
    const tier: QualityTierName = 'low';
    expect(tier).toBe('low');
    const names: WeatherQualityName[] = ['off', 'low', 'medium', 'high'];
    expect(Object.keys(WEATHER_QUALITY_PRESETS).sort()).toEqual([...names].sort());
    for (const n of names) expect(WEATHER_QUALITY_PRESETS[n].tier).toBe(n);
  });
});
