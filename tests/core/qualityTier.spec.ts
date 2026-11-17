import { describe, expect, it } from 'vitest';
import {
  tierFromAdapterInfo,
  qualityFromUrl,
  QUALITY_PRESETS,
} from '../../src/core/QualityTier';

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
