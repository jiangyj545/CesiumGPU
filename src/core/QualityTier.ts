/**
 * QualityTier – 质量自动档(Saltline 技巧 7,源 :4180 的 5 档 presets+
 * WEBGL_debug_renderer_info 选档思路,WebGPU 版)。
 *
 * 三档预设 {high, mid, low},字段锚定仓库现状基线(96 页 segments 256 /
 * BoatReflection 默认 512 / WindParticles 默认 1200):
 *   high = 现状基线;dprCap 2 / ocean 256 / 反射 RT 512 / 粒子 1200
 *   mid  = ×0.69 缩档;dprCap 1.5 / ocean 176 / 反射 RT 384 / 粒子 800
 *   low  = ×0.38 缩档;dprCap 1 / ocean 96 / 反射 RT 256 / 粒子 400
 *
 * 档位判定(adapter.info 串匹配,low 关键词优先——软件光栅器必须先排除):
 *   low:  swiftshader / llvmpipe / basic render / cpu / uhd / iris(核显)
 *   high: rtx / radeon rx / arc / apple m(芯片)
 *   缺省 mid。?q=low|mid|high 强制覆盖;adapter.info 缺失 → mid。
 */

export type QualityTierName = 'high' | 'mid' | 'low';

/** 档位预设(绝对值,基线=96 页现状)。 */
export interface QualityPreset {
  tier: QualityTierName;
  /** devicePixelRatio 上限(Viewer._resizeCanvas 消费)。 */
  dprCap: number;
  /** OceanFFTWater segments。 */
  oceanSegments: number;
  /** BoatReflection size。 */
  reflectionRtSize: number;
  /** WindParticles 粒子数。 */
  particleCount: number;
}

/** 三档预设表(只读语义,调用方不得改写)。 */
export const QUALITY_PRESETS: Readonly<Record<QualityTierName, QualityPreset>> = {
  high: { tier: 'high', dprCap: 2, oceanSegments: 256, reflectionRtSize: 512, particleCount: 1200 },
  mid: { tier: 'mid', dprCap: 1.5, oceanSegments: 176, reflectionRtSize: 384, particleCount: 800 },
  low: { tier: 'low', dprCap: 1, oceanSegments: 96, reflectionRtSize: 256, particleCount: 400 },
};

/** low 关键词(优先匹配;软件光栅器/核显必降档)。 */
const LOW_KEYWORDS = ['swiftshader', 'llvmpipe', 'basic render', 'cpu', 'uhd', 'iris'];

/** high 关键词。 */
const HIGH_KEYWORDS = ['rtx', 'radeon rx', 'arc', 'apple m'];

/**
 * GPU 信息串 → 档位(纯函数)。low 关键词优先——
 * SwiftShader/llvmpipe 这类软件光栅器可能同时含「RTX」字样吗?不会,
 * 但「Intel(R) UHD」里没有 high 词;顺序即语义:先排低后定高。
 */
export function tierFromAdapterInfo(info: string): QualityTierName {
  const s = info.toLowerCase();
  for (const k of LOW_KEYWORDS) {
    if (s.includes(k)) return 'low';
    }
  for (const k of HIGH_KEYWORDS) {
    if (s.includes(k)) return 'high';
  }
  return 'mid';
}

/**
 * ?q= URL 覆盖解析(纯函数)。
 * @returns 合法档名或 null(无参数/非法值保持自动判定)。
 */
export function qualityFromUrl(search: string): QualityTierName | null {
  if (typeof URLSearchParams === 'undefined') return null;
  const q = new URLSearchParams(search || '').get('q');
  if (q === 'low' || q === 'mid' || q === 'high') return q;
  return null;
}

/**
 * 运行时检测(requestAdapter → adapter.info → 串匹配;?q= 强制覆盖;
 * 无 navigator.gpu 或无 adapter → mid)。adapterString 注入缝供测试。
 */
export async function detectQualityPreset(
  opts?: { adapterString?: string; search?: string },
): Promise<QualityPreset> {
  const search = opts?.search ?? (typeof location !== 'undefined' ? location.search : '');
  const override = qualityFromUrl(search);
  if (override) return QUALITY_PRESETS[override];
  let info = opts?.adapterString ?? '';
  if (info === '' && typeof navigator !== 'undefined' && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      const ai = adapter?.info;
      if (ai) {
        info = [ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(' ');
      }
    } catch (err) {
      console.error('QualityTier: requestAdapter 失败,降档 mid', err);
    }
  }
  if (!info) return QUALITY_PRESETS.mid;
  const tier = tierFromAdapterInfo(info);
  return QUALITY_PRESETS[tier];
}
