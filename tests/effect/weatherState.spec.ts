/**
 * weatherState.spec.ts —— 统一天气状态的纯逻辑（W1；不碰 GPU、不联网）。
 *
 * 六属性在本文件的落点：
 *  - 状态（state）     ：预设表每个字段都在合法值域内；`sanitizeWeatherState` 的输出恒为合法状态；
 *  - 转移（transition）：`lerpWeatherState` 端点 / 中点 / 越界 t 的结果；风向走最短弧；预设名在 t = 0.5 切换；
 *  - 前置条件（pre）   ：非有限 t、非法 preset、NaN 字段、越界角度 / 负强度 → 都有确定回退（不抛、不产生 NaN）；
 *  - 后置条件（post）  ：插值结果每个数值字段落在两端点之间；净化后 0..1 字段 ≤ 1、风向 ∈ [0, 360)、无 NaN；
 *  - 不变量（invariant）：`lerp(a, a, t) ≡ a`；预设表「越恶劣越暗、能见度越低、云底越黑」单调；预设对象冻结；
 *  - 活性（liveness）  ：t 从 0 连续走到 1 时结果连续收敛到 b（每一步变化有界，终点逐位等于 b）。
 */
import { describe, expect, it } from 'vitest';
import {
  WEATHER_PRESET_NAMES,
  WEATHER_PRESETS,
  cloneWeatherState,
  isWeatherPresetName,
  lerpWeatherState,
  sanitizeWeatherState,
  type CloudType,
  type WeatherPresetName,
  type WeatherState,
} from '../../src/effect/WeatherState';

/** 由晴到恶劣的雨线（单调性口径）。 */
const WET_SEVERITY: readonly WeatherPresetName[] = ['clear', 'partlyCloudy', 'overcast', 'drizzle', 'rain', 'heavyRain', 'thunderstorm'];
const UNIT_FIELDS: readonly (keyof WeatherState)[] = [
  'cloudCover', 'cloudDarkness', 'rainIntensity', 'snowIntensity', 'wetness', 'snowCover',
];
const NUMERIC_FIELDS: readonly (keyof WeatherState)[] = [
  ...UNIT_FIELDS, 'windDirDeg', 'windSpeedMs', 'gustMs', 'visibilityM', 'lightningPerMin',
  'sunScale', 'ambientScale', 'exposureScale',
];
const NUMERIC_KEYS = NUMERIC_FIELDS as readonly string[];

/** 状态合法性断言（后置条件 / 不变量共用）。 */
function expectLegalState(s: WeatherState, what: string): void {
  expect(isWeatherPresetName(s.preset), `${what}: preset 非法`).toBe(true);
  for (const key of NUMERIC_KEYS) {
    const v = (s as unknown as Record<string, number>)[key];
    expect(Number.isFinite(v), `${what}: ${key} 非有限数（${v}）`).toBe(true);
  }
  for (const key of UNIT_FIELDS as readonly string[]) {
    const v = (s as unknown as Record<string, number>)[key];
    expect(v, `${what}: ${key} ∈ [0,1]`).toBeGreaterThanOrEqual(0);
    expect(v, `${what}: ${key} ∈ [0,1]`).toBeLessThanOrEqual(1);
  }
  expect(s.windDirDeg, `${what}: windDirDeg ∈ [0,360)`).toBeGreaterThanOrEqual(0);
  expect(s.windDirDeg, `${what}: windDirDeg ∈ [0,360)`).toBeLessThan(360);
  expect(s.visibilityM, `${what}: visibilityM > 0`).toBeGreaterThan(0);
  expect(s.lightningPerMin, `${what}: lightningPerMin ≥ 0`).toBeGreaterThanOrEqual(0);
  expect(s.windSpeedMs, `${what}: windSpeedMs ≥ 0`).toBeGreaterThanOrEqual(0);
  expect(s.gustMs, `${what}: gustMs ≥ 0`).toBeGreaterThanOrEqual(0);
  expect(s.fogColor, `${what}: fogColor 是三元数组`).toHaveLength(3);
  for (const c of s.fogColor) expect(Number.isFinite(c), `${what}: fogColor 通道有限`).toBe(true);
}

describe('WEATHER_PRESETS 预设表', () => {
  it('【状态】10 个预设齐全、每项字段都在合法值域内、预设名表与键一一对应', () => {
    expect(WEATHER_PRESET_NAMES).toHaveLength(10);
    expect([...WEATHER_PRESET_NAMES].sort()).toEqual(Object.keys(WEATHER_PRESETS).sort());
    for (const name of WEATHER_PRESET_NAMES) {
      expect(WEATHER_PRESETS[name].preset, `${name}.preset`).toBe(name);
      expectLegalState(WEATHER_PRESETS[name], `预设 ${name}`);
    }
    for (let code = 0; code <= 99; code++) expect(isWeatherPresetName(code)).toBe(false); // 非字符串
    expect(isWeatherPresetName('storm')).toBe(false);
    expect(isWeatherPresetName('rain')).toBe(true);
  });

  it('【不变量】雨线越恶劣越暗 / 能见度越低 / 云底越黑（单调）；雨强只出现在雨类预设、雪强只在雪类预设', () => {
    for (let i = 1; i < WET_SEVERITY.length; i++) {
      const prev = WEATHER_PRESETS[WET_SEVERITY[i - 1]], cur = WEATHER_PRESETS[WET_SEVERITY[i]];
      expect(cur.sunScale, `${cur.preset}: sunScale ≤ 前一档`).toBeLessThan(prev.sunScale);
      expect(cur.ambientScale, `${cur.preset}: ambientScale ≤ 前一档`).toBeLessThanOrEqual(prev.ambientScale);
      // 曝光倍率单调不增即可：晴与多云同为 1.0（都按基准曝光，只有起雾 / 变暗才收曝光）
      expect(cur.exposureScale, `${cur.preset}: exposureScale ≤ 前一档`).toBeLessThanOrEqual(prev.exposureScale);
      expect(cur.visibilityM, `${cur.preset}: visibilityM ≤ 前一档`).toBeLessThan(prev.visibilityM);
      expect(cur.cloudDarkness, `${cur.preset}: cloudDarkness ≥ 前一档`).toBeGreaterThan(prev.cloudDarkness);
      expect(cur.cloudCover, `${cur.preset}: cloudCover ≥ 前一档`).toBeGreaterThanOrEqual(prev.cloudCover);
    }
    for (const name of WEATHER_PRESET_NAMES) {
      const p = WEATHER_PRESETS[name];
      const rainy = ['drizzle', 'rain', 'heavyRain', 'thunderstorm'].includes(name);
      const snowy = ['snow', 'blizzard'].includes(name);
      expect(p.rainIntensity > 0, `${name}: 是否有雨`).toBe(rainy);
      expect(p.snowIntensity > 0, `${name}: 是否有雪`).toBe(snowy);
      expect(p.lightningPerMin > 0, `${name}: 是否有闪电`).toBe(name === 'thunderstorm' || name === 'heavyRain');
      expect(p.wetness, `${name}: 有雨必有湿度`).toBeGreaterThanOrEqual(p.rainIntensity > 0 ? 0.5 : 0);
      expect(p.snowCover, `${name}: 有雪必有积雪`).toBeGreaterThanOrEqual(p.snowIntensity > 0 ? 0.6 : 0);
    }
    // 任务书表值抽查（防止被悄悄改掉）
    expect(WEATHER_PRESETS.clear.sunScale).toBe(1);
    expect(WEATHER_PRESETS.thunderstorm.lightningPerMin).toBe(12);
    expect(WEATHER_PRESETS.blizzard.visibilityM).toBe(600);
    expect(WEATHER_PRESETS.fog.visibilityM).toBe(300);
    expect(WEATHER_PRESETS.thunderstorm.fogColor).toEqual([0.36, 0.38, 0.44]);
    expect(WEATHER_PRESETS.snow.fogColor).toEqual([0.80, 0.83, 0.88]);
    expect(WEATHER_PRESETS.fog.fogColor).toEqual([0.74, 0.77, 0.80]);
  });

  it('【不变量】预设对象及其雾色数组是冻结的；cloneWeatherState 返回可改的独立副本', () => {
    expect(Object.isFrozen(WEATHER_PRESETS.rain)).toBe(true);
    expect(Object.isFrozen(WEATHER_PRESETS.rain.fogColor)).toBe(true);
    const copy = cloneWeatherState(WEATHER_PRESETS.rain);
    expect(copy).toEqual(WEATHER_PRESETS.rain);
    expect(copy).not.toBe(WEATHER_PRESETS.rain);
    copy.fogColor[0] = 9;
    expect(WEATHER_PRESETS.rain.fogColor[0]).toBe(0.48);
  });
});

describe('lerpWeatherState（两态插值）', () => {
  const a = WEATHER_PRESETS.clear;
  const b = WEATHER_PRESETS.thunderstorm;

  it('【转移·端点】t ≤ 0 返回 a 的深拷贝、t ≥ 1 返回 b 的深拷贝（逐位相等）；t 越界钳制；NaN 的 t 按 0', () => {
    for (const t of [0, -0.0001, -5, Number.NaN, -Infinity]) {
      expect(lerpWeatherState(a, b, t)).toEqual(a);
    }
    for (const t of [1, 1.0001, 50, Infinity]) {
      expect(lerpWeatherState(a, b, t)).toEqual(b);
    }
    const l = lerpWeatherState(a, b, 0), r = lerpWeatherState(a, b, 1);
    expect(l).not.toBe(a);
    expect(l.fogColor).not.toBe(a.fogColor);
    expect(r).not.toBe(b);
    expect(r.fogColor).not.toBe(b.fogColor);
  });

  it('【转移·中点】t = 0.5：标量取算术中点、雾色逐通道中点、preset 在 t < 0.5 取 a / 否则取 b', () => {
    const m = lerpWeatherState(a, b, 0.5);
    for (const key of ['cloudCover', 'cloudDarkness', 'rainIntensity', 'windSpeedMs', 'gustMs', 'visibilityM',
      'lightningPerMin', 'wetness', 'snowCover', 'sunScale', 'ambientScale', 'exposureScale'] as const) {
      expect(m[key], `m.${key}`).toBeCloseTo((a[key] + b[key]) / 2, 12);
    }
    for (let ch = 0; ch < 3; ch++) expect(m.fogColor[ch], `m.fogColor[${ch}]`).toBeCloseTo((a.fogColor[ch] + b.fogColor[ch]) / 2, 12);
    expect(m.preset).toBe('thunderstorm');
    expect(lerpWeatherState(a, b, 0.4999).preset).toBe('clear');
    expect(lerpWeatherState(a, b, 0.5).preset).toBe('thunderstorm');
  });

  it('【转移】风向走最短弧：350° → 10° 经 0°（+20°），10° → 350° 经 0°（−20°），170° → 190° 经 180°', () => {
    const s = (dir: number): WeatherState => ({ ...cloneWeatherState(a), windDirDeg: dir });
    const up = lerpWeatherState(s(350), s(10), 0.5);
    expect(up.windDirDeg === 0 || Math.abs(up.windDirDeg - 360) < 1e-9).toBe(true); // 350 + 10 = 360 ≡ 0
    expect(up.windDirDeg).toBeLessThan(360);
    const down = lerpWeatherState(s(10), s(350), 0.5);
    expect(down.windDirDeg).toBeCloseTo(0, 9);
    expect(lerpWeatherState(s(170), s(190), 0.5).windDirDeg).toBeCloseTo(180, 9);
    // 最短弧一路上每一步都不经过 180°（不绕远路）
    for (let k = 0; k <= 1; k += 0.1) {
      const d = lerpWeatherState(s(350), s(10), k).windDirDeg;
      expect(d >= 350 - 1e-9 || d <= 10 + 1e-9).toBe(true);
    }
  });

  it('【后置条件 / 不变量】任意 t 的结果合法且每个数值字段落在两端点之间；lerp(a, a, t) ≡ a；不改入参', () => {
    const before = JSON.stringify([a, b]);
    for (let k = 0; k <= 1.0001; k += 0.05) {
      const m = lerpWeatherState(a, b, k);
      expectLegalState(m, `lerp t=${k}`);
      for (const key of ['cloudCover', 'visibilityM', 'sunScale', 'ambientScale', 'exposureScale', 'rainIntensity'] as const) {
        const lo = Math.min(a[key], b[key]), hi = Math.max(a[key], b[key]);
        expect(m[key], `lerp t=${k}: ${key} ∈ [${lo},${hi}]`).toBeGreaterThanOrEqual(lo);
        expect(m[key], `lerp t=${k}: ${key} ∈ [${lo},${hi}]`).toBeLessThanOrEqual(hi);
      }
      expect(m.preset === a.preset || m.preset === b.preset).toBe(true);
    }
    expect(JSON.stringify([a, b])).toBe(before);
    for (const k of [0, 0.3, 0.5, 0.9, 1]) expect(lerpWeatherState(b, b, k)).toEqual(b);
  });

  it('【活性】t 连续走到 1 时结果收敛到 b：每步变化有界，终点逐位等于 b', () => {
    let prev = lerpWeatherState(a, b, 0);
    for (let i = 1; i <= 800; i++) {
      const cur = lerpWeatherState(a, b, i / 800);
      for (const key of NUMERIC_KEYS) {
        const d = Math.abs((cur as unknown as Record<string, number>)[key] - (prev as unknown as Record<string, number>)[key]);
        // 每步变化 ≤ 总变化量 / 步数（双精度舍入余量 1e-9 相对值）
        const bound = Math.abs((b as unknown as Record<string, number>)[key] - (a as unknown as Record<string, number>)[key]) / 800;
        expect(d, `${key} 第 ${i} 步跳变`).toBeLessThanOrEqual(bound * (1 + 1e-9) + 1e-9);
      }
      prev = cur;
    }
    expect(prev).toEqual(b);
  });
});

describe('sanitizeWeatherState（净化）', () => {
  it('【前置条件】缺省 / null / 非对象 → 回 clear 预设的独立副本', () => {
    for (const input of [undefined, null, 42, 'rain'] as const) {
      const s = sanitizeWeatherState(input as unknown as Partial<WeatherState>);
      expect(s).toEqual(WEATHER_PRESETS.clear);
      expect(s).not.toBe(WEATHER_PRESETS.clear);
      expect(s.fogColor).not.toBe(WEATHER_PRESETS.clear.fogColor);
    }
    expect(sanitizeWeatherState({})).toEqual(WEATHER_PRESETS.clear);
  });

  it('【前置条件】非有限数（NaN / ±Infinity）回预设值；未知 preset 回 clear', () => {
    const s = sanitizeWeatherState({
      preset: 'tornado' as WeatherPresetName, cloudCover: Number.NaN, rainIntensity: Infinity,
      windSpeedMs: -Infinity, visibilityM: Number.NaN, fogColor: [Number.NaN, 0.5, 0.5],
      windDirDeg: Number.NaN, exposureScale: undefined as unknown as number,
    });
    expect(s.preset).toBe('clear');
    for (const key of ['cloudCover', 'rainIntensity', 'windSpeedMs', 'visibilityM', 'windDirDeg', 'exposureScale'] as const) {
      expect(s[key], `s.${key}`).toBe(WEATHER_PRESETS.clear[key]);
    }
    expect(s.fogColor).toEqual(WEATHER_PRESETS.clear.fogColor);
    expectLegalState(s, 'sanitize 非有限数');
  });

  it('【转移】越界钳制：比值类钳 [0,1]、负值钳 0、倍率钳上界、风向归一到 [0,360)', () => {
    const s = sanitizeWeatherState({
      cloudCover: 7, cloudDarkness: -3, rainIntensity: 1.2, snowIntensity: -0.5, wetness: 99, snowCover: -1,
      sunScale: 1000, ambientScale: -1, exposureScale: 0, windSpeedMs: 1e6, gustMs: -5,
      visibilityM: 0, lightningPerMin: -2, windDirDeg: 370, fogColor: [2, -1, 0.5],
    });
    expectLegalState(s, 'sanitize 越界');
    expect(s.cloudCover).toBe(1);
    expect(s.cloudDarkness).toBe(0);
    expect(s.rainIntensity).toBe(1);
    expect(s.snowIntensity).toBe(0);
    expect(s.wetness).toBe(1);
    expect(s.snowCover).toBe(0);
    expect(s.sunScale).toBe(4);
    expect(s.ambientScale).toBe(0);
    expect(s.exposureScale).toBeGreaterThan(0);
    expect(s.exposureScale).toBeLessThanOrEqual(0.05 + 1e-12);
    expect(s.windSpeedMs).toBe(120);
    expect(s.gustMs).toBe(0);
    expect(s.visibilityM).toBe(10);
    expect(s.lightningPerMin).toBe(0);
    expect(s.windDirDeg).toBe(10);
    expect(s.fogColor).toEqual([1, 0, 0.5]);
    expect(sanitizeWeatherState({ windDirDeg: -90 }).windDirDeg).toBe(270);
    expect(sanitizeWeatherState({ windDirDeg: 360 }).windDirDeg).toBe(0);
    // 合法值原样保留；已知 preset 保留；其它字段按文档取 clear 的值（不是该 preset 的值）
    const keep = sanitizeWeatherState({ preset: 'rain', rainIntensity: 0.33, fogColor: [0.1, 0.2, 0.3] });
    expect(keep.preset).toBe('rain');
    expect(keep.rainIntensity).toBe(0.33);
    expect(keep.fogColor).toEqual([0.1, 0.2, 0.3]);
    expect(keep.visibilityM).toBe(WEATHER_PRESETS.clear.visibilityM);
    expect(keep.sunScale).toBe(1);
  });
});

/**
 * W2：WeatherState 新增必填离散字段 `cloudType`（体积云云型）。
 * 六属性落点：状态 = 10 预设各自的云型；转移 = lerp 在 t < 0.5 / ≥ 0.5 离散取近端、端点逐位等于端点；
 * 前置条件 = sanitize 对缺失 / 非法值的回退（→ 'cumulus'）与合法值保留；后置条件 = clone 逐位保留；
 * 不变量 = 任意路径产出恒为三种合法云型之一、lerp(a, a, t) 云型恒等于 a；活性 = 过渡跨过 0.5 时云型恰好一次切换并停在终点。
 */
describe('WeatherState.cloudType（W2 云型）', () => {
  const CLOUD_TYPES: readonly CloudType[] = ['cumulus', 'stratus', 'cumulonimbus'];
  const EXPECTED: Readonly<Record<WeatherPresetName, CloudType>> = {
    clear: 'cumulus', partlyCloudy: 'cumulus',
    overcast: 'stratus', drizzle: 'stratus', rain: 'stratus', heavyRain: 'stratus', fog: 'stratus', snow: 'stratus', blizzard: 'stratus',
    thunderstorm: 'cumulonimbus',
  };

  it('【状态】10 个预设的云型：晴 / 多云积云，阴 / 毛毛雨 / 雨 / 暴雨 / 雾 / 雪 / 暴雪层云，雷暴积雨云', () => {
    expect(Object.keys(EXPECTED).sort()).toEqual([...WEATHER_PRESET_NAMES].sort());
    for (const name of WEATHER_PRESET_NAMES) {
      expect(WEATHER_PRESETS[name].cloudType, `${name}.cloudType`).toBe(EXPECTED[name]);
      expect(CLOUD_TYPES).toContain(WEATHER_PRESETS[name].cloudType);
    }
    // 预设对象（含新字段）仍是冻结的
    expect(Object.isFrozen(WEATHER_PRESETS.thunderstorm)).toBe(true);
    expect(() => { (WEATHER_PRESETS.clear as { cloudType: CloudType }).cloudType = 'stratus'; }).toThrow();
    expect(WEATHER_PRESETS.clear.cloudType).toBe('cumulus');
  });

  it('【转移】lerp 离散取近端：t = 0.49 取 a、t = 0.5 取 b；端点逐位等于端点；标量照常线性插值', () => {
    const a = WEATHER_PRESETS.clear;          // cumulus
    const b = WEATHER_PRESETS.thunderstorm;   // cumulonimbus
    const c = WEATHER_PRESETS.partlyCloudy;   // cumulus
    const d = WEATHER_PRESETS.overcast;       // stratus
    expect(lerpWeatherState(a, b, 0.49).cloudType).toBe('cumulus');
    expect(lerpWeatherState(a, b, 0.4999).cloudType).toBe('cumulus');
    expect(lerpWeatherState(a, b, 0.5).cloudType).toBe('cumulonimbus');
    expect(lerpWeatherState(a, b, 0.5001).cloudType).toBe('cumulonimbus');
    expect(lerpWeatherState(b, a, 0.49).cloudType).toBe('cumulonimbus'); // 方向反过来也是「近端」
    expect(lerpWeatherState(b, a, 0.5).cloudType).toBe('cumulus');
    // cumulus → stratus（没有 cumulonimbus 参与）同样在 0.5 切换
    expect(lerpWeatherState(c, d, 0.49).cloudType).toBe('cumulus');
    expect(lerpWeatherState(c, d, 0.5).cloudType).toBe('stratus');
    // 端点：逐位等于端点（===），且不受浮点舍入影响
    for (const [x, y] of [[a, b], [b, a], [c, d], [d, c], [b, d], [a, a]] as const) {
      expect(Object.is(lerpWeatherState(x, y, 0).cloudType, x.cloudType)).toBe(true);
      expect(Object.is(lerpWeatherState(x, y, 1).cloudType, y.cloudType)).toBe(true);
      expect(Object.is(lerpWeatherState(x, y, -3).cloudType, x.cloudType)).toBe(true);
      expect(Object.is(lerpWeatherState(x, y, 7).cloudType, y.cloudType)).toBe(true);
    }
    // 离散云型不参与数值插值：半程的 cloudCover 仍是两端中点，但 cloudType 不是第三种
    expect(lerpWeatherState(a, b, 0.5).cloudCover).toBeCloseTo((a.cloudCover + b.cloudCover) / 2, 12);
  });

  it('【前置条件】sanitize：缺失 / 非法 cloudType → cumulus；合法值保留（与 preset 无关）；不改入参', () => {
    expect(sanitizeWeatherState().cloudType).toBe('cumulus');
    expect(sanitizeWeatherState(null).cloudType).toBe('cumulus');
    expect(sanitizeWeatherState({}).cloudType).toBe('cumulus');
    expect(sanitizeWeatherState({ preset: 'thunderstorm' }).cloudType).toBe('cumulus'); // 省略 cloudType → clear 底值
    for (const bad of ['nimbus', 'CUMULUS', '', 'cirrus', 1, true, null, undefined, {}, []]) {
      const s = sanitizeWeatherState({ cloudType: bad as unknown as CloudType });
      expect(s.cloudType, `非法值 ${String(bad)}`).toBe('cumulus');
      expect(CLOUD_TYPES).toContain(s.cloudType);
    }
    for (const t of CLOUD_TYPES) {
      expect(sanitizeWeatherState({ cloudType: t }).cloudType, `合法值 ${t}`).toBe(t);
      expect(sanitizeWeatherState({ preset: 'rain', cloudType: t }).cloudType, `rain + ${t}`).toBe(t);
    }
    // 合法值原样保留（含雾色 / 数值字段照旧钳制）
    const keep = sanitizeWeatherState({ preset: 'thunderstorm', cloudType: 'cumulonimbus', cloudCover: 0.5 });
    expect(keep.cloudType).toBe('cumulonimbus');
    expect(keep.preset).toBe('thunderstorm');
    expect(keep.cloudCover).toBe(0.5);
    const input = { cloudType: 'stratus' as CloudType };
    const snap = JSON.stringify(input);
    sanitizeWeatherState(input);
    expect(JSON.stringify(input)).toBe(snap);
  });

  it('【后置条件 / 不变量 / 活性】clone 保留云型且为独立副本；全预设两两 lerp 的云型恒为合法值并在跨过 0.5 时恰好切换一次', () => {
    for (const name of WEATHER_PRESET_NAMES) {
      const p = WEATHER_PRESETS[name];
      const c = cloneWeatherState(p);
      expect(c.cloudType, `${name} clone`).toBe(p.cloudType);
      expect(c).toEqual(p);
      expect(c).not.toBe(p);
      const other: CloudType = EXPECTED[name] === 'stratus' ? 'cumulus' : 'stratus';
      (c as { cloudType: CloudType }).cloudType = other;
      expect(p.cloudType, `${name} 预设未被 clone 改动`).toBe(EXPECTED[name]);
    }
    for (const an of WEATHER_PRESET_NAMES) {
      for (const bn of WEATHER_PRESET_NAMES) {
        const a = WEATHER_PRESETS[an], b = WEATHER_PRESETS[bn];
        let switches = 0, prev = lerpWeatherState(a, b, 0).cloudType;
        expect(prev).toBe(a.cloudType);
        for (let i = 1; i <= 100; i++) {
          const cur = lerpWeatherState(a, b, i / 100);
          expect(CLOUD_TYPES, `${an}→${bn} @${i}%`).toContain(cur.cloudType);
          if (cur.cloudType !== prev) {
            expect(i, `${an}→${bn} 切换点必在 t = 0.5`).toBe(50);
            expect(prev).toBe(a.cloudType);
            expect(cur.cloudType).toBe(b.cloudType);
            switches++;
            prev = cur.cloudType;
          }
        }
        expect(prev, `${an}→${bn} 终点云型`).toBe(b.cloudType);
        expect(switches, `${an}→${bn} 云型切换次数`).toBe(a.cloudType === b.cloudType ? 0 : 1);
      }
    }
  });
});
