/**
 * realtimeWeather.spec.ts —— 实时天气数据接入的纯逻辑（W9；不联网、不建 GPU）。
 *
 * 六属性在本文件的落点：
 *  - 状态（state）     ：三个 normalize* 用本机实测夹具（2026-12-24 探针响应）归一化出统一口径的字段；
 *  - 转移（transition）：降级链 —— 主源 500 / 超时 / 坏 JSON → 下一源；全部失败抛错并列出各源原因；
 *  - 前置条件（pre）   ：非法经纬度 / 无 fetch / 缺 current / 字段全空 → 明确失败（抛错），不产出半成品观测；
 *  - 后置条件（post）  ：归一化结果数值有限、单位正确（风速 m/s、云量 0..1、能见度米）；观测→状态的结果无 NaN；
 *  - 不变量（invariant）：WMO 0–99 每个码（含 null）都落到确定预设（未列出的 → overcast）；映射不改入参；
 *  - 活性（liveness）  ：只要链里有一个源可用，`fetchRealtimeWeather` 最终必返回（不会挂死在坏源上）。
 */
import { describe, expect, it, vi } from 'vitest';
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）
import { readFileSync } from 'node:fs';
import {
  WeatherCache,
  WEATHER_ATTRIBUTION,
  WEATHER_CACHE_GRID_DEG,
  WEATHER_CACHE_TTL_MS,
  WEATHER_PROVIDER_ORDER,
  buildWeatherUrl,
  cloudTypeFromObservation,
  describeWeather,
  fetchRealtimeWeather,
  normalizeMetNo,
  normalizeOpenMeteo,
  normalizeWttr,
  weatherStateFromObservation,
  wmoFromMetNoSymbol,
  wmoFromWwo,
  type FetchRealtimeWeatherOptions,
  type WeatherObservation,
  type WeatherObservationFields,
  type WeatherPresetName,
} from '../../src/dataSource/RealtimeWeather';
import { WEATHER_PRESET_NAMES, type CloudType, type WeatherState } from '../../src/effect/WeatherState';

/** 读同目录夹具（离线；探针响应原样复制自 .omc/research/weather-ue-gap-2026-12-24/probe-*）。 */
function fixture(name: string): unknown {
  return JSON.parse(readFileSync(new URL(`./fixtures/realtimeWeather/${name}`, import.meta.url), 'utf8')) as unknown;
}
/** 深拷贝（测试里改单位 / 改字段不污染下一次读取）。 */
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;
const ok = (json: unknown): Response => ({ ok: true, status: 200, json: async () => json } as unknown as Response);
const bad = (status: number): Response => ({ ok: false, status, json: async () => ({}) } as unknown as Response);

/** 一条最小合法观测（各用例按需覆盖字段）。 */
function obs(overrides: Partial<WeatherObservation> = {}): WeatherObservation {
  return {
    provider: 'open-meteo', fetchedAt: 0, observedAt: null, latitude: 27.7, longitude: 117.66,
    wmoCode: null, cloudCover: null, precipitationMmH: null, snowfallCmH: null,
    windSpeedMs: null, windDirDeg: null, visibilityM: null, temperatureC: null, isDay: null,
    attribution: '', ...overrides,
  };
}

/** 断言归一化结果里所有非空数值有限（后置条件）。 */
function expectFiniteFields(f: WeatherObservationFields): void {
  for (const [k, v] of Object.entries(f)) {
    if (typeof v === 'number') expect(Number.isFinite(v), `${k} 有限（${v}）`).toBe(true);
  }
}

describe('normalizeOpenMeteo（主源）', () => {
  it('【状态】实测夹具：单位按 current_units 换算（风速 km/h → m/s）、云量 % → 0..1、WMO 码 / 能见度 / 昼夜', () => {
    const f = normalizeOpenMeteo(fixture('openmeteo.json'));
    expect(f.wmoCode).toBe(3);
    expect(f.cloudCover).toBe(1);
    expect(f.precipitationMmH).toBe(0);
    expect(f.snowfallCmH).toBe(0);
    expect(f.windSpeedMs).toBeCloseTo(7 / 3.6, 12);
    expect(f.windDirDeg).toBe(190);
    expect(f.visibilityM).toBe(8020);
    expect(f.temperatureC).toBeCloseTo(10.2, 12);
    expect(f.isDay).toBe(true);
    expect(f.observedAt).toBe(Date.parse('2026-12-24T03:45:00Z')); // 无时区 → 按 UTC
    expect(f.latitude).toBeCloseTo(27.732864, 9);
    expect(f.longitude).toBeCloseTo(117.70786, 9);
    expectFiniteFields(f);
  });

  it('【转移】单位随响应变：wind_speed_unit=ms → 原值；mph / kn 换算；数字字符串也接受', () => {
    const ms = clone(fixture('openmeteo.json')) as { current_units: Record<string, string> };
    ms.current_units.wind_speed_10m = 'm/s';
    expect(normalizeOpenMeteo(ms).windSpeedMs).toBe(7);
    const mph = clone(fixture('openmeteo.json')) as { current_units: Record<string, string> };
    mph.current_units.wind_speed_10m = 'mph';
    expect(normalizeOpenMeteo(mph).windSpeedMs).toBeCloseTo(7 * 0.44704, 12);
    const str = clone(fixture('openmeteo.json')) as { current: Record<string, unknown>; current_units?: unknown };
    delete str.current_units;
    str.current.wind_speed_10m = '36';
    str.current.is_day = '0';
    str.current.wind_direction_10m = '370';
    const f = normalizeOpenMeteo(str);
    expect(f.windSpeedMs).toBeCloseTo(10, 12); // 缺单位按 Open-Meteo 缺省 km/h
    expect(f.isDay).toBe(false);
    expect(f.windDirDeg).toBe(10);
    // 无 utc_offset_seconds 时 time 仍按 UTC 解析
    expect(f.observedAt).toBe(Date.parse('2026-12-24T03:45:00Z'));
  });

  it('【前置条件】缺 current / current 业务字段全空 → 抛错（交给降级链换源），不产出半成品', () => {
    expect(() => normalizeOpenMeteo({ latitude: 1, longitude: 2 })).toThrow(/缺少 current/);
    expect(() => normalizeOpenMeteo(null)).toThrow(/缺少 current/);
    expect(() => normalizeOpenMeteo({ current: { time: '2026-12-24T03:45' } })).toThrow(/全空/);
    expect(() => normalizeOpenMeteo({ current: { weather_code: 'abc', temperature_2m: 'x' } })).toThrow(/全空/);
  });
});

describe('normalizeMetNo（备源）与 wttr.in（兜底）', () => {
  it('【状态】MET Norway 夹具：取第一条 time >= now 的条目；symbol_code → WMO；风速 m/s、来向角', () => {
    const at0330 = Date.parse('2026-12-24T03:30:00Z');
    const f = normalizeMetNo(fixture('metno.json'), at0330);
    expect(f.observedAt).toBe(Date.parse('2026-12-24T04:00:00Z'));
    expect(f.wmoCode).toBe(3); // cloudy
    expect(f.cloudCover).toBe(1);
    expect(f.windSpeedMs).toBe(1.7);
    expect(f.windDirDeg).toBeCloseTo(194.1, 12);
    expect(f.temperatureC).toBe(8.7);
    expect(f.precipitationMmH).toBe(0);
    expect(f.visibilityM).toBeNull();
    expect(f.snowfallCmH).toBeNull();
    expect(f.isDay).toBeNull();
    expectFiniteFields(f);
    // now 早于首条 → 取首条（fog）；now 晚于全部（夹具最后一条是 2027-01-02T12:00Z）→ 取最后一条
    expect(normalizeMetNo(fixture('metno.json'), Date.parse('2026-12-24T02:00:00Z')).wmoCode).toBe(45);
    const last = normalizeMetNo(fixture('metno.json'), Date.parse('2027-06-01T00:00:00Z'));
    const series = (fixture('metno.json') as { properties: { timeseries: { time: string }[] } }).properties.timeseries;
    expect(last.observedAt).toBe(Date.parse(series[series.length - 1].time));
  });

  it('【状态】wttr.in 夹具：WWO 代码 143（Mist）→ WMO 45、km/h → m/s、visibility km → 米、observedAt = null', () => {
    const f = normalizeWttr(fixture('wttr.json'));
    expect(f.wmoCode).toBe(45);
    expect(f.cloudCover).toBeCloseTo(0.96, 12);
    expect(f.windSpeedMs).toBeCloseTo(4 / 3.6, 12);
    expect(f.windDirDeg).toBe(354);
    expect(f.visibilityM).toBe(3000);
    expect(f.temperatureC).toBe(8);
    expect(f.precipitationMmH).toBeCloseTo(0.1, 12);
    expect(f.observedAt).toBeNull();
    expect(f.latitude).toBeCloseTo(27.759, 9);
    expectFiniteFields(f);
    // winddirDegree 缺失时用 16 方位
    const w = clone(fixture('wttr.json')) as { current_condition: Record<string, unknown>[] };
    delete w.current_condition[0].winddirDegree;
    w.current_condition[0].winddir16Point = 'sw';
    expect(normalizeWttr(w).windDirDeg).toBe(225);
    expect(() => normalizeWttr({ current_condition: [] })).toThrow(/current_condition/);
    expect(() => normalizeMetNo({ properties: { timeseries: [] } })).toThrow(/timeseries/);
  });

  it('【不变量】symbol_code / WWO 代码 → WMO 映射（含雷暴、雨夹雪、昼夜后缀；未知 → null）', () => {
    expect(wmoFromMetNoSymbol('clearsky')).toBe(0);
    expect(wmoFromMetNoSymbol('heavyrainandthunder_0_day')).toBe(95);
    expect(wmoFromMetNoSymbol('lightsleet')).toBe(61);
    expect(wmoFromMetNoSymbol('heavysleet_night')).toBe(65);
    expect(wmoFromMetNoSymbol('snow_night')).toBe(73);
    expect(wmoFromMetNoSymbol('snowshowers_day')).toBe(86);
    expect(wmoFromMetNoSymbol('unknown')).toBeNull();
    expect(wmoFromWwo(113)).toBe(0);
    expect(wmoFromWwo(389)).toBe(95);
    expect(wmoFromWwo(395)).toBe(99);
    expect(wmoFromWwo(99999)).toBeNull();
    expect(wmoFromWwo(Number.NaN)).toBeNull();
    expect(describeWeather(66)).toContain('低温');
    expect(describeWeather(null)).toBe('未知天气');
    for (let c = 0; c <= 99; c++) expect(describeWeather(c).length).toBeGreaterThan(0);
  });
});

describe('weatherStateFromObservation（观测 → 统一天气状态）', () => {
  const PRESETS = new Set<string>(WEATHER_PRESET_NAMES);
  const st = (over: Partial<WeatherObservation>) => weatherStateFromObservation(obs(over)) as Partial<WeatherState>;

  it('【不变量】WMO 0–99 每个码（及 null / 非整数）都落到确定预设，结果每个数值有限且在值域内', () => {
    for (let code = 0; code <= 99; code++) {
      const r = st({ wmoCode: code });
      expect(PRESETS.has(r.preset as string), `码 ${code} 的 preset`).toBe(true);
      for (const [k, v] of Object.entries(r)) {
        // W2：cloudType 是离散字符串字段（取值见下），其余非 preset 字段仍须是有限数。
        if (k === 'cloudType') { expect(['cumulus', 'stratus', 'cumulonimbus'], `码 ${code}: cloudType 合法`).toContain(v); continue; }
        if (k !== 'preset') expect(Number.isFinite(v as number), `码 ${code}: ${k} 有限`).toBe(true);
      }
      for (const k of ['rainIntensity', 'snowIntensity', 'lightningPerMin'] as const) {
        expect(Number.isFinite(r[k]), `码 ${code}: ${k}`).toBe(true);
        expect(r[k] as number).toBeGreaterThanOrEqual(0);
        expect(r[k] as number).toBeLessThanOrEqual(k === 'lightningPerMin' ? 120 : 1);
      }
    }
    for (const code of [null, Number.NaN, -1, 123, 3.4]) {
      expect(st({ wmoCode: code as number | null }).preset).toBe('overcast');
    }
  });

  it('【状态】按码的基线（任务书表）+ 未列出的码 → overcast', () => {
    const expectPreset = (code: number, preset: WeatherPresetName): void => expect(st({ wmoCode: code }).preset, `码 ${code}`).toBe(preset);
    expectPreset(0, 'clear'); expectPreset(1, 'partlyCloudy'); expectPreset(2, 'partlyCloudy'); expectPreset(3, 'overcast');
    expectPreset(45, 'fog'); expectPreset(48, 'fog');
    for (const c of [51, 53, 55, 56, 57]) expectPreset(c, 'drizzle');
    expect(st({ wmoCode: 61 }).rainIntensity).toBeCloseTo(0.35, 12);
    expect(st({ wmoCode: 61 }).preset).toBe('rain');
    expect(st({ wmoCode: 63 }).rainIntensity).toBeCloseTo(0.6, 12);
    expect(st({ wmoCode: 65 }).preset).toBe('heavyRain');
    expect(st({ wmoCode: 65 }).rainIntensity).toBeCloseTo(0.9, 12);
    expect(st({ wmoCode: 66 }).preset).toBe('rain'); expect(st({ wmoCode: 67 }).preset).toBe('rain');
    expect(st({ wmoCode: 71 }).snowIntensity).toBeCloseTo(0.35, 12);
    expect(st({ wmoCode: 73 }).snowIntensity).toBeCloseTo(0.6, 12);
    expect(st({ wmoCode: 75 }).snowIntensity).toBeCloseTo(0.9, 12);
    expect(st({ wmoCode: 77 }).preset).toBe('snow');
    expect(st({ wmoCode: 80 }).rainIntensity).toBeCloseTo(0.5, 12);
    expect(st({ wmoCode: 81 }).rainIntensity).toBeCloseTo(0.75, 12);
    expect(st({ wmoCode: 82 }).rainIntensity).toBeCloseTo(1, 12);
    // 阵雨：80 / 81 归中雨预设；82（强阵雨，雨强 1.0 ≥ 0.85）与 65 一样升格为暴雨预设（见 weatherStateFromObservation 头注）
    expect(st({ wmoCode: 80 }).preset).toBe('rain'); expect(st({ wmoCode: 81 }).preset).toBe('rain'); expect(st({ wmoCode: 82 }).preset).toBe('heavyRain');
    expect(st({ wmoCode: 85 }).snowIntensity).toBeCloseTo(0.6, 12);
    expect(st({ wmoCode: 86 }).snowIntensity).toBeCloseTo(0.9, 12);
    for (const c of [95, 96, 99]) {
      const r = st({ wmoCode: c });
      expect(r.preset).toBe('thunderstorm');
      expect(r.lightningPerMin as number).toBeGreaterThanOrEqual(8);
      expect(r.lightningPerMin as number).toBeLessThanOrEqual(16);
    }
    // 未列出的码（如 4、10、20、68、83、97、98）→ overcast，且无雨雪闪电
    for (const c of [4, 10, 20, 68, 69, 83, 84, 87, 88, 90, 97, 98]) {
      const r = st({ wmoCode: c });
      expect(r.preset, `未列出码 ${c}`).toBe('overcast');
      expect(r.rainIntensity).toBe(0); expect(r.snowIntensity).toBe(0); expect(r.lightningPerMin).toBe(0);
    }
  });

  it('【后置条件】实测字段覆盖：云量 / 风速（阵风 0.4×）/ 来向 +180° → 吹向 / 能见度 / 雨强 mm÷8 / 雪强 cm÷4', () => {
    const r = st({
      wmoCode: 63, cloudCover: 0.8, windSpeedMs: 5, windDirDeg: 190, visibilityM: 4000,
      precipitationMmH: 4, snowfallCmH: null, temperatureC: 12,
    });
    expect(r.cloudCover).toBe(0.8);
    expect(r.windSpeedMs).toBe(5);
    expect(r.gustMs).toBeCloseTo(2, 12);
    expect(r.windDirDeg).toBe(10); // 来向 190° → 吹向 10°
    expect(r.visibilityM).toBe(4000);
    expect(r.rainIntensity).toBeCloseTo(0.5, 12); // 4 / 8
    expect(st({ precipitationMmH: 0.1 }).rainIntensity).toBe(0.15); // 下限
    expect(st({ precipitationMmH: 50 }).rainIntensity).toBe(1); // 上限
    expect(st({ wmoCode: 73, snowfallCmH: 2, temperatureC: -3 }).snowIntensity).toBeCloseTo(0.5, 12); // 2 / 4
    expect(st({ wmoCode: 73, snowfallCmH: 0.1, temperatureC: -3 }).snowIntensity).toBe(0.15);
    expect(st({ windDirDeg: 200 }).windDirDeg).toBe(20);
    expect(st({ windDirDeg: 0 }).windDirDeg).toBe(180);
    expect(st({ windDirDeg: 350 }).windDirDeg).toBe(170);
  });

  it('【前置条件 / 转移】缺省字段不覆盖（不改预设值）；低温 ≤ 1°C 的雨一半给雪；实测偏重时预设升档', () => {
    // 缺省：只有基线字段 → 不带 cloudCover / wind / visibility（页面 setState 时沿用预设）
    const bare = st({ wmoCode: 61 });
    expect(bare.cloudCover).toBeUndefined();
    expect(bare.windSpeedMs).toBeUndefined();
    expect(bare.visibilityM).toBeUndefined();
    // 能见度缺失不把雾拉满：45 码没给 visibility → 不设（预设 fog 的 300 m 仍在）；给了异常高值 → 封顶 1000 m
    expect(st({ wmoCode: 45 }).visibilityM).toBeUndefined();
    expect(st({ wmoCode: 45, visibilityM: 24000 }).visibilityM).toBe(1000);
    expect(st({ wmoCode: 61, visibilityM: 24000 }).visibilityM).toBe(24000);
    // 非有限 / 负值不覆盖
    expect(st({ cloudCover: Number.NaN, windSpeedMs: -5, visibilityM: -1, precipitationMmH: Number.NaN }).cloudCover).toBeUndefined();
    expect(st({ windSpeedMs: -5 }).windSpeedMs).toBeUndefined();
    // 低温：10°C 的雨不转雪；1°C 的雨 → 雨减半、雪得一半
    expect(st({ wmoCode: 63, temperatureC: 10, precipitationMmH: 4 }).snowIntensity).toBe(0);
    const cold = st({ wmoCode: 63, temperatureC: 0.5, precipitationMmH: 4 });
    expect(cold.rainIntensity).toBeCloseTo(0.25, 12);
    expect(cold.snowIntensity).toBeCloseTo(0.25, 12);
    // 升档：雪 + 大风（≥ 10 m/s）→ blizzard；雪 + 小风仍是 snow
    expect(st({ wmoCode: 73, windSpeedMs: 12 }).preset).toBe('blizzard');
    expect(st({ wmoCode: 73, windSpeedMs: 4 }).preset).toBe('snow');
    expect(st({ wmoCode: 51, precipitationMmH: 5 }).preset).toBe('rain'); // 0.625 ≥ 0.55
    expect(st({ wmoCode: 51, precipitationMmH: 0.4 }).preset).toBe('drizzle');
    expect(st({ wmoCode: 61, precipitationMmH: 8 }).preset).toBe('heavyRain');
    expect(st({ wmoCode: 61, precipitationMmH: 2 }).preset).toBe('rain');
    // 冻雨：rain 预设；文字带低温提示
    expect(st({ wmoCode: 67, temperatureC: -2 }).preset).toBe('rain');
    // 不改入参
    const input = obs({ wmoCode: 63, precipitationMmH: 4 });
    const snap = JSON.stringify(input);
    weatherStateFromObservation(input);
    expect(JSON.stringify(input)).toBe(snap);
  });
});

describe('fetchRealtimeWeather（降级链；注入 fetchImpl，不联网）', () => {
  const openmeteo = fixture('openmeteo.json'), metno = fixture('metno.json'), wttr = fixture('wttr.json');
  const call = (impl: unknown, opts: FetchRealtimeWeatherOptions = {}): Promise<WeatherObservation> =>
    fetchRealtimeWeather(27.704, 117.663, { fetchImpl: impl as typeof fetch, ...opts });

  it('【活性】主源成功：只请求一次；provider / attribution / fetchedAt / 经纬度取整到 0.01° 进 URL', async () => {
    const impl = vi.fn(async (_url: string, _init?: RequestInit): Promise<Response> => ok(openmeteo));
    const before = Date.now();
    const r = await call(impl);
    expect(impl).toHaveBeenCalledTimes(1);
    const [url, init] = impl.mock.calls[0];
    expect(url.startsWith('https://api.open-meteo.com/v1/forecast?')).toBe(true);
    expect(url).toContain('latitude=27.70');
    expect(url).toContain('longitude=117.66');
    expect(url).toContain('wind_speed_unit=ms');
    expect(url).not.toContain('27.704'); // 原始精度不出本机
    expect(init.headers).toBeUndefined();
    expect(r.provider).toBe('open-meteo');
    expect(r.attribution).toBe(WEATHER_ATTRIBUTION['open-meteo']);
    expect(r.fetchedAt).toBeGreaterThanOrEqual(before);
    expect(r.wmoCode).toBe(3);
    expect(r.observedAt).toBe(Date.parse('2026-12-24T03:45:00Z'));
  });

  it('【转移】主源 500 → 自动降级到 MET Norway（只加 Accept: application/json 头）；结果带备源署名', async () => {
    // 夹具 metno.json 抓取于 2026-12-24T03:00Z，逐小时段 next_1_hours 只到 2026-12-26T17:00Z；normalizeMetNo 取
    // 「time ≥ 现在」的第一条且只读 next_1_hours → fetchRealtimeWeather 走真实时钟，越过该窗口后 wmoCode 恒为 null。
    // 这里把时钟钉回夹具窗口内（只伪造 Date，不动定时器 / Promise），断言与真实日期无关。
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(Date.parse('2026-12-24T06:30:00Z'));
    try {
      const impl = vi.fn(async (url: string) => (url.includes('open-meteo') ? bad(500) : ok(metno)));
      const r = await call(impl, { providers: ['open-meteo', 'met-no'] });
      expect(impl).toHaveBeenCalledTimes(2);
      expect(String(impl.mock.calls[1][0])).toContain('api.met.no/weatherapi/locationforecast/2.0/compact?lat=27.70&lon=117.66');
      expect((impl.mock.calls[1][1] as RequestInit).headers).toEqual({ Accept: 'application/json' });
      expect(r.provider).toBe('met-no');
      expect(r.attribution).toBe(WEATHER_ATTRIBUTION['met-no']);
      expect(r.wmoCode).not.toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it('【转移】主源超时（fetch 挂到 abort）→ 备源；坏 JSON → 兜底 wttr.in（路径坐标 + ?format=j1）', async () => {
    const hang = (_url: string, init: RequestInit): Promise<Response> => new Promise((_, reject) => {
      init.signal?.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })));
    });
    const impl1 = vi.fn(async (url: string, init?: RequestInit) => (url.includes('open-meteo') ? hang(url, init as RequestInit) : ok(metno)));
    const r1 = await fetchRealtimeWeather(27.7, 117.66, { fetchImpl: impl1 as unknown as typeof fetch, providers: ['open-meteo', 'met-no'], timeoutMs: 20 });
    expect(r1.provider).toBe('met-no');
    const impl2 = vi.fn(async (url: string) => {
      if (url.includes('open-meteo')) return { ok: true, status: 200, json: async () => { throw new SyntaxError('bad json'); } } as unknown as Response;
      return ok(wttr);
    });
    const r2 = await call(impl2, { providers: ['open-meteo', 'wttr-in'] });
    expect(String(impl2.mock.calls[1][0])).toBe('https://wttr.in/27.70,117.66?format=j1');
    expect(r2.provider).toBe('wttr-in');
    expect(r2.wmoCode).toBe(45);
    expect(r2.attribution).toBe(WEATHER_ATTRIBUTION['wttr-in']);
  });

  it('【前置条件】主源 200 但字段全空 → 视作失败换源；全部失败 → 抛 Error 且消息逐条列出各源原因', async () => {
    const impl = vi.fn(async (url: string) => (url.includes('open-meteo') ? ok({ current: {} }) : bad(503)));
    await expect(call(impl)).rejects.toThrow(/全部天气源失败/);
    expect(impl).toHaveBeenCalledTimes(3); // 缺省链三个源都试过
    const impl2 = vi.fn(async (url: string) => (url.includes('open-meteo') ? bad(500) : ok({})));
    const msg = await call(impl2).catch((e: unknown) => (e as Error).message);
    expect(msg).toContain('open-meteo: HTTP 500');
    expect(msg).toContain('met-no: MET Norway: 响应缺少 properties.timeseries');
    expect(msg).toContain('wttr-in: wttr.in: 响应缺少 current_condition[0]');
    await expect(fetchRealtimeWeather(Number.NaN, 117, { fetchImpl: impl as unknown as typeof fetch })).rejects.toThrow(/经纬度非法/);
    await expect(fetchRealtimeWeather(95, 0, { fetchImpl: impl as unknown as typeof fetch })).rejects.toThrow(/经纬度非法/);
    expect(WEATHER_PROVIDER_ORDER).toEqual(['open-meteo', 'met-no', 'wttr-in']);
    expect(buildWeatherUrl('wttr-in', '27.70', '117.66')).toBe('https://wttr.in/27.70,117.66?format=j1');
  });

  it('【活性】fetch 实现忽略 abort 时，超时仍按时返回并降级（不会挂死）', async () => {
    const never = (): Promise<Response> => new Promise<Response>(() => { /* 永不 settle、也不理会 signal */ });
    const impl = vi.fn(async (url: string) => (url.includes('open-meteo') ? never() : ok(metno)));
    const t0 = Date.now();
    const r = await fetchRealtimeWeather(27.7, 117.66, { fetchImpl: impl as unknown as typeof fetch, providers: ['open-meteo', 'met-no'], timeoutMs: 30 });
    expect(r.provider).toBe('met-no');
    expect(Date.now() - t0).toBeLessThan(3000);
  });
});

describe('WeatherCache（键取整 0.05°、TTL 10 分钟）', () => {
  it('【不变量】键 = 经纬度四舍五入到 0.05°；同一格内的点命中同一份观测', () => {
    expect(WEATHER_CACHE_GRID_DEG).toBe(0.05);
    expect(WEATHER_CACHE_TTL_MS).toBe(600000);
    expect(WeatherCache.key(27.70, 117.66)).toBe('27.70,117.65');
    expect(WeatherCache.key(27.704, 117.663)).toBe('27.70,117.65'); // 同一格（≈5 km）
    expect(WeatherCache.key(27.72, 117.68)).toBe('27.70,117.70'); // 落到相邻格
    expect(WeatherCache.key(-33.86, 151.2)).toBe('-33.85,151.20');
  });

  it('【转移 / 活性】put 后同格可读（返回同一份观测）；超过 TTL → null 且条目被清掉；clear 清空', () => {
    let now = 1_000_000;
    const cache = new WeatherCache({ now: () => now });
    const o = obs({ latitude: 27.70, longitude: 117.66, fetchedAt: now });
    cache.put(o);
    expect(cache.get(27.704, 117.663)).toBe(o);
    expect(cache.get(117.66, 27.7)).toBeNull(); // 经纬度颠倒不命中
    expect(cache.size).toBe(1);
    now += WEATHER_CACHE_TTL_MS; // 恰好 TTL：未过期
    expect(cache.get(27.70, 117.66)).toBe(o);
    now += 1; // 超 1 ms：过期
    expect(cache.get(27.70, 117.66)).toBeNull();
    expect(cache.size).toBe(0);
    cache.put(o);
    cache.put(obs({ latitude: Number.NaN })); // 非法不入缓存
    expect(cache.size).toBe(1);
    cache.clear();
    expect(cache.size).toBe(0);
    expect(new WeatherCache().get(Number.NaN, 0)).toBeNull();
  });

  it('【W1-R1 活性 / 回归】put(obs, requestLat, requestLon) 以请求坐标为键：响应回传坐标跨格时，10 分钟内同点第二次点击 0 次网络请求', async () => {
    // 夹具响应回传 27.732864,117.70786 → 旧键 27.75,117.70；请求 27.704,117.663 → 键 27.70,117.65（跨了网格边）
    let now = Date.now();
    const cache = new WeatherCache({ now: () => now });
    const fixtureJson = fixture('openmeteo.json');
    const impl = vi.fn(async () => ok(fixtureJson) as unknown as Response);
    const reqLat = 27.704, reqLon = 117.663;
    // 第一次点击：缓存未命中 → 联网 → 以请求坐标入缓存
    let r = cache.get(reqLat, reqLon);
    if (!r) {
      r = await fetchRealtimeWeather(reqLat, reqLon, { fetchImpl: impl as unknown as typeof fetch });
      cache.put(r, reqLat, reqLon);
      now = r.fetchedAt; // 对齐时钟：fetchRealtimeWeather 用真实 Date.now() 记 fetchedAt
    }
    expect(impl).toHaveBeenCalledTimes(1);
    expect(WeatherCache.key(r.latitude, r.longitude)).toBe('27.75,117.70'); // 响应坐标确实落在相邻格
    expect(cache.get(reqLat, reqLon)).toBe(r);                               // 用请求坐标能命中
    expect(cache.get(27.70, 117.65)).toBe(r);                                // 同格（取整后）也命中
    // 同一格内的小数抖动（±0.02°）仍命中
    expect(cache.get(27.71, 117.66)).toBe(r);
    // 10 分钟内第二次点击：直接用缓存，0 次网络请求
    const second = cache.get(reqLat, reqLon);
    expect(second).toBe(r);
    expect(impl).toHaveBeenCalledTimes(1);
    // 超过 TTL：过期 → 需要联网
    now += WEATHER_CACHE_TTL_MS + 1;
    expect(cache.get(reqLat, reqLon)).toBeNull();
    // 兼容旧调用 put(obs)：不给请求坐标时仍以观测坐标为键
    const legacy = new WeatherCache({ now: () => now });
    const o = obs({ latitude: 27.70, longitude: 117.66, fetchedAt: now });
    legacy.put(o);
    expect(legacy.get(27.704, 117.663)).toBe(o);
    // 请求坐标非法（非有限）→ 退回观测坐标
    const fallback = new WeatherCache({ now: () => now });
    const o2 = obs({ latitude: 27.70, longitude: 117.66, fetchedAt: now });
    fallback.put(o2, Number.NaN, 117.65);
    expect(fallback.get(27.70, 117.66)).toBe(o2);
    // fetchedAt 非法不入缓存；请求坐标合法但观测本身缺 fetchedAt 也被拒
    fallback.put(obs({ fetchedAt: Number.NaN }), 27.70, 117.66);
    expect(fallback.size).toBe(1);
  });
});

/**
 * W2：观测 → 体积云云型（纯函数 `cloudTypeFromObservation`）。
 * 六属性落点：状态 = 三类映射（雷暴 / 有雨雪或云量 ≥ 0.8 / 其余）；转移 = 优先级（雷暴 > 降水 > 云量阈值 > 其余）；
 * 前置条件 = 缺失 / null / 非有限 / 非法码都有确定结果（→ cumulus）；后置条件 = 返回值恒为三种合法云型之一；
 * 不变量 = WMO 0–99 全码结果确定、`weatherStateFromObservation().cloudType` 与之一致、不改入参；
 * 活性 = 任意实测字段组合下都能给出一个云型（不会返回 undefined）。
 */
describe('cloudTypeFromObservation（观测 → 体积云云型，W2）', () => {
  const LEGAL: readonly CloudType[] = ['cumulus', 'stratus', 'cumulonimbus'];
  const typeOf = (over: Partial<WeatherObservation>): CloudType => cloudTypeFromObservation(obs(over));

  it('【状态 / 转移】雷暴优先：WMO 95 / 96 / 99 → cumulonimbus，即使同时满云、下大雨、下雪', () => {
    for (const code of [95, 96, 99]) {
      expect(typeOf({ wmoCode: code }), `码 ${code}`).toBe('cumulonimbus');
      expect(typeOf({ wmoCode: code, cloudCover: 1, precipitationMmH: 20, snowfallCmH: 5 }), `码 ${code} 雷雨雪`).toBe('cumulonimbus');
    }
    // 取整比较：95.4 仍算雷暴；94 / 97 / 100（越界）/ 非有限不算
    expect(typeOf({ wmoCode: 95.4 })).toBe('cumulonimbus');
    expect(typeOf({ wmoCode: 97 })).toBe('cumulus'); // 未列出的码、无云量 / 降水
    expect(typeOf({ wmoCode: 94 })).toBe('cumulus');
    expect(typeOf({ wmoCode: Number.NaN })).toBe('cumulus');
    expect(typeOf({ wmoCode: null })).toBe('cumulus');
  });

  it('【状态】有雨 / 雪 → stratus：WMO 降水类码（毛毛雨 / 雨 / 冻雨 / 雪 / 阵雨 / 阵雪 / 冰雹）或实测降水 / 降雪强度 > 0', () => {
    const precipCodes = [
      51, 53, 55, 56, 57, // 毛毛雨 / 冻毛毛雨
      61, 63, 65, 66, 67, 68, 69, // 雨 / 冻雨 / 雨夹雪
      71, 73, 75, 77, // 雪 / 米雪
      80, 81, 82, 85, 86, 87, 88, 89, 90, // 阵雨 / 阵雪 / 冰雹阵
    ];
    for (const code of precipCodes) {
      expect(typeOf({ wmoCode: code, cloudCover: 0.2 }), `降水码 ${code}`).toBe('stratus');
    }
    // 实测强度 > 0 即算有降水（即使 WMO 码是晴 / 未知 / 缺失）
    expect(typeOf({ wmoCode: 0, cloudCover: 0.1, precipitationMmH: 0.2 })).toBe('stratus');
    expect(typeOf({ wmoCode: 3, snowfallCmH: 0.1 })).toBe('stratus');
    expect(typeOf({ precipitationMmH: 3 })).toBe('stratus');
    expect(typeOf({ snowfallCmH: 2 })).toBe('stratus');
    // 0 / 负 / 非有限强度不算降水
    for (const v of [0, -1, Number.NaN, Infinity, -Infinity]) {
      expect(typeOf({ wmoCode: 1, cloudCover: 0.3, precipitationMmH: v }), `precip ${v}`).toBe('cumulus');
      expect(typeOf({ wmoCode: 1, cloudCover: 0.3, snowfallCmH: v }), `snow ${v}`).toBe('cumulus');
    }
  });

  it('【状态 / 前置条件】其余 → cumulus：无降水且云量 < 0.8（晴 0 / 少云 1、2 / 阴 3、雾 45、48、未列出的码、字段全缺）；阈值 0.8 归 stratus', () => {
    for (const code of [0, 1, 2, 3, 45, 48]) {
      expect(typeOf({ wmoCode: code, cloudCover: 0.5 }), `码 ${code}`).toBe('cumulus');
      expect(typeOf({ wmoCode: code }), `码 ${code} 无云量`).toBe('cumulus');
    }
    for (const code of [4, 10, 20, 30, 40, 70, 78, 79, 91, 92, 93, 94, 97, 98]) {
      expect(typeOf({ wmoCode: code }), `未列出码 ${code}`).toBe('cumulus');
    }
    // 边界：0.7999 → cumulus；0.8（含）→ stratus；1 → stratus
    expect(typeOf({ wmoCode: 0, cloudCover: 0.7999 })).toBe('cumulus');
    expect(typeOf({ wmoCode: 0, cloudCover: 0.8 })).toBe('stratus');
    expect(typeOf({ wmoCode: 0, cloudCover: 1 })).toBe('stratus');
    expect(typeOf({ cloudCover: 0.95 })).toBe('stratus'); // 码缺失但满云
    // 非有限 / 负云量不触发阈值（≥ 0.8 的越界值照阈值判 stratus）
    for (const v of [Number.NaN, Infinity, -1, -Infinity]) {
      expect(typeOf({ wmoCode: 1, cloudCover: v }), `cloudCover ${v}`).toBe('cumulus');
    }
    expect(typeOf({ wmoCode: 1, cloudCover: 2 })).toBe('stratus');
    // 字段全缺 / null / undefined / 非对象
    expect(typeOf({})).toBe('cumulus');
    expect(cloudTypeFromObservation(obs())).toBe('cumulus');
    expect(cloudTypeFromObservation(null)).toBe('cumulus');
    expect(cloudTypeFromObservation(undefined)).toBe('cumulus');
    expect(cloudTypeFromObservation(42 as unknown as Parameters<typeof cloudTypeFromObservation>[0])).toBe('cumulus');
  });

  it('【不变量 / 后置条件 / 活性】WMO 0–99 全码 × 实测字段组合：结果恒为合法云型；weatherStateFromObservation 的 cloudType 与之一致；不改入参', () => {
    const variants: Array<Partial<WeatherObservation>> = [
      {},
      { cloudCover: 0.3 },
      { cloudCover: 0.85 },
      { precipitationMmH: 1.5 },
      { snowfallCmH: 0.4 },
      { cloudCover: 0.1, precipitationMmH: 0.05, snowfallCmH: 0.05 },
      { cloudCover: Number.NaN, precipitationMmH: Number.NaN, snowfallCmH: Number.NaN },
    ];
    const tally: Record<CloudType, number> = { cumulus: 0, stratus: 0, cumulonimbus: 0 };
    for (let code = 0; code <= 99; code++) {
      for (const v of variants) {
        const o = obs({ wmoCode: code, ...v });
        const t = cloudTypeFromObservation(o);
        expect(LEGAL, `码 ${code} ${JSON.stringify(v)}`).toContain(t);
        const r = weatherStateFromObservation(o) as Partial<WeatherState>;
        expect(r.cloudType, `码 ${code} state.cloudType`).toBe(t);
        tally[t]++;
      }
    }
    // 三类都有码落到（映射不是退化成单一类）
    expect(tally.cumulonimbus).toBeGreaterThan(0);
    expect(tally.stratus).toBeGreaterThan(0);
    expect(tally.cumulus).toBeGreaterThan(0);
    // 不改入参
    const input = obs({ wmoCode: 63, cloudCover: 0.5, precipitationMmH: 2 });
    const snap = JSON.stringify(input);
    cloudTypeFromObservation(input);
    weatherStateFromObservation(input);
    expect(JSON.stringify(input)).toBe(snap);
    // 升档不改云型判定：雪 + 大风升到 blizzard 仍是 stratus；雷暴 99 是 cumulonimbus
    expect((weatherStateFromObservation(obs({ wmoCode: 73, windSpeedMs: 12 })) as Partial<WeatherState>).preset).toBe('blizzard');
    expect((weatherStateFromObservation(obs({ wmoCode: 73, windSpeedMs: 12 })) as Partial<WeatherState>).cloudType).toBe('stratus');
    expect((weatherStateFromObservation(obs({ wmoCode: 99 })) as Partial<WeatherState>).cloudType).toBe('cumulonimbus');
  });

  it('【状态】三份实测夹具：Open-Meteo（阴，云量 100%）/ MET Norway（阴 / 雾 / 雨，云量 100%）/ wttr.in（薄雾，云量 96% + 0.1 mm/h）都是 stratus', () => {
    const om = normalizeOpenMeteo(fixture('openmeteo.json'));
    expect(om.wmoCode).toBe(3);
    expect(cloudTypeFromObservation(om)).toBe('stratus');
    const at0330 = Date.parse('2026-12-24T03:30:00Z');
    expect(cloudTypeFromObservation(normalizeMetNo(fixture('metno.json'), at0330))).toBe('stratus');   // 04:00 cloudy
    expect(cloudTypeFromObservation(normalizeMetNo(fixture('metno.json'), Date.parse('2026-12-24T02:00:00Z')))).toBe('stratus'); // 03:00 fog + 云量 100%
    expect(cloudTypeFromObservation(normalizeMetNo(fixture('metno.json'), Date.parse('2026-12-24T06:30:00Z')))).toBe('stratus'); // 07:00 rain
    const wt = normalizeWttr(fixture('wttr.json'));
    expect(wt.wmoCode).toBe(45);
    expect(cloudTypeFromObservation(wt)).toBe('stratus');
  });
});

