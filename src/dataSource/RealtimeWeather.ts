/**
 * RealtimeWeather —— 免费实时天气数据接入（W9；dataSource 层：只做取数、归一化与映射，不碰 GPU）。
 *
 * 大白话：按经纬度去几个免 Key、浏览器能直接访问的公开天气接口问「现在这里什么天」，把各家五花八门的
 * 字段（有的用 km/h、有的给符号字符串、有的给 WWO 代码）统一成一份 `WeatherObservation`；再把这
 * 观测换算成统一天气状态（`weatherStateFromObservation` → `Partial<WeatherState>`），交给 `WeatherSystem.setState`。
 *
 * 专业版：
 * - 降级链：`open-meteo`（主）→ `met-no`（备）→ `wttr-in`（兜底）。每个源独立超时（缺省 8 s，含响应体解析），
 *   非 2xx / 超时 / JSON 解析失败 / 归一化抛错（字段全空）/ 响应缺字段 → 记下原因换下一个源；
 *   全部失败抛一个 `Error`，消息逐条列出各源失败原因（不吞错）；
 * - 归一化：`normalizeOpenMeteo` / `normalizeMetNo` / `normalizeWttr` 都是纯函数（不联网、不读时钟——
 *   MET Norway 需要「现在」时由可选参数 `nowMs` 注入），输出统一的 `WeatherObservationFields`：
 *   `cloudCover` 是 0..1 的比例（各家给的百分数在这里除以 100）、风速一律 m/s、能见度一律米、
 *   降水量 mm/h、降雪量 cm/h、`wmoCode` 一律归一到 WMO 4677 天气现象码（0–99；映射不出给 null）；
 * - 风向口径：`WeatherObservation.windDirDeg` 是**气象来向**（风从哪来，0 = 北、顺时针，WMO / Open-Meteo
 *   `wind_direction_10m` / MET Norway `wind_from_direction` / wttr `winddirDegree` 都是这个口径）；
 *   `WeatherState.windDirDeg` 是**吹向**——`weatherStateFromObservation` 里 +180° 换算；
 * - `weatherStateFromObservation` 纯函数：WMO 0–99 每个码都落到确定结果（未知码 → `overcast`），再用实测字段
 *   （云量 / 风 / 能见度 / 雨强 / 雪强 / 温度）覆盖预设值；云型（W2）由纯函数 `cloudTypeFromObservation` 按观测给出
 *   （雷暴 → `cumulonimbus`、有雨 / 雪或云量 ≥ 0.8 → `stratus`、其余 `cumulus`）；`describeWeather` 给页面一行中文天气文字；
 * - 隐私：请求 URL 只含取整到 0.01° 的经纬度与固定参数，不带任何项目 / 用户信息；自定义请求头只给
 *   MET Norway 加它要求的 `Accept: application/json`（浏览器禁止脚本改 User-Agent，不尝试）；
 * - 缓存：`WeatherCache` 以经纬度四舍五入到 0.05°（≈5 km）为键，TTL 10 分钟；
 * - 引擎与测试运行时永不联网：`fetchRealtimeWeather` 只在调用方（示例页按钮）显式调用时发请求，测试注入 `fetchImpl`。
 */
import type { CloudType, WeatherPresetName, WeatherState } from '../effect/WeatherState';

/** 支持的实时天气数据源标识。 */
export type WeatherProviderId = 'open-meteo' | 'met-no' | 'wttr-in';

/** 归一化后的天气观测（三个源统一口径；缺失字段为 null）。 */
export interface WeatherObservation {
  provider: WeatherProviderId;
  /** 取到这份数据的时间（epoch ms）。 */
  fetchedAt: number;
  /** 观测 / 预报条目的时间（epoch ms；wttr.in 只给本地钟点无日期 → null）。 */
  observedAt: number | null;
  latitude: number;
  longitude: number;
  /** WMO 4677 天气现象码 0–99（映射不出 → null）。 */
  wmoCode: number | null;
  /** 总云量 0..1。 */
  cloudCover: number | null;
  /** 降水强度 mm/h。 */
  precipitationMmH: number | null;
  /** 降雪强度 cm/h。 */
  snowfallCmH: number | null;
  /** 风速 m/s。 */
  windSpeedMs: number | null;
  /** 气象来向（风从哪来；0 = 北、顺时针）。 */
  windDirDeg: number | null;
  /** 水平能见度（米）。 */
  visibilityM: number | null;
  temperatureC: number | null;
  isDay: boolean | null;
  /** 署名文案（见 {@link WEATHER_ATTRIBUTION}）。 */
  attribution: string;
}

/** 归一化函数的返回形状（`WeatherObservation` 去掉由 `fetchRealtimeWeather` 补上的三个字段）。 */
export type WeatherObservationFields = Omit<WeatherObservation, 'provider' | 'fetchedAt' | 'attribution'>;

/** 各数据源要求的署名文案（展示在页面面板；`CREDITS.md` 表 2 同步登记）。 */
export const WEATHER_ATTRIBUTION: Record<WeatherProviderId, string> = {
  'open-meteo': 'Weather data by Open-Meteo.com (CC BY 4.0)',
  'met-no': 'Weather data from MET Norway (api.met.no), CC BY 4.0 / NLOD',
  'wttr-in': 'Weather data via wttr.in (World Weather Online)',
};

/** 缺省降级链顺序：主源 → 备源 → 兜底。 */
export const WEATHER_PROVIDER_ORDER: readonly WeatherProviderId[] = Object.freeze(['open-meteo', 'met-no', 'wttr-in'] as WeatherProviderId[]);

/** 单源缺省超时（毫秒，含响应体解析）。 */
export const WEATHER_FETCH_TIMEOUT_MS = 8000;
/** 缓存键网格（度）：经纬度四舍五入到 0.05°（≈5 km）。 */
export const WEATHER_CACHE_GRID_DEG = 0.05;
/** 缓存有效期（毫秒）：10 分钟。 */
export const WEATHER_CACHE_TTL_MS = 10 * 60 * 1000;

// ── 内部小工具（纯函数）─────────────────────────────────────────────────────

type Rec = Record<string, unknown>;

function asRecord(v: unknown): Rec | null {
  return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Rec) : null;
}

/** 宽松取数：number 或数字字符串 → 有限数，否则 null。 */
function numOrNull(v: unknown): number | null {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function wrapDeg360(deg: number): number {
  const m = deg % 360;
  return m < 0 ? m + 360 : m;
}

/**
 * ISO 时间字符串 / 数值时间戳 → epoch ms（失败 null）。
 * 无时区标注的日期时间（Open-Meteo `current.time` 形如 `2026-12-24T03:45`）按 UTC 解析再减去
 * `offsetSec`（Open-Meteo `utc_offset_seconds`：带 timezone 参数时 time 是当地钟点）。
 */
function parseIsoTime(v: unknown, offsetSec = 0): number | null {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v !== 'string') return null;
  const s = v.trim();
  if (s === '') return null;
  if (/(?:[zZ]|[+-]\d\d:?\d\d)$/.test(s)) {
    const t = Date.parse(s);
    return Number.isFinite(t) ? t : null;
  }
  const iso = s.includes('T') ? s : s.replace(' ', 'T');
  const t = Date.parse(`${iso}Z`);
  return Number.isFinite(t) ? t - offsetSec * 1000 : null;
}

/** 风速换算到 m/s（Open-Meteo `current_units.wind_speed_10m`：km/h 是缺省，`wind_speed_unit=ms` 时为 m/s）。 */
function speedToMs(v: number | null, unit: string): number | null {
  if (v === null) return null;
  const u = unit.trim().toLowerCase();
  if (u === 'm/s' || u === 'ms') return v;
  if (u === 'mph') return v * 0.44704;
  if (u === 'kn' || u === 'kt' || u === 'knots') return v * 0.514444;
  return v / 3.6; // km/h（Open-Meteo 缺省）及未知单位
}

/** 归一化 wmoCode：须是 0..99 的有限数，取整；否则 null。 */
function wmoCodeOrNull(v: unknown): number | null {
  const n = numOrNull(v);
  return n !== null && n >= 0 && n <= 99 ? Math.round(n) : null;
}

/** 全部业务字段为空（源返回了空壳 JSON）→ 归一化函数据此抛错让降级链换源。 */
function isEmptyFields(f: WeatherObservationFields): boolean {
  return f.wmoCode === null && f.cloudCover === null && f.precipitationMmH === null && f.snowfallCmH === null
    && f.windSpeedMs === null && f.windDirDeg === null && f.visibilityM === null && f.temperatureC === null && f.isDay === null;
}

// ── 归一化（纯函数）──────────────────────────────────────────────────────────

/**
 * Open-Meteo `/v1/forecast` 的 `current` 响应 → 统一观测。
 * 单位以响应里的 `current_units` 为准（风速缺省 km/h；请求带 `wind_speed_unit=ms` 时为 m/s），这里统一换算；
 * `snowfall` 单位是 cm、`cloud_cover` 是 %、`visibility` 是米。缺 `current` 或业务字段全空 → 抛 `Error`（触发降级）。
 */
export function normalizeOpenMeteo(json: unknown): WeatherObservationFields {
  const root = asRecord(json);
  const cur = root ? asRecord(root.current) : null;
  if (!cur) throw new Error('Open-Meteo: 响应缺少 current 字段');
  const units = asRecord(root?.current_units);
  const speedUnit = units && typeof units.wind_speed_10m === 'string' ? units.wind_speed_10m : 'km/h';
  const cloud = numOrNull(cur.cloud_cover);
  const dir = numOrNull(cur.wind_direction_10m);
  const isDayRaw = cur.is_day;
  const fields: WeatherObservationFields = {
    observedAt: parseIsoTime(cur.time, numOrNull(root?.utc_offset_seconds) ?? 0),
    latitude: numOrNull(root?.latitude) ?? 0,
    longitude: numOrNull(root?.longitude) ?? 0,
    wmoCode: wmoCodeOrNull(cur.weather_code),
    cloudCover: cloud === null ? null : clamp(cloud / 100, 0, 1),
    precipitationMmH: numOrNull(cur.precipitation),
    snowfallCmH: numOrNull(cur.snowfall),
    windSpeedMs: speedToMs(numOrNull(cur.wind_speed_10m), speedUnit),
    windDirDeg: dir === null ? null : wrapDeg360(dir),
    visibilityM: numOrNull(cur.visibility),
    temperatureC: numOrNull(cur.temperature_2m),
    isDay: isDayRaw === 1 || isDayRaw === '1' || isDayRaw === true ? true
      : isDayRaw === 0 || isDayRaw === '0' || isDayRaw === false ? false : null,
  };
  if (isEmptyFields(fields)) throw new Error('Open-Meteo: current 业务字段全空');
  return fields;
}

/** MET Norway `symbol_code`（去掉 `_day` / `_night` / `_polartwilight` 后缀后）→ WMO 码。 */
const METNO_SYMBOL_WMO: Readonly<Record<string, number>> = {
  clearsky: 0, fair: 1, partlycloudy: 2, cloudy: 3, fog: 45,
  lightrain: 61, rain: 63, heavyrain: 65,
  lightrainshowers: 80, rainshowers: 81, heavyrainshowers: 82,
  lightsnow: 71, snow: 73, heavysnow: 75,
  lightsnowshowers: 85, snowshowers: 86, heavysnowshowers: 86,
};

/** MET Norway 符号 → WMO 码（雷暴一律 95；雨夹雪按雨档，低温规则再分一半给雪）。 */
export function wmoFromMetNoSymbol(symbol: string): number | null {
  const s = String(symbol).trim().toLowerCase().replace(/_(day|night|polartwilight)$/, '');
  if (s.includes('thunder')) return 95;
  if (s.includes('sleet')) return s.startsWith('light') ? 61 : s.startsWith('heavy') ? 65 : 63;
  const code = METNO_SYMBOL_WMO[s];
  return code === undefined ? null : code;
}

/**
 * MET Norway `locationforecast/2.0/compact` 响应 → 统一观测：取 `properties.timeseries` 里第一条
 * `time >= nowMs`（全部早于 now 时取最后一条）的 `data.instant.details` 与 `next_1_hours`。
 * 该源不给能见度 / 降雪量 / 昼夜标志（保持 null）。`nowMs` 缺省 `Date.now()`（测试注入固定值）。
 */
export function normalizeMetNo(json: unknown, nowMs: number = Date.now()): WeatherObservationFields {
  const root = asRecord(json);
  const props = root ? asRecord(root.properties) : null;
  const series = props ? props.timeseries : null;
  if (!Array.isArray(series) || series.length === 0) throw new Error('MET Norway: 响应缺少 properties.timeseries');
  let pick: Rec | null = null;
  for (const item of series) {
    const rec = asRecord(item);
    if (!rec) continue;
    const t = parseIsoTime(rec.time);
    pick = rec;
    if (t !== null && t >= nowMs) break;
  }
  if (!pick) throw new Error('MET Norway: timeseries 条目全部无效');
  const data = asRecord(pick.data);
  const details = asRecord(asRecord(data?.instant)?.details);
  const next1 = asRecord(data?.next_1_hours);
  const next1Details = asRecord(next1?.details);
  const symbol = asRecord(next1?.summary)?.symbol_code;
  const coords = asRecord(root?.geometry)?.coordinates;
  const cloud = numOrNull(details?.cloud_area_fraction);
  const dir = numOrNull(details?.wind_from_direction);
  const fields: WeatherObservationFields = {
    observedAt: parseIsoTime(pick.time),
    latitude: (Array.isArray(coords) ? numOrNull(coords[1]) : null) ?? 0,
    longitude: (Array.isArray(coords) ? numOrNull(coords[0]) : null) ?? 0,
    wmoCode: typeof symbol === 'string' ? wmoFromMetNoSymbol(symbol) : null,
    cloudCover: cloud === null ? null : clamp(cloud / 100, 0, 1),
    precipitationMmH: numOrNull(next1Details?.precipitation_amount),
    snowfallCmH: null,
    windSpeedMs: numOrNull(details?.wind_speed),
    windDirDeg: dir === null ? null : wrapDeg360(dir),
    visibilityM: null,
    temperatureC: numOrNull(details?.air_temperature),
    isDay: null,
  };
  if (isEmptyFields(fields)) throw new Error('MET Norway: instant.details 业务字段全空');
  return fields;
}

/** wttr.in（World Weather Online）天气代码 → WMO 码（只列与 WMO 有明显对应关系的；其余 → null）。 */
const WWO_WMO: Readonly<Record<number, number>> = {
  113: 0, 116: 2, 119: 3, 122: 3, 143: 45, 248: 45, 260: 48,
  176: 51, 263: 51, 266: 53, 185: 56, 282: 56,
  298: 61, 302: 65, 305: 65, 308: 65, 311: 66, 314: 67,
  179: 71, 323: 71, 326: 71, 332: 73, 335: 75, 338: 75, 227: 75, 230: 75,
  317: 68, 320: 68, 362: 68, 365: 69,
  353: 80, 356: 81, 359: 82,
  368: 85, 371: 86,
  350: 77, 374: 77, 377: 77,
  200: 95, 386: 95, 389: 95, 392: 96, 395: 99,
};

/** wttr.in（WWO 代码）→ WMO 码；未知 → null。 */
export function wmoFromWwo(code: number): number | null {
  if (!Number.isFinite(code)) return null;
  const wmo = WWO_WMO[Math.round(code)];
  return wmo === undefined ? null : wmo;
}

/** 16 方位英文缩写 → 角度（wttr.in `winddir16Point` 兜底 `winddirDegree` 缺失时用）。 */
const COMPASS16: Readonly<Record<string, number>> = {
  N: 0, NNE: 22.5, NE: 45, ENE: 67.5, E: 90, ESE: 112.5, SE: 135, SSE: 157.5,
  S: 180, SSW: 202.5, SW: 225, WSW: 247.5, W: 270, WNW: 292.5, NW: 315, NNW: 337.5,
};

/**
 * wttr.in `?format=j1` 响应 → 统一观测：取 `current_condition[0]` 的 `temp_C` / `windspeedKmph` /
 * `winddirDegree`（缺失时用 `winddir16Point` 方位）/ `weatherCode`（WWO 代码 → WMO）/ `cloudcover`(%) /
 * `visibility`(km → 米) / `precipMM`(mm)。`observation_time` 只有本地钟点无日期 → `observedAt = null`。
 */
export function normalizeWttr(json: unknown): WeatherObservationFields {
  const root = asRecord(json);
  const list = root ? root.current_condition : null;
  const cur = Array.isArray(list) ? asRecord(list[0]) : null;
  if (!cur) throw new Error('wttr.in: 响应缺少 current_condition[0]');
  const areas = root ? root.nearest_area : null;
  const area = Array.isArray(areas) ? asRecord(areas[0]) : null;
  const kmh = numOrNull(cur.windspeedKmph);
  const visKm = numOrNull(cur.visibility);
  const cloud = numOrNull(cur.cloudcover);
  let dir = numOrNull(cur.winddirDegree);
  if (dir === null && typeof cur.winddir16Point === 'string') {
    const c = COMPASS16[cur.winddir16Point.trim().toUpperCase()];
    if (c !== undefined) dir = c;
  }
  const wwo = numOrNull(cur.weatherCode);
  const fields: WeatherObservationFields = {
    observedAt: null,
    latitude: numOrNull(area?.latitude) ?? 0,
    longitude: numOrNull(area?.longitude) ?? 0,
    wmoCode: wwo === null ? null : wmoFromWwo(wwo),
    cloudCover: cloud === null ? null : clamp(cloud / 100, 0, 1),
    precipitationMmH: numOrNull(cur.precipMM),
    snowfallCmH: null,
    windSpeedMs: kmh === null ? null : kmh / 3.6,
    windDirDeg: dir === null ? null : wrapDeg360(dir),
    visibilityM: visKm === null ? null : Math.max(0, visKm) * 1000,
    temperatureC: numOrNull(cur.temp_C),
    isDay: null,
  };
  if (isEmptyFields(fields)) throw new Error('wttr.in: current_condition[0] 业务字段全空');
  return fields;
}

/** WMO 码 → 中文天气文字（页面「天气文字」一行；unknown → 未知天气）。 */
const WMO_TEXT: Readonly<Record<number, string>> = {
  0: '晴', 1: '晴间多云', 2: '多云', 3: '阴', 45: '雾', 48: '雾凇',
  51: '小毛毛雨', 53: '毛毛雨', 55: '大毛毛雨', 56: '冻毛毛雨（低温）', 57: '强冻毛毛雨（低温）',
  61: '小雨', 63: '中雨', 65: '大雨', 66: '冻雨（低温，路面易结冰）', 67: '强冻雨（低温，路面易结冰）',
  71: '小雪', 73: '中雪', 75: '大雪', 77: '米雪',
  80: '阵雨', 81: '中阵雨', 82: '强阵雨', 85: '阵雪', 86: '强阵雪',
  95: '雷暴', 96: '雷暴伴冰雹', 99: '强雷暴伴冰雹',
};

/** WMO 码 → 中文天气文字（未知码 / null → `'未知天气'`）。 */
export function describeWeather(wmoCode: number | null): string {
  if (wmoCode === null || !Number.isFinite(wmoCode)) return '未知天气';
  return WMO_TEXT[Math.round(wmoCode)] ?? '未知天气';
}

/** `cloudTypeFromObservation` 需要的最小观测字段（完整的 `WeatherObservation` 与归一化后的 `WeatherObservationFields` 都可直接传入）。 */
export interface CloudTypeObservation {
  /** WMO 4677 天气现象码 0–99（缺失 / 非有限 → 不看码）。 */
  wmoCode?: number | null;
  /** 总云量 0..1。 */
  cloudCover?: number | null;
  /** 降水强度 mm/h。 */
  precipitationMmH?: number | null;
  /** 降雪强度 cm/h。 */
  snowfallCmH?: number | null;
}

/** WMO 码是否表示雷暴：95 雷暴 / 96 雷暴伴冰雹 / 99 强雷暴伴冰雹（取整后比较）。 */
function wmoIsThunderstorm(code: number): boolean {
  const c = Math.round(code);
  return c === 95 || c === 96 || c === 99;
}

/**
 * WMO 码是否表示有雨 / 雪（不含雷暴）：51–57 毛毛雨、61–69 雨 / 冻雨 / 雨夹雪、71–77 雪、80–90 阵雨 / 阵雪 / 冰雹。
 * 0–3（晴到阴）、45 / 48（雾）不算降水。
 */
function wmoIsRainOrSnow(code: number): boolean {
  const c = Math.round(code);
  return (c >= 51 && c <= 57) || (c >= 61 && c <= 69) || (c >= 71 && c <= 77) || (c >= 80 && c <= 90);
}

/**
 * 观测 → 体积云云型（W2；纯函数，不联网、不改入参、任意缺失 / 非有限字段都有确定结果）：
 * 1. WMO 码是雷暴（95 / 96 / 99）→ `'cumulonimbus'`（积雨云：雷暴云塔，优先级最高——雷雨时即使有雨也出云塔）；
 * 2. 否则有雨 / 雪 —— WMO 码属于降水类，或实测 `precipitationMmH > 0` / `snowfallCmH > 0` —— 或云量 `cloudCover ≥ 0.8`
 *    → `'stratus'`（层云：连片灰幕）；
 * 3. 其余（晴 / 少云 / 无降水且云量 < 0.8，含字段全缺）→ `'cumulus'`（积云）。
 * 后置条件：返回值恒为 `'cumulus' | 'stratus' | 'cumulonimbus'` 之一。
 */
export function cloudTypeFromObservation(obs: CloudTypeObservation | null | undefined): CloudType {
  if (!obs || typeof obs !== 'object') return 'cumulus';
  const code = obs.wmoCode;
  const hasCode = typeof code === 'number' && Number.isFinite(code);
  if (hasCode && wmoIsThunderstorm(code as number)) return 'cumulonimbus';
  const rain = obs.precipitationMmH, snow = obs.snowfallCmH, cloud = obs.cloudCover;
  const precipitating = (typeof rain === 'number' && Number.isFinite(rain) && rain > 0)
    || (typeof snow === 'number' && Number.isFinite(snow) && snow > 0);
  const overcast = typeof cloud === 'number' && Number.isFinite(cloud) && cloud >= 0.8;
  if ((hasCode && wmoIsRainOrSnow(code as number)) || precipitating || overcast) return 'stratus';
  return 'cumulus';
}

/** 基线行：`[preset, rainIntensity, snowIntensity, lightningPerMin]`。 */
type WmoRow = readonly [WeatherPresetName, number, number, number];
/** WMO 0–99 里任务书点名要映射的码；未列出的码一律落到 `WMO_FALLBACK`（overcast）。 */
const WMO_BASELINE: Readonly<Record<number, WmoRow>> = {
  0: ['clear', 0, 0, 0],
  1: ['partlyCloudy', 0, 0, 0], 2: ['partlyCloudy', 0, 0, 0],
  3: ['overcast', 0, 0, 0],
  45: ['fog', 0, 0, 0], 48: ['fog', 0, 0, 0],
  51: ['drizzle', 0.25, 0, 0], 53: ['drizzle', 0.25, 0, 0], 55: ['drizzle', 0.25, 0, 0],
  56: ['drizzle', 0.25, 0, 0], 57: ['drizzle', 0.25, 0, 0],
  61: ['rain', 0.35, 0, 0], 63: ['rain', 0.6, 0, 0], 65: ['heavyRain', 0.9, 0, 0],
  66: ['rain', 0.5, 0, 0], 67: ['rain', 0.75, 0, 0],
  71: ['snow', 0, 0.35, 0], 73: ['snow', 0, 0.6, 0], 75: ['snow', 0, 0.9, 0], 77: ['snow', 0, 0.35, 0],
  80: ['rain', 0.5, 0, 0], 81: ['rain', 0.75, 0, 0], 82: ['rain', 1.0, 0, 0],
  85: ['snow', 0, 0.6, 0], 86: ['snow', 0, 0.9, 0],
  95: ['thunderstorm', 0.85, 0, 10], 96: ['thunderstorm', 0.85, 0, 13], 99: ['thunderstorm', 0.85, 0, 16],
};
const WMO_FALLBACK: WmoRow = ['overcast', 0, 0, 0];

/**
 * 观测 → 统一天气状态（部分字段；页面交给 `WeatherSystem.setState(partial)`，缺的字段沿用预设值）。
 *
 * 规则（任务书 A5）：
 * 1. 基线：WMO 码查 `WMO_BASELINE` 表（0 晴 / 1、2 少云 / 3 阴 / 45、48 雾 / 51–57 毛毛雨 / 61、63 雨 / 65 大雨 /
 *    66、67 冻雨 / 71–77 雪 / 80–82 阵雨 / 85、86 阵雪 / 95、96、99 雷暴（闪电 10–16 次/分）；未知 / null → 阴；
 * 2. 实测覆盖：`cloudCover` 直接覆盖；`windSpeedMs` 覆盖风速并给 `gustMs = 0.4 ×`；`windDirDeg` +180°（来向 → 吹向）；
 *    `visibilityM > 0` 覆盖能见度（缺失 → 不覆盖，沿用预设值；雾码能见度异常高时封顶 1000 m）；
 *    `precipitationMmH > 0` → 雨强 `clamp(mm/8, 0.15, 1)`；`snowfallCmH > 0` → 雪强 `clamp(cm/4, 0.15, 1)`；
 * 3. 低温：`temperatureC ≤ 1` 且在下雨 → 雨强一半给雪（雨夹雪观感；冻雨码的中文文字另带「低温」提示）；
 * 4. 预设升档（只在实测明显更重时）：雪 + 风速 ≥ 10 m/s → `blizzard`；毛毛雨但雨强 ≥ 0.55 → `rain`；
 *    中雨预设但雨强 ≥ 0.85 → `heavyRain`。
 * 5. 云型（W2）：`cloudType = cloudTypeFromObservation(obs)`（雷暴 → `cumulonimbus`、有雨 / 雪或云量 ≥ 0.8 → `stratus`、其余 `cumulus`）。
 * 后置条件：返回对象的每个数值字段有限且在合法值域内（`rainIntensity / snowIntensity ∈ [0,1]`、
 * `windDirDeg ∈ [0,360)`、时长类非负）；`cloudType` 恒为合法云型；不修改入参。对任意 WMO 码（含 0–99 全码、null）都返回确定结果，无 NaN。
 */
export function weatherStateFromObservation(obs: WeatherObservation): Partial<WeatherState> {
  if (!obs || typeof obs !== 'object') throw new TypeError('weatherStateFromObservation: 需要 WeatherObservation');
  const code = obs.wmoCode;
  const row: WmoRow = code !== null && Number.isFinite(code) ? (WMO_BASELINE[Math.round(code)] ?? WMO_FALLBACK) : WMO_FALLBACK;
  const out: Partial<WeatherState> = {
    preset: row[0],
    cloudType: cloudTypeFromObservation(obs),
    rainIntensity: row[1],
    snowIntensity: row[2],
    lightningPerMin: row[3],
  };
  if (typeof obs.cloudCover === 'number' && Number.isFinite(obs.cloudCover)) out.cloudCover = clamp(obs.cloudCover, 0, 1);
  if (typeof obs.windSpeedMs === 'number' && Number.isFinite(obs.windSpeedMs) && obs.windSpeedMs >= 0) {
    out.windSpeedMs = obs.windSpeedMs;
    out.gustMs = 0.4 * obs.windSpeedMs;
  }
  if (typeof obs.windDirDeg === 'number' && Number.isFinite(obs.windDirDeg)) {
    out.windDirDeg = wrapDeg360(obs.windDirDeg + 180); // 气象来向 → 状态吹向
  }
  if (typeof obs.visibilityM === 'number' && Number.isFinite(obs.visibilityM) && obs.visibilityM > 0) {
    out.visibilityM = row[0] === 'fog' ? Math.min(obs.visibilityM, 1000) : obs.visibilityM;
  }
  if (typeof obs.precipitationMmH === 'number' && Number.isFinite(obs.precipitationMmH) && obs.precipitationMmH > 0) {
    out.rainIntensity = clamp(obs.precipitationMmH / 8, 0.15, 1);
  }
  if (typeof obs.snowfallCmH === 'number' && Number.isFinite(obs.snowfallCmH) && obs.snowfallCmH > 0) {
    out.snowIntensity = clamp(obs.snowfallCmH / 4, 0.15, 1);
  }
  const rain = out.rainIntensity ?? 0;
  const snow = out.snowIntensity ?? 0;
  if (typeof obs.temperatureC === 'number' && Number.isFinite(obs.temperatureC) && obs.temperatureC <= 1 && rain > 0) {
    out.rainIntensity = rain * 0.5;
    out.snowIntensity = Math.max(snow, rain * 0.5);
  }
  const wind = out.windSpeedMs ?? 0;
  if (row[0] === 'snow' && wind >= 10) out.preset = 'blizzard';
  else if (row[0] === 'drizzle' && rain >= 0.55) out.preset = 'rain';
  else if (row[0] === 'rain' && rain >= 0.85) out.preset = 'heavyRain';
  return out;
}

// ── 取数（降级链）与缓存 ─────────────────────────────────────────────────────

/** `fetchRealtimeWeather` 选项。 */
export interface FetchRealtimeWeatherOptions {
  /** 依序尝试的数据源（缺省 {@link WEATHER_PROVIDER_ORDER}）。 */
  providers?: WeatherProviderId[];
  /** 单源超时毫秒（缺省 {@link WEATHER_FETCH_TIMEOUT_MS}）。 */
  timeoutMs?: number;
  /** 注入的 fetch 实现（离线测试用；缺省全局 `fetch`）。 */
  fetchImpl?: typeof fetch;
  /** 外部中止信号（页面切换 / 用户取消）。 */
  signal?: AbortSignal;
}

function isProviderId(v: unknown): v is WeatherProviderId {
  return v === 'open-meteo' || v === 'met-no' || v === 'wttr-in';
}

/** 经纬度取整到 0.01°（隐私：请求里只带这个精度）并格式化成 URL 片段。 */
function coord01(v: number): string {
  return (Math.round(v * 100) / 100).toFixed(2);
}

/** 各数据源请求地址（只含取整后的经纬度与固定参数，不带任何项目 / 用户信息）。 */
export function buildWeatherUrl(provider: WeatherProviderId, lat01: string, lon01: string): string {
  switch (provider) {
    case 'open-meteo':
      return `https://api.open-meteo.com/v1/forecast?latitude=${lat01}&longitude=${lon01}`
        + '&current=temperature_2m,precipitation,rain,showers,snowfall,weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,visibility,is_day'
        + '&wind_speed_unit=ms';
    case 'met-no':
      return `https://api.met.no/weatherapi/locationforecast/2.0/compact?lat=${lat01}&lon=${lon01}`;
    case 'wttr-in':
    default:
      // wttr.in 的坐标走路径（`/<lat>,<lon>`）；?format=j1 返回 JSON。
      return `https://wttr.in/${lat01},${lon01}?format=j1`;
  }
}

/**
 * 按经纬度拉取实时天气（**会联网**；只在页面显式点击时调用，引擎与测试运行时不自动请求）。
 * 依序尝试 `providers`（缺省 Open-Meteo → MET Norway → wttr.in）：单源失败（超时 / 非 2xx / JSON 解析失败 /
 * 归一化抛错 / 字段全空）→ 记下原因换下一源；全部失败抛 `Error`，消息逐条列出各源原因。
 * 返回的 `WeatherObservation` 带 `provider / fetchedAt / attribution`；经纬度取响应回传的，缺失时用请求值。
 */
export async function fetchRealtimeWeather(
  lat: number,
  lon: number,
  opts: FetchRealtimeWeatherOptions = {},
): Promise<WeatherObservation> {
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) {
    throw new RangeError(`fetchRealtimeWeather: 经纬度非法 lat=${lat}, lon=${lon}`);
  }
  const requested = Array.isArray(opts.providers) ? opts.providers.filter(isProviderId) : [];
  const providers = requested.length > 0 ? requested : [...WEATHER_PROVIDER_ORDER];
  const doFetch = opts.fetchImpl ?? (typeof fetch === 'function' ? fetch : null);
  if (!doFetch) throw new Error('fetchRealtimeWeather: 当前环境没有 fetch，请通过 opts.fetchImpl 注入');
  const rawTimeout = opts.timeoutMs;
  const timeoutMs = typeof rawTimeout === 'number' && Number.isFinite(rawTimeout) && rawTimeout > 0
    ? rawTimeout : WEATHER_FETCH_TIMEOUT_MS;
  const lat01 = coord01(lat), lon01 = coord01(lon);
  const failures: string[] = [];
  for (const provider of providers) {
    const controller = new AbortController();
    let timedOut = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        timedOut = true;
        controller.abort();
        reject(new Error(`超时（${timeoutMs} ms）`));
      }, timeoutMs);
    });
    const onOuterAbort = (): void => controller.abort();
    const outer = opts.signal;
    if (outer) {
      if (outer.aborted) controller.abort();
      else outer.addEventListener('abort', onOuterAbort, { once: true });
    }
    const task = (async (): Promise<WeatherObservationFields> => {
      const url = buildWeatherUrl(provider, lat01, lon01);
      // 自定义请求头只加 MET Norway 要求的 Accept（浏览器禁止脚本改 User-Agent，不尝试）。
      const init: RequestInit = { signal: controller.signal };
      if (provider === 'met-no') init.headers = { Accept: 'application/json' };
      const res = await doFetch(url, init);
      if (!res) throw new Error('无响应');
      const status = typeof res.status === 'number' ? res.status : 200;
      if (res.ok === false || status < 200 || status >= 300) throw new Error(`HTTP ${status}`);
      const json: unknown = typeof res.json === 'function'
        ? ((await res.json()) as unknown)
        : (JSON.parse(await res.text()) as unknown);
      return provider === 'open-meteo' ? normalizeOpenMeteo(json)
        : provider === 'met-no' ? normalizeMetNo(json) : normalizeWttr(json);
    })();
    // 超时先到时 task 稍后的 rejection 由这里接住（结果只经 race 交付，不产生未处理 rejection）。
    task.catch(() => undefined);
    try {
      const fields = await Promise.race([task, timeout]);
      return {
        ...fields,
        provider,
        fetchedAt: Date.now(),
        latitude: Number.isFinite(fields.latitude) && fields.latitude !== 0 ? fields.latitude : lat,
        longitude: Number.isFinite(fields.longitude) && fields.longitude !== 0 ? fields.longitude : lon,
        attribution: WEATHER_ATTRIBUTION[provider],
      };
    } catch (err) {
      const reason = timedOut ? `超时（${timeoutMs} ms）`
        : err instanceof Error ? err.message : String(err);
      failures.push(`${provider}: ${reason}`);
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      if (outer) outer.removeEventListener('abort', onOuterAbort);
    }
  }
  throw new Error(`fetchRealtimeWeather: 全部天气源失败 —— ${failures.join('；')}`);
}

/**
 * 观测缓存：键 = 经纬度四舍五入到 {@link WEATHER_CACHE_GRID_DEG}（0.05°，≈5 km），TTL 10 分钟
 * （按 `obs.fetchedAt` 判过期，过期即删除并返回 null）。`ttlMs` / `now` 可注入（测试）。
 * 写入请带请求坐标 `put(obs, requestLat, requestLon)`，保证与 `get(请求坐标)` 同一把键。
 */
export class WeatherCache {
  private readonly _entries = new Map<string, WeatherObservation>();
  private readonly _ttlMs: number;
  private readonly _now: () => number;

  constructor(opts: { ttlMs?: number; now?: () => number } = {}) {
    const ttl = opts.ttlMs;
    this._ttlMs = typeof ttl === 'number' && Number.isFinite(ttl) && ttl >= 0 ? ttl : WEATHER_CACHE_TTL_MS;
    this._now = typeof opts.now === 'function' ? opts.now : Date.now;
  }

  /** 缓存键（经纬度四舍五入到 0.05°）。 */
  static key(lat: number, lon: number): string {
    const g = WEATHER_CACHE_GRID_DEG;
    const gx = Math.round(lat / g) * g, gy = Math.round(lon / g) * g;
    return `${gx.toFixed(2)},${gy.toFixed(2)}`;
  }

  get(lat: number, lon: number): WeatherObservation | null {
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
    const k = WeatherCache.key(lat, lon);
    const e = this._entries.get(k);
    if (!e) return null;
    if (this._now() - e.fetchedAt > this._ttlMs) {
      this._entries.delete(k);
      return null;
    }
    return e;
  }

  /**
   * 写入缓存。键优先用**请求坐标** `(requestLat, requestLon)`（取整到 0.05°）——观测回传的坐标
   * （obs.latitude / obs.longitude）常与请求点跨了网格边（如请求 27.70,117.66 回传 27.73,117.71），
   * 用它做键会让 `get(请求坐标)` 永远不命中。不给请求坐标时退回用观测坐标（兼容旧调用）。
   * 观测 / 坐标含非有限数或 fetchedAt 非法时不入缓存。
   */
  put(obs: WeatherObservation, requestLat?: number, requestLon?: number): void {
    if (!obs || !Number.isFinite(obs.fetchedAt)) return;
    const useReq = typeof requestLat === 'number' && Number.isFinite(requestLat)
      && typeof requestLon === 'number' && Number.isFinite(requestLon);
    const lat = useReq ? requestLat : obs.latitude;
    const lon = useReq ? requestLon : obs.longitude;
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    this._entries.set(WeatherCache.key(lat, lon), obs);
  }

  /** 条目数（调试 / 测试）。 */
  get size(): number {
    return this._entries.size;
  }

  clear(): void {
    this._entries.clear();
  }
}
