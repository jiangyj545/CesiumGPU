/**
 * WeatherState —— 统一天气状态、预设表与纯函数插值/净化（W1；纯 TS、无 GPU 依赖）。
 *
 * 大白话：把「现在是什么天气」写成一张表（云量、云型、雨、雪、风、能见度、闪电、曝光倍率……），
 * 引擎里所有跟天气有关的部件（太阳灯、天空、云、雾、雨雪粒子、闪电、曝光）都只从这张表读数，
 * 于是「天气一变全场一起变」。这里只放数据、预设和数学，不碰显卡。
 *
 * 专业版（W2 起多了一个离散字段 `cloudType`：积云 / 层云 / 积雨云，体积云按它选密度剖面）：
 * - {@link WeatherState} 是插值态 / 目标态的同一形状；{@link WEATHER_PRESETS} 是 10 个内置预设的
 *   冻结表（越恶劣越暗、能见度越低、云底越黑——单调）；
 * - {@link lerpWeatherState} 在任意两态之间线性插值（时间驱动由 `WeatherSystem` 负责）：标量逐项
 *   `a + (b − a)·t`、风向 `windDirDeg` 走最短弧（350° → 10° 走 +20°，不是 −340°）、雾色 `fogColor`
 *   逐通道、离散量 `preset` 与 `cloudType` 在 `t < 0.5` 取 `a`、否则取 `b`；`t` 先钳到 `[0, 1]`，
 *   `t ≤ 0` / `t ≥ 1` 直接返回端点的深拷贝（逐位等于端点，不被浮点舍入扰动）；
 * - {@link sanitizeWeatherState} 把任意 `Partial<WeatherState>` 收成合法状态：缺省字段回 `clear` 预设、
 *   非有限数（NaN / ±Infinity）回预设值、越界钳到字段值域、未知 `preset` 回 `'clear'`、
 *   非法 / 缺失 `cloudType` 回 `'cumulus'`。
 */
import type { CloudType } from './VolumetricClouds';
// 云型只在这里对外转出一次（`VolumetricClouds.ts` 是定义处；公共 barrel 从本文件导出，避免重复导出）。
export type { CloudType };

/** 内置天气预设名（示例 144 的 10 个按钮与 `WEATHER_PRESETS` 的键一一对应）。 */
export type WeatherPresetName =
  | 'clear'
  | 'partlyCloudy'
  | 'overcast'
  | 'drizzle'
  | 'rain'
  | 'heavyRain'
  | 'thunderstorm'
  | 'snow'
  | 'blizzard'
  | 'fog';

/** 统一天气状态（`WeatherSystem` 读它驱动全场；`WEATHER_PRESETS` 给内置取值）。 */
export interface WeatherState {
  preset: WeatherPresetName;
  /** 云量 0..1（驱动 `CloudLayer.setCoverage` 与云层显隐）。 */
  cloudCover: number;
  /** 云底压暗程度 0（晴空）… 1（雷暴）：乘到云的 `tintLow / tintHigh`（`×(1 − 0.6·darkness)`）。 */
  cloudDarkness: number;
  /**
   * 体积云云型（W2）：`'cumulus'` 积云 / `'stratus'` 层云 / `'cumulonimbus'` 积雨云。
   * 离散字段：`lerpWeatherState` 在 `t < 0.5` 取起点、否则取终点（不做数值插值）；旧 `CloudLayer` 不读它。
   */
  cloudType: CloudType;
  /** 雨强 0..1（与雪分开存，便于雨↔雪交叉淡变）。 */
  rainIntensity: number;
  /** 雪强 0..1。 */
  snowIntensity: number;
  /** 风吹向的方位角（度）：0 = 北、90 = 东、顺时针（注意与气象「来向」差 180°）。 */
  windDirDeg: number;
  /** 平均风速 m/s（云平流 + 雨雪漂移）。 */
  windSpeedMs: number;
  gustMs: number;
  /** 气象能见度（米）：`WeatherSystem` 换算成雾消光系数 `σ = art × 3.912 / visibilityM`。 */
  visibilityM: number;
  /** 每分钟闪电次数（0 = 无雷）。 */
  lightningPerMin: number;
  /** 地表湿度 0..1（本波只存值并在 HUD 显示，湿表面由后续波次消费）。 */
  wetness: number;
  /** 积雪覆盖 0..1（同上）。 */
  snowCover: number;
  /** 太阳直射倍率：乘 `scene.lights[0].intensity`。 */
  sunScale: number;
  /** 环境光倍率：乘所有灯的 `ambientIntensity`。 */
  ambientScale: number;
  /** 曝光倍率：乘 `scene.postProcess.exposure` 的基准值。 */
  exposureScale: number;
  /** 雾色（线性 RGB）。 */
  fogColor: [number, number, number];
}

/** 预设名有序表（面板按钮顺序 = 由晴到恶劣）。 */
export const WEATHER_PRESET_NAMES: readonly WeatherPresetName[] = Object.freeze([
  'clear', 'partlyCloudy', 'overcast', 'drizzle', 'rain',
  'heavyRain', 'thunderstorm', 'snow', 'blizzard', 'fog',
] as WeatherPresetName[]);

/** 表格一行：cloudCover, cloudDarkness, rain, snow, wind, gust, visibility, lightning, wetness, snowCover, sun, ambient, exposure, fogColor。 */
type PresetRow = readonly [number, number, number, number, number, number, number, number, number, number, number, number, number, readonly [number, number, number]];

/** 预设数值（任务书 W1 表；雾色：晴空不用——由能见度推、阴雨冷灰蓝、雷暴更暗、雪亮灰白、雾浅灰）。 */
const PRESET_ROWS: Readonly<Record<WeatherPresetName, PresetRow>> = {
  clear:        [0.05, 0.00, 0.00, 0.0,  2, 0.5, 40000,  0, 0.00, 0.0, 1.00, 1.00, 1.00, [0.62, 0.72, 0.86]],
  partlyCloudy: [0.45, 0.10, 0.00, 0.0,  3, 1.0, 30000,  0, 0.00, 0.0, 0.90, 0.95, 1.00, [0.58, 0.66, 0.80]],
  overcast:     [0.95, 0.45, 0.00, 0.0,  4, 1.5, 12000,  0, 0.15, 0.0, 0.35, 0.75, 0.90, [0.52, 0.57, 0.66]],
  drizzle:      [0.95, 0.50, 0.25, 0.0,  4, 1.5,  8000,  0, 0.50, 0.0, 0.30, 0.70, 0.88, [0.52, 0.57, 0.66]],
  rain:         [1.00, 0.60, 0.60, 0.0,  6, 2.5,  5000,  0, 0.85, 0.0, 0.22, 0.60, 0.88, [0.48, 0.53, 0.62]],
  heavyRain:    [1.00, 0.75, 1.00, 0.0,  9, 4.0,  2500, 0.5, 1.00, 0.0, 0.21, 0.60, 0.85, [0.42, 0.45, 0.53]],
  // R2 调参：雷暴能见度 2000→1800、sunScale 0.10→0.14（仍严格单调：直射 1.4×0.14=0.196 < 暴雨 1.4×0.21=0.294）；
  // 雪能见度 3000→12000（σ 3.58e-5→2.06e-5，雪景不再被亮雾糊平，地面雪白靠积雪反照率与光照层次自己发亮）。
  // R2（波 C 近地雨景可读性）：heavyRain sunScale 0.15→0.21、ambientScale 0.50→0.60、exposureScale 0.80→0.85；
  // rain exposureScale 0.85→0.88（rain 的 sunScale 0.22 / ambientScale 0.60 不动：weatherSystem.spec.ts:2295 钉死该两值，
  // 且须 drizzle 0.88 ≥ rain ≥ heavyRain 0.85 ≥ thunderstorm 0.80）。依据：C12 近地俯视（agl 12、朝太阳、pitch −30）
  // 暴雨全幅均值 16.39 对晴 69.81（−76.5%），湿关对照 16.76 → 主因是预设压暗而非湿膜；heavyRain 直射 ×1.40、环境光 ×1.20、
  // 曝光 ×1.0625，受光雨丝亮度 rain 0.632 > 暴雨 0.610 > 雷暴 0.491、雾色线性亮度 rain 0.316 > 暴雨 0.270 > 雷暴 0.112 仍严格有序。
  // R4 提分：雷暴 ambientScale 0.42→0.49（环境光 0.62×0.49=0.3038 仍严格 < 暴雨 0.62×0.60=0.372）、exposureScale 0.75→0.80
  //（≤ 暴雨 0.85，预设单调不增）、cloudDarkness 0.90→0.83（≥ 暴雨 0.75；天空雾量降低后露出云底明暗，云底略提亮
  // 使地平带与云顶亮度差 ≤5）。
  thunderstorm: [1.00, 0.83, 0.85, 0.0, 12, 7.0,  1800, 12, 1.00, 0.0, 0.14, 0.49, 0.80, [0.36, 0.38, 0.44]],
  snow:         [0.90, 0.35, 0.00, 0.6,  4, 1.5, 12000,  0, 0.20, 0.6, 0.50, 0.90, 1.00, [0.80, 0.83, 0.88]],
  blizzard:     [1.00, 0.55, 0.00, 1.0, 14, 8.0,   600,  0, 0.00, 1.0, 0.35, 0.80, 0.95, [0.84, 0.86, 0.90]],
  fog:          [0.60, 0.30, 0.00, 0.0,  1, 0.2,   300,  0, 0.30, 0.0, 0.40, 0.85, 0.95, [0.74, 0.77, 0.80]],
};

/** 预设的默认风吹向方位角（预设表未单列风向）：统一取 0°（吹向正北）。须在 `rowToState` 被求值之前声明（模块初始化期即调用）。 */
const DEFAULT_WIND_DIR_DEG = 0;

/**
 * 预设 → 云型（W2）：晴 / 多云是积云；阴、毛毛雨、雨、暴雨、雾、雪、暴雪是层云（连片灰幕）；雷暴是积雨云（高云塔）。
 * 与 `DEFAULT_WIND_DIR_DEG` 同理须在 `WEATHER_PRESETS`（模块初始化期调用 `rowToState`）之前声明，避免 TDZ。
 */
const PRESET_CLOUD_TYPES: Readonly<Record<WeatherPresetName, CloudType>> = {
  clear: 'cumulus', partlyCloudy: 'cumulus',
  overcast: 'stratus', drizzle: 'stratus', rain: 'stratus', heavyRain: 'stratus',
  fog: 'stratus', snow: 'stratus', blizzard: 'stratus',
  thunderstorm: 'cumulonimbus',
};

/** 合法云型表（`sanitizeWeatherState` 用）。 */
const CLOUD_TYPE_VALUES: readonly CloudType[] = ['cumulus', 'stratus', 'cumulonimbus'];

function isCloudType(v: unknown): v is CloudType {
  return typeof v === 'string' && (CLOUD_TYPE_VALUES as readonly string[]).includes(v);
}

function rowToState(name: WeatherPresetName): WeatherState {
  const r = PRESET_ROWS[name];
  return {
    preset: name,
    cloudCover: r[0], cloudDarkness: r[1], cloudType: PRESET_CLOUD_TYPES[name], rainIntensity: r[2], snowIntensity: r[3],
    windDirDeg: DEFAULT_WIND_DIR_DEG, windSpeedMs: r[4], gustMs: r[5], visibilityM: r[6], lightningPerMin: r[7],
    wetness: r[8], snowCover: r[9], sunScale: r[10], ambientScale: r[11], exposureScale: r[12],
    fogColor: [r[13][0], r[13][1], r[13][2]],
  };
}

function frozenState(name: WeatherPresetName): WeatherState {
  const s = rowToState(name);
  Object.freeze(s.fogColor);
  return Object.freeze(s);
}

/** 10 个内置预设（冻结；要改请先拷贝 —— `WeatherSystem` 的插值态永远是独立对象）。 */
export const WEATHER_PRESETS: Readonly<Record<WeatherPresetName, WeatherState>> = Object.freeze({
  clear: frozenState('clear'),
  partlyCloudy: frozenState('partlyCloudy'),
  overcast: frozenState('overcast'),
  drizzle: frozenState('drizzle'),
  rain: frozenState('rain'),
  heavyRain: frozenState('heavyRain'),
  thunderstorm: frozenState('thunderstorm'),
  snow: frozenState('snow'),
  blizzard: frozenState('blizzard'),
  fog: frozenState('fog'),
});

/** 判定任意值是否为内置预设名。 */
export function isWeatherPresetName(v: unknown): v is WeatherPresetName {
  return typeof v === 'string' && Object.prototype.hasOwnProperty.call(PRESET_ROWS, v);
}

function cloneState(s: WeatherState): WeatherState {
  return {
    preset: s.preset,
    cloudCover: s.cloudCover, cloudDarkness: s.cloudDarkness, cloudType: s.cloudType,
    rainIntensity: s.rainIntensity, snowIntensity: s.snowIntensity,
    windDirDeg: s.windDirDeg, windSpeedMs: s.windSpeedMs, gustMs: s.gustMs,
    visibilityM: s.visibilityM, lightningPerMin: s.lightningPerMin,
    wetness: s.wetness, snowCover: s.snowCover,
    sunScale: s.sunScale, ambientScale: s.ambientScale, exposureScale: s.exposureScale,
    fogColor: [s.fogColor[0], s.fogColor[1], s.fogColor[2]],
  };
}

/** 深拷贝一份状态（`WEATHER_PRESETS` 的条目是冻结的，需要可变副本时用它）。 */
export function cloneWeatherState(s: WeatherState): WeatherState {
  return cloneState(s);
}

/**
 * 把任意角度归一到 [0, 360)。
 * @param deg 角度（度；任意有限数）
 */
function wrapDeg360(deg: number): number {
  const m = deg % 360;
  return m < 0 ? m + 360 : m;
}

function lerpNum(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * 两态线性插值：`t` 先钳到 [0, 1]；`t ≤ 0` / `t ≥ 1` 直接返回 `a` / `b` 的深拷贝（端点逐位相等）。
 * 风向 `windDirDeg` 走最短弧（角度差归一到 [−180, 180) 后再插，结果归一到 [0, 360)）；
 * 雾色逐通道；离散量 `preset` 与 `cloudType` 在 `t < 0.5` 取 `a`，否则取 `b`（不做数值插值；端点逐位等于端点）。
 * 非有限 `t`：NaN / 非 number 按 0、±Infinity 按端点的钳制结果。
 *
 * 不变量：结果每个数值字段都落在 `a` 与 `b` 对应字段之间（风向按最短弧）；`lerp(a, a, t)` 逐值等于 `a`。
 */
export function lerpWeatherState(a: WeatherState, b: WeatherState, t: number): WeatherState {
  const k = typeof t === 'number' && !Number.isNaN(t) ? Math.min(1, Math.max(0, t)) : 0;
  if (k <= 0) return cloneState(a);
  if (k >= 1) return cloneState(b);
  let dDir = wrapDeg360(b.windDirDeg - a.windDirDeg);
  if (dDir >= 180) dDir -= 360; // 最短弧：差值落在 [−180, 180)
  return {
    preset: k < 0.5 ? a.preset : b.preset,
    cloudType: k < 0.5 ? a.cloudType : b.cloudType,
    cloudCover: lerpNum(a.cloudCover, b.cloudCover, k),
    cloudDarkness: lerpNum(a.cloudDarkness, b.cloudDarkness, k),
    rainIntensity: lerpNum(a.rainIntensity, b.rainIntensity, k),
    snowIntensity: lerpNum(a.snowIntensity, b.snowIntensity, k),
    windDirDeg: wrapDeg360(a.windDirDeg + dDir * k),
    windSpeedMs: lerpNum(a.windSpeedMs, b.windSpeedMs, k),
    gustMs: lerpNum(a.gustMs, b.gustMs, k),
    visibilityM: lerpNum(a.visibilityM, b.visibilityM, k),
    lightningPerMin: lerpNum(a.lightningPerMin, b.lightningPerMin, k),
    wetness: lerpNum(a.wetness, b.wetness, k),
    snowCover: lerpNum(a.snowCover, b.snowCover, k),
    sunScale: lerpNum(a.sunScale, b.sunScale, k),
    ambientScale: lerpNum(a.ambientScale, b.ambientScale, k),
    exposureScale: lerpNum(a.exposureScale, b.exposureScale, k),
    fogColor: [
      lerpNum(a.fogColor[0], b.fogColor[0], k),
      lerpNum(a.fogColor[1], b.fogColor[1], k),
      lerpNum(a.fogColor[2], b.fogColor[2], k),
    ],
  };
}

/** 数值字段的值域 [min, max]（`sanitizeWeatherState` 的钳制范围）。 */
const FIELD_RANGE: Readonly<Record<string, readonly [number, number]>> = {
  cloudCover: [0, 1], cloudDarkness: [0, 1], rainIntensity: [0, 1], snowIntensity: [0, 1],
  windSpeedMs: [0, 120], gustMs: [0, 80], visibilityM: [10, 300000], lightningPerMin: [0, 120],
  wetness: [0, 1], snowCover: [0, 1],
  sunScale: [0, 4], ambientScale: [0, 4], exposureScale: [0.05, 8],
};

/** 取一个合法有限数并钳到 [lo, hi]；非数值 / 非有限数回 `fallback`。 */
function clampField(v: unknown, lo: number, hi: number, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * 净化：以 `clear` 预设为底（未给出的字段一律取它的值——即便调用方给了别的 `preset`），再逐字段覆盖：
 * - 非有限数（NaN / ±Infinity / 非 number）→ 回退到 `clear` 预设值；
 * - 越界 → 钳到值域（比值类 [0, 1]、风速 [0, 120]、阵风 [0, 80]、能见度 [10, 300000] m、
 *   闪电 [0, 120] 次/分、倍率 sun/ambient [0, 4]、曝光 [0.05, 8]、雾色通道 [0, 1]）；
 * - `windDirDeg` 归一到 [0, 360)；`fogColor` 非三元有限数组 → 回退 `clear` 的雾色；
 * - `preset` 不是内置名 → `'clear'`；`cloudType` 合法值保留，缺失 / 非法 → `'cumulus'`（`clear` 预设的云型）。
 * 返回全新对象（可安全修改）；不修改入参。
 */
export function sanitizeWeatherState(partial?: Partial<WeatherState> | null): WeatherState {
  const base = WEATHER_PRESETS.clear;
  const out = cloneState(base);
  if (!partial || typeof partial !== 'object') return out;
  if (isWeatherPresetName(partial.preset)) out.preset = partial.preset;
  // 离散云型：合法值保留（`out` 已由 clear 克隆得到 'cumulus'，缺失 / 非法保持 'cumulus'）。
  if (isCloudType(partial.cloudType)) out.cloudType = partial.cloudType;
  const src = partial as unknown as Record<string, unknown>;
  for (const key of Object.keys(FIELD_RANGE)) {
    const range = FIELD_RANGE[key];
    const v = clampField(src[key], range[0], range[1], base[key as keyof WeatherState] as number);
    (out as unknown as Record<string, number>)[key] = v;
  }
  const dir = src.windDirDeg;
  if (typeof dir === 'number' && Number.isFinite(dir)) out.windDirDeg = wrapDeg360(dir);
  const fc = partial.fogColor;
  if (Array.isArray(fc) && fc.length === 3 &&
      fc.every((c) => typeof c === 'number' && Number.isFinite(c))) {
    out.fogColor = [clampField(fc[0], 0, 1, base.fogColor[0]), clampField(fc[1], 0, 1, base.fogColor[1]), clampField(fc[2], 0, 1, base.fogColor[2])];
  }
  return out;
}
