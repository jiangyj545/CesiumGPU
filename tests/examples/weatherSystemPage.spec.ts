/**
 * 144_weatherSystem 示例页 + 天气 W1/W9 接线静态守卫（纯 CPU：只读文件，不碰 GPU / 不联网）。
 *
 * 守几件「画面看着没事、坏了却没人报错」的事：
 *  1. 目录登记：config.js 里 144 紧挨 143、全目录只登记一次（文件名写错门户里点不开）；
 *  2. 页面能力：10 个预设按钮、三机位（近地近平面覆写 1 m）、`window.__weather` 全部调试钩子与 `__weatherReady`；
 *  3. 离线：实时天气只在按钮 / 钩子显式调用时才请求（引擎页加载路径不自动联网）；
 *  4. 零回归文本守卫：Weather 的缺省颜色 / 旧相机轴风 / 旧雾密度的 WGSL 表达式与 CPU 常量为原值，新字段只追加在 uniform 末尾；
 *  5. 基准恢复：`WeatherSystem.destroy()` 把 lights[*]（含 lights[0] 直射）、sky.sunIntensity、postProcess.exposure、
 *     cloud 参数逐项写回构造时快照，并移除销毁自建特效。
 *
 * 六属性的落点：状态 = 文件文本与导出常量；转移 = destroy 恢复路径；前置条件 = config 只登记一次 / 不自动联网；
 * 后置条件 = 恢复语句齐全；不变量 = 缺省 uniform 值等于旧常量、旧 WGSL 表达式逐字保留；活性 = __weatherReady 就绪位。
 */
import { describe, expect, it } from 'vitest';
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）
import { readFileSync } from 'node:fs';
// @ts-ignore -- 同上
import { join } from 'node:path';
import { WEATHER_PARAMS_FLOATS } from '../../src/effect/Weather';
import { WEATHER_SHADER } from '../../src/shaders/WeatherShader';
import { WEATHER_FX_SHADER } from '../../src/shaders/WeatherFxShader';
import { WEATHER_PRESETS, WEATHER_PRESET_NAMES, lerpWeatherState, sanitizeWeatherState, type WeatherState } from '../../src/effect/WeatherState';
import {
  FOG_SCATTER_GAIN,
  FOG_FLOW_AMP,
  GOD_RAYS_INTENSITY_SCALE,
  GOD_RAYS_THRESHOLD_SCALE,
  GOD_RAYS_WEIGHT_SCALE,
  GOD_RAYS_SOFT_LIMIT,
} from '../../src/effect/WeatherSystem';

declare const __dirname: string;

const ROOT = join(__dirname, '../..');
const PAGE = '144_weatherSystem.html';
const ITEM_NAME = '统一天气系统 · 全场景联动与实时天气（晴/阴/雨/雷暴/雪/雾）';
const CATEGORY = '数据可视化';
const PRESET_LABELS = ['晴', '多云', '阴', '毛毛雨', '中雨', '暴雨', '雷暴', '雪', '暴雪', '雾'];

interface CatalogItem { name: string; fileName: string }
interface CatalogCategory { name: string; items: CatalogItem[] }

function readText(rel: string): string {
  return readFileSync(join(ROOT, rel), 'utf8');
}
function loadCatalog(): CatalogCategory[] {
  const fakeWindow: { EXAMPLES_CONFIG?: { categories: CatalogCategory[] } } = {};
  // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是门户目录脚本本身
  new Function('window', readText('public/examples/config.js'))(fakeWindow);
  const config = fakeWindow.EXAMPLES_CONFIG;
  if (!config) throw new Error('config.js 没有给 window.EXAMPLES_CONFIG 赋值');
  return config.categories;
}

describe('144_weatherSystem 示例页', () => {
  it('【前置条件】示例页存在、config.js 登记在 143 之后且全目录只登记一次', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('__DEMO_OK');
    expect(html).toContain('DemoUtils.startup');
    expect(html).toContain('__weatherReady');
    const categories = loadCatalog();
    const category = categories.find((c) => c.name === CATEGORY);
    expect(category, `config.js 里没有「${CATEGORY}」分类`).toBeDefined();
    if (!category) return;
    expect(category.items).toContainEqual({ name: ITEM_NAME, fileName: PAGE });
    const names = category.items.map((it) => it.fileName);
    expect(names.indexOf(PAGE)).toBe(names.indexOf('143_forestImpostor.html') + 1);
    const registrations = categories.flatMap((c) => c.items).filter((item) => item.fileName === PAGE);
    expect(registrations).toHaveLength(1);
  });

  it('【状态】10 个预设按钮（中文标签齐全）+ 三机位 + 过渡进度条 + 状态读数 + 实时天气区', () => {
    const html = readText(`public/examples/${PAGE}`);
    const presetMatches = [...html.matchAll(/data-preset="([^"]+)"/g)].map((m) => m[1]);
    expect(presetMatches).toEqual([...WEATHER_PRESET_NAMES]);
    for (let i = 0; i < PRESET_LABELS.length; i++) {
      expect(html).toContain(`<button data-preset="${WEATHER_PRESET_NAMES[i]}"${i === 0 ? ' class="on"' : ''}>${PRESET_LABELS[i]}</button>`);
    }
    for (const v of ['far', 'mid', 'ground']) expect(html, `机位按钮缺 ${v}`).toContain(`data-view="${v}"`);
    expect(html).toContain('<progress id="transBar"');
    expect(html).toContain('过渡 8 s');
    for (const label of ['云量', '雨强', '雪强', '能见度', '闪电', '曝光倍率', '阵风', '湿度', '积雪']) expect(html, `读数缺 ${label}`).toContain(label);
    expect(html).toContain('id="latIn"');
    expect(html).toContain('id="lonIn"');
    expect(html).toContain('拉取实时天气');
    expect(html).toContain('离线：使用内置预设');
    expect(html).toContain('imagery: \'gaode-sat\'');
  });

  it('【后置条件】调试钩子 window.__weather 齐全；每帧 viewer.preRender 调 weather.update(dt)；三机位近平面覆写', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('window.__weather = {');
    for (const key of ['setPreset:', 'setState:', 'state:', 'target:', 'stats:', 'applyObservation:', 'setView,', 'setCamera:', 'hideAll:', 'fetchRealtime:', 'setPanelVisible:', 'pickGroundView:']) {
      expect(html, `__weather 缺少 ${key}`).toContain(key);
    }
    for (const key of ['fps', 'renderFps', 'preset', 'transition', 'lightningFlash', 'camAltM', 'cloudBaseM']) expect(html, `stats() 缺少 ${key}`).toContain(key);
    expect(html).toContain('viewer.preRender = () => {');
    expect(html).toContain('weather.update(dt)');
    expect(html).toContain('performance.now()');
    expect(html).toContain('Math.min(0.1, (now - lastFrameAt) / 1000)');
    expect(html).toContain('setNearOverrideM(nearM)');
    // W2-F8：近地机位由纯函数 pickGroundView(demFn, ANCHOR) 选点（站山脊 / 坡顶朝向下坡山谷）；
    // 远眺 / 中景仍为固定视参。原地面硬编码 { e: -120, n: 40, ... } 已移除。
    expect(html).toContain('function pickGroundView(demFn, anchor) {');
    expect(html).toContain('ground: pickGroundView(demFn, ANCHOR),');
    expect(html).not.toMatch(/ground:\s+\{ e: -120, n: 40,/);
    expect(html).toMatch(/far:\s+\{ e: -500, n: -1500, agl: 2500, heading: 8,\s+pitch: -10, near: 30 \}/);
    expect(html).toMatch(/mid:\s+\{ e: -300, n: -650,\s+agl: 500,\s+heading: 12, pitch: -14, near: 8 \}/);
    // 太阳仰角 32°、方位西南（225°）；天空 / 云 / lights[0] 同源
    expect(html).toContain('const SUN_AZIMUTH_DEG = 225;');
    expect(html).toContain('const SUN_ELEVATION_DEG = 32;');
    expect(html).toContain('sunDirection: sunDir, starIntensity: 0,');
    expect(html).toMatch(/scene\.lights\[0\] = new engine\.DirectionalLight\(\{\s*\n\s*direction: \[-sunDir\[0\], -sunDir\[1\], -sunDir\[2\]\]/);
    expect(html).toContain('new engine.WeatherSystem({');
    expect(html).toContain('new engine.AtmosphereSky(context');
    expect(html).toContain('new engine.CloudLayer(context');
  });

  it('【前置条件】不联网可用：实时天气只在显式调用 fetchRealtime 时请求（加载路径不自动联网）', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect([...html.matchAll(/engine\.fetchRealtimeWeather\(/g)]).toHaveLength(1);
    expect(html).toContain('obs = await engine.fetchRealtimeWeather(latF, lonF);');
    // W2-F9：缓存写入必须带请求坐标（与 wxCache.get(latF, lonF) 同一把键；响应回传坐标跨 0.05° 网格时仍能命中 → 同点二次点击 0 请求）。
    expect(html).toContain('wxCache.put(obs, latF, lonF);');
    expect(html).not.toContain('wxCache.put(obs);');
    expect(html).toContain('let obs = wxCache.get(latF, lonF);');
    expect(html).toContain("$('fetchBtn').onclick = () => { fetchRealtime($('latIn').value, $('lonIn').value); };");
    expect(html).not.toMatch(/demo\(viewer\)[\s\S]{0,400}fetchRealtime\(/); // demo 主流程不主动拉取
  });

  it('【后置条件】WeatherSystem.destroy 恢复基准：lights[0] 直射 / 环境光、天空 sunIntensity、postProcess.exposure、云参数', () => {
    const src = readText('src/effect/WeatherSystem.ts');
    // 快照
    expect(src).toContain('private _snapshotLight(light: DirectionalLight): LightBase {');
    expect(src).toContain('color: [light.color[0], light.color[1], light.color[2]],');
    expect(src).toContain('intensity: light.intensity,');
    expect(src).toContain('ambientIntensity: light.ambientIntensity,');
    expect(src).toContain('this._skyBase = this._sky ? this._sky.sunIntensity : null;');
    expect(src).toContain('this._exposureBase = this._exposureHost ? this._exposureHost.exposure : null;');
    // 驱动公式
    expect(src).toContain('light.intensity = base.intensity * s.sunScale * (1 + flash * FLASH_SUN_GAIN);');
    expect(src).toContain('light.ambientIntensity = base.ambientIntensity * s.ambientScale;');
    // R2：天空亮度曲线 base × (SKY_SUN_FLOOR + (1 − SKY_SUN_FLOOR)·sunScale^SKY_SUN_POWER) × (1 + flash·0.6)
    //（旧式 0.25 + 0.75·sunScale 在阴雨/雷暴段把天光压得过暗；sunScale = 1（晴）仍精确为 1）。
    expect(src).toContain('const SKY_SUN_FLOOR = 0.12;');
    expect(src).toContain('const SKY_SUN_POWER = 1.25;');
    expect(src).toContain('const v = this._skyBase * (SKY_SUN_FLOOR + (1 - SKY_SUN_FLOOR) * Math.pow(sun, SKY_SUN_POWER)) * (1 + flash * FLASH_SKY_GAIN);');
    expect(src).not.toContain('(0.25 + 0.75 * s.sunScale)');
    expect(src).toContain('this._exposureHost.exposure = this._exposureBase * s.exposureScale;');
    // destroy 恢复（切片断言：都在 destroy() 体内）
    const destroyBody = src.slice(src.indexOf('  destroy(): void {'), src.indexOf('  // ── 内部：状态机与逐帧下发'));
    expect(destroyBody.length).toBeGreaterThan(600);
    for (const s of [
      'light.color = [b.color[0], b.color[1], b.color[2]];',
      'light.intensity = b.intensity;',
      'light.ambientIntensity = b.ambientIntensity;',
      'if (this._sky && this._skyBase !== null) this._sky.sunIntensity = this._skyBase;',
      'this._cloud.setTint(cb.tintLow, cb.tintHigh);',
      'this._cloud.setWind(cb.windDeg, cb.windSpeed);',
      'this._cloud.setDensity(cb.density);',
      'this._cloud.setCoverage(cb.coverage);',
      'this._cloud.setShow(cb.show);',
      'if (this._exposureHost && this._exposureBase !== null) this._exposureHost.exposure = this._exposureBase;',
      'scene.effects.remove(w);',
      'w.destroy();',
      'scene.effects.remove(this._lightning);',
      'this._lightning.destroy();',
      'scene.effects.remove(fog);',
      'fog.destroy();',
    ]) expect(destroyBody, `destroy() 缺少恢复语句：${s}`).toContain(s);
    // 复用雾不重复 add、destroy 恢复其原模式
    expect(src).toContain('this._fog.setScenePosView(');
    expect(src).toMatch(/if \(fb\.visibilityM !== null\) fog\.setVisibilityM\(fb\.visibilityM, fb\.visArt\);/);
    // 状态字段只来自 WeatherState（dataSource 不反向进 effect 层）
    expect(readText('src/effect/WeatherState.ts')).not.toMatch(/from '\.\.\/(renderer|scene|dataSource)/);
  });

  it('【不变量】零回归文本守卫：Weather uniform 只追加（384 B）、缺省色 / 旧相机轴风 / 旧雾密度表达式与常量原值', () => {
    expect(WEATHER_PARAMS_FLOATS).toBe(96);
    const w = readText('src/effect/Weather.ts');
    expect(w).toContain('const RAIN_COLOR: readonly [number, number, number] = [0.62, 0.72, 0.88];');
    expect(w).toContain('const SNOW_COLOR: readonly [number, number, number] = [0.95, 0.97, 1.00];');
    expect(w).toContain('private _worldWind: { dirDeg: number; speedMs: number } | null = null;');
    expect(w).toContain('u[SLOT_TINT] = this._tint[0]; u[SLOT_TINT + 1] = this._tint[1]; u[SLOT_TINT + 2] = this._tint[2];');
    expect(w).toContain('u[SLOT_TINT + 3] = 0; // 旧路径：相机轴常量风 + 沿相机 up 下落');
    expect(w).toContain('u[SLOT_STYLE + 2] = this._nearFadeM[0] * m2u;');
    // 旧 9 个 vec4 槽位偏移不变
    for (const s of ['u[16] = px;', 'u[20] = rx;', 'u[24] = ux;', 'u[28] = fx;', 'u[32] = ox;', 'u[36] = bw;', 'u[40] = fallSpeed;', 'u[44] = elementSize;']) expect(w).toContain(s);
    // WGSL：新字段在末尾；旧路径表达式逐字保留；缺省不进退分支
    const ws = WEATHER_SHADER;
    expect(ws).toContain('tint      : vec4<f32>,     // 192');
    expect(ws).toContain('wind      : vec4<f32>,     // 208');
    expect(ws).toContain('look      : vec4<f32>,     // 224');
    expect(ws).toContain('view      : vec4<f32>,     // 240');
    expect(ws).toContain('off.y = wmod(off.y - t * P.motion.x, size.y);');
    expect(ws).toContain('off.x = wmod(off.x + t * P.motion.w + sin(t * 1.7 + phase * 6.2831853) * sway, size.x);');
    expect(ws).toContain('off.z = wmod(off.z + t * P.motion.w * 0.6 + cos(t * 1.3 + phase * 6.2831853) * sway, size.z);');
    expect(ws).toContain('let vLocal = vec3<f32>(P.motion.w, -P.motion.x, P.motion.w * 0.6);');
    expect(ws).toContain('if (P.tint.w > 0.5) {');
    expect(ws).toContain('if (P.style.w > P.style.z) {');
    expect(ws).toContain('return vec4<f32>(P.tint.rgb, k);');
    expect(ws).toContain('return vec4<f32>(P.tint.rgb, alpha);');
    expect(ws).not.toContain('RAIN_COLOR');
    expect(ws).not.toContain('SNOW_COLOR');
    // 雾：旧表达式在前、能见度分支在后
    const fx = WEATHER_FX_SHADER;
    expect(fx).toContain('factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));');
    expect(fx.indexOf('factor = 1.0 - exp(-density * 3e-5 * dist * exp(-falloff * h));')).toBeLessThan(fx.indexOf('if (u.params.w > 0.5) {'));
  });

  it('【活性】状态机链路自洽冒烟：10 个预设两两过渡的端点逐位等于预设、净化不产生 NaN', () => {
    for (const a of WEATHER_PRESET_NAMES) {
      for (const b of WEATHER_PRESET_NAMES) {
        const s0: WeatherState = lerpWeatherState({ ...sanitizeWeatherState(WEATHER_PRESETS[a]), preset: a }, { ...sanitizeWeatherState(WEATHER_PRESETS[b]), preset: b }, 0);
        const s1 = lerpWeatherState({ ...sanitizeWeatherState(WEATHER_PRESETS[a]), preset: a }, { ...sanitizeWeatherState(WEATHER_PRESETS[b]), preset: b }, 1);
        expect(s0).toEqual(WEATHER_PRESETS[a]);
        expect(s1).toEqual(WEATHER_PRESETS[b]);
      }
    }
  });
});

interface GroundViewMath {
  DEG: number;
  ANCHOR: { lon: number; lat: number };
  M_PER_DEG_LON: number;
  M_PER_DEG_LAT: number;
  VIEWS: Record<'far' | 'mid' | 'ground', { e: number; n: number; agl: number; heading: number; pitch: number; near: number; groundM?: number; dropM?: number }>;
  demFn: (lon: number, lat: number) => number;
  pickGroundView: (demFn: (lon: number, lat: number) => number, anchor: { lon: number; lat: number }) => { e: number; n: number; agl: number; heading: number; pitch: number; near: number; groundM: number; dropM: number };
}

/** 从示例页抽出纯 TS 段（常量 + 合成 DEM + pickGroundView）在 Node 里执行（不碰 DOM / WebGPU）。 */
function loadGroundMath(): GroundViewMath {
  const html = readText(`public/examples/${PAGE}`);
  const a = html.indexOf('const DEG = Math.PI / 180;');
  const b = html.indexOf('async function demo(viewer)');
  const fa = html.indexOf('function pickGroundView(demFn, anchor) {');
  const fb = html.indexOf('// ── 机位（相对锚点的东', fa);
  expect(a).toBeGreaterThan(0);
  expect(b).toBeGreaterThan(a);
  expect(fa).toBeGreaterThan(a);
  // 页内顺序：DEG 常量 → pickGroundView 纯函数 → VIEWS（调用它）→ async function demo(viewer)。
  expect(b).toBeGreaterThan(fa);
  expect(fb).toBeGreaterThan(fa);
  expect(b).toBeGreaterThan(fb);
  const code = 'var location = { search: "" };\n' + html.slice(a, b) + '\n' + html.slice(fa, fb)
    + '\n; return { DEG, ANCHOR, M_PER_DEG_LON, M_PER_DEG_LAT, VIEWS, demFn, pickGroundView, CLOUD_BASE_M, CLOUD_CLEARANCE_M };';
  // eslint-disable-next-line no-implied-eval -- 被测对象就是示例页里的纯函数
  return new Function(code)() as GroundViewMath;
}

describe('144_weatherSystem 示例页 · W2 修复（云底/机位高度、近地选点、面板）', () => {
  it('【不变量·F2】cloudHeightM = CLOUD_BASE_M(3900) 传给 CloudLayer；三机位椭球高（DEM + AGL）≤ 云底 − 600 m；stats() 输出 camAltM / cloudBaseM', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('const CLOUD_BASE_M = 3900;');
    expect(html).toContain('const CLOUD_CLEARANCE_M = 600;');
    expect(html).toContain('cloudHeightM: CLOUD_BASE_M');
    expect(html).toContain('camAltM, cloudBaseM: CLOUD_BASE_M');
    expect(html).toContain('cloudClearanceOK: camAltM <= CLOUD_BASE_M - CLOUD_CLEARANCE_M');
    // W1-R2 高度雾层参考海拔：页面显式传 fogFloorAltM（= 合成 DEM 的谷底最低高程）→ 不依赖 scene 采样的兜底估算。
    expect(html).toContain('fogFloorAltM: FOG_FLOOR_ALT_M');
    expect(html).toMatch(/const FOG_FLOOR_ALT_M = 33;/);
    // 雾标定：页面艺术系数与 WeatherMath.weatherFogSigma 的标定基准一致（0.13；0.22 会让各档雾约 +70%）。
    expect(html).toContain('const FOG_ART = 0.13;');
    expect(html).toContain('fogArtFactor: FOG_ART');
    const m = loadGroundMath();
    const cloudBaseM = 3900;
    for (const name of ['far', 'mid', 'ground'] as const) {
      const v = m.VIEWS[name];
      const lon = m.ANCHOR.lon + v.e / m.M_PER_DEG_LON, lat = m.ANCHOR.lat + v.n / m.M_PER_DEG_LAT;
      const camAltM = m.demFn(lon, lat) + v.agl;
      expect(camAltM, `${name} 机位椭球高 ${camAltM.toFixed(1)} m 须 ≤ 云底 − 600`).toBeLessThanOrEqual(cloudBaseM - 600);
    }
    // 远眺机位本身仍须“在云下远眺”（不能靠把机位压到地面）：AGL 保持 2500。
    expect(m.VIEWS.far.agl).toBe(2500);
  });

  it('【状态·转移·后置条件·F8】pickGroundView(demFn, ANCHOR)：站山脊 / 坡顶，前方 150 m 与 400 m 平均高程低 ≥ 60 m，+3° 仰角 / 离地 1.7 m / near 1 m；确定性', () => {
    const m = loadGroundMath();
    const g = m.VIEWS.ground;
    expect(g.agl).toBe(1.7);
    expect(g.pitch).toBe(3);
    expect(g.near).toBe(1.0);
    expect(Number.isInteger(g.heading)).toBe(true);
    expect(Number.isFinite(g.e) && Number.isFinite(g.n)).toBe(true);
    // 站位高程 = DEM；前方 150 m / 400 m 平均比站位低 ≥ 60 m；30–500 m 整体下坡。
    const hAt = (de: number, dn: number) => m.demFn(m.ANCHOR.lon + (g.e + de) / m.M_PER_DEG_LON, m.ANCHOR.lat + (g.n + dn) / m.M_PER_DEG_LAT);
    const hr = g.heading * m.DEG, dE = Math.sin(hr), dN = Math.cos(hr);
    const h0 = hAt(0, 0), h150 = hAt(dE * 150, dN * 150), h400 = hAt(dE * 400, dN * 400);
    expect(g.groundM).toBeCloseTo(h0, 6);
    const drop = h0 - (h150 + h400) / 2;
    expect(drop).toBeGreaterThanOrEqual(60);
    expect(g.dropM).toBeCloseTo(drop, 6);
    expect(hAt(dE * 30, dN * 30)).toBeLessThanOrEqual(h0 - 1);
    expect(hAt(dE * 500, dN * 500)).toBeLessThanOrEqual(h150 + 15);
    // 站位在环抱山脊 / 坡顶（高程显著高于盆地底 ~60 m）：山脊高程特征。
    expect(h0).toBeGreaterThan(100);
    // 确定性：同输入同输出。
    expect(m.pickGroundView(m.demFn, m.ANCHOR)).toEqual(g);
    // 平坦 DEM 兜底：仍返回合法机位（不返回 null / NaN）。
    const flat = m.pickGroundView(() => 100, m.ANCHOR);
    expect(flat.agl).toBe(1.7);
    expect(flat.pitch).toBe(3);
    expect(flat.near).toBe(1.0);
    expect(Number.isFinite(flat.e) && Number.isFinite(flat.n) && Number.isFinite(flat.heading)).toBe(true);
  });

  it('【不变量·前置条件·F8】面板收窄到 ≤ 280 px、可折叠（收起只留小把手）、预设两行排布、setPanelVisible(bool) 钩子', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toMatch(/\.cg-panel\{[^}]*width:280px;max-width:280px;/);
    expect(html).toContain('.cg-panel.collapsed #panelBody{display:none}');
    expect(html).toContain('#presetBtns{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));');
    expect(html).toContain('<button id="panelToggle" class="toggle"');
    expect(html).toContain('<div id="panelBody">');
    expect(html).toContain("$('panel').classList.toggle('collapsed', !panelVisible)");
    expect(html).toContain("$('panelToggle').onclick = () => setPanelVisible(!panelVisible)");
    expect(html).toContain('setPanelVisible: (v) => setPanelVisible(v)');
    expect(html).not.toContain('min-width:420px');
  });
});

/**
 * 天气 W2：示例 144 接体积云 VolumetricClouds（默认体积云 / 面板可切回旧版 CloudLayer / 云影接线 / 统计扩展）。
 * 六属性落点：状态 = 页面文本含体积云构造与开关；转移 = 切换流程（记录预设 → 移除云 → 销毁天气与云 → 新建并挂载 → 按同预设 /
 * 同构造选项重建天气 → 重接云影 → TAA 与历史复位 → HUD）；前置条件 = 两种云都能构造且都 setDepthView；
 * 后置条件 = stats() 输出 cloud.kind 与体积累积统计、切机位调 resetHistory、__weatherReady / __DEMO_OK 语义不变；
 * 不变量 = 旧版 CloudLayer 分支与全部原有构造选项 / 钩子键仍在；活性 = 勾子 setVolumetric(bool) 暴露同一操作。
 */
describe('144_weatherSystem 示例页 · W2 体积云接线', () => {
  it('【状态】默认体积云：工厂 buildClouds 给 VolumetricClouds 传 center / sunDirection / bottomM / topM(CLOUD_BASE_M + CLOUD_TOP_M) / coverage / quality', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('const CLOUD_TOP_M = 5200;');
    expect(html).toContain('function buildClouds(kind) {');
    expect(html).toContain('const c = new engine.VolumetricClouds({');
    expect(html).toContain('context, center: [ANCHOR.lon, ANCHOR.lat], sunDirection: sunDir,');
    expect(html).toContain('bottomM: CLOUD_BASE_M, topM: CLOUD_BASE_M + CLOUD_TOP_M, coverage: 0.45, quality: \'high\',');
    expect(html).toContain("let cloudKind = 'volumetric';");
    expect(html).toContain('let clouds = buildClouds(cloudKind);');
    expect(html).toContain('scene.effects.add(clouds);');
    // 旧版 CloudLayer 分支保留在工厂里（对照用），参数原样
    expect(html).toContain("if (kind === 'layer') {");
    expect(html).toContain('new engine.CloudLayer(context, { center: [ANCHOR.lon, ANCHOR.lat], sunDirection: sunDir, cloudHeightM: CLOUD_BASE_M, coverage: 0.45, density: 0.95 })');
    // 两种云都 setDepthView（工厂里各一次：layer 分支 + volumetric 分支）
    expect([...html.matchAll(/c\.setDepthView\(\(\) => \(scene\.gbufferPass \? scene\.gbufferPass\.getDepthView\(\) : null\)\);/g)].length).toBe(2);
    // 声明的顺序：buildClouds 在 demo 内、位于 sky 之后（index 大于 AtmosphereSky 构造）
    expect(html.indexOf('function buildClouds(kind) {')).toBeGreaterThan(html.indexOf('new engine.AtmosphereSky(context'));
    expect(html.indexOf('function buildClouds(kind) {')).toBeGreaterThan(html.indexOf('async function demo(viewer)'));
  });

  it('【状态 / 后置条件】云影接线（W2-R5 起只给体积云接；旧版 CloudLayer 对照返回 null）与页面接线：stats() 增 cloud: { kind, ...stats() } 与 cloudTopM', () => {
    const html = readText(`public/examples/${PAGE}`);
    // 首次接线 + 切换后重接：同一句三元表达式出现 ≥ 2 次（无条件返回 clouds.cloudShadowSource 的旧写法已清除）
    const condWire = /scene\.cloudShadowSource = \(\) => \(cloudKind === 'volumetric' \? clouds\.cloudShadowSource : null\);/g;
    expect([...html.matchAll(condWire)].length).toBeGreaterThanOrEqual(2);
    expect(html).not.toMatch(/scene\.cloudShadowSource = \(\) => clouds\.cloudShadowSource;/);
    // 语义：切回旧版 CloudLayer（cloudKind === 'layer'）时工厂返回 null → LightingPass 无云影（旧影贴图方区偏移 + 硬边会出直边大暗区）
    expect(html).toContain("scene.cloudShadowSource = () => (cloudKind === 'volumetric' ? clouds.cloudShadowSource : null);");
    expect(html).toContain('{ kind: cloudKind, ...clouds.stats() }');
    expect(html).toContain('cloudTopM: CLOUD_BASE_M + CLOUD_TOP_M, cloud,');
    expect(html).toContain('typeof clouds.stats === \'function\'');
    // 原有 stats 字段不变
    expect(html).toContain('camAltM, cloudBaseM: CLOUD_BASE_M');
    expect(html).toContain('cloudClearanceOK: camAltM <= CLOUD_BASE_M - CLOUD_CLEARANCE_M');
  });

  it('【状态 / 转移】面板「体积云」开关：data-testid="vc-toggle"，文案「体积云：开 / 关」；切换按序重建云与天气系统（记录目标预设 → 移除云 → 销毁 → 新建 → 重接云影 → TAA / 历史复位 → HUD）', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('data-testid="vc-toggle"');
    expect(html).toContain('id="vcToggle"');
    expect(html).toContain("`体积云：${on ? '开' : '关'}`");
    expect(html).toContain("$('vcToggle').onclick = () => { setCloudKind(cloudKind === 'volumetric' ? 'layer' : 'volumetric'); };");
    expect(html).toContain('function setCloudKind(kind) {');
    // 切换流程的关键语句按顺序出现（切片在 setCloudKind 函数体内）
    const start = html.indexOf('function setCloudKind(kind) {');
    const body = html.slice(start, html.indexOf('\n      }', start) + 8);
    const order = [
      'const presetName = weather.target.preset;',       // 记录当前目标预设名
      'scene.effects.remove(clouds);',                   // 从 effects 移除当前云
      'weather.destroy();',                              // 销毁旧天气系统（恢复基准）
      'clouds.destroy();',                               // 销毁旧云（释放 GPU 资源）
      'clouds = buildClouds(cloudKind);',                // 新建云
      'scene.effects.add(clouds);',                      // 挂到 sky 之后（effects 列表尾部）
      'new engine.WeatherSystem({ ...weatherOptions(presetName) })', // 以记录的预设名 + 原构造选项重建
      'scene.cloudShadowSource = () => (cloudKind === \'volumetric\' ? clouds.cloudShadowSource : null);', // W2-R5：重设云影接线（仅体积云接）
      'scene.taa.reset();',                              // TAA 历史复位
      'clouds.resetHistory()',                           // 体积云时域历史复位
      'updateHud();',                                    // HUD 更新
    ];
    let prev = -1;
    for (const s of order) {
      const at = body.indexOf(s);
      expect(at, `setCloudKind 缺少：${s}`).toBeGreaterThan(-1);
      expect(at, `setCloudKind 顺序错：${s}`).toBeGreaterThan(prev);
      prev = at;
    }
  });

  it('【不变量】weather 由 const 改为可重建的 let（闭包读当前绑定）；weatherOptions 保留全部原有构造选项；所有既有钩子键不变并新增 setVolumetric / cloudKind', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('let weather = new engine.WeatherSystem({ ...weatherOptions(\'clear\') });');
    expect(html).not.toContain('const weather = new engine.WeatherSystem(');
    expect(html).toContain('function cloudLabel() {');
    expect(html).toContain("return cloudKind === 'volumetric' ? `体积（${clouds.quality}）` : '旧版';");
    expect(html).toContain('`云：${cloudLabel()} · 云型 ${s.cloudType}`');
    expect(html).toContain("$('vcMode').textContent = cloudLabel();");
    // 原构造选项一项不少
    for (const s of [
      'context, scene, camera: viewer.camera, cloud: clouds, sky,',
      'initialPreset, hazeColor: HAZE_COLOR, fogArtFactor: FOG_ART, fogFloorAltM: FOG_FLOOR_ALT_M,',
      'precipArea: { width: 600, height: 420, depth: 600 },',
    ]) expect(html, `weatherOptions 缺少 ${s}`).toContain(s);
    // 既有钩子一个不少 + 新增两个
    expect(html).toContain('window.__weather = {');
    for (const key of ['setPreset:', 'setState:', 'state:', 'target:', 'stats:', 'applyObservation:', 'setView,', 'setCamera:', 'hideAll:', 'fetchRealtime:', 'setPanelVisible:', 'pickGroundView:', 'setVolumetric:', 'cloudKind:']) {
      expect(html, `__weather 缺少 ${key}`).toContain(key);
    }
    expect(html).toContain("setVolumetric: (on = true) => { setCloudKind(on ? 'volumetric' : 'layer'); return cloudKind === 'volumetric'; },");
    expect(html).toContain('weather.update(dt)');
    expect(html).toContain('window.__weatherReady = true;');
    expect(html).toContain('window.__DEMO_OK = true;');
  });

  it('【后置条件 / 活性】切机位（setView / setCamera 共用的 applyCamera）后对体积云调 resetHistory()；旧版 CloudLayer 无此方法时安全跳过', () => {
    const html = readText(`public/examples/${PAGE}`);
    const a = html.indexOf('function applyCamera(');
    const camBody = html.slice(a, html.indexOf('\n      }', a));
    expect(camBody).toContain('scene.taa.reset();');
    expect(camBody).toContain("if (cloudKind === 'volumetric' && typeof clouds.resetHistory === 'function') clouds.resetHistory();");
    // setView 调 applyCamera；setCamera 钩子也调 applyCamera（两者都经它复位历史）
    expect(html).toContain('applyCamera(...viewLonLat(v), v.agl, v.heading, v.pitch, v.near);');
    expect(html).toContain('applyCamera(num(o.lon, ANCHOR.lon), num(o.lat, ANCHOR.lat), agl, num(o.heading, 0), num(o.pitch, 0), num(o.near, agl < 50 ? 1.0 : 8));');
  });
});

/**
 * 天气波 D（W5-D1 雾散射 / W6 闪电本体 + 雷声 / W7 镜头雨滴 / D2a GodRays）页面接线静态守卫（纯 CPU）。
 * 六属性落点：状态 = 三个新按钮与默认文案（闪电本体开 / 镜头雨滴关 / 声音关）、weatherOptions 新选项；
 * 转移 = setLens 同预设重建天气系统并重挂雷声回调；setBolt 只切本体 show 不重建；setSound(false) 平滑归零不 dispose；
 * 前置条件 = audio 只在页面接线、不进引擎 barrel、构造不建 AudioContext；启动失败只 console.error 不影响渲染；
 * 后置条件 = preRender 声景节流对齐天气状态（~120 ms）；setCloudKind / setLens 重建后调用 hookBoltAudio；
 * 不变量 = 原有按钮 / 钩子 / weatherOptions 三段原文不变（见上一组 describe）；活性 = 按钮 onclick 与 __weather 钩子并存。
 */
describe('144_weatherSystem 示例页 · 波 D（雾散射 / 闪电本体 / 镜头雨滴 / 声音 / GodRays）', () => {
  it('【状态】面板新增三个开关按钮（data-testid + 缺省文案：闪电本体开 / 镜头雨滴关 / 声音关）', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('data-testid="bolt-toggle"');
    expect(html).toContain('id="boltToggle"');
    expect(html).toContain('>闪电本体：开</button>');
    expect(html).toContain('data-testid="lens-toggle"');
    expect(html).toContain('id="lensToggle"');
    expect(html).toContain('>镜头雨滴：关</button>');
    expect(html).toContain('data-testid="sound-toggle"');
    expect(html).toContain('id="soundToggle"');
    expect(html).toContain('>声音：关</button>');
    // 默认开关状态变量（波 F-E1：vfogOn 缺省 false；?vfog=1 可开，新声明行在 712 行的 it 里另有守卫）
    expect(html).toContain("let boltOn = true, lensOn = false, vfogOn = URL_PARAMS.get('vfog') === '1', soundOn = false;");
    // 按钮绑定：三个都在
    expect(html).toContain("$('boltToggle').onclick = () => { setBolt(!boltOn); };");
    expect(html).toContain("$('lensToggle').onclick = () => { setLens(!lensOn); };");
    expect(html).toContain("$('soundToggle').onclick = () => { setSound(!soundOn); };");
    // 文案由 updateFxUi 统一维护
    expect(html).toContain('`闪电本体：${boltOn ? \'开\' : \'关\'}`');
    expect(html).toContain('`镜头雨滴：${lensOn ? \'开\' : \'关\'}`');
    expect(html).toContain('`声音：${soundOn ? \'开\' : \'关\'}`');
    expect(html).toContain('updateFxUi();');
  });

  it('【状态 / 前置条件】weatherOptions 追加 lightningBolt: true / lens: lensOn / godRays: true（被钉的三段原文保留）；__weather 新增钩子 setBolt / setLens / setSound / strike / 只读引用', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('lightningBolt: true, lens: lensOn, godRays: true,');
    // 旧三段原文保持为独立行（既有用例已钉；这里再确认没被并到新行里；\r?\n 兼容 CRLF / LF）
    expect(html).toMatch(/context, scene, camera: viewer\.camera, cloud: clouds, sky,\r?\n/);
    expect(html).toMatch(/initialPreset, hazeColor: HAZE_COLOR, fogArtFactor: FOG_ART, fogFloorAltM: FOG_FLOOR_ALT_M,\r?\n/);
    expect(html).toMatch(/precipArea: \{ width: 600, height: 420, depth: 600 \},\r?\n/);
    // __weather 新键
    for (const key of ['setBolt:', 'setLens:', 'setSound:', 'strike:', 'lightningBolt:', 'boltVisible:', 'lensDroplets:', 'soundOn:']) {
      expect(html, `__weather 缺少 ${key}`).toContain(key);
    }
    expect(html).toContain('setBolt: (on = true) => setBolt(on),');
    expect(html).toContain('setLens: (on = false) => setLens(on),');
    expect(html).toContain('setSound: (on = true) => setSound(on),');
    expect(html).toContain('strike: () => { weather.lightning.strike(1); return true; },');
    expect(html).toContain('lightningBolt: () => weather.lightningBolt,');
    expect(html).toContain('boltVisible: () => weather.lightningBoltVisible,');
    expect(html).toContain('lensDroplets: () => weather.lensDroplets,');
    // 旧键仍在（防误删）
    for (const key of ['setPreset:', 'setState:', 'state:', 'target:', 'stats:', 'applyObservation:', 'setView,', 'setCamera:', 'hideAll:', 'fetchRealtime:', 'setPanelVisible:', 'pickGroundView:', 'setVolumetric:', 'cloudKind:', 'system: () => weather,']) {
      expect(html, `__weather 旧键缺失 ${key}`).toContain(key);
    }
  });

  it('【转移 / 后置条件】setBolt 只切本体 show 不重建；setLens 记录预设 → destroy → 重建（lens 选项随 weatherOptions）→ 重挂雷声回调 → HUD；setCloudKind 重建后也重挂 hookBoltAudio；preRender 声景节流 ~120 ms', () => {
    const html = readText(`public/examples/${PAGE}`);
    const b0 = html.indexOf('function setBolt(on) {');
    expect(b0).toBeGreaterThan(0);
    const bBody = html.slice(b0, html.indexOf('\n      }', b0));
    expect(bBody).toContain('boltOn = !!on;');
    expect(bBody).toContain('weather.setLightningBoltVisible(boltOn);');
    expect(bBody).not.toContain('bolt.show');               // R2：不再直接写 bolt.show（会被 _apply 每帧覆盖）
    expect(bBody).toContain('updateFxUi();');
    expect(bBody).not.toContain('destroy');
    const l0 = html.indexOf('function setLens(on) {');
    expect(l0).toBeGreaterThan(0);
    const lBody = html.slice(l0, html.indexOf('\n      }', l0));
    const lOrder = ['const presetName = weather.target.preset;', 'weather.destroy();', 'lensOn = next;', 'new engine.WeatherSystem({ ...weatherOptions(presetName) })', 'hookBoltAudio();', 'updateFxUi();', 'updateHud();'];
    let prev = -1;
    for (const s of lOrder) {
      const at = lBody.indexOf(s);
      expect(at, `setLens 缺少：${s}`).toBeGreaterThan(-1);
      expect(at, `setLens 顺序错：${s}`).toBeGreaterThan(prev);
      prev = at;
    }
    expect(lBody).toContain('if (next === lensOn) return lensOn;');   // 已是目标状态不重建
    // hookBoltAudio：经 WeatherSystem API 应用 boltOn 显隐（不直接写 bolt.show）+ 挂雷声回调（只在 soundOn 时 play）；重建后必须重挂
    const h0 = html.indexOf('function hookBoltAudio() {');
    expect(h0).toBeGreaterThan(0);
    const hBody = html.slice(h0, html.indexOf('\n      }', h0));
    expect(hBody).toContain('const bolt = weather.lightningBolt;');
    expect(hBody).toContain('weather.setLightningBoltVisible(boltOn);');
    expect(hBody).not.toContain('bolt.show');
    expect(hBody.indexOf('weather.setLightningBoltVisible(boltOn);')).toBeLessThan(hBody.indexOf('if (!bolt) return;'));
    expect(hBody).toContain('bolt.onStrike = (ev) => { if (soundOn) thunder.play(ev.strength, ev.distanceM); };');
    expect((html.match(/^        hookBoltAudio\(\);/gm) ?? []).length).toBeGreaterThanOrEqual(2);   // setCloudKind + setLens
    expect((html.match(/^\s+hookBoltAudio\(\);/gm) ?? []).length).toBeGreaterThanOrEqual(3);       // + 初始 weather 构造后
    // 初始 weather 构造后立刻挂接（紧随 pinned 的 let weather 行）
    expect(html).toMatch(/let weather = new engine\.WeatherSystem\(\{ \.\.\.weatherOptions\('clear'\) \}\);\r?\n\s+hookBoltAudio\(\);/);
    // preRender 追加：声景节流（~120 ms）在 weather.update(dt) 之后、现有 HUD 节流行之后
    const pre0 = html.indexOf('viewer.preRender = () => {');
    expect(pre0).toBeGreaterThan(0);
    const preBody = html.slice(pre0, html.indexOf('\n      };', pre0));
    expect(preBody).toContain('weather.update(dt)');
    expect(preBody).toContain('if (soundOn && now - soundAt > 120) {');
    expect(preBody).toContain('const ws = weather.state;');
    expect(preBody).toContain('sc.update({ rainIntensity: ws.rainIntensity, snowIntensity: ws.snowIntensity, windSpeedMs: ws.windSpeedMs, gustMs: ws.gustMs });');
    expect(preBody.indexOf('weather.update(dt)')).toBeLessThan(preBody.indexOf('now - soundAt > 120'));
  });

  it('【前置条件 / 不变量】声音仅在页面接线（audio 不进 engine barrel、构造不建 AudioContext、失败只 console.error 不影响渲染）；setSound(false) 平滑归零不 dispose；首次手势再保险', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain("import { AudioBus } from '/src/audio/AudioBus.ts';");
    expect(html).toContain("import { ThunderSynth } from '/src/audio/ThunderSynth.ts';");
    expect(html).toContain("import { WeatherSoundscape } from '/src/audio/WeatherSoundscape.ts';");
    expect(html).toContain('const bus = new AudioBus();');
    expect(html).toContain('const thunder = new ThunderSynth(bus);');
    expect(html).toContain('const sc = new WeatherSoundscape(bus);');
    // 启动链：bus.resume() → sc.start()；失败只 console.error（不影响渲染循环）
    expect(html).toContain('Promise.resolve(bus.resume()).then(() => sc.start()).catch((err) => {');
    expect(html).toContain("console.error('[144] 声景启动失败（不影响渲染）', err);");
    // setSound(false) → 平滑归零目标、不 dispose；setSound(true) → startAudio
    expect(html).toContain('if (soundOn) startAudio();');
    expect(html).toContain('else sc.update({ rainIntensity: 0, snowIntensity: 0, windSpeedMs: 0, gustMs: 0 });');
    expect(html).not.toMatch(/sc\.dispose\(|thunder\.dispose\(|bus\.dispose\(/);
    // 首次手势再保险（{once:true}；声音关时不动）
    expect(html).toContain('function onAudioGesture() { if (soundOn) startAudio(); }');
    expect(html).toContain("window.addEventListener('pointerdown', onAudioGesture, { once: true });");
    expect(html).toContain("window.addEventListener('keydown', onAudioGesture, { once: true });");
    // audio 一律不进 engine barrel（叶子层：src/index.ts 不得出现 audio import / export）
    const barrel = readText('src/index.ts');
    expect(barrel).not.toMatch(/from '\.\/audio\//);
    expect(barrel).not.toContain('ThunderSynth');
    expect(barrel).not.toContain('WeatherSoundscape');
    expect(barrel).not.toContain('AudioBus');
  });

  it('【状态 / 转移 / 后置条件 · R2】闪电本体开关走 WeatherSystem API（页面不直接写 bolt.show）：setBolt → setLightningBoltVisible(boltOn) → 文案 / aria 同源；_apply 每帧按 !_hidden && _boltVisible 重算 show（不再覆盖成 true）；重建后 hookBoltAudio 重新应用；云方位强度 dirFlash = max(flash, bolt.flashLevel) 且落点门控不看 bolt.show', () => {
    const html = readText(`public/examples/${PAGE}`);
    const src = readText('src/effect/WeatherSystem.ts');
    // 页面：全页没有对 bolt.show 的赋值（唯一入口是 WeatherSystem.setLightningBoltVisible）
    expect(html).not.toMatch(/bolt\.show\s*=(?!=)/);
    expect(html).toContain('weather.setLightningBoltVisible(boltOn);');
    expect(html).toContain('boltVisible: () => weather.lightningBoltVisible,');
    // updateFxUi：按钮文案 + on 类 + aria-pressed 同源（关 → 「闪电本体：关」/ aria-pressed=false；再开 → 恢复）
    expect(html).toContain("set('boltToggle', `闪电本体：${boltOn ? '开' : '关'}`, qp.lightningBolt && boltOn);");
    expect(html).toContain("b.classList.toggle('on', on);");
    expect(html).toContain("b.setAttribute('aria-pressed', on ? 'true' : 'false');");
    // 按钮 → setBolt(!boltOn) → API → 标志 → updateFxUi；再次点击即恢复
    expect(html).toContain("$('boltToggle').onclick = () => { setBolt(!boltOn); };");
    // 引擎侧：_apply 用 !_hidden && _boltVisible 重算 show；setter 立即写 show 并只改标志
    expect(src).toContain('this._bolt.show = !this._hidden && this._boltVisible;');
    expect(src).not.toContain('this._bolt.show = !this._hidden;');
    expect(src).toContain('setLightningBoltVisible(on: boolean): void {');
    expect(src).toContain('this._boltVisible = !!on;');
    expect(src).toContain('if (this._bolt) this._bolt.show = !this._hidden && this._boltVisible;');
    expect(src).toContain('get lightningBoltVisible(): boolean {');
    expect(src).toContain('private _boltVisible = true;');
    // 引擎侧 · 云内方位：dirFlash = max(flash, bolt.flashLevel)；origin 门控不看 bolt.show（只 _hidden / 无本体 / 无落点 / 余辉）
    expect(src).toContain('const boltFlash = bolt ? clamp01(bolt.flashLevel) : 0;');
    expect(src).toContain('const dirFlash = Math.max(flash, boltFlash);');
    expect(src).toContain('const origin = bolt !== null && !this._hidden ? bolt.lastStrikeOriginEcef : null;');
    expect(src).toContain('host.setLightningBolt?.([origin[0], origin[1], origin[2]], dirFlash);');
    // 页面 strike 钩子仍打 LightningEffect.strike（整屏闪白 + onStrike → 本体时间表 + 云方位）
    expect(html).toContain('strike: () => { weather.lightning.strike(1); return true; },');
  });

  it('【不变量 · R2 定稿】波 D 预设表随 engine barrel 导出且为终值：雾散射 / 流动 + GodRays 强度 / 阈值 / 权重（各 10 键）；_applyGodRays 写 intensity / threshold / weight（不写 decay / density / tint），destroy 逐字段恢复', () => {
    const barrel = readText('src/index.ts');
    const src = readText('src/effect/WeatherSystem.ts');
    // engine barrel：五张表都从 WeatherSystem 导出（读者可直接 engine.GOD_RAYS_* / engine.FOG_*）
    for (const name of ['FOG_SCATTER_GAIN', 'FOG_FLOW_AMP', 'GOD_RAYS_INTENSITY_SCALE', 'GOD_RAYS_THRESHOLD_SCALE', 'GOD_RAYS_WEIGHT_SCALE', 'GOD_RAYS_SOFT_LIMIT']) {
      expect(barrel, `barrel 缺少导出 ${name}`).toContain(`  ${name},`);
      expect(src, `WeatherSystem.ts 缺少导出 ${name}`).toContain(`export const ${name}`);
    }
    expect(barrel).toContain("} from './effect/WeatherSystem';");
    // 终值钉值（R2 主会话真机调参终值）
    expect(FOG_SCATTER_GAIN).toEqual({ clear: 0, partlyCloudy: 0.05, overcast: 0.10, drizzle: 0.16, rain: 0.10, heavyRain: 0.13, thunderstorm: 0.08, snow: 0.10, blizzard: 0.15, fog: 0.22 });
    expect(FOG_FLOW_AMP).toEqual({ clear: 0, partlyCloudy: 0.04, overcast: 0.08, drizzle: 0.12, rain: 0.16, heavyRain: 0.20, thunderstorm: 0.22, snow: 0.12, blizzard: 0.22, fog: 0.25 });
    expect(GOD_RAYS_INTENSITY_SCALE).toEqual({ clear: 0, partlyCloudy: 1.0, overcast: 1.5, drizzle: 1.8, rain: 2.25, heavyRain: 2.25, thunderstorm: 0, snow: 1.0, blizzard: 1.0, fog: 3.4 });
    expect(GOD_RAYS_THRESHOLD_SCALE).toEqual({ clear: 1, partlyCloudy: 0.75, overcast: 0.55, drizzle: 0.25, rain: 0.2, heavyRain: 0.2, thunderstorm: 1, snow: 0.9, blizzard: 0.9, fog: 0.5 });
    expect(GOD_RAYS_WEIGHT_SCALE).toEqual({ clear: 1, partlyCloudy: 1.5, overcast: 2.0, drizzle: 2.4, rain: 3.0, heavyRain: 3.0, thunderstorm: 1, snow: 1.0, blizzard: 1.0, fog: 2.9 });
    expect(GOD_RAYS_SOFT_LIMIT).toEqual({ clear: 0, partlyCloudy: 0.5, overcast: 0.8, drizzle: 0.8, rain: 1.0, heavyRain: 1.0, thunderstorm: 0, snow: 0.6, blizzard: 0.8, fog: 1.2 });
    for (const table of [FOG_SCATTER_GAIN, FOG_FLOW_AMP, GOD_RAYS_INTENSITY_SCALE, GOD_RAYS_THRESHOLD_SCALE, GOD_RAYS_WEIGHT_SCALE, GOD_RAYS_SOFT_LIMIT]) {
      expect(Object.keys(table).sort()).toEqual([...WEATHER_PRESET_NAMES].sort());
      for (const v of Object.values(table)) expect(Number.isFinite(v) && v >= 0).toBe(true);
    }
    // 引擎侧写入口径：三行按各自快照基准 × 表值；destroy 快照逐字段写回 intensity / threshold / weight / enabled / tint；
    // 不写 decay / density / tint（只有恢复时写回）
    expect(src).toContain('gr.intensity = base.intensity * scale;');
    expect(src).toContain('gr.threshold = base.threshold * presetLookup(GOD_RAYS_THRESHOLD_SCALE, s.preset);');
    expect(src).toContain('gr.weight = base.weight * presetLookup(GOD_RAYS_WEIGHT_SCALE, s.preset);');
    expect(src).toContain("if ('softLimit' in gr) gr.softLimit = presetLookup(GOD_RAYS_SOFT_LIMIT, s.preset);");
    expect(src).toContain('gr.weight = gb.weight;');
    expect(src).toContain("if ('softLimit' in gr) gr.softLimit = gb.softLimit ?? 0;");
    expect(src).toContain('gr.threshold = gb.threshold;');
    const applyBody = src.slice(src.indexOf('  private _applyGodRays(s: WeatherState): void {'), src.indexOf('  private _applyGodRays(s: WeatherState): void {') + 1200);
    expect(applyBody).not.toContain('gr.decay =');
    expect(applyBody).not.toContain('gr.density =');
    expect(applyBody).not.toContain('gr.tint');
  });
});

describe('144_weatherSystem 示例页 · W8 天气质量档（off / low / medium / high）', () => {
  it('【状态】面板「质量」四按钮（data-testid wq-off/low/mid/high，文案 关/低/中/高，缺省 high on）+ 初始档解析（?weather= 优先，其次 ?q= 映射，缺省 high）+ HUD 质量行 + bolt title 新文案', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('<label>质量 ');
    for (const [id, tid, label] of [['wqOff', 'wq-off', '关'], ['wqLow', 'wq-low', '低'], ['wqMid', 'wq-mid', '中'], ['wqHigh', 'wq-high', '高']] as const) {
      expect(html, `缺按钮 ${id}`).toContain(`id="${id}" data-testid="${tid}"`);
      expect(html, `缺文案 ${label}`).toContain(`>${label}</button>`);
    }
    expect(html).toContain('id="wqHigh" data-testid="wq-high" class="on"');
    expect(html).toContain("engine.weatherQualityFromUrl(location.search) ?? (WQ_CLOUD_FROM_TIER[engine.qualityFromUrl(location.search)] ?? 'high')");
    expect(html).toContain("const WQ_NAMES = ['off', 'low', 'medium', 'high'];");
    expect(html).toContain('质量：${WQ_LABEL[wqName]}');
    expect(html).toContain('`云：${cloudLabel()} · 云型 ${s.cloudType}`;');   // 旧 HUD 行保持原文
    // R2 遗留文案修正：boltToggle title
    expect(html).toContain('title="闪电几何本体（折线 + 分叉 + 多回击）；关掉只隐藏折线，整屏闪白 / 云内照亮 / 雷声照常"');
    expect(html).not.toContain('title="闪电几何本体（折线 + 分叉 + 多回击）与云内方位照亮；关掉只剩整屏闪白"');
  });

  it('【转移 / 后置条件】setQuality(name) 重建路径：校验四值 → 记录目标预设 → weather.destroy() → 新 WeatherSystem({...weatherOptions(presetName), quality: name}) → clouds.setQuality(仅体积云且档非 null) → hookBoltAudio / updateFxUi / updateQualityUi / updateVcUi / updateHud；同档不重建、非法返回 null；weatherOptions 带 quality: wqName', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('quality: wqName,');
    const q0 = html.indexOf('function setQuality(name) {');
    expect(q0).toBeGreaterThan(0);
    const qBody = html.slice(q0, html.indexOf('\n      }', q0));
    const order = ["if (!WQ_NAMES.includes(name)) return null;", 'if (name === wqName) return wqName;', 'const presetName = weather.target.preset;', 'weather.destroy();', 'wqName = name;', 'new engine.WeatherSystem({ ...weatherOptions(presetName), quality: name })', 'clouds.setQuality(qc)', 'hookBoltAudio();', 'updateFxUi();', 'updateQualityUi();', 'updateVcUi();', 'updateHud();'];
    let prev = -1;
    for (const s of order) { const at = qBody.indexOf(s); expect(at, `setQuality 缺少/顺序错：${s}`).toBeGreaterThan(prev); prev = at; }
    // setQuality 内有两处 return wqName（同档早退在前、最终返回在全部调用之后）→ 最终 return 用 lastIndexOf 断言
    const finalReturn = qBody.lastIndexOf('return wqName;');
    expect(finalReturn, 'setQuality 结尾缺少 return wqName').toBeGreaterThan(prev);
    expect(qBody.slice(finalReturn)).toMatch(/^return wqName;\s*$/);   // 末尾即最终返回（函数体切片止于关闭大括号之前）
    expect(qBody).toContain('const qc = engine.WEATHER_QUALITY_PRESETS[name].cloudQuality;');
    expect(qBody).toContain("if (cloudKind === 'volumetric' && qc && typeof clouds.setQuality === 'function') clouds.setQuality(qc);");
    // 重建入口保持当前档：weatherOptions 含 quality（setCloudKind / setLens / setQuality 共用同一工厂）
    expect(html).toMatch(/new engine\.WeatherSystem\(\{ \.\.\.weatherOptions\(presetName\) \}\)/);
  });

  it('【前置条件 / 不变量】档门控：off/low 无本体、off/low/medium 无镜头 → 按钮 disabled + title「当前质量档不含此效果」；非 high 档 setLens(true) 不重建返回 false、setBolt 无本体 no-op；updateFxUi on 态按能力表；__weather.quality / setQuality 钩子', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain("const WQ_NO_FX_TITLE = '当前质量档不含此效果';");
    expect(html).toContain('bt.disabled = !qp.lightningBolt; bt.title = qp.lightningBolt ? BOLT_TITLE : WQ_NO_FX_TITLE;');
    expect(html).toContain('lt.disabled = !qp.lensDroplets; lt.title = qp.lensDroplets ? LENS_TITLE : WQ_NO_FX_TITLE;');
    expect(html).toContain('if (!engine.WEATHER_QUALITY_PRESETS[wqName].lightningBolt) return false;');
    expect(html).toContain('if (next && !engine.WEATHER_QUALITY_PRESETS[wqName].lensDroplets) return false;');
    expect(html).toContain("set('boltToggle', `闪电本体：${boltOn ? '开' : '关'}`, qp.lightningBolt && boltOn);");
    expect(html).toContain("set('lensToggle', `镜头雨滴：${lensOn ? '开' : '关'}`, qp.lensDroplets && lensOn);");
    expect(html).toContain('const b = $(WQ_BTN[k]);');
    expect(html).toContain('if (b) b.onclick = () => { setQuality(k); };');
    expect((html.match(/^\s+updateQualityUi\(\);/gm) ?? []).length).toBeGreaterThanOrEqual(4);
    expect(html).toContain('quality: () => wqName,');
    expect(html).toContain('setQuality: (name) => setQuality(name),');
    for (const key of ['setBolt:', 'setLens:', 'setSound:', 'strike:', 'boltVisible:', 'system: () => weather,']) expect(html).toContain(key);
  });

  it('【不变量 · R1 修复】档名 → 质量按钮 id 用显式映射 WQ_BTN（medium 的按钮 id 是 wqMid，不能按档名拼）：四键恰为 off/low/medium/high、每个值都有对应 id="…"；updateQualityUi 与 onclick 绑定都用 $(WQ_BTN[k])；源码不再含 charAt(0).toUpperCase() 拼法', () => {
    const html = readText(`public/examples/${PAGE}`);
    expect(html).toContain('const WQ_BTN = { off: \'wqOff\', low: \'wqLow\', medium: \'wqMid\', high: \'wqHigh\' };');
    expect(html).toContain('medium 的按钮 id 是 wqMid，不能按档名拼');
    // 从页面源码解析映射（守卫页面本身，而非测试内常量）：四键恰为 off/low/medium/high、每个值都有 id="…"
    const m = html.match(/const WQ_BTN = \{ off: '(wqOff)', low: '(wqLow)', medium: '(wqMid)', high: '(wqHigh)' \};/);
    expect(m, 'WQ_BTN 映射缺失或键值不符').not.toBeNull();
    // 四对映射逐项字面断言（键 → 按钮 id；与页面 WQ_BTN 一一对应）
    const pairs: Array<[string, string]> = [['off', 'wqOff'], ['low', 'wqLow'], ['medium', 'wqMid'], ['high', 'wqHigh']];
    for (const [k, id] of pairs) {
      expect(html, `WQ_BTN 缺 ${k}: '${id}'`).toContain(`${k}: '${id}'`);
      expect(html, `缺按钮 id="${id}"`).toContain(`id="${id}"`);
    }
    // updateQualityUi 与绑定循环都用显式映射取按钮（恰好两处）
    expect((html.match(/\$\(WQ_BTN\[k\]\)/g) ?? []).length).toBe(2);
    expect(html).not.toContain('charAt(0).toUpperCase()');
  });

  it('【状态 / 转移 / 后置条件 · 波 F-E1】体积雾开关 vfogToggle（缺省关；?vfog=1 可开）：weatherOptions 带 volumetricFog: vfogOn；setVFog 同 setLens 的重建路径（同值不重建 / 非 high 档请求开不重建返回 false / 记录预设 → destroy → 赋 vfogOn → 新 WeatherSystem → hookBoltAudio / updateFxUi / updateHud）；__weather 新增 setVFog / volumetricFog 读数钩子；按钮 title / on 态 / 非 high 档禁用态', () => {
    const html = readText(`public/examples/${PAGE}`);
    // 按钮：id + testid + 初始文案 + title（与 VFOG_TITLE 常量同文）
    expect(html).toContain('id="vfogToggle" data-testid="vfog-toggle"');
    expect(html).toContain('>体积雾：关</button>');
    expect(html).toContain('const VFOG_TITLE = \'froxel 体积雾（可选，缺省关）：按天气预设叠加太阳前向散射辉光 + 高度雾幕 + 流动噪声；仅高质量档可用；纯加色叠加在现有雾之上\';');
    // 缺省关 + URL 参数 ?vfog=1 可开
    expect(html).toContain("let boltOn = true, lensOn = false, vfogOn = URL_PARAMS.get('vfog') === '1', soundOn = false;");
    // weatherOptions 带 volumetricFog（quality 行保持原文）
    expect(html).toContain('volumetricFog: vfogOn,');
    expect(html).toContain('lightningBolt: true, lens: lensOn, godRays: true,');
    // setVFog：与 setLens 同构的重建路径（顺序 + 最终 return vfogOn）
    const v0 = html.indexOf('function setVFog(on) {');
    expect(v0).toBeGreaterThan(0);
    const vBody = html.slice(v0, html.indexOf('\n      }', v0));
    const vOrder = ['const next = !!on;', 'if (next === vfogOn) return vfogOn;', 'if (next && !engine.WEATHER_QUALITY_PRESETS[wqName].volumetricFog) return false;', 'const presetName = weather.target.preset;', 'weather.destroy();', 'vfogOn = next;', 'new engine.WeatherSystem({ ...weatherOptions(presetName) })', 'hookBoltAudio();', 'updateFxUi();', 'updateHud();'];
    let vPrev = -1;
    for (const s of vOrder) { const at = vBody.indexOf(s); expect(at, `setVFog 缺少/顺序错：${s}`).toBeGreaterThan(vPrev); vPrev = at; }
    const vReturn = vBody.lastIndexOf('return vfogOn;');
    expect(vReturn, 'setVFog 结尾缺少 return vfogOn').toBeGreaterThan(vPrev);
    expect(vBody.slice(vReturn)).toMatch(/^return vfogOn;\s*$/);
    // updateFxUi / updateQualityUi：文案 + on 态 + 非 high 档禁用态（与 lens 同式）
    expect(html).toContain("set('vfogToggle', `体积雾：${vfogOn ? '开' : '关'}`, qp.volumetricFog && vfogOn);");
    expect(html).toContain('const vft = $(\'vfogToggle\');');
    expect(html).toContain('if (vft) { vft.disabled = !qp.volumetricFog; vft.title = qp.volumetricFog ? VFOG_TITLE : WQ_NO_FX_TITLE; }');
    // 绑定
    expect(html).toContain("$('vfogToggle').onclick = () => { setVFog(!vfogOn); };");
    // __weather：setVFog 钩子 + volumetricFog 读数钩子（挂在 __weather 对象内，不在 stats() 里）
    expect(html).toContain('setVFog: (on = false) => setVFog(on),');
    expect(html).toContain('volumetricFog: () => {');
    expect(html.indexOf('volumetricFog: () => {')).toBeGreaterThan(html.indexOf('window.__weather = {'));
    expect(html).toContain('const vf = weather.volumetricFog;');
    expect(html).toContain('if (!vf) return null;');
    expect(html).toContain('show: vf.show, sigmaPerM: vf.sigmaPerM, heightScaleM: fp.heightScaleM, baseAltM: fp.baseAltM, noiseAmp: fp.noiseAmp,');
    expect(html).toContain('sunGain: vf.sun.gain, sunDir: vf.sun.dir ? Array.from(vf.sun.dir) : null, ambientColor: fp.ambientColor,');
    expect(html).toContain('wind: vf.wind, marchSteps: vf.marchSteps, extinction: vf.extinction,');
  });
});
