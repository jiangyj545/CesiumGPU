import { beforeAll, describe, expect, it, vi } from 'vitest';
import { LightingPass } from '../../src/scene/passes/LightingPass';
import { Weather, WEATHER_PARAMS_FLOATS } from '../../src/effect/Weather';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import {
  LIGHTING_SHADER,
  LIGHTING_SHADER_HDR,
  WEATHER_SURFACE_OFFSETS,
  WEATHER_SURFACE_PARAMS_FLOATS,
  WEATHER_SURFACE_TUNING,
  WEATHER_SURFACE_UBO_BYTES,
  WEATHER_TILE_M,
  WEATHER_TIME_WRAP_SEC,
  injectPbrCore,
  packWeatherSurface,
  selectLightingShader,
  weatherPuddleAmount,
  weatherRippleStrength,
  weatherTileAnchor,
} from '../../src/shaders/LightingShader';
import { WEATHER_SHADER } from '../../src/shaders/WeatherShader';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';

/**
 * 波 A 修复第 1 轮 · 分工 B 的 F6（地表湿 / 雪）与 F7（受光降水粒子）静态 + 记录型桩单测。
 * 六属性落点：
 *  - F6 状态：WeatherSurface UBO 缺省全 0（零回归闸）；转移：setWeatherSurface 钳制 / 去重上传；
 *    后置条件：BG0 binding 2 指向该 UBO、所有变体着色器声明同一绑定；不变量：缺省不进 weather 分支、
 *    变体数量不变（16 正交 + 16 PBR）；活性：值变化必上传。
 *  - F7 前置条件：不传 maxCount = 旧 alpha / 旧 look / view.w=0 / alphaScale=1（逐位）；状态：传 maxCount 的增强雨才写 view.xy/w=1 走屏幕空间定尺（宽 1.25 px@720p、长 clamp(…,30,64)×(0.75–1.25)），alpha 0.34×(0.70–1.00)、雪 0.9；
 *    转移：风速 ≥ 9 m/s 的增强暴雪拉伸 2–4 倍、雨与旧路径恒 1。
 */

const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
const STAGE_COMPUTE = 4;

interface WriteRec { label: string; f32: Float32Array }

interface BglRec { label: string; entries: GPUBindGroupLayoutEntry[] }
interface BgRec { label: string; entries: GPUBindGroupEntry[] }

interface Harness {
  ctx: Context;
  writes: WriteRec[];
  buffers: { label: string; size: number; destroy: ReturnType<typeof vi.fn> }[];
  bgls: BglRec[];
  bgs: BgRec[];
  modules: { label?: string; code: string }[];
  renderPipelines: GPURenderPipelineDescriptor[];
}

function makeHarness(): Harness {
  const h: Harness = {
    writes: [], buffers: [], bgls: [], bgs: [], modules: [], renderPipelines: [],
    ctx: null as unknown as Context,
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => {
      const b = { label: d.label ?? '', size: d.size, destroy: vi.fn() };
      h.buffers.push(b);
      return b;
    },
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => {
      const r = { label: d.label ?? '', entries: [...(d.entries ?? [])] };
      h.bgls.push(r);
      return r;
    },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => ({ label: 'pl', bindGroupLayouts: d.bindGroupLayouts }),
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      const r = { label: d.label, code: d.code as string };
      h.modules.push(r);
      return r;
    },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      h.renderPipelines.push(d);
      // 真管线对象带 getBindGroupLayout：W3 resize 后 execute 惰性重建组 0 时靠它取组 0 布局。
      return { label: d.label, getBindGroupLayout: (_index: number) => ({ label: 'bgl' }) };
    },
    createBindGroup: (d: GPUBindGroupDescriptor) => {
      const r = { label: d.label ?? '', entries: [...(d.entries ?? [])] };
      h.bgs.push(r);
      return r;
    },
    createSampler: (d: GPUSamplerDescriptor) => ({ label: d.label }),
  };
  const writeBuffer = vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => {
    h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
  });
  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 64,
    drawingBufferHeight: 64,
    writeBuffer,
    createShaderModule: (code: string, label?: string) => {
      const r = { label, code };
      h.modules.push(r);
      return r;
    },
  } as unknown as Context;
  return h;
}

function makeGBufferFake(): GBufferPass {
  return {
    textures: { albedoView: {}, normalView: {}, worldPosView: {}, depthView: {}, materialView: {}, emissiveView: {} },
    sampler: {},
  } as unknown as GBufferPass;
}

const writesOf = (h: Harness, label: string): WriteRec[] => h.writes.filter((w) => w.label === label);

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x100, STORAGE_BINDING: 0x80, COPY_DST: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: STAGE_COMPUTE };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x08 };
});

describe('F6/W3 LightingPass.setWeatherSurface（组 0 binding 2，32 B，缺省全 0 零回归）', () => {
  it('【状态·后置条件】构造即建 32 B WeatherSurfaceUBO 且不上传（零初始化 = 缺省全 0）；BGL0 binding 2（32 B）+ binding 3（深度纹理）+ BG0 绑定', () => {
    const h = makeHarness();
    new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    const buf = h.buffers.find((b) => b.label === 'LightingPass.WeatherSurfaceUBO');
    expect(buf).toBeDefined();
    expect(buf!.size).toBe(WEATHER_SURFACE_UBO_BYTES);
    expect(WEATHER_SURFACE_UBO_BYTES).toBe(32);
    expect(WEATHER_SURFACE_PARAMS_FLOATS).toBe(8);
    expect(WEATHER_SURFACE_OFFSETS).toEqual({ params: 0, anim: 16 });
    expect(writesOf(h, 'LightingPass.WeatherSurfaceUBO')).toHaveLength(0);

    const gb = makeGBufferFake();
    const pass = new LightingPass(h.ctx, gb, 'bgra8unorm');
    pass.prepare();
    const bgl0 = h.bgls.find((b) => b.label === 'Lighting.BGL0')!;
    const e2 = bgl0.entries.find((e) => e.binding === 2)!;
    expect(e2.buffer).toEqual({ type: 'uniform', minBindingSize: 32 });
    expect((e2.visibility as number) & STAGE_FRAGMENT).toBeTruthy();
    // W3：组 0 binding 3 = G-Buffer 深度（只在天气激活分支 textureLoad，重建相机相对位置给亚米级涟漪 / 溅水）。
    const e3 = bgl0.entries.find((e) => e.binding === 3)!;
    expect(e3.texture).toEqual({ sampleType: 'depth' });
    const bg0 = h.bgs.find((b) => b.label === 'Lighting.BG0')!;
    const r2 = bg0.entries.find((e) => e.binding === 2)!;
    expect((r2.resource as { buffer: { label?: string } }).buffer.label).toBe('LightingPass.WeatherSurfaceUBO');
    const r3 = bg0.entries.find((e) => e.binding === 3)!;
    expect(r3.resource).toBe(gb.textures.depthView);
  });

  it('【转移·不变量·活性】setWeatherSurface 钳 0..1、非有限按 0、同值去重；只写 UBO 不重建管线；destroy 释放', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    const pipes = h.renderPipelines.length;
    pass.setWeatherSurface({ wetness: 0, snowCover: 0, precipIntensity: 0 }); // 缺省同值：不写
    expect(writesOf(h, 'LightingPass.WeatherSurfaceUBO')).toHaveLength(0);
    pass.setWeatherSurface({ wetness: 0.5, snowCover: 1.7, precipIntensity: -2 });
    let ws = writesOf(h, 'LightingPass.WeatherSurfaceUBO');
    expect(ws).toHaveLength(1);
    // 8 floats：[wet, snow, precip, tileX, timeSec, camRelX, camRelZ, tileZ]；未 updateCamera 时锚点全 0。
    let a = Array.from(ws[0].f32);
    expect(a).toHaveLength(8);
    expect(a.slice(0, 3)).toEqual([Math.fround(0.5), 1, 0]);
    expect(a[3]).toBe(0);
    expect(a[4]).toBeGreaterThanOrEqual(0);
    expect(a[4]).toBeLessThan(WEATHER_TIME_WRAP_SEC);
    expect(a.slice(5)).toEqual([0, 0, 0]);
    pass.setWeatherSurface({ wetness: 0.5, snowCover: 1, precipIntensity: 0 }); // 同值：不重传
    expect(writesOf(h, 'LightingPass.WeatherSurfaceUBO')).toHaveLength(1);
    pass.setWeatherSurface({ wetness: Number.NaN, snowCover: undefined, precipIntensity: Number.POSITIVE_INFINITY });
    ws = writesOf(h, 'LightingPass.WeatherSurfaceUBO');
    expect(ws).toHaveLength(2);
    a = Array.from(ws[1].f32);
    expect(a.slice(0, 3)).toEqual([0, 0, 0]);
    expect(a[3]).toBe(0);
    expect(a.slice(5)).toEqual([0, 0, 0]);
    expect(h.renderPipelines.length).toBe(pipes); // 只写 UBO，不重建管线
    pass.destroy();
    const before = h.writes.length;
    pass.setWeatherSurface({ wetness: 1, snowCover: 1, precipIntensity: 1 }); // destroy 后 no-op
    expect(h.writes.length).toBe(before);
  });

  it('【不变量】全 16 个基础变体（+ 16 PBR 变体）都声明 weatherSurface / 深度绑定且新计算全在缺省关闭的分支内；变体数量不变', () => {
    const base: string[] = [];
    for (const hdr of [false, true]) for (const shadow of [false, true]) for (const cloud of [false, true]) for (const aerial of [false, true]) {
      const src = selectLightingShader(hdr, shadow, cloud, aerial);
      base.push(src);
      // 绑定：组 0 binding 2（所有变体共有组，32 B）+ binding 3（G-Buffer 深度），结构 + 分支缺省闸。
      expect(src).toContain('@group(0) @binding(2) var<uniform> weatherSurface : WeatherSurfaceParams;');
      expect(src).toContain('@group(0) @binding(3) var gWeatherDepth : texture_depth_2d;');
      expect(src).toContain('struct WeatherSurfaceParams {');
      expect(src).toContain('params : vec4<f32>,   // @0  x=wetness y=snowCover z=precipIntensity w=tileIndexX');
      expect(src).toContain('anim   : vec4<f32>,   // @16 x=timeSec y=camRelX z=camRelZ w=tileIndexZ');
      // 缺省闸：反照率助手在 wet = snow = 0 时原样返回；prepare 与后段辐射只在 params.x/y > 0 / gWeatherActive 时进入。
      expect(src).toContain('if (w.x <= 0.0 && w.y <= 0.0) { return base; }');
      expect(src).toContain('if (weatherSurface.params.x > 0.0 || weatherSurface.params.y > 0.0) {\n    weatherSurfacePrepare(normal4.xyz, worldPos4.xyz, in.pos.xy);');
      expect(src).toContain('if (gWeatherActive > 0.5) {\n    color += weatherSurfaceRadiance(normal, viewDir, worldPos);');
      expect(src).toContain('let albedo   = albedo4.rgb;'); // pinned 基色声明不变（天气修正写回 var albedo4）
      expect(src).toContain('albedo4 = vec4<f32>(weatherLitAlbedo(albedoRaw3, normal4.xyz, worldPos4.xyz), albedo4.a);');
      // 湿 / 雪 / 积水公式（波 A 保留 + 波 C 新增）。
      expect(src).toContain('return mix(1.0, 0.62, clamp(wetness, 0.0, 1.0) * (0.35 + 0.65 * smoothstep(0.0, 0.6, up)));');
      expect(src).toContain('return clamp(snowCover * 1.35, 0.0, 1.0) * cover;');
      expect(src).toContain('let relief = clamp(baseLum / 0.30, 0.55, 1.12);');
      expect(src).toContain('a = mix(a, vec3<f32>(0.82, 0.85, 0.90) * relief, gWeatherSnow);');
      expect(src).toContain('a = mix(a, vec3<f32>(0.04, 0.05, 0.06), gWeatherPuddle * 0.85);');
      // W3-R2 → 波 H-R1 → 波 H-R2 prepare：湿掩膜 / 积水（puddleAmount 曲线 0.25–1.0；成片阈值带 [0.42, 0.68] + pudFill 上移、幅度 pudAmp 饱和 = 连续水深 d）/ 只雨门控 / 涟漪 / 溅水门控。
      expect(src).toContain('fn weatherSurfacePrepare(rawNormal: vec3<f32>, rawWorldPos: vec3<f32>, px: vec2<f32>) {');
      expect(src).toContain('let wetMask = wet * (0.35 + 0.65 * smoothstep(0.0, 0.6, up));');
      expect(src).toContain('let pudAmt = smoothstep(WX_PUD_WET_LO, WX_PUD_WET_HI, wet);');
      // 波 H-R2 两段式：pudFill（湿度不足时成片阈值带上移）+ pudAmp（积水幅度饱和）；朝上门控 smoothstep(0.55, 0.90, up) × liquid 与 clamp 不变。
      expect(src).toContain('let pudFill = (1.0 - pudAmt) * WX_PUD_FILL;');
      expect(src).toContain('let pudAmp = smoothstep(0.0, WX_PUD_AMP_SAT, pudAmt);');
      expect(src).toContain('gWeatherPuddle = clamp(pudAmp * smoothstep(WX_PUD_SOLID_LO + pudFill, WX_PUD_SOLID_HI + pudFill, n) * smoothstep(0.55, 0.90, up) * liquid, 0.0, 1.0);');
      expect(src).not.toContain('clamp(pudAmt * smoothstep(WX_PUD_SOLID_LO, WX_PUD_SOLID_HI, n)');   // 旧式（pudAmt 直乘、阈值带不上移）已替换
      // 波 H-R1 水洼形态：分布场 = 跨 tile 64 m 大尺度 + 8 m 中尺度 + 2 m 细碎（权重走 WX_PUD_WGT_*）；微倾 = 8 m 层前向差分梯度投到切平面。
      expect(src).toContain('fn weatherPuddleLarge(l: vec2<f32>, tile: vec2<f32>, tilesPerCell: f32) -> f32 {');
      expect(src).toContain('let cell = floor(tile / tilesPerCell);');
      expect(src).toContain('let f = (tile - cell * tilesPerCell + l / WX_TILE_M) / tilesPerCell;');
      expect(src).toContain('return weatherPuddleLarge(l, tile, WX_PUD_LARGE_TILES) * WX_PUD_WGT_LARGE + nMid * WX_PUD_WGT_MID');
      expect(src).toContain('+ weatherTileVnoise(l, tile, 8.0) * WX_PUD_WGT_SMALL;');
      expect(src).toContain('let nMid = weatherTileVnoise(l, tile, 2.0);');
      expect(src).toContain('let n = weatherPuddleField(l, tile, nMid);');
      expect(src).not.toContain('weatherPuddleField(l, tile);');   // 旧两层签名已替换
      expect(src).toContain('let gx = weatherTileVnoise(l + vec2<f32>(WX_PUD_TILT_STEP_M, 0.0), tile, 2.0) - nMid;');
      expect(src).toContain('let gz = weatherTileVnoise(l + vec2<f32>(0.0, WX_PUD_TILT_STEP_M), tile, 2.0) - nMid;');
      expect(src).toContain('let gTilt = vec3<f32>(gx, 0.0, gz);');
      expect(src).toContain('gWeatherPuddleTilt = gTilt - upTilt * dot(gTilt, upTilt);');
      expect(src).toContain('var<private> gWeatherPuddleTilt : vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);');
      expect(src).toContain('gWeatherPuddle = 0.0;\n  gWeatherPuddleTilt = vec3<f32>(0.0, 0.0, 0.0);\n  gWeatherRipple = vec3<f32>(0.0, 0.0, 0.0);');
      expect(src).toContain('let rainOnly = 1.0 - smoothstep(0.06, 0.25, snowCov);');
      expect(src).toContain('let rippleAmt = clamp(precip * 1.2, 0.0, 1.0) * wet * liquid * rainOnly;');
      expect(src).toContain('if (rippleAmt > 0.0 && distM < WX_RIPPLE_FADE_HI_M) {');
      expect(src).toContain('gWeatherRipple = tang * (rfade * WX_RIPPLE_NORMAL);');
      expect(src).toContain('gWeatherRippleCrest = clamp(max(r2.z, 0.0) * rfade, 0.0, 1.0);');
      expect(src).toContain('let rainGate = clamp(precip * 1.2, 0.0, 1.0) * wet * rainOnly * liquid;');
      expect(src).toContain('if (rainGate > 0.02 && distM < WX_SPLASH_FADE_HI_M) {');
      expect(src).toContain('let distFade = 1.0 - smoothstep(WX_SPLASH_FADE_LO_M, WX_SPLASH_FADE_HI_M, distM);');
      expect(src).toContain('gWeatherSplash = clamp(sp * rainGate * distFade * smoothstep(0.35, 0.80, up), 0.0, 1.0);');
      // 涟漪层返回 vec3（梯度 xy + 有符号环幅 z 供闪点）；溅水格 1.0 m、生命 0.34 s、中心留边不越格。
      expect(src).toContain('fn weatherRippleLayer(l: vec2<f32>, tile: vec2<f32>, cells: f32, time: f32, rate: f32, radiusM: f32) -> vec3<f32> {');
      expect(src).toContain('return vec3<f32>(dir * ring, ring);');
      expect(src).toContain('let cells = 16.0;');
      expect(src).toContain('let center = vec2<f32>(0.36) + 0.28 * vec2<f32>(h2, h3);');
      expect(src).toContain('let R = age * WX_SPLASH_RADIUS;');
      expect(src).toContain('let ring = exp(-u * u) * (1.0 - age);');
      // W3-R2 辐射：湿膜 Blinn 增量（保留）+ 湿膜 Fresnel 天光反射 + 积水反射/宽瓣太阳镜面 + 涟漪闪点 + 溅水加色。
      expect(src).toContain('let eWet = mix(32.0, 180.0, gWeatherWetMask);');
      expect(src).toContain('let kWet = mix(0.3, 1.4, gWeatherWetMask);');
      expect(src).toContain('let gain = pow(ndhW, eWet) * kWet - gGlobeSpecScale * pow(ndh0, 32.0) * 0.3;');
      expect(src).toContain('let pbrAtten = mix(1.0, 0.35, gWeatherPbr);');
      expect(src).toContain('let wetGain = mix(WX_WET_GAIN_LO, WX_WET_GAIN_HI, gWeatherWet);');
      expect(src).toContain('let wetFilm = gWeatherWetMask * (1.0 - gWeatherPuddle) * liquid;');
      expect(src).toContain('let Fw = WX_FILM_F0 + (1.0 - WX_FILM_F0) * pow(1.0 - ndvF, WX_FILM_POW);');
      expect(src).toContain('outC += skyProxy * (gWeatherWetMask * WX_SHEEN_GAIN * liquid * pbrAtten);');   // sheen 不乘 farFade（≈ R1 旧 sheen 量级）
      expect(src).toContain('outC += envW * (Fw * wetFilm * wetGain * WX_FILM_GAIN * gWeatherFarFade * pbrAtten);');
      expect(src).toContain('let F = WX_PUD_F0 + (1.0 - WX_PUD_F0) * pow(1.0 - ndv, WX_PUD_POW);');
      // 波 H-R1 积水辐射：反射法线 nP = normalize(nW + tilt × WX_PUD_TILT)，Fresnel ndv 与反射方向都用 nP；env 再乘天光方向性 sunAz。
      expect(src).toContain('let nP = normalize(nW + gWeatherPuddleTilt * WX_PUD_TILT);');
      expect(src).toContain('let ndv = clamp(dot(nP, viewDir), 0.0, 1.0);');
      expect(src).toContain('let R = reflect(-viewDir, nP);');
      expect(src).toContain('let toSun = -lighting.lights[0].direction.xyz;');
      expect(src).toContain('let Rh = R - upW * dot(R, upW);');
      expect(src).toContain('let Sh = toSun - upW * dot(toSun, upW);');
      expect(src).toContain('if (rhLen > 1e-6 && shLen > 1e-6) {');
      expect(src).toContain('az = max(dot(Rh / rhLen, Sh / shLen), 0.0);');
      expect(src).toContain('let sunAz = 1.0 + WX_PUD_SUN_AZ_GAIN * pow(az, WX_PUD_SUN_AZ_POW);');
      expect(src).toContain('outC += env * (F * gWeatherPuddle * wetGain * WX_PUD_GAIN * gWeatherFarFade * pbrAtten * sunAz);');
      expect(src).not.toContain('outC += env * (F * gWeatherPuddle * wetGain * WX_PUD_GAIN * gWeatherFarFade * pbrAtten);');   // R2 旧式（无 sunAz）已替换
      // 湿膜 (2) 仍用 nW / 旧式；太阳镜面项仍用 nW 且公式未动。
      expect(src).toContain('let envW = weatherEnvColor(reflect(-viewDir, nW), upW);');
      expect(src).toContain('let ndh = max(dot(nW, H), 0.0);');
      expect(src).toContain('sun += pow(ndh, WX_PUD_SUN_POW) * lighting.lights[i].color.rgb * ndl;');
      expect(src).toContain('outC += min(sun * (gWeatherPuddle * WX_PUD_SUN_GAIN * gWeatherFarFade * pbrAtten), vec3<f32>(WX_PUD_SUN_CAP));');
      expect(src).toContain('outC += skyProxy * (gWeatherRippleCrest * WX_RIPPLE_CREST_GAIN * gWeatherFarFade * pbrAtten);');
      expect(src).toContain('outC += (skyProxy * WX_SPLASH_SKY_GAIN + lighting.lights[0].color.rgb * WX_SPLASH_SUN_GAIN) * gWeatherSplash;'); // 溅水自带 22→60 m 淡出，不再乘 farFade
      // R2-far：prepare 写入 gWeatherFarFade（远距只衰减 R2 新增反射类项；湿反照率 / Blinn 光泽 / sheen 不衰减）。
      expect(src).toContain('gWeatherFarFade = mix(1.0, WX_FAR_FLOOR, smoothstep(WX_FAR_FADE_LO_M, WX_FAR_FADE_HI_M, distM));');
      expect(src).toContain('var<private> gWeatherFarFade : f32 = 0.0;');
      // 旧 R1 弱项已移除：天空代理 weatherSkyProxy（去强度灯色方向 × ambientIntensity）在所有变体里。
      expect(src).toContain('fn weatherSkyProxy() -> vec3<f32> {');
      expect(src).toContain('return tint * lighting.lights[0].ambientIntensity;');
      expect(src).not.toContain('wSpec += pow(wNdotH, 220.0)');       // 旧 W2 块不再存在
      expect(src).not.toContain('outC += skyAmb * (gWeatherSplash * 2.6)'); // R1 弱溅水辐射已替换
      expect(src).not.toContain('pow(ndh, 1200.0)');                   // R1 极尖太阳项已换宽瓣 220
      // 环境反射色：AP 变体走 atmAerialColor 并按 proxy 钳幅；非 AP 变体用 proxy × 方向因子（不含 atmAerialColor）。
      if (aerial) {
        expect(src).toContain('let lut = atmAerialColor(dir, upW, normalize(aerialParams.sunDir));');
        expect(src).toContain('let lo = max(proxy * WX_ENV_AP_LO, vec3<f32>(0.02));');
        expect(src).toContain('let hi = max(proxy * WX_ENV_AP_HI, lo + vec3<f32>(0.04));');
        expect(src).toContain('return clamp(lut, lo, hi);');
      } else {
        expect(src).toContain('return weatherSkyProxy() * mix(WX_ENV_HORIZON, WX_ENV_ZENITH, smoothstep(0.0, 0.6, upness));');
        expect(src).not.toContain('atmAerialColor');
      }
    }
    expect(new Set(base).size).toBe(16); // 16 正交组合仍两两不同
    expect(selectLightingShader(false, false, false, false)).toBe(LIGHTING_SHADER);
    expect(selectLightingShader(true, false, false, false)).toBe(LIGHTING_SHADER_HDR);
    // PBR 变体：湿粗糙度 / 积水低粗糙度 + F0 0.02 / 原始采样解码 / 同款 weather 绑定。
    expect(LIGHTING_SHADER).not.toContain('gWeatherPbr = 1.0;');
    const pbr: string[] = [];
    for (const hdr of [false, true]) for (const shadow of [false, true]) for (const cloud of [false, true]) for (const aerial of [false, true]) {
      const src = selectLightingShader(hdr, shadow, cloud, aerial, false, { pbr: true });
      pbr.push(src);
      expect(src).toContain('@group(0) @binding(2) var<uniform> weatherSurface : WeatherSurfaceParams;');
      expect(src).toContain('gWeatherPbr = 1.0;');
      expect(src).toContain('let rWetP = mix(gRoughness, 0.12 + 0.25 * gRoughness, gWeatherWetMask);');
      expect(src).toContain('gRoughness = mix(mix(rWetP, 0.04, gWeatherPuddle), 0.6, gWeatherSnow);');
      // F0：积水处混向 0.02（直射 GGX 与 IBL 两处）；gWeatherPuddle 缺省 0 → mix(…, 0) 精确等于旧 F0。
      expect(src).toContain('let f0 = mix(mix(vec3<f32>(PBR_DIELECTRIC_F0), albedo, gMetallic), vec3<f32>(0.02), gWeatherPuddle);');
      if (aerial) {
        expect(src).toContain('let f0 = mix(mix(vec3<f32>(PBR_DIELECTRIC_F0), albedo, metallic), vec3<f32>(0.02), gWeatherPuddle);');
      }
      expect(src).toContain('albedo = pbrSrgbToLinear(albedoRaw3);');
      expect(src).toContain('  var albedo   = albedo4.rgb;');
    }
    expect(new Set(pbr).size).toBe(16);
    // 锚点漂移守卫仍生效（injectPbrCore 对缺锚点的核心抛错，不静默产出坏 shader）。
    const tailMarker = '  // Tone mapping (Reinhard) — 地表像素跳过（显示色数据直通，见 fs_main isGlobe 注释）';
    const core = LIGHTING_SHADER.slice(0, LIGHTING_SHADER.indexOf(tailMarker));
    expect(core.length).toBeGreaterThan(2000);
    expect(() => injectPbrCore(core)).not.toThrow();
    expect(() => injectPbrCore(core.replace('  let albedo   = albedo4.rgb;', '  let albedo = albedo4.rgb;'))).toThrow(/anchors drifted/);
  });
});

// ── W3（波 C）：打包 / 偏移 / 纯函数曲线 / 每帧动画上传 ───────────────────────────────────

function makeLightingEncoder(): GPUCommandEncoder {
  return {
    beginRenderPass: () => ({ setPipeline: vi.fn(), setBindGroup: vi.fn(), draw: vi.fn(), end: vi.fn() }),
  } as unknown as GPUCommandEncoder;
}

describe('W3 天气地表（波 C）：uniform 打包 / 偏移 / 阈值纯函数 / 每帧动画上传', () => {
  it('【不变量·零值恒等】packWeatherSurface 缺省 / 非法全 0（8 floats）；钳 0..1；时间回绕 [0,4096)；偏移表与 WGSL 一致', () => {
    const zeros = [0, 0, 0, 0, 0, 0, 0, 0];
    expect(Array.from(packWeatherSurface(null))).toEqual(zeros);
    expect(Array.from(packWeatherSurface(undefined))).toEqual(zeros);
    expect(Array.from(packWeatherSurface({ wetness: Number.NaN, snowCover: Infinity, precipIntensity: -3 }))).toEqual(zeros);
    // 时间回绕：5000 s → 904 s（保持 f32 相位精度）；负时间同样回绕到 [0, 4096)。
    expect(Array.from(packWeatherSurface({}, 5000))[4]).toBe(5000 - WEATHER_TIME_WRAP_SEC);
    expect(Array.from(packWeatherSurface({}, -1))[4]).toBe(WEATHER_TIME_WRAP_SEC - 1);
    const a = Array.from(packWeatherSurface(
      { wetness: 0.7, snowCover: 2, precipIntensity: 0.5 }, 12.5,
      { tileX: 3, tileZ: -4, relX: 1e-7, relZ: -2e-7 },
    ));
    expect(a).toEqual([Math.fround(0.7), 1, Math.fround(0.5), 3, 12.5, Math.fround(1e-7), Math.fround(-2e-7), -4]);
    // 偏移：params @0 / anim @16（WGSL struct 行注释与 TS 表一致）。
    expect(WEATHER_SURFACE_OFFSETS).toEqual({ params: 0, anim: 16 });
    expect(WEATHER_SURFACE_UBO_BYTES).toBe(WEATHER_SURFACE_PARAMS_FLOATS * 4);
    expect(LIGHTING_SHADER).toContain('params : vec4<f32>,   // @0  x=wetness y=snowCover z=precipIntensity w=tileIndexX');
    expect(LIGHTING_SHADER).toContain('anim   : vec4<f32>,   // @16 x=timeSec y=camRelX z=camRelZ w=tileIndexZ');
  });

  it('【状态·转移·单调】puddleAmount = smoothstep(0.25, 1.0, wetness)（波 H-R2 重标定）：≤0.25 恒 0、0.625 → 0.5、≥1.0 → 1；drizzle 0.50 < rain 0.85 < heavyRain 1.0 严格递增；反射强度 weatherPuddleAmount·wetGain 随湿度严格递增；两段式 pudFill / pudAmp 语义', () => {
    for (const w of [-1, 0, 0.25]) expect(weatherPuddleAmount(w)).toBe(0);
    for (const w of [1.0, 1.7]) expect(weatherPuddleAmount(w)).toBe(1);
    expect(weatherPuddleAmount(0.625)).toBeCloseTo(0.5, 12);   // 新中点 (0.25 + 1.0) / 2 = 0.625
    expect(weatherPuddleAmount(Number.NaN)).toBe(0);
    let prev = -1;
    for (let w = 0; w <= 1.0001; w += 0.01) {
      const v = weatherPuddleAmount(w);
      expect(v).toBeGreaterThanOrEqual(prev);
      prev = v;
    }
    // 三档预设 wetness（drizzle 0.50 / rain 0.85 / heavyRain 1.0）：积水量严格递增（波 H-R2：0.2593 < 0.8960 < 1；W3-R2 旧式 0.35–0.90 给 0.1826 / 0.9767）。
    const T = WEATHER_SURFACE_TUNING;
    const wetGain = (w: number): number => T.wetGainLo + (T.wetGainHi - T.wetGainLo) * w;
    const reflStrength = (w: number): number => weatherPuddleAmount(w) * wetGain(w);   // 积水反射 ∝ pudAmt × wetGain
    expect(weatherPuddleAmount(0.50)).toBeCloseTo(0.2593, 3);
    expect(weatherPuddleAmount(0.85)).toBeCloseTo(0.8960, 3);
    expect(weatherPuddleAmount(0.50)).toBeLessThan(weatherPuddleAmount(0.85));
    expect(weatherPuddleAmount(0.85)).toBeLessThan(weatherPuddleAmount(1.0));
    expect(reflStrength(0.25)).toBe(0);
    expect(reflStrength(0.50)).toBeCloseTo(0.2399, 3);   // 0.2593 × (0.70 + 0.45 × 0.50) = 0.2593 × 0.925
    expect(reflStrength(0.85)).toBeCloseTo(0.9699, 3);   // 0.8960 × (0.70 + 0.45 × 0.85) = 0.8960 × 1.0825
    expect(reflStrength(0.50)).toBeLessThan(reflStrength(0.85));
    expect(reflStrength(0.85)).toBeLessThan(reflStrength(1.0));
    expect(reflStrength(1.0)).toBeCloseTo(T.wetGainHi, 12);
    for (let w = 0.26; w <= 1.0001; w += 0.02) expect(reflStrength(w)).toBeGreaterThan(reflStrength(w - 0.02));   // 起点 = puddleWetLo + 0.01
    // 波 H-R2 两段式（TS 镜像，WGSL 同式见下方源码钉值）：pudFill = (1 − pudAmt)·puddleFillSpread 抬高成片阈值带；pudAmp = smoothstep(0, puddleAmpSat, pudAmt) 饱和幅度。
    const ss = (a: number, b: number, x: number): number => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
    const pudFill = (w: number): number => (1 - weatherPuddleAmount(w)) * T.puddleFillSpread;
    const pudAmp = (w: number): number => ss(0, T.puddleAmpSat, weatherPuddleAmount(w));
    expect(pudFill(0.85)).toBeCloseTo(0.0624, 4);       // rain：(1 − 0.896) × 0.60 → 成片明显少于暴雨
    expect(pudFill(1.0)).toBe(0);                        // heavyRain：阈值带不上移 → 成片最多
    expect(pudFill(0.50)).toBeCloseTo(0.444, 3);         // drizzle：(1 − 0.2593) × 0.60 → 阈值带 [0.864, 1.124]，只剩零散小洼
    expect(pudFill(0.50)).toBeGreaterThan(pudFill(0.85));
    expect(pudAmp(0.85)).toBe(1);                        // 中雨幅度已饱和（pudAmt 0.896 > puddleAmpSat 0.80）
    expect(pudAmp(1.0)).toBe(1);
    expect(pudAmp(0.50)).toBeCloseTo(0.247, 3);          // 毛毛雨幅度弱
    expect(T.puddleSolidLo + pudFill(1.0)).toBeLessThan(T.puddleSolidLo + pudFill(0.85));
    // 着色器同式（阈值由 WX_* 常量给出）：prepare 门控 + 20 km 预算闸。
    expect(LIGHTING_SHADER).toContain('let pudAmt = smoothstep(WX_PUD_WET_LO, WX_PUD_WET_HI, wet);');
    expect(LIGHTING_SHADER).toContain('if (pudAmt > 0.0 && distM < 20000.0) {');
  });

  it('【状态·不变量·前置条件】rippleStrength = clamp(precip·1.2, 0, 1)·wetness·(1 − smoothstep(0.06, 0.25, snowCover))：precip / wetness = 0 恒 0；snowCover ≥ 0.25（snow 0.6 / blizzard 1.0）严格 0；随降水强度封顶', () => {
    expect(weatherRippleStrength(0, 0.8)).toBe(0);
    expect(weatherRippleStrength(0.6, 0)).toBe(0);
    expect(weatherRippleStrength(0.6, 0.8, 1)).toBe(0);
    expect(weatherRippleStrength(0.6, 0.8, 0.6)).toBe(0);       // snow 预设 snowCover 0.6 → 严格 0（R1 只乘 1−snowCover 仍有余量）
    expect(weatherRippleStrength(0.6, 0.8, 0.25)).toBe(0);
    expect(weatherRippleStrength(1, 1, 0.5)).toBe(0);           // 积雪覆盖 ≥0.25 一律 0
    expect(weatherRippleStrength(0.6, 0.8, 0.155)).toBeCloseTo(0.72 * 0.8 * 0.5, 12); // smoothstep 中点 → rainOnly 0.5
    expect(weatherRippleStrength(0.5, 0.8)).toBeCloseTo(0.6 * 0.8, 12);
    expect(weatherRippleStrength(1.0, 0.8)).toBeCloseTo(0.8, 12);   // 1.2 → 封顶 1
    expect(weatherRippleStrength(3, 1, 0)).toBeCloseTo(1, 12);
    expect(weatherRippleStrength(Number.NaN, 0.8)).toBe(0);
    expect(weatherRippleStrength(0.6, 0.8, Number.NaN)).toBeCloseTo(0.72 * 0.8, 12);    // 非法 snowCover 按 0 → rainOnly 1
    // 着色器同式：rainOnly = 1 − smoothstep(0.06, 0.25, snowCov)，涟漪与溅水共同门控；涟漪 <140 m、溅水 <60 m。
    expect(LIGHTING_SHADER).toContain('let rainOnly = 1.0 - smoothstep(0.06, 0.25, snowCov);');
    expect(LIGHTING_SHADER).toContain('let rippleAmt = clamp(precip * 1.2, 0.0, 1.0) * wet * liquid * rainOnly;');
    expect(LIGHTING_SHADER).toContain('let rainGate = clamp(precip * 1.2, 0.0, 1.0) * wet * rainOnly * liquid;');
    expect(LIGHTING_SHADER).toContain('if (rainGate > 0.02 && distM < WX_SPLASH_FADE_HI_M) {');
    expect(LIGHTING_SHADER).toContain('if (rippleAmt > 0.0 && distM < WX_RIPPLE_FADE_HI_M) {');
  });

  it('【不变量·对账】WEATHER_SURFACE_TUNING 每个数值 ↔ WGSL WX_* 常量字面值逐一相等（两处必须同步）', () => {
    const T = WEATHER_SURFACE_TUNING as Record<string, number>;
    const MAP: [string, string, string][] = [
      ['wetGainLo', 'WX_WET_GAIN_LO', '0.70'], ['wetGainHi', 'WX_WET_GAIN_HI', '1.15'], ['sheenGain', 'WX_SHEEN_GAIN', '0.04'],
      ['filmF0', 'WX_FILM_F0', '0.02'], ['filmPow', 'WX_FILM_POW', '5.0'], ['filmGain', 'WX_FILM_GAIN', '0.38'],
      ['envHorizon', 'WX_ENV_HORIZON', '1.3'], ['envZenith', 'WX_ENV_ZENITH', '1.0'], ['envApLo', 'WX_ENV_AP_LO', '0.75'], ['envApHi', 'WX_ENV_AP_HI', '2.2'],
      ['farFadeLoM', 'WX_FAR_FADE_LO_M', '220.0'], ['farFadeHiM', 'WX_FAR_FADE_HI_M', '1000.0'], ['farFloor', 'WX_FAR_FLOOR', '0.20'],
      ['puddleWetLo', 'WX_PUD_WET_LO', '0.25'], ['puddleWetHi', 'WX_PUD_WET_HI', '1.0'], ['puddleSolidLo', 'WX_PUD_SOLID_LO', '0.42'], ['puddleSolidHi', 'WX_PUD_SOLID_HI', '0.68'],
      // 波 H-R2 两段式新增 2 键（湿度不足时阈值带上移幅度 / 积水幅度饱和点）——同样逐项对账 + 参与变异。
      ['puddleFillSpread', 'WX_PUD_FILL', '0.60'], ['puddleAmpSat', 'WX_PUD_AMP_SAT', '0.80'],
      // 波 H-R1 新增 8 键（水洼形态：大尺度 64 m / 权重 / 微倾 / 太阳方位）——同样逐项对账 + 参与变异。
      ['puddleWgtLarge', 'WX_PUD_WGT_LARGE', '0.50'], ['puddleWgtMid', 'WX_PUD_WGT_MID', '0.35'], ['puddleWgtSmall', 'WX_PUD_WGT_SMALL', '0.15'],
      ['puddleLargeTiles', 'WX_PUD_LARGE_TILES', '4.0'],
      ['puddleTilt', 'WX_PUD_TILT', '0.20'], ['puddleTiltStepM', 'WX_PUD_TILT_STEP_M', '2.0'],
      ['puddleSunAzGain', 'WX_PUD_SUN_AZ_GAIN', '0.45'], ['puddleSunAzPow', 'WX_PUD_SUN_AZ_POW', '1.5'],
      ['puddleF0', 'WX_PUD_F0', '0.05'], ['puddlePow', 'WX_PUD_POW', '4.0'], ['puddleGain', 'WX_PUD_GAIN', '0.70'],
      ['puddleSunPow', 'WX_PUD_SUN_POW', '220.0'], ['puddleSunGain', 'WX_PUD_SUN_GAIN', '4.0'], ['puddleSunCap', 'WX_PUD_SUN_CAP', '0.9'],
      ['rippleNormal', 'WX_RIPPLE_NORMAL', '0.42'], ['rippleCrestGain', 'WX_RIPPLE_CREST_GAIN', '0.30'],
      ['rippleFadeLoM', 'WX_RIPPLE_FADE_LO_M', '40.0'], ['rippleFadeHiM', 'WX_RIPPLE_FADE_HI_M', '140.0'],
      ['rippleRateA', 'WX_RIPPLE_RATE_A', '0.85'], ['rippleRateB', 'WX_RIPPLE_RATE_B', '1.4'], ['rippleRadiusA', 'WX_RIPPLE_RADIUS_A', '0.52'], ['rippleRadiusB', 'WX_RIPPLE_RADIUS_B', '0.30'],
      ['rippleFreq', 'WX_RIPPLE_FREQ', '48.0'], ['rippleDecay', 'WX_RIPPLE_DECAY', '5.5'],
      ['splashPeriodSec', 'WX_SPLASH_PERIOD', '1.0'], ['splashLifeSec', 'WX_SPLASH_LIFE', '0.34'], ['splashRadiusM', 'WX_SPLASH_RADIUS', '0.30'], ['splashWidthM', 'WX_SPLASH_WIDTH', '0.05'],
      ['splashGate', 'WX_SPLASH_GATE', '0.45'], ['splashFadeLoM', 'WX_SPLASH_FADE_LO_M', '22.0'], ['splashFadeHiM', 'WX_SPLASH_FADE_HI_M', '60.0'], ['splashSkyGain', 'WX_SPLASH_SKY_GAIN', '0.34'], ['splashSunGain', 'WX_SPLASH_SUN_GAIN', '0.12'],
    ];
    expect(Object.keys(T).sort()).toEqual(MAP.map((m) => m[0]).sort());   // 调参表无未对账键
    for (const [key, name, lit] of MAP) {
      expect(T[key], key).toBe(Number(lit));
      expect(LIGHTING_SHADER, name).toContain(`const ${name} : f32 = ${lit};`);
    }
    // 关键常量专项（R2 改动的旧值→新值）。
    expect(LIGHTING_SHADER).not.toContain('pow(ndh, 1200.0)');
    expect(T.puddleSunPow).toBe(220);
    expect(T.rippleNormal).toBeGreaterThan(0.11);
    expect(T.splashLifeSec).toBeGreaterThan(0.18);
    expect(T.splashRadiusM).toBeGreaterThan(0.12);
    // 对账表共 52 键（W3-R2 42 键 + 波 H-R1 8 键 + 波 H-R2 2 键）；三权重严格和为 1（±1e-9）；Lo < Hi；largeTiles 为整数 ≥ 1；波 H-R2 两段式常量取值域。
    expect(MAP).toHaveLength(52);
    expect(Object.keys(T)).toHaveLength(52);
    expect(T.puddleFillSpread).toBeGreaterThan(0);       // 波 H-R2 两段式：阈值带上移幅度 > 0
    expect(T.puddleAmpSat).toBeGreaterThan(0);           // 幅度饱和点 ∈ (0, 1]
    expect(T.puddleAmpSat).toBeLessThanOrEqual(1);
    expect(T.puddleWgtLarge + T.puddleWgtMid + T.puddleWgtSmall).toBeCloseTo(1, 9);
    expect(Math.abs(T.puddleWgtLarge + T.puddleWgtMid + T.puddleWgtSmall - 1)).toBeLessThanOrEqual(1e-9);
    expect(T.puddleWgtLarge).toBeGreaterThan(0);
    expect(T.puddleWgtMid).toBeGreaterThan(0);
    expect(T.puddleWgtSmall).toBeGreaterThan(0);
    expect(T.puddleSolidLo).toBeLessThan(T.puddleSolidHi);
    expect(Number.isInteger(T.puddleLargeTiles)).toBe(true);
    expect(T.puddleLargeTiles).toBeGreaterThanOrEqual(1);
    expect(T.puddleTiltStepM).toBeGreaterThan(0);
    expect(T.puddleSunAzPow).toBeGreaterThan(0);
    // 新 WGSL 函数存在；大尺度跨 tile 取值走 weatherTileHash(cell + {0,1})；干燥早退 / 20 km 闸 / 只改积水项的边界文本未被破坏。
    expect(LIGHTING_SHADER).toContain('fn weatherPuddleLarge(');
    expect(LIGHTING_SHADER).toContain('fn weatherPuddleField(l: vec2<f32>, tile: vec2<f32>, nMid: f32) -> f32 {');
    expect(LIGHTING_SHADER).toContain('let a = weatherTileHash(cell);');
    const largeFn = LIGHTING_SHADER.slice(LIGHTING_SHADER.indexOf('fn weatherPuddleLarge('), LIGHTING_SHADER.indexOf('fn weatherPuddleLarge(') + 700);
    for (const corner of ['weatherTileHash(cell + vec2<f32>(1.0, 0.0))', 'weatherTileHash(cell + vec2<f32>(0.0, 1.0))', 'weatherTileHash(cell + vec2<f32>(1.0, 1.0))']) {
      expect(largeFn).toContain(corner);
    }
    expect(LIGHTING_SHADER).toContain('if (w.x <= 0.0 && w.y <= 0.0) { return base; }');     // 干燥早退（albedo）
    expect(LIGHTING_SHADER).toContain('if (dot(rawNormal, rawNormal) < 0.5) { return; }');     // prepare 早退（unlit）
    expect(LIGHTING_SHADER).toContain('if (pudAmt > 0.0 && distM < 20000.0) {');               // 积水分支门控（所有新计算都在其内）
    expect(LIGHTING_SHADER).toContain('gWeatherSplash = clamp(sp * rainGate * distFade * smoothstep(0.35, 0.80, up), 0.0, 1.0);');   // 溅水未动
  });

  it('【活动性·边界·零值恒等】溅水环：0→0.30 m 线性扩散并淡出、生命 0.34 s（~120 ms 采样可连拍 ≥2 帧）、1.0 m 格内不裁成方形、55% 格可触发；干/雪门控为 0', () => {
    const T = WEATHER_SURFACE_TUNING;
    const Rmax = T.splashRadiusM; const W = T.splashWidthM;
    // 半径随 age 线性扩散：匀速，严格递增；淡出因子 (1−age) 严格递减 → 生灭过程。
    const Rs = [0.1, 0.3, 0.5, 0.7, 0.9].map((age) => age * Rmax);
    expect(Rs[0]).toBeGreaterThan(0); expect(Rs[Rs.length - 1]).toBeLessThan(Rmax);
    for (let i = 1; i < Rs.length; i++) expect(Rs[i]).toBeGreaterThan(Rs[i - 1]);
    expect(Rs[4] - Rs[3]).toBeCloseTo(Rs[1] - Rs[0], 12);
    const ringPeak = (dist: number, age: number): number => Math.exp(-(((dist - age * Rmax) / W) ** 2)) * (1 - age);
    expect(ringPeak(0.15, 0.5)).toBeGreaterThan(ringPeak(0.15 + 0.09, 0.5));   // 离开环脊 → 变暗
    expect(ringPeak(0.15, 0.5)).toBeGreaterThan(ringPeak(0.15, 0.9));         // 同龄更大半径以外…同点随时间淡出
    // ~120 ms 采样：生命 0.34 s 内可采到 2 个以上不同相位（半径不同）→ 检查方密采能看到扩张过程。
    expect(T.splashLifeSec / 0.12).toBeGreaterThanOrEqual(2.5);
    expect(T.splashPeriodSec).toBeGreaterThan(T.splashLifeSec);
    // 1.0 m 格（16 m tile / 16 格）：中心 ∈ [0.36, 0.64]；环（含高斯尾）在格边界处的泄漏 < 0.006 峰值（不可见）。
    const cellM = WEATHER_TILE_M / 16;
    expect(cellM).toBe(1.0);
    expect(LIGHTING_SHADER).toContain('let cells = 16.0;');
    expect(LIGHTING_SHADER).toContain('let center = vec2<f32>(0.36) + 0.28 * vec2<f32>(h2, h3);');
    let maxEdgeLeak = 0;
    for (let age = 0; age < 1; age += 0.01) {
      for (const center of [0.36, 0.64]) {
        const edge = center <= 0.5 ? center : cellM - center;     // 中心到最近格边的距离
        maxEdgeLeak = Math.max(maxEdgeLeak, Math.exp(-(((edge - age * Rmax) / W) ** 2)) * (1 - age));
      }
    }
    expect(maxEdgeLeak).toBeLessThan(0.006);
    expect(Rmax).toBeLessThan(cellM);                             // 环半径 < 格宽 → 单环可完整落在格内
    // 同时存在的环：格可触发比例 (1−gate) × 占空 life/period。
    const activeFrac = (1 - T.splashGate) * (T.splashLifeSec / T.splashPeriodSec);
    expect(activeFrac).toBeGreaterThan(0.1); expect(activeFrac).toBeLessThan(0.3);
    // 零值 / 雪景严格恒等：干（wetness=0）→ prepare 不进；雪（snowCover ≥ 0.25）→ rainOnly = 0 → 溅水 / 涟漪闪点强度 ×0；
    // 辐射端两项都包在 >0.0 分支里，模块变量初值 0 → 贡献精确 0。
    expect(LIGHTING_SHADER).toContain('var<private> gWeatherRippleCrest : f32 = 0.0;');
    expect(LIGHTING_SHADER).toContain('if (gWeatherRippleCrest > 0.0) {');
    expect(LIGHTING_SHADER).toContain('if (gWeatherSplash > 0.0) {');
    expect(weatherRippleStrength(1, 1, 0.6)).toBe(0);
    expect(weatherRippleStrength(1, 1, 1)).toBe(0);
    expect(weatherRippleStrength(1, 0, 0)).toBe(0);
    // 近场淡出：溅水 22→60 m、涟漪 40→140 m（不再用 R1 的 22 m 硬截断 / 420 m 亚像素环）。
    expect(T.splashFadeLoM).toBe(22); expect(T.splashFadeHiM).toBe(60);
    expect(T.rippleFadeLoM).toBe(40); expect(T.rippleFadeHiM).toBe(140);
    expect(LIGHTING_SHADER).toContain('let distFade = 1.0 - smoothstep(WX_SPLASH_FADE_LO_M, WX_SPLASH_FADE_HI_M, distM);');
  });

  it('【不变量·单调·边界】farFade = mix(1, floor, smoothstep(220, 1000, distM))：近景 / A60 ROI / C12 全强、远眺（≥1 km）落到 0.20、单调不增；只衰减 R2 新增反射类项', () => {
    const T = WEATHER_SURFACE_TUNING;
    const farFade = (d: number): number => {
      const t = Math.min(Math.max((d - T.farFadeLoM) / (T.farFadeHiM - T.farFadeLoM), 0), 1);
      return 1 + (T.farFloor - 1) * (t * t * (3 - 2 * t));
    };
    expect(T.farFadeLoM).toBe(220); expect(T.farFadeHiM).toBe(1000); expect(T.farFloor).toBe(0.20);
    expect(farFade(0)).toBe(1);
    expect(farFade(10)).toBe(1);            // C12 近景（10–60 m）
    expect(farFade(90)).toBe(1);            // ground 视角
    expect(farFade(220)).toBe(1);           // A60 ROI 近端
    expect(farFade(222)).toBeGreaterThan(0.9999);  // A60 ROI 远端（222 m）几乎不动 → localHi / hi8 不掉
    expect(farFade(222) - 1).toBeGreaterThan(-1e-4);
    expect(farFade(500)).toBeCloseTo(0.7647, 3);   // 中距开始渐隐
    expect(farFade(1000)).toBeCloseTo(0.20, 12);   // 远眺起点即落底
    expect(farFade(5000)).toBeCloseTo(0.20, 12);   // far 机位地面 5–36 km 全落底（保留 20%）
    expect(farFade(36000)).toBeCloseTo(0.20, 12);
    let prev = 2;
    for (let d = 0; d <= 2000; d += 37) { const v = farFade(d); expect(v).toBeLessThanOrEqual(prev); expect(v).toBeGreaterThanOrEqual(T.farFloor - 1e-12); prev = v; }
    // 落底后远眺新增反射只余 20%：R2 实测 far 增量 thunder gnd +17.1 灰 / rain 新增项约 +8.4 灰 → 预计残 +3.4 / +1.7 灰。
    expect(T.farFloor * 17.1).toBeLessThan(3.5);
    expect(T.farFloor * 8.4).toBeLessThan(1.7);
    // 乘到了哪几项：湿膜 Fresnel / 积水 env / 积水太阳 / 波峰闪点 各恰一次；湿反照率、sheen、溅水不乘。
    const src = LIGHTING_SHADER;
    const hits = src.split('* gWeatherFarFade * pbrAtten').length - 1;
    expect(hits).toBe(4);                                   // envW 湿膜 / env 积水 / sun 太阳 / crest 闪点 各恰一次
    expect(src).toContain('outC += skyProxy * (gWeatherRippleCrest * WX_RIPPLE_CREST_GAIN * gWeatherFarFade * pbrAtten);');
    expect(src).not.toContain('WX_FILM_GAIN * pbrAtten');  // 不带 farFade 的旧式已不存在
    expect(src).not.toContain('WX_PUD_GAIN * pbrAtten');
    expect(src).toContain('a = mix(a, vec3<f32>(0.04, 0.05, 0.06), gWeatherPuddle * 0.85);'); // 积水反照率公式未变、未被衰减
    expect(src).toContain('outC += skyProxy * (gWeatherWetMask * WX_SHEEN_GAIN * liquid * pbrAtten);');
    expect(src).toContain('outC += (skyProxy * WX_SPLASH_SKY_GAIN + lighting.lights[0].color.rgb * WX_SPLASH_SUN_GAIN) * gWeatherSplash;');
    // 零值恒等不受影响：farFade 只在 gWeatherActive 分支里的 radiance 被读、初值 0；干湿不进 prepare 时 radiance 不调用。
    expect(src).toContain('if (gWeatherActive > 0.5) {\n    color += weatherSurfaceRadiance(normal, viewDir, worldPos);');
  });

  it('【后置条件】weatherTileAnchor：tile 索引为整数、rel ∈ [0, tile)、tile·tileNorm + rel 还原相机位置（含负坐标 / 大坐标）', () => {
    const tileNorm = WEATHER_TILE_M / 6378137.0;
    for (const [x, z] of [[0.5, 0.4], [-0.31, 0.77], [0.123456789, -0.987654321], [0, 0], [1e-9, -1e-9]]) {
      const a = weatherTileAnchor(x, z);
      expect(Number.isInteger(a.tileX)).toBe(true);
      expect(Number.isInteger(a.tileZ)).toBe(true);
      expect(a.relX).toBeGreaterThanOrEqual(0);
      expect(a.relX).toBeLessThan(tileNorm);
      expect(a.relZ).toBeGreaterThanOrEqual(0);
      expect(a.relZ).toBeLessThan(tileNorm);
      expect(a.tileX * tileNorm + a.relX).toBeCloseTo(x, 15);
      expect(a.tileZ * tileNorm + a.relZ).toBeCloseTo(z, 15);
    }
    expect(weatherTileAnchor(Number.NaN, Number.POSITIVE_INFINITY)).toEqual({ tileX: 0, tileZ: 0, relX: 0, relZ: 0 });
  });

  it('【活性】激活期间 execute 每帧重传 WeatherSurface（时间非降 + 相机 tile 锚点随 updateCamera）；未激活时 execute 0 次上传', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.prepare();
    const enc = makeLightingEncoder();
    pass.execute(enc, {} as GPUTextureView, 1.0); // 未激活：不写天气 UBO
    expect(writesOf(h, 'LightingPass.WeatherSurfaceUBO')).toHaveLength(0);
    const cam = new Camera();
    cam.position = new Cartesian3(0.5, 0.4, 0.77);
    cam.direction = new Cartesian3(0, 0, -1);
    cam.up = new Cartesian3(0, 1, 0);
    pass.updateCamera(cam);
    const anchor = weatherTileAnchor(cam.position.x, cam.position.z);
    pass.setWeatherSurface({ wetness: 0.6, snowCover: 0, precipIntensity: 0.5 });
    const before = writesOf(h, 'LightingPass.WeatherSurfaceUBO').length;
    pass.execute(enc, {} as GPUTextureView, 1.0);
    pass.execute(enc, {} as GPUTextureView, 2.0);
    const ws = writesOf(h, 'LightingPass.WeatherSurfaceUBO');
    expect(ws.length).toBe(before + 2); // 每帧一次
    const f1 = Array.from(ws[ws.length - 2].f32);
    const f2 = Array.from(ws[ws.length - 1].f32);
    for (const f of [f1, f2]) {
      expect(f.slice(0, 3)).toEqual([Math.fround(0.6), 0, Math.fround(0.5)]);
      expect(f[3]).toBe(anchor.tileX);   // params.w = tileIndexX
      expect(f[7]).toBe(anchor.tileZ);   // anim.w  = tileIndexZ
      expect(f[5]).toBe(Math.fround(anchor.relX)); // anim.y = camRelX
      expect(f[6]).toBe(Math.fround(anchor.relZ)); // anim.z = camRelZ
    }
    expect(f2[4]).toBeGreaterThanOrEqual(f1[4]); // 动画时间非降
    pass.setWeatherSurface({ wetness: 0, snowCover: 0, precipIntensity: 0 });
    const after = writesOf(h, 'LightingPass.WeatherSurfaceUBO').length;
    pass.execute(enc, {} as GPUTextureView, 3.0);
    expect(writesOf(h, 'LightingPass.WeatherSurfaceUBO')).toHaveLength(after); // 回到未激活：不再上传
  });

  it('【转移·后置条件】resize：只立即新建 BG1；下次 execute 才用新 G-Buffer 的 depthView 重建 BG0（binding 3 换新），之后不再重建', () => {
    const h = makeHarness();
    const gbOld = makeGBufferFake();
    const pass = new LightingPass(h.ctx, gbOld, 'bgra8unorm');
    pass.prepare();
    const bg0Old = h.bgs.filter((b) => b.label === 'Lighting.BG0').pop()!;
    expect(bg0Old.entries.find((e) => e.binding === 3)!.resource).toBe(gbOld.textures.depthView);
    // Scene.resize 顺序：GBufferPass 先换新纹理，再转发 LightingPass.resize
    const gbNew = makeGBufferFake();
    (pass as unknown as { _gbufferPass: GBufferPass })._gbufferPass = gbNew;
    let before = h.bgs.length;
    pass.resize(1920, 1080);
    expect(h.bgs.slice(before).map((b) => b.label)).toEqual(['Lighting.BG1']); // resize 本身只新建 G-Buffer 组
    pass.execute(makeLightingEncoder(), {} as GPUTextureView, 1.0);
    const created = h.bgs.slice(before);
    expect(created.map((b) => b.label)).toEqual(['Lighting.BG1', 'Lighting.BG0']);
    const bg0New = created[1];
    expect(bg0New.entries.find((e) => e.binding === 3)!.resource).toBe(gbNew.textures.depthView);
    expect(bg0New.entries.find((e) => e.binding === 3)!.resource).not.toBe(gbOld.textures.depthView);
    before = h.bgs.length;
    pass.execute(makeLightingEncoder(), {} as GPUTextureView, 2.0); // 稳态：不再重建任何 bind group
    expect(h.bgs.length).toBe(before);
  });
});

// ── F7：Weather 粒子（maxCount 选项 / 增强 alpha / 暴雪吹雪条带）──────────────────────────

function makeWeatherCamera(): Camera {
  const cam = new Camera();
  cam.position = new Cartesian3(0.5, 0.4, 0.77); // 非极轴位置：ENU 基非退化
  cam.direction = new Cartesian3(0, 0, -1);
  cam.up = new Cartesian3(0, 1, 0);
  return cam;
}

function makeEncoder(): { encoder: GPUCommandEncoder; draws: { count: number; instances: number }[] } {
  const draws: { count: number; instances: number }[] = [];
  const encoder = {
    beginRenderPass: () => ({
      setPipeline: vi.fn(), setVertexBuffer: vi.fn(), setBindGroup: vi.fn(),
      draw: (count: number, instances: number) => draws.push({ count, instances }),
      end: vi.fn(),
    }),
  } as unknown as GPUCommandEncoder;
  return { encoder, draws };
}

/** 实例化并跑一帧，返回该帧上传的 WeatherParams（WEATHER_PARAMS_FLOATS 个 float）与 draw 记录。 */
function runWeatherFrame(
  opts: { type: 'rain' | 'snow'; maxCount?: number; sizeScale?: number },
  setup?: (w: Weather) => void,
): { f32: Float32Array; draws: { count: number; instances: number }[]; h: Harness } {
  const h = makeHarness();
  const w = new Weather(h.ctx, { type: opts.type, intensity: 1, sizeScale: opts.sizeScale ?? 1, ...(opts.maxCount !== undefined ? { maxCount: opts.maxCount } : {}) });
  setup?.(w);
  w.setCamera(makeWeatherCamera());
  w.setDepthView({ label: 'depth' } as unknown as GPUTextureView);
  const { encoder, draws } = makeEncoder();
  w.execute(encoder, { label: 'target' } as unknown as GPUTextureView, 1.0);
  const list = writesOf(h, `Weather(${opts.type}).Params`);
  const f32 = list[list.length - 1]!.f32;
  return { f32, draws, h };
}

describe('F7 Weather（maxCount 缺省 20000/8000；增强观感只在传 maxCount 时开启 → 12/90 页逐位不变）', () => {
  it('【状态·前置条件】缺省实例上限雨 20000 / 雪 8000；传 maxCount 用新值（种子缓冲 16 B/实例 + draw 实例数一致）', () => {
    const rain = runWeatherFrame({ type: 'rain' });
    expect(rain.h.buffers.find((b) => b.label === 'Weather(rain).Seeds')!.size).toBe(20000 * 16);
    expect(rain.draws).toEqual([{ count: 4, instances: 20000 }]);
    const snow = runWeatherFrame({ type: 'snow' });
    expect(snow.h.buffers.find((b) => b.label === 'Weather(snow).Seeds')!.size).toBe(8000 * 16);
    expect(snow.draws).toEqual([{ count: 4, instances: 8000 }]);
    const bigRain = runWeatherFrame({ type: 'rain', maxCount: 40000 });
    expect(bigRain.h.buffers.find((b) => b.label === 'Weather(rain).Seeds')!.size).toBe(40000 * 16);
    expect(bigRain.draws).toEqual([{ count: 4, instances: 40000 }]);
    const bigSnow = runWeatherFrame({ type: 'snow', maxCount: 16000 });
    expect(bigSnow.h.buffers.find((b) => b.label === 'Weather(snow).Seeds')!.size).toBe(16000 * 16);
    expect(bigSnow.draws).toEqual([{ count: 4, instances: 16000 }]);
  });

  it('【不变量·转移】缺省 alpha / look 沿用旧常量（雨 0.35、雪 0.8、look.x = 1）；传 maxCount 才切到 0.34 / 0.9', () => {
    expect(runWeatherFrame({ type: 'rain' }).f32[45]).toBe(Math.fround(0.35));
    expect(runWeatherFrame({ type: 'snow' }).f32[45]).toBe(Math.fround(0.8));
    expect(runWeatherFrame({ type: 'rain', maxCount: 32000 }).f32[45]).toBe(Math.fround(0.34));
    expect(runWeatherFrame({ type: 'snow', maxCount: 16000 }).f32[45]).toBe(Math.fround(0.9));
    // look 槽（@224 起 4 floats）：缺省 = (1, 0, 0, 0)（拉伸关闭）。
    expect(Array.from(runWeatherFrame({ type: 'snow' }).f32.subarray(56, 60))).toEqual([1, 0, 0, 0]);
    expect(Array.from(runWeatherFrame({ type: 'rain', maxCount: 40000 }).f32.subarray(56, 60))).toEqual([1, 0, 0, 0]);
  });

  it('【不变量·F7 R3】增强雨丝粗细与长度解耦：长度 0.54×sizeScale、粗细封顶 0.06×3=0.18 m（细长 48:1）；旧路径仍 0.06×sizeScale，雪尺寸不变', () => {
    const ES = Camera.EARTH_SCALE;
    const m2u = 1 / ES;
    const fast = runWeatherFrame({ type: 'rain', maxCount: 32000, sizeScale: 16 });
    // f32[42] = streakLen（归一化），f32[44] = elementSize（雨丝粗细，归一化）。
    expect(fast.f32[42]).toBe(Math.fround(9.0 * 0.06 * 16 * m2u));   // 8.64 m 长
    expect(fast.f32[44]).toBe(Math.fround(0.06 * 3 * m2u));           // 0.18 m 宽（R3：0.24 m 孤立域长宽比中位仅 7.7）
    expect(fast.f32[42] / fast.f32[44]).toBeGreaterThan(47);          // 长宽比 ≈ 48:1
    expect(fast.f32[42] / fast.f32[44]).toBeLessThan(49);
    // 旧路径（不传 maxCount）：粗细仍随 sizeScale（0.06×16 = 0.96 m）→ 12 页零回归。
    const legacy = runWeatherFrame({ type: 'rain', sizeScale: 16 });
    expect(legacy.f32[44]).toBe(Math.fround(0.06 * 16 * m2u));
    expect(legacy.f32[42]).toBe(Math.fround(9.0 * 0.06 * 16 * m2u));
    // 雪：增强路径尺寸不变（0.1×sizeScale = 1.2 m），只改 alpha / 条带。
    const snow = runWeatherFrame({ type: 'snow', maxCount: 16000, sizeScale: 12 });
    expect(snow.f32[44]).toBe(Math.fround(0.1 * 12 * m2u));
    expect(snow.f32[42]).toBe(0); // 雪无 streak 长度
  });

  it('【转移·后置条件】暴雪 / 强风（≥ 9 m/s）且增强雪才拉伸 2–4 倍并携带水平风盒局部方向；旧路径与雨恒不拉', () => {
    const legacy = runWeatherFrame({ type: 'snow' }, (w) => w.setWind({ dirDeg: 90, speedMs: 18 }));
    expect(legacy.f32[56]).toBe(1); // 不传 maxCount：旧路径
    const rain = runWeatherFrame({ type: 'rain', maxCount: 40000 }, (w) => w.setWind({ dirDeg: 90, speedMs: 18 }));
    expect(rain.f32[56]).toBe(1); // 雨不拉条带
    const weak = runWeatherFrame({ type: 'snow', maxCount: 16000 }, (w) => w.setWind({ dirDeg: 90, speedMs: 8.9 }));
    expect(weak.f32[56]).toBe(1); // 低于阈值
    const at9 = runWeatherFrame({ type: 'snow', maxCount: 16000 }, (w) => w.setWind({ dirDeg: 90, speedMs: 9 }));
    expect(at9.f32[56]).toBeCloseTo(2, 6);
    const at21 = runWeatherFrame({ type: 'snow', maxCount: 16000 }, (w) => w.setWind({ dirDeg: 90, speedMs: 21 }));
    expect(at21.f32[56]).toBeCloseTo(4, 6);
    // 水平风方向（盒局部轴）为单位向量（在 0.5–1 之间，含相机轴投影）。
    const len = Math.hypot(at21.f32[57], at21.f32[58], at21.f32[59]);
    expect(len).toBeCloseTo(1, 5);
    expect(at9.f32[45]).toBe(Math.fround(0.9));
  });

  it('【前置条件·后置条件·F7 R4】view vec4 @240：只有增强雨写 viewport(W,H)+view.w=1；旧路径与雪恒 0（旧 vs_rain 逐位不变）', () => {
    const enhRain = runWeatherFrame({ type: 'rain', maxCount: 32000 });
    // 长度跟随 Weather.ts 导出的槽位数常量（末尾追加新槽时不再钉死数字）；view 槽固定在 60..63。
    expect(enhRain.f32.length).toBe(WEATHER_PARAMS_FLOATS);
    expect(Array.from(enhRain.f32.subarray(60, 64))).toEqual([64, 64, 0, 1]); // harness 视口 64×64
    expect(Array.from(runWeatherFrame({ type: 'rain' }).f32.subarray(60, 64))).toEqual([0, 0, 0, 0]);
    expect(Array.from(runWeatherFrame({ type: 'snow', maxCount: 16000 }).f32.subarray(60, 64))).toEqual([0, 0, 0, 0]);
    expect(Array.from(runWeatherFrame({ type: 'snow' }).f32.subarray(60, 64))).toEqual([0, 0, 0, 0]);
  });

  it('【不变量·WGSL】WeatherShader：look/view 追加在末尾；屏幕空间定尺雨丝仅增强路径；旧路径表达式逐字保留', () => {
    const ws = WEATHER_SHADER;
    expect(ws).toContain('look      : vec4<f32>,     // 224');
    expect(ws).toContain('view      : vec4<f32>,     // 240  xy = 视口像素尺寸 (W, H)，z 预留，w = 屏幕空间雨丝开关（增强 = 1）');
    expect(ws).toContain('var p = world + (side * corner.x + upAx * corner.y) * half;');
    expect(ws).toContain('if (P.look.x > 1.0) {');
    expect(ws).toContain('p = world + along * (corner.x * half * stretch) + across * (corner.y * half * inverseSqrt(stretch));');
    // 旧 WGSL 表达式仍在（缺省路径逐字不变）。
    expect(ws).toContain('off.y = wmod(off.y - t * P.motion.x, size.y);');
    expect(ws).toContain('if (P.tint.w > 0.5) {');
    // W2-R4b：增强雨屏幕空间定尺（view.w > 0.5 分支）：像素方向 / 线长 clamp(…,30,64)·pxScale×(0.75–1.25) / 线宽 1.25·pxScale；
    // 每实例长度与亮度随机（rainHash(seed)）；旧 vs_rain 原文保留，旧路径 alphaScale 恒 1.0。
    expect(ws).toContain('const RAIN_PX_WIDTH: f32 = 1.25;');
    expect(ws).toContain('const RAIN_PX_LEN_MIN: f32 = 30.0;');
    expect(ws).toContain('const RAIN_PX_LEN_MAX: f32 = 64.0;');
    expect(ws).toContain('const RAIN_PX_LEN_JITTER_LO: f32 = 0.75;');
    expect(ws).toContain('const RAIN_PX_LEN_JITTER_HI: f32 = 1.25;');
    expect(ws).toContain('const RAIN_PX_ALPHA_JITTER_LO: f32 = 0.70;');
    expect(ws).toContain('const RAIN_PX_ALPHA_JITTER_HI: f32 = 1.00;');
    expect(ws).toContain('fn rainHash(v : f32) -> f32 {');
    expect(ws).toContain('let rndLen  = rainHash(seed.w * 61.0 + seed.x * 13.7);');
    expect(ws).toContain('let rndAlpha = rainHash(seed.y * 47.0 + seed.z * 29.3 + 5.0);');
    expect(ws).toContain('let pxScale = clamp(P.view.y / 720.0, 0.75, 2.5);');
    expect(ws).toContain('let lenPx  = clamp(lenRaw, RAIN_PX_LEN_MIN * pxScale, RAIN_PX_LEN_MAX * pxScale)\n               * mix(RAIN_PX_LEN_JITTER_LO, RAIN_PX_LEN_JITTER_HI, rndLen);');
    expect(ws).toContain('let wPx    = RAIN_PX_WIDTH * pxScale;');
    expect(ws).toContain('let offPx  = dirPx * (corner.y * lenPx * 0.5) + perpPx * (corner.x * wPx * 0.5);');
    expect(ws).toContain('outS.alphaScale = mix(RAIN_PX_ALPHA_JITTER_LO, RAIN_PX_ALPHA_JITTER_HI, rndAlpha);');
    // 入口点 IO：VSOut 的 location(3) flat 与 fs_rain / fs_snow 逐项一致；旧路径 / 雪恒 1.0（×1.0 逐位不变）。
    expect(ws).toContain('@location(3) @interpolate(flat) alphaScale : f32,');
    expect(ws.split('@location(3) @interpolate(flat) alphaScale : f32').length - 1).toBe(3); // VSOut + fs_rain + fs_snow
    expect(ws).toContain('out.alphaScale = 1.0; // 旧路径：无每实例亮度差异（fs 里 ×1.0 逐位不变）');
    expect(ws).toContain('out.alphaScale = 1.0; // 雪：保持现 billboard 方案（R3 已过），无每实例亮度差异');
    expect(ws).toContain('var k = P.style.y * fade * edgeFade * alphaScale;');
    expect(ws).toContain('if (P.view.w > 0.5) {');
    expect(ws).toContain('let halfVp = max(P.view.xy, vec2<f32>(1.0, 1.0)) * 0.5;');
    expect(ws).toContain('let dirRaw = (n1 - n0) * halfVp;');
    expect(ws).toContain('let dirPx  = select(vec2<f32>(0.0, -1.0), dirRaw / max(lenRaw, 1e-4), okW && lenRaw > 1e-3);');
    expect(ws).toContain('outS.pos    = vec4<f32>(ndcS * max(c0.w, 1e-6), c0.z, max(c0.w, 1e-6));');
    expect(ws).toContain('var vel : vec3<f32> = vec3<f32>(0.0, -1.0, 0.0);');
    expect(ws).toContain('let p = world + vel * (corner.y * halfLen) + side * (corner.x * halfW);');
    expect(ws).toContain('if (P.style.w > P.style.z) {');
    expect(ws).toContain('return vec4<f32>(P.tint.rgb, k);');
    expect(ws).toContain('return vec4<f32>(P.tint.rgb, alpha);');
    // 拉伸分支位于 vs_snow 内、缺省 fallback p 之后、vs_snow 输出之前。
    // 注意：`out.pos = P.viewProj * vec4<f32>(p, 1.0);` 在 vs_rain 里也出现一次（且在 vs_snow 之前）——
    // 必须在 vs_snow 切片内比较，不能用全串首个 indexOf。
    // W2-R2 增强雪屏幕尺寸封顶（仅 alpha > 0.85 的增强雪进分支；缺省雪 0.8 不进 → 逐位不变）。
    expect(ws).toContain('var half  = P.style.x * 0.5;                       // flake radius');
    expect(ws).toContain('if (P.style.y > 0.85) {');
    expect(ws).toContain('let snowCapDistM = 55.0 / 6378137.0;');
    expect(ws).toContain('half = half * min(1.0, snowCamDist / snowCapDistM);');
    const snowStart = ws.indexOf('fn vs_snow(');
    expect(snowStart).toBeGreaterThan(0);
    const snowSrc = ws.slice(snowStart);
    const lookIdx = snowSrc.indexOf('if (P.look.x > 1.0) {');
    expect(lookIdx).toBeGreaterThan(snowSrc.indexOf('var p = world + (side * corner.x'));
    expect(lookIdx).toBeLessThan(snowSrc.indexOf('out.pos    = P.viewProj * vec4<f32>(p, 1.0);'));
    // look / view 依次追加在 wind(208) 之后（view 占 240..255 不变）；波 C 的 W4 在其后（256 起）再追加新槽，
    // 故这里只钉到 view 行，不再要求它是结构体最后一个成员。
    expect(ws).toMatch(/wind\s+: vec4<f32>,\s+\/\/ 208[^\n]*\n\s+look\s+: vec4<f32>,\s+\/\/ 224[^\n]*\n\s+view\s+: vec4<f32>,\s+\/\/ 240[^\n]*\n/);
  });
});
