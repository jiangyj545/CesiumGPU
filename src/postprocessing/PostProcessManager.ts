import { RenderTexture } from '../renderer/RenderTexture';
import type { Camera } from '../scene/Camera';
import { SunPosition } from '../scene/SunPosition';
import { JulianDate } from '../math/JulianDate';
import {
  DEFAULT_EXPOSURE,
  defaultPostProcessConfig,
  FXAA_DEFAULTS,
  sanitizeBloomParams,
  sanitizeFxaaParams,
  sanitizeGhostCount,
  sanitizeGodRaysParams,
  validatePostProcessConfig,
} from './PostProcessConfig';
import type { BloomParams, FxaaParams, GodRaysParams, LensFlareParams, PostProcessConfig, ToneMappingMode } from './PostProcessConfig';
import { BrightPass } from './passes/BrightPass';
import { DownsamplePass } from './passes/DownsamplePass';
import { UpsamplePass } from './passes/UpsamplePass';
import { CompositePass } from './passes/CompositePass';
import type { CompositeFrameParams } from './passes/CompositePass';
import { ToneMappingPass } from './passes/ToneMappingPass';
import { GodRaysPass } from './passes/GodRaysPass';
import { FxaaPass } from './FxaaPass';
import { createProceduralDirtTexture } from './DirtTexture';

/** 太阳投影屏外判定的 NDC 边界（任务约定 |ndc| > 1.3 跳过 flare）。 */
const SUN_NDC_MARGIN = 1.3;

/** god rays 屏外余晖放宽边界：|ndc| 1→2.0 线性衰减，太阳刚出画时余晖仍在。 */
const GODRAYS_SUN_NDC_MARGIN = 2.0;

/** 太阳方向覆盖的最小长度（短于此视为零向量 → 清空覆盖；与 UnderwaterFog.setSunDirection 同阈值）。 */
const SUN_DIR_MIN_LENGTH = 1e-6;

/**
 * 屏外判定闭边界容差：|ndc| = margin 视为“在边界内”，但 f64 投影舍入会让恰好落在边界的
 * 方向算出 margin×(1+几 ulp)（如 1.5·0.8/0.6 = 2.0000000000000004 > 2.0）。加 1e-9 容差后
 * 闭边界真正成立；真正的屏外（|ndc| 超出 margin 超过 1e-9）仍返回 null。
 */
const SUN_NDC_EPSILON = 1e-9;

/** 中间 RT 格式（Manager 自持管线，格式自洽，不与场景管线冲突）。 */
const INTERNAL_FORMAT: GPUTextureFormat = 'rgba16float';

export type { PostProcessConfig, ToneMappingMode };

/**
 * PostProcessManager - 独立后处理管线（P2：Bloom / LensFlare / HDR ToneMapping）。
 *
 * execute 链（enabled=true 时）：
 *   sceneColor → BrightPass（半分辨率阈值提取）
 *   → DownsamplePass ×(levels-1)（13-tap 金字塔收缩）
 *   → UpsamplePass ×(levels-1)（3×3 tent 回升叠加 → bloomTex）
 *   → [godRays.enabled 时] GodRaysPass（场景亮度 mask 径向 march → 光束纹理）
 *   → CompositePass（scene + bloom + lensFlare ghost/DirtMask + godRays 光束）
 *   → ToneMappingPass（none/reinhard/aces + gamma）
 *   → [fxaa.enabled 时] 中间 RT（swapChain 格式）→ FxaaPass → targetView（swapChain）
 *   → [fxaa 关闭时] ToneMappingPass 直接写 targetView（swapChain）
 *
 * 用法（对外 API，直接改公开字段即可，下一帧生效）：
 *   scene.postProcess.enabled = true;
 *   scene.postProcess.bloom.threshold = 0.9;
 *   scene.postProcess.godRays.enabled = true;   // Track G：屏幕空间光柱
 *   scene.postProcess.fxaa.enabled = true;      // 2026-12-06：FXAA 抗锯齿（默认关闭零回归）
 *   scene.postProcess.toneMapping = 'aces';
 *   scene.postProcess.exposure = 0.5;           // E6：曲线前的线性曝光乘子（1 = 现状）
 *   // E6 地表旁路：把 GBuffer 法线纹理视图交给后处理，地表像素（显示色）不再被
 *   //   ToneMappingPass 二次 gamma；缺省 null = 关闭（观感与引入前逐像素一致）
 *   scene.postProcess.setGlobeMask(gbufferPass.textures.normalView);
 *   // D2a 前置（轨 E）：太阳屏幕位置与场景太阳同源；缺省（未调用 / null）= 墙钟天文太阳
 *   scene.postProcess.setSunDirection(sky.sunDirection);  // 地球→太阳单位方向（ECEF）
 *
 * 太阳屏幕位置：缺省取 SunPosition 方向（归一化 ECEF）经 camera.viewProjectionMatrix
 * 投 NDC；调用 {@link setSunDirection} 后改用覆盖方向（同一投影，GodRays 与 LensFlare
 * 共用，当帧生效）。|ndc|>1.3 或 w≤0 时 flareIntensity=0 跳过 flare；godRays 用放宽的
 * 2.0 边界（|ndc| 1→2.0 线性余晖衰减）。
 */
export class PostProcessManager {
  /** 总开关。false = Scene 走旧 swapChain 直渲路径（本类 execute 直接 return）。 */
  enabled = false;

  /** bloom 参数（公开可变对象 —— UI 直改，execute 时夹取生效）。 */
  readonly bloom: BloomParams = { ...defaultPostProcessConfig().bloom };

  /** lensFlare 参数。 */
  readonly lensFlare: LensFlareParams = { ...defaultPostProcessConfig().lensFlare };

  /** godRays 参数（Track G：默认 enabled=false —— execute 链零变化零回归）。 */
  readonly godRays: GodRaysParams = { ...defaultPostProcessConfig().godRays };

  /** FXAA 抗锯齿参数（2026-12-06：默认 enabled=false —— ToneMapping 仍直接写 swapChain）。 */
  readonly fxaa: FxaaParams = { ...FXAA_DEFAULTS };

  /** 色调映射模式。 */
  toneMapping: ToneMappingMode = 'aces';

  /**
   * 曝光系数（F 清单包 E6）：曲线前的线性乘子，对全部像素生效，1 = 现状观感。
   * NaN / 越界在写进 UBO 前由 ToneMappingPass 夹取（[EXPOSURE_MIN, EXPOSURE_MAX]，非有限值回 1）。
   * 它调的是亮度基准；地表的 gamma 域问题已由「统一线性 HDR」在源头修掉（见
   * {@link bypassGlobeSurface} 的废弃说明），不再需要旁路或曝光去补。
   */
  exposure: number = DEFAULT_EXPOSURE;

  /**
   * 地表旁路开关（F 清单包 E6，2026-12-06 主会话接线）——**已废弃（2026-12-18 统一线性 HDR）**。
   *
   * 历史：`true` 时 Scene 每帧把 GBuffer 法线纹理视图经 {@link setGlobeMask} 下发，
   * ToneMappingPass 按 GBuffer 法线 w 通道的地表标记让地表像素跳过色调映射 + gamma、按
   * **显示色**直通——修「开 postProcess 时地表偏亮」（当时地表在 HDR 场景 RT 里是 sRGB 显示值，
   * 被 ToneMapping 再 gamma 一次）。
   *
   * 现状：LightingPass 在 HDR + `toneMapping !== 'none'` 时已把地表 / lit / unlit 输出转成
   * **线性值**（`setHdrOutput(hdr, outputLinear)`），显示编码只在 ToneMappingPass 发生一次，
   * 所以地表旁路不再需要；而且开着它会把已是线性的地表钳到 [0,1]（相对正确输出偏暗），
   * 故废弃。字段与 {@link setGlobeMask} 保留仅为兼容（既有 API / 页面不报错）、缺省
   * `false`（= 旁路关闭）；新代码不要再打开。
   */
  bypassGlobeSurface = false;

  /**
   * TAA 是否在本帧生效（Scene 每帧下发；第 ② 波）。TAA 与 FXAA 互斥——两者叠加
   * 等于双重模糊：`true` 时 FXAA 自动旁路（一次 `console.info` 说明）。
   */
  taaActive = false;

  /** FXAA 被 TAA 旁路时只提示一次（避免每帧刷屏）。 */
  private _fxaaBypassNotified = false;

  private _device: GPUDevice;
  private _outputFormat: GPUTextureFormat;

  private _width: number;
  private _height: number;

  /**
   * 太阳方向覆盖（轨 E · D2a 前置）：**地球→太阳**单位方向（ECEF，入口已归一化）；
   * null = 未设置 → projectSun 走墙钟 SunPosition 默认（零回归）。只存私有副本。
   */
  private _sunDirOverride: [number, number, number] | null = null;

  private _globeMaskView: GPUTextureView | null = null;   // 地表掩膜（GBuffer 法线纹理视图）；null = 旁路关闭
  private _lastGlobeMaskView: GPUTextureView | null | undefined = undefined; // 上次建 bindGroup 时的掩膜身份
  private _blackTexView: GPUTextureView | null = null;    // _blackTex 的视图（掩膜占位，建一次）

  // ── 懒创建资源（首帧 execute / resize 时）────────────────────────────────
  private _passes: [BrightPass, DownsamplePass, UpsamplePass, CompositePass, ToneMappingPass, GodRaysPass] | null = null;
  private _sampler: GPUSampler | null = null;
  private _downRTs: RenderTexture[] = [];
  private _upRTs: RenderTexture[] = [];     // levels-1 个，尺寸 = down[0..levels-2]
  private _compositeRT: RenderTexture | null = null;
  private _godRaysRT: RenderTexture | null = null;  // 全分辨率光束；仅 enabled 时分配
  private _fxaaPass: FxaaPass | null = null;        // 仅 fxaa.enabled 时创建
  private _fxaaRT: RenderTexture | null = null;     // ToneMapping 输出（swapChain 格式）；仅 fxaa.enabled 时分配
  private _dirtTexture: GPUTexture | null = null;
  private _blackTex: GPUTexture | null = null;  // bloom/godRays 关闭 / dirt 缺失时占位

  // ── bindGroup 缓存（视图/开关变化时重建）──────────────────────────────────
  private _bindGroupsDirty = true;
  private _lastSceneView: GPUTextureView | null = null;
  private _lastBloomEnabled = false;
  private _lastGodRaysEnabled = false;
  private _bgBright: GPUBindGroup | null = null;
  private _bgDown: (GPUBindGroup | null)[] = [];
  private _bgUp: (GPUBindGroup | null)[] = [];
  private _bgGodRays: GPUBindGroup | null = null;
  private _bgComposite: GPUBindGroup | null = null;
  private _bgTone: GPUBindGroup | null = null;

  private _destroyed = false;

  constructor(
    device: GPUDevice,
    outputFormat: GPUTextureFormat,
    width = 1,
    height = 1,
    config?: Partial<PostProcessConfig>,
  ) {
    this._device = device;
    this._outputFormat = outputFormat;
    this._width = Math.max(width, 1);
    this._height = Math.max(height, 1);

    if (config) {
      if (config.enabled !== undefined) this.enabled = config.enabled;
      if (config.bloom) Object.assign(this.bloom, config.bloom);
      if (config.lensFlare) Object.assign(this.lensFlare, config.lensFlare);
      if (config.godRays) Object.assign(this.godRays, config.godRays);
      if (config.fxaa) Object.assign(this.fxaa, config.fxaa);
      if (config.toneMapping) this.toneMapping = config.toneMapping;
      // exposure 是可选标量：不写保持缺省 1（不就地把 NaN 写进字段——夹取在 ToneMappingPass 写 UBO 前）
      if (config.exposure !== undefined) this.exposure = config.exposure;
    }
  }

  // ── 公开属性 ─────────────────────────────────────────────────────────────

  /** 当前配置快照（UI / 测试用）。 */
  getConfig(): PostProcessConfig {
    return {
      enabled: this.enabled,
      bloom: { ...this.bloom },
      lensFlare: { ...this.lensFlare },
      godRays: { ...this.godRays, tint: [...this.godRays.tint] as [number, number, number] },
      toneMapping: this.toneMapping,
      exposure: this.exposure,
      fxaa: { ...this.fxaa },
    };
  }

  /**
   * 地表旁路掩膜（F 清单包 E6；配合已废弃的 {@link bypassGlobeSurface} 保留）：传 GBuffer
   * 法线纹理视图（w 通道：0.5 = 地表标记，判据与 LightingShader 的 isGlobe 一致：
   * 0.25 < w < 0.75）。接上后 ToneMappingPass 对地表像素直通（钳到 [0,1]、不过曲线 + gamma），
   * 其余像素（模型 / 特效 / 天空）照常。传 null = 关闭（缺省）。
   *
   * 统一线性 HDR 后地表在场景 RT 里已是线性值，本直通会把它压暗——新代码不要接（见
   * {@link bypassGlobeSurface}）。
   *
   * 视图身份变了（GBuffer 随画布 resize 重建）才重建 bindGroup，所以 Scene 每帧调用是
   * 廉价的（一次引用比较）。掩膜须与输出同为画布尺寸（着色器按像素坐标纹素直取）。
   */
  setGlobeMask(view: GPUTextureView | null): void {
    if (view === this._globeMaskView) return;
    this._globeMaskView = view;
    this._bindGroupsDirty = true;
  }

  /** 当前地表掩膜视图（null = 旁路关闭）。 */
  get globeMask(): GPUTextureView | null {
    return this._globeMaskView;
  }

  /**
   * 注入太阳方向（轨 E · D2a 前置：太阳屏幕位置同源覆盖；先例 UnderwaterFog.setSunDirection）。
   *
   * 约定与 `UnderwaterFog.setSunDirection` 一致：入参是**地球→太阳**方向（ECEF，
   * 归一化单位球上指向太阳）。`AtmosphereSky.sunDirection` / 144 页艺术太阳 `sunDir`
   * 可直接传入；`DirectionalLight.direction` 是光传播方向，须先取反。缺省路径里
   * `projectSun` 把 `SunPosition.computeSunDirection`（返回**太阳→地球**）取反后作为
   * 单位球上的太阳位置——覆盖值与取反后的结果同系同号。
   *
   * - 非 null 且合法：入口即归一化存储（任意有限非零长度均可），内部只存副本；
   *   此后每帧 `execute` 的太阳屏幕投影改用覆盖值，`godRays.enabled` 分支当帧生效
   *   （无跨帧缓存）。太阳投影落在相机背后（w≤0）或 |ndc| 超出 margin 时与缺省路径
   *   一样得到 null（不出光束 / 不亮 flare）。GodRays 与 LensFlare 共用这一次投影，
   *   因此二者随覆盖值同源。
   * - `null`：清空覆盖，恢复墙钟 `SunPosition.computeSunDirection(JulianDate.now())`
   *   默认（未调用过 / 传入 null 的实例逐位走旧路径）。
   * - 非法输入（非数组 / 长度≠3 / 含非有限值 / 零向量 len<1e-6 / 归一化溢出）：**清空
   *   覆盖**并回退墙钟默认，不抛错（沿用本类 sanitize 约定，不让坏数据打崩渲染循环；
   *   注意与 UnderwaterFog 对非法输入抛错不同）。失败不会保留上一次的覆盖值。
   *
   * 不读写 {@link godRays} / {@link bloom} / {@link lensFlare} / toneMapping / fxaa
   * 任何配置字段：只决定「太阳在屏幕哪里」。
   */
  setSunDirection(dir: readonly [number, number, number] | null): void {
    if (dir === null) {
      this._sunDirOverride = null;
      return;
    }
    const d = dir as readonly number[];
    if (!Array.isArray(dir) || d.length !== 3) {
      this._sunDirOverride = null;
      return;
    }
    const x = d[0], y = d[1], z = d[2];
    const len = Math.hypot(x, y, z);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)
      || !Number.isFinite(len) || len < SUN_DIR_MIN_LENGTH) {
      this._sunDirOverride = null;
      return;
    }
    this._sunDirOverride = [x / len, y / len, z / len];
  }

  /** 当前太阳方向覆盖（地球→太阳单位向量副本；null = 未设置 → 墙钟默认）。 */
  get sunDirectionOverride(): readonly [number, number, number] | null {
    const o = this._sunDirOverride;
    return o ? [o[0], o[1], o[2]] : null;
  }

  /** 校验当前配置，返回告警列表（空 = 合法）。 */
  validate(): string[] {
    return validatePostProcessConfig(this.getConfig());
  }

  /** 金字塔级联尺寸表（调试 / 测试用）：down 与 up 各级 [w, h]。 */
  getLevelSizes(): { down: [number, number][]; up: [number, number][] } {
    const levels = Math.round(Math.min(Math.max(this.bloom.levels, 4), 6));
    const down: [number, number][] = [];
    const up: [number, number][] = [];
    for (let i = 0; i < levels; i++) {
      const s = this._levelSize(i);
      down.push(s);
      if (i < levels - 1) up.push(s);
    }
    return { down, up };
  }

  // ── 帧执行 ───────────────────────────────────────────────────────────────

  /**
   * 执行后处理链。
   * @param sceneColorView 场景离屏输出（Scene._sceneColorRT.view）
   * @param targetView     最终输出（swapChain view）
   * @param camera         可选 —— 提供才计算太阳屏幕位置（LensFlare）
   */
  execute(
    encoder: GPUCommandEncoder,
    sceneColorView: GPUTextureView,
    targetView: GPUTextureView,
    time: number,
    camera?: Camera,
  ): void {
    // 关闭时不编码任何 pass —— Scene 侧同一帧也不会把场景写进离屏 RT。
    if (!this.enabled || this._destroyed) return;

    const [bright, down, up, composite, tone, godRays] = this._ensurePasses();
    const levels = sanitizeBloomParams(this.bloom).levels;

    this._ensureTargets(levels);
    // godRays 开启才分配全分辨率光束 RT（关闭时 Composite 绑 1×1 黑占位）。
    if (this.godRays.enabled) this._ensureGodRaysTarget();
    this._ensureBindGroups(sceneColorView, levels);

    // ── 0. 太阳屏幕投影：一次投影两处消费（flare 1.3 边界 / godRays 2.0 余晖）
    // 缺省走墙钟 SunPosition；setSunDirection 覆盖后同一投影两处消费都改用覆盖方向。
    const sun = camera ? this._projectSunForFrame(camera, GODRAYS_SUN_NDC_MARGIN) : null;
    const sunMaxNdc = sun ? Math.max(Math.abs(sun.ndc[0]), Math.abs(sun.ndc[1])) : Infinity;

    // ── 1. Bloom：Bright → Down ×N → Up ×N ────────────────────────────────
    if (this.bloom.enabled) {
      bright.execute(encoder, this._bgBright!, this._downRTs[0].view!,
        this.bloom.threshold, this.bloom.knee);
      for (let i = 1; i < levels; i++) {
        down.execute(encoder, this._bgDown[i - 1]!, this._downRTs[i].view!,
          this._downRTs[i - 1].width, this._downRTs[i - 1].height);
      }
      for (let i = levels - 2; i >= 0; i--) {
        const src = (i === levels - 2) ? this._downRTs[levels - 1] : this._upRTs[i + 1];
        up.execute(encoder, this._bgUp[i]!, this._upRTs[i].view!, src.width, src.height, 0.5);
      }
    }

    // ── 1.5 GodRays：亮度 mask 径向 march（bloom 后、Composite 前）─────────
    let godRayIntensity = 0;
    // 波 F-B：软限幅 k 只在 godRays 真正出光束时透传（关闭 / 屏外 = 0 → Composite 旧直加）
    let godRaySoftLimit = 0;
    if (this.godRays.enabled && sun) {
      const gr = sanitizeGodRaysParams(this.godRays);
      // 屏外余晖：|ndc| ≤ 1 全强，1 → 2.0 线性衰减到 0
      const fade = sunMaxNdc <= 1
        ? 1
        : Math.max(0, 1 - (sunMaxNdc - 1) / (GODRAYS_SUN_NDC_MARGIN - 1));
      godRays.execute(encoder, this._bgGodRays!, this._godRaysRT!.view!, {
        sunUv: sun.uv,
        intensity: gr.intensity * fade,
        decay: gr.decay,
        density: gr.density,
        weight: gr.weight,
        threshold: gr.threshold,
        aspect: this._width / Math.max(this._height, 1),
        tint: gr.tint,
      });
      godRayIntensity = gr.intensity * fade;
      godRaySoftLimit = gr.softLimit ?? 0; // sanitize 后必为数值（[0, 8]；undefined/NaN 均已归 0），?? 兜底类型
    }

    // ── 2. Composite：scene + bloom + lensFlare + godRays ─────────────────
    const flare = this.lensFlare;
    // flare 沿用原 1.3 边界语义（godRays 用放宽的 2.0，两者独立判定）
    const flareVisible = flare.enabled && sun !== null && sunMaxNdc <= SUN_NDC_MARGIN;
    const p: CompositeFrameParams = {
      bloomIntensity: this.bloom.enabled ? this.bloom.intensity : 0,
      flareIntensity: flareVisible ? flare.intensity : 0,
      sunUv: sun ? sun.uv : [0.5, 0.5],
      ghosts: sanitizeGhostCount(flare.ghosts),
      time,
      dirtStrength: 1.0,
      aspect: this._width / Math.max(this._height, 1),
      godRayIntensity,
      godRaySoftLimit,
    };
    composite.execute(encoder, this._bgComposite!, this._compositeRT!.view!, p);

    // ── 3. ToneMapping → [FXAA 开启：中间 RT → FxaaPass] → swapChain ────────
    const mode = this.toneMapping === 'reinhard' ? 1 : this.toneMapping === 'aces' ? 2 : 0;
    // E6：曝光 + 地表旁路（掩膜非 null 才开；着色器未开时逐像素与引入前一致）
    const bypassGlobe = this._globeMaskView !== null;
    // TAA 与 FXAA 互斥（设计稿 §5.6）：TAA 生效时 FXAA 旁路，避免双重模糊。
    const fxaaOn = this.fxaa.enabled && !this.taaActive;
    if (fxaaOn) {
      // FxaaPass 是「重绘整幅」（loadOp clear）→ 必须在链末：ToneMapping 先写一张与
      // swapChain 同格式的全分辨率中间 RT，FXAA 读它、写 targetView。
      const fxaa = this._ensureFxaaPass();
      const fxaaView = this._ensureFxaaTarget();
      if (fxaa && fxaaView) {
        const fx = sanitizeFxaaParams(this.fxaa);
        fxaa.subpixMix = fx.subpixMix;
        fxaa.contrastThreshold = fx.contrastThreshold;
        fxaa.relativeThreshold = fx.relativeThreshold;
        fxaa.setTargetFormat(this._outputFormat);
        // 视图身份随 resize 变（RenderTexture 延迟退役）：变了才 setSource（它会使 bindGroup 失效）
        if (fxaa.sourceView !== fxaaView) fxaa.setSource(fxaaView, [this._width, this._height]);
        tone.execute(encoder, this._bgTone!, fxaaView, mode, this.exposure, bypassGlobe);
        fxaa.execute(encoder, targetView, time);
      } else {
        tone.execute(encoder, this._bgTone!, targetView, mode, this.exposure, bypassGlobe);
      }
    } else {
      if (this.fxaa.enabled && this.taaActive && !this._fxaaBypassNotified) {
        this._fxaaBypassNotified = true;
        console.info('[PostProcess] FXAA 已因 TAA 开启自动旁路（两者叠加 = 双重模糊；关闭 scene.taa.enabled 后恢复）');
      }
      tone.execute(encoder, this._bgTone!, targetView, mode, this.exposure, bypassGlobe);
    }

    // ── 4. 帧尾：推进延迟退役（3 帧宽限，照 OverlayPass 范式）────────────────
    for (const rt of this._downRTs) rt.onFrameEnd();
    for (const rt of this._upRTs) rt.onFrameEnd();
    this._compositeRT!.onFrameEnd();
    if (this._godRaysRT) this._godRaysRT.onFrameEnd();
    if (this._fxaaRT) this._fxaaRT.onFrameEnd();
  }

  /**
   * 画布 resize：金字塔级联尺寸重算（旧纹理延迟退役，bindGroup 下一帧重建）。
   */
  resize(width: number, height: number): void {
    if (this._destroyed) return;
    width = Math.max(width, 1);
    height = Math.max(height, 1);
    if (width === this._width && height === this._height) return;
    this._width = width;
    this._height = height;

    if (this._downRTs.length > 0) this._ensureTargets(this._downRTs.length);
    else this._bindGroupsDirty = true;

    // godRays RT 全分辨率跟随画布（存在才随动；尺寸变化 → bindGroup 重建）
    if (this._godRaysRT && this._godRaysRT.ensure(width, height)) {
      this._bindGroupsDirty = true;
    }
  }

  /** 销毁全部 pass 与 RT（RT 内部含 3 帧宽限队列的立即清空）。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    if (this._passes) {
      for (const p of this._passes) p.destroy();
      this._passes = null;
    }
    for (const rt of this._downRTs) rt.destroy();
    for (const rt of this._upRTs) rt.destroy();
    this._downRTs = [];
    this._upRTs = [];
    this._compositeRT?.destroy();
    this._compositeRT = null;
    this._godRaysRT?.destroy();
    this._godRaysRT = null;
    this._fxaaPass?.destroy();
    this._fxaaPass = null;
    this._fxaaRT?.destroy();
    this._fxaaRT = null;
    this._dirtTexture = null; // 自建 dirt 由 GC/设备释放；外部注入的归调用方
    this._blackTex = null;
    this._blackTexView = null;
    this._globeMaskView = null;
    this._sunDirOverride = null; // 覆盖随实例销毁复位（W 轨 destroy 也会显式 setSunDirection(null)）
    this._sampler = null;
    this._bindGroupsDirty = true;
  }

  // ── 私有：资源构建 ────────────────────────────────────────────────────────

  private _ensurePasses() {
    if (!this._passes) {
      const d = this._device;
      this._passes = [
        new BrightPass(d, INTERNAL_FORMAT),
        new DownsamplePass(d, INTERNAL_FORMAT),
        new UpsamplePass(d, INTERNAL_FORMAT),
        new CompositePass(d, INTERNAL_FORMAT),
        new ToneMappingPass(d, this._outputFormat),
        new GodRaysPass(d, INTERNAL_FORMAT),
      ];
    }
    if (!this._sampler) {
      this._sampler = this._device.createSampler({
        label: 'PostProcess.Sampler',
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
    }
    return this._passes;
  }

  /** 第 i 级尺寸：half 起，每级折半（≥1）。 */
  private _levelSize(i: number): [number, number] {
    const w = Math.max(Math.floor(this._width / (2 << i)), 1);
    const h = Math.max(Math.floor(this._height / (2 << i)), 1);
    return [w, h];
  }

  /** godRays 光束 RT（全分辨率；仅 enabled 时调用，尺寸变化 → bindGroup 重建）。 */
  private _ensureGodRaysTarget(): void {
    if (!this._godRaysRT) {
      this._godRaysRT = new RenderTexture(this._device, INTERNAL_FORMAT, 'PostProcess.GodRays');
    }
    if (this._godRaysRT.ensure(this._width, this._height)) this._bindGroupsDirty = true;
  }

  /** FxaaPass（仅 fxaa.enabled 时创建一次；本类没有 Context，给它最小结构 {device, preferredFormat}）。 */
  private _ensureFxaaPass(): FxaaPass | null {
    if (!this._fxaaPass) {
      this._fxaaPass = new FxaaPass({ device: this._device, preferredFormat: this._outputFormat });
    }
    return this._fxaaPass;
  }

  /**
   * FXAA 的输入 RT（ToneMapping 的输出）：全分辨率、格式 = 输出（swapChain）格式。
   * 尺寸随画布（ensure 重建 → 视图身份变 → execute 里重新 setSource）。
   */
  private _ensureFxaaTarget(): GPUTextureView | null {
    if (!this._fxaaRT) {
      this._fxaaRT = new RenderTexture(this._device, this._outputFormat, 'PostProcess.Fxaa');
    }
    this._fxaaRT.ensure(this._width, this._height);
    return this._fxaaRT.view;
  }

  private _ensureTargets(levels: number): void {
    while (this._downRTs.length < levels) {
      this._downRTs.push(new RenderTexture(
        this._device, INTERNAL_FORMAT, `PostProcess.Down[${this._downRTs.length}]`));
    }
    while (this._upRTs.length < levels - 1) {
      this._upRTs.push(new RenderTexture(
        this._device, INTERNAL_FORMAT, `PostProcess.Up[${this._upRTs.length}]`));
    }
    if (!this._compositeRT) {
      this._compositeRT = new RenderTexture(this._device, INTERNAL_FORMAT, 'PostProcess.Composite');
    }
    let targetsChanged = false;
    for (let i = 0; i < levels; i++) {
      const [w, h] = this._levelSize(i);
      targetsChanged = this._downRTs[i].ensure(w, h) || targetsChanged;
    }
    for (let i = 0; i < levels - 1; i++) {
      const [w, h] = this._levelSize(i);
      targetsChanged = this._upRTs[i].ensure(w, h) || targetsChanged;
    }
    targetsChanged = this._compositeRT.ensure(this._width, this._height) || targetsChanged;
    if (targetsChanged) this._bindGroupsDirty = true;
  }

  private _ensureBindGroups(sceneColorView: GPUTextureView, levels: number): void {
    const [bright, down, up, composite, tone, godRays] = this._ensurePasses();
    const sceneChanged = this._lastSceneView !== sceneColorView;
    const bloomChanged = this._lastBloomEnabled !== this.bloom.enabled;
    const godRaysChanged = this._lastGodRaysEnabled !== this.godRays.enabled;
    // E6：地表掩膜身份变化（接入 / 摘除 / GBuffer resize 重建）也要重建 ToneMapping 的 bindGroup
    const globeMaskChanged = this._lastGlobeMaskView !== this._globeMaskView;
    if (!this._bindGroupsDirty && !sceneChanged && !bloomChanged && !godRaysChanged && !globeMaskChanged && this._bgComposite) return;

    const device = this._device;
    const samp = this._sampler!;

    // Bright：sceneColor → down[0]
    this._bgBright = device.createBindGroup({
      label: 'PostProcess.Bright.BG',
      layout: bright.bindGroupLayout,
      entries: [
        { binding: 0, resource: sceneColorView },
        { binding: 1, resource: samp },
        { binding: 2, resource: { buffer: bright.uniformBuffer } },
      ],
    });

    // Down[i]：down[i-1] → down[i]
    this._bgDown = new Array(levels - 1).fill(null);
    for (let i = 1; i < levels; i++) {
      this._bgDown[i - 1] = device.createBindGroup({
        label: `PostProcess.Down[${i}].BG`,
        layout: down.bindGroupLayout,
        entries: [
          { binding: 0, resource: this._downRTs[i - 1].view! },
          { binding: 1, resource: samp },
          { binding: 2, resource: { buffer: down.uniformBuffer } },
        ],
      });
    }

    // Up[i]：src（第一步用 down[levels-1]，否则 up[i+1]）+ down[i] → up[i]
    this._bgUp = new Array(levels - 1).fill(null);
    for (let i = levels - 2; i >= 0; i--) {
      const src = (i === levels - 2) ? this._downRTs[levels - 1] : this._upRTs[i + 1];
      this._bgUp[i] = device.createBindGroup({
        label: `PostProcess.Up[${i}].BG`,
        layout: up.bindGroupLayout,
        entries: [
          { binding: 0, resource: src.view! },
          { binding: 1, resource: this._downRTs[i].view! },
          { binding: 2, resource: samp },
          { binding: 3, resource: { buffer: up.uniformBuffer } },
        ],
      });
    }

    // GodRays：sceneColor → 光束 RT（仅 enabled 时创建；RT 已在 execute 前保证）
    if (this.godRays.enabled && this._godRaysRT?.view) {
      this._bgGodRays = device.createBindGroup({
        label: 'PostProcess.GodRays.BG',
        layout: godRays.bindGroupLayout,
        entries: [
          { binding: 0, resource: sceneColorView },
          { binding: 1, resource: samp },
          { binding: 2, resource: { buffer: godRays.uniformBuffer } },
        ],
      });
    }

    // Composite：scene + bloom（关闭时占位黑纹）+ dirt + sampler + params
    //            + godRays 光束（关闭时占位黑纹 × 强度 0 = 零影响）
    const dirt = this._ensureDirtTexture() ?? this._ensureBlackTex();
    const bloomTex = this.bloom.enabled ? this._upRTs[0].view! : this._ensureBlackTex();
    const godTex = (this.godRays.enabled && this._godRaysRT?.view)
      ? this._godRaysRT.view
      : this._ensureBlackTex();
    this._bgComposite = device.createBindGroup({
      label: 'PostProcess.Composite.BG',
      layout: composite.bindGroupLayout,
      entries: [
        { binding: 0, resource: sceneColorView },
        { binding: 1, resource: bloomTex },
        { binding: 2, resource: dirt },
        { binding: 3, resource: samp },
        { binding: 4, resource: { buffer: composite.uniformBuffer } },
        { binding: 5, resource: godTex },
      ],
    });

    // ToneMapping：composite → targetView（+ E6 地表掩膜；未接 = 1×1 黑占位，bypassGlobe = 0 不读它）
    const globeMaskView = this._globeMaskView ?? this._ensureBlackTexView();
    this._bgTone = device.createBindGroup({
      label: 'PostProcess.ToneMap.BG',
      layout: tone.bindGroupLayout,
      entries: [
        { binding: 0, resource: this._compositeRT!.view! },
        { binding: 1, resource: samp },
        { binding: 2, resource: { buffer: tone.uniformBuffer } },
        { binding: 3, resource: globeMaskView },
      ],
    });

    this._lastSceneView = sceneColorView;
    this._lastBloomEnabled = this.bloom.enabled;
    this._lastGodRaysEnabled = this.godRays.enabled;
    this._lastGlobeMaskView = this._globeMaskView;
    this._bindGroupsDirty = false;
  }

  /** 默认 dirt（首次使用时生成；node/无 DOM 返回 null 由调用方降级占位）。 */
  private _ensureDirtTexture(): GPUTexture | null {
    if (this.lensFlare.dirtTexture) return this.lensFlare.dirtTexture;
    if (!this._dirtTexture) {
      this._dirtTexture = createProceduralDirtTexture(this._device);
    }
    return this._dirtTexture;
  }

  /** 1×1 黑纹（bloom 关闭 / dirt 缺失时的合法占位绑定）。 */
  private _ensureBlackTex(): GPUTexture {
    if (!this._blackTex) {
      this._blackTex = this._device.createTexture({
        label: 'PostProcess.Black1x1',
        size: { width: 1, height: 1 },
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    return this._blackTex;
  }

  /** 1×1 黑纹的视图（地表掩膜未接时的占位绑定；真机 createView 每次是新对象，建一次复用）。 */
  private _ensureBlackTexView(): GPUTextureView {
    if (!this._blackTexView) this._blackTexView = this._ensureBlackTex().createView();
    return this._blackTexView;
  }

  // ── 太阳屏幕投影 ──────────────────────────────────────────────────────────

  /**
   * 太阳方向（归一化 ECEF 单位球位置）经相机 viewProj 投影到 uv。
   * @param margin 屏外判定 NDC 边界（默认 1.3 = LensFlare 语义；godRays 传 2.0 留余晖）
   * @returns null = 屏外（|ndc|>margin）或在相机背后（w≤0）；uv + 原始 ndc
   */
  static projectSun(camera: Camera, margin: number = SUN_NDC_MARGIN): { uv: [number, number]; ndc: [number, number] } | null {
    // computeSunDirection 返回"太阳→地球"；取反得到地球→太阳（单位球上的太阳位置）。
    const [dx, dy, dz] = SunPosition.computeSunDirection(JulianDate.now());
    const sx = -dx, sy = -dy, sz = -dz;
    // 与引入覆盖前同一套算术（不重新归一化：保留桩太阳/真机墙钟方向的逐位结果）。
    return PostProcessManager._projectSunPoint(camera, sx, sy, sz, margin);
  }

  /**
   * 按给定太阳方向投影（纯函数；覆盖路径与单测用）：与 {@link projectSun} 同一套
   * 投影算术（列主序 viewProj），只是太阳位置由调用方给定。
   * @param sunDirection **地球→太阳**方向（ECEF；与 {@link setSunDirection} /
   *        `AtmosphereSky.sunDirection` 同系同号）。任意有限非零长度均可，入口按
   *        `Math.hypot` 归一化后再作单位球上的太阳位置参与 viewProj 投影。
   * @returns null = 方向非法（非数组/长度≠3）/含非有限值/零向量（len<1e-6）、
   *          太阳在相机背后（w≤0）或 |ndc|>margin；否则 uv + 原始 ndc。
   */
  static projectSunDirection(
    camera: Camera,
    sunDirection: readonly [number, number, number],
    margin: number = SUN_NDC_MARGIN,
  ): { uv: [number, number]; ndc: [number, number] } | null {
    if (!Array.isArray(sunDirection)) return null;
    const d = sunDirection as readonly number[];
    if (d.length !== 3) return null;
    const x = d[0], y = d[1], z = d[2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
    const len = Math.hypot(x, y, z);
    if (!Number.isFinite(len) || len < SUN_DIR_MIN_LENGTH) return null;
    return PostProcessManager._projectSunPoint(camera, x / len, y / len, z / len, margin);
  }

  /** 本帧太阳屏幕投影：有覆盖走覆盖（入口已归一化并校验），否则完全走墙钟默认路径。 */
  private _projectSunForFrame(camera: Camera, margin: number): { uv: [number, number]; ndc: [number, number] } | null {
    const dir = this._sunDirOverride;
    if (dir !== null) return PostProcessManager.projectSunDirection(camera, dir, margin);
    return PostProcessManager.projectSun(camera, margin);
  }

  /**
   * 单位球太阳位置 (sx,sy,sz) → NDC/uv（列主序 viewProj）。
   * w≤0（相机背后）或 |ndc| > margin + SUN_NDC_EPSILON（闭边界含舍入容差）→ null。
   */
  private static _projectSunPoint(
    camera: Camera,
    sx: number, sy: number, sz: number,
    margin: number,
  ): { uv: [number, number]; ndc: [number, number] } | null {
    // Matrix4.values 列主序（与作为 WGSL mat4x4 上传的内存布局一致）。
    const m = camera.viewProjectionMatrix.values;
    const cx = m[0] * sx + m[4] * sy + m[8]  * sz + m[12];
    const cy = m[1] * sx + m[5] * sy + m[9]  * sz + m[13];
    const cw = m[3] * sx + m[7] * sy + m[11] * sz + m[15];

    if (cw <= 0) return null; // 相机背后
    const nx = cx / cw;
    const ny = cy / cw;
    // 闭边界：|ndc| = margin 算可见；+ε 吸收 f64 舍入（否则 1.5·0.8/0.6 会得 2.0000000000000004）。
    if (Math.abs(nx) > margin + SUN_NDC_EPSILON || Math.abs(ny) > margin + SUN_NDC_EPSILON) return null;

    // NDC(y 上) → uv（纹理 y 下，与全屏三角 uv 约定一致）
    return { uv: [nx * 0.5 + 0.5, 0.5 - ny * 0.5], ndc: [nx, ny] };
  }
}

export default PostProcessManager;
