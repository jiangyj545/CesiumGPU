import type { IPass } from '../scene/passes/IPass';
import type { Context } from '../renderer/Context';
import { Camera } from '../scene/Camera';
import { CAMERA_UBO_SIZE, writeCameraUniforms } from '../renderer/CameraUniforms';
import { SunPosition } from '../scene/SunPosition';
import { JulianDate } from '../math/JulianDate';
import { UNDERWATER_FOG_SHADER } from '../shaders/UnderwaterFogShader';

/**
 * UnderwaterFog - 水下观感全屏叠加 pass（tidewater "split underwater/above-water
 * view" 的水下侧简化版；水面双面渲染归 OceanFFTWater 侧）。
 *
 *   1. 蓝绿深度雾 —— 距离衰减（Beer）：G-Buffer worldPos 重建像素水下
 *      路径长；背景像素（水面/天空，worldPos 清零）用射线-海面球出射距离
 *      （抬头 3m 即透 / 水平 6km 全雾）。未绑定 scenePos 时回退俯仰近似；
 *   2. 浮动颗粒/光斑 —— 两层屏幕空间 hash 点阵缓漂 + 两层正弦波纹相乘的焦散
 *      缓动（呼应 OceanCaustics 观感，独立实现、零纹理采样）；
 *   3. 边缘暗角 + 轻微色偏青 —— 水下通透感；
 *   4. 水下太阳光柱 —— sunShaftIntensity > 0 时启用（Track G 联动，默认 0
 *      关闭零回归），与屏幕空间 god rays（PostProcessManager.godRays）叠加。
 *
 * 独立性：不依赖 OceanFFT/OceanCaustics 任何符号；bind group 含相机/参数
 * UBO + G-Buffer worldPos 纹理（距离衰减雾，可选绑定）。
 *
 * 混合模式：premultiplied-alpha（one, one-minus-src-alpha）。FS 输出的 rgb
 * 已乘覆盖权重——薄雾区的颗粒/焦散高光自然呈加性提亮，浓雾区近似 alpha
 * 混合染色，且免去逐像素 un-premultiply 除法。intensity = 0 时输出全 0，
 * dst 逐像素原样保留。
 *
 * 零回归保证：`show = false` 或 `_underwater = false` 时 execute 直接 return，
 * 不编码任何 pass。
 *
 * 用法：
 * ```ts
 * const uw = scene.effects.add(new UnderwaterFog(viewer.scene.context, {
 *   intensity: 1.0,
 *   waterColor: [0.05, 0.33, 0.30],
 *   particleDensity: 0.5,
 * }));
 * uw.setUnderwater(true);   // B1 在相机入水判定后调用
 * uw.setIntensity(1.4);
 * uw.show = false;          // 完全无贡献
 * uw.destroy();
 * ```
 */
export interface UnderwaterFogOptions {
  /** 效果强度（乘到雾透明度与高光上）。Default: `1` */
  intensity?: number;
  /** 水体染色（线性 RGB，青绿档：红光先被水吸收）。Default: `青绿 [0.05, 0.33, 0.30]` */
  waterColor?: [number, number, number];
  /** 浮游颗粒密度倍率。Default: `0.5` */
  particleDensity?: number;
  /** 水下太阳光柱强度（Track G 联动；0 = 关闭）。Default: `0`（零回归） */
  sunShaftIntensity?: number;
  /**
   * 参考海床深度（米，海面下）。水下俯视的背景像素（GBuffer 无几何——
   * 海面在相机上方、下半球射线穿不出海面球）按「相机深 + 此深度」算
   * 水下路径长，海床/焦散从青纱下透出；0 = 关闭（俯视背景全雾，旧行为）。
   * Default: `6`
   */
  seabedDepthM?: number;
  /**
   * 清透热带海底观感档（UW1）：true 时走 shader 的 waterColor.w>0.5 新调色
   * （纯 Beer 路长雾无基底薄纱、青绿→深蓝水体色阶、多尺度暖白海雪、体积
   * 光柱片网）。默认 false → waterColor.w=0 → 旧路径逐字节零回归。
   */
  clearWater?: boolean;
}

/** 参数 UBO：5 x vec4 = 80 字节（布局见 UnderwaterFogShader 的 UWParams）。 */
const PARAMS_BYTES = 80;

// 双叶 HG 非对称因子默认值（Saltline:4397/4415）：g1 前向强瓣（保光柱锐度）、
// g2 宽瓣（补弥散底）；前/宽瓣混合权重 0.55/0.45 是 shader 常量（见 UnderwaterFogShader）。
const DEFAULT_HG_G1 = 0.85; // 残余1 2026-11-17：0.78→0.85 锐瓣化；乘子 1.7→1.53（mu=0.8 处 0.2405→0.1804，相位项 ×0.75，画面实测差 <2%，见 shader 注释）
const DEFAULT_HG_G2 = 0.25;

// 青绿档（2026-11-01 检查差距3：灰白→青绿——红光先被水吸收，G≥B 的
// 碧透色相；旧深青蓝 [0.05,0.22,0.30] 偏蓝灰）。96 页同步传同值。
const DEFAULT_WATER_COLOR: [number, number, number] = [0.05, 0.33, 0.30];

export class UnderwaterFog implements IPass {
  readonly label = 'UnderwaterFog';

  /** 可见性开关（Effect 类型要求）。false 时 execute 零贡献。 */
  show = true;

  private _context: Context;
  private _camera: Camera | null = null;

  private _underwater = false;
  private _intensity: number;
  private _waterColor: [number, number, number];
  private _particleDensity: number;
  private _sunShaftIntensity: number;
  /**
   * 注入太阳方向（地球→太阳，归一化 ECEF；null = 墙钟 SunPosition 默认）。
   * 检查四轮根因：墙钟与页面昼夜循环（CelestialClock）两套太阳脱钩时，
   * godRay 瓣朝错误方向发光（实测全画面 dot(视线,墙钟太阳)=-0.6~-0.98 →
   * cosA=0）。注入即归一化存储——execute 零分支开销、零向量入口即拒。
   */
  private _sunDirOverride: [number, number, number] | null = null;
  /** 参考海床深度（米；水下俯视背景像素的水路长基准，0 = 关闭全雾）。 */
  private _seabedDepthM: number;
  /** UW1 清透水下观感档（写 UBO waterColor.w；false = 0 旧路径零回归）。 */
  private _clearWater: boolean;
  /** 效果时间尺度（0 = 冻结动画；与 OceanFFTWater.setTimeScale 同语义）。 */
  private _timeScale = 1;
  /** 缩放后累积时钟（UBO params0.x 的唯一来源；增量累积避免滑杆拖动跳变）。 */
  private _timeAccum = 0;
  /** 上一帧绝对时钟（<0 = 未初始化；循环重启/暂停恢复的负增量钳 0）。 */
  private _lastRaw = -1;

  private _pipeline: GPURenderPipeline | null = null;
  private _bindGroupLayout: GPUBindGroupLayout | null = null;
  private _cameraUBO: GPUBuffer | null = null;
  private _paramsUBO: GPUBuffer | null = null;
  private _bindGroup: GPUBindGroup | null = null;

  /**
   * 场景位置纹理源（G-Buffer worldPos，rgba32float 归一化 ECEF）。距离
   * 衰减雾（近清澈远蓝）的水下路径长来源；null = 回退俯仰近似（零回归）。
   * 用 getter 惰性求值——gbuffer resize 会重建纹理，逐帧取最新身份。
   */
  private _scenePosGetter: (() => GPUTextureView | null) | null = null;
  /** 1×1 零纹理 + 点采样器（scenePos 未绑定时的 BGL 占位，采样值 0 → dist 巨大 → 全雾）。 */
  private _fallbackTex: GPUTexture | null = null;
  private _fallbackView: GPUTextureView | null = null;
  private _posSampler: GPUSampler | null = null;
  /** 当前 BG 里绑定的场景位置 view（身份缓存，防逐帧重建 bind group）。 */
  private _boundScenePos: GPUTextureView | null = null;
  private _failed = false;
  private _destroyed = false;
  /** T5 真 HDR：场景目标格式（null = 未下发跟随 preferredFormat 旧行为）。 */
  private _targetFormat: GPUTextureFormat | null = null;

  /** 相机 UBO 暂存（256 B，布局单一来源 src/renderer/CameraUniforms.ts）。 */
  private _camData = new Float32Array(CAMERA_UBO_SIZE / 4);
  /** 参数 UBO 暂存（48 B = 12 floats）。 */
  private _params = new Float32Array(PARAMS_BYTES / 4);

  constructor(context: Context, opts?: UnderwaterFogOptions) {
    this._context = context;
    this._intensity = opts?.intensity ?? 1;
    this._waterColor = opts?.waterColor ?? DEFAULT_WATER_COLOR;
    this._particleDensity = opts?.particleDensity ?? 0.5;
    this._sunShaftIntensity = opts?.sunShaftIntensity ?? 0;
    this._seabedDepthM = opts?.seabedDepthM ?? 6;
    this._clearWater = opts?.clearWater ?? false;
  }

  /** 手动开关水下模式（B1 在相机入水判定后调用）。 */
  setUnderwater(on: boolean): void {
    this._underwater = on;
  }

  /**
   * UW1 清透水下观感档开关（UBO waterColor.w：1 = 新调色，0 = 旧路径）。
   */
  setClearWater(on: boolean): void {
    this._clearWater = on;
  }

  /**
   * 注入场景位置纹理源（G-Buffer worldPos view 或返回它的 getter）。
   * 绑定后水下雾按水下路径长 Beer 衰减（近清澈/远蓝）；null 回退俯仰近似。
   */
  setScenePosView(getter: (() => GPUTextureView | null) | null): void {
    this._scenePosGetter = getter;
  }

  /** 当前是否处于水下渲染状态。 */
  get underwater(): boolean {
    return this._underwater;
  }

  /** 强度（0 = 完全透明，>1 可加浓）。 */
  setIntensity(v: number): void {
    this._intensity = v;
  }

  /** 水下太阳光柱强度（Track G 联动；0 = 关闭，默认零回归）。 */
  setSunShaftIntensity(v: number): void {
    this._sunShaftIntensity = v;
  }

  /** 当前水下太阳光柱强度。 */
  get sunShaftIntensity(): number {
    return this._sunShaftIntensity;
  }

  /**
   * 效果时间尺度（0 = 冻结；≥0 有效，同 OceanFFTWater.setTimeScale 语义）。
   * params0.x 是 shader 唯一时钟——雾 Beer 缓动、颗粒漂移、焦散 shimmer、
   * 水下光柱条纹全用同一 t：冻结即全冻，A/B 差分纯瓣形态（检查三轮差距2）。
   * 96 页时间尺度滑杆双喂（ocean + uwFog）。
   */
  setTimeScale(v: number): void {
    if (!Number.isFinite(v) || v < 0) {
      throw new Error(`UnderwaterFog.setTimeScale: 非法 ${v}`);
    }
    this._timeScale = v;
  }

  /**
   * 注入太阳方向（检查四轮：太阳双时间源脱钩修复）。约定与 UBO p[12..14]
   * 一致：**地球→太阳**（归一化 ECEF，指向太阳；与 PostProcessManager.projectSun
   * / sky / caustics 同源约定，DirectionalLight 的「光传播方向」是其取反）。
   * - 非 null：入口即校验并归一化存储（零向量/非有限值抛错，同 CloudLayer
   *   setSunDirection 惯例），execute 每帧直写 UBO；
   * - null：恢复墙钟 SunPosition.computeSunDirection 默认（零回归——未接线
   *   的其它页面行为逐字节不变）。
   */
  setSunDirection(d: [number, number, number] | null): void {
    if (d === null) {
      this._sunDirOverride = null;
      return;
    }
    if (!Array.isArray(d) || d.length !== 3 || d.some((c) => !Number.isFinite(c))) {
      throw new Error(`UnderwaterFog.setSunDirection: 非法方向 ${d}`);
    }
    const len = Math.hypot(d[0], d[1], d[2]);
    if (len < 1e-6) {
      throw new Error('UnderwaterFog.setSunDirection: 零向量太阳方向');
    }
    this._sunDirOverride = [d[0] / len, d[1] / len, d[2] / len];
  }

  /** @inheritdoc IPass - 由 Scene 在 execute 前注入相机（IPass 可选协议）。 */
  updateCamera(camera: Camera): void {
    this._camera = camera;
  }

  /**
   * T5 真 HDR：目标格式下发（EffectManager 可选协议，Scene.render 逐帧调用
   * 当前渲染目标格式）。变更时销毁旧 UBO 并置空管线/BGL，由 prepare() 惰性
   * 守卫整体重建；同格式幂等早退。未接线的调用路径保持 preferredFormat
   * 旧行为。
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._failed || this._destroyed
      || format === (this._targetFormat ?? this._context.preferredFormat)) return;
    this._targetFormat = format;
    this._cameraUBO?.destroy();
    this._paramsUBO?.destroy();
    this._fallbackTex?.destroy();
    this._pipeline = null;
    this._bindGroup = null;
    this._bindGroupLayout = null;
    this._cameraUBO = null;
    this._paramsUBO = null;
    this._fallbackTex = null;   // prepare() 会重建全套（含 fallback）
    this._fallbackView = null;
    this._boundScenePos = null;
  }

  /** 幂等初始化（管线 / BGL / UBO / bindGroup）。失败置 _failed 闸禁用整效果。 */
  prepare(): void {
    if (this._failed || this._destroyed || this._pipeline) return;
    try {
      this._prepare();
    } catch (e) {
      // execute 每帧重入 prepare：初始化抛错后若不设闸会每帧重试刷屏
      //（同 OceanFFTWater 的 _failed 闸）。
      this._failed = true;
      console.error(`[${this.label}] 初始化失败，效果已禁用:`, e);
    }
  }

  private _prepare(): void {
    const device = this._context.device;
    const shader = this._context.createShaderModule(UNDERWATER_FOG_SHADER, `${this.label}.Module`);

    this._bindGroupLayout = device.createBindGroupLayout({
      label: `${this.label}.BGL`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: CAMERA_UBO_SIZE } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: PARAMS_BYTES } },
        // 距离衰减雾：G-Buffer worldPos（rgba32float 不可过滤 → 点采样 +
        // textureSampleLevel，深度值无需滤波）
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
      ],
    });

    // 1×1 零纹理占位（采样值 0 → FS dist 巨大 → 全雾，语义安全）
    this._fallbackTex = device.createTexture({
      label: `${this.label}.ScenePosFallback`,
      size: [1, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._fallbackView = this._fallbackTex.createView();
    this._posSampler = device.createSampler({
      label: `${this.label}.PosSampler`,
      magFilter: 'nearest',
      minFilter: 'nearest',
    });

    this._pipeline = device.createRenderPipeline({
      label: `${this.label}.Pipeline`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._bindGroupLayout] }),
      vertex:   { module: shader, entryPoint: 'vs_main' },
      fragment: {
        module: shader,
        entryPoint: 'fs_main',
        targets: [{
          format: this._targetFormat ?? this._context.preferredFormat,
          // premultiplied-alpha 叠加：FS rgb 已乘覆盖权重，薄雾区高光呈加性。
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      // 无深度附件：纯屏幕空间叠加，不参与深度测试。
    });

    this._cameraUBO = device.createBuffer({
      label: `${this.label}.CameraUBO`,
      size:  CAMERA_UBO_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._paramsUBO = device.createBuffer({
      label: `${this.label}.ParamsUBO`,
      size:  PARAMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._bindGroup = device.createBindGroup({
      label: `${this.label}.BG`,
      layout: this._bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this._cameraUBO } },
        { binding: 1, resource: { buffer: this._paramsUBO } },
        { binding: 2, resource: this._fallbackView! },
        { binding: 3, resource: this._posSampler! },
      ],
    });
  }

  /**
   * 执行水下观感叠加。
   * @param encoder - 当前帧共享的 command encoder
   * @param target  - 已合成场景的颜色输出（swap-chain view），loadOp: 'load'
   * @param time    - 统一效果时间（秒），驱动颗粒漂移与焦散缓动
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    // show = false 或非水下 → 直接 return，不编码任何 pass（零回归）。
    if (this._destroyed || !this.show || !this._underwater) return;
    this.prepare();
    if (this._failed || !this._pipeline || !this._bindGroup || !this._cameraUBO || !this._paramsUBO) return;

    // ── 相机 UBO（布局单一来源：src/renderer/CameraUniforms.ts）──────────
    const camData = this._camData;
    const cam = this._camera;
    if (cam) {
      writeCameraUniforms(camData, {
        viewMatrix:           cam.viewMatrix.values,
        projectionMatrix:     cam.projectionMatrix.values,
        viewProjectionMatrix: cam.viewProjectionMatrix.values,
        position:             cam.position,
        viewportWidth:        this._context.drawingBufferWidth,
        viewportHeight:       this._context.drawingBufferHeight,
        near:                 cam.frustum.near,
        far:                  cam.frustum.far,
      });
    } else {
      // 尚未注入相机：单位化矩阵对角，避免退化矩阵（同 AtmosphereSky 兜底）。
      camData.fill(0);
      camData[15] = 1; // view[3][3]
      camData[31] = 1; // proj[3][3]
      camData[47] = 1; // viewProj[3][3]
    }
    this._context.writeBuffer(this._cameraUBO, 0, camData);

    // ── 场景位置纹理（距离衰减雾）：getter 逐帧取最新身份，变更重建 BG ──
    let hasScenePos = 0;
    if (this._scenePosGetter) {
      const view = this._scenePosGetter();
      if (view) {
        hasScenePos = 1;
        if (view !== this._boundScenePos && this._bindGroupLayout) {
          this._bindGroup = this._context.device.createBindGroup({
            label: `${this.label}.BG`,
            layout: this._bindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: this._cameraUBO! } },
              { binding: 1, resource: { buffer: this._paramsUBO! } },
              { binding: 2, resource: view },
              { binding: 3, resource: this._posSampler! },
            ],
          });
          this._boundScenePos = view;
        }
      }
    }

    // ── 参数 UBO：[time, intensity, density, hasScenePos] [w, h, seaR, _]
    //              [rgb, _] [sunDir.xyz, sunShaftIntensity]（Track G 水下光柱）
    //              [hgG1, hgG2, 0, 0]（Saltline 双叶 HG 瓣参数，尾部扩容段）──
    // seaR = 相机星下点海面球半径（归一化，Camera.surfaceRadius 压扁面公式，
    // 与 GBuffer 几何同系）——FS 背景像素用它做射线-海面求交（水下路径长）。
    const p = this._params;
    // 时间时钟（检查三轮差距2）：EffectManager 传入的 time 是绝对未缩放
    // 时钟，直接写入 params0.x 会让页面 setTimeScale(0) 冻不住 shimmer/
    // 光柱条纹相位（A/B 差分被格点噪声污染）。UBO 只收缩放后累积时钟
    // _timeAccum（dt×scale 增量累积，与 OceanFFTWater._timeAccum 同语义，
    // 滑杆拖动无跳变）；单帧增量钳 0.5s 防暂停恢复相位爆冲，首帧只初始化。
    if (this._lastRaw < 0) { this._lastRaw = time; }
    this._timeAccum += Math.min(Math.max(time - this._lastRaw, 0), 0.5) * this._timeScale;
    this._lastRaw = time;
    p[0] = this._timeAccum;
    p[1] = this._intensity;
    p[2] = this._particleDensity;
    p[3] = hasScenePos;
    p[4] = this._context.drawingBufferWidth;
    p[5] = this._context.drawingBufferHeight;
    p[6] = cam ? Camera.surfaceRadius(cam.position) : 1.0;
    p[7] = this._seabedDepthM; // viewport.w：水下俯视参考海床深（米，0=关）
    p[8]  = this._waterColor[0];
    p[9]  = this._waterColor[1];
    p[10] = this._waterColor[2];
    p[11] = this._clearWater ? 1 : 0; // waterColor.w：UW1 新调色档（0 = 旧路径零回归）
    // 太阳方向（地球→太阳，归一化 ECEF；与 PostProcessManager.projectSun 同源约定）
    // 检查四轮：太阳双时间源脱钩修复——墙钟 SunPosition 与页面昼夜循环
    //（CelestialClock timeOfDay/dayOfYear）是两套太阳，脱钩时 godRay 瓣朝
    // 错误方向发光（实测全画面 dot(视线,墙钟太阳)=-0.6~-0.98 → cosA=0）。
    // setSunDirection 注入（96 页 refreshSun 与 sky/caustics 同参同源）后
    // 直写注入值（已在 setter 归一化）；null 恢复墙钟（零回归默认）。
    if (this._sunDirOverride) {
      p[12] = this._sunDirOverride[0];
      p[13] = this._sunDirOverride[1];
      p[14] = this._sunDirOverride[2];
    } else {
      const [dx, dy, dz] = SunPosition.computeSunDirection(JulianDate.now());
      p[12] = -dx;
      p[13] = -dy;
      p[14] = -dz;
    }
    p[15] = this._sunShaftIntensity;
    // 双叶 HG 瓣参数（Saltline 技巧）：写入 UBO 尾部扩容段（offset 64/68 B），
    // z/w（offset 72/76 B）为预留 + pad，保持构造零初始化不写（全零语义）。
    p[16] = DEFAULT_HG_G1;
    p[17] = DEFAULT_HG_G2;
    this._context.writeBuffer(this._paramsUBO, 0, p);

    const pass = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{
        view: target, // 叠加在已合成场景之上
        loadOp: 'load',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3); // 全屏三角
    pass.end();
  }

  /** 释放 GPU 资源；调用后本 pass 不可再用。 */
  destroy(): void {
    this._destroyed = true;
    this._cameraUBO?.destroy();
    this._paramsUBO?.destroy();
    this._fallbackTex?.destroy();
    this._cameraUBO = null;
    this._paramsUBO = null;
    this._fallbackTex = null;
    this._fallbackView = null;
    this._pipeline = null;
    this._bindGroup = null;
    this._bindGroupLayout = null;
    this._boundScenePos = null;
  }
}
