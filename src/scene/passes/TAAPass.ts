import type { Context } from '../../renderer/Context';
import { RenderTexture } from '../../renderer/RenderTexture';
import type { GBufferPass } from './GBufferPass';
import type { IPass } from './IPass';
import type { TargetFormatAware } from '../../effect/EffectManager';
import { TAA_PARAMS_UBO_SIZE, TAA_SHADER } from '../../shaders/TAAShader';

/**
 * TAAPass - 时域抗锯齿 resolve（implements {@link IPass} + {@link TargetFormatAware}）。
 *
 * 设计稿：`.omc/plans/tier3/wave2-taa.md` §5.2（RT 清单）/ §5.5（每帧步骤）。
 * 本批次只交付「零件」：pass 不接进 Scene；参数 UBO 的 256 B 由调用方
 *（TaaController / Scene 接线批次）打包后经 {@link execute} 传入，本类只建缓冲、
 * 不解释任何字段；`autoReset` 由本类检测「首帧 / RT 尺寸变化 / postProcess 模式翻转」，
 * 调用方再 OR 自己的「手动 reset / 开关切换」。
 *
 * 帧内约定（调用方顺序）：
 *   1. `beginFrame(W, H, postProcessEnabled)` → 本帧 scene / resolve 视图（见 {@link TaaFrameViews}）；
 *   2. TAA 之前的 pass 与 scene 层特效写 scene 目标（LDR = `sceneView`，HDR = Scene 的 `_sceneColorRT`）；
 *   3. `execute(encoder, params, sceneColorView?)`：读场景色 + 历史 → 写显示输出 + 历史（ping-pong）；
 *   4. `endFrame()`：推进帧号（决定下一帧历史读 / 写换边）、清 autoReset、推进 RT 退役队列。
 *
 * RT 清单（设计稿 §5.2）：
 *   - `TAA.SceneColor`（preferredFormat）：仅 LDR（postProcess 关）存在，TAA 的输入；
 *   - `TAA.Resolve`（rgba16float）：仅 HDR（postProcess 开）存在，TAA 的输出；
 *   - `TAA.History0/1`（rgba16float）：ping-pong；第 k 帧写 `[k & 1]`、读 `[(k+1) & 1]`。
 *     历史必须是 f16：8 位历史会累积舍入偏置（设计稿 §5.2）。
 */

/** 历史 / HDR resolve 的固定格式（rgba16float 可过滤，核心规范保证）。 */
const HISTORY_FORMAT: GPUTextureFormat = 'rgba16float';

/** `beginFrame` 的返回值：调用方按模式各取一个（另一个为 null）。 */
export interface TaaFrameViews {
  /** TAA 之前的场景色写目标（仅 LDR 模式非 null：本 pass 自持的 scene RT）。 */
  sceneView: GPUTextureView | null;
  /** TAA 之后所有绘制写这里（仅 HDR 模式非 null：resolve RT）。 */
  resolveView: GPUTextureView | null;
}

/**
 * 区分 TAA 专用载荷（typed array）与 IPass 兼容签名里的 target（GPUTextureView）。
 * 返回类型收窄到 `ArrayBufferView<ArrayBuffer>`：TS 5.7 起 `BufferSource` 要求底层是
 * `ArrayBuffer`（`ArrayBufferView<ArrayBufferLike>` 不再兼容 `queue.writeBuffer`）。
 */
function isArrayBufferView(v: unknown): v is ArrayBufferView<ArrayBuffer> {
  return typeof v === 'object' && v !== null && 'byteLength' in v && 'buffer' in v;
}

export class TAAPass implements IPass, TargetFormatAware {
  readonly label = 'TAAPass';

  private readonly _context: Context;
  private readonly _gbufferPass: GBufferPass;

  private _paramsUBO: GPUBuffer | null = null;
  private _sampler: GPUSampler | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private _shaderModule: GPUShaderModule | null = null;
  /** 按输出格式（preferredFormat / rgba16float）缓存管线（设计稿 §5.2）。 */
  private readonly _pipelines = new Map<GPUTextureFormat, GPURenderPipeline>();
  /** Scene 经 setTargetFormat 下发的场景目标格式（协议标识；LDR 管线实际取
   *  `context.preferredFormat`——交换链格式，见 execute 内的注释）。 */
  private _targetFormat: GPUTextureFormat;

  private readonly _sceneRT: RenderTexture;
  private readonly _resolveRT: RenderTexture;
  private readonly _history: readonly [RenderTexture, RenderTexture];

  private _width = 0;
  private _height = 0;
  /** 本 pass 自己的帧计数（只决定历史 ping-pong 的读 / 写换边）。 */
  private _frame = 0;
  private _postProcess = false;
  private _modeKnown = false;
  /** 首帧 / RT 尺寸变化 / postProcess 翻转时置位；endFrame 清除（调用方一帧内读）。 */
  private _autoReset = false;

  private _lastCurr: GPUTextureView | null = null;
  private _lastHist: GPUTextureView | null = null;
  private _lastDepth: GPUTextureView | null = null;
  private _lastWorld: GPUTextureView | null = null;

  private _destroyed = false;

  constructor(context: Context, gbufferPass: GBufferPass) {
    this._context = context;
    this._gbufferPass = gbufferPass;
    this._targetFormat = context.preferredFormat;
    this._sceneRT = new RenderTexture(context.device, context.preferredFormat, 'TAA.SceneColor');
    this._resolveRT = new RenderTexture(context.device, HISTORY_FORMAT, 'TAA.Resolve');
    this._history = [
      new RenderTexture(context.device, HISTORY_FORMAT, 'TAA.History0'),
      new RenderTexture(context.device, HISTORY_FORMAT, 'TAA.History1'),
    ];
  }

  /** 本帧是否应丢弃历史（首帧 / 尺寸变化 / postProcess 模式翻转由本 pass 检测）。 */
  get resetPending(): boolean {
    return this._autoReset;
  }

  /** 幂等初始化：参数 UBO / 采样器 / BGL（管线按输出格式惰性建）。 */
  prepare(): void {
    if (this._destroyed || this._bgl) return;
    const device = this._context.device;
    this._paramsUBO = device.createBuffer({
      label: 'TAAPass.ParamsUBO',
      size: TAA_PARAMS_UBO_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._sampler = device.createSampler({
      label: 'TAAPass.LinearClamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    const FRAG = GPUShaderStage.FRAGMENT;
    this._bgl = device.createBindGroupLayout({
      label: 'TAAPass.BGL0',
      entries: [
        { binding: 0, visibility: FRAG, buffer: { type: 'uniform' } },
        { binding: 1, visibility: FRAG, texture: { sampleType: 'float' } },
        { binding: 2, visibility: FRAG, texture: { sampleType: 'float' } },
        { binding: 3, visibility: FRAG, texture: { sampleType: 'depth' } },
        { binding: 4, visibility: FRAG, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: FRAG, sampler: { type: 'filtering' } },
      ],
    });
  }

  /** TargetFormatAware：LDR 输出格式变更 → 清空管线缓存（HDR 输出恒为 rgba16float）。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._targetFormat === format) return;
    this._targetFormat = format;
    this._pipelines.clear();
  }

  /**
   * 每帧开始：确保本帧所需 RT 尺寸，返回 scene / resolve 视图（按模式各取一个）。
   * 尺寸变化与 postProcess 模式翻转都会置 {@link resetPending}（历史失效）。
   */
  beginFrame(width: number, height: number, postProcessEnabled: boolean): TaaFrameViews {
    if (this._destroyed) return { sceneView: null, resolveView: null };
    this.prepare();
    const w = Math.max(1, Math.floor(width || 1));
    const h = Math.max(1, Math.floor(height || 1));
    if (!this._modeKnown || w !== this._width || h !== this._height ||
        postProcessEnabled !== this._postProcess) {
      this._autoReset = true;
    }
    this._modeKnown = true;
    this._postProcess = postProcessEnabled;
    const modeGrew = postProcessEnabled ? this._resolveRT.ensure(w, h) : this._sceneRT.ensure(w, h);
    const h0 = this._history[0].ensure(w, h);
    const h1 = this._history[1].ensure(w, h);
    if (modeGrew || h0 || h1) this._autoReset = true;
    this._width = w;
    this._height = h;
    return {
      sceneView: postProcessEnabled ? null : this._sceneRT.view,
      resolveView: postProcessEnabled ? this._resolveRT.view : null,
    };
  }

  /**
   * 执行 TAA resolve（读场景色 + 上一帧历史 → 写显示输出 + 本帧历史）。
   *
   * 签名同时兼容 {@link IPass.execute}(encoder, target, time)：第 2 参是
   * `GPUTextureView`（target）时不当作 UBO 载荷、第 3 参为 number 时忽略——
   * 本 pass 自持输出（HDR = resolve RT / LDR = 当前交换链），不消费 target。
   *
   * @param params TAA 专用：本帧 TaaParams 的 256 B 载荷（TaaController 按 §5.3
   *   打包）；省略时沿用 GPU 缓冲里的上次内容（非时域帧不走本 pass）。
   * @param sceneColorView TAA 专用：HDR 模式（postProcess 开）的输入 =
   *   `Scene._sceneColorRT.view`；LDR 模式忽略（读本 pass 自持的 scene RT）。
   */
  execute(
    encoder: GPUCommandEncoder,
    params?: ArrayBufferView<ArrayBuffer> | GPUTextureView | null,
    sceneColorView?: GPUTextureView | number | null,
  ): void {
    if (this._destroyed) return;
    this.prepare();
    const ubo = isArrayBufferView(params) ? params : null;
    const sceneView = typeof sceneColorView === 'object' && sceneColorView !== null
      ? sceneColorView
      : null;
    const currView = this._postProcess ? sceneView : this._sceneRT.view;
    if (!currView) {
      console.warn('TAAPass.execute: 缺少场景色视图（HDR 模式需传 _sceneColorRT.view）');
      return;
    }
    // LDR 输出直接写交换链，格式必须等于 context.preferredFormat（设计稿 §5.2）；
    // 不取 setTargetFormat 下发的值，避免模式错配时 attachment 校验失败。
    const outFormat = this._postProcess ? HISTORY_FORMAT : this._context.preferredFormat;
    const pipeline = this._pipelineFor(outFormat);
    const paramsUBO = this._paramsUBO;
    const sampler = this._sampler;
    const layout = this._bgl;
    const histRead = this._history[(this._frame + 1) & 1];
    const histWrite = this._history[this._frame & 1];
    if (!pipeline || !paramsUBO || !sampler || !layout ||
        !histRead.view || !histWrite.view) {
      console.warn('TAAPass.execute: 资源未就绪');
      return;
    }
    if (ubo) this._context.writeBuffer(paramsUBO, 0, ubo);

    // 绑定组在 curr / histRead / depth / worldPos 任一视图身份变化时重建
    //（G-Buffer resize、历史换边、postProcess 开关切换都会触发）。
    const gb = this._gbufferPass.textures;
    let bindGroup = this._bindGroup;
    if (!bindGroup || this._lastCurr !== currView || this._lastHist !== histRead.view ||
        this._lastDepth !== gb.depthView || this._lastWorld !== gb.worldPosView) {
      bindGroup = this._context.device.createBindGroup({
        label: 'TAAPass.BG0',
        layout,
        entries: [
          { binding: 0, resource: { buffer: paramsUBO } },
          { binding: 1, resource: currView },
          { binding: 2, resource: histRead.view },
          { binding: 3, resource: gb.depthView },
          { binding: 4, resource: gb.worldPosView },
          { binding: 5, resource: sampler },
        ],
      });
      this._bindGroup = bindGroup;
      this._lastCurr = currView;
      this._lastHist = histRead.view;
      this._lastDepth = gb.depthView;
      this._lastWorld = gb.worldPosView;
    }

    const outView = this._postProcess ? this._resolveRT.view : this._context.getCurrentTextureView();
    if (!outView) return;
    const pass = encoder.beginRenderPass({
      label: 'TAA Resolve',
      colorAttachments: [
        {
          view: outView,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: histWrite.view,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
  }

  /** 帧结束：推进 ping-pong 帧号、清 autoReset、推进自有 RT 的退役队列。 */
  endFrame(): void {
    if (this._destroyed) return;
    this._frame++;
    this._autoReset = false;
    this._history[0].onFrameEnd();
    this._history[1].onFrameEnd();
    this._sceneRT.onFrameEnd();
    this._resolveRT.onFrameEnd();
  }

  /**
   * IPass：画布尺寸变化。只标记——下一帧 `beginFrame` 按实际尺寸 ensure 并置
   * autoReset（VideoRecorder 等不经 Scene.resize 的 canvas 改尺寸也能跟上）。
   */
  resize(_width: number, _height: number): void {
    this._width = 0;
    this._height = 0;
  }

  /** 释放全部 GPU 资源；调用后本 pass 不可再用。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._paramsUBO?.destroy();
    this._paramsUBO = null;
    this._sceneRT.destroy();
    this._resolveRT.destroy();
    this._history[0].destroy();
    this._history[1].destroy();
    this._pipelines.clear();
    this._shaderModule = null;
    this._bgl = null;
    this._bindGroup = null;
    this._sampler = null;
    this._lastCurr = null;
    this._lastHist = null;
    this._lastDepth = null;
    this._lastWorld = null;
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /** 按输出格式缓存管线（fragment targets = [F_out, rgba16float]，无混合、clear 重绘）。 */
  private _pipelineFor(format: GPUTextureFormat): GPURenderPipeline | null {
    const cached = this._pipelines.get(format);
    if (cached) return cached;
    if (!this._bgl) return null;
    const device = this._context.device;
    if (!this._shaderModule) {
      this._shaderModule = device.createShaderModule({ code: TAA_SHADER, label: 'TAAPass.Shader' });
    }
    const pipeline = device.createRenderPipeline({
      label: `TAAPass.Pipeline.${format}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
      vertex: { module: this._shaderModule, entryPoint: 'vs_main' },
      fragment: {
        module: this._shaderModule,
        entryPoint: 'fs_main',
        targets: [{ format }, { format: HISTORY_FORMAT }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this._pipelines.set(format, pipeline);
    return pipeline;
  }
}
