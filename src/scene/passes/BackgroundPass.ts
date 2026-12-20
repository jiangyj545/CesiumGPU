import type { Context } from '../../renderer/Context';
import type { Color } from '../../math/Color';
import type { TargetFormatAware } from '../../effect/EffectManager';
import type { GBufferPass } from './GBufferPass';
import type { IPass } from './IPass';

/** 背景色 UBO 字节数：2 个 vec4<f32> = 32 B（全 vec4，两种 vec2 对齐规则下布局一致）。 */
export const BACKGROUND_UNIFORM_BYTES = 32;

/** UBO 偏移（字节）：color = (r, g, b, a)，flags = (线性目标标志, 0, 0, 0)。 */
export const BACKGROUND_UNIFORM_OFFSETS = { color: 0, flags: 16 } as const;

/**
 * 可混合（renderable + blendable）的目标格式——只有这些才开 src-alpha 混合；其余格式
 * （如需特性的 rgba32float）不开混合，原样替换像素。引擎场景目标只用到这几族。
 */
const BLENDABLE_TARGET_FORMATS: ReadonlySet<GPUTextureFormat> = new Set<GPUTextureFormat>([
  'rgba8unorm', 'rgba8unorm-srgb', 'bgra8unorm', 'bgra8unorm-srgb',
  'rgba16float', 'rgb10a2unorm', 'rg11b10ufloat',
]);

/**
 * 目标是否为「线性域」附件：浮点场景 RT（rgba16float 等，着色器须写线性值，后处理再做
 * gamma）或 `*-srgb` 附件（硬件写回时编码，着色器同样写线性值）。
 * LDR 交换链（bgra8unorm / rgba8unorm）= 显示色直通，返回 false。
 */
export function isLinearColorTarget(format: GPUTextureFormat): boolean {
  return format.includes('float') || format.endsWith('-srgb');
}

/** 颜色净化（null 安全）：null → null；非有限数 → 0；RGB 下限 0（上限不夹：HDR 目标允许 > 1，unorm 由硬件夹）；alpha 夹到 [0, 1]。 */
export function sanitizeBackgroundColor(c: Color | null): { r: number; g: number; b: number; a: number } | null {
  if (!c) return null;
  const fin = (v: number): number => (Number.isFinite(v) ? v : 0);
  return {
    r: Math.max(0, fin(c.red)),
    g: Math.max(0, fin(c.green)),
    b: Math.max(0, fin(c.blue)),
    a: Math.min(1, Math.max(0, fin(c.alpha))),
  };
}

/**
 * 背景 WGSL：全屏三角形 + 显示色→（可选）线性 + 片元深度固定 1.0。
 * 布局：p0 = color(r, g, b, a)；p1 = flags(线性目标标志, 0, 0, 0)。UBO 32 B。
 */
export const BACKGROUND_SHADER = /* wgsl */ `
struct BackgroundUniforms {
  // x = r, y = g, z = b, w = a —— 显示色（sRGB 编码，0–1），CPU 原样下发
  color: vec4<f32>,
  // x = 1 → 目标为线性域（rgba16float 场景 RT / *-srgb 附件）：显示色先 pow(2.2) 转线性
  flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> bg: BackgroundUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
  );
  let uv = uvs[vid];
  var out: VsOut;
  // uv.y = 0 在屏顶（NDC +1），uv.y = 1 在屏底（NDC -1）——全屏 pass 的竖直翻转约定
  out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  return out;
}

struct FsOut {
  @location(0) color: vec4<f32>,
  @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main() -> FsOut {
  var out: FsOut;
  var rgb = max(bg.color.rgb, vec3<f32>(0.0));
  if (bg.flags.x > 0.5) {
    rgb = pow(rgb, vec3<f32>(2.2));
  }
  out.color = vec4<f32>(rgb, clamp(bg.color.a, 0.0, 1.0));
  // 片元深度固定 1.0 = GBuffer 深度清屏值（天空像素）；管线 depthCompare 'equal' + 不写深度
  out.depth = 1.0;
  return out;
}
`;

/**
 * BackgroundPass - 场景背景色（F 清单包 D，2026-12-06）。
 *
 * 只在**没有任何几何的像素**上画 `scene.backgroundColor`（天空）。插在
 * `Scene._renderPasses` 的 Lighting 之后、Overlay / Transparent 之前：
 *
 *   - 全屏三角形（3 顶点，无顶点缓冲），颜色附件 = 当前场景目标（交换链或
 *     rgba16float 离屏 RT），`loadOp: 'load'`（绝不 clear——目标里已经是光照结果）；
 *   - 深度附件 = GBuffer 深度（`depth32float`，标准 Z，清屏值 1.0），以
 *     `depthReadOnly: true` 只读挂载；管线 `depthCompare: 'equal'` +
 *     `depthWriteEnabled: false`，片元着色器把深度写死为 1.0（`@builtin(frag_depth)`）→
 *     深度仍等于清屏值 1.0 的像素（没有不透明几何）才通过比较，有几何的像素原样保留。
 *     用 `@builtin(frag_depth)` 而不是靠顶点插值：三个顶点 z/w 都是 1.0 时插值结果
 *     理论上为 1.0，但光栅化的重心加权可能差 1 ULP（0.99999994），`equal` 就会整片失败；
 *   - 之后 Overlay / WBOIT 累积照常按 GBuffer 深度做 `less` 测试——本 pass 不写深度，
 *     天空上的公告板 / 半透明图元行为不变。
 *
 * **颜色域**（引擎约定，查证见 `.omc/handoffs/f-list-impl-d.md` §1）：`Color` 是 sRGB
 * **显示色**（`fromCssColorString` = 字节 / 255，实体材质 / 折线颜色都直接当显示色用）。
 *   - LDR 目标（postProcess 关，交换链 `preferredFormat`，非 `-srgb`）：光照 pass 对地表
 *     像素不做 Reinhard / gamma、影像显示色原样写回——背景色同样**原样写入**；
 *   - HDR 目标（postProcess 开，`_sceneColorRT` = rgba16float 线性域）：着色器
 *     `pow(c, 2.2)` 转线性（2.2 = `ToneMappingPass` gamma 1/2.2 的逆），再由后处理
 *     tone curve + gamma 压回显示域。`*-srgb` 附件同理写线性值（由硬件编码）。
 *   alpha：按 src-alpha 与底下的 Lighting 清屏色混合（alpha = 1 完全覆盖，0 = 保留）。
 *
 * **零回归**：颜色纯黑（RGB 全 0，含缺省 `{0,0,0,1}`）→ {@link execute} 开头早退，
 * 不编码任何命令；管线 / UBO / 绑定组全部懒创建——缺省路径既不改画面也不分配 GPU 资源。
 *
 * 实现 `TargetFormatAware`：Scene.render 每帧下发当前目标格式（同格式幂等早退），
 * 变更即重建管线（目标格式是管线片段输出的属性）。深度视图每帧经
 * `GBufferPass.getDepthView()` 现取——resize 后 GBuffer 重建纹理，不能缓存。
 */
export class BackgroundPass implements IPass, TargetFormatAware {
  readonly label = 'BackgroundPass';

  private readonly _context: Context;
  private readonly _gbufferPass: GBufferPass;
  /** 当前背景色（null = 关闭）。持有引用：原地改 `scene.backgroundColor.red` 即时生效。 */
  private _color: Color | null;
  private _targetFormat: GPUTextureFormat;
  private _pipeline: GPURenderPipeline | null = null;
  private _uniformBuffer: GPUBuffer | null = null;
  private _bgl: GPUBindGroupLayout | null = null;
  private _bindGroup: GPUBindGroup | null = null;
  private readonly _uboData: Float32Array<ArrayBuffer> =
    new Float32Array(new ArrayBuffer(BACKGROUND_UNIFORM_BYTES));
  /**
   * 上传去重：`_uboData` 的 u32 位视图 + 上次已上传载荷的位快照（null = 尚未上传 → 下一次必写）。
   * 颜色 / 线性标志都没变 → 跳过 writeBuffer；任一字节变化都上传（逐位一致）。
   */
  private readonly _uboBits: Uint32Array<ArrayBuffer> =
    new Uint32Array(this._uboData.buffer, this._uboData.byteOffset, BACKGROUND_UNIFORM_BYTES / 4);
  private _uboUploaded: Uint32Array<ArrayBuffer> | null = null;
  /** 颜色净化的复用输出对象（语义同 {@link sanitizeBackgroundColor}，零每帧分配）。 */
  private readonly _colorScratch = { r: 0, g: 0, b: 0, a: 0 };
  /** render pass 描述符复用：只改 view（WebGPU 在 beginRenderPass 调用时同步读取字典）。 */
  private readonly _colorAttachment: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    loadOp:  'load', // 目标里已是光照结果——只覆盖天空像素，绝不能 clear
    storeOp: 'store',
  };
  private readonly _passDescriptor: GPURenderPassDescriptor = {
    label: 'Background Pass',
    colorAttachments: [this._colorAttachment],
    depthStencilAttachment: {
      // 只读挂 GBuffer 深度（depthReadOnly 时不许写 depthLoadOp / depthStoreOp）
      view: null as unknown as GPUTextureView,
      depthReadOnly: true,
    },
  };
  private _destroyed = false;
  /** 线性目标下游是否还有色调映射 + gamma（见 {@link setToneMapped}）。 */
  private _toneMapped = true;
  /** execute 因资源未建而跳过时只警告一次。 */
  private _warnedUnprepared = false;

  /**
   * @param context      只用 `device` 与 `preferredFormat`
   * @param gbufferPass  深度来源（只读挂载）
   * @param targetFormat 初始目标格式；缺省 = `context.preferredFormat`（LDR 旧路径）
   */
  constructor(context: Context, gbufferPass: GBufferPass, targetFormat?: GPUTextureFormat) {
    this._context = context;
    this._gbufferPass = gbufferPass;
    this._color = null;
    this._targetFormat = targetFormat ?? context.preferredFormat ?? 'bgra8unorm';
  }

  /** 当前背景色（null = 关闭）。 */
  get color(): Color | null {
    return this._color;
  }

  /** 当前目标格式（Scene 每帧经 setTargetFormat 下发）。 */
  get targetFormat(): GPUTextureFormat {
    return this._targetFormat;
  }

  /**
   * 是否会画：有颜色且 RGB 不全为 0（按净化后的值判：NaN / 负数视作 0）。
   * `false` 时 execute 不编码任何命令。
   */
  get active(): boolean {
    const c = this._colorScratch;
    return this._sanitizeInto(c) && (c.r !== 0 || c.g !== 0 || c.b !== 0);
  }

  /** 设置背景色；null / 纯黑 = 关闭。 */
  setColor(color: Color | null): void {
    this._color = color;
  }

  /**
   * 线性目标下游是否还会做色调映射 + gamma（缺省 true）。postProcess 开启且
   * `toneMapping === 'none'` 时 ToneMappingPass 是直通（不做 gamma）——此时背景色必须按
   * 显示色直写（不做 pow(2.2)），否则天空 = 设定值的 2.2 次方且与直通的地表不同域
   * （独立检查 2026-12-06 W1-1）。Scene 每帧按当前后处理状态下发。
   */
  setToneMapped(toneMapped: boolean): void {
    this._toneMapped = toneMapped;
  }

  /** TargetFormatAware：目标格式变更 → 重建管线（已建过资源时立即重建，否则留给 prepare）。 */
  setTargetFormat(format: GPUTextureFormat): void {
    if (format === this._targetFormat) return;
    this._targetFormat = format;
    this._pipeline = null;
    if (this._uniformBuffer) this._buildPipeline();
  }

  /**
   * 幂等：UBO / 绑定组布局 / 绑定组 / 管线各只建一次。
   * 颜色未设 / 纯黑时直接返回——缺省路径不分配任何 GPU 资源（设色后由 execute 触发）。
   */
  prepare(): void {
    if (this._destroyed || !this.active) return;
    const device = this._context.device;
    if (!device) return;
    if (!this._uniformBuffer) {
      this._uniformBuffer = device.createBuffer({
        label: 'BackgroundPass.UBO',
        size:  BACKGROUND_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    if (!this._bgl) {
      this._bgl = device.createBindGroupLayout({
        label: 'BackgroundPass.BGL',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ],
      });
    }
    if (!this._bindGroup) {
      this._bindGroup = device.createBindGroup({
        label: 'BackgroundPass.BG',
        layout: this._bgl,
        entries: [{ binding: 0, resource: { buffer: this._uniformBuffer } }],
      });
    }
    if (!this._pipeline) this._buildPipeline();
  }

  /**
   * @inheritdoc IPass
   * `_time` 未使用（背景色无动画）。颜色为黑 / 未准备 → 不编码任何命令。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, _time?: number): void {
    if (this._destroyed) return;
    const c = this._colorScratch;
    const hasColor = this._sanitizeInto(c);
    // 缺省黑 / 关闭：不编码任何命令（缺省路径逐字节不变）
    if (!hasColor || (c.r === 0 && c.g === 0 && c.b === 0)) return;
    if (!this._pipeline || !this._bindGroup || !this._uniformBuffer) this.prepare();
    if (!this._pipeline || !this._bindGroup || !this._uniformBuffer) {
      // 正常路径走不到这里（prepare 同步建资源）；只在 device 不可用时发生——警告一次，不逐帧刷屏
      if (!this._warnedUnprepared) {
        this._warnedUnprepared = true;
        console.warn('BackgroundPass.execute: not prepared (device unavailable) — background not drawn this session');
      }
      return;
    }

    this._uboData[0] = c.r;
    this._uboData[1] = c.g;
    this._uboData[2] = c.b;
    this._uboData[3] = c.a;
    // x = 线性目标标志（HDR 场景 RT / *-srgb 附件，且下游还会做色调映射 + gamma）；y/z/w 保留 = 0
    this._uboData[4] = isLinearColorTarget(this._targetFormat) && this._toneMapped ? 1 : 0;
    this._uboData[5] = 0;
    this._uboData[6] = 0;
    this._uboData[7] = 0;
    // 逐位去重：颜色 / 线性标志与上次已上传载荷逐 32 位相同 → 跳过上传
    const bits = this._uboBits;
    const uploaded = this._uboUploaded;
    let dirty = true;
    if (uploaded) {
      dirty = false;
      for (let i = 0; i < bits.length; i++) {
        if (bits[i] !== uploaded[i]) { dirty = true; break; }
      }
    }
    if (dirty) {
      this._context.device.queue.writeBuffer(this._uniformBuffer, 0, this._uboData);
      (this._uboUploaded ??= new Uint32Array(bits.length)).set(bits);
    }

    this._colorAttachment.view = target;
    (this._passDescriptor.depthStencilAttachment as GPURenderPassDepthStencilAttachment).view =
      this._gbufferPass.getDepthView();
    const pass = encoder.beginRenderPass(this._passDescriptor);
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.draw(3); // 全屏三角形
    pass.end();
  }

  /** 幂等：释放 UBO；之后 execute 不再编码。重复调用安全。 */
  destroy(): void {
    this._destroyed = true;
    this._uniformBuffer?.destroy();
    this._uniformBuffer = null;
    this._pipeline = null;
    this._bindGroup = null;
    this._bgl = null;
    this._uboUploaded = null;
  }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * 把当前颜色的净化结果写进 `out`（与 {@link sanitizeBackgroundColor} 逐项同语义：null → false；
   * 非有限 → 0；RGB 下限 0、不设上限；alpha 夹 [0,1]）。零分配，供 {@link active} / {@link execute} 共用。
   */
  private _sanitizeInto(out: { r: number; g: number; b: number; a: number }): boolean {
    const color = this._color;
    if (!color) return false;
    const r = color.red, g = color.green, b = color.blue, a = color.alpha;
    out.r = Math.max(0, Number.isFinite(r) ? r : 0);
    out.g = Math.max(0, Number.isFinite(g) ? g : 0);
    out.b = Math.max(0, Number.isFinite(b) ? b : 0);
    out.a = Math.min(1, Math.max(0, Number.isFinite(a) ? a : 0));
    return true;
  }

  private _buildPipeline(): void {
    const device = this._context.device;
    if (!device || !this._bgl) return;
    const module = device.createShaderModule({
      label: 'BackgroundPass.WGSL',
      code:  BACKGROUND_SHADER,
    });
    const target: GPUColorTargetState = { format: this._targetFormat };
    if (BLENDABLE_TARGET_FORMATS.has(this._targetFormat)) {
      // 显示色 alpha = 覆盖度：1 完全替换 Lighting 清屏色，0 保留
      target.blend = {
        color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' },
      };
    }
    this._pipeline = device.createRenderPipeline({
      label: 'BackgroundPass.Pipeline',
      layout: device.createPipelineLayout({
        label: 'BackgroundPass.PL',
        bindGroupLayouts: [this._bgl],
      }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [target] },
      primitive: { topology: 'triangle-list' },
      depthStencil: {
        format:            'depth32float', // = GBufferPass 深度附件格式
        depthWriteEnabled: false,          // 只读：不改 GBuffer 深度
        depthCompare:      'equal',        // 片元深度 1.0 == 清屏值 → 天空像素
      },
    });
  }
}

export default BackgroundPass;
