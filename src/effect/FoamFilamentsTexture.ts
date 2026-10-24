import { Context } from '../renderer/Context';
import { MipmapGenerator } from '../renderer/MipmapGenerator';

/**
 * 细丝泡沫贴图采样参数表（单一来源，WGSL 侧 OceanFFTShader.ts 泡沫段按
 * 同值内联；测试 tests/effect/foamFilaments.spec.ts 对本表断言防漂移）。
 *
 * 数值对齐参考实现 vue3-threejs water/foam.ts 的 foamCoverage：
 * - filaments 主尺度：foamUV * vec2(0.055, 0.038)（风波向/法向各向异性平铺）
 * - detail 尺度：mat2(0.8,-0.6,0.6,0.8) * foamUV * vec2(0.17,0.13) + 0.37
 *   （旋转 0.8/-0.6/.6/.8 + 偏移 0.37 破层间形状对齐）
 * - 调制语义（不加底、不填孔隙）：pattern = filaments * mix(0.85, 1, detail)
 *   ——minified detail 不得在透明孔隙引入常数灰底，故只乘不加
 * - 漂移：参考 foamPosition - 风向量*uWind*.035*uTime；本引擎渲染 UBO 无
 *   风速字段，按 96 页默认 12 m/s × 0.035 ≈ 0.42 m/s 固定漂移速度。
 */
export const FOAM_FILAMENTS_PARAMS = {
  /** 主尺度（foamUV 乘数，米 → uv）。 */
  filamentsScale: [0.055, 0.038],
  /** detail 层旋转矩阵（行主序 mat2，参考 foam.ts 同值）。 */
  detailRotate: [0.8, -0.6, 0.6, 0.8],
  /** detail 尺度（foamUV 乘数）。 */
  detailScale: [0.17, 0.13],
  /** detail 层域偏移（破两层形状对齐）。 */
  detailOffset: 0.37,
  /** 调制下限：pattern = filaments * mix(此值, 1, detail)。 */
  detailMixLo: 0.85,
  /** 漂移速度 m/s（对齐参考 uWind(12) * 0.035，渲染端 ocean.time * 此值）。 */
  driftSpeed: 0.42,
  /** 96 页默认贴图地址（相对示例页目录，页面侧加 ../ 前缀）。 */
  defaultUrl: 'images/foam-filaments.png',
} as const;

/**
 * 相对路径拼接（纯函数，测试用）：baseDir 以 / 结尾规范化后拼 relPath，
 * 解析「.」「..」段——示例页在 /examples/ 下，传 '../' 即回到站点根。
 * 无 location 依赖（Node vitest 可跑）；输出为站点根相对路径。
 */
export function resolveTextureUrl(baseDir: string, relPath: string): string {
  const base = baseDir.endsWith('/') ? baseDir : `${baseDir}/`;
  const out: string[] = [];
  for (const seg of `${base}${relPath}`.split('/')) {
    if (seg === '..') out.pop();
    else if (seg !== '.' && seg !== '') out.push(seg);
  }
  return out.join('/');
}

/**
 * FoamFilamentsTexture - 细丝状泡沫贴图（PNG → GPUTexture，一次性资源）。
 *
 * 资产 public/images/foam-filaments.png：R 通道 = 覆盖率（源图已做透明覆盖
 * 提取 + 线性化，孔隙 alpha=0）。R 通道采样值即泡沫覆盖率调制因子。
 *
 * 加载管线（load 静态方法，异步）：
 *   fetch → blob → createImageBitmap → 建全 mip 链纹理 → level 0 经
 *   copyExternalImageToTexture 上传 → MipmapGenerator 补齐 mip 链。
 *
 * mip 链语义（参考实现强调「先提取透明覆盖再 mip」）：源图孔隙在 mip 化后
 * 远处自然平均成薄纱（低覆盖率半透明），而非被 alpha 合成填实——资产侧已
 * 保证，本类只负责完整 mip 链 + repeat/linear/aniso 采样（与 FoamPatternTexture
 * 同款参数）。
 *
 * 格式 rgba8unorm（核心可过滤 + 可渲染，MipmapGenerator blit 直接支持；
 * R=覆盖率 / GBA 保留）。海面 BGL 侧 sampleType:'float'（filterable）兼容。
 *
 * 幂等性：`load()` 一次成型；`destroy()` 后 view/sampler 返回 null，实例
 * 不可再用；重复 destroy 为空操作。
 */
export class FoamFilamentsTexture {
  /** 纹理宽（像素）。 */
  readonly width: number;
  /** 纹理高（像素）。 */
  readonly height: number;

  private readonly _context: Context;
  private readonly _mipmapGenerator = new MipmapGenerator();
  private _texture: GPUTexture | null = null;
  private _view: GPUTextureView | null = null;
  private _sampler: GPUSampler | null = null;
  private _destroyed = false;

  private constructor(context: Context, width: number, height: number) {
    this._context = context;
    this.width = width;
    this.height = height;
  }

  /**
   * 从 URL 异步加载并建全 mip 链（网络失败 / 解码失败抛错，调用方自行兜底）。
   *
   * @param context 已 initialize 的引擎上下文
   * @param url 贴图地址（站点根或页面相对均可，fetch 自行解析）
   */
  static async load(context: Context, url: string): Promise<FoamFilamentsTexture> {
    if (!context.initialized) {
      throw new Error('FoamFilamentsTexture: Context.initialize() must complete first.');
    }

    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`FoamFilamentsTexture: fetch ${url} failed with ${res.status}.`);
    }
    const bitmap = await createImageBitmap(await res.blob());
    if (bitmap.width < 1 || bitmap.height < 1) {
      bitmap.close();
      throw new Error(`FoamFilamentsTexture: ${url} decoded to empty image.`);
    }

    const instance = new FoamFilamentsTexture(context, bitmap.width, bitmap.height);
    instance._upload(bitmap);
    bitmap.close();
    return instance;
  }

  /** 建 mip 链纹理 → level 0 上传 → MipmapGenerator 补齐（私有，load 专用）。 */
  private _upload(source: ImageBitmap): void {
    const device = this._context.device;
    const texture = device.createTexture({
      label: 'FoamFilamentsTexture',
      size: [this.width, this.height],
      format: 'rgba8unorm',
      mipLevelCount: MipmapGenerator.requiredMipLevelCount(this.width, this.height),
      usage: GPUTextureUsage.TEXTURE_BINDING     // 海面 shader 采样
           | GPUTextureUsage.COPY_DST            // level 0 图片上传
           | GPUTextureUsage.RENDER_ATTACHMENT,  // MipmapGenerator 逐级 blit 目标
    });
    device.queue.copyExternalImageToTexture(
      { source },
      { texture },
      [this.width, this.height],
    );
    // 上传已入队，MipmapGenerator 自建 encoder 后提交，队列保序。
    this._mipmapGenerator.generateMips(device, texture, 'rgba8unorm');

    this._texture = texture;
    this._view = texture.createView({
      label: 'FoamFilamentsTexture.View',
      dimension: '2d', // 默认覆盖全 mip 链，采样用
    });
    this._sampler = device.createSampler({
      label: 'FoamFilamentsTexture.Sampler',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 8,
    });
  }

  /** rgba8unorm 2d 全 mip 链纹理视图（采样用）。加载前 / destroy 后为 null。 */
  get view(): GPUTextureView | null {
    return this._view;
  }

  /** repeat + linear（含 aniso 8x）采样器。加载前 / destroy 后为 null。 */
  get sampler(): GPUSampler | null {
    return this._sampler;
  }

  /** 释放 GPU 资源。之后实例不可再用（view/sampler 返回 null）。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._texture?.destroy();
    this._texture = null;
    this._view = null;
    this._sampler = null;
  }
}
