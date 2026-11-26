import { createCanvasSurface } from './TopRowBlackFill';
import type { CanvasSurface } from './TopRowBlackFill';

/**
 * UniformLightGreyTile - 「此级别下无影像」浅灰占位图判定。
 *
 * 数据事实（主会话 2026-11-27 实测天地图 img_w，256×256 JPEG）：
 * - 占位图（渤海湾 L15；L15–L18 是同一张）：均值 RGB (227, 226, 222)，标准差
 *   约 6，99.2% 像素各通道 ∈ [180, 250] 且通道差 ≤ 20；最暗 162（中间一行
 *   文字），最亮 242。
 * - 真实影像：同一海域 L14 均值 (4, 7, 14)（深色海面）；北京 L18 均值
 *   (128, 131, 124)，标准差约 50，浅灰像素只占 11%。
 * 所以「≥ 97% 的像素是浅灰」是一条两边都很宽的判别线。
 *
 * 误判（雪原、盐湖、云盖、浅色水泥地这类大面积均匀浅色的真实影像）的后果
 * 只是被判中的那块瓦片不显示、它的父块停止细化（保留父块纹理，见
 * ImageryLayer._noDataBeyond）——不会出空洞，只是那一处少细化。
 *
 * 结构：纯函数 {@link lightGreyRatio} / {@link isUniformLightGreyTileRgba}
 * 吃 RGBA 缓冲 + 宽高（node 可测）；画布包装 {@link isUniformLightGreyTile}
 * 负责 drawImage 缩小取样（浏览器用）。
 */

/** 浅灰下限（含）：R/G/B 各自不得低于它。占位图文字最暗 162、底色 227。 */
export const LIGHT_GREY_MIN = 180;

/** 浅灰上限（含）：R/G/B 各自不得超过它。占位图最亮 242；纯白 255 不算。 */
export const LIGHT_GREY_MAX = 250;

/** 通道差上限（含）：max(R,G,B) − min(R,G,B)。占位图偏暖，R−B ≈ 5。 */
export const LIGHT_GREY_MAX_SPREAD = 20;

/** 浅灰占比达到它（含）即判为占位图。实测占位图 99.2%，真实影像 ≤ 11%。 */
export const PLACEHOLDER_LIGHT_GREY_RATIO = 0.97;

/**
 * 取样画布边长（px）：256 的瓦片缩到 32×32，共 1024 个样本。占位图里文字
 * 只占 0.8% 的像素，1024 个点采样下来非浅灰样本期望 ≈ 8 个、标准差 ≈ 2.9，
 * 而判定线允许 30 个（3%），相距约 8 个标准差——样本数够用，画布又足够小。
 */
export const PLACEHOLDER_SAMPLE_SIZE = 32;

/**
 * 纯函数：RGBA 缓冲（getImageData 输出，行主序、每像素 4 字节）里「浅灰」
 * 像素的占比。浅灰 = 三通道都 ∈ [LIGHT_GREY_MIN, LIGHT_GREY_MAX] 且
 * max − min ≤ LIGHT_GREY_MAX_SPREAD。不看 alpha（影像瓦片不透明）。
 * 宽高非正或缓冲不足 `width × height × 4` 字节时返回 0（不除零、不出 NaN）。
 */
export function lightGreyRatio(
  pixels: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): number {
  const count = width * height;
  if (count <= 0 || pixels.length < count * 4) return 0;

  let light = 0;
  for (let p = 0; p < count; p++) {
    const o = p * 4;
    const r = pixels[o];
    const g = pixels[o + 1];
    const b = pixels[o + 2];
    if (r < LIGHT_GREY_MIN || r > LIGHT_GREY_MAX) continue;
    if (g < LIGHT_GREY_MIN || g > LIGHT_GREY_MAX) continue;
    if (b < LIGHT_GREY_MIN || b > LIGHT_GREY_MAX) continue;
    const hi = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const lo = r < g ? (r < b ? r : b) : (g < b ? g : b);
    if (hi - lo > LIGHT_GREY_MAX_SPREAD) continue;
    light++;
  }
  return light / count;
}

/**
 * 纯函数：RGBA 缓冲是否为占位图（浅灰占比 ≥ PLACEHOLDER_LIGHT_GREY_RATIO）。
 * 与 {@link isUniformLightGreyTile} 的判定完全一致，只差「谁来取样」。
 */
export function isUniformLightGreyTileRgba(
  pixels: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): boolean {
  return lightGreyRatio(pixels, width, height) >= PLACEHOLDER_LIGHT_GREY_RATIO;
}

/**
 * 缺省取样画布：模块级复用的一张 PLACEHOLDER_SAMPLE_SIZE × PLACEHOLDER_SAMPLE_SIZE
 * 小画布，首次调用时创建。`undefined` = 还没创建过；node 下创建不出来，记成
 * `null`，之后的调用直接按「无从判定」放行。
 */
let sampleSurface: CanvasSurface | null | undefined;

function getSampleSurface(): CanvasSurface | null {
  if (sampleSurface === undefined) {
    sampleSurface = createCanvasSurface(PLACEHOLDER_SAMPLE_SIZE, PLACEHOLDER_SAMPLE_SIZE);
  }
  return sampleSurface;
}

/**
 * 画布包装：把位图缩小画到取样画布上读回像素，交给
 * {@link isUniformLightGreyTileRgba} 判定。
 *
 * - 取样画布用完不弃、模块级复用（每次只画 32×32，不为每张瓦片新建画布）；
 *   每次绘制前先 clearRect——drawImage 会把透明像素与画布原有内容合成，
 *   不清空的话上一张瓦片会从透明 PNG 的空洞里透出来。
 * - `willReadFrequently` 让 Chrome 用 CPU 画布，getImageData 不走 GPU 回读；
 *   平滑质量取 medium（双线性 + mipmap），8 倍缩小近似面积平均，文字笔画
 *   被摊进底色，占比更贴近整图的 99.2%。
 * - `canvasFactory` 只为测试注入（node 没有 canvas）；不传用缺省画布。
 * - 环境不支持 canvas（画布或 2D 上下文拿不到）→ 返回 false：判不了就当
 *   不是占位图，行为退回「没有这个功能」，绝不把正常瓦片拦下来。
 */
export function isUniformLightGreyTile(
  image: ImageBitmap | CanvasSurface,
  canvasFactory?: () => CanvasSurface | null
): boolean {
  const surface = canvasFactory !== undefined ? canvasFactory() : getSampleSurface();
  if (surface === null) return false;

  const ctx = surface.getContext('2d', { willReadFrequently: true }) as
    | CanvasRenderingContext2D
    | OffscreenCanvasRenderingContext2D
    | null;
  if (ctx === null) return false;

  const width  = surface.width;
  const height = surface.height;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'medium';
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(image, 0, 0, width, height);
  const data = ctx.getImageData(0, 0, width, height).data;
  return isUniformLightGreyTileRgba(data, width, height);
}
