import { afterEach, describe, expect, it, vi } from 'vitest';
import { PLACEHOLDER_TILE } from '../../src/imagery/ImageryProvider';
import { XyzImageryProvider } from '../../src/imagery/XyzImageryProvider';
import {
  LIGHT_GREY_MAX,
  LIGHT_GREY_MAX_SPREAD,
  LIGHT_GREY_MIN,
  PLACEHOLDER_LIGHT_GREY_RATIO,
  PLACEHOLDER_SAMPLE_SIZE,
  isUniformLightGreyTile,
  isUniformLightGreyTileRgba,
  lightGreyRatio,
} from '../../src/imagery/UniformLightGreyTile';
import { TileKey } from '../../src/imagery/TileKey';

/**
 * xyzPlaceholder.spec.ts – 影像源返回「此级别下无影像」占位图时的识别。
 *
 * 背景：近景选层修好以后影像会一路取到最高层级；天地图在没有高清影像覆盖的
 * 区域从 L15 起返回同一张浅灰占位图（均值 RGB (227,226,222)，99.2% 像素各通道
 * ∈ [180,250] 且通道差 ≤ 20），不识别的话这些区域近景整片变灰白块。修复后
 * XyzImageryProvider 解码完先过 isPlaceholderTile，命中即不返回这张图、改返
 * 哨兵 PLACEHOLDER_TILE（与「取瓦片失败」的 null 区分开）。
 *
 * 覆盖：
 * a. requestTile：判定为真 → 哨兵 + 位图释放；为假 / 没配判定 → 原位图；
 *    null（失败）路径不变；判定抛错按失败处理且不泄漏位图；
 * b. 预置：tianditu 默认带判定，osm / 通用 url 不带；示例页取用的静态属性
 *    就是导出的判定函数；
 * c. lightGreyRatio / isUniformLightGreyTileRgba（纯函数，构造 RGBA 缓冲）；
 * d. isUniformLightGreyTile（画布取样包装，注入假画布；node 无 canvas）。
 *
 * 断言里的数字都是手算的：占比 = 浅灰像素数 ÷ 总像素数，每个用例注释里写了
 * 分子分母。
 */

const TILE_URL = 'https://example.com/{z}/{x}/{y}.jpg';

/** 桩掉 console.warn：失败路径会告警，保持输出干净，同时拿返回的 spy 断言告警次数。 */
function silenceWarn() {
  return vi.spyOn(console, 'warn').mockImplementation(() => undefined);
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

/** 解码后的「位图」桩：记录 close 调用（判为占位 / 判定抛错时都必须释放）。 */
function fakeBitmap(): { width: number; height: number; close: ReturnType<typeof vi.fn> } {
  return { width: 256, height: 256, close: vi.fn() };
}

/** 全局桩：fetch 恒返回 `response`（缺省 200 + JPEG 魔数），createImageBitmap 返回 `bitmap`。 */
function stubTileFetch(
  bitmap: unknown,
  response?: Response
): { fetch: ReturnType<typeof vi.fn>; createImageBitmap: ReturnType<typeof vi.fn> } {
  const fetchMock = vi.fn(async () =>
    response ?? new Response(new Uint8Array([0xff, 0xd8, 0xff]).buffer, { status: 200 })
  );
  const decodeMock = vi.fn(async () => bitmap);
  vi.stubGlobal('fetch', fetchMock);
  vi.stubGlobal('createImageBitmap', decodeMock);
  return { fetch: fetchMock, createImageBitmap: decodeMock };
}

/** w×h 的 RGBA 缓冲，全部填同一颜色（alpha 缺省 255）。 */
function solid(width: number, height: number, rgba: [number, number, number, number?]): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(width * height * 4);
  for (let p = 0; p < width * height; p++) {
    buf[p * 4]     = rgba[0];
    buf[p * 4 + 1] = rgba[1];
    buf[p * 4 + 2] = rgba[2];
    buf[p * 4 + 3] = rgba[3] ?? 255;
  }
  return buf;
}

/** 就地改一个像素的 RGB（alpha 不动）。 */
function setPixel(buf: Uint8ClampedArray, width: number, x: number, y: number, rgb: [number, number, number]): void {
  const o = (y * width + x) * 4;
  buf[o]     = rgb[0];
  buf[o + 1] = rgb[1];
  buf[o + 2] = rgb[2];
}

describe('XyzImageryProvider：isPlaceholderTile 判定（requestTile 返回哨兵）', () => {
  const key = new TileKey(15, 26842, 12401);

  it('a. 判定为占位 → 返回 PLACEHOLDER_TILE（不是位图），判定拿到的就是解码位图，位图已释放', async () => {
    const warn = silenceWarn();
    const bitmap = fakeBitmap();
    stubTileFetch(bitmap);
    const judge = vi.fn(() => true);
    const provider = new XyzImageryProvider({ url: TILE_URL, isPlaceholderTile: judge });

    const result = await provider.requestTile(key);

    expect(result).toBe(PLACEHOLDER_TILE);
    expect(typeof result).toBe('symbol');
    expect(judge).toHaveBeenCalledTimes(1);
    expect(judge.mock.calls[0][0]).toBe(bitmap);
    expect(bitmap.close).toHaveBeenCalledTimes(1);
    expect(warn).not.toHaveBeenCalled();
  });

  it('a. 判定为非占位 → 原样返回解码后的位图，不释放（非占位瓦片行为不变）', async () => {
    const bitmap = fakeBitmap();
    stubTileFetch(bitmap);
    const provider = new XyzImageryProvider({ url: TILE_URL, isPlaceholderTile: () => false });

    const result = await provider.requestTile(key);

    expect(result).toBe(bitmap);
    expect(result).not.toBe(PLACEHOLDER_TILE);
    expect(bitmap.close).not.toHaveBeenCalled();
  });

  it('a. 没配判定 → 原样返回位图', async () => {
    const bitmap = fakeBitmap();
    stubTileFetch(bitmap);
    const provider = new XyzImageryProvider({ url: TILE_URL });

    expect(await provider.requestTile(key)).toBe(bitmap);
    expect(bitmap.close).not.toHaveBeenCalled();
  });

  it('a. HTTP 非 2xx → null：不解码、不判定（失败路径不变）', async () => {
    const warn = silenceWarn();
    const bitmap = fakeBitmap();
    const mocks = stubTileFetch(bitmap, new Response('no tile', { status: 404 }));
    const judge = vi.fn(() => true);
    const provider = new XyzImageryProvider({ url: TILE_URL, isPlaceholderTile: judge });

    expect(await provider.requestTile(key)).toBeNull();
    expect(mocks.fetch).toHaveBeenCalledTimes(1);
    expect(mocks.createImageBitmap).not.toHaveBeenCalled();
    expect(judge).not.toHaveBeenCalled();
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('a. fetch 抛错 → null（requestTile 永不 reject），判定不发生', async () => {
    const warn = silenceWarn();
    vi.stubGlobal('fetch', vi.fn(async () => { throw new Error('network down'); }));
    const judge = vi.fn(() => true);
    const provider = new XyzImageryProvider({ url: TILE_URL, isPlaceholderTile: judge });

    await expect(provider.requestTile(key)).resolves.toBeNull();
    expect(judge).not.toHaveBeenCalled();
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('a. 解码失败（createImageBitmap reject）→ null', async () => {
    const warn = silenceWarn();
    vi.stubGlobal('fetch', vi.fn(async () => new Response(new Uint8Array([0x00]).buffer, { status: 200 })));
    vi.stubGlobal('createImageBitmap', vi.fn(async () => { throw new Error('decode failed'); }));
    const provider = new XyzImageryProvider({ url: TILE_URL, isPlaceholderTile: () => true });

    expect(await provider.requestTile(key)).toBeNull();
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('a. 判定函数抛错 → 按取瓦片失败处理：resolve null + 告警，位图不泄漏', async () => {
    const warn = silenceWarn();
    const bitmap = fakeBitmap();
    stubTileFetch(bitmap);
    const provider = new XyzImageryProvider({
      url: TILE_URL,
      isPlaceholderTile: () => { throw new Error('judge boom'); },
    });

    await expect(provider.requestTile(key)).resolves.toBeNull();
    expect(bitmap.close).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('b. 预置：tianditu 四个图层默认带判定；osm / 通用 url 不带', () => {
    for (const layer of ['img', 'vec', 'cia', 'cva'] as const) {
      expect(typeof XyzImageryProvider.tianditu('tk', layer).isPlaceholderTile, layer).toBe('function');
    }
    expect(XyzImageryProvider.tianditu('tk').isPlaceholderTile).toBe(XyzImageryProvider.isUniformLightGreyTile);
    expect(XyzImageryProvider.osm().isPlaceholderTile).toBeUndefined();
    expect(new XyzImageryProvider({ url: TILE_URL }).isPlaceholderTile).toBeUndefined();
  });

  it('b. 预置：tianditu 工厂对 tk 做 encodeURIComponent（含 &/# 的 token 不破坏 url）', () => {
    const url = XyzImageryProvider.tianditu('abc&d#e').url;
    expect(url).toContain('T=img_w&x={x}&y={y}&l={z}&tk=abc%26d%23e');
    expect(url).not.toContain('&tk=abc&');
  });

  it('b. 静态属性 XyzImageryProvider.isUniformLightGreyTile 就是导出的判定函数（示例页经 engine 取用）', () => {
    expect(XyzImageryProvider.isUniformLightGreyTile).toBe(isUniformLightGreyTile);
  });
});

describe('lightGreyRatio / isUniformLightGreyTileRgba（纯函数：RGBA 缓冲里的浅灰占比）', () => {
  it('阈值常量与实测数据一致', () => {
    expect(LIGHT_GREY_MIN).toBe(180);
    expect(LIGHT_GREY_MAX).toBe(250);
    expect(LIGHT_GREY_MAX_SPREAD).toBe(20);
    expect(PLACEHOLDER_LIGHT_GREY_RATIO).toBe(0.97);
    expect(PLACEHOLDER_SAMPLE_SIZE).toBe(32);
  });

  it('纯浅灰（占位图底色 227,226,222）→ 占比 1，判占位', () => {
    const buf = solid(32, 32, [227, 226, 222]); // 1024/1024 浅灰
    expect(lightGreyRatio(buf, 32, 32)).toBe(1);
    expect(isUniformLightGreyTileRgba(buf, 32, 32)).toBe(true);
  });

  it('浅灰底 + 中间一小块文字色（占位图形态）→ 占比 (65536−256)/65536 = 0.99609375，判占位', () => {
    const size = 256;
    const buf = solid(size, size, [227, 226, 222]);
    // 中间 16×16 = 256 个像素写成文字色（最暗 162，低于 180 → 非浅灰）
    for (let y = 120; y < 136; y++) {
      for (let x = 120; x < 136; x++) setPixel(buf, size, x, y, [162, 160, 158]);
    }
    expect(lightGreyRatio(buf, size, size)).toBe(0.99609375); // 65280 / 65536
    expect(isUniformLightGreyTileRgba(buf, size, size)).toBe(true);
  });

  it('深色海面 (4,7,14) → 占比 0，不判', () => {
    const buf = solid(64, 64, [4, 7, 14]); // 0/4096 浅灰
    expect(lightGreyRatio(buf, 64, 64)).toBe(0);
    expect(isUniformLightGreyTileRgba(buf, 64, 64)).toBe(false);
  });

  it('普通影像纹理（棋盘格 128,131,124 / 60,90,140）→ 占比 0，不判', () => {
    const size = 64;
    const buf = new Uint8ClampedArray(size * size * 4);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        // (128,131,124) 低于 180；(60,90,140) 通道差 80 —— 都不是浅灰
        setPixel(buf, size, x, y, (x + y) % 2 === 0 ? [128, 131, 124] : [60, 90, 140]);
        buf[(y * size + x) * 4 + 3] = 255;
      }
    }
    expect(lightGreyRatio(buf, size, size)).toBe(0); // 0/4096
    expect(isUniformLightGreyTileRgba(buf, size, size)).toBe(false);
  });

  it('真实影像里浅色偏多也不够线：890/1000 = 0.89（北京 L18 实测浅灰只占 11%）→ 不判', () => {
    // 40×25 = 1000 像素：前 890 个浅灰、后 110 个普通影像色
    const buf = solid(40, 25, [227, 226, 222]);
    for (let p = 890; p < 1000; p++) {
      buf[p * 4] = 128; buf[p * 4 + 1] = 131; buf[p * 4 + 2] = 124;
    }
    expect(lightGreyRatio(buf, 40, 25)).toBe(0.89); // 890 / 1000
    expect(isUniformLightGreyTileRgba(buf, 40, 25)).toBe(false);
  });

  it('阈值边界：恰好 970/1000 = 0.97 判占位；969/1000 = 0.969 不判', () => {
    const withLight = (light: number): Uint8ClampedArray => {
      const buf = solid(40, 25, [10, 10, 10]);
      for (let p = 0; p < light; p++) {
        buf[p * 4] = 227; buf[p * 4 + 1] = 226; buf[p * 4 + 2] = 222;
      }
      return buf;
    };
    expect(lightGreyRatio(withLight(970), 40, 25)).toBe(0.97);
    expect(isUniformLightGreyTileRgba(withLight(970), 40, 25)).toBe(true);
    expect(lightGreyRatio(withLight(969), 40, 25)).toBe(0.969);
    expect(isUniformLightGreyTileRgba(withLight(969), 40, 25)).toBe(false);
  });

  it('通道边界：180 / 250 / 通道差 20 算浅灰（闭区间）；179 / 251 / 通道差 21 不算', () => {
    // 5 个像素：前 3 个浅灰，后 2 个出界 → 3/5 = 0.6
    const a = new Uint8ClampedArray(5 * 4);
    const put = (p: number, rgb: [number, number, number]): void => setPixel(a, 5, p, 0, rgb);
    put(0, [180, 180, 180]); // 下限 180（含）
    put(1, [250, 240, 235]); // 上限 250（含），通道差 15
    put(2, [200, 180, 200]); // 通道差恰 20（含）
    put(3, [179, 200, 200]); // 179 < 下限
    put(4, [251, 240, 235]); // 251 > 上限
    expect(lightGreyRatio(a, 5, 1)).toBe(0.6);

    // 3 个像素：通道差 21 不算、恰 20 算、占位底色算 → 2/3
    const b = new Uint8ClampedArray(3 * 4);
    setPixel(b, 3, 0, 0, [201, 180, 190]); // 通道差 21
    setPixel(b, 3, 1, 0, [200, 180, 190]); // 通道差 20
    setPixel(b, 3, 2, 0, [227, 226, 222]);
    expect(lightGreyRatio(b, 3, 1)).toBeCloseTo(2 / 3, 12);
  });

  it('空图 / 缓冲不足 → 占比 0（不除零、不出 NaN），不判', () => {
    expect(lightGreyRatio(new Uint8ClampedArray(0), 0, 0)).toBe(0);
    expect(lightGreyRatio(new Uint8ClampedArray(8), 2, 2)).toBe(0); // 2×2×4 = 16 字节才够
    expect(isUniformLightGreyTileRgba(new Uint8ClampedArray(0), 0, 0)).toBe(false);
    expect(Number.isNaN(lightGreyRatio(new Uint8ClampedArray(0), 0, 0))).toBe(false);
  });

  it('alpha 不参与：全透明的浅灰 RGB 照样计入（规则只看 RGB）', () => {
    const buf = solid(4, 4, [227, 226, 222, 0]); // 16/16 浅灰
    expect(lightGreyRatio(buf, 4, 4)).toBe(1);
  });
});

/** 假取样画布：记录 clearRect / drawImage / getImageData 调用，getImageData 返回可改写的像素。 */
function fakeSampleCanvas(width: number, height: number) {
  const log = {
    clears: [] as Array<[number, number, number, number]>,
    draws:  [] as Array<[number, number, number, number]>,
    reads:  [] as Array<[number, number, number, number]>,
    data:   new Uint8ClampedArray(width * height * 4),
  };
  const ctx = {
    imageSmoothingEnabled: false,
    imageSmoothingQuality: 'low' as CanvasSmoothingQuality,
    clearRect: (x: number, y: number, w: number, h: number): void => { log.clears.push([x, y, w, h]); },
    drawImage: (_image: unknown, dx: number, dy: number, dw: number, dh: number): void => {
      log.draws.push([dx, dy, dw, dh]);
    },
    getImageData: (x: number, y: number, w: number, h: number): { data: Uint8ClampedArray } => {
      log.reads.push([x, y, w, h]);
      return { data: log.data };
    },
  };
  const canvas = { width, height, getContext: () => ctx };
  return { canvas: canvas as unknown as OffscreenCanvas, ctx, log };
}

describe('isUniformLightGreyTile（画布取样包装）', () => {
  const image = { width: 256, height: 256 } as unknown as ImageBitmap;

  it('整幅缩到取样画布尺寸取样，每次绘制前清空，结论 = 纯函数', () => {
    const { canvas, ctx, log } = fakeSampleCanvas(PLACEHOLDER_SAMPLE_SIZE, PLACEHOLDER_SAMPLE_SIZE);

    log.data = solid(PLACEHOLDER_SAMPLE_SIZE, PLACEHOLDER_SAMPLE_SIZE, [227, 226, 222]);
    expect(isUniformLightGreyTile(image, () => canvas)).toBe(true);

    log.data = solid(PLACEHOLDER_SAMPLE_SIZE, PLACEHOLDER_SAMPLE_SIZE, [4, 7, 14]);
    expect(isUniformLightGreyTile(image, () => canvas)).toBe(false);

    const full: Array<[number, number, number, number]> = [
      [0, 0, PLACEHOLDER_SAMPLE_SIZE, PLACEHOLDER_SAMPLE_SIZE],
      [0, 0, PLACEHOLDER_SAMPLE_SIZE, PLACEHOLDER_SAMPLE_SIZE],
    ];
    expect(log.clears).toEqual(full);
    expect(log.draws).toEqual(full);
    expect(log.reads).toEqual(full);
    // 缩小取样要开平滑，且质量取 medium（双线性 + mipmap）
    expect(ctx.imageSmoothingEnabled).toBe(true);
    expect(ctx.imageSmoothingQuality).toBe('medium');
  });

  it('取样画布拿不到（工厂返回 null）→ false：判不了就当不是占位图', () => {
    expect(isUniformLightGreyTile(image, () => null)).toBe(false);
  });

  it('2D 上下文拿不到 → false', () => {
    const canvas = { width: 32, height: 32, getContext: () => null } as unknown as OffscreenCanvas;
    expect(isUniformLightGreyTile(image, () => canvas)).toBe(false);
  });

  it('node 缺省路径（不传工厂）：没有 OffscreenCanvas / document → false，不抛错', () => {
    expect(typeof OffscreenCanvas).toBe('undefined');
    expect(typeof document).toBe('undefined');
    expect(isUniformLightGreyTile(image)).toBe(false);
  });
});
