/**
 * fetchTileBitmap.ts - 新影像 provider 共用的取瓦片管线（TMS / ArcGIS / Bing）。
 *
 * 流程与 `XyzImageryProvider` / `WmsImageryProvider` 相同：`fetch` →
 * `blob` → `createImageBitmap`。任何失败（网络错误、非 2xx、解码失败）都 resolve
 * `null` 且永不 reject，调用方跳过该瓦片并沿用父瓦片；告警只打一次并带 provider
 * 标签与瓦片键（不打印带 token 的 URL）。
 *
 * 既有 `XyzImageryProvider` / `WmsImageryProvider` / `WmtsImageryProvider` 的
 * 内联管线保持不变（零回归），只有 T3 新 provider 复用本文件。
 */

/**
 * 取一块瓦片并解码为 ImageBitmap。
 *
 * @param url 已解析好的瓦片 URL
 * @param headers 每请求附带的 HTTP 头（可为 undefined，此时 `init.headers` 为 undefined）
 * @param label provider 名称（告警文案前缀，如 `TmsImageryProvider`）
 * @param key 瓦片键字符串（`TileKey.key`，告警文案用）
 * @returns 解码后的位图；任何失败返回 `null`（永不 reject）
 */
export async function fetchTileBitmap(
  url: string,
  headers: Record<string, string> | undefined,
  label: string,
  key: string
): Promise<ImageBitmap | null> {
  let bitmap: ImageBitmap | null = null;
  try {
    const response = await fetch(url, { mode: 'cors', headers });
    if (!response.ok) {
      console.warn(`${label}: tile ${key} HTTP ${response.status}`);
      return null;
    }
    const blob = await response.blob();
    bitmap = await createImageBitmap(blob);
    return bitmap;
  } catch (error) {
    if (bitmap !== null) bitmap.close();
    console.warn(`${label}: tile ${key} failed`, error);
    return null;
  }
}

export default fetchTileBitmap;
