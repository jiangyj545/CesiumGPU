/**
 * IonResource – Cesium ion 资产端点解析（`IonResource.fromAssetId`）。
 *
 * 大白话：Cesium ion 是一个在线的 3D 数据托管服务。给它「资产编号（assetId）+ 账号密钥
 * （accessToken）」，它先告诉你这个资产真正的下载地址（endpoint），并给一把短期有效的
 * 下载令牌（endpoint.accessToken）。这个模块负责：调端点接口 → 校验响应 → 产出一个
 * 携带 `Authorization: Bearer …` 请求头的资源，直接喂给 `Tileset3D`。
 *
 * 术语：
 *  - ion asset = ion 上托管的一份数据（3D Tiles 瓦片集 / 地形 / 影像），用数字 id 标识；
 *  - accessToken（账号密钥）= 调用者身份凭证，通过 `?access_token=` 查询参数发给端点接口；
 *  - endpoint = `GET {server}/v1/assets/{id}/endpoint?access_token=…` 的 JSON 响应：
 *    `{ type: '3DTILES'|'TERRAIN'|'IMAGERY', url, accessToken?, attributions[], options? }`；
 *    `type` 为 `3DTILES` 时，资产请求需带 `Authorization: Bearer <endpoint.accessToken>`；
 *  - attributions = 数据来源署名（HTML 片段 + 是否屏显）。
 *
 * 安全约定：
 *  - 账号密钥只出现在端点请求 URL 的查询参数里，绝不写进任何 console 输出或错误文案；
 *    fetch 抛错若把 URL 带进 message，会先把密钥（原文与 URL 编码形态）替换成 `<redacted>`；
 *  - 本模块不做任何网络请求以外的副作用；仓库不放任何真实密钥，测试全部 mock fetch；
 *  - 地形 / 影像类型的端点封装（query 参数形态）列 W4，本模块只提供 3D Tiles 所需形态。
 */

/** 一个数据来源署名。 */
export interface IonAssetEndpointAttribution {
  /** 署名 HTML 片段。 */
  html: string;
  /** 是否要求在屏幕上显示。 */
  showOnScreen: boolean;
}

/** ion 端点接口的解析结果（字段按 Cesium ion REST API 响应原样保留）。 */
export interface IonAssetEndpoint {
  /** 资产类型：`'3DTILES' | 'TERRAIN' | 'IMAGERY'`（未知类型原样保留为字符串）。 */
  type: string;
  /** 资产访问 URL（tileset.json / 地形 / 影像服务地址）。 */
  url: string;
  /** 资产访问令牌（公开资产可为 null）；非空时资产请求带 `Authorization: Bearer` 头。 */
  accessToken: string | null;
  /** 数据来源署名列表（无条件为空数组）。 */
  attributions: readonly IonAssetEndpointAttribution[];
  /** 端点额外选项（原样保留；地形/影像用）。 */
  options?: Readonly<Record<string, unknown>>;
}

/** `IonResource.fromAssetId` 的选项。 */
export interface IonResourceFromAssetIdOptions {
  /** Cesium ion 账号密钥（必填；空串 / 空白串在发请求前即抛错）。 */
  accessToken: string;
  /** ion 服务根地址（缺省 `https://api.cesium.com`；尾部斜杠自动归一）。 */
  server?: string;
  /** 附加到端点请求的 HTTP 头（代理 / 网关场景可选）。 */
  headers?: Record<string, string>;
}

/** `toTilesetOptions()` 的返回值：结构与 `Tileset3DOptions` 的 `url` / `headers` 兼容。 */
export interface IonTilesetOptions {
  url: string;
  headers?: Record<string, string>;
}

/** Cesium ion 默认服务根地址。 */
export const ION_DEFAULT_SERVER = 'https://api.cesium.com/';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/**
 * 拼接端点请求 URL：`{server}v1/assets/{assetId}/endpoint?access_token=…`。
 *
 * @throws TypeError assetId 不是非负整数 / accessToken 为空
 */
export function buildIonEndpointUrl(server: string, assetId: number, accessToken: string): string {
  if (!Number.isInteger(assetId) || assetId < 0) {
    throw new TypeError(`buildIonEndpointUrl: assetId must be a non-negative integer (got ${String(assetId)})`);
  }
  if (typeof accessToken !== 'string' || accessToken.trim().length === 0) {
    throw new TypeError('buildIonEndpointUrl: accessToken must be a non-empty string');
  }
  const base = server.length > 0 ? server : ION_DEFAULT_SERVER;
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  return `${normalizedBase}v1/assets/${assetId}/endpoint?access_token=${encodeURIComponent(accessToken)}`;
}

function parseAttribution(raw: unknown, path: string): IonAssetEndpointAttribution {
  if (!isPlainObject(raw)) throw new Error(`${path} must be an object`);
  let html = '';
  if (raw.html !== undefined) {
    if (typeof raw.html !== 'string') throw new Error(`${path}.html must be a string`);
    html = raw.html;
  }
  let showOnScreen = false;
  if (raw.showOnScreen !== undefined) {
    if (typeof raw.showOnScreen !== 'boolean') throw new Error(`${path}.showOnScreen must be a boolean`);
    showOnScreen = raw.showOnScreen;
  }
  return { html, showOnScreen };
}

/**
 * 解析 ion 端点响应 JSON → {@link IonAssetEndpoint}。
 *
 * @throws Error 非对象 / 缺 `type` / 缺 `url` / `accessToken` 非字符串 / `attributions` 非法
 */
export function parseIonEndpoint(json: unknown): IonAssetEndpoint {
  if (!isPlainObject(json)) throw new Error('IonResource: endpoint response must be an object');
  const type = json.type;
  if (typeof type !== 'string' || type.length === 0) {
    throw new Error('IonResource: endpoint response must define a non-empty "type" string');
  }
  const url = json.url;
  if (typeof url !== 'string' || url.length === 0) {
    throw new Error('IonResource: endpoint response must define a non-empty "url" string');
  }
  let accessToken: string | null = null;
  if (json.accessToken !== undefined && json.accessToken !== null) {
    if (typeof json.accessToken !== 'string') {
      throw new Error('IonResource: endpoint response "accessToken" must be a string when present');
    }
    accessToken = json.accessToken.length > 0 ? json.accessToken : null;
  }
  const attributions: IonAssetEndpointAttribution[] = [];
  if (json.attributions !== undefined) {
    if (!Array.isArray(json.attributions)) throw new Error('IonResource: endpoint response "attributions" must be an array');
    json.attributions.forEach((entry, index) => {
      attributions.push(parseAttribution(entry, `IonResource: attributions[${index}]`));
    });
  }
  let options: Record<string, unknown> | undefined;
  if (json.options !== undefined) {
    if (!isPlainObject(json.options)) throw new Error('IonResource: endpoint response "options" must be an object when present');
    options = json.options;
  }
  return {
    type,
    url,
    accessToken,
    attributions,
    ...(options !== undefined ? { options } : {}),
  };
}

/** 把文本里出现的密钥（原文与 URL 编码形态）替换为 `<redacted>`，防网络错误文案回显密钥。 */
function redactToken(text: string, accessToken: string): string {
  let out = text.split(accessToken).join('<redacted>');
  const encoded = encodeURIComponent(accessToken);
  if (encoded !== accessToken) out = out.split(encoded).join('<redacted>');
  return out;
}

/**
 * ion 资产资源：由 {@link IonResource.fromAssetId} 创建，只读；`toTilesetOptions()` 产出
 * 可直接展开进 `new Tileset3D({ ...opts, scene })` 的 `{ url, headers? }`。
 */
export class IonResource {
  /** 资产访问 URL（= endpoint.url）。 */
  readonly url: string;
  /** 资产类型（endpoint.type）。 */
  readonly type: string;
  /** 解析后的完整端点对象。 */
  readonly endpoint: IonAssetEndpoint;
  /** 数据来源署名。 */
  readonly attributions: readonly IonAssetEndpointAttribution[];
  private readonly _headers: Readonly<Record<string, string>> | undefined;

  private constructor(endpoint: IonAssetEndpoint) {
    this.endpoint = endpoint;
    this.url = endpoint.url;
    this.type = endpoint.type;
    this.attributions = endpoint.attributions;
    this._headers = endpoint.accessToken
      ? Object.freeze({ Authorization: `Bearer ${endpoint.accessToken}` })
      : undefined;
  }

  /**
   * 解析 ion 资产端点并返回资源：
   * `GET {server}/v1/assets/{assetId}/endpoint?access_token={accessToken}`。
   *
   * 空 / 非字符串密钥在发请求前抛错（fetch 零调用）；任何错误文案都不含密钥。
   *
   * @throws Error 密钥为空、网络失败、非 2xx、响应非 JSON 或结构非法
   */
  static async fromAssetId(assetId: number, options: IonResourceFromAssetIdOptions): Promise<IonResource> {
    if (!Number.isInteger(assetId) || assetId < 0) {
      throw new TypeError(`IonResource.fromAssetId: assetId must be a non-negative integer (got ${String(assetId)})`);
    }
    if (options === null || typeof options !== 'object') {
      throw new TypeError('IonResource.fromAssetId: options must be an object');
    }
    const accessToken = options.accessToken;
    if (typeof accessToken !== 'string' || accessToken.trim().length === 0) {
      throw new Error('IonResource.fromAssetId: accessToken is required');
    }
    const server = options.server ?? ION_DEFAULT_SERVER;
    if (typeof server !== 'string' || server.trim().length === 0) {
      throw new TypeError('IonResource.fromAssetId: server must be a non-empty string');
    }
    const endpointUrl = buildIonEndpointUrl(server, assetId, accessToken);

    let response: Response;
    try {
      response = await fetch(endpointUrl, options.headers ? { headers: options.headers } : undefined);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error(
        `IonResource.fromAssetId: endpoint request for asset ${assetId} failed (${redactToken(detail, accessToken)})`
      );
    }
    if (!response.ok) {
      throw new Error(
        `IonResource.fromAssetId: endpoint request for asset ${assetId} failed (${response.status} ${response.statusText})`
      );
    }
    let json: unknown;
    try {
      json = await response.json();
    } catch {
      throw new Error(`IonResource.fromAssetId: endpoint response for asset ${assetId} is not valid JSON`);
    }
    let endpoint: IonAssetEndpoint;
    try {
      endpoint = parseIonEndpoint(json);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error(
        `IonResource.fromAssetId: invalid endpoint response for asset ${assetId} — ${redactToken(detail, accessToken)}`
      );
    }
    return new IonResource(endpoint);
  }

  /**
   * 产出喂给 `new Tileset3D({ ...options, scene })` 的 `url` / `headers`：
   * endpoint 带 accessToken → `{ url, headers: { Authorization: 'Bearer …' } }`；
   * 公开资产 → `{ url }`（无 headers 键）。每次返回新对象，调用方可自由修改。
   */
  toTilesetOptions(): IonTilesetOptions {
    return this._headers ? { url: this.url, headers: { ...this._headers } } : { url: this.url };
  }
}
