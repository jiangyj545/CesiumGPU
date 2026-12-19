/**
 * WmtsCapabilities.ts - OGC WMTS 1.0.0 GetCapabilities 解析与请求参数自动协商（纯函数）。
 *
 * 大白话：WMTS 服务的「能力文档」是一份 XML，说明自己有哪些图层、样式、格式、
 * 瓦片矩阵集和请求入口；本文件把它读成结构化对象，再按「用户给了就用、没给就按
 * 规则挑」的方式算出一组 {@link WmtsTileUrlOptions} 与最高层级，交给
 * `WmtsImageryProvider` 直接出瓦片。
 *
 * 专业术语：
 * - **GetCapabilities**：OGC 服务自述能力的 XML 文档（`?SERVICE=WMTS&REQUEST=GetCapabilities`）。
 * - **TileMatrixSet / TileMatrix**：瓦片矩阵集 / 单级矩阵；引擎只支持 Web Mercator
 *   （SupportedCRS 含 3857 / 102100）且矩阵尺寸按 2^level 倍增的金字塔。
 * - **KVP / REST**：KVP = 把参数放在 query（`?SERVICE=...&TileRow=...`）；
 *   REST = 把参数嵌进路径（`/layer/style/tileMatrixSet/{z}/{y}/{x}.ext`）。
 *
 * 解析按「本地名」匹配（忽略命名空间前缀，由 {@link parseXml} 归一），缺字段容错
 * （跳过并记入 `warnings`，不猜默认值）；只有致命问题（没有图层 / 没有 Web Mercator
 * 矩阵集 / 请求的图层不存在）才抛错，错误文案带服务名与可选项列表。
 */
import { parseXml, type XmlElement } from '../xml/XmlDocument';
import type { WmtsTileUrlOptions } from './WmsWmtsProvider';

// ============================================================
// 能力文档结构
// ============================================================

/** 图层上的 ResourceURL（REST 模板）。 */
export interface WmtsResourceUrlInfo {
  /** 资源类型（瓦片为 `tile`）。 */
  resourceType: string;
  /** 模板对应的图像格式（如 image/png），可能为空。 */
  format: string;
  /** REST 路径模板（含 `{TileMatrix}` 等占位符）。 */
  template: string;
}

/** 能力文档中的一个图层。 */
export interface WmtsLayerInfo {
  /** 图层标识（`<Identifier>`）。 */
  identifier: string;
  /** 人类可读标题（可能为空）。 */
  title: string;
  /** 图层支持的图像格式（`<Format>`，文档顺序）。 */
  formats: string[];
  /** 图层声明的样式标识（`<Style><Identifier>`）。 */
  styles: string[];
  /** 图层关联的瓦片矩阵集标识（`<TileMatrixSetLink><TileMatrixSet>`）。 */
  tileMatrixSetLinks: string[];
  /** REST 资源模板列表。 */
  resourceUrls: WmtsResourceUrlInfo[];
}

/** 单级瓦片矩阵。 */
export interface WmtsTileMatrixInfo {
  /** 矩阵标识（如 `EPSG:3857:0` 或 `0`）。 */
  identifier: string;
  /** 比例分母（越大越粗 / 层级越低）。 */
  scaleDenominator: number;
  /** 左上角坐标 `[x, y]`（文档给了且可解析时才有）。 */
  topLeftCorner?: [number, number];
  /** 瓦片像素宽（缺省未声明）。 */
  tileWidth?: number;
  /** 瓦片像素高。 */
  tileHeight?: number;
  /** 矩阵列数（引擎要求等于 2^level）。 */
  matrixWidth?: number;
  /** 矩阵行数（引擎要求等于 2^level）。 */
  matrixHeight?: number;
}

/** 瓦片矩阵集。 */
export interface WmtsTileMatrixSetInfo {
  /** 矩阵集标识（如 `EPSG:3857`、`w`、`c`）。 */
  identifier: string;
  /** SupportedCRS 原文（可能为空）。 */
  supportedCrs: string;
  /** 文档顺序的矩阵列表（协商时再按 ScaleDenominator 排序）。 */
  tileMatrices: WmtsTileMatrixInfo[];
}

/** OperationsMetadata 里解析出的 HTTP GET 入口。 */
export interface WmtsOperationsInfo {
  /** `Operation[name=GetTile]/DCP/HTTP/Get/@href`（KVP 入口）。 */
  getTileKvpHref?: string;
  /** `Operation[name=GetCapabilities]/DCP/HTTP/Get/@href`。 */
  getCapabilitiesHref?: string;
}

/** 解析后的 GetCapabilities。 */
export interface WmtsCapabilities {
  /** 服务标题（`ServiceIdentification/Title`，缺省 `Service/Title`；都没有为空串）。 */
  serviceTitle: string;
  /** 图层列表（文档顺序）。 */
  layers: WmtsLayerInfo[];
  /** 瓦片矩阵集列表（文档顺序）。 */
  tileMatrixSets: WmtsTileMatrixSetInfo[];
  /** HTTP GET 入口。 */
  operations: WmtsOperationsInfo;
  /** 解析期容错告警（跳过的畸形元素等），由 {@link resolveWmtsRequest} 透出。 */
  warnings: string[];
}

/**
 * 构造 GetCapabilities 请求 URL（KVP）。
 * 已带 query 的基址追加 `&`，末尾多余的 `?`/`&` 先剥掉。
 *
 * @param baseUrl WMTS 服务端点（如 `https://host/wmts`）
 * @returns `baseUrl?SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0`
 */
export function buildGetCapabilitiesUrl(baseUrl: string): string {
  const trimmed = baseUrl.trim();
  if (trimmed.length === 0) throw new Error('buildGetCapabilitiesUrl: base URL is required');
  const clean = trimmed.replace(/[?&]+$/, '');
  const separator = clean.indexOf('?') >= 0 ? '&' : '?';
  return `${clean}${separator}SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0`;
}

// ============================================================
// 解析辅助
// ============================================================

/** 去空白后的元素文本；元素不存在返回空串。 */
function textOf(element: XmlElement | null): string {
  return element === null ? '' : element.textContent.trim();
}

/** 把元素文本解析为有限正数；缺失 / 非法返回 `undefined`。 */
function positiveNumber(text: string): number | undefined {
  if (text.length === 0) return undefined;
  const value = Number(text);
  return Number.isFinite(value) && value > 0 ? value : undefined;
}

/** 解析 `TopLeftCorner` 的两个数字；缺失 / 非法返回 `undefined`。 */
function numberPair(text: string): [number, number] | undefined {
  if (text.length === 0) return undefined;
  const parts = text.split(/\s+/).filter((p) => p.length > 0);
  if (parts.length !== 2) return undefined;
  const x = Number(parts[0]);
  const y = Number(parts[1]);
  return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : undefined;
}

/** 取可选数值字段并写入目标对象（不写 `undefined`）。 */
function assignPositive(
  target: WmtsTileMatrixInfo,
  key: 'tileWidth' | 'tileHeight' | 'matrixWidth' | 'matrixHeight',
  text: string
): void {
  const value = positiveNumber(text);
  if (value === undefined) return;
  if (key === 'tileWidth') target.tileWidth = value;
  else if (key === 'tileHeight') target.tileHeight = value;
  else if (key === 'matrixWidth') target.matrixWidth = value;
  else target.matrixHeight = value;
}

/** 解析单个 `<TileMatrix>`；缺 Identifier / ScaleDenominator 时记告警并返回 null。 */
function parseTileMatrix(element: XmlElement, setId: string, warnings: string[]): WmtsTileMatrixInfo | null {
  const identifier = textOf(element.child('Identifier'));
  if (identifier.length === 0) {
    warnings.push(`矩阵集 ${setId}：跳过缺少 <Identifier> 的 <TileMatrix>`);
    return null;
  }
  const scaleText = textOf(element.child('ScaleDenominator'));
  const scaleDenominator = positiveNumber(scaleText);
  if (scaleDenominator === undefined) {
    warnings.push(`矩阵集 ${setId}：<TileMatrix> ${identifier} 缺少有效 ScaleDenominator，已跳过`);
    return null;
  }
  const info: WmtsTileMatrixInfo = { identifier, scaleDenominator };
  const corner = numberPair(textOf(element.child('TopLeftCorner')));
  if (corner !== undefined) info.topLeftCorner = corner;
  assignPositive(info, 'tileWidth', textOf(element.child('TileWidth')));
  assignPositive(info, 'tileHeight', textOf(element.child('TileHeight')));
  assignPositive(info, 'matrixWidth', textOf(element.child('MatrixWidth')));
  assignPositive(info, 'matrixHeight', textOf(element.child('MatrixHeight')));
  return info;
}

/**
 * 解析 WMTS GetCapabilities XML。仅识别本地名（命名空间前缀由 {@link parseXml} 剥离）。
 * 根元素不是 `<Capabilities>` 或缺少 `<Contents>` 时抛错；缺 Identifier / ScaleDenominator
 * 的条目跳过并记入 `warnings`。
 *
 * @param xml GetCapabilities 文档文本
 */
export function parseWmtsCapabilities(xml: string): WmtsCapabilities {
  const root = parseXml(xml);
  if (root.name !== 'Capabilities') {
    throw new Error(`parseWmtsCapabilities: expected <Capabilities> root, got <${root.name}>`);
  }
  const warnings: string[] = [];

  // 服务标题：WMTS 1.0.0 常用 OWS 结构的 ServiceIdentification/Title；旧文档用 Service/Title。
  let serviceTitle = textOf(root.child('ServiceIdentification')?.child('Title') ?? null);
  if (serviceTitle.length === 0) serviceTitle = textOf(root.child('Service')?.child('Title') ?? null);

  // OperationsMetadata：找 GetTile / GetCapabilities 的 HTTP GET 入口。
  const operations: WmtsOperationsInfo = {};
  for (const op of root.descendantsNamed('Operation')) {
    const name = (op.attr('name') ?? '').trim();
    if (name !== 'GetTile' && name !== 'GetCapabilities') continue;
    const get = op.descendantsNamed('Get')[0];
    const href = (get?.attr('href') ?? '').trim();
    if (href.length === 0) continue;
    if (name === 'GetTile' && operations.getTileKvpHref === undefined) operations.getTileKvpHref = href;
    if (name === 'GetCapabilities' && operations.getCapabilitiesHref === undefined) operations.getCapabilitiesHref = href;
  }

  const contents = root.child('Contents');
  if (contents === null) {
    throw new Error('parseWmtsCapabilities: missing <Contents>');
  }

  const layers: WmtsLayerInfo[] = [];
  for (const layerEl of contents.childrenNamed('Layer')) {
    const identifier = textOf(layerEl.child('Identifier'));
    if (identifier.length === 0) {
      warnings.push('跳过缺少 <Identifier> 的 <Layer>');
      continue;
    }
    const layer: WmtsLayerInfo = {
      identifier,
      title: textOf(layerEl.child('Title')),
      formats: layerEl
        .childrenNamed('Format')
        .map((f) => f.textContent.trim())
        .filter((f) => f.length > 0),
      styles: layerEl
        .childrenNamed('Style')
        .map((s) => textOf(s.child('Identifier')))
        .filter((s) => s.length > 0),
      tileMatrixSetLinks: layerEl
        .childrenNamed('TileMatrixSetLink')
        .map((link) => textOf(link.child('TileMatrixSet')))
        .filter((s) => s.length > 0),
      resourceUrls: [],
    };
    for (const ru of layerEl.childrenNamed('ResourceURL')) {
      const template = (ru.attr('template') ?? '').trim();
      if (template.length === 0) {
        warnings.push(`图层 ${identifier}：跳过缺少 template 的 <ResourceURL>`);
        continue;
      }
      layer.resourceUrls.push({
        resourceType: (ru.attr('resourceType') ?? '').trim(),
        format: (ru.attr('format') ?? '').trim(),
        template,
      });
    }
    layers.push(layer);
  }

  const tileMatrixSets: WmtsTileMatrixSetInfo[] = [];
  for (const setEl of contents.childrenNamed('TileMatrixSet')) {
    const identifier = textOf(setEl.child('Identifier'));
    if (identifier.length === 0) {
      warnings.push('跳过缺少 <Identifier> 的 <TileMatrixSet>');
      continue;
    }
    const tileMatrices: WmtsTileMatrixInfo[] = [];
    for (const tmEl of setEl.childrenNamed('TileMatrix')) {
      const matrix = parseTileMatrix(tmEl, identifier, warnings);
      if (matrix !== null) tileMatrices.push(matrix);
    }
    tileMatrixSets.push({
      identifier,
      supportedCrs: textOf(setEl.child('SupportedCRS')),
      tileMatrices,
    });
  }

  return { serviceTitle, layers, tileMatrixSets, operations, warnings };
}

// ============================================================
// 请求协商
// ============================================================

/** {@link resolveWmtsRequest} 的参数（全部可选；缺省按规则自动挑选）。 */
export interface WmtsResolveOptions {
  /** 图层标识；缺省取文档第一个图层。指定了但文档没有 → 抛错并列出可选图层。 */
  layer?: string;
  /** 样式标识；缺省优先 `default` 否则第一个。指定了但图层没有 → 告警并回退。 */
  style?: string;
  /** 图像格式（如 `image/png`）；缺省优先 png > jpeg。指定了但图层没有 → 告警并回退。 */
  format?: string;
  /** 矩阵集标识；缺省选 SupportedCRS 含 3857/102100 的第一个；显式指定非 Web Mercator → 抛错。 */
  tileMatrixSet?: string;
  /** 请求模式；缺省有 GetTile KVP 端点走 `kvp`，否则走 `rest`。 */
  mode?: 'kvp' | 'rest';
  /** 能力文档地址：REST 模式回填 `options.baseUrl`（其自带 query 并入 extraParams）；显式 KVP 但文档无端点时兜底。 */
  baseUrl?: string;
  /** 已编码的附加 query（如 `token=xx`），追加在标准参数之后。 */
  extraParams?: string;
}

/** `WmtsImageryProvider.fromUrl` 的选项。 */
export interface WmtsFromUrlOptions extends Omit<WmtsResolveOptions, 'baseUrl'> {
  /** 元数据与瓦片请求共用的 HTTP 头（如 Authorization）。 */
  headers?: Record<string, string>;
  /** 覆写协商得到的最高层级。 */
  maximumLevel?: number;
  /** 瓦片像素尺寸，缺省 256。 */
  tileSize?: number;
}

/** {@link resolveWmtsRequest} 的结果。 */
export interface WmtsResolvedRequest {
  /** 可直接交给 `WmtsImageryProvider` 构造函数的 URL 选项。 */
  options: WmtsTileUrlOptions;
  /** 自 0 起连续满足 `MatrixWidth === MatrixHeight === 2^level` 的最大层级。 */
  maximumLevel: number;
  /** 解析与协商期的告警（非致命，已做回退或截断）。 */
  warnings: string[];
}

/** SupportedCRS 是否指向 Web Mercator（EPSG:3857 / ESRI:102100）。 */
function isWebMercatorCrs(crs: string): boolean {
  return crs.includes('3857') || crs.includes('102100');
}

/** 缺省格式：优先 png，其次 jpeg/jpg，否则第一个。 */
function pickDefaultFormat(formats: string[]): string {
  const lowered = formats.map((f) => f.toLowerCase().split(';')[0].trim());
  const png = lowered.findIndex((f) => f.includes('png'));
  if (png >= 0) return formats[png];
  const jpeg = lowered.findIndex((f) => f.includes('jpeg') || f.includes('jpg'));
  if (jpeg >= 0) return formats[jpeg];
  return formats[0];
}

/** 缺省样式：优先 `default`，否则第一个。 */
function pickDefaultStyle(styles: string[]): string {
  if (styles.includes('default')) return 'default';
  return styles.length > 0 ? styles[0] : 'default';
}

/** 把端点拆成「基址 + 已有 query」（去掉首尾多余 `&`）。 */
function splitEndpoint(href: string): { base: string; query: string } {
  const q = href.indexOf('?');
  if (q < 0) return { base: href.replace(/[?&]+$/, ''), query: '' };
  return { base: href.slice(0, q), query: href.slice(q + 1).replace(/[?&]+$/, '') };
}

/** 合并两段 query 串，保证无前导/尾随/重复 `&`。 */
function mergeExtraParams(a: string | undefined, b: string | undefined): string | undefined {
  const parts: string[] = [];
  for (const raw of [a, b]) {
    if (raw === undefined) continue;
    const trimmed = raw.trim().replace(/^&+/, '').replace(/&+$/, '');
    if (trimmed.length > 0) parts.push(trimmed);
  }
  return parts.length > 0 ? parts.join('&') : undefined;
}

/**
 * 把 REST ResourceURL 模板里的 OGC 占位符改写成引擎模板占位符：
 * `{TileMatrixSet}`/`{Style}` → 字面量；`{TileMatrix}` → 保留内部占位 `{TileMatrix}`
 * （由 `buildWmtsTileUrl` 映射为 `tileMatrixLabels[level]`，非数字矩阵标识如
 * `EPSG:3857:0` 才能取到正确 URL）；`{TileRow}`→`{y}`、`{TileCol}`→`{x}`。
 * 兼容双花括号 `{{TileMatrix}}`。未知占位符原样保留并告警。
 */
function buildRestTemplate(template: string, style: string, matrixSetId: string, warnings: string[]): string {
  const replacements: Record<string, string> = {
    TileMatrixSet: matrixSetId,
    Style: style,
    TileMatrix: '{TileMatrix}',
    TileRow: '{y}',
    TileCol: '{x}',
    ext: '{ext}',
  };
  return template.replace(/\{\{?(\w+)\}?\}/g, (match, name: string) => {
    if (Object.prototype.hasOwnProperty.call(replacements, name)) return replacements[name];
    warnings.push(`REST 模板占位符 ${match} 不受支持，原样保留`);
    return match;
  });
}

/**
 * 按能力文档协商出可直接构造 `WmtsImageryProvider` 的请求参数。
 *
 * 选层：`layer` 精确匹配（缺失抛错并列可选层），否则第一个；
 * 样式：`style` 精确匹配否则回退 `default`/第一个（带告警）；
 * 格式：`format` 精确匹配否则回退 png > jpeg > 第一个（带告警）；
 * 矩阵集：`tileMatrixSet` 显式指定（非 3857/102100 抛错），否则选 SupportedCRS 含
 * 3857/102100 的第一个（没有则抛错「仅支持 Web Mercator 矩阵集」）；
 * 层级：矩阵按 ScaleDenominator 降序，自 0 起连续满足 MatrixWidth === MatrixHeight
 * === 2^level 的最大级（尺寸不符处截断并告警）；
 * 模式：有 `OperationsMetadata/GetTile` KVP 端点走 `kvp`，否则用
 * `ResourceURL[resourceType=tile]/@template` 走 `rest`。
 *
 * @param caps {@link parseWmtsCapabilities} 的结果
 * @param options 协商参数（均可省略）
 */
export function resolveWmtsRequest(
  caps: WmtsCapabilities,
  options: WmtsResolveOptions = {}
): WmtsResolvedRequest {
  const warnings: string[] = [...caps.warnings];
  const serviceName = caps.serviceTitle.length > 0 ? caps.serviceTitle : 'WMTS service';
  const layerIds = caps.layers.map((l) => l.identifier).join(', ') || '(none)';

  // ── 选层 ──────────────────────────────────────────────────────────
  if (caps.layers.length === 0) {
    throw new Error(`resolveWmtsRequest: service "${serviceName}" 不含任何图层（<Layer>）；可选图层: ${layerIds}`);
  }
  let layer: WmtsLayerInfo;
  if (options.layer !== undefined) {
    const found = caps.layers.find((l) => l.identifier === options.layer);
    if (found === undefined) {
      throw new Error(
        `resolveWmtsRequest: service "${serviceName}" 不含图层 "${options.layer}"；可选图层: ${layerIds}`
      );
    }
    layer = found;
  } else {
    layer = caps.layers[0];
  }

  // ── 格式 ──────────────────────────────────────────────────────────
  if (layer.formats.length === 0) {
    throw new Error(`resolveWmtsRequest: layer "${layer.identifier}" in service "${serviceName}" 未声明 <Format>`);
  }
  let format: string;
  if (options.format !== undefined) {
    const wanted = options.format.trim();
    const found = layer.formats.find((f) => f.toLowerCase() === wanted.toLowerCase());
    if (found !== undefined) {
      format = found;
    } else {
      warnings.push(`图层 ${layer.identifier} 不含格式 ${wanted}，改用自动选择`);
      format = pickDefaultFormat(layer.formats);
    }
  } else {
    format = pickDefaultFormat(layer.formats);
  }

  // ── 样式 ──────────────────────────────────────────────────────────
  let style: string;
  if (layer.styles.length === 0) {
    style = options.style ?? 'default';
    warnings.push(`图层 ${layer.identifier} 未声明 <Style>，使用 "${style}"`);
  } else if (options.style !== undefined) {
    if (layer.styles.includes(options.style)) {
      style = options.style;
    } else {
      warnings.push(`图层 ${layer.identifier} 不含样式 ${options.style}，改用默认样式`);
      style = pickDefaultStyle(layer.styles);
    }
  } else {
    style = pickDefaultStyle(layer.styles);
  }

  // ── 矩阵集 ────────────────────────────────────────────────────────
  let selectedSet: WmtsTileMatrixSetInfo;
  if (options.tileMatrixSet !== undefined) {
    const found = caps.tileMatrixSets.find((s) => s.identifier === options.tileMatrixSet);
    if (found === undefined) {
      const available = caps.tileMatrixSets.map((s) => s.identifier).join(', ') || '(none)';
      throw new Error(
        `resolveWmtsRequest: service "${serviceName}" 不含矩阵集 "${options.tileMatrixSet}"；` +
          `可选矩阵集: ${available}；可选图层: ${layerIds}`
      );
    }
    if (found.supportedCrs.length > 0 && !isWebMercatorCrs(found.supportedCrs)) {
      throw new Error(
        `resolveWmtsRequest: service "${serviceName}" 仅支持 Web Mercator 矩阵集（SupportedCRS 含 3857/102100）；` +
          `矩阵集 "${found.identifier}" 的 SupportedCRS=${found.supportedCrs}；可选图层: ${layerIds}`
      );
    }
    if (found.supportedCrs.length === 0) {
      warnings.push(`矩阵集 ${found.identifier} 未声明 SupportedCRS，按调用方指定使用`);
    }
    selectedSet = found;
  } else {
    const linked = caps.tileMatrixSets.filter(
      (s) => layer.tileMatrixSetLinks.includes(s.identifier) && isWebMercatorCrs(s.supportedCrs)
    );
    const found = linked[0] ?? caps.tileMatrixSets.find((s) => isWebMercatorCrs(s.supportedCrs));
    if (found === undefined) {
      const available = caps.tileMatrixSets
        .map((s) => `${s.identifier}(${s.supportedCrs.length > 0 ? s.supportedCrs : '未声明 CRS'})`)
        .join(', ');
      throw new Error(
        `resolveWmtsRequest: service "${serviceName}" 仅支持 Web Mercator 矩阵集（SupportedCRS 含 3857/102100）；` +
          `可选矩阵集: ${available || '(none)'}；可选图层: ${layerIds}`
      );
    }
    selectedSet = found;
  }

  // ── 矩阵排序、标签与 maximumLevel 截断 ───────────────────────────
  // 红-proof：拿掉 `matrixWidth === expected && matrixHeight === expected` 判定（或改成
  // 只信矩阵数量），第 4 级 MatrixWidth=15 的夹具 maximumLevel 会从 3 变成更大的值 → 断言红。
  const sortedMatrices = selectedSet.tileMatrices
    .slice()
    .sort((a, b) => b.scaleDenominator - a.scaleDenominator);
  if (sortedMatrices.length === 0) {
    throw new Error(
      `resolveWmtsRequest: service "${serviceName}" 的矩阵集 "${selectedSet.identifier}" 不含有效 <TileMatrix>`
    );
  }
  const tileMatrixLabels = sortedMatrices.map((m) => m.identifier);
  let maximumLevel = -1;
  for (let level = 0; level < sortedMatrices.length; level += 1) {
    const matrix = sortedMatrices[level];
    const expected = 2 ** level;
    if (matrix.matrixWidth === expected && matrix.matrixHeight === expected) {
      maximumLevel = level;
      continue;
    }
    const width = matrix.matrixWidth === undefined ? '缺失' : String(matrix.matrixWidth);
    const height = matrix.matrixHeight === undefined ? '缺失' : String(matrix.matrixHeight);
    warnings.push(
      `矩阵集 ${selectedSet.identifier} 第 ${level} 级（${matrix.identifier}）MatrixWidth/MatrixHeight=${width}/${height}，` +
        `不等于 2^${level}=${expected}，maximumLevel 截断为 ${Math.max(0, maximumLevel)}`
    );
    break;
  }
  if (maximumLevel < 0) {
    throw new Error(
      `resolveWmtsRequest: service "${serviceName}" 的矩阵集 "${selectedSet.identifier}" ` +
        '第 0 级不满足 MatrixWidth=MatrixHeight=1，无法作为 Web Mercator 金字塔使用'
    );
  }

  // ── 请求模式（KVP / REST）────────────────────────────────────────
  const kvpHref = caps.operations.getTileKvpHref;
  const mode: 'kvp' | 'rest' = options.mode ?? (kvpHref !== undefined ? 'kvp' : 'rest');
  let baseUrl: string;
  let urlTemplate: string | undefined;
  let extraParams = options.extraParams;
  if (mode === 'kvp') {
    const endpoint = kvpHref ?? options.baseUrl;
    if (endpoint === undefined || endpoint.trim().length === 0) {
      throw new Error(
        `resolveWmtsRequest: service "${serviceName}" 未声明 GetTile KVP 端点，且未提供 baseUrl`
      );
    }
    if (kvpHref === undefined) {
      warnings.push(`服务 ${serviceName} 未声明 GetTile KVP 端点，按调用方 baseUrl 构造 KVP 请求`);
    }
    const split = splitEndpoint(endpoint);
    baseUrl = split.base;
    extraParams = mergeExtraParams(split.query, extraParams);
  } else {
    const tileResources = layer.resourceUrls.filter(
      (r) => r.resourceType.toLowerCase() === 'tile' && r.template.length > 0
    );
    const matched = tileResources.find(
      (r) => r.format.length > 0 && r.format.toLowerCase() === format.toLowerCase()
    );
    const resourceUrl = matched ?? tileResources[0];
    if (resourceUrl === undefined) {
      throw new Error(
        `resolveWmtsRequest: layer "${layer.identifier}" in service "${serviceName}" ` +
          '没有 ResourceURL[resourceType=tile] 模板，无法使用 REST 模式'
      );
    }
    urlTemplate = buildRestTemplate(resourceUrl.template, style, selectedSet.identifier, warnings);
    // REST 同样保留 baseUrl 自带的 query（如 `?token=...`），并入 extraParams。
    const split = splitEndpoint(options.baseUrl ?? '');
    baseUrl = split.base;
    extraParams = mergeExtraParams(split.query, extraParams);
  }

  const resolvedOptions: WmtsTileUrlOptions = {
    baseUrl,
    mode,
    layer: layer.identifier,
    style,
    tileMatrixSetID: selectedSet.identifier,
    tileMatrixLabels,
    format,
  };
  if (urlTemplate !== undefined) resolvedOptions.urlTemplate = urlTemplate;
  if (extraParams !== undefined) resolvedOptions.extraParams = extraParams;

  return { options: resolvedOptions, maximumLevel, warnings };
}
