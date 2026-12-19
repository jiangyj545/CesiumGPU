/**
 * TilesetContentLoader – tileset.json 取数 + 树解析（3DTiles 调度层 P3）。
 *
 * 职责：
 * ① fetch tileset.json（复用 `fetchArrayBuffer`，支持 .gz / urlDecorator 注入）；
 *    tileset 级 `extensionsRequired` 门禁（白名单外扩展直接抛错列名，`extensionsUsed`
 *    仅 warn——与 GltfLoader 的扩展门禁同语义）；
 * ② 把 tileset.json 树解析成 `TileNode` 树：逐级累计 transform、统一
 *    boundingVolume → 世界（归一化 ECEF）包围球、refine 继承、content
 *    URI 相对 tileset.json 解析（可经 urlDecorator 再加工，Google key 注入）；
 * ③ 3D Tiles 1.1 多内容 `contents[]`（及 1.0 的 `3DTILES_multiple_contents` 扩展）→
 *    `TileNode.contents`（`content` = 首个内容，兼容旧代码/旧测试）；
 * ④ 隐式瓦片（implicit tiling）：`TileNode.implicit` 元数据 + `expandImplicitSubtree`
 *    把一棵已解码子树展开成 `children` / `contents`；`loadSubtree` 取数并解码子树
 *    （支持二进制 `subt` / JSON 与外部 buffer）；
 * ⑤ 只读元数据（3D Tiles 1.1 核心 metadata / 1.0 `3DTILES_metadata` 扩展）：tileset 级
 *    `root.tilesetMetadata`、tile 级 `TileNode.metadata`、content 级 `TileContent.metadata`
 *    （解析见 `TilesetMetadata.ts`；不参与渲染/调度，结构错误只 warn 不阻断加载）。
 *
 * ── transform 归一化推导（为什么左乘 S、子级为何只右乘）────────────────
 *
 * 记 R = 6378137（WGS84 赤道半径，米），S = uniform(1/R)。
 * 3DTiles 的 tile transform T 把 tile 局部点 p（米）映射到 ECEF 米：
 *   p_ecef = T·p = M·p + t          （M 单位旋转基，t 米制平移）
 * 引擎内部世界 = 归一化 ECEF（赤道半径 = 1），故目标变换 N 满足
 *   q = p_ecef / R = (M·p + t)/R = (M/R)·p + t/R。
 * 矩阵语言即 **N = S·T（S 左乘）**：
 *   - 旋转列被 1/R 缩放 → 右侧喂原始「米」数值的顶点即得归一化世界；
 *   - 平移列被 1/R 缩放 → 米制 ECEF 平移落到归一化球面。
 * 验证已知点：T = translate([6378137,0,0])（赤道 0°E）时
 *   N·(0,0,0) = t/R = [1,0,0] —— 正好落在归一化赤道与本初子午线交点。✓
 * （注意不能右乘：T·S 会保留米制平移 t，映射点跑出地球 6 千万倍。）
 *
 * 子级累计：米制累计矩阵 T_acc(子) = T_acc(父)·T(子)，而
 *   N(子) = S·T_acc(子) = S·T_acc(父)·T(子) = N(父)·T(子)。
 * 因此递推时父级只在根处左乘一次 S，之后每级 **右乘** 原始米制矩阵，
 * 与「逐级整体 S×T_acc」按结合律逐点等价，省去每级一次全矩阵缩放。
 *
 * boundingVolume 的 box/sphere 位于 tile 局部坐标（米）：其中心 c 经
 * N 映射即世界归一化中心；半径按 N 旋转列最大模（单位旋转基下 = 1/R）
 * 缩放，即 r_世界 = r_米 / R。region 是绝对 WGS84 弧度（不随 transform），
 * 直接按米制 ECEF 造球后整体 /R。
 */

import { Cartesian3 } from '../math/Cartesian3';
import { Matrix4 } from '../math/Matrix4';
import { fetchArrayBuffer } from '../loader/fetchWithGzip';
import {
  type BoundingVolume,
  type SubdivisionScheme,
  type TileCoordinates,
  availabilityIndex,
  deriveBoundingVolume,
  expandTileTemplate,
  mortonIndex,
  subtreeNodeCount,
} from './ImplicitTiling';
import { type Subtree, decodeSubtree } from './SubtreeDecoder';
import {
  type TileMetadataEntity,
  type TilesetMetadataResult,
  readInlineMetadataEntity,
  readTilesetMetadata,
} from './TilesetMetadata';

/** WGS84 赤道半径（米）——1 引擎单位 = 6378137 米（同 Camera.EARTH_SCALE）。 */
export const TILESET_EARTH_SCALE = 6378137.0;

/** 细化策略：ADD 父子同显；REPLACE 子全就绪后隐藏父。 */
export type TileRefine = 'ADD' | 'REPLACE';

/** 内容类型（按扩展名判定；取数层再按字节 magic 分派）。 */
export type TileContentKind = 'b3dm' | 'glb' | 'pnts' | 'i3dm' | 'cmpt' | 'unknown';

/**
 * tileset 级支持扩展白名单（`extensionsRequired` 门禁依据）：
 * - `3DTILES_implicit_tiling`：隐式瓦片（1.1 起为核心字段 `implicitTiling`）；
 * - `3DTILES_multiple_contents`：1.0 多内容扩展（`content.extensions` 里的 `contents[]`）；
 * - `3DTILES_content_gltf`：1.1 直接以 glTF 为瓦片内容（`.glb` / `data:` 内嵌）；
 * - `3DTILES_metadata`：1.0 metadata 扩展（1.1 起提升为核心 `schema` / `metadata`）。
 *   本引擎只读解析内联 JSON 值（不渲染、不参与样式），放行 required 门禁以免合法 tileset 被拒。
 */
const SUPPORTED_TILESET_EXTENSIONS: readonly string[] = [
  '3DTILES_implicit_tiling',
  '3DTILES_multiple_contents',
  '3DTILES_content_gltf',
  '3DTILES_metadata',
];

/** 单棵子树展开出的节点数上限（防病态 subtreeLevels 一次性合成百万节点）。 */
const MAX_IMPLICIT_SUBTREE_NODES = 65536;

export interface TileContent {
  /** tileset.json 里的原始 uri（可能相对）。 */
  uri: string;
  /** 相对 tileset.json 解析、再经 urlDecorator 加工后的最终请求 URL。 */
  resolvedUrl: string;
  kind: TileContentKind;
  /** 内容级元数据实体（1.1 `content.metadata` / 1.0 扩展 `content.extensions['3DTILES_metadata']`）；只读。 */
  metadata?: TileMetadataEntity;
}

/**
 * 隐式瓦片（3D Tiles 1.1 implicit tiling）节点的元数据（`TileNode.implicit`）。
 *
 * 隐式瓦片树在 tileset.json 里只描述根节点 + 模板；每个节点的内容与子节点由
 * 所属子树的可用性位流决定。`Tileset3D` 在需要细分某节点时按 `subtreeUriTemplate`
 * 取子树 → `expandImplicitSubtree` 合成 `children` / `contents`。
 */
export interface ImplicitTileInfo {
  /** 细分方案：QUADTREE（4 子）或 OCTREE（8 子）。 */
  readonly subdivisionScheme: SubdivisionScheme;
  /** 每棵子树覆盖的层数（相对层）。 */
  readonly subtreeLevels: number;
  /** 隐式树总层数（含隐式根 = 0 层）。 */
  readonly availableLevels: number;
  /** 内容 URI 模板（原始、未展开；长度 = contents 数，0 或 1）。 */
  readonly contentTemplates: readonly string[];
  /** 子树 URI 模板（原始、未展开；含 `{level}` `{x}` `{y}` `{z}` 占位符）。 */
  readonly subtreeUriTemplate: string;
  /** 本节点在隐式树里的绝对坐标（level 相对隐式根，0 起；QUADTREE 无 z）。 */
  readonly coordinates: TileCoordinates;
  /** 隐式根包围体（tileset.json 原样结构；`deriveBoundingVolume` 用）。 */
  readonly rootBoundingVolume: BoundingVolume;
  /** 隐式根几何误差（米）；任意节点几何误差 = `rootGeometricError / 2^level`。 */
  readonly rootGeometricError: number;
  /** 本节点是否为一棵子树的根（隐式根恒 true；合成子节点在绝对层号为 subtreeLevels 整数倍时为 true）。 */
  readonly isSubtreeRoot: boolean;
  /** 相对 URI 解析基准（tileset.json 的最终 URL）。 */
  readonly baseUrl: string;
  /** 每请求 URL 加工钩子（展开后再加工）。 */
  readonly urlDecorator: TileUrlDecorator | undefined;
  /** 本节点的子树是否已加载并展开（Tileset3D 惰性展开时写入）。 */
  subtreeLoaded: boolean;
}

/** 解析后的瓦片节点（树）。 */
export interface TileNode {
  /** 累计归一化世界矩阵（见文件头推导：根左乘 S，子级右乘米制矩阵）。 */
  transform: Matrix4;
  /** 米制几何误差（3DTiles 原始值；SSE 计算时再 /R 归一化）。 */
  geometricError: number;
  /** 细化策略（子级未声明时继承父级；根缺省 REPLACE）。 */
  refine: TileRefine;
  /** 世界（归一化 ECEF）包围球——视锥剔除与 SSE 距离用。 */
  sphere: { center: Cartesian3; radius: number };
  /** 首个内容（= `contents[0] ?? null`）；单内容瓦片与旧代码/旧测试的直接字段。 */
  readonly content: TileContent | null;
  /** 全部内容（3DTiles 1.1 `contents[]` / `3DTILES_multiple_contents`）；无内容 = 空数组。 */
  contents: TileContent[];
  children: TileNode[];
  parent: TileNode | null;
  /** 根 = 0。 */
  depth: number;
  /** 隐式瓦片元数据（仅隐式瓦片树的节点带）。 */
  implicit?: ImplicitTileInfo;
  /** 瓦片级元数据实体（1.1 `tile.metadata` / 1.0 扩展 `tile.extensions['3DTILES_metadata']`）；只读。 */
  metadata?: TileMetadataEntity;
  /** tileset 级元数据（schema / tileset 实体 / 内联属性表）；仅 `parseTileset` 返回的根节点带。 */
  tilesetMetadata?: TilesetMetadataResult;
}

/** 每请求 URL 加工钩子（Google Tiles 的 key 注入等）。返回最终 URL。 */
export type TileUrlDecorator = (url: string) => string;

export interface LoadTilesetOptions {
  /** 所有请求 URL（含 tileset.json 本身）在解析后统一经过此钩子。 */
  urlDecorator?: TileUrlDecorator;
  /** 附加到 tileset.json（及后续 content）请求的 HTTP 头（P1-F 认证）。 */
  headers?: Record<string, string>;
}

// ── tileset.json 原始结构（只声明调度层消费的字段）─────────────────────────

interface RawBoundingVolume {
  box?: number[];
  sphere?: number[];
  region?: number[];
}

interface RawContent {
  uri?: string;
  extensions?: Record<string, unknown>;
  /** 3D Tiles 1.1 核心 content 级 metadata 实体（只读）。 */
  metadata?: unknown;
}

interface RawImplicitTiling {
  subdivisionScheme?: string;
  subtreeLevels?: number;
  availableLevels?: number;
  content?: RawContent;
  subtrees?: { uri?: string };
}

interface RawTile {
  transform?: number[];
  geometricError?: number;
  refine?: string;
  boundingVolume?: RawBoundingVolume;
  content?: RawContent;
  contents?: RawContent[];
  children?: RawTile[];
  implicitTiling?: RawImplicitTiling;
  /** 瓦片级扩展（1.0 的 `3DTILES_implicit_tiling`、`3DTILES_multiple_contents` 等）。 */
  extensions?: Record<string, unknown>;
  /** 3D Tiles 1.1 核心 tile 级 metadata 实体（只读）。 */
  metadata?: unknown;
}

interface RawTileset {
  root?: RawTile;
  geometricError?: number;
  extensionsRequired?: unknown;
  extensionsUsed?: unknown;
}

// ── 取数 ─────────────────────────────────────────────────────────────────────

/**
 * tileset 级扩展门禁：`extensionsRequired` 含白名单外扩展 → 抛错列名（防静默画错）；
 * `extensionsUsed` 含白名单外扩展 → console.warn 降级（尽力解析）。
 *
 * @throws Error `extensionsRequired` 不是字符串数组或含不支持的扩展
 */
export function checkTilesetExtensions(json: { extensionsRequired?: unknown; extensionsUsed?: unknown }): void {
  const required = json.extensionsRequired;
  if (required !== undefined) {
    if (!Array.isArray(required) || required.some((name) => typeof name !== 'string')) {
      throw new Error('TilesetContentLoader: extensionsRequired 必须是字符串数组');
    }
    const unsupported = (required as string[]).filter((name) => !SUPPORTED_TILESET_EXTENSIONS.includes(name));
    if (unsupported.length > 0) {
      throw new Error(`TilesetContentLoader: unsupported required tileset extension(s): ${unsupported.join(', ')}`);
    }
  }
  const used = json.extensionsUsed;
  if (Array.isArray(used)) {
    for (const name of used) {
      if (typeof name === 'string' && !SUPPORTED_TILESET_EXTENSIONS.includes(name)) {
        console.warn(`TilesetContentLoader: tileset uses unsupported extension "${name}" — ignoring (degraded)`);
      }
    }
  }
}

/**
 * fetch 并解析 tileset.json。URL 先经 urlDecorator（Google key 注入），
 * 走 fetchArrayBuffer（显式 .gz 自动解压）→ JSON.parse → 扩展门禁。
 * 网络/JSON/扩展门禁错误向上抛（调用方决定整树失败语义）。
 */
export async function fetchTilesetJson(
  url: string,
  options?: LoadTilesetOptions
): Promise<{ json: RawTileset; finalUrl: string }> {
  const finalUrl = options?.urlDecorator ? options.urlDecorator(url) : url;
  const buffer = await fetchArrayBuffer(finalUrl, options?.headers ? { init: { headers: options.headers } } : undefined);
  const text = new TextDecoder().decode(buffer);
  const json = JSON.parse(text) as RawTileset;
  if (!json || typeof json !== 'object' || !json.root) {
    throw new Error(`TilesetContentLoader: "${finalUrl}" 不是合法 tileset.json（缺 root）`);
  }
  checkTilesetExtensions(json);
  return { json, finalUrl };
}

// ── 子树取数（隐式瓦片） ─────────────────────────────────────────────────────

/** `loadSubtree` 的解码选项（子树的细分方案 / 层数来自 tileset.json 的 `implicitTiling`）。 */
export interface LoadSubtreeDecodeOptions {
  readonly subdivisionScheme: SubdivisionScheme;
  readonly subtreeLevels: number;
}

/**
 * 取回并解码一棵隐式瓦片子树（二进制 `subt` 或纯 JSON 两种形态）。
 *
 * - 外部 buffer（`buffers[i].uri` 非空、非 data URI）先按相对子树 URL 取回再一并交给
 *   `decodeSubtree`（`externalBuffers[uri]`）；外部 buffer URI 不经过 urlDecorator
 *   （W1 限制：子树元数据外链 buffer 极罕见，必要时 W2 补）。
 * - 任何网络 / 解码错误向上抛（`Tileset3D` 计入 failed 并进入 30 s 重试窗口）。
 */
export async function loadSubtree(
  url: string,
  decodeOptions: LoadSubtreeDecodeOptions,
  fetchOptions?: { init?: RequestInit }
): Promise<Subtree> {
  const buffer = await fetchArrayBuffer(url, { init: fetchOptions?.init });
  const externalUris = listSubtreeExternalBufferUris(buffer);
  const externalBuffers: Record<string, ArrayBuffer> = {};
  for (const uri of externalUris) {
    externalBuffers[uri] = await fetchArrayBuffer(resolveRelativeUrl(uri, url), { init: fetchOptions?.init });
  }
  return decodeSubtree(buffer, {
    subdivisionScheme: decodeOptions.subdivisionScheme,
    subtreeLevels: decodeOptions.subtreeLevels,
    externalBuffers,
  });
}

/** 从子树字节里读出外部 buffer 的 URI 列表（只做 JSON 窥探；真正的校验由 decodeSubtree 做）。 */
function listSubtreeExternalBufferUris(buffer: ArrayBuffer): string[] {
  const bytes = new Uint8Array(buffer);
  let jsonText: string | null = null;
  if (bytes.length >= 24 && bytes[0] === 0x73 && bytes[1] === 0x75 && bytes[2] === 0x62 && bytes[3] === 0x74) {
    // 'subt' 二进制头：JSON 长度在偏移 8（u64 低 32 位；高位非 0 的极端情况交给 decodeSubtree 报错）
    const jsonLength = new DataView(buffer).getUint32(8, true);
    if (jsonLength > 0 && 24 + jsonLength <= bytes.length) {
      jsonText = new TextDecoder().decode(bytes.subarray(24, 24 + jsonLength));
    }
  } else {
    jsonText = new TextDecoder().decode(bytes);
  }
  if (jsonText === null) return [];
  let json: unknown;
  try {
    json = JSON.parse(jsonText.trim());
  } catch {
    return []; // 非法 JSON：交给 decodeSubtree 抛清晰错误
  }
  if (json === null || typeof json !== 'object') return [];
  const buffers = (json as { buffers?: unknown }).buffers;
  if (!Array.isArray(buffers)) return [];
  const uris: string[] = [];
  for (const entry of buffers) {
    if (entry === null || typeof entry !== 'object') continue;
    const uri = (entry as { uri?: unknown }).uri;
    if (typeof uri === 'string' && uri.length > 0 && !uri.startsWith('data:')) uris.push(uri);
  }
  return uris;
}

// ── 树解析 ───────────────────────────────────────────────────────────────────

/**
 * 解析 tileset 树。`baseUrl` 为 tileset.json 的最终 URL（content uri 的
 * 相对基准）；`baseUrl` 传入前应已完成 urlDecorator 加工。
 * root 缺失时抛错（fetchTilesetJson 已挡，双保险）。
 */
export function parseTileset(
  json: RawTileset,
  baseUrl: string,
  options?: LoadTilesetOptions
): TileNode {
  const root = json.root;
  if (!root) throw new Error('TilesetContentLoader: tileset.json 缺少 root 节点');

  const rootTransform = readTransform(root.transform);
  const rootNode = buildNode(root, rootTransform, null, 0, 'REPLACE', baseUrl, options);
  // tileset 级只读元数据（schema / tileset 实体 / 内联属性表）：挂在根节点上；结构错误降级为 warn
  const tilesetMetadata = readTilesetMetadata(json);
  rootNode.tilesetMetadata = tilesetMetadata;
  for (const warning of tilesetMetadata.warnings) console.warn(warning);
  return rootNode;
}

/** 16 元列主序 → Matrix4；缺省单位阵。 */
function readTransform(values?: number[]): Matrix4 {
  if (!values || values.length !== 16) return Matrix4.identity();
  return Matrix4.fromArray(values);
}

/** 递归构造节点。`parentNormalized` 为父级归一化累计矩阵。 */
function buildNode(
  raw: RawTile,
  localMetreTransform: Matrix4,
  parentNormalized: Matrix4 | null,
  depth: number,
  inheritedRefine: TileRefine,
  baseUrl: string,
  options?: LoadTilesetOptions
): TileNode {
  // 归一化累计（见文件头推导）：根 = S×T；子 = N父×T子（等价于整体 S×T_acc）
  const transform = parentNormalized
    ? Matrix4.multiply(parentNormalized, localMetreTransform, new Matrix4())
    : Matrix4.multiply(
        Matrix4.fromUniformScale(1.0 / TILESET_EARTH_SCALE),
        localMetreTransform,
        new Matrix4()
      );

  const refine: TileRefine =
    raw.refine === 'ADD' ? 'ADD' : raw.refine === 'REPLACE' ? 'REPLACE' : inheritedRefine;

  const geometricError = typeof raw.geometricError === 'number' ? raw.geometricError : 0;

  // 隐式瓦片根：内容与子节点由子树可用性决定（tileset.json 的 content 不直接使用）
  const implicitRaw = readImplicitTiling(raw);
  const contents = implicitRaw ? [] : resolveContents(raw, baseUrl, options);

  const node: TileNode = {
    transform,
    geometricError,
    refine,
    sphere: boundingVolumeToSphere(raw.boundingVolume, transform),
    contents,
    get content(): TileContent | null {
      return node.contents.length > 0 ? node.contents[0] : null;
    },
    children: [],
    parent: null,
    depth,
  };
  // 瓦片级只读元数据（1.1 核心 `metadata` 优先，回退 1.0 扩展）；结构非法只 warn，不阻断树加载
  const tileMetadata = readInlineMetadataEntity(raw, 'TilesetContentLoader: tile');
  if (tileMetadata) node.metadata = tileMetadata;

  if (implicitRaw) {
    node.implicit = resolveImplicit(implicitRaw, raw, node, baseUrl, options);
  }

  for (const child of raw.children ?? []) {
    const childNode = buildNode(
      child,
      readTransform(child.transform),
      transform,
      depth + 1,
      refine,
      baseUrl,
      options
    );
    childNode.parent = node;
    node.children.push(childNode);
  }
  return node;
}

/** 解析一个瓦片的内容列表：1.1 `contents[]` > 1.0 `3DTILES_multiple_contents` 扩展 > 单 `content`。 */
function resolveContents(raw: RawTile, baseUrl: string, options?: LoadTilesetOptions): TileContent[] {
  const rawList: RawContent[] = [];
  if (Array.isArray(raw.contents)) {
    for (const entry of raw.contents) if (entry && typeof entry === 'object') rawList.push(entry);
  } else if (raw.content) {
    const multi = raw.content.extensions?.['3DTILES_multiple_contents'] as { contents?: RawContent[] } | undefined;
    if (multi && Array.isArray(multi.contents) && multi.contents.length > 0) {
      for (const entry of multi.contents) if (entry && typeof entry === 'object') rawList.push(entry);
    } else {
      rawList.push(raw.content);
    }
  }
  const contents: TileContent[] = [];
  for (const entry of rawList) {
    const resolved = resolveContent(entry, baseUrl, options);
    if (resolved) contents.push(resolved);
  }
  return contents;
}

/** 由 URI 扩展名判定内容类型（识别不了的返回 'unknown'，取数层再按字节 magic 分派）。 */
export function kindFromTileUri(uri: string): TileContentKind {
  const lower = uri.split('?')[0].toLowerCase();
  if (lower.endsWith('.b3dm')) return 'b3dm';
  if (lower.endsWith('.glb') || lower.endsWith('.gltf')) return 'glb';
  if (lower.endsWith('.pnts')) return 'pnts';
  if (lower.endsWith('.i3dm')) return 'i3dm';
  if (lower.endsWith('.cmpt')) return 'cmpt';
  return 'unknown';
}

/** 相对 baseUrl 解析绝对 URL（baseUrl 可无 origin：先补页面 origin），再经 urlDecorator。 */
function resolveAbsoluteUrl(uri: string, baseUrl: string, options?: LoadTilesetOptions): string {
  let resolvedUrl: string;
  try {
    const base = new URL(baseUrl, typeof location !== 'undefined' ? location.href : 'http://localhost/').href;
    resolvedUrl = new URL(uri, base).href;
  } catch {
    resolvedUrl = uri; // 非法 URL 时保底原样（请求时再报错，不静默）
  }
  if (options?.urlDecorator) resolvedUrl = options.urlDecorator(resolvedUrl);
  return resolvedUrl;
}

/** 以已解析的绝对 URL 为基准解析相对 URI（子树外链 buffer 等）；失败原样返回。 */
function resolveRelativeUrl(uri: string, baseUrl: string): string {
  try {
    const base = new URL(baseUrl, typeof location !== 'undefined' ? location.href : 'http://localhost/').href;
    return new URL(uri, base).href;
  } catch {
    return uri;
  }
}

function resolveContent(
  raw: RawContent | undefined,
  baseUrl: string,
  options?: LoadTilesetOptions
): TileContent | null {
  if (!raw || typeof raw.uri !== 'string' || raw.uri.length === 0) return null;
  const uri = raw.uri;
  // 内容级只读元数据（1.1 核心 `content.metadata` 优先，回退 1.0 扩展）；结构非法只 warn
  const metadata = readInlineMetadataEntity(raw, 'TilesetContentLoader: content');
  // 3DTiles 1.1 内嵌 content：uri 为 data: URI（base64 glb 内嵌进
  // tileset.json）。不走 URL 相对解析（无 base 可言）、也不过 urlDecorator
  // （key 注入等对自包含数据无意义）；resolvedUrl 原样持有，取数层
  // （TilesetPrimitive）按前缀识别直接解码、不发网络请求。
  if (uri.startsWith('data:')) {
    const comma = uri.indexOf(',');
    const mime = comma > 5 ? uri.slice(5, comma).split(';')[0].toLowerCase() : '';
    const kind: TileContentKind = mime.includes('gltf') || mime === '' ? 'glb' : 'unknown';
    return { uri, resolvedUrl: uri, kind, ...(metadata ? { metadata } : {}) };
  }
  const resolvedUrl = resolveAbsoluteUrl(uri, baseUrl, options);
  return { uri, resolvedUrl, kind: kindFromTileUri(uri), ...(metadata ? { metadata } : {}) };
}

// ── 隐式瓦片（implicit tiling） ──────────────────────────────────────────────

/**
 * 取瓦片的隐式细分描述：核心字段 `tile.implicitTiling`（3D Tiles 1.1）优先；
 * 1.0 扩展写法 `tile.extensions['3DTILES_implicit_tiling']` 兼容读取（扩展体本身不含
 * `content`，内容模板写在瓦片自身的 `content.uri` / `contents[]` 上，见 {@link resolveImplicit}）。
 * 扩展存在但不是对象 → 抛清晰错误（不静默忽略）。
 */
function readImplicitTiling(raw: RawTile): RawImplicitTiling | undefined {
  if (raw.implicitTiling !== undefined) return raw.implicitTiling;
  const ext = raw.extensions?.['3DTILES_implicit_tiling'];
  if (ext === undefined || ext === null) return undefined;
  if (typeof ext !== 'object' || Array.isArray(ext)) {
    throw new Error("TilesetContentLoader: tile.extensions['3DTILES_implicit_tiling'] 必须是对象");
  }
  return ext as RawImplicitTiling;
}

/**
 * 解析 `implicitTiling` 描述 → {@link ImplicitTileInfo}；非法配置抛清晰错误。
 *
 * 内容模板来源：1.1 核心写法取 `it.content.uri`（可带 `3DTILES_multiple_contents` 扩展）；
 * 1.0 扩展写法（`it.content` 缺省）回退到瓦片自身的 `contents[]` / `content.uri`。
 */
function resolveImplicit(
  it: RawImplicitTiling,
  raw: RawTile,
  node: TileNode,
  baseUrl: string,
  options?: LoadTilesetOptions
): ImplicitTileInfo {
  const scheme = it.subdivisionScheme;
  if (scheme !== 'QUADTREE' && scheme !== 'OCTREE') {
    throw new Error(
      `TilesetContentLoader: implicitTiling.subdivisionScheme 必须是 QUADTREE 或 OCTREE（收到 ${JSON.stringify(scheme)}）`
    );
  }
  const subtreeLevels = it.subtreeLevels;
  if (typeof subtreeLevels !== 'number' || !Number.isInteger(subtreeLevels) || subtreeLevels < 1) {
    throw new Error(`TilesetContentLoader: implicitTiling.subtreeLevels 必须是正整数（收到 ${JSON.stringify(subtreeLevels)}）`);
  }
  const availableLevels = it.availableLevels;
  if (typeof availableLevels !== 'number' || !Number.isInteger(availableLevels) || availableLevels < 1) {
    throw new Error(`TilesetContentLoader: implicitTiling.availableLevels 必须是正整数（收到 ${JSON.stringify(availableLevels)}）`);
  }
  const nodeCount = subtreeNodeCount(subtreeLevels, scheme);
  if (nodeCount > MAX_IMPLICIT_SUBTREE_NODES) {
    throw new Error(
      `TilesetContentLoader: implicitTiling.subtreeLevels ${subtreeLevels}（${scheme}）单棵子树 ${nodeCount} 个节点，` +
        `超过上限 ${MAX_IMPLICIT_SUBTREE_NODES}`
    );
  }
  const subtreesUri = it.subtrees?.uri;
  if (typeof subtreesUri !== 'string' || subtreesUri.length === 0) {
    throw new Error('TilesetContentLoader: implicitTiling.subtrees.uri 缺失');
  }
  const contentTemplates: string[] = [];
  if (it.content) {
    const multi = it.content.extensions?.['3DTILES_multiple_contents'] as { contents?: RawContent[] } | undefined;
    if (multi && Array.isArray(multi.contents)) {
      for (const entry of multi.contents) {
        if (entry && typeof entry.uri === 'string' && entry.uri.length > 0) contentTemplates.push(entry.uri);
      }
    } else if (typeof it.content.uri === 'string' && it.content.uri.length > 0) {
      contentTemplates.push(it.content.uri);
    }
  }
  if (contentTemplates.length === 0) {
    // 1.0 扩展写法：内容模板在瓦片自身（contents[] 优先，其次 content.uri / multiple_contents 扩展）
    if (Array.isArray(raw.contents)) {
      for (const entry of raw.contents) {
        if (entry && typeof entry.uri === 'string' && entry.uri.length > 0) contentTemplates.push(entry.uri);
      }
    }
    if (contentTemplates.length === 0 && raw.content) {
      const multi = raw.content.extensions?.['3DTILES_multiple_contents'] as { contents?: RawContent[] } | undefined;
      if (multi && Array.isArray(multi.contents)) {
        for (const entry of multi.contents) {
          if (entry && typeof entry.uri === 'string' && entry.uri.length > 0) contentTemplates.push(entry.uri);
        }
      }
      if (contentTemplates.length === 0 && typeof raw.content.uri === 'string' && raw.content.uri.length > 0) {
        contentTemplates.push(raw.content.uri);
      }
    }
  }
  const bv = raw.boundingVolume;
  if (!bv || (bv.box === undefined && bv.region === undefined)) {
    throw new Error('TilesetContentLoader: 隐式瓦片要求 box 或 region 包围体（sphere 不支持隐式细分）');
  }
  const rootBoundingVolume: BoundingVolume = { ...(bv.box ? { box: bv.box } : {}), ...(bv.region ? { region: bv.region } : {}) };
  // 立即校验根包围体（sphere / 非法长度在此抛错，不拖到取子树时）
  deriveBoundingVolume(
    rootBoundingVolume,
    scheme === 'OCTREE' ? { level: 0, x: 0, y: 0, z: 0 } : { level: 0, x: 0, y: 0 },
    scheme
  );
  return {
    subdivisionScheme: scheme,
    subtreeLevels,
    availableLevels,
    contentTemplates,
    subtreeUriTemplate: subtreesUri,
    coordinates: scheme === 'OCTREE' ? { level: 0, x: 0, y: 0, z: 0 } : { level: 0, x: 0, y: 0 },
    rootBoundingVolume,
    rootGeometricError: node.geometricError,
    isSubtreeRoot: true,
    baseUrl,
    urlDecorator: options?.urlDecorator,
    subtreeLoaded: false,
  };
}

/** 由隐式元数据展开子树 URI（绝对 URL，已过 urlDecorator）。 */
export function expandSubtreeUrl(info: ImplicitTileInfo, coordinates: TileCoordinates): string {
  const expanded = expandTileTemplate(info.subtreeUriTemplate, coordinates);
  return resolveAbsoluteUrl(expanded, info.baseUrl, { urlDecorator: info.urlDecorator });
}

/**
 * 把一棵已解码子树展开到隐式瓦片树的某个子树根节点上（写 `node.contents` / `node.children`）：
 *
 * - 根节点自身内容：`contentAvailability[c].isAvailable(0)` → 模板按绝对坐标 `0` 展开；
 * - 相对层 1..min(subtreeLevels, availableLevels − 根绝对层) − 1：按 `tileAvailability`
 *   （下标 = `availabilityIndex(相对坐标)`）逐个建子节点；父节点不可用时补占位祖先；
 *   内容按 `contentAvailability[c]` 同位；
 * - 相对层 = subtreeLevels（且绝对层 < availableLevels）：按 `childSubtreeAvailability`
 *   （下标 = `mortonIndex`）建「子树根占位节点」——带 `implicit` 元数据、无内容，
 *   其子树在 Tileset3D 需要细分 / 选中时再惰性取回；
 * - 节点几何误差 = `rootGeometricError / 2^绝对层`；包围体用 `deriveBoundingVolume`
 *   从隐式根包围体按绝对坐标直接推导（规范推荐口径）；transform / refine 继承子树根。
 *
 * 幂等性：调用方（Tileset3D）保证每个子树根只展开一次；重复调用会重建其 children。
 *
 * @throws Error 根节点没有 `implicit` 元数据
 */
export function expandImplicitSubtree(rootNode: TileNode, subtree: Subtree): void {
  const info = rootNode.implicit;
  if (!info) {
    throw new Error('TilesetContentLoader: expandImplicitSubtree 需要带 implicit 元数据的节点');
  }
  const scheme = info.subdivisionScheme;
  const isOctree = scheme === 'OCTREE';
  const L = info.subtreeLevels;
  const rootAbs = info.coordinates;
  const baseLevel = rootAbs.level;
  const baseX = rootAbs.x;
  const baseY = rootAbs.y;
  const baseZ = rootAbs.z ?? 0;

  const makeAbsCoords = (l: number, x: number, y: number, z: number): TileCoordinates => {
    const scale = 2 ** l;
    return isOctree
      ? { level: baseLevel + l, x: baseX * scale + x, y: baseY * scale + y, z: baseZ * scale + z }
      : { level: baseLevel + l, x: baseX * scale + x, y: baseY * scale + y };
  };

  const makeContent = (template: string, abs: TileCoordinates): TileContent => {
    const expanded = expandTileTemplate(template, abs);
    const resolved = resolveContent({ uri: expanded }, info.baseUrl, { urlDecorator: info.urlDecorator });
    if (!resolved) throw new Error(`TilesetContentLoader: 隐式内容模板 "${template}" 展开后为空`);
    return resolved;
  };

  const contentCount = Math.min(info.contentTemplates.length, subtree.contentAvailability.length);

  // ── 根节点自身内容（相对坐标 (0,0,0[,0]) → 可用性下标 0）──
  const rootContents: TileContent[] = [];
  for (let c = 0; c < contentCount; c++) {
    if (subtree.contentAvailability[c].isAvailable(0)) {
      rootContents.push(makeContent(info.contentTemplates[c], rootAbs));
    }
  }
  rootNode.contents = rootContents;

  rootNode.children = [];
  const nodeKey = (l: number, x: number, y: number, z: number): string => `${l}:${x}:${y}:${z}`;
  const nodesByKey = new Map<string, TileNode>();
  nodesByKey.set(nodeKey(0, 0, 0, 0), rootNode);

  /** 取（必要时补建占位祖先）相对坐标 (l,x,y,z) 的节点。 */
  const ensureNode = (l: number, x: number, y: number, z: number): TileNode => {
    const key = nodeKey(l, x, y, z);
    const existing = nodesByKey.get(key);
    if (existing) return existing;
    const parent = l === 0 ? rootNode : ensureNode(l - 1, x >> 1, y >> 1, z >> 1);
    const node = makeImplicitChild(parent, l, x, y, z, -1);
    parent.children.push(node);
    nodesByKey.set(key, node);
    return node;
  };

  /**
   * 建隐式子节点：`availabilityIndex < 0` = 占位祖先（无内容，防御性）；
   * 否则按 contentAvailability 填 contents。`l === L` 时（子树根占位）改为带 implicit 元数据。
   */
  const makeImplicitChild = (
    parent: TileNode,
    l: number,
    x: number,
    y: number,
    z: number,
    availabilityIdx: number
  ): TileNode => {
    const abs = makeAbsCoords(l, x, y, z);
    const bv = deriveBoundingVolume(info.rootBoundingVolume, abs, scheme);
    const contents: TileContent[] = [];
    if (availabilityIdx >= 0) {
      const rel: TileCoordinates = isOctree ? { level: l, x, y, z } : { level: l, x, y };
      const idx = availabilityIndex(rel, scheme);
      for (let c = 0; c < contentCount; c++) {
        if (subtree.contentAvailability[c].isAvailable(idx)) {
          contents.push(makeContent(info.contentTemplates[c], abs));
        }
      }
    }
    const child: TileNode = {
      transform: rootNode.transform,
      geometricError: info.rootGeometricError / 2 ** abs.level,
      refine: rootNode.refine,
      sphere: boundingVolumeToSphere(bv, rootNode.transform),
      contents,
      get content(): TileContent | null {
        return child.contents.length > 0 ? child.contents[0] : null;
      },
      children: [],
      parent,
      depth: rootNode.depth + l,
    };
    if (l === L) {
      // 子子树根占位节点：无内容（其内容由下一棵子树的根可用性位决定），等惰性展开
      child.contents = [];
      child.implicit = {
        subdivisionScheme: scheme,
        subtreeLevels: L,
        availableLevels: info.availableLevels,
        contentTemplates: info.contentTemplates,
        subtreeUriTemplate: info.subtreeUriTemplate,
        coordinates: abs,
        rootBoundingVolume: info.rootBoundingVolume,
        rootGeometricError: info.rootGeometricError,
        isSubtreeRoot: true,
        baseUrl: info.baseUrl,
        urlDecorator: info.urlDecorator,
        subtreeLoaded: false,
      };
    }
    return child;
  };

  // ── 相对层 1..min(L, availableLevels − baseLevel) − 1：子树内瓦片 ──
  const maxRelLevel = Math.min(L, info.availableLevels - baseLevel);
  for (let l = 1; l < maxRelLevel; l++) {
    const span = 2 ** l;
    const zSpan = isOctree ? span : 1;
    for (let x = 0; x < span; x++) {
      for (let y = 0; y < span; y++) {
        for (let z = 0; z < zSpan; z++) {
          const rel: TileCoordinates = isOctree ? { level: l, x, y, z } : { level: l, x, y };
          const idx = availabilityIndex(rel, scheme);
          if (!subtree.tileAvailability.isAvailable(idx)) continue;
          const parent = ensureNode(l - 1, x >> 1, y >> 1, z >> 1);
          const child = makeImplicitChild(parent, l, x, y, z, idx);
          parent.children.push(child);
          nodesByKey.set(nodeKey(l, x, y, z), child);
        }
      }
    }
  }

  // ── 相对层 L：子子树根占位节点（仅当子树之外还有层）──
  if (baseLevel + L < info.availableLevels) {
    const span = 2 ** L;
    const zSpan = isOctree ? span : 1;
    const childAvailability = subtree.childSubtreeAvailability;
    for (let x = 0; x < span; x++) {
      for (let y = 0; y < span; y++) {
        for (let z = 0; z < zSpan; z++) {
          const morton = isOctree ? mortonIndex(x, y, z) : mortonIndex(x, y);
          if (!childAvailability.isAvailable(morton)) continue;
          const parent = ensureNode(L - 1, x >> 1, y >> 1, z >> 1);
          const child = makeImplicitChild(parent, L, x, y, z, -1);
          parent.children.push(child);
          nodesByKey.set(nodeKey(L, x, y, z), child);
        }
      }
    }
  }

  info.subtreeLoaded = true;
}

// ── boundingVolume → 世界包围球 ─────────────────────────────────────────────

/**
 * 统一转世界（归一化 ECEF）包围球。
 * - sphere [cx,cy,cz,r]：局部米制 → transform 映射中心、r/R 缩放半径；
 * - box [cx,cy,cz, 3×3 半轴（列主序）]：半轴列最大模为保守半径（轴对齐
 *   半轴退化为 AABB 外接球，调度剔除用足够）；中心同 sphere；
 * - region [w,s,e,n,minH,maxH]（弧度）：绝对 WGS84，与 transform 无关。
 *   8 角点（经纬×高度组合）米制 ECEF 造保守球后整体 /R。
 * 缺失/非法 boundingVolume → 单位球兜底（warn，不炸整树）。
 */
function boundingVolumeToSphere(
  bv: RawBoundingVolume | BoundingVolume | undefined,
  transform: Matrix4
): { center: Cartesian3; radius: number } {
  const fallback = { center: new Cartesian3(0, 0, 0), radius: 1 };
  if (!bv) {
    console.warn('TilesetContentLoader: tile 缺少 boundingVolume，用单位球兜底');
    return fallback;
  }

  if (bv.sphere && bv.sphere.length >= 4) {
    const [cx, cy, cz, r] = bv.sphere;
    return transformSphere(new Cartesian3(cx, cy, cz), r, transform);
  }

  if (bv.box && bv.box.length >= 12) {
    const [cx, cy, cz, x0, x1, x2, y0, y1, y2, z0, z1, z2] = bv.box;
    // 保守半径 = 三个半轴列的最大模
    const colLen = (a: number, b: number, c: number) => Math.hypot(a, b, c);
    const r = Math.max(colLen(x0, x1, x2), colLen(y0, y1, y2), colLen(z0, z1, z2));
    return transformSphere(new Cartesian3(cx, cy, cz), r, transform);
  }

  if (bv.region && bv.region.length >= 6) {
    const [west, south, east, north, minH, maxH] = bv.region;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const lon of [west, east]) {
      for (const lat of [south, north]) {
        for (const h of [minH, maxH]) {
          const p = Cartesian3.fromRadians(lon, lat, h);
          minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
          minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
          minZ = Math.min(minZ, p.z); maxZ = Math.max(maxZ, p.z);
        }
      }
    }
    const centreMetre = new Cartesian3((minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2);
    const radiusMetre = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) / 2;
    const inv = 1.0 / TILESET_EARTH_SCALE;
    return {
      center: new Cartesian3(centreMetre.x * inv, centreMetre.y * inv, centreMetre.z * inv),
      radius: Math.max(radiusMetre * inv, 1e-9),
    };
  }

  console.warn('TilesetContentLoader: boundingVolume 字段无法识别，用单位球兜底');
  return fallback;
}

/** 局部米制球（中心 c、半径 r）经归一化累计矩阵映射为世界球。 */
function transformSphere(
  c: Cartesian3,
  r: number,
  transform: Matrix4
): { center: Cartesian3; radius: number } {
  const m = transform.values;
  // 列主序：世界中心 = M·c（上 3×3 + 平移列）；c 是米制数值
  const center = new Cartesian3(
    m[0] * c.x + m[4] * c.y + m[8]  * c.z + m[12],
    m[1] * c.x + m[5] * c.y + m[9]  * c.z + m[13],
    m[2] * c.x + m[6] * c.y + m[10] * c.z + m[14]
  );
  // 半径按旋转列最大模缩放（单位旋转基下 = 1/R，即米 → 归一化）
  const s0 = Math.hypot(m[0], m[1], m[2]);
  const s1 = Math.hypot(m[4], m[5], m[6]);
  const s2 = Math.hypot(m[8], m[9], m[10]);
  return { center, radius: Math.max(r * Math.max(s0, s1, s2), 1e-9) };
}
