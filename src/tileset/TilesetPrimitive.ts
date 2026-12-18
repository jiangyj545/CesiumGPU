/**
 * TilesetPrimitive – 3DTiles content → Primitive[] / PointCloudBatch[] 组装。
 *
 * 流水线（对齐 Model.ts 的 fromGltfAsync / _createPrimitive 模式）：
 *   content fetch（或 data: URI 解码）→ 字节级 magic 分派（b3dm / i3dm / pnts / cmpt / glTF；
 *   magic 不认识时回退扩展名语义）→ 各形态组装 → 返回未注册的产物（场景注册与 show/remove
 *   由 Tileset3D 统一管）。
 *
 * 各形态：
 * - b3dm：extractGlb + RTC_CENTER + 批次表 → `GltfLoader.parseGlbBuffer` → `buildTilePrimitives`；
 * - glb / gltf（3DTiles 1.1）：整包 `parseGlbBuffer` → `buildTilePrimitives`；
 * - pnts：`parsePnts` → `buildPointCloudRecords`（瓦片局部米 → tileTransform → 归一化 ECEF；
 *   相对瓦片包围球中心存 f32 米；rgba8 打包）→ `new PointCloudBatch`（交给 `scene.pointClouds`）；
 * - i3dm：`parseI3dm` → 内嵌 GLB / 外链 glTF → `parseGlbBuffer` → 逐实例 TRS 烘焙成一个网格
 *   （单 primitive、0 额外管线）→ `buildTilePrimitives`；实例 batchId 写入逐顶点 batchIds →
 *   `instanceIds` → 拾取得到 `Cesium3DTileFeature.batchId`；
 * - cmpt：`parseCmpt` 切片 → 对内瓦片递归走上述分派并合并 primitives / textures /
 *   primitiveBatches / pointBatches。
 *
 * ── 世界矩阵合成（b3dm / 纯 glb）──
 *   world = tileTransform × yUpFix × rtcTranslate × nodeMatrix
 *   - tileTransform：TileNode 的归一化累计矩阵（含 1/R 缩放，右侧可喂米）；
 *   - yUpFix = rotX(+90°)：glTF Y-up → 引擎 Z-up（Model.ts:23-33 同款；
 *     fromRotationX 列布局下 gltf +Y → 引擎 +Z）；
 *   - rtcTranslate：RTC_CENTER（米）平移，作用于 glTF 原始坐标系
 *     （Y-up、yUpFix 之前）——与 CesiumJS 顶点着色器语义一致；
 *   - nodeMatrix：glTF 节点矩阵（米制，parseGlbBuffer 逐 primitive 输出）。
 *
 * ── i3dm 实例 TRS 的位置（为什么烘焙到 Y-up 模型帧里）──
 * 规范口径（CesiumJS `modelMatrix = tile.computedTransform × instanceTransform`，`Model`
 * 内部再右乘 `yUpToZUp`）：实例位置 / NORMAL_UP / NORMAL_RIGHT 都在**瓦片局部 Z-up 帧**，
 * 所以 `world = tileTransform × T(pos) · R · S × yUpFix × nodeMatrix`。而
 * `buildTilePrimitives` 对传入的模型算 `world = tileTransform × yUpFix × nodeMatrix'`，
 * 因此烘焙前把实例变换换到 glTF Y-up 模型帧：
 *   `M_i = yUpFix⁻¹ × (T(pos_i − O) · R_i · S_i) × yUpFix`
 *   `nodeMatrix' = M_i × nodeMatrix`，顶点 `p' = L·p + t`、法线 `n' = normalize((L⁻¹)ᵀ·n)`。
 * 于是 `tileTransform × T(O) × yUpFix × M_i × nodeMatrix = tileTransform × T(pos_i)·R·S × yUpFix × nodeMatrix`
 * 与规范逐项一致（RTC_CENTER 已由 I3dmDecoder 加进 `positions`，这里只减原点 O）。
 * EAST_NORTH_UP = true 且无逐实例朝向时，R_i 取实例位置处 WGS84 当地 ENU 基在瓦片局部帧
 * 下的表示（`M_tileᵀ · R_enu`，M_tile = tileTransform 3×3 归一化列）。
 *
 * **烘焙原点 O（f32 精度关键）**：实例位置 / RTC_CENTER 可能是绝对 ECEF（≈6.4e6 m），
 * 直接写进 f32 顶点会以 0.5 m 的 ulp 量化、把 0.01 m 级实例几何全部抹平。故：
 *   ① 实例偏移优先取解码器的 `localPositions`（反量化后、**未加 RTC_CENTER** 的局部 f32
 *      坐标），`RTC_CENTER` 在 f64 里加回——绝对 ECEF 量级的 RTC 不再在解码 / 烘焙任一环节
 *      以 f32 舍入相对细节（旧解码器结果无该字段时退回已含 RTC 的 `positions`）；
 *   ② 顶点只存「相对瓦片局部原点 O」的米制偏移（小量级 f32 无损），绝对位置放进模型矩阵：
 *      `tileTransform' = tileTransform × T(O)`（`T(O)` 带 f64 exactTranslation 旁车，乘出
 *      规范化世界的平移列原值），i3dm 图元同时开 `Primitive.transSplit`（矩阵 RTC：平移列
 *      hi/lo 拆分进 UBO，shader 走加密相机相对路径）——绝对定位与深度都不再受 f32 0.38 m
 *      网格影响。
 * O = `RTC_CENTER`（存在时；`getGlobalVec3` 返回 f32 值以 JS number 承载，减法在 f64 里做）
 * 否则为实例位置质心。pnts 的 `buildPointCloudRecords` 同样优先 `localPositions`。
 *
 * 烘焙顶点数上限 `I3DM_MAX_BAKED_VERTICES`（2 M / 瓦片）：超出 warn 并截断为前若干个完整实例
 * （不静默画错；被截断的实例不出现，日志给出截断前的实例数）。
 */

import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { Color } from '../math/Color';
import { Matrix4 } from '../math/Matrix4';
import { Context } from '../renderer/Context';
import { Primitive } from '../scene/Primitive';
import {
  PointCloudBatch,
  POINT_CLOUD_EARTH_RADIUS,
} from '../scene/PointCloudCollection';
import type { PointCloudRecords } from '../scene/PointCloudCollection';
import { GltfLoader } from '../loader/GltfLoader';
import type { ParsedGltfModel, ParsedMeshPrimitive } from '../loader/GltfLoader';
import { Ktx2Decoder } from '../loader/Ktx2Decoder';
import { fetchArrayBuffer } from '../loader/fetchWithGzip';
import {
  extractGlb,
  parseRtcCenter,
  parseFeatureTableJson,
  parseBatchTable,
} from './B3dmDecoder';
import type { ExpandedBatchTable, RtcCenter } from './B3dmDecoder';
import { parsePnts } from './PntsDecoder';
import type { PntsTile } from './PntsDecoder';
import { parseI3dm } from './I3dmDecoder';
import type { I3dmTile } from './I3dmDecoder';
import { parseCmpt, readTileMagic } from './CmptDecoder';
import type { CompositeInnerTile } from './CmptDecoder';
import { toArrayBuffer } from './FeatureTable';
import type { InputBuffer } from './FeatureTable';
import {
  buildTileInstanceIds,
  tilesetPickRegistry,
} from './Cesium3DTileFeature';
import type { TileContent, TileContentKind, TileNode } from './TilesetContentLoader';

/** i3dm 烘焙后的顶点数上限（每瓦片；超出 warn 并截断为前若干个完整实例）。 */
export const I3DM_MAX_BAKED_VERTICES = 2_000_000;

/** glTF Y-up → 引擎 Z-up（rotX +90°）与逆变换。 */
const YUP_FIX = Matrix4.fromRotationX(Math.PI / 2);
const YUP_UNFIX = Matrix4.fromRotationX(-Math.PI / 2);
/** 烘焙后 primitive 的单位 nodeMatrix（列主序 16 元）。 */
const IDENTITY_MATRIX16: Float32Array = new Float32Array([
  1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
]);

/** 一个 tile content 的组装产物。 */
export interface BuiltTileContent {
  primitives: Primitive[];
  /** Primitive 之外独立持有的 GPU 纹理（KTX2 解码产物），销毁时一并释放。 */
  textures: GPUTexture[];
  /**
   * b3dm / i3dm 批次信息（P1-E feature 挑拣）：instance id 基址与批次表。
   * null = 无 `_BATCHID` / 无批次（tile 级降级）。Tileset3D 由此向
   * `tilesetPickRegistry` 注册 primitive → feature 映射。
   */
  batch: TileBatchInfo | null;
  /**
   * 各 Primitive 的批次信息（与 primitives 同序；null = 该 primitive tile 级降级）。
   * 单内容 b3dm / i3dm 全部同 `batch`；cmpt 合并后来自不同内瓦片的 primitive 各带各的
   * base（`batch` = 首个非空）。测试缝假 loader 可省略 → Tileset3D 回退为 `batch`。
   */
  primitiveBatches?: (TileBatchInfo | null)[];
  /** 点云批次（pnts；cmpt 内 pnts 合并到此）；无则省略。 */
  pointBatches?: PointCloudBatch[];
  /**
   * 各 Primitive 原始交错顶点备份（8 float/顶点，与 primitives 同序）。
   * 调度层压平恢复（`clearFlattenRegions`）与单体高亮都用它做「改前基准」。
   */
  sourceVertices?: Float32Array[];
  /**
   * 各 Primitive 最近一次上传至 GPU 的交错顶点（与 primitives 同序）；
   * 未修改时与 `sourceVertices` 同引用。
   */
  currentVertices?: Float32Array[];
  /**
   * 各 Primitive 构造时的材质基础色 [r,g,b,a]（与 primitives 同序）。
   * 单体高亮撤销时用它把 Primitive.color 还原。
   */
  baseColors?: Array<[number, number, number, number]>;
}

/** b3dm / i3dm 批次挑拣元数据（BuiltTileContent.batch）。 */
export interface TileBatchInfo {
  /** 全局 instance id 基址（batchId 编码为 base + id + 1）。 */
  base: number;
  /** 批次数（BATCH_LENGTH，或 batchIds 最大值 + 1）。 */
  count: number;
  /** 展开的批次表；无表时 null（getProperty 全 undefined）。 */
  table: ExpandedBatchTable | null;
}

/**
 * 顶点处理钩子（Tileset3D 组装与运行时重算时调用）。
 * 接收紧密局部坐标 `positions`（3 float/顶点），返回新位置数组时替换位置分量
 * （法线 / UV 不动）；返回 `null` 表示不处理。
 */
export type TilesetVertexProcessor = (
  positions: Float32Array,
  info: { worldMatrix: Matrix4; tile: TileNode | undefined }
) => Float32Array | null;

/** content 加载器签名（Tileset3D 集成测试经此注入假装配）。 */
export type TileContentLoader = (
  context: Context,
  content: TileContent,
  tileTransform: Matrix4,
  /** 网络选项（P1-F 认证 headers 等，透传给 fetch）。 */
  fetchOptions?: { init?: RequestInit },
  /** 顶点处理钩子（压平/自定义处理）；可选，测试缝不传不受影响。 */
  vertexProcessor?: TilesetVertexProcessor | null,
  /** 所在瓦片节点（透传给 vertexProcessor 的 `info.tile`）。 */
  tile?: TileNode
) => Promise<BuiltTileContent>;

/**
 * 把 `TilesetVertexProcessor` 作用到 8-float 交错顶点缓冲（pos3 + normal3 + uv2）：
 * 仅替换位置分量（0..2），法线（3..5）与 UV（6..7）逐位保留。
 * 返回 `null` 表示处理器跳过该 Primitive。
 */
export function applyVertexProcessorToInterleaved(
  source: Float32Array,
  processor: TilesetVertexProcessor,
  worldMatrix: Matrix4,
  tile: TileNode | undefined
): Float32Array<ArrayBuffer> | null {
  const vertexCount = Math.floor(source.length / 8);
  const positions = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i++) {
    const s = i * 8;
    const p = i * 3;
    positions[p]     = source[s];
    positions[p + 1] = source[s + 1];
    positions[p + 2] = source[s + 2];
  }

  const next = processor(positions, { worldMatrix, tile });
  if (next === null || next === undefined) return null;

  const out: Float32Array<ArrayBuffer> = new Float32Array(source);
  if (next.length === vertexCount * 3) {
    for (let i = 0; i < vertexCount; i++) {
      const s = i * 8;
      const p = i * 3;
      out[s]     = next[p];
      out[s + 1] = next[p + 1];
      out[s + 2] = next[p + 2];
    }
    return out;
  }
  if (next.length === source.length) {
    for (let i = 0; i < vertexCount; i++) {
      const s = i * 8;
      out[s]     = next[s];
      out[s + 1] = next[s + 1];
      out[s + 2] = next[s + 2];
    }
    return out;
  }
  throw new Error(
    `TilesetVertexProcessor: 返回数组长度 ${next.length} 不合法（期望 ${vertexCount * 3} 或 ${source.length}）`
  );
}

/**
 * data: URI → ArrayBuffer（3DTiles 1.1 内嵌 content）。支持 `;base64` 与
 * 百分号编码的明文载荷；非法格式抛错（调用方计入 failed，不静默）。
 */
export function decodeDataUri(uri: string): ArrayBuffer {
  const comma = uri.indexOf(',');
  if (comma < 0) throw new Error(`TilesetPrimitive: 非法 data: URI（缺 "," 分隔）: ${uri.slice(0, 64)}…`);
  const meta = uri.slice(5, comma);
  const payload = uri.slice(comma + 1);
  if (/;base64$/i.test(meta)) {
    const bin = atob(payload);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }
  return new TextEncoder().encode(decodeURIComponent(payload)).buffer as ArrayBuffer;
}

/**
 * 默认实现：fetch content → 字节级 magic 分派 → 组装产物。
 * data: URI（内嵌 content）直接解码、不发网络请求；其余 fetch 取数。
 * 任何失败向上抛（Tileset3D 计入 failed，单瓦片失败不炸整树）。
 */
export const loadTileContent: TileContentLoader = async (
  context: Context,
  content: TileContent,
  tileTransform: Matrix4,
  fetchOptions?: { init?: RequestInit },
  vertexProcessor?: TilesetVertexProcessor | null,
  tile?: TileNode
): Promise<BuiltTileContent> => {
  const buffer = content.resolvedUrl.startsWith('data:')
    ? decodeDataUri(content.resolvedUrl)
    : await fetchArrayBuffer(content.resolvedUrl, { init: fetchOptions?.init });
  return loadTileFromBuffer(context, buffer, content, tileTransform, fetchOptions, vertexProcessor, tile, 0);
};

/** magic 字节（前 4 字节 ANSI）→ 内容类型；不认识的返回 null。 */
function kindFromMagic(magic: string): TileContentKind | null {
  switch (magic) {
    case 'b3dm': return 'b3dm';
    case 'i3dm': return 'i3dm';
    case 'pnts': return 'pnts';
    case 'cmpt': return 'cmpt';
    case 'glTF': return 'glb';
    default: return null;
  }
}

/** 字节级 magic 分派：magic 优先，不认识时回退 tileset.json 扩展名语义（kind）。 */
function dispatchKind(buffer: ArrayBuffer, fallback: TileContentKind): TileContentKind {
  if (buffer.byteLength < 4) return fallback;
  return kindFromMagic(readTileMagic(buffer)) ?? fallback;
}

/** cmpt 内瓦片 magic → 内容类型（嵌套 cmpt 已被 parseCmpt 展开；geom / vctr 不支持）。 */
function kindFromInnerMagic(magic: string): TileContentKind | null {
  const kind = kindFromMagic(magic);
  return kind === 'cmpt' || kind === 'unknown' ? null : kind;
}

/** 以已解析的 URL 为基准解析相对 URI（i3dm 外链 glTF 等）；失败原样返回（请求时再报错）。 */
function resolveRelativeContentUrl(uri: string, baseUrl: string): string {
  try {
    const base = new URL(baseUrl, typeof location !== 'undefined' ? location.href : 'http://localhost/').href;
    return new URL(uri, base).href;
  } catch {
    return uri;
  }
}

/** 通用分派入口：cmpt 内瓦片也走这里（`depth` 仅用于防御性嵌套深度保护）。 */
async function loadTileFromBuffer(
  context: Context,
  input: InputBuffer,
  content: TileContent,
  tileTransform: Matrix4,
  fetchOptions: { init?: RequestInit } | undefined,
  vertexProcessor: TilesetVertexProcessor | null | undefined,
  tile: TileNode | undefined,
  depth: number
): Promise<BuiltTileContent> {
  if (depth > 8) {
    throw new Error(`TilesetPrimitive: content 嵌套深度超过上限（${content.uri}）`);
  }
  const buffer = toArrayBuffer(input);
  const kind = dispatchKind(buffer, content.kind);
  switch (kind) {
    case 'b3dm':
      return loadB3dmContent(context, buffer, tileTransform, vertexProcessor, tile);
    case 'pnts':
      return loadPntsContent(context, buffer, tileTransform, tile);
    case 'i3dm':
      return loadI3dmContent(context, buffer, content, tileTransform, fetchOptions, vertexProcessor, tile);
    case 'cmpt':
      return loadCmptContent(context, buffer, content, tileTransform, fetchOptions, vertexProcessor, tile, depth);
    case 'glb':
    default:
      // .glb 直 content（3DTiles 1.1）或未知类型按 GLB 试解析
      //（parseGlbBuffer 对非法容器会抛错 → 调用方计入 failed）
      return loadGlbContent(context, buffer, content, tileTransform, vertexProcessor, tile);
  }
}

// ── 各形态 content ───────────────────────────────────────────────────────────

async function loadB3dmContent(
  context: Context,
  buffer: ArrayBuffer,
  tileTransform: Matrix4,
  vertexProcessor: TilesetVertexProcessor | null | undefined,
  tile: TileNode | undefined
): Promise<BuiltTileContent> {
  const glbBuffer = extractGlb(buffer);
  const rtc = parseRtcCenter(buffer);
  const batch = parseTileBatchInfo(buffer);
  // b3dm：GLB 内嵌，保持缺省 baseUrl（文档基准）
  const parsed = await GltfLoader.parseGlbBuffer(glbBuffer);
  return buildTilePrimitives(context, parsed, tileTransform, rtc, batch, vertexProcessor ?? null, tile);
}

/**
 * 3DTiles 1.1 直 content（`.glb` / `.gltf` / `data:` 内嵌 glTF）。
 * `.gltf`（JSON 文本，非 GLB magic）的相对 buffer / image URI 以 content 的解析后绝对
 * URL 为基准（`parseGlbBuffer(buffer, baseUrl)`）；`.glb` 与 `data:` URI 保持缺省基准。
 */
async function loadGlbContent(
  context: Context,
  buffer: ArrayBuffer,
  content: TileContent,
  tileTransform: Matrix4,
  vertexProcessor: TilesetVertexProcessor | null | undefined,
  tile: TileNode | undefined
): Promise<BuiltTileContent> {
  const isGlb = buffer.byteLength >= 4 && new DataView(buffer).getUint32(0, true) === 0x46546c67;
  const baseUrl = !isGlb && !content.resolvedUrl.startsWith('data:') ? content.resolvedUrl : undefined;
  const parsed = baseUrl === undefined
    ? await GltfLoader.parseGlbBuffer(buffer)
    : await GltfLoader.parseGlbBuffer(buffer, baseUrl);
  return buildTilePrimitives(context, parsed, tileTransform, null, null, vertexProcessor ?? null, tile);
}

/** pnts：解码 → 点云记录 → `PointCloudBatch`（不建 Primitive；渲染走 PointCloudPass）。 */
function loadPntsContent(
  context: Context,
  buffer: ArrayBuffer,
  tileTransform: Matrix4,
  tile: TileNode | undefined
): BuiltTileContent {
  const tileData = parsePnts(buffer);
  const records = buildPointCloudRecords(tileData, tileTransform, tile);
  const pointBatch = new PointCloudBatch(context, records, {
    // 尺寸衰减的基准分辨率 = 瓦片几何误差（米；attenuation 关闭时不使用）
    baseResolutionMeters: tile ? tile.geometricError : 0,
  });
  return {
    primitives: [],
    textures: [],
    batch: null,
    primitiveBatches: [],
    pointBatches: [pointBatch],
  };
}

/**
 * i3dm：解码 → GLB（内嵌 / 外链）→ 逐实例 TRS 烘焙（相对瓦片局部原点 O）→ 常规 Primitive 装配。
 *
 * 精度处理（见文件头「烘焙原点 O」）：
 * - `tileTransform' = tileTransform × T(O)`（O 为 RTC_CENTER 或实例质心，f64）；
 * - 图元开 `Primitive.transSplit`（矩阵 RTC：平移列 hi/lo 拆分，shader 走相机相对精确路径）；
 * - gltfFormat=0 外链 glTF 以解析后的外链绝对 URL 为 `parseGlbBuffer` 的 baseUrl；
 *   内嵌 GLB（gltfFormat=1）保持缺省基准（其相对外链资源极少见，列已知限制）。
 *
 * 拾取：每个实例的 batchId（无 BATCH_ID 时为实例序号）写进逐顶点 batchIds →
 * `buildTilePrimitives` 偏移成全局 instance id（base + id + 1）→ `PickResult.feature`。
 */
async function loadI3dmContent(
  context: Context,
  buffer: ArrayBuffer,
  content: TileContent,
  tileTransform: Matrix4,
  fetchOptions: { init?: RequestInit } | undefined,
  vertexProcessor: TilesetVertexProcessor | null | undefined,
  tile: TileNode | undefined
): Promise<BuiltTileContent> {
  const tileData = parseI3dm(buffer);
  let glbBuffer: ArrayBuffer;
  let glbUrl: string | undefined;
  if (tileData.gltfFormat === 1) {
    if (!tileData.glb) throw new Error('TilesetPrimitive: i3dm gltfFormat=1 但缺少内嵌 GLB');
    glbBuffer = tileData.glb;
  } else {
    if (!tileData.gltfUri) throw new Error('TilesetPrimitive: i3dm gltfFormat=0 但缺少外链 glTF URI');
    glbUrl = resolveRelativeContentUrl(tileData.gltfUri, content.resolvedUrl);
    glbBuffer = await fetchArrayBuffer(glbUrl, { init: fetchOptions?.init });
  }
  const parsed = glbUrl === undefined
    ? await GltfLoader.parseGlbBuffer(glbBuffer)
    : await GltfLoader.parseGlbBuffer(glbBuffer, glbUrl);
  const batch = buildI3dmBatchInfo(tileData);
  const baked = bakeI3dmModel(parsed, tileData, tileTransform);
  // 绝对位置进模型矩阵（f64 平移旁车）：tileTransform' = tileTransform × T(O)
  const ox = baked.origin[0], oy = baked.origin[1], oz = baked.origin[2];
  const tileTransformWithOrigin = (ox !== 0 || oy !== 0 || oz !== 0)
    ? Matrix4.multiply(tileTransform, Matrix4.fromTranslation(new Cartesian3(ox, oy, oz)), new Matrix4())
    : tileTransform;
  return buildTilePrimitives(
    context, baked.model, tileTransformWithOrigin, null, batch, vertexProcessor ?? null, tile,
    { transSplit: true }
  );
}

/**
 * cmpt：切片（嵌套已由 `parseCmpt` 递归展开）→ 逐内瓦片走同一分派 → 合并产物。
 * `geom` / `vctr`（W1 不解码）与无法识别 magic 的内瓦片 warn 跳过；
 * 各内瓦片自己的批次（base 由全局 registry 各自分配）保留在 `primitiveBatches`。
 */
async function loadCmptContent(
  context: Context,
  buffer: ArrayBuffer,
  content: TileContent,
  tileTransform: Matrix4,
  fetchOptions: { init?: RequestInit } | undefined,
  vertexProcessor: TilesetVertexProcessor | null | undefined,
  tile: TileNode | undefined,
  depth: number
): Promise<BuiltTileContent> {
  const innerTiles: CompositeInnerTile[] = parseCmpt(buffer, 4);
  const primitives: Primitive[] = [];
  const textures: GPUTexture[] = [];
  const primitiveBatches: (TileBatchInfo | null)[] = [];
  const pointBatches: PointCloudBatch[] = [];
  let batch: TileBatchInfo | null = null;
  let hasSnapshots = false;
  const snapshots: Array<{
    count: number;
    sourceVertices?: Float32Array[];
    currentVertices?: Float32Array[];
    baseColors?: Array<[number, number, number, number]>;
  }> = [];

  for (const inner of innerTiles) {
    const innerKind = kindFromInnerMagic(inner.magic);
    if (innerKind === null) {
      console.warn(`TilesetPrimitive: cmpt 内瓦片 "${inner.path}"（magic "${inner.magic}"）本版不支持，已跳过`);
      continue;
    }
    const innerContent: TileContent = {
      uri: `${content.uri}#${inner.path}`,
      // i3dm 外链 glTF 等相对 URI 以整个 cmpt 的 URL 为基准
      resolvedUrl: content.resolvedUrl,
      kind: innerKind,
    };
    const built = await loadTileFromBuffer(
      context, inner.data, innerContent, tileTransform, fetchOptions, vertexProcessor, tile, depth + 1
    );
    primitives.push(...built.primitives);
    textures.push(...built.textures);
    if (built.primitiveBatches) {
      primitiveBatches.push(...built.primitiveBatches);
    } else {
      for (let i = 0; i < built.primitives.length; i++) primitiveBatches.push(built.batch);
    }
    if (built.pointBatches) pointBatches.push(...built.pointBatches);
    if (batch === null && built.batch !== null) batch = built.batch;
    if (built.sourceVertices) hasSnapshots = true;
    snapshots.push({
      count: built.primitives.length,
      sourceVertices: built.sourceVertices,
      currentVertices: built.currentVertices,
      baseColors: built.baseColors,
    });
  }

  const result: BuiltTileContent = { primitives, textures, batch, primitiveBatches };
  if (pointBatches.length > 0) result.pointBatches = pointBatches;
  if (hasSnapshots) {
    const sourceVertices: Float32Array[] = [];
    const currentVertices: Float32Array[] = [];
    const baseColors: Array<[number, number, number, number]> = [];
    for (const snap of snapshots) {
      for (let j = 0; j < snap.count; j++) {
        const src = snap.sourceVertices?.[j] ?? new Float32Array(0);
        sourceVertices.push(src);
        currentVertices.push(snap.currentVertices?.[j] ?? src);
        baseColors.push(snap.baseColors?.[j] ?? [1, 1, 1, 1]);
      }
    }
    result.sourceVertices = sourceVertices;
    result.currentVertices = currentVertices;
    result.baseColors = baseColors;
  }
  return result;
}

// ── pnts 点云记录 ────────────────────────────────────────────────────────────

/**
 * 解码器（`PntsDecoder` / `I3dmDecoder`）的局部坐标字段 `localPositions`：
 * 反量化后、**未加 RTC_CENTER** 的瓦片局部 f32 坐标（无 RTC 时与 `positions` 同一引用）。
 * 绝对 ECEF 量级的 RTC_CENTER 若折进 f32 坐标会以 ~0.5 m 的 ulp 抹平相对细节——优先用
 * 局部坐标、RTC 在 f64 里再加回。
 *
 * `?? positions` / `!== undefined` 兜底旧解码器结果或测试桩（缺字段时 `positions` 已含 RTC）。
 */
function hasLocalPositions(tile: I3dmTile | PntsTile): boolean {
  return tile.localPositions !== undefined;
}

/** 取局部坐标：优先 `localPositions`（不含 RTC_CENTER），缺省退回 `positions`（已含 RTC）。 */
function localPositionsOf(tile: I3dmTile | PntsTile): Float32Array {
  return tile.localPositions ?? tile.positions;
}

/**
 * 解码结果里「可转成瓦片局部绝对坐标（米，f64）」的位置来源：
 * - `localPositions` 存在 → 返回 { data: localPositions, rtc: rtcCenter ?? [0,0,0] }（局部 + RTC 在 f64 相加）；
 * - 缺省（旧解码器 / 字段未落盘）→ 返回 { data: positions, rtc: [0,0,0] }（positions 已含 RTC）。
 */
function tileLocalPositionSource(tile: I3dmTile | PntsTile): {
  data: Float32Array;
  rtcX: number; rtcY: number; rtcZ: number;
} {
  if (hasLocalPositions(tile)) {
    const rtc = tile.rtcCenter;
    return {
      data: localPositionsOf(tile),
      rtcX: rtc ? rtc[0] : 0,
      rtcY: rtc ? rtc[1] : 0,
      rtcZ: rtc ? rtc[2] : 0,
    };
  }
  return { data: tile.positions, rtcX: 0, rtcY: 0, rtcZ: 0 };
}

/**
 * pnts 解码结果 → 点云批次记录（纯函数，不触 GPU）：
 *
 * - 顶点位置（瓦片局部米）优先取解码器的 `localPositions`（未加 RTC_CENTER）并把 `RTC_CENTER`
 *   在 f64 里加回（旧解码器退回已含 RTC 的 `positions`），经 `tileTransform` 映射到归一化
 *   ECEF（全程 f64 JS 计算，f32 矩阵值只作输入）；
 * - 中心优先取瓦片包围球中心 `tile.sphere.center`（与调度层包围体同一点），
 *   无 tile 时取点云质心；位置改为相对中心的**米制**偏移（f32）——中心 + 相机在
 *   GPU 里做 Sterbenz 精确相减，米级小量 f32 不丢精度；
 * - 包围球半径 = max(瓦片包围球半径, 点到中心最大距离)（米；视锥剔除保守）；
 * - 颜色 RGBA8 → u32 打包（`r | g<<8 | b<<16 | a<<24`，与 WGSL `unpack4x8unorm` 互逆）。
 *
 * @throws Error 点数为 0（解码器已挡）
 */
export function buildPointCloudRecords(
  tileData: PntsTile,
  tileTransform: Matrix4,
  tile?: Pick<TileNode, 'sphere' | 'geometricError'>
): PointCloudRecords {
  const count = tileData.pointsLength;
  if (!(count > 0)) throw new Error('TilesetPrimitive: pnts 点数为 0');
  const m = tileTransform.values; // 列主序 f32（旋转列 = 单位旋转 / R，平移列 = 米 / R）
  // localPositions（不含 RTC）+ RTC_CENTER 在 f64 里相加；旧结果退回已含 RTC 的 positions
  const { data: src, rtcX, rtcY, rtcZ } = tileLocalPositionSource(tileData);
  const R = POINT_CLOUD_EARTH_RADIUS;

  // ① 瓦片局部米 → 归一化 ECEF（f64）
  const world = new Float64Array(count * 3);
  let sx = 0, sy = 0, sz = 0;
  for (let i = 0; i < count; i++) {
    const x = src[i * 3] + rtcX;
    const y = src[i * 3 + 1] + rtcY;
    const z = src[i * 3 + 2] + rtcZ;
    const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
    const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
    const wz = m[2] * x + m[6] * y + m[10] * z + m[14];
    world[i * 3] = wx; world[i * 3 + 1] = wy; world[i * 3 + 2] = wz;
    sx += wx; sy += wy; sz += wz;
  }
  const center = tile
    ? { x: tile.sphere.center.x, y: tile.sphere.center.y, z: tile.sphere.center.z }
    : { x: sx / count, y: sy / count, z: sz / count };

  // ② 相对中心米制偏移（f32）+ 实际最大半径
  const positions = new Float32Array(count * 3);
  let maxR2 = 0;
  for (let i = 0; i < count; i++) {
    const dx = (world[i * 3] - center.x) * R;
    const dy = (world[i * 3 + 1] - center.y) * R;
    const dz = (world[i * 3 + 2] - center.z) * R;
    positions[i * 3] = dx;
    positions[i * 3 + 1] = dy;
    positions[i * 3 + 2] = dz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > maxR2) maxR2 = d2;
  }
  const tileRadiusMeters = tile ? tile.sphere.radius * R : 0;
  const radiusMeters = Math.max(Math.sqrt(maxR2), tileRadiusMeters);

  // ③ RGBA8 → u32 打包
  const colors = new Uint32Array(count);
  const c8 = tileData.colors;
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    colors[i] = (c8[o] | (c8[o + 1] << 8) | (c8[o + 2] << 16) | (c8[o + 3] << 24)) >>> 0;
  }
  return { positions, colors, center, radiusMeters };
}

// ── i3dm 实例烘焙 ───────────────────────────────────────────────────────────

/** 由 i3dm 批次信息分配全局 instance id 基址（无 BATCH_ID 且无批次表 → null = tile 级）。 */
function buildI3dmBatchInfo(tileData: I3dmTile): TileBatchInfo | null {
  if (tileData.batchIds === null && tileData.batchTable === null) return null;
  const count = tileData.batchLength ?? tileData.instancesLength;
  if (count <= 0) return null;
  return {
    base: tilesetPickRegistry.allocate(count),
    count,
    table: tileData.batchTable,
  };
}

/** `bakeI3dmModel` 的产物：烘焙后的模型 + 烘焙原点（瓦片局部 Z-up 帧，米；RTC 或实例质心，JS number）。 */
export interface I3dmBakeResult {
  /**
   * 烘焙后的 glTF 模型（`nodeMatrix` 恒单位阵；顶点在 glTF Y-up 模型帧、
   * **相对 `origin`** 的米制偏移——绝对位置由 `tileTransform × T(origin)` 承担）。
   */
  readonly model: ParsedGltfModel;
  /** 烘焙原点 O（瓦片局部 Z-up 帧，米）：`RTC_CENTER` 优先，否则实例位置质心；无实例 = RTC 或 [0,0,0]。 */
  readonly origin: readonly [number, number, number];
}

/**
 * 烘焙原点：RTC_CENTER 优先（I3dmDecoder 的 f32 值，以 JS number 承载）；否则实例位置质心
 * （优先 `localPositions`，与偏移计算同一数据源；f64 累加）。
 */
function resolveI3dmBakeOrigin(tileData: I3dmTile): readonly [number, number, number] {
  const rtc = tileData.rtcCenter;
  if (rtc !== null) return [rtc[0], rtc[1], rtc[2]];
  const count = tileData.instancesLength;
  if (count === 0) return [0, 0, 0];
  const { data: p, rtcX, rtcY, rtcZ } = tileLocalPositionSource(tileData);
  let sx = 0, sy = 0, sz = 0;
  for (let i = 0; i < count; i++) {
    sx += p[i * 3] + rtcX;
    sy += p[i * 3 + 1] + rtcY;
    sz += p[i * 3 + 2] + rtcZ;
  }
  return [sx / count, sy / count, sz / count];
}

/**
 * 把 i3dm 的实例变换烘焙进 glTF 顶点（单条 primitive，不新增管线）：
 *
 * - 烘焙原点 O（见 {@link I3dmBakeResult.origin}）；每实例矩阵
 *   `M_i = yUpFix⁻¹ × (T(pos_i − O)·R_i·S_i) × yUpFix`（推导见文件头）；实例位置 =
 *   `localPositions`（未加 RTC）+ `RTC_CENTER`（f64 相加），无该字段时退回已含 RTC 的 `positions`；
 * - `nodeMatrix' = M_i × nodeMatrix`：顶点 `L·p + t`、法线 `normalize((L⁻¹)ᵀ·n)`、UV 原样；
 *   顶点只存相对 O 的米制小偏移（f32 无损），绝对位置由调用方经 `tileTransform × T(O)` 承担；
 * - 索引按实例偏移（`index + i × vertexCount`）；
 * - 逐顶点 batchIds = 实例 batchId（有 BATCH_ID 取 `batchIds[i]`，否则 = 实例序号）；
 *   无 BATCH_ID 且无批次表时省略（tile 级拾取降级）；
 * - 顶点总数超 `maxVertices` → warn 并截断为前若干**完整实例**。
 *
 * @param maxVertices 烘焙顶点上限（缺省 `I3DM_MAX_BAKED_VERTICES`；测试可传小值）
 */
export function bakeI3dmModel(
  parsed: ParsedGltfModel,
  tileData: I3dmTile,
  tileTransform: Matrix4,
  maxVertices: number = I3DM_MAX_BAKED_VERTICES
): I3dmBakeResult {
  const origin = resolveI3dmBakeOrigin(tileData);
  const instanceCount = tileData.instancesLength;
  if (instanceCount === 0 || parsed.primitives.length === 0) return { model: { primitives: [] }, origin };

  let verticesPerInstance = 0;
  for (const prim of parsed.primitives) verticesPerInstance += Math.floor(prim.vertices.length / 8);
  if (verticesPerInstance === 0) return { model: { primitives: [] }, origin };

  let usedInstances = instanceCount;
  if (instanceCount * verticesPerInstance > maxVertices) {
    usedInstances = Math.max(1, Math.floor(maxVertices / verticesPerInstance));
    console.warn(
      `TilesetPrimitive: i3dm 烘焙顶点数 ${instanceCount} × ${verticesPerInstance} = ` +
        `${instanceCount * verticesPerInstance} 超过上限 ${maxVertices}，` +
        `截断为前 ${usedInstances} 个实例`
    );
  }

  const hasBatch = tileData.batchIds !== null || tileData.batchTable !== null;
  const instanceBatch = new Uint32Array(usedInstances);
  for (let i = 0; i < usedInstances; i++) {
    instanceBatch[i] = tileData.batchIds ? tileData.batchIds[i] : i;
  }

  // 预计算每实例模型帧矩阵 M_i（T·R·S 换到 glTF Y-up 帧；平移相对 O）
  const instanceMatrices: Matrix4[] = new Array(usedInstances);
  for (let i = 0; i < usedInstances; i++) {
    instanceMatrices[i] = buildInstanceModelMatrix(tileData, i, tileTransform, origin);
  }

  const bakedPrimitives: ParsedMeshPrimitive[] = parsed.primitives.map((prim) => {
    const vertexCount = Math.floor(prim.vertices.length / 8);
    const indexCount = prim.indices.length;
    const vertices = new Float32Array(usedInstances * vertexCount * 8);
    const indices = new Uint32Array(usedInstances * indexCount);
    const batchIds = hasBatch ? new Uint32Array(usedInstances * vertexCount) : undefined;
    const nodeMatrix = Matrix4.fromArray(prim.nodeMatrix);
    const src = prim.vertices;

    for (let i = 0; i < usedInstances; i++) {
      const local = Matrix4.multiply(instanceMatrices[i], nodeMatrix, new Matrix4());
      const v = local.values;
      // 线性部分（列主序）：L[col][row] = v[col*4 + row]
      const l00 = v[0], l10 = v[1], l20 = v[2];
      const l01 = v[4], l11 = v[5], l21 = v[6];
      const l02 = v[8], l12 = v[9], l22 = v[10];
      const tx = v[12], ty = v[13], tz = v[14];
      const n = inverseTransposeLinear3(v); // 行主序 9 元；奇异时退回 L 本身
      const n00 = n[0], n01 = n[1], n02 = n[2];
      const n10 = n[3], n11 = n[4], n12 = n[5];
      const n20 = n[6], n21 = n[7], n22 = n[8];
      const batchId = instanceBatch[i];
      const vBase = i * vertexCount * 8;

      for (let k = 0; k < vertexCount; k++) {
        const s = k * 8;
        const px = src[s], py = src[s + 1], pz = src[s + 2];
        const o = vBase + s;
        vertices[o]     = l00 * px + l01 * py + l02 * pz + tx;
        vertices[o + 1] = l10 * px + l11 * py + l12 * pz + ty;
        vertices[o + 2] = l20 * px + l21 * py + l22 * pz + tz;
        // 法线：逆矩阵的转置（非均匀缩放下仍垂直）；归一化；零向量保持 0
        let nx = n00 * src[s + 3] + n01 * src[s + 4] + n02 * src[s + 5];
        let ny = n10 * src[s + 3] + n11 * src[s + 4] + n12 * src[s + 5];
        let nz = n20 * src[s + 3] + n21 * src[s + 4] + n22 * src[s + 5];
        const len = Math.hypot(nx, ny, nz);
        if (len > 1e-12) { nx /= len; ny /= len; nz /= len; }
        vertices[o + 3] = nx;
        vertices[o + 4] = ny;
        vertices[o + 5] = nz;
        // UV 原样
        vertices[o + 6] = src[s + 6];
        vertices[o + 7] = src[s + 7];
        if (batchIds) batchIds[i * vertexCount + k] = batchId;
      }

      const iBase = i * indexCount;
      const vOff = i * vertexCount;
      for (let k = 0; k < indexCount; k++) indices[iBase + k] = prim.indices[k] + vOff;
    }

    return {
      vertices,
      indices,
      material: prim.material,
      nodeMatrix: new Float32Array(IDENTITY_MATRIX16),
      batchIds,
    };
  });

  return { model: { primitives: bakedPrimitives }, origin };
}

/**
 * 每实例在 glTF Y-up 模型帧的变换 `M_i = yUpFix⁻¹ × (T(pos_i − O)·R_i·S_i) × yUpFix`
 * （平移相对烘焙原点 O；见文件头「烘焙原点 O」）。
 * 旋转优先级：四元数（NORMAL_UP/RIGHT）> EAST_NORTH_UP 当地 ENU > 单位；缩放 = SCALE × SCALE_NON_UNIFORM。
 */
function buildInstanceModelMatrix(
  tileData: I3dmTile,
  i: number,
  tileTransform: Matrix4,
  origin: readonly [number, number, number]
): Matrix4 {
  // 局部坐标（优先 localPositions，不含 RTC）+ RTC_CENTER 在 f64 里加回 → 瓦片局部绝对位置
  const { data: pos, rtcX, rtcY, rtcZ } = tileLocalPositionSource(tileData);
  const ax = pos[i * 3] + rtcX;
  const ay = pos[i * 3 + 1] + rtcY;
  const az = pos[i * 3 + 2] + rtcZ;
  // 相对原点的实例平移（f64）
  const px = ax - origin[0];
  const py = ay - origin[1];
  const pz = az - origin[2];

  let rotation: Matrix4;
  if (tileData.rotations) {
    rotation = Matrix4.fromQuaternion({
      x: tileData.rotations[i * 4],
      y: tileData.rotations[i * 4 + 1],
      z: tileData.rotations[i * 4 + 2],
      w: tileData.rotations[i * 4 + 3],
    });
  } else if (tileData.eastNorthUp) {
    // ENU 朝向要用绝对实例位置（tile 局部帧）
    rotation = eastNorthUpInTileFrame(ax, ay, az, tileTransform);
  } else {
    rotation = Matrix4.identity();
  }

  const uniform = tileData.scales ? tileData.scales[i] : 1;
  const nonUniform = tileData.scalesNonUniform;
  const sx = nonUniform ? nonUniform[i * 3] * uniform : uniform;
  const sy = nonUniform ? nonUniform[i * 3 + 1] * uniform : uniform;
  const sz = nonUniform ? nonUniform[i * 3 + 2] * uniform : uniform;
  const scale = Matrix4.fromScale(new Cartesian3(sx, sy, sz));
  const translation = Matrix4.fromTranslation(new Cartesian3(px, py, pz));

  // tile 局部 Z-up 帧：local = T · R · S
  const local = Matrix4.multiply(
    Matrix4.multiply(translation, rotation, new Matrix4()),
    scale,
    new Matrix4()
  );
  // 换到 glTF Y-up 模型帧：yUpFix⁻¹ · local · yUpFix
  return Matrix4.multiply(
    Matrix4.multiply(YUP_UNFIX, local, new Matrix4()),
    YUP_FIX,
    new Matrix4()
  );
}

/**
 * 实例位置处的 WGS84 当地 ENU 基，表示在瓦片局部帧（Z-up）下的旋转矩阵（列 = 东/北/天）。
 * tileTransform 的 3×3 列 = M/R（M 为瓦片局部 → ECEF 的正交旋转基），归一化后即 M 的列；
 * 换算：`R_local = Mᵀ · R_enu`。
 */
function eastNorthUpInTileFrame(px: number, py: number, pz: number, tileTransform: Matrix4): Matrix4 {
  const m = tileTransform.values;
  const R = POINT_CLOUD_EARTH_RADIUS;
  // 实例位置（瓦片局部米）→ 米制 ECEF
  const ex = (m[0] * px + m[4] * py + m[8] * pz + m[12]) * R;
  const ey = (m[1] * px + m[5] * py + m[9] * pz + m[13]) * R;
  const ez = (m[2] * px + m[6] * py + m[10] * pz + m[14]) * R;
  const carto = Cartographic.fromCartesian(new Cartesian3(ex, ey, ez));
  const lon = carto.longitude;
  const lat = carto.latitude;
  const sinLon = Math.sin(lon), cosLon = Math.cos(lon);
  const sinLat = Math.sin(lat), cosLat = Math.cos(lat);
  // ECEF 下东 / 北 / 天单位向量
  const east = [-sinLon, cosLon, 0];
  const north = [-sinLat * cosLon, -sinLat * sinLon, cosLat];
  const up = [cosLat * cosLon, cosLat * sinLon, sinLat];
  // 瓦片局部帧三轴在 ECEF 下的单位向量（tileTransform 列归一化）
  const norm = (x: number, y: number, z: number): [number, number, number] => {
    const len = Math.hypot(x, y, z) || 1;
    return [x / len, y / len, z / len];
  };
  const c0 = norm(m[0], m[1], m[2]);
  const c1 = norm(m[4], m[5], m[6]);
  const c2 = norm(m[8], m[9], m[10]);
  const dot = (a: readonly number[], b: readonly number[]): number =>
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  const out = Matrix4.identity();
  const v = out.values;
  // 列 0 = 东在瓦片局部帧的表示（Mᵀ·east）；列 1 = 北；列 2 = 天
  v[0] = dot(c0, east);  v[1] = dot(c1, east);  v[2]  = dot(c2, east);  v[3]  = 0;
  v[4] = dot(c0, north); v[5] = dot(c1, north); v[6]  = dot(c2, north); v[7]  = 0;
  v[8] = dot(c0, up);    v[9] = dot(c1, up);    v[10] = dot(c2, up);    v[11] = 0;
  out.setExactTranslation(null);
  return out;
}

/**
 * 3×3 线性部分（列主序 4×4 的左上）的逆矩阵转置，行主序 9 元 `[r00,r01,r02, r10,…]`。
 * 奇异（det ≈ 0，零缩放）时退回 L 本身（行主序），调用方仍会归一化法线。
 */
function inverseTransposeLinear3(colMajor: Float32Array): Float32Array {
  // L 行主序：a b c / d e f / g h i
  const a = colMajor[0], d = colMajor[1], g = colMajor[2];
  const b = colMajor[4], e = colMajor[5], h = colMajor[6];
  const c = colMajor[8], f = colMajor[9], i = colMajor[10];
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-18) {
    return new Float32Array([a, b, c, d, e, f, g, h, i]);
  }
  const inv = 1 / det;
  // (L⁻¹)ᵀ 行主序
  return new Float32Array([
    (e * i - f * h) * inv, (f * g - d * i) * inv, (d * h - e * g) * inv,
    (c * h - b * i) * inv, (a * i - c * g) * inv, (b * g - a * h) * inv,
    (b * f - c * e) * inv, (c * d - a * f) * inv, (a * e - b * d) * inv,
  ]);
}

// ── b3dm 批次 / Primitive 组装 ───────────────────────────────────────────────

/**
 * 解析 b3dm 的批次元数据：BATCH_LENGTH + batchTable 展开；无批次表或
 * BATCH_LENGTH 缺失时仍返回 base（instance id 空间占位）供注册 tile 级
 * 降级。base 由全局 `tilesetPickRegistry.allocate` 分配（跨瓦片唯一）。
 */
function parseTileBatchInfo(buffer: ArrayBuffer): TileBatchInfo {
  let batchLength = 0;
  try {
    const featureTable = parseFeatureTableJson(buffer);
    batchLength = Number(featureTable.BATCH_LENGTH ?? 0) || 0;
  } catch (error) {
    console.error('TilesetPrimitive: b3dm feature table parse failed', error);
  }
  const table = batchLength > 0 ? parseBatchTable(buffer, batchLength) : null;
  return { base: tilesetPickRegistry.allocate(batchLength), count: batchLength, table };
}

/**
 * `buildTilePrimitives` 的可选装配参数。
 * - `transSplit`：图元开 `Primitive.transSplit`（矩阵 RTC：模型矩阵平移列按 f64
 *   `exactTranslation` 拆 hi/lo 进 UBO，shader 走加密相机相对裁剪路径）。i3dm 烘焙后
 *   顶点是小量级相对坐标，必须靠它把绝对位置以 f64 精度送进 GPU；b3dm / glb 不传
 *   （保持旧路径逐位不变）。
 */
export interface TilesetBuildOptions {
  transSplit?: boolean;
}

/**
 * 把解析好的 glTF 组装成 Primitive[]（不注册场景——注册/显隐/销毁
 * 由 Tileset3D 渲染集状态机统一管理）。
 */
export async function buildTilePrimitives(
  context: Context,
  parsed: ParsedGltfModel,
  tileTransform: Matrix4,
  rtc: RtcCenter | null,
  batch: TileBatchInfo | null = null,
  vertexProcessor: TilesetVertexProcessor | null = null,
  tile?: TileNode,
  buildOptions?: TilesetBuildOptions
): Promise<BuiltTileContent> {
  const yUpFix = Matrix4.fromRotationX(Math.PI / 2);

  const primitives: Primitive[] = [];
  const textures: GPUTexture[] = [];
  const sourceVertices: Float32Array[] = [];
  const currentVertices: Float32Array[] = [];
  const baseColors: Array<[number, number, number, number]> = [];

  for (const meshPrim of parsed.primitives) {
    const mat  = meshPrim.material;
    const rgba = mat.baseColorFactor;
    const worldMatrix = computeWorldMatrix(tileTransform, yUpFix, rtc, meshPrim);

    // 备份原始交错顶点与材质基础色（供运行时压平 / 恢复与单体高亮撤销）
    const source = new Float32Array(meshPrim.vertices);
    sourceVertices.push(source);
    baseColors.push([rgba[0], rgba[1], rgba[2], rgba[3]]);

    let vertsForGpu: Float32Array = meshPrim.vertices;
    if (vertexProcessor) {
      const processed = applyVertexProcessorToInterleaved(
        source,
        vertexProcessor,
        worldMatrix,
        tile
      );
      if (processed !== null) {
        vertsForGpu = processed;
      }
    }
    currentVertices.push(vertsForGpu === meshPrim.vertices ? source : vertsForGpu);

    const translucent = mat.alphaMode === 'BLEND' || rgba[3] < 1.0;
    const primitive = new Primitive(context, {
      vertices:    vertsForGpu,
      indices:     meshPrim.indices,
      color:       new Color(rgba[0], rgba[1], rgba[2], rgba[3]),
      translucent,
      alpha:       rgba[3],
      // i3dm 烘焙坐标是小量级相对坐标：绝对位置走矩阵 RTC（f64 平移旁车 hi/lo 拆分）
      ...(buildOptions?.transSplit ? { transSplit: true } : {}),
      // 3D Tiles 批次挑拣：_BATCHID → 全局 instance id（base + id + 1）
      instanceIds:
        batch && meshPrim.batchIds
          ? buildTileInstanceIds(meshPrim.batchIds, batch.base)
          : undefined,
    });

    primitive.modelMatrix = worldMatrix;

    // 纹理：PNG/JPEG（ImageBitmap 直传）或 KHR_texture_basisu（KTX2 转码）
    const texture = await uploadBaseColorTexture(context, primitive, mat);
    if (texture) textures.push(texture);

    primitives.push(primitive);
  }
  return {
    primitives,
    textures,
    batch,
    primitiveBatches: primitives.map(() => batch),
    sourceVertices,
    currentVertices,
    baseColors,
  };
}

/**
 * world = tileTransform × yUpFix × rtcTranslate × nodeMatrix。
 * nodeMatrix 为 Float32Array 列主序，fromArray 拷贝后参与乘法。
 */
function computeWorldMatrix(
  tileTransform: Matrix4,
  yUpFix: Matrix4,
  rtc: RtcCenter | null,
  meshPrim: ParsedMeshPrimitive
): Matrix4 {
  let local = Matrix4.fromArray(meshPrim.nodeMatrix);
  if (rtc) {
    local = Matrix4.multiply(
      Matrix4.fromTranslation(new Cartesian3(rtc.x, rtc.y, rtc.z)),
      local,
      new Matrix4()
    );
  }
  const withUpFix = Matrix4.multiply(yUpFix, local, new Matrix4());
  return Matrix4.multiply(tileTransform, withUpFix, new Matrix4());
}

/** 上传基础色纹理；无纹理返回 null。KTX2 需先 Ktx2Decoder.initialize()。 */
async function uploadBaseColorTexture(
  context: Context,
  primitive: Primitive,
  material: ParsedMeshPrimitive['material']
): Promise<GPUTexture | null> {
  if (material.baseColorTexture) {
    const bitmap = material.baseColorTexture;
    const texture = context.device.createTexture({
      label:  'Tileset3D.BaseColorTex',
      size:   { width: bitmap.width, height: bitmap.height },
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST        |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    context.device.queue.copyExternalImageToTexture(
      { source: bitmap, flipY: false },
      { texture },
      { width: bitmap.width, height: bitmap.height }
    );
    primitive.setTexture(texture);
    return texture;
  }

  if (material.baseColorKtx2) {
    const decoder = Ktx2Decoder.instance;
    if (!decoder) {
      throw new Error('Tileset3D: KTX2 纹理需要先 Ktx2Decoder.initialize()（该 tile 计入 failed）');
    }
    const decoded = await decoder.decodeToGpuTexture(context.device, material.baseColorKtx2);
    primitive.setTexture(decoded.texture);
    return decoded.texture;
  }

  return null;
}
