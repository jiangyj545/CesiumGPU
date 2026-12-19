/**
 * GltfLoader – Parses GLTF 2.0 and GLB 2.0 files.
 *
 * Supports:
 *  - GLB binary container (magic 0x46546C67)
 *  - GLTF JSON with external / data-URI buffers
 *  - All GLTF 2.0 accessor component types (BYTE, UBYTE, SHORT, USHORT, UINT, FLOAT)
 *  - Interleaved and non-interleaved buffer views
 *  - Node hierarchy (TRS and matrix transforms)
 *  - PBR metallic-roughness materials (factors + base-colour / metallic-roughness /
 *    normal / occlusion / emissive textures, alphaMode MASK + alphaCutoff, doubleSided)
 *  - Textures: embedded in GLB buffer views, external URLs, or data URIs
 *  - KTX2 textures via KHR_texture_basisu (bytes kept for GPU-side Ktx2Decoder)
 *  - Primitive modes: TRIANGLES (4, default); TRIANGLE_STRIP (5) / TRIANGLE_FAN (6) are
 *    converted to a triangle-list index buffer; other modes are skipped with a warning
 *  - Sparse accessors (base bufferView optional → zero-filled, overridden by sparse values)
 *  - EXT_meshopt_compression buffer views (decoded through BufferViewReader / meshoptimizer)
 *  - KHR_draco_mesh_compression primitives (decoded through DracoDecoder; lazy wasm init)
 *  - KHR_mesh_quantization (integer POSITION/TEXCOORD/NORMAL accessors are read as floats)
 *  - TANGENT attribute passthrough; missing tangents generated from UVs when a
 *    normal map is present (src/math/TangentSpace.ts)
 *  - KHR_materials_unlit（W3 · R3）：`extensions.KHR_materials_unlit` 存在 → `ParsedMaterial.unlit = true`
 *    （Model 走既有 unlit 管线原样输出基色，零着色器改动）
 *  - Node TRS animations（W3 · R4）：`ParsedGltfModel.nodes` / `animations` 保留节点层级与
 *    translation / rotation / scale 通道（LINEAR / STEP / CUBICSPLINE，时间读数复用 async accessor
 *    读取）；`ParsedMeshPrimitive.nodeIndex` 指向所属节点。`nodeMatrix` 仍是初始世界矩阵——无动画
 *    glb 的顶点 / 索引 / nodeMatrix 输出逐字节不变。weights（形变）通道由 GltfAnimation 忽略。
 *  - extensionsRequired gate: unknown required extensions hard-fail with names
 */

import { isKtx2 } from './Ktx2Decoder';
import { readBufferView } from './BufferViewReader';
import { DracoDecoder } from './DracoDecoder';
import type { DecodedDracoPrimitive } from './DracoDecoder';
import { generateTangents } from '../math/TangentSpace';
import { multiplyMat4, trsToMatrix } from './GltfAnimation';

// ── GLTF JSON type definitions ────────────────────────────────────────────────

interface GltfJson {
  asset: { version: string };
  scene?: number;
  scenes?: Array<{ nodes?: number[] }>;
  nodes?: GltfNode[];
  meshes?: GltfMesh[];
  materials?: GltfMaterial[];
  textures?: GltfTexture[];
  images?: GltfImage[];
  samplers?: GltfSampler[];
  accessors?: GltfAccessor[];
  bufferViews?: GltfBufferView[];
  buffers?: GltfBuffer[];
  animations?: GltfAnimation[];
  extensionsUsed?: string[];
  extensionsRequired?: string[];
}

/** glTF 关键帧动画（W3 · R4；只解析节点 TRS 通道）。 */
interface GltfAnimation {
  name?: string;
  channels?: Array<{
    sampler?: number;
    target?: { node?: number; path?: string };
  }>;
  samplers?: Array<{
    input?: number;
    output?: number;
    interpolation?: string; // 'LINEAR'（缺省）| 'STEP' | 'CUBICSPLINE'
  }>;
}

interface GltfNode {
  name?: string;
  mesh?: number;
  children?: number[];
  /** Column-major 4×4 matrix overrides TRS when present. */
  matrix?: number[];
  translation?: [number, number, number];
  rotation?: [number, number, number, number]; // quaternion [x,y,z,w]
  scale?: [number, number, number];
}

interface GltfMesh {
  name?: string;
  primitives: GltfPrimitive[];
}

interface GltfPrimitive {
  attributes: {
    POSITION?: number;
    NORMAL?: number;
    TANGENT?: number;
    TEXCOORD_0?: number;
    [key: string]: number | undefined;
  };
  indices?: number;
  material?: number;
  /** 4 = TRIANGLES (default), 5 = TRIANGLE_STRIP, 6 = TRIANGLE_FAN */
  mode?: number;
  extensions?: {
    KHR_draco_mesh_compression?: GltfDracoExtension;
  };
}

/** KHR_draco_mesh_compression：压缩载荷所在 bufferView + 语义→Draco unique_id 映射。 */
interface GltfDracoExtension {
  bufferView: number;
  attributes?: Record<string, number>;
}

interface GltfTextureInfo {
  index: number;
  /** 默认 0；≠0 的写 W1 不支持（warn 一次并忽略该贴图）。 */
  texCoord?: number;
}

interface GltfNormalTextureInfo extends GltfTextureInfo {
  /** 法线强度缩放（缺省 1）。 */
  scale?: number;
}

interface GltfOcclusionTextureInfo extends GltfTextureInfo {
  /** 遮蔽强度（缺省 1）。 */
  strength?: number;
}

interface GltfMaterial {
  name?: string;
  pbrMetallicRoughness?: {
    baseColorFactor?: [number, number, number, number];
    baseColorTexture?: GltfTextureInfo;
    metallicFactor?: number;
    roughnessFactor?: number;
    metallicRoughnessTexture?: GltfTextureInfo;
  };
  normalTexture?: GltfNormalTextureInfo;
  occlusionTexture?: GltfOcclusionTextureInfo;
  emissiveTexture?: GltfTextureInfo;
  emissiveFactor?: [number, number, number];
  alphaMode?: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff?: number;
  doubleSided?: boolean;
  /** 材质扩展（W3 · R3）：只认 `KHR_materials_unlit`（存在即 unlit；其它 KHR_materials_* 仍 W4）。 */
  extensions?: {
    KHR_materials_unlit?: object;
    [key: string]: unknown;
  };
}

interface GltfTexture {
  source?: number;
  sampler?: number;
  /** KHR_texture_basisu：压缩贴图的 source 写在扩展里（可能省略顶层 source）。 */
  extensions?: { KHR_texture_basisu?: { source?: number } };
}

interface GltfImage {
  uri?: string;
  mimeType?: string;
  bufferView?: number;
}

interface GltfSampler {
  magFilter?: number;
  minFilter?: number;
  wrapS?: number;
  wrapT?: number;
}

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number; // 5120=BYTE,5121=UBYTE,5122=SHORT,5123=USHORT,5125=UINT,5126=FLOAT
  count: number;
  type: string; // 'SCALAR'|'VEC2'|'VEC3'|'VEC4'|'MAT2'|'MAT3'|'MAT4'
  min?: number[];
  max?: number[];
  normalized?: boolean;
  /** 稀疏覆盖：只存少数改动的元素（基底 bufferView 可缺省 = 零填充）。 */
  sparse?: GltfSparseAccessor;
}

/** glTF sparse accessor：indices 指向被覆盖元素下标，values 指向这些元素的新值。 */
interface GltfSparseAccessor {
  count: number;
  indices: {
    bufferView: number;
    byteOffset?: number;
    componentType: number;
  };
  values: {
    bufferView: number;
    byteOffset?: number;
  };
}

/** 解析并校验后的 sparse accessor 载荷（float / index 读取器共用）。 */
interface SparsePayload {
  /** 被覆盖元素的下标（长度 = sparse.count，已校验 < accessor.count）。 */
  indices: Uint32Array;
  /** values bufferView 的字节（未压缩时为源 buffer 的子视图）。 */
  values: Uint8Array;
  /** values 起始偏移（相对 values 字节起点）。 */
  valuesOffset: number;
}

interface GltfBufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
  target?: number;
}

interface GltfBuffer {
  byteLength: number;
  uri?: string;
}

// ── Public result types ───────────────────────────────────────────────────────

/** Material properties parsed from a GLTF material definition. */
export interface ParsedMaterial {
  /** RGBA base colour factor [0–1]. */
  baseColorFactor: [number, number, number, number];
  /** Optional decoded image for the base-colour texture. */
  baseColorTexture?: ImageBitmap;
  /**
   * KHR_texture_basisu：KTX2 原始字节。解码需要 GPUDevice，加载器无法完成，
   * 由渲染侧（Model）经 Ktx2Decoder.decodeToGpuTexture 产出压缩 GPUTexture。
   */
  baseColorKtx2?: ArrayBuffer;
  /** glTF 规范缺省：metallic = 1（不是 0）。 */
  metallicFactor: number;
  /** glTF 规范缺省：roughness = 1（不是 0.5）。 */
  roughnessFactor: number;
  /** metallicRoughness 贴图（glTF ORM 约定：B = metallic、G = roughness）。 */
  metallicRoughnessTexture?: ImageBitmap;
  metallicRoughnessKtx2?: ArrayBuffer;
  /** 切线空间法线贴图。 */
  normalTexture?: ImageBitmap;
  normalKtx2?: ArrayBuffer;
  /** normalTexture.scale，缺省 1。 */
  normalScale: number;
  /** 环境光遮蔽贴图（glTF 约定：R 通道）。 */
  occlusionTexture?: ImageBitmap;
  occlusionKtx2?: ArrayBuffer;
  /** occlusionTexture.strength，缺省 1。 */
  occlusionStrength: number;
  /** 自发光贴图（sRGB 编码）。 */
  emissiveTexture?: ImageBitmap;
  emissiveKtx2?: ArrayBuffer;
  /** 自发光线性系数 [r,g,b]，缺省 [0,0,0]（0..1，>1 截断：emissive RT 为 rgba8unorm、经 linearToSrgb 编码）。 */
  emissiveFactor: [number, number, number];
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  /** alphaMode === 'MASK' 时的裁切阈值，glTF 缺省 0.5。 */
  alphaCutoff: number;
  doubleSided: boolean;
  /**
   * KHR_materials_unlit（W3 · R3）：true = 材质声明了 `extensions.KHR_materials_unlit`。
   * Model 据此跳过 PBR 输入、改走既有 `PrimitiveOptions.unlit`（fs_unlit 原样输出基色），
   * legacy / pbr 两种 shadingModel 下都生效；缺省 false（旧 glb 行为不变）。
   */
  unlit: boolean;
}

/** One GPU-ready mesh primitive (vertices interleaved, uint32 indices). */
export interface ParsedMeshPrimitive {
  /** Interleaved vertex buffer: [position(3), normal(3), uv(2)] per vertex = 8 floats = 32 bytes. */
  vertices: Float32Array;
  /** Uint32 index buffer. */
  indices: Uint32Array;
  material: ParsedMaterial;
  /** Column-major 4×4 world-space transform for this primitive within the GLTF model. */
  nodeMatrix: Float32Array;
  /**
   * Per-vertex `_BATCHID` (3D Tiles b3dm), aligned with `vertices`
   * (remapped through the flat-normal unweld when it runs). Absent when the
   * mesh carries no batch attribute.
   */
  batchIds?: Uint32Array;
  /**
   * Per-vertex tangent [tx, ty, tz, w] (4 floats), aligned with `vertices`.
   * Present when the mesh declares a TANGENT attribute, or was generated
   * (`src/math/TangentSpace.ts`) because the material has a normal texture and
   * the primitive has TEXCOORD_0. Absent otherwise (no normal map).
   */
  tangents?: Float32Array;
  /**
   * 所属 glTF 节点的下标（W3 · R4；`ParsedGltfModel.nodes[nodeIndex]`）。节点动画播放时
   * `Model` 用当前节点世界矩阵重算本图元的 `modelMatrix`；`nodeMatrix` 仍保持加载时的初始
   * 世界矩阵（无动画 glb 输出逐字节不变）。b3dm / i3dm 等离开场景图单独构造的图元可缺省。
   */
  nodeIndex?: number;
}

/** glTF 节点层级（W3 · R4）：按 JSON 原序保存 TRS / matrix / children / mesh。 */
export interface ParsedGltfNode {
  /** 在 `json.nodes` 中的下标。 */
  index: number;
  /** `node.name`（可缺省）。 */
  name?: string;
  /** 子节点下标（`node.children`；缺省空数组）。 */
  children: number[];
  /** 静态平移（缺省 `[0, 0, 0]`）。 */
  translation: [number, number, number];
  /** 静态旋转四元数 `[x, y, z, w]`（缺省 `[0, 0, 0, 1]`）。 */
  rotation: [number, number, number, number];
  /** 静态缩放（缺省 `[1, 1, 1]`）。 */
  scale: [number, number, number];
  /** 列主序 4×4 局部矩阵（节点声明 `matrix` 时覆盖 TRS；无则 undefined）。 */
  matrix?: Float32Array;
  /** `node.mesh` 下标（可缺省）。 */
  mesh?: number;
}

/** 动画通道目标路径（W3 · R4；`weights` 形变通道解析后由 GltfAnimation 忽略并 warn 一次）。 */
export type GltfAnimationPath = 'translation' | 'rotation' | 'scale' | 'weights';

/** 关键帧插值方式（glTF 缺省 LINEAR）。 */
export type GltfAnimationInterpolation = 'LINEAR' | 'STEP' | 'CUBICSPLINE';

/** 单个动画通道：把 sampler 的结果写进 node 的 path 属性。 */
export interface ParsedGltfAnimationChannel {
  /** 目标节点下标（`json.nodes` 下标）。 */
  node: number;
  /** 目标属性路径（`weights` 保留给求值端 warn 并忽略）。 */
  path: GltfAnimationPath;
  /** `animation.samplers` 下标。 */
  sampler: number;
}

/**
 * 动画采样器：input = 关键帧时间（SCALAR float，秒）；output = 值数组。
 *  - LINEAR / STEP：每关键帧 `valueSize` 个分量（translation/scale = 3，rotation = 4）；
 *  - CUBICSPLINE：每关键帧 `3 × valueSize` 个分量，布局 `[inTangent, value, outTangent]`
 *    （同时存在于 `output` 数组内，按 glTF 规范顺序）。
 */
export interface ParsedGltfAnimationSampler {
  /** 关键帧时间（秒，SCALAR float）。 */
  input: Float32Array;
  /** 关键帧值（分量按插值方式排布，见接口说明）。 */
  output: Float32Array;
  /** 插值方式（非法值解析时 warn 并回退 LINEAR）。 */
  interpolation: GltfAnimationInterpolation;
}

/** 一条 glTF 动画（name / channels / samplers；duration 由 GltfAnimation.animationDuration 计算）。 */
export interface ParsedGltfAnimation {
  /** `animation.name`（可缺省）。 */
  name?: string;
  /** 通道列表（TRS 通道 + `weights` 保留项）。 */
  channels: ParsedGltfAnimationChannel[];
  /** 采样器列表（通道的 `sampler` 下标指向它）。 */
  samplers: ParsedGltfAnimationSampler[];
}

/** The full result of parsing a GLTF/GLB file. */
export interface ParsedGltfModel {
  primitives: ParsedMeshPrimitive[];
  /**
   * Model-space axis-aligned bounds (glTF units), accumulated from every
   * mesh primitive's POSITION accessor min/max transformed by its node world
   * matrix. Absent when no accessor declares min/max.
   */
  bounds?: { min: number[]; max: number[] };
  /**
   * glTF 节点表（W3 · R4；`json.nodes` 原序）。仅在 glb 声明了节点时给出；无动画模型
   * Model 不读取本字段（走原静态 `nodeMatrix` 路径，零开销）。
   */
  nodes?: ParsedGltfNode[];
  /**
   * 解析后的动画表（W3 · R4）。只在 `json.animations` 非空时给出；没有动画的 glb 不出现
   * 本字段（输出结构与旧版一致）。
   */
  animations?: ParsedGltfAnimation[];
}

// ── Component-type constants ──────────────────────────────────────────────────

const COMPONENT_TYPE_SIZE: Record<number, number> = {
  5120: 1, // BYTE
  5121: 1, // UNSIGNED_BYTE
  5122: 2, // SHORT
  5123: 2, // UNSIGNED_SHORT
  5125: 4, // UNSIGNED_INT
  5126: 4, // FLOAT
};

const ACCESSOR_TYPE_COUNT: Record<string, number> = {
  SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4,
  MAT2: 4, MAT3: 9, MAT4: 16,
};

/**
 * 已支持（可解码）的 glTF 扩展白名单（extensionsRequired 门禁依据）。
 *  - KHR_texture_basisu：KTX2 贴图字节交给 GPU 侧 Ktx2Decoder；
 *  - KHR_draco_mesh_compression：Draco 压缩图元（DracoDecoder）；
 *  - EXT_meshopt_compression：meshopt 压缩 bufferView（BufferViewReader）；
 *  - KHR_mesh_quantization：整数/量化属性按浮点读取；
 *  - KHR_materials_unlit（W3 · R3）：材质扩展标记 → `ParsedMaterial.unlit`（Model 走 unlit 管线）。
 * required 里有白名单之外的扩展 → 抛错列名；仅 used → console.warn 降级。
 */
const SUPPORTED_EXTENSIONS = [
  'KHR_texture_basisu',
  'KHR_draco_mesh_compression',
  'EXT_meshopt_compression',
  'KHR_mesh_quantization',
  'KHR_materials_unlit',
];

// ── GltfLoader ────────────────────────────────────────────────────────────────

/**
 * GltfLoader – Utility class for parsing GLTF 2.0 and GLB 2.0 files.
 */
export class GltfLoader {
  /**
   * Fetch and parse a GLTF or GLB file from the given URL.
   *
   * @param url - Absolute or relative URL pointing to a `.gltf` or `.glb` file.
   * @returns Parsed model data ready to be converted to GPU primitives.
   */
  static async load(url: string): Promise<ParsedGltfModel> {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`GltfLoader: failed to fetch "${url}" (${response.status} ${response.statusText})`);
    }

    const buffer = await response.arrayBuffer();
    const baseUrl = new URL(url, (typeof document !== 'undefined' && document.baseURI) || 'http://localhost/').href;
    return GltfLoader._parseGltfBuffer(buffer, baseUrl);
  }

  /**
   * 从 ArrayBuffer 解析 GLB 或 glTF JSON（供 b3dm / i3dm 剥壳、3D Tiles 1.1 直 content 等
   * 无「文件 URL」场景复用）。
   *
   * @param buffer GLB 二进制或 UTF-8 编码的 glTF JSON 字节
   * @param baseUrl 解析外部 buffer / image 相对 uri 的绝对基准 URL（如瓦片 content URL 或
   *                `.gltf` 的最终 URL；i3dm 外链 .gltf、3D Tiles 1.1 .gltf content 必须传入，
   *                否则相对 uri 会按页面 URL 解析而 404）。缺省用 `document.baseURI`
   *                （无 document 时为 `http://localhost/`）——与旧行为逐字节一致。
   */
  static async parseGlbBuffer(buffer: ArrayBuffer, baseUrl?: string): Promise<ParsedGltfModel> {
    const resolvedBase = baseUrl ?? ((typeof document !== 'undefined' && document.baseURI) || 'http://localhost/');
    return GltfLoader._parseGltfBuffer(buffer, resolvedBase);
  }

  /** GLB/.gltf 共用解析管线：JSON 解出 → 扩展门禁 → buffer → image → 场景图。 */
  private static async _parseGltfBuffer(buffer: ArrayBuffer, baseUrl: string): Promise<ParsedGltfModel> {
    // Detect GLB by checking the magic number 0x46546C67 ('glTF' in little-endian)
    const magic = new DataView(buffer).getUint32(0, true);
    const isGlb  = magic === 0x46546C67;

    let json: GltfJson;
    let embeddedBinary: ArrayBuffer | null = null;

    if (isGlb) {
      ({ json, embeddedBinary } = GltfLoader._parseGlbHeader(buffer));
    } else {
      json = JSON.parse(new TextDecoder().decode(buffer)) as GltfJson;
    }

    // extensionsRequired 门禁：未知 required 直接拒绝（未知 used 仅 warn）
    GltfLoader._checkExtensions(json);

    // Resolve all buffers (embedded or external)
    const buffers = await GltfLoader._resolveBuffers(json, baseUrl, embeddedBinary);

    // Load all images referenced by materials（KTX2 字节单独收集，交给 GPU 侧解码）
    const { images, ktx2Sources } = await GltfLoader._resolveImages(json, buffers, baseUrl);

    // Walk the scene graph and collect mesh primitives
    return GltfLoader._buildModel(json, buffers, images, ktx2Sources);
  }

  /**
   * extensionsUsed / extensionsRequired 门禁。
   * required 里有白名单之外的扩展 → 抛错并列出全名；
   * used 里有白名单之外的扩展 → console.warn 降级（尽力解析）。
   */
  private static _checkExtensions(json: GltfJson): void {
    const required = json.extensionsRequired ?? [];
    const unsupportedRequired = required.filter((ext) => !SUPPORTED_EXTENSIONS.includes(ext));
    if (unsupportedRequired.length > 0) {
      throw new Error(`GltfLoader: Unsupported glTF extensions: ${unsupportedRequired.join(', ')}`);
    }
    for (const ext of (json.extensionsUsed ?? [])) {
      if (!SUPPORTED_EXTENSIONS.includes(ext)) {
        console.warn(`GltfLoader: glTF uses unsupported extension "${ext}" – ignoring (degraded)`);
      }
    }
  }

  // ── GLB parsing ─────────────────────────────────────────────────────────────

  private static _parseGlbHeader(
    buffer: ArrayBuffer
  ): { json: GltfJson; embeddedBinary: ArrayBuffer | null } {
    const view   = new DataView(buffer);
    // GLB header: magic(4) + version(4) + length(4) = 12 bytes
    let offset   = 12;
    let json: GltfJson | null = null;
    let embeddedBinary: ArrayBuffer | null = null;

    while (offset < buffer.byteLength) {
      const chunkLength = view.getUint32(offset,     true);
      const chunkType   = view.getUint32(offset + 4, true);
      offset += 8;

      if (chunkType === 0x4E4F534A /* JSON */) {
        const jsonText = new TextDecoder().decode(new Uint8Array(buffer, offset, chunkLength));
        json = JSON.parse(jsonText) as GltfJson;
      } else if (chunkType === 0x004E4942 /* BIN\0 */) {
        embeddedBinary = buffer.slice(offset, offset + chunkLength);
      }

      offset += chunkLength;
    }

    if (!json) throw new Error('GltfLoader: GLB file contains no JSON chunk');
    return { json, embeddedBinary };
  }

  // ── Buffer resolution ────────────────────────────────────────────────────────

  private static async _resolveBuffers(
    json: GltfJson,
    baseUrl: string,
    embeddedBinary: ArrayBuffer | null
  ): Promise<ArrayBuffer[]> {
    const result: ArrayBuffer[] = [];
    if (!json.buffers) return result;

    for (let i = 0; i < json.buffers.length; i++) {
      const buf = json.buffers[i];
      if (i === 0 && embeddedBinary !== null) {
        // First buffer of a GLB is always the embedded binary chunk
        result.push(embeddedBinary);
      } else if (buf.uri) {
        result.push(await GltfLoader._loadUri(buf.uri, baseUrl));
      } else {
        // No URI and no embedded data – should not happen in valid GLTF
        result.push(new ArrayBuffer(buf.byteLength));
      }
    }

    return result;
  }

  private static async _loadUri(uri: string, baseUrl: string): Promise<ArrayBuffer> {
    if (uri.startsWith('data:')) {
      // Data URI: data:[mediatype];base64,<data>
      const commaIdx = uri.indexOf(',');
      const base64   = uri.slice(commaIdx + 1);
      const binary   = atob(base64);
      const bytes    = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return bytes.buffer;
    }
    // Relative or absolute URL
    const resolvedUrl = new URL(uri, baseUrl).href;
    const res = await fetch(resolvedUrl);
    if (!res.ok) throw new Error(`GltfLoader: failed to fetch buffer "${resolvedUrl}"`);
    return res.arrayBuffer();
  }

  // ── Image resolution ─────────────────────────────────────────────────────────

  private static async _resolveImages(
    json: GltfJson,
    buffers: ArrayBuffer[],
    baseUrl: string
  ): Promise<{ images: (ImageBitmap | null)[]; ktx2Sources: Map<number, ArrayBuffer> }> {
    const ktx2Sources = new Map<number, ArrayBuffer>();
    if (!json.images) return { images: [], ktx2Sources };

    const promises = json.images.map(async (img, imageIndex): Promise<ImageBitmap | null> => {
      try {
        if (img.bufferView !== undefined) {
          // Image embedded in a bufferView (typical in GLB)
          const bv = json.bufferViews?.[img.bufferView];
          if (!bv) {
            throw new Error(`GltfLoader: image ${imageIndex} references missing bufferView ${img.bufferView}`);
          }
          const buf = buffers[bv.buffer];
          if (!buf) {
            throw new Error(`GltfLoader: image ${imageIndex} bufferView ${img.bufferView} references missing buffer ${bv.buffer}`);
          }
          const arr = new Uint8Array(buf, bv.byteOffset ?? 0, bv.byteLength);
          // KTX2（KHR_texture_basisu）：createImageBitmap 必抛 InvalidStateError，
          // 这里只摘出原始字节，GPU 侧由 Ktx2Decoder 解码
          if (img.mimeType === 'image/ktx2' || isKtx2(arr)) {
            ktx2Sources.set(imageIndex, arr.slice().buffer);
            return null;
          }
          const blob = new Blob([arr], { type: img.mimeType ?? 'image/jpeg' });
          return createImageBitmap(blob);
        } else if (img.uri) {
          if (img.uri.startsWith('data:')) {
            const commaIdx = img.uri.indexOf(',');
            const base64   = img.uri.slice(commaIdx + 1);
            const binary   = atob(base64);
            const bytes    = new Uint8Array(binary.length);
            for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
            const mimeType = img.uri.slice(5, commaIdx).split(';')[0];
            if (mimeType === 'image/ktx2' || isKtx2(bytes)) {
              ktx2Sources.set(imageIndex, bytes.slice().buffer);
              return null;
            }
            const blob = new Blob([bytes], { type: mimeType });
            return createImageBitmap(blob);
          }
          // External image URL
          const imgUrl = new URL(img.uri, baseUrl).href;
          const res = await fetch(imgUrl);
          if (!res.ok) return null;
          const extBytes = new Uint8Array(await res.arrayBuffer());
          if (img.mimeType === 'image/ktx2' || isKtx2(extBytes)) {
            ktx2Sources.set(imageIndex, extBytes.slice().buffer);
            return null;
          }
          const blob = new Blob([extBytes]);
          return createImageBitmap(blob);
        }
      } catch (err) {
        console.warn('GltfLoader: failed to load image', err);
      }
      return null;
    });

    return { images: await Promise.all(promises), ktx2Sources };
  }

  // ── Scene graph traversal ────────────────────────────────────────────────────

  private static async _buildModel(
    json: GltfJson,
    buffers: ArrayBuffer[],
    images: (ImageBitmap | null)[],
    ktx2Sources: Map<number, ArrayBuffer>
  ): Promise<ParsedGltfModel> {
    const result: ParsedGltfModel = { primitives: [] };

    const sceneIndex = json.scene ?? 0;
    const scene = json.scenes?.[sceneIndex];
    if (!scene) return result;

    const identityMatrix = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);

    for (const nodeIndex of (scene.nodes ?? [])) {
      await GltfLoader._visitNode(json, buffers, images, ktx2Sources, nodeIndex, identityMatrix, result);
    }

    // W3 · R4：保留节点层级 / 动画；没有动画或节点声明的旧 glb 不新增字段（输出结构不变）。
    GltfLoader._collectNodes(json, result);
    await GltfLoader._parseAnimations(json, buffers, result);

    GltfLoader._accumulateBounds(json, result);

    return result;
  }

  /**
   * Accumulate model-space AABB bounds from each mesh primitive's POSITION
   * accessor min/max (transformed by the primitive's node world matrix).
   * glTF accessor min/max is optional — primitives without it are skipped;
   * when nothing declares min/max, `bounds` stays undefined.
   */
  private static _accumulateBounds(json: GltfJson, result: ParsedGltfModel): void {
    let min: number[] | undefined;
    let max: number[] | undefined;
    let p = 0;
    for (const nodeIndex of (json.scenes?.[json.scene ?? 0]?.nodes ?? [])) {
      const stack: Array<{ idx: number; parent: Float32Array }> = [{ idx: nodeIndex, parent: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]) }];
      while (stack.length) {
        const { idx, parent } = stack.pop()!;
        const node = json.nodes?.[idx];
        if (!node) continue;
        const local = node.matrix
          ? new Float32Array(node.matrix)
          : GltfLoader._trsToMatrix(node.translation ?? [0,0,0], node.rotation ?? [0,0,0,1], node.scale ?? [1,1,1]);
        const world = GltfLoader._multiplyMat4(parent, local);
        if (node.mesh !== undefined) {
          const mesh = json.meshes?.[node.mesh];
          if (mesh) {
            for (const prim of mesh.primitives) {
              void p;
              const posIdx = prim.attributes.POSITION;
              const acc = posIdx !== undefined ? json.accessors?.[posIdx] : undefined;
              if (!acc || !acc.min || !acc.max) continue;
              // 8 个角点经 worldMatrix 变换后并入 AABB
              for (let c = 0; c < 8; c++) {
                const v = [
                  (c & 1) ? acc.max[0] : acc.min[0],
                  (c & 2) ? acc.max[1] : acc.min[1],
                  (c & 4) ? acc.max[2] : acc.min[2],
                  1,
                ];
                const t = [
                  world[0]*v[0] + world[4]*v[1] + world[8]*v[2]  + world[12],
                  world[1]*v[0] + world[5]*v[1] + world[9]*v[2]  + world[13],
                  world[2]*v[0] + world[6]*v[1] + world[10]*v[2] + world[14],
                ];
                if (!min || !max) { min = [t[0], t[1], t[2]]; max = [t[0], t[1], t[2]]; }
                else {
                  for (let k = 0; k < 3; k++) {
                    if (t[k] < min[k]) min[k] = t[k];
                    if (t[k] > max[k]) max[k] = t[k];
                  }
                }
              }
            }
          }
        }
        p++;
        for (const childIndex of (node.children ?? [])) {
          stack.push({ idx: childIndex, parent: world });
        }
      }
    }
    if (min && max) result.bounds = { min, max };
  }

  private static async _visitNode(
    json: GltfJson,
    buffers: ArrayBuffer[],
    images: (ImageBitmap | null)[],
    ktx2Sources: Map<number, ArrayBuffer>,
    nodeIndex: number,
    parentWorldMatrix: Float32Array,
    result: ParsedGltfModel
  ): Promise<void> {
    const node = json.nodes?.[nodeIndex];
    if (!node) return;

    // Compute local transform
    const localMatrix = node.matrix
      ? new Float32Array(node.matrix)
      : GltfLoader._trsToMatrix(
          node.translation ?? [0, 0, 0],
          node.rotation    ?? [0, 0, 0, 1],
          node.scale       ?? [1, 1, 1]
        );

    const worldMatrix = GltfLoader._multiplyMat4(parentWorldMatrix, localMatrix);

    // Process attached mesh
    if (node.mesh !== undefined) {
      const mesh = json.meshes?.[node.mesh];
      if (mesh) {
        for (const prim of mesh.primitives) {
          const parsed = await GltfLoader._parsePrimitive(json, buffers, images, ktx2Sources, prim);
          if (parsed) {
            result.primitives.push({ ...parsed, nodeMatrix: worldMatrix, nodeIndex });
          }
        }
      }
    }

    // Recurse into children
    for (const childIndex of (node.children ?? [])) {
      await GltfLoader._visitNode(json, buffers, images, ktx2Sources, childIndex, worldMatrix, result);
    }
  }

  /**
   * 节点表（W3 · R4）：按 `json.nodes` 原序保存 TRS（缺省 = glTF 规范缺省值）/ `matrix` /
   * children / mesh。只在 glb 声明了节点时写 `result.nodes`。
   */
  private static _collectNodes(json: GltfJson, result: ParsedGltfModel): void {
    const nodes = json.nodes;
    if (!nodes || nodes.length === 0) return;
    result.nodes = nodes.map((node, index): ParsedGltfNode => ({
      index,
      ...(node.name !== undefined ? { name: node.name } : {}),
      children: [...(node.children ?? [])],
      translation: node.translation
        ? [node.translation[0], node.translation[1], node.translation[2]]
        : [0, 0, 0],
      rotation: node.rotation
        ? [node.rotation[0], node.rotation[1], node.rotation[2], node.rotation[3]]
        : [0, 0, 0, 1],
      scale: node.scale ? [node.scale[0], node.scale[1], node.scale[2]] : [1, 1, 1],
      ...(node.matrix ? { matrix: new Float32Array(node.matrix) } : {}),
      ...(node.mesh !== undefined ? { mesh: node.mesh } : {}),
    }));
  }

  /**
   * 动画表（W3 · R4）：解析 `json.animations` 的 samplers（input 时间 / output 值，经
   * `_readFloatAccessor` 读成 Float32Array；分量数取 accessor 类型）与 channels（node / path /
   * sampler）。`weights` 通道原样保留（求值端忽略并 warn 一次）；非法通道跳过、非法 sampler
   * 以空采样器占位（保持 sampler 下标对齐）。
   */
  private static async _parseAnimations(
    json: GltfJson,
    buffers: ArrayBuffer[],
    result: ParsedGltfModel
  ): Promise<void> {
    const jsonAnims = json.animations;
    if (!jsonAnims || jsonAnims.length === 0) return;
    const out: ParsedGltfAnimation[] = [];
    for (const anim of jsonAnims) {
      const samplers: ParsedGltfAnimationSampler[] = [];
      for (const raw of (anim.samplers ?? [])) {
        if (raw.input === undefined || raw.output === undefined) {
          console.warn('GltfLoader: animation sampler missing input/output accessor – skipped');
          samplers.push({ input: new Float32Array(0), output: new Float32Array(0), interpolation: 'LINEAR' });
          continue;
        }
        const inputComps = ACCESSOR_TYPE_COUNT[json.accessors?.[raw.input]?.type ?? 'SCALAR'] ?? 1;
        const outputComps = ACCESSOR_TYPE_COUNT[json.accessors?.[raw.output]?.type ?? 'VEC4'] ?? 4;
        const input = await GltfLoader._readFloatAccessor(json, buffers, raw.input, inputComps);
        const output = await GltfLoader._readFloatAccessor(json, buffers, raw.output, outputComps);
        const rawInterp = raw.interpolation ?? 'LINEAR';
        let interpolation: GltfAnimationInterpolation = 'LINEAR';
        if (rawInterp === 'STEP' || rawInterp === 'CUBICSPLINE') {
          interpolation = rawInterp;
        } else if (rawInterp !== 'LINEAR') {
          console.warn(`GltfLoader: unsupported animation interpolation "${rawInterp}" – using LINEAR`);
        }
        samplers.push({ input, output, interpolation });
      }
      const channels: ParsedGltfAnimationChannel[] = [];
      for (const ch of (anim.channels ?? [])) {
        const node = ch.target?.node;
        const rawPath = ch.target?.path;
        const sampler = ch.sampler;
        if (node === undefined || rawPath === undefined || sampler === undefined) continue;
        if (rawPath !== 'translation' && rawPath !== 'rotation' && rawPath !== 'scale' && rawPath !== 'weights') {
          console.warn(`GltfLoader: unsupported animation channel path "${rawPath}" – skipped`);
          continue;
        }
        if (sampler < 0 || sampler >= samplers.length) continue;
        channels.push({ node, path: rawPath, sampler });
      }
      out.push({
        ...(anim.name !== undefined ? { name: anim.name } : {}),
        channels,
        samplers,
      });
    }
    result.animations = out;
  }

  // ── Mesh primitive parsing ───────────────────────────────────────────────────

  private static async _parsePrimitive(
    json: GltfJson,
    buffers: ArrayBuffer[],
    images: (ImageBitmap | null)[],
    ktx2Sources: Map<number, ArrayBuffer>,
    prim: GltfPrimitive
  ): Promise<Omit<ParsedMeshPrimitive, 'nodeMatrix'> | null> {
    // 支持的模式：4 = TRIANGLES（缺省），5 = TRIANGLE_STRIP / 6 = TRIANGLE_FAN
    //（后两者先转成三角形列表索引，再走同一条流水线）；其余模式 warn + skip
    const mode = prim.mode ?? 4;
    if (mode !== 4 && mode !== 5 && mode !== 6) {
      console.warn(`GltfLoader: unsupported primitive mode ${mode}, skipping`);
      return null;
    }

    const posIdx = prim.attributes.POSITION;
    if (posIdx === undefined) return null;

    // KHR_draco_mesh_compression：图元的属性与面索引在 Draco 压缩流里。
    // 仅在真的遇到 Draco 图元时才惰性初始化解码器（普通模型零开销）；wasm 不可用 /
    // 载荷损坏时抛错，由调用方（模型 / 瓦片）计入失败，不静默。
    const dracoExt = prim.extensions?.KHR_draco_mesh_compression;
    const dracoAttributeIds: Readonly<Record<string, number>> = dracoExt?.attributes ?? {};
    let draco: DecodedDracoPrimitive | null = null;
    if (dracoExt) {
      const { bytes } = await readBufferView(json, buffers, dracoExt.bufferView);
      await DracoDecoder.initialize();
      draco = DracoDecoder.decodePrimitive(bytes, dracoAttributeIds);
      if (dracoAttributeIds.POSITION === undefined) {
        // 扩展没映射 POSITION 时必须回退到真实 accessor 数据；空 accessor 会静默成全 0 顶点
        const posAccessor = json.accessors?.[posIdx];
        if (!posAccessor || (posAccessor.bufferView === undefined && !posAccessor.sparse)) {
          throw new Error(
            'GltfLoader: KHR_draco_mesh_compression primitive has no POSITION entry in its Draco attributes ' +
            'and no fallback accessor data'
          );
        }
      }
    }
    const decodedPointCount = draco ? draco.numPoints : 0;

    /**
     * 读一个语义属性的扁平 Float32 数组：
     *  - Draco 图元且该语义在扩展 attributes 映射里 → 取 Draco 解码结果；
     *  - 否则走 glTF accessor（含 meshopt / sparse / 量化与归一化整数转换）。
     */
    const readAttribute = async (semantic: string, componentCount: number): Promise<Float32Array | undefined> => {
      const accessorIdx = prim.attributes[semantic];
      if (accessorIdx === undefined) return undefined;
      if (draco && dracoAttributeIds[semantic] !== undefined) {
        const decoded = draco.attributes[semantic];
        if (!decoded) {
          throw new Error(
            `GltfLoader: Draco attribute "${semantic}" (unique_id ${dracoAttributeIds[semantic]}) was not decoded`
          );
        }
        const expected = decodedPointCount * componentCount;
        if (decoded.length !== expected) {
          throw new Error(
            `GltfLoader: Draco attribute "${semantic}" has ${decoded.length} floats, expected ${expected} ` +
            `(${decodedPointCount} points × ${componentCount} components)`
          );
        }
        return decoded;
      }
      return GltfLoader._readFloatAccessor(json, buffers, accessorIdx, componentCount);
    };

    // Read position accessor
    const positionsRaw = await readAttribute('POSITION', 3);
    if (!positionsRaw) {
      throw new Error(`GltfLoader: primitive declares POSITION accessor ${posIdx} but it could not be read`);
    }
    let positions = positionsRaw;
    const vertexCount = positions.length / 3;

    // Read UV0 accessor (optional – default [0,0])
    const uvIdx = prim.attributes.TEXCOORD_0;
    const uvsRaw = uvIdx !== undefined ? await readAttribute('TEXCOORD_0', 2) : undefined;
    let uvs: Float32Array = uvsRaw ?? new Float32Array(vertexCount * 2);

    // Read indices (resolved first – flat normal generation needs the triangle list).
    // Draco 图元：indices accessor 通常没有 bufferView（数据在 Draco 流里）→ 用 Draco 面索引；
    // accessor 自带数据（fallback / sparse）时照常按 accessor 读。
    let indices: Uint32Array;
    // strip / fan 转换后就是索引表（无 NORMAL 时也要走 indexed 的 unweld 平面法线路径）
    const indexed = prim.indices !== undefined || draco !== null || mode === 5 || mode === 6;
    if (prim.indices !== undefined) {
      const idxAccessor = json.accessors?.[prim.indices];
      if (!idxAccessor) {
        throw new Error(`GltfLoader: accessor ${prim.indices} does not exist in glTF (glTF declares ${json.accessors?.length ?? 0} accessors)`);
      }
      const hasAccessorData = idxAccessor.bufferView !== undefined || idxAccessor.sparse !== undefined;
      indices = draco && !hasAccessorData
        ? draco.indices
        : await GltfLoader._readIndexAccessor(json, buffers, prim.indices);
    } else if (draco) {
      indices = draco.indices;
    } else {
      // Non-indexed: sequential
      indices = new Uint32Array(vertexCount);
      for (let i = 0; i < vertexCount; i++) indices[i] = i;
    }

    // TRIANGLE_STRIP / TRIANGLE_FAN → 三角形列表（退化三角形跳过）。
    // Draco 解码产物本身就是三角形面列表，不再做 strip/fan 转换。
    if (draco && mode !== 4) {
      console.warn(`GltfLoader: KHR_draco_mesh_compression primitive declares mode ${mode}; Draco output is a triangle list and is used as TRIANGLES`);
    } else if (mode === 5) {
      indices = GltfLoader._convertTriangleStrip(indices);
    } else if (mode === 6) {
      indices = GltfLoader._convertTriangleFan(indices);
    }

    // 原始索引（unweld 后 indices 会被替换成顺序索引；TANGENT 重排仍按源索引）
    const sourceIndices = indices;

    // Read normal accessor (optional – generate flat normals if absent)
    const normIdx = prim.attributes.NORMAL;
    const normalsRaw = normIdx !== undefined ? await readAttribute('NORMAL', 3) : undefined;
    let normals: Float32Array;
    let unwelded = false;
    if (normalsRaw) {
      normals = normalsRaw;
    } else if (indexed) {
      // Indexed triangles are defined by index triples: un-weld the vertices
      // and assign each triangle its own flat face normal.
      unwelded = true;
      ({ positions, normals, uvs, indices } = GltfLoader._generateFlatNormalsIndexed(positions, uvs, indices));
    } else {
      // Non-indexed: consecutive vertex triples form triangles.
      normals = GltfLoader._generateFlatNormals(positions);
    }

    // 3D Tiles _BATCHID (optional): per-vertex batch indices, remapped to the
    // final vertex layout (the flat-normal unweld reorders vertices by index).
    const batchSemantic = prim.attributes._BATCHID !== undefined ? '_BATCHID' : '_BATCH_ID';
    const batchIdx = prim.attributes[batchSemantic];
    let batchIds: Uint32Array | undefined;
    if (batchIdx !== undefined) {
      const raw = await readAttribute(batchSemantic, 1);
      if (raw) {
        const source = new Uint32Array(raw.length);
        for (let i = 0; i < raw.length; i++) source[i] = Math.round(raw[i]);
        if (unwelded) {
          // unweld 后 indices 变成顺序索引；重排按 unweld 之前的源索引（sourceIndices）
          batchIds = new Uint32Array(indices.length);
          for (let i = 0; i < indices.length; i++) batchIds[i] = source[sourceIndices[i]];
        } else {
          batchIds = source;
        }
      }
    }

    // Build interleaved buffer: [pos(3), norm(3), uv(2)] × vertexCount
    const outVertexCount = positions.length / 3;
    const vertices = new Float32Array(outVertexCount * 8);
    for (let i = 0; i < outVertexCount; i++) {
      const vi = i * 8;
      vertices[vi + 0] = positions[i * 3 + 0];
      vertices[vi + 1] = positions[i * 3 + 1];
      vertices[vi + 2] = positions[i * 3 + 2];
      vertices[vi + 3] = normals[i * 3 + 0];
      vertices[vi + 4] = normals[i * 3 + 1];
      vertices[vi + 5] = normals[i * 3 + 2];
      vertices[vi + 6] = uvs[i * 2 + 0];
      vertices[vi + 7] = uvs[i * 2 + 1];
    }

    // Material
    const material = GltfLoader._parseMaterial(json, images, ktx2Sources, prim.material);

    // 切线（4 float / 顶点）：
    //  - 有 TANGENT：原样读；unweld 过（无 NORMAL 的索引网格）时按源索引重排；
    //  - 无 TANGENT 但材质带法线贴图：有 TEXCOORD_0 → generateTangents；
    //    没有 UV 无法生成 → 忽略法线贴图 + warn 一次。
    let tangents: Float32Array | undefined;
    const tangentIdx = prim.attributes.TANGENT;
    const hasNormalTexture = material.normalTexture !== undefined || material.normalKtx2 !== undefined;
    const outCount = positions.length / 3;
    if (tangentIdx !== undefined) {
      const read = await readAttribute('TANGENT', 4);
      if (read) {
        if (unwelded) {
          tangents = new Float32Array(outCount * 4);
          const used = Math.min(outCount, sourceIndices.length);
          for (let i = 0; i < used; i++) {
            const src = sourceIndices[i];
            tangents[i * 4 + 0] = read[src * 4 + 0];
            tangents[i * 4 + 1] = read[src * 4 + 1];
            tangents[i * 4 + 2] = read[src * 4 + 2];
            tangents[i * 4 + 3] = read[src * 4 + 3];
          }
        } else {
          // 必须是 VEC4 × 顶点数（畸形 accessor 不上传成错位切线）
          tangents = read.length === outCount * 4 ? read : undefined;
        }
      }
    } else if (hasNormalTexture) {
      const generated = uvIdx !== undefined && GltfLoader._canGenerateTangents(positions, normals, uvs, indices)
        ? generateTangents(positions, normals, uvs, indices)
        : undefined;
      tangents = generated;
    }
    // 有法线贴图却没有可用切线（无 UV / 畸形 TANGENT / 索引非法）：忽略法线贴图 + warn，不让加载失败
    if (hasNormalTexture && tangents === undefined) {
      console.warn(
        'GltfLoader: material has a normalTexture but the primitive has no usable TANGENT / TEXCOORD_0; ignoring the normal map'
      );
      delete material.normalTexture;
      delete material.normalKtx2;
      material.normalScale = 1;
    }

    return { vertices, indices, material, batchIds, tangents };
  }

  /**
   * TRIANGLE_STRIP（mode 5）→ 三角形列表索引。
   * 第 i 个三角形为 (i, i+1, i+2)；i 为奇数时翻转绕序以保持正面朝向；重复下标（退化三角形）跳过。
   */
  private static _convertTriangleStrip(indices: Uint32Array): Uint32Array {
    const out: number[] = [];
    for (let i = 0; i + 2 < indices.length; i++) {
      const a = indices[i];
      const b = indices[i + 1];
      const c = indices[i + 2];
      if (a === b || b === c || a === c) continue;
      if (i & 1) out.push(b, a, c);
      else out.push(a, b, c);
    }
    return new Uint32Array(out);
  }

  /**
   * TRIANGLE_FAN（mode 6）→ 三角形列表索引：第 i 个三角形为 (0, i+1, i+2)，退化三角形跳过。
   */
  private static _convertTriangleFan(indices: Uint32Array): Uint32Array {
    const out: number[] = [];
    if (indices.length < 3) return new Uint32Array(0);
    const first = indices[0];
    for (let i = 1; i + 1 < indices.length; i++) {
      const b = indices[i];
      const c = indices[i + 1];
      if (first === b || b === c || first === c) continue;
      out.push(first, b, c);
    }
    return new Uint32Array(out);
  }

  /**
   * generateTangents 的前置校验（它对长度 / 索引越界直接抛错）：法线数 = 顶点数、UV = 2 float/顶点、
   * 索引数为 3 的倍数且全部 < 顶点数。不满足时调用方忽略法线贴图，而不是让整个模型加载失败
   *（旧实现遇到这类畸形数据只是画错，不抛）。
   */
  private static _canGenerateTangents(
    positions: Float32Array,
    normals: Float32Array,
    uvs: Float32Array,
    indices: Uint32Array
  ): boolean {
    const vertexCount = positions.length / 3;
    if (normals.length !== positions.length || uvs.length !== vertexCount * 2) return false;
    if (indices.length % 3 !== 0) return false;
    for (let i = 0; i < indices.length; i++) {
      if (indices[i] >= vertexCount) return false;
    }
    return true;
  }

  // ── Accessor reading ─────────────────────────────────────────────────────────

  /**
   * Read an accessor as a flat Float32Array, converting from any component type.
   * bufferView 经 BufferViewReader 读取（自动解 EXT_meshopt_compression），随后应用
   * sparse 覆盖：基底 bufferView 可缺省（= 全 0），再按 sparse.indices / values 逐元素覆盖。
   * 输出按调用方声明的 `componentCount` 紧凑排列：accessor 元素分量更多时只取前
   * `componentCount` 个（真实资产常见：meshopt OCTAHEDRAL 过滤的法线是 VEC4 × normalized
   * BYTE，第 4 字节是填充；这里按 NORMAL 语义截成 3 个分量）。
   *
   * @param componentCount - Expected number of components per element (e.g., 3 for VEC3).
   */
  private static async _readFloatAccessor(
    json: GltfJson,
    buffers: ArrayBuffer[],
    accessorIndex: number,
    componentCount: number
  ): Promise<Float32Array> {
    const accessor = json.accessors?.[accessorIndex];
    if (!accessor) {
      throw new Error(`GltfLoader: accessor ${accessorIndex} does not exist in glTF (glTF declares ${json.accessors?.length ?? 0} accessors)`);
    }
    const typeCount  = ACCESSOR_TYPE_COUNT[accessor.type] ?? componentCount;
    const compSize   = COMPONENT_TYPE_SIZE[accessor.componentType] ?? 4;
    const count      = accessor.count;
    const normalized = accessor.normalized ?? false;
    const out        = new Float32Array(count * componentCount);
    const readCount  = Math.min(typeCount, componentCount);

    if (accessor.bufferView !== undefined) {
      const { bytes, byteStride } = await readBufferView(json, buffers, accessor.bufferView);
      const byteOffset = accessor.byteOffset ?? 0;
      const stride     = byteStride ?? (typeCount * compSize);
      const isPacked   = stride === typeCount * compSize;
      // 需要的最末字节（相对 bufferView 起点）：count 个元素、步长 stride
      const neededBytes = byteOffset + (count > 0 ? (count - 1) * stride + typeCount * compSize : 0);
      if (byteOffset < 0 || neededBytes > bytes.byteLength) {
        throw new Error(
          `GltfLoader: accessor ${accessorIndex} read out of bounds (byteOffset ${byteOffset} + ${neededBytes - byteOffset} bytes exceeds bufferView size ${bytes.byteLength})`
        );
      }

      if (
        accessor.componentType === 5126 /* FLOAT */ && isPacked && typeCount === componentCount
        && ((bytes.byteOffset + byteOffset) & 3) === 0
      ) {
        // Fast path: already Float32, no stride gaps, 4-byte aligned
        out.set(new Float32Array(bytes.buffer, bytes.byteOffset + byteOffset, count * typeCount));
      } else {
        // Slow path: convert each element
        const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        for (let i = 0; i < count; i++) {
          const base = byteOffset + i * stride;
          for (let j = 0; j < readCount; j++) {
            out[i * componentCount + j] = GltfLoader._readComponent(
              dv, base + j * compSize, accessor.componentType, normalized
            );
          }
        }
      }
    }

    if (accessor.sparse) {
      const valSize = COMPONENT_TYPE_SIZE[accessor.componentType] ?? 4;
      const valStride = typeCount * valSize;
      const sparse = await GltfLoader._readSparse(json, buffers, accessorIndex, accessor, count, valStride);
      // _readSparse 已校验 values 范围；sparse 只在 accessor.sparse 存在时返回 null 之外的值
      if (sparse) {
        const dv = new DataView(sparse.values.buffer, sparse.values.byteOffset, sparse.values.byteLength);
        for (let i = 0; i < sparse.indices.length; i++) {
          const target = sparse.indices[i] * componentCount;
          const base = sparse.valuesOffset + i * valStride;
          for (let j = 0; j < readCount; j++) {
            out[target + j] = GltfLoader._readComponent(
              dv, base + j * valSize, accessor.componentType, normalized
            );
          }
        }
      }
    }

    return out;
  }

  /**
   * 解析 accessor.sparse：indices 定位被覆盖元素，values 给新值；校验字段 / 边界 / 下标范围。
   * 返回 null 表示该 accessor 没有 sparse。
   *
   * @param elementCount accessor.count（下标范围校验依据）
   * @param valueElementSize 每个 sparse 元素的字节数（float：typeCount × compSize；索引：compSize）
   */
  private static async _readSparse(
    json: GltfJson,
    buffers: ArrayBuffer[],
    accessorIndex: number,
    accessor: GltfAccessor,
    elementCount: number,
    valueElementSize: number
  ): Promise<SparsePayload | null> {
    const sparse = accessor.sparse;
    if (!sparse) return null;
    const sparseCount = sparse.count;
    if (!Number.isInteger(sparseCount) || sparseCount < 0) {
      throw new Error(`GltfLoader: accessor ${accessorIndex} sparse.count ${String(sparseCount)} is invalid`);
    }
    const indicesInfo = sparse.indices;
    const valuesInfo = sparse.values;
    if (!indicesInfo || !valuesInfo) {
      throw new Error(`GltfLoader: accessor ${accessorIndex} sparse.indices / sparse.values is missing`);
    }
    const idxType = indicesInfo.componentType;
    if (idxType !== 5121 && idxType !== 5123 && idxType !== 5125) {
      throw new Error(
        `GltfLoader: accessor ${accessorIndex} sparse.indices.componentType ${String(idxType)} is not UBYTE/USHORT/UINT`
      );
    }
    const idxSize = COMPONENT_TYPE_SIZE[idxType];

    const idxData = await readBufferView(json, buffers, indicesInfo.bufferView);
    const idxOffset = indicesInfo.byteOffset ?? 0;
    const idxBytes = sparseCount * idxSize;
    if (idxOffset < 0 || idxOffset + idxBytes > idxData.bytes.byteLength) {
      throw new Error(
        `GltfLoader: accessor ${accessorIndex} sparse indices read out of bounds (byteOffset ${idxOffset} + ${idxBytes} bytes exceeds bufferView size ${idxData.bytes.byteLength})`
      );
    }
    const idxDv = new DataView(idxData.bytes.buffer, idxData.bytes.byteOffset, idxData.bytes.byteLength);
    const indices = new Uint32Array(sparseCount);
    for (let i = 0; i < sparseCount; i++) {
      const off = idxOffset + i * idxSize;
      const target = idxType === 5121
        ? idxDv.getUint8(off)
        : idxType === 5123 ? idxDv.getUint16(off, true) : idxDv.getUint32(off, true);
      if (target >= elementCount) {
        throw new Error(
          `GltfLoader: accessor ${accessorIndex} sparse index ${target} out of range (accessor count ${elementCount})`
        );
      }
      indices[i] = target;
    }

    const valuesData = await readBufferView(json, buffers, valuesInfo.bufferView);
    const valuesOffset = valuesInfo.byteOffset ?? 0;
    const valuesBytes = sparseCount * valueElementSize;
    if (valuesOffset < 0 || valuesOffset + valuesBytes > valuesData.bytes.byteLength) {
      throw new Error(
        `GltfLoader: accessor ${accessorIndex} sparse values read out of bounds (byteOffset ${valuesOffset} + ${valuesBytes} bytes exceeds bufferView size ${valuesData.bytes.byteLength})`
      );
    }
    return { indices, values: valuesData.bytes, valuesOffset };
  }

  /**
   * Read an index accessor as a Uint32Array（经 BufferViewReader，应用 sparse 覆盖）。
   * 保留 UBYTE / USHORT / UINT 快路径，其余 / 未对齐走 DataView 兜底。
   */
  private static async _readIndexAccessor(
    json: GltfJson,
    buffers: ArrayBuffer[],
    accessorIndex: number
  ): Promise<Uint32Array> {
    const accessor = json.accessors?.[accessorIndex];
    if (!accessor) {
      throw new Error(`GltfLoader: accessor ${accessorIndex} does not exist in glTF (glTF declares ${json.accessors?.length ?? 0} accessors)`);
    }
    const count      = accessor.count;
    const compType   = accessor.componentType;
    const out        = new Uint32Array(count);

    if (accessor.bufferView !== undefined) {
      const { bytes } = await readBufferView(json, buffers, accessor.bufferView);
      const byteOff  = accessor.byteOffset ?? 0;
      const compSize = COMPONENT_TYPE_SIZE[compType] ?? 2;
      if (byteOff < 0 || byteOff + count * compSize > bytes.byteLength) {
        throw new Error(
          `GltfLoader: accessor ${accessorIndex} read out of bounds (byteOffset ${byteOff} + ${count * compSize} bytes exceeds bufferView size ${bytes.byteLength})`
        );
      }
      const absOffset = bytes.byteOffset + byteOff;

      if (compType === 5125 /* UNSIGNED_INT */ && (absOffset & 3) === 0) {
        out.set(new Uint32Array(bytes.buffer, absOffset, count));
      } else if (compType === 5123 /* UNSIGNED_SHORT */ && (absOffset & 1) === 0) {
        const src = new Uint16Array(bytes.buffer, absOffset, count);
        for (let i = 0; i < count; i++) out[i] = src[i];
      } else if (compType === 5121 /* UNSIGNED_BYTE */) {
        const src = new Uint8Array(bytes.buffer, absOffset, count);
        for (let i = 0; i < count; i++) out[i] = src[i];
      } else {
        // Fallback（未对齐或未知组件类型）
        const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        for (let i = 0; i < count; i++) {
          out[i] = GltfLoader._readComponent(dv, byteOff + i * compSize, compType, false);
        }
      }
    }

    if (accessor.sparse) {
      const valSize = COMPONENT_TYPE_SIZE[compType] ?? 2;
      const sparse = await GltfLoader._readSparse(json, buffers, accessorIndex, accessor, count, valSize);
      if (sparse) {
        const dv = new DataView(sparse.values.buffer, sparse.values.byteOffset, sparse.values.byteLength);
        for (let i = 0; i < sparse.indices.length; i++) {
          const off = sparse.valuesOffset + i * valSize;
          const value = compType === 5125
            ? dv.getUint32(off, true)
            : compType === 5123 ? dv.getUint16(off, true)
              : compType === 5121 ? dv.getUint8(off)
                : GltfLoader._readComponent(dv, off, compType, false);
          out[sparse.indices[i]] = value;
        }
      }
    }

    return out;
  }

  private static _readComponent(
    dv: DataView,
    byteOffset: number,
    componentType: number,
    normalized: boolean
  ): number {
    switch (componentType) {
      case 5126: return dv.getFloat32(byteOffset, true);
      case 5125: return dv.getUint32(byteOffset, true);
      case 5123: {
        const v = dv.getUint16(byteOffset, true);
        return normalized ? v / 65535 : v;
      }
      case 5122: {
        const v = dv.getInt16(byteOffset, true);
        return normalized ? Math.max(v / 32767, -1) : v;
      }
      case 5121: {
        const v = dv.getUint8(byteOffset);
        return normalized ? v / 255 : v;
      }
      case 5120: {
        const v = dv.getInt8(byteOffset);
        return normalized ? Math.max(v / 127, -1) : v;
      }
      default: return 0;
    }
  }

  // ── Material parsing ─────────────────────────────────────────────────────────

  /** texCoord ≠ 0 只 warn 一次（同一文件多张贴图共用同一个集合时避免刷屏）。 */
  private static _warnedTexCoord = false;

  /**
   * 解析一个 glTF textureInfo：`texCoord ≠ 0` → warn 一次并忽略（W1 只支持
   * TEXCOORD_0）；KTX2（KHR_texture_basisu）优先，其次是解码位图。纹理表缺失 /
   * 索引非法 / 图片解码失败 → 空对象（调用方按「无贴图」处理）。
   */
  private static _resolveTexture(
    json: GltfJson,
    images: (ImageBitmap | null)[],
    ktx2Sources: Map<number, ArrayBuffer>,
    info: GltfTextureInfo | undefined
  ): { image?: ImageBitmap; ktx2?: ArrayBuffer } {
    if (!info || !json.textures) return {};
    if (info.texCoord !== undefined && info.texCoord !== 0) {
      if (!GltfLoader._warnedTexCoord) {
        GltfLoader._warnedTexCoord = true;
        console.warn(
          `GltfLoader: texture texCoord ${info.texCoord} is not supported (only TEXCOORD_0); ignoring that texture`
        );
      }
      return {};
    }
    const texEntry = json.textures[info.index];
    if (!texEntry) return {};
    const source = texEntry.source ?? texEntry.extensions?.KHR_texture_basisu?.source;
    if (source === undefined) return {};
    // KTX2 优先：同 source 不可能有 ImageBitmap
    const ktx2 = ktx2Sources.get(source);
    if (ktx2) return { ktx2 };
    const bmp = images[source];
    return bmp ? { image: bmp } : {};
  }

  private static _parseMaterial(
    json: GltfJson,
    images: (ImageBitmap | null)[],
    ktx2Sources: Map<number, ArrayBuffer>,
    materialIndex?: number
  ): ParsedMaterial {
    // 缺省 = glTF 2.0 规范缺省（metallic 1 / roughness 1 / alphaCutoff 0.5 / occlusion 1 / normalScale 1）
    const defaults: ParsedMaterial = {
      baseColorFactor: [1, 1, 1, 1],
      metallicFactor:  1.0,
      roughnessFactor: 1.0,
      normalScale:     1.0,
      occlusionStrength: 1.0,
      emissiveFactor:  [0, 0, 0],
      alphaMode:       'OPAQUE',
      alphaCutoff:     0.5,
      doubleSided:     false,
      unlit:           false,
    };

    if (materialIndex === undefined || !json.materials) return defaults;

    const mat = json.materials[materialIndex];
    if (!mat) return defaults;

    const pbr = mat.pbrMetallicRoughness ?? {};
    const baseColorFactor = (pbr.baseColorFactor ?? [1, 1, 1, 1]) as [number, number, number, number];
    const metallicFactor  = pbr.metallicFactor  ?? 1.0;
    const roughnessFactor = pbr.roughnessFactor ?? 1.0;
    const alphaMode       = mat.alphaMode  ?? 'OPAQUE';
    const doubleSided     = mat.doubleSided ?? false;
    const emissiveFactor  = (mat.emissiveFactor ?? [0, 0, 0]) as [number, number, number];
    const alphaCutoff     = mat.alphaCutoff ?? 0.5;
    // KHR_materials_unlit（W3 · R3）：扩展对象存在即 unlit（规范里它没有任何属性）。
    const extensions = mat.extensions;
    const unlit = extensions !== undefined && extensions !== null
      && extensions.KHR_materials_unlit !== undefined && extensions.KHR_materials_unlit !== null;

    // 五张贴图统一解析（KTX2 优先；texCoord≠0 忽略）
    const base = GltfLoader._resolveTexture(json, images, ktx2Sources, pbr.baseColorTexture);
    const mr   = GltfLoader._resolveTexture(json, images, ktx2Sources, pbr.metallicRoughnessTexture);
    const nor  = GltfLoader._resolveTexture(json, images, ktx2Sources, mat.normalTexture);
    const occ  = GltfLoader._resolveTexture(json, images, ktx2Sources, mat.occlusionTexture);
    const emi  = GltfLoader._resolveTexture(json, images, ktx2Sources, mat.emissiveTexture);
    // 强度只在贴图真正可用时才有意义（贴图被忽略 → 保持缺省 1）
    const normalScale = (nor.image || nor.ktx2) ? (mat.normalTexture?.scale ?? 1.0) : 1.0;
    const occlusionStrength = (occ.image || occ.ktx2) ? (mat.occlusionTexture?.strength ?? 1.0) : 1.0;

    return {
      baseColorFactor, metallicFactor, roughnessFactor, alphaMode, alphaCutoff, doubleSided,
      baseColorTexture: base.image, baseColorKtx2: base.ktx2,
      metallicRoughnessTexture: mr.image, metallicRoughnessKtx2: mr.ktx2,
      normalTexture: nor.image, normalKtx2: nor.ktx2, normalScale,
      occlusionTexture: occ.image, occlusionKtx2: occ.ktx2, occlusionStrength,
      emissiveTexture: emi.image, emissiveKtx2: emi.ktx2, emissiveFactor,
      unlit,
    };
  }

  // ── Normal generation ────────────────────────────────────────────────────────

  /**
   * Generate per-vertex normals from triangle geometry (flat shading).
   */
  private static _generateFlatNormals(positions: Float32Array): Float32Array {
    const normals = new Float32Array(positions.length);
    const triCount = positions.length / 9; // 3 vertices × 3 components
    for (let t = 0; t < triCount; t++) {
      const i = t * 9;
      const ax = positions[i + 0], ay = positions[i + 1], az = positions[i + 2];
      const bx = positions[i + 3], by = positions[i + 4], bz = positions[i + 5];
      const cx = positions[i + 6], cy = positions[i + 7], cz = positions[i + 8];

      // Edge vectors
      const ex = bx - ax, ey = by - ay, ez = bz - az;
      const fx = cx - ax, fy = cy - ay, fz = cz - az;

      // Cross product
      let nx = ey * fz - ez * fy;
      let ny = ez * fx - ex * fz;
      let nz = ex * fy - ey * fx;
      const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
      if (len > 0) { nx /= len; ny /= len; nz /= len; }

      for (let v = 0; v < 3; v++) {
        normals[i + v * 3 + 0] = nx;
        normals[i + v * 3 + 1] = ny;
        normals[i + v * 3 + 2] = nz;
      }
    }
    return normals;
  }

  /**
   * Generate flat per-face normals for an indexed primitive (no NORMAL attribute).
   *
   * Triangles are defined by index triples (not consecutive vertex triples),
   * so shared vertices are un-welded (expanded) and each triangle carries its
   * own face normal – matching the flat-shading semantics of the non-indexed
   * path.
   *
   * @returns Expanded positions/normals/uvs plus sequential indices.
   */
  private static _generateFlatNormalsIndexed(
    positions: Float32Array,
    uvs: Float32Array,
    indices: Uint32Array
  ): { positions: Float32Array; normals: Float32Array; uvs: Float32Array; indices: Uint32Array } {
    const vertexCount = positions.length / 3;
    const triCount = (indices.length / 3) | 0;
    const outPositions = new Float32Array(triCount * 9);
    const outNormals   = new Float32Array(triCount * 9);
    const outUvs       = new Float32Array(triCount * 6);
    const outIndices   = new Uint32Array(triCount * 3);

    for (let t = 0; t < triCount; t++) {
      const cornerIndices = [indices[t * 3 + 0], indices[t * 3 + 1], indices[t * 3 + 2]];
      const ia = cornerIndices[0];
      const ib = cornerIndices[1];
      const ic = cornerIndices[2];

      if (ia >= vertexCount || ib >= vertexCount || ic >= vertexCount) {
        throw new Error(`GltfLoader: primitive index ${Math.max(ia, ib, ic)} out of range (vertex count ${vertexCount})`);
      }

      const ax = positions[ia * 3 + 0], ay = positions[ia * 3 + 1], az = positions[ia * 3 + 2];
      const bx = positions[ib * 3 + 0], by = positions[ib * 3 + 1], bz = positions[ib * 3 + 2];
      const cx = positions[ic * 3 + 0], cy = positions[ic * 3 + 1], cz = positions[ic * 3 + 2];

      // Edge vectors
      const ex = bx - ax, ey = by - ay, ez = bz - az;
      const fx = cx - ax, fy = cy - ay, fz = cz - az;

      // Cross product
      let nx = ey * fz - ez * fy;
      let ny = ez * fx - ex * fz;
      let nz = ex * fy - ey * fx;
      const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
      if (len > 0) { nx /= len; ny /= len; nz /= len; }

      for (let v = 0; v < 3; v++) {
        const src = cornerIndices[v];
        const di  = t * 9 + v * 3;
        outPositions[di + 0] = positions[src * 3 + 0];
        outPositions[di + 1] = positions[src * 3 + 1];
        outPositions[di + 2] = positions[src * 3 + 2];
        outNormals[di + 0] = nx;
        outNormals[di + 1] = ny;
        outNormals[di + 2] = nz;
        outUvs[t * 6 + v * 2 + 0] = uvs[src * 2 + 0];
        outUvs[t * 6 + v * 2 + 1] = uvs[src * 2 + 1];
        outIndices[t * 3 + v] = t * 3 + v;
      }
    }

    return { positions: outPositions, normals: outNormals, uvs: outUvs, indices: outIndices };
  }

  // ── Matrix helpers ───────────────────────────────────────────────────────────

  /**
   * Convert TRS (translation / rotation / scale) to a column-major 4×4 matrix.
   * 逐式实现在 `GltfAnimation.trsToMatrix`（loader / Model 动画共用单一实现，输出逐位相同）。
   */
  private static _trsToMatrix(
    translation: [number, number, number],
    rotation:    [number, number, number, number],
    scale:       [number, number, number]
  ): Float32Array {
    return trsToMatrix(translation, rotation, scale);
  }

  /**
   * Multiply two column-major 4×4 matrices: result = a × b.
   * 逐式实现在 `GltfAnimation.multiplyMat4`（loader / Model 动画共用单一实现）。
   */
  private static _multiplyMat4(a: Float32Array, b: Float32Array): Float32Array {
    return multiplyMat4(a, b);
  }
}

export default GltfLoader;
