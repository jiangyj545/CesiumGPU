/**
 * DracoDecoder – glTF `KHR_draco_mesh_compression` 网格解码（draco3dgltf）。
 *
 * 大白话：Draco 是谷歌的网格压缩格式，顶点 / 索引 / 法线 / UV 都在一段压缩流里，必须跑
 * 官方解码器（wasm）才能还原成数组。这个模块负责「加载解码器 wasm + 把一段 Draco 字节
 * 还原成属性数组和三角形索引」，GltfLoader 只在整个文件里真的遇到 Draco 图元时才调用它。
 *
 * 术语：
 *  - Draco = Google 的网格几何压缩库（glTF 扩展 KHR_draco_mesh_compression 的载荷格式）；
 *  - unique_id = glTF 扩展 `attributes: { POSITION: 0, NORMAL: 1, ... }` 里每个语义对应的
 *    Draco 属性编号（不是 glTF accessor 下标）；
 *  - wasm 胶水 = `draco3dgltf/draco_decoder_gltf_nodejs.js`（CJS 模块，导出异步工厂
 *    `createDecoderModule({ wasmBinary })`；包内没有浏览器单文件版，靠 `{ wasmBinary }`
 *    注入 wasm 字节，从而不触发 Node `fs` / `fetch(locateFile)` 分支）。
 *
 * 加载策略：
 *  - wasm 资产经 Vite `?url` 引入：应用构建 / dev 是可用 URL；lib 构建经
 *    `vite.lib.config.ts` 的 wasmLibAssetPlugin 发射成独立资产，bundle 内为相对字面量
 *    `./assets/draco_decoder_gltf-*.wasm`，运行时由 `libAssetUrl.ts` 以库文件所在目录为基准
 *    解析（子路径部署安全）；
 *  - `configureDracoDecoder({ wasmUrl | wasmBinary })` 可显式覆盖（浏览器子路径、Node、测试注入）；
 *  - `initialize()` 幂等（复用同一 Promise），失败清空状态允许重试；
 *  - 未初始化直接调 `decodePrimitive()` 会抛带指引的清晰错误，不静默。
 */

import createDecoderModule from 'draco3dgltf/draco_decoder_gltf_nodejs.js';
import type {
  DracoDecoder as DracoDecoderHandle,
  DracoDecoderBuffer,
  DracoDecoderModule,
  DracoFloat32Array,
  DracoInt32Array,
  DracoMesh,
  DracoPointAttribute,
  DracoStatus,
} from 'draco3dgltf/draco_decoder_gltf_nodejs.js';
import wasmUrl from 'draco3dgltf/draco_decoder_gltf.wasm?url';
import { resolveLibAssetUrl } from './libAssetUrl';

/** configureDracoDecoder 的配置项；每次调用整体覆盖（缺省字段 = 清除该项覆盖）。 */
export interface DracoDecoderOptions {
  /** 显式 wasm 地址（原样使用；空串 / null 清除覆盖，恢复默认 `?url` 资产解析）。 */
  wasmUrl?: string | null;
  /** 直接注入 wasm 字节（优先于 wasmUrl，不发起网络请求；null 清除）。 */
  wasmBinary?: ArrayBuffer | Uint8Array | null;
}

/** Draco 图元解码结果。 */
export interface DecodedDracoPrimitive {
  /** 顶点（点）数。 */
  numPoints: number;
  /**
   * 每个语义（扩展 `attributes` 的键，如 POSITION / NORMAL / TEXCOORD_0 / _BATCHID）
   * 的扁平 Float32 数据，长度 = numPoints × 分量数。量化 / 归一化整数属性已转成浮点。
   */
  attributes: Record<string, Float32Array>;
  /** 三角形列表索引（每 3 个一项，Uint32）。 */
  indices: Uint32Array;
}

/** 已配置的 wasm 覆盖（null = 用默认 `?url` 资产）。 */
let configuredWasmUrl: string | null = null;
let configuredWasmBinary: ArrayBuffer | Uint8Array | null = null;

/** 已加载的解码器模块与进行中的初始化 Promise（configureDracoDecoder 可整体重置）。 */
let loadedModule: DracoDecoderModule | null = null;
let initPromise: Promise<void> | null = null;
/** 配置代次：初始化在途时若配置被改，旧加载结果不会覆盖新状态。 */
let configGeneration = 0;

const CONFIGURE_HINT = 'configure a reachable file via configureDracoDecoder({ wasmUrl }) or inject bytes with configureDracoDecoder({ wasmBinary })';

/**
 * 配置 Draco 解码器的 wasm 来源（惰性加载前调用；允许在已初始化后改配置——会重置模块，
 * 下一次 initialize() / 遇到 Draco 图元时按新配置重新加载）。
 *
 * @throws TypeError 参数类型不合法时
 */
export function configureDracoDecoder(options: DracoDecoderOptions): void {
  if (options === null || typeof options !== 'object') {
    throw new TypeError('configureDracoDecoder: options 必须是对象');
  }
  const { wasmUrl: urlOverride, wasmBinary: binaryOverride } = options;
  if (urlOverride !== undefined && urlOverride !== null && typeof urlOverride !== 'string') {
    throw new TypeError('configureDracoDecoder: wasmUrl 必须是字符串、null 或 undefined');
  }
  if (
    binaryOverride !== undefined && binaryOverride !== null
    && !(binaryOverride instanceof ArrayBuffer) && !(binaryOverride instanceof Uint8Array)
  ) {
    throw new TypeError('configureDracoDecoder: wasmBinary 必须是 ArrayBuffer、Uint8Array、null 或 undefined');
  }
  const trimmedUrl = typeof urlOverride === 'string' ? urlOverride.trim() : '';
  configuredWasmUrl = trimmedUrl.length > 0 ? trimmedUrl : null;
  configuredWasmBinary = binaryOverride ?? null;
  // 配置变了：丢弃已加载模块与进行中的初始化，让下一次 initialize() 用新来源
  configGeneration++;
  loadedModule = null;
  initPromise = null;
}

/**
 * Draco 解码器（全静态接口）。
 *
 * 典型用法：普通 glTF 消费者无需任何操作——`GltfLoader` 遇到 `KHR_draco_mesh_compression`
 * 图元时自动 `initialize()`；非默认部署（wasm 不在库产物同目录）或 Node / 测试环境用
 * `configureDracoDecoder({ wasmUrl | wasmBinary })` 注入。
 */
export class DracoDecoder {
  private constructor() { /* 全静态类，禁止实例化 */ }

  /** 解码器 wasm 是否已就绪。 */
  static get initialized(): boolean {
    return loadedModule !== null;
  }

  /**
   * 加载并实例化 Draco 解码器 wasm（幂等；并发调用复用同一 Promise；失败清空状态可重试）。
   * wasm 来源优先级：`configureDracoDecoder({ wasmBinary })` > `wasmUrl` 覆盖 > 默认 `?url` 资产。
   * 若加载在途时配置被 `configureDracoDecoder` 更改：本次调用以
   * `DracoDecoder: configuration changed during initialization; call initialize() again` 拒绝，
   * 旧配置的模块不会装入；按新配置再次 `initialize()` 即可。
   */
  static async initialize(): Promise<void> {
    if (loadedModule) return;
    if (initPromise) return initPromise;

    const generation = configGeneration;
    const promise = DracoDecoder._loadModule().then(
      (module) => {
        if (configGeneration !== generation) {
          // 在途期间配置被改：这份结果属于旧配置，不装入；让等待方拿到明确错误后按新配置重试
          throw new Error('DracoDecoder: configuration changed during initialization; call initialize() again');
        }
        loadedModule = module;
      },
      (err: unknown) => {
        // 失败后清空状态，允许下次重试
        if (initPromise === promise) initPromise = null;
        throw err;
      },
    );
    initPromise = promise;
    return promise;
  }

  /** 解码一段 KHR_draco_mesh_compression 载荷（三角形网格）。 */
  static decodePrimitive(
    bytes: Uint8Array,
    attributeIds: Readonly<Record<string, number>>,
  ): DecodedDracoPrimitive {
    const module = loadedModule;
    if (!module) {
      throw new Error('DracoDecoder: not initialized — call DracoDecoder.initialize() before decodePrimitive()');
    }
    if (!(bytes instanceof Uint8Array)) {
      throw new TypeError('DracoDecoder.decodePrimitive: bytes 必须是 Uint8Array');
    }

    const decoder: DracoDecoderHandle = new module.Decoder();
    const buffer: DracoDecoderBuffer = new module.DecoderBuffer();
    let mesh: DracoMesh | null = null;
    try {
      buffer.Init(bytes, bytes.byteLength);
      const geometryType = decoder.GetEncodedGeometryType(buffer);
      if (geometryType !== module.TRIANGULAR_MESH) {
        throw new Error(
          `DracoDecoder: corrupt or unsupported Draco payload (geometry type ${geometryType}, `
          + `expected TRIANGULAR_MESH ${module.TRIANGULAR_MESH}, ${bytes.byteLength} bytes)`,
        );
      }

      mesh = new module.Mesh();
      const status: DracoStatus = decoder.DecodeBufferToMesh(buffer, mesh);
      const ok = status.ok();
      const errorMessage = ok ? '' : status.error_msg();
      module.destroy(status);
      if (!ok) {
        throw new Error(`DracoDecoder: DecodeBufferToMesh failed${errorMessage ? `: ${errorMessage}` : ''}`);
      }

      const numFaces = mesh.num_faces();
      const numPoints = mesh.num_points();
      if (!Number.isInteger(numFaces) || !Number.isInteger(numPoints) || numFaces < 0 || numPoints < 0) {
        throw new Error(`DracoDecoder: decoded mesh has invalid counts (faces=${String(numFaces)}, points=${String(numPoints)})`);
      }

      // 面索引：每面 3 个顶点下标
      const indices = new Uint32Array(numFaces * 3);
      const face: DracoInt32Array = new module.DracoInt32Array();
      try {
        for (let f = 0; f < numFaces; f++) {
          if (!decoder.GetFaceFromMesh(mesh, f, face)) {
            throw new Error(`DracoDecoder: GetFaceFromMesh failed at face ${f}`);
          }
          indices[f * 3 + 0] = face.GetValue(0);
          indices[f * 3 + 1] = face.GetValue(1);
          indices[f * 3 + 2] = face.GetValue(2);
        }
      } finally {
        module.destroy(face);
      }

      // 按 unique_id 取属性，统一转成 float（量化 / 归一化整数由 Draco 反量化）
      const attributes: Record<string, Float32Array> = {};
      for (const semantic of Object.keys(attributeIds)) {
        const uniqueId = attributeIds[semantic];
        if (!Number.isInteger(uniqueId) || uniqueId < 0) {
          throw new Error(`DracoDecoder: attribute "${semantic}" has invalid unique_id ${String(uniqueId)}`);
        }
        const attribute: DracoPointAttribute | null = decoder.GetAttributeByUniqueId(mesh, uniqueId);
        if (!attribute || attribute.ptr === 0) {
          throw new Error(`DracoDecoder: attribute "${semantic}" (unique_id ${uniqueId}) is missing from the Draco mesh`);
        }
        const components = attribute.num_components();
        const values: DracoFloat32Array = new module.DracoFloat32Array();
        try {
          if (!decoder.GetAttributeFloatForAllPoints(mesh, attribute, values)) {
            throw new Error(`DracoDecoder: failed to read float values for attribute "${semantic}" (unique_id ${uniqueId})`);
          }
          const size = values.size();
          const expected = numPoints * components;
          if (size !== expected) {
            throw new Error(
              `DracoDecoder: attribute "${semantic}" produced ${size} floats, expected ${expected} `
              + `(${numPoints} points × ${components} components)`,
            );
          }
          const out = new Float32Array(size);
          for (let i = 0; i < size; i++) out[i] = values.GetValue(i);
          attributes[semantic] = out;
        } finally {
          module.destroy(values);
        }
      }

      return { numPoints, attributes, indices };
    } finally {
      if (mesh) module.destroy(mesh);
      module.destroy(buffer);
      module.destroy(decoder);
    }
  }

  /** 按当前配置加载 wasm 并实例化解码器模块。 */
  private static async _loadModule(): Promise<DracoDecoderModule> {
    let wasmBinary: ArrayBuffer | Uint8Array;
    if (configuredWasmBinary) {
      wasmBinary = configuredWasmBinary;
    } else {
      const url = resolveLibAssetUrl(wasmUrl, configuredWasmUrl);
      if (typeof fetch !== 'function') {
        throw new Error(
          `DracoDecoder.initialize(): no global fetch available to load draco_decoder_gltf.wasm — ${CONFIGURE_HINT}`,
        );
      }
      let response: Response;
      try {
        response = await fetch(url);
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        throw new Error(
          `DracoDecoder.initialize(): failed to fetch draco_decoder_gltf.wasm from "${url}" (${detail}) — ${CONFIGURE_HINT}`,
        );
      }
      if (!response.ok) {
        throw new Error(
          `DracoDecoder.initialize(): failed to fetch draco_decoder_gltf.wasm from "${url}" `
          + `(${response.status} ${response.statusText}) — ${CONFIGURE_HINT}`,
        );
      }
      wasmBinary = await response.arrayBuffer();
    }

    let module: DracoDecoderModule;
    try {
      module = await createDecoderModule({ wasmBinary });
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new Error(`DracoDecoder.initialize(): failed to instantiate Draco decoder wasm (${detail})`);
    }
    if (
      !module || typeof module.Decoder !== 'function' || typeof module.DecoderBuffer !== 'function'
      || typeof module.Mesh !== 'function' || typeof module.DracoInt32Array !== 'function'
      || typeof module.DracoFloat32Array !== 'function' || typeof module.destroy !== 'function'
      || typeof module.TRIANGULAR_MESH !== 'number'
    ) {
      throw new Error('DracoDecoder.initialize(): loaded Draco module lacks required API (wrong wasm build?)');
    }
    return module;
  }
}
