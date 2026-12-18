/**
 * dracoAssets.d.ts —— glTF 压缩解码用到的非 TS 资产模块声明（仅参与类型检查，
 * 不会进入 dist-lib/types 对外声明面）。
 *
 *  - `*.wasm?url`：Vite `?url` 导入返回资产 URL 字符串。Vite 客户端类型自带 `*?url`，
 *    这里把 wasm 后缀单列出来，保证不依赖 `vite/client` 的 tsconfig 也能通过检查；
 *  - `draco3dgltf/draco_decoder_gltf_nodejs.js`：npm 包无 `.d.ts`，这里给出运行期实际
 *    用到的类型面（方法名 / 返回值形态以包内 `draco_nodejs_example.js` 与胶水源码为准：
 *    `DecodeBufferToMesh` 返回带 `ok()` / `error_msg()` 的 Status 对象，不是布尔值）。
 */

declare module '*.wasm?url' {
  const url: string;
  export default url;
}

declare module 'draco3dgltf/draco_decoder_gltf_nodejs.js' {
  /** emscripten webidl 绑定对象的公共面：`ptr === 0` 表示空指针（如未找到的属性）。 */
  export interface DracoWrapped {
    readonly ptr: number;
  }

  /** Draco DecoderBuffer：Init 把字节拷进 wasm 堆。 */
  export interface DracoDecoderBuffer extends DracoWrapped {
    Init(data: Int8Array | Uint8Array, byteLength: number): void;
  }

  /** Draco Mesh 几何体（三角形网格）。 */
  export interface DracoMesh extends DracoWrapped {
    num_faces(): number;
    num_points(): number;
  }

  /** 点属性句柄。 */
  export interface DracoPointAttribute extends DracoWrapped {
    num_components(): number;
  }

  /** Draco int32 数组（面索引输出）。 */
  export interface DracoInt32Array extends DracoWrapped {
    size(): number;
    GetValue(index: number): number;
  }

  /** Draco float32 数组（属性值输出）。 */
  export interface DracoFloat32Array extends DracoWrapped {
    size(): number;
    GetValue(index: number): number;
  }

  /** 解码状态对象：`ok()` 判断成功，`error_msg()` 给失败原因。 */
  export interface DracoStatus extends DracoWrapped {
    ok(): boolean;
    code(): number;
    error_msg(): string;
  }

  /** Draco 解码器（glTF 版）。 */
  export interface DracoDecoder extends DracoWrapped {
    GetEncodedGeometryType(buffer: DracoDecoderBuffer): number;
    DecodeBufferToMesh(buffer: DracoDecoderBuffer, mesh: DracoMesh): DracoStatus;
    GetFaceFromMesh(mesh: DracoMesh, faceIndex: number, out: DracoInt32Array): boolean;
    GetAttributeByUniqueId(mesh: DracoMesh, uniqueId: number): DracoPointAttribute | null;
    GetAttributeFloatForAllPoints(
      mesh: DracoMesh,
      attribute: DracoPointAttribute,
      out: DracoFloat32Array
    ): boolean;
  }

  /** 模块工厂产物（`createDecoderModule({ wasmBinary })` 的解析值）。 */
  export interface DracoDecoderModule {
    Decoder: new () => DracoDecoder;
    DecoderBuffer: new () => DracoDecoderBuffer;
    Mesh: new () => DracoMesh;
    DracoInt32Array: new () => DracoInt32Array;
    DracoFloat32Array: new () => DracoFloat32Array;
    /** 释放任意绑定对象（等价于 C++ delete）。 */
    destroy(object: DracoWrapped): void;
    /** EncodedGeometryType 枚举：三角形网格。 */
    TRIANGULAR_MESH: number;
    /** EncodedGeometryType 枚举：点云。 */
    POINT_CLOUD: number;
    /** EncodedGeometryType 枚举：非法几何体类型。 */
    INVALID_GEOMETRY_TYPE: number;
  }

  /** 工厂入参：给 `wasmBinary` 即不触发 Node `fs` / `fetch(locateFile)` 路径。 */
  export interface DracoModuleConfig {
    wasmBinary?: ArrayBuffer | Uint8Array;
  }

  /** CJS 工厂函数（`module.exports = DracoDecoderModule`）。 */
  const createDecoderModule: (config?: DracoModuleConfig) => Promise<DracoDecoderModule>;
  export default createDecoderModule;
}
