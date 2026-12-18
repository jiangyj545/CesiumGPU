import { Context } from '../renderer/Context';
import { Scene } from './Scene';
import { Primitive } from './Primitive';
import type { PbrMaterialInput } from './Primitive';
import { isNearGround } from './groundDepthBias';
import { Matrix4 } from '../math/Matrix4';
import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import { GltfLoader, ParsedMeshPrimitive } from '../loader/GltfLoader';
import { Ktx2Decoder } from '../loader/Ktx2Decoder';

// ── Options ───────────────────────────────────────────────────────────────────

/**
 * 模型着色模型：
 *  - `'legacy'`（缺省）：旧 Blinn-Phong 路径。glTF 的金属度 / 粗糙度 / 法线 / 遮蔽 /
 *    自发光贴图不参与着色——既有模型页与 tileset / b3dm 内容零变化。
 *  - `'pbr'`：把 ParsedMaterial 的 factors + 四类辅助贴图 + 切线交给子图元
 *    （`PrimitiveOptions.pbr` / `tangents`），G-Buffer 写材质通道、LightingPass 走 GGX + IBL。
 */
export type ModelShadingModel = 'legacy' | 'pbr';

export interface ModelFromGltfOptions {
  /** URL of the GLTF or GLB file (absolute or relative). */
  url: string;
  /**
   * 着色模型（缺省 `'legacy'`，见 {@link ModelShadingModel}）。`'pbr'` 时 OPAQUE / MASK
   * 子图元走 PBR 不透明管线（MASK 按 alphaCutoff discard、写深度）；`alphaMode='BLEND'`
   * 的子图元仍走半透明旧路径（PBR 透明 W2）。
   */
  shadingModel?: ModelShadingModel;
  /**
   * The scene in which the model will be rendered.
   * Needed to access the WebGPU context and register primitives.
   */
  /**
   * Scene (or scene-shaped host) in which the model is rendered. `Scene`
   * and `EntityVisualizer`'s host interface both satisfy this structurally,
   * letting the entity visualizer load models without a hard Scene import.
   */
  scene: Scene | ModelSceneHost;
  /**
   * World-space transform matrix applied to the whole model.
   * Defaults to the identity matrix.
   *
   * In CesiumGPU, world space is normalised ECEF (Earth radius = 1.0).
   * For correct on-Earth orientation, build the matrix using
   * `Transforms.eastNorthUpToFixedFrame(ecefPosition)` combined with a
   * GLTF Y-up correction (`Matrix4.fromRotationX(Math.PI / 2)`):
   *
   * ```typescript
   * import { Cartesian3, Transforms, Matrix4 } from './index';
   * const ecef   = Cartesian3.fromDegrees(lon, lat, alt); // metres
   * const enu    = Transforms.eastNorthUpToFixedFrame(ecef);
   * const yUpFix = Matrix4.fromRotationX(Math.PI / 2);
   * const mm     = Matrix4.multiply(enu, yUpFix, new Matrix4());
   * ```
   */
  modelMatrix?: Matrix4;
  /**
   * Uniform scale applied on top of `modelMatrix`: metres per glTF unit,
   * expressed in normalised ECEF. It is **not** the model's overall size —
   * `size / Camera.EARTH_SCALE` makes every glTF unit `size` metres wide.
   * Models authored in metres (the Cesium sample assets) use
   * `1 / Camera.EARTH_SCALE`.
   */
  scale?: number;
  /** Whether the model is initially visible. Defaults to `true`. */
  show?: boolean;
}

// ── Model ─────────────────────────────────────────────────────────────────────

/**
 * Model – Represents a GLTF 2.0 / GLB model loaded for WebGPU rendering.
 *
 * Matches the Cesium `Model` API where relevant.
 *
 * ## Basic usage
 * ```typescript
 * import { Model, Matrix4, Cartesian3 } from './index';
 * import { Camera } from './scene/Camera';
 *
 * const scale = 100 / Camera.EARTH_SCALE;   // 1 glTF unit → 100 m（不是「整个模型 100 m」）
 * const pos   = Cartesian3.fromDegrees(116.4, 39.9, 200); // ECEF metres
 *
 * const model = await Model.fromGltfAsync({
 *   url:         '/models/drone.glb',
 *   scene:       viewer.scene,
 *   modelMatrix: Matrix4.fromTranslation(
 *     new Cartesian3(pos.x / Camera.EARTH_SCALE,
 *                    pos.y / Camera.EARTH_SCALE,
 *                    pos.z / Camera.EARTH_SCALE)
 *   ),
 *   scale: scale,
 * });
 * ```
 */
export class Model {
  // ── Public properties (Cesium-compatible) ──────────────────────────────────

  /**
   * Show or hide the whole model. Setter propagates to every sub-primitive
   * (G-Buffer / transparent / pick loops gate on the per-primitive `show`
   * field — a bare data field here never reached them, so `model.show=false`
   * silently kept rendering; CesiumJS `Model.show` hides the whole model).
   * Primitives created later by the async load inherit the current value.
   */
  get show(): boolean { return this._show; }
  set show(v: boolean) {
    this._show = v;
    for (const p of this._primitives) p.show = v;
  }

  /**
   * The model's world-space transform matrix (normalised ECEF).
   * After construction, modifying this property does **not** automatically
   * update the sub-primitive matrices — call `applyModelMatrix()` explicitly.
   */
  modelMatrix: Matrix4;

  /**
   * Resolves with this model instance once all GPU resources have been
   * created and the model is ready to render.
   */
  readonly readyPromise: Promise<Model>;

  // ── Private state ──────────────────────────────────────────────────────────

  /** Backing field of {@link show} (propagation source for sub-primitives). */
  private _show: boolean;

  /** GPU textures created for this model's materials (must be destroyed with the model). */
  private _textures: GPUTexture[] = [];

  /** The sub-primitives derived from GLTF mesh primitives. */
  private _primitives: Primitive[] = [];

  /**
   * Per-primitive GLTF-internal node matrices (column-major, float32).
   * Used to recompute primitive world matrices when `modelMatrix` changes.
   */
  private _nodeMatrices: Float32Array[] = [];

  private _scene: Scene | ModelSceneHost;
  private _context: Context;
  private _isReady = false;
  private _scale: number;
  /** 着色模型（构造时定下；`'pbr'` 才把 PBR 输入交给子图元）。 */
  private readonly _shadingModel: ModelShadingModel;
  /** Model-space bounds in glTF units (absent when the GLB declares no accessor min/max). */
  private _bounds: { center: number[]; radius: number } | null = null;

  // ── Constructor (private – use fromGltfAsync) ──────────────────────────────

  private constructor(
    scene: Scene | ModelSceneHost,
    context: Context,
    show: boolean,
    modelMatrix: Matrix4,
    scale: number,
    shadingModel: ModelShadingModel
  ) {
    this._scene      = scene;
    this._context    = context;
    this._show      = show;
    this.modelMatrix = modelMatrix;
    this._scale      = scale;
    this._shadingModel = shadingModel;

    // Placeholder – overwritten inside fromGltfAsync
    this.readyPromise = Promise.resolve(this);
  }

  // ── Public factory ─────────────────────────────────────────────────────────

  /**
   * Load a GLTF or GLB model and create all required GPU resources.
   *
   * @param options - See `ModelFromGltfOptions`.
   * @returns A `Promise` that resolves with the fully loaded `Model`.
   */
  static async fromGltfAsync(options: ModelFromGltfOptions): Promise<Model> {
    const {
      url,
      scene,
      show        = true,
      scale       = 1.0,
      modelMatrix = Matrix4.identity(),
      shadingModel = 'legacy',
    } = options;

    // Access the private _context field via the scene (consistent with existing code style)
    const context = (scene as unknown as { _context: Context })._context;

    const model = new Model(scene, context, show, modelMatrix, scale, shadingModel);

    // Actually assign the real ready promise after construction
    (model as { readyPromise: Promise<Model> }).readyPromise =
      model._load(url).then(() => {
        model._isReady = true;
        return model;
      });

    return (model as { readyPromise: Promise<Model> }).readyPromise;
  }

  // ── Accessors ──────────────────────────────────────────────────────────────

  /** `true` once all GPU resources are uploaded and the model can be rendered. */
  get isReady(): boolean { return this._isReady; }

  /** Number of GLTF mesh primitives making up this model. */
  get primitiveCount(): number { return this._primitives.length; }

  /**
   * Model-space bounding sphere in glTF units (center + radius), or `null`
   * when the GLB declares no POSITION accessor min/max. Consumers use it for
   * CesiumJS-style `minimumPixelSize` distance scaling.
   */
  get bounds(): { center: number[]; radius: number } | null { return this._bounds; }

  /** Uniform scale (engine-normalized multiplier). Setter recomputes sub-primitive matrices. */
  get scale(): number { return this._scale; }
  set scale(v: number) {
    if (!Number.isFinite(v) || v <= 0 || v === this._scale) return;
    this._scale = v;
    this.applyModelMatrix();
  }

  // ── Public methods ─────────────────────────────────────────────────────────

  /**
   * Recompute all sub-primitive world matrices from the current `modelMatrix`.
   * Call this after modifying `modelMatrix` directly.
   *
   * 同时按「模型原点是否在地表附近」（`_originNearGround`，每次调用只算一次）
   * 刷新全部子图元的地表深度偏置开关：先设矩阵、再设开关；开关没变的子图元不重传
   * UBO，逐帧改位姿的模型不会多出下发。
   */
  applyModelMatrix(): void {
    for (let i = 0; i < this._primitives.length; i++) {
      this._primitives[i].modelMatrix = this._combinedMatrix(this._nodeMatrices[i]);
    }
    const nearGround = this._originNearGround();
    for (const prim of this._primitives) prim.groundDepthBias = nearGround;
  }

  /**
   * Remove the model from the scene and release all GPU resources.
   */
  destroy(): void {
    for (const prim of this._primitives) {
      this._scene.primitives.remove(prim);
    }
    for (const tex of this._textures) {
      tex.destroy();
    }
    this._primitives  = [];
    this._nodeMatrices = [];
    this._textures    = [];
    this._isReady     = false;
  }

  // ── Private helpers ────────────────────────────────────────────────────────

  /** Load the GLTF/GLB file and build all GPU primitives. */
  private async _load(url: string): Promise<void> {
    const parsed = await GltfLoader.load(url);
    // 每个模型只算一次「原点是否在地表附近」：加载期新建的子图元带着开关出生
    //（构造时即写进模型 UBO，不多一次下发）。
    const nearGround = this._originNearGround();
    for (const meshPrim of parsed.primitives) {
      await this._createPrimitive(meshPrim, nearGround);
    }
    if (parsed.bounds) {
      const { min, max } = parsed.bounds;
      this._bounds = {
        center: [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2],
        radius: Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2,
      };
    }
  }

  private async _createPrimitive(meshPrim: ParsedMeshPrimitive, groundDepthBias: boolean): Promise<void> {
    const mat  = meshPrim.material;
    const rgba = mat.baseColorFactor;
    const pbr  = this._shadingModel === 'pbr';

    // legacy：BLEND 或 baseColorFactor.a < 1 都走半透明（旧行为逐位兼容）。
    // pbr：只有 BLEND 走半透明旧路径（PBR 透明 W2）；OPAQUE / MASK 留在不透明通道——
    // baseColorFactor.a 在 OPAQUE 下按 glTF 规范忽略，MASK 由 fs_pbr 按 alphaCutoff discard
    // 并写深度。
    const isTranslucent = pbr
      ? mat.alphaMode === 'BLEND'
      : (mat.alphaMode === 'BLEND' || rgba[3] < 1.0);
    const color  = new Color(rgba[0], rgba[1], rgba[2], rgba[3]);

    // PBR 输入：只在 pbr 着色模型且子图元进不透明通道时构造（BLEND 走透明旧路径，不传 pbr）。
    // 四张辅助贴图先于图元构造上传，PbrMaterialInput 随构造一次性交给图元（绑定组在
    // Scene.addPrimitive 里按最终字段建）。
    let pbrInput: PbrMaterialInput | undefined;
    if (pbr && !isTranslucent) {
      const normalTex = await this._uploadTexture(
        mat.normalTexture, mat.normalKtx2, 'Model.NormalTex',
      );
      // 法线贴图必须有切线才能进 PBR 管线（无切线 = loader 已忽略法线贴图 / TANGENT 缺失）
      const hasNormalMap = normalTex !== null && meshPrim.tangents !== undefined;
      pbrInput = {
        metallicFactor: mat.metallicFactor,
        roughnessFactor: mat.roughnessFactor,
        emissiveFactor: mat.emissiveFactor,
        occlusionStrength: mat.occlusionStrength,
        normalScale: hasNormalMap ? mat.normalScale : 1,
        alphaCutoff: mat.alphaMode === 'MASK' ? mat.alphaCutoff : undefined,
        doubleSided: mat.doubleSided,
        metallicRoughnessTexture: (await this._uploadTexture(
          mat.metallicRoughnessTexture, mat.metallicRoughnessKtx2, 'Model.MetallicRoughnessTex',
        )) ?? undefined,
        normalTexture: hasNormalMap ? normalTex! : undefined,
        occlusionTexture: (await this._uploadTexture(
          mat.occlusionTexture, mat.occlusionKtx2, 'Model.OcclusionTex',
        )) ?? undefined,
        emissiveTexture: (await this._uploadTexture(
          mat.emissiveTexture, mat.emissiveKtx2, 'Model.EmissiveTex',
        )) ?? undefined,
      };
    }

    const prim = new Primitive(this._context, {
      vertices:   meshPrim.vertices,
      indices:    meshPrim.indices,
      color,
      translucent: isTranslucent,
      alpha:       rgba[3],
      // 矩阵 RTC（flag=2）：GLB 模型图元 = 「模型局部小面片 × ECEF 归一化
      // 大平移矩阵」的典型亚米级几何，非 RTC 路径会被 f32 ULP(1.0)≈0.76m
      // 量化网格打碎（102 页六足机体/腿碎片相实测）——走 encoded-camera
      // 相对化路径保持 f32 无损。
      transSplit:  true,
      // 模型原点在地表附近 → 底面与回到 0 的影像壳共面，开地表深度偏置
      //（半透明子图元同样开：透明管线读得到开关）。见 _originNearGround。
      groundDepthBias,
      ...(pbrInput ? { pbr: pbrInput } : {}),
      ...(pbrInput?.normalTexture && meshPrim.tangents ? { tangents: meshPrim.tangents } : {}),
    });

    // Apply the combined model × node matrix
    prim.modelMatrix = this._combinedMatrix(meshPrim.nodeMatrix);

    // Async load may finish after the app toggled `show` — inherit current state
    prim.show = this._show;

    // Upload base-colour texture if available（KTX2 优先：同 source 不可能两者都有）
    const baseTex = await this._uploadTexture(
      mat.baseColorTexture, mat.baseColorKtx2, 'Model.BaseColorTex',
    );
    if (baseTex) prim.setTexture(baseTex);

    // Register with the scene
    if (isTranslucent) {
      this._scene.addTransparentPrimitive(prim);
    } else {
      this._scene.addPrimitive(prim);
    }

    this._primitives.push(prim);
    this._nodeMatrices.push(meshPrim.nodeMatrix);
  }

  /**
   * 上传一张可选贴图：解码位图（走 `copyExternalImageToTexture`，不翻转 Y）或 KTX2
   * （KHR_texture_basisu，经 {@link Ktx2Decoder} 解码为压缩 GPUTexture）。两者都没有 →
   * null。创建出的纹理都记入 `_textures`，随 `destroy()` 释放。
   */
  private async _uploadTexture(
    bitmap: ImageBitmap | undefined,
    ktx2: ArrayBuffer | undefined,
    label: string
  ): Promise<GPUTexture | null> {
    if (bitmap) {
      const texture = this._context.device.createTexture({
        label,
        size:   { width: bitmap.width, height: bitmap.height },
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST        |
          GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this._context.device.queue.copyExternalImageToTexture(
        { source: bitmap, flipY: false },
        { texture },
        { width: bitmap.width, height: bitmap.height }
      );
      this._textures.push(texture);
      return texture;
    }
    if (ktx2) {
      // KHR_texture_basisu：压缩纹理不可走 copyExternalImageToTexture /
      // RENDER_ATTACHMENT；mipLevelCount 由解码结果决定，绑定用法与 PNG 一致
      const decoder = Ktx2Decoder.instance;
      if (!decoder) {
        throw new Error('Model: KTX2 texture requires Ktx2Decoder.initialize() before loading the model');
      }
      const decoded = await decoder.decodeToGpuTexture(this._context.device, ktx2);
      this._textures.push(decoded.texture);
      return decoded.texture;
    }
    return null;
  }

  /**
   * 模型原点是否贴着地表（|大地高| ≤ 100 m，判定见 `isNearGround`）：取
   * `this.modelMatrix` 的平移，优先 f64 精确平移旁车，没有就取 f32 矩阵的
   * values[12..14]（归一化 ECEF）。真 → 全部子图元（含半透明）开地表深度偏置：
   * 模型底面与回到 0 的影像壳共面，会被它盖住；偏置只动裁剪 z，模型不会悬浮。
   */
  private _originNearGround(): boolean {
    const m = this.modelMatrix;
    const t = m.exactTranslation;
    return isNearGround(t
      ? new Cartesian3(t[0], t[1], t[2])
      : new Cartesian3(m.values[12], m.values[13], m.values[14]));
  }

  /**
   * Compute the combined world matrix for a single primitive:
   *   worldMatrix = modelMatrix × scale × nodeMatrix
   */
  private _combinedMatrix(nodeMatrix: Float32Array): Matrix4 {
    // Start from a mutable copy of the model matrix
    const result = this.modelMatrix.clone();
    const r      = result.values;

    // Apply uniform scale to the upper-left 3×3 of the model matrix
    if (this._scale !== 1.0) {
      const s = this._scale;
      r[0] *= s; r[1] *= s; r[2] *= s;
      r[4] *= s; r[5] *= s; r[6] *= s;
      r[8] *= s; r[9] *= s; r[10] *= s;
    }

    // Multiply result = result × nodeMatrix
    return Matrix4.multiply(result, Matrix4.fromArray(nodeMatrix), Matrix4.identity());
  }

}

/**
 * Structural subset of {@link Scene} that `Model` needs: primitive routing.
 * Satisfied by `Scene` and by `EntityVisualizer`'s host interface.
 */
export interface ModelSceneHost {
  readonly primitives: { remove(primitive: Primitive): unknown };
  addPrimitive(primitive: Primitive): void;
  addTransparentPrimitive(primitive: Primitive): void;
}

export default Model;
