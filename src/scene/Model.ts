import { Context } from '../renderer/Context';
import { Scene } from './Scene';
import { Primitive } from './Primitive';
import type { PbrMaterialInput } from './Primitive';
import { isNearGround } from './groundDepthBias';
import { Matrix4 } from '../math/Matrix4';
import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import { GltfLoader, ParsedMeshPrimitive } from '../loader/GltfLoader';
import type { ParsedGltfAnimation, ParsedGltfNode } from '../loader/GltfLoader';
import {
  animationDuration,
  evaluateAnimation,
  multiplyMat4,
  trsToMatrix,
  wrapAnimationTime,
  type GltfNodeTrs,
} from '../loader/GltfAnimation';
import { Ktx2Decoder } from '../loader/Ktx2Decoder';

// ── Options ───────────────────────────────────────────────────────────────────

/** 模型着色模型：
 *  - `'legacy'`（缺省）：旧 Blinn-Phong 路径。glTF 的金属度 / 粗糙度 / 法线 / 遮蔽 /
 *    自发光贴图不参与着色——既有模型页与 tileset / b3dm 内容零变化。
 *  - `'pbr'`：把 ParsedMaterial 的 factors + 四类辅助贴图 + 切线交给子图元
 *    （`PrimitiveOptions.pbr` / `tangents`），G-Buffer 写材质通道、LightingPass 走 GGX + IBL。
 */
export type ModelShadingModel = 'legacy' | 'pbr';

/** 模型动画简介（W3 · R4）：`animations[i]` = `name`（glTF 可缺省）+ `duration`（秒）。 */
export interface ModelAnimationInfo {
  /** glTF `animation.name`（可缺省）。 */
  name?: string;
  /** 动画时长（秒）= 所有 sampler 时间轴最大时间；空动画 / 退化时间轴为 0。 */
  duration: number;
}

/** `playAnimation` 可选项（W3 · R4）。 */
export interface ModelPlayAnimationOptions {
  /** 循环播放（缺省 true）；false = 单次播放并停在末帧。 */
  loop?: boolean;
  /** 播放速度倍率（缺省 1；0 = 冻结在当前帧）。 */
  speed?: number;
  /** 起始动画时间偏移（秒，缺省 0；加在本地时间轴上后再取模 / 夹取）。 */
  startTime?: number;
}

/** 逐帧回调（W3 · R4；`Scene.preFrameUpdaters` 元素签名：`timeSec` = 帧时间，秒）。 */
export type PreFrameUpdater = (timeSec: number) => void;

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
   * 载入后自动播放的动画（W3 · R4）：动画下标或 `animation.name`（给出即调用
   * {@link Model.playAnimation}；找不到对应动画时 warn 并忽略——模型照常加载）。
   */
  animation?: number | string;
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

  /**
   * 模型自带的 glTF 动画列表（W3 · R4；`name` / `duration`）。无动画的模型恒为空数组；
   * `playAnimation(index|name, ...)` 按下标或名字选择其中一条。
   */
  readonly animations: ModelAnimationInfo[] = [];

  // ── Private state ──────────────────────────────────────────────────────────

  /** Backing field of {@link show} (propagation source for sub-primitives). */
  private _show: boolean;

  /** GPU textures created for this model's materials (must be destroyed with the model). */
  private _textures: GPUTexture[] = [];

  /** The sub-primitives derived from GLTF mesh primitives. */
  private _primitives: Primitive[] = [];

  /**
   * Per-primitive GLTF-internal node world matrices (column-major, float32).
   * Used to recompute primitive world matrices when `modelMatrix` changes.
   * 节点动画（W3 · R4）播放时逐帧同步为当前节点世界矩阵。
   */
  private _nodeMatrices: Float32Array[] = [];

  /** 每图元所属 glTF 节点下标（W3 · R4；无节点动画的模型保持 undefined，不参与求值）。 */
  private _primNodeIndex: (number | undefined)[] = [];

  // ── glTF 节点动画状态（W3 · R4；无动画模型全部为空 / 不参与，零开销）────────
  /** 解析后的动画表（与 `animations` 同序）。 */
  private _parsedAnimations: ParsedGltfAnimation[] = [];
  /** 节点表（仅当有动画时保留；null = 走原静态 nodeMatrix 路径）。 */
  private _nodes: ParsedGltfNode[] | null = null;
  /** 每节点当前 TRS（初值 = 节点静态 TRS；evaluateAnimation 改写）。 */
  private _nodeTrs: GltfNodeTrs[] = [];
  /** 每节点当前世界矩阵（父先于子的拓扑序逐帧重算）。 */
  private _nodeWorld: Float32Array[] = [];
  /** 节点父下标（-1 = 根）。 */
  private _nodeParents: Int32Array | null = null;
  /** 节点拓扑序（父在子前）。 */
  private _nodeOrder: number[] = [];
  /** 当前动画下标（-1 = 未选择）。 */
  private _animIndex = -1;
  private _animPlaying = false;
  private _animLoop = true;
  private _animSpeed = 1;
  private _animStartTime = 0;
  /** 本地已流逝时间（秒，未乘 speed；`updateAnimation(timeSec)` 直接写入）。 */
  private _animElapsed = 0;
  /** 当前求值后的动画本地时间（秒，已按 loop 取模 / 夹取）。 */
  private _animationTime = 0;
  /** 逐帧回调上一次看到的帧时间（秒）；null = 尚未收到第一帧（首帧只建立基准）。 */
  private _animLastFrameTime: number | null = null;
  /** 已注册到 host 的逐帧回调（null = 未注册）。 */
  private _frameUpdater: PreFrameUpdater | null = null;
  /** `fromGltfAsync` 的 `animation` 选项（载入完成后自动播放）。 */
  private _pendingAnimation: number | string | undefined;
  /** 已销毁（destroy 置位）：异步载入 / 播放入口据此早退，不再建图元、注册回调或泄漏 GPU 资源。 */
  private _destroyed = false;
  /** 已 warn 过 host 缺 `addPreFrameUpdater`（只提醒一次，不重复刷屏）。 */
  private _warnedNoFrameUpdater = false;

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
    shadingModel: ModelShadingModel,
    pendingAnimation?: number | string,
  ) {
    this._scene      = scene;
    this._context    = context;
    this._show      = show;
    this.modelMatrix = modelMatrix;
    this._scale      = scale;
    this._shadingModel = shadingModel;
    this._pendingAnimation = pendingAnimation;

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
      animation,
    } = options;

    // Access the private _context field via the scene (consistent with existing code style)
    const context = (scene as unknown as { _context: Context })._context;

    const model = new Model(scene, context, show, modelMatrix, scale, shadingModel, animation);

    // Actually assign the real ready promise after construction
    (model as { readyPromise: Promise<Model> }).readyPromise =
      model._load(url).then(() => {
        if (!model._destroyed) model._isReady = true;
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

  // ── glTF 节点动画（W3 · R4）─────────────────────────────────────────────────

  /**
   * 当前动画本地时间（秒）：按 `loop` 取模 / 夹取后的求值时间（未播放且未手动推进时 0）。
   * 页面也可手动步进：`model.pauseAnimation(); model.updateAnimation(t)`。
   */
  get animationTime(): number { return this._animationTime; }

  /** 当前选中的动画下标（-1 = 尚未选择 / 没有动画）。 */
  get activeAnimationIndex(): number { return this._animIndex; }

  /** 是否有动画处于播放状态（逐帧回调已注册 / 生效）。 */
  get animationPlaying(): boolean { return this._animPlaying; }

  /**
   * 选择并播放一条 glTF 节点 TRS 动画（W3 · R4）。
   *
   * @param indexOrName 动画下标（≥ 0 的整数）或 `animation.name`（同名取第一条）
   * @param options     `{ loop = true, speed = 1, startTime = 0 }`
   * @returns 找到并开始播放返回 true；找不到 / 没有动画时 warn 并返回 false；模型已销毁时静默返回 false（模型不受影响）
   *
   * 播放时把逐帧回调注册到 host 的可选 `addPreFrameUpdater`（`Scene.preFrameUpdaters` 挂点）：
   * 首帧建立时间基准，之后按帧间增量推进本地时间；`pauseAnimation` / `destroy` 摘除。
   * host 未提供该可选方法（旧 `ModelSceneHost` 桩）时 warn 一次、不报错——改为手动 `updateAnimation`。
   * 切换动画前把全部节点复位到 glTF 静态 TRS（上一条动画独有的通道值不残留），再求值新动画 t=0。
   */
  playAnimation(indexOrName: number | string, options: ModelPlayAnimationOptions = {}): boolean {
    if (this._destroyed) return false;
    let idx = -1;
    if (typeof indexOrName === 'number') {
      if (Number.isInteger(indexOrName) && indexOrName >= 0 && indexOrName < this._parsedAnimations.length) {
        idx = indexOrName;
      }
    } else {
      idx = this._parsedAnimations.findIndex((a) => a.name === indexOrName);
    }
    if (idx < 0 || idx >= this._parsedAnimations.length) {
      console.warn(`Model.playAnimation: animation "${String(indexOrName)}" not found (model has ${this._parsedAnimations.length})`);
      return false;
    }
    const loop = options.loop !== false;
    const rawSpeed = options.speed ?? 1;
    const speed = Number.isFinite(rawSpeed) && rawSpeed >= 0 ? rawSpeed : 1;
    const startTime = Number.isFinite(options.startTime) ? (options.startTime as number) : 0;
    // 切动画（W3 审查 R3）：上一动画独有的通道值会残留在 _nodeTrs 里——先把全部节点复位到
    // glTF 静态 TRS，再求值新动画在 t=0 的通道（未被新动画驱动的节点/属性回到静态姿态）。
    this._resetNodeTrsToStatic();
    this._animIndex = idx;
    this._animLoop = loop;
    this._animSpeed = speed;
    this._animStartTime = startTime;
    this._animElapsed = 0;
    this._animLastFrameTime = null;
    this._animPlaying = true;
    this._registerFrameUpdater();
    this.updateAnimation(0);
    return true;
  }

  /**
   * 暂停当前动画：停止逐帧自动推进并从 host 摘除逐帧回调。矩阵保持当前姿态；
   * 仍可手动调用 `updateAnimation(t)` 步进 / 拖动时间。
   */
  pauseAnimation(): void {
    this._animPlaying = false;
    this._animLastFrameTime = null;
    this._unregisterFrameUpdater();
  }

  /**
   * 把动画推进 / 定位到本地时间 `timeSec`（秒，未乘 `speed`）并重算受影响节点子树与图元矩阵。
   * 实际求值时间 = `wrapAnimationTime(startTime + timeSec × speed, duration, loop)`，
   * 写入 {@link Model.animationTime}。无动画 / 未选择动画时只记录时间、不动矩阵。
   * 暂停状态下调用同样生效（手动步进）；每帧自动播放由 host 的 `preFrameUpdaters` 驱动。
   * 非循环（`loop: false`）动画走到 / 越过末帧时夹到末帧并自动 {@link pauseAnimation}。
   */
  updateAnimation(timeSec: number): void {
    if (!Number.isFinite(timeSec)) return;
    this._animElapsed = timeSec;
    if (this._animIndex < 0 || !this._nodes) {
      this._animationTime = timeSec;
      return;
    }
    const anim = this._parsedAnimations[this._animIndex];
    if (!anim) {
      this._animationTime = timeSec;
      return;
    }
    const duration = animationDuration(anim);
    const raw = this._animStartTime + timeSec * this._animSpeed;
    const t = wrapAnimationTime(raw, duration, this._animLoop);
    this._animationTime = t;
    evaluateAnimation(anim, t, this._nodeTrs, false);
    this._computeNodeWorld();
    // 非循环播到（或越过）末帧：停在末帧并自动暂停（摘逐帧回调，animationPlaying 语义一致）。
    if (!this._animLoop && raw >= duration) this.pauseAnimation();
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
    if (this._destroyed) return;
    this._destroyed = true;
    this._pendingAnimation = undefined;
    this.pauseAnimation();
    for (const prim of this._primitives) {
      this._scene.primitives.remove(prim);
    }
    for (const tex of this._textures) {
      tex.destroy();
    }
    this._primitives  = [];
    this._nodeMatrices = [];
    this._primNodeIndex = [];
    this._textures    = [];
    this._isReady     = false;
    // 节点动画状态（W3 · R4）：全部清空，destroy 后 getDiagnostics 不应再看到引用
    this._parsedAnimations = [];
    this.animations.length = 0;
    this._nodes = null;
    this._nodeTrs = [];
    this._nodeWorld = [];
    this._nodeParents = null;
    this._nodeOrder = [];
    this._animIndex = -1;
    this._animPlaying = false;
    this._animElapsed = 0;
    this._animationTime = 0;
    this._animLastFrameTime = null;
  }

  // ── Private helpers ────────────────────────────────────────────────────────

  /** Load the GLTF/GLB file and build all GPU primitives. */
  private async _load(url: string): Promise<void> {
    const parsed = await GltfLoader.load(url);
    if (this._destroyed) return; // 载入期间已 destroy：不建图元、不注册回调
    // W3 · R4：有动画时才初始化节点图（无动画模型保持空状态，零开销、输出不变）
    this._initNodeGraph(parsed);
    // 每个模型只算一次「原点是否在地表附近」：加载期新建的子图元带着开关出生
    //（构造时即写进模型 UBO，不多一次下发）。
    const nearGround = this._originNearGround();
    for (const meshPrim of parsed.primitives) {
      if (this._destroyed) return;
      await this._createPrimitive(meshPrim, nearGround);
    }
    if (this._destroyed) return;
    if (parsed.bounds) {
      const { min, max } = parsed.bounds;
      this._bounds = {
        center: [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2],
        radius: Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2,
      };
    }
    // `animation` 选项（W3 · R4）：给出即自动播放（找不到时 playAnimation 已 warn，不抛）
    if (this._pendingAnimation !== undefined) {
      const pending = this._pendingAnimation;
      this._pendingAnimation = undefined;
      if (!this._destroyed) this.playAnimation(pending);
    }
  }

  private async _createPrimitive(meshPrim: ParsedMeshPrimitive, groundDepthBias: boolean): Promise<void> {
    if (this._destroyed) return;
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
    // KHR_materials_unlit（W3 · R3）：不构造 PBR 输入、不进 PBR 管线——走既有
    // `PrimitiveOptions.unlit`（fs_unlit 原样输出基色），legacy / pbr 两种 shadingModel 下都生效。
    const unlit = mat.unlit === true;

    // PBR 输入：只在 pbr 着色模型且子图元进不透明通道时构造（BLEND 走透明旧路径，不传 pbr）；
    // unlit 材质一律跳过 PBR 输入（W3 · R3）。
    // 四张辅助贴图先于图元构造上传，PbrMaterialInput 随构造一次性交给图元（绑定组在
    // Scene.addPrimitive 里按最终字段建）。
    let pbrInput: PbrMaterialInput | undefined;
    if (pbr && !isTranslucent && !unlit) {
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

    if (this._destroyed) return; // PBR 贴图上传期间已 destroy：不再建图元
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
      ...(unlit ? { unlit: true } : {}),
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
    if (this._destroyed) {
      // 贴图上传期间已 destroy：销毁刚建的图元，不注册、不泄漏（baseTex 已由 _uploadTexture 处理）
      prim.destroy();
      return;
    }
    if (baseTex) prim.setTexture(baseTex);

    // Register with the scene
    if (isTranslucent) {
      this._scene.addTransparentPrimitive(prim);
    } else {
      this._scene.addPrimitive(prim);
    }

    this._primitives.push(prim);
    this._nodeMatrices.push(meshPrim.nodeMatrix);
    this._primNodeIndex.push(meshPrim.nodeIndex);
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
    if (this._destroyed) return null;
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
      if (this._destroyed) {
        decoded.texture.destroy();
        return null;
      }
      this._textures.push(decoded.texture);
      return decoded.texture;
    }
    return null;
  }

  // ── glTF 节点动画（W3 · R4）私有实现 ────────────────────────────────────────

  /**
   * 用解析结果初始化节点动画状态。只在 glb 同时声明了节点与动画时建立节点图
   *（`_nodes` 非 null）；无节点 / 无动画的模型保持空状态（走原静态 `nodeMatrix` 路径）。
   */
  private _initNodeGraph(parsed: { nodes?: ParsedGltfNode[]; animations?: ParsedGltfAnimation[] }): void {
    this._parsedAnimations = parsed.animations ?? [];
    for (const anim of this._parsedAnimations) {
      this.animations.push({
        ...(anim.name !== undefined ? { name: anim.name } : {}),
        duration: animationDuration(anim),
      });
    }
    if (!parsed.nodes || parsed.nodes.length === 0 || this._parsedAnimations.length === 0) {
      this._nodes = null;
      return;
    }
    const nodes = parsed.nodes;
    this._nodes = nodes;
    this._resetNodeTrsToStatic();
    this._nodeWorld = new Array<Float32Array>(nodes.length);
    // 父表：子节点的第一个声明父节点生效（合法 glTF 是树）；越界 child 下标忽略。
    const parents = new Int32Array(nodes.length).fill(-1);
    for (let i = 0; i < nodes.length; i++) {
      for (const child of nodes[i].children) {
        if (child >= 0 && child < nodes.length && child !== i && parents[child] < 0) parents[child] = i;
      }
    }
    this._nodeParents = parents;
    // 拓扑序（父先于子）：从根 DFS；环 / 不可达节点兜底追加（visited 防死循环）。
    const order: number[] = [];
    const visited = new Uint8Array(nodes.length);
    const visit = (i: number): void => {
      if (visited[i]) return;
      visited[i] = 1;
      order.push(i);
      for (const child of nodes[i].children) {
        if (child >= 0 && child < nodes.length && parents[child] === i) visit(child);
      }
    };
    for (let i = 0; i < nodes.length; i++) if (parents[i] < 0) visit(i);
    for (let i = 0; i < nodes.length; i++) if (!visited[i]) visit(i);
    this._nodeOrder = order;
    this._computeNodeWorld();
  }

  /** 把每节点当前 TRS 复位到 glTF 节点静态 TRS（节点图初始化、切换动画时用）。 */
  private _resetNodeTrsToStatic(): void {
    const nodes = this._nodes;
    if (!nodes) return;
    this._nodeTrs = nodes.map((n) => ({
      translation: [n.translation[0], n.translation[1], n.translation[2]],
      rotation: [n.rotation[0], n.rotation[1], n.rotation[2], n.rotation[3]],
      scale: [n.scale[0], n.scale[1], n.scale[2]],
    }));
  }

  /**
   * 按当前 `_nodeTrs` 重算节点世界矩阵（父先于子：`world = parentWorld × local`；声明了
   * `matrix` 的节点用矩阵本身覆盖 TRS）并同步到各子图元：`prim.modelMatrix =
   * modelMatrix × scale × world[nodeIndex]`；同时更新 `_nodeMatrices[i]`，使后续
   * `applyModelMatrix` / `scale` 改写在动画姿态上继续成立。
   */
  private _computeNodeWorld(): void {
    const nodes = this._nodes;
    const parents = this._nodeParents;
    if (!nodes || !parents) return;
    const world = this._nodeWorld;
    for (const idx of this._nodeOrder) {
      const node = nodes[idx];
      const trs = this._nodeTrs[idx];
      const local = node.matrix ? node.matrix : trsToMatrix(trs.translation, trs.rotation, trs.scale);
      const parent = parents[idx];
      const parentWorld = parent >= 0 ? world[parent] : undefined;
      world[idx] = parentWorld ? multiplyMat4(parentWorld, local) : local;
    }
    for (let i = 0; i < this._primitives.length; i++) {
      const ni = this._primNodeIndex[i];
      if (ni === undefined || ni < 0 || ni >= world.length || !world[ni]) continue;
      this._nodeMatrices[i] = world[ni];
      this._primitives[i].modelMatrix = this._combinedMatrix(world[ni]);
    }
  }

  /** 把逐帧回调注册到 host（可选方法，旧桩缺省安全；重复调用幂等）。 */
  private _registerFrameUpdater(): void {
    if (this._frameUpdater || this._destroyed) return;
    const host: ModelSceneHost = this._scene;
    if (typeof host.addPreFrameUpdater !== 'function') {
      if (!this._warnedNoFrameUpdater) {
        this._warnedNoFrameUpdater = true;
        console.warn(
          'Model.playAnimation: host has no addPreFrameUpdater (not a Scene?) — animation will not advance automatically; call model.updateAnimation(timeSec) manually.'
        );
      }
      return;
    }
    const fn: PreFrameUpdater = (timeSec) => { this._onPreFrame(timeSec); };
    this._frameUpdater = fn;
    host.addPreFrameUpdater(fn);
  }

  /** 从 host 摘除逐帧回调（host 未提供可选 remove 时仅清本地引用；回调内另有 playing 闸）。 */
  private _unregisterFrameUpdater(): void {
    const fn = this._frameUpdater;
    this._frameUpdater = null;
    if (!fn) return;
    const host: ModelSceneHost = this._scene;
    if (typeof host.removePreFrameUpdater === 'function') host.removePreFrameUpdater(fn);
  }

  /**
   * 逐帧回调（host `preFrameUpdaters`）：首帧只建立时间基准；之后按帧间增量推进本地时间
   *（非单调 / 倒退帧忽略，不把动画倒放）。
   */
  private _onPreFrame(timeSec: number): void {
    if (!this._animPlaying || !Number.isFinite(timeSec)) return;
    if (this._animLastFrameTime === null) {
      this._animLastFrameTime = timeSec;
      return;
    }
    const dt = timeSec - this._animLastFrameTime;
    if (!(dt > 0)) return;
    this._animLastFrameTime = timeSec;
    this.updateAnimation(this._animElapsed + dt);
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
  /**
   * 可选逐帧回调注册点（W3 · R4；`Scene.preFrameUpdaters` 挂点）：`Model.playAnimation`
   * 在播放时注册、`pauseAnimation` / `destroy` 时摘除。缺省安全——旧桩不实现时模型仍可手动
   * `updateAnimation(timeSec)` 驱动。
   */
  addPreFrameUpdater?(fn: PreFrameUpdater): void;
  /** 可选逐帧回调摘除点（与 `addPreFrameUpdater` 成对）。 */
  removePreFrameUpdater?(fn: PreFrameUpdater): void;
}

export default Model;
