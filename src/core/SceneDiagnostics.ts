/**
 * SceneDiagnostics — 场景「销毁诊断」的纯采集器（不持有 GPU 资源、不做每帧记账）。
 *
 * 宿主（`Scene`）通过 {@link SceneDiagnosticsSource} 注入一组只读采样函数；
 * {@link SceneDiagnostics.snapshot} 逐项调用一次并汇总成 {@link SceneDiagnosticsSnapshot}。
 * 与本仓库 `SceneReadiness` 同一套设计约束：
 *
 * - **纯逻辑、零引擎依赖**：不 import 任何引擎模块，node 直接可测；
 * - **采样路径兜底**：每一项独立 try/catch，读取抛错 / 返回非法值时记入 `errors`
 *   并给安全值（计数 0、标志 false），`snapshot()` 永不抛异常；
 * - **不静默吞错**：兜底过程产生的异常全部进 `errors`（core-invariants Invariant 1）；
 * - **销毁后一致性检查**：`destroyed === true` 时，任何非零计数 / 为真的 `taa`、`shadow`
 *   都会列进 `leaks`。宿主按契约在销毁后返回安全值（见 `Scene.getDiagnostics`），
 *   所以真实场景恒 `leaks: []`；一旦采样源不遵守契约（泄漏 / 未清理），这里会把它暴露出来。
 *
 * 字段口径见 {@link SceneDiagnosticsSnapshot} 单项注释。
 */

/** 图元计数（与 G-Buffer / Transparent 的绘制口径一致：`show` 过滤后按 translucent 分流）。 */
export interface ScenePrimitiveCounts {
  /** 可见不透明图元数（`show && !translucent`）。 */
  opaque: number;
  /** 可见半透明图元数（`show && translucent`）。 */
  transparent: number;
}

/** 宿主注入的只读数据源（每个函数只读、无副作用；调用方不得经由它改场景状态）。 */
export interface SceneDiagnosticsSource {
  /** 场景是否已销毁（`destroy()` 首行置位）。 */
  destroyed(): boolean;
  /** 场景是否已完成 `initialize()` 且未销毁。 */
  initialized(): boolean;
  /** `_renderPasses` 数组中仍在册的 pass 数。 */
  renderPasses(): number;
  /** 可见图元计数。 */
  primitives(): ScenePrimitiveCounts;
  /** 实体集合中的实体数。 */
  entities(): number;
  /** 影像层数（`globe.layers`）。 */
  imageryLayers(): number;
  /** 已登记的 LOD 源（3D Tiles / OSGB 瓦片集）数。 */
  tilesets(): number;
  /** 高斯泼溅模型数。 */
  splats(): number;
  /** 已挂载特效数。 */
  effects(): number;
  /** 局部光源数（含未启用项；管理器未创建时 0）。 */
  localLights(): number;
  /** 当前生效的后处理子阶段数（bloom / lensFlare / godRays / fxaa 中 enabled 的个数）。 */
  postProcessStages(): number;
  /** 场景就绪信号的当前等待者数。 */
  readinessWaiters(): number;
  /** 是否存在活的 TAA 控制器实例（不代表 enabled）。 */
  taa(): boolean;
  /** 阴影是否启用（`shadow.enabled`）。 */
  shadow(): boolean;
}

/** `getDiagnostics()` 返回的结构化快照。 */
export interface SceneDiagnosticsSnapshot {
  /** 场景已销毁。销毁后所有计数恒 0、标志恒 false。 */
  destroyed: boolean;
  /** 场景已 `initialize()` 完成且未销毁（initialize 前为 false，不抛）。 */
  initialized: boolean;
  /** 仍在册的渲染 pass 数。 */
  renderPasses: number;
  /** 可见图元计数。 */
  primitives: ScenePrimitiveCounts;
  /** 实体数。 */
  entities: number;
  /** 影像层数。 */
  imageryLayers: number;
  /** 已登记瓦片集（LOD 源）数。 */
  tilesets: number;
  /** 高斯泼溅模型数。 */
  splats: number;
  /** 已挂载特效数。 */
  effects: number;
  /** 局部光源数（管理器未创建 = 0）。 */
  localLights: number;
  /** 生效的后处理子阶段数（总开关关闭时 0）。 */
  postProcessStages: number;
  /** 就绪信号等待者数（`whenReady()` 注册中、尚未决议的数量）。 */
  readinessWaiters: number;
  /** 存在活的 TAA 控制器实例（用户访问过 `scene.taa` 或开过 TAA）。 */
  taa: boolean;
  /** 阴影启用。 */
  shadow: boolean;
  /** 销毁后仍非零的字段名（真实场景恒空；非空 = 采样源存在泄漏或未遵守销毁归零契约）。 */
  leaks: string[];
  /** 采样过程中被兜底的异常（字段名 + 原因；空 = 全部读取正常）。 */
  errors: string[];
}

/** 参与「销毁后必须归零」检查的标量计数字段（顺序即 leaks 的输出顺序）。 */
const NUMERIC_FIELDS = [
  'renderPasses',
  'entities',
  'imageryLayers',
  'tilesets',
  'splats',
  'effects',
  'localLights',
  'postProcessStages',
  'readinessWaiters',
] as const;

type NumericField = (typeof NUMERIC_FIELDS)[number];

/** 非负有限数才算合法计数（NaN / Infinity / 负数 / 非数一律视为非法）。 */
function toCount(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

/** 只有布尔字面量才算合法标志（`undefined` / `1` 等不猜）。 */
function toFlag(value: unknown): boolean | null {
  if (value === true) return true;
  if (value === false) return false;
  return null;
}

/** 异常 → 可读字符串（`errors` 用；永不抛）。 */
function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** 非法采样值的描述（`errors` 用）。 */
function describeValue(value: unknown): string {
  return typeof value === 'string' ? JSON.stringify(value) : String(value);
}

/**
 * 场景诊断采集器。每个宿主持有一个实例（`Scene` 在构造期接线），
 * `snapshot()` 只读采样一次、不缓存、不触发任何惰性资源创建。
 */
export class SceneDiagnostics {
  private readonly _source: SceneDiagnosticsSource;

  /** @param source 宿主的只读采样源。 */
  constructor(source: SceneDiagnosticsSource) {
    this._source = source;
  }

  /**
   * 采样一次并返回快照。任何单项读取失败都只影响该字段（记入 `errors`、给安全值），
   * 本方法**永不抛异常**——`Scene` / `Viewer` 的 `getDiagnostics()` 可在任何生命周期
   * 阶段调用（initialize 前、destroy 后、重复调用）。
   */
  snapshot(): SceneDiagnosticsSnapshot {
    const errors: string[] = [];

    const destroyed = this._readFlag('destroyed', () => this._source.destroyed(), errors);
    const initialized = this._readFlag('initialized', () => this._source.initialized(), errors);
    const renderPasses = this._readCount('renderPasses', () => this._source.renderPasses(), errors);
    const primitives = this._readPrimitives(errors);
    const entities = this._readCount('entities', () => this._source.entities(), errors);
    const imageryLayers = this._readCount('imageryLayers', () => this._source.imageryLayers(), errors);
    const tilesets = this._readCount('tilesets', () => this._source.tilesets(), errors);
    const splats = this._readCount('splats', () => this._source.splats(), errors);
    const effects = this._readCount('effects', () => this._source.effects(), errors);
    const localLights = this._readCount('localLights', () => this._source.localLights(), errors);
    const postProcessStages = this._readCount(
      'postProcessStages', () => this._source.postProcessStages(), errors,
    );
    const readinessWaiters = this._readCount(
      'readinessWaiters', () => this._source.readinessWaiters(), errors,
    );
    const taa = this._readFlag('taa', () => this._source.taa(), errors);
    const shadow = this._readFlag('shadow', () => this._source.shadow(), errors);

    const snapshot: SceneDiagnosticsSnapshot = {
      destroyed,
      initialized,
      renderPasses,
      primitives,
      entities,
      imageryLayers,
      tilesets,
      splats,
      effects,
      localLights,
      postProcessStages,
      readinessWaiters,
      taa,
      shadow,
      leaks: [],
      errors,
    };
    snapshot.leaks = collectLeaks(snapshot, destroyed);
    return snapshot;
  }

  /** 读一个计数字段：抛错 / 非法值 → 0 + errors（不抛）。 */
  private _readCount(field: string, read: () => unknown, errors: string[]): number {
    let value: unknown;
    try {
      value = read();
    } catch (error) {
      errors.push(`${field}: 采样抛错（${describeError(error)}）`);
      return 0;
    }
    const count = toCount(value);
    if (count === null) {
      errors.push(`${field}: 采样值不是有限非负数（${describeValue(value)}）`);
      return 0;
    }
    return count;
  }

  /** 读一个布尔标志：抛错 / 非布尔 → false + errors（不抛）。 */
  private _readFlag(field: string, read: () => unknown, errors: string[]): boolean {
    let value: unknown;
    try {
      value = read();
    } catch (error) {
      errors.push(`${field}: 采样抛错（${describeError(error)}）`);
      return false;
    }
    const flag = toFlag(value);
    if (flag === null) {
      errors.push(`${field}: 采样值不是布尔（${describeValue(value)}）`);
      return false;
    }
    return flag;
  }

  /** 读图元计数（`primitives` 是结构体，两个子项各自守卫）。 */
  private _readPrimitives(errors: string[]): ScenePrimitiveCounts {
    let raw: Partial<ScenePrimitiveCounts> | null | undefined;
    try {
      raw = this._source.primitives();
    } catch (error) {
      errors.push(`primitives: 采样抛错（${describeError(error)}）`);
      return { opaque: 0, transparent: 0 };
    }
    const opaque = toCount(raw?.opaque);
    const transparent = toCount(raw?.transparent);
    if (opaque === null) {
      errors.push(`primitives.opaque: 采样值不是有限非负数（${describeValue(raw?.opaque)}）`);
    }
    if (transparent === null) {
      errors.push(`primitives.transparent: 采样值不是有限非负数（${describeValue(raw?.transparent)}）`);
    }
    return { opaque: opaque ?? 0, transparent: transparent ?? 0 };
  }
}

/**
 * 销毁后一致性检查：`destroyed === true` 时，任何非零计数 / 为真的 `taa`、`shadow`、
 * `initialized` 都视为泄漏（字段名进 `leaks`）。未销毁时恒返回空数组。
 * 读取失败已被兜底成 0/false 的字段不参与判断（错误本身在 `errors` 里）。
 */
function collectLeaks(snapshot: SceneDiagnosticsSnapshot, destroyed: boolean): string[] {
  if (!destroyed) return [];
  const leaks: string[] = [];
  for (const field of NUMERIC_FIELDS) {
    if (snapshot[field as NumericField] !== 0) leaks.push(field);
  }
  if (snapshot.primitives.opaque !== 0) leaks.push('primitives.opaque');
  if (snapshot.primitives.transparent !== 0) leaks.push('primitives.transparent');
  if (snapshot.taa) leaks.push('taa');
  if (snapshot.shadow) leaks.push('shadow');
  if (snapshot.initialized) leaks.push('initialized');
  return leaks;
}
