// SplatCollection：场景持有的高斯模型集合（挂到 scene.splats）。
// 版本号只在「集合或任一模型状态变化」时递增，供 SplatPass 的静态相机短路复用：
// add / remove / 模型 show 翻转 / applyModelMatrix() 各递增一次。
// 分块层（SplatLayer）可挂到集合上：SplatPass 每帧在 visible() 之前调用 update()，
// 让层按相机选块并翻转块模型 show；层自身不改集合版本，只有块集变化时由模型操作递增。

import type { Camera } from '../scene/Camera';
import type { SplatModel } from './SplatModel';
import type { SplatViewport } from './SplatTileSelector';

export type { SplatViewport } from './SplatTileSelector';

/** 可挂接到集合的分块层（SplatLayer 满足；结构类型，集合不反向依赖层实现）。 */
export interface SplatLayerLike {
  /** 每帧（绘制缓冲尺寸变化或相机变化）由集合统一调用。 */
  update(camera: Camera, viewport: SplatViewport): void;
  /** 集合整体销毁时级联销毁（可选；层实现须幂等）。 */
  destroy?(): void;
}

/**
 * 高斯模型集合。`scene.splats` 即一个实例；渲染 pass 每帧读 `visible()`，
 * 以 `version` 判断是否需要重新投影。
 */
export class SplatCollection {
  private _models: SplatModel[] = [];
  private _layers: SplatLayerLike[] = [];
  private _version = 0;

  /** 当前集合中的全部模型（添加顺序；只读类型，调用方不得改写数组）。 */
  get list(): readonly SplatModel[] {
    return this._models;
  }

  /** 当前挂接的分块层（添加顺序；只读类型）。 */
  get layers(): readonly SplatLayerLike[] {
    return this._layers;
  }

  /** 状态版本号：集合或任一模型可见性 / 变换变化时递增。 */
  get version(): number {
    return this._version;
  }

  /** 加入模型（重复加入是空操作）；返回传入的模型以便链式使用。 */
  add(model: SplatModel): SplatModel {
    if (this._models.includes(model)) return model;
    // 模型拿回调自行上报 show 翻转 / applyModelMatrix。
    model._attach(() => this._touch());
    this._models.push(model);
    this._version++;
    return model;
  }

  /** 移出模型；不在集合中返回 false。 */
  remove(model: SplatModel): boolean {
    const index = this._models.indexOf(model);
    if (index < 0) return false;
    this._models.splice(index, 1);
    model._detach();
    this._version++;
    return true;
  }

  /** 挂接分块层（重复挂接是空操作）；返回传入的层。 */
  addLayer(layer: SplatLayerLike): SplatLayerLike {
    if (!this._layers.includes(layer)) this._layers.push(layer);
    return layer;
  }

  /** 摘除分块层；不在集合中返回 false。 */
  removeLayer(layer: SplatLayerLike): boolean {
    const index = this._layers.indexOf(layer);
    if (index < 0) return false;
    this._layers.splice(index, 1);
    return true;
  }

  /**
   * 每帧驱动全部已挂接的分块层（SplatPass 在 `visible()` 之前调用；相机 / 视口变化或
   * 集合内容变化时层自行决定是否重新选块）。迭代副本，层在 update 内增删层也安全。
   */
  update(camera: Camera, viewport: SplatViewport): void {
    for (const layer of this._layers.slice()) layer.update(camera, viewport);
  }

  /** 可渲染的模型：已就绪且 show 为真（新数组，调用方可安全持有）。 */
  visible(): readonly SplatModel[] {
    return this._models.filter((m) => m.isReady && m.show);
  }

  /** 销毁挂接的层与集合中的全部模型（GPU 缓冲随模型一并释放）。 */
  destroy(): void {
    for (const layer of this._layers.slice()) layer.destroy?.();
    this._layers = [];
    for (const model of this._models.slice()) model.destroy();
    this._models = [];
  }

  /** 内部：模型状态变化时递增版本（由 SplatModel 经 _attach 回调）。 */
  _touch(): void {
    this._version++;
  }
}
