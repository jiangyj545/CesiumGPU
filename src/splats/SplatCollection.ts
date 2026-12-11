// SplatCollection：场景持有的高斯模型集合（挂到 scene.splats）。
// 版本号只在「集合或任一模型状态变化」时递增，供 SplatPass 的静态相机短路复用：
// add / remove / 模型 show 翻转 / applyModelMatrix() 各递增一次。

import type { SplatModel } from './SplatModel';

/**
 * 高斯模型集合。`scene.splats` 即一个实例；渲染 pass 每帧读 `visible()`，
 * 以 `version` 判断是否需要重新投影。
 */
export class SplatCollection {
  private _models: SplatModel[] = [];
  private _version = 0;

  /** 当前集合中的全部模型（添加顺序；只读类型，调用方不得改写数组）。 */
  get list(): readonly SplatModel[] {
    return this._models;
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

  /** 可渲染的模型：已就绪且 show 为真（新数组，调用方可安全持有）。 */
  visible(): readonly SplatModel[] {
    return this._models.filter((m) => m.isReady && m.show);
  }

  /** 销毁集合中的全部模型（GPU 缓冲随模型一并释放）。 */
  destroy(): void {
    for (const model of this._models.slice()) model.destroy();
    this._models = [];
  }

  /** 内部：模型状态变化时递增版本（由 SplatModel 经 _attach 回调）。 */
  _touch(): void {
    this._version++;
  }
}
