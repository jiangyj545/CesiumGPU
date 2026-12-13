# 场景就绪信号（Readiness）

`scene.whenReady()` 等「首屏真的稳了」再截图 / 采集 / 对拍，替代固定 `sleep(8~15s)`。
它读的是引擎已有的量化信号（影像完成度、TAA 收敛帧），不是「画面看起来不动」。

## 1. 30 秒上手

```js
const result = await viewer.scene.whenReady({ timeoutMs: 20000 });
if (result.ready) {
  console.log('首屏就绪，用时', result.waitedMs, 'ms，剩余瓦片', result.pendingTiles);
}
```

- Promise **永不 reject**：超时、场景已销毁、流送停滞都通过结果对象表达。
  引擎内部读取数据源出错时同样不 reject、也不让渲染帧抛错——按「未就绪」处理，同一条错误消息
  只告警一次（按消息去重，最多记住 16 条），等待者最终以 `stalled` / `timedOut` 返回。
- 可重复调用；每次独立计时、独立计稳定帧。
- 按需渲染（`new Viewer(el, { requestRenderMode: true })`）下，没人要帧时瓦片传不完，
  信号会**自己请求帧**（泵），直到就绪 / 超时 / 停滞。

## 2. 判据（`ready` 何时为真）

每提交一个渲染帧采样一次（采样点在 `Scene.render()` 的 `ctx.submit` 之后；`temporal:false` 的
传感器帧只计入 `framesRendered`，不采样、不解锁）：

| 项 | 判据 | 是否缺省纳入 |
|---|---|---|
| 已出过帧 | `framesRendered >= 1` 且场景已 `initialize()` | 必含 |
| 影像 | `globe.layers.renderLayer.completeness.settled`（单层 = 该层；≥2 可见层 = 合成层） | 必含 |
| 地形 | `inFlightRequests === 0` 且 `pendingModifierNotifications === 0` 且渲染集里 `ancestorLevels > 0` 的瓦片数为 0 | `includeTerrain: true` |
| 3D Tiles / OSGB | 已登记 LOD 源的 `stats.requested` 之和为 0 | `includeTilesets: true` |
| TAA | `!taa.enabled || !taa.needsMoreFrames()` | `includeTaa`，缺省 true |
| 稳定帧 | 上述项**连续** `stableFrames` 帧都满足（防上传 / 选层在帧间闪一下即判完成） | 缺省 2 |

无可见影像层时（`renderLayer === null`）影像判据视为满足；`tilesets` 只统计带数值
`stats.requested` 的已登记 LOD 源（没有该字段的登记源不计入 `tracked` / `requested`）。

## 3. 选项（`SceneReadyOptions`）

| 字段 | 缺省 | 含义 |
|---|---|---|
| `timeoutMs` | `15000` | 超时（墙钟毫秒），夹到 `[0, 2147483647]`：`Infinity` 及超过上限的值取上限（不是静默换缺省——`setTimeout` 超过 32 位上限会溢出成立即触发）；`undefined` / `NaN` 用缺省；负值取 0。到点返回 `timedOut: true`，不抛错。后台标签页 rAF 暂停时最终就是超时——正确表达。 |
| `stableFrames` | `2` | 需要连续满足判据的渲染帧数（最小 1）。 |
| `stallMs` | `5000` | 距上次「进度签名」（fallback / missing / inFlight / pendingUploads / drapePending / 地形在途等）变化超过该值 → `stalled: true` 并停泵；`0` = 关闭停滞检测。**只差 TAA 收敛帧时不判停滞**（相机持续运动会一直不收敛，那不是流送停滞；一直动到头按 `timeoutMs` 超时）。 |
| `includeTerrain` | `false` | 把地形网格纳入判据。 |
| `includeTilesets` | `false` | 把已登记 3D Tiles / OSGB 的在途请求纳入判据（调用方仍应自己 `await tileset.ready()`，本信号只等**在途请求**）。 |
| `includeTaa` | `true` | 等 TAA 收敛帧（相机飞行中每帧都在失效，飞行结束前不会就绪——语义正确）。 |

## 4. 结果字段（`SceneReadyResult`）

| 字段 | 含义 |
|---|---|
| `ready` | 判据全满足且连续 `stableFrames` 帧稳定。 |
| `timedOut` | 到 `timeoutMs` 仍未就绪。 |
| `destroyed` | 场景在等待期间被 `destroy()`，或调用时已销毁。 |
| `stalled` | 进度停滞超过 `stallMs`（如顶行黑瓦视野 `settled` 永不成立）。 |
| `pendingTiles` | `影像 fallback + missing`（renderLayer）+ `地形 fallbackTiles`（纳入时）+ `瓦片集 requested`（纳入时）。**不含在途请求**：在途数见 `imagery.inFlight` / `imagery.pendingUploads` / `terrain.inFlight`——下载很多、一块都没凑数时 `pendingTiles` 仍是 0，判「未就绪」要看 `ready` 而不是它。 |
| `framesRendered` | Scene 已提交的渲染帧总数（含 `temporal:false` 的传感器帧）。 |
| `waitedMs` | 从调用到返回的墙钟毫秒。 |
| `imagery` | `{ settled, selected, own, fallback, missing, inFlight, pendingUploads, drapePending, failed }`。 |
| `terrain` | `{ attached, settled, inFlight, fallbackTiles, pendingNotifications }`；未挂地形时 `attached:false, settled:true`。 |
| `tilesets` | `{ tracked, requested, settled }`。 |
| `taa` | `{ enabled, needsMoreFrames, contentAge, settleFrames }`。 |

**只读快照** `scene.readiness`：与结果同结构，但 `ready` 是「此刻判据全满足」的即时判定
（不要求稳定帧）、`waitedMs = 0`；**不发请求帧、不注册等待者**，适合 HUD / 诊断轮询。
「只读」的准确范围：采样只读各计数器（不刷新纹理缓存的 LRU 统计），不发渲染命令、不创建
GPU 资源。唯一的例外是读 `globe.layers.renderLayer`：**≥2 个可见影像层时**，可见层刚增删 /
切换 `show` / 调栈序后的首次读取会像下一帧渲染一样惰性重建合成层——新建的是纯 CPU 对象
（不创建 GPU 资源），旧合成层随之销毁、释放它的纹理（下一帧渲染本来也会做）——只是时点最多
提前一帧。

## 5. 不含项（不会等这些）

- 3D Tiles / OSGB **内容**、地形网格——除非显式 `includeTilesets` / `includeTerrain`（快照里仍有 `terrain` / `tilesets` 让调用方知道「没等」）；
- 特效 / 粒子 / 天气、`CallbackProperty` 动态实体、太阳与时钟推进（动画类永不「静」）；
- 模型（GLTF / SPZ）加载——调用方自己 `await model.readyPromise`；
- 隐藏影像层的预热、失败冷却中的瓦片（后者会让 `settled` 永不成立，见第 6 节）；
- TAA 历史积满（`contentAge` 只上报、不等待；等满收益小）。

## 6. 按需渲染与 `stalled`

按需渲染下，静止场景会跳过 `Scene.render()`；而位图上传只在
`globe.update → ImageryLayer._flushUploads` 里发生。没有新帧时，取回的位图永远排在
上传队列里，`completeness.settled` 永不成立。因此：

- `whenReady()` 注册即请求一帧；此后每个渲染帧在「仍未就绪」时再请求下一帧（泵）。
- 进度签名连续 `stallMs` 不变 → 返回 `stalled: true` 并**停止泵帧**（避免为失败冷却空转 60 FPS）。
  已知会进入此分支的视野：天地图顶行「整张黑」瓦片（`ImageryLayer.completeness` 的 JSDoc 已注明
  `settled` 永不成立）。
- 只差 TAA 收敛帧（影像 / 地形 / 瓦片集都已到位）时**不判停滞**：TAA 自有催帧，相机持续运动
  期间每帧都在失效，停下来才收敛；这期间继续泵帧等它收敛，一直动到头则按 `timeoutMs` 超时返回。
- 泵帧只置渲染调度器的脏位，不改任何绘制命令；非按需渲染模式下该脏位无人消费，逐像素零影响。

## 7. 示例：01_imagery 控制台

```js
// 页面加载后（viewer 已初始化）
const r = await viewer.scene.whenReady({ timeoutMs: 30000 });
console.table({
  ready: r.ready, waitedMs: r.waitedMs, pending: r.pendingTiles,
  fallback: r.imagery.fallback, uploads: r.imagery.pendingUploads,
});

// 换机位后再等一次（可重复调用）
viewer.camera.setView({ destination: { lon: 110.9, lat: 32.1, height: 24000 } });
const r2 = await viewer.scene.whenReady({ timeoutMs: 20000, includeTerrain: true });
```

## 相关文档

- [影像瓦片体系](./imagery.md) — `completeness` / 图层栈（判据的影像来源）
- [时域抗锯齿（TAA）](./taa.md) — `settleFrames` / 按需渲染收敛尾帧
- [引擎架构](./architecture.md) — 就绪信号在管线之外
