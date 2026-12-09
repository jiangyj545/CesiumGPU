/**
 * 可被全局 SSE 缩放系数下发的选层源（自动画质用）。
 *
 * 谁是扇出点、谁是消费者：
 * - 地形层（TerrainLayer）与影像层（ImageryLayer，含合成层）挂在 Globe 下，由
 *   `Globe.sseScale` 统一下发——Globe 是它们的唯一扇出点，不经过 Scene 的注册表；
 * - 页面自建的 3D Tiles（Tileset3D）/ OSGB（OsgbTileset）不归 Globe 管：构造时经
 *   `Scene.registerLodSource` 自登记、`destroy()` 时经 `Scene.unregisterLodSource`
 *   注销，自动画质运行时（AutoQualityRuntime）遍历注册表统一分发系数。
 *
 * 本模块不 import 任何东西：被上述各模块以 `import type` 引入，只提供结构化类型
 * （都有 `setSseScale(v)` 即满足），不产生运行时依赖，也不会形成模块环。
 */
export interface SseScaledSource {
  /** 设定全局 SSE 缩放系数（> 1 选更粗；1 = 构造期阈值）。非有限或 ≤ 0 抛 RangeError。 */
  setSseScale(v: number): void;
}
