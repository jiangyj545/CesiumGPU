# 3DTiles 瓦片与内容分派（3DTiles）

3DTiles 调度与集成层指南：tileset.json 树调度（`Tileset3D`）、b3dm/glb
内容分派（解析期扩展名 / data: URI MIME 判定）与 b3dm RTC_CENTER 顶点
平移。**pnts 点云本版不支持**（入队阶段拦截，见第 3 节）。坐标约定统一为
「归一化 ECEF（地球半径 = 1）」，详见[引擎架构](./architecture.md)第 4 节。

## 1. 调度骨架（Tileset3D）

`Tileset3D` 每帧 `update(camera, viewportHeight)` 三段：SSE 树遍历细分 →
并发 8 的内容请求队列（去重 / 近者优先 / 祖先优先）→ REPLACE/ADD 渲染集
状态机 + LRU 两段式延迟销毁。单瓦片失败不炸整树（`stats.failed` 计数 +
30s 重试窗口）。用法见示例
[94_tileset3d](http://localhost:3001/examples/94_tileset3d.html)。

## 2. 内容分派：扩展名与 data: URI 判定

content 类型在**解析期**判定（`TilesetContentLoader.resolveContent`，
`src/tileset/TilesetContentLoader.ts`），不做字节级 magic 嗅探；
**扩展名仅作判定**，识别不出按 GLB 试解析：

- **data: URI 内嵌 content（3DTiles 1.1）**：uri 为 data: URI 时按 MIME
  判定（含 gltf 或空 MIME → glb），取数层按前缀识别直接解码、不发网络请求；
- **扩展名判定**：`.b3dm` → b3dm；`.glb` / `.gltf` → glb；`.pnts` → pnts
  （本版不支持）；其余 → unknown。

| kind | 处理 |
|---|---|
| `b3dm` | `B3dmDecoder.extractGlb` 剥壳（magic 不符抛错 → 计入 `stats.failed`）→ `parseRtcCenter` / 批次表解析 → GLB 组装 `Primitive[]` |
| `glb` | 整包 GLB / glTF（3DTiles 1.1 直 content） |
| `pnts` | **本版不支持**：`console.warn` 一次、计入 `stats.failed`、不发请求（`Tileset3D` 入队阶段拦截） |
| `unknown` | 按 GLB 试解析（`parseGlbBuffer` 对非法容器抛错 → 计入 failed） |

示例：[94_tileset3d](http://localhost:3001/examples/94_tileset3d.html)
（本地自绘数据）；数据由 `node scripts/buildSampleCityTileset.mjs` 生成：
1280 栋白模城市 + 两级 REPLACE LOD + b3dm 批次表（name/height/floors）。
单体化/压平操作见
[106_tilesetEditGizmo](http://localhost:3001/examples/106_tilesetEditGizmo.html)。

## 3. pnts 点云（本版不支持）

`Tileset3D` 在请求入队阶段（`_launchRequests`）拦截 `pnts`：
`console.warn` 一次后记入 `stats.failed`、不发网络请求，且**不再重试**
（与普通瓦片的 30s 失败重试窗口无关）。b3dm/glb 不受影响。点云渲染待
后续版本立项。

## 4. b3dm RTC_CENTER 顶点平移

b3dm FeatureTable 的 `RTC_CENTER`（米制局部平移）由
`B3dmDecoder.parseRtcCenter` 解析（`src/tileset/B3dmDecoder.ts`）：
JSON 数组形态（`[分量数]` = 1 个 VEC3 FLOAT32）与 binary 两种形态都支持，
超界 console.error 后按无 RTC 继续。glTF 顶点在 Y-up 原始坐标系、
yUpFix 之前整体平移——与 CesiumJS 顶点着色器语义一致：

```
world = tileTransform × yUpFix(rotX+90°) × rtcTranslate × nodeMatrix
```

右乘顺序即作用顺序：顶点先经 glTF 节点矩阵，再 RTC 平移，再 Y-up 修正，
最后 tileTransform 归一化上球（根处左乘 1/R 缩放，子级右乘米制矩阵）。
