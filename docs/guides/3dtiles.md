# 3DTiles 瓦片与内容分派（3DTiles）

3DTiles 调度与集成层指南：tileset.json 树调度（`Tileset3D`）、b3dm/glb/pnts/i3dm/cmpt
内容分派（解析期扩展名 / data: URI MIME 判定 + 取数后字节 magic 判定）、b3dm RTC_CENTER
顶点平移、3D Tiles 1.1 多内容 `contents[]` 与隐式瓦片（implicit tiling + subtree）、
以及 glTF 压缩资产（Draco / meshopt / sparse）。坐标约定统一为「归一化 ECEF（地球半径 = 1）」，
详见[引擎架构](./architecture.md)第 4 节。

## 1. 调度骨架（Tileset3D）

`Tileset3D` 每帧 `update(camera, viewportHeight)` 三段：SSE 树遍历细分 →
并发 8 的内容请求队列（去重 / 近者优先 / 祖先优先）→ REPLACE/ADD 渲染集
状态机 + LRU 两段式延迟销毁。单瓦片失败不炸整树（`stats.failed` 计数 +
30s 重试窗口）。用法见示例
[94_tileset3d](http://localhost:3000/examples/94_tileset3d.html)。

## 2. 内容分派：扩展名与字节 magic

content 类型先在**解析期**按扩展名 / data: URI MIME 判定（`TilesetContentLoader`）：
`.b3dm` → b3dm；`.glb` / `.gltf` → glb；`.pnts` → pnts；`.i3dm` → i3dm；`.cmpt` → cmpt；
其余 → unknown。取数后 `TilesetPrimitive.loadTileContent` 再按载荷前 4 字节 magic
（`b3dm` / `glTF` / `pnts` / `i3dm` / `cmpt`）分派，magic 不符时回退扩展名语义。
data: URI 内嵌 content（3D Tiles 1.1）按 MIME 判定（含 gltf 或空 MIME → glb），
取数层按前缀识别直接解码、不发网络请求。

tileset 级 `extensionsRequired` 门禁（`checkTilesetExtensions`）：白名单
`3DTILES_implicit_tiling`、`3DTILES_multiple_contents`、`3DTILES_content_gltf`；
required 中含白名单之外的扩展时抛错并列出扩展名，`extensionsUsed` 仅 warn。
glTF 侧扩展门禁见第 5 节。

| kind | 处理 |
|---|---|
| `b3dm` | `B3dmDecoder.extractGlb` 剥壳（头布局自动探测见第 4 节）→ `parseRtcCenter` / 批次表解析 → GLB 组装 `Primitive[]` |
| `glb` | 整包 GLB / glTF（3DTiles 1.1 直 content） |
| `pnts` | `parsePnts` 解码（`POSITION` / `POSITION_QUANTIZED` / `RGB`·`RGBA`·`RGB565`·`CONSTANT_RGBA` / `RTC_CENTER` / `BATCH_ID`）→ `PointCloudBatch` → `PointCloudPass`（quad instancing，只读重挂 G-Buffer 深度、深度测试 + alpha 混合）；逐点 GPU 拾取暂不支持（W2） |
| `i3dm` | `parseI3dm`（规范：`gltfFormat` 0 = 外链 URI，1 = 内嵌 GLB；实例 TRS / `NORMAL_UP`·`NORMAL_RIGHT` / `RTC_CENTER` / `BATCH_ID`）→ 每个实例烘焙到 `Primitive`（单瓦片上限 2,000,000 顶点，超出 warn 并截断）；实例 batchId 进入 feature 拾取 |
| `cmpt` | `parseCmpt` 递归展开内瓦片（无 8 B 前缀，按内瓦片头 `byteLength` 切片；嵌套深度上限 4）并合并 primitives / 点云批次 |
| `unknown` | 按 GLB 试解析（`parseGlbBuffer` 对非法容器抛错 → 计入 failed） |

**多内容 `contents[]`**：3D Tiles 1.1 一条瓦片可带多条 content，全部驻留才算 loaded；
`node.content` 仍指向第一条（兼容旧调用）。`Tileset3DOptions` 新增 `pointSizePx`
（默认 2）与 `pointAttenuation`（默认 false）。

示例：[94_tileset3d](http://localhost:3000/examples/94_tileset3d.html)
（本地自绘数据）；数据由 `node scripts/buildSampleCityTileset.mjs` 生成：
1280 栋白模城市 + 两级 REPLACE LOD + b3dm 批次表（name/height/floors）。
单体化/压平操作见
[106_tilesetEditGizmo](http://localhost:3000/examples/106_tilesetEditGizmo.html)。

## 3. 隐式瓦片（implicit tiling + subtree）

- tileset.json 的 `implicitTiling`（`QUADTREE` / `OCTREE`、`subtreeLevels`、`availableLevels`、
  tileset 模板 `{level}/{x}/{y}[/{z}]`、subtrees 模板）解析为 `TileNode.implicit`。
- 细分需要子节点时惰性请求子树：`loadSubtree` → `decodeSubtree`（二进制 `subt` 或 JSON；
  可用性位流 LSB 位序、constant、外链 buffer 预取）→ `expandImplicitSubtree` 按 Morton 序 +
  层偏移展开 child 节点；子树最末层按 `childSubtreeAvailability` 生成子树根占位节点，
  再细分时取下一棵子树。
- 子树请求失败计入 `stats.failed` 并 30 s 不重发；未就绪期间该节点按叶子渲染。
- 限制：3D Tiles 1.1 metadata 不被调度链路消费（W3 起提供独立只读解析器
  `readTilesetMetadata`，见第 6 节）；subtree 外链 buffer 不走 `urlDecorator`。

## 4. b3dm 头布局与 RTC_CENTER

b3dm 头（28 字节）按官方规范：`magic@0 / version@4 / byteLength@8 /
featureTableJSONByteLength@12 / featureTableBinaryByteLength@16 /
batchTableJSONByteLength@20 / batchTableBinaryByteLength@24`（**无 gltfFormat**）。
仓库早期样例数据使用过非标布局（`ftJson@8 … btBin@20 / gltfFormat@24`），
`detectB3dmLayout` 先按规范校验（byteLength 范围 + 四段表不越界 + glbOffset 处 4 字节为
`glTF` magic + 特征表 JSON 可解析/为空），不通过再按旧布局尝试；两者都不成立抛
`unrecognized b3dm header layout`。`byteLength` 与实际长度不符只 warn 一次并按实际长度处理；
`extractGlb` 按 GLB 头 length 字段裁掉瓦片尾部 0 填充。
已提交的 `public/data/tilesets/sample-city` 瓦片仍是旧布局（兼容路径可读）；
`scripts/buildSampleCityTileset.mjs` 已改为输出规范布局（`byteLength@8`、表 8 字节对齐）。

b3dm FeatureTable 的 `RTC_CENTER`（米制局部平移）由 `B3dmDecoder.parseRtcCenter` 解析：
JSON 内联、binary 引用与旧 `[分量数]` 写法都支持，超界 console.error 后按无 RTC 继续。
glTF 顶点在 Y-up 原始坐标系、yUpFix 之前整体平移——与 CesiumJS 顶点着色器语义一致：

```
world = tileTransform × yUpFix(rotX+90°) × rtcTranslate × nodeMatrix
```

右乘顺序即作用顺序：顶点先经 glTF 节点矩阵，再 RTC 平移，再 Y-up 修正，
最后 tileTransform 归一化上球（根处左乘 1/R 缩放，子级右乘米制矩阵）。

## 5. glTF 资产兼容（Draco / meshopt / sparse）

- 扩展白名单：`KHR_texture_basisu`、`KHR_draco_mesh_compression`、`EXT_meshopt_compression`、
  `KHR_mesh_quantization`；`extensionsRequired` 含白名单之外的扩展仍抛错并列名，
  `extensionsUsed` 不含白名单仅 warn。
- **Draco**（`KHR_draco_mesh_compression`）：内置 `draco3dgltf` 1.5.9（Apache-2.0）；
  wasm 随库产物以 `./assets/draco_decoder_gltf-<hash>.wasm` 相对库文件加载（子路径部署安全）。
  可用 `configureDracoDecoder({ wasmUrl | wasmBinary })` 覆盖（Node / 测试 / 自定义部署）；
  仅在遇到 Draco 图元时惰性初始化，未配置时抛带指引的错误（单瓦片计 failed，不静默）。
- **meshopt**（`EXT_meshopt_compression`）：内置 `meshoptimizer` 1.3.0（MIT，wasm 内嵌单文件
  ESM，零额外资产）。
- **sparse accessor**（基底 bufferView 可缺省 = 零填充）、**TRIANGLE_STRIP / TRIANGLE_FAN**
  转三角形列表、`KHR_mesh_quantization` 放行。
- 仍不支持：蒙皮 / 形变目标（节点 TRS 动画已支持，见 [PBR 材质与色彩管线](./pbr.md)）、
  `KHR_materials_*`（仅 `KHR_materials_unlit` 支持）、Draco 点云模式、`3DTILES_draco_point_compression`。

## 6. 元数据只读解析与 Cesium ion 资源入口（W3）

### TilesetMetadata：3D Tiles 1.1 metadata 只读解析

`readTilesetMetadata(tilesetJson)` 从 tileset.json 对象解析 3D Tiles 1.1 核心 metadata 与 1.0 `3DTILES_metadata` 扩展（1.1 优先、回退 1.0），返回只读结构：

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | `MetadataSchema \| null` | `{ id?, name?, version?, description?, classes, enums }`：classes 为属性定义模板，enums 为命名整数枚举 |
| `metadata` | `TileMetadataEntity \| null` | tileset 级实体（只读视图 `{ classId, properties }`，`properties` 按 JSON 原样保留） |
| `propertyTables` | `MetadataPropertyTable[]` | JSON 内联属性表（`classId` / `count` / `properties` / `skippedPropertyIds`） |
| `warnings` | `string[]` | 非致命问题（`schemaUri` 外链 / 二进制属性跳过 / 结构非法） |

```typescript
import { readTilesetMetadata } from 'cesiumgpu';

const meta = readTilesetMetadata(tilesetJson);   // 永不抛错：结构错误降级为 warnings
meta.schema?.classes['building'];                // MetadataClass（property 定义表）
meta.metadata?.classId;                          // 例：'tileset'
meta.propertyTables[0]?.skippedPropertyIds;      // 因二进制引用被跳过的属性 ID
```

- **只读约定**：不参与渲染 / 调度 / 样式，错误不阻断 tileset 加载。独立的 `parseMetadataSchema` / `parseMetadataEntity` / `parsePropertyTable` 保留抛错语义；`readInlineMetadataEntity` 读取 tile / content 级 JSON 内联实体（1.1 核心 `metadata` 优先，回退 1.0 扩展）。
- **已知限制**：`schemaUri` 外链不拉取（只解析内联 schema）；`propertyTables` 只认 JSON 内联 `values`（逐实体数组）与 `value`（全体常量），带 `bufferView` / `arrayOffsets` / `stringOffsets` 的二进制形态跳过（W4）。

### IonResource：Cesium ion 资产端点

`IonResource.fromAssetId(assetId, { accessToken, server?, headers? })` 调 `GET {server}/v1/assets/{id}/endpoint?access_token=…`（默认 `ION_DEFAULT_SERVER = 'https://api.cesium.com/'`）解析端点，产出可直接喂给 `Tileset3D` 的资源：

```typescript
import { IonResource, Tileset3D } from 'cesiumgpu';

const resource = await IonResource.fromAssetId(12345, {
  accessToken: token,              // 必填
  // server / headers 可选
});
resource.url;                      // 资产访问 URL（= endpoint.url）
resource.type;                     // '3DTILES' | 'TERRAIN' | 'IMAGERY'（未知类型原样保留）
resource.attributions;             // [{ html, showOnScreen }]

const tileset = new Tileset3D({ ...resource.toTilesetOptions(), scene });
// toTilesetOptions()：endpoint.accessToken 存在 → { url, headers: { Authorization: 'Bearer …' } }；公开资产 → { url }
```

- **密钥脱敏**：`accessToken` 只用于端点请求 URL；错误文案经 `redactToken` 脱敏（不含密钥）；空 / 空白串在发请求前抛错（`fetch` 零调用）。
- `buildIonEndpointUrl(server, assetId, accessToken)` 与 `parseIonEndpoint(json)` 为纯函数（node 可测）。
- 已知限制：端点的 `options` 额外字段不消费；资源只读、无缓存（每次 `fromAssetId` 都请求端点）；T10「Draco 点云压缩」评估结论为**不做**（`draco3dgltf` 解码器只出网格），不在支持范围（见第 5 节）。
