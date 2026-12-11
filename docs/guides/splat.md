# 3D 高斯泼溅（3D Gaussian Splatting）

`scene.splats` / `SplatModel` 是本引擎的 3DGS 渲染入口：把训练得到的几十万个带颜色、
不透明度、各向异性尺度与旋转的「高斯椭球」在 GPU 上逐帧投影、排序、叠加，得到可自由
视角浏览的实景重建。缺省不加载任何模型；**没有可见模型时 `SplatPass` 不创建 GPU 资源、
对命令编码器零调用**（`src/scene/passes/SplatPass.ts:227-232`）。

约定：

- 坐标统一「归一化 ECEF（地球半径 = 1）」，与其它指南一致。`modelMatrix` 把源文件局部
  坐标映射到归一化世界；`scale` 是附带的均匀乘子，单位是「归一化单位 / 数据单位」
  （`src/splats/SplatModel.ts:2-4`）。
- `scale = 1 / Camera.EARTH_SCALE` 表示「1 数据单位 = 1 米」，也是缺省值
  （`src/splats/SplatModel.ts:165`）。想完全按源文件单位摆放就显式传 `scale: 1`。
- 源文件颜色是训练时的显示色（sRGB）。只有「线性颜色目标 + 下游做色调映射」时才转成
  线性再混合（`src/scene/passes/SplatPass.ts:258-261`、
  `src/shaders/SplatDrawShader.ts:207-221`）。

## 0. 大白话解释

- **高斯泼溅是什么**：不是网格、也不是点云。场景被拟合成一大堆半透明的「椭球颜料点」，
  每个点有自己的位置、大小、朝向、颜色和透明度。渲染时把每个椭球投到屏幕上，按离相机
  由远到近叠上去，就拼出照片级的实景。
- **为什么不能当模型用**：高斯只负责「看起来像」，没有表面、没有法线、不参与光照和阴影，
  也拾取不到单个高斯。它适合展示「扫出来的一段实景」，不适合当作可交互的实体几何。
- **每帧都要重排**：半透明叠加必须从远到近。相机一转，顺序就变，所以每帧都在 GPU 上
  重新投影、压缩、排序、绘制，不回读 CPU。
- **SPZ 与 PLY**：PLY 是未压缩的标准交换格式；SPZ 是压缩格式（gzip 容器，体积通常可达
  PLY 的约十分之一，本样例约 1/3.2）。同一个场景两种都能装，但**缺省朝向不同**（见第 4 节）。

| 术语 | 含义 |
|---|---|
| 3DGS / 高斯泼溅 | 3D Gaussian Splatting：用各向异性高斯椭球集合表达场景的新视角合成方法 |
| 高斯（splat） | 一个带位置、尺度、旋转、颜色（球谐）、不透明度的椭球 |
| 球谐（SH） | Spherical Harmonics：随视角变化的颜色系数；阶数越高方向相关颜色越丰富 |
| SPZ | Niantic 的压缩高斯格式，本引擎支持 gzip 容器 v1–v4 |
| PLY | 标准 3DGS 交换格式，本引擎支持 ascii 与 binary_little_endian |
| RUB / RDF | 源文件坐标系：RUB = x 右、y 上、z 后；RDF = x 右、y 下、z 前（相机约定） |
| EWA 投影 | 把三维高斯协方差投影成屏幕空间椭圆的解析方法 |
| 基数排序（radix sort） | 按整数键分趟排序；本引擎 24 位键 = 3 趟 × 8 位，全在 GPU 上 |
| 间接绘制（indirect draw） | 绘制参数由 GPU 内核写进缓冲，CPU 不读回 |
| 预乘 over | 片元输出 `(rgb·α, α)`，混合用 `one / one-minus-src-alpha` |
| G-Buffer | 延迟渲染的几何缓冲；本引擎的深度纹理供高斯只读测试 |
| RTC | 相机相对坐标；高斯位置也按「模型原点相对相机」组合，避免大坐标丢精度 |
| TAA | 时域抗锯齿；高斯画在 TAA resolve 之前，因此会进入历史 |

## 1. 一句话定位与适用场景

**一句话**：加载一份 3DGS 重建（`.spz` / `.ply`），按站点摆到地球上，让用户自由环绕观看。

适合：

- 用手机 / 相机扫描出来的单个场景（雕塑、围巾、设备、室内一角）做展示。
- 需要照片级真实感、但不要求碰撞、拾取、光照交互的浏览页。
- 与地形 / 影像叠加，把重建物摆在地球表面的指定经纬度。

不适合：

- 当成实体模型做裁剪、拾取、阴影投射或受光着色（见第 7 节）。
- 超大场景的 LoD / 流式 / 分页浏览：本波不做，所有可见高斯全量常驻并每帧重排。
- 点云：只有 `x/y/z/rgb` 的点云 PLY 不满足 3DGS 必需属性，会直接报错。

## 2. 最小用法

```js
import { SplatModel, Matrix4, Transforms, Cartesian3, Camera } from 'cesiumgpu';

const site = Cartesian3.fromDegrees(116.3868, 40.0025, 2.6);
const enu = Transforms.eastNorthUpToFixedFrame(site); // 归一化 ECEF 的 ENU 帧
const yUpFix = Matrix4.fromRotationX(Math.PI / 2);    // 数据 +y（上）→ 局部 +z（天顶）

const model = await SplatModel.fromUrlAsync({
  url: '/data/splats/scarf_v3.spz',
  scene: viewer.scene,
  modelMatrix: Matrix4.multiply(enu, yUpFix, new Matrix4()),
  scale: 1 / Camera.EARTH_SCALE, // 1 数据单位 = 1 米（缺省值，可省略）
  show: true,
});
await model.readyPromise; // fromUrlAsync 已返回同一个 promise，二选一

model.show = false;       // 下一帧起不参与投影 / 排序 / 绘制
model.show = true;
model.applyModelMatrix(); // 外部改写 modelMatrix 后必须调用
model.destroy();          // 释放 GPU 缓冲并移出 scene.splats（幂等）
```

要点：

- **模型会自己加入 `scene.splats`**，不需要手动 `add`（`SplatModel.ts:269-274`）。
- 已有字节时用 `SplatModel.fromBufferAsync({ buffer, fileName, scene, ... })`；
  `fileName` 只用于格式识别的扩展名回退与报错（`SplatModel.ts:177-182`、
  `SplatLoader.ts:27-37`）。
- 解析失败、格式不支持、缓冲超上限都会 reject / throw，不会静默画空
  （`SplatLoader.ts:51-54`、`SplatModel.ts:99-104`）。
- 同一场景可以加载多个模型；它们共用同一逐帧投影 / 排序 / 绘制阶段（投影按 262,144
  高斯分块 dispatch；`SplatPass.ts:308-320`）。
- 销毁后再调用 `applyModelMatrix()` / `destroy()` 是安全的空操作
  （`SplatModel.ts:216-234`）。

## 3. API 表

### 3.1 `SplatModelOptions`

| 字段 | 类型 | 缺省 | 说明 |
|---|---|---|---|
| `url` | `string` | — | `.spz` / `.ply` 地址；`fromUrlAsync` 必填 |
| `buffer` | `ArrayBuffer` | — | 已拿到的文件字节；`fromBufferAsync` 必填 |
| `fileName` | `string` | — | 仅 buffer 路径：格式扩展名回退与报错提示 |
| `scene` | `SplatSceneHost` | 必填 | 传 `viewer.scene`；模型自动加入 `scene.splats` |
| `modelMatrix` | `Matrix4` | 单位阵 | 源局部坐标 → 归一化世界；渲染取线性 3×3 与平移列 |
| `scale` | `number` | `1 / Camera.EARTH_SCALE` | 均匀缩放；缺省 1 数据单位 = 1 米 |
| `axis` | `'auto' \| 'y-up' \| 'y-down'` | `'auto'` | `auto`：SPZ 按文件记录（无记录 = RUB）、PLY 按 RDF；显式值覆盖文件 |
| `maxShDegree` | `0 \| 1 \| 2 \| 3 \| 4` | `min(文件阶数, 3)` | 球谐阶封顶；`0` = 只用直流项 |
| `show` | `boolean` | `true` | 初始可见性 |

### 3.2 `SplatModel`

| 成员 | 说明 |
|---|---|
| `static fromUrlAsync(options)` | 加载并返回 `Promise<SplatModel>`；缺 `url` 直接 reject |
| `static fromBufferAsync(options)` | 从 `ArrayBuffer` 加载；缺 `buffer` 直接 reject |
| `readyPromise` | 就绪 promise，解析为模型自身 |
| `isReady` | 解码 + 上传完成且未销毁 |
| `show`（get/set） | 可见性；翻转会递增集合版本并通知 TAA |
| `splatCount` | 高斯个数（未就绪 / 销毁后为 0） |
| `data` | 解码后的 `SplatData`（未就绪为 `null`） |
| `gpu` | 分块 GPU 缓冲（只读视图；调用方不要改写） |
| `modelMatrix` | 可外部改写；改完调用 `applyModelMatrix()` |
| `scale`（只读） | 构造时的均匀缩放 |
| `axisFix`（只读） | 3×3 行主序朝向修正矩阵 |
| `applyModelMatrix()` | 通知集合版本递增与 TAA 内容变化 |
| `destroy()` | 释放 GPU 分块缓冲、移出集合、通知 TAA；幂等 |

### 3.3 `SplatCollection`（`scene.splats`）

| 成员 | 说明 |
|---|---|
| `list` | 当前全部模型（添加顺序，只读） |
| `version` | 状态版本号：add / remove / `show` 翻转 / `applyModelMatrix()` 时递增 |
| `add(model)` | 加入模型（重复加入是空操作），返回传入模型 |
| `remove(model)` | 移出模型；不在集合中返回 `false` |
| `visible()` | 已就绪且 `show` 为真的模型新数组 |
| `destroy()` | 销毁集合中的全部模型（GPU 缓冲随模型释放） |

### 3.4 `SplatData`

| 字段 | 类型 | 说明 |
|---|---|---|
| `count` | `number` | 高斯个数 |
| `maxShDegree` | `0..4` | 实际载入的球谐阶（已按 `maxShDegree` 封顶） |
| `statics` | `Float32Array` | 每高斯 16 个 f32：`pos.xyz, opacity, scale.xyz, 0, rot.xyzw(已归一), rgb, 0` |
| `sh` | `Uint32Array` | 球谐 f16 打包字流；每高斯字数见 `SPLAT_SH_WORDS`（阶 0/1/2/3/4 → 0/8/12/24/36） |
| `center` | `[number, number, number]` | 源数据包围盒中心（数据单位；位置已减去它） |
| `boundsRadius` | `number` | 到 `center` 的最大距离（数据单位） |
| `coordinateSystem` | `'RUB' \| 'RDF' \| null` | SPZ 读文件记录（无记录 = RUB）；PLY 恒为 `null`（按 RDF 处理） |
| `source` | `{ format: 'ply' \| 'spz'; version?: number }` | 来源格式；SPZ 带文件头版本 |

### 3.5 单帧渲染参数（`SplatParams`）

这些是投影 / 排序 / 绘制的内部参数。**本波没有公开的运行时 setter**：`SplatPass` 每帧
直接读 `SPLAT_DEFAULT_PARAMS`（`src/scene/passes/SplatPass.ts:271`），改值需要改源码并
重新构建。

| 字段 | 缺省 | 说明 |
|---|---|---|
| `blurAmount` | `0.3` | 屏幕空间滤波的膨胀量 |
| `maxStdDev` | `√8 ≈ 2.828` | 单高斯标准差上限（屏幕空间恒定上界 = 2√2 σ） |
| `minAlpha` | `0.5 / 255` | 透明度下限；低于它直接丢弃 |
| `falloff` | `1` | 边缘衰减指数（1 = 不额外衰减） |
| `clipXY` | `1.4` | NDC 裁剪扩幅（扩 40%，防零截断假剔除） |
| `minPixelRadius` | `0` | 最小像素半径（0 = 不设下限） |
| `maxPixelRadius` | `512` | 最大像素半径，防近处高斯糊满屏 |
| `sortBits` | `24` | 排序键位宽（24 = 3 趟 × 8 位） |

参数缺省值出自 Radix 的 `src/render/splatParams.ts`（MIT，见第 9 节）。

## 4. 数据格式

格式识别按开头字节：`ply` → PLY；gzip 魔数 `1f 8b` → SPZ；`NGSP` → 未压缩的 SPZ 4
容器（报错）；都不认识时回退到 URL 扩展名（`SplatLoader.ts:27-54`）。

### 4.1 SPZ（推荐）

- **gzip 容器**，文件头版本 1–4（`SplatSpzLoader.ts:63-99`）。版本差异：v1 中心是 3 个
  f16；v2 起是 24 位定点（`1 / 2^fractionalBits`）；v3 起旋转用 smallest-three 编码
  （`SplatSpzLoader.ts:151-178`）。
- **缺省坐标系 RUB**（x 右、y 上、z 后）。文件可选带坐标系扩展记录（类型
  `0xadbe0003`）；本实现只直读 `RDF` / `RUB`，其它系名在解析时直接抛错（本期不做坐标
  转换）；`axis` 只能覆盖已支持文件的上下方向解释（`SplatSpzLoader.ts:116-129`、
  `SplatModel.ts:60-71`）。
- **不支持**：文件开头就是未压缩 `NGSP` 的 SPZ 4 容器（zstd 列压缩）——会给出明确报错，
  而不是静默出错（`SplatSpzLoader.ts:65-67`、`SplatLoader.ts:51-53`）。
- 球谐阶 0–4；超过 `maxShDegree`（缺省 3）的部分解码时直接丢掉，不占 GPU。

### 4.2 PLY

- 支持 `ascii` 与 `binary_little_endian`；`binary_big_endian` 直接抛错
  （`SplatPlyLoader.ts:158-166`）。
- 只接受标准 3DGS 必需属性：`x/y/z`、`scale_0..2`、`rot_0..3`、`opacity`、
  `f_dc_0..2`（`SplatPlyLoader.ts:22-29`）；属性按名字定位，与出现顺序无关。
- 属性类型只收 `float / double / uchar / int / uint`（`SplatPlyLoader.ts:120-127`）。
- 球谐阶按 `f_rest_N` 个数推断：≥72 → 4 阶、≥45 → 3 阶、≥24 → 2 阶、>0 → 1 阶
  （`SplatPlyLoader.ts:113-116`），同样受 `maxShDegree` 封顶。
- **PLY 没有坐标系记录，缺省按 RDF（y 向下）处理**；这与 SPZ 缺省 RUB（y 向上）相反。
  用 `axis: 'auto'` 时引擎自动翻转；显式 `axis: 'y-up'` / `'y-down'` 可覆盖
  （`SplatModel.ts:60-71`、`SplatPlyLoader.ts:247`）。
- **不支持**：纯点云 PLY（缺必需属性会报错）、压缩 PLY、big-endian PLY。

### 4.3 样例

`public/data/splats/scarf_v3.spz`：SPZ 版本 3（gzip）、180,345 个高斯、球谐 4 阶、
`fractionalBits = 12`、无扩展记录（`public/data/splats/README.txt:4-8`）。页面缺省把
球谐封顶到 3 阶，所以面板显示「球谐 3 阶（样例原生 4 阶）」
（`public/examples/136_gaussianSplatting.html:90-94`）。

## 5. 渲染管线要点

一帧的顺序（`Scene.ts:508-515`）：

```
G-Buffer → [SSAO] → Lighting → [Background] → [Splat] → [Overlay] → Transparent(WBOIT)
→ [TAA resolve] → 后处理
```

以下第 1–9 步的实现主要在 `src/scene/passes/SplatPass.ts`；解码与上传在 `src/splats/`：

1. **解码与上传**：主线程解码，每 65536 个高斯让出一次事件循环
   （`SplatSpzLoader.ts:14-15`、`SplatPlyLoader.ts:15-16`）。数据按
   `SPLAT_CHUNK = 262,144` 个高斯分块，上传为 statics（64 B/高斯）与球谐（f16）存储
   缓冲（`SplatData.ts:5-10`、`SplatModel.ts:91-135`）。
2. **投影（compute）**：每线程一个高斯，做 EWA 协方差投影、视锥 / 透明度剔除，产出每高斯
   16 B 投影字（屏幕位置、深度、椭圆朝向与尺度、颜色）和 24 位排序键。
3. **压缩 + 基数排序（compute）**：走 GPU 压缩，再做 3 趟 LSD 基数排序（每趟 8 位，
   块大小 2048），键升序即从远到近，**全程不回读 CPU、不开 Worker**
   （`SplatParams.ts:54-57`、`SplatSortKeys.ts:6-8`）。
4. **间接绘制**：GPU 内核写 `drawArgs`，一次 `drawIndexedIndirect` 画完；每实例
   1024 个四边形，无顶点缓冲、无顶点属性（`SplatPass.ts:570-593`、
   `SplatParams.ts:48-52`）。
5. **深度与混合**：只读重挂 G-Buffer 深度（`depthReadOnly: true`），
   `depthCompare: 'less-equal'`、`depthWriteEnabled: false`；颜色 / alpha 均为预乘 over
   （`one / one-minus-src-alpha`），不剔除（`SplatPass.ts:579-618`）。
6. **静态相机短路**：相机指纹与集合 `version` 都没变时，跳过投影 / 排序 compute，复用
   上一帧顺序，只做绘制（`SplatPass.ts:244-255`）。`show` 翻转、`applyModelMatrix()`、
   add / remove 都会递增版本，强制重算。
7. **与不透明几何互挡**：高斯读 G-Buffer 深度，所以在地形 / 建筑后面的高斯会被正确
   挡住；但高斯**不写深度**，后续 Overlay / 半透明通道不会被高斯遮挡（见第 7 节）。
8. **色域**：目标是线性浮点 RT 且下游开色调映射时，片元把 sRGB 转线性后预乘输出；LDR
   交换链或 `toneMapping = 'none'` 时按显示色直写（`SplatDrawShader.ts:126-129`、
   `:207-221`、`SplatPass.ts:258-261`）。
9. **TAA**：`SplatPass` 在 TAA resolve 之前，高斯会进入历史；模型就绪、`show` 翻转、
   `applyModelMatrix()`、销毁都会调 `scene.taa.notifyContentChange()`，避免长历史把新
   内容压住（`SplatModel.ts:192-197`、`:216-234`、`:269-274`）。

## 6. 性能

以下数字来自验收记录 A7（3DGS 移植的 `sdd-record/REPORT.txt:81-96`；设计稿与验收记录在
团队 OMC 工作区的 `.omc/plans/3dgs/`，不随本仓库发布），口径照录：

- 机器：NVIDIA GeForce RTX 5070 Ti（Blackwell；显卡名取自操作系统，`adapterInfo` 只报告
  vendor=nvidia / architecture=blackwell），Chrome 158（WebGPU，无头）。
- 分辨率：1920×1080，`dpr = 1`，`bgra8unorm`。
- 测量时**关闭静态相机短路**（每帧都跑投影 + 排序），等价运动相机最坏情形；先用隐藏模型
  的空基线相减，抵消机器上其它会话的 GPU 占用。
- 样例：`scarf_v3.spz`，180,345 个高斯。

| 项目 | 数值 |
|---|---|
| 空基线（模型隐藏） | 0.1897 ms/帧（828 样本） |
| 全路径 | 0.5326 ms/帧（858 样本） |
| 泼溅成本（差分） | **0.3429 ms/帧** |
| 分段（消融） | 投影 0.0566 + 排序 0.0968 + 绘制 0.2028 = **0.3562 ms/帧** |
| 归一化 | **1.901 ms / 百万高斯**（投影 0.314 / 排序 0.537 / 绘制 1.125） |
| 整页帧率 | 165.00 fps（661 帧 / 4006 ms；无头 Chrome 不受 vsync 限制） |

验收硬线是「三段合计 ≤ 8 ms/帧、整页 ≥ 60 fps」，实测远低于硬线。换显卡、换分辨率、
换高斯数量时，按「每百万高斯每帧毫秒」折算只能作粗略估计，请以目标机器实测为准。

显存随可见高斯数增长：帧缓冲包含 16 B/高斯的投影字与多份 4 B/高斯的排序键 / 下标缓冲；
另有每高斯 64 B 的 statics 与 f16 球谐常驻。帧缓冲容量只增不减（`SplatPass.ts:9`）。

## 7. 已知限制

1. **不受光照、不投影、不接收阴影**：高斯不进 G-Buffer，不进阴影 caster 列表，也不在
   LightingPass 里着色；片元直接输出预乘色（`SplatDrawShader.ts:207-221`；设计稿
   §1.2 明确「不进 G-Buffer，不投影阴影、不接收阴影 / SSAO / 大气透视 / 局部光」）。
   所以开阴影、换太阳方向、改环境光都不会改变高斯亮度。
2. **不参与拾取**：拾取会穿透高斯，落到后面的地形 / 模型上（设计稿 §1.2、§4.8）。
3. **不写深度**：高斯会被不透明几何挡住（读深度 + `less-equal`），但不会遮挡后续的
   Overlay（标注）与 Transparent（WBOIT 半透明）。标注和半透明图元总在高斯之上，
   与三维前后关系无关（`SplatPass.ts:603-618`、`Scene.ts:508-515`）。
4. **没有 LoD / 流式 / 分页**：所有可见高斯全量常驻 GPU；相机或集合变化时全量投影 +
   排序（静止时走静态短路复用），适合「一个场景一份重建」，不适合超大场景。可以同时加
   多个模型，但它们共用同一份逐帧预算（设计稿 §1.2）。
5. **主线程解码**：解码在主线程进行，每 65536 个高斯让出一次事件循环，但没有 Worker；
   特别大的文件在加载期间仍可能卡顿（设计稿 §1.2）。
6. **数量上限**：每高斯 16 B 的投影字缓冲不得超过设备 `maxStorageBufferBindingSize`；
   设备缺省 128 MiB 时约 838 万个高斯。超限在**加载时**抛错，不会画到一半失败
   （`SplatModel.ts:98-104`）。
7. **数据里的漂浮高斯照常渲染**：解码与绘制都不做空间离群点清理；训练残留的漂浮物、
   噪声高斯会原样出现。
8. **TAA 开启时高斯进入历史**：`SplatPass` 在 resolve 之前，近处高斯在相机运动时可能
   有轻微拖影（重投影用的是它后面的不透明表面；与半透明图元同类）。验收 A4 只记录、
   不设卡点：`?taa=1` 与关闭在 180° / 210° / 240° 三个机位各抓 3 帧，同机位逐像素差
   最大 16/255、差异像素平均 1.38–1.45 LSB；新内容出现后 ≤16 帧达到稳定幅度
   （同上 A4，`sdd-record/REPORT.txt:50-55`）。
9. **格式与坐标系是收窄实现**：点云 PLY、压缩 PLY、big-endian PLY、未压缩 `NGSP`
   容器、RUB / RDF 之外的坐标系都不支持；跨坐标系需要调用方在预处理阶段转换
   （`axis` 只能覆盖上下方向，不能放过不支持的源坐标系；第 4 节）。
10. **渲染参数本波不可运行时调**：`SplatParams` 固定为 `SPLAT_DEFAULT_PARAMS`，没有
    公开 setter（第 3.5 节）。

## 8. 示例页

[136_gaussianSplatting.html](http://localhost:3001/examples/136_gaussianSplatting.html)：
北京奥林匹克森林公园附近的平地上加载 `scarf_v3.spz`，摆成包围球直径约 30 m；面板有
「泼溅：开 / 关」按钮，并显示高斯数、球谐阶、坐标系、包围球直径、TAA / HDR 状态。

URL 参数（`public/examples/136_gaussianSplatting.html:41-51`）：

| 参数 | 作用 |
|---|---|
| `?taa=1` | 开启 TAA 时域抗锯齿 |
| `?hdr=1` | 开启 HDR 后处理链 |
| `?tm=none` | 色调映射直通（配合 `?hdr=1`） |
| `?hidden=1` | 模型加载后不显示（抓基线帧用） |

交互与调试句柄：

- 鼠标：左键拖动旋转、滚轮缩放、右键平移（页面提示）。
- `window.__splat`：加载完成的 `SplatModel`，自动化脚本可读 `splatCount` / `data` /
  `show`（`136_gaussianSplatting.html:80-81`）。
- `window.__DEMO_OK`：示例初始化成功 / 失败的布尔标志。

## 9. 许可

- **实现**：投影、排序、绘制与解码移植自 [Radix](https://github.com/sparkjsdev/radix)
  （MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.）。逐文件对应关系见
  [`CREDITS.md`](../../CREDITS.md) 表 1 的 Radix 小节与 `NOTICE` 第 12 条；MIT 要求分发时
  保留版权与许可声明。
- **样例数据**：`public/data/splats/scarf_v3.spz` 登记为 CC0 1.0，出处 SharedTestModels
  （经 Radix 示例镜像间接取得）；文件**自身的许可未直接核实**。详见
  [`CREDITS.md`](../../CREDITS.md) 表 2 与
  [`public/data/splats/README.txt`](../../public/data/splats/README.txt)。若权利人提出
  异议，本项目会立即移除该文件并替换为可核实许可的样例。

## 相关文档

- [引擎架构](./architecture.md) — 每帧渲染流程与各 pass 职责
- [级联阴影（Shadows）](./shadows.md) — 高斯不投影、不接收阴影、不受光照
- [时域抗锯齿（TAA）](./taa.md) — 高斯在 resolve 之前进入历史，以及内容变化通知

