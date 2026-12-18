# 3D 高斯泼溅（3D Gaussian Splatting）

`scene.splats` / `SplatModel` 是本引擎的 3DGS 渲染入口：把训练得到的几十万个带颜色、
不透明度、各向异性尺度与旋转的「高斯椭球」在 GPU 上逐帧投影、排序、叠加，得到可自由
视角浏览的实景重建。缺省不加载任何模型；**没有可见模型时 `SplatPass` 不创建 GPU 资源、
对命令编码器零调用**（`src/scene/passes/SplatPass.ts` 的 `SplatPass.execute` 入口守卫）。

约定：

- 坐标统一「归一化 ECEF（地球半径 = 1）」，与其它指南一致。`modelMatrix` 把源文件局部
  坐标映射到归一化世界；`scale` 是附带的均匀乘子，单位是「归一化单位 / 数据单位」
  （`src/splats/SplatModel.ts` 文件头注释）。
- `scale = 1 / Camera.EARTH_SCALE` 表示「1 数据单位 = 1 米」，也是缺省值
  （`src/splats/SplatModel.ts` 构造函数里的 `scale` 缺省值）。想完全按源文件单位摆放就显式传 `scale: 1`。
- 源文件颜色是训练时的显示色（sRGB）。只有「线性颜色目标 + 下游做色调映射」时才转成
  线性再混合（`src/scene/passes/SplatPass.ts` 的 `linearOutput` / `_writeFrameParams`、
  `src/shaders/SplatDrawShader.ts` 片元输出）。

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

- 当成实体模型做裁剪、拾取、阴影投射或受光着色（见第 8 节）。
- 多级简化 LoD / 海量场景的无缝浏览：`SplatLayer`（第 7 节）只做**单级**空间分块 +
  视锥 / 亚像素裁剪 + 预算，不做抽稀 / 合并的多级简化；开预算后远处小块会整体消失
  （有损），不是无缝 LoD。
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

- **模型会自己加入 `scene.splats`**，不需要手动 `add`（`SplatModel._load` 就绪收尾）。
- 已有字节时用 `SplatModel.fromBufferAsync({ buffer, fileName, scene, ... })`；
  `fileName` 只用于格式识别的扩展名回退与报错（`SplatModel.fromBufferAsync`、
  `SplatLoader.ts` 的 `detectSplatFormat`）。
- 解析失败、格式不支持、缓冲超上限都会 reject / throw，不会静默画空
  （`SplatLoader.decodeSplatBuffer`、`uploadSplatData` 上限检查）。
- 同一场景可以加载多个模型；它们共用同一逐帧投影 / 排序 / 绘制阶段（投影按 262,144
  高斯分块 dispatch；`SplatPass._buildChunkFrames`）。
- 销毁后再调用 `applyModelMatrix()` / `destroy()` 是安全的空操作
  （`SplatModel.applyModelMatrix` / `destroy`）。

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
| `static fromDataAsync(options)` | 由已解码的 `SplatData` 直接上传（跳过解码）；分块层的块模型走这里 |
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
| `layers` | 当前挂接的分块层（只读数组） |
| `addLayer(layer)` | 挂接分块层（如 `SplatLayer`；重复挂接是空操作） |
| `removeLayer(layer)` | 摘除分块层；不在集合中返回 `false` |
| `update(camera, viewport)` | 驱动全部分块层选块；`SplatPass` 每帧在 `visible()` 之前调用（手动调用亦安全） |
| `visible()` | 已就绪且 `show` 为真的模型新数组 |
| `destroy()` | 级联销毁挂接的层与集合中的全部模型（GPU 缓冲随模型释放） |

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
直接读 `SPLAT_DEFAULT_PARAMS`（`src/scene/passes/SplatPass.ts` 的 `_writeFrameParams`），改值需要改源码并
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

参数缺省值出自 Radix 的 `src/render/splatParams.ts`（MIT，见第 10 节）。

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
   1024 个四边形，无顶点缓冲、无顶点属性（`SplatPass._encodeRender`、
   `SplatParams.ts` 的 `SPLAT_QUADS_PER_INSTANCE`）。
5. **深度与混合**：只读重挂 G-Buffer 深度（`depthReadOnly: true`），
   `depthCompare: 'less-equal'`、`depthWriteEnabled: false`；颜色 / alpha 均为预乘 over
   （`one / one-minus-src-alpha`），不剔除（`SplatPass._encodeRender` / `_getDrawPipeline`）。
6. **静态相机短路**：相机指纹与集合 `version` 都没变时，跳过投影 / 排序 compute，复用
   上一帧顺序，只做绘制（`SplatPass._cameraFingerprint` / `_fingerprintMatches`）。`show` 翻转、`applyModelMatrix()`、
   add / remove 都会递增版本，强制重算；挂接 `SplatLayer` 时块集变化（块模型 `show`
   翻转 / 新块就绪 / 驱逐）同样递增版本，相机静止且块集不变则短路照常生效。
   投影按每块 `ceil(count / 256)` 个工作组派发（越界线程在入口即返回，与固定 1024 组
   逐字节等价），每块的组 3 绑定组按分块对象缓存、缓冲重建时作废。
7. **与不透明几何互挡**：高斯读 G-Buffer 深度，所以在地形 / 建筑后面的高斯会被正确
   挡住；但高斯**不写深度**，后续 Overlay / 半透明通道不会被高斯遮挡（见第 8 节）。
8. **色域**：目标是线性浮点 RT 且下游开色调映射时，片元把 sRGB 转线性后预乘输出；LDR
   交换链或 `toneMapping = 'none'` 时按显示色直写（`SplatDrawShader.ts` 片元输出、
   `SplatPass.linearOutput`）。
9. **TAA**：`SplatPass` 在 TAA resolve 之前，高斯会进入历史；模型就绪、`show` 翻转、
   `applyModelMatrix()`、销毁都会调 `scene.taa.notifyContentChange()`，避免长历史把新
   内容压住（`SplatModel` 的 `show` setter、`applyModelMatrix`、`_load` 就绪收尾与 `destroy`）。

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
另有每高斯 64 B 的 statics 与 f16 球谐常驻。帧缓冲容量缺省只增不减（`SplatPass.ts` 文件头的硬约束）；
需要回收时由调用方显式开启：`scene.splatPass.setCapacityReclaim({ enabled: true, stableFrames: 120, shrinkRatio: 0.5 })`
——连续 120 帧可见规模 ≤ 容量的一半时缩到当前需求并重建缓冲（容量变化当帧会重算一次）。
缺省关闭是为了保持「换小模型不缩容」的既有语义（`SplatPass.setCapacityReclaim`）。

分块 LOD（第 7 节）实测（主会话真机 `scripts/bench/` 的 `splats-1m` 场景三档，静态机位，
repeat 3 基线）：`full` 1,048,576 高斯 → GPU **0.252 ms**；`lod-frustum`（视锥 / 亚像素裁剪）
649,698 高斯 → **0.248 ms**；`lod-budget200k` 93,798 高斯 → **0.094 ms**（约为 1M 全量的
0.37 倍 ≈ 2.7× 降；设计目标的 ≥ 3× 未在静态机位达成，orbit 运动相机变体走 `scripts/bench/`
场景工人补充）。预算下帧缓冲容量上界 = `roundUp(budget, 2048)`；选块 CPU 开销（`selectionMs`）
与 `scene.splatPass.debugStats()` 同批记录在基准报告里（`docs/perf/`）。

## 7. 分块 LOD 与流送（`SplatLayer`）

### 7.1 大白话

- **为什么要分块**：百万高斯每帧全量投影 + 排序 + 绘制，成本基本随数量线性涨；一个
  `.spz` 文件也得整份下载、整份上传后才看得到。切成空间小块以后，相机看不到的块
  （视锥外、或屏幕上小到不足 1 像素）不参与投影 / 排序 / 绘制；还可以设一个「预算」，
  只画屏幕上最划算的那些块；配合离线切块 + `manifest.json`，首屏只下载看得见的块。
- **预算是什么**：`maxVisibleSplats` 限制每帧参与排序 / 绘制的高斯总数。超出时丢掉
  「每单位预算换到的屏幕面积」最小的块——这是**有损**的：被丢掉的块整块不画（远处 /
  侧面会缺块），不是逐点抽稀，也不保证平滑过渡。
- **它不是什么**：只有**一级**（不做多级简化 / 抽稀 / 合并），没有 octree 自适应分块，
  也没有 SPZ 编码器；块文件直接复用现有 `.ply`（或 `.spz`）格式。

### 7.2 专业说明

`SplatLayer` 把一份高斯数据切成若干块（tile）：**每块 = 一个 `SplatModel`**（带自己的
`center` / `boundsRadius`，即块级重定心），拼进同一个 `SplatCollection`，复用 SplatPass
既有的多模型合并路径（一次全局投影 / 排序 + 一次 `drawIndexedIndirect`，**零着色器改动**）。

每帧 `SplatPass.execute` 在 `visible()` 之前调用 `collection.update(camera, viewport)`，
`SplatLayer.update` 依次做：

1. **选块**（`src/splats/SplatTileSelector.ts` 纯函数）：
   - 视锥裁剪：块包围球 vs 6 个视锥平面（由 `proj · viewRotProj` 提取，与投影内核同一
     RTC 口径）；
   - 亚像素剔除：投影半径 `r_px = radius_m / max(|pRel_m|, radius_m) × focalPx` 小于
     `minProjectedRadiusPx` 的块剔除；
   - 排序：`score = areaFrac / count`（每单位预算换到的屏幕面积）降序，平局按 `areaFrac`
     降、`id` 升（确定性）；上一帧选中的块 `score × hysteresis` 参与排序（防抖）；
   - 预算：按 `score` 累加 `count` 取前缀，最多 `maxVisibleSplats`；首个块超预算仍保留
     一个（保证有进展）。被丢的块计入 `stats().droppedByBudget`。
2. **翻转块模型 `show`**：只对状态变化的块赋值；块集变化 → 集合 `version++` →
   SplatPass 重算。相机静止且块集不变 → 静态短路照常生效。
3. **按需加载 / 驱逐**（manifest 源）：选中但不在常驻集的块进入加载队列（并发 ≤
   `maxConcurrentLoads`，失败重试 `loadRetries` 次、退避 250·2^k ms，耗尽转 `failed` 并
   回调 `onTileError`）；常驻高斯超过 `maxResidentSplats` 时按「最后被选中帧」升序驱逐
   未选中的块（`destroy()` 释放 GPU 并移出集合，之后再选到时重新下载）。

### 7.3 用法

运行时切块（已有单个 `.spz` / `.ply` / 字节 / 已解码 `SplatData`，整份先在内存里切）：

```ts
import { SplatLayer, Matrix4, Transforms, Cartesian3, Camera } from 'cesiumgpu';

const site = Cartesian3.fromDegrees(116.3868, 40.0025, 2.6);
const enu = Transforms.eastNorthUpToFixedFrame(site);
const yUpFix = Matrix4.fromRotationX(Math.PI / 2);

const layer = await SplatLayer.fromDataAsync({
  url: '/data/splats/scarf_v3.spz',            // 也可用 { buffer, fileName } 或 { data }
  scene: viewer.scene,
  modelMatrix: Matrix4.multiply(enu, yUpFix, new Matrix4()),
  scale: 1 / Camera.EARTH_SCALE,               // 1 数据单位 = 1 米（缺省值）
  tileTarget: 65536,                           // 每块目标高斯数
  // maxVisibleSplats: 200_000,                // 可选预算（缺省 Infinity：只做视锥 / 亚像素裁剪）
});
// SplatPass 每帧自动调 layer.update(camera, viewport)；不经 SplatPass 时可手动调：
// layer.update(viewer.scene.camera, { width: canvas.width, height: canvas.height });
console.table(layer.stats());
layer.show = false;   // 隐藏全部块并暂停选块 / 新加载（已排队的在途加载完成后保持隐藏）；恢复 true 后下一帧重新选块
layer.destroy();      // 销毁全部块模型并摘除挂点（幂等）
```

离线切块 + 懒加载（首屏只下载 `manifest.json`，选到哪块才下哪块）：

```bash
node scripts/splats-chunk.mjs --in public/data/splats/scarf_v3.spz --out .omc/tmp/scarf-chunks \
  --tile-target 65536 --seed 0
```

产物：`manifest.json` + `tile-0000.ply`、`tile-0001.ply`…（`binary_little_endian` 标准 3DGS
PLY 属性布局，直流色）。页面侧：

```ts
import { SplatLayer, Matrix4, Transforms, Cartesian3, Camera } from 'cesiumgpu';

const layer = await SplatLayer.fromManifestAsync({
  url: '/data/splats/scarf-chunks/manifest.json',
  scene: viewer.scene,
  modelMatrix: Matrix4.multiply(enu, yUpFix, new Matrix4()),
  scale: 1 / Camera.EARTH_SCALE,
  maxVisibleSplats: 200_000,
  maxResidentSplats: 600_000,                  // 常驻上限（缺省 max(2×预算, 2_000_000)）
  maxConcurrentLoads: 4,
  loadRetries: 2,
  onTileError: (tile, err) => console.warn('tile 加载失败', tile.id, err),
});
```

> 切块脚本读 `.spz` / `.ply`，经 `src/splats/SplatLoader.ts` 解码 → `src/splats/SplatTiles.ts`
> 的确定性分区（包围盒按轴比例取网格 → 每轴 10 bit Morton 码 → 按 Morton 排序贪心装箱到
> 每块 ≥ `tileTarget`）→ 每块写 PLY + `serializeSplatManifest` 写 `manifest.json`。
> PLY 写的是解码后数据的逆变换（`scale = ln(s)`、`opacity = logit(p)`、
> `f_dc = (rgb − 0.5) / 0.28209479`、`rot_0..3 = w,x,y,z`，位置写块中心 + 相对量的绝对
> 源坐标）。**只写直流色（SH 阶 0）**：带高阶球谐的输入切块后只剩基色；SPZ 输入的坐标系
> 记在 `manifest.source.coordinateSystem`，`SplatLayer` 据此推 `axis`（RUB → `y-up`、
> RDF → `y-down`），避免 PLY 缺省 RDF 造成的二次翻转。

### 7.4 `SplatLayerOptions`（`fromDataAsync` / `fromManifestAsync` 共用）

| 字段 | 类型 | 缺省 | 说明 |
|---|---|---|---|
| `scene` | `SplatSceneHost` | 必填 | 传 `viewer.scene`；块模型自动加入 `scene.splats` |
| `modelMatrix` / `scale` / `axis` / `maxShDegree` | 同 `SplatModelOptions` | — | 所有块共用同一摆放 / 缩放 / 朝向 |
| `show` | `boolean` | `true` | `false` 时隐藏全部块并暂停选块 / 新加载（在途加载完成后保持隐藏），`true` 后下一帧重新选块 |
| `tileTarget` | `number` | `65536` | 运行时切块每块目标高斯数（manifest 源忽略，块划分以 manifest 为准） |
| `maxVisibleSplats` | `number` | `Infinity` | 每帧参与排序 / 绘制的预算上限；`Infinity` = 不丢内容，只做视锥 / 亚像素裁剪 |
| `minProjectedRadiusPx` | `number` | `1` | 投影半径小于它的块整块剔除（亚像素） |
| `hysteresis` | `number` | `1.25` | 上一帧选中块的分数倍率（防边界块反复翻转） |
| `maxResidentSplats` | `number` | `max(2 × 预算, 2_000_000)` | 常驻高斯上限；超出时 LRU 驱逐未选中的块（选中集永不驱逐） |
| `maxConcurrentLoads` | `number` | `4` | 同时加载的块数上限（manifest 源） |
| `loadRetries` | `number` | `2` | 每块失败重试次数（退避 250·2^k ms），耗尽后标 `failed` 并回调 `onTileError` |
| `onTileError` | `(tile, err) => void` | — | 块加载最终失败的可见回调（不吞错） |
| `fetchTile` | `(url, init?) => Promise<ArrayBuffer>` | `fetchArrayBuffer` | 可选注入：测试 / 自定义传输 |

输入三选一：`{ data: SplatData }`、`{ buffer: ArrayBuffer; fileName?: string }`、
`{ url: string }`（`fromDataAsync`）；`fromManifestAsync` 接受 `{ url }` 或 `{ manifest }`。

### 7.5 `SplatLayer` 成员

| 成员 | 说明 |
|---|---|
| `static fromDataAsync(options)` | 解码 / 取用数据 → 运行时分区 → 建块模型（全部常驻）→ 返回 `Promise<SplatLayer>` |
| `static fromManifestAsync(options)` | 读 manifest（`parseSplatManifest`）→ 建层并挂接；块按需懒加载 |
| `readyPromise` | 解析为层自身 |
| `isReady` | 数据 / manifest 已就绪且未销毁 |
| `show`（get/set） | 可见性；`false` 立即隐藏全部块并暂停选块 / 新加载，`true` 后下一次 `update` 重新选块显示 |
| `modelMatrix` / `scale` | 与 `SplatModel` 同义；改 `modelMatrix` 后调 `applyModelMatrix()` |
| `applyModelMatrix()` | 块模型沿用层矩阵；通知集合版本递增与 TAA 内容变化 |
| `tiles`（只读） | 块描述与状态数组：`{ descriptor, state, model, selected }`（`model` 未常驻时为 `null`；`selected` = 最近一次 `update` 是否选中），`state ∈ pending \| loading \| resident \| failed` |
| `update(camera, viewport)` | 选块 → 翻 `show` → 触发加载 / 驱逐（`SplatPass` 每帧自动调，可手动调） |
| `stats()` | 见下表 |
| `retryTile(id \| url)` | 把 `failed` 块重置并交回缓存**立即重新入队加载**（在并发上限内，不要求该块当前被选中）；对非 `failed` 块是空操作 |
| `destroy()` | 取消在途加载、销毁全部块模型、移出集合与挂点；`stats()` 归零；幂等 |

`stats()` 字段：

| 字段 | 含义 |
|---|---|
| `tileCount` | 块总数 |
| `visibleTiles` / `visibleSplats` | 最近一次 `update` 选中的块数 / 高斯数（含尚未加载完的块；实际绘制见 `scene.splatPass.debugStats().visibleSplats`） |
| `residentTiles` / `residentSplats` | 已建块模型（含未选中）的块数 / 高斯数 |
| `loadingTiles` / `pendingTiles` / `failedTiles` | 加载中 / 未加载（含等待重试） / 最终失败的块数 |
| `droppedByFrustum` / `droppedByBudget` / `droppedByTiny` | 最近一次 `update` 因视锥 / 预算 / 亚像素被丢的块数 |
| `evictedTiles` | 层生命周期内累计被 LRU 驱逐的块数 |
| `selectionMs` | 最近一次 `update` 的 CPU 耗时（毫秒） |

### 7.6 诚实说明与已知限制

- **单级块，没有多级简化**：块不会随距离变粗或变细；预算模式下丢的是整块（画面缺块，
  可能跳变），`hysteresis` 只抑制边界抖动，不提供无缝过渡。多级简化（抽稀 / 合并）与
  octree 自适应留后续波次。
- **块数护栏**：块数超过 512 时构造期告警一次（不拒绝；manifest 本身上限 65,536 块）；
  每块都是独立的 `SplatModel`，每帧 CPU 侧开销随可见块数线性涨，`tileTarget` 不宜低于 65,536。
- **失败块不自动重试**：重试额度耗尽后块进入 `failed` 终态（回调一次 `onTileError`），之后
  只有 `layer.retryTile(id | url)` 才会重新入队并立即尝试加载（在并发上限内）；退避等待期间
  即使块仍被选中也不会提前重试。
- **manifest 契约**（`src/splats/SplatManifest.ts`）：`format: "cesiumgpu-splat-tiles"`、
  `version: 1`、`source: { format, coordinateSystem, shDegree }`、
  `bounds: { center, radius }`、`tiles: [{ id, url, count, center, radius, level, bbox? }]`；
  `url` 相对 manifest 地址解析（manifest 地址可为绝对 / 根相对 / 纯相对：纯相对按页面
  `document.baseURI` 解析成完整 URL，Node 无 document 时兜底 `http://localhost/`）；非法 /
  未知 version / 重复 id / 重复 url / 非有限数一律拒绝。
- **空间分块是数据坐标系的均匀网格**（不是八叉树 / 自适应）：分布极不均匀的场景会有
  小块或空区，但守恒（Σ 块数 = N、每个高斯恰属一块）。
- **流送依赖 HTTP 缓存**：被 LRU 驱逐的块再次选中时重新 fetch；`destroy()` 后迟到的加载
  被忽略（不提交到集合）。
- **预算模式 + 移动相机会压低 TAA 历史**：选中集随相机逐帧变化时，块模型 `show` 翻转会调
  `scene.taa.notifyContentChange()`；若几乎每帧都有块进出，TAA 历史累积长期受限（画面更噪、
  拖影更少）。这是「内容变化即重置历史」的正确行为，但预算模式 / 低滞后下更明显；相机静止
  或小幅移动时不受影响。
- **manifest 块坐标系**：PLY 块恒按 RDF 报告坐标系 → 按 `manifest.source.coordinateSystem`
  推朝向（RUB → 恒等、RDF / null → 绕 X 180°），避免 RUB 源二次翻转；`source.format = 'spz'`
  且 `coordinateSystem = null` 时透传 SPZ 文件自带的坐标系记录（缺省 RUB），不强制 `y-down`。
- **切块脚本对高阶球谐告警**：源 `maxShDegree > 0` 时 `scripts/splats-chunk.mjs` 会在 stderr
  打印一行 warn（块 PLY 只写直流色）；`--seed` 当前不参与确定性分区，仅记录进 `manifest.generator`。
- 其余限制见第 8 节（不受光照 / 不写深度 / 主线程解码 / 数量上限等）。

## 8. 已知限制

1. **不受光照、不投影、不接收阴影**：高斯不进 G-Buffer，不进阴影 caster 列表，也不在
   LightingPass 里着色；片元直接输出预乘色（`SplatDrawShader.ts:207-221`；设计稿
   §1.2 明确「不进 G-Buffer，不投影阴影、不接收阴影 / SSAO / 大气透视 / 局部光」）。
   所以开阴影、换太阳方向、改环境光都不会改变高斯亮度。
2. **不参与拾取**：拾取会穿透高斯，落到后面的地形 / 模型上（设计稿 §1.2、§4.8）。
3. **不写深度**：高斯会被不透明几何挡住（读深度 + `less-equal`），但不会遮挡后续的
   Overlay（标注）与 Transparent（WBOIT 半透明）。标注和半透明图元总在高斯之上，
   与三维前后关系无关（`SplatPass._getDrawPipeline`、`Scene.ts:508-515`）。
4. **LoD 是单级分块 + 预算，无多级简化**：`SplatModel` 路径仍是所有可见高斯全量常驻 GPU、
   全量投影 + 排序（静止时走静态短路复用），适合「一个场景一份重建」；`SplatLayer`
   （第 7 节）提供视锥 / 亚像素裁剪与预算，但**不做抽稀 / 合并的多级简化**，预算不足时
   远处小块整体消失（有损缺块），不是无缝 LoD。可以同时加多个模型 / 层，它们共用同一份
   逐帧预算（设计稿 §1.2）。
5. **主线程解码**：解码在主线程进行，每 65536 个高斯让出一次事件循环，但没有 Worker；
   特别大的文件在加载期间仍可能卡顿（设计稿 §1.2）。
6. **数量上限**：每高斯 16 B 的投影字缓冲不得超过设备 `maxStorageBufferBindingSize`；
   设备缺省 128 MiB 时约 838 万个高斯。超限在**加载时**抛错，不会画到一半失败
   （`uploadSplatData` 上限检查）。开 `SplatLayer` 预算后帧缓冲上界 = `roundUp(预算, 2048)`
   （预算 512k ≈ 19 MB）；帧缓冲容量缺省只增不减，换场景后要回收须显式
   `scene.splatPass.setCapacityReclaim({ enabled: true })`（第 6 节）。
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
    公开 setter（第 3.5 节）。`SplatLayer` 的 `tileTarget` / `maxVisibleSplats` /
    `minProjectedRadiusPx` / `hysteresis` 等是**层构造时的选项**，改它们需要重建层，与
    `SplatParams` 无关。
11. **切块工具只写直流色**：`scripts/splats-chunk.mjs` 输出的块 PLY 不含高阶球谐
    （SH 阶 0）；需要高阶球谐的流送块请自行按 `manifest.json` 的块划分导出 `.spz` /
    `.ply`（本波没有 SPZ 编码器）。

## 9. 示例页

[136_gaussianSplatting.html](http://localhost:3000/examples/136_gaussianSplatting.html)：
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

## 10. 许可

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

