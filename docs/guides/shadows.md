# 级联阴影（CSSM + PCSS 软阴影）

`scene.shadow` 是本引擎的太阳阴影：3 级联正交阴影图 + 世界单位的偏置 + 可选的接触硬化软阴影
（PCSS）。缺省**关闭**；关闭时不跑深度 pass、光照走无阴影变体，渲染路径与引入前逐条相同。
GPU 资源（3 张阴影图 + 两块 UBO，`mapSize` 2048 时约 48 MiB）在第一次真正绘制时才创建：**从未开启过**
的 `scene.shadow` 不占任何 GPU 资源；开过再关，这些资源保留到 `destroy()`（`enabled = false` 只是不再
用它们）。另外级联拟合 `updateFrame`（纯 CPU）由 `Scene.render` 每帧调用、**不看开关**——关闭时照跑，
只是结果没人用。

## 0. 大白话解释

- **影子怎么来的**：想象站在太阳上看场景，把「每个方向最先看到的东西有多远」记成一张图
  （深度图，这里叫阴影图）。画地面某个点时反查一下：从太阳到我这儿，路上有没有东西比我先被
  看到？有就是影子。
- **为什么要分三段（级联）**：一张图要盖 10 km，近处一个 4 m 的箱子占不到 1 个像素，影子会糊成
  方块。所以把相机前方分成近 / 中 / 远三段，各用一张同样大小的图——近的那张只管 250 m，
  分辨率全留给近处。
- **痤疮（acne）**：查表时表面「自己和自己比」，浮点误差让表面一半遮住另一半，画面出麻点、
  条纹。办法是比较前把位置沿光线往后挪一点（深度偏置）、沿法线往上抬一点（法线偏移）、斜面再按
  倾斜程度多挪一点（斜率偏置）；挪多了物体根部会漏光。
- **软阴影**：真实影子的边缘是「贴着物体处硬、越远越糊」（接触硬化）。PCSS 先估「挡住我的东西
  离我多远」，再按距离决定边缘抹多宽；3×3 PCF 是固定抹约 1 个阴影图像素宽的低开销档。
- **影子边为什么会爬**：相机一动，阴影图的格子跟着滑动，锯齿边就在物体表面上「爬」。本引擎把
  格子钉在世界坐标的固定网格上（纹素对齐），相机纯平移时影子边不动。

| 术语 | 含义 |
|---|---|
| CSSM / CSM | Cascaded Shadow Maps，级联阴影贴图：相机前方分段、每段一张正交阴影图；本引擎固定 3 级联 |
| 级联（cascade） | 其中一段；缺省按视距分 0–250 m / 250 m–1.5 km / 1.5–10 km |
| caster / receiver | 投射体（往阴影图里画的物体，要 `addCaster` 注册）/ 接收面（被影子压暗的受光像素） |
| 阴影图 / 纹素（texel） | 从太阳拍的深度图 / 它的一个像素；正交投影下一个纹素对应世界里一块固定面积 |
| 深度偏置（depth bias） | 比较前把查表用的深度往后挪的量，防自遮挡；本引擎用米（`depthBiasMeters`） |
| 法线偏移（normal offset） | 查表前沿表面法线把采样点抬离表面，单位是纹素（`normalOffsetScale`） |
| 痤疮 / 漏光（acne / light leak，也叫 Peter-panning） | 偏置太小出麻点 / 偏置太大物体根部的影子断开 |
| PCF | Percentage-Closer Filtering，百分比邻近滤波：阴影边界取多次深度比较的平均（本引擎的比较采样器没开线性过滤，每次比较只有 0 / 1，可见度只有「采样数 + 1」档） |
| PCSS / 接触硬化 | Percentage-Closer Soft Shadows：先估遮挡体距离再定滤波宽度，接触处硬、远处软 |
| 半影 / 本影（penumbra / umbra） | 影子边缘的渐变带 / 全暗的中心 |
| RTC | Relative-To-Center，中心相对坐标：顶点存「相对某个中心的小偏移」而不是绝对坐标 |
| double-single | 用两个 f32（高位 hi + 低位 lo）拼出一个数，`hi + lo` 在 f64 里精确还原原值 |
| 纹素对齐（texel snapping） | 把阴影图的格子钉在世界坐标的固定网格上，相机平移时格子不滑动 |
| 光源空间 | 以太阳为参照、光的传播方向为 z 轴的正交坐标系（`computeLightBasis`） |
| IGN / Vogel 盘 | 交错梯度噪声（由屏幕坐标算出、帧间不变的伪随机数）/ 一圈按黄金角错开、半径平方根分布的采样点 |
| ECEF | Earth-Centered Earth-Fixed，地心地固坐标系（本引擎归一化，赤道半径 = 1） |

## 1. 最小用法

```js
const shadow = viewer.scene.shadow;
shadow.addCaster(box);   // 谁投影：逐个注册 Primitive 系图元（不会自动）
shadow.enabled = true;   // 总开关，下一帧生效
```

- 只有场景的**首盏方向光**（`scene.lights[0]`，太阳）投影。`DirectionalLight.direction` 是**光的
  传播方向**（太阳 → 场景）；光照着色器取 `L = normalize(-direction)`，`computeLightBasis` 也按
  传播方向建光源基——三者同一个约定。
- **接收是自动的**：LightingPass 里每个受光像素都会查阴影图。unlit 图元、半透明通道、背景与天空
  不接收。开了**地表深度偏置**的图元也接收——`Primitive` 的 `groundDepthBias`（构造选项或事后
  `primitive.groundDepthBias = true`）：贴地的实体线 / 面（可视化器按顶点是否贴地自动打开）、原点离地
  100 m 以内的 `Model` 的全部子图元。它们的 G-Buffer 深度被朝相机偏置过（约 1.5 m，零噪声；叠加
  位置纹理量化与深度重建噪声后 2–2.5 m），G-Buffer 同时把本片元**实际施加**的偏置量编码在位置纹理
  w 里，接收端按它闭式精确反解（见第 3 节精度表最后一行与已知限制 15；w 通道的完整取值表与全部读者见
  [引擎架构](./architecture.md) 第 2 节）。
- 开始画影子的条件：`enabled === true` **且** 至少注册了一个 caster。两者缺一 = 不画深度 pass、
  不采阴影图（`updateFrame` 的 CPU 拟合仍每帧跑，见开头）。
- 需要自己注册：影像 / 地形瓦片、glTF 模型、3D Tiles、实体图形缺省都**不是** caster。
  caster 可以是任何不透明、`show !== false` 的 `Primitive`（含 `Model` 子图元、`Tileset3D` 图元）。

## 2. 参数表（`scene.shadow.*`）

| 字段 | 缺省 | 取值 | 说明 | 调参建议 |
|---|---|---|---|---|
| `enabled` | `false` | 布尔 | 总开关 | — |
| `mapSize` | `2048` | 256–8192，用 `setMapSize(px)` 改 | 每级联阴影图边长（像素）；`setMapSize` 只置「需要重建」标志，下一次绘制（`execute` → `prepare`）时才退役旧纹理并重建；同尺寸且本就无需重建时什么都不做 | 近景多则 4096；核显 1024 |
| `depthBiasMeters` | `0.05` | `[0, 100]`（越界回退缺省） | 深度偏置，单位**米**，三个级联口径一致 | 位置已精确，通常不用动；掠射光 + 陡坡出麻点时加到 0.1–0.2 |
| `normalOffsetScale` | `1` | 纹素倍数（非有限 / 负数回退 1） | 法线偏移：沿表面法线把采样点抬离表面 `纹素 × 本值` | 斜面麻点的主防线，1.5–2 更稳；过大物体根部漏光 |
| `slopeBiasTexels` | `1.25` | `[0, 4]`（越界回退缺省） | 斜率缩放偏置：深度偏置之外再加 `纹素米数 × 本值 × tanθ`（θ = 法线与光传播方向的夹角，tanθ 夹到 8，约对应 7° 以上的太阳高度角），盖住斜面上一个纹素内的深度起伏 | 缺省 1.25：取 1.0 时太阳 10° 的地面自投影麻点还剩约 0.01%，1.25 清干净而接触缝隙几乎不变。受光面出规则点阵、低太阳高度角下地面自投影出麻点时再加大（1.5–2）；比法线偏移在掠射处引起的漏光小得多；太阳越低、级联越远，根部漏光越明显 |
| `filter` | `'pcss'` | `'pcf3x3'` / `'pcss'`（其它值按 `'pcss'`） | 滤波档：低开销硬阴影 / 接触硬化软阴影 | 核显或 4K 用 `'pcf3x3'` |
| `softness` | `0.08` | `[0, 1]` | PCSS 柔度：半影半宽 ≈ `softness × 接收点离遮挡体的距离` | 0.05–0.15 自然；0 = 退化为最小 1 纹素 |
| `maxRadiusTexels` | `16` | `[1, 64]` | PCSS 遮挡体搜索与滤波的半径上限（纹素）；级联 2 不搜索、固定 3 纹素 | 嫌远处半影太宽时降到 8 |
| `depthBias` | `0.0006` | 归一化深度 | **旧字段**：只给读旧布局的接收端用（海面特效 `OceanFFTShader` 里那份拷贝） | 光照 pass 不读它，调它请用 `depthBiasMeters` |
| `casterCulling` | `true` | 布尔 | 每个 caster 按级联光源视锥裁剪，完全在盒外的不进深度 pass | `false` 供 A/B 验证（多画不少画） |

新增的四个数值参数（`softness` / `maxRadiusTexels` / `depthBiasMeters` / `slopeBiasTexels`）在写 uniform
前夹取：非有限或越界 → 用缺省值，**不抛异常、也不改你设的属性**。旧字段 `normalOffsetScale` /
`depthBias` 写 uniform 前也做防护：非有限或负数 → 用各自的初值（1 / 0.0006），同样不改你的属性。
只读诊断：

```js
shadow.casterCount;         // 已注册的 caster 数
shadow.splitEndsMetres;     // 本帧三个级联的远边界（米；仅 shadow.enabled=true 时每帧更新，关闭时返回初值/上次旧值）
shadow.debugCastersDrawn;   // 本帧实际画进深度 pass 的 caster 次数（跨级联求和）
shadow.debugCastersCulled;  // 本帧被级联视锥裁掉的次数
```

级联怎么分：`computeCascadeSplitEnds` 取 `min(相机远平面, 10 km)` 的 2.5% / 15% / 100%，所以低空
机位恒为 250 / 1500 / 10000 m；近端不低于 1.2 倍近平面（高空机位会整体抬升）。像素用哪个级联按
**相机到该像素的直线距离**查上表，超过 10 km 的像素没有阴影。自动画质（`autoQuality`）降档时
就是通过 `setMapSize` 调 `mapSize`。

## 3. 精度说明：为什么不用绝对坐标

本引擎的世界坐标是归一化 ECEF（地球半径 = 1）。地表点的坐标在 0.45–0.73 之间，f32 在这个量级的
最小间隔（ULP，unit in the last place）换算成米是 0.19–0.38 m。旧实现 caster 与 receiver 两端都拿
这种带约 0.4 m 量化网格的数去做乘加，深度里就带着 ±0.2 m 的噪声——和最近级联的纹素（约 0.2–0.3 m，
随视场与机位变化）同量级，所以只能靠加大偏置压痤疮。现在的做法是**全程让数保持「小量」**：

| 环节 | 做法 | 代码位置 |
|---|---|---|
| 光源正交拟合 | CPU 用 f64 算；输出无平移的光源矩阵 `rotProj` + 级联中心的 double-single 拆分（`centerHi` / `centerLo`） | `fitLightOrtho` / `snapCascadeBox` |
| caster 顶点 | 先把顶点变成「相对级联中心」的小量再乘矩阵，三条路径与 G-Buffer 着色器逐式对齐 | `SHADOW_DEPTH_SHADER.vs_main` |
| receiver 位置 | 不拿 G-Buffer 的 worldPos（f32 绝对坐标，±0.2 m 噪声）查图，由**场景深度 + 像素中心射线**重建「相机 → 像素」的向量 `relEye`（worldPos 纹素只用来检出下一行的像素） | `LightingShader` 的 `LOOP_SHADOWED` |
| 级联内坐标 | `relC = relEye + camToCenter`（`camToCenter` = 相机位置 − 级联中心，CPU 用 f64 相减后再转 f32） | `SHADOW_RECEIVER_MODULE` |
| 地表深度偏置图元（贴地的实体线 / 面、近地 `Model`） | G-Buffer 把本片元**实际施加**的偏置量 δ（逐顶点求值、经 `@interpolate(linear)` 的 varying 屏幕线性插值）编码进位置纹理 w（没偏置 1.0 / 偏置像素 0.5 + min(δ·8, 0.37)）；光照端按 `w < 0.875` 识别，闭式精确反解 `1/z = 1/z′ − δ/b`。不读 worldPos 的 xyz、没有任何阈值 | `GBufferShader` 的 `vs_main` + 五个片元入口 / `LOOP_SHADOWED` / `cssmUndoGroundBias`（`src/shadow/shadowGroundBias.ts`） |

caster 的三条路径（`p` = 顶点；下标 Hi / Lo 是 double-single 的高 / 低位；最后都乘 `lightRotProj`）：

| 形态 | 怎么触发 | 着色器算式 |
|---|---|---|
| 世界坐标（flag 0） | 普通 `Primitive`，不传 `origin` | `(modelMatrix × p).xyz − centerHi − centerLo` |
| origin RTC（flag 1） | `new Primitive(ctx, { origin })`，顶点存相对中心的偏移（如 `ExtrudedGeometry.create({ origin })`） | `p + (originHi − centerHi) + (originLo − centerLo)` |
| 矩阵 RTC（flag 2） | `transSplit: true` + 顶点为模型局部坐标 + 模型矩阵平移带 f64 旁车（`Transforms.eastNorthUpToFixedFrame` / `Matrix4.fromTranslation` 产生；`Model` 自动） | `3×3(modelMatrix)·p + originLo + (originHi − centerHi) − centerLo` |

精度来自两条：`originHi − centerHi` 是两个同量级的 f32 相减（Sterbenz 引理：相差不到 2 倍的两个
f32 相减是精确的），低位是小量、相加也精确；`rel` 只有米到公里量级，f32 相对精度 6e-8 → 亚毫米。
receiver 侧 `relEye` 的误差主要来自深度纹素的量化：≈ 距离² / (近平面 × 2²⁴)。近平面不是固定值，按
相机海拔取（`Camera._updateProjMatrix`）：`near = min(0.15, max(0.1 × 海拔, 1.9 m))`，即海拔 19 m 以内
恒为地板值 1.9 m，更高时是海拔的十分之一。按这条规则算：相机贴近地面（near 1.9 m）时 100 m 处
0.3 mm、250 m 处 2 mm、1.5 km 处 7 cm、4 km 处 0.5 m、10 km 处 3 m；相机 100 m 高（near 10 m）时
10 km 处 0.6 m；相机 1000 m 高（near 100 m）时 0.06 m。级联 0（纹素约 0.2 m）与级联 1（约 1 m）内
误差比纹素小一到两个数量级；**级联 2 的远端对低机位不再「远小于纹素」**——贴地机位在 10 km 处
约 3 m，是纹素（约 6.5 m）的一半（真机上 G-Buffer 顶点阶段的 f32 算术还可能再加一两个刻度）。

**给使用者的结论**：米级的小图元请用 origin RTC 或矩阵 RTC——顶点本身才是精确的。世界坐标图元
（影像 / 地形瓦片等）也能投影，但它的顶点在上传成 f32 时就落在 0.19–0.38 m 的格点上，这是数据
形态决定的，阴影系统救不回来（135 页的绝对坐标盒就是这样，见该页注释）。

**纹素对齐**：每帧把级联中心取整到「世界坐标里的固定网格」、盒下沿向下取整到整格、上沿 = 下沿 +
`mapSize` 格（`snapCascadeBox`）。网格步长**量化到固定阶梯** 2^(k/12)（每级 +5.9%）：相机纯平移时
中心与角点同步移动、步长逐位不变，取整结果只差整数格，阴影纹素在世界空间不动——影子边不爬。
不量化的话，视锥切片在光源空间的跨度会随相机位置微变（相对 1e-8/帧），而站点离世界原点约
1760 万个纹素，这点微变会被放大成逐帧 0.23 纹素的相位漂移（真机实测）。相机**旋转 / 变焦**使
跨度跨过阶梯时步长跳一级（一次不超过半纹素的整图相位跳变），之后又保持稳定。

**级联过渡**：每个级联远端 10% 跨度的带内（缺省 225–250 m、1.375–1.5 km、9.15–10 km）同时
评估本级联与下一级联、按视距平滑混合；最远级联在带内淡出到无阴影。相邻级联的纹素与偏置差
数倍，不混合时接缝上影边的软硬和位置会突变。

着色器里算式的 JavaScript 镜像在 `src/shadow/shadowMath.ts`：caster / receiver 链（`shadowCasterClipRel` /
`shadowReceiverRelEye` / `shadowReceiverLookup`）逐步舍入到 f32、与 WGSL 同序，可以不出浏览器量误差；
`pcssVisibility` / `cascadeBlendWeight` / `cssmVogelOffset` / `cssmIgn` 是 f64 的纯数学参考。地表深度
偏置的反解（`gbufGroundBiasW` / `shadowUndoGroundBiasExact` / 顶点级偏置量 `shadowGroundBiasStd`）在
同目录的 `src/shadow/shadowGroundBias.ts`，同样逐步 f32、与 WGSL 同序。

## 3.1 alpha 裁切投影（W3 · R2）

带洞贴图（`alphaMode: 'MASK'`）的 **PBR 投影图元**可以投出带孔的影子：

- 判据：`Primitive.isAlphaMask`（`PrimitiveOptions.pbr.alphaCutoff` 给出即为 true；legacy 图元的
  `baseColorFactor.a < 1` 仍走半透明旧路径、不投影，行为不变）。
- 着色器：独立模块 `SHADOW_DEPTH_CUTOUT_SHADER`（`src/shaders/ShadowShader.ts`；旧 `SHADOW_DEPTH_SHADER`
  文本不变）。`vs_cutout` 复刻 `vs_main` 的三条 RTC 裁剪路径并输出 uv；`fs_alpha` 用组 1 的
  `baseColorTexture` × 组 2 `PbrMaterial` 的 `baseColorFactor.a`，`alpha < params1.x`（alphaCutoff）→
  `discard`（与 `GBufferShader.fs_pbr` 同式）；片元无颜色输出，只裁剪深度写入。
- 管线：两条惰性建的深度管线（单面 `cullMode: 'back'` / 双面 `cullMode: 'none'`，按 `Primitive.doubleSided`），
  布局 `[camBGL, 组 1 = G-Buffer opaque BGL1（身份复用）, 组 2 = PbrMaterial BGL（与 GBufferPass PBR 管线
  同身份，按设备缓存 `getPbrMaterialBindGroupLayout`）]`；每个级联里切换 caster 时按需在普通深度管线与
  裁切管线间切回，并 `setBindGroup(2, caster.pbrMaterialBindGroup)`（绑定为 null 时见下一条按需建出）。
- 组 2 绑定按需建出：PBR 材质绑定（PbrMaterial UBO + 贴图）通常由 G-Buffer 的 `drawPbr` 首次绘制时建出；
  但深度 pass 先于 G-Buffer 执行、且 G-Buffer 默认做视锥剔除，首帧与**从未进过主相机视锥**的 MASK caster
  根本没有机会建绑定。`ShadowMap.execute` 遇到 `isAlphaMask` 且绑定尚为 null 的 caster 时，会用同一份
  BGL 身份调 `Primitive.ensurePbrMaterialBindGroup(layout)` 即时建出，再走裁切管线——不再依赖「先被主
  画面画过一次」。
- 兜底（退回普通深度管线、影子整块实心）只在三种情况出现：① 按需建绑定仍返回 null（非 PBR / 缺 PBR
  资源）；② 裁切管线仍在异步构建中（`createRenderPipelineAsync` 未 resolve，通常只是首次遇到 MASK caster
  的那一帧）；③ 裁切管线构建被校验拒绝（Promise reject）——此时记录一次 `console.error`
  （`alpha-cutout pipeline creation failed`）、置失败闸，之后永久退回普通深度管线，不关总开关。
  Scene 可在 `GBufferPass.prepare()` 后调用 `shadow.setPbrMaterialBGL(gbufferPass.getPbrMaterialBGL())`
  （幂等）；不调用时 ShadowMap 遇到 MASK caster 会自动取同一缓存身份。
- 注意：`fs_unlit`（`KHR_materials_unlit`）不看 alpha，unlit + MASK 不裁切。

## 4. 已知限制

1. **实例化 / 批量图元不投影**：`Primitive.drawShadow` 只画一次普通的索引绘制；自带渲染管线的
   批量绘制（点批、粒子、billboard、海面等特效）不进阴影深度 pass。
2. **透明图元不投影**：`translucent` 或 `show === false` 的图元被深度 pass 跳过。
3. **只有方向光**：仅 `scene.lights[0]` 有阴影；点光、聚光、半球光没有。超过 10 km 的像素无阴影。
4. **海面特效走旧接收端**：`OceanFFTShader` 里那份接收端拷贝读的是旧结构体——接收端 uniform 的前
   240 B（3×绝对坐标光源矩阵 + 分割 + 纹素 + 参数；归一化 `depthBias` + 3×3 PCF），没有软阴影，也不
   享受精确路径和地表深度偏置补偿；`depthBias` 这个旧字段只对它有效。240–255 B 现在是精确路径
   `cascadeRotProj[0]` 的活数据，旧结构体不读。海面那份绑定组布局的 `minBindingSize` 与光照 pass
   引用的是同一个常量 `SHADOW_RECEIVER_UBO_SIZE`（现为 512）。
5. **相机旋转 / 变焦时纹素网格按阶梯跳变**：纹素对齐保证纯平移稳定；步长量化后只在跨度跨过
   2^(1/12) 阶梯时整图跳一次（≤ 半纹素），最坏分辨率损失约 6%。
6. **级联 2（1.5–10 km）不做遮挡体搜索**：固定 3 纹素半径的滤波，远处没有接触硬化。
7. **PCSS 有采样噪声**：22 个采样点按屏幕空间静态噪声（IGN）旋转，半影里会有细颗粒，不逐帧变化。
8. **不自动注册 caster**：见第 1 节。
9. **接触缝隙随级联变大**：偏置与纹素成正比，级联 1（纹素约 1 m）在 20° 太阳下墙根可能有约
   3 m 的全亮缝；太阳越低越明显。远级联可适当调小 `normalOffsetScale`。
10. **PCSS 在受光面轮廓边缘轻微压暗**（≤ 12%）：遮挡体搜索是圆盘，会把物体自身的相邻面当成
    遮挡体。10° 左右的太阳高度角最明显；`pcf3x3` 档没有。
11. **地面 / 地形自己也是 caster 时，太阳高度角低于约 7° 仍会出麻点**（斜率偏置的 tanθ 夹到 8）；
    可加大 `slopeBiasTexels`，代价是根部漏光。
12. **PCSS 接触处的块状漏光台阶**：遮挡体搜索按阴影图纹素取整，贴近看（> 100 px/m）柱脚有
    2–4 纹素的台阶；TAA 开启后被抖动平均。
13. **自动画质的阴影基准在启动时定死**：自动画质运行期间开 / 关阴影（`scene.shadow.enabled`）不再
    要求先后顺序——下一次帧结束会自动按新开关重建档位阶梯，`?autoq=1` 先于 `shadow.enabled = true`
    也可以，阴影图会随画质调档。基准边长取**自动画质启动时**的 `scene.shadow.mapSize`（缺省 2048），
    之后改 `mapSize` 不改变基准（下一次调档会回到「基准 × 当前档」）；要换基准请先关自动画质、改
    `mapSize`、再开。换阶梯保留档位序号，开关阴影的瞬间同一序号的含义会变（阴影档 ↔ 分辨率档），
    控制器会在几秒内重新收敛；关闭阴影时若正停在阴影降档档位，会按「恢复」回一次基准边长。
14. **PCSS 下远处的细影会断续、带颗粒**：影宽只有两三个阴影图纹素、又离投出它的物体很远（半影比影子本身
    还宽）的影子——例如 135 页 core250 机位顶部，2 m 见方、20 m 高的细高柱在约 400 m 外（级联 1）的影子，
    屏幕上只有约 3 px 宽——在 PCSS 下是断续的虚线、周围散着颗粒；`pcf3x3` 档是连续的细线。原因：遮挡体
    搜索的 12 个采样点落在细影上时中时不中，搜到就按「离遮挡体很远」摊成宽半影（整段变淡），没搜到就退回
    中心点比较（整段变深）；太阳越低越明显（20° 太阳：细影核心 17 个暗像素里 5 个变成全亮、周围多出约
    100 个颗粒状暗像素；10° 太阳：72 个里 25 个变全亮、多出约 150 个）。画面里这种细影多时改用
    `'pcf3x3'` 档；调小 `softness`（如 0.02）能把断开的缺口补上（全亮像素 5 / 25 → 0），但颗粒仍在。
    **本影较宽的影子里原先的「零星全亮像素」已消除**：成因是「遮挡体搜索一个都没找到就判全亮」，现已改成
    搜索落空时回查中心点（单次比较）。2026-12-11 复测（135 页 core250 机位、20° 太阳、与首测同口径
    `slopeBiasTexels = 1`：本影 3046 px）全亮像素 206 → 0；缺省参数下 10° 太阳的墙影（本影 8084 px）同样是
    0；受光区没有出现零星全暗像素（每帧 0–3 px，都在影子两端）；半影宽度改前改后逐值相同（d = 5 m 处
    0.557 / 0.624 m、d = 15 m 处 1.650 / 1.635 m），影边没有变硬。
15. **地表深度偏置的反解是闭式精确的：G-Buffer 把片元实际施加的偏置量带出来，不依赖位置纹理、无阈值**：
    偏置是**逐顶点**算的，片元深度 = 屏幕线性插值的 depth − 屏幕线性插值的 δ；G-Buffer 用
    `@interpolate(linear)` 的 varying 把 δ 原样带到片元，编码进位置纹理 w（没偏置 1.0、背景 0、偏置
    像素 0.5 + min(δ·8, 0.37)），光照端按 `w < 0.875` 识别后按 `1/z = 1/z′ − δ/b` 精确还原（单测：
    顶点视深 8 / 400 / 600 m 的大三角形上 231 个片元误差 ≤ 1 mm）。前两版都被真机证伪，不再使用：
    「距离差 > 0.75 m」推断（相机 f32 与 double-single 相机差 + 位置纹理量化 → 正常像素 2–7% 误判）；
    「标志位 + 按名义偏置量反推 + 以 worldPos 为真值的兜底」（worldPos 的透视校正插值噪声是半米级；
    大三角形上屏幕线性插值到近处的实际偏置只剩约 0.17 m，按名义 1.46 m 加回 = 过补 1.29 m）。
    仍有的边界只有线性编码的**量程**：δ·8 钳到 0.37，顶点视深小于约 5.69·√b（b 为近平面对应的 b，
    米：贴地相机约 7.9 m、海拔 60 m 机位约 14 m、300 m 机位约 31 m、1000 m 机位约 57 m）的偏置像素
    编码只留下钳位值；**这类像素读端改走名义反解**（钳位发生在编码段，实际施加的偏置没被钳），残差
    回到与常规区同量级（小偏置面实测 ≤ 约 0.4 m，不走这条时欠补 p50 约 1.1 m、偏置面阴影被提亮）。
    编码的 f32 量化在其余距离换算到位移 ≤ 约 22 mm。
    **不调 `groundDepthBiasClip` 的管线却开了开关**目前不存在（G-Buffer 只有一个顶点入口，五条管线
    共用），一旦新增这样的入口，那种图元的位置纹理 w 是 1.0、不会被反解。
16. **3D 高斯泼溅不投影、不接收阴影、不受光照**：高斯不进 G-Buffer / 阴影 caster，也不在
    光照 pass 里着色，片元直接输出预乘色；详见 [3D 高斯泼溅（Splat）](./splat.md)。

## 5. 故障排查

| 现象 | 排查 |
|---|---|
| 开了没有影子 | `casterCount > 0`？caster 是否 `translucent` / `show === false`？太阳传播方向在站点局地的「天」分量是否 < 0（光往下照）？物体是否在 10 km 内？`debugCastersDrawn` 是否 > 0 |
| 带 `origin` 的图元不出影 | 旧版 bug（caster 着色器不读 RTC 尾段），现已修复；仍不出时查 `window.__errors`、包围球是否落在级联盒内（`casterCulling = false` 做 A/B） |
| 表面出麻点 / 条纹（痤疮） | 加大 `slopeBiasTexels`（受光面的规则点阵）或 `normalOffsetScale`（1 → 1.5–2）；低太阳高度角 + 陡坡 + 掠射机位最容易出 |
| 物体根部漏光、影子与物体断开 | 偏置过大：减小 `normalOffsetScale` / `depthBiasMeters` |
| 影边锯齿、细线闪烁 | 开 PCSS；提高 `mapSize`；开 TAA |
| 影边随相机平移「爬」 | 不应发生（纹素对齐 + 步长阶梯）；确认是纯平移——旋转 / 变焦时步长会按阶梯跳一级，属已知限制 |
| 远处（> 1.5 km）影边偏硬、带颗粒、宽度不随遮挡物距离变 | 预期：缺省 PCSS 档下级联 2 不做遮挡体搜索，用固定 3 纹素半径的 22 点滤波——影边偏软但发颗粒，宽度恒定；只有 `'pcf3x3'` 档才是硬边 |
| 贴地面 / 近地模型上的影子与旁边地形上的影子错开约 1.5 m | 接收端应已精确反解（第 3 节）。确认该图元确实走 G-Buffer 的光照 pass（半透明 / 特效通道不接收）；偏置图元的**顶点**视深进入约 7.9 m（低机位近平面地板 1.913 m 时）以内的像素编码被钳、改走名义反解，仍有约 0.3–0.45 m 欠补（已知限制 15） |
| 半影里有细颗粒噪声 | 预期：22 次采样的噪声，屏空间静态；TAA 开启后会被时域平均；或改用 `'pcf3x3'` |
| 远处的细影（细杆、线杆的影子）在 PCSS 下断断续续、带颗粒 | 预期：影宽与阴影图纹素相当、半影比影子本身还宽（已知限制 14）；要连续细线用 `'pcf3x3'` 档，调小 `softness` 只能补上断口 |
| 级联边界处影边软硬突变 | 10% 过渡带内已做混合；仍嫌明显时加大 `softness` 让相邻级联的半影更接近，或提高 `mapSize` 缩小级联间的纹素差 |
| 改了 `mapSize` 后一帧没影子 | 不应出现：`setMapSize` 只置「需要重建」，旧纹理到下一次绘制的 `prepare` 才退役并重建（同一帧内完成）；若持续没有，查控制台的 `ShadowMap.prepare failed` |
| 海面上的影子偏硬或略错位 | 海面特效走旧接收端（绝对坐标 + 归一化 `depthBias`）；可调旧字段 `depthBias` |
| 阴影自动关闭并打印 `ShadowMap.prepare failed` | GPU 资源创建 / 校验失败时的自保：强制 `enabled = false`，按 `window.__errors` 里第一条 WebGPU 错误排查 |
| MASK 贴图（棋盘格 / 植被）的影子仍是整块实心 | 只对 `shadingModel: 'pbr'` 且 `alphaCutoff` 给出的图元生效（`prim.isAlphaMask`）；确认 caster 已注册、不是 legacy / unlit 材质，并查 `window.__errors` 是否有 `alpha-cutout pipeline creation failed`（管线被校验拒绝会回退普通深度管线）。按需建绑定与裁切管线异步构建完成前的那一帧也会投实心影子——只在首帧出现属正常 |

## 6. 性能与显存

| 项目 | 3×3 PCF（`filter = 'pcf3x3'`） | PCSS（`filter = 'pcss'`） |
|---|---|---|
| 每像素采样 | 9 次比较采样 | 级联 0 / 1：12 次遮挡体搜索（`textureLoad`），没搜到遮挡体时只再做 1 次中心比较采样就返回（亮像素仍为全亮）；有则再 22 次比较采样（最坏 34 次）。级联 2：固定 22 次。级联过渡带内（每级联远端 10%）评估两个级联，采样数翻倍 |
| 回退 | — | 半影窄于约 1.2 纹素（接触处）时走 3×3 PCF |
| 地表深度偏置反解（两个档都有） | 带阴影的变体每个受光像素多 1 次位置纹理读取（`textureLoad`，只读 w）；只有偏置像素再多几次标量运算（解码 + 两次除法，零额外采样）。普通像素除这次读取外零额外计算 | 同左 |
| 显存 | `3 × mapSize² × 4 B`：1024 → 12 MiB，2048 → 48 MiB，4096 → 192 MiB | 同左 |

深度 pass：每帧 3 个 depth-only render pass，绘制调用数 = 没被级联视锥裁掉的 caster 次数
（`shadow.debugCastersDrawn`）。深度 pass 与阴影采样只在 `enabled` 且有 caster 时产生；`updateFrame`
（级联拟合，纯 CPU）每帧都跑、不看开关（见开头）。GPU 耗时以真机实测
为准（设计目标：楼宇场景 1080p 下 PCSS 开 − 关 ≤ 1.0 ms、3×3 PCF ≤ 0.4 ms）。
alpha 裁切 caster（W3 · R2）只在其自身深度绘制上多一次 baseColor 纹理采样 + alpha 比较（普通 caster
仍走无 fragment 阶段的旧管线，零额外片元开销）。

## 示例页

- [135_shadow.html](http://localhost:3000/examples/135_shadow.html) —— 验收与演示页：一块平地上的
  三个同尺寸盒（绝对坐标 / origin RTC / 矩阵 RTC）、矮墙、细高柱、长墙；太阳高度角 / 方位角、
  滤波档、偏置、阴影图尺寸、TAA、8 个机位。快捷键 `S` 开关阴影、`F` 切滤波；`window.__shadow`
  暴露 `setSunElevation` / `setSunAzimuth` / `setCamera` / `setCameraAt` / `setFilter` / `state`。
- [107_lightingAndSensorFx.html](http://localhost:3000/examples/107_lightingAndSensorFx.html) ——
  楼宇注册为 caster，面板「楼宇阴影」开关（缺省开）。

## 相关文档

- [引擎架构](./architecture.md) — 阴影深度 pass 在每帧流程里的位置
- [时域抗锯齿](./taa.md) — TAA 的抖动只落在光栅化用的投影矩阵上，阴影接收端读的是未抖动的相机矩阵
