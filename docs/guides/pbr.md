# PBR 材质与色彩管线（PBR Materials）

`Model.fromGltfAsync({ shadingModel: 'pbr' })` 让 glTF 的金属度 / 粗糙度 / 法线 / 遮蔽 / 自发光贴图真正参与着色
（G-Buffer 材质通道 + GGX 直接光 + 解析 IBL），并把 HDR 场景缓冲统一为线性域——修掉「开后处理地表偏亮」的
二次 gamma。全部 opt-in：不开 PBR、不开后处理的页面着色器文本与像素**逐字节不变**。

> 设计稿：`.omc/plans/p0-pbr-design.md`（W1 范围与 defer 清单）；引擎侧契约见[引擎架构](./architecture.md)第 2 节。

## 目录

1. [大白话：这次改了什么](#1-大白话这次改了什么)
2. [术语](#2-术语)
3. [快速上手：给 glTF 模型开 PBR](#3-快速上手给-gltf-模型开-pbr)
4. [直接构造 PBR 图元](#4-直接构造-pbr-图元)
5. [参数表](#5-参数表)
6. [色彩域：统一线性 HDR](#6-色彩域统一线性-hdr)
7. [glTF 解析规则](#7-gltf-解析规则)
8. [示例页与验收探针](#8-示例页与验收探针)
9. [已知限制](#9-已知限制)
10. [相关文档](#10-相关文档)

---

## 1. 大白话：这次改了什么

- **以前**：物体上色是「老式塑料高光」（Blinn-Phong）。glTF 里的金属度、粗糙度、法线贴图读进来就丢，
  所有模型都像塑料；开「后处理（HDR）」时地表会被重复提亮一次（中灰抬 36%、深灰抬 146%）。
- **现在**：
  1. 延迟渲染的「每像素属性表」（G-Buffer）多了两列：材质（金属度 / 粗糙度 / 遮蔽 / 着色模型）和自发光；
  2. 新增一条物理着色路径（GGX）：金属会反射天空色、粗糙面高光变宽变暗、法线贴图让平面看起来有凹凸；
     **只给声明了 PBR 的模型用**，老模型仍走老路径，一个像素都不变；
  3. HDR 场景缓冲统一成「线性值」：地表 / 模型 / 透明 / 标注全部在线性域里计算，显示前才做**一次**
     色调映射 + gamma——地表不再偏亮，Bloom 阈值 1.0 也不再被地表误触发。
- **怎么证明没改坏**：`tests/loader/gltfPbrMaterial.spec.ts` 钉「旧 glb 顶点 / 索引逐字节不变 + 零 warn」，
  `tests/scene/modelPbr.spec.ts` 钉「缺省 legacy：子图元全部非 PBR、不上传辅助贴图、透明路由与旧路径相同」，
  `tests/postprocess/toneMappingDomain.spec.ts` 钉「线性地表走曲线后回到 LDR 显示色（±3/255）」。

## 2. 术语

| 术语 | 解释 |
|---|---|
| **G-Buffer / MRT** | 几何缓冲 / 多渲染目标：先把每个像素的属性（颜色、法线、位置、材质…）画进几张纹理，再统一算光照 |
| **BRDF / GGX / Smith / Schlick** | 双向反射分布函数 / 法线分布项 D（高光多宽）/ 遮蔽项 G（微表面互相挡光）/ 菲涅尔近似 F（掠射角更亮） |
| **metallic / roughness** | 金属度（1 = 金属：没有漫反射，颜色来自反射）/ 粗糙度（0 = 镜面，1 = 完全粗糙） |
| **F0** | 正入射反射率；非金属固定 0.04，金属 = 反照率 |
| **IBL** | 基于图像的光照：这里不用 cubemap，直接用引擎已有的物理大气天空 LUT（`AtmosphereSky` 的 `skyView`）当环境光 |
| **sRGB 显示域 vs 线性域** | 贴图 / 屏幕存的是 gamma 编码值（`pow(c, 1/2.2)`），物理计算前要解码（`pow(c, 2.2)`），显示前再编码一次 |
| **TBN / 切线** | 切线-副切线-法线局部坐标系；法线贴图里的 RGB 是这个坐标系里的向量，需要顶点切线（glTF `TANGENT`）才能转回世界空间 |
| **shadingModel** | 每像素的着色模型编号（材质通道 A）：0 = legacy Blinn-Phong、1 = PBR；由 `Primitive.isPbr` 在 G-Buffer 阶段写入 |
| **WBOIT** | 顺序无关加权透明（`TransparentPass`），透明图元不进 G-Buffer、不走 PBR |
| **惰性注入变体** | `LightingShader` 的锚点字符串拼接：只有含 PBR 图元或 HDR 线性的页面才会编译对应着色器变体 |

## 3. 快速上手：给 glTF 模型开 PBR

```ts
import { Viewer, Model, Cartesian3, Transforms, Matrix4, Camera } from 'cesiumgpu';

const viewer = new Viewer('cesiumContainer');
await viewer.initialize();
const ES = Camera.EARTH_SCALE;                      // 1 归一化 ECEF 单位 = 6378137 m

// 1) 太阳：direction 是光的传播方向（指向被照物），intensity 已含在 color 里
viewer.scene.lights[0].color = [1.0, 0.98, 0.9];
viewer.scene.lights[0].intensity = 1.2;

// 2) 加载模型：只多一个 shadingModel:'pbr'
const ecef = Cartesian3.fromDegrees(116.39, 39.86, 0);            // 米制 ECEF
const enu  = Transforms.eastNorthUpToFixedFrame(ecef);
const yUp  = Matrix4.fromRotationX(Math.PI / 2);                   // glTF Y-up → Z-up
const model = await Model.fromGltfAsync({
  url: '/data/model/drone.glb',
  scene: viewer.scene,
  modelMatrix: Matrix4.multiply(enu, yUp, new Matrix4()),
  scale: 1 / ES,                                   // glTF 1 单位 = 1 m
  shadingModel: 'pbr',                             // 缺省 'legacy'：与改造前逐字节相同
});

// 3)（可选）环境光来自物理大气天空：没有它时 IBL 退化为半球环境光（lights[0].color × ambientIntensity）
//    接线方式与 96 / 107 页相同：scene.aerialSource = () => ({ view, atmosphereParamsBuffer, sunDir })
```

什么会变、什么不变：

| | `shadingModel` 缺省 / `'legacy'` | `shadingModel: 'pbr'` |
|---|---|---|
| 着色 | Blinn-Phong（`pow(N·H, 32) × 0.3` 高光），金属度 / 粗糙度 / 法线 / 遮蔽 / 自发光贴图**不参与** | GGX 直接光 + 解析 IBL（有天空 LUT 时）+ 自发光叠加 |
| G-Buffer | 只写 albedo / normal / worldPos | 额外写 material（m / r / AO / 1）与 emissive |
| `alphaMode: 'BLEND'` | 半透明旧路径（WBOIT） | **相同**（PBR 透明 W2） |
| `alphaMode: 'MASK'` | 按 `baseColorFactor.a < 1` 判半透明 | 留在不透明通道，`alpha < alphaCutoff` 的片元 `discard`（写深度） |
| KTX2 贴图 | baseColor 经 `Ktx2Decoder` 解码 | baseColor + 四张辅助贴图都经 `Ktx2Decoder`（须先 `Ktx2Decoder.initialize()`） |

## 4. 直接构造 PBR 图元

页面自建几何（球、盒）也能走 PBR：`Primitive` 构造选项多两个字段——`pbr`（材质输入）与 `tangents`
（有法线贴图时必给，4 float / 顶点）。几何布局仍是 8 float / 顶点（position / normal / uv）。

```ts
import { Primitive, Color } from 'cesiumgpu';

// 设备纹理由页面创建（rgba8unorm：TEXTURE_BINDING | COPY_DST | RENDER_ATTACHMENT），经 writeTexture 上传
const normalMap: GPUTexture = makeNormalMapTexture(viewer.context.device);
const mrMap: GPUTexture = makeMetallicRoughnessTexture(viewer.context.device);

const prim = new Primitive(viewer.context, {
  vertices, indices,                              // Float32Array / Uint32Array（8 float / 顶点）
  color: new Color(0.9, 0.78, 0.55, 1),           // baseColorFactor（legacy 与 pbr 共用）
  pbr: {
    metallicFactor: 1,            // glTF 规范缺省 1
    roughnessFactor: 0.3,         // glTF 规范缺省 1
    emissiveFactor: [0, 0, 0],    // 线性 RGB 0..1（>1 截断，见 §5.2）
    occlusionStrength: 1,         // occlusionTexture.strength
    normalScale: 1,               // normalTexture.scale
    alphaCutoff: 0.5,             // 给数值 = MASK（`alpha < cutoff` discard）；不写 = OPAQUE
    doubleSided: false,           // true = cullMode none + 背面翻转法线 / 切线
    metallicRoughnessTexture: mrMap,   // ORM：B = metallic、G = roughness
    normalTexture: normalMap,          // 切线空间法线贴图（需要 tangents）
    occlusionTexture: occlusionMap,    // R 通道
    emissiveTexture: emissiveMap,      // sRGB 编码
  },
  tangents,                       // Float32Array，4 float / 顶点：xyz 单位切线、w = sign(N × T · B)
});
prim.setTexture(baseColorTexture);   // 可选：baseColor 贴图（与 legacy 同一个入口）
viewer.scene.addPrimitive(prim);
```

- `Primitive.isPbr`（只读）= 构造时给了 `pbr`；`PrimitiveCollection.hasPbr` = 任一不透明图元 `isPbr`。
  `Scene.render` 每帧用 `primitives.hasPbr && scene.pbr.enabled` 调 `LightingPass.setPbrActive`。
- 没有法线贴图就不要传 `tangents`（省一个顶点缓冲）；有法线贴图但没切线时着色器无法重建 TBN，
  页面应自己生成（`generateTangents` 在 `src/math/TangentSpace.ts`，glTF 加载路径已自动处理）。

## 5. 参数表

### 5.1 `scene.pbr`（`PbrConfig`）

| 字段 | 缺省 | 含义 |
|---|---|---|
| `enabled` | `true` | 总开关。`false` 时即使场景有 PBR 图元也不激活 PBR 着色变体（退回 legacy 着色） |
| `iblScale` | `1` | 解析 IBL 间接光强度乘子（`0` = 只有直接光，便于 A/B 标定；写入组 3 `PbrParams` UBO） |
| `derivativeTbn` | `false` | 屏幕导数 TBN 兜底（W1 预留：接缝 / 镜像 UV 有伪影，未启用） |

### 5.2 PBR 材质输入（`PrimitiveOptions.pbr`）

| 字段 | 缺省 | 含义 |
|---|---|---|
| `metallicFactor` | 1（glTF 规范；`ParsedMaterial` 缺省 1） | 金属度 0–1，与 `metallicRoughnessTexture.b` 相乘 |
| `roughnessFactor` | 1 | 粗糙度 0–1，与 `metallicRoughnessTexture.g` 相乘 |
| `emissiveFactor` | `[0, 0, 0]` | 线性自发光 RGB，**0..1（>1 截断**：emissive RT 是 rgba8unorm 经 `linearToSrgb` 编码，>1 无法表示；`KHR_materials_emissive_strength` 属 W2）；`emissive = emissiveFactor × (emissiveTexture ?? 1)`（缺贴图 = ×1；贴图按 sRGB 解码） |
| `occlusionStrength` | 1 | AO 强度：`ao = mix(1, occlusionTexture.r, strength) × SSAO`，只乘间接光 |
| `normalScale` | 1 | 法线贴图强度（切线空间 xy 乘子） |
| `alphaCutoff` | `undefined` | `undefined` = OPAQUE（不看 alpha）；给数值 = MASK（`alpha < cutoff` discard，仍写深度） |
| `doubleSided` | `false` | `true` 时 PBR 管线 `cullMode: 'none'` + `@builtin(front_facing)` 背面翻转 N / T |
| `metallicRoughnessTexture` | — | ORM 贴图：B = metallic、G = roughness（glTF 约定） |
| `normalTexture` | — | 切线空间法线贴图（需要 `tangents`） |
| `occlusionTexture` | — | 环境光遮蔽贴图，读 R 通道 |
| `emissiveTexture` | — | 自发光贴图（sRGB 编码） |

baseColor 仍走 `PrimitiveOptions.color` / `alpha` / `Primitive.setTexture()`（不进 `pbr` 对象）。
四张辅助贴图缺省时着色器按 flags 跳过采样（绑 1×1 占位），不会产生额外带宽。

### 5.3 模型选项（`ModelFromGltfOptions` 新增）

| 字段 | 缺省 | 含义 |
|---|---|---|
| `shadingModel` | `'legacy'` | `'legacy'` = 旧 Blinn-Phong（9 个模型页 / tileset / b3dm 零变化）；`'pbr'` = 传 `pbr` / `tangents` 给子图元 |

## 6. 色彩域：统一线性 HDR

**规范**（见 `src/scene/Scene.ts` 的 `render()`）：

| 模式 | 场景目标 | 写入方输出 | 显示编码 |
|---|---|---|---|
| `postProcess.enabled === false`（LDR） | 交换链 `preferredFormat` | **显示域**（与引入前逐字节相同） | 无 |
| `postProcess.enabled && toneMapping === 'none'` | 离屏 `rgba16float` | **显示域**（调试直通） | 无（直通） |
| `postProcess.enabled && toneMapping !== 'none'`（HDR） | 离屏 `rgba16float`（线性、可 >1） | **线性**（Lighting / Transparent / Overlay 在输出前 `pow(c, 2.2)`） | `ToneMappingPass` 一次（曲线 + gamma 1/2.2） |

- 判据单一来源：`outputLinear = postProcess.enabled && toneMapping !== 'none'`，每帧同步给
  `LightingPass.setHdrOutput(hdr, outputLinear)`、`TransparentPass.setOutputLinear(outputLinear)`、
  `OverlayPass.setOutputLinear(outputLinear)`；Background / Splat 用同源 `setToneMapped`。
- 透明 WBOIT 累积 RT（rgba16float）在 HDR 下加权的是线性色（更正确）；Composite 与压顶混合都在线性域完成。
- TAA 在 HDR 下自动变为线性域混合（无额外换算），LDR 仍是显示域原值混合（见 [taa.md](./taa.md) §6.4）。
- **`postProcess.bypassGlobeSurface` 已废弃**：字段保留、缺省 `false`。地表在 HDR 下已是线性值，旁路直通
  会把它钳到 [0,1] 压暗（暗部 / 中灰偏暗 ≥ 30%）。旧文档里的「地表旁路修法」不再需要。
- 有意变化：开 `postProcess` 的 4 个示例（96 / 107 / 136 `?hdr=1` / 120 开后处理时）地表观感变化——
  LDR 三段灰带在 HDR + ACES 下暗 / 中灰回到 ±3/255，白色按 ACES 肩部压到 ~0.9·c（设计行为）。

## 7. glTF 解析规则

`GltfLoader`（`src/loader/GltfLoader.ts`）：

- 解析 `pbrMetallicRoughness.metallicRoughnessTexture`、`normalTexture{index, texCoord, scale}`、
  `occlusionTexture{index, strength}`、`emissiveTexture`、`emissiveFactor`、`alphaCutoff`；
  `metallicFactor` / `roughnessFactor` 缺省改为规范值 **1 / 1**（旧缺省 0 / 0.5 无任何消费者）。
- 五张贴图统一走 `_resolveTexture`：`texCoord ≠ 0` → `console.warn` 一次并忽略（W1 只支持 TEXCOORD_0）；
  `KHR_texture_basisu` 优先（顶层 `source` 或 `extensions.KHR_texture_basisu.source` 都认），
  否则解码为 `ImageBitmap`；对应 `ParsedMaterial.*Texture` / `*Ktx2` 字段。
- 切线：mesh 有 `TANGENT` 属性 → 原样读入 `ParsedMeshPrimitive.tangents`（unweld 时按源索引重排）；
  没有 `TANGENT` 但材质有法线贴图且有 `TEXCOORD_0` → 调 `generateTangents`（`src/math/TangentSpace.ts`，
  glTF 的 +U 方向、`w = sign(N×T·B)`）；都没有 → 忽略法线贴图并 warn（不抛、不生成 NaN）。
- `Model.fromGltfAsync({ shadingModel: 'pbr' })` 时：四张辅助贴图（Bitmap → `copyExternalImageToTexture`，
  KTX2 → `Ktx2Decoder.decodeToGpuTexture`）上传为 `rgba8unorm` `GPUTexture`，记入模型、`destroy()` 时释放；
  只有实际有法线贴图且几何有切线时才把 `tangents` 交给图元。`alphaMode: 'BLEND'` 仍走半透明旧路径。
- **`KHR_materials_unlit`（W3 · R3）**：白名单已收录（`extensionsRequired` 不抛错）；材质
  `extensions.KHR_materials_unlit` 存在（空对象即算）→ `ParsedMaterial.unlit = true`。`Model` 对 unlit 材质
  **不构造 PBR 输入**（不上传辅助贴图、不进 PBR 管线），改走既有 `PrimitiveOptions.unlit`（`fs_unlit` 原样输出
  基色，零着色器改动）——legacy 与 pbr 两种 `shadingModel` 下都生效。其它 `KHR_materials_*` 仍不支持（W4）。
  **限制**：unlit 材质当前恒为单面剔除（`buildUnlitPipeline` 只有 `cullMode: 'back'` 一条变体，没有双面版本）——
  glTF 材质上的 `doubleSided: true` 对 unlit 不生效（`primitive.doubleSided` 仍为 `false`），需要双面渲染请改用
  PBR 着色模型。
- **glTF 节点 TRS 动画（W3 · R4）**：`ParsedGltfModel` 增 `nodes`（TRS / matrix / children / mesh，按 JSON 原序）
  与 `animations`（`translation` / `rotation` / `scale` 通道；`LINEAR` 向量 lerp / 四元数 slerp 最短弧、`STEP`、
  `CUBICSPLINE` Hermite，`output` 每帧 `[inTangent, value, outTangent]`、四元数分量求值后归一化）；
  `ParsedMeshPrimitive.nodeIndex` 指向所属节点。`nodeMatrix` 仍是初始世界矩阵——无动画 glb 的顶点 / 索引 /
  `nodeMatrix` 输出逐字节不变、不出现 `animations` 字段。`Model.animations` 给出 `{ name, duration }`；
  `model.playAnimation(index | name, { loop = true, speed = 1, startTime = 0 })`、`pauseAnimation()`、
  `updateAnimation(timeSec)`、`animationTime`；`fromGltfAsync({ animation })` 载入后自动播放。
  切换动画（再调 `playAnimation`）时先把全部节点复位到 glTF 静态 TRS 再求值新动画——上一条动画独有
  的通道值不会残留；`loop: false` 播到末帧后自动暂停（`animationPlaying` 变 false、逐帧回调摘除），
  仍可手动 `updateAnimation(t)` 回拖。按需渲染模式（`requestRenderMode: true`）下播放中的动画会持续出帧
  （`Scene.preFrameUpdaters` 非空即视为脏源）；host 不是 `Scene`（没有 `addPreFrameUpdater`）时 warn 一次并
  需手动 `updateAnimation` 驱动。
  **限制**：无蒙皮（skins）/ 形变（`weights` 通道忽略并 warn 一次）；动画模型 + TAA 会有拖影（无速度缓冲，W4）；
  图元包围球按图元矩阵更新（根级），节点摆幅超出初始局部球时可能被视锥剔除（W4 预留 padding）。

## 8. 示例页与验收探针

- 页面：[138_pbrMaterials.html](http://localhost:3000/examples/138_pbrMaterials.html)（`imagery: 'none'` 离线可跑）：
  5×3 球阵（metallic 0 / 0.5 / 1 × roughness 0.05 / 0.45 / 1.0）+ 法线贴图球 + 自发光块 +
  MASK 孔洞样件 + doubleSided 前后两面样件；面板有 **PBR / Legacy** 切换（重建同一场景做 A/B）与
  IBL 强度滑杆；`AtmosphereSky` 以 `scene.effects` + `scene.aerialSource` 接线（PBR IBL 的 `hasSky`）。
- 探针：`window.__pbr`：
  - `ready`（布尔，场景构建 + 首帧已提交）；`probe(x, y)` **异步**（`await`）GPU 回读画布设备像素
    `{ x, y, r, g, b, a }`（画布 reconfigure 出 `COPY_SRC`，本帧末尾 `copyTextureToBuffer`，与验收
    harness 同款配方）；`point(name, offset?)` 用当前相机投影某样件中心（可加局部米制偏移，如 mask
    孔洞格 `[0.28, 0, 0]`）返回画布像素坐标；`setMode('pbr' | 'legacy')`、`setIblScale(v)`、
    `setSunIntensity(v)`；`viewer` / `scene` 引用；`names()` 列出可探测的样件名。
- 端到端场景：`node scripts/e2e/run.mjs --only pbr-smoke`（`scripts/e2e/scenarios/pbr-smoke.mjs`）：
  断言 `__errors` 为空、`__pbr.ready === true`，并把 3 个探针数值写进 `details.probes`。
- CPU 参考：`src/math/Brdf.ts`（GGX D / Smith G / Schlick F / `envBrdfApprox` / 直接光与 IBL 参考实现，
  WGSL 与它同式）；`tests/math/brdf.spec.ts` 钉能量守恒 / 互易 / 归一化。局部光的 PBR CPU 参考是
  `evaluateLocalLightingPbr`（`src/scene/LocalLight.ts`，与 `LOCAL_LIGHT_PBR_WGSL_MODULE` 同式；
  `tests/scene/localLightPbr.spec.ts`）。
- 节点动画页：[139_gltfAnimation.html](http://localhost:3000/examples/139_gltfAnimation.html)（页面内纯 JS
  生成 GLB，离线）：父节点公转 + 子节点自转 + STEP 闪烁方块；`window.__anim` 暴露 `ready` / `time` /
  `playing` / `setTime(t)`（暂停并步进到 t，供周期闭合对拍：t=T 回到 t=0 姿态）/ `play()` / `pause()` /
  `probe(x, y)` / `projectLocal(e, n, u)`。

## 9. 已知限制

W1 范围内的取舍（W2 处理）：
- **局部光 GGX（W3 · R1 已落地）**：PBR 像素（`gShadingModel ≥ 1`）的局部光改走精确 GGX
  （`LightingShader.injectPbrCore` 在 pbr ∧ localLights 交叉变体里追加 `LOCAL_LIGHT_PBR_WGSL_MODULE`，
  像素内按 `gShadingModel` 在 `evaluateLocalLightsPbrWGSL` 与旧 Blinn-Phong 间分派）。与 W1 前的差别：
  - **不再计 `localLights.hemisphere`**（环境光由 `pbrIndirect` 独家提供，消除 W1 的双重半球环境光）；
  - `LocalLightManager.specularScale`（UBO `header.w`）× 着色器侧 `gGlobeSpecScale` 仍是高光总乘子；
  - 矩形面光沿用「最近代表点投影 + GGX」（无面积高光拉长；LTC 明确 defer W4）；
  - legacy 像素与 `pbr = false` 的变体文本逐字节不变（旧 `evaluateLocalLightsWGSL` 保留）。
- **alpha 裁切阴影（W3 · R2 已落地）**：`shadingModel: 'pbr'` 且 `alphaMode: 'MASK'`（`PrimitiveOptions.pbr.alphaCutoff`
  给出 → `Primitive.isAlphaMask`）的投影图元在阴影深度 pass 走独立裁切管线（`SHADOW_DEPTH_CUTOUT_SHADER`：
  `baseColor.a × baseColorFactor.a < alphaCutoff` → `discard`，双面 caster 走 `cullMode: 'none'`），投影带孔；
  legacy 图元与 OPAQUE caster 仍走旧深度管线（`SHADOW_DEPTH_SHADER` 文本不变）。详见 [级联阴影](./shadows.md)。
- **BLEND 透明 PBR** 未实现（透明图元走 WBOIT 前向着色，无 GGX 变体；`alphaMode: 'MASK'` + unlit 材质
  的 alpha 裁切也不生效——`fs_unlit` 不看 alpha）。
- **IBL 是解析近似**：6 方向天空辐照采样 + `EnvBRDFApprox` split-sum；没有粗糙度卷积 cubemap / SH9，
  金属会反射天空色但不会反射场景里的其它物体；`iblScale` 真机观感标定以示例页为准。
- **`KHR_materials_*`**：W3 只支持 `KHR_materials_unlit`（见 §7）；`emissive_strength` / clearcoat /
  transmission / volume / ior / sheen / `KHR_texture_transform` 等未解析（`extensionsRequired` 门禁仍会拒绝
  未知 required 扩展）；每贴图独立 sampler 与 `TEXCOORD_1` 不支持（`texCoord ≠ 0` 忽略）。
- **glTF 节点动画**（W3 · R4）：只做节点 TRS（无蒙皮 / 形变；`weights` 通道忽略并 warn 一次）；节点动画
  逐帧重算父子世界矩阵并写入 `prim.modelMatrix`，但 TAA 对动画模型有拖影（无速度缓冲，W4）；模型包围球随
  根矩阵更新，节点摆幅远超初始局部球时可能被视锥剔除。
- **没有切线时的屏幕导数 TBN** 未启用（`scene.pbr.derivativeTbn` 预留 `false`）；无 `TANGENT`、无 UV 的
  法线贴图会被忽略。
- **色彩残留**：多数内置特效未按 HDR 线性化（见 [effects.md](./effects.md) 第 11 节）；96 页海洋的折射
  采样源 `scene.sceneColorHistory` 在 HDR 下变为线性值，需真机复核；gamma 统一用 `pow(c, 2.2)` 近似
  sRGB（暗部差 ≤ 1–2/255，全链一致闭合）。
- **色彩口径**：glTF 贴图 / PBR albedo RT 的编解码用精确 sRGB EOTF（`src/math/ColorSpace.ts`，
  与 WGSL 同式）；HDR 场景缓冲的线性化与显示编码（Lighting / Transparent / Overlay / ToneMapping）
  统一用 gamma 1/2.2 近似（`pow(c, 2.2)`），两种曲线在暗部差 ≤ 1–2/255。
- **性能**：G-Buffer 多 2 张 rgba8unorm（+8 B/px，1080p +16 MB）；PBR 图元进 G-Buffer 时多采样 4 张纹理
  （着色器共 10 张片元纹理，仍在 16 张上限内）；只有含 PBR 图元或 HDR 线性的页面才编译新变体。
- **非均匀缩放下的切线**：`worldTangent` 用 `normalMatrix`（模型矩阵逆转置）变换，对法线正确，但切线在
  非均匀缩放下会被拉斜；片元端 Gram-Schmidt 只能部分补偿（正交化后方向仍略偏）。均匀缩放 / 无缩放下精确。
- **`toneMapping: 'none'` 调试直通与 PBR**：直通模式下 PBR 像素（`gShadingModel ≥ 1`）在线性域 → 输出前由
  `TAIL_PASSTHROUGH_PBR` 做 `pow(c, 1/2.2)` gamma 编码到显示域（不做色调映射）；legacy / 地表 / unlit 像素
  已是显示域，原样直通（`tests/scene/pbrLighting.spec.ts` 钉住尾段文本）。
- **大气透视（AP）雾的混合域**：HDR 线性化后 `LightingPass` 仍在线性化之前的显示域里按旧系数混入 AP 雾
  （与 LDR 观感一致），再统一 `pow(2.2)` 转线性——即雾不是物理线性域的散射；属已知残留，W2 随大气
  透视重做统一。

## 10. 相关文档

- [引擎架构](./architecture.md) — G-Buffer 五个 MRT、材质通道与 worldPos.w / normal.w 契约、色彩域
- [级联阴影](./shadows.md) — 阴影深度 pass 与 G-Buffer 的插入点
- [TAA 时域抗锯齿](./taa.md) — HDR 线性域混合口径（§6.4）
- [特效系统](./effects.md) — 色彩域契约与已知残留（§11）
- [API 参考](../api/index.html) — `Model` / `Primitive` / `Scene` 完整签名
