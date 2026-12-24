/**
 * ForestMarchShader - 替身图集步进（Impostor March）运行时 WGSL（纯字符串模块，不 import 任何内部模块）。
 *
 * 大白话：每棵树先画一个看不见的「盒子」（或朝向相机的矩形），盒子的每个像素在片元着色器里
 * 沿视线往里走，边走边查图集里「这个方向、这个位置第一片叶子离观察者多远」，走到对上的
 * 那一层就算命中——于是树不是一张纸片，绕着看有真实视差，还能自己写深度参与遮挡。
 * 第 2 轮新增：① 着色改用「树冠球面法线」+ 包裹光照，与引擎地表同一曝光口径，直射项再乘**坡向受光**
 * （记录里的地表法线 → 朝阳坡亮、背阴坡暗，林冠明暗跟着山形走）；② 每棵树脚下画一个椭圆落影
 * （贴地四边形、乘法混合；远景 LOD 环的巨型替身不画）；③ 图集是 3 层 `texture_2d_array`
 * （3 个树变体），逐变体元数据走 uniform 数组；④ 雾 1.5 km 以外才起作用（第 4 轮由 300 m 改）；⑤ 120~320 m 以远的
 * 覆盖率阈值封顶 0.45（树只剩十来个像素时不被背后暗地形镂空）；⑥ 按命中点叠加叶簇尺度的值噪声
 * （覆盖率抠缺口 + 反照率明暗），补图集被放大处的近景细节（范围与层数见第 3 轮 ③）。
 *
 * 第 3 轮（R1 树干 / R2 树冠）：① 近景（< 55 m）树干按「笔直圆台」解析求交与解析轮廓（图集 4 cm 纹素放大后是
 * 阶梯锯齿 + 横向断带），圆柱径向法线 + 宽包裹 + 环境光下限 + 程序化纵向树皮纹；② 叶片包裹收窄到 0.15、
 * 环境项 × 0.72、树冠内深度衰减（命中点凹进树冠椭球包络越深越暗）、逐树色相 / 明度差加大；③ 近景叶簇细节
 * 两层三维噪声（配合覆盖率抠缺口，只抠叶片不抠树皮）+ 最近两排林冠的叶团明暗（二维值噪声）；④ 近景颜色 /
 * 法线采样调细一级（m.marchLod 不动）；⑤ 树皮基色提亮到 (0.26, 0.19, 0.13)；⑥ 修了潜伏缺陷：朝相机矩形与
 * 落影四边形的角点原来按顶点序号现算，第二个三角形错位 → 160 m 外的树缺半个矩形、落影多一片鬼影
 * （现改读顶点槽 0 的 RECT_CORNERS，矩形 / 盒两种代理逐像素一致）。
 *
 * 第 5 轮（R5 近景真网格带 / 林下遮罩）：
 * ① `vs_mesh` / `fs_mesh`：相机周围 ~30 m 内的树直接画程序化树网格（顶点槽 0 = 网格 VB，location 0/8/9/10），
 *    命中后的着色抽成 `shadeSurface(...)` 与替身 `fs_main` 共用（树冠球面法线混合、包裹光照、叶背透光、坡向受光、
 *    林分噪声、树冠内深度变暗、逐树色调、雾、输出域 flags）；`plantBegin` 加近景判据 `nearMeshGone`（替身端
 *    整株剔除），`vs_rect` 删掉「相机进盒 → 贴近平面的全屏矩形」分支（改为退化三角形）；
 * ② 解析树干按根颈外扩分两段圆台求交（`trunkHitRoot`：根颈段 / 笔直段，半径 = 笔直段 × (1 + 0.7·exp(−y/0.35))）；
 * ③ 林下遮罩取代逐树乘法落影：`vs_shadow` / `fs_shadow` 写遮蔽量（椭圆落影 + 树根接触暗化，25→55 m 线性淡出）、
 *    `fs_groundMask` 全屏地被（低频斑驳 + 近景细碎地被，按 G-Buffer 深度反投影到地面世界 EN）、`fs_maskComposite`
 *    把场景色乘 `1 − maskStrength·s`——全部 max 混合进离屏 r8unorm，重叠处取最暗、不越乘越黑；`ForestU` 追加
 *    `invViewRotProj`（反投影）与 `near`（nearMeshM / band / maskStrength）→ 672 B。
 *
 * 第 6 轮（林地地表 / 近景交接 / 林冠体积与色调 / 树干与太阳）：
 * ① `fs_floorComposite` + `fs_floorBlit`：地表合成升级为「程序化林地着色」——读场景色副本 + G-Buffer 深度，
 *    地形像素保留场景亮度作宏观明暗（lRef 0.045 线性 / 0.243 显示）、颜色换成程序化苔藓/枯叶色板（大斑驳 6~20 m、
 *    中尺度 0.5~2 m、细颗粒 3~12 cm 与像素尺度微颗粒 —— 各层按足迹淡出），空地圆内铺偏亮草地色，近 0.85 → 远 0.45 混合
 *    （掠射角提到 0.95 盖掉横向拉丝）；色板另乘太阳色温 / 低太阳压暗；`ForestU` 追加 `groundParams` 与 `clearings[4]` → 752 B；
 * ② 近景交接：`nearMeshBandM` 8 → 14，交接带内替身 mip 封顶 1.5、近景真网格侧对比 ×0.95；
 *    叶片改为折痕菱形（见 ProceduralTree），叶背环境光 ×1.3；
 * ③ 林冠：坡向权重 1.9 → 3.3 / 下限 0.12 / 上限 1.85、树冠球面法线改由「横向偏移 + 球面朝向观察者分量」重建（横向权重 3.3，
 *    粗 mip 的命中深度不可信时也能给出中心亮 / 冠缘暗 → 空中与远景读得出单株）、林分斑块 60~200 m（明度 / 色相，顶点阶段按树根 EN
 *    算好 flat 插值）、尺度类明度差、约 6% 个体秋色、远景环加大 mip 偏置 +0.9 级；替身环境项 0.60 → 0.55、直射 0.52 高度衰减；
 * ④ 树皮：程序化纵纹上再叠世界坐标噪声的苔藓 / 深浅斑块（贴地更多）；`vs_mesh` 实例级非均匀缩放（宽 / 高 ±15%，只作用于真网格）。
 *
 * 算法移植自 SamG-Coder/SmartImposter-WebGPU (MIT)：`harness/src/techniques/forest/march.wgsl`
 * （`atlas_uv / in_frame / solid / coverage_at / march_frame / pick_frame / fs`）、
 * `forest/shared.wgsl`（`plant_lod_rand`、`place`）、`shaders/common.wgsl`（`pcg / hash2 / rnd01`、
 * `oct_* / hemi_oct_*`、`frame_basis / frame_dir`、`tree_tint`）。与参考实现的差异：
 *  1. 相机用引擎共享相机 UBO（`CameraUniforms`，336 B）：实例位置是「相对森林锚点的归一化
 *     ECEF 偏移」，全程算相机相对量再乘 `viewRotProj`（含 TAA 抖动）——深度与 G-Buffer 同一投影；
 *  2. 图集是单层 mip 链的 `texture_2d_array`（层 = 变体，`uvScale = 1`），base level 2× 超采样，
 *     级别换算见 `fs_main`；采样后除以覆盖率再解码（预乘）；
 *  3. 视线方向取片元插值位置的归一化（相机在相机相对系原点）——不必反投影，自带抖动；
 *  4. 画距末段 20% 的溶解在顶点阶段按种子逐株判定（落影与树用同一个判定，一起消失）；
 *     片元开头先按「本帧深度副本」提前剔除；
 *  5. 命中后写 `@builtin(frag_depth)`（命中点过 `viewRotProj` 取 z/w，常规深度 [0, 1]，大 = 远）；
 *  6. 自着色：太阳直射 = albedo × E × 包裹(N·L)（**无 /π**，同 `LightingShader.computeDirectionalLight`
 *     的 `albedo * NdotL * light.color` 口径）+ 叶背透光 + 半球环境光 × AO + 距离雾。
 *
 * 绑定组（只用 group 0）：0 相机 uniform | 1 ForestU | 2 albedoAO | 3 normal | 4 depthCov |
 * 5 sampler | 6 depthCopy（`texture_depth_2d`）| 7 shadeMask（`texture_2d<f32>`，仅合成管线用独立的组布局）。顶点槽 0 = 盒 / 矩形角点（location 0）
 * 或近景网格 VB（location 0/8/9/10），槽 1 = 实例（`stepMode:'instance'`，20 B：location 1/2/3）。
 *
 * 第 9 轮（地表掠射角，修第 8 轮引入的竖向拉丝回归）：`fs_floorComposite` 的地面足迹改用两个屏幕导数（`stepX/stepY`，
 * 放在提前返回之前以保证一致控制流）：latPx = 沿 x 一像素的地面位移、footT = 沿 y 一行的地面位移（含地形坡度）→
 * grazing = smoothstep(GRAZE_A0, GRAZE_A1, footT / latPx)（视线与地面的真实夹角，不再拿相对水平面的俯角代替），
 * 世界层淡出一律用 footFade = mix(footOld, footT, grazing)；掠射角补回的明暗 isoLf = 世界大色斑（48 / 24 / 9 m，按 footT 淡出）
 * + 极坐标足迹坐标 (方位角, asinh(Hc/sc)) 里的 16 / 8 像素细颗粒；色板斑块在掠射时也改取 9 m 大色斑；世界层起伏系数在掠射时
 * 改略提（草地 1 + 0.25·grazing、林地 1 + 0.15·grazing）；小径细噪乘 wS2。非掠射像素（grazing = 0）逐位不变 → hill / aerial 不受影响。
 */

/** uniform 里可容纳的树变体数上限（数组长度；实际层数 = 图集层数）。 */
export const FOREST_MAX_VARIANTS = 4;

/** `ForestU` 字节数：13 个标量 vec4 + 6 × array<vec4, 4> + invViewRotProj(mat4x4) + near(vec4) + groundParams(vec4) + clearings(array<vec4, 4>) = 208 + 384 + 64 + 16 + 16 + 64 = 752 B（全部 16 B 对齐）。 */
export const FOREST_UNIFORM_BYTES = 752;

/** `ForestU` 各成员的字节偏移（CPU 打包与 WGSL 结构体逐成员对账）。 */
export const FOREST_UNIFORM_OFFSETS = {
  anchorHi: 0,
  anchorLo: 16,
  enuE: 32,
  enuN: 48,
  enuU: 64,
  sunDir: 80,
  sunColor: 96,
  sky: 112,
  ground: 128,
  fog: 144,
  atlas: 160,
  params: 176,
  shadow: 192,
  // 逐变体数组（每项 16 B，下标 = variant）
  varCenterRadius: 208,   // array<vec4, 4>：xyz 包围盒中心，w 包围球半径
  varBminFrame: 272,      // array<vec4, 4>：xyz 包围盒最小角，w frameHalf
  varBmaxHeight: 336,     // array<vec4, 4>：xyz 包围盒最大角，w 树高
  varCrown: 400,          // array<vec4, 4>：xyz 树冠中心，w 树冠水平半径
  varCrownSpan: 464,      // array<vec4, 4>：x 树冠底，y 树冠顶
  varTrunk: 528,          // array<vec4, 4>：主干解析圆台 x 根部半径，y 顶端半径，z 顶端高度
  // 第 5 轮追加（保持上面全部偏移不变）
  invViewRotProj: 592,    // mat4x4<f32>：未抖动相机相对投影（proj·viewRot）的逆——地被遮罩由像素 + G-Buffer 深度反投影地面位置
  near: 656,              // vec4：x = nearMeshM（米），y = nearMeshBandM（米），z = maskStrength（林下遮罩强度），w 未用
  // 第 6 轮追加（地表程序化林地着色）
  groundParams: 672,      // vec4：x = 地面平均亮度参考 lRef（场景色所在域：线性 HDR 用 FOREST_FLOOR_LUM_REF_LINEAR，显示域用 pow(·, 1/2.2)），y = 相机离地高（米；俯瞰调色档门限 + 掠射角团块坐标），zw 未用
  clearings: 688,         // array<vec4, 4>：林间空地圆 xyz = (eM, nM, radiusM)（相对锚点 ENU 米；radiusM ≤ 0 = 空槽）
} as const;

/** 每实例记录字节数：posRel f32×3 + yawScale u32 + data u32。 */
export const FOREST_INSTANCE_BYTES = 20;

/** 雾起点（米）：近于它的像素不吃雾（第 4 轮 300 → 1500：中景 300~900 m 不再被雾蒙灰、与天空色温对齐）。 */
export const FOREST_FOG_START_M = 1500;

/** 近景真网格带半径缺省值（米）：相机到树冠中心距离 < `值·(0.92 + 0.16·hash(色调种子))` 的树改画程序化树网格。 */
export const FOREST_NEAR_MESH_M = 30;
/** 近景交接抖动带缺省宽度（米）：CPU 选近景实例的半径 = `FOREST_NEAR_MESH_M + 值`（须 ≥ `FOREST_NEAR_MESH_M·1.08`，否则抖动带里的树两边都不画）。第 6 轮 8 → 14（26~40 m 逐树抖动交接）。 */
export const FOREST_NEAR_MESH_BAND_M = 14;
/** 林下遮罩强度缺省值：场景色乘 `1 − 值·s`（s = 遮罩量 ∈ [0, 1]）。 */
export const FOREST_MASK_STRENGTH = 0.85;
/** 椭圆落影与树根接触暗化随相机距离线性淡出的起点 / 终点（米）：超过 25 m 开始淡出、55 m 归零（消掉掠射角下的横向暗条）。 */
export const FOREST_SHADOW_FADE_M = 25;
export const FOREST_SHADOW_FADE_END_M = 55;
/** 近景细碎地被（尺度 0.25~1 m）只在相机多近以内出现（米；22 m 起淡出、到此归零）。 */
export const FOREST_GROUND_FINE_NEAR_M = 35;

// ── 第 6 轮：地表程序化林地着色的色板与系数（线性反照率；WGSL 以 ${} 内插同一数值）──
/** 林地色板 A：苔藓 / 落叶绿褐（线性）。 */
export const FOREST_FLOOR_MOSS: readonly [number, number, number] = [0.055, 0.085, 0.030];
/** 林地色板 B：枯叶褐（线性）。 */
export const FOREST_FLOOR_LITTER: readonly [number, number, number] = [0.085, 0.060, 0.032];
/** 空地受光草地色（线性；比苔藓亮约 1.6× → 显示域亮约 24%，落在「比周围亮 15~25%」）。 */
export const FOREST_FLOOR_GRASS: readonly [number, number, number] = [0.088, 0.146, 0.052];
/**
 * 地表程序化着色的曝光倍率（线性）：色板本身是很暗的「反照率」（苔藓亮度 0.075、枯叶 0.063），
 * 与林冠同一盏太阳的口径下要抬到画面亮度（≈ 1.5×：阴影里的林地地表显示亮度约 90/255，不再是 43/255 的暗绿绒布）。
 */
export const FOREST_FLOOR_EXPOSURE = 1.5;
/** 地面平均亮度参考 lRef（线性域）：0.045 → 显示域 pow(0.045, 1/2.2) ≈ 0.243（该影像林下地面像素的典型亮度）；显示域取 pow(值, 1/2.2)。 */
export const FOREST_FLOOR_LUM_REF_LINEAR = 0.045;
/** 程序化地表与场景色的混合系数 k：近处（≤ nearMeshM）0.85 → 远处 0.45（保留影像大轮廓）。 */
export const FOREST_FLOOR_K_NEAR = 0.85;
export const FOREST_FLOOR_K_FAR = 0.45;
/** 空地圆最多个数（= ForestU.clearings 数组长度）。 */
export const FOREST_MAX_CLEARINGS = 4;
// ── 第 7 轮：空地草地细节 / 远距地面 / 林冠远距压暗（WGSL 以 ${} 内插同一数值）──
/** 空地裸土斑色（线性；2~6 m 尺度噪声高处露出；比草地暗一档的灰褐，不再偏红发粉）。 */
export const FOREST_FLOOR_SOIL: readonly [number, number, number] = [0.068, 0.058, 0.038];
/** 空地里踩踏小径的浅色干草 / 土色（线性；比草地亮约 25%，偏灰黄不偏红）。 */
export const FOREST_FLOOR_PATH: readonly [number, number, number] = [0.145, 0.140, 0.090];
/** 空地内程序化草地的权重下限（第 7 轮 0.92 → 0.98：残留影像 ≤ 2%，远处草地的淡横向条纹消失）。 */
export const FOREST_FLOOR_K_GRASS = 0.98;
/** 远距（60~140 m 外渐变）地面的程序化权重下限。 */
export const FOREST_FLOOR_K_FAR_PLANE = 0.97;
/** 远距林下地面换成的「林内暗绿」色（线性；60~140 m 外渐变）。枯叶褐在掠射角下会被透视拉成竖向长条、
 *  还被远环巨型替身之间的缝露出来 → 远地面统一换成暗绿，只留噪声明暗。 */
export const FOREST_FLOOR_FAR: readonly [number, number, number] = [0.030, 0.054, 0.026];
/** 远距（60~140 m 外渐变）林下地面换成上面暗绿色的比例（空地只换 15%：保留亮斑）。 */
export const FOREST_FLOOR_FAR_MIX = 0.85;
/**
 * 第 8 轮：程序化林下地表的「作用距离」——超过森林外沿后不再给地面换色（5800 → 6400 m 渐变回原场景色）。
 * 否则山脊凹口里透出来的几十公里外的远山也被刷成均匀的暗橄榄色一条（aerial 脊线上的直边色带）；换回场景色后
 * 它是引擎距离霾洗过的浅灰蓝，与天际融为一体。
 */
export const FOREST_FLOOR_REACH0_M = 5800;
export const FOREST_FLOOR_REACH1_M = 6400;
/** 第 9 轮：掠射判定门限 —— aniso = 沿视线足迹 / 横向足迹 = 1 / sin(视线与地面的夹角)：到 A0（≈5.7°）开始起算、到 A1（≈2.6°）
 *  算满掠射。平地上与第 8 轮的 sinDep 0.10 / 0.045 等价（眼高 1.7 m 约 17 m 起算，近处地面 grazing = 0 → 近景观感不变）。 */
export const FOREST_FLOOR_GRAZE_ANISO0 = 10;
export const FOREST_FLOOR_GRAZE_ANISO1 = 22;
// ── 第 8 轮：近景 ↔ 远景按「距离 d」连续过渡（删掉「是不是远景环」的着色阶跃）──
/** 远带权重 `fw = smoothstep(W0, W1, d)` 的起止距离（米）；d = 相机到这株树冠心的距离（每实例常量 v.misc.y）。 */
export const FOREST_FAR_W0_M = 1700;
export const FOREST_FAR_W1_M = 3000;
/** 远带（fw → 1）在俯瞰调色档下的亮度倍率（线性）：按相机高出树根 camH 在 380~470 m 之间从 LOW 过渡到 HIGH。
 *  低相机（空中 300 m，看远林是侧光面、底色本就更亮）→ LOW；高俯瞰（700 m，俯看冠顶 / 冠间缝）→ HIGH。 */
export const FOREST_RING_GAIN = 0.88;
export const FOREST_RING_GAIN_LOW = 0.45;
/** 远带吃雾的比例（相对场景雾 f(d)；同一份雾色，只是远带不吃满 —— 否则比低空天色还亮，天与地平线明暗倒挂）。 */
export const FOREST_RING_FOG = 0.20;
/** 远带降饱和比例：c = mix(lum, c, 1 − RING_DESAT·aerK·fw)（引擎距离霾已经把远带拉灰，这里只再收一点点）。 */
export const FOREST_RING_DESAT = 0.06;
/** 中远距（320~900 m 渐变）替身的压暗量（线性；仅俯瞰调色档）。 */
export const FOREST_FAR_DIM = 0.08;
/** 远带粗 mip 解码分母（覆盖率）的下限：边缘纹素覆盖率可低到 0.02，1/cov 会把 8 位量化噪声放大成暗点。 */
export const FOREST_RING_COV_MIN = 0.25;
/** 俯瞰调色档的整体亮度倍率（线性；冠间遮挡 / 横向权重把冠缘压暗后把林冠均值抬回 70~76）。 */
export const FOREST_AER_GAIN = 1.08;
/**
 * 「俯瞰调色档」门限（相机高出树根的米数 camH）：低于 H0 完全用第 6 轮的低机位观感（山坡 52 m / 林内 1.7 m 机位
 * 实测 camH ≤ 150 m，不退步）；高于 H1 全量启用第 7 轮的俯瞰对比增强（空中 300 m 机位 camH 279~378 m、700 m 俯瞰 ≈ 600+ m）。
 * 0 ↔ 1 之间平滑过渡（随相机升降连续，不跳变）。
 */
export const FOREST_AER_CAM_H0_M = 170;
export const FOREST_AER_CAM_H1_M = 250;
/** 冠间遮挡：命中点越靠冠缘越暗的最大遮蔽量（与 mip 级无关，粗 mip 也生效；仅俯瞰调色档）。 */
export const FOREST_RIM_OCC = 0.40;
/** 树冠球面法线的横向权重：俯瞰调色档 4.5（每株亮顶 + 暗缘更分明）；低机位保持第 6 轮 3.3。 */
export const FOREST_CROWN_LAT = 4.5;
export const FOREST_CROWN_LAT_LOW = 3.3;
/** 坡向受光斜率增益：低机位（第 6 轮）3.3；俯瞰调色档 ×1.3 → 4.3，并放宽上下限（0.12~1.85 → 0.10~2.0）；
 *  远带（fw → 1，仅俯瞰档）收回到 2.0（0.45~1.50）：远脊不再被坡向放大成比天空还亮的带，只留林分斑块与坡向的适度起伏。 */
export const FOREST_SLOPE_GAIN_LOW = 3.3;
export const FOREST_SLOPE_GAIN = 4.3;
export const FOREST_SLOPE_GAIN_FAR = 2.0;
export const FOREST_SLOPE_MIN_LOW = 0.12;
export const FOREST_SLOPE_MIN = 0.10;
export const FOREST_SLOPE_MIN_FAR = 0.45;
export const FOREST_SLOPE_MAX_LOW = 1.85;
export const FOREST_SLOPE_MAX = 2.0;
export const FOREST_SLOPE_MAX_FAR = 1.50;
/** 贴脸（< 2.6 m）叶片叶背环境光的额外抬升 + 近距整体提亮（树冠内仰视 / 贴脸仰视中心 lum 33 → ~50–58）。 */
export const FOREST_LEAF_NEAR_BACK = 1.15;
export const FOREST_LEAF_NEAR_LIFT = 0.22;

export const FOREST_MARCH_WGSL = /* wgsl */`
// CameraUniforms：布局单一来源 = src/renderer/CameraUniforms.ts（336 B）
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>,  // @224 (8B)
  viewRotProj     : mat4x4<f32>,   // @240 (64B) RTC: proj·viewRot（view 平移置零，含 TAA 抖动）
  camHi           : vec4<f32>,     // @304 (16B) 相机位置 double-single 高位
  camLo           : vec4<f32>,     // @320 (16B) 低位
}

// ForestU：全部 vec4 / vec4 数组 + 1 个 mat4x4，共 752 B（偏移见 ForestMarchShader.FOREST_UNIFORM_OFFSETS）
struct ForestU {
  anchorHi : vec4<f32>,            // @0   森林锚点（绝对归一化 ECEF）double-single 高位
  anchorLo : vec4<f32>,            // @16  低位
  enuE     : vec4<f32>,            // @32  锚点 ENU：东
  enuN     : vec4<f32>,            // @48  北
  enuU     : vec4<f32>,            // @64  天（植物的「上」）
  sunDir   : vec4<f32>,            // @80  xyz = 指向太阳的单位向量（ECEF）
  sunColor : vec4<f32>,            // @96  rgb = 太阳颜色（线性），w = 强度
  sky      : vec4<f32>,            // @112 rgb = 半球环境光·天端（线性）
  ground   : vec4<f32>,            // @128 rgb = 半球环境光·地端（线性）
  fog      : vec4<f32>,            // @144 rgb = 雾色（线性），w = 雾密度（1 / 米）
  atlas    : vec4<f32>,            // @160 x = grid，y = baseRes，z = levels，w = pixelAngle（rad）
  params   : vec4<f32>,            // @176 x = maxDistance（米），y = boxNear（米），z = brightness，w = frameCount·2 + linearFlag
  shadow   : vec4<f32>,            // @192 x = 落影中心系数（如 0.62），y = 落影抬升（米），z = 顺阳拉伸，w 未用
  // 逐变体数组长度写字面量 4（= TS 常量 FOREST_MAX_VARIANTS；uniform 布局守卫的静态求值只展开字符串常量，数字插值会被换成
  // 占位符 → 数组长度必须是字面量。二者一致由 tests/examples/forestPage.spec.ts 守卫）
  varCenterRadius : array<vec4<f32>, 4>,  // @208  xyz 包围盒中心（植物空间，米），w 包围球半径
  varBminFrame    : array<vec4<f32>, 4>,  // @272  xyz 包围盒最小角，w frameHalf
  varBmaxHeight   : array<vec4<f32>, 4>,  // @336  xyz 包围盒最大角，w 树高
  varCrown        : array<vec4<f32>, 4>,  // @400  xyz 树冠中心，w 树冠水平半径
  varCrownSpan    : array<vec4<f32>, 4>,  // @464  x 树冠底，y 树冠顶
  varTrunk        : array<vec4<f32>, 4>,  // @528  主干解析圆台：x 根部半径，y 笔直段顶端半径，z 笔直段顶端高度（米）
  invViewRotProj  : mat4x4<f32>,      // @592 未抖动相机相对投影（proj·viewRot）的逆：地被遮罩反投影用（第 5 轮）
  near            : vec4<f32>,        // @656 x = nearMeshM（米），y = nearMeshBandM（米），z = maskStrength，w 未用
  groundParams    : vec4<f32>,        // @672 x = 地面平均亮度参考 lRef，y = 相机离地高度（米，第 8 轮：俯瞰调色档门限；第 9 轮：掠射角团块坐标），zw 未用
  clearings       : array<vec4<f32>, 4>,  // @688 林间空地圆 xyz = (eM, nM, radiusM)（ENU 米；z ≤ 0 = 空槽）；长度 4 = FOREST_MAX_CLEARINGS
}

@group(0) @binding(0) var<uniform> camera : CameraUniforms;
@group(0) @binding(1) var<uniform> fu : ForestU;
@group(0) @binding(2) var atlasAlbedo : texture_2d_array<f32>;
@group(0) @binding(3) var atlasNormal : texture_2d_array<f32>;
@group(0) @binding(4) var atlasDepth  : texture_2d_array<f32>;
@group(0) @binding(5) var atlasSampler : sampler;
@group(0) @binding(6) var depthCopy : texture_depth_2d;
@group(0) @binding(7) var shadeMask : texture_2d<f32>;   // 林下遮罩（r8unorm，屏幕尺寸）：合成 pass 逐像素取遮蔽量
@group(0) @binding(8) var sceneColorTex : texture_2d<f32>; // 场景色（第 6 轮地表合成读它 / 回写 pass 读离屏地表色；只在专用布局的管线里用）

const PI : f32 = 3.14159265;
const EARTH_RADIUS : f32 = 6378137.0;   // 归一化 ECEF ↔ 米
const SHELL : f32 = 0.12;               // 实心壳厚度（以树包围球半径为单位）
const TRANS : f32 = 0.5;                // 叶背透光系数
const LOD_BIAS : f32 = -0.75;           // mip 级偏置（参考实现同值）
const SHADOW_MAX_SCALE : f32 = 1.6;     // 尺度大于它的实例（远景 LOD 环的巨型替身）不画落影、不进近景网格
const BARK_COLOR : vec3<f32> = vec3<f32>(0.26, 0.19, 0.13);   // 树皮线性反照率基色 = ProceduralTree.TREE_BARK_COLOR
const FOG_START_M : f32 = ${FOREST_FOG_START_M};   // 雾起点（米）
// ── 第 5 轮：近景真网格带 / 根颈 / 林下遮罩（数值与 ProceduralTree / ForestScene 缺省值成对）──
const ROOT_DEPTH : f32 = 0.3;           // 主干向下延伸的深度（米）= ProceduralTree.TREE_ROOT_DEPTH_M
const ROOT_FLARE : f32 = 0.7;           // 根颈外扩倍率 = 1 + ROOT_FLARE·exp(−y/ROOT_FLARE_SCALE) = ProceduralTree.treeRootFlare
const ROOT_FLARE_SCALE : f32 = 0.35;
const NECK_TOP_M : f32 = 0.5;           // 解析树干分「根颈段（≤ 0.5 m）/ 笔直段（≥ 0.5 m）」两段线性圆台
const SHADOW_FADE0_M : f32 = ${FOREST_SHADOW_FADE_M};       // 椭圆落影 / 接触暗化：相机距离超过它起线性淡出
const SHADOW_FADE1_M : f32 = ${FOREST_SHADOW_FADE_END_M};   // 到它归零
const CONTACT_RADIUS_M : f32 = 0.8;     // 树根接触暗化半径（米）
const CONTACT_STRENGTH : f32 = 0.35;    // 树根接触暗化的遮蔽量
const MOTTLE_STRENGTH : f32 = 0.18;     // 低频林下斑驳的最大遮蔽量（尺度 6~20 m）
const GROUND_FINE_STRENGTH : f32 = 0.12;                     // 近景细碎地被的最大遮蔽量（尺度 0.25~1 m）
const GROUND_FINE_NEAR_M : f32 = ${FOREST_GROUND_FINE_NEAR_M};
// ── 第 6 轮：地表程序化林地着色（色板是线性反照率；显示域目标在 fs_floorComposite 末尾按 pow(1/2.2) 转显示值）──
const FLOOR_MOSS : vec3<f32> = vec3<f32>(${FOREST_FLOOR_MOSS.join(', ')});
const FLOOR_LITTER : vec3<f32> = vec3<f32>(${FOREST_FLOOR_LITTER.join(', ')});
const FLOOR_GRASS : vec3<f32> = vec3<f32>(${FOREST_FLOOR_GRASS.join(', ')});
const FLOOR_K_NEAR : f32 = ${FOREST_FLOOR_K_NEAR};          // 近处（≤ nearMeshM）程序化权重
const FLOOR_K_FAR : f32 = ${FOREST_FLOOR_K_FAR};            // 远处程序化权重（1 − k = 保留的影像份额）
const FLOOR_EXPOSURE : f32 = ${FOREST_FLOOR_EXPOSURE};      // 色板曝光倍率（把暗反照率抬到画面亮度）
const MAX_CLEARINGS : i32 = ${FOREST_MAX_CLEARINGS};
const LEAF_BACK_AMBIENT : f32 = 0.30;   // 叶背提亮：朝观察者的是叶背时，半球环境项 × (1 + 0.30)
// ── 第 7 轮：空地草地 / 远距地面 / 林冠远距压暗 ──
const FLOOR_SOIL : vec3<f32> = vec3<f32>(${FOREST_FLOOR_SOIL.join(', ')});
const FLOOR_PATH : vec3<f32> = vec3<f32>(${FOREST_FLOOR_PATH.join(', ')});
const FLOOR_K_GRASS : f32 = ${FOREST_FLOOR_K_GRASS};          // 空地内程序化草地下限
const FLOOR_K_FARPLANE : f32 = ${FOREST_FLOOR_K_FAR_PLANE};   // 远距地面程序化权重下限
const FLOOR_FAR_MIX : f32 = ${FOREST_FLOOR_FAR_MIX};          // 远距林下地面换成林内暗绿的比例
const FLOOR_REACH0 : f32 = ${FOREST_FLOOR_REACH0_M};          // 程序化地表作用距离：起淡出（米）
const FLOOR_REACH1 : f32 = ${FOREST_FLOOR_REACH1_M};          // 程序化地表作用距离：淡出到 0（米）
const GRAZE_A0 : f32 = ${FOREST_FLOOR_GRAZE_ANISO0};          // 掠射判定（第 9 轮）：沿视线足迹 / 横向足迹 = 1/sin(视线与地面的夹角) 到 A0 开始起算
const GRAZE_A1 : f32 = ${FOREST_FLOOR_GRAZE_ANISO1};          // 到 A1 算满掠射（平地上与第 8 轮 sinDep 0.10 / 0.045 等价）
const FLOOR_FAR : vec3<f32> = vec3<f32>(${FOREST_FLOOR_FAR.join(', ')});
const RING_GAIN : f32 = ${FOREST_RING_GAIN};                  // 远带亮度倍率（俯瞰档 · 高机位 700 m）
const RING_GAIN_LOW : f32 = ${FOREST_RING_GAIN_LOW};          // 远带亮度倍率（俯瞰档 · 低相机 300 m）
const RING_COV_MIN : f32 = ${FOREST_RING_COV_MIN};            // 远带解码分母下限
const RING_FOG : f32 = ${FOREST_RING_FOG};                    // 远带吃雾比例
const RING_DESAT : f32 = ${FOREST_RING_DESAT};                // 远带降饱和比例
const FAR_W0 : f32 = ${FOREST_FAR_W0_M};                      // 远带权重起点（米）
const FAR_W1 : f32 = ${FOREST_FAR_W1_M};                      // 远带权重满值（米）
const FAR_DIM : f32 = ${FOREST_FAR_DIM};                      // 中远距替身压暗（线性）
const RIM_OCC : f32 = ${FOREST_RIM_OCC};                      // 冠间遮挡：冠缘最大遮蔽量（俯瞰档）
const CROWN_LAT : f32 = ${FOREST_CROWN_LAT};                  // 树冠球面法线横向权重（俯瞰档）
const CROWN_LAT_LOW : f32 = ${FOREST_CROWN_LAT_LOW};          // 同上（低机位，第 6 轮）
const SLOPE_GAIN_LOW : f32 = ${FOREST_SLOPE_GAIN_LOW};        // 坡向增益（低机位，第 6 轮）
const SLOPE_GAIN_AER : f32 = ${FOREST_SLOPE_GAIN};            // 坡向增益（俯瞰档 ×1.3）
const SLOPE_GAIN_FAR : f32 = ${FOREST_SLOPE_GAIN_FAR};        // 坡向增益（俯瞰档 · 远带）
const SLOPE_MIN_LOW : f32 = ${FOREST_SLOPE_MIN_LOW};
const SLOPE_MIN_AER : f32 = ${FOREST_SLOPE_MIN};
const SLOPE_MIN_FAR : f32 = ${FOREST_SLOPE_MIN_FAR};
const SLOPE_MAX_LOW : f32 = ${FOREST_SLOPE_MAX_LOW};
const SLOPE_MAX_AER : f32 = ${FOREST_SLOPE_MAX};
const SLOPE_MAX_FAR : f32 = ${FOREST_SLOPE_MAX_FAR};
const AER_H0 : f32 = ${FOREST_AER_CAM_H0_M};                  // 俯瞰调色档：相机高出树根的下限（米）
const AER_H1 : f32 = ${FOREST_AER_CAM_H1_M};                  // 俯瞰调色档：全量启用（米）
const AER_GAIN : f32 = ${FOREST_AER_GAIN};                    // 俯瞰调色档整体亮度倍率（线性）
const LEAF_NEAR_BACK : f32 = ${FOREST_LEAF_NEAR_BACK};        // 贴脸叶背环境光额外抬升
const LEAF_NEAR_LIFT : f32 = ${FOREST_LEAF_NEAR_LIFT};        // 贴脸（< 2.6 m）整体提亮

// ── 哈希 / 随机 / 八面体映射（移植自参考实现 shaders/common.wgsl）──────────────────
fn pcg(v : u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn hash2(v : vec2<u32>) -> u32 { return pcg(v.x ^ pcg(v.y + 0x9e3779b9u)); }
fn rnd01(s : u32) -> f32 { return f32(pcg(s)) * (1.0 / 4294967296.0); }
// 每个（像素, 帧, 株, 通道）一个随机数（移植自 forest/shared.wgsl plant_lod_rand）
fn plantRand(px : vec2<u32>, plant : u32, channel : u32, frameNo : u32) -> f32 {
  return rnd01(hash2(px) ^ pcg(frameNo * 2654435761u + plant * 97u + channel));
}

fn signNz(v : f32) -> f32 { return select(-1.0, 1.0, v >= 0.0); }

// 3D 格点值噪声（三线性插值 8 个格点哈希，输出 [0, 1]）：近景叶簇细节用，按命中点取值 → 视角无关、TAA 下稳定
fn lattice3(p : vec3<i32>) -> f32 {
  let h = (bitcast<u32>(p.x) * 1973u) ^ (bitcast<u32>(p.y) * 9277u) ^ (bitcast<u32>(p.z) * 26699u);
  return rnd01(pcg(h));
}
fn valueNoise3(pIn : vec3<f32>) -> f32 {
  let i = vec3<i32>(floor(pIn));
  let f = fract(pIn);
  let w = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(mix(lattice3(i), lattice3(i + vec3<i32>(1, 0, 0)), w.x),
                  mix(lattice3(i + vec3<i32>(0, 1, 0)), lattice3(i + vec3<i32>(1, 1, 0)), w.x), w.y),
              mix(mix(lattice3(i + vec3<i32>(0, 0, 1)), lattice3(i + vec3<i32>(1, 0, 1)), w.x),
                  mix(lattice3(i + vec3<i32>(0, 1, 1)), lattice3(i + vec3<i32>(1, 1, 1)), w.x), w.y), w.z);
  return a;
}

// 二维值噪声（4 个格点哈希双线性）：近排林冠的叶团明暗用它——山坡机位满屏都是这个距离的树，
// 三线性（8 个格点哈希）每帧要多花约 1 ms
fn valueNoise2(pIn : vec2<f32>) -> f32 {
  let i = vec2<i32>(floor(pIn));
  let f = fract(pIn);
  let w = f * f * (3.0 - 2.0 * f);
  let e = bitcast<vec2<u32>>(i);
  let a = rnd01(hash2(e));
  let b = rnd01(hash2(e + vec2<u32>(1u, 0u)));
  let c = rnd01(hash2(e + vec2<u32>(0u, 1u)));
  let d = rnd01(hash2(e + vec2<u32>(1u, 1u)));
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}
// 第 6 轮地表细节的「mip 等价」：某层噪声在「足迹 / 波长 = ratio」时的权重——≤ 0.12 全量、≥ 0.40 归零
// （一个波长至少占约 2.5 像素才画；足迹更粗时真实地表纹理也会被 mip 平均成均匀色 → 按层淡出，远处不闪不摩尔）
fn detailWeight(ratio : f32) -> f32 { return 1.0 - smoothstep(0.12, 0.40, ratio); }
// 像素尺度微颗粒（8 mm~3.4 cm）的权重：足迹 / 波长 ≤ 0.22 全量、≥ 0.52 归零（一个格子至少约 3 像素才画；TAA 下不闪）
fn microWeight(ratio : f32) -> f32 { return 1.0 - smoothstep(0.22, 0.52, ratio); }

// 林间空地权重：像素的地面 EN 坐标落在哪个空地圆里（≤ 0.85·r 全量、1.12·r 外归零，边缘平滑过渡；多个圆取最大）
fn clearingWeight(en : vec2<f32>) -> f32 {
  var w = 0.0;
  for (var i = 0; i < MAX_CLEARINGS; i++) {
    let c = fu.clearings[i];
    if (c.z > 0.0) {
      // 第 7 轮：0.85r~1.12r → 1.08r~1.30r：与空地毛边后的真实林缘（树被清到 1.0r~1.30r）对齐 → 草铺到第一排树脚下，
      // 不再露出一圈枯叶褐的「光板环」
      w = max(w, 1.0 - smoothstep(c.z * 1.08, c.z * 1.30, length(en - c.xy)));
    }
  }
  return w;
}
// 全空间八面体解码（y 为极轴），输入 [-1, 1]^2——与烘焙 oct_encode 成对
fn octDecode(e : vec2<f32>) -> vec3<f32> {
  var v = vec3<f32>(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
  if (v.y < 0.0) {
    let p = (1.0 - abs(v.zx)) * vec2<f32>(signNz(v.x), signNz(v.z));
    v.x = p.x;
    v.z = p.y;
  }
  return normalize(v);
}
// 上半球 → [0, 1]^2：方块四边 = 地平线、中心 = 正上方
fn hemiOctEncode(dIn : vec3<f32>) -> vec2<f32> {
  var d = dIn;
  d.y = max(d.y, 0.0);
  d = d / (abs(d.x) + d.y + abs(d.z));
  return vec2<f32>(d.x + d.z, d.x - d.z) * 0.5 + 0.5;
}
fn hemiOctDecode(uv : vec2<f32>) -> vec3<f32> {
  let o = uv * 2.0 - 1.0;
  let p = vec2<f32>(o.x + o.y, o.x - o.y) * 0.5;
  return normalize(vec3<f32>(p.x, 1.0 - abs(p.x) - abs(p.y), p.y));
}
struct Basis { r : vec3<f32>, u : vec3<f32> }
// 帧 f（从植物指向观察者）的正交相机基：r 帧右轴、u 帧上轴（与烘焙同一函数）
fn frameBasis(f : vec3<f32>) -> Basis {
  let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), abs(f.y) > 0.999);
  let r = normalize(cross(up, f));
  return Basis(r, cross(f, r));
}
fn frameDir(cell : vec2<f32>, n : f32) -> vec3<f32> { return hemiOctDecode(cell / (n - 1.0)); }

// ── 顶点阶段 ──────────────────────────────────────────────────────────────────
struct ForestInstance {
  @location(1) posRel   : vec3<f32>,   // 相对森林锚点的归一化 ECEF 偏移
  @location(2) yawScale : u32,         // 低 16 位 yaw（2π/65536）| 高 16 位 scale（值·4/65535）
  @location(3) data     : u32,         // 低 8 位 variant | 8–15 / 16–23 位 地表法线八面体 x(东)/z(北) | 高 8 位色调种子
}

struct VsOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) @interpolate(flat) origin : vec3<f32>,   // 相机在植物空间的位置（未乘 scale）
  @location(1) @interpolate(flat) xAxis  : vec3<f32>,    // 植物 → 世界旋转的三列（世界坐标）
  @location(2) @interpolate(flat) yAxis  : vec3<f32>,
  @location(3) @interpolate(flat) zAxis  : vec3<f32>,
  @location(4) @interpolate(flat) ids    : vec4<u32>,    // x = 实例序号, y = 色调种子, z = variant, w = 地表法线八面体两个字节
  @location(5) @interpolate(flat) misc   : vec4<f32>,    // x = 有效 scale（已乘林分树高起伏 hMod）, y = 相机到「原始树心」距离（米）, z = 林分明度倍率, w = 林分色相偏移
  @location(6) worldRel : vec3<f32>,                     // 顶点的相机相对位置（归一化）——插值得视线
  @location(7) @interpolate(flat) rootEN : vec2<f32>,    // 树根在锚点 ENU 平面上的相机相对坐标（米）——林分尺度色相 / 明度噪声用
  @location(8) @interpolate(flat) flags  : vec2<f32>,    // x = 远景 LOD 环巨型替身（1）/ 否（0）——按**原始** scale 判定；y = 俯瞰调色档权重 aerK（0~1）
}

struct Placed { rot : mat3x3<f32>, scale : f32 }
fn place(packed : u32) -> Placed {
  let yaw = f32(packed & 0xFFFFu) * (2.0 * PI / 65536.0);
  let scale = f32(packed >> 16u) * (4.0 / 65535.0);
  let c = cos(yaw);
  let s = sin(yaw);
  // 植物 → 世界：x 轴 = c·东 + s·北，y 轴 = 锚点天向，z 轴 = −s·东 + c·北（正交阵，逆 = 转置）
  let rot = mat3x3<f32>(fu.enuE.xyz * c + fu.enuN.xyz * s, fu.enuU.xyz, fu.enuN.xyz * c - fu.enuE.xyz * s);
  return Placed(rot, scale);
}

// 画距末段 20%：按种子逐株溶解（树与落影共用同一判定 → 一起消失，TAA 下稳定不闪）
fn dissolveGone(inst : u32, seed : u32, dist : f32) -> bool {
  let r = rnd01(hash2(vec2<u32>(inst, 3u)) ^ pcg(seed * 97u + 3u));
  return (r < smoothstep(fu.params.x * 0.8, fu.params.x, dist)) || (dist > fu.params.x);
}

// 实例根部的相机相对位置（归一化 ECEF）：锚点相对相机（f64 先减再拆 hi/lo，Sterbenz 精确）+ 实例相对锚点
fn rootRelative(p : ForestInstance) -> vec3<f32> {
  return (fu.anchorHi.xyz - camera.camHi.xyz) + (fu.anchorLo.xyz - camera.camLo.xyz) + p.posRel;
}

// 盒角点（36 顶点 = 6 面 × 2 三角形 × 3）：c ∈ {0, 1}^3，六面统一外向绕序
fn boxCorner(vi : u32) -> vec3<f32> {
  let face = vi / 6u;
  let k = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u)[vi % 6u];
  let axis = face / 2u;
  let positive = (face & 1u) == 1u;
  var uv = array<vec2<f32>, 4>(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0))[k];
  if (!positive) { uv = uv.yx; }
  var c = vec3<f32>(select(0.0, 1.0, positive));
  c[(axis + 1u) % 3u] = uv.x;
  c[(axis + 2u) % 3u] = uv.y;
  return c;
}

// 近景真网格带判据（第 5 轮）：相机到树冠中心的距离近于「nearMeshM·(0.92 + 0.16·hash(色调种子))」的树由
// vs_mesh / fs_mesh 画程序化真网格，替身端（盒 / 矩形）整株剔除。两端共用这一个判据 → 不重不漏
// （CPU 选近景实例的半径 ≥ nearMeshM·1.08，见 ForestInstances.selectNearInstances）。
// 远景 LOD 环的巨型替身（scale > SHADOW_MAX_SCALE）不适用：几公里外一棵真网格不值，保持替身。
fn nearMeshGone(seed : u32, scale : f32, dist : f32) -> bool {
  if (scale > SHADOW_MAX_SCALE) { return false; }
  return dist < fu.near.x * (0.92 + 0.16 * rnd01(pcg(seed * 1973u + 77u)));
}

struct PlantCtx { o : VsOut, rot : mat3x3<f32>, baseScale : f32, scale : f32, rootRel : vec3<f32>, gone : bool, variant : u32, near : bool }

// 每实例公共部分：变体、相机相对位置、植物空间射线原点、画距剔除与末段溶解、近景真网格带判定。
// baseScale = 记录里的原始 scale；scale = 有效 scale = 原始 scale × 林分树高起伏（第 7 轮，只用于几何）。
fn plantBegin(p : ForestInstance, inst : u32) -> PlantCtx {
  let pl = place(p.yawScale);
  let rot = pl.rot;
  let variant = min(p.data & 0xFFu, ${FOREST_MAX_VARIANTS - 1}u);
  let rootRel = rootRelative(p);
  // 相机 → 树心（米，按原始 scale 的「原始树心」）：相对量先 f32 相加，再 ×R。
  // 近景带判据 / 画距剔除都用这个距离 → 与 CPU 侧 VegetationPass._writeNearInstances 的同式判据逐位一致
  let toCenterM = (rootRel + (rot * (fu.varCenterRadius[variant].xyz * pl.scale)) * (1.0 / EARTH_RADIUS)) * EARTH_RADIUS;
  let dist = length(toCenterM);
  let seed = p.data >> 24u;
  var o : VsOut;
  o.xAxis = rot[0];
  o.yAxis = rot[1];
  o.zAxis = rot[2];
  o.ids = vec4<u32>(inst, seed, variant, (p.data >> 8u) & 0xFFFFu);
  o.worldRel = vec3<f32>(0.0);
  o.rootEN = vec2<f32>(dot(rootRel, fu.enuE.xyz), dot(rootRel, fu.enuN.xyz)) * EARTH_RADIUS;
  // 俯瞰调色档权重（每实例常量）：由每帧 uniform「相机离地高度」fu.groundParams.y 的 smoothstep 得出（低机位 0、空中 / 俯瞰 1）。
  // 第 8 轮：此前用「相机高出这株树根的米数 camH」按株判定 → 空中机位与山脊近乎同高时，山脊上的树 camH 只剩几十米被误判成低机位
  // → 远脊整条发亮成带；改用相机自身离地高度后，一帧之内所有树同一档（与地形起伏无关）
  let aerK = smoothstep(AER_H0, AER_H1, fu.groundParams.y);
  // 林分斑块噪声（60~200 m 波长：明度、色相 偏黄绿 ↔ 深蓝绿）在顶点阶段按树根 EN 算一次（每实例常量）
  // → flat 插值给片元（此前每片元算 4 次 valueNoise2，山坡机位满屏叠绘时掉帧）
  // 第 7 轮：俯瞰调色档（aerK → 1）把斑块反差再加一档 —— 明度幅度 ×1.6（σ ≈ 22%）、色相偏移 ×1.4，并把「同斑块树整体
  // 偏高 / 偏矮」（hMod，见下）转成明度（高出来的林分更受光）→ 从空中看林冠层随林分起伏；低机位保持第 6 轮幅度
  let hMod = 1.0 + (valueNoise2(o.rootEN / 130.0 + vec2<f32>(211.0, 57.0)) - 0.5) * 0.50
                 + (valueNoise2(o.rootEN / 47.0 + vec2<f32>(13.0, 129.0)) - 0.5) * 0.20;
  let standLum = 1.0 + (valueNoise2(o.rootEN / 190.0) - 0.5) * mix(1.00, 3.20, aerK)
                       + (valueNoise2(o.rootEN / 67.0 + vec2<f32>(5.0, 91.0)) - 0.5) * mix(0.42, 0.90, aerK)
                       + (hMod - 1.0) * 1.2 * aerK;
  let standHue = ((valueNoise2(o.rootEN / 150.0 + vec2<f32>(37.0, 11.0)) - 0.5)
                  + (valueNoise2(o.rootEN / 61.0 + vec2<f32>(91.0, 17.0)) - 0.5) * 0.6) * mix(1.0, 1.4, aerK);
  // 林分树高起伏 —— 同一林分斑块里的树整体偏高 / 偏矮（130 m + 47 m 两层，约 ±12% σ / ±25% 峰值）：
  //   有效 scale = 原始 scale × hMod。整棵树等比缩放 → 植物空间坐标不变，着色算式全部沿用；
  //   远景环判定、近景带距离、画距剔除仍按原始 scale 与「原始树心」距离（与 CPU 一致，不因调高而漏树 / 误判成远景环）
  let scale = pl.scale * hMod;
  // o = rotᵀ·(相机 − 树根)/scale（相机在相机相对系原点 → 相机 − 树根 = −rootRel·R）
  let camRelM = -(rootRel * EARTH_RADIUS) / scale;
  o.origin = vec3<f32>(dot(camRelM, rot[0]), dot(camRelM, rot[1]), dot(camRelM, rot[2]));
  o.misc = vec4<f32>(scale, dist, standLum, standHue);
  // flags.x = 远景环标志（按原始 scale）；flags.y = 俯瞰调色档权重 aerK（每实例常量，flat 插值）
  o.flags = vec2<f32>(select(0.0, 1.0, pl.scale > SHADOW_MAX_SCALE), aerK);
  let near = nearMeshGone(seed, pl.scale, dist);
  let gone = dissolveGone(inst, seed, dist) || near;
  // 被剔除的实例输出退化三角形（w = 0）；正常实例的 clip 由各入口填写
  o.clip = vec4<f32>(0.0, 0.0, 0.0, select(1.0, 0.0, gone));
  return PlantCtx(o, rot, pl.scale, scale, rootRel, gone, variant, near);
}

@vertex
fn vs_box(@builtin(vertex_index) vi : u32, p : ForestInstance, @builtin(instance_index) inst : u32) -> VsOut {
  let ctx = plantBegin(p, inst);
  var o = ctx.o;
  if (ctx.gone) { return o; }
  let variant = ctx.variant;
  let q = mix(fu.varBminFrame[variant].xyz, fu.varBmaxHeight[variant].xyz, boxCorner(vi));
  let worldRel = ctx.rootRel + (ctx.rot * (q * ctx.scale)) * (1.0 / EARTH_RADIUS);
  o.worldRel = worldRel;
  o.clip = camera.viewRotProj * vec4<f32>(worldRel, 1.0);
  return o;
}

// 朝相机矩形：角点取自顶点槽 0（VegetationPass 的 RECT_CORNERS，两个三角形 (0,1,2) / (3,4,5)）。
// 【第 3 轮修的潜伏缺陷】原来按顶点序号现算「corner = ((vi & 1, vi >> 1))·2 − 1」：vi = 4 / 5 时 vi >> 1 = 2 →
// 角点 y = 3，第二个三角形跑到矩形外面上方 —— 矩形只剩左下半个三角形，160 m 以外的树（全走矩形）缺了
// 右上那一半像素，林冠发暗发稀、近 / 远出现明暗台阶；落影四边形同理只剩半片 + 一片错位的「鬼影」
@vertex
fn vs_rect(@location(0) corner : vec2<f32>, p : ForestInstance, @builtin(instance_index) inst : u32) -> VsOut {
  let ctx = plantBegin(p, inst);
  var o = ctx.o;
  if (ctx.gone) { return o; }
  let variant = ctx.variant;
  let bmin = fu.varBminFrame[variant].xyz;
  let bmax = fu.varBmaxHeight[variant].xyz;
  let halfSize = 0.5 * (bmax - bmin);
  let mid = 0.5 * (bmax + bmin);
  let toCam = o.origin - mid;            // 植物空间：盒中心 → 相机
  let dist = length(toCam);
  let v = toCam / dist;
  let depth = dot(abs(v), halfSize);     // 盒在视线方向上的半厚
  // 【第 5 轮】相机已贴近 / 进入包围盒（透视外扩 > 3.3×）：原先退化成「贴着近平面的全屏矩形」——贴着树冠转头时
  // 那片拉平的绿片与矩形阶梯边就是它。现在直接输出退化三角形：这个距离（几米）的树都在近景真网格带里，由真网格画
  if (dist - depth < 0.3 * dist) {
    o.worldRel = vec3<f32>(0.0);
    o.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return o;
  }
  // 朝相机矩形：收紧到盒的投影外接范围 + 1.5 px 余量（吸收 TAA 抖动与边缘采样）
  let b = frameBasis(v);
  let grow = dist / (dist - depth);
  let pixelAngle = 2.0 / (camera.projMatrix[1][1] * max(camera.viewportSize.y, 1.0));
  let ext = vec2<f32>(dot(abs(b.r), halfSize), dot(abs(b.u), halfSize)) * grow
          + vec2<f32>(1.5 * pixelAngle * dist);
  let q = mid + b.r * (corner.x * ext.x) + b.u * (corner.y * ext.y);
  o.worldRel = ctx.rootRel + (ctx.rot * (q * ctx.scale)) * (1.0 / EARTH_RADIUS);
  o.clip = camera.viewRotProj * vec4<f32>(o.worldRel, 1.0);
  return o;
}

// ── 林下遮罩（第 5 轮，取代逐株乘法落影）：离屏 r8unorm 遮罩量 s ∈ [0, 1]，全部以 max 混合累加 ──
// 生成：① 全屏地被（vs_fullscreen / fs_groundMask：低频林下斑驳 + 近景细碎地被，按 G-Buffer 深度反投影到地面
// 世界 EN 坐标取二维值噪声）；② 逐株贴地四边形（vs_shadow / fs_shadow：椭圆落影 + 树根接触暗化，只读挂
// G-Buffer 深度）。合成：fs_maskComposite 在画任何树之前把场景色乘 (1 − maskStrength·s)。
// （逐树乘法重叠处越乘越黑、掠射角下远处椭圆被压成横向暗条带 → 改为「先取最暗处（max）记进遮罩，再一次性相乘」）
struct ShadowVsOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) relEN : vec2<f32>,                              // 片元相对树根的 ENU 平面偏移（米）
  @location(1) @interpolate(flat) dirH : vec2<f32>,            // 太阳水平反方向（EN 平面单位向量；影子伸向它）
  @location(2) @interpolate(flat) ell : vec4<f32>,             // 椭圆落影：x 影心沿 dirH 的偏移，y 半长轴，z 半短轴
  @location(3) worldRel : vec3<f32>,                           // 片元相机相对位置（归一化）→ 相机距离
}

@vertex
fn vs_shadow(@location(0) corner : vec2<f32>, p : ForestInstance, @builtin(instance_index) inst : u32) -> ShadowVsOut {
  var out : ShadowVsOut;
  out.relEN = vec2<f32>(0.0);
  out.dirH = vec2<f32>(0.0, 1.0);
  out.ell = vec4<f32>(0.0);
  out.worldRel = vec3<f32>(0.0);
  out.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  let variant = min(p.data & 0xFFu, ${FOREST_MAX_VARIANTS - 1}u);
  let scale = f32(p.yawScale >> 16u) * (4.0 / 65535.0);
  let rootRel = rootRelative(p);
  let rot = place(p.yawScale).rot;
  // 远景 LOD 环的巨型替身（scale > SHADOW_MAX_SCALE）不落影：几公里外影子不足 1 像素，只会平白多画一遍
  if (scale > SHADOW_MAX_SCALE) { return out; }
  // 与树同一个画距剔除 / 溶解判定（用树心距离）：树消失，影子一起消失
  let toCenterM = (rootRel + (rot * (fu.varCenterRadius[variant].xyz * scale)) * (1.0 / EARTH_RADIUS)) * EARTH_RADIUS;
  if (dissolveGone(inst, p.data >> 24u, length(toCenterM))) { return out; }
  // 太阳的水平方向（锚点 ENU 平面）：影子落在太阳的**反方向**
  let sE = dot(fu.sunDir.xyz, fu.enuE.xyz);
  let sN = dot(fu.sunDir.xyz, fu.enuN.xyz);
  let hLen = length(vec2<f32>(sE, sN));
  let dirH = select(vec2<f32>(0.0, 1.0), -vec2<f32>(sE, sN) / max(hLen, 1e-5), hLen > 1e-4);
  let perp = vec2<f32>(-dirH.y, dirH.x);
  let stretch = select(1.0, fu.shadow.z, hLen > 1e-4);           // 低太阳 → 顺着方位拉长
  let crownR = fu.varCrown[variant].w * scale;
  let treeH = fu.varBmaxHeight[variant].w * scale;
  let a = 1.15 * crownR * stretch;                               // 椭圆沿太阳方位的半轴
  let b = 0.90 * crownR;                                         // 椭圆垂直太阳方位的半轴
  let cProj = 0.35 * treeH * stretch;                            // 影心 = 树根 + dirH × 树高 × 0.35
  // 接触暗化圆（半径 0.8 m）不一定整个落在椭圆里（影心离树根 0.35·树高）→ 四边形取「椭圆 ∪ 树根圆」的
  // EN 轴对齐包围矩形（轴 = dirH / perp），片元用 relEN 自己算椭圆坐标与到树根的距离
  let rC = CONTACT_RADIUS_M * 1.02;
  let lo = min(cProj - a, -rC);
  let hi = max(cProj + a, rC);
  let hw = max(b, rC);
  let sA = select(lo, hi, corner.x > 0.0);
  let sB = corner.y * hw;
  let rel = dirH * sA + perp * sB;
  let worldRel = rootRel + (fu.enuE.xyz * rel.x + fu.enuN.xyz * rel.y + fu.enuU.xyz * fu.shadow.y) * (1.0 / EARTH_RADIUS);
  out.relEN = rel;
  out.dirH = dirH;
  out.ell = vec4<f32>(cProj, a, b, 0.0);
  out.worldRel = worldRel;
  out.clip = camera.viewRotProj * vec4<f32>(worldRel, 1.0);
  return out;
}

// 遮蔽量（r8unorm 的 r 通道）= max(椭圆落影, 树根接触暗化)；两者随相机距离超过 25 m 线性淡出、55 m 归零
// （消掉林内低机位掠射角下远处椭圆被压成的横向暗条带）
@fragment
fn fs_shadow(in : ShadowVsOut) -> @location(0) vec4<f32> {
  let dist = length(in.worldRel) * EARTH_RADIUS;
  let fade = clamp((SHADOW_FADE1_M - dist) / (SHADOW_FADE1_M - SHADOW_FADE0_M), 0.0, 1.0);
  if (fade <= 0.0) { return vec4<f32>(0.0); }
  // ① 椭圆落影：中心强度 sCenter = (1 − shadowStrength) / maskStrength（乘完与原 shadowStrength 同暗），
  //    径向软边同旧（r = 0.45 → 1.0 渐隐到 0）
  let sAlong = dot(in.relEN, in.dirH);
  let sPerp = dot(in.relEN, vec2<f32>(-in.dirH.y, in.dirH.x));
  let e = vec2<f32>((sAlong - in.ell.x) / max(in.ell.y, 1e-4), sPerp / max(in.ell.z, 1e-4));
  let maskStrength = max(fu.near.z, 1e-3);
  let sCenter = clamp((1.0 - fu.shadow.x) / maskStrength, 0.0, 1.0);
  let sE = sCenter * (1.0 - smoothstep(0.45, 1.0, length(e))) * fade;
  // ② 树根接触暗化：半径 0.8 m，强度 0.35，同样随距离淡出
  let sC = CONTACT_STRENGTH * (1.0 - smoothstep(0.3, CONTACT_RADIUS_M, length(in.relEN))) * fade;
  let s = max(sE, sC);
  return vec4<f32>(s, s, s, 1.0);
}

// ── 全屏三角形（地被遮罩 / 遮罩合成共用）：覆盖整个 NDC 方块的大三角形 (−1,−1) (3,−1) (−1,3) ──
struct FsOut {
  @builtin(position) clip : vec4<f32>,
}
@vertex
fn vs_fullscreen(@builtin(vertex_index) vi : u32) -> FsOut {
  var o : FsOut;
  o.clip = vec4<f32>(f32((vi << 1u) & 2u) * 2.0 - 1.0, f32(vi & 2u) * 2.0 - 1.0, 1.0, 1.0);
  return o;
}

// 地被遮罩（全屏）：G-Buffer 深度 → 屏幕像素对应的地面世界 EN 坐标 → 噪声。背景（天空）像素输出 0。
// ① 低频林下斑驳：世界 EN 上 6~20 m 尺度的二维值噪声，0~0.18（连续平滑 → 空地边缘不会出黑毛刺）；
// ② 近景细碎地被：0.25~1 m 尺度的两层噪声，幅度 ≤ 0.12，仅相机 35 m 内（22 m 起淡出）——给近距离林地地表颗粒感
@fragment
fn fs_groundMask(in : FsOut) -> @location(0) vec4<f32> {
  let px = vec2<i32>(in.clip.xy);
  let depth = textureLoad(depthCopy, px, 0);
  if (depth >= 1.0) { return vec4<f32>(0.0); }
  // 屏幕像素中心 → NDC（WebGPU：NDC y 向上、帧缓冲 y 向下）→ 相机相对世界点（归一化 ECEF）
  let ndc = vec2<f32>(in.clip.x / camera.viewportSize.x * 2.0 - 1.0, 1.0 - in.clip.y / camera.viewportSize.y * 2.0);
  let p4 = fu.invViewRotProj * vec4<f32>(ndc, depth, 1.0);
  if (abs(p4.w) < 1e-9) { return vec4<f32>(0.0); }
  let pRel = p4.xyz / p4.w;
  // 相对锚点的 ENU 平面坐标（米）：与 rootRelative 同款双单精度差（相机 − 锚点）
  let rel = (camera.camHi.xyz - fu.anchorHi.xyz) + (camera.camLo.xyz - fu.anchorLo.xyz) + pRel;
  let en = vec2<f32>(dot(rel, fu.enuE.xyz), dot(rel, fu.enuN.xyz)) * EARTH_RADIUS;
  let dist = length(pRel) * EARTH_RADIUS;
  // 程序噪声的「mip 等价」：沿视线每像素的地面足迹（米）= 距离 × 每像素张角 / sin(掠射角)。
  // 足迹超过某层波长的 ~4.5% 起淡出、~11% 归零（否则 0.27~0.9 m 尺度的噪声在低机位十几米外被压成几像素高的
  // 细横条 / 摩尔纹；真实地面纹理远处被 mip 平均成均匀色，这里按层淡出是同一效果）。掠射角下限 ≈ 2.9°；
  // 相机高（山坡 / 空中机位俯视）时足迹小 → 细层保留到 35 m
  // 第 8 轮修正：此前把 |dir·up|（= sin(俯角)）当成 cosA 再取 sqrt(1 − cosA²) 当 sinA —— 掠射时 sinA ≈ 1 → 足迹没放大、
  // grazing 恒 0（R6/R7 的掠射阻尼全部空转）。现在 sinDep = |dir·up| = sin(俯角)：0 = 贴地平视、1 = 垂直俯视；
  // 掠射足迹 footM = 距离 × 每像素张角 / sin(俯角)（下限 2.3°）
  let sinDep = abs(dot(normalize(pRel), fu.enuU.xyz));
  let footM = dist * fu.atlas.w / max(sinDep, 0.04);
  let footOld = dist * fu.atlas.w / sqrt(max(1.0 - sinDep * sinDep, 2.5e-3));   // 第 6 轮原口径（近景细碎地被沿用）
  // ① 低频林下斑驳（19 m + 6.3 m 两层值噪声）
  let wn1 = 1.0 - smoothstep(0.045, 0.11, footM / 19.0);
  let wn2 = 1.0 - smoothstep(0.045, 0.11, footM / 6.3);
  let wn = wn1 * 0.55 + wn2 * 0.45;
  var nLo = 0.0;
  if (wn > 0.0) {
    var acc = 0.0;
    if (wn1 > 0.0) { acc = acc + valueNoise2(en / 19.0 + vec2<f32>(13.7, 41.3)) * wn1 * 0.55; }
    if (wn2 > 0.0) { acc = acc + valueNoise2(en / 6.3 + vec2<f32>(71.1, 3.9)) * wn2 * 0.45; }
    nLo = acc / wn;                            // 权重归一 → 淡出一层后分布仍集中在 0.5（σ ≈ 0.09~0.11）
  }
  // 两层值噪声加权平均后取值集中在 0.5 附近（σ ≈ 0.11）→ 映射区间取 ±2σ 才把 0~MOTTLE_STRENGTH 的幅度用足。
  // 掠射角下（sin < 0.3，约 17°）整片斑驳在屏幕上被透视压成横贯画面的长条（6 m 斑块在 15 m 外是 290 × 33 px），
  // 柔边长条看着像水波纹 → 幅度随掠射度降到 40%（近处俯视 / 空中机位不受影响，细颗粒感由近景细碎地被承担）
  let grazing = 1.0 - smoothstep(0.045, 0.10, sinDep);   // 俯角 < ~2.6° 为 1、> ~5.7° 为 0（眼高 1.7 m：≈ 17 m 以外）
  // 第 6 轮：空地圆内压低低频斑驳（空地是受光草地，不叠林冠下的阴影斑驳；细碎颗粒照留）
  let grassFade = 1.0 - 0.75 * clearingWeight(en);
  var s = MOTTLE_STRENGTH * (1.0 - 0.60 * grazing) * smoothstep(0.38, 0.62, nLo) * grassFade;
  // ② 近景细碎地被（0.27 / 0.37 / 0.91 m 三层，σ ≈ 0.095）：仅相机 35 m 内（14 m 起淡出），再各自按足迹淡出
  // ② 近景细碎地被（0.27 / 0.37 / 0.91 m 三层，σ ≈ 0.095）：仅相机 35 m 内（14 m 起淡出），再各自按足迹淡出
  // （足迹仍按第 6 轮原口径 footOld = 横向足迹 / cos(俯角)：近处低头看的观感与此前逐位相同）
  let nearW = 1.0 - smoothstep(14.0, GROUND_FINE_NEAR_M - 3.0, dist);
  if (nearW > 0.0) {
    let w1 = 1.0 - smoothstep(0.045, 0.11, footOld / 0.37);
    let w2 = 1.0 - smoothstep(0.045, 0.11, footOld / 0.91);
    let w3 = 1.0 - smoothstep(0.045, 0.11, footOld / 0.27);
    let wSum = w1 * 0.45 + w2 * 0.30 + w3 * 0.25;
    if (wSum > 0.0) {
      var fine = 0.0;
      if (w1 > 0.0) { fine = fine + valueNoise2(en / 0.37 + vec2<f32>(3.1, 9.7)) * w1 * 0.45; }
      if (w2 > 0.0) { fine = fine + valueNoise2(en / 0.91 + vec2<f32>(17.3, 5.1)) * w2 * 0.30; }
      if (w3 > 0.0) { fine = fine + valueNoise2(en / 0.27 + vec2<f32>(29.7, 61.3)) * w3 * 0.25; }
      s = max(s, GROUND_FINE_STRENGTH * smoothstep(0.40, 0.60, fine / wSum) * nearW);
    }
  }
  return vec4<f32>(s, s, s, 1.0);
}

// 遮罩合成：输出 vec3(1 − maskStrength·s)（∝ vec3(1 − s) 的强度缩放）。管线混合 srcFactor 'zero' / dstFactor 'src'
// → 结果 = 0×src + src×dst = (1 − maskStrength·s) × 场景色。显示域（LDR）与线性 HDR 目标都直接乘（阴影是乘性调制，
// 不做 gamma 换算）。只画一次（max 混合的遮罩量已汇总，不会像逐树乘法那样重叠处越乘越黑）
@fragment
fn fs_maskComposite(in : FsOut) -> @location(0) vec4<f32> {
  let s = textureLoad(shadeMask, vec2<i32>(in.clip.xy), 0).r;
  let m = 1.0 - fu.near.z * s;
  return vec4<f32>(m, m, m, 1.0);
}

// ── 第 6 轮：地表程序化林地着色（「林下地表合成」）────────────────────────────────────
// 输入（全部只读）：binding 8 = 场景色（此刻只有地形 + 天空背景）、binding 6 = G-Buffer 深度副本（只有地形）、
// binding 7 = 林下遮罩量 s、binding 1 = ForestU。输出写进与场景色同格式的离屏纹理，再由 fs_floorBlit 原样回写
// 场景色目标（同一张纹理不能既作附件又被采样 → 必须经过离屏 + 回写两个 render pass）。
// 规则：
//  · 天空像素（引擎深度 = 清屏值 1.0）原样返回；
//  · 地形像素：整体乘遮蔽量 m = 1 − maskStrength·s（落影 / 树根接触暗化 / 低频斑驳与旧合成同强度）；
//  · 颜色换成程序化林地色：苔藓绿褐 ↔ 枯叶褐两色板按中尺度斑块噪声混合（枯叶斑更暗），再乘 曝光倍率 × 宏观亮度因子 ×
//    大斑驳(6~20 m, ±15%) × 中尺度草簇/落叶斑(0.5~2 m, ±22%) × 细颗粒(9 cm, ±35%) × 像素尺度微颗粒(3.4 / 1.4 cm / 8 mm,
//    ±57 / 62 / 64%)；全部取自世界 EN 坐标二维值噪声（视角无关、TAA 下稳定），各按「像素足迹 / 波长」淡出
//    （detailWeight：一个波长 ≥ 约 2.5 像素才画；microWeight 更宽一点，让 2~5 m 内的碎屑颗粒可见）；
//  · 宏观亮度：l = 场景色亮度，lumF = clamp(0.55 + 0.9·l / lRef, 0.35, 1.35)（lRef = 页面地面平均亮度常数，
//    场景色所在域；掠射角时压低场景亮度权重，免把影像的横向拉丝带进林地色）；
//  · 空地圆内：平滑切到偏亮的受光草地色（FLOOR_GRASS，0.5~2 m 草簇 ±20%），k ≥ 0.92 以程序化草地为主；
//  · 太阳高度：按 sunColor 的暖度（1 − G/R）给程序化地表乘暖色并压暗（低太阳更暗更暖）；
//  · 与场景色混合：k = 程序化权重（≤ nearMeshM 时 0.85，远处降到 0.45 保留影像大轮廓；掠射角下提到 0.95）；
//  · 色板是线性反照率：线性输出目标直接用；显示域目标（params.w 低 1 位 = 0）按 pow(1/2.2) 转显示值后再混合。
@fragment
fn fs_floorComposite(in : FsOut) -> @location(0) vec4<f32> {
  let px = vec2<i32>(in.clip.xy);
  let scene = textureLoad(sceneColorTex, px, 0);
  let depth = textureLoad(depthCopy, px, 0);
  let s = textureLoad(shadeMask, px, 0).r;
  let m = 1.0 - fu.near.z * s;
  // 屏幕像素中心 → NDC → 相机相对世界点（与 fs_groundMask 同式）→ 相对锚点 EN（米）
  let ndc = vec2<f32>(in.clip.x / camera.viewportSize.x * 2.0 - 1.0, 1.0 - in.clip.y / camera.viewportSize.y * 2.0);
  let p4 = fu.invViewRotProj * vec4<f32>(ndc, depth, 1.0);
  let pRel = p4.xyz / select(1.0, p4.w, abs(p4.w) >= 1e-9);
  // 第 9 轮：像素在地面上的真实足迹（米 / 像素）——两个屏幕导数：沿 x 一像素、沿 y 一行的地面位移。
  // 导数内建只能在一致控制流（uniform control flow）里调用 → 必须排在下面两处提前返回之前（天空像素白算一次，结果弃用）
  let stepX = dpdx(pRel * EARTH_RADIUS);
  let stepY = dpdy(pRel * EARTH_RADIUS);
  // 天空像素（深度缓冲清屏值 1.0）：原样返回。不用固定阈值（如 0.999）——近平面很小时（调试机位 0.3 m）几百米外的
  // 地形深度也会 ≥ 0.999，会被误判成天空、留下一块没合成的原始影像
  if (depth >= 1.0) { return vec4<f32>(scene.rgb, scene.a); }
  if (abs(p4.w) < 1e-9) { return vec4<f32>(scene.rgb * m, scene.a); }
  let rel = (camera.camHi.xyz - fu.anchorHi.xyz) + (camera.camLo.xyz - fu.anchorLo.xyz) + pRel;
  let en = vec2<f32>(dot(rel, fu.enuE.xyz), dot(rel, fu.enuN.xyz)) * EARTH_RADIUS;
  let dist = length(pRel) * EARTH_RADIUS;
  let cosA = abs(dot(normalize(pRel), fu.enuU.xyz));
  // 第 6 轮原足迹口径 footOld = 横向足迹 / cos(俯角)（cosA = sin(俯角)：0 = 贴地平视、1 = 垂直俯视）：俯视 / 近处（grazing = 0）
  // 的各层淡出沿用这一口径 → 与此前逐位相同。footM = 平地掠射足迹（横向足迹 / sin(俯角)）：只给足迹自适应团簇颗粒定波长
  let sinDep = max(cosA, 0.04);
  let cosDep = sqrt(max(1.0 - cosA * cosA, 2.5e-3));
  let footOld = dist * fu.atlas.w / cosDep;
  let footM = dist * fu.atlas.w / sinDep;
  // 第 9 轮（掠射角的真实足迹）：第 8 轮的掠射判定拿「视线相对水平面的俯角」当「视线相对地面的夹角」—— 朝上坡看时视线
  // 接近水平（俯角 ≈ 0）就被判成贴地掠射，其实视线与坡面的夹角有 4~5°。现在用屏幕导数直接量：
  //  · latPx = 沿屏幕 x 一像素的地面位移（≈ 横向足迹）；footT = 沿屏幕 y 一行的地面位移（沿视线的真实足迹，含地形坡度）；
  //  · aniso = footT / latPx = 1 / sin(视线与地面的夹角)：1 = 正对地面看，越大越掠射（平地上 = 1 / sin(俯角)）；
  //  · grazing = smoothstep(GRAZE_A0, GRAZE_A1, aniso)：夹角 > 5.7° 为 0、< 2.6° 为 1（平地上与第 8 轮相同：眼高 1.7 m
  //    约 17 m 起算，近处地面 grazing = 0）。
  // 按 footFade = mix(footOld, footT, grazing) 淡出的各层，在屏幕上沿视线的周期都 ≥ 约 2.5~8 行 → 不会被透视压成
  // 只剩一个方向的条纹（第 4 轮眼平草地的横向木纹 = 这些层沿视线欠采样走样）。
  let latPx = max(length(stepX), 1e-6);
  let footT = clamp(length(stepY), latPx, 1.0e4);
  let grazing = smoothstep(GRAZE_A0, GRAZE_A1, footT / latPx);
  let footFade = mix(footOld, footT, grazing);
  // 掠射角补回的世界坐标大色斑（48 / 24 / 9 m）的足迹权重：沿视线周期 λ / footT 不足约 8 行起淡、不足约 2.5 行归零
  let wP48 = detailWeight(footT / 48.0);
  let wP24 = detailWeight(footT / 24.0);
  let wP9 = detailWeight(footT / 9.0);
  // 第 9 轮（掠射角补回的低频明暗）——分两类，屏幕上沿视线的周期都 ≥ 约 2.5~8 行，不会被透视压成单方向条纹：
  // ① 世界坐标大色斑（48 / 24 / 9 m）：世界各向同性，掠射时在屏幕上成「宽而矮的软横向色带」（透视本来如此），沿视线周期 = λ / footT，
  //    太薄时按 wP48 / wP24 / wP9 淡出 → 中远景的成片明暗靠它（48 m 一层一直管到约 150~170 m 外），再远只剩平均色；
  // ② 「极坐标足迹坐标」里的细颗粒（16 / 8 像素格，下面 pc）：以相机脚点为极点，(方位角 az, asinh(Hc/sc))：
  //    · 屏幕一列 = 一条过相机脚点的放射线（az 不变）、一行 = 同一深度 → az 只随屏幕 x 变、asinh(Hc/sc) 只随屏幕 y 变；
  //    · 沿视线每行的 asinh(Hc/sc) 步长 = 1 / 焦距（像素）≈ 横向每像素的方位角步长 → 这两个坐标里的噪声在屏幕上各向同性，
  //      且格子在屏幕上恒为 N 像素（世界尺寸 = N × latPx：8 px 格画到约 125 m ≈ 一格 1 m 的草簇，中景 40~100 m 的草地颗粒靠它；
  //      16 px 到约 90 m；更粗的格子在远处比草甸可见高度还大、被林墙截成一排竖抹子，所以远处的大尺度变化交给 ①）。
  //    · 幅度保持克制（isoLf 在 mul 与 gMul 里各加一次 → 草地上的实际起伏 ≈ 2 倍）：远处只留柔和的颗粒，不成斑点；
  //    · 坡度 β（远离相机升高为正，取自屏幕 y 方向导数的竖直分量）把坡面转成水平面：H = 相机离地高（fu.groundParams.y）、
  //      Hc = H·cosβ、sc = s/cosβ − H·sinβ（s = 像素到相机脚点的水平距离）。
  //    不能用的两种写法（都出过竖条）：直角坐标 (横向偏移 ℓ, Q) —— 屏幕一列上 ℓ 随深度线性变长（斜着穿过噪声格）→ 细密的
  //    斜向梳齿纹；按世界尺寸取样的大团块（6.3 / 2.1 m）沿视线拉长后上窄下宽（楔尖指向灭点）→ 远看是一片放射状条纹。
  // 第 8 轮的写法（enIso）另有两处错：① 把「像素相对森林锚点的坐标」en 当成「相对相机」的坐标去压缩，多减了约 0.9 km 的
  // 相机偏移 → 噪声坐标随屏幕方位角逐像素滑动、沿 y 几乎不变 → 平视时 20~150 m 的草地成了一片竖条（雨丝，第 5 轮检查
  // 判为回归）；② 以水平面为基准 → 朝上坡看时沿视线的坐标几乎不变（同样的竖条）。
  var isoLf = 0.0;
  if (grazing > 0.0) {
    let camRel = (camera.camHi.xyz - fu.anchorHi.xyz) + (camera.camLo.xyz - fu.anchorLo.xyz);
    let toPx = en - vec2<f32>(dot(camRel, fu.enuE.xyz), dot(camRel, fu.enuN.xyz)) * EARTH_RADIUS;
    // 相机水平前向轴（ENU 平面内）：反投影 NDC 中心两个深度点的连线方向 = 视轴 → 去掉竖直分量（方位角以它为 0 → 接缝永远在身后）
    let oA = fu.invViewRotProj * vec4<f32>(0.0, 0.0, 0.25, 1.0);
    let oB = fu.invViewRotProj * vec4<f32>(0.0, 0.0, 0.5, 1.0);
    var axis = oB.xyz / oB.w - oA.xyz / oA.w;
    axis = axis - fu.enuU.xyz * dot(axis, fu.enuU.xyz);
    let f0 = vec2<f32>(dot(axis, fu.enuE.xyz), dot(axis, fu.enuN.xyz));
    let fLen = length(f0);
    if (fLen > 1e-9) {
      let fwd = f0 / fLen;
      let side = vec2<f32>(-fwd.y, fwd.x);
      // 坡度 tanβ：屏幕向下一行（stepY）的地面点离相机更近 —— 它比本行低 → 地面朝远处升高
      let rise = -dot(stepY, fu.enuU.xyz);
      let run = max(length(stepY - fu.enuU.xyz * dot(stepY, fu.enuU.xyz)), 1e-6);
      let tanB = clamp(rise / run, -1.7320508, 1.7320508);      // ±60°
      let cosB = inverseSqrt(1.0 + tanB * tanB);
      let sinB = tanB * cosB;
      let camH = max(fu.groundParams.y, 0.5);                    // 相机离地高（米；库缺省 / 非有限时页面写 0 → 取 0.5）
      let hc = max(camH * cosB, 0.05);                           // 坡面转水平后的相机高 H·cosβ
      let sc = max(length(toPx) / cosB - camH * sinB, 0.05);     // 沿坡到「倾斜后相机脚点」的距离 s/cosβ − H·sinβ
      let hq = hc / sc;
      // pc = (相对前向轴的方位角, asinh(Hc/sc)) / 每像素角步长 → 单位是（水平 / 竖直的）像素
      let pc = vec2<f32>(atan2(dot(toPx, side), dot(toPx, fwd)), log(hq + sqrt(1.0 + hq * hq))) / fu.atlas.w;
      isoLf = ((valueNoise2(pc / 16.0 + vec2<f32>(67.3, 29.5)) - 0.5) * 0.20 * (1.0 - smoothstep(40.0, 90.0, dist))
             + (valueNoise2(pc / 8.0 + vec2<f32>(7.1, 61.3)) - 0.5) * 0.24 * (1.0 - smoothstep(55.0, 125.0, dist))) * grazing;
    }
    isoLf = isoLf + ((valueNoise2(en / 48.0 + vec2<f32>(5.9, 37.1)) - 0.5) * 0.18 * wP48
                   + (valueNoise2(en / 24.0 + vec2<f32>(83.7, 13.1)) - 0.5) * 0.18 * wP24
                   + (valueNoise2(en / 9.0 + vec2<f32>(53.3, 21.9)) - 0.5) * 0.16 * wP9) * grazing;
  }
  // ── 细节噪声（世界 EN 坐标；各层按「足迹 / 波长」淡出：权重为 0 的层直接跳过，山坡 / 空中机位只算得到的那几层）──
  let wL = detailWeight(footFade / 13.0);   // 大斑驳：13 m + 6.1 m（6~20 m 尺度）
  let wM = detailWeight(footFade / 0.61);   // 中尺度：1.37 m + 0.61 m（草簇 / 落叶斑）
  let wF = detailWeight(footFade / 0.09);   // 细尺度：9 cm（3~12 cm 颗粒）
  let wG1 = microWeight(footFade / 0.034);  // 微颗粒：3.4 cm（枯叶碎屑）
  let wG2 = microWeight(footFade / 0.014);  // 微颗粒：1.4 cm（针叶 / 草茎）
  let wG3 = microWeight(footFade / 0.008);  // 微颗粒：8 mm（碎屑颗粒；只在一两米内的脚下、一个格子 ≥ 3 像素时出现）
  var mul = 1.0;
  if (wL > 0.0) {
    let nL = valueNoise2(en / 13.0 + vec2<f32>(13.7, 41.3)) * 0.58 + valueNoise2(en / 6.1 + vec2<f32>(71.1, 3.9)) * 0.42;
    mul = mul + (nL - 0.5) * 0.30 * wL;                       // 大斑驳 ±15%
  }
  if (wM > 0.0) {
    let nM = valueNoise2(en / 1.37 + vec2<f32>(17.3, 5.1)) * 0.55 + valueNoise2(en / 0.61 + vec2<f32>(23.9, 43.7)) * 0.45;
    mul = mul + (nM - 0.5) * 0.44 * wM;                       // 草簇 / 落叶斑 ±22%
  }
  if (wF > 0.0) { mul = mul + (valueNoise2(en / 0.09 + vec2<f32>(29.7, 61.3)) - 0.5) * 0.70 * wF; }   // 细颗粒 ±35%
  if (wG1 > 0.0) { mul = mul + (valueNoise2(en / 0.034 + vec2<f32>(47.9, 23.3)) - 0.5) * 1.14 * wG1; } // 微颗粒 ±57%
  if (wG2 > 0.0) { mul = mul + (valueNoise2(en / 0.014 + vec2<f32>(7.3, 83.1)) - 0.5) * 1.24 * wG2; }  // 微颗粒 ±62%
  if (wG3 > 0.0) { mul = mul + (valueNoise2(en / 0.008 + vec2<f32>(59.3, 17.7)) - 0.5) * 1.28 * wG3; } // 微颗粒 ±64%
  // 第 7 轮：掠射角下世界层明暗起伏压到 0.85；第 9 轮：各层已按真实足迹 footT 淡出（沿视线周期 ≥ 约 2.5~8 行，不再走样成条纹），
  // 掠射时反而略提 1.15 补回中景的斑驳，并叠掠射角专有的低频明暗 isoLf（世界大色斑 + 极坐标紧凑团块，见上）；
  // 近处 / 俯视 / 空中机位 grazing = 0 → 逐位不变
  mul = 1.0 + (mul - 1.0) * (1.0 + 0.15 * grazing) + isoLf;
  // ── 色板：苔藓 ↔ 枯叶（随中尺度斑块噪声；波长随足迹放大，远处不退化成亚像素噪点）──
  // 第 9 轮：掠射角下色板斑块改取 9 m 世界大色斑（与 isoLf 里同一个噪声、同一足迹权重）—— 世界坐标的细斑块沿视线只剩约
  // 3 行高，会成细横纹（第 4 轮眼平林地的横向木纹来源之一）；色斑比足迹还薄时淡到中间色（平均色板）
  let palN = mix(valueNoise2(en / max(1.37, footFade * 3.0) + vec2<f32>(3.1, 9.7)), mix(0.5, valueNoise2(en / 9.0 + vec2<f32>(53.3, 21.9)), wP9), grazing);
  let litterW = smoothstep(0.34, 0.68, palN);
  var pal = mix(FLOOR_MOSS * 1.06, FLOOR_LITTER * 0.80, litterW) * FLOOR_EXPOSURE;
  // ── 空地：受光草地（第 7 轮重做：像素尺度团簇颗粒 + 0.6~2 m 草簇 + 2~6 m 成片变化 + 裸土斑 + 踩踏小径）──
  let grassW = clearingWeight(en);
  if (grassW > 0.0) {
    let wS4 = detailWeight(footFade / 3.7);  // 2~6 m 成片变化
    let wS2 = detailWeight(footFade / 1.3);  // 0.6~2 m 草簇
    let wS1 = microWeight(footFade / 0.42);  // 0.3~0.6 m 草叶团（近处）
    let nS4 = valueNoise2(en / 3.7 + vec2<f32>(31.9, 11.7));
    let nS2 = valueNoise2(en / 1.3 + vec2<f32>(5.3, 77.1));
    // 足迹自适应团簇颗粒（波长 = 3 × 足迹 → 永远约 3 像素一格；aerial 下空地不再是平涂，靠 TAA 稳定收敛）。
    // 掠射角下关掉（权重 1 − grazing → 0，由上面 isoLf 接管）
    let nSp = valueNoise2(en / max(0.42, footM * 3.0) + vec2<f32>(13.1, 47.3));
    var gMul = 1.0 + (nS4 - 0.5) * 0.80 * wS4 + (nSp - 0.5) * 0.80 * (1.0 - grazing);
    if (wS2 > 0.0) { gMul = gMul + (nS2 - 0.5) * 0.70 * wS2; }
    if (wS1 > 0.0) { gMul = gMul + (valueNoise2(en / 0.42 + vec2<f32>(83.1, 27.9)) - 0.5) * 0.70 * wS1; }
    // 掠射角下叠掠射角专有的低频明暗 isoLf（俯视 / 空中机位 grazing = 0，不受影响）。
    // 第 9 轮：第 7 轮的「掠射时压到 0.70」改为略提 1.25 —— 各层已按真实足迹 footT 淡出（沿视线周期 ≥ 约 2.5~8 行，不会走样成条纹），
    // 留下的是 3.7 m 草簇这类经得起透视压缩的成片变化，补回中景草地的斑驳
    gMul = 1.0 + (gMul - 1.0) * (1.0 + 0.25 * grazing) + isoLf;
    // 裸土斑：2~6 m 尺度噪声高处露出灰褐土（不规则块 + 边缘噪声；比草地暗一档 → 读作踩秃的土，不是粉色斑点）
    let nSoil = valueNoise2(en / 2.3 + vec2<f32>(57.7, 19.3));
    let soilW = smoothstep(0.60, 0.82, nS4 * 0.6 + nSoil * 0.4) * wS4 * 0.80;
    var gp = mix(FLOOR_GRASS * FLOOR_EXPOSURE, FLOOR_SOIL * FLOOR_EXPOSURE, soilW) * max(gMul, 0.12);
    // 踩踏小径：横穿空地的蜿蜒浅色带（中心线 n = 728 + 46·sin((e−30)/52) + 12·sin((e+8)/17)，半宽约 1.4~3.4 m，断续）
    let pathN = 728.0 + 46.0 * sin((en.x - 30.0) / 52.0) + 12.0 * sin((en.x + 8.0) / 17.0);
    let pathW = (1.0 - smoothstep(1.2, 3.2, abs(en.y - pathN)))
              * smoothstep(0.28, 0.44, valueNoise2(en / 9.0 + vec2<f32>(3.3, 71.7))) * grassW;
    gp = mix(gp, FLOOR_PATH * FLOOR_EXPOSURE * (1.0 + (nS2 - 0.5) * 0.36 * wS2), pathW);
    pal = mix(pal, gp, grassW);
  }
  // ── 宏观明暗：场景色亮度相对 lRef 的比值（限幅 [0.35, 1.35]）；掠射角压低场景亮度权重 ──
  let l = dot(scene.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
  // 第 8 轮：掠射角下场景亮度权重 0.40 → 0.08 —— 低清影像在掠射角下的横向拉丝会经 lumF 带进林地色（眼平看 40~90 m 外
  // 草地 / 林间地面的淡横向软条纹，第 3 轮起就在；程序化噪声本身已改成屏幕各向同性，剩下的条纹来自这里）
  let lumW = (1.0 - 0.60 * grazing) * (1.0 - 0.80 * grazing);
  let lumF = clamp(0.55 + 0.9 * mix(1.0, l / max(fu.groundParams.x, 1e-4), lumW), 0.35, 1.35);
  var floorCol = pal * (lumF * max(mul, 0.12));
  // 太阳高度对林下地表的影响：低太阳（sunColor 偏暖）时直射更弱更暖 → 程序化地表整体压暗偏暖（只改程序化部分，
  // 天空 / 影像份额不动）；38° 时 sunLow ≈ 0.04（亮度几乎不变、略暖），8° 时 sunLow ≈ 0.24（暗约 36%、明显偏暖）
  let sunR = max(fu.sunColor.r, 1e-4);
  let sunLow = clamp(1.0 - fu.sunColor.g / sunR, 0.0, 0.4);
  floorCol = floorCol * mix(vec3<f32>(1.0), fu.sunColor.rgb / sunR, 0.60) * (1.0 - 1.50 * sunLow);
  // 第 7 轮：远距（60~140 m 外渐变）的林下地面换成均匀的暗绿「林内色」（第 7 轮：枯叶褐色板在掠射角下被透视拉成
  // 横 / 竖长条，远环巨型替身之间的缝也会把它露出来；换色后远地面明暗低于冠层噪声）。空地只换 15% → 保持亮斑
  let farPlane = smoothstep(60.0, 140.0, dist);
  let farCol = FLOOR_FAR * FLOOR_EXPOSURE * lumF * max(mul, 0.12);
  floorCol = mix(floorCol, farCol, farPlane * mix(FLOOR_FAR_MIX, 1.0 - FLOOR_FAR_MIX, grassW));
  // 显示域目标：线性色板 → pow(1/2.2)；线性 HDR 目标直接用线性值（下游色调映射）
  if ((u32(fu.params.w) & 1u) == 0u) { floorCol = pow(max(floorCol, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)); }
  // 与场景色混合：k 随距离（近 0.85 → 90 m 处 0.45），但：
  //  · 掠射角下影像被透视压成横条 → 提到 0.95 用程序化地表盖掉；
  //  · 空地圆内无论远近都以程序化草地为主（k ≥ 0.98）；
  //  · > 60~140 m 的地面 → k ≥ 0.97（第 7 轮：远处林间地面残留的淡横向条纹来自那 8~55% 的低清影像）
  let farW = smoothstep(fu.near.x, fu.near.x + 90.0, dist);
  let kBase = mix(mix(FLOOR_K_NEAR, FLOOR_K_FAR, farW), 0.95, grazing);
  // 第 8 轮：过了森林外沿（> 5.8~6.4 km）程序化地表淡出 → 山脊凹口里透出的远山保持引擎距离霾的浅灰蓝（不被刷成暗橄榄直边色带）
  let k = max(max(kBase, grassW * FLOOR_K_GRASS), farPlane * FLOOR_K_FARPLANE) * (1.0 - smoothstep(FLOOR_REACH0, FLOOR_REACH1, dist));
  return vec4<f32>(mix(scene.rgb, floorCol, k) * m, scene.a);
}

// 地表合成回写：把离屏地表色逐像素原样写回场景色目标（不混合；attachment 与采样分属两个 render pass，无读写冲突）
@fragment
fn fs_floorBlit(in : FsOut) -> @location(0) vec4<f32> {
  return textureLoad(sceneColorTex, vec2<i32>(in.clip.xy), 0);
}

// ── 步进（移植自参考实现 forest/march.wgsl：atlas_uv / in_frame / solid / coverage_at / march_frame）──
struct Ctx {
  n          : f32,   // grid（每边帧数）
  res0       : f32,   // 每帧 base level 纹素数（半纹素内缩用）
  lod        : f32,   // 连续 mip 级（颜色 / 法线采样；近景可比 marchLod 细一级）
  marchLod   : f32,   // 深度 / 覆盖率步进用的整数级
  thr        : f32,   // 覆盖率阈值
  detail     : f32,   // 近景（< 45 m）细节权重：叶簇 / 树皮条纹 / 解析树干（0 = 关）
  crownDetail: f32,   // 近排林冠（90~420 m）叶团明暗细节权重（0 = 关）
  frameHalf  : f32,   // 该变体的画幅半边长（米）
  radius     : f32,   // 该变体的包围球半径（米）
}

// 植物空间点 p 在第 cell 帧坐标系里的位置：xy = 帧内 uv，z = 沿视线的归一化深度 d ∈ [−1, 1]
fn framePoint(m : Ctx, layer : i32, cell : vec2<f32>, p : vec3<f32>) -> vec3<f32> {
  let f = frameDir(cell, m.n);
  let b = frameBasis(f);
  let s = 0.5 / vec2<f32>(m.frameHalf, m.frameHalf);
  let q = p - fu.varCenterRadius[layer].xyz;
  return vec3<f32>(dot(q, b.r) * s.x + 0.5, dot(q, b.u) * s.y + 0.5, dot(q, f) / m.radius);
}

struct TrunkHit { ok : bool, t : f32 }

// 解析圆台：轴 = 植物 y 轴、半径 r0@y=0 → r1@y=yTop（线性）、只接受命中点 y ∈ [yLo, yHi] 的交点（t ∈ [t0, t1]）。
// 图集每帧只有 256 纹素（4 cm/纹素），几米外看树干要放大十几倍 → 轮廓成 4 cm 阶梯、斜步进穿过纹素行还会拉横带；
// 替身多边形的真实主干在枝下高以内是笔直的（根部带根颈外扩），直接解析求交 → 轮廓与法线都连续
fn trunkEntry(o : vec3<f32>, d : vec3<f32>, r0 : f32, r1 : f32, yTop : f32, yLo : f32, yHi : f32, t0 : f32, t1 : f32) -> TrunkHit {
  let k = (r1 - r0) / max(yTop, 1e-3);
  let a0 = r0 + k * o.y;                 // r(y(t)) = a0 + a1·t
  let a1 = k * d.y;
  let A = dot(d.xz, d.xz) - a1 * a1;
  let B = dot(o.xz, d.xz) - a0 * a1;
  let C = dot(o.xz, o.xz) - a0 * a0;
  if (A <= 1e-9) { return TrunkHit(false, 0.0); }
  let disc = B * B - A * C;
  if (disc < 0.0) { return TrunkHit(false, 0.0); }
  let sq = sqrt(disc);
  let tEnter = (-B - sq) / A;
  let tExit = (-B + sq) / A;
  let tS = max(tEnter, t0);
  if (tS >= tExit || tS > t1) { return TrunkHit(false, 0.0); }
  let y = o.y + d.y * tS;
  if (y < yLo || y > yHi) { return TrunkHit(false, 0.0); }
  return TrunkHit(true, tS);
}

// 带根颈外扩的主干求交（第 5 轮）：fu.varTrunk = [根部半径 rRoot（y = 0，含外扩）, 笔直段顶端半径 rTop, yTop]。
// 半径剖面 = 笔直段线性圆台 × (1 + ROOT_FLARE·exp(−y / ROOT_FLARE_SCALE))（与 ProceduralTree.treeRootFlare 同式；
// 在 y = 0 处倍率恰为 1 + ROOT_FLARE，所以笔直段根部半径 = rRoot / (1 + ROOT_FLARE)）。
// 分两段线性圆台求交：根颈段 [−ROOT_DEPTH, yN]（rRoot@0 → rNeck@yN，yN = min(0.5 m, 0.5·yTop)）与笔直段
// [yN, yTop]（rStraight0@0 → rTop@yTop）。两段在 yN 处半径连续，取更近的命中。
fn trunkHitRoot(o : vec3<f32>, d : vec3<f32>, rRoot : f32, rTop : f32, yTop : f32, t0 : f32, t1 : f32) -> TrunkHit {
  let rStraight0 = rRoot * (1.0 / (1.0 + ROOT_FLARE));
  let yN = min(NECK_TOP_M, max(yTop * 0.5, 0.05));
  let rStraightN = rStraight0 + (rTop - rStraight0) * (yN / max(yTop, 1e-3));
  let rNeck = rStraightN * (1.0 + ROOT_FLARE * exp(-yN / ROOT_FLARE_SCALE));
  let a = trunkEntry(o, d, rStraight0, rTop, yTop, yN - 0.04, yTop + 0.03, t0, t1);
  let b = trunkEntry(o, d, rRoot, rNeck, yN, -ROOT_DEPTH - 0.03, yN + 0.02, t0, t1);
  // WGSL 的 select 只接标量 / 向量，结构体用分支返回
  if (!a.ok) { return b; }
  if (b.ok && b.t < a.t) { return b; }
  return a;
}

// 帧内 uv → 图集 uv：按当前级的半纹素内缩，保证双线性采样不跨帧（图集 v 轴 = 帧向上）
fn atlasUv(m : Ctx, cell : vec2<f32>, uv : vec2<f32>) -> vec2<f32> {
  let pad = exp2(m.lod) * 0.5 / m.res0;
  return (cell + clamp(uv, vec2<f32>(pad), vec2<f32>(1.0 - pad))) / m.n;
}
fn inFrame(uv : vec2<f32>) -> bool { return all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)); }

// 采样点 s（帧内 uv + 归一化高度）是否落在实心壳里；预乘解码：h = 深度通道 / 覆盖率
fn solid(m : Ctx, layer : i32, cell : vec2<f32>, s : vec3<f32>) -> bool {
  if (!inFrame(s.xy)) { return false; }
  let dz = textureSampleLevel(atlasDepth, atlasSampler, atlasUv(m, cell, s.xy), layer, m.marchLod).rg;
  let cov = max(dz.y, 1e-4);
  let h = clamp(dz.x / cov, 0.0, 1.0) * 2.0 - 1.0;
  return dz.y > 0.02 && s.z <= h && s.z >= h - SHELL;
}
fn coverageAt(m : Ctx, layer : i32, cell : vec2<f32>, uv : vec2<f32>) -> f32 {
  if (!inFrame(uv)) { return 0.0; }
  return textureSampleLevel(atlasDepth, atlasSampler, atlasUv(m, cell, uv), layer, m.marchLod).g;
}

struct Hit { hit : bool, t : f32, uv : vec2<f32> }

// 沿射线 o + d·t（t ∈ [t0, t1]，植物空间）在帧 cell 的烘焙深度里步进：先粗步找「由空进实」，再二分 6 次细化
fn marchFrame(m : Ctx, layer : i32, cell : vec2<f32>, o : vec3<f32>, d : vec3<f32>, t0 : f32, t1 : f32) -> Hit {
  let f = frameDir(cell, m.n);
  let b = frameBasis(f);
  let s = 0.5 / vec2<f32>(m.frameHalf, m.frameHalf);   // 米 → 帧内 [0, 1]
  let radius = m.radius;
  let q0 = o - fu.varCenterRadius[layer].xyz;
  let A = vec3<f32>(dot(q0, b.r) * s.x + 0.5, dot(q0, b.u) * s.y + 0.5, dot(q0, f) / radius);
  let B = vec3<f32>(dot(d, b.r) * s.x, dot(d, b.u) * s.y, dot(d, f) / radius);
  let depthSpan = abs(B.z) * (t1 - t0);
  let steps = clamp(i32(ceil(depthSpan / (0.8 * SHELL))), 6, 40);
  let dt = (t1 - t0) / f32(steps);
  var tPrev = t0;
  var inside = false;
  for (var i = 0; i <= steps; i++) {
    let t = t0 + dt * f32(i);
    let sol = solid(m, layer, cell, A + B * t);
    if (inside || i == 0) {
      inside = sol;
      tPrev = t;
      continue;
    }
    if (sol) {
      var lo = tPrev;
      var hi = t;
      for (var k = 0; k < 6; k++) {
        let mid = 0.5 * (lo + hi);
        if (solid(m, layer, cell, A + B * mid)) { hi = mid; } else { lo = mid; }
      }
      let sc = A + B * hi;
      var cov = coverageAt(m, layer, cell, sc.xy);
      // 近景叶簇细节：图集每帧只有 256 纹素（纹素 4 cm），几米外看会被放大十几倍成糊块。按命中点
      // （植物空间）取 25 cm 尺度的值噪声给覆盖率加减抖动 —— 等效于在糊块的半透明边缘里
      // 「抠」出叶簇大小的缺口与碎叶；噪声只取决于位置，不随视角 / 帧号变，TAA 下稳定。
      // 只对叶片抠（反照率 g > r）：树皮要整块实心，否则近处树干会被抠成半透明麻点
      if (m.detail > 0.0) {
        let ab = textureSampleLevel(atlasAlbedo, atlasSampler, atlasUv(m, cell, sc.xy), layer, m.marchLod);
        if (ab.g > ab.r) { cov = cov + (valueNoise3((o + d * hi) * 4.0) - 0.5) * m.detail; }
      }
      if (cov > m.thr) { return Hit(true, hi, sc.xy); }
      inside = true;
    }
    tPrev = t;
  }
  return Hit(false, 0.0, vec2<f32>(0.0));
}

// 视线方向 v（植物空间，指向观察者）落在哪一帧：所在三角形的 3 个顶点帧按四次方权重随机挑 1 个
fn pickFrame(n : f32, v : vec3<f32>, xi : f32) -> vec2<f32> {
  let gp = hemiOctEncode(v) * (n - 1.0);
  let base = min(floor(gp), vec2<f32>(n - 2.0));
  let fr = gp - base;
  var c0 = base;
  var w = vec3<f32>(1.0 - fr.x - fr.y, fr.x, fr.y);
  if (fr.x + fr.y >= 1.0) {
    c0 = base + vec2<f32>(1.0, 1.0);
    w = vec3<f32>(fr.x + fr.y - 1.0, 1.0 - fr.y, 1.0 - fr.x);
  }
  w = w * w;
  w = w * w;
  w = w / (w.x + w.y + w.z);
  if (xi < w.x) { return c0; }
  if (xi < w.x + w.y) { return base + vec2<f32>(1.0, 0.0); }
  return base + vec2<f32>(0.0, 1.0);
}

// 逐树色调（8 位种子）：种子 0 或非叶 = 不染色；约 6% 个体（seed 为 17 的正倍数：17,34,…,255 共 15/255 ≈ 5.9%）是
// 秋色 / 黄叶株 —— 整棵往暖黄 (1.4, 1.05, 0.45) 拉（按种子高 4 位决定浓淡）；其余：低 4 位色相（偏黄 ↔ 偏蓝绿）、
// 高 4 位明度（约 ±20%）抖动
fn treeTint(seed : u32, leafy : bool) -> vec3<f32> {
  if (seed == 0u || !leafy) { return vec3<f32>(1.0); }
  let h1 = f32(seed & 15u) / 15.0;
  let h2 = f32((seed >> 4u) & 15u) / 15.0;
  let t = mix(vec3<f32>(0.72, 0.99, 0.94), vec3<f32>(1.32, 1.04, 0.58), h1) * mix(0.64, 1.34, h2);
  let base = mix(vec3<f32>(1.0), t, 0.85);
  if ((seed % 17u) == 0u) {
    let autumnK = mix(0.55, 1.0, h2);
    return mix(base, vec3<f32>(1.4, 1.05, 0.45) * mix(0.85, 1.10, h1), autumnK);
  }
  return base;
}

// 坡向受光（宏观法线）：记录里 8 位 × 2 八面体 → 锚点 ENU 单位法线 → ECEF。平地 = 天向（解码 128,128）。
fn terrainNormal(oct2 : u32) -> vec3<f32> {
  let te = f32(oct2 & 0xFFu) * (2.0 / 255.0) - 1.0;
  let tn = f32((oct2 >> 8u) & 0xFFu) * (2.0 / 255.0) - 1.0;
  let tu = max(1.0 - abs(te) - abs(tn), 0.0);
  return normalize(fu.enuE.xyz * te + fu.enuU.xyz * tu + fu.enuN.xyz * tn);
}

// 相机相对点（米）→ 常规深度 [0, 1]：与 G-Buffer 同一投影（抖动后的 viewRotProj），大 = 远
fn clipDepth(pM : vec3<f32>) -> f32 {
  let c = camera.viewRotProj * vec4<f32>(pM * (1.0 / EARTH_RADIUS), 1.0);
  return c.z / c.w;
}

// ── 表面着色（第 5 轮抽出：替身命中点 fs_main 与近景真网格 fs_mesh 共用同一套算式）──
struct Surface {
  pHit : vec3<f32>,        // 植物空间表面点（米，未乘 scale）
  albedo : vec3<f32>,      // 线性反照率（叶片的叶簇细节噪声在里面叠）
  aoBaked : f32,           // 烘焙 AO
  nLeaf : vec3<f32>,       // 植物空间叶片法线（已翻成朝向观察者；树皮不用它，另取圆柱径向）
  viewDir : vec3<f32>,     // 植物空间视线方向（相机 → 表面点，单位）
  rot : mat3x3<f32>,       // 植物 → 世界旋转（列 = 植物轴在世界里的方向）
  scale : f32,
  vi : i32,                // 变体 = 图集层
  seed : u32,              // 色调种子
  oct2 : u32,              // 地表法线八面体两个字节
  rootEN : vec2<f32>,      // 树根在锚点 ENU 平面上的相机相对坐标（米）
  tHit : f32,              // 相机到表面点的距离（米）：雾
  detail : f32,            // 近景叶簇 / 树皮纹细节权重（0 = 关）
  crownDetail : f32,       // 近排林冠叶团明暗权重（0 = 关）
  lodBase : f32,           // 图集连续 mip 级（真网格传 0：深度衰减全程可信）
  leafy : bool,            // 叶片（true）/ 树皮（false）
  trans : f32,             // 叶背透光系数（替身 0.15；真网格叶片更薄更通透 0.24）
  ambient : f32,           // 半球环境光系数（替身 0.60；真网格 0.78——单个叶片是实心面，没有图集里多层叶的平均提亮）
  standLum : f32,          // 林分斑块明度倍率（60~200 m 噪声；顶点阶段按树根 EN 算好）
  standHue : f32,          // 林分斑块色相偏移（正 = 偏黄绿、负 = 偏深蓝绿）
  isRing : bool,           // 远景 LOD 环替身（按原始 scale 判定；仅低机位保留其第 6 轮专属处理）
  aerK : f32,              // 俯瞰调色档权重（0 = 低机位第 6 轮观感，1 = 高机位俯瞰对比增强）
  fw : f32,                // 第 8 轮：远带权重 smoothstep(FAR_W0, FAR_W1, 相机到树冠心距离 d)（0 = 近景，1 = 远带）
}

// 命中表面的最终颜色（线性或显示域，按 fu.params.w 的输出域标志）：树冠球面法线混合、包裹光照、叶背透光、
// 坡向受光、林分噪声、树冠内深度变暗、逐树色调、距离雾。全部在植物空间算（L = rotᵀ·太阳方向）
fn shadeSurface(s : Surface) -> vec3<f32> {
  let pHit = s.pHit;
  let vi = s.vi;
  let rot = s.rot;
  let tHit = s.tHit;
  let lodBase = s.lodBase;
  let aoBaked = s.aoBaked;
  let dHat = s.viewDir;
  let L = vec3<f32>(dot(fu.sunDir.xyz, rot[0]), dot(fu.sunDir.xyz, rot[1]), dot(fu.sunDir.xyz, rot[2]));
  let E = fu.sunColor.rgb * fu.sunColor.w;
  let ringW = select(0.0, 1.0, s.isRing);                  // 1 = 远景 LOD 环巨型替身（按 scale 判定）
  // 第 8 轮：远带权重 —— 俯瞰档（aerK → 1）下不再看「是不是远景环」，只看距离 fw（近景树与远景树同一把尺 → 交界处连续）；
  // 低机位（aerK = 0）沿用第 6/7 轮：只有远景环吃那套专属处理（farW = ringW），近景 / 山坡观感逐位不变
  let farW = max(ringW * (1.0 - s.aerK), s.fw * s.aerK);
  // 坡向受光（宏观法线 = 树脚下的地表法线）：朝阳坡更亮、背阴坡更暗，平地为 1 →
  // 一片林冠的明暗随山形起伏（「林海」的体积感来自这里，单株的向阳 / 背光来自球面法线）
  let nT = terrainNormal(s.oct2);
  let sunUp = max(dot(fu.sunDir.xyz, fu.enuU.xyz), 0.0);
  // 第 4 轮：坡向权重加大（±1.9 倍斜率）并同时作用于直射与环境 → 空中俯瞰能读出山形明暗（N3）
  let slopeRaw = (max(dot(nT, fu.sunDir.xyz), 0.0) + 0.15) / (sunUp + 0.15);
  // 第 6 轮：坡向权重再加重 —— 幅度 1.9 → 2.85（×1.5）→ 3.3；
  // 第 7 轮：再 ×1.3 → 4.3、下限 0.12 → 0.10、上限 1.85 → 2.0；对替身 / 真网格 / 远近环一视同仁（不随距离衰减）
  // （只在俯瞰调色档 aerK → 1 时加重；山坡 / 林内低机位保持第 6 轮的 3.3 / 0.12 / 1.85，不退步）
  // 第 8 轮：俯瞰档的坡向增益再按距离收：近 → 中景 4.3 / 0.10 / 2.0（受光坡 / 阴影谷分明），远带（fw → 1）收到 2.0 / 0.45 / 1.50
  // （远脊不再被坡向放大成亮带；只留林分斑块与冠形的起伏）。低机位 aerK = 0 → 3.3 / 0.12 / 1.85 不变
  let slopeGain = mix(SLOPE_GAIN_LOW, mix(SLOPE_GAIN_AER, SLOPE_GAIN_FAR, s.fw), s.aerK);
  let slopeMin = mix(SLOPE_MIN_LOW, mix(SLOPE_MIN_AER, SLOPE_MIN_FAR, s.fw), s.aerK);
  let slopeMax = mix(SLOPE_MAX_LOW, mix(SLOPE_MAX_AER, SLOPE_MAX_FAR, s.fw), s.aerK);
  let slope = clamp(1.0 + slopeGain * (slopeRaw - 1.0), slopeMin, slopeMax);
  var c = vec3<f32>(0.0);
  if (!s.leafy) {
    // ── 树皮（R1）：圆柱径向法线（朝外，朝向相机的那一侧自然是受光面）+ 宽包裹 + 环境光下限 + 程序化纵纹 ──
    let q2 = vec2<f32>(pHit.x, pHit.z);
    let rl = max(length(q2), 1e-4);
    let nBark = vec3<f32>(q2.x / rl, 0.0, q2.y / rl);
    let ndlB = clamp((dot(nBark, L) + 0.35) / 1.35, 0.0, 1.0);
    // 近景程序化树皮：绕轴的纵向条纹（方位上密 / 高度上疏，周期连续无接缝）+ 一层细裂纹
    let ang = atan2(pHit.z, pHit.x);
    let st1 = valueNoise3(vec3<f32>(cos(ang) * 5.0, sin(ang) * 5.0, pHit.y * 2.6));
    let st2 = valueNoise3(vec3<f32>(cos(ang) * 13.0, sin(ang) * 13.0, pHit.y * 8.0));
    var barkAlbedo = s.albedo * mix(1.0, (0.60 + 0.80 * st1) * (0.78 + 0.44 * st2), s.detail);
    // 第 6 轮：树皮上的苔藓 / 深浅斑块 —— 三维噪声按世界（锚点 EN + 植物空间）坐标取值（各株不同、随高度连成片），
    // 越贴地越容易长苔（低处阈值放宽）；只在近景细节权重内生效（中远景由条纹与色调承担）
    let mossP = vec3<f32>(s.rootEN.x * 0.29 + pHit.x, pHit.y * 0.9, s.rootEN.y * 0.37 + pHit.z) * 1.7;
    let mossN = valueNoise3(mossP);
    let mossLow = 1.0 - smoothstep(0.6, 3.2, pHit.y);
    let mossW = smoothstep(0.50, 0.78, mossN + 0.22 * mossLow) * s.detail;
    barkAlbedo = mix(barkAlbedo, vec3<f32>(0.085, 0.112, 0.045) * (0.72 + 0.56 * st1), mossW * 0.80);
    // 遮蔽：贴地一段略暗；伸进树冠里的那截被枝叶围住 → 压到 0.3（否则树冠顶会冒出一根根发亮的小棍）；
    // 根部接触暗化（第 5 轮）：树干脚下再压一截，地面与树根之间有一圈暗过渡（不像插在草坪上）
    let yStraight = fu.varTrunk[vi].z;
    let occ = mix(0.78, 1.0, smoothstep(0.0, 1.6, pHit.y)) * mix(1.0, 0.30, smoothstep(yStraight - 0.9, yStraight + 0.4, pHit.y))
            * (0.55 + 0.45 * smoothstep(0.0, 1.2, pHit.y));
    let amb = mix(fu.ground.rgb, fu.sky.rgb, 0.55);
    // 直射（包裹；树皮反照率比叶子高 3 倍，系数压到 0.45 才不会比叶子还亮）× 坡向 × 遮蔽
    // + 半球环境 × 0.4 + 环境光下限 0.04 → 背光面也看得出树皮色与圆柱体积
    c = barkAlbedo * (E * (ndlB * slope * occ * 0.45) + amb * 0.40 + vec3<f32>(0.04));
  } else {
    // 叶簇明暗细节（与步进里的覆盖率细节同源）：图集被放大处补叶簇尺度的明暗；最近两排林冠（≤ 260 m）也加一层，
    // 让最近两排树冠看得出叶子团块的凹凸，而不是均匀的棉花团。噪声按表面点（植物空间）取值 → 视角 / 帧无关。
    // 只在近处 / 近排算（格点哈希一次噪声不便宜：山坡机位满屏叠绘，满屏都算会掉帧）
    var albedo = s.albedo;
    if (s.detail > 0.0 || s.crownDetail > 0.0) {
      var detailMul = 1.0;
      // 近排林冠：植物空间的点斜投影到平面后取二维值噪声（叶团顺一个方向略被拉长，这个距离上看不出来）
      if (s.crownDetail > 0.0) {
        detailMul = detailMul + (valueNoise2(vec2<f32>(pHit.x + 0.37 * pHit.y, pHit.z - 0.61 * pHit.y) * 7.0) - 0.5) * 1.8 * s.crownDetail;
      }
      // 近景：三维两层（~14 cm 叶簇 + ~5 cm 细叶团）
      if (s.detail > 0.0) {
        detailMul = detailMul + ((valueNoise3(pHit * 7.0) - 0.5) + (valueNoise3(pHit * 19.0) - 0.5) * 0.9) * s.detail;
      }
      albedo = albedo * max(detailMul, 0.08);
    }
    // ── 叶片（R2/R4/R6）：树冠球面法线 0.7 + 叶片法线 0.3；球面法线的横向分量加重（第 4 轮 1 → 1.9，第 6 轮 → 3.3）：
    // 俯视时冠顶朝上最亮、冠缘法线横过去更暗 → 单株树冠从成片林冠里读得出来，不再是一片绿毛毯 ──
    // 第 6 轮：球面法线改由「命中点相对树冠心的横向偏移」+「球面朝向观察者的分量」重建。粗 mip（空中 / 远景）的命中
    // 深度是覆盖率加权的平均深度——全落在树冠正中，按命中点直接算球面法线时每棵树一样亮、读不出单株；横向偏移由
    // 射线决定、任何 mip 级都准确，按它反推球面 → 远处每棵树冠也是「中心亮、冠缘暗」的小球
    let rCr = fu.varCrown[vi].w * 0.96;
    let qc = pHit - fu.varCrown[vi].xyz;
    let latOff = qc - dHat * dot(qc, dHat);                           // 去掉沿视线的分量
    let rLat = clamp(length(latOff) / max(rCr, 1e-3), 0.0, 0.98);      // 相对树冠心的横向半径（0 = 正中、1 = 冠缘）
    let faceK = rCr * sqrt(max(1.0 - rLat * rLat, 0.04));              // 球面朝观察者的分量
    // 第 7 轮：横向权重 3.3 → 4.5（每株更明确的亮顶 / 暗缘）；冠间遮挡 rimOcc：越靠冠缘越暗（四周被邻冠与下层叶遮住），
    // 只取决于射线的横向偏移 rLat → 粗 mip（300~1200 m）下同样生效 → 冠与冠之间的暗缝（俯瞰调色档 aerK 才启用）。
    // 第 8 轮：对俯瞰档的所有距离一视同仁 —— 此前 850~1600 m 渐隐、远景环不吃 → 近景区外沿（1.6~1.95 km）成了一条贴着接缝的
    // 无遮挡亮带，而环侧被环增益压暗 → 横贯全宽的直线接缝。近景树与远景树现在共用同一条「距离 → 明暗」曲线
    let latK = mix(CROWN_LAT_LOW, CROWN_LAT, s.aerK);
    var nCrown = normalize(latOff * vec3<f32>(latK, 1.0, latK) - dHat * faceK);
    let rimOcc = 1.0 - RIM_OCC * s.aerK * smoothstep(0.62, 1.0, rLat);
    // 远带：法线略上抬 0.30·farW（冒出近景林冠的那一截是树冠下半，球面法线朝下 → 偏暗）；近景 farW = 0 → 法线不变
    let nCrownUp = normalize(nCrown + vec3<f32>(0.0, 0.30 * farW, 0.0));
    let n = normalize(nCrownUp * 0.7 + s.nLeaf * 0.3);
    let nDir = select(n, -n, dot(n, dHat) > 0.0);                   // 环境光半球用：法线朝向观察者
    let ndlRaw = dot(n, L);
    let ndl = clamp((ndlRaw + 0.05) / 1.05, 0.0, 1.0);   // 第 4 轮：包裹 0.15 → 0.08；第 6 轮 0.08 → 0.05（背光侧更暗、单株 / 冠间对比更强）
    // AO = 烘焙 AO × 高度衰减（下部更暗；远带压平）× 树冠内深度衰减
    let span = max(fu.varCrownSpan[vi].y - fu.varCrownSpan[vi].x, 1e-3);
    let hNorm = clamp((pHit.y - fu.varCrownSpan[vi].x) / span, 0.0, 1.0);
    let aoH = mix(mix(0.42, 0.62, farW), 1.0, smoothstep(0.0, 1.0, hNorm));
    // 树冠内深度变暗（R2）：表面点在树冠椭球包络里凹进去多深（径向：从表面点到包络面的距离，米；贴着鼓包外表面
    // 的点 = 0、鼓包之间的凹处 > 0）→ 凹处越深越暗，叶团之间出体积感。用径向距离而不是沿帧视线解一元二次：
    // 山坡机位满屏叠绘，每片元多算一次开方 / 除法实测掉 15% 帧率
    let ay = clamp(rCr / max(0.5 * span, 0.1), 0.25, 1.0);
    let qs = (pHit - fu.varCrown[vi].xyz) * vec3<f32>(1.0, ay, 1.0);
    let depthInside = max(rCr - length(qs), 0.0);
    // 粗 mip（mip ≥ 3，约 500 m 外）的深度是覆盖率加权的平均深度（凹处被填平、系统性偏深），按它算「凹多深」
    // 只会把中远处整片压暗 → 深度衰减只在 mip 0~2 可信的范围内生效，远处归零
    let depthAO = 1.0 - (0.55 * (1.0 - smoothstep(1.5, 3.0, lodBase))) * clamp(depthInside / 0.6, 0.0, 1.0);
    // 第 7 轮：远带给 AO 下限 0.30 —— 粗 mip 边缘纹素的烘焙 AO 被 1/覆盖率 的量化噪声压到近 0，
    // 就是 700 m 俯瞰阳光脊面上那几十个 1~3 px 的暗点；冠间遮挡 rimOcc 一并乘进环境项
    let ao = max(aoBaked * aoH * depthAO, 0.30 * farW) * rimOcc;
    // 林分斑块（N3 / 第 6 / 7 轮）：190 m + 67 m 两层值噪声调明度、150 m + 61 m 两层调色相，都在 plantBegin（顶点阶段，
    // 每实例一次）按树根 EN 算好传进来（s.standLum / s.standHue）。第 7 轮把斑块反差加大一档：
    //  · 明度夹在 [0.60, 1.45]（σ ≈ 22%）；· 色相在「深蓝绿 (0.80, 0.90, 1.14)」↔「黄绿 (1.18, 1.06, 0.72)」两种林分类型间
    //    平滑切换（比逐通道线性拉色相更像「两个树种 / 龄级」的斑块）
    let standLum = clamp(s.standLum, mix(0.60, 0.26, s.aerK), mix(1.45, 1.85, s.aerK));
    let standTint = mix(vec3<f32>(0.80, 0.90, 1.14), vec3<f32>(1.18, 1.06, 0.72), smoothstep(-0.18, 0.22, s.standHue));
    // 再按个体尺度给一点明度差（大树 / 小树龄级）
    let sizeTint = mix(0.86, 1.10, clamp((s.scale - 0.65) / 0.85, 0.0, 1.0));
    let tint = treeTint(s.seed, true) * standTint * (standLum * sizeTint);
    // 太阳直射：引擎 LightingShader 同口径（albedo × NdotL × light.color，无 /π），乘坡向、高度 AO、深度 AO、冠间遮挡
    c = albedo * tint * (E * (ndl * mix(0.52, 1.0, aoH) * slope * depthAO * rimOcc));
    // 叶背透光：叶片是薄的，背阳一侧被阳光从后面照透（从树下仰望、逆光看树冠时的那层亮绿）
    c = c + albedo * tint * (E * (s.trans * max(-ndlRaw, 0.0) * depthAO * slope * rimOcc));
    // 半球环境光（R2：环境项下调 × 0.72，让直射主导明暗；坡向也作用于环境）；第 6 轮：叶背提亮 ——
    // 朝观察者的是叶背（叶片法线与视线同向：dot(nLeaf, camera→surface) > 0）时环境项 × (1 + 0.30·背向度)，
    // 从树下仰望 / 贴脸看树冠内侧不再一片死黑；
    // 第 7 轮：贴脸（距相机 < 2.6 m）的叶背再抬一档（×LEAF_NEAR_BACK）并给一点整体提亮 → 树冠内仰视 lum 33 → ≥ 45
    let backW = clamp(dot(s.nLeaf, dHat), 0.0, 1.0);
    let nearW = 1.0 - smoothstep(0.8, 2.6, tHit);
    let backBoost = 1.0 + LEAF_BACK_AMBIENT * backW + LEAF_NEAR_BACK * nearW * backW + LEAF_NEAR_LIFT * nearW;
    c = c + albedo * mix(fu.ground.rgb, fu.sky.rgb, nDir.y * 0.5 + 0.5) * ao * mix(1.0, slope, 0.55) * s.ambient * backBoost;
    // N3：降饱和约 15%（往亮度拉），去掉「荧光柠檬绿」
    let lumL = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = mix(vec3<f32>(lumL), c, 0.85);
  }
  c = c * fu.params.z;
  // 第 7 轮：俯瞰调色档（aerK）的中远距压暗（320~900 m 渐变，最多 FAR_DIM）。
  // 第 8 轮：远带的压暗 / 少雾 / 降饱和全部按「距离权重 fw」连续过渡，近景树与远景树同一把尺（此前只有远景环乘环增益、
  // 吃单独的少雾 → 近景区外沿两侧 60 ↔ 107 一条直线接缝）。增益按相机高出树根 camH 分档（低相机侧光偏亮 → 取小）。
  // 低机位 aerK = 0 → 这些项全为 0，山坡 / 林内观感不变
  // 增益分档同样看「相机离地高度」：低相机（空中 300 m）看远带是侧光面 → RING_GAIN_LOW；高俯瞰（700 m）俯看冠顶 → RING_GAIN
  let ringG = mix(RING_GAIN_LOW, RING_GAIN, smoothstep(380.0, 470.0, fu.groundParams.y));
  let aerF = s.aerK * s.fw;
  c = c * mix(1.0, ringG, aerF) * (1.0 - FAR_DIM * s.aerK * smoothstep(320.0, 900.0, tHit));
  c = c * mix(1.0, AER_GAIN, s.aerK);
  let lumF8 = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  c = mix(c, vec3<f32>(lumF8), RING_DESAT * aerF);
  // 距离雾（起点以外，与山坡机位同一份雾色）；远带只吃 RING_FOG 比例的雾 —— 雾色比低空天色亮，吃满了雾带会压过天空
  let fogW = 1.0 - exp(-fu.fog.w * max(tHit - FOG_START_M, 0.0));
  c = mix(c, fu.fog.rgb, fogW * (1.0 - (1.0 - RING_FOG) * aerF));
  // 输出域：线性 HDR 目标且下游色调映射 → 原样；否则 pow(1/2.2)（同 PointCloudPass 的 flags 判据）
  if ((u32(fu.params.w) & 1u) == 0u) { c = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)); }
  return c;
}

struct MarchOut {
  @builtin(frag_depth) depth : f32,
  @location(0) color : vec4<f32>,
}

@fragment
fn fs_main(v : VsOut) -> MarchOut {
  let px = vec2<u32>(v.clip.xy);
  let rot = mat3x3<f32>(v.xAxis, v.yAxis, v.zAxis);
  let scale = v.misc.x;                     // 有效 scale（已乘林分树高起伏）
  let isRing = v.flags.x > 0.5;             // 远景 LOD 环替身（按原始 scale 判定，不受树高起伏影响）
  // 第 8 轮：俯瞰档权重 aerK 与远带权重 fw 都只看「相机高度」与「到树的距离 v.misc.y」→ 近景树与远景树连续过渡。
  // farW：俯瞰档下 = fw（不分近景 / 远景环）；低机位 = 远景环标志（保留第 6/7 轮的山坡观感）
  let aerK = v.flags.y;                     // 俯瞰调色档权重（plantBegin 按 fu.groundParams.y 算好，flat 插值）
  let fw = smoothstep(FAR_W0, FAR_W1, v.misc.y);
  let farW = max(select(0.0, 1.0, isRing) * (1.0 - aerK), fw * aerK);
  let vi = i32(v.ids.z);                    // 变体 = 图集层
  // 视线：相机在相机相对系原点，片元位置插值即视线上的点（光栅化已含 TAA 抖动）
  let dir = normalize(v.worldRel);
  // 植物空间射线：d = rotᵀ·dir/scale（|d| = 1/scale → 参数 t 就是沿视线的世界米数）
  let o = v.origin;
  let d = vec3<f32>(dot(dir, rot[0]), dot(dir, rot[1]), dot(dir, rot[2])) / scale;
  let dHat = normalize(d);
  let inv = 1.0 / d;
  let ta = (fu.varBminFrame[vi].xyz - o) * inv;
  let tb = (fu.varBmaxHeight[vi].xyz - o) * inv;
  let tmn = min(ta, tb);
  let tmx = max(ta, tb);
  let t0 = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
  let t1 = min(min(tmx.x, tmx.y), tmx.z);
  if (!(t0 < t1)) { discard; }
  // 提前剔除：盒入口已被地形 / 更近的树挡住（depthCopy = 本组绘制前的 G-Buffer 深度副本）
  if (clipDepth(dir * t0) > textureLoad(depthCopy, px, 0)) { discard; }

  let inst = v.ids.x;
  let frameNo = u32(fu.params.w) >> 1u;
  let xi = plantRand(px, inst, 3u, frameNo);
  // 覆盖率阈值逐（像素, 帧, 株）随机；120~320 m 以外（一棵树只剩十来个像素）与远景 LOD 环的巨型替身封顶 0.30
  // （第 4 轮 150~450 / 0.45 → 更早更紧：中景发暗、碎点横纹就是封顶太晚、半覆盖像素被暗地形镂空）；
  // 再远（> 1.2 km，贴着天空轮廓的那一圈）把随机范围收窄到 [0.35, 0.65] → 轮廓不再带灰白噪点镶边
  let farLod = max(smoothstep(120.0, 320.0, t0), farW); // 0 = 近处全量程随机，1 = 远处封顶
  let skyBand = smoothstep(1200.0, 2200.0, t0);
  let thrLo = mix(0.03, 0.35, skyBand);
  let thrHi = mix(mix(0.97, 0.30, farLod), 0.65, skyBand);
  let thr = mix(thrLo, max(thrHi, thrLo + 0.02), rnd01(hash2(px) ^ pcg(frameNo * 7919u + inst * 104729u)));

  var m : Ctx;
  m.n = fu.atlas.x;
  m.res0 = fu.atlas.y;
  m.frameHalf = fu.varBminFrame[vi].w;
  m.radius = fu.varCenterRadius[vi].w;
  m.thr = thr;
  m.detail = 1.25 * (1.0 - smoothstep(8.0, 45.0, t0));           // 近景细节：8 m 内满、45 m 外关
  m.crownDetail = 0.55 * (1.0 - smoothstep(130.0, 260.0, t0));   // 最近两排树冠的叶团明暗：130 m 内满、260 m 外关
  // 解析树干生效范围：18 m 内全量、55 m 外关（更远处树干只有几个像素宽，图集够用）
  let trunkW = 1.0 - smoothstep(18.0, 55.0, t0);
  // mip 级：像素足迹 = t0·pixelAngle（米），纹素（名义分辨率 = base level 的一半）= 2·frameHalf·scale/res；
  // log2(足迹/纹素) 是名义级的级别，+1 换到本图集的级别（base level 2× 超采样），再叠加偏置
  let texel = 2.0 * m.frameHalf * scale / (fu.atlas.y * 0.5);
  let lodBase = clamp(log2(max(t0 * fu.atlas.w / texel, 1e-6)) + 1.0 + LOD_BIAS, 0.0, fu.atlas.z - 1.0);
  m.marchLod = floor(lodBase + 0.25);   // 第 4 轮：步进等级偏细一点（0.5 → 0.25），中景命中更实、少碎点
  // 近景（260 m → 90 m）颜色 / 法线采样再调细一级（mip 0 封底）；步进用的 marchLod 不动，远处保持原偏置免得变吵
  m.lod = clamp(lodBase - (1.0 - smoothstep(90.0, 260.0, t0)), 0.0, fu.atlas.z - 1.0);
  // 第 6 轮 ① 远景 LOD 环的巨型替身（scale > SHADOW_MAX_SCALE）：加大 mip 偏置（+0.9 级 / 步进 +1 级）→
  //    每帧 8 纹素的小图被放大后是纵向网纹与山脊细树尖「梳齿」，粗一级让林冠融成连续的斑块
  // 第 8 轮：远带 mip 偏置 +0.9 改为按距离平滑（只加 farW 份）：交界附近的近尺度环树不吃偏置 → 与同距离近景树一样锐；
  // 越远越大越粗的树才逐步偏粗一级（消掉「线上发糊、线下锐利」的清晰度跳变，也把远环 mip 偏置从固定 +0.9 减小）
  if (farW > 0.0) {
    let farBase = clamp(lodBase + 0.9 * farW, 0.0, fu.atlas.z - 1.0);
    m.marchLod = floor(farBase + 0.25);
    m.lod = clamp(farBase - farW, 0.0, fu.atlas.z - 1.0);
  }
  // 第 6 轮 ② 近景交接带（近景真网格带外沿 nearMeshM + nearMeshBandM 起再 8 m 淡出）：替身侧颜色 / 步进 mip 封顶到
  //    ≤ 1.5（更清晰，与 26~40 m 逐树抖动交接的真网格同档清晰度；之前 30 m 外替身糊成深色细颗粒团）
  let handoffW = 1.0 - smoothstep(fu.near.x + fu.near.y, fu.near.x + fu.near.y + 8.0, t0);
  if (handoffW > 0.0 && !isRing) {
    let cap = mix(fu.atlas.z - 1.0, 1.5, handoffW);
    m.lod = min(m.lod, cap);
    m.marchLod = min(m.marchLod, floor(cap));
  }

  let cell = pickFrame(m.n, -dHat, xi);
  let h = marchFrame(m, vi, cell, o, d, t0, t1);

  // ── 近景树干：解析圆台修正轮廓 ──
  // 解析面不晚于图集命中点（图集阶梯误差一纹素以内算同一表面）、或图集根本没命中（阶梯缺口）→ 归树干；
  // 图集命中点明显更靠前 = 前面有枝叶挡着 → 保留枝叶。解析轮廓再按「像素足迹」估覆盖率过一遍随机阈值（AA）
  var tHit = h.t;
  var isTrunk = false;
  if (trunkW > 0.0) {
    let rRoot = fu.varTrunk[vi].x;
    let r1 = fu.varTrunk[vi].y;
    let yTop = fu.varTrunk[vi].z;
    let tr = trunkHitRoot(o, d, rRoot, r1, yTop, t0, t1);
    if (tr.ok && (!h.hit || tr.t <= h.t + 0.06)) {
      // 射线到树干轴的最近横向距离 vs 该处半径（与两段圆台同式的半径剖面）：差值在 ±半个像素内 = 轮廓边缘
      let dd = max(dot(d.xz, d.xz), 1e-9);
      let tca = clamp(-dot(o.xz, d.xz) / dd, t0, t1);
      let dMin = length(o.xz + d.xz * tca);
      let yCa = o.y + d.y * tca;
      let rStraight0 = rRoot * (1.0 / (1.0 + ROOT_FLARE));
      let yN = min(NECK_TOP_M, max(yTop * 0.5, 0.05));
      let rStraightN = rStraight0 + (r1 - rStraight0) * (yN / max(yTop, 1e-3));
      let rNeck = rStraightN * (1.0 + ROOT_FLARE * exp(-yN / ROOT_FLARE_SCALE));
      var rCa = mix(rRoot, rNeck, clamp(yCa / max(yN, 1e-3), 0.0, 1.0));
      if (yCa > yN) { rCa = mix(rStraight0, r1, clamp(yCa / max(yTop, 1e-3), 0.0, 1.0)); }
      let covTrunk = clamp(0.5 + (rCa - dMin) / max(tHit * fu.atlas.w, 1e-6), 0.0, 1.0);
      if (covTrunk >= thr) { isTrunk = true; tHit = tr.t; }
    }
  }
  if (!h.hit && !isTrunk) { discard; }
  let pHit = o + d * tHit;

  // 命中：三张图集同点采样（层 = 变体），按覆盖率还原（预乘）；解析树干按解析命中点反算帧内 uv
  // （用 if 而不是 select：select 两边都会求值，framePoint 的基向量对每个叶片片元白算一遍）
  var hitUv = h.uv;
  if (isTrunk) { hitUv = framePoint(m, vi, cell, pHit).xy; }
  let auv = atlasUv(m, cell, hitUv);
  let a = textureSampleLevel(atlasAlbedo, atlasSampler, auv, vi, m.lod);
  let nTex = textureSampleLevel(atlasNormal, atlasSampler, auv, vi, m.lod);
  let dz = textureSampleLevel(atlasDepth, atlasSampler, auv, vi, m.lod);
  let cov = max(dz.g, 1e-3);
  // 第 7 轮：远景环的粗 mip 边缘纹素覆盖率可低到 0.02，1/cov 会把 8 位量化噪声放大成噪声色 / 噪声 AO（700 m 俯瞰脊面
  // 上 1~3 px 暗点的来源）→ 远景环的解码分母设下限 RING_COV_MIN（颜色比例不变，低覆盖纹素不再被放大）
  let covDec = max(cov, RING_COV_MIN * farW);
  var albedo = clamp(a.rgb / covDec, vec3<f32>(0.0), vec3<f32>(1.0));
  let aoBaked = clamp(a.a / covDec, 0.0, 1.0);
  let nLeaf = octDecode(clamp(nTex.rg / covDec, vec2<f32>(0.0), vec2<f32>(1.0)) * 2.0 - 1.0);
  // 树皮：解析命中点若落在图集里树干足迹的边缘外（阶梯缺口），采样到的是空背景 → 用树皮基色
  if (isTrunk && dz.g < 0.25) { albedo = BARK_COLOR; }
  let leafy = !isTrunk && albedo.g > albedo.r * 1.15 && albedo.g > albedo.b * 1.5;

  // 表面着色：树冠球面法线 / 包裹光照 / 叶背透光 / 坡向受光 / 林分噪声 / 树冠内深度变暗 / 逐树色调 / 叶簇细节 / 雾
  // （第 5 轮抽成 shadeSurface，与近景真网格 fs_mesh 共用同一套算式 → 30 m 交接带两侧观感连续）
  var s : Surface;
  s.pHit = pHit;
  s.albedo = albedo;
  s.aoBaked = aoBaked;
  s.nLeaf = nLeaf;
  s.viewDir = dHat;
  s.rot = rot;
  s.scale = scale;
  s.vi = vi;
  s.seed = v.ids.y;
  s.oct2 = v.ids.w;
  s.rootEN = v.rootEN;
  s.tHit = tHit;
  s.detail = m.detail;
  s.crownDetail = m.crownDetail;
  s.lodBase = lodBase;
  s.leafy = leafy;
  s.trans = TRANS * 0.30;                             // 0.15：与第 4 轮逐位同值
  s.ambient = 0.55;                                   // 第 6 轮：0.60 → 0.55（直射主导、背光冠缘更暗 → 空中林冠对比更高；均值由页面 brightness 抬回）
  s.standLum = v.misc.z;                              // 林分斑块（plantBegin 按树根 EN 算好的每实例常量）
  s.standHue = v.misc.w;
  s.isRing = isRing;
  s.aerK = aerK;                             // 俯瞰调色档权重（camH 的 smoothstep）
  s.fw = fw;                                 // 第 8 轮：远带权重（相机到树冠心距离 v.misc.y 的 smoothstep）

  var out : MarchOut;
  out.depth = clipDepth(dir * tHit);
  out.color = vec4<f32>(shadeSurface(s), 1.0);
  return out;
}

// ── 近景真网格带（第 5 轮）：相机周围 ~30 m 内的树直接画程序化树网格（真几何，叶片是实心四边形）──
// 顶点槽 0 = 网格 VB（交错 pos3 + normal3 + color3 + ao1，40 B），槽 1 = 近景实例缓冲（格式同主实例缓冲）。
struct MeshVertex {
  @location(0) pos : vec3<f32>,       // 植物空间位置（米）
  @location(8) normal : vec3<f32>,    // 植物空间法线
  @location(9) color : vec3<f32>,     // 线性反照率
  @location(10) ao : f32,             // 烘焙 AO
}

struct MeshOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) plantPos : vec3<f32>,                    // 植物空间位置（米，未乘 scale）
  @location(1) normal : vec3<f32>,                      // 世界空间法线（rot·normal；片元再转回植物空间）
  @location(2) color : vec3<f32>,                       // 线性反照率
  @location(3) ao : f32,                                // 烘焙 AO
  @location(4) @interpolate(flat) xAxis : vec3<f32>,    // 植物 → 世界旋转的三列（世界坐标）
  @location(5) @interpolate(flat) yAxis : vec3<f32>,
  @location(6) @interpolate(flat) zAxis : vec3<f32>,
  @location(7) @interpolate(flat) ids : vec4<u32>,      // x = 实例序号, y = 色调种子, z = variant, w = 地表法线八面体
  @location(8) worldRel : vec3<f32>,                    // 顶点的相机相对位置（归一化）→ 视线 / 距离
  @location(9) @interpolate(flat) rootScale : vec4<f32>,   // xy = 树根 ENU 相对坐标（米），z = scale，w = 相机到树心距离（米）
  @location(10) @interpolate(flat) standLH : vec2<f32>,    // 林分斑块：x = 明度倍率，y = 色相偏移（plantBegin 算好的每实例常量）
  @location(11) @interpolate(flat) flags : vec2<f32>,        // x = 远景环巨型替身标志（真网格恒 0），y = 俯瞰调色档权重
}

struct MeshFsOut {
  @location(0) color : vec4<f32>,     // 不写 frag_depth：深度由光栅化决定（与 G-Buffer 同一抖动投影）
}

@vertex
fn vs_mesh(v : MeshVertex, p : ForestInstance, @builtin(instance_index) inst : u32) -> MeshOut {
  let ctx = plantBegin(p, inst);
  var o : MeshOut;
  o.plantPos = v.pos;
  o.normal = ctx.rot * v.normal;
  o.color = v.color;
  o.ao = v.ao;
  o.xAxis = ctx.rot[0];
  o.yAxis = ctx.rot[1];
  o.zAxis = ctx.rot[2];
  o.ids = ctx.o.ids;
  o.worldRel = vec3<f32>(0.0);
  o.rootScale = vec4<f32>(ctx.o.rootEN, ctx.o.misc.x, ctx.o.misc.y);
  o.standLH = vec2<f32>(ctx.o.misc.z, ctx.o.misc.w);
  o.flags = ctx.o.flags;
  o.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  // 近景带以外的实例（CPU 多选的余量 / 远景环的巨型替身）与画距末段溶解 → 退化三角形（与替身端同一判据）
  if (!ctx.near || dissolveGone(inst, p.data >> 24u, ctx.o.misc.y)) { return o; }
  // 第 6 轮：实例级非均匀缩放（宽 / 高比 ±15%，由色调种子哈希决定；只作用于近景真网格 → 替身 / 远景环不受影响）：
  // 拉宽干径与冠幅的个体分布，近处不再「全部一样粗」
  let fat = 1.0 + (rnd01(pcg((p.data >> 24u) * 7919u + 13u)) - 0.5) * 0.30;
  let posW = vec3<f32>(v.pos.x * fat, v.pos.y, v.pos.z * fat);
  // 顶点位置 = 树根 + rot·(植物空间顶点·scale)，过同一个抖动投影
  let worldRel = ctx.rootRel + (ctx.rot * (posW * ctx.scale)) * (1.0 / EARTH_RADIUS);
  o.worldRel = worldRel;
  o.clip = camera.viewRotProj * vec4<f32>(worldRel, 1.0);
  return o;
}

@fragment
fn fs_mesh(in : MeshOut) -> MeshFsOut {
  let rot = mat3x3<f32>(in.xAxis, in.yAxis, in.zAxis);
  // 视线（相机 → 片元）：片元位置插值即视线上的点（相机在相机相对系原点）；转回植物空间
  let dir = normalize(in.worldRel);
  let viewDir = vec3<f32>(dot(dir, rot[0]), dot(dir, rot[1]), dot(dir, rot[2]));
  // 世界法线 → 植物空间。双面叶片（管线 cullMode none）：直射用叶片自身朝向（朝光面亮、背光面靠透光），
  // 环境光半球在 shadeSurface 里把混合法线翻向观察者（nDir）。若在这里先强行翻向观察者，逆光看树冠时
  // 全部叶片的 N·L 同时变负 → 整冠只剩透光项、一片死暗，与替身端（图集法线不翻）的亮度在 30 m 交界处断开
  let nPlant = vec3<f32>(dot(in.normal, rot[0]), dot(in.normal, rot[1]), dot(in.normal, rot[2]));
  let nLeaf = nPlant;
  let tHit = length(in.worldRel) * EARTH_RADIUS;
  // 叶簇 / 树皮纹细节权重与替身同一距离曲线的 0.8 倍（真网格自带叶形，少叠一点），30 m 交接带两侧观感接近
  let detail = 1.0 * (1.0 - smoothstep(8.0, 45.0, tHit));
  let crownDetail = 0.55 * (1.0 - smoothstep(130.0, 260.0, tHit));
  var s : Surface;
  s.pHit = in.plantPos;
  s.albedo = in.color;
  s.aoBaked = in.ao;
  s.nLeaf = nLeaf;
  s.viewDir = viewDir;
  s.rot = rot;
  s.scale = in.rootScale.z;
  s.vi = i32(in.ids.z);
  s.seed = in.ids.y;
  s.oct2 = in.ids.w;
  s.rootEN = in.rootScale.xy;
  s.tHit = tHit;
  s.detail = detail;
  s.crownDetail = crownDetail;
  s.lodBase = 0.0;
  s.leafy = in.color.g > in.color.r;                 // 叶片（绿 > 红）/ 树皮
  s.trans = 0.24;                                    // 真网格叶片更薄更通透：背光面不至于死暗
  s.ambient = 0.72;                                  // 环境光高于替身（单片实心叶面没有图集多层叶的平均提亮），30 m 交界两侧亮度才接得上；比例随替身同步调
  s.standLum = in.standLH.x;
  s.standHue = in.standLH.y;
  s.isRing = in.flags.x > 0.5;
  s.aerK = in.flags.y;
  s.fw = 0.0;                                // 真网格只在近景带内（≤ ~45 m）→ 远带权重恒 0

  var out : MeshFsOut;
  // 第 6 轮：近景真网格侧对比略降（×0.95）→ 与替身侧（图集多层叶平均 + 同一套 shadeSurface）的明度 / 饱和度接续，
  // 30 m 交接带两侧不再一边黄绿锐利、一边深暗
  out.color = vec4<f32>(shadeSurface(s) * 0.95, 1.0);
  return out;
}
`;
