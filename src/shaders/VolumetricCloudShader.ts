/**
 * VolumetricCloudShader — 体积云三段 WGSL（天气 W2 波 B）。
 *
 * 模块（各自独立编译，绑定号各自独立）：
 *  1. {@link VC_RAY_WGSL}        低分辨率时域 pass：全屏三角 → 每纹素沿视线在云层壳内 raymarch
 *      （等距步长 + IGN 整步起点抖动；光程只取壳内 [t0, t0 + maxDist]）→ 每命中样点做一次 light march
 *      （步长 30 m 起逐级 ×2、起点半步抖动）+ 双叶 HG × 多 octave 透射能量 → 与上一帧重投影历史做邻域钳制混合 →
 *      写两张 RT：rgba16float（rgb = 内散射亮度 L，a = 透射率 T）与 r16float（散射加权平均命中距离 d̄，米；无云 = 0）。
 *  2. {@link VC_COMPOSITE_WGSL} 全分辨率合成：双线性上采样 L / T / d̄，读场景深度得 sceneDist，
 *      w = 1 − smoothstep(0.97·sceneDist, 1.03·sceneDist, d̄)（d̄ = 0 → w = 0）→ 预乘 alpha 输出
 *      (L·w, (1 − T)·w)，混合 one / one-minus-src-alpha 叠在已合成场景之上（天空之后）。
 *  3. {@link VC_SHADOW_WGSL}    云影 compute（8×8 工作组）：每格从云层中部沿太阳方向 12 步积分
 *      消光 → R = 1 − exp(−τ·k)。输出语义与 CloudShader 的 bake 一致：R = 云遮挡 0..1，消费方
 *      lighting *= 1 − R·intensity。与渲染共用同一段密度 WGSL（{@link VC_DENSITY_WGSL}）。
 *
 * 坐标：一切在「锚点局部 ENU（米）」里算——x 东 / y 北 / z 天，原点 = 锚点椭球面点。世界是归一化
 * ECEF（6378137 米/单位），f32 直接做 |p|² − r² 精度不够（6.37e6² = 4e13，f32 ulp 4e6），所以相机
 * 位置 / 基向量由 CPU（f64）换算到局部系再写 UBO。壳层按平面处理（视距 ≤ 20 km 内地球曲率下垂
 * ~31 m ≪ 云层厚度）：alt(t) = camZ + dirL.z·t。
 *
 * 取舍（与任务书的出入都记在这里；2026-12-25 W2-R2 重做 raymarch / 密度 / 光照）：
 *  - 形状 SDF 阈值不是字面的 1 − coverage，而是按「base 场 3D 体素分位点」标定的分段线性映射（cover.z）：
 *    Perlin-Worley 经 remap(r, lowFbm − 1, 1, 0, 1) 后值域集中在 0.45..1（中位 0.83），字面阈值在 coverage = 0.45
 *    时已近乎满天；分位标定后 coverage 就是字面的「成云柱占比」。
 *  - R5（F1–F5，乘式密度模型）：密度 ∝ shape × P(h)。形状场**三维各向同性**采样（竖向只拉伸 1.25 倍 + 第二中频倍频；
 *    mip 0.75 盒式平滑掉 texel 级尖峰）；P(h) 是乘式高度剖面（底 smoothstep(h0, h0+bottomGrad, h)、顶收到 topEnd），
 *    云底 / 云顶是三维噪声与剖面相乘后 τ ≈ 1 的等值面（圆拱云顶 + 下垂团块），不再是对竖向棱柱做水平阈值切割。
 *    光照：多重散射 b 0.62 → 0.9 三重 + 漫射泄漏 C/(1 + τL/T)^P（厚云内随 τL 缓慢衰减）+ 单次散射前向软上限；
 *    light march 读侵蚀后密度（R6 的「单体薄纱 cellVeil」已在 R7-A 删除）。云盖相关量（光 march 的 lod 下限 deckLightLod、太阳项软上限
 *    deckLitCap、层底密度地板、结构场调制、远场截断）按云盖权重 deckW = smoothstep(deckWLo, deckWHi, coverage)（profile3.w）连续混入，不按云量开关。
 *    闪电项局部发光（W² × 云芯压暗 × 密度）。云影 compute 方区中心带太阳上投偏移（profile3.yz）。
 *  - 大尺度天气调制（主会话 R2 回读反馈：多云在远眺里整条不透明）：形状纹理按 1/7 频率再采一次当天气强度 W
 *    （水平特征 ~15–40 km），晴区把等效阈值抬最多 weatherGap·(1 − coverage)（coverage = 1 不调制）→
 *    云成带、晴区成片；没有它时低仰角视线在云层里斜穿十几公里必然撞上云，「多云」看成「阴」。
 *  - 细节侵蚀阈值随高度**增大**：任务书的式子写 (1 − h·k1)，与其文字意图「高处 / 边缘侵蚀更强」相反，按文字意图实现。
 *  - 侵蚀后的密度再 × densityGain（shapeCfg.w）饱和到 1：云芯 τ 足够 → 成团体素饱满，不是薄壳。
 *  - 步进：等距步长 ds = len / steps + 整步起点抖动（IGN + 帧号黄金比例）——旧版平方分布 + 微小抖动 ≈ 固定采样格，
 *    σ·ds 常 > 1 → 首次命中深度随采样点跳变（一亮一暗的板状噪声）；等距 + 整步抖动让各帧命中深度在 [0, ds) 连续滑动，
 *    时域平均把阶跃抹平。光程从壳层入口 t0 起只取 maxDist（9 km），末端按 (t − t0)/maxDist 渐隐。
 *  - 光照：第 0 个 octave 双叶 HG × exp(−τL)；第 n = 1..3 个 octave 各向同性 (1/4π)·b^n·exp(−a^n·τL)，a = 0.5、b = 0.9
 *    （Hillaire 2016 / Frostbite，N = 4；R5 由 b 0.62 / N = 3 改）。E(τL) 单调递减且处处连续 → 明暗过渡连续；旧版 Beer-Powder 在 τL ≈ 0.55 处翻转，
 *    相邻采样一亮一暗 = 板状伪影。light march 起点按逐像素 / 逐帧抖动半步，消除「首步落在云内/外」的成片翻转。
 *  - 环境项（R5）：mix(ambientBottom 0.7, ambientTop 1, h) × exp(−0.15·τ) × mix(ambientCore 0.5, 1, 1 − dRaw) × cell；
 *    cell = mix(1, mix(mix(VC_STRUCT_BRIGHT, VC_STRUCT_DARK, st), cbCell, tw), deckW)（R6-B 结构场 S = vcDeckStruct，槽亮 / 云团暗，按 deckW 混入）。
 *  - R9 积雨云真三维单体（tw = anvil / 0.35 门控；层云 / 积云 tw = 0 → 逐位不变）：形状密度返回 vec4(x = shape·P + 云底抬升区薄纱，
 *    y = 天气掩码，z = 结构场 S，w = 第二倍频场 base2)。P 的积雨云部分（vcHeightProfile）：云底塔基 3.9 km、柱间抬 390 m 软坡；塔顶 topHi 随 dome 在 8.27–9.10 km 起伏
 *    （半密度 7.96–8.79 km）；云砧在塔足迹之外铺成板状外流层，归零处比同 dome 的塔顶低 0.14 层厚（728 m）。光照：对流柱的 τL 缩放 towerLeak、太阳项软上限抬到 0.6
 *    （向光侧亮 / 背光侧暗由 light march 决定）、环境项柱底暗柱顶亮、塔缘逆光银边 rim；密度地板只留低云盖（云砧 / 塔顶由侵蚀噪声刻成团块）；
 *    云层之上俯视时末段渐隐提前并连带消光淡出。逐项公式见 VC_CB_* 常量注释。
 *  - 远场大气透视（近似）：散射源向 hazeColor 靠拢，aerial = (1 − exp(−t / aerialDistM)) × aerialGain；hazeColor 由 CPU 给
 *    （setLighting.hazeColor，缺省 sunIntensity × hazePerSun）。云不读 skyView LUT，这是让它融进地平线霾带的近似。
 *  - 不实现 CameraJitterAware：本 pass 写 TAA 输入，半像素抖动偏差由 TAA resolve 吸收。
 *  - 时域：纯旋转重投影（本帧像素方向投到上一帧相机基）；平移视差不补偿，靠 3×3 邻域钳制 +
 *    CPU 在平移速度大时把混合权重抬到 ≥ 0.3。
 *
 * VcParams 布局（400 B，25 × vec4<f32>，成员全 vec4 → 两种对齐规则下逐成员偏移相同）：
 * 见 struct 注释与 {@link VC_PARAMS_OFFSETS}。W6（波 D 轨 B）在末尾追加 bolt（@384）做云内闪电方位照亮。
 */

/** VcParams UBO 大小（25 × vec4<f32>；W6 由 384 追加 bolt @384 → 400）。 */
export const VC_PARAMS_UBO_BYTES = 400;

/** VcParams 成员字节偏移（CPU 写入 ↔ WGSL struct 对账的单一来源）。 */
export const VC_PARAMS_OFFSETS = {
  camPosL: 0, camRight: 16, camUp: 32, camFwd: 48, camProj: 64,
  prevRight: 80, prevUp: 96, prevFwd: 112, prevProj: 128,
  shell: 144, cover: 160, windOff: 176, shapeCfg: 192,
  profile: 208, profile2: 224, sunDirL: 240, sunColor: 256,
  ambientCol: 272, phaseCfg: 288, misc: 304, blend: 320, sizes: 336, hazeColor: 352, profile3: 368,
  bolt: 384,
} as const;

/**
 * W6（波 D 轨 B）云内闪电方位照亮常数（WGSL 同名 const 与此逐值一致，spec 对账）：
 * 权重 atten = VC_BOLT_BASE + VC_BOLT_GAIN·exp(−(dH / VC_BOLT_RADIUS_M)²)，**dH = 云内采样点到落点的水平（东 / 北）距离**（米）。
 * 为什么用水平距离（R2 真机隔离实测坑）：落点在地面（局部 ENU z ≈ 0），云体采样点最低在云底 3900 m 高度（144 页 CLOUD_BASE_M），
 * 三维距离 distance(p, bolt.xyz) 恒 ≥ ~3600 m → 旧常数下云底正上方 atten 只有 0.32+1.9·e^-3.24 ≈ 0.395、远侧 ≈ 0.32，近 / 远仅差 1.2×
 * 且整体比旧整层（1.0）暗 3 倍，「落点正上方 2.22」永远取不到。水平距离 = 云塔到雷击通道轴的距离：落点正上方整根云塔（云底到云顶）
 * 被同强度照亮，水平离开落点列按高斯衰减（与高度无关，垂直方向不再拉远）。
 *  - VC_BOLT_RADIUS_M 1600：dH = 1600 m 处高斯项 e^-1 ≈ 0.368 → atten = 0.10 + 1.55·e^-1 ≈ 0.670；2R(3200 m) 处 ≈ 0.128；≥3R(4800 m) 处 ≈ 0.100（底光）；
 *    （R2 最后定值 2600 → 1600：抬头机位下 2600 m 的亮区会铺满几乎整个云盖，缩小半径让亮区局部化到落点列 ±~1600 m 的云塔 / 云块，两侧大片回落底光）
 *  - VC_BOLT_BASE 0.10：远离落点列只留一层微弱底光（R2 定值：底光过大在 ACES / 软上限压缩下会把远侧也推到高亮，抹平近 / 远空间对比）；
 *  - VC_BOLT_GAIN 1.55（E2-R2 从 2.40 下调）：2.40 时通道列云体在 ACES 肩部被推成成片近白（真机 p99 ≈ 217），
 *    细丝再亮也显不出来 → 留出对比度余量后近 / 远 atten 比 ≈ 16.5×（1.65 / 0.1002）仍足够；通道正上方 atten = 0.10 + 1.55 = 1.65。
 * 只乘在 flash0 上（不改 gain 18 / cbFlashMul 2.1 / cap 1.8 / flashMask / dFlash）；vc.bolt.w == 0 时权重恒为 1.0（逐位等于旧式）。
 * 驱动源（R2 根因二）：boltDrive = max(vc.misc.x, directional) —— 直接 bolt.strike()（legacy 整层闪 = 0）时云仍按方位项独立发光；
 * directional == 0 时 boltDrive ≡ vc.misc.x、权重恒 1.0 → 与旧式逐位同式（整层旧行为不变）。
 */
export const VC_BOLT_RADIUS_M = 1600;
export const VC_BOLT_BASE = 0.10;
export const VC_BOLT_GAIN = 1.55;

/**
 * E2（波 F）云内放电通道（filamentary intra-cloud discharge）常数（WGSL 同名 const 与此逐值一致，spec 对账）：
 * 以落点列 (bolt.x, bolt.y) 为轴、在高度带 [mix(shell.x,shell.y,START_H), mix(shell.x,shell.y,END_H)] 内放
 * {@link VC_DISCHARGE_BRANCHES} 条锯齿分叉发光通道（主通道近竖直略斜 amp 0.25 + 5 条向不同方位张开的分叉 amp 0.6–1.0 / wgt 0.45–0.75；端点固定、骨架连续）。
 * 仅 `directional > 0`（`vc.bolt.w > 0`）时计算；静止帧零开销；`bolt.w == 0` 时逐位同旧（不进分支、不进发光式）。
 * R2（解析求交版）：R1 的「步进点 × 高斯」被 80–200 m 主步长欠采样抹成宽斑（真机脊线占比反降 2.6% → 0.08%），
 * 现改为每像素一次「光线–折线最近距离」：每条分支中心线按 {@link VC_DISCHARGE_SEGMENTS} 段折线近似，逐段解析求最近点
 * （钳 t ∈ [t0, endT]），全局取最近段 → chan = wgt·exp(−(d/CORE)²)、halo = wgt·exp(−(d/HALO)²)、tHit（命中深度）；
 * 发光并入射线积分：跨过 tHit 的那一步加 Tdis·E'·wStep（不乘 1−exp(−σds)，云隙也发光），
 * 透射 Tdis = exp(−tau·{@link VC_DISCHARGE_PIERCE})（穿云衰减：前方云仍压制但不归零，多次散射 / 次表面透出）。
 * R3（真机 R2 只剩云底亮点 → 通道全长可见）：主循环在 tau > VC_TAU_EXIT 处提前 break，深部 tHit 永远走不到 →
 * 循环结束后若 hasHit && !hitDone，用退出时累积的 tauExit 作 τ(tHit) 的上界估计（最亮估计）补一次发光，
 * 通道沿全长都亮、遮挡只经 Tdis 衰减；PIERCE 0.08（τ=10 → Tdis ≈ 0.449、τ=20 → ≈ 0.202）让上段仍可辨、比云底自然渐弱。
 * G1（波 G 锐化，检查方 F-R1：8° 机位读作宽软光带 → 要细亮锯齿细丝）：core/halo 全缩、峰值全抬、锯齿更密：
 *  - CORE 42 m（70 → 42：8°/24° 投影 FWHM ≈ 10–16 px，不再读作宽亮带）+ CORE_GAIN 10.5（6 → 10.5）：
 *    细丝峰值 E' ≈ (3.04, 3.15, 3.32) radiance（CAP 4.8 软限幅，显示域目标 240–248、绝不 ≥250）；
 *  - HALO 280 m（420 → 280）× HALO_GAIN 0.28（0.6 → 0.28）：±150–400 m 的宽光晕几乎砍光，对比来自细丝自身；
 *  - ION_GAIN 0.30（0.6 → 0.30）：flashAtten 电离晕加成减半以下（通道两侧回落云体本色）；
 *  - SEGMENTS 18（10 → 18）+ 锯齿频率 f1 5.3–6.4 → 8.4–10.3、f2 11.7–14.8 → 18.3–22.4：折线细密贴合锯齿、不读作直条带；
 *  - BRANCHES 6（4 → 6）：新增 k=4（az 3.3 / amp 0.6 / wgt 0.50）、k=5（az 6.05 / amp 0.95 / wgt 0.45）两条不同方位/摆幅分叉，
 *    8° 机位也能多看到 ≥1 条分叉；每像素段数 6 × 18 = 108 ≤ 120，仅 directional > 0 帧计算。
 *  - CORE 42 m：蓝白细丝核心（高斯），HALO 280 m：窄电离晕；CORE_GAIN 10.5 / HALO_GAIN 0.28 蓝白配色 (0.78,0.86,1.0)/(0.45,0.60,1.0)；
 *  - ION_GAIN 0.30（G1 从 0.6 下调）：电离晕加成到 flashAtten 的幅度——通道两侧回落到云体本色（不再铺宽亮带）；
 *  - CAP 4.8（G1 从 3.6 上调）：放电通道发光软限幅（亮而不纯白；峰值 E' = d0/(1+d0/4.8)，d0.b = 10.78 → ≈ 3.32）；
 *  - SEGMENTS 18（G1 从 10 上调）：每条分支折线段数（6 × 18 = 108 段最近点 / 像素，仅 directional > 0 帧）；
 *  - PIERCE 0.08（R3 定值，建议区间 0.07–0.10）：穿云衰减系数（τ=10 → e^−0.8 ≈ 0.449；τ=20 → e^−1.6 ≈ 0.202）；
 *  - AMP_M 1300：分叉水平摆幅上限（主通道 amp 0.25 → ≤325 m，分叉 amp 0.6–1.0 → ≤1300 m）。
 */
export const VC_DISCHARGE_BRANCHES = 6;
export const VC_DISCHARGE_START_H = 0.04;
export const VC_DISCHARGE_END_H = 0.85;
export const VC_DISCHARGE_AMP_M = 1300;
export const VC_DISCHARGE_CORE_RADIUS_M = 42;
export const VC_DISCHARGE_HALO_RADIUS_M = 280;
export const VC_DISCHARGE_CORE_GAIN = 10.5;
export const VC_DISCHARGE_HALO_GAIN = 0.28;
export const VC_DISCHARGE_ION_GAIN = 0.30;
export const VC_DISCHARGE_CAP = 4.8;
export const VC_DISCHARGE_SEGMENTS = 18;
export const VC_DISCHARGE_PIERCE = 0.08;

const VC_PARAMS_STRUCT_WGSL = /* wgsl */`
struct VcParams {
  camPosL    : vec4<f32>,   // @0   xyz = 相机在锚点局部 ENU 的位置（米；x 东 / y 北 / z 天）
  camRight   : vec4<f32>,   // @16  相机右基（局部 ENU）
  camUp      : vec4<f32>,   // @32  相机上基
  camFwd     : vec4<f32>,   // @48  相机前基
  camProj    : vec4<f32>,   // @64  x = tanHalfFovX, y = tanHalfFovY, z = proj[10]（A）, w = proj[14]（B）
  prevRight  : vec4<f32>,   // @80  上一帧相机基（纯旋转重投影）
  prevUp     : vec4<f32>,   // @96
  prevFwd    : vec4<f32>,   // @112
  prevProj   : vec4<f32>,   // @128 x = 上帧 tanHalfFovX, y = 上帧 tanHalfFovY
  shell      : vec4<f32>,   // @144 x = 云底（米）, y = 云顶（米）, z = maxDist（米）, w = densityScale（1/米）
  cover      : vec4<f32>,   // @160 x = coverage, y = cloudDarkness, z = 形状阈值（CPU 标定）, w = 细节侵蚀强度
  windOff    : vec4<f32>,   // @176 xy = 形状噪声风漂移（东 / 北，米）, zw = 细节噪声风漂移（东 / 北，米）
  shapeCfg   : vec4<f32>,   // @192 x = 1/形状周期（1/米）, y = 1/细节周期, z = 细节竖向漂移（米）, w = 密度增益
  profile    : vec4<f32>,   // @208 x = 云底坡 bottomGrad, y = topStart, z = topWeight, w = anvil
  profile2   : vec4<f32>,   // @224 x = topEnd, y = 侵蚀随高度增益, z = 形状竖向拉伸, w = 光照步长基值（米）
  sunDirL    : vec4<f32>,   // @240 xyz = 指向太阳（局部 ENU）
  sunColor   : vec4<f32>,   // @256 rgb = 太阳直散射辐射（已含校准）
  ambientCol : vec4<f32>,   // @272 rgb = 天光环境辐射（已含校准）, w = 形状 / 天气纹理的采样 mip 层级（shapeLod）
  phaseCfg   : vec4<f32>,   // @288 x = HG g1, y = HG g2, z = 双叶混合权重, w = 光照步长增长比
  misc       : vec4<f32>,   // @304 x = 闪电 0..1, y = 帧序号, z = 主步数, w = 光照步数
  blend      : vec4<f32>,   // @320 x = 历史混合权重 alpha, y = 历史有效（1/0）, z = 云影覆盖边长（米）, w = 云影消光系数
  sizes      : vec4<f32>,   // @336 xy = 低分辨率 RT 尺寸, zw = 全分辨率尺寸
  hazeColor  : vec4<f32>,   // @352 rgb = 远场大气透视的目标色（setLighting.hazeColor，天气雾色；缺省 sunIntensity × hazePerSun）
  profile3   : vec4<f32>,   // @368 x = bottomLift（云底随天气强度的抬升，占层厚比例）, yz = 云影方区中心的东 / 北偏移（米）, w = deckW 云盖权重（CPU：smoothstep(deckWLo, deckWHi, coverage)）
  bolt       : vec4<f32>,   // @384 W6 云内闪电方位照亮：xyz = 闪电落点（锚点局部 ENU 米，与 camPosL 同锚点同帧）, w = 方位强度 0..1（0 = 关闭，权重恒 1.0）
}

@group(0) @binding(0) var<uniform> vc : VcParams;
`;

/**
 * 公共绑定（ray pass 与云影 compute 共用同一份绑定号与 BGL）。
 * 注意 binding 0 的 `var<uniform> vc : VcParams;` 写在上面 VC_PARAMS_STRUCT_WGSL 的末尾（与 struct 同一个模板字面量）：
 * 仓库的全仓 `var<uniform>` 布局通扫器（tests/shaders/uniformLayoutSweep.spec.ts / wgslUniformLayout.ts）会把**每个含
 * `var<uniform>` 的模板字面量**单独静态求值，并要求同一模板里能解析出被绑定的 struct——若把 uniform 声明留在片段模板里、
 * struct 靠导出模块的 `${}` 拼进来，通扫器会对片段模板报「VcParams 不是 struct」。所以 struct 与 uniform 声明同模板，
 * 片段模板（本常量、VC_COMPOSITE_FS_WGSL、VC_RAY_FS_WGSL…）里只出现 texture / sampler 绑定。
 */
const VC_BINDINGS_WGSL = /* wgsl */`@group(0) @binding(1) var vcShape : texture_3d<f32>;
@group(0) @binding(2) var vcDetail : texture_3d<f32>;
@group(0) @binding(3) var vcNoiseSamp : sampler;
`;

/** 全屏三角形顶点（位置即 NDC，y 向上；无深度附件，z = 1）。 */
const VC_FULLSCREEN_VS_WGSL = /* wgsl */`
struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) ndc : vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var out: VSOut;
  out.pos = vec4<f32>(positions[vid], 1.0, 1.0);
  out.ndc = positions[vid];
  return out;
}
`;

/**
 * 密度段（渲染 ray pass 与云影 compute 共用同一份文本——不许写两份）。
 * 依赖 VC_BINDINGS_WGSL 声明的 vc / vcShape / vcDetail / vcNoiseSamp。
 */
const VC_DENSITY_WGSL = /* wgsl */`
const VC_PI: f32 = 3.14159265358979;
// wispy → billowy 的翻转高度增益（= VolumetricClouds.ts 的 VC_CALIBRATION.billowGain）。
const VC_BILLOW_GAIN: f32 = 2.5;
// 大尺度天气调制（云带 / 晴区，~15–40 km；= VC_CALIBRATION.weatherFreq / weatherLo / weatherHi / weatherGap）：
// 形状纹理按 1/7 频率再采一次当「天气强度」W；晴区（W = 0）把阈值最多抬 weatherGap × (1 − coverage)。
const VC_WEATHER_FREQ: f32 = 0.142857;
const VC_WEATHER_LO: f32 = 0.8;
const VC_WEATHER_HI: f32 = 0.9;
const VC_WEATHER_GAP: f32 = 0.22;
// 云盖结构场（R6-B；= VC_CALIBRATION.deckStructFreq / deckStructLo / deckStructHi）：形状纹理再按 ×deckStructFreq
// （周期 ~27 km、团块 ~5–10 km，错位切片 0.71）采一次 → 与云量无关、始终起伏的大尺度结构 S ∈ 0..1。
const VC_STRUCT_FREQ: f32 = 1.1;
const VC_STRUCT_LO: f32 = 0.70;
const VC_STRUCT_HI: f32 = 0.95;
// 结构场 S 对云盖的三路调制（S = 0 槽 / 间隙：亮、侵蚀深、透光多；S = 1 致密云团：暗、侵蚀浅、挡光）：
const VC_STRUCT_BRIGHT: f32 = 2.2;       // 环境项 ×（S = 0）
const VC_STRUCT_DARK: f32 = 0.03;        // 环境项 ×（S = 1）
const VC_STRUCT_ERODE_GAP: f32 = 1.6;    // 侵蚀量 ×（S = 0）
const VC_STRUCT_ERODE_CORE: f32 = 0.55;  // 侵蚀量 ×（S = 1）
const VC_STRUCT_EXT_GAP: f32 = 0.07;     // 光 march τL 缩放（S = 0：槽里漫射光透进来 → 受光团块亮）
const VC_STRUCT_EXT_CORE: f32 = 1.3;     // 光 march τL 缩放（S = 1：云柱 / 云芯挡光 → 暗）
const VC_STRUCT_GAMMA: f32 = 0.45;       // 结构场 γ：st = S^γ（= VC_CALIBRATION.deckStructGamma；< 1 → 中段更暗，亮槽更集中）
// 云盖不透明（R6-A）：底部密度地板（P(h) 在层底至少 VC_DECK_BASE，bottomGrad 内升到 1）+ 侵蚀后密度下限 VC_DECK_FLOOR。
const VC_DECK_BASE: f32 = 0.55;
const VC_DECK_FLOOR: f32 = 0.5;
// 积雨云柱间低云盖：非对流柱区域（强天气掩码 w → 0）顶部压低 VC_TOWER_DROP·(anvil / 0.35)（占层厚比例，雷暴 → endEff 0.40 ≈ 5.98 km）；
// 对流柱（w → 1）不压，塔顶由 tw 门控的 towerFall（topHi）给出。tw = 0 时 drop = 0 → 逐位不变。
const VC_TOWER_DROP: f32 = 0.60;
// 云盖色调（中性偏冷灰；= VC_CALIBRATION.deckTone）与远场雾色混合权重缩放（= VC_CALIBRATION.deckAerialScale）。
const VC_DECK_TONE = vec3<f32>(0.93, 0.98, 1.07);
const VC_DECK_AERIAL_SCALE: f32 = 0.45;
// 形状第二倍频（R5；= VC_CALIBRATION.shapeOct2Freq / shapeOct2Amp / shapeOct2Mid）：base += amp·(base2 − mid)，
// base2 = 同一张形状纹理按 ×freq 的频率、错位切片再采一次 → 中频团块叠在大倍频边界上（菜花状），云芯不变。
const VC_SHAPE_OCT2_FREQ: f32 = 3.0;
const VC_SHAPE_OCT2_AMP: f32 = 0.5;
const VC_SHAPE_OCT2_MID: f32 = 0.84;
const VC_SHAPE_OCT2_OFF = vec3<f32>(0.37, 0.71, 0.19);
// 距离 LOD（= VC_CALIBRATION.lodStartM / lodFullM / lodErode）：lod = smoothstep(start, full, t)；
// 细节侵蚀量 ×(1 − lodErode·lod)：远处只剩低频形状 → 平滑成团，不再被侵蚀切成亚像素碎片。
const VC_LOD_START_M: f32 = 18000.0;
const VC_LOD_FULL_M: f32 = 45000.0;
const VC_LOD_ERODE: f32 = 0.9;
// 积雨云塔（R7-B / R9；= VC_CALIBRATION.towerLo / towerHi / towerLeak / cbTowerErode）：对流柱掩码 towerM = smoothstep(towerLo, towerHi, S)。
const VC_TOWER_LO: f32 = 0.42;
const VC_TOWER_HI: f32 = 0.80;
// R9 积雨云真三维单体（全部 tw = anvil / 0.35 门控，层云 / 积云 tw = 0 时逐项不生效 → 逐位不变）：
//  · 云底（vcHeightProfile）：对流柱核心 h0 = 0（3.9 km 起），柱间 / 柱缘抬起 cbBaseLift·(1 − towerM)（占层厚比例，0.075 ≈ 390 m），
//    软坡厚 cbBaseGrad（0.06 ≈ 312 m）→ 仰视是向下垂落的圆拱云底（塔基比柱间低 ~390 m），不再是水平切板。
//  · 塔顶：topHi = mix(cbTopLo 0.84, cbTopHi 1.0, dome)，dome = smoothstep(cbDomeLo 0.30, cbDomeHi 0.70, base2)（形状第二倍频场，1–4 km 团块）；
//    towerFall = 1 − smoothstep(topHi − cbTopSoft 0.12, topHi, h)。按字面常量折算（层厚 5200 m、云底 3900 m）：归零处 topHi = 8.27–9.10 km，
//    密度自 topHi − 0.12（7.64–8.48 km）起落、半密度在 topHi − 0.06（7.96–8.79 km）→ 俯视有随 dome 高低错落的圆拱凸起（塔顶在壳顶之下收到 0，不被切平）。
//  · 云砧：anvM = smoothstep(anvilLo 0.25, anvilHi 0.55, S)（足迹比塔宽），anvBand 在 [anvilBot 0.58 → anvilTop 0.68] 起坡、
//    [topHi − cbAnvilTopDrop 0.32 → + cbAnvilTopSoft 0.18 = topHi − 0.14] 收顶 → 砧顶归零处 7.54–8.37 km，比同 dome 的塔顶归零处低 0.14 层厚 = 728 m（塔顶从砧面探出）；
//    砧下低云盖抬到砧底（lidEnd → ANVIL_BOT）→ 砧与盖之间无空隙，俯视透过砧面的侵蚀缺口看到的是下层云顶而不是背景。
const VC_CB_BASE_LIFT: f32 = 0.075;
const VC_CB_BASE_GRAD: f32 = 0.06;
// 抬升区下方的稀薄碎云层（scud veil，vcShapeSdf 里作加性密度下限 cbVeil·tw·(1 − rampCb)）：与形状噪声无关地保持 σ ≈ 0.0849 × 0.015 /m
// → 掠射视线在抬升区下方穿数 km 后光学厚度 > 9（云盖铺到地平线、不漏背景色，远眺 rowT = 0）；陡视线只穿过 ~390 m（τ ≈ 0.5，与柱间盖同色）。
const VC_CB_VEIL: f32 = 0.012;
const VC_CB_TOP_SOFT: f32 = 0.12;
const VC_CB_TOP_LO: f32 = 0.84;
const VC_CB_TOP_HI: f32 = 1.0;
const VC_CB_DOME_LO: f32 = 0.30;
const VC_CB_DOME_HI: f32 = 0.70;
const VC_ANVIL_LO: f32 = 0.25;
const VC_ANVIL_HI: f32 = 0.55;
const VC_ANVIL_BOT: f32 = 0.58;
const VC_ANVIL_TOP: f32 = 0.68;
const VC_ANVIL_TOP_DROP: f32 = 0.32;
const VC_CB_ANVIL_TOP_SOFT: f32 = 0.18;
// 云顶上方俯视（camZ 从壳顶下 300 m 到壳顶上 100 m 连续过渡 → above）：末段渐隐起点提前到 cbFadeTop 0.55（俯视远景平滑融进霾色，无 9 km 截断弧）；
// 消光只在 fade < cbEndFadeLo 0.35 时跟着淡出（smoothstep(0, cbEndFadeLo, fade)）→ 远处云盖仍是一整片霾色（只透出霾 / 天光，不提前透出深色地面）。
// 相机在云层之下（above = 0）时 fade ≡ 原式 0.86 起点、endFade ≡ 1 → 与 R6/R7 相同（掠射云盖不透明）。tw = 0 → 两处均逐位不变。
const VC_CB_FADE_TOP: f32 = 0.55;
const VC_CB_END_FADE_LO: f32 = 0.35;
//  · 柱内光照（vcRaymarch）：太阳漫射光的 τL 缩放 VC_TOWER_LEAK 0.6（光 march 6 步共 1.89 km：受光边缘 τL ≲ 1 → 亮，云芯 τL ≳ 20 → 暗；
//    向阳侧塔缘到云芯是 τL 1 → 20 的宽渐变，背阳侧整面被挡 → 「向光侧亮、背光侧暗」由真实 light march 决定）。
const VC_TOWER_LEAK: f32 = 0.6;
//  · 柱内侵蚀 × cbTowerErode 0.7（比柱间浅 → 塔更致密）；密度地板只保留在低云盖 / 云底（h < cbFloorTopLo 0.36 → cbFloorTopHi 0.50 撤掉）
//    → 云砧 / 塔顶由侵蚀噪声刻成团块状（俯视有起伏），低云盖仍不透明。tw = 0 → floorW ≡ 1 逐位不变。
const VC_CB_TOWER_ERODE: f32 = 0.7;
const VC_CB_FLOOR_TOP_LO: f32 = 0.36;
const VC_CB_FLOOR_TOP_HI: f32 = 0.50;
//  · 太阳项软上限 capEff = mix(deckLitCap 0.12, cbTopCap 0.6, tower·towerM)：柱间盖仍 0.12；对流柱里不分高度抬到 0.6
//    → 受光面实打实地亮（litRaw 0.6 → lit 0.3），不被软上限压平（R9 调参时柱底 / 柱顶两个上限都收敛到 0.6 → 合并为一个常数）。
//  · 环境项 cell：柱间盖 cbLidAmb 2.4（层底）→ cbLidTop 0.5（h ≥ cbLidH 0.30）；对流柱 cbTowerAmb 0.03（柱底暗，≈ 层云暗团）→ cbTopAmb 1.0（柱顶 / 砧顶，
//    topF = smoothstep(cbTopLitLo 0.60, cbTopLitHi 0.95, h)）→ 俯视时云的明暗主要由太阳项（light march）决定，呈现受光坡亮、背光坡暗的起伏。
const VC_CB_TOP_CAP: f32 = 0.6;
const VC_CB_LID_AMB: f32 = 2.4;
const VC_CB_LID_TOP: f32 = 0.5;
const VC_CB_LID_H: f32 = 0.30;
const VC_CB_TOWER_AMB: f32 = 0.03;
const VC_CB_TOP_AMB: f32 = 1.0;
const VC_CB_TOP_LIT_LO: f32 = 0.60;
const VC_CB_TOP_LIT_HI: f32 = 0.95;
//  · 逆光银边（朝太阳仰视）：rim = sunColor × cbRimGain 1.6 × max(cosT, 0)^cbRimPow 3 × 4·towerM·(1 − towerM) × e^(−τLraw·cbRimK 0.012) × sunSide。
//    sunSide ∈ 0..1：沿太阳射线往前 cbRimProbeM 600 m 再采一次结构场，clamp((S − S_ahead) / cbRimSide 0.25, 0, 1) → 只亮在向阳一侧塔缘（再往前就出塔足迹）；
//    再乘 e^(−τLraw·k)（未缩放的朝阳光学厚度）；宽度 = 塔缘过渡带（数百米），柔和渐变不是硬描边。R9 仅在这里多采 1 次纹理（tw > 0 且样点在塔缘带内）。
const VC_CB_RIM_GAIN: f32 = 1.6;
const VC_CB_RIM_POW: f32 = 3.0;
const VC_CB_RIM_K: f32 = 0.012;
const VC_CB_RIM_PROBE_M: f32 = 600.0;
const VC_CB_RIM_SIDE: f32 = 0.25;
// 闪电项软上限（R7-C；= VC_CALIBRATION.flashCap）：flash → flash / (1 + flash / cap)——亮隙不饱和成纯白，保留暗团层次与蓝白渐变。
const VC_FLASH_CAP: f32 = 1.8;
// R9b 积雨云闪电内照亮补偿（= VC_CALIBRATION.cbFlashMul）：R9 的云底软坡（rampCb 0 → 1，0.06 × 5200 m = 312 m）、抬升区薄纱（veil 0.012）与塔 / 砧顶去密度地板（floorW）
// 让云底前几个 τ 的发射体素密度 d 从 R7 的 0.35–0.55 降到 0.015（薄纱）～0.3（塔基软坡 0.05–0.3）；flash0 ∝ d、发射 ∝ σ·d·flash(d)（软上限前低 d 时 ∝ d²）
// → 雷暴闪电照云只剩 R7 的一半。tw > 0 时 flash0 × cbFlashMul 补偿（flashCap 1.8 仍压住过曝 → 不削波）；tw = 0 时 ×1.0 → 逐位不变。
const VC_CB_FLASH_MUL: f32 = 2.1;
// 发射密度下限（R9b）：dFlash = mix(d, max(d, cbFlashSkel·clamp(sdf / cbFlashSdf, 0, 1)), tw) —— 抬升区薄纱（sdf = veil 0.012）与塔基软坡里 d 只有 0.015～0.3，
// 但它们照样吸收视线（薄纱 τ ≈ 0.5–0.9 吃掉四成 T 却不发光）→ 给云体骨架密度下限 0.3（按 sdf 渐入，云缘仍连续收 0）：薄纱 / 软坡与云体按同一体密度发光。
const VC_CB_FLASH_SKEL: f32 = 0.3;
const VC_CB_FLASH_SDF: f32 = 0.012;

fn vcRemap(v: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
  return c + (v - a) / max(b - a, 1e-4) * (d - c);
}

/** 归一化高度 h = (alt − 云底) / (云顶 − 云底)，钳 0..1。 */
fn vcHeightAt(altM: f32) -> f32 {
  return clamp((altM - vc.shell.x) / max(vc.shell.y - vc.shell.x, 1.0), 0.0, 1.0);
}

/**
 * 大尺度天气强度 W ∈ 0..1：同一张形状纹理在水平方向按 1/VC_WEATHER_FREQ 的频率（特征放大 7 倍 ≈ 15–40 km）
 * 再采一次，取同一个 base 场过 smoothstep(lo, hi)。只随水平位置变化（竖向取常数切片）、随风漂移。
 * 没有它时云在水平方向处处均匀散布：低仰角视线在云层里斜穿十几公里必然撞上云 →「多云」在远眺里看成「阴」。
 * 切片偏移 (0.4, 0.3) 是按 144 页机位挑的：锚点落在云带里（仰视有云），正北 17–25 km 是一条晴区带
 * （远眺里近处成片云 → 中距离蓝天 → 远处再是云），见 VC_CALIBRATION.weatherGap 注释。
 */
fn vcWeatherBase(px: f32, py: f32) -> f32 {
  let uvw = vec3<f32>((px - vc.windOff.x) * vc.shapeCfg.x, (py - vc.windOff.y) * vc.shapeCfg.x, 0.37)
    * VC_WEATHER_FREQ + vec3<f32>(0.4, 0.3, 0.0);
  let sw = textureSampleLevel(vcShape, vcNoiseSamp, uvw, vc.ambientCol.w);
  let lowFbmW = sw.g * 0.625 + sw.b * 0.25 + sw.a * 0.125;
  return clamp(vcRemap(sw.r, lowFbmW - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);
}

/**
 * 云盖结构场 S ∈ 0..1（R6-B）：形状纹理按 deckStructFreq 1.1（× 形状频率 → 周期 = shapePeriodM / freq ≈ 10.9 km，团块 2–6 km）
 * 另一竖向切片（0.71）、错位偏移再采一次，取 base 场过 smoothstep(deckStructLo, deckStructHi)。只随水平位置变、随风漂移。
 * 不依赖云量：coverage = 1 的雨 / 雷暴也始终起伏 → 环境项、侵蚀深度、光 march 消光三路同向调制出「受光团块亮、槽与云芯暗」。
 */
fn vcDeckStruct(px: f32, py: f32) -> f32 {
  let uvw = vec3<f32>((px - vc.windOff.x) * vc.shapeCfg.x, (py - vc.windOff.y) * vc.shapeCfg.x, 0.71)
    * VC_STRUCT_FREQ + vec3<f32>(0.23, 0.61, 0.0);
  let ss = textureSampleLevel(vcShape, vcNoiseSamp, uvw, vc.ambientCol.w);
  let lowS = ss.g * 0.625 + ss.b * 0.25 + ss.a * 0.125;
  let b = clamp(vcRemap(ss.r, lowS - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);
  return smoothstep(VC_STRUCT_LO, VC_STRUCT_HI, b);
}

/**
 * 高度剖面 P(h) ∈ [0, 1]（乘式密度，R5 / R9）：cloud base / top 都靠密度渐起渐落，而不是对噪声做水平切割。
 * 非积雨云（tw = 0，逐位等于 R6/R7 原式）：
 *   底部 bottom = mix(ramp, mix(VC_DECK_BASE, 1, ramp), deckW)；顶部 deckP = mix(1 − smoothstep(startEff, endEff, h), 1, topWeight)。
 * 积雨云（tw → 1，mix(bottomDeck, rampCb, tw) 连续过渡）：
 *   底部 rampCb = smoothstep(liftCb, liftCb + CB_BASE_GRAD, h)，liftCb = CB_BASE_LIFT·(1 − towerM) → 塔基 3.9 km、柱间抬高 ~390 m、软坡 ~312 m 圆拱；
 *   柱体 towerFall = 1 − smoothstep(topHi − CB_TOP_SOFT, topHi, h)，topHi = mix(CB_TOP_LO, CB_TOP_HI, dome) 随第二倍频场 dome 起伏 → 塔顶圆拱且高低错落；
 *   柱间盖 deckP（顶部压低到 endEff ≈ 0.40 → 5.98 km；砧下抬到砧底）；
 *   云砧 anvM·anvBand 在塔足迹之外的 [ANVIL_BOT → ANVIL_TOP 起坡, topHi − ANVIL_TOP_DROP → + CB_ANVIL_TOP_SOFT 收顶] 高度带里外扩成板状外流层。
 *   cbP = max(mix(deckCb, towerFall, towerM), anvM·anvBand)；P = bottom·mix(deckP, cbP, tw)。
 */
fn vcHeightProfile(h: f32, w: f32, sS: f32, o2: f32) -> f32 {
  let h0 = clamp(vc.profile3.x, 0.0, 0.9) * (1.0 - w);
  let deckW = clamp(vc.profile3.w, 0.0, 1.0);
  let ramp = smoothstep(h0, h0 + max(vc.profile.x, 1e-3), h);
  // 云盖（R6-A，按 deckW 连续混入）：层底密度因子 = mix(ramp, mix(VC_DECK_BASE, 1, ramp), deckW) —— deckW = 1 时层底就是 VC_DECK_BASE
  //（不再从 0 渐起）→ 掠射视线不会整段落在密度坡里穿过去；零散云（deckW = 0）仍是原来的 smoothstep 底坡。
  let bottomDeck = mix(ramp, mix(VC_DECK_BASE, 1.0, ramp), deckW);
  // 积雨云强度 tw = anvil / 0.35（0 = 非积雨云；tw = 0 时下面所有 mix(…, tw) 逐位还原 R7 原式）。
  let tw = clamp(vc.profile.w / 0.35, 0.0, 1.0);
  let startEff = vc.profile.y * (1.0 - 0.55 * tw * (1.0 - w));
  let drop = VC_TOWER_DROP * tw * (1.0 - w);
  let endEff = max(vc.profile2.x - drop, startEff + 0.10);
  let fall = 1.0 - smoothstep(startEff, endEff, h);
  let deckP = mix(fall, 1.0, clamp(vc.profile.z, 0.0, 1.0));
  let towerM = smoothstep(VC_TOWER_LO, VC_TOWER_HI, sS);
  // 底部：积雨云软坡（塔基 0、柱间抬 CB_BASE_LIFT）；tw = 0 → bottomDeck 逐位不变。
  let liftCb = VC_CB_BASE_LIFT * (1.0 - towerM);
  let rampCb = smoothstep(liftCb, liftCb + VC_CB_BASE_GRAD, h);
  let bottom = mix(bottomDeck, rampCb, tw);
  // 塔顶：dome = smoothstep(CB_DOME_LO, CB_DOME_HI, o2)；topHi = mix(CB_TOP_LO, CB_TOP_HI, dome)。
  let dome = smoothstep(VC_CB_DOME_LO, VC_CB_DOME_HI, o2);
  let topHi = mix(VC_CB_TOP_LO, VC_CB_TOP_HI, dome);
  let towerFall = 1.0 - smoothstep(topHi - VC_CB_TOP_SOFT, topHi, h);
  // 云砧：anvM = smoothstep(ANVIL_LO, ANVIL_HI, sS)（比塔宽）；anvBand = 起坡 × 收顶。
  let anvM = smoothstep(VC_ANVIL_LO, VC_ANVIL_HI, sS);
  let anvBand = smoothstep(VC_ANVIL_BOT, VC_ANVIL_TOP, h) * (1.0 - smoothstep(topHi - VC_ANVIL_TOP_DROP, topHi - VC_ANVIL_TOP_DROP + VC_CB_ANVIL_TOP_SOFT, h));
  // 砧下的低云盖抬到砧底（lidEnd：endEff → ANVIL_BOT，随 anvM 混入）→ 砧与盖之间不留空隙：俯视透过砧面上的侵蚀缺口看到的是下层云顶，不是背景。
  let lidEnd = mix(endEff, max(endEff, VC_ANVIL_BOT), tw * anvM);
  let deckCb = mix(deckP, 1.0 - smoothstep(startEff, lidEnd, h), anvM);
  let cbP = max(mix(deckCb, towerFall, towerM), anvM * anvBand);
  return bottom * mix(deckP, cbP, tw);
}

/**
 * 形状密度（低频，不含细节侵蚀；主步进、light march 与云影共用）。p = 锚点局部 ENU 米坐标。
 * 返回 x = shape × P(h) ∈ [0, 1]，y = 天气底场 baseW（本样点用不到天气调制时 = 0，调用方不要拿它当 W），
 * z = 云盖结构场 S（deckW → 0 不采，回 0），w = 形状第二倍频场 base2（R9 积雨云塔顶起伏 dome）。
 * 三维各向同性采样（竖向坐标 z / shapeVerticalStretch，profile2.z ≈ 1.25 → 竖向特征只比水平大 ~1.25 倍）：
 * 形状场是三维团块（不再是竖向几乎不变的竖直棱柱 → 云顶云底不再被水平切平）。
 * base = remap(R, lowFbm − 1, 1, 0, 1)（Perlin-Worley）；shape = saturate((base − thrEff)/(1 − thrEff))；
 * thrEff = thr + weatherGap·(1 − coverage)·(1 − W)（晴区抬高）− anvil·0.12·smoothstep(0.6, 1, h)（云砧：顶部阈值放宽
 * → 云在顶部横向铺得更开；不缩放水平坐标——按高度缩放坐标会把整片云场沿径向剪切成条纹）。
 */
fn vcShapeSdf(p: vec3<f32>, h: f32) -> vec4<f32> {
  if (p.z < vc.shell.x || p.z > vc.shell.y) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
  let anvil = clamp(vc.profile.w, 0.0, 0.9);
  let uv = vec3<f32>(
    (p.x - vc.windOff.x) * vc.shapeCfg.x,
    (p.y - vc.windOff.y) * vc.shapeCfg.x,
    p.z * vc.shapeCfg.x / max(vc.profile2.z, 0.25)
  );
  let s = textureSampleLevel(vcShape, vcNoiseSamp, uv, vc.ambientCol.w);
  let lowFbm = s.g * 0.625 + s.b * 0.25 + s.a * 0.125;
  // 中频第二倍频（R5）：同一张形状纹理再采一次（频率 × VC_SHAPE_OCT2_FREQ，错位切片）→ ~0.5–1 km 的圆拱团块叠在大团块上
  //（菜花状云顶 / 云底）；只在大倍频的边界附近有效（base 饱和到 1 的云芯不受影响）。
  let s2 = textureSampleLevel(vcShape, vcNoiseSamp, uv * VC_SHAPE_OCT2_FREQ + VC_SHAPE_OCT2_OFF, vc.ambientCol.w);
  let lowFbm2 = s2.g * 0.625 + s2.b * 0.25 + s2.a * 0.125;
  let base2 = clamp(vcRemap(s2.r, lowFbm2 - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);
  let base = clamp(vcRemap(s.r, lowFbm - 1.0, 1.0, 0.0, 1.0) + VC_SHAPE_OCT2_AMP * (base2 - VC_SHAPE_OCT2_MID), 0.0, 1.0);
  let gap = VC_WEATHER_GAP * (1.0 - clamp(vc.cover.x, 0.0, 1.0));
  let lift = clamp(vc.profile3.x, 0.0, 0.9);
  // 第二返回值 w（云带 / 晴区掩码）：零散云 = 天气底场 W，云盖 = 结构场 S（vcDeckStruct，R6-B），按 deckW（profile3.w，R7-A）连续混合；
  // 第三返回值 = 结构场 S（deckW → 0 不采，回 0）。天气底场只在云盖未满权重时才需要（云盖满权重时 w ≡ 结构场）。按需采样。
  let deckW = vc.profile3.w;
  var bw = 0.0;
  var sS = 0.0;
  if (deckW < 0.999 && (gap > 1e-4 || lift > 1e-4 || vc.misc.x > 1e-3)) { bw = vcWeatherBase(p.x, p.y); }
  if (deckW > 1e-3) { sS = vcDeckStruct(p.x, p.y); }
  let w = mix(smoothstep(VC_WEATHER_LO, VC_WEATHER_HI, bw), smoothstep(VC_WEATHER_LO, VC_WEATHER_HI, sS), deckW);
  var thrEff = vc.cover.z - anvil * 0.12 * smoothstep(0.6, 1.0, h);
  if (gap > 1e-4) { thrEff = thrEff + gap * (1.0 - w); }
  thrEff = clamp(thrEff, 0.0, 0.999);
  let shape = clamp((base - thrEff) / max(1.0 - thrEff, 1e-3), 0.0, 1.0);
  // R9 云底抬升区下方的稀薄碎云层（scud veil，加性密度下限 cbVeil·tw·(1 − rampCb)）：抬升区（h < liftCb 附近）里与形状噪声无关地保持 σ ≈ 0.0849·0.015/m
  // → 掠射视线穿数 km 后光学厚度 > 9（云盖铺到地平线、不漏背景色）；陡视线只穿过 ~390 m（τ ≈ 0.5，与柱间盖同色）→ 云底圆拱轮廓不受影响。tw = 0 时加数恒为 0 → x + 0 ≡ x。
  let rampVeil = smoothstep(VC_CB_BASE_LIFT * (1.0 - smoothstep(VC_TOWER_LO, VC_TOWER_HI, sS)), VC_CB_BASE_LIFT * (1.0 - smoothstep(VC_TOWER_LO, VC_TOWER_HI, sS)) + VC_CB_BASE_GRAD, h);
  let veilAdd = VC_CB_VEIL * clamp(vc.profile.w / 0.35, 0.0, 1.0) * (1.0 - rampVeil);
  // 第四返回值 o2 = 形状第二倍频场 base2（R9 积雨云塔顶 dome 的起伏场；其余云型不读）。
  return vec4<f32>(shape * vcHeightProfile(h, w, sS, base2) + veilAdd, w, sS, base2);
}

/**
 * 细节侵蚀后的最终密度 0..1（sdf 已 ≤ 0 直接 0，不再采细节噪声）。
 * lod ∈ 0..1（0 = 近处全细节，1 = 远处关掉侵蚀）：侵蚀量 ×(1 − VC_LOD_ERODE·lod)。
 * 软过渡：先按 (sdf − erosion)/(1 − erosion) × 密度增益饱和，再过一个 smoothstep —— 云缘密度从 0 开始以零斜率
 * 渐起（C1 连续），不再是硬切出的折面 / 尖角；云芯仍饱和到 1（成团体素饱满）。
 */
fn vcDensity(p: vec3<f32>, h: f32, sdf: f32, lod: f32, deckS: f32) -> f32 {
  if (sdf <= 0.0) { return 0.0; }
  var erosion = 0.0;
  let deckW = clamp(vc.profile3.w, 0.0, 1.0);
  // 云盖（R6-B，按 deckW 连续混入）：侵蚀深度由结构场 deckS 调制（槽里更深 → 团块边缘多孔透光；致密云团侵蚀浅）
  // R9：积雨云对流柱里（towerHit = towerM·tw，tw = anvil / 0.35）侵蚀更浅（VC_CB_TOWER_ERODE）→ 塔体比柱间更致密；
  // 密度地板 floorW 只保留在低云盖 / 云底（h < VC_CB_FLOOR_TOP_LO → HI 撤掉）→ 云砧 / 塔顶由侵蚀噪声刻成团块状。tw = 0 时两个 mix 逐位还原 R7 原式。
  let towerHit = smoothstep(VC_TOWER_LO, VC_TOWER_HI, deckS) * clamp(vc.profile.w / 0.35, 0.0, 1.0);
  let towerErode = mix(1.0, VC_CB_TOWER_ERODE, towerHit);
  let erodeScale = mix(1.0, mix(VC_STRUCT_ERODE_GAP, VC_STRUCT_ERODE_CORE, deckS), deckW) * towerErode;
  let erodeAmt = vc.cover.w * (1.0 - VC_LOD_ERODE * clamp(lod, 0.0, 1.0)) * erodeScale;
  if (erodeAmt > 1e-3) {
    let uv = vec3<f32>(
      (p.x - vc.windOff.z) * vc.shapeCfg.y,
      (p.y - vc.windOff.w) * vc.shapeCfg.y,
      (p.z - vc.shapeCfg.z) * vc.shapeCfg.y
    );
    let det = textureSampleLevel(vcDetail, vcNoiseSamp, uv, 0.0);
    let wfbm = det.r * 0.533333 + det.g * 0.266667 + det.b * 0.133333 + det.a * 0.066667;
    // 低处丝缕（用 1 − w）、高处团絮（用 w）：Schneider 2015 的 wispy 到 billowy 翻转
    let billow = mix(wfbm, 1.0 - wfbm, clamp(h * VC_BILLOW_GAIN, 0.0, 1.0));
    // 侵蚀阈值随高度增大（高处 / 边缘侵蚀更强）
    erosion = billow * erodeAmt * (1.0 + h * vc.profile2.y);
  }
  let body = clamp((sdf - erosion) / max(1.0 - erosion, 1e-3), 0.0, 1.0);
  let d = smoothstep(0.0, 1.0, clamp(body * vc.shapeCfg.w, 0.0, 1.0));
  // 云盖密度下限（R6-A）：sdf > 0 处侵蚀不得把密度打到透光 —— 至少保留 VC_DECK_FLOOR·min(1, sdf / 0.4)（≈ 0.44–0.5）。
  // 画面上的「暗云柱 / 亮槽」层次因此只由光照（结构场三路调制）实现，不靠透明度。
  let floorD = VC_DECK_FLOOR * clamp(sdf / 0.4, 0.0, 1.0);
  let floorW = mix(1.0, 1.0 - smoothstep(VC_CB_FLOOR_TOP_LO, VC_CB_FLOOR_TOP_HI, h), clamp(vc.profile.w / 0.35, 0.0, 1.0));
  return mix(d, max(d, floorD), deckW * floorW);
}
`;

/**
 * 光照段（依赖 VC_DENSITY_WGSL 的 vcShapeSdf / vcHeightAt）。
 */
const VC_LIGHT_WGSL = /* wgsl */`
// 多重散射 octave 近似（Hillaire 2016《Physically Based Sky, Atmosphere and Cloud Rendering in
// Frostbite》；Schneider 2015 同式）：sigma_n = sigma·a^n、E_n = b^n·(1/4π)，a = 0.5、b = 0.9，N = 4（n = 1..3）
//（= VolumetricClouds.ts 的 VC_CALIBRATION.msA / msB / octaves）。R5：b 0.62 → 0.9 —— 云内两侧都是多次散射的
// 灰蓝 / 亮灰基座（不再是「均匀中灰 + 1–2 px 硬白描边」）：τL 1 / 4 / 10 / 20 / 40 时 MS 项 0.145 / 0.069 / 0.022 / 0.0052 / 0.0004。
const VC_MS_A: f32 = 0.5;
const VC_MS_B: f32 = 0.9;
// b^n（n = 2、3）：octave 能量权重。
const VC_MS_B2: f32 = 0.81;
const VC_MS_B3: f32 = 0.729;
const VC_INV_4PI: f32 = 0.0795774715;
// 单次散射前向项软上限（相函数单位；= VC_CALIBRATION.sunSoftCap）：oct0 → oct0 / (1 + oct0 / cap)。
// 朝太阳的正向尖峰（HG g1 = 0.6 时 ~0.8）被压到 ≤ cap → 银边是柔和渐变，不再是 1–2 px 硬白描边。
const VC_SUN_SOFT_CAP: f32 = 0.06;
// 漫射泄漏项（R5；= VC_CALIBRATION.msDiffC / msDiffT / msDiffP）：diffuse(τL) = C / (1 + τL / T)^P。
// τL 0 / 4 / 10 / 20 / 60 / 150 → 0.35 / 0.166 / 0.058 / 0.021 / 0.0046 / 0.0011：比三重 MS 衰减慢得多 →
// 厚云内部仍有一层随厚度渐暗的太阳漫射光：受光面 → 云内是跨越数百米的宽渐变，不透明云盖有连续的厚暗 / 薄亮起伏。
const VC_MS_DIFF_C: f32 = 0.35;
const VC_MS_DIFF_T: f32 = 6.0;
const VC_MS_DIFF_P: f32 = 1.6;
// 云盖的光照收敛（R5；= VC_CALIBRATION.deckLightLod / deckLitCap）：光 march 的 lod 下限与太阳项软上限（相函数单位）。
const VC_DECK_LIGHT_LOD: f32 = 0.6;
const VC_DECK_LIT_CAP: f32 = 0.12;

fn vcHg(cosT: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * VC_PI * pow(max(1.0 + g2 - 2.0 * g * cosT, 1e-4), 1.5));
}

/** 双叶 Henyey-Greenstein：前向叶 g1（朝太阳看银边）+ 后向叶 g2（侧看有体积），权重 vc.phaseCfg.z。 */
fn vcDualPhase(cosT: f32) -> f32 {
  return mix(vcHg(cosT, vc.phaseCfg.x), vcHg(cosT, vc.phaseCfg.y), vc.phaseCfg.z);
}

/**
 * 单位太阳辐射下、朝视线方向散射的能量（已含相函数）——「透射能量」E(τL)：
 *   octave 0：双叶 HG × exp(−τL)
 *   octave n：各向同性 (1/4π) × b^n × exp(−a^n·τL)   （多次散射趋于各向同性、消光逐级减半）
 * exp(−a^n·τL)（a = 0.5）由 e2 = exp(−τL/4) 及其平方 e1 = exp(−τL/2) 得到。
 * E 对 τL 单调递减、处处连续：阳面亮、坡面渐暗、云芯暗而不到 0；
 * 不会像 Beer-Powder 那样在 τL ≈ 0.55 处翻转。
 */
fn vcSunLight(cosT: f32, tauL: f32) -> f32 {
  let e3 = exp(-tauL * 0.125);
  let e2 = e3 * e3;
  let e1 = e2 * e2;
  let s0 = vcDualPhase(cosT) * exp(-tauL);
  let oct0 = s0 / (1.0 + s0 / VC_SUN_SOFT_CAP);
  // 漫射泄漏（R5）：厚云里被多次散射打匀的太阳光，按朝太阳的整段光学厚度 τL 缓慢衰减 —— 柱子越厚（τL 越大）越暗，
  // 所以不透明云盖上有连续的「厚暗 / 薄亮」大尺度起伏，而不是只有 τL ≈ 0 的缺口才亮（暗灰底 + 白斑）。
  let diffuse = VC_MS_DIFF_C / pow(1.0 + tauL / VC_MS_DIFF_T, VC_MS_DIFF_P);
  let octN = VC_INV_4PI * (VC_MS_B * e1 + VC_MS_B2 * e2 + VC_MS_B3 * e3) + diffuse;
  return oct0 + octN;
}

/**
 * light march：从采样点朝太阳方向取 vc.misc.w 步（步长逐步 × growth，6 步覆盖 1.89 km），返回朝太阳方向的光学厚度 τL。
 * R5：所有云型都读侵蚀后的密度 vcDensity（× veil = 该样点的单体薄纱系数）——侵蚀刻出的团块之间凹缝对光 march 可见：
 * 凹缝 / 薄处 τL 小 → 受光发亮，厚处 τL 大 → 只余多次散射的灰蓝；单次散射项有软上限（VC_SUN_SOFT_CAP），
 * 所以「亮」是 τL 从 1 → 20 的宽渐变（多次散射项随 τL 逐级衰减），不是只在 τL ≈ 0 的 1–2 px 硬边。
 * 走出壳层即停；jit ∈ [0, 1)：起点在 [−半步, +半步) 内抖动（首步不独占 τL、相邻样点不成片翻转）。
 * lod：与主步进同一距离 LOD（远处不采细节纹理）；veil：单体薄纱密度系数（主样点处求得，光程内视为常数）。
 */
fn vcLightOpticalDepth(p: vec3<f32>, jit: f32, lod: f32, deckS: f32) -> f32 {
  var tau = 0.0;
  var stepLen = max(vc.profile2.w, 1.0);
  var dist = -stepLen * 0.5 * jit;
  // 到壳层顶的太阳方向路径长（太阳在地平线以上才有直射）
  let maxLen = select(0.0, (vc.shell.y - p.z) / max(vc.sunDirL.z, 1e-3), vc.sunDirL.z > 1e-3);
  let n = i32(vc.misc.w);
  for (var i: i32 = 0; i < n; i = i + 1) {
    let mid = dist + stepLen * 0.5;
    if (mid > maxLen) { break; }
    let q = p + vc.sunDirL.xyz * mid;
    let hq = vcHeightAt(q.z);
    let sq = vcShapeSdf(q, hq).x;
    var dq = 0.0;
    if (sq > 0.0) { dq = vcDensity(q, hq, sq, lod, deckS); }
    tau = tau + vc.shell.w * dq * stepLen;
    dist = dist + stepLen;
    stepLen = stepLen * vc.phaseCfg.w;
  }
  return tau;
}
`;

/** 时域 raymarch 段（依赖 VC_DENSITY_WGSL + VC_LIGHT_WGSL）。 */
const VC_RAY_MARCH_WGSL = /* wgsl */`
// ── 以下常量与 VolumetricClouds.ts 的 VC_CALIBRATION 同名项一一对应（tests/effect/volumetricClouds.spec.ts 对账）──
// 环境项随高度的底部系数：mix(ambientBottom, ambientTop, h)（云底略暗）。
const VC_AMBIENT_BOTTOM: f32 = 0.7;
const VC_AMBIENT_TOP: f32 = 1.0;
// 环境项按「已走进云内的光学厚度」压暗：exp(−ambientDepthK·τ)（R5：0.5 → 0.15，云内不再被压到死黑）。
const VC_AMBIENT_DEPTH: f32 = 0.15;
// 环境项按侵蚀后密度的云芯 / 薄缝混合：mix(ambientCore, 1, 1 − dRaw)（致密云芯暗、被侵蚀掏薄的缝隙透亮；R5：0.45 → 0.5，改吃 dRaw）。
const VC_AMBIENT_CORE: f32 = 0.5;
// 闪电内照亮增益（= VC_CALIBRATION.flashGain）：蓝白发光项 = flash × gain × 掩码 × 密度，掩码见 vcRaymarch。
const VC_FLASH_GAIN: f32 = 18.0;
// 闪电的云芯压暗系数（= VC_CALIBRATION.flashCore）：致密云芯（sdf → 1）× (1 − flashCore)，保留团块之间的暗缝。
const VC_FLASH_CORE: f32 = 0.6;
// W6（波 D 轨 B）云内闪电方位照亮（= VolumetricCloudShader.ts 导出的 VC_BOLT_RADIUS_M / VC_BOLT_BASE / VC_BOLT_GAIN，spec 对账）：
// 方位项 = VC_BOLT_BASE + VC_BOLT_GAIN · exp(−(dH / VC_BOLT_RADIUS_M)²)，dH = 采样点 p 到落点 vc.bolt.xyz 的**水平**距离 |p.xy − bolt.xy|（米）。
// 不用三维 distance：落点在地面、云底在 3900 m → 三维距离恒 ≥ ~3.6 km，会把整层压成 ≈0.4 的近均匀微亮（R2 真机隔离实测）。
// R2 定值：BASE 0.10（底光过大在 ACES 下抹平空间对比）、RADIUS 1600（亮区局部化到落点列附近、不铺满云盖）；
// GAIN 1.55（E2-R2：2.40 把通道列云体推成成片近白、细丝没对比度 → 下调留余量；通道正上方 atten = 1.65，近 / 远比 ≈ 16.5×）。
const VC_BOLT_RADIUS_M: f32 = 1600.0;
const VC_BOLT_BASE: f32 = 0.10;
const VC_BOLT_GAIN: f32 = 1.55;
// G1（波 G 锐化）云内放电通道终值（= VolumetricCloudShader.ts 导出的 VC_DISCHARGE_*，spec 对账；解析求交版）：
// 细丝变细变亮（CORE 42 / CORE_GAIN 10.5 / CAP 4.8）、宽晕砍掉（HALO 280 / HALO_GAIN 0.28 / ION 0.30）、
// 锯齿更密（SEGMENTS 18、f1 8.4+·1.9、f2 18.3+·4.1）、分叉 6 条（新增 az 3.3 amp 0.6 wgt 0.50 与 az 6.05 amp 0.95 wgt 0.45）。
const VC_DISCHARGE_BRANCHES: f32 = 6.0;
const VC_DISCHARGE_START_H: f32 = 0.04;
const VC_DISCHARGE_END_H: f32 = 0.85;
const VC_DISCHARGE_AMP_M: f32 = 1300.0;
const VC_DISCHARGE_CORE_RADIUS_M: f32 = 42.0;
const VC_DISCHARGE_HALO_RADIUS_M: f32 = 280.0;
const VC_DISCHARGE_CORE_GAIN: f32 = 10.5;
const VC_DISCHARGE_HALO_GAIN: f32 = 0.28;
const VC_DISCHARGE_ION_GAIN: f32 = 0.30;
const VC_DISCHARGE_CAP: f32 = 4.8;
const VC_DISCHARGE_SEGMENTS: f32 = 18.0;
const VC_DISCHARGE_PIERCE: f32 = 0.08;
// 视线光学厚度超过它即停止步进（透射率 < 0.03%，后方的云不可见）。
const VC_TAU_EXIT: f32 = 8.0;
// 光程窗口内远场渐隐起点（占 maxDist 的比例）：最后 14% 的云，散射颜色收敛到 hazeColor（消光不渐隐）。
const VC_FADE_START: f32 = 0.86;
// 最远绘制距离（米；= VC_CALIBRATION.renderMaxM）：零散云（云盖权重 deckW = 0）按它截断——更远的云已被霾色淹没
//（fade→0 颜色 = hazeColor），直接停步 → 避免 30–55 km 外、每朵只占亚像素的云在远眺地平线上排成一圈噪点状「碎屑带」。
// 截断距离随 deckW 连续外推（R7-A，见 vcRaymarch 的 renderMax）：deckW = 0 → 55 km；deckW → 1（阴 / 雨 / 雷暴的云盖）→ 云盖一直铺到地平线，
// 低仰角带也被雾色云盖住，不漏出蓝天。
const VC_RENDER_MAX_M: f32 = 55000.0;
// 远场大气透视（近似）：aerial = (1 − exp(−t / aerialDist)) × aerialGain，散射源向 hazeColor 靠拢。
const VC_AERIAL_DIST: f32 = 48000.0;
const VC_AERIAL_GAIN: f32 = 0.5;

struct VcMarch {
  radiance : vec3<f32>,
  transmittance : f32,
  meanDist : f32,
}

// interleaved gradient noise（Jimenez et al. 2014）：起点抖动；逐帧再偏移黄金比例。
fn vcIgn(px: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
}

/**
 * E2-R2：光线–线段最近距离（解析）。光线 ro + t·rd（t 钳 [tLo, tHi]）与线段 pa–pb（s ∈ [0,1]）的最近点对，
 * 返回 (tHit, distM)：最近处光线参数与最近距离（米）。先解无约束最近点，再按「钳 s → 按钳后 s 重投影 t（钳 [tLo, tHi]）→ 重投影回 s」两轮收紧。
 * 约定 rd 为单位向量（局部 ENU 方向，a = dot(rd, rd) = 1 → t 即米）。
 */
fn vcRaySegDist(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, tLo: f32, tHi: f32) -> vec2<f32> {
  let D = pb - pa;
  let w0 = ro - pa;
  let a = dot(rd, rd);
  let b = dot(rd, D);
  let cS = max(dot(D, D), 1e-8);
  let e = dot(w0, rd);
  let g = dot(w0, D);
  let denom = a * cS - b * b;
  var t: f32;
  var s: f32;
  if (denom > 1e-8) {
    t = (b * g - e * cS) / denom;
    s = (g - b * e) / denom;
  } else {
    // 近平行：先把 w0 投影到线段方向取 s，再把该点投影到光线取 t
    s = clamp(g / cS, 0.0, 1.0);
    t = (s * b - e) / a;
  }
  s = clamp(s, 0.0, 1.0);
  t = clamp((s * b - e) / a, tLo, tHi);
  s = clamp(dot(w0 + t * rd, D) / cS, 0.0, 1.0);
  let diff = w0 + t * rd - s * D;
  return vec2<f32>(t, length(diff));
}

/**
 * 沿视线 rd（局部 ENU 单位方向）在云层壳 [shell.x, shell.y] 内步进。
 * 步长等距 ds = len / steps，样点 t = t0 + (k + jitter)·ds（整步起点抖动，逐帧黄金比例偏移）；
 * 能量守恒积分：L += T·S·(1 − exp(−σ·ds))，T *= exp(−σ·ds)。
 * 返回 rgb = 内散射亮度、transmittance = T、meanDist = 散射加权平均命中距离（米）。
 */
fn vcRaymarch(rd: vec3<f32>, px: vec2<f32>) -> VcMarch {
  var res: VcMarch;
  res.radiance = vec3<f32>(0.0);
  res.transmittance = 1.0;
  res.meanDist = 0.0;
  let camZ = vc.camPosL.z;
  var t0 = 0.0;
  var t1 = 0.0;
  if (abs(rd.z) < 1e-5) {
    // 与壳层平行的水平视线：只有相机在壳内才有云
    if (camZ < vc.shell.x || camZ > vc.shell.y) { return res; }
    t1 = vc.shell.z;
  } else {
    let ta = (vc.shell.x - camZ) / rd.z;
    let tb = (vc.shell.y - camZ) / rd.z;
    t0 = max(min(ta, tb), 0.0);
    t1 = max(ta, tb);
  }
  if (t1 <= 0.0) { return res; }
  let endT = min(t1, t0 + vc.shell.z);
  let len = endT - t0;
  if (len <= 0.0) { return res; }
  let steps = i32(vc.misc.z);
  let invN = 1.0 / vc.misc.z;
  let ds = len * invN;
  // 起点抖动：视线方向整步抖动；light march 起点半步抖动（两组低差异相位）
  let jitter = fract(vcIgn(px) + vc.misc.y * 0.61803398875);
  let lJit = fract(vcIgn(px + vec2<f32>(41.7, 13.3)) + vc.misc.y * 0.7548776662);
  let cosT = dot(rd, vc.sunDirL.xyz);
  let sunOn = vc.sunDirL.z > 0.01;
  let deckW = clamp(vc.profile3.w, 0.0, 1.0);
  // 积雨云强度 tw = anvil / 0.35（0 = 非积雨云；R9 的新逻辑全部用 tw / towerM 门控，tw = 0 逐项等于 R7 原式，含末段渐隐 endFade）
  let tower = clamp(vc.profile.w / 0.35, 0.0, 1.0);
  // 相机在云层之上（camZ 从壳顶下 300 m 到壳顶上 100 m 连续过渡）：积雨云的末段渐隐才生效（见循环内 fade / endFade）。
  let above = smoothstep(vc.shell.y - 300.0, vc.shell.y + 100.0, camZ);
  // 最远绘制距离随云盖权重连续外推：deckW = 0 → renderMaxM（零散云在霾色里停步），deckW = 1 → 1e9（云盖铺到地平线）。
  // 按指数插值、且指数用 deckW²（过渡带起点处只挪几 km，没有「55 km → 百 km」的单帧台阶）：deckW 0.06 → 57 km、0.33 → 160 km、1 → 1e9。
  let renderMax = VC_RENDER_MAX_M * pow(1.0e9 / VC_RENDER_MAX_M, deckW * deckW);
  // ── E2-R2 云内放电通道：光线–折线解析最近距离（每像素一次，不随步进欠采样；仅 directional > 0 计算）──
  // R1 按步进点高斯（chanSum / haloSum）被 80–200 m 主步长抹成宽斑 → R2 改为：6 条分支中心线各取 SEGMENTS(18) 段折线，
  // 逐段做光线–线段最近点（钳 [t0, endT]），全局取最近段 → chan / halo / tHit 均为每像素常量（帧间稳定，无欠采样闪烁）。
  // directional == 0（bolt.w == 0 / null / 强度 0）→ 不进本块 → chanA = haloA = 0、hasHit = false → 循环内不发光（逐位同旧）。
  let directional = clamp(vc.bolt.w, 0.0, 1.0);
  var chanA = 0.0;
  var haloA = 0.0;
  var tHit = 0.0;
  var hasHit = false;
  var hitDone = false;
  // 驱动源（R2 根因二）：boltDrive = max(vc.misc.x, directional)（语义同前，提到循环外每像素只算一次）。
  let boltDrive = max(vc.misc.x, directional);
  if (directional > 0.0) {
    let bandLo = mix(vc.shell.x, vc.shell.y, VC_DISCHARGE_START_H);
    let bandHi = mix(vc.shell.x, vc.shell.y, VC_DISCHARGE_END_H);
    let spanZ = max(bandHi - bandLo, 1.0);
    let seedH = fract(sin(dot(vc.bolt.xyz.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let invNSeg = 1.0 / VC_DISCHARGE_SEGMENTS;
    var bestD = 1.0e9;
    var bestW = 0.0;
    var bestT = 0.0;
    for (var k: i32 = 0; k < i32(VC_DISCHARGE_BRANCHES); k = k + 1) {
      var az: f32 = 0.6;
      var amp: f32 = 0.25;
      var wgt: f32 = 1.0;
      if (k == 1) { az = 2.5; amp = 0.8; wgt = 0.75; } else if (k == 2) { az = 4.1; amp = 0.9; wgt = 0.65; } else if (k == 3) { az = 5.4; amp = 1.0; wgt = 0.55; } else if (k == 4) { az = 3.3; amp = 0.6; wgt = 0.50; } else if (k == 5) { az = 6.05; amp = 0.95; wgt = 0.45; }
      az = az + (fract(seedH + f32(k) * 0.618) - 0.5) * 0.5;
      let ph1 = fract(seedH * 7.31 + f32(k) * 1.37) * 6.2831853;
      let ph2 = fract(seedH * 3.71 + f32(k) * 2.53) * 6.2831853;
      let f1 = 8.4 + fract(seedH + f32(k) * 0.317) * 1.9;
      let f2 = 18.3 + fract(seedH * 1.91 + f32(k) * 0.419) * 4.1;
      // 折线顶点：u0 = 0 时 zigS(0) = 0 → 底端钉在 (bolt.x, bolt.y, bandLo)；段端点共享（上一段终点 = 本段起点）。
      var pPrev = vec3<f32>(vc.bolt.xyz.x, vc.bolt.xyz.y, bandLo);
      for (var j: i32 = 0; j < i32(VC_DISCHARGE_SEGMENTS); j = j + 1) {
        let u1 = (f32(j) + 1.0) * invNSeg;
        let zigS = smoothstep(0.0, 0.18, u1) * (1.0 - 0.85 * smoothstep(0.8, 1.0, u1));
        let z1 = zigS * (sin(u1 * f1 + ph1) * 0.65 + sin(u1 * f2 + ph2) * 0.35);
        let p1 = vec3<f32>(vc.bolt.xyz.x + cos(az) * VC_DISCHARGE_AMP_M * amp * z1,
                           vc.bolt.xyz.y + sin(az) * VC_DISCHARGE_AMP_M * amp * z1,
                           bandLo + u1 * spanZ);
        let hit = vcRaySegDist(vc.camPosL.xyz, rd, pPrev, p1, t0, endT);
        if (hit.y < bestD) {
          bestD = hit.y;
          bestW = wgt;
          bestT = hit.x;
        }
        pPrev = p1;
      }
    }
    let crA = bestD / VC_DISCHARGE_CORE_RADIUS_M;
    chanA = bestW * exp(-(crA * crA));
    let hrA = bestD / VC_DISCHARGE_HALO_RADIUS_M;
    haloA = bestW * exp(-(hrA * hrA));
    tHit = bestT;
    hasHit = true;
  }
  // 通道发光 E（每像素常量：蓝白细丝核心 + 电离晕，乘驱动 boltDrive，过软上限 CAP 亮而不纯白）：
  // directional == 0 → chanA = haloA = 0 → discharge0 ≡ vec3(0) → dischargeE ≡ vec3(0)，且 hasHit = false → 从不计入。
  let discharge0 = (vec3<f32>(0.78, 0.86, 1.0) * chanA * VC_DISCHARGE_CORE_GAIN + vec3<f32>(0.45, 0.60, 1.0) * haloA * VC_DISCHARGE_HALO_GAIN) * boltDrive;
  let dischargeE = discharge0 / (1.0 + discharge0 / VC_DISCHARGE_CAP);
  var tau = 0.0;
  var scatterW = 0.0;
  var distW = 0.0;
  for (var k: i32 = 0; k < steps; k = k + 1) {
    if (tau > VC_TAU_EXIT) { break; }
    let t = t0 + (f32(k) + jitter) * ds;
    if (t >= endT || t > renderMax) { break; }
    // E2-R2 通道发光并入射线积分：本步 [t, t+ds] 跨过解析命中深度 tHit 时按覆盖比例 wStep 计入（跨步合计恰为 1）。
    // 不乘 (1−exp(−σds)) —— 通道在云隙 / 薄处照样发光；透射用穿云衰减 Tdis = exp(−tau·PIERCE)：通道前方云的
    // 光学厚度仍压制它，但不归零（多次散射 / 次表面透出）。tau = 进入本步前已累积的光学厚度（≈ tHit 处）。
    // R3：PIERCE 0.24 → 0.08（τ=10 → Tdis 0.449、τ=20 → 0.202）——R2 真机深部 tHit 走不到主循环、0.24 又太暗 → 只剩云底亮点。
    if (hasHit && t <= tHit && tHit < t + ds) {
      let wStep = clamp((t + ds - tHit) / ds, 0.0, 1.0) + clamp((tHit - t) / ds, 0.0, 1.0);
      let Tdis = exp(-tau * VC_DISCHARGE_PIERCE);
      res.radiance = res.radiance + Tdis * dischargeE * wStep;
      hitDone = true;
    }
    // 远场渐隐 fade 只作用于散射颜色（越接近窗口末端越收敛到 hazeColor）；消光不乘 fade ——
    // 旧写法 σ·fade 把远场消光也淡掉了，云盖边缘因此变透明漏出蓝天碎点（R2 主会话回读）。
    let fade = 1.0 - smoothstep(mix(VC_FADE_START, VC_CB_FADE_TOP, tower * above), 1.0, (t - t0) / vc.shell.z);
    let lod = smoothstep(VC_LOD_START_M, VC_LOD_FULL_M, t);
    let p = vc.camPosL.xyz + rd * t;
    let h = vcHeightAt(p.z);
    let sh = vcShapeSdf(p, h);
    let sdf = sh.x;
    if (sdf <= 0.0) { continue; }   // 低频形状为空：省掉细节采样与 light march
    // 第二返回值 w（云带 / 晴区掩码：零散云 = 天气场，云盖 = 结构场，按 deckW 混合）；第三返回值 strS = 结构场 S（deckW → 0 时为 0）
    let w = sh.y;
    let strS = sh.z;
    let dRaw = vcDensity(p, h, sdf, lod, strS);
    if (dRaw <= 0.001) { continue; }
    let d = dRaw;
    let sigma = vc.shell.w * d;
    // R9：末段渐隐（只对积雨云 tower > 0 且相机在云层之上 above > 0）：颜色按 fade 收敛到 hazeColor，消光只在 fade < 0.35 时跟着淡出
    // （预乘 L 与 α 同时收敛到 0 → 高空俯视没有 9 km 截断圆弧）；tower·above = 0 → endFade ≡ 1 → 与 R6/R7 逐位相同。
    let endFade = mix(1.0, smoothstep(0.0, VC_CB_END_FADE_LO, fade), tower * above);
    let scat = (1.0 - exp(-sigma * ds)) * endFade;
    let T = exp(-tau);
    // 云盖（R6-B / R7-A）：所有云盖相关项都按 deckW（CPU：smoothstep(deckWLo, deckWHi, coverage)，profile3.w）连续混合，没有 if 开关 ——
    // 云量跨过云盖阈值时两侧着色逐帧连续（过渡中天空不再单帧闪变）。deckW = 0 逐项退回零散云原式；deckW = 1 = R6 的云盖式。
    // st = 结构场暗度：层云 S^γ（槽亮、云团暗）；积雨云（tw > 0）换成更陡的 smoothstep(towerLo, towerHi, S) = towerM（亮暗分明的对流柱 + 更亮的柱间云盖）。
    // st 只驱动云盖 / 柱间盖的 leakDeck 与 deckCell；对流柱自己的透光量与环境项另由 leakCb / cbCell 给（R9：不再有「柱顶撤压暗」的 topBright 项）。
    let stBase = pow(clamp(strS, 0.0, 1.0), VC_STRUCT_GAMMA);
    let towerM = smoothstep(VC_TOWER_LO, VC_TOWER_HI, strS);
    let topF = smoothstep(VC_CB_TOP_LIT_LO, VC_CB_TOP_LIT_HI, h);
    let st = mix(stBase, towerM, tower);
    // 太阳漫射光「透进云层」的量：光 march 的 τL × leak。层云 / 积云 / 柱间盖：mix(EXT_GAP 0.07, EXT_CORE 1.3, st)；
    // R9 积雨云对流柱：× towerLeak 0.6 → 柱体明暗由真实 light march 的 τL 决定：向光侧面 / 边缘 τL 小 → 亮，背光 / 云芯 τL 大 → 暗。
    let leakDeck = mix(VC_STRUCT_EXT_GAP, VC_STRUCT_EXT_CORE, st);
    let leakCb = mix(VC_STRUCT_EXT_GAP, VC_TOWER_LEAK, towerM);
    let leak = mix(1.0, mix(leakDeck, leakCb, tower), deckW);
    let lLod = mix(lod, max(lod, VC_DECK_LIGHT_LOD), deckW);
    let tauL = select(0.0, vcLightOpticalDepth(p, lJit, lLod, strS), sunOn);
    let litRaw = select(0.0, vcSunLight(cosT, tauL * leak), sunOn);
    // 太阳项软上限：零散云 / 云盖底 / 柱间盖 0.12；积雨云对流柱（tower·towerM）不分高度抬到 cbTopCap 0.6
    // → 柱体太阳项不被压扁：向光侧 τL 小 → 亮（受光面），背光 / 云芯 τL 大 → 暗；tw = 0 时 capEff ≡ deckLitCap 逐位不变。
    let capEff = mix(VC_DECK_LIT_CAP, VC_CB_TOP_CAP, tower * towerM);
    let lit = litRaw / (1.0 + litRaw * deckW / capEff);
    // 环境项：云底 → 云顶混合，按已走进云内的光学厚度略压暗，再按侵蚀后密度混合（云芯致密处暗、被侵蚀掏薄的缝隙透亮 → 云内亮 / 暗团块）。
    // 云盖：再乘结构场（槽亮 × VC_STRUCT_BRIGHT → 致密云团暗 × VC_STRUCT_DARK；与云量无关、始终起伏，按 deckW 混入）；零散云 cell = 1。
    let ambShape = mix(VC_AMBIENT_CORE, 1.0, clamp(1.0 - dRaw, 0.0, 1.0));
    // R9 积雨云环境项（tw 门控）：柱间盖 → 层底 cbLidAmb 2.4 到盖顶 cbLidTop 0.5；对流柱 → 柱底 0.03 暗、柱顶 / 砧顶（topF → 1）1.0（云顶明暗交给太阳项）。
    let deckCell = mix(VC_STRUCT_BRIGHT, VC_STRUCT_DARK, st);
    let cbCell = mix(
      mix(VC_CB_LID_AMB, VC_CB_LID_TOP, smoothstep(0.0, VC_CB_LID_H, h)),
      mix(VC_CB_TOWER_AMB, VC_CB_TOP_AMB, topF),
      towerM);
    let cell = mix(1.0, mix(deckCell, cbCell, tower), deckW);
    let ambient = vc.ambientCol.rgb * mix(VC_AMBIENT_BOTTOM, VC_AMBIENT_TOP, h) * exp(-VC_AMBIENT_DEPTH * tau) * ambShape * cell;
    // 闪电（R5/R7-C）：局部发光——天气单体 W 高处的团块亮（∝ W²）、致密云芯暗（× (1 − flashCore·smoothstep(0.5, 1, sdf))）、
    // 云顶更亮（0.5 + 0.5h），乘以发射密度 → 只在云体内发光；再过软上限 VC_FLASH_CAP（亮隙不饱和成纯白，保留暗团层次与蓝白渐变）
    let flashMask = (0.25 + 0.75 * w * w) * (1.0 - VC_FLASH_CORE * smoothstep(0.5, 1.0, sdf)) * (0.5 + 0.5 * h);
    // R9b（积雨云 tower > 0，闪电内照亮回退修复）：① 发射密度与最终密度解耦 —— dFlash = mix(d, max(d, VC_CB_FLASH_SKEL·clamp(sdf / VC_CB_FLASH_SDF, 0, 1)), tower)：
    // R9 的抬升区薄纱（sdf = cbVeil）与塔基软坡里 d 只有 0.015（薄纱）～0.3（塔基软坡），却照样吃掉视线的透射（薄纱 τ ≈ 0.5–0.9）→ 按云体骨架密度 0.3 发光（云缘 sdf → 0 连续收到 0）；
    // ② flash0 再乘 mix(1.0, VC_CB_FLASH_MUL, tower) 补偿塔 / 砧顶去密度地板后的密度下降。tower = 0 → 两个 mix 都 ≡ 恒等 → flash0 与 R7 逐位相同。
    let dFlash = mix(d, max(d, VC_CB_FLASH_SKEL * clamp(sdf / VC_CB_FLASH_SDF, 0.0, 1.0)), tower);
    // W6（波 D 轨 B）云内方位照亮：在 flash0 处乘空间权重 flashAtten（雷击通道正上方显著更亮、水平远处回落到 VC_BOLT_BASE 底光）。
    // p = 本步采样点在锚点局部 ENU 的位置（米，x 东 / y 北 / z 天；与 vc.bolt.xyz 同系）。directional = clamp(vc.bolt.w, 0, 1)；
    // directional == 0（未调用 setLightningBolt / null / 强度 ≤ 0）→ select 取 1.0 → flash0 与引入前逐位相同（浮点乘 1.0 不变值）。
    // R2：方位衰减用**水平距离**（云塔到雷击通道轴的东 / 北距离）——落点在地面 z≈0、云底在 3900 m，三维距离恒 ≥ ~3.6 km（实测坑：
    // 旧式只会得到 ≈0.395 的近均匀权重、比旧整层暗 3 倍）；水平距离让落点正上方整根云塔同强度受照，水平离开落点列按高斯衰减。
    let boltDhM = length(p.xy - vc.bolt.xyz.xy);
    let boltRel = boltDhM / VC_BOLT_RADIUS_M;
    let boltAtten = VC_BOLT_BASE + VC_BOLT_GAIN * exp(-(boltRel * boltRel));
    // E2-R2：放电通道的解析求交（chanA / haloA / tHit）已在循环外每像素算好（见 vcRaymarch 顶部 E2-R2 块）；
    // per-step 高斯求和（chanSum / haloSum）已删除 —— 解析版取代，不两套叠加。电离晕加成改用解析 haloA（每像素常量）：
    // flashAtten = R2 权重 + haloA·ION_GAIN·directional；directional == 0 → haloA = 0 且 select 取 1.0 → 与引入前逐位一致。
    let flashAtten = select(1.0, mix(1.0, boltAtten, directional) + haloA * VC_DISCHARGE_ION_GAIN * directional, directional > 0.0);
    // R2 根因二（真机 UBO / 像素实证）：驱动源不能只取 vc.misc.x（整层 setLightningFlash）——直接 bolt.strike() 或隔离时它恒 0 →
    // flashBase = 0 × flashAtten = 0，方位项再大也不发光。boltDrive = max(vc.misc.x, directional)（已在循环外定义）：
    //  · directional == 0（未调用 setLightningBolt / null / 强度 0）→ max(vc.misc.x, 0) = vc.misc.x（CPU 钳在 0..1）→ boltDrive 与 vc.misc.x 逐位相同，
    //    flashAtten 经 select 取 1.0 → flashBase / flash0 / flash 与引入前逐位同式（整层旧行为不变）；
    //  · 自然雷击 / __weather.strike()：legacy flash 与 bolt.w 同源同量级 → max ≈ legacy，方位项只做空间再分配（近落点列更亮、远侧底光）；
    //  · 直接 bolt.strike()（legacy 整层 = 0）→ boltDrive = directional → 云只按方位项发光（通道上方 atten ≈ 1.65、水平远侧 ≈ 0.10 底光）。
    let flashBase = boltDrive * VC_FLASH_GAIN * flashMask * dFlash * mix(1.0, VC_CB_FLASH_MUL, tower);
    let flash0 = flashBase * flashAtten;
    let flash = flash0 / (1.0 + flash0 / VC_FLASH_CAP);
    // 云盖色调（R6-B）：中性偏冷的灰（抵消太阳 / 天光的暖色偏）→ 雷暴落在暗蓝灰（按 deckW 混入）
    let tone = mix(vec3<f32>(1.0, 1.0, 1.0), VC_DECK_TONE, deckW);
    // R9 逆光银边（积雨云专属，tw 门控）：塔缘过渡带 4·towerM·(1 − towerM) 上、朝太阳方向（cosT^cbRimPow）叠一段柔和前向散射。
    // 只亮在**向阳一侧**塔缘：沿太阳射线往前 cbRimProbeM（600 m）再采一次结构场——再往前就出了塔足迹（S 下降）= 向阳侧；再往前更深入塔体（S 不降）= 背阳侧 → 不亮。
    // 再乘 e^(−tauL·cbRimK)（未缩放的朝阳光学厚度：厚处压掉）；宽度 = 塔缘过渡带（数百米），不是硬描边。
    // 只在 tw > 0 且样点落在塔缘带里才多采这 1 次纹理（层云 / 积云 / 零散云 rim ≡ 0 → 逐位不变、零开销）。
    var rim = 0.0;
    if (sunOn && tower > 0.0 && deckW > 0.0 && towerM > 0.01 && towerM < 0.99) {
      let sAhead = vcDeckStruct(p.x + vc.sunDirL.x * VC_CB_RIM_PROBE_M, p.y + vc.sunDirL.y * VC_CB_RIM_PROBE_M);
      let sunSide = clamp((strS - sAhead) / VC_CB_RIM_SIDE, 0.0, 1.0);
      rim = tower * deckW * VC_CB_RIM_GAIN * pow(max(cosT, 0.0), VC_CB_RIM_POW) * exp(-tauL * VC_CB_RIM_K) * (4.0 * towerM * (1.0 - towerM)) * sunSide;
    }
    // E2-R2：放电通道发光（dischargeE，软限幅后）不再加进散射源 S —— 改为在步进循环顶部按 tHit 跨步直接并入 res.radiance
    // （见循环内 wStep 块）。directional == 0 → S 与引入前逐位同式（旧式的「+ discharge」已删，避免两套叠加）。
    let S = (vc.sunColor.rgb * (lit + rim) + ambient) * tone + vec3<f32>(0.8, 0.85, 1.0) * flash;
    // 远场大气透视 + 窗口末端渐隐：两者都只是「散射源向 hazeColor 收敛」的权重（hazeW = 1 − (1 − aerial)·fade）；
    // 云盖的远场雾色混合权重 × mix(1, VC_DECK_AERIAL_SCALE, deckW)（近 / 中距离云底保留自身灰度与团块结构，不被雾色洗成一片）
    let aerial = (1.0 - exp(-t / VC_AERIAL_DIST)) * VC_AERIAL_GAIN * mix(1.0, VC_DECK_AERIAL_SCALE, deckW);
    let hazeW = 1.0 - (1.0 - aerial) * fade;
    let Sc = mix(S, vc.hazeColor.rgb, hazeW);
    res.radiance = res.radiance + T * Sc * scat;
    scatterW = scatterW + T * scat;
    distW = distW + T * scat * t;
    tau = tau + sigma * ds * endFade;
  }
  // E2-R3 通道余量（通道发光不得依赖主循环走到 tHit）：循环提前 break（tau > VC_TAU_EXIT 不透明停步 / renderMax /
  // 走完 endT）而未跨过 tHit 时，以退出时累积的 tau（tauExit，≥ τ(tHit) → 透射上界 = 最亮估计）补一次发光：
  // res.radiance += exp(−tauExit·PIERCE)·E'。R2 真机根因：深部 tHit 落在 tau 截断之后 → 这些像素完全不发光（只剩云底亮点）；
  // 通道沿全长都亮、前方云的遮挡只通过 Tdis 衰减；跨过时已在循环内计入（hitDone = true），不重复。
  if (hasHit && !hitDone) {
    res.radiance = res.radiance + exp(-tau * VC_DISCHARGE_PIERCE) * dischargeE;
  }
  res.transmittance = exp(-tau);
  // select(falseValue, trueValue, cond)：有散射权重时取加权平均距离，否则回 0（无云）。
  // 主会话真机回读（2026-12-25）证实此处曾写反（select(distW / scatterW, 0.0, …)）→ 有云的像素 meanDist 恒为 0 →
  // 合成 pass 的 w = select(0, …, meanDist > 0) 恒为 0 → 云算出来了却不合成（屏幕上看不到任何云）。
  res.meanDist = select(0.0, distW / scatterW, scatterW > 1e-4);
  return res;
}
`;

/** 时域累积段：历史绑定 + 旋转重投影 + 3×3 邻域钳制 + 片元入口（依赖 VC_RAY_MARCH_WGSL）。 */
const VC_RAY_FS_WGSL = /* wgsl */`
// 上一帧累积结果（ping-pong 的另一张）：rgb = 内散射亮度，a = 透射率；d̄ = 散射加权平均命中距离。
@group(0) @binding(4) var vcHistRay : texture_2d<f32>;
@group(0) @binding(5) var vcHistDist : texture_2d<f32>;

struct RayOut {
  @location(0) ray : vec4<f32>,   // → rgba16float：rgb 内散射亮度，a 透射率
  @location(1) dist : f32,        // → r16float：散射加权平均命中距离（米）
}

struct VcHist {
  ok : bool,
  rgb : vec3<f32>,
  transmittance : f32,
  meanDist : f32,
}

/**
 * 取本像素的历史（纯旋转重投影）：本帧像素方向 rd 投到上一帧相机基 → 上帧 NDC → uv，再在重投影
 * 位置双线性采样；结果钳到当前纹素周围 3×3 历史的 min / max（rgb、T、d̄ 各自）。
 * 历史无效（CPU 闸 blend.y = 0 / 上帧在屏外 / 方向在上帧相机背后）时 ok = false。
 */
fn vcSampleHistory(rd: vec3<f32>, px: vec2<i32>) -> VcHist {
  var res: VcHist;
  res.ok = false;
  res.rgb = vec3<f32>(0.0);
  res.transmittance = 1.0;
  res.meanDist = 0.0;
  let zv = dot(rd, vc.prevFwd.xyz);
  if (vc.blend.y < 0.5 || zv <= 1e-4) { return res; }
  let prevNdc = vec2<f32>(
    dot(rd, vc.prevRight.xyz) / (zv * max(vc.prevProj.x, 1e-6)),
    dot(rd, vc.prevUp.xyz) / (zv * max(vc.prevProj.y, 1e-6))
  );
  let size = vc.sizes.xy;
  // NDC（y 向上）→ uv（y 向下）→ 纹素坐标
  let prevPx = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - 0.5 * prevNdc.y) * size;
  if (any(prevPx < vec2<f32>(0.0)) || any(prevPx > size)) { return res; }
  let sizeI = vec2<i32>(size);
  // 邻域钳制盒：当前纹素周围 3×3 的历史
  var rgbMin = vec3<f32>(1e9);
  var rgbMax = vec3<f32>(-1e9);
  var tMin = 1e9;
  var tMax = -1e9;
  var dMin = 1e9;
  var dMax = -1e9;
  for (var j: i32 = -1; j <= 1; j = j + 1) {
    for (var i: i32 = -1; i <= 1; i = i + 1) {
      let q = clamp(px + vec2<i32>(i, j), vec2<i32>(0), sizeI - vec2<i32>(1));
      let h4 = textureLoad(vcHistRay, q, 0);
      let hd = textureLoad(vcHistDist, q, 0).r;
      rgbMin = min(rgbMin, h4.rgb);
      rgbMax = max(rgbMax, h4.rgb);
      tMin = min(tMin, h4.a);
      tMax = max(tMax, h4.a);
      dMin = min(dMin, hd);
      dMax = max(dMax, hd);
    }
  }
  // 重投影位置双线性（4 次 textureLoad；钳到 [0.5, size − 1.5] 保证 base + 1 不越界）
  let hp = clamp(prevPx, vec2<f32>(0.5), max(size - vec2<f32>(1.5), vec2<f32>(0.5))) - vec2<f32>(0.5);
  let base = vec2<i32>(floor(hp));
  let f = fract(hp);
  let h00 = textureLoad(vcHistRay, base, 0);
  let h10 = textureLoad(vcHistRay, base + vec2<i32>(1, 0), 0);
  let h01 = textureLoad(vcHistRay, base + vec2<i32>(0, 1), 0);
  let h11 = textureLoad(vcHistRay, base + vec2<i32>(1, 1), 0);
  let d00 = textureLoad(vcHistDist, base, 0).r;
  let d10 = textureLoad(vcHistDist, base + vec2<i32>(1, 0), 0).r;
  let d01 = textureLoad(vcHistDist, base + vec2<i32>(0, 1), 0).r;
  let d11 = textureLoad(vcHistDist, base + vec2<i32>(1, 1), 0).r;
  let bilR = mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
  let bilD = mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
  res.rgb = clamp(bilR.rgb, rgbMin, rgbMax);
  res.transmittance = clamp(bilR.a, tMin, tMax);
  res.meanDist = clamp(bilD, dMin, dMax);
  res.ok = true;
  return res;
}

@fragment
fn fs_ray(in: VSOut) -> RayOut {
  // 顶点位置即 NDC（y 向上）→ 局部 ENU 视线方向
  let dirL = normalize(
    vc.camFwd.xyz
    + vc.camRight.xyz * (in.ndc.x * vc.camProj.x)
    + vc.camUp.xyz * (in.ndc.y * vc.camProj.y)
  );
  let size = vc.sizes.xy;
  let px = vec2<i32>(clamp(in.pos.xy, vec2<f32>(0.5), size - vec2<f32>(0.5)));
  let cur = vcRaymarch(dirL, in.pos.xy);
  var out: RayOut;
  out.ray = vec4<f32>(cur.radiance, cur.transmittance);
  out.dist = cur.meanDist;
  let hist = vcSampleHistory(dirL, px);
  if (hist.ok) {
    // 混合权重 alpha（CPU：max(1/(n+1), alpha_min)，平移快时 ≥ 0.3）
    let alpha = vc.blend.x;
    out.ray = vec4<f32>(mix(hist.rgb, cur.radiance, alpha), mix(hist.transmittance, cur.transmittance, alpha));
    out.dist = mix(hist.meanDist, cur.meanDist, alpha);
  }
  return out;
}
`;

/** 全分辨率合成（独立模块：只读 vc + 本帧低分辨率结果 + 场景深度）。binding 0 的 uniform 声明在 VC_PARAMS_STRUCT_WGSL 末尾。 */
const VC_COMPOSITE_FS_WGSL = /* wgsl */`@group(0) @binding(1) var vcRayTex : texture_2d<f32>;      // 本帧累积：rgb 内散射亮度，a 透射率
@group(0) @binding(2) var vcDistTex : texture_2d<f32>;     // 本帧累积：散射加权平均命中距离（米；无云 0）
@group(0) @binding(3) var vcSceneDepth : texture_depth_2d; // G-Buffer 深度（depth32float）
@group(0) @binding(4) var vcLinearSamp : sampler;          // linear + clamp-to-edge

// 1 内部单位 = 6378137 米（Camera.EARTH_SCALE）：深度线性化结果由归一化 ECEF 换成米。
const VC_EARTH_SCALE: f32 = 6378137.0;

@fragment
fn fs_composite(in: VSOut) -> @location(0) vec4<f32> {
  // 顶点位置即 NDC（y 向上）→ uv（y 向下）；低分辨率 RT 与全分辨率共用同一归一化 uv
  let uv = vec2<f32>(in.ndc.x * 0.5 + 0.5, 0.5 - 0.5 * in.ndc.y);
  let c = textureSampleLevel(vcRayTex, vcLinearSamp, uv, 0.0);
  let meanDist = textureSampleLevel(vcDistTex, vcLinearSamp, uv, 0.0).r;
  // 无云（透射率 > 0.998 且没有命中距离）：预乘输出全 0，混合后场景不变
  if (c.a > 0.998 && meanDist <= 0.0) { return vec4<f32>(0.0); }
  let depthSize = vec2<f32>(textureDimensions(vcSceneDepth));
  let px = vec2<i32>(clamp(uv * depthSize, vec2<f32>(0.5), depthSize - vec2<f32>(0.5)));
  let depth = textureLoad(vcSceneDepth, px, 0);
  // 场景深度线性化（与 TAAShader / LightingShader 同式）：视轴深度 D = B / (depth + A)（归一化 ECEF），
  // 换米后乘像素中心射线在相机系的模长 = 沿视线的距离；depth = 1 是天空（无穷远，不遮挡云）。
  var sceneDist = 1e12;
  if (depth < 1.0) {
    let dirCam = vec3<f32>(in.ndc.x * vc.camProj.x, in.ndc.y * vc.camProj.y, -1.0);
    sceneDist = vc.camProj.w / (depth + vc.camProj.z) * VC_EARTH_SCALE * length(dirCam);
  }
  // 山前的低云遮山（meanDist < sceneDist → w = 1），山后的云被山挡住（meanDist 远超 → w = 0）；
  // 山脊边缘在全分辨率按深度交叠带 smoothstep 软过渡；d̄ = 0（无云）→ w = 0。
  let w = select(0.0, 1.0 - smoothstep(sceneDist * 0.97, sceneDist * 1.03, meanDist), meanDist > 0.0);
  // 预乘 alpha：颜色 = L·w，alpha = (1 − T)·w；混合 one / one-minus-src-alpha → 场景 = 场景·(1 − alpha) + L·w
  return vec4<f32>(c.rgb * w, (1.0 - c.a) * w);
}
`;

/** 云影 compute：每格从云层中部沿太阳方向 12 步积分消光 → R = 1 − exp(−τ·k)（rgba8unorm storage 写 R）。 */
const VC_SHADOW_CS_WGSL = /* wgsl */`
// r8unorm 不可作 storage（WebGPU 限制）：rgba8unorm 写 R 通道（同 CloudShader 的 bake）。
@group(0) @binding(4) var vcShadowOut : texture_storage_2d<rgba8unorm, write>;

// 云影沿太阳方向的积分步数。
const VC_SHADOW_STEPS: i32 = 12;

@compute @workgroup_size(8, 8)
fn vcShadowMain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(vcShadowOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv01 = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
  // uv → 云层中部平面的局部米坐标（x 东 / y 北）：与 CloudShadowParams 的仿射契约同口径，但方区中心是
  //「锚点地面点沿太阳方向到云层中部的上投点」（R5 / F6）：偏移 = sunDirL.xy · midAlt / sunDirL.z（CPU 算好放
  // vc.profile3.yz，太阳低时钳上限）——地面可见地形上投后落在这块方区里（旧版以锚点为中心，落影区在方区外 → 地面无影）。
  // 消费方：d = 上投点 − planeCenter，uv = dot(d, east / north) · EARTH_SCALE / extent + 0.5（同一中心、同一 extent）。
  let planeM = (uv01 - vec2<f32>(0.5)) * vc.blend.z + vc.profile3.yz;
  let midAlt = (vc.shell.x + vc.shell.y) * 0.5;
  var occlusion = 0.0;
  if (vc.sunDirL.z > 0.02) {
    // 参数 u：沿太阳方向的位移（米）；uA < 0 < uB 覆盖整个壳层
    let uA = (vc.shell.x - midAlt) / vc.sunDirL.z;
    let uB = (vc.shell.y - midAlt) / vc.sunDirL.z;
    let du = (uB - uA) / f32(VC_SHADOW_STEPS);
    var tau = 0.0;
    for (var i: i32 = 0; i < VC_SHADOW_STEPS; i = i + 1) {
      let u = uA + (f32(i) + 0.5) * du;
      let q = vec3<f32>(planeM.x + vc.sunDirL.x * u, planeM.y + vc.sunDirL.y * u, midAlt + vc.sunDirL.z * u);
      let hq = vcHeightAt(q.z);
      let sdf = vcShapeSdf(q, hq).x;
      // lod = 1：只用低频形状（步长 ~0.8 km 采不稳 600 m 周期的细节侵蚀；细节会变成随风闪烁的噪点）
      tau = tau + vc.shell.w * vcDensity(q, hq, sdf, 1.0, 0.5) * du;
    }
    occlusion = 1.0 - exp(-tau * vc.blend.w);
  }
  textureStore(vcShadowOut, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(occlusion, occlusion, occlusion, 1.0));
}
`;

/**
 * 低分辨率时域 raymarch 模块（渲染 Pass 1；targets = [rgba16float, r16float]）。
 * 绑定：0 vc / 1 shape3d / 2 detail3d / 3 sampler / 4 历史 ray / 5 历史 dist。
 */
export const VC_RAY_WGSL = /* wgsl */`${VC_PARAMS_STRUCT_WGSL}
${VC_BINDINGS_WGSL}
${VC_DENSITY_WGSL}
${VC_LIGHT_WGSL}
${VC_RAY_MARCH_WGSL}
${VC_RAY_FS_WGSL}
${VC_FULLSCREEN_VS_WGSL}
`;

/**
 * 全分辨率合成模块（渲染 Pass 2；target = 场景 RT）。
 * 绑定：0 vc / 1 ray / 2 dist / 3 depth / 4 sampler。
 */
export const VC_COMPOSITE_WGSL = /* wgsl */`${VC_PARAMS_STRUCT_WGSL}
${VC_COMPOSITE_FS_WGSL}
${VC_FULLSCREEN_VS_WGSL}
`;

/**
 * 云影 compute 模块（@compute 入口 vcShadowMain）。
 * 绑定：0 vc / 1 shape3d / 2 detail3d / 3 sampler / 4 storage rgba8unorm（write-only）。
 */
export const VC_SHADOW_WGSL = /* wgsl */`${VC_PARAMS_STRUCT_WGSL}
${VC_BINDINGS_WGSL}
${VC_DENSITY_WGSL}
${VC_SHADOW_CS_WGSL}
`;

/** 云影 compute 入口点名（VolumetricClouds 建管线用）。 */
export const VC_SHADOW_ENTRY = 'vcShadowMain';
/** 顶点入口点名（ray / composite 共用）。 */
export const VC_VERTEX_ENTRY = 'vs_main';
/** 片元入口点名。 */
export const VC_RAY_ENTRY = 'fs_ray';
export const VC_COMPOSITE_ENTRY = 'fs_composite';
