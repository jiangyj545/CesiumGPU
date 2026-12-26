/**
 * VolumetricClouds — 体积云（天气 W2 波 B：3D Perlin-Worley 形状 + Worley 细节、时域 raymarch +
 * light march 多重散射、三种云型、三档质量、逐帧云影）。
 *
 * 挂载：`scene.effects.add(clouds)`（`taaLayer = 'scene'` → 在 TAA resolve 之前写线性 HDR 场景 RT），
 * 并 `clouds.setDepthView(() => scene.gbufferPass?.getDepthView() ?? null)`；云影经
 * `scene.cloudShadowSource = () => clouds.cloudShadowSource` 接 LightingPass（与 CloudLayer 同契约，
 * 身份稳定）。未 setDepthView 时 execute 警告一次并跳过（安全闸：无深度剔除的云会盖住地形）。
 *
 * 每帧 GPU 工作（同一 encoder）：
 *  1. 云影 compute（shadowResolution²，rgba8unorm storage）：与渲染共用 VC_DENSITY_WGSL；
 *  2. Pass 1（低分辨率 RT，high/medium = 1/2、low = 1/4，向上取整）：raymarch → 与 ping-pong
 *     历史混合 → 写 rayA/B（rgba16float：rgb 内散射亮度、a 透射率）与 distA/B（r16float：d̄ 米）；
 *  3. Pass 2（全分辨率）：双线性上采样 ray / d̄，读场景深度做前后遮挡 → 预乘 alpha 叠加到 target
 *     （loadOp load；blend one / one-minus-src-alpha）。
 * 自持 RT（ray/dist）格式固定（rgba16float / r16float），不接 setTargetFormat；写场景 target 的合成
 * 管线由 {@link setTargetFormat} 重建（同格式幂等）。不申请任何 WebGPU 可选特性。
 *
 * 时域：CPU 逐帧判断历史是否可用（首帧 / resize / resetHistory / 帧间隔 > 0.5 s / 相机基向量点积
 * < 0.9 → 权重 1），并按累积帧数给 α = max(1/(n+1), α_min)（high 0.08 / medium 0.15 / low 0.35）；
 * 相机平移速度 > 30 m/s 时 α ≥ 0.3（平移视差不补偿，靠 GPU 侧 3×3 邻域钳制 + 抬高权重）。
 * 不实现 CameraJitterAware（半像素抖动由 TAA resolve 吸收）。
 *
 * 坐标：锚点局部 ENU（米；x 东 / y 北 / z 天，原点 = 锚点椭球面点）。center 决定 ENU 基与原点；
 * 云层按平面壳 [bottomM, topM] 处理（视线进壳后只取 maxDistM = 9 km：视距 ≤ 30 km 曲率下垂 ~70 m ≪ 云层厚度）。
 *
 * 亮度校准（W2-R4 初版。**注意：本条到「sunGain / ambientGain」之间的常数与真机读数是 R4 的历史值，已被文末 R5 / R6 / R7 条目取代；
 * 当前值以 {@link VC_CALIBRATION} 与 R5–R7 条目为准**。基准不变：以 144 页晴天为基准，sky.sunIntensity = 5.5、ambient = [0.62, 0.6014, 0.5704]）：
 *  - 太阳项：sunColor = sunCal(4.5) × 5.5 × (sunIntensity / 5.5)^sunResponse(0.6) × SUN_TINT。
 *    透射能量 E(τL) = 双叶 HG·e^(−τL) + (1/4π)·(0.62·e^(−τL/2) + 0.62²·e^(−τL/4))：τL 0.5 / 3 / 6 → 0.122 / 0.030 / 0.0095（单调、连续）。
 *  - 环境项：ambientCol = ambient × ambientCal(0.53) × ambientEff^ambientResponse(0.5) × ambientGain，
 *    ambientEff = (1 − darknessAmbientLoss(0.35)·cloudDarkness) × lum(ambient) / lum(DEFAULT_AMBIENT)；
 *    着色器里再乘 mix(0.5, 1, h) × exp(−0.5·τ) × mix(ambientCore 0.45, 1, 1 − sdf) × cell（云底暗、云芯暗、边缘透亮；
 *    cell = 1（零散云）；云盖 = 结构场调制 mix(deckStructBright 2.2, deckStructDark 0.03, st)，见 R6 / R7）。
 *  - sunResponse / ambientResponse < 1：体积云是强散射体，云底亮度随天气变暗（晴 → 阴 → 雨 → 雷暴）比直射光慢，否则整片死黑。
 *  - cloudDarkness：每 1.0 把 densityScale ×1.5（云更厚更实），环境项经 ambientEff 压暗；闪电项按密度加权加亮。
 *  - 远场大气透视（R4）：颜色向 hazeColor 靠拢——hazeW = 1 − (1 − aerial)·fade，只作用于散射颜色，消光不渐隐（远云仍遮挡后方）；
 *    aerial = (1 − e^(−t/48 km)) × 0.5；fade 只在窗口最后 14%（fadeStart 0.86）把颜色推到 hazeColor。
 *    hazeColor 由 setLighting({ hazeColor }) 传入（接线路传天气雾色：晴朗 (0.52,0.62,0.78)、雷暴中性灰），缺省 = sunIntensity × hazePerSun（偏蓝）。
 *  - 真机回读（headless Edge / 144 页 / high 档半分辨率 640×360 RT；云像素线性亮度均值 / p50 / p90 / p99；W2-R4 终值，页面已传天气 hazeColor）：
 *    远眺（e−500 / n−1500 / agl 2500 / heading 8° / pitch −10°）：晴 0.536 / 0.51 / 1.00 / 1.64（占全幅 2.6%）；
 *      多云 0.439 / 0.33 / 0.87 / 1.17（占 9.7%）；阴 0.193 / 0.13 / 0.38 / 0.86；雨 0.122 / 0.088 / 0.18 / 0.58；
 *      暴雨 0.091 / 0.064 / 0.13 / 0.49；雷暴 0.072 / 0.044 / 0.085 / 0.50（闪电值 0）；雪 0.337 / 0.22 / 0.82 / 1.16；暴雪 0.233 / 0.18 / 0.39 / 0.79。
 *    仰视（agl 500 / heading 225° / pitch +30°，朝太阳）：晴 0.744 / 0.22 / 2.11 / 5.65（占 6.6%）；多云 0.278 / 0.17 / 0.54 / 1.90（占 50%）；
 *      阴 0.176 / 0.071 / 0.145 / 2.41（占 95%）；雷暴 0.087 / 0.027 / 0.047 / 1.63（占 100%）。
 *    近地（地面谷底机位，pitch +3°）：多云 0.484 / 0.39 / 0.94 / 1.27（占 25%）；阴 0.201 / 0.13 / 0.44 / 0.96；雨 0.133 / 0.090 / 0.18 / 0.73；
 *      雷暴 0.076 / 0.044 / 0.098 / 0.57（占 58%）。
 *  - sunGain / ambientGain 是构造选项（缺省 1），乘在上面的内建常数之外，供示例页微调。
 *  - R5（独立检查 R1 FAIL 后的重做，F1–F7）：密度改为乘式模型（见 VolumetricCloudShader.ts 头）；亮度常数整体重标：
 *    sunCal 4.5 → 0.45、msB 0.62 → 0.9 / octaves 4、phaseG1 0.8 → 0.6、sunSoftCap 0.06、msDiff C 0.35 / T 6 / P 1.6、
 *    densityGain 1.6 → 1.15、shapeVerticalStretch 2.5 → 1.25、shapeLod 0.75（盒式 mip）、第二倍频 ×3 / amp 0.5 / mid 0.84；
 *    云盖阈值（coverage ≥ 0.9）压到 base 场下界（0.58 / 0.55 / 0.54）→ 三维连续成片、仰视无洞；云盖光 march lod ≥ 0.6、太阳项软上限 0.10；
 *    闪电 gain 21 / core 0.6；云影：缺省 extent 24576 / res 1024、中心 = 锚点沿太阳方向上投（_shadowRegion）、k 0.04 → 0.015；
 *    setWeatherState.cloudTypeMix（F7）逐字段插值云型剖面且不作废历史。
 *  - R6（云盖家族回退的修复）：① 不透明：stratus / cumulonimbus 的 bottomGrad → 0.02、bottomLift → 0、cellVeil → 1；云盖层底密度地板
 *    deckBase 0.55 + 侵蚀后密度下限 deckFloor 0.5（vcDensity 的 floorD）→ 任何视线方向不透明；② 结构：删掉 cellDark / cellLo / cellHi /
 *    vcCellShade（覆盖率为 1 时几乎恒为 1），新增与云量无关的结构场 vcDeckStruct（deckStructFreq 1.1 / lo 0.70 / hi 0.95）三路调制：
 *    环境 × mix(2.2, 0.03, S^0.45)、侵蚀深度 × mix(1.6, 0.55, S)、光 march 的 τL × mix(0.07, 1.3, S^0.45)，太阳项上限 deckLitCap 0.12；
 *    积雨云塔：非对流柱区域顶部压低 towerDrop 0.28（anvil / 0.35）；云盖色调 deckTone (0.93, 0.98, 1.07)（中性偏冷灰）、远场雾色权重 × deckAerialScale 0.45。
 *  - R7（独立检查 R2 8.04 的两条阻断）：① 连续性：CPU 算 deckW = smoothstep(deckWLo 0.64, deckWHi 0.90, coverage) 写 profile3.w（取代 cellVeil 字段，
 *    cellVeil 已从 CloudTypeProfile 删除）；WGSL 两条路径都算、全部按 deckW 连续混合（层底地板 / 密度下限 / 结构场调制 / 光 march lod 与透光量 /
 *    太阳项软上限 lit/(1 + lit·deckW/cap) / 色调 / 雾色权重 / renderMax = renderMaxM·(1e9/renderMaxM)^deckW），没有任何 `coverage > 0.8` 开关。
 *    ② 雷暴：towerDrop 0.28 → 0.60（柱间顶收在 h ≈ 0.38）、对流柱暗度 smoothstep(towerLo 0.42, towerHi 0.80, S)·(1 − topBright 0.92·smoothstep(0.6, 0.95, h))
 *    （柱底暗、柱顶 / 云砧亮，柱间云盖明显更亮），塔掩码用 anvil / 0.35 作强度（层云 / 积云 tower = 0 → 逐位不变）。③ 闪电 gain 21 → 18 + 软上限 flashCap 1.8。
 *  - R9（独立检查 R3 8.08：雷暴 7.9 为唯一阻断 → 积雨云真三维形态；全部 tw = anvil / 0.35 门控，tw = 0 逐项逐位不变）：
 *    几何：云底塔基 3.9 km、柱间抬 cbBaseLift 0.075（≈390 m）+ 软坡 cbBaseGrad 0.06，抬升区下加性薄纱 cbVeil 0.012（掠射不透明）；
 *    塔顶 topHi = mix(0.84, 1.0, dome)（dome = 第二倍频场 base2 的 smoothstep 0.30/0.70）→ 按字面常量折算：归零处 8.27–9.10 km，密度自 topHi − 0.12（7.64–8.48 km）起落、
 *    半密度在 topHi − 0.06（7.96–8.79 km）；云砧 anvM 足迹 0.25/0.55 外扩、顶面随 dome 但归零在 topHi − 0.14（比同 dome 的塔顶归零处低 0.14 层厚 = 728 m；
 *    anvilTopDrop 0.32 / cbAnvilTopSoft 0.18）、砧下低云盖抬到砧底；
 *    密度：柱内侵蚀 × cbTowerErode 0.7；密度地板只在 h < 0.36–0.50 保留（砧 / 塔顶由侵蚀刻成团块）；towerDrop 0.60 / towerLo 0.42 / towerHi 0.80 不变；
 *    光照：柱内 leak = towerLeak 0.6、太阳项软上限对流柱不分高度抬到 cbTopCap 0.6（旧 0.12 → 受光边缘亮、云芯暗）；cbCell 柱间盖 cbLidAmb 2.4 → cbLidTop 0.5、
 *    柱底 cbTowerAmb 0.03 → 柱顶 cbTopAmb 1.0；塔缘逆光银边 cbRimGain 1.6·cosT^3·e^(−τLraw·0.012)·4·towerM(1−towerM)·sunSide（向阳侧塔缘才亮；1 次额外结构场采样）；
 *    云层之上俯视：fade 起点 cbFadeTop 0.55、消光按 smoothstep(0, cbEndFadeLo 0.35, fade) 随散射淡出（above 门控）。真机读回见 R9 回报。
 *  - R9b（主会话自然闪电探针：R9 后雷暴内照亮回退，ground 峰值帧 天空÷地面 增量比 0.84–0.95，R7 1.59–1.99）：闪电发射密度与最终密度解耦 ——
 *    dFlash = mix(d, max(d, cbFlashSkel 0.3·clamp(sdf / cbFlashSdf 0.012, 0, 1)), tw)、flash0 = flash·gain·mask·dFlash·mix(1, cbFlashMul 2.1, tw)；
 *    软上限 flashCap 1.8 / gain 18 不动。修后比值 1.61–2.18、冻结仰视云区 +84.3、≥250 像素 0%。
 */

import type { IPass } from '../scene/passes/IPass';
import type { TargetFormatAware } from './EffectManager';
import type { Context } from '../renderer/Context';
import { Camera } from '../scene/Camera';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import {
  createCloudNoise,
  CLOUD_DETAIL_NOISE_SIZE,
  CLOUD_SHAPE_NOISE_SIZE,
} from './CloudNoise';
import { CLOUD_SHADOW_PARAMS_UBO_BYTES } from '../shaders/CloudShader';
import type { CloudShadowInfo, CloudShadowSourceBinding } from './CloudLayer';
import {
  VC_PARAMS_UBO_BYTES,
  VC_PARAMS_OFFSETS,
  VC_RAY_WGSL,
  VC_COMPOSITE_WGSL,
  VC_SHADOW_WGSL,
  VC_SHADOW_ENTRY,
  VC_VERTEX_ENTRY,
  VC_RAY_ENTRY,
  VC_COMPOSITE_ENTRY,
} from '../shaders/VolumetricCloudShader';

/** 质量档。 */
export type VolumetricCloudQuality = 'low' | 'medium' | 'high';
/** 云型：积云 / 层云 / 积雨云。 */
export type CloudType = 'cumulus' | 'stratus' | 'cumulonimbus';

/** 构造选项（非法数值一律先校验再建状态：抛 RangeError / TypeError）。 */
export interface VolumetricCloudsOptions {
  /** WebGPU 上下文（通常 `viewer.context` / `scene.context`）。 */
  context: Context;
  /** 锚点经纬度（度）= 局部 ENU 原点。 */
  center: [number, number];
  /** 归一化 ECEF，指向太阳。Default `[0.4, 0.5, 0.77]` */
  sunDirection?: [number, number, number];
  /** 云底椭球高（米，>= 0）。Default 3900 */
  bottomM?: number;
  /** 云顶椭球高（米），须 > bottomM + 200。Default 9100 */
  topM?: number;
  /** 云量 0..1。Default 0.5 */
  coverage?: number;
  /** 云型。Default `'cumulus'` */
  cloudType?: CloudType;
  /** 吹向（真北起顺时针，0 = 北、90 = 东）。Default 0 */
  windDirectionDeg?: number;
  /** 风速（米/秒，>= 0）。Default 9 */
  windSpeedMs?: number;
  /** 质量档。Default `'high'` */
  quality?: VolumetricCloudQuality;
  /** 云影覆盖边长下限（米，>= 256）；生效边长按太阳方向自动放大（见 VC_CALIBRATION.shadowGroundHalfM）。Default 24576 */
  shadowExtentM?: number;
  /** 影贴图边长（像素；8 的倍数，>= 8）。Default 1024（24576 m / 1024 ≈ 24 m 纹素） */
  shadowResolution?: number;
  /** 写进云影 UBO，0..1。Default 0.65 */
  shadowIntensity?: number;
  /** 太阳散射亮度校准（>= 0）。Default 1 */
  sunGain?: number;
  /** 天光环境亮度校准（>= 0）。Default 1 */
  ambientGain?: number;
  /** 是否显示。Default true */
  show?: boolean;
}

/** 云型过渡（R5 / F7）：按 t ∈ [0, 1] 在两套云型剖面之间线性插值（t 越界钳到 [0, 1]）。 */
export interface CloudTypeMix {
  from: CloudType;
  to: CloudType;
  t: number;
}

/** `setWeatherState` 的一次性写入（只存值 + 标脏；不重建 GPU 对象）。 */
export interface VolumetricCloudWeather {
  cloudCover: number;
  cloudDarkness: number;
  cloudType: CloudType;
  /** 吹向（真北起顺时针，与 `WeatherState.windDirDeg` 同义）。 */
  windDirDeg: number;
  windSpeedMs: number;
  show: boolean;
  /**
   * 可选（R5 / F7）：云型过渡中点——给了就按 `t` 在 `from` / `to` 两套剖面的全部标量字段
   *（bottomGrad / bottomLift / topStart / topEnd / topWeight / anvil / erode / thresholdBias）间线性插值，
   * 并且**不**因云型变化作废时域历史（过渡期间逐帧连续变化，历史照常累积 → 不再单帧跳变）。
   * 省略 / `undefined` / `null` = 直接使用 `cloudType` 的剖面（换云型即作废历史，旧行为）。
   */
  cloudTypeMix?: CloudTypeMix | null;
}

/** 一档质量的全部参数（{@link VOLUMETRIC_CLOUD_QUALITY_PRESET} 的行）。 */
export interface VolumetricCloudQualityPreset {
  /** 全分辨率 → 低分辨率 RT 的除数（分辨率 = ceil(全分辨率 / resolutionDiv)）。 */
  readonly resolutionDiv: number;
  /** 主步进数。 */
  readonly steps: number;
  /** light march 步数。 */
  readonly lightSteps: number;
  /** 时域混合权重下限 α_min（静止时稳态历史长度 ≈ 1/α_min 帧）。 */
  readonly alphaMin: number;
}

/** 质量档常量表（任务书 §3 B7）。 */
export const VOLUMETRIC_CLOUD_QUALITY_PRESET: Readonly<Record<VolumetricCloudQuality, VolumetricCloudQualityPreset>> = {
  low: { resolutionDiv: 4, steps: 24, lightSteps: 4, alphaMin: 0.35 },
  medium: { resolutionDiv: 2, steps: 32, lightSteps: 6, alphaMin: 0.15 },
  high: { resolutionDiv: 2, steps: 64, lightSteps: 6, alphaMin: 0.08 },
};

/** 3D 噪声纹理的 mip 级数（64³ → 32³ → 16³；R5 形状平滑，见 _createNoise3D）。 */
const VC_NOISE_MIP_LEVELS = 3;

/**
 * 云型剖面（{@link cloudTypeProfile} 的返回；全部写成几个标量进 VcParams.profile / profile2 / profile3.x / cover.w）。
 * R5 乘式密度模型（见 VolumetricCloudShader.ts 的 vcHeightProfile / vcShapeSdf）：
 * 密度 ∝ saturate((base − thrEff)/(1 − thrEff)) × P(h)，P(h) = 底部 smoothstep(h0, h0 + bottomGrad, h) ×
 * 顶部 mix(1 − smoothstep(topStart, topEnd, h), 1, topWeight)，h0 = bottomLift·(1 − W)。
 * 云底 / 云顶的轮廓是三维噪声场（各向同性采样）与剖面相乘后 τ ≈ 1 的等值面 → 成团、圆润；不再是阈值对竖直棱柱的水平切割。
 */
export interface CloudTypeProfile {
  /** 云底坡（占层厚比例，> 0）：h 从 h0 升到 h0 + bottomGrad 时底部密度因子从 0 升到 1（乘式 → 云底密度渐起、软过渡）。 */
  readonly bottomGrad: number;
  /**
   * 云底随天气强度的抬升（占层厚比例，0..0.9）：h0 = bottomLift·(1 − W)，W = 天气强度（vcWeatherMask）。
   * 积云 / 层云 0（云底始终从层底起坡）；积雨云 > 0：强对流单体（W → 1）h0 → 0 云柱从层底贯穿云顶，
   * 弱对流区云底抬高最多 bottomLift × 层厚（云柱下方的暖湿薄云幕）→ 云柱与云幕之间有明暗分离。
   */
  readonly bottomLift: number;
  /** 顶部衰减起点 / 终点（占层厚比例）：topStart 起衰减、topEnd 处 fall = 0。 */
  readonly topStart: number;
  readonly topEnd: number;
  /** 顶部权重 0..1：0 = 密度因子在 topEnd 收到 0（云顶圆拱收顶）；1 = 顶部不衰减（一直填到云顶）。 */
  readonly topWeight: number;
  /** 云砧强度（0 = 关；上限 0.9）：只放宽顶部阈值 —— thrEff = cover.z − anvil·0.12·smoothstep(0.6, 1, h)（顶部阈值最多降 anvil·0.12 → 云在顶部铺得更开）；
   *  不缩放水平坐标（早期「顶部水平坐标向锚点收缩」的径向缩放已删，会沿径向剪出条纹）；绒毛 / 外扩形态由形状噪声与 tw 门控的 vcHeightProfile 给出。 */
  readonly anvil: number;
  /** 细节侵蚀强度（三维 Worley billow 从乘式密度里扣除的量）。 */
  readonly erode: number;
  /** 覆盖阈值偏移（正 = 同云量下更难成云；负 = 更易成云）。 */
  readonly thresholdBias: number;
}

const CLOUD_TYPE_PROFILES: Readonly<Record<CloudType, CloudTypeProfile>> = {
  // 积云（R5）：三维各向同性团块；云底 bottomGrad 0.09（~470 m 密度渐起）→ 云底是下垂的团块而不是平底；
  // 顶 topStart 0.10 → topEnd 0.52 收到 0（topWeight 0）→ 云顶由多个圆拱组成、收在 h ≈ 0.2–0.45。
  cumulus: Object.freeze({ bottomGrad: 0.09, bottomLift: 0, topStart: 0.10, topEnd: 0.52, topWeight: 0, anvil: 0, erode: 0.42, thresholdBias: 0 }),
  // 层云（R6，阴 / 雨 / 雪）：bottomGrad 0.02（~100 m 内满密度；另由云盖权重 deckW 混入层底密度地板 deckBase 与密度下限 deckFloor）
  // → 任何视线方向整条不透明；顶 0.12 → 0.42 收到 0；erode 0.26（云底掏成团块，光 march 读密度 → 团块侧缘受光）。
  stratus: Object.freeze({ bottomGrad: 0.02, bottomLift: 0, topStart: 0.12, topEnd: 0.42, topWeight: 0, anvil: 0, erode: 0.26, thresholdBias: 0 }),
  // 积雨云（R7/R9，雷暴）：bottomLift 0（云底不抬，云盖不透明）；顶 topWeight 0（柱间低云盖在 endEff ≈ 0.40 处真正收到 0，不再有稀薄「余量」铺到壳顶 →
  // 俯视看得见起伏）；对流柱与云砧的几何由 tw = anvil / 0.35 门控的 VC_CB_* 项给出（塔顶归零处 8.27–9.10 km、砧顶归零处比同 dome 的塔顶低 0.14 层厚 = 728 m）；erode 0.36。
  cumulonimbus: Object.freeze({ bottomGrad: 0.02, bottomLift: 0, topStart: 0.55, topEnd: 1.0, topWeight: 0, anvil: 0.35, erode: 0.36, thresholdBias: 0 }),
};

/**
 * 云型剖面逐字段线性插值（t 钳 0..1；R5 / F7 过渡中点用）。
 * 端点精确返回端点值的拷贝（t ≤ 0 → from、t ≥ 1 → to）：`a + (b − a)·1` 在浮点下不一定等于 b
 * （如 1 + (0.15 − 1)·1 = 0.15000000000000002），过渡结束时剖面应与目标云型逐位相同。
 */
export function lerpCloudTypeProfile(from: CloudTypeProfile, to: CloudTypeProfile, t: number): CloudTypeProfile {
  const k = clamp01(t);
  if (k <= 0) return { ...from };
  if (k >= 1) return { ...to };
  const L = (a: number, b: number): number => a + (b - a) * k;
  return {
    bottomGrad: L(from.bottomGrad, to.bottomGrad),
    bottomLift: L(from.bottomLift, to.bottomLift),
    topStart: L(from.topStart, to.topStart),
    topEnd: L(from.topEnd, to.topEnd),
    topWeight: L(from.topWeight, to.topWeight),
    anvil: L(from.anvil, to.anvil),
    erode: L(from.erode, to.erode),
    thresholdBias: L(from.thresholdBias, to.thresholdBias),
  };
}

/**
 * 云盖权重（R7-A，纯函数）：deckW = smoothstep(deckWLo, deckWHi, coverage) ∈ 0..1，写进 VcParams.profile3.w。
 * 着色器里所有「云盖 vs 零散云」的差异（层底密度地板 / 密度下限 / 结构场调制 / 光 march 的 lod 与透光量 / 太阳项软上限 /
 * 色调 / 远场雾色权重 / 最远绘制距离）都按 deckW **连续混合**，没有任何以云量为条件的开关 ——
 * 云量在过渡中跨过阈值时两侧着色逐帧连续（旧版 `coverage > 0.8` 的硬分支会在单帧内整片切换 → 天空闪变）。
 * 0.64 → 0.90：多云（0.45）仍是纯零散云；雪（0.9）/ 阴（0.95）/ 雨·雷暴（1.0）是纯云盖；中间云量（毛毛雨等）落在过渡带里。
 */
export function deckWeight(coverage: number): number {
  const x = (coverage - VC_CALIBRATION.deckWLo) / (VC_CALIBRATION.deckWHi - VC_CALIBRATION.deckWLo);
  const t = x < 0 ? 0 : x > 1 ? 1 : x;
  return t * t * (3 - 2 * t);
}

/** 云型 → 剖面（纯函数；未知云型抛 TypeError）。 */
export function cloudTypeProfile(type: CloudType): CloudTypeProfile {
  if (type !== 'cumulus' && type !== 'stratus' && type !== 'cumulonimbus') {
    throw new TypeError(`cloudTypeProfile: 未知云型 ${String(type)}`);
  }
  return CLOUD_TYPE_PROFILES[type];
}

/**
 * 云量 → 形状 SDF 阈值的分段线性控制点（[coverage, threshold]，coverage 升序；再叠加云型 thresholdBias）。
 * 标定（2026-12-25 W2-R2/R3，缺省种子噪声 64³ 全体素的 base = remap(R, low − 1, 1, 0, 1) 3D 分布，括号 = base 超过阈值的体素占比）：
 *   0.05 → 0.985（3.9%）/ 0.2 → 0.915（17.6%）/ 0.45 → 0.85（40.6%）/ 0.6 → 0.82（52.9%）/
 *   0.8 → 0.76（75.4%）/ 0.9 → 0.71（88.8%）/ 1 → 0.66（96.1%；再由云型 bias 收口或留缝）
 * 参考分位（占比 ≈ 字面云量）：0.975 / 0.902 / 0.84 / 0.802 / 0.744 / 0.707 / 0.64；这里整体上抬一档，因为低仰角射线
 * 斜穿整层后看起来总比字面云量满（真机回读：0.84 时仰视 68% 被云占）。另有 2.66% 的体素 base 饱和到 1，
 * 所以 cover → 0 时阈值到 1 才真正无云。R3 起多云还叠加了大尺度天气调制（见 VC_CALIBRATION.weatherGap）：
 * 0.45 的 0.85 只决定「云带里」的成云柱占比，天空另外有一半左右是晴区（阈值被抬高）。
 * 为什么不是字面的 1 − coverage：见 VolumetricCloudShader.ts 文件头。
 */
export const VC_COVERAGE_THRESHOLD_KEYS: ReadonlyArray<readonly [number, number]> = [
  [0, 1.0], [0.05, 0.985], [0.2, 0.915], [0.45, 0.85], [0.6, 0.82], [0.8, 0.76], [0.86, 0.66], [0.9, 0.58], [0.95, 0.55], [1, 0.54],
];

/** 云量 → 形状阈值（纯函数；coverage 钳 0..1，在控制点间线性插值）。 */
export function coverageThreshold(coverage: number): number {
  const c = coverage < 0 ? 0 : coverage > 1 ? 1 : coverage;
  const keys = VC_COVERAGE_THRESHOLD_KEYS;
  for (let i = 1; i < keys.length; i++) {
    if (c <= keys[i][0]) {
      const [c0, t0] = keys[i - 1];
      const [c1, t1] = keys[i];
      return t0 + (t1 - t0) * (c - c0) / (c1 - c0);
    }
  }
  return keys[keys.length - 1][1];
}

/**
 * 云影强度随云底压暗（`cloudDarkness` 0..1）的缩放系数（纯函数；R6 主会话真机调参）：
 * `clamp(base + gain·(cloudDarkness − ref), base, 1)`，base 0.40 / ref 0.35 / gain 1.5。
 * 薄而亮的云（多云 0.10 / 雪 0.35 / 雾 0.30）透过的漫射天光多 → 影更柔（0.40×）；越厚越暗的云盖影越实
 * （雨 0.6 → 0.775×、暴雨 0.75 / 雷暴 0.83 → 1.0×）。不缩放时雪景地面被云影压掉约 34% 亮度
 * （积雪不再比晴天地面亮，破坏波 A 验收的雪景观感）；天气越恶劣影越实也与直觉一致。
 */
export const VC_SHADOW_STRENGTH = Object.freeze({ base: 0.40, ref: 0.35, gain: 1.5 });

/** 云影强度缩放（见 {@link VC_SHADOW_STRENGTH}；非有限值按 ref 处理 → base）。 */
export function cloudShadowStrength(cloudDarkness: number): number {
  const d = Number.isFinite(cloudDarkness) ? cloudDarkness : VC_SHADOW_STRENGTH.ref;
  const s = VC_SHADOW_STRENGTH.base + VC_SHADOW_STRENGTH.gain * (d - VC_SHADOW_STRENGTH.ref);
  return s < VC_SHADOW_STRENGTH.base ? VC_SHADOW_STRENGTH.base : s > 1 ? 1 : s;
}

/**
 * 内建标定常数（着色 / 时域 / 云影；亮度估计见文件头）。全部是纯数值，供单测对账与调参。
 */
export const VC_CALIBRATION = {
  /**
   * 形状噪声平铺周期（米）与竖向拉伸（竖向一个周期 = shapePeriodM × shapeVerticalStretch）。
   * R5：竖向拉伸 2.5 → 1.25。2.5 时 5.2 km 厚的云层里竖向噪声几乎不变（竖向特征 ~30 km）= 竖直棱柱，
   * 云顶 / 云底只是对棱柱做水平切割、三线性插值把竖向 texel（469 m）拉成竖向丝 → 直角石板 / 平底。
   * 1.25：竖向 texel 234 m、特征只比水平大 1.25 倍 → 三维团块（圆拱云顶 + 下垂云底）。
   */
  shapePeriodM: 12000,
  shapeVerticalStretch: 1.25,
  /** 形状 / 天气纹理的采样 mip 层级（VcParams.ambientCol.w；VC_NOISE_MIP_LEVELS = 3 级：64³ → 32³ → 16³）。 */
  shapeLod: 0.75,
  /** 形状第二倍频（R5；WGSL 常量 VC_SHAPE_OCT2_FREQ / AMP / MID）：同一张形状纹理按 ×3 频率、错位切片再采一次，
   *  base += amp·(base2 − mid) → ~0.5–1 km 的中频团块叠在大倍频边界上（菜花状云顶 / 云底）；mid = base 场中位数 0.84。 */
  shapeOct2Freq: 3.0,
  shapeOct2Amp: 0.5,
  shapeOct2Mid: 0.84,
  /** 细节噪声平铺周期（米）、随风倍率（形状风速的 1.6 倍）与向上漂移速度（米/秒，云形缓慢演化）。 */
  detailPeriodM: 600,
  detailWindFactor: 1.6,
  detailUpwardMs: 3,
  /**
   * 基准消光系数（1/米）：σ = densityScale × density。0.06：密度 0.3 的云 500 m 路长 τ ≈ 9（视线不透明），
   * 朝阳面 ~300 m 内 τL ≈ 4.5（直散射仍进得来，受光面有亮度层次）；再大云体发黑、再小云显薄。
   */
  densityScale: 0.06,
  /** cloudDarkness 每增加 1：densityScale ×(1 + darknessDensityGain)，环境项 ×(1 − darknessAmbientLoss)。 */
  darknessDensityGain: 0.5,
  darknessAmbientLoss: 0.35,
  /**
   * 大尺度天气调制（云带 / 晴区，水平特征 ~15–40 km；WGSL 常量 VC_WEATHER_FREQ / LO / HI / GAP + 切片偏移 (0.4, 0.3)）：
   * 形状纹理按 weatherFreq 再采一次（特征放大 1/freq = 7 倍，周期 84 km）当天气强度 W = smoothstep(lo, hi, baseW)；
   * 等效阈值 += weatherGap × (1 − coverage) × (1 − W)。效果（成云柱占比随 W 从 0 → 1 回升）：
   *   partlyCloudy(0.45)：晴区阈值 +0.121 → 只有 W 高的一半天空能成团成云 → 远眺里成片蓝天与成片云带交替（云像素约占天空带 28%），
   *     仰视约 40% 被云占；
   *   clear(0.05)：晴区阈值 +0.209 → 仅 W 最高的一成多天空里有零星小云；
   *   overcast / snow：晴区阈值只抬 0.011 / 0.022（盖底略薄，不出大洞）；rain / thunderstorm（coverage = 1）：不调制（满铺）。
   * 切片偏移 (0.4, 0.3) 是按 144 页机位（锚点 117.66°E / 27.7°N、远眺朝北、仰视朝西南）挑的：锚点落在云带里，
   * 正北 17–25 km 是一条晴区带 → 远眺「近处成片云 → 中距离蓝天 → 远处再是云」。
   */
  weatherFreq: 0.142857,
  weatherLo: 0.8,
  weatherHi: 0.9,
  weatherGap: 0.22,
  /** 天气纹理的切片偏移（u, v；WGSL vcWeatherMask 里字面写 (0.4, 0.3, 0.0)）与固定竖向切片 0.37（×weatherFreq）。 */
  weatherOffU: 0.4,
  weatherOffV: 0.3,
  weatherSliceZ: 0.37,
  /** 细节侵蚀阈值随高度的增益（erosion ∝ 1 + h·erodeHeightGain；VcParams.profile2.y）。 */
  erodeHeightGain: 0.6,
  /** wispy → billowy 翻转的高度增益（billow = mix(w, 1 − w, h × billowGain)；WGSL 常量 VC_BILLOW_GAIN）。 */
  billowGain: 2.5,
  /** 密度增益：侵蚀后的密度再 × densityGain（VcParams.shapeCfg.w）——让云芯达到饱和（τ 足够）→ 成团体素饱满、不是薄纱。 */
  densityGain: 1.15,
  /**
   * 太阳 / 环境辐射校准（144 页晴天：sunIntensity = referenceSunIntensity、ambient = DEFAULT_AMBIENT 时退化成 sunCal / ambientCal 本身）：
   *   sun    = sunCal × referenceSunIntensity × (sunIntensity / referenceSunIntensity)^sunResponse × SUN_TINT
   *   ambient = ambient × ambientCal × ambientEff^ambientResponse（ambientEff = (1 − darknessAmbientLoss·dark) × ambient / DEFAULT_AMBIENT）
   * 体积云是强散射体：云底靠多次散射 + 天空漫射，亮度随天气变暗（sunScale 0.35→0.14、ambientScale 0.75→0.49）比直射光慢。
   * 真机回读（2026-12-25，仰视）：线性响应时阴 / 雨 / 雷暴云底亮度 0.066 / 0.046 / 0.030，整片死黑；
   * 环境项取 0.5 次方 + ambientCal 0.53 后 ≈ 0.13 / 0.11 / 0.08（多云 ≈ 0.13、晴天不变）。
   */
  sunCal: 0.45,
  sunResponse: 0.6,
  ambientCal: 0.53,
  ambientResponse: 0.5,
  referenceSunIntensity: 5.5,
  /** 双叶 HG：前向 g1（银边）/ 后向 g2，前向叶权重。R5：g1 0.8 → 0.6（前向尖峰 2.69 → 0.80 相函数单位，银边更宽更柔）。 */
  phaseG1: 0.6,
  phaseG2: -0.3,
  phaseMix: 0.25,
  /**
   * 多重散射 octave 近似（Hillaire 2016 / Frostbite）：σ_n = σ·a^n、E_n = b^n·(1/4π)，n = 1..octaves−1，
   * 再加 n = 0 的双叶 HG 项（WGSL vcSunLight 显式展开：oct0 + n=1 + n=2 + n=3）。
   * E(τL) 单调递减、处处连续 → 云内是连续的明暗过渡，不会像 Beer-Powder 那样在 τL ≈ 0.55 处翻转。
   * R5：b 0.62 → 0.9、octaves 3 → 4 —— 多重散射基座抬高：a = 0.5、b = 0.9、4 项：
   * E(0.5) 0.193 / E(3) 0.088 / E(10) 0.022 / E(20) 0.0052 / E(40) 0.0004（背光 cosT −0.64 复算，见单测）→
   * 受光面亮、往云内 τL 1 → 20 是宽渐变（相函数单位，另乘 sunColor ≈ 20 → 线性亮度 2.9 → 0.1）。
   */
  msA: 0.5,
  msB: 0.9,
  octaves: 4,
  /** 单次散射前向项软上限（相函数单位；WGSL 常量 VC_SUN_SOFT_CAP）：oct0 → oct0 / (1 + oct0 / cap)。 */
  sunSoftCap: 0.06,
  /** 漫射泄漏项（R5；WGSL 常量 VC_MS_DIFF_C / T / P）：C / (1 + τL / T)^P 加到 vcSunLight 的 MS 项里 → 厚云里按 τL 缓慢衰减的
   *  太阳漫射光（τL 0 / 10 / 20 / 60 / 150 → 0.35 / 0.058 / 0.021 / 0.0046 / 0.0011 相函数单位）。 */
  msDiffC: 0.35,
  msDiffT: 6.0,
  msDiffP: 1.6,
  /**
   * light march：首步（米）与逐步增长比；起点按逐像素 / 逐帧抖动半步（消除「首步落在云内/外」成片翻转的平板伪影）。
   * 6 步：30 + 60 + 120 + 240 + 480 + 960 = 1890 m。
   */
  lightStepBaseM: 30,
  lightStepGrowth: 2.0,
  /**
   * 沿视线从云壳入口起的数据窗口（米）：步长 = 窗口 / steps（high 64 步 → 140.6 m/步；起点整步抖动 + 时域累积 →
   * 等效 ~12 步/帧×12 帧 ≈ 12 m 采样间距）。窗口越短云层采样越细、低仰角越容易露出蓝天缝隙；越长越容易连片。
   */
  maxDistM: 9000,
  /** 窗口内的远场渐隐起点（占比；WGSL 常量 VC_FADE_START）：最后 14% 的云，散射颜色收敛到 hazeColor（消光不渐隐）。 */
  fadeStart: 0.86,
  /** 环境项：高度混合 mix(ambientBottom, ambientTop, h)；按已走进云内的光学厚度压暗 exp(−ambientDepthK·τ)；
   *  再按形状密度的边缘 / 云芯混合 mix(ambientCore, 1, 1 − sdf)（云芯更暗、边缘透亮 → 起伏层次）。
   *  R5：ambientBottom 0.5 → 0.7、ambientDepthK 0.5 → 0.15、ambientCore 0.45 → 0.5 且改吃侵蚀后密度 dRaw（云芯致密处暗、被侵蚀掏薄的缝隙透亮）——
   *  厚云底不再是「暗灰底」（旧值下 τ = 4 时环境项只剩 e^(−2)·0.45 ≈ 0.06×，全黑，只剩白色斑块有亮度 → 对比极端）。 */
  ambientBottom: 0.7,
  ambientTop: 1.0,
  ambientDepthK: 0.15,
  ambientCore: 0.5,
  /** 远场大气透视（近似）：aerial = (1 − exp(−t / aerialDistM)) × aerialGain，散射源向 hazeColor 靠拢。
   *  R4：接线路开始传页面雾色（晴朗 hazeColor ≈ (0.52,0.62,0.78)，亮度 0.61 = R3 内建缺省 0.30 的两倍）→ aerialGain 1 → 0.6、
   *  aerialDistM 48 km（15 km 处 16%、25 km 处 25% 混向雾色；雾色暗的雷暴 / 雨不变）：权重再大就把 10–25 km 的云整体洗成浅灰白。 */
  aerialDistM: 48000,
  aerialGain: 0.5,
  /**
   * 距离 LOD（R4，F6 地平线碎屑带；WGSL 常量 VC_LOD_START_M / VC_LOD_FULL_M / VC_LOD_ERODE / VC_RENDER_MAX_M）：
   * lod = smoothstep(lodStartM, lodFullM, t)，细节侵蚀量 ×(1 − lodErode·lod)（远处只剩低频形状 → 平滑成团、不出亚像素碎片）；
   * t > renderMaxM（55 km）的样点不再步进（那时颜色已 ≈ hazeColor，停步只是省掉不可见的噪声）。
   * 18 km 起、45 km 满：细节纹理周期 600 m → 细节 texel 18.75 m 在 0.05°/px 下 21 km 处正好 1 px。
   */
  lodStartM: 18000,
  lodFullM: 45000,
  lodErode: 0.9,
  renderMaxM: 55000,
  /**
   * 云盖权重过渡带（R7-A；CPU 算 deckW = smoothstep(deckWLo, deckWHi, coverage) 写进 VcParams.profile3.w，见 {@link deckWeight}）：
   * 取代旧的 `coverage > deckCover(0.8)` 硬分支 —— 所有云盖相关项按 deckW 连续混合，云量跨阈值时天空不再单帧闪变。
   * 0.64 → 0.90：多云（0.45）deckW = 0；雪 0.9 / 阴 0.95 / 雨·雷暴 1.0 → deckW = 1（逐位回到 R6 的云盖式）。
   */
  deckWLo: 0.64,
  deckWHi: 0.90,
  /**
   * 云盖的光照收敛（R5/R7；WGSL 常量 VC_DECK_LIGHT_LOD / VC_DECK_LIT_CAP，按 deckW 连续混入）：云盖光 march 的 lod 下限
   * （细节侵蚀减半 → τL 不再被细碎缺口打成孤立小亮斑）与太阳项软上限（相函数单位：lit → lit / (1 + lit·deckW / cap)）。
   */
  deckLightLod: 0.6,
  deckLitCap: 0.12,
  /**
   * 云盖结构场（R6-B；WGSL 常量 VC_STRUCT_FREQ / LO / HI）：形状纹理按 × deckStructFreq（周期 shapePeriodM / freq ≈ 10.9 km，
   * 团块 2–6 km）、错位切片（WGSL 里字面写 0.71 + 偏移 (0.23, 0.61)）再采一次，base 场过 smoothstep(lo, hi) → S ∈ 0..1
   *（lo / hi = 0.70 / 0.95：base 场分位 中位 0.82、0.9 以上 22% → S 大致铺满 0..1）。
   * 与云量无关、始终起伏：coverage = 1 的雨 / 雷暴也读得出团块。三路同向调制（S = 0 槽 / 间隙；S = 1 致密云团 / 云柱）：
   *   环境项 × mix(deckStructBright 2.2, deckStructDark 0.03, st)；
   *   侵蚀量 × mix(deckStructErodeGap 1.6, deckStructErodeCore 0.55, S)（槽里侵蚀更深 → 团块边缘多孔透光）；
   *   light march 的 τL × mix(deckStructExtGap 0.07, deckStructExtCore 1.3, st)（漫射光透进云层的量：槽亮、云芯 / 云柱暗）；
   *   st = S^deckStructGamma（0.45：中段更暗、亮槽更集中）。
   * 真机（2026-12-25 R6，仰视 RT 回读，64 px 分块）：雷暴 亮度分块标准差 54% / p90÷p50 1.95，雨 48% / 1.79，阴 47% / 1.75，雪 42% / 1.62。
   */
  deckStructFreq: 1.1,
  deckStructLo: 0.70,
  deckStructHi: 0.95,
  deckStructBright: 2.2,
  deckStructDark: 0.03,
  deckStructErodeGap: 1.6,
  deckStructErodeCore: 0.55,
  deckStructExtGap: 0.07,
  deckStructExtCore: 1.3,
  /** 结构场 γ（WGSL 常量 VC_STRUCT_GAMMA）：st = S^γ（1 = 不重映射；> 1 → 更多面积落在暗侧、亮槽更集中）。 */
  deckStructGamma: 0.45,
  /** 云盖不透明（R6-A；WGSL 常量 VC_DECK_BASE / VC_DECK_FLOOR）：层底密度因子地板与侵蚀后密度下限（sdf > 0 处 ≥ floor·min(1, sdf / 0.4)）。 */
  deckBase: 0.55,
  deckFloor: 0.5,
  /** 积雨云塔（R7-B / R9；WGSL 常量 VC_TOWER_DROP / VC_TOWER_LO / VC_TOWER_HI）：对流柱掩码 towerM = smoothstep(towerLo 0.42, towerHi 0.80, S)；
   *  非对流柱区域顶部压低 towerDrop 0.60·(anvil / 0.35)（占层厚 60%：柱间低云盖顶收在 h ≈ 0.38–0.40，柱体顶到塔顶 topHi）。 */
  towerDrop: 0.60,
  towerLo: 0.42,
  towerHi: 0.80,
  /**
   * R9 积雨云真三维单体（全部 tw = anvil / 0.35 门控 → 层云 / 积云 tw = 0 逐位不变；cloudTypeMix 过渡时随 anvil 连续混入）：
   *  云底：rampCb = smoothstep(liftCb, liftCb + cbBaseGrad, h)，liftCb = cbBaseLift·(1 − towerM)（塔基 3.9 km、柱间抬高 ~390 m、软坡 ~312 m 圆拱）；
   *        抬升区下方加性薄纱 cbVeil·tw·(1 − rampCb)（掠射视线保持不透明：远眺 rowT = 0、不漏背景色）；
   *  塔顶：topHi = mix(cbTopLo 0.84, cbTopHi 1.0, dome)，dome = smoothstep(cbDomeLo 0.30, cbDomeHi 0.70, base2)（第二倍频场，1–4 km 团块），
   *        towerFall = 1 − smoothstep(topHi − cbTopSoft 0.12, topHi, h) → 归零处 8.27–9.10 km、密度自 topHi − 0.12（7.64–8.48 km）起落、半密度 topHi − 0.06（7.96–8.79 km）；
   *  砧：anvM = smoothstep(anvilLo 0.25, anvilHi 0.55, S)（足迹比塔宽），anvBand = smoothstep(anvilBot 0.58, anvilTop 0.68, h)·(1 − smoothstep(topHi − anvilTopDrop 0.32, + cbAnvilTopSoft 0.18, h))
   *      → 砧顶面随 dome 起伏、归零在 topHi − 0.14 = 7.54–8.37 km，比同 dome 的塔顶归零处低 0.14 层厚（728 m）；砧下低云盖抬到砧底（lidEnd = mix(endEff, max(endEff, anvilBot), tw·anvM)）；
   *  柱：leak 用 towerLeak 0.6（受光边缘 τL ≲ 1 亮、云芯 τL ≳ 20 暗）；柱内侵蚀 × cbTowerErode 0.7；密度地板只在 h < cbFloorTopLo 0.36 → cbFloorTopHi 0.50 之下保留
   *      （floorW → 云砧 / 塔顶由侵蚀噪声刻成团块状；低云盖仍不透明）；
   *  光照：capEff = mix(deckLitCap 0.12, cbTopCap 0.6, tower·towerM)（对流柱不分高度 0.6；R9 调参把柱底 / 柱顶两个上限都收敛到 0.6 → 合并成一个常数）；
   *        cbCell：柱间盖 cbLidAmb 2.4 → cbLidTop 0.5（0 → cbLidH 0.30, h）；柱底 cbTowerAmb 0.03 → 柱顶 / 砧顶 cbTopAmb 1.0（topF = smoothstep(cbTopLitLo 0.60, cbTopLitHi 0.95, h)）；
   *  银边：rim = tower·deckW·cbRimGain 1.6·max(cosT,0)^cbRimPow 3·e^(−tauL·cbRimK 0.012)·4·towerM·(1−towerM)·sunSide；sunSide = clamp((S − S_ahead)/cbRimSide 0.25, 0, 1)，
   *        S_ahead = vcDeckStruct(p + sunDirL·cbRimProbeM 600 m)（沿太阳射线往前是否出塔足迹 → 只亮向阳侧塔缘；tw > 0 且在塔缘带内才多采 1 次纹理）；
   *  末段渐隐：相机在云层之上（above）时 fade 起点提前到 cbFadeTop 0.55、消光按 smoothstep(0, cbEndFadeLo 0.35, fade) 随散射一起淡出（俯视没有 9 km 截断圆弧）。
   */
  towerLeak: 0.6,
  cbTowerErode: 0.7,
  cbFloorTopLo: 0.36,
  cbFloorTopHi: 0.50,
  cbBaseLift: 0.075,
  cbBaseGrad: 0.06,
  cbVeil: 0.012,
  cbTopSoft: 0.12,
  cbTopLo: 0.84,
  cbTopHi: 1.0,
  cbDomeLo: 0.30,
  cbDomeHi: 0.70,
  anvilLo: 0.25,
  anvilHi: 0.55,
  anvilBot: 0.58,
  anvilTop: 0.68,
  anvilTopDrop: 0.32,
  cbAnvilTopSoft: 0.18,
  cbFadeTop: 0.55,
  cbEndFadeLo: 0.35,
  /** 对流柱（tower·towerM）的太阳项软上限（WGSL 常量 VC_CB_TOP_CAP）：不分高度 0.6（R9 调参时柱底 / 柱顶两个上限都收敛到 0.6 → 合并为一个常数）；柱间盖仍 deckLitCap 0.12。 */
  cbTopCap: 0.6,
  cbLidAmb: 2.4,
  cbLidTop: 0.5,
  cbLidH: 0.30,
  cbTowerAmb: 0.03,
  cbTopAmb: 1.0,
  cbTopLitLo: 0.60,
  cbTopLitHi: 0.95,
  cbRimGain: 1.6,
  cbRimPow: 3.0,
  cbRimK: 0.012,
  cbRimProbeM: 600.0,
  cbRimSide: 0.25,
  /** 云盖色调（R6-B；WGSL 常量 VC_DECK_TONE，乘在太阳 + 环境项上）：中性偏冷的灰（抵消太阳 / 天光的暖色偏）。 */
  deckTone: [0.93, 0.98, 1.07] as const,
  /** 云盖远场雾色混合权重缩放（R6-B；WGSL 常量 VC_DECK_AERIAL_SCALE）：aerial × 0.45 → 云底保留自身灰度与团块结构。 */
  deckAerialScale: 0.45,
  /** 地平线天空辐射量级（每 1 单位 sunIntensity；144 页晴天 5.5 → (0.226,0.352,0.55)，对齐 AtmosphereSky 5° 仰角估算）。 */
  hazePerSun: [0.041, 0.064, 0.1] as const,
  /** 闪电内照亮增益（WGSL 常量 VC_FLASH_GAIN）与云芯压暗系数（VC_FLASH_CORE）：
   *  蓝白发光项 = flash × gain × (0.25 + 0.75·W²) × (1 − flashCore·smoothstep(0.5, 1, sdf)) × (0.5 + 0.5h) × d。
   *  R5：3.0 → 21.0（旧值冻结 flash 0.91 云区只 +67/255 且整层均匀；真机冻结复测：雷暴仰视云区 Δ ≈ +114/255）；R7-C：21 → 18 并加软上限
   *  flashCap（WGSL 常量 VC_FLASH_CAP：flash → flash / (1 + flash / cap)）—— 冻结帧的亮隙不再饱和成纯白，保留暗团层次与蓝白渐变。 */
  flashGain: 18.0,
  flashCore: 0.6,
  flashCap: 1.8,
  /**
   * R9b 积雨云闪电内照亮补偿（WGSL 常量 VC_CB_FLASH_MUL / VC_CB_FLASH_SKEL / VC_CB_FLASH_SDF；主会话探针发现 R9 后回退）：
   *  R9 的云底软坡（rampCb 0 → 1，0.06 × 5200 m = 312 m）、抬升区薄纱（σ·0.015/m：陡视线 τ ≈ 0.5–0.9，吃掉四成透射却不发光）与塔 / 砧顶去密度地板，
   *  让云底前几个 τ 的发射体素密度 d 从 R7 的 0.35–0.55 降到 0.015（薄纱）～0.3（塔基软坡 0.05–0.3）；flash0 ∝ d、发射 ∝ σ·d·flash(d)（软上限前低 d 时 ∝ d²）
   *  → 自然峰值帧 天空/云区增量 ÷ 地面增量 从 R7 的 1.59–1.99 掉到 0.84–0.95。修法（都按 tw = anvil / 0.35 门控，tw = 0 逐位不变）：
   *  ① 发射密度骨架下限：dFlash = mix(d, max(d, cbFlashSkel·clamp(sdf / cbFlashSdf, 0, 1)), tw) —— 薄纱 / 软坡按云体骨架密度 0.3 发光
   *    （cbFlashSdf = cbVeil：薄纱处 clamp = 1；云缘 sdf → 0 处连续收到 0）；
   *  ② flash0 再乘 mix(1.0, cbFlashMul 2.1, tw)：补偿塔 / 砧顶去地板后的密度下降（1.6 时 13 峰 1.54–2.22，dGround 冲到 44.8 的峰掉到 1.54；1.9 时 260 帧 7 峰 1.60–2.09 仍贴线 → 2.1 留余量）。软上限 flashCap 1.8 不变 → 不削波。
   *  真机（2026-12-25）：自然峰值帧 ground 机位 dSky +67.7~+71.7、dGround +31.1~+43.8、比值 1.61–2.18（R7 1.59–1.99）；
   *  冻结 flash 0.91 仰视云区 72.8 → 157.1（+84.3；R7 检查方 0.973 为 +70），p99 185.7 / 最大 230.3 / ≥250 占 0%。
   */
  cbFlashMul: 2.1,
  cbFlashSkel: 0.3,
  cbFlashSdf: 0.012,
  /** 视线光学厚度超过它即停止步进（透射率 < 0.03%；WGSL 常量 VC_TAU_EXIT）。 */
  tauExit: 8.0,
  /**
   * 云影：R = 1 − exp(−τ × shadowExtinctionK)，τ = 沿太阳方向的消光积分（与渲染同一 σ = densityScale × density）。
   * 0.04：实云 σ ≈ 0.03/m、太阳方向路长 1 km → τ ≈ 30 → R ≈ 0.70；2 km → 0.91；薄云缘 τ ≈ 2 → R ≈ 0.08（过渡柔和）。
   * 消费方再乘 shadowIntensity：光照因子 = 1 − R × intensity（与 CloudShader 的 bake 同语义、同量级）。
   */
  shadowExtinctionK: 0.015,
  /**
   * 云影方区几何（R5 / F6）：烘焙方区中心 = 锚点地面点沿太阳方向到云层中面的上投点，
   * 偏移 = 单位水平方向 × s × midAlt，s = |sunDir.xy| / sunDir.z（钳到 shadowMaxSlope；太阳仰角 < 18.4° 时不再增大）。
   * 旧版方区（±4 km）以锚点为中心：144 页太阳方位 225° / 仰角 32°（s = 1.13）→ 上投点偏西南 7.4 km，
   * 可见地形（半径 6.5 km、海拔 0–4.8 km）的上投点落在 e,n ∈ [−13.9, +4.6] km → 大半在方区外 → 地面几乎无影。
   * 生效边长 = max(shadowExtentM, 2·(shadowGroundHalfM + s·shadowTerrainMaxM))：缺省 24576 在 144 页太阳下
   * = 2·(6.5 + 1.13·4.8) = 23.85 km 刚好覆盖；太阳更低时边长自动放大（纹素变粗），上投点始终在方区内。
   */
  shadowGroundHalfM: 6500,
  shadowTerrainMaxM: 4800,
  shadowMaxSlope: 3.0,
  /** 时域：帧间隔上限（秒）、相机基向量点积下限、平移速度阈值（米/秒）与快移时的权重下限、单帧位移上限（米）、累积帧数上限。 */
  historyGapSec: 0.5,
  historyBasisDot: 0.9,
  fastTranslationMs: 30,
  movingAlpha: 0.3,
  /** 单帧位移超过它视为瞬移 / 切机位（未调 resetHistory 也直接作废历史）：50 m/帧 ≈ 3000 m/s @60fps。 */
  teleportStepM: 50,
  historyCountMax: 64,
} as const;

/** 太阳直散射色（线性 RGB；与 144 页首盏平行光 color 同值）。 */
const SUN_TINT: readonly [number, number, number] = [1.0, 0.97, 0.92];
/** 缺省太阳方向（归一化 ECEF，指向太阳）。 */
const DEFAULT_SUN: readonly [number, number, number] = [0.4, 0.5, 0.77];
/** 缺省光照（setLighting 未调用时）：sunIntensity = 144 页晴天的 sky.sunIntensity，ambient = 灯色 × 0.62。 */
const DEFAULT_SUN_INTENSITY = 5.5;
const DEFAULT_AMBIENT: readonly [number, number, number] = [0.62, 0.6014, 0.5704];

/** Rec.709 亮度加权（vec3 或 RGB 三元组）。 */
function lum3(v: ArrayLike<number>): number {
  return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
}
/** 缺省环境光的亮度：环境项天气压缩（lightResponse）的参考（ambientEff = 1 表示晴天原值）。 */
const DEFAULT_AMBIENT_LUM = lum3(DEFAULT_AMBIENT);
const DEG = Math.PI / 180;
type Vec3 = [number, number, number];

/** `stats()` 的返回形状（契约字段 + 三个扩展读数 cloudDarkness / windDirDeg / windSpeedMs）。 */
export interface VolumetricCloudStats {
  readonly coverage: number;
  readonly cloudType: CloudType;
  readonly show: boolean;
  readonly quality: VolumetricCloudQuality;
  readonly steps: number;
  readonly lightSteps: number;
  /** 低分辨率 RT 尺寸（首次 execute 前为 0）。 */
  readonly rayWidth: number;
  readonly rayHeight: number;
  /** 历史里已累积的帧数 n。 */
  readonly frameCount: number;
  /** 下一帧是否会采样历史（首帧 / resize / resetHistory 之后到首次 execute 之前为 false）。 */
  readonly historyValid: boolean;
  /** 云形累计风漂移（局部东 / 北，米；朝风吹方向为正）。 */
  readonly windOffsetM: readonly [number, number];
  readonly bottomM: number;
  readonly topM: number;
  readonly maxDistM: number;
  readonly sunIntensity: number;
  readonly ambient: readonly [number, number, number];
  /** 远场大气透视的目标色读数（setLighting.hazeColor 给了就是它，否则 = sunIntensity × hazePerSun）。 */
  readonly hazeColor: readonly [number, number, number];
  readonly lightningFlash: number;
  /** W6（波 D 轨 B）：云内方位照亮强度（setLightningBolt 的钳制值；0 = 关闭）。 */
  readonly lightningBoltIntensity: number;
  /** W6（波 D 轨 B）：云内方位照亮落点（归一化 ECEF；null = 关闭）。 */
  readonly lightningBoltOriginEcef: readonly [number, number, number] | null;
  /** 扩展读数（WeatherSystem 的基准快照读它们）：云底压暗 0..1 / 吹向（真北起顺时针）/ 风速。 */
  readonly cloudDarkness: number;
  readonly windDirDeg: number;
  readonly windSpeedMs: number;
}

/** 上一帧相机在局部 ENU 的快照（纯旋转重投影 + 平移速度判定用）。 */
interface PrevCam {
  readonly right: Vec3;
  readonly up: Vec3;
  readonly fwd: Vec3;
  readonly pos: Vec3;
  readonly tanX: number;
  readonly tanY: number;
}

/** `_fillFrame` 的产出：本帧结束时要落的状态。 */
interface FrameState {
  /** 本帧相机快照（成为下一帧的 prevCam）。 */
  readonly prev: PrevCam;
  /** 帧末历史里累积的帧数 n。 */
  readonly count: number;
  /** 本帧写入的 RT 下标（ping-pong）。 */
  readonly outIdx: number;
}

function dot3(a: readonly number[], b: readonly number[]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** 必填数值校验：闭区间 [lo, hi] 内的有限数，否则 RangeError（先校验后改状态）。 */
function reqNumber(name: string, v: number, lo: number, hi: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi) {
    throw new RangeError(`VolumetricClouds: ${name} 须为 [${lo}, ${hi}] 内的有限数，收到 ${String(v)}`);
  }
  return v;
}

function reqFinite(name: string, v: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new RangeError(`VolumetricClouds: ${name} 须为有限数，收到 ${String(v)}`);
  }
  return v;
}

/** 三元方向校验并归一化（任意长度；零向量 / 非有限 / 非数组 → RangeError / TypeError）。 */
function normVec3(v: readonly [number, number, number], name: string): Vec3 {
  if (!Array.isArray(v) || v.length !== 3) throw new TypeError(`VolumetricClouds: ${name} 须为 [x, y, z] 三元数组`);
  for (let i = 0; i < 3; i++) reqFinite(`${name}[${i}]`, v[i]);
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!(len > 1e-9)) throw new RangeError(`VolumetricClouds: ${name} 零向量或非法长度`);
  return [v[0] / len, v[1] / len, v[2] / len];
}

/** 世界（归一化 ECEF）方向 → 锚点局部 ENU 单位方向。 */
function toLocalDir(a: readonly number[], east: Vec3, north: Vec3, up: Vec3): Vec3 {
  const x = a[0] * east[0] + a[1] * east[1] + a[2] * east[2];
  const y = a[0] * north[0] + a[1] * north[1] + a[2] * north[2];
  const z = a[0] * up[0] + a[1] * up[1] + a[2] * up[2];
  const len = Math.hypot(x, y, z);
  return len > 1e-12 ? [x / len, y / len, z / len] : [0, 0, 1];
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * VolumetricClouds — 体积云特效（IPass + TargetFormatAware）。契约见文件头与各方法注释。
 * GPU 资源一律在 {@link prepare} 惰性创建（构造函数只校验并存值，不碰 device）；
 * 低分辨率 RT 在首次 execute / resize 后按实际画布尺寸惰性重建。
 */
export class VolumetricClouds implements IPass, TargetFormatAware {
  readonly label = 'VolumetricClouds';
  /** TAA 分层：写线性 HDR 场景 RT，在 TAA resolve 之前。 */
  readonly taaLayer = 'scene' as const;
  /** 显隐（Effect 契约；{@link setShow} 与 `setWeatherState().show` 同步写它）。 */
  show: boolean;
  /** 当前质量档（对外只读；{@link setQuality} 可运行时切换）。 */
  private _quality: VolumetricCloudQuality;
  /** 当前质量档参数（分辨率除数 / 步数 / αmin；{@link setQuality} 换档即换引用）。 */
  private _preset: VolumetricCloudQualityPreset;

  /** 当前质量档（只读；{@link setQuality} 可运行时切换，stats().quality / steps / lightSteps 随之变）。 */
  get quality(): VolumetricCloudQuality {
    return this._quality;
  }

  private readonly _context: Context;
  private readonly _bottomM: number;
  private readonly _topM: number;
  private readonly _maxDistM: number;
  private readonly _shadowExtentM: number;
  private readonly _shadowRes: number;
  private readonly _shadowIntensity: number;
  private readonly _sunGain: number;
  private readonly _ambientGain: number;

  // ── 可变天气状态（setWeatherState / setLighting / setSunDirection 改）──
  private _coverage: number;
  private _cloudType: CloudType;
  /** 云型过渡（setWeatherState.cloudTypeMix；null = 直接用 _cloudType 的剖面）。 */
  private _typeMix: CloudTypeMix | null = null;
  private _darkness = 0;
  private _windDeg: number;
  private _windMs: number;
  private _sun: Vec3;
  private _sunIntensity = DEFAULT_SUN_INTENSITY;
  private _ambient: Vec3 = [DEFAULT_AMBIENT[0], DEFAULT_AMBIENT[1], DEFAULT_AMBIENT[2]];
  /** 远场大气透视目标色的外部覆盖（setLighting.hazeColor）；null = 从未给过 → 生效值 = sunIntensity × hazePerSun。 */
  private _hazeOverride: Vec3 | null = null;
  private _flash = 0;
  /** W6（波 D 轨 B）：云内闪电方位照亮的落点（归一化 ECEF；null = 未启用）与方位强度 0..1（0 = 关闭）。 */
  private _boltOriginEcef: Vec3 | null = null;
  private _boltIntensity = 0;
  /** 天气 / 光照自上一帧后有写入（execute 时把历史混合权重临时抬到 ≥ 0.35，加速收敛）。 */
  private _dirty = true;

  // ── 派生几何（锚点局部 ENU 基；f64）──
  private readonly _up: Vec3 = [0, 0, 1];
  private readonly _east: Vec3 = [1, 0, 0];
  private readonly _north: Vec3 = [0, 1, 0];
  private _surfaceR = 1;
  private _origin: Vec3 = [0, 0, 0];
  private _sunL: Vec3 = [0, 0, 1];

  // ── 运行状态（CPU）──
  private _camera: Camera | null = null;
  private _depthSource: GPUTextureView | (() => GPUTextureView | null) | null = null;
  private _width = 0;
  private _height = 0;
  private _rayW = 0;
  private _rayH = 0;
  private readonly _windShapeM: [number, number] = [0, 0];
  private _detailUpM = 0;
  private _prevTime = -1;
  private _frameIndex = 0;
  private _historyCount = 0;
  private _historyUsable = false;
  private _historyReset = false;
  private _prevCam: PrevCam | null = null;
  private _histIndex = 0;
  private _targetFormat: GPUTextureFormat | null = null;
  private _bgDepthView: GPUTextureView | null = null;
  private _failed = false;
  private _destroyed = false;
  private _warned = false;
  private readonly _params = new Float32Array(VC_PARAMS_UBO_BYTES / 4);
  private readonly _shadowF32 = new Float32Array(CLOUD_SHADOW_PARAMS_UBO_BYTES / 4);

  // ── GPU 资源（destroy 全部释放；见 destroy 源码）──
  private _paramsUBO: GPUBuffer | null = null;
  private _shadowUBO: GPUBuffer | null = null;
  private _shapeTex: GPUTexture | null = null;
  private _detailTex: GPUTexture | null = null;
  private _shadowTex: GPUTexture | null = null;
  private _shadowView: GPUTextureView | null = null;
  private _rayTexA: GPUTexture | null = null;
  private _rayTexB: GPUTexture | null = null;
  private _distTexA: GPUTexture | null = null;
  private _distTexB: GPUTexture | null = null;
  private _rayViewA: GPUTextureView | null = null;
  private _rayViewB: GPUTextureView | null = null;
  private _distViewA: GPUTextureView | null = null;
  private _distViewB: GPUTextureView | null = null;
  private _noiseSampler: GPUSampler | null = null;
  private _shadowSampler: GPUSampler | null = null;
  private _linearSampler: GPUSampler | null = null;
  private _rayPipeline: GPURenderPipeline | null = null;
  private _compositePipeline: GPURenderPipeline | null = null;
  private _shadowPipeline: GPUComputePipeline | null = null;
  private _rayBGL: GPUBindGroupLayout | null = null;
  private _compositeBGL: GPUBindGroupLayout | null = null;
  private _shadowBGL: GPUBindGroupLayout | null = null;
  /** [k] = 以第 k 组 RT 为历史 / 当前结果的绑定组（ping-pong 两套，建一次复用）。 */
  private readonly _rayHistBG: [GPUBindGroup | null, GPUBindGroup | null] = [null, null];
  private readonly _compositeBG: [GPUBindGroup | null, GPUBindGroup | null] = [null, null];
  private _shadowBG: GPUBindGroup | null = null;
  private _cloudShadowSource: CloudShadowSourceBinding | null = null;

  constructor(options: VolumetricCloudsOptions) {
    // ── 1. 全部校验先做完（任何一项非法直接抛错，不建对象、不碰 device）──
    if (options === null || typeof options !== 'object') {
      throw new TypeError('VolumetricClouds: options 须为对象');
    }
    const ctx = options.context;
    if (!ctx || typeof ctx !== 'object' || !ctx.device) {
      throw new TypeError('VolumetricClouds: 缺少 context（WebGPU Context）');
    }
    const center = options.center;
    if (!Array.isArray(center) || center.length !== 2
      || typeof center[0] !== 'number' || !Number.isFinite(center[0])
      || typeof center[1] !== 'number' || !Number.isFinite(center[1]) || center[1] < -90 || center[1] > 90) {
      throw new RangeError(`VolumetricClouds: center 须为 [经度, 纬度]（度；纬度 −90..90），收到 ${String(center)}`);
    }
    const sun = normVec3(options.sunDirection ?? DEFAULT_SUN, 'sunDirection');
    const bottomM = reqNumber('bottomM', options.bottomM ?? 3900, 0, 80000);
    const topM = reqNumber('topM', options.topM ?? 9100, 0, 100000);
    if (topM <= bottomM + 200) {
      throw new RangeError(`VolumetricClouds: topM 须 > bottomM + 200（收到 bottomM=${bottomM}, topM=${topM}）`);
    }
    const coverage = reqNumber('coverage', options.coverage ?? 0.5, 0, 1);
    const cloudType = options.cloudType ?? 'cumulus';
    cloudTypeProfile(cloudType); // 未知云型 → TypeError
    const windDeg = reqFinite('windDirectionDeg', options.windDirectionDeg ?? 0);
    const windMs = reqNumber('windSpeedMs', options.windSpeedMs ?? 9, 0, 500);
    const quality = options.quality ?? 'high';
    if (quality !== 'low' && quality !== 'medium' && quality !== 'high') {
      throw new RangeError(`VolumetricClouds: quality 须为 'low' | 'medium' | 'high'，收到 ${String(quality)}`);
    }
    const shadowExtentM = reqNumber('shadowExtentM', options.shadowExtentM ?? 24576, 256, 1e7);
    const shadowRes = reqNumber('shadowResolution', options.shadowResolution ?? 1024, 8, 8192);
    if (!Number.isInteger(shadowRes) || shadowRes % 8 !== 0) {
      throw new RangeError(`VolumetricClouds: shadowResolution 须为 8 的倍数的整数，收到 ${String(options.shadowResolution)}`);
    }
    const shadowIntensity = reqNumber('shadowIntensity', options.shadowIntensity ?? 0.65, 0, 1);
    const sunGain = reqNumber('sunGain', options.sunGain ?? 1, 0, 1e3);
    const ambientGain = reqNumber('ambientGain', options.ambientGain ?? 1, 0, 1e3);
    const show = options.show ?? true;
    if (typeof show !== 'boolean') throw new TypeError(`VolumetricClouds: show 须为 boolean，收到 ${String(show)}`);

    // ── 2. 赋值 ──
    this._context = ctx;
    this._bottomM = bottomM;
    this._topM = topM;
    this._maxDistM = VC_CALIBRATION.maxDistM;
    this._shadowExtentM = shadowExtentM;
    this._shadowRes = shadowRes;
    this._shadowIntensity = shadowIntensity;
    this._sunGain = sunGain;
    this._ambientGain = ambientGain;
    this._quality = quality;
    this._preset = VOLUMETRIC_CLOUD_QUALITY_PRESET[quality];
    this.show = show;
    this._coverage = coverage;
    this._cloudType = cloudType;
    this._windDeg = windDeg;
    this._windMs = windMs;
    this._sun = sun;

    // ── 3. 派生几何：锚点局部 ENU 基（f64）。注意：这里取的是**真**东北天——
    // east = ẑ × up（极点退化兜底 [1,0,0]）、north = up × east，与 Weather.setWind / 示例 144 页的
    // ENU 同式。CloudLayer._refreshDerived 的 east 写的是 [dir.z, 0, −dir.x]（= ŷ × up，随经度在
    // 切面内转，不是真东）；本模块的 windDirDeg 是真北起顺时针的吹向，必须用真罗盘基。──
    const ground: Vec3 = [0, 0, 0];
    ecefFromLonLatHeight(center[0], center[1], 0, ground);
    const m = Math.hypot(ground[0], ground[1], ground[2]);
    if (!(m > 1e-9)) throw new RangeError('VolumetricClouds: 锚点地面点退化（零向量）');
    const dir: Vec3 = [ground[0] / m, ground[1] / m, ground[2] / m];
    this._surfaceR = m;
    this._origin = [ground[0], ground[1], ground[2]];
    this._up = dir;
    const e: Vec3 = [-dir[1], dir[0], 0];
    const eLen = Math.hypot(e[0], e[1], e[2]);
    this._east = eLen < 1e-6 ? [1, 0, 0] : [e[0] / eLen, e[1] / eLen, e[2] / eLen];
    const u = this._east;
    this._north = [
      dir[1] * u[2] - dir[2] * u[1],
      dir[2] * u[0] - dir[0] * u[2],
      dir[0] * u[1] - dir[1] * u[0],
    ];
    this._refreshSunLocal();
  }
  // ── 公开 API：天气 / 光照写入（只存值 + 标脏；不重建 GPU 对象；全部先校验后改状态）──────────
  // 生命周期约定：destroy() 之后所有写入入口（setWeatherState / setLighting / setSunDirection /
  // setLightningFlash / setShow / resetHistory / setDepthView / updateCamera / resize /
  // setTargetFormat / prepare）一律是**安全空操作**——不抛错（连参数校验也跳过）、不改状态、不碰
  // 已释放对象。理由：页面切换云种类时 WeatherSystem.destroy() 可能晚于云实例销毁（它还会回写
  // 基准天气 / 光照 / 闪电路），不能因此炸掉。

  /**
   * 一次性写入天气状态（`WeatherSystem` 每帧变化时调用）。非法值抛 RangeError / TypeError，且抛错时
   * 对象状态不变。云型变化会丢弃时域历史（形状剖面突变，避免旧历史拖影）。`show` 同步写公开字段
   * `show`（EffectManager 按 `effect.show` 过滤；WeatherSystem 的体积云分支只经本方法下发显隐）。
   * destroy() 之后为空操作。
   */
  setWeatherState(s: VolumetricCloudWeather): void {
    if (this._destroyed) return;
    if (s === null || typeof s !== 'object') throw new TypeError('VolumetricClouds.setWeatherState: 参数须为对象');
    const cover = reqNumber('setWeatherState.cloudCover', s.cloudCover, 0, 1);
    const darkness = reqNumber('setWeatherState.cloudDarkness', s.cloudDarkness, 0, 1);
    const type = s.cloudType;
    cloudTypeProfile(type); // 未知云型 → TypeError
    const windDeg = reqFinite('setWeatherState.windDirDeg', s.windDirDeg);
    const windMs = reqNumber('setWeatherState.windSpeedMs', s.windSpeedMs, 0, 500);
    if (typeof s.show !== 'boolean') {
      throw new TypeError(`VolumetricClouds.setWeatherState: show 须为 boolean，收到 ${String(s.show)}`);
    }
    // 可选云型过渡（R5 / F7）：给了就按 t 在 from / to 两套剖面的全部标量字段间线性插值（t 钳 0..1）；
    // from / to 非法 → TypeError、t 非有限 → RangeError，同样不改状态
    let mix: CloudTypeMix | null = null;
    const mx = s.cloudTypeMix;
    if (mx !== undefined && mx !== null) {
      if (typeof mx !== 'object') throw new TypeError('VolumetricClouds.setWeatherState: cloudTypeMix 须为 { from, to, t }');
      cloudTypeProfile(mx.from);
      cloudTypeProfile(mx.to);
      mix = { from: mx.from, to: mx.to, t: clamp01(reqFinite('setWeatherState.cloudTypeMix.t', mx.t)) };
    }
    // 校验全部通过后才落状态。换云型丢弃时域历史——除非给了 cloudTypeMix（过渡中剖面逐帧插值、连续变化，历史照常累积，
    // 不再在切换点单帧跳变）
    if (mix === null && type !== this._cloudType) {
      this._historyReset = true;
      this._historyUsable = false;
      this._historyCount = 0;
    }
    this._coverage = cover;
    this._darkness = darkness;
    this._cloudType = type;
    this._typeMix = mix;
    this._windDeg = windDeg;
    this._windMs = windMs;
    this.show = s.show;
    this._dirty = true;
  }

  /**
   * 光照写入：`sunIntensity` 与 `AtmosphereSky.sunIntensity` 同量纲（晴天 5.5）；`ambient` = 线性 RGB
   * 天光（晴天 ≈ [0.62, 0.60, 0.57] = 平行光 color × ambientIntensity）。非有限 / 负值抛 RangeError。
   * 可选 `hazeColor`（线性 RGB）= 远场大气透视的目标色（直接当线性雾色用，不再乘任何增益；风暴下传天气雾色，
   * 远云才融进雾里而不是被染成晴空蓝霾）。校验与 ambient 同口径（各通道有限、[0, 1e6]，非法抛 RangeError 且不改状态；
   * 非三元组抛 TypeError）。**省略或传 null** = 保持当前生效值不变（不清、不回落公式）；从未给过时生效值 =
   * 内建缺省 sunIntensity × hazePerSun。当前生效值可从 `stats().hazeColor` 读回（供宿主记基准并在 destroy 时写回）。
   * destroy() 之后为空操作。
   */
  setLighting(l: { sunIntensity: number; ambient: readonly [number, number, number]; hazeColor?: readonly [number, number, number] | null }): void {
    if (this._destroyed) return;
    if (l === null || typeof l !== 'object') throw new TypeError('VolumetricClouds.setLighting: 参数须为对象');
    const sun = reqNumber('setLighting.sunIntensity', l.sunIntensity, 0, 1e6);
    const amb = l.ambient;
    if (!Array.isArray(amb) || amb.length !== 3) throw new TypeError('VolumetricClouds.setLighting: ambient 须为 [r, g, b]');
    const a: Vec3 = [
      reqNumber('setLighting.ambient[0]', amb[0], 0, 1e6),
      reqNumber('setLighting.ambient[1]', amb[1], 0, 1e6),
      reqNumber('setLighting.ambient[2]', amb[2], 0, 1e6),
    ];
    // 可选第三字段：给了（非 undefined / null）就必须是合法的三元组（非法 → 抛错且不改状态，与 ambient 同口径）；
    // undefined / null → 保持当前覆盖值不变（不回落公式）
    let haze: Vec3 | null | undefined;
    const hz = l.hazeColor;
    if (hz !== undefined && hz !== null) {
      if (!Array.isArray(hz) || hz.length !== 3) throw new TypeError('VolumetricClouds.setLighting: hazeColor 须为 [r, g, b]');
      haze = [
        reqNumber('setLighting.hazeColor[0]', hz[0], 0, 1e6),
        reqNumber('setLighting.hazeColor[1]', hz[1], 0, 1e6),
        reqNumber('setLighting.hazeColor[2]', hz[2], 0, 1e6),
      ];
    }
    // 校验全部通过后才落状态
    this._sunIntensity = sun;
    this._ambient = a;
    if (haze !== undefined) this._hazeOverride = haze;
    this._dirty = true;
  }

  /** 太阳方向（归一化 ECEF，指向太阳；任意长度内部归一化；零向量 / 非有限值抛 RangeError，不改状态）。destroy() 之后为空操作。 */
  setSunDirection(d: readonly [number, number, number]): void {
    if (this._destroyed) return;
    const sun = normVec3(d, 'setSunDirection');
    this._sun = sun;
    this._refreshSunLocal();
    this._dirty = true;
  }

  /** 闪电内照亮 0..1（非有限值回 0；越界钳制）。只影响云的内部散射，不是整屏加白。destroy() 之后为空操作。 */
  setLightningFlash(v: number): void {
    if (this._destroyed) return;
    const x = typeof v === 'number' && Number.isFinite(v) ? v : 0;
    this._flash = x < 0 ? 0 : x > 1 ? 1 : x;
  }

  /**
   * W6（波 D 轨 B）：云内闪电的**方位 / 距离**照亮（与 {@link setLightningFlash} 的整层闪亮叠加，互不改写；原方法语义不变）。
   * `originEcef` = 闪电落点的归一化 ECEF 世界坐标（与相机 `position` 同系）；`intensity` = 方位强度（钳到 0..1）。
   * 内部换算到**锚点局部 ENU 米**（与 camPosL 同锚点、f64 口径），写进 VcParams 末尾追加的 `bolt` 槽（@384：
   * xyz = 落点局部 ENU 米，w = 方位强度）。着色器在 `flash0` 处乘权重：
   *   directional = clamp(vc.bolt.w, 0, 1)；atten = base + gain·exp(−(dH / r)²)（dH = 采样点到落点的**水平**米距离 |p.xy − bolt.xy|，
   *   即云塔到雷击通道轴的东 / 北距离 —— 落点在地面、云底在 3900 m，三维距离恒 ≥ ~3.6 km 会让权重近均匀且整体偏暗，故用水平距离）；
   *   flashAtten = select(1.0, mix(1.0, atten, directional) + haloA·ION_GAIN·directional, directional > 0) —— 通道正上方整根云塔显著更亮、水平远侧回落到 base 底光
   *   （E2-R2 终值 base 0.10 / gain 1.55 / r 1600 m：底光过大在 ACES / 软上限压缩下会把远侧也推到高亮、抹平空间对比；r 由 2600 → 1600 让亮区局部化到落点列 ±~1600 m 的云塔，
   *   近 / 远 atten ≈ 16.5×；gain 2.40 曾把通道列云体推成成片近白、细丝无对比度 → 1.55）；
   *   驱动源 boltDrive = max(vc.misc.x, directional)（R2 根因二）：与 {@link setLightningFlash} 的整层标量取大者 ——
   *   直接 `bolt.strike()` 而 legacy 整层为 0 时仍按方位项独立发光；legacy > 0 时两者同源同量级、方位项只做空间再分配；
   *   directional == 0 时 boltDrive ≡ vc.misc.x、权重恒 1.0 → 与旧式逐位一致。
   *   E2-G1：directional > 0 时着色器每像素做一次「光线–折线解析最近距离」（6 条程序化分叉各 SEGMENTS 18 段折线；蓝白细丝 core 42 m /
   *   窄电离晕 halo 280 m × HALO_GAIN 0.28；软限幅 CAP 4.8；电离晕按 ION_GAIN 0.30 加成到 flashAtten——通道两侧回落云体本色；
   *   锯齿频率 f1 8.4–10.3 / f2 18.3–22.4 让主干与分支呈折线锯齿）；发光在跨过命中深度 tHit 的那一步以
   *   Tdis·E'·wStep 并入射线积分（Tdis = exp(−tau·PIERCE)，PIERCE 0.08；不乘 1−exp(−σds)，云隙也发光）；
   *   R3：主循环在 tau > VC_TAU_EXIT 提前 break 时深部 tHit 走不到 → 循环后 hasHit && !hitDone 以退出 tau（tauExit，透射上界）
   *   补一次 Tdis·E' → 通道沿全长可见、向上随 tau 自然渐弱 ——
   *   常量与公式见 `VolumetricCloudShader.ts` 的 VC_DISCHARGE_*（bolt.w == 0 / 未调用 → 逐位同旧；UBO 400 B 布局不变）。
   * `originEcef === null`、强度 ≤ 0 / 非有限、落点非有限或非三元组 → `bolt` 槽全 0（权重恒 1.0 → 与旧式逐位一致；不抛错，
   * 供宿主每帧无条件下发）。只影响云的内部散射发光，不是整屏加白。destroy() 之后为空操作。
   */
  setLightningBolt(originEcef: readonly [number, number, number] | null, intensity: number): void {
    if (this._destroyed) return;
    const x = typeof intensity === 'number' && Number.isFinite(intensity) ? intensity : 0;
    const k = x < 0 ? 0 : x > 1 ? 1 : x;
    if (k <= 0 || originEcef === null || !Array.isArray(originEcef) || originEcef.length !== 3) {
      this._boltOriginEcef = null;
      this._boltIntensity = 0;
      return;
    }
    const ox = originEcef[0], oy = originEcef[1], oz = originEcef[2];
    if (typeof ox !== 'number' || !Number.isFinite(ox) || typeof oy !== 'number' || !Number.isFinite(oy)
      || typeof oz !== 'number' || !Number.isFinite(oz)) {
      this._boltOriginEcef = null;
      this._boltIntensity = 0;
      return;
    }
    this._boltOriginEcef = [ox, oy, oz];
    this._boltIntensity = k;
  }

  /** 显隐（与公开字段 `show` 同步；EffectManager 按 `show` 过滤）。非 boolean 抛 TypeError。destroy() 之后为空操作。 */
  setShow(v: boolean): void {
    if (this._destroyed) return;
    if (typeof v !== 'boolean') throw new TypeError(`VolumetricClouds.setShow: 须为 boolean，收到 ${String(v)}`);
    this.show = v;
  }

  /** 下一帧不采样历史（切机位 / 相机瞬移 / TAA reset 后调用）：下一帧权重 1，并重新开始累积。destroy() 之后为空操作。 */
  resetHistory(): void {
    if (this._destroyed) return;
    this._historyReset = true;
    this._historyUsable = false;
    this._historyCount = 0;
  }

  /**
   * W8（质量档）：运行时切换体积云质量档（不重建云对象 / 不重建管线）。
   *  - `'high'`：分辨率 ÷2、主步 64、光照步 6、αmin 0.08；`'medium'`：÷2、32 / 6 / 0.15；`'low'`：÷4、24 / 4 / 0.35
   *    （取值单一来源 `VOLUMETRIC_CLOUD_QUALITY_PRESET`）。
   *  - 前置条件：非法值（不是 'low' | 'medium' | 'high'）抛 RangeError（先校验后改状态，任何字段不变）；destroy() 后安全空操作。
   *  - 同档幂等：直接 return（不重置历史、不置脏）。
   *  - 换档：`quality` 读数（`stats().quality / steps / lightSteps`）立即变；`_preset` 换成新档 → 每帧 UBO `misc.zw` 从 `_preset` 写入
   *    （主步 / 光照步数下一帧生效）；调用 `resetHistory()`（丢弃旧步数 / 旧分辨率的时域历史，下一帧 α = 1）并置 `_dirty = true`
   *    （加速收敛）。分辨率除数变化（high / medium ↔ low）由下一步 `execute` 内 `_ensureTargets` 按新 `_preset.resolutionDiv`
   *    重建 ray / dist RT 与帧绑定组（`_rayW/_rayH` 不等即重建，旧 RT 销毁）；同除数（high ↔ medium）只换步数 / αmin，纹理与
   *    管线全部复用。管线 / 云影 compute / 噪声纹理与档位无关，无需刷新。
   */
  setQuality(quality: VolumetricCloudQuality): void {
    if (this._destroyed) return;
    if (quality !== 'low' && quality !== 'medium' && quality !== 'high') {
      throw new RangeError(`VolumetricClouds.setQuality: quality 须为 'low' | 'medium' | 'high'，收到 ${String(quality)}`);
    }
    if (quality === this._quality) return; // 同档幂等：不重置历史、不置脏
    this._quality = quality;
    this._preset = VOLUMETRIC_CLOUD_QUALITY_PRESET[quality];
    this.resetHistory(); // 旧分辨率 / 旧步数的历史作废
    this._dirty = true; // 下一帧历史混合权重抬到 ≥ 0.35，加速收敛
  }

  /**
   * 深度剔除源（GBufferPass depth，全分辨率；getter 形式推荐——resize 会重建纹理）。
   * 未调用时 execute 警告一次后跳过绘制（安全闸：无深度剔除的云会盖住地形）。destroy() 之后为空操作。
   */
  setDepthView(source: GPUTextureView | (() => GPUTextureView | null)): void {
    if (this._destroyed) return;
    this._depthSource = source;
    this._warned = false;
  }
  // ── 公开 API：IPass / TargetFormatAware / 接线 getter ─────────────────────────────────────────

  /**
   * 场景目标格式切换：只置空合成管线（写场景 RT 的那条），prepare() 惰性重建；自持 RT 管线
   * （ray / 云影 compute，固定 rgba16float / r16float / rgba8unorm）与格式无关、不重建；
   * 同格式幂等早退（照抄 CloudLayer.setTargetFormat）。
   */
  setTargetFormat(format: GPUTextureFormat): void {
    if (this._failed || this._destroyed || format === (this._targetFormat ?? this._context.preferredFormat)) return;
    this._targetFormat = format;
    this._compositePipeline = null;
  }

  /** 幂等初始化（参数 UBO / 3D 噪声纹理 / 采样器 / 云影纹理 / 三条管线 / 云影绑定）；失败置闸并 console.error。 */
  prepare(): void {
    if (this._failed || this._destroyed) return;
    try {
      this._prepare();
    } catch (e) {
      // execute 每帧重入 prepare：置闸禁用本 pass（AtmosphereSky / CloudLayer 同款）
      this._failed = true;
      console.error(`[${this.label}] 初始化失败，效果已禁用:`, e);
    }
  }

  /** 由 Scene 在 execute 之前注入相机（不在这里做 GPU 写入；全部在 execute 里按帧推进）。destroy() 之后为空操作。 */
  updateCamera(camera: Camera): void {
    if (this._destroyed) return;
    this._camera = camera;
  }

  /** 画布尺寸变化：记录新尺寸并作废时域历史；低分辨率 RT 在下次 execute 惰性重建。destroy() 之后为空操作。 */
  resize(width: number, height: number): void {
    if (this._destroyed) return;
    if (!Number.isFinite(width) || !Number.isFinite(height) || width < 1 || height < 1) return;
    const w = Math.floor(width);
    const h = Math.floor(height);
    if (w === this._width && h === this._height) return;
    this._width = w;
    this._height = h;
    this._historyReset = true;
    this._historyUsable = false;
    this._historyCount = 0;
  }

  /**
   * IPass：每帧执行 云影 compute → 低分辨率时域 raymarch（写 ping-pong ray/dist RT）→ 全分辨率合成
   * 到 `target`（loadOp load，预乘 alpha）。未 setDepthView 时警告一次并整个跳过（安全闸）。
   */
  execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number): void {
    if (this._destroyed) return;
    this.prepare();
    if (this._failed) return;
    if (!this.show) return; // EffectManager 已按 show 过滤；直接调用时同样尊重
    if (!this._rayPipeline || !this._compositePipeline || !this._shadowPipeline) {
      this._warnOnce(`管线未就绪，跳过绘制（先在设备就绪后调用 prepare()）`);
      return;
    }
    const cam = this._camera;
    if (!cam) {
      this._warnOnce('未调用 updateCamera，跳过绘制');
      return;
    }
    const depthView = typeof this._depthSource === 'function' ? this._depthSource() : this._depthSource;
    if (!depthView) {
      this._warnOnce('未调用 setDepthView（GBuffer 深度），跳过绘制：无深度剔除的云会盖住地形。');
      return;
    }
    try {
      this._execute(encoder, target, time, depthView);
    } catch (e) {
      this._failed = true;
      console.error(`[${this.label}] 执行失败，效果已禁用:`, e);
    }
  }

  /**
   * 云影接线资源（接 `scene.cloudShadowSource` / `LightingPass.setCloudShadowSource`）。身份稳定契约：
   * prepare 后同一组对象引用（bind group 缓存键）；prepare 前 / destroy / 失败后为 null。
   */
  get cloudShadowSource(): CloudShadowSourceBinding | null {
    if (this._destroyed || this._failed) return null;
    return this._cloudShadowSource;
  }

  /**
   * 云影消费信息（prepare 前 / destroy 后为 null）。中心（R5 / F6）= 锚点地面点沿太阳方向上投到云层中部高度
   * 的球面点（局部 ENU 偏移 offE / offN）；cloudRadiusNorm = 该中心到地心的距离（归一化）；extentM = 生效边长。
   */
  get cloudShadow(): CloudShadowInfo | null {
    if (this._destroyed || this._failed || !this._shadowView) return null;
    const E = Camera.EARTH_SCALE;
    const reg = this._shadowRegion();
    const rcNorm = this._surfaceR + (this._bottomM + this._topM) * 0.5 / E;
    const ox = (this._east[0] * reg.offE + this._north[0] * reg.offN) / E;
    const oy = (this._east[1] * reg.offE + this._north[1] * reg.offN) / E;
    const oz = (this._east[2] * reg.offE + this._north[2] * reg.offN) / E;
    return {
      view: this._shadowView,
      centerEcef: [this._up[0] * rcNorm + ox, this._up[1] * rcNorm + oy, this._up[2] * rcNorm + oz],
      eastDir: [this._east[0], this._east[1], this._east[2]],
      northDir: [this._north[0], this._north[1], this._north[2]],
      cloudRadiusNorm: reg.rc,
      extentM: reg.extent,
      sunDirection: [this._sun[0], this._sun[1], this._sun[2]],
    };
  }

  /** 运行读数（只读快照；契约字段 + cloudDarkness / windDirDeg / windSpeedMs 扩展读数）。 */
  stats(): Readonly<VolumetricCloudStats> {
    return {
      coverage: this._coverage,
      cloudType: this._cloudType,
      show: this.show,
      quality: this.quality,
      steps: this._preset.steps,
      lightSteps: this._preset.lightSteps,
      rayWidth: this._rayW,
      rayHeight: this._rayH,
      frameCount: this._historyCount,
      historyValid: this._historyUsable && !this._historyReset && !this._destroyed,
      windOffsetM: [this._windShapeM[0], this._windShapeM[1]],
      bottomM: this._bottomM,
      topM: this._topM,
      maxDistM: this._maxDistM,
      sunIntensity: this._sunIntensity,
      ambient: [this._ambient[0], this._ambient[1], this._ambient[2]],
      hazeColor: this._hazeOverride
        ? [this._hazeOverride[0], this._hazeOverride[1], this._hazeOverride[2]]
        : [VC_CALIBRATION.hazePerSun[0] * this._sunIntensity, VC_CALIBRATION.hazePerSun[1] * this._sunIntensity, VC_CALIBRATION.hazePerSun[2] * this._sunIntensity],
      lightningFlash: this._flash,
      lightningBoltIntensity: this._boltIntensity,
      lightningBoltOriginEcef: this._boltOriginEcef === null
        ? null
        : [this._boltOriginEcef[0], this._boltOriginEcef[1], this._boltOriginEcef[2]],
      cloudDarkness: this._darkness,
      windDirDeg: this._windDeg,
      windSpeedMs: this._windMs,
    };
  }

  /** 释放全部 GPU 资源（缓冲 destroy、纹理 destroy、采样器 / 管线 / 绑定组置 null）；之后 getter 返回 null。 */
  destroy(): void {
    if (this._destroyed) return;
    this._destroyed = true;
    this._paramsUBO?.destroy();
    this._shadowUBO?.destroy();
    this._shapeTex?.destroy();
    this._detailTex?.destroy();
    this._shadowTex?.destroy();
    this._rayTexA?.destroy();
    this._rayTexB?.destroy();
    this._distTexA?.destroy();
    this._distTexB?.destroy();
    this._paramsUBO = null;
    this._shadowUBO = null;
    this._shapeTex = null;
    this._detailTex = null;
    this._shadowTex = null;
    this._shadowView = null;
    this._rayTexA = null;
    this._rayTexB = null;
    this._distTexA = null;
    this._distTexB = null;
    this._rayViewA = null;
    this._rayViewB = null;
    this._distViewA = null;
    this._distViewB = null;
    this._noiseSampler = null;
    this._shadowSampler = null;
    this._linearSampler = null;
    this._rayPipeline = null;
    this._compositePipeline = null;
    this._shadowPipeline = null;
    this._rayBGL = null;
    this._compositeBGL = null;
    this._shadowBGL = null;
    this._rayHistBG[0] = null;
    this._rayHistBG[1] = null;
    this._compositeBG[0] = null;
    this._compositeBG[1] = null;
    this._shadowBG = null;
    this._cloudShadowSource = null;
    this._depthSource = null;
    this._camera = null;
    this._prevCam = null;
    // W6（波 D 轨 B）：方位照亮状态复位（destroy 后 setLightningBolt 为空操作）。
    this._boltOriginEcef = null;
    this._boltIntensity = 0;
  }
  // ── 内部 ─────────────────────────────────────────────────────────────────────────────────────

  /** 本帧生效的云型剖面：有 cloudTypeMix 时逐字段插值 from → to（t），否则 = cloudTypeProfile(_cloudType)。 */
  private _profileOf(): CloudTypeProfile {
    const base = cloudTypeProfile(this._cloudType);
    const mx = this._typeMix;
    if (!mx) return base;
    return lerpCloudTypeProfile(cloudTypeProfile(mx.from), cloudTypeProfile(mx.to), mx.t);
  }

  /**
   * 云影方区（烘焙中心偏移 / 生效边长 / 中部球半径；R5 / F6）：云影 compute（VcParams.profile3.yz + blend.z）、
   * 消费方 96 B UBO（planeCenter / params.x）与 {@link cloudShadow} getter 三处共用同一份结果。
   * 中心偏移 = 单位水平太阳方向 × s × midAlt，s = |sunDirL.xy| / sunDirL.z（钳到 shadowMaxSlope）——
   * 即「锚点地面点沿太阳方向上投到云层中部高度 (bottom + top) / 2」的局部 ENU 东 / 北偏移。
   * 生效边长 = max(shadowExtentM, 2·(shadowGroundHalfM + s·shadowTerrainMaxM))（太阳低 → 偏移大 → 方区自动放大）。
   */
  private _shadowRegion(): { offE: number; offN: number; extent: number; rc: number } {
    const E = Camera.EARTH_SCALE;
    const midAlt = (this._bottomM + this._topM) * 0.5;
    const sx = this._sunL[0];
    const sy = this._sunL[1];
    const sz = this._sunL[2];
    const sh = Math.hypot(sx, sy);
    const C = VC_CALIBRATION;
    const s = sz > 1e-3 ? Math.min(sh / sz, C.shadowMaxSlope) : C.shadowMaxSlope;
    const dx = sh > 1e-9 ? sx / sh : 0;
    const dy = sh > 1e-9 ? sy / sh : 0;
    const offE = dx * s * midAlt;
    const offN = dy * s * midAlt;
    const extent = Math.max(this._shadowExtentM, 2 * (C.shadowGroundHalfM + s * C.shadowTerrainMaxM));
    const rcNorm = this._surfaceR + midAlt / E;
    const rc = Math.hypot(rcNorm, offE / E, offN / E);
    return { offE, offN, extent, rc };
  }

  private _warnOnce(msg: string): void {
    if (this._warned) return;
    this._warned = true;
    console.warn(`[${this.label}] ${msg}`);
  }

  /** 太阳方向（ECEF）→ 锚点局部 ENU。 */
  private _refreshSunLocal(): void {
    const s = this._sun;
    this._sunL = [dot3(s, this._east), dot3(s, this._north), dot3(s, this._up)];
  }

  /**
   * 生成并上传一份 3D 噪声纹理（rgba8unorm，带 VC_NOISE_MIP_LEVELS 级盒式 mip）。writeTexture 要求 bytesPerRow
   * 256 对齐：64³ 每行 256 B 恰好贴合；32³ 每行 128 B → 每行尾部补齐到 256 B（补零，不在拷贝宽度内）。
   * mip（R5）：64³ 形状纹理里周期 16 / 32 的 Perlin 只占 4 / 2 个 texel = texel 级抖动；阈值切在高处时它们是孤立的
   * 单 texel 尖峰，三线性插值把它插成直边金字塔（远眺「一排小三角碎片」）。盒式 mip 1 = 2×2×2 平均，着色器按
   * VC_CALIBRATION.shapeLod 采两级之间（mipmapFilter linear）→ 尖峰抹平、团块轮廓圆滑。
   */
  private _createNoise3D(device: GPUDevice, data: Uint8Array, size: number, label: string): GPUTexture {
    const levels = VC_NOISE_MIP_LEVELS;
    const tex = device.createTexture({
      label, size: [size, size, size], dimension: '3d', format: 'rgba8unorm', mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    let src: Uint8Array = data;
    let cur = size;
    for (let level = 0; level < levels; level++) {
      const rowBytes = 256;
      const rowSrc = cur * 4;
      const dst = new Uint8Array(rowBytes * cur * cur);
      for (let z = 0; z < cur; z++) {
        for (let y = 0; y < cur; y++) {
          const s = (z * cur + y) * cur * 4;
          dst.set(src.subarray(s, s + rowSrc), (z * cur + y) * rowBytes);
        }
      }
      device.queue.writeTexture({ texture: tex, mipLevel: level }, dst, { bytesPerRow: rowBytes, rowsPerImage: cur }, [cur, cur, cur]);
      if (level + 1 >= levels) break;
      // 盒式降采样：2×2×2 邻域逐通道平均（四舍五入）
      const half = cur >> 1;
      const out = new Uint8Array(half * half * half * 4);
      for (let z = 0; z < half; z++) {
        for (let y = 0; y < half; y++) {
          for (let x = 0; x < half; x++) {
            const o = ((z * half + y) * half + x) * 4;
            for (let c = 0; c < 4; c++) {
              let sum = 0;
              for (let dz = 0; dz < 2; dz++) {
                for (let dy = 0; dy < 2; dy++) {
                  const base = (((z * 2 + dz) * cur + (y * 2 + dy)) * cur + x * 2) * 4 + c;
                  sum += src[base] + src[base + 4];
                }
              }
              out[o + c] = (sum + 4) >> 3;
            }
          }
        }
      }
      src = out;
      cur = half;
    }
    return tex;
  }

  /** 建与画布无关的资源（幂等；setTargetFormat 后只补建合成管线）。 */
  private _prepare(): void {
    if (this._paramsUBO && this._rayPipeline && this._compositePipeline && this._shadowPipeline
      && this._shadowBG && this._shadowBGL && this._cloudShadowSource) return;
    const device = this._context.device;
    const usage = GPUTextureUsage;
    const paramsUBO = (this._paramsUBO ??= device.createBuffer({
      label: `${this.label}.ParamsUBO`, size: VC_PARAMS_UBO_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
    const shadowUBO = (this._shadowUBO ??= device.createBuffer({
      label: `${this.label}.ShadowUBO`, size: CLOUD_SHADOW_PARAMS_UBO_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
    if (!this._shapeTex || !this._detailTex) {
      const noise = createCloudNoise();
      this._shapeTex ??= this._createNoise3D(device, noise.shape.data, CLOUD_SHAPE_NOISE_SIZE, `${this.label}.Shape3D`);
      this._detailTex ??= this._createNoise3D(device, noise.detail.data, CLOUD_DETAIL_NOISE_SIZE, `${this.label}.Detail3D`);
    }
    const shapeTex = this._shapeTex!;
    const detailTex = this._detailTex!;
    const noiseSampler = (this._noiseSampler ??= device.createSampler({
      label: `${this.label}.NoiseSampler`, magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
      addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat',
    }));
    this._linearSampler ??= device.createSampler({
      label: `${this.label}.LinearSampler`, magFilter: 'linear', minFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    this._shadowSampler ??= device.createSampler({
      label: `${this.label}.ShadowSampler`, magFilter: 'linear', minFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    if (!this._shadowTex) {
      this._shadowTex = device.createTexture({
        label: `${this.label}.ShadowTex`, size: [this._shadowRes, this._shadowRes, 1], format: 'rgba8unorm',
        usage: usage.TEXTURE_BINDING | usage.STORAGE_BINDING | usage.COPY_SRC, // COPY_SRC：诊断回读（不改变渲染语义）
      });
      this._shadowView = this._shadowTex.createView();
    }
    const shadowView = this._shadowView!;
    const shadowSampler = this._shadowSampler!;

    // ── 绑定组布局（ray：0..3 公共 + 4/5 历史；composite：0..4；shadow：0..3 公共 + 4 storage）──
    const rayBGL = (this._rayBGL ??= device.createBindGroupLayout({
      label: `${this.label}.Ray.BGL`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      ],
    }));
    const compositeBGL = (this._compositeBGL ??= device.createBindGroupLayout({
      label: `${this.label}.Composite.BGL`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    }));
    const shadowBGL = (this._shadowBGL ??= device.createBindGroupLayout({
      label: `${this.label}.Shadow.BGL`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
      ],
    }));
    // ── 管线 ──
    // 1. 自持 RT 的 ray pass（固定 rgba16float + r16float，不接 setTargetFormat）
    if (!this._rayPipeline) {
      const module = this._context.createShaderModule(VC_RAY_WGSL, `${this.label}.Ray.Module`);
      this._rayPipeline = device.createRenderPipeline({
        label: `${this.label}.Ray`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [rayBGL] }),
        vertex: { module, entryPoint: VC_VERTEX_ENTRY },
        fragment: { module, entryPoint: VC_RAY_ENTRY, targets: [{ format: 'rgba16float' }, { format: 'r16float' }] },
        primitive: { topology: 'triangle-list' },
      });
    }
    // 2. 写场景 RT 的合成管线（预乘 alpha；格式随 setTargetFormat 重建）
    if (!this._compositePipeline) {
      const module = this._context.createShaderModule(VC_COMPOSITE_WGSL, `${this.label}.Composite.Module`);
      this._compositePipeline = device.createRenderPipeline({
        label: `${this.label}.Composite`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [compositeBGL] }),
        vertex: { module, entryPoint: VC_VERTEX_ENTRY },
        fragment: {
          module,
          entryPoint: VC_COMPOSITE_ENTRY,
          targets: [{
            format: this._targetFormat ?? this._context.preferredFormat,
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }
    // 3. 云影 compute（rgba8unorm storage 写 R；与渲染共用噪声 3D 纹理与采样器）
    if (!this._shadowPipeline) {
      const module = this._context.createShaderModule(VC_SHADOW_WGSL, `${this.label}.Shadow.Module`);
      this._shadowPipeline = device.createComputePipeline({
        label: `${this.label}.Shadow`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [shadowBGL] }),
        compute: { module, entryPoint: VC_SHADOW_ENTRY },
      });
      this._shadowBG = device.createBindGroup({
        label: `${this.label}.Shadow.BG`,
        layout: shadowBGL,
        entries: [
          { binding: 0, resource: { buffer: paramsUBO } },
          { binding: 1, resource: shapeTex.createView() },
          { binding: 2, resource: detailTex.createView() },
          { binding: 3, resource: noiseSampler },
          { binding: 4, resource: shadowView },
        ],
      });
    }
    // 云影接线资源（LightingPass 的 bind group 以身份做缓存键）：prepare 后同一组引用
    this._cloudShadowSource ??= { view: shadowView, ubo: shadowUBO, sampler: shadowSampler };
  }

  /**
   * 低分辨率 RT（rayA/B rgba16float、distA/B r16float）与画面尺寸绑定：尺寸变化即重建并作废历史；
   * 场景深度视图身份变化（G-Buffer resize 重建了 depth view）或 RT 重建后重建帧绑定组。
   */
  private _ensureTargets(w: number, h: number, depthView: GPUTextureView): void {
    const div = this._preset.resolutionDiv;
    const rw = Math.max(1, Math.ceil(w / div));
    const rh = Math.max(1, Math.ceil(h / div));
    if (this._rayW !== rw || this._rayH !== rh || !this._rayTexA || !this._rayTexB
      || !this._distTexA || !this._distTexB) {
      this._rayTexA?.destroy();
      this._rayTexB?.destroy();
      this._distTexA?.destroy();
      this._distTexB?.destroy();
      const device = this._context.device;
      const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC; // COPY_SRC：诊断回读
      const mk = (label: string, format: GPUTextureFormat): GPUTexture =>
        device.createTexture({ label, size: [rw, rh, 1], format, usage });
      this._rayTexA = mk(`${this.label}.RayA`, 'rgba16float');
      this._rayTexB = mk(`${this.label}.RayB`, 'rgba16float');
      this._distTexA = mk(`${this.label}.DistA`, 'r16float');
      this._distTexB = mk(`${this.label}.DistB`, 'r16float');
      this._rayViewA = this._rayTexA.createView();
      this._rayViewB = this._rayTexB.createView();
      this._distViewA = this._distTexA.createView();
      this._distViewB = this._distTexB.createView();
      this._rayW = rw;
      this._rayH = rh;
      this._historyReset = true;
      this._historyUsable = false;
      this._historyCount = 0;
      this._bgDepthView = null; // 强制重建帧绑定组（纹理视图换了）
    }
    if (this._bgDepthView !== depthView || !this._rayHistBG[0] || !this._rayHistBG[1]
      || !this._compositeBG[0] || !this._compositeBG[1]) {
      this._buildFrameBindGroups(depthView);
    }
  }

  /** ping-pong 两套帧绑定组：_rayHistBG[k] 以 RT[k] 为历史；_compositeBG[k] 读 RT[k]。 */
  private _buildFrameBindGroups(depthView: GPUTextureView): void {
    const device = this._context.device;
    const paramsUBO = this._paramsUBO!;
    const linearSampler = this._linearSampler!;
    const rayBGL = this._rayBGL!;
    const compositeBGL = this._compositeBGL!;
    const shapeView = this._shapeTex!.createView();
    const detailView = this._detailTex!.createView();
    const noiseSampler = this._noiseSampler!;
    const makeHist = (ray: GPUTextureView, dist: GPUTextureView): GPUBindGroup => device.createBindGroup({
      label: `${this.label}.Ray.HistBG`,
      layout: rayBGL,
      entries: [
        { binding: 0, resource: { buffer: paramsUBO } },
        { binding: 1, resource: shapeView },
        { binding: 2, resource: detailView },
        { binding: 3, resource: noiseSampler },
        { binding: 4, resource: ray },
        { binding: 5, resource: dist },
      ],
    });
    const makeComposite = (ray: GPUTextureView, dist: GPUTextureView): GPUBindGroup => device.createBindGroup({
      label: `${this.label}.Composite.BG`,
      layout: compositeBGL,
      entries: [
        { binding: 0, resource: { buffer: paramsUBO } },
        { binding: 1, resource: ray },
        { binding: 2, resource: dist },
        { binding: 3, resource: depthView },
        { binding: 4, resource: linearSampler },
      ],
    });
    this._rayHistBG[0] = makeHist(this._rayViewA!, this._distViewA!);
    this._rayHistBG[1] = makeHist(this._rayViewB!, this._distViewB!);
    this._compositeBG[0] = makeComposite(this._rayViewA!, this._distViewA!);
    this._compositeBG[1] = makeComposite(this._rayViewB!, this._distViewB!);
    this._bgDepthView = depthView;
  }

  /** 云影消费方 UBO（96 B；布局单一来源 CloudShader.ts 的 CloudShadowParams，照 CloudLayer._flushUniforms）。 */
  private _writeShadowParams(): void {
    if (!this._shadowUBO) return;
    const s = this._shadowF32;
    const E = Camera.EARTH_SCALE;
    // planeCenter = 云影烘焙方区的中心（锚点沿太阳方向上投到云层中部，R5 / F6），w = 该点到地心的距离（归一化）——
    // 与 VcParams.profile3.yz（compute 的方区中心偏移）/ blend.z（边长）、cloudShadow getter 同出 _shadowRegion()
    const reg = this._shadowRegion();
    const rcNorm = this._surfaceR + (this._bottomM + this._topM) * 0.5 / E;
    const ox = (this._east[0] * reg.offE + this._north[0] * reg.offN) / E;
    const oy = (this._east[1] * reg.offE + this._north[1] * reg.offN) / E;
    const oz = (this._east[2] * reg.offE + this._north[2] * reg.offN) / E;
    s[0] = this._up[0] * rcNorm + ox; s[1] = this._up[1] * rcNorm + oy; s[2] = this._up[2] * rcNorm + oz; s[3] = reg.rc;
    s[4] = this._east[0]; s[5] = this._east[1]; s[6] = this._east[2]; s[7] = 0;
    s[8] = this._north[0]; s[9] = this._north[1]; s[10] = this._north[2]; s[11] = 0;
    s[12] = E / reg.extent;
    s[13] = this._shadowIntensity * cloudShadowStrength(this._darkness); // 影强随云底压暗缩放（雪 / 多云柔影，雨 / 雷暴实影）
    s[14] = this._coverage;
    s[15] = 0;
    s[16] = this._sun[0]; s[17] = this._sun[1]; s[18] = this._sun[2]; s[19] = 0;
    s[20] = this._windShapeM[0] / 1000; s[21] = this._windShapeM[1] / 1000; s[22] = 0; s[23] = 0;
    this._context.writeBuffer(this._shadowUBO, 0, s);
  }

  /**
   * 每帧 CPU 准备：相机（f64）→ 锚点局部 ENU、风漂移推进、历史有效性 / 混合权重 α → 填 VcParams 载荷。
   * 只写 this._params；GPU 上传与命令录制在 {@link _execute}。
   */
  private _fillFrame(cam: Camera, time: number, w: number, h: number): FrameState {
    const E = Camera.EARTH_SCALE;
    // 【矩阵布局】`Matrix4.lookAt` 写的是「行主序排布」的旋转块（values[0..2] = 第 0 行 = 相机 right 的 xyz，
    // values[4..6] = 第 1 行 = up，values[8..10] = 第 2 行 = −forward；见 Matrix4.lookAt 的 v[0]=right.x、v[1]=newUp.x…）。
    // 所以相机基向量是按**列**取：right = (v[0], v[4], v[8])。主会话真机探针（2026-12-25，heading 225° / pitch +30°）
    // 证实按行取会得到转置后的错误方向（整屏射线朝下 → 云层壳永不相交 → 云几乎不出现）。
    const view = cam.viewMatrix.values; // 访问即刷新惰性相机矩阵
    const proj = cam.projectionMatrix.values;
    const pos = cam.position;
    const rx = pos.x - this._origin[0];
    const ry = pos.y - this._origin[1];
    const rz = pos.z - this._origin[2];
    const e = this._east;
    const n = this._north;
    const u = this._up;
    const camL: Vec3 = [
      (rx * e[0] + ry * e[1] + rz * e[2]) * E,
      (rx * n[0] + ry * n[1] + rz * n[2]) * E,
      (rx * u[0] + ry * u[1] + rz * u[2]) * E,
    ];
    const rightL = toLocalDir([view[0], view[4], view[8]], e, n, u);
    const upL = toLocalDir([view[1], view[5], view[9]], e, n, u);
    const fwdL = toLocalDir([-view[2], -view[6], -view[10]], e, n, u);
    const tanX = Math.abs(proj[0]) > 1e-9 ? 1 / proj[0] : 1;
    const tanY = Math.abs(proj[5]) > 1e-9 ? 1 / proj[5] : 1;
    const projA = proj[10];
    const projB = proj[14];

    // ── 时间推进：风漂移 / 细节向上漂移（dt 上限 1 s；帧间隔 > 0.5 s 使历史失效）──
    const prevTime = this._prevTime;
    const dtRaw = prevTime < 0 ? 0 : Math.max(0, time - prevTime);
    const dt = Math.min(dtRaw, 1.0);
    this._prevTime = time;
    this._frameIndex = (this._frameIndex + 1) % 1024; // 抖动相位（mod 1024：f32 下 fract 始终有足够精度）
    const rad = this._windDeg * DEG;
    // 吹向：真北起顺时针（0 = 北、90 = 东）→ 东分量 = sin、北分量 = cos（与 Weather.setWind 同义）
    this._windShapeM[0] += Math.sin(rad) * this._windMs * dt;
    this._windShapeM[1] += Math.cos(rad) * this._windMs * dt;
    this._detailUpM += VC_CALIBRATION.detailUpwardMs * dt;

    // ── 历史有效性（CPU 闸）与混合权重 α = max(1/(n+1), α_min)；快移 / 刚改过天气时抬高 ──
    const prev = this._prevCam;
    let histOk = this._historyUsable && !this._historyReset && prev !== null && dtRaw <= VC_CALIBRATION.historyGapSec;
    if (histOk && prev !== null) {
      if (dot3(fwdL, prev.fwd) < VC_CALIBRATION.historyBasisDot
        || dot3(rightL, prev.right) < VC_CALIBRATION.historyBasisDot
        || dot3(upL, prev.up) < VC_CALIBRATION.historyBasisDot) histOk = false;
    }
    let alpha = 1;
    let count = 1;
    if (histOk && prev !== null) {
      const move = Math.hypot(camL[0] - prev.pos[0], camL[1] - prev.pos[1], camL[2] - prev.pos[2]);
      if (move > VC_CALIBRATION.teleportStepM) {
        histOk = false; // 单帧位移过大 = 瞬移 / 切机位：即使没调 resetHistory 也丢弃历史
      } else {
        const speed = move / Math.max(dtRaw, 1e-3);
        alpha = Math.max(1 / (this._historyCount + 1), this._preset.alphaMin);
        if (speed > VC_CALIBRATION.fastTranslationMs) alpha = Math.max(alpha, VC_CALIBRATION.movingAlpha);
        if (this._dirty) alpha = Math.max(alpha, 0.35); // 天气 / 光照刚改过：加速收敛
        count = Math.min(this._historyCount + 1, VC_CALIBRATION.historyCountMax);
      }
    }
    // ── 打包 VcParams（偏移常量 ↔ WGSL struct；全部 vec4 槽位）──
    const cur: PrevCam = { right: rightL, up: upL, fwd: fwdL, pos: camL, tanX, tanY };
    const pr = histOk && prev ? prev : cur;
    const p = this._params;
    const O = VC_PARAMS_OFFSETS;
    const set4 = (off: number, x: number, y: number, z: number, w: number): void => {
      const i = off >> 2;
      p[i] = x; p[i + 1] = y; p[i + 2] = z; p[i + 3] = w;
    };
    set4(O.camPosL, camL[0], camL[1], camL[2], 0);
    set4(O.camRight, rightL[0], rightL[1], rightL[2], 0);
    set4(O.camUp, upL[0], upL[1], upL[2], 0);
    set4(O.camFwd, fwdL[0], fwdL[1], fwdL[2], 0);
    set4(O.camProj, tanX, tanY, projA, projB);
    set4(O.prevRight, pr.right[0], pr.right[1], pr.right[2], 0);
    set4(O.prevUp, pr.up[0], pr.up[1], pr.up[2], 0);
    set4(O.prevFwd, pr.fwd[0], pr.fwd[1], pr.fwd[2], 0);
    set4(O.prevProj, pr.tanX, pr.tanY, 0, 0);
    const profile = this._profileOf();
    const thr = clamp01(coverageThreshold(this._coverage) + profile.thresholdBias);
    const density = VC_CALIBRATION.densityScale * (1 + VC_CALIBRATION.darknessDensityGain * this._darkness);
    set4(O.shell, this._bottomM, this._topM, this._maxDistM, density);
    set4(O.cover, this._coverage, this._darkness, thr, profile.erode);
    // 风漂移：形状偏移按形状周期取模、细节偏移（1.6 × 风 + 向上漂移）按细节周期取模——噪声可平铺，
    // 取模等价，且 uniform 里的数值不随运行时间增长（f32 精度不流失）
    const wrap = (v: number, m: number): number => ((v % m) + m) % m;
    const shapeP = VC_CALIBRATION.shapePeriodM;
    const detailP = VC_CALIBRATION.detailPeriodM;
    set4(O.windOff,
      wrap(this._windShapeM[0], shapeP), wrap(this._windShapeM[1], shapeP),
      wrap(this._windShapeM[0] * VC_CALIBRATION.detailWindFactor, detailP),
      wrap(this._windShapeM[1] * VC_CALIBRATION.detailWindFactor, detailP));
    set4(O.shapeCfg, 1 / shapeP, 1 / detailP, wrap(this._detailUpM, detailP), VC_CALIBRATION.densityGain);
    set4(O.profile, profile.bottomGrad, profile.topStart, profile.topWeight, profile.anvil);
    set4(O.profile2, profile.topEnd, VC_CALIBRATION.erodeHeightGain, VC_CALIBRATION.shapeVerticalStretch,
      VC_CALIBRATION.lightStepBaseM);
    // 云影方区（R5 / F6）：profile3.yz = 方区中心的东 / 北偏移（compute：planeM = (uv − 0.5)·extent + 偏移）；
    // 与消费方 96 B UBO（planeCenter / EARTH_SCALE / extent）同出 _shadowRegion()
    const shadow = this._shadowRegion();
    set4(O.profile3, profile.bottomLift, shadow.offE, shadow.offN, deckWeight(this._coverage));
    set4(O.sunDirL, this._sunL[0], this._sunL[1], this._sunL[2], 0);
    const C = VC_CALIBRATION;
    const sunK = this._sunIntensity * this._sunGain * C.sunCal
      * Math.pow(this._sunIntensity / C.referenceSunIntensity, C.sunResponse - 1);
    set4(O.sunColor, SUN_TINT[0] * sunK, SUN_TINT[1] * sunK, SUN_TINT[2] * sunK, 0);
    // 环境项：场景 ambient（已含天气 ambientScale）× 天气暗度 × 校准，按 ambientResponse 压缩
    const ambEff = (1 - C.darknessAmbientLoss * this._darkness)
      * Math.max(lum3(this._ambient) / DEFAULT_AMBIENT_LUM, 1e-3);
    const ambK = this._ambientGain * C.ambientCal * Math.pow(ambEff, C.ambientResponse);
    set4(O.ambientCol, this._ambient[0] * ambK, this._ambient[1] * ambK, this._ambient[2] * ambK, C.shapeLod);
    set4(O.phaseCfg, C.phaseG1, C.phaseG2, C.phaseMix, C.lightStepGrowth);
    set4(O.misc, this._flash, this._frameIndex, this._preset.steps, this._preset.lightSteps);
    set4(O.blend, alpha, histOk ? 1 : 0, shadow.extent, C.shadowExtinctionK);
    set4(O.sizes, this._rayW, this._rayH, w, h);
    // 远场大气透视的天光色：外部给了（setLighting.hazeColor，如天气雾色）就用它；否则 = sunIntensity × hazePerSun
    //（与 AtmosphereSky 天光同量级变暗、不受 sunResponse 压缩）
    const hz = this._hazeOverride;
    if (hz) {
      set4(O.hazeColor, hz[0], hz[1], hz[2], 0);
    } else {
      const hp = C.hazePerSun;
      set4(O.hazeColor, hp[0] * this._sunIntensity, hp[1] * this._sunIntensity, hp[2] * this._sunIntensity, 0);
    }
    // W6（波 D 轨 B）：云内闪电方位照亮槽（@384）。落点（归一化 ECEF）→ 锚点局部 ENU 米（与 camPosL 同锚点同 f64 口径：
    // (落点 − 锚点地面点) 投影到东 / 北 / 天基 × EARTH_SCALE）；未设置 / 关闭 → 四元组全 0（bolt.w = 0 → 着色器权重恒 1.0）。
    const bo = this._boltOriginEcef;
    if (bo !== null && this._boltIntensity > 0) {
      const bx = bo[0] - this._origin[0];
      const by = bo[1] - this._origin[1];
      const bz = bo[2] - this._origin[2];
      set4(O.bolt,
        (bx * e[0] + by * e[1] + bz * e[2]) * E,
        (bx * n[0] + by * n[1] + bz * n[2]) * E,
        (bx * u[0] + by * u[1] + bz * u[2]) * E,
        this._boltIntensity);
    } else {
      set4(O.bolt, 0, 0, 0, 0);
    }
    return { prev: cur, count, outIdx: 1 - this._histIndex };
  }

  /** 每帧 GPU 录制：云影 compute → Pass 1（时域 raymarch）→ Pass 2（全分辨率合成）→ 帧末状态。 */
  private _execute(encoder: GPUCommandEncoder, target: GPUTextureView, time: number, depthView: GPUTextureView): void {
    let w = this._width;
    let h = this._height;
    if (!(w > 0 && h > 0)) {
      // Scene 还没转发 resize：按当前 drawing buffer 建并记下（最小 1×1），之后同尺寸 resize 幂等
      w = Math.max(1, Math.floor(this._context.drawingBufferWidth) || 1);
      h = Math.max(1, Math.floor(this._context.drawingBufferHeight) || 1);
      this._width = w;
      this._height = h;
    }
    this._ensureTargets(w, h, depthView);
    const rayPipeline = this._rayPipeline;
    const compositePipeline = this._compositePipeline;
    const shadowPipeline = this._shadowPipeline;
    const shadowBG = this._shadowBG;
    const paramsUBO = this._paramsUBO;
    const histIdx = this._histIndex;
    const outIdx = 1 - histIdx;
    const rayOut = outIdx === 0 ? this._rayViewA : this._rayViewB;
    const distOut = outIdx === 0 ? this._distViewA : this._distViewB;
    const rayBG = this._rayHistBG[histIdx];
    const compBG = this._compositeBG[outIdx];
    if (!rayPipeline || !compositePipeline || !shadowPipeline || !shadowBG || !paramsUBO
      || !rayOut || !distOut || !rayBG || !compBG || !this._camera) {
      this._warnOnce('渲染资源未就绪，跳过绘制');
      return;
    }
    const frame = this._fillFrame(this._camera, time, w, h);
    this._context.writeBuffer(paramsUBO, 0, this._params);
    this._writeShadowParams();

    // ── 1. 云影 compute（每帧一次；与渲染共用同一份密度 WGSL 与参数 UBO）──
    const cpass = encoder.beginComputePass({ label: `${this.label}.Shadow` });
    cpass.setPipeline(shadowPipeline);
    cpass.setBindGroup(0, shadowBG);
    const wg = Math.ceil(this._shadowRes / 8);
    cpass.dispatchWorkgroups(wg, wg);
    cpass.end();

    // ── 2. Pass 1：低分辨率时域 raymarch（历史 = RT[histIdx]，本帧输出 = RT[outIdx]）──
    const p1 = encoder.beginRenderPass({
      label: `${this.label}.Ray`,
      colorAttachments: [
        { view: rayOut, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
        { view: distOut, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      ],
    });
    p1.setPipeline(rayPipeline);
    p1.setBindGroup(0, rayBG);
    p1.draw(3); // 全屏三角形
    p1.end();

    // ── 3. Pass 2：全分辨率合成到场景 RT（loadOp load；预乘 alpha 叠加在已合成场景之上）──
    const p2 = encoder.beginRenderPass({
      label: this.label,
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
    });
    p2.setPipeline(compositePipeline);
    p2.setBindGroup(0, compBG);
    p2.draw(3);
    p2.end();

    // ── 4. 帧末状态：本帧输出成为下一帧的历史 ──
    this._prevCam = frame.prev;
    this._histIndex = frame.outIdx;
    this._historyUsable = true;
    this._historyReset = false;
    this._historyCount = frame.count;
    this._dirty = false;
  }
}
