/**
 * CesiumGPU - Public API Entry Point
 *
 * Mirrors Cesium's top-level namespace exports.
 */
export { Viewer } from './core/Viewer';
export {
  detectQualityPreset,
  tierFromAdapterInfo,
  qualityFromUrl,
  QUALITY_PRESETS,
  weatherQualityFromUrl,
} from './core/QualityTier';
export type { QualityTierName, QualityPreset, WeatherQualityName } from './core/QualityTier';
// 自动画质（第三梯队第 ① 波）：GPU 帧计时（timestamp-query 环形回读）
export { GpuFrameTimer } from './renderer/GpuFrameTimer';
// WebGPU 能力检测与类型化初始化错误（平台鲁棒性 W1）
export { WebGPUInitError, detectWebGPUSupport } from './renderer/webgpuSupport';
export type { WebGPUSupportReason, WebGPUSupportInfo, WebGPUInitErrorCode } from './renderer/webgpuSupport';
// 自动画质：纯逻辑（常量表 / 控制器 / 纯函数）与运行时的结构化类型（页面经 scene.autoQuality.* 使用）
export {
  AUTO_QUALITY_CONSTANTS,
  AutoQualityController,
  autoQualityFromUrl,
  buildQualityLadder,
  computeBudgetMs,
  effectiveDpr,
  medianAtLeast3,
  parseQualityMemory,
  serializeQualityMemory,
  validateSseScale,
} from './core/AutoQuality';
export type {
  AutoQualityConstants,
  AutoQualityDecision,
  AutoQualityDebugSnapshot,
  AutoQualityLadderConfig,
  AutoQualityMemory,
  AutoQualityMetrics,
  AutoQualityOptions,
  AutoQualityScreen,
  AutoQualityTrial,
  FrameSample,
  GpuSample,
  QualityRung,
  QueueSample,
  StepReason,
} from './core/AutoQuality';
export type { AutoQualityFrameInfo, AutoQualityHost } from './scene/AutoQualityRuntime';
export type { SseScaledSource } from './scene/SseScaledSource';
export { ProceduralBaker } from './effect/ProceduralBaker';
export type { ProceduralBakerOptions, BakeOutputs } from './effect/ProceduralBaker';
export { Clock } from './core/Clock';
export { CameraFlightPath } from './scene/CameraFlightPath';
export { ScreenSpaceEventHandler } from './core/ScreenSpaceEventHandler';
export type {
  ScreenSpaceEventType,
  ScreenSpacePosition,
  WheelPosition,
  PinchPosition,
} from './core/ScreenSpaceEventHandler';

// Math
export { CesiumMath } from './math/CesiumMath';
export { Cartesian2 } from './math/Cartesian2';
export { Cartesian3 } from './math/Cartesian3';
export { Cartesian4 } from './math/Cartesian4';
export { Matrix4 } from './math/Matrix4';
export { Transforms } from './math/Transforms';
export { Quaternion } from './math/Quaternion';
export { Ellipsoid } from './math/Ellipsoid';
export { Color } from './math/Color';
export { JulianDate } from './math/JulianDate';
export { Cartographic } from './math/Cartographic';
export { EasingFunction } from './math/EasingFunction';
export { CallbackProperty, resolveProperty, isProperty } from './dataSource/CallbackProperty';
export { HeadingPitchRoll } from './math/HeadingPitchRoll';
export { composeEntityFrameMatrix } from './scene/EntityModelMatrix';
export { CylinderGeometry } from './geometry/CylinderGeometry';
export {
  LabelStyle,
  HorizontalOrigin,
  VerticalOrigin,
  HeightReference,
  billboardAnchorOffset,
  billboardScreenOffset,
  normalizePixelOffset,
  depthTestDisabled,
  applyHeightReference,
} from './dataSource/BillboardStyle';
export type { TerrainHeightSampler, PixelOffsetLike } from './dataSource/BillboardStyle';
export { RenderScheduler } from './core/RenderScheduler';
export { SceneReadiness } from './core/SceneReadiness';
export type {
  SceneReadyOptions,
  SceneReadyResult,
  SceneReadinessSnapshot,
  SceneReadinessSource,
  SceneImageryReadiness,
  SceneTerrainReadiness,
  SceneTilesetsReadiness,
  SceneTaaReadiness,
} from './core/SceneReadiness';
// 销毁诊断（初始化事务化 / 销毁幂等 / 销毁后诊断归零）：纯采集器 + 结构化快照
export { SceneDiagnostics } from './core/SceneDiagnostics';
export type {
  SceneDiagnosticsSource,
  SceneDiagnosticsSnapshot,
  ScenePrimitiveCounts,
} from './core/SceneDiagnostics';
export type { ViewerDiagnosticsSnapshot } from './core/Viewer';
export type { PropertyLike, PropertyOrValue } from './dataSource/CallbackProperty';
export { HermiteSpline, CatmullRomSpline } from './math/Spline';

// Analysis
export { Measure, MeasureCollection } from './analysis/Measure';
export type { MeasureType, MeasureItem } from './analysis/Measure';
// 水深/淹没分析（P1，纯计算不渲染；渲染组合 FloodWater / Entity）
export { FloodAnalysis } from './analysis/FloodAnalysis';
export type { FloodResult, RectangleDeg, FloodAnalysisOptions } from './analysis/FloodAnalysis';

// Draw interaction (T2.5)
export { DrawHandler } from './handler/DrawHandler';
export type { DrawType, DrawEndEvent } from './handler/DrawHandler';

// Scene
export { Scene } from './scene/Scene';
export { Camera } from './scene/Camera';
export { Globe } from './scene/Globe';
export { DirectionalLight } from './scene/DirectionalLight';
export { Primitive, PrimitiveCollection } from './scene/Primitive';
export { EllipsoidGeometry } from './scene/EllipsoidGeometry';
export { HeadingPitchRange } from './scene/HeadingPitchRange';
export { BoundingSphere } from './scene/BoundingSphere';
export { SceneTransforms } from './scene/SceneTransforms';
export type { SceneTransformsScene } from './scene/SceneTransforms';
export { EntityTracker, headingPitchRangeFromCamera } from './scene/EntityTracker';
export { PathHistory, sampleLeadPositions } from './scene/PathHistory';
export type { PathSample } from './scene/PathHistory';
export { composeEntityModelMatrix, resolveMinimumPixelScale } from './scene/EntityModelMatrix';
export { SunPosition } from './scene/SunPosition';

// Geometry (F2b 城市建筑白模批量渲染)
export { ExtrudedGeometry } from './geometry/ExtrudedGeometry';
export type {
  ExtrudedGeometryOptions,
  ExtrudedGeometryBuffers,
  LonLatPoint,
} from './geometry/ExtrudedGeometry';
export { CityBlockBuilder } from './geometry/CityBlockBuilder';
// B2 三维风场箭头场（wind-field/v1 分桶合批渲染）
export { WindArrowGeometry, WIND_ARROW_VERTEX_COUNT, WIND_ARROW_INDEX_COUNT } from './geometry/WindArrowGeometry';
export type { CreateArrowOptions } from './geometry/WindArrowGeometry';
export {
  WindFieldBuilder, buildWindField, windEnuToLonLatAlt, windPlaceLonLatAlt,
} from './geometry/WindFieldBuilder';
export type {
  WindFieldData, WindFieldOrigin, WindFieldArrow, WindFieldStats,
  WindFieldBucket, WindFieldBuilderOptions, WindFieldBuildOptions,
} from './geometry/WindFieldBuilder';
// B2 二期：风场动态粒子流 v1（CPU 平流 + 合批渲染，纯函数层可单测）
export {
  WindParticles,
  mulberry32, createWindSampler, spawnEnu, initParticles,
  advectParticle, stepParticles,
} from './geometry/WindParticles';
export type {
  WindParticlesOptions, WindParticleState, WindParticleBucketGeometry,
  WindBounds, WindSample, WindSampler, StepParticlesOptions, StepParticlesResult,
} from './geometry/WindParticles';
// P3 多图层逐瓦片合成（底图+注记双层渲染缺陷修复）
export {
  CompositeImageryProvider,
  blendSourceOver,
  fetchChildTiles,
} from './imagery/CompositeImageryProvider';
export type { ChildTileResult } from './imagery/CompositeImageryProvider';
export type {
  CityBlockBuilderOptions,
  CityBlockChunk,
} from './geometry/CityBlockBuilder';

// Model loading
export { Model } from './scene/Model';
export { GltfLoader } from './loader/GltfLoader';
// glTF 压缩/扩展资产解码（真实资产兼容 W1）：Draco / meshopt / sparse / 库资产 URL 解析
export { DracoDecoder, configureDracoDecoder } from './loader/DracoDecoder';
export type { DracoDecoderOptions, DecodedDracoPrimitive } from './loader/DracoDecoder';
export { readBufferView } from './loader/BufferViewReader';
export type {
  BufferViewData,
  GltfBufferTableJson,
  GltfMeshoptCompressionExtension,
  GltfBufferViewLike,
  GltfBufferLike,
} from './loader/BufferViewReader';
export { resolveLibAssetUrl } from './loader/libAssetUrl';
export type { LibAssetUrlEnvironment } from './loader/libAssetUrl';
export type { ModelFromGltfOptions, ModelShadingModel } from './scene/Model';
export type { PbrConfig } from './scene/Scene';
export type { PbrMaterialInput } from './scene/Primitive';
export type { ParsedGltfModel, ParsedMeshPrimitive, ParsedMaterial } from './loader/GltfLoader';

// 3D 高斯泼溅（波 2）：模型 / 集合与解码数据布局
export { SplatModel } from './splats/SplatModel';
export { SplatCollection } from './splats/SplatCollection';
export type { SplatModelOptions } from './splats/SplatModel';
export type { SplatSceneHost } from './splats/SplatModel';
export type { SplatData, SplatShDegree } from './splats/SplatData';
// 3D 高斯泼溅分块 LOD / 流送（perf-splat-lod 第二波）：分块层、运行时分区 / 选块 / manifest 纯函数、
// 流送缓存类与相关类型（SplatPass 不进 barrel；scene.splatPass 深路径可达）
export { SplatLayer, SPLAT_LAYER_DEFAULTS } from './splats/SplatLayer';
export type {
  SplatLayerOptions,
  SplatLayerSource,
  SplatLayerManifestSource,
  SplatLayerStats,
  SplatTile,
  SplatTileFetcher,
} from './splats/SplatLayer';
export { mortonEncode, partitionSplatsIntoChunks } from './splats/SplatTiles';
export type {
  SplatBounds,
  SplatChunk,
  SplatPartitionInput,
  SplatPartitionOptions,
  SplatRawDataInput,
  SplatTileDescriptor,
} from './splats/SplatTiles';
export type { SplatRawInput } from './splats/SplatData';
export {
  estimateProjectedRadiusPx,
  extractFrustumPlanes,
  selectSplatTiles,
} from './splats/SplatTileSelector';
export type {
  SplatFrustumPlane,
  SplatFrustumPlanes,
  SplatTileSelection,
  SplatTileSelectionResult,
  SplatTileSelectorOptions,
  SplatViewport,
} from './splats/SplatTileSelector';
export { parseSplatManifest, resolveChunkUrl, serializeSplatManifest } from './splats/SplatManifest';
export type {
  SplatManifest,
  SplatManifestBounds,
  SplatManifestSerializeOptions,
  SplatManifestSource,
  SplatManifestTile,
} from './splats/SplatManifest';
export { LruTileCache } from './splats/SplatTileCache';
export type {
  SplatTileCacheEntry,
  SplatTileCacheOptions,
  SplatTileLoader,
  SplatTileState,
} from './splats/SplatTileCache';
export type { SplatLayerLike } from './splats/SplatCollection';

// Imagery (tile streaming)
export { TileKey } from './imagery/TileKey';
export type { TileRectangle } from './imagery/TileKey';
export type { ImageryProvider } from './imagery/ImageryProvider';
export { rotateSubdomain } from './imagery/ImageryProvider';
export { XyzImageryProvider } from './imagery/XyzImageryProvider';
export type { XyzImageryProviderOptions } from './imagery/XyzImageryProvider';
export { ImageryLayer } from './imagery/ImageryLayer';
export type {
  ImageryLayerCompleteness,
  ImageryLayerOptions,
  ImageryLayerStats,
  ResolvedTileTexture,
} from './imagery/ImageryLayer';
export { ImageryLayerCollection } from './imagery/ImageryLayerCollection';

// GPU picking (T2.3)
export { PickPass } from './picking/PickPass';
export type { PickResult } from './picking/PickPass';

// 合成传感器通道（F3 SensorCam）
export {
  SensorCam,
  SensorRecorder,
  PALETTE_MAP_VERSION,
  DEFAULT_PALETTE,
  SEMANTIC,
  linearizeDepthMeters,
  quatFromFLU,
  stereoRightEyeEcefM,
  decodeSegPixel,
  f32ToBase64,
  defaultEncodeUris,
  buildFrameRecord,
  cameraSensorSnapshot,
  resolveMotionBlurOptions,
  motionBlurSubSampleOffsetS,
  MOTION_BLUR_MAX_SAMPLES,
  SENSOR_CAM_SIZE_MISMATCH_ERROR,
  sensorSizeMismatchError,
} from './sensors/SensorCam';
export type {
  SensorCamParams,
  SensorCamOptions,
  StereoOptions,
  SensorPose,
  SensorFrame,
  SensorFrameMeta,
  PickIdToSemantic,
  FrameRecord,
  EpisodeResult,
  SensorRecorderOptions,
  MotionBlurOptions,
  CameraSensorSnapshot,
  SensorSizeMismatchInfo,
  SensorCaptureError,
} from './sensors/SensorCam';

// Data sources (Entity / GeoJSON)
export { Event } from './dataSource/Event';
export { Entity } from './dataSource/Entity';
export type {
  EntityOptions,
  PointGraphics,
  PolylineGraphics,
  PolygonGraphics,
  PolygonHierarchy,
  LabelGraphics,
  PathGraphics,
  CylinderGraphics,
} from './dataSource/Entity';
export { EntityCollection } from './dataSource/EntityCollection';
export { GeoJsonDataSource } from './dataSource/GeoJsonDataSource';
export type { GeoJsonLoadOptions } from './dataSource/GeoJsonDataSource';
// W9 实时天气数据接入（Open-Meteo → MET Norway → wttr.in；只在显式调用 fetchRealtimeWeather 时联网）
export {
  fetchRealtimeWeather,
  normalizeOpenMeteo,
  normalizeMetNo,
  normalizeWttr,
  weatherStateFromObservation,
  cloudTypeFromObservation,
  describeWeather,
  wmoFromMetNoSymbol,
  wmoFromWwo,
  buildWeatherUrl,
  WeatherCache,
  WEATHER_ATTRIBUTION,
  WEATHER_PROVIDER_ORDER,
  WEATHER_FETCH_TIMEOUT_MS,
  WEATHER_CACHE_GRID_DEG,
  WEATHER_CACHE_TTL_MS,
} from './dataSource/RealtimeWeather';
export type {
  WeatherObservation,
  WeatherObservationFields,
  WeatherProviderId,
  FetchRealtimeWeatherOptions,
  CloudTypeObservation,
} from './dataSource/RealtimeWeather';

// Rendering passes (only the extension point is public — concrete passes
// are internal scene wiring reachable via deep paths if ever needed)
export type { IPass } from './scene/passes/IPass';
// 相机 UBO 布局写入器：自定义 IPass 特效（256B 相机 uniform）的公共依赖
export { CAMERA_UBO_SIZE, writeCameraUniforms } from './renderer/CameraUniforms';

// Effects (T3.1)
export { EffectManager } from './effect/EffectManager';
export type { Effect } from './effect/EffectManager';

// Circle scan effect (T3.3)
export { CircleScan } from './effect/CircleScan';
// P2-6 FlowArrow 流动箭头线（polyline.material = { type: 'flow', ... }）
export { FlowArrowPolyline } from './effect/FlowArrowPolyline';
export {
  flowArrowPhase,
  flowArrowMask,
  buildFlowArrowGeometry,
  FLOW_ARROW_SHAPE,
  FLOW_ARROW_DEFAULTS,
} from './effect/FlowArrowMath';
export type { FlowArrowPolylineMaterial } from './effect/FlowArrowMath';
// P2-7 雾 / 闪电
export { FogEffect, LightningEffect, LIGHTNING_AUTO_STEP_MAX_DT } from './effect/WeatherFx';
export {
  computeFogFactor,
  fogExtinctionFromVisibility,
  computeVisibilityFogFactor,
  FOG_VISIBILITY_ART_FACTOR,
  enuBasisFromNormalizedEcef,
  lightningEnvelope,
  sanitizeFogParams,
  sanitizeLightningParams,
  // W5-D1：雾的太阳内散射（双叶 HG 相函数）与流动噪声（风平流位移）纯函数
  fogDualPhase,
  fogHenyeyGreenstein,
  fogFlowOffsetM,
} from './effect/WeatherMath';
export type { FogParams, LightningParams, WeatherEnuBasis, FogFlowOffsetM } from './effect/WeatherMath';
// W1：端点雾场（FogEffect.setFogFields / WeatherSystem 的过渡混合）与雾的艺术系数
// W2：WEATHER_FOG_SKY_E0_RAD = 天空雾量仰角衰减的缺省尺度（FogEffect.skyVeilE0 缺省值；体积云模式由 WeatherSystem 收紧为 WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD）
export { WEATHER_FOG_ART_FACTOR, WEATHER_FOG_SKY_E0_RAD } from './effect/WeatherMath';
export { WEATHER_FX_FOG_FIELDS } from './shaders/WeatherFxShader';
// W5-D1：雾散射 / 流动追加槽位偏移与相函数 / 噪声常量（FogEffect.setScatter / setFlow 的新槽，旧调用不写它们、全 0）
export {
  WEATHER_FX_SCATTER_OFFSET,
  WEATHER_FX_SUNCOL_OFFSET,
  WEATHER_FX_PHASE_OFFSET,
  WEATHER_FX_FLOW_OFFSET,
  FOG_SCATTER_G1,
  FOG_SCATTER_G2,
  FOG_SCATTER_MIX,
  FOG_SCATTER_PHASE_NORM,
  FOG_NOISE_MAX_AMP,
  FOG_NOISE_SCALES_M,
  FOG_NOISE_WEIGHTS,
  FOG_NOISE_OCTAVE_OFFSETS,
  FOG_NOISE_FADE_LO,
  FOG_NOISE_FADE_HI,
  FOG_NOISE_REF_VIEWPORT_H,
} from './shaders/WeatherFxShader';
export type { WeightedFogField } from './effect/WeatherMath';
export type { FogCameraLike, FogScatter, FogFlow } from './effect/WeatherFx';
export type { CircleScanOptions } from './effect/CircleScan';

// Dynamic wall effect (T3.2, 对齐 EV_DynamicWall)
export { DynamicWall } from './effect/DynamicWall';
export type { DynamicWallOptions } from './effect/DynamicWall';

// Dynamic water surface effect (对齐 EV_DynamicWater / EV_Ocean)
export { DynamicWater } from './effect/DynamicWater';
export type { DynamicWaterOptions } from './effect/DynamicWater';

// 水深/淹没水面特效（P1：水位走 uniform 零重建，片元水深色带）
export { FloodWater } from './effect/FloodWater';
export type { FloodWaterOptions, HeightGridData } from './effect/FloodWater';

// FFT 谱海洋特效（移植 tidewater：JONSWAP 谱 + 多级联 IFFT + Jacobian 泡沫）
export { OceanFFTWater, OCEAN_FFT_SIZE } from './effect/OceanFFTWater';
export type { OceanFFTWaterOptions } from './effect/OceanFFTWater';

// R8 船体平面倒影（镜像相机把船体渲进独立 RT，海面 OceanFFTWater.
// bindBoatReflection 消费其 textureMatrix + alpha mask）
export { BoatReflection } from './effect/BoatReflection';
export type { BoatReflectionOptions, BoatReflectionMeshOptions } from './effect/BoatReflection';

// Track C 体积云层（全屏云场 + 逐帧云影烘焙：地形 LightingPass 组 3 /
// 海面 OceanFFTWater.bindCloudShadow 双通道消费）
export { CloudLayer } from './effect/CloudLayer';
export type { CloudLayerOptions, CloudShadowInfo } from './effect/CloudLayer';
// 天气 W2 体积云：3D Perlin-Worley 形状 + Worley 细节、半分辨率 raymarch + 时域重投影、light march 多重散射、
// 三种云型（积云 / 层云 / 积雨云）、三档质量、逐帧云影；WeatherSystem 的 cloud 选项可直接传它（示例 144 缺省云）。
// VolumetricCloudWeather.cloudTypeMix 引用的 CloudTypeMix、stats() 返回形状 VolumetricCloudStats 与质量档表行类型
// VolumetricCloudQualityPreset 也一并导出（被导出面引用的类型，typedoc 校验需要）。
export { VolumetricClouds, VOLUMETRIC_CLOUD_QUALITY_PRESET } from './effect/VolumetricClouds';
export type {
  VolumetricCloudsOptions,
  VolumetricCloudWeather,
  CloudTypeMix,
  VolumetricCloudQuality,
  VolumetricCloudQualityPreset,
  VolumetricCloudStats,
} from './effect/VolumetricClouds';

// B1 L2 五件套集成层（焦散 / 物理大气 / 泡沫图案 / 船迹波场）
export { OceanCaustics } from './effect/OceanCaustics';
export type { OceanCausticsOptions, FFTDataSource } from './effect/OceanCaustics';
export { CausticsFloor } from './effect/CausticsFloor';
export type { CausticsFloorOptions } from './effect/CausticsFloor';
export { AtmosphereSky } from './effect/AtmosphereSky';
export type { AtmosphereSkyOptions } from './effect/AtmosphereSky';
// Track W 岸线冲刷浅水模拟场（IPass；CausticsFloor.bindSwash 消费其 swashView）
export { SwashField } from './effect/SwashField';
export type { SwashFieldOptions } from './effect/SwashField';
export { FoamPatternTexture } from './effect/FoamPatternTexture';
export type { FoamPatternTextureOptions } from './effect/FoamPatternTexture';
// L96 细丝泡沫贴图（PNG 装载 + 参数表/URL 纯函数，OceanFFTWater.bindFoamFilaments 消费）
export { FoamFilamentsTexture, FOAM_FILAMENTS_PARAMS, resolveTextureUrl } from './effect/FoamFilamentsTexture';
export { WakeField } from './effect/WakeField';
export type { WakeFieldOptions, WakeSource } from './effect/WakeField';
// L4 海洋地基：程序化沙洲高度场（岸线泡沫/湿沙线消费）
export { SeabedHeightField } from './effect/SeabedHeightField';
export type { SeabedHeightOptions } from './effect/SeabedHeightField';

// L4 船首浪喷雾（tidewater BoatSpray 直译裁剪版）
export { BowSpray, computeEmitDemand, sprayGate } from './effect/BowSpray';
export type { BowSprayBoatState, BowSprayOptions } from './effect/BowSpray';

// L5/T4 岸线破碎波喷雾（架构照抄 BowSpray：发射源为破碎带 setBand + 海床吸附）
export { BreakSpray, computeEmitDemand as breakSprayEmitDemand } from './effect/BreakSpray';
export type { BreakSprayBand, BreakSprayOptions } from './effect/BreakSpray';

// L3 水下观感全屏叠加（蓝绿深度雾 + 浮游颗粒 + 焦散缓动）
export { UnderwaterFog } from './effect/UnderwaterFog';
export type { UnderwaterFogOptions } from './effect/UnderwaterFog';
// 归一化 ECEF 单一来源：示例层（96 船体定位）与引擎共用同一换算
export { ecefFromLonLatHeight } from './terrain/TerrainProvider';

// Ground heatmap overlay effect (对齐 EV_Heatmap)
export { HeatmapLayer } from './effect/HeatmapLayer';
export type { HeatmapLayerOptions, HeatPoint, HeatGradientStop } from './effect/HeatmapLayer';

// Particle system (T3.4, 对齐 EV_ParticleSystem)
export { ParticleSystem } from './effect/ParticleSystem';
export type {
  ParticleOptions,
  ParticleMode,
  ParticleOrigin,
  ParticlePreset,
  ParticleColorMode,
} from './effect/ParticleSystem';

// Weather effects (T3.5, 对齐 EV_Rain / EV_Snow)
export { Weather } from './effect/Weather';
export type { WeatherType, WeatherOptions, WeatherArea, WeatherLighting } from './effect/Weather';
// 统一天气系统（W1：状态/预设/插值/净化 + 驱动器；W2：状态里的云型 CloudType 从这里对外导出一次）
export {
  WEATHER_PRESETS,
  WEATHER_PRESET_NAMES,
  lerpWeatherState,
  sanitizeWeatherState,
  cloneWeatherState,
  isWeatherPresetName,
} from './effect/WeatherState';
export type { WeatherPresetName, WeatherState, CloudType } from './effect/WeatherState';
export {
  WeatherSystem,
  weatherGust,
  WEATHER_MAX_DT_SEC,
  WEATHER_DEFAULT_TRANSITION_SEC,
  WEATHER_VOLUME_CLOUD_FOG_SKY_E0_RAD,
  LIGHTNING_INTENSITY_VOLUME_CLOUD,
  // W5-D1 / W6 / D2a：WeatherSystem 按预设查表的驱动表（雾散射增益 / 流动噪声幅度 / GodRays 强度 × 阈值 × 权重倍率）
  FOG_SCATTER_GAIN,
  FOG_FLOW_AMP,
  GOD_RAYS_INTENSITY_SCALE,
  GOD_RAYS_THRESHOLD_SCALE,
  GOD_RAYS_WEIGHT_SCALE,
  GOD_RAYS_SOFT_LIMIT,
  GOD_RAYS_MIN_ELEVATION_SIN,
  // 波 F-E1：froxel 体积雾驱动表（消光增益 / 太阳前向散射系数 / 环境项系数 + 无分层天气的等效标高）
  VOLUMETRIC_FOG_SIGMA_GAIN,
  VOLUMETRIC_FOG_SUN_GAIN,
  VOLUMETRIC_FOG_AMBIENT_GAIN,
  VOLUMETRIC_FOG_UNIFORM_HEIGHT_M,
  // W8：天气质量四档预设表（off / low / medium / high；构造期档，详见 WeatherSystemOptions.quality）
  WEATHER_QUALITY_PRESETS,
} from './effect/WeatherSystem';
export type { WeatherSystemOptions, WeatherQuality, WeatherQualityPreset } from './effect/WeatherSystem';
// W6（波 D 轨 B）：闪电本体（折线 + 分叉 + 多回击时间表；独立 rng；只读深度遮挡）与云内方位照亮入口 VolumetricClouds.setLightningBolt
export {
  LightningBolt,
  createLightningRng,
  buildStrokeSchedule,
  boltStrokeEnvelope,
  lightningBoltFlashLevel,
  generateLightningBolt,
  lightningPolylineLength,
  placeLightningStrike,
  buildLightningBoltInstances,
} from './effect/LightningBolt';
export type {
  LightningBoltOptions,
  LightningStrikeOptions,
  LightningStrikeEvent,
  BoltStrokeKind,
  BoltStroke,
  BoltSchedule,
  LightningPolyline,
  LightningBoltGeometry,
  LightningBoltGenOptions,
  LightningBoltInstanceData,
  BoltCameraLike,
  BoltTerrainSampler,
  BoltTerrainHost,
  LightningPlacementOptions,
  LightningStrikePlacement,
} from './effect/LightningBolt';
// W7（波 D 轨 D）：镜头雨滴（缺省关；采样 scene.sceneColorHistory；强度纯函数）
export {
  LensDroplets,
  lensDropletIntensity,
  lensCameraElevationDot,
  lensSmoothstep,
} from './effect/LensDroplets';
export type {
  LensDropletsOptions,
  LensDropletInput,
  LensDropletsVec3,
  LensDropletsCameraLike,
} from './effect/LensDroplets';
// 波 F-E1：froxel 体积雾（160×90×32 视锥体素；太阳单散射 + Chapman 透过率 + 3D 噪声调密度；独立可选 IPass，缺省不挂载；纯加色或预乘消光两模式）
export { VolumetricFog, froxDistM, froxDsM, volumetricFogPhase } from './effect/VolumetricFog';
export type { VolumetricFogCamera, VolumetricFogFogParams, VolumetricFogSun, VolumetricFogPhase, VolumetricFogWind, VolumetricFogShadowSource } from './effect/VolumetricFog';

// Gimbal video overlay（云台视频流贴地投影，device_osd 遥测驱动）
export { VideoOverlay } from './media/VideoOverlay';
export type { VideoOverlayOptions, VideoOverlayState } from './media/VideoOverlay';
export {
  WGS84_POLAR_RATIO,
  EARTH_SCALE as MEDIA_EARTH_SCALE,
  NDC_TO_UV_Y_SIGN,
  intersectRayEllipsoid,
  computeFootprint,
  buildTextureMatrix,
} from './media/GimbalMath';
export type { GimbalPose, Footprint } from './media/GimbalMath';
export { DeviceOsdParser, lerpGimbal, TelemetryBuffer } from './media/Telemetry';
export type { GimbalState } from './media/Telemetry';
export { MockTelemetrySource, WebSocketTelemetrySource } from './media/TelemetrySource';
export type { TelemetrySource, MockTelemetryOptions } from './media/TelemetrySource';
export {
  HtmlVideoSource,
  CanvasAnimationSource,
  VideoFrameSource,
} from './media/VideoSource';
export type { VideoFrameSurface } from './media/VideoSource';
export { VideoTexture, createVideoSampler } from './media/VideoTexture';
export { drawMockFeed } from './media/MockVideoFeed';
export type { MockFeedStyle } from './media/MockVideoFeed';

// 4K 视频输出（MediaRecorder 画布录制）
export { VideoRecorder } from './media/VideoRecorder';
export type {
  RecordingOptions,
  VideoRecorderHost,
  VideoRecorderState,
} from './media/VideoRecorder';

// Terrain (DEM streaming, Wave1)
export type {
  TerrainProvider,
  TerrainMeshData,
  TerrainTilingScheme,
  WaterMask,
} from './terrain/TerrainProvider';
export { HttpTerrainProviderBase, sampleWaterMask } from './terrain/TerrainProvider';
export { LocalQuantizedMeshProvider } from './terrain/LocalQuantizedMeshProvider';

// P1-H 地形采样（Cesium sampleTerrainMostDetailed 语义）
export { sampleTerrainMostDetailed, sampleTerrain } from './terrain/sampleTerrain';
// P2-8 LERC (ArcGIS Terrain3D) 地形
export { LercTerrainProvider, DEFAULT_LERC_URL } from './terrain/LercTerrainProvider';
export type { LercTerrainProviderOptions } from './terrain/LercTerrainProvider';
export { decodeLerc1 } from './terrain/LercDecoder';
export type { Lerc1Tile } from './terrain/LercDecoder';
export type {
  LocalQuantizedMeshProviderOptions,
} from './terrain/LocalQuantizedMeshProvider';
export { TerrariumProvider } from './terrain/TerrariumProvider';
export type { TerrariumProviderOptions } from './terrain/TerrariumProvider';

// Terrain streaming + height sampling (Wave2-A)
export { TerrainLayer } from './terrain/TerrainLayer';
export type {
  TerrainLayerOptions,
  TerrainLayerStats,
  TerrainRenderTile,
  TerrainTileBounds,
} from './terrain/TerrainLayer';

// 独立后处理管线（P2：Bloom / LensFlare / HDR ToneMapping；2026-12-06 起含 FXAA 抗锯齿）
export { PostProcessManager } from './postprocessing/PostProcessManager';
export {
  defaultPostProcessConfig,
  sanitizeBloomParams,
  sanitizeFxaaParams,
  sanitizeGodRaysParams,
  validatePostProcessConfig,
  BLOOM_LEVELS_MAX,
  BLOOM_LEVELS_MIN,
  FXAA_DEFAULTS,
} from './postprocessing/PostProcessConfig';
export type {
  PostProcessConfig,
  ToneMappingMode,
  BloomParams,
  FxaaParams,
  GodRaysParams,
  LensFlareParams,
} from './postprocessing/PostProcessConfig';
export { RenderTexture } from './renderer/RenderTexture';
export { acesFilmic, reinhard, toneMapFunction } from './postprocessing/ToneMapping';

// 3DTiles 调度与集成层（P3：树遍历 / SSE / LRU / b3dm / Google 数据源）
export { Tileset3D, computeTileSse, shouldRefine } from './tileset/Tileset3D';
export type { Tileset3DOptions, Tileset3DStats } from './tileset/Tileset3D';
export { GoogleTiles3D } from './tileset/GoogleTilesProvider';
export type { GoogleTiles3DOptions } from './tileset/GoogleTilesProvider';
export {
  fetchTilesetJson,
  parseTileset,
  TILESET_EARTH_SCALE,
} from './tileset/TilesetContentLoader';


// P1-E 3DTiles feature 挑拣（b3dm _BATCHID + batchTable）
export {
  Cesium3DTileFeature,
  TilesetPickRegistry,
  tilesetPickRegistry,
  decodePickInstanceId,
  buildTileInstanceIds,
  PICK_INSTANCE_FLAG,
  PICK_INSTANCE_MASK,
} from './tileset/Cesium3DTileFeature';
export type {
  TileNode,
  TileContent,
  TileRefine,
  TileContentKind,
  TileUrlDecorator,
  LoadTilesetOptions,
} from './tileset/TilesetContentLoader';
export { TilesetTileCache } from './tileset/TilesetTileCache';
export type {
  TileCacheEntry,
  TileCacheEntryExtras,
  TilesetTileCacheOptions,
  TilesetTileCacheStats,
} from './tileset/TilesetTileCache';
export { loadTileContent, buildTilePrimitives, applyVertexProcessorToInterleaved } from './tileset/TilesetPrimitive';
export type { BuiltTileContent, TileContentLoader, TilesetVertexProcessor } from './tileset/TilesetPrimitive';
export {
  extractGlb,
  computeGlbOffset,
  parseFeatureTableJson,
  parseRtcCenter,
} from './tileset/B3dmDecoder';
export type { RtcCenter } from './tileset/B3dmDecoder';

// 3D Tiles 真实资产兼容（W1）：pnts / i3dm / cmpt / contents[] / 隐式瓦片 / 点云集合 / b3dm 布局探测
export { PointCloudCollection, PointCloudBatch } from './scene/PointCloudCollection';
export type { PointCloudCenter, PointCloudRecords, PointCloudBatchOptions } from './scene/PointCloudCollection';
export { detectB3dmLayout, readB3dmHeader } from './tileset/B3dmDecoder';
export type { B3dmHeader, B3dmHeaderLayout } from './tileset/B3dmDecoder';
export {
  checkTilesetExtensions,
  expandImplicitSubtree,
  expandSubtreeUrl,
  kindFromTileUri,
  loadSubtree,
} from './tileset/TilesetContentLoader';
export type { ImplicitTileInfo, LoadSubtreeDecodeOptions } from './tileset/TilesetContentLoader';
export { bakeI3dmModel, buildPointCloudRecords, I3DM_MAX_BAKED_VERTICES } from './tileset/TilesetPrimitive';
export type { TileBatchInfo, I3dmBakeResult, TilesetBuildOptions } from './tileset/TilesetPrimitive';
export { parsePnts } from './tileset/PntsDecoder';
export type { PntsTile, PntsColorSource } from './tileset/PntsDecoder';
export type { ExpandedBatchTable, FeatureTableJson, InputBuffer } from './tileset/FeatureTable';
export { parseI3dm } from './tileset/I3dmDecoder';
export type { I3dmTile } from './tileset/I3dmDecoder';
export { parseCmpt, readTileMagic } from './tileset/CmptDecoder';
export type { CompositeInnerTile } from './tileset/CmptDecoder';
export { decodeSubtree } from './tileset/SubtreeDecoder';
export type {
  Subtree,
  Availability,
  AvailabilityJson,
  SubtreeJson,
  SubtreeBuffer,
  SubtreeBufferView,
  SubtreeDecodeOptions,
} from './tileset/SubtreeDecoder';
export {
  expandTileTemplate,
  mortonIndex,
  availabilityIndex,
  childCoordinates,
  childGeometricError,
  deriveBoundingVolume,
  subdivideBoundingVolume,
  subtreeNodeCount,
  childSubtreeCount,
  branchingFactor,
} from './tileset/ImplicitTiling';
export type { SubdivisionScheme, TileCoordinates, BoundingVolume } from './tileset/ImplicitTiling';

// A1 CSSM 级联阴影（太阳方向平行光 3 级联正交阴影）
export { ShadowMap } from './shadow/ShadowMap';
export type { ShadowReceiverBinding } from './shadow/ShadowMap';
export {
  SHADOW_RECEIVER_UBO_SIZE,
  SHADOW_CASCADE_COUNT,
  SHADOW_DEFAULTS,
  SHADOW_LEGACY_DEFAULTS,
  computeCascadeSplitEnds,
  computeLightBasis,
  computeCascadeCorners,
  fitLightOrtho,
} from './shadow/ShadowMap';
export { SHADOW_DEPTH_SHADER, SHADOW_RECEIVER_MODULE } from './shaders/ShadowShader';
export {
  LIGHTING_SHADER_SHADOW,
  LIGHTING_SHADER_SHADOW_HDR,
  injectShadowCore,
} from './shaders/LightingShader';
// 第③波「阴影可用化」的纯数学与 CPU 参考（零依赖：不 import scene / renderer）。两类口径：
//  - 逐步 f32 舍入、与 WGSL 同序的着色器镜像：shadowCasterClipRel / shadowReceiverRelEye /
//    shadowReceiverLookup（caster / receiver 链）；
//  - f64 的纯数学参考：pcssVisibility / cascadeBlendWeight / cssmVogelOffset / cssmIgn。
// 常量 SHADOW_SLOPE_TAN_CLAMP / SHADOW_CASCADE_BLEND_FRACTION / SHADOW_TEXEL_LADDER_* 与着色器里的
// 字面量同值（单测对账）。详见 docs/guides/shadows.md
export {
  SHADOW_BLOCKER_TAPS,
  SHADOW_CASCADE_BLEND_FRACTION,
  SHADOW_PCF_TAPS,
  SHADOW_SLOPE_TAN_CLAMP,
  SHADOW_TEXEL_LADDER_BASE,
  SHADOW_TEXEL_LADDER_STEPS,
  cascadeBlendWeight,
  cssmVogelOffset,
  cssmIgn,
  pcssVisibility,
  shadowCasterClipRel,
  shadowReceiverLookup,
  shadowReceiverRelEye,
} from './shadow/shadowMath';
export type {
  PcssPenumbra,
  ShadowCasterModel,
  ShadowCasterView,
  ShadowReceiverLookup,
} from './shadow/shadowMath';
// 地表深度偏置的接收端反解（第③波第 3 轮）：G-Buffer 把片元实际偏置量编码进位置纹理 w，
// 这里有编码常量 + WGSL 片段 + 逐步 f32 的 CPU 镜像
export {
  SHADOW_GROUND_BIAS_FLAG_MAX,
  SHADOW_GROUND_BIAS_WGSL,
  SHADOW_GROUND_BIAS_W_BASE,
  SHADOW_GROUND_BIAS_W_CLAMP,
  SHADOW_GROUND_BIAS_W_CLAMP_MAX,
  SHADOW_GROUND_BIAS_W_SCALE,
  gbufGroundBiasW,
  shadowGroundBiasStd,
  shadowUndoGroundBiasExact,
  shadowUndoGroundBiasNominal,
} from './shadow/shadowGroundBias';

// ═══════════════════════════════════════════════════════════════════════════
// 对标补齐包（2026-12-04）：以下模块均为原生 TypeScript + WebGPU/WGSL 独立实现
// ═══════════════════════════════════════════════════════════════════════════

// P0-1 WebGPU 3D 体渲染统一底座（光线步进 / 等值面 / 切片 / 体素云）
export {
  VolumeRenderer,
  buildTransferFunctionRGBA,
  packVolumeToR8,
  buildVolumeBoxModelMatrix,
  sampleVolumeTrilinear,
  generateOceanTsdVolume,
  generateRadarEchoVolume,
  generatePlumeVolume,
  generateVoxelCloudVolume,
} from './effect/VolumeRenderer';
export type {
  VolumeRenderMode,
  VolumeBounds,
  VolumeData3D,
  VolumeColorMapName,
  VolumeParams,
  VolumeRendererOptions,
} from './effect/VolumeRenderer';
export { VOLUME_SHADER, VOLUME_UBO_SIZE, VOLUME_UBO_OFFSETS } from './shaders/VolumeShader';

// P0-2a 地形开挖 / 压平 / 土方填挖方 / 地形衍生因子 / 等高线 / 地形夸张
export {
  pointInPolygon2D,
  distanceToPolygonEdgeMeters,
  computePolygonBounds,
  triangulatePolygon2D,
  computePolygonAreaM2,
  buildExcavationMesh,
  TerrainFlattenManager,
  computeCutFill,
  computeTerrainFactors,
  extractContours,
  applyTerrainExaggeration,
} from './analysis/TerrainModification';
export type {
  LonLatCoord,
  TerrainBoundsDeg,
  TerrainHeightSamplerFn,
  ExcavationMeshResult,
  ExcavationOptions,
  TerrainFlattenRegion,
  FlattenedSurfaceMesh,
  CutFillOptions,
  CutFillResult,
  TerrainFactorsResult,
  ContourLevel,
} from './analysis/TerrainModification';

// P0-2b 3D Tiles 压平 / 倾斜模型单体化分类高亮 / 3D 编辑 Gizmo
export {
  TilesetFlattenModifier,
  TilesetClassificationManager,
  TILESET_FLATTEN_WGSL_SNIPPET,
  invertMatrix4Float64,
} from './tileset/TilesetModifier';
export type {
  TilesetFlattenRegion,
  FlattenApplyResult,
  ClassificationVolume,
  ClassificationMesh,
  ClassificationSelectionListener,
} from './tileset/TilesetModifier';
export { TransformGizmo, buildGizmoAxes, pickGizmoAxis } from './handler/TransformGizmo';
export type {
  GizmoMode,
  GizmoAxis,
  GizmoAxesBasis,
  GizmoTransformState,
} from './handler/TransformGizmo';

// P0-3 局部光源 / SSAO / LUT 颜色分级 / 传感器成像后期 / 自动曝光
export {
  PointLight,
  SpotLight,
  RectAreaLight,
  HemisphereLight,
  LocalLightManager,
  LocalLightKind,
  MAX_LOCAL_LIGHTS,
  FLOATS_PER_LOCAL_LIGHT,
  LOCAL_LIGHT_HEADER_FLOATS,
  LOCAL_LIGHT_UBO_FLOATS,
  LOCAL_LIGHT_UBO_BYTES,
  computeDistanceAttenuation,
  evaluateLocalLighting,
  LOCAL_LIGHT_WGSL_MODULE,
} from './scene/LocalLight';
export type { RgbColor, LocalLight } from './scene/LocalLight';
export {
  generateSsaoKernel,
  generateSsaoNoise,
  computeAutoExposure,
  buildColorGradingLut,
  SensorPostEffect,
  SSAO_WGSL,
  SENSOR_POST_WGSL,
} from './postprocessing/ScreenSpaceEffects';
export type {
  PostFilterPreset,
  AutoExposureOptions,
  SensorPostEffectOptions,
} from './postprocessing/ScreenSpaceEffects';

// P1-1 全套态势军标标绘（15 类）+ 编辑 / 变换 / GeoJSON 往返
export {
  MilitaryPlotManager,
  generatePlotGeometry,
  transformControlPoints,
  PLOT_MIN_POINTS,
  ALL_PLOT_TYPES,
} from './handler/MilitaryPlot';
export type {
  LonLat as PlotLonLat,
  MilitaryPlotType,
  PlotGeometry,
  PlotGeometryOptions,
  PlotTransformOptions,
  MilitaryPlotItem,
  MilitaryPlotGeoJsonFeature,
  MilitaryPlotGeoJsonCollection,
} from './handler/MilitaryPlot';

// P1-3a 城市规划空间分析（方位角 / 三角量测 / 通视 / 控高 / 日照 / 开敞度）
export {
  computeBearing,
  computeTriangleMeasure,
  computeLineOfSight,
  computeHeightRestriction,
  computeSunshineAnalysis,
  computeOpenness,
} from './analysis/UrbanAnalysis';
export type {
  GeoPoint3D,
  BearingResult,
  TriangleMeasureResult,
  LineOfSightSample,
  LineOfSightResult,
  BuildingFootprintRecord,
  HeightRestrictionViolation,
  HeightRestrictionResult,
  SunshineOptions,
  SunshinePointResult,
  OpennessOptions,
  OpennessResult,
} from './analysis/UrbanAnalysis';

// P1-2 无人机航测航线规划（正射 / 五向倾斜 / 多架次分块）+ 大疆 WPML 导出
export {
  DRONE_CAMERA_PRESETS,
  computeFootprintAndSpacing,
  planOrthoWayline,
  planObliqueWayline,
  planPartitionedWayline,
  exportWpml,
} from './analysis/DroneWaylinePlanner';
export type {
  DroneCameraSpec,
  FootprintSpacingResult,
  WaylinePoint,
  WaylineMission,
  WaylineLonLat,
  OrthoWaylineOptions,
  ObliqueWaylineOptions,
  PartitionedWaylineOptions,
  WpmlExportOptions,
  WpmlExportResult,
} from './analysis/DroneWaylinePlanner';

// P1-2 真·3D 羽化视频投影融合（Projective Texturing）
export {
  buildProjectorBasis,
  buildProjectiveViewProj,
  projectWorldPointToVideoUv,
  buildFrustumWireframePositions,
  VideoProjectionEffect,
  VIDEO_PROJECTION_WGSL,
} from './media/VideoProjection';
export type {
  VideoProjectorPose,
  VideoUvProjectionResult,
  ProjectorBasis,
  VideoProjectionEffectOptions,
} from './media/VideoProjection';

// P1-3b OGC WMS/WMTS 影像提供器 + 国内底图坐标纠偏（WGS84⇄GCJ-02⇄BD-09）
export {
  WmsImageryProvider,
  WmtsImageryProvider,
  buildWmsTileUrl,
  buildWmtsTileUrl,
  wmtsFormatExtension,
  ChinaBasemapPresets,
  isInChinaBBox,
  wgs84ToGcj02,
  gcj02ToWgs84,
  gcj02ToBd09,
  bd09ToGcj02,
  wgs84ToBd09,
  bd09ToWgs84,
  lonToMercatorX,
  latToMercatorY,
} from './imagery/WmsWmtsProvider';
export type {
  WmsTileUrlOptions,
  WmsImageryProviderOptions,
  WmtsTileUrlOptions,
  WmtsImageryProviderOptions,
} from './imagery/WmsWmtsProvider';

// P1-3b 全球离散格网 DGGS（Geohash / OLC / HexGrid / S2）+ 海量点聚合
export {
  GEOHASH_BASE32,
  OLC_ALPHABET,
  encodeGeohash,
  decodeGeohash,
  geohashPolygon,
  geohashNeighbors,
  encodeOlc,
  decodeOlc,
  olcPolygon,
  hexRadiusMeters,
  lonLatToHexCell,
  hexCellToPolygon,
  hexNeighbors,
  lonLatToS2Cell,
  s2CellToPolygon,
  aggregatePointsToDggs,
} from './dataSource/DggsGrid';
export type {
  DggsSystem,
  GeoBBox,
  GeohashDecoded,
  OlcDecoded,
  S2CellInfo,
  DggsAggregatePoint,
  DggsAggregateCell,
} from './dataSource/DggsGrid';

// P1-3b 二进制 Protobuf Mapbox Vector Tile (MVT v2.1) 零依赖解码器
export { decodeMvt, mvtTileToLonLat } from './dataSource/MvtDecoder';
export type {
  MvtGeomType,
  MvtGeoJsonFeature,
  MvtLayerResult,
  MvtTileResult,
} from './dataSource/MvtDecoder';

// P1-3c 地理大数据空间分析（KDE / IDW / Delaunay / Voronoi / 屏幕网格 / Spiderfy）+ 河道 FlowMap
export {
  METERS_PER_DEG_LAT,
  sampleHeatRamp,
  computeKdeGrid,
  computeIdwGrid,
  buildLiftedSurfaceMesh,
  computeDelaunay,
  computeVoronoi,
  findNearestSite,
  computeScreenGridAggregate,
  computeSpiderfyOffsets,
  generateRiverFlowField,
} from './analysis/SpatialDataViz';
export type {
  GeoBounds,
  WeightedGeoPoint,
  ScalarSample,
  ScalarGrid,
  KdeGridResult,
  IdwGridResult,
  ColorRampFn,
  LiftedSurfaceOptions,
  LiftedSurfaceMesh,
  DelaunayResult,
  VoronoiCell,
  VoronoiResult,
  ScreenPixelPoint,
  ScreenGridCell,
  ScreenGridResult,
  SpiderfyOffset,
  RiverFlowFieldOptions,
  RiverVelocitySample,
  RiverFlowField,
} from './analysis/SpatialDataViz';

// P2-1 WebGPU Compute LBM 格子玻尔兹曼实时 CFD + 确定性刚体工程物理
export { LBM_D2Q9_STEP_WGSL, CFD_SLICE_RENDER_WGSL, CFD_GEO_SLICE_WGSL, cfdMacroStride, cfdMacroBytesPerRow } from './shaders/LbmComputeShader';
export { LbmCpuSolver, CfdWindField } from './effect/CfdWindField';
export type { LbmSolverOptions, LbmMacroscopicField, CfdWindFieldOptions, CfdGeoBounds, CfdObstacleBox } from './effect/CfdWindField';
export { CfdGeoSlice } from './effect/CfdGeoSlice';
export type { CfdGeoSliceOptions } from './effect/CfdGeoSlice';
export {
  RigidBodyWorld,
  createBuildingCollapseScenario,
  createLandslideScenario,
  BridgeLoadSolver,
} from './physics/RigidBodyWorld';
export type {
  RigidBody,
  RigidBodyShape,
  PhysicsWorldStats,
  LocalTerrainFn,
  RigidBodyWorldOptions,
  BuildingCollapseOptions,
  LandslideOptions,
  BridgeVehicle,
  BridgeLoadOptions,
} from './physics/RigidBodyWorld';

// P2-2 多模式相机（第一人称 / FPV 穿越机 / 等轴测 / 双击飞达）
export {
  FirstPersonController,
  FpvDroneController,
  computeIsometricPose,
  computeDoubleClickFlyTarget,
  ISOMETRIC_PITCH_DEG,
} from './scene/CameraModes';
export type {
  GeoCameraPose,
  FirstPersonInput,
  FirstPersonOptions,
  FpvDroneInput,
  FpvDroneOptions,
} from './scene/CameraModes';

// P2-2 三维演示漫游制作引擎（Step + Action 编排 + 工程包导入导出）
export {
  PresentationEngine,
  PRESENTATION_SCHEMA_VERSION,
  migratePresentationProject,
} from './scene/PresentationEngine';
export type {
  PresentationActionType,
  PresentationAction,
  PresentationStep,
  PresentationProject,
  PresentationTickResult,
} from './scene/PresentationEngine';

// P2-2 可复用 GIS UI 控件套件（图层树 / 视角立方体 / 右键菜单 / 时间轴 / 地理气泡 / 区域截图）
export {
  LayerTreeWidget,
  ViewCubeWidget,
  ContextMenuWidget,
  TimelineWidget,
  GeoPopupWidget,
  RegionCaptureWidget,
  captureCanvasRegion,
  VIEW_CUBE_PRESETS,
} from './ui/Widgets';
export type {
  LayerTreeNode,
  ViewCubePreset,
  ContextMenuItem,
  CaptureRect,
} from './ui/Widgets';

// ═══════════════════════════════════════════════════════════════════════════
// 集成债轮（2026-12-04）：局部光源 + SSAO 真实接入 LightingPass
// （scene.localLightingEnabled / scene.ssao.enabled 默认关闭，16 个原管线变体逐字节零回归）
// ═══════════════════════════════════════════════════════════════════════════

// LightingShader 高级变体：组 3 空闲 binding 分配（8 = 局部光 UBO，9/10 = SSAO 纹理/采样器）
export {
  selectLightingShader,
  injectLocalLightCore,
  injectSsaoCore,
  LIGHTING_GROUP3_BINDINGS,
} from './shaders/LightingShader';
export type { LightingAdvancedOptions } from './shaders/LightingShader';

// SSAO（屏幕空间环境光遮蔽）着色器与纯函数：视图变换 / 屏幕投影 / 切线基
export {
  SSAO_AO_WGSL,
  SSAO_DENOISE_WGSL,
  SSAO_CAMERA_STRUCT_WGSL,
  SSAO_DEFAULTS,
  SSAO_RANGE_MULTIPLIER,
  SSAO_KERNEL_SAMPLES,
  SSAO_NOISE_SIZE,
  SSAO_PARAMS_UBO_BYTES,
  SSAO_KERNEL_UBO_BYTES,
  SSAO_DENOISE_PARAMS_UBO_BYTES,
  SSAO_RAW_FORMAT,
  SSAO_AO_FORMAT,
  ssaoViewTransform,
  ssaoProjectToUv,
  ssaoTangentFrame,
} from './shaders/SsaoShader';
export type { Vec3Tuple } from './shaders/SsaoShader';

// SSAO pass（GBuffer 之后、Lighting 之前执行；读 gNormal + gWorldPos，输出带预览标志的 AO 纹理）
export { SsaoPass, createDefaultSsaoSettings } from './scene/passes/SsaoPass';
export type { SsaoBinding, SsaoOptions, SsaoSettings } from './scene/passes/SsaoPass';
export type { SsaoReceiverBinding } from './scene/passes/LightingPass';

// ── TAA（第三梯队第 ② 波）──────────────────────────────────────────────────
// 缺省关闭；开启入口 = scene.taa.enabled（Vue/JS 侧可直接改字段）。
export { TaaController } from './scene/TaaController';
export type {
  TaaSettings, TaaNeighborhood, TaaDebug, TaaStats, TaaCameraSource,
} from './scene/TaaController';
export { TAAPass } from './scene/passes/TAAPass';
export type { TaaFrameViews } from './scene/passes/TAAPass';
export { TAA_SHADER, TAA_PARAMS_OFFSETS, TAA_PARAMS_UBO_SIZE } from './shaders/TAAShader';
export type { CameraJitter } from './renderer/CameraUniforms';
export {
  TAA_JITTER_PHASES, halton, taaJitter, jitterProjection, taaDepthCross,
  taaReprojectReference, taaClipBlendReference, taaMeanWeight,
  TAA_CONTENT_AGE_FLOOR, TAA_CONTENT_AGE_GROWTH, taaContentAgeCap,
  TAA_BOX_MIN_HALF,
} from './scene/taaMath';
export type {
  TaaReprojectInput, TaaReprojectResult, TaaClipBlendSettings,
} from './scene/taaMath';

// 矩形面光源正交基（right / up / 正交化后的法向）
export { rectAreaLightBasis } from './scene/LocalLight';

// ═══════════════════════════════════════════════════════════════════════════
// 集成债轮（2026-12-04）：地形高度修改器接入真实 TerrainLayer
// （terrainLayer.setHeightModifier(fn | null) / refreshHeightModifier(bounds)，null 默认零回归）
// ═══════════════════════════════════════════════════════════════════════════

// 高度修改器组合工具：压平 / 开挖区域 → 单一纯函数修改器；受影响包围盒；夸张修改器
export {
  createModificationHeightModifier,
  collectModifierBounds,
  composeHeightModifiers,
  createExaggerationModifier,
} from './terrain/TerrainHeightModifier';
export type {
  TerrainHeightRegion,
  ModificationHeightModifierOptions,
} from './terrain/TerrainHeightModifier';
export type { TerrainHeightModifier } from './terrain/TerrainLayer';

// 合成 DEM 地形提供器（离线确定性，供示例与测试使用）
export {
  SyntheticTerrainProvider,
  buildSyntheticTile,
  syntheticMountainDem,
  syntheticValleyDem,
  syntheticPlateauDem,
} from './terrain/SyntheticTerrainProvider';
export type {
  SyntheticDemFunction,
  SyntheticTerrainProviderOptions,
} from './terrain/SyntheticTerrainProvider';

// ── 第三轮能力缺口（2026-12-05）────────────────────────────────────────────
// OSGB 直读：OSG 二进制（.osgb）读写 + 几何组装 + 目录约定调度（P0）
export {
  OsgbTileset,
  resolveOsgbTileUrl,
} from './loader/OsgbTilesetProvider';
export type { OsgbFetch, OsgbTilesetOptions, OsgbTilesetStats, OsgbTileNode } from './loader/OsgbTilesetProvider';
export {
  OSGB_MAGIC,
  OSGB_STREAM_VERSION,
  OSGB_DATA_VARIANCE,
  OSGB_PRIMITIVE_MODE,
  OSGB_RANGE_MODE,
  OSGB_CENTER_MODE,
  OsgbError,
  registerOsgbClass,
  isOsgbClassRegistered,
  osgbIsA,
  writeOsgbObject,
  readOsgbObject,
  readNodePath,
  writeNodePath,
} from './loader/OsgbBinary';
export type {
  OsgbVec2, OsgbVec3, OsgbVec4, OsgbQuat, OsgbPlane, OsgbNumericArray,
  OsgbSphere, OsgbImageData, OsgbObject, OsgbProperty, OsgbUserValue, OsgbValue,
  OsgbPropertyType, OsgbPropertySpec, OsgbClassSchema, WriteOsgbOptions,
} from './loader/OsgbBinary';
export {
  parseOsgb,
  extractOsgbScene,
  extractGeometry,
  computeSmoothNormals,
  computeOsgbMeshBounds,
  osgbToNormalized,
  buildPrimitiveFromOsgb,
  loadOsgbTexture,
  defaultOsgbTextureLoader,
  osgbChildren,
  osgbTraverse,
  osgbFindAll,
  osgbFindFirst,
  osgbGet,
  osgbGetNumber,
  osgbGetString,
  osgbGetVec3,
  osgbGetObject,
  osgbGetList,
} from './loader/OsgbData';
export type {
  OsgbNode, OsgbGeometryData, OsgbMaterial, OsgbTextureRef, OsgbMeshEntry,
  OsgbLodInfo, OsgbScene, OsgbBoundsMeters, OsgbTextureLoader, BuildPrimitiveOptions,
} from './loader/OsgbData';
export {
  osgbObject,
  createGeometryObject,
  createGeode,
  createMatrixTransform,
  createGroup,
  createMaterial,
  createTexture2D,
  createStateSet,
  createPagedLOD,
  enuToEcefMatrix,
  createSampleOsgbTileset,
} from './loader/OsgbWriter';
export type {
  OsgbGeometryInput, OsgbMaterialInput, OsgbImageInput, OsgbPagedLodInput,
  SampleOsgbOptions, SampleTexture, SampleOsgbTileset,
} from './loader/OsgbWriter';

// 缓冲区 / 可视域 / 天际线空间分析（P0 + P1）
export {
  bufferPoint,
  bufferLine,
  bufferPolygon,
  unionBuffered,
  dissolveBuffers,
  ringAreaM2,
  simplifyRing,
} from './analysis/BufferAnalysis';
export type { LonLat as BufferLonLat, BufferPolygon, BufferOptions, BufferLineOptions, BufferRingInput } from './analysis/BufferAnalysis';
export { computeViewshed, buildViewshedMesh } from './analysis/ViewshedAnalysis';
export type {
  ViewshedObserver, ViewshedOptions, ViewshedGrid, ViewshedResult,
  ViewshedMeshPart, ViewshedMesh,
} from './analysis/ViewshedAnalysis';
export { computeSkyline, compareSkyline, makeFlatSkyline, buildSkylineOverlay } from './analysis/SkylineAnalysis';
export type {
  SkylineObserver, SkylineProfile, SkylineResult, SkylineOptions,
  SkylineComparison, SkylineOverlayStyle, SkylineOverlay,
} from './analysis/SkylineAnalysis';

// 卫星轨道 / 星下点推演（P0）：原创开普勒 + J2，无第三方依赖
export {
  EARTH_MU_KM3_S2,
  EARTH_RADIUS_KM,
  EARTH_J2,
  J2000_UNIX_MS,
  j2000SecFromMs,
  msFromJ2000Sec,
  julianDateFromMs,
  julianDateFromJ2000Sec,
  gmstRad,
  meanMotionRadPerSec,
  orbitalPeriodSec,
  solveKeplerEquation,
  j2SecularRates,
  secularElements,
  propagateKepler,
  eciToEcef,
  ecefKmFromLonLatHeight,
  ecefToLonLatHeight,
  sunDirectionEci,
  computeSunlit,
  sampleSatellite,
  groundTrack,
  lookAngles,
  nextPasses,
  tleChecksum,
  tleLineChecksumValid,
  tleToElements,
} from './analysis/SatelliteOrbit';
export type {
  Vec3Km, OrbitalElements, EciState, LlaSample, GroundTrack, SatellitePass,
  LookAngles, TleElements, SatelliteSample, PropagateOptions,
} from './analysis/SatelliteOrbit';

// 百万级 GPU 散点（quad instancing）/ 结构熵光晕描边 / 林火蔓延 CA（P1）
export {
  PointBatchGeometry,
  packPointColor,
  unpackPointColor,
  pointSizePx,
  POINT_BATCH_WGSL,
  POINT_BATCH_INSTANCE_BYTES,
  POINT_BATCH_UNIFORM_BYTES,
} from './geometry/PointBatchGeometry';
export type { PointBatchOptions } from './geometry/PointBatchGeometry';
export {
  OutlineHaloPass,
  computeStructureEntropy,
  normalOctantBin,
  shannonEntropyBits,
  OUTLINE_HALO_WGSL,
  OUTLINE_HALO_UNIFORM_BYTES,
} from './postprocessing/OutlineHaloPass';
export type { OutlineHaloOptions, GBufferTextureSource, GBufferViews } from './postprocessing/OutlineHaloPass';
export {
  FireSpreadCA,
  rothermelSpreadRate,
  createFireMesh,
  firePaletteRgba8,
  firePaletteSlot,
  FIRE_PALETTE,
  FIRE_INTACT,
  FIRE_BURNING,
  FIRE_BURNED,
} from './analysis/FireSpreadCA';
export type {
  RothermelRateInput, FireSpreadCAOptions, FireCellState, FireStats,
  FireMeshBounds, FireGridSource, FireMeshOptions, FireMesh,
} from './analysis/FireSpreadCA';

// ── 第四轮能力缺口（2026-12-05）────────────────────────────────────────────
// Widgets 扩展：罗盘 / 刻度条罗盘 / 比例尺 / 位置栏 / 缩放控制器 / 加载遮罩 / 提示 / 卷帘 / 鹰眼 / 导览录制
export {
  CompassWidget, CompassBarWidget, ScaleBarWidget, LocationBarWidget, ZoomControllerWidget,
  LoadingMaskWidget, TooltipWidget, LayerSwipeWidget, HawkEyeWidget, TourRecorderWidget,
  COMPASS16, headingToCompass16, formatScaleBar, groundResolutionM, formatLonLat, formatHeight,
  mouseToNdc, mouseToLonLat, interpolateCameraPath, serializeTour, parseTour,
  cameraPoseOf, orientationOf, normalizeHeadingDeg, normalizeLon,
  geodeticEastNorthUp, orthoProject, viewFootprint, niceGridStepDeg,
} from './ui/WidgetsExt';
export { ecefToLonLatHeight as ecefToLonLatHeightGeodetic } from './ui/WidgetsExt';
export type {
  LonLat as WidgetLonLat, LonLatHeight, OrientationRad, GeodeticPose, CameraPose,
  ScaleBarSpec, LocationBarState, HawkEyeMode, TourState, EnuFrame as WidgetEnuFrame,
} from './ui/WidgetsExt';

// 水文 D8 / 山脊山谷 / GNSS 位移预警 / 加权叠加 / 栅格贴地网格
export {
  D8_DX, D8_DY, D8_OPP,
  fillDepressions,
  computeFlowDirectionD8OnFilled,
  computeFlowDirectionD8,
  flowTopologicalOrder,
  computeFlowAccumulation,
  computeFlowLength,
  computeWatershed,
  traceMainStem,
  computeSlope,
  computeTopographicWetnessIndex,
  vectorizeMask,
  cellToLonLat,
  lonLatToCell,
  chainsToLonLat,
  streamCells,
  extractStreams,
} from './analysis/HydroAnalysis';
export type { RasterGrid, FillDepressionsOptions, FillResult, FlowLength, SlopeResult, VectorizeOptions, StreamOptions } from './analysis/HydroAnalysis';
export {
  labelSubBasins,
  traceBasinBoundaries,
  extractRidgeLines,
  extractValleyLines,
} from './analysis/RidgeValley';
export type { RidgeLinesOptions, ValleyLinesOptions, SubBasinResult, BasinBoundaryChain } from './analysis/RidgeValley';
export {
  RISK_LEVELS,
  DEFAULT_RISK_THRESHOLDS,
  computeVelocity,
  computeAcceleration,
  cumulativeDisplacement,
  classifyRisk,
  buildInfluenceZones,
  assessNetwork,
  simulateDisplacementSeries,
} from './analysis/GnssDisplacement';
export type {
  GnssSample, GnssStation, RiskLevel, RiskThresholds, Vector3Mm, InfluenceZone,
  StationAssessment, NetworkAssessment, DisplacementSimSpec,
} from './analysis/GnssDisplacement';
export { NODATA_CLASS, reclassify, weightedOverlay, classify, euclideanDistanceTransform } from './analysis/WeightedOverlay';
export type { ReclassRule, OverlayLayer, OverlayResult } from './analysis/WeightedOverlay';
export { VERTEX_STRIDE, buildGroundQuadMesh, buildGroundTextureMesh } from './analysis/RasterGroundMesh';
export type { GroundQuadMesh, GroundQuadMeshOptions, GroundTextureMesh, GroundTextureMeshOptions } from './analysis/RasterGroundMesh';

// 沙尘暴 / FXAA / 电弧球
export { SandstormEffect, SANDSTORM_UNIFORM_BYTES, SANDSTORM_WGSL, sandstormAlphaAt } from './effect/SandstormEffect';
export type { SandstormEffectOptions } from './effect/SandstormEffect';
export { FxaaPass, FXAA_UNIFORM_BYTES, FXAA_WGSL } from './postprocessing/FxaaPass';
export type { FxaaPassOptions } from './postprocessing/FxaaPass';
export {
  ElecSphereEffect, ELEC_FLOATS_PER_VERTEX, ELEC_VERTEX_BYTES, ELEC_UNIFORM_BYTES,
  ELEC_SPHERE_WGSL, makeLcg, randomSpherePoint, slerpUnit, buildElecArcs,
} from './effect/ElecSphereEffect';
export type { ElecSphereEffectOptions } from './effect/ElecSphereEffect';

// 植被交叉面片（RTC + 风摆动）/ verlet 布料 / 社会力人群疏散
export {
  DEFAULT_VEG_PALETTE,
  poissonDiskPoints,
  placeVegetation,
  buildCrossQuads,
  enuToEcefNormalized,
  WindSwayPass,
  WIND_SWAY_UNIFORM_BYTES,
  WIND_SWAY_WGSL,
  VEG_FLOATS_PER_VERTEX,
  VEG_VERTEX_BYTES,
  VEG_VERTICES_PER_PLANT,
  VEG_INDICES_PER_PLANT,
} from './effect/VegetationPlacement';
export type {
  VegetationBounds, VegetationPlant, PlaceVegetationOptions, VegSpecies,
  BuildCrossQuadsOptions, CrossQuadsMesh, WindSwayOptions, DepthTextureSource,
} from './effect/VegetationPlacement';
export { ClothSim, buildClothMesh, CLOTH_FLOATS_PER_VERTEX } from './effect/ClothSim';
export type { ClothPose, ClothSimOptions, ClothMeshOptions, ClothMesh } from './effect/ClothSim';
export { CrowdEvacuation, createAgents } from './analysis/CrowdEvacuation';
export type {
  CrowdAgent, CrowdExit, CrowdObstacle, CrowdBounds, CrowdAgentSeed, CrowdOptions, CrowdStats,
} from './analysis/CrowdEvacuation';

// 天体时钟（太阳 / 月亮方向、昼夜因子；2026-12-06 补导出——此前 120 页月光模式只能直接 import 源路径）
export {
  CELESTIAL_YEAR,
  julianDay,
  sunDirectionECEF,
  moonDirectionECEF,
  upVectorECEF,
  elevationDeg,
  daylightFactor,
  normalizeLocalDate,
  formatDayLabel,
  formatTimeLabel,
} from './celestial/CelestialClock';

// ── 第五轮（E 清单，2026-12-06）─────────────────────────────────────────────
// SPH 流体：PBF 确定性 CPU 求解器 + 实例化公告板球 pass（124 页）
export {
  SphFluid, SphFluidPass, UniformNeighborGrid, SPH_FLUID_WGSL, SPH_PASS_UNIFORM_BYTES, SPH_INSTANCE_BYTES,
  SPH_QUAD_CORNERS, SPH_DEPTH_FORMAT, SPH_EARTH_RADIUS_M, HALF_NEIGHBOR_OFFSETS,
  poly6Kernel, spikyGradientMagnitude, poly6LatticeSum, latticeFill, gridDims, cellIndexOf, decodeCellIndex,
  sphFrameFromMatrix, sphLocalToEcef,
} from './effect/SphFluid';
export type {
  SphFluidOptions, SphStats, SphScenario, SphObstacle, SphFrame, SphFluidPassOptions, LatticeFill, GridDims,
} from './effect/SphFluid';
// GPU 泥石流侵蚀：CPU 确定性参考 + WebGPU compute（123 页）
export {
  DEBRIS_FLOW_DEFAULTS, createDebrisFlow, stepDebrisFlow, runDebrisFlow, readback, summarizeDebrisFlow, compareSnapshots,
  computeSlopeTan, hydrographValue, inflowWindow, sourceDepthRate, validateSource, packDebrisFlowUniform, parseDebrisFlowReadback,
  createValleyDem, sampleDemRaster, buildDebrisFlowScenario, DebrisFlowGpu,
} from './analysis/DebrisFlowErosion';
export type {
  DebrisFlowOptions, DebrisFlowResolvedOptions, DebrisFlowSource, DebrisFlowState, DebrisFlowStepInfo, DebrisFlowSnapshot,
  DebrisFlowSummary, DebrisFlowParity, DebrisFlowValleyDem, DebrisFlowScenarioKind, DebrisFlowScenario,
} from './analysis/DebrisFlowErosion';
export { DEBRIS_FLOW_CFL_WGSL, DEBRIS_FLOW_FLUX_WGSL, DEBRIS_FLOW_UPDATE_WGSL, DEBRIS_FLOW_UNIFORM_BYTES, DEBRIS_FLOW_UNIFORM_VECS, DEBRIS_FLOW_MAX_HYDRO_POINTS } from './shaders/DebrisFlowShader';
// H3 六边形层级索引（原创实现，与官方 H3 v4 编号兼容；含公开规范常量表，122 页）
export * from './analysis/H3Grid';

// ── 第六轮（F 清单，2026-12-06）─────────────────────────────────────────────
// 场景背景色：只在没有几何的像素画（缺省黑 = 关闭）；124 / 121 页
export {
  BackgroundPass, BACKGROUND_SHADER, BACKGROUND_UNIFORM_BYTES, BACKGROUND_UNIFORM_OFFSETS,
  isLinearColorTarget, sanitizeBackgroundColor,
} from './scene/passes/BackgroundPass';
// 后处理曝光（曲线前的线性乘子，缺省 1）与色调映射 CPU 参考；地表旁路见 PostProcessManager.bypassGlobeSurface
export { DEFAULT_EXPOSURE, EXPOSURE_MIN, EXPOSURE_MAX, sanitizeExposure } from './postprocessing/PostProcessConfig';
export { toneMapScalar } from './postprocessing/ToneMapping';
// 堰塞湖 / 钻孔地层 / 火箭发射弹道（128–130 页）
export {
  BROAD_CRESTED_WEIR_COEFFICIENT, STANDARD_GRAVITY as LAKE_STANDARD_GRAVITY, triangularWedgeStorage, riseCurve, breachOutflow,
  breachWidthAt, routeBreach, fitHydrographBreakpoints, hydrographVolume, sampleSeries, validateHydrograph,
} from './analysis/BarrierLakeScenario';
export type {
  Hydrograph, HydrographPoints, WedgeStorageParams, WedgeStorage, WedgeStorageTable, RiseCurveOptions, TimeSeries,
  RiseCurve, BreachGrowthOptions, BreachParams, ResolvedBreachParams, BreachRouting,
} from './analysis/BarrierLakeScenario';
export {
  DEFAULT_SEGMENTS as BOREHOLE_DEFAULT_SEGMENTS, M_PER_DEG_LAT as BOREHOLE_M_PER_DEG_LAT,
  M_PER_DEG_LON_EQUATOR as BOREHOLE_M_PER_DEG_LON_EQUATOR, CASING_EMBED_M,
  metersPerDegLon, boreholeRing, validateBoreholes, boreholesCentroid, boreholeLocalOffset, buildStrataColumns,
  buildCasingColumns, strataLegend, nearestBorehole,
} from './analysis/BoreholeStrata';
export type {
  LonLatPoint as BoreholeLonLatPoint, Stratum, Borehole, StrataColumnOptions, StrataColumn, CasingColumn, StrataLegendItem,
} from './analysis/BoreholeStrata';
export {
  STANDARD_GRAVITY as ROCKET_STANDARD_GRAVITY, EARTH_RADIUS_M as ROCKET_EARTH_RADIUS_M, APOGEE_SEARCH_MAX_S,
  resolveRocketSpec, standardAtmosphere, pitchAngleDeg, launchAscent, burnoutState, downrange, sampleTrajectory,
  apogee, ascentSummary, ascentPointOnSphere,
} from './analysis/RocketTrajectory';
export type {
  PitchProgram, RocketSpec, ResolvedRocketSpec, FlightPhase, AscentState, AtmosphereState, TrajectorySamples, AscentSummary,
} from './analysis/RocketTrajectory';
// 地球自转几何 / 双筒望远镜光学 / 施工机械 RigidBodyWorld 组合场景（131–133 页）
export * from './analysis/EarthRotationDemo';
export * from './analysis/BinocularOptics';
export * from './analysis/MachineryScenarios';
// 航迹外推 / 摄像机覆盖 / 研究区裁剪——确定性纯函数模块（125–127 页）
export * from './analysis/TrackExtrapolation';
export * from './analysis/CameraCoverage';
export * from './analysis/RegionClip';
// 库产物 Worker 资源 URL 解析（P-A2 子路径部署安全：默认基于库文件位置相对解析 + 显式覆盖）
export {
  resolveWorkerUrl,
  configureSensorWorkerUrl,
  getSensorWorkerUrlOverride,
} from './sensors/workerUrl';
export type { WorkerUrlEnvironment } from './sensors/workerUrl';
// 空间分析 Worker 宿主化（任务 C M1+M2）：13 种作业的异步便捷层 + 共享池 + Worker URL 覆盖
export * from './analysis/worker/asyncAnalysis';

// 材质与色彩 PBR 改造（W1）：数学基础 / G-Buffer 材质通道 / GGX + IBL + 线性尾段
export {
  PBR_SHADING_MODEL_ID,
  PBR_DIELECTRIC_F0,
  PBR_MIN_PERCEPTUAL_ROUGHNESS,
  PBR_MIN_ALPHA,
  LEGACY_MATERIAL,
  pbrAlpha,
  ggxD,
  smithG1,
  smithG,
  fresnelSchlick,
  fresnelSchlickRgb,
  fresnelSchlickRoughness,
  envBrdfApprox,
  pbrF0,
  directLight,
  iblSixDirections,
  iblIrradiance6Tap,
  indirectLightSky,
  indirectLightHemisphere,
  toUnorm8,
  packMaterialRgba8,
  unpackMaterialRgba8,
  encodeMaterialTexel,
  decodeMaterialTexel,
} from './math/Brdf';
export type {
  Vec3,
  Rgb,
  PbrDirectParams,
  PbrIndirectParams,
  PbrIblSkyEnv,
  PbrIblAmbientEnv,
  PbrMaterialValues,
} from './math/Brdf';
export { generateTangents } from './math/TangentSpace';
export {
  SRGB_EOTF_THRESHOLD,
  SRGB_OETF_THRESHOLD,
  DISPLAY_GAMMA,
  srgbToLinear,
  linearToSrgb,
  gamma22ToLinear,
  linearToGamma22,
  srgbToLinearRgb,
  linearToSrgbRgb,
} from './math/ColorSpace';
export type { RgbTuple } from './math/ColorSpace';
export {
  PBR_MATERIAL_UBO_SIZE,
  PBR_MATERIAL_OFFSETS,
  PBR_MATERIAL_GROUP2_BINDINGS,
  PBR_FLAG_MR_TEXTURE,
  PBR_FLAG_NORMAL_TEXTURE,
  PBR_FLAG_OCCLUSION_TEXTURE,
  PBR_FLAG_EMISSIVE_TEXTURE,
  PBR_FLAG_ALPHA_MASK,
  GBUFFER_PBR_SHADING_MODEL_ID,
  GBUFFER_PBR_VERTEX_ENTRY_POINT,
  GBUFFER_PBR_ENTRY_POINT,
  GBUFFER_PBR_SHADER,
} from './shaders/GBufferShader';
export { buildPbrPipelines, selectPbrPipeline } from './scene/Primitive';
export type { PbrCullPair, PbrPipelines } from './scene/Primitive';
export { PBR_PARAMS_UBO_BYTES, injectLinearOutputCore, injectPbrCore } from './shaders/LightingShader';
export type { InjectPbrOptions, LightingOutputOptions } from './shaders/LightingShader';
export { GBUFFER_ATTACHMENT_COUNT } from './scene/passes/GBufferPass';

// ── W3 数据源广度（影像 provider / XML / 时间体系 / Entity 六图元 / CZML·KML / metadata / ion）──
export { buildGetCapabilitiesUrl, parseWmtsCapabilities, resolveWmtsRequest } from './imagery/WmtsCapabilities';
export type {
  WmtsResourceUrlInfo, WmtsLayerInfo, WmtsTileMatrixInfo, WmtsTileMatrixSetInfo, WmtsOperationsInfo,
  WmtsCapabilities, WmtsResolveOptions, WmtsFromUrlOptions, WmtsResolvedRequest,
} from './imagery/WmtsCapabilities';
export { fetchTileBitmap } from './imagery/fetchTileBitmap';
export { TmsImageryProvider, parseTileMapResource, flipTmsY } from './imagery/TmsImageryProvider';
export type { TmsTileFormat, TmsTileSetLevel, TmsMetadata, TmsImageryProviderOptions, TmsFromUrlOptions } from './imagery/TmsImageryProvider';
export { ArcGisMapServerImageryProvider, parseArcGisMapServerInfo, arcgisLevelOffset } from './imagery/ArcGisMapServerImageryProvider';
export type {
  ArcGisLod, ArcGisTileInfo, ArcGisMapServerInfo, ArcGisMapServerImageryProviderOptions, ArcGisMapServerFromUrlOptions,
} from './imagery/ArcGisMapServerImageryProvider';
export { BingMapsImageryProvider, parseBingMetadata, quadkeyFromTile } from './imagery/BingMapsImageryProvider';
export type { BingMetadata, BingMapsImageryProviderOptions, BingMapsFromApiKeyOptions } from './imagery/BingMapsImageryProvider';
export { parseXml, XmlElement } from './xml/XmlDocument';
// 时间体系 + Entity 六图元
export type {
  WallGraphics, WallHeightReference, CorridorGraphics, RectangleGraphics, RectangleCoordinates,
  EllipsoidGraphics, BoxGraphics, BillboardGraphics,
} from './dataSource/Entity';
export { TimeInterval } from './dataSource/TimeInterval';
export type { TimeIntervalOptions } from './dataSource/TimeInterval';
export { TimeIntervalCollection } from './dataSource/TimeIntervalCollection';
export { ConstantProperty } from './dataSource/ConstantProperty';
export {
  SampledProperty, PropertyPackers, numberPacker, cartesian2Packer, cartesian3Packer, quaternionPacker, colorPacker,
} from './dataSource/SampledProperty';
export type { PropertyPacker, InterpolationAlgorithm, InterpolationOptions } from './dataSource/SampledProperty';
export { WallGeometry } from './geometry/WallGeometry';
export type { WallGeometryOptions } from './geometry/WallGeometry';
export { CorridorGeometry } from './geometry/CorridorGeometry';
export type { CorridorGeometryOptions } from './geometry/CorridorGeometry';
export { BoxGeometry } from './geometry/BoxGeometry';
export type { BoxGeometryOptions } from './geometry/BoxGeometry';
export { EntityEllipsoidGeometry } from './geometry/EntityEllipsoidGeometry';
export type { EntityEllipsoidGeometryOptions } from './geometry/EntityEllipsoidGeometry';
// CZML / KML 数据源
export { CzmlDataSource, czmlToEntities } from './dataSource/CzmlDataSource';
export type { CzmlDataSourceClock, CzmlLoadOptions, CzmlParseResult } from './dataSource/CzmlDataSource';
export { KmlDataSource } from './dataSource/KmlDataSource';
export type { KmlLoadOptions } from './dataSource/KmlDataSource';
export { parseKml, kmlToEntities } from './dataSource/KmlParser';
export type { KmlModel, KmlPlacemark, KmlGeometry, KmlStyle, KmlCoordinate, KmlAltitudeMode } from './dataSource/KmlParser';
// 3D Tiles metadata（只读内联）+ Cesium ion 资源端点
export { parseMetadataSchema, parseMetadataEntity, parsePropertyTable, readTilesetMetadata, readInlineMetadataEntity } from './tileset/TilesetMetadata';
export type {
  MetadataSchema, MetadataClass, MetadataClassProperty, MetadataEnum, MetadataEnumValue, MetadataPropertyType,
  MetadataComponentType, TileMetadataEntity, MetadataPropertyTable, MetadataPropertyTableValue, TilesetMetadataResult,
} from './tileset/TilesetMetadata';
export { IonResource, buildIonEndpointUrl, parseIonEndpoint, ION_DEFAULT_SERVER } from './loader/IonResource';
export type { IonAssetEndpoint, IonAssetEndpointAttribution, IonResourceFromAssetIdOptions, IonTilesetOptions } from './loader/IonResource';
// glTF 节点 TRS 动画（W3 R4）
export type { ModelAnimationInfo, ModelPlayAnimationOptions, PreFrameUpdater } from './scene/Model';
export type {
  ParsedGltfNode, ParsedGltfAnimation, ParsedGltfAnimationChannel, ParsedGltfAnimationSampler,
  GltfAnimationPath, GltfAnimationInterpolation,
} from './loader/GltfLoader';

// device.lost 原地恢复（W3）：Viewer.recover() / Scene.recover() 的恢复报告类型
export type { RecoverReport, RecoverResult } from './scene/Scene';
