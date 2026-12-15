import { Matrix4 } from '../math/Matrix4';
import { Cartesian3 } from '../math/Cartesian3';
import { CesiumMath } from '../math/CesiumMath';
import { Cartographic } from '../math/Cartographic';
import { EasingFunction } from '../math/EasingFunction';
import { Measure } from '../analysis/Measure';
import { CameraFlightPath } from './CameraFlightPath';
import { BoundingSphere } from './BoundingSphere';
import { HeadingPitchRange } from './HeadingPitchRange';

/**
 * Minimal structural contract the camera needs from the globe for
 * terrain-aware picking. `Globe` satisfies it through its `terrainLayer`
 * (attached by the terrain stack); kept structural so `Camera` does not
 * depend on the terrain implementation.
 */
export interface CameraGlobeSurface {
  /**
   * Terrain height sampler, present while terrain tiles are streaming.
   * `sampleHeight(lonDeg, latDeg)` returns the terrain elevation in metres,
   * or `0` when no tile covers the location.
   */
  terrainLayer?: { sampleHeight(lon: number, lat: number): number } | null;
}

/**
 * Camera orientation expressed as heading / pitch / roll (radians).
 *
 * 基准 = 相机位置处的大地 ENU（东、北、大地法线 up；Cesium `setView` 语义，2026-12-03 起）：
 * pitch = 0 看当地地平线，heading 从大地北顺时针，pitch ±π/2 = 沿 ±大地法线。
 * 旧实现以地心径向为 up（30°N 处与大地法线差 ~0.17°：pitch −28° 实为 −27.84°）。
 */
export interface Orientation {
  /** Yaw around the local geodetic up axis. 0 = north, positive = clockwise (toward east). */
  heading?: number;
  /** Pitch. 0 = look at the local horizon, negative = look down, -π/2 = nadir (−geodetic normal). */
  pitch?: number;
  /** Roll around the look direction. */
  roll?: number;
}

/** 半视场角正切对：x = 横向（tan(fovx/2)）、y = 纵向（tan(fovy/2)）。 */
export interface TanHalfFov {
  x: number;
  y: number;
}

/**
 * Destination accepted by `setView` / `flyTo`:
 * - `Cartesian3`: ECEF position in **metres** (e.g. `Cartesian3.fromDegrees(...)`).
 * - `{ lon, lat, height }`: longitude/latitude in **degrees**, height in **metres**.
 *   `longitude` / `latitude` are accepted as aliases of `lon` / `lat`, and
 *   `height` defaults to `0`.
 *
 * A `Cartographic` instance is **not** a destination (radians / normalised
 * height): convert it with `toCartesian()` first. The `{ lon, lat }` forms
 * throw from {@link Camera.resolveDestination} when lon/lat/height is missing
 * or not a finite number — a misspelled key used to yield a NaN camera, i.e.
 * a black screen without any error.
 */
export type Destination =
  | Cartesian3
  | { lon: number; lat: number; height?: number }
  | { longitude: number; latitude: number; height?: number };

export interface SetViewOptions {
  destination?: Destination;
  orientation?: Orientation;
}

export interface FlyToOptions extends SetViewOptions {
  /** Flight duration in seconds. Default 3. */
  duration?: number;
  /** Easing curve. Default `EasingFunction.QUINTIC_IN_OUT`. */
  easingFunction?: EasingFunction.Callback;
  /** Invoked when the flight completes normally. */
  complete?: () => void;
  /** Invoked when the flight is cancelled (user input or a new flyTo). */
  cancel?: () => void;
}

/**
 * 一次 tilt 拖拽（中键 / Ctrl+左键 / Ctrl+右键）的状态——对应 CesiumJS
 * ScreenSpaceCameraController 的 _tiltCenterMousePosition / _tiltCenter / _tiltOnEllipsoid /
 * _looking。Viewer 在按下时新建一个（= 两个粘性标志复位），整段拖拽与惯性期复用同一对象。
 */
export interface TiltState {
  /** 按下位置（CSS px）：pivot 的拾取位置；look 回退时也是角度计算的起点。 */
  pressX: number;
  pressY: number;
  /**
   * pivot（归一化 ECEF）；null = 尚未确定。地形路径按下位置被记录后（{@link pivotRecorded}）
   * 整段复用缓存（含惯性期）；椭球路径每次调用按屏幕中心射线重算并写回此处，只作诊断值。
   */
  center: Cartesian3 | null;
  /**
   * 粘性：一旦走上 tilt3DOnEllipsoid（进入时置 true）就保持走椭球路径——但每次调用入口在
   * {@link pivotRecorded} 为 false 时被复位（Cesium _tiltCenterMousePosition 机制，见 tilt3D）。
   */
  onEllipsoid: boolean;
  /**
   * 粘性：pivot 射线打不到地面且高度 ≤ 7500 km 时置位，本帧起整段拖拽改走 look3D
   * （朝天空拖 = 原地环视），松手后新按下才复位。
   */
  looking: boolean;
  /**
   * Cesium _tiltCenterMousePosition 已记为按下位置：地形路径拾到 pivot 或 look 回退后置 true。
   * 此前每次入口都复位 onEllipsoid/looking（椭球路径从不写该字段 → 从 >15 km 起步的拖拽
   * 每帧复位，降到 15 km 以下会切回地形路径；Cesium 真值 P8 up80 第 3 步降幅 1966→1671 m 可证），
   * 此后粘性才真正生效。
   */
  pivotRecorded: boolean;
}

/**
 * 一次左键拖拽（CesiumJS spin3D → pan3D / rotate3D / look3D / strafe）的粘性状态——对应
 * ScreenSpaceCameraController 的 _rotateMousePosition / _rotateStartPosition / _looking /
 * _rotating / _strafing / _strafeStartPosition / _strafeEndMousePosition。Viewer 在按下时
 * 新建一个（= 粘性标志复位），整段拖拽与惯性期复用同一对象（Cesium 以「按下位置未变」判定同一次拖拽）。
 */
export interface PanState {
  /** 按下位置（CSS px）：look 分支角度计算的起点；首个 move 的 start。 */
  pressX: number;
  pressY: number;
  /**
   * 按下位置的地表点 P₀（归一化 ECEF）——Cesium pickPosition：Viewer 按下时拾取（GBuffer 回读
   * 优先，失败退回解析「射线 ∩ 地形」 {@link Camera.pickTerrainOnRay}）。pan 球半径 = |P₀|
   * （_rotateStartPosition）。null = 没拾到地面：<150 km 走 look；≥150 km 分支由 spin3D 自己按
   * 椭球求交并写回此处。
   */
  p0: Cartesian3 | null;
  /** pan 球半径 = |P₀|（pan3D 两射线求交用；分派时写入）。 */
  radius: number;
  /** 尚未分派（按下后第一个 move 到达前为 true）；分派后整段拖拽粘在 {@link mode}。 */
  undecided: boolean;
  mode: 'pan' | 'rotate' | 'look' | 'strafe';
  /** strafe：起始平面点（_strafeStartPosition；平面过该点、法线 = 相机 direction）。 */
  strafeStart: Cartesian3 | null;
  /** strafe：累计的 end 光标（_strafeEndMousePosition：按下位置 + 逐事件增量）。 */
  strafeEndX: number;
  strafeEndY: number;
}

/**
 * pivot 局部 ENU 参考系（x 东 / y 北 / z = 法线，原点在 pivot）——等价于 CesiumJS
 * `camera._setTransform(eastNorthUpToFixedFrame(pivot))`。位置在局部系里按米制。
 */
interface TiltFrame {
  origin: Cartesian3;
  east: Cartesian3;
  north: Cartesian3;
  up: Cartesian3;
}

/** 射线 ∩ 椭球/球的参数区间（沿单位方向的距离，归一化单位）。 */
interface RayInterval {
  start: number;
  stop: number;
}

/**
 * Camera - Perspective camera with orbit controls, matching Cesium's Camera API.
 *
 * Uses a right-handed coordinate system.  The Earth's centre is at the origin.
 * The camera's position is expressed in the same normalised ECEF space where the
 * Earth's equatorial radius ≈ 1.0 (scaled by EARTH_SCALE).
 */
export class Camera {
  /**
   * 透视视锥（Cesium `PerspectiveFrustum` 同语义，2026-12-03 起）。`fov`（弧度）作用于
   * 宽高中**较大的一边**（Cesium `PerspectiveFrustum.update`）：aspectRatio = 宽/高 ≥ 1 时
   * `fov` 是横向角、纵向由 `fovy` 推导；< 1 时 `fov` 是纵向角。宽高比变化时按当时的
   * aspectRatio 切换（投影矩阵 / 拾取射线 / SSE 全部随之）。
   * 所有从 fov 推导 tanHalfFovX/Y 或 fovy 的代码必须走 {@link Camera.tanHalfFovXY} /
   * {@link Camera.verticalFov} / `frustum.fovy`，不得自行 `tan(fov/2)`。
   */
  frustum = {
    fov: CesiumMath.toRadians(60),
    aspectRatio: 1.0,
    near: 0.005,   // 0.5% of normalised Earth radius (≈32 km); safely below min camera-to-surface distance of 0.05
    far: 100.0,    // covers max orbit radius of 50 normalised units with generous margin
    /** 纵向视场角（弧度），只读推导——Cesium `frustum.fovy`。 */
    get fovy(): number {
      return Camera.verticalFov(this.fov, this.aspectRatio);
    },
  };

  /** World-space position in normalised ECEF (Earth radius = 1). */
  position: Cartesian3;
  /** World-space direction the camera is looking. */
  direction: Cartesian3;
  /** World-space "up" vector. */
  up: Cartesian3;
  /** World-space "right" vector. */
  right: Cartesian3;

  /**
   * 近平面覆盖（米，WGS84 大地高；null = 引擎动态 near/far 策略，缺省）。
   * 仅供贴地传感器采集临时使用（如车载相机 0.12 m 高、需要看清 1 m 内的
   * 15 mm 微障碍——动态 near 地板 3e-7≈1.9 m 会把这些几何近裁掉）。
   * 默认 null 时 `_updateProjMatrix` 走原分支、逐位不变；SensorCam 在采集
   * 窗口内经 {@link setNearOverrideM} 设置并在 finally 还原。
   */
  nearOverrideM: number | null = null;

  /**
   * 远平面覆盖（米，WGS84 大地高；null = 引擎动态 far 策略，缺省）。
   * 与 {@link nearOverrideM} 配对使用：near 0.05–0.10 m 时动态 far≈127 km
   * （far/near≈1.3–2.5×10⁶），会放大中远场深度量化步长（Δz∝z²/near）并在
   * 远场线性化出现浮点相消；贴地采集把 far 收到 300–1000 m 可将比值压到
   * ~10⁴，兼顾城市尺度覆盖与深度精度。默认 null 时走原分支、逐位不变。
   */
  farOverrideM: number | null = null;

  private _viewMatrix: Matrix4;
  private _projMatrix: Matrix4;
  private _viewProjMatrix: Matrix4;
  private _viewDirty = true;
  private _projDirty = true;
  /**
   * 上次 _updateProjMatrix 时的相机位置快照。near/far 依赖海拔（随 position
   * 变化），但 position 写点众多（setView/rotate/zoom/飞行路径直写坐标），
   * 逐一补 _projDirty 必有漏网——快照比对把「位置变了→投影失效」收敛到
   * 矩阵 getter 单点（2026-09-30 实锤：96 页 7m 相机 near 冻结在启动 450m
   * 算出的 45m，近场海面整片近平面裁掉、透出卫星底图灰墙）。
   */
  private _projPos = new Cartesian3(NaN, NaN, NaN);

  /** Active camera flight, or null when the camera is idle. */
  private _flight: CameraFlightPath | null = null;

  /**
   * Globe surface reference used by `pickGlobe` to snap hits onto the terrain.
   * Assigned by `Scene` at construction; `null` (no terrain sampling) keeps
   * the legacy ellipsoid-only picking behaviour.
   */
  globe: CameraGlobeSurface | null = null;

  /**
   * 碰撞检测总开关（CesiumJS ScreenSpaceCameraController.enableCollisionDetection 同名同义，默认 true）：
   * 输入（左键 pan / 中键 tilt 及其惯性）把相机压到 地形高 + minimumZoomDistance 之下时沿大地法线抬回。
   * 潜水 / 地下机位页面置 false（Cesium 同）。
   */
  enableCollisionDetection = true;
  /**
   * 当前手势开始时相机在地面（地形 / 椭球）之上——手势期间（含惯性期）碰撞检测只对这种手势生效。
   * Viewer 在每个输入手势开始时经 {@link armCollisionDetection} 记录；不经 Viewer 的调用方（测试、直接调
   * tilt3D）保持默认 true = 「在地形之上被压入 → 抬回」的基线行为。
   */
  private _collisionArmed = true;

  /** Minimum dot product of camera direction with nadir before pitch is rejected (~85° max tilt). */
  private static readonly _MAX_TILT_NADIR_DOT = Math.cos(CesiumMath.toRadians(85));

  /** Scratch for the geodetic-altitude conversion in `_updateProjMatrix` (metres ECEF). */
  private static readonly _scratchEcefM = new Cartesian3();
  /** Scratch cartographic result for `_updateProjMatrix` (height in normalised units). */
  private static readonly _scratchCarto = new Cartographic();

  /** Scale factor: 1 internal unit = EARTH_SCALE metres */
  static readonly EARTH_SCALE = 6378137.0;

  /** WGS84 极半径比 b/a：引擎线性归一化世界中 y/z 的压扁系数（同 Globe/EllipsoidGeometry/TerrainProvider）。 */
  static readonly WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;
  /**
   * 防穿地钳制的贴地净空（归一化米）：2 m。旧值 0.00002 = 127.6 m，把贴地
   * /水下相机抬到百米高空（96 页水下滚轮一格 +11.5 km、飞行中段地板 32 km
   * 同族根因）。zoom / orbitAroundPivot / CameraFlightPath 共用。
   */
  static readonly SURFACE_CLEARANCE = 2.0 / 6378137.0;
  /**
   * 水下（球内）相机滚轮缩放的步长基准上限（归一化米）：100 m。视线前向
   * 出射距离（头顶水面）本身只有米级；朝海床看时穿球出射 ~6371 km，若
   * 不设上限，一格滚轮按出射距离比例走几百公里。见 zoom() 球内分支。
   */
  static readonly ZOOM_DOLLY_MAX = 100.0 / 6378137.0;

  /**
   * 中键倾斜（tilt3D）常量，与 CesiumJS ScreenSpaceCameraController 同名同值
   * （@cesium/engine 22.1.0）。角度公式 rotateRate·ratio·2π 中的 rotateRate 在相机到
   * pivot 距离 > 2.77 m 时恒为 _maximumRotateRate → 角度只与位移占窗口比例有关。
   */
  /** _maximumRotateRate。 */
  static readonly TILT_MAX_ROTATE_RATE = 1.77;
  /** _minimumRotateRate。 */
  private static readonly TILT_MIN_ROTATE_RATE = 1.0 / 5000.0;
  /** maximumMovementRatio：单步位移比例上限（Cesium Math.min 口径：只钳左拖/上拖的 > 0.1，右拖/下拖不钳）。 */
  static readonly TILT_MAX_MOVEMENT_RATIO = 0.1;
  /** minimumCollisionTerrainHeight（m）：离地高于此值走 tilt3DOnEllipsoid，否则走地形拾取 + 碰撞检测。 */
  static readonly TILT_MIN_COLLISION_TERRAIN_HEIGHT = 15000;
  /** minimumTrackBallHeight（m）：高于此值屏幕中心射线脱靶时取擦地点作 pivot；左键按下位置脱靶且高于此值 → rotate3D。 */
  static readonly TILT_MIN_TRACKBALL_HEIGHT = 7.5e6;
  /**
   * minimumZoomDistance（m）：碰撞检测把相机抬到 地形高 + 此值；贴地早退判据
   * height − 0.25·此值 − 1 < 1e-3。取 Cesium 值 1.0 而非 zoom 的 SURFACE_CLEARANCE
   * (2 m)：判据只有在 ≤ 1.33 m 时才会在被钳住的高度上锁定（0.75·d < 1），否则贴地后
   * 每步都会「转下去 → 抬回」无限滑向 pivot。
   */
  static readonly TILT_MIN_ZOOM_DISTANCE = 1.0;
  /** inertiaSpin = 0.9 → maintainInertia 的衰减 tau = (1 − 0.9)·25。 */
  static readonly TILT_INERTIA_TAU = 2.5;
  /** inertiaMaxClickTimeThreshold（ms）：按住 ≥ 此时长松手不给惯性。 */
  static readonly TILT_INERTIA_MAX_CLICK_MS = 400;
  /** 惯性每帧增量（px）低于此值停止。 */
  static readonly TILT_INERTIA_STOP_PX = 0.5;
  /** CesiumMath.EPSILON2：rotateVertical 判相机方向与约束轴平行（天顶/天底）的分量容差。 */
  private static readonly TILT_PARALLEL_EPSILON = 0.01;
  /** CesiumMath.EPSILON4：天顶/天底前预留角（rad）。 */
  private static readonly TILT_AXIS_MARGIN = 1e-4;
  /** 局部系 +Z（Cesium Cartesian3.UNIT_Z），作为 constrainedAxis。 */
  private static readonly _LOCAL_Z = new Cartesian3(0, 0, 1);

  /**
   * 左键 spin3D（2026-12-03）常量，与 CesiumJS ScreenSpaceCameraController 同名同值：
   * rotateRate / 比例钳 / 惯性复用上面的 TILT_* 常量（同一组 Cesium 常量）。
   */
  /** minimumPickingTerrainHeight（m）：相机离地低于此值才按按下位置拾取 P₀ 走 pan 球，否则按椭球求交。 */
  static readonly PAN_MIN_PICKING_TERRAIN_HEIGHT = 150000;
  /** spin3D 掠射判据 |dot(ray.dir, n(P₀))| < 此值 → strafe（相机动不了的地平线边缘）。 */
  static readonly PAN_TANGENT_PICK_DOT = 0.05;
  /** _maximumUndergroundPickDistance（m）：地下相机 strafe 起点距离上限，超出改用离地距离；也是 tilt 地下 pivot 拾取距离上限的上界。 */
  static readonly PAN_MAX_UNDERGROUND_PICK_DISTANCE = 10000;
  /** _minimumUndergroundPickDistance（m）：tilt 地下 pivot 拾取距离上限 clamp(dSurf·5, 2000, 10000) 的下界。 */
  static readonly TILT_MIN_UNDERGROUND_PICK_DISTANCE = 2000;
  /** tilt 地下 pivot 的最小距离（m）：getTiltCenterUnderground 的 Math.max(…, 100)，不随深度缩小。 */
  static readonly TILT_MIN_UNDERGROUND_PIVOT = 100;
  /** spin3D 的 ray / 求交草稿。 */
  private static readonly _scratchSpinDir = new Cartesian3();
  private static readonly _scratchSpinA = new Cartesian3();
  private static readonly _scratchSpinCarto = new Cartographic();

  constructor() {
    // Start above the equator at ~3× Earth radius
    this.position  = new Cartesian3(0, 0, 3.0);
    this.direction = new Cartesian3(0, 0, -1);
    this.up        = new Cartesian3(0, 1, 0);
    this.right     = new Cartesian3(1, 0, 0);

    this._viewMatrix     = new Matrix4();
    this._projMatrix     = new Matrix4();
    this._viewProjMatrix = new Matrix4();
  }

  // ── Matrix accessors ───────────────────────────────────────────────────────

  get viewMatrix(): Matrix4 {
    if (this._viewDirty) this._updateViewMatrix();
    return this._viewMatrix;
  }

  get projectionMatrix(): Matrix4 {
    if (this._projDirty || !this._projPositionMatches()) this._updateProjMatrix();
    return this._projMatrix;
  }

  get viewProjectionMatrix(): Matrix4 {
    if (this._viewDirty || this._projDirty || !this._projPositionMatches()) {
      if (this._viewDirty) this._updateViewMatrix();
      // 位置快照失配也算 proj 脏（near/far 随海拔变）——无条件重跑
      this._updateProjMatrix();
      Matrix4.multiply(this._projMatrix, this._viewMatrix, this._viewProjMatrix);
    }
    return this._viewProjMatrix;
  }

  /** position 是否与上次投影更新时一致（NaN 快照首轮恒失配 → 必重算）。 */
  private _projPositionMatches(): boolean {
    const p = this._projPos;
    return p.x === this.position.x && p.y === this.position.y && p.z === this.position.z;
  }

  // ── 视场角（Cesium PerspectiveFrustum.update 规则）─────────────────────────

  /** {@link Camera.tanHalfFovXY} 省略 result 时的共享 scratch（用前拷出，勿跨调用持有）。 */
  private static readonly _scratchTanHalfFov: TanHalfFov = { x: 0, y: 0 };

  /**
   * `fov` / `aspectRatio` → 半视场角正切对（唯一推导点；Cesium `PerspectiveFrustum.update`：
   * `fovy = aspectRatio < 1 ? fov : 2·atan(tan(fov/2)/aspectRatio)`）。
   * - aspectRatio（宽/高）≥ 1：`fov` 是横向角 → y = tan(fov/2)/aspectRatio、x = tan(fov/2)；
   * - aspectRatio < 1：`fov` 是纵向角 → y = tan(fov/2)、x = y·aspectRatio。
   * aspectRatio = 1 两者相等。aspectRatio 非有限数（NaN / undefined）按纵向处理（= 旧行为，
   * 结构化桩相机的兼容退路；真正的投影矩阵仍会因除以 NaN 而暴露问题）。
   * @param result 省略时返回共享 scratch
   */
  static tanHalfFovXY(
    fov: number,
    aspectRatio: number,
    result: TanHalfFov = Camera._scratchTanHalfFov,
  ): TanHalfFov {
    const tanHalf = Math.tan(fov * 0.5);
    result.y = aspectRatio >= 1 ? tanHalf / aspectRatio : tanHalf;
    result.x = result.y * aspectRatio;
    return result;
  }

  /**
   * 纵向视场角（弧度）——Cesium `frustum.fovy`；投影矩阵与按「每像素米数」推屏幕尺寸的
   * 公式（SSE、minimumPixelSize、orbitSensitivity）要用这个而不是 `frustum.fov`。
   */
  static verticalFov(fov: number, aspectRatio: number): number {
    return 2 * Math.atan(Camera.tanHalfFovXY(fov, aspectRatio).y);
  }

  /**
   * {@link Camera.verticalFov} 的逆：要得到指定的纵向视场角 `fovY`，`frustum.fov` 应设的值
   * （宽屏下 `fov` 是横向角 = 2·atan(tan(fovY/2)·aspectRatio)；竖屏下就等于 `fovY`）。
   * 调用方须先设好 aspectRatio。
   */
  static fovFromVerticalFov(fovY: number, aspectRatio: number): number {
    const tanHalf = Math.tan(fovY * 0.5);
    return aspectRatio >= 1 ? 2 * Math.atan(tanHalf * aspectRatio) : fovY;
  }

  // ── Public API ─────────────────────────────────────────────────────────────

  /**
   * Position the camera using geographic coordinates.
   * @param options.destination - ECEF position in metres (`Cartesian3.fromDegrees`)
   *   or a `{ lon, lat, height }` shortcut (degrees / metres; `longitude` /
   *   `latitude` aliases accepted). Throws when lon/lat/height is missing or
   *   not a finite number.
   * @param options.orientation - heading / pitch / roll in radians, in the
   *   geodetic ENU frame at the destination (see {@link Orientation}).  When
   *   omitted the camera looks straight down at the Earth centre (nadir).
   */
  setView(options: SetViewOptions): void {
    if (options.destination) {
      const dest = Camera.resolveDestination(options.destination);
      this.position.x = dest.x;
      this.position.y = dest.y;
      this.position.z = dest.z;

      if (options.orientation) {
        this._applyOrientation(
          options.orientation.heading ?? 0.0,
          CesiumMath.clamp(options.orientation.pitch ?? -Math.PI / 2, -Math.PI / 2, Math.PI / 2),
          options.orientation.roll ?? 0.0,
        );
      } else {
        this._rebuildFrame();
      }
    }
    this._viewDirty = true;
  }

  /**
   * 设置/清除近平面覆盖（米）：设置后下一次投影求值按该值重建，清除后回到
   * 动态 near 策略。供 SensorCam 采集窗口使用（调用方负责在 finally 还原）。
   * nearM 非有限或 <= 0 时抛 RangeError（不静默降级）。
   */
  setNearOverrideM(nearM: number | null): void {
    if (nearM !== null) {
      if (!Number.isFinite(nearM) || nearM <= 0) {
        throw new RangeError(`Camera.setNearOverrideM: nearM 须为 null 或有限正数（米），实际 ${nearM}`);
      }
      this.nearOverrideM = nearM;
    } else {
      this.nearOverrideM = null;
    }
    this._projDirty = true;
  }

  /**
   * 设置/清除远平面覆盖（米）。语义同 {@link setNearOverrideM}：设置后下一次
   * 投影求值按该值重建，清除后回到动态 far；非法值抛 RangeError。
   */
  setFarOverrideM(farM: number | null): void {
    if (farM !== null) {
      if (!Number.isFinite(farM) || farM <= 0) {
        throw new RangeError(`Camera.setFarOverrideM: farM 须为 null 或有限正数（米），实际 ${farM}`);
      }
      this.farOverrideM = farM;
    } else {
      this.farOverrideM = null;
    }
    this._projDirty = true;
  }

  /**
   * Set aspect ratio (called when canvas is resized). `frustum.fov` keeps
   * applying to the larger of width / height (Cesium rule, see `frustum`), so a
   * resize across the 1:1 aspect switches the axis `fov` refers to.
   */
  setAspectRatio(aspect: number): void {
    this.frustum.aspectRatio = aspect;
    this._projDirty = true;
  }

  /**
   * Orbit the camera around the Earth centre by delta angles (radians).
   */
  rotate(deltaLon: number, deltaLat: number): void {
    const radius = Cartesian3.magnitude(this.position);

    // Unit vector of the current camera position (before the orbit step)
    const oldUnit = new Cartesian3();
    Cartesian3.normalize(this.position, oldUnit);

    // Current lon/lat
    const lon = Math.atan2(this.position.y, this.position.x);
    const lat = Math.asin(CesiumMath.clamp(this.position.z / radius, -1, 1));

    const newLon = lon + deltaLon;
    const newLat = CesiumMath.clamp(lat + deltaLat, -Math.PI / 2 + 0.01, Math.PI / 2 - 0.01);

    this.position.x = radius * Math.cos(newLat) * Math.cos(newLon);
    this.position.y = radius * Math.cos(newLat) * Math.sin(newLon);
    this.position.z = radius * Math.sin(newLat);

    // Rotate the camera frame by the same rotation that maps oldUnit → newUnit
    // so that any pitch / heading applied via middle-mouse is preserved.
    const newUnit = new Cartesian3();
    Cartesian3.normalize(this.position, newUnit);
    const rotAxis = new Cartesian3();
    Cartesian3.cross(oldUnit, newUnit, rotAxis);
    const axisLen = Cartesian3.magnitude(rotAxis);
    if (axisLen > 1e-9) {
      Cartesian3.normalize(rotAxis, rotAxis);
      const angle = Math.acos(CesiumMath.clamp(Cartesian3.dot(oldUnit, newUnit), -1, 1));
      Camera._rotateByAxis(this.direction, rotAxis, angle, this.direction);
      Camera._rotateByAxis(this.up,        rotAxis, angle, this.up);
      Camera._rotateByAxis(this.right,     rotAxis, angle, this.right);
    }

    this._viewDirty = true;
  }

  /**
   * Zoom the camera, anchored at the surface point under the view centre.
   *
   * The camera moves along the anchor→camera line by an exponential factor,
   * so the screen composition is preserved while zooming — targets stay in
   * frame and simply grow. A purely radial (toward-Earth-centre) zoom keeps
   * pitch fixed and slides the target off the top of the screen as the
   * camera descends (94 示例「一缩放就看不到」的根因).
   *
   * @param delta - natural-log zoom factor: exp(delta) is the distance ratio
   *                (e.g. -0.22 ≈ move to 80 % = zoom in one notch)
   */
  zoom(delta: number): void {
    const pos = this.position;
    const s = Math.exp(delta);
    // 锚 = 视线中心与「当前纬度地表球」的交点；看天空未命中时：球外相机
    // 退回径向缩放，球内（水下/贴地）相机改沿视线推拉（见 else 分支注释）。
    const anchor = this._pickSurfaceCentre();
    let next: Cartesian3;
    if (anchor) {
      next = new Cartesian3(
        anchor.x + (pos.x - anchor.x) * s,
        anchor.y + (pos.y - anchor.y) * s,
        anchor.z + (pos.z - anchor.z) * s,
      );
    } else {
      // 球内相机：视线与两球面均无前向交点（c<0 被 _pickSurfaceCentre 跳过）。
      // 径向缩放在近地表是灾难——|p|≈1，×0.8 一格砍掉 0.2 个地球半径
      //（水下滚轮一格 -1273 km 实测）；而旧钳制又把相机抬出水面。改沿视线
      // 推拉：步长 = 缩放比 × 前向近出射距离（抬头 = 头顶水面米级；朝海床 =
      // 穿球 ~6371 km，钳到 ZOOM_DOLLY_MAX=100 m 保米级步长）。拉近朝目标
      // 前进、拉远后退出水，均为米级增量；球外相机保持径向语义（太空缩放）。
      const dir = Cartesian3.normalize(this.direction, new Cartesian3());
      const pd = Cartesian3.dot(pos, dir);
      const rSq = Cartesian3.magnitudeSquared(pos);
      let exitT = Infinity;
      for (const surface of [
        Camera.surfaceRadius(pos),
        Camera.wgs84Radius(pos),
      ]) {
        const c = rSq - surface * surface;
        if (c >= 0.0) continue;             // 该球外：径向语义
        const t = -pd + Math.sqrt(pd * pd - c); // 前向近出射根（球内恒 >0）
        if (t > 0.0 && t < exitT) exitT = t;
      }
      if (Number.isFinite(exitT)) {
        const step = (1.0 - s) * Math.min(exitT, Camera.ZOOM_DOLLY_MAX);
        next = new Cartesian3(pos.x + dir.x * step, pos.y + dir.y * step, pos.z + dir.z * step);
      } else {
        next = Cartesian3.multiplyByScalar(pos, s, new Cartesian3());
      }
    }
    // 贴地/上限钳制（规则与历史说明见 _setZoomedPosition；2026-12-01 抽出共用）
    this._setZoomedPosition(next);
    this._viewDirty = true;
  }

  /**
   * Intersection of the view-centre ray with the surface sphere at the
   * camera's latitude (WGS84 fast approximation). Used as the zoom anchor;
   * null when the view centre misses the ground.
   *
   * 双约定球面取最近正交点（2026-09-30 根因修复）：position 可能是压扁世界
   * 系（Globe/resolveDestination {lon,lat} 分支）或未压扁 WGS84 系（fromDegrees
   * 米制 ÷ EARTH_SCALE）。surfaceRadius 对未压扁坐标比真地表低 ~13km——浅视线
   * 与它的交点在几十公里外，zoom 锚过去每档把相机水平拖走数公里（97 页滚轮
   * 拉近白膜出画根因：300m/-45° 实测 tFlat=19439m vs tWgs=424m）。两球面都解、
   * 取最近正 t：真地表总在错系球面之前；相机位于某球面内部（c<0，正根是
   * 穿出点）时跳过该球面——压扁系相机在 wgs84 球面内部 ~13km，行为不变。
   */
  private _pickSurfaceCentre(): Cartesian3 | null {
    const dir = Cartesian3.normalize(this.direction, new Cartesian3());

    const b = 2.0 * Cartesian3.dot(this.position, dir);
    const r2 = Cartesian3.magnitudeSquared(this.position);
    let tMin = Infinity;
    for (const surface of [
      Camera.surfaceRadius(this.position),
      Camera.wgs84Radius(this.position),
    ]) {
      const c = r2 - surface * surface;
      if (c < 0.0) continue; // 相机在该球面内部：正根是穿出点，非可见地表
      const disc = b * b - 4.0 * c;
      if (disc < 0.0) continue; // 视线朝天，未命中该球面
      const t = (-b - Math.sqrt(disc)) * 0.5;
      if (t > 0.0 && t < tMin) tMin = t;
    }
    if (!Number.isFinite(tMin)) return null;
    return new Cartesian3(
      this.position.x + dir.x * tMin,
      this.position.y + dir.y * tMin,
      this.position.z + dir.z * tMin,
    );
  }

  /**
   * Position the camera looking at `target` from the offset described by a
   * {@link HeadingPitchRange} (Cesium `Camera.lookAt(target, offset)`).
   *
   * The camera is placed in the local east-north-up frame at `target`:
   * pitch −90° puts it directly above the target looking straight down,
   * pitch 0° places it on the local horizon, and heading rotates the
   * placement clockwise from north. `target` is ECEF in **metres** (e.g.
   * `Cartesian3.fromDegrees(...)`), `offset.range` is in metres.
   *
   * Passing `undefined` (some call sites unlock with `lookAt(undefined)`)
   * is a no-op. Unlike Cesium this camera is not transform-locked after the
   * call — orbit / zoom continue to work directly.
   */
  lookAt(target: Cartesian3 | undefined, offset: HeadingPitchRange): void {
    if (!target || !offset) return;
    const placement = Camera.lookAtPlacement(target, offset);
    this.position.x = placement.position.x;
    this.position.y = placement.position.y;
    this.position.z = placement.position.z;
    this._applyOrientation(placement.heading, placement.pitch, 0);
  }

  /**
   * Cesium compatibility unlock. The engine camera never holds a locked
   * transform, so `lookAtTransform(Matrix4.IDENTITY)` is a no-op that call
   * sites use after releasing a `trackedEntity`. Non-identity transforms are
   * rejected — use {@link Camera.lookAt} with an explicit target instead.
   */
  lookAtTransform(matrix: Matrix4): void {
    for (let i = 0; i < 16; i++) {
      if (Math.abs(matrix.values[i] - Matrix4.IDENTITY.values[i]) > 1e-12) {
        throw new Error(
          'Camera.lookAtTransform: only Matrix4.IDENTITY is supported (unlock); use lookAt(target, offset) instead'
        );
      }
    }
  }

  /**
   * Fly the camera so the given bounding sphere fills the view (Cesium
   * `flyToBoundingSphere`). `boundingSphere.center` is normalised ECEF,
   * `radius` metres. The offset defaults to heading 0 / pitch −90° / range
   * `2.5 × radius` (a comfortable framing of the sphere).
   */
  flyToBoundingSphere(
    boundingSphere: BoundingSphere,
    options?: { offset?: HeadingPitchRange; duration?: number }
  ): void {
    const offset = options?.offset;
    const hpr = new HeadingPitchRange(
      offset?.heading ?? 0,
      offset?.pitch ?? -Math.PI / 2,
      offset?.range ?? Math.max(boundingSphere.radius * 2.5, 1)
    );
    const targetMetres = Cartesian3.multiplyByScalar(
      boundingSphere.center,
      Camera.EARTH_SCALE,
      new Cartesian3()
    );
    const placement = Camera.lookAtPlacement(targetMetres, hpr);
    this.flyTo({
      destination: Cartesian3.multiplyByScalar(placement.position, Camera.EARTH_SCALE, new Cartesian3()),
      orientation: { heading: placement.heading, pitch: placement.pitch, roll: 0 },
      duration: options?.duration ?? 1.5,
    });
  }

  /**
   * Compute the camera placement for `lookAt(target, offset)`:
   * world position (normalised ECEF) plus the resulting view heading /
   * pitch. Exposed as a pure static so `flyToBoundingSphere` can reuse the
   * exact same geometry.
   *
   * Camera placement: elevation θ = pitch + π/2 above the local horizon as
   * seen from the target; the view then looks straight back at the target,
   * which makes the *view* pitch equal the offset pitch and the view heading
   * equal offset heading + π.
   *
   * 目标处的局部系取**大地 ENU**（{@link Camera.geodeticEastNorthUp}；Cesium lookAt 的
   * eastNorthUpToFixedFrame），与 `_applyOrientation` 在相机处的基准同一约定。
   */
  static lookAtPlacement(
    targetMetres: Cartesian3,
    offset: HeadingPitchRange
  ): { position: Cartesian3; heading: number; pitch: number } {
    const invS = 1.0 / Camera.EARTH_SCALE;
    const target = new Cartesian3(targetMetres.x * invS, targetMetres.y * invS, targetMetres.z * invS);
    const { east, north, up } = Camera.geodeticEastNorthUp(target);

    // Horizontal placement direction: heading clockwise from north.
    const cosH = Math.cos(offset.heading);
    const sinH = Math.sin(offset.heading);
    const hd = new Cartesian3(
      north.x * cosH + east.x * sinH,
      north.y * cosH + east.y * sinH,
      north.z * cosH + east.z * sinH
    );
    const theta = offset.pitch + Math.PI / 2; // elevation of camera above horizon
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const offsetDir = new Cartesian3(
      up.x * cosT + hd.x * sinT,
      up.y * cosT + hd.y * sinT,
      up.z * cosT + hd.z * sinT
    );
    const range = Math.max(offset.range, 1) * invS;
    return {
      position: new Cartesian3(
        target.x + offsetDir.x * range,
        target.y + offsetDir.y * range,
        target.z + offsetDir.z * range
      ),
      heading: offset.heading + Math.PI,
      pitch: offset.pitch,
    };
  }

  /**
   * Translate the camera position by a world-space delta, keeping the
   * orientation. Used by the tracked-entity follow logic to move the camera
   * in lockstep with its target.
   */
  translate(delta: Cartesian3): void {
    this.position.x += delta.x;
    this.position.y += delta.y;
    this.position.z += delta.z;
    this._viewDirty = true;
  }

  /**
   * Fly the camera to a destination along a great-circle path with a
   * parabolic altitude arch, animating over `duration` seconds (default 3).
   * Any user input (drag / wheel / pinch) or a new `flyTo` cancels the
   * current flight and invokes its `cancel` callback.
   */
  flyTo(options: FlyToOptions): void {
    this.cancelFlight();
    this._flight = new CameraFlightPath(this, options);
  }

  /** True while a camera flight is in progress. */
  get inFlight(): boolean {
    return this._flight !== null && !this._flight.finished;
  }

  /** Abort the active flight (if any) and fire its `cancel` callback. */
  cancelFlight(): void {
    const flight = this._flight;
    if (!flight) return;
    this._flight = null;
    flight.cancelCallback?.();
  }

  /**
   * Advance the active flight by `dtSeconds`.  Called once per frame by the
   * Viewer render loop; evaluates the flight and writes the result into this
   * camera.
   */
  updateFlight(dtSeconds: number): void {
    const flight = this._flight;
    if (!flight) return;

    flight.update(this, dtSeconds);

    if (flight.finished) {
      this._flight = null;
      flight.completeCallback?.();
    }
  }
  /**
   * Cast a ray from the camera through the given normalised device coordinates
   * and return the first intersection with the local ellipsoid surface
   * (radius from `Camera.surfaceRadius`; underwater cameras take the
   * near-range exit root through the overhead surface).
   * @param ndcX - normalised device X in [-1, 1] (right is positive)
   * @param ndcY - normalised device Y in [-1, 1] (up is positive)
   * @returns World-space intersection point, or null if the ray misses the globe.
   */
  pickGlobe(ndcX: number, ndcY: number): Cartesian3 | null {
    // World-space ray direction through the clicked pixel
    const rayDir = this.pickRayDirection(ndcX, ndcY, new Cartesian3());

    // 双约定球面取最近命中（与 _pickSurfaceCentre 同思路，2026-09-30）：
    // position 可能是压扁系（Globe/{lon,lat} 落点）或未压扁 WGS84 系
    //（fromDegrees 米制 ÷ EARTH_SCALE）。旧代码硬编码 |p|=1 单位球——压扁
    // 世界中纬度地表模长 ≈0.997（31°N 实测），相机恒在拾取球内部 → 近根
    // t<0 全拒 → pickGlobe 永远 null → 中键拖动无法启动（赤道外全纬度失效）。
    // 相机在某球面内部（水下）：出射根仅在近距（头顶水面，几米级）有效，
    // 对跖出射（~2 万 km）以 64 km 上限剔除。
    const b = 2.0 * Cartesian3.dot(this.position, rayDir);
    const r2 = Cartesian3.magnitudeSquared(this.position);
    let tMin = Infinity;
    for (const surface of [
      Camera.surfaceRadius(this.position),
      Camera.wgs84Radius(this.position),
    ]) {
      const c = r2 - surface * surface;
      const disc = b * b - 4.0 * c;
      if (disc < 0.0) continue; // 视线未命中该球面
      const sq = Math.sqrt(disc);
      let t = (-b - sq) * 0.5;          // 球外相机：可见侧近根
      if (t < 0) {
        const exitT = (-b + sq) * 0.5;  // 球内（水下）相机：近距出射根
        if (exitT < 0 || exitT > 0.01) continue;
        t = exitT;
      }
      if (t < tMin) tMin = t;
    }
    if (!Number.isFinite(tMin)) return null;
    const t = tMin;

    const hit = new Cartesian3(
      this.position.x + t * rayDir.x,
      this.position.y + t * rayDir.y,
      this.position.z + t * rayDir.z,
    );
    return Camera._clampHitToTerrain(hit, this.globe?.terrainLayer);
  }

  /**
   * Snap an ellipsoid hit onto the terrain surface with a fixed-point
   * iteration (max 3 steps): ECEF → geodetic lon/lat → `sampleHeight` →
   * surface ECEF at `1 + h / 6378137`, repeated until the sampled height
   * stops changing (< 1 cm). Terrain elevations shift the surface point,
   * which slightly moves its geodetic latitude, so one sample is not always
   * enough for full convergence.
   *
   * When no terrain layer is attached, or the sampler reports no data (0)
   * at the hit location, the original ellipsoid hit is returned unchanged.
   */
  private static _clampHitToTerrain(
    hit: Cartesian3,
    sampler: { sampleHeight(lon: number, lat: number): number } | null | undefined,
  ): Cartesian3 {
    if (!sampler) return hit;

    let point = hit;
    let prevHeight = Number.NaN;
    for (let i = 0; i < 3; i++) {
      const height = Camera._sampleTerrainHeight(point, sampler);
      if (!Number.isFinite(height) || height === 0.0) {
        // No terrain coverage here: keep the ellipsoid hit.
        return i === 0 ? hit : point;
      }
      if (Math.abs(height - prevHeight) < 0.01) break; // converged
      prevHeight = height;
      point = Measure.clampToTerrain(point, (lon, lat) => sampler.sampleHeight(lon, lat));
    }
    return point;
  }

  /**
   * Terrain elevation (metres) at a normalised ECEF point: geodetic lon/lat via
   * `Cartographic.fromCartesian` (point scaled to metres) — the keys the terrain
   * mesh is built with. Mesh vertices are placed from geodetic tile bounds
   * through `ecefFromLonLatHeight` (`QuantizedMeshDecoder`) and
   * `TerrainLayer.sampleHeight` interpolates on geodetic lon/lat; this is also
   * what `Measure.clampToTerrain` uses to rebuild the surface point.
   *
   * 2026-11-24 修复：旧实现按「线性压扁」反算（y/z 先除极半径比再 atan2），
   * 中纬度会查到偏西 ~0.07°、偏南 ~0.15°（≈18 km）的位置——那里没有地形
   * 数据时拾取点直接不贴地，有数据时贴的是 18 km 外的高程。
   */
  private static _sampleTerrainHeight(
    point: Cartesian3,
    sampler: { sampleHeight(lon: number, lat: number): number },
  ): number {
    const carto = Cartographic.fromCartesian(
      Cartesian3.multiplyByScalar(point, Camera.EARTH_SCALE, Camera._scratchEcefM),
      Camera._scratchCarto,
    );
    return sampler.sampleHeight(
      CesiumMath.toDegrees(carto.longitude),
      CesiumMath.toDegrees(carto.latitude),
    );
  }

  /**
   * Orbit the camera around a pivot point on the Earth's surface.
   * Horizontal delta rotates around the outward surface normal at the pivot
   * (heading); vertical delta tilts the camera toward/away from the horizon
   * (pitch).  Both axes pass through the pivot point so it stays fixed on
   * screen.
   * @param pivot        - 3D pivot in normalised ECEF (Earth radius = 1)
   * @param deltaHeading - heading rotation in radians (positive = rightward)
   * @param deltaPitch   - pitch rotation in radians (positive = tilt down)
   */
  orbitAroundPivot(pivot: Cartesian3, deltaHeading: number, deltaPitch: number): void {
    // Arm vector: from pivot to camera position
    const arm = new Cartesian3(
      this.position.x - pivot.x,
      this.position.y - pivot.y,
      this.position.z - pivot.z,
    );

    // ── Step 1: Heading — rotate arm and the full camera frame around the
    //   pivot's outward surface normal.  This spins the camera around the
    //   globe point while keeping the camera's orientation relative to the
    //   surface intact.
    const pivotNormal = new Cartesian3();
    Cartesian3.normalize(pivot, pivotNormal);
    Camera._rotateByAxis(arm,            pivotNormal, deltaHeading, arm);
    Camera._rotateByAxis(this.direction, pivotNormal, deltaHeading, this.direction);
    Camera._rotateByAxis(this.up,        pivotNormal, deltaHeading, this.up);
    Camera._rotateByAxis(this.right,     pivotNormal, deltaHeading, this.right);

    // ── Step 2: Pitch — rotate arm, direction and up around the camera's
    //   (already-updated) right axis.  right is the rotation axis so it does
    //   not change.  Save state first so we can cancel an over-rotation.
    const armX = arm.x, armY = arm.y, armZ = arm.z;
    const dirX = this.direction.x, dirY = this.direction.y, dirZ = this.direction.z;
    const upX  = this.up.x,        upY  = this.up.y,        upZ  = this.up.z;

    Camera._rotateByAxis(arm,            this.right, deltaPitch, arm);
    Camera._rotateByAxis(this.direction, this.right, deltaPitch, this.direction);
    Camera._rotateByAxis(this.up,        this.right, deltaPitch, this.up);

    // Reject the pitch if it would tip the camera past ~85° from nadir
    // (dot product with nadir direction < cos(85°) ≈ 0.087).
    const newPos = new Cartesian3(pivot.x + arm.x, pivot.y + arm.y, pivot.z + arm.z);
    const newNadir = new Cartesian3(-newPos.x, -newPos.y, -newPos.z);
    Cartesian3.normalize(newNadir, newNadir);
    if (Cartesian3.dot(this.direction, newNadir) < Camera._MAX_TILT_NADIR_DOT) {
      arm.x = armX; arm.y = armY; arm.z = armZ;
      this.direction.x = dirX; this.direction.y = dirY; this.direction.z = dirZ;
      this.up.x = upX;         this.up.y = upY;         this.up.z = upZ;
    }

    // ── Apply new position ────────────────────────────────────────────────────
    const wasAbove = Cartesian3.magnitude(this.position) >= Camera.surfaceRadius(this.position);
    this.position.x = pivot.x + arm.x;
    this.position.y = pivot.y + arm.y;
    this.position.z = pivot.z + arm.z;

    // Clamp to minimum altitude：贴当前纬度椭球地表 + 2 m 余量
    // （绝对 1.05 是单位球假设，椭球世界一拖拽就会把相机推到球面上方 319km）。
    // 仅当轨道步之前相机在地表之上时生效：水层是合法机位空间，旧 +127.6 m
    //（0.00002）余量把中键拖拽的水下相机一把抬出水面（96 页潜水视角）；
    // 水上相机被轨道步压进椭球时仍抬回地表 +2 m（防穿地意图不变）。
    const surface = Camera.surfaceRadius(this.position);
    const minR = surface + Camera.SURFACE_CLEARANCE;
    const r = Cartesian3.magnitude(this.position);
    if (wasAbove && r < minR) {
      const scale = minR / r;
      this.position.x *= scale;
      this.position.y *= scale;
      this.position.z *= scale;
    }

    this._viewDirty = true;
  }

  // ── Cesium 式输入原语（2026-12-01）────────────────────────────────────────
  // 以下方法供 Viewer 的鼠标控制按 CesiumJS ScreenSpaceCameraController 的习惯组合：
  // 左键 = spin3D（pan3D 抓住点跟指 / rotate3D / look3D / strafe，2026-12-03）；中键 / Ctrl+左键 /
  // Ctrl+右键倾斜 = tilt3D；滚轮缩放锚在光标下 = zoomTo。orbitAroundPivot 仍供 41 页与 Measure 测试直接调用。

  /**
   * 过某 NDC 点的世界空间视线方向（单位向量）。pickGlobe / 中键倾斜 / 滚轮锚点共用。
   * 半视场角按 Cesium 规则由 `Camera.tanHalfFovXY` 推导（fov 作用于较大边）。
   */
  pickRayDirection(ndcX: number, ndcY: number, result: Cartesian3): Cartesian3 {
    const { x: tanHalfFovX, y: tanHalfFovY } = Camera.tanHalfFovXY(
      this.frustum.fov, this.frustum.aspectRatio);
    result.x = this.direction.x + ndcX * tanHalfFovX * this.right.x + ndcY * tanHalfFovY * this.up.x;
    result.y = this.direction.y + ndcX * tanHalfFovX * this.right.y + ndcY * tanHalfFovY * this.up.y;
    result.z = this.direction.z + ndcX * tanHalfFovX * this.right.z + ndcY * tanHalfFovY * this.up.z;
    return Cartesian3.normalize(result, result);
  }

  /**
   * 绕地心的轴角旋转（位置与三轴一起转）——CesiumJS 左键拖动的「手指跟地」：
   * 把光标按下时抓住的地表点转到当前光标下，即绕 cross(n0, n1) 转 acos(n0·n1)
   * （n0 / n1 = 抓住点与目标点的地心单位向量）。任意视高、任意倾角下地物都贴着
   * 指尖走；按高度缩放灵敏度的旧近似在倾斜视角（视场中心地表比相机高度远）
   * 会漂。
   * @param axis - 单位轴
   */
  rotateAroundEarth(axis: Cartesian3, angle: number): void {
    if (!(angle > 1e-12) || !Number.isFinite(angle)) return;
    Camera._rotateByAxis(this.position, axis, angle, this.position);
    Camera._rotateByAxis(this.direction, axis, angle, this.direction);
    Camera._rotateByAxis(this.up,        axis, angle, this.up);
    Camera._rotateByAxis(this.right,     axis, angle, this.right);
    this._viewDirty = true;
  }

  /**
   * 手指跟地的一步（CesiumJS rotate3D 拾取式）：抓住的地表点 `grab` 固定，光标现在
   * 脚下的点为 `target`；绕地心转 R(target → grab)。地面看起来转了 R⁻¹，grab 从光标
   * 原位移到 target 原来的位置——即光标处。转角 = 两点地心夹角 ≈ 光标角位移 ×
   * (相机到 grab 的距离 / R)，任意高度、倾角、离屏距离都贴指。
   */
  rotateAroundEarthPicks(grab: Cartesian3, target: Cartesian3): void {
    const nG = Cartesian3.normalize(grab, new Cartesian3());
    const nT = Cartesian3.normalize(target, new Cartesian3());
    const axis = Cartesian3.cross(nT, nG, new Cartesian3());
    const len = Cartesian3.magnitude(axis);
    if (len <= 1e-14) return;
    Cartesian3.normalize(axis, axis);
    const cosA = CesiumMath.clamp(Cartesian3.dot(nT, nG), -1, 1);
    this.rotateAroundEarth(axis, Math.acos(cosA));
  }

  // ── 左键拖拽：CesiumJS ScreenSpaceCameraController.spin3D 逐句移植（2026-12-03）────
  // 对照 @cesium/engine 22.1.0 Source/Scene/ScreenSpaceCameraController.js：spin3D 1906 / pan3D 2102 /
  // rotate3D 2025 / look3D 2737 / strafe 1865 / continueStrafing 1267 / getStrafeStartPositionUnderground
  // 1244，以及 Scene/Camera.js pickEllipsoid3D 2838 / rotate 2027 / rotateRight 2144 / rotateUp 2071。
  // 旧实现每步在 h=0 球面（pickGlobe）抓两点转 R(target→grab)：地形页每步比 Cesium 大 17.5%——Cesium
  // 在**地心球 R = |P₀|**（P₀ = 按下位置的深度拾取点，含地形高）上求两射线交点，|P₀| 越大射线打得越近、
  // 每像素球面间距越小；松手惯性也是 Cesium maintainInertia（按住 <0.4 s 才启用）而非旧 0.8^(dt·60)。

  /**
   * 地形感知的按下点（Cesium pickPosition 的解析回退）：按下位置射线与地形的交点。
   * 射线 ∩ WGS84 椭球得 h=0 交点；该处地形高 >0 时真交点在它之前——在 [相机, 椭球交点] 上对
   * 「射线处大地高 − 地形高」二分 14 次（米级）。无地形层 / 地形不高于椭球 / 相机在地下 → 椭球交点；
   * 水下相机只认 ≤64 km 的近出射点（同 pickGlobe 口径）。椭球脱靶 → null。
   * 地下相机的拖拽拾取不走这里（Cesium 地下剔除背面 = 取射线穿出地表点），见 {@link pickPositionOnTerrain}。
   */
  pickTerrainOnRay(ndcX: number, ndcY: number): Cartesian3 | null {
    const dir = this.pickRayDirection(ndcX, ndcY, Camera._scratchSpinDir);
    const interval: RayInterval = { start: 0, stop: 0 };
    if (!Camera._rayEllipsoid(this.position, dir, interval)) return null;
    let t = interval.start;
    if (t === 0 && interval.stop > 0) {
      if (interval.stop > 0.01) return null;
      t = interval.stop;
    }
    const hit = Camera._rayPoint(this.position, dir, t, new Cartesian3());
    const layer = this.globe?.terrainLayer;
    if (!layer) return hit;
    const hitHeight = Camera._sampleTerrainHeight(hit, layer);
    // 地形不高于椭球，或相机不比该处地形高（地下 / 贴地）：椭球交点即可
    if (!(hitHeight > 0.0) || this._geodeticHeightMetres() <= hitHeight) return hit;
    let lo = 0.0;
    let hi = t;
    for (let i = 0; i < 14; i++) {
      const mid = 0.5 * (lo + hi);
      const p = Camera._rayPoint(this.position, dir, mid, Camera._scratchSpinA);
      const carto = Cartographic.fromCartesian(
        Cartesian3.multiplyByScalar(p, Camera.EARTH_SCALE, Camera._scratchEcefM),
        Camera._scratchSpinCarto,
      );
      const rayHeight = carto.height * Camera.EARTH_SCALE; // 先读：_sampleTerrainHeight 会复用同一草稿
      const above = rayHeight - Camera._sampleTerrainHeight(p, layer);
      if (above > 0.0) lo = mid; else hi = mid;
    }
    return Camera._rayPoint(this.position, dir, 0.5 * (lo + hi), new Cartesian3());
  }

  /** scene.cameraUnderground（Scene.js 4144-4166）：相机大地高严格低于脚下地表高（无地形层取 0）。 */
  get isCameraUnderground(): boolean {
    return this._cameraUnderground();
  }

  /**
   * P₀ / pivot 的解析拾取——CesiumJS SSC pickPosition（1145-1183）里 globe 射线求交那一半，剔除背面
   * 开关 = !cameraUnderground：地上 = {@link pickTerrainOnRay}（射线 ∩ 地形）；地下 = {@link _pickUndergroundExit}
   * （射线从地下穿出地表的点：远侧出射 / 头顶地表）。深度拾取（GBuffer）由 Viewer 在地上优先使用；
   * 地下不用（引擎 GBuffer 没有 Cesium 的背面渲染语义，实测回读落在离射线的 h=0 点 / 零向量）。
   */
  pickPositionOnTerrain(ndcX: number, ndcY: number): Cartesian3 | null {
    if (!this._cameraUnderground()) return this.pickTerrainOnRay(ndcX, ndcY);
    return this._pickUndergroundExit(this.pickRayDirection(ndcX, ndcY, Camera._scratchSpinDir));
  }

  /**
   * 地下相机的拾取（CesiumJS globe.pickWorldCoordinates 在 cullBackFaces=false 下的语义）：相机在地表之下，
   * 射线穿出地表的那个点——平视 / 朝下 = 远侧出射点（≫ 10 km：SSC 只拿它判「太远」→ strafe / tilt 改用离地
   * 距离），朝上 = 头顶地表。沿射线取几何步长（1 m × 1.35^k）找首个「大地高 ≥ 地形高」的采样，再二分 24 次
   * 到分米级。上界 2R：远侧出射点在 ~0.75R 处，而那一带的几何步长已到 ~10³ km，上界必须留出比步长更大的余量
   * 才能保证有采样落在穿出点之外（二分把 ~10³ km 的区间收敛到米级）。搜不到穿出点 → null。
   * @param dir 按下位置的视线方向（单位向量，{@link pickRayDirection}）
   */
  private _pickUndergroundExit(dir: Cartesian3): Cartesian3 | null {
    const layer = this.globe?.terrainLayer;
    // 大地高 − 地形高（m）：先读 carto.height，_sampleTerrainHeight 会复用同一草稿
    const above = (t: number): number => {
      const p = Camera._rayPoint(this.position, dir, t, Camera._scratchSpinA);
      const carto = Cartographic.fromCartesian(
        Cartesian3.multiplyByScalar(p, Camera.EARTH_SCALE, Camera._scratchEcefM),
        Camera._scratchSpinCarto,
      );
      const height = carto.height * Camera.EARTH_SCALE;
      return height - (layer ? Camera._sampleTerrainHeight(p, layer) : 0.0);
    };
    const tMax = 2.0;
    let lo = 0.0;
    let hi = 1.0 / Camera.EARTH_SCALE;
    for (; hi < tMax; lo = hi, hi *= 1.35) {
      if (above(hi) < 0.0) continue;
      for (let i = 0; i < 24; i++) {
        const mid = 0.5 * (lo + hi);
        if (above(mid) < 0.0) lo = mid; else hi = mid;
      }
      return Camera._rayPoint(this.position, dir, 0.5 * (lo + hi), new Cartesian3());
    }
    return null;
  }

  /**
   * 滚轮缩放锚点（CesiumJS SSC handleZoom 的 _zoomWorldPosition = pickPosition(startPosition)，627-664：
   * 光标位置变化才重新拾取）。有地形层 → 真·「射线 ∩ 地形」（{@link pickTerrainOnRay}：倾斜地形处比
   * 「h=0 求交再贴地形高」的 pickGlobe 水平差可达数百米，锚点不在光标视线上）；无地形层 / 脱靶 →
   * {@link pickGlobe}（椭球求交）；天空 → null（调用方退回视场中心缩放）。
   */
  wheelAnchor(ndcX: number, ndcY: number): Cartesian3 | null {
    const onTerrain = this.globe?.terrainLayer ? this.pickTerrainOnRay(ndcX, ndcY) : null;
    return onTerrain ?? this.pickGlobe(ndcX, ndcY);
  }

  /**
   * 射线 ∩ 以地心为心、半径 radius 的球（归一化单位）：Cesium Camera.pickEllipsoid3D 的取根规则——
   * start > 0 取近交点，否则（相机在球内）取出射点；射线背向 / 相切脱靶 → null。
   */
  pickOnSphere(ndcX: number, ndcY: number, radius: number): Cartesian3 | null {
    const dir = this.pickRayDirection(ndcX, ndcY, Camera._scratchSpinDir);
    const interval: RayInterval = { start: 0, stop: 0 };
    if (!Camera._raySphere(this.position, dir, radius, interval)) return null;
    if (!(interval.start > 0.0) && !(interval.stop > 0.0)) return null;
    const t = interval.start > 0.0 ? interval.start : interval.stop;
    return Camera._rayPoint(this.position, dir, t, new Cartesian3());
  }

  /**
   * 左键拖拽一步（CesiumJS spin3D，LEFT_DRAG 的 3D 动作；Viewer 每个 move 事件调一次，惯性帧以合成
   * 像素位置调）。start = 上一事件光标（movement.startPosition），end = 当前光标；W/H = canvas CSS 尺寸。
   *
   * 首个 move（{@link PanState.undecided}）按 Cesium 分派表定模式并粘住：
   * - 离地 < 150 km：P₀ = 按下位置拾取（{@link PanState.p0}；地下相机 = {@link pickPositionOnTerrain} 的
   *   射线穿出地表点）——没拾到 → **look**（原地环视）；
   *   地下相机 → **strafe**（起点 = 按下射线上 |cam − P₀| 处，P₀ 是远侧出射点时改用离地距离 |地形高 − 相机高|，
   *   SSC 1244-1263：纯平移、不旋转）；掠射（|dot(ray, n(P₀))| < 0.05）/ |cam| < |P₀| → **strafe**（沿 P₀ 切面平移）；
   *   否则 **pan**：球 R = |P₀|；
   * - 否则按下位置射线 ∩ 椭球有解 → **pan**（球 R = |椭球交点|）；
   * - 否则离地 > 7500 km → **rotate**（固定速率）；否则 → **look**。
   *
   * 之后每帧：pan = p₀ = ray(start) ∩ 球、p₁ = ray(end) ∩ 球，刚体转 R(p₁ → p₀)（抓住点跟指，pitch/heading
   * 数学上不变，|cam| 不变）；任一脱靶 → 粘性切 rotate。rotate3D：rate = clamp((ρ−R)/R, 1/5000, 1.77)
   * （ρ = |cam|，R = 赤道半径；近地恒 1/5000），Δφ = rate·min(−dx/W, 0.1)·2π 绕相机 up、
   * Δθ = rate·min(−dy/H, 0.1)·π 绕（已更新的）相机 right（各为右手 +角）。look 复用 tilt 的 look3D。
   * 相机已低于 pan 球（|cam| < R）→ 本帧不动（Cesium 1930-1936）。末尾 adjustHeightForTerrain
   * （Cesium update() 对任何输入后的碰撞检测）。
   */
  spin3D(state: PanState, startX: number, startY: number, endX: number, endY: number, W: number, H: number): void {
    if (!(W > 0) || !(H > 0)) return;
    const dx = endX - startX;
    const dy = endY - startY;
    if (state.undecided) {
      state.undecided = false;
      this._dispatchSpin3D(state, startX, startY, endX, endY, W, H);
    } else if (state.mode === 'look') {
      this._look3D(state, dx, dy, W, H, startX, startY);
    } else if (state.mode === 'rotate') {
      this._rotate3DSpin(dx, dy, W, H);
    } else if (state.mode === 'strafe') {
      this._continueStrafing(state, dx, dy, W, H);
    } else {
      // Pan action is no longer valid if camera moves below the pan ellipsoid
      if (Cartesian3.magnitude(this.position) < state.radius) return;
      this._pan3D(state, startX, startY, endX, endY, W, H);
    }
    this._adjustHeightForTerrain();
  }

  /** spin3D 首帧分派（SSC 1945-2020）。 */
  private _dispatchSpin3D(
    state: PanState, startX: number, startY: number, endX: number, endY: number, W: number, H: number,
  ): void {
    const dx = endX - startX;
    const dy = endY - startY;
    const heightM = this._geodeticHeightMetres();
    if (heightM < Camera.PAN_MIN_PICKING_TERRAIN_HEIGHT) {
      const p0 = state.p0;
      if (p0 === null) {
        state.mode = 'look';
        this._look3D(state, dx, dy, W, H, startX, startY);
        return;
      }
      let strafing: boolean;
      if (this._cameraUnderground()) {
        strafing = true;
        state.strafeStart = this._strafeStartUnderground(startX, startY, W, H, p0);
      } else {
        const ray = this.pickRayDirection((startX / W) * 2 - 1, 1 - (startY / H) * 2, Camera._scratchSpinDir);
        const normal = Camera._geodeticUp(p0);
        strafing = Math.abs(Cartesian3.dot(ray, normal)) < Camera.PAN_TANGENT_PICK_DOT
          || Cartesian3.magnitude(this.position) < Cartesian3.magnitude(p0);
        if (strafing) state.strafeStart = p0.clone();
      }
      if (strafing) {
        state.mode = 'strafe';
        state.strafeEndX = startX;
        state.strafeEndY = startY;
        this._strafe(state, endX, endY, W, H);
        return;
      }
      state.mode = 'pan';
      state.radius = Cartesian3.magnitude(p0);
    } else {
      // camera.pickEllipsoid(startPosition, WGS84)：椭球交点（这里同样以 |交点| 的球近似求 p₁）
      const interval: RayInterval = { start: 0, stop: 0 };
      const dir = this.pickRayDirection((startX / W) * 2 - 1, 1 - (startY / H) * 2, Camera._scratchSpinDir);
      if (!Camera._rayEllipsoid(this.position, dir, interval)) {
        if (heightM > Camera.TILT_MIN_TRACKBALL_HEIGHT) {
          state.mode = 'rotate';
          this._rotate3DSpin(dx, dy, W, H);
        } else {
          state.mode = 'look';
          this._look3D(state, dx, dy, W, H, startX, startY);
        }
        return;
      }
      const pick = Camera._rayPoint(this.position, dir, interval.start > 0 ? interval.start : interval.stop, new Cartesian3());
      state.p0 = pick;
      state.mode = 'pan';
      state.radius = Cartesian3.magnitude(pick);
    }
    this._pan3D(state, startX, startY, endX, endY, W, H);
  }

  /**
   * pan3D（SSC 215-2241 的 globe 分支：globe 存在时不走 _panLastWorldPosition 平移，两交点都由
   * pickEllipsoid 求得）：p₀ = ray(start) ∩ 球、p₁ = ray(end) ∩ 球；任一脱靶 → _rotating 粘性切
   * rotate3D；否则 normalize 后 dot < 1 且 cross ≠ 0 → camera.rotate(cross(p₀,p₁), acos(dot))——
   * Cesium rotate 为右手 −angle，等价于 {@link rotateAroundEarthPicks}(p₀, p₁) 的 R(p₁ → p₀)。
   */
  private _pan3D(
    state: PanState, startX: number, startY: number, endX: number, endY: number, W: number, H: number,
  ): void {
    const p0 = this.pickOnSphere((startX / W) * 2 - 1, 1 - (startY / H) * 2, state.radius);
    const p1 = this.pickOnSphere((endX / W) * 2 - 1, 1 - (endY / H) * 2, state.radius);
    if (p0 === null || p1 === null) {
      state.mode = 'rotate';
      this._rotate3DSpin(endX - startX, endY - startY, W, H);
      return;
    }
    this.rotateAroundEarthPicks(p0, p1);
  }

  /**
   * rotate3D（SSC 2025-2088，3D 场景无 constrainedAxis）：rho = |cam|（m），
   * rate = clamp(_rotateFactor·(rho − _rotateRateRangeAdjustment), 1/5000, 1.77)，3D 下
   * _rotateFactor = 1/R、_rotateRateRangeAdjustment = R（R = 赤道半径）→ 近地为负钳到 1/5000；
   * phi = (start.x − end.x)/W、theta = (start.y − end.y)/H 各 Math.min 钳 0.1；
   * rotateRight(Δφ) = camera.rotate(up, −Δφ) = 右手 +Δφ 绕相机 up；rotateUp(Δθ) = camera.rotate(right, −Δθ)
   * = 右手 +Δθ 绕（已更新的）相机 right；末尾 right = direction × up、up = right × direction（Cesium rotate）。
   */
  private _rotate3DSpin(dx: number, dy: number, W: number, H: number): void {
    const rho = Cartesian3.magnitude(this.position) * Camera.EARTH_SCALE;
    const rotateRate = CesiumMath.clamp(
      (rho - Camera.EARTH_SCALE) / Camera.EARTH_SCALE, Camera.TILT_MIN_ROTATE_RATE, Camera.TILT_MAX_ROTATE_RATE,
    );
    const phiRatio = Math.min(-dx / W, Camera.TILT_MAX_MOVEMENT_RATIO);
    const thetaRatio = Math.min(-dy / H, Camera.TILT_MAX_MOVEMENT_RATIO);
    const deltaPhi = rotateRate * phiRatio * CesiumMath.TWO_PI;
    const deltaTheta = rotateRate * thetaRatio * Math.PI;
    const up = this.up.clone();
    Camera._rotateByAxis(this.position, up, deltaPhi, this.position);
    Camera._rotateByAxis(this.direction, up, deltaPhi, this.direction);
    Camera._rotateByAxis(this.up, up, deltaPhi, this.up);
    const right = Cartesian3.cross(this.direction, this.up, new Cartesian3());
    Cartesian3.normalize(right, right);
    Camera._rotateByAxis(this.position, right, deltaTheta, this.position);
    Camera._rotateByAxis(this.direction, right, deltaTheta, this.direction);
    Cartesian3.cross(this.direction, this.up, this.right);
    Cartesian3.normalize(this.right, this.right);
    Cartesian3.cross(this.right, this.direction, this.up);
    Cartesian3.normalize(this.up, this.up);
    this._viewDirty = true;
  }

  /** scene.cameraUnderground && defined(globe)：相机大地高严格低于脚下地形高（无地形层取 0 = Scene globeHeight ?? 0）。 */
  private _cameraUnderground(): boolean {
    const layer = this.globe?.terrainLayer;
    const globeHeight = layer ? Camera._sampleTerrainHeight(this.position, layer) : 0.0;
    return this._geodeticHeightMetres() < globeHeight;
  }

  /** getDistanceFromSurface（SSC 1187-1208）：|globeHeight − 相机大地高|（m），地下 strafe 起点 / tilt pivot / 碰撞抬升共用。 */
  private _distanceFromSurface(): number {
    const layer = this.globe?.terrainLayer;
    const globeHeight = layer ? Camera._sampleTerrainHeight(this.position, layer) : 0.0;
    return Math.abs(globeHeight - this._geodeticHeightMetres());
  }

  /**
   * 手势开始时由 Viewer 调用：记录相机此刻是否在地面之上（大地高 ≥ 脚下地形高，无地形层取 0，即
   * {@link _cameraUnderground} 取反）。已在水面 / 地形之下开始的手势（96 页潜水视角等）整段不抬——水层是
   * 合法机位空间，旧 +127.6 m 余量曾把水下相机一把抬出水面（orbitAroundPivot 的 wasAbove 同款守卫）。
   * Cesium 没有这层自动保护，潜水页面需自行 enableCollisionDetection = false（已记录的偏离）。
   */
  armCollisionDetection(): void {
    this._collisionArmed = !this._cameraUnderground();
  }

  /** 当前手势的碰撞检测是否启用（手势开始时相机在地面之上；诊断 / 测试用）。 */
  get collisionArmed(): boolean {
    return this._collisionArmed;
  }

  /**
   * getStrafeStartPositionUnderground（SSC 1244-1263）：地下相机的 strafe 起点 = 按下射线上距相机
   * |cam − P₀| 的点（P₀ = 头顶地表的近拾取）；该距离 > 10000 m（P₀ 是远侧出射点）时改用离地距离
   * |地形高 − 相机高|。UG/U5 平视实测：Cesium +31 m / 0 m（80 px）都走后一支。
   */
  private _strafeStartUnderground(startX: number, startY: number, W: number, H: number, p0: Cartesian3): Cartesian3 {
    const dir = this.pickRayDirection((startX / W) * 2 - 1, 1 - (startY / H) * 2, Camera._scratchSpinDir);
    let distance = Cartesian3.magnitude(Cartesian3.subtract(p0, this.position, Camera._scratchSpinA));
    if (distance * Camera.EARTH_SCALE > Camera.PAN_MAX_UNDERGROUND_PICK_DISTANCE) {
      distance = this._distanceFromSurface() / Camera.EARTH_SCALE;
    }
    return Camera._rayPoint(this.position, dir, distance, new Cartesian3());
  }

  /**
   * strafe（SSC 1865-1896）：end 光标射线 ∩ 平面（过 strafeStart、法线 = 相机 direction），相机平移
   * strafeStart − 交点（朝向不变）。
   */
  private _strafe(state: PanState, endX: number, endY: number, W: number, H: number): void {
    const start = state.strafeStart;
    if (start === null) return;
    const dir = this.pickRayDirection((endX / W) * 2 - 1, 1 - (endY / H) * 2, Camera._scratchSpinDir);
    // IntersectionTests.rayPlane：分母 |dot(normal, direction)| ≤ EPSILON15 且原点不在平面上 → 无交
    const denominator = Cartesian3.dot(this.direction, dir);
    if (Math.abs(denominator) <= CesiumMath.EPSILON15) return;
    const t = Cartesian3.dot(
      Cartesian3.subtract(start, this.position, Camera._scratchSpinA), this.direction,
    ) / denominator;
    if (t < 0.0) return;
    this.position.x += start.x - (this.position.x + dir.x * t);
    this.position.y += start.y - (this.position.y + dir.y * t);
    this.position.z += start.z - (this.position.z + dir.z * t);
    this._viewDirty = true;
  }

  /** continueStrafing（SSC 1267-1280）：end 光标按增量累加（惯性帧只给增量）后 strafe。 */
  private _continueStrafing(state: PanState, dx: number, dy: number, W: number, H: number): void {
    state.strafeEndX += dx;
    state.strafeEndY += dy;
    this._strafe(state, state.strafeEndX, state.strafeEndY, W, H);
  }

  // ── 中键倾斜：CesiumJS ScreenSpaceCameraController.tilt3D 逐句移植（2026-12-02）────
  // 对照 @cesium/engine 22.1.0 Source/Scene/ScreenSpaceCameraController.js：tilt3D 2409 /
  // tilt3DOnEllipsoid 2454 / tilt3DOnTerrain 2536 / rotate3D 2025 / adjustHeightForTerrain
  // 2897，以及 Scene/Camera.js rotateVertical 2080。Cesium 用 camera._setTransform(ENU)
  // 把 position/direction/up 变到 pivot 局部系（米制）再 rotate；这里用 TiltFrame 做
  // 同样的基变换，旋转轴 / 角度 / 钳制逐条对应。

  /**
   * 中键倾斜一步（MIDDLE_DRAG / Ctrl+LEFT_DRAG / Ctrl+RIGHT_DRAG 共用一个动作）。
   * 相机离地 > 15000 m → 走 tilt3DOnEllipsoid：pivot = 屏幕中心射线 ∩ 椭球（每帧重算）；
   * 否则 tilt3DOnTerrain：pivot = 按下位置拾取（整段拖拽含惯性期复用缓存），拾不到 → 按下位置
   * 射线 ∩ 椭球，再拾不到且高度 ≤ 7500 km → 粘性切到 look3D（朝天空拖 = 原地环视）。
   * 粘性按 Cesium SSC 2421-2449 原机制：入口在 pivotRecorded 为 false 时复位 onEllipsoid/looking
   * （_tiltCenterMousePosition ≠ 按下位置），而只有地形路径/look 回退会记录按下位置——所以
   * 从 >15 km 起步的拖拽每帧复位（降到 15 km 以下切回地形路径），走过地形路径的拖拽才粘。
   * 角度 Δφ = 1.77·2π·(−dx/W)、Δθ = 1.77·π·(−dy/H)（比例只钳左拖/上拖的 >0.1，与 Cesium
   * Math.min 一致）：向右拖 heading 增大（顺时针公转）；向下拖相机绕 pivot 升向天顶（钳在天顶前
   * 1e-4 rad）；向上拖降到地平线（贴地由碰撞检测抬回）。pivot 局部 ENU 取大地法线。
   * @param state    本次拖拽的粘性状态（Viewer 按下时新建）
   * @param dx       本事件增量（CSS px，end − start），不是从按下点累计
   * @param dy       同上，向下为正
   * @param W        canvas.clientWidth
   * @param H        canvas.clientHeight
   * @param startX   本事件起点窗口 x（look3D 要用绝对位置算射线夹角；缺省 = 按下位置）
   * @param startY   本事件起点窗口 y
   */
  tilt3D(state: TiltState, dx: number, dy: number, W: number, H: number, startX?: number, startY?: number): void {
    if (!(W > 0) || !(H > 0)) return;
    if (!state.pivotRecorded) {
      state.onEllipsoid = false;
      state.looking = false;
    }
    if (state.looking) {
      this._look3D(state, dx, dy, W, H, startX, startY);
      return;
    }
    const heightM = this._geodeticHeightMetres();
    if (state.onEllipsoid || heightM > Camera.TILT_MIN_COLLISION_TERRAIN_HEIGHT) {
      state.onEllipsoid = true;
      this._tilt3DOnEllipsoid(state, dx, dy, W, H, heightM, startX, startY);
      // update() 级碰撞检测（椭球路径只抬高度，不做视线同步）
      this._adjustHeightForTerrain();
    } else {
      this._tilt3DOnTerrain(state, dx, dy, W, H, startX, startY);
    }
  }

  /** 惯性启用门：按住时长 < inertiaMaxClickTimeThreshold（400 ms）才给惯性。 */
  static tiltInertiaEnabled(pressTime: number, releaseTime: number): boolean {
    return releaseTime - pressTime < Camera.TILT_INERTIA_MAX_CLICK_MS;
  }

  /**
   * tilt3DOnEllipsoid 的贴地早退判据（SSC 2463-2468）：height − 0.25·minimumZoomDistance − 1
   * < 1e-3 且向上拖 → 禁止再向地平线倾。只在粘性走上椭球路径的拖拽降到贴地时触发。
   */
  static tiltGroundedEarlyReturn(heightM: number, dy: number): boolean {
    return heightM - Camera.TILT_MIN_ZOOM_DISTANCE * 0.25 - 1.0 < 1e-3 && dy < 0;
  }

  /**
   * 松手惯性的一帧增量（CesiumJS maintainInertia）：d = exp(−tau·t)，增量 = 最后一次
   * 位移 × 0.5 × d，模长 < 0.5 px 返回 null（停）。位移为 0（鼠标已停住）也不启用。
   * elapsedSec ≤ 0（首帧时钟早于松手时刻）按 0 算 → d = 1、首帧增量 = 位移 × 0.5 全额
   * （Cesium 两处都用 new Date() 不会出负值；这里 rAF 帧时间戳可能早于同一帧内的 mouseup）。
   * @param lastMove  松手前最后一个 move 事件（start = 上一事件位置，end = 当前）
   * @param elapsedSec 松手至今秒数
   */
  static tiltInertiaStep(
    lastMove: { sx: number; sy: number; ex: number; ey: number },
    elapsedSec: number,
  ): { dx: number; dy: number } | null {
    const mx = (lastMove.ex - lastMove.sx) * 0.5;
    const my = (lastMove.ey - lastMove.sy) * 0.5;
    if (mx === 0 && my === 0) return null;
    const d = !(elapsedSec > 0) ? 1 : Math.exp(-Camera.TILT_INERTIA_TAU * elapsedSec);
    const dx = mx * d;
    const dy = my * d;
    if (!Number.isFinite(dx) || !Number.isFinite(dy) || Math.hypot(dx, dy) < Camera.TILT_INERTIA_STOP_PX) {
      return null;
    }
    return { dx, dy };
  }

  /** tilt3DOnEllipsoid（SSC 2454-2534）：pivot = 屏幕中心射线 ∩ 椭球，绕 pivot 的 ENU 竖轴（yaw）+ 过 pivot 的水平轴（pitch）刚体旋转。 */
  private _tilt3DOnEllipsoid(
    state: TiltState, dx: number, dy: number, W: number, H: number, heightM: number, startX?: number, startY?: number,
  ): void {
    // 贴地且向上拖：禁止再向地平线倾
    if (Camera.tiltGroundedEarlyReturn(heightM, dy)) return;

    // pivot = 屏幕中心射线 ∩ 椭球（每帧重算，不看鼠标）
    const dir = Cartesian3.normalize(this.direction, new Cartesian3());
    const interval: RayInterval = { start: 0, stop: 0 };
    let center: Cartesian3 | null;
    if (Camera._rayEllipsoid(this.position, dir, interval)) {
      center = Camera._rayPoint(this.position, dir, interval.start, new Cartesian3());
    } else if (heightM > Camera.TILT_MIN_TRACKBALL_HEIGHT) {
      center = Camera._grazingAltitudeLocation(this.position, dir);
      if (center === null) return;
    } else {
      // 屏幕中心朝天且 ≤ 7500 km：粘性切 look3D，本帧即环视（SSC 2498-2507）
      state.looking = true;
      state.pivotRecorded = true;
      this._look3D(state, dx, dy, W, H, startX, startY);
      return;
    }
    state.center = center;

    const frame = Camera._geodeticFrame(center);
    this._tiltRotate3D(frame, dx, dy, W, H, Camera._LOCAL_Z, false, false);
  }

  /**
   * tilt3DOnTerrain（SSC 2536-2728）：按下位置拾取 pivot；两段式——第一段在 verticalCenter
   * 的 ENU 里做 pitch（rotate3D rotateOnlyVertical=true → 只 rotateUp），第二段在 pivot 的
   * ENU 里做 yaw（rotateOnlyHorizontal=true → 只 rotateRight），再做碰撞检测。
   * 注意 Cesium 的参数名与直觉相反：rotateOnlyVertical 守卫的是 rotateUp（绕水平轴俯仰），
   * rotateOnlyHorizontal 守卫 rotateRight（绕竖轴偏航）。按下位置在屏幕竖中线上时
   * verticalCenter 与 pivot 重合（同一射线、球与椭球在 pivot 相切）。
   */
  private _tilt3DOnTerrain(
    state: TiltState, dx: number, dy: number, W: number, H: number, startX?: number, startY?: number,
  ): void {
    const underground = this._cameraUnderground();
    // pivot 缓存按 Cesium 口径以「按下位置已被地形路径记录」为准（_tiltCenterMousePosition ==
    // startPosition → 复用 _tiltCenter）；椭球路径写的 state.center 只是诊断值，不作缓存依据。
    let center: Cartesian3 | null;
    if (state.pivotRecorded && state.center !== null) {
      center = state.center;
    } else {
      center = this._pickTiltPivot((state.pressX / W) * 2 - 1, 1 - (state.pressY / H) * 2);
      if (center === null) {
        if (this._geodeticHeightMetres() > Camera.TILT_MIN_TRACKBALL_HEIGHT) return;
        // 按下位置朝天且 ≤ 7500 km：粘性切 look3D，本帧即环视（SSC 2555-2567）
        state.looking = true;
        state.pivotRecorded = true;
        this._look3D(state, dx, dy, W, H, startX, startY);
        return;
      }
      state.center = center;
      state.pivotRecorded = true; // SSC 2580：_tiltCenterMousePosition = startPosition
    }

    // verticalCenter：屏幕竖中线上、与 pivot 同一屏幕行、半径 |center| 的球面点
    const mag = Cartesian3.magnitude(center);
    const vDir = this.pickRayDirection(0, 1 - (state.pressY / H) * 2, new Cartesian3());
    const interval: RayInterval = { start: 0, stop: 0 };
    if (!Camera._raySphere(this.position, vDir, mag, interval)) return;
    const t = Cartesian3.magnitude(this.position) > mag ? interval.start : interval.stop;
    const verticalCenter = Camera._rayPoint(this.position, vDir, t, new Cartesian3());

    const frame = Camera._geodeticFrame(center);
    const verticalFrame = Camera._sphereFrame(verticalCenter);

    // 第一段（verticalCenter 系，只 rotateUp = pitch）：相机 right 与轨道切向反向（dot < 0）
    // 且——地上向上拖 / 地下向下拖（SSC 2636-2644：movementDelta = start.y − end.y < 0 为地下分支）
    // → 去掉约束轴（绕相机 right、不钳天顶），防止越过 up 轴翻转
    let constrainedAxis: Cartesian3 | null = Camera._LOCAL_Z;
    const tangent = Cartesian3.cross(verticalCenter, this.position, new Cartesian3());
    if (Cartesian3.dot(this.right, tangent) < 0.0 && (underground ? dy > 0.0 : dy < 0.0)) constrainedAxis = null;
    this._tiltRotate3D(verticalFrame, dx, dy, W, H, constrainedAxis, true, false);
    // 第二段（pivot 系，只 rotateRight = yaw；无约束轴时绕相机 up 自旋）
    this._tiltRotate3D(frame, dx, dy, W, H, constrainedAxis, false, true);
    // SSC 2659-2678 的 roll 摆正只在 camera.constrainedAxis 被外部设定时执行，3D 下恒 undefined → 略

    // 碰撞检测：相机低于 地形高 + minimumZoomDistance → 抬回；抬升量化为绕 verticalCenter
    // 的旋转同步给 direction/up，视线不跳（SSC 2688-2727）
    const original = this.position.clone();
    this._adjustHeightForTerrain();
    if (!Cartesian3.equals(this.position, original)) {
      this._syncLiftToRotation(verticalFrame, original);
    }
  }

  /**
   * look3D（SSC 2737-2859，3D 下 rotationAxis = 相机处大地法线、_horizontalRotationAxis 未定义）：
   * 位置不动，只转视线。角度 = 本事件起止窗口位置（另一坐标置 0 → 窗口边缘）的拾取射线夹角；
   * 「拖天空」语义：右拖视线左转、下拖视线上抬（camera.look(axis, −angle) 的符号与
   * lookLeft/lookUp 相反）。竖直段带同 rotateVertical 的天顶/天底钳制（不越过 ±up）。
   */
  private _look3D(
    state: Pick<TiltState, 'pressX' | 'pressY'>, dx: number, dy: number, W: number, H: number, startX?: number, startY?: number,
  ): void {
    const sx = startX ?? state.pressX;
    const sy = startY ?? state.pressY;
    const ex = sx + dx, ey = sy + dy;
    const ndcX = (x: number): number => (x / W) * 2 - 1;
    const ndcY = (y: number): number => 1 - (y / H) * 2;
    const rayA = new Cartesian3();
    const rayB = new Cartesian3();
    const up = Camera._geodeticUp(this.position);

    // 水平：窗口 y = 0，按 x 的射线夹角；左拖取负
    let angle = Camera._rayAngle(
      this.pickRayDirection(ndcX(sx), ndcY(0), rayA), this.pickRayDirection(ndcX(ex), ndcY(0), rayB),
    );
    angle = sx > ex ? -angle : angle;
    this._look(up, -angle);

    // 竖直：窗口 x = 0，按 y 的射线夹角；上拖取负
    angle = Camera._rayAngle(
      this.pickRayDirection(ndcX(0), ndcY(sy), rayA), this.pickRayDirection(ndcX(0), ndcY(ey), rayB),
    );
    angle = sy > ey ? -angle : angle;
    const d = this.direction;
    const eps = Camera.TILT_PARALLEL_EPSILON;
    const northParallel = Camera._equalsEpsilonVec(d, up, eps);
    const southParallel = Camera._equalsEpsilonVec(d, Cartesian3.negate(up, new Cartesian3()), eps);
    if (!northParallel && !southParallel) {
      let angleToAxis = Math.acos(CesiumMath.clamp(Cartesian3.dot(d, up), -1, 1));
      if (angle > 0 && angle > angleToAxis) angle = angleToAxis - Camera.TILT_AXIS_MARGIN; // 不越过天顶
      angleToAxis = Math.acos(CesiumMath.clamp(-Cartesian3.dot(d, up), -1, 1));
      if (angle < 0 && -angle > angleToAxis) angle = -angleToAxis + Camera.TILT_AXIS_MARGIN; // 不越过天底
      this._look(Cartesian3.cross(up, d, new Cartesian3()), angle);
    } else if ((northParallel && angle < 0) || (southParallel && angle > 0)) {
      this._look(this.right, -angle);
    }
  }

  /** Cesium camera.look(axis, angle)：direction/up 绕 axis 右手转 −angle（位置不动），right/up 重算。 */
  private _look(axis: Cartesian3, turnAngle: number): void {
    if (turnAngle === 0) return;
    const a = Cartesian3.normalize(axis, new Cartesian3());
    Camera._rotateByAxis(this.direction, a, -turnAngle, this.direction);
    Camera._rotateByAxis(this.up, a, -turnAngle, this.up);
    Cartesian3.cross(this.direction, this.up, this.right);
    Cartesian3.normalize(this.right, this.right);
    Cartesian3.cross(this.right, this.direction, this.up);
    Cartesian3.normalize(this.up, this.up);
    this._viewDirty = true;
  }

  /** 两条单位射线的夹角（Cesium look3D：dot < 1 才取 acos，否则 0）。 */
  private static _rayAngle(a: Cartesian3, b: Cartesian3): number {
    const dot = Cartesian3.dot(a, b);
    return dot < 1.0 ? Math.acos(dot) : 0.0;
  }

  /** 点处的大地法线（Cesium ellipsoid.geodeticSurfaceNormal）。 */
  private static _geodeticUp(point: Cartesian3): Cartesian3 {
    const carto = Cartographic.fromCartesian(
      Cartesian3.multiplyByScalar(point, Camera.EARTH_SCALE, new Cartesian3()),
      new Cartographic(),
    );
    return new Cartesian3(
      Math.cos(carto.latitude) * Math.cos(carto.longitude),
      Math.cos(carto.latitude) * Math.sin(carto.longitude),
      Math.sin(carto.latitude),
    );
  }

  /**
   * rotate3D（SSC 2025-2088）在 pivot 局部系里的实现。rho = 相机到 pivot 距离（m），
   * rotateRate = clamp(rho − 1, 1/5000, 1.77)；phiRatio = (start.x − end.x)/W、
   * thetaRatio = (start.y − end.y)/H（各 Math.min 钳 ≤ 0.1：只钳左拖/上拖的大跳变）；
   * Δφ = rate·phiRatio·2π、Δθ = rate·thetaRatio·π。
   * - rotateRight(Δφ)（!rotateOnlyVertical）：绕 constrainedAxis（无则相机 up）右手 +Δφ
   * - rotateUp(Δθ)（!rotateOnlyHorizontal）= rotateVertical(angle = −Δθ)：有约束轴时绕
   *   cross(axis, p)（p = pivot→相机单位向量）转，不越过天顶/天底（各留 1e-4 rad）；p 与
   *   ±axis 平行（分量容差 0.01）时只允许离开极点的那一侧（绕相机 right）；无约束轴绕相机 right。
   * Cesium camera.rotate(axis, angle) 实为绕 axis 右手转 −angle（fromAxisAngle(axis, −angle)）。
   */
  private _tiltRotate3D(
    frame: TiltFrame,
    dx: number,
    dy: number,
    W: number,
    H: number,
    constrainedAxis: Cartesian3 | null,
    rotateOnlyVertical: boolean,
    rotateOnlyHorizontal: boolean,
  ): void {
    const pos = Camera._toLocal(frame, this.position, true, new Cartesian3());
    const dir = Camera._toLocal(frame, this.direction, false, new Cartesian3());
    const up = Camera._toLocal(frame, this.up, false, new Cartesian3());
    const right = new Cartesian3();
    // Cesium rotate 末尾：right = direction × up；up = right × direction
    const ortho = (): void => {
      Cartesian3.cross(dir, up, right);
      Cartesian3.normalize(right, right);
      Cartesian3.cross(right, dir, up);
      Cartesian3.normalize(up, up);
    };
    ortho();

    const rho = Cartesian3.magnitude(pos);
    const rotateRate = CesiumMath.clamp(rho - 1.0, Camera.TILT_MIN_ROTATE_RATE, Camera.TILT_MAX_ROTATE_RATE);
    // 与 Cesium 同款 Math.min：只钳 (start − end) 为正且 > 0.1 的方向（左拖/上拖），右拖/下拖不钳
    const phiRatio = Math.min(-dx / W, Camera.TILT_MAX_MOVEMENT_RATIO);
    const thetaRatio = Math.min(-dy / H, Camera.TILT_MAX_MOVEMENT_RATIO);
    const deltaPhi = rotateRate * phiRatio * CesiumMath.TWO_PI;
    const deltaTheta = rotateRate * thetaRatio * Math.PI;

    if (!rotateOnlyVertical) {
      // rotateRight(deltaPhi) → rotateHorizontal(cam, −deltaPhi) → 绕 axis 右手 +deltaPhi
      Camera._rotateLocal(pos, dir, up, constrainedAxis ?? up, deltaPhi);
      ortho();
    }
    if (!rotateOnlyHorizontal) {
      let angle = -deltaTheta; // camera.rotate(axis, angle) 的 angle（钳制会改写）
      const eps = Camera.TILT_PARALLEL_EPSILON;
      const atPivot = Math.abs(pos.x) < eps && Math.abs(pos.y) < eps && Math.abs(pos.z) < eps;
      if (constrainedAxis && !atPivot) {
        const p = Cartesian3.normalize(pos, new Cartesian3());
        const northParallel = Camera._equalsEpsilonVec(p, constrainedAxis, eps);
        const southParallel = Camera._equalsEpsilonVec(p, Cartesian3.negate(constrainedAxis, new Cartesian3()), eps);
        if (!northParallel && !southParallel) {
          const a = Cartesian3.normalize(constrainedAxis, new Cartesian3());
          let angleToAxis = Math.acos(CesiumMath.clamp(Cartesian3.dot(p, a), -1, 1));
          if (angle > 0 && angle > angleToAxis) angle = angleToAxis - Camera.TILT_AXIS_MARGIN; // 不越过天顶
          angleToAxis = Math.acos(CesiumMath.clamp(-Cartesian3.dot(p, a), -1, 1));
          if (angle < 0 && -angle > angleToAxis) angle = -angleToAxis + Camera.TILT_AXIS_MARGIN; // 不越过天底
          Camera._rotateLocal(pos, dir, up, Cartesian3.cross(a, p, new Cartesian3()), -angle);
          ortho();
        } else if ((northParallel && angle < 0) || (southParallel && angle > 0)) {
          Camera._rotateLocal(pos, dir, up, right, -angle);
          ortho();
        }
      } else {
        Camera._rotateLocal(pos, dir, up, right, -angle);
        ortho();
      }
    }

    const p = Camera._toWorld(frame, pos, true, new Cartesian3());
    this.position.x = p.x; this.position.y = p.y; this.position.z = p.z;
    const d = Camera._toWorld(frame, dir, false, new Cartesian3());
    const u = Camera._toWorld(frame, up, false, new Cartesian3());
    this.direction.x = d.x; this.direction.y = d.y; this.direction.z = d.z;
    this.up.x = u.x; this.up.y = u.y; this.up.z = u.z;
    Cartesian3.cross(this.direction, this.up, this.right);
    Cartesian3.normalize(this.right, this.right);
    Cartesian3.cross(this.right, this.direction, this.up);
    Cartesian3.normalize(this.up, this.up);
    this._viewDirty = true;
  }

  /** Cesium camera.rotate 的有效旋转：pos/dir/up（局部系）绕单位轴右手转 effAngle（轴先拷贝归一）。 */
  private static _rotateLocal(pos: Cartesian3, dir: Cartesian3, up: Cartesian3, axis: Cartesian3, effAngle: number): void {
    if (effAngle === 0) return;
    const a = Cartesian3.normalize(axis, new Cartesian3());
    Camera._rotateByAxis(pos, a, effAngle, pos);
    Camera._rotateByAxis(dir, a, effAngle, dir);
    Camera._rotateByAxis(up, a, effAngle, up);
  }

  /**
   * 碰撞抬升后的视线同步（SSC 2697-2727）：在 verticalCenter 局部系里，抬升后的位置若比
   * 抬升前更远则钉回原半径；再按「原位置 → 新位置」的旋转把 direction/up 同步转过去。
   */
  private _syncLiftToRotation(verticalFrame: TiltFrame, original: Cartesian3): void {
    const o = Camera._toLocal(verticalFrame, original, true, new Cartesian3());
    const c = Camera._toLocal(verticalFrame, this.position, true, new Cartesian3());
    const magSq = Cartesian3.magnitudeSquared(o);
    if (Cartesian3.magnitudeSquared(c) > magSq) {
      Cartesian3.normalize(c, c);
      Cartesian3.multiplyByScalar(c, Math.sqrt(magSq), c);
      const p = Camera._toWorld(verticalFrame, c, true, new Cartesian3());
      this.position.x = p.x; this.position.y = p.y; this.position.z = p.z;
    }
    const axis = Cartesian3.cross(o, c, new Cartesian3());
    const axisLen = Cartesian3.magnitude(axis);
    if (axisLen <= 1e-15 * Cartesian3.magnitude(o) * Cartesian3.magnitude(c)) return;
    const angle = Math.atan2(axisLen, Cartesian3.dot(o, c));
    const axisW = Camera._toWorld(verticalFrame, axis, false, new Cartesian3());
    Cartesian3.normalize(axisW, axisW);
    Camera._rotateByAxis(this.direction, axisW, angle, this.direction);
    Camera._rotateByAxis(this.up, axisW, angle, this.up);
    Cartesian3.cross(this.direction, this.up, this.right);
    Cartesian3.normalize(this.right, this.right);
    Cartesian3.cross(this.right, this.direction, this.up);
    Cartesian3.normalize(this.up, this.up);
    this._viewDirty = true;
  }

  /**
   * 碰撞检测（Cesium adjustHeightForTerrain 2897-2972，输入帧口径 cameraChanged=true）：
   * 离地 < 15000 m 且地形高有值 → 相机低于 地形高 + minimumZoomDistance 时沿大地法线抬到
   * 该高度。无地形层时地形高取 0（椭球）。
   *
   * 两道守卫（2026-12-03，96 页潜水视角一拖就被弹出水面）：{@link enableCollisionDetection} 总开关
   * （Cesium 同名）；以及手势开始时相机已在地面 / 水面之下的手势整段不抬（{@link armCollisionDetection}，
   * orbitAroundPivot 的 wasAbove 同款意图：水层是合法机位空间）。
   */
  private _adjustHeightForTerrain(): void {
    if (!this.enableCollisionDetection || !this._collisionArmed) return;
    const heightM = this._geodeticHeightMetres();
    if (heightM >= Camera.TILT_MIN_COLLISION_TERRAIN_HEIGHT) return;
    const terrainLayer = this.globe?.terrainLayer;
    const globeHeight = terrainLayer ? Camera._sampleTerrainHeight(this.position, terrainLayer) : 0.0;
    const target = globeHeight + Camera.TILT_MIN_ZOOM_DISTANCE;
    if (!(heightM < target)) return;
    const carto = Cartographic.fromCartesian(
      Cartesian3.multiplyByScalar(this.position, Camera.EARTH_SCALE, new Cartesian3()),
      new Cartographic(),
    );
    carto.height = target / Camera.EARTH_SCALE;
    const p = carto.toCartesian(new Cartesian3());
    this.position.x = p.x / Camera.EARTH_SCALE;
    this.position.y = p.y / Camera.EARTH_SCALE;
    this.position.z = p.z / Camera.EARTH_SCALE;
    this._viewDirty = true;
  }

  /** 相机大地高（米）：Cartographic 逆解；压扁系（旧世界）相机退回径向差（同 orbitSensitivity 的判别）。 */
  private _geodeticHeightMetres(): number {
    const carto = Cartographic.fromCartesian(
      Cartesian3.multiplyByScalar(this.position, Camera.EARTH_SCALE, new Cartesian3()),
      new Cartographic(),
    );
    let h = carto.height;
    const altFlat = Cartesian3.magnitude(this.position) - Camera.surfaceRadius(this.position);
    if (altFlat >= 0.0 && (h < 0.0 || altFlat < h)) h = altFlat;
    return h * Camera.EARTH_SCALE;
  }

  /**
   * tilt 地形路径的 pivot（Cesium pickPosition：深度/地形拾取与 globe 射线求交取更近者）：
   * 按下位置射线 ∩ WGS84 椭球（精确求交，不用 pickGlobe 的双球近似）再贴地形
   * （_clampHitToTerrain）。地下相机（SSC 2549-2578）→ pickPosition 在 cullBackFaces=false 下的
   * 射线穿出地表点（{@link _pickUndergroundExit}；∅ → rayEllipsoid.start，相机在椭球内 = 0 → 相机本身）
   * → {@link _tiltCenterUnderground} 钳距离。非地下的椭球内相机（测深地形之上）保留 ≤ 64 km 近出射点口径。
   */
  private _pickTiltPivot(ndcX: number, ndcY: number): Cartesian3 | null {
    const dir = this.pickRayDirection(ndcX, ndcY, new Cartesian3());
    const interval: RayInterval = { start: 0, stop: 0 };
    const hitsEllipsoid = Camera._rayEllipsoid(this.position, dir, interval);
    if (this._cameraUnderground()) {
      // 拾取 ∅（实际走不到：地下射线必穿出地球）→ Cesium 回退 rayEllipsoid.start；相机在椭球内时 start = 0 → pivot
      // 与相机重合 → 下文 verticalCenter 落到球面对侧、相机绕它公转甩飞（2026-12-03 实录 462 km），视作无 pivot → look
      const picked = this._pickUndergroundExit(dir)
        ?? (hitsEllipsoid && interval.start > 0.0 ? Camera._rayPoint(this.position, dir, interval.start, new Cartesian3()) : null);
      return picked === null ? null : this._tiltCenterUnderground(dir, picked);
    }
    if (!hitsEllipsoid) return null;
    let t = interval.start;
    if (t === 0 && interval.stop > 0) {
      if (interval.stop > 0.01) return null;
      t = interval.stop;
    }
    const hit = Camera._rayPoint(this.position, dir, t, new Cartesian3());
    return Camera._clampHitToTerrain(hit, this.globe?.terrainLayer);
  }

  /**
   * getTiltCenterUnderground（SSC 1225-1242）：拾取点距离 > clamp(dSurf·5, 2000, 10000)（远侧出射）
   * → pivot 取按下射线上 max(min(|cam − picked|, dSurf/5), 100)——先 min 后 max：下限 100 m 不随深度缩小
   * （U5 dSurf = 5、UG dSurf ≈ 110 → pivot 都在 100 m，pitch −20° 下拖 80 px 升高 ≈ 39 m）；否则 pivot =
   * 拾取点本身（头顶地表）。
   */
  private _tiltCenterUnderground(dir: Cartesian3, picked: Cartesian3): Cartesian3 {
    let distance = Cartesian3.magnitude(Cartesian3.subtract(picked, this.position, Camera._scratchSpinA));
    const distanceFromSurface = this._distanceFromSurface() / Camera.EARTH_SCALE;
    const maximumDistance = CesiumMath.clamp(
      distanceFromSurface * 5.0,
      Camera.TILT_MIN_UNDERGROUND_PICK_DISTANCE / Camera.EARTH_SCALE,
      Camera.PAN_MAX_UNDERGROUND_PICK_DISTANCE / Camera.EARTH_SCALE,
    );
    if (distance > maximumDistance) {
      distance = Math.max(Math.min(distance, distanceFromSurface / 5.0), Camera.TILT_MIN_UNDERGROUND_PIVOT / Camera.EARTH_SCALE);
    }
    return Camera._rayPoint(this.position, dir, distance, new Cartesian3());
  }

  /** 世界 → 局部系：位置减原点后点乘基向量并 ×EARTH_SCALE（米）；方向只点乘基向量。 */
  private static _toLocal(frame: TiltFrame, world: Cartesian3, isPoint: boolean, result: Cartesian3): Cartesian3 {
    const x = world.x - (isPoint ? frame.origin.x : 0);
    const y = world.y - (isPoint ? frame.origin.y : 0);
    const z = world.z - (isPoint ? frame.origin.z : 0);
    const k = isPoint ? Camera.EARTH_SCALE : 1;
    result.x = (x * frame.east.x + y * frame.east.y + z * frame.east.z) * k;
    result.y = (x * frame.north.x + y * frame.north.y + z * frame.north.z) * k;
    result.z = (x * frame.up.x + y * frame.up.y + z * frame.up.z) * k;
    return result;
  }

  /** 局部系 → 世界（{@link _toLocal} 的逆）。 */
  private static _toWorld(frame: TiltFrame, local: Cartesian3, isPoint: boolean, result: Cartesian3): Cartesian3 {
    const k = isPoint ? 1 / Camera.EARTH_SCALE : 1;
    const x = local.x * k, y = local.y * k, z = local.z * k;
    result.x = (isPoint ? frame.origin.x : 0) + x * frame.east.x + y * frame.north.x + z * frame.up.x;
    result.y = (isPoint ? frame.origin.y : 0) + x * frame.east.y + y * frame.north.y + z * frame.up.y;
    result.z = (isPoint ? frame.origin.z : 0) + x * frame.east.z + y * frame.north.z + z * frame.up.z;
    return result;
  }

  /**
   * 点的大地 ENU 单位基（东 / 北 / 大地法线 up）——Cesium `Transforms.eastNorthUpToFixedFrame`
   * 的旋转部分（`Cartographic.fromCartesian` 真椭球逆解）。setView/flyTo 的 heading·pitch·roll
   * 与 tilt3D 的 pivot 局部系共用这一基准。
   */
  static geodeticEastNorthUp(point: Cartesian3): { east: Cartesian3; north: Cartesian3; up: Cartesian3 } {
    const carto = Cartographic.fromCartesian(
      Cartesian3.multiplyByScalar(point, Camera.EARTH_SCALE, new Cartesian3()),
      new Cartographic(),
    );
    const sinLat = Math.sin(carto.latitude), cosLat = Math.cos(carto.latitude);
    const sinLon = Math.sin(carto.longitude), cosLon = Math.cos(carto.longitude);
    return {
      east: new Cartesian3(-sinLon, cosLon, 0),
      north: new Cartesian3(-sinLat * cosLon, -sinLat * sinLon, cosLat),
      up: new Cartesian3(cosLat * cosLon, cosLat * sinLon, sinLat),
    };
  }

  /** 点的大地 ENU pivot 局部系（{@link geodeticEastNorthUp} + 原点）——Cesium Transforms.eastNorthUpToFixedFrame。 */
  private static _geodeticFrame(origin: Cartesian3): TiltFrame {
    return { origin: origin.clone(), ...Camera.geodeticEastNorthUp(origin) };
  }

  /** 球面 ENU（法线 = 径向）：verticalCenter 所在的 |center| 球。 */
  private static _sphereFrame(origin: Cartesian3): TiltFrame {
    const up = Cartesian3.normalize(origin, new Cartesian3());
    const east = new Cartesian3();
    const north = new Cartesian3();
    Camera._eastNorthUp(up, east, north);
    return { origin: origin.clone(), east, north, up };
  }

  /**
   * 射线 ∩ WGS84 椭球（归一化单位，半轴 1/1/ρ）：Cesium IntersectionTests.rayEllipsoid
   * 的区间语义——外部相机 start/stop；相机在椭球内 [0, 出射]；在面上向内 [0, −qw/w2]；
   * 否则 false。t 以单位方向的距离计。
   */
  private static _rayEllipsoid(origin: Cartesian3, direction: Cartesian3, result: RayInterval): boolean {
    const inv = 1.0 / Camera.WGS84_POLAR_RATIO;
    const qx = origin.x, qy = origin.y, qz = origin.z * inv;
    const wx = direction.x, wy = direction.y, wz = direction.z * inv;
    const q2 = qx * qx + qy * qy + qz * qz;
    const qw = qx * wx + qy * wy + qz * wz;
    if (q2 > 1.0) {
      if (qw >= 0.0) return false; // 背向或相切
      const difference = q2 - 1.0;
      const w2 = wx * wx + wy * wy + wz * wz;
      const product = w2 * difference;
      const qw2 = qw * qw;
      if (qw2 < product) return false;
      if (qw2 > product) {
        const temp = -qw + Math.sqrt(qw2 - product);
        const root0 = temp / w2;
        const root1 = difference / temp;
        if (root0 < root1) { result.start = root0; result.stop = root1; }
        else { result.start = root1; result.stop = root0; }
        return true;
      }
      const root = Math.sqrt(difference / w2);
      result.start = root; result.stop = root;
      return true;
    }
    if (q2 < 1.0) {
      const w2 = wx * wx + wy * wy + wz * wz;
      const temp = -qw + Math.sqrt(qw * qw - w2 * (q2 - 1.0));
      result.start = 0.0; result.stop = temp / w2;
      return true;
    }
    if (qw < 0.0) {
      result.start = 0.0; result.stop = -qw / (wx * wx + wy * wy + wz * wz);
      return true;
    }
    return false;
  }

  /** 射线 ∩ 以地心为心、半径 radius 的球（归一化单位；direction 单位长）。 */
  private static _raySphere(origin: Cartesian3, direction: Cartesian3, radius: number, result: RayInterval): boolean {
    const od = Cartesian3.dot(origin, direction);
    const disc = od * od - (Cartesian3.magnitudeSquared(origin) - radius * radius);
    if (disc < 0.0) return false;
    const s = Math.sqrt(disc);
    result.start = -od - s;
    result.stop = -od + s;
    return true;
  }

  private static _rayPoint(origin: Cartesian3, direction: Cartesian3, t: number, result: Cartesian3): Cartesian3 {
    result.x = origin.x + direction.x * t;
    result.y = origin.y + direction.y * t;
    result.z = origin.z + direction.z * t;
    return result;
  }

  /**
   * 擦地点（Cesium IntersectionTests.grazingAltitudeLocation 的近似）：射线背向椭球
   * （与相机处大地法线夹角 ≤ 90°）→ 相机正下方地表点；否则取射线在缩放空间（椭球→球）
   * 里离地心最近的一点拍回椭球面。Cesium 原解法（四次方程 + quadraticVectorExpression，
   * 未缩放度量下的椭圆最近点）与此差一个扁率量级（≤ ~20 km），只影响 > 7500 km 且屏幕
   * 中心射线脱靶时的 pivot 选择。
   */
  private static _grazingAltitudeLocation(position: Cartesian3, direction: Cartesian3): Cartesian3 | null {
    const carto = Cartographic.fromCartesian(
      Cartesian3.multiplyByScalar(position, Camera.EARTH_SCALE, new Cartesian3()),
      new Cartographic(),
    );
    const sinLat = Math.sin(carto.latitude), cosLat = Math.cos(carto.latitude);
    const sinLon = Math.sin(carto.longitude), cosLon = Math.cos(carto.longitude);
    if (direction.x * cosLat * cosLon + direction.y * cosLat * sinLon + direction.z * sinLat >= 0.0) {
      return Camera._surfacePoint(carto.longitude, carto.latitude);
    }
    const inv = 1.0 / Camera.WGS84_POLAR_RATIO;
    const qx = position.x, qy = position.y, qz = position.z * inv;
    const wx = direction.x, wy = direction.y, wz = direction.z * inv;
    const w2 = wx * wx + wy * wy + wz * wz;
    if (!(w2 > 0)) return null;
    const t = -(qx * wx + qy * wy + qz * wz) / w2;
    const sx = qx + wx * t, sy = qy + wy * t, sz = qz + wz * t;
    const sLen = Math.hypot(sx, sy, sz);
    if (!(sLen > 0)) return null;
    return new Cartesian3(sx / sLen, sy / sLen, (sz / sLen) * Camera.WGS84_POLAR_RATIO);
  }

  /** 大地经纬处的椭球面点（高 0，归一化）。 */
  private static _surfacePoint(lon: number, lat: number): Cartesian3 {
    const p = Cartographic.fromRadians(lon, lat, 0).toCartesian(new Cartesian3());
    return new Cartesian3(p.x / Camera.EARTH_SCALE, p.y / Camera.EARTH_SCALE, p.z / Camera.EARTH_SCALE);
  }

  /** Cesium Cartesian3.equalsEpsilon 的分量绝对容差口径。 */
  private static _equalsEpsilonVec(a: Cartesian3, b: Cartesian3, epsilon: number): boolean {
    return Math.abs(a.x - b.x) <= epsilon && Math.abs(a.y - b.y) <= epsilon && Math.abs(a.z - b.z) <= epsilon;
  }

  /**
   * 以给定世界点为锚缩放（CesiumJS zoom3D：滚轮缩向光标下的地表点，锚点在屏幕
   * 上不动）。`anchor` 为 null 时退回 {@link zoom} 的视场中心锚定。
   * @param delta - 自然对数缩放因子（同 zoom）
   */
  zoomTo(anchor: Cartesian3 | null, delta: number): void {
    if (anchor === null) {
      this.zoom(delta);
      return;
    }
    const pos = this.position;
    const s = Math.exp(delta);
    const next = new Cartesian3(
      anchor.x + (pos.x - anchor.x) * s,
      anchor.y + (pos.y - anchor.y) * s,
      anchor.z + (pos.z - anchor.z) * s,
    );
    this._setZoomedPosition(next);
    this._viewDirty = true;
  }

  /**
   * 缩放后的位置落地：贴地下限 / 高空上限钳制——与 zoom() 同一规则（单一来源：
   * 2026-12-01 zoom() 的钳制段抽到这里，zoomTo 复用）。
   *
   * 钳制沿径向抬回安全高度（触底时锚已近在脚下，跳变可忽略）。2026-09-30 世界
   * 判别取代双面取大：双约定并存（Globe 压扁系 / 未压扁 WGS84 系），判别依据是
   * 「正海拔更小」——错系球面必然给出穿地负海拔或虚高正海拔，真世界的高度总在
   * 米级~公里级。旧 max() 把压扁系相机下限抬到未压扁面 +13km：5km 高度一拉近即
   * 跳 13km，压扁世界低空缩放全废。未压扁系行为不变。
   *
   * 防穿地下限：仅当相机当前在所选地表「之上」时生效。椭球面是海平面而非地面——
   * 水层是合法机位空间，旧下限对水下相机照常生效，把 -3 m 潜水机位沿径向一把抬
   * 到错系球面上方 +11.5 km（96 页水下滚轮一格实锤 2026-09-30）。余量 2 m
   * （SURFACE_CLEARANCE）：旧 0.00002 = 127.6 m，贴地相机每被钳一次即跳百米高空。
   * 防穿地意图不变：水上相机仍被钳回地表 +2 m。
   */
  private _setZoomedPosition(next: Cartesian3): void {
    const r2 = Cartesian3.magnitude(next);
    const altFlat = r2 - Camera.surfaceRadius(next);
    const altWgs = r2 - Camera.wgs84Radius(next);
    const minSurface = altFlat >= 0.0 && (altWgs < 0.0 || altFlat <= altWgs)
      ? Camera.surfaceRadius(next)
      : Camera.wgs84Radius(next);
    const minR = Cartesian3.magnitude(this.position) < minSurface
      ? 0.0
      : minSurface + Camera.SURFACE_CLEARANCE;
    const clamped = CesiumMath.clamp(r2, minR, 50.0);
    if (clamped !== r2) {
      const k = clamped / r2;
      next.x *= k;
      next.y *= k;
      next.z *= k;
    }
    this.position.x = next.x;
    this.position.y = next.y;
    this.position.z = next.z;
  }

  // ── Private helpers ────────────────────────────────────────────────────────

  /**
   * 引擎世界（TRUE WGS84 椭球参数化，2026-10-22 与影像/地形对齐）中，
   * 位置所在经纬度的地表矢长：x = n·cosφcosλ, y = n·cosφsinλ,
   * z = n(1−e²)·sinφ → 矢长 n·√(cos²φ + (1−e²)²·sin²φ)。纬度由闭式
   * tanφ = z/((1−e²)·hypot(x, y)) 反解（n 消去）。
   *
   * 此前的近似 1 − (e²/2)·sin²φ 是「旋转椭球」公式，后改压扁线性系
   * √(ux² + ρ²(1−ux²))；两版都会让 zoom/拖拽下限与缩放锚点在真椭球
   * 世界里整体悬空（中纬度 ~km 级）。严禁假设地表 = 1，也严禁用旋转
   * 椭球近似。
   */
  static surfaceRadius(position: Cartesian3): number {
    const r = Cartesian3.magnitude(position);
    if (r < 1e-9) return 1.0;
    const rho = Camera.WGS84_POLAR_RATIO;
    const e2 = 1.0 - rho * rho;
    const lat = Math.atan2(position.z / (1.0 - e2), Math.hypot(position.x, position.y));
    const sinLat = Math.sin(lat);
    const cosLat = Math.cos(lat);
    const n = 1.0 / Math.sqrt(1.0 - e2 * sinLat * sinLat);
    return n * Math.sqrt(cosLat * cosLat + (1.0 - e2) * (1.0 - e2) * sinLat * sinLat);
  }

  /**
   * 未压扁 WGS84 椭球表面矢长（归一化）——数值法：沿单位方向解椭球
   * x²/a² + y²/a² + z²/b² = 1 的 t 倍（a=1, b=rho）。与 surfaceRadius（压扁世界
   * 公式）配对用于 zoom 的双面取大钳制，见 zoom() 内注释（2026-09-29）。
   */
  static wgs84Radius(position: Cartesian3): number {
    const r = Cartesian3.magnitude(position);
    if (r < 1e-9) return 1.0;
    const rho = Camera.WGS84_POLAR_RATIO;
    const ux = position.x / r, uy = position.y / r, uz = position.z / r;
    return 1.0 / Math.sqrt(ux * ux + uy * uy + (uz * uz) / (rho * rho));
  }

  /**
   * 左键拖动轨道灵敏度（弧度/像素）。贴指公式：一像素 = 视野高度的 1/H 份额
   * 对应的地表弧长，dθ/px = 2·h·tan(fovY/2)/H —— 低空地图贴合指尖、高空自动加速。
   *
   * 2026-09-29 根因修复：旧公式 r·0.0003 用地心距离（归一化 ≈1 恒定）与离地高度
   * 无关，恒 ≈1913 m/px —— 300m 低空拖 12 步白膜（500m 城市）完全出画剩农田，
   * 97 页「一拖动就看不到白膜」即此。
   *
   * 高度取 Cartographic 大地高（与 _updateProjMatrix 的 near/far 同源，W4 路径）：
   * 矢长差 |p|−surface 在两系都不准——米制 fromDegrees 系高估 ~3 倍（矢径 vs 法向），
   * resolveDestination 压扁系直接 ≤0（首版实锤：300m/2000m 灵敏度同为贴地下限）。
   * 下限 12.7 米防贴地时零速卡死。
   * @param fovY 纵向视场角（`camera.frustum.fovy`，不是 `frustum.fov`——后者在宽屏下是横向角）
   */
  static orbitSensitivity(
    position: Cartesian3,
    fovY: number,
    viewportHeightPx: number,
  ): number {
    Cartesian3.multiplyByScalar(position, Camera.EARTH_SCALE, Camera._scratchEcefM);
    // fromCartesian().height 已是归一化高度（内部米制 ÷ EARTH_SCALE）——勿再除。
    // 2026-09-30 压扁世界分支：压扁系相机（Globe 世界页）的大地高恒 ~-13km
    // （被错系逆解），旧逻辑全部落到 12.7m 下限 → 拖拽灵敏度冻结。压扁系
    // 矢径差 |p|−surfaceRadius 才是真离地；「正海拔更小」判别（与 zoom
    // 钳制同款），未压扁系（大地高更小）行为不变。
    let h = Cartographic.fromCartesian(Camera._scratchEcefM, Camera._scratchCarto).height;
    const altFlatRad = Cartesian3.magnitude(position) - Camera.surfaceRadius(position);
    if (altFlatRad >= 0.0 && (h < 0.0 || altFlatRad < h)) h = altFlatRad;
    h = Math.max(h, 12.7 / Camera.EARTH_SCALE);
    const H = Math.max(viewportHeightPx, 1);
    return (2 * h * Math.tan(fovY * 0.5)) / H;
  }

  /**
   * Normalise a destination to internal ECEF units (Earth radius = 1).
   * Accepts metres-ECEF `Cartesian3` or a `{ lon, lat, height }` shortcut
   * (lon/lat in degrees, height in metres; `longitude` / `latitude` are
   * accepted as aliases of `lon` / `lat`, `height` defaults to `0`).
   *
   * @throws When the shortcut form has a missing / non-finite lon, lat or
   *   height, or when a `Cartographic` instance is passed by mistake. The
   *   error surfaces synchronously from `setView` / `flyTo`.
   */
  static resolveDestination(destination: Destination): Cartesian3 {
    const scale = 1.0 / Camera.EARTH_SCALE;
    if ('x' in destination && 'y' in destination && 'z' in destination) {
      return Cartesian3.multiplyByScalar(destination, scale, new Cartesian3());
    }
    // Cartographic（弧度 / 归一化高度）不是合法目的地：它的 longitude/latitude
    // 键恰好命中下面的别名，会被当成「度」静默解到错误位置。
    if (destination instanceof Cartographic) {
      throw new Error(
        'Camera destination: Cartographic is radians / normalised height — use '
        + 'cartographic.toCartesian() (metre ECEF) or { lon, lat, height } in degrees / metres',
      );
    }
    // { lon, lat, height } — 与引擎世界地表同约定：TRUE WGS84 椭球参数化
    // （EllipsoidGeometry.createRegion / ecefFromLonLatHeight，2026-10-22 起）：
    // x = n·cosφcosλ, y = n·cosφsinλ, z = n(1−e²)·sinφ，高度仍径向 ×(1+h/a)。
    // （历史：先是 Cartographic.toCartesian 米制大地转换悬空 ~11 km；后改
    // 压扁线性系 [nx, ny·ρ, nz·ρ]；影像几何 2026-10-18 转真椭球后此函数
    // 是最后的压扁系残端——相机与地表错位 ~21 km 切向，SSE/拾取边界漂移。）
    // 键名别名：{ lon, lat, height } 与 { longitude, latitude, height } 等价。
    const dest: {
      lon?: number; lat?: number; longitude?: number; latitude?: number; height?: number;
    } = destination;
    const lonDeg = dest.lon ?? dest.longitude;
    const latDeg = dest.lat ?? dest.latitude;
    const heightM = dest.height ?? 0.0;
    // 防御（2026-11-24）：键名写错或缺值 → NaN 相机 → 整屏黑且零报错
    // （47/56 页 longitude/latitude 即此）。非有限数即抛，错误冒泡到调用方。
    if (
      lonDeg === undefined || latDeg === undefined
      || !Number.isFinite(lonDeg) || !Number.isFinite(latDeg) || !Number.isFinite(heightM)
    ) {
      throw new Error(
        `Camera destination: lon/lat/height must be finite numbers (keys: lon, lat, height) — got `
        + Camera._describeDestination(destination),
      );
    }
    const lonRad = CesiumMath.toRadians(lonDeg);
    const latRad = CesiumMath.toRadians(latDeg);
    const hScale = 1.0 + heightM / Camera.EARTH_SCALE;
    const cosLat = Math.cos(latRad);
    const sinLat = Math.sin(latRad);
    const rho = Camera.WGS84_POLAR_RATIO;
    const e2 = 1.0 - rho * rho;
    const n = 1.0 / Math.sqrt(1.0 - e2 * sinLat * sinLat);
    return new Cartesian3(
      n * cosLat * Math.cos(lonRad) * hScale,
      n * cosLat * Math.sin(lonRad) * hScale,
      n * (1.0 - e2) * sinLat * hScale,
    );
  }

  /**
   * 错误信息用：`destination` 的 JSON 文本（NaN/Infinity 保留为字面量——JSON 会把
   * 它们写成 null）；不可序列化（循环引用、抛异常的 getter）或无 JSON 形式时退化
   * 为 `String()`。
   */
  private static _describeDestination(destination: object): string {
    try {
      return (
        JSON.stringify(destination, (_key, value) =>
          typeof value === 'number' && !Number.isFinite(value) ? String(value) : value)
        ?? String(destination)
      );
    } catch {
      return String(destination);
    }
  }

  /**
   * Derive the heading / pitch (radians) implied by the camera's current
   * direction vector relative to the geodetic east-north-up frame at its
   * position (Cesium semantics; inverse of {@link _applyOrientation}).
   * heading: 0 = geodetic north, positive clockwise (toward east).
   * pitch:   0 = local horizon, negative = down, ±π/2 = zenith / nadir.
   */
  _deriveHeadingPitch(): { heading: number; pitch: number } {
    const { east, north, up } = Camera.geodeticEastNorthUp(this.position);

    const pitch = Math.asin(CesiumMath.clamp(Cartesian3.dot(this.direction, up), -1, 1));
    const heading = Math.atan2(
      Cartesian3.dot(this.direction, east),
      Cartesian3.dot(this.direction, north),
    );
    return { heading, pitch };
  }

  /**
   * Rebuild direction / up / right from a heading / pitch / roll triple at the
   * camera's current position, in the geodetic ENU frame there (Cesium `setView`
   * semantics): heading = 0 / pitch = 0 looks along geodetic north on the local
   * horizon; negative pitch tilts the look direction downward; pitch −π/2 looks
   * along −(geodetic normal).
   */
  _applyOrientation(heading: number, pitch: number, roll: number): void {
    const { east, north, up } = Camera.geodeticEastNorthUp(this.position);

    // Heading: rotate north / east around the up axis (clockwise seen from
    // above, so positive heading turns the look direction toward east).
    const lookH = Camera._rotateByAxis(north, up, -heading, new Cartesian3());
    const rightH = Camera._rotateByAxis(east, up, -heading, new Cartesian3());

    // Pitch around the horizontal right axis: negative = look down.
    const dir = Camera._rotateByAxis(lookH, rightH, pitch, new Cartesian3());
    const camUp = Camera._rotateByAxis(up, rightH, pitch, new Cartesian3());

    // Roll around the final look direction.
    const right = new Cartesian3();
    Cartesian3.cross(dir, camUp, right);
    Cartesian3.normalize(right, right);
    const finalUp = new Cartesian3();
    if (roll !== 0.0) {
      Camera._rotateByAxis(right, dir, roll, right);
      Camera._rotateByAxis(camUp, dir, roll, finalUp);
    } else {
      finalUp.x = camUp.x; finalUp.y = camUp.y; finalUp.z = camUp.z;
    }
    Cartesian3.normalize(dir, this.direction);
    Cartesian3.normalize(finalUp, this.up);
    Cartesian3.normalize(right, this.right);

    this._viewDirty = true;
  }

  /**
   * Compute the local east / north unit vectors at a surface up vector
   * (geocentric normal).  Falls back to a fixed east at the poles.
   */
  private static _eastNorthUp(up: Cartesian3, east: Cartesian3, north: Cartesian3): void {
    // east = normalize(cross(UNIT_Z, up)) = normalize(-up.y, up.x, 0)
    const ex = -up.y;
    const ey = up.x;
    const eMag = Math.hypot(ex, ey);
    if (eMag < 1e-6) {
      // Degenerate at the poles — fixed fallback (same as _rebuildFrame).
      east.x = 1; east.y = 0; east.z = 0;
    } else {
      east.x = ex / eMag; east.y = ey / eMag; east.z = 0;
    }
    Cartesian3.cross(up, east, north);
    Cartesian3.normalize(north, north);
  }

  /**
   * Rotate vector v around unit axis by angle using Rodrigues' formula.
   * result may alias v.
   */
  private static _rotateByAxis(
    v: Cartesian3, axis: Cartesian3, angle: number, result: Cartesian3,
  ): Cartesian3 {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const dot = Cartesian3.dot(axis, v);
    const cross = new Cartesian3();
    Cartesian3.cross(axis, v, cross);
    // Compute into temporaries so result can safely alias v
    const rx = v.x * c + cross.x * s + axis.x * dot * (1 - c);
    const ry = v.y * c + cross.y * s + axis.y * dot * (1 - c);
    const rz = v.z * c + cross.z * s + axis.z * dot * (1 - c);
    result.x = rx; result.y = ry; result.z = rz;
    return result;
  }

  /**
   * Rebuild the camera's direction/right/up vectors so the camera looks
   * toward the Earth centre (nadir) from its current position.
   */
  private _rebuildFrame(): void {
    // Nadir direction: from camera position toward Earth centre
    const nadir = new Cartesian3(
      -this.position.x, -this.position.y, -this.position.z,
    );
    Cartesian3.normalize(nadir, nadir);

    // Right vector: perpendicular to nadir and world-up (north pole)
    const worldUp = new Cartesian3(0, 0, 1);
    Cartesian3.cross(nadir, worldUp, this.right);
    if (Cartesian3.magnitude(this.right) < 1e-6) {
      // Degenerate at poles — fall back to a fixed right vector
      this.right.x = 1; this.right.y = 0; this.right.z = 0;
    } else {
      Cartesian3.normalize(this.right, this.right);
    }

    // Camera looks toward Earth centre
    this.direction.x = nadir.x;
    this.direction.y = nadir.y;
    this.direction.z = nadir.z;

    // Camera up stays perpendicular to direction and right
    Cartesian3.cross(this.right, this.direction, this.up);
    Cartesian3.normalize(this.up, this.up);

    this._viewDirty = true;
  }

  private _updateViewMatrix(): void {
    const target = new Cartesian3(
      this.position.x + this.direction.x,
      this.position.y + this.direction.y,
      this.position.z + this.direction.z
    );
    Matrix4.lookAt(this.position, target, this.up, this._viewMatrix);
    this._viewDirty = false;
    // Invalidate combined matrix
    Matrix4.multiply(this._projMatrix, this._viewMatrix, this._viewProjMatrix);
  }

  private _updateProjMatrix(): void {
    // Dynamic near/far: near scales with altitude (0.1×alt, floor 3e-7,
    // ceiling 0.15 — 2026-11-04 raised from 0.005, see the near comment below
    // for the terrain/imagery shell flicker math) so low-altitude roams
    // (e.g. 4-8 km cruises) don't near-clip the ground in front of the
    // camera. far is tightened to the visible horizon (see the far comment
    // below) instead of the old loose near*2000 / 100 slop. frustum.near/far
    // are kept in sync so effect/pick passes reading them stay consistent
    // with the matrix.
    //
    // Altitude is the GEODETIC height above the WGS84 ellipsoid (normalised),
    // not `|position| - 1.0`: that shortcut equals the height only at the
    // equator. At mid-latitude the ellipsoid surface itself has |p| < 1
    // (0.99914 at lat 30.5°), so every low-altitude camera clamped to
    // altitude 0 and got stuck at the near floor (1e-5 = 63.8 m) — the near
    // plane then sat ABOVE a drone flying at 4-40 m AGL and near-clipped the
    // entire ground in sensor views; the clipped ground exposed the
    // 31.9 km-deep tile-skirt curtains, whose interior fragments surfaced as
    // the constant ~13 km "ground" depth band (SensorCam W4 defect).
    // ── 海拔（归一化）：双约定并存（Globe/ecefFromLonLatHeight 压扁系 vs
    // 传感器/Cartesian3.fromDegrees 米制系），两组候选取「绝对值小」者——
    // 错系的候选必然离谱（压扁坐标喂 WGS84 逆解在本纬度 ~-11 km；米制
    // 坐标套压扁面公式 ~+17 km），真海拔总是更近 0 的那个（zoom 的
    // surfaceRadius/wgs84Radius 双面取大同思路）。旧实现只走 Cartographic：
    // 压扁系相机（96 页 demo 全部机位）海拔恒 -11 km 量级 → clamp 0。
    const rNorm = Cartesian3.magnitude(this.position);
    const altFlattened = rNorm - Camera.surfaceRadius(this.position);
    Cartesian3.multiplyByScalar(this.position, Camera.EARTH_SCALE, Camera._scratchEcefM);
    const altWgs84 = Cartographic.fromCartesian(Camera._scratchEcefM, Camera._scratchCarto).height;
    const altitude = Math.max(
      Math.abs(altFlattened) <= Math.abs(altWgs84) ? altFlattened : altWgs84,
      0.0,
    );
    // Near floor 3e-7（≈1.9 m）：贴水机位（~7 m）与潜水（~-3 m）要求近场
    // 水面/仰视水面进画——1e-6（6.4 m）地板会把 -3 m 相机正上方 3 m 处的
    // 水面近平面裁掉；无人机 6-40 m AGL 场景 altitude*0.1 ≥ 6e-7 量级仍受
    // 地板保护（历史 1e-5 地板穿地实锤见上）。
    // Near ceiling 0.005 → 0.15（2026-11-04 地形/影像两壳持续闪烁修复）：
    // 标准 Z（depthCompare:'less'）深度量化步长 Δz ≈ z²·2⁻²⁴/near
    // （depth32float 24bit 定点窗），全球机位壳深 z≈2、旧上限 0.005 →
    // Δz≈304 m——与影像壳 300 m 下沉量（Globe.ts IMAGERY_LIFT）同量级，
    // 两壳逐帧深度平局交替=持续闪烁。上限抬到 0.15 后 Δz(z=2)≈10 m、
    // Δz(z=3)≈23 m，比下沉量小一个数量级以上（下沉量的 10×Δz 公式推导见
    // Globe.ts IMAGERY_LIFT，两处数值耦合）。该耦合只对「挂地形」形态成立：
    // 影像壳仅挂地形时下沉（Globe.imageryShellRadiusScale），不挂地形时影像
    // 壳即椭球面、无竞争壳；near 不随形态切换，两种形态共用同一上限（按有
    // 竞争壳的形态取值）。低空分支数学不变：alt<1.5 时
    // alt·0.1<0.15，near 逐位同旧值；仅 alt>1.5（>9,600 km 高轨）分支变化。
    // alt>0 时 near=alt·0.1 ≤ alt（到最近地表的距离），近平面永不越过
    // 最近表面，无近裁风险。
    this.frustum.near = this.nearOverrideM !== null
      ? Math.max(1e-10, Math.min(0.15, this.nearOverrideM / Camera.EARTH_SCALE))
      : Math.min(0.15, Math.max(altitude * 0.1, 3e-7));
    // far 收紧（2026-11-04）：旧 max(near·2000, min(100, …)) 在全球机位给出
    // 100（≈63.8 万 km）——深度区间绝大部分浪费在不可见区，加深精度恶化。
    // 改为三项取大：
    //   ① 可见地平线 sqrt((1+alt)²−1)·1.4——1.4 裕量容纳地平线外露头的
    //      山峰轮廓（√(2Rh) 推算 3 km 量级山峰仍完整在远平面内）；
    //   ② 低空保底 alt·150+0.02 capped 0.05（≈318 km，与旧 min() 分支同
    //      源）——alt<2.55 km 时此项即旧 far 值，近地行为不变；
    //   ③ 硬下限 0.002（≈12.8 km）——alt→0 时地平线公式坍缩为 0，防
    //      far≤near 的透视矩阵退化（除零/翻转）。
    // 天空/大气是背景像素射线步进（AtmosphereSky 仅在 depth==1.0 的像素
    // 写入，无实体几何），SkyboxShader 全仓库无挂载点，无星空顶点体——
    // 没有绘制物依赖旧 far=100。near/far 比值：全球 3.96/0.15≈26:1。
    const horizonNorm = Math.sqrt((1 + altitude) * (1 + altitude) - 1);
    const farDyn = Math.max(
      0.002,
      horizonNorm * 1.4,
      Math.min(altitude * 150 + 0.02, 0.05),
    );
    // 远平面覆盖（贴地采集配对 near 覆盖）：必须 > near·1.5，防透视矩阵退化
    this.frustum.far = this.farOverrideM !== null
      ? Math.max(this.frustum.near * 1.5, this.farOverrideM / Camera.EARTH_SCALE)
      : farDyn;
    // 位置快照：getter 据此判「海拔变了 → 投影失效」（见 _projPos 注释）
    this._projPos.x = this.position.x;
    this._projPos.y = this.position.y;
    this._projPos.z = this.position.z;
    // 纵向视场角（Cesium 规则：fov 作用于较大边；Matrix4.perspective 的入参是 fovy）
    Matrix4.perspective(
      this.frustum.fovy,
      this.frustum.aspectRatio,
      this.frustum.near,
      this.frustum.far,
      this._projMatrix
    );
    this._projDirty = false;
    Matrix4.multiply(this._projMatrix, this._viewMatrix, this._viewProjMatrix);
  }
}

export default Camera;
