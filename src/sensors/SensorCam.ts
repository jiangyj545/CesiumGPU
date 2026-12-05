/**
 * SensorCam —— 合成传感器通道 v0（F3）。
 *
 * 以给定相机位姿渲染一帧，同一帧导出三通道：
 *  - rgb   ：主 canvas 同管线渲染（临时换相机 → scene.render() → 还原），
 *            `canvas.toDataURL` 导出（WebGPU canvas 2d drawImage 读回全黑的历史坑，
 *            同 canvas 原生 API 可用）；
 *  - depth ：GBufferPass depth32float RT（COPY_SRC）全幅 copyTextureToBuffer →
 *            按引擎投影矩阵约定线性化为**真实米**；
 *  - seg   ：PickPass id 纹理全幅 readback（`debugFullViewport` +
 *            `debugDumpPickTexture`）→ 24bit pickId → 可注入的 pickId→语义
 *            映射表 → 调色板查色 → RGBA Uint8Array。
 *
 * ## 深度线性化（引擎归一化坐标系）
 *
 * 引擎内部使用归一化 ECEF（地球赤道半径 = 1，米 ÷ EARTH_SCALE = 6378137）。
 * `Matrix4.perspective` 产出 WebGPU 风格 [0,1] 深度（非 reversed-Z）：
 *
 *   d = z_ndc = -A + B/z_v，A = f/(n-f)，B = f·n/(n-f)
 *   ⇒ z_v = f·n / (f - d·(f - n))          （z_v 为归一化视空间深度）
 *   ⇒ 米制深度 = z_v × EARTH_SCALE
 *
 * d = 0 → near，d = 1 → far（清屏深度自然落到 far，天空像素即 far 值；
 * 消费方可用 seg=0 掩掉天空）。线性化用的 near/far 取**渲染后**
 * `camera.frustum.near/far` 的实际值（引擎按高度动态收紧，见
 * `Camera._updateProjMatrix`），与当帧投影矩阵/相机 UBO 严格自洽。
 *
 * ## 已知限制（Phase 0）
 *  - rgb/depth/seg 分辨率 = 主 canvas drawing buffer（引擎 G-Buffer/拾取目标
 *    都按 canvas 尺寸分配），params.width/height 仅作记录与预期视场参考；
 *  - 分割粒度（F12 起）：建筑图元为实例级——CityBlockBuilder 每楼唯一实例
 *    id 经 pick 管线第二顶点缓冲渲染进 id 平面（bit23 标记，见
 *    `PICK_INSTANCE_FLAG`），`instanceSegIds` 承载逐像素实例段 id；其余
 *    图元仍为 Primitive 级语义（pickIdToSemantic 查表）；
 *  - near/far 受引擎动态 near/far 策略约束，params.nearM/farM 仅记录。
 */

import { Cartesian3 } from '../math/Cartesian3';
import { CesiumMath } from '../math/CesiumMath';
import { EARTH_SCALE } from '../media/GimbalMath';
import { Camera } from '../scene/Camera';
import type { Scene } from '../scene/Scene';
import type { PngFilterType } from './pngEncoder';
import {
  decodeNormalReadback,
  f16ToF32,
  f32ToBase64,
  linearizeDepthMeters,
} from './readbackCodec';
import type { EncodeJobPayload } from './sensorEncodeCore';
import { SensorEncodeWorkerPool } from './sensorWorkerPool';

export { decodeNormalReadback, f16ToF32, f32ToBase64, linearizeDepthMeters };

/** 调色板版本（对齐 dataset-tools schema `palette-v0.1`，引用式版本化）。 */
export const PALETTE_MAP_VERSION = 'palette-v0.1';

/** 语义类别常量（与默认调色板一一对应）。 */
export const SEMANTIC = {
  /** 天空 / 无物体 */
  EMPTY: 0,
  BUILDING: 1,
  VEGETATION: 2,
  GROUND: 3,
  SKY: 4,
} as const;

/** 默认调色板：semanticId → RGB（A 固定 255）。 */
export const DEFAULT_PALETTE: Readonly<Record<number, readonly [number, number, number]>> = {
  0: [0, 0, 0],          // 天空/无物体
  1: [255, 0, 0],        // building 红
  2: [0, 200, 0],        // vegetation 绿
  3: [139, 90, 43],      // ground 褐
  4: [80, 140, 255],     // sky 蓝
};

/** 传感器光学参数。nearM/farM 为期望值（Phase 0 受引擎动态 near/far 约束，见模块注释）。 */
export interface SensorCamParams {
  /** 垂直 FOV（度）。 */
  fovYDeg: number;
  /** 期望像素宽（Phase 0 实际渲染分辨率 = 主 canvas）。 */
  width: number;
  /** 期望像素高。 */
  height: number;
  /** 期望近距（米）。 */
  nearM: number;
  /** 期望远距（米）。 */
  farM: number;
}

/** 单帧采集位姿：经纬度（度）+ 高度（米）+ 弧度姿态（与 Camera.setView 同约定）。 */
export interface SensorPose {
  lonDeg: number;
  latDeg: number;
  heightM: number;
  /** 0 = 北，正 = 向东（弧度）。 */
  headingRad: number;
  /** 0 = 地平线，负 = 向下，-π/2 = nadir（弧度）。 */
  pitchRad: number;
  /** 绕视线（弧度），Phase 0 恒 0。 */
  rollRad: number;
  /**
   * 米制 ECEF 直传（可选，缺省走 lon/lat 分支）。位姿源持有真值 ECEF 时
   * 应直传：经 fromDegrees(lon,lat) 的往返会把位姿源的 ENU 线性近似误差
   * 带进渲染相机（0.02-0.35m），掠墙像素被 1/sin(夹角) 放大成米级深度残差
   * （W-A 深度残差收尾，2026-10-18）。与 sim-kernel 帧 pos_ecef 同约定。
   */
  posEcefM?: [number, number, number];
}

/**
 * 采集位姿 → setView 米制 ECEF 目的地（真 WGS84 椭球约定）。
 *
 * 背景（febba8d 后的双约定世界）：`Camera.resolveDestination` 的
 * `{lon,lat,height}` 分支已改为引擎线性归一化压扁世界（Globe/海洋/地形
 * 系），而传感器数据链路——CityBlockBuilder 城市顶点、90 页 SSE
 * `pos_ecef` 伴飞盒、`SensorFrameMeta.camPosEcefM`（"与 fromDegrees 同
 * 约定"）、depth 线性化米制换算——全部是真 WGS84 椭球的归一化 ECEF。
 * 采集相机必须与被观测物体同约定：走压扁分支会让视锥整体偏离城市
 * ~11km（31°N 两约定地表模长差），seg/depth 全空（2026-09-26 回归）。
 *
 * 因此 SensorCam 一律显式传米制 ECEF——setView 的 x/y/z 分支
 * （`×1/EARTH_SCALE` 归一化）两个约定共用，未被 febba8d 改动。
 */
export function sensorCamEcefDestination(pose: SensorPose): Cartesian3 {
  // 米制 ECEF 直传优先（见 SensorPose.posEcefM 注释）：setView 的 x/y/z
  // 分支 ×1/EARTH_SCALE 归一化，两约定共用。
  if (pose.posEcefM) {
    return new Cartesian3(pose.posEcefM[0], pose.posEcefM[1], pose.posEcefM[2]);
  }
  return Cartesian3.fromDegrees(pose.lonDeg, pose.latDeg, pose.heightM);
}

export interface SensorFrameMeta {
  intrinsics: { fx: number; fy: number; cx: number; cy: number };
  /** 水平 FOV（度），由 fovY 与实际纵横比推出。 */
  hfovDeg: number;
  /** 采集时刻（仿真时钟，秒）。 */
  tCaptureSim: number;
  /** 相机 ECEF 位置（米，引擎归一化坐标 × EARTH_SCALE，与 fromDegrees 同约定）。 */
  camPosEcefM: [number, number, number];
  /** [w,x,y,z]，body(FLU: 前-左-上)→ENU 旋转（列 = [forward,left,up]）。 */
  camQuat: [number, number, number, number];
  /** 线性化实际使用的 near/far（米，渲染后引擎动态值）。 */
  nearM: number;
  farM: number;
  /** 参数期望值（记录用）。 */
  requestedNearM: number;
  requestedFarM: number;
  fovYDeg: number;
  width: number;
  height: number;
}

/** 分阶段计时统计摘要（ms）。 */
export interface SensorStageTiming {
  count: number;
  meanMs: number;
  maxMs: number;
}

/** 录制器聚合的分阶段计时报告（由 `__SENSOR_RECORD.status().timing` 暴露）。 */
export interface SensorTimingReport {
  frames: number;
  stages: Record<string, SensorStageTiming>;
}

/** 分阶段耗时聚合器（每阶段跟踪 count / total / max）。 */
export class SensorTimingAccumulator {
  private _frames = 0;
  private readonly _stages = new Map<string, { count: number; totalMs: number; maxMs: number }>();

  reset(): void {
    this._frames = 0;
    this._stages.clear();
  }

  recordStage(name: string, ms: number): void {
    if (!Number.isFinite(ms) || ms < 0) return;
    let s = this._stages.get(name);
    if (!s) {
      s = { count: 0, totalMs: 0, maxMs: 0 };
      this._stages.set(name, s);
    }
    s.count += 1;
    s.totalMs += ms;
    if (ms > s.maxMs) s.maxMs = ms;
  }

  recordFrame(stages: Record<string, number>): void {
    this._frames += 1;
    for (const [k, v] of Object.entries(stages)) {
      this.recordStage(k, v);
    }
  }

  snapshot(): SensorTimingReport {
    const stages: Record<string, SensorStageTiming> = {};
    for (const [k, v] of this._stages) {
      stages[k] = {
        count: v.count,
        meanMs: v.count > 0 ? v.totalMs / v.count : 0,
        maxMs: v.maxMs,
      };
    }
    return { frames: this._frames, stages };
  }
}

/** 一帧合成传感器数据（三通道同帧同视锥）。 */
export interface SensorFrame {
  /** 实际渲染宽（= 主 canvas drawing buffer 宽）。 */
  width: number;
  height: number;
  /** RGB（PNG dataURL，主 canvas 原生导出）。 */
  rgb: string;
  /** 深度（米，行主序、左上原点、length = w*h；天空 = far 值）。 */
  depth: Float32Array;
  /** 语义分割 RGBA（每像素 4 字节，查调色板着色）。 */
  seg: Uint8Array;
  /** 每像素语义 id（0..4，调试/训练侧可直接消费）。 */
  segIds: Uint32Array;
  /**
   * F12 每像素实例段 id（可选；缺省 = 场景无实例图元）。
   * 0 = 背景或非实例图元；bit23 置位值（{@link PICK_INSTANCE_FLAG} | 建筑序号）
   * = 实例像素。全分辨率，与 seg/depth 同尺寸同序——RLE 导出的数据源。
   */
  instanceSegIds?: Uint32Array;
  /**
   * F74 表面法向通道（可选，SensorCamOptions.exportNormal 开启才有）。
   * G-Buffer normal 附件（rgba16float，世界系=ECEF）读回解码为 xyz f32：
   * 行主序、左上原点、length = w*h*3；几何像素 |n|≈1（f16 精度 ~1e-3），
   * 天空/无几何 = 零向量 (0,0,0)（G-Buffer 清屏值 + unlit 图元标记，可识别）。
   * 语义对齐 dataset-tools schema vision.normal（uri 编码在 90 页 onFrame
   * 组装，与 seg.width/height 同模式）。
   */
  normal?: Float32Array;
  /**
   * 双目立体通道（可选，SensorCamOptions.stereo 开启才有；Wave1-B1）。
   * 右目 = 左目 pose 沿 body-left 反向平移 baselineM 的同姿态平行光轴渲染，
   * 语义对齐 dataset-tools schema vision.stereo（uri 编码在 SensorRecorder
   * 落 FrameRecord 时组装）。
   */
  stereo?: {
    baselineM: number;
    mode: 'rgb' | 'full';
    /** 右目 RGB（PNG dataURL，与 frame.rgb 同导出路径）。 */
    rightRgb: string;
    /** 右目深度（米，与 depth 同构；mode='full' 才渲染/读回）。 */
    rightDepth?: Float32Array;
    /** 右目 meta（camPosEcefM=平移后光心；camQuat 与左目相同——平行光轴）。 */
    rightMeta: SensorFrameMeta;
  };
  meta: SensorFrameMeta;
  /** Worker 预编码的内联 URI 缓存（SensorRecorder 优先复用，避免主线程重复 base64）。 */
  encodedUris?: {
    depthUri?: string;
    normalUri?: string;
    rightDepthUri?: string;
  };
  /** 单帧采集分阶段耗时（ms，诊断用，不进 FrameRecord）。 */
  timing?: Record<string, number>;
}

/** pickId → 语义 id 的可注入映射（0 = 天空/背景）。 */
export type PickIdToSemantic = (pickId: number) => number;

/**
 * F12 实例像素标记位：pick id 平面中 bit23 置位的值为建筑实例
 * （低 23 位 = CityBlockBuilder 建筑序号），与 primitive pickId 空间隔离。
 * 与 PickShader.INSTANCE_FLAG / bbox-from-seg INSTANCE_FLAG 三方对齐。
 */
export const PICK_INSTANCE_FLAG = 0x800000;

/** 双目立体选项（Wave1-B1）。 */
export interface StereoOptions {
  /** 左右目基线（米，>0）。右目 = 左目沿 body-left 反方向平移 baselineM。 */
  baselineM: number;
  /**
   * 'rgb'（缺省）：右目仅 RGB（立体匹配/视差训练默认档，跳过右目深度读回
   * 省带宽）；'full'：右目另含 depth 深度通道（与左目 vision.depth 同构）。
   */
  mode?: 'rgb' | 'full';
}

export interface SensorCamOptions extends SensorCamParams {
  /** F74 表面法向导出开关（缺省 false——缺省路径逐位兼容：不建读回缓冲、
   * 不推帧钩子、SensorFrame.normal 不出现，录制/性能零影响）。开启后
   * capture 在 depth 同一帧钩子里多拷一份 G-Buffer normal 附件（rgba16float
   * → xyz f32），SensorFrame.normal = w*h*3 行主序 xyz，天空 = 零向量。 */
  exportNormal?: boolean;
  /** pickId→语义映射，缺省全 0（全画面视作背景）。 */
  pickIdToSemantic?: PickIdToSemantic;
  /** 调色板（缺省 {@link DEFAULT_PALETTE}）。 */
  palette?: Readonly<Record<number, readonly [number, number, number]>>;
  /** 双目立体（可选，缺省不渲染右目——单目行为与历史版本逐位一致）。 */
  stereo?: StereoOptions;
  /** 编码 Worker 池并发数（缺省按 CPU 核心数取 2..4）。 */
  workerPoolSize?: number;
  /** Worker PNG 编码行滤波算法（0..4；缺省 0=None）。 */
  pngFilter?: PngFilterType;
  /** Worker PNG 编码后端（'auto' 缺省：紧凑 RGBA 优先 OffscreenCanvas.convertToBlob；'deflate' 强制纯 CompressionStream）。 */
  pngCodec?: 'auto' | 'deflate';
}

/**
 * 由相机正交基（forward / left / up，ENU 单位向量）求 [w,x,y,z] 四元数
 * （body→ENU）。列 = [forward,left,up] 的右旋矩阵：forward×left = up。
 * Shepperd 方法，纯函数（单测锚点）。
 */
export function quatFromFLU(
  forward: { x: number; y: number; z: number },
  left: { x: number; y: number; z: number },
  up: { x: number; y: number; z: number },
): [number, number, number, number] {
  const m00 = forward.x, m10 = forward.y, m20 = forward.z;
  const m01 = left.x,    m11 = left.y,    m21 = left.z;
  const m02 = up.x,      m12 = up.y,      m22 = up.z;
  const tr = m00 + m11 + m22;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    return [s / 4, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s];
  }
  if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    return [(m21 - m12) / s, s / 4, (m01 + m10) / s, (m02 + m20) / s];
  }
  if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    return [(m02 - m20) / s, (m01 + m10) / s, s / 4, (m12 + m21) / s];
  }
  const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
  return [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s / 4];
}

/**
 * 双目右目光心（米制 ECEF）：p_right = p_left − baselineM · R(q)·[0,1,0]。
 *
 * body-left = R(q)·[0,1,0]（cam_quat 列 = [forward,left,up]，见
 * {@link quatFromFLU}）；右目在机体坐标 -X 侧（body-left 反向平移），
 * 与 dataset-tools schema `vision.stereo` 约定逐字对齐——两目 cam_quat
 * 相同（同姿态平行光轴），仅光心平移。ECEF 米制直接平移（引擎归一化
 * 世界中 setView x/y/z 分支自行 ×1/EARTH_SCALE，本函数不掺缩放）。
 * 纯函数（单测锚点）：q=[1,0,0,0] 时 FLU 恰对齐 ENU，右目沿 -Y 平移。
 */
export function stereoRightEyeEcefM(
  pLeftEcefM: readonly [number, number, number],
  camQuat: readonly [number, number, number, number],
  baselineM: number,
): [number, number, number] {
  const [qw, qx, qy, qz] = camQuat;
  // R(q)·v 标准式：v' = v + w·t + cross(q.xyz, t)，t = 2·cross(q.xyz, v)
  const vx = 0, vy = 1, vz = 0;
  const tx = 2 * (qy * vz - qz * vy);          // cross(q.xyz,[0,1,0]) ×2
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  const leftX = vx + qw * tx + (qy * tz - qz * ty);
  const leftY = vy + qw * ty + (qz * tx - qx * tz);
  const leftZ = vz + qw * tz + (qx * ty - qy * tx);
  return [
    pLeftEcefM[0] - baselineM * leftX,
    pLeftEcefM[1] - baselineM * leftY,
    pLeftEcefM[2] - baselineM * leftZ,
  ];
}

/** pickId（24bit，RGBA 低 3 字节）→ 语义 id → 调色板查色。纯函数（单测锚点）。 */
export function decodeSegPixel(
  r: number, g: number, b: number,
  pickIdToSemantic: PickIdToSemantic,
  palette: Readonly<Record<number, readonly [number, number, number]>>,
): { semanticId: number; rgba: [number, number, number, number] } {
  const pickId = r | (g << 8) | (b << 16);
  const semanticId = pickId === 0 ? 0 : pickIdToSemantic(pickId);
  const c = palette[semanticId] ?? [0, 0, 0];
  return { semanticId, rgba: [c[0], c[1], c[2], 255] };
}

/** 单目 GPU 阶段原始读回产物（供后台 Worker 编码）。 */
interface RawEyeReadback {
  w: number;
  h: number;
  rgbBuffer: ArrayBuffer | null;
  rgbBytesPerRow: number;
  fallbackRgbDataUrl: string | null;
  depthBuffer: ArrayBuffer | null;
  depthBytesPerRow: number;
  normalBuffer: ArrayBuffer | null;
  normalBytesPerRow: number;
  pickDump: { w: number; h: number; data: Uint8Array } | null;
  meta: SensorFrameMeta;
  nearNorm: number;
  farNorm: number;
  gpuTiming: {
    render: number;
    rgbReadback: number;
    gpuWait: number;
    bufferCopy: number;
  };
}

/**
 * SensorCam —— 绑定 Scene 的合成传感器相机（P1-11 异步回读 + Worker 编码）。
 *
 * 每帧拆为两阶段：
 *  1. GPU 阶段（串行互斥，~5-10ms）：设位姿 → scene.render() → 同步 camSnap →
 *     OffscreenCanvas 2D drawImage+getImageData 锁存 RGB（零侵入主管线）→
 *     pick/depth/normal 并行 mapAsync → slice 成可 transfer 的 ArrayBuffer → 还原相机；
 *  2. 编码阶段（Worker 池并行，主线程不阻塞）：transfer 原始缓冲入 Worker，后台完成
 *     PNG 编码（filter + CompressionStream deflate + CRC32 + base64）、深度 stride 剥离+
 *     线性化+base64、法向 f16→f32+base64；同时主线程零分配解码 seg 平面。
 */
export class SensorCam {
  private readonly _scene: Scene;
  private readonly _params: SensorCamParams;
  private readonly _pickIdToSemantic: PickIdToSemantic;
  private readonly _palette: Readonly<Record<number, readonly [number, number, number]>>;
  private readonly _stereo: { baselineM: number; mode: 'rgb' | 'full' } | null;
  /** F74：法向导出开关（缺省 false → 缺省路径逐位兼容）。 */
  private readonly _exportNormal: boolean;
  private readonly _pngFilter: PngFilterType;
  private readonly _pngCodec: 'auto' | 'deflate';
  private readonly _workerPool: SensorEncodeWorkerPool;

  /** 复用的 OffscreenCanvas（路径 A：WebGPU canvas → 2D drawImage → getImageData）。 */
  private _rgbCanvas: OffscreenCanvas | null = null;
  private _rgbCtx: OffscreenCanvasRenderingContext2D | null = null;

  /** GPU 渲染与读回阶段 FIFO 互斥锁（编码阶段不持锁，允许多帧流水线重叠）。 */
  private _gpuBusy = false;
  private readonly _gpuWaiters: Array<() => void> = [];

  constructor(scene: Scene, options: SensorCamOptions) {
    this._scene = scene;
    this._params = {
      fovYDeg: options.fovYDeg,
      width: options.width,
      height: options.height,
      nearM: options.nearM,
      farM: options.farM,
    };
    this._pickIdToSemantic = options.pickIdToSemantic ?? (() => 0);
    this._palette = options.palette ?? DEFAULT_PALETTE;
    this._stereo = options.stereo && options.stereo.baselineM > 0
      ? { baselineM: options.stereo.baselineM, mode: options.stereo.mode ?? 'rgb' }
      : null;
    this._exportNormal = options.exportNormal === true;
    // filter=0(None) 在 CompressionStream('deflate') 下仅 ~49ms vs filter=1 ~115ms（实测快 2.3×）
    this._pngFilter = options.pngFilter ?? 0;
    this._pngCodec = options.pngCodec ?? 'auto';
    this._workerPool = new SensorEncodeWorkerPool(options.workerPoolSize);
    this._workerPool.warmup();
  }

  get params(): Readonly<SensorCamParams> { return this._params; }

  /** 场景是否已初始化（G-Buffer 就绪，可 capture）。 */
  isReady(): boolean {
    return this._scene.getDepthTexture() !== null && this._scene.gbufferPass !== null;
  }

  /** 释放后台编码 Worker 池与离屏画布引用。 */
  dispose(): void {
    this._workerPool.dispose();
    this._rgbCanvas = null;
    this._rgbCtx = null;
  }

  /**
   * 以给定位姿渲染一帧并导出三通道（stereo 开启时额外渲染右目）。
   * 渲染前保存相机状态、渲染后原样还原，主循环渲染不受污染。
   */
  async capture(pose: SensorPose, tCaptureSim?: number): Promise<SensorFrame> {
    return this.captureDeferred(() => ({
      pose,
      tCaptureSim: tCaptureSim ?? performance.now() / 1000,
    }));
  }

  /**
   * 流水线专用入口：拿到 GPU 阶段互斥锁后再同步调用 `snapPose()` 获取当刻位姿与
   * `tCaptureSim`，随即零 await 同步执行 `scene.render()`，确保位姿快照与渲染帧
   * 之间无异步间隙；GPU 读回结束后立即释放 GPU 锁，后台 Worker 并行完成编码。
   */
  async captureDeferred(
    snapPose: () => { pose: SensorPose; tCaptureSim: number },
  ): Promise<SensorFrame> {
    const scene = this._scene;
    if (!this.isReady()) throw new Error('SensorCam.capture: scene 尚未 initialize（G-Buffer 不存在）');

    // FIFO 进入 GPU 阶段锁：空闲时零 await 同步直达 scene.render()
    if (this._gpuBusy) {
      await new Promise<void>((resolve) => { this._gpuWaiters.push(resolve); });
    }
    this._gpuBusy = true;

    let leftRaw: RawEyeReadback;
    let rightRaw: RawEyeReadback | null = null;
    const st = this._stereo;

    const cam = scene.camera;
    const saved = {
      position: Cartesian3.clone(cam.position),
      direction: Cartesian3.clone(cam.direction),
      up: Cartesian3.clone(cam.up),
      right: Cartesian3.clone(cam.right),
      fov: cam.frustum.fov,
      aspect: cam.frustum.aspectRatio,
      near: cam.frustum.near,
      far: cam.frustum.far,
    };

    try {
      // 在 render 那一刻同步取位姿与 tSim（任何 await 之前）
      const { pose, tCaptureSim: tSim } = snapPose();

      // ── 左目 GPU 阶段 ──
      leftRaw = await this.renderEyeGpu({
        pose,
        tCaptureSim: tSim,
        wantDepth: true,
        wantSeg: true,
        wantNormal: this._exportNormal,
      });

      // ── 右目 GPU 阶段（stereo 开启时）──
      if (st) {
        const rightPose: SensorPose = {
          ...pose,
          posEcefM: stereoRightEyeEcefM(leftRaw.meta.camPosEcefM, leftRaw.meta.camQuat, st.baselineM),
        };
        rightRaw = await this.renderEyeGpu({
          pose: rightPose,
          tCaptureSim: tSim,
          wantDepth: st.mode === 'full',
          wantSeg: false,
          lockNearNorm: leftRaw.nearNorm,
          lockFarNorm: leftRaw.farNorm,
        });
      }
    } finally {
      // ── 还原相机并释放 GPU 锁（无论成败；下一帧立即可开始 GPU 渲染）──
      cam.position.x = saved.position.x;
      cam.position.y = saved.position.y;
      cam.position.z = saved.position.z;
      cam.direction.x = saved.direction.x;
      cam.direction.y = saved.direction.y;
      cam.direction.z = saved.direction.z;
      cam.up.x = saved.up.x;
      cam.up.y = saved.up.y;
      cam.up.z = saved.up.z;
      cam.right.x = saved.right.x;
      cam.right.y = saved.right.y;
      cam.right.z = saved.right.z;
      (cam as unknown as { _viewDirty: boolean })._viewDirty = true;
      cam.frustum.fov = saved.fov;
      cam.frustum.near = saved.near;
      cam.frustum.far = saved.far;
      cam.setAspectRatio(saved.aspect);
      this._releaseGpuLock();
    }

    // ── 阶段 2（GPU 锁已释放）：Worker 并行编码 + 主线程零分配 seg 解码 ──
    const encodeJob: EncodeJobPayload = {
      width: leftRaw.w,
      height: leftRaw.h,
      ...(leftRaw.rgbBuffer
        ? {
            rgb: {
              buffer: leftRaw.rgbBuffer,
              bytesPerRow: leftRaw.rgbBytesPerRow,
              pixelFormat: 'rgba' as const,
              filter: this._pngFilter,
              codec: this._pngCodec,
            },
          }
        : {}),
      ...(leftRaw.depthBuffer
        ? {
            depth: {
              buffer: leftRaw.depthBuffer,
              bytesPerRow: leftRaw.depthBytesPerRow,
              nearNorm: leftRaw.nearNorm,
              farNorm: leftRaw.farNorm,
              wantUri: true,
            },
          }
        : {}),
      ...(leftRaw.normalBuffer
        ? {
            normal: {
              buffer: leftRaw.normalBuffer,
              bytesPerRow: leftRaw.normalBytesPerRow,
              wantUri: true,
            },
          }
        : {}),
      ...(rightRaw && rightRaw.rgbBuffer
        ? {
            rightRgb: {
              buffer: rightRaw.rgbBuffer,
              bytesPerRow: rightRaw.rgbBytesPerRow,
              pixelFormat: 'rgba' as const,
              filter: this._pngFilter,
              codec: this._pngCodec,
            },
          }
        : {}),
      ...(rightRaw && rightRaw.depthBuffer
        ? {
            rightDepth: {
              buffer: rightRaw.depthBuffer,
              bytesPerRow: rightRaw.depthBytesPerRow,
              nearNorm: rightRaw.nearNorm,
              farNorm: rightRaw.farNorm,
              wantUri: true,
            },
          }
        : {}),
    };

    const tEncodeWait0 = performance.now();
    const encodePromise = this._workerPool.encode(encodeJob);

    // 与 Worker 编码重叠执行 seg 平面解码（零堆对象分配快路径）
    const tSeg0 = performance.now();
    const segOut = leftRaw.pickDump
      ? this._decodeSegPlane(leftRaw.pickDump, leftRaw.w, leftRaw.h)
      : {
          seg: new Uint8Array(leftRaw.w * leftRaw.h * 4),
          segIds: new Uint32Array(leftRaw.w * leftRaw.h),
          instanceSegIds: new Uint32Array(leftRaw.w * leftRaw.h),
        };
    const segDecodeMs = performance.now() - tSeg0;

    const encoded = await encodePromise;
    const workerWallMs = performance.now() - tEncodeWait0;

    const leftRgb = encoded.rgbDataUrl ?? leftRaw.fallbackRgbDataUrl ?? '';
    const stereo: SensorFrame['stereo'] = st && rightRaw
      ? {
          baselineM: st.baselineM,
          mode: st.mode,
          rightRgb: encoded.rightRgbDataUrl ?? rightRaw.fallbackRgbDataUrl ?? '',
          rightDepth: encoded.rightDepth,
          rightMeta: rightRaw.meta,
        }
      : undefined;

    const timing: Record<string, number> = {
      render: leftRaw.gpuTiming.render + (rightRaw?.gpuTiming.render ?? 0),
      rgbReadback: leftRaw.gpuTiming.rgbReadback + (rightRaw?.gpuTiming.rgbReadback ?? 0),
      gpuWait: leftRaw.gpuTiming.gpuWait + (rightRaw?.gpuTiming.gpuWait ?? 0),
      bufferCopy: leftRaw.gpuTiming.bufferCopy + (rightRaw?.gpuTiming.bufferCopy ?? 0),
      segDecode: segDecodeMs,
      rgbEncode: encoded.timing.rgbEncode,
      depthLinearize: encoded.timing.depthLinearize,
      base64: encoded.timing.base64,
      workerTotal: encoded.timing.workerTotal,
      workerWall: workerWallMs,
    };
    if (leftRaw.normalBuffer) {
      timing.normalDecode = encoded.timing.normalDecode;
    }

    return {
      width: leftRaw.w,
      height: leftRaw.h,
      rgb: leftRgb,
      depth: encoded.depth!,
      seg: segOut.seg,
      segIds: segOut.segIds,
      instanceSegIds: segOut.instanceSegIds,
      ...(encoded.normal ? { normal: encoded.normal } : {}),
      ...(stereo ? { stereo } : {}),
      meta: leftRaw.meta,
      encodedUris: {
        depthUri: encoded.depthUri,
        normalUri: encoded.normalUri,
        rightDepthUri: encoded.rightDepthUri,
      },
      timing,
    };
  }

  private _releaseGpuLock(): void {
    const next = this._gpuWaiters.shift();
    if (next) {
      next();
    } else {
      this._gpuBusy = false;
    }
  }

  /** 懒创建/复用与 canvas 同尺寸的 OffscreenCanvas 2D 上下文（路径 A）。 */
  private _ensureRgbCanvas(w: number, h: number): OffscreenCanvasRenderingContext2D | null {
    if (typeof OffscreenCanvas === 'undefined') return null;
    if (!this._rgbCanvas || this._rgbCanvas.width !== w || this._rgbCanvas.height !== h) {
      this._rgbCanvas = new OffscreenCanvas(w, h);
      // 实测 WebGPU canvas drawImage→getImageData：默认 2D 上下文 ~4ms，
      // willReadFrequently:true 反而触发慢速回读 ~6-12ms
      this._rgbCtx = this._rgbCanvas.getContext('2d');
    }
    return this._rgbCtx;
  }

  /**
   * 零分配 seg 平面解码：利用画面水平局部性做单变量 run 缓存 + 扁平调色板，
   * 与 `decodeSegPixel` 逐像素结果逐字节一致，避免堆分配与 Map 哈希开销。
   */
  private _decodeSegPlane(
    dump: { w: number; h: number; data: Uint8Array },
    w: number,
    h: number,
  ): { seg: Uint8Array; segIds: Uint32Array; instanceSegIds: Uint32Array } {
    const seg = new Uint8Array(w * h * 4);
    const segIds = new Uint32Array(w * h);
    const instanceSegIds = new Uint32Array(w * h);
    const sw = Math.min(dump.w, w);
    const sh = Math.min(dump.h, h);
    const src = dump.data;
    const dw = dump.w;
    const mapFn = this._pickIdToSemantic;
    const palette = this._palette;

    // 扁平化常用语义 id [0..15] 调色板（小端 32 位打包 RGBA：r | g<<8 | b<<16 | 255<<24）
    const palU32 = new Uint32Array(16);
    for (let k = 0; k < 16; k++) {
      const c = palette[k];
      palU32[k] = c
        ? ((c[0] | (c[1] << 8) | (c[2] << 16) | 0xff000000) >>> 0)
        : 0xff000000;
    }

    const isLittleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
    if (isLittleEndian && (src.byteOffset & 3) === 0 && (src.byteLength & 3) === 0) {
      const src32 = new Uint32Array(src.buffer, src.byteOffset, src.byteLength >> 2);
      const seg32 = new Uint32Array(seg.buffer);

      let lastRawId = 0;
      let lastSemId = 0;
      let lastInstId = 0;
      let lastRgba32 = palU32[0]!;

      for (let y = 0; y < sh; y++) {
        const srcRow = y * dw;
        const dstRow = y * w;
        for (let x = 0; x < sw; x++) {
          const di = dstRow + x;
          const rawId = src32[srcRow + x]! & 0x00ffffff;
          if (rawId !== lastRawId) {
            lastRawId = rawId;
            lastSemId = rawId === 0 ? 0 : mapFn(rawId);
            lastInstId = (rawId & PICK_INSTANCE_FLAG) !== 0 ? rawId : 0;
            if (lastSemId >= 0 && lastSemId < 16) {
              lastRgba32 = palU32[lastSemId]!;
            } else {
              const c = palette[lastSemId];
              lastRgba32 = c
                ? ((c[0] | (c[1] << 8) | (c[2] << 16) | 0xff000000) >>> 0)
                : 0xff000000;
            }
          }
          segIds[di] = lastSemId;
          instanceSegIds[di] = lastInstId;
          seg32[di] = lastRgba32;
        }
      }
      return { seg, segIds, instanceSegIds };
    }

    // 非小端或非对齐缓冲兜底
    let lastRawId = 0;
    let lastSemId = 0;
    let lastInstId = 0;
    let lastR = palette[0]?.[0] ?? 0;
    let lastG = palette[0]?.[1] ?? 0;
    let lastB = palette[0]?.[2] ?? 0;

    for (let y = 0; y < sh; y++) {
      const srcRow = y * dw * 4;
      const dstRow = y * w;
      for (let x = 0; x < sw; x++) {
        const si = srcRow + x * 4;
        const di = dstRow + x;
        const rawId = src[si]! | (src[si + 1]! << 8) | (src[si + 2]! << 16);
        if (rawId !== lastRawId) {
          lastRawId = rawId;
          lastSemId = rawId === 0 ? 0 : mapFn(rawId);
          lastInstId = (rawId & PICK_INSTANCE_FLAG) !== 0 ? rawId : 0;
          const c = palette[lastSemId];
          lastR = c ? c[0] : 0;
          lastG = c ? c[1] : 0;
          lastB = c ? c[2] : 0;
        }
        segIds[di] = lastSemId;
        instanceSegIds[di] = lastInstId;
        const outOff = di * 4;
        seg[outOff] = lastR;
        seg[outOff + 1] = lastG;
        seg[outOff + 2] = lastB;
        seg[outOff + 3] = 255;
      }
    }
    return { seg, segIds, instanceSegIds };
  }

  /**
   * 单目 GPU 渲染 + 并行异步读回阶段（不执行 PNG/深度/法向 CPU 编码）。
   */
  private async renderEyeGpu(opts: {
    pose: SensorPose;
    tCaptureSim: number;
    wantDepth: boolean;
    wantSeg: boolean;
    wantNormal?: boolean;
    lockNearNorm?: number;
    lockFarNorm?: number;
  }): Promise<RawEyeReadback> {
    const scene = this._scene;
    const cam = scene.camera;
    const context = scene.context;

    const pickPass = opts.wantSeg ? scene.createPickPass() : null;
    const depthTex = scene.getDepthTexture()!;
    const w = depthTex.width;
    const h = depthTex.height;
    const device = context.device;

    const depthBytesPerRow = Math.ceil((w * 4) / 256) * 256;
    const depthBuf = opts.wantDepth
      ? device.createBuffer({
          label: 'SensorCam.DepthReadback',
          size: depthBytesPerRow * h,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
      : null;

    const depthHook = depthBuf
      ? (encoder: GPUCommandEncoder): void => {
          encoder.copyTextureToBuffer(
            { texture: depthTex },
            { buffer: depthBuf, bytesPerRow: depthBytesPerRow },
            { width: w, height: h },
          );
        }
      : null;
    if (depthHook) scene.frameHooks.push(depthHook);

    const normalTex = (opts.wantNormal && scene.gbufferPass
      ? scene.gbufferPass.textures.normal
      : null) as GPUTexture | null;
    const normalBytesPerRow = Math.ceil((w * 8) / 256) * 256;
    const normalBuf = normalTex
      ? device.createBuffer({
          label: 'SensorCam.NormalReadback',
          size: normalBytesPerRow * h,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
      : null;

    const normalHook = normalBuf && normalTex
      ? (encoder: GPUCommandEncoder): void => {
          encoder.copyTextureToBuffer(
            { texture: normalTex },
            { buffer: normalBuf, bytesPerRow: normalBytesPerRow },
            { width: w, height: h },
          );
        }
      : null;
    if (normalHook) scene.frameHooks.push(normalHook);

    const savedDebugFull = pickPass ? pickPass.debugFullViewport : null;
    if (pickPass) pickPass.debugFullViewport = true;

    try {
      cam.setView({
        destination: sensorCamEcefDestination(opts.pose),
        orientation: {
          heading: opts.pose.headingRad,
          pitch: opts.pose.pitchRad,
          roll: opts.pose.rollRad,
        },
      });
      cam.setAspectRatio(w / h);
      cam.frustum.fov = Camera.fovFromVerticalFov(
        CesiumMath.toRadians(this._params.fovYDeg), w / h);
      if (opts.lockNearNorm != null && opts.lockFarNorm != null) {
        cam.frustum.near = opts.lockNearNorm;
        cam.frustum.far = opts.lockFarNorm;
        (cam as unknown as { _projDirty: boolean })._projDirty = false;
        const projPos = (cam as unknown as { _projPos: Cartesian3 })._projPos;
        projPos.x = cam.position.x;
        projPos.y = cam.position.y;
        projPos.z = cam.position.z;
      }

      const tRender0 = performance.now();
      const pickPromise = opts.wantSeg ? scene.pick(0, 0) : null;
      const w4log = (window as unknown as { __W4_CAMLOG?: unknown[] }).__W4_CAMLOG
        ?? ((window as unknown as { __W4_CAMLOG?: unknown[] }).__W4_CAMLOG = []);
      if (Array.isArray(w4log)) {
        w4log.push({
          pos: [cam.position.x, cam.position.y, cam.position.z],
          dir: [cam.direction.x, cam.direction.y, cam.direction.z],
          up: [cam.up.x, cam.up.y, cam.up.z],
          near: cam.frustum.near, far: cam.frustum.far,
          viewDirty: (cam as unknown as { _viewDirty: boolean })._viewDirty,
          projDirty: (cam as unknown as { _projDirty: boolean })._projDirty,
        });
        if (w4log.length > 24) w4log.shift();
      }
      scene.render();
      const renderMs = performance.now() - tRender0;

      // W10 渲染时刻相机快照（任何 await 之前）
      const camSnap = {
        fov: cam.frustum.fovy,
        near: cam.frustum.near,
        far: cam.frustum.far,
        dir: Cartesian3.clone(cam.direction),
        up: Cartesian3.clone(cam.up),
        pos: Cartesian3.clone(cam.position),
      };

      // 立即摘除一次性帧钩子，防止主循环 rAF 复用 mapped buffer
      if (depthHook) {
        const hookIdx = scene.frameHooks.indexOf(depthHook);
        if (hookIdx !== -1) scene.frameHooks.splice(hookIdx, 1);
      }
      if (normalHook) {
        const hookIdx = scene.frameHooks.indexOf(normalHook);
        if (hookIdx !== -1) scene.frameHooks.splice(hookIdx, 1);
      }

      // ── RGB 读回（路径 A：OffscreenCanvas drawImage + getImageData，立即锁存本帧像素）──
      const tRgb0 = performance.now();
      let rgbBuffer: ArrayBuffer | null = null;
      let fallbackRgbDataUrl: string | null = null;
      const rgbCtx = this._ensureRgbCanvas(w, h);
      if (rgbCtx) {
        rgbCtx.drawImage(context.canvas, 0, 0);
        const imgData = rgbCtx.getImageData(0, 0, w, h);
        const d = imgData.data;
        rgbBuffer = (d.byteOffset === 0 && d.byteLength === d.buffer.byteLength)
          ? d.buffer
          : d.slice().buffer;
      } else {
        fallbackRgbDataUrl = context.canvas.toDataURL('image/png');
      }
      const rgbReadbackMs = performance.now() - tRgb0;

      // ── pick / depth / normal 并行 GPU readback（同轮 await，不再串行往返）──
      const tGpuWait0 = performance.now();
      const pickDumpPromise = pickPass ? pickPass.debugDumpPickTexture() : Promise.resolve(null);
      const depthMapPromise = depthBuf ? depthBuf.mapAsync(GPUMapMode.READ) : Promise.resolve();
      const normalMapPromise = normalBuf ? normalBuf.mapAsync(GPUMapMode.READ) : Promise.resolve();

      const [, pickDump] = await Promise.all([
        pickPromise ?? Promise.resolve(null),
        pickDumpPromise,
        depthMapPromise,
        normalMapPromise,
      ]);
      const gpuWaitMs = performance.now() - tGpuWait0;

      // mapped range 不可直接 transfer：slice 成独立 ArrayBuffer 后立刻 unmap
      const tCopy0 = performance.now();
      let depthBuffer: ArrayBuffer | null = null;
      if (depthBuf) {
        depthBuffer = depthBuf.getMappedRange().slice(0);
        depthBuf.unmap();
      }
      let normalBuffer: ArrayBuffer | null = null;
      if (normalBuf) {
        normalBuffer = normalBuf.getMappedRange().slice(0);
        normalBuf.unmap();
      }
      const bufferCopyMs = performance.now() - tCopy0;

      // ── meta：内参 / 位姿真值（全部取 render 时刻快照）──
      const fx = (h / 2) / Math.tan(camSnap.fov / 2);
      const hfovRad = 2 * Math.atan((w / 2) / fx);
      const fwd = Cartesian3.normalize(camSnap.dir, new Cartesian3());
      const upW = Cartesian3.normalize(camSnap.up, new Cartesian3());
      const left = Cartesian3.normalize(Cartesian3.cross(upW, fwd, new Cartesian3()), new Cartesian3());
      const quat = quatFromFLU(fwd, left, upW);
      const pos = camSnap.pos;

      return {
        w,
        h,
        rgbBuffer,
        rgbBytesPerRow: w * 4,
        fallbackRgbDataUrl,
        depthBuffer,
        depthBytesPerRow,
        normalBuffer,
        normalBytesPerRow,
        pickDump,
        meta: {
          intrinsics: { fx, fy: fx, cx: w / 2, cy: h / 2 },
          hfovDeg: CesiumMath.toDegrees(hfovRad),
          tCaptureSim: opts.tCaptureSim,
          camPosEcefM: [pos.x * EARTH_SCALE, pos.y * EARTH_SCALE, pos.z * EARTH_SCALE],
          camQuat: quat,
          nearM: camSnap.near * EARTH_SCALE,
          farM: camSnap.far * EARTH_SCALE,
          requestedNearM: this._params.nearM,
          requestedFarM: this._params.farM,
          fovYDeg: this._params.fovYDeg,
          width: this._params.width,
          height: this._params.height,
        },
        nearNorm: camSnap.near,
        farNorm: camSnap.far,
        gpuTiming: {
          render: renderMs,
          rgbReadback: rgbReadbackMs,
          gpuWait: gpuWaitMs,
          bufferCopy: bufferCopyMs,
        },
      };
    } finally {
      if (depthHook) {
        const hookIdx = scene.frameHooks.indexOf(depthHook);
        if (hookIdx !== -1) scene.frameHooks.splice(hookIdx, 1);
      }
      if (normalHook) {
        const hookIdx = scene.frameHooks.indexOf(normalHook);
        if (hookIdx !== -1) scene.frameHooks.splice(hookIdx, 1);
      }
      if (pickPass && savedDebugFull !== null) pickPass.debugFullViewport = savedDebugFull;
      depthBuf?.destroy();
      normalBuf?.destroy();
    }
  }
}

// ── 采样调度（不依赖 rAF：headless 后台标签 rAF 会停，setInterval 不会）──────

/** FrameRecord（字段名严格对齐 dataset-tools/schema/frame-record.ts）。 */
export interface FrameRecord {
  frame_id: string;
  scenario_id: string;
  episode_id: string;
  step_index: number;
  sim_time_s: number;
  seed: bigint;
  vision: {
    rgb: {
      uri: string; w: number; h: number;
      fx: number; fy: number; cx: number; cy: number;
      distortion: [number, number, number, number, number];
      hfov_deg: number;
    };
    depth: { uri: string; fmt: 'f32' | 'u16'; near_m: number; far_m: number; unit: 'm' };
    /**
     * seg 通道。旧格式：data = G×G 语义 id 方阵（无 width/height/encoding）。
     * F12 新格式：encoding 'rle-palette' + 全分辨率 RLE（data = [value,run,...]，
     * value 语义：0 背景 / 1..4 调色板 cls / 0x800000|n 建筑实例 n），
     * palette 查表在消费侧；grid32 为旧 32×32 兼容副本（离线重放）。
     */
    seg: {
      uri: string; palette_map_ref: string;
      width?: number; height?: number;
      encoding?: 'rle-palette';
      data?: number[];
      grid32?: number[];
    };
    bbox2d: Array<{ cls: string; track_id: number; x1: number; y1: number; x2: number; y2: number }>;
    /**
     * 双目立体（可选通道，Wave1-B1；字段名严格对齐 dataset-tools/schema
     * frame-record.ts L149-166）：右目 = 左目 pose 沿 body-left 反方向平移
     * baseline_m 的同姿态平行光轴；mode='rgb' 右目仅 RGB，'full' 另含
     * depth（与左目 vision.depth 同构）。未携带 stereo 的旧帧完全向后兼容。
     */
    stereo?: {
      baseline_m: number;
      mode: 'rgb' | 'full';
      right: {
        rgb: FrameRecord['vision']['rgb'];
        depth?: FrameRecord['vision']['depth'];
      };
    };
    /**
     * F74 表面法向（可选通道，exportNormal 开启时由 SensorRecorder._tick
     * 组装，字段名严格对齐 dataset-tools/schema frame-record.ts vision.normal）。
     * 数据源 = SensorFrame.normal（G-Buffer normal 附件读回，xyz f32 w*h*3，
     * 世界系=ECEF，天空/无几何 = 零向量）。uri 固定 inline 内嵌（单帧 b64
     * ~23MB < CDP 单消息 64MB，episode 走 take() 分块——lidar raw-bin 附件
     * 模式反而要求 CDP↔磁盘二进制通道，无既成协议，弃）。
     */
    normal?: {
      uri: string;                 // 'inline:f32xyz-base64;<b64>'（Recorder 组装，缺省路径不出现）
      encoding: 'f32-xyz';         // 每像素 3×f32 interleaved xyz
      layout: 'interleaved-xyz';   // 行主序、左上原点
      width: number;               // = rgb.w（全分辨率，逐像素对齐 depth）
      height: number;              // = rgb.h
      frame: 'ecef';               // 世界系 = ECEF（引擎 G-Buffer 法向原生 ECEF）
      unit: 'unit-vector';         // 几何像素 |n|≈1（f16 精度 ~1e-3）
      invalid_marker: 'zero-vector'; // |n|=0 = 天空/无几何/unlit（G-Buffer 清屏值）
    };
  };
  command: {
    mode: 'waypoint' | 'velocity' | 'attitude' | 'rc';
    target_enu: [number, number, number];
    setpoint: { vx: number; vy: number; vz: number; yaw_rate: number };
    actuator: [number, number, number, number];
  };
  action: {
    pos_ecef: [number, number, number];
    pos_enu: [number, number, number];
    quat: [number, number, number, number];
    vel_e: [number, number, number];
    ang_rate_e: [number, number, number];
    motor_rpm: [number, number, number, number];
    battery: { v: number; a: number; soc: number };
  };
  environment: {
    wind: { vec: [number, number, number]; gust_model: 'dryden' | 'const' | 'none'; params: Record<string, number> };
    temp_c: number;
    pressure_pa: number;
    gnss: { sv_visible: number; hdop: number; nlos_masked: number[]; noise_std_m: number };
  };
  align: {
    t_capture_ns: number;
    t_command_ns: number;
    latency_model_ms: { sensor: number; control: number; actuator: number };
    cam_T_body: number[];
    imu_T_body: number[];
    /**
     * F19：渲染相机真实姿态 [w,x,y,z]（FLU→ECEF 旋转：列 = [forward,left,up]
     * 均为 ECEF 归一化坐标，光轴 = forward）。capture 时从引擎相机实际基取值
     * （"渲染用什么记什么"），与云台模式无关恒写入。云台稳定（90 页
     * ?gimbal=stab）下相机与机体解耦，action.quat（机体）不再能推出相机朝向
     * ——verify-depth 等解析侧应优先消费本字段重建像素射线：
     * 像素 → 相机 FLU 系 dir=[1,-(px-cx)/fx,-(py-cy)/fy] → qRotate → ECEF 方向。
     * 注意是 ECEF 不是 ENU（引擎 cam.direction/up 原生 ECEF；曾误命名
     * cam_quat_enu 导致消费方双重变换，2026-09-23 勘误改名）。
     */
    cam_quat_ecef: [number, number, number, number];
  };
  events: Array<{ t: number; type: string; payload?: unknown }>;
}

/** buildFrameRecord 的输入（mock 指令/真值由位姿源提供，Phase 0 无闭环）。 */
export interface FrameRecordInput {
  frame: SensorFrame;
  scenarioId: string;
  episodeId: string;
  stepIndex: number;
  /** 仿真时钟（秒）。 */
  simTimeS: number;
  seed: bigint;
  /** RGB 附件 URI（Phase 0 = dataURL / inline base64，不落盘）。 */
  rgbUri: string;
  depthUri: string;
  segUri: string;
  /** F74：法向附件 uri（可选；exportNormal 时由 SensorRecorder._tick 组装
   * `inline:f32xyz-base64;<b64>`，缺省路径不传 → vision.normal 不出现）。 */
  normalUri?: string;
  /** 当前指令（mock：航线插值器产出）。 */
  commandTargetEnu: [number, number, number];
  commandSetpoint: { vx: number; vy: number; vz: number; yawRate: number };
  /** 真值速度 ENU（米/秒，来自位姿源）。 */
  velEnu: [number, number, number];
  /** 本机局部 ENU 位置（米，Phase 0 = 位姿源真值）。 */
  posEnu: [number, number, number];
  paletteMapRef?: string;
  /**
   * 双目通道（可选；SensorCam.stereo 开启时由 SensorRecorder._tick 组装）。
   * 右目附件 uri 编码固定走 default 路径（rgb=dataURL、depth=inline
   * f32-base64，与 defaultEncodeUris 同构）——自定义 encodeUris 仅作用于
   * 左目（Phase 0 简化；mode 暂只 'rgb'，rightDepthUri 现实不触发）。
   */
  stereo?: {
    baselineM: number;
    mode: 'rgb' | 'full';
    rightRgbUri: string;
    rightDepthUri?: string;
  };
}

/** 4×4 单位阵（cam_T_body：Phase 0 相机与机体重合）。 */
const IDENTITY4 = [
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
];

/**
 * 组装 FrameRecord（字段名严格对齐 dataset-tools/schema/frame-record.ts）。
 * 纯函数（单测锚点）：不触 GPU / DOM。
 */
export function buildFrameRecord(input: FrameRecordInput): FrameRecord {
  const frame = input.frame;
  const meta = frame.meta;
  const tNs = Math.round(input.simTimeS * 1e9);
  return {
    frame_id: `${input.scenarioId}/${input.episodeId}/${String(input.stepIndex).padStart(6, '0')}`,
    scenario_id: input.scenarioId,
    episode_id: input.episodeId,
    step_index: input.stepIndex,
    sim_time_s: input.simTimeS,
    seed: input.seed,

    vision: {
      rgb: {
        uri: input.rgbUri,
        w: frame.width,
        h: frame.height,
        fx: meta.intrinsics.fx,
        fy: meta.intrinsics.fy,
        cx: meta.intrinsics.cx,
        cy: meta.intrinsics.cy,
        distortion: [0, 0, 0, 0, 0],
        hfov_deg: meta.hfovDeg,
      },
      depth: {
        uri: input.depthUri,
        fmt: 'f32',
        near_m: meta.nearM,
        far_m: meta.farM,
        unit: 'm',
      },
      seg: { uri: input.segUri, palette_map_ref: input.paletteMapRef ?? PALETTE_MAP_VERSION },
      bbox2d: [],
      // F74 法向（可选通道）：normalUri + frame.normal 齐备才出 vision.normal
      // （缺省两者都缺 → 键不出现，旧帧/旧录制逐位兼容）。字段值与
      // dataset-tools schema vision.normal 逐字对齐。
      ...(input.normalUri && input.frame.normal ? {
        normal: {
          uri: input.normalUri,
          encoding: 'f32-xyz' as const,
          layout: 'interleaved-xyz' as const,
          width: frame.width,
          height: frame.height,
          frame: 'ecef' as const,
          unit: 'unit-vector' as const,
          invalid_marker: 'zero-vector' as const,
        },
      } : {}),
      // 双目（可选通道）：右目 rgb 内参/近远取右目 render 时刻 meta（平行
      // 光轴下与左目同值，但"渲染用什么记什么"）；mode='rgb' 无 right.depth
      ...(input.stereo && input.frame.stereo ? {
        stereo: {
          baseline_m: input.stereo.baselineM,
          mode: input.stereo.mode,
          right: {
            rgb: {
              uri: input.stereo.rightRgbUri,
              w: frame.width,
              h: frame.height,
              fx: input.frame.stereo.rightMeta.intrinsics.fx,
              fy: input.frame.stereo.rightMeta.intrinsics.fy,
              cx: input.frame.stereo.rightMeta.intrinsics.cx,
              cy: input.frame.stereo.rightMeta.intrinsics.cy,
              distortion: [0, 0, 0, 0, 0],
              hfov_deg: input.frame.stereo.rightMeta.hfovDeg,
            },
            ...(input.stereo.mode === 'full' && input.stereo.rightDepthUri
              ? {
                  depth: {
                    uri: input.stereo.rightDepthUri,
                    fmt: 'f32' as const,
                    near_m: input.frame.stereo.rightMeta.nearM,
                    far_m: input.frame.stereo.rightMeta.farM,
                    unit: 'm' as const,
                  },
                }
              : {}),
          },
        },
      } : {}),
    },

    command: {
      mode: 'waypoint',
      target_enu: input.commandTargetEnu,
      setpoint: {
        vx: input.commandSetpoint.vx,
        vy: input.commandSetpoint.vy,
        vz: input.commandSetpoint.vz,
        yaw_rate: input.commandSetpoint.yawRate,
      },
      actuator: [0.5, 0.5, 0.5, 0.5],
    },

    action: {
      pos_ecef: meta.camPosEcefM,
      pos_enu: input.posEnu,
      quat: meta.camQuat,
      vel_e: input.velEnu,
      ang_rate_e: [0, 0, 0],
      motor_rpm: [0, 0, 0, 0],
      battery: { v: 0, a: 0, soc: 1 },
    },

    environment: {
      wind: { vec: [0, 0, 0], gust_model: 'none', params: {} },
      temp_c: 15,
      pressure_pa: 101325,
      gnss: { sv_visible: 0, hdop: 0, nlos_masked: [], noise_std_m: 0 },
    },

    align: {
      t_capture_ns: tNs,
      t_command_ns: tNs,
      latency_model_ms: { sensor: 0, control: 0, actuator: 0 },
      cam_T_body: IDENTITY4,
      imu_T_body: IDENTITY4,
      // F19：渲染相机姿态真值（FLU→ECEF，拷贝防外部改 meta 污染帧记录）
      cam_quat_ecef: [...meta.camQuat] as [number, number, number, number],
    },

    events: [],
  };
}

export interface EpisodeResult {
  frames: FrameRecord[];
  stats: { nFrames: number; droppedMs: number };
}

/** 位姿源单点输出：位姿 + mock 指令 + 真值。 */
export interface PoseMock {
  pose: SensorPose;
  targetEnu: [number, number, number];
  setpoint: { vx: number; vy: number; vz: number; yawRate: number };
  velEnu: [number, number, number];
  posEnu: [number, number, number];
}

export interface SensorRecorderOptions {
  /** 采样频率（Hz）。 */
  hz: number;
  scenarioId: string;
  episodeId: string;
  /** u64 总种子（JSON 序列化时转十进制字符串）。 */
  seed?: bigint;
  /** 位姿源：t（仿真秒，从 0 计）→ 位姿 + 指令/真值 mock。 */
  poseAt: (tSimS: number) => PoseMock;
  /** 附件编码（缺省 rgb=dataURL；depth/seg=inline base64，不写文件）。 */
  encodeUris?: (frame: SensorFrame, stepIndex: number) => { rgbUri: string; depthUri: string; segUri: string };
  /** 可注入定时器（fake timer 单测锚点）；缺省全局 setInterval/clearInterval。 */
  timers?: {
    set: (fn: () => void, ms: number) => unknown;
    clear: (handle: unknown) => void;
  };
  /** 每帧落盘回调（预览 UI 用；不影响录制主流程）。 */
  onFrame?: (record: FrameRecord, frame: SensorFrame) => void;
  /** 最大并发在飞帧数（有界流水线深度；缺省 2，最小 1；设为 1 时等价单帧串行但编码异步）。 */
  maxInFlight?: number;
  /**
   * 时钟模式（P2-15 v2 渲染确定性探针；缺省 'wall' = 历史行为逐位不变）。
   * - 'wall'：tSim = performance.now()/1000 − tStartSim（墙钟差，逐帧 ms 级抖动，
   *   两次独立运行位姿序列不同——v1 探针源 4 主导归因的根源）。
   * - 'grid'：第 i 次采集 tSim = i/hz 精确网格（复用 stepIndex 作网格序号）。
   *   两次独立运行（同 hz、无丢帧/失败帧）产出逐位相同的 tSim 序列 →
   *   poseAt(i/hz) 逐位相同 → 隔离源 4（采集时刻抖动）。
   *   注意：网格序号 = 实际执行采集的次序，丢帧/失败帧也消费网格槽并平移
   *   后续网格点；确定性测量窗口内应保证 droppedMs=0。
   * 90 页经 `__SENSOR_RECORD.start({clockMode})` 透传到 `recorder._opts`；
   * Recorder 在每次位姿快照时刻读 `_opts`（与 hz/maxInFlight 同契约），故
   * start() 现场改 `_opts.clockMode` 即起效，无需重建 Recorder。
   */
  clockMode?: 'wall' | 'grid';
}

/** 默认附件编码：rgb 用 dataURL，depth/seg 内联 base64（优先复用 Worker 预编码缓存）。 */
export function defaultEncodeUris(frame: SensorFrame, _stepIndex: number): {
  rgbUri: string; depthUri: string; segUri: string;
} {
  return {
    rgbUri: frame.rgb,
    depthUri: frame.encodedUris?.depthUri ?? `inline:f32-base64;${f32ToBase64(frame.depth)}`,
    segUri: 'inline:rgba-base64',
  };
}

interface ReadyCommitEntry {
  record: FrameRecord;
  frame: SensorFrame;
  tTick0: number;
  base64FallbackMs: number;
}

/**
 * SensorRecorder —— 按 hz 定时采样（setInterval 驱动，显式调 scene.render()，
 * 不依赖 rAF 回调；后台标签页也能持续出帧）。
 *
 * P1-11 有界流水线：允许最多 `maxInFlight`（缺省 2）帧同时在飞（GPU 阶段串行、
 * Worker 编码并行）；在飞槽满时跳过本次 tick 并累加 1 个周期到 `droppedMs`；
 * 帧按序号严格保序落入 `frames` 并触发 `onFrame`。
 */
export class SensorRecorder {
  private readonly _cam: SensorCam;
  private readonly _opts: SensorRecorderOptions;
  private readonly _timers: NonNullable<SensorRecorderOptions['timers']>;

  private _handle: unknown = null;
  private _maxInFlight: number;
  private _inFlightCount = 0;
  private _tStartSim = 0;
  private _stepIndex = 0;
  private _nextSeq = 0;
  private _nextCommitSeq = 0;
  private readonly _ready = new Map<number, ReadyCommitEntry | null>();
  private readonly _pending = new Set<Promise<void>>();
  private readonly _frames: FrameRecord[] = [];
  private _droppedMs = 0;
  private _recording = false;
  private readonly _timing = new SensorTimingAccumulator();

  constructor(cam: SensorCam, opts: SensorRecorderOptions) {
    this._cam = cam;
    this._opts = opts;
    this._maxInFlight = Math.max(1, Math.floor(opts.maxInFlight ?? 2));
    this._timers = opts.timers ?? {
      set: (fn, ms) => setInterval(fn, ms),
      clear: (h) => clearInterval(h as ReturnType<typeof setInterval>),
    };
  }

  get recording(): boolean { return this._recording; }

  /** 是否存在在飞帧（向后兼容 boolean，90 页跟随 tick 据此互斥让路）。 */
  get inFlight(): boolean { return this._inFlightCount > 0; }

  /** 当前在飞帧数。 */
  get inFlightCount(): number { return this._inFlightCount; }

  /** 有界流水线最大在飞数（可运行时调整，最小 1）。 */
  get maxInFlight(): number { return this._maxInFlight; }
  set maxInFlight(v: number) {
    if (Number.isFinite(v) && v >= 1) this._maxInFlight = Math.floor(v);
  }

  /** 启动采样。间隔 = 1000/hz（setInterval，非 rAF）。 */
  start(): void {
    if (this._recording) return;
    this._recording = true;
    this._frames.length = 0;
    this._droppedMs = 0;
    this._stepIndex = 0;
    this._nextSeq = 0;
    this._nextCommitSeq = 0;
    this._inFlightCount = 0;
    this._ready.clear();
    this._pending.clear();
    this._timing.reset();
    if (this._opts.maxInFlight != null) {
      this._maxInFlight = Math.max(1, Math.floor(this._opts.maxInFlight));
    }
    this._tStartSim = performance.now() / 1000;
    const periodMs = 1000 / this._opts.hz;
    this._handle = this._timers.set(() => { void this._tick(); }, periodMs);
  }

  /** 停止采样并排空全部在飞帧（严格保序落盘），返回 episode 结果。 */
  async stop(): Promise<EpisodeResult> {
    if (this._handle !== null) {
      this._timers.clear(this._handle);
      this._handle = null;
    }
    this._recording = false;
    while (this._pending.size > 0) {
      await Promise.allSettled([...this._pending]);
    }
    this._drainReady();
    return {
      frames: this._frames,
      stats: { nFrames: this._frames.length, droppedMs: this._droppedMs },
    };
  }

  status(): {
    recording: boolean;
    nFrames: number;
    droppedMs: number;
    hz: number;
    inFlight: number;
    queueDepth: number;
    timing: SensorTimingReport;
    /**
     * 'grid' 时钟下「下一帧」的网格时间 stepIndex/hz（P2-18：页面在录制期间把主视角
     * 对齐到采集网格位姿，而不是继续按墙钟巡航——两者位姿不同会让影像四叉树的
     * 选择集在两个视锥间逐帧交错，开录头几帧新瓦片来不及到位）；'wall' 时为 null。
     * additive 字段：既有消费者不受影响。
     */
    tSim: number | null;
  } {
    return {
      recording: this._recording,
      nFrames: this._frames.length,
      droppedMs: this._droppedMs,
      hz: this._opts.hz,
      inFlight: this._inFlightCount,
      queueDepth: this._ready.size,
      timing: this._timing.snapshot(),
      tSim: (this._opts.clockMode ?? 'wall') === 'grid' ? this._stepIndex / this._opts.hz : null,
    };
  }

  /**
   * 采集时刻 tSim（位姿快照回调内调用，任何 await 之前）。'wall'（缺省）原样
   * 返回调用方传入的墙钟差；'grid' 时钟（P2-15 v2 确定性探针）忽略墙钟，
   * tSim = stepIndex/hz 精确网格——两次独立运行（同 hz、无丢帧/失败帧）
   * 产出逐位相同的 tSim 序列，隔离源 4（采集时刻墙钟抖动）。
   * 读 `this._opts.clockMode` 在快照时刻（90 页 start() 改 _opts 即起效）。
   */
  private _snapTSim(wallFallbackS: number): number {
    if ((this._opts.clockMode ?? 'wall') === 'grid') {
      return this._stepIndex / this._opts.hz;
    }
    return wallFallbackS;
  }

  /** 单次采样触发（定时器回调本体；fake-timer 单测可直接调用）。 */
  async _tick(): Promise<void> {
    if (!this._recording) return;
    const periodMs = 1000 / this._opts.hz;
    if (this._inFlightCount >= this._maxInFlight) {
      // 有界流水线满队：跳过本次采样，记 1 个采样周期到 droppedMs
      this._droppedMs += periodMs;
      return;
    }

    this._inFlightCount += 1;
    const seq = this._nextSeq++;
    const tTick0 = performance.now();

    const task = this._runSlot(seq, tTick0);
    this._pending.add(task);
    try {
      await task;
    } finally {
      this._pending.delete(task);
    }
  }

  private async _runSlot(seq: number, tTick0: number): Promise<void> {
    let snappedMock: PoseMock | null = null;
    let snappedTSim = 0;
    let snappedStep = -1;

    try {
      const deferredCam = this._cam as unknown as {
        captureDeferred?: (
          snapPose: () => { pose: SensorPose; tCaptureSim: number },
        ) => Promise<SensorFrame>;
      };

      let frame: SensorFrame;
      if (typeof deferredCam.captureDeferred === 'function') {
        // 位姿与 tSim 快照渲染前同步取（任何 await 之前）。'grid' 时钟：
        // tSim = stepIndex/hz 精确网格（两次独立运行逐位一致，P2-15 v2 探针用）；
        // 'wall'（缺省）保持原墙钟差表达式原位求值——历史行为逐位不变。
        frame = await deferredCam.captureDeferred(() => {
          snappedTSim = this._snapTSim(performance.now() / 1000 - this._tStartSim);
          snappedMock = this._opts.poseAt(snappedTSim);
          snappedStep = this._stepIndex++;
          return { pose: snappedMock.pose, tCaptureSim: snappedTSim };
        });
      } else {
        // 兼容无 captureDeferred 的 mock SensorCam（单测）；grid 时钟同样生效
        snappedTSim = this._snapTSim(tTick0 / 1000 - this._tStartSim);
        snappedMock = this._opts.poseAt(snappedTSim);
        snappedStep = this._stepIndex++;
        frame = await this._cam.capture(snappedMock.pose, snappedTSim);
      }

      const mock = snappedMock!;
      const tB640 = performance.now();
      const uris = this._opts.encodeUris
        ? this._opts.encodeUris(frame, snappedStep)
        : defaultEncodeUris(frame, snappedStep);
      const normalUri = frame.normal
        ? (frame.encodedUris?.normalUri ?? `inline:f32xyz-base64;${f32ToBase64(frame.normal)}`)
        : undefined;
      const rightDepthUri = frame.stereo?.rightDepth
        ? (frame.encodedUris?.rightDepthUri ?? `inline:f32-base64;${f32ToBase64(frame.stereo.rightDepth)}`)
        : undefined;
      const base64FallbackMs = performance.now() - tB640;

      const rec = buildFrameRecord({
        frame,
        scenarioId: this._opts.scenarioId,
        episodeId: this._opts.episodeId,
        stepIndex: snappedStep,
        simTimeS: snappedTSim,
        seed: this._opts.seed ?? 0n,
        rgbUri: uris.rgbUri,
        depthUri: uris.depthUri,
        segUri: uris.segUri,
        normalUri,
        stereo: frame.stereo
          ? {
              baselineM: frame.stereo.baselineM,
              mode: frame.stereo.mode,
              rightRgbUri: frame.stereo.rightRgb,
              rightDepthUri,
            }
          : undefined,
        commandTargetEnu: mock.targetEnu,
        commandSetpoint: mock.setpoint,
        velEnu: mock.velEnu,
        posEnu: mock.posEnu,
      });

      this._ready.set(seq, { record: rec, frame, tTick0, base64FallbackMs });
    } catch (err) {
      // 采集中失败按丢帧计，放入 null 哨兵防止队头阻塞后续序号
      console.warn('[SensorRecorder] capture 失败，本帧丢弃:', err);
      this._ready.set(seq, null);
    } finally {
      // 先归还在飞槽位再排空：即使消费方 onFrame 回调抛异常，槽位也不会泄漏
      //（否则 maxInFlight 被永久占满 → 后续 tick 全部记 droppedMs；旧实现
      // eb92a65 的 catch/finally 每帧自恢复，此处保持同一语义）
      this._inFlightCount -= 1;
      this._drainReady();
    }
  }

  /** 按 seq 序号严格保序提交已完成帧并触发 onFrame。 */
  private _drainReady(): void {
    while (this._ready.has(this._nextCommitSeq)) {
      const entry = this._ready.get(this._nextCommitSeq)!;
      this._ready.delete(this._nextCommitSeq);
      this._nextCommitSeq += 1;
      if (!entry) continue;

      this._frames.push(entry.record);
      const tOnFrame0 = performance.now();
      try {
        this._opts.onFrame?.(entry.record, entry.frame);
      } catch (err) {
        // 消费方回调异常不中断排空与录制：帧已入 _frames，仅记录并继续提交
        // 后续 ready 帧（与旧实现 catch+warn 语义一致，且不产生未处理 rejection）
        console.warn('[SensorRecorder] onFrame 回调异常（帧已保留）:', err);
      }
      const onFrameMs = performance.now() - tOnFrame0;
      const totalMs = performance.now() - entry.tTick0;

      const stageMap: Record<string, number> = {
        ...(entry.frame.timing ?? {}),
        onFrame: onFrameMs,
        total: totalMs,
      };
      if (entry.base64FallbackMs > 0.05 || stageMap.base64 === undefined) {
        stageMap.base64Main = entry.base64FallbackMs;
      }
      this._timing.recordFrame(stageMap);
    }
  }
}
