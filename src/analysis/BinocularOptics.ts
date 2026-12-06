/**
 * BinocularOptics — 双筒望远镜光学（纯函数、确定性、无 GPU / DOM 依赖）。
 *
 * ## 量与公式
 * - **角放大率** M = tan(θ₀/2) / tan(θ/2)：θ₀ = 裸眼（相机基准）视场角，θ = 放大后视场角。
 *   所以 {@link zoomFov} 返回 θ = 2·atan(tan(θ₀/2)/M)。小角度下 θ ≈ θ₀/M（「视场与倍率反比」
 *   的小角近似，{@link linearFovDeg} 给出这个近似值供对照）；60° 基准 8× 时线性近似 7.5°，
 *   精确值 8.259°——按精确值设相机，画面中心的放大倍率才是恰好 8×。
 * - **出瞳直径** d = D / M（D = 物镜口径 mm）；**相对亮度** = d²；**黄昏系数** = √(D·M)。
 * - **1000 m 处视场**（米）= 2·L·tan(θ/2)（L 为距离）。
 * - **圆形视场**：相机竖向视场 θ_v 内、直径占视口短边 f 的圆，圆内角直径 = 2·atan(f·tan(θ_v/2))。
 *
 * ## 角度单位
 * 本模块所有角度**一律为度**（光学规格书的习惯）；设置引擎相机时由页面换算成弧度。
 *
 * ## 可复算的基准量（供独立手算 / spec）
 * - 基准 36°、8×：tan(18°) = 0.324920 → tan(θ/2) = 0.0406150 → θ = **4.6501°**；
 *   1000 m 处视场 = 2000·0.0406150 = **81.230 m**；42 mm 物镜出瞳 = 42/8 = **5.25 mm**。
 * - 基准 60°、8×：2·atan(tan30°/8) = **8.2589°**（线性近似 7.5°，差 10 %）。
 *
 * @example
 * ```ts
 * camera.frustum.fov = toRad(fovFromVerticalFov(zoomFov(8), aspect));   // 8×
 * maskEl.style.background = vignetteMaskCss(0.92);                        // 圆形遮罩
 * ```
 */

/** 缺省基准视场（度，未放大时的竖向视场角）。 */
export const BASE_FOV_DEG = 36;
/** 缺省圆形视场直径占视口短边的比例。 */
export const APERTURE_FRACTION = 0.92;
/** 页面倍率范围。 */
export const MIN_MAGNIFICATION = 4;
export const MAX_MAGNIFICATION = 20;

function assertMagnification(magnification: number): void {
  if (!Number.isFinite(magnification) || !(magnification > 0)) {
    throw new RangeError('BinocularOptics: 倍率必须是正的有限数');
  }
}

function assertFovDeg(fovDeg: number, name = '视场角'): void {
  if (!Number.isFinite(fovDeg) || !(fovDeg > 0) || !(fovDeg < 180)) {
    throw new RangeError(`BinocularOptics: ${name}必须落在 (0, 180) 度`);
  }
}

/**
 * 放大后的视场角（度）：θ = 2·atan(tan(θ₀/2)/M)——画面中心的角放大率恰好为 M。
 * @param magnification 倍率 M（> 0）
 * @param baseFovDeg 基准视场角 θ₀（度），缺省 {@link BASE_FOV_DEG}
 */
export function zoomFov(magnification: number, baseFovDeg: number = BASE_FOV_DEG): number {
  assertMagnification(magnification);
  assertFovDeg(baseFovDeg, '基准视场角');
  const tanHalf = Math.tan((baseFovDeg * Math.PI) / 360) / magnification;
  return (2 * Math.atan(tanHalf) * 180) / Math.PI;
}

/** 小角线性近似 θ₀/M（度）——仅作对照，不是相机该设的值。 */
export function linearFovDeg(magnification: number, baseFovDeg: number = BASE_FOV_DEG): number {
  assertMagnification(magnification);
  assertFovDeg(baseFovDeg, '基准视场角');
  return baseFovDeg / magnification;
}

/** {@link zoomFov} 的逆：由视场角反推倍率 M = tan(θ₀/2)/tan(θ/2)。 */
export function magnificationForFov(fovDeg: number, baseFovDeg: number = BASE_FOV_DEG): number {
  assertFovDeg(fovDeg);
  assertFovDeg(baseFovDeg, '基准视场角');
  return Math.tan((baseFovDeg * Math.PI) / 360) / Math.tan((fovDeg * Math.PI) / 360);
}

/** 出瞳直径（mm）= 物镜口径 D / 倍率 M。 */
export function exitPupilDiameterMm(objectiveMm: number, magnification: number): number {
  if (!Number.isFinite(objectiveMm) || !(objectiveMm > 0)) {
    throw new RangeError('BinocularOptics: 物镜口径必须是正的有限数');
  }
  assertMagnification(magnification);
  return objectiveMm / magnification;
}
/** {@link exitPupilDiameterMm} 的短别名（任务书命名）。 */
export const exitPupil = exitPupilDiameterMm;

/** 相对亮度 = 出瞳直径²（mm²）。 */
export function relativeBrightness(exitPupilMm: number): number {
  if (!Number.isFinite(exitPupilMm) || exitPupilMm < 0) {
    throw new RangeError('BinocularOptics: 出瞳直径必须是非负有限数');
  }
  return exitPupilMm * exitPupilMm;
}

/** 黄昏系数 = √(D·M)。 */
export function twilightFactor(objectiveMm: number, magnification: number): number {
  exitPupilDiameterMm(objectiveMm, magnification);   // 复用入参校验（口径 > 0、倍率 > 0）
  return Math.sqrt(objectiveMm * magnification);
}

/**
 * 距离 L 处的视场宽度（米）= 2·L·tan(θ/2)（双筒镜规格「1000 m 处视场 xxx m」）。
 * @param distanceM 观测距离（米，≥ 0）
 * @param fovDeg 视场角（度）
 */
export function fieldOfViewM(distanceM: number, fovDeg: number): number {
  if (!Number.isFinite(distanceM) || distanceM < 0) {
    throw new RangeError('BinocularOptics: 距离必须是非负有限数');
  }
  assertFovDeg(fovDeg);
  return 2 * distanceM * Math.tan((fovDeg * Math.PI) / 360);
}

/** {@link fieldOfViewM} 的逆：要看到 `fieldM` 宽需要多远。 */
export function distanceForFieldM(fieldM: number, fovDeg: number): number {
  if (!Number.isFinite(fieldM) || !(fieldM > 0)) {
    throw new RangeError('BinocularOptics: 视场宽度必须是正的有限数');
  }
  assertFovDeg(fovDeg);
  return fieldM / (2 * Math.tan((fovDeg * Math.PI) / 360));
}

/**
 * 圆形视场内的角直径（度）：直径占视口短边 `fraction` 的圆，装在竖向视场 `fovDeg` 里。
 * fraction = 1 时等于 `fovDeg`；始终 < fovDeg。
 */
export function apertureFovDeg(fovDeg: number, fraction: number = APERTURE_FRACTION): number {
  assertFovDeg(fovDeg);
  if (!Number.isFinite(fraction) || !(fraction > 0) || fraction > 1) {
    throw new RangeError('BinocularOptics: 圆形视场比例必须落在 (0, 1]');
  }
  return (2 * Math.atan(fraction * Math.tan((fovDeg * Math.PI) / 360)) * 180) / Math.PI;
}

/**
 * 圆形遮罩的 CSS `background` 值：视口中央一个直径 = `fraction` × 视口短边的透明圆，圆外纯黑，
 * 1.5 px 软边抗锯齿。用 `vmin`（视口短边的 1 %）表达，所以遮罩元素必须是 `position: fixed;
 * inset: 0` 的全视口层且 `pointer-events: none`。比例自动钳到 [0.05, 1]。
 * @param fraction 圆直径 / 视口短边，缺省 {@link APERTURE_FRACTION}
 */
export function vignetteMaskCss(fraction: number = APERTURE_FRACTION): string {
  if (!Number.isFinite(fraction)) throw new RangeError('BinocularOptics: 圆形视场比例必须是有限数');
  const f = Math.max(0.05, Math.min(1, fraction));
  const radiusVmin = Number((f * 50).toFixed(4));
  return (
    `radial-gradient(circle ${radiusVmin}vmin at 50% 50%, ` +
    'rgba(0,0,0,0) calc(100% - 1.5px), #000 100%)'
  );
}
