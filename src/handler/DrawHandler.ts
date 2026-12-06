import { ScreenSpaceEventHandler } from '../core/ScreenSpaceEventHandler';
import type { ScreenSpacePosition } from '../core/ScreenSpaceEventHandler';
import { Viewer } from '../core/Viewer';
import { Entity } from '../dataSource/Entity';
import { Event } from '../dataSource/Event';
import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { Color } from '../math/Color';
import { Measure } from '../analysis/Measure';
import { geodeticHeightMetres } from '../math/GeodeticHeight';
import { Camera } from '../scene/Camera';

/**
 * Supported draw types (semantically aligned with EV-Globe's `EV_DrawHandler`).
 * `freehand`（2026-12-06）：按住左键拖动即画，松开成线。
 */
export type DrawType = 'point' | 'polyline' | 'polygon' | 'rectangle' | 'freehand';

/** Payload raised by {@link DrawHandler.drawEnd}. */
export interface DrawEndEvent {
  /** Vertices of the finished shape (normalised ECEF, no duplicated closing vertex). */
  positions: Cartesian3[];
  /** The final entity that was added to `scene.entities`. */
  entity: Entity;
}

/** Preview stroke: translucent green. */
const PREVIEW_LINE_COLOR = new Color(0, 1, 0, 0.6);
/** Preview fill: translucent green. */
const PREVIEW_FILL_COLOR = new Color(0, 1, 0, 0.2);
/** Finished shapes use the engine default blue (Cesium `CORNFLOWERBLUE`). */
const FINAL_LINE_COLOR = Color.CORNFLOWERBLUE;
const FINAL_FILL_COLOR = new Color(0.392, 0.584, 0.929, 0.6);

const PREVIEW_NAME = 'draw-preview';
const PREVIEW_WIDTH = 2;
/** Two vertices closer than this (normalised units, ~6 mm) count as coincident. */
const COINCIDENT_EPSILON = 1e-9;
/**
 * 自由手绘相邻顶点的最小地面间距（米）：`max(FREEHAND_MIN_SEGMENT_M, 相机大地高 ×
 * FREEHAND_SEGMENT_PER_HEIGHT)`——近景细、远景粗。1 km 高 → 2 m，100 km 高 → 200 m；
 * 顶点数可控（10 km 的笔画在 100 km 高只有 ~50 个顶点）。
 */
const FREEHAND_MIN_SEGMENT_M = 2;
const FREEHAND_SEGMENT_PER_HEIGHT = 0.002;

/**
 * DrawHandler - interactive shape drawing on the globe (T2.5), semantically
 * aligned with EV-Globe's `EV_DrawHandler`.
 *
 * Interaction:
 * - `point`     : LEFT_CLICK picks a ground point → immediately raises `drawEnd`.
 * - `polyline`  : LEFT_CLICK appends vertices; MOUSE_MOVE previews the rubber
 *                 band; RIGHT_CLICK / double-click finishes (>= 2 vertices).
 * - `polygon`   : as polyline but the preview closes the ring and finishing
 *                 requires >= 3 vertices.
 * - `rectangle` : two LEFT_CLICKs (opposite corners) → a 4-corner polygon with
 *                 lat/lon aligned edges.
 * - `freehand`  : LEFT_DOWN starts the stroke, MOUSE_MOVE while the button is
 *                 held appends ground vertices (spaced ≥ the adaptive minimum
 *                 segment), LEFT_UP finishes → `draw-freehand` polyline with
 *                 >= 2 vertices (a click without travel cancels the draft and
 *                 stays in the mode).
 *
 * While drawing, `viewer.drawMode` is set so the Viewer suppresses its
 * orbit/tilt/zoom-drag camera handlers; wheel and pinch zoom stay active.
 *
 * ```typescript
 * const draw = new DrawHandler(viewer);
 * draw.drawEnd.addListener(({ positions, entity }) => console.log(entity.id, positions.length));
 * draw.start('polygon');
 * // ... RIGHT_CLICK finishes; draw.start() again to switch type, draw.stop() exits.
 * ```
 */
export class DrawHandler {
  /** Raised when a draw mode is entered, with the new {@link DrawType}. */
  readonly drawStart: Event<[DrawType]> = new Event();
  /** Raised when a shape is completed and added to `scene.entities`. */
  readonly drawEnd: Event<[DrawEndEvent]> = new Event();

  private readonly _viewer: Viewer;
  /**
   * Dedicated input channel sharing the viewer canvas. `ScreenSpaceEventHandler`
   * keeps one action per event type *per instance*, so this handler coexists
   * with the Viewer's camera handler without clobbering it.
   */
  private readonly _input: ScreenSpaceEventHandler;
  private _type: DrawType | null = null;
  private _lastType: DrawType | null = null;
  /** Committed vertices of the shape currently being drawn (normalised ECEF). */
  private _positions: Cartesian3[] = [];
  /** Transient preview entity (removed on completion / stop). */
  private _preview: Entity | null = null;
  /** First corner of the rectangle being drawn. */
  private _firstCorner: Cartographic | null = null;
  /** `freehand`：左键按住拖动中（LEFT_DOWN 起笔、LEFT_UP 收笔）。 */
  private _stroking = false;
  /**
   * Draft generation, bumped by {@link _resetDraft}. The ground pick in
   * `_onLeftClick` is async, so the click records the generation before
   * awaiting and drops its pick when the draft it belonged to was reset in
   * the meantime. Typical case: the second click of a double-click raises
   * LEFT_CLICK and LEFT_DOUBLE_CLICK back to back — `_finish` completes the
   * line and resets the draft synchronously, and the late pick would
   * otherwise seed the next draft with a stray vertex.
   *
   * Cancelling a draft bumps it as well: when `_finish` finds too few
   * vertices (or {@link stop} is called) while a click's pick is still in
   * flight, that pick is dropped too — a cancel discards everything, the
   * pending vertex included.
   */
  private _draftEpoch = 0;

  constructor(viewer: Viewer) {
    this._viewer = viewer;
    this._input = new ScreenSpaceEventHandler(viewer.canvas);
  }

  /** The draw mode currently active, or `null` when idle. */
  get activeType(): DrawType | null {
    return this._type;
  }

  /**
   * Enter a draw mode. Calling while active first stops the current draft.
   * The handler stays in the mode after each finished shape so consecutive
   * shapes can be drawn without re-calling {@link start}.
   */
  start(type: DrawType): void {
    this.stop();
    this._type = type;
    this._lastType = type;
    this._resetDraft();
    this._viewer.drawMode = true;

    this._input.setInputAction((pos) => { void this._onLeftClick(pos); }, 'LEFT_CLICK');
    this._input.setInputAction((pos) => { void this._onLeftDown(pos); }, 'LEFT_DOWN');
    this._input.setInputAction((pos) => { this._onLeftUp(pos); }, 'LEFT_UP');
    this._input.setInputAction((pos) => this._onMouseMove(pos), 'MOUSE_MOVE');
    // RIGHT_CLICK / double-click：成线或取消草稿；freehand 拖动中触发则同时收笔
    //（其后仍按着左键移动不再出点，直到下一次 LEFT_DOWN）。
    this._input.setInputAction(() => { this._stroking = false; this._finish(); }, 'RIGHT_CLICK');
    this._input.setInputAction(() => { this._stroking = false; this._finish(); }, 'LEFT_DOUBLE_CLICK');

    this.drawStart.raiseEvent(type);
  }

  /** Exit the draw mode and discard the in-progress draft. */
  stop(): void {
    if (this._type === null) return;
    this._input.removeInputAction('LEFT_CLICK');
    this._input.removeInputAction('LEFT_DOWN');
    this._input.removeInputAction('LEFT_UP');
    this._input.removeInputAction('MOUSE_MOVE');
    this._input.removeInputAction('RIGHT_CLICK');
    this._input.removeInputAction('LEFT_DOUBLE_CLICK');
    this._stroking = false;
    this._removePreview();
    this._resetDraft();
    this._viewer.drawMode = false;
    this._type = null;
  }

  /** Alias of {@link stop} (EV_DrawHandler naming). */
  deactivate(): void {
    this.stop();
  }

  /** Re-enter the most recently used draw mode (no-op if never started). */
  activate(): void {
    if (this._lastType !== null) this.start(this._lastType);
  }

  /** Stop drawing and release the DOM listeners of the dedicated input channel. */
  destroy(): void {
    this.stop();
    this._input.destroy();
  }

  // ── Input actions ─────────────────────────────────────────────────────────

  private async _onLeftClick(pos: ScreenSpacePosition): Promise<void> {
    const type = this._type;
    if (type === null) return;
    // freehand 的顶点来自 LEFT_DOWN / MOUSE_MOVE / LEFT_UP，点击不落点
    if (type === 'freehand') return;

    const epoch = this._draftEpoch;
    const picked = await this._pickSurface(pos);
    // The pick is async: the mode may have been stopped or switched meanwhile,
    // or the draft this click belonged to may have been completed / cancelled.
    if (picked === null || this._type !== type || this._draftEpoch !== epoch) return;

    if (type === 'point') {
      this._complete([picked], this._createPointEntity(picked));
      return;
    }

    if (type === 'rectangle') {
      if (this._firstCorner === null) {
        this._firstCorner = this._toCartographic(picked);
        this._positions = [picked];
      } else {
        const positions = this._rectanglePositions(this._firstCorner, this._toCartographic(picked));
        this._complete(positions, this._createPolygonEntity(positions));
      }
      return;
    }

    // polyline / polygon: accumulate vertices
    this._positions.push(picked);
  }

  private _onMouseMove(pos: ScreenSpacePosition): void {
    const type = this._type;
    if (type === null) return;

    // Synchronous ray/ellipsoid intersection keeps preview cheap (no GPU
    // readback per move). Clicks still use the exact GPU pick result.
    const cursor = this._rayGlobe(pos);
    if (cursor === null) return;

    if (type === 'freehand') {
      // 拖动中：离上一个顶点够远才追加（同步求交，无 GPU 回读），预览线跟着长
      if (this._stroking) this._appendFreehandVertex(cursor);
      return;
    }

    if (type === 'polyline') {
      if (this._positions.length === 0) return;
      const preview = this._ensurePreview();
      preview.polyline = {
        positions: [...this._positions, cursor],
        width: PREVIEW_WIDTH,
        color: PREVIEW_LINE_COLOR,
      };
      return;
    }

    if (type === 'polygon') {
      if (this._positions.length === 0) return;
      const ring = [...this._positions, cursor];
      this._updateFillPreview(ring);
      return;
    }

    if (type === 'rectangle' && this._firstCorner !== null) {
      this._updateFillPreview(
        this._rectanglePositions(this._firstCorner, this._toCartographic(cursor)),
      );
    }
  }

  /** RIGHT_CLICK / double-click: finish polyline / polygon (or cancel if too few vertices). */
  private _finish(): void {
    const type = this._type;
    if (type !== 'polyline' && type !== 'polygon' && type !== 'freehand') return;

    const positions = this._dedupeTrailing(this._positions);
    const required = type === 'polygon' ? 3 : 2;
    if (positions.length < required) {
      // Not enough vertices: cancel the draft, stay in the mode.
      this._removePreview();
      this._resetDraft();
      return;
    }

    const entity = type === 'polygon'
      ? this._createPolygonEntity(positions)
      : this._createPolylineEntity(positions, type === 'freehand' ? 'draw-freehand' : 'draw-polyline');
    this._complete(positions, entity);
  }

  // ── Freehand（按住左键拖动成线）────────────────────────────────────────────

  /** LEFT_DOWN：起笔。首个顶点走精确 GPU 拾取（异步）；期间松手 / 停止 / 切模式则丢弃。 */
  private async _onLeftDown(pos: ScreenSpacePosition): Promise<void> {
    if (this._type !== 'freehand') return;
    const epoch = this._draftEpoch;
    this._stroking = true;
    const picked = await this._pickSurface(pos);
    if (picked === null || this._type !== 'freehand' || !this._stroking || this._draftEpoch !== epoch) return;
    this._positions.push(picked);
    this._updateFreehandPreview();
  }

  /** LEFT_UP：收笔——松手处的地面点（够远才收）追加后立即成线。 */
  private _onLeftUp(pos: ScreenSpacePosition): void {
    if (this._type !== 'freehand') return;
    this._stroking = false;
    const cursor = this._rayGlobe(pos);
    if (cursor !== null && this._positions.length > 0) this._appendFreehandVertex(cursor);
    this._finish();
  }

  /** 追加一个拖动顶点：离上一个顶点不足最小间距则忽略（原地抖动不出点）。 */
  private _appendFreehandVertex(cursor: Cartesian3): void {
    const last = this._positions[this._positions.length - 1];
    if (last !== undefined && Cartesian3.distance(cursor, last) < this._freehandMinSegment()) return;
    this._positions.push(cursor);
    this._updateFreehandPreview();
  }

  private _updateFreehandPreview(): void {
    if (this._positions.length === 0) return;
    const preview = this._ensurePreview();
    preview.polyline = { positions: [...this._positions], width: PREVIEW_WIDTH, color: PREVIEW_LINE_COLOR };
  }

  /**
   * 最小顶点间距（归一化单位）：`max(2 m, 相机大地高 × 0.002)`。相机高度取不到
   * （非有限）时按 2 m。
   */
  private _freehandMinSegment(): number {
    const p = this._viewer.camera.position;
    const heightM = geodeticHeightMetres(p.x, p.y, p.z);
    const metres = Math.max(FREEHAND_MIN_SEGMENT_M, (Number.isFinite(heightM) ? Math.abs(heightM) : 0) * FREEHAND_SEGMENT_PER_HEIGHT);
    return metres / Measure.EARTH_SCALE;
  }

  // ── Completion ────────────────────────────────────────────────────────────

  private _complete(positions: Cartesian3[], entity: Entity): void {
    this._viewer.scene.entities.add(entity);
    this._removePreview();
    this._resetDraft();
    this.drawEnd.raiseEvent({ positions, entity });
  }

  private _resetDraft(): void {
    this._positions = [];
    this._firstCorner = null;
    this._draftEpoch++;
  }

  private _removePreview(): void {
    if (this._preview !== null) {
      this._viewer.scene.entities.remove(this._preview);
      this._preview = null;
    }
  }

  private _ensurePreview(): Entity {
    if (this._preview === null) {
      this._preview = new Entity({ name: PREVIEW_NAME });
      this._viewer.scene.entities.add(this._preview);
    }
    return this._preview;
  }

  /** Polygon-style preview: translucent green fill plus closed green outline. */
  private _updateFillPreview(ring: Cartesian3[]): void {
    const preview = this._ensurePreview();
    preview.polygon = { hierarchy: { positions: ring }, color: PREVIEW_FILL_COLOR };
    preview.polyline = {
      positions: [...ring, ring[0]],
      width: PREVIEW_WIDTH,
      color: PREVIEW_LINE_COLOR,
    };
  }

  // ── Entity factories ──────────────────────────────────────────────────────

  private _createPointEntity(position: Cartesian3): Entity {
    return new Entity({
      name: 'draw-point',
      position,
      point: { color: FINAL_LINE_COLOR, pixelSize: 10 },
    });
  }

  private _createPolylineEntity(positions: Cartesian3[], name: string = 'draw-polyline'): Entity {
    return new Entity({
      name,
      polyline: { positions, width: PREVIEW_WIDTH, color: FINAL_LINE_COLOR },
    });
  }

  private _createPolygonEntity(positions: Cartesian3[]): Entity {
    return new Entity({
      name: 'draw-polygon',
      polygon: { hierarchy: { positions }, color: FINAL_FILL_COLOR },
      polyline: { positions: [...positions, positions[0]], width: PREVIEW_WIDTH, color: FINAL_LINE_COLOR },
    });
  }

  // ── Picking helpers ───────────────────────────────────────────────────────

  /**
   * Ground position under `pos`: GPU pick (`scene.pick`) first, falling back to
   * a camera-ray / ellipsoid intersection when nothing is hit. Both paths end
   * in {@link _terrainClamp} (terrain surface while terrain is attached, the
   * h = 0 ellipsoid otherwise) — same semantics whichever path answered.
   */
  private async _pickSurface(pos: ScreenSpacePosition): Promise<Cartesian3 | null> {
    // Handler reports CSS pixels; scene.pick converts them to texels.
    try {
      const result = await this._viewer.scene.pick(pos.x, pos.y);
      if (result !== null && result.worldPosition !== null) {
        // 与回退分支同语义：命中点一律贴地表。PickPass 已把影像壳命中点归一到
        // h=0，这里再过 _terrainClamp 是为了挂地形时贴到地形面；对已在地表的点
        // 幂等（舍入级），所以无地形时结果不变。
        return this._terrainClamp(result.worldPosition.clone());
      }
    } catch (err) {
      console.error('[DrawHandler] scene.pick failed:', err);
    }
    return this._rayGlobe(pos);
  }

  /** Synchronous camera-ray / unit-ellipsoid intersection ({@link Measure.rayEllipsoid}). */
  private _rayGlobe(pos: ScreenSpacePosition): Cartesian3 | null {
    const camera = this._viewer.camera;
    const canvas = this._viewer.canvas;
    // 像素中心口径（与 GPU 拾取分支同语义）：PickPass.pick 按 Math.round 把落点
    // 归到所在纹素并读其中心，整数坐标 x 对应的连续坐标是 x + 0.5。这里若直接拿
    // pos 换算 NDC，两条分支就差半像素——近景只有几毫米，1500 km 机位约 1.5 km。
    // DPR = 1 时逐像素一致；DPR ≠ 1 时残差是一个拾取纹素的分数，远小于半像素。
    const ndcX = ((Math.round(pos.x) + 0.5) / Math.max(1, canvas.clientWidth)) * 2 - 1;
    const ndcY = 1 - ((Math.round(pos.y) + 0.5) / Math.max(1, canvas.clientHeight)) * 2;

    // 半视场角按 Cesium 规则（fov 作用于宽高较大边）走集中推导点——与 Camera.pickRayDirection 同源
    const { x: tanHalfFovX, y: tanHalfFovY } = Camera.tanHalfFovXY(
      camera.frustum.fov, camera.frustum.aspectRatio);
    const direction = new Cartesian3(
      camera.direction.x + ndcX * tanHalfFovX * camera.right.x + ndcY * tanHalfFovY * camera.up.x,
      camera.direction.y + ndcX * tanHalfFovX * camera.right.y + ndcY * tanHalfFovY * camera.up.y,
      camera.direction.z + ndcX * tanHalfFovX * camera.right.z + ndcY * tanHalfFovY * camera.up.z,
    );
    const hit = Measure.rayEllipsoid(camera.position, direction);
    if (hit === null) return null;
    // Match the GPU pick path: snap the fallback hit onto the terrain.
    return this._terrainClamp(hit);
  }

  /**
   * Snap a picked point onto the ground: onto the terrain surface via
   * `globe.terrainLayer` while terrain is attached, otherwise onto the
   * mathematical ellipsoid surface (h = 0 — `Measure.clampToTerrain`'s no-data
   * fallback). Idempotent up to rounding for a point that already sits on
   * that surface, so ellipsoid hits pass through unchanged.
   *
   * The h = 0 branch matters because the GPU pick can report a point on the
   * radially sunk imagery shell (~300 m below the ellipsoid while terrain is
   * attached) or on other picked geometry; drawing always wants ground.
   */
  private _terrainClamp(position: Cartesian3): Cartesian3 {
    const terrain = this._viewer.globe.terrainLayer;
    const sampleHeight = terrain
      ? (lon: number, lat: number) => terrain.sampleHeight(lon, lat)
      : () => 0;
    return Measure.clampToTerrain(position, sampleHeight);
  }

  // ── Geometry helpers ──────────────────────────────────────────────────────

  /** Normalised ECEF (Earth radius = 1) → Cartographic (radians). */
  private _toCartographic(position: Cartesian3): Cartographic {
    const s = Measure.EARTH_SCALE;
    return Cartographic.fromCartesian(new Cartesian3(position.x * s, position.y * s, position.z * s));
  }

  /**
   * Lat/lon aligned 4 corners (CCW from south-west) of the rectangle c1–c2.
   * The rectangle always takes the short way round: when the corners sit on
   * either side of the antimeridian (e.g. 179°E and 179°W) their min/max
   * interval spans ~360°, so the corner nearer +180° becomes the west edge and
   * the east edge is unwrapped past 180° (179° → 181°).
   */
  private _rectanglePositions(c1: Cartographic, c2: Cartographic): Cartesian3[] {
    const lonA = Math.min(c1.longitude, c2.longitude);
    const lonB = Math.max(c1.longitude, c2.longitude);
    const straddlesAntimeridian = lonB - lonA > Math.PI;
    const lonMin = straddlesAntimeridian ? lonB : lonA;
    const lonMax = straddlesAntimeridian ? lonA + 2 * Math.PI : lonB;
    const latMin = Math.min(c1.latitude, c2.latitude);
    const latMax = Math.max(c1.latitude, c2.latitude);
    const corner = (lon: number, lat: number): Cartesian3 => {
      // Cartesian3.fromRadians 返回米制；clampToEllipsoid 的入参约定是归一化 ECEF
      // （赤道半径 = 1），先除以赤道半径。clampToEllipsoid 现在走精确大地反算，
      // 对尺度敏感：米制点会被当成离地数万公里的点，角点纬度随之偏移。
      const metres = Cartesian3.fromRadians(lon, lat);
      const s = 1 / Measure.EARTH_SCALE;
      return this._terrainClamp(
        Measure.clampToEllipsoid(new Cartesian3(metres.x * s, metres.y * s, metres.z * s)),
      );
    };
    return [
      corner(lonMin, latMin),
      corner(lonMax, latMin),
      corner(lonMax, latMax),
      corner(lonMin, latMax),
    ];
  }

  /** Remove a trailing vertex coincident with its predecessor (double-click finish). */
  private _dedupeTrailing(positions: Cartesian3[]): Cartesian3[] {
    const out = positions.slice();
    while (
      out.length >= 2
      && Cartesian3.distance(out[out.length - 1], out[out.length - 2]) < COINCIDENT_EPSILON
    ) {
      out.pop();
    }
    return out;
  }
}

export default DrawHandler;
