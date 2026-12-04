import type { GeoCameraPose } from './CameraModes';

/** 演示工程包当前 Schema 版本。 */
export const PRESENTATION_SCHEMA_VERSION = 2;

export type PresentationActionType = 'flyTo' | 'setLayer' | 'showCaption' | 'setClock' | 'custom';

export interface PresentationAction {
  id: string;
  type: PresentationActionType;
  /** 相对当前步骤起点的触发时刻（秒）。 */
  atSec: number;
  payload: Record<string, unknown>;
}

export interface PresentationStep {
  id: string;
  title: string;
  /** 本步骤持续时长（秒，必须 > 0）。 */
  durationSec: number;
  camera: GeoCameraPose;
  caption?: string;
  layerVisibility?: Record<string, boolean>;
  actions?: PresentationAction[];
}

export interface PresentationProject {
  version: number;
  title: string;
  createdAt: string;
  steps: PresentationStep[];
}

export interface PresentationTickResult {
  timeSec: number;
  totalDurationSec: number;
  progress01: number;
  activeStepIndex: number;
  activeStep: PresentationStep | null;
  evaluatedCamera: GeoCameraPose | null;
  caption: string;
  layerVisibility: Record<string, boolean>;
  triggeredActions: PresentationAction[];
  playing: boolean;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpAngleDeg(a: number, b: number, t: number): number {
  let diff = ((b - a + 540) % 360) - 180;
  if (diff < -180) diff += 360;
  return (((a + diff * t) % 360) + 360) % 360;
}

function smoothstep01(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

function interpolatePose(a: GeoCameraPose, b: GeoCameraPose, t: number): GeoCameraPose {
  const s = smoothstep01(t);
  return {
    lon: lerp(a.lon, b.lon, s),
    lat: lerp(a.lat, b.lat, s),
    height: lerp(a.height, b.height, s),
    headingDeg: lerpAngleDeg(a.headingDeg, b.headingDeg, s),
    pitchDeg: lerp(a.pitchDeg, b.pitchDeg, s),
    rollDeg: lerp(a.rollDeg, b.rollDeg, s),
  };
}

/**
 * 将 v1 历史演示工程包自动迁移到 v2 Schema，并校验全部必填字段。
 */
export function migratePresentationProject(raw: unknown): PresentationProject {
  if (!raw || typeof raw !== 'object') {
    throw new Error('PresentationEngine: project payload must be a JSON object');
  }
  const obj = raw as Record<string, unknown>;
  const version = typeof obj.version === 'number' ? obj.version : 1;
  const title = typeof obj.title === 'string' && obj.title.trim() ? obj.title.trim() : '未命名演示工程';
  const createdAt = typeof obj.createdAt === 'string' ? obj.createdAt : new Date().toISOString();

  // v1 兼容字段：waypoints / steps
  const rawSteps = Array.isArray(obj.steps)
    ? obj.steps
    : Array.isArray(obj.waypoints)
      ? obj.waypoints
      : null;
  if (!rawSteps) {
    throw new Error('PresentationEngine: missing "steps" array in project');
  }

  const steps: PresentationStep[] = rawSteps.map((item, idx) => {
    if (!item || typeof item !== 'object') {
      throw new Error(`PresentationEngine: step[${idx}] is not an object`);
    }
    const s = item as Record<string, unknown>;
    const camRaw = (s.camera && typeof s.camera === 'object' ? s.camera : s) as Record<string, unknown>;
    const lon = Number(camRaw.lon);
    const lat = Number(camRaw.lat);
    const height = Number(camRaw.height ?? 1000);
    if (!Number.isFinite(lon) || !Number.isFinite(lat) || !Number.isFinite(height)) {
      throw new Error(`PresentationEngine: step[${idx}] has invalid camera coordinates`);
    }
    const durationSec = Number(s.durationSec ?? s.duration ?? 5);
    if (!Number.isFinite(durationSec) || durationSec <= 0) {
      throw new Error(`PresentationEngine: step[${idx}].durationSec must be > 0`);
    }
    const actions: PresentationAction[] = Array.isArray(s.actions)
      ? s.actions
          .filter((a): a is Record<string, unknown> => Boolean(a && typeof a === 'object'))
          .map((a, ai) => ({
            id: typeof a.id === 'string' ? a.id : `act-${idx}-${ai}`,
            type: (typeof a.type === 'string' ? a.type : 'custom') as PresentationActionType,
            atSec: Math.max(0, Number(a.atSec ?? 0) || 0),
            payload: (a.payload && typeof a.payload === 'object' ? a.payload : {}) as Record<string, unknown>,
          }))
      : [];

    return {
      id: typeof s.id === 'string' && s.id ? s.id : `step-${idx + 1}`,
      title: typeof s.title === 'string' && s.title ? s.title : `步骤 ${idx + 1}`,
      durationSec,
      camera: {
        lon,
        lat,
        height,
        headingDeg: Number.isFinite(Number(camRaw.headingDeg)) ? Number(camRaw.headingDeg) : 0,
        pitchDeg: Number.isFinite(Number(camRaw.pitchDeg)) ? Number(camRaw.pitchDeg) : -45,
        rollDeg: Number.isFinite(Number(camRaw.rollDeg)) ? Number(camRaw.rollDeg) : 0,
      },
      caption: typeof s.caption === 'string' ? s.caption : undefined,
      layerVisibility:
        s.layerVisibility && typeof s.layerVisibility === 'object'
          ? { ...(s.layerVisibility as Record<string, boolean>) }
          : undefined,
      actions,
    };
  });

  if (version > PRESENTATION_SCHEMA_VERSION) {
    throw new Error(
      `PresentationEngine: unsupported future schema version ${version} (max supported ${PRESENTATION_SCHEMA_VERSION})`,
    );
  }

  return {
    version: PRESENTATION_SCHEMA_VERSION,
    title,
    createdAt,
    steps,
  };
}

/**
 * PresentationEngine - 对标 Skyline Presentation 的确定性三维演示漫游编排内核。
 * 支持步骤分段、平滑相机插值、Action 一次性触发、时间轴跳转、v1→v2 工程包导入导出。
 */
export class PresentationEngine {
  title: string;
  createdAt: string;
  loop = false;
  playbackRate = 1.0;

  private readonly _steps: PresentationStep[] = [];
  private _currentTime = 0;
  private _playing = false;
  private readonly _firedActionKeys = new Set<string>();

  constructor(title: string = '三维场景演示工程') {
    this.title = title;
    this.createdAt = new Date().toISOString();
  }

  get steps(): readonly PresentationStep[] {
    return this._steps;
  }

  get currentTime(): number {
    return this._currentTime;
  }

  get playing(): boolean {
    return this._playing;
  }

  get totalDurationSec(): number {
    let sum = 0;
    for (const s of this._steps) sum += s.durationSec;
    return sum;
  }

  addStep(step: PresentationStep): void {
    if (!step || !step.id || !Number.isFinite(step.durationSec) || step.durationSec <= 0) {
      throw new Error('PresentationEngine.addStep: step.id and positive durationSec are required');
    }
    this._steps.push({
      ...step,
      camera: { ...step.camera },
      layerVisibility: step.layerVisibility ? { ...step.layerVisibility } : undefined,
      actions: step.actions ? step.actions.map((a) => ({ ...a, payload: { ...a.payload } })) : [],
    });
  }

  removeStep(stepId: string): boolean {
    const idx = this._steps.findIndex((s) => s.id === stepId);
    if (idx === -1) return false;
    this._steps.splice(idx, 1);
    this._currentTime = Math.min(this._currentTime, this.totalDurationSec);
    return true;
  }

  reorderStep(fromIndex: number, toIndex: number): boolean {
    if (
      fromIndex < 0 ||
      fromIndex >= this._steps.length ||
      toIndex < 0 ||
      toIndex >= this._steps.length
    ) {
      return false;
    }
    const [moved] = this._steps.splice(fromIndex, 1);
    this._steps.splice(toIndex, 0, moved);
    return true;
  }

  play(): void {
    if (this._steps.length === 0) return;
    if (this._currentTime >= this.totalDurationSec) {
      this._currentTime = 0;
      this._firedActionKeys.clear();
    }
    this._playing = true;
  }

  pause(): void {
    this._playing = false;
  }

  stop(): void {
    this._playing = false;
    this._currentTime = 0;
    this._firedActionKeys.clear();
  }

  seek(timeSec: number): PresentationTickResult {
    const total = this.totalDurationSec;
    this._currentTime = Number.isFinite(timeSec) ? Math.max(0, Math.min(total, timeSec)) : 0;
    this._firedActionKeys.clear();
    return this._evaluate(false);
  }

  tick(dtSec: number): PresentationTickResult {
    if (!this._playing || !Number.isFinite(dtSec) || dtSec <= 0) {
      return this._evaluate(false);
    }
    const total = this.totalDurationSec;
    if (total <= 0) {
      this._playing = false;
      return this._evaluate(false);
    }

    this._currentTime += dtSec * Math.max(0.1, this.playbackRate);
    if (this._currentTime >= total) {
      if (this.loop) {
        this._currentTime %= total;
        this._firedActionKeys.clear();
      } else {
        this._currentTime = total;
        this._playing = false;
      }
    }
    return this._evaluate(true);
  }

  private _evaluate(fireActions: boolean): PresentationTickResult {
    const total = this.totalDurationSec;
    if (this._steps.length === 0 || total <= 0) {
      return {
        timeSec: 0,
        totalDurationSec: 0,
        progress01: 0,
        activeStepIndex: -1,
        activeStep: null,
        evaluatedCamera: null,
        caption: '',
        layerVisibility: {},
        triggeredActions: [],
        playing: this._playing,
      };
    }

    let accum = 0;
    let activeIdx = this._steps.length - 1;
    let localTime = this._steps[activeIdx].durationSec;

    for (let i = 0; i < this._steps.length; i++) {
      const dur = this._steps[i].durationSec;
      if (this._currentTime <= accum + dur || i === this._steps.length - 1) {
        activeIdx = i;
        localTime = Math.max(0, Math.min(dur, this._currentTime - accum));
        break;
      }
      accum += dur;
    }

    const curr = this._steps[activeIdx];
    const next = activeIdx + 1 < this._steps.length ? this._steps[activeIdx + 1] : curr;
    const localT = curr.durationSec > 0 ? localTime / curr.durationSec : 1;
    const evaluatedCamera = interpolatePose(curr.camera, next.camera, localT);

    const triggeredActions: PresentationAction[] = [];
    if (fireActions && curr.actions) {
      for (const act of curr.actions) {
        const key = `${curr.id}:${act.id}`;
        if (!this._firedActionKeys.has(key) && localTime >= act.atSec) {
          this._firedActionKeys.add(key);
          triggeredActions.push(act);
        }
      }
    }

    return {
      timeSec: this._currentTime,
      totalDurationSec: total,
      progress01: Math.max(0, Math.min(1, this._currentTime / total)),
      activeStepIndex: activeIdx,
      activeStep: curr,
      evaluatedCamera,
      caption: curr.caption ?? curr.title,
      layerVisibility: curr.layerVisibility ? { ...curr.layerVisibility } : {},
      triggeredActions,
      playing: this._playing,
    };
  }

  exportProject(): PresentationProject {
    return {
      version: PRESENTATION_SCHEMA_VERSION,
      title: this.title,
      createdAt: this.createdAt,
      steps: this._steps.map((s) => ({
        ...s,
        camera: { ...s.camera },
        layerVisibility: s.layerVisibility ? { ...s.layerVisibility } : undefined,
        actions: s.actions ? s.actions.map((a) => ({ ...a, payload: { ...a.payload } })) : [],
      })),
    };
  }

  exportProjectJson(): string {
    return JSON.stringify(this.exportProject(), null, 2);
  }

  importProjectJson(json: string): PresentationProject {
    let parsed: unknown;
    try {
      parsed = JSON.parse(json);
    } catch (err) {
      throw new Error(`PresentationEngine.importProjectJson: invalid JSON (${(err as Error).message})`);
    }
    const migrated = migratePresentationProject(parsed);
    this.title = migrated.title;
    this.createdAt = migrated.createdAt;
    this._steps.length = 0;
    for (const s of migrated.steps) this.addStep(s);
    this.stop();
    return migrated;
  }
}
