/**
 * cockpit-session.js —— 148 操作席页（trainingCockpit）的纯逻辑层（无 DOM / 无 WebGPU / 零依赖）。
 *
 * 为什么单独成文件：页面本体的内联脚本没法在 node 里跑；把「会话驱动 + 输入映射 + HUD 模型 + 导出」
 * 这类会悄悄坏掉的东西放这里，tests/examples/trainingCockpitPage.spec.ts 可以抽出源码直接执行
 * （喂假 fetch 的会话就能验指令顺序、authority 门控、HUD 聚合与导出文本），页面内联脚本只留 DOM / 相机 / 图元。
 *
 * 契约（平台仓 docs/任务阶段化与扣分制评分-设计.md §6.7 M3 人工操控通道，cmd v2）：
 *   POST {simUrl}/session/create {scenario_path, seed?, control_hz, seats?}       → {session_id, frame, seats, authority, …}
 *   POST {simUrl}/session/:id/cmd {seat, kind, payload?}                           → {applied, seq, sim_step, sim_t_s, authority}
 *   POST {simUrl}/session/:id/step {seq}                                           → {seq, frame, frames_sub, done, end_reason, manifest?}
 *   POST {simUrl}/session/:id/close                                                → {closed, steps, frames, end_reason, cmd_log_path?, episode_path?}
 *   - 每控制步 substeps（control_hz=20 → 5）个 10ms 物理子步帧 frames_sub；帧事件只在所在子步的那一帧上
 *     （指令在边界 sim_step 生效、事件随 frame.step = sim_step + 1 的那一帧写出；不是一个控制步全在末帧）。
 *   - 机体系是 FLU（vx 前 / vy 左 / vz 上，与 dynamics / mixer 同一右手系），control 四元组都要有限数。
 *   - 只有持权的席位（authority.mode === 'manual' 且 seat === 本页飞手席）才发 control；交还待命 / 自动 / 别的席位持权时不发。
 *   - 事件 ext_cmd {seat, role, kind, payload}：takeover / release / control / resume / ack / action；
 *     control_authority {seat, mode}：切换时另发。control 指令 20 Hz，时间轴里聚合成一行，不逐条刷屏。
 *   - 会话释放：服务端只在 POST /session/:id/close 时 sessions.delete + 落盘 cmd_log / episode——done 后必须 close，
 *     页面卸载（pagehide）时未结束的会话也要兜底 close（服务端写最小占位 manifest）。
 *
 * 健壮性（2027-01-02 审查回修）：
 *   - 串行闸 _serial：一拍（control → step）与权属指令（takeover / release / resume / ack）互斥排队。交还点在拍中途时，
 *     节拍等交还回执落地后再判「还发不发 control」——不再出现「control 按旧 authority 发出 → 409 → 节拍被永久停死」；
 *     交还后的控制权一律以回执里的 authority 为准（command 收到 ack.authority 才改本地视图）。
 *   - 权属类指令在途（authInFlight > 0）或控制权视图待确认（authorityStale）时 isPilotHolding() 为假 → 该拍不发 control。
 *   - step 的 409 带 expected_seq（平台仓 server.ts）→ 按服务端期望重同步 seq 并重发；缺掉的那几步帧记进 frameGapSteps，
 *     本集不完整 → 禁止导出并写明原因（不静默吞错）。
 *   - step 409 没带 expected_seq（服务端已结束 / 会话不存在，而本页没收到 done 回执）→ 判残集 ended + lostResponse。
 *   - 网络层失败（没拿到 HTTP 应答）不计入 rejected（「被拒」只数服务端明确回的 4xx/5xx）。
 *   - 重复的 takeover / release / resume 幂等跳过（不发请求、不写重复 ext_cmd、不撞 409）。
 */

/** 手感参数（集中一处；TODO(M4 手感调参)：偏航力矩修复后按实测响应再调 yaw/加速度手感） */
export const COCKPIT_TUNING = Object.freeze({
  controlHz: 20,          // 步进节拍（与 /session/create 的 control_hz 一致）
  vHorizMps: 3.0,         // 水平平移速度上限（m/s，机体系 FLU；vx = 前/后，vy = 左/右）
  vVertMps: 1.5,          // 垂直速度上限（m/s，vz 上升为正）
  yawRateRadS: 1.0,       // 摇杆 / 按键偏航速率上限（rad/s；sim-kernel 侧 control.yaw_rate 包线 1.5 rad/s）
  stickDeadzone: 0.12,    // 手柄摇杆死区（|axis| 低于此值视为 0，超出后重新线性映射到 0..1）
  stickExpo: 1.0,         // 摇杆响应曲线指数（1 = 线性，>1 中心更细腻）
  requestTimeoutMs: 8000, // 单次 HTTP 请求超时
});

/** 键盘映射：event.code → 输入轴（forward 前+/后−、strafe 左+/右−、up 上+/下−、yaw 逆时针+/顺时针−） */
export const KEY_AXES = Object.freeze({
  KeyW: ['forward', 1], ArrowUp: ['forward', 1],
  KeyS: ['forward', -1], ArrowDown: ['forward', -1],
  KeyA: ['strafe', 1], ArrowLeft: ['strafe', 1],
  KeyD: ['strafe', -1], ArrowRight: ['strafe', -1],
  KeyR: ['up', 1], Space: ['up', 1],
  KeyF: ['up', -1],
  KeyQ: ['yaw', 1],
  KeyE: ['yaw', -1],
});

/** 手柄映射（标准 gamepad 布局）：左摇杆平移、右摇杆偏航/升降；键位 0 接管 / 1 交还 / 2 续飞 / 3 指挥放行 */
export const GAMEPAD_MAP = Object.freeze({
  forwardAxis: 1, forwardSign: -1, // 左摇杆上推（axis=−1）→ 前进
  strafeAxis: 0, strafeSign: -1,   // 左摇杆左推（axis=−1）→ 左移（FLU +vy）
  yawAxis: 2, yawSign: -1,         // 右摇杆左推（axis=−1）→ 逆时针偏航（+yaw_rate）
  upAxis: 3, upSign: -1,           // 右摇杆上推（axis=−1）→ 上升
  buttons: Object.freeze({ takeover: 0, release: 1, resume: 2, ack: 3 }),
});

const EMPTY_AXES = Object.freeze({ forward: 0, strafe: 0, up: 0, yaw: 0 });
const clamp1 = (x) => (Number.isFinite(x) ? Math.max(-1, Math.min(1, x)) : 0);
const r6 = (x) => Math.round(x * 1e6) / 1e6 + 0; // +0：把 −0 收成 0

/** 当前按下的按键集合（event.code）→ 输入轴（多键同轴叠加后限幅 ±1） */
export function axesFromKeys(codes) {
  const out = { ...EMPTY_AXES };
  for (const code of codes) {
    const m = KEY_AXES[code];
    if (m) out[m[0]] += m[1];
  }
  return { forward: clamp1(out.forward), strafe: clamp1(out.strafe), up: clamp1(out.up), yaw: clamp1(out.yaw) };
}

/** 手柄状态 {axes:number[], buttons?:{pressed:boolean}[]} → 输入轴（死区 + expo） */
export function axesFromGamepad(pad, tuning = COCKPIT_TUNING) {
  if (!pad || !Array.isArray(pad.axes)) return { ...EMPTY_AXES };
  const shaped = (axisIdx, sign) => {
    const raw = Number(pad.axes[axisIdx]);
    if (!Number.isFinite(raw)) return 0;
    const v = sign * raw;
    const dz = tuning.stickDeadzone;
    const mag = Math.abs(v);
    if (mag <= dz) return 0;
    const re = (mag - dz) / (1 - dz);
    return Math.sign(v) * Math.pow(re, tuning.stickExpo);
  };
  const m = GAMEPAD_MAP;
  return {
    forward: clamp1(shaped(m.forwardAxis, m.forwardSign)),
    strafe: clamp1(shaped(m.strafeAxis, m.strafeSign)),
    up: clamp1(shaped(m.upAxis, m.upSign)),
    yaw: clamp1(shaped(m.yawAxis, m.yawSign)),
  };
}

/** 合并键盘 / 手柄 / 测试注入三路输入（各轴取绝对值最大者，保持方向优先于叠加） */
export function mergeAxes(...sources) {
  const out = { ...EMPTY_AXES };
  for (const src of sources) {
    if (!src) continue;
    for (const k of ['forward', 'strafe', 'up', 'yaw']) {
      const v = clamp1(Number(src[k]));
      if (Math.abs(v) > Math.abs(out[k])) out[k] = v;
    }
  }
  return out;
}

/** 输入轴 → 机体系速度指令（FLU；四元组全有限数，零 = 悬停） */
export function commandFromAxes(axes, tuning = COCKPIT_TUNING) {
  const a = axes || EMPTY_AXES;
  return {
    vx: r6(clamp1(a.forward) * tuning.vHorizMps),
    vy: r6(clamp1(a.strafe) * tuning.vHorizMps),
    vz: r6(clamp1(a.up) * tuning.vVertMps),
    yaw_rate: r6(clamp1(a.yaw) * tuning.yawRateRadS),
  };
}

/** 四元数归一 [w,x,y,z] */
export function normQuat(q) {
  if (!Array.isArray(q) || q.length !== 4 || !q.every(Number.isFinite)) return [1, 0, 0, 0];
  const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

/** [w,x,y,z] 四元数旋转向量（body→ENU） */
export function quatRotateVec(q, v) {
  const [w, x, y, z] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [
    v[0] + w * tx + (y * tz - z * ty),
    v[1] + w * ty + (z * tx - x * tz),
    v[2] + w * tz + (x * ty - y * tx),
  ];
}

/**
 * 姿态四元数（body→ENU）→ 机头朝向 / 俯仰 / 滚转（弧度；与 137 页 sensorPoseAt 同口径）。
 * headingRad：机头水平投影自正北顺时针（东 = π/2）；pitchRad：机头抬高为正；rollRad：右滚为正的等价反解。
 */
export function attitudeFromQuat(qIn) {
  const q = normQuat(qIn);
  const dir = quatRotateVec(q, [1, 0, 0]);
  const l = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const d = [dir[0] / l, dir[1] / l, dir[2] / l];
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dn = (v) => {
    const m = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / m, v[1] / m, v[2] / m];
  };
  const proj = (v, nn) => [v[0] - nn[0] * dot3(v, nn), v[1] - nn[1] * dot3(v, nn), v[2] - nn[2] * dot3(v, nn)];
  const upDes = dn(proj(quatRotateVec(q, [0, 0, 1]), d));
  const camUp0 = proj([0, 0, 1], d);
  let rollRad = 0;
  if (Math.hypot(camUp0[0], camUp0[1], camUp0[2]) > 1e-6) {
    const c0 = dn(camUp0);
    rollRad = Math.atan2(dot3(d, cross3(c0, upDes)), Math.max(-1, Math.min(1, dot3(c0, upDes))));
  }
  return {
    headingRad: Math.atan2(d[0], d[1]),
    pitchRad: Math.asin(Math.max(-1, Math.min(1, d[2]))),
    rollRad,
  };
}

/** 权限状态 → 中文标签（auto / manual(seat) / 交还待命 / 控制权待确认 / 未开始 / 已结束） */
export function authorityLabel(auth, status, pilotSeat, stale = false) {
  if (status === 'idle') return '未开始';
  if (status === 'ended') return '已结束';
  if (stale) return '控制权待确认（点「接管」重新同步）';
  if (!auth) return '—';
  if (auth.mode === 'manual') return `人工 · 席位 ${auth.seat}` + (auth.seat === pilotSeat ? '（本页飞手）' : '（他席持权）');
  if (auth.awaiting_resume) return '交还待命（原地悬停）';
  return '自动';
}

/** 扣分模式中文（与 91 页同口径） */
export const MODE_LABEL = Object.freeze({ once: '首次即扣', per_occurrence: '按次', per_second: '按秒', manual: '人工' });
/** 阶段状态中文（与 91 页同口径） */
export const PHASE_LABEL = Object.freeze({
  pending: '未进入', not_reached: '未进入', active: '进行中', completed: '完成', timed_out: '超时', failed: '失败', aborted: '中止',
});

const PHASE_STATUS_CLASS = Object.freeze({
  pending: 'pending', not_reached: 'pending', active: 'active', completed: 'completed', timed_out: 'timed_out', failed: 'failed', aborted: 'aborted',
});

/** 权属类指令：改变 / 依赖控制权的 cmd（control 是持续摇杆量，不在此列） */
const AUTHORITY_KINDS = new Set(['takeover', 'release', 'resume', 'ack', 'action']);

function withTimeout(fetchImpl, ms) {
  return (url, init) => {
    if (typeof AbortController !== 'function') return fetchImpl(url, init);
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), ms);
    return fetchImpl(url, { ...init, signal: ac.signal }).finally(() => clearTimeout(timer));
  };
}

/**
 * 操作席会话驱动：会话生命周期 + 指令 + 步进 + 事件摄入 + HUD 快照 + 导出 + 关会话。
 * 不含任何计时器：节拍由页面（或探针）在外部调用 tickOnce / command 驱动。
 */
export class CockpitSession {
  constructor(opts = {}) {
    this.fetchImpl = opts.fetchImpl || ((...a) => globalThis.fetch(...a));
    this.simUrl = String(opts.simUrl || 'http://localhost:8895').replace(/\/+$/, '');
    this.scenarioPath = String(opts.scenarioPath || '');
    this.seed = opts.seed === undefined || opts.seed === null || opts.seed === '' ? undefined : opts.seed;
    this.controlHz = Number(opts.controlHz) > 0 ? Number(opts.controlHz) : COCKPIT_TUNING.controlHz;
    this.tuning = opts.tuning || COCKPIT_TUNING;
    this.pilotSeat = opts.pilotSeat || 'pilot';
    this.commanderSeat = opts.commanderSeat || 'commander';
    this.seats = opts.seats || [
      { id: this.pilotSeat, role: 'pilot' },
      { id: this.commanderSeat, role: 'commander' },
    ];
    this.recordCmdLog = opts.recordCmdLog || undefined;
    this.recordEpisode = opts.recordEpisode || undefined;

    this.status = 'idle'; // idle | ready | ended | error
    this.sessionId = null;
    this.seq = 0;
    this.substeps = 0;
    this.dtCtrlS = 0;
    this.seatsAck = [];
    this.authority = { mode: 'auto', seat: null, awaiting_resume: false };
    this.authorityStale = false;     // 没拿到回执的权属指令 / control 被 409 拒后：本地控制权视图不可信，等带 authority 的回执再同步
    this.authInFlight = 0;           // 在途的权属类指令数（>0 时该拍不发 control）
    this.frames = [];
    this.latest = null;
    this.done = false;
    this.endReason = null;
    this.manifest = null;
    this.lostResponse = false;       // 服务端说会话已结束 / 不存在，而本页没收到 done 回执（残集）
    this.lastError = null;
    this.cmdCount = 0;
    this.rejected = 0;               // 服务端明确拒绝（有 HTTP 状态码）
    this.networkErrors = 0;          // 网络 / 请求层失败（没拿到 HTTP 应答）：不计入「被拒」
    this.recoveries = [];            // 运行期自愈留痕（目前只有 seq_resync）
    this.frameGapSteps = 0;          // 因回执丢失没收到帧的控制步数（>0 → 本集不完整、禁止导出）
    this.closed = false;
    this.closeError = null;
    this._closing = null;
    this._lock = Promise.resolve();
    this.criticalRules = new Set();  // 致命规则 id（来自规则表 / 结束时评分卡 items）
    // HUD 状态
    this.phases = [];        // [{id,status,enteredT,endedT,durationS}]
    this.gates = [];         // [{phase,waypoint,heldT,openedT,waitedS,status}]
    this.deductions = [];    // [{rule,mode,points,t,tStart,tEnd,phase,critical}]
    this.timeline = [];      // ext_cmd（control 聚合）/ control_authority 行
    this._controlRow = null; // 聚合中的 control 行
    this.lastActivePhase = null;
    this.waypointsReached = 0;
    this.eventCounts = Object.create(null);
  }

  _url(p) { return this.simUrl + p; }

  /**
   * 串行闸：step / control / 权属指令 / 一整拍「先 cmd 后 step」互斥排队。
   * 交还点下去时若一拍正在途：这一拍先收尾，交还再发、回执更新 authority；下一拍排在交还之后，按新 authority 决定发不发 control。
   */
  _serial(fn) {
    const run = this._lock.then(fn, fn);
    this._lock = run.then(() => undefined, () => undefined);
    return run;
  }

  async _post(path, body, opts = {}) {
    const f = withTimeout(this.fetchImpl, this.tuning.requestTimeoutMs);
    let res;
    try {
      res = await f(this._url(path), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
        ...(opts.keepalive ? { keepalive: true } : {}),
      });
    } catch (e) {
      throw new Error(`请求 ${path} 失败: ${e && e.message ? e.message : e}`);
    }
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const msg = data && typeof data.error === 'string' ? data.error : `HTTP ${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      err.data = data && typeof data === 'object' ? data : null;   // 409 seq 错位时带 expected_seq（平台仓 server.ts 实际字段）
      throw err;
    }
    if (data === null || typeof data !== 'object') {
      // 2xx 但响应体不是 JSON 对象：不能当成功（否则 session_id / frame 悄悄变 undefined）
      throw new Error(`请求 ${path} 成功但响应不是 JSON 对象（HTTP ${res.status}）`);
    }
    return data;
  }

  /** 建会话：POST /session/create；成功即收到 frame0（t=0） */
  async create() {
    if (!this.scenarioPath) throw new Error('缺少 scenario 路径（URL 参数 scenario）');
    const body = {
      scenario_path: this.scenarioPath,
      control_hz: this.controlHz,
      seats: this.seats,
      ...(this.seed !== undefined ? { seed: this.seed } : {}),
      ...(this.recordCmdLog ? { record_cmd_log: this.recordCmdLog } : {}),
      ...(this.recordEpisode ? { record_episode: this.recordEpisode } : {}),
    };
    let d;
    try {
      d = await this._post('/session/create', body);
    } catch (e) {
      this.status = 'error';
      this.lastError = e.message;
      throw e;
    }
    // 边界校验：应答缺 session_id / 首帧 frame 不能当建会话成功（否则后续请求打到 /session/undefined）
    if (typeof d.session_id !== 'string' || d.session_id.length === 0) {
      this.status = 'error';
      this.lastError = '会话应答缺少 session_id';
      throw new Error(this.lastError);
    }
    if (!d.frame || typeof d.frame !== 'object') {
      this.status = 'error';
      this.lastError = '会话应答缺少首帧 frame';
      throw new Error(this.lastError);
    }
    this.sessionId = d.session_id;
    this.substeps = Number(d.substeps) || 0;
    this.dtCtrlS = Number(d.dt_ctrl_s) || 0;
    this.seatsAck = Array.isArray(d.seats) ? d.seats : this.seats;
    this.authority = d.authority || this.authority;
    this.authorityStale = false;
    this.authInFlight = 0;
    this.seq = 0;
    this.frames = [];
    this.done = false;
    this.endReason = null;
    this.manifest = null;
    this.lostResponse = false;
    this.recoveries = [];
    this.frameGapSteps = 0;
    this.closed = false;
    this.closeError = null;
    this._closing = null;
    this._controlRow = null;
    this.lastActivePhase = null;
    this.status = 'ready';
    if (d.frame) {
      this.frames.push(d.frame);
      this._ingest(d.frame);
    }
    return d;
  }

  /** 当前是否由本页飞手席持权（只有此时才发 control；权属指令在途 / 视图待确认时一律视为不持权） */
  isPilotHolding() {
    if (this.status !== 'ready' || this.authorityStale || this.authInFlight > 0) return false;
    return this.authority.mode === 'manual' && this.authority.seat === this.pilotSeat;
  }

  /** 注入致命规则 id 表（页面读到场景的 rubric 后调用；结束时会再并入评分卡 items 的 critical） */
  setCriticalRules(ids) {
    if (!ids || typeof ids[Symbol.iterator] !== 'function') return;
    for (const id of ids) if (typeof id === 'string' && id.length > 0) this.criticalRules.add(id);
    for (const d of this.deductions) d.critical = this.criticalRules.has(d.rule);
  }

  /** 发指令（cmd v2）。被拒（400/403/409）抛带 status 的 Error；被拒不进日志、不改控制权；网络失败计入 networkErrors */
  command(kind, payload, seat) {
    if (!this.sessionId) return Promise.reject(new Error('会话尚未建立'));
    return this._serial(() => this._command(kind, payload, seat));
  }

  /** 控制权指令的幂等跳过理由（null = 需要发）：已持权再 takeover / 已待命再 release / 无需 resume 直接跳过，不发请求、不写重复 ext_cmd */
  _skipReason(kind) {
    if (kind === 'takeover') {
      if (!this.authorityStale) {
        if (this.isPilotHolding()) return 'already-holding';
        if (this.status !== 'ready') return 'not-ready';
      }
      return null;
    }
    if (kind === 'release') return this.authority.mode === 'auto' && this.authority.awaiting_resume ? 'already-awaiting' : null;
    if (kind === 'resume') return !this.authorityStale && this.authority.mode === 'auto' && !this.authority.awaiting_resume ? 'not-awaiting' : null;
    return null;
  }

  async _command(kind, payload, seat) {
    if (!this.sessionId) throw new Error('会话尚未建立');
    const who = seat || this.pilotSeat;
    const authority = AUTHORITY_KINDS.has(kind);
    if (authority) {
      const skip = this._skipReason(kind);
      if (skip !== null) return { applied: false, skipped: skip, authority: { ...this.authority } };
    }
    const body = { seat: who, kind, ...(payload !== undefined ? { payload } : {}) };
    if (authority) this.authInFlight += 1;
    try {
      const ack = await this._post(`/session/${this.sessionId}/cmd`, body);
      this.cmdCount += 1;
      if (ack && ack.authority) { this.authority = ack.authority; this.authorityStale = false; }
      return ack;
    } catch (e) {
      if (e && e.status) this.rejected += 1; else this.networkErrors += 1;
      if (authority && !(e && e.status)) this.authorityStale = true;   // 权属指令没拿到回执：本地视图不可信，等带 authority 的回执（重新接管）再同步
      if (kind === 'control' && e && e.status === 409) this.authorityStale = true;
      throw e;
    } finally {
      if (authority) this.authInFlight -= 1;
    }
  }

  takeover() { return this.command('takeover', undefined, this.pilotSeat); }
  release() { return this.command('release', undefined, this.pilotSeat); }
  resume(seat) { return this.command('resume', undefined, seat || this.pilotSeat); }
  /** 指挥席放行（单页演示：同一页面替指挥席发 ack；多席位联练属 M5） */
  ack(payload) { return this.command('ack', payload || {}, this.commanderSeat); }

  /** 推进一个控制步：POST /session/:id/step {seq}，收下全部子步帧并按序摄入 */
  stepOnce() {
    if (!this.sessionId) return Promise.reject(new Error('会话尚未建立'));
    return this._serial(() => this._stepOnce());
  }

  async _stepOnce() {
    if (!this.sessionId) throw new Error('会话尚未建立');
    if (this.done) return null;
    let resp;
    try {
      resp = await this._post(`/session/${this.sessionId}/step`, { seq: this.seq });
    } catch (e) {
      const exp = e && e.status === 409 && e.data && Number.isInteger(e.data.expected_seq) ? e.data.expected_seq : null;
      if (exp === null) {
        if (e && (e.status === 409 || e.status === 404)) {
          // 服务端说会话已结束 / 不存在，而本页没收到 done 回执：本集残缺，不能导出（不静默当成正常结束）
          this.status = 'ended';
          this.lostResponse = true;
          this.endReason = 'lost_response';
          this.lastError = `结束回执丢失：${e.message}（本集不完整、无法导出）`;
          return null;
        }
        if (!(e && e.status)) this.networkErrors += 1;   // 网络层失败（没拿到 HTTP 应答）不计入「被拒」
        this.lastError = e.message;
        throw e;
      }
      if (exp === this.seq) { this.lastError = e.message; throw e; }   // 回执给的就是本地 seq：重发也救不了，原样抛
      const from = this.seq;
      this.recoveries.push({ kind: 'seq_resync', from, to: exp, simT: this.latest ? Number(this.latest.sim_t_s) || 0 : 0 });
      const per = this.substeps || 5;
      if (exp > from) this.frameGapSteps += exp - from;                // 那些步的帧确实没收到（回执丢失），留痕
      this.seq = exp;
      this.lastError = `步进序号错位已按服务端回执重同步：seq ${from} → ${exp}${exp > from ? `（缺 ${exp - from} 步 / ${(exp - from) * per} 帧未收到）` : ''}`;
      try {
        resp = await this._post(`/session/${this.sessionId}/step`, { seq: this.seq });
      } catch (e2) {
        if (!(e2 && e2.status)) this.networkErrors += 1;
        this.lastError = e2 && e2.message ? e2.message : String(e2);
        throw e2;
      }
    }
    this.seq += 1;
    const sub = Array.isArray(resp.frames_sub) ? resp.frames_sub : [];
    for (const f of sub) {
      this.frames.push(f);
      this._ingest(f);
    }
    if (resp.frame) this.latest = resp.frame;
    if (resp.done) {
      this.done = true;
      this.endReason = resp.end_reason || null;
      this.manifest = resp.manifest || null;
      this.status = 'ended';
      this._applyScorecard();
      if (this.frameGapSteps > 0) {
        this.lastError = `步进回执丢失：缺 ${this.frameGapSteps} 步（${this.frameGapSteps * (this.substeps || 5)} 帧）未收到，本集不完整、已禁止导出（要完整数据请取仿真服务端 recordEpisode 落盘件）`;
      }
    }
    return resp;
  }

  /** 一个控制节拍（页面 20 Hz 定时器与探针 tick() 共用）：持权时先发 control、再 step；慢了就跳拍由调用方负责 */
  tickOnce(axes) {
    if (this.status !== 'ready' || this.done) return Promise.resolve(null);
    return this._serial(async () => {
      if (this.status !== 'ready' || this.done) return null;
      if (this.isPilotHolding()) {
        try {
          await this._command('control', commandFromAxes(axes || EMPTY_AXES, this.tuning), this.pilotSeat);
        } catch (e) {
          if (!(e && e.status === 409)) throw e;
          // 409：服务端认为本席已不持权（权属已在别处变化）→ _command 已标 authorityStale；本拍不发 control、照常 step，重新「接管」拿回执即恢复
        }
      }
      return this._stepOnce();
    });
  }

  /**
   * 释放会话：POST /session/:id/close（keepalive，页面卸载时也能送达）。服务端据此 sessions.delete 并落盘 cmd_log / episode。
   * 幂等：已关直接返回；并发共用同一在途请求；404（服务端已无此会话）视为已释放；失败记 closeError 并抛出（可重试）。
   */
  close() {
    if (!this.sessionId) return Promise.resolve({ closed: false, reason: 'no-session' });
    if (this.closed) return Promise.resolve({ closed: true, already: true });
    if (this._closing) return this._closing;
    const id = this.sessionId;
    this._closing = (async () => {
      try {
        const d = await this._post(`/session/${id}/close`, {}, { keepalive: true });
        this.closed = true;
        this.closeError = null;
        return d;
      } catch (e) {
        if (e && e.status === 404) { this.closed = true; this.closeError = null; return { closed: true, alreadyReleased: true }; }
        this.closeError = e.message;
        throw e;
      } finally {
        this._closing = null;
      }
    })();
    return this._closing;
  }

  /** 帧摄入：裁决 / 门控 / 扣分 / 指令时间轴 / 航点计数（同一事件只摄入一次——按对象身份去重） */
  _ingest(frame) {
    this.latest = frame;
    const evs = Array.isArray(frame.events) ? frame.events : [];
    // 所属阶段归属：裁决器在同一帧里先结算门控 / 阶段、再结算规则（平台仓 judge.ts judgeFrame ①②③④⑤）。
    // 阶段恰在这一帧闭合（如 p3 在收到指挥 ack 的那帧完成）时 frame.phase 已清零为 null/undefined，而该帧的
    // rule_deducted（按秒计的 M01 正是在违规段闭合帧发出）属于刚闭合的那个阶段——与 judge.ts 的 phaseNow 同口径。
    // 终止帧上 judge.finish() 闭合的违规段只发 rule_deducted、不发任何 phase_* 且 frame.phase 缺省 → 归到「最后活跃阶段」，
    // done 后再以 manifest.scorecard.deductions[].phase 回填（_applyScorecard）。
    let closingPhase = null;
    for (const ev of evs) {
      if (!ev || typeof ev.type !== 'string') continue;
      if (ev.type === 'phase_completed' || ev.type === 'phase_timed_out' || ev.type === 'mission_failed') {
        const pid = ev.payload && typeof ev.payload === 'object' ? ev.payload.phase : null;
        if (typeof pid === 'string') closingPhase = pid;
      }
    }
    const framePhase = typeof frame.phase === 'string' ? frame.phase : null;
    if (framePhase !== null) this.lastActivePhase = framePhase;
    for (const ev of evs) {
      if (!ev || typeof ev.type !== 'string') continue;
      this.eventCounts[ev.type] = (this.eventCounts[ev.type] || 0) + 1;
      const p = ev.payload && typeof ev.payload === 'object' ? ev.payload : {};
      const t = typeof ev.t === 'number' ? ev.t : Number(frame.sim_t_s) || 0;
      switch (ev.type) {
        case 'phase_entered': {
          const id = p.phase;
          if (typeof id === 'string') {
            this.lastActivePhase = id;
            let ph = this.phases.find((x) => x.id === id);
            if (!ph) { ph = { id, status: 'pending', enteredT: null, endedT: null, durationS: null }; this.phases.push(ph); }
            ph.status = 'active'; ph.enteredT = t;
            this.phases.sort((a, b) => (a.enteredT ?? Infinity) - (b.enteredT ?? Infinity));
          }
          break;
        }
        case 'phase_completed': {
          const ph = this.phases.find((x) => x.id === p.phase);
          if (ph) { ph.status = 'completed'; ph.endedT = t; ph.durationS = p.duration_s ?? null; }
          break;
        }
        case 'phase_timed_out': {
          const ph = this.phases.find((x) => x.id === p.phase);
          if (ph) { ph.status = 'timed_out'; ph.endedT = t; ph.durationS = null; }
          break;
        }
        case 'mission_failed': {
          const ph = this.phases.find((x) => x.id === p.phase);
          if (ph) { ph.status = 'failed'; ph.endedT = t; }
          break;
        }
        case 'gate_held':
          this.gates.push({ phase: p.phase ?? null, waypoint: p.waypoint ?? null, heldT: t, openedT: null, waitedS: null, status: 'held' });
          break;
        case 'gate_opened':
        case 'gate_timed_out': {
          for (let i = this.gates.length - 1; i >= 0; i--) {
            const g = this.gates[i];
            if (g.openedT === null && (p.phase === undefined || g.phase === p.phase)) {
              g.openedT = t; g.waitedS = p.waited_s ?? null;
              g.status = ev.type === 'gate_timed_out' ? 'timed_out' : 'opened';
              break;
            }
          }
          break;
        }
        case 'rule_deducted': {
          // 裁决器的 rule_deducted 载荷不带阶段号（见平台仓 judge.ts record()）：frame.phase → 本帧刚闭合的阶段 → 最后活跃阶段
          const rule = String(p.rule ?? '');
          this.deductions.push({
            rule, mode: String(p.mode ?? ''), points: Number(p.points) || 0, t,
            tStart: typeof p.t_start === 'number' ? p.t_start : undefined,
            tEnd: typeof p.t_end === 'number' ? p.t_end : undefined,
            phase: framePhase !== null ? framePhase : (closingPhase !== null ? closingPhase : this.lastActivePhase),
            critical: this.criticalRules.has(rule),
          });
          break;
        }
        case 'waypoint_reached':
          this.waypointsReached += 1;
          break;
        case 'ext_cmd': {
          const kind = String(p.kind ?? '');
          if (kind === 'control') {
            // 20 Hz 持续输入：时间轴聚合成一行，只更新最近一次与计数
            if (!this._controlRow || this._controlRow.seat !== p.seat) {
              this._controlRow = { kind: 'control', seat: p.seat ?? null, role: p.role ?? null, count: 0, lastT: t, payload: p.payload || {} };
              this.timeline.push(this._controlRow);
            }
            this._controlRow.count += 1;
            this._controlRow.lastT = t;
            this._controlRow.payload = p.payload || {};
          } else {
            this._controlRow = null; // 别的指令插进来：之后再来的 control 另起一行（时间轴保持先后顺序）
            this.timeline.push({ kind, seat: p.seat ?? null, role: p.role ?? null, t, payload: p.payload || {} });
          }
          break;
        }
        case 'control_authority':
          this._controlRow = null; // 控制权切换：上一段持权期的 control 行到此封口
          this.timeline.push({ kind: 'control_authority', seat: p.seat ?? null, mode: p.mode ?? null, t });
          break;
        default:
          break;
      }
    }
  }

  /**
   * 结束时以 manifest.scorecard 为准回填：① 致命规则（items[].critical）；② 仍没有阶段归属的扣分（终止帧上 finish() 闭合的
   * 按秒违规段）按规则号 + 扣分 + 时刻对上评分卡 deductions[]，取其 phase。只在缺失时补，不覆盖事件侧已判定的值。
   */
  _applyScorecard() {
    const sc = this.manifest && this.manifest.scorecard;
    if (!sc || typeof sc !== 'object') return;
    if (Array.isArray(sc.items)) {
      for (const it of sc.items) if (it && it.critical === true && typeof it.rule_id === 'string') this.criticalRules.add(it.rule_id);
    }
    if (Array.isArray(sc.deductions)) {
      for (const d of this.deductions) {
        if (d.phase !== null && d.phase !== undefined) continue;
        const m = sc.deductions.find((x) => x && x.rule_id === d.rule && Number(x.points) === d.points && typeof x.phase === 'string'
          && ((typeof x.t_start === 'number' && typeof d.tStart === 'number' && Math.abs(x.t_start - d.tStart) < 0.02) || Math.abs(Number(x.t_s) - d.t) < 0.02));
        if (m) d.phase = m.phase;
      }
    }
    for (const d of this.deductions) d.critical = this.criticalRules.has(d.rule);
  }

  /** HUD 快照（页面渲染与探针断言共用；纯数据） */
  snapshot() {
    const f = this.latest;
    const vel = f && Array.isArray(f.vel_e) ? f.vel_e : [0, 0, 0];
    const pos = f && Array.isArray(f.pos_enu) ? f.pos_enu : [0, 0, 0];
    const att = attitudeFromQuat(f ? f.quat : [1, 0, 0, 0]);
    const sc = this.manifest && this.manifest.scorecard ? this.manifest.scorecard : null;
    let deducted = 0;
    for (const d of this.deductions) deducted = Math.round((deducted + d.points) * 100) / 100;
    return {
      status: this.status,
      sessionId: this.sessionId,
      simT: f ? Number(f.sim_t_s) : 0,
      step: f ? Number(f.step) : 0,
      seq: this.seq,
      pos_enu: Array.isArray(pos) ? pos.slice() : [0, 0, 0],
      alt: Number(pos[2]) || 0,
      speed: Math.hypot(vel[0] || 0, vel[1] || 0, vel[2] || 0),
      headingRad: att.headingRad,
      pitchRad: att.pitchRad,
      rollRad: att.rollRad,
      phase: f && typeof f.phase === 'string' ? f.phase : null,
      phases: this.phases.map((x) => ({ ...x, label: PHASE_LABEL[x.status] || x.status })),
      gates: this.gates.map((g) => ({ ...g })),
      deductions: this.deductions.map((d) => ({ ...d, modeLabel: MODE_LABEL[d.mode] || d.mode })),
      deductedTotal: deducted,
      timeline: this.timeline.map((r) => ({ ...r })),
      authority: { ...this.authority },
      authorityStale: this.authorityStale,
      authorityLabel: authorityLabel(this.authority, this.status, this.pilotSeat, this.authorityStale),
      pilotHolding: this.isPilotHolding(),
      frames: this.frames.length,
      commandsSent: this.cmdCount,
      rejectedCommands: this.rejected,
      networkErrors: this.networkErrors,
      recoveries: this.recoveries.map((r) => ({ ...r })),
      frameGapSteps: this.frameGapSteps,
      exportIntact: this.frameGapSteps === 0,
      lostResponse: this.lostResponse,
      closed: this.closed === true,
      closeError: this.closeError ?? null,
      waypointsReached: this.waypointsReached,
      done: this.done,
      endReason: this.endReason,
      missionStatus: this.manifest ? this.manifest.mission_status ?? null : null,
      scorecard: sc ? { final_points: sc.final_points, total_points: sc.total_points, verdict: sc.verdict, pending_manual: sc.pending_manual } : null,
      error: this.lastError,
    };
  }

  get phaseClass() { return (s) => PHASE_STATUS_CLASS[s] || 'pending'; }

  /**
   * 导出本集（kernel jsonl，与 `cli run --out` / `record_episode` 同构）：逐帧一行 JSON + 末行 manifest。
   * 未结束（manifest 还没到）或收到过丢回执的缺帧（frameGapSteps > 0，本集不完整）时返回 null。
   */
  exportEpisodeText() {
    if (!this.done || !this.manifest || this.frameGapSteps > 0) return null;
    const lines = this.frames.map((f) => JSON.stringify(f));
    lines.push(JSON.stringify(this.manifest));
    return lines.join('\n') + '\n';
  }
}

export { EMPTY_AXES };
