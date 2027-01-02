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
 *   - M5 多席位联练（加入页：CockpitSession.attachLive）—— 契约同平台仓 §6.7 M5 / server.ts liveManualSessionRoute：
 *     GET {simUrl}/session/:id/live?seat=<席位>（SSE）`hello` → 从 frame0 起全量回放（迟到加入 / 掉线重连都以回放为准
 *     整体重建、不叠加）→ `frame`（与驱动方 /step 收到的帧逐字节相同）→ `done`（核对帧数）→ `closed`（驱动方 /close 后服务端断流）。
 *     回放的 d.frames 帧里权属事件早于 hello 的控制权快照，不拿它改本地视图；回放结束后的实时帧才按事件推进。
 *     加入页不建会话、不步进、不关会话；只有指挥席的加入页能发 resume / ack，其余席位只读。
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
 *
 * 手感调参（2027-01-02，主人边飞边调；同日按主人试飞拍板把缺省值定为 B 档）：TUNING_SPEC 一张表管「页面控件 / 归一化 / URL 紧凑串 tuning=」，
 *   CockpitSession.setTuning 运行期改、下一拍 control 即生效。缺省值（COCKPIT_TUNING）= vHoriz 5 / vVert 2.5 / yaw 1.2 / dz 0.08 / expo 1.5 /
 *   τ 0.16 / circle，等价于 tuning=vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.16,diag=circle。diagClamp='square' 与 smoothTauS=0
 *   仍可经面板 / URL 选到（两者同时时下发的 control 与引入调参前逐位相同）。斜飞限圆 circle / 一阶指令平滑 τ 只改下发给内核的 control payload；
 *   步进节拍与请求超时不属于手感、运行期改不了。
 */

/** 手感参数（集中一处；缺省值 2027-01-02 主人试飞后拍板：vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.16,diag=circle） */
export const COCKPIT_TUNING = Object.freeze({
  controlHz: 20,          // 步进节拍（与 /session/create 的 control_hz 一致）
  vHorizMps: 5.0,         // 水平平移速度上限（m/s，机体系 FLU；vx = 前/后，vy = 左/右）
  vVertMps: 2.5,          // 垂直速度上限（m/s，vz 上升为正）
  yawRateRadS: 1.2,       // 摇杆 / 按键偏航速率上限（rad/s；sim-kernel 侧 control.yaw_rate 包线 1.5 rad/s）
  stickDeadzone: 0.08,    // 手柄摇杆死区（|axis| 低于此值视为 0，超出后重新线性映射到 0..1）
  stickExpo: 1.5,         // 摇杆响应曲线指数（1 = 线性，>1 中心更细腻）
  requestTimeoutMs: 8000, // 单次 HTTP 请求超时
  // ↓ 手感调参的两个缺省值（2027-01-02 主人拍板：circle 限圆 + τ 0.16 一阶平滑）；square / 0 仍可经面板 / URL 选到
  diagClamp: 'circle',    // 斜飞限圆：circle = 水平合速度超上限时 vx / vy 同比例缩到上限；square = 两轴各自到上限（方形）
  smoothTauS: 0.16,       // 页面侧一阶指令平滑时间常数（秒）；0 = 直通（不平滑）
});

/**
 * 手感调参参数表（2027-01-02）：页面建控件、逻辑层归一化、URL 紧凑串（tuning=）三处共用同一张表。
 *   数值项：min / max / step / def（def 即 COCKPIT_TUNING 的缺省值）；diagClamp 是枚举（values）；wide 只是排版提示（面板里占整行）。
 *   顺序 = 面板顺序 = tuningToParam 的输出顺序。上限按服务端包线取（control 每轴 ≤ 10 m/s、yaw_rate ≤ 1.5 rad/s）。
 *   controlHz / requestTimeoutMs 不是手感项：normalizeTuning 一律保持 base 的值，运行期改不了节拍与请求超时。
 */
export const TUNING_SPEC = Object.freeze([
  Object.freeze({ key: 'vHorizMps', alias: 'vHoriz', label: '最大水平速度', unit: 'm/s', min: 0.5, max: 10, step: 0.1, def: COCKPIT_TUNING.vHorizMps }),
  Object.freeze({ key: 'vVertMps', alias: 'vVert', label: '最大垂直速度', unit: 'm/s', min: 0.2, max: 5, step: 0.1, def: COCKPIT_TUNING.vVertMps }),
  Object.freeze({ key: 'yawRateRadS', alias: 'yaw', label: '转向速率', unit: 'rad/s', min: 0.2, max: 1.5, step: 0.05, def: COCKPIT_TUNING.yawRateRadS }),
  Object.freeze({ key: 'stickDeadzone', alias: 'dz', label: '摇杆死区', unit: '', min: 0, max: 0.4, step: 0.01, def: COCKPIT_TUNING.stickDeadzone }),
  Object.freeze({ key: 'stickExpo', alias: 'expo', label: '摇杆曲线指数', unit: '', min: 0.5, max: 3, step: 0.05, def: COCKPIT_TUNING.stickExpo }),
  Object.freeze({ key: 'smoothTauS', alias: 'tau', label: '指令平滑 τ', unit: 's', min: 0, max: 0.4, step: 0.02, def: COCKPIT_TUNING.smoothTauS, wide: true }),   // wide：面板里占整行（纯排版提示）
  Object.freeze({ key: 'diagClamp', alias: 'diag', label: '斜飞限圆', unit: '', values: Object.freeze(['square', 'circle']), def: COCKPIT_TUNING.diagClamp }),
]);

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

/**
 * 输入轴 → 机体系速度指令（FLU；四元组全有限数，零 = 悬停）。
 * diagClamp='square'（缺省）：两轴各自乘上限——输出与引入调参前逐位相同。
 * diagClamp='circle'：斜飞时水平合速度超过 vHorizMps 就把 vx / vy 同比例缩小到 hypot = vHorizMps（方向不变）；
 *   只有一轴非零、或合速度没超上限时与 square 逐位相同。
 */
export function commandFromAxes(axes, tuning = COCKPIT_TUNING) {
  const a = axes || EMPTY_AXES;
  let vx = clamp1(a.forward) * tuning.vHorizMps;
  let vy = clamp1(a.strafe) * tuning.vHorizMps;
  if (tuning.diagClamp === 'circle') {
    const h = Math.hypot(vx, vy);
    if (h > tuning.vHorizMps) { const k = tuning.vHorizMps / h; vx *= k; vy *= k; }
  }
  return {
    vx: r6(vx),
    vy: r6(vy),
    vz: r6(clamp1(a.up) * tuning.vVertMps),
    yaw_rate: r6(clamp1(a.yaw) * tuning.yawRateRadS),
  };
}

// ───────────────────────── 手感调参：归一化 / URL 紧凑串 / 一阶指令平滑 / 手柄自检读数 ─────────────────────────
const toNum = (v) => (typeof v === 'number' ? v : (typeof v === 'string' && v.trim().length > 0 ? Number(v) : NaN));
const stepDecimals = (step) => { const s = String(step); const i = s.indexOf('.'); return i < 0 ? 0 : s.length - i - 1; };
/** clamp 到范围、对齐到步长格点（min + k×step），再按步长的小数位取整（不留 0.30000000000000004 这类尾数：滑杆显示值 = 实际生效值） */
function tuneNumber(spec, v) {
  if (!Number.isFinite(v)) return spec.def;
  const c = Math.max(spec.min, Math.min(spec.max, v));
  const q = Number((spec.min + Math.round((c - spec.min) / spec.step) * spec.step).toFixed(stepDecimals(spec.step)));
  return Math.max(spec.min, Math.min(spec.max, q));
}

/**
 * 归一化手感：按 TUNING_SPEC 逐项——数值按步长取整并 clamp 到范围；非有限数 / 非法值回退 base（给了 base 就是 base 的当前值，不是缺省值）；
 * diagClamp 只认 square / circle。controlHz / requestTimeoutMs 不是手感项：一律保持 base 的值。
 * 返回新的普通对象（不改入参；base 缺省 = COCKPIT_TUNING）。
 */
export function normalizeTuning(src, base = COCKPIT_TUNING) {
  const s = src && typeof src === 'object' ? src : {};
  const b = base && typeof base === 'object' ? base : COCKPIT_TUNING;
  const out = {};
  for (const p of TUNING_SPEC) {
    const bv = b[p.key];
    const raw = s[p.key];
    if (p.values) {
      const fallback = p.values.includes(bv) ? bv : p.def;
      out[p.key] = raw === undefined ? fallback : (p.values.includes(raw) ? raw : fallback);
      continue;
    }
    const fallback = Number.isFinite(bv) ? tuneNumber(p, bv) : p.def;
    const n = toNum(raw);
    out[p.key] = raw === undefined || !Number.isFinite(n) ? fallback : tuneNumber(p, n);
  }
  const hz = Number(b.controlHz), tmo = Number(b.requestTimeoutMs);
  out.controlHz = Number.isFinite(hz) && hz > 0 ? hz : COCKPIT_TUNING.controlHz;
  out.requestTimeoutMs = Number.isFinite(tmo) && tmo > 0 ? tmo : COCKPIT_TUNING.requestTimeoutMs;
  return out;
}

/**
 * URL 紧凑串 → 手感：`vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.2,diag=circle`（别名与全名都认；逗号分隔，项两侧空白无所谓）。
 * 返回 { tuning, applied, ignored }：tuning 是归一化后的手感（base 里没被写到的项沿用）；applied 是生效的键（规范键名，不重复）；
 * ignored 是被丢弃的原样片段——未知键、非数字、空值、枚举外的值、想改 controlHz / requestTimeoutMs 的项。越界的数值 clamp 后照常生效。
 * 空串 / 非字符串 = 缺省。非法项不会让整串失效：一条写错的链接不能让页面起不来。
 */
export function parseTuning(param, base = COCKPIT_TUNING) {
  const out = { tuning: normalizeTuning({}, base), applied: [], ignored: [] };
  if (typeof param !== 'string') return out;
  for (const raw of param.split(',')) {
    const tok = raw.trim();
    if (tok.length === 0) continue;
    const i = tok.indexOf('=');
    const name = i < 0 ? '' : tok.slice(0, i).trim();
    const val = i < 0 ? '' : tok.slice(i + 1).trim();
    const p = TUNING_SPEC.find((x) => x.key === name || x.alias === name);
    if (!p || val.length === 0) { out.ignored.push(tok); continue; }
    if (p.values) {
      if (!p.values.includes(val)) { out.ignored.push(tok); continue; }
      out.tuning[p.key] = val;
    } else {
      const n = toNum(val);
      if (!Number.isFinite(n)) { out.ignored.push(tok); continue; }
      out.tuning[p.key] = tuneNumber(p, n);
    }
    if (!out.applied.includes(p.key)) out.applied.push(p.key);
  }
  return out;
}

/** 手感 → URL 紧凑串：只写与缺省不同的项（别名、按 TUNING_SPEC 顺序）；全是缺省 = 空串。parseTuning(tuningToParam(x)).tuning 深等于归一化后的 x */
export function tuningToParam(tuning) {
  const t = normalizeTuning(tuning);
  return TUNING_SPEC.filter((p) => t[p.key] !== p.def).map((p) => `${p.alias}=${t[p.key]}`).join(',');
}

const COMMAND_CHANNELS = Object.freeze(['vx', 'vy', 'vz', 'yaw_rate']);
const ZERO_COMMAND = Object.freeze({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 });   // 平滑的起点：悬停指令（刚接管 / 重建会话）
/**
 * 页面侧一阶指令平滑（手感项 smoothTauS，秒）：每通道 out = r6(prev + (target − prev) × (1 − e^(−dtS / tauS)))。
 *   tauS ≤ 0 / 非法、prev 为空、dtS 非法 → 原样返回 target（同一个对象：τ=0 时下发的 payload 与没有平滑时逐位相同）。
   tickOnce 里 prev 一律传上一拍的下发值（刚接管 / 重建会话时传 ZERO_COMMAND = 从零起步，所以首拍 = target × α）。
 *   取整到 1e-6 后若还停在 prev 上（离 target 只差一格、这一拍的增量不足半个格点），就朝 target 挪一格：
 *   保证有限拍内精确贴齐 target，不会卡在 0.999999 / 0.000002 这样的残量上。输出夹在 prev 与 target 之间（不超调）；不改入参。
 */
export function shapeCommand(prev, target, dtS, tauS) {
  if (!(tauS > 0) || !Number.isFinite(tauS) || !prev || typeof prev !== 'object') return target;
  if (!(dtS > 0) || !Number.isFinite(dtS) || !target || typeof target !== 'object') return target;
  const a = 1 - Math.exp(-dtS / tauS);
  const out = {};
  for (const ch of COMMAND_CHANNELS) {
    const p = Number.isFinite(prev[ch]) ? prev[ch] : 0;
    const t = Number.isFinite(target[ch]) ? target[ch] : 0;
    let v = r6(p + (t - p) * a);
    if (v === p && t !== p) v = r6(p + Math.sign(t - p) * 1e-6);
    out[ch] = v;
  }
  return out;
}

/**
 * 手柄自检读数（纯函数；tuning 用页面当前生效的手感）：第一个已连接手柄的原始轴、死区 / 曲线后的输入轴、即时指令 command
 * （commandFromAxes），以及 shaped = 按 smoothTauS 从悬停起步、保持这个杆量时下一拍的平滑下发值（τ=0 时即 command）。
 * 未连接 / 没有 axes：connected=false，其余 null。
 */
export function gamepadReadout(pad, tuning = COCKPIT_TUNING) {
  const OFF = { connected: false, id: null, mapping: null, rawAxes: null, mapped: null, command: null, shaped: null };
  if (!pad || pad.connected === false || !Array.isArray(pad.axes)) return { ...OFF };
  const m = GAMEPAD_MAP;
  const raw = (i) => { const v = Number(pad.axes[i]); return Number.isFinite(v) ? v : null; };
  const mapped = axesFromGamepad(pad, tuning);
  const command = commandFromAxes(mapped, tuning);
  const hz = Number(tuning && tuning.controlHz);
  return {
    connected: true,
    id: typeof pad.id === 'string' ? pad.id : '',
    mapping: typeof pad.mapping === 'string' ? pad.mapping : '',
    rawAxes: { lx: raw(m.strafeAxis), ly: raw(m.forwardAxis), rx: raw(m.yawAxis), ry: raw(m.upAxis) },
    mapped,
    command,
    shaped: shapeCommand({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 }, command, 1 / (hz > 0 ? hz : COCKPIT_TUNING.controlHz), tuning.smoothTauS),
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

// ═══════════════════════ M5 多席位联练：加入页（只订阅实时流）与驾驶页的联练邀请 ═══════════════════════
/** 席位角色的中文名（联练面板 / 邀请链接文案） */
export const ROLE_LABEL = Object.freeze({ pilot: '飞手', commander: '指挥', examiner: '考官', observer: '观察' });
/**
 * 联练加入页（GET /session/:id/live?seat=… 的订阅方）能发的指令，按本页席位角色：只有指挥席能 resume / ack。
 * 飞手席的操控在驾驶页（建会话 + 步进的那一页），加入页一律只读；考官 / 观察席无指令（服务端同样 403）。
 */
export const LIVE_KINDS_BY_ROLE = Object.freeze({ commander: Object.freeze(['resume', 'ack']) });
const SEAT_ROLES = new Set(['pilot', 'commander', 'examiner', 'observer']);

/** 席位 id 规则——与平台仓 cmdlog.ts 的 SEAT_ID_RE 同一条正则：1–32 位、字母 / 数字开头、仅字母数字 _ . : - */
const SEAT_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,31}$/;
/**
 * 驾驶页声明的席位表：缺省（base，pilot + commander）+ URL `seats=` 追加的席位。
 * 追加写法：逗号分隔，每项 `id` 或 `id:role`（按最后一个冒号切，id 里可以带冒号：`cmd:x:observer`）；
 * 省略 role 时 id 本身得是四种角色名之一（`examiner,observer`）。
 * id 必须过 SEAT_ID_RE、role 必须是四种角色之一，否则忽略——服务端 /session/create 对非法席位直接 400，
 * 一个写错的参数不能让整页「会话建立失败」。已有声明的 id 不重复。返回新数组，不改 base。
 */
export function parseSeatList(param, base) {
  const out = (Array.isArray(base) ? base : []).map((s) => ({ id: s.id, role: s.role }));
  if (typeof param !== 'string' || param.trim().length === 0) return out;
  for (const raw of param.split(',')) {
    const tok = raw.trim();
    if (tok.length === 0) continue;
    const i = tok.lastIndexOf(':');
    const id = (i < 0 ? tok : tok.slice(0, i)).trim();
    const role = (i < 0 ? tok : tok.slice(i + 1)).trim();
    if (!SEAT_ID_RE.test(id) || !SEAT_ROLES.has(role) || out.some((s) => s.id === id)) continue;
    out.push({ id, role });
  }
  return out;
}

/**
 * 联练加入链接（驾驶页给其它席位用）：`?join=<会话>&seat=<席位>&simUrl=…[&scenario=…][&spec=…][&cam=…]`。
 * spec 只在不是 data: URL 且不超长时才带（探针用 data: 喂场景 JSON，几 KB 的 base64 拼进链接没法点）。
 */
export function joinLink({ origin, pathname, sessionId, seat, simUrl, scenario, spec, cam } = {}) {
  const q = new URLSearchParams();
  q.set('join', String(sessionId));
  q.set('seat', String(seat));
  q.set('simUrl', String(simUrl || ''));
  if (scenario) q.set('scenario', String(scenario));
  const sp = typeof spec === 'string' ? spec : '';
  if (sp.length > 0 && !/^data:/i.test(sp) && sp.length <= 2000) q.set('spec', sp);
  if (cam === 'onboard' || cam === 'chase') q.set('cam', cam);
  return `${origin || ''}${pathname || '/examples/148_trainingCockpit.html'}?${q.toString()}`;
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
/** 实时流回放帧的摄入选项：这类帧里的权属事件早于 hello 的控制权快照，不拿它推进本地控制权视图 */
const REPLAY_FRAME = Object.freeze({ replay: true });
/** 其中真正会改控制权的指令（平台仓 cmdlog.ts applyAuthority 只对这三类动手）：没拿到回执才把本地视图标成「待确认」；
 *  ack / action 不改控制权，网络失败只记 networkErrors（否则加入页会显示「控制权待确认（点「接管」重新同步）」而接管按钮已隐藏） */
const CONTROL_CHANGING_KINDS = new Set(['takeover', 'release', 'resume']);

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
    // 手感：构造时给的 tuning 也过一遍 normalizeTuning（base = 构造时给的那份 —— 测试可传更短的 requestTimeoutMs；运行期 setTuning 改不了它）
    this.tuning = normalizeTuning(opts.tuning, opts.tuning || COCKPIT_TUNING);
    this._shapedCmd = null;          // 一阶平滑的上一拍下发值（只在持权时存在；τ=0 时 = 上一拍 target；不持权 / 重建会话即清空）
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

    // ── M5 多席位联练（加入页）──
    // mode='driver'：本页建会话并步进（飞手驾驶页，M4 行为逐位不变）；mode='live'：attachLive 后作为某一席位
    // 订阅 GET /session/:id/live?seat=… 的 SSE 实时流（不建会话、不步进、不关会话）。
    this.mode = 'driver';
    this.eventSourceImpl = opts.eventSourceImpl !== undefined ? opts.eventSourceImpl : (typeof EventSource === 'function' ? EventSource : null);
    this.onLiveEvent = typeof opts.onLiveEvent === 'function' ? opts.onLiveEvent : null;
    this.liveSeat = null;             // 加入页的本页席位 id（来自 URL seat=）
    this.liveRole = null;             // 该席位在席位表里的角色（hello 给出；指挥席可 resume / ack，其余只读）
    this.liveState = null;            // null（驾驶页）| connecting | live | done | closed | error
    this.liveError = null;
    this.liveReconnecting = false;    // EventSource 自动重连中（CONNECTING：等下一条 hello 全量重建）
    this.expectedSeqAtHello = null;   // 最近一次 hello 报的已完成控制步数
    this.hellos = 0;                  // 收到 hello 的次数（>1 = 掉线重连后的全量重建）
    this.closedByServer = false;
    this.liveHelloFrames = null;      // hello 报的回放帧数（null = 旧服务端没给 / 非 live）
    this._liveReplayLeft = null;      // 回放还剩几帧没收到（>0 = 期间不拿权属事件改本地控制权视图）
    this._es = null;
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
    if (this.mode === 'live') throw new Error('联练加入页不建会话（join= 指定已有会话；要开新任务请用驾驶页）');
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
    this._shapedCmd = null;          // 重建会话：平滑状态清空，下次接管从零起步
    this.lastActivePhase = null;
    this.status = 'ready';
    if (d.frame) {
      this.frames.push(d.frame);
      this._ingest(d.frame);
    }
    return d;
  }

  /** 当前是否由本页飞手席持权（只有此时才发 control；权属指令在途 / 视图待确认时一律视为不持权；联练加入页恒为假） */
  isPilotHolding() {
    if (this.mode === 'live') return false;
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
    if (this.mode === 'live') {
      // 联练加入页：只有指挥席能发 resume / ack，席位一律用本页 seat；其余席位页只读（本地就拒，不发请求）
      if (!(LIVE_KINDS_BY_ROLE[this.liveRole] || []).includes(kind)) {
        const err = new Error(`联练加入页只读：本页席位 ${this.liveSeat}（${ROLE_LABEL[this.liveRole] || this.liveRole || '角色未知'}）不能发 ${kind}（加入页仅指挥席可 resume / ack；飞行操控在驾驶页）`);
        err.status = 403;
        return Promise.reject(err);
      }
      if (this.status !== 'ready' || this.done) return Promise.reject(new Error('会话不在进行中，指令不收'));
      return this._serial(() => this._command(kind, payload, this.liveSeat));
    }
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
      if (kind === 'release') this._shapedCmd = null;   // 交还回执落地即清平滑状态：下次接管从零起步（不接着交还前的量）
      return ack;
    } catch (e) {
      if (e && e.status) this.rejected += 1; else this.networkErrors += 1;
      if (CONTROL_CHANGING_KINDS.has(kind) && !(e && e.status)) this.authorityStale = true;   // 权属指令没拿到回执：本地视图不可信，等带 authority 的回执（重新接管）再同步
      if (kind === 'control' && e && e.status === 409) { this.authorityStale = true; this._shapedCmd = null; }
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

  /**
   * 运行期改手感（2027-01-02）：partial 只写要改的项，其余保持当前值；归一化规则同 normalizeTuning（步长取整 / clamp / 非法回退当前值；
   * controlHz 与 requestTimeoutMs 改不了）。下一拍 tickOnce 的 control 就用新值。返回归一化后的全量副本。
   * 联练加入页（live）不发 control：不应用任何手感，setTuning 无效、getTuning 恒为缺省值。
   */
  setTuning(partial) {
    if (this.mode !== 'live') this.tuning = normalizeTuning(partial, this.tuning);
    return this.getTuning();
  }

  /** 当前生效的手感副本（改它不影响会话）；live 模式恒为缺省值 */
  getTuning() { return this.mode === 'live' ? normalizeTuning({}) : { ...this.tuning }; }

  /** 推进一个控制步：POST /session/:id/step {seq}，收下全部子步帧并按序摄入 */
  stepOnce() {
    if (!this.sessionId) return Promise.reject(new Error('会话尚未建立'));
    if (this.mode === 'live') return Promise.reject(new Error('联练加入页不步进：仿真由驱动方（飞手驾驶页）按墙钟推进，本页只订阅实时流'));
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
    if (this.mode === 'live') return Promise.resolve(null);   // 联练加入页不步进
    if (this.status !== 'ready' || this.done) return Promise.resolve(null);
    return this._serial(async () => {
      if (this.status !== 'ready' || this.done) return null;
      if (this.isPilotHolding()) {
        try {
          // 手感调参：先按当前手感把输入轴换成目标指令，再按 smoothTauS 做一阶平滑（τ=0 时 shapeCommand 原样返回 target → 逐位不变）
          const target = commandFromAxes(axes || EMPTY_AXES, this.tuning);
          const shaped = shapeCommand(this._shapedCmd || ZERO_COMMAND, target, this.dtCtrlS || 0.05, this.tuning.smoothTauS);
          this._shapedCmd = shaped;
          await this._command('control', shaped, this.pilotSeat);
        } catch (e) {
          if (!(e && e.status === 409)) throw e;
          // 409：服务端认为本席已不持权（权属已在别处变化）→ _command 已标 authorityStale / 清平滑状态；本拍不发 control、照常 step，重新「接管」拿回执即恢复
        }
      } else {
        this._shapedCmd = null;   // 不持权（自动 / 交还待命 / 别的席位持权 / 权属在途）：清平滑状态，下次接管从零起步
      }
      return this._stepOnce();
    });
  }

  // ───────────────────────── M5 多席位联练：加入已有会话（订阅 SSE 实时流）─────────────────────────
  /**
   * 以 `seat` 席位加入已有会话：连 GET {simUrl}/session/:id/live?seat=<seat>（EventSource）。
   * 服务端事件（平台仓 server.ts liveManualSessionRoute）：
   *   hello → 整体重建本页状态（迟到加入 / 掉线重连都是「hello + 从 frame0 起全量回放」，以回放为准、不叠加）
   *   frame → 摄入一帧（与驱动方 /step 收到的帧逐字节相同）；step 不连续记 frameGapSteps（本集不完整、禁导出）
   *   done  → ended + manifest + 评分卡回填（critical / 终止帧扣分阶段）
   *   closed→ 服务端已释放会话：closedByServer、主动关掉 EventSource（不让它重连去撞 404）
   *   error → readyState=CONNECTING 是浏览器自动重连中（等新 hello 重建）；CLOSED 是终态失败（会话不存在 / 已释放）
   * 返回实时流 URL。参数缺失 / 没有 EventSource / EventSource 构造抛错：抛出可读错误且不改模式与快照（首次加入失败仍是 driver）。
   */
  attachLive({ sessionId, seat } = {}) {
    if (typeof sessionId !== 'string' || sessionId.length === 0) throw new Error('联练加入缺少会话 ID（URL 参数 join=）');
    if (typeof seat !== 'string' || seat.length === 0) throw new Error('联练加入缺少席位 id（URL 参数 seat=）');
    const ES = this.eventSourceImpl;
    if (typeof ES !== 'function') throw new Error('当前环境没有 EventSource，无法加入联练实时流');
    const url = `${this.simUrl}/session/${encodeURIComponent(sessionId)}/live?seat=${encodeURIComponent(seat)}`;
    this.detachLive();   // 重复加入：先断掉上一条连接（旧连接的回调随之作废）
    let es;
    try {
      es = new ES(url);   // 先构造：构造抛错时下面的模式 / 快照都还没动
    } catch (e) {
      const msg = `实时流创建失败：${e && e.message ? e.message : e}`;
      if (this.mode === 'live') { this.liveState = 'error'; this.liveError = msg; this._notifyLive('error'); }
      throw new Error(msg);
    }
    this.mode = 'live';
    this.sessionId = sessionId;
    this.liveSeat = seat;
    this.liveRole = null;
    this.liveState = 'connecting';
    this.liveError = null;
    this.liveReconnecting = false;
    this.expectedSeqAtHello = null;
    this.liveHelloFrames = null;
    this.hellos = 0;
    this.closedByServer = false;
    this._liveReplayLeft = null;
    this._shapedCmd = null;   // 加入页不发 control：顺手清掉平滑状态
    this.status = 'idle';
    this.frames = [];
    this.latest = null;
    this.done = false;
    this.endReason = null;
    this.manifest = null;
    this._es = es;
    const parse = (ev) => {
      try { return JSON.parse(ev && typeof ev.data === 'string' ? ev.data : 'null'); } catch (e) { return null; }
    };
    const on = (type, fn) => {
      if (typeof es.addEventListener === 'function') es.addEventListener(type, fn);
      else es[`on${type}`] = fn;
    };
    // 连接身份守卫：只认「当前这条」EventSource——被 detachLive / 重新加入 / closed 换掉之后，旧连接上迟到的事件一律忽略
    const cur = (fn) => (ev) => { if (this._es === es) fn(ev); };
    on('hello', cur((ev) => { const d = parse(ev); if (d && typeof d === 'object') this._onLiveHello(d); }));
    on('frame', cur((ev) => { const d = parse(ev); if (d && typeof d === 'object') this._onLiveFrame(d); }));
    on('done', cur((ev) => { const d = parse(ev); if (d && typeof d === 'object') this._onLiveDone(d); }));
    on('closed', cur((ev) => { const d = parse(ev); this._onLiveClosed(d && typeof d === 'object' ? d : {}); }));
    on('error', cur(() => this._onLiveError(es)));
    this._notifyLive('connecting');
    return url;
  }

  /** 断开实时流订阅（页面卸载 / 重新加入前）；不碰服务端会话 */
  detachLive() {
    const es = this._es;
    this._es = null;
    this.liveReconnecting = false;
    if (es) { try { es.close(); } catch (e) { /* 已关闭 */ } }
  }

  _notifyLive(kind) {
    if (this.onLiveEvent === null) return;
    this.onLiveEvent(kind, this);
  }

  /** 实时流进度 → 已完成控制步数（frame0 + 每步 substeps 帧） */
  _liveSteps() {
    const per = this.substeps > 0 ? this.substeps : 5;
    return this.frames.length > 0 ? Math.max(0, Math.floor((this.frames.length - 1) / per)) : 0;
  }

  _onLiveHello(d) {
    if (this.liveState === 'error' || this.liveState === 'closed') return;
    if (d.session_id !== this.sessionId) {
      this.liveState = 'error';
      this.liveError = `实时流 hello 的会话不符（期望 ${this.sessionId}，收到 ${String(d.session_id)}）`;
      this.detachLive();
      this._notifyLive('error');
      return;
    }
    this.seatsAck = Array.isArray(d.seats) ? d.seats : [];
    this.substeps = Number(d.substeps) || 0;
    this.dtCtrlS = Number(d.dt_ctrl_s) || 0;
    if (Number(d.control_hz) > 0) this.controlHz = Number(d.control_hz);
    this.liveRole = typeof d.role === 'string' ? d.role : null;
    this.authority = d.authority && typeof d.authority === 'object' ? { ...d.authority } : { mode: 'auto', seat: null, awaiting_resume: false };
    this.authorityStale = false;
    this.expectedSeqAtHello = Number.isInteger(d.expected_seq) ? d.expected_seq : null;
    // 回放阶段：hello 之后服务端把已有的 d.frames 帧从头回放一遍（迟到加入 / 重连）。这些旧帧里的权属事件都早于
    // hello 的控制权快照——回放期间不拿它们改本地视图（否则飞手刚交还、release 事件还没写进帧时，一帧更早的
    // takeover 会把「交还待命」冲成「人工」，指挥席的「续飞」就点不了）；回放结束后的第一条实时帧起才按事件推进。
    // d.frames 不是整数（旧服务端）时无从区分，退回全部按事件推进。
    this.liveHelloFrames = Number.isInteger(d.frames) && d.frames >= 0 ? d.frames : null;
    this._liveReplayLeft = this.liveHelloFrames;
    this.hellos += 1;
    // 整体重建（重连 / 迟到都会再来一次 hello + 全量回放）：清掉上一次累积的帧与 HUD 聚合
    this.frames = [];
    this.latest = null;
    this.done = false;
    this.endReason = null;
    this.manifest = null;
    this.lostResponse = false;
    this.lastError = null;
    this.frameGapSteps = 0;
    this.recoveries = [];
    this.phases = [];
    this.gates = [];
    this.deductions = [];
    this.timeline = [];
    this._controlRow = null;
    this.lastActivePhase = null;
    this.waypointsReached = 0;
    this.eventCounts = Object.create(null);
    this.closedByServer = false;
    this.liveError = null;
    this.liveReconnecting = false;
    this.status = 'ready';
    this.liveState = 'live';
    this._notifyLive('hello');
  }

  /**
   * 控制权视图从帧内事件推进——与平台仓 cmdlog.ts applyAuthority 同语义：takeover → manual(seat)；release（ext_cmd 或
   * control_authority{auto}）→ auto + 交还待命；resume → auto 且不再待命。
   * 为什么要它（M5 联练）：别的席位发的指令（指挥席 resume / ack）没有 /cmd 回执给本页——联练加入页只有 hello + 帧，
   * 驾驶页（飞手）也只拿得到自己指令的回执；两边的控制权视图都以帧内与权属有关的事件为准（服务端在生效边界写出）。
   * 自己发的权属指令仍先由 /cmd 回执更新（更早），随后同语义的帧事件不会改变结果；帧里没有权属事件时（如纯 control 拍、
   * 网络丢回执的 authorityStale 状态）不动 authorityStale / authority。
   */
  _applyAuthorityEvent(kind, p) {
    if (kind === 'takeover') {
      if (typeof p.seat === 'string') this.authority = { mode: 'manual', seat: p.seat, awaiting_resume: false };
    } else if (kind === 'release') {
      this.authority = { mode: 'auto', seat: typeof p.seat === 'string' ? p.seat : this.authority.seat, awaiting_resume: true };
    } else if (kind === 'resume') {
      this.authority = { mode: 'auto', seat: this.authority.seat ?? (typeof p.seat === 'string' ? p.seat : null), awaiting_resume: false };
    }
    this.authorityStale = false;
  }

  _onLiveFrame(f) {
    if (this.liveState === 'error' || this.liveState === 'closed') return;
    const expect = this.frames.length === 0 ? 0 : Number(this.frames[this.frames.length - 1].step) + 1;
    const step = Number(f.step);
    if (!Number.isInteger(step) || step !== expect) {
      const gap = Number.isInteger(step) && step > expect ? step - expect : 1;
      this.frameGapSteps += gap;
      this.lastError = `实时流帧序不连续：期望 step ${expect}，收到 ${String(f.step)}（缺 ${gap} 帧）—— 本集不完整、禁止导出`;
    }
    const replay = this._liveReplayLeft !== null && this._liveReplayLeft > 0;
    if (replay) this._liveReplayLeft -= 1;
    this.frames.push(f);
    this._ingest(f, replay ? REPLAY_FRAME : undefined);   // 回放帧：照常进 HUD / 时间轴 / 连续性检查，只是不拿权属事件改控制权
    this._notifyLive('frame');
  }

  _onLiveDone(d) {
    if (this.liveState === 'error' || this.liveState === 'closed' || this.liveState === 'done') return;
    this.done = true;
    this.endReason = typeof d.end_reason === 'string' ? d.end_reason : null;
    this.manifest = d.manifest && typeof d.manifest === 'object' ? d.manifest : null;
    // 核对帧数：done 报「已完成 seq 个控制步」，每步 substeps 帧（hello 没给时按 5）+ frame0 → 至多 seq×substeps+1 帧。
    // 末步可能在子步中间就结束（mission_done 落在子步上：纯自动整跑实测 638 步 = 1 + 637×5 + 1 帧），所以只要求
    // 末帧 step 落在末步范围内 [(seq−1)×substeps+1, seq×substeps]；连末步第一帧都没到、或帧数超出 → 本集不完整、禁止导出
    // （丢回执 / 断流时帧连续性检查看不到「后面的帧」，只有 done 的步数能对出账）。seq 不是整数（旧服务端）时无从核对。
    if (Number.isInteger(d.seq) && d.seq >= 0) {
      const per = this.substeps > 0 ? this.substeps : 5;
      const maxFrames = d.seq * per + 1;
      const minLastStep = d.seq === 0 ? 0 : (d.seq - 1) * per + 1;
      const lastStep = this.frames.length > 0 ? Number(this.frames[this.frames.length - 1].step) : -1;
      if (this.frames.length > maxFrames || !(lastStep >= minLastStep && lastStep <= d.seq * per)) {
        const missing = Math.max(1, this.frames.length > maxFrames ? this.frames.length - maxFrames : minLastStep - lastStep);
        this.frameGapSteps += missing;
        this.lastError = `实时流不完整：done 报完成 ${d.seq} 步，应收 ${d.seq === 0 ? 1 : `${minLastStep}–${maxFrames}`} 帧，实收 ${this.frames.length} 帧（末帧 step=${lastStep}）—— 差 ${missing} 帧，本集不完整、禁止导出`;
      }
    }
    this.status = 'ended';
    this.liveState = 'done';
    this._applyScorecard();
    this._notifyLive('done');
  }

  _onLiveClosed(_d) {
    if (this.liveState === 'closed') return;
    this.closedByServer = true;
    this.liveState = 'closed';
    this.liveReconnecting = false;
    if (!this.done) { this.status = 'ended'; this.lastError = '会话已由驱动方释放（本集未正常结束，不能导出）'; }
    // 服务端已结束这条 HTTP 流：自己 close 掉，别让 EventSource 自动重连去撞 404
    const es = this._es;
    this._es = null;
    if (es) { try { es.close(); } catch (e) { /* 已关闭 */ } }
    this._notifyLive('closed');
  }

  _onLiveError(es) {
    if (this.liveState === 'closed' || this.liveState === 'error') return;
    // EventSource.CLOSED === 2：不会再重连（会话不存在 / 席位未声明 / 已被释放）；CONNECTING(0)：浏览器正在自动重连
    const rs = es && typeof es.readyState === 'number' ? es.readyState : 2;
    if (rs === 2) {
      this.liveState = 'error';
      this.liveReconnecting = false;
      this.liveError = '实时流已断开（会话不存在 / 未被声明为该席位，或已被驱动方释放）';
      this._es = null;
      this._notifyLive('error');
      return;
    }
    this.liveReconnecting = true;
    this._notifyLive('reconnecting');
  }

  /**
   * 释放会话：POST /session/:id/close（keepalive，页面卸载时也能送达）。服务端据此 sessions.delete 并落盘 cmd_log / episode。
   * 幂等：已关直接返回；并发共用同一在途请求；404（服务端已无此会话）视为已释放；失败记 closeError 并抛出（可重试）。
   */
  close() {
    // M5：联练加入页从不释放会话（只有建会话的驱动方 /close；服务端释放后本页经 closed 事件得知）
    if (this.mode === 'live') return Promise.resolve({ closed: false, reason: 'live-readonly', closedByServer: this.closedByServer });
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
  _ingest(frame, opts = {}) {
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
            if (!(opts && opts.replay)) this._applyAuthorityEvent(kind, p);
          }
          break;
        }
        case 'control_authority':
          this._controlRow = null; // 控制权切换：上一段持权期的 control 行到此封口
          this.timeline.push({ kind: 'control_authority', seat: p.seat ?? null, mode: p.mode ?? null, t });
          // 控制权视图由同一帧里的 ext_cmd（takeover / release / resume）推进：control_authority 总是与它们成对出现，不重复处理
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
      seats: this.seatsAck.map((s) => ({ id: s.id, role: s.role })),   // 服务端确认的席位表（联练加入页 = hello 给的）
      simT: f ? Number(f.sim_t_s) : 0,
      step: f ? Number(f.step) : 0,
      seq: this.mode === 'live' ? Math.max(this.expectedSeqAtHello || 0, this._liveSteps()) : this.seq,   // 联练页：已完成步数（hello 进度与已收帧取大）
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
      authorityLabel: authorityLabel(this.authority, this.status, this.mode === 'live' ? this.liveSeat : this.pilotSeat, this.authorityStale),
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
      // M5 联练：mode='driver'（本页建会话并步进）| 'live'（作为 seat 席位订阅实时流）；liveState 只在 live 模式有值
      mode: this.mode,
      seat: this.mode === 'live' ? this.liveSeat : this.pilotSeat,
      role: this.mode === 'live' ? this.liveRole : 'pilot',
      liveState: this.liveState,
      liveError: this.liveError,
      liveReconnecting: this.liveReconnecting === true,
      expectedSeqAtHello: this.expectedSeqAtHello,
      liveHelloFrames: this.liveHelloFrames,   // hello 报的回放帧数（null = 旧服务端没给）
      liveReplayLeft: this._liveReplayLeft === null ? null : Math.max(0, this._liveReplayLeft),
      hellos: this.hellos,
      closedByServer: this.closedByServer,
      // 手感调参（2027-01-02）：当前生效的手感（live 加入页恒为缺省值）；lastControl = 最近一拍实际发给内核的 control（平滑后的值；不持权 / 未发过为 null）
      tuning: this.getTuning(),
      lastControl: this._shapedCmd ? { ...this._shapedCmd } : null,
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
