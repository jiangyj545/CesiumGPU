/**
 * 148_trainingCockpit 示例页（低空训练 M4 操作席）守卫：静态约束 + 逻辑层行为测试（纯 CPU：不碰 GPU / 不联网）。
 *
 * 守的是「页面看着能点、坏了却没人报错」的事：
 *  1. 页面能力：标准启动模板（DemoUtils.startup / __DEMO_OK）、URL 参数、操作席控件与关键文案、探针钩子
 *     window.__M4_COCKPIT__ 的键齐全；不引用 mock 兜底、不自造帧；
 *  2. 契约接线：每拍先 /session/:id/cmd（control）再 /session/:id/step；只有本页飞手席持权才发 control；
 *     导出本集 = 页面收到的全部帧逐行 JSON + 末行 manifest；
 *  3. 手感参数集中一处（COCKPIT_TUNING，注明缺省由主人试飞后拍板）：页面不另起速度常量；
 *  4. 入口：config.js 登记两页（物理仿真类目、紧挨 137 之后、各只登记一次）；scenes/index.html 两张卡；
 *  5. 逻辑层 ./js/cockpit-session.js 抽出源码直接执行（喂假 fetch 的会话）：键盘 / 手柄映射 → 机体系 FLU
 *     四元组、控制权门控、指令顺序、HUD 聚合（阶段 / 门控 / 扣分 / 时间轴）、被拒不改状态、导出文本。
 *
 * 为什么要行为测试而不只盯文本：文本契约测试会把错误写法钉成契约（平台仓 M4 批次前的教训），
 * 所以「先 cmd 后 step」「交还后不发 control」这类顺序 / 状态约束都在这里用假会话实跑。
 * 契约：平台仓 docs/任务阶段化与扣分制评分-设计.md §6.7（M3 人工操控通道 cmd v2 / M4 两席位页）。
 */
import { describe, expect, it } from 'vitest';
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）
import { readFileSync } from 'node:fs';
// @ts-ignore -- 同上
import { join } from 'node:path';
// @ts-ignore -- 示例页逻辑层是纯 JS ESM（不在 tsconfig include 内；这里抽出源码直接执行）
import * as cockpit from '../../public/examples/js/cockpit-session.js';
// @ts-ignore -- 内联脚本「抽出源码执行」底座（非 spec：文件名不带 .spec）
import { COCKPIT_PAGE, EXAMINER_PAGE, loadCockpitPage, rawHtmlInterpolations, rawLeaks, moduleScript, withFakeFetch } from './pageHarness';

declare const __dirname: string;

const ROOT = join(__dirname, '../..');
const PAGE = '148_trainingCockpit.html';
const PAGE2 = '149_examinerDebrief.html';
const LOGIC = 'public/examples/js/cockpit-session.js';

interface CatalogItem { name: string; fileName: string }
interface CatalogCategory { name: string; items: CatalogItem[] }

function readText(rel: string): string {
  return readFileSync(join(ROOT, rel), 'utf8');
}
function loadCatalog(): CatalogCategory[] {
  const fakeWindow: { EXAMPLES_CONFIG?: { categories: CatalogCategory[] } } = {};
  // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是门户目录脚本本身
  new Function('window', readText('public/examples/config.js'))(fakeWindow);
  const config = fakeWindow.EXAMPLES_CONFIG;
  if (!config) throw new Error('config.js 没有给 window.EXAMPLES_CONFIG 赋值');
  return config.categories;
}

/** 把页面内联 <script> 的源码按原样抽出（不转义、不改写），用于「页面确实调用了逻辑层」的接线断言。 */
const html = readText(`public/examples/${PAGE}`);
const logic = readText(LOGIC);

// ───────────── 手感缺省：新缺省（2027-01-02 主人试飞后拍板 B 档）与引入手感调参前的旧缺省 ─────────────
/** 新缺省 = `tuning=vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.16,diag=circle`（主人拍板的原话）；测试里写死一份独立期望，不从被测对象抄 */
const DEFAULT_TUNING = Object.freeze({ controlHz: 20, vHorizMps: 5.0, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, requestTimeoutMs: 8000, diagClamp: 'circle', smoothTauS: 0.16 });
/** 拍板时的紧凑串原样（在新缺省下等于「全部缺省」） */
const DECIDED_PARAM = 'vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.16,diag=circle';
/** 旧缺省（引入手感调参前：square + τ=0，3 / 1.5 / 1.0 / 0.12 / 1.0 / 0 / square）：显式传它，保留「与改动前逐位相同」的对拍覆盖 */
const LEGACY_TUNING = Object.freeze({ controlHz: 20, vHorizMps: 3.0, vVertMps: 1.5, yawRateRadS: 1.0, stickDeadzone: 0.12, stickExpo: 1.0, requestTimeoutMs: 8000, diagClamp: 'square', smoothTauS: 0 });
/** 旧缺省的紧凑串写法（新缺省下 6 项都非缺省；τ=0 也是非缺省项） */
const LEGACY_PARAM = 'vHoriz=3,vVert=1.5,yaw=1,dz=0.12,expo=1,tau=0,diag=square';

// ───────────────────────────── 假会话（fake fetch）─────────────────────────────
type Call = { kind: 'call' | 'resolved'; path: string; body?: any };
const resp = (status: number, data: unknown): any => ({ ok: status >= 200 && status < 300, status, json: async () => data });
const AUTH_AUTO = { mode: 'auto', seat: null, awaiting_resume: false };

interface FakeScript {
  create?: (body: any) => any;
  cmd?: (body: any) => any;                 // 返回应答对象；返回 {__status, error} 表示被拒
  step?: (body: any, n: number) => any;     // 第 n 次 step（0 起）的应答
  cmdDelayMs?: number;                      // cmd 应答延迟（验「先等 cmd 回来再 step」）
}
function fakeServer(script: FakeScript = {}) {
  const calls: Call[] = [];
  let stepN = 0;
  const fetchImpl = async (url: string, init: any): Promise<any> => {
    const path = String(url);
    const body = init && typeof init.body === 'string' ? JSON.parse(init.body) : undefined;
    calls.push({ kind: 'call', path, body });
    let out: any;
    if (path.endsWith('/session/create')) {
      const r = script.create ? script.create(body) : {
        session_id: 'S1', sim_t_s: 0, dt_ctrl_s: 0.05, substeps: 5, seed: '640921000001', cmd_schema: 'cmdlog/v2',
        seats: [{ id: 'pilot', role: 'pilot' }, { id: 'commander', role: 'commander' }], authority: AUTH_AUTO, frame: frame0(),
      };
      out = r && r.__status ? resp(r.__status, { error: r.error }) : resp(200, r);
    } else if (/\/session\/[^/]+\/cmd$/.test(path)) {
      if (script.cmdDelayMs) await new Promise((r) => setTimeout(r, script.cmdDelayMs));
      const r = script.cmd ? script.cmd(body) : { applied: true, seq: 1, sim_step: 0, sim_t_s: 0, authority: AUTH_MANUAL };
      out = r && r.__status ? resp(r.__status, { error: r.error }) : resp(200, r);
    } else if (/\/session\/[^/]+\/step$/.test(path)) {
      const r = script.step ? script.step(body, stepN++) : { seq: 0, sim_t_s: 0, frame: frame0(), frames_sub: [], done: false, end_reason: null };
      out = r && r.__status ? resp(r.__status, { error: r.error }) : resp(200, r);
    } else {
      out = resp(404, { error: 'no route' });
    }
    calls.push({ kind: 'resolved', path });
    return out;
  };
  return { calls, fetchImpl };
}
const frame0 = (): any => ({ sim_t_s: 0, step: 0, seq: 0, pos_enu: [0, 0, 3], quat: [1, 0, 0, 0], vel_e: [0, 0, 0], events: [], phase: 'p1' });
const ev = (t: number, type: string, payload: any = {}): any => ({ t, type, payload });
const fr = (t: number, step: number, events: any[] = [], phase = 'p1'): any => ({
  sim_t_s: t, step, seq: 0, pos_enu: [1, 2, 3], quat: [1, 0, 0, 0], vel_e: [3, 4, 0], events, phase,
});
const paths = (calls: Call[]) => calls.filter((c) => c.kind === 'call').map((c) => c.path.replace(/^.*\/session\/[^/]+\//, '').replace(/^.*\/session\//, ''));
const mkSession = (script: FakeScript = {}, opts: any = {}) => new (cockpit as any).CockpitSession({ fetchImpl: fakeServer(script).fetchImpl, simUrl: 'http://sim.test', scenarioPath: 'D:/x/s.json', ...opts });
/** 跟着指令走的控制权假模型（takeover → manual；release → auto + awaiting；resume → auto）——与平台仓 cmdlog.ts applyAuthority 同语义 */
function authCmd() {
  let auth: any = { ...AUTH_AUTO };
  const cmd = (body: any): any => {
    if (body.kind === 'takeover') auth = { mode: 'manual', seat: body.seat, awaiting_resume: false };
    else if (body.kind === 'release') auth = { mode: 'auto', seat: body.seat, awaiting_resume: true };
    else if (body.kind === 'resume') auth = { mode: 'auto', seat: auth.seat, awaiting_resume: false };
    return { applied: true, seq: 1, sim_step: 0, sim_t_s: 0, authority: { ...auth } };
  };
  return cmd;
}

describe('148 操作席页 · 页面能力与契约接线（静态）', () => {
  it('【前置条件】页面存在、接标准启动模板、引入逻辑层、置 __DEMO_OK', () => {
    expect(html).toContain("import * as engine from '/src/index.ts';");
    expect(html).toContain("from './js/cockpit-session.js';");
    expect(html).toContain('DemoUtils.startup({');
    expect(html).toContain('window.__DEMO_OK = true;');
    expect(html).toContain('window.__DEMO_OK = false;');
    expect(html).toContain('<script src="./js/demo-utils.js"></script>');
    expect(html).toContain('id="cesiumContainer"');
  });

  it('【状态】URL 参数齐全：simUrl / scenario / seed / controlHz / pilotSeat / cmdSeat / cam / droneScale / recordCmdLog / recordEpisode / autostart', () => {
    for (const p of ['simUrl', 'scenario', 'spec', 'seed', 'controlHz', 'pilotSeat', 'cmdSeat', 'cam', 'droneScale', 'recordCmdLog', 'recordEpisode', 'autostart', 'tuning']) {
      expect(html, `缺 URL 参数 ${p}`).toContain(`urlQ.get('${p}')`);
    }
    expect(html).toContain("const SIM_URL = urlQ.get('simUrl') || 'http://localhost:8895';");
    expect(html).toContain("const SCENARIO_PARAM = urlQ.get('scenario') || 'mission-manual-multirotor.json';");
    expect(html).toContain("const CAM0 = urlQ.get('cam') === 'onboard' ? 'onboard' : 'chase';");
  });

  it('【状态】操作席控件与关键文案：开始 / 接管 / 交还 / 续飞 / 指挥放行 / 导出本集 / 两档视角 / HUD 四区 / 控制权徽章', () => {
    for (const [id, label] of [['btnStart', '开始任务'], ['btnTakeover', '接管'], ['btnRelease', '交还'], ['btnResume', '续飞'], ['btnAck', '指挥放行'], ['btnExport', '导出本集'], ['btnChase', '追拍视角'], ['btnOnboard', '机载视角']]) {
      expect(html, `缺按钮 ${id}`).toMatch(new RegExp(`id="${id}"[^>]*>${label}`));
    }
    for (const id of ['authBadge', 'seatInfo', 'statusText', 'hudTime', 'hudAlt', 'hudSpeed', 'hudPhase', 'phaseList', 'gateState', 'dedList', 'dedTotal', 'timeline']) {
      expect(html, `缺 HUD 元素 #${id}`).toContain(`id="${id}"`);
    }
    for (const text of ['阶段清单', '门控状态', '实时扣分', '指令 / 回执时间轴', 'ext_cmd', 'control_authority', 'FLU', '控制权', 'Gamepad API']) {
      expect(html, `缺文案「${text}」`).toContain(text);
    }
    // 控制权三态可见：自动 / 人工(席位) / 交还待命（authorityLabel 的三种标签都出现在逻辑层）
    expect(logic).toContain("return '自动';");
    expect(logic).toContain('`人工 · 席位 ${auth.seat}`');
    expect(logic).toContain("return '交还待命（原地悬停）';");
  });

  it('【状态】按钮可用性门控（页面 renderHud）：开始仅无进行中会话；接管仅自动态 / 控制权待确认；交还仅本页飞手持权；续飞仅交还待命；导出仅完整结束；恢复步进仅「会话在、节拍停」', () => {
    expect(html).toContain("$('btnStart').disabled = snap.status === 'ready';");
    expect(html).toContain("$('btnTakeover').disabled = !(ready && (snap.authority.mode === 'auto' || snap.authorityStale === true));");
    expect(html).toContain("$('btnRelease').disabled = !(ready && snap.pilotHolding);");
    expect(html).toContain("$('btnResume').disabled = !(ready && snap.authority.awaiting_resume);");
    expect(html).toContain("$('btnAck').disabled = !ready;");
    expect(html).toContain("$('btnExport').disabled = !(snap.done && snap.status === 'ended' && snap.exportIntact !== false && snap.lostResponse !== true);");
    expect(html).toContain("$('btnResumeTick').disabled = !(ready && !stepping);");
    expect(html).toContain("$('btnClose').disabled = !(session && !snap.closed && snap.status !== 'idle');");
    // 指令回执后立刻按新控制权重绘（不等下一拍）：接管 / 交还 / 续飞 / 放行 四处都有 renderHud()
    expect(html).toContain("setStatus(`接管 ✓（席位 ${PILOT_SEAT}，边界 sim_step=${ack.sim_step}）`);\n        renderHud();\n        return ack;");
    expect(html).toContain("setStatus('交还 ✓（原地悬停待命，等 resume）');\n        renderHud();\n        return ack;");
    expect(html).toContain("setStatus('续飞 ✓（恢复自动航点跟随）');\n        renderHud();\n        return ack;");
    expect(html).toContain("setStatus(`指挥放行 ✓（席位 ${IS_JOIN && session ? session.liveSeat : COMMANDER_SEAT}）`);\n        renderHud();\n        return ack;");
  });

  it('【后置条件】探针钩子 window.__M4_COCKPIT__ 键齐全（状态快照 / 发指令 / 步进 / 取帧 / 导出 / 输入 / 视角）', () => {
    expect(html).toContain('window.__M4_COCKPIT__ = {');
    for (const key of ['get ready()', 'get state()', 'start()', 'takeover()', 'release()', 'resume()', 'ack(payload)', 'command(kind, payload, seat)', 'setInput(axes)', 'setAuto(on)', 'tick()', 'setCam(m)', 'exportText()', 'exportEpisode()']) {
      expect(html, `__M4_COCKPIT__ 缺少 ${key}`).toContain(key);
    }
    // 快照走逻辑层（页面不自造状态）；取累计帧数 = session.frames.length
    expect(html).toContain('get state() { return session ? session.snapshot() : { status: \'idle\' }; }');
    expect(html).toContain("get cam() { return camMode; },");
    // 手感调参（2027-01-02）：钩子给当前生效值与调参入口（原 get tuning 只读缺省值 → tuning() / setTuning() / resetTuning() / gamepad()）
    for (const key of ['tuning() { return { ...pageTuning }; },', 'setTuning(partial) { return applyTuning(partial); },', 'resetTuning() { return applyTuning(COCKPIT_TUNING); },', 'gamepad() { return padReadout(); },']) {
      expect(html, `__M4_COCKPIT__ 缺少 ${key}`).toContain(key);
    }
  });

  it('【不变量】不引用 mock 兜底、不自造帧、不拿占位数据冒充真值', () => {
    expect(html).not.toMatch(/mock/i);
    expect(logic).not.toMatch(/mock/i);
    expect(html).not.toMatch(/fakeFrame|demoFrame|placeholderFrame|makeFrame/);
    expect(logic).not.toMatch(/fakeFrame|demoFrame|placeholderFrame|makeFrame/);
  });

  it('【转移】每拍先 /cmd 再 /step：页面循环节拍走 session.tickOnce(currentAxes())，在途就跳拍', () => {
    expect(html).toContain('const resp = await session.tickOnce(currentAxes());');
    expect(html).toContain('if (ticking || !session || session.status !== \'ready\' || session.done) return null;');
    expect(html).toContain('loopTimer = setInterval(() => { void loopBody(); }, 1000 / CONTROL_HZ);');
    expect(html).toContain('return mergeAxes(axesFromKeys(keysDown), axesFromGamepad(readGamepad(), pageTuning), virtualAxes);');
    expect(logic).toContain("if (this.isPilotHolding()) {");
    expect(logic).toContain('const target = commandFromAxes(axes || EMPTY_AXES, this.tuning);');
    expect(logic).toContain('const shaped = shapeCommand(this._shapedCmd || ZERO_COMMAND, target, this.dtCtrlS || 0.05, this.tuning.smoothTauS);');
    expect(logic).toContain("await this._command('control', shaped, this.pilotSeat);");
    expect(logic).toContain('return this._stepOnce();');
  });

  it('【不变量】手感参数集中一处并注明缺省拍板：COCKPIT_TUNING 只在逻辑层定义，页面不另起速度常量', () => {
    expect(logic).toContain('export const COCKPIT_TUNING = Object.freeze({');
    // 缺省值已由主人 2027-01-02 试飞后拍板（B 档），写在逻辑层这一处；「待调」的 TODO 随之摘掉
    expect(logic).toContain('缺省值 2027-01-02 主人试飞后拍板：vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.16,diag=circle');
    expect(logic).not.toContain('TODO(M4 手感调参)');
    expect(logic.match(/COCKPIT_TUNING\s*=/g)?.length).toBe(1);
    // 缺省字面量只在逻辑层的 COCKPIT_TUNING 块里：页面一个都不写（滑杆范围 / 缺省全由 TUNING_SPEC 生成）
    for (const lit of ['vHorizMps: 5.0,', 'vVertMps: 2.5,', 'yawRateRadS: 1.2,', 'stickDeadzone: 0.08,', 'stickExpo: 1.5,', 'diagClamp: \'circle\',', 'smoothTauS: 0.16,']) expect(logic, `逻辑层缺新缺省字面量「${lit}」`).toContain(lit);
    expect(html).not.toMatch(/stickDeadzone\s*:|stickExpo\s*:|smoothTauS\s*:|diagClamp\s*:/);
    expect(html).toContain('CockpitSession, COCKPIT_TUNING, KEY_AXES, GAMEPAD_MAP, PHASE_LABEL, MODE_LABEL,');
    expect(html).not.toMatch(/vHorizMps\s*:/);
    expect(html).not.toMatch(/vVertMps\s*:/);
    expect(html).not.toMatch(/yawRateRadS\s*:/);
    expect(html).toContain('手感调参见左栏面板（缺省值集中在 COCKPIT_TUNING）');
  });

  it('【后置条件】导出本集走 session.exportEpisodeText()：逐帧 + 末行 manifest；未结束不给导出', () => {
    expect(html).toContain('const text = session ? session.exportEpisodeText() : null;');
    expect(html).toContain("if (!text) {");
    expect(html).toContain('downloadText(`episode-${sid}.jsonl`');
    expect(html).toContain('session.frames.length} 帧 + manifest');
    expect(html).toContain("$('btnExport').disabled = !(snap.done && snap.status === 'ended' && snap.exportIntact !== false && snap.lostResponse !== true);");
    // 未结束不给导出；结束但缺帧 / 丢结束回执同样不给，并在状态行写明原因
    expect(html).toContain(": session && session.lostResponse ? '结束回执丢失：本集不完整，无法导出'");
    expect(html).toContain('本集缺 ${session.frameGapSteps} 步帧（步进回执丢失）、不完整，不能导出');
  });

  it('【前置条件】config.js 登记两页（物理仿真类目、紧挨 137 之后、全目录各只登记一次）', () => {
    const categories = loadCatalog();
    const category = categories.find((c) => c.name === '物理仿真');
    expect(category, 'config.js 里没有「物理仿真」分类').toBeDefined();
    if (!category) return;
    const names = category.items.map((it) => it.fileName);
    expect(names.indexOf(PAGE)).toBe(names.indexOf('137_groundcar.html') + 1);
    expect(names.indexOf(PAGE2)).toBe(names.indexOf(PAGE) + 1);
    for (const page of [PAGE, PAGE2]) {
      const all = categories.flatMap((c) => c.items).filter((it) => it.fileName === page);
      expect(all, `${page} 应全目录只登记一次`).toHaveLength(1);
      expect(all[0].name.length).toBeGreaterThan(4);
    }
    // 登记的文件真实存在
    for (const page of [PAGE, PAGE2]) expect(() => readText(`public/examples/${page}`)).not.toThrow();
  });

  it('【前置条件】scenes/index.html 引导页两张卡：与 91 / 97 卡片同款写法，链接带 simUrl + 场景', () => {
    const scenes = readText('public/scenes/index.html');
    expect(scenes).toContain('<span class="badge">操作席</span>');
    expect(scenes).toContain('<h3>低空训练 · 操作席</h3>');
    expect(scenes).toContain('<span class="badge">考官席</span>');
    expect(scenes).toContain('<h3>低空训练 · 考官席</h3>');
    expect(scenes).toContain("'/examples/148_trainingCockpit.html?simUrl=' +");
    expect(scenes).toContain("encodeURIComponent(BASE + 'mission-manual-multirotor.json')");
    expect(scenes).toContain("window.open('/examples/149_examinerDebrief.html', '_blank')");
    for (const s of ['<div class="desc">', '<div class="meta">', '<div class="go">', "card.className = 'card';"]) expect(scenes).toContain(s);
    expect((scenes.match(/card\.className = 'card';/g) ?? []).length).toBeGreaterThanOrEqual(3);
  });
});

describe('148 操作席页 · 逻辑层 cockpit-session.js（抽出源码直接执行）', () => {
  it('【状态】COCKPIT_TUNING 冻结、键集固定、缺省值 = 主人 2027-01-02 试飞后拍板的 B 档（5 / 2.5 / 1.2 / 0.08 / 1.5 / circle / τ 0.16；手感调参的唯一缺省入口）', () => {
    const t = (cockpit as any).COCKPIT_TUNING;
    expect(Object.keys(t)).toEqual(['controlHz', 'vHorizMps', 'vVertMps', 'yawRateRadS', 'stickDeadzone', 'stickExpo', 'requestTimeoutMs', 'diagClamp', 'smoothTauS']);
    expect(Object.isFrozen(t)).toBe(true);
    // 与主人拍板的 B 档逐项相等（独立期望 DEFAULT_TUNING；节拍 20 Hz / 请求超时 8000 ms 不属手感项、不变）
    expect(t).toEqual(DEFAULT_TUNING);
    expect(t).toMatchObject({ controlHz: 20, vHorizMps: 5.0, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, requestTimeoutMs: 8000, diagClamp: 'circle', smoothTauS: 0.16 });
    // 主人发来的那串紧凑串：7 项全部显式写出（applied 全 7 项）、结果就是缺省值本身；而缺省值的规范紧凑串是空串（全缺省）
    expect((cockpit as any).parseTuning(DECIDED_PARAM)).toEqual({ tuning: DEFAULT_TUNING, applied: ['vHorizMps', 'vVertMps', 'yawRateRadS', 'stickDeadzone', 'stickExpo', 'smoothTauS', 'diagClamp'], ignored: [] });
    expect((cockpit as any).tuningToParam(DEFAULT_TUNING)).toBe('');
    for (const k of ['controlHz', 'vHorizMps', 'vVertMps', 'yawRateRadS', 'stickDeadzone', 'stickExpo', 'requestTimeoutMs']) expect(Number.isFinite(t[k]) && t[k] > 0, `${k} 应为正数`).toBe(true);
    expect(t.stickDeadzone).toBeLessThan(1);
    expect((cockpit as any).EMPTY_AXES).toEqual({ forward: 0, strafe: 0, up: 0, yaw: 0 });
  });

  it('【状态】键盘映射：WASD / 方向键 / QE 偏航 / R·空格升 / F 降（FLU：左与逆时针为正）', () => {
    const axesFromKeys = (cockpit as any).axesFromKeys;
    const KEYS = (cockpit as any).KEY_AXES;
    const z = { forward: 0, strafe: 0, up: 0, yaw: 0 };
    const cases: Array<[string, string, number]> = [
      ['KeyW', 'forward', 1], ['ArrowUp', 'forward', 1], ['KeyS', 'forward', -1], ['ArrowDown', 'forward', -1],
      ['KeyA', 'strafe', 1], ['ArrowLeft', 'strafe', 1], ['KeyD', 'strafe', -1], ['ArrowRight', 'strafe', -1],
      ['KeyR', 'up', 1], ['Space', 'up', 1], ['KeyF', 'up', -1],
      ['KeyQ', 'yaw', 1], ['KeyE', 'yaw', -1],
    ];
    for (const [code, axis, sign] of cases) {
      expect(KEYS[code], `${code} 未映射`).toEqual([axis, sign]);
      const out = axesFromKeys([code]);
      expect(out[axis], `${code} → ${axis}`).toBe(sign);
      expect({ ...out, [axis]: 0 }).toEqual(z);
    }
    expect(Object.keys(KEYS).length).toBe(cases.length); // 表里没有用例之外的键
    for (const v of Object.values(KEYS) as any[]) {
      expect(['forward', 'strafe', 'up', 'yaw']).toContain(v[0]);
      expect([1, -1]).toContain(v[1]);
    }
    // 对冲相消、同向不叠加超限、未知键忽略
    expect(axesFromKeys(['KeyW', 'KeyS'])).toEqual(z);
    expect(axesFromKeys(['KeyW', 'ArrowUp']).forward).toBe(1);
    expect(axesFromKeys(['KeyQ', 'KeyE'])).toEqual(z);
    expect(axesFromKeys(['KeyZ', 'ShiftLeft'])).toEqual(z);
    expect(axesFromKeys([])).toEqual(z);
  });

  it('【状态】手柄映射（标准布局）：左摇杆平移、右摇杆升降 / 偏航；死区 + expo；越界 / 脏值限幅；键位表', () => {
    const axesFromGamepad = (cockpit as any).axesFromGamepad;
    const MAP = (cockpit as any).GAMEPAD_MAP;
    expect(MAP).toEqual({
      forwardAxis: 1, forwardSign: -1, strafeAxis: 0, strafeSign: -1, yawAxis: 2, yawSign: -1, upAxis: 3, upSign: -1,
      buttons: { takeover: 0, release: 1, resume: 2, ack: 3 },
    });
    const z = { forward: 0, strafe: 0, up: 0, yaw: 0 };
    // 缺省（2027-01-02 拍板）：dz=0.08、expo=1.5 —— 越死区后 ((|v|−dz)/(1−dz))^expo
    const shaped = (mag: number, dz = 0.08, expo = 1.5) => Math.pow((mag - dz) / (1 - dz), expo);
    expect((cockpit as any).COCKPIT_TUNING).toMatchObject({ stickDeadzone: 0.08, stickExpo: 1.5 });
    // 左摇杆推满（axis1 = −1）→ 前进 +1；左摇杆横轴 −0.5 → 左移（死区后重映射 + 曲线）
    const a = axesFromGamepad({ axes: [-0.5, -1, 0, 0] });
    expect(a.forward).toBe(1);
    expect(a.strafe).toBeCloseTo(shaped(0.5), 12);
    expect(a.strafe).toBeCloseTo(0.308455, 6);              // ((0.5−0.08)/0.92)^1.5 ≈ 0.308455
    expect(a.up).toBe(0);
    expect(a.yaw).toBe(0);
    // 右摇杆：axis2 = +0.8 → 顺时针（负），axis3 = −0.8 → 上升（正）
    const b = axesFromGamepad({ axes: [0, 0, 0.8, -0.8] });
    expect(b.yaw).toBeCloseTo(-shaped(0.8), 12);
    expect(b.up).toBeCloseTo(shaped(0.8), 12);
    expect(shaped(0.8)).toBeCloseTo(0.692336, 6);           // ((0.8−0.08)/0.92)^1.5
    expect(b.forward).toBe(0);
    expect(b.strafe).toBe(0);
    // 死区内归零（缺省死区 0.08：0.08 恰在边界上算死区内；0.05 在内）；0.12 已越界（旧缺省 dz=0.12 时才归零）
    expect(axesFromGamepad({ axes: [0.08, -0.08, 0.05, 0.08] })).toEqual(z);
    const justOut = axesFromGamepad({ axes: [0.12, 0, 0, 0] }).strafe;
    expect(justOut).toBeCloseTo(-shaped(0.12), 12);
    expect(justOut).toBeCloseTo(-0.009066, 6);              // ((0.12−0.08)/0.92)^1.5 ≈ 0.009066
    // 显式旧缺省（dz=0.12、expo=1.0、线性）：同样的杆量归零 / 线性重映射 —— 旧行为可经调参复现
    expect(axesFromGamepad({ axes: [0.12, -0.1, 0.05, 0.12] }, LEGACY_TUNING)).toEqual(z);
    expect(axesFromGamepad({ axes: [-0.5, -1, 0, 0] }, LEGACY_TUNING).strafe).toBeCloseTo((0.5 - 0.12) / 0.88, 12);
    expect(axesFromGamepad({ axes: [0, 0, 0.8, -0.8] }, LEGACY_TUNING).up).toBeCloseTo((0.8 - 0.12) / 0.88, 12);
    // 无手柄 / 无 axes / 脏值 → 0；越界 → 限幅 ±1
    expect(axesFromGamepad(null)).toEqual(z);
    expect(axesFromGamepad({})).toEqual(z);
    expect(axesFromGamepad({ axes: [NaN, 'x', undefined, 3] })).toEqual({ forward: 0, strafe: 0, up: -1, yaw: 0 });
    expect(axesFromGamepad({ axes: [0, -2, 0, 0] }).forward).toBe(1);
    // expo：同一物理量在指数 2 下 = 线性值的平方（中心更细腻）——在线性重映射的旧缺省（dz=0.12、expo=1）上对拍 0.5 / 0.25
    const lin = axesFromGamepad({ axes: [0, 0, 0, -0.56] }, LEGACY_TUNING).up;
    const expo = axesFromGamepad({ axes: [0, 0, 0, -0.56] }, { ...LEGACY_TUNING, stickExpo: 2 }).up;
    expect(lin).toBeCloseTo(0.5, 9);
    expect(expo).toBeCloseTo(0.25, 9);
    // 新缺省下同一杆量：dz=0.08、expo=1.5 → ((0.56−0.08)/0.92)^1.5 ≈ 0.376860
    expect(axesFromGamepad({ axes: [0, 0, 0, -0.56] }).up).toBeCloseTo(shaped(0.56), 12);
    expect(axesFromGamepad({ axes: [0, 0, 0, -0.56] }).up).toBeCloseTo(0.37686, 6);
  });

  it('【转移】mergeAxes：键盘 / 手柄 / 注入三路各轴取绝对值最大者（保方向），空源与缺键忽略', () => {
    const mergeAxes = (cockpit as any).mergeAxes;
    expect(mergeAxes({ forward: 1 }, { forward: -0.4 })).toEqual({ forward: 1, strafe: 0, up: 0, yaw: 0 });
    expect(mergeAxes({ forward: 0.3 }, { forward: -0.9 }).forward).toBe(-0.9);
    expect(mergeAxes({ yaw: -1 }, { yaw: 1 }).yaw).toBe(-1); // 同幅：先到者保持（不翻转）
    expect(mergeAxes(null, undefined, { strafe: 0.25 }, { strafe: 0 }).strafe).toBe(0.25);
    expect(mergeAxes({ forward: NaN }, { forward: 7 }).forward).toBe(1);
    expect(mergeAxes({})).toEqual({ forward: 0, strafe: 0, up: 0, yaw: 0 });
    expect(mergeAxes()).toEqual({ forward: 0, strafe: 0, up: 0, yaw: 0 });
  });

  it('【后置条件】commandFromAxes：机体系 FLU 四元组（vx 前 / vy 左 / vz 上 / yaw_rate 逆时针为正），全有限数、无 −0', () => {
    const commandFromAxes = (cockpit as any).commandFromAxes;
    const T = (cockpit as any).COCKPIT_TUNING;
    expect(commandFromAxes({ forward: 1, strafe: 0, up: 0, yaw: 0 })).toEqual({ vx: T.vHorizMps, vy: 0, vz: 0, yaw_rate: 0 });
    expect(commandFromAxes({ forward: 0, strafe: 1, up: 0, yaw: 0 })).toEqual({ vx: 0, vy: T.vHorizMps, vz: 0, yaw_rate: 0 });
    expect(commandFromAxes({ forward: 0, strafe: 0, up: 1, yaw: 0 })).toEqual({ vx: 0, vy: 0, vz: T.vVertMps, yaw_rate: 0 });
    expect(commandFromAxes({ forward: 0, strafe: 0, up: 0, yaw: 1 })).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: T.yawRateRadS });
    expect(commandFromAxes({ forward: -0.5, strafe: 0, up: -1, yaw: -0.25 })).toEqual({ vx: -T.vHorizMps / 2, vy: 0, vz: -T.vVertMps, yaw_rate: -(T.yawRateRadS / 4) });
    // 调参立即生效：改上限 → 指令跟着变（不改映射代码）
    expect(commandFromAxes({ forward: 1 }, { ...T, vHorizMps: 6 }).vx).toBe(6);
    // 脏输入：NaN / 越界 / 缺键 / 空参都不产生非有限数
    for (const input of [{ forward: NaN, strafe: Infinity, up: undefined, yaw: 'x' }, { forward: 5, strafe: -9, up: 0.5, yaw: 2 }, {}, undefined, null]) {
      const c = commandFromAxes(input);
      for (const k of ['vx', 'vy', 'vz', 'yaw_rate']) {
        expect(Number.isFinite(c[k]), `${JSON.stringify(input)} ${k} 应为有限数`).toBe(true);
        expect(Object.is(c[k], -0), `${JSON.stringify(input)} ${k} 不得为 −0`).toBe(false);
      }
      expect(Math.abs(c.vx)).toBeLessThanOrEqual(T.vHorizMps);
      expect(Math.abs(c.vy)).toBeLessThanOrEqual(T.vHorizMps);
      expect(Math.abs(c.vz)).toBeLessThanOrEqual(T.vVertMps);
      expect(Math.abs(c.yaw_rate)).toBeLessThanOrEqual(T.yawRateRadS);
    }
    // 全反向指令：新缺省 diagClamp='circle' → 水平合速度限到 vHorizMps=5（两轴同缩 5/√2 = 3.535534，方向不变）；
    // 垂直 / 偏航不受限圆影响，取新缺省 2.5 / 1.2；也不出现 −0（JSON 里是 "0"，不是 "0"/"-0" 混用）
    const back = commandFromAxes({ forward: -1, strafe: -1, up: -1, yaw: -1 });
    expect(JSON.stringify(back)).toBe(JSON.stringify({ vx: -3.535534, vy: -3.535534, vz: -2.5, yaw_rate: -1.2 }));
    expect(Math.hypot(back.vx, back.vy)).toBeCloseTo(T.vHorizMps, 6);
    // 六位小数取整：0.1234567 × 3 = 0.3703701 → 0.37037（单轴、显式旧上限 3 m/s，与缺省无关）
    expect(commandFromAxes({ forward: 0.1234567 }, { ...T, vHorizMps: 3 }).vx).toBe(0.37037);
  });

  it('【状态】attitudeFromQuat：机头朝向（自北顺时针）/ 俯仰 / 滚转；单位化；脏值兜底', () => {
    const attitudeFromQuat = (cockpit as any).attitudeFromQuat;
    const a0 = attitudeFromQuat([1, 0, 0, 0]);
    expect(a0.headingRad).toBeCloseTo(Math.PI / 2, 12); // 机头朝东
    expect(a0.pitchRad).toBeCloseTo(0, 12);
    expect(a0.rollRad).toBeCloseTo(0, 12);
    // 绕天顶轴逆时针 90°：东 → 北，heading = 0
    const s = Math.sin(Math.PI / 4);
    const a1 = attitudeFromQuat([Math.cos(Math.PI / 4), 0, 0, s]);
    expect(a1.headingRad).toBeCloseTo(0, 12);
    expect(a1.pitchRad).toBeCloseTo(0, 12);
    expect(a1.rollRad).toBeCloseTo(0, 12);
    // 非单位四元数先归一：同姿态放大 3 倍结果不变
    const a2 = attitudeFromQuat([3 * Math.cos(Math.PI / 4), 0, 0, 3 * s]);
    expect(a2.headingRad).toBeCloseTo(a1.headingRad, 12);
    // 机头抬高 30°（绕机体 y 左轴转 −30°，右手系正角是低头）：pitch = +30°；反过来就是低头 −30°
    const a3 = attitudeFromQuat([Math.cos(Math.PI / 12), 0, -Math.sin(Math.PI / 12), 0]);
    expect(a3.pitchRad).toBeCloseTo(Math.PI / 6, 12);
    expect(a3.headingRad).toBeCloseTo(Math.PI / 2, 12);
    const a4 = attitudeFromQuat([Math.cos(Math.PI / 12), 0, Math.sin(Math.PI / 12), 0]);
    expect(a4.pitchRad).toBeCloseTo(-Math.PI / 6, 12);
    // 纯滚转不改变机头方向与俯仰
    const a5 = attitudeFromQuat([Math.cos(Math.PI / 8), Math.sin(Math.PI / 8), 0, 0]);
    expect(a5.headingRad).toBeCloseTo(Math.PI / 2, 12);
    expect(a5.pitchRad).toBeCloseTo(0, 12);
    // 脏值：按单位四元数兜底，输出仍为有限数
    for (const bad of [undefined, null, [], [1, 0, 0], [NaN, 0, 0, 1], 'x']) {
      const a = attitudeFromQuat(bad);
      expect(a.headingRad).toBeCloseTo(Math.PI / 2, 12);
      expect(Number.isFinite(a.pitchRad) && Number.isFinite(a.rollRad)).toBe(true);
    }
  });

  it('【状态】authorityLabel：未开始 / 自动 / 人工（本页飞手 / 他席）/ 交还待命 / 已结束', () => {
    const authorityLabel = (cockpit as any).authorityLabel;
    const auto = { mode: 'auto', seat: null, awaiting_resume: false };
    expect(authorityLabel(auto, 'idle', 'pilot')).toBe('未开始');
    expect(authorityLabel(auto, 'ready', 'pilot')).toBe('自动');
    expect(authorityLabel({ mode: 'manual', seat: 'pilot', awaiting_resume: false }, 'ready', 'pilot')).toBe('人工 · 席位 pilot（本页飞手）');
    expect(authorityLabel({ mode: 'manual', seat: 'pilot-2', awaiting_resume: false }, 'ready', 'pilot')).toBe('人工 · 席位 pilot-2（他席持权）');
    expect(authorityLabel({ mode: 'auto', seat: 'pilot', awaiting_resume: true }, 'ready', 'pilot')).toBe('交还待命（原地悬停）');
    expect(authorityLabel({ mode: 'manual', seat: 'pilot', awaiting_resume: false }, 'ended', 'pilot')).toBe('已结束');
    expect(authorityLabel(null, 'ready', 'pilot')).toBe('—');
  });

  it('【转移】create：POST /session/create（scenario_path / control_hz / seats；seed 与录制开关只在给了时才带）并收下首帧', async () => {
    const srv = fakeServer();
    const s = new (cockpit as any).CockpitSession({ fetchImpl: srv.fetchImpl, simUrl: 'http://sim.test///', scenarioPath: 'D:/x/s.json' });
    const d = await s.create();
    expect(srv.calls.filter((c) => c.kind === 'call')).toEqual([
      { kind: 'call', path: 'http://sim.test/session/create', body: {
        scenario_path: 'D:/x/s.json', control_hz: 20, seats: [{ id: 'pilot', role: 'pilot' }, { id: 'commander', role: 'commander' }],
      } },
    ]);
    expect(d.session_id).toBe('S1');
    expect(s.status).toBe('ready');
    expect(s.sessionId).toBe('S1');
    expect(s.substeps).toBe(5);
    expect(s.dtCtrlS).toBe(0.05);
    expect(s.frames).toHaveLength(1);
    expect(s.frames[0]).toEqual(frame0());
    const snap = s.snapshot();
    expect(snap).toMatchObject({ status: 'ready', sessionId: 'S1', simT: 0, seq: 0, frames: 1, alt: 3, speed: 0, phase: 'p1', authorityLabel: '自动', pilotHolding: false, done: false, rejectedCommands: 0 });
    expect(snap.authority).toEqual(AUTH_AUTO);
    // seed / 席位名 / 录制开关透传
    const srv2 = fakeServer();
    const s2 = new (cockpit as any).CockpitSession({
      fetchImpl: srv2.fetchImpl, simUrl: 'http://sim.test', scenarioPath: 'D:/x/s.json', seed: '42', controlHz: 10,
      pilotSeat: 'feishou', commanderSeat: 'zhihui', recordCmdLog: 'D:/o/cmd.jsonl', recordEpisode: 'D:/o/ep.jsonl',
    });
    await s2.create();
    expect(srv2.calls[0].body).toEqual({
      scenario_path: 'D:/x/s.json', control_hz: 10, seats: [{ id: 'feishou', role: 'pilot' }, { id: 'zhihui', role: 'commander' }],
      seed: '42', record_cmd_log: 'D:/o/cmd.jsonl', record_episode: 'D:/o/ep.jsonl',
    });
    expect(s2.controlHz).toBe(10);
    // 空 seed 不传；缺 scenario 直接拒（不发请求）
    const srv3 = fakeServer();
    const s3 = new (cockpit as any).CockpitSession({ fetchImpl: srv3.fetchImpl, scenarioPath: '', seed: '' });
    await expect(s3.create()).rejects.toThrow('缺少 scenario 路径');
    expect(srv3.calls).toHaveLength(0);
    // 建会话失败：status=error、lastError 留痕、原样抛出
    const srv4 = fakeServer({ create: () => ({ __status: 400, error: 'control_hz 应为正 number' }) });
    const s4 = new (cockpit as any).CockpitSession({ fetchImpl: srv4.fetchImpl, scenarioPath: 'D:/x/s.json' });
    await expect(s4.create()).rejects.toThrow('control_hz 应为正 number');
    expect(s4.status).toBe('error');
    expect(s4.lastError).toBe('control_hz 应为正 number');
    expect(s4.snapshot().authorityLabel).toBe('自动');
    // 建会话应答缺 session_id / 首帧：不能当成功（否则后续请求打到 /session/undefined）
    for (const [bad, msg] of [[{}, '会话应答缺少 session_id'], [{ session_id: '' }, '会话应答缺少 session_id'], [{ session_id: 'S9' }, '会话应答缺少首帧 frame']] as Array<[any, string]>) {
      const srvBad = fakeServer({ create: () => bad });
      const sb = new (cockpit as any).CockpitSession({ fetchImpl: srvBad.fetchImpl, scenarioPath: 'D:/x/s.json' });
      await expect(sb.create()).rejects.toThrow(msg);
      expect(sb.status).toBe('error');
      expect(sb.lastError).toBe(msg);
      expect(sb.sessionId).toBeNull();
    }
  });

  it('【转移 · 后置条件】控制权门控与指令顺序：自动态只 step；takeover 后每拍先 control 后 step（等 cmd 回来才 step）；交还后不发；续飞回自动', async () => {
    // 自动态：不发 control
    const srv = fakeServer({ cmdDelayMs: 5, cmd: authCmd() });
    // 显式旧缺省（square + τ=0）：本测只管权属门控与指令顺序，control payload 与改动前逐位对拍（不受新缺省 circle / τ=0.16 影响）
    const s = mkSession({}, { fetchImpl: srv.fetchImpl, tuning: LEGACY_TUNING });
    await s.create();
    await s.tickOnce({ forward: 1, strafe: 1 });
    expect(paths(srv.calls)).toEqual(['create', 'step']);
    expect(srv.calls.filter((c) => c.kind === 'call').at(-1)!.body).toEqual({ seq: 0 });
    expect(s.seq).toBe(1);
    expect(s.isPilotHolding()).toBe(false);

    // takeover（飞手席）
    const ack = await s.takeover();
    expect(ack.authority).toEqual({ mode: 'manual', seat: 'pilot', awaiting_resume: false });
    expect(srv.calls.at(-2)!.body).toEqual({ seat: 'pilot', kind: 'takeover' });
    expect(s.isPilotHolding()).toBe(true);
    expect(s.snapshot().authorityLabel).toBe('人工 · 席位 pilot（本页飞手）');

    // 持权一拍：先 cmd control（FLU 四元组）→ 等 cmd 应答 → 再 step；seq 递增
    const before = srv.calls.length;
    await s.tickOnce({ forward: 1, strafe: 0.5 });
    const seqCalls = srv.calls.slice(before).map((c) => `${c.kind}:${c.path.replace(/^.*\/session\/[^/]+\//, '')}`);
    expect(seqCalls).toEqual(['call:cmd', 'resolved:cmd', 'call:step', 'resolved:step']);
    expect(srv.calls[before]!.body).toEqual({ seat: 'pilot', kind: 'control', payload: { vx: 3, vy: 1.5, vz: 0, yaw_rate: 0 } });
    expect(srv.calls[before + 2]!.body).toEqual({ seq: 1 });
    expect(s.cmdCount).toBe(2);   // takeover + 1 条 control

    // 交还：进入交还待命（对外 auto + awaiting_resume），不再发 control
    await s.release();
    expect(s.authority).toEqual({ mode: 'auto', seat: 'pilot', awaiting_resume: true });
    expect(s.isPilotHolding()).toBe(false);
    expect(s.snapshot().authorityLabel).toBe('交还待命（原地悬停）');
    const b2 = srv.calls.length;
    await s.tickOnce({ forward: 1 });
    expect(paths(srv.calls.slice(b2))).toEqual(['step']);

    // 续飞（飞手席自己发）：回自动
    await s.resume();
    expect(s.authority).toEqual({ mode: 'auto', seat: 'pilot', awaiting_resume: false });
    expect(s.snapshot().authorityLabel).toBe('自动');
    const b3 = srv.calls.length;
    await s.tickOnce({ forward: 1 });
    expect(paths(srv.calls.slice(b3))).toEqual(['step']);

    // 指挥席放行：ack 从指挥席发出（不是飞手席）
    const a2 = await s.ack({ note: '同意放行' });
    expect(a2.applied).toBe(true);
    expect(srv.calls.at(-2)!.body).toEqual({ seat: 'commander', kind: 'ack', payload: { note: '同意放行' } });
    // 非持权席位的指令被 409 拒：抛带 status 的错、计入 rejected、控制权不变
    const rejectedSrv = fakeServer({ cmd: () => ({ __status: 409, error: '未持有控制权，control 指令不生效（需先 takeover）' }) });
    const s2 = mkSession({}, { fetchImpl: rejectedSrv.fetchImpl });
    await s2.create();
    await expect(s2.command('control', { vx: 1, vy: 0, vz: 0, yaw_rate: 0 }, 'commander')).rejects.toMatchObject({ status: 409 });
    expect(s2.rejected).toBe(1);
    expect(s2.cmdCount).toBe(0);
    expect(s2.authority).toEqual(AUTH_AUTO);
    // 未建会话就发指令：直接拒（不发网络请求）
    const s3 = new (cockpit as any).CockpitSession({ fetchImpl: async () => resp(500, {}), scenarioPath: 'D:/x/s.json' });
    await expect(s3.command('takeover')).rejects.toThrow('会话尚未建立');
  });

  it('【后置条件】指令时间轴：ext_cmd 与 control_authority 同一轴按帧序进入 timeline；20 Hz 的 control 聚合成一行，权属一变就另起一行', async () => {
    const ctl = (t: number, vx: number): any => ev(t, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'control', payload: { vx, vy: 0, vz: 0, yaw_rate: 0 } });
    const take = (t: number): any[] => [
      ev(t, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover', payload: {} }),
      ev(t, 'control_authority', { seat: 'pilot', mode: 'manual' }),
    ];
    const steps: any[][] = [
      [...take(0.05), ctl(0.05, 0)],
      [ctl(0.1, 3)],
      [ctl(0.15, 3)],
      [ev(0.2, 'ext_cmd', { seat: 'commander', role: 'commander', kind: 'ack', payload: { note: '放行' } }), ctl(0.2, 1.5)],
      [ev(0.25, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'release', payload: {} }), ev(0.25, 'control_authority', { seat: 'pilot', mode: 'auto' })],
      [...take(0.3), ctl(0.3, 0)],
      [ctl(0.35, -3)],
    ];
    const s = mkSession({
      cmd: authCmd(),
      step: (_b: any, n: number) => ({ seq: n, sim_t_s: 0.05 * (n + 1), frame: null, frames_sub: [fr(0.05 * (n + 1), n + 1, steps[n])], done: n === steps.length - 1, end_reason: n === steps.length - 1 ? 'mission_done' : null, ...(n === steps.length - 1 ? { manifest: { type: 'manifest', scenario_id: 'x' } } : {}) }),
    });
    await s.create();
    await s.takeover();
    for (let i = 0; i < 3; i++) await s.tickOnce({ forward: 1 });   // 步 0 / 1 / 2
    await s.ack({ note: '放行' });
    await s.tickOnce({ forward: 0.5 });                             // 步 3：指挥放行帧 + control(1.5)
    await s.release();
    await s.stepOnce();                                             // 步 4：release + control_authority(auto)
    await s.takeover();
    await s.tickOnce({});                                           // 步 5：再次接管帧 + control(0)
    await s.tickOnce({ forward: -1 });                              // 步 6：control(−3)，末拍 done
    expect(s.done).toBe(true);
    const tl = s.snapshot().timeline;
    expect(tl.map((r: any) => r.kind)).toEqual([
      'takeover', 'control_authority', 'control', 'ack', 'control', 'release', 'control_authority', 'takeover', 'control_authority', 'control',
    ]);
    expect(tl[0]).toEqual({ kind: 'takeover', seat: 'pilot', role: 'pilot', t: 0.05, payload: {} });
    expect(tl[1]).toEqual({ kind: 'control_authority', seat: 'pilot', mode: 'manual', t: 0.05 });
    expect(tl[2]).toMatchObject({ kind: 'control', seat: 'pilot', role: 'pilot', count: 3, lastT: 0.15 });
    expect(tl[2].payload).toEqual({ vx: 3, vy: 0, vz: 0, yaw_rate: 0 });
    expect(tl[3]).toEqual({ kind: 'ack', seat: 'commander', role: 'commander', t: 0.2, payload: { note: '放行' } });
    expect(tl[4]).toMatchObject({ kind: 'control', count: 1, lastT: 0.2 });
    expect(tl[4].payload.vx).toBe(1.5);
    expect(tl[5]).toEqual({ kind: 'release', seat: 'pilot', role: 'pilot', t: 0.25, payload: {} });
    expect(tl[6]).toEqual({ kind: 'control_authority', seat: 'pilot', mode: 'auto', t: 0.25 });
    expect(tl[9]).toMatchObject({ kind: 'control', seat: 'pilot', role: 'pilot', count: 2, lastT: 0.35 });
    expect(tl[9].payload).toEqual({ vx: -3, vy: 0, vz: 0, yaw_rate: 0 });
    // 快照是拷贝：改快照不影响会话内部状态
    tl[2].count = 999;
    expect(s.snapshot().timeline[2].count).toBe(3);
  });

  it('【后置条件】HUD 聚合：阶段 / 门控 / 扣分 / 航点随帧事件更新；扣分合计与中文标签；事件之外不自造状态', async () => {
    const steps: any[][] = [
      [fr(0.01, 1, [ev(0.01, 'phase_entered', { phase: 'p1' })])],
      [fr(3.42, 342, [ev(3.42, 'phase_completed', { phase: 'p1', duration_s: 3.41 }), ev(3.42, 'phase_entered', { phase: 'p2' })])],
      [fr(5, 500, [ev(5, 'rule_deducted', { rule: 'M02', mode: 'once', points: 4 })], 'p2')],
      [fr(9, 900, [ev(9, 'phase_completed', { phase: 'p2', duration_s: 5.58 }), ev(9, 'phase_entered', { phase: 'p3' })], 'p3')],
      [fr(10, 1000, [ev(10, 'gate_held', { phase: 'p3', waypoint: 3 })], 'p3')],
      [fr(13.21, 1321, [ev(13.21, 'gate_opened', { phase: 'p3', waited_s: 3.21 }), ev(13.21, 'rule_deducted', { rule: 'M01', mode: 'per_second', points: 5, t_start: 10, t_end: 13.21 })], 'p3')],
      [fr(14, 1400, [ev(14, 'waypoint_reached', { index: 3 })], 'p3'), fr(14.01, 1401, [ev(14.01, 'waypoint_reached', { index: 4 }), { t: 14.01, type: 'future_event', payload: { x: 1 } }, null, 'garbage'], 'p3')],
    ];
    const s = mkSession({ step: (_b, n) => ({ seq: n, frame: null, frames_sub: steps[n], done: false, end_reason: null }) });
    await s.create();
    // 首帧没有阶段事件：阶段 / 门控 / 扣分 / 时间轴都是空的（不拿默认值冒充状态）
    expect(s.snapshot()).toMatchObject({ phases: [], gates: [], deductions: [], timeline: [], deductedTotal: 0, waypointsReached: 0, phase: 'p1' });
    for (let i = 0; i < steps.length; i++) await s.stepOnce();
    const snap = s.snapshot();
    expect(snap.phases).toEqual([
      { id: 'p1', status: 'completed', enteredT: 0.01, endedT: 3.42, durationS: 3.41, label: '完成' },
      { id: 'p2', status: 'completed', enteredT: 3.42, endedT: 9, durationS: 5.58, label: '完成' },
      { id: 'p3', status: 'active', enteredT: 9, endedT: null, durationS: null, label: '进行中' },
    ]);
    expect(snap.gates).toEqual([{ phase: 'p3', waypoint: 3, heldT: 10, openedT: 13.21, waitedS: 3.21, status: 'opened' }]);
    expect(snap.deductions).toEqual([
      { rule: 'M02', mode: 'once', points: 4, t: 5, tStart: undefined, tEnd: undefined, phase: 'p2', critical: false, modeLabel: '首次即扣' },
      { rule: 'M01', mode: 'per_second', points: 5, t: 13.21, tStart: 10, tEnd: 13.21, phase: 'p3', critical: false, modeLabel: '按秒' },
    ]);
    expect(snap.deductedTotal).toBe(9);
    expect(snap.waypointsReached).toBe(2);
    expect(snap.phase).toBe('p3');
    expect(snap.simT).toBe(14.01);
    expect(snap.alt).toBe(3);
    expect(snap.speed).toBe(5);
    expect(snap.step).toBe(1401);
    expect(s.eventCounts.future_event).toBe(1);   // 未知事件只计数
    expect(s.eventCounts.phase_entered).toBe(3);
    // 门控超时放行 / 阶段超时 / 任务失败
    const s2 = mkSession({ step: (_b: any, n: number) => ({ frames_sub: [
      [fr(1, 100, [ev(1, 'phase_entered', { phase: 'p3' }), ev(1, 'gate_held', { phase: 'p3', waypoint: 3 })])],
      [fr(2, 200, [ev(2, 'gate_timed_out', { phase: 'p3', waited_s: 1 }), ev(2, 'phase_timed_out', { phase: 'p3', elapsed_s: 1, timeout_s: 1 }), ev(2, 'mission_failed', { phase: 'p3', reason: 'timeout' })])],
    ][n] }) });
    await s2.create();
    await s2.stepOnce();
    expect(s2.snapshot().gates[0].status).toBe('held');
    expect(s2.snapshot().gates[0].openedT).toBeNull();
    await s2.stepOnce();
    expect(s2.snapshot().gates).toEqual([{ phase: 'p3', waypoint: 3, heldT: 1, openedT: 2, waitedS: 1, status: 'timed_out' }]);
    expect(s2.snapshot().phases[0]).toMatchObject({ id: 'p3', status: 'failed', endedT: 2, label: '失败' });
  });

  it('【后置条件】阶段闭合帧上的 rule_deducted：frame.phase 已清零时归到本帧刚闭合的阶段（与 judge.ts phaseNow 同口径）', async () => {
    // 实跑（probe-run1 C26）见过的那一帧：指挥 ack → gate_opened → phase_completed p3 → rule_deducted M01（按秒段闭合）
    // 同一帧，frame.phase 为 null —— 若只看 frame.phase，HUD 扣分行会显示不出阶段。
    const s = mkSession({ step: (body: any) => ({ seq: body.seq, frame: null, done: false, end_reason: null, frames_sub: [
      fr(1, 100, [ev(1, 'phase_entered', { phase: 'p3' }), ev(1, 'gate_held', { phase: 'p3', waypoint: 3 })], 'p3'),
      fr(2, 200, [ev(2, 'gate_opened', { phase: 'p3', waited_s: 1 }), ev(2, 'phase_completed', { phase: 'p3', duration_s: 1 }), ev(2, 'rule_deducted', { rule: 'M01', mode: 'per_second', points: 5, t_start: 1, t_end: 2 })], null as any),
    ] }) });
    await s.create();
    await s.stepOnce();
    const snap = s.snapshot();
    expect(snap.deductions).toEqual([{ rule: 'M01', mode: 'per_second', points: 5, t: 2, tStart: 1, tEnd: 2, phase: 'p3', critical: false, modeLabel: '按秒' }]);
    expect(snap.phases[0]).toMatchObject({ id: 'p3', status: 'completed', endedT: 2 });
    expect(snap.deductedTotal).toBe(5);
    expect(snap.gates[0]).toMatchObject({ status: 'opened', openedT: 2 });
    // 不在闭合帧上的 rule_deducted 仍按 frame.phase 归属（p2 进行中触发 M02 那类）
    const s2 = mkSession({ step: () => ({ frames_sub: [fr(3, 300, [ev(3, 'rule_deducted', { rule: 'M02', mode: 'once', points: 4 })], 'p2')] }) });
    await s2.create();
    await s2.stepOnce();
    expect(s2.snapshot().deductions[0].phase).toBe('p2');
  });

  it('【前置条件】被拒不改状态：非 2xx 抛带 status 的 Error 并计数；网络失败 / 非 JSON 应答抛错留痕；seq 与帧不动', async () => {
    // cmd 409
    const s = mkSession({ cmd: () => ({ __status: 409, error: '控制权由席位 "p2" 持有，席位 "pilot" 不能接管（须持权者先 release）' }) });
    await s.create();
    await expect(s.takeover()).rejects.toMatchObject({ status: 409, message: '控制权由席位 "p2" 持有，席位 "pilot" 不能接管（须持权者先 release）' });
    expect(s.rejected).toBe(1);
    expect(s.cmdCount).toBe(0);
    expect(s.authority).toEqual(AUTH_AUTO);
    expect(s.snapshot().rejectedCommands).toBe(1);
    // step 被服务端拒（非终态 4xx，例如 400 seq 非法）：seq / 帧数不变、status 仍 ready、lastError 留痕；终态 409 见「丢 done 回执」用例
    const s2 = mkSession({ step: () => ({ __status: 400, error: 'seq 应为非负整数' }) });
    await s2.create();
    await expect(s2.stepOnce()).rejects.toMatchObject({ status: 400 });
    expect(s2.seq).toBe(0);
    expect(s2.frames).toHaveLength(1);
    expect(s2.status).toBe('ready');
    expect(s2.lostResponse).toBe(false);
    expect(s2.snapshot().error).toBe('seq 应为非负整数');
    // 网络失败
    const s3 = new (cockpit as any).CockpitSession({ fetchImpl: async () => { throw new Error('ECONNREFUSED'); }, scenarioPath: 'D:/x/s.json' });
    await expect(s3.create()).rejects.toThrow('请求 /session/create 失败: ECONNREFUSED');
    // 2xx 但响应体不是 JSON 对象
    const s4 = new (cockpit as any).CockpitSession({ fetchImpl: async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } }), scenarioPath: 'D:/x/s.json' });
    await expect(s4.create()).rejects.toThrow('请求 /session/create 成功但响应不是 JSON 对象（HTTP 200）');
    const s5 = new (cockpit as any).CockpitSession({ fetchImpl: async () => resp(200, null), scenarioPath: 'D:/x/s.json' });
    await expect(s5.create()).rejects.toThrow('响应不是 JSON 对象');
    // 非 2xx 且响应体非 JSON：错误信息退回 HTTP 状态码
    const s6 = new (cockpit as any).CockpitSession({ fetchImpl: async () => ({ ok: false, status: 503, json: async () => { throw new Error('bad json'); } }), scenarioPath: 'D:/x/s.json' });
    await expect(s6.create()).rejects.toMatchObject({ status: 503, message: 'HTTP 503' });
  });

  it('【后置条件】导出本集：未结束返回 null；结束后 = 页面收到的全部帧逐行 JSON + 末行 manifest（与 frames_sub 逐帧一致）', async () => {
    let k = 0;
    const manifest = { type: 'manifest', scenario_id: 'mission-manual-multirotor', seed: '7', end_reason: 'mission_done', mission_status: 'completed',
      scorecard: { schema: 'scorecard/v1', total_points: 100, final_points: 95, verdict: 'pass', pending_manual: 1 } };
    const srv = fakeServer({ step: (_b, n) => ({
      seq: n, sim_t_s: 0.05 * (n + 1), frame: fr(0.05 * (n + 1), n + 1),
      frames_sub: Array.from({ length: 5 }, () => fr(0.01 * ++k, k, [ev(0.01 * k, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'control', payload: { vx: 1, vy: 0, vz: 0, yaw_rate: 0 } })])),
      done: n === 2, end_reason: n === 2 ? 'mission_done' : null, ...(n === 2 ? { manifest } : {}),
    }) });
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    expect(s.exportEpisodeText()).toBeNull();   // 未建会话
    await s.create();
    expect(s.exportEpisodeText()).toBeNull();   // 刚建会话、没结束
    await s.stepOnce();
    await s.stepOnce();
    expect(s.exportEpisodeText()).toBeNull();   // 跑了两拍还没 done
    const r = await s.stepOnce();
    expect(r.done).toBe(true);
    const text = s.exportEpisodeText();
    expect(typeof text).toBe('string');
    const lines = (text as string).split('\n');
    expect(lines[lines.length - 1]).toBe('');                       // 末尾换行
    lines.pop();
    expect(lines).toHaveLength(17);                                  // frame0 + 3 步 × 5 子步帧 = 16 行 + manifest
    expect(s.frames).toHaveLength(16);
    lines.slice(0, -1).forEach((ln, i) => expect(JSON.parse(ln), `第 ${i + 1} 行应等于收到的第 ${i} 帧`).toEqual(s.frames[i]));
    expect(JSON.parse(lines[lines.length - 1])).toEqual(manifest);
    expect(text).toBe([...s.frames.map((f: any) => JSON.stringify(f)), JSON.stringify(manifest)].join('\n') + '\n');
    // 首行是 create 收到的 frame0，其后是每步 frames_sub 的原顺序
    expect(JSON.parse(lines[0]).sim_t_s).toBe(0);
    expect(JSON.parse(lines[1]).step).toBe(1);
    expect(JSON.parse(lines[15]).step).toBe(15);
    // 结束态快照
    expect(s.snapshot()).toMatchObject({
      status: 'ended', done: true, endReason: 'mission_done', missionStatus: 'completed', seq: 3, frames: 16, authorityLabel: '已结束',
      scorecard: { final_points: 95, total_points: 100, verdict: 'pass', pending_manual: 1 },
    });
    // 结束后再 step / tick 不发请求
    const n0 = srv.calls.length;
    expect(await s.stepOnce()).toBeNull();
    expect(await s.tickOnce({ forward: 1 })).toBeNull();
    expect(srv.calls.length).toBe(n0);
    // done 但没有 manifest：不能导出（残集不给考官席评分）
    const s2 = mkSession({ step: () => ({ frames_sub: [fr(0.01, 1)], done: true, end_reason: 'duration' }) });
    await s2.create();
    await s2.stepOnce();
    expect(s2.done).toBe(true);
    expect(s2.exportEpisodeText()).toBeNull();
  });

  it('【前置条件】tickOnce 在未建会话 / 非 ready 时不发任何请求', async () => {
    let n = 0;
    const s = new (cockpit as any).CockpitSession({ fetchImpl: async () => { n += 1; return resp(500, {}); }, scenarioPath: 'D:/x/s.json' });
    expect(await s.tickOnce({ forward: 1 })).toBeNull();
    expect(n).toBe(0);
    s.status = 'error';
    expect(await s.tickOnce({ forward: 1 })).toBeNull();
    expect(n).toBe(0);
  });
});

// ═════════════ 2027-01-02 审查回修：交还竞态 / seq 重同步 / 恢复入口 / close / 终止帧归属 / 致命项 / 转义 ═════════════

const tickSleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const waitUntil = async (cond: () => boolean, timeoutMs = 2000): Promise<boolean> => {
  const t0 = Date.now();
  for (;;) { if (cond()) return true; if (Date.now() - t0 > timeoutMs) return false; await tickSleep(10); }
};

/** 带状态的仿真服务假件：字段 / 状态机与平台仓 server.ts 同口径（authority、409 带 expected_seq、/close 后 404「未知会话」），可编排在途、丢回执、5xx、终态 */
function simServer() {
  const calls: Array<{ path: string; body?: any; keepalive?: boolean }> = [];
  const s = {
    auth: { mode: 'auto', seat: null as string | null, awaiting_resume: false },
    expectedSeq: 0, done: false, closed: false, nextDone: false, manifest: null as any,
    releaseGate: null as Promise<void> | null, releaseApplied: null as Promise<void> | null, controlGate: null as Promise<void> | null,
    loseNextStepResponse: false, stepFail: 0, stepNetFail: 0, terminalStep: false, closeFail: 0, cmdNetFail: 0,
    frameEvents: [] as any[], framePhase: 'p1' as any,
  };
  const json = (status: number, data: unknown): any => ({ ok: status >= 200 && status < 300, status, json: async () => data });
  const frame = (t: number, step: number, events: any[] = [], phase: any = s.framePhase) => ({ sim_t_s: t, step, seq: 0, pos_enu: [0, 0, 20], quat: [1, 0, 0, 0], vel_e: [0, 0, 0], events, phase });
  const fetchImpl = async (url: string, init: any = {}) => {
    const path = String(url);
    const body = typeof init.body === 'string' ? JSON.parse(init.body) : undefined;
    calls.push({ path: path.replace(/^.*\/session\//, ''), body, keepalive: !!init.keepalive });
    if (path.endsWith('/session/create')) return json(200, { session_id: 'S1', substeps: 5, dt_ctrl_s: 0.05, seed: '1', seats: Array.isArray(body?.seats) ? body.seats : [{ id: 'pilot', role: 'pilot' }, { id: 'commander', role: 'commander' }], authority: { ...s.auth }, frame: frame(0, 0) });
    if (path.endsWith('/close')) {
      if (s.closed) return json(404, { error: '未知会话: S1' });
      if (s.closeFail > 0) { s.closeFail -= 1; return json(500, { error: '落盘失败: EBUSY' }); }
      s.closed = true;
      return json(200, { closed: true, steps: s.expectedSeq, frames: 1 + 5 * s.expectedSeq, end_reason: s.done ? 'mission_done' : null });
    }
    if (s.closed) return json(404, { error: '未知会话: S1' });
    if (path.endsWith('/cmd')) {
      if (s.cmdNetFail > 0) { s.cmdNetFail -= 1; throw new TypeError('Failed to fetch'); }
      if (body.kind === 'release' && s.releaseGate) await s.releaseGate;
      if (body.kind === 'control' && s.controlGate) await s.controlGate;     // control 回执慢（一拍在途）
      if (body.kind === 'control' && s.releaseApplied) await s.releaseApplied;   // 让在途的 release 先落地（复现审查报的竞态）
      if (body.kind === 'takeover') s.auth = { mode: 'manual', seat: body.seat, awaiting_resume: false };
      else if (body.kind === 'release') {
        if (s.auth.mode !== 'manual') return json(409, { error: '未持有控制权，无需交还（release 仅在 takeover 之后有效）' });
        s.auth = { mode: 'auto', seat: body.seat, awaiting_resume: true };
      } else if (body.kind === 'resume') {
        if (!s.auth.awaiting_resume) return json(409, { error: '当前为自动模式且未处于交还待命，无需 resume' });
        s.auth = { ...s.auth, awaiting_resume: false };
      } else if (body.kind === 'control' && s.auth.mode !== 'manual') {
        return json(409, { error: `席位 "${body.seat}" 未持有控制权，control 指令不生效（需先 takeover）` });
      }
      return json(200, { applied: true, seq: 1, sim_step: s.expectedSeq, sim_t_s: 0, authority: { ...s.auth } });
    }
    if (path.endsWith('/step')) {
      if (s.terminalStep) return json(409, { error: '会话已结束（end_reason=mission_done），请调用 /close' });
      if (s.stepNetFail > 0) { s.stepNetFail -= 1; throw new TypeError('Failed to fetch'); }
      if (s.stepFail > 0) { s.stepFail -= 1; return json(500, { error: '内部错误: boom' }); }
      if (body.seq !== s.expectedSeq) return json(409, { error: `seq 不匹配：期望 ${s.expectedSeq}，实际 ${body.seq}`, expected_seq: s.expectedSeq });
      s.expectedSeq += 1;
      const n = s.expectedSeq;
      const evs = s.frameEvents.splice(0);
      const sub = Array.from({ length: 5 }, (_, k) => frame(Number((0.01 * (5 * n - 4 + k)).toFixed(2)), 5 * n - 4 + k, k === 0 ? evs : []));
      const resp: any = { seq: body.seq, sim_t_s: 0.05 * n, frame: null, frames_sub: sub, done: s.nextDone, end_reason: s.nextDone ? 'mission_done' : null };
      if (s.nextDone && s.manifest) { resp.manifest = s.manifest; s.done = true; }
      if (s.loseNextStepResponse) { s.loseNextStepResponse = false; throw new TypeError('Failed to fetch'); }
      return json(200, resp);
    }
    return json(404, { error: 'not found' });
  };
  return { s, calls, fetchImpl };
}

describe('148 操作席页 · 会话健壮性（cockpit-session.js 直接执行）', () => {
  it('【后置条件】close()：keepalive、幂等（重复 / 并发只发一次）、404 视为已释放、失败留 closeError 可重试；快照暴露 closed / closeError', async () => {
    const srv = simServer();
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    expect(s.snapshot()).toMatchObject({ closed: false, closeError: null });
    srv.s.closeFail = 1;
    await expect(s.close()).rejects.toMatchObject({ status: 500 });
    expect(s.closed).toBe(false);
    expect(s.snapshot()).toMatchObject({ closed: false, closeError: '落盘失败: EBUSY' });
    await s.close();
    expect(s.closed).toBe(true);
    expect(s.closeError).toBeNull();
    expect(s.snapshot()).toMatchObject({ closed: true, closeError: null });
    const closeCalls = srv.calls.filter((c) => c.path === 'S1/close');
    expect(closeCalls).toHaveLength(2);
    expect(closeCalls.every((c) => c.keepalive === true)).toBe(true);
    expect(closeCalls.every((c) => c.body && c.body.seq === undefined)).toBe(true);
    await s.close();
    await s.close();
    expect(srv.calls.filter((c) => c.path === 'S1/close')).toHaveLength(2);   // 幂等：已关不再发
    // 并发两次：共用同一在途请求
    const srv2 = simServer();
    const s2 = mkSession({}, { fetchImpl: srv2.fetchImpl });
    await s2.create();
    const [a, b] = await Promise.all([s2.close(), s2.close()]);
    expect(a).toEqual(b);
    expect(srv2.calls.filter((c) => c.path === 'S1/close')).toHaveLength(1);
    expect(s2.snapshot().closed).toBe(true);
    // 服务端已无此会话（404）：视为已释放，不算失败
    const srv3 = simServer();
    const s3 = mkSession({}, { fetchImpl: srv3.fetchImpl });
    await s3.create();
    srv3.s.closed = true;
    await s3.close();
    expect(s3.snapshot()).toMatchObject({ closed: true, closeError: null });
    // 未建会话：直接返回结构化结果，不发请求
    const s4 = new (cockpit as any).CockpitSession({ fetchImpl: async () => { throw new Error('不该发请求'); }, scenarioPath: 'D:/x/s.json' });
    await expect(s4.close()).resolves.toMatchObject({ closed: false, reason: 'no-session' });
  });

  it('【前置条件】网络失败不计入 rejected（HUD 不把掉线说成被拒）；没拿到回执的权属指令把本地控制权标为待确认，再次接管拿到回执后恢复', async () => {
    const srv = simServer();
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    srv.s.cmdNetFail = 1;
    await expect(s.takeover()).rejects.toThrow('请求 /session/S1/cmd 失败: Failed to fetch');
    expect(s.rejected).toBe(0);
    expect(s.networkErrors).toBe(1);
    expect(s.snapshot()).toMatchObject({ rejectedCommands: 0, networkErrors: 1, authorityStale: true, pilotHolding: false });
    expect(s.snapshot().authorityLabel).toContain('控制权待确认');
    const ack = await s.takeover();   // 恢复：重发接管，回执带回 authority
    expect(ack.authority).toEqual({ mode: 'manual', seat: 'pilot', awaiting_resume: false });
    expect(s.snapshot()).toMatchObject({ authorityStale: false, pilotHolding: true, rejectedCommands: 0, networkErrors: 1 });
    expect(s.snapshot().authorityLabel).toBe('人工 · 席位 pilot（本页飞手）');
    // 被服务端拒绝（有状态码）才计入 rejected
    const srv2 = mkSession({ cmd: () => ({ __status: 409, error: '控制权由席位 "p2" 持有' }) });
    await srv2.create();
    await expect(srv2.takeover()).rejects.toMatchObject({ status: 409 });
    expect(srv2.rejected).toBe(1);
    expect(srv2.networkErrors).toBe(0);
  });

  it('【前置条件】控制权指令幂等跳过：已持权再 takeover / 已待命再 release / 未待命 resume 都不发请求（不往时间轴写重复 ext_cmd、不撞 409）', async () => {
    const srv = simServer();
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    await s.takeover();
    const n1 = srv.calls.length;
    const again = await s.takeover();
    expect(again).toMatchObject({ skipped: 'already-holding', applied: false });
    expect(srv.calls.length).toBe(n1);
    await s.release();
    const n2 = srv.calls.length;
    const rel2 = await s.release();
    expect(rel2).toMatchObject({ skipped: 'already-awaiting', applied: false });
    expect(srv.calls.length).toBe(n2);
    expect(s.authority.awaiting_resume).toBe(true);
    await s.resume();
    const n3 = srv.calls.length;
    const res2 = await s.resume();
    expect(res2).toMatchObject({ skipped: 'not-awaiting', applied: false });
    expect(srv.calls.length).toBe(n3);
    expect(srv.calls.filter((c) => c.path === 'S1/cmd').map((c) => c.body.kind)).toEqual(['takeover', 'release', 'resume']);
    expect(s.rejected).toBe(0);
  });

  it('【转移】交还在途时该拍不发 control（等回执 authority 为准）；服务端说已不持权（control 409）时标 stale、照常步进，不把节拍打死', async () => {
    const srv = simServer();
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    await s.takeover();
    let openGate: any; let applied: any;
    srv.s.releaseGate = new Promise<void>((r) => { openGate = r; });
    srv.s.releaseApplied = new Promise<void>((r) => { applied = r; });
    const n0 = srv.calls.length;
    const rel = s.release();
    await tickSleep(5);
    expect(s.snapshot().pilotHolding).toBe(false);        // 在途：不再认为自己是持权飞手
    const tick = s.tickOnce({ forward: 1 });
    await tickSleep(5);
    openGate(); applied();
    await rel; await tick;
    const between = srv.calls.slice(n0);
    expect(between.filter((c) => c.path === 'S1/cmd' && c.body.kind === 'control')).toEqual([]);
    expect(s.rejected).toBe(0);
    expect(s.seq).toBe(1);
    expect(s.authority).toEqual({ mode: 'auto', seat: 'pilot', awaiting_resume: true });
    // control 409（别处改了控制权）：不致命 —— 标 stale、本拍仍 step；重新接管拿回执后恢复发 control
    const srv2 = simServer();
    const s2 = mkSession({}, { fetchImpl: srv2.fetchImpl });
    await s2.create();
    await s2.takeover();
    srv2.s.auth = { mode: 'auto', seat: 'pilot', awaiting_resume: true };   // 服务端已不归本席
    const r = await s2.tickOnce({ forward: 1 });
    expect(r.seq).toBe(0);
    expect(s2.seq).toBe(1);
    expect(s2.rejected).toBe(1);
    expect(s2.snapshot()).toMatchObject({ authorityStale: true, pilotHolding: false, status: 'ready' });
    expect(s2.snapshot().authorityLabel).toContain('控制权待确认');
    await s2.takeover();
    expect(s2.snapshot()).toMatchObject({ authorityStale: false, pilotHolding: true });
    const n = srv2.calls.length;
    await s2.tickOnce({ forward: 1 });
    expect(srv2.calls.slice(n).filter((c) => c.path === 'S1/cmd' && c.body.kind === 'control')).toHaveLength(1);
  });

  it('【转移 · 竞态】一拍在途（control 还没回）时点「交还」：交还排在这一拍之后才发，全程零 409、时间轴顺序 control → release', async () => {
    const srv = simServer();
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    await s.takeover();
    let ctlGate: any;
    srv.s.controlGate = new Promise<void>((r) => { ctlGate = r; });
    const tick = s.tickOnce({ forward: 1 });                    // control 在途
    await tickSleep(5);
    const n0 = srv.calls.length;
    const rel = s.release();                                     // 此时点「交还」
    await tickSleep(10);
    expect(srv.calls.slice(n0).filter((c) => c.path === 'S1/cmd' && c.body.kind === 'release')).toHaveLength(0);   // 串行闸：还没轮到它
    ctlGate();                                                   // control 回来、这一拍 step 完
    await tick;
    await rel;
    expect(s.rejected).toBe(0);
    expect(s.networkErrors).toBe(0);
    expect(s.authority).toEqual({ mode: 'auto', seat: 'pilot', awaiting_resume: true });
    expect(s.seq).toBe(1);
    expect(srv.calls.filter((c) => c.path === 'S1/cmd').map((c) => c.body.kind)).toEqual(['takeover', 'control', 'release']);
    // 同理：交还在途时步进排在它之后（不会出现「step 先到、control 按旧 authority 后到」）
    await s.takeover();
    let relGate: any;
    srv.s.releaseGate = new Promise<void>((r) => { relGate = r; });
    const rel2 = s.release();
    await tickSleep(5);
    const t2 = s.stepOnce();
    await tickSleep(10);
    expect(srv.calls.filter((c) => c.path === 'S1/step')).toHaveLength(1);   // 上一拍的 step 之外没有新 step
    relGate();
    await rel2;
    await t2;
    expect(s.seq).toBe(2);
    expect(s.rejected).toBe(0);
  });

  it('【转移】step 回执丢失后的 seq 错位 409：按回执 expected_seq 重同步并继续；缺帧留痕（recoveries / frameGapSteps）、残集不给导出', async () => {
    const srv = simServer();
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    srv.s.loseNextStepResponse = true;
    await expect(s.stepOnce()).rejects.toThrow('请求 /session/S1/step 失败: Failed to fetch');
    expect(s.seq).toBe(0);
    expect(s.status).toBe('ready');
    expect(s.snapshot()).toMatchObject({ networkErrors: 1, rejectedCommands: 0 });
    srv.s.frameEvents = [{ t: 0.06, type: 'ext_cmd', payload: { seat: 'pilot', role: 'pilot', kind: 'control', payload: { vx: 1, vy: 0, vz: 0, yaw_rate: 0 } } }];
    const resp2 = await s.stepOnce();                      // 409 expected_seq=1 → 重同步 → 重发 seq=1
    expect(resp2.seq).toBe(1);
    expect(s.seq).toBe(2);
    expect(s.recoveries).toEqual([{ kind: 'seq_resync', from: 0, to: 1, simT: 0 }]);
    expect(s.snapshot()).toMatchObject({ frameGapSteps: 1, exportIntact: false, frames: 6, status: 'ready' });
    expect(srv.calls.filter((c) => c.path === 'S1/step').map((c) => c.body.seq)).toEqual([0, 0, 1]);
    expect(s.rejected).toBe(0);                            // 409 是协议层重同步，不是「被拒指令」
    // 结束：缺帧的集不完整 —— done 仍到达，但拒绝导出并写明原因（不静默吞错）
    srv.s.nextDone = true;
    srv.s.manifest = { type: 'manifest', scenario_id: 'x', mission_status: 'completed' };
    await s.stepOnce();
    expect(s.done).toBe(true);
    expect(s.exportEpisodeText()).toBeNull();
    expect(s.snapshot().exportIntact).toBe(false);
    expect(s.lastError).toMatch(/缺 1 步/);
    // 409 但 expected_seq 等于本地 seq（重发也救不了）→ 原样抛出，不死循环
    const sBad = new (cockpit as any).CockpitSession({ fetchImpl: async (url: string) => (String(url).endsWith('/create') ? resp(200, { session_id: 'S1', frame: frame0(), authority: AUTH_AUTO }) : resp(409, { error: 'seq 不匹配：期望 0，实际 0', expected_seq: 0 })), scenarioPath: 'D:/x/s.json' });
    await sBad.create();
    await expect(sBad.stepOnce()).rejects.toMatchObject({ status: 409 });
    expect(sBad.recoveries).toEqual([]);
    expect(sBad.seq).toBe(0);
  });

  it('【转移】step 409 且无 expected_seq（服务端已结束 / 会话不存在）+ 本页没收到 done 回执 → 判残集：ended、lostResponse、不可导出、留错误信息', async () => {
    const srv = simServer();
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    srv.s.terminalStep = true;
    expect(await s.stepOnce()).toBeNull();
    expect(s.snapshot()).toMatchObject({ status: 'ended', done: false, lostResponse: true, endReason: 'lost_response', exportIntact: true });
    expect(s.manifest).toBeNull();
    expect(s.exportEpisodeText()).toBeNull();
    expect(s.lastError).toContain('会话已结束');
    expect(s.seq).toBe(0);
    // 已结束态：tickOnce 不再发请求
    const n = srv.calls.length;
    expect(await s.tickOnce({ forward: 1 })).toBeNull();
    expect(srv.calls.length).toBe(n);
  });

  it('【后置条件】终止帧上 judge.finish() 闭合的按秒违规段：无 phase_* 甚至无 frame.phase 时归到「最后活跃阶段」，done 后以评分卡 deductions[].phase 回填；critical 取自规则 / 评分卡 items', async () => {
    const card = { schema: 'scorecard/v1', items: [{ rule_id: 'M01', critical: false }, { rule_id: 'K9', critical: true }], deductions: [{ seq: 1, rule_id: 'M01', t_s: 1, t_start: 1, t_end: 2, points: 5, mode: 'per_second', phase: 'p3', evidence: {} }] };
    // 会话甲：p3 活跃 → 终止帧（frame.phase 为 null + 无 phase_* 事件）上发 rule_deducted → 归 p3；这一步不带 manifest（评分卡还没到）
    const stepsA: any[] = [
      { frames: [fr(1, 100, [ev(1, 'phase_entered', { phase: 'p3' })], 'p3')], done: false },
      { frames: [fr(2, 200, [ev(2, 'rule_deducted', { rule: 'M01', mode: 'per_second', points: 5, t_start: 1, t_end: 2 }), ev(2, 'rule_deducted', { rule: 'K9', mode: 'once', points: 100 })], null as any)], done: true },
    ];
    const a = mkSession({ step: (_b: any, n: number) => ({ seq: n, frames_sub: stepsA[n].frames, done: stepsA[n].done, end_reason: stepsA[n].done ? 'duration_cap' : null }) });
    await a.create();
    await a.stepOnce();
    await a.stepOnce();
    expect(a.latest.phase).toBeNull();
    let d = a.snapshot().deductions;
    expect(d.map((x: any) => [x.rule, x.phase, x.critical])).toEqual([['M01', 'p3', false], ['K9', 'p3', false]]);
    a.manifest = { type: 'manifest', scorecard: card };
    a._applyScorecard();
    d = a.snapshot().deductions;
    expect(d.map((x: any) => [x.rule, x.phase, x.critical])).toEqual([['M01', 'p3', false], ['K9', 'p3', true]]);
    // 会话乙：首帧就没有 phase、一上来就是终止帧（duration_cap）→ 事件侧 phase:null，done 时由评分卡 deductions[].phase 回填为 p3
    const b = mkSession({
      create: () => ({ session_id: 'S1', substeps: 5, dt_ctrl_s: 0.05, authority: AUTH_AUTO, frame: { ...frame0(), phase: null } }),
      step: () => ({ seq: 0, frames_sub: [fr(2, 200, [ev(2, 'rule_deducted', { rule: 'M01', mode: 'per_second', points: 5, t_start: 1, t_end: 2 })], null as any)], done: true, end_reason: 'duration_cap', manifest: { type: 'manifest', scenario_id: 'x', scorecard: card } }),
    });
    await b.create();
    await b.stepOnce();
    expect(b.snapshot().deductions).toEqual([{ rule: 'M01', mode: 'per_second', points: 5, t: 2, tStart: 1, tEnd: 2, phase: 'p3', critical: false, modeLabel: '按秒' }]);
    // 对照：同样一帧但评分卡里对不上（规则号不同）→ 不乱认阶段，留 null
    const c0 = mkSession({
      create: () => ({ session_id: 'S1', substeps: 5, dt_ctrl_s: 0.05, authority: AUTH_AUTO, frame: { ...frame0(), phase: null } }),
      step: () => ({ seq: 0, frames_sub: [fr(2, 200, [ev(2, 'rule_deducted', { rule: 'ZZZ', mode: 'per_second', points: 5, t_start: 1, t_end: 2 })], null as any)], done: true, end_reason: 'duration_cap', manifest: { type: 'manifest', scenario_id: 'x', scorecard: card } }),
    });
    await c0.create();
    await c0.stepOnce();
    expect(c0.snapshot().deductions[0].phase).toBeNull();
    // 规则先行注入（页面读到 rubric 后 setCriticalRules）：扣分一出现就带 critical
    const c = mkSession({ step: () => ({ seq: 0, frames_sub: [fr(2, 200, [ev(2, 'rule_deducted', { rule: 'K9', mode: 'once', points: 100 })], 'p2')], done: false }) });
    await c.create();
    c.setCriticalRules(['K9', 42, null]);
    await c.stepOnce();
    expect(c.snapshot().deductions[0]).toMatchObject({ rule: 'K9', critical: true, phase: 'p2' });
  });
});

describe('148 操作席页 · 页面节拍 / 恢复入口 / 关会话 / 渲染转义（抽出内联脚本执行）', () => {
  const SEARCH = '?simUrl=http://sim.test&scenario=D:/x/s.json';

  it('【转移 · 竞态】持权中点「交还」、release 在途时同拍节拍不发 control → 不撞 409、节拍不停、步进照常、控制权以回执为准', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      expect(page.intervals()).toBe(0);
      await page.hook.takeover();
      expect(page.hook.state.pilotHolding).toBe(true);
      let openGate: any; let applied: any;
      srv.s.releaseGate = new Promise<void>((r) => { openGate = r; });
      srv.s.releaseApplied = new Promise<void>((r) => { applied = r; });
      const n0 = srv.calls.length;
      const rel = page.hook.release();
      const tick = page.hook.tick();
      await tickSleep(25);
      openGate(); applied();
      await rel; await tick;
      const between = srv.calls.slice(n0);
      expect(between.filter((c) => c.path === 'S1/cmd' && c.body.kind === 'control')).toEqual([]);
      const st = page.hook.state;
      expect(st.rejectedCommands).toBe(0);
      expect(st.status).toBe('ready');
      expect(st.done).toBe(false);
      expect(st.seq).toBe(1);                                   // step 仍推进
      expect(st.frames).toBe(6);
      expect(st.authority).toEqual({ mode: 'auto', seat: 'pilot', awaiting_resume: true });
      expect(st.authorityLabel).toBe('交还待命（原地悬停）');
      expect(page.el('statusText').textContent).toContain('交还 ✓');
      expect(page.el('statusText').classList.err).toBeUndefined();
      expect(page.intervalLog).toEqual(['start', 'stop']);      // 节拍没有被错误停掉：只有测试自己 stop 的一次
    });
  });

  it('【转移 · 恢复】step 回执丢失 → seq 错位 409 → 按 expected_seq 重同步续跑；缺帧留痕并在结束态禁导出、写明原因', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      srv.s.loseNextStepResponse = true;
      const r1 = await page.hook.tick();
      expect(r1).toBeNull();
      let st = page.hook.state;
      expect(st.status).toBe('ready');
      expect(st.seq).toBe(0);
      expect(st.rejectedCommands).toBe(0);
      expect(page.el('statusText').textContent).toContain('失败');
      expect(page.intervalLog).toEqual(['start', 'stop']);      // 网络错 1 次：不擅自停节拍
      const r2 = await page.hook.tick();
      expect(r2).not.toBeNull();
      st = page.hook.state;
      expect(st.seq).toBe(2);
      expect(st.recoveries).toEqual([{ kind: 'seq_resync', from: 0, to: 1, simT: 0 }]);
      expect(st.frameGapSteps).toBe(1);
      expect(st.frames).toBe(6);
      expect(st.exportIntact).toBe(false);
      expect(srv.calls.filter((c) => c.path === 'S1/step').map((c) => c.body.seq)).toEqual([0, 0, 1]);
      srv.s.nextDone = true;
      srv.s.manifest = { type: 'manifest', scenario_id: 'x', mission_status: 'completed', scorecard: { schema: 'scorecard/v1', final_points: 100, total_points: 100, verdict: 'pass', pending_manual: 0 } };
      await page.hook.tick();
      st = page.hook.state;
      expect(st.done).toBe(true);
      expect(await waitUntil(() => page.hook.state.closed === true)).toBe(true);   // done 后自动 close（异步）
      expect(page.hook.state.exportIntact).toBe(false);
      expect(page.hook.exportText()).toBeNull();                // 缺帧残集不给考官席
      expect(page.el('btnExport').disabled).toBe(true);
      expect(page.el('statusText').textContent).toMatch(/缺 1 步|未收到/);
      expect(page.el('resultLine').textContent).toMatch(/不完整|缺 1 步/);
    });
  });

  it('【转移 · 恢复】服务端 500 立即停节拍照常留会话；「恢复步进」按钮把节拍续上；网络错连续 3 次才停；恢复后按钮置灰', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      expect(page.intervals()).toBe(1);
      srv.s.stepFail = 1;
      await page.hook.tick();
      expect(page.intervals()).toBe(0);
      expect(page.hook.state.status).toBe('ready');
      expect(page.el('btnResumeTick').disabled).toBe(false);
      expect(page.el('statusText').textContent).toContain('恢复步进');
      page.el('btnResumeTick').click();
      expect(page.intervals()).toBe(1);
      expect(page.el('btnResumeTick').disabled).toBe(true);
      expect(page.el('statusText').textContent).toContain('已恢复');
      await page.hook.tick();
      expect(page.hook.state.seq).toBe(1);
      await page.hook.tick();
      expect(page.hook.state.seq).toBe(2);
      // 网络错：1、2 次不停；第 3 次停
      srv.s.stepNetFail = 3;
      await page.hook.tick();
      expect(page.intervals()).toBe(1);
      await page.hook.tick();
      expect(page.intervals()).toBe(1);
      await page.hook.tick();
      expect(page.intervals()).toBe(0);
      expect(page.el('btnResumeTick').disabled).toBe(false);
      expect(page.hook.state.status).toBe('ready');
      page.el('btnResumeTick').click();
      expect(page.intervals()).toBe(1);
      await page.hook.tick();
      expect(page.hook.state.seq).toBe(3);
    });
  });

  it('【后置条件】done 后页面自行 POST /session/:id/close（keepalive、只发一次、state.closed=true）；「开始任务」重新可用并能开新会话', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      expect(page.el('btnStart').disabled).toBe(true);
      srv.s.nextDone = true;
      srv.s.manifest = { type: 'manifest', scenario_id: 'm', mission_status: 'completed', scorecard: { schema: 'scorecard/v1', final_points: 100, total_points: 100, verdict: 'pass', pending_manual: 0 } };
      await page.hook.tick();
      expect(await waitUntil(() => page.hook.state.closed === true)).toBe(true);
      const closes = srv.calls.filter((c) => c.path === 'S1/close');
      expect(closes).toHaveLength(1);
      expect(closes[0].keepalive).toBe(true);
      expect(page.hook.state).toMatchObject({ done: true, closed: true, closeError: null, status: 'ended' });
      expect(page.intervals()).toBe(0);
      expect(page.hook.exportText()).not.toBeNull();
      expect(page.el('btnExport').disabled).toBe(false);
      await page.hook.close();                                  // 幂等：已关不再发
      expect(srv.calls.filter((c) => c.path === 'S1/close')).toHaveLength(1);
      // 结束并释放后：开始按钮重新可用，可开新会话并续上新节拍
      expect(page.el('btnStart').disabled).toBe(false);
      const s2 = await page.hook.start();
      expect(srv.calls.filter((c) => c.path === 'create')).toHaveLength(2);
      expect(s2.sessionId).toBe('S1');
      expect(page.intervals()).toBe(1);
      expect(page.hook.state.done).toBe(false);
      page.hook.setAuto(false);
    });
  });

  it('【后置条件】pagehide 兜底 close（未结束的会话也关、keepalive）；close 失败留 closeError 且可重试', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      expect(srv.calls.some((c) => c.path === 'S1/close')).toBe(false);
      page.dispatch('pagehide');
      expect(await waitUntil(() => page.hook.state.closed === true)).toBe(true);
      const closes = srv.calls.filter((c) => c.path === 'S1/close');
      expect(closes).toHaveLength(1);
      expect(closes[0].keepalive).toBe(true);
      expect(srv.s.closed).toBe(true);                          // 服务端 sessions.delete：再 close 404
      expect(await page.hook.close()).toBe(true);              // 幂等：已释放，直接返回 true 不再发请求
      expect(srv.calls.filter((c) => c.path === 'S1/close')).toHaveLength(1);
    });
    // close 失败：不假装已释放，写明原因；重试成功
    const srv2 = simServer();
    await withFakeFetch(srv2.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv2.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      srv2.s.nextDone = true;
      srv2.s.manifest = { type: 'manifest', scenario_id: 'm' };
      srv2.s.closeFail = 1;
      await page.hook.tick();
      expect(await waitUntil(() => page.hook.state.closeError !== null)).toBe(true);
      expect(page.hook.state).toMatchObject({ done: true, closed: false, closeError: '落盘失败: EBUSY' });
      expect(page.el('statusText').textContent).toContain('会话释放失败');
      expect(page.el('statusText').textContent).toContain('重试');
      expect(page.el('btnClose').disabled).toBe(false);       // 失败后「释放会话」可点重试
      await page.hook.close();
      expect(page.hook.state).toMatchObject({ closed: true, closeError: null });
      expect(srv2.calls.filter((c) => c.path === 'S1/close')).toHaveLength(2);
      expect(page.el('statusText').textContent).toContain('会话已释放');
    });
  });

  it('【转移】step 409 无 expected_seq（服务端已结束，回执丢失）：页面判残集、停节拍、写明原因、不导出，并释放会话', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      srv.s.terminalStep = true;
      await page.hook.tick();
      expect(page.intervals()).toBe(0);
      expect(page.hook.state).toMatchObject({ status: 'ended', done: false, lostResponse: true });
      expect(page.el('statusText').textContent).toMatch(/结束回执|无法导出|不完整/);
      expect(page.hook.exportText()).toBeNull();
      expect(page.el('btnExport').disabled).toBe(true);
      expect(await waitUntil(() => page.hook.state.closed === true)).toBe(true);
      expect(srv.calls.filter((c) => c.path === 'S1/close')).toHaveLength(1);
      expect(page.el('btnStart').disabled).toBe(false);
    });
  });

  it('【转移】连点「交还」/「接管」：第二下不发请求、不撞 409、不覆盖状态行；HUD 不把网络失败算成「被拒」', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      // 网络失败：不计入「被拒」，HUD 不显示被拒；标控制权待确认，再点接管恢复
      srv.s.cmdNetFail = 1;
      await page.hook.takeover();
      expect(page.hook.state.rejectedCommands).toBe(0);
      expect(page.hook.state.networkErrors).toBe(1);
      expect(page.hook.state.authorityStale).toBe(true);
      expect(page.el('hudFrames').textContent).not.toContain('被拒');
      expect(page.el('statusText').textContent).toContain('未拿到回执');
      await page.hook.takeover();                               // 恢复
      expect(page.hook.state).toMatchObject({ authorityStale: false, pilotHolding: true });
      expect(page.hook.state.rejectedCommands).toBe(0);
      // 连点交还：两下并发，只发一次 release
      const n0 = srv.calls.length;
      const [a, b] = await Promise.all([page.hook.release(), page.hook.release()]);
      expect(srv.calls.slice(n0).filter((c) => c.path === 'S1/cmd' && c.body.kind === 'release')).toHaveLength(1);
      expect(a).toBeTruthy(); expect(b).toBeTruthy();
      expect(page.hook.state.rejectedCommands).toBe(0);
      expect(page.el('statusText').textContent).toContain('交还 ✓');
      expect(page.el('statusText').textContent).not.toContain('交还被拒');
      expect(page.el('statusText').classList.err).toBeUndefined();
      expect(page.hook.state.authority.awaiting_resume).toBe(true);
      const n1 = srv.calls.length;
      await page.hook.release();                                // 已待命再点：直接跳过
      expect(srv.calls.length).toBe(n1);
    });
  });

  it('【后置条件】渲染转义：服务端事件 / 帧里的恶意字符串经 HUD 各 innerHTML 后全部实体化（无原样标签 / 事件属性）', async () => {
    const EVIL = '<img src=x onerror=alert(1)>';
    const EVIL2 = '"><svg onload=alert(1)>';
    const srv = simServer();
    srv.s.framePhase = EVIL;
    srv.s.frameEvents = [
      { t: 0.05, type: 'phase_entered', payload: { phase: EVIL } },
      { t: 0.05, type: 'rule_deducted', payload: { rule: EVIL, mode: EVIL2, points: 4 } },
      { t: 0.05, type: 'gate_held', payload: { phase: 'p3', waypoint: EVIL2 } },
      { t: 0.05, type: 'gate_opened', payload: { phase: 'p3', waited_s: EVIL2 } },
      { t: 0.05, type: 'ext_cmd', payload: { seat: EVIL, role: 'pilot', kind: 'control', payload: { vx: EVIL, vy: EVIL2, vz: 0, yaw_rate: 0 } } },
      { t: 0.05, type: 'ext_cmd', payload: { seat: EVIL, role: 'pilot', kind: EVIL2, payload: { note: EVIL } } },
    ];
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      await page.hook.tick();
      for (const id of ['phaseList', 'gateState', 'dedList', 'timeline', 'resultLine']) {
        expect(rawLeaks(page.record[id] || ''), `#${id} 出现未转义内容：${(page.record[id] || '').slice(0, 160)}`).toEqual([]);
      }
      // 内容确实上了屏（不是靠不渲染来「通过」）
      expect(page.record.phaseList).toContain('&lt;img src=x onerror=alert(1)&gt;');
      expect(page.record.dedList).toContain('&lt;img');
      expect(page.record.timeline).toContain('ext_cmd');
    });
  });

  it('【状态】致命项红标不写死规则号：取自规则里的 critical（spec 的 rubric_ref 规则 / done 后评分卡 items 回填）', async () => {
    const specUrl = 'http://spec.test/scn/examples/mission.json';
    const rubricUrl = 'http://spec.test/scn/examples/rubrics/r.json';
    const srv = simServer();
    const fetchImpl = async (url: string, init: any) => {
      const u = String(url);
      if (u === specUrl) return { ok: true, status: 200, json: async () => ({ scenario_id: 'x', origin: { lon: 114.39, lat: 30.5, alt_m: 35 }, waypoints: [], mission: { mission_id: 'm', phases: [{ id: 'p1', title: '一' }] }, rubric_ref: 'rubrics/r.json' }) };
      if (u === rubricUrl) return { ok: true, status: 200, json: async () => ({ schema: 'rubric/v1', items: [{ id: 'K7', critical: true }, { id: 'M02' }] }) };
      return srv.fetchImpl(u, init);
    };
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: `${SEARCH}&spec=${encodeURIComponent(specUrl)}`, fetchImpl });
      await tickSleep(10);                                      // 等启动模板的 fetchSpec / 规则表两次异步读完（真页面里它们在 autostart 之前完成）
      await page.hook.start();
      page.hook.setAuto(false);
      srv.s.frameEvents = [
        { t: 0.05, type: 'rule_deducted', payload: { rule: 'K7', mode: 'once', points: 100 } },
        { t: 0.05, type: 'rule_deducted', payload: { rule: 'M04', mode: 'once', points: 1 } },
      ];
      await page.hook.tick();
      expect(page.hook.state.deductions.map((d: any) => [d.rule, d.critical])).toEqual([['K7', true], ['M04', false]]);
      expect(page.record.dedList).toContain('class="ded crit">K7');
      expect(page.record.dedList).toContain('class="ded">M04');
    });
    // 没有 rubric（如 spec 走 data: URL）时：done 后以 manifest.scorecard.items 的 critical 回填
    const srv2 = simServer();
    await withFakeFetch(srv2.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH, fetchImpl: srv2.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      srv2.s.frameEvents = [{ t: 0.05, type: 'rule_deducted', payload: { rule: 'K7', mode: 'once', points: 100 } }];
      await page.hook.tick();
      expect(page.record.dedList).toContain('class="ded">K7');
      srv2.s.nextDone = true;
      srv2.s.manifest = { type: 'manifest', scenario_id: 'x', scorecard: { schema: 'scorecard/v1', items: [{ rule_id: 'K7', critical: true }], deductions: [{ rule_id: 'K7', t_s: 0.05, points: 100, mode: 'once', phase: 'p1' }], phases: [], manual: [] } };
      await page.hook.tick();
      expect(page.hook.state.deductions[0]).toMatchObject({ rule: 'K7', critical: true, phase: 'p1' });
      expect(page.record.dedList).toContain('class="ded crit">K7');
    });
    // 页面源码里不再有写死的规则号判断
    expect(html).not.toMatch(/rule\s*===\s*['"]M\d+['"]/);
    expect(html).toContain("const cls = d.critical ? ' crit' : '';");
  });
});

describe('示例页 HTML 插值静态守卫（M4 两页：innerHTML 模板里带「对象.字段」的插值必须整体包 esc()/num()/fmtT()/numOr()）', () => {
  it('148 操作席页：无未转义的字段插值', () => {
    expect(rawHtmlInterpolations(moduleScript(`public/examples/${COCKPIT_PAGE}`))).toEqual([]);
  });
  it('149 考官席页：无未转义的字段插值', () => {
    expect(rawHtmlInterpolations(moduleScript(`public/examples/${EXAMINER_PAGE}`))).toEqual([]);
  });
  it('自检：守卫能抓住直插字段 / 属性逃逸，放行 esc()/num()/fmtT()/字面量', () => {
    const bad = 'el.innerHTML = `<div class="mcard" data-p="${m.rule_id}"><input max="${m.points}"><b>${card.final_points}</b><td>${it.points_deducted}</td><td>${x.open ? "y" : "z"}</td></div>`;';
    expect(rawHtmlInterpolations(bad)).toEqual(['m.rule_id', 'm.points', 'card.final_points', 'it.points_deducted', 'x.open ? "y" : "z"']);
    const good = 'el.innerHTML = `<div class="${esc(cls)}" title="${esc(k)}">${num(card.final_points)}${fmtT(gt.heldT)}${open ? \'a\' : \'b\'}${esc(PHASE_LABEL[p.status] || \'\')}</div>`; // `<b>${raw.thing}</b>` 注释里不算';
    expect(rawHtmlInterpolations(good)).toEqual([]);
  });
});


// ═════════════ 2027-01-02 M5 多席位联练：联练加入模式（只订阅实时流）+ 驾驶页联练邀请 ═════════════

/** 假 EventSource：记 URL、按事件名挂监听，测试手动 emit（事件名与平台仓 server.ts /session/:id/live 一致）；fail(terminal) 模拟断线 / 终态失败 */
class FakeEventSource {
  static instances: FakeEventSource[] = [];
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSED = 2;
  url: string;
  readyState = 0;
  closed = 0;
  listeners = new Map<string, Array<(ev: any) => void>>();
  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }
  addEventListener(type: string, fn: (ev: any) => void) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type)!.push(fn);
  }
  emit(type: string, data: unknown) {
    if (this.readyState === 2) return;   // close() 之后浏览器不再派发事件
    this.readyState = 1;
    for (const fn of this.listeners.get(type) || []) fn({ data: JSON.stringify(data) });
  }
  fail(terminal: boolean) {
    this.readyState = terminal ? 2 : 0;
    for (const fn of this.listeners.get('error') || []) fn({});
  }
  close() {
    this.closed += 1;
    this.readyState = 2;
  }
}
const AUTH = (mode: string, seat: string | null = null, awaiting = false) => ({ mode, seat, awaiting_resume: awaiting });
const SEATS4 = [{ id: 'pilot', role: 'pilot' }, { id: 'commander', role: 'commander' }, { id: 'examiner', role: 'examiner' }, { id: 'observer', role: 'observer' }];
const liveFrame = (step: number, events: any[] = [], phase: any = 'p1'): any => ({
  sim_t_s: Number((0.01 * step).toFixed(2)), step, seq: 0, pos_enu: [0, 0, 20], quat: [1, 0, 0, 0], vel_e: [0, 0, 0], events, phase,
});
/** 平台仓 liveManualSessionRoute 的 hello 载荷（字段逐个同口径） */
const helloMsg = (over: any = {}): any => ({
  session_id: 'S1', seat: 'commander', role: 'commander', scenario_id: 'mission-manual-multirotor', scenario_sha256: 'abc', seed: '1',
  control_hz: 20, substeps: 5, dt_ctrl_s: 0.05, cmd_schema: 'cmdlog/v2', seats: SEATS4, expected_seq: 0, frames: 1, done: false,
  end_reason: null, authority: AUTH('auto'), ...over,
});
function mkLive(seat = 'commander', script: FakeScript = {}) {
  const srv = fakeServer(script);
  const s: any = new (cockpit as any).CockpitSession({ fetchImpl: srv.fetchImpl, simUrl: 'http://sim.test', scenarioPath: 'D:/x/s.json', eventSourceImpl: FakeEventSource });
  const url = s.attachLive({ sessionId: 'S1', seat });
  const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
  return { s, srv, es, url };
}

describe('148 操作席页 · M5 联练加入（cockpit-session.js：假 EventSource 驱动实时流）', () => {
  it('【前置条件】attachLive：连 GET /session/:id/live?seat=…（URL 编码）、进入 connecting、不发任何 HTTP；缺会话 ID / 席位 / 无 EventSource 时明确报错且不改模式', () => {
    const { s, srv, es, url } = mkLive('commander');
    expect(es.url).toBe('http://sim.test/session/S1/live?seat=commander');
    expect(url).toBe('http://sim.test/session/S1/live?seat=commander');
    expect(s.snapshot()).toMatchObject({ mode: 'live', seat: 'commander', liveState: 'connecting', liveError: null, status: 'idle', pilotHolding: false, expectedSeqAtHello: null });
    expect(srv.calls).toHaveLength(0);
    expect(mkLive('cmd 2').es.url).toBe('http://sim.test/session/S1/live?seat=cmd%202');
    const bare: any = new (cockpit as any).CockpitSession({ fetchImpl: async () => { throw new Error('不应联网'); }, simUrl: 'http://sim.test', eventSourceImpl: null });
    expect(() => bare.attachLive({ sessionId: '', seat: 'commander' })).toThrow(/会话 ID/);
    expect(() => bare.attachLive({ sessionId: 'S1', seat: '' })).toThrow(/席位/);
    expect(() => bare.attachLive({ sessionId: 'S1', seat: 'commander' })).toThrow(/EventSource/);
    expect(bare.snapshot()).toMatchObject({ mode: 'driver', liveState: null });
  });

  it('【转移】hello 整体重建本页状态（席位 / 角色 / 进度 / authority / 控制权标签）；掉线重连再来一次 hello + 全量回放以回放为准、不叠加', () => {
    const { s, es } = mkLive('commander');
    es.emit('hello', helloMsg({ expected_seq: 3, frames: 16, authority: AUTH('manual', 'pilot') }));
    es.emit('frame', liveFrame(0));
    es.emit('frame', liveFrame(1, [ev(0.01, 'phase_entered', { phase: 'p1' })]));
    es.emit('frame', liveFrame(2));
    expect(s.snapshot()).toMatchObject({
      mode: 'live', seat: 'commander', role: 'commander', liveState: 'live', status: 'ready', expectedSeqAtHello: 3, hellos: 1, frames: 3, seq: 3,
      authorityLabel: '人工 · 席位 pilot（他席持权）', pilotHolding: false, done: false, exportIntact: true,
    });
    expect(s.snapshot().phases).toEqual([{ id: 'p1', status: 'active', enteredT: 0.01, endedT: null, durationS: null, label: '进行中' }]);
    // 掉线 → 浏览器自动重连中（CONNECTING）；随后新 hello + 从 frame0 起的全量回放（此刻驱动方已到第 7 步）
    es.fail(false);
    expect(s.snapshot()).toMatchObject({ liveState: 'live', liveReconnecting: true });
    es.emit('hello', helloMsg({ expected_seq: 7, frames: 36, authority: AUTH('manual', 'pilot') }));
    expect(s.snapshot()).toMatchObject({ liveState: 'live', liveReconnecting: false, expectedSeqAtHello: 7, hellos: 2, frames: 0, seq: 7 });
    es.emit('frame', liveFrame(0));
    es.emit('frame', liveFrame(1, [ev(0.01, 'phase_entered', { phase: 'p1' })]));
    const snap = s.snapshot();
    expect(snap).toMatchObject({ frames: 2, seq: 7, hellos: 2 });
    expect(snap.phases).toHaveLength(1);              // 重建而非叠加
    expect(snap.timeline).toEqual([]);
    expect(s.exportEpisodeText()).toBeNull();         // 未结束不给导出
    expect(s.done).toBe(false);
  });

  it('【后置条件】done：ended + manifest + 评分卡回填（critical / 终止帧扣分阶段）；导出 = frame0 + 全部帧 + manifest 逐字节', () => {
    const { s, es } = mkLive('examiner');
    const frames = [
      liveFrame(0, [], null),
      liveFrame(1, [ev(0.01, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.01, 'control_authority', { seat: 'pilot', mode: 'manual' })], null),
      liveFrame(2, [], null),
      liveFrame(3, [ev(0.03, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'control', payload: { vx: 1, vy: 0, vz: 0, yaw_rate: 0 } })], null),
      liveFrame(4, [], null),
      liveFrame(5, [ev(0.05, 'rule_deducted', { rule: 'M04', mode: 'once', points: 100 })], null),
    ];
    const manifest = {
      type: 'manifest', scenario_id: 'mission-manual-multirotor', mission_status: 'failed',
      scorecard: {
        schema: 'scorecard/v1', final_points: 0, total_points: 100, verdict: 'fail', pending_manual: 0,
        items: [{ rule_id: 'M04', critical: true, points_deducted: 100 }],
        deductions: [{ rule_id: 'M04', points: 100, t_s: 0.05, phase: 'p3' }],
      },
    };
    es.emit('hello', helloMsg({ seat: 'examiner', role: 'examiner', done: true, frames: 6, expected_seq: 1, end_reason: 'mission_failed', authority: AUTH('manual', 'pilot') }));
    for (const f of frames) es.emit('frame', f);
    expect(s.exportEpisodeText()).toBeNull();         // 帧齐但 done 未到：manifest 还没有
    expect(s.snapshot()).toMatchObject({ liveState: 'live', done: false });
    es.emit('done', { seq: 1, end_reason: 'mission_failed', manifest });
    expect(s.snapshot()).toMatchObject({ status: 'ended', done: true, endReason: 'mission_failed', missionStatus: 'failed', liveState: 'done', exportIntact: true, liveError: null });
    // 终止帧上的 rule_deducted（帧内无 phase、无 phase_* 事件）：done 后以评分卡 deductions[].phase 回填、critical 取评分卡 items
    expect(s.snapshot().deductions).toEqual([{ rule: 'M04', mode: 'once', points: 100, t: 0.05, tStart: undefined, tEnd: undefined, phase: 'p3', critical: true, modeLabel: '首次即扣' }]);
    expect(s.snapshot().timeline.map((r: any) => r.kind)).toEqual(['takeover', 'control_authority', 'control']);
    const text = s.exportEpisodeText();
    expect(text).toBe([...frames.map((f: any) => JSON.stringify(f)), JSON.stringify(manifest)].join('\n') + '\n');
    expect(text!.split('\n').filter((x) => x.length > 0)).toHaveLength(7);
  });

  it('【前置条件】实时流缺帧（step 跳号）→ 记 frameGapSteps、exportIntact=false；结束后也不给导出并写明原因', () => {
    const { s, es } = mkLive('commander');
    es.emit('hello', helloMsg());
    es.emit('frame', liveFrame(0));
    es.emit('frame', liveFrame(1));
    es.emit('frame', liveFrame(4));                   // 2、3 没收到
    es.emit('frame', liveFrame(5));
    es.emit('done', { seq: 1, end_reason: 'mission_done', manifest: { type: 'manifest', scenario_id: 'm' } });
    expect(s.snapshot()).toMatchObject({ done: true, frameGapSteps: 2, exportIntact: false, liveState: 'done' });
    expect(s.exportEpisodeText()).toBeNull();
    expect(s.snapshot().error).toMatch(/帧序不连续/);
  });

  it('【后置条件】closed：服务端释放会话 → closedByServer、主动 close() EventSource（不自动重连撞 404）、之后事件一律忽略；联练页从不 POST /close', async () => {
    const { s, srv, es } = mkLive('commander');
    es.emit('hello', helloMsg());
    es.emit('frame', liveFrame(0));
    expect(es.closed).toBe(0);
    es.emit('closed', { closed: true, steps: 12, frames: 61, end_reason: 'mission_done' });
    expect(s.snapshot()).toMatchObject({ liveState: 'closed', closedByServer: true, status: 'ended', done: false });
    expect(es.closed).toBe(1);
    for (const fn of es.listeners.get('frame') || []) fn({ data: JSON.stringify(liveFrame(1)) });
    for (const fn of es.listeners.get('done') || []) fn({ data: JSON.stringify({ seq: 12, end_reason: 'mission_done', manifest: { type: 'manifest' } }) });
    expect(s.frames.length).toBe(1);
    expect(s.done).toBe(false);
    expect(s.exportEpisodeText()).toBeNull();
    expect(await s.close()).toEqual({ closed: false, reason: 'live-readonly', closedByServer: true });
    s.detachLive();
    await expect(s.tickOnce({ forward: 1 })).resolves.toBeNull();   // 不做任何事、也不会打断 ES 重连
    expect(srv.calls).toHaveLength(0);                // 零 HTTP：联练页从不 /close、从不 /cmd、从不 /step
  });

  it('【不变量】角色门控：只有指挥席的加入页能发 resume / ack（席位 = 本页 seat）；飞手 / 考官 / 观察席的加入页任何指令都不发请求；联练页不步进不建会话', async () => {
    const script: FakeScript = { cmd: (body) => ({ applied: true, seq: 1, sim_step: 3, sim_t_s: 0.15, authority: body.kind === 'resume' ? AUTH('auto', 'pilot', false) : AUTH('auto', 'pilot', true) }) };
    const { s, srv, es } = mkLive('commander', script);
    es.emit('hello', helloMsg({ authority: AUTH('auto', 'pilot', true) }));
    const a = await s.ack({ note: '放行' });
    expect(a.applied).toBe(true);
    await s.resume();
    const sent = () => srv.calls.filter((c) => c.kind === 'call');
    expect(sent().map((c) => [c.path.replace(/^.*\/session\//, ''), c.body.seat, c.body.kind])).toEqual([['S1/cmd', 'commander', 'ack'], ['S1/cmd', 'commander', 'resume']]);
    await s.resume();                                 // 已不在交还待命：幂等跳过，不发请求
    expect(sent()).toHaveLength(2);
    await expect(s.takeover()).rejects.toThrow(/只读/);
    await expect(s.release()).rejects.toThrow(/只读/);
    await expect(s.command('control', { vx: 1, vy: 0, vz: 0, yaw_rate: 0 })).rejects.toThrow(/只读/);
    await expect(s.command('action', { name: 'photo' })).rejects.toThrow(/只读/);
    expect(sent()).toHaveLength(2);
    for (const seat of ['pilot', 'examiner', 'observer']) {
      const x = mkLive(seat, script);
      x.es.emit('hello', helloMsg({ seat, role: seat, authority: AUTH('manual', 'pilot') }));
      for (const kind of ['takeover', 'release', 'resume', 'ack', 'control', 'action']) {
        await expect(x.s.command(kind, kind === 'control' ? { vx: 0, vy: 0, vz: 0, yaw_rate: 0 } : undefined), `${seat} ${kind}`).rejects.toThrow(/只读/);
      }
      expect(x.s.isPilotHolding()).toBe(false);
      expect(await x.s.tickOnce({ forward: 1 })).toBeNull();
      await expect(x.s.stepOnce()).rejects.toThrow(/不步进/);
      await expect(x.s.create()).rejects.toThrow(/不建会话/);
      expect(x.srv.calls).toHaveLength(0);
    }
    // 指挥席换一个自定 id（cmd2）：ack / resume 仍用本页 seat，而不是参数里的缺省 commanderSeat
    const alt = mkLive('cmd2', script);
    alt.es.emit('hello', helloMsg({ seat: 'cmd2', role: 'commander', authority: AUTH('auto', 'pilot', false) }));
    await alt.s.ack({ note: 'x' });
    expect(alt.srv.calls.filter((c) => c.kind === 'call').map((c) => c.body)).toEqual([{ seat: 'cmd2', kind: 'ack', payload: { note: 'x' } }]);
    // 会话结束后指挥席发指令：本地就拒（不进网络）
    es.emit('done', { seq: 1, end_reason: 'mission_done', manifest: { type: 'manifest' } });
    await expect(s.ack({})).rejects.toThrow(/不在进行中/);
    expect(sent()).toHaveLength(2);
  });

  it('【转移】控制权视图从帧内事件推进：联练加入页（无 /cmd 回执）takeover → manual(pilot)「他席持权」；release → 交还待命；指挥席 resume → 自动；重连 hello 以服务端当时 authority 为准；驾驶页（飞手）同样跟帧内权属事件（他席 resume / 放行后同步）', async () => {
    const { s, es } = mkLive('commander');
    es.emit('hello', helloMsg({ authority: AUTH('auto') }));
    es.emit('frame', liveFrame(0));
    expect(s.snapshot()).toMatchObject({ authority: AUTH('auto'), authorityLabel: '自动', pilotHolding: false });
    es.emit('frame', liveFrame(1, [ev(0.01, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.01, 'control_authority', { seat: 'pilot', mode: 'manual' })]));
    expect(s.snapshot()).toMatchObject({ authority: AUTH('manual', 'pilot', false), authorityLabel: '人工 · 席位 pilot（他席持权）' });
    expect(s.snapshot().pilotHolding).toBe(false);
    es.emit('frame', liveFrame(2, [ev(0.02, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'release' }), ev(0.02, 'control_authority', { seat: 'pilot', mode: 'auto' })]));
    expect(s.snapshot()).toMatchObject({ authority: AUTH('auto', 'pilot', true), authorityLabel: '交还待命（原地悬停）' });
    es.emit('frame', liveFrame(3, [ev(0.03, 'ext_cmd', { seat: 'commander', role: 'commander', kind: 'resume' })]));
    expect(s.snapshot()).toMatchObject({ authority: AUTH('auto', 'pilot', false), authorityLabel: '自动' });
    // 同席位幂等 takeover：只有 ext_cmd 没有 control_authority → 仍判为持权
    es.emit('frame', liveFrame(4, [ev(0.04, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.04, 'control_authority', { seat: 'pilot', mode: 'manual' })]));
    es.emit('frame', liveFrame(5, [ev(0.05, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' })]));
    expect(s.snapshot().authority).toEqual(AUTH('manual', 'pilot', false));
    // 驾驶页（飞手）也跟帧内权属事件：自己 takeover 的回执语义相同；他席（指挥）resume → 飞手页的 awaiting_resume 跟着清掉
    const d = mkSession();
    await d.create();
    expect(d.snapshot()).toMatchObject({ mode: 'driver', authority: AUTH('auto'), authorityLabel: '自动' });
    d._ingest(liveFrame(1, [ev(0.01, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.01, 'control_authority', { seat: 'pilot', mode: 'manual' })]));
    expect(d.snapshot()).toMatchObject({ mode: 'driver', authority: AUTH('manual', 'pilot'), authorityLabel: '人工 · 席位 pilot（本页飞手）' });
    d._ingest(liveFrame(2, [ev(0.02, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'release' }), ev(0.02, 'control_authority', { seat: 'pilot', mode: 'auto' })]));
    expect(d.snapshot()).toMatchObject({ authority: AUTH('auto', 'pilot', true), authorityLabel: '交还待命（原地悬停）' });
    d._ingest(liveFrame(3, [ev(0.03, 'ext_cmd', { seat: 'commander', role: 'commander', kind: 'resume' })]));
    expect(d.snapshot()).toMatchObject({ authority: AUTH('auto', 'pilot', false), authorityLabel: '自动' });
  });

  it('【转移】EventSource 报错：终态失败（会话不存在 / 已被释放 → CLOSED）记 liveState=error 与原因、不再收事件；只是重连中（CONNECTING）则保持并等新 hello 重建', () => {
    const { s, es } = mkLive('commander');
    es.emit('hello', helloMsg());
    es.fail(false);
    expect(s.snapshot()).toMatchObject({ liveState: 'live', liveReconnecting: true, liveError: null });
    es.emit('hello', helloMsg({ expected_seq: 2, frames: 11 }));
    expect(s.snapshot()).toMatchObject({ liveReconnecting: false, expectedSeqAtHello: 2, hellos: 2 });
    es.fail(true);
    expect(s.snapshot()).toMatchObject({ liveState: 'error', liveReconnecting: false });
    expect(s.snapshot().liveError).toMatch(/实时流已断开|释放|不存在/);
    for (const fn of es.listeners.get('frame') || []) fn({ data: JSON.stringify(liveFrame(0)) });
    for (const fn of es.listeners.get('hello') || []) fn({ data: JSON.stringify(helloMsg({ expected_seq: 9 })) });
    expect(s.frames).toHaveLength(0);
    expect(s.snapshot()).toMatchObject({ liveState: 'error', expectedSeqAtHello: 2 });   // 终态后不再被事件改写
    const gone = mkLive('examiner');                  // 加入一个已被释放的会话：浏览器直接 CLOSED
    gone.es.fail(true);
    expect(gone.s.snapshot()).toMatchObject({ liveState: 'error', role: null });
    expect(gone.s.snapshot().liveError).toMatch(/实时流已断开/);
  });

  it('【状态】hello 的会话不符即断开并报错；快照 seq 取实时进度；parseSeatList / joinLink（data: 的 spec 不拼进链接）', () => {
    const wrong = mkLive('commander');
    wrong.es.emit('hello', helloMsg({ session_id: 'OTHER' }));
    expect(wrong.s.snapshot()).toMatchObject({ liveState: 'error' });
    expect(wrong.s.snapshot().liveError).toMatch(/会话不符/);
    expect(wrong.es.closed).toBe(1);
    // seq：已收帧换算的完成步数 与 hello 进度取大
    const { s, es } = mkLive('commander');
    es.emit('hello', helloMsg({ expected_seq: 4, frames: 21 }));
    expect(s.snapshot().seq).toBe(4);
    for (let i = 0; i < 11; i++) es.emit('frame', liveFrame(i));
    expect(s.snapshot().seq).toBe(4);                 // 11 帧 → 2 步 < 4：仍显示服务端进度 4
    for (let i = 11; i < 31; i++) es.emit('frame', liveFrame(i));
    expect(s.snapshot().seq).toBe(6);                 // 31 帧 → (31−1)/5 = 6 步
    // parseSeatList：缺省原样；追加 id / id:role；重复与非法角色忽略
    const base = [{ id: 'pilot', role: 'pilot' }, { id: 'commander', role: 'commander' }];
    expect(cockpit.parseSeatList('', base)).toEqual(base);
    expect(cockpit.parseSeatList(undefined, base)).toEqual(base);
    expect(cockpit.parseSeatList('examiner, observer', base)).toEqual([...base, { id: 'examiner', role: 'examiner' }, { id: 'observer', role: 'observer' }]);
    expect(cockpit.parseSeatList('examiner,observer,examiner,boss:commander,foo,bar:overlord,:pilot', base)).toEqual([...base, { id: 'examiner', role: 'examiner' }, { id: 'observer', role: 'observer' }, { id: 'boss', role: 'commander' }]);
    expect(cockpit.parseSeatList('pilot', base)).toEqual(base);   // 已有同名席位不重复
    expect(Object.isFrozen(cockpit.LIVE_KINDS_BY_ROLE.commander)).toBe(true);
    expect(cockpit.LIVE_KINDS_BY_ROLE.examiner).toBeUndefined();
    expect(cockpit.ROLE_LABEL).toMatchObject({ pilot: '飞手', commander: '指挥', examiner: '考官', observer: '观察' });
    // joinLink：data: 的 spec（探针用）与超长 spec 都不进链接；http 的 spec 保留
    const a = new URL(cockpit.joinLink({ origin: 'http://localhost:13011', pathname: '/examples/148_trainingCockpit.html', sessionId: 'S1', seat: 'commander', simUrl: 'http://127.0.0.1:8899', scenario: 'mission-manual-multirotor.json', spec: 'data:application/json;base64,AAAA', cam: 'chase' }));
    expect(a.origin + a.pathname).toBe('http://localhost:13011/examples/148_trainingCockpit.html');
    expect(a.searchParams.get('join')).toBe('S1');
    expect(a.searchParams.get('seat')).toBe('commander');
    expect(a.searchParams.get('simUrl')).toBe('http://127.0.0.1:8899');
    expect(a.searchParams.get('scenario')).toBe('mission-manual-multirotor.json');
    expect(a.searchParams.has('spec')).toBe(false);
    expect(a.searchParams.get('cam')).toBe('chase');
    const b = new URL(cockpit.joinLink({ origin: '', pathname: '', sessionId: 'S1', seat: 'observer', simUrl: 'http://s', spec: '/@fs/D:/x/s.json' }), 'http://h');
    expect(b.pathname).toBe('/examples/148_trainingCockpit.html');
    expect(b.searchParams.get('spec')).toBe('/@fs/D:/x/s.json');
    expect(b.searchParams.has('cam')).toBe(false);
    expect(new URL(cockpit.joinLink({ origin: 'http://h', sessionId: 'S1', seat: 'x', simUrl: 'http://s', spec: 'data:application/json;base64,' + 'A'.repeat(5000) })).searchParams.has('spec')).toBe(false);
  });
});

describe('148 操作席页 · M5 联练加入模式与联练邀请（抽出内联脚本执行）', () => {
  const JOIN = '?join=S1&seat=commander&simUrl=http://sim.test';
  /** 只数会话 API 请求（create / S1/step / S1/cmd / S1/close）；页面取场景 spec 的 /@fs 请求不算（联练页不建会话、不发指令） */
  const api = (srv: ReturnType<typeof simServer>) => srv.calls.filter((c) => c.path === 'create' || c.path.startsWith('S1/'));
  const DRV = '?simUrl=http://sim.test&scenario=D:/x/s.json';

  it('【状态】加入页不建会话、不起步进、只连实时流；驾驶控件隐藏、联练面板显示本页席位 / 会话 / 连接状态 / 帧数；HUD 与驾驶页同口径', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: JOIN, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      expect(page.hook.mode).toBe('live');
      expect(page.hook.join).toEqual({ sessionId: 'S1', seat: 'commander' });
      await page.hook.attach();
      expect(srv.calls.some((c) => c.path === 'create')).toBe(false);
      expect(page.intervals()).toBe(0);
      expect(page.hook.stepping).toBe(false);
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      expect(es.url).toBe('http://sim.test/session/S1/live?seat=commander');
      for (const id of ['btnStart', 'btnTakeover', 'btnRelease', 'btnResumeTick', 'btnClose']) expect(page.el(id).style.display, id).toBe('none');
      expect(page.el('jointPanel').style.display).toBe('');
      expect(page.el('invitePanel').style.display).toBe('none');
      expect(page.el('statusText').textContent).toContain('正在以席位 commander 加入');
      expect(page.hook.state).toMatchObject({ mode: 'live', seat: 'commander', liveState: 'connecting' });
      await page.hook.start();                                   // 加入页调 start 也不建会话、不步进
      expect(api(srv)).toHaveLength(0);
      expect(page.intervals()).toBe(0);
      // hello + 回放 + 实时帧
      es.emit('hello', helloMsg({ authority: AUTH('manual', 'pilot') }));
      expect(page.el('statusText').textContent).toContain('已加入联练');
      const evAt: Record<number, any[]> = {
        1: [ev(0.01, 'phase_entered', { phase: 'p1' })],
        3: [ev(0.03, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.03, 'control_authority', { seat: 'pilot', mode: 'manual' })],
        6: [ev(0.06, 'phase_completed', { phase: 'p1', duration_s: 0.05 }), ev(0.06, 'phase_entered', { phase: 'p2' })],
      };
      for (let i = 0; i < 12; i++) es.emit('frame', liveFrame(i, evAt[i] || []));
      expect(page.hook.state).toMatchObject({ mode: 'live', seat: 'commander', role: 'commander', liveState: 'live', frames: 12, seq: 2, pilotHolding: false, status: 'ready' });
      expect(await waitUntil(() => page.el('jointFrames').textContent.includes('12 帧'))).toBe(true);
      expect(page.el('jointSeat').textContent).toBe('commander（指挥）');
      expect(page.el('jointSid').textContent).toBe('S1');
      expect(page.el('jointState').textContent).toContain('已连接');
      expect(page.el('seatInfo').textContent).toContain('本页席位 commander（指挥）');
      expect(page.el('authBadge').textContent).toBe('人工 · 席位 pilot（他席持权）');
      expect(page.record['timeline']).toContain('ext_cmd takeover');
      expect(page.record['timeline']).toContain('<b>control_authority</b> pilot → manual');
      expect(page.record['phaseList']).toContain('p2');
      expect(page.record['phaseList']).toContain('completed');
      expect(page.el('resultLine').textContent).toContain('联练中');
      expect(page.el('btnAck').disabled).toBe(false);            // 指挥席：门控停等时放行可点
      expect(page.el('btnAck').style.display).toBe('');
      expect(page.el('btnResume').disabled).toBe(true);          // 未交还待命：续飞置灰
      // 联练页不允许起节拍、不允许建会话
      page.hook.setAuto(true);
      expect(page.intervals()).toBe(0);
      page.hook.setInput({ forward: 1, strafe: 0, up: 0, yaw: 0 });
      page.dispatch('keydown', { code: 'KeyW', target: null });
      page.dispatch('blur', {});
      expect(await page.hook.tick()).toBeNull();
      await page.hook.start();
      expect(api(srv)).toHaveLength(0);                        // 全程零会话请求：不 create / 不 step / 不 cmd
    });
  });

  it('【转移】指挥席加入页：交还待命时点「续飞」、门控停等时点「指挥放行」→ POST /cmd（席位 commander、带本页席位）；HUD 随帧更新', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: JOIN, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      await page.hook.attach();
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      srv.s.auth = { mode: 'auto', seat: 'pilot', awaiting_resume: true };
      es.emit('hello', helloMsg({ authority: AUTH('auto', 'pilot', true) }));
      es.emit('frame', liveFrame(0));
      expect(await waitUntil(() => page.el('btnResume').disabled === false)).toBe(true);
      expect(page.el('btnAck').disabled).toBe(false);
      page.el('btnResume').click();
      expect(await waitUntil(() => srv.calls.some((c) => c.path === 'S1/cmd') && page.el('statusText').textContent.includes('续飞 ✓'))).toBe(true);
      expect(srv.calls.find((c) => c.path === 'S1/cmd').body).toEqual({ seat: 'commander', kind: 'resume' });
      expect(page.el('btnResume').disabled).toBe(true);          // 回执 authority 已同步：不再待命
      // 门控停等 → 指挥放行
      es.emit('frame', liveFrame(1, [ev(0.01, 'gate_held', { phase: 'p3', waypoint: 3 })]));
      expect(await waitUntil(() => page.record['gateState'].includes('停等中'))).toBe(true);
      page.el('btnAck').click();
      expect(await waitUntil(() => srv.calls.filter((c) => c.path === 'S1/cmd').length === 2)).toBe(true);
      const ack = srv.calls.filter((c) => c.path === 'S1/cmd')[1].body;
      expect(ack).toMatchObject({ seat: 'commander', kind: 'ack' });
      expect(ack.payload.note).toContain('联练');
      expect(ack.payload.note).not.toContain('单页演示');
      expect(await waitUntil(() => page.el('statusText').textContent.includes('指挥放行 ✓'))).toBe(true);
      // 驱动方的回帧带来 gate_opened / 扣分：HUD 同轴更新
      es.emit('frame', liveFrame(2, [ev(0.02, 'gate_opened', { phase: 'p3', waited_s: 1.5 }), ev(0.02, 'rule_deducted', { rule: 'M01', mode: 'per_second', points: 1, t_start: 0.01, t_end: 0.02 })]));
      expect(await waitUntil(() => page.record['gateState'].includes('已放行') && page.el('dedTotal').textContent === '1')).toBe(true);
      expect(page.record['dedList']).toContain('M01');
      expect(srv.calls.filter((c) => c.path === 'S1/cmd')).toHaveLength(2);   // 只有这两条指令来自本页
    });
  });

  it('【不变量】飞手 / 考官 / 观察席的加入页只读：无可用指令按钮、键盘与注入输入不生效、钩子发指令也不发请求；pagehide 只断开订阅、不 POST /close', async () => {
    for (const seat of ['observer', 'examiner', 'pilot']) {
      const srv = simServer();
      await withFakeFetch(srv.fetchImpl, async () => {
        const page = loadCockpitPage({ search: `?join=S1&seat=${seat}&simUrl=http://sim.test`, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
        await page.hook.attach();
        const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
        for (const id of ['btnAck', 'btnResume']) expect(page.el(id).style.display, `${seat} ${id} 未知角色前隐藏`).toBe('none');
        es.emit('hello', helloMsg({ seat, role: seat, authority: AUTH('auto', 'pilot', true) }));
        es.emit('frame', liveFrame(0));
        expect(await waitUntil(() => page.el('jointFrames').textContent.includes('1 帧'))).toBe(true);
        for (const id of ['btnAck', 'btnResume', 'btnStart', 'btnTakeover', 'btnRelease', 'btnClose', 'btnResumeTick']) {
          expect(page.el(id).style.display, `${seat} ${id}`).toBe('none');
          expect(page.el(id).disabled, `${seat} ${id}`).toBe(true);
        }
        expect(page.el('keyHint').textContent).toContain('只读');
        expect(page.el('jointSeat').textContent).toContain(seat);
        page.dispatch('keydown', { code: 'KeyW', target: null });
        page.hook.setInput({ forward: 1, strafe: 0, up: 0, yaw: 0 });
        page.dispatch('blur', {});
        page.hook.setAuto(true);
        expect(await page.hook.tick()).toBeNull();
        expect(await page.hook.takeover()).toBeNull();
        expect(await page.hook.release()).toBeNull();
        expect(await page.hook.resume()).toBeNull();
        expect(await page.hook.ack()).toBeNull();
        expect(page.el('statusText').textContent).toMatch(/只读/);
        expect(api(srv)).toHaveLength(0);                       // 零会话请求：不发任何指令
        expect(page.intervals()).toBe(0);
        page.dispatch('pagehide');
        expect(es.closed).toBeGreaterThanOrEqual(1);              // 只断开订阅
        expect(api(srv)).toHaveLength(0);                       // 不 POST /close（会话归驱动方释放）
        expect(page.hook.state.mode).toBe('live');
      });
    }
  });

  it('【后置条件】加入页收到 done：可导出且与驾驶页导出逐字节相同；驱动方释放（closed）后显示「会话已由驱动方释放」、指令按钮置灰、仍可导出', async () => {
    const srv = simServer();
    const seen: any[] = [];
    let manifest: any = null;
    const rec = async (url: string, init?: any) => {
      const r = await srv.fetchImpl(url, init);
      return {
        ...r,
        json: async () => {
          const d = await r.json();
          if (String(url).endsWith('/create') && d.frame) seen.push(d.frame);
          if (d.frames_sub) seen.push(...d.frames_sub);
          if (d.manifest) manifest = d.manifest;
          return d;
        },
      };
    };
    await withFakeFetch(rec, async () => {
      // 驾驶页（飞手）经假服务端跑两步到 done 并自行 release
      const driver = loadCockpitPage({ search: DRV, fetchImpl: rec });
      await driver.hook.start();
      driver.hook.setAuto(false);
      await driver.hook.tick();
      srv.s.nextDone = true;
      srv.s.manifest = { type: 'manifest', scenario_id: 'mission-manual-multirotor', mission_status: 'completed', scorecard: { schema: 'scorecard/v1', final_points: 100, total_points: 100, verdict: 'pass', pending_manual: 0 } };
      await driver.hook.tick();
      expect(await waitUntil(() => driver.hook.state.closed === true)).toBe(true);
      const driverText = driver.hook.exportText();
      expect(driverText).not.toBeNull();
      expect(seen).toHaveLength(1 + 5 * 2);
      // 指挥席加入页（终态后才加入：hello 已 done、全量回放 + done）
      const cmdr = loadCockpitPage({ search: JOIN, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      await cmdr.hook.attach();
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      es.emit('hello', helloMsg({ done: true, frames: seen.length, expected_seq: 2, end_reason: 'mission_done', authority: AUTH('auto', 'pilot') }));
      for (const f of seen) es.emit('frame', f);
      es.emit('done', { seq: 2, end_reason: 'mission_done', manifest });
      expect(cmdr.hook.exportText()).toBe(driverText);            // 逐字节相同
      expect(cmdr.el('btnExport').disabled).toBe(false);
      expect(cmdr.el('resultLine').textContent).toContain('已结束');
      expect(cmdr.el('resultLine').textContent).toContain('100/100');
      expect(cmdr.el('hudFrames').textContent).toContain(`${seen.length} 帧（联练订阅）`);
      // 驾驶页 done 后自动 close → 指挥席页收到 closed
      es.emit('closed', { closed: true, steps: 2, frames: seen.length, end_reason: 'mission_done' });
      expect(cmdr.hook.state).toMatchObject({ liveState: 'closed', closedByServer: true });
      expect(cmdr.el('statusText').textContent).toContain('会话已由驱动方释放');
      expect(cmdr.el('jointState').textContent).toContain('会话已由驱动方释放');
      expect(cmdr.el('btnAck').disabled).toBe(true);
      expect(cmdr.el('btnExport').disabled).toBe(false);          // 帧已在本地：释放后仍可导出
      expect(cmdr.hook.exportText()).toBe(driverText);
      expect(es.closed).toBe(1);
      expect(srv.calls.filter((c) => c.path === 'S1/close')).toHaveLength(1);   // 只有驾驶页关过会话
    });
  });

  it('【后置条件】驾驶页建会话后给出联练邀请：每个非飞手的已声明席位一条链接（join / seat / simUrl / scenario；data: 的 spec 不拼进去）；seats= 可追加声明席位', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: `${DRV}&spec=${encodeURIComponent('data:application/json;base64,e30=')}`, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      expect(page.hook.mode).toBe('driver');
      const links = page.hook.inviteLinks;
      expect(links.map((l: any) => [l.seat, l.role])).toEqual([['commander', 'commander']]);   // 缺省席位只有 pilot + commander：不给飞手席发邀请
      const u = new URL(links[0].href, 'http://localhost');
      expect(u.pathname).toBe('/examples/148_trainingCockpit.html');
      expect(u.searchParams.get('join')).toBe('S1');
      expect(u.searchParams.get('seat')).toBe('commander');
      expect(u.searchParams.get('simUrl')).toBe('http://sim.test');
      expect(u.searchParams.get('scenario')).toBe('D:/x/s.json');
      expect(u.searchParams.has('spec')).toBe(false);              // data: 的 spec 不进链接
      expect(page.record['invitePanel']).toContain('join=S1');
      expect(page.record['invitePanel']).toContain('指挥席');
      expect(page.record['invitePanel']).not.toContain('data:');
      expect(page.record['invitePanel']).not.toContain('seat=pilot');
      expect(page.el('invitePanel').style.display).toBe('');
    });
    const srv2 = simServer();
    await withFakeFetch(srv2.fetchImpl, async () => {
      const page = loadCockpitPage({ search: `${DRV}&seats=examiner,observer`, fetchImpl: srv2.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      expect(srv2.calls.find((c) => c.path === 'create').body.seats).toEqual(SEATS4);
      expect(page.hook.inviteLinks.map((l: any) => [l.seat, l.role])).toEqual([['commander', 'commander'], ['examiner', 'examiner'], ['observer', 'observer']]);
      expect(page.record['invitePanel']).toContain('seat=observer');
      expect(page.record['invitePanel']).toContain('seat=examiner');
    });
  });

  it('【状态】联练接线静态守卫：URL 参数 join / seat / seats、联练面板与邀请面板、钩子 mode / join / inviteLinks / attach、联练页 pagehide 不关会话、指令白名单只含指挥席 resume / ack', () => {
    for (const p of ['join', 'seat', 'seats']) expect(html, `缺 URL 参数 ${p}`).toContain(`urlQ.get('${p}')`);
    for (const id of ['jointPanel', 'jointState', 'jointSeat', 'jointSid', 'jointFrames', 'invitePanel']) expect(html, `缺 #${id}`).toContain(`id="${id}"`);
    expect(html).toContain('get mode() { return IS_JOIN ? \'live\' : \'driver\'; },');
    expect(html).toContain("if (s.mode === 'live') { s.detachLive(); return; }");
    expect(html).toContain('if (IS_JOIN) applyJoinHud(snap, ready);');
    expect(html).toContain('if (IS_JOIN) {\n        await joinSession();');
    expect(html).toContain('for (const id of [\'btnStart\', \'btnTakeover\', \'btnRelease\', \'btnResumeTick\', \'btnClose\']) $(id).disabled = true;');
    expect(logic).toContain("export const LIVE_KINDS_BY_ROLE = Object.freeze({ commander: Object.freeze(['resume', 'ack']) });");
    expect(logic).toContain("if (this.mode === 'live') return Promise.resolve({ closed: false, reason: 'live-readonly', closedByServer: this.closedByServer });");
    expect(rawHtmlInterpolations(moduleScript(`public/examples/${PAGE}`))).toEqual([]);
  });
});

// ═════════════ 2027-01-02 M5 独立审查回修：回放期控制权 / 席位 id 白名单 / 网络失败口径 / 无 WebGPU / 重复加入 / close 文案 / done 帧数 ═════════════

describe('148 操作席页 · M5 审查回修（逻辑层：假 EventSource / 假 fetch）', () => {
  it('【转移】hello 的控制权视图不被回放旧帧覆盖：hello=交还待命 + 回放含旧 takeover → 仍「交还待命」；hello=人工 + 回放含旧 release → 仍人工；回放结束后的实时帧才按事件推进；回放期缺帧照记', () => {
    // 场景：飞手刚点交还，release 事件还在内核 pending（随下一帧才写出），此刻指挥席加入 / 重连 —— hello 报的是服务端当前视图
    const a = mkLive('commander');
    a.es.emit('hello', helloMsg({ frames: 3, expected_seq: 0, authority: AUTH('auto', 'pilot', true) }));
    a.es.emit('frame', liveFrame(0));
    a.es.emit('frame', liveFrame(1, [ev(0.01, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.01, 'control_authority', { seat: 'pilot', mode: 'manual' })]));
    a.es.emit('frame', liveFrame(2));
    expect(a.s.snapshot()).toMatchObject({ liveState: 'live', authority: AUTH('auto', 'pilot', true), authorityLabel: '交还待命（原地悬停）', frames: 3, liveHelloFrames: 3, liveReplayLeft: 0 });
    expect(a.s.snapshot().timeline.map((r: any) => r.kind)).toEqual(['takeover', 'control_authority']);   // 时间轴照记旧事件，只是不拿它改控制权
    // 回放结束：第一条实时帧没有权属事件 → 仍是 hello 的视图
    a.es.emit('frame', liveFrame(3));
    expect(a.s.snapshot()).toMatchObject({ authority: AUTH('auto', 'pilot', true), authorityLabel: '交还待命（原地悬停）', frames: 4 });
    // 之后的实时帧带 resume（指挥席在另一条连接上续飞）→ 自动、不再待命
    a.es.emit('frame', liveFrame(4, [ev(0.04, 'ext_cmd', { seat: 'commander', role: 'commander', kind: 'resume' })]));
    expect(a.s.snapshot()).toMatchObject({ authority: AUTH('auto', 'pilot', false), authorityLabel: '自动', frames: 5 });
    // hello=人工(pilot)：回放里有一帧更早的 release（飞手交还后又接管了）→ 仍人工
    const b = mkLive('commander');
    b.es.emit('hello', helloMsg({ frames: 2, authority: AUTH('manual', 'pilot') }));
    b.es.emit('frame', liveFrame(0));
    b.es.emit('frame', liveFrame(1, [ev(0.01, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'release' }), ev(0.01, 'control_authority', { seat: 'pilot', mode: 'auto' })]));
    expect(b.s.snapshot()).toMatchObject({ authority: AUTH('manual', 'pilot'), authorityLabel: '人工 · 席位 pilot（他席持权）', frames: 2 });
    // 再来一条实时帧 ext_cmd resume → 自动、不待命
    b.es.emit('frame', liveFrame(2, [ev(0.02, 'ext_cmd', { seat: 'commander', role: 'commander', kind: 'resume' })]));
    expect(b.s.snapshot()).toMatchObject({ authority: AUTH('auto', 'pilot', false), authorityLabel: '自动', frames: 3 });
    // 回放期间缺帧照记（回放不豁免连续性检查），控制权仍以 hello 为准
    const c = mkLive('commander');
    c.es.emit('hello', helloMsg({ frames: 4, authority: AUTH('auto', 'pilot', true) }));
    for (const k of [0, 1, 3, 4]) c.es.emit('frame', liveFrame(k));
    expect(c.s.snapshot()).toMatchObject({ frameGapSteps: 1, exportIntact: false, authority: AUTH('auto', 'pilot', true), frames: 4, liveReplayLeft: 0 });
    // hello 没给 frames（旧服务端）：无从区分回放 / 实时，退回「全部按事件推进」
    const d = mkLive('commander');
    d.es.emit('hello', helloMsg({ authority: AUTH('auto', 'pilot', true), frames: undefined }));   // JSON 里没有 frames 字段
    expect(d.s.snapshot()).toMatchObject({ liveHelloFrames: null, liveReplayLeft: null });
    d.es.emit('frame', liveFrame(0, [ev(0, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' })]));
    expect(d.s.snapshot().authority).toEqual(AUTH('manual', 'pilot', false));
  });

  it('【前置条件】parseSeatList 按服务端席位 id 规则过滤（同 cmdlog.ts SEAT_ID_RE：1–32 位、字母数字开头、仅 A-Za-z0-9_.:-）：中文 / 空格 / 超长 / 非法开头一律忽略；合法带 . _ : - 的 id 保留', () => {
    const base = [{ id: 'pilot', role: 'pilot' }, { id: 'commander', role: 'commander' }];
    // `考官:examiner` 若不拦，会把非法席位发给 /session/create → 服务端 400 → 整页「会话建立失败」
    expect(cockpit.parseSeatList('考官:examiner,observer', base)).toEqual([...base, { id: 'observer', role: 'observer' }]);
    expect(cockpit.parseSeatList('a b:observer,x y', base)).toEqual(base);
    expect(cockpit.parseSeatList('a'.repeat(33) + ':examiner', base)).toEqual(base);
    expect(cockpit.parseSeatList('a'.repeat(32) + ':examiner', base)).toEqual([...base, { id: 'a'.repeat(32), role: 'examiner' }]);
    expect(cockpit.parseSeatList('_bad:observer,-bad:observer,.bad:observer,:observer', base)).toEqual(base);
    expect(cockpit.parseSeatList('cmd.2_a-b:commander,观测:observer', base)).toEqual([...base, { id: 'cmd.2_a-b', role: 'commander' }]);
    expect(cockpit.parseSeatList('cmd_1,lead:observer', base)).toEqual([...base, { id: 'lead', role: 'observer' }]);   // 裸 id 不是角色名（cmd_1）→ 忽略
    expect(cockpit.parseSeatList('observer', base)).toEqual([...base, { id: 'observer', role: 'observer' }]);
    // 合法 id 可以带冒号：`cmd:x:observer` 按最后一个冒号切（id=cmd:x）
    expect(cockpit.parseSeatList('cmd:x:observer', base)).toEqual([...base, { id: 'cmd:x', role: 'observer' }]);
    expect(cockpit.parseSeatList('2fast:examiner', base)).toEqual([...base, { id: '2fast', role: 'examiner' }]);
    expect(cockpit.parseSeatList('ok', base)).toEqual(base);                          // 不是角色名的裸 id（没有 role）忽略
    // 与服务端同一条规则：能过 parseSeatList 的席位表，normalizeSeats 一定收
    expect(['cmd.2_a-b', 'a'.repeat(32), 'cmd:x', '2fast', 'observer'].every((id) => /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,31}$/.test(id))).toBe(true);
  });

  it('【不变量】ack / action 的网络失败只记 networkErrors，不把控制权标成「待确认」；真正改控制权的 takeover / release / resume 没拿到回执才置 stale（加入页与驾驶页同口径）', async () => {
    const srv = fakeServer();
    const netFail = async (url: string, init?: any) => {
      if (String(url).endsWith('/cmd')) throw new TypeError('Failed to fetch');
      return srv.fetchImpl(url, init);
    };
    // 联练指挥席页：放行 / 续飞的回执丢了
    const s: any = new (cockpit as any).CockpitSession({ fetchImpl: netFail, simUrl: 'http://sim.test', eventSourceImpl: FakeEventSource });
    s.attachLive({ sessionId: 'S1', seat: 'commander' });
    const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
    es.emit('hello', helloMsg({ authority: AUTH('auto', 'pilot', true) }));
    await expect(s.ack({ note: 'x' })).rejects.toThrow(/Failed to fetch/);
    expect(s.snapshot()).toMatchObject({ networkErrors: 1, rejectedCommands: 0, authorityStale: false, authority: AUTH('auto', 'pilot', true), authorityLabel: '交还待命（原地悬停）' });
    await expect(s.resume()).rejects.toThrow(/Failed to fetch/);   // resume 会改控制权：没拿到回执 → 待确认
    expect(s.snapshot()).toMatchObject({ networkErrors: 2, rejectedCommands: 0, authorityStale: true });
    expect(s.snapshot().authorityLabel).toBe('控制权待确认（点「接管」重新同步）');
    // 驾驶页：ack / action 掉线不置 stale；takeover 掉线才置
    const d: any = new (cockpit as any).CockpitSession({ fetchImpl: netFail, simUrl: 'http://sim.test', scenarioPath: 'D:/x/s.json' });
    await d.create();
    await expect(d.ack({})).rejects.toThrow(/Failed to fetch/);
    expect(d.snapshot()).toMatchObject({ authorityStale: false, networkErrors: 1, authorityLabel: '自动' });
    await expect(d.command('action', { name: 'photo' }, 'pilot')).rejects.toThrow(/Failed to fetch/);
    expect(d.snapshot()).toMatchObject({ authorityStale: false, networkErrors: 2, authorityLabel: '自动' });
    await expect(d.takeover()).rejects.toThrow(/Failed to fetch/);
    expect(d.snapshot()).toMatchObject({ authorityStale: true, networkErrors: 3 });
    expect(d.snapshot().authorityLabel).toBe('控制权待确认（点「接管」重新同步）');
  });

  it('【前置条件】联练指挥席发 ack / resume 被服务端拒（409 / 403）：抛带 status 的 Error、rejected +1、networkErrors 不变、控制权视图与 stale 不被改坏、流照常在线', async () => {
    let reply: any = { __status: 409, error: '会话已结束（end_reason=mission_done），请调用 /close' };
    const sent: any[] = [];
    const gate = async (url: string, init?: any) => {
      if (String(url).endsWith('/cmd')) {
        sent.push(init && typeof init.body === 'string' ? JSON.parse(init.body) : undefined);
        return reply && reply.__status ? resp(reply.__status, { error: reply.error }) : resp(200, reply);
      }
      throw new Error(`不应联网: ${url}`);
    };
    const s: any = new (cockpit as any).CockpitSession({ fetchImpl: gate, simUrl: 'http://sim.test', eventSourceImpl: FakeEventSource });
    s.attachLive({ sessionId: 'S1', seat: 'commander' });
    const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
    es.emit('hello', helloMsg({ authority: AUTH('auto', 'pilot', true) }));
    await expect(s.ack({ note: '放行' })).rejects.toMatchObject({ status: 409, message: expect.stringContaining('会话已结束') });
    expect(s.snapshot()).toMatchObject({ rejectedCommands: 1, networkErrors: 0, authorityStale: false, authority: AUTH('auto', 'pilot', true), authorityLabel: '交还待命（原地悬停）', liveState: 'live', commandsSent: 0 });
    reply = { __status: 403, error: '席位 "commander" 的角色 commander 无权发 takeover' };
    await expect(s.command('takeover')).rejects.toMatchObject({ status: 403 });   // 本地就拒（只读白名单），没进网络
    expect(sent.map((b) => b.kind)).toEqual(['ack']);
    reply = { applied: true, seq: 1, sim_step: 3, sim_t_s: 0.15, authority: AUTH('auto', 'pilot', false) };
    const ok = await s.resume();
    expect(ok.applied).toBe(true);
    expect(s.snapshot()).toMatchObject({ rejectedCommands: 1, networkErrors: 0, commandsSent: 1, authority: AUTH('auto', 'pilot', false), authorityLabel: '自动' });
    es.emit('frame', liveFrame(0));
    expect(s.snapshot()).toMatchObject({ liveState: 'live', frames: 1 });
  });

  it('【前置条件】done 核对帧数：实收帧必须覆盖到 done 报的已完成步数（末步可在子步中间截断）；缺末步帧 / 多出帧 → 记 frameGapSteps、禁导出、写明原因；正常路径不误报', () => {
    const man = { type: 'manifest', scenario_id: 'm', mission_status: 'completed' };
    const feed = (x: { es: FakeEventSource }, n: number) => { for (let i = 0; i < n; i++) x.es.emit('frame', liveFrame(i, [], null)); };
    const started = (seat = 'examiner') => {
      const x = mkLive(seat);
      x.es.emit('hello', helloMsg({ seat, role: seat, frames: 0 }));   // 从头跟到尾的订阅方：hello 之后全是实时帧
      return x;
    };
    // 592 步 → 2961 帧（1 + 592×5）：正常，不误报
    const a = started();
    feed(a, 1 + 592 * 5);
    a.es.emit('done', { seq: 592, end_reason: 'mission_done', manifest: man });
    expect(a.s.snapshot()).toMatchObject({ done: true, liveState: 'done', frameGapSteps: 0, exportIntact: true, frames: 2961 });
    expect(a.s.exportEpisodeText()).not.toBeNull();
    // 末步截断（mission_done 在子步中间：纯自动整跑 638 步 = 1 + 637×5 + 1 = 3187 帧）：仍属完整
    const b = started();
    feed(b, 1 + 637 * 5 + 1);
    b.es.emit('done', { seq: 638, end_reason: 'mission_done', manifest: man });
    expect(b.s.snapshot()).toMatchObject({ done: true, frameGapSteps: 0, exportIntact: true, frames: 3187 });
    expect(b.s.exportEpisodeText()).not.toBeNull();
    // 只有 frame0 就结束（0 步）：正常
    const z = started();
    feed(z, 1);
    z.es.emit('done', { seq: 0, end_reason: 'mission_failed', manifest: man });
    expect(z.s.snapshot()).toMatchObject({ done: true, frameGapSteps: 0, exportIntact: true });
    // 3 步只收到 11 帧（末步一帧没到）：done 时补记缺帧 → 禁导出
    const c = started();
    feed(c, 11);
    c.es.emit('done', { seq: 3, end_reason: 'mission_done', manifest: man });
    expect(c.s.snapshot()).toMatchObject({ done: true, exportIntact: false });
    expect(c.s.snapshot().frameGapSteps).toBeGreaterThanOrEqual(1);
    expect(c.s.snapshot().error).toMatch(/不完整/);
    expect(c.s.exportEpisodeText()).toBeNull();
    // 3 步收到 12 帧（1 + 2×5 + 1：末步 3 只发出第 1 个子步帧就被 mission_done 截断）：与 638 步 / 3187 帧同形，合法截断不误报
    const c2 = started();
    feed(c2, 12);
    c2.es.emit('done', { seq: 3, end_reason: 'mission_done', manifest: man });
    expect(c2.s.snapshot()).toMatchObject({ done: true, frameGapSteps: 0, exportIntact: true, frames: 12 });
    expect(c2.s.exportEpisodeText()).not.toBeNull();
    // 帧比 done 报的还多（1 步却收到 12 帧）：流不一致 → 不完整
    const d = started();
    feed(d, 12);
    d.es.emit('done', { seq: 1, end_reason: 'mission_done', manifest: man });
    expect(d.s.snapshot()).toMatchObject({ done: true, exportIntact: false });
    expect(d.s.exportEpisodeText()).toBeNull();
    // 终态加入（全量回放 + done）同样核对：回放少了一帧 → 不完整
    const e = started();
    e.es.emit('done', { seq: 1, end_reason: 'mission_done', manifest: man });   // 只回放了 frame0（1 帧）就说完成了 1 步
    expect(e.s.snapshot()).toMatchObject({ done: true, exportIntact: false });
    // done 不带 seq（旧服务端）：无从核对，不误报
    const f = started();
    feed(f, 1);
    f.es.emit('done', { end_reason: 'mission_done', manifest: man });
    expect(f.s.snapshot()).toMatchObject({ done: true, frameGapSteps: 0, exportIntact: true });
  });

  it('【后置条件】done 之后再重连（又一轮 hello → 全量回放 → done）：状态整体重建、不叠加；导出文本与第一轮逐字节相同', () => {
    const { s, es } = mkLive('examiner');
    const man = { type: 'manifest', scenario_id: 'm', mission_status: 'completed', scorecard: { schema: 'scorecard/v1', final_points: 99, total_points: 100, verdict: 'pass', pending_manual: 0, items: [], deductions: [{ rule_id: 'R01', points: 1, t_s: 0.05, phase: 'p1' }] } };
    const frames = [
      liveFrame(0, [ev(0, 'phase_entered', { phase: 'p1' })], null),
      liveFrame(1, [], null), liveFrame(2, [], null), liveFrame(3, [], null), liveFrame(4, [], null),
      liveFrame(5, [ev(0.05, 'rule_deducted', { rule: 'R01', mode: 'once', points: 1 })], null),
    ];
    const feed = () => { for (const f of frames) es.emit('frame', f); es.emit('done', { seq: 1, end_reason: 'mission_done', manifest: man }); };
    const h = () => helloMsg({ seat: 'examiner', role: 'examiner', done: true, frames: 6, expected_seq: 1, end_reason: 'mission_done', authority: AUTH('auto', 'pilot', false) });
    es.emit('hello', h());
    feed();
    const t1 = s.exportEpisodeText();
    const snap1 = s.snapshot();
    expect(snap1).toMatchObject({ liveState: 'done', done: true, frames: 6, exportIntact: true, hellos: 1, deductedTotal: 1 });
    expect(t1).not.toBeNull();
    es.fail(false);                       // 连接抖动：浏览器自动重连 → 服务端从头再来一遍 hello + 回放 + done
    es.emit('hello', h());
    expect(s.snapshot()).toMatchObject({ liveState: 'live', done: false, frames: 0, hellos: 2, deductedTotal: 0 });
    feed();
    const snap2 = s.snapshot();
    expect(snap2).toMatchObject({ liveState: 'done', done: true, frames: 6, exportIntact: true, hellos: 2, deductedTotal: 1, closedByServer: false });
    for (const key of ['phases', 'deductions', 'timeline', 'gates']) expect(snap2[key as keyof typeof snap2], key).toEqual(snap1[key as keyof typeof snap1]);
    expect(s.exportEpisodeText()).toBe(t1);
    // 再来第三次也不会累加（done 事件重复到达不重复计）
    es.emit('done', { seq: 1, end_reason: 'mission_done', manifest: man });
    expect(s.snapshot()).toMatchObject({ liveState: 'done', deductedTotal: 1, frames: 6 });
  });

  it('【不变量】重复 attachLive：旧 EventSource 被 close、旧连接上迟到的事件（hello / frame / done / closed / error）一律忽略；EventSource 构造抛错不改模式', () => {
    const s: any = new (cockpit as any).CockpitSession({ fetchImpl: async () => { throw new Error('不应联网'); }, simUrl: 'http://sim.test', eventSourceImpl: FakeEventSource });
    s.attachLive({ sessionId: 'S1', seat: 'commander' });
    const es1 = FakeEventSource.instances[FakeEventSource.instances.length - 1];
    es1.emit('hello', helloMsg());
    es1.emit('frame', liveFrame(0));
    s.attachLive({ sessionId: 'S2', seat: 'observer' });
    const es2 = FakeEventSource.instances[FakeEventSource.instances.length - 1];
    expect(es2).not.toBe(es1);
    expect(es1.closed).toBe(1);
    expect(es2.url).toBe('http://sim.test/session/S2/live?seat=observer');
    expect(s.snapshot()).toMatchObject({ sessionId: 'S2', seat: 'observer', role: null, liveState: 'connecting', frames: 0 });
    // 硬调旧连接的监听（浏览器 close 后不会再派发；这里验证逻辑层的连接身份守卫）
    for (const [type, data] of [['hello', helloMsg({ session_id: 'S1', expected_seq: 99 })], ['frame', liveFrame(7)], ['done', { seq: 9, end_reason: 'mission_done', manifest: { type: 'manifest' } }], ['closed', { closed: true }]] as [string, unknown][]) {
      for (const fn of es1.listeners.get(type) || []) fn({ data: JSON.stringify(data) });
    }
    for (const fn of es1.listeners.get('error') || []) fn({});
    expect(s.snapshot()).toMatchObject({ sessionId: 'S2', seat: 'observer', liveState: 'connecting', frames: 0, hellos: 0, liveError: null });
    // 新连接照常
    es2.emit('hello', helloMsg({ session_id: 'S2', seat: 'observer', role: 'observer', expected_seq: 4, frames: 21 }));
    es2.emit('frame', liveFrame(0));
    expect(s.snapshot()).toMatchObject({ sessionId: 'S2', seat: 'observer', role: 'observer', liveState: 'live', frames: 1, expectedSeqAtHello: 4 });
    // EventSource 构造抛错：抛出可读错误；首次加入失败不改模式（仍是 driver），已是加入页的只标 error
    const Boom = class { constructor() { throw new TypeError('bad url'); } };
    const fresh: any = new (cockpit as any).CockpitSession({ fetchImpl: async () => { throw new Error('不应联网'); }, simUrl: 'http://sim.test', eventSourceImpl: Boom });
    expect(() => fresh.attachLive({ sessionId: 'S1', seat: 'commander' })).toThrow(/实时流创建失败：bad url/);
    expect(fresh.snapshot()).toMatchObject({ mode: 'driver', liveState: null, sessionId: null });
    expect(fresh.mode).toBe('driver');
  });
});

describe('148 操作席页 · M5 审查回修（抽出内联脚本执行）', () => {
  const JOIN_M5 = '?join=S1&seat=commander&simUrl=http://sim.test';
  /** 只数会话 API 请求（create / S1/step / S1/cmd / S1/close） */
  const api = (srv: ReturnType<typeof simServer>) => srv.calls.filter((c) => c.path === 'create' || c.path.startsWith('S1/'));

  it('【转移】飞手刚交还（release 事件还没写进帧）时指挥席加入：hello 的「交还待命」不被回放里的旧接管帧覆盖，「续飞」保持可点', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: JOIN_M5, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      await page.hook.attach();
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      es.emit('hello', helloMsg({ frames: 3, authority: AUTH('auto', 'pilot', true) }));
      es.emit('frame', liveFrame(0));
      es.emit('frame', liveFrame(1, [ev(0.01, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.01, 'control_authority', { seat: 'pilot', mode: 'manual' })]));
      es.emit('frame', liveFrame(2));
      expect(await waitUntil(() => page.el('jointFrames').textContent.includes('3 帧'))).toBe(true);
      expect(page.hook.state).toMatchObject({ authority: AUTH('auto', 'pilot', true), authorityLabel: '交还待命（原地悬停）', frames: 3, liveHelloFrames: 3, liveReplayLeft: 0 });
      expect(page.el('authBadge').textContent).toBe('交还待命（原地悬停）');
      expect(page.el('btnResume').disabled).toBe(false);
      expect(page.record['timeline']).toContain('ext_cmd takeover');
    });
  });

  it('【转移】无 WebGPU（DemoUtils.startup 失败）时加入页仍然订阅实时流：自动进入联练加入、HUD 与联练面板照常刷新；不建会话、不发指令、不起节拍', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const before = FakeEventSource.instances.length;
      const page = loadCockpitPage({ search: JOIN_M5, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      // harness 的 DemoUtils.startup 恒抛（= 无 WebGPU）：启动流程的 catch 里加入页要继续 joinSession()
      expect(await waitUntil(() => FakeEventSource.instances.length > before)).toBe(true);
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      expect(es.url).toBe('http://sim.test/session/S1/live?seat=commander');
      expect(await waitUntil(() => page.hook.ready === false && page.hook.state.mode === 'live')).toBe(true);
      expect(page.hook.mode).toBe('live');
      expect(page.hook.state).toMatchObject({ liveState: 'connecting', seat: 'commander' });
      for (const id of ['btnStart', 'btnTakeover', 'btnRelease', 'btnResumeTick', 'btnClose']) expect(page.el(id).style.display, id).toBe('none');
      expect(page.el('jointPanel').style.display).toBe('');
      es.emit('hello', helloMsg({ authority: AUTH('manual', 'pilot') }));
      es.emit('frame', liveFrame(0));
      es.emit('frame', liveFrame(1, [ev(0.01, 'phase_entered', { phase: 'p1' }), ev(0.01, 'ext_cmd', { seat: 'pilot', role: 'pilot', kind: 'takeover' }), ev(0.01, 'control_authority', { seat: 'pilot', mode: 'manual' })]));
      expect(await waitUntil(() => page.el('jointFrames').textContent.includes('2 帧'))).toBe(true);
      expect(page.el('jointState').textContent).toContain('已连接');
      expect(page.el('authBadge').textContent).toBe('人工 · 席位 pilot（他席持权）');
      expect(page.record['phaseList']).toContain('p1');
      expect(page.record['timeline']).toContain('ext_cmd takeover');
      expect(page.el('btnAck').disabled).toBe(false);
      expect(page.intervals()).toBe(0);
      expect(api(srv)).toHaveLength(0);
      // 手动再 attach 一次也只换一条连接（不叠加）
      await page.hook.attach();
      expect(FakeEventSource.instances.length).toBe(before + 2);
      expect(es.closed).toBe(1);
    });
  });

  it('【转移】重复加入：旧 EventSource 被断开、旧连接回调不再改新会话的状态行；新连接照常', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: JOIN_M5, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      await page.hook.attach();
      const es1 = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      es1.emit('hello', helloMsg());
      await page.hook.attach();                                   // 第二次加入：换新 CockpitSession 与新连接
      const es2 = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      expect(es2).not.toBe(es1);
      expect(es1.closed).toBeGreaterThanOrEqual(1);
      es2.emit('hello', helloMsg({ expected_seq: 5, frames: 26 }));
      es2.emit('frame', liveFrame(25));
      es2.emit('frame', liveFrame(26));
      await waitUntil(() => page.el('jointFrames').textContent.includes('2 帧'));
      const st2 = page.el('statusText').textContent;
      expect(st2).toContain('已加入联练');
      expect(page.el('jointSid').textContent).toBe('S1');
      for (const fn of es1.listeners.get('closed') || []) fn({ data: JSON.stringify({ closed: true, steps: 1, frames: 1, end_reason: 'mission_done' }) });
      for (const fn of es1.listeners.get('hello') || []) fn({ data: JSON.stringify(helloMsg({ session_id: 'S1', expected_seq: 99, frames: 1 })) });
      for (const fn of es1.listeners.get('frame') || []) fn({ data: JSON.stringify(liveFrame(1)) });
      for (const fn of es1.listeners.get('error') || []) fn({});
      expect(page.el('statusText').textContent).toBe(st2);
      expect(page.hook.state).toMatchObject({ liveState: 'live', hellos: 1, frames: 2, expectedSeqAtHello: 5 });
      es2.emit('frame', liveFrame(27));
      expect(await waitUntil(() => page.el('jointFrames').textContent.includes('3 帧'))).toBe(true);
      expect(api(srv)).toHaveLength(0);
    });
  });

  it('【后置条件】加入页调 close()：不 POST /close、不写「会话已释放（服务端已落盘…）」，写明加入页不释放会话；流不断、状态不变', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: JOIN_M5, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      await page.hook.attach();
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      es.emit('hello', helloMsg());
      es.emit('frame', liveFrame(0));
      await waitUntil(() => page.el('jointFrames').textContent.includes('1 帧'));
      expect(await page.hook.close()).toBe(false);
      const st = page.el('statusText').textContent;
      expect(st).toContain('不释放会话');
      expect(st).not.toContain('已落盘');
      expect(st).not.toMatch(/^会话已释放/);
      expect(page.hook.state).toMatchObject({ liveState: 'live', closed: false, closedByServer: false });
      expect(es.closed).toBe(0);
      expect(api(srv)).toHaveLength(0);
      es.emit('frame', liveFrame(1));
      expect(await waitUntil(() => page.el('jointFrames').textContent.includes('2 帧'))).toBe(true);
    });
  });

  it('【前置条件】指挥席加入页「指挥放行」被服务端拒（409）：状态行「放行被拒：…」、HUD 记「被拒 1」、本地 rejected +1 且不置 stale；会话仍 live、续飞仍可点；服务端恢复后重点成功且状态行写本页席位', async () => {
    const srv = simServer();
    let reject = true;
    const gate = async (url: string, init?: any) => (String(url).endsWith('/cmd') && reject)
      ? { ok: false, status: 409, json: async () => ({ error: '会话已结束（end_reason=mission_done），请调用 /close' }) }
      : srv.fetchImpl(url, init);
    await withFakeFetch(gate, async () => {
      const page = loadCockpitPage({ search: `${JOIN_M5}&cmdSeat=the-boss`, fetchImpl: gate, eventSourceImpl: FakeEventSource });
      await page.hook.attach();
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      es.emit('hello', helloMsg({ authority: AUTH('auto', 'pilot', true) }));
      es.emit('frame', liveFrame(0));
      expect(await waitUntil(() => page.el('btnAck').disabled === false)).toBe(true);
      // 标准启动模板在 fetchSpec 之后才 bindUi()（无 WebGPU 分支里 harness 不走 demo()），等按钮接线完成再点，避免「点了没反应」的假红
      expect(await waitUntil(() => typeof page.el('btnAck').onclick === 'function')).toBe(true);
      page.el('btnAck').click();
      expect(await waitUntil(() => page.el('statusText').textContent.includes('放行被拒'))).toBe(true);
      expect(page.el('statusText').textContent).toContain('会话已结束');
      expect(page.hook.state).toMatchObject({ rejectedCommands: 1, networkErrors: 0, authorityStale: false, authority: AUTH('auto', 'pilot', true), liveState: 'live', status: 'ready' });
      expect(page.el('authBadge').textContent).toBe('交还待命（原地悬停）');
      expect(await waitUntil(() => page.el('hudFrames').textContent.includes('被拒 1'))).toBe(true);
      expect(page.el('btnResume').disabled).toBe(false);
      reject = false;
      page.el('btnAck').click();
      expect(await waitUntil(() => page.el('statusText').textContent.includes('指挥放行 ✓'))).toBe(true);
      // 加入页的成功状态行写本页席位（URL seat=），不是驾驶页的缺省指挥席参数 cmdSeat=the-boss
      expect(page.el('statusText').textContent).toContain('（席位 commander）');
      expect(page.el('statusText').textContent).not.toContain('the-boss');
      expect(page.hook.state).toMatchObject({ rejectedCommands: 1, commandsSent: 1, authorityStale: false });
    });
  });
});

// ═════════════ 2027-01-02 手感调参：TUNING_SPEC / 归一化 / URL 紧凑串 / 斜飞限圆 / 一阶指令平滑 / 手柄自检读数 ═════════════

describe('148 操作席页 · 手感调参（逻辑层：cockpit-session.js 直接执行）', () => {
  const C = cockpit as any;
  const KEYS7 = ['vHorizMps', 'vVertMps', 'yawRateRadS', 'stickDeadzone', 'stickExpo', 'smoothTauS', 'diagClamp'];
  const r6 = (x: number) => Math.round(x * 1e6) / 1e6 + 0;
  /** 新缺省（主人 2027-01-02 拍板 B 档）：归一化的基准；与模块级 DEFAULT_TUNING 同值、键序不同 */
  const DEF = { vHorizMps: 5, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, smoothTauS: 0.16, diagClamp: 'circle', controlHz: 20, requestTimeoutMs: 8000 };
  const ALPHA16 = 1 - Math.exp(-0.05 / 0.16);   // dt = 0.05 s、新缺省 τ = 0.16 s 的一阶系数 ≈ 0.268384
  /** 镜像「输入轴 → 目标指令（含 circle 限圆）」：期望值独立算出，不从被测对象抄 */
  const mirrorTarget = (a: any, t: any) => {
    const c1 = (x: number) => (Number.isFinite(x) ? Math.max(-1, Math.min(1, x)) : 0);
    let vx = c1(a.forward) * t.vHorizMps, vy = c1(a.strafe) * t.vHorizMps;
    if (t.diagClamp === 'circle') { const h = Math.hypot(vx, vy); if (h > t.vHorizMps) { const k = t.vHorizMps / h; vx *= k; vy *= k; } }
    return { vx: r6(vx), vy: r6(vy), vz: r6(c1(a.up) * t.vVertMps), yaw_rate: r6(c1(a.yaw) * t.yawRateRadS) };
  };
  /** 镜像一阶平滑（含「取整后停在原处就朝目标挪一格」）：期望值独立算出 */
  const mirrorShape = (prev: any, target: any, alpha: number) => Object.fromEntries(CH.map((k) => {
    const p = prev && Number.isFinite(prev[k]) ? prev[k] : 0, tg = target && Number.isFinite(target[k]) ? target[k] : 0;
    let v = r6(p + (tg - p) * alpha);
    if (v === p && tg !== p) v = r6(p + Math.sign(tg - p) * 1e-6);
    return [k, v];
  }));
  const ALPHA02 = 1 - Math.exp(-0.05 / 0.2);   // dt = 0.05 s、τ = 0.2 s 的一阶系数 ≈ 0.221199
  const CH = ['vx', 'vy', 'vz', 'yaw_rate'];
  const ctl = (srv: any) => srv.calls.filter((c: any) => c.kind === 'call' && /\/cmd$/.test(c.path) && c.body && c.body.kind === 'control').map((c: any) => c.body.payload);
  const ax = (o: Partial<{ forward: number; strafe: number; up: number; yaw: number }> = {}) => ({ forward: 0, strafe: 0, up: 0, yaw: 0, ...o });

  it('【前置条件】TUNING_SPEC：7 个可调项（键 / 别名 / 范围 / 步长 / 缺省 / 单位）与 COCKPIT_TUNING 一致，上限不超服务端包线；缺省 = 主人 2027-01-02 拍板的 B 档（diagClamp=circle、smoothTauS=0.16）', () => {
    const T = C.COCKPIT_TUNING;
    expect(Object.keys(T)).toEqual(['controlHz', 'vHorizMps', 'vVertMps', 'yawRateRadS', 'stickDeadzone', 'stickExpo', 'requestTimeoutMs', 'diagClamp', 'smoothTauS']);
    expect(T).toEqual(DEFAULT_TUNING);                        // 缺省 = 主人拍板的 B 档（节拍 / 超时不变）
    expect(T).toMatchObject({ controlHz: 20, vHorizMps: 5.0, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, requestTimeoutMs: 8000, diagClamp: 'circle', smoothTauS: 0.16 });
    expect(Object.isFrozen(T)).toBe(true);
    expect(Object.isFrozen(C.TUNING_SPEC)).toBe(true);
    const table: Record<string, any[]> = {
      vHorizMps: ['vHoriz', 'm/s', 0.5, 10, 0.1],
      vVertMps: ['vVert', 'm/s', 0.2, 5, 0.1],
      yawRateRadS: ['yaw', 'rad/s', 0.2, 1.5, 0.05],
      stickDeadzone: ['dz', '', 0, 0.4, 0.01],
      stickExpo: ['expo', '', 0.5, 3, 0.05],
      smoothTauS: ['tau', 's', 0, 0.4, 0.02],
    };
    expect(C.TUNING_SPEC.map((p: any) => p.key)).toEqual(KEYS7);
    const aliases: string[] = [];
    for (const p of C.TUNING_SPEC) {
      expect(Object.isFrozen(p), p.key).toBe(true);
      expect(typeof p.label, p.key).toBe('string');
      expect(p.label.length, p.key).toBeGreaterThan(0);
      expect(p.def, `${p.key}.def 应等于 COCKPIT_TUNING`).toBe(T[p.key]);
      aliases.push(p.alias);
      const row = table[p.key];
      if (!row) {
        expect(p.key).toBe('diagClamp');
        expect(p.alias).toBe('diag');
        expect(p.values).toEqual(['square', 'circle']);
        expect(Object.isFrozen(p.values)).toBe(true);
        continue;
      }
      expect([p.alias, p.unit, p.min, p.max, p.step], p.key).toEqual(row);
      // 缺省与 max 都落在步长格点上（min + k×step）
      expect((p.def - p.min) / p.step, `${p.key} 缺省不在步长格点上`).toBeCloseTo(Math.round((p.def - p.min) / p.step), 6);
      expect((p.max - p.min) / p.step, `${p.key} max 不在步长格点上`).toBeCloseTo(Math.round((p.max - p.min) / p.step), 6);
    }
    expect(new Set(aliases).size).toBe(7);
    expect(aliases).toEqual(['vHoriz', 'vVert', 'yaw', 'dz', 'expo', 'tau', 'diag']);
    // 7 项缺省逐一钉死 = vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.16,diag=circle；都落在步长格点上（上面已验）
    expect(Object.fromEntries(C.TUNING_SPEC.map((p: any) => [p.key, p.def]))).toEqual({ vHorizMps: 5, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, smoothTauS: 0.16, diagClamp: 'circle' });
    expect(C.tuningToParam(Object.fromEntries(C.TUNING_SPEC.map((p: any) => [p.key, p.def])))).toBe('');   // 全缺省 → 空串
    // 服务端包线：control 每轴 ≤ 10 m/s、yaw_rate ≤ 1.5 rad/s
    expect(C.TUNING_SPEC[0].max).toBeLessThanOrEqual(10);
    expect(C.TUNING_SPEC[1].max).toBeLessThanOrEqual(10);
    expect(C.TUNING_SPEC[2].max).toBeLessThanOrEqual(1.5);
    for (const name of ['normalizeTuning', 'parseTuning', 'tuningToParam', 'shapeCommand', 'gamepadReadout']) expect(typeof C[name], name).toBe('function');
  });

  it('【状态】normalizeTuning：数值按步长取整并 clamp 到范围、非有限数回退 base（不是缺省值）、数字串认、diagClamp 只认 square / circle、controlHz 与 requestTimeoutMs 不收（保持 base）', () => {
    const n = C.normalizeTuning;
    expect(n({})).toEqual(DEF);
    expect(n(undefined)).toEqual(DEF);
    for (const bad of [null, 'vHoriz=5', 42, [], NaN]) expect(n(bad)).toEqual(DEF);
    expect(n({})).not.toBe(n({}));
    expect(Object.keys(n({})).sort()).toEqual(Object.keys(DEF).sort());
    // clamp
    expect(n({ vHorizMps: 999, vVertMps: 0.05, yawRateRadS: 9, stickDeadzone: 0.99, stickExpo: 10, smoothTauS: 9, diagClamp: 'circle' })).toEqual({ ...DEF, vHorizMps: 10, vVertMps: 0.2, yawRateRadS: 1.5, stickDeadzone: 0.4, stickExpo: 3, smoothTauS: 0.4, diagClamp: 'circle' });
    expect(n({ vHorizMps: -5, vVertMps: -1, yawRateRadS: 0, stickDeadzone: -1, stickExpo: 0.1, smoothTauS: -0.5 })).toEqual({ ...DEF, vHorizMps: 0.5, vVertMps: 0.2, yawRateRadS: 0.2, stickDeadzone: 0, stickExpo: 0.5, smoothTauS: 0 });
    // 步长取整：滑杆显示值与实际生效值始终一致
    expect(n({ vHorizMps: 3.14, yawRateRadS: 1.23, stickExpo: 1.52, smoothTauS: 0.163, stickDeadzone: 0.123 })).toMatchObject({ vHorizMps: 3.1, yawRateRadS: 1.25, stickExpo: 1.5, smoothTauS: 0.16, stickDeadzone: 0.12 });
    for (const [p, v] of [['vHorizMps', 0.7], ['vVertMps', 2.5], ['yawRateRadS', 0.85], ['stickDeadzone', 0.2], ['stickExpo', 2.35], ['smoothTauS', 0.14]] as Array<[string, number]>) {
      expect(n({ [p]: v })[p], `${p}=${v} 应原样保留`).toBe(v);
    }
    // 非有限 / 非法 → 回退 base
    const base6 = { ...C.COCKPIT_TUNING, vHorizMps: 6, vVertMps: 3, stickExpo: 2, diagClamp: 'circle' };
    expect(n({ vHorizMps: NaN, vVertMps: Infinity, yawRateRadS: 'abc', stickDeadzone: undefined, stickExpo: null, smoothTauS: {}, diagClamp: 'round' }, base6)).toEqual({ ...DEF, vHorizMps: 6, vVertMps: 3, stickExpo: 2, diagClamp: 'circle' });
    expect(n({ vHorizMps: NaN }).vHorizMps).toBe(5);                      // 回退缺省（新缺省 5）
    expect(n({ smoothTauS: -Infinity }).smoothTauS).toBe(0.16);
    // 滑杆给的是字符串：认数字串，空串 / 空白 / 垃圾串回退
    expect(n({ vHorizMps: '4.5', smoothTauS: '0.2' })).toMatchObject({ vHorizMps: 4.5, smoothTauS: 0.2 });
    expect(n({ vHorizMps: '', vVertMps: '  ', yawRateRadS: '5abc' })).toMatchObject({ vHorizMps: 5, vVertMps: 2.5, yawRateRadS: 1.2 });
    // diagClamp 只认两个值：合法值原样生效（square 在新缺省下是非缺省项，照样可选）；非法值回退 base（缺省 base = circle；显式 square 的 base 仍是 square）
    expect(n({ diagClamp: 'circle' }).diagClamp).toBe('circle');
    expect(n({ diagClamp: 'square' }).diagClamp).toBe('square');
    for (const bad of ['CIRCLE', 'round', 1, true, null]) {
      expect(n({ diagClamp: bad }).diagClamp).toBe('circle');
      expect(n({ diagClamp: bad }, { ...C.COCKPIT_TUNING, diagClamp: 'square' }).diagClamp).toBe('square');
    }
    // 旧缺省要逐项显式给才回得去（不再是「不给就是旧值」）
    expect(n({ vHorizMps: 3, vVertMps: 1.5, yawRateRadS: 1, stickDeadzone: 0.12, stickExpo: 1, smoothTauS: 0, diagClamp: 'square' })).toEqual(LEGACY_TUNING);
    // controlHz / requestTimeoutMs 不接受运行期修改：保持 base
    expect(n({ controlHz: 50, requestTimeoutMs: 1, vHorizMps: 4 })).toEqual({ ...DEF, vHorizMps: 4 });
    expect(n({ controlHz: 50, requestTimeoutMs: 1 }, { ...C.COCKPIT_TUNING, controlHz: 10, requestTimeoutMs: 50 })).toEqual({ ...DEF, controlHz: 10, requestTimeoutMs: 50 });
  });

  it('【状态】parseTuning：紧凑串别名与全名都认；非法项进 ignored（不改值、不改缺省）；越界 clamp 并计入 applied；空串 / 非字符串 = 缺省', () => {
    const p = C.parseTuning;
    expect(p('vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.2,diag=circle')).toEqual({
      tuning: { ...DEF, vHorizMps: 5, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, smoothTauS: 0.2, diagClamp: 'circle' },
      applied: KEYS7, ignored: [],
    });
    // 主人拍板的原串：7 项写全且都等于新缺省 → tuning = DEF、applied 仍记全 7 项；空串 = 缺省
    expect(p(DECIDED_PARAM)).toEqual({ tuning: DEF, applied: KEYS7, ignored: [] });
    // 旧缺省的写法现在是「全非缺省」组合：逐项生效（含 tau=0）
    expect(p(LEGACY_PARAM)).toEqual({ tuning: LEGACY_TUNING, applied: KEYS7, ignored: [] });
    expect(p('vHorizMps=4, vVertMps=2 , yawRateRadS=0.8,stickDeadzone=0.1,stickExpo=2,smoothTauS=0.1,diagClamp=circle')).toEqual({
      tuning: { ...DEF, vHorizMps: 4, vVertMps: 2, yawRateRadS: 0.8, stickDeadzone: 0.1, stickExpo: 2, smoothTauS: 0.1, diagClamp: 'circle' },
      applied: KEYS7, ignored: [],
    });
    for (const empty of ['', '   ', ' , ,', undefined, null, 5, {}]) expect(p(empty)).toEqual({ tuning: DEF, applied: [], ignored: [] });
    // 越界：clamp 后照常生效并计入 applied
    expect(p('vHoriz=50,tau=9,yaw=0,vVert=-3,dz=2,expo=99')).toEqual({ tuning: { ...DEF, vHorizMps: 10, vVertMps: 0.2, yawRateRadS: 0.2, stickDeadzone: 0.4, stickExpo: 3, smoothTauS: 0.4 }, applied: ['vHorizMps', 'smoothTauS', 'yawRateRadS', 'vVertMps', 'stickDeadzone', 'stickExpo'], ignored: [] });   // applied 按紧凑串里的出现顺序
    expect(p('tau=-0.1').tuning.smoothTauS).toBe(0);
    // 非法项：未知键 / 非数字 / 空值 / 枚举外 / 想改节拍与超时 → 忽略并原样回报
    const bad = p('foo=1,vHoriz=abc,expo=,diag=round,controlHz=50,requestTimeoutMs=1,yaw=,=5,vHoriz,vHorizMps=NaN,tau=Infinity');
    expect(bad).toEqual({ tuning: DEF, applied: [], ignored: ['foo=1', 'vHoriz=abc', 'expo=', 'diag=round', 'controlHz=50', 'requestTimeoutMs=1', 'yaw=', '=5', 'vHoriz', 'vHorizMps=NaN', 'tau=Infinity'] });
    // 混排：合法的生效、非法的回报；同一项后写的赢（applied 不重复）
    expect(p('vHoriz=2,foo=1,expo=1.5,vHoriz=4,bad')).toEqual({ tuning: { ...DEF, vHorizMps: 4, stickExpo: 1.5 }, applied: ['vHorizMps', 'stickExpo'], ignored: ['foo=1', 'bad'] });
    // base：没写到的项沿用 base
    // vVertMps=1.5 是旧缺省、现在不是缺省 —— 才分得清「沿用 base」与「回缺省」
    expect(p('vHoriz=4', { ...C.COCKPIT_TUNING, vVertMps: 1.5 }).tuning).toEqual({ ...DEF, vHorizMps: 4, vVertMps: 1.5 });
    expect(p('vHoriz=4', { ...C.COCKPIT_TUNING, vVertMps: 1.5 }).applied).toEqual(['vHorizMps']);
  });

  it('【后置条件】tuningToParam：只写与缺省（B 档）不同的项（别名、按 TUNING_SPEC 顺序）；往返 parse(tuningToParam(x)).tuning 深等于 x', () => {
    const tp = C.tuningToParam;
    expect(tp(C.COCKPIT_TUNING)).toBe('');
    expect(tp(C.normalizeTuning({}))).toBe('');
    expect(tp({ vHorizMps: 3 })).toBe('vHoriz=3');                      // 旧缺省值现在是非缺省项
    expect(tp({ diagClamp: 'square' })).toBe('diag=square');
    expect(tp({ smoothTauS: 0.2 })).toBe('tau=0.2');
    expect(tp({ smoothTauS: 0 })).toBe('tau=0');                        // τ=0（直通）也是非缺省项：要显式写出才选得到
    // 与缺省（B 档）同值的项不写：单项不写、主人拍板的全串也不写
    expect(tp({ vHorizMps: 5 })).toBe('');
    expect(tp({ diagClamp: 'circle' })).toBe('');
    expect(tp({ smoothTauS: 0.16 })).toBe('');
    expect(tp(C.parseTuning(DECIDED_PARAM).tuning)).toBe('');
    // 全部非缺省的串（旧缺省的写法）：往返原样
    const ALL = LEGACY_PARAM;
    expect(tp(C.parseTuning(ALL).tuning)).toBe(ALL);
    // 乱序 / 全名 / 越界写法 → 规范成同一串（地址栏里只有这一种写法）
    expect(tp(C.parseTuning('diag=square,expo=1,vHorizMps=50,tau=0,yaw=1,dz=0.12,vVert=1.5').tuning)).toBe('vHoriz=10,vVert=1.5,yaw=1,dz=0.12,expo=1,tau=0,diag=square');
    // 往返：缺省、逐项单独改、全改、若干格点组合
    const samples: any[] = [{}];
    for (const k of KEYS7) for (const v of (k === 'diagClamp' ? ['square'] : [0.5, 1, 2.7, 9])) samples.push({ [k]: v });
    samples.push({ vHorizMps: 7.3, vVertMps: 0.4, yawRateRadS: 0.85, stickDeadzone: 0.33, stickExpo: 2.35, smoothTauS: 0.36, diagClamp: 'square' });
    samples.push(C.parseTuning(DECIDED_PARAM).tuning);                    // 全缺省：紧凑串是空串，parse('') 回来仍是它
    for (const s of samples) {
      const x = C.normalizeTuning(s);
      const str = tp(x);
      const back = C.parseTuning(str);
      expect(back.tuning, str).toEqual(x);
      expect(back.ignored, str).toEqual([]);
      expect(tp(back.tuning), str).toBe(str);
    }
    expect(tp(C.parseTuning('vHoriz=10,vVert=5,yaw=1.5,dz=0.4,expo=3,tau=0.4,diag=square').tuning)).toBe('vHoriz=10,vVert=5,yaw=1.5,dz=0.4,expo=3,tau=0.4,diag=square');   // 七项全非缺省才七项都写
    // 输入未归一化：先归一化再写（不会写出越界值 / 非法枚举）
    expect(tp({ vHorizMps: 99, diagClamp: 'x' })).toBe('vHoriz=10');
  });

  it('【后置条件】commandFromAxes：显式 square 输出与改动前逐位相同（旧缺省 / 新缺省只把限圆改回 square；与旧算式逐位对拍）；circle 在合速度超上限时 vx / vy 同比例缩到 hypot = vHorizMps（方向不变）；单轴与 square 相同；新缺省即 circle', () => {
    const legacy = (a: any, t: any) => {
      const c1 = (x: number) => (Number.isFinite(x) ? Math.max(-1, Math.min(1, x)) : 0);
      return { vx: r6(c1(a.forward) * t.vHorizMps), vy: r6(c1(a.strafe) * t.vHorizMps), vz: r6(c1(a.up) * t.vVertMps), yaw_rate: r6(c1(a.yaw) * t.yawRateRadS) };
    };
    const grid = [0, 0.25, 0.6, 1, -1, -0.3, 1e-9, NaN, Infinity, undefined, 7];
    // square 不再是缺省：逐个显式给 diagClamp='square'（旧缺省 / 新缺省只改限圆 / 另给上限 / 脏枚举值）
    const SQ = { diagClamp: 'square' };
    const tunings = [
      LEGACY_TUNING, { ...C.COCKPIT_TUNING, ...SQ }, C.normalizeTuning(SQ),
      C.normalizeTuning({ ...SQ, vHorizMps: 5, vVertMps: 4, yawRateRadS: 1.5, smoothTauS: 0.2 }), { ...SQ, vHorizMps: 7, vVertMps: 2, yawRateRadS: 0.9 },
      { ...C.normalizeTuning({ vHorizMps: 6 }), diagClamp: undefined },
    ];
    let n = 0;
    for (const t of tunings) for (const f of grid) for (const s of grid) for (const u of [0, 1, -0.5]) for (const y of [0, 1, -1]) {
      const got = C.commandFromAxes({ forward: f, strafe: s, up: u, yaw: y }, t);
      const want = legacy({ forward: f, strafe: s, up: u, yaw: y }, t);
      for (const k of CH) if (!Object.is(got[k], want[k])) expect.fail(`${k} 与旧算式不逐位相同: 输入 ${JSON.stringify([f, s, u, y])} 得 ${got[k]} 期望 ${want[k]}`);
      n += 1;
    }
    expect(n).toBeGreaterThan(5000);
    // 新缺省（2027-01-02 拍板）就是 circle：满杆斜飞 W+D（带 R 升、Q 转向）被限到合速度 vHorizMps=5、方向不变；单轴满杆不受限圆影响
    expect(C.COCKPIT_TUNING.diagClamp).toBe('circle');
    const D0 = C.commandFromAxes(ax({ forward: 1, strafe: -1, up: 1, yaw: 1 }));
    expect(D0).toEqual({ vx: 3.535534, vy: -3.535534, vz: 2.5, yaw_rate: 1.2 });
    expect(Math.hypot(D0.vx, D0.vy)).toBeCloseTo(5, 6);
    expect(D0.vx / D0.vy).toBe(-1);
    expect(C.commandFromAxes(ax({ forward: 1 }))).toEqual({ vx: 5, vy: 0, vz: 0, yaw_rate: 0 });
    expect(C.commandFromAxes(ax({ strafe: -0.5, up: -1 }))).toEqual({ vx: 0, vy: -2.5, vz: -2.5, yaw_rate: 0 });
    // 同一杆量在限圆改回 square 时是 (5, −5) —— 限圆确实生效
    expect(C.commandFromAxes(ax({ forward: 1, strafe: -1, up: 1, yaw: 1 }), { ...C.COCKPIT_TUNING, ...SQ })).toEqual({ vx: 5, vy: -5, vz: 2.5, yaw_rate: 1.2 });
    expect(D0).toEqual(C.commandFromAxes(ax({ forward: 1, strafe: -1, up: 1, yaw: 1 }), { ...LEGACY_TUNING, diagClamp: 'circle', vHorizMps: 5, vVertMps: 2.5, yawRateRadS: 1.2 }));
    // circle：满杆斜飞 → 合速度恰为上限、两轴同比例、方向不变（上限显式取旧缺省 3 m/s：下面的数值按 3 写）
    const cir = { ...LEGACY_TUNING, diagClamp: 'circle' };
    const d = C.commandFromAxes(ax({ forward: 1, strafe: 1 }), cir);
    expect(d).toEqual({ vx: 2.12132, vy: 2.12132, vz: 0, yaw_rate: 0 });
    expect(Math.hypot(d.vx, d.vy)).toBeLessThanOrEqual(3);
    expect(Math.hypot(d.vx, d.vy)).toBeGreaterThan(2.999);
    // 0.8 / 0.8：方形合速度 3.394 > 3 → 缩到 3（两轴同缩为 2.12132）
    expect(C.commandFromAxes(ax({ forward: 0.8, strafe: 0.8 }), cir)).toEqual({ vx: 2.12132, vy: 2.12132, vz: 0, yaw_rate: 0 });
    // 0.6 / 0.6：方形合速度 2.546 未超上限 3 → 不缩放，与 square 逐位相同
    expect(C.commandFromAxes(ax({ forward: 0.6, strafe: 0.6 }), cir)).toEqual({ vx: 1.8, vy: 1.8, vz: 0, yaw_rate: 0 });
    expect(C.commandFromAxes(ax({ forward: 0.6, strafe: 0.6 }), cir)).toEqual(C.commandFromAxes(ax({ forward: 0.6, strafe: 0.6 }), { ...cir, diagClamp: 'square' }));
    // 反向斜飞、其它上限：方向保持（比值不变）、合速度 ≤ 上限
    const d5 = C.commandFromAxes(ax({ forward: 1, strafe: -1 }), { ...cir, vHorizMps: 5 });
    expect(d5).toEqual({ vx: 3.535534, vy: -3.535534, vz: 0, yaw_rate: 0 });
    expect(Math.hypot(d5.vx, d5.vy)).toBeLessThanOrEqual(5 + 1e-6);
    const d9 = C.commandFromAxes(ax({ forward: 0.5, strafe: -0.9 }), cir);
    expect(d9.vx / d9.vy).toBeCloseTo(1.5 / -2.7, 5);
    expect(Math.hypot(d9.vx, d9.vy)).toBeCloseTo(3, 5);
    expect(d9.vx).toBeLessThan(1.5);
    expect(d9).toEqual({ vx: 1.456929, vy: -2.622472, vz: 0, yaw_rate: 0 });
    // 只有一轴非零：circle 与 square 逐位相同；升降 / 偏航通道不受斜飞限圆影响
    for (const t of [cir, C.normalizeTuning({ diagClamp: 'circle', vHorizMps: 10 })]) {
      for (const a of [ax({ forward: 1 }), ax({ strafe: -0.6 }), ax({ up: 1, yaw: -1 }), ax({ forward: 0.2, up: -1 }), ax({})]) {
        expect(C.commandFromAxes(a, t)).toEqual(legacy(a, t));
      }
      const both = C.commandFromAxes(ax({ forward: 0.7, strafe: 0.2, up: 0.5, yaw: -0.25 }), t);
      expect(both.vz).toBe(legacy(ax({ up: 0.5 }), t).vz);
      expect(both.yaw_rate).toBe(legacy(ax({ yaw: -0.25 }), t).yaw_rate);
    }
    // 脏输入仍全是有限数、无 −0
    for (const a of [undefined, null, {}, ax({ forward: NaN, strafe: Infinity, up: 'x' as any, yaw: 9 })]) {
      const c = C.commandFromAxes(a, cir);
      for (const k of CH) { expect(Number.isFinite(c[k])).toBe(true); expect(Object.is(c[k], -0)).toBe(false); }
    }
  });

  it('【状态】手柄映射：raw 0.5 在 dz=0.12、expo 1 / 1.5 / 2 下的值 = ((0.5−dz)/(1−dz))^expo；改死区 / 曲线只影响手柄，键盘仍是满杆 ±1', () => {
    // 旧缺省死区 0.12 显式给（新缺省是 0.08）：同一 raw 0.5 在 expo 1 / 1.5 / 2 下
    const re = (0.5 - 0.12) / (1 - 0.12);
    for (const [expo, want] of [[1, re], [1.5, Math.pow(re, 1.5)], [2, re * re]] as Array<[number, number]>) {
      const t = C.normalizeTuning({ stickDeadzone: 0.12, stickExpo: expo });
      const a = C.axesFromGamepad({ axes: [-0.5, -0.5, -0.5, -0.5] }, t);
      for (const k of ['forward', 'strafe', 'up', 'yaw']) expect(a[k], `expo=${expo} ${k}`).toBeCloseTo(want, 12);
      expect(C.axesFromGamepad({ axes: [0.5, 0.5, 0.5, 0.5] }, t).forward, `expo=${expo} 反推`).toBeCloseTo(-want, 12);
    }
    expect(Math.pow(re, 1.5)).toBeCloseTo(0.28376, 5);
    expect(re * re).toBeCloseTo(0.186467, 5);
    expect(re).toBeCloseTo(0.431818, 6);
    // 新缺省（dz=0.08、expo=1.5）：raw 0.5 → ((0.5−0.08)/0.92)^1.5 ≈ 0.308455；四轴同值、反推同值反号
    const reNew = Math.pow((0.5 - 0.08) / (1 - 0.08), 1.5);
    for (const k of ['forward', 'strafe', 'up', 'yaw']) {
      expect(C.axesFromGamepad({ axes: [-0.5, -0.5, -0.5, -0.5] })[k], `新缺省 ${k}`).toBeCloseTo(reNew, 12);
      expect(C.axesFromGamepad({ axes: [0.5, 0.5, 0.5, 0.5] })[k], `新缺省反推 ${k}`).toBeCloseTo(-reNew, 12);
    }
    expect(reNew).toBeCloseTo(0.308455, 6);
    // 死区内的量归零；死区外的重新映射到 0..1
    const dz2 = C.normalizeTuning({ stickDeadzone: 0.2, stickExpo: 1 });   // 死区 0.2 + 线性（新缺省 expo 是 1.5，显式改回 1 才是线性重映射）
    expect(C.axesFromGamepad({ axes: [-0.5, 0, 0, 0] }, dz2).strafe).toBeCloseTo((0.5 - 0.2) / 0.8, 12);
    expect(C.axesFromGamepad({ axes: [-0.2, 0, 0, 0] }, dz2).strafe).toBe(0);
    // 键盘不受死区 / 曲线影响：满杆
    const t2 = C.normalizeTuning({ stickDeadzone: 0.4, stickExpo: 3, vHorizMps: 5, vVertMps: 1.5, yawRateRadS: 1, diagClamp: 'square' });   // 限圆 / 上限显式给
    expect(C.axesFromKeys(['KeyW'])).toEqual({ forward: 1, strafe: 0, up: 0, yaw: 0 });
    expect(C.commandFromAxes(C.axesFromKeys(['KeyW', 'KeyD', 'KeyR', 'KeyQ']), t2)).toEqual({ vx: 5, vy: -5, vz: 1.5, yaw_rate: 1 });
    // 键盘满杆在新缺省下 = circle + 新上限：W+D+R+Q → (5/√2, −5/√2, 2.5, 1.2)
    expect(C.commandFromAxes(C.axesFromKeys(['KeyW', 'KeyD', 'KeyR', 'KeyQ']))).toEqual({ vx: 3.535534, vy: -3.535534, vz: 2.5, yaw_rate: 1.2 });
  });

  it('【转移】setTuning：运行期改 → 下一拍 control payload 即按新值（速度 / 转向 / 斜飞限圆；缺省 τ=0.16 下是朝新目标走一步，τ=0 下即直通）；未给的键保持当前值、非法值不动；getTuning / 快照 tuning 同步', async () => {
    const srv = fakeServer({ cmd: authCmd() });
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });          // 新缺省：circle + τ=0.16
    await s.create();
    expect(s.getTuning()).toEqual(DEF);
    expect(s.snapshot().tuning).toEqual(DEF);
    expect(s.getTuning()).not.toBe(s.getTuning());           // 每次给副本：外部改不进来
    s.getTuning().vHorizMps = 99;
    expect(s.getTuning().vHorizMps).toBe(5);
    // 缺省自带 τ=0.16 平滑：持权首拍 = 目标 × α16（≈ 0.268384）；运行期改上限 → 下一拍的目标跟着变，下发值 = 上一拍朝新目标走一步
    await s.takeover();
    await s.tickOnce(ax({ forward: 1 }));
    const q1 = ctl(srv).at(-1);
    expect(q1).toEqual(mirrorShape(null, { vx: 5, vy: 0, vz: 0, yaw_rate: 0 }, ALPHA16));
    expect(q1).toEqual({ vx: 1.341922, vy: 0, vz: 0, yaw_rate: 0 });
    s.setTuning({ vHorizMps: 6 });
    expect(s.getTuning()).toEqual({ ...DEF, vHorizMps: 6 });
    await s.tickOnce(ax({ forward: 1 }));
    expect(ctl(srv).at(-1)).toEqual(mirrorShape(q1, { vx: 6, vy: 0, vz: 0, yaw_rate: 0 }, ALPHA16));
    expect(ctl(srv).at(-1).vx).toBeGreaterThan(q1.vx);
    // 显式关掉平滑、换回方形：下面逐步验「改哪项、下一拍 payload 就按哪项」——数值一眼可核
    s.setTuning({ vHorizMps: 3, vVertMps: 1.5, yawRateRadS: 1, stickDeadzone: 0.12, stickExpo: 1, smoothTauS: 0, diagClamp: 'square' });
    expect(s.getTuning()).toEqual(LEGACY_TUNING);            // 7 项全给：运行期也回得到旧缺省
    await s.tickOnce(ax({ forward: 1, strafe: 0.5 }));
    expect(ctl(srv).at(-1)).toEqual({ vx: 3, vy: 1.5, vz: 0, yaw_rate: 0 });
    s.setTuning({ vHorizMps: 5, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5 });
    expect(s.getTuning()).toEqual({ ...DEF, smoothTauS: 0, diagClamp: 'square' });   // 速度 / 转向 / 死区 / 曲线回新缺省，τ 与限圆保持显式给的旧值
    expect(s.snapshot().tuning).toEqual({ ...DEF, smoothTauS: 0, diagClamp: 'square' });
    await s.tickOnce(ax({ forward: 1, strafe: 0.5, up: -1, yaw: 1 }));
    expect(ctl(srv).at(-1)).toEqual({ vx: 5, vy: 2.5, vz: -2.5, yaw_rate: 1.2 });
    // 斜飞限圆：换成 circle → 满杆斜飞合速度 = 上限 5
    s.setTuning({ diagClamp: 'circle' });
    await s.tickOnce(ax({ forward: 1, strafe: -1 }));
    expect(ctl(srv).at(-1)).toEqual({ vx: 3.535534, vy: -3.535534, vz: 0, yaw_rate: 0 });
    // 只改一项：其余保持
    s.setTuning({ stickExpo: 2 });
    expect(s.getTuning()).toEqual({ ...DEF, stickExpo: 2, smoothTauS: 0 });
    // 非法回退当前值、越界 clamp、想改节拍与超时无效
    s.setTuning({ vHorizMps: 'abc', vVertMps: 99, controlHz: 50, requestTimeoutMs: 1 });
    expect(s.getTuning()).toEqual({ ...DEF, vVertMps: 5, stickExpo: 2, smoothTauS: 0 });
    s.setTuning(undefined);
    expect(s.getTuning().vHorizMps).toBe(5);
    // 运行期把 τ 调回缺省 0.16：下一拍重新从当前下发值平滑起步（朝新目标走一步，不跳变）
    s.setTuning({ smoothTauS: 0.16 });
    expect(s.getTuning()).toEqual({ ...DEF, vVertMps: 5, stickExpo: 2 });   // 垂直上限仍是上一步 clamp 出来的 5、曲线仍是 2：没给的项保持当前值
    const qPrev = ctl(srv).at(-1);
    await s.tickOnce(ax({ forward: 1 }));
    const q2 = ctl(srv).at(-1);
    expect(q2).toEqual(mirrorShape(qPrev, { vx: 5, vy: 0, vz: 0, yaw_rate: 0 }, ALPHA16));
    expect(q2.vx).toBeGreaterThan(qPrev.vx);
    expect(Math.abs(q2.vy)).toBeLessThan(Math.abs(qPrev.vy));
    // 构造时给 tuning：同样归一化
    const s2 = mkSession({}, { tuning: { vHorizMps: 4, diagClamp: 'square', yawRateRadS: 99, smoothTauS: 0.2 } });
    expect(s2.getTuning()).toEqual({ ...DEF, vHorizMps: 4, yawRateRadS: 1.5, diagClamp: 'square', smoothTauS: 0.2 });
    expect(s2.snapshot().tuning).toEqual(s2.getTuning());
    // 构造时给旧缺省的紧凑串：逐项回得去（旧行为仍可选）
    const s3 = mkSession({}, { tuning: C.parseTuning(LEGACY_PARAM).tuning });
    expect(s3.getTuning()).toEqual(LEGACY_TUNING);
  });

  it('【不变量】shapeCommand：τ≤0 或 prev 为空 → 原样返回 target（同一对象）；τ>0 每通道 r6(prev + (target−prev)×(1−e^(−dt/τ)))、夹在 prev 与 target 之间不超调、从零起步首拍 = target×α、有限拍内精确贴齐', () => {
    const sh = C.shapeCommand;
    const tgt = { vx: 1, vy: -0.5, vz: 0.25, yaw_rate: 1 };
    const prev = { vx: 0.3, vy: -0.1, vz: 0, yaw_rate: 0.5 };
    const keepPrev = { ...prev }, keepTgt = { ...tgt };
    expect(sh(null, tgt, 0.05, 0.2)).toBe(tgt);
    expect(sh(undefined, tgt, 0.05, 0.2)).toBe(tgt);
    expect(sh(prev, tgt, 0.05, 0)).toBe(tgt);            // τ=0 直通
    expect(sh(prev, tgt, 0.05, -0.1)).toBe(tgt);
    expect(sh(prev, tgt, 0.05, NaN)).toBe(tgt);
    expect(sh(prev, tgt, 0, 0.2)).toBe(tgt);             // dt 非法：直通
    expect(sh(prev, tgt, NaN, 0.2)).toBe(tgt);
    expect(sh(prev, undefined, 0.05, 0.2)).toBeUndefined();
    const out = sh(prev, tgt, 0.05, 0.2);
    expect(out).not.toBe(tgt);
    expect(Object.keys(out)).toEqual(CH);
    for (const k of CH) {
      expect(out[k], k).toBe(r6(prev[k] + (tgt[k] - prev[k]) * ALPHA02));
      expect(out[k]).toBeGreaterThanOrEqual(Math.min(prev[k], tgt[k]));
      expect(out[k]).toBeLessThanOrEqual(Math.max(prev[k], tgt[k]));
    }
    expect(prev).toEqual(keepPrev);                      // 不改入参
    expect(tgt).toEqual(keepTgt);
    // 从零起步首拍 = target × α（≈ 0.221199）
    const first = sh({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 }, tgt, 0.05, 0.2);
    expect(first.yaw_rate).toBe(r6(ALPHA02));
    expect(first.yaw_rate).toBe(r6(1 * ALPHA02));
    expect(first.yaw_rate).toBeGreaterThan(0.22);
    expect(first.yaw_rate).toBeLessThan(0.222);
    expect(first.vy).toBe(r6(-0.5 * ALPHA02));
    // τ 越大越柔：离 prev 越近
    const o1 = sh(prev, tgt, 0.05, 0.1).yaw_rate, o4 = sh(prev, tgt, 0.05, 0.4).yaw_rate;
    expect(o1).toBeGreaterThan(o4);
    expect(o4).toBeGreaterThan(prev.yaw_rate);
    // prev 缺通道按 0 起步；无 −0
    const part = sh({ yaw_rate: 0.2 }, tgt, 0.05, 0.2);
    expect(part.vx).toBe(r6(1 * ALPHA02));
    expect(part.yaw_rate).toBe(r6(0.2 + (1 - 0.2) * ALPHA02));
    const down = sh({ vx: 0, vy: 0, vz: 0, yaw_rate: 0.3 }, { vx: 0, vy: 0, vz: 0, yaw_rate: 0 }, 0.05, 0.2);
    for (const k of CH) { expect(down[k]).toBeGreaterThanOrEqual(0); expect(Object.is(down[k], -0)).toBe(false); }
    expect(down.yaw_rate).toBe(r6(0.3 * (1 - ALPHA02)));
    // 单调逼近且有限拍内精确贴齐 target（不超调、不卡在离 target 一格的地方）
    const zero = { vx: 0, vy: 0, vz: 0, yaw_rate: 0 };
    const same = (a: any, b: any) => CH.every((k) => a[k] === b[k]);
    let cur: any = { ...zero };
    let ticks = 0;
    while (!same(cur, tgt) && ticks < 500) {
      const nx = sh(cur, tgt, 0.05, 0.2);
      for (const k of CH) { expect(nx[k], `第 ${ticks} 拍 ${k}`).toBeGreaterThanOrEqual(Math.min(cur[k], tgt[k])); expect(nx[k]).toBeLessThanOrEqual(Math.max(cur[k], tgt[k])); }
      if (nx.yaw_rate !== tgt.yaw_rate) expect(nx.yaw_rate, `第 ${ticks} 拍应递增`).toBeGreaterThan(cur.yaw_rate);
      cur = nx; ticks += 1;
    }
    expect(same(cur, tgt)).toBe(true);
    expect(ticks).toBeGreaterThan(40);
    expect(ticks).toBeLessThan(90);
    // 反方向：松杆衰减回 0 也精确到 0（不残留 1e-6 级小量）
    let back: any = { ...tgt };
    let backTicks = 0;
    while (!same(back, zero) && backTicks < 500) {
      const p = back;
      back = sh(back, zero, 0.05, 0.2);
      for (const k of CH) expect(Math.abs(back[k]), `松杆第 ${backTicks} 拍 ${k}`).toBeLessThanOrEqual(Math.abs(p[k]));
      if (p.yaw_rate !== 0) expect(Math.abs(back.yaw_rate)).toBeLessThan(Math.abs(p.yaw_rate));
      backTicks += 1;
    }
    expect(same(back, zero)).toBe(true);
    expect(backTicks).toBeGreaterThan(40);
    expect(backTicks).toBeLessThan(90);
  });

  it('【转移】tickOnce 一阶平滑：τ=0.2 时持权连续几拍 control.yaw_rate 逐拍递增、首拍 = target×α、有限拍内到 1.0 且不超调；松杆逐拍衰减到 0；快照 lastControl = 实际下发值；τ=0 + square（显式旧缺省）payload 与直通逐位相同；新缺省 τ=0.16 首拍 = 目标 × α16 且有限拍内精确贴齐', async () => {
    const srv = fakeServer({ cmd: authCmd() });
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    await s.takeover();
    // 显式 τ=0.2、转向上限取旧缺省 1.0 rad/s：下面的数值期望按 target = 1.0 写（首拍 0.221199）
    s.setTuning({ smoothTauS: 0.2, yawRateRadS: 1 });
    expect(s.getTuning()).toEqual({ ...DEF, smoothTauS: 0.2, yawRateRadS: 1 });
    const ys: number[] = [];
    for (let i = 0; i < 80; i++) {
      await s.tickOnce(ax({ yaw: 1 }));
      const p = ctl(srv).at(-1);
      expect(p.vx).toBe(0); expect(p.vy).toBe(0); expect(p.vz).toBe(0);
      ys.push(p.yaw_rate);
    }
    expect(ys[0]).toBe(r6(ALPHA02));                       // 0.221199
    expect(ys[0]).toBe(r6(1 * ALPHA02));
    expect(ys[1]).toBe(r6(ys[0] + (1 - ys[0]) * ALPHA02));
    for (let i = 1; i < ys.length; i++) { expect(ys[i]).toBeGreaterThanOrEqual(ys[i - 1]); expect(ys[i]).toBeLessThanOrEqual(1); }
    expect(ys[1]).toBeGreaterThan(ys[0]);
    expect(ys[13]).toBeGreaterThan(0.95);                  // 约 0.70 s（14 拍）已到 0.96+
    expect(ys[13]).toBeLessThan(0.99);
    expect(Math.max(...ys)).toBe(1);                       // 不超调
    const reach = ys.indexOf(1);
    expect(reach).toBeGreaterThan(14);
    expect(reach).toBeLessThan(80);
    expect(ys.at(-1)).toBe(1);
    expect(s.snapshot().lastControl).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: 1 });
    // 松杆（仍持权）：目标变 0，逐拍衰减到 0，不立刻归零
    const down: number[] = [];
    for (let i = 0; i < 80; i++) { await s.tickOnce(ax({})); down.push(ctl(srv).at(-1).yaw_rate); }
    expect(down[0]).toBe(r6(1 - ALPHA02));
    expect(down[0]).toBeGreaterThan(0.7);
    for (let i = 1; i < down.length; i++) expect(down[i]).toBeLessThanOrEqual(down[i - 1]);
    expect(down.at(-1)).toBe(0);
    expect(s.snapshot().lastControl).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 });
    // 平滑只改 control 的 payload：每拍照常 step
    expect(paths(srv.calls).filter((x) => x === 'step')).toHaveLength(160);
    // τ=0 + square（显式旧缺省，不再是缺省）：直通，payload 与改动前逐位相同；松杆当拍即 0
    const srv0 = fakeServer({ cmd: authCmd() });
    const b = mkSession({}, { fetchImpl: srv0.fetchImpl, tuning: LEGACY_TUNING });
    await b.create();
    await b.takeover();
    expect(b.snapshot().tuning).toEqual(LEGACY_TUNING);
    expect(b.snapshot().tuning.smoothTauS).toBe(0);
    expect(b.snapshot().lastControl).toBeNull();
    await b.tickOnce(ax({ forward: 1, strafe: -0.5, up: 0.25, yaw: 1 }));
    expect(ctl(srv0).at(-1)).toEqual({ vx: 3, vy: -1.5, vz: 0.375, yaw_rate: 1 });
    expect(b.snapshot().lastControl).toEqual({ vx: 3, vy: -1.5, vz: 0.375, yaw_rate: 1 });
    await b.tickOnce(ax({}));
    expect(ctl(srv0).at(-1)).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 });
    // 新缺省（主人 2027-01-02 拍板：τ=0.16、circle、vH 5 / vV 2.5 / yaw 1.2）：持权首拍 = 目标 × α16（α16 = 1 − e^(−0.05/0.16) ≈ 0.268384），
    // 之后每拍同一递推、单调不超调，有限拍内精确贴齐；松杆逐拍衰减到精确 0；平滑只改 control 的 payload，每拍照常 step
    const srvD = fakeServer({ cmd: authCmd() });
    const d = mkSession({}, { fetchImpl: srvD.fetchImpl });
    await d.create();
    await d.takeover();
    expect(d.snapshot().tuning).toEqual(DEF);
    expect(d.dtCtrlS).toBe(0.05);                                 // 平滑步长 = 服务端 create 回的 dt_ctrl_s
    const tgt = { vx: 5, vy: 0, vz: 2.5, yaw_rate: 1.2 };
    const up: any[] = [];
    for (let i = 0; i < 120; i++) { await d.tickOnce(ax({ forward: 1, up: 1, yaw: 1 })); up.push(ctl(srvD).at(-1)); }
    expect(up[0]).toEqual({ vx: r6(5 * ALPHA16), vy: 0, vz: r6(2.5 * ALPHA16), yaw_rate: r6(1.2 * ALPHA16) });
    expect(up[0]).toEqual({ vx: 1.341922, vy: 0, vz: 0.670961, yaw_rate: 0.322061 });
    for (let i = 1; i < 40; i++) expect(up[i], `第 ${i} 拍`).toEqual(mirrorShape(up[i - 1], tgt, ALPHA16));
    for (let i = 1; i < up.length; i++) for (const k of CH) {
      expect(up[i][k], `上升第 ${i} 拍 ${k}`).toBeGreaterThanOrEqual(up[i - 1][k]);
      expect(up[i][k], `上升第 ${i} 拍 ${k}`).toBeLessThanOrEqual(tgt[k]);
    }
    const reachD = up.findIndex((p) => p.vx === 5);
    expect(reachD).toBeGreaterThan(30);                           // 约 2.5 s（50 拍上下）才精确到 5：τ=0.16 比 τ=0.2 快
    expect(reachD).toBeLessThan(70);
    expect(up.at(-1)).toEqual(tgt);
    expect(d.snapshot().lastControl).toEqual(tgt);
    const downD: any[] = [];
    for (let i = 0; i < 120; i++) { await d.tickOnce(ax({})); downD.push(ctl(srvD).at(-1)); }
    expect(downD[0]).toEqual({ vx: r6(5 * (1 - ALPHA16)), vy: 0, vz: r6(2.5 * (1 - ALPHA16)), yaw_rate: r6(1.2 * (1 - ALPHA16)) });
    for (let i = 1; i < downD.length; i++) for (const k of CH) {
      expect(downD[i][k], `松杆第 ${i} 拍 ${k}`).toBeLessThanOrEqual(downD[i - 1][k]);
      expect(downD[i][k], `松杆第 ${i} 拍 ${k}`).toBeGreaterThanOrEqual(0);
    }
    expect(downD.at(-1)).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 });
    expect(d.snapshot().lastControl).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 });
    expect(paths(srvD.calls).filter((x) => x === 'step')).toHaveLength(240);
    // 运行期把 τ 调回 0：下一拍就直通（速度上限仍是缺省 5）
    s.setTuning({ smoothTauS: 0 });
    await s.tickOnce(ax({ forward: 1 }));
    expect(ctl(srv).at(-1)).toEqual({ vx: 5, vy: 0, vz: 0, yaw_rate: 0 });
  });

  it('【后置条件】松控制权后清零：release 回执即清 _shapedCmd / lastControl；交还待命的拍不发 control 且保持清零；再接管从零起步（首拍 = target×α）；重建会话也清零', async () => {
    const srv = fakeServer({ cmd: authCmd() });
    const s = mkSession({}, { fetchImpl: srv.fetchImpl });
    await s.create();
    await s.takeover();
    s.setTuning({ smoothTauS: 0.2, yawRateRadS: 1 });       // 首拍 = target × α 的数值按 target = 1.0 写
    await s.tickOnce(ax({ yaw: 1 }));
    await s.tickOnce(ax({ yaw: 1 }));
    const y2 = ctl(srv).at(-1).yaw_rate;
    expect(y2).toBeGreaterThan(r6(ALPHA02));
    expect(s._shapedCmd).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: y2 });
    expect(s.snapshot().lastControl).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: y2 });
    const sent = ctl(srv).length;
    await s.release();
    expect(s._shapedCmd).toBeNull();
    expect(s.snapshot().lastControl).toBeNull();
    await s.tickOnce(ax({ yaw: 1 }));
    expect(ctl(srv)).toHaveLength(sent);                   // 交还待命：不发 control
    expect(s._shapedCmd).toBeNull();
    // 再接管：从零起步，不接着上次的量
    await s.takeover();
    await s.tickOnce(ax({ yaw: 1 }));
    expect(ctl(srv).at(-1).yaw_rate).toBe(r6(ALPHA02));
    // 自动态（resume 之后）的拍同样清零
    await s.release();
    await s.resume();
    await s.tickOnce(ax({ yaw: 1 }));
    expect(s._shapedCmd).toBeNull();
    expect(ctl(srv).at(-1).yaw_rate).toBe(r6(ALPHA02));
    expect(ctl(srv)).toHaveLength(sent + 1);
    // 重建会话（再 create）也清零
    await s.takeover();
    await s.tickOnce(ax({ yaw: 1 }));
    expect(s._shapedCmd).not.toBeNull();
    await s.create();
    expect(s._shapedCmd).toBeNull();
    expect(s.snapshot().lastControl).toBeNull();
  });

  it('【状态】联练加入页（live）不应用手感：setTuning 无效，getTuning / 快照 tuning 恒为缺省值；驾驶页 attachLive 之后同样回缺省', () => {
    const { s, es } = mkLive('commander');
    es.emit('hello', helloMsg());
    es.emit('frame', liveFrame(0));
    expect(s.getTuning()).toEqual(DEF);
    expect(s.snapshot().tuning).toEqual(DEF);
    s.setTuning({ vHorizMps: 9, smoothTauS: 0.3, diagClamp: 'circle' });
    expect(s.getTuning()).toEqual(DEF);
    expect(s.snapshot().tuning).toEqual(DEF);
    expect(s.snapshot().lastControl).toBeNull();
    const d = mkSession({}, { tuning: { vHorizMps: 7 }, eventSourceImpl: FakeEventSource });
    d.setTuning({ yawRateRadS: 1.5, smoothTauS: 0.2 });
    expect(d.getTuning().vHorizMps).toBe(7);
    d.attachLive({ sessionId: 'S2', seat: 'observer' });
    expect(d.getTuning()).toEqual(DEF);
    expect(d.snapshot().tuning).toEqual(DEF);
    d.setTuning({ vHorizMps: 9 });
    expect(d.getTuning()).toEqual(DEF);
  });

  it('【状态】手柄自检读数 gamepadReadout：未连接 connected=false；连接后给名称 / mapping / 原始轴 / 死区曲线后的轴 / 即时指令 / τ 平滑首拍，且全按传入的 tuning 算', () => {
    const gr = C.gamepadReadout;
    const OFF = { connected: false, id: null, mapping: null, rawAxes: null, mapped: null, command: null, shaped: null };
    expect(gr(null)).toEqual(OFF);
    expect(gr(undefined)).toEqual(OFF);
    expect(gr({ connected: false, id: 'x', axes: [0, 0, 0, 0] })).toEqual(OFF);
    const pad = { connected: true, id: 'Xbox 360 Controller (XInput STANDARD GAMEPAD)', mapping: 'standard', axes: [-0.5, -0.6, 0, 0.3] };
    // 旧缺省（dz=0.12、expo=1、vH 3 / vV 1.5、square、τ=0）显式传：线性重映射、指令不缩、首拍 = 指令（τ=0 直通）
    const r0 = gr(pad, LEGACY_TUNING);
    const lin = (mag: number) => (mag - 0.12) / 0.88;
    expect(r0.connected).toBe(true);
    expect(r0.mapped.forward).toBeCloseTo(lin(0.6), 12);
    expect(r0.mapped.strafe).toBeCloseTo(lin(0.5), 12);
    expect(r0.mapped.up).toBeCloseTo(-lin(0.3), 12);
    expect(r0.command).toEqual({ vx: r6(lin(0.6) * 3), vy: r6(lin(0.5) * 3), vz: r6(-lin(0.3) * 1.5), yaw_rate: 0 });
    expect(r0.command).toEqual({ vx: 1.636364, vy: 1.295455, vz: -0.306818, yaw_rate: 0 });
    expect(r0.shaped).toEqual(r0.command);                // τ=0 直通
    // 新缺省（2027-01-02 拍板：dz=0.08、expo=1.5、vH 5 / vV 2.5、circle、τ=0.16）：不传 tuning 也是它
    const r = gr(pad);
    expect(gr(pad, C.normalizeTuning({}))).toEqual(r);
    expect(r.connected).toBe(true);
    expect(r.id).toBe(pad.id);
    expect(r.mapping).toBe('standard');
    expect(r.rawAxes).toEqual({ lx: -0.5, ly: -0.6, rx: 0, ry: 0.3 });
    const shp = (mag: number) => Math.pow((mag - 0.08) / 0.92, 1.5);   // ((|v|−dz)/(1−dz))^expo
    expect(r.mapped.forward).toBeCloseTo(shp(0.6), 12);
    expect(r.mapped.strafe).toBeCloseTo(shp(0.5), 12);
    expect(r.mapped.up).toBeCloseTo(-shp(0.3), 12);
    expect(r.mapped.yaw).toBe(0);
    expect(Math.hypot(shp(0.6) * 5, shp(0.5) * 5)).toBeLessThan(5);     // 合速度 2.63 < 5：circle 不缩
    expect(r.command).toEqual({ vx: r6(shp(0.6) * 5), vy: r6(shp(0.5) * 5), vz: r6(-shp(0.3) * 2.5), yaw_rate: 0 });
    expect(r.command).toEqual({ vx: 2.124679, vy: 1.542276, vz: -0.292343, yaw_rate: 0 });
    // shaped = 从悬停起步、按会话节拍（20 Hz → dt 0.05）与新缺省 τ=0.16 的首拍 = 指令 × α16
    expect(r.shaped).toEqual(mirrorShape({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 }, r.command, ALPHA16));
    expect(r.shaped).toEqual({ vx: 0.570231, vy: 0.413923, vz: -0.07846, yaw_rate: 0 });
    // 当前 tuning：死区 0.2、曲线 expo=2、vH=5、vV=1、τ=0.2 → 轴与指令跟着变，首拍 = command × α
    const t2 = C.normalizeTuning({ stickDeadzone: 0.2, stickExpo: 2, vHorizMps: 5, vVertMps: 1, smoothTauS: 0.2 });
    const r2 = gr(pad, t2);
    expect(r2.rawAxes).toEqual(r.rawAxes);                // 原始轴不受调参影响
    const sq = (raw: number) => Math.pow((Math.abs(raw) - 0.2) / 0.8, 2);
    expect(r2.mapped.forward).toBeCloseTo(sq(0.6), 12);
    expect(r2.mapped.strafe).toBeCloseTo(sq(0.5), 12);
    expect(r2.mapped.up).toBeCloseTo(-sq(0.3), 12);
    expect(r2.command).toEqual({ vx: r6(sq(0.6) * 5), vy: r6(sq(0.5) * 5), vz: r6(-sq(0.3) * 1), yaw_rate: 0 });
    expect(r2.command.vx).toBe(1.25);
    expect(r2.shaped).toEqual({ vx: r6(r2.command.vx * ALPHA02), vy: r6(r2.command.vy * ALPHA02), vz: r6(r2.command.vz * ALPHA02), yaw_rate: 0 });
    // 缺轴 / 脏轴：原始轴给 null，映射为 0，不出 NaN
    const bare = gr({ connected: true, axes: [NaN] });
    expect(bare.connected).toBe(true);
    expect(bare.id).toBe('');
    expect(bare.mapping).toBe('');
    expect(bare.rawAxes).toEqual({ lx: null, ly: null, rx: null, ry: null });
    expect(bare.mapped).toEqual({ forward: 0, strafe: 0, up: 0, yaw: 0 });
    expect(bare.command).toEqual({ vx: 0, vy: 0, vz: 0, yaw_rate: 0 });
    expect(gr({ connected: true, axes: [] }).rawAxes).toEqual({ lx: null, ly: null, rx: null, ry: null });
  });
});

// ═════════════ 2027-01-02 手感调参：面板 / URL 紧串回写 / 地址栏随动 / 加入页不显示 / 手柄自检读数 / 滑杆聚焦时的键盘操控 ═════════════

describe('148 操作席页 · 手感调参面板（抽出内联脚本执行）', () => {
  const C = cockpit as any;
  const SEARCH0 = '?simUrl=http://sim.test&scenario=D:/x/s.json';
  // 7 项全写的 URL：相对新缺省（B 档）只有 tau=0.2 不是缺省 → 面板紧凑串 / 地址栏只写 tau=0.2
  const TUNE_ALL = 'vHoriz=5,vVert=2.5,yaw=1.2,dz=0.08,expo=1.5,tau=0.2,diag=circle';
  const r6 = (x: number) => Math.round(x * 1e6) / 1e6 + 0;
  const ALPHA02 = 1 - Math.exp(-0.05 / 0.2);
  const ALPHA16 = 1 - Math.exp(-0.05 / 0.16);   // 新缺省 τ = 0.16 的一阶系数 ≈ 0.268384
  const CH = ['vx', 'vy', 'vz', 'yaw_rate'];
  const DEF = () => C.normalizeTuning({});
  const urlOf = (page: any) => new URL(page.historyLog.at(-1), 'http://localhost');
  const tuneOf = (page: any) => urlOf(page).searchParams.get('tuning');
  const controlPayloads = (srv: any) => srv.calls.filter((c) => c.path === 'S1/cmd' && c.body && c.body.kind === 'control').map((c) => c.body.payload);
  const api = (srv: ReturnType<typeof simServer>) => srv.calls.filter((c) => c.path === 'create' || c.path.startsWith('S1/'));
  const waitReadoutTimer = (page: any) => waitUntil(() => page.timers().some((t: any) => t.on && t.ms === 100));   // bindUi 之后手柄自检 10 Hz 定时器在跑

  it('【转移】URL tuning= 启动即生效并回显：6 个滑杆 + 复选框 / 数值 / 紧凑串与快照一致（新缺省下 7 项里只有 tau=0.2 不是缺省 → 紧凑串只写它）；地址栏按规范写回且保留其它参数；真拍的 control 用新手感', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: `${SEARCH0}&tuning=${TUNE_ALL}`, fetchImpl: srv.fetchImpl });
      expect(page.el('tunePanel').style.display).not.toBe('none');
      for (const [id, v] of [['tune_vHorizMps', '5'], ['tune_vVertMps', '2.5'], ['tune_yawRateRadS', '1.2'], ['tune_stickDeadzone', '0.08'], ['tune_stickExpo', '1.5'], ['tune_smoothTauS', '0.2']] as Array<[string, string]>) expect(page.el(id).value, id).toBe(v);
      expect(page.el('tune_diagClamp').checked).toBe(true);
      expect(page.el('tuneVal_vHorizMps').textContent).toBe('5.0 m/s');
      expect(page.el('tuneVal_vVertMps').textContent).toBe('2.5 m/s');
      expect(page.el('tuneVal_yawRateRadS').textContent).toBe('1.20 rad/s');
      expect(page.el('tuneVal_stickDeadzone').textContent).toBe('0.08');
      expect(page.el('tuneVal_stickExpo').textContent).toBe('1.50');
      expect(page.el('tuneVal_smoothTauS').textContent).toBe('0.20 s');
      expect(page.el('tuneVal_diagClamp').textContent).toBe('圆形');
      // 紧凑串只写非缺省项：URL 里这 7 项只有 tau=0.2 与新缺省（τ=0.16）不同
      expect(page.el('tuneStr').textContent).toBe('tau=0.2');
      expect(page.el('tuneBrief').textContent).toBe('tau=0.2');
      expect(page.el('tuneUrlNote').textContent).toBe('');
      expect(page.hook.tuning()).toEqual({ ...DEFAULT_TUNING, smoothTauS: 0.2 });
      expect(page.hook.tuning()).toEqual({ vHorizMps: 5, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, smoothTauS: 0.2, diagClamp: 'circle', controlHz: 20, requestTimeoutMs: 8000 });
      // 地址栏：启动即按生效值的规范紧凑串写回（只留 tau=0.2），其它参数原样保留、顺序不变
      const u = urlOf(page);
      expect(u.pathname).toBe('/examples/148_trainingCockpit.html');
      expect(u.searchParams.get('tuning')).toBe('tau=0.2');
      expect(u.searchParams.get('simUrl')).toBe('http://sim.test');
      expect(u.searchParams.get('scenario')).toBe('D:/x/s.json');
      expect([...u.searchParams.keys()]).toEqual(['simUrl', 'scenario', 'tuning']);
      // 会话建立后同一份手感进了会话
      await page.hook.start();
      page.hook.setAuto(false);
      expect(page.hook.state.tuning).toEqual(page.hook.tuning());
      // 真拍：W+R+Q 满杆。τ=0.2 → 首拍是平滑后的值（target × α ≈ 0.221199）
      await page.hook.takeover();
      page.hook.setInput({ forward: 1, strafe: 0, up: 1, yaw: 1 });
      await page.hook.tick();
      expect(controlPayloads(srv).at(-1)).toEqual({ vx: r6(5 * ALPHA02), vy: 0, vz: r6(2.5 * ALPHA02), yaw_rate: r6(1.2 * ALPHA02) });
      expect(controlPayloads(srv).at(-1)).toEqual({ vx: 1.105996, vy: 0, vz: 0.552998, yaw_rate: 0.265439 });
      await page.hook.tick();
      const second = controlPayloads(srv).at(-1);
      for (const k of ['vx', 'vz', 'yaw_rate']) expect(second[k], k).toBeGreaterThan(0);
      expect(second.vx).toBeGreaterThan(1.105996);
      expect(second.vx).toBeLessThan(5);
      // 滑杆把 τ 拖到 0（直通；新缺省下 τ=0 是非缺省项）：下一拍就是满杆目标值，紧凑串 / 地址栏从 tau=0.2 变成 tau=0
      const tau = page.el('tune_smoothTauS');
      tau.value = '0'; tau.fire('input');
      await page.hook.tick();
      expect(controlPayloads(srv).at(-1)).toEqual({ vx: 5, vy: 0, vz: 2.5, yaw_rate: 1.2 });
      expect(tuneOf(page)).toBe('tau=0');
      expect(page.el('tuneStr').textContent).toBe('tau=0');
      expect(page.el('tuneBrief').textContent).toBe('tau=0');
      // 滑杆把 τ 拖回缺省 0.16：7 项全是缺省，紧凑串 / 地址栏不再带 tuning
      tau.value = '0.16'; tau.fire('input');
      expect(page.hook.tuning()).toEqual(DEFAULT_TUNING);
      expect(tuneOf(page)).toBeNull();
      expect(page.el('tuneStr').textContent).toBe('（全部缺省）');
    });
  });

  it('【转移】拖动滑杆 / 勾复选框（input / change 事件）→ 会话手感、数值、紧凑串、地址栏 tuning= 同步更新；下一拍 control 即用新值（含斜飞限圆与一阶平滑）', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH0, fetchImpl: srv.fetchImpl });
      // 缺省（主人 2027-01-02 拍板的 B 档）：面板回显 5 / 2.5 / 1.2 / 0.08 / 1.5 / 0.16、限圆已勾选，地址栏不带 tuning 参数
      expect(page.hook.tuning()).toEqual(DEFAULT_TUNING);
      for (const [id, v] of [['tune_vHorizMps', '5'], ['tune_vVertMps', '2.5'], ['tune_yawRateRadS', '1.2'], ['tune_stickDeadzone', '0.08'], ['tune_stickExpo', '1.5'], ['tune_smoothTauS', '0.16']] as Array<[string, string]>) expect(page.el(id).value, id).toBe(v);
      expect(page.el('tune_diagClamp').checked).toBe(true);
      expect(page.el('tuneVal_vHorizMps').textContent).toBe('5.0 m/s');
      expect(page.el('tuneVal_yawRateRadS').textContent).toBe('1.20 rad/s');
      expect(page.el('tuneVal_smoothTauS').textContent).toBe('0.16 s');
      expect(page.el('tuneStr').textContent).toBe('（全部缺省）');
      expect(page.el('tuneBrief').textContent).toBe('缺省');
      expect(tuneOf(page)).toBeNull();
      expect(urlOf(page).searchParams.get('simUrl')).toBe('http://sim.test');
      await page.hook.start();
      page.hook.setAuto(false);
      await page.hook.takeover();
      // 拖动 vHoriz → 2
      const sl = page.el('tune_vHorizMps');
      sl.value = '2'; sl.fire('input');
      expect(page.hook.tuning().vHorizMps).toBe(2);
      expect(page.hook.state.tuning).toMatchObject({ vHorizMps: 2, vVertMps: 2.5, yawRateRadS: 1.2, stickDeadzone: 0.08, stickExpo: 1.5, diagClamp: 'circle', smoothTauS: 0.16 });   // 只动了这一项
      expect(page.el('tuneVal_vHorizMps').textContent).toBe('2.0 m/s');
      expect(page.el('tuneStr').textContent).toBe('vHoriz=2');
      expect(page.el('tuneBrief').textContent).toBe('vHoriz=2');
      expect(tuneOf(page)).toBe('vHoriz=2');
      expect(urlOf(page).searchParams.get('scenario')).toBe('D:/x/s.json');
      expect(urlOf(page).searchParams.get('simUrl')).toBe('http://sim.test');
      page.hook.setInput({ forward: 1 });
      await page.hook.tick();
      // 缺省自带 τ=0.16 平滑：第一拍 = 目标 × α16（目标 2 m/s → 0.536769），不跳到满值
      expect(controlPayloads(srv).at(-1)).toEqual({ vx: r6(2 * ALPHA16), vy: 0, vz: 0, yaw_rate: 0 });
      expect(controlPayloads(srv).at(-1)).toEqual({ vx: 0.536769, vy: 0, vz: 0, yaw_rate: 0 });
      // 按住不放：逐拍逼近，有限拍内精确到目标 2（下面限圆那一拍的「上一拍」就是它）
      for (let i = 0; i < 200 && controlPayloads(srv).at(-1).vx !== 2; i++) await page.hook.tick();
      expect(controlPayloads(srv).at(-1)).toEqual({ vx: 2, vy: 0, vz: 0, yaw_rate: 0 });
      // 再拖 yaw → 1.5、tau → 0.4；限圆缺省已勾选 —— 先勾掉（square 在新缺省下是非缺省项，进紧凑串）再勾回来（circle 是缺省，不写）
      const y = page.el('tune_yawRateRadS'); y.value = '1.5'; y.fire('input');
      const tau = page.el('tune_smoothTauS'); tau.value = '0.4'; tau.fire('input');
      const chk = page.el('tune_diagClamp');
      chk.checked = false; chk.fire('change');
      expect(page.hook.tuning()).toEqual({ ...DEF(), vHorizMps: 2, yawRateRadS: 1.5, smoothTauS: 0.4, diagClamp: 'square' });
      expect(page.el('tuneVal_diagClamp').textContent).toBe('方形');
      expect(tuneOf(page)).toBe('vHoriz=2,yaw=1.5,tau=0.4,diag=square');
      chk.checked = true; chk.fire('change');
      expect(page.hook.tuning()).toEqual({ ...DEF(), vHorizMps: 2, yawRateRadS: 1.5, smoothTauS: 0.4 });
      expect(page.el('tuneStr').textContent).toBe('vHoriz=2,yaw=1.5,tau=0.4');
      expect(page.el('tuneBrief').textContent).toBe('vHoriz=2,yaw=1.5,tau=0.4');
      expect(tuneOf(page)).toBe('vHoriz=2,yaw=1.5,tau=0.4');
      expect(page.el('tuneVal_diagClamp').textContent).toBe('圆形');
      expect(page.el('tuneVal_smoothTauS').textContent).toBe('0.40 s');
      expect(page.hook.state.tuning).toEqual(page.hook.tuning());
      // W+D 满杆：target 方形是 (2, −2) 合速度 2.828 > 上限 2 → 限圆缩到 (1.414214, −1.414214)；τ=0.4 首拍从上一拍 (2, 0) 平滑过去
      const a4 = 1 - Math.exp(-0.05 / 0.4);
      page.hook.setInput({ forward: 1, strafe: -1 });
      await page.hook.tick();
      const p1 = controlPayloads(srv).at(-1);
      expect(p1).toEqual({ vx: r6(2 + (1.414214 - 2) * a4), vy: r6(0 + (-1.414214 - 0) * a4), vz: 0, yaw_rate: 0 });
      expect(p1.vx).toBeLessThan(2); expect(p1.vx).toBeGreaterThan(1.414214);
      expect(p1.vy).toBeLessThan(0); expect(p1.vy).toBeGreaterThan(-1.414214);
      expect(page.hook.state.lastControl).toEqual(p1);
      // 松掉 D（只按 W）：target 变 (2, 0)；平滑继续逼近，横向残速往 0 收
      page.hook.setInput({ forward: 1 });
      await page.hook.tick();
      const p2 = controlPayloads(srv).at(-1);
      expect(p2).toEqual({ vx: r6(p1.vx + (2 - p1.vx) * a4), vy: r6(p1.vy + (0 - p1.vy) * a4), vz: 0, yaw_rate: 0 });
      expect(p2.vx).toBeGreaterThan(p1.vx); expect(p2.vy).toBeGreaterThan(p1.vy); expect(p2.vy).toBeLessThan(0);
      // 勾掉复选框 → 回 square（非缺省项：写进紧凑串与地址栏）
      chk.checked = false; chk.fire('change');
      expect(page.hook.tuning().diagClamp).toBe('square');
      expect(page.el('tuneVal_diagClamp').textContent).toBe('方形');
      expect(tuneOf(page)).toBe('vHoriz=2,yaw=1.5,tau=0.4,diag=square');
      // 钩子调参与面板同一条路：返回值 = 归一化后的全量；面板控件跟着回显
      expect(page.hook.setTuning({ vVertMps: 3, stickDeadzone: 0.2 })).toEqual({ ...DEF(), vHorizMps: 2, vVertMps: 3, yawRateRadS: 1.5, stickDeadzone: 0.2, smoothTauS: 0.4, diagClamp: 'square' });
      expect(page.el('tune_vVertMps').value).toBe('3');
      expect(page.el('tuneVal_vVertMps').textContent).toBe('3.0 m/s');
      expect(page.el('tuneVal_stickDeadzone').textContent).toBe('0.20');
      expect(tuneOf(page)).toBe('vHoriz=2,vVert=3,yaw=1.5,dz=0.2,tau=0.4,diag=square');
      // 垃圾值 / 想改节拍：不动当前值
      page.hook.setTuning({ vHorizMps: 'abc', controlHz: 60, requestTimeoutMs: 1 });
      expect(page.hook.tuning()).toMatchObject({ vHorizMps: 2, controlHz: 20, requestTimeoutMs: 8000 });
      expect(page.hook.tuning()).not.toBe(page.hook.tuning());
    });
  });

  it('【后置条件】「恢复缺省」：7 项回 COCKPIT_TUNING（B 档）、控件回显、地址栏移除 tuning=（其它参数保留）、下一拍 control 按缺省圆形限幅 + τ 0.16 平滑起步并贴齐缺省目标；URL 里的非法项只在面板提示、地址栏只留生效值', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: `${SEARCH0}&tuning=${TUNE_ALL}`, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      await page.hook.takeover();
      page.el('btnTuneReset').click();
      expect(page.hook.tuning()).toEqual(DEF());
      expect(page.hook.state.tuning).toEqual(DEF());
      expect(page.hook.tuning()).toEqual(DEFAULT_TUNING);          // B 档：5 / 2.5 / 1.2 / 0.08 / 1.5 / τ 0.16 / circle
      for (const [id, v] of [['tune_vHorizMps', '5'], ['tune_vVertMps', '2.5'], ['tune_yawRateRadS', '1.2'], ['tune_stickDeadzone', '0.08'], ['tune_stickExpo', '1.5'], ['tune_smoothTauS', '0.16']] as Array<[string, string]>) expect(page.el(id).value, id).toBe(v);
      expect(page.el('tune_diagClamp').checked).toBe(true);
      expect(page.el('tuneVal_diagClamp').textContent).toBe('圆形');
      expect(page.el('tuneVal_vHorizMps').textContent).toBe('5.0 m/s');
      expect(page.el('tuneVal_yawRateRadS').textContent).toBe('1.20 rad/s');
      expect(page.el('tuneVal_smoothTauS').textContent).toBe('0.16 s');
      expect(page.el('tuneStr').textContent).toBe('（全部缺省）');
      expect(page.el('tuneBrief').textContent).toBe('缺省');
      expect(tuneOf(page)).toBeNull();
      expect(urlOf(page).search).toBe(`?${new URLSearchParams({ simUrl: 'http://sim.test', scenario: 'D:/x/s.json' }).toString()}`);
      // 下一拍：缺省是圆形限幅 + τ 0.16 平滑 —— 满杆 W+D+R+Q 的目标 = (5/√2, −5/√2, 2.5, 1.2)，从悬停起步首拍 = 目标 × α16
      page.hook.setInput({ forward: 1, strafe: -1, up: 1, yaw: 1 });
      await page.hook.tick();
      expect(controlPayloads(srv).at(-1)).toEqual({ vx: r6(3.535534 * ALPHA16), vy: -r6(3.535534 * ALPHA16), vz: r6(2.5 * ALPHA16), yaw_rate: r6(1.2 * ALPHA16) });
      // 按住不放：逐拍逼近，有限拍内精确贴齐缺省目标（斜飞合速度 = 5）
      const tgt0 = { vx: 3.535534, vy: -3.535534, vz: 2.5, yaw_rate: 1.2 };
      for (let i = 0; i < 200 && !CH.every((k) => controlPayloads(srv).at(-1)[k] === tgt0[k]); i++) await page.hook.tick();
      expect(controlPayloads(srv).at(-1)).toEqual(tgt0);
      expect(Math.hypot(controlPayloads(srv).at(-1).vx, controlPayloads(srv).at(-1).vy)).toBeCloseTo(5, 6);
      // 钩子 resetTuning 同效；默认值对象不被改
      page.hook.setTuning({ vHorizMps: 9, diagClamp: 'square', smoothTauS: 0.2 });
      page.hook.resetTuning();
      expect(page.hook.tuning()).toEqual(DEF());
      expect(tuneOf(page)).toBeNull();
      expect(C.COCKPIT_TUNING).toEqual(DEFAULT_TUNING);
      // 地址栏原本只有 tuning= 一个参数：恢复缺省后连 ? 一起没有，只剩路径
      const bare = loadCockpitPage({ search: '?tuning=vHoriz=4', fetchImpl: srv.fetchImpl });
      expect(tuneOf(bare)).toBe('vHoriz=4');
      expect(bare.historyLog).toHaveLength(1);
      bare.hook.resetTuning();
      expect(bare.historyLog.at(-1)).toBe('/examples/148_trainingCockpit.html');
      // 链接里带非法项：合法的生效（越界 clamp），非法的写进面板提示；地址栏只留生效值
      const messy = loadCockpitPage({ search: `${SEARCH0}&tuning=vHoriz=99,foo=1,tau=abc,controlHz=50`, fetchImpl: srv.fetchImpl });
      expect(messy.hook.tuning()).toMatchObject({ vHorizMps: 10, smoothTauS: 0.16, controlHz: 20, requestTimeoutMs: 8000 });   // 没写到的项 = 缺省
      expect(messy.el('tune_vHorizMps').value).toBe('10');
      expect(messy.el('tuneStr').textContent).toBe('vHoriz=10');
      expect(tuneOf(messy)).toBe('vHoriz=10');
      expect(messy.el('tuneUrlNote').textContent).toContain('foo=1');
      expect(messy.el('tuneUrlNote').textContent).toContain('tau=abc');
      expect(messy.el('tuneUrlNote').textContent).toContain('controlHz=50');
      expect(messy.el('tuneUrlNote').textContent).toContain('已忽略');
    });
  });

  it('【不变量】联练加入页：tunePanel 隐藏、不应用 URL tuning=、setTuning / resetTuning 无效（快照仍是缺省值）、不写地址栏、不起手柄自检定时器', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: `?join=S1&seat=commander&simUrl=http://sim.test&tuning=${TUNE_ALL}`, fetchImpl: srv.fetchImpl, eventSourceImpl: FakeEventSource });
      await page.hook.attach();
      const es = FakeEventSource.instances[FakeEventSource.instances.length - 1];
      es.emit('hello', helloMsg());
      es.emit('frame', liveFrame(0));
      expect(page.el('tunePanel').style.display).toBe('none');
      expect(page.hook.tuning()).toEqual(DEF());
      expect(page.hook.state.tuning).toEqual(DEF());
      expect(page.hook.setTuning({ vHorizMps: 9, smoothTauS: 0.2, diagClamp: 'circle' })).toEqual(DEF());
      expect(page.hook.resetTuning()).toEqual(DEF());
      expect(page.hook.tuning()).toEqual(DEF());
      expect(page.hook.state.tuning).toEqual(DEF());
      expect(page.hook.gamepad()).toMatchObject({ connected: false, sent: null });
      expect(page.historyLog).toEqual([]);
      // 标准启动模板里 bindUi() 在 fetchSpec 之后才跑（加入页也一样）：等它确实跑过，再断言没有起手柄自检定时器 / 步进节拍
      expect(await waitUntil(() => typeof page.el('btnStart').onclick === 'function')).toBe(true);
      expect(page.intervals()).toBe(0);
      expect(page.timers().filter((t: any) => t.ms === 100)).toHaveLength(0);
      expect(page.timers()).toHaveLength(0);
      expect(api(srv)).toHaveLength(0);
    });
  });

  it('【状态】手柄自检读数：未连接显示「手柄未连接」；注入假手柄后 10 Hz 刷新出名称（截断）/ mapping / 原始轴 / 映射 / 指令；改死区 / 曲线后读数跟着变；持权时给出上一拍实际下发值', async () => {
    const srv = simServer();
    const pads: any[] = [];
    const nav = { getGamepads: () => pads };
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH0, fetchImpl: srv.fetchImpl, navigator: nav });
      expect(await waitReadoutTimer(page)).toBe(true);              // bindUi 后 10 Hz 自检定时期在跑
      expect(page.el('padReadout').textContent).toBe('手柄未连接（插上并按任意键后出现）');
      expect(page.hook.gamepad()).toMatchObject({ connected: false, id: null, mapping: null, rawAxes: null, mapped: null, command: null, shaped: null, sent: null });
      const longId = 'Xbox 360 Controller (XInput STANDARD GAMEPAD Vendor: 045e Product: 028e Version: 0110) —— 一个很长的手柄名称';
      pads.push({ connected: true, id: longId, mapping: 'standard', axes: [-0.5, -0.6, 0, 0.3] });
      page.runTimers(100);                                           // 10 Hz 自检的一拍
      const txt = page.el('padReadout').textContent;
      expect(txt).toContain('手柄：Xbox 360 Controlle… · mapping=standard');       // 名称截到 18 字 + 省略号
      expect(txt).toContain('…');
      expect(txt).not.toContain(longId);                             // 名称截断显示
      expect(txt).toContain('mapping=standard');
      expect(txt).toContain('原始轴 L(x=-0.50, y=-0.60) R(x=+0.00, y=+0.30)');
      // 缺省（B 档）：dz=0.08、expo=1.5 → fwd=((0.6−0.08)/0.92)^1.5=0.425、str=0.308、up=−0.117；指令 ×5 / ×2.5（合速度 2.63 < 5，限圆不缩）
      expect(txt).toContain('映射 fwd=+0.425 str=+0.308 up=-0.117 yaw=+0.000');           // 一行放下，不折行
      expect(txt).toContain('指令 vx=+2.12 vy=+1.54 vz=-0.29 yaw_rate=+0.00');
      // 缺省自带 τ=0.16：平滑行出现，首拍下发 = 指令 × α16
      expect(txt).toContain('τ=0.16 s 首拍下发（从悬停起步、保持此杆量）');
      expect(txt).toContain('vx=+0.570 vy=+0.414 vz=-0.078 yaw=+0.000');
      const g = page.hook.gamepad();
      expect(g).toMatchObject({ connected: true, id: longId, mapping: 'standard', rawAxes: { lx: -0.5, ly: -0.6, rx: 0, ry: 0.3 }, sent: null });
      const shpD = (mag: number) => Math.pow((mag - 0.08) / 0.92, 1.5);
      expect(g.mapped).toEqual({ forward: shpD(0.6), strafe: shpD(0.5), up: -shpD(0.3), yaw: 0 });
      expect(g.command).toEqual({ vx: r6(shpD(0.6) * 5), vy: r6(shpD(0.5) * 5), vz: r6(-shpD(0.3) * 2.5), yaw_rate: 0 });
      expect(g.command).toEqual({ vx: 2.124679, vy: 1.542276, vz: -0.292343, yaw_rate: 0 });
      expect(g.shaped).toEqual({ vx: r6(g.command.vx * ALPHA16), vy: r6(g.command.vy * ALPHA16), vz: r6(g.command.vz * ALPHA16), yaw_rate: 0 });
      expect(g.shaped).toEqual({ vx: 0.570231, vy: 0.413923, vz: -0.07846, yaw_rate: 0 });
      // 拖动死区 → 0.2、曲线 → 2、τ → 0.2：读数立即按当前生效手感重算
      for (const [id, v] of [['tune_stickDeadzone', '0.2'], ['tune_stickExpo', '2'], ['tune_smoothTauS', '0.2']] as Array<[string, string]>) { const el = page.el(id); el.value = v; el.fire('input'); }
      const t2 = page.el('padReadout').textContent;
      expect(t2).toContain('映射 fwd=+0.250 str=+0.141 up=-0.016 yaw=+0.000');
      // 死区 / 曲线改了，速度上限仍是缺省 5 / 2.5：指令 = (0.25×5, 0.140625×5, −0.015625×2.5)
      expect(t2).toContain('指令 vx=+1.25 vy=+0.70 vz=-0.04 yaw_rate=+0.00');
      expect(t2).toContain('τ=0.20 s 首拍下发（从悬停起步、保持此杆量）');
      expect(t2).toContain(`vx=+${(1.25 * ALPHA02).toFixed(3)}`);
      const g2 = page.hook.gamepad();
      expect(g2.mapped.forward).toBeCloseTo(0.25, 12);
      expect(g2.mapped.strafe).toBeCloseTo(0.140625, 12);
      expect(g2.mapped.up).toBeCloseTo(-0.015625, 12);
      expect(g2.command).toEqual({ vx: 1.25, vy: r6(0.140625 * 5), vz: r6(-0.015625 * 2.5), yaw_rate: 0 });
      expect(g2.command).toEqual({ vx: 1.25, vy: 0.703125, vz: -0.039062, yaw_rate: 0 });
      expect(g2.shaped).toEqual({ vx: r6(g2.command.vx * ALPHA02), vy: r6(g2.command.vy * ALPHA02), vz: r6(g2.command.vz * ALPHA02), yaw_rate: 0 });
      // 10 Hz 刷新不改数值：再跑一拍文本不变
      page.runTimers(100);
      expect(page.el('padReadout').textContent).toBe(t2);
      // 持权真飞：飞行时的手柄映射也用当前手感（死区 0.2 / 曲线 2）——不按键、不注入时，首拍下发 = 读数里的 shaped
      await page.hook.start();
      page.hook.setAuto(false);
      await page.hook.takeover();
      await page.hook.tick();
      const padSent = controlPayloads(srv).at(-1);
      expect(padSent).toEqual(g2.shaped);                         // { vx: 1.25 × α, vy: 0.703125 × α, vz: −0.039062 × α, yaw_rate: 0 }
      expect(padSent).toEqual({ vx: r6(1.25 * ALPHA02), vy: r6(0.703125 * ALPHA02), vz: r6(-0.039062 * ALPHA02), yaw_rate: 0 });
      // sent = 上一拍实际下发的 control（平滑后的），面板显示「上拍实际下发」
      page.hook.setInput({ forward: 1 });
      await page.hook.tick();
      const sent1 = controlPayloads(srv).at(-1);
      // 前进取键盘 / 注入的满杆 1（手柄的 0.25 输了），横移 / 升降仍来自手柄；限圆仍是缺省 circle：(5, 0.703125) 合速度 5.049 > 5
      // → 同比例缩到 (4.951283, 0.696274)；平滑从上一拍（padSent）继续逼近
      expect(Math.hypot(5, g2.command.vy)).toBeGreaterThan(5);
      const tgt1 = { vx: 4.951283, vy: 0.696274, vz: g2.command.vz, yaw_rate: 0 };
      expect(sent1).toEqual({ vx: r6(padSent.vx + (tgt1.vx - padSent.vx) * ALPHA02), vy: r6(padSent.vy + (tgt1.vy - padSent.vy) * ALPHA02), vz: r6(padSent.vz + (tgt1.vz - padSent.vz) * ALPHA02), yaw_rate: 0 });
      expect(sent1.vx).toBeGreaterThan(padSent.vx);
      expect(page.hook.gamepad().sent).toEqual(sent1);
      page.runTimers(100);
      expect(page.el('padReadout').textContent).toContain('上拍下发');
      expect(page.el('padReadout').textContent).toContain(`上拍下发 vx=+${sent1.vx.toFixed(2)} vy=+${sent1.vy.toFixed(2)}`);
      // 拔掉手柄：回到未连接
      pads.length = 0;
      page.runTimers(100);
      expect(page.el('padReadout').textContent).toBe('手柄未连接（插上并按任意键后出现）');
      expect(page.hook.gamepad()).toMatchObject({ connected: false, sent: sent1 });
    });
  });

  it('【不变量】滑杆聚焦不误伤操控：range 聚焦时 WASD / QE / RF 照常操控（方向键留给滑杆、不当飞行输入）；文本框 / 下拉仍不抢按键；复选框上空格留给复选框；自检 10 Hz 定时器不占步进节拍的账', async () => {
    const srv = simServer();
    await withFakeFetch(srv.fetchImpl, async () => {
      const page = loadCockpitPage({ search: SEARCH0, fetchImpl: srv.fetchImpl });
      await page.hook.start();
      page.hook.setAuto(false);
      await page.hook.takeover();
      const range = { tagName: 'INPUT', type: 'range' };
      let prevented = 0;
      const key = (code: string, target: any) => page.dispatch('keydown', { code, target, preventDefault() { prevented += 1; } });
      const up = (code: string) => page.dispatch('keyup', { code });
      const payloadOf = async () => { await page.hook.tick(); return controlPayloads(srv).at(-1); };
      // 缺省自带 τ=0.16 平滑：按住不放时下发值逐拍逼近目标。settleTo = 一拍一拍推到与目标逐位相同（防停滞挪格保证有限拍内贴齐；200 拍封顶防死循环）
      const settleTo = async (want: any) => {
        let p: any = null;
        for (let i = 0; i < 200; i++) { p = await payloadOf(); if (CH.every((k) => p[k] === want[k])) return p; }
        expect.fail(`200 拍内没贴齐目标 ${JSON.stringify(want)}：末拍 ${JSON.stringify(p)}`);
      };
      const ZERO = { vx: 0, vy: 0, vz: 0, yaw_rate: 0 };
      // 滑杆聚焦 + W：照常前进（第一拍已是平滑起步的非零值 = 5 × α16，不是没响应；按住后精确到缺省上限 5），并拦掉 W 在滑杆上的缺省行为
      key('KeyW', range);
      expect(await payloadOf()).toEqual({ vx: r6(5 * ALPHA16), vy: 0, vz: 0, yaw_rate: 0 });
      expect(controlPayloads(srv).at(-1).vx).toBe(1.341922);
      expect(await settleTo({ vx: 5, vy: 0, vz: 0, yaw_rate: 0 })).toEqual({ vx: 5, vy: 0, vz: 0, yaw_rate: 0 });
      up('KeyW');
      key('KeyD', range); key('KeyQ', range); key('KeyR', range);
      // 左移 / 逆时针转向 / 上升都进了指令，并各自到缺省上限 5 / 1.2 / 2.5
      expect(await settleTo({ vx: 0, vy: -5, vz: 2.5, yaw_rate: 1.2 })).toEqual({ vx: 0, vy: -5, vz: 2.5, yaw_rate: 1.2 });
      up('KeyD'); up('KeyQ'); up('KeyR');
      expect(await settleTo(ZERO)).toEqual(ZERO);
      expect(prevented).toBe(4);
      // 方向键在滑杆上：不当成飞行输入，也不拦（留给滑杆微调）——下发值保持全零
      key('ArrowUp', range); key('ArrowLeft', range); key('ArrowDown', range); key('ArrowRight', range);
      expect(prevented).toBe(4);
      expect(await payloadOf()).toEqual(ZERO);
      expect(await settleTo(ZERO)).toEqual(ZERO);
      for (const c of ['ArrowUp', 'ArrowLeft', 'ArrowDown', 'ArrowRight']) up(c);
      // 焦点不在滑杆上：方向键照常是飞行输入
      key('ArrowUp', null);
      expect(await settleTo({ vx: 5, vy: 0, vz: 0, yaw_rate: 0 })).toEqual({ vx: 5, vy: 0, vz: 0, yaw_rate: 0 });
      up('ArrowUp');
      // 文本类控件：仍然不抢按键（松杆后逐拍衰减回精确 0）
      key('KeyW', { tagName: 'INPUT', type: 'text' });
      key('KeyS', { tagName: 'TEXTAREA' });
      key('KeyR', { tagName: 'SELECT' });
      key('KeyQ', { tagName: 'INPUT', type: 'number' });
      expect(await settleTo(ZERO)).toEqual(ZERO);
      expect(prevented).toBe(5);
      // 复选框聚焦：空格留给复选框（不当成上升，也不拦缺省的勾选）；R 照常上升
      const chk = { tagName: 'INPUT', type: 'checkbox' };
      key('Space', chk);
      expect(prevented).toBe(5);
      expect(await payloadOf()).toEqual(ZERO);
      key('KeyR', chk);
      expect(await settleTo({ vx: 0, vy: 0, vz: 2.5, yaw_rate: 0 })).toEqual({ vx: 0, vy: 0, vz: 2.5, yaw_rate: 0 });
      up('KeyR');
      // 复选框之外空格仍是上升
      key('Space', null);
      expect(await settleTo({ vx: 0, vy: 0, vz: 2.5, yaw_rate: 0 })).toEqual({ vx: 0, vy: 0, vz: 2.5, yaw_rate: 0 });
      up('Space');
      // 节拍定时器仍只算 20 Hz 那一个（50 ms）；手柄自检是独立的 100 ms 定时器，不拖进步进节拍的账
      page.hook.setAuto(true);
      expect(await waitReadoutTimer(page)).toBe(true);
      expect(page.intervals()).toBe(1);
      expect(page.timers().filter((t: any) => t.on).map((t: any) => t.ms).sort((a: number, b: number) => a - b)).toEqual([50, 100]);
      expect(page.intervalLog).toEqual(['start', 'stop', 'start']);   // 节拍日志只记 50 ms 步进定时器：起（startSession）→ 停（setAuto(false)）→ 起（这里）
      page.hook.setAuto(false);
      expect(page.intervals()).toBe(0);
      expect(page.intervalLog).toEqual(['start', 'stop', 'start', 'stop']);
    });
  });

  it('【状态】手感调参静态守卫：URL 参数 tuning、面板 / 读数 / 恢复缺省按钮的 id 与提示文案、地址栏 replaceState、加入页隐藏与不应用、钩子四个调参键、逻辑层导出与平滑接线、键盘过滤不误伤滑杆', () => {
    expect(html).toContain("const TUNE_FROM_URL = parseTuning(urlQ.get('tuning') || '');");
    for (const id of ['tunePanel', 'tuneBody', 'tuneBrief', 'tuneStr', 'tuneUrlNote', 'padReadout', 'btnTuneReset']) expect(html, `缺 #${id}`).toContain(`id="${id}"`);
    // 页面：面板由 TUNING_SPEC 生成（控件 id = tune_<键>），提示文案、地址栏写回、10 Hz 自检、加入页不显示不应用、钩子
    for (const str of [
      "'<div class=\"tuneGrid\">' + cells.join('')",
      'history.replaceState(null, \'\',',
      "if (str) urlQ.set('tuning', str); else urlQ.delete('tuning');",
      'let pageTuning = IS_JOIN ? normalizeTuning({}) : TUNE_FROM_URL.tuning;',
      'if (IS_JOIN) { $(\'tunePanel\').style.display = \'none\'; return; }',
      '$(\'tunePanel\').style.display = \'none\';',
      'if (session && session.mode === \'driver\') session.setTuning(pageTuning);',
      'return mergeAxes(axesFromKeys(keysDown), axesFromGamepad(readGamepad(), pageTuning), virtualAxes);',
      'PAD_READOUT_MS = 100',
      'setInterval(() => { refreshPadReadout(); }, PAD_READOUT_MS)',
      'gamepadReadout(readGamepad(), IS_JOIN ? COCKPIT_TUNING : pageTuning)',
      '调参时操控用 W/A/S/D、Q/E、R/F；方向键留给滑杆',
      '死区 / 曲线只影响手柄，键盘是满杆 ±1',
      '转向发飘/回弹可试 0.16–0.20；越大越柔但更跟手迟',
      '恢复缺省',
      'tuning() { return { ...pageTuning }; },',
      'setTuning(partial) { return applyTuning(partial); },',
      'resetTuning() { return applyTuning(COCKPIT_TUNING); },',
      'gamepad() { return padReadout(); },',
      'initTunePanel();',
    ]) expect(html, `页面缺「${str}」`).toContain(str);
    // 键盘过滤：只有文本类控件不抢按键；滑杆聚焦时 WASD / QE / RF 照常操控，方向键留给滑杆
    expect(html).toContain("(tag === 'INPUT' && type !== 'range' && type !== 'checkbox')) return;");
    expect(html).toContain("if ((type === 'range' && /^Arrow/.test(ev.code)) || (type === 'checkbox' && ev.code === 'Space')) return;");
    expect(html).not.toContain("if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;");
    // 页面不另起速度常量：参数（范围 / 步长 / 缺省）只在逻辑层的 TUNING_SPEC 里
    for (const name of ['TUNING_SPEC', 'normalizeTuning', 'parseTuning', 'tuningToParam', 'shapeCommand', 'gamepadReadout']) {
      expect(html, `页面应从逻辑层引入 ${name}`).toContain(name);
      expect(logic, `逻辑层应导出 ${name}`).toContain(`export ${name === 'TUNING_SPEC' ? 'const TUNING_SPEC' : `function ${name}`}`);
    }
    // 逻辑层：平滑只在持权发 control 那一步、按会话 dtCtrlS 做；缺省 τ=0.16 / circle（2027-01-02 主人试飞后拍板），τ=0 → shapeCommand 原样返回 target（仍可选的旧行为，逐位不变）
    for (const str of [
      'const target = commandFromAxes(axes || EMPTY_AXES, this.tuning);',
      'const shaped = shapeCommand(this._shapedCmd || ZERO_COMMAND, target, this.dtCtrlS || 0.05, this.tuning.smoothTauS);',
      "await this._command('control', shaped, this.pilotSeat);",
      'if (kind === \'release\') this._shapedCmd = null;',
      'this._shapedCmd = null;   // 不持权（自动 / 交还待命 / 别的席位持权 / 权属在途）：清平滑状态，下次接管从零起步',
      'smoothTauS: 0.16,',
      "diagClamp: 'circle',",
      'vHorizMps: 5.0,',
      'vVertMps: 2.5,',
      'yawRateRadS: 1.2,',
      'stickDeadzone: 0.08,',
      'stickExpo: 1.5,',
      'tuning: this.getTuning(),',
      'lastControl: this._shapedCmd ? { ...this._shapedCmd } : null,',
    ]) expect(logic, `逻辑层缺「${str}」`).toContain(str);
    expect(logic.match(/COCKPIT_TUNING\s*=/g)?.length).toBe(1);
    expect(rawHtmlInterpolations(moduleScript(`public/examples/${PAGE}`))).toEqual([]);
    expect(logic).not.toMatch(/mock/i);
    expect(html).not.toMatch(/mock/i);
  });
});
