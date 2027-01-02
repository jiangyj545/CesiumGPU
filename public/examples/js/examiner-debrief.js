/**
 * examiner-debrief.js —— 149 考官席页（examinerDebrief）的纯逻辑层（无 DOM / 零依赖）。
 *
 * 三件事（都能在 node 里单独跑，tests/examples/examinerDebriefPage.spec.ts 直接 import）：
 *   1) 读 episode：两种格式——
 *        · 操作席 / `cli run --out` 导出的 kernel jsonl（逐帧一行 + 末行 manifest；评分卡在 manifest.scorecard）；
 *        · 91 回放页同款 FrameRecord episode JSON（{frames:[{sim_time_s, events, …}], mission?, scorecard?, scenario?}）。
 *   2) 任务视图模型 buildMissionModel：与 91 页 buildMissionModel 同口径——有 scorecard/v1 以它为准
 *      （阶段终态 / 扣分明细 / 规则项 / 人工项）；没有评分卡时用帧内 phase_* / rule_deducted 事件推导并标「待评分」。
 *   3) 人工项：manual-entries/v1 校验 + 合并进评分卡。算法与平台仓 dataset-tools/scorecard-manual.mjs
 *      （validateManualEntries / applyManual）逐行等价——引擎仓不跨仓 import 平台文件，故在此镜像；
 *      探针用 Node 直接调平台仓原实现算期望值，与页面导出逐字节比对（vitest 里另有一组金标向量）。
 *
 * 契约：平台仓 docs/任务阶段化与扣分制评分-设计.md §6.5 评分卡 / §6.7 考官席页。
 */

export const MANUAL_ENTRIES_SCHEMA = 'manual-entries/v1';

/** 帧内裁决事件类型（与 91 页 §M2 同一集合；排序无关） */
export const JUDGE_EVENT_TYPES = Object.freeze([
  'phase_entered', 'phase_completed', 'phase_timed_out', 'mission_failed',
  'gate_held', 'gate_opened', 'gate_timed_out', 'rule_deducted',
]);

/** 阶段终态 → 中文（与 91 页同口径） */
export const PHASE_LABEL = Object.freeze({
  completed: '完成', timed_out: '超时', failed: '失败', aborted: '中止',
  active: '进行中', not_reached: '未进入', pending: '未进入',
});
/** 阶段终态 → 样式类（与 91 页 phaseStrip .seg.* 同一套名字） */
export const PHASE_CLASS = Object.freeze({
  completed: 'completed', timed_out: 'timed_out', failed: 'failed', aborted: 'aborted',
  active: 'active', not_reached: 'pending', pending: 'pending',
});
/** 扣分模式 → 中文（与 91 页同口径） */
export const MODE_LABEL = Object.freeze({ once: '首次即扣', per_occurrence: '按次', per_second: '按秒', manual: '人工' });

const round2 = (x) => Math.round(x * 100) / 100;
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const isStr = (v) => typeof v === 'string';

function fail(msg) {
  throw new Error(`manual entries 校验未通过: ${msg}`);
}

/** 校验录入文件结构，返回规范化后的 entries（不修改入参）。等价于平台仓 validateManualEntries */
export function validateManualEntries(entriesFile) {
  if (entriesFile === null || typeof entriesFile !== 'object' || Array.isArray(entriesFile)) {
    fail('根节点应为 object（manual-entries/v1）');
  }
  if (entriesFile.schema !== MANUAL_ENTRIES_SCHEMA) {
    fail(`schema 应为 "${MANUAL_ENTRIES_SCHEMA}"，实际为 ${JSON.stringify(entriesFile.schema)}`);
  }
  const entries = entriesFile.entries;
  if (!Array.isArray(entries)) fail('entries 应为 array');
  return entries.map((e, i) => {
    const p = `entries[${i}]`;
    if (e === null || typeof e !== 'object' || Array.isArray(e)) fail(`${p} 应为 object`);
    if (!isStr(e.seat) || e.seat.length === 0) fail(`${p}.seat 应为非空 string`);
    if (!isStr(e.rule_id) || e.rule_id.length === 0) fail(`${p}.rule_id 应为非空 string`);
    if (!isNum(e.points) || e.points < 0) fail(`${p}.points 应为 >= 0 的 number`);
    if (e.t_s !== undefined && (!isNum(e.t_s) || e.t_s < 0)) fail(`${p}.t_s 应为 >= 0 的 number`);
    if (e.note !== undefined && !isStr(e.note)) fail(`${p}.note 应为 string`);
    return {
      seat: e.seat,
      rule_id: e.rule_id,
      points: e.points,
      ...(e.t_s !== undefined ? { t_s: e.t_s } : {}),
      ...(e.note !== undefined ? { note: e.note } : {}),
    };
  });
}

/**
 * 把人工扣分合并进评分卡（scorecard/v1），返回新评分卡（不改入参）。
 * 等价于平台仓 applyManual：键序也保持一致（…scorecard 展开在前、覆盖字段按原顺序、新键追加在后），
 * 这样 JSON.stringify 结果与 Node 端逐字节相同。
 */
export function applyManual(scorecard, entriesFile) {
  if (scorecard === null || typeof scorecard !== 'object' || scorecard.schema !== 'scorecard/v1') {
    fail('评分卡应为 scorecard/v1 object');
  }
  const entries = validateManualEntries(entriesFile);
  const manual = (scorecard.manual ?? []).map((m) => ({ ...m }));
  const byId = new Map(manual.map((m) => [m.rule_id, m]));
  const seen = new Set();
  const applied = [];
  for (const e of entries) {
    const m = byId.get(e.rule_id);
    if (m === undefined) fail(`rule_id="${e.rule_id}" 不在评分卡的 manual[] 中`);
    if (m.applied === true || seen.has(e.rule_id)) fail(`rule_id="${e.rule_id}" 重复录入（每项只能录入一次）`);
    if (e.points > m.points) fail(`rule_id="${e.rule_id}" points=${e.points} 超过该项满分 ${m.points}`);
    if ((scorecard.deductions ?? []).some((d) => d.rule_id === e.rule_id && d.mode === 'manual')) {
      fail(`rule_id="${e.rule_id}" 在 deductions[] 中已有 manual 记录（评分卡已被合并过）`);
    }
    seen.add(e.rule_id);
    m.applied = true;
    applied.push({ ...e, title: m.title });
  }
  // 追加人工扣分记录（mode:'manual'，t_s 缺省 0），按 (t_s, 原序) 重排 seq
  const autoDeds = (scorecard.deductions ?? []).map((d, i) => ({ d, ord: i }));
  const manualDeds = applied.map((e, i) => ({
    d: {
      rule_id: e.rule_id,
      t_s: e.t_s ?? 0,
      points: e.points,
      mode: 'manual',
      evidence: { seat: e.seat, ...(e.note !== undefined ? { note: e.note } : {}) },
    },
    ord: autoDeds.length + i,
  }));
  const merged = [...autoDeds, ...manualDeds].sort((a, b) => a.d.t_s - b.d.t_s || a.ord - b.ord);
  // 自动记录自带的 seq 是合并前的旧序号——必须以重排后的位置覆盖
  const deductions = merged.map(({ d }, i) => ({ ...d, seq: i + 1 }));
  // items：原自动项 + 每个已录入人工项追加一条
  const items = [
    ...(scorecard.items ?? []).map((it) => ({ ...it })),
    ...applied.map((e) => ({
      rule_id: e.rule_id,
      title: e.title,
      critical: false,
      mode: 'manual',
      points_deducted: round2(e.points),
      occurrences: 1,
    })),
  ];
  let deducted = 0;
  for (const d of deductions) deducted = round2(deducted + d.points);
  const total = scorecard.total_points;
  const finalPoints = round2(Math.max(0, total - deducted));
  const pendingManual = manual.filter((m) => m.applied !== true).length;
  const failReasons = [];
  if (scorecard.mission_status !== 'completed') failReasons.push(`mission_${scorecard.mission_status}`);
  for (const it of items) {
    if (it.critical === true && it.occurrences > 0) failReasons.push(`critical:${it.rule_id}`);
  }
  if (finalPoints < scorecard.pass_points) failReasons.push(`score_below_pass:${finalPoints}<${scorecard.pass_points}`);
  return {
    ...scorecard,
    deducted_points: deducted,
    final_points: finalPoints,
    verdict: failReasons.length === 0 ? 'pass' : 'fail',
    fail_reasons: failReasons,
    pending_manual: pendingManual,
    items,
    deductions,
    manual,
  };
}

/** 人工项录入文件（manual-entries/v1）规范化对象 → 导出文本 */
export function manualEntriesText(entriesFile) {
  const normalized = { schema: MANUAL_ENTRIES_SCHEMA, entries: validateManualEntries(entriesFile) };
  return JSON.stringify(normalized, null, 2) + '\n';
}

/**
 * 解析 episode 文本 → 归一化模型：
 *   { format, scenarioId, episodeId, endReason, frameHz, frames:[{t, events}], scorecard, mission, manifest }
 * 支持：kernel jsonl（末行 manifest）/ FrameRecord episode JSON（91 页同款）/ 已解析对象直接走 normalizeEpisodeObject。
 */
export function parseEpisodeText(text) {
  if (typeof text !== 'string' || text.trim().length === 0) throw new Error('episode 文本为空');
  const trimmed = text.trim();
  if (trimmed.startsWith('{')) {
    // 要么是整份 FrameRecord episode JSON，要么是只有一行的 kernel jsonl（不可能有 ≥2 帧）
    let obj = null;
    try { obj = JSON.parse(trimmed); } catch (e) { obj = null; }
    if (obj && Array.isArray(obj.frames)) return normalizeEpisodeObject(obj, 'frame-record-json');
    if (obj && obj.type === 'manifest') throw new Error('episode 数据无效：只有 manifest，没有帧');
    // 否则按 jsonl 走（首行恰好是合法 JSON 的帧）
  }
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) throw new Error('episode 数据无效：需要逐帧 jsonl（末行 manifest），至少 2 行');
  const rows = [];
  for (let i = 0; i < lines.length; i++) {
    try {
      rows.push(JSON.parse(lines[i]));
    } catch (e) {
      throw new Error(`episode 第 ${i + 1} 行 JSON 解析失败: ${e.message}`);
    }
  }
  let manifest = null;
  if (rows[rows.length - 1] && rows[rows.length - 1].type === 'manifest') manifest = rows.pop();
  if (rows.length === 0) throw new Error('episode 数据无效：缺少 frames');
  return normalizeEpisodeObject({ frames: rows, manifest, scorecard: manifest ? manifest.scorecard : undefined, mission: undefined, scenario: undefined }, 'kernel-jsonl');
}

function normalizeEpisodeObject(obj, format) {
  const rawFrames = Array.isArray(obj.frames) ? obj.frames : [];
  if (rawFrames.length < 1) throw new Error('episode 数据无效：frames 为空');
  const frames = rawFrames.map((f, i) => {
    const t = isNum(f.sim_t_s) ? f.sim_t_s : (isNum(f.sim_time_s) ? f.sim_time_s : 0);
    const evs = Array.isArray(f.events) ? f.events.filter((e) => e && typeof e.type === 'string') : [];
    return { t, events: evs, raw: f };
  });
  const manifest = obj.manifest && typeof obj.manifest === 'object' ? obj.manifest : null;
  const scenario = obj.scenario && typeof obj.scenario === 'object' ? obj.scenario : null;
  const mission = (obj.mission && Array.isArray(obj.mission.phases)) ? obj.mission
    : (scenario && scenario.mission && Array.isArray(scenario.mission.phases) ? scenario.mission : null);
  let scorecard = null;
  if (obj.scorecard && obj.scorecard.schema === 'scorecard/v1') scorecard = obj.scorecard;
  else if (manifest && manifest.scorecard && manifest.scorecard.schema === 'scorecard/v1') scorecard = manifest.scorecard;
  const scenarioId = (typeof obj.scenario_id === 'string' && obj.scenario_id)
    || (manifest && typeof manifest.scenario_id === 'string' ? manifest.scenario_id : null)
    || (scenario && typeof scenario.scenario_id === 'string' ? scenario.scenario_id : null);
  const episodeId = (typeof obj.episode_id === 'string' && obj.episode_id) ? obj.episode_id : null;
  const endReason = (manifest && manifest.end_reason) || (typeof obj.end_reason === 'string' ? obj.end_reason : null);
  // 帧率声明与 91 页同口径：(meta.frame_rate_hz || meta.hz) > 顶层 frame_rate_hz > 顶层 hz（农场 episode.json 顶层记的是 hz）
  // > manifest.params.frame_hz（kernel jsonl）；都没有就留 null（页面显示「帧率未声明」，不编缺省值）
  let frameHz = null;
  if (obj.meta && isNum(obj.meta.frame_rate_hz)) frameHz = obj.meta.frame_rate_hz;
  else if (obj.meta && isNum(obj.meta.hz)) frameHz = obj.meta.hz;
  else if (isNum(obj.frame_rate_hz)) frameHz = obj.frame_rate_hz;
  else if (isNum(obj.hz)) frameHz = obj.hz;
  else if (manifest && manifest.params && isNum(manifest.params.frame_hz)) frameHz = manifest.params.frame_hz;
  return { format, scenarioId, episodeId, endReason, frameHz, frames, scorecard, mission, manifest };
}

/**
 * 由帧内裁决事件 + episode 顶层 mission / scorecard 构造任务视图模型（纯函数；与 91 页 buildMissionModel 同口径）。
 * 无 mission 数据（无评分卡、无 mission 快照、无裁决事件）返回 null。
 */
export function buildMissionModel(ep) {
  const frames = ep.frames;
  const lastT = frames[frames.length - 1].t;
  const events = [];
  frames.forEach((f, fi) => {
    for (const e of f.events) {
      if (!JUDGE_EVENT_TYPES.includes(e.type)) continue;
      events.push({
        fi, t: isNum(e.t) ? e.t : f.t, type: e.type,
        payload: (e.payload && typeof e.payload === 'object') ? e.payload : {},
      });
    }
  });
  const card = ep.scorecard && ep.scorecard.schema === 'scorecard/v1' ? ep.scorecard : null;
  const mission = ep.mission && Array.isArray(ep.mission.phases) ? ep.mission : null;
  if (!card && !mission && events.length === 0) return null;

  // ① 事件侧：阶段起止、门控、扣分事件
  const evPhase = new Map();
  const gates = [];
  const evDeds = [];
  let failedPhase = null;
  for (const e of events) {
    const p = e.payload;
    const pid = typeof p.phase === 'string' ? p.phase : null;
    if (e.type === 'phase_entered') {
      if (pid && !evPhase.has(pid)) evPhase.set(pid, { enterT: e.t, endT: null, closed: false, timedOut: false });
    } else if (e.type === 'phase_completed' || e.type === 'phase_timed_out') {
      const x = pid ? evPhase.get(pid) : null;
      if (x) { x.endT = e.t; x.closed = true; x.timedOut = e.type === 'phase_timed_out'; }
    } else if (e.type === 'mission_failed') {
      failedPhase = pid;
    } else if (e.type === 'gate_held') {
      gates.push({ phase: pid, waypoint: p.waypoint, heldT: e.t, openedT: null, waited: null, timedOut: false });
    } else if (e.type === 'gate_opened' || e.type === 'gate_timed_out') {
      for (let i = gates.length - 1; i >= 0; i--) {
        if (gates[i].phase === pid && gates[i].openedT === null) {
          gates[i].openedT = e.t;
          gates[i].waited = p.waited_s;
          gates[i].timedOut = e.type === 'gate_timed_out';
          break;
        }
      }
    } else if (e.type === 'rule_deducted') {
      evDeds.push({
        key: `e${evDeds.length}`, t: typeof p.t_start === 'number' ? p.t_start : e.t, eventT: e.t,
        tStart: p.t_start, tEnd: p.t_end, rule: String(p.rule), title: '', mode: String(p.mode),
        points: isNum(p.points) ? round2(p.points) : 0, phase: null, critical: false,
      });
    }
  }
  // ② 阶段表：评分卡 phases[] 为准（含未进入阶段与标题）；没有评分卡时用 mission 快照补全声明顺序，
  //    录完仍在进行的阶段记「中止」
  const fromEv = (id, title) => {
    const x = evPhase.get(id);
    if (!x) return { id, title: title || null, status: 'not_reached', enterT: null, endT: null, points: null };
    return {
      id, title: title || null,
      status: failedPhase === id ? 'failed' : x.closed ? (x.timedOut ? 'timed_out' : 'completed') : 'aborted',
      enterT: x.enterT, endT: x.closed ? x.endT : lastT, points: null,
    };
  };
  let phases;
  if (card && Array.isArray(card.phases)) {
    phases = card.phases.map((p) => ({
      id: p.id, title: p.title || null,
      status: (p.status === 'timed_out' && failedPhase === p.id) ? 'failed' : p.status,
      enterT: p.entered_t_s, endT: p.ended_t_s, points: p.points_deducted,
    }));
  } else {
    phases = (mission ? mission.phases : []).map((m) => fromEv(m.id, m.title));
    const declared = new Set(phases.map((p) => p.id));
    for (const id of evPhase.keys()) if (!declared.has(id)) phases.push(fromEv(id, null));
  }
  // ③ 扣分：评分卡 deductions[] 为准（含人工项、所属阶段、致命标记）；没有评分卡时用 rule_deducted 事件
  let deductions;
  let items;
  let manual = [];
  if (card) {
    items = Array.isArray(card.items) ? card.items : [];
    const criticalIds = new Set(items.filter((it) => it.critical === true).map((it) => it.rule_id));
    const titleOf = new Map(items.map((it) => [it.rule_id, it.title]));
    deductions = (Array.isArray(card.deductions) ? card.deductions : []).map((d, i) => ({
      key: `s${i}`, t: d.t_s, tStart: d.t_start, tEnd: d.t_end, rule: d.rule_id, title: titleOf.get(d.rule_id) || '',
      mode: d.mode, points: isNum(d.points) ? round2(d.points) : 0, phase: d.phase || null, critical: criticalIds.has(d.rule_id),
      evidence: d.evidence && typeof d.evidence === 'object' ? d.evidence : null,
    }));
    manual = Array.isArray(card.manual) ? card.manual : [];
  } else {
    deductions = evDeds;
    const byRule = new Map();
    for (const d of evDeds) {
      const it = byRule.get(d.rule)
        || { rule_id: d.rule, title: '', mode: d.mode, critical: false, occurrences: 0, points_deducted: 0 };
      it.occurrences += 1;
      it.points_deducted = round2(it.points_deducted + d.points);
      byRule.set(d.rule, it);
    }
    items = [...byRule.values()];
  }
  return { card, mission, events, phases, gates, deductions, items, manual, failedPhase, lastT };
}

/** 扣分原文（与 91 页 dedTitle 同口径） */
export function deductionText(d) {
  const fmtT = (v) => (isNum(v) ? `${Number(v.toFixed(2))}s` : '—');
  const when = d.mode === 'per_second' && isNum(d.tStart) ? `${fmtT(d.tStart)}–${fmtT(d.tEnd)}` : fmtT(d.t);
  return `${d.rule}${d.title ? ` ${d.title}` : ''} · ${MODE_LABEL[d.mode] || d.mode} ${d.points} 分（${when}${d.phase ? `，阶段 ${d.phase}` : ''}${d.critical ? '，致命项' : ''}）`;
}
