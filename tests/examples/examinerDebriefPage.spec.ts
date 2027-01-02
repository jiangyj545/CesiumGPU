/**
 * 149_examinerDebrief 示例页（低空训练 M4 考官席）守卫：静态约束 + 逻辑层行为测试（纯 CPU：不碰 GPU / 不联网）。
 *
 * 守的是「看着像评分卡、数字却和平台仓对不上」的事：
 *  1. 页面能力：载入 episode、阶段条 / 扣分明细 / 评分卡、人工项录入、导出 manual-entries.json 与合并评分卡、
 *     无评分卡时的明确提示与 cli judge 补算办法、探针钩子 window.__M4_EXAMINER__ 键齐全；
 *  2. 不跨仓 import：引擎仓页面不 import 平台仓文件（逻辑层 ./js/examiner-debrief.js 是平台仓
 *     dataset-tools/scorecard-manual.mjs 的逐行镜像），也不依赖 WebGPU（纯面板页）；
 *  3. 【金标】人工项条目格式与合并算法必须与平台仓一致：下面 GOLD 的期望值全部由平台仓【原实现】
 *     validateManualEntries / applyManual 实跑得出（生成脚本见文末注释），页面逻辑层的输出须逐字节相同——
 *     合并产物的序列化 = JSON.stringify(…, null, 2) + '\n'（与平台仓 `cli judge --out` 同一写法）；
 *  4. 入口：config.js 登记、scenes/index.html 卡片；
 *  5. 读 episode（kernel jsonl / FrameRecord episode JSON）与任务视图模型（91 页同口径）；
 *  6. 两页对接：操作席「导出本集」的文本能被考官席原样读入并建出任务视图。
 *
 * 契约：平台仓 docs/任务阶段化与扣分制评分-设计.md §6.5 评分卡 / §6.7（M3 人工操控通道 / M4 考官席页）。
 */
import { describe, expect, it } from 'vitest';
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）
import { readFileSync } from 'node:fs';
// @ts-ignore -- 同上
import { join } from 'node:path';
// @ts-ignore -- 示例页逻辑层是纯 JS ESM（不在 tsconfig include 内；这里抽出源码直接执行）
import * as ex from '../../public/examples/js/examiner-debrief.js';
// @ts-ignore -- 同上（两页对接用：操作席逻辑层）
import * as cockpit from '../../public/examples/js/cockpit-session.js';
// @ts-ignore -- 内联脚本「抽出源码执行」底座（非 spec：文件名不带 .spec）
import { EXAMINER_PAGE, COCKPIT_PAGE, loadExaminerPage, rawHtmlInterpolations, rawLeaks, moduleScript, readText as harnessReadText } from './pageHarness';

declare const __dirname: string;

const ROOT = join(__dirname, '../..');
const PAGE = '149_examinerDebrief.html';
const LOGIC = 'public/examples/js/examiner-debrief.js';

interface CatalogItem { name: string; fileName: string }
interface CatalogCategory { name: string; items: CatalogItem[] }
interface GoldOk { name: string; card: string; file: any; text: string }
interface GoldErr { name: string; card: string; file: any; error: string }
interface GoldVectorSet {
  ok: GoldOk[];
  err: GoldErr[];
  validate: { input: any; normalized: any; inputUnchanged: boolean };
}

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
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v));
/** 精确报错文案（toThrow(string) 只做子串匹配，这里要逐字） */
function thrown(fn: () => unknown): string {
  try { fn(); } catch (e) { return (e as Error).message; }
  throw new Error('期望抛错却没有抛');
}

const html = readText(`public/examples/${PAGE}`);
const logic = readText(LOGIC);
const X = ex as any;
const C = cockpit as any;

describe('149 考官席页 · 页面能力与契约接线（静态）', () => {
  it('【前置条件】页面存在、引入逻辑层、置 __DEMO_OK；纯面板页不依赖 WebGPU / 引擎启动模板', () => {
    expect(html).toContain("from './js/examiner-debrief.js';");
    expect(html).toContain('window.__DEMO_OK = true;');
    expect(html).not.toContain("from '/src/index.ts'");
    expect(html).not.toMatch(/DemoUtils\.startup|requestAdapter|new engine\.Viewer/);
    expect(html).toContain('<title>示例 149：低空训练 · 考官席');
  });

  it('【不变量】不跨仓 import 平台仓文件（逻辑层是镜像，不是引用）；不引用 mock 兜底', () => {
    expect(html).not.toMatch(/from\s+['"][^'"]*(dataset-tools|scorecard-manual\.mjs)/);
    expect(logic).not.toMatch(/^\s*import\s/m);                           // 逻辑层零依赖（没有任何 import / require 语句）
    expect(logic).not.toMatch(/\brequire\s*\(/);
    expect(html).not.toMatch(/\bmock\b/i);
    expect(logic).not.toMatch(/\bmock\b/i);
    expect(logic).toContain('dataset-tools/scorecard-manual.mjs');        // 镜像出处写在注释里
    expect(logic).toContain('validateManualEntries / applyManual）逐行等价');
  });

  it('【状态】URL 参数 episode（打开即载入）与载入三入口：选择框 / 拖放 / 钩子', () => {
    expect(html).toContain("const EPISODE_URL = urlQ.get('episode') || '';");
    expect(html).toContain('if (EPISODE_URL) await window.__M4_EXAMINER__.loadUrl(EPISODE_URL);');
    expect(html).toContain('type="file" id="fileIn" accept=".jsonl,.ndjson,.json,.txt"');
    expect(html).toContain("$('btnLoad').onclick = () => $('fileIn').click();");
    expect(html).toContain("$('fileIn').addEventListener('change'");
    expect(html).toContain("window.addEventListener('drop',");
    expect(html).toContain('try { text = await file.text(); }');
  });

  it('【状态】控件与关键文案：阶段条 / 门控 / 扣分明细 / 评分卡 / 人工项录入 / 两个导出 / 清空', () => {
    for (const [id, label] of [['btnExportEntries', '导出 manual-entries.json'], ['btnMerge', '合并导出评分卡'], ['btnClear', '清空录入'], ['btnLoad', '载入 episode…']]) {
      expect(html, `缺按钮 ${id}`).toMatch(new RegExp(`id="${id}"[^>]*>${label.replace(/[.…]/g, '\\$&')}`));
    }
    for (const id of ['infoGrid', 'noCard', 'cardTag', 'phaseStrip', 'gateList', 'dedTrack', 'dedList', 'frameReadout', 'scoreSummary', 'itemBody', 'manualCards', 'entryMsg', 'entryList', 'mergeState', 'loadStatus']) {
      expect(html, `缺元素 #${id}`).toContain(`id="${id}"`);
    }
    for (const text of ['人工项录入', '待导出录入清单', '待评分', 'manual-entries/v1', 'scorecard/v1', '本集没有评分卡', '任务阶段', '扣分明细', '评分卡']) {
      expect(html, `缺文案「${text}」`).toContain(text);
    }
    // 导出文件名与任务口径一致
    expect(html).toContain("downloadText('manual-entries.json', text, 'application/json');");
    expect(html).toContain("downloadText('scorecard-merged.json', text, 'application/json');");
  });

  it('【后置条件】无评分卡时的明确提示 + cli judge 补算办法（不是白屏 / 不是静默空表）', () => {
    expect(html).toContain('<h2>本集没有评分卡（scorecard/v1）</h2>');
    const banner = html.slice(html.indexOf('id="noCard"'), html.indexOf('id="cardCard"'));
    expect(banner.length).toBeGreaterThan(400);
    for (const s of ['npx tsx src/cli.ts judge', '--scenario', '--out scorecard.json', '--emit scored-episode.json', 'manifest.scorecard', '不能录入人工项', 'rule_deducted']) {
      expect(banner, `无评分卡提示缺「${s}」`).toContain(s);
    }
    // 显隐跟着「已载入且无评分卡」走；人工项区同步给出不能录入的说明
    expect(html).toContain("$('noCard').style.display = EP && !EP.scorecard ? '' : 'none';");
    expect(html).toContain('<b>不能录入人工项</b>');
    // 载入失败：状态行写原因并回到空态（不吞错）
    expect(html).toContain('setLoadStatus(`载入失败：${e.message}`, true);');
  });

  it('【转移】合并导出走逻辑层 applyManual，序列化与平台仓 cli judge --out 相同；录入清单走 validateManualEntries', () => {
    expect(html).toContain('return JSON.stringify(applyManual(card, entriesFile()), null, 2) + \'\\n\';');
    expect(html).toContain('return manualEntriesText(entriesFile());');
    expect(html).toContain('const card = baseCard();');
    // 合并永远从【原始评分卡】算（不从合并结果再合并）：幂等、可重复导出
    expect(html).toContain("if (!card) throw new Error('本集没有评分卡（scorecard/v1），无法合并人工项——先用 cli judge 补算评分卡');");
    // 录入时的语义校验与 applyManual 同一组前置条件
    for (const s of ['不在评分卡的 manual[] 中', '重复录入（每项只能录入一次）', '在 deductions[] 中已有 manual 记录（评分卡已被合并过）', '超过该项满分']) {
      expect(html, `录入校验缺「${s}」`).toContain(s);
    }
    expect(html).toContain("norm = validateManualEntries({ schema: MANUAL_ENTRIES_SCHEMA, entries: [cand] })[0];");
  });

  it('【后置条件】探针钩子 window.__M4_EXAMINER__ 键齐全（载入 / 状态 / 录入 / 导出文本 / 下载）', () => {
    expect(html).toContain('window.__M4_EXAMINER__ = {');
    for (const key of ['get ready()', 'loadText(text, label)', 'async loadUrl(url)', 'get state()', 'get model()', 'get card()', 'get displayCard()', 'get entries()', 'get lastExport()', 'addEntry(idx)', 'removeEntry(i)', 'entriesText()', 'mergedText()', 'exportEntries()', 'exportMerged()', 'downloadText,']) {
      expect(html, `__M4_EXAMINER__ 缺少 ${key}`).toContain(key);
    }
  });

  it('【不变量】阶段状态 → 样式类齐全：PHASE_CLASS 的每个取值在页面阶段条 CSS 里都有对应配色', () => {
    const classes = [...new Set(Object.values(X.PHASE_CLASS) as string[])] as string[];
    expect(classes.sort()).toEqual(['aborted', 'active', 'completed', 'failed', 'pending', 'timed_out']);
    for (const cls of classes) expect(html, `阶段条缺 .seg.${cls} 配色`).toContain(`#phaseStrip .seg.${cls} {`);
    // 页面渲染用的就是这两个表（不另起一套状态名）
    expect(html).toContain('import {\n      MANUAL_ENTRIES_SCHEMA, PHASE_LABEL, PHASE_CLASS, MODE_LABEL,');
    expect(html).toContain('const cls = PHASE_CLASS[p.status] || \'pending\';');
    expect(html).toContain("${esc(PHASE_LABEL[p.status] || p.status)}");
  });

  it('【前置条件】config.js 登记（物理仿真类目、紧挨 148 之后、全目录只登记一次）与 scenes/index.html 卡片', () => {
    const categories = loadCatalog();
    const category = categories.find((c) => c.name === '物理仿真');
    expect(category, 'config.js 里没有「物理仿真」分类').toBeDefined();
    if (!category) return;
    const names = category.items.map((it) => it.fileName);
    expect(names.indexOf(PAGE)).toBe(names.indexOf('148_trainingCockpit.html') + 1);
    expect(names.indexOf(PAGE)).toBe(names.indexOf('137_groundcar.html') + 2);
    expect(categories.flatMap((c) => c.items).filter((it) => it.fileName === PAGE)).toHaveLength(1);
    const scenes = readText('public/scenes/index.html');
    expect(scenes).toContain('<h3>低空训练 · 考官席</h3>');
    expect(scenes).toContain("window.open('/examples/149_examinerDebrief.html', '_blank')");
    expect(scenes).toContain('/examples/149_examinerDebrief.html</code> 考官席');
  });
});

// ───────────────────────────── 金标向量（平台仓原实现实跑得出）─────────────────────────────
// 生成方式（只读 import 平台仓，不改平台仓）：node E:/Temp/p118/m4/gen_gold.mjs
//   import { validateManualEntries, applyManual } from 'file:///D:/work/仿真/dataset-tools/scorecard-manual.mjs'
//   对每个用例：text = JSON.stringify(applyManual(card, entriesFile), null, 2) + '\n'；err.error = 抛出的 message
const GOLD_CARDS = {
  "A": {
    "schema": "scorecard/v1",
    "scenario_id": "mission-manual-multirotor",
    "seed": "640921000001",
    "mission_id": "manual-patrol-v1",
    "rubric_id": "manual-patrol-v1",
    "mission_status": "completed",
    "total_points": 100,
    "pass_points": 80,
    "deducted_points": 5,
    "final_points": 95,
    "verdict": "pass",
    "fail_reasons": [],
    "pending_manual": 1,
    "phases": [
      {
        "id": "p1",
        "title": "起飞至巡航高度",
        "status": "completed",
        "entered_t_s": 0,
        "ended_t_s": 3.42,
        "duration_s": 3.42,
        "points_deducted": 0
      },
      {
        "id": "p2",
        "title": "人工接管·抵近侦察点并悬停确认",
        "status": "completed",
        "entered_t_s": 3.43,
        "ended_t_s": 21.9,
        "duration_s": 18.47,
        "points_deducted": 0
      },
      {
        "id": "p3",
        "title": "交还续飞·停等指挥放行",
        "status": "completed",
        "entered_t_s": 21.91,
        "ended_t_s": 36.4,
        "duration_s": 14.49,
        "points_deducted": 5
      },
      {
        "id": "p4",
        "title": "返航",
        "status": "completed",
        "entered_t_s": 36.41,
        "ended_t_s": 47.2,
        "duration_s": 10.79,
        "points_deducted": 0
      }
    ],
    "items": [
      {
        "rule_id": "M01",
        "title": "交还后等待指挥放行耗时",
        "critical": false,
        "mode": "per_second",
        "points_deducted": 5,
        "occurrences": 1
      },
      {
        "rule_id": "M02",
        "title": "人工接管期间低于安全高度",
        "critical": false,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      },
      {
        "rule_id": "M04",
        "title": "发生碰撞",
        "critical": true,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      }
    ],
    "deductions": [
      {
        "seq": 1,
        "rule_id": "M01",
        "t_s": 14.2,
        "phase": "p3",
        "points": 5,
        "mode": "per_second",
        "t_start": 8.7,
        "t_end": 14.2,
        "evidence": {
          "cmd": "ack",
          "from": "commander"
        }
      }
    ],
    "manual": [
      {
        "rule_id": "M03",
        "title": "抵近侦察悬停稳定性（人工项）",
        "points": 5,
        "hint": "考官回放时观察悬停漂移与姿态抖动，酌情扣分",
        "applied": false
      }
    ]
  },
  "B": {
    "schema": "scorecard/v1",
    "scenario_id": "s",
    "seed": "1",
    "mission_id": "m",
    "rubric_id": "r",
    "mission_status": "completed",
    "total_points": 100,
    "pass_points": 80,
    "deducted_points": 10,
    "final_points": 90,
    "verdict": "pass",
    "fail_reasons": [],
    "pending_manual": 2,
    "phases": [
      {
        "id": "p1",
        "title": "一",
        "status": "completed",
        "entered_t_s": 0,
        "ended_t_s": 2,
        "duration_s": 2,
        "points_deducted": 10
      }
    ],
    "items": [
      {
        "rule_id": "R01",
        "title": "自动项",
        "critical": false,
        "mode": "once",
        "points_deducted": 10,
        "occurrences": 1
      }
    ],
    "deductions": [
      {
        "seq": 1,
        "rule_id": "R01",
        "t_s": 1.5,
        "phase": "p1",
        "points": 10,
        "mode": "once",
        "evidence": {
          "state": {
            "alt_m": 20,
            "speed_mps": 3
          }
        }
      }
    ],
    "manual": [
      {
        "rule_id": "R04",
        "title": "悬停稳定性",
        "points": 5,
        "hint": "看回放",
        "applied": false
      },
      {
        "rule_id": "R05",
        "title": "投放落点",
        "points": 10,
        "applied": false
      }
    ]
  },
  "Inc": {
    "schema": "scorecard/v1",
    "scenario_id": "mission-manual-multirotor",
    "seed": "640921000001",
    "mission_id": "manual-patrol-v1",
    "rubric_id": "manual-patrol-v1",
    "mission_status": "incomplete",
    "total_points": 100,
    "pass_points": 80,
    "deducted_points": 5,
    "final_points": 95,
    "verdict": "fail",
    "fail_reasons": [
      "mission_incomplete"
    ],
    "pending_manual": 1,
    "phases": [
      {
        "id": "p1",
        "title": "起飞至巡航高度",
        "status": "completed",
        "entered_t_s": 0,
        "ended_t_s": 3.42,
        "duration_s": 3.42,
        "points_deducted": 0
      },
      {
        "id": "p2",
        "title": "人工接管·抵近侦察点并悬停确认",
        "status": "completed",
        "entered_t_s": 3.43,
        "ended_t_s": 21.9,
        "duration_s": 18.47,
        "points_deducted": 0
      },
      {
        "id": "p3",
        "title": "交还续飞·停等指挥放行",
        "status": "completed",
        "entered_t_s": 21.91,
        "ended_t_s": 36.4,
        "duration_s": 14.49,
        "points_deducted": 5
      },
      {
        "id": "p4",
        "title": "返航",
        "status": "completed",
        "entered_t_s": 36.41,
        "ended_t_s": 47.2,
        "duration_s": 10.79,
        "points_deducted": 0
      }
    ],
    "items": [
      {
        "rule_id": "M01",
        "title": "交还后等待指挥放行耗时",
        "critical": false,
        "mode": "per_second",
        "points_deducted": 5,
        "occurrences": 1
      },
      {
        "rule_id": "M02",
        "title": "人工接管期间低于安全高度",
        "critical": false,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      },
      {
        "rule_id": "M04",
        "title": "发生碰撞",
        "critical": true,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      }
    ],
    "deductions": [
      {
        "seq": 1,
        "rule_id": "M01",
        "t_s": 14.2,
        "phase": "p3",
        "points": 5,
        "mode": "per_second",
        "t_start": 8.7,
        "t_end": 14.2,
        "evidence": {
          "cmd": "ack",
          "from": "commander"
        }
      }
    ],
    "manual": [
      {
        "rule_id": "M03",
        "title": "抵近侦察悬停稳定性（人工项）",
        "points": 5,
        "hint": "考官回放时观察悬停漂移与姿态抖动，酌情扣分",
        "applied": false
      }
    ]
  },
  "Applied": {
    "schema": "scorecard/v1",
    "scenario_id": "mission-manual-multirotor",
    "seed": "640921000001",
    "mission_id": "manual-patrol-v1",
    "rubric_id": "manual-patrol-v1",
    "mission_status": "completed",
    "total_points": 100,
    "pass_points": 80,
    "deducted_points": 5,
    "final_points": 95,
    "verdict": "pass",
    "fail_reasons": [],
    "pending_manual": 0,
    "phases": [
      {
        "id": "p1",
        "title": "起飞至巡航高度",
        "status": "completed",
        "entered_t_s": 0,
        "ended_t_s": 3.42,
        "duration_s": 3.42,
        "points_deducted": 0
      },
      {
        "id": "p2",
        "title": "人工接管·抵近侦察点并悬停确认",
        "status": "completed",
        "entered_t_s": 3.43,
        "ended_t_s": 21.9,
        "duration_s": 18.47,
        "points_deducted": 0
      },
      {
        "id": "p3",
        "title": "交还续飞·停等指挥放行",
        "status": "completed",
        "entered_t_s": 21.91,
        "ended_t_s": 36.4,
        "duration_s": 14.49,
        "points_deducted": 5
      },
      {
        "id": "p4",
        "title": "返航",
        "status": "completed",
        "entered_t_s": 36.41,
        "ended_t_s": 47.2,
        "duration_s": 10.79,
        "points_deducted": 0
      }
    ],
    "items": [
      {
        "rule_id": "M01",
        "title": "交还后等待指挥放行耗时",
        "critical": false,
        "mode": "per_second",
        "points_deducted": 5,
        "occurrences": 1
      },
      {
        "rule_id": "M02",
        "title": "人工接管期间低于安全高度",
        "critical": false,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      },
      {
        "rule_id": "M04",
        "title": "发生碰撞",
        "critical": true,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      }
    ],
    "deductions": [
      {
        "seq": 1,
        "rule_id": "M01",
        "t_s": 14.2,
        "phase": "p3",
        "points": 5,
        "mode": "per_second",
        "t_start": 8.7,
        "t_end": 14.2,
        "evidence": {
          "cmd": "ack",
          "from": "commander"
        }
      }
    ],
    "manual": [
      {
        "rule_id": "M03",
        "title": "抵近侦察悬停稳定性（人工项）",
        "points": 5,
        "hint": "考官回放时观察悬停漂移与姿态抖动，酌情扣分",
        "applied": true
      }
    ]
  },
  "Merged": {
    "schema": "scorecard/v1",
    "scenario_id": "mission-manual-multirotor",
    "seed": "640921000001",
    "mission_id": "manual-patrol-v1",
    "rubric_id": "manual-patrol-v1",
    "mission_status": "completed",
    "total_points": 100,
    "pass_points": 80,
    "deducted_points": 5,
    "final_points": 95,
    "verdict": "pass",
    "fail_reasons": [],
    "pending_manual": 1,
    "phases": [
      {
        "id": "p1",
        "title": "起飞至巡航高度",
        "status": "completed",
        "entered_t_s": 0,
        "ended_t_s": 3.42,
        "duration_s": 3.42,
        "points_deducted": 0
      },
      {
        "id": "p2",
        "title": "人工接管·抵近侦察点并悬停确认",
        "status": "completed",
        "entered_t_s": 3.43,
        "ended_t_s": 21.9,
        "duration_s": 18.47,
        "points_deducted": 0
      },
      {
        "id": "p3",
        "title": "交还续飞·停等指挥放行",
        "status": "completed",
        "entered_t_s": 21.91,
        "ended_t_s": 36.4,
        "duration_s": 14.49,
        "points_deducted": 5
      },
      {
        "id": "p4",
        "title": "返航",
        "status": "completed",
        "entered_t_s": 36.41,
        "ended_t_s": 47.2,
        "duration_s": 10.79,
        "points_deducted": 0
      }
    ],
    "items": [
      {
        "rule_id": "M01",
        "title": "交还后等待指挥放行耗时",
        "critical": false,
        "mode": "per_second",
        "points_deducted": 5,
        "occurrences": 1
      },
      {
        "rule_id": "M02",
        "title": "人工接管期间低于安全高度",
        "critical": false,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      },
      {
        "rule_id": "M04",
        "title": "发生碰撞",
        "critical": true,
        "mode": "once",
        "points_deducted": 0,
        "occurrences": 0
      }
    ],
    "deductions": [
      {
        "seq": 1,
        "rule_id": "M01",
        "t_s": 14.2,
        "phase": "p3",
        "points": 5,
        "mode": "per_second",
        "t_start": 8.7,
        "t_end": 14.2,
        "evidence": {
          "cmd": "ack",
          "from": "commander"
        }
      },
      {
        "seq": 2,
        "rule_id": "M03",
        "t_s": 18.5,
        "points": 3,
        "mode": "manual",
        "evidence": {
          "seat": "examiner-1",
          "note": "旧"
        }
      }
    ],
    "manual": [
      {
        "rule_id": "M03",
        "title": "抵近侦察悬停稳定性（人工项）",
        "points": 5,
        "hint": "考官回放时观察悬停漂移与姿态抖动，酌情扣分",
        "applied": false
      }
    ]
  },
  "NotCard": {
    "schema": "other"
  }
} as unknown as Record<string, unknown>;

const GOLD = {
  "ok": [
    {
      "name": "basic",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "M03",
            "points": 3,
            "t_s": 18.5,
            "note": "悬停漂移明显"
          }
        ]
      },
      "text": "{\n  \"schema\": \"scorecard/v1\",\n  \"scenario_id\": \"mission-manual-multirotor\",\n  \"seed\": \"640921000001\",\n  \"mission_id\": \"manual-patrol-v1\",\n  \"rubric_id\": \"manual-patrol-v1\",\n  \"mission_status\": \"completed\",\n  \"total_points\": 100,\n  \"pass_points\": 80,\n  \"deducted_points\": 8,\n  \"final_points\": 92,\n  \"verdict\": \"pass\",\n  \"fail_reasons\": [],\n  \"pending_manual\": 0,\n  \"phases\": [\n    {\n      \"id\": \"p1\",\n      \"title\": \"起飞至巡航高度\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 0,\n      \"ended_t_s\": 3.42,\n      \"duration_s\": 3.42,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p2\",\n      \"title\": \"人工接管·抵近侦察点并悬停确认\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 3.43,\n      \"ended_t_s\": 21.9,\n      \"duration_s\": 18.47,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p3\",\n      \"title\": \"交还续飞·停等指挥放行\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 21.91,\n      \"ended_t_s\": 36.4,\n      \"duration_s\": 14.49,\n      \"points_deducted\": 5\n    },\n    {\n      \"id\": \"p4\",\n      \"title\": \"返航\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 36.41,\n      \"ended_t_s\": 47.2,\n      \"duration_s\": 10.79,\n      \"points_deducted\": 0\n    }\n  ],\n  \"items\": [\n    {\n      \"rule_id\": \"M01\",\n      \"title\": \"交还后等待指挥放行耗时\",\n      \"critical\": false,\n      \"mode\": \"per_second\",\n      \"points_deducted\": 5,\n      \"occurrences\": 1\n    },\n    {\n      \"rule_id\": \"M02\",\n      \"title\": \"人工接管期间低于安全高度\",\n      \"critical\": false,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M04\",\n      \"title\": \"发生碰撞\",\n      \"critical\": true,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"critical\": false,\n      \"mode\": \"manual\",\n      \"points_deducted\": 3,\n      \"occurrences\": 1\n    }\n  ],\n  \"deductions\": [\n    {\n      \"seq\": 1,\n      \"rule_id\": \"M01\",\n      \"t_s\": 14.2,\n      \"phase\": \"p3\",\n      \"points\": 5,\n      \"mode\": \"per_second\",\n      \"t_start\": 8.7,\n      \"t_end\": 14.2,\n      \"evidence\": {\n        \"cmd\": \"ack\",\n        \"from\": \"commander\"\n      }\n    },\n    {\n      \"rule_id\": \"M03\",\n      \"t_s\": 18.5,\n      \"points\": 3,\n      \"mode\": \"manual\",\n      \"evidence\": {\n        \"seat\": \"examiner-1\",\n        \"note\": \"悬停漂移明显\"\n      },\n      \"seq\": 2\n    }\n  ],\n  \"manual\": [\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"points\": 5,\n      \"hint\": \"考官回放时观察悬停漂移与姿态抖动，酌情扣分\",\n      \"applied\": true\n    }\n  ]\n}\n"
    },
    {
      "name": "noT_noNote",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-2",
            "rule_id": "M03",
            "points": 5
          }
        ]
      },
      "text": "{\n  \"schema\": \"scorecard/v1\",\n  \"scenario_id\": \"mission-manual-multirotor\",\n  \"seed\": \"640921000001\",\n  \"mission_id\": \"manual-patrol-v1\",\n  \"rubric_id\": \"manual-patrol-v1\",\n  \"mission_status\": \"completed\",\n  \"total_points\": 100,\n  \"pass_points\": 80,\n  \"deducted_points\": 10,\n  \"final_points\": 90,\n  \"verdict\": \"pass\",\n  \"fail_reasons\": [],\n  \"pending_manual\": 0,\n  \"phases\": [\n    {\n      \"id\": \"p1\",\n      \"title\": \"起飞至巡航高度\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 0,\n      \"ended_t_s\": 3.42,\n      \"duration_s\": 3.42,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p2\",\n      \"title\": \"人工接管·抵近侦察点并悬停确认\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 3.43,\n      \"ended_t_s\": 21.9,\n      \"duration_s\": 18.47,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p3\",\n      \"title\": \"交还续飞·停等指挥放行\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 21.91,\n      \"ended_t_s\": 36.4,\n      \"duration_s\": 14.49,\n      \"points_deducted\": 5\n    },\n    {\n      \"id\": \"p4\",\n      \"title\": \"返航\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 36.41,\n      \"ended_t_s\": 47.2,\n      \"duration_s\": 10.79,\n      \"points_deducted\": 0\n    }\n  ],\n  \"items\": [\n    {\n      \"rule_id\": \"M01\",\n      \"title\": \"交还后等待指挥放行耗时\",\n      \"critical\": false,\n      \"mode\": \"per_second\",\n      \"points_deducted\": 5,\n      \"occurrences\": 1\n    },\n    {\n      \"rule_id\": \"M02\",\n      \"title\": \"人工接管期间低于安全高度\",\n      \"critical\": false,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M04\",\n      \"title\": \"发生碰撞\",\n      \"critical\": true,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"critical\": false,\n      \"mode\": \"manual\",\n      \"points_deducted\": 5,\n      \"occurrences\": 1\n    }\n  ],\n  \"deductions\": [\n    {\n      \"rule_id\": \"M03\",\n      \"t_s\": 0,\n      \"points\": 5,\n      \"mode\": \"manual\",\n      \"evidence\": {\n        \"seat\": \"examiner-2\"\n      },\n      \"seq\": 1\n    },\n    {\n      \"seq\": 2,\n      \"rule_id\": \"M01\",\n      \"t_s\": 14.2,\n      \"phase\": \"p3\",\n      \"points\": 5,\n      \"mode\": \"per_second\",\n      \"t_start\": 8.7,\n      \"t_end\": 14.2,\n      \"evidence\": {\n        \"cmd\": \"ack\",\n        \"from\": \"commander\"\n      }\n    }\n  ],\n  \"manual\": [\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"points\": 5,\n      \"hint\": \"考官回放时观察悬停漂移与姿态抖动，酌情扣分\",\n      \"applied\": true\n    }\n  ]\n}\n"
    },
    {
      "name": "zeroPoints",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "M03",
            "points": 0
          }
        ]
      },
      "text": "{\n  \"schema\": \"scorecard/v1\",\n  \"scenario_id\": \"mission-manual-multirotor\",\n  \"seed\": \"640921000001\",\n  \"mission_id\": \"manual-patrol-v1\",\n  \"rubric_id\": \"manual-patrol-v1\",\n  \"mission_status\": \"completed\",\n  \"total_points\": 100,\n  \"pass_points\": 80,\n  \"deducted_points\": 5,\n  \"final_points\": 95,\n  \"verdict\": \"pass\",\n  \"fail_reasons\": [],\n  \"pending_manual\": 0,\n  \"phases\": [\n    {\n      \"id\": \"p1\",\n      \"title\": \"起飞至巡航高度\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 0,\n      \"ended_t_s\": 3.42,\n      \"duration_s\": 3.42,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p2\",\n      \"title\": \"人工接管·抵近侦察点并悬停确认\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 3.43,\n      \"ended_t_s\": 21.9,\n      \"duration_s\": 18.47,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p3\",\n      \"title\": \"交还续飞·停等指挥放行\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 21.91,\n      \"ended_t_s\": 36.4,\n      \"duration_s\": 14.49,\n      \"points_deducted\": 5\n    },\n    {\n      \"id\": \"p4\",\n      \"title\": \"返航\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 36.41,\n      \"ended_t_s\": 47.2,\n      \"duration_s\": 10.79,\n      \"points_deducted\": 0\n    }\n  ],\n  \"items\": [\n    {\n      \"rule_id\": \"M01\",\n      \"title\": \"交还后等待指挥放行耗时\",\n      \"critical\": false,\n      \"mode\": \"per_second\",\n      \"points_deducted\": 5,\n      \"occurrences\": 1\n    },\n    {\n      \"rule_id\": \"M02\",\n      \"title\": \"人工接管期间低于安全高度\",\n      \"critical\": false,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M04\",\n      \"title\": \"发生碰撞\",\n      \"critical\": true,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"critical\": false,\n      \"mode\": \"manual\",\n      \"points_deducted\": 0,\n      \"occurrences\": 1\n    }\n  ],\n  \"deductions\": [\n    {\n      \"rule_id\": \"M03\",\n      \"t_s\": 0,\n      \"points\": 0,\n      \"mode\": \"manual\",\n      \"evidence\": {\n        \"seat\": \"examiner-1\"\n      },\n      \"seq\": 1\n    },\n    {\n      \"seq\": 2,\n      \"rule_id\": \"M01\",\n      \"t_s\": 14.2,\n      \"phase\": \"p3\",\n      \"points\": 5,\n      \"mode\": \"per_second\",\n      \"t_start\": 8.7,\n      \"t_end\": 14.2,\n      \"evidence\": {\n        \"cmd\": \"ack\",\n        \"from\": \"commander\"\n      }\n    }\n  ],\n  \"manual\": [\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"points\": 5,\n      \"hint\": \"考官回放时观察悬停漂移与姿态抖动，酌情扣分\",\n      \"applied\": true\n    }\n  ]\n}\n"
    },
    {
      "name": "extraKeysDropped",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "points": 2,
            "rule_id": "M03",
            "seat": "examiner-1",
            "comment": "多余键应被丢弃"
          }
        ]
      },
      "text": "{\n  \"schema\": \"scorecard/v1\",\n  \"scenario_id\": \"mission-manual-multirotor\",\n  \"seed\": \"640921000001\",\n  \"mission_id\": \"manual-patrol-v1\",\n  \"rubric_id\": \"manual-patrol-v1\",\n  \"mission_status\": \"completed\",\n  \"total_points\": 100,\n  \"pass_points\": 80,\n  \"deducted_points\": 7,\n  \"final_points\": 93,\n  \"verdict\": \"pass\",\n  \"fail_reasons\": [],\n  \"pending_manual\": 0,\n  \"phases\": [\n    {\n      \"id\": \"p1\",\n      \"title\": \"起飞至巡航高度\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 0,\n      \"ended_t_s\": 3.42,\n      \"duration_s\": 3.42,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p2\",\n      \"title\": \"人工接管·抵近侦察点并悬停确认\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 3.43,\n      \"ended_t_s\": 21.9,\n      \"duration_s\": 18.47,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p3\",\n      \"title\": \"交还续飞·停等指挥放行\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 21.91,\n      \"ended_t_s\": 36.4,\n      \"duration_s\": 14.49,\n      \"points_deducted\": 5\n    },\n    {\n      \"id\": \"p4\",\n      \"title\": \"返航\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 36.41,\n      \"ended_t_s\": 47.2,\n      \"duration_s\": 10.79,\n      \"points_deducted\": 0\n    }\n  ],\n  \"items\": [\n    {\n      \"rule_id\": \"M01\",\n      \"title\": \"交还后等待指挥放行耗时\",\n      \"critical\": false,\n      \"mode\": \"per_second\",\n      \"points_deducted\": 5,\n      \"occurrences\": 1\n    },\n    {\n      \"rule_id\": \"M02\",\n      \"title\": \"人工接管期间低于安全高度\",\n      \"critical\": false,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M04\",\n      \"title\": \"发生碰撞\",\n      \"critical\": true,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"critical\": false,\n      \"mode\": \"manual\",\n      \"points_deducted\": 2,\n      \"occurrences\": 1\n    }\n  ],\n  \"deductions\": [\n    {\n      \"rule_id\": \"M03\",\n      \"t_s\": 0,\n      \"points\": 2,\n      \"mode\": \"manual\",\n      \"evidence\": {\n        \"seat\": \"examiner-1\"\n      },\n      \"seq\": 1\n    },\n    {\n      \"seq\": 2,\n      \"rule_id\": \"M01\",\n      \"t_s\": 14.2,\n      \"phase\": \"p3\",\n      \"points\": 5,\n      \"mode\": \"per_second\",\n      \"t_start\": 8.7,\n      \"t_end\": 14.2,\n      \"evidence\": {\n        \"cmd\": \"ack\",\n        \"from\": \"commander\"\n      }\n    }\n  ],\n  \"manual\": [\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"points\": 5,\n      \"hint\": \"考官回放时观察悬停漂移与姿态抖动，酌情扣分\",\n      \"applied\": true\n    }\n  ]\n}\n"
    },
    {
      "name": "tieSameT_twoManual",
      "card": "B",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "R05",
            "points": 10,
            "t_s": 1.5,
            "note": "落点偏"
          },
          {
            "seat": "examiner-2",
            "rule_id": "R04",
            "points": 5,
            "t_s": 1.5
          }
        ]
      },
      "text": "{\n  \"schema\": \"scorecard/v1\",\n  \"scenario_id\": \"s\",\n  \"seed\": \"1\",\n  \"mission_id\": \"m\",\n  \"rubric_id\": \"r\",\n  \"mission_status\": \"completed\",\n  \"total_points\": 100,\n  \"pass_points\": 80,\n  \"deducted_points\": 25,\n  \"final_points\": 75,\n  \"verdict\": \"fail\",\n  \"fail_reasons\": [\n    \"score_below_pass:75<80\"\n  ],\n  \"pending_manual\": 0,\n  \"phases\": [\n    {\n      \"id\": \"p1\",\n      \"title\": \"一\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 0,\n      \"ended_t_s\": 2,\n      \"duration_s\": 2,\n      \"points_deducted\": 10\n    }\n  ],\n  \"items\": [\n    {\n      \"rule_id\": \"R01\",\n      \"title\": \"自动项\",\n      \"critical\": false,\n      \"mode\": \"once\",\n      \"points_deducted\": 10,\n      \"occurrences\": 1\n    },\n    {\n      \"rule_id\": \"R05\",\n      \"title\": \"投放落点\",\n      \"critical\": false,\n      \"mode\": \"manual\",\n      \"points_deducted\": 10,\n      \"occurrences\": 1\n    },\n    {\n      \"rule_id\": \"R04\",\n      \"title\": \"悬停稳定性\",\n      \"critical\": false,\n      \"mode\": \"manual\",\n      \"points_deducted\": 5,\n      \"occurrences\": 1\n    }\n  ],\n  \"deductions\": [\n    {\n      \"seq\": 1,\n      \"rule_id\": \"R01\",\n      \"t_s\": 1.5,\n      \"phase\": \"p1\",\n      \"points\": 10,\n      \"mode\": \"once\",\n      \"evidence\": {\n        \"state\": {\n          \"alt_m\": 20,\n          \"speed_mps\": 3\n        }\n      }\n    },\n    {\n      \"rule_id\": \"R05\",\n      \"t_s\": 1.5,\n      \"points\": 10,\n      \"mode\": \"manual\",\n      \"evidence\": {\n        \"seat\": \"examiner-1\",\n        \"note\": \"落点偏\"\n      },\n      \"seq\": 2\n    },\n    {\n      \"rule_id\": \"R04\",\n      \"t_s\": 1.5,\n      \"points\": 5,\n      \"mode\": \"manual\",\n      \"evidence\": {\n        \"seat\": \"examiner-2\"\n      },\n      \"seq\": 3\n    }\n  ],\n  \"manual\": [\n    {\n      \"rule_id\": \"R04\",\n      \"title\": \"悬停稳定性\",\n      \"points\": 5,\n      \"hint\": \"看回放\",\n      \"applied\": true\n    },\n    {\n      \"rule_id\": \"R05\",\n      \"title\": \"投放落点\",\n      \"points\": 10,\n      \"applied\": true\n    }\n  ]\n}\n"
    },
    {
      "name": "missionNotCompleted",
      "card": "Inc",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "M03",
            "points": 1.5
          }
        ]
      },
      "text": "{\n  \"schema\": \"scorecard/v1\",\n  \"scenario_id\": \"mission-manual-multirotor\",\n  \"seed\": \"640921000001\",\n  \"mission_id\": \"manual-patrol-v1\",\n  \"rubric_id\": \"manual-patrol-v1\",\n  \"mission_status\": \"incomplete\",\n  \"total_points\": 100,\n  \"pass_points\": 80,\n  \"deducted_points\": 6.5,\n  \"final_points\": 93.5,\n  \"verdict\": \"fail\",\n  \"fail_reasons\": [\n    \"mission_incomplete\"\n  ],\n  \"pending_manual\": 0,\n  \"phases\": [\n    {\n      \"id\": \"p1\",\n      \"title\": \"起飞至巡航高度\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 0,\n      \"ended_t_s\": 3.42,\n      \"duration_s\": 3.42,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p2\",\n      \"title\": \"人工接管·抵近侦察点并悬停确认\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 3.43,\n      \"ended_t_s\": 21.9,\n      \"duration_s\": 18.47,\n      \"points_deducted\": 0\n    },\n    {\n      \"id\": \"p3\",\n      \"title\": \"交还续飞·停等指挥放行\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 21.91,\n      \"ended_t_s\": 36.4,\n      \"duration_s\": 14.49,\n      \"points_deducted\": 5\n    },\n    {\n      \"id\": \"p4\",\n      \"title\": \"返航\",\n      \"status\": \"completed\",\n      \"entered_t_s\": 36.41,\n      \"ended_t_s\": 47.2,\n      \"duration_s\": 10.79,\n      \"points_deducted\": 0\n    }\n  ],\n  \"items\": [\n    {\n      \"rule_id\": \"M01\",\n      \"title\": \"交还后等待指挥放行耗时\",\n      \"critical\": false,\n      \"mode\": \"per_second\",\n      \"points_deducted\": 5,\n      \"occurrences\": 1\n    },\n    {\n      \"rule_id\": \"M02\",\n      \"title\": \"人工接管期间低于安全高度\",\n      \"critical\": false,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M04\",\n      \"title\": \"发生碰撞\",\n      \"critical\": true,\n      \"mode\": \"once\",\n      \"points_deducted\": 0,\n      \"occurrences\": 0\n    },\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"critical\": false,\n      \"mode\": \"manual\",\n      \"points_deducted\": 1.5,\n      \"occurrences\": 1\n    }\n  ],\n  \"deductions\": [\n    {\n      \"rule_id\": \"M03\",\n      \"t_s\": 0,\n      \"points\": 1.5,\n      \"mode\": \"manual\",\n      \"evidence\": {\n        \"seat\": \"examiner-1\"\n      },\n      \"seq\": 1\n    },\n    {\n      \"seq\": 2,\n      \"rule_id\": \"M01\",\n      \"t_s\": 14.2,\n      \"phase\": \"p3\",\n      \"points\": 5,\n      \"mode\": \"per_second\",\n      \"t_start\": 8.7,\n      \"t_end\": 14.2,\n      \"evidence\": {\n        \"cmd\": \"ack\",\n        \"from\": \"commander\"\n      }\n    }\n  ],\n  \"manual\": [\n    {\n      \"rule_id\": \"M03\",\n      \"title\": \"抵近侦察悬停稳定性（人工项）\",\n      \"points\": 5,\n      \"hint\": \"考官回放时观察悬停漂移与姿态抖动，酌情扣分\",\n      \"applied\": true\n    }\n  ]\n}\n"
    }
  ],
  "err": [
    {
      "name": "unknownRule",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "M99",
            "points": 1
          }
        ]
      },
      "error": "manual entries 校验未通过: rule_id=\"M99\" 不在评分卡的 manual[] 中"
    },
    {
      "name": "overMax",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "M03",
            "points": 5.5
          }
        ]
      },
      "error": "manual entries 校验未通过: rule_id=\"M03\" points=5.5 超过该项满分 5"
    },
    {
      "name": "dupInEntries",
      "card": "B",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "e",
            "rule_id": "R04",
            "points": 1
          },
          {
            "seat": "e",
            "rule_id": "R04",
            "points": 1
          }
        ]
      },
      "error": "manual entries 校验未通过: rule_id=\"R04\" 重复录入（每项只能录入一次）"
    },
    {
      "name": "alreadyApplied",
      "card": "Applied",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "M03",
            "points": 1
          }
        ]
      },
      "error": "manual entries 校验未通过: rule_id=\"M03\" 重复录入（每项只能录入一次）"
    },
    {
      "name": "alreadyMerged",
      "card": "Merged",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "examiner-1",
            "rule_id": "M03",
            "points": 1
          }
        ]
      },
      "error": "manual entries 校验未通过: rule_id=\"M03\" 在 deductions[] 中已有 manual 记录（评分卡已被合并过）"
    },
    {
      "name": "badSchema",
      "card": "A",
      "file": {
        "schema": "x",
        "entries": []
      },
      "error": "manual entries 校验未通过: schema 应为 \"manual-entries/v1\"，实际为 \"x\""
    },
    {
      "name": "pointsString",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "e",
            "rule_id": "M03",
            "points": "3"
          }
        ]
      },
      "error": "manual entries 校验未通过: entries[0].points 应为 >= 0 的 number"
    },
    {
      "name": "pointsNaN",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "e",
            "rule_id": "M03",
            "points": null
          }
        ]
      },
      "error": "manual entries 校验未通过: entries[0].points 应为 >= 0 的 number"
    },
    {
      "name": "pointsNegative",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "e",
            "rule_id": "M03",
            "points": -1
          }
        ]
      },
      "error": "manual entries 校验未通过: entries[0].points 应为 >= 0 的 number"
    },
    {
      "name": "tNegative",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "e",
            "rule_id": "M03",
            "points": 1,
            "t_s": -2
          }
        ]
      },
      "error": "manual entries 校验未通过: entries[0].t_s 应为 >= 0 的 number"
    },
    {
      "name": "emptySeat",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "",
            "rule_id": "M03",
            "points": 1
          }
        ]
      },
      "error": "manual entries 校验未通过: entries[0].seat 应为非空 string"
    },
    {
      "name": "noteNumber",
      "card": "A",
      "file": {
        "schema": "manual-entries/v1",
        "entries": [
          {
            "seat": "e",
            "rule_id": "M03",
            "points": 1,
            "note": 3
          }
        ]
      },
      "error": "manual entries 校验未通过: entries[0].note 应为 string"
    },
    {
      "name": "notCard",
      "card": "NotCard",
      "file": {
        "schema": "manual-entries/v1",
        "entries": []
      },
      "error": "manual entries 校验未通过: 评分卡应为 scorecard/v1 object"
    }
  ],
  "validate": {
    "input": {
      "schema": "manual-entries/v1",
      "entries": [
        {
          "rule_id": "M03",
          "points": 3.5,
          "seat": "examiner-1",
          "note": "略漂",
          "t_s": 1.25,
          "extra": 1
        }
      ]
    },
    "normalized": [
      {
        "seat": "examiner-1",
        "rule_id": "M03",
        "points": 3.5,
        "t_s": 1.25,
        "note": "略漂"
      }
    ],
    "inputUnchanged": true
  }
} as unknown as GoldVectorSet;


describe('149 考官席页 · 人工项合并与平台仓原实现逐字节一致（金标）', () => {
  it('【前置条件】金标向量自洽：成功用例的文本往返后与紧凑序列化相同、非空且含人工记录', () => {
    expect(GOLD.ok.length).toBeGreaterThanOrEqual(6);
    expect(GOLD.err.length).toBeGreaterThanOrEqual(13);
    for (const v of GOLD.ok) {
      const parsed = JSON.parse(v.text);
      expect(v.text.endsWith('\n')).toBe(true);
      expect(v.text.startsWith('{\n  "schema": "scorecard/v1"')).toBe(true);
      expect(JSON.stringify(parsed, null, 2) + '\n').toBe(v.text);
      expect(parsed.deductions.some((d: any) => d.mode === 'manual')).toBe(true);
    }
  });

  for (const v of GOLD.ok as GoldOk[]) {
    it(`【不变量·金标】applyManual(${v.name})：合并产物与平台仓原实现逐字节相同；不改入参；seq 连续且按 t_s 升序`, () => {
      const card = clone(GOLD_CARDS[v.card]);
      const file = clone(v.file);
      const before = JSON.stringify([card, file]);
      const out = X.applyManual(card, file);
      // 逐字节：对象等价 + 键序等价 + 文本等价
      expect(JSON.stringify(out, null, 2) + '\n').toBe(v.text);
      expect(out).toEqual(JSON.parse(v.text));
      expect(Object.keys(out)).toEqual(Object.keys(JSON.parse(v.text)));
      expect(JSON.stringify(out)).toBe(JSON.stringify(JSON.parse(v.text)));
      // 不修改入参
      expect(JSON.stringify([card, file])).toBe(before);
      // 结构不变量
      expect(out.schema).toBe('scorecard/v1');
      expect(out.deductions.map((d: any) => d.seq)).toEqual(out.deductions.map((_: any, i: number) => i + 1));
      for (let i = 1; i < out.deductions.length; i++) expect(out.deductions[i].t_s).toBeGreaterThanOrEqual(out.deductions[i - 1].t_s);
      for (const d of out.deductions.filter((x: any) => x.mode === 'manual')) {
        expect(Object.keys(d)).toEqual(['rule_id', 't_s', 'points', 'mode', 'evidence', 'seq']);
        expect(Object.keys(d.evidence)[0]).toBe('seat');
      }
      // 总分账平：已扣 = deductions 之和；终得分 = max(0, 满分 − 已扣)；待人工 = 未录入的人工项数
      const sum = out.deductions.reduce((a: number, d: any) => Math.round((a + d.points) * 100) / 100, 0);
      expect(out.deducted_points).toBe(sum);
      expect(out.final_points).toBe(Math.round(Math.max(0, out.total_points - sum) * 100) / 100);
      expect(out.pending_manual).toBe(out.manual.filter((m: any) => m.applied !== true).length);
      // 人工记录只增不改：原自动记录原样保留（字段与顺序）
      const auto0 = (GOLD_CARDS[v.card] as any).deductions ?? [];
      const autoOut = out.deductions.filter((d: any) => d.mode !== 'manual');
      expect(autoOut.map((d: any) => ({ ...d, seq: 0 }))).toEqual(auto0.map((d: any) => ({ ...d, seq: 0 })));
    });
  }

  it('【后置条件】业务含义逐项对上：basic / noT_noNote / zeroPoints / extraKeysDropped / tieSameT_twoManual / missionNotCompleted', () => {
    const run = (name: string): any => X.applyManual(clone(GOLD_CARDS[(GOLD.ok as GoldOk[]).find((x) => x.name === name)!.card]), clone((GOLD.ok as GoldOk[]).find((x) => x.name === name)!.file));
    // basic：自动 M01(14.2s, 5 分) + 人工 M03(18.5s, 3 分) → 扣 8、92 分、pass、待人工清零
    const a = run('basic');
    expect(a.deducted_points).toBe(8);
    expect(a.final_points).toBe(92);
    expect(a.verdict).toBe('pass');
    expect(a.fail_reasons).toEqual([]);
    expect(a.pending_manual).toBe(0);
    expect(a.deductions.map((d: any) => [d.seq, d.rule_id, d.t_s, d.mode])).toEqual([[1, 'M01', 14.2, 'per_second'], [2, 'M03', 18.5, 'manual']]);
    expect(a.deductions[1].points).toBe(3);
    expect(a.deductions[1].evidence).toEqual({ seat: 'examiner-1', note: '悬停漂移明显' });
    expect(a.items.at(-1)).toEqual({ rule_id: 'M03', title: '抵近侦察悬停稳定性（人工项）', critical: false, mode: 'manual', points_deducted: 3, occurrences: 1 });
    expect(a.manual.map((m: any) => [m.rule_id, m.applied])).toEqual([['M03', true]]);
    expect(a.items.slice(0, -1)).toEqual((GOLD_CARDS.A as any).items);
    expect(a.phases).toEqual((GOLD_CARDS.A as any).phases);
    // noT_noNote：没给 t_s / note → 人工记录 t_s = 0（排在最前），evidence 只有 seat
    const b = run('noT_noNote');
    expect(b.deductions[0]).toEqual({ rule_id: 'M03', t_s: 0, points: 5, mode: 'manual', evidence: { seat: 'examiner-2' }, seq: 1 });
    expect(b.deductions.map((d: any) => d.rule_id)).toEqual(['M03', 'M01']);
    expect(b.final_points).toBe(90);
    // zeroPoints：0 分 = 不扣但记为已录入
    const c = run('zeroPoints');
    expect(c.items.at(-1)).toMatchObject({ rule_id: 'M03', points_deducted: 0, occurrences: 1 });
    expect(c.manual[0].applied).toBe(true);
    expect(c.final_points).toBe(95);
    expect(c.pending_manual).toBe(0);
    // extraKeysDropped：录入条目的多余键不进产物；没给 t_s → 0，排在自动记录（14.2s）之前
    const d = run('extraKeysDropped');
    expect(d.deductions.map((x: any) => [x.seq, x.rule_id, x.t_s])).toEqual([[1, 'M03', 0], [2, 'M01', 14.2]]);
    expect(d.deductions[0].evidence).toEqual({ seat: 'examiner-1' });
    expect(d.items.at(-1).points_deducted).toBe(2);
    // tieSameT_twoManual：两条人工项与自动记录同刻 1.5s —— 自动在前、人工按录入顺序；扣 25 → 75 < 80 → fail
    const e = run('tieSameT_twoManual');
    expect(e.deductions.map((x: any) => [x.seq, x.rule_id, x.mode, x.t_s])).toEqual([[1, 'R01', 'once', 1.5], [2, 'R05', 'manual', 1.5], [3, 'R04', 'manual', 1.5]]);
    expect(e.deducted_points).toBe(25);
    expect(e.final_points).toBe(75);
    expect(e.verdict).toBe('fail');
    expect(e.fail_reasons).toEqual(['score_below_pass:75<80']);
    expect(e.pending_manual).toBe(0);
    expect(e.manual.map((m: any) => m.applied)).toEqual([true, true]);
    expect(e.items.map((x: any) => x.rule_id)).toEqual(['R01', 'R05', 'R04']);   // 人工项按录入顺序追加
    // missionNotCompleted：任务未完成 → 结论 fail、fail_reasons 带 mission_<status>
    const f = run('missionNotCompleted');
    expect(f.final_points).toBe(93.5);
    expect(f.verdict).toBe('fail');
    expect(f.fail_reasons).toEqual(['mission_incomplete']);
  });

  it('【前置条件·金标】拒绝路径的报错文案与平台仓原实现逐字相同（13 条）', () => {
    expect(GOLD.err.length).toBe(13);
    for (const v of GOLD.err as GoldErr[]) {
      const card = clone(GOLD_CARDS[v.card]);
      const file = clone(v.file);
      const before = JSON.stringify([card, file]);
      expect(thrown(() => X.applyManual(card, file)), v.name).toBe(v.error);
      expect(JSON.stringify([card, file]), `${v.name} 出错时不得改入参`).toBe(before);
    }
    // 同样的输入交给平台仓语义的等价描述：每条都以「manual entries 校验未通过: 」开头
    for (const v of GOLD.err as GoldErr[]) expect(v.error.startsWith('manual entries 校验未通过: ')).toBe(true);
  });

  it('【状态·金标】validateManualEntries：规范化（丢多余键、键序固定、可选键缺省不带）、不改入参、报错文案', () => {
    const g = GOLD.validate;
    const input = clone(g.input);
    const before = JSON.stringify(input);
    const out = X.validateManualEntries(input);
    expect(out).toEqual(g.normalized);
    expect(out).toEqual([{ seat: 'examiner-1', rule_id: 'M03', points: 3.5, t_s: 1.25, note: '略漂' }]);
    expect(Object.keys(out[0])).toEqual(['seat', 'rule_id', 'points', 't_s', 'note']);
    expect(JSON.stringify(input)).toBe(before);   // 平台原实现同样不改入参（金标 inputUnchanged）
    expect(g.inputUnchanged).toBe(true);
    expect(out).not.toBe(input.entries);          // 返回的是新数组 / 新对象
    expect(out[0]).not.toBe(input.entries[0]);
    // 可选键缺省不带；0 分合法
    expect(X.validateManualEntries({ schema: 'manual-entries/v1', entries: [{ seat: 'e', rule_id: 'R', points: 0 }] })).toEqual([{ seat: 'e', rule_id: 'R', points: 0 }]);
    expect(X.validateManualEntries({ schema: 'manual-entries/v1', entries: [] })).toEqual([]);
    expect(X.MANUAL_ENTRIES_SCHEMA).toBe('manual-entries/v1');
  });

  it('【后置条件】manualEntriesText：manual-entries/v1 文件文本（2 空格缩进 + 末尾换行），录入先过校验', () => {
    const text = X.manualEntriesText({ schema: 'manual-entries/v1', entries: [{ rule_id: 'M03', points: 3.5, seat: 'examiner-1', extra: 1 }] });
    expect(text).toBe(JSON.stringify({ schema: 'manual-entries/v1', entries: [{ seat: 'examiner-1', rule_id: 'M03', points: 3.5 }] }, null, 2) + '\n');
    expect(text.endsWith('\n')).toBe(true);
    expect(JSON.parse(text).schema).toBe('manual-entries/v1');
    expect(Object.keys(JSON.parse(text))).toEqual(['schema', 'entries']);
    expect(thrown(() => X.manualEntriesText({ schema: 'x', entries: [] }))).toBe('manual entries 校验未通过: schema 应为 "manual-entries/v1"，实际为 "x"');
    expect(thrown(() => X.manualEntriesText({ schema: 'manual-entries/v1', entries: [{ seat: 'e', rule_id: 'R', points: -1 }] }))).toBe('manual entries 校验未通过: entries[0].points 应为 >= 0 的 number');
    // 导出的录入文件再喂回合并：同一套校验，原样可用
    const card = clone(GOLD_CARDS.A);
    const file = JSON.parse(text);
    expect(X.applyManual(card, file).final_points).toBe(91.5);
  });

  it('【不变量】合并幂等：同一（评分卡, 录入）重复合并结果不变；合并产物再当原卡合并会被拒（评分卡已被合并过）', () => {
    const v = (GOLD.ok as GoldOk[]).find((x) => x.name === 'basic')!;
    const first = X.applyManual(clone(GOLD_CARDS[v.card]), clone(v.file));
    const second = X.applyManual(clone(GOLD_CARDS[v.card]), clone(v.file));
    expect(JSON.stringify(second)).toBe(JSON.stringify(first));
    expect(thrown(() => X.applyManual(first, clone(v.file)))).toBe('manual entries 校验未通过: rule_id="M03" 重复录入（每项只能录入一次）');
    expect(thrown(() => X.applyManual({ schema: 'other' }, { schema: 'manual-entries/v1', entries: [] }))).toBe('manual entries 校验未通过: 评分卡应为 scorecard/v1 object');
  });
});

describe('149 考官席页 · 读 episode 与任务视图模型（examiner-debrief.js）', () => {
  const card = (): any => clone(GOLD_CARDS.A);
  const manifest = (): any => ({
    type: 'manifest', scenario_id: 'mission-manual-multirotor', seed: '7', end_reason: 'mission_done', mission_status: 'completed',
    params: { frame_hz: 100 }, scorecard: { schema: 'scorecard/v1', total_points: 100, final_points: 95, verdict: 'pass', pending_manual: 1, phases: [], items: [], deductions: [], manual: [] },
  });
  const row = (t: number, step: number, events: any) => JSON.stringify({ sim_t_s: t, step, seq: 0, pos_enu: [1, 2, 20], events });

  it('【状态】kernel jsonl（操作席导出 / cli run --out）：逐帧行 + 末行 manifest；评分卡从 manifest.scorecard 取', () => {
    const text = [
      row(0, 0, [{ t: 0, type: 'phase_entered', payload: { phase: 'p1' } }]),
      row(0.05, 5, null),
      row(0.1, 10, [null, 'x', { payload: { no: 'type' } }, 3]),
      JSON.stringify(manifest()),
    ].join('\n') + '\n';
    const ep = X.parseEpisodeText(text);
    expect(ep.format).toBe('kernel-jsonl');
    expect(ep.frames).toHaveLength(3);
    expect(ep.frames.map((f: any) => f.t)).toEqual([0, 0.05, 0.1]);
    expect(ep.frames[0].events).toEqual([{ t: 0, type: 'phase_entered', payload: { phase: 'p1' } }]);
    expect(ep.frames[1].events).toEqual([]);          // events: null → 空数组
    expect(ep.frames[2].events).toEqual([]);          // 非对象 / 没有 type 的事件被滤掉
    expect(ep.frames[2].raw.step).toBe(10);
    expect(ep.scorecard).toEqual(manifest().scorecard);
    expect(ep.scenarioId).toBe('mission-manual-multirotor');
    expect(ep.endReason).toBe('mission_done');
    expect(ep.frameHz).toBe(100);
    expect(ep.manifest.type).toBe('manifest');
    expect(ep.mission).toBeNull();
    expect(ep.episodeId).toBeNull();
    // 没有 manifest（录制未结束的残集）：manifest / scorecard 为 null —— 页面据此给「无评分卡」提示
    const ep2 = X.parseEpisodeText([row(0, 0, []), row(0.05, 1, [])].join('\n'));
    expect(ep2.format).toBe('kernel-jsonl');
    expect(ep2.frames).toHaveLength(2);
    expect(ep2.manifest).toBeNull();
    expect(ep2.scorecard).toBeNull();
    // CRLF 也认
    expect(X.parseEpisodeText(text.replace(/\n/g, '\r\n')).frames).toHaveLength(3);
  });

  it('【状态】FrameRecord episode JSON（91 页同款）：整份 JSON；评分卡在顶层、mission 取自 scenario 快照', () => {
    const obj = {
      episode_id: 'ep-1', scenario_id: 's', seed: 3,
      scenario: { scenario_id: 's-snap', mission: { mission_id: 'm', phases: [{ id: 'p1', title: '一' }] } },
      frame_rate_hz: 10,
      frames: [
        { frame_id: 1, step_index: 0, sim_time_s: 0, events: [{ type: 'phase_entered', t: 0, payload: { phase: 'p1' } }] },
        { frame_id: 2, step_index: 1, action: { pos_ecef: [1, 2, 3] }, events: [] },
      ],
      scorecard: { schema: 'scorecard/v1', final_points: 90, phases: [{ id: 'p1', title: '一', status: 'completed', entered_t_s: 0, ended_t_s: 0.1, points_deducted: 10 }], items: [], deductions: [], manual: [] },
    };
    const ep = X.parseEpisodeText(JSON.stringify(obj));
    expect(ep.format).toBe('frame-record-json');
    expect(ep.scenarioId).toBe('s');
    expect(ep.episodeId).toBe('ep-1');
    expect(ep.frameHz).toBe(10);
    expect(ep.frames).toHaveLength(2);
    expect(ep.frames[1].t).toBe(0);                    // 没有 sim_time_s → 0
    expect(ep.frames[1].raw.action.pos_ecef).toEqual([1, 2, 3]);
    expect(ep.scorecard).toEqual(obj.scorecard);
    expect(ep.mission).toEqual(obj.scenario.mission);
    // 顶层 mission 优先于 scenario 快照里的
    const obj2 = { ...obj, mission: { mission_id: 'top', phases: [] } };
    expect(X.parseEpisodeText(JSON.stringify(obj2)).mission.mission_id).toBe('top');
    // 不是 scorecard/v1 的顶层对象不当评分卡
    const obj3 = { ...obj, scorecard: { schema: 'other' } };
    expect(X.parseEpisodeText(JSON.stringify(obj3)).scorecard).toBeNull();
  });

  it('【前置条件】坏输入明确报错（不给空模型冒充载入成功）', () => {
    expect(thrown(() => X.parseEpisodeText(''))).toBe('episode 文本为空');
    expect(thrown(() => X.parseEpisodeText('   \n '))).toBe('episode 文本为空');
    expect(thrown(() => X.parseEpisodeText(JSON.stringify({ ...manifest(), frames: 3 })))).toBe('episode 数据无效：只有 manifest，没有帧');
    expect(thrown(() => X.parseEpisodeText(row(0, 0, [])))).toBe('episode 数据无效：需要逐帧 jsonl（末行 manifest），至少 2 行');
    expect(thrown(() => X.parseEpisodeText([row(0, 0, []), '{bad json'].join('\n')))).toMatch(/^episode 第 2 行 JSON 解析失败: /);
    expect(thrown(() => X.parseEpisodeText(JSON.stringify({ frames: [] })))).toBe('episode 数据无效：frames 为空');
    expect(thrown(() => X.parseEpisodeText(JSON.stringify({ episode: 'no frames key' })))).toBe('episode 数据无效：需要逐帧 jsonl（末行 manifest），至少 2 行');
    expect(thrown(() => X.parseEpisodeText(null as any))).toBe('episode 文本为空');
  });

  it('【后置条件】buildMissionModel · 有评分卡：阶段 / 扣分 / 规则项 / 人工项以评分卡为准（91 页同口径）', () => {
    const c = card();
    const frames = [
      { t: 0, events: [{ type: 'phase_entered', t: 0, payload: { phase: 'p1' } }, { type: 'ext_cmd', t: 0, payload: { kind: 'takeover' } }] },
      { t: 9, events: [{ type: 'gate_held', t: 9, payload: { phase: 'p3', waypoint: 3 } }] },
      { t: 14.2, events: [{ type: 'gate_opened', t: 14.2, payload: { phase: 'p3', waited_s: 5.2 } }, { type: 'rule_deducted', t: 14.2, payload: { rule: 'M01', mode: 'per_second', points: 5 } }] },
    ];
    const m = X.buildMissionModel({ format: 'kernel-jsonl', frames, scorecard: c, mission: null, manifest: null });
    expect(m.card).toBe(c);
    expect(m.phases).toEqual(c.phases.map((p: any) => ({ id: p.id, title: p.title, status: p.status, enterT: p.entered_t_s, endT: p.ended_t_s, points: p.points_deducted })));
    expect(m.deductions).toEqual([{ key: 's0', t: 14.2, tStart: 8.7, tEnd: 14.2, rule: 'M01', title: '交还后等待指挥放行耗时', mode: 'per_second', points: 5, phase: 'p3', critical: false, evidence: { cmd: 'ack', from: 'commander' } }]);
    expect(m.items).toBe(c.items);
    expect(m.manual).toBe(c.manual);
    expect(m.gates).toEqual([{ phase: 'p3', waypoint: 3, heldT: 9, openedT: 14.2, waited: 5.2, timedOut: false }]);
    expect(m.failedPhase).toBeNull();
    expect(m.lastT).toBe(14.2);
    // 致命项标记跟随 items.critical
    const c2 = card();
    c2.deductions.push({ seq: 2, rule_id: 'M04', t_s: 16, points: 100, mode: 'once', evidence: {} });
    expect(X.buildMissionModel({ frames, scorecard: c2, mission: null, manifest: null }).deductions[1]).toMatchObject({ rule: 'M04', critical: true, title: '发生碰撞' });
    // 阶段超时且任务失败 → 记 failed（而不是 timed_out）
    const c3 = card();
    c3.phases[1].status = 'timed_out';
    const m3 = X.buildMissionModel({ frames: [{ t: 9, events: [{ type: 'mission_failed', t: 9, payload: { phase: 'p2', reason: 'timeout' } }] }], scorecard: c3, mission: null, manifest: null });
    expect(m3.phases[1].status).toBe('failed');
    expect(m3.failedPhase).toBe('p2');
  });

  it('【后置条件】buildMissionModel · 无评分卡：用 mission 快照 + 帧内裁决事件推导（待评分视图），扣分按规则汇总', () => {
    const mission = { mission_id: 'm', phases: [{ id: 'p1', title: '起飞' }, { id: 'p2', title: '抵近' }, { id: 'p3', title: '放行' }] };
    const E = (type: string, payload: any, t: number) => ({ type, payload, t });
    const frames = [
      { t: 0, events: [E('phase_entered', { phase: 'p1' }, 0)] },
      { t: 3, events: [E('phase_completed', { phase: 'p1', duration_s: 3 }, 3), E('phase_entered', { phase: 'p2' }, 3)] },
      { t: 5, events: [E('rule_deducted', { rule: 'M02', mode: 'once', points: 4 }, 5)] },
      { t: 6, events: [E('rule_deducted', { rule: 'M02', mode: 'once', points: 4 }, 6)] },
      { t: 9, events: [E('phase_completed', { phase: 'p2', duration_s: 6 }, 9), E('phase_entered', { phase: 'p3' }, 9)] },
      { t: 10, events: [E('gate_held', { phase: 'p3', waypoint: 3 }, 10)] },
      { t: 13.21, events: [E('gate_opened', { phase: 'p3', waited_s: 3.21 }, 13.21), E('rule_deducted', { rule: 'M01', mode: 'per_second', points: 5, t_start: 10, t_end: 13 }, 13.21)] },
      { t: 20, events: [E('phase_entered', { phase: 'px' }, 20), E('mission_failed', { phase: 'px', reason: 'collision' }, 20)] },
      { t: 21, events: [{ type: 'ext_cmd', t: 21, payload: { kind: 'ack' } }] },   // 非裁决事件不进模型
    ];
    const m = X.buildMissionModel({ format: 'kernel-jsonl', frames, scorecard: null, mission, manifest: null });
    expect(m.card).toBeNull();
    expect(m.phases).toEqual([
      { id: 'p1', title: '起飞', status: 'completed', enterT: 0, endT: 3, points: null },
      { id: 'p2', title: '抵近', status: 'completed', enterT: 3, endT: 9, points: null },
      { id: 'p3', title: '放行', status: 'aborted', enterT: 9, endT: 21, points: null },     // 录完仍在进行 → 中止
      { id: 'px', title: null, status: 'failed', enterT: 20, endT: 21, points: null },       // 快照外的阶段也列出；任务失败 → failed
    ]);
    expect(m.failedPhase).toBe('px');
    expect(m.deductions).toEqual([
      { key: 'e0', t: 5, eventT: 5, tStart: undefined, tEnd: undefined, rule: 'M02', title: '', mode: 'once', points: 4, phase: null, critical: false },
      { key: 'e1', t: 6, eventT: 6, tStart: undefined, tEnd: undefined, rule: 'M02', title: '', mode: 'once', points: 4, phase: null, critical: false },
      { key: 'e2', t: 10, eventT: 13.21, tStart: 10, tEnd: 13, rule: 'M01', title: '', mode: 'per_second', points: 5, phase: null, critical: false },
    ]);
    expect(m.items).toEqual([
      { rule_id: 'M02', title: '', mode: 'once', critical: false, occurrences: 2, points_deducted: 8 },
      { rule_id: 'M01', title: '', mode: 'per_second', critical: false, occurrences: 1, points_deducted: 5 },
    ]);
    expect(m.manual).toEqual([]);
    expect(m.gates).toEqual([{ phase: 'p3', waypoint: 3, heldT: 10, openedT: 13.21, waited: 3.21, timedOut: false }]);
    expect(m.events).toHaveLength(12);
    // 声明了但没进入的阶段 → 未进入；超时未完成 → 超时
    const m2 = X.buildMissionModel({ format: 'kernel-jsonl', frames: [{ t: 0, events: [E('phase_entered', { phase: 'p1' }, 0)] }, { t: 5, events: [E('phase_timed_out', { phase: 'p1', elapsed_s: 5, timeout_s: 5 }, 5)] }], scorecard: null, mission, manifest: null });
    expect(m2.phases.map((p: any) => [p.id, p.status, p.endT])).toEqual([['p1', 'timed_out', 5], ['p2', 'not_reached', null], ['p3', 'not_reached', null]]);
    // 门控超时
    const m3 = X.buildMissionModel({ format: 'kernel-jsonl', frames: [
      { t: 1, events: [E('phase_entered', { phase: 'p3' }, 1), E('gate_held', { phase: 'p3', waypoint: 3 }, 1)] },
      { t: 31, events: [E('gate_timed_out', { phase: 'p3', waited_s: 30 }, 31)] },
    ], scorecard: null, mission, manifest: null });
    expect(m3.gates).toEqual([{ phase: 'p3', waypoint: 3, heldT: 1, openedT: 31, waited: 30, timedOut: true }]);
    // 确定性：同输入同输出
    expect(JSON.stringify(X.buildMissionModel({ format: 'kernel-jsonl', frames, scorecard: null, mission, manifest: null }))).toBe(JSON.stringify(m));
  });

  it('【不变量】buildMissionModel · 只有事件 / 什么都没有：有裁决事件就能出阶段条；全空返回 null（页面显示空态）', () => {
    const E = (type: string, payload: any, t: number) => ({ type, payload, t });
    const only = X.buildMissionModel({ format: 'kernel-jsonl', frames: [
      { t: 0, events: [E('phase_entered', { phase: 'p1' }, 0)] },
      { t: 2, events: [E('phase_completed', { phase: 'p1', duration_s: 2 }, 2)] },
    ], scorecard: null, mission: null, manifest: null });
    expect(only.phases).toEqual([{ id: 'p1', title: null, status: 'completed', enterT: 0, endT: 2, points: null }]);
    expect(only.items).toEqual([]);
    expect(only.deductions).toEqual([]);
    expect(X.buildMissionModel({ format: 'kernel-jsonl', frames: [{ t: 0, events: [] }, { t: 1, events: [] }], scorecard: null, mission: null, manifest: null })).toBeNull();
    expect(X.buildMissionModel({ format: 'kernel-jsonl', frames: [{ t: 0, events: [{ type: 'ext_cmd', t: 0, payload: {} }] }], scorecard: null, mission: null, manifest: null })).toBeNull();
    // 只有 mission 快照没有事件：阶段全部未进入
    const ms = X.buildMissionModel({ frames: [{ t: 0, events: [] }], scorecard: null, mission: { mission_id: 'm', phases: [{ id: 'p1', title: '一' }] }, manifest: null });
    expect(ms.phases).toEqual([{ id: 'p1', title: '一', status: 'not_reached', enterT: null, endT: null, points: null }]);
  });

  it('【状态】中文标签与扣分原文（与 91 页同口径）', () => {
    expect(X.PHASE_LABEL).toEqual({ completed: '完成', timed_out: '超时', failed: '失败', aborted: '中止', active: '进行中', not_reached: '未进入', pending: '未进入' });
    expect(X.MODE_LABEL).toEqual({ once: '首次即扣', per_occurrence: '按次', per_second: '按秒', manual: '人工' });
    expect([...X.JUDGE_EVENT_TYPES]).toEqual(['phase_entered', 'phase_completed', 'phase_timed_out', 'mission_failed', 'gate_held', 'gate_opened', 'gate_timed_out', 'rule_deducted']);
    expect(Object.isFrozen(X.JUDGE_EVENT_TYPES)).toBe(true);
    expect(X.deductionText({ rule: 'M01', title: '交还后等待指挥放行耗时', mode: 'per_second', points: 5, t: 14.2, tStart: 8.7, tEnd: 14.2, phase: 'p3', critical: false })).toBe('M01 交还后等待指挥放行耗时 · 按秒 5 分（8.7s–14.2s，阶段 p3）');
    expect(X.deductionText({ rule: 'M04', title: '发生碰撞', mode: 'once', points: 100, t: 16, tStart: undefined, tEnd: undefined, phase: null, critical: true })).toBe('M04 发生碰撞 · 首次即扣 100 分（16s，致命项）');
    expect(X.deductionText({ rule: 'M03', title: '', mode: 'manual', points: 3, t: 0, tStart: undefined, tEnd: undefined, phase: null, critical: false })).toBe('M03 · 人工 3 分（0s）');
    expect(X.deductionText({ rule: 'M02', title: '', mode: 'once', points: 4, t: 4.567, tStart: 1, tEnd: 2, phase: null, critical: false })).toBe('M02 · 首次即扣 4 分（4.57s）');
  });
});

describe('149 考官席页 · 与 148 操作席对接（导出本集 → 载入）', () => {
  it('【后置条件】操作席 CockpitSession.exportEpisodeText() 的文本被考官席原样读入：帧数 / 评分卡 / 阶段条 / 扣分 / 人工项都对得上', async () => {
    const manifest = {
      type: 'manifest', scenario_id: 'mission-manual-multirotor', seed: '7', end_reason: 'mission_done', mission_status: 'completed',
      scorecard: clone(GOLD_CARDS.A),
    };
    const frame = (t: number, step: number, events: any[], phase: string) => ({ sim_t_s: t, step, seq: 0, pos_enu: [0, 0, 20], quat: [1, 0, 0, 0], vel_e: [0, 0, 0], events, phase });
    const steps: any[][] = [
      [frame(0.05, 1, [{ t: 0.05, type: 'ext_cmd', payload: { seat: 'pilot', role: 'pilot', kind: 'takeover', payload: {} } }, { t: 0.05, type: 'control_authority', payload: { seat: 'pilot', mode: 'manual' } }], 'p2')],
      [frame(3.42, 2, [{ t: 3.42, type: 'phase_completed', payload: { phase: 'p2', duration_s: 3.37 } }, { t: 3.42, type: 'phase_entered', payload: { phase: 'p3' } }], 'p3')],
      [frame(8.7, 3, [{ t: 8.7, type: 'rule_deducted', payload: { rule: 'M01', mode: 'per_second', points: 5, t_start: 8.7, t_end: 14.2 } }], 'p3')],
    ];
    const calls: any[] = [];
    const fetchImpl = async (url: string, init: any) => {
      const body = JSON.parse(init.body);
      calls.push(String(url).replace(/^.*\/session\/[^/]+\//, ''));
      const ok = (data: any) => ({ ok: true, status: 200, json: async () => data });
      if (String(url).endsWith('/session/create')) return ok({ session_id: 'S1', substeps: 1, dt_ctrl_s: 0.05, seed: '7', authority: { mode: 'auto', seat: null, awaiting_resume: false }, frame: frame(0, 0, [{ t: 0, type: 'phase_entered', payload: { phase: 'p1' } }], 'p1') });
      if (String(url).endsWith('/cmd')) return ok({ applied: true, seq: 1, sim_step: 0, sim_t_s: 0, authority: { mode: 'manual', seat: 'pilot', awaiting_resume: false } });
      const n = Number(body.seq);
      return ok({ seq: n, frames_sub: steps[n], done: n === steps.length - 1, end_reason: n === steps.length - 1 ? 'mission_done' : null, ...(n === steps.length - 1 ? { manifest } : {}) });
    };
    const session = new C.CockpitSession({ fetchImpl, simUrl: 'http://sim.test', scenarioPath: 'D:/x/s.json' });
    await session.create();
    // 考官席不认未结束的残集：操作席在 done 前不给导出文本
    expect(session.exportEpisodeText()).toBeNull();
    await session.takeover();
    await session.stepOnce();
    await session.stepOnce();
    await session.stepOnce();
    const text = session.exportEpisodeText();
    const ep = X.parseEpisodeText(text);                       // ← 考官席入口
    expect(ep.format).toBe('kernel-jsonl');
    expect(ep.frames).toHaveLength(4);                         // frame0 + 3 步
    expect(ep.scorecard).toEqual(manifest.scorecard);
    expect(ep.endReason).toBe('mission_done');
    const m = X.buildMissionModel(ep);
    expect(m.phases.map((p: any) => [p.id, p.status])).toEqual([['p1', 'completed'], ['p2', 'completed'], ['p3', 'completed'], ['p4', 'completed']]);
    expect(m.deductions.map((d: any) => [d.rule, d.points, d.mode])).toEqual([['M01', 5, 'per_second']]);
    expect(m.manual.map((x: any) => [x.rule_id, x.points, x.applied])).toEqual([['M03', 5, false]]);
    // 考官席录入人工项并合并：与金标 basic 同一结果
    const mergedText = JSON.stringify(X.applyManual(ep.scorecard, { schema: 'manual-entries/v1', entries: [{ seat: 'examiner-1', rule_id: 'M03', points: 3, t_s: 18.5, note: '悬停漂移明显' }] }), null, 2) + '\n';
    expect(mergedText).toBe((GOLD.ok as GoldOk[]).find((x) => x.name === 'basic')!.text);
    // 操作席事件时间轴与考官席阶段条互不串台：导出文本里没有任何探针 / 页面自定义字段
    expect(text.split('\n').filter((l: string) => l.length > 0)).toHaveLength(5);   // 4 帧 + manifest
    expect(text).not.toMatch(/timeline|authorityLabel|modeLabel/);
  });
});

// ═════════════ 2027-01-02 审查回修：渲染转义 / frameHz 双键 / 页号 148·149 ═════════════
describe('149 考官席页 · 恶意 episode 渲染转义（抽出内联脚本执行：字段一律 esc()/num() 后才进 innerHTML）', () => {
  const EVIL = '<img src=x onerror=alert(1)>';
  const EVIL2 = '"><svg onload=alert(1)>';
  const malicious = () => {
    const frames = [
      { sim_t_s: 0, step: 0, events: [{ t: 0, type: 'phase_entered', payload: { phase: EVIL } }] },
      { sim_t_s: 1, step: 100, events: [{ t: 1, type: 'gate_held', payload: { phase: EVIL, waypoint: EVIL2 } }] },
      { sim_t_s: 2, step: 200, events: [{ t: 2, type: 'gate_opened', payload: { phase: EVIL, waited_s: EVIL2 } }, { t: 2, type: 'rule_deducted', payload: { rule: EVIL, mode: 'once', points: 4 } }] },
    ];
    const card = {
      schema: 'scorecard/v1', scenario_id: EVIL, seed: EVIL2, mission_id: EVIL, rubric_id: EVIL2, mission_status: EVIL,
      total_points: EVIL2, pass_points: EVIL, deducted_points: EVIL2, final_points: EVIL, verdict: EVIL2, fail_reasons: [EVIL, EVIL2], pending_manual: EVIL2,
      phases: [{ id: EVIL, title: EVIL2, status: EVIL, entered_t_s: EVIL, ended_t_s: EVIL2, duration_s: EVIL, points_deducted: EVIL2 }],
      items: [{ rule_id: EVIL, title: EVIL2, critical: EVIL2, mode: EVIL, points_deducted: EVIL2, occurrences: EVIL }],
      deductions: [{ seq: EVIL, rule_id: EVIL, t_s: EVIL2, phase: EVIL, points: EVIL2, mode: EVIL, t_start: EVIL, t_end: EVIL2, evidence: { state: EVIL, event: EVIL2 } }],
      manual: [{ rule_id: EVIL2, title: EVIL, points: EVIL2, hint: EVIL, applied: false }],
    };
    const manifest = { type: 'manifest', scenario_id: EVIL, end_reason: EVIL2, mission_status: EVIL, params: { frame_hz: EVIL2 }, scorecard: card };
    return { text: [...frames.map((l) => JSON.stringify(l)), JSON.stringify(manifest)].join('\n') + '\n', card };
  };

  it('【后置条件】载入带脚本片段的 episode 后，各 innerHTML 面板里没有原样标签 / 事件属性 / javascript:，恶意字段全部实体化后照常上屏', async () => {
    const page = loadExaminerPage('');
    await Promise.resolve();
    expect(page.hook.ready).toBe(true);
    const { text, card } = malicious();
    const st = page.hook.loadText(text);
    expect(st.ok).toBe(true);
    expect(page.hook.card).toEqual(card);
    for (const id of ['infoGrid', 'phaseStrip', 'gateList', 'dedTrack', 'dedList', 'scoreSummary', 'itemBody', 'manualCards', 'entryList']) {
      expect(rawLeaks(page.record[id] || ''), `#${id} 出现未转义内容：${(page.record[id] || '').slice(0, 200)}`).toEqual([]);
    }
    // 内容确实上了屏（不是靠不渲染来「通过」）
    expect(page.record.manualCards).toContain('&lt;img src=x onerror=alert(1)&gt;');
    expect(page.record.scoreSummary).toContain('&lt;svg onload=alert(1)&gt;');
    expect(page.record.phaseStrip).toContain('seg ');
    expect(page.record.gateList).toContain('停等点');
    // 录入一条人工项后重绘的清单 / 规则项 / 合并预览同样不带原样片段
    page.el('pts_0').value = '1'; page.el('seat_0').value = 'examiner-1';
    expect(page.hook.addEntry(0)).toMatchObject({ ok: true, entry: { rule_id: EVIL2, points: 1 } });
    for (const id of ['entryList', 'itemBody', 'scoreSummary', 'manualCards']) {
      expect(rawLeaks(page.record[id] || ''), `#${id} 录入后出现未转义内容`).toEqual([]);
    }
    expect(page.record.entryList).toContain('&quot;&gt;&lt;svg onload=alert(1)&gt; · 扣 1 分');
  });

  it('【后置条件】无评分卡 / 事件推导路径同样转义（gate_held 的 waypoint / rule_deducted 的 rule / 阶段 id）', () => {
    const page = loadExaminerPage('');
    const frames = [
      { sim_t_s: 0, step: 0, events: [{ t: 0, type: 'phase_entered', payload: { phase: EVIL } }] },
      { sim_t_s: 1, step: 100, events: [{ t: 1, type: 'gate_held', payload: { phase: EVIL, waypoint: EVIL2 } }, { t: 1, type: 'gate_opened', payload: { phase: EVIL, waited_s: EVIL2 } }, { t: 1, type: 'rule_deducted', payload: { rule: EVIL, mode: 'once', points: 4 } }] },
    ];
    expect(page.hook.loadText([...frames.map((l) => JSON.stringify(l)), JSON.stringify({ type: 'manifest', scenario_id: EVIL, frame_hz: EVIL2 })].join('\n') + '\n')).toMatchObject({ ok: true, hasScorecard: false });
    for (const id of ['infoGrid', 'phaseStrip', 'gateList', 'dedTrack', 'dedList', 'scoreSummary', 'manualCards']) {
      expect(rawLeaks(page.record[id] || ''), `#${id}（无评分卡）出现未转义内容：${(page.record[id] || '').slice(0, 200)}`).toEqual([]);
    }
    // 非整数 waypoint / 非数值 waited_s 不上屏（显示 ? / —）；阶段 id 实体化后照常显示
    expect(page.record.gateList).toContain('门控 &lt;img src=x onerror=alert(1)&gt; · 停等点 ? · held @1s → 指挥放行 @1s · 等待 —');
    expect(page.record.dedList).toContain('&lt;img');
  });
});

describe('149 考官席页 · frameHz 与 91 页同口径（meta.frame_rate_hz / meta.hz / 顶层 frame_rate_hz / 顶层 hz）', () => {
  const one = (extra: any) => X.parseEpisodeText(JSON.stringify({ episode_id: 'e', frames: [{ sim_time_s: 0, events: [] }, { sim_time_s: 0.04, events: [] }], ...extra })).frameHz;
  it('【状态】四种声明都认，优先级与 91 页一致（meta.frame_rate_hz > meta.hz > frame_rate_hz > hz）；都没有则留空不编缺省值', () => {
    expect(one({ meta: { hz: 25 } })).toBe(25);                                   // P3 真机回流（meta.hz）
    expect(one({ meta: { frame_rate_hz: 12, hz: 25 } })).toBe(12);
    expect(one({ meta: { frame_rate_hz: 12, hz: 25 }, frame_rate_hz: 10, hz: 8 })).toBe(12);
    expect(one({ frame_rate_hz: 10, hz: 8 })).toBe(10);
    expect(one({ hz: 8 })).toBe(8);                                               // 农场 episode.json 顶层 hz
    expect(one({})).toBeNull();
    expect(one({ meta: { hz: 'x' }, hz: 'x' })).toBeNull();                        // 非数值不采信
  });
});

describe('M4 两页页号 148 / 149（引擎主工作树另有 145–147 近景页，上游 5e51603 最大号 144）', () => {
  it('【前置条件】文件名 / config.js 登记 / 引导页链接 / 页面标题 全部是 148·149，旧号 145·146 一处不剩', () => {
    const files = ['public/examples/148_trainingCockpit.html', `public/examples/${EXAMINER_PAGE}`, 'public/examples/js/cockpit-session.js', 'public/examples/js/examiner-debrief.js', 'public/examples/config.js', 'public/scenes/index.html'];
    for (const f of files) {
      expect(() => harnessReadText(f)).not.toThrow();
      expect(harnessReadText(f), `${f} 残留旧页号`).not.toMatch(/14[56]_(trainingCockpit|examinerDebrief)|示例 14[56]|14[56] 低空训练|\[14[56]\]/);
    }
    expect(() => harnessReadText('public/examples/145_trainingCockpit.html')).toThrow();
    expect(() => harnessReadText('public/examples/146_examinerDebrief.html')).toThrow();
    const config = harnessReadText('public/examples/config.js');
    expect(config).toContain("fileName: '148_trainingCockpit.html' }");
    expect(config).toContain(`fileName: '${EXAMINER_PAGE}' }`);
    const scenes = harnessReadText('public/scenes/index.html');
    expect(scenes).toContain("'/examples/148_trainingCockpit.html?simUrl=' +");
    expect(scenes).toContain(`/examples/${EXAMINER_PAGE}`);
    expect(harnessReadText('public/examples/148_trainingCockpit.html')).toContain('<title>示例 148：低空训练 · 操作席');
    expect(html).toContain('<title>示例 149：低空训练 · 考官席');
  });
});
