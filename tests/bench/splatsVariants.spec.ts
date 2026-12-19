import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

/**
 * 静态契约（第三波 T5）：splats-1m 新增 lodOrbit / budget200kOrbit 两个「运动相机」变体，
 * 页面与场景脚本必须把两者接进 orbit + LOD 逻辑，且 budgets.json 必须为每个变体登记独立预算段
 *（名字 / budgetKey 与 S4 变体命名 `splats-1m:<mode>` 一致）。不跑真机，只钉接线与登记。
 */
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const read = (rel) => fs.readFileSync(path.join(REPO, rel), 'utf8');
const sceneSrc = () => read('scripts/bench/scenes/splats1m.mjs');
const pageSrc = () => read('scripts/bench/pages/splats-1m.html');
const budgets = () => JSON.parse(read('scripts/bench/budgets.json'));

describe('splats-1m 变体接线（静态契约）', () => {
  it('场景脚本：六个变体，LOD 层循环含 lodOrbit / budget200kOrbit', () => {
    const src = sceneSrc();
    expect(src).toContain("const MODES = ['full', 'fullOrbit', 'lod', 'budget200k', 'lodOrbit', 'budget200kOrbit']");
    expect(src).toContain("const LAYER_MODES = ['lod', 'budget200k', 'lodOrbit', 'budget200kOrbit']");
    expect(src).toContain("const ORBIT_MODES = new Set(['fullOrbit', 'lodOrbit', 'budget200kOrbit'])");
    expect(src).toContain("const MODEL_MODES = new Set(['full', 'fullOrbit'])");
    expect(src).toContain("const BUDGET_MODES = new Set(['budget200k', 'budget200kOrbit'])");
    expect(src).toContain('modes: {');
    expect(src).toContain('featureDetect:');
    expect(src).toContain('lodOrbit: samples.lodOrbit');
    expect(src).toContain('budget200kOrbit: samples.budget200kOrbit');
  });

  it('页面：orbit 每帧推进 +0.5°，且 orbit / budget 判断覆盖新变体', () => {
    const src = pageSrc();
    expect(src).toContain('const ORBIT_STEP_DEG = 0.5;');
    expect(src).toContain("const ORBIT_MODES = new Set(['fullOrbit', 'lodOrbit', 'budget200kOrbit'])");
    expect(src).toContain("const MODEL_MODES = new Set(['full', 'fullOrbit'])");
    expect(src).toContain("const BUDGET_MODES = new Set(['budget200k', 'budget200kOrbit'])");
    expect(src).toMatch(/viewer\.preRender\s*=\s*\(\)\s*=>\s*\{[^}]*ORBIT_MODES\.has\(activeMode\)/);
    expect(src).toMatch(/orbitHeadingDeg\s*=\s*\(orbitHeadingDeg\s*\+\s*ORBIT_STEP_DEG\)\s*%\s*360/);
    expect(src).toContain('maxVisibleSplats: BUDGET_MODES.has(mode) ? BUDGET_SPLATS : Infinity');
    expect(src).toContain('orbitStepDeg: ORBIT_MODES.has(activeMode) ? ORBIT_STEP_DEG : null');
  });

  it('budgets.json：每个 splats-1m 变体都有独立段（limits/regression/probes）', () => {
    const b = budgets();
    const scenes = b.scenes || {};
    for (const key of ['splats-1m', 'splats-1m:fullOrbit', 'splats-1m:lodOrbit', 'splats-1m:budget200kOrbit']) {
      const sec = scenes[key];
      expect(sec, `budgets.scenes[${key}] 缺失`).toBeTruthy();
      expect(typeof sec.limits).toBe('object');
      expect(typeof sec.regression).toBe('object');
      expect(typeof sec.probes).toBe('object');
      expect(sec.probes.nonBgRatioMin).toBeGreaterThan(0);
      expect(sec.probes.varianceMin).toBeGreaterThan(0);
    }
    // 新变体不能再落到「未登记」分支
    expect(Object.keys(scenes)).toEqual(expect.arrayContaining(['splats-1m:lodOrbit', 'splats-1m:budget200kOrbit']));
  });

  it('budgets.json：minValidSamples 支持数值或 { gpu?, cpu?, frame? } 按指标覆写，且不写非法键', () => {
    const b = budgets();
    const allowed = new Set(['gpu', 'cpu', 'frame']);
    const check = (v, label) => {
      if (typeof v === 'number') {
        expect(Number.isFinite(v) && v >= 0, `${label} 数值非法`).toBe(true);
      } else {
        expect(v && typeof v === 'object' && !Array.isArray(v), `${label} 形态非法`).toBe(true);
        for (const [k, n] of Object.entries(v)) {
          expect(allowed.has(k), `${label}.${k} 不是已知指标`).toBe(true);
          expect(Number.isFinite(n) && n >= 0, `${label}.${k} 数值非法`).toBe(true);
        }
      }
    };
    check(b.defaults?.minValidSamples, 'defaults.minValidSamples');
    for (const [key, sec] of Object.entries(b.scenes || {})) {
      if (sec && sec.minValidSamples !== undefined) check(sec.minValidSamples, `scenes[${key}].minValidSamples`);
    }
    expect(b.referenceMachine).toMatchObject({ gpuFingerprintPrefix: expect.any(String), browserMajor: expect.any(Number) });
  });
});
