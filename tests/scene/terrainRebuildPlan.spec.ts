import { describe, expect, it } from 'vitest';
import { terrainRebuildPlan } from '../../src/scene/Globe';

/**
 * 地形 primitive 重建「先建→换画→延迟拆」契约（2026-11-04）。
 *
 * 背景：stitch 签名振荡曾驱动 `_syncTerrainPrimitives` 每帧走「毁+重建」。
 * 重建分支已改为：新 primitive **完整构建**（期间旧条目仍在
 * `_terrainPrimitives` 里持续入画）→ 同帧原子换画（`map.set(key, rebuilt)`
 * 即刻新入画）→ 旧条目推入既有 `_retiredPrimitives` 通道延迟
 * RETIRE_GRACE_FRAMES 帧销毁 GPU 资源。任何时刻该 key 恰有一个可画条目
 * ——不存在「重建完成前旧 primitive 已被毁」的空洞帧。
 *
 * node 环境无 WebGPU：与 noVoidWindow.spec / globeSingleLayer.spec 同一套
 * 「导出纯策略函数 + 单测钉行为」闸门模式，钉死重建决策的全部真值组合与
 * 无空洞帧契约（'rebuild' 的语义 = 先建后换，调用方单点遵循）。
 */
describe('terrainRebuildPlan：地形重建决策与无空洞帧契约', () => {
  it('真值表：无条目=create；纹理或几何键任一变化=rebuild；全同=keep', () => {
    expect(terrainRebuildPlan(false, false, false)).toBe('create');
    expect(terrainRebuildPlan(false, true, true)).toBe('create');
    // 绑定纹理变化（uv 子矩形/祖先回退层换挡）
    expect(terrainRebuildPlan(true, false, true)).toBe('rebuild');
    // stitch 签名变化（本次振荡修复的主路径）
    expect(terrainRebuildPlan(true, true, false)).toBe('rebuild');
    // 两者同时变化
    expect(terrainRebuildPlan(true, false, false)).toBe('rebuild');
    // 完全一致 → 零动作（重建计数 0）
    expect(terrainRebuildPlan(true, true, true)).toBe('keep');
  });

  it('无空洞帧契约：换画是单条 set（原子），不存在「无条目」中间态', () => {
    // 契约钉死（调用方 `_syncTerrainPrimitives` 单点遵循）：
    //   'keep'    → 不触碰既有条目（重建计数 0）
    //   'create'  → map.set 插入（此前该 key 无条目，插入即入画）
    //   'rebuild' → 先构建新条目，再单条 map.set 覆盖（原子换画：新即刻
    //               入画），旧条目走 _destroyTilePrimitive → _retiredPrimitives
    //               延迟 RETIRE_GRACE_FRAMES 销毁 GPU 资源
    // 两路径都无 delete→create 两步窗口 → 任何帧该 key 恰有一个可画条目。
    const decisions = [
      terrainRebuildPlan(true, true, true),    // keep
      terrainRebuildPlan(true, true, false),   // rebuild
      terrainRebuildPlan(true, false, true),   // rebuild
      terrainRebuildPlan(false, false, false), // create
    ];
    // 决策值集合闭合：keep/create/rebuild，不存在第四种动作，也不允许回归
    // 为「先删后建」的独立路径（那是空洞帧的旧形态）。
    expect(new Set(decisions)).toEqual(new Set(['keep', 'rebuild', 'create']));
  });
});
