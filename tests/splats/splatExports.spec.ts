// index.ts 公共导出锚点（Task 17）：SplatModel / SplatCollection 与类型入口都走包入口。
// 页面只经 `import { ... } from '../../src/index'` 使用高斯泼溅；此 spec 钉住导出没有
// 在后续重构中悄悄丢失（类型导出由 tsc --noEmit 覆盖）。
import { describe, expect, it } from 'vitest';
import type { Scene } from '../../src/scene/Scene';
import type { SplatSceneHost } from '../../src/splats/SplatModel';

// 类型级断言（不执行，只参与类型检查）：真实 Scene 必须能赋给 SplatSceneHost。
// Scene 的 _context 是 private，宿主接口因此只能用公开的 `context` getter；
// 若有人把接口改回 `_context`，此行会报 TS2322。
const _check: (s: Scene) => SplatSceneHost = (s) => s;

describe('index.ts 高斯泼溅导出', () => {
  it('SplatModel / SplatCollection 可从包入口导入', async () => {
    const engine = await import('../../src/index');
    expect(typeof engine.SplatModel.fromBufferAsync).toBe('function');
    expect(typeof engine.SplatModel.fromDataAsync).toBe('function');
    expect(typeof engine.SplatCollection).toBe('function');
    expect(typeof _check).toBe('function');
  });

  it('SplatLayer（分块 LOD / 流送）可从包入口导入', async () => {
    const engine = await import('../../src/index');
    expect(typeof engine.SplatLayer.fromDataAsync).toBe('function');
    expect(typeof engine.SplatLayer.fromManifestAsync).toBe('function');
    expect(engine.SPLAT_LAYER_DEFAULTS.tileTarget).toBe(65_536);
  });
});
