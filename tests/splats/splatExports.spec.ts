// index.ts 公共导出锚点（Task 17）：SplatModel / SplatCollection 与类型入口都走包入口。
// 页面只经 `import { ... } from '../../src/index'` 使用高斯泼溅；此 spec 钉住导出没有
// 在后续重构中悄悄丢失（类型导出由 tsc --noEmit 覆盖）。
import { describe, expect, it } from 'vitest';

describe('index.ts 高斯泼溅导出', () => {
  it('SplatModel / SplatCollection 可从包入口导入', async () => {
    const engine = await import('../../src/index');
    expect(typeof engine.SplatModel.fromBufferAsync).toBe('function');
    expect(typeof engine.SplatCollection).toBe('function');
  });
});
