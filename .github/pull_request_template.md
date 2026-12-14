## 变更类型

<!-- 勾选所有适用项；混合变更请拆 PR 或说明主类型 -->

- [ ] 缺陷修复（不改变公共行为契约）
- [ ] 新增功能（向后兼容）
- [ ] 破坏性变更（需要 minor/major 版本说明）
- [ ] 重构 / 架构演进（行为不变）
- [ ] 工具链 / 构建 / CI / 测试基建
- [ ] 文档 / 示例页

## 公共 API 与 SemVer

- [ ] 未触及 `src/index.ts` 的导出面。
- [ ] 触及导出面，已跑 `npm run api:report` 并粘贴摘要（新增 / 移除 / 签名变化）。
- [ ] 破坏性变更已说明迁移方式与目标版本号。

<!-- 导出面基线在 scripts/api-surface/baseline.json；变更需在 PR 描述里逐条列出 -->

## 架构演进证据

- [ ] `node scripts/check-imports.mjs` 通过（0 违规、0 无法解析）。
- [ ] 新增目录已在 `scripts/import-boundaries.json` 里分类（`only` 白名单）。
- [ ] 新增的跨层依赖已列入目标层白名单，或写入 `allow` 并附 `reason`（技术债可见）。
- [ ] 如有新的依赖方向，说明了为什么现有分层无法容纳。

<!-- 检查器输出 allow 命中数；未被命中的 allow 条目应删除 -->

## 生命周期与资源契约

<!-- WebGPU 资源（GPUBuffer / GPUTexture / bind group / pipeline）、事件监听、requestAnimationFrame、
     worker、定时器的创建与释放是否成对？卸载 / destroy / 重建路径是否覆盖？ -->

- [ ] 新增 GPU 资源有明确的释放路径（destroy / 帧结束回收），并接入场景卸载流程。
- [ ] 新增全局监听 / rAF / 定时器在销毁时移除。
- [ ] 重建（resize / 换地形 / 换影像 / 设备丢失）路径已考虑，无泄漏或陈旧引用。
- [ ] 若本 PR 不涉及运行时资源，勾选此项：[ ] 不涉及。

## 验证方式

- [ ] `node scripts/gate.mjs`（真 tsc + eslint + import-boundaries + docs-check + api-surface + vitest 全量）通过。
- [ ] 针对本次改动的测试已新增 / 更新（列出用例路径）。
- [ ] 视觉 / 交互类改动附截图或录屏（改动前后对比）。
- [ ] 性能相关改动附数据（帧时间 / GPU 回读指标 / 内存）。
- [ ] 手动验证步骤可复现（示例页编号 + 操作路径）。

<!-- 不接受「已修复 / 已完成」式口头结论；请贴命令与输出摘要 -->
