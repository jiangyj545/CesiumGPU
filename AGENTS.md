# 项目工作规则（用户指定，长期有效）

## 双 Agent 改验循环（用户 2026-10-03 指定）

对视觉/效果类任务（以及用户未另行说明的修改任务），采用「一个 agent 改、一个 agent 检查」的循环，**直到负责检查的 agent 回复达到用户要求（PASS）才能收尾**：

1. **实现 agent**（task 子代理）：按检查 agent 上一轮的差距清单修改代码；只改不验。
2. **检查 agent**（task 子代理）：独立截图验证，输出严格 JSON 裁决 `{"verdict":"PASS"|"FAIL","underwater":{...},"aboveWater":{...},"gaps":[...]}`；检查结论权威，PASS 需同时满足用户的验收标准（如两视角评分 ≥8/10、噪声指标达标）。
3. FAIL → 把 gaps 清单发给实现 agent 下一轮；PASS → 主会话统一跑 vitest/tsc 回归后收尾。
4. 两个 agent 的任务书必须包含完整方法（不得假设子代理知道上下文）。

### 检查 agent 的验证方法（视觉任务，已在 96_oceanFFT 上验证有效）
- 浏览器截图：`browser.open` 等待加载/动画稳定（本页 14-15s）→ `page.screenshot`。
- 视觉模型分析：PNG 包进 SVG（`<image xlink:href="data:image/png;base64,...">`）写盘，用 `read` 工具读 `<file>.svg:img?q=问题` 获得画面文字描述——直接看 PNG 的 `:img` 不支持。
- 定量指标配合视觉描述（如天空噪声 = 天空区相邻像素 |ΔR|>20 占比 <5%；相机 30s 高度采样曲线）。
- 时序敏感状态要等稳定（瓦片流送 ~15s），上浮/入水过渡帧不作数。

### 历史经验（96 页水下/天空效果迭代实证）
- 子代理内核有 `browser` 全局对象，可直接截图。
- 实现 agent 不跑 vitest/tsc/build（主会话统一跑）；钉旧实现文本的测试断言随行为更新。
- 仓库存在并发会话改动（Camera/Viewer/GBufferPass 等），二分定位时先用 `git stash` 对照基线。

## 架构原则（贡献者向）

本节写的是**当前代码的实测事实**（2026-12-14：src 下 291 个 .ts、1218 条内部 import、159 组层对），
不是理想架构。规则用 `scripts/import-boundaries.json` 固化，检查器为 `scripts/check-imports.mjs`：
入库必须 `node scripts/check-imports.mjs` 0 违规。

### 分层现状（由实测依赖矩阵归纳）

- **叶子层（只依赖自己 / 无内部依赖）**：`math`（只自依赖）、`physics`、`celestial`、`audio`、
  `ui`（只引 math）、`renderer`（只引 math）。这些层不许反向依赖任何上层模块。
- **中间层**：`shaders`（scene、shadow）、`dataSource`（effect、math）、`imagery`、`loader`、
  `picking`、`splats`、`sensors`、`terrain`、`shadow`、`postprocessing`、`geometry`、`media`、
  `handler`、`analysis`。各自允许的目标层见 json 的 `only` 列表。
- **集成层**：`core`（Viewer 对 scene 有 7 条依赖）、`effect`、`scene`、`tileset`、`spikes`（演示页，
  可依赖 10 个引擎层）。`scene` 是扇出/扇入双高（出 212 / 入 232），新增依赖要特别谨慎。
- **公共出口 `@root`**：仅 `src/index.ts`（对外 API barrel，re-export 23/25 层——audio、spikes 未进
  barrel）与 `src/main.ts`
  （演示入口）。src 根不再新增 .ts 文件；任何层都不许 import `@root`（避免循环）。
- 已知的反向依赖（存在于现状、已被规则放行，改动时勿扩大）：`analysis→effect`、`geometry→analysis`、
  `media→scene`、`terrain→core`、`shadow→scene`、`shaders→scene`、`loader→scene`、`effect→analysis`。

### 谁能 import 谁

- 以 `scripts/import-boundaries.json` 为唯一事实来源；`--matrix` 模式输出 `from → to → count`。
- 每个层用 `only`（目标层白名单）封闭；同层自依赖恒放行；`@root` 不设规则。
- 确实必须新增跨层依赖时：先改 json 的 `only` 并在 PR「架构演进证据」里说明；紧急债务只能进
  `allow` 且必须写 `reason`，检查器会打印命中数，未命中的 allow 要及时删除。
- 新增 src 下一级目录 = 新层，必须同步在 json 里分类（测试会拦未分类目录）。

### 检查器与门禁

```bash
node scripts/check-imports.mjs            # 检查：0 违规 → 0，有违规/无法解析 → 1，内部异常 → 2
node scripts/check-imports.mjs --matrix   # 层间依赖矩阵 TSV
node scripts/check-imports.mjs --json     # 结构化输出（违规 / allow 命中 / 无法解析）
```

验收测试：`tests/build/importBoundaries.spec.ts`（夹具在 `tests/build/fixtures/imports*/`）。

