# 参与贡献（Contributing）

感谢关注 CesiumGPU！欢迎提交缺陷报告、文档修正与代码贡献。参与本项目即表示同意遵守下面的行为准则要点。

## 行为准则要点

- 尊重他人，聚焦技术问题，不对个人进行攻击或骚扰；
- 不提交他人享有版权或许可不明的内容（代码 / 素材 / 字体），第三方来源请写入 `CREDITS.md` 与 `NOTICE`；
- 不提交密钥、token 或私有凭据（[见 SECURITY.md](SECURITY.md)）；
- 代码与文档工作语言为中文（技术术语可保留英文）。
  完整 Contributor Covenant 行为准则全文待所有者提供联系渠道后补充。

## 环境要求

- **Node.js ≥ 20**（CI 使用 Node 20）；`npm run smoke:lib` 需要 **Node ≥ 22**（依赖全局 `WebSocket`）；
- npm（仓库带 `package-lock.json`，请用 `npm ci` 安装依赖）。

## 本地开发

```bash
npm ci
npm run dev        # http://localhost:3000 （示例页在 /examples/）
npm test           # vitest 全量
```

## 提交前门禁

```bash
node scripts/gate.mjs
```

七步：真 tsc、eslint、import-boundaries（阻断）、docs-check（非阻断）、api-surface 报告（非阻断）、api-docs/typedoc 校验（阻断）、vitest 全量。单项命令：`npm run typecheck` / `npm run lint` / `npm run imports:check` / `npm run docs:check` / `npm run api:report` / `npm test`。

新增或修改 Markdown 文档后，请确认 `node scripts/docs-check.mjs --strict` 无问题（相对链接、锚点、`npm run` 脚本名、仓库路径、`cesiumgpu` 导入符号）。

## 导出面与依赖边界

- **公共导出面**：改动 `src/index.ts` 的导出需运行 `npm run api:report` 并在 PR 中列出变更；基线 `scripts/api-surface/baseline.json` 由维护者在干净树上用 `npm run api:snapshot` 重新生成。
- **分层依赖**：25 层依赖边界由 `scripts/import-boundaries.json` 与 `scripts/check-imports.mjs` 固化，入库须 0 违规；详细分层现状与新增跨层依赖流程见 [AGENTS.md](AGENTS.md)。

## 提交信息与 PR

- 提交信息风格：`feat|fix|chore|docs|refactor|test(scope): 摘要`（对齐现有 git 历史）。
- PR 请按 [PR 模板](.github/pull_request_template.md) 填写：变更类型、公共 API 与 SemVer、架构演进证据、生命周期与资源契约、验证方式。
- 视觉 / 交互类改动附改动前后截图或录屏；性能类改动附数据；不接受「已修复」式口头结论。
- 推送流程：主仓在 gitee（`origin`），GitHub 是镜像；请先推 gitee `main`，再同步推送镜像，避免镜像漂移。

## 许可证

贡献的代码以 Apache-2.0 许可发布，详见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 与 [CREDITS.md](CREDITS.md)。更多文档见 [README.md](README.md) 与 [docs/guides/README.md](docs/guides/README.md)。
