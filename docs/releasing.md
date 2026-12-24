# 发布流程（Releasing）

本文是 **owner 专用** 的发布分步清单：首次把 `cesiumgpu` 发布到 npm、打 tag 与 Release、以及把 gitee 主仓同步到 GitHub 镜像。仓库里的脚本只做校验与同步，**不会代替 owner 执行发布**；npm 账号、双因素认证（2FA）、GitHub 镜像凭据与仓库写权限均由 owner 自己配置，仓库不保存任何 token 或密钥。

当前状态（2026-12-19）：`package.json` 版本为 `0.1.0`，尚未在 npm 发布；[CHANGELOG.md](../CHANGELOG.md) 的条目位于 `## [Unreleased]` 下，等真正发布时由 owner 按「第 2 步」改为带发布日期的 `[0.1.0]` 段。请勿在未发布前把日期写进 CHANGELOG 或对外宣称已发布。

---

## 0. 角色与约束

| 项 | 说明 |
|---|---|
| 主仓 | gitee（remote `gitee`，`main` 分支）；GitHub（remote `origin`）是只读镜像 |
| 环境 | Node.js ≥ 20；`npm run smoke:lib` 需要 **Node ≥ 22**（依赖全局 `WebSocket`）且本机有 Chrome / Edge |
| 凭据 | npm 发布走 owner 账号 + 2FA；GitHub 推送走 owner 本机 git 凭据（Git Credential Manager 或 PAT）；都不写入仓库 |
| 发布范围 | 只发布 `package.json` 的 `files` 白名单：`dist-lib/`（含 `cesiumgpu.es.mjs`、`cesiumgpu.umd.js`、类型声明、assets 下的 Draco wasm 与 worker 脚本）与 `LICENSE` / `NOTICE` / `CREDITS.md` / `README.md` |

ESM 产物已改名为 `dist-lib/cesiumgpu.es.mjs`（`package.json` 的 `module` 与 `exports["."].import` 均指向它），因此 Node ≥ 20 可直接原生 `import 'cesiumgpu'`；CommonJS `require('cesiumgpu')` 走 UMD `dist-lib/cesiumgpu.umd.js`；浏览器与打包器走 `exports.import`。消费矩阵见 [CHANGELOG.md](../CHANGELOG.md) 的 Changed 条目。

---

## 1. 第 1 步：干净树全量验证

在工作树干净、位于 `main` 且已与 gitee 同步时，逐条运行并确认全部通过：

```bash
node scripts/gate.mjs
npm run build:lib && node scripts/check-pack.mjs
npm run smoke:lib
node scripts/docs-check.mjs --strict
```

- `scripts/gate.mjs`：七步门禁（typecheck / lint / import-boundaries / docs-check / api-surface 报告 / typedoc / vitest）。
- `scripts/check-pack.mjs`：`npm pack --dry-run --json` 核对包清单，必须包含 `dist-lib/cesiumgpu.es.mjs`、`dist-lib/cesiumgpu.umd.js`、`dist-lib/types/index.d.ts`、LICENSE / NOTICE / CREDITS.md 与 dist-lib 资产，且不含 `public/`、`src/`、`tests/`、`scripts/`、`docs/` 与任何 `.map`。
- `npm run smoke:lib`：消费者视角 9 项冒烟（含新增的 `esmNode`：Node 原生 `import()` 产物并断言 11 个关键符号与 `Viewer` 为函数；以及 `esmBrowser` / `umdBrowser` / Draco wasm 等）。结果写 `.omc/tmp/consumer-smoke/result.json`，要求 `pass === true`；该步骤默认会重建 `dist-lib/`，并发实例只能有一个带构建或使用 `--no-build`。
- 若在发布前修改过 `src/index.ts` 导出，需先按 [CONTRIBUTING.md](../CONTRIBUTING.md) 重新生成 API 基线（`npm run api:snapshot`），并确保 `npm run api:report` 无意外差异。
- **README.en 能力表与导出基线人工核对**：`README.en.md` 的 Highlights 表（Entity 13 类 graphics、`GeoJsonDataSource` / `CzmlDataSource` / `KmlDataSource`、XYZ / WMS / WMTS / TMS / ArcGIS MapServer / Bing 影像 provider 等）必须与 `src/index.ts` 的实际导出一致，不得出现「in development / not yet」类过时表述。核对命令（期望每项都有命中、且表里没有未导出的类名）：

  ```bash
  git grep -n -e 'CzmlDataSource' -e 'KmlDataSource' -e 'GeoJsonDataSource' -e 'TmsImageryProvider' \
    -e 'ArcGisMapServerImageryProvider' -e 'BingMapsImageryProvider' -e 'WmtsImageryProvider' src/index.ts
  git grep -n -i -e 'not yet' -e 'in development' README.en.md   # 期望只命中「未发布到 npm」的项目状态说明
  ```

- **文本完整性核对**：跟踪的文本文件不得含 NUL 字节（会把 grep / typedoc 当二进制跳过）也不得为空文件。下面两条命令期望**无输出**（第一条列出的是空文件或被 git 判为二进制的文本文件；第二条列出空文件）：

  ```bash
  comm -23 <(git ls-files -- '*.md' '*.ts' '*.mjs' '*.yml' '*.json' '*.html' ':!public/data/**' | sort) \
           <(git grep -Il -e '' -- '*.md' '*.ts' '*.mjs' '*.yml' '*.json' '*.html' ':!public/data/**' | sort)
  # 排除 public/data/**：那里有刻意提交的二进制 .json 缓冲（如 gltf/city.buf.json），不是文本损坏
  git ls-files -- '*.md' | while read -r f; do [ -s "$f" ] || echo "空文件: $f"; done
  ```

---

## 2. 第 2 步：定格 CHANGELOG 与版本号

1. 打开 [CHANGELOG.md](../CHANGELOG.md)，把 `## [Unreleased]` 改为 `## [0.1.0] - YYYY-MM-DD`（填写**实际**发布当天日期），删除顶部「版本对比链接占位」注释（或改写成真实对比链接）。
2. 核对 `package.json` 的 `version` 与 CHANGELOG 标题一致（当前 `0.1.0`）。
3. 确认没有把未验证内容写进条目；发布后不再改 `[0.1.0]` 段，新增改动进新的 `[Unreleased]`。

后续版本沿用同一流程：按语义化版本（SemVer）升 `package.json` 的 `version`，CHANGELOG 增加对应版本段，tag 命名为 `vX.Y.Z`。

---

## 3. 第 3 步：提交、打 tag、推主仓

```bash
git status
git add CHANGELOG.md package.json
git commit -m "chore(release): v0.1.0"
git tag -a v0.1.0 -m "CesiumGPU v0.1.0"
git push gitee main --tags
```

- 必须在主仓（gitee）`main` 上完成提交与 tag；GitHub 镜像同步脚本要求 `HEAD === gitee/main`。
- 若前面改动已提交，只需补 `git tag -a v0.1.0 -m "CesiumGPU v0.1.0"` 与 `git push gitee main --tags`。
- 确认 gitee 仓可被匿名 clone（**公开仓**）；若是私有仓或匿名 clone 报 `could not read Username for 'https://gitee.com'`，需在 GitHub 镜像仓配置 `GITEE_USERNAME` / `GITEE_TOKEN` 两个 Actions Secret（见 `.github/workflows/mirror-sync.yml` 顶部注释）。

---

## 4. 第 4 步：npm 发布（owner 账号 / 2FA）

1. 确认已登录 npm 账号且该账号对 `cesiumgpu` 包名有发布权限（首次发布由 owner 执行，可能需要在交互终端输入 2FA 一次性验证码）：

   ```bash
   npm whoami
   npm login
   ```

2. 先做一次真实 tarball 预演，核对文件名与包内容（应看到 `dist-lib/cesiumgpu.es.mjs`，且不含 `.map`）：

   ```bash
   npm publish --dry-run
   ```

3. 正式发布（`prepublishOnly` 会先执行 `npm run build:lib`，请确保当前 Node ≥ 20、依赖为 `npm ci` 状态）：

   ```bash
   npm publish
   ```

4. 发布后核对（在一个临时空目录里）：

   ```bash
   npm view cesiumgpu version dist.tarball
   mkdir /tmp/cesiumgpu-consumer && cd /tmp/cesiumgpu-consumer
   npm init -y && npm install cesiumgpu
   node -e "import('cesiumgpu').then(m => console.log('esm', typeof m.Viewer))"
   node -e "console.log('cjs', typeof require('cesiumgpu').Viewer)"
   ```

   期望两条命令都打印 `function`。若 `import('cesiumgpu')` 失败，优先核对包内是否有 `dist-lib/cesiumgpu.es.mjs` 以及 `exports["."].import` 是否指向它。

> npm 对已发布版本的回滚有限（公开包发布超过宽限期后不能直接 unpublish）：发现问题应尽快发布补丁版本（如 `0.1.1`），或对旧版本 `npm deprecate` 并在 CHANGELOG 说明，不要试图篡改已发布内容。

---

## 5. 第 5 步：GitHub / Gitee Release 与镜像同步

1. 在 gitee 与 GitHub 分别创建 `v0.1.0` Release，正文取 CHANGELOG 的 `[0.1.0]` 段。
2. 同步 GitHub 镜像（把 gitee `main` 与 tags 推到 remote `origin`）：

   ```bash
   node scripts/sync-github.mjs --dry-run
   node scripts/sync-github.mjs
   ```

   `scripts/sync-github.mjs` 会依次校验：工作树干净、`HEAD === gitee/main`、`origin` 指向 `github.com`、本地存在 `origin/main`；通过后打印 `git log origin/main..HEAD --oneline` 并执行 `git push origin HEAD:main --tags`。`--dry-run` 只校验并打印将执行的命令，不联网、不推送；任何预检失败都不推送并以退出码 1 结束。
   - 脚本不内嵌凭据：推送依赖本机 git 已配置的凭据（Git Credential Manager 或返回 PAT 的 credential helper）。缺少凭据时脚本会快速失败并打印指引，不会卡在交互提示。
   - 若 `origin` 使用了 gh-proxy 前缀导致凭据不匹配，可临时把 `origin` 改为 `https://github.com/<owner>/<repo>.git` 直连后再推送。
3. 首次手动同步完成后，GitHub 镜像仓即包含 [.github/workflows/mirror-sync.yml](../.github/workflows/mirror-sync.yml)。该 workflow 在镜像仓侧每日（UTC 03:17）及手动 `workflow_dispatch` 时执行：clone gitee 主仓（仓库配了 `GITEE_USERNAME` / `GITEE_TOKEN` 两个 Secret 时用 Gitee 私人令牌 Basic 认证，凭据同样经 `git -c http.extraHeader="Authorization: Basic …"` 传递、不拼进 URL；scheme 须写成首字母大写的 `Basic`，Gitee 会无视小写的 `basic` 并按匿名请求回 401；未配时退回匿名克隆，要求 gitee 仓公开）→ `git push --mirror` 到 GitHub（推送前剔除 GitHub 不接受更新的 `refs/pull/*`；使用仓库自带 `GITHUB_TOKEN` + `permissions: contents: write`，token 经 `git -c http.extraHeader="Authorization: Basic …"` 传递、不拼进 remote URL，失败重试 2 次）。首次启用步骤（bootstrap）、Secret 配置与生成 Gitee 私人令牌的步骤写在该 workflow 顶部注释里，凭据与权限由 owner 在 GitHub 仓库设置中确认。
   - **文档站需手动触发**：GitHub 不会用 `GITHUB_TOKEN` 产生的 push 去触发其它 workflow，所以 mirror-sync 同步后，由 `push` 触发的 [pages.yml](../.github/workflows/pages.yml) **不会自动运行**。镜像同步完成后请到 GitHub 仓 Actions → Pages → Run workflow（`workflow_dispatch`，选 `main`）发布/更新文档站；文档未变化时可以跳过。
4. 镜像推送是强制镜像语义（`--mirror`）：GitHub 侧独有的提交或分支会被 gitee 状态覆盖/删除，不要在 GitHub 镜像仓直接提交或建长期分支。

---

## 6. Owner 专属事项（仓库与脚本无法代劳）

- npm 首次发布、账号权限与 2FA；
- git tag / GitHub Release / Gitee Release 的实际创建与发布；
- GitHub 镜像仓的 Actions 写权限确认、首次 bootstrap 与（如需）gitee 私有仓时的 secrets；
- GitHub Pages / 文档站的开启（如后续启用）；
- gitee issues、`SECURITY.md` 联系渠道、`CREDITS.md` 待确认清单处置、天地图 token 轮换、Firefox / Safari 真机实测与外部试点运营。

---

## 7. 常见失败与处理

| 现象 | 原因 | 处理 |
|---|---|---|
| `check-pack` 报缺 `dist-lib/cesiumgpu.es.mjs` | 旧产物仍是 `.es.js` 或未重新构建 | 重跑 `npm run build:lib` 后再 `node scripts/check-pack.mjs` |
| `smoke:lib` 的 `esmNode` 失败 | 产物名未更新为 `.mjs`，或模块顶层引入 DOM 硬依赖 | 核对 `vite.lib.config.ts` 的 `fileName` 与构建日志；查看 `result.json` 的 `details.esmNode.error` |
| `sync-github.mjs` 报工作树不干净 | 有未提交或未跟踪文件 | 先提交/清理；发布相关改动应已进入 gitee main |
| `sync-github.mjs` 报 HEAD 与 gitee/main 不一致 | 提交尚未推到主仓或本地 gitee/main 引用陈旧 | 先 `git push gitee main --tags`（必要时 `git fetch gitee`） |
| `sync-github.mjs` 推送失败提示凭据 | 本机缺少免交互 GitHub 凭据 | 见脚本输出的凭据指引；确认后可先手动 `git push origin` 验证一次 |
| `sync-github.mjs` 报 non-fast-forward | GitHub 镜像被直接推送或与 gitee 分叉 | 先 `git fetch origin` 核对镜像差异，不要强推 gitee 主仓 |
| `npm pack --dry-run` 出现 `.map` 或 `public/` | `package.json` 的 `files` 白名单被改动 | 恢复 `files` 与 `!dist-lib/**/*.map` 排除项；`tests/build/packageManifest.spec.ts` 与 `scripts/check-pack.mjs` 会守卫 |

更多贡献与门禁说明见 [CONTRIBUTING.md](../CONTRIBUTING.md)，文档总览见 [docs/guides/README.md](guides/README.md)。
