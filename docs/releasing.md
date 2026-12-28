# 发布流程（Releasing）

本文是 **owner 专用** 的发布分步清单：把 `cesiumgpu` 发布到 npm、打 tag 与建 Release、以及把 gitee 主仓同步到 GitHub 镜像。仓库里的脚本只做校验与同步，**不会代替 owner 执行发布**；npm 账号、双因素认证（2FA）、GitHub 镜像凭据与仓库写权限均由 owner 自己配置，仓库不保存任何 token 或密钥。

当前状态（2026-12-25）：

- 已发布：`cesiumgpu@0.2.0` 已发布到 npm 官方源（2026-12-25；`latest` → `0.2.0`；npm 记录的 gitHead = `7bf5a5b`）。gitee 与 GitHub 镜像的 `main` 都是 `7bf5a5b`，tag `v0.2.0`（附注对象 `df2426c`）指向它、两端都有；GitHub Release「CesiumGPU v0.2.0」已创建，Gitee 发行版由 owner 在网页上创建。
- 历史重写：发布前已用 `git filter-repo` 重写历史、清除旧字形目录，提交号整体变化——`v0.2.0` = `7bf5a5b`、`v0.1.0` = `2604b7f`，重写前的旧提交号作废。
- npm 占位版本：版本列表里会看到 `0.0.0-stage`，这是 npm 对令牌发布做发布期扫描 / 暂存时放的公开占位版本（只有 package.json 和占位 README，不含代码），不是发布内容，不要当作异常。
- 文档与下一版：`README.en.md` 已改为已发布状态；[CHANGELOG.md](../CHANGELOG.md) 的 `[0.2.0] - 2026-12-25` 段已定格，下一版的改动记入新的 `[Unreleased]`，按下面的步骤发布。

---

## 0. 角色与约束

| 项 | 说明 |
|---|---|
| 主仓 | gitee（remote `gitee`，`main` 分支）；GitHub（remote `origin`）是只读镜像 |
| 环境 | Node.js ≥ 20；`npm run smoke:lib` 需要 **Node ≥ 22**（依赖全局 `WebSocket`）且本机有 Chrome / Edge |
| npm registry | 发布只能打官方 `https://registry.npmjs.org`。国内常用的 `https://registry.npmmirror.com` 是**只读镜像**，不提供发布能力——registry 指向它时 `npm publish` 发不出去，`npm whoami` 也不反映官方 registry 的登录态（2026-12-24 本机实测：默认 registry 是 npmmirror、`whoami` 报未登录） |
| 凭据 | npm 发布走 owner 账号 + 2FA；GitHub 推送走 owner 本机 git 凭据（Git Credential Manager 或 PAT）；都不写入仓库 |
| 发布范围 | 只发布 `package.json` 的 `files` 白名单：`dist-lib/`（含 `cesiumgpu.es.mjs`、`cesiumgpu.umd.js`、类型声明、assets 下的 Draco wasm 与 worker 脚本）与 `LICENSE` / `NOTICE` / `CREDITS.md` / `README.md`。`public/` 演示素材（含 `mapbox_glyphs/` 的 SDF 字形与其随附许可文本）**不进 npm 包**，只随仓库 / 镜像分发 |

ESM 产物已改名为 `dist-lib/cesiumgpu.es.mjs`（`package.json` 的 `module` 与 `exports["."].import` 均指向它），因此 Node ≥ 20 可直接原生 `import 'cesiumgpu'`；CommonJS `require('cesiumgpu')` 走 UMD `dist-lib/cesiumgpu.umd.js`；浏览器与打包器走 `exports.import`。消费矩阵见 [CHANGELOG.md](../CHANGELOG.md) 的 Changed 条目。

---

## 1. 第 1 步：干净树全量验证

在工作树干净、位于 `main` 且已与 gitee 同步时（版本号与 CHANGELOG 的改动若在分支上完成，先合入 `main` 再做本步），逐条运行并确认全部通过：

```bash
npm ci
node scripts/gate.mjs
npm run build:lib && node scripts/check-pack.mjs
npm run smoke:lib
npm run release:check
node scripts/docs-check.mjs --strict
```

- `scripts/gate.mjs`：七步门禁（typecheck / lint / import-boundaries / docs-check / api-surface 报告 / typedoc / vitest）。
- `scripts/check-pack.mjs`：`npm pack --dry-run --json` 核对包清单，必须包含 `dist-lib/cesiumgpu.es.mjs`、`dist-lib/cesiumgpu.umd.js`、`dist-lib/types/index.d.ts`、LICENSE / NOTICE / CREDITS.md 与 dist-lib 资产，且不含 `public/`、`src/`、`tests/`、`scripts/`、`docs/` 与任何 `.map`。
- `npm run smoke:lib`：消费者视角 9 项冒烟（含新增的 `esmNode`：Node 原生 `import()` 产物并断言 11 个关键符号与 `Viewer` 为函数；以及 `esmBrowser` / `umdBrowser` / Draco wasm 等）。结果写 `.omc/tmp/consumer-smoke/result.json`，要求 `pass === true`；该步骤默认会重建 `dist-lib/`，并发实例只能有一个带构建或使用 `--no-build`。
- `npm run release:check`：**发布前一致性门禁**（`scripts/release-check.mjs`，只读、不联网、不构建、不发布，不进 CI）。任一项失败退出码 1：
  - R0 工作树干净——发布内容必须等于提交内容；
  - R1 `package.json` / `package-lock.json` / `CHANGELOG.md` 三处版本一致：CHANGELOG 有带合法日期的 `## [<version>] - YYYY-MM-DD` 段且是文件里最高的版本段，`## [Unreleased]` 是空模板；
  - R2 tag 一致性：没有比当前版本更高的 tag、上一个 tag 是 HEAD 的祖先；`v<version>` 尚不存在时给出提示，已存在时必须指向 HEAD；
  - R3 复用 `scripts/check-pack.mjs` 跑 `npm pack --dry-run` 的包清单断言（需要先有 `dist-lib/`，缺了会提示先构建）。
- `node scripts/docs-check.mjs --strict`：文档一致性（链接、锚点、`npm run <name>` 是否存在、仓库路径是否存在）。
- 若在发布前修改过 `src/index.ts` 导出，需先按 [CONTRIBUTING.md](../CONTRIBUTING.md) 重新生成 API 基线（`npm run api:snapshot`），并确保 `npm run api:report` 无意外差异。
- **README.en 能力表与导出基线人工核对**：`README.en.md` 的 Highlights 表（Entity 13 类 graphics、`GeoJsonDataSource` / `CzmlDataSource` / `KmlDataSource`、XYZ / WMS / WMTS / TMS / ArcGIS MapServer / Bing 影像 provider 等）必须与 `src/index.ts` 的实际导出一致，不得出现「in development / not yet」类过时表述（Project status 行已是已发布状态，不设例外）。核对命令（第一条期望每项都有命中，第二条期望无输出）：

  ```bash
  git grep -n -e 'CzmlDataSource' -e 'KmlDataSource' -e 'GeoJsonDataSource' -e 'TmsImageryProvider' \
    -e 'ArcGisMapServerImageryProvider' -e 'BingMapsImageryProvider' -e 'WmtsImageryProvider' src/index.ts
  git grep -n -i -e 'not yet' -e 'in development' README.en.md   # 期望无输出（退出码 1）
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

1. 按 SemVer 定版本号：`0.x` 预发布系列里，新增向后兼容的公开选项 / 方法升 **minor**（本次 `0.1.0 → 0.2.0`），只修缺陷升 **patch**。
2. 三处同步：在干净树执行 `npm version <版本号> --no-git-tag-version`，它同时改 `package.json` 的 `version` 与 `package-lock.json` 的 `version` / `packages[""].version`。`--no-git-tag-version` 阻止 npm 自动提交、打 tag——提交与 tag 统一在第 3 步由 owner 手动完成。
3. [CHANGELOG.md](../CHANGELOG.md)：把 `## [Unreleased]` 下的条目移入新的 `## [<版本号>] - YYYY-MM-DD` 段（按 Added / Changed / Fixed / Removed 分类归纳，只写已验证的内容），顶部保留空的 `[Unreleased]` 模板。日期写**实际发布当天**——如果定格与发布不在同一天，打 tag 前把这一行改成实际发布日。
4. 其它写死版本号的地方同步：`README.en.md` 的 Project status。
5. 发布后不再改该版本段，新增改动进新的 `[Unreleased]`。

---

## 3. 第 3 步：提交、打 tag、推主仓

发布提交（含 `package.json` 版本与 CHANGELOG 定格）必须已在 gitee `main` 上：

```bash
git status                                    # 必须干净
git tag -l                                    # 清掉误打的本地 tag：--tags 会把所有本地 tag 都推上去
git tag -a v0.2.0 -m "CesiumGPU v0.2.0"       # 附注 tag，打在发布提交上
git push gitee main --tags
git ls-remote gitee 'refs/tags/v0.2.0^{}'    # 应指向发布提交
npm run release:check                         # 现在应显示「tag v0.2.0 指向 HEAD」
```

- 后续版本沿用同一流程，tag 命名为 `vX.Y.Z`。
- 若版本号与 CHANGELOG 的改动已在更早的提交里，只需补 `git tag -a` 与 `git push gitee main --tags`。
- GitHub 镜像同步脚本要求 `HEAD === gitee/main`，所以先推主仓再同步镜像。
- 确认 gitee 仓可被匿名 clone（**公开仓**）；若是私有仓或匿名 clone 报 `could not read Username for 'https://gitee.com'`，需在 GitHub 镜像仓配置 `GITEE_USERNAME` / `GITEE_TOKEN` 两个 Actions Secret（见 `.github/workflows/mirror-sync.yml` 顶部注释）。

---

## 4. 第 4 步：npm 发布（owner 账号 / 2FA）

1. **registry 指回官方**。先看当前值，不是官方源就切回来：

   ```bash
   npm config get registry                               # 期望 https://registry.npmjs.org/
   npm config set registry https://registry.npmjs.org/   # 若是 npmmirror 等只读镜像
   ```

   也可以不动全局配置，给每条 npm 命令带 `--registry https://registry.npmjs.org`（下面的命令都带着，两种做法二选一即可）。

2. **登录与权限**（首次发布 `cesiumgpu` 由 owner 执行）：

   ```bash
   npm whoami --registry https://registry.npmjs.org   # 期望打印账号名；401 = 未登录或令牌已失效
   npm login --registry https://registry.npmjs.org    # 浏览器登录 + 2FA
   npm view cesiumgpu@<新版本号> version --registry https://registry.npmjs.org   # 期望 404：这个版本号还没发布过
   ```

3. **预演**，核对包名、版本、文件名与包内容（应看到 `dist-lib/cesiumgpu.es.mjs`，且不含 `.map` 与 `public/`）：

   ```bash
   npm publish --dry-run --access public --registry https://registry.npmjs.org
   ```

4. **正式发布**（`prepublishOnly` 会先执行 `npm run build:lib`，请确保当前 Node ≥ 20、依赖为 `npm ci` 状态；账号开了 2FA 时按提示输入一次性验证码，或带 `--otp=<验证码>`）：

   ```bash
   npm publish --access public --registry https://registry.npmjs.org
   ```

   `cesiumgpu` 是非 scoped 包名，默认就是公开的；`--access public` 是显式声明——日后若改成 scoped 包 `@scope/cesiumgpu`，没有它会按 restricted 发布而失败。

5. **发布后核对**（在一个临时空目录里）：

   ```bash
   npm view cesiumgpu version dist.tarball --registry https://registry.npmjs.org   # 期望 0.2.0
   npm init -y && npm install cesiumgpu --registry https://registry.npmjs.org
   node -e "import('cesiumgpu').then(m => console.log('esm', typeof m.Viewer))"
   node -e "console.log('cjs', typeof require('cesiumgpu').Viewer)"
   ```

   期望两条命令都打印 `function`。若 `import('cesiumgpu')` 失败，优先核对包内是否有 `dist-lib/cesiumgpu.es.mjs` 以及 `exports["."].import` 是否指向它。

> npm 对已发布版本的回滚有限（公开包发布超过宽限期后不能直接 unpublish）：发现问题应尽快发布补丁版本（如 `0.2.1`），或对旧版本 `npm deprecate` 并在 CHANGELOG 说明，不要试图篡改已发布内容。npm 不允许同一版本重复发布——打完 tag 又有新提交时，升版本号重走第 2 步起的全流程（`npm run release:check` 的 R2c 会拦住这种情况）。

---

## 5. 第 5 步：GitHub / Gitee Release 与镜像同步

1. **准备 Release 说明**：正文取 CHANGELOG 的 `[0.2.0]` 段。在仓库根目录执行下面的命令，把说明提取到一个**仓库外**的临时文件（下面的 `/path/to/` 换成任意仓库外目录；不要留在工作树里）：

   ```bash
   awk '/^## \[0\.2\.0\]/{f=1} f && /^## \[0\.1\.0\]/{exit} f' CHANGELOG.md > /path/to/release-notes-0.2.0.md
   ```

2. **同步 GitHub 镜像**（tag 必须先出现在 GitHub，GitHub Release 才选得到它）。镜像可能落后：本次发布准备期间（2026-12-24）实测 GitHub `main` 曾停在 `dd523fe`（比 gitee `main` 少 1 个提交），之后经再次同步才追平——定时同步（UTC 03:17）与手动触发都可能滞后，发布后请手动同步一次并确认成功（run 结论 success、`origin/main` 等于发布提交）。两种做法任选：
   - **本地脚本**：

     ```bash
     node scripts/sync-github.mjs --dry-run
     node scripts/sync-github.mjs
     ```

     `scripts/sync-github.mjs` 会依次校验：工作树干净、`HEAD === gitee/main`、`origin` 指向 `github.com`、本地存在 `origin/main`；通过后打印 `git log origin/main..HEAD --oneline` 并执行 `git push origin HEAD:main --tags`。`--dry-run` 只校验并打印将执行的命令，不联网、不推送；任何预检失败都不推送并以退出码 1 结束。
     - 脚本不内嵌凭据：推送依赖本机 git 已配置的凭据（Git Credential Manager 或返回 PAT 的 credential helper）。
     - 若 `origin` 使用了 gh-proxy 前缀导致预检不过或凭据不匹配，可临时 `git remote set-url origin https://github.com/<owner>/<repo>.git` 直连，推完再改回。
   - **GitHub Actions 手动触发**：镜像仓 Actions → **Mirror Sync (gitee -> GitHub)** → Run workflow（`workflow_dispatch`）。它 `git clone --mirror` gitee 主仓后 `git push --mirror` 到镜像仓（含 tags，剔除 `refs/pull/*`），用仓库自带的 `GITHUB_TOKEN`（`permissions: contents: write`）。
     - gitee 仓公开时走匿名 clone；要求登录时在镜像仓配 `GITEE_USERNAME` / `GITEE_TOKEN` 两个 Secret，凭据经 `git -c http.extraHeader` 传递，不拼进 URL、不打印到日志。scheme 必须是首字母大写的 `Basic`——Gitee 会无视小写的 `basic` 并按匿名请求回 401（该修复 `dd523fe` 已在镜像 `main` 上，2026-12-24 手动运行 success）。
     - 只配了其中一个 Secret 视为配置错误，workflow 直接失败，不会静默退回匿名 clone。
     - **推送成功后自动触发镜像仓 CI**：镜像 push 用的是 `GITHUB_TOKEN`，它产生的 `push` 事件不会连锁触发其它 workflow（`workflow_dispatch` 是例外），所以 `mirror-sync.yml` 在推送成功的下一步用同一个 `GITHUB_TOKEN`（顶层另声明 `permissions: actions: write`）执行 `gh workflow run ci.yml --ref main`，让 [ci.yml](../.github/workflows/ci.yml) 的 `check` 在刚同步到镜像 `main` 的提交上实跑一遍；推送失败（重试 3 次仍失败）时不触发。同步后在镜像仓 Actions → **CI** 确认有一次 `workflow_dispatch` 事件、跑在该提交上的 `check` 运行；[ci.yml](../.github/workflows/ci.yml) 也支持在 Actions → **CI** → Run workflow 手动触发。
   - 同步后核对：

     ```bash
     git fetch origin --tags
     git rev-parse origin/main "v0.2.0^{commit}"   # 两者都应是发布提交
     ```

   - 镜像推送是强制镜像语义（`--mirror`）：GitHub 侧独有的提交或分支会被 gitee 状态覆盖 / 删除，不要在 GitHub 镜像仓直接提交或建长期分支。
3. **GitHub Release**：标签 `v0.2.0`、标题 `CesiumGPU v0.2.0`、正文用上一步的说明文件。有 `gh` 时：

   ```bash
   gh release create v0.2.0 --repo jiangyj545/CesiumGPU --title "CesiumGPU v0.2.0" --notes-file /path/to/release-notes-0.2.0.md
   ```

   没有就在网页 Releases → Draft a new release 选同一个 tag。可选附件：`npm pack` 生成的 `cesiumgpu-0.2.0.tgz`（`v0.1.0` 的 Release 没有附件）。
4. **Gitee Release**：网页「发行版 → 创建发行版」，选已推送的 tag `v0.2.0`、标题与正文同上。gitee 的 Release 列表匿名 API 查不到（返回 `Not Found Project`），需登录后操作与核对。
5. **文档站需手动触发**：GitHub 不会用 `GITHUB_TOKEN` 产生的 push 去触发其它 workflow，所以镜像同步后，由 `push` 触发的 [pages.yml](../.github/workflows/pages.yml) **不会自动运行**（`ci.yml` 是例外：由 `mirror-sync.yml` 在推送成功后显式触发，见第 2 点）。请到 GitHub 仓 Actions → Pages → Run workflow（`workflow_dispatch`，选 `main`）发布 / 更新文档站；文档未变化时可以跳过。
6. **发布后验证**（只读）：

   ```bash
   npm view cesiumgpu version dist.tarball --registry https://registry.npmjs.org   # 期望 0.2.0 与 cesiumgpu-0.2.0.tgz
   git ls-remote gitee 'refs/tags/v0.2.0^{}'    # 期望指向发布提交
   git ls-remote origin 'refs/tags/v0.2.0^{}'   # 镜像同步后应与 gitee 的一致
   npm run release:check                        # 期望「tag v0.2.0 指向 HEAD」且整体通过
   ```

---

## 6. Owner 专属事项（仓库与脚本无法代劳）

- npm 账号登录、2FA / OTP 与包名 `cesiumgpu` 的首次发布；
- git tag / GitHub Release / Gitee Release 的实际创建与发布；
- GitHub 镜像仓的 Actions 写权限确认、首次 bootstrap 与（如需）gitee 私有仓时的 secrets；
- GitHub Pages / 文档站的开启（如后续启用）；
- gitee issues、`SECURITY.md` 联系渠道、`CREDITS.md` 待确认清单处置（含 #10 `Open Sans Regular` 字形的来源 / 版本）、天地图 token 轮换、Firefox / Safari 真机实测与外部试点运营。

---

## 7. 常见失败与处理

| 现象 | 原因 | 处理 |
|---|---|---|
| `npm run release:check` 报 R0 工作树不干净 | 有未提交 / 未跟踪的改动 | 先提交或清理，发布内容必须等于提交内容 |
| `release:check` 报 R1b lock 不同步 | 手改了 `package.json`，没同步 `package-lock.json` | 在干净树执行 `npm version <版本号> --no-git-tag-version` |
| `release:check` 报 R1c / R1d | CHANGELOG 没有带日期的 `[<版本号>]` 段，或 `[Unreleased]` 里还有条目 | 按第 2 步定格后重跑 |
| `release:check` 报 R2a / R2b / R2c | 已有更高的 tag、当前分支不是从上一个 tag 延伸、`v<版本号>` 不在 HEAD | 升版本号或回到正确的分支；打完 tag 又有提交时不能复用同一版本 |
| `release:check` 报 R3 | `dist-lib/` 没构建，或 check-pack 断言失败 | `npm run build:lib` 后重跑；仍失败按下面 check-pack 一行处理 |
| check-pack 报缺 `dist-lib/cesiumgpu.es.mjs` | 旧产物仍是 `.es.js` 或未重新构建 | 重跑 `npm run build:lib` 后再 `node scripts/check-pack.mjs` |
| `smoke:lib` 的 `esmNode` 失败 | 产物名未更新为 `.mjs`，或模块顶层引入 DOM 硬依赖 | 核对 `vite.lib.config.ts` 的 `fileName` 与构建日志；查看 `result.json` 的 `details.esmNode.error` |
| `npm whoami` 返回 401，或 publish 报 `E401` | 未登录 / 令牌已失效，或带着失效的旧 token | `npm login --registry https://registry.npmjs.org` 后重试 |
| `npm publish` 报 `E403` / `E404`，报错 URL 里是 npmmirror | registry 指向只读镜像 | `npm config set registry https://registry.npmjs.org/`，或每条命令带 `--registry https://registry.npmjs.org` |
| `npm publish` 报 `EOTP` | 账号开了 2FA 而当前不是交互终端 | `npm publish --otp=<验证码> …` |
| `sync-github.mjs` 报工作树不干净 | 有未提交或未跟踪文件 | 先提交 / 清理；发布相关改动应已进入 gitee main |
| `sync-github.mjs` 报 HEAD 与 gitee/main 不一致 | 提交尚未推到主仓或本地 gitee/main 引用陈旧 | 先 `git push gitee main --tags`（必要时 `git fetch gitee`） |
| `sync-github.mjs` 推送失败提示凭据 | 本机缺少免交互 GitHub 凭据 | 见脚本输出的凭据指引；确认后可先手动 `git push origin` 验证一次 |
| `sync-github.mjs` 报 non-fast-forward | GitHub 镜像被直接推送或与 gitee 分叉 | 先 `git fetch origin` 核对镜像差异，不要强推 gitee 主仓 |
| GitHub Release 页面选不到 `v0.2.0` | 镜像还没把 tag 同步过去 | 先完成第 5 步的镜像同步并确认 run 为 success |
| `npm pack --dry-run` 出现 `.map` 或 `public/` | `package.json` 的 `files` 白名单被改动 | 恢复 `files` 与 `!dist-lib/**/*.map` 排除项；`tests/build/packageManifest.spec.ts` 与 `scripts/check-pack.mjs` 会守卫 |

更多贡献与门禁说明见 [CONTRIBUTING.md](../CONTRIBUTING.md)，文档总览见 [docs/guides/README.md](guides/README.md)。
