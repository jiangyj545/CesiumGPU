#!/usr/bin/env node
/**
 * build-docs-site.mjs —— 组装静态文档站产物到 `.docs-site/`（gitignored）。
 *
 * 产物结构：
 *   .docs-site/index.html   落地页（简介、API 参考、指南列表、其他文档、示例说明、许可证）
 *   .docs-site/api/         TypeDoc 生成的 API 参考（从 `docs/api/` 复制）
 *   .docs-site/.nojekyll    告诉 GitHub Pages 不要用 Jekyll 处理（若 docs/api 带则已复制）
 *
 * 步骤：
 *   1. 确保 `docs/api/index.html` 存在；缺失时调用本地 typedoc（`node node_modules/typedoc/bin/typedoc`），
 *      失败则退出码 1（不静默产出半成品）；`--no-typedoc` 可跳过该步（缺失时落地页不链接 API）。
 *   2. 清空并重建输出目录，复制 `docs/api/` 到 `<out>/api/`。
 *   3. 解析 `docs/guides/README.md` 的指南索引表（`| N | [标题](./x.md) | 简介 |`），
 *      生成落地页；指南、README、CHANGELOG 等链接指向仓库代码托管页（blob URL）。
 *
 * 不联网部署：GitHub Pages 由 `.github/workflows/pages.yml` 上传本目录；
 * Gitee Pages 可手动上传同一产物。不做 md→html 渲染器（无新增依赖）。
 *
 * 用法：
 *   node scripts/build-docs-site.mjs [--no-typedoc] [--out <dir>] [--help]
 * 环境变量：
 *   DOCS_SITE_REPO_URL  仓库首页 URL（缺省取 package.json repository.url，去掉 git+ 与 .git）
 *   DOCS_SITE_REF       链接使用的分支/标签（缺省 main）
 * 退出码：0 成功 / 1 构建失败 / 2 内部异常（参数或文件不可读）。
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const API_SRC = path.join(REPO, 'docs', 'api');
const GUIDES_README = path.join(REPO, 'docs', 'guides', 'README.md');
const TYPEDOC = path.join(REPO, 'node_modules', 'typedoc', 'bin', 'typedoc');
const PKG = path.join(REPO, 'package.json');

function usage() {
  return [
    '用法：node scripts/build-docs-site.mjs [--no-typedoc] [--out <dir>] [--help]',
    '',
    '组装静态文档站到 .docs-site/（gitignored）；不联网、不部署。',
    '  --no-typedoc  不调用 typedoc（docs/api 缺失时落地页不链接 API 参考）',
    '  --out <dir>   输出目录（缺省 .docs-site，相对仓库根；必须位于仓库内且不能是仓库根）',
    '  --help        显示本帮助',
    '',
    '环境变量：DOCS_SITE_REPO_URL（缺省取 package.json repository.url）、DOCS_SITE_REF（缺省 main）',
  ].join('\n');
}

const args = process.argv.slice(2);
if (args.includes('--help') || args.includes('-h')) {
  console.log(usage());
  process.exit(0);
}
let skipTypedoc = false;
let outArg = null;
for (let i = 0; i < args.length; i += 1) {
  const a = args[i];
  if (a === '--no-typedoc') skipTypedoc = true;
  else if (a === '--out') {
    outArg = args[i + 1];
    if (!outArg) {
      console.error('[docs-site] --out 需要一个目录参数');
      console.error(usage());
      process.exit(2);
    }
    i += 1;
  } else {
    console.error(`[docs-site] 未知参数：${a}`);
    console.error(usage());
    process.exit(2);
  }
}

const OUT = outArg ? path.resolve(REPO, outArg) : path.join(REPO, '.docs-site');

// `--out` 安全闸：后面会 rm -rf OUT，因此 OUT 必须位于仓库之内且不能是仓库根本身
// （拒绝 OUT === REPO、仓库祖先、盘符根、`..` 逃逸与跨盘符路径）。
{
  const rel = path.relative(REPO, OUT);
  const escapes = path.isAbsolute(rel) || rel === '..' || rel.startsWith(`..${path.sep}`);
  if (rel.length === 0 || escapes) {
    console.error(
      '[docs-site] --out 必须位于仓库目录之内且不能是仓库根本身（该目录会被清空重建）：\n' +
        `  --out 参数：${outArg === null ? '(缺省 .docs-site)' : outArg}\n` +
        `  解析结果：${OUT}\n` +
        `  仓库根：${REPO}`
    );
    process.exit(2);
  }
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function repoBaseUrl() {
  const fromEnv = (process.env.DOCS_SITE_REPO_URL || '').trim();
  if (fromEnv) return fromEnv.replace(/\/+$/, '');
  let url = '';
  try {
    url = String(readJson(PKG).repository?.url ?? '');
  } catch (err) {
    throw new Error(`无法读取 package.json 的 repository.url：${err.message}`);
  }
  url = url.replace(/^git\+/, '').replace(/\.git$/, '').replace(/\/+$/, '');
  if (!url) throw new Error('无法确定仓库 URL：package.json 缺 repository.url，且未设置 DOCS_SITE_REPO_URL');
  return url;
}

function ensureTypedoc() {
  const apiIndex = path.join(API_SRC, 'index.html');
  if (fs.existsSync(apiIndex)) return true;
  if (skipTypedoc) {
    console.warn('[docs-site] docs/api/index.html 不存在且指定了 --no-typedoc：将不包含 API 参考');
    return false;
  }
  if (!fs.existsSync(TYPEDOC)) {
    throw new Error(`找不到 typedoc：${TYPEDOC}（请先 npm ci）`);
  }
  console.log('▶ 生成 API 参考（typedoc → docs/api/）');
  const res = spawnSync(process.execPath, [TYPEDOC], { cwd: REPO, stdio: 'inherit' });
  if (res.status !== 0) {
    throw new Error(`typedoc 失败（退出码 ${res.status ?? '未知'}）`);
  }
  if (!fs.existsSync(apiIndex)) {
    throw new Error('typedoc 结束但 docs/api/index.html 不存在');
  }
  return true;
}

/** 解析指南索引表：`| N | [标题](./file.md) | 简介 |`。 */
function parseGuides() {
  if (!fs.existsSync(GUIDES_README)) {
    throw new Error(`找不到指南索引：${GUIDES_README}`);
  }
  const lines = fs.readFileSync(GUIDES_README, 'utf8').split(/\r?\n/);
  const rowRe = /^\|\s*(\d+)\s*\|\s*\[([^\]]+)\]\(\.\/([^)\s]+)\)\s*\|\s*(.*?)\s*\|\s*$/;
  const guides = [];
  for (const line of lines) {
    const m = rowRe.exec(line);
    if (!m) continue;
    const rel = `docs/guides/${m[3]}`;
    guides.push({
      num: Number(m[1]),
      title: m[2].trim(),
      file: rel,
      desc: m[4].trim(),
      exists: fs.existsSync(path.join(REPO, rel)),
    });
  }
  if (guides.length === 0) {
    throw new Error('docs/guides/README.md 中未解析到指南索引行（表格格式可能已变化）');
  }
  for (const g of guides) {
    if (!g.exists) console.warn(`[docs-site] 警告：指南文件不存在，仍保留链接但请核对：${g.file}`);
  }
  return guides.sort((a, b) => a.num - b.num);
}

function copyDir(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  let count = 0;
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name);
    const d = path.join(dest, entry.name);
    if (entry.isDirectory()) count += copyDir(s, d);
    else if (entry.isFile()) {
      fs.copyFileSync(s, d);
      count += 1;
    }
  }
  return count;
}

function renderIndex({ repoUrl, ref, guides, hasApi }) {
  const blob = (p) => `${repoUrl}/blob/${encodeURIComponent(ref)}/${p.split('/').map(encodeURIComponent).join('/')}`;
  const tree = (p) => `${repoUrl}/tree/${encodeURIComponent(ref)}/${p.split('/').map(encodeURIComponent).join('/')}`;

  const guidesHtml = guides
    .map((g) => `
      <tr>
        <td class="num">${g.num}</td>
        <td><a href="${escapeHtml(blob(g.file))}">${escapeHtml(g.title)}</a></td>
        <td class="desc">${escapeHtml(g.desc)}</td>
      </tr>`)
    .join('');

  const otherDocs = [
    ['CHANGELOG.md', '版本变更记录'],
    ['docs/perf/README.md', '性能基准方法学与报告模板'],
    ['docs/perf/bench-2026-12-19-blackwell.md', '实测性能报告（2026-12-19 · NVIDIA Blackwell / Chrome 158）'],
    ['docs/releasing.md', '发布流程（维护者清单）'],
    ['README.md', '项目说明（中文）'],
    ['README.en.md', '项目说明（English）'],
    ['LICENSE', '许可证（Apache-2.0）'],
    ['NOTICE', '归属声明'],
    ['CREDITS.md', '第三方来源与致谢明细'],
  ]
    .filter(([rel]) => fs.existsSync(path.join(REPO, rel)))
    .map(([rel, label]) => `<li><a href="${escapeHtml(blob(rel))}">${escapeHtml(label)}</a> <span class="path">${escapeHtml(rel)}</span></li>`)
    .join('\n      ');

  const decisionsLink = fs.existsSync(path.join(REPO, 'docs', 'decisions'))
    ? `<li><a href="${escapeHtml(tree('docs/decisions'))}">设计决策（ADR）</a> <span class="path">docs/decisions/</span></li>`
    : '';

  const apiHtml = hasApi
    ? `<p><a class="primary" href="./api/index.html">进入 API 参考（TypeDoc）</a></p>
    <p class="hint">由 <code>npm run docs:api</code> 从 <code>src/index.ts</code> 生成；当前页链接为仓库代码托管页上的 Markdown 原文。</p>`
    : `<p class="hint">本次构建未包含 API 参考（<code>docs/api/index.html</code> 缺失）。运行 <code>npm run docs:api</code> 后重新构建即可。</p>`;

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CesiumGPU 文档站</title>
  <style>
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: #05080d; color: #d8e0e8; }
    body {
      font: 15px/1.75 system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      padding: 40px 24px 64px;
    }
    .wrap { max-width: 960px; margin: 0 auto; }
    h1 { font-size: 30px; margin: 0 0 8px; color: #fff; letter-spacing: 1px; }
    h1 .accent { color: #5cd8ff; }
    h2 { font-size: 18px; color: #8ee6ff; margin: 36px 0 12px; padding-left: 10px; border-left: 3px solid #5cd8ff; }
    p { color: #b9c6d2; }
    a { color: #5cd8ff; text-decoration: none; }
    a:hover { text-decoration: underline; }
    a.primary {
      display: inline-block; padding: 9px 18px; border-radius: 6px;
      color: #05121c; background: #5cd8ff; font-weight: 600;
    }
    a.primary:hover { text-decoration: none; background: #8ee6ff; }
    .hint { color: #7a8a99; font-size: 13px; }
    .badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 24px; }
    .badge {
      font: 12px/1 Consolas, Monaco, monospace; color: #8ee6ff;
      background: rgba(92, 207, 255, 0.1); border: 1px solid rgba(92, 207, 255, 0.35);
      border-radius: 20px; padding: 5px 12px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
    th, td { text-align: left; padding: 9px 12px; border-bottom: 1px solid rgba(255, 255, 255, 0.08); vertical-align: top; }
    th { color: #8ee6ff; background: rgba(92, 207, 255, 0.08); font-weight: 600; white-space: nowrap; }
    td.num { color: #667; font: 12px/1.9 Consolas, Monaco, monospace; white-space: nowrap; }
    td.desc { color: #9ab; }
    ul { padding-left: 22px; }
    li { margin: 6px 0; }
    .path { color: #667; font: 12px/1.6 Consolas, Monaco, monospace; margin-left: 6px; }
    code { font: 12.5px/1.6 Consolas, Monaco, monospace; color: #8ee6ff; }
    footer { margin-top: 48px; color: #556; font-size: 12px; text-align: center; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>CesiumGPU <span class="accent">文档站</span></h1>
    <p>仿 Cesium API 的 WebGPU 三维地球渲染引擎（独立实现，不含 CesiumJS 源码、不依赖 CesiumJS）。</p>
    <div class="badges">
      <span class="badge">WebGPU / WGSL</span>
      <span class="badge">TypeScript</span>
      <span class="badge">Apache-2.0</span>
    </div>

    <h2>API 参考</h2>
    ${apiHtml}

    <h2>指南（${guides.length} 篇）</h2>
    <p class="hint">指南原文以 Markdown 维护在仓库中；下方链接指向 <code>${escapeHtml(ref)}</code> 分支。</p>
    <table>
      <thead><tr><th>#</th><th>指南</th><th>简介</th></tr></thead>
      <tbody>${guidesHtml}
      </tbody>
    </table>

    <h2>其他文档</h2>
    <ul>
      ${decisionsLink}
      ${otherDocs}
    </ul>

    <h2>示例与 Playground</h2>
    <p>示例页（140+ 个）与轻量交互式 Playground 由本地开发服务器提供，不随本静态站点发布：</p>
    <p><code>npm run dev</code> 后访问 <code>http://localhost:3000/examples/</code> 与 <code>http://localhost:3000/examples/playground.html</code>（Playground 依赖 <code>/src/index.ts</code>，仅 dev server 可用）。</p>

    <h2>许可证</h2>
    <p>本项目以 <a href="${escapeHtml(blob('LICENSE'))}">Apache-2.0</a> 许可发布；第三方归属见 <a href="${escapeHtml(blob('NOTICE'))}">NOTICE</a> 与 <a href="${escapeHtml(blob('CREDITS.md'))}">CREDITS.md</a>。</p>

    <footer>CesiumGPU — WebGPU 3D Earth Engine · 静态文档站由 scripts/build-docs-site.mjs 生成</footer>
  </div>
</body>
</html>
`;
}

try {
  const repoUrl = repoBaseUrl();
  const ref = (process.env.DOCS_SITE_REF || 'main').trim() || 'main';
  const hasApi = ensureTypedoc();
  const guides = parseGuides();

  fs.rmSync(OUT, { recursive: true, force: true });
  fs.mkdirSync(OUT, { recursive: true });

  let copied = 0;
  if (hasApi) {
    copied = copyDir(API_SRC, path.join(OUT, 'api'));
    // GitHub Pages：禁用 Jekyll（否则以下划线开头的资源目录会被忽略）
    fs.writeFileSync(path.join(OUT, '.nojekyll'), '');
  }
  fs.writeFileSync(path.join(OUT, 'index.html'), renderIndex({ repoUrl, ref, guides, hasApi }), 'utf8');

  const relOut = path.relative(REPO, OUT) || OUT;
  console.log(`docs-site 构建完成：${relOut}/`);
  console.log(`  仓库链接：${repoUrl}（ref: ${ref}）`);
  console.log(`  指南：${guides.length} 篇；API 文件：${copied ? `${copied} 个（api/）` : '无（未生成 docs/api）'}`);
  console.log(`  落地页：${path.join(relOut, 'index.html')}`);
} catch (err) {
  console.error(`build-docs-site 失败：${(err && err.message) || err}`);
  process.exit(1);
}
