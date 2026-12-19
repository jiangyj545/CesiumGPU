#!/usr/bin/env node
/**
 * sync-github.mjs — 将 gitee 主仓的 main（含 tags）同步推送到 GitHub 镜像仓。
 *
 * 主仓在 gitee（git remote `gitee`），GitHub（git remote `origin`）是镜像：
 * 本地先在 gitee main 上完成提交、验完门禁并打 tag，再运行本脚本把 gitee main 与 tag
 * 推送到 GitHub。脚本不内嵌任何凭据，推送走本机 git 已配置的凭据方式（Git Credential
 * Manager / PAT；缺失时 git 不交互阻塞，本脚本打印配置指引并退出 1）。
 *
 * 校验与动作（顺序固定，任一校验失败则不推送并退出 1）：
 *   1. 工作树干净（`git status --porcelain` 为空；含未跟踪文件）；
 *   2. `HEAD === gitee/main`（两者 commit 相同）；
 *   3. `origin` 存在且指向 github.com；
 *   4. `origin/main` 存在，打印 `git log origin/main..HEAD --oneline` 供核对；
 *   5. `git push origin HEAD:main --tags`。
 *
 * 用法：
 *   node scripts/sync-github.mjs            校验通过后推送
 *   node scripts/sync-github.mjs --dry-run  只做校验并打印将执行的命令（不联网、不推送）
 *   node scripts/sync-github.mjs --help
 *
 * 退出码：0 成功（或 --dry-run 校验通过）/ 1 校验或推送失败 / 2 用法错误。
 */
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PUSH_ARGS = ['push', 'origin', 'HEAD:main', '--tags'];

function usage() {
  return [
    '用法：node scripts/sync-github.mjs [--dry-run]',
    '',
    '把 gitee 主仓 main（以及 tags）同步推送到 GitHub 镜像（remote `origin`）。',
    '  --dry-run  只校验并打印将执行的推送命令，不联网、不推送',
    '  --help     显示本帮助',
    '',
    '前置：工作树干净、HEAD === gitee/main、origin 指向 github.com、本地有 origin/main。',
  ].join('\n');
}

const args = process.argv.slice(2);
if (args.includes('--help') || args.includes('-h')) {
  console.log(usage());
  process.exit(0);
}
const unknown = args.filter((a) => a !== '--dry-run');
if (unknown.length > 0) {
  console.error(`[sync-github] 未知参数：${unknown.join(' ')}`);
  console.error(usage());
  process.exit(2);
}
const DRY_RUN = args.includes('--dry-run');

/** 运行 git（禁止交互式凭据询问，缺凭据快速失败）。 */
function git(argv, timeoutMs = 60000) {
  const res = spawnSync('git', argv, {
    cwd: REPO,
    encoding: 'utf8',
    windowsHide: true,
    timeout: timeoutMs,
    env: { ...process.env, GIT_TERMINAL_PROMPT: '0' },
  });
  if (res.error) return { ok: false, status: null, stdout: '', stderr: String(res.error.message || res.error) };
  return {
    ok: res.status === 0,
    status: res.status,
    stdout: (res.stdout || '').trim(),
    stderr: (res.stderr || '').trim(),
  };
}

let failed = 0;
const fail = (title, detail, fix) => {
  failed += 1;
  console.error(`✗ ${title}`);
  if (detail) console.error(`  ${detail.split(/\r?\n/).slice(0, 12).join('\n  ')}`);
  if (fix) console.error(`  修复：${fix}`);
};
const pass = (title, detail = '') => console.log(`✓ ${title}${detail ? `：${detail}` : ''}`);

console.log(`[sync-github] 仓库：${REPO}${DRY_RUN ? '（--dry-run：只校验与打印，不推送）' : ''}`);

const top = git(['rev-parse', '--show-toplevel']);
if (!top.ok) {
  console.error(`[sync-github] 无法定位 git 仓库：${top.stderr || top.stdout}`);
  process.exit(1);
}

// 1. 工作树干净
const status = git(['status', '--porcelain']);
if (!status.ok) fail('读取工作树状态失败', status.stderr);
else if (status.stdout !== '') {
  fail('工作树不干净（含未提交或未跟踪改动）', status.stdout, '先提交或清理改动（`git status`），再运行本脚本');
} else pass('工作树干净');

// 2. HEAD === gitee/main
const head = git(['rev-parse', 'HEAD']);
const giteeMain = git(['rev-parse', '--verify', 'gitee/main']);
if (!head.ok) fail('无法解析 HEAD', head.stderr);
if (!giteeMain.ok) {
  fail('本地没有 gitee/main 引用', giteeMain.stderr, '先运行 `git fetch gitee`（主仓远端名应为 gitee）');
}
if (head.ok && giteeMain.ok) {
  if (head.stdout === giteeMain.stdout) pass('HEAD === gitee/main', head.stdout.slice(0, 12));
  else {
    fail(
      'HEAD 与 gitee/main 不一致',
      `HEAD=${head.stdout.slice(0, 12)}  gitee/main=${giteeMain.stdout.slice(0, 12)}`,
      '先把提交推到主仓（`git push gitee main --tags`）并确认 gitee/main 指向本提交',
    );
  }
}

// 3. origin 指向 GitHub
const originUrl = git(['remote', 'get-url', 'origin']);
if (!originUrl.ok) {
  fail('缺少 origin 远端', originUrl.stderr, 'git remote add origin https://github.com/<owner>/<repo>.git');
} else if (!/github\.com/i.test(originUrl.stdout)) {
  fail('origin 不指向 github.com', originUrl.stdout, 'git remote set-url origin https://github.com/<owner>/<repo>.git');
} else pass('origin 指向 GitHub 镜像', originUrl.stdout);

// 4. origin/main..HEAD 待同步提交列表
const originMain = git(['rev-parse', '--verify', 'origin/main']);
if (!originMain.ok) {
  fail('本地没有 origin/main 引用', originMain.stderr, '先运行 `git fetch origin` 获取镜像仓最新状态');
} else {
  const log = git(['log', '--oneline', 'origin/main..HEAD']);
  if (!log.ok) fail('读取 origin/main..HEAD 失败', log.stderr);
  else {
    const ahead = log.stdout ? log.stdout.split(/\r?\n/) : [];
    if (ahead.length === 0) pass('origin/main..HEAD 无新提交（可能仅需推送 tag）');
    else {
      pass(`origin/main..HEAD 共 ${ahead.length} 个提交待同步`);
      for (const line of ahead) console.log(`    ${line}`);
    }
  }
}

const tagsAtHead = git(['tag', '--points-at', 'HEAD']);
if (tagsAtHead.ok && tagsAtHead.stdout) {
  pass('HEAD 上的 tag（将随 --tags 推送）', tagsAtHead.stdout.split(/\r?\n/).join(', '));
}

if (failed > 0) {
  console.error(`\n[sync-github] 预检失败 ${failed} 项，未推送。`);
  process.exit(1);
}

if (DRY_RUN) {
  console.log('\n[sync-github] --dry-run：校验全部通过，未推送。真实推送将执行：');
  console.log(`  git ${PUSH_ARGS.join(' ')}`);
  process.exit(0);
}

console.log(`\n[sync-github] 推送中：git ${PUSH_ARGS.join(' ')}`);
const push = git(PUSH_ARGS, 300000);
if (push.ok) {
  const summary = [push.stdout, push.stderr].filter(Boolean).join('\n');
  console.log(summary || '（git push 无输出）');
  console.log('[sync-github] 完成：gitee main 与 tags 已推送到 GitHub 镜像。');
  process.exit(0);
}

const err = push.stderr || push.stdout;
console.error('[sync-github] 推送失败：');
console.error(err.split(/\r?\n/).slice(0, 20).join('\n'));
if (/Authentication failed|could not read Username|terminal prompts disabled|403|401|Invalid username|Permission denied|fatal: unable to access/i.test(err)) {
  console.error('凭据提示：本脚本不内嵌凭据，需本机 git 能免交互推送 origin。');
  console.error('  - 方式 A：Git Credential Manager 已登录并存储过 GitHub 凭据（先手动 `git push origin` 成功一次即可）；');
  console.error('  - 方式 B：配置可无人值守返回 GitHub PAT 的 credential helper 或 GIT_ASKPASS 环境变量；');
  console.error('  - 若 origin 地址是 gh-proxy 前缀导致凭据不匹配，可改为直连：git remote set-url origin https://github.com/<owner>/<repo>.git');
} else if (/non-fast-forward|rejected|fetch first/i.test(err)) {
  console.error('镜像分叉提示：GitHub 镜像不应接收直接推送；先用 `git fetch origin` 核对（不要在 gitee 主仓强推）。');
}
console.error('修复后重新运行：node scripts/sync-github.mjs');
process.exit(1);
