/**
 * args.mjs — bench CLI 参数解析（纯函数，无 I/O；可单测）。
 *
 * 用法：node scripts/bench/run.mjs [选项]
 * 规则：未知参数 / 缺值 / 非法数字一律抛 UsageError（run.mjs 转成退出码 2）。
 * 支持 `--flag value` 与 `--flag=value` 两种写法；`--only` 是 `--scene` 的别名。
 */

export class UsageError extends Error {
  constructor(message) {
    super(message);
    this.name = 'UsageError';
  }
}

export const HELP_TEXT = [
  '用法：node scripts/bench/run.mjs [选项]',
  '',
  '  --list                  列出场景与 requires() 判定（不运行），退出码 0',
  '  --scene a,b             只跑指定场景（别名 --only；未知场景名退出码 2）',
  '  --json                  stdout 只输出 result JSON（过程日志走 stderr）',
  '  --out <dir>             结果目录（缺省 .omc/tmp/bench/<YYYYMMDD-HHMMSS>/）',
  '  --repeat <n>            每场景重复次数（缺省取 budgets.defaults.repeat）',
  '  --warmup <n>            覆写预热帧数（调试）',
  '  --frames <n>            覆写采样帧数（调试）',
  '  --check                 启用预算判定：硬失败 + 指纹匹配时的相对回归与绝对上限',
  '  --require-baseline      机器指纹无基线时由 warning 升级为失败（配合 --check）',
  '  --write-baseline        把本次中位值写入 scripts/bench/baselines.json（需 --repeat >= 3）',
  '  --force                 允许 --write-baseline 在 repeat < 3 时写入，并整体替换当前指纹段',
  '  --update-fixtures       强制重建夹具（传给场景 ctx.args.updateFixtures）',
  '  --keep                  保留成功场景的临时工作目录（缺省清理干净即删）',
  '  --compare <prev.json>    读上次 result.json，report.md 追加逐场景关键指标 delta 表（仅信息展示，不参与预算/退出码）',
  '  --help, -h              显示本帮助',
  '',
  '退出码：0 全部通过（可有 warnings）｜1 场景硬失败或预算/回归失败｜2 用法或内部异常｜3 环境不可用（无浏览器/无 WebGPU adapter）',
].join('\n');

const VALUE_FLAGS = new Map([
  ['--scene', 'scene'],
  ['--only', 'scene'],
  ['--out', 'out'],
  ['--repeat', 'repeat'],
  ['--warmup', 'warmup'],
  ['--frames', 'frames'],
  ['--compare', 'compare'],
]);

const BOOL_FLAGS = new Map([
  ['--list', 'list'],
  ['--json', 'json'],
  ['--check', 'check'],
  ['--write-baseline', 'writeBaseline'],
  ['--force', 'force'],
  ['--require-baseline', 'requireBaseline'],
  ['--update-fixtures', 'updateFixtures'],
  ['--keep', 'keep'],
  ['--help', 'help'],
  ['-h', 'help'],
]);

function parseNonNegInt(raw, flag, { min = 0 } = {}) {
  const text = String(raw ?? '').trim();
  if (!/^\d+$/.test(text)) {
    throw new UsageError(`${flag} 需要非负整数，收到：${JSON.stringify(raw)}`);
  }
  const n = Number(text);
  if (!Number.isSafeInteger(n) || n < min) {
    throw new UsageError(`${flag} 需要 >= ${min} 的整数，收到：${raw}`);
  }
  return n;
}

/**
 * 解析 argv（不含 node / 脚本路径）。
 * @returns {{ scene: string[]|null, list: boolean, json: boolean, out: string|null,
 *   repeat: number|null, warmup: number|null, frames: number|null, compare: string|null, check: boolean,
 *   writeBaseline: boolean, force: boolean, requireBaseline: boolean,
 *   updateFixtures: boolean, keep: boolean, help: boolean }}
 */
export function parseArgs(argv = []) {
  const opts = {
    scene: null,
    list: false,
    json: false,
    out: null,
    repeat: null,
    warmup: null,
    frames: null,
    compare: null,
    check: false,
    writeBaseline: false,
    force: false,
    requireBaseline: false,
    updateFixtures: false,
    keep: false,
    help: false,
  };
  const scenes = [];
  const args = Array.isArray(argv) ? argv : [];
  for (let i = 0; i < args.length; i++) {
    const raw = args[i];
    if (raw === undefined) continue;
    const eq = raw.indexOf('=');
    const name = eq >= 0 && raw.startsWith('--') ? raw.slice(0, eq) : raw;
    const inlineValue = eq >= 0 && raw.startsWith('--') ? raw.slice(eq + 1) : undefined;

    if (BOOL_FLAGS.has(name)) {
      if (inlineValue !== undefined) {
        // --json=false 之类不在契约内：显式拒绝，避免静默当作 true
        throw new UsageError(`${name} 是布尔开关，不接受值：${JSON.stringify(inlineValue)}`);
      }
      opts[BOOL_FLAGS.get(name)] = true;
      continue;
    }
    if (VALUE_FLAGS.has(name)) {
      let value = inlineValue;
      if (value === undefined) {
        if (i + 1 >= args.length) throw new UsageError(`${name} 缺少参数值`);
        value = args[++i];
      }
      const key = VALUE_FLAGS.get(name);
      if (key === 'scene') {
        const names = String(value ?? '').split(',').map((s) => s.trim()).filter(Boolean);
        if (names.length === 0) throw new UsageError(`${name} 需要至少一个场景名（逗号分隔）`);
        scenes.push(...names);
      } else if (key === 'out') {
        if (!String(value ?? '').trim()) throw new UsageError(`${name} 需要非空目录路径`);
        opts.out = String(value);
      } else if (key === 'compare') {
        if (!String(value ?? '').trim()) throw new UsageError(`${name} 需要非空文件路径（上次 result.json）`);
        opts.compare = String(value).trim();
      } else if (key === 'repeat') {
        opts.repeat = parseNonNegInt(value, name, { min: 1 });
      } else if (key === 'warmup') {
        opts.warmup = parseNonNegInt(value, name, { min: 0 });
      } else if (key === 'frames') {
        opts.frames = parseNonNegInt(value, name, { min: 1 });
      }
      continue;
    }
    if (raw.startsWith('-')) throw new UsageError(`未知参数：${raw}`);
    throw new UsageError(`多余的位置参数：${raw}`);
  }
  if (scenes.length > 0) {
    opts.scene = [...new Set(scenes)];
  }
  return opts;
}
