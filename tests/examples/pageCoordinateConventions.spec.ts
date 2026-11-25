import { describe, expect, it } from 'vitest';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

/**
 * 示例页「坐标约定」静态守卫（第 2 弹）。第 1 弹 pageEcefInverse.spec.ts 管的是
 * 「y/z 分量 ÷ ρ」旧逆解，并有意放过了「正变换乘 ρ」——那类遗留由本文件接手。
 *
 * 引擎自 2026-10-22（600f5ef）起 ecefFromLonLatHeight / Camera.resolveDestination
 * 统一为 TRUE WGS84 椭球参数化（x = n·cosφ·cosλ，y = n·cosφ·sinλ，
 * z = n(1−e²)·sinφ）。示例页若仍按旧「线性压扁」约定
 * (cosφcosλ, ρ·cosφsinλ, ρ·sinφ)·(1+h/a) 手写正/反变换，就是纯数值错位：
 *  - R1 球面/压扁纬度反算：`atan2(<p>.z, Math.hypot(<p>.x, <p>.y))`（分量可带
 *    「/ 常量」）——对归一化 ECEF 直接取球面（地心）纬度，比大地纬度最多低
 *    0.19°（≈21 km）；
 *  - R2 旧线性压扁正变换（乘法）：`… * RHO * s`（36/37 页原公式）。与第 1 弹已
 *    禁止的除法形式同源，只是方向相反。常量名大小写不敏感（98 页用的是小写
 *    `rho`，只认大写时漏网，见下方症状）。
 *
 * 另管一类与压扁无关的量纲混用：
 *  - R3 裸位置变量直传 fromCartesian：`fromCartesian(<p>)`。引擎场景里的位置是
 *    归一化 ECEF（地球赤道半径 = 1，米 = 归一化 × EARTH_SCALE），而
 *    `Cartographic.fromCartesian` 约定输入是米制——不报错，但归一化坐标被当成
 *    「离地心 1 m 的点」，大地反算迭代收敛到极点，纬度塌到 ±89.99°（经度不受影响）。
 *
 * 为什么编译器抓不到：页面内联 <script type="module"> 是纯 JS，不在 tsconfig
 * include（src）内；即便过 tsc 也只是 number 之间的乘除、或同为 Cartesian3 的
 * 实参（量纲不在类型里），零类型错误；运行时同样不抛错——编译器与运行时都抓不到，
 * 只有画面「悄悄偏掉」或面板「悄悄显示错数」。
 *
 * 四个真实症状：
 *  - 37_smallScene：航母编队（渤海湾 119.3°E / 38.6°N）模型矩阵平移点大地高
 *    −9,911 m（另北偏 0.165°），被地球挡住，场景全黑；36_modelAnimation 同公式；
 *  - 20_loadKml / 51_trackPolyline：实体/轨迹点用球面纬度反算，相机落点偏
 *    15~19 km；
 *  - 05_draw：绘制记录行纬度显示 89.999°——真值 `116.4025, 39.5006` / `113.4696, 36.7042`，
 *    面板显示 `116.4025, 89.9990` / `113.4696, 89.9989`（纬度错、经度对）；
 *  - 98_flowarrow：页面手写 ll() 是同一条压扁公式，但常量名是小写 `rho`，R2 只认
 *    大写而漏网；三条 flow 线的顶点落在真椭球面以下约 13 km，页面默认机位下全部
 *    不可见（截图里青色 / 品红像素为 0）。
 *
 * 正确写法：正变换 `engine.ecefFromLonLatHeight(lon, lat, h, out)`；逆解用
 * `engine.Cartographic.fromCartesian(new engine.Cartesian3(p.x * S, p.y * S, p.z * S))`
 * （S = engine.Camera.EARTH_SCALE，先换成米制），或 lat = atan2(z, (1−e²)·hypot(x, y))。
 * 与第 1 弹同哲学：宁可漏报，不可误报阻塞 CI——只认上述精确形状：R1 要求属性
 * 访问 .x/.y/.z 且三处同一标识符（不认 [0]/[1]/[2] 下标、裸变量、
 * Math.sqrt(dx²+dy²) 等价写法）；R2 要求常量两侧都是 `*`（不认单侧乘法，如手写
 * ENU 基 `-FLAT_RHO * sLat * sLon`）；R3 要求括号里恰好一个裸标识符（不认
 * `new X(…)`、`a.b`、`f(x)`、多实参、可选链 `?.(`、`fromCartesianPositions(`）。
 * 先剥 HTML 注释 / JS 注释 / 字符串字面量再扫描。
 *
 * 豁免（命中只作为备注列进失败信息、不致红，正则本身不放宽）：
 *  - 97_dashboard.html 是尚未整体迁移的旧「线性压扁世界」孤岛，R1 / R2 / R3 在
 *    该页的命中整页豁免（见 KNOWN_LEGACY_ISLANDS）；
 *  - R3 另有精确到「文件名 + 标识符」的逐条豁免（见 RAW_FROM_CARTESIAN_EXEMPT）。
 */

const EXAMPLES_ROOT = join(__dirname, '../../public/examples');

/** JS 标识符。 */
const IDENT = String.raw`[A-Za-z_$][\w$]*`;
/** 分量后可选的「/ 常量」（撤销压扁的除法；常量可为标识符、数字或 a.b.c 路径）。 */
const DIV_CONST = String.raw`(?:\s*\/\s*[\w$.]+)?`;

/** R1：`atan2( <p>.z [/ 常量] , [Math.]hypot( <p>.x [/ 常量] , <p>.y [/ 常量] ) )`。 */
const OLD_SPHERICAL_LAT_RE = new RegExp(
  String.raw`atan2\s*\(\s*(${IDENT})\s*\.\s*z${DIV_CONST}\s*,\s*(?:Math\s*\.\s*)?hypot\s*\(\s*\1\s*\.\s*x${DIV_CONST}\s*,\s*\1\s*\.\s*y${DIV_CONST}\s*\)`,
  'g',
);

/** 「POLAR_RATIO」任意大小写（JS 正则不支持局部内联 flag，用字符类展开）。 */
const POLAR_RATIO_ANYCASE = String.raw`[Pp][Oo][Ll][Aa][Rr]_[Rr][Aa][Tt][Ii][Oo]`;
/** 「RHO」任意大小写。 */
const RHO_ANYCASE = String.raw`[Rr][Hh][Oo]`;

/** R2：`* <极赤半轴比常量> *`。常量名 = 以 RHO / POLAR_RATIO 结尾的标识符（RHO、
 *  FLAT_RHO、WGS84_POLAR_RATIO），可带 `engine.Camera.` 限定路径。两侧不都是 `*`
 *  的「纯读取」（`const RHO = engine.Camera.WGS84_POLAR_RATIO;`）与 e² 的
 *  `POLAR_RATIO * POLAR_RATIO` 天然不命中。常量名大小写不敏感（2026-11-25：98 页写的
 *  是小写 `rho`，只认大写时漏网）；「两侧都是 `*`」的形状约束不变。 */
const OLD_SQUASH_FORWARD_RE = new RegExp(
  String.raw`\*\s*(?:${IDENT}\s*\.\s*)*[\w$]*(?:${POLAR_RATIO_ANYCASE}|${RHO_ANYCASE})\b\s*\*`,
  'g',
);

/** R3：`fromCartesian( <单个裸标识符> )`——把一个位置变量原样传给
 *  Cartographic.fromCartesian（入参约定米制 ECEF；归一化坐标直传不报错，但纬度
 *  塌到 ±89.99°）。只认括号里恰好一个裸标识符的形状，以下均不命中：`new X(…)`、
 *  `a.b`、`f(x)`、多实参、可选链 `?.(`、`fromCartesianPositions(`；开头的 `\b`
 *  保证 fromCartesian 是完整方法名，而不是别的标识符的尾巴。捕获组 1 = 该标识符。 */
const RAW_FROM_CARTESIAN_RE = new RegExp(
  String.raw`\bfromCartesian\s*\(\s*(${IDENT})\s*\)`,
  'g',
);

/** 抹空一段文本但保留换行（行号对齐）。 */
function blankKeepNewlines(s: string): string {
  return s.replace(/[^\n]/g, ' ');
}

/** 剥 JS 注释并抹空字符串字面量内容（保留换行）。字符串先于注释识别，
 *  'http://x' 才不会被当成行注释起点；字符串里的文本不是代码。简化：不识别
 *  正则字面量与模板插值——误判方向只是漏报，符合「不可误报」哲学。 */
function stripJsCommentsAndStrings(js: string): string {
  let out = '';
  let i = 0;
  while (i < js.length) {
    const c = js[i];
    const start = i;
    if (c === '/' && js[i + 1] === '/') {
      const nl = js.indexOf('\n', i);
      i = nl < 0 ? js.length : nl;
      continue; // 行注释直接丢弃，换行留给下一轮原样输出
    }
    if (c === '/' && js[i + 1] === '*') {
      const end = js.indexOf('*/', i + 2);
      i = end < 0 ? js.length : end + 2;
    } else if (c === '\'' || c === '"' || c === '`') {
      // ' " 止于同行闭合引号；` 模板可跨行；转义字符整体跳过
      i++;
      while (i < js.length && js[i] !== c && (c === '`' || js[i] !== '\n')) {
        i += js[i] === '\\' ? 2 : 1;
      }
      i = Math.min(i + 1, js.length);
    } else {
      out += c;
      i++;
      continue;
    }
    out += blankKeepNewlines(js.slice(start, i));
  }
  return out;
}

/** 一段内联 <script>：剥注释/字符串后的代码（与原文逐行对齐）、首行在文件中的
 *  行号（1 起）、原始各行文本。 */
interface ScriptBody {
  label: string;
  startLine: number;
  code: string;
  rawLines: string[];
}

function toScriptBody(js: string, label: string, startLine = 1): ScriptBody {
  return { label, startLine, code: stripJsCommentsAndStrings(js), rawLines: js.split('\n') };
}

/** 扫描单个示例页 HTML：只看 <script>…</script> 内联内容（外部 src 脚本的
 *  脚本体为空，自然无命中），HTML 注释整段抹空。 */
function extractExampleScripts(html: string, label: string): ScriptBody[] {
  const src = html.replace(/<!--[\s\S]*?-->/g, blankKeepNewlines);
  const scripts: ScriptBody[] = [];
  const re = /<script\b[^>]*>([\s\S]*?)<\/script>/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(src)) !== null) {
    const body = m[1];
    const bodyStart = m.index + m[0].length - body.length - '</script>'.length;
    scripts.push(toScriptBody(body, label, src.slice(0, bodyStart).split('\n').length));
  }
  return scripts;
}

/** 一条命中的结构化信息：脚本 label（页面文件名 / 自检样本名）、真实文件行号
 *  （1 起）、该行原文（已 trim）、正则捕获组（没有捕获组时为空数组）。 */
interface ScriptHit {
  label: string;
  line: number;
  text: string;
  groups: string[];
}

/** 用带 g 标志的 `re` 扫描，返回结构化命中（规则可跨行匹配，行号取匹配起点
 *  所在的真实文件行）。 */
function findScriptHits(scripts: ScriptBody[], re: RegExp): ScriptHit[] {
  const found: ScriptHit[] = [];
  for (const { label, startLine, code, rawLines } of scripts) {
    re.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(code)) !== null) {
      const line = startLine + code.slice(0, m.index).split('\n').length - 1;
      found.push({ label, line, text: rawLines[line - startLine].trim(), groups: m.slice(1) });
    }
  }
  return found;
}

/** 命中报告格式：「label:行号: 行文本」。 */
function formatScriptHit(hit: ScriptHit): string {
  return `${hit.label}:${hit.line}: ${hit.text}`;
}

/** 用带 g 标志的 `re` 扫描，按匹配起点所在真实文件行报告「label:行号: 行文本」。 */
function scanScripts(scripts: ScriptBody[], re: RegExp): string[] {
  return findScriptHits(scripts, re).map(formatScriptHit);
}

/** 已知的「旧线性压扁世界」孤岛（整页豁免，R1 / R2 / R3 共用）：97_dashboard.html 整页按旧
 *  约定联动搭建（flatFromLonLat / flatFromEcef、WindFieldBuilder {flattened:true}、
 *  CityBlockBuilder {flattenedWorld:true}、机标 ENU 基 ×FLAT_RHO、`1500 - flatDropM()`
 *  高度补偿整套联动），只改其中一两行会破坏内部一致性，需专门一轮整体迁移到真椭球。
 *  在此之前该页的命中只作为备注列进失败信息、不致红；正则本身不放宽，其它页照常受管。
 *  该页迁移完成后把文件名从这里删掉（届时若仍有命中会立刻转红）。 */
const KNOWN_LEGACY_ISLANDS = new Set(['97_dashboard.html']);

/** R3 的逐条豁免，精确到「文件名|标识符」——这些变量本身就是米制 ECEF，直传是对的：
 *  - 13_videoOverlay.html | meters：footprintCenterDeg 的上一行
 *    `new engine.Cartesian3(fp.center.x * S, fp.center.y * S, fp.center.z * S)` 已 × EARTH_SCALE。
 *  被放行的命中只列出不致红；同一写法出现在别的页面、或该页换成别的变量名，照常命中。 */
const RAW_FROM_CARTESIAN_EXEMPT = new Set(['13_videoOverlay.html|meters']);

/** 逐条豁免判定：一条命中是否在豁免名单里（只列不致红）。 */
type HitExemptRule = (hit: ScriptHit) => boolean;

/** R3 的逐条豁免规则：按「页面文件名|直传的标识符」查 RAW_FROM_CARTESIAN_EXEMPT。 */
const isRawFromCartesianExempt: HitExemptRule = (hit) =>
  RAW_FROM_CARTESIAN_EXEMPT.has(`${hit.label}|${hit.groups[0]}`);

/** 读取 public/examples 全部页面：[文件名, HTML 文本]。 */
function readAllExamplePages(): Array<[string, string]> {
  return readdirSync(EXAMPLES_ROOT)
    .filter((n) => n.endsWith('.html'))
    .map((name) => [name, readFileSync(join(EXAMPLES_ROOT, name), 'utf8')]);
}

/** 用 `re` 扫描多张页面：受管页面的命中进 hits，豁免的命中进 exempt（只列不致红）。
 *  豁免有两类：整页遗留孤岛（KNOWN_LEGACY_ISLANDS）与规则各自的逐条豁免
 *  （`isExempt`，不传则没有逐条豁免）。 */
function scanPages(
  pages: ReadonlyArray<readonly [string, string]>,
  re: RegExp,
  isExempt: HitExemptRule = () => false,
): { hits: string[]; exempt: string[] } {
  const hits: string[] = [];
  const exempt: string[] = [];
  for (const [name, html] of pages) {
    const pageExempt = KNOWN_LEGACY_ISLANDS.has(name);
    for (const hit of findScriptHits(extractExampleScripts(html, name), re)) {
      (pageExempt || isExempt(hit) ? exempt : hits).push(formatScriptHit(hit));
    }
  }
  return { hits, exempt };
}

/** 主用例断言：受管命中必须为空；豁免的命中附在失败信息里注明（只列不致红）。 */
function expectNoLegacyHits(
  pages: ReadonlyArray<readonly [string, string]>,
  re: RegExp,
  advice: string,
  isExempt: HitExemptRule = () => false,
): void {
  const { hits, exempt } = scanPages(pages, re, isExempt);
  const exemptNote = exempt.length === 0
    ? ''
    : `\n（以下命中已豁免、只列不致红——整页遗留孤岛待整体迁移到真椭球，逐条豁免项的变量本身已是米制：\n${exempt.join('\n')}）`;
  expect(hits, `${advice}：\n${hits.join('\n')}${exemptNote}`).toHaveLength(0);
}

describe('示例页坐标约定守卫（球面纬度反算 / 旧线性压扁正变换 / 裸位置变量直传 fromCartesian；97_dashboard 整页豁免）', () => {
  it('public/examples 全部页面无「球面/压扁纬度反算」旧约定（R1）', () => {
    const pages = readAllExamplePages();
    expect(pages.length).toBeGreaterThan(50); // 采样健全性：示例目录齐全（当前 106 页）
    expectNoLegacyHits(
      pages,
      OLD_SPHERICAL_LAT_RE,
      '球面纬度反算（引擎为 TRUE WGS84 椭球，改用 lat = atan2(z, (1−e²)·hypot(x, y))，参考 92_floodSim lonLatOf / 96_oceanFFT ecefToLonLatHeight）',
    );
  });

  it('public/examples 全部页面无「旧线性压扁正变换」乘法写法（R2）', () => {
    expectNoLegacyHits(
      readAllExamplePages(),
      OLD_SQUASH_FORWARD_RE,
      '旧线性压扁正变换（引擎为 TRUE WGS84 椭球，改用 engine.ecefFromLonLatHeight，参考 36_modelAnimation flatPos / 37_smallScene placeMatrix）',
    );
  });

  it('public/examples 全部页面无「裸位置变量直传 fromCartesian」量纲混用（R3）', () => {
    expectNoLegacyHits(
      readAllExamplePages(),
      RAW_FROM_CARTESIAN_RE,
      '裸位置变量直传 fromCartesian（Cartographic.fromCartesian 入参要求米制 ECEF；归一化坐标须先 × EARTH_SCALE 换成米制：'
        + 'fromCartesian(new engine.Cartesian3(p.x * S, p.y * S, p.z * S))，参考 13_videoOverlay 的 footprintCenterDeg）',
      isRawFromCartesianExempt,
    );
  });

  it('R1 自检：命中球面/压扁纬度反算并给对行号', () => {
    // 85/86 页原写法：单行
    const single = 'lat: (Math.atan2(hit.z, Math.hypot(hit.x, hit.y)) * 180) / Math.PI,';
    expect(scanScripts([toScriptBody(single, '85_old', 74)], OLD_SPHERICAL_LAT_RE))
      .toEqual([`85_old:74: ${single}`]);
    // 97 页原写法：先 / FLAT_RHO 撤销压扁再取球面纬度
    const flat = 'lat: Math.atan2(p.z / FLAT_RHO, Math.hypot(p.x, p.y / FLAT_RHO)) * 180 / Math.PI,';
    expect(scanScripts([toScriptBody(flat, '97_old', 262)], OLD_SPHERICAL_LAT_RE))
      .toEqual([`97_old:262: ${flat}`]);
    // 跨行写法（行号取 atan2 所在行）+ 省略 Math. 前缀 + 任意空白
    const multi = [
      'const lat = Math.atan2(',
      '  p.z,',
      '  hypot( p.x , p.y ),',
      ');',
    ].join('\n');
    expect(scanScripts([toScriptBody(multi, 'multi', 40)], OLD_SPHERICAL_LAT_RE))
      .toEqual(['multi:40: const lat = Math.atan2(']);
  });

  it('R2 自检：命中 36/37/98 页原「线性压扁」公式并给对行号', () => {
    // 36 页修复前 flatPos（真实行号 48–54）
    const old36 = [
      'function flatPos(lon, lat, hMeters) {',
      '  const rad = Math.PI / 180, s = 1 + hMeters / ES;',
      '  return new engine.Cartesian3(',
      '    Math.cos(lat * rad) * Math.cos(lon * rad) * s,',
      '    Math.cos(lat * rad) * Math.sin(lon * rad) * RHO * s,',
      '    Math.sin(lat * rad) * RHO * s);',
      '}',
    ].join('\n');
    expect(scanScripts([toScriptBody(old36, '36_old', 48)], OLD_SQUASH_FORWARD_RE)).toEqual([
      '36_old:52: Math.cos(lat * rad) * Math.sin(lon * rad) * RHO * s,',
      '36_old:53: Math.sin(lat * rad) * RHO * s);',
    ]);
    // 37 页修复前 placeMatrix（真实行号 45–50）：后跟 s * ES
    const old37 = [
      'function placeMatrix(lon, lat, hMeters, headingDeg) {',
      '  const rad = Math.PI / 180, s = 1 + hMeters / ES;',
      '  const ecef = new engine.Cartesian3(',
      '    Math.cos(lat * rad) * Math.cos(lon * rad) * s * ES,',
      '    Math.cos(lat * rad) * Math.sin(lon * rad) * RHO * s * ES,',
      '    Math.sin(lat * rad) * RHO * s * ES);',
    ].join('\n');
    expect(scanScripts([toScriptBody(old37, '37_old', 45)], OLD_SQUASH_FORWARD_RE)).toEqual([
      '37_old:49: Math.cos(lat * rad) * Math.sin(lon * rad) * RHO * s * ES,',
      '37_old:50: Math.sin(lat * rad) * RHO * s * ES);',
    ]);
    // 98 页修复前 ll()（真实行号 15–24）：同一条压扁公式，常量名却是小写 rho——R2 原先
    // 只认大写而漏网（2026-11-25 独立检查 agent 截图发现：三条 flow 线全部不可见）
    const old98 = [
      'function ll(lon, lat, h = 0) {',
      '  const rho = 6356752.3142 / 6378137.0;',
      '  const lr = (lon * Math.PI) / 180, fr = (lat * Math.PI) / 180;',
      '  const k = 1 + h / 6378137.0;',
      '  return new engine.Cartesian3(',
      '    Math.cos(fr) * Math.cos(lr) * k,',
      '    Math.cos(fr) * Math.sin(lr) * rho * k,',
      '    Math.sin(fr) * rho * k,',
      '  );',
      '}',
    ].join('\n');
    expect(scanScripts([toScriptBody(old98, '98_old', 15)], OLD_SQUASH_FORWARD_RE)).toEqual([
      '98_old:21: Math.cos(fr) * Math.sin(lr) * rho * k,',
      '98_old:22: Math.sin(fr) * rho * k,',
    ]);
    // 别名常量（97 页 FLAT_RHO）、限定路径的乘法、以及大小写变体同样命中
    const alias = [
      'Math.cos(lat) * Math.sin(lon) * FLAT_RHO * s,',
      'z * engine.Camera.WGS84_POLAR_RATIO * s',
      'Math.cos(lat) * Math.sin(lon) * Flat_Polar_Ratio * s,',
    ].join('\n');
    expect(scanScripts([toScriptBody(alias, 'alias')], OLD_SQUASH_FORWARD_RE)).toHaveLength(3);
  });

  it('R3 自检：命中 05 页修复前写法并给对行号', () => {
    // 05 页修复前 toLonLat 开头三行（真实行号 46–48）；首行注释里的引号不影响其后扫描
    const old05 = [
      '/** 归一化 ECEF → "经度, 纬度"（度） */',
      'function toLonLat(p) {',
      '  const c = engine.Cartographic.fromCartesian(p);',
    ].join('\n');
    const scripts = [toScriptBody(old05, '05_old', 46)];
    expect(scanScripts(scripts, RAW_FROM_CARTESIAN_RE))
      .toEqual(['05_old:48: const c = engine.Cartographic.fromCartesian(p);']);
    // 结构化命中携带被直传的标识符（逐条豁免按它查表）
    expect(findScriptHits(scripts, RAW_FROM_CARTESIAN_RE)).toEqual([
      { label: '05_old', line: 48, text: 'const c = engine.Cartographic.fromCartesian(p);', groups: ['p'] },
    ]);
    // 跨行裸标识符 + 任意空白同样命中（行号取 fromCartesian 所在行）
    const multi = [
      'const g = engine.Cartographic.fromCartesian(',
      '  picked',
      ');',
      'const h = engine.Cartographic.fromCartesian( pos );',
    ].join('\n');
    expect(scanScripts([toScriptBody(multi, 'multi', 60)], RAW_FROM_CARTESIAN_RE)).toEqual([
      'multi:60: const g = engine.Cartographic.fromCartesian(',
      'multi:63: const h = engine.Cartographic.fromCartesian( pos );',
    ]);
  });

  it('R3 自检：米制实参 / 跨行 new / 函数调用 / 多实参 / fromCartesianPositions 不误报', () => {
    const safe = [
      'const carto = engine.Cartographic.fromCartesian(new engine.Cartesian3(p.x * S, p.y * S, p.z * S));', // 05 页修复后
      'const c2 = engine.Cartographic.fromCartesian(', // 跨行：new 在下一行
      '  new engine.Cartesian3(x, y, z),',
      ');',
      'const c3 = engine.Cartographic.fromCartesian(ecefOfEnu(a, b));', // 函数调用
      'const c4 = engine.Cartographic.fromCartesian(p, result);', // 带出参
      'const g = engine.PolylineGeometry.fromCartesianPositions([a, b]);',
    ].join('\n');
    expect(scanScripts([toScriptBody(safe, 'safe')], RAW_FROM_CARTESIAN_RE)).toHaveLength(0);
  });

  it('R3 豁免自检：只放行「13_videoOverlay.html + meters」，别的页面 / 别的变量名 / 沾边文件名照常命中', () => {
    // 13 页 footprintCenterDeg 的两行原样（真实行号 58–59）：meters 已 × S，直传是对的
    const page = [
      '<script type="module">',
      'const meters = new engine.Cartesian3(fp.center.x * S, fp.center.y * S, fp.center.z * S);',
      'const carto = engine.Cartographic.fromCartesian(meters);',
      '</script>',
    ].join('\n');
    const in13 = '13_videoOverlay.html:3: const carto = engine.Cartographic.fromCartesian(meters);';
    // 13 页 + meters：不致红，但单独列在 exempt 里
    expect(scanPages([['13_videoOverlay.html', page]], RAW_FROM_CARTESIAN_RE, isRawFromCartesianExempt))
      .toEqual({ hits: [], exempt: [in13] });
    // 豁免不在正则里：不传逐条豁免规则（R1 / R2 的调用方式）时同一页照常命中
    expect(scanPages([['13_videoOverlay.html', page]], RAW_FROM_CARTESIAN_RE))
      .toEqual({ hits: [in13], exempt: [] });
    // 同一行出现在别的页面 → 命中
    expect(scanPages([['xx_other.html', page]], RAW_FROM_CARTESIAN_RE, isRawFromCartesianExempt))
      .toEqual({ hits: ['xx_other.html:3: const carto = engine.Cartographic.fromCartesian(meters);'], exempt: [] });
    // 13 页换成别的变量名 → 命中（豁免精确到标识符）
    const renamed = page.replace('fromCartesian(meters)', 'fromCartesian(normalized)');
    expect(scanPages([['13_videoOverlay.html', renamed]], RAW_FROM_CARTESIAN_RE, isRawFromCartesianExempt))
      .toEqual({ hits: ['13_videoOverlay.html:3: const carto = engine.Cartographic.fromCartesian(normalized);'], exempt: [] });
    // 豁免只认完整文件名：前缀 / 后缀沾边的页面不沾光
    expect(scanPages([['113_videoOverlay.html', page]], RAW_FROM_CARTESIAN_RE, isRawFromCartesianExempt).hits)
      .toEqual(['113_videoOverlay.html:3: const carto = engine.Cartographic.fromCartesian(meters);']);
    expect(scanPages([['13_videoOverlay.html.bak', page]], RAW_FROM_CARTESIAN_RE, isRawFromCartesianExempt).hits)
      .toEqual(['13_videoOverlay.html.bak:3: const carto = engine.Cartographic.fromCartesian(meters);']);
    // 97 页沿用 KNOWN_LEGACY_ISLANDS 的整页豁免语义：只列出不致红
    const island = scanPages(
      [['97_dashboard.html', page], ['xx_other.html', page]],
      RAW_FROM_CARTESIAN_RE,
      isRawFromCartesianExempt,
    );
    expect(island.hits).toEqual(['xx_other.html:3: const carto = engine.Cartographic.fromCartesian(meters);']);
    expect(island.exempt).toEqual(['97_dashboard.html:3: const carto = engine.Cartographic.fromCartesian(meters);']);
  });

  it('自检：真椭球写法与常量纯读取不误报（R1 / R2 / R3 均零命中）', () => {
    const good = [
      'const o = [0, 0, 0];',
      'engine.ecefFromLonLatHeight(lon, lat, hMeters, o);',                               // 正变换
      'const ecef = new engine.Cartesian3(o[0] * ES, o[1] * ES, o[2] * ES);',
      'const carto = engine.Cartographic.fromCartesian(new engine.Cartesian3(p.x * S, p.y * S, p.z * S));', // 逆解（接口要求米制：先 × EARTH_SCALE）
      'const lon = Math.atan2(p.y, p.x) * 180 / Math.PI;',                               // 经度
      'const lat = Math.atan2(p.z, (1 - E2) * Math.hypot(p.x, p.y)) * 180 / Math.PI;',  // 真椭球纬度
      'const lat2 = Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y));',                 // 同上，z 先除 (1−e²)
      'const RHO = engine.Camera.WGS84_POLAR_RATIO;',                                    // 纯读取
      'const e2 = 1 - RHO * RHO;',                                                       // e²
      'const W_E2 = 1 - W_RHO * W_RHO;',                                                 // e²（102 页原行）：常量 × 同一常量
      'const e2 = 1 - POLAR_RATIO * POLAR_RATIO;',                                       // e²（96 页原行）：大小写不敏感后仍零命中
      'const E2 = 1 - POLAR_RATIO * POLAR_RATIO; // 第一偏心率平方',                      // e²（92 页原行，带行尾注释）
      'const e2l = 1 - rho * rho;',                                                      // e²，小写常量
      'out[2] = n * (1 - e2) * s * z;',
      'const n = 1 / Math.sqrt(1 - E2 * Math.sin(lat) * Math.sin(lat));',
    ].join('\n');
    const scripts = [toScriptBody(good, 'good')];
    expect(scanScripts(scripts, OLD_SPHERICAL_LAT_RE)).toHaveLength(0);
    expect(scanScripts(scripts, OLD_SQUASH_FORWARD_RE)).toHaveLength(0);
    expect(scanScripts(scripts, RAW_FROM_CARTESIAN_RE)).toHaveLength(0);
  });

  it('自检：HTML 注释 / JS 注释 / 字符串里的旧写法文本不算违规，其后真实代码仍可检出（R1 / R2 / R3）', () => {
    const page = [
      '<!-- <script>lat = Math.atan2(p.z, Math.hypot(p.x, p.y)); z = s * RHO * s; c = engine.Cartographic.fromCartesian(p);</script> -->',
      '<script type="module">',
      "const u = 'https://example.com/a'; // Math.atan2(p.z, Math.hypot(p.x, p.y)) 已废弃；engine.Cartographic.fromCartesian(p) 须先换米制",
      '/* p.z * RHO * s；engine.Cartographic.fromCartesian(p) */ const k = `Math.atan2(${q.z}, Math.hypot(${q.x}, ${q.y}))；engine.Cartographic.fromCartesian(p)`;',
      'const lat = Math.atan2(p.z, Math.hypot(p.x, p.y));',
      'const z = Math.sin(lat) * RHO * s;',
      'const c = engine.Cartographic.fromCartesian(p);',
      '</script>',
    ].join('\n');
    const scripts = extractExampleScripts(page, 'sample');
    expect(scripts).toHaveLength(1); // HTML 注释里的 <script> 整段不计
    expect(scanScripts(scripts, OLD_SPHERICAL_LAT_RE))
      .toEqual(['sample:5: const lat = Math.atan2(p.z, Math.hypot(p.x, p.y));']);
    expect(scanScripts(scripts, OLD_SQUASH_FORWARD_RE))
      .toEqual(['sample:6: const z = Math.sin(lat) * RHO * s;']);
    expect(scanScripts(scripts, RAW_FROM_CARTESIAN_RE))
      .toEqual(['sample:7: const c = engine.Cartographic.fromCartesian(p);']);
  });

  it('豁免自检：97 页的旧写法命中只列出不致红，其它页同样写法照常命中', () => {
    const bad = '<script type="module">\nconst z = Math.sin(lat) * RHO * s;\n</script>';
    const both = scanPages([['97_dashboard.html', bad], ['xx_other.html', bad]], OLD_SQUASH_FORWARD_RE);
    expect(both.hits).toEqual(['xx_other.html:2: const z = Math.sin(lat) * RHO * s;']);
    expect(both.exempt).toEqual(['97_dashboard.html:2: const z = Math.sin(lat) * RHO * s;']);
    // 豁免只认完整文件名：前缀 / 后缀沾边的页面不沾光
    expect(scanPages([['197_dashboard.html', bad]], OLD_SQUASH_FORWARD_RE).hits).toHaveLength(1);
    expect(scanPages([['97_dashboard.html.bak', bad]], OLD_SQUASH_FORWARD_RE).hits).toHaveLength(1);
  });
});
