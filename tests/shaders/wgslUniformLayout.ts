import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import ts from 'typescript';

/**
 * tests/shaders/wgslUniformLayout.ts — WGSL uniform 地址空间布局计算器 + 全仓
 * `var<uniform>` 通扫器。纯 node（fs / path / typescript 解析器），不依赖 vitest；
 * 由 cameraUniformLayout.spec.ts（相机 UBO）与 uniformLayoutSweep.spec.ts
 * （全仓通扫 / 后处理 Params 对账 / 计算器自检）共用。
 *
 * 规则来源：WGSL CRD §14.4.1（AlignOf / SizeOf）、§14.4.2（成员偏移）、§14.4.5
 * （uniform 地址空间约束）。本机新旧两种浏览器行为只差一处——uniform 里
 * vec2<f32>（及 i32 / u32 / bool 的二元向量）成员的 required align：
 *   - current：8 B（自然对齐；Chrome 157.0.8103.80 实测，与现行规范一致）；
 *   - legacy ：16 B（旧版 Chrome）。legacy 只抬高成员偏移的对齐要求，不改
 *     struct 自身的 AlignOf / SizeOf——2026-09-26 真机（旧版 Chrome）报
 *     「vec2 + 3×f32 最小绑定 24 B」：按自然对齐取整的结果，不是 32 B。
 * 所以一个 struct 只要「vec2 成员后面还有成员」且该 vec2 不在 16 的整数倍
 * 偏移上，两种规则下后续成员的偏移就不同（下称「规则敏感」）。
 *
 * 解析 / 求值失败一律抛错，不静默跳过：算不出来的 struct 等于没检查。
 */

// ── 规则 ──────────────────────────────────────────────────────────────────────

export type LayoutRule = 'current' | 'legacy';

export const LAYOUT_RULES: readonly LayoutRule[] = ['current', 'legacy'];

export const RULE_LABEL: Readonly<Record<LayoutRule, string>> = {
  current: 'vec2 对齐 8（现行规范；Chrome 157.0.8103.80 实测）',
  legacy: 'vec2 对齐 16（旧版 Chrome）',
};

/** roundUp(k, n)：不小于 n 的最小的 k 的倍数。 */
export function roundUp(k: number, n: number): number {
  return Math.ceil(n / k) * k;
}

// ── WGSL 文本 → 类型定义 ──────────────────────────────────────────────────────

export interface RawMember {
  name: string;
  /** 成员类型原文（未展开 alias）。 */
  typeText: string;
  alignAttr?: number;
  sizeAttr?: number;
}

/**
 * struct 声明。成员表惰性解析：一段 WGSL 里的 struct 多数是顶点 / 片元 IO 结构
 * （带 @builtin / @location），只有被 `var<uniform>` 绑定引用到的才按 uniform 规则
 * 解析；那种 struct 带 IO 属性同样抛错。
 */
export class RawStruct {
  private parsed: RawMember[] | null = null;

  constructor(
    readonly name: string,
    /** 去注释后的成员原文（花括号之间）。 */
    readonly body: string,
    /** struct 关键字在所在 WGSL 文本里的偏移（已去注释文本，与原文等长）。 */
    readonly offset: number,
  ) {}

  get members(): RawMember[] {
    if (!this.parsed) this.parsed = parseStructBody(this.body, this.name);
    return this.parsed;
  }
}

export interface WgslDefs {
  structs: Map<string, RawStruct>;
  /** `alias 名 = 类型;` */
  aliases: Map<string, string>;
}

/** 把 WGSL 注释（`//` 与块注释）替换成等长空白（保留换行），使偏移与原文一一对应。 */
export function blankWgslComments(wgsl: string): string {
  return wgsl.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, (c) => c.replace(/[^\n]/g, ' '));
}

/** 占位符：模板里无法静态求值的 `${... }`（函数调用、数值表达式……）。 */
const PLACEHOLDER = '\u0000';

/** 路径统一成正斜杠：ts.SourceFile.fileName 恒为正斜杠，Windows 磁盘路径是反斜杠。 */
const slash = (p: string): string => p.replace(/\\/g, '/');

const printable = (s: string): string => s.replace(/\u0000+/g, '${…}');

/** 按顶层逗号切分（尖括号 / 圆括号内的逗号不切）。 */
function splitTopLevel(text: string, where: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '<' || c === '(') depth++;
    else if (c === '>' || c === ')') {
      depth--;
      if (depth < 0) throw new Error(`${where}：括号不配对（多了「${c}」）`);
    } else if (c === '{' || c === '}') {
      throw new Error(`${where}：类型里出现无法解析的字符「${c}」`);
    } else if (c === PLACEHOLDER) {
      throw new Error(`${where}：类型里出现无法静态求值的插值 ${printable(c)}——数组长度等请写成字面量`);
    } else if (c === ',' && depth === 0) {
      parts.push(text.slice(start, i));
      start = i + 1;
    }
  }
  if (depth !== 0) throw new Error(`${where}：尖括号不配对`);
  parts.push(text.slice(start));
  return parts;
}

/** `@align` / `@size` / 数组长度只认整数字面量（十进制 / 0x 十六进制，可带 u / i 后缀）。 */
function parseIntLiteral(text: string, where: string): number {
  const t = text.trim();
  if (!/^(0[xX][0-9a-fA-F]+|\d+)[ui]?$/.test(t)) {
    throw new Error(`${where}：只支持整数字面量，遇到「${printable(t)}」`);
  }
  const n = Number(t.replace(/[ui]$/, ''));
  if (!(n > 0)) throw new Error(`${where}：必须是正整数，遇到 ${n}`);
  return n;
}

function parseStructBody(body: string, structName: string): RawMember[] {
  const members: RawMember[] = [];
  const names = new Set<string>();
  const parts = splitTopLevel(body, `struct ${structName}`);
  parts.forEach((raw, i) => {
    const text = raw.trim();
    if (!text) {
      if (i !== parts.length - 1) throw new Error(`struct ${structName}：成员之间有空项（多余的逗号）`);
      return; // 末尾逗号
    }
    let rest = text;
    let alignAttr: number | undefined;
    let sizeAttr: number | undefined;
    for (;;) {
      const attr = /^@([A-Za-z_]\w*)\s*(?:\(\s*([^()]*?)\s*\))?\s*/.exec(rest);
      if (!attr) break;
      const name = attr[1];
      if (name !== 'align' && name !== 'size') {
        throw new Error(`struct ${structName}：成员带不支持的属性 @${name}（只认 @align / @size）：${text}`);
      }
      if (attr[2] === undefined) throw new Error(`struct ${structName}：@${name} 缺少参数：${text}`);
      const value = parseIntLiteral(attr[2], `struct ${structName} 的 @${name}`);
      if (name === 'align') {
        if (alignAttr !== undefined) throw new Error(`struct ${structName}：@align 重复：${text}`);
        alignAttr = value;
      } else {
        if (sizeAttr !== undefined) throw new Error(`struct ${structName}：@size 重复：${text}`);
        sizeAttr = value;
      }
      rest = rest.slice(attr[0].length).trimStart();
    }
    const m = /^([A-Za-z_]\w*)\s*:\s*(.+)$/.exec(rest);
    if (!m) throw new Error(`struct ${structName}：成员无法解析：${printable(text)}`);
    if (names.has(m[1])) throw new Error(`struct ${structName}：成员名重复：${m[1]}`);
    names.add(m[1]);
    members.push({ name: m[1], typeText: m[2].trim(), alignAttr, sizeAttr });
  });
  if (members.length === 0) throw new Error(`struct ${structName} 没有成员`);
  return members;
}

/**
 * 收集一段 WGSL 文本里的全部 struct 与 alias 声明（struct 成员表惰性解析）。
 * 入参须已去注释（blankWgslComments）；同名 struct 出现两个不同定义视为错误。
 */
export function collectWgslDefs(blankedWgsl: string): WgslDefs {
  const structs = new Map<string, RawStruct>();
  const aliases = new Map<string, string>();
  const structRe = /\bstruct\s+([A-Za-z_]\w*)\s*\{/g;
  let m: RegExpExecArray | null;
  while ((m = structRe.exec(blankedWgsl)) !== null) {
    const bodyStart = m.index + m[0].length;
    const close = blankedWgsl.indexOf('}', bodyStart);
    if (close < 0) throw new Error(`struct ${m[1]} 缺少右花括号`);
    const body = blankedWgsl.slice(bodyStart, close);
    const prev = structs.get(m[1]);
    if (prev) {
      if (prev.body.replace(/\s+/g, '') !== body.replace(/\s+/g, '')) {
        throw new Error(`struct ${m[1]} 在同一段 WGSL 里有两个不同的定义`);
      }
    } else {
      structs.set(m[1], new RawStruct(m[1], body, m.index));
    }
    structRe.lastIndex = close + 1;
  }
  const aliasRe = /\balias\s+([A-Za-z_]\w*)\s*=\s*([^;]+);/g;
  while ((m = aliasRe.exec(blankedWgsl)) !== null) {
    const target = m[2].trim();
    if (aliases.has(m[1]) && aliases.get(m[1]) !== target) {
      throw new Error(`alias ${m[1]} 在同一段 WGSL 里有两个不同的定义`);
    }
    aliases.set(m[1], target);
  }
  return { structs, aliases };
}

/** 取名为 `name` 的 struct；不存在时抛错（不返回 null 让调用方跳过）。 */
export function structDef(defs: WgslDefs, name: string): RawStruct {
  const def = defs.structs.get(name);
  if (!def) throw new Error(`这段 WGSL 里没有 struct ${name}（已有：${[...defs.structs.keys()].join(', ') || '无'}）`);
  return def;
}

// ── 布局计算 ──────────────────────────────────────────────────────────────────

export interface TypeInfo {
  kind: 'scalar' | 'vector' | 'matrix' | 'array' | 'struct';
  /** AlignOf(T)：自然对齐，与地址空间无关。 */
  align: number;
  /** SizeOf(T)：uniform 约束下的类型大小。 */
  size: number;
  /** RequiredAlignOf(T, uniform)：成员偏移必须是它的整数倍。 */
  requiredAlign: number;
  /** 向量 / 矩阵列向量的分量数；其余为 0。 */
  vectorWidth: number;
  /** 标量 / 向量 / 矩阵的单分量字节数；其余为 0。 */
  scalarBytes: number;
}

const SCALAR_BYTES: Readonly<Record<string, number>> = { f32: 4, i32: 4, u32: 4, f16: 2, bool: 4 };
/** vec2f / vec3h / mat4x4f 这类别名的分量后缀。 */
const SHORT_SCALAR: Readonly<Record<string, string>> = { f: 'f32', h: 'f16', i: 'i32', u: 'u32' };

function vectorType(width: number, scalar: string): TypeInfo {
  const s = SCALAR_BYTES[scalar];
  const align = width === 2 ? 2 * s : 4 * s;
  return { kind: 'vector', align, size: width * s, requiredAlign: align, vectorWidth: width, scalarBytes: s };
}

interface ResolveCtx {
  defs: WgslDefs;
  rule: LayoutRule;
  /** 正在展开的 alias 名（查环）。 */
  aliases: string[];
  /** 正在展开的 struct 名（查直接 / 间接自包含）。 */
  structs: string[];
}

function resolveType(typeText: string, ctx: ResolveCtx): TypeInfo {
  const t = typeText.trim();
  if (t === '') throw new Error('空类型');
  if (t.includes(PLACEHOLDER)) {
    throw new Error(`类型「${printable(t)}」含无法静态求值的插值——请把数组长度等写成字面量`);
  }
  const alias = ctx.defs.aliases.get(t);
  if (alias !== undefined) {
    if (ctx.aliases.includes(t)) throw new Error(`alias ${t} 循环定义`);
    ctx.aliases.push(t);
    return resolveType(alias, ctx);
  }
  if (Object.prototype.hasOwnProperty.call(SCALAR_BYTES, t)) {
    const s = SCALAR_BYTES[t];
    return { kind: 'scalar', align: s, size: s, requiredAlign: s, vectorWidth: 0, scalarBytes: s };
  }
  const vec = /^vec([234])\s*<\s*(f32|i32|u32|f16|bool)\s*>$/.exec(t) ?? /^vec([234])([fhiu])$/.exec(t);
  if (vec) {
    const info = vectorType(Number(vec[1]), vec[2].length > 1 ? vec[2] : SHORT_SCALAR[vec[2]]);
    // 两种规则的唯一差别
    if (ctx.rule === 'legacy' && info.vectorWidth === 2 && info.scalarBytes === 4) info.requiredAlign = 16;
    return info;
  }
  const mat = /^mat([234])x([234])\s*<\s*(f32|f16)\s*>$/.exec(t) ?? /^mat([234])x([234])([fh])$/.exec(t);
  if (mat) {
    const row = vectorType(Number(mat[2]), mat[3].length > 1 ? mat[3] : SHORT_SCALAR[mat[3]]);
    return {
      kind: 'matrix', align: row.align, size: Number(mat[1]) * row.align, requiredAlign: row.align,
      vectorWidth: row.vectorWidth, scalarBytes: row.scalarBytes,
    };
  }
  const arr = /^array\s*<(.*)>$/.exec(t);
  if (arr) {
    const parts = splitTopLevel(arr[1], t);
    if (parts.length > 2) throw new Error(`数组「${t}」参数过多`);
    const elem = resolveType(parts[0], ctx);
    if (parts.length === 1) throw new Error(`运行期数组「${t}」不能放在 uniform 地址空间`);
    const count = parseIntLiteral(parts[1], `数组「${t}」的元素个数`);
    // uniform：元素步长 = roundUp(AlignOf(E), SizeOf(E))，且必须是 16 的倍数
    const stride = roundUp(elem.align, elem.size);
    if (stride % 16 !== 0) {
      throw new Error(`数组「${t}」的元素步长 ${stride} B 不是 16 的倍数——uniform 地址空间不允许`
        + '（规范做法：把元素包成带 @size(16) 的 struct）');
    }
    return { kind: 'array', align: elem.align, size: count * stride, requiredAlign: roundUp(16, elem.align), vectorWidth: 0, scalarBytes: 0 };
  }
  if (/^[A-Za-z_]\w*$/.test(t)) {
    const def = ctx.defs.structs.get(t);
    if (!def) {
      throw new Error(`未知的 WGSL 类型「${t}」（既不是本段里的 struct / alias，也不是标量、向量、矩阵、数组）`);
    }
    if (ctx.structs.includes(t)) throw new Error(`struct ${t} 直接或间接包含自身`);
    ctx.structs.push(t);
    const layout = layoutStruct(def, ctx.defs, ctx.rule, ctx.structs);
    // uniform：struct / array 类型的 required align = roundUp(16, AlignOf(S))
    return { kind: 'struct', align: layout.align, size: layout.size, requiredAlign: roundUp(16, layout.align), vectorWidth: 0, scalarBytes: 0 };
  }
  throw new Error(`无法解析的 WGSL 类型「${printable(t)}」`);
}

/** 单个类型的 AlignOf / SizeOf / RequiredAlignOf（uniform 规则下）。 */
export function wgslTypeInfo(typeText: string, defs: WgslDefs, rule: LayoutRule): TypeInfo {
  return resolveType(typeText, { defs, rule, aliases: [], structs: [] });
}

export interface MemberLayout {
  name: string;
  offset: number;
  /** SizeOfMember（含 @size；不含 uniform 对 struct 成员的额外取整）。 */
  size: number;
  /** AlignOfMember。 */
  align: number;
}

export interface StructLayout {
  name: string;
  members: MemberLayout[];
  /** 成员名 → 字节偏移。 */
  offsets: Record<string, number>;
  /** AlignOf(S) = 成员对齐的最大值。 */
  align: number;
  /** SizeOf(S) = roundUp(AlignOf(S), 末成员偏移 + 大小)。 */
  size: number;
}

/**
 * uniform 地址空间里 struct 的成员偏移与大小（WGSL CRD §14.4.1 / §14.4.2 / §14.4.5）：
 *   OffsetOfMember(S, 0) = 0；
 *   OffsetOfMember(S, i) = roundUp(max(AlignOfMember, RequiredAlignOf(T, uniform)), 前一成员末尾)；
 *   struct 类型成员与下一成员的间距 ≥ roundUp(16, SizeOf(S'))（不满足 = 着色器创建错误，此处抛错）。
 * `structs` 是展开路径（查自包含），调用方不用传。
 */
export function layoutStruct(def: RawStruct, defs: WgslDefs, rule: LayoutRule, structs: readonly string[] = []): StructLayout {
  const members: MemberLayout[] = [];
  const infos: TypeInfo[] = [];
  let prevEnd = 0;
  let align = 0;
  def.members.forEach((m, i) => {
    const info = resolveType(m.typeText, { defs, rule, aliases: [], structs: [...structs] });
    if (m.alignAttr !== undefined) {
      if (m.alignAttr < info.align) {
        throw new Error(`struct ${def.name}.${m.name}：@align(${m.alignAttr}) 小于类型的自然对齐 ${info.align}`);
      }
      if ((m.alignAttr & (m.alignAttr - 1)) !== 0) {
        throw new Error(`struct ${def.name}.${m.name}：@align(${m.alignAttr}) 不是 2 的幂`);
      }
    }
    if (m.sizeAttr !== undefined && m.sizeAttr < info.size) {
      throw new Error(`struct ${def.name}.${m.name}：@size(${m.sizeAttr}) 小于类型大小 ${info.size}`);
    }
    const memberAlign = Math.max(info.align, m.alignAttr ?? 0);
    const memberSize = m.sizeAttr ?? info.size;
    const offset = i === 0 ? 0 : roundUp(Math.max(memberAlign, info.requiredAlign), prevEnd);
    const prev = members[i - 1];
    const prevInfo = infos[i - 1];
    if (i > 0 && prev && prevInfo && prevInfo.kind === 'struct'
      && offset - prev.offset < roundUp(16, prevInfo.size)) {
      throw new Error(`struct ${def.name}：struct 类型成员 ${prev.name} 与下一成员 ${m.name} 的间距`
        + ` ${offset - prev.offset} B 小于 uniform 要求的 ${roundUp(16, prevInfo.size)} B`
        + '（WGSL 不自动补齐，需显式 @align 或填充成员）');
    }
    members.push({ name: m.name, offset, size: memberSize, align: memberAlign });
    infos.push(info);
    align = Math.max(align, memberAlign);
    prevEnd = offset + memberSize;
  });
  const offsets: Record<string, number> = {};
  for (const mm of members) offsets[mm.name] = mm.offset;
  return { name: def.name, members, offsets, align, size: roundUp(align, prevEnd) };
}

export interface RuleSensitivity {
  layouts: Readonly<Record<LayoutRule, StructLayout>>;
  /** 两种规则下偏移不同的成员。 */
  offsetMembers: string[];
  /** 两种规则下 struct 大小不同。 */
  sizeDiffers: boolean;
}

export function isRuleSensitive(s: RuleSensitivity): boolean {
  return s.offsetMembers.length > 0 || s.sizeDiffers;
}

/** 同一 struct 在两种规则下的布局对照（偏移逐成员比，大小也比）。 */
export function ruleSensitivity(def: RawStruct, defs: WgslDefs): RuleSensitivity {
  const layouts = {
    current: layoutStruct(def, defs, 'current'),
    legacy: layoutStruct(def, defs, 'legacy'),
  } as const;
  const offsetMembers = def.members
    .map((m) => m.name)
    .filter((n) => layouts.current.offsets[n] !== layouts.legacy.offsets[n]);
  return { layouts, offsetMembers, sizeDiffers: layouts.current.size !== layouts.legacy.size };
}

/** 两种规则下的单行摘要，如 `sunUv: @8 ≠ @16`。 */
export function sensitivitySummary(s: RuleSensitivity): string {
  const parts = s.offsetMembers.map((n) => `${n}: @${s.layouts.current.offsets[n]} ≠ @${s.layouts.legacy.offsets[n]}`);
  if (s.sizeDiffers) parts.push(`大小: ${s.layouts.current.size} ≠ ${s.layouts.legacy.size}`);
  return parts.join('; ');
}

/**
 * CPU 偏移表与计算器对账（两种规则逐一来）：`expected` 里的每个成员都必须存在于
 * struct 且偏移相等；给出 `maxStructSize`（buffer 大小）时还要求两种规则下的
 * struct 大小都不超过它。返回不一致清单（空数组 = 通过）。
 */
export function reconcileOffsets(
  def: RawStruct,
  defs: WgslDefs,
  expected: Readonly<Record<string, number>>,
  maxStructSize?: number,
): string[] {
  const out: string[] = [];
  for (const rule of LAYOUT_RULES) {
    const layout = layoutStruct(def, defs, rule);
    for (const [name, cpu] of Object.entries(expected)) {
      if (!Object.prototype.hasOwnProperty.call(layout.offsets, name)) {
        out.push(`${name}: CPU 写 @${cpu}，但 struct 里没有这个成员（${RULE_LABEL[rule]}）`);
      } else if (layout.offsets[name] !== cpu) {
        out.push(`${name}: shader @${layout.offsets[name]} ≠ CPU @${cpu}（${RULE_LABEL[rule]}）`);
      }
    }
    if (maxStructSize !== undefined && layout.size > maxStructSize) {
      out.push(`struct 大小 ${layout.size} > buffer ${maxStructSize}（${RULE_LABEL[rule]}）`);
    }
  }
  return out;
}

// ── 通扫器：src/ 下所有 var<uniform> 绑定 ─────────────────────────────────────

export interface UniformBinding {
  /** 绑定声明所在文件（相对 srcRoot，正斜杠）。 */
  file: string;
  /** 绑定声明在 TS 源文件里的行号（1 起）。 */
  line: number;
  /** 所在模板的属主，如 `const GBUFFER_SHADER`。 */
  owner: string;
  varName: string;
  typeName: string;
  /** struct 定义所在文件 / 行（插值进来的常量算定义处）。 */
  structFile: string;
  structLine: number;
  def: RawStruct;
  /** 所在 WGSL 全文里以 `varName.成员` 形式读取过的成员名（去重、按出现顺序）。 */
  readMembers: string[];
  sensitivity: RuleSensitivity;
}

export interface UniformScan {
  srcRoot: string;
  bindings: UniformBinding[];
  /** 去重后的 struct 定义个数（按 定义位置 + 名字）。 */
  structCount: number;
  /** 含模板字面量的源文件数。 */
  fileCount: number;
  /** 含 var<uniform> 的模板字面量数。 */
  templateCount: number;
}

const SOURCE_EXTENSIONS = ['.ts', '.tsx', '.mts', '.cts', '.js', '.jsx', '.mjs', '.cjs'];
const UNIFORM_TOKEN = 'var<uniform>';

interface ConstDecl { file: string; exported: boolean; init: ts.Expression }
interface ImportRef { file: string | null; name: string }
interface Range { start: number; end: number }
type TemplateNode = ts.TemplateExpression | ts.NoSubstitutionTemplateLiteral;

interface FileIndex {
  path: string;
  rel: string;
  text: string;
  sf: ts.SourceFile;
  consts: Map<string, ConstDecl>;
  imports: Map<string, ImportRef>;
  templates: TemplateNode[];
  templateRanges: Range[];
  commentRanges: Range[];
}

/** 模板文本的一截：来自哪个文件的哪个偏移（占位符无来源）。 */
interface Piece { file: string; start: number; text: string }

function collectSourceFiles(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = resolve(dir, name);
    if (statSync(p).isDirectory()) collectSourceFiles(p, out);
    else if (SOURCE_EXTENSIONS.some((ext) => name.endsWith(ext))) out.push(p);
  }
  return out;
}

function scriptKind(path: string): ts.ScriptKind {
  if (path.endsWith('.tsx')) return ts.ScriptKind.TSX;
  if (path.endsWith('.jsx')) return ts.ScriptKind.JSX;
  if (/\.[cm]?js$/.test(path)) return ts.ScriptKind.JS;
  return ts.ScriptKind.TS;
}

/** 相对导入（`./x` / `../y`）解析到磁盘文件；包导入与非 TS/JS 文件返回 null。 */
function resolveRelativeImport(fromFile: string, specifier: string): string | null {
  if (!specifier.startsWith('.')) return null;
  const base = resolve(dirname(fromFile), specifier);
  for (const candidate of [...SOURCE_EXTENSIONS.map((ext) => base + ext), ...SOURCE_EXTENSIONS.map((ext) => resolve(base, 'index' + ext))]) {
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

function buildIndex(srcRoot: string, path: string, text: string): FileIndex {
  const sf = ts.createSourceFile(path, text, ts.ScriptTarget.Latest, true, scriptKind(path));
  const idx: FileIndex = {
    path,
    rel: relative(srcRoot, path).replace(/\\/g, '/'),
    text,
    sf,
    consts: new Map(),
    imports: new Map(),
    templates: [],
    templateRanges: [],
    commentRanges: [],
  };
  const addComments = (ranges: ts.CommentRange[] | undefined): void => {
    if (ranges) for (const r of ranges) idx.commentRanges.push({ start: r.pos, end: r.end });
  };
  const visit = (node: ts.Node): void => {
    // 注释只会出现在 token 之间：这里按「每个节点的前导 / 尾随注释区间」收集，
    // 模板字面量内部（WGSL 注释）不在其列。
    addComments(ts.getLeadingCommentRanges(text, node.getFullStart()));
    addComments(ts.getTrailingCommentRanges(text, node.getEnd()));
    if (ts.isTemplateExpression(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
      idx.templates.push(node);
      idx.templateRanges.push({ start: node.getStart(sf), end: node.getEnd() });
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);

  for (const st of sf.statements) {
    if (ts.isVariableStatement(st)) {
      const exported = (st.modifiers ?? []).some((m) => m.kind === ts.SyntaxKind.ExportKeyword)
        || (st.declarationList.flags & ts.NodeFlags.Export) !== 0;
      for (const d of st.declarationList.declarations) {
        if (ts.isIdentifier(d.name) && d.initializer) {
          idx.consts.set(d.name.text, { file: path, exported, init: d.initializer });
        }
      }
    } else if (ts.isImportDeclaration(st)) {
      const spec = st.moduleSpecifier;
      if (!ts.isStringLiteral(spec)) continue;
      const nb = st.importClause?.namedBindings;
      if (!nb || !ts.isNamedImports(nb)) continue;
      const target = resolveRelativeImport(path, spec.text);
      for (const el of nb.elements) {
        idx.imports.set(el.name.text, { file: target, name: (el.propertyName ?? el.name).text });
      }
    } else if (ts.isExportDeclaration(st)) {
      const clause = st.exportClause;
      if (!clause || !ts.isNamedExports(clause)) continue;
      const spec = st.moduleSpecifier;
      if (spec && ts.isStringLiteral(spec)) {
        // `export { X } from './y'`：按导入处理
        const target = resolveRelativeImport(path, spec.text);
        for (const el of clause.elements) {
          idx.imports.set(el.name.text, { file: target, name: (el.propertyName ?? el.name).text });
        }
      } else {
        // `export { X }`：给本文件的常量打上导出标记
        for (const el of clause.elements) {
          const d = idx.consts.get(el.name.text);
          if (d) d.exported = true;
        }
      }
    }
  }
  return idx;
}

/** 源文件索引缓存：没有模板字面量也不含 var<uniform> 的文件不解析（记 null）。 */
class SourceGraph {
  private readonly cache = new Map<string, FileIndex | null>();

  constructor(readonly srcRoot: string) {}

  load(path: string): FileIndex | null {
    const hit = this.cache.get(path);
    if (hit !== undefined) return hit;
    let result: FileIndex | null = null;
    if (existsSync(path)) {
      const text = readFileSync(path, 'utf8');
      if (text.includes('`') || text.includes(UNIFORM_TOKEN)) result = buildIndex(this.srcRoot, path, text);
    }
    this.cache.set(path, result);
    return result;
  }

  lineOf(file: string, offset: number): number {
    const idx = this.load(file);
    if (!idx) throw new Error(`内部错误：${file} 尚未载入`);
    return idx.sf.getLineAndCharacterOfPosition(offset).line + 1;
  }
}

/**
 * 字面量正文的来源，按节点末尾倒推（不依赖各版本对 `pos` 的不同约定，实测 5.x）：
 * 正文首字符 = getEnd() - 正文长度 - 尾随定界符长度。尾随定界符：TemplateHead /
 * TemplateMiddle 是 `${`（2），TemplateTail / 无插值模板 / 普通字符串是 1。
 * 正文里若有转义序列，偏移会差几个字符——只影响报错行号，不影响结果。
 */
function literalPiece(file: string, node: ts.TemplateLiteralLikeNode | ts.StringLiteral): Piece {
  const rawLength = (node.rawText ?? node.text).length;
  const trailing = ts.isTemplateHead(node) || ts.isTemplateMiddle(node) ? 2 : 1;
  return { file, start: node.getEnd() - rawLength - trailing, text: node.text };
}

/**
 * 静态求值一个表达式为文本片段序列：字符串字面量、模板字面量、`a + b` 拼接、
 * 本文件常量、相对导入的常量。其余（函数调用、数值……）记为占位符。
 */
function evalExpr(graph: SourceGraph, expr: ts.Expression, file: string, out: Piece[], stack: Set<string>): void {
  if (ts.isParenthesizedExpression(expr) || ts.isAsExpression(expr) || ts.isNonNullExpression(expr)
    || ts.isSatisfiesExpression(expr)) {
    evalExpr(graph, expr.expression, file, out, stack);
    return;
  }
  if (ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr)) {
    out.push(literalPiece(file, expr));
    return;
  }
  if (ts.isTemplateExpression(expr)) {
    out.push(literalPiece(file, expr.head));
    for (const span of expr.templateSpans) {
      evalExpr(graph, span.expression, file, out, stack);
      out.push(literalPiece(file, span.literal));
    }
    return;
  }
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    evalExpr(graph, expr.left, file, out, stack);
    evalExpr(graph, expr.right, file, out, stack);
    return;
  }
  if (ts.isIdentifier(expr)) {
    const decl = graph.load(file)?.consts.get(expr.text);
    const target = decl
      ?? ((): ConstDecl | undefined => {
        const imp = graph.load(file)?.imports.get(expr.text);
        return imp?.file ? graph.load(imp.file)?.consts.get(imp.name) : undefined;
      })();
    if (target) {
      const key = `${target.file}#${expr.text}`;
      if (stack.has(key)) throw new Error(`WGSL 常量循环引用：${key}`);
      stack.add(key);
      evalExpr(graph, target.init, target.file, out, stack);
      stack.delete(key);
      return;
    }
  }
  out.push({ file: '', start: -1, text: PLACEHOLDER });
}

function templatePieces(graph: SourceGraph, node: TemplateNode): Piece[] {
  const file = node.getSourceFile().fileName;
  const out: Piece[] = [];
  if (ts.isNoSubstitutionTemplateLiteral(node)) {
    out.push(literalPiece(file, node));
  } else {
    out.push(literalPiece(file, node.head));
    for (const span of node.templateSpans) {
      evalExpr(graph, span.expression, file, out, new Set());
      out.push(literalPiece(file, span.literal));
    }
  }
  return out;
}

/** 展开后文本里的偏移 → 来源文件与 TS 偏移（落在占位符上返回 null）。 */
function mapOffset(pieces: Piece[], offset: number): { file: string; start: number } | null {
  let acc = 0;
  for (const p of pieces) {
    if (offset < acc + p.text.length) {
      return p.start < 0 ? null : { file: p.file, start: p.start + (offset - acc) };
    }
    acc += p.text.length;
  }
  return null;
}

function ownerLabel(node: ts.Node, sf: ts.SourceFile): string {
  let owner = '模板';
  for (let n: ts.Node | undefined = node.parent; n; n = n.parent) {
    if (ts.isVariableDeclaration(n) && ts.isIdentifier(n.name)) {
      owner = `const ${n.name.text}`;
      break;
    }
    if ((ts.isFunctionDeclaration(n) || ts.isMethodDeclaration(n)) && n.name && ts.isIdentifier(n.name)) {
      owner = `${n.name.text}()`;
      break;
    }
  }
  return `${owner}（L${sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1}）`;
}

/** 绑定的类型必须是 struct（或 alias 到 struct）：向量 / 数组直接绑定不支持，遇到即抛错。 */
function resolveBindingStruct(typeName: string, defs: WgslDefs): { name: string; def: RawStruct } {
  let name = typeName.trim();
  for (let hops = 0; defs.aliases.has(name); hops++) {
    if (hops > 32) throw new Error(`alias ${name} 循环定义`);
    name = defs.aliases.get(name)!.trim();
  }
  const def = defs.structs.get(name);
  if (!def) {
    throw new Error(`var<uniform> 绑定的类型「${printable(typeName)}」不是 struct——通扫器只处理 struct 绑定，遇到向量 / 数组直绑请扩展`);
  }
  return { name, def };
}

const inRanges = (ranges: Range[], at: number): boolean => ranges.some((r) => at >= r.start && at < r.end);

/**
 * 覆盖对账：源文件里每一处 `var<uniform>` 文本，要么在 TS 注释 / WGSL 行注释里，
 * 要么必须已被扫描命中（命中项的 TS 偏移逐一相等）。字符串拼接出来的 WGSL、
 * 通扫器看不懂的模板都会在这里硬失败，而不是漏掉。
 */
function crossCheckCoverage(idx: FileIndex, foundKeys: Set<string>): void {
  const expected = new Set<string>();
  const at = idx.text.indexOf(UNIFORM_TOKEN);
  for (let i = at; i >= 0; i = idx.text.indexOf(UNIFORM_TOKEN, i + 1)) {
    if (inRanges(idx.commentRanges, i)) continue;
    const line = idx.sf.getLineAndCharacterOfPosition(i).line + 1;
    const tpl = idx.templateRanges.find((r) => i >= r.start && i < r.end);
    if (!tpl) {
      throw new Error(`${idx.rel}:${line}：源文件里有一处 var<uniform> 不在模板字面量里（字符串拼接的 WGSL？）`
        + '——通扫器看不到它，请改写成 /* wgsl */ 模板字面量或扩展通扫器');
    }
    const lineStart = Math.max(idx.text.lastIndexOf('\n', i - 1) + 1, tpl.start + 1);
    if (/^\s*\/\//.test(idx.text.slice(lineStart, i))) continue; // WGSL 行注释
    expected.add(`${slash(idx.path)}:${i}`);
  }
  const lineOfKey = (key: string): number =>
    idx.sf.getLineAndCharacterOfPosition(Number(key.slice(key.lastIndexOf(':') + 1))).line + 1;
  const missing = [...expected].filter((k) => !foundKeys.has(k)).map((k) => `  ${idx.rel}:${lineOfKey(k)}`);
  const extra = [...foundKeys].filter((k) => !expected.has(k)).map((k) => `${idx.rel}:${lineOfKey(k)}`);
  if (missing.length || extra.length) {
    throw new Error(`${idx.rel}：var<uniform> 覆盖对账失败——未被通扫命中：\n${missing.join('\n') || '  无'}\n`
      + `命中但对不上源文本：${extra.join(', ') || '无'}`);
  }
}

/**
 * 通扫 `srcRoot` 下所有源文件的模板字面量，找出全部 `var<uniform>` 绑定及其
 * struct（跨文件插值的常量按导入图展开），对每个 struct 计算两种规则下的布局。
 * 任一步解析 / 求值 / 覆盖对账失败都抛错。
 */
export function scanUniformBindings(srcRoot: string): UniformScan {
  const graph = new SourceGraph(srcRoot);
  const found = new Map<string, UniformBinding>(); // key = 绝对路径:TS 偏移
  let templateCount = 0;
  const files = collectSourceFiles(srcRoot).map((p) => graph.load(p)).filter((idx): idx is FileIndex => idx !== null);
  for (const idx of files) {
    for (const node of idx.templates) {
      const pieces = templatePieces(graph, node);
      const blanked = blankWgslComments(pieces.map((p) => p.text).join(''));
      if (!blanked.includes(UNIFORM_TOKEN)) continue;
      templateCount++;
      const defs = collectWgslDefs(blanked);
      const bindingRe = /var<uniform>\s+([A-Za-z_]\w*)\s*:\s*([^;]+?)\s*;/g;
      let m: RegExpExecArray | null;
      while ((m = bindingRe.exec(blanked)) !== null) {
        const where = mapOffset(pieces, m.index);
        if (!where) throw new Error(`${idx.rel}：var<uniform> 绑定落在无法静态求值的插值里（${ownerLabel(node, idx.sf)}）`);
        const key = `${slash(where.file)}:${where.start}`;
        if (found.has(key)) continue;
        const typeName = m[2].trim();
        const { def } = resolveBindingStruct(typeName, defs);
        const structAt = mapOffset(pieces, def.offset);
        if (!structAt) throw new Error(`${idx.rel}：struct ${def.name} 的定义落在占位符上`);
        const readMembers = new Set<string>();
        for (const access of blanked.matchAll(new RegExp(`\\b${m[1]}\\.(\\w+)`, 'g'))) {
          readMembers.add(access[1]);
        }
        const binding: UniformBinding = {
          file: slash(relative(srcRoot, where.file)),
          line: graph.lineOf(where.file, where.start),
          owner: ownerLabel(node, idx.sf),
          varName: m[1],
          typeName,
          structFile: slash(relative(srcRoot, structAt.file)),
          structLine: graph.lineOf(structAt.file, structAt.start),
          def,
          readMembers: [...readMembers],
          sensitivity: ruleSensitivity(def, defs),
        };
        found.set(key, binding);
      }
    }
  }
  for (const idx of files) {
    const keys = new Set<string>();
    for (const key of found.keys()) if (key.startsWith(`${slash(idx.path)}:`)) keys.add(key);
    crossCheckCoverage(idx, keys);
  }
  const structKeys = new Set([...found.values()].map((b) => `${b.structFile}:${b.def.offset}:${b.def.name}`));
  return {
    srcRoot,
    bindings: [...found.values()],
    structCount: structKeys.size,
    fileCount: files.length,
    templateCount,
  };
}
