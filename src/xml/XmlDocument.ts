/**
 * XmlDocument.ts - 零依赖的迷你 XML 解析器（纯函数，node 可测）。
 *
 * 只实现引擎内部需要的子集：元素 / 属性 / 自闭合标签 / 注释 / 处理指令（PI）/
 * CDATA / 五种预定义实体（amp lt gt quot apos）/ 十进制与十六进制数字实体；
 * DOCTYPE 声明整体跳过（不解析自定义实体）。输入已是 JS 字符串，不做字符编码转换。
 *
 * 命名空间：元素名与属性名统一按「本地名」归一（剥离前缀，`ows:Operation` →
 * `Operation`、`xlink:href` → `href`）；`xmlns` 与 `xmlns:*` 声明丢弃。匹配大小写敏感
 * （XML 语义）。文本与属性值里的实体只做单遍解码（`&amp;lt;` → `&lt;`，不会二次
 * 解码成 `<`）。
 *
 * 不合法结构一律抛出带行列号的 Error：未闭合标签 / 标签不匹配 / 未闭合注释、CDATA、
 * PI / 未知实体 / 非法字符引用 / 根外文本 / 多个根元素 / 非法属性名或属性值。
 */

/** XML 元素内容片段：文本节点（已解码）或子元素，按文档顺序排列。 */
type XmlContentPart = string | XmlElement;

/** XML 元素节点（元素名与属性名均按本地名存储，命名空间前缀已剥离）。 */
export class XmlElement {
  /** 本地名（例如 `<ows:Operation>` 为 `Operation`）。 */
  readonly name: string;
  /** 属性表（键为本地名，值已解码实体；`xmlns` 声明与重复本地名后者忽略）。 */
  readonly attributes: Readonly<Record<string, string>>;
  /** 直接子元素（文档顺序）。 */
  readonly children: readonly XmlElement[];
  /** 本元素的直接文本节点拼接（不含子元素文本；CDATA 内容原样保留）。 */
  readonly text: string;
  /** 按文档顺序的文本节点与子元素（textContent 靠它保持交错顺序）。 */
  private readonly content: readonly XmlContentPart[];

  constructor(
    name: string,
    attributes: Record<string, string>,
    content: ReadonlyArray<string | XmlElement>
  ) {
    this.name = name;
    this.attributes = attributes;
    this.content = content.slice();
    const children: XmlElement[] = [];
    let directText = '';
    for (const part of content) {
      if (typeof part === 'string') directText += part;
      else children.push(part);
    }
    this.children = children;
    this.text = directText;
  }

  /** 按本地名取属性值；不存在返回 `undefined`。 */
  attr(name: string): string | undefined {
    return this.attributes[name];
  }

  /** 第一个本地名匹配的直接子元素；不存在返回 `null`。 */
  child(name: string): XmlElement | null {
    for (const c of this.children) {
      if (c.name === name) return c;
    }
    return null;
  }

  /** 全部本地名匹配的直接子元素（文档顺序）。 */
  childrenNamed(name: string): XmlElement[] {
    return this.children.filter((c) => c.name === name);
  }

  /** 深度优先遍历全部后代元素（不含自身），按文档顺序返回本地名匹配者。 */
  descendantsNamed(name: string): XmlElement[] {
    const out: XmlElement[] = [];
    const visit = (el: XmlElement): void => {
      for (const c of el.children) {
        if (c.name === name) out.push(c);
        visit(c);
      }
    };
    visit(this);
    return out;
  }

  /** 子树全部文本节点按文档顺序拼接（文本与子元素交错处保持原文顺序）。 */
  get textContent(): string {
    let out = '';
    for (const part of this.content) {
      out += typeof part === 'string' ? part : part.textContent;
    }
    return out;
  }
}

/** XML 名称首字符（ASCII 字母 / 下划线 / 冒号 / 非 ASCII 码点）。 */
function isNameStart(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (
    (code >= 65 && code <= 90) || // A-Z
    (code >= 97 && code <= 122) || // a-z
    code === 95 || // _
    code === 58 || // :
    code >= 0xc0
  );
}

/** XML 名称后续字符（首字符集合 + 数字 / 连字符 / 点）。 */
function isNameChar(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    (code >= 48 && code <= 57) || // 0-9
    code === 95 || // _
    code === 58 || // :
    code === 45 || // -
    code === 46 || // .
    code >= 0xc0
  );
}

/** XML 空白字符（不含 Unicode 全角空白，按 XML 1.0 的 S 产生式）。 */
function isWhitespace(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r';
}

/** 取 QName 的本地名（剥离第一个冒号之前的前缀；无冒号原样返回）。 */
function localName(raw: string): string {
  const idx = raw.lastIndexOf(':');
  return idx >= 0 ? raw.slice(idx + 1) : raw;
}

/** 构造带源码行列号的解析错误。 */
function xmlError(text: string, index: number, message: string): Error {
  const clamped = Math.max(0, Math.min(index, text.length));
  let line = 1;
  let lineStart = 0;
  for (let k = 0; k < clamped; k += 1) {
    if (text.charCodeAt(k) === 10) {
      line += 1;
      lineStart = k + 1;
    }
  }
  const column = clamped - lineStart + 1;
  return new Error(`parseXml: ${message} at line ${line}, column ${column}`);
}

/** 校验并返回数字字符引用的码点字符串。 */
function codePointToString(cp: number, body: string, source: string, index: number): string {
  if (!Number.isInteger(cp) || cp <= 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
    throw xmlError(source, index, `invalid character reference &${body};`);
  }
  return String.fromCodePoint(cp);
}

/** 解码单个实体体（`&` 与 `;` 之间的内容）。 */
function decodeEntityBody(body: string, source: string, index: number): string {
  if (body === 'amp') return '&';
  if (body === 'lt') return '<';
  if (body === 'gt') return '>';
  if (body === 'quot') return '"';
  if (body === 'apos') return "'";
  if (body.startsWith('#x') || body.startsWith('#X')) {
    const hex = body.slice(2);
    if (!/^[0-9a-fA-F]+$/.test(hex)) {
      throw xmlError(source, index, `invalid numeric entity &${body};`);
    }
    return codePointToString(parseInt(hex, 16), body, source, index);
  }
  if (body.startsWith('#')) {
    const dec = body.slice(1);
    if (!/^[0-9]+$/.test(dec)) {
      throw xmlError(source, index, `invalid numeric entity &${body};`);
    }
    return codePointToString(parseInt(dec, 10), body, source, index);
  }
  throw xmlError(source, index, `unknown entity &${body};`);
}

/**
 * 单遍解码文本或属性值里的实体引用。`&amp;lt;` 只解成 `&lt;`（不递归）。
 * 未知实体、缺分号、非法数字字符引用一律抛错。
 *
 * @param raw 待解码片段（不含外围引号）
 * @param source 完整源文本（仅用于错误定位）
 * @param sourceIndex `raw` 在 `source` 中的起始下标
 */
function decodeEntities(raw: string, source: string, sourceIndex: number): string {
  if (raw.indexOf('&') < 0) return raw;
  let out = '';
  let i = 0;
  while (i < raw.length) {
    const amp = raw.indexOf('&', i);
    if (amp < 0) {
      out += raw.slice(i);
      break;
    }
    out += raw.slice(i, amp);
    const semi = raw.indexOf(';', amp + 1);
    if (semi < 0) {
      throw xmlError(source, sourceIndex + amp, 'unterminated entity reference');
    }
    out += decodeEntityBody(raw.slice(amp + 1, semi), source, sourceIndex + amp);
    i = semi + 1;
  }
  return out;
}

/** 从 `start` 读一个 XML 名称（QName，含前缀），返回原文。 */
function readName(text: string, start: number, what: string): string {
  const n = text.length;
  if (start >= n || !isNameStart(text[start])) {
    throw xmlError(text, start, `invalid ${what} name`);
  }
  let k = start + 1;
  while (k < n && isNameChar(text[k])) k += 1;
  return text.slice(start, k);
}

/** 解析起始标签（含属性与自闭合判定）。 */
interface OpenTag {
  rawName: string;
  name: string;
  attributes: Record<string, string>;
  selfClosing: boolean;
  /** 标签结束（`>` 之后）的下标。 */
  end: number;
}

function parseOpenTag(text: string, start: number): OpenTag {
  const n = text.length;
  let k = start + 1;
  const rawName = readName(text, k, 'tag');
  k += rawName.length;
  const attributes: Record<string, string> = {};
  let selfClosing = false;
  for (;;) {
    while (k < n && isWhitespace(text[k])) k += 1;
    if (k >= n) throw xmlError(text, start, `unterminated tag <${rawName}>`);
    const ch = text[k];
    if (ch === '>') {
      k += 1;
      break;
    }
    if (ch === '/') {
      if (text[k + 1] !== '>') throw xmlError(text, k, `expected '/>' in tag <${rawName}>`);
      selfClosing = true;
      k += 2;
      break;
    }
    const rawAttr = readName(text, k, 'attribute');
    k += rawAttr.length;
    while (k < n && isWhitespace(text[k])) k += 1;
    if (text[k] !== '=') {
      throw xmlError(text, k, `expected '=' after attribute '${rawAttr}' in tag <${rawName}>`);
    }
    k += 1;
    while (k < n && isWhitespace(text[k])) k += 1;
    const quote = text[k];
    if (quote !== '"' && quote !== "'") {
      throw xmlError(text, k, `expected quoted value for attribute '${rawAttr}' in tag <${rawName}>`);
    }
    const valueStart = k + 1;
    const valueEnd = text.indexOf(quote, valueStart);
    if (valueEnd < 0) {
      throw xmlError(text, k, `unterminated value for attribute '${rawAttr}' in tag <${rawName}>`);
    }
    const value = decodeEntities(text.slice(valueStart, valueEnd), text, valueStart);
    k = valueEnd + 1;
    if (rawAttr === 'xmlns' || rawAttr.startsWith('xmlns:')) continue;
    const key = localName(rawAttr);
    if (!(key in attributes)) attributes[key] = value;
  }
  return { rawName, name: localName(rawName), attributes, selfClosing, end: k };
}

/** 跳过 `<!DOCTYPE ...>`（含内部子集 `[ ... ]`），返回声明之后的下标。 */
function skipDoctype(text: string, start: number): number {
  const n = text.length;
  let k = start + '<!DOCTYPE'.length;
  let bracketDepth = 0;
  while (k < n) {
    const ch = text[k];
    if (ch === '"' || ch === "'") {
      const end = text.indexOf(ch, k + 1);
      if (end < 0) throw xmlError(text, start, 'unterminated DOCTYPE');
      k = end + 1;
      continue;
    }
    if (ch === '[') {
      bracketDepth += 1;
      k += 1;
      continue;
    }
    if (ch === ']') {
      if (bracketDepth > 0) bracketDepth -= 1;
      k += 1;
      continue;
    }
    if (ch === '>' && bracketDepth === 0) return k + 1;
    k += 1;
  }
  throw xmlError(text, start, 'unterminated DOCTYPE');
}

/** 解析过程中的元素栈帧。 */
interface ParseFrame {
  rawName: string;
  name: string;
  attributes: Record<string, string>;
  content: XmlContentPart[];
}

/** 最大元素嵌套深度（防止恶意/破损文档把调用栈撑爆）。 */
const MAX_ELEMENT_DEPTH = 512;

/**
 * 解析 XML 文本为迷你 DOM（纯函数，无副作用）。
 *
 * 支持：元素 / 属性 / 自闭合 / 注释 / PI / CDATA / DOCTYPE 跳过 / 预定义与数字实体。
 * 元素与属性按本地名归一（剥离命名空间前缀）。任何结构错误抛带行列号的 Error。
 *
 * @param text XML 源文本
 * @returns 根元素
 */
export function parseXml(text: string): XmlElement {
  if (typeof text !== 'string') {
    throw new TypeError('parseXml: input must be a string');
  }
  const n = text.length;
  let i = text.charCodeAt(0) === 0xfeff ? 1 : 0; // 跳过 BOM
  const stack: ParseFrame[] = [];
  let root: XmlElement | null = null;

  /** 把解析完的子元素挂到父帧（按文档顺序追加）；与相邻文本合并成单个文本节点。 */
  const pushText = (frame: ParseFrame, text: string): void => {
    if (text.length === 0) return;
    const last = frame.content[frame.content.length - 1];
    if (typeof last === 'string') frame.content[frame.content.length - 1] = last + text;
    else frame.content.push(text);
  };

  /** 把解析完的元素挂到父帧或作为根。 */
  const attach = (element: XmlElement, index: number): void => {
    if (stack.length > 0) {
      stack[stack.length - 1].content.push(element);
      return;
    }
    if (root !== null) throw xmlError(text, index, 'multiple root elements');
    root = element;
  };

  while (i < n) {
    if (text[i] !== '<') {
      // 文本节点：读到下一个 '<'
      const next = text.indexOf('<', i);
      const end = next < 0 ? n : next;
      const raw = text.slice(i, end);
      if (stack.length === 0) {
        if (raw.trim().length > 0) {
          throw xmlError(text, i, 'unexpected text outside the root element');
        }
      } else {
        const decoded = decodeEntities(raw, text, i);
        pushText(stack[stack.length - 1], decoded);
      }
      i = end;
      continue;
    }

    // 以下 text[i] === '<'
    if (text.startsWith('<!--', i)) {
      const end = text.indexOf('-->', i + 4);
      if (end < 0) throw xmlError(text, i, 'unterminated comment');
      i = end + 3;
      continue;
    }
    if (text.startsWith('<![CDATA[', i)) {
      if (stack.length === 0) throw xmlError(text, i, 'CDATA section outside the root element');
      const end = text.indexOf(']]>', i + 9);
      if (end < 0) throw xmlError(text, i, 'unterminated CDATA section');
      pushText(stack[stack.length - 1], text.slice(i + 9, end));
      i = end + 3;
      continue;
    }
    if (text.startsWith('<?', i)) {
      const end = text.indexOf('?>', i + 2);
      if (end < 0) throw xmlError(text, i, 'unterminated processing instruction');
      i = end + 2;
      continue;
    }
    if (text.startsWith('<!', i)) {
      if (/^<!DOCTYPE/i.test(text.slice(i, i + 9))) {
        i = skipDoctype(text, i);
        continue;
      }
      throw xmlError(text, i, 'unsupported declaration');
    }

    if (text.startsWith('</', i)) {
      const closeStart = i;
      let k = i + 2;
      const rawName = readName(text, k, 'closing tag');
      k += rawName.length;
      while (k < n && isWhitespace(text[k])) k += 1;
      if (text[k] !== '>') throw xmlError(text, closeStart, `malformed closing tag </${rawName}`);
      const frame = stack.pop();
      if (frame === undefined) throw xmlError(text, closeStart, `unexpected closing tag </${rawName}>`);
      if (frame.rawName !== rawName) {
        throw xmlError(text, closeStart, `mismatched closing tag </${rawName}> for <${frame.rawName}>`);
      }
      const element = new XmlElement(frame.name, frame.attributes, frame.content);
      attach(element, closeStart);
      i = k + 1;
      continue;
    }

    // 起始标签
    const tagStart = i;
    const tag = parseOpenTag(text, i);
    i = tag.end;
    if (tag.selfClosing) {
      attach(new XmlElement(tag.name, tag.attributes, []), tagStart);
    } else {
      if (stack.length >= MAX_ELEMENT_DEPTH) {
        throw xmlError(text, tagStart, `element nesting too deep (max ${MAX_ELEMENT_DEPTH})`);
      }
      stack.push({
        rawName: tag.rawName,
        name: tag.name,
        attributes: tag.attributes,
        content: [],
      });
    }
  }

  if (stack.length > 0) {
    throw xmlError(text, n, `unclosed element <${stack[stack.length - 1].rawName}>`);
  }
  if (root === null) throw xmlError(text, 0, 'no root element');
  return root;
}

export default parseXml;
