/**
 * XmlDocument.spec.ts —— 迷你 XML 解析器（src/xml/XmlDocument.ts）单元测试。
 *
 * 覆盖：元素 / 属性 / 自闭合 / 注释 / PI / DOCTYPE / CDATA / 五种预定义实体 /
 * 十进制与十六进制数字实体（含单遍解码）/ 命名空间前缀剥离（元素与属性）/
 * 树查询助手 / 坏 XML 抛带行列号错误。
 *
 * 红-proof 思路（本文件所有用例都按「能拦住真实退化」编写，主会话可手工验证）：
 * - 若 decodeEntities 递归解码，`&amp;lt;` 用例会得到 `<` 而不是 `&lt;` → 红；
 * - 若注释跳过逻辑漏掉 `<!--`，`<root><!-- <bad> --><x>1</x></root>` 会因非法标签红；
 * - 若属性本地名不剥离前缀，`xlink:href` 断言会红；
 * - 若坏 XML 不抛错，各反例 `toThrow` 会红。
 */
import { describe, expect, it } from 'vitest';
import { parseXml, XmlElement } from '../../src/xml/XmlDocument';

describe('parseXml 基本结构', () => {
  it('解析嵌套元素、属性、文本与树查询助手', () => {
    const root = parseXml(
      '<Capabilities version="1.0.0"><Contents><Layer><Identifier>img</Identifier>' +
        '<Title>Image</Title><Format>image/png</Format></Layer>' +
        '<Layer><Identifier>alt</Identifier></Layer></Contents></Capabilities>'
    );
    expect(root).toBeInstanceOf(XmlElement);
    expect(root.name).toBe('Capabilities');
    expect(root.attr('version')).toBe('1.0.0');
    expect(root.attr('missing')).toBeUndefined();
    const contents = root.child('Contents');
    expect(contents).not.toBeNull();
    expect(root.child('Nope')).toBeNull();
    const layers = contents!.childrenNamed('Layer');
    expect(layers.map((l) => l.child('Identifier')!.textContent)).toEqual(['img', 'alt']);
    expect(layers[0].child('Title')!.textContent).toBe('Image');
    expect(root.descendantsNamed('Format').map((f) => f.textContent)).toEqual(['image/png']);
    expect(layers[0].children.map((c) => c.name)).toEqual(['Identifier', 'Title', 'Format']);
  });

  it('自闭合标签、注释、PI（含 XML 声明）与首尾空白', () => {
    const root = parseXml(
      '﻿<?xml version="1.0" encoding="UTF-8"?>\n' +
        '<!-- 顶部注释 <not-a-tag> -->\n' +
        '<root>\n  <empty/>\n  <!-- 中间 <bad> -->\n  <done />\n</root>\n'
    );
    expect(root.name).toBe('root');
    expect(root.children.map((c) => c.name)).toEqual(['empty', 'done']);
    expect(root.child('empty')!.text).toBe('');
    expect(root.child('empty')!.children).toEqual([]);
    expect(root.text.trim()).toBe('');
    // 注释里的 <bad> 不得被当成标签
    expect(root.children).toHaveLength(2);
  });

  it('DOMParser 风格 DOCTYPE（含内部子集与引号里的 >）整体跳过', () => {
    const root = parseXml(
      '<!DOCTYPE Capabilities [ <!ENTITY gt ">"> <!ELEMENT a (#PCDATA)> ]>\n<Capabilities><Title>x</Title></Capabilities>'
    );
    expect(root.name).toBe('Capabilities');
    expect(root.child('Title')!.text).toBe('x');
  });

  it('CDATA 原样保留（不解码实体、不解析标签）', () => {
    const root = parseXml('<root><a><![CDATA[<not-a-tag> &amp; &#65;]]></a><b>x</b></root>');
    const a = root.child('a')!;
    expect(a.text).toBe('<not-a-tag> &amp; &#65;');
    expect(a.children).toHaveLength(0);
    expect(a.textContent).toBe('<not-a-tag> &amp; &#65;');
  });

  it('直接文本 text 与子树 textContent 区分，多个文本节点拼接', () => {
    const root = parseXml('<a>前<b>中</b>后<c>尾</c></a>');
    expect(root.text).toBe('前后');
    expect(root.textContent).toBe('前中后尾');
    expect(root.child('b')!.textContent).toBe('中');
  });

  it('最大嵌套深度 512：513 层抛带行列号的错误，512 层仍可解析', () => {
    const deep = (depth: number): string => '<a>'.repeat(depth) + '</a>'.repeat(depth);
    expect(() => parseXml('\n' + deep(513))).toThrow(/nesting too deep.*line 2, column \d+/);
    const root = parseXml(deep(512));
    expect(root.name).toBe('a');
  });
});

describe('命名空间与属性', () => {
  it('元素名与属性名按本地名归一，xmlns 声明丢弃', () => {
    const root = parseXml(
      '<ows:Capabilities xmlns:ows="http://www.opengis.net/ows/1.1" ' +
        'xmlns:xlink="http://www.w3.org/1999/xlink" ' +
        'xmlns="http://www.opengis.net/wmts/1.0">' +
        '<ows:Operation name="GetTile"><ows:DCP><ows:HTTP>' +
        '<ows:Get xlink:href="https://example.com/wmts?"/>' +
        '</ows:HTTP></ows:DCP></ows:Operation></ows:Capabilities>'
    );
    expect(root.name).toBe('Capabilities');
    expect(root.children[0].name).toBe('Operation');
    expect(root.children[0].attr('name')).toBe('GetTile');
    const get = root.descendantsNamed('Get')[0];
    expect(get.attr('href')).toBe('https://example.com/wmts?');
    // xmlns 声明不入属性表
    expect(Object.keys(root.attributes).filter((k) => k === 'xmlns' || k === 'xlink')).toEqual([]);
  });

  it('属性值解码单双引号与实体；同本地名重复时保留先出现的', () => {
    const root = parseXml(
      '<root a="x &amp; &quot;y&quot; &apos;z&apos;" b=\'less &lt; greater &gt;\' ' +
        'xlink:href="first" href="second"><child k="&#65;&#x42;&#x1F600;"/></root>'
    );
    expect(root.attr('a')).toBe('x & "y" \'z\'');
    expect(root.attr('b')).toBe('less < greater >');
    expect(root.attr('href')).toBe('first');
    expect(root.child('child')!.attr('k')).toBe('AB\u{1F600}');
  });

  it('实体只做单遍解码（&amp;lt; 不得二次解成 <）', () => {
    const root = parseXml('<root v="&amp;lt;">&amp;lt;&amp;amp;</root>');
    expect(root.text).toBe('&lt;&amp;');
    expect(root.attr('v')).toBe('&lt;');
  });
});

describe('坏 XML 抛错（带行列号）', () => {
  const badCases: Array<[string, string, RegExp]> = [
    ['未闭合元素', '<a><b></b>', /unclosed element <a>/],
    ['结束标签不匹配', '<a><b></a></b>', /mismatched closing tag <\/a> for <b>/],
    ['多余结束标签', '<a/></a>', /unexpected closing tag <\/a>/],
    ['结束标签畸形属性', '<a></a x>', /malformed closing tag/],
    ['未闭合注释', '<a><!-- oops</a>', /unterminated comment/],
    ['未闭合 CDATA', '<a><![CDATA[oops</a>', /unterminated CDATA/],
    ['根外 CDATA', '<![CDATA[x]]>', /CDATA section outside/],
    ['未闭合 PI', '<?xml version="1.0"', /unterminated processing instruction/],
    ['根外文本', 'junk<a/>', /unexpected text outside/],
    ['根后文本', '<a/>junk', /unexpected text outside/],
    ['多个根元素', '<a/><b/>', /multiple root elements/],
    ['无根元素', '  <!-- only comment -->  ', /no root element/],
    ['空输入', '', /no root element/],
    ['未知实体', '<a>&nbsp;</a>', /unknown entity &nbsp;/],
    ['缺分号实体', '<a>&amp</a>', /unterminated entity reference/],
    ['非法十进制字符引用', '<a>&#xZZ;</a>', /invalid numeric entity/],
    ['越界字符引用', '<a>&#x110000;</a>', /invalid character reference/],
    ['代理区字符引用', '<a>&#55296;</a>', /invalid character reference/],
    ['0 字符引用', '<a>&#0;</a>', /invalid character reference/],
    ['属性缺引号', '<a x=1/>', /expected quoted value/],
    ['属性缺等号', '<a x />', /expected '=' after attribute/],
    ['属性值未闭合', '<a x="1/>', /unterminated value/],
    ['起始标签未闭合', '<a x="1"', /unterminated tag <a>/],
    ['非法标签名', '< 1/>', /invalid tag name/],
    ['非法声明', '<!ENTITY x "y">', /unsupported declaration/],
    ['DOCTYPE 未闭合', '<!DOCTYPE a', /unterminated DOCTYPE/],
  ];

  for (const [label, xml, re] of badCases) {
    it(`拒绝：${label}`, () => {
      expect(() => parseXml(xml)).toThrow(re);
    });
  }

  it('错误信息包含行号与列号', () => {
    expect(() => parseXml('<a>\n  <b>\n</a>')).toThrow(/line 3, column 1/);
    expect(() => parseXml('<a>\n  <b>\n')).toThrow(/unclosed element <b>.*line 3/);
  });

  it('非字符串输入抛 TypeError', () => {
    expect(() => parseXml(123 as unknown as string)).toThrow(TypeError);
  });
});
