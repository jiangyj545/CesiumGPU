import { describe, expect, it } from 'vitest';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

/**
 * 示例页「归一化 ECEF 逆变换」约定静态守卫（2026-11-23 96/92 页数值错位防回归）：
 *  - 引擎自 2026-10-22（600f5ef）起 ecefFromLonLatHeight / Camera.resolveDestination
 *    统一为 TRUE WGS84 椭球参数化（x = n·cosφ·cosλ，y = n·cosφ·sinλ，
 *    z = n(1−e²)·sinφ，高度沿径向缩放 s = 1 + h/R）。示例页若仍按旧的「y/z 逐
 *    分量乘/除 ρ」线性压扁约定手写逆解，就是纯数值错位：页面内联
 *    <script type="module"> 是纯 JS，不在 tsconfig include（src）内；即便进 tsc
 *    也没有任何类型错误，运行时同样不报错——编译器与运行时都抓不到，只有画面
 *    「悄悄偏掉」；
 *  - 两个真实症状：96_oceanFFT 的 35 m 英雄机位被反解成 +11454 m（纬度偏
 *    0.147°），潜水后点「上浮」相机飞到 11.4 km 高空一片灰霾；92_floodSim 矩形
 *    框选分析区纬度整体偏 ~0.147°（≈19 km）；
 *  - 正确逆解（与引擎正变换严格互逆）：lon = atan2(y, x)，
 *    lat = atan2(z, (1−e²)·hypot(x, y))，h = (|p| / surfaceRadius − 1)·R。
 * 规则：对归一化 ECEF 的 y/z 分量（.y / .z / [1] / [2]）除以极/赤半轴比常量
 * （POLAR_RATIO / RHO / PR）即旧约定特征。**有意不纳入**「正变换乘 ρ」写法
 * （如 `Math.sin(lat) * RHO * s`，见于 36_modelAnimation / 37_smallScene）——那是
 * 另一类已知遗留，纳入会让守卫一上来就红。与 WGSL 守卫同哲学：宁可漏报，不可
 * 误报阻塞 CI（先剥 HTML 注释、JS 注释与字符串字面量再扫描）。
 */

const EXAMPLES_ROOT = join(__dirname, '../../public/examples');

/** 旧约定特征：y/z 分量访问器（.y / .z / [1] / [2]）后紧跟「/ 极赤半轴比常量」。 */
const OLD_INVERSE_RE = /(?:\.\s*[yz]|\[\s*[12]\s*\])\s*\/\s*(?:POLAR_RATIO|RHO|PR)\b/;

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

/** 扫描一段内联 <script> 代码，逐行匹配旧约定特征。返回「label:文件行号: 行文本」
 *  （startLine = 该段首行在文件中的行号，1 起）。 */
function scanScript(js: string, label: string, startLine = 1): string[] {
    const rawLines = js.split('\n');
    const hits: string[] = [];
    stripJsCommentsAndStrings(js).split('\n').forEach((line, i) => {
        if (OLD_INVERSE_RE.test(line)) hits.push(`${label}:${startLine + i}: ${rawLines[i].trim()}`);
    });
    return hits;
}

/** 扫描单个示例页 HTML 文本：只看 <script>…</script> 内联内容（外部 src 脚本的
 *  脚本体为空，自然无命中），HTML 注释整段抹空。 */
function scanExampleHtml(html: string, label: string): string[] {
    const src = html.replace(/<!--[\s\S]*?-->/g, blankKeepNewlines);
    const hits: string[] = [];
    const re = /<script\b[^>]*>([\s\S]*?)<\/script>/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(src)) !== null) {
        const body = m[1];
        const bodyStart = m.index + m[0].length - body.length - '</script>'.length;
        hits.push(...scanScript(body, label, src.slice(0, bodyStart).split('\n').length));
    }
    return hits;
}

describe('示例页归一化 ECEF 逆变换约定守卫', () => {
    it('public/examples 全部页面无「y/z 分量除以 ρ」旧约定逆解', () => {
        const files = readdirSync(EXAMPLES_ROOT).filter((n) => n.endsWith('.html'));
        expect(files.length).toBeGreaterThan(50); // 采样健全性：示例目录齐全（当前 106 页）
        const hits: string[] = [];
        for (const name of files) {
            hits.push(...scanExampleHtml(readFileSync(join(EXAMPLES_ROOT, name), 'utf8'), name));
        }
        expect(
            hits,
            `旧约定 ECEF 逆解（改用 TRUE WGS84 逆解，参考 96_oceanFFT ecefToLonLatHeight / 92_floodSim lonLatOf）：\n${hits.join('\n')}`,
        ).toHaveLength(0);
    });

    it('守卫自检：能捕获 96/92 页历史坏模式（含行号定位）', () => {
        // 96 页旧实现：数组下标访问，单行两处
        const bad96 = [
            'const POLAR_RATIO = 6356752.3142 / 6378137;',
            'const y = p[1] / POLAR_RATIO, z = p[2] / POLAR_RATIO;',
            'const lon = Math.atan2(y, p[0]) * 180 / Math.PI;',
        ].join('\n');
        const hits96 = scanScript(bad96, '96_old', 40);
        expect(hits96).toHaveLength(1);
        expect(hits96[0]).toBe('96_old:41: const y = p[1] / POLAR_RATIO, z = p[2] / POLAR_RATIO;');
        // 92 页旧实现：Cartesian3 属性访问，分两行
        const bad92 = ['const y = p.y / POLAR_RATIO;', 'const z = p.z / POLAR_RATIO;'].join('\n');
        expect(scanScript(bad92, '92_old')).toEqual([
            '92_old:1: const y = p.y / POLAR_RATIO;',
            '92_old:2: const z = p.z / POLAR_RATIO;',
        ]);
        // 其他常量名 + 操作符两侧任意空白
        expect(scanScript('lat = Math.atan2(p.z / RHO, hypot(p.x, p.y /PR));', 'x')).toHaveLength(1);
    });

    it('守卫自检：真椭球逆解与「正变换乘 ρ」不误报', () => {
        const good = [
            'const e2 = 1 - POLAR_RATIO * POLAR_RATIO;',
            'const lat = Math.atan2(p.z, (1 - E2) * Math.hypot(p.x, p.y)) * 180 / Math.PI;',
            'return [lon, lat, (Math.hypot(p[0], p[1], p[2]) / surface - 1) * R_EARTH];',
            'Math.cos(lat * rad) * Math.sin(lon * rad) * RHO * s,', // 正变换乘 ρ：已知遗留，有意不纳入
        ].join('\n');
        expect(scanScript(good, 'good')).toHaveLength(0);
    });

    it('守卫自检：HTML 注释 / JS 注释 / 字符串里的旧写法文本不算违规，其后真实代码仍可检出', () => {
        const page = [
            '<!-- <script>const t = p.y / POLAR_RATIO;</script> -->',
            '<script type="module">',
            "const u = 'https://example.com/a'; // p.z / POLAR_RATIO 已废弃",
            '/* p[1] / POLAR_RATIO */ const k = `${p.x} / RHO`;',
            'const bad = p.y / POLAR_RATIO;',
            '</script>',
        ].join('\n');
        expect(scanExampleHtml(page, 'sample')).toEqual(['sample:5: const bad = p.y / POLAR_RATIO;']);
    });
});
