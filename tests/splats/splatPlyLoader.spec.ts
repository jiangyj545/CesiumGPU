// SplatPlyLoader 测试（Task 3）：PLY 头解析、解码算式、通道重排、错误路径与球谐封顶。
import { describe, expect, it } from 'vitest';
import { parseSplatPly, readSplatPlyHeader } from '../../src/splats/SplatPlyLoader';
import { SPLAT_SH_WORDS, unpackShF16 } from '../../src/splats/SplatData';
import { SAMPLE_SPLATS, buildSplatPly } from './splatFixtures';

describe('PLY 头', () => {
  it('binary_little_endian + 9 个 f_rest → 阶数 1、顶点数 2、头长度', () => {
    const text = new TextDecoder().decode(buildSplatPly({ format: 'binary_little_endian', splats: SAMPLE_SPLATS, fRestCount: 9 }));
    const head = text.slice(0, text.indexOf('end_header\n') + 11);
    const h = readSplatPlyHeader(head);
    expect(h.format).toBe('binary_little_endian');
    expect([h.vertexCount, h.shDegree, h.headerBytes]).toEqual([2, 1, head.length]);
    expect(h.properties).toHaveLength(23);
  });

  it('f_rest 个数 → 阶数：72→4、45→3、24→2、9→1、0→0', () => {
    for (const [n, deg] of [[72, 4], [45, 3], [24, 2], [9, 1], [0, 0]] as const) {
      const text = new TextDecoder().decode(buildSplatPly({ format: 'binary_little_endian', splats: SAMPLE_SPLATS, fRestCount: n }));
      const head = text.slice(0, text.indexOf('end_header\n') + 11);
      expect(readSplatPlyHeader(head).shDegree).toBe(deg);
      expect(readSplatPlyHeader(head).properties).toHaveLength(14 + n);
    }
  });

  it('缺 end_header / 不是 ply 开头 → throw', () => {
    expect(() => readSplatPlyHeader('ply\nformat ascii 1.0\n')).toThrow(/end_header/);
    expect(() => readSplatPlyHeader('format ascii 1.0\nend_header\n')).toThrow(/ply/);
  });

  it('缺必需属性 opacity → throw /opacity/', () => {
    const text = new TextDecoder().decode(buildSplatPly({ format: 'binary_little_endian', splats: SAMPLE_SPLATS, dropProps: ['opacity'] }));
    const head = text.slice(0, text.indexOf('end_header\n') + 11);
    expect(() => readSplatPlyHeader(head)).toThrow(/opacity/);
  });

  it('不支持的属性类型 → throw', () => {
    const head = 'ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty char x\nend_header\n';
    expect(() => readSplatPlyHeader(head)).toThrow(/不支持的 PLY 属性类型/);
  });

  it('element 计数不是非负安全整数（abc）→ throw，带 element 名与原始 token（I2）', () => {
    const head = 'ply\nformat ascii 1.0\nelement vertex abc\nend_header\n';
    expect(() => readSplatPlyHeader(head)).toThrow(/vertex/);
    expect(() => readSplatPlyHeader(head)).toThrow(/abc/);
    expect(() => readSplatPlyHeader(head)).toThrow(/vertex.*abc/);
  });
});

describe('PLY 解码', () => {
  it('binary：exp 尺度、sigmoid 不透明度、(w,x,y,z)→归一、基色 = 0.5 + SH_C0·f_dc、重定心', async () => {
    const d = await parseSplatPly(buildSplatPly({ format: 'binary_little_endian', splats: SAMPLE_SPLATS, fRestCount: 0 }));
    expect([d.count, d.maxShDegree]).toEqual([2, 0]);
    expect(d.source).toEqual({ format: 'ply' });
    expect(d.coordinateSystem).toBe(null);
    expect(d.center).toEqual([2, 3, 4]);
    const s1 = d.statics.subarray(16, 32);
    expect([...s1.slice(0, 3)]).toEqual([1, 1, 1]);
    expect(s1[3]).toBeCloseTo(1 / (1 + Math.exp(-2)), 6);
    for (const [i, v] of [2, 1, 0.5].entries()) expect(s1[4 + i]).toBeCloseTo(v, 6);
    expect([...s1.slice(8, 12)]).toEqual([1, 0, 0, 0]);
    const C0 = 0.28209479177387814;
    expect(s1[12]).toBeCloseTo(0.5 + C0 * 0.5, 6);
    expect(s1[13]).toBeCloseTo(0.5 - C0 * 0.5, 6);
    expect(s1[14]).toBe(0.5);
    expect(d.sh).toHaveLength(0);
  });

  it('f_rest 通道优先 → 系数优先（3k + c）', async () => {
    const splats = [SAMPLE_SPLATS[0], { ...SAMPLE_SPLATS[1], fRest: [10, 11, 12, 13, 14, 15, 16, 17, 18] }];
    const d = await parseSplatPly(buildSplatPly({ format: 'binary_little_endian', splats, fRestCount: 9 }));
    const out = new Float32Array(9);
    unpackShF16(d.sh, 1, 1, out);
    expect([...out]).toEqual([10, 13, 16, 11, 14, 17, 12, 15, 18]);
  });

  it('ascii 与 binary 解码结果逐位相同', async () => {
    const splats = [SAMPLE_SPLATS[0], { ...SAMPLE_SPLATS[1], fRest: [10, 11, 12, 13, 14, 15, 16, 17, 18] }];
    const a = await parseSplatPly(buildSplatPly({ format: 'ascii', splats, fRestCount: 9 }));
    const b = await parseSplatPly(buildSplatPly({ format: 'binary_little_endian', splats, fRestCount: 9 }));
    expect(a.count).toBe(b.count);
    expect(a.maxShDegree).toBe(b.maxShDegree);
    expect(a.center).toEqual(b.center);
    expect(a.statics).toEqual(b.statics);
    expect(a.sh).toEqual(b.sh);
    expect(a.boundsRadius).toBe(b.boundsRadius);
  });

  it('big_endian / 数据段截断 → throw', async () => {
    await expect(parseSplatPly(buildSplatPly({ format: 'binary_big_endian', splats: SAMPLE_SPLATS }))).rejects.toThrow(/big_endian/);
    const buf = buildSplatPly({ format: 'binary_little_endian', splats: SAMPLE_SPLATS });
    const text = new TextDecoder().decode(buf);
    const h = readSplatPlyHeader(text.slice(0, text.indexOf('end_header\n') + 11));
    await expect(parseSplatPly(buf.slice(0, h.headerBytes + 40))).rejects.toThrow(/截断|unexpected end/);
  });

  it('球谐封顶：缺省 min(文件阶数, 3)，显式 maxShDegree 丢高阶带', async () => {
    const buf = buildSplatPly({ format: 'binary_little_endian', splats: Array.from({ length: 2 }, () => SAMPLE_SPLATS[0]), fRestCount: 72 });
    const d3 = await parseSplatPly(buf);
    expect(d3.maxShDegree).toBe(3);
    expect(d3.sh).toHaveLength(2 * SPLAT_SH_WORDS[3]);
    const d1 = await parseSplatPly(buf, { maxShDegree: 1 });
    expect(d1.maxShDegree).toBe(1);
    expect(d1.sh).toHaveLength(2 * SPLAT_SH_WORDS[1]);
    expect(d1.statics).toEqual(d3.statics);
  });

  it('每 65536 个高斯让出事件循环并回调 onProgress', async () => {
    const splats = Array.from({ length: 70000 }, () => SAMPLE_SPLATS[0]);
    const buf = buildSplatPly({ format: 'binary_little_endian', splats, fRestCount: 0 });
    const calls: Array<[number, number]> = [];
    let ticked = false;
    setTimeout(() => { ticked = true; }, 0);
    await parseSplatPly(buf, { onProgress: (done, total) => calls.push([done, total]) });
    expect(ticked).toBe(true);
    expect(calls[calls.length - 1]).toEqual([70000, 70000]);
    expect(calls.some(([done]) => done === 65536)).toBe(true);
  });
});