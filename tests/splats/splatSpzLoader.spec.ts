// SplatSpzLoader 测试（Task 4）：容器识别、v1/v2/v3/v4 解码算式、坐标系记录、球谐封顶与进度回调。
import { describe, expect, it } from 'vitest';
import { parseSplatSpz } from '../../src/splats/SplatSpzLoader';
import { SPLAT_SH_WORDS, f32ToF16Bits, unpackShF16 } from '../../src/splats/SplatData';
import { SAMPLE_SPZ, buildSplatSpz } from './splatFixtures';

const CS = 0.28209479177387814 / 0.15;

describe('SPZ 解码', () => {
  it('v2：int24 中心、线性不透明度、DC 颜色、exp 尺度、xyz 字节恢复 w、int8 球谐、缺省坐标系 RUB', async () => {
    const calls: Array<[number, number]> = [];
    const d = await parseSplatSpz(await buildSplatSpz(SAMPLE_SPZ), { onProgress: (done, total) => calls.push([done, total]) });
    expect([d.count, d.maxShDegree]).toEqual([2, 1]);
    expect(d.source).toEqual({ format: 'spz', version: 2 });
    expect(d.coordinateSystem).toBe('RUB');
    expect(d.center).toEqual([0.5, -0.25, 1]);
    const s0 = d.statics.subarray(0, 16);
    expect([...s0.slice(0, 3)]).toEqual([0.5, -0.75, -1]);
    expect(s0[3]).toBeCloseTo(128 / 255, 6);
    expect(s0[4]).toBeCloseTo(Math.exp(-2), 6);
    const q = 128 / 127.5 - 1;
    expect(s0[8]).toBeCloseTo(q, 6);
    expect(s0[11]).toBeCloseTo(Math.sqrt(1 - 3 * q * q), 6);
    expect(s0[12]).toBeCloseTo(0.5 + 0.5 * CS, 6);
    expect(s0[13]).toBeCloseTo(0.5 - 0.5 * CS, 6);
    expect(s0[14]).toBeCloseTo((128 / 255 - 0.5) * CS + 0.5, 6);
    const sh1 = new Float32Array(9);
    unpackShF16(d.sh, 1, 1, sh1);
    expect([...sh1.slice(0, 3)]).toEqual([0.9921875, -1, 0]);
    // 高斯 1：alpha 255、scale [0,160,128]、color [0,0,0]
    const s1 = d.statics.subarray(16, 32);
    expect(s1[3]).toBe(1);
    expect(s1[4]).toBeCloseTo(Math.exp(-10), 6);
    expect(s1[5]).toBe(1);
    expect(s1[12]).toBeCloseTo(0.5 - 0.5 * CS, 6);
    expect(s1[13]).toBeCloseTo(0.5 - 0.5 * CS, 6);
    expect(s1[14]).toBeCloseTo(0.5 - 0.5 * CS, 6);
    // 小文件也回调一次 (count, count)
    expect(calls).toEqual([[2, 2]]);
  });

  it('v3：smallest-three 旋转，0xC0000000 → (0,0,0,1)', async () => {
    const d = await parseSplatSpz(await buildSplatSpz({ ...SAMPLE_SPZ, version: 3, rotBytes: [[0, 0, 0, 0xc0], [0, 0, 0, 0xc0]] }));
    expect([...d.statics.slice(8, 12)]).toEqual([0, 0, 0, 1]);
    expect([...d.statics.slice(24, 28)]).toEqual([0, 0, 0, 1]);
  });

  it('坐标系扩展记录 0xadbe0003 → coordinateSystem 取记录值；其它坐标系名本期 throw', async () => {
    const rdf = await parseSplatSpz(await buildSplatSpz({
      ...SAMPLE_SPZ,
      flags: 2,
      extensions: [{ type: 0xadbe0003, payload: [6, 0, 0, 0] }], // code 6 = RDF
    }));
    expect(rdf.coordinateSystem).toBe('RDF');
    const rdb = await buildSplatSpz({
      ...SAMPLE_SPZ,
      flags: 2,
      extensions: [{ type: 0xadbe0003, payload: [2, 0, 0, 0] }], // code 2 = RDB
    });
    await expect(parseSplatSpz(rdb)).rejects.toThrow(/坐标系/);
  });

  it('maxShDegree 封顶：文件 1 阶、上限 0 → 阶 0、sh 长度 0', async () => {
    const buf = await buildSplatSpz(SAMPLE_SPZ);
    const d = await parseSplatSpz(buf, { maxShDegree: 0 });
    expect(d.maxShDegree).toBe(0);
    expect(d.sh).toHaveLength(0);
    const full = await parseSplatSpz(buf);
    expect(full.maxShDegree).toBe(1);
    expect(d.statics).toEqual(full.statics);
  });

  it('4 阶文件以 maxShDegree: 3 解码（scarf_v3 生产截断路径）：sh 长度 / 系数 3k+c 逐位落位 / 与直接 3 阶文件逐元素相等（I3）', async () => {
    // 72 个 SH 字节（24 向量 × RGB），系数优先；(b−128)/128 对全部字节值都是 f16 精确值，可逐位比对
    const sh4a = [0, 1, 255, 129, 200, 128, 10, 56, 127, 200, 1, 0, 255, 129, 128, 10, 56, 127,
      0, 1, 255, 129, 200, 128, 10, 56, 127, 200, 1, 0, 255, 129, 128, 10, 56, 127,
      0, 1, 255, 129, 200, 128, 10, 56, 127, 200, 1, 0, 255, 129, 128, 10, 56, 127,
      0, 1, 255, 129, 200, 128, 10, 56, 127, 200, 1, 0, 255, 129, 128, 10, 56, 127];
    const sh4b = [...sh4a].reverse();
    const sh3a = sh4a.slice(0, 45);
    const sh3b = sh4b.slice(0, 45);
    const splats4 = [
      { ...SAMPLE_SPZ.splats[0], sh: sh4a },
      { ...SAMPLE_SPZ.splats[1], sh: sh4b },
    ];
    const splats3 = [
      { ...SAMPLE_SPZ.splats[0], sh: sh3a },
      { ...SAMPLE_SPZ.splats[1], sh: sh3b },
    ];
    const buf4 = await buildSplatSpz({ ...SAMPLE_SPZ, version: 3, shDegree: 4, splats: splats4 });
    const buf3 = await buildSplatSpz({ ...SAMPLE_SPZ, version: 3, shDegree: 3, splats: splats3 });
    const d4 = await parseSplatSpz(buf4, { maxShDegree: 3 });
    const d3 = await parseSplatSpz(buf3, { maxShDegree: 3 });
    // ① 截断后 sh 长度 = count × SPLAT_SH_WORDS[3]
    expect(d4.maxShDegree).toBe(3);
    expect(d4.sh).toHaveLength(2 * SPLAT_SH_WORDS[3]);
    // ② 系数按 SPZ 系数优先 RGB（3k+c）落位：系数 v 在字 v>>1（v 偶 = 低 16 位），逐位比对期望半精度值
    for (const [idx, bytes] of [[0, sh4a], [1, sh4b]] as const) {
      for (let v = 0; v < 45; v++) {
        const word = d4.sh[idx * SPLAT_SH_WORDS[3] + (v >>> 1)];
        const got = (v & 1) === 0 ? word & 0xffff : word >>> 16;
        expect(got).toBe(f32ToF16Bits((bytes[v] - 128) / 128));
      }
      // 第 45 个半字槽（字 22 高 16 位）是打包空位，必须为 0
      expect(d4.sh[idx * SPLAT_SH_WORDS[3] + 22] >>> 16).toBe(0);
    }
    // ③ 与「同数据直接造 shDegree: 3 文件、maxShDegree: 3 解码」的 sh 逐元素相等
    expect(d4.sh).toEqual(d3.sh);
  });

  it('NGSP 容器（开头即未压缩的 NGSP 魔数）→ throw；段长度不足 → throw', async () => {
    const ngsp = new Uint8Array([0x4e, 0x47, 0x53, 0x50, 4, 0, 0, 0, 2, 0, 0, 0, 1, 12, 0, 0]);
    await expect(parseSplatSpz(ngsp.buffer)).rejects.toThrow(/NGSP|zstd/);
    const buf = await buildSplatSpz(SAMPLE_SPZ);
    await expect(parseSplatSpz(buf.slice(0, buf.byteLength - 3))).rejects.toThrow(/SPZ/);
  });

  it('v1：中心是 3×f16', async () => {
    const d = await parseSplatSpz(await buildSplatSpz({
      ...SAMPLE_SPZ,
      version: 1,
      splats: [
        { ...SAMPLE_SPZ.splats[0], center: [1, -1, 0] },
        { ...SAMPLE_SPZ.splats[1], center: [0, 0.5, 2] },
      ],
    }));
    expect(d.source).toEqual({ format: 'spz', version: 1 });
    expect(d.center).toEqual([0.5, -0.25, 1]);
    expect([...d.statics.slice(0, 3)]).toEqual([0.5, -0.75, -1]);
    expect([...d.statics.slice(16, 19)]).toEqual([-0.5, 0.75, 1]);
  });

  it('gzip 容器接受 version 4（与 v3 布局相同）', async () => {
    const rotBytes: Array<[number, number, number, number]> = [[0, 0, 0, 0xc0], [0, 0, 0, 0xc0]];
    const d3 = await parseSplatSpz(await buildSplatSpz({ ...SAMPLE_SPZ, version: 3, rotBytes }));
    const d4 = await parseSplatSpz(await buildSplatSpz({ ...SAMPLE_SPZ, version: 4, rotBytes }));
    expect(d4.source).toEqual({ format: 'spz', version: 4 });
    expect(d4.statics).toEqual(d3.statics);
    expect(d4.sh).toEqual(d3.sh);
    expect(d4.center).toEqual(d3.center);
  });

  it('版本 5 / 无关魔数 → throw', async () => {
    await expect(parseSplatSpz(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer)).rejects.toThrow(/SPZ/);
    await expect(parseSplatSpz(await buildSplatSpz({ ...SAMPLE_SPZ, version: 5, splats: [SAMPLE_SPZ.splats[0]] }))).rejects.toThrow(/SPZ/);
  });

  it('每 65536 个高斯让出事件循环并回调 onProgress', async () => {
    const splats = Array.from({ length: 70000 }, (_, i) => SAMPLE_SPZ.splats[i % 2]);
    const buf = await buildSplatSpz({ ...SAMPLE_SPZ, splats });
    const calls: Array<[number, number]> = [];
    let yielded = false;
    await parseSplatSpz(buf, {
      onProgress: (done, total) => {
        calls.push([done, total]);
        if (done === 65536) setTimeout(() => { yielded = true; }, 0);
      },
    });
    expect(calls[calls.length - 1]).toEqual([70000, 70000]);
    expect(calls.some(([done]) => done === 65536)).toBe(true);
    // onProgress(65536) 后注册的 setTimeout 必须在解析结束前跑完 = 循环中真的让出了事件循环
    expect(yielded).toBe(true);
  });
});
