// SplatLoader 测试（Task 5）：格式识别、解码分派与 fetch 便捷入口。
import { afterEach, describe, expect, it, vi } from 'vitest';
import { decodeSplatBuffer, detectSplatFormat, fetchSplatData } from '../../src/splats/SplatLoader';
import { SAMPLE_SPLATS, SAMPLE_SPZ, buildSplatPly, buildSplatSpz } from './splatFixtures';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('格式识别', () => {
  it('按开头字节：ply → ply；gzip 魔数 → spz；未压缩 NGSP → spz-ngsp；都不认识时看扩展名', () => {
    expect(detectSplatFormat(new Uint8Array([0x70, 0x6c, 0x79, 0x0a]))).toBe('ply');
    expect(detectSplatFormat(new Uint8Array([0x1f, 0x8b, 0, 0]))).toBe('spz');
    expect(detectSplatFormat(new Uint8Array([0x4e, 0x47, 0x53, 0x50]))).toBe('spz-ngsp');
    expect(detectSplatFormat(new Uint8Array([0, 1, 2, 3]), 'a.ply')).toBe('ply');
    expect(detectSplatFormat(new Uint8Array([0, 1, 2, 3]), 'a.bin')).toBeNull();
  });
});

describe('解码分派', () => {
  it('NGSP 容器与未知格式 → throw，报错里带 url / 前 16 字节', async () => {
    await expect(decodeSplatBuffer(new Uint8Array([0x4e, 0x47, 0x53, 0x50, 0]).buffer, { url: 'x.spz' })).rejects.toThrow(/NGSP/);
    await expect(decodeSplatBuffer(new Uint8Array(16).buffer, { url: 'x.bin' })).rejects.toThrow(/无法识别/);
    // 补充断言：报错文本要同时带 url 与开头字节十六进制（需求 5）
    await expect(decodeSplatBuffer(new Uint8Array(16).buffer, { url: 'x.bin' })).rejects.toThrow(/x\.bin.*00 00 00 00/);
  });

  it('PLY 与 SPZ 各走各的解析器', async () => {
    const plyData = await decodeSplatBuffer(buildSplatPly({ format: 'binary_little_endian', splats: SAMPLE_SPLATS }));
    expect(plyData.source.format).toBe('ply');
    expect(plyData.count).toBe(SAMPLE_SPLATS.length);
    const spzBody = await buildSplatSpz(SAMPLE_SPZ);
    const spzData = await decodeSplatBuffer(spzBody);
    expect(spzData.source.format).toBe('spz');
    expect(spzData.count).toBe(SAMPLE_SPZ.splats.length);
  });

  it('fetchSplatData：走 fetch 并解出 gzip 本体', async () => {
    const body = await buildSplatSpz(SAMPLE_SPZ);
    vi.stubGlobal('fetch', async () => new Response(body));
    const d = await fetchSplatData('/data/splats/scarf_v3.spz');
    expect(d.source.format).toBe('spz');
    vi.unstubAllGlobals();
  });
});
