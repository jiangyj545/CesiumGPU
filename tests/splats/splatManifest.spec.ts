// SplatManifest（T3）：manifest 解析 / 校验 / URL 解析 / 序列化往返（同步纯函数）。
//
// 红-proof：
//  ① 把 parseSplatManifest 的 `rec.version !== SPLAT_MANIFEST_VERSION` 守卫删掉 →
//     「未知 version 拒绝」必红；
//  ② 把 totalCount 校验删掉 → 「totalCount 与 Σcount 不一致拒绝」必红；
//  ③ 把 resolveChunkUrl 的 ③ 哑基分支删掉 → 「相对 manifest URL 解析」必红；
//  ④ 把 serialize 里的键序重建改成 `JSON.stringify(m)` → 「键序固定」断言会红。
import { describe, expect, it } from 'vitest';
import {
  SPLAT_MANIFEST_FORMAT,
  SPLAT_MANIFEST_MAX_TILES,
  SPLAT_MANIFEST_VERSION,
  parseSplatManifest,
  resolveChunkUrl,
  serializeSplatManifest,
  type SplatManifest,
} from '../../src/splats/SplatManifest';

function baseManifest(): SplatManifest {
  return {
    format: 'cesiumgpu-splat-tiles',
    version: 1,
    source: { format: 'spz', coordinateSystem: 'RUB', shDegree: 2 },
    bounds: { center: [0, 0, 0], radius: 100 },
    tiles: [
      { id: 't0', url: 'tiles/t0.spz', count: 1000, center: [10, 0, 0], radius: 20, level: 0 },
      { id: 't1', url: 'tiles/t1.spz', count: 500, center: [-10, 0, 0], radius: 15, level: 0 },
    ],
    totalCount: 1500,
  };
}

type Loose = Record<string, unknown>;

function loose(): Loose {
  return JSON.parse(JSON.stringify(baseManifest())) as Loose;
}

function expectFail(input: unknown): void {
  expect(() => parseSplatManifest(input)).toThrow(/^SplatManifest: /);
}

describe('parseSplatManifest：合法输入与归一化', () => {
  it('常量与 schema 约定一致', () => {
    expect(SPLAT_MANIFEST_FORMAT).toBe('cesiumgpu-splat-tiles');
    expect(SPLAT_MANIFEST_VERSION).toBe(1);
    expect(SPLAT_MANIFEST_MAX_TILES).toBe(65_536);
  });

  it('接受 JSON 字符串与已 parse 对象两个入口，输出深等', () => {
    const m = baseManifest();
    const fromObj = parseSplatManifest(m);
    const fromStr = parseSplatManifest(JSON.stringify(m));
    expect(fromObj).toEqual(m);
    expect(fromStr).toEqual(m);
  });

  it('归一化：level 缺省 0、保留 bbox / morton / totalCount / generator、丢弃未知字段', () => {
    const raw = loose();
    raw.extraTop = 'drop-me';
    const src = raw.source as Loose;
    src.extraSource = 1;
    const bounds = raw.bounds as Loose;
    bounds.extraBounds = true;
    const tiles = raw.tiles as Loose[];
    delete tiles[0].level;
    tiles[0].bbox = { min: [1, 2, 3], max: [4, 5, 6], extra: 'x' };
    tiles[0].morton = 42;
    tiles[0].extraTile = 'drop-me';
    raw.generator = { tool: 'splat-chunk', version: '0.1' };

    const parsed = parseSplatManifest(raw);
    expect(parsed.tiles[0].level).toBe(0);
    expect(parsed.tiles[0].bbox).toEqual({ min: [1, 2, 3], max: [4, 5, 6] });
    expect(parsed.tiles[0].morton).toBe(42);
    expect(parsed.tiles[1].level).toBe(0);
    expect(parsed.totalCount).toBe(1500);
    expect(parsed.generator).toEqual({ tool: 'splat-chunk', version: '0.1' });

    expect('extraTop' in parsed).toBe(false);
    expect('extraSource' in parsed.source).toBe(false);
    expect('extraBounds' in parsed.bounds).toBe(false);
    expect('extraTile' in parsed.tiles[0]).toBe(false);
    expect('extra' in (parsed.tiles[0].bbox as unknown as Loose)).toBe(false);
  });

  it('可选字段缺省：totalCount / generator 不出现；PLY 的 coordinateSystem=null；level 可省略', () => {
    const raw = loose();
    delete raw.totalCount;
    delete raw.generator;
    const src = raw.source as Loose;
    src.format = 'ply';
    src.coordinateSystem = null;
    src.shDegree = 0;
    delete (raw.tiles as Loose[])[0].level;
    const parsed = parseSplatManifest(raw);
    expect('totalCount' in parsed).toBe(false);
    expect('generator' in parsed).toBe(false);
    expect(parsed.source).toEqual({ format: 'ply', coordinateSystem: null, shDegree: 0 });
    expect(parsed.tiles[0].level).toBe(0);
    expect('bbox' in parsed.tiles[0]).toBe(false);
    expect('morton' in parsed.tiles[0]).toBe(false);
  });

  it('空 tiles 数组合法（sum=0；totalCount=0 允许）', () => {
    const raw = loose();
    raw.tiles = [];
    raw.totalCount = 0;
    const parsed = parseSplatManifest(raw);
    expect(parsed.tiles).toEqual([]);
    expect(parsed.totalCount).toBe(0);
  });

  it('各枚举边界：shDegree 0..4 全接受；coordinateSystem RUB / RDF / null 全接受', () => {
    for (const shDegree of [0, 1, 2, 3, 4] as const) {
      const raw = loose();
      (raw.source as Loose).shDegree = shDegree;
      expect(parseSplatManifest(raw).source.shDegree).toBe(shDegree);
    }
    for (const cs of ['RUB', 'RDF', null] as const) {
      const raw = loose();
      (raw.source as Loose).coordinateSystem = cs;
      expect(parseSplatManifest(raw).source.coordinateSystem).toBe(cs);
    }
  });
});

describe('parseSplatManifest：拒绝非法输入（统一前缀 SplatManifest:）', () => {
  it('坏 JSON / 非对象根', () => {
    expectFail('{');
    expectFail('[]');
    expectFail('null');
    expectFail(42);
    expectFail(null);
    expectFail(undefined);
    expectFail([]);
  });

  it('format / version 必须严格匹配', () => {
    let m = loose();
    m.format = 'other';
    expectFail(m);
    m = loose();
    delete m.format;
    expectFail(m);
    m = loose();
    m.version = 2;
    expectFail(m);
    m = loose();
    m.version = '1';
    expectFail(m);
    m = loose();
    delete m.version;
    expectFail(m);
  });

  it('source：缺字段 / 非法枚举 / shDegree 越界', () => {
    let m = loose();
    delete m.source;
    expectFail(m);
    m = loose();
    (m.source as Loose).format = 'glb';
    expectFail(m);
    m = loose();
    delete (m.source as Loose).format;
    expectFail(m);
    m = loose();
    (m.source as Loose).coordinateSystem = 'XYZ';
    expectFail(m);
    m = loose();
    delete (m.source as Loose).coordinateSystem; // 缺字段也拒绝
    expectFail(m);
    for (const bad of [5, -1, 1.5, '2', Number.NaN, null, undefined]) {
      m = loose();
      (m.source as Loose).shDegree = bad;
      expectFail(m);
    }
  });

  it('bounds：缺失 / center 非 3 有限数 / radius 负或非有限', () => {
    let m = loose();
    delete m.bounds;
    expectFail(m);
    m = loose();
    (m.bounds as Loose).center = [0, 0];
    expectFail(m);
    m = loose();
    (m.bounds as Loose).center = [0, 'x', 0];
    expectFail(m);
    m = loose();
    (m.bounds as Loose).radius = -1;
    expectFail(m);
    m = loose();
    (m.bounds as Loose).radius = '100';
    expectFail(m);
    const nan = baseManifest();
    (nan.bounds as { radius: number }).radius = Number.NaN;
    expectFail(nan);
    const inf = baseManifest();
    inf.bounds.radius = Number.POSITIVE_INFINITY;
    expectFail(inf);
  });

  it('tiles 非数组 / 超上限 / 元素非对象', () => {
    let m = loose();
    m.tiles = {};
    expectFail(m);
    m = loose();
    m.tiles = [1];
    expectFail(m);
    const huge = loose();
    huge.tiles = Array.from({ length: SPLAT_MANIFEST_MAX_TILES + 1 }, (_, i) => ({
      id: `t${i}`,
      url: 'u',
      count: 1,
      center: [0, 0, 0],
      radius: 0,
    }));
    expectFail(huge);
  });

  it('单块字段：id 空/重复、url 空/重复、count 非正整数、center/radius 非法', () => {
    const mutate = (fn: (t: Loose) => void): void => {
      const m = loose();
      fn((m.tiles as Loose[])[0]);
      expectFail(m);
    };
    mutate((t) => { t.id = ''; });
    mutate((t) => { t.id = 7; });
    mutate((t) => { t.id = 't1'; }); // 与第二块重复
    mutate((t) => { t.url = ''; });
    mutate((t) => { delete t.url; });
    mutate((t) => { t.url = 'tiles/t1.spz'; }); // 与第二块 url 重复
    // 重复 url 的错误信息带「重复」
    {
      const m = loose();
      (m.tiles as Loose[])[0].url = 'tiles/t1.spz';
      expect(() => parseSplatManifest(m)).toThrow(/url 重复/);
    }
    for (const bad of [0, -5, 1.5, '1000', Number.NaN]) {
      mutate((t) => { t.count = bad; });
    }
    mutate((t) => { t.center = [1, 2]; });
    mutate((t) => { t.center = [1, Number.NaN, 2]; });
    mutate((t) => { t.radius = -0.01; });
    mutate((t) => { t.radius = Number.POSITIVE_INFINITY; });
    mutate((t) => { t.radius = '1'; });
  });

  it('bbox / level / morton 校验', () => {
    const mutate = (fn: (t: Loose) => void): void => {
      const m = loose();
      fn((m.tiles as Loose[])[0]);
      expectFail(m);
    };
    mutate((t) => { t.bbox = 1; });
    mutate((t) => { t.bbox = { min: [0, 0, 0] }; });
    mutate((t) => { t.bbox = { min: [0, 0, 0], max: [0, 0] }; });
    mutate((t) => { t.bbox = { min: [0, 0, 0], max: [1, 2, NaN] }; });
    mutate((t) => { t.bbox = { min: [5, 0, 0], max: [4, 0, 0] }; }); // min > max
    for (const bad of [-1, 1.5, '0', Number.NaN]) {
      mutate((t) => { t.level = bad; });
    }
    for (const bad of [-1, 1.5, '3', Number.NaN]) {
      mutate((t) => { t.morton = bad; });
    }
  });

  it('totalCount 与 Σcount 不一致 / 非无符号整数；count 总和溢出安全整数', () => {
    let m = loose();
    m.totalCount = 999;
    expectFail(m);
    m = loose();
    m.totalCount = -1;
    expectFail(m);
    m = loose();
    m.totalCount = 1.5;
    expectFail(m);
    m = loose();
    m.totalCount = '1500';
    expectFail(m);

    const overflow = loose();
    overflow.tiles = [
      { id: 'a', url: 'a', count: Number.MAX_SAFE_INTEGER, center: [0, 0, 0], radius: 0 },
      { id: 'b', url: 'b', count: Number.MAX_SAFE_INTEGER, center: [0, 0, 0], radius: 0 },
    ];
    delete overflow.totalCount;
    expectFail(overflow);
  });

  it('generator 非对象拒绝', () => {
    for (const bad of [[], 'x', 1, null]) {
      const m = loose();
      m.generator = bad;
      expectFail(m);
    }
  });
});

describe('resolveChunkUrl', () => {
  it('块 URL 自身绝对 → 原样（规范化）返回，忽略 manifest URL', () => {
    expect(resolveChunkUrl('https://example.com/tiles/m.json', 'https://cdn.x/a.ply')).toBe('https://cdn.x/a.ply');
    expect(resolveChunkUrl('files/m.json', 'https://cdn.x/a.ply?v=2')).toBe('https://cdn.x/a.ply?v=2');
    expect(resolveChunkUrl('', 'https://cdn.x/a.ply')).toBe('https://cdn.x/a.ply');
  });

  it('manifest URL 绝对 → 标准相对解析（含 ./ ../ 与查询串）', () => {
    const m = 'https://example.com/tiles/m.json';
    expect(resolveChunkUrl(m, 'a.ply')).toBe('https://example.com/tiles/a.ply');
    expect(resolveChunkUrl(m, './a.ply')).toBe('https://example.com/tiles/a.ply');
    expect(resolveChunkUrl(m, '../b.ply')).toBe('https://example.com/b.ply');
    expect(resolveChunkUrl(m, '/root/c.ply')).toBe('https://example.com/root/c.ply');
    expect(resolveChunkUrl(m, 'a.ply?x=1')).toBe('https://example.com/tiles/a.ply?x=1');
  });

  it('根相对 manifest URL（/ 开头）：哑基规范化后剥 origin，返回 / 开头路径、不出 // 前缀', () => {
    expect(resolveChunkUrl('/tiles/m.json', 'tile-0.ply')).toBe('/tiles/tile-0.ply');
    expect(resolveChunkUrl('/tiles/m.json', '../tile-0.ply')).toBe('/tile-0.ply');
    expect(resolveChunkUrl('/splats/manifest.json', 'near.ply')).toBe('/splats/near.ply');
    expect(resolveChunkUrl('/splats/manifest.json', '../far.ply')).toBe('/far.ply');
    expect(resolveChunkUrl('/m.json', 'a.ply?v=1#h')).toBe('/a.ply?v=1#h');
  });

  it('纯相对 manifest URL：按文档基（baseUrl）解析出完整 URL，保住页面目录前缀', () => {
    const base = 'https://h/app/index.html'; // 页面在 /app/index.html，manifest 用 tiles/m.json
    expect(resolveChunkUrl('tiles/m.json', 'tile-0.ply', base)).toBe('https://h/app/tiles/tile-0.ply');
    expect(resolveChunkUrl('./tiles/m.json', 'tile-0.ply', base)).toBe('https://h/app/tiles/tile-0.ply');
    expect(resolveChunkUrl('../x/m.json', 'a.ply', base)).toBe('https://h/x/a.ply');
    expect(resolveChunkUrl('tiles/m.json', '../tile-0.ply', base)).toBe('https://h/app/tile-0.ply');
    expect(resolveChunkUrl('tiles/m.json', './sub/tile-0.ply?v=1#h', base)).toBe('https://h/app/tiles/sub/tile-0.ply?v=1#h');
    expect(resolveChunkUrl('tiles/m.json?v=2', 'tile-0.ply', base)).toBe('https://h/app/tiles/tile-0.ply');
    expect(resolveChunkUrl('m.json', 'a.ply', 'https://h/app/')).toBe('https://h/app/a.ply');
    expect(resolveChunkUrl('tiles/m.json', '/root/c.ply', base)).toBe('https://h/root/c.ply');
  });

  it('纯相对 manifest URL：无 baseUrl 时读 document.baseURI；Node 无 document 兜底 http://localhost/', () => {
    const g = globalThis as unknown as { document?: { baseURI: string } };
    const had = 'document' in g;
    const prev = g.document;
    g.document = { baseURI: 'https://h/app/index.html' };
    try {
      expect(resolveChunkUrl('tiles/m.json', 'tile-0.ply')).toBe('https://h/app/tiles/tile-0.ply');
    } finally {
      if (had) g.document = prev;
      else delete g.document;
    }
    if (typeof document === 'undefined') {
      expect(resolveChunkUrl('tiles/m.json', 'tile-0.ply')).toBe('http://localhost/tiles/tile-0.ply');
    }
  });

  it('非法参数抛错（前缀 SplatManifest:）', () => {
    expect(() => resolveChunkUrl('tiles/m.json', '')).toThrow(/^SplatManifest: /);
    expect(() => resolveChunkUrl('tiles/m.json', 123 as unknown as string)).toThrow(/^SplatManifest: /);
    expect(() => resolveChunkUrl('', 'a.ply')).toThrow(/^SplatManifest: /);
    expect(() => resolveChunkUrl(null as unknown as string, 'a.ply')).toThrow(/^SplatManifest: /);
    expect(() => resolveChunkUrl('tiles/m.json', 'a.ply', '')).toThrow(/^SplatManifest: /);
    expect(() => resolveChunkUrl('tiles/m.json', 'a.ply', 123 as unknown as string)).toThrow(/^SplatManifest: /);
    expect(() => resolveChunkUrl('tiles/m.json', 'a.ply', 'not a url')).toThrow(/^SplatManifest: /);
  });
});

describe('serializeSplatManifest', () => {
  it('serialize → parse 往返深等（含 bbox / morton / generator）', () => {
    const m = baseManifest();
    m.tiles[0].bbox = { min: [1, 2, 3], max: [4, 5, 6] };
    m.tiles[1].morton = 7;
    m.generator = { tool: 'splat-chunk' };
    const text = serializeSplatManifest(m);
    expect(parseSplatManifest(text)).toEqual(m);
  });

  it('缺省 2 空格缩进；pretty=false 紧凑单行；pretty 数字 = 该空格数', () => {
    const m = baseManifest();
    const def = serializeSplatManifest(m);
    expect(def).toContain('\n  "format"');
    expect(def.endsWith('\n}')).toBe(true);

    const compact = serializeSplatManifest(m, { pretty: false });
    expect(compact).not.toContain('\n');
    expect(compact.startsWith('{"format":"cesiumgpu-splat-tiles"')).toBe(true);

    const four = serializeSplatManifest(m, { pretty: 4 });
    expect(four).toContain('\n    "format"');

    const zero = serializeSplatManifest(m, { pretty: 0 });
    expect(zero).not.toContain('\n');

    expect(serializeSplatManifest(m, { pretty: true })).toBe(def);
  });

  it('键序固定：format / version / source / bounds / tiles[id,url,count,center,radius,bbox?,level,morton?] / totalCount / generator', () => {
    const m = baseManifest();
    m.tiles[0].bbox = { min: [0, 0, 0], max: [1, 1, 1] };
    m.tiles[0].morton = 3;
    m.generator = { tool: 'x' };
    const parsedBack = JSON.parse(serializeSplatManifest(m, { pretty: false })) as Loose;
    expect(Object.keys(parsedBack)).toEqual(['format', 'version', 'source', 'bounds', 'tiles', 'totalCount', 'generator']);
    expect(Object.keys(parsedBack.source as Loose)).toEqual(['format', 'coordinateSystem', 'shDegree']);
    expect(Object.keys(parsedBack.bounds as Loose)).toEqual(['center', 'radius']);
    const t0 = (parsedBack.tiles as Loose[])[0];
    expect(Object.keys(t0)).toEqual(['id', 'url', 'count', 'center', 'radius', 'bbox', 'level', 'morton']);
  });

  it('先走同一校验器：非法 manifest / 非法 pretty 抛错（前缀 SplatManifest:）', () => {
    const bad = baseManifest();
    (bad as { version: number }).version = 9;
    expect(() => serializeSplatManifest(bad)).toThrow(/^SplatManifest: /);
    expect(() => serializeSplatManifest(baseManifest(), { pretty: 'two' as unknown as boolean })).toThrow(/^SplatManifest: /);
    expect(() => serializeSplatManifest(baseManifest(), { pretty: Number.NaN })).toThrow(/^SplatManifest: /);
  });
});
