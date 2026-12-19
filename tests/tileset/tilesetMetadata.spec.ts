/**
 * tilesetMetadata.spec.ts – 3D Tiles 1.1 核心 metadata / 1.0 `3DTILES_metadata` 只读解析单测。
 *
 * 覆盖：
 *  ① parseMetadataSchema：完整 schema 往返（classes / enums / array / count / normalized /
 *     offset / scale / required / noData / default / semantic）、空 schema；
 *     反例：非法 type / componentType / ENUM 缺 enumType / count < 2 / 枚举重复 value·name /
 *     非整数 value / 枚举 valueType 非整数族 → 抛错带路径；
 *  ② parseMetadataEntity：`{class, properties}` → `{classId, properties}`；反例：缺 class /
 *     非对象 / properties 非对象；
 *  ③ parsePropertyTable：JSON 内联 values / value；二进制列（bufferView / arrayOffsets /
 *     stringOffsets / values:{bufferView}）记 skippedPropertyIds；反例：count 非法 / values 非数组；
 *  ④ readTilesetMetadata：1.1 核心与 1.0 扩展两种来源、核心优先、无 metadata 零 warning、
 *     坏 schema / 坏实体 / 坏属性表降级为 warning 不抛；
 *  ⑤ parseTileset 集成：tileset / tile / content 三级 metadata 挂载；`3DTILES_metadata`
 *     过 required 门禁；坏元数据只 warn 不阻断树；无 metadata 的树行为与 warnings 不变。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  parseMetadataEntity,
  parseMetadataSchema,
  parsePropertyTable,
  readTilesetMetadata,
} from '../../src/tileset/TilesetMetadata';
import { checkTilesetExtensions, parseTileset } from '../../src/tileset/TilesetContentLoader';
import type { TileNode } from '../../src/tileset/TilesetContentLoader';

const validSchemaJson = {
  id: 'citySchema',
  version: '1.0.0',
  classes: {
    city: {
      name: 'City',
      properties: {
        name: { type: 'STRING', semantic: 'NAME', required: true },
        population: { type: 'SCALAR', componentType: 'UINT32', required: true },
        height: { type: 'SCALAR', componentType: 'FLOAT32', normalized: false, offset: 0, scale: 1, noData: -1, default: 0 },
        owners: { type: 'STRING', array: true },
        triple: { type: 'VEC3', componentType: 'FLOAT32', array: true, count: 3 },
        kind: { type: 'ENUM', enumType: 'cityKind' },
      },
    },
  },
  enums: {
    cityKind: {
      valueType: 'UINT16',
      values: [
        { value: 0, name: 'Capital', description: 'administrative capital' },
        { value: 1, name: 'Town' },
      ],
    },
  },
};

describe('① parseMetadataSchema', () => {
  it('完整 schema：字段原样保留（含 enum 值 / count / offset / scale / noData / default）', () => {
    const schema = parseMetadataSchema(validSchemaJson);
    expect(schema.id).toBe('citySchema');
    expect(schema.version).toBe('1.0.0');
    expect(Object.keys(schema.classes)).toEqual(['city']);
    const props = schema.classes.city.properties;
    expect(props.name).toEqual({ type: 'STRING', semantic: 'NAME', required: true });
    expect(props.population).toEqual({ type: 'SCALAR', componentType: 'UINT32', required: true });
    expect(props.height).toEqual({
      type: 'SCALAR', componentType: 'FLOAT32', normalized: false, offset: 0, scale: 1, noData: -1, default: 0,
    });
    expect(props.owners).toEqual({ type: 'STRING', array: true });
    expect(props.triple).toEqual({ type: 'VEC3', componentType: 'FLOAT32', array: true, count: 3 });
    expect(props.kind).toEqual({ type: 'ENUM', enumType: 'cityKind' });
    expect(schema.enums.cityKind.valueType).toBe('UINT16');
    expect(schema.enums.cityKind.values).toEqual([
      { value: 0, name: 'Capital', description: 'administrative capital' },
      { value: 1, name: 'Town' },
    ]);
  });

  it('空 schema `{}` → classes / enums 均为空对象（不抛）', () => {
    expect(parseMetadataSchema({})).toEqual({ classes: {}, enums: {} });
  });

  it('反例：非法字段一律抛错且消息带路径', () => {
    expect(() => parseMetadataSchema(null)).toThrow(/schema must be an object/);
    expect(() => parseMetadataSchema({ classes: { a: { properties: { p: { type: 'SCALR' } } } } }))
      .toThrow(/schema\.classes\.a\.properties\.p\.type/);
    expect(() => parseMetadataSchema({ classes: { a: { properties: { p: { type: 'SCALAR', componentType: 'FLOAT16' } } } } }))
      .toThrow(/componentType/);
    expect(() => parseMetadataSchema({ classes: { a: { properties: { p: { type: 'ENUM' } } } } }))
      .toThrow(/ENUM property must define enumType/);
    expect(() => parseMetadataSchema({ classes: { a: { properties: { p: { type: 'STRING', count: 1 } } } } }))
      .toThrow(/count must be an integer >= 2/);
    expect(() => parseMetadataSchema({ classes: { a: { properties: { p: { type: 'STRING', array: 'yes' } } } } }))
      .toThrow(/array must be a boolean/);
    expect(() => parseMetadataSchema({ enums: { e: { values: [{ value: 0, name: 'A' }, { value: 0, name: 'B' }] } } }))
      .toThrow(/duplicate enum value 0/);
    expect(() => parseMetadataSchema({ enums: { e: { values: [{ value: 0, name: 'A' }, { value: 1, name: 'A' }] } } }))
      .toThrow(/duplicate enum name "A"/);
    expect(() => parseMetadataSchema({ enums: { e: { values: [{ value: 1.5, name: 'A' }] } } }))
      .toThrow(/value must be an integer/);
    expect(() => parseMetadataSchema({ enums: { e: { valueType: 'FLOAT32', values: [{ value: 0, name: 'A' }] } } }))
      .toThrow(/valueType must be an integer component type/);
    expect(() => parseMetadataSchema({ enums: { e: { values: 'nope' } } })).toThrow(/values must be an array/);
  });
});

describe('② parseMetadataEntity', () => {
  it('{class, properties} → {classId, properties}（properties 缺省为空对象）', () => {
    expect(parseMetadataEntity({ class: 'city', properties: { name: 'Philadelphia', population: 1579000 } }))
      .toEqual({ classId: 'city', properties: { name: 'Philadelphia', population: 1579000 } });
    expect(parseMetadataEntity({ class: 'city' })).toEqual({ classId: 'city', properties: {} });
  });

  it('反例：非对象 / 缺 class / class 空串 / properties 非对象 → 抛错', () => {
    expect(() => parseMetadataEntity(null)).toThrow(/must be an object/);
    expect(() => parseMetadataEntity({ properties: {} })).toThrow(/non-empty "class"/);
    expect(() => parseMetadataEntity({ class: '' })).toThrow(/non-empty "class"/);
    expect(() => parseMetadataEntity({ class: 'c', properties: [] })).toThrow(/"properties" must be an object/);
  });
});

describe('③ parsePropertyTable', () => {
  it('JSON 内联 values / value 保留；二进制列进入 skippedPropertyIds', () => {
    const table = parsePropertyTable({
      class: 'building',
      count: 3,
      properties: {
        height: { values: [10.5, 20.5, 30.5] },
        kind: { value: 'Residential' },
        color: { values: { bufferView: 0, componentType: 'UINT8', type: 'VEC3' } },
        names: { values: ['a', 'b', 'c'], stringOffsets: { bufferView: 1 } },
        weights: { values: [1, 2, 3], arrayOffsets: { bufferView: 2 } },
        empty: {},
      },
    });
    expect(table.classId).toBe('building');
    expect(table.count).toBe(3);
    expect(table.properties).toEqual({
      height: { values: [10.5, 20.5, 30.5] },
      kind: { value: 'Residential' },
    });
    expect(table.skippedPropertyIds).toEqual(['color', 'names', 'weights', 'empty']);
  });

  it('反例：缺 class / count 非非负整数 / 内联 values 非数组 / 列非对象 → 抛错', () => {
    expect(() => parsePropertyTable({ count: 1 })).toThrow(/non-empty "class"/);
    expect(() => parsePropertyTable({ class: 'c', count: -1 })).toThrow(/non-negative integer/);
    expect(() => parsePropertyTable({ class: 'c', count: 1.5 })).toThrow(/non-negative integer/);
    expect(() => parsePropertyTable({ class: 'c', count: 1, properties: { p: { values: 'nope' } } }))
      .toThrow(/values must be an array/);
    expect(() => parsePropertyTable({ class: 'c', count: 1, properties: { p: 5 } })).toThrow(/must be an object/);
  });
});

describe('④ readTilesetMetadata', () => {
  it('1.1 核心：schema + metadata + propertyTables 全部解析，warnings 为空', () => {
    const result = readTilesetMetadata({
      schema: validSchemaJson,
      metadata: { class: 'city', properties: { name: 'Philadelphia', population: 1579000 } },
      propertyTables: [{ class: 'city', count: 2, properties: { name: { values: ['A', 'B'] } } }],
    });
    expect(result.schema?.classes.city).toBeDefined();
    expect(result.metadata).toEqual({ classId: 'city', properties: { name: 'Philadelphia', population: 1579000 } });
    expect(result.propertyTables).toHaveLength(1);
    expect(result.propertyTables[0].properties.name).toEqual({ values: ['A', 'B'] });
    expect(result.warnings).toEqual([]);
  });

  it('1.0 扩展：schema / tileset 实体 / propertyTables 从 extensions.3DTILES_metadata 读取', () => {
    const result = readTilesetMetadata({
      extensions: {
        '3DTILES_metadata': {
          schema: validSchemaJson,
          tileset: { class: 'city', properties: { name: 'Philadelphia' } },
          propertyTables: [{ class: 'city', count: 1, properties: { kind: { value: 'Capital' } } }],
        },
      },
    });
    expect(result.schema?.id).toBe('citySchema');
    expect(result.metadata).toEqual({ classId: 'city', properties: { name: 'Philadelphia' } });
    expect(result.propertyTables).toHaveLength(1);
    expect(result.warnings).toEqual([]);
  });

  it('1.1 核心优先于 1.0 扩展（两者同名时取核心）', () => {
    const result = readTilesetMetadata({
      schema: validSchemaJson,
      metadata: { class: 'coreClass', properties: {} },
      extensions: {
        '3DTILES_metadata': {
          schema: { id: 'extSchema', classes: {} },
          tileset: { class: 'extClass', properties: {} },
        },
      },
    });
    expect(result.schema?.id).toBe('citySchema');
    expect(result.metadata?.classId).toBe('coreClass');
  });

  it('无任何 metadata → 全空且零 warning（既有 tileset 零回归）', () => {
    expect(readTilesetMetadata({ root: {} })).toEqual({ schema: null, metadata: null, propertyTables: [], warnings: [] });
  });

  it('降级：坏 schema / 坏实体 / 坏属性表 / 二进制列 / schemaUri 都转 warning 不抛', () => {
    const result = readTilesetMetadata({
      schema: { classes: { bad: { properties: { p: { type: 'NOPE' } } } } },
      metadata: { properties: {} },
      schemaUri: 'https://example.com/schema.json',
      propertyTables: [
        { class: 'c', count: 1, properties: { bin: { bufferView: 0 } } },
        { class: 'c', count: -1 },
      ],
    });
    expect(result.schema).toBeNull();
    expect(result.metadata).toBeNull();
    expect(result.propertyTables).toHaveLength(1);
    expect(result.propertyTables[0].skippedPropertyIds).toEqual(['bin']);
    expect(result.warnings).toEqual([
      expect.stringMatching(/invalid schema — .*type must be one of/),
      expect.stringMatching(/external schemaUri "https:\/\/example\.com\/schema\.json" is not fetched/),
      expect.stringMatching(/invalid tileset metadata entity — .*non-empty "class"/),
      expect.stringMatching(/propertyTables\[0\]\.bin uses a binary or unrecognized column/),
      expect.stringMatching(/invalid propertyTables\[1\] — .*non-negative integer/),
    ]);
  });

  it('extensions.3DTILES_metadata 非对象 → warning 并忽略', () => {
    const result = readTilesetMetadata({ extensions: { '3DTILES_metadata': 42 } });
    expect(result.schema).toBeNull();
    expect(result.warnings).toEqual([expect.stringMatching(/must be an object — ignored/)]);
  });
});

// ── ⑤ parseTileset 集成 ─────────────────────────────────────────────────────

function flattenTree(node: TileNode): TileNode[] {
  return [node, ...node.children.flatMap(flattenTree)];
}

describe('⑤ parseTileset 集成：三级 metadata 挂载与降级', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('tileset / tile / content 三级 metadata 挂载（1.1 核心），content URL 解析不受影响', () => {
    const root = parseTileset({
      schema: validSchemaJson,
      metadata: { class: 'city', properties: { name: 'Philadelphia' } },
      root: {
        geometricError: 100,
        boundingVolume: { sphere: [0, 0, 0, 1] },
        metadata: { class: 'city', properties: { population: 1579000 } },
        content: {
          uri: 'tile.glb',
          metadata: { class: 'content', properties: { triangleCount: 65000 } },
        },
        children: [
          {
            geometricError: 10,
            boundingVolume: { sphere: [0, 0, 0, 1] },
            metadata: { class: 'city', properties: { name: 'Child' } },
          },
        ],
      },
    } as Parameters<typeof parseTileset>[0], 'http://test/tileset.json');

    expect(root.tilesetMetadata?.schema?.id).toBe('citySchema');
    expect(root.tilesetMetadata?.metadata).toEqual({ classId: 'city', properties: { name: 'Philadelphia' } });
    expect(root.tilesetMetadata?.warnings).toEqual([]);
    expect(root.metadata).toEqual({ classId: 'city', properties: { population: 1579000 } });
    expect(root.content?.resolvedUrl).toBe('http://test/tile.glb');
    expect(root.content?.metadata).toEqual({ classId: 'content', properties: { triangleCount: 65000 } });
    expect(root.children[0].metadata).toEqual({ classId: 'city', properties: { name: 'Child' } });
  });

  it('1.0 扩展写法：tile.extensions[\'3DTILES_metadata\'] 与 content.extensions 同样挂载', () => {
    const root = parseTileset({
      extensionsUsed: ['3DTILES_metadata'],
      extensions: {
        '3DTILES_metadata': {
          schema: validSchemaJson,
          tileset: { class: 'city', properties: { name: 'ExtCity' } },
        },
      },
      root: {
        geometricError: 100,
        boundingVolume: { sphere: [0, 0, 0, 1] },
        extensions: { '3DTILES_metadata': { class: 'tile', properties: { maximumHeight: 4418 } } },
        content: {
          uri: 'a.glb',
          extensions: { '3DTILES_metadata': { class: 'content', properties: { attributionStrings: ['Src'] } } },
        },
      },
    } as Parameters<typeof parseTileset>[0], 'http://test/tileset.json');

    expect(root.tilesetMetadata?.metadata).toEqual({ classId: 'city', properties: { name: 'ExtCity' } });
    expect(root.metadata).toEqual({ classId: 'tile', properties: { maximumHeight: 4418 } });
    expect(root.content?.metadata).toEqual({ classId: 'content', properties: { attributionStrings: ['Src'] } });
  });

  it('`3DTILES_metadata` 进入 extensionsRequired 白名单（门禁放行；未知扩展仍抛错）', () => {
    expect(() => checkTilesetExtensions({
      extensionsRequired: ['3DTILES_metadata'],
      extensionsUsed: ['3DTILES_metadata'],
    })).not.toThrow();
    expect(() => checkTilesetExtensions({ extensionsRequired: ['3DTILES_made_up'] }))
      .toThrow(/unsupported required tileset extension\(s\): 3DTILES_made_up/);
  });

  it('坏瓦片级 metadata → 只 warn 一次、node.metadata 缺席、子树照常解析（不阻断加载）', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const root = parseTileset({
      root: {
        geometricError: 100,
        boundingVolume: { sphere: [0, 0, 0, 1] },
        metadata: { properties: { height: 1 } }, // 缺 class
        children: [{ geometricError: 10, boundingVolume: { sphere: [0, 0, 0, 1] } }],
      },
    } as Parameters<typeof parseTileset>[0], 'http://test/tileset.json');

    expect(root.metadata).toBeUndefined();
    expect(root.children).toHaveLength(1);
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(warnSpy.mock.calls[0][0]).toMatch(/invalid metadata entity/);
  });

  it('坏 tileset 级 schema → root.tilesetMetadata.schema 为 null 且 console.warn 透出', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const root = parseTileset({
      schema: { classes: { a: { properties: { p: { type: 'BOGUS' } } } } },
      root: { geometricError: 1, boundingVolume: { sphere: [0, 0, 0, 1] } },
    } as Parameters<typeof parseTileset>[0], 'http://test/tileset.json');
    expect(root.tilesetMetadata?.schema).toBeNull();
    expect(warnSpy).toHaveBeenCalledWith(expect.stringMatching(/invalid schema/));
  });

  it('无 metadata 的 tileset：tilesetMetadata 为空结果、零 warning、node.metadata 缺席', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const root = parseTileset({
      root: {
        geometricError: 100,
        boundingVolume: { sphere: [0, 0, 0, 1] },
        content: { uri: 'root.b3dm' },
        children: [{ geometricError: 10, boundingVolume: { sphere: [0, 0, 0, 1] } }],
      },
    } as Parameters<typeof parseTileset>[0], 'http://test/tileset.json');
    expect(root.tilesetMetadata).toEqual({ schema: null, metadata: null, propertyTables: [], warnings: [] });
    expect(flattenTree(root).every((n) => n.metadata === undefined)).toBe(true);
    expect(root.content?.metadata).toBeUndefined();
    expect(warnSpy).not.toHaveBeenCalled();
  });
});
