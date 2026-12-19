/**
 * TilesetMetadata – 3D Tiles 1.1 核心 metadata 与 1.0 `3DTILES_metadata` 扩展的只读解析器。
 *
 * 大白话：tileset.json 里可以带一份「数据字典」（schema）和若干「属性值」（tileset /
 * 瓦片 / 内容各挂一份），用来说明这块数据是什么。本模块只把它们读成普通 JS 对象，
 * 供人查看或上层查询；不参与渲染、不影响调度、不做样式。
 *
 * 术语：
 *  - MetadataSchema（元数据模式）= `{ classes, enums }`。classes 是实体模板，每个
 *    class 有一组 property 定义（type / componentType / enumType / array / count /
 *    normalized / offset / scale / noData / default / required / semantic）；
 *    enums 是命名整数枚举（`{ value, name, description? }`）。
 *  - MetadataEntity（元数据实体）= `{ class, properties }`：某个 class 的一次实例化，
 *    properties 的值按 JSON 原样给出（1.1 核心 `tileset.metadata` / `tile.metadata`，
 *    1.0 扩展 `tileset.extensions['3DTILES_metadata'].tileset` /
 *    `tile.extensions['3DTILES_metadata']` / `content.extensions[...]` 同形）。
 *  - PropertyTable（属性表）= 多实体按列存储：`{ class, count, properties: { id: { values } | { value } } }`。
 *    本模块只吃 **JSON 内联** 的 `values`（逐实体数组）与 `value`（全体常量）；带
 *    `bufferView` / `arrayOffsets` / `stringOffsets` 的二进制引用记为跳过（W4）。
 *
 * 只读约定：`readTilesetMetadata` 把结构错误降级为 `warnings`（对应字段为 null / 跳过），
 * 绝不让只读元数据阻断 tileset 树加载；独立的 `parseMetadataSchema` /
 * `parseMetadataEntity` / `parsePropertyTable` 保留抛错语义，便于单测与上层复用。
 */

/** 3D Metadata Specification 属性类型。 */
export type MetadataPropertyType =
  | 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT2' | 'MAT3' | 'MAT4' | 'STRING' | 'BOOLEAN' | 'ENUM';
const PROPERTY_TYPES: readonly MetadataPropertyType[] = ['SCALAR', 'VEC2', 'VEC3', 'VEC4', 'MAT2', 'MAT3', 'MAT4', 'STRING', 'BOOLEAN', 'ENUM'];

/** 3D Metadata Specification 分量类型。 */
export type MetadataComponentType =
  | 'INT8' | 'UINT8' | 'INT16' | 'UINT16' | 'INT32' | 'UINT32' | 'INT64' | 'UINT64' | 'FLOAT32' | 'FLOAT64';
const COMPONENT_TYPES: readonly MetadataComponentType[] = [
  'INT8', 'UINT8', 'INT16', 'UINT16', 'INT32', 'UINT32', 'INT64', 'UINT64', 'FLOAT32', 'FLOAT64',
];

/** 枚举允许的分量类型（整数族，规范：INT8..UINT64）。 */
const ENUM_VALUE_TYPES: readonly MetadataComponentType[] = [
  'INT8', 'UINT8', 'INT16', 'UINT16', 'INT32', 'UINT32', 'INT64', 'UINT64',
];

/** 枚举的一对 (name, value)。 */
export interface MetadataEnumValue {
  readonly value: number;
  readonly name: string;
  readonly description?: string;
}

/** 元数据枚举定义。 */
export interface MetadataEnum {
  readonly name?: string;
  readonly description?: string;
  /** 枚举值类型（缺省 UINT16，规范缺省）；只接受整数分量类型。 */
  readonly valueType?: MetadataComponentType;
  readonly values: readonly MetadataEnumValue[];
}

/** 类属性定义（class.properties[propertyId]）。 */
export interface MetadataClassProperty {
  readonly name?: string;
  readonly description?: string;
  /** 内置/自定义语义标识（如 `NAME`、`TILE_MAXIMUM_HEIGHT`）。 */
  readonly semantic?: string;
  readonly type: MetadataPropertyType;
  readonly componentType?: MetadataComponentType;
  /** `type === 'ENUM'` 时引用的枚举 ID。 */
  readonly enumType?: string;
  readonly array?: boolean;
  /** 定长数组长度（≥ 2；变长数组不写 count）。 */
  readonly count?: number;
  readonly normalized?: boolean;
  /** 类级变换参数（原样保留，不做数值求值）。 */
  readonly offset?: unknown;
  readonly scale?: unknown;
  readonly noData?: unknown;
  readonly default?: unknown;
  readonly required?: boolean;
}

/** 元数据类定义（实体模板）。 */
export interface MetadataClass {
  readonly name?: string;
  readonly description?: string;
  readonly properties: Readonly<Record<string, MetadataClassProperty>>;
}

/** 元数据模式定义（schema）。 */
export interface MetadataSchema {
  readonly id?: string;
  readonly name?: string;
  readonly version?: string;
  readonly description?: string;
  readonly classes: Readonly<Record<string, MetadataClass>>;
  readonly enums: Readonly<Record<string, MetadataEnum>>;
}

/** 元数据实体（只读视图）：JSON `class` → `classId`，`properties` 值原样保留。 */
export interface TileMetadataEntity {
  readonly classId: string;
  readonly properties: Readonly<Record<string, unknown>>;
}

/** 属性表单列（只认 JSON 内联形态）：`values`（逐实体）或 `value`（全体常量）。 */
export interface MetadataPropertyTableValue {
  readonly values?: readonly unknown[];
  readonly value?: unknown;
}

/** 属性表（只读、JSON 内联列）。 */
export interface MetadataPropertyTable {
  readonly classId: string;
  readonly count: number;
  readonly properties: Readonly<Record<string, MetadataPropertyTableValue>>;
  /** 因二进制引用（bufferView / arrayOffsets / stringOffsets）或无法识别的形态被跳过的属性 ID。 */
  readonly skippedPropertyIds: readonly string[];
}

/** `readTilesetMetadata` 的结果。 */
export interface TilesetMetadataResult {
  /** 解析后的 schema；未声明或结构非法 → null。 */
  readonly schema: MetadataSchema | null;
  /** tileset 级元数据实体；未声明或结构非法 → null。 */
  readonly metadata: TileMetadataEntity | null;
  /** JSON 内联属性表（来源：根 `propertyTables` 或扩展内 `propertyTables`）。 */
  readonly propertyTables: readonly MetadataPropertyTable[];
  /** 非致命问题（schemaUri 外链 / 二进制属性跳过 / 结构非法等）。 */
  readonly warnings: readonly string[];
}

// ── 内部校验工具 ─────────────────────────────────────────────────────────────

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isPropertyType(value: unknown): value is MetadataPropertyType {
  return typeof value === 'string' && (PROPERTY_TYPES as readonly string[]).includes(value);
}

function isComponentType(value: unknown): value is MetadataComponentType {
  return typeof value === 'string' && (COMPONENT_TYPES as readonly string[]).includes(value);
}

function readOptionalString(obj: Record<string, unknown>, key: string, path: string): string | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  if (typeof value !== 'string') throw new Error(`${path}.${key} must be a string`);
  return value;
}

function readOptionalBoolean(obj: Record<string, unknown>, key: string, path: string): boolean | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  if (typeof value !== 'boolean') throw new Error(`${path}.${key} must be a boolean`);
  return value;
}

// ── schema 解析 ──────────────────────────────────────────────────────────────

function parseEnumValue(raw: unknown, path: string): MetadataEnumValue {
  if (!isPlainObject(raw)) throw new Error(`${path} must be an object`);
  const name = raw.name;
  if (typeof name !== 'string' || name.length === 0) throw new Error(`${path}.name must be a non-empty string`);
  const value = raw.value;
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new Error(`${path}.value must be an integer (got ${JSON.stringify(value)})`);
  }
  const description = readOptionalString(raw, 'description', path);
  return description !== undefined ? { value, name, description } : { value, name };
}

function parseEnum(raw: unknown, path: string): MetadataEnum {
  if (!isPlainObject(raw)) throw new Error(`${path} must be an object`);
  const name = readOptionalString(raw, 'name', path);
  const description = readOptionalString(raw, 'description', path);
  let valueType: MetadataComponentType | undefined;
  if (raw.valueType !== undefined) {
    if (!isComponentType(raw.valueType) || !ENUM_VALUE_TYPES.includes(raw.valueType)) {
      throw new Error(`${path}.valueType must be an integer component type (got ${JSON.stringify(raw.valueType)})`);
    }
    valueType = raw.valueType;
  }
  const rawValues = raw.values;
  if (!Array.isArray(rawValues)) throw new Error(`${path}.values must be an array`);
  const values: MetadataEnumValue[] = [];
  const seenValues = new Set<number>();
  const seenNames = new Set<string>();
  rawValues.forEach((entry, i) => {
    const parsed = parseEnumValue(entry, `${path}.values[${i}]`);
    // 规范：同一枚举内不允许重复的 name 或 value
    if (seenValues.has(parsed.value)) throw new Error(`${path}.values[${i}]: duplicate enum value ${parsed.value}`);
    if (seenNames.has(parsed.name)) throw new Error(`${path}.values[${i}]: duplicate enum name "${parsed.name}"`);
    seenValues.add(parsed.value);
    seenNames.add(parsed.name);
    values.push(parsed);
  });
  return {
    ...(name !== undefined ? { name } : {}),
    ...(description !== undefined ? { description } : {}),
    ...(valueType !== undefined ? { valueType } : {}),
    values,
  };
}

function parseClassProperty(raw: unknown, path: string): MetadataClassProperty {
  if (!isPlainObject(raw)) throw new Error(`${path} must be an object`);
  const type = raw.type;
  if (!isPropertyType(type)) {
    throw new Error(`${path}.type must be one of ${PROPERTY_TYPES.join('|')} (got ${JSON.stringify(type)})`);
  }
  let componentType: MetadataComponentType | undefined;
  if (raw.componentType !== undefined) {
    if (!isComponentType(raw.componentType)) {
      throw new Error(`${path}.componentType is invalid (got ${JSON.stringify(raw.componentType)})`);
    }
    componentType = raw.componentType;
  }
  const enumType = readOptionalString(raw, 'enumType', path);
  if (type === 'ENUM' && (enumType === undefined || enumType.length === 0)) {
    throw new Error(`${path}: ENUM property must define enumType`);
  }
  let count: number | undefined;
  if (raw.count !== undefined) {
    const value = raw.count;
    // 规范：定长数组的 count 必须 ≥ 2 且为整数
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 2) {
      throw new Error(`${path}.count must be an integer >= 2 (got ${JSON.stringify(value)})`);
    }
    count = value;
  }
  const name = readOptionalString(raw, 'name', path);
  const description = readOptionalString(raw, 'description', path);
  const semantic = readOptionalString(raw, 'semantic', path);
  const array = readOptionalBoolean(raw, 'array', path);
  const normalized = readOptionalBoolean(raw, 'normalized', path);
  const required = readOptionalBoolean(raw, 'required', path);
  return {
    type,
    ...(name !== undefined ? { name } : {}),
    ...(description !== undefined ? { description } : {}),
    ...(semantic !== undefined ? { semantic } : {}),
    ...(componentType !== undefined ? { componentType } : {}),
    ...(enumType !== undefined ? { enumType } : {}),
    ...(array !== undefined ? { array } : {}),
    ...(count !== undefined ? { count } : {}),
    ...(normalized !== undefined ? { normalized } : {}),
    ...(raw.offset !== undefined ? { offset: raw.offset } : {}),
    ...(raw.scale !== undefined ? { scale: raw.scale } : {}),
    ...(raw.noData !== undefined ? { noData: raw.noData } : {}),
    ...(raw.default !== undefined ? { default: raw.default } : {}),
    ...(required !== undefined ? { required } : {}),
  };
}

function parseClass(raw: unknown, path: string): MetadataClass {
  if (!isPlainObject(raw)) throw new Error(`${path} must be an object`);
  const name = readOptionalString(raw, 'name', path);
  const description = readOptionalString(raw, 'description', path);
  const properties: Record<string, MetadataClassProperty> = {};
  if (raw.properties !== undefined) {
    if (!isPlainObject(raw.properties)) throw new Error(`${path}.properties must be an object`);
    for (const [propertyId, rawProperty] of Object.entries(raw.properties)) {
      properties[propertyId] = parseClassProperty(rawProperty, `${path}.properties.${propertyId}`);
    }
  }
  return {
    ...(name !== undefined ? { name } : {}),
    ...(description !== undefined ? { description } : {}),
    properties,
  };
}

/**
 * 解析 3D Metadata schema JSON（`{ id?, version?, classes, enums }`）。
 *
 * 只做结构校验与规范化：`type` / `componentType` / `valueType` 必须合法、ENUM 属性必须有
 * `enumType`、定长数组 `count ≥ 2`、枚举内 value / name 不重复；其余字段原样保留。
 * 不校验 `enumType` 是否在本 schema 内存在（留给消费方，避免拒绝跨文件引用的元数据）。
 *
 * @throws Error 结构非法（消息带字段路径）
 */
export function parseMetadataSchema(json: unknown): MetadataSchema {
  if (!isPlainObject(json)) throw new Error('TilesetMetadata: schema must be an object');
  const id = readOptionalString(json, 'id', 'schema');
  const name = readOptionalString(json, 'name', 'schema');
  const version = readOptionalString(json, 'version', 'schema');
  const description = readOptionalString(json, 'description', 'schema');

  const enums: Record<string, MetadataEnum> = {};
  if (json.enums !== undefined) {
    if (!isPlainObject(json.enums)) throw new Error('TilesetMetadata: schema.enums must be an object');
    for (const [enumId, rawEnum] of Object.entries(json.enums)) {
      enums[enumId] = parseEnum(rawEnum, `schema.enums.${enumId}`);
    }
  }

  const classes: Record<string, MetadataClass> = {};
  if (json.classes !== undefined) {
    if (!isPlainObject(json.classes)) throw new Error('TilesetMetadata: schema.classes must be an object');
    for (const [classId, rawClass] of Object.entries(json.classes)) {
      classes[classId] = parseClass(rawClass, `schema.classes.${classId}`);
    }
  }

  return {
    ...(id !== undefined ? { id } : {}),
    ...(name !== undefined ? { name } : {}),
    ...(version !== undefined ? { version } : {}),
    ...(description !== undefined ? { description } : {}),
    classes,
    enums,
  };
}

// ── 实体 / 属性表解析 ─────────────────────────────────────────────────────────

/**
 * 解析 MetadataEntity JSON（`{ class, properties? }`）→ 只读视图 `{ classId, properties }`。
 *
 * @throws Error 非对象 / 缺 class / properties 非对象
 */
export function parseMetadataEntity(json: unknown): TileMetadataEntity {
  if (!isPlainObject(json)) throw new Error('TilesetMetadata: metadata entity must be an object');
  const classId = json.class;
  if (typeof classId !== 'string' || classId.length === 0) {
    throw new Error('TilesetMetadata: metadata entity must define a non-empty "class" string');
  }
  let properties: Record<string, unknown> = {};
  if (json.properties !== undefined) {
    if (!isPlainObject(json.properties)) throw new Error('TilesetMetadata: metadata entity "properties" must be an object');
    properties = json.properties;
  }
  return { classId, properties };
}

/** 判定属性表单列是否为二进制引用（bufferView / arrayOffsets / stringOffsets 任一出现即视为二进制）。 */
function isBinaryPropertyColumn(raw: Record<string, unknown>): boolean {
  for (const key of ['bufferView', 'arrayOffsets', 'stringOffsets']) {
    if (raw[key] !== undefined) return true;
  }
  // EXT_structural_metadata 形态：`values: { bufferView, ... }`
  return isPlainObject(raw.values) && raw.values.bufferView !== undefined;
}

/**
 * 解析属性表 JSON（`{ class, count, properties }`），只接受 JSON 内联 `values` / `value`。
 *
 * 二进制列（`bufferView` / `arrayOffsets` / `stringOffsets`，含 `values: { bufferView }`）
 * 与既无 `values` 也无 `value` 的列进入 `skippedPropertyIds`，不抛错（W4 二进制列）。
 *
 * @throws Error 非对象 / 缺 class / count 非非负整数 / properties 非对象 / 内联 values 非数组
 */
export function parsePropertyTable(json: unknown): MetadataPropertyTable {
  if (!isPlainObject(json)) throw new Error('TilesetMetadata: property table must be an object');
  const classId = json.class;
  if (typeof classId !== 'string' || classId.length === 0) {
    throw new Error('TilesetMetadata: property table must define a non-empty "class" string');
  }
  const count = json.count;
  if (typeof count !== 'number' || !Number.isInteger(count) || count < 0) {
    throw new Error(`TilesetMetadata: property table "count" must be a non-negative integer (got ${JSON.stringify(count)})`);
  }
  const properties: Record<string, MetadataPropertyTableValue> = {};
  const skippedPropertyIds: string[] = [];
  if (json.properties !== undefined) {
    if (!isPlainObject(json.properties)) throw new Error('TilesetMetadata: property table "properties" must be an object');
    for (const [propertyId, rawColumn] of Object.entries(json.properties)) {
      if (!isPlainObject(rawColumn)) throw new Error(`TilesetMetadata: property table column "${propertyId}" must be an object`);
      if (isBinaryPropertyColumn(rawColumn)) {
        skippedPropertyIds.push(propertyId);
        continue;
      }
      if (rawColumn.values !== undefined) {
        if (!Array.isArray(rawColumn.values)) {
          throw new Error(`TilesetMetadata: property table column "${propertyId}".values must be an array (JSON inline only)`);
        }
        properties[propertyId] = { values: rawColumn.values };
        continue;
      }
      if (Object.prototype.hasOwnProperty.call(rawColumn, 'value')) {
        properties[propertyId] = { value: rawColumn.value };
        continue;
      }
      skippedPropertyIds.push(propertyId);
    }
  }
  return { classId, count, properties, skippedPropertyIds };
}

// ── tileset 级聚合解析 ────────────────────────────────────────────────────────

/**
 * 从 tileset.json 顶层对象读取元数据（只读）：
 *
 * - schema：1.1 核心 `schema` 优先，回退 1.0 `extensions['3DTILES_metadata'].schema`；
 *   `schemaUri` 外链 → warning（不联网拉取）；
 * - tileset 级实体：1.1 核心 `metadata` 优先，回退 `extensions['3DTILES_metadata'].tileset`；
 * - 属性表：根 `propertyTables` 或 `extensions['3DTILES_metadata'].propertyTables`（JSON 内联列）；
 *
 * 任何结构错误都降级为 `warnings` + 对应字段 null / 跳过，不抛错（只读元数据不得阻断加载）。
 * 未声明任何元数据的 tileset → `{ schema: null, metadata: null, propertyTables: [], warnings: [] }`。
 */
export function readTilesetMetadata(tilesetJson: unknown): TilesetMetadataResult {
  const warnings: string[] = [];
  if (!isPlainObject(tilesetJson)) {
    return { schema: null, metadata: null, propertyTables: [], warnings: ['TilesetMetadata: tileset JSON is not an object'] };
  }

  // 1.0 扩展对象（`extensions['3DTILES_metadata']`）；存在但非对象 → warning 并忽略
  let ext: Record<string, unknown> | undefined;
  const rawExt = isPlainObject(tilesetJson.extensions) ? tilesetJson.extensions['3DTILES_metadata'] : undefined;
  if (rawExt !== undefined) {
    if (isPlainObject(rawExt)) {
      ext = rawExt;
    } else {
      warnings.push("TilesetMetadata: extensions['3DTILES_metadata'] must be an object — ignored");
    }
  }

  // schema（1.1 核心优先，回退 1.0 扩展）
  let schema: MetadataSchema | null = null;
  const rawSchema = tilesetJson.schema !== undefined ? tilesetJson.schema : ext?.schema;
  if (rawSchema !== undefined) {
    try {
      schema = parseMetadataSchema(rawSchema);
    } catch (error) {
      warnings.push(`TilesetMetadata: invalid schema — ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  const schemaUri = tilesetJson.schemaUri !== undefined ? tilesetJson.schemaUri : ext?.schemaUri;
  if (typeof schemaUri === 'string' && schemaUri.length > 0) {
    warnings.push(`TilesetMetadata: external schemaUri "${schemaUri}" is not fetched (read-only inline schema only)`);
  } else if (schemaUri !== undefined) {
    warnings.push('TilesetMetadata: schemaUri must be a non-empty string — ignored');
  }

  // tileset 级元数据实体（1.1 `metadata` 优先，回退扩展 `tileset`）
  let metadata: TileMetadataEntity | null = null;
  const rawEntity = tilesetJson.metadata !== undefined ? tilesetJson.metadata : ext?.tileset;
  if (rawEntity !== undefined) {
    try {
      metadata = parseMetadataEntity(rawEntity);
    } catch (error) {
      warnings.push(`TilesetMetadata: invalid tileset metadata entity — ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  // 属性表（根 propertyTables 或扩展 propertyTables）
  const propertyTables: MetadataPropertyTable[] = [];
  const rawTables = tilesetJson.propertyTables !== undefined ? tilesetJson.propertyTables : ext?.propertyTables;
  if (rawTables !== undefined) {
    if (!Array.isArray(rawTables)) {
      warnings.push('TilesetMetadata: propertyTables must be an array — ignored');
    } else {
      rawTables.forEach((rawTable, index) => {
        try {
          const table = parsePropertyTable(rawTable);
          propertyTables.push(table);
          for (const propertyId of table.skippedPropertyIds) {
            warnings.push(
              `TilesetMetadata: propertyTables[${index}].${propertyId} uses a binary or unrecognized column — skipped (JSON inline only)`
            );
          }
        } catch (error) {
          warnings.push(
            `TilesetMetadata: invalid propertyTables[${index}] — ${error instanceof Error ? error.message : String(error)}`
          );
        }
      });
    }
  }

  return { schema, metadata, propertyTables, warnings };
}

/**
 * 读取 tile / content 级的 JSON 内联元数据实体：1.1 核心 `metadata` 优先，回退 1.0 扩展
 * `extensions['3DTILES_metadata']`（MetadataEntity 同形）。返回 undefined = 未声明。
 *
 * 结构非法时不抛错：传给 `warnings` 数组则追加一条说明，未传则 console.warn（只读元数据不阻断加载）。
 */
export function readInlineMetadataEntity(
  raw: { readonly metadata?: unknown; readonly extensions?: Record<string, unknown> } | undefined,
  label: string,
  warnings?: string[]
): TileMetadataEntity | undefined {
  if (raw === undefined || raw === null || typeof raw !== 'object') return undefined;
  const rawEntity = raw.metadata !== undefined ? raw.metadata : raw.extensions?.['3DTILES_metadata'];
  if (rawEntity === undefined) return undefined;
  try {
    return parseMetadataEntity(rawEntity);
  } catch (error) {
    const message = `${label}: invalid metadata entity — ${error instanceof Error ? error.message : String(error)}`;
    if (warnings) warnings.push(message);
    else console.warn(message);
    return undefined;
  }
}
