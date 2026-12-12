/**
 * MvtDecoder - 零外部依赖的二进制 Protobuf Mapbox Vector Tile (MVT v2.1) 规范解析器。
 *
 * 完整支持：
 * - Protobuf Wire Type 0 (Varint)、1 (64-bit)、2 (Length-delimited)、5 (32-bit)
 * - MVT Tile -> Layer (name / extent / keys / values / features)
 * - Feature geometry 命令流（MoveTo=1 / LineTo=2 / ClosePath=7 + ZigZag sint32 差分坐标）
 * - 瓦片局部整数坐标到 WGS84 经纬度的精确 WebMercator 反算，输出标准 GeoJSON FeatureCollection
 */

export type MvtGeomType = 'UNKNOWN' | 'POINT' | 'LINESTRING' | 'POLYGON';

export interface MvtGeoJsonFeature {
  type: 'Feature';
  id?: number;
  geometry: {
    type: 'Point' | 'MultiPoint' | 'LineString' | 'MultiLineString' | 'Polygon' | 'MultiPolygon';
    coordinates: unknown;
  };
  properties: Record<string, string | number | boolean>;
}

export interface MvtLayerResult {
  name: string;
  extent: number;
  version: number;
  features: MvtGeoJsonFeature[];
}

export interface MvtTileResult {
  z: number;
  x: number;
  y: number;
  layers: Record<string, MvtLayerResult>;
}

let textDecoder: TextDecoder | undefined;
function getTextDecoder(): TextDecoder {
  if (textDecoder === undefined) {
    textDecoder = new TextDecoder('utf-8');
  }
  return textDecoder;
}

class ProtobufReader {
  private readonly _buf: Uint8Array;
  private readonly _view: DataView;
  private _pos: number;
  private readonly _end: number;

  constructor(buf: Uint8Array, start: number = 0, end: number = buf.length) {
    this._buf = buf;
    this._view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    this._pos = start;
    this._end = Math.min(buf.length, end);
  }

  get pos(): number { return this._pos; }
  get end(): number { return this._end; }
  hasMore(): boolean { return this._pos < this._end; }

  readVarint(): number {
    let result = 0;
    let shift = 0;
    while (this._pos < this._end) {
      const b = this._buf[this._pos++];
      if (shift < 28) {
        result |= (b & 0x7f) << shift;
      } else {
        result += (b & 0x7f) * Math.pow(2, shift);
      }
      if ((b & 0x80) === 0) return result >>> 0;
      shift += 7;
      if (shift > 63) {
        throw new Error('MvtDecoder: malformed varint exceeds 64 bits');
      }
    }
    throw new Error('MvtDecoder: unexpected EOF while reading varint');
  }

  readSignedVarint64(): number {
    let result = 0;
    let mul = 1;
    let count = 0;
    while (this._pos < this._end) {
      const b = this._buf[this._pos++];
      result += (b & 0x7f) * mul;
      if ((b & 0x80) === 0) return result;
      mul *= 128;
      if (++count > 10) throw new Error('MvtDecoder: malformed 64-bit varint');
    }
    throw new Error('MvtDecoder: unexpected EOF while reading 64-bit varint');
  }

  readSInt(): number {
    const v = this.readVarint();
    return (v >>> 1) ^ -(v & 1);
  }

  readFloat(): number {
    if (this._pos + 4 > this._end) throw new Error('MvtDecoder: unexpected EOF reading float');
    const v = this._view.getFloat32(this._pos, true);
    this._pos += 4;
    return v;
  }

  readDouble(): number {
    if (this._pos + 8 > this._end) throw new Error('MvtDecoder: unexpected EOF reading double');
    const v = this._view.getFloat64(this._pos, true);
    this._pos += 8;
    return v;
  }

  readBytes(): Uint8Array {
    const len = this.readVarint();
    if (this._pos + len > this._end) {
      throw new Error(`MvtDecoder: truncated length-delimited field (need ${len} bytes)`);
    }
    const slice = this._buf.subarray(this._pos, this._pos + len);
    this._pos += len;
    return slice;
  }

  readString(): string {
    return getTextDecoder().decode(this.readBytes());
  }

  readPackedVarints(): number[] {
    const bytes = this.readBytes();
    const sub = new ProtobufReader(bytes);
    const out: number[] = [];
    while (sub.hasMore()) out.push(sub.readVarint());
    return out;
  }

  skip(wireType: number): void {
    switch (wireType) {
      case 0: this.readVarint(); break;
      case 1:
        if (this._pos + 8 > this._end) throw new Error('MvtDecoder: EOF skipping 64-bit field');
        this._pos += 8;
        break;
      case 2: this.readBytes(); break;
      case 5:
        if (this._pos + 4 > this._end) throw new Error('MvtDecoder: EOF skipping 32-bit field');
        this._pos += 4;
        break;
      default:
        throw new Error(`MvtDecoder: unsupported protobuf wire type ${wireType}`);
    }
  }
}

/** 将 MVT 瓦片局部坐标 `(px, py)`（范围 `0..extent`）精确反算为 WGS84 `[lon, lat]`（度）。 */
export function mvtTileToLonLat(
  px: number,
  py: number,
  extent: number,
  z: number,
  x: number,
  y: number,
): [number, number] {
  const n = Math.pow(2, z);
  const lon = ((x + px / extent) / n) * 360 - 180;
  const mercY = Math.PI * (1 - (2 * (y + py / extent)) / n);
  const lat = (Math.atan(Math.sinh(mercY)) * 180) / Math.PI;
  return [lon, lat];
}

function decodeZigZag(n: number): number {
  return (n >>> 1) ^ -(n & 1);
}

function parseMvtValue(bytes: Uint8Array): string | number | boolean {
  const r = new ProtobufReader(bytes);
  let val: string | number | boolean = '';
  while (r.hasMore()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 1) val = r.readString();
    else if (field === 2) val = r.readFloat();
    else if (field === 3) val = r.readDouble();
    else if (field === 4) val = r.readSignedVarint64();
    else if (field === 5) val = r.readVarint();
    else if (field === 6) val = r.readSInt();
    else if (field === 7) val = r.readVarint() !== 0;
    else r.skip(wire);
  }
  return val;
}

function decodeGeometryCommands(
  commands: readonly number[],
  geomType: number,
  extent: number,
  z: number,
  x: number,
  y: number,
): MvtGeoJsonFeature['geometry'] | null {
  const rings: Array<Array<[number, number]>> = [];
  let current: Array<[number, number]> = [];
  let cx = 0;
  let cy = 0;
  let i = 0;

  while (i < commands.length) {
    const cmdInt = commands[i++];
    const cmdId = cmdInt & 0x7;
    const count = cmdInt >>> 3;

    if (cmdId === 1 || cmdId === 2) {
      // MoveTo (1) / LineTo (2)
      for (let k = 0; k < count; k++) {
        if (i + 1 >= commands.length) {
          throw new Error('MvtDecoder: truncated geometry command coordinates');
        }
        cx += decodeZigZag(commands[i++]);
        cy += decodeZigZag(commands[i++]);
        const pt = mvtTileToLonLat(cx, cy, extent, z, x, y);
        if (cmdId === 1) {
          if (current.length > 0) rings.push(current);
          current = [pt];
        } else {
          current.push(pt);
        }
      }
    } else if (cmdId === 7) {
      // ClosePath (7)
      if (current.length > 0) {
        const first = current[0];
        const last = current[current.length - 1];
        if (first[0] !== last[0] || first[1] !== last[1]) {
          current.push([first[0], first[1]]);
        }
      }
    } else {
      throw new Error(`MvtDecoder: unknown geometry command id ${cmdId}`);
    }
  }
  if (current.length > 0) rings.push(current);
  if (rings.length === 0) return null;

  if (geomType === 1) {
    // POINT
    const pts = rings.flat();
    return pts.length === 1
      ? { type: 'Point', coordinates: pts[0] }
      : { type: 'MultiPoint', coordinates: pts };
  }
  if (geomType === 2) {
    // LINESTRING
    return rings.length === 1
      ? { type: 'LineString', coordinates: rings[0] }
      : { type: 'MultiLineString', coordinates: rings };
  }
  if (geomType === 3) {
    // POLYGON
    return { type: 'Polygon', coordinates: rings };
  }
  return null;
}

function parseLayer(bytes: Uint8Array, z: number, x: number, y: number): MvtLayerResult {
  const r = new ProtobufReader(bytes);
  let name = '';
  let extent = 4096;
  let version = 1;
  const keys: string[] = [];
  const values: Array<string | number | boolean> = [];
  const rawFeatures: Uint8Array[] = [];

  while (r.hasMore()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 1 && wire === 2) name = r.readString();
    else if (field === 2 && wire === 2) rawFeatures.push(r.readBytes());
    else if (field === 3 && wire === 2) keys.push(r.readString());
    else if (field === 4 && wire === 2) values.push(parseMvtValue(r.readBytes()));
    else if (field === 5 && wire === 0) extent = Math.max(1, r.readVarint());
    else if (field === 15 && wire === 0) version = r.readVarint();
    else r.skip(wire);
  }

  const features: MvtGeoJsonFeature[] = [];
  for (const fb of rawFeatures) {
    const fr = new ProtobufReader(fb);
    let id: number | undefined;
    let tags: number[] = [];
    let geomType = 0;
    let geomCmds: number[] = [];

    while (fr.hasMore()) {
      const tag = fr.readVarint();
      const field = tag >>> 3;
      const wire = tag & 7;
      if (field === 1 && wire === 0) id = fr.readVarint();
      else if (field === 2 && wire === 2) tags = fr.readPackedVarints();
      else if (field === 3 && wire === 0) geomType = fr.readVarint();
      else if (field === 4 && wire === 2) geomCmds = fr.readPackedVarints();
      else fr.skip(wire);
    }

    const geometry = decodeGeometryCommands(geomCmds, geomType, extent, z, x, y);
    if (!geometry) continue;

    const properties: Record<string, string | number | boolean> = {};
    for (let t = 0; t + 1 < tags.length; t += 2) {
      const k = keys[tags[t]];
      const v = values[tags[t + 1]];
      if (k !== undefined && v !== undefined) {
        properties[k] = v;
      }
    }
    features.push({ type: 'Feature', id, geometry, properties });
  }

  return { name, extent, version, features };
}

/**
 * 解码二进制 Mapbox Vector Tile（MVT v2）缓冲区为按图层组织的 WGS84 GeoJSON 要素集。
 */
export function decodeMvt(
  buffer: Uint8Array,
  tileZ: number,
  tileX: number,
  tileY: number,
): MvtTileResult {
  if (!(buffer instanceof Uint8Array)) {
    throw new Error('decodeMvt: buffer must be a Uint8Array');
  }
  const r = new ProtobufReader(buffer);
  const layers: Record<string, MvtLayerResult> = {};

  while (r.hasMore()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 3 && wire === 2) {
      const layer = parseLayer(r.readBytes(), tileZ, tileX, tileY);
      layers[layer.name] = layer;
    } else {
      r.skip(wire);
    }
  }
  return { z: tileZ, x: tileX, y: tileY, layers };
}
