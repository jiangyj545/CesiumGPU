import { describe, it, expect, vi, afterEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { CzmlDataSource, czmlToEntities } from '../../src/dataSource/CzmlDataSource';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { resolveProperty } from '../../src/dataSource/CallbackProperty';
import { SampledProperty } from '../../src/dataSource/SampledProperty';
import { JulianDate } from '../../src/math/JulianDate';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { HorizontalOrigin, VerticalOrigin } from '../../src/dataSource/BillboardStyle';

/** Read a fixture next to this spec (offline, no fetch). */
function fixture(name: string): string {
  return readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8');
}

/** Assert |p| == 1 + height/R (height kept, normalised ECEF convention). */
function expectRadius(p: Cartesian3 | undefined, heightMetres: number): void {
  expect(p).toBeInstanceOf(Cartesian3);
  expect(Cartesian3.magnitude(p as Cartesian3)).toBeCloseTo(1 + heightMetres / Cartesian3.EARTH_RADIUS, 9);
}

const T0 = JulianDate.fromIso8601('2026-01-01T00:00:00Z');

describe('CzmlDataSource simple.fixture', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('merges packets by id: one entity per non-document id, no warnings', () => {
    const ds = CzmlDataSource.loadString(fixture('simple.czml'));
    // Red-proof: if merge-by-id regressed (each packet becomes its own entity)
    // this would be 4 instead of 3 (the document packet is not an entity).
    expect(ds.entities.length).toBe(3);
    expect(ds.warnings).toEqual([]);
    expect(ds.name).toBe('Simple CZML');
  });

  it('parses the document clock (interval / currentTime / multiplier / step)', () => {
    const ds = CzmlDataSource.loadString(fixture('simple.czml'));
    const clock = ds.clock;
    expect(clock).toBeDefined();
    expect(clock!.interval).toBe('2026-01-01T00:00:00Z/2026-01-01T00:10:00Z');
    expect(clock!.multiplier).toBe(10);
    expect(clock!.step).toBe(1);
    expect(clock!.start).toBeDefined();
    expect(clock!.stop).toBeDefined();
    expect(clock!.current).toBeDefined();
    // Red-proof: endpoint flips would break the interval containment below.
    expect(JulianDate.compare(clock!.start!, T0)).toBe(0);
    expect(JulianDate.compare(clock!.stop!, T0.addSeconds(600))).toBe(0);
    expect(JulianDate.compare(clock!.current!, T0)).toBe(0);
  });

  it('merged point keeps graphics from packet 1 and overrides position/description', () => {
    const ds = CzmlDataSource.loadString(fixture('simple.czml'));
    const entity = ds.entities.getById('point-1');
    expect(entity).toBeDefined();
    expect(entity!.name).toBe('Point A');
    expect(entity!.point).toBeDefined();
    expect(entity!.point!.pixelSize).toBe(10);
    expect(entity!.point!.color).toBeDefined();
    expect(entity!.point!.color!.red).toBeCloseTo(1, 12);
    expect(entity!.point!.color!.green).toBeCloseTo(0, 12);
    expect(entity!.point!.color!.blue).toBeCloseTo(0, 12);
    expect(entity!.point!.color!.alpha).toBeCloseTo(1, 12);
    expect(entity!.label).toBeDefined();
    expect(entity!.label!.text).toBe('A');
    expect(entity!.label!.font).toBe('30px sans-serif');
    // Position comes from the SECOND packet (height 120 m, not the first 100 m).
    expectRadius(resolveProperty(entity!.position), 120);
    expect(entity!.properties?.description).toBe('same id merges onto the first packet');
  });

  it('builds polyline (constant positions) and polygon graphics with solidColor', () => {
    const ds = CzmlDataSource.loadString(fixture('simple.czml'));
    const line = ds.entities.getById('line-1');
    expect(line).toBeDefined();
    const positions = resolveProperty(line!.polyline!.positions);
    expect(positions).toHaveLength(3);
    expect(line!.polyline!.width).toBe(3);
    expect(line!.polyline!.color!.green).toBeCloseTo(1, 12);
    expect(line!.polyline!.color!.red).toBeCloseTo(0, 12);
    expect(line!.polyline!.color!.alpha).toBeCloseTo(1, 12);

    const poly = ds.entities.getById('poly-1');
    expect(poly).toBeDefined();
    expect(poly!.polygon!.hierarchy!.positions).toHaveLength(3);
    expect(poly!.polygon!.color!.blue).toBeCloseTo(1, 12);
    expect(poly!.polygon!.color!.alpha).toBeCloseTo(128 / 255, 12);
  });

  it('maps availability to a left-closed/right-open interval (endpoint semantics)', () => {
    const ds = CzmlDataSource.loadString(fixture('simple.czml'));
    const poly = ds.entities.getById('poly-1')!;
    const availability = poly.availability;
    expect(availability).toBeDefined();
    expect(availability!.length).toBe(1);
    const interval = availability!.intervals[0];
    expect(JulianDate.compare(interval.start, T0)).toBe(0);
    expect(JulianDate.compare(interval.stop, T0.addSeconds(300))).toBe(0);
    // Availability endpoints: start included, stop excluded.
    expect(poly.isAvailable(T0)).toBe(true);
    expect(poly.isAvailable(T0.addSeconds(299))).toBe(true);
    expect(poly.isAvailable(T0.addSeconds(300))).toBe(false);
    expect(poly.isAvailable(T0.addSeconds(-1))).toBe(false);
  });
});

describe('CzmlDataSource sampled.fixture', () => {
  it('builds a SampledProperty position and interpolates linearly at the midpoint', () => {
    const ds = CzmlDataSource.loadString(fixture('sampled.czml'));
    expect(ds.warnings).toEqual([]);
    expect(ds.entities.length).toBe(3);
    const mover = ds.entities.getById('mover')!;
    const position = mover.position;
    expect(position).toBeInstanceOf(SampledProperty);
    const prop = position as SampledProperty<Cartesian3>;
    const a = prop.getValue(T0);
    const b = prop.getValue(T0.addSeconds(10));
    const mid = prop.getValue(T0.addSeconds(5));
    // Property of linear interpolation: f(midpoint) == average of endpoint values.
    // Red-proof: a step/bug in sample time handling or interpolation would
    // break this identity even if the values were still "plausible".
    expect(mid.x).toBeCloseTo((a.x + b.x) / 2, 10);
    expect(mid.y).toBeCloseTo((a.y + b.y) / 2, 10);
    expect(mid.z).toBeCloseTo((a.z + b.z) / 2, 10);
    // Endpoint conversions: cartographicDegrees stride 4 (t, lon, lat, height).
    expectRadius(a, 0);
    expectRadius(b, 20);
    expect((Math.atan2(b.y, b.x) * 180) / Math.PI).toBeCloseTo(1, 6);
    // Outside the sample range the value clamps to the nearest endpoint.
    expect(prop.getValue(T0.addSeconds(-5)).x).toBeCloseTo(a.x, 12);
    // Numeric time = seconds relative to the first sample.
    expect(prop.getValue(5).x).toBeCloseTo(mid.x, 12);
  });

  it('accepts HERMITE interpolation (packet ecef) and evaluates the midpoint', () => {
    const ds = CzmlDataSource.loadString(fixture('sampled.czml'));
    const ecef = ds.entities.getById('ecef')!;
    const prop = ecef.position as SampledProperty<Cartesian3>;
    expect(prop).toBeInstanceOf(SampledProperty);
    const p0 = prop.getValue(T0);
    const p2 = prop.getValue(T0.addSeconds(2));
    const p1 = prop.getValue(T0.addSeconds(1));
    // cartesian (ECEF metres) / EARTH_RADIUS: x = 0 -> 1 over 2 s.
    expect(p0.x).toBeCloseTo(0, 12);
    expect(p2.x).toBeCloseTo(1, 12);
    expect(p1.x).toBeCloseTo(0.5, 10);
    expect(p1.y).toBeCloseTo(0, 10);
    expect(p1.z).toBeCloseTo(0, 10);
  });

  it('samples unitQuaternion orientation (LAGRANGE degree 2 accepted)', () => {
    const ds = CzmlDataSource.loadString(fixture('sampled.czml'));
    const spinner = ds.entities.getById('spinner')!;
    const prop = spinner.orientation as SampledProperty<{ x: number; y: number; z: number; w: number }>;
    expect(prop).toBeInstanceOf(SampledProperty);
    const q0 = prop.getValue(T0);
    const q10 = prop.getValue(T0.addSeconds(10));
    const q5 = prop.getValue(T0.addSeconds(5));
    expect(q0.x).toBeCloseTo(0, 12);
    expect(q0.w).toBeCloseTo(1, 12);
    expect(q10.z).toBeCloseTo(1, 12);
    expect(q10.w).toBeCloseTo(0, 12);
    // Linear component-wise midpoint of (0,0,0,1) and (0,0,1,0) is (0,0,0.5,0.5);
    // quaternion outputs are re-normalised to unit length → (0,0,√½,√½).
    expect(q5.z).toBeCloseTo(Math.SQRT1_2, 12);
    expect(q5.w).toBeCloseTo(Math.SQRT1_2, 12);
    expect(Math.hypot(q5.x, q5.y, q5.z, q5.w)).toBeCloseTo(1, 12);
  });

  it('availability covers [start, stop) for the mover entity', () => {
    const ds = CzmlDataSource.loadString(fixture('sampled.czml'));
    const mover = ds.entities.getById('mover')!;
    expect(mover.isAvailable(T0)).toBe(true);
    expect(mover.isAvailable(T0.addSeconds(59))).toBe(true);
    expect(mover.isAvailable(T0.addSeconds(60))).toBe(false);
  });
});

describe('CzmlDataSource loading', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('load(url) fetches and parses; the document name wins over the file name', async () => {
    const text = fixture('simple.czml');
    const fetchMock = vi.fn(async () => new Response(text, { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const ds = await CzmlDataSource.load('http://example.test/data/simple.czml');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith('http://example.test/data/simple.czml');
    expect(ds.name).toBe('Simple CZML');
    expect(ds.entities.length).toBe(3);
  });

  it('load(url) falls back to the URL file name (query string stripped)', async () => {
    const packets = [{ id: 'a', name: 'A', point: { pixelSize: 3 } }];
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(packets), { status: 200 })));
    const ds = await CzmlDataSource.load('http://example.test/data/route.czml?v=1');
    expect(ds.name).toBe('route.czml');
    expect(ds.entities.length).toBe(1);
  });

  it('options.name overrides the document name', () => {
    const ds = CzmlDataSource.loadString(fixture('simple.czml'), { name: 'Custom' });
    expect(ds.name).toBe('Custom');
  });

  it('load(packetArray) accepts parsed packets and defaults the name to CZML', async () => {
    const ds = await CzmlDataSource.load([{ id: 'a', point: { pixelSize: 4 } }]);
    expect(ds.name).toBe('CZML');
    expect(ds.entities.getById('a')!.point!.pixelSize).toBe(4);
  });

  it('load(url) rejects on HTTP errors with the status in the message', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('nope', { status: 404 })));
    await expect(CzmlDataSource.load('http://example.test/missing.czml')).rejects.toThrow(/failed to fetch.*404/);
  });

  it('load(url) rejects on invalid JSON text', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{oops', { status: 200 })));
    await expect(CzmlDataSource.load('http://example.test/bad.czml')).rejects.toThrow(/invalid JSON/);
  });

  it('czmlToEntities fills a caller-provided clock object and returns warnings', () => {
    const entities = new EntityCollection();
    const clock = {};
    const result = czmlToEntities(
      [
        { id: 'document', name: 'Inline', clock: { interval: '2026-01-01T00:00:00Z/2026-01-01T00:02:00Z', multiplier: 5 } },
        { id: 'p', position: { cartographicDegrees: [0, 0, 0] }, point: {} },
      ],
      entities,
      clock
    );
    expect(result.name).toBe('Inline');
    expect(result.clock).toBe(clock);
    expect(result.clock!.multiplier).toBe(5);
    expect(entities.length).toBe(1);
    expect(result.warnings).toEqual([]);
  });
});

describe('CzmlDataSource negative cases', () => {
  it('throws clear errors on malformed input', () => {
    expect(() => CzmlDataSource.loadString('{not json')).toThrow(/invalid JSON/);
    expect(() => CzmlDataSource.loadString('{"id":"a"}')).toThrow(/must be an array/);
    expect(() => CzmlDataSource.loadString('[42]')).toThrow(/not an object/);
    expect(() => CzmlDataSource.loadString('[{"name":"no id"}]')).toThrow(/missing a string 'id'/);
  });

  it('records unsupported packet members as warnings instead of dropping silently', () => {
    const ds = CzmlDataSource.loadString(
      JSON.stringify([
        { id: 'a', foo: 1, ellipse: {}, point: { pixelSize: 5 } },
        { id: 'b', polyline: { positions: { cartographicDegrees: [0, 0, 0, 1, 0, 0] }, material: { polyline: {} } } },
        { id: 'c', position: { reference: 'a#position' }, point: {} },
      ])
    );
    expect(ds.warnings.some((w) => w.includes("unsupported CZML field 'foo'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes("unsupported CZML graphic 'ellipse'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('only solidColor'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes("unsupported CZML 'reference'"))).toBe(true);
  });

  it('warns about bad colours, short coordinates and bad availability; missing epoch defaults to J2000', () => {
    const ds = CzmlDataSource.loadString(
      JSON.stringify([
        { id: 'color', position: { cartographicDegrees: [0, 0, 0] }, point: { color: { rgba: [1, 2] }, pixelSize: 5 } },
        { id: 'short', position: { cartographicDegrees: [1] }, point: {} },
        { id: 'noepoch', position: { cartographicDegrees: [0, 0, 0, 0, 1, 0, 0, 0] } },
        { id: 'noepochq', orientation: { unitQuaternion: [0, 0, 0, 0, 1, 10, 0, 0, 1, 0] } },
        { id: 'badepoch', position: { epoch: 'not-a-date', cartographicDegrees: [0, 0, 0, 0] } },
        { id: 'badavail', availability: 'not-a-range', point: {} },
      ])
    );
    expect(ds.warnings.some((w) => w.includes('colour'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('expected [lon, lat]'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes("omit 'epoch', using default 2000-01-01T12:00:00Z"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('invalid ISO 8601'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('availability must be'))).toBe(true);
    expect(ds.entities.getById('color')!.point!.pixelSize).toBe(5);
    expect(ds.entities.getById('color')!.point!.color).toBeUndefined();
    expect(ds.entities.getById('short')!.position).toBeUndefined();
    expect(ds.entities.getById('badepoch')!.position).toBeUndefined();
    expect(ds.entities.getById('badavail')!.availability).toBeUndefined();
    // 缺 epoch 的采样值不再丢弃：按 CZML 默认 epoch（J2000）建 SampledProperty
    const j2000 = JulianDate.fromIso8601('2000-01-01T12:00:00Z');
    const pos = ds.entities.getById('noepoch')!.position as SampledProperty<Cartesian3>;
    expect(pos).toBeInstanceOf(SampledProperty);
    expect(pos.times.map((t) => t.secondsDifference(j2000))).toEqual([0, 1]);
    expect(pos.getValue(j2000).x).toBeCloseTo(1, 12);
    const ori = ds.entities.getById('noepochq')!.orientation as SampledProperty<{ x: number; y: number; z: number; w: number }>;
    expect(ori).toBeInstanceOf(SampledProperty);
    expect(ori.times.map((t) => t.secondsDifference(j2000))).toEqual([0, 10]);
  });

  it('warns on unsupported sampled forms, bad dates and bad interpolation options', () => {
    const ds = CzmlDataSource.loadString(
      JSON.stringify([
        { id: 's1', show: 'true', point: {} },
        { id: 's2', polyline: { positions: { epoch: '2026-01-01T00:00:00Z', cartographicDegrees: [0, 0, 0, 0, 1, 0, 0, 0] } } },
        { id: 's3', position: { epoch: '2026-01-01T00:00:00Z', cartographicDegrees: [0, 0, 0, 0, 0, 1, 0, 0], interpolationAlgorithm: 'SPLINE' } },
        { id: 's4', name: 5, point: {} },
        { id: 's5', availability: '2026-02-30T00:00:00Z/2026-03-01T00:00:00Z', point: {} },
      ])
    );
    expect(ds.warnings.some((w) => w.includes("unsupported sampled/interval 'show'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('unsupported sampled positions'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes("unsupported value 'SPLINE'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('duplicate sample time dropped'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('invalid calendar date'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('expected a string'))).toBe(true);
    expect(ds.entities.getById('s2')!.polyline).toBeUndefined();
    expect(ds.entities.getById('s5')!.availability).toBeUndefined();
  });

  it('D3：CZML verticalOrigin 显式映射到引擎枚举（0=CENTER、1=BOTTOM、2=BASELINE、3=TOP）', () => {
    const ds = CzmlDataSource.loadString(
      JSON.stringify([
        { id: 'pt', position: { cartographicDegrees: [0, 0, 0] }, point: { verticalOrigin: 0, horizontalOrigin: 0 } },
        { id: 'bb', position: { cartographicDegrees: [0, 0, 0] }, billboard: { image: 'a.png', verticalOrigin: 2, horizontalOrigin: 2 } },
        { id: 'lb', position: { cartographicDegrees: [0, 0, 0] }, label: { text: 'hi', verticalOrigin: 2, horizontalOrigin: 1 } },
        { id: 'mid', position: { cartographicDegrees: [0, 0, 0] }, point: { verticalOrigin: 1, horizontalOrigin: 2 } },
        { id: 'top', position: { cartographicDegrees: [0, 0, 0] }, label: { text: 'top', verticalOrigin: 3 } },
        { id: 'bad', position: { cartographicDegrees: [0, 0, 0] }, point: { verticalOrigin: 7, horizontalOrigin: 3 } },
      ])
    );
    // CZML 0 = CENTER → engine VerticalOrigin.CENTER (2), not BASELINE (0).
    expect(ds.entities.getById('pt')!.point!.verticalOrigin).toBe(VerticalOrigin.CENTER);
    expect(ds.entities.getById('pt')!.point!.horizontalOrigin).toBe(HorizontalOrigin.LEFT);
    // CZML 2 = BASELINE → engine VerticalOrigin.BASELINE (0).
    expect(ds.entities.getById('bb')!.billboard!.verticalOrigin).toBe(VerticalOrigin.BASELINE);
    expect(ds.entities.getById('bb')!.billboard!.horizontalOrigin).toBe(HorizontalOrigin.RIGHT);
    expect(ds.entities.getById('lb')!.label!.verticalOrigin).toBe(VerticalOrigin.BASELINE);
    expect(ds.entities.getById('lb')!.label!.horizontalOrigin).toBe(HorizontalOrigin.CENTER);
    expect(ds.entities.getById('mid')!.point!.verticalOrigin).toBe(VerticalOrigin.BOTTOM);
    expect(ds.entities.getById('mid')!.point!.horizontalOrigin).toBe(HorizontalOrigin.RIGHT);
    expect(ds.entities.getById('top')!.label!.verticalOrigin).toBe(VerticalOrigin.TOP);
    expect(ds.entities.getById('bad')!.point!.verticalOrigin).toBeUndefined();
    expect(ds.entities.getById('bad')!.point!.horizontalOrigin).toBeUndefined();
    expect(ds.warnings.some((w) => w.includes('invalid verticalOrigin'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('invalid horizontalOrigin'))).toBe(true);
  });

  it('D8：重叠区间与 a/b/c 畸形 availability 只记 warning，不让整份文档抛错', () => {
    const packets = [
      {
        id: 'overlap',
        availability: ['2026-01-01T00:00:00Z/2026-01-03T00:00:00Z', '2026-01-02T00:00:00Z/2026-01-04T00:00:00Z'],
        point: {},
      },
      { id: 'triple', availability: '2026-01-01T00:00:00Z/2026-01-02T00:00:00Z/extra', point: {} },
      { id: 'reversed', availability: '2026-01-02T00:00:00Z/2026-01-01T00:00:00Z', point: {} },
      { id: 'ok', availability: '2026-01-01T00:00:00Z/2026-01-02T00:00:00Z', point: {} },
    ];
    expect(() => CzmlDataSource.loadString(JSON.stringify(packets))).not.toThrow();
    const ds = CzmlDataSource.loadString(JSON.stringify(packets));
    expect(ds.entities.getById('overlap')!.availability!.length).toBe(1);
    expect(ds.entities.getById('triple')!.availability).toBeUndefined();
    // 端点写反（stop 早于 start）→ 空区间：告警并忽略，实体保留且不被判为永久不可见
    expect(ds.entities.getById('reversed')!.availability).toBeUndefined();
    expect(ds.entities.getById('reversed')!.point).toBeDefined();
    expect(ds.entities.getById('ok')!.availability!.length).toBe(1);
    expect(ds.warnings.some((w) => w.includes('invalid availability'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('stop before start'))).toBe(true);
  });
});
