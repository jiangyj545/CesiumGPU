import { describe, it, expect, vi, afterEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { KmlDataSource } from '../../src/dataSource/KmlDataSource';
import { parseKml, kmlToEntities } from '../../src/dataSource/KmlParser';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { HeightReference } from '../../src/dataSource/BillboardStyle';
import { JulianDate } from '../../src/math/JulianDate';
import { Cartesian3 } from '../../src/math/Cartesian3';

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
const T1 = JulianDate.fromIso8601('2026-01-01T01:00:00Z');

describe('parseKml styles.fixture', () => {
  it('resolves Document name, placemark count and shared styles (aabbggrr colours)', () => {
    const model = parseKml(fixture('styles.kml'));
    expect(model.name).toBe('Styled KML');
    expect(model.warnings).toEqual([]);
    expect(model.placemarks.map((p) => p.id)).toEqual(['p1', 'p2', 'p3']);

    // p1: styleUrl #map1 -> StyleMap normal -> #shared.
    // KML colour aabbggrr: ff0000ff = opaque red; ff00ffff = opaque yellow.
    const p1 = model.placemarks[0];
    expect(p1.style.iconHref).toBe('https://example.com/pin.png');
    expect(p1.style.iconScale).toBe(1.5);
    expect(p1.style.iconColor!.alpha).toBeCloseTo(1, 12);
    expect(p1.style.labelColor!.red).toBeCloseTo(1, 12);
    expect(p1.style.labelColor!.green).toBeCloseTo(1, 12);
    expect(p1.style.labelColor!.blue).toBeCloseTo(0, 12);
    expect(p1.style.lineColor!.red).toBeCloseTo(1, 12);
    expect(p1.style.lineWidth).toBe(4);

    // p2: shared style first, inline Style LineStyle overrides colour to blue
    // (ffff0000) while width 4 is inherited from #shared.
    const p2 = model.placemarks[1];
    expect(p2.style.lineWidth).toBe(4);
    expect(p2.style.lineColor!.red).toBeCloseTo(0, 12);
    expect(p2.style.lineColor!.green).toBeCloseTo(0, 12);
    expect(p2.style.lineColor!.blue).toBeCloseTo(1, 12);

    // p3: PolyStyle 8000ff00 = 50% alpha green; outer ring closed (5 pts) + 1 hole.
    const p3 = model.placemarks[2];
    expect(p3.style.polyColor!.green).toBeCloseTo(1, 12);
    expect(p3.style.polyColor!.alpha).toBeCloseTo(128 / 255, 12);
    expect(p3.geometries).toHaveLength(1);
    const poly = p3.geometries[0];
    expect(poly.kind).toBe('polygon');
    if (poly.kind === 'polygon') {
      expect(poly.outer).toHaveLength(5);
      expect(poly.inner).toHaveLength(1);
      expect(poly.inner[0]).toHaveLength(4);
    }
  });
});

describe('kmlToEntities styles.fixture', () => {
  it('maps styles onto billboard/label, polyline and polygon graphics', () => {
    const ds = KmlDataSource.loadString(fixture('styles.kml'));
    expect(ds.name).toBe('Styled KML');
    expect(ds.warnings).toEqual([]);
    expect(ds.entities.length).toBe(3);

    const p1 = ds.entities.getById('p1')!;
    expect(p1.billboard).toBeDefined();
    expect(p1.billboard!.image).toBe('https://example.com/pin.png');
    expect(p1.billboard!.scale).toBe(1.5);
    expect(p1.billboard!.color!.red).toBeCloseTo(1, 12);
    expect(p1.point).toBeUndefined();
    expect(p1.heightReference).toBe(HeightReference.CLAMP_TO_GROUND);
    expectRadius(p1.position as Cartesian3, 0);
    expect(p1.label).toBeDefined();
    expect(p1.label!.text).toBe('Inherited');
    expect(p1.label!.fillColor!.red).toBeCloseTo(1, 12);
    expect(p1.label!.fillColor!.green).toBeCloseTo(1, 12);
    expect(p1.label!.fillColor!.blue).toBeCloseTo(0, 12);

    const p2 = ds.entities.getById('p2')!;
    expect(p2.polyline).toBeDefined();
    expect(p2.polyline!.positions).toHaveLength(2);
    expect(p2.polyline!.width).toBe(4);
    expect(p2.polyline!.color!.blue).toBeCloseTo(1, 12);
    expect(p2.polyline!.heightReference).toBe('clampToGround');

    const p3 = ds.entities.getById('p3')!;
    expect(p3.polygon).toBeDefined();
    expect(p3.polygon!.hierarchy!.positions).toHaveLength(5);
    expect(p3.polygon!.hierarchy!.holes).toHaveLength(1);
    expect(p3.polygon!.hierarchy!.holes![0]).toHaveLength(4);
    expect(p3.polygon!.color!.green).toBeCloseTo(1, 12);
    expect(p3.polygon!.color!.alpha).toBeCloseTo(128 / 255, 12);
    expect(p3.polygon!.heightReference).toBe('clampToGround');
    // TimeSpan 00:00 -> 01:00Z is left-closed / right-open.
    expect(p3.availability).toBeDefined();
    expect(p3.availability!.length).toBe(1);
    expect(p3.isAvailable(T0)).toBe(true);
    expect(p3.isAvailable(T1)).toBe(false);
  });
});

describe('parseKml + kmlToEntities multiGeometry.fixture', () => {
  it('flattens MultiGeometry into geometries and splits the entity ids as id#n', () => {
    const model = parseKml(fixture('multiGeometry.kml'));
    expect(model.name).toBe('Multi KML');
    expect(model.warnings).toEqual([]);
    expect(model.placemarks).toHaveLength(1);
    const placemark = model.placemarks[0];
    expect(placemark.id).toBe('multi');
    expect(placemark.geometries.map((g) => g.kind)).toEqual(['point', 'line', 'polygon', 'point']);

    const entities = new EntityCollection();
    const warnings = kmlToEntities(model, entities);
    expect(warnings).toEqual([]);
    expect(entities.values.map((e) => e.id)).toEqual(['multi#0', 'multi#1', 'multi#2', 'multi#3']);
    expect(entities.values.map((e) => e.name)).toEqual(['Combo', 'Combo', 'Combo', 'Combo']);
    // Red-proof: if MultiGeometry were collapsed into one entity this list would be length 1.
    expect(entities.length).toBe(4);
    const first = entities.getById('multi#0')!;
    expect(first.point).toBeDefined();
    expect(first.point!.pixelSize).toBe(8);
    expect(first.heightReference).toBe(HeightReference.CLAMP_TO_GROUND);
    // Default altitudeMode is clampToGround, so the 50 m height is dropped.
    expectRadius(first.position as Cartesian3, 0);
    expect(entities.getById('multi#1')!.polyline).toBeDefined();
    expect(entities.getById('multi#1')!.polyline!.positions).toHaveLength(2);
    expect(entities.getById('multi#2')!.polygon).toBeDefined();
    // KML outer ring is closed automatically: 3 input coords -> 4 positions.
    expect(entities.getById('multi#2')!.polygon!.hierarchy!.positions).toHaveLength(4);
    expect(entities.getById('multi#3')!.point).toBeDefined();
  });

  it('assigns fallback ids to placemarks without an XML id and suffixes duplicates', () => {
    const xml = [
      '<kml><Document>',
      '<Placemark><name>NoId</name><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '<Placemark id="dup"><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '<Placemark id="dup"><Point><coordinates>1,0,0</coordinates></Point></Placemark>',
      '</Document></kml>',
    ].join('');
    const entities = new EntityCollection();
    const warnings = kmlToEntities(parseKml(xml), entities);
    expect(entities.values.map((e) => e.id)).toEqual(['kml-placemark-0', 'dup', 'dup-1']);
    expect(warnings.some((w) => w.includes("duplicate KML placemark id 'dup'"))).toBe(true);
  });
});

describe('KmlDataSource negative and warning cases', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('throws descriptive errors on malformed XML and non-kml roots', () => {
    const bad = (): KmlDataSource => KmlDataSource.loadString('<kml><Document><name>x</name></Document>');
    expect(bad).toThrow(/parseXml/);
    expect(bad).toThrow(/line \d+, column \d+/);
    expect(() => KmlDataSource.loadString('<gpx></gpx>')).toThrow(/expected <kml> root element/);
  });

  it('warns on invalid KML colour and coordinate tuples, skipping bad placemarks', () => {
    const xml = [
      '<kml><Document>',
      '<Style id="s"><LineStyle><color>red</color></LineStyle></Style>',
      '<Placemark id="badcolor"><styleUrl>#s</styleUrl><LineString><coordinates>0,0,0 1,0,0</coordinates></LineString></Placemark>',
      '<Placemark id="badcoord"><Point><coordinates>abc,def,0</coordinates></Point></Placemark>',
      '</Document></kml>',
    ].join('');
    const ds = KmlDataSource.loadString(xml);
    expect(ds.warnings.some((w) => w.includes('invalid KML colour'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('invalid coordinate tuple'))).toBe(true);
    expect(ds.entities.getById('badcolor')).toBeDefined();
    expect(ds.entities.getById('badcoord')).toBeUndefined();
  });

  it('coordinates 允许逗号后带空格（"116.39, 39.9, 0" 不被丢弃或误解析）', () => {
    const xml = [
      '<kml><Document>',
      '<Placemark id="spaced"><Point><coordinates>116.39, 39.9, 0</coordinates></Point></Placemark>',
      '<Placemark id="spacedLine"><LineString><coordinates>116.39, 39.9, 0 116.40, 39.91, 0</coordinates></LineString></Placemark>',
      '</Document></kml>',
    ].join('');
    const ds = KmlDataSource.loadString(xml);
    expect(ds.entities.getById('spaced')).toBeDefined();
    expect(ds.entities.getById('spacedLine')!.polyline!.positions).toHaveLength(2);
    // 纬度保持 39.9°（归一化 ECEF 的 z ≈ sin 39.9° ≈ 0.64），而非被误解析成 0。
    const pos = ds.entities.getById('spaced')!.position as Cartesian3;
    expect(pos.z).toBeGreaterThan(0.4);
  });

  it('坐标元组超过 3 个分量（两个元组误用逗号相连）只取首三段并告警', () => {
    const ds = KmlDataSource.loadString(
      '<kml><Document><Placemark id="four"><Point><coordinates>116.39,39.9,0,116.4</coordinates></Point></Placemark></Document></kml>'
    );
    const entity = ds.entities.getById('four');
    expect(entity).toBeDefined();
    const pos = entity!.position as Cartesian3;
    expect(pos.z).toBeGreaterThan(0.4); // 纬度 39.9°
    expect(ds.warnings.some((w) => w.includes('has 4 components'))).toBe(true);
  });

  it('records unsupported KML members as warnings (never silent)', () => {
    const xml = [
      '<kml><Document>',
      '<GroundOverlay><name>overlay</name></GroundOverlay>',
      '<NetworkLink><name>link</name></NetworkLink>',
      '<Placemark id="nogeom"><name>No geometry</name></Placemark>',
      '<Placemark id="model"><Model><sources/></Model></Placemark>',
      '<Placemark id="track"><gx:Track><gx:when>2026-01-01T00:00:00Z</gx:when><gx:coord>0 0 0</gx:coord></gx:Track></Placemark>',
      '<Placemark id="ok"><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '</Document></kml>',
    ].join('');
    const ds = KmlDataSource.loadString(xml);
    expect(ds.entities.length).toBe(1);
    expect(ds.entities.getById('ok')).toBeDefined();
    expect(ds.warnings.some((w) => w.includes("unsupported KML element 'GroundOverlay'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes("unsupported KML element 'NetworkLink'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('no supported geometry'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes("unsupported KML geometry 'Model'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes("unsupported KML geometry 'Track'"))).toBe(true);
  });

  it('maps TimeStamp / open-ended TimeSpan / ExtendedData to availability and properties', () => {
    const xml = [
      '<kml><Document>',
      '<Placemark id="ts"><name>Stamp</name><TimeStamp><when>2026-01-01T00:00:00Z</when></TimeStamp>',
      '<ExtendedData><Data name="speed"><value>42</value></Data></ExtendedData>',
      '<description>hello</description><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '<Placemark id="openBegin"><TimeSpan><begin>2026-01-01T00:00:00Z</begin></TimeSpan><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '<Placemark id="openEnd"><TimeSpan><end>2026-01-01T00:00:00Z</end></TimeSpan><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '</Document></kml>',
    ].join('');
    const ds = KmlDataSource.loadString(xml);
    expect(ds.warnings).toEqual([]);
    const ts = ds.entities.getById('ts')!;
    expect(ts.availability).toBeDefined();
    // TimeStamp is a single instant: both ends included.
    expect(ts.isAvailable(T0)).toBe(true);
    expect(ts.isAvailable(T0.addSeconds(1))).toBe(false);
    expect(ts.properties).toEqual({ description: 'hello', speed: '42' });
    const openBegin = ds.entities.getById('openBegin')!;
    expect(openBegin.isAvailable(T0.addSeconds(1000000))).toBe(true);
    expect(openBegin.isAvailable(T0.addSeconds(-1))).toBe(false);
    const openEnd = ds.entities.getById('openEnd')!;
    expect(openEnd.isAvailable(T0.addSeconds(-1000000))).toBe(true);
    expect(openEnd.isAvailable(T0)).toBe(false);
  });

  it('handles altitudeMode absolute / relativeToGround and polygon perPositionHeight', () => {
    const xml = [
      '<kml><Document>',
      '<Placemark id="absPt"><Point><altitudeMode>absolute</altitudeMode><coordinates>0,0,100</coordinates></Point></Placemark>',
      '<Placemark id="absPoly"><Polygon><altitudeMode>absolute</altitudeMode>',
      '<outerBoundaryIs><LinearRing><coordinates>0,0,50 1,0,50 1,1,50 0,0,50</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>',
      '<Placemark id="relLine"><LineString><altitudeMode>relativeToGround</altitudeMode><coordinates>0,0,10 1,0,10</coordinates></LineString></Placemark>',
      '</Document></kml>',
    ].join('');
    const ds = KmlDataSource.loadString(xml);
    const absPt = ds.entities.getById('absPt')!;
    expect(absPt.heightReference).toBeUndefined();
    expectRadius(absPt.position as Cartesian3, 100);
    const absPoly = ds.entities.getById('absPoly')!;
    expect(absPoly.polygon!.perPositionHeight).toBe(true);
    expect(absPoly.polygon!.heightReference).toBeUndefined();
    expectRadius(absPoly.polygon!.hierarchy!.positions[0], 50);
    const relLine = ds.entities.getById('relLine')!;
    expect(ds.warnings.some((w) => w.includes("altitudeMode 'relativeToGround'"))).toBe(true);
    expect(relLine.polyline!.heightReference).toBeUndefined();
  });

  it('warns about unknown/cyclic styles, label scale and outline-only polygons', () => {
    const xml = [
      '<kml><Document>',
      '<StyleMap id="loop"><Pair><key>normal</key><styleUrl>#loop</styleUrl></Pair></StyleMap>',
      '<Style id="lbl"><LabelStyle><color>ffffffff</color><scale>2</scale></LabelStyle></Style>',
      '<Style id="nofill"><PolyStyle><fill>0</fill></PolyStyle></Style>',
      '<Placemark id="unk"><styleUrl>#missing</styleUrl><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '<Placemark id="cyc"><styleUrl>#loop</styleUrl><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '<Placemark id="scaled"><styleUrl>#lbl</styleUrl><name>S</name><Point><coordinates>0,0,0</coordinates></Point></Placemark>',
      '<Placemark id="nofill"><styleUrl>#nofill</styleUrl><Polygon><outerBoundaryIs><LinearRing><coordinates>0,0,0 1,0,0 1,1,0 0,0,0</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>',
      '</Document></kml>',
    ].join('');
    const ds = KmlDataSource.loadString(xml);
    expect(ds.warnings.some((w) => w.includes("unknown styleUrl '#missing'"))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('cyclic styleUrl'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('LabelStyle scale 2'))).toBe(true);
    expect(ds.warnings.some((w) => w.includes('fill=0'))).toBe(true);
    expect(ds.entities.length).toBe(4);
  });
});

describe('KmlDataSource.load', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('load(url) fetches; the Document name wins over the URL file name', async () => {
    const fetchMock = vi.fn(async () => new Response(fixture('styles.kml'), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const ds = await KmlDataSource.load('http://example.test/data/pins.kml');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(ds.name).toBe('Styled KML');
    expect(ds.entities.length).toBe(3);
  });

  it('load(url) falls back to the URL file name (query stripped) when the Document has no name', async () => {
    const xml = '<kml><Document><Placemark id="a"><Point><coordinates>0,0,0</coordinates></Point></Placemark></Document></kml>';
    vi.stubGlobal('fetch', vi.fn(async () => new Response(xml, { status: 200 })));
    const ds = await KmlDataSource.load('http://example.test/data/pins.kml?token=1');
    expect(ds.name).toBe('pins.kml');
  });

  it('treats a string starting with "<" as inline XML without calling fetch', async () => {
    const fetchMock = vi.fn(async () => new Response('', { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const ds = await KmlDataSource.load('  <kml><Document><name>Inline</name></Document></kml>');
    expect(fetchMock).not.toHaveBeenCalled();
    expect(ds.name).toBe('Inline');
  });

  it('options.name overrides the Document name', () => {
    const ds = KmlDataSource.loadString(fixture('styles.kml'), { name: 'Custom' });
    expect(ds.name).toBe('Custom');
  });

  it('rejects on HTTP errors and on malformed XML', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('nope', { status: 404 })));
    await expect(KmlDataSource.load('http://example.test/missing.kml')).rejects.toThrow(/failed to fetch.*404/);
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<kml><Document>', { status: 200 })));
    await expect(KmlDataSource.load('http://example.test/broken.kml')).rejects.toThrow(/parseXml/);
  });
});
