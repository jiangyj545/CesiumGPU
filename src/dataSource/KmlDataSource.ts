import { parseKml, kmlToEntities } from './KmlParser';
import type { KmlModel } from './KmlParser';
import { EntityCollection } from './EntityCollection';

/**
 * KmlDataSource - loads KML documents into a collection of {@link Entity}
 * instances, mirroring Cesium's `KmlDataSource` (documented subset).
 *
 * Supported: Document/Folder/Placemark, Point/LineString/LinearRing/Polygon/
 * MultiGeometry, Style/StyleMap(`normal`)/styleUrl + inline Style overrides,
 * aabbggrr colours, TimeStamp/TimeSpan availability, ExtendedData/Data
 * properties, altitudeMode clampToGround / absolute. Unsupported members are
 * recorded in {@link KmlDataSource.warnings} (never silent) — see
 * {@link parseKml} for the full list.
 */
export interface KmlLoadOptions {
  /** Data source name (default: the Document's `name`, else the URL file name, else `'KML'`). */
  name?: string;
}

/**
 * KmlDataSource - a loaded KML document: {@link KmlDataSource.entities},
 * the parsed {@link KmlDataSource.model} and all {@link KmlDataSource.warnings}.
 * Shape mirrors {@link CzmlDataSource} / `GeoJsonDataSource` (`load` / `loadString`).
 *
 * ```typescript
 * const kml = await KmlDataSource.load('/examples/data/pins.kml');
 * viewer.scene.entities.addAll(kml.entities);
 * ```
 */
export class KmlDataSource {
  /** Name of this data source (options.name > Document name > URL file name > 'KML'). */
  name: string;

  /** Entities created by {@link KmlDataSource.load} / {@link KmlDataSource.loadString}. */
  readonly entities: EntityCollection = new EntityCollection();

  /** Warnings for skipped / unsupported / malformed members (never thrown). */
  readonly warnings: string[] = [];

  /** Parsed KML model (resolved placemarks; MultiGeometry already flattened). */
  readonly model: KmlModel;

  /**
   * @param name  - data source name.
   * @param model - parsed KML model.
   */
  constructor(name: string, model: KmlModel) {
    this.name = name;
    this.model = model;
  }

  /**
   * Load KML from a URL or an XML string.
   *
   * A string whose first non-whitespace character is `<` is treated as inline
   * KML text (no fetch); anything else is treated as a URL.
   *
   * @param input - URL to fetch or inline KML XML text.
   * @param options - load options (`name`).
   * @returns a promise resolving to the populated data source.
   * @throws when fetching fails, or the XML is malformed / root is not `<kml>`.
   */
  static async load(input: string, options: KmlLoadOptions = {}): Promise<KmlDataSource> {
    if (typeof input !== 'string') {
      throw new Error('KmlDataSource.load: input must be a URL string or KML XML text');
    }
    const trimmedStart = input.trimStart();
    if (trimmedStart.startsWith('<')) {
      return KmlDataSource.loadString(input, options);
    }
    const response = await fetch(input);
    if (!response.ok) {
      throw new Error(`KmlDataSource.load: failed to fetch '${input}' (HTTP ${response.status})`);
    }
    const text = await response.text();
    const file = input.split(/[?#]/)[0].split('/');
    const defaultName = file[file.length - 1] || 'KML';
    return KmlDataSource.fromText(text, defaultName, options);
  }

  /**
   * Load KML from an XML string (no fetch).
   *
   * @param text - KML XML text.
   * @param options - load options (`name`).
   * @returns the populated data source.
   * @throws when the XML is malformed (`parseXml` line/column message) or the
   *   root element is not `<kml>`.
   */
  static loadString(text: string, options: KmlLoadOptions = {}): KmlDataSource {
    return KmlDataSource.fromText(text, 'KML', options);
  }

  /**
   * Parse XML text and convert every placemark to entities.
   *
   * @param text - KML XML text.
   * @param defaultName - fallback name when neither options.name nor Document.name exists.
   * @param options - load options (`name`).
   */
  private static fromText(
    text: string,
    defaultName: string,
    options: KmlLoadOptions
  ): KmlDataSource {
    const model = parseKml(text);
    const name = options.name ?? model.name ?? defaultName;
    const source = new KmlDataSource(name, model);
    source.warnings.push(...model.warnings);
    source.warnings.push(...kmlToEntities(model, source.entities));
    return source;
  }
}

export default KmlDataSource;
