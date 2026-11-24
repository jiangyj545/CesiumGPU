import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';

/**
 * Camera.pickGlobe 贴地链路「采样经纬度约定」回归闸门（2026-11-24）。
 *
 * 链路：pickGlobe → _clampHitToTerrain →（a）_sampleTerrainHeight 查高程、
 *（b）Measure.clampToTerrain 重建地表点（内部也查一次）。
 *
 * 约定（以源码为准）：
 *  - 地形网格顶点由大地经纬度（瓦片 bounds）经 ecefFromLonLatHeight 放置
 *   （QuantizedMeshDecoder），TerrainLayer.sampleHeight 按大地经纬度找瓦片、
 *   并按大地经纬度做重心插值（_buildVertexLonLatHeight 真椭球闭式解）；
 *  - 因此采样器期望的是**大地经纬度**。Measure.clampToTerrain 早已如此；
 *  - _sampleTerrainHeight 此前却按旧「线性压扁」反算（y/z 先除极半径比再
 *    atan2）——在武汉一带查到偏西 0.07°、偏南 0.15°（≈18 km）的位置：
 *    那里没有地形数据时拾取点根本不贴地，有数据时贴的是 18 km 外的高程。
 *
 * 既有贴地用例（measureTerrain.spec）都取 (0°, 0°)：两种反算在那里恰好重合，
 * 所以旧实现一直是绿的。本文件专取中经度 / 中纬度机位。
 */

const EARTH = Camera.EARTH_SCALE;
const DEG = 180 / Math.PI;

interface LonLat {
  lon: number;
  lat: number;
}

/** 记录每次查询经纬度的 stub 采样器（直接挂到 camera.globe.terrainLayer）。 */
function recordingSampler(heightAt: (lon: number, lat: number) => number): {
  queries: LonLat[];
  terrainLayer: { sampleHeight(lon: number, lat: number): number };
} {
  const queries: LonLat[] = [];
  return {
    queries,
    terrainLayer: {
      sampleHeight(lon: number, lat: number): number {
        queries.push({ lon, lat });
        return heightAt(lon, lat);
      },
    },
  };
}

/** 归一化 ECEF → 大地经纬高（度 / 米）。 */
function geodetic(p: Cartesian3): LonLat & { heightM: number } {
  const g = Cartographic.fromCartesian(new Cartesian3(p.x * EARTH, p.y * EARTH, p.z * EARTH));
  return { lon: g.longitude * DEG, lat: g.latitude * DEG, heightM: g.height * EARTH };
}

/** 在 (lon, lat) 上空 height 米正俯视的相机。 */
function nadirCamera(lon: number, lat: number, height: number): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon, lat, height } });
  return camera;
}

/** 不挂地形时该像素的纯椭球命中点（= setView 目的地径向正下方）。 */
function ellipsoidHit(lon: number, lat: number, height: number, ndcX = 0, ndcY = 0): Cartesian3 {
  const hit = nadirCamera(lon, lat, height).pickGlobe(ndcX, ndcY);
  if (hit === null) throw new Error('pickGlobe missed the globe in a nadir setup');
  return hit;
}

function angularGap(a: LonLat, b: LonLat): number {
  return Math.max(Math.abs(a.lon - b.lon), Math.abs(a.lat - b.lat));
}

/**
 * 引擎高度是「沿径向缩放」：把地表点 (φ) 抬高 h 米后，该点的大地纬度比 φ 小
 * e²·sinφ·cosφ·h/(a+h)（度）——800 m 约 2e-5°（≈2 m）。setView {lon,lat,height}
 * 的相机、clampToTerrain 的贴地点都有同一性质，不是反算误差。
 */
function radialTiltDeg(latDeg: number, heightM: number): number {
  const e2 = 1 - (6356752.3142 / 6378137) ** 2;
  const phi = (latDeg * Math.PI) / 180;
  return Math.abs(e2 * Math.sin(phi) * Math.cos(phi) * (heightM / 6378137) / (1 + heightM / 6378137)) * DEG;
}

/** 径向离地高度（米）：引擎高度语义（ecefFromLonLatHeight / clampToTerrain / camH 同款）。 */
function radialHeightM(p: Cartesian3): number {
  return (Cartesian3.magnitude(p) / Camera.surfaceRadius(p) - 1) * EARTH;
}

/** [说明, lon, lat, 相机高度米]——各示例页的真实机位量级。 */
const SITES: Array<[string, number, number, number]> = [
  ['武汉（86 页）', 114.30, 30.59, 50_000],
  ['北京（34 页）', 116.4, 39.9, 30_000],
  ['费城（20 页，负经度）', -75.28, 40.08, 20_000],
  ['湖北（85 页量级）', 113.0, 42.8, 700_000],
  ['南半球', 151.2, -33.9, 60_000],
];

describe('Camera.pickGlobe 贴地链路：采样器按大地经纬度被查询', () => {
  it.each(SITES)('%s：首查 = 命中点大地经纬度（< 1e-9°），后续查询留在径向倾斜邻域', (_label, lon, lat, height) => {
    const camera = nadirCamera(lon, lat, height);
    const { queries, terrainLayer } = recordingSampler(() => 800);
    camera.globe = { terrainLayer };
    camera.pickGlobe(0, 0);

    const expected = geodetic(ellipsoidHit(lon, lat, height));
    // 链路形态：首查（_sampleTerrainHeight）→ clampToTerrain 内查 → 复查收敛
    expect(queries.length).toBeGreaterThanOrEqual(2);
    // 首查（_sampleTerrainHeight 作用于纯椭球命中点）必须就是它的大地经纬度
    const first = queries[0];
    expect(angularGap(first, expected), `首查 ${JSON.stringify(first)}`).toBeLessThan(1e-9);
    // 贴地后的点沿径向抬高 800 m，其大地纬度比地表点小 radialTiltDeg（≈2e-5°）；
    // 后续查询（含 clampToTerrain 的复查）都应留在这一量级内——旧实现偏 0.07°~0.18°
    const neighbourhood = radialTiltDeg(lat, 800) + 1e-6;
    for (const q of queries) {
      expect(angularGap(q, expected), `查询 ${JSON.stringify(q)}`).toBeLessThan(neighbourhood);
    }
  });

  it.each(SITES)('%s：已知真椭球面点（resolveDestination 生成）→ 采样经纬度与其 Cartographic.fromCartesian 一致（< 1e-6°）', (_label, lon, lat, height) => {
    // 已知点：引擎自己放置的地表点（TRUE WGS84，h = 0）
    const known = Camera.resolveDestination({ lon, lat, height: 0 });
    const expected = geodetic(known);
    expect(Math.abs(expected.lon - lon)).toBeLessThan(1e-9);
    expect(Math.abs(expected.lat - lat)).toBeLessThan(1e-9);
    // 正上方拾取命中的就是这个已知点（亚毫米）
    expect(Cartesian3.distance(ellipsoidHit(lon, lat, height), known) * EARTH).toBeLessThan(1e-3);

    const camera = nadirCamera(lon, lat, height);
    const { queries, terrainLayer } = recordingSampler(() => 800);
    camera.globe = { terrainLayer };
    camera.pickGlobe(0, 0);

    expect(angularGap(queries[0], expected), `首查 ${JSON.stringify(queries[0])}`).toBeLessThan(1e-6);
  });

  it.each(SITES)('%s：斜视像素同样按命中点大地经纬度查询', (_label, lon, lat, height) => {
    const ndcX = 0.3, ndcY = -0.2;
    const camera = nadirCamera(lon, lat, height);
    const { queries, terrainLayer } = recordingSampler(() => 1200);
    camera.globe = { terrainLayer };
    camera.pickGlobe(ndcX, ndcY);

    const expected = geodetic(ellipsoidHit(lon, lat, height, ndcX, ndcY));
    // 斜视命中点离天底点有几十公里，证明测的不是「恰好正下方」
    expect(angularGap(expected, { lon, lat })).toBeGreaterThan(0.01);
    // 首查（_sampleTerrainHeight）严格等于命中点的大地经纬度
    expect(angularGap(queries[0], expected), `首查 ${JSON.stringify(queries[0])}`).toBeLessThan(1e-9);
    // pickGlobe 用球面近似求交，斜视命中点离椭球面可达数百米（700 km 机位约
    // 270 m），其大地纬度与径向参数纬度天然相差 ~1e-5°——clampToTerrain 的
    // 查询按后者（地形网格键），这里只要求全部查询留在同一邻域：旧实现首查就
    // 偏 0.11°~0.18°，远超此界。
    for (const q of queries) {
      expect(angularGap(q, expected), `查询 ${JSON.stringify(q)}`).toBeLessThan(1e-4);
    }
  });

  it('赤道本初子午线是对照点：两种反算在此重合（既有 (0,0) 用例抓不到旧 bug）', () => {
    const camera = nadirCamera(0, 0, 50_000);
    const { queries, terrainLayer } = recordingSampler(() => 800);
    camera.globe = { terrainLayer };
    camera.pickGlobe(0, 0);
    for (const q of queries) {
      expect(Math.abs(q.lon)).toBeLessThan(1e-9);
      expect(Math.abs(q.lat)).toBeLessThan(1e-9);
    }
  });

  it('地形只存在于拾取点附近时，命中点贴到该处地形高度（旧实现查 18 km 外 → 不贴地）', () => {
    const [lon, lat] = [114.30, 30.59];
    const RADIUS = 0.02; // ≈2 km：远小于旧实现的查询偏差（0.07° / 0.15°）
    const { queries, terrainLayer } = recordingSampler(
      (qLon, qLat) => (Math.abs(qLon - lon) < RADIUS && Math.abs(qLat - lat) < RADIUS ? 650 : 0),
    );
    const camera = nadirCamera(lon, lat, 50_000);
    camera.globe = { terrainLayer };
    const hit = camera.pickGlobe(0, 0)!;

    expect(queries.length).toBeGreaterThanOrEqual(2);
    // 引擎高度是径向语义：贴地点 = 地表点 × (1 + h/a)，径向高度精确等于采样高程
    expect(Math.abs(radialHeightM(hit) - 650)).toBeLessThan(1e-3);
    // 同一点的大地高比 h 小 h·(N/a − 1)（650 m 时约 0.56 m）——约定如此，一并钉住
    const nOverA = 1 / Math.sqrt(1 - (1 - (6356752.3142 / 6378137) ** 2) * Math.sin((lat * Math.PI) / 180) ** 2);
    expect(Math.abs(geodetic(hit).heightM - (650 - 650 * (nOverA - 1)))).toBeLessThan(0.02);
    // 大地纬度比目标小 radialTiltDeg（≈1.7e-5°）
    expect(angularGap(geodetic(hit), { lon, lat })).toBeLessThan(radialTiltDeg(lat, 650) + 1e-6);
  });

  it('采样返回 0 / 未挂地形层：保持纯椭球命中（既有行为不变）', () => {
    const [lon, lat, height] = [114.30, 30.59, 50_000];
    const reference = ellipsoidHit(lon, lat, height);

    const bare = nadirCamera(lon, lat, height).pickGlobe(0, 0)!;
    expect(Cartesian3.distance(bare, reference)).toBe(0);

    const { queries, terrainLayer } = recordingSampler(() => 0);
    const camera = nadirCamera(lon, lat, height);
    camera.globe = { terrainLayer };
    const flat = camera.pickGlobe(0, 0)!;
    expect(queries).toHaveLength(1); // 首查为 0 即返回，不再重建
    expect(Cartesian3.distance(flat, reference)).toBe(0);
  });
});
