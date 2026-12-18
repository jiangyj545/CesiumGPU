/**
 * octvertexnormals normals through terrainCoverageClip:
 *  - no cover / no overlap -> same normals reference passes through;
 *  - clipped -> original surface normals pass through; added vertices get the
 *    mean of their source triangle's three vertex normals (unnormalized;
 *    shared vertices keep the first-written value); skirt segment shifts by
 *    addedVertexCount;
 *  - omitted / mismatched length -> clipped.normals is undefined.
 */
import { describe, expect, it } from 'vitest';
import { clipTerrainMeshForCoverage, clipSurfaceOutsideRects } from '../../src/scene/terrainCoverageClip';
import type { TerrainTileBounds } from '../../src/terrain/TerrainLayer';

const A = 6378137;
const E2 = 1 - (6356752.3142 / A) ** 2;

function ecef(lon: number, lat: number, h = 100): [number, number, number] {
  const la = (lat * Math.PI) / 180;
  const lo = (lon * Math.PI) / 180;
  const n = 1 / Math.sqrt(1 - E2 * Math.sin(la) ** 2);
  const s = 1 + h / A;
  return [n * Math.cos(la) * Math.cos(lo) * s, n * Math.cos(la) * Math.sin(lo) * s, n * (1 - E2) * Math.sin(la) * s];
}

const N0: [number, number, number] = [1, 0, 0];
const N1: [number, number, number] = [0, 1, 0];
const N2: [number, number, number] = [0, 0, 1];
const N3: [number, number, number] = [-1, 0, 0];
const NS: [number, number, number] = [0.5, 0.5, 0.5];

interface QuadMesh {
  positions: Float32Array;
  indices: Uint32Array;
  skirtVertexStart: number;
  normals: Float32Array;
}

// z=0/x=0/y=0 tile (west=-180, east=0, south=-90, north=90): surface quad over
// lon -180..-90 x lat -90..0 plus one skirt copy (vertex 4, SW pushed down).
function quadMesh(): QuadMesh {
  const positions = new Float32Array([
    ...ecef(-180, -90),
    ...ecef(-90, -90),
    ...ecef(-180, 0),
    ...ecef(-90, 0),
    ...ecef(-180, -90, -400),
  ]);
  const indices = Uint32Array.from([0, 1, 2, 1, 3, 2, 0, 4, 1]);
  const normals = Float32Array.from([...N0, ...N1, ...N2, ...N3, ...NS]);
  return { positions, indices, skirtVertexStart: 4, normals };
}

// Cover rect = east half of the quad (lon -135..-90). The SE-NW diagonal crossing
// is computed from both triangles (same toFixed(9) key -> dedupe hits; the
// first-written triangle mean is kept).
const COVER: TerrainTileBounds = { west: -135, east: -90, south: -90, north: 0 };
const FAR: TerrainTileBounds = { west: 10, east: 20, south: 10, north: 20 };

function normalAt(n: Float32Array, i: number): [number, number, number] {
  return [n[i * 3], n[i * 3 + 1], n[i * 3 + 2]];
}

describe('terrainCoverageClip: octvertexnormals normals passthrough', () => {
  it('no cover / no overlap -> same normals reference', () => {
    const mesh = quadMesh();
    const none = clipTerrainMeshForCoverage(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, null, undefined, -180, mesh.normals);
    expect(none.positions).toBe(mesh.positions);
    expect(none.normals).toBe(mesh.normals);
    expect(Array.from(none.indices)).toEqual(Array.from(mesh.indices));

    const miss = clipTerrainMeshForCoverage(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [FAR], -180, mesh.normals);
    expect(miss.positions).toBe(mesh.positions);
    expect(miss.normals).toBe(mesh.normals);
  });

  it('clipped: originals pass through, new vertices get triangle mean, skirt shifts', () => {
    const mesh = quadMesh();
    const r = clipTerrainMeshForCoverage(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [COVER], -180, mesh.normals);
    expect(r.skirtVertexStart).toBe(7);
    expect(r.positions.length).toBe(8 * 3);
    expect(r.normals).toBeDefined();
    const n = r.normals as Float32Array;
    expect(n.length).toBe(r.positions.length);

    expect(normalAt(n, 0)).toEqual(N0);
    expect(normalAt(n, 1)).toEqual(N1);
    expect(normalAt(n, 2)).toEqual(N2);
    expect(normalAt(n, 3)).toEqual(N3);

    // triA = [0,1,2] mean (1/3,1/3,1/3); triB = [1,3,2] mean (-1/3,1/3,1/3).
    // New vertices 4 (P_ab) and 5 (P_bc) come from triA; 6 (Q1) from triB.
    for (const idx of [4, 5]) {
      const v = normalAt(n, idx);
      expect(v[0]).toBeCloseTo(1 / 3, 6);
      expect(v[1]).toBeCloseTo(1 / 3, 6);
      expect(v[2]).toBeCloseTo(1 / 3, 6);
    }
    const q1 = normalAt(n, 6);
    expect(q1[0]).toBeCloseTo(-1 / 3, 6);
    expect(q1[1]).toBeCloseTo(1 / 3, 6);
    expect(q1[2]).toBeCloseTo(1 / 3, 6);
    // Shared crossing on the SE-NW diagonal keeps triA's mean (x = +1/3, not -1/3).
    expect(normalAt(n, 5)[0]).toBeCloseTo(1 / 3, 6);

    // Skirt copy normal (original vertex 4) shifted to 4 + 3 = 7, value kept.
    expect(normalAt(n, 7)).toEqual(NS);

    // Indices: triA fan (2 tris) + triB (1 tri) + skirt [0,4,1] shifted to [0,7,1].
    expect(Array.from(r.indices)).toEqual([0, 4, 5, 0, 5, 2, 6, 2, 5, 0, 7, 1]);

    // Positions isomorphic: skirt vertex moved from index 4 to 7 (same values).
    expect(r.positions[7 * 3]).toBe(mesh.positions[4 * 3]);
    expect(r.positions[7 * 3 + 1]).toBe(mesh.positions[4 * 3 + 1]);
    expect(r.positions[7 * 3 + 2]).toBe(mesh.positions[4 * 3 + 2]);

    // Input normals are not mutated.
    expect(Array.from(mesh.normals)).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0.5, 0.5, 0.5]);
  });

  it('omitted normals -> undefined; geometry identical to the normals call', () => {
    const mesh = quadMesh();
    const r = clipTerrainMeshForCoverage(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [COVER], -180);
    expect(r.normals).toBeUndefined();
    expect(r.skirtVertexStart).toBe(7);
    const withN = clipTerrainMeshForCoverage(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [COVER], -180, mesh.normals);
    expect(Array.from(r.indices)).toEqual(Array.from(withN.indices));
    expect(Array.from(r.positions)).toEqual(Array.from(withN.positions));
  });

  it('mismatched normals length is treated as not provided -> undefined', () => {
    const mesh = quadMesh();
    const short = new Float32Array(mesh.normals.length - 1);
    const r = clipTerrainMeshForCoverage(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, null, [COVER], -180, short);
    expect(r.normals).toBeUndefined();
    expect(r.skirtVertexStart).toBe(7);
    const none = clipTerrainMeshForCoverage(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, null, undefined, -180, short);
    expect(none.normals).toBeUndefined();
  });

  it('clipSurfaceOutsideRects direct: normals present on clip, null on miss', () => {
    const mesh = quadMesh();
    const clip = clipSurfaceOutsideRects(
      mesh.positions, mesh.indices, mesh.skirtVertexStart, [COVER], -180, mesh.normals);
    expect(clip).not.toBeNull();
    expect(clip?.normals).toBeDefined();
    expect(clip?.normals?.length).toBe(clip?.positions.length);
    expect(clip?.addedVertexCount).toBe(3);
    const miss = clipSurfaceOutsideRects(mesh.positions, mesh.indices, 4, [FAR], -180, mesh.normals);
    expect(miss).toBeNull();
  });
});
