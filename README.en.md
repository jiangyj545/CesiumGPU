# CesiumGPU

[简体中文](README.md) | English

An independent **WebGPU** 3D globe rendering engine with a CesiumJS-like API, written in TypeScript.
CesiumGPU contains no CesiumJS source code and does not depend on CesiumJS.

> **Project status**: version `0.2.0` was published to npm on 2026-12-25 — install with
> `npm install cesiumgpu`. Version `0.3.0` (unified weather system W1–W9) and `0.4.0` (task-phase
> display M2 on the 91 replay page and 97 dashboard, M4 low-altitude training cockpit & examiner
> debrief pages, and six 90 / 91-page fixes) are frozen in the CHANGELOG but not yet tagged or
> published to npm. The API is a compatible subset of CesiumJS, not a drop-in
> replacement; see the [migration guide from CesiumJS](docs/guides/migration-from-cesium.md) (Chinese).

## Highlights

| Capability | Notes |
|---|---|
| Rendering | Deferred G-Buffer pipeline, WBOIT transparency, atmospheric scattering, TAA, 3-stage cascaded shadows (PCF/PCSS), SSAO, bloom / FXAA |
| Imagery | XYZ / WMS / WMTS / TMS / ArcGIS MapServer / Bing providers, multi-layer compositing, LRU tile texture cache |
| Terrain | quantized-mesh (local / LERC1) and Terrarium providers, `sampleHeight`, clamp-to-ground |
| 3D Tiles | `Tileset3D`: b3dm / glb / pnts / i3dm / cmpt, implicit tiling, multi-content, compressed glTF (Draco / meshopt / sparse) |
| Vector data | `Entity` with 13 graphics types (point / polyline / polygon / label / model / path / cylinder / wall / corridor / rectangle / ellipsoid / box / billboard); data sources `GeoJsonDataSource`, `CzmlDataSource` and `KmlDataSource` (documented subsets — unsupported members are reported in `warnings`) |
| 3D Gaussian Splatting | `SplatModel` / `SplatLayer`: SPZ / PLY loading, GPU projection and sorting, chunked LOD / streaming |
| PBR | `Model.fromGltfAsync({ shadingModel: 'pbr' })`: GGX + analytic IBL on the linear HDR pipeline |
| Effects | Compute particles, weather, fog, lightning, FFT ocean, volume rendering, dynamic wall, circle scan |

The full feature matrix (Chinese) is in [README.md](README.md).

## Requirements

- A browser with **WebGPU** (no WebGL2 fallback): Chrome / Edge 113+ is tested in this repository;
  Firefox 141+ and Safari 26+ are documented targets, not tested in this repository or CI.
- HTTPS or `localhost` (secure context).
- Node.js ≥ 20 for building from source.

## Quick start (from source)

```bash
git clone https://gitee.com/jiangyunjie/cesium-gpu.git
cd cesium-gpu
npm ci
npm run dev        # http://localhost:3000 (examples at /examples/)
```

```typescript
import { Viewer, Cartesian3 } from './src/index';

const viewer = new Viewer('cesiumContainer');
await viewer.initialize();                       // WebGPU init — must be awaited

viewer.camera.flyTo({
  destination: Cartesian3.fromDegrees(116.4, 39.9, 20_000_000), // lon, lat, height (m)
  duration: 3,
});

viewer.globe.loadImageryFromUrl('/images/world.jpg').catch(() => {
  viewer.globe.generateProceduralTexture();
});
```

More runnable snippets: [docs/guides/quick-start.md](docs/guides/quick-start.md) (Chinese).

## Examples and playground

After `npm run dev`:

- `http://localhost:3000/examples/` — example portal (140+ pages)
- `http://localhost:3000/examples/playground.html` — Sandcastle-style editor: pick an example,
  edit its module code in the browser and run it in an iframe. **Dev server only** (it imports
  `/src/index.ts`, so it does not work on static hosting).

## Documentation

- [Guides index](docs/guides/README.md) — 16 topic guides (Chinese)
- [Migration from CesiumJS](docs/guides/migration-from-cesium.md) — same-name API, renames, missing
  capabilities, coordinate and lifecycle differences (Chinese)
- API reference: run `npm run docs:api` (TypeDoc → `docs/api/index.html`)
- [Performance benchmarks](docs/perf/README.md) — methodology and measured report
  ([2026-12-19 · NVIDIA Blackwell / Chrome 158](docs/perf/bench-2026-12-19-blackwell.md))

The guides are currently written in Chinese; English translations are not available yet.

## Building the library

```bash
npm run build:lib   # dist-lib/: ESM + UMD (global CesiumGPU) + .d.ts
```

## License and credits

Released under [Apache-2.0](LICENSE). Third-party code and asset attribution: [NOTICE](NOTICE) and
[CREDITS.md](CREDITS.md) (the latter still lists items awaiting confirmation).
