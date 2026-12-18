/**
 * index.mjs - bench scene registry (import order = run order).
 * Each scene module default-exports { name, requires(), run(ctx) } per the run.mjs scene contract.
 */
import cityTiles from './cityTiles.mjs';
import gltfModel from './gltfModel.mjs';
import points1m from './points1m.mjs';
import splats1m from './splats1m.mjs';
import terrainImagery from './terrainImagery.mjs';

export default [cityTiles, gltfModel, points1m, splats1m, terrainImagery];
