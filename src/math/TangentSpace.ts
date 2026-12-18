/**
 * TangentSpace - 顶点切线生成（法线贴图用的 TBN 基，材质与色彩 PBR 改造 W1）。
 *
 * glTF 规范：TBN = 切线 T（沿 +U）、副切线 B（沿 +V）、法线 N；顶点 `TANGENT` 属性的
 * w 分量 = sign(N × T · B)（+1 / −1），片元端 `B = cross(N, T) · w` 重建（GBufferShader.fs_pbr）。
 *
 * `generateTangents` 是 mikktspace 的简化版：逐三角形按 UV 参数化求切线 / 副切线方向，
 * 累加到三个顶点，再对每个顶点用法线做 Gram-Schmidt 正交化、归一化，w 取累加副切线
 * 与 `N × T` 的符号。纯函数、无依赖（math 为叶子层），loader → math 合规。
 */

/**
 * 逐顶点生成切线。
 *
 * @param positions  顶点位置，3 float / 顶点
 * @param normals    顶点法线，3 float / 顶点（长度任意，内部归一化）
 * @param uvs        顶点 UV，2 float / 顶点
 * @param indices    三角形索引表（3 个 / 三角形；Uint16Array / Uint32Array / 普通数组均可）
 * @returns Float32Array，4 float / 顶点 `(tx, ty, tz, w)`，长度 = 顶点数 × 4
 * @throws {TypeError}      数组长度与顶点数不一致
 * @throws {RangeError}     索引越界（≥ 顶点数）或索引数不是 3 的倍数
 *
 * 退化处理（与 mikktspace 同口径）：
 *  - UV 面积为 0（r = s1·t2 − s2·t1 ≈ 0）或含非有限值的三角形**不贡献**切线；
 *  - 顶点累加切线经正交化后长度 ≈ 0（切线与法线平行 / 该顶点没有被有效三角形覆盖）：
 *    取与法线正交的确定性别名轴（`cross(N, |N.y| < 0.9 ? ŷ : x̂)`），w = +1——不产生 NaN。
 */
export function generateTangents(
  positions: Float32Array,
  normals: Float32Array,
  uvs: Float32Array,
  indices: ArrayLike<number>,
): Float32Array {
  if (positions.length % 3 !== 0) {
    throw new TypeError(`generateTangents: positions 长度 ${positions.length} 不是 3 的倍数`);
  }
  const vertexCount = positions.length / 3;
  if (normals.length !== positions.length) {
    throw new TypeError(`generateTangents: normals 长度 ${normals.length} ≠ positions 长度 ${positions.length}`);
  }
  if (uvs.length !== vertexCount * 2) {
    throw new TypeError(`generateTangents: uvs 长度 ${uvs.length} ≠ 2 × 顶点数 ${vertexCount}`);
  }
  if (indices.length % 3 !== 0) {
    throw new RangeError(`generateTangents: 索引数 ${indices.length} 不是 3 的倍数`);
  }

  const tangentAcc = new Float32Array(vertexCount * 3);
  const bitangentAcc = new Float32Array(vertexCount * 3);

  const triangleCount = indices.length / 3;
  for (let t = 0; t < triangleCount; t++) {
    const i0 = indices[t * 3];
    const i1 = indices[t * 3 + 1];
    const i2 = indices[t * 3 + 2];
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount || i0 < 0 || i1 < 0 || i2 < 0) {
      throw new RangeError(`generateTangents: 三角形 ${t} 的索引 (${i0}, ${i1}, ${i2}) 越界（顶点数 ${vertexCount}）`);
    }

    const p0x = positions[i0 * 3], p0y = positions[i0 * 3 + 1], p0z = positions[i0 * 3 + 2];
    const e1x = positions[i1 * 3] - p0x, e1y = positions[i1 * 3 + 1] - p0y, e1z = positions[i1 * 3 + 2] - p0z;
    const e2x = positions[i2 * 3] - p0x, e2y = positions[i2 * 3 + 1] - p0y, e2z = positions[i2 * 3 + 2] - p0z;
    const s1 = uvs[i1 * 2] - uvs[i0 * 2], t1 = uvs[i1 * 2 + 1] - uvs[i0 * 2 + 1];
    const s2 = uvs[i2 * 2] - uvs[i0 * 2], t2 = uvs[i2 * 2 + 1] - uvs[i0 * 2 + 1];
    const r = s1 * t2 - s2 * t1;
    // UV 退化 / 非有限值：该三角形对切线无定义，跳过
    if (!(Math.abs(r) > 1e-12) || !Number.isFinite(r)
      || !Number.isFinite(e1x + e1y + e1z + e2x + e2y + e2z)) {
      continue;
    }
    const invR = 1 / r;
    // 沿 +U 的切线方向、沿 +V 的副切线方向（Lengyel 形式，与 mikktspace 同向）
    const sdx = (t2 * e1x - t1 * e2x) * invR;
    const sdy = (t2 * e1y - t1 * e2y) * invR;
    const sdz = (t2 * e1z - t1 * e2z) * invR;
    const tdx = (s1 * e2x - s2 * e1x) * invR;
    const tdy = (s1 * e2y - s2 * e1y) * invR;
    const tdz = (s1 * e2z - s2 * e1z) * invR;
    for (const i of [i0, i1, i2]) {
      tangentAcc[i * 3] += sdx;
      tangentAcc[i * 3 + 1] += sdy;
      tangentAcc[i * 3 + 2] += sdz;
      bitangentAcc[i * 3] += tdx;
      bitangentAcc[i * 3 + 1] += tdy;
      bitangentAcc[i * 3 + 2] += tdz;
    }
  }

  const out = new Float32Array(vertexCount * 4);
  for (let i = 0; i < vertexCount; i++) {
    let nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
    const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (nLen > 1e-12 && Number.isFinite(nLen)) {
      nx /= nLen; ny /= nLen; nz /= nLen;
    } else {
      nx = 0; ny = 0; nz = 1;
    }

    let tx = tangentAcc[i * 3], ty = tangentAcc[i * 3 + 1], tz = tangentAcc[i * 3 + 2];
    // Gram-Schmidt：T' = T − N (N·T)
    const ndotT = nx * tx + ny * ty + nz * tz;
    tx -= nx * ndotT;
    ty -= ny * ndotT;
    tz -= nz * ndotT;
    const tLen = Math.sqrt(tx * tx + ty * ty + tz * tz);
    if (tLen > 1e-10 && Number.isFinite(tLen)) {
      tx /= tLen; ty /= tLen; tz /= tLen;
    } else {
      // 退化：取与法线正交的确定性别名轴——N 不近 ±ŷ 时用 cross(N, ŷ)，否则 cross(N, x̂)
      //（两者在各自条件下长度 ≥ 0.9，不会再次退化）
      let cx: number, cy: number, cz: number;
      if (Math.abs(ny) < 0.9) {
        cx = -nz; cy = 0; cz = nx;    // cross(N, ŷ)
      } else {
        cx = 0; cy = nz; cz = -ny;    // cross(N, x̂)
      }
      const cLen = Math.sqrt(cx * cx + cy * cy + cz * cz);
      tx = cx / cLen;
      ty = cy / cLen;
      tz = cz / cLen;
    }

    // w = sign(N × T · B)：副切线（累加的 +V 方向）与 N × T 同向为 +1
    const cxx = ny * tz - nz * ty;
    const cyy = nz * tx - nx * tz;
    const czz = nx * ty - ny * tx;
    const wSign = (cxx * bitangentAcc[i * 3] + cyy * bitangentAcc[i * 3 + 1] + czz * bitangentAcc[i * 3 + 2]) < 0 ? -1 : 1;

    out[i * 4] = tx;
    out[i * 4 + 1] = ty;
    out[i * 4 + 2] = tz;
    out[i * 4 + 3] = wSign;
  }
  return out;
}
