/**
 * VolumeShader - WebGPU 3D 体渲染统一着色器（P0-1）。
 *
 * 在地理 ENU 包围盒（局部坐标 [-0.5, 0.5]^3）内执行片元光线步进，支持 4 种模式：
 *   - 0 = raymarch   ：前向体积积分（Front-to-Back Alpha Compositing + 传递函数）
 *   - 1 = isosurface ：等值面穿越 + 4 步二分精化 + 中心差分梯度 Blinn-Phong 光照
 *   - 2 = slice      ：三向正交切片（X / Y / Z 解析平面求交，无步进混叠）
 *   - 3 = cloud      ：体素云团散射（Beer-Lambert + Henyey-Greenstein + 4 步光步进）
 *
 * 管线绘制盒体背面（cullMode: 'front'），片元使用 CPU 侧 f64 预计算好的局部相机位置
 * `cameraLocalPos` 与插值后的局部背面点 `localPos` 构造射线，避免 f32 逆矩阵在地球尺度
 * 下的精度相消，同时天然支持相机飞入体数据内部。
 *
 * Uniform 布局（VOLUME_UBO_SIZE = 224 字节，全 16 字节对齐，杜绝 vec2/vec3 对齐漂移）：
 *   offset   0 : viewProj       mat4x4<f32>  (64 B)
 *   offset  64 : modelMatrix    mat4x4<f32>  (64 B)
 *   offset 128 : cameraLocalPos vec4<f32>    (16 B) xyz = 局部空间相机位置, w = time (s)
 *   offset 144 : params0        vec4<f32>    (16 B) x = mode, y = steps, z = opacityScale, w = isoThreshold
 *   offset 160 : params1        vec4<f32>    (16 B) x = sliceX, y = sliceY, z = sliceZ, w = sliceAxisMask
 *   offset 176 : sunDir         vec4<f32>    (16 B) xyz = 局部单位太阳方向, w = stepJitter (0/1)
 *   offset 192 : volumeSize     vec4<f32>    (16 B) x = nx, y = ny, z = nz, w = sliceThickness
 *   offset 208 : boxAspect      vec4<f32>    (16 B) xyz = 归一化盒体纵横比（梯度校正）, w = unused
 */

/** VolumeUniforms 缓冲总字节数（224 B = 56 floats，严格 16 字节对齐）。 */
export const VOLUME_UBO_SIZE = 224;

/** VolumeUniforms 各字段字节偏移（单一来源，与 WGSL struct 逐成员一致）。 */
export const VOLUME_UBO_OFFSETS = {
  viewProj: 0,
  modelMatrix: 64,
  cameraLocalPos: 128,
  params0: 144,
  params1: 160,
  sunDir: 176,
  volumeSize: 192,
  boxAspect: 208,
} as const;

export const VOLUME_SHADER = /* wgsl */ `
struct VolumeUniforms {
  viewProj       : mat4x4<f32>,
  modelMatrix    : mat4x4<f32>,
  cameraLocalPos : vec4<f32>,   // xyz = camera in local [-0.5, 0.5]^3 space, w = time (s)
  params0        : vec4<f32>,   // x = mode (0..3), y = steps, z = opacityScale, w = isoThreshold
  params1        : vec4<f32>,   // x = sliceX, y = sliceY, z = sliceZ, w = sliceAxisMask (bit 0/1/2)
  sunDir         : vec4<f32>,   // xyz = unit sun direction in local space, w = stepJitter (0/1)
  volumeSize     : vec4<f32>,   // x = nx, y = ny, z = nz, w = sliceThickness
  boxAspect      : vec4<f32>,   // xyz = relative box side scale (for gradient), w = unused
};

@group(0) @binding(0) var<uniform> u             : VolumeUniforms;
@group(0) @binding(1) var          volumeTex     : texture_3d<f32>;
@group(0) @binding(2) var          volumeSampler : sampler;
@group(0) @binding(3) var          tfTex         : texture_2d<f32>;
@group(0) @binding(4) var          tfSampler     : sampler;

struct VSOut {
  @builtin(position) clipPos  : vec4<f32>,
  @location(0)       localPos : vec3<f32>,
};

@vertex
fn vs_main(@location(0) position : vec3<f32>) -> VSOut {
  var out : VSOut;
  let worldPos = u.modelMatrix * vec4<f32>(position, 1.0);
  out.clipPos  = u.viewProj * worldPos;
  out.localPos = position;
  return out;
}

fn sampleVolume(p : vec3<f32>) -> f32 {
  let uvw = clamp(p + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
  return textureSampleLevel(volumeTex, volumeSampler, uvw, 0.0).r;
}

fn sampleTF(val : f32) -> vec4<f32> {
  let t = clamp(val, 0.0, 1.0);
  return textureSampleLevel(tfTex, tfSampler, vec2<f32>(t, 0.5), 0.0);
}

fn sampleGradient(p : vec3<f32>) -> vec3<f32> {
  let invSize = vec3<f32>(
    1.0 / max(u.volumeSize.x, 2.0),
    1.0 / max(u.volumeSize.y, 2.0),
    1.0 / max(u.volumeSize.z, 2.0),
  );
  let gx = sampleVolume(p + vec3<f32>(invSize.x, 0.0, 0.0))
         - sampleVolume(p - vec3<f32>(invSize.x, 0.0, 0.0));
  let gy = sampleVolume(p + vec3<f32>(0.0, invSize.y, 0.0))
         - sampleVolume(p - vec3<f32>(0.0, invSize.y, 0.0));
  let gz = sampleVolume(p + vec3<f32>(0.0, 0.0, invSize.z))
         - sampleVolume(p - vec3<f32>(0.0, 0.0, invSize.z));
  let aspect = max(u.boxAspect.xyz, vec3<f32>(0.05));
  return vec3<f32>(gx / aspect.x, gy / aspect.y, gz / aspect.z);
}

fn boxNormalAt(p : vec3<f32>) -> vec3<f32> {
  let a = abs(p);
  if (a.x >= a.y && a.x >= a.z) {
    return vec3<f32>(select(-1.0, 1.0, p.x >= 0.0), 0.0, 0.0);
  }
  if (a.y >= a.z) {
    return vec3<f32>(0.0, select(-1.0, 1.0, p.y >= 0.0), 0.0);
  }
  return vec3<f32>(0.0, 0.0, select(-1.0, 1.0, p.z >= 0.0));
}

fn intersectUnitBox(ro : vec3<f32>, rd : vec3<f32>) -> vec2<f32> {
  let safeRd = vec3<f32>(
    select(rd.x, 1e-6, abs(rd.x) < 1e-6),
    select(rd.y, 1e-6, abs(rd.y) < 1e-6),
    select(rd.z, 1e-6, abs(rd.z) < 1e-6),
  );
  let invD = 1.0 / safeRd;
  let t0   = (vec3<f32>(-0.5) - ro) * invD;
  let t1   = (vec3<f32>(0.5)  - ro) * invD;
  let tMin = min(t0, t1);
  let tMax = max(t0, t1);
  let tEnter = max(max(tMin.x, tMin.y), tMin.z);
  let tExit  = min(min(tMax.x, tMax.y), tMax.z);
  return vec2<f32>(tEnter, tExit);
}

fn interleavedGradientNoise(pixel : vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn henyeyGreenstein(cosTheta : f32, g : f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn shadeRaymarch(
  ro : vec3<f32>,
  rd : vec3<f32>,
  tStart : f32,
  tEnd : f32,
  jitter : f32,
) -> vec4<f32> {
  let steps        = clamp(i32(round(u.params0.y)), 16, 256);
  let opacityScale = max(u.params0.z, 0.01);
  let threshold    = clamp(u.params0.w, 0.0, 0.99);
  let sunL         = normalize(u.sunDir.xyz);
  let dt           = (tEnd - tStart) / f32(steps);

  var accumRgb = vec3<f32>(0.0);
  var accumA   = 0.0;
  var t        = tStart + dt * (0.5 + (jitter - 0.5) * u.sunDir.w);

  for (var i : i32 = 0; i < 256; i = i + 1) {
    if (i >= steps || accumA > 0.985) {
      break;
    }
    let p   = ro + rd * t;
    let val = sampleVolume(p);
    if (val >= threshold) {
      let tf    = sampleTF(val);
      let alpha = 1.0 - exp(-tf.a * opacityScale * dt * 5.5);
      if (alpha > 0.0005) {
        let g    = sampleGradient(p);
        let gLen = length(g);
        var lit  = tf.rgb;
        if (gLen > 1e-4) {
          let n    = -g / gLen;
          let diff = max(dot(n, sunL), 0.0);
          let rim  = 0.62 + 0.38 * diff;
          lit = tf.rgb * rim;
        }
        let weight = (1.0 - accumA) * alpha;
        accumRgb = accumRgb + weight * lit;
        accumA   = accumA + weight;
      }
    }
    t = t + dt;
  }
  return vec4<f32>(accumRgb, accumA);
}

fn shadeIsosurface(
  ro : vec3<f32>,
  rd : vec3<f32>,
  tStart : f32,
  tEnd : f32,
  jitter : f32,
) -> vec4<f32> {
  let steps        = clamp(i32(round(u.params0.y)), 16, 256);
  let opacityScale = clamp(u.params0.z, 0.05, 3.0);
  let iso          = clamp(u.params0.w, 0.01, 0.99);
  let sunL         = normalize(u.sunDir.xyz);
  let dt           = (tEnd - tStart) / f32(steps);

  var tPrev = tStart;
  var pPrev = ro + rd * tPrev;
  var vPrev = sampleVolume(pPrev);

  var hit   = false;
  var tHit  = tStart;
  var hitBoundary = false;

  if (vPrev >= iso) {
    hit = true;
    tHit = tStart;
    hitBoundary = true;
  } else {
    var t = tStart + dt * (0.5 + (jitter - 0.5) * u.sunDir.w);
    for (var i : i32 = 0; i < 256; i = i + 1) {
      if (i >= steps) {
        break;
      }
      let p = ro + rd * t;
      let v = sampleVolume(p);
      if (v >= iso) {
        var lo = tPrev;
        var hi = t;
        for (var b : i32 = 0; b < 4; b = b + 1) {
          let mid  = 0.5 * (lo + hi);
          let vMid = sampleVolume(ro + rd * mid);
          if (vMid >= iso) {
            hi = mid;
          } else {
            lo = mid;
          }
        }
        tHit = 0.5 * (lo + hi);
        hit = true;
        break;
      }
      tPrev = t;
      vPrev = v;
      t = t + dt;
    }
  }

  if (!hit) {
    return vec4<f32>(0.0);
  }

  let pHit = ro + rd * tHit;
  let g    = sampleGradient(pHit);
  let gLen = length(g);
  var n    = boxNormalAt(pHit);
  if (!hitBoundary && gLen > 1e-4) {
    n = -g / gLen;
  }
  if (dot(n, -rd) < 0.0) {
    n = -n;
  }

  let viewDir = -rd;
  let halfVec = normalize(sunL + viewDir);
  let ndl     = max(dot(n, sunL), 0.0);
  let spec    = pow(max(dot(n, halfVec), 0.0), 32.0) * 0.35;
  let hemi    = 0.28 + 0.14 * (0.5 * n.z + 0.5);

  let tf    = sampleTF(max(sampleVolume(pHit), iso));
  let color = tf.rgb * (hemi + 0.78 * ndl) + vec3<f32>(spec);
  let alpha = clamp(opacityScale, 0.2, 1.0);
  return vec4<f32>(color * alpha, alpha);
}

fn evalSliceHit(
  axis : i32,
  coord01 : f32,
  ro : vec3<f32>,
  rd : vec3<f32>,
  tStart : f32,
  tEnd : f32,
) -> vec2<f32> {
  // 返回 (valid: 0/1, t)
  let plane = clamp(coord01, 0.0, 1.0) - 0.5;
  var rO = ro.x;
  var rD = rd.x;
  if (axis == 1) {
    rO = ro.y;
    rD = rd.y;
  } else if (axis == 2) {
    rO = ro.z;
    rD = rd.z;
  }
  if (abs(rD) < 1e-6) {
    return vec2<f32>(0.0, 1e9);
  }
  let t = (plane - rO) / rD;
  if (t < tStart - 1e-4 || t > tEnd + 1e-4) {
    return vec2<f32>(0.0, 1e9);
  }
  let p = ro + rd * t;
  if (abs(p.x) > 0.5005 || abs(p.y) > 0.5005 || abs(p.z) > 0.5005) {
    return vec2<f32>(0.0, 1e9);
  }
  return vec2<f32>(1.0, t);
}

fn shadeSlice(
  ro : vec3<f32>,
  rd : vec3<f32>,
  tStart : f32,
  tEnd : f32,
) -> vec4<f32> {
  let mask         = i32(round(u.params1.w));
  let opacityScale = clamp(u.params0.z, 0.05, 3.0);
  let threshold    = clamp(u.params0.w, 0.0, 0.99);

  var ts   = array<f32, 3>(1e9, 1e9, 1e9);
  var axes = array<i32, 3>(-1, -1, -1);

  if ((mask & 1) != 0) {
    let h = evalSliceHit(0, u.params1.x, ro, rd, tStart, tEnd);
    if (h.x > 0.5) {
      ts[0] = h.y;
      axes[0] = 0;
    }
  }
  if ((mask & 2) != 0) {
    let h = evalSliceHit(1, u.params1.y, ro, rd, tStart, tEnd);
    if (h.x > 0.5) {
      ts[1] = h.y;
      axes[1] = 1;
    }
  }
  if ((mask & 4) != 0) {
    let h = evalSliceHit(2, u.params1.z, ro, rd, tStart, tEnd);
    if (h.x > 0.5) {
      ts[2] = h.y;
      axes[2] = 2;
    }
  }

  // 对最多 3 个交点做冒泡排序（按 t 由近到远）
  if (ts[0] > ts[1]) {
    let tmpT = ts[0]; ts[0] = ts[1]; ts[1] = tmpT;
    let tmpA = axes[0]; axes[0] = axes[1]; axes[1] = tmpA;
  }
  if (ts[1] > ts[2]) {
    let tmpT = ts[1]; ts[1] = ts[2]; ts[2] = tmpT;
    let tmpA = axes[1]; axes[1] = axes[2]; axes[2] = tmpA;
  }
  if (ts[0] > ts[1]) {
    let tmpT = ts[0]; ts[0] = ts[1]; ts[1] = tmpT;
    let tmpA = axes[0]; axes[0] = axes[1]; axes[1] = tmpA;
  }

  var accumRgb = vec3<f32>(0.0);
  var accumA   = 0.0;

  for (var i : i32 = 0; i < 3; i = i + 1) {
    if (axes[i] < 0 || accumA > 0.985) {
      continue;
    }
    let p   = ro + rd * ts[i];
    let val = sampleVolume(p);
    let tf  = sampleTF(val);

    // 切片边缘描边，增强空间层次感
    var e0 = abs(p.y);
    var e1 = abs(p.z);
    if (axes[i] == 1) {
      e0 = abs(p.x);
      e1 = abs(p.z);
    } else if (axes[i] == 2) {
      e0 = abs(p.x);
      e1 = abs(p.y);
    }
    let isBorder = max(e0, e1) > 0.488;

    var color = tf.rgb;
    var alpha = select(0.0, clamp(max(tf.a, 0.65) * opacityScale, 0.0, 0.94), val >= threshold);
    if (isBorder) {
      color = vec3<f32>(0.72, 0.88, 1.0);
      alpha = max(alpha, 0.65);
    }

    let weight = (1.0 - accumA) * alpha;
    accumRgb = accumRgb + weight * color;
    accumA   = accumA + weight;
  }
  return vec4<f32>(accumRgb, accumA);
}

fn shadeCloud(
  ro : vec3<f32>,
  rd : vec3<f32>,
  tStart : f32,
  tEnd : f32,
  jitter : f32,
) -> vec4<f32> {
  let steps        = clamp(i32(round(u.params0.y)), 16, 256);
  let densityScale = max(u.params0.z, 0.05) * 7.0;
  let threshold    = clamp(u.params0.w, 0.0, 0.95);
  let sunL         = normalize(u.sunDir.xyz);
  let dt           = (tEnd - tStart) / f32(steps);

  let cosTheta = dot(rd, sunL);
  let phase    = mix(
    henyeyGreenstein(cosTheta, 0.55),
    henyeyGreenstein(cosTheta, -0.25),
    0.25,
  );
  let phaseBoost = clamp(0.65 + phase * 3.2, 0.45, 2.2);

  let sunColor    = vec3<f32>(1.05, 0.98, 0.90);
  let skyTop      = vec3<f32>(0.72, 0.82, 0.95);
  let skyBottom   = vec3<f32>(0.36, 0.45, 0.58);

  var scattered     = vec3<f32>(0.0);
  var transmittance = 1.0;
  var t             = tStart + dt * (0.5 + (jitter - 0.5) * u.sunDir.w);

  for (var i : i32 = 0; i < 256; i = i + 1) {
    if (i >= steps || transmittance < 0.02) {
      break;
    }
    let p      = ro + rd * t;
    let rawVal = sampleVolume(p);
    let dens   = max(rawVal - threshold, 0.0) / max(1.0 - threshold, 0.05);

    if (dens > 0.004) {
      // 4 步短距光步进估算太阳透射光学厚度
      var tauSun = 0.0;
      let lightDt = 0.075;
      for (var s : i32 = 1; s <= 4; s = s + 1) {
        let lp = p + sunL * (f32(s) * lightDt);
        if (abs(lp.x) > 0.5 || abs(lp.y) > 0.5 || abs(lp.z) > 0.5) {
          break;
        }
        let lv = max(sampleVolume(lp) - threshold, 0.0) / max(1.0 - threshold, 0.05);
        tauSun = tauSun + lv * lightDt * densityScale;
      }

      // 双瓣 Beer-Lambert（主吸收 + 多重散射尾）与边缘银边效应
      let beer     = max(exp(-tauSun * 1.4), 0.28 * exp(-tauSun * 0.35));
      let powder   = 1.0 - 0.45 * exp(-dens * 3.5);
      let h01      = clamp(p.z + 0.5, 0.0, 1.0);
      let ambient  = mix(skyBottom, skyTop, h01) * (0.55 + 0.45 * h01);
      let tfTint   = sampleTF(rawVal).rgb;
      let albedo   = mix(vec3<f32>(0.96, 0.97, 1.0), tfTint, 0.35);

      let lightIn  = albedo * (sunColor * beer * powder * phaseBoost + ambient * 0.65);
      let sigma    = dens * densityScale;
      let stepT    = exp(-sigma * dt);
      let stepInt  = (1.0 - stepT);

      scattered     = scattered + transmittance * lightIn * stepInt;
      transmittance = transmittance * stepT;
    }
    t = t + dt;
  }

  let alpha = clamp(1.0 - transmittance, 0.0, 1.0);
  return vec4<f32>(scattered, alpha);
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  let ro = u.cameraLocalPos.xyz;
  let rd = normalize(in.localPos - ro);
  let hit = intersectUnitBox(ro, rd);
  let tStart = max(hit.x, 0.0);
  let tEnd   = hit.y;
  if (tStart >= tEnd) {
    discard;
  }

  let jitter = interleavedGradientNoise(in.clipPos.xy);
  let mode   = i32(round(u.params0.x));

  var result = vec4<f32>(0.0);
  if (mode == 0) {
    result = shadeRaymarch(ro, rd, tStart, tEnd, jitter);
  } else if (mode == 1) {
    result = shadeIsosurface(ro, rd, tStart, tEnd, jitter);
  } else if (mode == 2) {
    result = shadeSlice(ro, rd, tStart, tEnd);
  } else {
    result = shadeCloud(ro, rd, tStart, tEnd, jitter);
  }

  if (result.a <= 0.001) {
    discard;
  }
  return result;
}
`;

export default VOLUME_SHADER;
