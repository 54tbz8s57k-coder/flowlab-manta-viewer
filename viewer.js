// FlowLab realtime CFD viewer: raw WebGPU, no dependencies.
// Plays back a FlowLab export (export_flow.py): animated body mesh, raymarched |vorticity| / Q volume,
// GPU-advected particles in the time-varying velocity field, and a scrub bar.
const DATA = new URLSearchParams(location.search).get('data') || 'data/manta';   // web pack; ?data=data/glow_n48 for the full local export
const $ = (id) => document.getElementById(id);

// ---------- small mat4 helpers (column-major, WebGPU clip z in [0,1]) ----------
const m4 = {
  persp(fovy, asp, n, f) { const t = 1 / Math.tan(fovy / 2); return new Float32Array([t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, f / (n - f), -1, 0, 0, n * f / (n - f), 0]); },
  lookAt(e, c, up) {
    const z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]);
  },
  mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; },
  inv(m) {
    const o = new Float32Array(16), [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11,
      b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30,
      b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
    o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * d; o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * d;
    o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * d; o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * d;
    o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * d; o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * d;
    o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * d; o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * d;
    o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * d; o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * d;
    o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * d; o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * d;
    o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * d; o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * d;
    o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * d; o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * d;
    return o;
  },
};
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; }

// ---------- WGSL ----------
const COMMON = /* wgsl */`
struct U {
  vp: mat4x4f, ivp: mat4x4f,
  cam: vec4f,      // xyz, time
  boxMin: vec4f,   // volume box min, w = frame lerp
  boxMax: vec4f,   // volume box max, w = ray step
  velMax: vec4f,   // velocity box max, w = vel scale
  p0: vec4f,       // threshold, opacity, field mode, particle dt
  p1: vec4f,       // viewport w, h, point size px, frame seed
  vmin: vec4f,     // body quantisation min, w = U ref
  vext: vec4f,     // body quantisation extent, w = particle count
  seedMin: vec4f, seedMax: vec4f,
  bg0: vec4f, bg1: vec4f, bg2: vec4f,          // colour theme: background top / mid / deep
  r0: vec4f, r1: vec4f, r2: vec4f, r3: vec4f,  // volume ramp stops, low -> high
  foam: vec4f, sky0: vec4f, sky1: vec4f,       // foam colour; body sky light low / high (sky1.w = sun strength)
};
@group(0) @binding(0) var<uniform> u: U;
fn ramp(t: f32) -> vec3f {   // 4-stop theme ramp
  let x = clamp(t, 0.0, 1.0) * 3.0;
  if (x < 1.0) { return mix(u.r0.rgb, u.r1.rgb, x); }
  if (x < 2.0) { return mix(u.r1.rgb, u.r2.rgb, x - 1.0); }
  return mix(u.r2.rgb, u.r3.rgb, x - 2.0);
}
fn rayDir(fc: vec2f) -> vec3f {
  let ndc = vec2f(fc.x / u.p1.x * 2.0 - 1.0, 1.0 - fc.y / u.p1.y * 2.0);
  let pn = u.ivp * vec4f(ndc, 0.0, 1.0); let pf = u.ivp * vec4f(ndc, 1.0, 1.0);
  return normalize(pf.xyz / pf.w - pn.xyz / pn.w);
}
`;

const BG = COMMON + /* wgsl */`
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0; return vec4f(p, 1.0, 1.0);
}
@fragment fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let d = rayDir(fc.xy);
  let top = u.bg0.rgb; let mid = u.bg1.rgb; let deep = u.bg2.rgb;
  let h = d.z;
  var c = select(mix(mid, deep, clamp(-h * 1.6, 0.0, 1.0)), mix(mid, top, clamp(h * 1.4, 0.0, 1.0)), h > 0.0);
  return vec4f(c, 1.0);
}
`;

const MESH = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> va: array<u32>;
@group(0) @binding(2) var<storage, read> vb: array<u32>;
fn q(buf: u32, k: u32) -> f32 {
  var w: u32; if (buf == 0u) { w = va[k >> 1u]; } else { w = vb[k >> 1u]; }
  return f32((w >> ((k & 1u) * 16u)) & 0xffffu) / 65535.0;
}
fn vpos(buf: u32, i: u32) -> vec3f { return u.vmin.xyz + vec3f(q(buf, 3u*i), q(buf, 3u*i+1u), q(buf, 3u*i+2u)) * u.vext.xyz; }
@group(0) @binding(3) var<storage, read> na: array<f32>;
@group(0) @binding(4) var<storage, read> nb: array<f32>;
struct O { @builtin(position) p: vec4f, @location(0) w: vec3f, @location(1) n: vec3f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> O {
  let w = mix(vpos(0u, i), vpos(1u, i), u.boxMin.w);
  let n = mix(vec3f(na[3u*i], na[3u*i+1u], na[3u*i+2u]), vec3f(nb[3u*i], nb[3u*i+1u], nb[3u*i+2u]), u.boxMin.w);
  var o: O; o.p = u.vp * vec4f(w, 1.0); o.w = w; o.n = n; return o;
}
@fragment fn fs(o: O, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  var n = normalize(o.n);   // smooth per-vertex normals (flat dpdx/dpdy normals showed the mesh's edge loops as rings)
  let v = normalize(u.cam.xyz - o.w);
  if (dot(n, v) < 0.0) { n = -n; }
  let sun = normalize(vec3f(0.3, -0.4, 0.86));
  let dorsal = smoothstep(-0.3, 0.4, n.z);
  let albedo = mix(vec3f(0.86, 0.88, 0.86), vec3f(0.13, 0.16, 0.19), dorsal);   // manta: dark back, pale belly
  let diff = max(dot(n, sun), 0.0);
  let sky = mix(u.sky0.rgb, u.sky1.rgb, n.z * 0.5 + 0.5);
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.25;
  let c = albedo * (sky * 0.9 + vec3f(1.0, 0.96, 0.88) * diff * 0.9 * u.sky1.w) + rim * u.foam.rgb * 0.8;
  return vec4f(c, 1.0);
}
`;

const FOAM = /* wgsl */`
fn hash(x: u32) -> u32 { var v = x * 747796405u + 2891336453u; v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u; return (v >> 22u) ^ v; }
fn lifeOf(i: u32) -> f32 { return 2.0 + 3.0 * f32(hash(i * 2654435761u) & 0xffffu) / 65535.0; }   // particle-time seconds
`;

const ORIG = COMMON + /* wgsl */`
struct OB { vmin: vec4f, vext: vec4f };
@group(0) @binding(1) var<storage, read> va: array<u32>;
@group(0) @binding(2) var<storage, read> vb: array<u32>;
@group(0) @binding(3) var<storage, read> na: array<f32>;
@group(0) @binding(4) var<storage, read> nb: array<f32>;
@group(0) @binding(5) var<storage, read> uvs: array<vec2f>;
@group(0) @binding(6) var<uniform> ob: OB;
@group(0) @binding(7) var colT: texture_2d<f32>;
@group(0) @binding(8) var nrmT: texture_2d<f32>;
@group(0) @binding(9) var tsmp: sampler;
fn q(buf: u32, k: u32) -> f32 {
  var w: u32; if (buf == 0u) { w = va[k >> 1u]; } else { w = vb[k >> 1u]; }
  return f32((w >> ((k & 1u) * 16u)) & 0xffffu) / 65535.0;
}
fn vpos(buf: u32, i: u32) -> vec3f { return ob.vmin.xyz + vec3f(q(buf, 3u*i), q(buf, 3u*i+1u), q(buf, 3u*i+2u)) * ob.vext.xyz; }
struct O { @builtin(position) p: vec4f, @location(0) w: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> O {
  let w = mix(vpos(0u, i), vpos(1u, i), u.boxMin.w);
  let n = mix(vec3f(na[3u*i], na[3u*i+1u], na[3u*i+2u]), vec3f(nb[3u*i], nb[3u*i+1u], nb[3u*i+2u]), u.boxMin.w);
  var o: O; o.p = u.vp * vec4f(w, 1.0); o.w = w; o.n = n; o.uv = uvs[i]; return o;
}
@fragment fn fs(o: O) -> @location(0) vec4f {
  let albedo = textureSample(colT, tsmp, o.uv).rgb;
  let tn = textureSample(nrmT, tsmp, o.uv).xyz * 2.0 - 1.0;
  let dp1 = dpdx(o.w); let dp2 = dpdy(o.w); let duv1 = dpdx(o.uv); let duv2 = dpdy(o.uv);
  let v = normalize(u.cam.xyz - o.w);
  var N = normalize(o.n);
  if (dot(N, v) < 0.0) { N = -N; }
  // cotangent frame from screen derivatives (no tangent data needed)
  let p2 = cross(dp2, N); let p1 = cross(N, dp1);
  let T = p2 * duv1.x + p1 * duv2.x; let B = p2 * duv1.y + p1 * duv2.y;
  let s = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
  var n = normalize(T * s * tn.x - B * s * tn.y + N * tn.z);
  if (dot(n, v) < 0.0) { n = N; }
  let sun = normalize(vec3f(0.3, -0.4, 0.86));
  let diff = max(dot(n, sun), 0.0);
  let sky = mix(u.sky0.rgb, u.sky1.rgb, n.z * 0.5 + 0.5);
  let h = normalize(sun + v);
  let spec = pow(max(dot(n, h), 0.0), 48.0) * 0.18;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.22;
  let c = albedo * (sky * 0.95 + vec3f(1.0, 0.96, 0.88) * diff * 0.95 * u.sky1.w) + spec * u.sky1.w + rim * u.foam.rgb * 0.8;
  return vec4f(c, 1.0);
}
`;

const PSIM = COMMON + FOAM + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> P: array<vec4f>;
@group(0) @binding(2) var velA: texture_3d<f32>;
@group(0) @binding(3) var velB: texture_3d<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var<storage, read> va: array<u32>;
@group(0) @binding(6) var<storage, read> vb: array<u32>;
fn q(buf: u32, k: u32) -> f32 {
  var w: u32; if (buf == 0u) { w = va[k >> 1u]; } else { w = vb[k >> 1u]; }
  return f32((w >> ((k & 1u) * 16u)) & 0xffffu) / 65535.0;
}
fn vpos(buf: u32, i: u32) -> vec3f { return u.vmin.xyz + vec3f(q(buf, 3u*i), q(buf, 3u*i+1u), q(buf, 3u*i+2u)) * u.vext.xyz; }
fn rnd(s: ptr<function, u32>) -> f32 { *s = hash(*s); return f32(*s) / 4294967295.0; }
fn vel(p: vec3f) -> vec4f {
  let tc = (p - u.boxMin.xyz) / (u.velMax.xyz - u.boxMin.xyz);
  let a = textureSampleLevel(velA, smp, tc, 0.0); let b = textureSampleLevel(velB, smp, tc, 0.0);
  let m = mix(a, b, u.boxMin.w); return vec4f(m.xyz * u.velMax.w, m.w);
}
@compute @workgroup_size(256) fn cs(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(u.vext.w)) { return; }
  var p = P[i];
  let dt = u.p0.w;
  let k1 = vel(p.xyz); let k2 = vel(p.xyz + k1.xyz * dt * 0.5);
  p = vec4f(p.xyz + k2.xyz * dt, p.w + abs(dt));
  let lo = u.boxMin.xyz; let hi = u.velMax.xyz;
  let out = any(p.xyz < lo) || any(p.xyz > hi);
  var s = hash(i ^ bitcast<u32>(u.p1.w));
  let life = lifeOf(i);
  if (out || k2.w > 0.5 || p.w > life || P[i].w < 0.0) {
    // Foam is born on the moving body surface, preferring the parts that move fastest (wing tips,
    // trailing edge): pick up to 4 random vertices, accept with probability ~ local surface speed.
    let nv = u32(u.seedMin.w);
    var np = vec3f(0.0); var best = -1.0;
    for (var k = 0u; k < 4u; k++) {
      let vi = hash(s + k * 7919u) % nv; s = hash(s + k);
      let pa = vpos(0u, vi); let pb = vpos(1u, vi);
      let spd = length(pb - pa) / max(u.seedMax.w, 1e-6);
      let score = spd * rnd(&s);
      if (score > best) { best = score; np = mix(pa, pb, u.boxMin.w); }
    }
    np += (vec3f(rnd(&s), rnd(&s), rnd(&s)) - 0.5) * 0.08;   // just off the skin; ones landing inside are re-spawned
    p = vec4f(np, 0.0);
  }
  P[i] = p;
}
`;

const PDRAW = COMMON + FOAM + /* wgsl */`
@group(0) @binding(1) var<storage, read> P: array<vec4f>;
@group(0) @binding(2) var volA: texture_3d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var velA: texture_3d<f32>;
struct O { @builtin(position) p: vec4f, @location(0) c: vec2f, @location(1) a: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O {
  let q = P[ii];
  var corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1));
  let c = corners[vi];
  let t = q.w / lifeOf(ii);                       // 0 at birth -> 1 at death
  // visible only where the water is being stirred (|vorticity|), fading in and out like bubbles
  let tc = (q.xyz - u.boxMin.xyz) / (u.boxMax.xyz - u.boxMin.xyz);
  let stir = smoothstep(0.10, 0.40, textureSampleLevel(volA, smp, tc, 0.0).x);
  // hidden on and next to the body (solid fraction of the quarter-res cells, ~0.1 L reach), so foam only
  // shows once the flow has carried it off into the water
  let tv = (q.xyz - u.boxMin.xyz) / (u.velMax.xyz - u.boxMin.xyz);
  let nearBody = textureSampleLevel(velA, smp, tv, 0.0).w;
  let a = stir * smoothstep(0.18, 0.38, t) * (1.0 - smoothstep(0.6, 1.0, t)) * (1.0 - smoothstep(0.0, 0.03, nearBody));
  let size = u.p1.z * (0.8 + 1.6 * t);             // bubbles grow a little as they drift back
  var cp = u.vp * vec4f(q.xyz, 1.0);
  cp = vec4f(cp.xy + c * size / u.p1.xy * cp.w, cp.zw);
  var o: O; o.p = cp; o.c = c; o.a = a;
  if (a < 0.01) { o.p = vec4f(0.0, 0.0, -2.0, 1.0); }
  return o;
}
@fragment fn fs(o: O) -> @location(0) vec4f {
  let r2 = dot(o.c, o.c);
  if (r2 > 1.0) { discard; }
  let rim = smoothstep(0.35, 1.0, r2) * (1.0 - smoothstep(0.85, 1.0, r2));   // bright bubble rim, soft core
  let a = o.a * (0.25 + 0.75 * rim) * 0.55;
  return vec4f(u.foam.rgb * a, a);
}
`;

const VOL = COMMON + /* wgsl */`
@group(0) @binding(1) var volA: texture_3d<f32>;
@group(0) @binding(2) var volB: texture_3d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var depth: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0; return vec4f(p, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let mode = i32(u.p0.z);
  let ro = u.cam.xyz; let rd = rayDir(fc.xy);
  let inv = 1.0 / rd;
  let t0 = (u.boxMin.xyz - ro) * inv; let t1 = (u.boxMax.xyz - ro) * inv;
  let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
  var tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  let d = textureLoad(depth, vec2i(fc.xy), 0);
  if (d < 1.0) {
    let ndc = vec2f(fc.x / u.p1.x * 2.0 - 1.0, 1.0 - fc.y / u.p1.y * 2.0);
    let ps = u.ivp * vec4f(ndc, d, 1.0);
    tf = min(tf, dot(ps.xyz / ps.w - ro, rd));
  }
  if (tf <= tn) { discard; }
  let step = u.boxMax.w;
  let jit = fract(sin(dot(fc.xy, vec2f(12.9898, 78.233))) * 43758.5453);
  var t = tn + step * jit;
  var acc = vec4f(0.0);
  let ext = u.boxMax.xyz - u.boxMin.xyz;
  let thr = u.p0.x; let opa = u.p0.y;
  loop {
    if (t >= tf || acc.a > 0.985) { break; }
    let tc = (ro + rd * t - u.boxMin.xyz) / ext;
    let s = mix(textureSampleLevel(volA, smp, tc, 0.0), textureSampleLevel(volB, smp, tc, 0.0), u.boxMin.w);
    let v = select(s.x, s.y, mode == 1);
    // faint vorticity stays nearly clear; only the strong cores build up opacity
    let strength = clamp((v - thr) / (1.0 - thr), 0.0, 1.0);
    let a = smoothstep(thr, thr + 0.12, v) * opa * mix(0.12, 1.0, strength * strength);
    if (a > 0.001) {
      let alpha = 1.0 - pow(1.0 - min(a, 0.99), step / 0.02);   // opacity defined per 0.02 L
      let c = ramp(clamp((v - thr) / (1.0 - thr), 0.0, 1.0));
      acc += vec4f(c * alpha, alpha) * (1.0 - acc.a);
    }
    t += step;
  }
  // x-ray in front of the body: the flow in front of the manta never hides more than ~35% of it
  if (d < 1.0) { acc *= min(1.0, 0.35 / max(acc.a, 1e-4)); }
  return acc;
}
`;

// ---------- app ----------
async function fetchBin(url, onProg) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status);
  const n = +r.headers.get('content-length') || 0, rd = r.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onProg && onProg(got, n); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out.buffer;
}

async function fetchGz(url, expect) {   // gzip chunk -> ArrayBuffer (DecompressionStream: Chrome 80+, Safari 16.4+)
  for (let tries = 0; ; tries++) {   // a flaky phone connection gets three chances before we give up on a chunk
    try {
      const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status);
      const out = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
      if (expect && out.byteLength !== expect) throw new Error(`${url}: ${out.byteLength} bytes, expected ${expect}`);
      return out;
    } catch (e) { if (tries >= 2) throw e; await new Promise((ok) => setTimeout(ok, 800 * (tries + 1))); }
  }
}

const MOBILE = matchMedia('(pointer: coarse)').matches || Math.min(innerWidth, innerHeight) < 600;

async function main() {
  if (!navigator.gpu) { noGPU(); return; }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) { noGPU(); return; }
  const hasTS = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: hasTS ? ['timestamp-query'] : [] });
  device.lost.then((info) => {
    if (info.reason === 'destroyed') return;
    const l = document.createElement('div'); l.id = 'load'; l.className = 'nogpu';
    l.textContent = 'The graphics card was reset by the browser. Tap to reload.';
    l.style.cursor = 'pointer'; l.onclick = () => location.reload(); document.body.appendChild(l);
  });
  const man = await (await fetch(DATA + '/manifest.json', { cache: 'no-cache' })).json();
  const V = man.build ? `?v=${man.build}` : '';   // versioned data URLs: a cached old chunk never mixes with a new manifest
  $('credit').textContent = man.credit;
  const prog = {}; const showProg = () => { $('load').textContent = 'loading ' + Object.entries(prog).map(([k, v]) => `${k} ${v}`).join('  '); };
  const pr = (k) => (g, n) => { prog[k] = n ? Math.round(100 * g / n) + '%' : (g / 1e6).toFixed(0) + ' MB'; showProg(); };
  const T = man.frames, [vx, vy, vz] = man.vol_dims, [ux, uy, uz] = man.vel_dims;
  const volBytes = vx * vy * vz * 2, velBytes = ux * uy * uz * 4, vtxBytes = man.n_verts * 6;
  let volBuf, velBuf, vertBuf, faceBuf, avail = T;
  const OBM = man.orig_body;   // original textured model, posed to the CFD body (display only)
  const obBytes = OBM ? OBM.n_verts * 6 : 0;
  let obBuf, obFaceBuf, obUVBuf, obImgs, streamErr = false;   // avail: frames ready to play
  if (!man.chunks) {   // local full-resolution export: one file per stream
    [volBuf, velBuf, vertBuf, faceBuf] = await Promise.all(['vol', 'vel', 'verts', 'faces'].map((k) => fetchBin(`${DATA}/${k}.bin`, pr(k))));
    $('load').remove();
  } else {             // web pack: gzip chunks streamed in order; playback starts after the first one
    faceBuf = await fetchGz(`${DATA}/faces.bin.gz${V}`, man.n_faces * 12);
    volBuf = new ArrayBuffer(T * volBytes); velBuf = new ArrayBuffer(T * velBytes); vertBuf = new ArrayBuffer(T * vtxBytes);
    if (OBM) {
      [obFaceBuf, obUVBuf] = await Promise.all([fetchGz(`${DATA}/body_faces.bin.gz${V}`, OBM.n_faces * 12), fetchGz(`${DATA}/body_uv.bin.gz${V}`, OBM.n_verts * 8)]);
      obBuf = new ArrayBuffer(T * obBytes);
      obImgs = Promise.all(['body_color.jpg', 'body_normal.jpg'].map((f) => fetch(`${DATA}/${f}${V}`).then((r) => { if (!r.ok) throw new Error(f + ' ' + r.status); return r.blob(); }).then((b) => createImageBitmap(b))));
      obImgs.catch(() => {});   // handled where the material is built; the plain body is used instead
    }
    avail = 0;
    const loadChunk = async (ci, f0, n) => {
      const [a, b, c, e0] = await Promise.all([['vol', n * volBytes], ['vel', n * velBytes], ['verts', n * vtxBytes], ...(OBM ? [['body', n * obBytes]] : [])]
        .map(([k, sz]) => fetchGz(`${DATA}/${k}.${ci}.bin.gz${V}`, sz)));
      new Uint8Array(volBuf, f0 * volBytes, n * volBytes).set(new Uint8Array(a));
      new Uint8Array(velBuf, f0 * velBytes, n * velBytes).set(new Uint8Array(b));
      const d = new Uint16Array(c), out = new Uint16Array(vertBuf, f0 * vtxBytes, n * vtxBytes / 2), m = vtxBytes / 2;
      out.set(d.subarray(0, m));
      for (let i = m; i < d.length; i++) out[i] = (out[i - m] + d[i]) & 0xffff;   // undo uint16 deltas
      if (OBM) {
        const e = new Uint16Array(e0), o2 = new Uint16Array(obBuf, f0 * obBytes, n * obBytes / 2), m2 = obBytes / 2;
        o2.set(e.subarray(0, m2));
        for (let i = m2; i < e.length; i++) o2[i] = (o2[i - m2] + e[i]) & 0xffff;
      }
    };
    let f0 = 0; const starts = man.chunks.map((n) => { const s0 = f0; f0 += n; return s0; });
    await loadChunk(0, 0, man.chunks[0]); avail = man.chunks[0];
    $('load').remove();
    (async () => { for (let ci = 1; ci < man.chunks.length; ci++) { await loadChunk(ci, starts[ci], man.chunks[ci]); avail = starts[ci] + man.chunks[ci]; } })()
      .catch((e) => { console.error(e); streamErr = true; });   // keep playing what arrived; say so quietly in the bar
  }

  const canvas = $('c'), ctx = canvas.getContext('webgpu'), fmt = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: fmt, alphaMode: 'opaque' });

  const tex3 = (w, h, d, f) => device.createTexture({ size: [w, h, d], dimension: '3d', format: f, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const volT = [tex3(vx, vy, vz, 'rg8unorm'), tex3(vx, vy, vz, 'rg8unorm')];
  const velT = [tex3(ux, uy, uz, 'rgba8snorm'), tex3(ux, uy, uz, 'rgba8snorm')];
  const vtxB = [0, 1].map(() => device.createBuffer({ size: Math.ceil(vtxBytes / 4) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  const nrmB = [0, 1].map(() => device.createBuffer({ size: man.n_verts * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  function makeNormals(nv, facesBuf, buf, bytes, mn, ex) {
    const faces32 = new Uint32Array(facesBuf), pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3);
    return (k) => normalsOf(k, faces32, pos, nrm, new Uint16Array(buf(), k * bytes, nv * 3), mn, ex);
  }
  function normalsOf(k, faces32, pos, nrm, q, mn, ex) {   // area-weighted vertex normals of frame k
    for (let i = 0; i < q.length; i++) pos[i] = mn[i % 3] + (q[i] / 65535) * ex[i % 3];
    nrm.fill(0);
    for (let t = 0; t < faces32.length; t += 3) {
      const a = 3 * faces32[t], b = 3 * faces32[t + 1], c = 3 * faces32[t + 2];
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
      const vx_ = pos[c] - pos[a], vy_ = pos[c + 1] - pos[a + 1], vz_ = pos[c + 2] - pos[a + 2];
      const nx = uy * vz_ - uz * vy_, ny = uz * vx_ - ux * vz_, nz = ux * vy_ - uy * vx_;
      nrm[a] += nx; nrm[a + 1] += ny; nrm[a + 2] += nz; nrm[b] += nx; nrm[b + 1] += ny; nrm[b + 2] += nz; nrm[c] += nx; nrm[c + 1] += ny; nrm[c + 2] += nz;
    }
    return nrm;
  }
  const normals = makeNormals(man.n_verts, faceBuf, () => vertBuf, vtxBytes, man.vert_min, man.vert_ext);
  let obN, obVtx, obNrm, obIdx, obBG = null;
  if (OBM) {
    obN = makeNormals(OBM.n_verts, obFaceBuf, () => obBuf, obBytes, OBM.vert_min, OBM.vert_ext);
    obVtx = [0, 1].map(() => device.createBuffer({ size: Math.ceil(obBytes / 4) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    obNrm = [0, 1].map(() => device.createBuffer({ size: OBM.n_verts * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    obIdx = device.createBuffer({ size: obFaceBuf.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(obIdx, 0, obFaceBuf);
  }
  const idxB = device.createBuffer({ size: faceBuf.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(idxB, 0, faceBuf);
  const MAXP = MOBILE ? 1 << 18 : 1 << 20;
  if (MOBILE) for (const o of [...$('np').options]) if (+o.value > MAXP) o.remove();
  const partB = device.createBuffer({ size: MAXP * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(partB, 0, new Float32Array(MAXP * 4).fill(-1));   // w<0 forces a respawn
  const uniB = device.createBuffer({ size: 448, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const smp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });

  let loaded = [-1, -1];   // frame index held by slot 0 / slot 1
  const wb = (dst, src) => {   // writeBuffer needs a multiple of 4 bytes; pad odd-sized frames
    if (src.byteLength % 4 === 0) { device.queue.writeBuffer(dst, 0, src); return; }
    const t = new Uint8Array(Math.ceil(src.byteLength / 4) * 4); t.set(src); device.queue.writeBuffer(dst, 0, t);
  };
  function upload(slot, k) {
    if (!(Number.isInteger(k) && k >= 0 && k < avail)) throw new Error('frame ' + k + ' not loaded');
    device.queue.writeTexture({ texture: volT[slot] }, new Uint8Array(volBuf, k * volBytes, volBytes), { bytesPerRow: vx * 2, rowsPerImage: vy }, [vx, vy, vz]);
    device.queue.writeTexture({ texture: velT[slot] }, new Uint8Array(velBuf, k * velBytes, velBytes), { bytesPerRow: ux * 4, rowsPerImage: uy }, [ux, uy, uz]);
    wb(vtxB[slot], new Uint8Array(vertBuf, k * vtxBytes, vtxBytes));
    if (OBM) {
      wb(obVtx[slot], new Uint8Array(obBuf, k * obBytes, obBytes));
      device.queue.writeBuffer(obNrm[slot], 0, obN(k));
    }
    if (!obBG) device.queue.writeBuffer(nrmB[slot], 0, normals(k));   // plain body only while it is the one drawn
    loaded[slot] = k;
  }
  // Show frames k0 -> k1. A slot that already holds one of them is kept (stepping k -> k+1 uploads one frame,
  // not two); returns true when the slots hold them in swapped order, so the shaders blend with 1 - f.
  function ensure(k0, k1) {
    if (loaded[0] === k0 && loaded[1] === k1) return false;
    if (loaded[0] === k1 && loaded[1] === k0) return true;
    if (loaded[1] === k0) { upload(0, k1); return true; }
    if (loaded[0] === k1) { upload(1, k0); return true; }
    if (loaded[0] !== k0) upload(0, k0);
    if (loaded[1] !== k1) upload(1, k1);
    return false;
  }

  const mod = (code) => device.createShaderModule({ code });
  let depthT, depthView;
  const mkPipe = (code, opt) => device.createRenderPipeline({
    layout: 'auto', vertex: { module: mod(code), entryPoint: 'vs' },
    fragment: { module: mod(code), entryPoint: 'fs', targets: [{ format: fmt, ...(opt.blend ? { blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } } : {}) }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: opt.depth ? { format: 'depth32float', depthWriteEnabled: opt.depth === 'write', depthCompare: opt.depth === 'always' ? 'always' : 'less' } : undefined,
  });
  const bgP = mkPipe(BG, { depth: 'always' });
  const meshP = mkPipe(MESH, { depth: 'write' });
  const pdrawP = mkPipe(PDRAW, { depth: 'test', blend: true });
  const volP = mkPipe(VOL, { blend: true });
  const simP = device.createComputePipeline({ layout: 'auto', compute: { module: mod(PSIM), entryPoint: 'cs' } });
  const bg = (p, entries) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map((r, i) => ({ binding: i, resource: r })) });
  const uRes = { buffer: uniB };
  const bgBG = bg(bgP, [uRes]);
  if (OBM) (async () => {
    const origP = mkPipe(ORIG, { depth: 'write' });
    const ubOB = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ubOB, 0, new Float32Array([...OBM.vert_min, 0, ...OBM.vert_ext, 0]));
    const uvB = device.createBuffer({ size: obUVBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uvB, 0, obUVBuf);
    const texFrom = async (img) => {   // 2-D texture with a full mip chain (resized bitmaps per level)
      const all = Math.floor(Math.log2(Math.max(img.width, img.height))) + 1, maps = [img];
      for (let l = 1; l < all; l++) {
        const w = Math.max(1, img.width >> l), h = Math.max(1, img.height >> l);
        let b = null;
        try { b = await createImageBitmap(img, { resizeWidth: w, resizeHeight: h, resizeQuality: 'high' }); } catch (e) { /* no resize support */ }
        if (!b || b.width !== w || b.height !== h) { b && b.close(); break; }   // fall back to fewer mip levels
        maps.push(b);
      }
      const t = device.createTexture({ size: [img.width, img.height], format: 'rgba8unorm', mipLevelCount: maps.length,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
      maps.forEach((b, l) => { device.queue.copyExternalImageToTexture({ source: b }, { texture: t, mipLevel: l }, [b.width, b.height]); b.close(); });
      return t;
    };
    const [colI, nrmI] = await obImgs;
    const [colT, nrmT] = [await texFrom(colI), await texFrom(nrmI)];
    const tsmp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8, addressModeU: 'repeat', addressModeV: 'repeat' });
    obBG = { pipe: origP, group: bg(origP, [uRes, { buffer: obVtx[0] }, { buffer: obVtx[1] }, { buffer: obNrm[0] }, { buffer: obNrm[1] }, { buffer: uvB }, { buffer: ubOB }, colT.createView(), nrmT.createView(), tsmp]) };
  })().catch((e) => console.warn('textured body unavailable, showing the simulated body', e));
  const meshBG = bg(meshP, [uRes, { buffer: vtxB[0] }, { buffer: vtxB[1] }, { buffer: nrmB[0] }, { buffer: nrmB[1] }]);
  const simBG = bg(simP, [uRes, { buffer: partB }, velT[0].createView(), velT[1].createView(), smp, { buffer: vtxB[0] }, { buffer: vtxB[1] }]);
  const pdrawBG = bg(pdrawP, [uRes, { buffer: partB }, volT[0].createView(), smp, velT[0].createView()]);
  let volBG;

  let dpr = 1;
  function resize() {
    const lim = device.limits.maxTextureDimension2D;
    dpr = Math.min(devicePixelRatio, MOBILE ? 1.25 : 2);
    const w = Math.min(lim, Math.floor(canvas.clientWidth * dpr)), h = Math.min(lim, Math.floor(canvas.clientHeight * dpr));
    if (!w || !h) return false;
    if (canvas.width === w && canvas.height === h && depthT) return true;
    canvas.width = w; canvas.height = h;
    depthT && depthT.destroy();
    depthT = device.createTexture({ size: [w, h], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    depthView = depthT.createView();
    volBG = bg(volP, [uRes, volT[0].createView(), volT[1].createView(), smp, depthView]);
    return true;
  }

  // GPU timing via timestamp queries (read back every ~20 frames)
  let qs, qRes, qRead, qBusy = false, gpuMs = NaN, tsTick = 0;
  if (hasTS) {
    qs = device.createQuerySet({ type: 'timestamp', count: 2 });
    qRes = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    qRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  // camera (orbit about the body; z up)
  const bc = [0, 0.04, 0.22];
  const cam = { yaw: -2.2, pitch: 0.45, dist: 2.6 * Math.max(1, 1.25 * innerHeight / innerWidth), target: [bc[0] + 0.15, bc[1], bc[2] - 0.08] };   // front 3/4 view
  window.__cam = cam;   // for tuning views from the console
  // Opening move: start behind the manta looking down on it, then glide round to the resting front 3/4 view,
  // so people see at once that the scene turns. Any touch, drag or scroll hands control over immediately.
  const REST = { yaw: cam.yaw, pitch: cam.pitch, dist: cam.dist };
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let intro = calm ? null : { t0: -1, dur: 6000, from: { yaw: 0.25, pitch: 0.85, dist: REST.dist * 1.15 } };
  if (intro) Object.assign(cam, intro.from);
  const endIntro = () => { if (!intro) return; intro = null; window.dispatchEvent(new Event('intro-done')); };
  canvas.addEventListener('pointerdown', endIntro); canvas.addEventListener('wheel', endIntro, { passive: true });
  if (!intro) setTimeout(() => window.dispatchEvent(new Event('intro-done')), 0);
  const ease = (x) => 0.5 - 0.5 * Math.cos(Math.PI * x);   // sine in-out: unhurried start and landing, peak speed only 1.6x the mean
  function stepIntro(now) {
    if (!intro) return;
    if (intro.t0 < 0) { intro.t0 = now; window.dispatchEvent(new Event('intro-start')); }
    const x = Math.min(1, (now - intro.t0) / intro.dur), e = ease(x), f = intro.from;
    cam.yaw = f.yaw + (REST.yaw - f.yaw) * e; cam.pitch = f.pitch + (REST.pitch - f.pitch) * e; cam.dist = f.dist + (REST.dist - f.dist) * e;
    if (x >= 1) endIntro();
  }
  let drag = null;
  const touches = new Map(); let pinch = 0;
  canvas.addEventListener('pointerdown', (e) => {
    touches.set(e.pointerId, [e.clientX, e.clientY]); canvas.setPointerCapture(e.pointerId);
    drag = touches.size === 1 ? { x: e.clientX, y: e.clientY, b: e.button } : null; pinch = 0;
  });
  const up = (e) => {
    touches.delete(e.pointerId); pinch = 0;
    const rest = [...touches.values()];   // one finger left after a pinch keeps orbiting from where it is
    drag = rest.length === 1 ? { x: rest[0][0], y: rest[0][1], b: 0 } : null;
  };
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up); canvas.addEventListener('lostpointercapture', up);
  canvas.addEventListener('pointermove', (e) => {   // two fingers: pinch to zoom
    if (!touches.has(e.pointerId)) return; touches.set(e.pointerId, [e.clientX, e.clientY]);
    if (touches.size !== 2) return;
    const [a, b] = [...touches.values()], dd = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (pinch) cam.dist = Math.max(0.4, Math.min(12, cam.dist * pinch / dd)); pinch = dd;
  });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    if (drag.b === 0) { cam.yaw -= dx * 0.006; cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch + dy * 0.006)); }
    else { const s = cam.dist * 0.0015, r = [Math.sin(cam.yaw), -Math.cos(cam.yaw), 0]; cam.target[0] -= r[0] * dx * s; cam.target[1] -= r[1] * dx * s; cam.target[2] += dy * s; }
  });
  canvas.addEventListener('wheel', (e) => { cam.dist = Math.max(0.4, Math.min(12, cam.dist * Math.exp(e.deltaY * 0.001))); e.preventDefault(); }, { passive: false });

  // UI state
  let playing = true, ft = 0, last = -1, seed = 1;
  const scrub = $('scrub'); scrub.max = T - 1;
  const playIcon = () => { $('play').textContent = playing ? '❚❚' : '▶'; $('play').setAttribute('aria-label', playing ? 'Pause' : 'Play'); };
  $('play').onclick = () => { playing = !playing; playIcon(); }; playIcon();
  scrub.oninput = () => { ft = +scrub.value; };
  window.addEventListener('keydown', (e) => { if (e.code === 'Space') { $('play').click(); e.preventDefault(); } });
  const dtHist = [];
  const ud = new Float32Array(112);
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
  // colour themes from the Gemini art-direction notes (research/drafts/viewer-look-gemini.md)
  const THEMES = {
    pelagic: { bg: ['#071A2B', '#040F1C', '#02070D'], ramp: ['#0B3D59', '#00A8C6', '#6CF7E8', '#F4FFFC'], foam: '#B8FFF8', sky: ['#0A1C2A', '#3E6C84'], sun: 0.6 },
    shallows: { bg: ['#56C2D6', '#12678A', '#052A44'], ramp: ['#0E7C86', '#3AD1C5', '#C4F5EB', '#FFFFFF'], foam: '#F2FDFF', sky: ['#0D2C3E', '#73ADC7'], sun: 0.95 },
    telemetry: { bg: ['#141923', '#0F131B', '#0A0D13'], ramp: ['#1E1848', '#9E2A6B', '#F27D3B', '#FFF3B0'], foam: '#E6EEF8', sky: ['#1A1F2A', '#6A7486'], sun: 0.8 },
  };
  const themeSel = $('theme');
  const qTheme = new URLSearchParams(location.search).get('theme');
  if (qTheme && THEMES[qTheme]) themeSel.value = qTheme;
  function applyTheme() {
    const t = THEMES[themeSel.value] || THEMES.pelagic, v = [];
    for (const c of [...t.bg, ...t.ramp, t.foam]) v.push(...hex(c), 0);
    v.push(...hex(t.sky[0]), 0, ...hex(t.sky[1]), t.sun);
    ud.set(v, 72);
    document.documentElement.style.setProperty('--bg', t.bg[1]);
  }
  themeSel.onchange = applyTheme; applyTheme();
  // palette picker (bottom-left): three swatches showing each theme's water and glow
  const NAMES = { pelagic: 'Bioluminescent night', shallows: 'Sunlit shallows', telemetry: 'Telemetry' };
  const pal = $('pal'), palbtn = $('palbtn'), sws = $('swatches');
  const setOpen = (o) => { pal.classList.toggle('open', o); palbtn.setAttribute('aria-expanded', o); };
  const swBtns = Object.entries(THEMES).map(([k, t]) => {
    const b = document.createElement('button'); b.className = 'sw'; b.setAttribute('role', 'radio');
    const i = document.createElement('i'); i.style.background = `linear-gradient(135deg, ${t.bg[1]} 0 45%, ${t.ramp[1]} 45% 75%, ${t.ramp[3]} 75%)`;
    b.append(i, document.createTextNode(NAMES[k]));
    b.onclick = () => { themeSel.value = k; applyTheme(); markSw(); setOpen(false); };
    sws.appendChild(b); return [k, b];
  });
  const markSw = () => { for (const [k, b] of swBtns) b.setAttribute('aria-checked', themeSel.value === k); };
  markSw();
  palbtn.onclick = (e) => { e.stopPropagation(); setOpen(!pal.classList.contains('open')); };
  document.addEventListener('pointerdown', (e) => { if (!pal.contains(e.target)) setOpen(false); });
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });

  function frame(now) {
    if (!resize()) { requestAnimationFrame(frame); return; }
    const raw = last < 0 ? 16.7 : Math.max(0, now - last); last = now;   // first frame: no load time in the stats
    stepIntro(now);
    const dtReal = Math.min(raw / 1000, 0.1);
    dtHist.push(raw); if (dtHist.length > 120) dtHist.shift();
    const rate = +$('rate').value / (man.source_every || 1);   // rate is in source frames per second
    const last_ = Math.max(0, avail - 1); scrub.max = T - 1;   // the bar always shows the whole clip
    if (playing) {
      ft += dtReal * rate;
      if (avail < T) ft = Math.min(ft, last_);   // still downloading: wait at the newest frame, don't loop early
      else if (ft >= T - 1) ft = ft % (T - 1);
      scrub.value = ft;
    } else ft = Math.min(ft, last_);
    const k0 = Math.min(Math.floor(ft), last_), k1 = Math.min(k0 + 1, last_), f = Math.min(1, ft - k0);
    const swap = ensure(k0, k1);
    const simDtPerFrame = T > 1 ? (man.times[T - 1] - man.times[0]) / (T - 1) : 0;
    const pdt = playing ? dtReal * rate * simDtPerFrame * +$('pspd').value : 0;
    const np = +$('np').value;

    const asp = canvas.width / canvas.height;
    const eye = [cam.target[0] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw), cam.target[1] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw), cam.target[2] + cam.dist * Math.sin(cam.pitch)];
    const vp = m4.mul(m4.persp(0.8, asp, 0.02, 50), m4.lookAt(eye, cam.target, [0, 0, 1]));
    ud.set(vp, 0); ud.set(m4.inv(vp), 16);
    ud.set([...eye, man.times[0] + ft * simDtPerFrame], 32);
    ud.set([...man.box_min, swap ? 1 - f : f], 36);
    ud.set([...man.vol_box_max, (MOBILE ? 0.8 : 0.5) * 2 * man.dx], 40);
    ud.set([...man.vel_box_max, man.vel_scale], 44);
    const mode = +$('field').value;
    ud.set([+$('thr').value, +$('opa').value, mode, pdt], 48);
    ud.set([canvas.width, canvas.height, 1.1 * dpr, (seed = (seed * 1664525 + 1013904223) >>> 0)], 52);
    ud.set([...man.vert_min, man.U], 56);
    ud.set([...man.vert_ext, np], 60);
    ud.set([bc[0] - 0.9, bc[1] - 0.8, bc[2] - 0.45, man.n_verts], 64);
    ud.set([bc[0] - 0.6, bc[1] + 0.8, bc[2] + 0.45, simDtPerFrame], 68);
    device.queue.writeBuffer(uniB, 0, ud);

    const enc = device.createCommandEncoder();
    if (np > 0) {
      const cp = enc.beginComputePass(hasTS ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0 } } : {});
      cp.setPipeline(simP); cp.setBindGroup(0, simBG); cp.dispatchWorkgroups(Math.ceil(np / 256)); cp.end();
    }
    const view = ctx.getCurrentTexture().createView();
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
      depthStencilAttachment: { view: depthView, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
      ...(hasTS && np === 0 ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0 } } : {}),
    });
    rp.setPipeline(bgP); rp.setBindGroup(0, bgBG); rp.draw(3);
    if ($('body').checked && obBG) { rp.setPipeline(obBG.pipe); rp.setBindGroup(0, obBG.group); rp.setIndexBuffer(obIdx, 'uint32'); rp.drawIndexed(OBM.n_faces * 3); }
    else if ($('body').checked) { rp.setPipeline(meshP); rp.setBindGroup(0, meshBG); rp.setIndexBuffer(idxB, 'uint32'); rp.drawIndexed(man.n_faces * 3); }
    if (np > 0) { rp.setPipeline(pdrawP); rp.setBindGroup(0, pdrawBG); rp.draw(6, np); }
    rp.end();
    const vpass = enc.beginRenderPass({
      colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }],
      ...(hasTS ? { timestampWrites: { querySet: qs, endOfPassWriteIndex: 1 } } : {}),
    });
    if (mode !== 2 && +$('opa').value > 0) { vpass.setPipeline(volP); vpass.setBindGroup(0, volBG); vpass.draw(3); }
    vpass.end();
    const readNow = hasTS && !qBusy && (++tsTick % 20 === 0);
    if (readNow) { enc.resolveQuerySet(qs, 0, 2, qRes, 0); enc.copyBufferToBuffer(qRes, 0, qRead, 0, 16); }
    device.queue.submit([enc.finish()]);
    if (window.__grab) { const g = window.__grab; window.__grab = null; g(canvas.toDataURL('image/jpeg', 0.9)); }   // poster capture hook
    if (readNow) {
      qBusy = true;
      qRead.mapAsync(GPUMapMode.READ).then(() => { const t = new BigUint64Array(qRead.getMappedRange()); gpuMs = Number(t[1] - t[0]) / 1e6; qRead.unmap(); })
        .catch(() => {}).finally(() => { qBusy = false; });
    }

    const sorted = [...dtHist].sort((a, b) => a - b), med = sorted[sorted.length >> 1], p95 = sorted[Math.floor(sorted.length * 0.95)];
    const st = { fps: 1000 / med, frameMsMedian: med, frameMsP95: p95, gpuMs, w: canvas.width, h: canvas.height, particles: np, frame: ft };
    window.__stats = st;
    $('stats').textContent = `${st.fps.toFixed(0)} fps  frame ${med.toFixed(1)} ms (p95 ${p95.toFixed(1)})\nGPU ${isNaN(gpuMs) ? 'n/a' : gpuMs.toFixed(2) + ' ms'}  ${canvas.width}×${canvas.height}`;
    $('tlabel').textContent = `${(ft * simDtPerFrame).toFixed(2)} / ${((T - 1) * simDtPerFrame).toFixed(2)} s` + (avail < T ? (streamErr ? '  · some data failed to load' : `  · loading ${Math.round(100 * avail / T)}%`) : '');
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
function noGPU() {
  $('load').innerHTML = '';
  const p = document.createElement('div'); p.className = 'nogpu';
  p.textContent = 'This viewer needs WebGPU: desktop Chrome or Edge, Android Chrome, or Safari on iOS/macOS 26 or newer.';
  $('load').appendChild(p);
}
// Start calm: the settings panel begins closed everywhere; the quick bar holds the few common choices.
document.body.classList.add('compact');
if (MOBILE) $('np').value = '65536';
const syncHud = () => { const open = !document.body.classList.contains('compact'); $('hudbtn').textContent = open ? '✕' : '⚙'; $('hudbtn').setAttribute('aria-label', open ? 'Close settings' : 'Settings'); };
$('hudbtn').onclick = () => { document.body.classList.toggle('compact'); syncHud(); };
syncHud();
main().catch((e) => { const l = $('load') || document.body.appendChild(document.createElement('div')); l.id = 'load'; l.textContent = 'error: ' + e.message; console.error(e); });

// ---------- quick bar ----------
// Calm-by-default design: a good view needs no choices (sensible defaults); the bar fades in only after the
// scene is moving; at most two small groups (Hick's law); the particle count appears only while particles are
// on (progressive disclosure); every tap is instant and undoable; a one-time hint fades by itself.
(() => {
  const field = $('field'), np = $('np'), vort = $('qVort'), qq = $('qQ'), part = $('qPart'), counts = $('counts');
  const fmt = (n) => (n >= 1048576 ? `${n / 1048576}M` : `${Math.round(n / 1024)}k`);
  const opts = [...np.options].map((o) => +o.value).filter((n) => n > 0 && !(MOBILE && n > 262144));
  let lastCount = +np.value || opts[0];
  const countBtns = opts.map((n) => {
    const b = document.createElement('button');
    b.className = 'chip small'; b.textContent = fmt(n); b.title = `${n.toLocaleString()} particles`;
    b.onclick = () => { np.value = String(n); lastCount = n; sync(); };
    counts.appendChild(b); return [n, b];
  });
  function sync() {
    const f = +field.value, n = +np.value;
    vort.setAttribute('aria-pressed', f === 0); qq.setAttribute('aria-pressed', f === 1);
    part.setAttribute('aria-pressed', n > 0); counts.classList.toggle('open', n > 0);
    for (const [c, b] of countBtns) b.setAttribute('aria-pressed', c === n);
  }
  vort.onclick = () => { field.value = field.value === '0' ? '2' : '0'; sync(); };
  qq.onclick = () => { field.value = field.value === '1' ? '2' : '1'; sync(); };
  part.onclick = () => { if (+np.value > 0) { lastCount = +np.value; np.value = '0'; } else np.value = String(lastCount); sync(); };
  field.addEventListener('change', sync); np.addEventListener('change', sync);
  sync();
  // the hint (finger drag icon) shows only while the camera glides; the quick bar appears once it has landed
  const hint = $('hint');
  window.addEventListener('intro-start', () => hint.classList.add('shown'));
  window.addEventListener('intro-done', () => {
    hint.classList.remove('shown');
    setTimeout(() => $('quick').classList.add('shown'), 400);
  });
})();
