// core.js — math, RNG, animation curves, WebGL2 helpers and shared textures.
// Hand-written; no libraries. Everything hangs off the global `Film`.
(function () {
'use strict';
const Film = (globalThis.Film = globalThis.Film || {});

/* ───────────────────────── math ───────────────────────── */
// vec3 = plain [x,y,z]; mat4 = column-major Float32Array(16); quat = [x,y,z,w]
const V = Film.V = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  mulv: (a, b) => [a[0] * b[0], a[1] * b[1], a[2] * b[2]],
  mad: (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: a => Math.hypot(a[0], a[1], a[2]),
  dist: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
  norm: a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
  neg: a => [-a[0], -a[1], -a[2]],
};
const Q = Film.Q = {
  id: () => [0, 0, 0, 1],
  axis: (ax, ang) => { const n = V.norm(ax), s = Math.sin(ang / 2); return [n[0] * s, n[1] * s, n[2] * s, Math.cos(ang / 2)]; },
  mul: (a, b) => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]],
  rot: (q, v) => { const u = [q[0], q[1], q[2]], t = V.mul(V.cross(u, v), 2); return V.add(V.add(v, V.mul(t, q[3])), V.cross(u, t)); },
  conj: q => [-q[0], -q[1], -q[2], q[3]],
  norm: q => { const l = Math.hypot(...q) || 1; return q.map(x => x / l); },
  slerp: (a, b, t) => { let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; if (d < 0) { b = b.map(x => -x); d = -d; }
    if (d > 0.9995) return Q.norm(a.map((x, i) => x + (b[i] - x) * t));
    const o = Math.acos(d), s = Math.sin(o), p = Math.sin((1 - t) * o) / s, r = Math.sin(t * o) / s; return a.map((x, i) => x * p + b[i] * r); },
  // orientation whose local +Z points along `fwd` and local +Y is as close as possible to `up`
  look: (fwd, up = [0, 1, 0], roll = 0) => {
    const z = V.norm(fwd); let x = V.cross(up, z); if (V.len(x) < 1e-5) x = V.cross([1, 0, 0], z); x = V.norm(x); const y = V.cross(z, x);
    const m00 = x[0], m01 = y[0], m02 = z[0], m10 = x[1], m11 = y[1], m12 = z[1], m20 = x[2], m21 = y[2], m22 = z[2], tr = m00 + m11 + m22; let q;
    if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4]; }
    else if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; q = [s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]; }
    else if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; q = [(m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s]; }
    else { const s = Math.sqrt(1 + m22 - m00 - m11) * 2; q = [(m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s]; }
    return roll ? Q.mul(q, Q.axis([0, 0, 1], roll)) : q;
  },
};
const M = Film.M = {
  id: () => { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },
  mul: (a, b, o = new Float32Array(16)) => { for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; },
  // rigid transform with uniform or per-axis scale
  trs: (p, q, s = 1) => { const [x, y, z, w] = q, sx = s.length ? s[0] : s, sy = s.length ? s[1] : s, sz = s.length ? s[2] : s; return new Float32Array([
    (1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0, p[0], p[1], p[2], 1]); },
  persp: (fovyDeg, aspect, n, f, jx = 0, jy = 0) => { const t = 1 / Math.tan(fovyDeg * Math.PI / 360), o = new Float32Array(16); o[0] = t / aspect; o[5] = t; o[8] = -jx; o[9] = -jy; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = 2 * f * n / (n - f); return o; },
  ortho: (l, r, b, t, n, f) => { const o = new Float32Array(16); o[0] = 2 / (r - l); o[5] = 2 / (t - b); o[10] = -2 / (f - n); o[12] = -(r + l) / (r - l); o[13] = -(t + b) / (t - b); o[14] = -(f + n) / (f - n); o[15] = 1; return o; },
  view: (pos, fwd, up) => { const z = V.norm(V.neg(fwd)); let x = V.cross(up, z); if (V.len(x) < 1e-6) x = [1, 0, 0]; x = V.norm(x); const y = V.cross(z, x); return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -V.dot(x, pos), -V.dot(y, pos), -V.dot(z, pos), 1]); },
  inv: a => { const o = new Float32Array(16), b = [], g = (i, j) => a[i * 4 + j];
    const s0 = g(0, 0) * g(1, 1) - g(1, 0) * g(0, 1), s1 = g(0, 0) * g(1, 2) - g(1, 0) * g(0, 2), s2 = g(0, 0) * g(1, 3) - g(1, 0) * g(0, 3), s3 = g(0, 1) * g(1, 2) - g(1, 1) * g(0, 2), s4 = g(0, 1) * g(1, 3) - g(1, 1) * g(0, 3), s5 = g(0, 2) * g(1, 3) - g(1, 2) * g(0, 3);
    const c5 = g(2, 2) * g(3, 3) - g(3, 2) * g(2, 3), c4 = g(2, 1) * g(3, 3) - g(3, 1) * g(2, 3), c3 = g(2, 1) * g(3, 2) - g(3, 1) * g(2, 2), c2 = g(2, 0) * g(3, 3) - g(3, 0) * g(2, 3), c1 = g(2, 0) * g(3, 2) - g(3, 0) * g(2, 2), c0 = g(2, 0) * g(3, 1) - g(3, 0) * g(2, 1);
    const d = 1 / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0);
    o[0] = (g(1, 1) * c5 - g(1, 2) * c4 + g(1, 3) * c3) * d; o[1] = (-g(0, 1) * c5 + g(0, 2) * c4 - g(0, 3) * c3) * d; o[2] = (g(3, 1) * s5 - g(3, 2) * s4 + g(3, 3) * s3) * d; o[3] = (-g(2, 1) * s5 + g(2, 2) * s4 - g(2, 3) * s3) * d;
    o[4] = (-g(1, 0) * c5 + g(1, 2) * c2 - g(1, 3) * c1) * d; o[5] = (g(0, 0) * c5 - g(0, 2) * c2 + g(0, 3) * c1) * d; o[6] = (-g(3, 0) * s5 + g(3, 2) * s2 - g(3, 3) * s1) * d; o[7] = (g(2, 0) * s5 - g(2, 2) * s2 + g(2, 3) * s1) * d;
    o[8] = (g(1, 0) * c4 - g(1, 1) * c2 + g(1, 3) * c0) * d; o[9] = (-g(0, 0) * c4 + g(0, 1) * c2 - g(0, 3) * c0) * d; o[10] = (g(3, 0) * s4 - g(3, 1) * s2 + g(3, 3) * s0) * d; o[11] = (-g(2, 0) * s4 + g(2, 1) * s2 - g(2, 3) * s0) * d;
    o[12] = (-g(1, 0) * c3 + g(1, 1) * c1 - g(1, 2) * c0) * d; o[13] = (g(0, 0) * c3 - g(0, 1) * c1 + g(0, 2) * c0) * d; o[14] = (-g(3, 0) * s3 + g(3, 1) * s1 - g(3, 2) * s0) * d; o[15] = (g(2, 0) * s3 - g(2, 1) * s1 + g(2, 2) * s0) * d; return o; },
  point: (m, p) => { const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15] || 1; return [(m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w, (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w, (m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]) / w]; },
};

/* ───────────────────── deterministic random / curves ───────────────────── */
Film.rng = seed => { let a = (seed * 2654435761) >>> 0 || 1; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
Film.hash = (n, k = 0) => { let h = Math.imul((n | 0) ^ 0x9E3779B9, 0x85EBCA6B) ^ Math.imul((k | 0) + 0x7F4A7C15, 0xC2B2AE35); h = Math.imul(h ^ (h >>> 13), 0x5BD1E995); h ^= h >>> 15; return (h >>> 0) / 4294967296; };
Film.randDir = r => { const z = r() * 2 - 1, a = r() * 6.2831853, s = Math.sqrt(1 - z * z); return [Math.cos(a) * s, Math.sin(a) * s, z]; };
const clamp = Film.clamp = (x, a = 0, b = 1) => x < a ? a : x > b ? b : x;
const mix = Film.mix = (a, b, t) => a + (b - a) * t;
const smooth = Film.smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
Film.smoother = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * t * (t * (t * 6 - 15) + 10); };
Film.easeOut = (x, p = 3) => 1 - Math.pow(1 - clamp(x), p);
Film.easeIn = (x, p = 3) => Math.pow(clamp(x), p);
// Smooth 1-D value noise, and a 3-axis version for handheld camera / shake
const n1 = Film.noise1 = (x, seed = 0) => { const i = Math.floor(x), f = x - i, u = f * f * f * (f * (f * 6 - 15) + 10); return mix(Film.hash(i, seed), Film.hash(i + 1, seed), u) * 2 - 1; };
Film.shake3 = (t, freq, seed = 0) => [0, 1, 2].map(k => 0.6 * n1(t * freq, seed + k * 17) + 0.28 * n1(t * freq * 2.3, seed + 5 + k * 17) + 0.12 * n1(t * freq * 5.1, seed + 9 + k * 17));
// Catmull-Rom (centripetal-ish, time-aware) through keys [[t, value], ...]; value is a number or array
Film.curve = keys => t => {
  const n = keys.length; if (t <= keys[0][0]) return keys[0][1]; if (t >= keys[n - 1][0]) return keys[n - 1][1];
  let i = 0; while (t > keys[i + 1][0]) i++;
  const [t1, p1] = keys[i], [t2, p2] = keys[i + 1], k0 = keys[i - 1], k3 = keys[i + 2], dt = t2 - t1, u = (t - t1) / dt, u2 = u * u, u3 = u2 * u;
  const h = (a, b, c, d) => { const m1 = k0 ? (c - a) / (t2 - k0[0]) * dt : (c - b), m2 = k3 ? (d - b) / (k3[0] - t1) * dt : (c - b); return (2 * u3 - 3 * u2 + 1) * b + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * c + (u3 - u2) * m2; };
  if (typeof p1 === 'number') return h(k0 ? k0[1] : p1, p1, p2, k3 ? k3[1] : p2);
  return p1.map((_, j) => h(k0 ? k0[1][j] : p1[j], p1[j], p2[j], k3 ? k3[1][j] : p2[j]));
};
// Piecewise linear keys
Film.keys = keys => t => { const n = keys.length; if (t <= keys[0][0]) return keys[0][1]; for (let i = 1; i < n; i++) if (t <= keys[i][0]) { const u = (t - keys[i - 1][0]) / (keys[i][0] - keys[i - 1][0]); const a = keys[i - 1][1], b = keys[i][1]; return typeof a === 'number' ? mix(a, b, u) : a.map((x, j) => mix(x, b[j], u)); } return keys[n - 1][1]; };

if (typeof document === 'undefined') return; // (node / worker: only the maths above)

/* ───────────────────────── WebGL2 ───────────────────────── */
let gl;
Film.initGL = canvas => {
  gl = Film.gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false, powerPreference: 'high-performance', preserveDrawingBuffer: true });
  if (!gl) throw new Error('This film needs WebGL 2, which this browser or graphics driver does not provide.');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('This film needs floating-point render targets (EXT_color_buffer_float).');
  gl.getExtension('OES_texture_float_linear'); gl.getExtension('EXT_float_blend');
  Film.aniso = gl.getExtension('EXT_texture_filter_anisotropic'); Film.pcomp = gl.getExtension('KHR_parallel_shader_compile');
  Film.emptyVAO = gl.createVertexArray(); return gl;
};

/* GLSL: register shared chunks with Film.glsl.<name>, pull in with  #include <name>  */
Film.glsl = {};
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp sampler3D; precision highp samplerCube; precision highp sampler2DArray; precision highp sampler2DShadow;
`;
const expand = (s, seen) => s.replace(/^[ \t]*#include\s*<(\w+)>.*$/gm, (_, n) => { if (seen.has(n)) return ''; seen.add(n); if (Film.glsl[n] === undefined) throw new Error('GLSL chunk not found: ' + n); return expand(Film.glsl[n], seen); });
const programs = [];
// Film.program(name, vs, fs, {DEFINE: value}) → program object. Compiles asynchronously; first use blocks until ready.
Film.program = (name, vs, fs, defines = {}, opts = {}) => {
  const def = Object.entries(defines).map(([k, v]) => `#define ${k} ${v}\n`).join('');
  const mk = (type, src) => { const s = gl.createShader(type); s._src = HEAD + def + expand(src, new Set()); gl.shaderSource(s, s._src); gl.compileShader(s); return s; };
  const v = mk(gl.VERTEX_SHADER, vs || Film.glsl.fsTri), f = mk(gl.FRAGMENT_SHADER, fs), p = gl.createProgram(); gl.attachShader(p, v); gl.attachShader(p, f);
  if (opts.attribs) Object.entries(opts.attribs).forEach(([k, i]) => gl.bindAttribLocation(p, i, k));
  gl.linkProgram(p);
  const P = { name, p, u: null, units: 0, t0: performance.now(),
    done() { return P.u || !Film.pcomp || gl.getProgramParameter(p, Film.pcomp.COMPLETION_STATUS_KHR); },
    finish() {
      if (P.u) return P;
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        const show = s => { const log = gl.getShaderInfoLog(s); if (!log || gl.getShaderParameter(s, gl.COMPILE_STATUS)) return ''; const L = s._src.split('\n'); return log + '\n' + [...log.matchAll(/ERROR: \d+:(\d+)/g)].slice(0, 6).map(m => { const i = +m[1] - 1; return L.slice(Math.max(0, i - 2), i + 3).map((x, j) => `${Math.max(0, i - 2) + j + 1}: ${x}`).join('\n'); }).join('\n---\n'); };
        throw new Error(`shader "${name}" failed\n${show(v)}${show(f)}\n${gl.getProgramInfoLog(p)}`);
      }
      P.u = {}; let unit = 0; const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i), key = a.name.replace(/\[0\]$/, ''); const e = { loc: gl.getUniformLocation(p, a.name), type: a.type, size: a.size, unit: -1 };
        if ([gl.SAMPLER_2D, gl.SAMPLER_3D, gl.SAMPLER_CUBE, gl.SAMPLER_2D_ARRAY, gl.SAMPLER_2D_SHADOW, gl.SAMPLER_CUBE_SHADOW, gl.INT_SAMPLER_2D, gl.UNSIGNED_INT_SAMPLER_2D].includes(a.type)) { e.unit = unit; unit += a.size; } P.u[key] = e; }
      gl.useProgram(p); for (const k in P.u) { const e = P.u[k]; if (e.unit >= 0) { if (e.size > 1) gl.uniform1iv(e.loc, Array.from({ length: e.size }, (_, i) => e.unit + i)); else gl.uniform1i(e.loc, e.unit); } }
      P.ms = performance.now() - P.t0; return P;
    },
    // P.use({uName: value, ...}, moreUniforms...) — unknown names are ignored, so passing the whole frame block is fine.
    use(...sets) { P.finish(); gl.useProgram(p); for (const s of sets) if (s) for (const k in s) { const e = P.u[k]; if (e && s[k] !== undefined && s[k] !== null) setU(e, s[k]); } return P; } };
  programs.push(P); return P;
};
function setU(e, v) {
  switch (e.type) {
    case gl.FLOAT: e.size > 1 || v.length ? gl.uniform1fv(e.loc, v) : gl.uniform1f(e.loc, v); break;
    case gl.FLOAT_VEC2: gl.uniform2fv(e.loc, v); break; case gl.FLOAT_VEC3: gl.uniform3fv(e.loc, v); break; case gl.FLOAT_VEC4: gl.uniform4fv(e.loc, v); break;
    case gl.INT: case gl.BOOL: e.size > 1 || v.length ? gl.uniform1iv(e.loc, v) : gl.uniform1i(e.loc, v); break;
    case gl.INT_VEC2: gl.uniform2iv(e.loc, v); break; case gl.INT_VEC3: gl.uniform3iv(e.loc, v); break; case gl.INT_VEC4: gl.uniform4iv(e.loc, v); break;
    case gl.UNSIGNED_INT: gl.uniform1ui(e.loc, v); break;
    case gl.FLOAT_MAT3: gl.uniformMatrix3fv(e.loc, false, v); break; case gl.FLOAT_MAT4: gl.uniformMatrix4fv(e.loc, false, v); break;
    default: { const arr = Array.isArray(v) ? v : [v]; arr.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + e.unit + i); gl.bindTexture(t.target, t.tex); }); }
  }
}
Film.programsReady = async onProgress => { for (;;) { const n = programs.filter(p => p.done()).length; onProgress && onProgress(n, programs.length); if (n === programs.length) break; await new Promise(r => setTimeout(r, 20)); } for (const p of programs) p.finish(); };
Film.programList = programs;

/* textures: {tex, target, w, h, d} */
const FMT = () => ({
  rgba8: [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE], srgba8: [gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE], rg8: [gl.RG8, gl.RG, gl.UNSIGNED_BYTE], r8: [gl.R8, gl.RED, gl.UNSIGNED_BYTE],
  rgba16f: [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT], rg16f: [gl.RG16F, gl.RG, gl.HALF_FLOAT], r16f: [gl.R16F, gl.RED, gl.HALF_FLOAT], r11g11b10f: [gl.R11F_G11F_B10F, gl.RGB, gl.HALF_FLOAT],
  rgba32f: [gl.RGBA32F, gl.RGBA, gl.FLOAT], rg32f: [gl.RG32F, gl.RG, gl.FLOAT], r32f: [gl.R32F, gl.RED, gl.FLOAT],
  depth32f: [gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT], depth24: [gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT], depth16: [gl.DEPTH_COMPONENT16, gl.DEPTH_COMPONENT, gl.UNSIGNED_SHORT] });
// Film.texture({w,h,d?,format,data?,filter:'linear'|'nearest'|'mip',wrap:'clamp'|'repeat',cube?,array?,compare?,aniso?})
Film.texture = o => {
  const [ifmt, fmt, type] = FMT()[o.format || 'rgba8'], tex = gl.createTexture(), target = o.cube ? gl.TEXTURE_CUBE_MAP : o.array ? gl.TEXTURE_2D_ARRAY : o.d ? gl.TEXTURE_3D : gl.TEXTURE_2D;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(target, tex); const mip = o.filter === 'mip', levels = mip ? Math.floor(Math.log2(Math.max(o.w, o.h, target === gl.TEXTURE_3D ? o.d : 1))) + 1 : 1;
  if (target === gl.TEXTURE_3D || o.array) gl.texStorage3D(target, levels, ifmt, o.w, o.h, o.d); else gl.texStorage2D(target, levels, ifmt, o.w, o.h);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  if (o.data) { if (target === gl.TEXTURE_3D || o.array) gl.texSubImage3D(target, 0, 0, 0, 0, o.w, o.h, o.d, fmt, type, o.data); else gl.texSubImage2D(target, 0, 0, 0, o.w, o.h, fmt, type, o.data); if (mip) gl.generateMipmap(target); }
  const near = o.filter === 'nearest'; gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, near ? gl.NEAREST : mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR); gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, near ? gl.NEAREST : gl.LINEAR);
  const wr = o.wrap === 'repeat' ? gl.REPEAT : gl.CLAMP_TO_EDGE; gl.texParameteri(target, gl.TEXTURE_WRAP_S, wr); gl.texParameteri(target, gl.TEXTURE_WRAP_T, wr); if (o.d) gl.texParameteri(target, gl.TEXTURE_WRAP_R, wr);
  if (o.compare) { gl.texParameteri(target, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE); gl.texParameteri(target, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL); }
  if (o.aniso && Film.aniso) gl.texParameterf(target, Film.aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(o.aniso, gl.getParameter(Film.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
  return { tex, target, w: o.w, h: o.h, d: o.d, levels, mips() { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(target, tex); gl.generateMipmap(target); }, free() { gl.deleteTexture(tex); } };
};
// Film.target({w,h,colors:['rgba16f',...],depth:'depth32f'|null,samples:0,filter}) → {fbo,w,h,color:[tex..],depth:tex|null,bind()}
Film.target = o => {
  const fbo = gl.createFramebuffer(), T = { fbo, w: o.w, h: o.h, color: [], depth: null, samples: o.samples || 0, _rb: [] }; gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  const cols = o.colors || ['rgba16f'];
  cols.forEach((f, i) => { if (T.samples) { const rb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, rb); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, T.samples, FMT()[f][0], o.w, o.h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.RENDERBUFFER, rb); T._rb.push(rb); }
    else { const t = Film.texture({ w: o.w, h: o.h, format: f, filter: o.filter || 'linear', wrap: o.wrap }); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t.tex, 0); T.color.push(t); } });
  if (o.depth) { if (T.samples) { const rb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, rb); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, T.samples, FMT()[o.depth][0], o.w, o.h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb); T._rb.push(rb); }
    else { T.depth = Film.texture({ w: o.w, h: o.h, format: o.depth, filter: o.compare ? 'linear' : 'nearest', compare: o.compare }); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, T.depth.tex, 0); } }
  gl.drawBuffers(cols.length ? cols.map((_, i) => gl.COLOR_ATTACHMENT0 + i) : [gl.NONE]); if (!cols.length) gl.readBuffer(gl.NONE);
  const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER); if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer incomplete 0x' + st.toString(16) + ' ' + JSON.stringify(o));
  T.bind = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, T.w, T.h); };
  T.free = () => { T.color.forEach(t => t.free()); T.depth && T.depth.free(); T._rb.forEach(r => gl.deleteRenderbuffer(r)); gl.deleteFramebuffer(fbo); };
  return T;
};
// Film.mesh({attribs:{0:{data:Float32Array,size:3},...}, index:Uint32Array, instanced:{5:{data,size,buffer?}}}) → {vao,count,draw(instances)}
Film.mesh = o => {
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const bufs = {}; let verts = 0;
  const put = (loc, a, div) => { const b = a.buffer || gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); if (a.data) gl.bufferData(gl.ARRAY_BUFFER, a.data, a.dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); gl.enableVertexAttribArray(loc);
    const T = a.data instanceof Uint8Array ? gl.UNSIGNED_BYTE : a.data instanceof Int8Array ? gl.BYTE : a.data instanceof Int16Array ? gl.SHORT : a.data instanceof Uint16Array ? gl.UNSIGNED_SHORT : gl.FLOAT;
    gl.vertexAttribPointer(loc, a.size, T, !!a.normalized, a.stride || 0, a.offset || 0); if (div) gl.vertexAttribDivisor(loc, a.divisor || 1); else if (a.data && !verts) verts = a.data.length / a.size; bufs[loc] = b; };
  for (const k in o.attribs || {}) put(+k, o.attribs[k], false); for (const k in o.instanced || {}) put(+k, o.instanced[k], true);
  if (o.index) { const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, o.index, gl.STATIC_DRAW); }
  gl.bindVertexArray(null); const count = o.index ? o.index.length : verts, itype = o.index instanceof Uint16Array ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT, isz = o.index instanceof Uint16Array ? 2 : 4;
  return { vao, count, bufs, draw(inst = 0, mode = gl.TRIANGLES, first = 0, n = count) { gl.bindVertexArray(vao); if (o.index) inst ? gl.drawElementsInstanced(mode, n, itype, first * isz, inst) : gl.drawElements(mode, n, itype, first * isz); else inst ? gl.drawArraysInstanced(mode, first, n, inst) : gl.drawArrays(mode, first, n); gl.bindVertexArray(null); } };
};
// Draw a full-screen triangle with the current program (vertex shader = Film.glsl.fsTri, gives `in vec2 vUv`).
Film.fsDraw = () => { gl.bindVertexArray(Film.emptyVAO); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.bindVertexArray(null); };
// gl state in one call: {depth:false|'read'|'write', blend:null|'add'|'premul', cull:null|'back'|'front', color:true}
Film.state = ({ depth = false, blend = null, cull = null, color = true, func } = {}) => {
  depth ? gl.enable(gl.DEPTH_TEST) : gl.disable(gl.DEPTH_TEST); gl.depthMask(depth === 'write'); gl.depthFunc(func || gl.LEQUAL);
  if (blend) { gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); blend === 'add' ? gl.blendFunc(gl.ONE, gl.ONE) : gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA); } else gl.disable(gl.BLEND);
  if (cull) { gl.enable(gl.CULL_FACE); gl.cullFace(cull === 'back' ? gl.BACK : gl.FRONT); } else gl.disable(gl.CULL_FACE); gl.colorMask(color, color, color, color); };

/* ───────────────────── shared GLSL ───────────────────── */
Film.glsl.fsTri = `out vec2 vUv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); vUv=p; gl_Position=vec4(p*2.-1.,0.,1.); }`;
// Frame uniforms: filled by Film.frameUniforms(F) — see renderer.js
Film.glsl.frame = `
uniform mat4 uView,uProj,uViewProj,uInvViewProj; uniform vec3 uCamPos,uCamRight,uCamUp,uCamFwd; uniform vec2 uTanHalf; uniform vec2 uRes; uniform vec2 uNearFar; uniform vec2 uJitter; // uJitter in NDC
uniform float uTime; uniform float uFrameSeed; uniform vec3 uSunDir,uSunCol; uniform vec3 uPlanetLightDir,uPlanetLightCol; // both directions point FROM the scene TOWARDS the light
uniform vec4 uLightPos[8]; uniform vec4 uLightCol[8]; // point lights: pos.xyz + radius(source size) ; rgb intensity (radiance*m^2) , a = 1 if used
// world-space ray direction for a uv in 0..1
vec3 rayDir(vec2 uv){ vec2 n=uv*2.-1.-uJitter; return normalize(uCamFwd+uCamRight*n.x*uTanHalf.x+uCamUp*n.y*uTanHalf.y); }
// window depth (0..1) → positive view-space distance along camera forward
float linDepth(float d){ float n=uNearFar.x,f=uNearFar.y; return 2.*n*f/(f+n-(d*2.-1.)*(f-n)); }`;
Film.glsl.math = `
#define PI 3.14159265359
#define saturate(x) clamp(x,0.,1.)
float sq(float x){return x*x;} float luma(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
mat2 rot2(float a){float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}
float remap(float x,float a,float b,float c,float d){return c+(clamp(x,min(a,b),max(a,b))-a)/(b-a)*(d-c);}
vec2 raySphere(vec3 o,vec3 d,float r){float b=dot(o,d),c=dot(o,o)-r*r,h=b*b-c; if(h<0.)return vec2(1e9,-1e9); h=sqrt(h); return vec2(-b-h,-b+h);} // (near,far), miss: near>far`;
Film.glsl.hash = `
uint uhash(uint x){x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;return x;}
float hash11(float p){return float(uhash(floatBitsToUint(p)))/4294967295.;}
float hash12(vec2 p){uvec2 q=uvec2(ivec2(floor(p)));return float(uhash(q.x^uhash(q.y+0x9e3779b9U)))/4294967295.;}
vec2 hash22(vec2 p){uvec2 q=uvec2(ivec2(floor(p)));uint h=uhash(q.x^uhash(q.y+0x9e3779b9U));return vec2(h,uhash(h+1U))/4294967295.;}
float hash13(vec3 p){uvec3 q=uvec3(ivec3(floor(p)));return float(uhash(q.x^uhash(q.y^uhash(q.z+0x9e3779b9U))))/4294967295.;}
vec3 hash33(vec3 p){uvec3 q=uvec3(ivec3(floor(p)));uint h=uhash(q.x^uhash(q.y^uhash(q.z+0x9e3779b9U)));uint h2=uhash(h+1U);return vec3(h,h2,uhash(h2+1U))/4294967295.;}
float ign(vec2 px){return fract(52.9829189*fract(dot(px,vec2(.06711056,.00583715))));} // interleaved gradient noise, for dithering ray starts`;
Film.glsl.noise = `
#include <hash>
float vnoise(vec3 p){vec3 i=floor(p),f=p-i;f=f*f*f*(f*(f*6.-15.)+10.);
 return mix(mix(mix(hash13(i),hash13(i+vec3(1,0,0)),f.x),mix(hash13(i+vec3(0,1,0)),hash13(i+vec3(1,1,0)),f.x),f.y),mix(mix(hash13(i+vec3(0,0,1)),hash13(i+vec3(1,0,1)),f.x),mix(hash13(i+vec3(0,1,1)),hash13(i+vec3(1,1,1)),f.x),f.y),f.z);}
float gnoise(vec3 p){vec3 i=floor(p),f=p-i,u=f*f*f*(f*(f*6.-15.)+10.);
#define G_(o) dot(hash33(i+o)*2.-1.,f-o)
 return mix(mix(mix(G_(vec3(0,0,0)),G_(vec3(1,0,0)),u.x),mix(G_(vec3(0,1,0)),G_(vec3(1,1,0)),u.x),u.y),mix(mix(G_(vec3(0,0,1)),G_(vec3(1,0,1)),u.x),mix(G_(vec3(0,1,1)),G_(vec3(1,1,1)),u.x),u.y),u.z);} // ~-0.7..0.7
float fbm(vec3 p,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*gnoise(p);p=p*2.03+vec3(17.1,3.7,9.2);a*=.5;}return s;}
float ridged(vec3 p,int oct){float a=.5,s=0.,w=1.;for(int i=0;i<oct;i++){float n=1.-abs(gnoise(p))*1.6;n*=n;s+=a*n*w;w=clamp(n*1.4,0.,1.);p=p*2.07+vec3(11.3,7.9,3.1);a*=.5;}return s;}
vec2 worley(vec3 p){vec3 i=floor(p),f=p-i;float d1=9.,d2=9.;for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec3 g=vec3(x,y,z),r=g+hash33(i+g)-f;float d=dot(r,r);if(d<d1){d2=d1;d1=d;}else if(d<d2)d2=d;}return sqrt(vec2(d1,d2));}`;
// Planck-ish blackbody colour (linear, normalised to luminance≈1) and GGX lighting
Film.glsl.light = `
vec3 blackbody(float T){T=clamp(T,800.,40000.)/100.;vec3 c;c.r=T<=66.?1.:1.2929362*pow(T-60.,-.1332047592);c.g=T<=66.?.39008158*log(T)-.63184144:1.1298909*pow(T-60.,-.0755148492);c.b=T>=66.?1.:(T<=19.?0.:.54320679*log(T-10.)-1.19625408);c=pow(clamp(c,0.,4.),vec3(2.2));return c/max(dot(c,vec3(.2126,.7152,.0722)),.02);}
// returns BRDF*NdotL for a directional light; f0 specular colour, r perceptual roughness
vec3 ggx(vec3 n,vec3 v,vec3 l,vec3 alb,vec3 f0,float r){float nl=dot(n,l);if(nl<=0.)return vec3(0);vec3 h=normalize(v+l);float nv=max(dot(n,v),1e-3),nh=max(dot(n,h),0.),vh=max(dot(v,h),0.),a=max(r*r,.002),a2=a*a;
 float d=nh*nh*(a2-1.)+1.,D=a2/(3.14159265*d*d),k=(r+1.)*(r+1.)*.125,G=1./((nl*(1.-k)+k)*(nv*(1.-k)+k)*4.);vec3 F=f0+(1.-f0)*pow(1.-vh,5.);return ((1.-F)*alb/3.14159265+D*G*F)*nl;}`;

/* ───────────────────── shared baked textures ───────────────────── */
Film.tex = {};
Film.bakeShared = () => {
  // 128³ tileable noise. r: Perlin–Worley (billowy), g: Worley fbm (cells), b: Perlin fbm (soft), a: high-frequency Worley fbm (detail). All 0..1. Sample with textureLod in loops.
  const N = 128, t = Film.texture({ w: N, h: N, d: N, format: 'rgba8', filter: 'mip', wrap: 'repeat' });
  const P = Film.program('bake-noise3D', null, `#include <hash>
  in vec2 vUv; out vec4 o; uniform float uZ;
  vec3 h3(vec3 p,float n){return hash33(mod(p,n));}
  float pn(vec3 p,float n){vec3 i=floor(p),f=p-i,u=f*f*f*(f*(f*6.-15.)+10.);
  #define H_(q) dot(h3(i+q,n)*2.-1.,f-q)
   return mix(mix(mix(H_(vec3(0,0,0)),H_(vec3(1,0,0)),u.x),mix(H_(vec3(0,1,0)),H_(vec3(1,1,0)),u.x),u.y),mix(mix(H_(vec3(0,0,1)),H_(vec3(1,0,1)),u.x),mix(H_(vec3(0,1,1)),H_(vec3(1,1,1)),u.x),u.y),u.z);}
  float wn(vec3 p,float n){vec3 i=floor(p),f=p-i;float d=9.;for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec3 g=vec3(x,y,z),r=g+h3(i+g,n)-f;d=min(d,dot(r,r));}return 1.-clamp(sqrt(d),0.,1.);}
  void main(){vec3 p=vec3(vUv,uZ);float perl=0.,a=.5;for(float f=4.;f<70.;f*=2.){perl+=a*pn(p*f,f);a*=.5;}perl=clamp(perl*1.1+.5,0.,1.);
   float w1=wn(p*4.,4.),w2=wn(p*8.,8.),w3=wn(p*16.,16.),w4=wn(p*32.,32.);float wf=w1*.55+w2*.28+w3*.17,wh=w2*.5+w3*.3+w4*.2;
   float pw=clamp((perl-(wf-1.))/(1.-(wf-1.)),0.,1.);pw=clamp((pw-.35)/.6,0.,1.);o=vec4(pw,wf,perl,wh);}`);
  const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, N, N); Film.state();
  for (let z = 0; z < N; z++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, t.tex, 0, z); P.use({ uZ: (z + .5) / N }); Film.fsDraw(); }
  gl.deleteFramebuffer(fb); gl.bindFramebuffer(gl.FRAMEBUFFER, null); t.mips(); Film.tex.noise3D = t;
  Film.tex.white = Film.texture({ w: 1, h: 1, data: new Uint8Array([255, 255, 255, 255]) }); Film.tex.black = Film.texture({ w: 1, h: 1, data: new Uint8Array([0, 0, 0, 255]) });
};
})();
