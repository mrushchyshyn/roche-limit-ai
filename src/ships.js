// ships.js — procedurally modelled, physically shaded warships.
//   1. Kit      a small hard-surface modelling kit (chamfered blocks, armour slabs, recursive plating, greebles, lathes, pipes, trusses)
//   2. Designs  one builder function per ship type; each returns geometry + spec (engines, turrets, hit points, lamps…)
//   3. Shaders  baked tileable plating textures, volumetric ambient occlusion, the hull material
//   4. Runtime  LOD, instancing, shadow cascades, turret aiming, damage, draw calls
(function () {
'use strict';
const Film = globalThis.Film, { V, Q } = Film; let gl;
const S = Film.ships = { spec: {} };

// material ids (index into the per-type palette, see PALETTE)
const PAINT = 0, PAINT2 = 1, MACH = 2, STEEL = 3, WIN = 4, GLASS = 5, ENG = 6, LAMP = 7, HANG = 8, RAD = 9, STRIPE = 10, COND = 11, HEAT = 12, INNER = 13, EMIT = 14, BLACK = 15;
// Level of detail: every primitive carries a size class. The index buffer is sorted by class, so any LOD is simply a prefix of it.
const LOD = [64, 32, 16, 8, 4, 2, 1, .5, .25, .12, .06, .03, .015, 0];
const TAU = Math.PI * 2;

/* ═════════════════════════════ 1. modelling kit ═════════════════════════════ */
class Kit {
  constructor(seed, minSize = 0) {
    this.minSize = minSize; this.skip = false;
    this.r = Film.rng(seed); this.nv = 0; this.ni = 0; this.cap = 1 << 16; this.icap = 1 << 18;
    this.f = new Float32Array(this.cap * 5); this.b = new Int8Array(this.cap * 8); this.ix = new Uint32Array(this.icap);
    this.runs = [[0, 0]]; this.cls = 0; this.m = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]; this.flip = false;
    this.mat = PAINT; this.bone = 0; this.seed = 0; this.vr = 0; this.uo = 0; this.vo = 0;
    this.engines = []; this.turrets = []; this.lamps = []; this.glows = []; this.t = [0, 0, 0]; this.bt = [0, 0, 0];
  }
  rnd(a = 1, b) { return b === undefined ? this.r() * a : a + (b - a) * this.r(); }
  pick(list) { let s = 0; for (const e of list) s += e[1]; let x = this.r() * s; for (const e of list) if ((x -= e[1]) <= 0) return e[0]; return list[0][0]; }
  // begin a new part: characteristic size (for LOD) and optionally material; also re-rolls the per-part colour variation and texture offset
  part(size, mat) {
    this.skip = size < this.minSize;
    let c = 0; while (c < LOD.length - 1 && size < LOD[c]) c++; if (c !== this.cls) { this.cls = c; this.runs.push([c, this.ni]); }
    if (mat !== undefined) this.mat = mat; this.seed = (this.r() * 127) | 0; this.uo = this.r() * 97; this.vo = this.r() * 97; return this;
  }
  /* transforms: frames nest, `fn` builds in the child frame */
  frame(o, X, Y, Z, fn) {
    const m = this.m, f = this.flip, r = (x, y, z) => [m[0] * x + m[3] * y + m[6] * z, m[1] * x + m[4] * y + m[7] * z, m[2] * x + m[5] * y + m[8] * z], a = r(...X), b = r(...Y), c = r(...Z), p = r(...o);
    this.m = [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], p[0] + m[9], p[1] + m[10], p[2] + m[11]];
    if (V.dot(V.cross(X, Y), Z) < 0) this.flip = !f; fn(); this.m = m; this.flip = f; return this;
  }
  move(x, y, z, fn) { return this.frame([x, y, z], [1, 0, 0], [0, 1, 0], [0, 0, 1], fn); }
  rotX(a, fn) { const c = Math.cos(a), s = Math.sin(a); return this.frame([0, 0, 0], [1, 0, 0], [0, c, s], [0, -s, c], fn); }
  rotY(a, fn) { const c = Math.cos(a), s = Math.sin(a); return this.frame([0, 0, 0], [c, 0, -s], [0, 1, 0], [s, 0, c], fn); }
  rotZ(a, fn) { const c = Math.cos(a), s = Math.sin(a); return this.frame([0, 0, 0], [c, s, 0], [-s, c, 0], [0, 0, 1], fn); }
  mirror(fn) { return this.frame([0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1], fn); }      // x → −x
  both(fn) { fn(1); this.mirror(() => fn(-1)); return this; }
  up(fn) { return this.frame([0, 0, 0], [1, 0, 0], [0, 0, -1], [0, 1, 0], fn); }          // local z becomes +Y
  P(x, y, z) { const m = this.m; return [m[0] * x + m[3] * y + m[6] * z + m[9], m[1] * x + m[4] * y + m[7] * z + m[10], m[2] * x + m[5] * y + m[8] * z + m[11]]; }
  D(x, y, z) { const m = this.m; return V.norm([m[0] * x + m[3] * y + m[6] * z, m[1] * x + m[4] * y + m[7] * z, m[2] * x + m[5] * y + m[8] * z]); }

  /* raw geometry */
  v(x, y, z, nx, ny, nz, u, w) {
    if (this.skip) return 0;
    if (this.nv === this.cap) { this.cap *= 2; let o = this.f; this.f = new Float32Array(this.cap * 5); this.f.set(o); o = this.b; this.b = new Int8Array(this.cap * 8); this.b.set(o); }
    const m = this.m, i = this.nv++, o = i * 5, q = i * 8, f = this.f, b = this.b;
    f[o] = m[0] * x + m[3] * y + m[6] * z + m[9]; f[o + 1] = m[1] * x + m[4] * y + m[7] * z + m[10]; f[o + 2] = m[2] * x + m[5] * y + m[8] * z + m[11]; f[o + 3] = u + this.uo; f[o + 4] = w + this.vo;
    b[q] = Math.round((m[0] * nx + m[3] * ny + m[6] * nz) * 127); b[q + 1] = Math.round((m[1] * nx + m[4] * ny + m[7] * nz) * 127); b[q + 2] = Math.round((m[2] * nx + m[5] * ny + m[8] * nz) * 127); b[q + 3] = this.bone;
    b[q + 4] = this.mat; b[q + 5] = this.seed; b[q + 6] = this.vr; return i;
  }
  tri(a, b, c) {
    if (this.skip) return;
    if (this.ni + 3 > this.icap) { this.icap *= 2; const o = this.ix; this.ix = new Uint32Array(this.icap); this.ix.set(o); }
    const x = this.ix; x[this.ni++] = a; if (this.flip) { x[this.ni++] = c; x[this.ni++] = b; } else { x[this.ni++] = b; x[this.ni++] = c; }
  }
  quad(a, b, c, d) { this.tri(a, b, c); this.tri(a, c, d); }
  // texture axes for a flat face with normal n: u along the ship axis where possible
  axes(n) {
    const t = this.t, b = this.bt; if (Math.abs(n[2]) < .92) { const l = 1 / Math.sqrt(1 - n[2] * n[2]); t[0] = -n[0] * n[2] * l; t[1] = -n[1] * n[2] * l; t[2] = (1 - n[2] * n[2]) * l; } else { const l = 1 / Math.sqrt(1 - n[0] * n[0]); t[0] = (1 - n[0] * n[0]) * l; t[1] = -n[1] * n[0] * l; t[2] = -n[2] * n[0] * l; }
    b[0] = n[1] * t[2] - n[2] * t[1]; b[1] = n[2] * t[0] - n[0] * t[2]; b[2] = n[0] * t[1] - n[1] * t[0];
  }
  vn(p, n, m = n) { const t = this.t, b = this.bt; return this.v(p[0], p[1], p[2], m[0], m[1], m[2], p[0] * t[0] + p[1] * t[1] + p[2] * t[2], p[0] * b[0] + p[1] * b[1] + p[2] * b[2]); }
  // flat convex polygon (CCW from outside) → vertex indices
  poly(pts, n = normalOf(pts)) { this.axes(n); const i = pts.map(p => this.vn(p, n)); for (let k = 2; k < i.length; k++) this.tri(i[0], i[k - 1], i[k]); return i; }

  /* Convex frustum between two N-gons (CCW seen from +z) at z0 and z1. All edges are chamfered with face-weighted normals: the chamfer interpolates
     between the neighbouring face normals, which looks like a rounded edge and also lets the shader find edges (|interpolated normal| < 1).
     Returns {side:[quads A,B,C,D], cap0, cap1} for further plating. */
  block(p0, p1, z0, z1, o) { return this.prism(p0.map(p => [p[0], p[1], z0]), p1.map(p => [p[0], p[1], z1]), o); }
  // general form: bottom polygon A, top polygon B (same winding, CCW seen from the B side), 3-D points
  prism(A, B, o = {}) {
    const N = A.length, side = []; let bev = o.bev ?? .3;
    const F = []; const ins = (p, a, b, c) => { const e = unit(a, p), g = unit(b, p); return [p[0] + (e[0] + g[0]) * c, p[1] + (e[1] + g[1]) * c, p[2] + (e[2] + g[2]) * c]; };
    let mn = 1e9; for (let i = 0; i < N; i++) { const j = (i + 1) % N; for (const l of [V.dist(A[i], A[j]), V.dist(B[i], B[j]), V.dist(A[i], B[i])]) if (l > 1e-3) mn = Math.min(mn, l); } bev = Math.min(bev, mn * .4);
    for (let i = 0; i < N; i++) { const j = (i + 1) % N, q = [A[i], A[j], B[j], B[i]], n = normalOf(q); this.axes(n); const c = [0, 1, 2, 3].map(k => this.vn(ins(q[k], q[(k + 3) & 3], q[(k + 1) & 3], bev), n)); this.quad(...c); F.push(c); q.n = n; side.push(q); }
    const cap = (P, n, rev) => { this.axes(n); const c = P.map((p, i) => this.vn(ins(p, P[(i + N - 1) % N], P[(i + 1) % N], bev), n)); for (let k = 2; k < N; k++) rev ? this.tri(c[0], c[k], c[k - 1]) : this.tri(c[0], c[k - 1], c[k]); return c; };
    const m0 = this.mat; if (o.capMat !== undefined) this.mat = o.capMat;
    const c1 = o.open1 ? null : cap(B, normalOf(B), false), c0 = o.open0 ? null : cap(A, V.neg(normalOf(A)), true); this.mat = m0;
    for (let i = 0; i < N; i++) { const h = (i + N - 1) % N, j = (i + 1) % N, L = F[h], K = F[i]; this.quad(L[1], K[0], K[3], L[2]); if (c1) { this.quad(K[3], K[2], c1[j], c1[i]); this.tri(L[2], K[3], c1[i]); } if (c0) { this.quad(K[1], K[0], c0[i], c0[j]); this.tri(K[0], L[1], c0[i]); } }
    return { side, cap1: B, cap0: A.slice().reverse() };
  }
  box(x, y, z, hx, hy, hz, bev, o) { let r; this.move(x, y, z, () => { const p = rect(hx, hy); r = this.block(p, p, -hz, hz, { bev, ...o }); }); const sh = q => { const s = q.map(p => [p[0] + x, p[1] + y, p[2] + z]); s.n = q.n; return s; }; r.side = r.side.map(sh); r.cap0 = sh(r.cap0); r.cap1 = sh(r.cap1); return r; }
  // plain 4-sided bar from a to b, no end caps
  bar(a, b, w, h = w, upv = [0, 1, 0]) {
    const d = unit(b, a); let x = V.cross(upv, d); if (V.len(x) < .05) x = V.cross([1, 0, 0], d); x = V.norm(x); const y = V.cross(d, x), L = V.dist(a, b); w /= 2; h /= 2;
    const c = (p, i, j) => [p[0] + x[0] * w * i + y[0] * h * j, p[1] + x[1] * w * i + y[1] * h * j, p[2] + x[2] * w * i + y[2] * h * j];
    const f = (n, i0, j0, i1, j1) => { const s = 2 * Math.max(w, h), p = [c(a, i0, j0), c(a, i1, j1), c(b, i1, j1), c(b, i0, j0)]; this.quad(this.v(...p[0], ...n, 0, 0), this.v(...p[1], ...n, 0, s), this.v(...p[2], ...n, L, s), this.v(...p[3], ...n, L, 0)); };
    f(x, 1, -1, 1, 1); f(y, 1, 1, -1, 1); f(V.neg(x), -1, 1, -1, -1); f(V.neg(y), -1, -1, 1, -1); return this;
  }
  // tube along a polyline with mitred joints
  tube(pts, r, seg = 6) {
    const n = pts.length; let x = null, prev = null, len = 0;
    for (let i = 0; i < n; i++) {
      const d0 = i ? unit(pts[i], pts[i - 1]) : unit(pts[1], pts[0]), d1 = i < n - 1 ? unit(pts[i + 1], pts[i]) : d0, d = V.norm(V.add(d0, d1)), k = 1 / Math.max(.5, V.dot(d, d1)); if (i) len += V.dist(pts[i], pts[i - 1]);
      x = x ? V.sub(x, V.mul(d, V.dot(x, d))) : V.cross(Math.abs(d[1]) < .9 ? [0, 1, 0] : [1, 0, 0], d); x = V.norm(x); const y = V.cross(d, x), ring = [];
      for (let s = 0; s <= seg; s++) { const a = s / seg * TAU, c = Math.cos(a), q = Math.sin(a), e = [x[0] * c + y[0] * q, x[1] * c + y[1] * q, x[2] * c + y[2] * q]; ring.push(this.v(pts[i][0] + e[0] * r * k, pts[i][1] + e[1] * r * k, pts[i][2] + e[2] * r * k, e[0], e[1], e[2], len, a * r)); }
      if (prev) for (let s = 0; s < seg; s++) this.quad(prev[s], prev[s + 1], ring[s + 1], ring[s]); prev = ring;
    } return this;
  }
  // surface of revolution about local z. profile = [[r,z,soft?],…]; walking with the outside on the left (−z → +z for an outer wall). soft=1 marks a chamfer segment starting here.
  lathe(prof, seg = 16, a0 = 0, a1 = TAU) {
    const ns = []; for (let i = 0; i + 1 < prof.length; i++) { const dr = prof[i + 1][0] - prof[i][0], dz = prof[i + 1][1] - prof[i][1], l = Math.hypot(dr, dz) || 1; ns.push([dz / l, -dr / l]); }
    let len = 0; const cs = []; for (let s = 0; s <= seg; s++) { const a = a0 + (a1 - a0) * s / seg; cs.push([Math.cos(a), Math.sin(a), a]); }
    for (let i = 0; i + 1 < prof.length; i++) {
      const p = prof[i], q = prof[i + 1], soft = p[2] === 1, n0 = soft && i ? ns[i - 1] : ns[i], n1 = soft && i + 2 < prof.length ? ns[i + 1] : ns[i], l = Math.hypot(q[0] - p[0], q[1] - p[1]), rr = Math.max(p[0], q[0]); if (l < 1e-6) continue; if (p[3] !== undefined) this.mat = p[3];
      const a = [], b = []; for (const c of cs) { a.push(this.v(p[0] * c[0], p[0] * c[1], p[1], n0[0] * c[0], n0[0] * c[1], n0[1], len, c[2] * rr)); b.push(this.v(q[0] * c[0], q[0] * c[1], q[1], n1[0] * c[0], n1[0] * c[1], n1[1], len + l, c[2] * rr)); }
      for (let s = 0; s < seg; s++) { if (p[0] > 1e-4) this.tri(a[s], a[s + 1], b[s + 1]); if (q[0] > 1e-4) this.tri(a[s], b[s + 1], b[s]); } len += l;
    } return this;
  }
  cyl(r, z0, z1, seg = 12, bev = 0, r1 = r) { return bev ? this.lathe([[0, z0], [r - bev, z0], [r - bev, z0, 1], [r, z0 + bev], [r1, z1 - bev, 1], [r1 - bev, z1], [0, z1]], seg) : this.lathe([[0, z0], [r, z0], [r1, z1], [0, z1]], seg); }
  /* Raised polygon on a surface. pts CCW from outside; h height, bev edge width. Low ones get soft shoulders (10 tris for a quad), tall ones proper sides + chamfer. */
  stud(pts, n, h, bev, tall = h > 1.2 * bev + .35) {
    const N = pts.length, top = [], E = []; let mn = 1e9; for (let i = 0; i < N; i++) mn = Math.min(mn, V.dist(pts[i], pts[(i + 1) % N])); const b = Math.min(bev, mn * .3); this.axes(n);
    for (let i = 0; i < N; i++) { const p = pts[i], e = unit(pts[(i + N - 1) % N], p), g = unit(pts[(i + 1) % N], p), t = [e[0] + g[0], e[1] + g[1], e[2] + g[2]]; E.push(t); top.push(this.vn([p[0] + t[0] * b + n[0] * h, p[1] + t[1] * b + n[1] * h, p[2] + t[2] * b + n[2] * h], n)); }
    for (let k = 2; k < N; k++) this.tri(top[0], top[k - 1], top[k]);
    if (!tall) { const base = pts.map((p, i) => { const o = V.norm(V.mad(V.mul(E[i], -1), n, .35)); return this.vn(p, n, o); }); for (let i = 0; i < N; i++) { const j = (i + 1) % N; this.quad(base[i], base[j], top[j], top[i]); } }
    else { let first, last, hs = h - b; const q = []; for (let i = 0; i < N; i++) { const j = (i + 1) % N, a = pts[i], c = pts[j], d = unit(c, a), m = V.cross(d, n); this.axes(m); const s = [this.vn(a, m), this.vn(c, m), this.vn(V.mad(c, n, hs), m), this.vn(V.mad(a, n, hs), m)]; this.quad(...s); this.quad(s[3], s[2], top[j], top[i]); q.push(s); }
      for (let i = 0; i < N; i++) this.tri(q[(i + N - 1) % N][2], q[i][3], top[i]); }
    return pts.map((p, i) => [p[0] + E[i][0] * b + n[0] * h, p[1] + E[i][1] * b + n[1] * h, p[2] + E[i][2] * b + n[2] * h]);
  }

  /* ── surface dressing ── */
  /* Recursive subdivision of a quad face into panels and equipment.
     q=[A,B,C,D] CCW from outside, u: A→B, v: A→D.   o = {size:[min,max], gap, h:[min,max], bev, types:[[name,weight]…], mats:[[mat,weight]…], clip: convex uv polygon, lod} */
  cover(q, o) {
    const [A, B, C, D] = q, n = q.n || normalOf(q), r = this.r, Lu = (V.dist(A, B) + V.dist(D, C)) / 2, Lv = (V.dist(A, D) + V.dist(B, C)) / 2; if (Lu < .01 || Lv < .01) return this;
    const at = (u, v) => { const a = (1 - u) * (1 - v), b = u * (1 - v), c = u * v, d = (1 - u) * v; return [A[0] * a + B[0] * b + C[0] * c + D[0] * d, A[1] * a + B[1] * b + C[1] * c + D[1] * d, A[2] * a + B[2] * b + C[2] * c + D[2] * d]; };
    const [s0, s1] = o.size, gap = o.gap ?? .25, types = o.types || [['plate', 1]], mats = o.mats, h = o.h || [.3, .8], hs = o.hs || 1;
    const leaf = (u0, v0, u1, v1) => {
      const gu = gap / 2 / Lu, gv = gap / 2 / Lv; u0 += gu; u1 -= gu; v0 += gv; v1 -= gv; if (u1 <= u0 || v1 <= v0) return; let w = (u1 - u0) * Lu, l = (v1 - v0) * Lv, poly = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], t = this.pick(types), full = true;
      if (o.clip) { const c = clipPoly(poly, o.clip); if (c.length < 3) return; if (Math.abs(polyArea(c) - (u1 - u0) * (v1 - v0)) > 1e-5) { poly = c; full = false; t = 'plate'; } }
      if (t === 'none') return; if (mats) this.mat = this.pick(mats); const s = Math.min(w, l);
      if (t === 'plate') { const hh = h[0] + (h[1] - h[0]) * r() * r() * 1.0; if (full && r() < (o.notch ?? .12) && s > 3 * gap) { const cu = s * (.15 + .2 * r()) / Lu, cv = cu * Lu / Lv, k = (r() * 4) | 0; poly = notch(poly, k, cu, cv); }
        this.part(Math.min(hh * 3, s), this.mat); this.stud(poly.map(p => at(p[0], p[1])), n, hh, o.bev ?? .12);
        if (o.sub && full && r() < o.sub.p) this.cover(Object.assign([at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)].map(p => V.mad(p, n, hh)), { n }), { ...o.sub, clip: null }); return; }
      const c = at((u0 + u1) / 2, (v0 + v1) / 2), X = unit(at(u1, (v0 + v1) / 2), at(u0, (v0 + v1) / 2)); let Z = V.cross(X, n);
      const g = GREEB[t]; if (!g) throw new Error('greeble? ' + t); if (l >= w) this.frame(c, X, n, Z, () => g(this, w, l, s * hs, o)); else this.frame(c, V.neg(Z), n, X, () => g(this, l, w, s * hs, o));   // local: x across, y out, z along the longer side
    };
    const rec = (u0, v0, u1, v1, d) => { const w = (u1 - u0) * Lu, l = (v1 - v0) * Lv, m = Math.max(w, l), k = Math.min(w, l); if (d > 14 || m < s0 * 1.5 || (m < s1 && k < s1 && r() < .35 && m < k * (o.aspect || 3.2))) return leaf(u0, v0, u1, v1);
      const c = .5 + (r() - .5) * .5; if (w * (.75 + .5 * r()) > l) { if (w < s0 * 1.6) return leaf(u0, v0, u1, v1); const x = u0 + (u1 - u0) * c; rec(u0, v0, x, v1, d + 1); rec(x, v0, u1, v1, d + 1); } else { if (l < s0 * 1.6) return leaf(u0, v0, u1, v1); const x = v0 + (v1 - v0) * c; rec(u0, v0, u1, x, d + 1); rec(u0, x, u1, v1, d + 1); } };
    rec(o.u0 || 0, o.v0 || 0, o.u1 ?? 1, o.v1 ?? 1, 0); return this;
  }
  /* Thick armour slab standing proud of a face: polygon in uv, optional corner cuts, then plated. */
  slab(q, u0, v0, u1, v1, h, o = {}) {
    const n = q.n || normalOf(q), s = sub(q, u0, v0, u1, v1), Lu = V.dist(s[0], s[1]) || 1, Lv = V.dist(s[0], s[3]) || 1; let uv = [[0, 0], [1, 0], [1, 1], [0, 1]]; const c = o.cut || [0, 0, 0, 0];
    const p = []; uv.forEach((a, i) => { const k = Math.min(c[i] || 0, Lu * .45, Lv * .45); if (!k) p.push(a); else { const pu = [a[0] + (a[0] ? -1 : 1) * k / Lu, a[1]], pv = [a[0], a[1] + (a[1] ? -1 : 1) * k / Lv]; i % 2 ? p.push(pu, pv) : p.push(pv, pu); } });
    const at = uvAt(s), h1 = o.h1 ?? h; this.part(o.lod ?? Math.max(h, h1, 2) * 2, o.mat ?? PAINT); let t;
    if (h1 === h && !o.under) { this.stud(p.map(a => at(a[0], a[1])), n, h, o.bev ?? .35, true); t = Object.assign(s.map(a => V.mad(a, n, h)), { n }); }
    else { const f = v => h + (h1 - h) * v; this.prism(p.map(a => V.mad(at(a[0], a[1]), n, -(o.under ?? 1))), p.map(a => V.mad(at(a[0], a[1]), n, f(a[1]))), { bev: o.bev ?? .35 }); t = uv.map(a => V.mad(at(a[0], a[1]), n, f(a[1]))); t.n = normalOf(t); }
    const b = (o.bev ?? .35) + .15, clip = p.map(a => [.5 + (a[0] - .5) * (1 - 2 * b / Lu), .5 + (a[1] - .5) * (1 - 2 * b / Lv)]); if (o.cover) this.cover(t, { clip, u0: b / Lu, u1: 1 - b / Lu, v0: b / Lv, v1: 1 - b / Lv, ...o.cover }); return t;
  }
  // strip of windows on a face; rows run along v if `alongV`, else along u. The shader draws the individual windows from the uv metres.
  windows(q, alongV = true, o = {}) {
    const n = q.n || normalOf(q), Lu = V.dist(q[0], q[1]), Lv = V.dist(q[0], q[3]), e = o.out ?? .06, s = this.seed; this.part(o.lod || 8, WIN); this.vr = o.vr || 0; const u0 = this.uo = Math.floor(this.r() * 40) * 10.4, v0 = this.vo = 0;
    const p = q.map(a => V.mad(a, n, e)), H = alongV ? Lu : Lv, L = alongV ? Lv : Lu, uv = alongV ? [[0, 0], [0, H], [L, H], [L, 0]] : [[0, 0], [L, 0], [L, H], [0, H]]; const i = p.map((a, k) => this.v(a[0], a[1], a[2], n[0], n[1], n[2], uv[k][0], uv[k][1])); this.quad(...i); this.vr = 0; return this;
  }
  lamp(p, col, kind = 0, size = .3) { this.lamps.push({ p: this.P(...p), col, kind, size, bone: this.bone }); }    // small nav light (drawn as a sprite)
  glow(p, col, range) { this.glows.push({ p: this.P(...p), col, range }); }                                         // practical light baked into the light volume
  engine(p, r, d = [0, 0, -1]) { this.engines.push({ p: this.P(...p), d: this.D(...d), r }); }
  turret(kind, p, upv, scale = 1, rest = 0) { this.turrets.push({ kind, p: this.P(...p), up: this.D(...upv), scale, rest }); }
  // sort triangles by LOD class; drop scratch capacity
  finish() {
    const runs = this.runs, n = LOD.length, out = new Uint32Array(this.ni), first = new Uint32Array(n + 1); let o = 0;
    for (let c = 0; c < n; c++) { first[c] = o; for (let i = 0; i < runs.length; i++) if (runs[i][0] === c) { const a = runs[i][1], b = i + 1 < runs.length ? runs[i + 1][1] : this.ni; out.set(this.ix.subarray(a, b), o); o += b - a; } } first[n] = o;
    this.ix = out; this.first = first; this.f = this.f.slice(0, this.nv * 5); this.b = this.b.slice(0, this.nv * 8); return this;
  }
  // second index list ordered by region (z slices, or one per moving part) so that near ships can be culled and thinned piecewise; region 0 holds triangles too long for a slice
  split(len) {
    const { f, b, ix, first, ni } = this, nT = ni / 3, key = new Uint16Array(nT), C = new Map(), n = LOD.length; let z0 = 1e9; for (let i = 2; i < this.nv * 5; i += 5) if (f[i] < z0) z0 = f[i];
    for (let t = 0; t < nT; t++) { const a = ix[t * 3], p = ix[t * 3 + 1], q = ix[t * 3 + 2], bn = b[a * 8 + 3], za = f[a * 5 + 2], zb = f[p * 5 + 2], zc = f[q * 5 + 2]; const k = bn ? 1000 + bn : Math.max(za, zb, zc) - Math.min(za, zb, zc) > len * .8 ? 0 : 1 + Math.floor((za + zb + zc - 3 * z0) / 3 / len); key[t] = k; let c = C.get(k); if (!c) C.set(k, c = { bone: bn, lo: [1e9, 1e9, 1e9], hi: [-1e9, -1e9, -1e9], n: 0 }); c.n++; for (const v of [a, p, q]) for (let j = 0; j < 3; j++) { const x = f[v * 5 + j]; if (x < c.lo[j]) c.lo[j] = x; if (x > c.hi[j]) c.hi[j] = x; } }
    const out = new Uint32Array(ni); let o = 0; for (const c of C.values()) { c.o = o; c.w = o; o += c.n * 3; c.first = new Uint32Array(n + 1); c.c = c.lo.map((x, j) => (x + c.hi[j]) / 2); c.r = V.dist(c.lo, c.hi) / 2; }
    for (let e = 0; e < n; e++) { for (const c of C.values()) c.first[e] = c.w; for (let t = first[e] / 3; t < first[e + 1] / 3; t++) { const c = C.get(key[t]); out[c.w++] = ix[t * 3]; out[c.w++] = ix[t * 3 + 1]; out[c.w++] = ix[t * 3 + 2]; } } for (const c of C.values()) c.first[n] = c.w;
    this.cix = out; this.chunks = [...C.values()]; return this;
  }
}
/* Faceted hull: list of stations [z, polygon]; a dark core shows through the seams between the outer shells. face(q, i, seg) dresses each facet. */
Kit.prototype.hull = function (st, o = {}) {
  const c = o.core ?? .94, n = st.length, sc = p => { let x = 0, y = 0; for (const a of p) { x += a[0] / p.length; y += a[1] / p.length; } return p.map(a => [x + (a[0] - x) * c, y + (a[1] - y) * c]); }; for (let j = 0; j + 1 < n; j++) { const [z0, a] = st[j], [z1, b] = st[j + 1]; if (o.core !== 0) { this.part(o.size ?? 20, o.coreMat ?? MACH); this.block(sc(a), sc(b), z0, z1, { bev: 0.001, open0: j > 0, open1: j + 2 < n }); }
    this.part(o.size ?? 20, o.mat ?? PAINT); const g = o.gap ?? 0; const b2 = this.block(a, b, z0 + (j ? g : 0), z1 - (j + 2 < n ? g : 0), { bev: o.bev ?? .3 }); b2.side.forEach((q, i) => o.face && o.face(q, i, j)); if (o.cap && (j === 0 || j + 2 === n)) o.cap(j === 0 ? b2.cap0 : b2.cap1, j === 0 ? 0 : 1); } return this;
};
/* geometry helpers */
const unit = (a, b) => { const x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2], l = 1 / (Math.hypot(x, y, z) || 1); return [x * l, y * l, z * l]; };   // direction b → a
const normalOf = p => { const n = p.length; let x = 0, y = 0, z = 0; for (let i = 0; i < n; i++) { const a = p[i], b = p[(i + 1) % n]; x += (a[1] - b[1]) * (a[2] + b[2]); y += (a[2] - b[2]) * (a[0] + b[0]); z += (a[0] - b[0]) * (a[1] + b[1]); } return V.norm([x, y, z]); };
const uvAt = q => { const [A, B, C, D] = q; return (u, v) => { const a = (1 - u) * (1 - v), b = u * (1 - v), c = u * v, d = (1 - u) * v; return [A[0] * a + B[0] * b + C[0] * c + D[0] * d, A[1] * a + B[1] * b + C[1] * c + D[1] * d, A[2] * a + B[2] * b + C[2] * c + D[2] * d]; }; };
const sub = (q, u0, v0, u1, v1) => { const f = uvAt(q); return Object.assign([f(u0, v0), f(u1, v0), f(u1, v1), f(u0, v1)], { n: q.n || normalOf(q) }); };
const lift = (q, h) => { const n = q.n || normalOf(q); return Object.assign(q.map(p => V.mad(p, n, h)), { n }); };
const rect = (w, h) => [[w, -h], [w, h], [-w, h], [-w, -h]];
const oct = (w, h, c, d = c) => [[w, -h + d], [w, h - c], [w - c, h], [-w + c, h], [-w, h - c], [-w, -h + d], [-w + d, -h], [w - d, -h]];   // c: upper corner cut, d: lower
const ngon = (n, r, a = 0, sy = 1) => Array.from({ length: n }, (_, i) => [Math.cos(a + i / n * TAU) * r, Math.sin(a + i / n * TAU) * r * sy]);
const shift = (p, x, y) => p.map(a => [a[0] + x, a[1] + y]);
const polyArea = p => { let s = 0; for (let i = 0; i < p.length; i++) { const a = p[i], b = p[(i + 1) % p.length]; s += a[0] * b[1] - a[1] * b[0]; } return Math.abs(s / 2); };
const clipPoly = (p, c) => { for (let i = 0; i < c.length; i++) { const a = c[i], b = c[(i + 1) % c.length], o = [], d = q => (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]); for (let k = 0; k < p.length; k++) { const s = p[k], e = p[(k + 1) % p.length], ds = d(s), de = d(e); if (ds >= -1e-9) o.push(s); if ((ds > 1e-9) !== (de > 1e-9) && Math.abs(ds - de) > 1e-12 && ds * de < 0) { const t = ds / (ds - de); o.push([s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t]); } } p = o; if (p.length < 3) return p; } return p; };
const notch = (p, k, cu, cv) => { const o = []; p.forEach((a, i) => { if (i !== k) return o.push(a); const pu = [a[0] + (i === 0 || i === 3 ? cu : -cu), a[1]], pv = [a[0], a[1] + (i < 2 ? cv : -cv)]; i % 2 ? o.push(pu, pv) : o.push(pv, pu); }); return o; };

/* Equipment, built in a local frame: x across (width w), y outward, z along (length l ≥ w), s = nominal height. */
const quadXZ = (w, l) => [[-w / 2, 0, l / 2], [w / 2, 0, l / 2], [w / 2, 0, -l / 2], [-w / 2, 0, -l / 2]], UP = [0, 1, 0];
// box without chamfer or bottom, 10 triangles
const slat = (k, x, y, z, w, h, l) => { const a = x - w / 2, b = x + w / 2, c = z - l / 2, d = z + l / 2, t = y + h, f = (p, q, r, s, n) => { k.axes(n); k.quad(k.vn(p, n), k.vn(q, n), k.vn(r, n), k.vn(s, n)); };
  f([a, t, d], [b, t, d], [b, t, c], [a, t, c], [0, 1, 0]); f([a, y, d], [b, y, d], [b, t, d], [a, t, d], [0, 0, 1]); f([b, y, c], [a, y, c], [a, t, c], [b, t, c], [0, 0, -1]); f([b, y, d], [b, y, c], [b, t, c], [b, t, d], [1, 0, 0]); f([a, y, c], [a, y, d], [a, t, d], [a, t, c], [-1, 0, 0]); };
const GREEB = {
  box(k, w, l, s) { const h = s * k.rnd(.15, .55); k.part(Math.min(h * 1.5, w)); const t = k.stud(quadXZ(w, l), UP, h, s * .05); if (k.r() < .55 && w > .5) { const a = k.rnd(.3, .7), b = k.rnd(.3, .8), x = k.rnd(-.1, .1) * w, z = k.rnd(-.1, .1) * l; k.move(x, h, z, () => { k.part(h * .5); k.stud(quadXZ(w * a, l * b), UP, h * k.rnd(.15, .5), s * .04); }); } },
  slabs(k, w, l, s) { const n = 2 + (k.r() * 3 | 0), h = s * k.rnd(.12, .35); for (let i = 0; i < n; i++) k.move(0, 0, ((i + .5) / n - .5) * l, () => { k.part(h * 1.5); k.stud(quadXZ(w * k.rnd(.7, 1), l / n * .82), UP, h * k.rnd(.6, 1.3), s * .04); }); },
  tank(k, w, l, s) { const n = l > w * 2.4 && k.r() < .5 ? 1 : Math.max(1, Math.round(l / w / 1.2)), r = Math.min(w * .42, s * .5); if (n === 1) k.move(0, r * .75, 0, () => { k.part(r); const e = l / 2 * .92; k.lathe([[0, -e], [r * .7, -e + r * .2, 1], [r, -e + r * .75], [r, e - r * .75, 1], [r * .7, e - r * .2], [0, e]], 9); k.part(r * .4, MACH); for (const z of [-.5, .5]) k.move(0, -r * .35, z * l * .55, () => k.stud(quadXZ(w * .8, r * .5), UP, r * .5, r * .06)); });
    else for (let i = 0; i < n; i++) k.move(0, 0, ((i + .5) / n - .5) * l, () => k.frame([0, 0, 0], [1, 0, 0], [0, 0, -1], [0, 1, 0], () => { k.part(r); const R = Math.min(r, l / n * .45), h = R * k.rnd(.5, 1.1); k.lathe([[R, 0], [R, h, 1], [R * .7, h + R * .3], [0, h + R * .38]], 9); })); },
  drum(k, w, l, s) { k.frame([0, 0, 0], [1, 0, 0], [0, 0, -1], [0, 1, 0], () => { const r = Math.min(w, l) * .44, h = r * k.rnd(.2, .7); k.part(h * 1.5); k.lathe([[r, 0], [r, h * .8, 1], [r * .9, h], [r * .62, h], [r * .56, h * .45], [0, h * .45]], 12); }); if (l > w * 1.5) { k.part(s * .2); k.move(0, 0, l * .4, () => k.stud(quadXZ(w * .7, l * .12), UP, s * .15, s * .03)); } },
  pipes(k, w, l, s) { const n = Math.max(1, Math.min(6, Math.round(w / s * 3.2 * k.rnd(.6, 1.1)))), r = Math.min(w / n * .36, s * .16); for (let i = 0; i < n; i++) { const x = ((i + .5) / n - .5) * w, y = r * k.rnd(1.1, 2.6), a = l * k.rnd(.36, .5), b = l * k.rnd(.36, .5); k.part(r * 2); k.tube([[x, -r, -a], [x, y, -a + r * .8], [x, y, b - r * .8], [x, -r, b]], r, 5); } k.part(r * 1.4); const m = Math.max(1, Math.round(l / (s * 1.4))); for (let i = 0; i < m; i++) k.move(0, 0, ((i + .5) / m - .5) * l * .7, () => slat(k, 0, 0, 0, w * .96, r * 1.7, r * 1.2)); },
  vent(k, w, l, s) { const h = s * .12, n = Math.max(3, Math.min(10, Math.round(l / (s * .2)))); k.part(h * 2, k.mat); const f = w * .09; for (const x of [-1, 1]) k.move(x * (w / 2 - f / 2), 0, 0, () => k.stud(quadXZ(f, l), UP, h * 1.3, h * .2, false)); for (const z of [-1, 1]) k.move(0, 0, z * (l / 2 - f / 2), () => k.stud(quadXZ(w - f * 2, f), UP, h * 1.3, h * .2, false)); k.part(h, MACH); const L = l - 2 * f, W = w / 2 - f; for (let i = 0; i < n; i++) { const z = ((i + .5) / n - .5) * L, d = L / n; k.poly([[-W, h * 1.1, z - d * .1], [-W, h * .1, z + d * .45], [W, h * .1, z + d * .45], [W, h * 1.1, z - d * .1]]); k.poly([[-W, h * 1.1, z - d * .1], [W, h * 1.1, z - d * .1], [W, 0, z - d * .3], [-W, 0, z - d * .3]]); } },
  fins(k, w, l, s) { const n = Math.max(3, Math.min(12, Math.round(l / (s * .22)))), h = s * k.rnd(.25, .6); k.part(h * .5); slat(k, 0, 0, 0, w, h * .15, l); for (let i = 0; i < n; i++) slat(k, 0, h * .15, ((i + .5) / n - .5) * l * .92, w * .86, h * .85, l / n * .28); },
  mast(k, w, l, s) { const h = s * k.rnd(1, 2.6); k.part(s * .2, STEEL); k.bar([0, 0, 0], [0, h, 0], s * .06); k.bar([0, h * .7, -s * .3], [0, h * .7, s * .3], s * .04); k.bar([-s * .2, h * .85, 0], [s * .2, h * .85, 0], s * .03); k.part(s * .2, MACH); k.stud(quadXZ(s * .4, s * .4), UP, s * .12, s * .03); },
  dish(k, w, l, s) { const r = Math.min(w, l) * .45; k.move(0, r * 1.2, 0, () => k.rotX(-k.rnd(.2, 1.1), () => { k.part(r); k.lathe([[0, -r * .1], [r * .5, 0], [r, r * .35], [r * .96, r * .38], [r * .5, r * .06], [0, 0]], 14); k.bar([0, 0, 0], [0, 0, r * .6], r * .06); })); k.part(r * .4, MACH); k.bar([0, 0, 0], [0, r * 1.2, 0], r * .25); },
  hatch(k, w, l, s) { const h = s * .05; k.part(h * 2); const c = Math.min(w, l) * .2; k.stud([[-w / 2 + c, 0, l / 2], [w / 2 - c, 0, l / 2], [w / 2, 0, l / 2 - c], [w / 2, 0, -l / 2 + c], [w / 2 - c, 0, -l / 2], [-w / 2 + c, 0, -l / 2], [-w / 2, 0, -l / 2 + c], [-w / 2, 0, l / 2 - c]].map(p => [p[0] * .8, 0, p[2] * .8]), UP, h, h * .4); k.part(h); k.move(0, h, 0, () => k.stud(quadXZ(w * .1, l * .4), UP, h, h * .3)); },
};
/* Long parallel runs of pipes and cable trays with brackets: gives machinery trenches a direction and continuity. */
Kit.prototype.runs_ = function (q, n, r, o = {}) {
  const f = uvAt(q), nn = q.n || normalOf(q), L = V.dist(q[0], q[3]), W = V.dist(q[0], q[1]);
  for (let i = 0; i < n; i++) { const u = (i + .5 + this.rnd(-.25, .25)) / n, rr = r * this.rnd(.5, 1.3), y = rr * this.rnd(1, 2.4), a = this.r() < .5 ? 0 : this.rnd(0, .35), b = this.r() < .5 ? 1 : this.rnd(.65, 1), pt = (v, h) => V.mad(f(u + (v > .5 ? (this.kink || 0) : 0), v), nn, h); this.part(rr * 2, this.pick(o.mats || [[MACH, 3], [STEEL, 1], [PAINT2, 1]]));
    if (this.r() < .3) this.bar(pt(a, y * .6), pt(b, y * .6), rr * 2.6, rr * 1.2, nn); else this.tube([pt(a, -rr), pt(a, y), pt(b, y), pt(b, -rr)], rr, o.seg || 5); }
  const m = Math.max(2, Math.round(L / (o.pitch || r * 14))); for (let i = 0; i < m; i++) { const v = (i + .5 + this.rnd(-.2, .2)) / m, w = this.rnd(.5, 1), c = this.rnd(.5 * w, 1 - .5 * w), t = r * this.rnd(.8, 2) / L; this.part(r * 2, this.pick([[MACH, 2], [PAINT2, 1]])); this.stud([f(c - w / 2, v - t), f(c + w / 2, v - t), f(c + w / 2, v + t), f(c - w / 2, v + t)], nn, r * this.rnd(1.4, 3.4), r * .2, false); } return this;
};
// box truss between z0 and z1 with half sizes a×b
Kit.prototype.truss = function (a, b, z0, z1, bays, r, o = {}) {
  const c = [[a, -b], [a, b], [-a, b], [-a, -b]], dz = (z1 - z0) / bays, size = r * (o.lod || 3); this.part(size, o.mat ?? STEEL);
  for (const p of c) this.bar([p[0], p[1], z0], [p[0], p[1], z1], r * 1.5); 
  for (let i = 0; i <= bays; i++) { const z = z0 + i * dz; for (let j = 0; j < 4; j++) { const p = c[j], q = c[(j + 1) & 3]; this.bar([p[0], p[1], z], [q[0], q[1], z], r); if (i < bays) { const s = (i + j) & 1; this.bar([p[0], p[1], s ? z : z + dz], [q[0], q[1], s ? z + dz : z], r * .7, r * .7, [0, 0, 1]); } } } return this;
};

/* ═════════════════════════════ 2. designs ═════════════════════════════ */
/* shared building blocks */
// extrude a side-view polygon [[z,y],…] (CCW seen from starboard, −x) from x0 to x1; or a plan-view polygon [[z,x],…] from y0 to y1
const sideCut = (k, poly, x0, x1, o) => { let b; k.frame([0, 0, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 0], () => { b = k.block(poly, poly, -x1, -x0, o); }); const w = q => Object.assign(q.map(p => [-p[2], p[1], p[0]]), { n: normalOf(q.map(p => [-p[2], p[1], p[0]])) }); return { side: b.side.map(w), cap0: w(b.cap1), cap1: w(b.cap0) }; };   // cap0 faces −x, cap1 faces +x
const planCut = (k, poly, y0, y1, o) => { let b; k.frame([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], () => { b = k.block(poly, poly, y0, y1, o); }); const w = q => Object.assign(q.map(p => [p[1], p[2], p[0]]), { n: normalOf(q.map(p => [p[1], p[2], p[0]])) }); return { side: b.side.map(w), top: w(b.cap1), bottom: w(b.cap0) }; };
// box given by extents
const ext = (k, x0, x1, y0, y1, z0, z1, bev, o) => k.box((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2, bev, o);

// surface styles for capital ships (sizes in metres, multiplied by `f`)
const styles = (f = 1, pal = [[PAINT, 14], [PAINT2, 2]]) => ({
  calm: { size: [9 * f, 25 * f], gap: .3 * f, h: [.2 * f, .75 * f], bev: .13 * f, mats: pal, types: [['plate', 30], ['hatch', 1], ['none', 1]], sub: { p: .34, size: [2.2 * f, 7 * f], gap: .14 * f, h: [.1 * f, .34 * f], bev: .06 * f, hs: .5, mats: pal, types: [['plate', 9], ['hatch', 2], ['vent', 1], ['box', 1], ['none', 9]] } },
  mid: { size: [4.5 * f, 14 * f], gap: .3 * f, h: [.3 * f, 1.5 * f], bev: .14 * f, hs: .5, mats: [...pal, [MACH, 2]], types: [['plate', 14], ['box', 3], ['vent', 2], ['hatch', 1], ['fins', 1], ['slabs', 1], ['none', 1]], sub: { p: .25, size: [1.8 * f, 5 * f], gap: .14 * f, h: [.1 * f, .4 * f], bev: .06 * f, hs: .5, mats: pal, types: [['plate', 6], ['hatch', 2], ['box', 2], ['none', 6]] } },
  dense: { size: [2.6 * f, 8 * f], gap: .35 * f, h: [.3 * f, 1.6 * f], bev: .12 * f, hs: .9, mats: [[MACH, 9], [PAINT2, 4], [PAINT, 1], [STEEL, 1]], types: [['box', 8], ['slabs', 4], ['tank', 3], ['pipes', 5], ['vent', 3], ['drum', 2], ['fins', 3], ['plate', 6], ['hatch', 1], ['none', 4]] },
});
/* Armour belt: a row of thick slabs with corner cuts along a hull face, leaving machinery visible in the seams; some positions become open equipment bays. */
function armour(k, q, o) {
  const L = (V.dist(q[0], q[3]) + V.dist(q[1], q[2])) / 2, W = (V.dist(q[0], q[1]) + V.dist(q[3], q[2])) / 2, g = o.gap ?? 2.4, mu = (o.margin ?? 1.6) / W, out = []; let z = 0;
  while (z < L - 2) { let l = k.rnd(...o.len); if (L - z - l < o.len[0] * .6) l = L - z; const v0 = (z + g / 2) / L, v1 = (z + l - g / 2) / L;
    if (k.r() < (o.bay ?? .1)) { k.cover(sub(q, mu * 1.5, v0, 1 - mu * 1.5, v1), o.dense); if (W > 14) k.runs_(sub(q, .2, v0, .8, v1), 3, .7); }
    else { const c = o.cut ?? 4, s = i => k.r() < .5 ? c * k.rnd(.5, 1.6) : 0, t = k.slab(q, mu, v0, 1 - mu, v1, k.rnd(...o.h), { cut: [s(0), s(1), s(2), s(3)], bev: o.bev ?? .4, mat: o.mat ?? PAINT, cover: o.cover }); out.push(t); if (o.trim) trim(k, t, o.trim); }
    z += l; } return out;
}
/* Human-sized fittings that give an armour slab its scale: lifeboat hatches, rails, ladders, conduits, portholes. They keep to the slab's edges; the middle stays calm. */
function trim(k, q, dens) {
  const n = q.n || normalOf(q), W = V.dist(q[0], q[1]), L = V.dist(q[0], q[3]), f = uvAt(q), p = (x, z, h = 0) => V.mad(f(x / W, z / L), n, h), side = () => k.r() < .5, sq = (x, z, a, b) => [p(x - a, z + b), p(x + a, z + b), p(x + a, z - b), p(x - a, z - b)]; if (W < 10 || L < 16) return;
  const used = [], free = (x0, x1, z0, z1) => { for (const u of used) if (x0 < u[1] && x1 > u[0] && z0 < u[3] && z1 > u[2]) return false; used.push([x0, x1, z0, z1]); return true; };
  const X = unit(f(1, .5), f(0, .5)), Z = V.cross(X, n), at = (x, z, h, g) => k.frame(p(x, z, h), X, n, Z, g);
  if (k.r() < .5 * dens) { const x = side() ? 4 : W - 4, m = Math.min(9, 3 + (k.r() * L / 6 | 0)), z0 = k.rnd(5, Math.max(6, L - m * 4 - 5)); if (free(x - 3.2, x + 3.2, z0 - 2, z0 + m * 4)) for (let i = 0; i < m && z0 + i * 4 < L - 4; i++) { if (k.r() < .1) continue; at(x, z0 + i * 4, .3, () => k.up(() => { k.part(2.6, i % 5 === 2 ? PAINT2 : PAINT); k.lathe([[1.5, 0], [1.5, .4, 1], [1.25, .55], [1.1, .3], [0, .42]], 12); })); k.part(1.2, MACH); k.stud(sq(x + (x < W / 2 ? 2.4 : -2.4), z0 + i * 4, .35, .6), n, .5, .06); } }   // lifeboats
  if (k.r() < .55 * dens) { const x = side() ? 1.6 : W - 1.6, a = k.rnd(2, L * .4), b = k.rnd(L * .55, L - 2); k.part(1.1, STEEL); for (const h of [.6, 1.15]) k.bar(p(x, a, h), p(x, b, h), .09, .09); for (let z = a; z <= b; z += 2.1) k.bar(p(x, z, 0), p(x, z, 1.15), .09, .09); }   // handrail
  if (k.r() < .5 * dens) { const z = k.rnd(.15, .85) * L, a = k.rnd(.02, .3) * W, b = k.rnd(.5, .98) * W; if (free(a, b, z - .6, z + .6)) { k.part(1, STEEL); for (const s of [-.35, .35]) k.bar(p(a, z + s, .6), p(b, z + s, .6), .1, .1); k.part(.6, STEEL); for (let x = a; x < b; x += .7) k.bar(p(x, z - .35, .6), p(x, z + .35, .6), .07, .07); } }   // ladder
  if (k.r() < .6 * dens) { const x = k.r() < .5 ? k.rnd(.12, .3) * W : k.rnd(.7, .88) * W, m = 1 + (k.r() * 3 | 0), a = k.rnd(1, L * .3), b = k.rnd(L * .6, L - 1), j = k.rnd(-.1, .1) * W, zm = k.rnd(.4, .6) * (a + b); if (free(x + Math.min(0, j) - .5, x + Math.max(0, j) + m * .7, a, b)) { for (let i = 0; i < m; i++) { const r = k.rnd(.12, .26), o = i * .7; k.part(r * 5, k.pick([[MACH, 2], [PAINT2, 2], [STEEL, 1]])); k.tube([p(x + o, a, -.2), p(x + o, a, r + .4), p(x + o, zm - Math.abs(j), r + .4), p(x + o + j, zm, r + .4), p(x + o + j, b, r + .4), p(x + o + j, b, -.2)], r, 5); } k.part(1.4, MACH); for (let z = a + 2; z < b; z += k.rnd(4, 8)) { const w = z < zm ? 0 : j; k.stud(sq(x + w + (m - 1) * .35, z, m * .4 + .2, .22), n, .85, .08); } } }   // conduits
  if (k.r() < .4 * dens && L > 24) { const u = side() ? k.rnd(3, 5) : W - k.rnd(4, 6), a = k.rnd(4, L * .4), l = Math.min(L - a - 3, k.rnd(9, 26)); if (free(u - 1.6, u + 1.6, a - .5, a + l + .5)) { k.part(4, PAINT2); const t = k.stud(sq(u, a + l / 2, 1.35, l / 2), n, .55, .1); Object.assign(t, { n }); k.windows([p(u - .98, a + .8, .6), p(u + 1.01, a + .8, .6), p(u + 1.01, a + l - .8, .6), p(u - .98, a + l - .8, .6)], true, { lod: 5 }); } }   // portholes
  for (let i = 0, m = 1 + (k.r() * 5 * dens | 0); i < m; i++) { const x = side() ? k.rnd(1.5, W * .25) : k.rnd(W * .75, W - 1.5), z = k.rnd(2, L - 2), t = k.r(); if (!free(x - 1.8, x + 1.8, z - 1.8, z + 1.8)) continue; if (t < .35) { k.part(2, STEEL); const h = k.rnd(3, 9); k.bar(p(x, z, 0), p(x, z, h), .14, .14); k.part(1, MACH); at(x, z, .3, () => k.box(0, .3, 0, .5, .5, .5, .06)); k.part(1, STEEL); k.bar(V.mad(p(x, z, h * .8), X, -.7), V.mad(p(x, z, h * .8), X, .7), .08, .08); } else if (t < .7) at(x, z, .2, () => k.up(() => { k.part(2.4, k.r() < .5 ? PAINT : MACH); k.lathe([[1.7, 0], [1.7, .7, 1], [1.4, .95], [1.2, .5], [.7, .5], [.7, .8], [0, .8]], 12); })); else at(x, z, 0, () => { k.part(1.6, k.r() < .5 ? MACH : PAINT2); k.box(0, .7, 0, k.rnd(.5, 1.3), .8, k.rnd(.6, 1.8), .1); k.part(.8, STEEL); k.box(0, 1.7, 0, .25, .5, .25, .04); }); }   // masts, collars, junction boxes
}
/* Rocket nozzle: exit plane at local z=0 looking towards −z, throat at +L. Glowing injector plate with dark vanes and rings, plug, segmented bell outside. */
function nozzle(k, R, L, o = {}) {
  const seg = o.seg || 28, sz = Math.max(.3, R * .5); k.part(R, HEAT);
  k.lathe([[R * .955, 0], [R, R * .02, 1], [R * 1.0, R * .1], [R * .985, R * .1], [R * .93, L * .45], [R * .97, L * .45], [R * .97, L * .52], [R * .9, L * .52], [R * .78, L], [R * .5, L]], seg);
  // inside: hot wall fading towards the lip, annular injector plate, plug. uv of these parts are in units of R so that the shader can draw the injector pattern.
  k.part(R, ENG); k.uo = k.vo = 0; const s0 = k.nv, iw = [[R * .6, L * .8, 62], [R * .74, L * .55, 40], [R * .86, L * .28, 22], [R * .955, 0, 7]]; for (let i = 0; i < 3; i++) { const [a, b] = [iw[i], iw[i + 1]], st = k.nv; k.lathe([[a[0], a[1]], [b[0], b[1]]], seg); for (let j = st, n = 0; j < k.nv; j++, n++) k.b[j * 8 + 6] = (n & 1) ? b[2] : a[2]; }
  k.vr = 127; k.lathe([[0, L * .8], [R * .6, L * .8]], seg); k.vr = 50; k.lathe([[0, L * .36], [R * .1, L * .42], [R * .2, L * .8]], 12); k.vr = 0; for (let j = s0; j < k.nv; j++) { k.f[j * 5 + 3] /= R; k.f[j * 5 + 4] /= R; }
  k.part(sz * .4, HEAT); const nv = o.vanes || 9; for (let i = 0; i < nv; i++) k.rotZ(i / nv * TAU + .2, () => k.bar([R * .16, 0, L * .7], [R * .62, 0, L * .62], R * .022, R * .1, [0, 0, 1]));
  for (const r of [.36, .5]) k.lathe([[R * (r + .012), L * .66], [R * (r + .012), L * .74], [R * (r - .012), L * .74], [R * (r - .012), L * .66], [R * (r + .012), L * .66]], seg);
  // overlapping bell segments and actuators
  const n = o.petals || 18; for (let i = 0; i < n; i++) k.rotZ((i + .5) / n * TAU, () => { const a = R * 1.005, b = R * .93, w = R * TAU / n * .42; k.part(sz * .5, i % 5 === 2 ? STEEL : HEAT); const q = [[a, -w, R * .12], [a, w, R * .12], [b * 1.01, w * .9, L * .44], [b * 1.01, -w * .9, L * .44]]; k.stud(q, normalOf(q), R * .025, R * .012); if (i % 3 === 0) { k.part(sz * .3, STEEL); k.tube([[R * 1.05, 0, R * .3], [R * .99, 0, L * .5], [R * .84, 0, L * 1.02]], R * .022, 6); k.part(sz * .3, MACH); k.box(R * 1.03, 0, R * .34, R * .035, R * .06, R * .08, R * .01); } });
}
// small thruster cluster block on a face frame
const rcs = (k, p, X, Y, Z, s) => k.frame(p, X, Y, Z, () => { k.part(s, MACH); k.stud([[-s, 0, s], [s, 0, s], [s, 0, -s], [-s, 0, -s]], UP, s * .5, s * .15); for (const [x, z] of [[-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5]]) k.move(x * s, s * .5, z * s, () => k.up(() => { k.part(s * .4, HEAT); k.lathe([[s * .16, 0], [s * .28, s * .4], [s * .24, s * .4], [s * .1, 0]], 8); })); });

// hull segment: dark core between two cross-sections, face(q, i) dresses each side
const segment = (k, p0, p1, z0, z1, face, mat = MACH, bev = .6) => { k.part(80, mat); const b = k.block(p0, p1, z0, z1, { bev }); b.side.forEach((q, i) => face && face(q, i)); return b; };
// superstructure block with window rows on all sides; origin at the middle of its base
const deckHouse = (k, x, y, z, w, l, h, taper, o = {}, mid) => k.move(x, y, z, () => k.up(() => { // local z = up, local y = −world z
    k.part(h * 2, o.mat ?? PAINT); const p0 = rect(w / 2, l / 2), p1 = shift(rect(w / 2 - taper, l / 2 - taper * (o.rake ?? 1)), 0, o.lean ?? 0), b = k.block(p0, p1, 0, h, { bev: .5 });
    b.side.forEach((q, i) => { const L = V.dist(q[0], q[1]), rows = Math.floor((h - 2.4) / (o.deck ?? 6.8)); if (o.win !== 0 && rows > 0) for (let r = 0; r < rows; r++) { const v0 = (1.6 + r * (o.deck ?? 6.8)) / h, v1 = v0 + 3.4 / h; let u = .05; while (u < .9) { const u1 = Math.min(.95, u + k.rnd(12, 34) / L); if (k.r() < .8) k.windows(sub(q, u, v0, u1, v1), false); u = u1 + k.rnd(2, 7) / L; } }
      k.cover(sub(q, .02, .0, .98, 1.4 / h), { ...mid, size: [1.2, 5], h: [.2, .6], sub: null }); if (rows < 1 || o.win === 0) k.cover(sub(q, .03, .04, .97, .96), o.cover || mid); });
    if (o.top !== 0) k.cover(Object.assign(b.cap1, { n: [0, 0, 1] }), o.top || { ...mid, size: [3, 9] }); }));
// folding radiator: hinge box, two booms, rows of ribbed panels. t = thickness scale
const radiatorWing = (k, x, y, z, ang, span, len, t, dense, n = 5) => k.move(x, y, z, () => k.rotZ(ang, () => {
  k.part(20 * t, STEEL); k.bar([0, 0, -len * .3], [span * .98, 0, -len * .3], 1.6 * t, 2.2 * t); k.bar([0, 0, len * .3], [span * .98, 0, len * .3], 1.6 * t, 2.2 * t);
  for (let i = 0; i < n; i++) { const x0 = 9 * t + i * (span - 9 * t) / n, x1 = x0 + (span - 9 * t) / n - 1.4 * t, l = len / 2 * (1 - .05 * i); k.part(20 * t, RAD); const b = ext(k, x0, x1, -.45 * t, .45 * t, -l, l, .12 * t); for (const s of [b.side[1], b.side[3]]) { const c = sub(s, .02, .02, .98, .98), m = 7; for (let j = 0; j < m; j++) { k.part(t, RAD); k.stud(sub(c, .05, (j + .08) / m, .95, (j + .92) / m), s.n, .18 * t, .1 * t); } } k.part(3 * t, STEEL); k.tube([[x0 - .7 * t, .9 * t, -l], [x0 - .7 * t, .9 * t, l]], .45 * t, 6); }
  k.part(6 * t, MACH); k.box(4 * t, 0, 0, 5 * t, 3 * t, len * .34, .5 * t); k.cover([[9 * t, -3 * t, len * .3], [9 * t, -3 * t, -len * .3], [9 * t, 3 * t, -len * .3], [9 * t, 3 * t, len * .3]], { ...dense, size: [1.6 * t, 5 * t], hs: .6 }); k.lamp([span + t, 0, 0], [1, .12, .06], 1, .4 * t); }));

/* ───────────── aegis — modular battleship, ~900 m ───────────── */
function aegis(k) {
  const st = styles(1), dense = st.dense, calm = st.calm, mid = st.mid;
  const seg = (...a) => segment(k, ...a);
  const big = { len: [34, 74], h: [3, 5.5], gap: 3.2, margin: 1.8, cut: 6, dense, cover: calm, bay: .08, trim: 1 };

  /* prow: long tapering core under overlapping cheek plates, ending in two unequal bow blades around a sensor well */
  const pr0 = oct(43, 36, 17), pr1 = oct(36, 31, 14), pr2 = oct(17, 20, 7);
  seg(pr0, pr1, 236, 318, (q, i) => (i === 2 || i === 6) ? k.cover(q, mid) : armour(k, q, { ...big, len: [36, 50], h: [4.5, 6.5], bay: 0 }));
  seg(pr1, pr2, 318, 424, (q, i) => (i === 2 || i === 6) ? armour(k, q, { ...big, len: [24, 40], h: [2.2, 3.4], bay: .3 }) : armour(k, q, { ...big, len: [40, 62], h: [3.2, 5], bay: 0, cover: { ...calm, mats: i === 0 || i === 4 ? [[PAINT, 1]] : calm.mats } }));
  for (const [x, a, b] of [[9.5, 1, 1], [-9.5, .93, .86]]) { k.part(40, PAINT); const f = sideCut(k, [[398, -19 * b], [440 * a, -15 * b], [452 * a, -4], [452 * a, 6], [436 * a, 16 * b], [398, 19 * b]], x - 4.2, x + 4.2, { bev: .7 }); k.cover(f.cap0, { ...calm, size: [5, 14] }); k.cover(f.cap1, { ...calm, size: [5, 14] }); }
  k.move(0, 0, 424, () => { k.cover([[-5, -14, 0], [5, -14, 0], [5, 14, 0], [-5, 14, 0]], { ...dense, size: [1.6, 5] }); k.part(5, STEEL); k.cyl(3.2, 0, 14, 16, .3); k.part(3, BLACK); k.move(0, 0, 14, () => k.cyl(2.5, 0, .2, 16)); for (const y of [-9, 9]) k.move(0, y, 0, () => { k.part(3, STEEL); k.cyl(1.2, 0, 9, 10, .2); }); });
  k.lamp([9.5, 2, 453], [1, .95, .85], 1, .5);

  /* forward neck: exposed machinery */
  seg(oct(35, 30, 12), oct(35, 30, 12), 200, 236, (q, i) => { k.cover(q, dense); k.runs_(sub(q, .1, 0, .9, 1), 5, .8); });
  for (const z of [206, 218, 230]) { k.part(20, PAINT2); const p = oct(38, 33, 13), r = oct(35, 30, 12); k.block(p, p, z - 1.6, z + 1.6, { bev: .4 }); }

  /* citadel: two armoured halves with a waist; six heavy turrets per broadside on the 45° faces */
  const c1 = oct(56, 42, 21), c2 = oct(60, 46, 23);
  const cita = (z0, z1, p0, p1, tz) => { seg(p0, p1, z0, z1, (q, i) => {
      if (i === 0 || i === 4) { // side belt: upper & lower armour rows with a window/machinery trench between
        armour(k, sub(q, 0, 0, .36, 1), { ...big, len: [30, 58], h: [4, 6], margin: .8 }); armour(k, sub(q, .64, 0, 1, 1), { ...big, len: [30, 58], h: [4, 6], margin: .8 });
        const t = sub(q, .37, .01, .63, .99), W = V.dist(t[0], t[1]); k.cover(sub(t, 0, 0, .3, 1), dense); k.cover(sub(t, .7, 0, 1, 1), dense); k.runs_(sub(t, .02, 0, .3, 1), 3, .55); k.runs_(sub(t, .72, 0, .98, 1), 3, .55);
        const L = z1 - z0; for (let z = 6; z < L - 30;) { const l = k.rnd(22, 46); const w = sub(t, .5 - 3.4 / W, z / L, .5 + 3.4 / W, Math.min(.99, (z + l) / L)); k.part(8, PAINT); const top = k.stud(w, w.n, 2.4, .3, true); const L2 = V.dist(top[0], top[3]); k.windows(sub(Object.assign(top, { n: w.n }), .06, 1.2 / L2, .94, 1 - 1.2 / L2), true); z += l + k.rnd(3, 16); }
      } else if (i === 2 || i === 6) armour(k, q, { ...big, len: [28, 60], h: [2.5, 4.5], bay: .16 });
      else armour(k, q, { ...big, len: [30, 60], h: [2.6, 4], bay: 0, cover: { ...calm, sub: { ...calm.sub, p: .15 } } });
    });
    // heavy turrets on barbettes
    const up = Math.SQRT1_2, ox = p0[1][0] - (p0[1][0] - p0[2][0]) / 2, oy = p0[2][1] - (p0[2][1] - p0[1][1]) / 2;
    for (const sx of [1, -1]) for (const sy of [1, -1]) for (const z of tz) { const n = [sx * up, sy * up, 0], c = [sx * ox + n[0] * 3, sy * oy + n[1] * 3, z]; k.frame(c, V.cross(n, [0, 0, 1]), n, [0, 0, 1], () => k.up(() => { k.part(10, PAINT2); k.lathe([[11.5, -3], [11.5, 1.8, 1], [10.8, 2.5], [9.6, 2.5], [9.6, 4], [0, 4]], 28); for (let a = 0; a < 14; a++) k.rotZ(a / 14 * TAU, () => { k.part(1.2, MACH); k.box(10.9, 0, 1, .8, .7, 1.8, .15); }); })); k.turret('heavyA', V.mad(c, n, 4), n, 1, 0); }
  };
  cita(44, 200, c1, c1, [82, 146]); cita(-172, 26, c2, c2, [-22]);
  // the fourth-to-sixth mounts sit on the aft half; keep one position clear for the tower
  seg(oct(48, 36, 18), oct(48, 36, 18), 26, 44, (q, i) => { k.cover(q, dense); k.runs_(sub(q, .05, 0, .95, 1), 6, .8); });

  /* aft neck: tankage in a truss, radiators */
  seg(oct(30, 26, 10), oct(30, 26, 10), -246, -172, (q, i) => { k.cover(q, dense); });
  for (let i = 0; i < 8; i++) { const a = (i + .5) / 8 * TAU, x = Math.cos(a) * 41, y = Math.sin(a) * 36, r = i % 3 ? 9 : 7.4; k.move(x, y, -209, () => { k.part(18, i % 3 ? PAINT : PAINT2); k.lathe([[0, -31], [r * .55, -30, 1], [r * .9, -27.5], [r, -24], [r, 24], [r * .9, 27.5, 1], [r * .55, 30], [0, 31]], 20); k.part(4, MACH); for (const z of [-18, -6, 7, 19]) k.lathe([[r, z - 1], [r + .7, z - .8], [r + .7, z + .8], [r, z + 1]], 20); k.part(2, STEEL); k.tube([[r * .5, r * .6, -33], [r * .7, r * .9, -26], [r * .7, r * .9, 26], [r * .5, r * .6, 33]], .6, 6); }); }
  for (const z of [-243, -209, -175]) { k.part(16, STEEL); const p = ngon(8, 53, TAU / 16, .88); for (let i = 0; i < 8; i++) { const a = p[i], b = p[(i + 1) % 8]; k.bar([...a, z], [...b, z], 2.4, 3.2); k.bar([a[0] * .6, a[1] * .6, z], [...a, z], 1.6); } }
  const radiator = (x, y, z, ang, span, len) => radiatorWing(k, x, y, z, ang, span, len, 1, dense);
  radiator(30, 18, -209, .42, 104, 58); radiator(30, -18, -209, -.42, 92, 58); k.mirror(() => { radiator(30, 18, -209, .42, 104, 58); radiator(30, -18, -209, -.42, 70, 58); });

  /* engine block: core + four armoured nacelles */
  seg(oct(38, 34, 12), oct(34, 30, 12), -392, -246, (q, i) => { k.cover(q, dense); k.runs_(sub(q, .05, 0, .95, 1), 5, 1.1); });
  k.move(0, 0, -392, () => { const e = [[-30, -26, 0], [-30, 26, 0], [30, 26, 0], [30, -26, 0]]; k.cover(e, { ...dense, size: [3, 9] }); for (const [x, y] of [[-11, 0], [11, 0], [0, 15], [0, -15]]) k.move(x, y, -7, () => nozzle(k, 5.6, 8, { seg: 18, petals: 10, vanes: 5 })), k.engine([x, y, -7], 5.6); });
  for (const sx of [1, -1]) for (const sy of [1, -1]) k.move(sx * 53, sy * 35, 0, () => {
    const p0 = oct(24, 24, 9), p1 = oct(27, 27, 10), p2 = oct(19, 19, 7);
    seg(p0, p1, -420, -330, (q, i) => armour(k, q, { ...big, len: [40, 60], h: [2.2, 3.6], gap: 3, bay: i % 2 ? 0 : .12, margin: 1.2, cut: 3 }), PAINT2);
    seg(p1, p1, -330, -284, (q, i) => { i % 2 ? armour(k, q, { ...big, len: [44, 60], h: [1.5, 2.6], margin: 1, bay: 0, cut: 3, trim: .6 }) : k.cover(q, { ...dense, mats: [[MACH, 9], [PAINT2, 4], [STEEL, 1]] }); }); seg(p1, p2, -284, -236, (q, i) => armour(k, q, { ...big, len: [40, 60], h: [1.6, 2.6], margin: 1, bay: 0, cut: 3 }), PAINT2);
    k.part(14, STEEL); k.move(0, 0, -430, () => k.lathe([[25.5, 0], [25.5, 11], [22, 11], [22, 0], [25.5, 0]], 32)); k.move(0, 0, -452, () => nozzle(k, 23, 30)); k.engine([0, 0, -452], 23);
    // pylon to the core
    k.part(20, MACH); k.bar([-sx * 6, -sy * 5, -300], [-sx * 38, -sy * 24, -300], 22, 40, [0, 0, 1]); k.part(20, PAINT2); k.bar([-sx * 6, -sy * 5, -370], [-sx * 38, -sy * 24, -370], 14, 26, [0, 0, 1]);
    k.lamp([sx * 28, 0, -400], sx > 0 ? [1, .1, .05] : [.1, 1, .25], 0, .5);
  });

  /* dorsal superstructure: stepped deck houses, command tower offset to port, masts */
  const house = (x, y, z, w, l, h, taper, o) => deckHouse(k, x, y, z, w, l, h, taper, o, mid);
  const y0 = 50; house(0, y0 - 3, -92, 58, 128, 9, 2, { win: 0 }); house(2, y0 + 6, -84, 40, 98, 10.4, 2.5); house(-6, y0 + 6, 8, 26, 34, 8, 2, { win: 0 }); house(4, y0 + 16.4, -98, 30, 56, 17.2, 2.4);
  house(8, y0 + 33.6, -104, 20, 32, 24, 2, { lean: 2 }); house(8, y0 + 57.6, -101, 31, 25, 8.2, -1.6, { deck: 8, lean: -1 }); house(9, y0 + 65.8, -103, 17, 17, 6, 1.5, { win: 0, cover: { ...mid, size: [1.5, 5] } });
  house(-9, y0 + 16.4, -58, 14, 20, 9, 1.4, { win: 0 });
  k.move(8, y0 + 71.8, -103, () => { // mast with yards, phased-array panels, whips
    k.up(() => { k.truss(2.6, 2.6, 0, 22, 6, .5); k.part(2, STEEL); k.cyl(.5, 22, 44, 6); k.part(6, PAINT2); k.box(0, 0, 13, 7, .8, .5, .1); k.box(0, 0, 19, 5, .6, .4, .1); }); for (const [a, h] of [[0, 6], [TAU / 4, 6], [TAU / 2, 6], [-TAU / 4, 6]]) k.rotY(a, () => { k.part(6, PAINT); k.box(0, h + 2, 4.4, 3.4, 3.8, .5, .3); k.part(4, BLACK); k.box(0, h + 2, 4.95, 2.8, 3.2, .12, .05); });
    k.lamp([0, 44.5, 0], [1, .1, .05], 2, .5); k.lamp([7, 13.5, 0], [1, 1, 1], 0, .25); k.lamp([-7, 13.5, 0], [1, 1, 1], 0, .25); });
  for (const [x, z, h] of [[-4, -120, 34], [15, -84, 26], [-10, -60, 20], [3, 20, 24], [-3, 100, 18]]) { k.part(2.4, STEEL); k.bar([x, y0 + 12, z], [x, y0 + 26 + h, z], .5); k.part(2, MACH); k.box(x, y0 + 14, z, 1.5, 2.5, 1.5, .2); k.bar([x, y0 + 20 + h * .6, z - 2.5], [x, y0 + 20 + h * .6, z + 2.5], .3); }
  for (const [x, z, r] of [[-13, -120, 5.5], [16, -56, 4.2]]) k.move(x, y0 + 16, z, () => { k.part(5, PAINT2); k.up(() => k.cyl(r * .6, 0, 4, 14, .3)); k.move(0, 4 + r * .75, 0, () => { k.part(5, PAINT); const p = []; for (let i = 0; i <= 8; i++) { const a = -Math.PI / 2 + i / 8 * Math.PI; p.push([Math.cos(a) * r, Math.sin(a) * r]); } k.up(() => k.lathe(p, 18)); }); });
  // forward dorsal ridge
  k.part(16, PAINT2); const ridge = ext(k, -8, 8, 40, 52, 62, 192, .8); k.cover(ridge.side[1], { ...dense, size: [2, 7] }); k.cover(ridge.side[0], mid); k.cover(ridge.side[2], mid); k.runs_(ridge.side[1], 3, .6);

  /* ventral hangar: flight deck slung under the citadel, open to both sides and forward */
  const hy = -47, hb = -76, hz0 = -108, hz1 = 34; k.part(30, PAINT); const roof = ext(k, -34, 34, hy - 6, hy + 2, hz0, hz1, .8), deck = ext(k, -36, 36, hb - 7, hb, hz0 - 6, hz1 + 10, .9);
  { // underside of the flight deck: calm plating split by a service trench, cross conduits, maintenance galleries and work lights
    const q = deck.side[3]; k.cover(sub(q, 0, 0, .40, 1), { ...calm, size: [8, 24] }); k.cover(sub(q, .60, 0, 1, 1), { ...calm, size: [8, 24] }); const t = sub(q, .405, 0, .595, 1); k.cover(t, { ...dense, size: [1.8, 6] }); k.runs_(lift(sub(t, .1, .02, .9, .98), .5), 4, .5);
    for (const v of [.13, .31, .36, .58, .77, .93]) { const f = uvAt(q), r = k.rnd(.35, .7); k.part(r * 3, k.r() < .5 ? STEEL : MACH); const a = k.rnd(.02, .2), b = k.rnd(.8, .98), P = (u, h) => V.mad(f(u, v), q.n, h); k.tube([P(a, -.2), P(a, 1.7), P(b, 1.7), P(b, -.2)], r * .6, 6); for (let u = a + .06; u < b; u += .09) { k.part(1, MACH); k.stud(sub(q, u - .008, v - .006, u + .008, v + .006), q.n, 1.2, .1, false); } }
    for (const [u, v] of [[.16, .22], [.80, .47], [.2, .72]]) { const w = sub(q, u - .05, v - .07, u + .05, v + .07); k.part(6, PAINT2); const top = k.stud(w, q.n, 2.6, .4, true); k.windows(sub(Object.assign(top, { n: q.n }), .15, .06, .85, .94), true); }
    for (const [u, v] of [[.5, .08], [.27, .4], [.73, .24], [.5, .55], [.27, .88], [.73, .7], [.5, .97]]) { const c = V.mad(uvAt(q)(u, v), q.n, 3); k.lamp(c, [1, .78, .48], 0, .3); k.glow(V.mad(c, q.n, 2.5), [7, 5.2, 3.1], 34); }
    for (const v of [.02, .5, .98]) k.lamp(V.mad(uvAt(q)(.5, v), q.n, 2.2), [1, .08, .04], 1, .42); }
  for (const i of [0, 2]) { k.cover(deck.side[i], { ...mid, size: [3, 9] }); k.cover(roof.side[i], { ...mid, size: [3, 9] }); }
  k.part(30, PAINT2); const back = ext(k, -7, 7, hb, hy - 6, hz0, hz1 - 26, .3); const aft = ext(k, -34, 34, hb, hy - 6, hz0 - 2, hz0 + 16, .5); k.cover(aft.cap0, mid); k.cover(aft.side[0], mid); k.cover(aft.side[2], mid);
  k.both(s => { // interior skins, light strips, pillars, parked craft
    const zs = [hz0 + 16, -46, -2, hz1 - 6]; for (let i = 0; i < 3; i++) { const a = zs[i] + 2.5, b = zs[i + 1] - 2.5; k.part(16, HANG); k.poly([[7.2, hb, b], [7.2, hb, a], [7.2, hy - 6, a], [7.2, hy - 6, b]]); k.poly([[7.2, hb + .15, a], [7.2, hb + .15, b], [33, hb + .15, b], [33, hb + .15, a]]); k.poly([[7.2, hy - 6.15, b], [7.2, hy - 6.15, a], [33, hy - 6.15, a], [33, hy - 6.15, b]]);
      for (let j = 0; j < 3; j++) { k.part(3, LAMP); k.vr = 90; const x = 12 + j * 8; k.poly([[x, hy - 6.4, b - 2], [x, hy - 6.4, a + 2], [x + 1, hy - 6.4, a + 2], [x + 1, hy - 6.4, b - 2]]); k.vr = 0; }
      k.cover([[7.3, hb, b], [7.3, hb, a], [7.3, hy - 6, a], [7.3, hy - 6, b]], { size: [2.5, 8], hs: .5, h: [.2, 1], mats: [[HANG, 3], [MACH, 1]], types: [['plate', 5], ['box', 4], ['pipes', 2], ['vent', 1], ['none', 3]] });
      for (let j = 0; j < 3; j++) if (k.r() < .75) k.move(k.rnd(16, 25), hb + .2, a + (j + .5) / 3 * (b - a), () => k.rotY(k.rnd(-.3, .3) + (s > 0 ? 1.57 : -1.57), () => { k.part(6, PAINT2); k.box(0, 2.2, 0, 1.3, 1.1, 6, .4); k.part(5, PAINT); k.box(0, 2, -2, 4.4, .3, 2, .1); k.part(3, MACH); k.box(2.6, 1.8, -3.5, .9, .9, 2.4, .3); k.box(-2.6, 1.8, -3.5, .9, .9, 2.4, .3); }));
      k.glow([24, hy - 10, (a + b) / 2], [42, 36, 27], 70); }
    for (const z of [hz0 + 16, -46, -2, hz1 - 6]) { k.part(12, PAINT2); const c = ext(k, 28, 33.5, hb, hy - 6, z - 2.5, z + 2.5, .5); k.cover(c.side[0], { ...mid, size: [1.4, 5], h: [.15, .5] }); k.part(1, LAMP); k.vr = 60; k.poly([[33.62, hy - 9, z + 1], [33.62, hy - 9, z - 1], [33.62, hy - 8.4, z - 1], [33.62, hy - 8.4, z + 1]]); k.vr = 0; }
    for (let z = hz0 + 20; z < hz1; z += 11.5) k.lamp([36.3, hb - 1, z], [1, .75, .35], 0, .16); });

  // belly of the bow: floodlit seams, gallery slits
  for (const [x, y, z] of [[-24, -44, 60], [26, -44, 84], [-26, -44, 128], [22, -44, 170], [-20, -44, 194], [0, -39, 218], [-20, -36, 262], [19, -34, 300], [-13, -29, 346], [9, -25, 388]]) { k.lamp([x, y - 4.5, z], [1, .80, .52], 0, .3); k.glow([x, y - 8, z], [20, 15, 9.5], 56); }
  for (const [x, y, z, l] of [[-19, -45.4, 92, 24], [19, -45.4, 134, 30], [-20, -45.4, 160, 18]]) { k.part(6, PAINT2); const b = k.box(x, y - 1.4, z, 3.4, 1.8, l / 2, .5); b.side.forEach(q => q.n[1] < -.5 || Math.abs(q.n[0]) > .5 ? k.windows(sub(q, .1, .05, .9, .95), true) : 0); }

  /* ventral keel: equipment gondola and sensor fin under the bow */
  k.part(30, PAINT); const g1 = sideCut(k, [[70, -44], [86, -60], [150, -60], [196, -50], [204, -40], [70, -40]], -13, 13, { bev: .8 }); g1.side.forEach((q, i) => i !== 4 && k.cover(q, i === 1 ? { ...calm, size: [6, 18] } : mid)); k.cover(g1.cap0, mid); k.cover(g1.cap1, mid);
  k.part(20, PAINT2); sideCut(k, [[112, -58], [108, -92], [122, -96], [140, -90], [152, -58]], -1.6, 1.6, { bev: .6 }); k.lamp([0, -97, 122], [1, .1, .05], 1, .5);

  /* point-defence mounts, thrusters, navigation lights */
  const pd = (x, y, z, n) => { const X = Math.abs(n[2]) < .9 ? V.norm(V.cross(n, [0, 0, 1])) : [1, 0, 0]; k.frame([x, y, z], X, n, V.cross(X, n), () => k.up(() => { k.part(4, PAINT2); k.cyl(3.4, -2, 1.4, 16, .3); })); k.turret('pd', V.mad([x, y, z], n, 1.4), n, 1, k.r() * 6); };
  for (const z of [-150, -60, 60, 118, 180]) for (const s of [1, -1]) { pd(s * 66, 14, z, [s, 0, 0]); if (z !== -60) pd(s * 66, -14, z + 14, [s, 0, 0]); }
  for (const [x, y, z, n] of [[0, 56, 92, UP], [0, 56, 166, UP], [22, 47, 34, UP], [-20, 60, -40, UP], [-16, 60, -150, UP], [0, -85, -60, [0, -1, 0]], [0, -85, 10, [0, -1, 0]], [0, -61, 104, [0, -1, 0]], [16, 37, 250, UP], [-16, 37, 262, UP], [0, -36, 268, [0, -1, 0]]]) pd(x, y, z, n);
  for (const z of [330, 210, -180]) for (const s of [1, -1]) for (const y of [1, -1]) { const n = [s * Math.SQRT1_2, y * Math.SQRT1_2, 0]; rcs(k, [s * (z === 330 ? 29 : 34), y * (z === 330 ? 26 : 30), z], V.cross(n, [0, 0, 1]), n, [0, 0, 1], 3); }
  k.lamp([64, 0, 190], [1, .08, .04], 0, .5); k.lamp([-64, 0, 190], [.08, 1, .2], 0, .5); k.lamp([0, -84, 44], [1, 1, 1], 1, .5);
  return { length: 900, radius: 470 };
}
/* ───────────── lancer — frigate built around a spinal rail gun, ~320 m ───────────── */
function lancer(k) {
  const { calm, mid, dense } = styles(.6), seg = (...a) => segment(k, ...a), belt = { len: [16, 34], h: [1.2, 2.4], gap: 1.6, margin: .9, cut: 2.6, bev: .22, dense, cover: calm, bay: .12 };
  /* gun: barrel with coil rings between two unequal rails */
  k.part(20, STEEL); k.lathe([[0, -4], [2.4, -4], [2.4, 118, 1], [2.9, 119], [2.9, 131], [2.5, 131.6], [1.5, 131.6], [1.4, 122], [0, 122]], 18); const ry = z => 1 - Math.max(0, z - 20) / 420;
  for (let z = 12, i = 0; z < 116; z += k.rnd(6.4, 8.6), i++) { k.part(4, i % 3 === 1 ? HEAT : MACH); const r = 3.5 * ry(z), w = i % 3 === 1 ? .8 : 1.5; k.move(0, 0, z, () => k.lathe([[2.4, -w], [r, -w], [r, w], [2.4, w]], 16)); if (i % 2) for (const s of [1, -1]) { k.part(1.2, STEEL); k.bar([s * r * .9, 0, z], [s * r * .9, 0, z + 6], .5, .8); } }
  const up = sideCut(k.part(24, PAINT), [[6, 4.4], [150, 3.3], [164, 5.6], [160, 8], [122, 9.6], [20, 12.6], [6, 12.6]], -4.3, 4.3, { bev: .35 }), lo = sideCut(k.part(24, PAINT), [[6, -12], [24, -12], [108, -9.6], [142, -8], [146, -5.6], [137, -3.3], [6, -4.4]], -3.8, 3.8, { bev: .35 });
  for (const r of [up, lo]) { k.cover(sub(r.cap0, 0, 0, 1, 1), { ...calm, size: [1, 1] , types: [['none', 1]] }); r.side.forEach((q, i) => k.cover(sub(q, .03, .06, .97, .94), i === 0 ? { ...dense, size: [1.4, 4.5], hs: .5 } : { ...calm, size: [3.5, 14] })); }
  for (const s of [1, -1]) { for (const [y0, y1, z0, z1] of [[5.2, 9.2, 12, 118], [-9, -5.2, 12, 104]]) armour(k, s > 0 ? [[4.3, y0, z0], [4.3, y1, z0], [4.3, y1 * .92, z1], [4.3, y0, z1]] : [[-4.3, y1, z0], [-4.3, y0, z0], [-4.3, y0, z1], [-4.3, y1 * .92, z1]], { ...belt, len: [14, 26], h: [.5, 1.1], margin: .25, gap: .8, cut: 1.2, bay: .2, cover: { ...calm, size: [2, 8] } }); }
  for (const z of [34, 66, 97]) { k.part(8, PAINT2); const y = 11 * ry(z); for (const s of [1, -1]) k.box(s * 5.4, 0, z, .9, y, 1.7, .25); k.box(0, y + .7, z, 6.3, .8, 1.9, .25); k.box(0, -y * .9 - .7, z, 6.3, .8, 1.9, .25); k.part(1.5, MACH); k.box(6.6, 1, z, .5, 2, 1.1, .1); }
  k.lamp([0, 6, 165], [1, .95, .85], 1, .3);
  /* body */
  seg(oct(17, 15.5, 6.5), oct(12, 14, 5), 4, 16, (q, i) => k.cover(q, i % 2 ? mid : { ...calm, size: [3, 9] }), PAINT); seg(oct(14, 13, 5), oct(14, 13, 5), -4, 4, q => k.cover(q, { ...dense, size: [1.4, 4] }));
  seg(oct(16, 14.5, 6.5), oct(17.5, 15.5, 7), -84, -4, (q, i) => { if (i === 0 || i === 4) { armour(k, sub(q, 0, 0, .4, 1), { ...belt, margin: .4 }); armour(k, sub(q, .66, 0, 1, 1), { ...belt, margin: .4 }); const t = sub(q, .41, .02, .65, .98); k.cover(t, { ...dense, size: [1.4, 4], hs: .5 }); k.runs_(t, 3, .32); for (const v of [.12, .44, .7]) { k.part(5, PAINT); const w = k.stud(sub(t, .06, v, .94, v + .2), q.n, 1.1, .2, true); k.windows(sub(Object.assign(w, { n: q.n }), .04, .04, .96, .96), true); } } else armour(k, q, { ...belt, bay: i === 2 || i === 6 ? .25 : 0, h: i === 2 ? [.8, 1.4] : belt.h }); });
  seg(oct(12, 11, 4.5), oct(13, 12, 5), -112, -84, (q, i) => { k.cover(q, { ...dense, size: [1.6, 5] }); k.runs_(sub(q, .08, 0, .92, 1), 4, .4); }); seg(oct(14.5, 12.5, 5), oct(16, 14, 6), -138, -112, (q, i) => armour(k, q, { ...belt, len: [22, 30], bay: 0 }));
  /* capacitor banks behind armour shields */
  k.both(s => { for (const [y, z, l, r] of [[6.4, -34, 24, 4.4], [-5.8, -40, 21, 4.4], [.4, -64, 11, 3.2]]) k.move(22, y, z, () => { k.part(9, PAINT2); k.lathe([[0, -l], [r * .7, -l + .6, 1], [r, -l + 2.4], [r, l - 2.4, 1], [r * .7, l - .6], [0, l]], 16); for (let a = -l + 5; a < l - 4; a += k.rnd(3.5, 7)) { k.part(1.4, MACH); k.lathe([[r, a], [r + .4, a + .15], [r + .4, a + .85], [r, a + 1]], 16); } });
    for (const z of [-58, -36, -14]) { k.part(7, MACH); k.box(20, .4, z, 5, 11, 1, .25); } k.part(12, PAINT); const g = sideCut(k, [[-62, -6], [-50, -11.5], [-20, -11.5], [-6, -4], [-6, 5], [-16, 12], [-52, 12], [-62, 7]], 26.4, 27.8, { bev: .3 }); k.cover(sub(g.cap1, 0, 0, 1, 1), { ...calm, size: [1, 1], types: [['none', 1]] });
    k.cover([[27.8, -10, -50], [27.8, 10.8, -50], [27.8, 10.8, -20], [27.8, -10, -20]], { ...calm, size: [4, 12] }); k.lamp([28.2, 0, -8], s > 0 ? [1, .1, .05] : [.1, 1, .25], 0, .3); });
  /* conning tower, sensors, fins */
  deckHouse(k, -2, 15.5, -46, 15, 34, 5.4, 1.2, {}, { ...mid, size: [2, 6] }); deckHouse(k, -3, 20.9, -50, 11, 18, 8.2, 1.5, { deck: 3.6 }, { ...mid, size: [1.6, 5] }); deckHouse(k, -3, 29.1, -49, 14, 10, 4.2, -.8, { deck: 4, lean: 0 }, { ...mid, size: [1.4, 4] });
  k.move(-3, 33.3, -51, () => k.up(() => { k.truss(1.1, 1.1, 0, 9, 4, .26); k.part(1, STEEL); k.cyl(.22, 9, 20, 6); k.part(2.4, PAINT2); k.box(0, 0, 6, 3.4, .4, .3, .06); k.part(2, BLACK); k.box(0, -1.6, 3.6, 1.5, .2, 1.5, .05); })); k.lamp([-3, 53.6, -51], [1, .1, .05], 2, .3);
  radiatorWing(k, 9, 11, -98, .9, 38, 24, .45, dense, 4); radiatorWing(k, 9, -11, -98, -.75, 30, 24, .45, dense, 4); k.mirror(() => { radiatorWing(k, 9, 11, -98, .9, 38, 24, .45, dense, 4); radiatorWing(k, 9, -11, -98, -.75, 30, 24, .45, dense, 4); });
  /* engines: core drive + two outriggers */
  k.move(0, 0, -148, () => nozzle(k, 8.4, 12)); k.engine([0, 0, -148], 8.4);
  k.both(() => { k.part(10, PAINT2); planCut(k, [[-132, 10], [-104, 10], [-110, 22], [-136, 22]], -2.4, 1.2, { bev: .3 }); k.move(27, -1.5, 0, () => { const a = oct(6.6, 6.6, 2.6), b = oct(8.2, 8.2, 3.2), c = oct(4.6, 4.6, 1.8); seg(b, b, -142, -112, (q, i) => armour(k, q, { ...belt, len: [14, 26], h: [.6, 1.1], margin: .5, bay: .1, gap: 1 }), PAINT2, .3); seg(b, c, -112, -90, (q, i) => k.cover(q, { ...calm, size: [3, 9] }), PAINT, .3); seg(a, b, -148, -142, q => k.cover(q, { ...dense, size: [1, 3] }), MACH, .2); k.move(0, 0, -157, () => nozzle(k, 6.4, 10, { petals: 12, vanes: 7 })); k.engine([0, 0, -157], 6.4); }); });
  /* armament */
  const mount = (x, y, z, n, sc) => { k.frame([x, y, z], V.norm(V.cross(n, [0, 0, 1])), n, [0, 0, 1], () => k.up(() => { k.part(6, PAINT2); k.lathe([[11.2 * sc, -3], [11.2 * sc, 1.4 * sc, 1], [10.4 * sc, 2 * sc], [0, 2 * sc]], 22); })); k.turret('heavyA', V.mad([x, y, z], n, 2 * sc), n, sc, 0); };
  mount(0, 16.6, -14, UP, .52); mount(0, -16.6, -26, [0, -1, 0], .52); mount(0, -16.6, -66, [0, -1, 0], .52); 
  for (const [x, y, z, n] of [[19.5, -2, -76, [1, 0, 0]], [-19.5, -2, -76, [-1, 0, 0]], [9, 15.4, 8, UP], [-9, 15.4, 8, UP], [8, 16.2, -78, UP], [0, -14, -126, [0, -1, 0]], [0, 14.6, -126, UP]]) k.turret('pd', [x, y, z], n, .75, k.r() * 6);
  return { length: 325, radius: 175 };
}

/* ───────────── maul — dreadnought of overlapping armour scales with a split prow, ~1300 m ───────────── */
// Armour slate: any convex uv polygon on a facet, height varying linearly along v (h0 at the aft end, h1 forward), sunk `under` metres into the hull.
function slate(k, q, poly, h0, h1, o = {}) {
  const n = q.n || normalOf(q), at = uvAt(q), us = poly.map(p => p[0]), vs = poly.map(p => p[1]), u0 = Math.min(...us), u1 = Math.max(...us), a = Math.min(...vs), b = Math.max(...vs), f = v => h0 + (h1 - h0) * (v - a) / (b - a), U = o.under ?? 6, bev = o.bev ?? 1.1;
  k.part(o.lod ?? 40, o.mat ?? PAINT); k.prism(poly.map(p => V.mad(at(p[0], p[1]), n, -U)), poly.map(p => V.mad(at(p[0], p[1]), n, f(p[1]))), { bev });
  const t = [[u0, a], [u1, a], [u1, b], [u0, b]].map(p => V.mad(at(p[0], p[1]), n, f(p[1]))); t.n = normalOf(t); const mu = bev * 1.3 / V.dist(t[0], t[1]), mv = bev * 1.3 / V.dist(t[0], t[3]), cx = poly.reduce((s, p) => s + p[0], 0) / poly.length, cy = poly.reduce((s, p) => s + p[1], 0) / poly.length;
  const loc = poly.map(p => [(p[0] - u0) / (u1 - u0), (p[1] - a) / (b - a)]), c = [(cx - u0) / (u1 - u0), (cy - a) / (b - a)], clip = loc.map(p => [p[0] + Math.sign(c[0] - p[0]) * Math.min(mu, Math.abs(c[0] - p[0])), p[1] + Math.sign(c[1] - p[1]) * Math.min(mv, Math.abs(c[1] - p[1]))]);
  if (o.cover) k.cover(t, { clip, ...o.cover, mats: o.mat === PAINT2 ? [[PAINT2, 9], [PAINT, 1]] : o.cover.mats }); return t;
}
// scale with a pointed front edge, for rings of overlapping armour
const scale = (k, q, hAft, hFore, o = {}) => { const e = o.edge ?? .03, tip = o.tip ?? .2, a = o.v0 ?? 0, b = o.v1 ?? 1.05; return slate(k, q, [[e, a], [1 - e, a], [1 - e, b - tip], [.5 + (o.skew ?? 0), b], [e, b - tip]], hAft, hFore, o); };
// irregular row of small amber slits across the aft edge of a slate
const slits = (k, a, b, n, dir, h, lo = .02, hi = .07) => { k.part(7, LAMP); k.vr = 46; const L = V.dist(a, b); for (let u = .06; u < .9; u += k.rnd(.05, .2)) { const l = k.rnd(lo, hi), p = V.lerp(a, b, u), q = V.lerp(a, b, Math.min(u + l, .97)); const w = [p, q, V.mad(q, n, h), V.mad(p, n, h)].map(x => V.mad(x, dir, .25)); V.dot(normalOf(w), dir) > 0 ? k.poly(w) : k.poly(w.reverse()); } k.vr = 0; };
function maul(k) {
  const D = [[PAINT, 12], [PAINT2, 2]], { calm, mid, dense } = styles(1.25, D), plate = { ...calm, size: [15, 48], h: [.5, 1.7], bev: .3, notch: .35, sub: { ...calm.sub, p: .3 } }, hidden = { ...dense, size: [9, 30], sub: null, hs: .45, types: [['box', 6], ['plate', 6], ['slabs', 3], ['vent', 1], ['none', 3]] };
  // ten-sided section, 0 lower bevel, 1 flank, 2 shoulder, 3 top … 8 bottom, 9 chin (mirrored 4–7)
  const P = (w, h, y = 0) => shift([[w * .72, -h * .72], [w, -h * .22], [w * .93, h * .44], [w * .56, h * .86], [-w * .56, h * .86], [-w * .93, h * .44], [-w, -h * .22], [-w * .72, -h * .72], [-w * .26, -h], [w * .26, -h]], 0, y);
  const isL = i => i > 3 && i < 8, mir = (i, p) => isL(i) ? p.map(a => [1 - a[0], a[1]]).reverse() : p;   // keep slates symmetric port/starboard
  const slitRow = (q, u0, v0, u1, v1, h, w) => { const f = uvAt(q); slits(k, V.mad(f(u0, v0), q.n, h), V.mad(f(u1, v1), q.n, h), q.n, [0, 0, -1], w); };
  /* a mass = one hull section dressed with raked slates. rows: list of [v0, v1, h0, h1, material] for flanks; `lean` rakes the joints */
  const mass = (p0, p1, z0, z1, lean, flank, other, hBase) => segment(k, p0, p1, z0, z1, (q, i) => {
    if (i === 3) { k.cover(q, { ...dense, size: [4, 13] }); k.runs_(sub(q, .08, 0, .42, 1), 4, 1.5); k.runs_(sub(q, .58, 0, .92, 1), 4, 1.5); return; } k.cover(q, hidden);
    if (i === 1 || i === 5) for (const [v0, v1, h0, h1, m] of flank) { const p = mir(i, [[-.18, v0 + lean], [1.14, v0], [1.14, v1 - .06], [.8, v1], [-.18, v1 - lean * .4]]); slate(k, q, p, h0, h1, { bev: 1.6, mat: m, under: 9, cover: { ...plate, size: [18, 58] } }); slitRow(q, .1, v0 + lean * .8, .9, v0 + lean * .1, h0 * .35, 1.3); }
    else for (const [v0, v1] of i === 2 || i === 4 ? other[0] : i === 0 || i === 6 ? other[1] : other[2]) { const r = i === 2 || i === 4 ? -lean * .6 : lean * .5, h = hBase * k.rnd(.8, 1.15); slate(k, q, mir(i, [[.03, v0 + Math.max(r, 0)], [.97, v0 + Math.max(-r, 0)], [.97, v1 - Math.max(r, 0)], [.5, v1 + .01], [.03, v1 - Math.max(-r, 0)]]), h, 3.5, { mat: k.r() < .25 ? PAINT2 : PAINT, cover: plate }); slitRow(q, .1, v0, .9, v0, 5, 1.1); }
  });
  const aft = P(90, 112), cit = P(100, 122);
  mass(P(80, 100), aft, -566, -352, -.10, [[.02, .52, 22, 9, PAINT], [.48, .98, 24, 8, PAINT2]], [[[.02, .46], [.50, .97]], [[.02, .55], [.58, .97]], [[.02, .97]]], 14);
  mass(cit, P(99, 120), -286, 196, .075, [[.0, .335, 27, 9, PAINT], [.29, .70, 31, 10, PAINT], [.655, .985, 25, 8, PAINT2]], [[[0, .235], [.25, .47], [.49, .73], [.75, .99]], [[.0, .31], [.34, .61], [.63, .985]], [[.02, .28], [.31, .66], [.70, .97]]], 15);
  // waist and neck: structure laid bare between the armoured masses
  for (const [z0, z1, p] of [[-352, -286, P(66, 88)], [196, 250, P(70, 88)]]) { segment(k, p, p, z0, z1, (q, i) => { k.cover(q, { ...dense, size: [3.2, 11] }); k.runs_(sub(q, .06, 0, .94, 1), 5, 1.5); }); const m = (z0 + z1) / 2; k.glow([76, 0, m], [15, 6, 1.6], 70); k.glow([-76, 0, m], [15, 6, 1.6], 70); k.both(() => { for (const y of [-34, 8, 46]) { k.part(20, y === 8 ? PAINT2 : STEEL); k.bar([82 - Math.abs(y) * .25, y, z0 - 8], [82 - Math.abs(y) * .25, y, z1 + 8], 5, 9); } k.part(4, LAMP); k.vr = 60; for (let i = 0; i < 5; i++) { const y = k.rnd(-50, 50), z = k.rnd(z0 + 6, z1 - 14); k.poly([[72.5, y, z], [72.5, y + 1.6, z], [72.5, y + 1.6, z + k.rnd(4, 10)], [72.5, y, z + 6]]); } k.vr = 0; }); }
  // stepped dorsal armour over the citadel, belly keel plates
  { const q = Object.assign([[56, 104, -286], [-56, 104, -286], [-55, 103, 196], [55, 103, 196]], { n: UP }); for (const [v0, v1, h] of [[.50, .64, 10], [.66, .80, 8], [.82, .985, 9]]) { slate(k, q, [[.04, v0], [.96, v0], [.96, v1 - .025], [.7, v1], [.3, v1], [.04, v1 - .025]], h, 3, { under: 2, cover: plate }); slitRow(q, .1, v0, .9, v0, 3, .9); } }
  { const q = Object.assign([[-26, -122, -286], [26, -122, -286], [26, -120, 196], [-26, -120, 196]], { n: [0, -1, 0] }); for (const [v0, v1] of [[.02, .2], [.42, .60], [.62, .80]]) slate(k, q, [[-.1, v0], [1.1, v0], [1.1, v1 - .03], [.5, v1], [-.1, v1 - .03]], 9, 3, { under: 2, cover: plate }); }
  /* split prow: two cleaver blades of unequal length around the main cannon */
  const b0 = [[31, -86], [70, -74], [94, -26], [91, 42], [66, 78], [31, 84]], b1 = [[36, -82], [68, -68], [88, -22], [85, 36], [63, 64], [36, 68]], b2 = [[41, -58], [60, -48], [75, -14], [73, 26], [58, 45], [41, 49]];
  for (const [side, L] of [[1, 1], [-1, .80]]) { const go = () => { const zm = 235 + 190 * L, zt = 235 + 372 * L, A = b0.map(p => [...p, 226]), B = b1.map(p => [...p, zm + p[1] * .10]), C = b2.map(p => [...p, zt + p[1] * .62]);
    for (const [pa, pb, j] of [[A, B, 0], [B, C, 1]]) { k.part(60, MACH); const b = k.prism(pa, pb, { bev: 1.4 }); b.side.forEach((q, i) => {
      if (i === 5) { k.cover(q, { ...dense, size: [3, 10] }); k.runs_(sub(q, .15, 0, .85, 1), 6, 1.2); k.part(8, LAMP); k.vr = 60; for (let v = .04; v < .9; v += k.rnd(.06, .16)) k.stud(sub(q, .40, v, .415, v + k.rnd(.03, .1)), q.n, 1.6, .1, false); k.vr = 0; return; } k.cover(q, hidden);
      const r = i === 1 ? .12 : i === 0 ? .05 : i === 2 ? -.12 : 0, h = (i === 1 || i === 2 ? 15 : 9) * (j ? .75 : 1); for (const [v0, v1] of j || i > 2 ? [[0, .985]] : [[0, .52], [.5, .985]]) slate(k, q, [[-.03, v0 + Math.max(0, r)], [1.03, v0 + Math.max(0, -r)], [1.03, v1 - Math.max(0, r)], [-.03, v1 - Math.max(0, -r)]], h, 2.5, { bev: 1.1, under: 4, mat: i === 1 && j ? PAINT2 : PAINT, cover: plate }); if (i < 3) slitRow(q, .08, .02 + Math.max(0, r), .92, .02 + Math.max(0, -r), h * .3, 1); });
      if (j) { k.cover(sub([b.cap1[0], b.cap1[1], b.cap1[4], b.cap1[5]], .1, .06, .9, .94), { ...dense, size: [2.4, 8] }); } }
    k.lamp([56, 46, zt + 32], [1, .35, .1], 1, .7); }; side > 0 ? go() : k.mirror(go); }
  k.move(0, -6, 0, () => { k.part(40, STEEL); k.lathe([[0, 236], [15, 236], [15, 455, 1], [17.5, 458], [17.5, 494], [15.5, 497], [10, 497], [9, 430], [0, 430]], 26); for (let z = 262, i = 0; z < 450; z += k.rnd(14, 24), i++) { k.part(8, i % 2 ? HEAT : MACH); const w = k.rnd(3, 6); k.lathe([[15, z - w], [21, z - w + 1, 1], [22, z - w + 2], [22, z + w - 2, 1], [21, z + w - 1], [15, z + w]], 22); } k.part(9, BLACK); k.lathe([[9.2, 430], [0, 430]].reverse(), 20); });
  for (const z of [285, 345, 400, 448]) { k.part(16, PAINT2); k.bar([-48, -6, z], [48, -6, z], 6, 10, [0, 0, 1]); if (z < 440) k.bar([-46, 40, z - 20], [46, 40, z - 20], 4, 6, [0, 0, 1]); } k.cover([[-32, -70, 250.5], [32, -70, 250.5], [32, 66, 250.5], [-32, 66, 250.5]], { ...dense, size: [4, 12] });
  for (const z of [275, 330, 385, 440]) k.glow([0, 24, z], [26, 11, 3], 100);
  /* drive section */
  k.move(0, 0, -567, () => k.cover([[-56, -60, 0], [-56, 74, 0], [56, 74, 0], [56, -60, 0]], { ...dense, size: [4, 13] })); for (const x of [40, -40]) k.glow([x, 0, -582], [14, 5.5, 1.5], 80);
  for (const [x, y, r, z] of [[0, 46, 37, -624], [0, -46, 37, -612], [76, 6, 20, -592], [-76, 6, 20, -592], [62, -58, 15, -584], [-62, -58, 15, -584]]) k.move(x, y, 0, () => { const h0 = ngon(6, r * 1.42, TAU / 12), h1 = ngon(6, r * 1.62, TAU / 12); segment(k, h0, h1, z + r * .5, z + r * 2.6, (q, i) => k.r() < .75 ? scale(k, q, r * .16, r * .05, { tip: .2, edge: .05, under: 2, bev: .5, cover: { ...plate, size: [5, 18] } }) : k.cover(q, { ...dense, size: [2, 7] })); k.move(0, 0, z, () => nozzle(k, r, r * 1.3, { petals: 12, vanes: 7 })); k.engine([0, 0, z], r); });
  /* dorsal citadel: raked casemate with slit windows, sensor blades */
  const tower = (poly, x0, x1, wins) => { k.part(40, PAINT); const cm = sideCut(k, poly, x0, x1, { bev: 1.4 }); cm.side.forEach((q, i) => i && slate(k, q, [[.04, .02], [.96, .02], [.96, .94], [.5, .98], [.04, .94]], 4, 2, { under: 2, bev: .6, mat: i === 1 ? PAINT2 : PAINT, cover: { ...plate, size: [7, 22] } })); for (const s of [1, -1]) { const x = s > 0 ? x1 : x0; for (const [z0, z1, y] of wins) k.windows([[x, y, s > 0 ? z1 : z0], [x, y, s > 0 ? z0 : z1], [x, y + 3.4, s > 0 ? z0 : z1], [x, y + 3.4, s > 0 ? z1 : z0]], false, { out: .3 }); } };
  tower([[-290, 98], [-60, 98], [-116, 128], [-262, 128]], -40, 40, [[-250, -196, 118], [-180, -130, 118], [-240, -170, 108]]); tower([[-280, 126], [-128, 126], [-168, 156], [-258, 162]], -26, 22, [[-246, -200, 148], [-190, -168, 146], [-230, -160, 137]]);
  [[-262, -6, 124, 3.4], [-236, 12, 84, 2.6], [-238, -18, 98, 2.6], [-206, 0, 60, 2.2]].forEach(([z, x, h, t]) => { k.part(12, PAINT2); sideCut(k, [[z - 13, 150], [z + 15, 150], [z - h * .30 + 3, 154 + h], [z - h * .34, 154 + h]], x - t, x + t, { bev: .7 }); k.lamp([x, 155 + h, z - h * .33], [1, .16, .05], 2, .7); });
  for (const [z, h] of [[-440, 60], [-400, 44], [20, 34], [66, 40], [112, 34]]) { k.part(12, PAINT2); sideCut(k, [[z - 14, 98], [z + 14, 98], [z - 20, 104 + h], [z - 27, 104 + h]], -1.8, 1.8, { bev: .5 }); }
  /* ventral keel blade and launch cells */
  k.part(40, PAINT); const kb = sideCut(k, [[-250, -116], [-170, -188], [-80, -196], [90, -132], [110, -116]], -7, 7, { bev: 1.8 }); kb.side.forEach((q, i) => i < 3 && k.cover(sub(q, .1, .02, .9, .98), { ...dense, size: [3, 9], hs: .4 }));
  k.both(() => { for (let i = 0; i < 6; i++) for (let j = 0; j < 3; j++) k.move(36 + j * 10, -112 + j * 7.2, -262 + i * 11, () => k.rotZ(.62, () => { k.part(5, PAINT2); k.box(0, 0, 0, 4.2, 6, 4.6, .5); k.part(3, BLACK); k.box(0, -6, 0, 3, .15, 3.4, .05); })); });
  /* turrets on barbettes: shoulders and lower bevels; close-in guns */
  const at = z => z < -340 ? aft : cit, spot = (z, i, t, h) => { const p = at(z), a = p[i], b = p[(i + 1) % 10], n = V.norm([b[1] - a[1], a[0] - b[0], 0]); return [V.mad([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z], n, h), n]; };
  for (const [z, i, sc] of [[-232, 2, 1.15], [-232, 4, 1.15], [-118, 2, 1.15], [-118, 4, 1.15], [0, 2, 1.15], [0, 4, 1.15], [116, 2, 1.15], [116, 4, 1.15], [-440, 2, 1.1], [-440, 4, 1.1], [-190, 0, 1], [-190, 6, 1], [60, 0, 1], [60, 6, 1]]) { const [q, n] = spot(z, i, .5, 15); k.frame(q, V.cross(n, [0, 0, 1]), n, [0, 0, 1], () => k.up(() => { k.part(14, PAINT2); k.lathe([[15, -16], [15, 1.5, 1], [13.6, 3], [11.5, 3], [11.5, 5], [0, 5]], 24); })); k.turret('heavyB', V.mad(q, n, 5), n, sc, 0); }
  for (const [z, i, h] of [[-420, 1, 16], [-250, 1, 24], [-110, 1, 22], [60, 1, 18], [-430, 5, 16], [-240, 5, 24], [-80, 5, 22], [90, 5, 16], [-10, 3, 6], [150, 3, 6], [-150, 9, 10], [40, 7, 10], [-240, 8, 8], [90, 8, 8]]) { const [c, n] = spot(z, i, k.rnd(.3, .7), h); k.frame(c, V.cross(n, [0, 0, 1]), n, [0, 0, 1], () => k.up(() => { k.part(5, PAINT2); k.lathe([[4.6, -8], [4.6, 1, 1], [4, 1.6], [0, 1.6]], 14); })); k.turret('pd', V.mad(c, n, 1.6), n, 1.5, k.r() * 6); }
  return { length: 1270, radius: 670 };
}

/* ───────────── talon — knife-shaped destroyer, ~450 m ───────────── */
function talon(k) {
  const D = [[PAINT, 12], [PAINT2, 2]], { calm, mid, dense } = styles(.7, D), P = (w, h, y = 0) => shift([[w, -h * .22], [w * .74, h * .52], [w * .2, h], [-w * .2, h], [-w * .74, h * .52], [-w, -h * .22], [-w * .22, -h], [w * .22, -h]], 0, y), plate = { ...calm, size: [8, 26], h: [.25, .8], bev: .16, notch: .3 };
  const st = [[-182, P(13, 23)], [-96, P(19, 34)], [-8, P(19.5, 35, -1)], [84, P(15, 29, -3)], [168, P(8.4, 19, -7)], [236, P(2.2, 6.5, -12)]];
  for (let j = 0; j + 1 < st.length; j++) segment(k, st[j][1], st[j + 1][1], st[j][0], st[j + 1][0], (q, i) => { if (i === 2 || i === 6) return void (j < 3 ? (k.cover(q, { ...dense, size: [1.6, 5] }), k.runs_(q, 2, .6)) : 0); const n = j > 3 ? 1 : 1;
    if ((i === 0 || i === 4) && j < 3) { scale(k, sub(q, i ? .16 : 0, 0, i ? 1 : .84, 1), 6.5, 1.2, { tip: .2, skew: .1, under: 2, bev: .5, cover: plate }); const t = i ? sub(q, 0, 0, .14, 1) : sub(q, .86, 0, 1, 1); k.cover(t, { ...dense, size: [1.2, 4] }); k.runs_(t, 2, .45); k.part(5, LAMP); k.vr = 44; for (let v = .05; v < .94; v += k.rnd(.05, .13)) k.stud(sub(t, .4, v, .6, v + k.rnd(.02, .05)), q.n, .8, .05, false); k.vr = 0; }
    else scale(k, q, j === 4 ? 2.6 : 5.5, j === 4 ? .3 : 1.2, { tip: .22, skew: i % 4 === 1 ? .2 : -.1, under: 1.5, bev: .45, edge: .02, cover: plate }); }, MACH, .5);
  /* ventral cleaver, dorsal ridge blades */
  k.part(30, PAINT); const cl = sideCut(k, [[-118, -30], [-64, -80], [-6, -86], [30, -70], [78, -28]], -3, 3, { bev: 1.1 }); for (const c of [cl.cap0, cl.cap1]) { const s = c === cl.cap1 ? 3 : -3, q = [[s, -72, -50], [s, -34, -92], [s, -34, 60], [s, -72, 6]]; k.cover(s > 0 ? q : [q[1], q[0], q[3], q[2]], { ...plate, size: [6, 18] }); } k.part(10, STEEL); sideCut(k, [[-66, -81], [-6, -87.5], [30, -71.5], [30, -70], [-6, -85.5], [-64, -79.5]], -1.1, 1.1, { bev: .3 });
  for (const [z, h, l, x] of [[-150, 46, 40, 0], [-104, 30, 30, 3], [-62, 20, 24, -3]]) { k.part(14, PAINT2); sideCut(k, [[z - l * .5, 26], [z + l * .5, 28], [z - l * .35, 34 + h], [z - l * .6, 34 + h]], x - 1.4, x + 1.4, { bev: .45 }); } k.lamp([0, 81, -170], [1, .16, .05], 2, .45);
  /* three outrigger engines at uneven angles */
  for (const [a, R, z] of [[1.72, 47, -206], [-.42, 44, -196], [3.62, 44, -196]]) { const x = Math.cos(a) * R, y = Math.sin(a) * R; k.part(14, PAINT2); for (const zz of [-150, -118]) { k.bar([x * .2, y * .2, zz + 8], [x * .92, y * .92, zz], 7, 13, [0, 0, 1]); }
    k.move(x, y, 0, () => k.rotZ(a, () => { const h0 = ngon(6, 12.4), h1 = ngon(6, 14.5), h2 = ngon(6, 5); segment(k, h0, h1, z + 8, z + 58, (q, i) => scale(k, q, 2.2, .6, { tip: .2, edge: .05, under: .8, bev: .25, cover: { ...plate, size: [3, 10] } }), MACH, .4); segment(k, h1, h2, z + 58, z + 112, (q, i) => scale(k, q, 1.6, .2, { tip: .08, edge: .03, under: .8, bev: .25, cover: { ...plate, size: [4, 12] } }), MACH, .4); k.move(0, 0, z, () => nozzle(k, 10.5, 15, { petals: 10, vanes: 5 })); k.engine([0, 0, z], 10.5); })); }
  k.move(0, 0, -184, () => { k.cover([[-9, -17, 0], [-9, 17, 0], [9, 17, 0], [9, -17, 0]], { ...dense, size: [1.4, 4.5] }); for (const y of [9.5, -9.5]) k.move(0, y, -6, () => { nozzle(k, 6.6, 9, { petals: 10, vanes: 5 }); k.engine([0, 0, 0], 6.6); }); });
  /* guns */
  for (const [y, z, n, s] of [[34.4, 6, UP, .62], [30, 58, UP, .62], [-33.5, 104, [0, -1, 0], .55]]) { k.frame([0, y, z], n[1] > 0 ? [-1, 0, 0] : [1, 0, 0], n, [0, 0, 1], () => k.up(() => { k.part(7, PAINT2); k.lathe([[8.4, -9], [8.4, .8, 1], [7.6, 1.6], [0, 1.6]], 20); })); k.turret('heavyB', V.mad([0, y, z], n, 1.6), n, s, 0); }
  k.both(s => { const n = V.norm([.93, .36, 0]); for (const z of [-60, 30]) { k.frame([20, 10, z], V.cross(n, [0, 0, 1]), n, [0, 0, 1], () => k.up(() => { k.part(6, PAINT2); k.lathe([[7, -6], [7, 3.4, 1], [6.2, 4.2], [0, 4.2]], 18); })); k.turret('heavyB', V.mad([20, 10, z], n, 4.2), n, .5, 0); } k.turret('pd', [21, -12, 60], [1, 0, 0], .9, 1); k.turret('pd', [22, -14, -120], [1, 0, 0], .9, 4); });
  k.lamp([0, -12, 238], [1, .4, .12], 1, .4); return { length: 455, radius: 250 };
}

/* ───────────── kestrel — single-seat interceptor, ~16 m ───────────── */
function kestrel(k) {
  const { calm, mid, dense } = styles(.045), skin = { ...calm, h: [.006, .022], bev: .008, gap: .016, types: [['plate', 7], ['none', 5], ['hatch', 1]], sub: { ...calm.sub, p: .2, h: [.005, .012] } }, P = (w, h, t = .6, y = 0) => shift([[w, -h * .34], [w * .94, h * .34], [w * t, h], [-w * t, h], [-w * .94, h * .34], [-w, -h * .34], [-w * .6, -h * .86], [w * .6, -h * .86]], 0, y);
  /* short fuselage with a drooping chisel nose */
  k.hull([[-5.7, P(.84, .68, .62, .02)], [-3.7, P(1.08, .96, .6, .04)], [-.5, P(1.16, 1.03, .56, .05)], [2.1, P(1.06, .92, .52, -.01)], [4.3, P(.88, .64, .55, -.16)], [5.9, P(.64, .38, .6, -.31)], [6.6, P(.50, .22, .6, -.38)]], { size: 1.6, bev: .06, gap: .012, core: .95, coreMat: MACH, face: (q, i, j) => { if (i === 2 && j >= 0 && j <= 2) { k.cover(sub(q, .08, .02, .92, .98), { ...dense, size: [.10, .34], hs: .8 }); k.runs_(sub(q, .1, 0, .9, 1), 4, .022); } else if (i === 2 && j === 3) return; else k.cover(sub(q, .03, .01, .97, .99), skin); }, cap: (q, e) => e && k.cover(sub([q[7], q[0], q[1], q[6]], .1, .1, .9, .9), { ...dense, size: [.08, .25], hs: .5 }) });
  /* canopy: glazed facets in a heavy frame */
  const C = (w, h, y) => [[w, y - .14], [w * .95, y + h * .45], [w * .5, y + h], [-w * .5, y + h], [-w * .95, y + h * .45], [-w, y - .14]]; k.hull([[1.0, C(.52, .32, .86)], [2.05, C(.58, .62, .80)], [3.5, C(.54, .56, .60)], [5.15, C(.34, .12, .22)]], { size: 1.6, bev: .035, gap: .024, core: .965, coreMat: PAINT2, mat: GLASS });
  k.part(.5, PAINT2); for (const [z, w, h, y] of [[2.05, .59, .635, .805], [3.5, .55, .575, .605]]) { const c = C(w, h, y); for (let i = 0; i < 5; i++) k.bar([...c[i], z], [...c[i + 1], z], .055, .04); }
  k.part(.8, PAINT); k.block(C(.55, .35, .84), C(.55, .35, .84), .30, 1.02, { bev: .05 }); k.part(.5, MACH); k.box(0, 1.24, .1, .2, .1, .35, .03);
  /* cheek modules: cannon above, intake below */
  k.both(() => { const R = (x0, x1, y0, y1) => [[x1, y0 + .14], [x1, y1 - .2], [x1 - .2, y1], [x0, y1], [x0, y0], [x1 - .14, y0]]; k.hull([[-4.6, R(.92, 1.40, -.44, .38)], [-2.0, R(.95, 1.74, -.62, .50)], [1.2, R(.92, 1.76, -.62, .46)], [2.5, R(.86, 1.56, -.50, .34)]], { size: 1.4, bev: .055, gap: .01, face: (q, i) => i < 3 && k.cover(sub(q, .04, .02, .96, .98), skin) }); k.part(1, BLACK); k.block(R(.98, 1.48, -.42, -.10), R(.98, 1.48, -.42, -.10), 2.42, 2.515, { bev: .01 }); k.part(.3, STEEL); for (let i = 0; i < 4; i++) k.bar([1.0 + i * .13, -.40, 2.53], [1.0 + i * .13, -.12, 2.53], .02, .05, [0, 0, 1]);
    k.part(.6, MACH); k.box(1.28, .14, 2.62, .17, .13, .2, .04); k.part(.5, STEEL); for (const x of [1.2, 1.37]) k.move(x, .14, 0, () => k.lathe([[.055, 2.7], [.055, 3.3], [.04, 3.36], [.037, 4.5], [.058, 4.53, 1], [.058, 4.85], [.028, 4.85]], 9));
    k.part(.4, MACH); k.cover([[1.755, -.36, -1.2], [1.755, .2, -1.2], [1.765, .2, .6], [1.765, -.36, .6]], { ...dense, size: [.08, .28], hs: .4 }); });
  /* stubby wings carrying the big vectoring pods at their tips */
  k.both(s => k.move(1.4, .02, 0, () => k.rotZ(-.10, () => {
    const w = (x0, x1, m, t) => { const f = (x, a, b) => a + (b - a) * x / 2.0, z0 = x => f(x, -4.7, -4.9), z1 = x => f(x, -.1, -1.5); k.part(1.4, m); const b = planCut(k, [[z0(x0), x0], [z1(x0), x0], [z1(x1), x1], [z0(x1), x1]], -t, t, { bev: .06 }); if (m === PAINT) { k.cover(b.top, skin); k.cover(b.bottom, skin); } }; w(-.1, .86, PAINT, .17); w(.88, 1.12, STRIPE, .158); w(1.14, 1.2, PAINT2, .154); w(1.22, 1.72, PAINT, .15);
    k.part(.8, MACH); k.box(.75, -.02, -4.86, .7, .07, .13, .02); for (const x of [.62]) { k.part(.4, MACH); k.box(x, -.24, -2.8, .04, .1, .8, .01); k.part(.6, PAINT); k.move(x, -.42, -2.7, () => { k.lathe([[0, -1.35], [.09, -1.35], [.11, -1.2], [.11, .95, 1], [.08, 1.2], [.03, 1.42], [0, 1.46]], 12); k.part(.3, PAINT2); for (let a = 0; a < 4; a++) k.rotZ(a * TAU / 4 + .78, () => { k.bar([.1, 0, -1.22], [.29, 0, -1.28], .012, .22, [0, 0, 1]); k.bar([.1, 0, .2], [.22, 0, .12], .012, .16, [0, 0, 1]); }); k.part(.3, STRIPE); k.lathe([[.113, .5], [.113, .62]], 12); }); }
    k.move(2.32, .02, 0, () => { const o = r => oct(r * .92, r, r * .46); k.part(1, PAINT2); k.box(-.62, 0, -3.1, .16, .34, 1.25, .08);
      k.hull([[-5.6, o(.64)], [-4.3, o(.80)], [-2.1, o(.82)], [-.7, o(.62)], [-.25, o(.36)]], { size: 1.3, bev: .055, gap: .012, face: (q, i, j) => k.cover(sub(q, .05, .02, .95, .98), (i === 1 || i === 6) && j === 1 ? { ...dense, size: [.08, .28], hs: .6 } : skin) });
      k.part(.7, BLACK); k.move(0, 0, -.25, () => k.lathe([[.27, .01], [.2, .1], [0, .13]], 16)); k.part(.4, STEEL); k.move(0, 0, -.25, () => k.lathe([[.27, 0], [.30, .05, 1], [.27, .1], [.25, .02]], 16));
      k.part(.5, STEEL); k.move(0, 0, -5.74, () => k.lathe([[.70, -.10], [.70, .10], [.58, .10], [.58, -.10], [.70, -.10]], 28)); for (const a of [0, Math.PI]) k.rotZ(a, () => { k.part(.4, MACH); k.box(.70, 0, -5.9, .07, .15, .38, .02); }); k.move(0, 0, -6.75, () => nozzle(k, .62, 1.05, { seg: 28, petals: 15, vanes: 7 })); k.engine([0, 0, -6.75], .62);
      for (const [a, h, c] of [[-.30, 1.15, PAINT], [Math.PI + .25, .62, PAINT2]]) k.rotZ(a, () => { k.part(1.1, c); sideCut(k, [[-5.5, .72], [-3.6, .76], [-4.75, .76 + h], [-5.75, .80 + h]], -.045, .045, { bev: .03 }); if (c === PAINT) { k.part(.6, STRIPE); sideCut(k, [[-5.66, 1.42], [-4.46, 1.42], [-4.6, 1.58], [-5.7, 1.58]], -.049, .049, { bev: .01 }); k.part(.3, MACH); k.box(0, 1.95, -5.3, .05, .05, .42, .015); } });
      k.lamp([.80, 0, -2.2], s > 0 ? [1, .1, .05] : [.1, 1, .25], 0, .055); }); })));
  /* twin core engines, probes, lamps */
  k.both(() => k.move(.42, .04, 0, () => { k.part(.8, MACH); k.cyl(.40, -5.95, -5.6, 18, .04); k.move(0, 0, -6.45, () => nozzle(k, .35, .62, { seg: 22, petals: 11, vanes: 5 })); k.engine([0, 0, -6.45], .35); }));
  k.part(.9, PAINT2); sideCut(k, [[-5.4, .6], [-3.0, .95], [-4.9, 1.5], [-5.6, 1.52]], -.04, .04, { bev: .03 }); k.part(.8, PAINT); sideCut(k, [[-4.6, -1.42], [-3.7, -1.38], [-2.2, -.7], [-4.8, -.7]], -.05, .05, { bev: .03 });
  k.part(.3, STEEL); k.bar([.2, -.36, 6.5], [.2, -.36, 7.5], .028); k.bar([.2, -.36, 6.5], [.2, -.36, 6.9], .05); k.bar([-.3, -.05, 5.7], [-.45, .16, 5.9], .015); k.part(.5, BLACK); k.move(0, -.74, 5.0, () => k.lathe([[0, -.2], [.14, -.14], [.19, 0], [.14, .14], [0, .2]], 14)); k.part(.4, MACH); k.box(0, -.58, 5.0, .16, .08, .24, .03);
  for (const [x, y, z, n] of [[.52, .22, 5.2, UP], [-.52, .22, 5.2, UP], [.9, -.70, 2.0, [0, -1, 0]], [-.9, -.70, 2.0, [0, -1, 0]]]) rcs(k, [x, y, z], n[1] > 0 ? [-1, 0, 0] : [1, 0, 0], n, [0, 0, 1], .085);
  k.lamp([0, 1.36, .1], [1, 1, 1], 1, .05); k.lamp([0, -1.45, -4.1], [1, .1, .05], 2, .05); return { length: 15, radius: 9 };
}

/* ───────────── shrike — asymmetric drone fighter, ~14 m ───────────── */
function shrike(k) {
  const D = [[PAINT, 10], [PAINT2, 4]], { calm, mid, dense } = styles(.045, D), skin = { ...calm, size: [.35, 1.4], h: [.006, .03], bev: .009, gap: .02, notch: .35, types: [['plate', 10], ['none', 4]], sub: { ...calm.sub, p: .15 } };
  const P = (w, h, x = 0, y = 0) => shift([[w, -h * .12], [w * .52, h * .9], [-w * .18, h], [-w * .9, h * .16], [-w * .5, -h * .74], [w * .42, -h * .92]], x, y);
  k.hull([[-5.4, P(.62, .60)], [-3.4, P(.88, .86)], [-.4, P(.92, .84, 0, -.02)], [2.4, P(.62, .56, 0, -.07)], [4.9, P(.34, .32, .02, -.14)], [7.1, P(.05, .06, .05, -.22)]], { size: 1.5, bev: .05, gap: .02, core: .93, face: (q, i, j) => { if ((i === 2 && j < 3) || (i === 4 && j === 1)) { k.cover(sub(q, .08, .02, .92, .98), { ...dense, size: [.1, .34], hs: .7 }); k.runs_(sub(q, .1, 0, .9, 1), 3, .024); } else if (j < 4) k.cover(sub(q, .03, .01, .97, .99), skin); } });
  // armour scales over the shoulders
  for (const [z0, z1, h] of [[-4.9, -2.1, .10], [-2.2, .9, .10], [.7, 3.2, .07]]) { const a = P(.9, .85), b = P(.72, .66, 0, -.05), t = z => a.map((p, i) => [p[0] + (b[i][0] - p[0]) * (z + 4.9) / 8.1, p[1] + (b[i][1] - p[1]) * (z + 4.9) / 8.1, z]); for (const i of [0, 1]) { const A = t(z0), B = t(z1), q = [A[i], A[i + 1], B[i + 1], B[i]]; scale(k, q, h * 1.5, h * .25, { tip: .3, edge: .05, under: .05, bev: .025, lod: 1, skew: .1, cover: { ...skin, size: [.4, 1.2] } }); } }
  /* port side: long forward-swept blade */
  k.move(.55, -.02, 0, () => k.rotZ(.10, () => { const w = (p, m, t, c) => { k.part(1.4, m); const b = planCut(k, p, -t, t, { bev: .04 }); if (c) { k.cover(b.top, skin); k.cover(b.bottom, skin); } }; w([[-4.3, 0], [.9, 0], [1.5, 1.45], [-2.7, 1.45]], PAINT, .13, 1); w([[-2.66, 1.48], [1.52, 1.48], [1.74, 1.74], [-2.2, 1.74]], STRIPE, .115); w([[-2.16, 1.77], [1.76, 1.77], [5.3, 3.35], [3.5, 3.42]], PAINT, .10, 1); k.part(.7, STEEL); k.bar([1.6, 0, 1.55], [3.36, 0, 5.35], .05, .03); k.part(.8, MACH); k.box(1.5, -.2, -.2, .16, .11, 1.3, .04); k.part(.5, STEEL); k.move(1.5, -.22, 0, () => k.lathe([[.06, 1.0], [.05, 2.9], [.075, 2.92, 1], [.075, 3.2], [.03, 3.2]], 9)); k.lamp([3.42, 0, 5.1], [1, .2, .05], 0, .05); }));
  /* starboard: outrigger engine balanced by a short counter-blade */
  k.mirror(() => { k.part(1, PAINT2); planCut(k, [[-4.4, .5], [-2.3, .5], [-2.6, 1.5], [-4.5, 1.5]], -.11, .07, { bev: .04 }); k.move(1.78, -.08, 0, () => { k.hull([[-5.3, ngon(6, .52)], [-4.0, ngon(6, .62)], [-2.1, ngon(6, .54)], [-.7, ngon(6, .12)]], { size: 1.2, bev: .05, gap: .02, face: (q, i, j) => i === 2 && j === 1 ? k.cover(sub(q, .06, .02, .94, .98), { ...dense, size: [.08, .25], hs: .6 }) : k.cover(sub(q, .05, .02, .95, .98), skin) }); k.move(0, 0, -6.2, () => nozzle(k, .46, .85, { seg: 24, petals: 9, vanes: 5 })); k.engine([0, 0, -6.2], .46); k.part(1, PAINT); planCut(k, [[-3.6, .45], [-1.9, .45], [-3.5, 1.35], [-4.3, 1.35]], -.05, .05, { bev: .03 }); }); });
  k.move(0, 0, -6.35, () => nozzle(k, .42, .95, { seg: 24, petals: 9, vanes: 5 })); k.engine([0, 0, -6.35], .42);
  k.part(1.2, PAINT2); sideCut(k, [[-5.6, .5], [-3.6, .7], [-5.2, 1.75], [-5.9, 1.8]], -.05, .04, { bev: .03 }); sideCut(k, [[-4.9, -1.35], [-4.2, -1.3], [-2.4, -.6], [-4.4, -.6]], .05, .13, { bev: .03 });
  /* sensor cluster on the nose instead of a cockpit */
  for (const [x, y, z, r] of [[.20, .16, 3.9, .11], [.33, .02, 4.25, .075], [.08, .21, 4.35, .06]]) k.move(x, y, z, () => k.rotX(-.35, () => { k.part(.4, STEEL); k.lathe([[r * 1.25, -r * 2], [r * 1.25, r * .7, 1], [r * 1.1, r * .9], [r, r * .9]], 14); k.part(.4, BLACK); k.lathe([[r, r * .7], [r * .7, r * .95], [0, r * 1.1]], 14); k.part(.3, LAMP); k.vr = 90; k.lathe([[r * .28, r * 1.1], [0, r * 1.14]], 8); k.vr = 0; }));
  k.lamp([0, 1.8, -5.6], [1, .25, .08], 2, .05); return { length: 14, radius: 8.5 };
}

/* ───────────── worldbreaker — 9 km superweapon ─────────────
   Bones: petal p has arm = 1+5p, outer wings 2+5p, 3+5p, inner wings 4+5p, 5+5p. Petal geometry is modelled in hinge space (z along the arm, −y = emitter side). */
const WB = { N: 8, hub: 1700, R: 560, arm: 2050, wingZ: 1840, wing: 940, w2Z: 1130, wing2: 600 };
function worldbreaker(k) {
  const D = [[PAINT, 12], [PAINT2, 4]], big = styles(6, D), sm = styles(2.4, D), wd = { ...sm.dense, size: [13, 44], hs: .9 }, plate = { ...big.calm, size: [44, 150], h: [1.5, 6], bev: 1, notch: .3, sub: { ...big.calm.sub, p: .22, size: [13, 40], h: [.7, 2.4] } };
  /* spine: box truss around energy conduits */
  k.truss(125, 105, -3750, 1450, 26, 16, { lod: 4, mat: MACH }); k.truss(60, 60, -3750, 1450, 40, 7, { lod: 3 });
  for (const [x, y, r] of [[0, 0, 30], [78, -40, 15], [-78, -40, 15], [0, 82, 15]]) { k.part(60, COND); k.lathe([[r, -3900], [r, 1700]], 12); for (let z = -3700; z < 1400; z += k.rnd(90, 210)) { k.part(14, k.r() < .5 ? MACH : STEEL); k.move(x, y, z, () => k.lathe([[r * .9, -9], [r * 1.5, -8], [r * 1.5, 8], [r * .9, 9]], 10)); } }
  for (let z = -3650; z < 1350; z += k.rnd(60, 120)) for (const [u, v, n] of [[1, 0, [1, 0, 0]], [-1, 0, [-1, 0, 0]], [0, 1, UP], [0, -1, [0, -1, 0]]]) if (k.r() < .5) { const w = k.rnd(40, 105), l = k.rnd(40, 150), q = u ? [[u * 128, -w * u, z], [u * 128, w * u, z], [u * 128, w * u, z + l], [u * 128, -w * u, z + l]] : [[w * v, v * 108, z], [-w * v, v * 108, z], [-w * v, v * 108, z + l], [w * v, v * 108, z + l]]; if (k.r() < .4) k.slab(q, 0, 0, 1, 1, k.rnd(8, 22), { cut: [9, 0, 14, 0], bev: 1.5, cover: { ...sm.calm, sub: null, size: [16, 55] } }); else k.cover(q, wd); }
  /* reactor drums: ribbed cylinders, partly armoured, none alike */
  for (const [z0, z1, r, nS, arm] of [[-3420, -2920, 430, 18, .35], [-2500, -1900, 350, 16, .15], [-1500, -1060, 510, 20, .6], [-560, 120, 400, 18, .3], [560, 1080, 480, 20, .55]]) {
    const c = (z0 + z1) / 2, a0 = k.r(); segment(k, ngon(nS, r * .8, a0), ngon(nS, r * .92, a0), z0 - 46, z0, () => 0, PAINT2, 4); segment(k, ngon(nS, r * .92, a0), ngon(nS, r * .78, a0), z1, z1 + 40, () => 0, PAINT2, 4);
    k.move(0, 0, z1 + 41, () => k.cover([[-r * .5, -r * .5, 0], [r * .5, -r * .5, 0], [r * .5, r * .5, 0], [-r * .5, r * .5, 0]], { ...sm.dense, size: [10, 40], hs: .8 }));
    segment(k, ngon(nS, r, a0), ngon(nS, r, a0), z0, z1, (q, i) => { const top = q[0][1] + q[1][1] > r * (1 - arm * 2); const L = z1 - z0; if (top) { const m = 2 + (k.r() * 2 | 0); for (let j = 0; j < m; j++) scale(k, sub(q, 0, j / m, 1, (j + 1) / m), 34 * k.rnd(.7, 1.2), 8, { edge: .02, tip: .16, under: 8, bev: 3, skew: k.rnd(-.2, .2), cover: plate }); }
      else if (i % 3 === 0) { k.cover(q, wd); k.runs_(sub(q, .1, 0, .9, 1), 4, 4); } else { for (let v = .04; v < .9;) { const l = k.rnd(.12, .3), v1 = Math.min(.96, v + l); k.r() < .75 ? k.slab(q, .05, v, .95, v1, k.rnd(6, 18), { cut: [8, 0, 8, 0], bev: 1.6, cover: { ...big.calm, sub: null, size: [26, 90], h: [1, 4], bev: .7 } }) : k.cover(sub(q, .06, v, .94, v1), wd); v = v1 + .025; } } }, MACH, 4);
    for (const z of [z0 + 30, c + k.rnd(-60, 60), z1 - 30]) { k.part(50, PAINT2); const p = ngon(nS, r + 26, a0), s = ngon(nS, r, a0); k.block(p, p, z - 13, z + 13, { bev: 3 }); if (k.r() < .7) { k.part(20, COND); const g = ngon(nS, r + 27.6, a0); k.block(g, g, z - 3, z + 3, { bev: .1 }); } }
    for (let i = 0; i < 6; i++) { const a = a0 + i / 6 * TAU; k.part(30, STEEL); k.bar([Math.cos(a) * 130, Math.sin(a) * 110, z0 - 210], [Math.cos(a) * r * .7, Math.sin(a) * r * .7, z0 - 40], 14); k.bar([Math.cos(a) * 130, Math.sin(a) * 110, z1 + 200], [Math.cos(a) * r * .66, Math.sin(a) * r * .66, z1 + 36], 14); }
  }
  // work lights between the drums, inspection galleries on the drums
  for (const [z, r] of [[-3620, 330], [-2700, 330], [-1690, 340], [-800, 390], [330, 400], [1210, 460]]) for (let i = 0; i < 3; i++) { const a = i / 3 * TAU + z, c = Math.cos(a), s = Math.sin(a); k.glow([c * r, s * r, z], [1, .62, .30].map(x => x * 9), 620); for (const d of [-60, 60]) k.lamp([c * (r + 60), s * (r + 60), z + d], [1, .66, .34], 0, 2.6); }
  for (const [z0, z1, r, nS] of [[-3420, -2920, 430, 18], [-2500, -1900, 350, 16], [-1500, -1060, 510, 20], [-560, 120, 400, 18], [560, 1080, 480, 20]]) for (let i = 0; i < nS; i++) if (k.r() < .7) { const a = i / nS * TAU, zz = k.rnd(z0 + 60, z1 - 120), w = r * .17, l = k.rnd(60, 170); k.rotZ(a, () => k.windows([[r + 29, -w, zz], [r + 29, w, zz], [r + 29, w, zz + l], [r + 29, -w, zz + l]].map(p => [p[0], p[1] * .45, p[2]]), true, { lod: 40 })); }
  /* tank clusters, docking spar, radiators, control tower */
  for (const [z, n, r, l] of [[-2710, 7, 62, 120], [-820, 6, 74, 170], [330, 8, 56, 130]]) for (let i = 0; i < n; i++) { const a = i / n * TAU + .3; if (k.r() < .12) continue; k.move(Math.cos(a) * 225, Math.sin(a) * 215, z, () => { k.part(50, i % 3 ? PAINT : HEAT); k.lathe([[0, -l], [r * .55, -l + 6, 1], [r * .9, -l + 26], [r, -l + 50], [r, l - 50], [r * .9, l - 26, 1], [r * .55, l - 6], [0, l]], 18); k.part(8, MACH); for (const q of [-.5, 0, .45]) k.lathe([[r, q * l - 5], [r + 5, q * l - 4], [r + 5, q * l + 4], [r, q * l + 5]], 18); k.part(10, STEEL); k.bar([0, 0, 0], [-Math.cos(a) * 130, -Math.sin(a) * 120, 0], 14); }); }
  radiatorWing(k, 110, 40, -1730, .35, 1150, 330, 9, sm.dense, 7); k.mirror(() => radiatorWing(k, 110, 40, -1730, .35, 900, 330, 9, sm.dense, 6)); radiatorWing(k, 110, -40, 300, -.5, 860, 260, 8, sm.dense, 6); k.mirror(() => radiatorWing(k, 110, -40, 300, -.5, 1040, 260, 8, sm.dense, 7));
  k.rotZ(-.62, () => { const f = { ...sm.mid, size: [6, 22] }; deckHouse(k, 0, 470, 800, 150, 260, 60, 14, { deck: 10.2 }, f); deckHouse(k, 10, 530, 780, 96, 150, 90, 12, { deck: 10.2 }, f); deckHouse(k, 10, 620, 770, 130, 90, 30, -6, { deck: 10.2 }, f); deckHouse(k, 4, 650, 765, 50, 50, 40, 8, { deck: 10.2 }, f); k.move(4, 690, 765, () => k.up(() => { k.truss(9, 9, 0, 120, 8, 2); k.part(8, STEEL); k.cyl(1.6, 120, 230, 6); })); k.lamp([4, 922, 765], [1, .16, .05], 2, 2.4); });
  k.part(40, PAINT2); k.bar([0, -100, -800], [0, -560, -830], 60, 90, [0, 0, 1]); k.move(0, -600, -830, () => { k.part(60, PAINT); const b = k.box(0, 0, 0, 70, 46, 230, 5); b.side.forEach(q => k.cover(q, { ...sm.mid, size: [12, 50] })); k.lamp([0, -50, 230], [1, .4, .1], 1, 2.2); k.lamp([0, -50, -230], [1, .4, .1], 1, 2.2); });
  /* engine section */
  segment(k, ngon(12, 330, .1), ngon(12, 420, .1), -3990, -3740, (q, i) => { i % 3 ? scale(k, q, 26, 8, { edge: .03, tip: .1, under: 6, bev: 3, cover: plate }) : k.cover(q, { ...sm.dense, size: [10, 34], hs: 1.2 }); }, MACH, 4); k.move(0, 0, -3991, () => k.cover([[-220, -220, 0], [-220, 220, 0], [220, 220, 0], [220, -220, 0]], { ...sm.dense, size: [14, 44], hs: 1 }));
  for (const [x, y, R, z] of [[0, 250, 190, -4330], [225, -130, 190, -4330], [-225, -130, 190, -4330], [250, 210, 74, -4180], [-250, 210, 74, -4180], [0, -300, 74, -4180], [0, 0, 74, -4180]]) k.move(x, y, 0, () => { segment(k, ngon(12, R * 1.12), ngon(12, R * .95), z + R * .75, -3960, (q, i) => i % 2 ? k.cover(q, { ...sm.dense, size: [9, 30], hs: .8 }) : k.slab(q, .04, .04, .96, .96, 9, { cut: [8, 8, 8, 8], bev: 1.5, cover: { ...sm.calm, size: [16, 60] } }), PAINT2, 3); k.move(0, 0, z, () => nozzle(k, R, R * 1.25, { seg: 40, petals: 24, vanes: 11 })); k.engine([0, 0, z], R); });
  /* hub with hinge brackets */
  segment(k, ngon(16, 430, TAU / 32), ngon(16, 610, TAU / 32), 1330, 1480, (q, i) => i % 2 ? k.cover(q, { ...sm.dense, size: [9, 34], hs: 1.2 }) : scale(k, q, 24, 6, { edge: .03, tip: .1, under: 6, bev: 3, cover: plate }), MACH, 5);
  segment(k, ngon(16, 640, TAU / 32), ngon(16, 640, TAU / 32), 1480, 1690, (q, i) => { k.slab(q, .06, .05, .94, .95, 22, { cut: [20, 20, 20, 20], bev: 2.4, cover: plate }); }, MACH, 5); segment(k, ngon(16, 600, TAU / 32), ngon(16, 330, TAU / 32), 1690, 1790, (q, i) => k.cover(q, { ...sm.dense, size: [9, 36], hs: 1.3 }), MACH, 4);
  k.part(40, COND); k.lathe([[646, 1578], [646, 1592]], 64); for (const r of [560, 505, 440, 380]) { const z = 1690 + (600 - r) / 270 * 100; k.part(40, COND); k.lathe([[r, z + 6], [r - 7, z + 9]], 64); k.part(30, PAINT2); for (const e of [12, -14]) k.lathe([[r + e + 4, z - 4], [r + e + 4, z + 20], [r + e - 4, z + 20], [r + e - 4, z - 4]], 48); }
  for (let p = 0; p < WB.N; p++) k.rotZ(p / WB.N * TAU, () => { for (const s of [1, -1]) { k.part(50, PAINT2); sideCut(k, [[1560, 560], [1760, 520], [1790, 590], [1740, 650], [1560, 690]], s * 118 - 16, s * 118 + 16, { bev: 4 }); } k.part(30, STEEL); k.frame([0, 584, 1722], [0, 0, 1], [0, 1, 0], [-1, 0, 0], () => k.cyl(34, -150, 150, 18, 4)); });
  /* accelerator lance */
  const walls = (b, o = {}) => b.side.forEach(q => { if (V.dist(q[0], q[3]) > 24 && V.dist(q[0], q[1]) > 7) k.windows(sub(q, .1, .04, .9, .96), true, { lod: 34, out: .4, ...o }); });
  k.part(80, PAINT2); k.lathe([[150, 1780], [120, 2050], [104, 3200], [86, 3900, 1], [80, 3925], [48, 3925], [44, 3600], [0, 3600]], 28); for (let i = 0; i < 4; i++) k.rotZ((i + .5) / 4 * TAU, () => { k.part(50, PAINT); const f = sideCut(k, [[1800, 150], [2300, 128], [3300, 108], [4120, 74], [4215, 60], [4190, 92], [3700, 128], [2400, 168], [1800, 230]], -17, 17, { bev: 3 }); k.part(16, COND); k.bar([0, 112, 3350], [0, 68, 4130], 9, 4, [1, 0, 0]);
    // plated flanks, coil housings that grip the rail, feeder lines and sensor stubs along the back
    const lin = (T, z) => { let j = 0; while (j < T.length - 2 && z > T[j + 1][0]) j++; const [a, b] = [T[j], T[j + 1]]; return a[1] + (b[1] - a[1]) * (z - a[0]) / (b[0] - a[0]); }, lo = z => lin([[1800, 150], [2300, 128], [3300, 108], [4120, 74]], z) + 5, hi = z => lin([[1800, 230], [2400, 168], [3700, 128], [4120, 96]], z) - 5;
    for (let z = 1830; z < 4080;) { const l = Math.min(k.rnd(70, 220), 4110 - z), e = z + l, st = { ...sm.mid, size: [8, 34], h: [1, 4], bev: .7, sub: null, mats: [[PAINT, 9], [PAINT2, 4], [MACH, 1]] }; if (k.r() < .85) { k.cover([[17, lo(z), z], [17, hi(z), z], [17, hi(e), e], [17, lo(e), e]], st); k.cover([[-17, hi(z), z], [-17, lo(z), z], [-17, lo(e), e], [-17, hi(e), e]], st); }
      if (k.r() < .7) { const h = (hi(e) - lo(e)) / 2 + k.rnd(3, 10), c = (hi(e) + lo(e)) / 2; k.part(26, k.r() < .6 ? PAINT2 : MACH); const b = k.box(0, c + 2, e, k.rnd(21, 27), h, k.rnd(6, 15), 1.6); walls(b); }
      if (k.r() < .6) { k.part(14, STEEL); k.bar([k.rnd(-7, 7), hi(z) + 9, z + 6], [k.rnd(-7, 7), hi(e) + 9, e - 6], 4, 4); } if (k.r() < .3) { k.part(12, STEEL); k.bar([0, hi(z) + 4, z + l / 2], [0, hi(z) + k.rnd(26, 54), z + l / 2], 2.4); } z = e + k.rnd(4, 14); } });
  for (let z = 2030, i = 0; z < 3820; z += k.rnd(150, 240), i++) { const r = 235 - (z - 2030) * .055, w = k.rnd(20, 34); k.part(60, i % 3 === 1 ? HEAT : PAINT2); k.move(0, 0, z, () => { k.lathe([[100, -w], [r - 8, -w, 1], [r, -w + 8], [r, w - 8, 1], [r - 8, w], [100, w]], 32); k.part(26, COND); k.lathe([[r + 1.5, -4], [r + 1.5, 4]], 32); for (let a = 0; a < 12; a++) k.rotZ((a + .3) / 12 * TAU, () => { k.part(12, MACH); k.box(r + 3, 0, 0, 6, 13, w * .7, 1.5); }); }); }
  /* petals */
  /* Emitter side of a beam or wing: a raised conduit on pylons down the middle (the shader treats it as a line light, see vYc), accelerator banks either side
     — rows of thin fins over a glowing bed — broken up by capacitor drums, crewed housings and service lanes, and an inhabited rim. Local frame: +y away from the face. */
  const fine = { ...sm.dense, size: [7, 24], hs: .7 }, H_ = 44;
  const emitterFace = (m0, m1, z0, z1, yf) => k.frame([0, yf, 0], [1, 0, 0], [0, -1, 0], [0, 0, 1], () => {
    const hw = z => m0 + (m1 - m0) * (z - z0) / (z1 - z0), fl = (x0, x1, a, b, y = 0) => [[x0, y, b], [x1, y, b], [x1, y, a], [x0, y, a]];
    k.part(100, PAINT2); k.poly([[-m1, .3, z1], [m1, .3, z1], [m0, .3, z0], [-m0, .3, z0]]); k.cover(fl(-22, 22, z0, z1, .4), fine);
    k.part(60, COND); k.bar([0, H_, z0 - 20], [0, H_, z1 + 14], 9, 8, UP); for (let z = z0; z < z1;) { const l = k.rnd(50, 150), e = Math.min(z1, z + l); if (k.r() < .8) for (const s of [1, -1]) { k.part(24, k.r() < .7 ? PAINT2 : STEEL); k.bar([s * 12, H_ - 5, z], [s * 12, H_ - 5, e - 5], 4, 13, UP); } k.part(24, MACH); k.box(0, H_ / 2 - 4, z, 15, H_ / 2 - 4, 5, 1); if (k.r() < .5) { k.part(18, PAINT); k.box(0, H_ - 4, z, 21, 9, 9, 1.4); } z = e; }
    for (const s of [1, -1]) for (let z = z0 + 6; z < z1 - 40;) { let l = k.rnd(74, 170); if (z1 - z - l < 60) l = z1 - z - 4; const x0 = 27, x1 = hw(z) - 27, w = x1 - x0, xc = s * (x0 + x1) / 2, t = k.r(), q = s > 0 ? fl(x0, x1, z, z + l, .4) : fl(-x1, -x0, z, z + l, .4);
      if (t < .70) { // accelerator bank
        const h = k.rnd(9, 15), p = k.rnd(15, 20), n = Math.floor((l - 8) / p); k.part(60, PAINT2); k.box(xc, 3, z + l / 2, w / 2, 3, l / 2, 1.2); k.part(60, EMIT); k.poly((s > 0 ? fl(x0 + 3, x1 - 3, z + 4, z + l - 4, 6.4) : fl(-x1 + 3, -x0 - 3, z + 4, z + l - 4, 6.4)));
        for (let i = 0; i <= n; i++) { if (k.r() < .05) continue; k.part(28, k.r() < .72 ? PAINT2 : k.r() < .5 ? MACH : HEAT); const a = k.r() < .12 ? k.rnd(.5, .9) : 1; slat(k, xc, 6, z + 4 + (i + .5) * (l - 8) / (n + 1), (w - 4) * a, h * k.rnd(.85, 1.15), p * .5); }
        const m = w > 120 ? 3 : 2; for (let i = 0; i < m; i++) { const x = s * (x0 + w * (i + .5 + k.rnd(-.15, .15)) / m); k.part(16, k.r() < .5 ? STEEL : PAINT2); k.bar([x, h + 8, z + 2], [x, h + 8, z + l - 2], 5, 4, UP); if (k.r() < .7) { k.part(14, PAINT); k.box(x, h + 8, z + l * k.rnd(.15, .85), k.rnd(7, 15), 6, k.rnd(8, 16), 1.2); } }
      } else if (t < .82) { k.part(60, PAINT2); k.box(xc, 3, z + l / 2, w / 2, 3, l / 2, 1.2); const r = k.rnd(10, 15), n = Math.floor(l / (r * 2.3)); for (let i = 0; i < n; i++) k.move(xc, 6 + r * .8, z + (i + .5) * l / n, () => k.rotY(Math.PI / 2, () => { k.part(r, i % 4 ? PAINT2 : HEAT); const e = w * .46; k.lathe([[r * .5, -e], [r, -e + r * .5], [r, e - r * .5], [r * .5, e]], 8); })); k.part(20, STEEL); k.bar([xc, 8 + r * 1.9, z + 3], [xc, 8 + r * 1.9, z + l - 3], 6, 5, UP); }
      else if (t < .93) { const top = k.slab(q, .04, .05, .96, .95, k.rnd(16, 30), { cut: [10, 0, 16, 0], bev: 1.4, cover: { ...sm.calm, size: [12, 44], sub: { ...sm.calm.sub, p: .5 } } }); k.windows(sub(top, .12, .1, .2, .9), true, { lod: 34, out: .8 }); k.windows(sub(top, .78, .12, .86, .7), true, { lod: 34, out: .8 }); }
      else k.cover(q, { ...fine, size: [9, 30], hs: 1 });
      z += l; const g = Math.min(k.rnd(12, 26), z1 - z); if (g > 9) { k.cover(s > 0 ? fl(x0, x1, z + 1, z + g - 1, .4) : fl(-x1, -x0, z + 1, z + g - 1, .4), { ...fine, size: [5, 16] }); if (k.r() < .6) k.lamp([s * k.rnd(x0, x1), 16, z + g / 2], [1, .74, .46], 0, 1.1); } z += g;
    }
    // rim: armoured gallery with crew decks, interrupted, never level
    for (const s of [1, -1]) for (let z = z0; z < z1 - 30;) { const l = Math.min(k.rnd(60, 220), z1 - z), x = hw(z + l / 2) - 12; if (k.r() < .86) { const h = k.rnd(9, 20); k.part(50, k.r() < .7 ? PAINT : PAINT2); const b = k.box(s * x, h, z + l / 2 - 3, 9, h, l / 2 - 5, 1.3); walls(b); } else k.lamp([s * x, 12, z + l / 2], [1, .3, .1], 1, 1.4); z += l; }
  });
  // plated, inhabited edges of the big beams; gantries and masts that break the outline
  const edges = (b, o = {}) => b.side.forEach((q, i) => { const L = V.dist(q[0], q[1]), D = V.dist(q[0], q[3]), long = L > D; if (Math.max(L, D) < 40) return; k.cover(sub(q, .02, .02, .98, .98), { ...sm.mid, size: [7, 30], h: [.8, 3], sub: null }); for (let u = k.rnd(.02, .1); u < .92;) { const l = k.rnd(.06, .2), a = Math.min(.96, u + l); if (k.r() < .62) { const c = k.rnd(.25, .6); k.windows(long ? sub(q, u, c, a, c + 7 / D) : sub(q, c, u, c + 7 / L, a), !long, { lod: 34, out: 3.4 }); } u = a + k.rnd(.01, .06); } });
  const gantry = (x, y, z, h, dir) => { const X = V.norm(V.cross(dir, Math.abs(dir[1]) < .9 ? UP : [0, 0, 1])); k.frame([x, y, z], X, dir, V.norm(V.cross(X, dir)), () => { k.part(26, PAINT2); const b = k.box(0, h * .3, 0, k.rnd(8, 15), h * .3, k.rnd(10, 20), 1.5); walls(b); k.part(20, PAINT); k.box(k.rnd(-4, 4), h * .66, 0, 12, h * .08, 14, 1); k.part(14, STEEL); k.bar([0, h * .6, 0], [0, h * 1.5, 0], 3); k.bar([-9, h * 1.1, 0], [9, h * 1.1, 0], 2); k.lamp([0, h * 1.5 + 2, 0], [1, .16, .05], 2, 1.5); }); };
  // outer side of a wing: two strakes of deep armour either side of a machinery trench with coolant trunks, bridged by ribs and crew galleries
  const calmMats = [[PAINT, 34], [PAINT2, 1]], back = (q, large) => { const a = large ? .33 : .3, L = V.dist(q[0], q[3]), f = uvAt(q), n = normalOf(q);
    for (const [u0, u1] of [[0, a], [1 - a, 1]]) armour(k, sub(q, u0, 0, u1, 1), { len: [70, 230], h: [14, 40], gap: 10, margin: 4, cut: 22, bev: 2.6, dense: wd, cover: { ...big.calm, mats: calmMats, sub: { ...big.calm.sub, mats: calmMats, p: .3, size: [10, 34], h: [1.4, 5] }, size: [26, 100], h: [1.5, 6], bev: .8, notch: .3 }, bay: .1 });
    k.cover(sub(q, a + .01, 0, .99 - a, 1), { ...wd, size: [10, 32], hs: 1 }); k.runs_(sub(q, a + .05, .02, .95 - a, .98), large ? 4 : 3, 5.5);
    for (let v = k.rnd(.06, .16); v < .94; v += k.rnd(.1, .24)) { const w = k.rnd(9, 22), h = k.rnd(28, 52); k.part(40, k.r() < .6 ? PAINT2 : PAINT); k.bar(V.mad(f(a * k.rnd(.5, .95), v), n, h), V.mad(f(1 - a * k.rnd(.5, .95), v), n, h), w * 1.8, w, n); }
    for (let i = 0; i < (large ? 2 : 1); i++) { const c = V.mad(f(.5 + k.rnd(-.06, .06), k.rnd(.2, .85)), n, 26), b = (k.part(34, PAINT), k.box(c[0], c[1], c[2], k.rnd(16, 26), 26, k.rnd(26, 54), 3)); b.side.forEach(z => k.windows(sub(z, .08, .1, .92, .9), true, { lod: 30, out: .3 })); }
    for (let i = 0; i < 3; i++) { const c = V.mad(f(k.r() < .5 ? .04 : .96, (i + .5) / 3), n, 22); k.lamp(c, [1, .62, .3], 0, 1.8); } };
  for (let p = 0; p < WB.N; p++) { k.bone = 1 + p * 5; const L = WB.arm;
    k.part(100, PAINT); const arm = planCut(k, [[-30, -96], [520, -132], [1700, -118], [L, -52], [L, 52], [1700, 118], [520, 132], [-30, 96]].map(a => [a[0], a[1]]), -26, 14, { bev: 5 }); k.part(60, PAINT2); const rib = sideCut(k, [[-40, 12], [L - 180, 12], [1200, 66], [300, 74], [-40, 50]], -26, 26, { bev: 4 }); k.cover(sub(rib.side[2], 0, 0, 1, 1), sm.dense);
    edges(arm); emitterFace(104, 104, 30, 540, -26); emitterFace(118, 92, 545, 1700, -26); for (const s of [1, -1]) for (let z = k.rnd(150, 300); z < 1600; z += k.rnd(180, 420)) gantry(s * 116, -4, z, k.rnd(26, 60), [s, 0, 0]);
    for (const s of [1, -1]) { const q = [[s * 28, 14, 30], [s * 28, 14, 1100], [s * 112, 14, 1100], [s * 84, 14, 30]]; armour(k, s > 0 ? [q[3], q[0], q[1], q[2]] : [q[0], q[3], q[2], q[1]], { len: [140, 300], h: [10, 22], gap: 9, margin: 5, cut: 22, bev: 2.2, dense: wd, cover: { ...big.calm, sub: null, size: [28, 90], h: [1, 3.5], bev: .7 }, bay: .1 }); }
    // emitter head at the arm tip, pointing at the focus once the petal is open
    k.frame([0, -26, WB.wingZ], [1, 0, 0], [0, 0, 1], [0, -1, 0], () => { k.part(90, PAINT2); const h0 = ngon(8, 118, TAU / 16, 1.25), h1 = ngon(8, 74, TAU / 16, 1.2); const b = k.block(h0, h1, 0, 150, { bev: 5 }); b.side.forEach((q, i) => i % 2 ? k.cover(q, { ...wd, size: [11, 34] }) : k.slab(q, .06, .06, .94, .94, 9, { cut: [9, 9, 9, 9], bev: 1.6 })); k.part(60, HEAT); k.lathe([[62, 150], [62, 212, 1], [56, 218], [44, 218], [40, 168], [0, 168]], 22); k.part(40, EMIT); k.lathe([[0, 170], [40, 170]].reverse(), 22); k.part(30, COND); k.lathe([[63, 176], [63, 184]], 22); for (let i = 0; i < 4; i++) k.rotZ((i + .5) / 4 * TAU, () => { k.part(26, STEEL); k.bar([84, 0, 120], [50, 0, 262], 9, 14, [0, 1, 0]); }); });
    k.lamp([0, -10, L + 6], [1, .3, .08], 1, 3);
    // wings: z from the hinge outwards; the outer pair closes the ring, the inner pair forms a broken second ring
    for (const s of [0, 1, 2, 3]) { k.bone = 2 + p * 5 + s; const y = [0, 34, 6, 40][s], W = s < 2 ? WB.wing : WB.wing2 * (p % 3 === 1 ? .8 : 1), H = s < 2 ? 252 : 176, m = H - 22;
      k.part(100, PAINT); edges(planCut(k, [[-60, -60], [80, -H * .9], [W - 70, -H], [W, -H * .62], [W, H * .7], [W - 50, H], [80, H * .9], [-60, 60]], y - 12, y + 12, { bev: 2.4 })); emitterFace(m * .92, m, 76, W - 22, y - 12); k.cover([[-60, y - 12.2, -40], [60, y - 12.2, -40], [m * .8, y - 12.2, 70], [-m * .8, y - 12.2, 70]], fine);
      for (let i = 0; i < (s < 2 ? 5 : 2); i++) { const e = k.r(); e < .4 ? gantry(k.rnd(-H * .5, H * .5), y, W - 4, k.rnd(24, 66), [0, 0, 1]) : gantry((e < .7 ? 1 : -1) * (H - 6), y, k.rnd(140, W - 90), k.rnd(20, 54), [e < .7 ? 1 : -1, 0, 0]); }
      back([[m * .92, y + 12, 80], [-m * .92, y + 12, 80], [-m, y + 12, W - 40], [m, y + 12, W - 40]], s < 2); k.part(30, STEEL); k.move(0, y, 0, () => k.up(() => k.cyl(44, -16, 16, 20, 3))); if (s < 2) k.lamp([0, y, W + 4], [1, .3, .08], 0, 2); for (let i = 0; i < (s < 2 ? 3 : 1); i++) k.lamp([(i % 2 ? 1 : -1) * m * .8, y + 34, 200 + i * 260], [1, .66, .34], 0, 1.7); } }
  k.bone = 0; return { length: 9000, radius: 4650, emitter: [0, 0, 4350] };
}

/* Bent plate: a strip through cross-sections [[L,R,heat],…] with thickness t. vVar carries `heat` (0 cold … 1 glowing end). */
function plate(k, secs, t) {
  const h = k.vr, v = (p, n, s) => { k.vr = Math.round(127 * Math.min(1, s)); return k.vn(p, n); };
  for (let i = 0; i + 1 < secs.length; i++) { const [a, b, s] = secs[i], [c, d, u] = secs[i + 1], n = normalOf([a, b, d, c]), o = (p, q) => V.mad(p, n, q * t / 2), m = V.neg(n);
    k.axes(n); k.quad(v(o(a, 1), n, s), v(o(b, 1), n, s), v(o(d, 1), n, u), v(o(c, 1), n, u)); k.quad(v(o(b, -1), m, s), v(o(a, -1), m, s), v(o(c, -1), m, u), v(o(d, -1), m, u));
    for (const [p, q, x, y] of [[b, d, s, u], [c, a, u, s]]) { const e = V.norm(V.cross(V.sub(q, p), n)); k.quad(v(o(p, -1), e, x), v(o(q, -1), e, y), v(o(q, 1), e, y), v(o(p, 1), e, x)); }
    if (i + 2 === secs.length) { const e = V.norm(V.cross(V.sub(c, d), n)); k.quad(v(o(d, -1), e, u), v(o(c, -1), e, u), v(o(c, 1), e, u), v(o(d, 1), e, u)); } } k.vr = h;
}
/* Wreckage inside a broken hull, around z = 0, protruding towards +z. Clipped to the hull volume in the shader. The section fails in modules three decks high:
   every module keeps its own floor plates (curled at the torn end), side walls and a closing bulkhead, so it reads as rooms; big longitudinal girders and trunk lines run through. */
function gore(k, W, H, s) {
  k.minSize = 0; const dh = 6 * s, bk = 60 * s, mw = 25 * s, mh = 3 * dh, wall = (x, y0, y1, z0, zs, t) => plate(k, [[[x, y0, z0], [x, y1, z0], 0], [[x, y0, zs[0] - 4 * s], [x, y1, zs[1] - 5 * s], .25], [[x + k.rnd(-1.6, 1.6) * s, y0 + k.rnd(0, 2) * s, zs[0]], [x + k.rnd(-1.6, 1.6) * s, y1 - k.rnd(0, 3) * s, zs[1]], 1]], t);
  for (let y = -H; y < H; y += mh) for (let x = -W + k.rnd(-8, 0) * s; x < W;) { const w = mw * k.rnd(.6, 1.35), R = k.rnd(-24, 7) * s, z0 = R - k.rnd(9, 26) * s, col = k.r();
    if (col < .07) { x += w; continue; }                                                                   // blown out completely
    k.part(12 * s, INNER); slat(k, x + w / 2, y, z0 - .4 * s, w, mh, .8 * s);                                  // closing bulkhead with frames and doors
    for (let i = 0, n = Math.round(w / (4.2 * s)); i <= n; i++) { k.part(2.4 * s, INNER); k.bar([x + w * i / n, y, z0 + .4 * s], [x + w * i / n, y + mh, z0 + .4 * s], .5 * s, .7 * s, [0, 0, 1]); }
    for (let i = 0; i < 5; i++) { const g = k.rnd(1.2, 4) * s; k.part(g, INNER); k.move(x + k.rnd(.1, .9) * w, y + k.rnd(.05, .9) * mh, z0, () => k.box(0, 0, g * .4, g * .5, g * k.rnd(.3, .9), g * .5, g * .08)); }
    for (let d = 0; d < 3; d++) { const yy = y + d * dh, n = 1 + (k.r() * 3 | 0); for (let i = 0; i < n; i++) { const a = x + w * i / n, b = x + w * (i + 1) / n - .2 * s, e = R + k.rnd(-7, 3) * s, L = k.rnd(3, 9) * s, c = k.rnd(-.9, .7) * L, tw = k.rnd(-1.4, 1.4) * s;
        k.part(9 * s, INNER); plate(k, [[[a, yy, -bk], [b, yy, -bk], 0], [[a, yy, e - L], [b, yy, e - L], .12], [[a + k.rnd(0, .8) * s, yy + c * .3, e - L * .45], [b - k.rnd(0, .8) * s, yy + c * .3 + tw * .4, e - L * .4], .5], [[a + k.rnd(0, .3) * w / n, yy + c, e + k.rnd(-1.5, .5) * s], [b - k.rnd(0, .3) * w / n, yy + c + tw, e + k.rnd(-1.5, .5) * s], 1]], .55 * s);
        for (const u of [.2, .5, .8]) { k.part(2 * s, INNER); k.vr = 0; k.bar([a + (b - a) * u, yy - .6 * s, z0], [a + (b - a) * u, yy - .6 * s, e - L * k.rnd(.6, 1.2)], .3 * s, .9 * s); } }
      if (k.r() < .6) { const xx = x + w * k.rnd(.25, .75); k.part(5 * s, INNER); wall(xx, yy + .3 * s, yy + dh - .3 * s, z0, [R + k.rnd(-10, -1) * s, R + k.rnd(-10, -1) * s], .3 * s); } }
    k.part(12 * s, INNER); wall(x, y, y + mh, -bk, [R + k.rnd(-5, 5) * s, R + k.rnd(-5, 5) * s], .7 * s);
    for (let i = 0; i < 3; i++) { const xx = x + k.rnd(.05, .95) * w, yy = y + k.rnd(.1, .95) * mh, z = R + k.rnd(-5, 5) * s, a = k.rnd(-4, 4) * s, b = k.rnd(-6, 1) * s; k.part(2 * s, INNER); k.vr = 0; k.tube([[xx, yy, z0], [xx, yy, z - 5 * s], [xx + a * .3, yy + b * .2, z - 1.5 * s], [xx + a, yy + b, z]], (k.r() < .3 ? k.rnd(.5, .9) : k.rnd(.12, .3)) * s, 7); }
    x += w; }
  for (let i = 0; i < 11; i++) { const x = k.rnd(-W, W) * .92, y = k.rnd(-H, H) * .92, t = k.rnd(1.2, 2.4) * s, e = k.rnd(-2, 15) * s, a = k.rnd(-3, 3) * s, b = k.rnd(-3, 2) * s; k.part(12 * s, INNER); k.vr = 0; k.bar([x, y, -bk], [x, y, e - 7 * s], t, t * 1.5); k.vr = 70; k.bar([x, y, e - 7 * s], [x + a, y + b, e], t * .9, t * 1.4); k.vr = 0; }   // longitudinal girders
}
/* Torn plating around a hit, in units of the burn radius: hull skin peeled outwards in unequal tongues, broken frames and lines hanging into the hole. +y = outwards. */
function crater(k) {
  const pol = (a, r, y) => [Math.cos(a) * r, y, Math.sin(a) * r]; k.minSize = 0;
  for (let a = 0; a < TAU;) { const w = k.rnd(.16, .62), g = k.rnd(.0, .09), m = a + w / 2, big = k.r() < .34, H = big ? k.rnd(.22, .5) : k.rnd(.02, .16), r0 = k.rnd(.52, .70), r1 = r0 - k.rnd(.08, .15), r2 = big ? r1 + k.rnd(-.12, .10) : r1 - k.rnd(.03, .14), s = k.rnd(-.25, .25), n = w * k.rnd(.25, .8);
    k.part(big ? .3 : .16, k.r() < .5 ? STEEL : MACH); plate(k, [[pol(a + w, r0, -.012), pol(a, r0, -.012), 0], [pol(a + w * .97, r1, H * .3), pol(a + w * .03, r1, H * .3), .35], [pol(m + s * w + n / 2, r2, H), pol(m + s * w - n / 2, r2 + k.rnd(-.05, .05), H * k.rnd(.7, 1.1)), 1]], k.rnd(.018, .034)); a += w + g; }
  for (let i = 0; i < 9; i++) { const a = k.rnd(0, TAU), y = -k.rnd(.04, .5), r = k.rnd(.18, .42), b = a + k.rnd(-.4, .4); k.part(.1, MACH); k.vr = 60; k.bar(pol(a, .66, y), pol(b, r, y + k.rnd(-.05, .14)), k.rnd(.02, .05), k.rnd(.03, .07)); k.vr = 0; }
  for (let i = 0; i < 7; i++) { const a = k.rnd(0, TAU), y = -k.rnd(.0, .2), b = a + k.rnd(-.35, .35), h = k.rnd(-.1, .3); k.part(.06, STEEL); k.vr = 40; k.tube([pol(a, .7, y), pol(a, .5, y), pol(b, k.rnd(.32, .46), y + h * .6), pol(b + .1, k.rnd(.2, .42), y + h)], k.rnd(.008, .02), 5); k.vr = 0; }
  for (let i = 0; i < 16; i++) { const a = k.rnd(0, TAU), r = k.rnd(.55, 1.0), p = pol(a, r, .0); k.part(.05, k.r() < .5 ? MACH : STEEL); k.move(p[0], 0, p[2], () => k.rotY(k.rnd(0, 6), () => k.rotX(k.rnd(-.4, .4), () => slat(k, 0, -.01, 0, k.rnd(.02, .09), k.rnd(.01, .04), k.rnd(.03, .12))))); }   // splinters lying on the armour
}
/* ───────────── turrets ─────────────  base frame: y up, z forward. Two meshes: house (yaw) and barrels (yaw+pitch about the trunnion). */
const TURRETS = {
  heavyA: { trunnion: [0, 5.4, 4], barrel: 30, recoil: 4,
    house(k) { const c = styles(.35).calm; k.part(14, PAINT); const f = sideCut(k, [[-9.5, 0], [8, 0], [10.5, 2.5], [6.5, 9], [-7.5, 9.5], [-11, 6]], -8.2, 8.2, { bev: .5 }); f.side.forEach((q, i) => i !== 0 && k.cover(sub(q, .03, .03, .97, .97), c)); k.cover(sub(f.cap0, 0, 0, 1, 1), { ...c, u0: .05, u1: .95 }); 
      for (const x of [-4, 4]) { k.part(6, MACH); k.box(x, 5.4, 7.6, 2.4, 2.4, 2.6, .4); } k.part(6, PAINT2); for (const s of [-1, 1]) { k.box(s * 8.8, 4.2, -2, .9, 2.6, 5.5, .3); } k.part(4, PAINT); k.box(0, 10.2, -3.5, 3, 1.1, 3, .3); k.part(3, MACH); k.box(5.4, 10, -1, 1.1, .9, 1.6, .2); k.part(1, BLACK); k.box(5.4, 10.1, .7, .8, .5, .1, .02); k.part(2, STEEL); k.bar([-5.6, 9, -5], [-5.6, 14, -5], .22);
      k.part(5, MACH); k.move(0, 0, -11.5, () => k.cover([[-6, 1, 1.6], [-6, 6, .6], [6, 6, .6], [6, 1, 1.6]], { ...styles(.4).dense })); },
    guns(k) { for (const x of [-4, 4]) k.move(x, 0, 0, () => { k.part(6, STEEL); k.lathe([[0, -1], [1.9, -1], [1.9, 5, 1], [1.7, 5.4], [1.45, 5.4], [1.35, 12], [1.6, 12.2, 1], [1.6, 13], [1.2, 13.3], [.95, 25.4], [1.3, 25.6, 1], [1.35, 29.2], [1.2, 29.6], [.62, 29.6], [.55, 27]], 14); k.part(3, BLACK); k.lathe([[0, 27], [.55, 27]], 10); k.part(2, MACH); k.box(0, 1.9, 6.5, .5, .5, 3.4, .1); k.part(1.4, STEEL); k.tube([[1.5, .4, 5], [1.75, .4, 6], [1.75, .4, 12]], .18, 5); }); } },
  heavyB: { trunnion: [0, 6, 5], barrel: 34, recoil: 5,
    house(k) { const c = styles(.4, [[PAINT, 8], [PAINT2, 3]]).calm; k.part(14, PAINT); const f = sideCut(k, [[-13, 0], [9, 0], [13, 3], [7, 10.5], [-4, 12.5], [-15, 7]], -8.5, 8.5, { bev: .7 }); f.side.forEach((q, i) => i && k.cover(sub(q, .03, .03, .97, .97), c)); for (const s of [1, -1]) { k.part(10, PAINT2); sideCut(k, [[-12, 1], [10, 1], [15, 3.2], [2, 9.5], [-10, 8.2]], s * 10 - 1.4, s * 10 + 1.4, { bev: .6 }); } k.part(6, MACH); k.box(0, 6, 8.6, 5.4, 3, 3, .5); k.part(3, LAMP); k.vr = 50; k.box(0, 11.2, 3.4, 2.6, .35, .5, .05); k.vr = 0; k.part(5, MACH); k.move(0, 0, -14, () => k.cover([[-6, 1, 0], [-6, 6.4, -.6], [6, 6.4, -.6], [6, 1, 0]], { ...styles(.4).dense })); },
    guns(k) { for (const s of [1, -1]) { k.part(8, PAINT2); sideCut(k, [[0, -1.6], [30, -1], [34, 0], [32, 1], [4, 2.4], [0, 2.4]], s * 2.3 - 1.0, s * 2.3 + 1.0, { bev: .3 }); } k.part(6, STEEL); k.lathe([[0, 0], [1.1, 0], [1.1, 27], [.7, 27], [.6, 24], [0, 24]], 12); k.part(3, HEAT); for (let z = 6; z < 26; z += 4.2) k.box(0, 0, z, 3.6, 1.9, .55, .15); } },
  pd: { trunnion: [0, 2.1, .5], barrel: 5, recoil: .4,
    house(k) { k.part(3, PAINT); k.up(() => k.lathe([[2.3, 0], [2.3, .9, 1], [2, 1.2], [0, 1.2]], 14)); k.part(3, PAINT2); for (const s of [-1, 1]) sideCut(k, [[-1.6, .8], [1.4, .8], [1.5, 2.2], [.6, 3.3], [-1.2, 3.1]], s * 1.45 - .4, s * 1.45 + .4, { bev: .15 }); k.part(1.4, MACH); k.box(0, 2.2, -1.1, 1, 1, .8, .15); k.part(1, BLACK); k.move(1.45, 3.6, .2, () => k.cyl(.4, -.5, .7, 10, .08)); },
    guns(k) { k.part(2, MACH); k.box(0, 0, .1, .9, .7, 1.2, .15); k.part(1.4, STEEL); for (const x of [-.45, .45]) k.move(x, 0, 0, () => k.lathe([[.26, 1], [.26, 2.2], [.17, 2.3], [.15, 4.2], [.22, 4.3], [.22, 5], [.1, 5]], 8)); } },
};

/* ═════════════════════════════ 3. shaders ═════════════════════════════ */
/* Tileable plating textures, 4 layers: 0 armour plate, 1 technical panels, 2 machinery relief, 3 micro wear.
   Pass 1 writes height + masks, pass 2 turns height into slopes and cavity.
   Final A = (slope.x, slope.y, slope², cavity)   B = (albedo variation, roughness variation, bare metal, painted marking) */
const BAKE_H = `#include <hash>
in vec2 vUv; out vec4 o; uniform int uLayer; uniform sampler3D uNoise3D;
float h1(uint k){return float(uhash(k))/4294967295.;}
float tn(vec2 p,float z){return textureLod(uNoise3D,vec3(p,z),0.).b;} float tw(vec2 p,float z){return textureLod(uNoise3D,vec3(p,z),0.).a;}
// random kd-tree over the unit tile: returns cell bounds and id
uint kd(vec2 p,int depth,uint seed,float mn,out vec4 r){vec2 a=vec2(0),b=vec2(1);uint k=seed;for(int i=0;i<12;i++){if(i>=depth)break;vec2 s=b-a;float e=h1(k+77u),c=mix(.3,.7,h1(k+13u));if(max(s.x,s.y)<mn*(1.+e)||(i>3&&e<.12))break;bool sx=s.x*mix(.7,1.4,h1(k+5u))>s.y;
 c=floor(c*8.+.5)/8.;if(sx){float m=mix(a.x,b.x,c);if(p.x<m){b.x=m;k=uhash(k*2u+1u);}else{a.x=m;k=uhash(k*2u+2u);}}else{float m=mix(a.y,b.y,c);if(p.y<m){b.y=m;k=uhash(k*2u+3u);}else{a.y=m;k=uhash(k*2u+4u);}}}r=vec4(a,b);return k;}
float box(vec2 p,vec2 b,float r){vec2 d=abs(p)-b+r;return length(max(d,0.))+min(max(d.x,d.y),0.)-r;}
float sm(float a,float b,float x){return smoothstep(a,b,x);}
void main(){vec2 p=vUv;float h=0.,alb=.5,ro=.5,bare=0.,mk=0.;vec4 r;float px=1./1024.;
 if(uLayer==0){ // armour: few seams, bolts along edges, oil-canning, an occasional access hatch
  uint k=kd(p,7,11u,.13,r);vec2 c=p-(r.xy+r.zw)*.5,s=(r.zw-r.xy)*.5;float d=-box(c,s,.0);
  h-=.9*(1.-sm(.6*px,2.4*px,d));h+=.10*sm(2.*px,9.*px,d);h+=(h1(k)-.5)*.35;vec2 tilt=vec2(h1(k+1u),h1(k+2u))-.5;h+=dot(c,tilt)*4.;h+=(tn(p*2.,.13)-.5)*2.2*sm(0.,.05,d); // dents
  alb+=(h1(k+3u)-.5)*.17;if(h1(k+4u)<.05)alb-=.16;ro+=(h1(k+6u)-.5)*.34;
  vec2 e=s-abs(c);float run=e.x<e.y?c.y:c.x,q=min(e.x,e.y),sp=11.*px;float b=length(vec2(q-6.*px,mod(run,sp)-sp*.5));if(h1(k+8u)<.55&&min(s.x,s.y)>.04)h-=.35*(1.-sm(1.*px,1.9*px,b));
  if(h1(k+9u)<.3&&min(s.x,s.y)>.045){vec2 hc=(vec2(h1(k+21u),h1(k+22u))-.5)*s*1.0;vec2 hs=vec2(.014,.02)*mix(.7,1.3,h1(k+23u));float dd=box(c-hc,hs,.004);h-=.8*(1.-sm(.5*px,1.8*px,abs(dd)));h+=.25*sm(1.*px,-2.*px,dd);float hd=box(c-hc-vec2(0,hs.y*.55),vec2(.006,.0015),.001);h-=.5*sm(1.*px,-1.*px,hd);alb+=(h1(k+24u)-.5)*.1*step(dd,0.);}
  // stencil-like markings: tick rows, bars, corner brackets
  float mm=h1(k+31u);vec2 mc=c-(vec2(h1(k+32u),h1(k+33u))-.5)*s*1.1;if(mm<.22&&min(s.x,s.y)>.05){vec2 g=floor(mc/vec2(5.*px,9.*px));if(abs(mc.x)<.022&&abs(mc.y)<.013&&hash12(g+floor(h1(k+34u)*900.))>.42)mk=1.*step(.3,fract(mc.x/(5.*px)))*step(.35,fract(mc.y/(9.*px)));}
  else if(mm<.30&&min(s.x,s.y)>.05){if(abs(mc.x)<.035&&abs(mc.y)<.0045)mk=step(.5,fract((mc.x+mc.y)*46.));}
  else if(mm<.325){vec2 br=s-abs(c)-.012;float l=min(br.x,br.y);if(l>0.&&l<.0022&&max(br.x,br.y)<.022)mk=1.;}
  bare=.16*sm(6.*px,0.,d);
 }else if(uLayer==1){ // technical panels: small cells of different kinds
  uint k=kd(p,10,71u,.055,r);vec2 c=p-(r.xy+r.zw)*.5,s=(r.zw-r.xy)*.5;float d=-box(c,s,0.),t=h1(k+40u);h-=1.2*(1.-sm(.6*px,2.6*px,d));alb+=(h1(k+3u)-.5)*.44;ro+=(h1(k+6u)-.5)*.4;float in1=sm(5.*px,7.*px,d);
  if(t<.18){float a=s.x>s.y?c.x:c.y;h-=in1*(.9*fract(a*70.));alb-=.12*in1;}
  else if(t<.36){h+=.9*sm(4.*px,8.*px,d);float d2=-box(c,s*.55,0.);h+=.6*sm(0.,3.*px,d2);}
  else if(t<.48){h-=.9*sm(4.*px,7.*px,d);float a=s.x>s.y?c.y:c.x,w=min(s.x,s.y);float u=fract(a/w*1.5+.5)-.5;h+=in1*1.1*sqrt(max(0.,1.-u*u*5.));alb-=.1*in1;}
  else if(t<.58){float R=min(s.x,s.y)*.62,l=length(c);h-=.9*(1.-sm(.7*px,2.4*px,abs(l-R)));h-=.8*sm(R*.62,R*.5,l);if(l<R*.55)alb-=.2;}
  else if(t<.72){vec2 g=fract(c*64.)-.5;h-=in1*.5*sm(.36,.28,length(g));}
  else if(t<.86){vec2 e=s-abs(c);float l=length(e-9.*px);h-=.6*(1.-sm(1.3*px,2.4*px,l));h+=.2*sm(3.*px,8.*px,d);}
  h+=(tn(p*3.,.41)-.5)*.5;bare=.2*sm(5.*px,0.,d);
 }else if(uLayer==2){ // machinery relief: layered boxes and pipe runs, strong height differences
  uint k=kd(p,9,301u,.07,r);vec2 c=p-(r.xy+r.zw)*.5,s=(r.zw-r.xy)*.5;float d=-box(c,s,0.),t=h1(k+40u);float lv=h1(k+41u)*4.;h=lv*sm(0.,3.5*px,d);alb+=(h1(k+3u)-.5)*.6;ro+=(h1(k+6u)-.5)*.5;
  if(t<.3){float a=s.x>s.y?c.y:c.x,w=min(s.x,s.y),n=floor(2.+h1(k+42u)*3.);float u=fract(a/w*.5*n)-.5;h=.4+3.*sqrt(max(0.,.25-u*u))*sm(0.,2.*px,d);float b=s.x>s.y?c.x:c.y;h+=.5*step(fract(b*11.),.1);}
  else if(t<.5){float d2=-box(c-(vec2(h1(k+44u),h1(k+45u))-.5)*s*.5,s*.4,0.);h+=1.6*sm(0.,4.*px,d2);}
  else if(t<.62){float a=s.x>s.y?c.x:c.y;h+=1.4*sm(.25,.4,abs(fract(a*48.)-.5))*sm(3.*px,5.*px,d);}
  vec4 r2;uint k2=kd(fract(p+.37),11,911u,.024,r2);vec2 c2=fract(p+.37)-(r2.xy+r2.zw)*.5;float dd=-box(c2,(r2.zw-r2.xy)*.5,0.);h+=(h1(k2)*1.2)*sm(0.,2.*px,dd);alb+=(h1(k2+3u)-.5)*.2;alb+=(h-2.5)*.03;bare=.25*h1(k+60u);
 }else{ // micro: scratches, pitting, stains, chipped paint
  for(int i=0;i<34;i++){uint k=uint(i)*131u+7u;vec2 a=vec2(h1(k),h1(k+1u)),q=fract(p-a+.5)-.5;float an=(h1(k+2u)-.5)*(h1(k+9u)<.7?.7:6.),l=mix(.03,.24,h1(k+3u)*h1(k+3u));vec2 dir=vec2(cos(an),sin(an));float u=dot(q,dir),v=dot(q,vec2(-dir.y,dir.x))+.004*sin(u*40.+a.x*9.);float w=(.5+h1(k+4u)*.7)*px*sm(l,l*.3,abs(u));float m=w<=0.?0.:1.-sm(w*.6,w*1.6,abs(v));h-=.35*m;bare=max(bare,m*.7*h1(k+5u));alb+=.1*m;}
  float g=tw(p*2.,.2),g2=tn(p*4.,.7),pit=sm(.78,.86,tw(p*4.,.6));h+=(g2-.5)*.5+(hash12(floor(p*1024.))-.5)*.05;h-=pit*.5;alb+=(tn(p,.31)-.5)*.5+(g-.5)*.22;ro+=(tn(p*2.,.9)-.5)*.7+(g-.5)*.3;float ch=sm(.60,.66,tn(p*3.,.55)*.55+tw(p*4.,.15)*.5);bare=max(bare,ch*.9);h-=ch*.25;mk=clamp(tn(p*2.,.77)*1.4-.2,0.,1.);
 }
 o=vec4(h,alb,ro,floor(clamp(bare,0.,.996)*255.)+clamp(mk,0.,.95));}`;
const BAKE_N = `in vec2 vUv; layout(location=0) out vec4 a; uniform sampler2D uH; uniform int uMode;
float H(vec2 d){return textureLod(uH,vUv+d/1024.,0.).r;}
void main(){vec4 t=textureLod(uH,vUv,0.);if(uMode==1){a=vec4(t.g,t.b,floor(t.a)/255.,fract(t.a)/.95);return;}
 vec2 s=.5*vec2(H(vec2(1,0))-H(vec2(-1,0)),H(vec2(0,1))-H(vec2(0,-1)));s=clamp(s,-1.,1.);float av=0.;for(int i=0;i<12;i++){float an=float(i)*2.399,r=2.+float(i)*1.1;av+=min(H(vec2(cos(an),sin(an))*r)-t.r,1.5);}av/=12.;a=vec4(s*.5+.5,min(dot(s,s),1.),clamp(.75-av*.55,0.,1.));}`;

/* Ambient visibility along ±x ±y ±z, cone-traced through the voxelised hull. */
const BAKE_AO = `in vec2 vUv; layout(location=0) out vec4 oP; layout(location=1) out vec4 oN; uniform sampler3D uOcc; uniform vec3 uDim; uniform float uZ;
void main(){vec3 p=vec3(vUv,uZ),P=vec3(0),N=vec3(0),wp=vec3(0),wn=vec3(0);float md=max(uDim.x,max(uDim.y,uDim.z));
 for(int i=0;i<34;i++){float z=1.-(float(i)+.5)/17.,s=sqrt(max(0.,1.-z*z)),a=float(i)*2.39996;vec3 d=vec3(cos(a)*s,sin(a)*s,z);float T=1.,t=1.3;
  for(int j=0;j<11;j++){vec3 q=p+d*t/uDim;if(any(lessThan(q,vec3(0)))||any(greaterThan(q,vec3(1)))||t>md)break;float l=max(0.,log2(t*.42));T*=1.-clamp(textureLod(uOcc,q,l).r*(1.15+l*.35),0.,1.);if(T<.02)break;t*=1.38;}
  vec3 u=max(d,0.),v=max(-d,0.);P+=u*T;wp+=u;N+=v*T;wn+=v;}
 oP=vec4(P/wp,1);oN=vec4(N/wn,1);}`;
/* Practical lights (hangar, windows, work lights) injected with visibility. rgb irradiance, plus dominant direction. */
const BAKE_PL = `in vec2 vUv; layout(location=0) out vec4 oC; layout(location=1) out vec4 oD; uniform sampler3D uOcc; uniform vec3 uDim,uMin,uSize; uniform float uZ; uniform vec4 uGp[64]; uniform vec4 uGc[64]; uniform int uN;
void main(){vec3 uv=vec3(vUv,uZ),p=uMin+uv*uSize,C=vec3(0),D=vec3(0);float vx=uSize.z/uDim.z;for(int i=0;i<64;i++){if(i>=uN)break;vec3 L=uGp[i].xyz-p;float d=length(L),R=uGp[i].w;if(d>R)continue;L/=max(d,1e-3);float T=1.;
  float n=min(d/vx,24.);for(float t=1.5;t<n-1.;t+=1.2)T*=1.-textureLod(uOcc,(p+L*t*d/n-uMin)/uSize,0.).r*.8;float f=1.-d*d/(R*R);vec3 c=uGc[i].rgb*T*f*f/(d*d+vx*vx);C+=c;D+=L*dot(c,vec3(.33));}
 oC=vec4(C,1);oD=vec4(length(D)>0.?D/max(1e-6,dot(C,vec3(.33))):vec3(0),1);}`;

const VS = `#include <frame>
layout(location=0) in vec3 aP; layout(location=1) in vec2 aUv; layout(location=2) in vec4 aN; layout(location=3) in vec4 aM;
layout(location=4) in vec4 iX; layout(location=5) in vec4 iY; layout(location=6) in vec4 iZ; layout(location=7) in vec4 iS; // rows of the sub-part transform (turrets); iS = ship row, muzzle heat
uniform sampler2D uShips; 
#ifdef BONES
uniform mat4 uBone[BONES];
#endif
vec3 qrot(vec4 q,vec3 v){vec3 t=2.*cross(q.xyz,v);return v+t*q.w+cross(q.xyz,t);}
`;
const VS_MAIN = VS + `
#ifdef BONES
out vec3 vB,vBN; flat out float vYc; flat out vec4 vPl; // bone space, height of the conduit above this part's emitter face; plate of a petal: mid height, half width, end, bone
#endif
out vec3 vR,vL,vN; out vec2 vUv; out float vVar; flat out vec4 vM; flat out ivec2 vI; // ship row, 1 = body (baked volumes valid)
void main(){int row=int(iS.x+.5);vec4 a=texelFetch(uShips,ivec2(0,row),0),q=texelFetch(uShips,ivec2(1,row),0);vec3 p=aP,n=aN.xyz/127.;int vol=1;
#ifdef BONES
 int b=int(aN.w+.5);vB=aP;vBN=n;vYc=0.;vPl=vec4(0);if(b>0){p=(uBone[b]*vec4(p,1)).xyz;n=mat3(uBone[b])*n;vol=0;int s=(b-1)%5;vYc=(s==0?-26.:s==1?-12.:s==2?22.:s==3?-6.:28.)-44.;vPl=vec4(s==0?0.:vYc+56.,s==0?112.:s<3?246.:170.,s==0?2050.:s<3?940.:600.,float(b));}
#endif
 vec4 P=vec4(p,1);p=vec3(dot(iX,P),dot(iY,P),dot(iZ,P));n=vec3(dot(iX.xyz,n),dot(iY.xyz,n),dot(iZ.xyz,n))/length(vec3(iX.x,iY.x,iZ.x)); // |n| carries edge wear: undo the sub-part scale
 vL=p;vN=n;vUv=aUv;vVar=max(aM.z,0.)/127.;vM=vec4(aM.x,aM.y/127.,iS.y,iS.z);vI=ivec2(row,vol);
 vR=qrot(q,p*a.w)+a.xyz;gl_Position=uProj*vec4(mat3(uView)*vR,1.);}`;
const VS_SHADOW = VS + `uniform mat4 uSh; 
#ifdef DAMAGE
out vec3 vL; flat out vec4 vCut; flat out vec4 vS; flat out int vRow; flat out float vMat;
#endif
void main(){int row=int(iS.x+.5);vec4 a=texelFetch(uShips,ivec2(0,row),0),q=texelFetch(uShips,ivec2(1,row),0);vec3 p=aP;
#ifdef BONES
 int b=int(aN.w+.5);if(b>0)p=(uBone[b]*vec4(p,1)).xyz;
#endif
 vec4 P=vec4(p,1);p=vec3(dot(iX,P),dot(iY,P),dot(iZ,P));
#ifdef DAMAGE
 vMat=iS.z>1.5?99.:aM.x;vL=p;vCut=texelFetch(uShips,ivec2(3,row),0);vS=texelFetch(uShips,ivec2(2,row),0);vRow=row;
#endif
 gl_Position=uSh*vec4(qrot(q,p*a.w)+a.xyz,1);}`;

/* shared by the main and shadow passes: break plane and burn holes */
const DMG = `
uniform sampler2D uShips; uniform highp sampler3D uNoise3D; uniform highp sampler3D uOcc;
float n3(vec3 p){return textureLod(uNoise3D,p,0.).b;}
// jagged break surface: blocky (decks and frames fail as units) + torn plating
float cutOff(vec3 p,float s){vec2 d=floor(vec2(p.x/11.,p.y/6.)/s);float a=(fract(sin(dot(d,vec2(12.98,78.23)))*4375.5)-.5)*15.+(fract(sin(floor(p.y/3./s)*57.3)*917.)-.5)*5.;return s*(a+(n3(p/s/92.)-.5)*44.+(n3(p/s/19.)-.5)*9.);}
float cutDist(vec3 p,vec4 cut,float s){return cut.x*(p.z-cut.y)+cut.x*cutOff(p,s);} // >0: kept
// wreckage geometry exists only inside the hull volume near the break
bool outsideHull(vec3 p,vec4 cut,vec3 mn,vec3 sz){vec3 q=vec3(p.xy,cut.y+cut.x*9.*cut.w);if(textureLod(uOcc,(q-mn)/sz,0.).r<.6)return true;q.z=cut.y+cut.x*max(9.*cut.w,cut.x*(p.z-cut.y));return textureLod(uOcc,(q-mn)/sz,0.).r<.93;}
// normalised distance to burn i with a ragged outline: long tears between sectors (direction noise) + broken edges (cells)
float burnD(vec3 p,vec4 b){vec3 r=p-b.xyz;float l=length(r);vec3 u=r/max(l,1e-3);return l/b.w*(1.+(n3(u*.42+b.xyz*.013)-.5)*1.5+(textureLod(uNoise3D,p/b.w*.31+b.zxy*.017,0.).a-.5)*.75+(n3(p/b.w*1.1)-.5)*.3);}
`;
const FS_SHADOW = `#ifdef DAMAGE
in vec3 vL; flat in vec4 vCut; flat in vec4 vS; flat in int vRow; flat in float vMat; uniform vec3 uVMin,uVSize;${DMG}
void main(){float s=vCut.w;if(vMat>90.)return;if(int(vMat+.5)==INNER_){if(outsideHull(vL,vCut,uVMin,uVSize))discard;return;}if(vCut.x!=0.&&cutDist(vL,vCut,s)<0.)discard;int n=int(vS.w+.5);for(int i=0;i<8;i++){if(i>=n)break;vec4 b=texelFetch(uShips,ivec2(5+i,vRow),0);if(length(vL-b.xyz)<b.w*1.6&&burnD(vL,b)<.42)discard;}}
#else
void main(){}
#endif`;

const FS_MAIN = `#include <frame>
#include <math>
#include <hash>
#include <light>
#ifdef BONES
in vec3 vB,vBN; flat in float vYc; flat in vec4 vPl;
#endif
in vec3 vR,vL,vN; in vec2 vUv; in float vVar; flat in vec4 vM; flat in ivec2 vI;
layout(location=0) out vec4 o;
uniform sampler2DArray uTexA,uTexB; uniform sampler2DShadow uShadow; uniform mat4 uShM[4]; uniform vec4 uShT[4]; // tile offset.xy, scale, texel world size
uniform sampler3D uAoP,uAoN,uPlC,uPlD; uniform vec3 uVMin,uVSize; uniform float uVox; uniform vec4 uPal[16],uPar[16]; uniform vec4 uTile; // 1/tile sizes L,M,S ; feature scale
uniform vec4 uSoot; // z0,z1 of engine soot gradient, amount, ambient fill
uniform vec4 uCity; // inhabited-hull lights: cell size, share of lit blocks, pixel/cell ratio where they fade in, power
uniform vec3 uEngCol,uWinA,uWinB; uniform vec4 uBand[4]; // painted bands: z0,z1, min |x| or y selector, strength (negative = dark paint)
#ifndef DAMAGE
uniform sampler2D uShips; uniform highp sampler3D uNoise3D; float n3(vec3 p){return textureLod(uNoise3D,p,0.).b;}
#else
${DMG}
#endif
vec3 qrot(vec4 q,vec3 v){vec3 t=2.*cross(q.xyz,v);return v+t*q.w+cross(q.xyz,t);} vec3 qinv(vec4 q,vec3 v){return qrot(vec4(-q.xyz,q.w),v);}
float nn(vec3 p){return texture(uNoise3D,p).b;}
vec3 gP,gN; // ambient visibility cube at this point
float vis(vec3 d){vec3 s=d*d;return dot(s,mix(gN,gP,step(0.,d)));}
#ifdef BONES
// moving parts have no baked volume: test the ray against the petal's own plate, so lights do not shine through it
uniform mat4 uBone[BONES];
float plate(vec3 L){if(vPl.w<.5)return 1.;vec3 l=L*mat3(uBone[int(vPl.w+.5)]);float t=(vPl.x-vB.y)/(abs(l.y)<1e-3?1e-3:l.y);if(t<=0.)return 1.;vec3 h=vB+l*t;return 1.-smoothstep(0.,16.,min(vPl.y-abs(h.x),min(h.z+50.,vPl.z-h.z)));}
#else
#define plate(L) 1.
#endif
float shadow(vec3 r,vec3 n,float nl){for(int c=0;c<4;c++){vec3 q=r+n*uShT[c].w*(1.2+2.2*(1.-nl));vec3 s=(uShM[c]*vec4(q,1)).xyz;if(max(abs(s.x),abs(s.y))<.985&&abs(s.z)<1.){vec2 uv=(s.xy*.5+.5);float z=s.z*.5+.5-.00002;float t=1./uShT[c].z,a=0.;
  vec2 b=floor(uv*uShT[c].z-.5)+.5,f=uv*uShT[c].z-b;vec2 w0=(3.-2.*f),w1=(1.+2.*f);vec2 u0=(2.-f)/w0-1.,u1=f/w1+1.; // 3x3 tent, 4 bilinear fetches
  #define TP(o,w) a+=w*textureLod(uShadow,vec3((b+o)*t*.5+uShT[c].xy,z),0.);
  TP(u0,w0.x*w0.y)TP(vec2(u1.x,u0.y),w1.x*w0.y)TP(vec2(u0.x,u1.y),w0.x*w1.y)TP(u1,w1.x*w1.y)return a/16.;}}return -1.;}
vec3 envB(vec3 f0,float r,float nv){vec4 c=r*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04);float a=min(c.x*c.x,exp2(-9.28*nv))*c.x+c.y;vec2 ab=vec2(-1.04,1.04)*a+c.zw;return f0*ab.x+ab.y;}
/* far windows: individual panes merge into fewer, equally bright points as the pixel grows, so distant ships keep their pin-prick lights instead of turning into glowing tiles */
vec3 farWin(vec2 q,float s,float seed){vec2 c=q/s,i=floor(c),f=fract(c)-.5;float h=hash12(i+seed*91.+s*7.),p=.16;float on=step(h,p)*smoothstep(.42,.12,length(f*vec2(1.,1.25)));return mix(uWinA,uWinB,step(.75,hash12(i*3.1+seed*13.)))*on*(.25+1.5*h/p)*min(1.,.62+.38/s);}
/* Inhabited hull: pin-pricks of light in short runs along the decks, clustered. Points keep about one pixel, their number falls with distance. */
vec3 specks(vec2 uv,float cell,float seed,float dens){vec2 q=uv/cell,fw=fwidth(q);float L=max(log2(max(fw.x,fw.y)*2.2),0.),k=floor(L);vec3 c=vec3(0);for(int j=0;j<2;j++){float s=exp2(k+float(j));vec2 p=q/s+seed*31.,i=floor(p),f=fract(p)-.5;float run=hash12(vec2(floor(i.x/6.)+s*3.,i.y*7.+seed*91.)),blk=hash12(floor(i/vec2(13.,5.))+s*17.+seed*53.),h=hash12(i+s*5.);
  float on=step(run,.42)*step(blk,dens)*step(h,.62)*smoothstep(.46,.10,length(f*vec2(1.,1.3)));c+=(j==0?1.-(L-k):L-k)*on*mix(uWinA,uWinB,step(.86,hash12(i*3.1+7.)))*(.16+1.7*pow(hash12(i*1.7+3.),4.));}return c;}
/* Lit window rows. uv in metres, decks 3.4 m, pitch 2.6 m. Whole compartments are lit or dark together; fades to a correct average when windows become sub-pixel. */
vec3 windows(vec2 uv,vec3 v,vec3 T,vec3 B,vec3 N,float power,float seed,out float glass){
 vec2 cell=vec2(1.3,1.99),q=uv/cell,id=floor(q),f=fract(q)-.5;vec2 fw=fwidth(q);float room=floor((id.x+hash12(vec2(id.y,seed*91.))*7.)/(3.+floor(hash12(vec2(id.y,seed*17.))*6.)));
 float h=hash12(vec2(room,id.y+seed*337.)),h2=hash12(id+seed*51.),lit=step(h,.46)*step(h2,.88)+step(.985,h2);float tone=hash12(vec2(room*3.+1.,id.y+seed*77.)),br=mix(.35,1.5,tone*tone)*mix(.75,1.15,h2);
 vec2 hw=vec2(.24,.135);f.y+=.08;vec2 e=smoothstep(hw+fw*.5+.012,hw-fw*.5-.012,abs(f));float m=e.x*e.y;glass=m*smoothstep(1.2,.3,max(fw.x,fw.y));
 vec3 c=mix(uWinA,uWinB,step(.72,hash12(vec2(room+9.,id.y*3.+seed*13.))));
 // shallow room behind the pane
 vec3 vt=vec3(dot(v,T),dot(v,B),max(dot(v,N),.12));vec2 in2=f-vt.xy/vt.z*.32;float room2=mix(.30,1.15,smoothstep(-.35,.30,in2.y))*(.8+.35*sin(in2.x*17.+h2*40.));
 float far=smoothstep(.35,1.1,max(fw.x,fw.y));vec3 near=c*lit*br*m*mix(room2,1.,smoothstep(.05,.3,fw.y));float L=max(log2(max(fw.x,fw.y)*2.6),0.),k=floor(L);vec3 avg=mix(farWin(q,exp2(k),seed),farWin(q,exp2(k+1.),seed),L-k);return mix(near,avg,far)*power;}
#ifdef DAMAGE
float bM_(vec3 p){return smoothstep(.35,.75,textureLod(uNoise3D,p*.9,0.).a);}
// fires burning in pockets behind the opening
float fireAt(vec3 q,float s){return pow(saturate((n3(q/s/83.+3.1)*.72+n3(q/s/19.)*.28-.55)*5.5),1.6);}
/* What you see through a hole: decks, bulkheads and frames intersected analytically, lit by the sun through the opening (normal O) and by fires inside. */
vec3 innards(vec3 p,vec3 d,vec3 O,vec3 sun,float s,float heat){vec3 cell=vec3(9.,6.,8.)*s,id=1./(abs(d)+1e-4),sg=sign(d),q=p;float t=0.;
 for(int i=0;i<7;i++){vec3 g=(floor(q/cell+sg*1e-3)+step(0.,d))*cell;vec3 tt=abs(g-q)*id+1e-3;float m=min(tt.x,min(tt.y,tt.z));q+=d*m;t+=m;vec3 ax=step(tt,vec3(m+1e-5));vec3 cid=floor((q+d*.01)/cell);float h=hash13(cid*vec3(1.,3.,7.)+ax*19.);
  vec2 u=ax.x>.5?q.yz:ax.y>.5?q.xz:q.xy;float torn=n3(q/s/23.);bool solid=(ax.y>.5?h<.9:h<.5)&&torn>.40;vec2 fr=abs(fract(u/(s*vec2(2.4,2.)))-.5);bool rib=max(fr.x,fr.y)>.455;if(!solid&&!(rib&&h<.85))continue;
  float dep=max(dot(p-q,O),0.),f=fireAt(q,s)*exp(-dep/(30.*s));vec3 a=vec3(.13,.125,.12)*(.25+1.3*textureLod(uTexB,vec3(u*.045/s,2.),1.5).r)*(.6+.8*textureLod(uTexA,vec3(u*.045/s,2.),1.5).a);
  float so=dot(sun,O),lit=so>0.?smoothstep(1.1,.25,dep*length(sun-O*so)/so/(5.*s)):0.;vec3 nn=-ax*sg;float fl=smoothstep(.44,.66,n3(q/s/140.+3.1));return a/PI*(uSunCol*lit*max(dot(nn,sun),0.)+vec3(.06)+heat*blackbody(1750.)*(7.*fl+9.*f)*exp(-dep/(26.*s)))+heat*blackbody((1350.+1050.*f)*mix(.72,1.,saturate(heat*1.4)))*f*f*6.*step(.4,h);}
 return heat*vec3(.012,.0035,.001);}
#endif
void main(){
 int vRow=vI.x;float vVol=float(vI.y);vec4 vQ=texelFetch(uShips,ivec2(1,vRow),0),vS=texelFetch(uShips,ivec2(2,vRow),0),vX=vec4(0);
#ifdef DAMAGE
 vec4 vCut=texelFetch(uShips,ivec2(3,vRow),0);
#endif
#ifdef BONES
 vX=texelFetch(uShips,ivec2(4,vRow),0);
#endif
 vec3 V=normalize(-vR);float nl0=length(vN);float edge=smoothstep(.02,.16,1.-nl0);vec3 N=vN/max(nl0,1e-4);vec3 v=qinv(vQ,V);
 int m=int(vM.x+.5);float seed=vM.y,heat=0.;vec3 emis=vec3(0);bool back=!gl_FrontFacing,crown=vM.w>1.5; // crown: torn plating around a hit
 float fs=uTile.w; // feature scale: 1 for capital ships, ~.05 for fighters
#ifdef DAMAGE
 float rim=0.,soot2=0.,torn=0.;vec3 glowE=vec3(0);
 vec3 sunB=qinv(vQ,uSunDir);
 if(m==INNER_){if(outsideHull(vL,vCut,uVMin,uVSize))discard;if(dot(N,v)<0.)N=-N;back=false;}
 else if(vCut.x!=0.&&!crown){float cd=cutDist(vL,vCut,vCut.w);if(cd<0.)discard;
  // inner end caps of hull blocks count as open structure too
  bool cap=N.z*vCut.x<-.85&&cd<60.*vCut.w&&!outsideHull(vL,vCut,uVMin,uVSize);
  if(back||cap){ // looking through the break into the hull: continue the ray from the break plane
   float dz=dot(-v,vec3(0,0,1));float tt=abs(dz)>1e-3?(vL.z-vCut.y)/dz:0.;tt=clamp(tt,0.,140.*vCut.w);vec3 e=vL+v*tt;o=vec4(innards(e,-v,vec3(0,0,-vCut.x),sunB,vCut.w,vCut.z),1);return;}
  float w=vCut.w;soot2=smoothstep(55.*w,4.*w,cd+(n3(vL/w/31.)-.5)*50.*w);rim=smoothstep(2.4*w,.0,cd+(n3(vL/w/9.)-.5)*2.*w);float pt=smoothstep(.50,.68,n3(vL/w/37.+1.7));glowE+=blackbody(1150.+850.*rim*pt*vCut.z)*rim*rim*rim*pt*vCut.z*vCut.z*8.;}
 if(crown){float k=vVar,hz=vM.z;rim=.35+.5*k;torn=.5;soot2=.86-.35*k;glowE+=blackbody(900.+1000.*hz*k)*k*k*k*hz*hz*9.*smoothstep(.46,.66,n3(vL/vCut.w/29.));} // ragged ends stay hot longest
 int nb=crown?0:int(vS.w+.5);for(int i=0;i<8;i++){if(i>=nb)break;vec4 b=texelFetch(uShips,ivec2(5+i,vRow),0);vec3 rel=vL-b.xyz;float dl=length(rel);if(dl>b.w*3.6)continue;float age=texelFetch(uShips,ivec2(13+i/4,vRow),0)[i&3],d=burnD(vL,b);
  float hot=exp(-age*.6),em=exp(-age/10.);vec3 u=rel/max(dl,1e-3);
  if(d<.42){o=vec4(innards(vL,-v,N,sunB,clamp(b.w/16.,.05,1.),mix(.10,1.,em)),1);return;}
  // only parts of the lip still glow; around it bare scorched metal, then soot thrown outwards in rays
  float r1=smoothstep(.56,.42,d),pt=smoothstep(.50,.68,n3(u*.31+b.xyz*.1)),ray=n3(u*1.15+b.zxy*.021)*.65+n3(u*3.1+b.yzx*.03)*.35;rim=max(rim,smoothstep(.72,.42,d+(ray-.5)*.6));
  glowE+=blackbody(950.+1150.*hot*r1)*r1*r1*(hot*9.+em*.8)*pt*(.2+1.6*bM_(vL/b.w));
  soot2=max(soot2,smoothstep(1.,.12,(dl/b.w-.42)/(.35+2.9*smoothstep(.34,.72,ray)))*(.80+.4*n3(vL/b.w*.8)));torn=max(torn,smoothstep(1.,.5,d));}
 if(back)N=-N;
#else
 if(back)N=-N;
#endif
 /* tangent frame from uv derivatives */
 vec3 px=dFdx(vL),py=dFdy(vL);vec2 ux=dFdx(vUv),uy=dFdy(vUv);vec3 Ng=N;float det=ux.x*uy.y-uy.x*ux.y;vec3 T=(px*uy.y-py*ux.y)*sign(det),B=(py*ux.x-px*uy.x)*sign(det);T=T-N*dot(N,T);T/=max(length(T),1e-9);B=B-N*dot(N,B);B/=max(length(B),1e-9);
 vec4 pal=uPal[m],par=uPar[m];float metal=par.x,wear=par.w;vec3 alb=pal.rgb;float rough=pal.a;vec2 uv=vUv;
 /* three scales of baked detail */
 int lay=int(par.y+.5);float relief=par.z*(1.-edge*.85);vec2 uL=uv*uTile.x,uM=uv.yx*uTile.y+seed*7.3,uS=uv*uTile.z+seed*3.1;
 vec4 aL=texture(uTexA,vec3(uL,float(lay))),bL=texture(uTexB,vec3(uL,float(lay))),aM=texture(uTexA,vec3(uM,float(min(lay+1,2)))),bM=texture(uTexB,vec3(uM,float(min(lay+1,2)))),aS=texture(uTexA,vec3(uS,3.)),bS=texture(uTexB,vec3(uS,3.));
 vec2 sl=(aL.xy*2.-1.)*relief+(aM.yx*2.-1.)*relief*.55+(aS.xy*2.-1.)*.45;
 float var=(max(aL.z-dot(aL.xy*2.-1.,aL.xy*2.-1.),0.)*relief*relief+max(aM.z-dot(aM.xy*2.-1.,aM.xy*2.-1.),0.)*relief*relief*.3+max(aS.z-dot(aS.xy*2.-1.,aS.xy*2.-1.),0.)*.2);
 float cav=mix(1.,saturate(aL.w*1.35),.75*min(relief,1.))*mix(1.,saturate(aM.w*1.3),.45*min(relief,1.));
 float av=(bL.r-.5)*1.+(bM.r-.5)*(m<=1?.16:.45)+(bS.r-.5)*.40+(seed-.5)*.24;if(seed>.94)av-=.28;
 float rv=(bL.g-.5)*.8+(bM.g-.5)*.4+(bS.g-.5)*.5;
 /* weathering: broad stains, streaks running aft, soot near the engines */
 vec3 wp=vL/fs;float st=nn(vec3(wp.x/37.+.3,wp.y/31.,wp.z/420.)),st2=nn(vec3(wp.x/11.,wp.y/9.+.4,wp.z/170.)),big=nn(wp/330.);float grime=smoothstep(.50,.78,st*.55+st2*.35+big*.25+(1.-cav)*.35);
 float dirt=wear*(grime*.55+saturate((1.-cav)*1.1)*.55);float so=uSoot.z*smoothstep(uSoot.x,uSoot.y,vL.z+(st-.5)*120.*fs)*(.35+.9*st2);
 float bare=saturate(bL.b*wear*.8+bM.b*wear*.4+smoothstep(.35,.95,bS.b)*wear*.55);float worn=smoothstep(.40,.66,nn(wp/7.3+.7)*.6+nn(wp/29.+.2)*.4);bare=max(bare,edge*smoothstep(.42,.74,bS.g*.6+bS.a*.45+.12)*worn*wear);
 float chip=smoothstep(.62,.80,bS.a*.42+(1.-cav)*.55+edge*.45*worn+nn(wp/5.1+.3)*.34+grime*.08);if(m==STRIPE_)alb=mix(alb,uPal[0].rgb,chip*.85);
 if(m==0){for(int i=0;i<4;i++){vec4 b=uBand[i];if(b.w==0.)continue;float w=smoothstep(-.02,.02,(vL.z-b.x)/fs)*smoothstep(.02,-.02,(vL.z-b.y)/fs);if(b.z!=0.)w*=step(0.,(vL.y-abs(b.z)+100.*fs)*sign(b.z));alb=mix(alb,b.w>0.?uPal[STRIPE_].rgb:uPal[1].rgb,w*abs(b.w)*(1.-chip*.85));}}
 alb*=max(.25,1.+av*1.15)*(m<=1?mix(1.,.72+.28*cav,relief):1.)*(1.-edge*.22*(1.-worn));alb=mix(alb,alb*vec3(.55,.51,.46)*.62,saturate(dirt));alb=mix(alb,vec3(.018),saturate(so)*.8);
 if(m<=1){alb=mix(alb,mix(vec3(.05,.05,.055),vec3(.62,.60,.55),step(luma(alb),.16)),bL.a*.62*(1.-vM.w)*(1.-grime*.5));}
 rough=clamp(rough+rv*.42+dirt*.18+so*.2,.16,.95);
 vec3 bm=vec3(.46,.45,.43)*(.75+.5*bS.r);
#ifdef DAMAGE
 soot2=saturate(soot2);alb=mix(alb,vec3(.014,.013,.012),soot2*.93);rough=mix(rough,.85,soot2*.8);bare*=1.-soot2*.7;bare=max(bare,rim*.6*(1.-soot2*.5));
 if(torn>0.||rim>0.){vec3 g=vec3(n3(vL/fs/2.1),n3(vL/fs/2.1+.37),n3(vL/fs/2.1+.71))-.5;N=normalize(N+(g-N*dot(g,N))*2.2*max(torn,rim));sl*=1.-torn*.5;}
#endif
 metal=mix(metal,1.,bare);vec3 dif=mix(alb,vec3(0),metal),f0=mix(vec3(.045),mix(alb,bm,bare),metal);rough=mix(rough,.34+.2*bS.g,bare);
 if(vM.w>.5&&m==STEEL_){float ms=smoothstep(.55,.95,vVar);f0*=mix(1.,.16,ms);rough=mix(rough,.78,ms);} // powder-blackened muzzles
 vec3 n=normalize(N-T*sl.x-B*sl.y);
 // specular anti-aliasing: sub-pixel normal variation becomes roughness
 vec3 dn=fwidth(N);float a2=rough*rough;a2=sqrt(min(1.,a2*a2+min(var*1.6+dot(dn,dn)*.35*(1.-edge*.5),.45)));rough=sqrt(a2);
 float nv=max(dot(n,v),.02);if(dot(n,v)<0.){n=normalize(n-v*dot(n,v)*1.02);}
 /* visibility */
 vec3 vuv=(vL+Ng*uVox*1.25-uVMin)/uVSize;gP=vec3(1);gN=vec3(1);vec3 plC=vec3(0),plD=vec3(0);if(vVol>.5){gP=texture(uAoP,vuv).rgb;gN=texture(uAoN,vuv).rgb;plC=texture(uPlC,vuv).rgb;plD=texture(uPlD,vuv).rgb;}
 float ao=vis(n)*cav,sunlit=0.;vec3 sunL=qinv(vQ,uSunDir);float snl=dot(Ng,sunL),nl=dot(n,sunL);vec3 col=vec3(0);
 if(nl>0.&&snl>-.02){float sh=shadow(vR,qrot(vQ,Ng),max(snl,0.));if(sh<0.)sh=smoothstep(.12,.55,vis(sunL));sh*=smoothstep(-.02,.06,snl);sunlit=sh*min(1.,nl*2.);if(sh>0.)col+=ggx(n,v,sunL,dif,f0,rough)*uSunCol*sh*mix(cav,1.,.28);}
 /* light from the planet: a very broad source, occluded directionally */
 {vec3 L=qinv(vQ,uPlanetLightDir);float w=.42,e=saturate((dot(n,L)+w)/(1.+w));e*=e*(1.25-.25*e);float oc=mix(vis(L),vis(n),.5)*cav*mix(.2,1.,plate(L));vec3 rr=reflect(-v,n);float s=smoothstep(.15-.9*rough,.75+.25*rough,dot(rr,L))*mix(1.,vis(rr),.8);col+=uPlanetLightCol*(dif/PI*e*oc+envB(f0,rough,nv)*s*oc/(PI*.62));}
 /* moving lights: explosions, engines, muzzle flashes */
 for(int i=0;i<8;i++){if(uLightCol[i].a<.5)break;vec3 l=uLightPos[i].xyz-uCamPos-vR;float d2=dot(l,l),r2=uLightPos[i].w*uLightPos[i].w;vec3 E=uLightCol[i].rgb/(d2+r2+1e-4);if(max(E.r,max(E.g,E.b))<2e-4)continue;vec3 L=qinv(vQ,l*inversesqrt(d2+1e-6));float rs=min(.95,rough+.35*sqrt(r2/(d2+r2)));col+=ggx(n,v,L,dif,f0,rs)*E*min(1.,vis(L)*1.35)*plate(L);}
 /* built-in practical lights, starlight */
 {float pd=length(plD);vec3 L=plD/max(pd,1e-3);col+=dif/PI*plC*vS.y*mix(.35,max(dot(n,L),0.)*1.4+.1,saturate(pd))*cav;col+=(dif*.9+envB(f0,rough,nv)*.6)*uSoot.w*ao;}
#ifdef BONES
 float ch=vX.y,ss=length(vL.xy)>660.?-length(vL.xy):vL.z-2300.,wave=pow(.5+.5*sin(ss*.0045-uTime*5.5),5.);vec3 cc=mix(mix(vec3(1.,.36,.10),vec3(1.,.66,.40),smoothstep(.1,.5,ch)),vec3(.60,.80,1.08),smoothstep(.40,.9,ch)); // ember → amber → blue-white
 { // work lights: small pools, scattered irregularly over decks and trenches
  vec2 w=vVol>.5?vec2(vL.z,atan(vL.y,vL.x)*max(length(vL.xy),60.)):vec2(vB.z,vB.x),q=w/vec2(74.,58.);vec2 i=floor(q);vec3 e=vec3(0);for(int j=0;j<4;j++){vec2 g=floor(q-.5)+vec2(j&1,j>>1),h=hash22(g+(vVol>.5?3.:vYc));if(h.x>.46)continue;vec2 r=(q-g-.25-.5*h.yx)*vec2(74.,58.);float d2=dot(r,r);e+=mix(uWinA,vec3(3.,2.9,2.7),step(.30,h.x))*(420./(d2+420.))*exp(-d2/2600.)*(.4+h.y);}
  if(m<=3)col+=dif/PI*e*vS.y*.85*cav*(1.-.9*sunlit);}
 if(vVol<.5){ // the conduit lights its own trench
  vec2 r=vec2(-vB.x,vYc-vB.y);float d=length(r);vec3 bn=normalize(vBN);float f=max(dot(bn.xy,r/max(d,1.)),0.)*step(vB.y,vYc+52.);col+=(dif/PI+f0*.12)*cc*f*(16./(d+14.))*(.8+ch*(5.+ch*42.)*(.35+1.3*wave))*cav;}
#endif
 if(m<=2&&uCity.y>0.){float a=vS.y*(1.-vM.w)*smoothstep(uCity.z,uCity.z*3.,max(fwidth(uv.x),fwidth(uv.y))/uCity.x);if(a>0.){float mac=smoothstep(.44,.62,n3(vL/(uCity.x*230.)+.37));emis+=specks(uv.yx,uCity.x,seed,uCity.y*(.12+1.5*mac))*a*uCity.w*(1.-.6*sunlit);}}
 /* emitters */
 if(m==WIN_){float gl;vec3 w=windows(uv,v,T,B,Ng,vS.y,vS.z+seed,gl);col=mix(col,col*.25+envB(vec3(.05),.1,nv)*uPlanetLightCol*.1,gl);emis+=w;}
 else if(m==ENG_){float t=vS.x,k=vVar;vec3 hot=uEngCol*uEngCol*1.15;if(k>.9){ // injector plate: rings of ports, brightest in the annulus
   float r=vUv.x,a=vUv.y/.6/6.2831853;vec2 g=vec2(r*22.,a*floor(8.+r*70.));vec2 c=abs(fract(g)-.5);float port=mix(.45,1.,smoothstep(.46,.25,max(c.x,c.y)));port=mix(port,.8,smoothstep(.25,.8,fwidth(g.x)));float ann=smoothstep(.16,.27,r)*smoothstep(.61,.47,r);emis+=mix(hot,vec3(1),.35*ann)*(6.+105.*ann*port*(.7+.6*bM.r))*t*t;}
  else{float str=.55+.9*nn(vec3(vUv.y*2.3,vUv.x*.25,seed*7.));emis+=mix(hot,uEngCol,k)*(pow(k,2.6)*42.*str+k*k*2.)*t*t;}emis+=vec3(1.,.32,.08)*k*k*.35*(.15+t);}
 else if(m==GLASS_){float fr=pow(1.-nv,4.);vec3 rr=reflect(-v,n);emis+=vec3(.10,.13,.17)*fr*.35*(.4+.6*vis(rr))+uWinB*vS.y*.006*smoothstep(.2,.8,nv);}
 else if(m==LAMP_)emis+=mix(uWinA,uWinB,step(.6,seed))*vVar*2.6*vS.y;
 else if(m==HEAT_){vec3 tint=mix(vec3(.62,.50,.38),vec3(.34,.36,.48),smoothstep(.35,.7,bL.r+st2*.3));col*=mix(vec3(1),tint*1.5,.6);}
 else if(m==COND_||m==EMIT_){ // energy runs inwards along the petals, then forwards along the lance; colour climbs from ember to blue-white
#ifdef BONES
  if(m==COND_){float al=vVol>.5?atan(vL.y,vL.x)*6.+vL.z*.012:vB.z*.021,sg=hash12(vec2(floor(al),seed*31.));emis+=cc*(.12+ch*(.8+ch*(4.+14.*ch))*(.35+wave*1.8))*mix(.18,1.5,sg*sg)*(.4+1.2*bM.r)*smoothstep(.5,.42,abs(fract(al)-.5));}
  else{ // glowing beds under the fins: hottest next to the conduit, every bank at its own level, a few dead
   float bank=hash12(vec2(seed*97.,vYc)),x=abs(vB.x),lv=(bank<.12?.04:.18+1.1*bank*bank)*(exp(-x/48.)*1.7+.09);emis+=cc*lv*(.02+ch*(.25+ch*(2.2+7.*ch))*(.35+1.5*wave))*(.3+1.4*bM.r)*mix(1.,n3(vL/760.)*2.,.8);}
#endif
  }
 
#ifdef DAMAGE
 else if(m==INNER_){ // torn structure: sooty metal, lit by the fires behind it; only the ripped ends still glow
  float s=vCut.w,k=vVar,g=vCut.z,deep=smoothstep(8.*s,-34.*s,-vCut.x*(vL.z-vCut.y)),f=fireAt(vL,s),fl=smoothstep(.42,.66,n3(vL/s/140.+3.1));col*=.45+.75*n3(vL/s/9.);
  float up=.55+.45*dot(n,vec3(0,0,vCut.x));col+=dif/PI*blackbody(1800.)*g*fl*(.25+deep)*13.*up*(.6+.8*n3(vL/s/31.));
  emis+=blackbody(1000.+950.*k*g)*pow(k,6.)*g*g*4.5*smoothstep(.52,.72,n3(vL/s/27.+.3))+blackbody(1200.+900.*f*g)*f*f*g*deep*5.;
  emis+=specks(uv,2.4*s,seed,.16)*vS.y*.5*step(.5,abs(n.x)+abs(n.z));}
#endif
 else if(m==HANG_)emis+=dif*vec3(1.,.86,.66)*.55*vS.y*(.4+cav);
 if(vM.z>0.&&m==STEEL_){float hz=saturate(vM.z)*smoothstep(.72,1.,vVar);emis+=blackbody(800.+800.*hz)*hz*hz*hz*.5*(.6+.8*bM.r);}
#ifdef DAMAGE
 emis=emis*(1.-soot2)+glowE;
#endif
 col+=emis;o=vec4(min(max(col,0.),vec3(4000.)),1.);if(any(isnan(col)))o=vec4(0,0,0,1);
}`;
/* navigation lights and strobes: energy-conserving sprites, never smaller than ~1.3 px so they neither vanish nor shimmer */
const VS_LAMP = `#include <frame>
#include <hash>
layout(location=0) in vec4 aP; layout(location=1) in vec4 aC; layout(location=7) in vec4 iS; uniform sampler2D uShips; 
#ifdef BONES
uniform mat4 uBone[BONES];
#endif
flat out vec3 vC; out vec2 vP;
vec3 qrot(vec4 q,vec3 v){vec3 t=2.*cross(q.xyz,v);return v+t*q.w+cross(q.xyz,t);}
void main(){int row=int(iS.x+.5),kind=int(aC.a+.5);vec4 a=texelFetch(uShips,ivec2(0,row),0),q=texelFetch(uShips,ivec2(1,row),0),s=texelFetch(uShips,ivec2(2,row),0),c=texelFetch(uShips,ivec2(3,row),0);
 vec3 r=qrot(q,aP.xyz*a.w)+a.xyz;vec4 p=uProj*vec4(mat3(uView)*r,1);float ph=fract(uTime*(kind==1?.72:.45)+s.z*7.31+float(gl_VertexID/6)*.013),on=1.;if(kind==1)on=(smoothstep(.0,.01,ph)*smoothstep(.05,.03,ph)+smoothstep(.10,.11,ph)*smoothstep(.15,.13,ph))*2.6;else if(kind==2)on=smoothstep(0.,.12,ph)*smoothstep(.55,.4,ph);
 if(c.x!=0.&&c.x*(aP.z-c.y)<14.*c.w)on=0.;float pxw=2.*uTanHalf.y*p.w/uRes.y,size=max(aP.w*a.w*.42,pxw*1.3);float I=on*s.y*aP.w*aP.w*a.w*a.w*160./(size*size);vC=aC.rgb*min(I,160.);vec2 k=vec2(gl_VertexID%6==1||gl_VertexID%6==2||gl_VertexID%6==4?1:-1,gl_VertexID%6==2||gl_VertexID%6==4||gl_VertexID%6==5?1:-1)*2.;vP=k;
 p.xy+=k*size/(uTanHalf*1.);p.z-=.0*p.w;gl_Position=(on<=0.||p.w<.1||I<.002)?vec4(2,2,2,1):p;}`;
const FS_LAMP = `flat in vec3 vC; in vec2 vP; out vec4 o; void main(){float d=dot(vP,vP);float g=exp(-d*1.6)-.0017;if(g<=0.)discard;o=vec4(vC*g,0);}`;

/* ═════════════════════════════ 4. runtime ═════════════════════════════ */
const MAXB = 41, ROW = 16, MAXSHIPS = 96, SHTILE = 2048;
const DEFS = { INNER_: INNER, GLASS_: GLASS, STRIPE_: STRIPE, WIN_: WIN, ENG_: ENG, LAMP_: LAMP, HEAT_: HEAT, COND_: COND, EMIT_: EMIT, HANG_: HANG, STEEL_: STEEL };
/* palettes: albedo rgb + roughness  |  metalness, texture layer, relief strength, wear */
const palette = (list) => { const a = new Float32Array(64), b = new Float32Array(64); list.forEach(([id, c, r, metal, layer, relief, wear]) => { a.set([...c, r], id * 4); b.set([metal, layer, relief, wear], id * 4); }); return { a, b }; };
const PAL_A = palette([[PAINT, [.40, .405, .40], .56, 0, 0, .55, .75], [PAINT2, [.165, .175, .19], .52, 0, 1, .6, .7], [MACH, [.085, .085, .087], .5, .45, 2, .8, .6], [STEEL, [.40, .39, .375], .36, 1, 1, .25, .3], [WIN, [.05, .052, .055], .4, 0, 3, .1, .1], [GLASS, [.012, .013, .015], .07, 0, 3, .02, 0], [ENG, [.05, .05, .05], .6, 0, 2, .4, 0], [LAMP, [.02, .02, .02], .5, 0, 3, .1, 0], [HANG, [.44, .42, .38], .6, 0, 1, .5, .5], [RAD, [.06, .064, .072], .38, .3, 1, .3, .5], [STRIPE, [.46, .235, .035], .5, 0, 0, .5, .9], [COND, [.03, .03, .03], .4, 0, 1, .5, 0], [HEAT, [.40, .36, .33], .34, 1, 1, .35, .5], [INNER, [.17, .165, .155], .55, .35, 2, .7, .6], [EMIT, [.05, .05, .05], .4, .2, 1, .6, 0], [BLACK, [.012, .012, .013], .45, 0, 3, .2, 0]]);
const PAL_B = palette([[PAINT, [.158, .162, .172], .44, .22, 0, .6, .8], [PAINT2, [.070, .070, .074], .42, .3, 1, .7, .7], [MACH, [.075, .072, .070], .46, .6, 2, .85, .6], [STEEL, [.30, .29, .28], .34, 1, 1, .3, .3], [WIN, [.03, .03, .03], .4, 0, 3, .1, .1], [GLASS, [.02, .012, .01], .07, 0, 3, .02, 0], [ENG, [.05, .05, .05], .6, 0, 2, .4, 0], [LAMP, [.02, .02, .02], .5, 0, 3, .1, 0], [HANG, [.22, .20, .18], .6, 0, 1, .5, .5], [RAD, [.035, .034, .034], .36, .4, 1, .4, .5], [STRIPE, [.26, .032, .018], .48, .1, 0, .5, .9], [COND, [.03, .03, .03], .4, 0, 1, .5, 0], [HEAT, [.33, .28, .25], .34, 1, 1, .35, .5], [INNER, [.17, .165, .155], .55, .35, 2, .7, .6], [EMIT, [.045, .043, .042], .4, .3, 1, .7, 0], [BLACK, [.01, .01, .01], .45, 0, 3, .2, 0]]);
const PAL_W = palette([[PAINT, [.185, .192, .205], .48, .2, 0, .6, .7], [PAINT2, [.115, .115, .12], .42, .3, 1, .7, .7], [MACH, [.095, .092, .09], .46, .6, 2, .85, .6], [STEEL, [.30, .29, .28], .34, 1, 1, .3, .3], [WIN, [.03, .03, .03], .4, 0, 3, .1, .1], [GLASS, [.02, .012, .01], .07, 0, 3, .02, 0], [ENG, [.05, .05, .05], .6, 0, 2, .4, 0], [LAMP, [.02, .02, .02], .5, 0, 3, .1, 0], [HANG, [.22, .20, .18], .6, 0, 1, .5, .5], [RAD, [.035, .034, .034], .36, .4, 1, .4, .5], [STRIPE, [.26, .032, .018], .48, .1, 0, .5, .9], [COND, [.03, .03, .03], .4, 0, 1, .5, 0], [HEAT, [.33, .28, .25], .34, 1, 1, .35, .5], [INNER, [.17, .165, .155], .55, .35, 2, .7, .6], [EMIT, [.045, .043, .042], .4, .3, 1, .7, 0], [BLACK, [.01, .01, .01], .45, 0, 3, .2, 0]]);
const ENG_A = [.50, .74, 1.0], ENG_B = [1.0, .47, .15];
const WIN_A = [[4.2, 3.0, 1.75], [2.6, 3.2, 3.9]], WIN_B = [[4.0, 2.25, 1.0], [3.3, 1.05, .34]];
const TYPES = {
  // tile = texture repeat in metres (coarse, medium, micro) + feature scale; soot = z range of engine soot + amount; win = the two lamp colours
  aegis: { build: aegis, minSize: .15, pal: PAL_A, eng: ENG_A, tile: [64, 19, 3.3, 1], vox: 216, soot: [-300, -430, .55], win: WIN_A, city: [2.6, .06, .07, .5], bands: [[352, 372, 0, .9], [376, 380, 0, .9], [-330, -318, 0, .8], [60, 74, 0, -.8]] },
  lancer: { build: lancer, minSize: .08, pal: PAL_A, eng: ENG_A, tile: [46, 14, 3, .75], vox: 168, soot: [-96, -146, .5], win: WIN_A, bands: [[84, 92, 0, .9], [-20, -12, 0, .8]] },
  kestrel: { build: kestrel, pal: PAL_A, eng: ENG_A, tile: [3.4, 1.15, .42, .05], vox: 116, soot: [-3.6, -6.6, .6], win: WIN_A, fill: .05, bands: [[6.05, 6.35, 0, .9], [6.42, 6.5, 0, .9]] },
  maul: { build: maul, minSize: .3, pal: PAL_B, eng: ENG_B, tile: [80, 23, 3.6, 1.3], vox: 216, soot: [-420, -590, .5], win: WIN_B, city: [2.8, .15, .07, .8] },
  talon: { build: talon, minSize: .1, pal: PAL_B, eng: ENG_B, tile: [54, 16, 3.2, .8], vox: 176, soot: [-100, -190, .5], win: WIN_B, city: [2.2, .08, .07, .7], bands: [[150, 160, 0, .8]] },
  shrike: { build: shrike, pal: PAL_B, eng: ENG_B, tile: [3.4, 1.1, .42, .05], vox: 104, soot: [-3.6, -6.4, .6], win: WIN_B, fill: .05, bands: [[2.9, 3.05, 0, .9]] },
  worldbreaker: { build: worldbreaker, minSize: 2.6, pal: PAL_W, eng: ENG_B, tile: [260, 61, 13, 5], vox: 248, soot: [-3700, -4300, .5], win: WIN_B, city: [9, .26, .02, .8] },
};
const types = {}, turrets = {}, craters = []; let prog = {}, texA, texB, shipTex, shipData, ibuf, shadowMap;

/* upload a finished kit as a mesh; instance attributes are pointed at the shared instance buffer at draw time */
function upload(k) {
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const b1 = gl.createBuffer(), b2 = gl.createBuffer(), ib = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b1); gl.bufferData(gl.ARRAY_BUFFER, k.f, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
  gl.bindBuffer(gl.ARRAY_BUFFER, b2); gl.bufferData(gl.ARRAY_BUFFER, k.b, gl.STATIC_DRAW); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.BYTE, false, 8, 0); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.BYTE, false, 8, 4);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); if (k.cix) { gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, k.ni * 8, gl.STATIC_DRAW); gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, 0, k.ix); gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, k.ni * 4, k.cix); for (const c of k.chunks) c.first = c.first.map(x => x + k.ni); } else gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, k.ix, gl.STATIC_DRAW); for (let i = 4; i < 8; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribDivisor(i, 1); } gl.bindVertexArray(null);
  return { vao, first: k.first, chunks: k.chunks, tris: k.ni / 3, verts: k.nv };
}
function lampMesh(L) { if (!L.length) return null; const a = new Float32Array(L.length * 48); L.forEach((l, i) => { for (let j = 0; j < 6; j++) a.set([...l.p, l.size, ...l.col, l.kind], (i * 6 + j) * 8); }); const vao = gl.createVertexArray(), b = gl.createBuffer(); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16); gl.enableVertexAttribArray(7); gl.vertexAttribDivisor(7, 1); gl.bindVertexArray(null); return { vao, n: L.length * 6 }; }

/* Voxelise (surface samples), flood-fill from outside so the interior counts as solid, then bake ambient visibility and practical light volumes on the GPU. */
function voxelise(k, maxN) {
  const f = k.f, b = k.b, lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < k.nv; i++) if (!b[i * 8 + 3]) for (let a = 0; a < 3; a++) { const x = f[i * 5 + a]; if (x < lo[a]) lo[a] = x; if (x > hi[a]) hi[a] = x; }
  const vx = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / (maxN - 8), dim = [0, 1, 2].map(a => Math.ceil((hi[a] - lo[a]) / vx) + 8), min = lo.map((x, a) => (x + hi[a]) / 2 - dim[a] * vx / 2), [X, Y, Z] = dim, g = new Uint8Array(X * Y * Z);
  let c = LOD.length; while (c > 1 && LOD[c - 1] < vx * .45) c--; let cb = LOD.length; while (cb > 1 && LOD[cb - 1] < vx * 1.6) cb--; const nI = k.first[c], nB = k.first[cb], ix = k.ix, s = 1 / vx;   // the big shells are sampled finely enough to be watertight for the flood fill
  for (let i = 0; i < nI; i += 3) { const a = ix[i] * 5, p = ix[i + 1] * 5, q = ix[i + 2] * 5; if (b[ix[i] * 8 + 3]) continue; const ax = (f[a] - min[0]) * s, ay = (f[a + 1] - min[1]) * s, az = (f[a + 2] - min[2]) * s, ux = (f[p] - f[a]) * s, uy = (f[p + 1] - f[a + 1]) * s, uz = (f[p + 2] - f[a + 2]) * s, wx = (f[q] - f[a]) * s, wy = (f[q + 1] - f[a + 1]) * s, wz = (f[q + 2] - f[a + 2]) * s;
    const n = Math.max(1, Math.ceil(Math.max(Math.hypot(ux, uy, uz), Math.hypot(wx, wy, wz)) * (i < nB ? 2.6 : 1.4))); for (let e = 0; e <= n; e++) for (let h = 0; h + e <= n; h++) { const u = e / n, w = h / n; g[((az + uz * u + wz * w) | 0) * X * Y + ((ay + uy * u + wy * w) | 0) * X + ((ax + ux * u + wx * w) | 0)] = 255; } }
  // flood from a corner: 1 = outside
  const st = new Int32Array(X * Y * Z); let n = 0; const vis = g; st[n++] = 0; vis[0] = 1; const XY = X * Y; while (n) { const i = st[--n], x = i % X, y = ((i / X) | 0) % Y, z = (i / XY) | 0; if (x > 0 && !vis[i - 1]) { vis[i - 1] = 1; st[n++] = i - 1; } if (x < X - 1 && !vis[i + 1]) { vis[i + 1] = 1; st[n++] = i + 1; } if (y > 0 && !vis[i - X]) { vis[i - X] = 1; st[n++] = i - X; } if (y < Y - 1 && !vis[i + X]) { vis[i + X] = 1; st[n++] = i + X; } if (z > 0 && !vis[i - XY]) { vis[i - XY] = 1; st[n++] = i - XY; } if (z < Z - 1 && !vis[i + XY]) { vis[i + XY] = 1; st[n++] = i + XY; } }
  for (let i = 0; i < g.length; i++) g[i] = g[i] === 1 ? 0 : 255;
  return { g, dim, min, size: dim.map(d => d * vx), vx };
}
function bakeVolumes(vox, glows) {
  const [w, h, d] = vox.dim, occ = Film.texture({ w, h, d, format: 'r8', data: vox.g, filter: 'mip' }), mk = f => Film.texture({ w, h, d, format: f }), P = mk('rgba8'), N = mk('rgba8'), C = mk('rgba16f'), D = mk('rgba16f');
  const fb = gl.createFramebuffer(), gp = new Float32Array(256), gc = new Float32Array(256); glows = glows.slice(0, 64); glows.forEach((g, i) => { gp.set([...g.p, g.range], i * 4); gc.set([...g.col.map(c => c * g.range * .35), 0], i * 4); });
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, w, h); Film.state(); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  for (const [pr, a, b] of [[prog.ao, P, N], [prog.pl, C, D]]) for (let z = 0; z < d; z++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, a.tex, 0, z); gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, b.tex, 0, z); if (z) { gl.uniform1f(pr.u.uZ.loc, (z + .5) / d); } else pr.use({ uOcc: occ, uDim: vox.dim, uZ: .5 / d, uMin: vox.min, uSize: vox.size, uGp: gp, uGc: gc, uN: glows.length }); Film.fsDraw(); }
  gl.deleteFramebuffer(fb); gl.bindFramebuffer(gl.FRAMEBUFFER, null); return { occ, P, N, C, D };
}
/* impact points: area-weighted samples on large outer surfaces with a free line of sight outwards */
function sampleHits(k, vox, count, r) {
  const f = k.f, ix = k.ix, b = k.b, n = k.first[Math.max(4, LOD.findIndex(l => l <= vox.size[2] / 60))], cum = []; /* parts big enough to be hull: 4 m on capitals, ~.2 m on fighters */ let s = 0; const tri = i => [0, 1, 2].map(j => { const o = ix[i + j] * 5; return [f[o], f[o + 1], f[o + 2]]; });
  for (let i = 0; i < n; i += 3) { const m = b[ix[i] * 8 + 4]; const [A, B, C] = tri(i), a = V.len(V.cross(V.sub(B, A), V.sub(C, A))) * (b[ix[i] * 8 + 3] || m === ENG || m === RAD ? 0 : 1); s += a; cum.push(s); }
  const solid = p => { const q = p.map((x, a) => Math.floor((x - vox.min[a]) / vox.vx)); return q.some((x, a) => x < 0 || x >= vox.dim[a]) ? -1 : vox.g[(q[2] * vox.dim[1] + q[1]) * vox.dim[0] + q[0]] ? 1 : 0; };
  const out = []; let md = Math.sqrt(vox.size[0] * vox.size[2]) / Math.sqrt(count) * .55; for (let t = 0; t < count * 60 && out.length < count; t++) { if (t % (count * 6) === 0) md *= .8; const x = r() * s; let lo = 0, hi = cum.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; cum[m] < x ? lo = m + 1 : hi = m; } const [A, B, C] = tri(lo * 3); let u = r(), v = r(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const p = A.map((a, i) => a + (B[i] - a) * u + (C[i] - a) * v), nn = V.norm(V.cross(V.sub(B, A), V.sub(C, A)));
    let free = true; for (let d = 2.2; d < 40 && free; d += .9) { const e = solid(V.mad(p, nn, d * vox.vx)); if (e < 0) break; if (e) free = false; } if (!free || out.some(o => V.dist(o.p, p) < md)) continue; out.push({ p, n: nn }); }
  return out;
}

S.init = () => {
  gl = Film.gl; const T0 = performance.now(), log = [];
  prog.h = Film.program('ships-bake-height', null, BAKE_H); prog.n = Film.program('ships-bake-normal', null, BAKE_N); prog.ao = Film.program('ships-bake-ao', null, BAKE_AO); prog.pl = Film.program('ships-bake-practicals', null, BAKE_PL);
  const variants = { base: {}, dmg: { DAMAGE: 1 }, bones: { BONES: MAXB, DAMAGE: 1 } };
  for (const v in variants) { prog['main_' + v] = Film.program('ships-' + v, VS_MAIN, FS_MAIN, { ...DEFS, ...variants[v] }); prog['sh_' + v] = Film.program('ships-shadow-' + v, VS_SHADOW, FS_SHADOW, { ...DEFS, ...variants[v] }); }
  prog.lamp = Film.program('ships-lamps', VS_LAMP, FS_LAMP); prog.lampB = Film.program('ships-lamps-b', VS_LAMP, FS_LAMP, { BONES: MAXB });
  // geometry (pure JS) while the driver compiles
  for (const n in TURRETS) { const t = TURRETS[n], a = new Kit(900 + n.length), b = new Kit(950 + n.length); t.house(a); t.guns(b); for (let i = 0; i < b.nv; i++) if (b.b[i * 8 + 4] === STEEL) { const u = Math.max(0, Math.min(1, b.f[i * 5 + 2] / t.barrel * 2 - 1)); b.b[i * 8 + 6] = Math.round(127 * u * u * (3 - 2 * u)); } /* 0 at half length, 1 at the muzzle: soot and heat */ turrets[n] = { ...t, house: upload(a.finish()), guns: upload(b.finish()) }; }
  for (let i = 0; i < 2; i++) { const k = new Kit(4711 + i * 13); crater(k); craters.push(upload(k.finish())); }
  let seed = 11; for (const n in TYPES) { const t = TYPES[n], a = performance.now(), k = new Kit(seed += 7, t.minSize), info = t.build(k); k.finish(); if (k.ni > 180000) k.split(t.slice || info.length / 11); const b = performance.now(), vox = voxelise(k, t.vox), T = types[n] = { ...t, ...info, name: n, mesh: upload(k), lamps: lampMesh(k.lamps), vox, mounts: k.turrets, engines: k.engines, glows: k.glows };
    const r = Film.rng(seed * 3), hits = sampleHits(k, vox, 120, r); T.near = hits.map(h => h.p); T.hits = hits; for (const e of k.engines) T.near.push(e.p);
    S.spec[n] = { length: info.length, radius: info.radius, engines: k.engines, turrets: k.turrets.map(m => ({ p: m.p, up: m.up, barrel: turrets[m.kind].barrel * m.scale, kind: m.kind, big: m.kind !== 'pd' })), hits, emitter: info.emitter }; log.push(`${n}: ${(k.ni / 3 / 1000).toFixed(0)}k tris ${(b - a).toFixed(0)}ms vox ${vox.dim} ${(performance.now() - b).toFixed(0)}ms`);
    if (n !== 'worldbreaker') { const g = new Kit(seed * 5), s = t.tile[3]; gore(g, vox.size[0] / 2 * .72, vox.size[1] / 2 * .72, Math.max(s, .05)); T.gore = upload(g.finish()); T.goreY = vox.min[1] + vox.size[1] / 2; } }
  // plating textures
  const N = 1024, fb = gl.createFramebuffer(), H = Film.target({ w: N, h: N, colors: ['rgba16f'], filter: 'nearest', wrap: 'repeat' }), arr = () => Film.texture({ w: N, h: N, d: 4, array: true, format: 'rgba8', filter: 'mip', wrap: 'repeat', aniso: 8 }); texA = arr(); texB = arr(); Film.state();
  for (let l = 0; l < 4; l++) { H.bind(); prog.h.use({ uLayer: l, uNoise3D: Film.tex.noise3D }); Film.fsDraw(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); for (let m = 0; m < 2; m++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, (m ? texB : texA).tex, 0, l); prog.n.use({ uH: H.color[0], uMode: m }); Film.fsDraw(); } }
  texA.mips(); texB.mips(); H.free(); gl.deleteFramebuffer(fb);
  for (const n in types) { const T = types[n]; T.vol = bakeVolumes(T.vox, T.glows); T.vox.g = null; }
  shipData = new Float32Array(ROW * MAXSHIPS * 4); shipTex = Film.texture({ w: ROW, h: MAXSHIPS, format: 'rgba32f', filter: 'nearest' }); ibuf = gl.createBuffer(); shadowMap = Film.target({ w: SHTILE * 2, h: SHTILE * 2, colors: [], depth: 'depth32f', compare: true });
  S.log = log.concat(`total ${(performance.now() - T0).toFixed(0)}ms`); S.types = types;
};

/* ── public transforms ── */
S.toWorld = (s, p) => V.add(s.pos, Q.rot(s.quat, V.mul(p, s.scale || 1)));
S.dirToWorld = (s, d) => Q.rot(s.quat, d);
const toLocalDir = (s, d) => Q.rot(Q.conj(s.quat), d);
/* turret pose: returns {x,y,z axes of the house, pitch}. Tracks the best-placed aim point; rests facing forward/aft otherwise. */
function pose(s, m, i) {
  const y = m.up; let z = V.sub([0, 0, 1], V.mul(y, y[2])); if (V.len(z) < .1) z = V.sub([0, 1, 0], V.mul(y, y[1])); z = V.norm(z); let pitch = .02, best = null, bs = -.1;
  if (s.aim) for (const a of (typeof s.aim[0] === 'number' ? [s.aim] : s.aim)) { const d = V.norm(V.sub(toLocalDir(s, V.sub(a, s.pos)), V.mul(m.p, s.scale || 1))), e = V.dot(d, y); if (e > bs) { bs = e; best = d; } }
  if (best) { const f = V.sub(best, V.mul(y, V.dot(best, y))); if (V.len(f) > .02) { z = V.norm(f); pitch = Math.min(1.35, Math.max(-.08, Math.asin(Film.clamp(V.dot(best, y), -1, 1)))); } }
  else { const a = m.rest + (Film.hash(i, (s.seed || 0) * 977 + 5) - .5) * .5, x = V.cross(y, z); z = V.add(V.mul(z, Math.cos(a)), V.mul(x, Math.sin(a))); pitch = .03 + Film.hash(i, 41) * .1; }
  return { x: V.cross(y, z), y, z, pitch };
}
// world-space muzzle of turret i: {p, d}. `barrel` 0 = centre line
S.muzzle = (s, i) => { const T = types[s.type], m = T.mounts[i], K = turrets[m.kind], a = pose(s, m, i), c = Math.cos(a.pitch), q = Math.sin(a.pitch), d = V.add(V.mul(a.z, c), V.mul(a.y, q)), t = K.trunnion, p = V.add(m.p, V.add(V.mul(a.y, t[1] * m.scale), V.mad(V.mul(a.z, t[2] * m.scale), d, K.barrel * m.scale))); return { p: S.toWorld(s, p), d: S.dirToWorld(s, d) }; };

/* ── engine plumes and lights ── */
S.collect = F => { for (const s of F.ships) { const T = types[s.type]; if (!T) continue; const th = s.thrust ?? .5, sc = s.scale || 1; if (th <= .01) continue; let c = [0, 0, 0], A = 0; for (const e of T.engines) { if (s.cut && s.cut.side * (e.p[2] - s.cut.z) < 0) continue; const p = S.toWorld(s, e.p), d = S.dirToWorld(s, e.d), r = e.r * sc; F.plumes.push({ p, d, r, len: r * (6 + 16 * th) * (T.plume || 1), col: T.eng, power: th }); const a = r * r; c = V.mad(c, V.mad(p, d, r * 1.5), a); A += a; }
    if (A > 0) { const I = Math.PI * A * 40 * th * th; F.lights.push({ pos: V.mul(c, 1 / A), col: V.mul(T.eng, I), radius: Math.sqrt(A) }); } } };

/* ── per-frame preparation: ship table, LOD buckets, shadow cascades, all instance data in one upload ── */
let last = null;
function prep(F) {
  if (last && last.F === F) return last; const c = F.cam, pxs = 2 * c.tanHalf[1] / F.H, ships = F.ships.slice(0, MAXSHIPS).filter(s => types[s.type]), inst = [], info = []; let dn = 1e9;
  ships.forEach((s, i) => { const T = types[s.type], sc = s.scale || 1, rel = V.sub(s.pos, c.pos), R = T.radius * sc, d = V.len(rel), o = i * ROW * 4, D = shipData; let near = d - R; if (near < R * 2.5) { const l = V.mul(toLocalDir(s, V.neg(rel)), 1 / sc); near = 1e9; for (const p of T.near) { const e = (p[0] - l[0]) ** 2 + (p[1] - l[1]) ** 2 + (p[2] - l[2]) ** 2; if (e < near) near = e; } near = Math.max(Math.sqrt(near) * sc * .85, T.length * sc * .02); }
    const z = V.dot(rel, c.fwd), th = Math.max(c.tanHalf[0], c.tanHalf[1]), visible = z > -R && Math.hypot(rel[0] - c.fwd[0] * z, rel[1] - c.fwd[1] * z, rel[2] - c.fwd[2] * z) < Math.max(z, 0) * Math.hypot(c.tanHalf[0], c.tanHalf[1]) + R * 1.35; if (visible) dn = Math.min(dn, near);
    const burns = (s.burns || []).filter(b => b.age >= 0).slice(0, 8), cut = s.cut, fs = T.tile[3];
    D.set([...rel, sc, ...s.quat, s.thrust ?? .5, s.lights ?? 1, s.seed ?? 0, burns.length, cut ? cut.side : 0, cut ? cut.z : 0, cut ? cut.glow ?? 1 : 0, fs * (T.cutScale || 1), s.open ?? 0, s.charge ?? 0, 0, 0], o); D.fill(0, o + 20, o + 64); burns.forEach((b, j) => { D.set([...b.p, b.r], o + 20 + j * 4); D[o + 52 + j] = b.age; });
    info.push({ s, T, rel, R, d, near, visible, row: i, variant: s.type === 'worldbreaker' ? 'bones' : cut || burns.length ? 'dmg' : 'base', mounts: null }); });
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, shipTex.tex); if (ships.length) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ROW, ships.length, gl.RGBA, gl.FLOAT, shipData, 0);
  /* sub-part transforms */
  const mountsOf = I => I.mounts || (I.mounts = I.T.mounts.map((m, i) => { const s = I.s; if (s.cut && s.cut.side * (m.p[2] - s.cut.z) < 12 * I.T.tile[3]) return null; const K = turrets[m.kind], a = pose(s, m, i), k = m.scale, row = (x, y, z, p) => [0, 1, 2].map(j => [x[j] * k, y[j] * k, z[j] * k, p[j]]).flat(); let rec = 0, hot = 0; if (s.fire) for (const f of s.fire) if (f.i === i && f.age >= 0) { rec = Math.max(rec, Math.min(1, f.age / .05) * Math.exp(-Math.max(0, f.age - .05) * 2.2)); hot = Math.max(hot, Math.exp(-f.age * 1.1)); }
    const cp = Math.cos(a.pitch), sp = Math.sin(a.pitch), gz = V.add(V.mul(a.z, cp), V.mul(a.y, sp)), gy = V.add(V.mul(a.y, cp), V.mul(a.z, -sp)), t = K.trunnion, piv = V.add(m.p, V.add(V.mul(a.y, t[1] * k), V.mad(V.mul(a.z, t[2] * k), gz, -rec * K.recoil * k)));
    return { K, size: K.barrel * k * (s.scale || 1), house: row(a.x, a.y, a.z, m.p), guns: row(a.x, gy, gz, piv), hot }; }));
  /* torn plating around hits: oriented by the nearest hull sample, spun by position so no two look alike */
  const crownsOf = I => I.crowns || (I.crowns = (I.s.burns || []).filter(b => b.age >= 0).slice(0, 8).map(b => { if (I.s.cut && I.s.cut.side * (b.p[2] - I.s.cut.z) < b.r) return null; let n = UP, bd = 1e18; for (const h of I.T.hits) { const d = (h.p[0] - b.p[0]) ** 2 + (h.p[1] - b.p[1]) ** 2 + (h.p[2] - b.p[2]) ** 2; if (d < bd) { bd = d; n = h.n; } }
    const a = Film.hash(Math.round(b.p[0] * 7 + b.p[2] * 3), 5) * TAU; let x = V.norm(V.cross(n, Math.abs(n[2]) < .9 ? [0, 0, 1] : [1, 0, 0])), z = V.cross(x, n); x = V.add(V.mul(x, Math.cos(a)), V.mul(z, Math.sin(a))); z = V.cross(x, n); const r = b.r; return { r: r * (I.s.scale || 1), hot: Math.exp(-b.age * .42), m: [0, 1, 2].map(j => [x[j] * r, n[j] * r, z[j] * r, b.p[j]]).flat() }; }).filter(Boolean));
  const IDENT = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]; let nInst = 0;
  const B = bones(F), centre = (I, h) => { let c = h.c; if (h.bone) { const m = B.subarray(h.bone * 16); c = [0, 1, 2].map(j => m[j] * c[0] + m[4 + j] * c[1] + m[8 + j] * c[2] + m[12 + j]); } return V.add(I.rel, Q.rot(I.s.quat, V.mul(c, I.s.scale || 1))); };
  const level = thr => { let e = 1; while (e < LOD.length && LOD[e] * 2 > thr) e++; return e; };
  /* groups(list, thrOf(ship, distance), cull(centre, radius)): instanced batches; big near meshes are split into regions, each culled and thinned on its own */
  const groups = (list, thrOf, cull, pre) => { const G = new Map(), add = (key, mesh, first, end, T, variant, data, row, hot, ep, flag) => { let g = G.get(key); if (!g) G.set(key, g = { mesh, first, end, T, variant, data: [], n: 0, pre: 0 }); g.pre = Math.max(g.pre, ep || 0); g.data.push(...data, row, hot, flag || (data === IDENT ? 0 : 1), 0); g.n++; };
    for (const I of list) { const sc = I.s.scale || 1, thr = thrOf(I.near) / sc, e = level(thr), M = I.T.mesh, P = pre && I.near < I.R * 6 ? t => level(t * 7) : () => 0;
      if (M.chunks && M.first[e] > 150000) { const l = V.mul(toLocalDir(I.s, V.neg(I.rel)), 1 / sc); M.chunks.forEach((h, j) => { const C = centre(I, h); if (cull(C, h.r * sc)) return; const d = h.bone ? V.len(C) - h.r * sc : Math.hypot(...[0, 1, 2].map(a => Math.max(h.lo[a] - l[a], 0, l[a] - h.hi[a]))) * sc, t = thrOf(Math.max(d, I.near)) / sc, ec = level(t); if (h.first[ec] > h.first[0]) add(I.T.name + '/' + j + '/' + ec + I.variant, M, h.first, ec, I.T, I.variant, IDENT, I.row, 0, P(t)); }); }
      else add(I.T.name + e + I.variant, M, M.first, e, I.T, I.variant, IDENT, I.row, 0, P(thr));
      if (I.s.cut && I.T.gore) add(I.T.name + e + 'gore', I.T.gore, I.T.gore.first, e, I.T, 'dmg', [1, 0, 0, 0, 0, 1, 0, I.T.goreY, 0, 0, -I.s.cut.side, I.s.cut.z], I.row, 0); const tv = I.variant === 'bones' ? 'base' : I.variant;
      crownsOf(I).forEach((c, j) => { const t = thr / c.r; if (t < .12) add('crown' + (j & 1) + level(t) + I.T.name, craters[j & 1], craters[j & 1].first, level(t), I.T, 'dmg', c.m, I.row, c.hot, 0, 2); });
      if (I.T.mounts.length) mountsOf(I).forEach(m => { if (m && m.size > thr * 2.5) { add(I.T.name + e + tv + m.K.trunnion + 'h', m.K.house, m.K.house.first, e, I.T, tv, m.house, I.row, 0); add(I.T.name + e + tv + m.K.trunnion + 'g', m.K.guns, m.K.guns.first, e, I.T, tv, m.guns, I.row, m.hot); } }); }
    const out = [...G.values()]; for (const g of out) { g.off = nInst * 64; nInst += g.n; inst.push(g.data); } return out; };
  const kx = Math.hypot(1, c.tanHalf[0]), ky = Math.hypot(1, c.tanHalf[1]), offscreen = (p, r) => { const x = V.dot(p, c.right), y = V.dot(p, c.upv), z = V.dot(p, c.fwd); return z < -r || Math.abs(x) - z * c.tanHalf[0] > r * kx || Math.abs(y) - z * c.tanHalf[1] > r * ky; };
  const detail = (S.lod || 1) * (F.q >= 2 ? .9 : F.q >= 1 ? 2.8 : 4.5), main = groups(info.filter(I => I.visible).sort((a, b) => a.near - b.near), d => Math.max(d, c.near) * pxs * detail, offscreen, true);
  /* shadow cascades: camera-centred spheres growing ×4.5 from the nearest hull; the last one is fitted to everything visible */
  const L = F.sunDir, ax = V.norm(V.cross(Math.abs(L[1]) < .9 ? [0, 1, 0] : [1, 0, 0], L)), ay = V.cross(L, ax), casc = []; if (dn > 1e8) dn = 1000; let r = Math.max(dn, 4) * 1.5; const vis = info.filter(I => I.visible && I.d < 25000);
  for (let i = 0; i < 4; i++, r *= 4.5) { let C = V.mul(c.fwd, r * .92), rr = r; if (i === 3) { let lo = [1e9, 1e9], hi = [-1e9, -1e9]; for (const I of vis) { const x = V.dot(I.rel, ax), y = V.dot(I.rel, ay); lo = [Math.min(lo[0], x - I.R), Math.min(lo[1], y - I.R)]; hi = [Math.max(hi[0], x + I.R), Math.max(hi[1], y + I.R)]; } if (vis.length) { C = V.add(V.mul(ax, (lo[0] + hi[0]) / 2), V.mul(ay, (lo[1] + hi[1]) / 2)); rr = Math.max(hi[0] - lo[0], hi[1] - lo[1]) / 2 * 1.03; } }
    rr = Math.pow(2, Math.ceil(Math.log2(rr) * 3) / 3); const tex = 2 * rr / SHTILE, wx = V.dot(c.pos, ax), wy = V.dot(c.pos, ay), cx = Math.round((V.dot(C, ax) + wx) / tex) * tex - wx, cy = Math.round((V.dot(C, ay) + wy) / tex) * tex - wy; let z0 = 1e9, z1 = -1e9; const list = info.filter(I => { const x = V.dot(I.rel, ax) - cx, y = V.dot(I.rel, ay) - cy; if (Math.max(Math.abs(x), Math.abs(y)) > rr + I.R) return false; const z = V.dot(I.rel, L); z0 = Math.min(z0, z - I.R); z1 = Math.max(z1, z + I.R); return true; }); if (!list.length) { z0 = -1; z1 = 1; } const dz = z1 - z0;
    // rows: light space x, y in −1..1, depth −1 (towards the sun) … 1
    const M = new Float32Array([ax[0] / rr, ay[0] / rr, -2 * L[0] / dz, 0, ax[1] / rr, ay[1] / rr, -2 * L[1] / dz, 0, ax[2] / rr, ay[2] / rr, -2 * L[2] / dz, 0, -cx / rr, -cy / rr, (z1 + z0) / dz, 1]);
    casc.push({ M, tex, groups: groups(list, () => tex * (S.lod || 1) * (F.q >= 2 ? 1.8 : F.q >= 1 ? 5.5 : 9), (p, r) => Math.max(Math.abs(V.dot(p, ax) - cx), Math.abs(V.dot(p, ay) - cy)) > rr + r) }); }
  for (let i = 1; i < 3; i++) if (casc[i].tex >= casc[3].tex * .95) { casc[i].groups = []; casc[i].M = new Float32Array(16).fill(0); casc[i].M[12] = 9; }   // the fitted cascade is sharper: use that instead
  const buf = new Float32Array(inst.reduce((a, b) => a + b.length, 0)); let o = 0; for (const a of inst) { buf.set(a, o); o += a.length; } gl.bindBuffer(gl.ARRAY_BUFFER, ibuf); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.DYNAMIC_DRAW);
  return last = { F, main, casc, info, bones: B };
}
/* How an arm travels: x = 0..1 over its slot in the schedule → share of the full swing. The clamps let go and it jumps by a degree, hangs there while the
   drives take the load, runs up to a constant speed (10.5°/s, 375 m/s at the tip), brakes, and still creeps when the lock stops it dead at x = .93. */
const ARM = { free: .022, jump: .0145, go: .055, up: .18, brake: .76, lock: .93, creep: .16 }; ARM.v = (1 - ARM.jump) / (ARM.brake - ARM.go - ARM.up / 2 + (ARM.lock - ARM.brake) * (1 + ARM.creep) / 2);
const armSwing = x => { const a = ARM; if (x <= 0) return 0; if (x >= a.lock) return 1;
  if (x > a.brake) return 1 - a.v * (a.lock - x) * (a.creep + (1 - a.creep) * .5 * (a.lock - x) / (a.lock - a.brake));
  const u = Math.max(0, x - a.go); return a.jump * (1 - Math.max(0, 1 - x / a.free) ** 3) + a.v * (u < a.up ? u * u / (2 * a.up) : u - a.up / 2); };
// when each part of petal p moves, as fractions of `open`; the film's sound and gas jets are timed from the same numbers
const UNFOLD = S.unfold = { N: WB.N, lag: [0, .05, .02, .09, .03, .07, .01, .06], arm: [0, .62], inner: [.40, .78], wing: [.52, .9], ARM,
  // angle of arm p away from the spine
  angle(p, open) { return -.05 + 1.20 * armSwing((open - this.lag[p] - this.arm[0]) / (this.arm[1] - this.arm[0])); },
  // a point on petal p (s metres along the arm) in ship space, with the arm's outward and forward directions
  point(p, open, s = WB.wingZ) { const th = this.angle(p, open), a = p / WB.N * TAU, R = WB.R + 24 + Math.sin(th) * s, z = WB.hub + 22 + Math.cos(th) * s, o = [-Math.sin(a), Math.cos(a), 0]; return { pos: [o[0] * R, o[1] * R, z], out: o, along: [o[0] * Math.sin(th), o[1] * Math.sin(th), Math.cos(th)], back: [o[0] * Math.cos(th), o[1] * Math.cos(th), -Math.sin(th)] }; } };
// petal pose of the (single) worldbreaker: arms swing out one after another, then the wings fan out and close the ring
function bones(F) {
  const b = new Float32Array(16 * MAXB); for (let i = 0; i < MAXB; i++) b.set(Film.M.id(), i * 16); const s = F.ships.find(s => s.type === 'worldbreaker'); if (!s) return b; const o = Film.clamp(s.open ?? 0), M = Film.M, X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1], O = [0, 0, 0];
  for (let p = 0; p < WB.N; p++) { const lag = UNFOLD.lag[p], th = UNFOLD.angle(p, o), w = Film.smoother(.52 + lag, .9 + lag, o), base = M.mul(M.trs(O, Q.axis(Z, p / WB.N * TAU)), M.mul(M.trs([0, WB.R + 24, WB.hub + 22], Q.axis(X, -th)), M.trs([0, 0, 0], Q.id())));
    b.set(base, (1 + p * 5) * 16); for (let k = 0; k < 4; k++) { const u = k < 2 ? w : Film.smoother(.40 + lag, .78 + lag, o); b.set(M.mul(base, M.trs([0, k < 2 ? 100 : 84, k < 2 ? WB.wingZ : WB.w2Z], Q.axis(Y, (k & 1 ? -1 : 1) * (Math.PI - (Math.PI / 2) * u)))), (2 + p * 5 + k) * 16); } } return b;
}
function drawGroup(g, end = g.end) { const n = g.first[end] - g.first[0]; if (n <= 0) return; gl.bindVertexArray(g.mesh.vao); gl.bindBuffer(gl.ARRAY_BUFFER, ibuf); for (let i = 0; i < 4; i++) gl.vertexAttribPointer(4 + i, 4, gl.FLOAT, false, 64, g.off + i * 16); gl.drawElementsInstanced(gl.TRIANGLES, n, gl.UNSIGNED_INT, g.first[0] * 4, g.n); S.stat.tris += n / 3 * g.n; S.stat.draws++; }
S.stat = { tris: 0, draws: 0 }; S.last = () => last; S.debugBuild = n => { const k = new Kit(7, TYPES[n].minSize); return [k, () => TYPES[n].build(k)]; };

S.drawShadow = F => {
  S.stat = { tris: 0, draws: 0 }; const P = prep(F); shadowMap.bind(); Film.state({ depth: 'write', color: false }); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.6, 2);
  P.casc.forEach((k, i) => { gl.viewport((i & 1) * SHTILE, (i >> 1) * SHTILE, SHTILE, SHTILE); let cur = null; for (const g of k.groups) { const p = prog['sh_' + g.variant]; if (cur !== p) { p.use({ uSh: k.M, uShips: shipTex, uNoise3D: Film.tex.noise3D, uBone: P.bones }); cur = p; } if (g.variant !== 'base') p.use({ uOcc: g.T.vol.occ, uVMin: g.T.vox.min, uVSize: g.T.vox.size }); drawGroup(g); } });
  gl.disable(gl.POLYGON_OFFSET_FILL); gl.bindVertexArray(null); gl.colorMask(true, true, true, true);
};
S.draw = F => {
  const P = prep(F), shM = new Float32Array(64), shT = new Float32Array(16); P.casc.forEach((k, i) => { shM.set(k.M, i * 16); shT.set([(i & 1) * .5, (i >> 1) * .5, SHTILE, k.tex], i * 4); });
  /* depth pre-pass with the large parts of near ships: slabs hide the cores beneath them, so nothing is shaded twice */
  { const c = F.cam, v = c.view, rot = new Float32Array([v[0], v[1], v[2], 0, v[4], v[5], v[6], 0, v[8], v[9], v[10], 0, 0, 0, 0, 1]), M = Film.M.mul(c.proj, rot); let cur = null; if (S.prepass !== false) for (const g of P.main) if (g.pre) { Film.state({ depth: 'write', color: false, cull: g.variant === 'dmg' ? null : 'back' }); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 4); const p = prog['sh_' + g.variant]; if (cur !== p) { p.use({ uSh: M, uShips: shipTex, uNoise3D: Film.tex.noise3D, uBone: P.bones }); cur = p; } if (g.variant !== 'base') p.use({ uOcc: g.T.vol.occ, uVMin: g.T.vox.min, uVSize: g.T.vox.size }); drawGroup(g, Math.min(g.pre, g.end)); } gl.disable(gl.POLYGON_OFFSET_FILL); }
  let key = ''; for (const g of P.main) { const T = g.T, p = prog['main_' + g.variant]; Film.state({ depth: 'write', cull: g.variant === 'dmg' ? null : 'back' });
    if (key !== g.variant) p.use(F.U, { uTexA: texA, uTexB: texB, uShadow: shadowMap.depth, uShM: shM, uShT: shT, uShips: shipTex, uBone: P.bones }); if (key !== g.variant || g.T !== P._t) { p.use({ uOcc: T.vol.occ, uAoP: T.vol.P, uAoN: T.vol.N, uPlC: T.vol.C, uPlD: T.vol.D, uVMin: T.vox.min, uVSize: T.vox.size, uVox: T.vox.vx, uPal: T.pal.a, uPar: T.pal.b, uTile: [1 / T.tile[0], 1 / T.tile[1], 1 / T.tile[2], T.tile[3]], uSoot: [...T.soot, T.fill ?? .012], uCity: T.city || [3, 0, 1, 0], uEngCol: T.eng, uWinA: T.win[0], uWinB: T.win[1], uBand: T.bandA || (T.bandA = new Float32Array([...(T.bands || []).flat(), ...Array(16).fill(0)].slice(0, 16))) }); P._t = g.T; } key = g.variant; drawGroup(g); }
  Film.state({ depth: 'read', blend: 'add' }); for (const I of P.info) { if (!I.visible || !I.T.lamps) continue; const p = I.variant === 'bones' ? prog.lampB : prog.lamp; p.use(F.U, { uShips: shipTex, uBone: P.bones }); gl.bindVertexArray(I.T.lamps.vao); gl.disableVertexAttribArray(7); gl.vertexAttrib4f(7, I.row, 0, 0, 0); gl.drawArrays(gl.TRIANGLES, 0, I.T.lamps.n); }
  gl.bindVertexArray(null); Film.state();
};
})();
