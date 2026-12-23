// destruct.js — the death of the planet: impact, fracture, separation of the crust, core detonation, aftermath. Also the lit rocks near the camera.
//
// Everything is a pure function of F.planet.impactAge (s since the beam touched) and F.planet.detAge (s since the core blew, −1 before).
// Baked at init: a hierarchical fracture network (JS), rendered into a distance/arrival cube map and into a mesh of ~190 plates / ~1700 fragments
// with broken side walls. Per frame, JS computes one rigid motion per fragment and uploads it as a small texture; the GPU does the rest.
// Passes:  limb air → crust tops → side walls → mantle/remnant → instanced rocks → point-sprite grains and streaks → ray-marched ejecta, steam, gas and the
//          dust of the debris disc (part resolution, depth aware).
// Timeline: impactAge 22 → 23 the inside brightens (detonate at 23); detAge 4.5 → 22 the wreckage settles into a disc around the remnant (axis ON below)
//          and starts to circle; the remnant (baked height / heat cube map) crusts over between detAge 5 and 12 and keeps cooling until ~34.
(function () {
'use strict';
const Film = globalThis.Film, { V, Q, M, rng, clamp, mix, smooth } = Film; let gl;
const D = Film.destruct = {}, P = {}, B = {}, T = {};       // programs, buffers / meshes, textures
const ARR = 4.6;                                             // arrival value stored in the crack map at 1.0 (network time units)
/* ═════════════════════════ the fracture network ═════════════════════════
   One recursive splitting of the sphere gives everything: plates → fragments → hairlines. A piece of crust is cut in two by a rough, noise-warped
   great-circle arc, the halves are cut again, and so on. Later cracks therefore stop at earlier ones (T-junctions) as they do in real rock, and widths
   follow the hierarchy. Canonical frame: impact site at +Z; triangles are smaller there. */
const Frac = {};
Frac.build = ({ level = 6, seed = 11 } = {}) => {
  const MAXV = 900000, P = new Float32Array(MAXV * 3), N = new Float32Array(MAXV * 4), crackV = new Uint8Array(MAXV); let nv = 0;
  const r = rng(seed), gauss = () => { let s = 0; for (let i = 0; i < 6; i++) s += r(); return (s - 3) * 1.414; };
  /* icosphere, vertices pulled towards the impact */
  let tris; { const g = (1 + Math.sqrt(5)) / 2, v = [[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]];
    for (const q of v) { const n = V.norm(q); P.set(n, nv++ * 3); }
    tris = new Uint32Array([0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1]);
    for (let l = 0; l < level; l++) { const E = new Map(), out = new Uint32Array(tris.length * 4); let o = 0;
      const mid = (a, b) => { const k = a < b ? a * 1048576 + b : b * 1048576 + a; let m = E.get(k); if (m === undefined) { m = nv++; const x = P[a * 3] + P[b * 3], y = P[a * 3 + 1] + P[b * 3 + 1], z = P[a * 3 + 2] + P[b * 3 + 2], s = 1 / Math.sqrt(x * x + y * y + z * z); P[m * 3] = x * s; P[m * 3 + 1] = y * s; P[m * 3 + 2] = z * s; E.set(k, m); } return m; };
      for (let i = 0; i < tris.length; i += 3) { const a = tris[i], b = tris[i + 1], c = tris[i + 2], x = mid(a, b), y = mid(b, c), z = mid(c, a); out[o++] = a; out[o++] = x; out[o++] = z; out[o++] = b; out[o++] = y; out[o++] = x; out[o++] = c; out[o++] = z; out[o++] = y; out[o++] = x; out[o++] = y; out[o++] = z; }
      tris = out; }
    const q0 = Q.axis([.3, .8, .4], 1.1); for (let i = 0; i < nv; i++) { const p = Q.rot(q0, [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]]), z = clamp(p[2], -1, 1), th = Math.acos(z), t2 = th - .36 * Math.sin(th), s = Math.sin(t2) / Math.max(Math.hypot(p[0], p[1]), 1e-9); P[i * 3] = p[0] * s; P[i * 3 + 1] = p[1] * s; P[i * 3 + 2] = Math.cos(t2); } }
  /* four independent fBm fields carried by every vertex: each cut mixes them differently */
  const perm = new Uint8Array(512), G = new Float32Array(256 * 3); for (let i = 0; i < 256; i++) { perm[i] = i; G.set(Film.randDir(r), i * 3); } for (let i = 255; i > 0; i--) { const j = Math.floor(r() * (i + 1)), t = perm[i]; perm[i] = perm[j]; perm[j] = t; } for (let i = 0; i < 256; i++) perm[i + 256] = perm[i];
  const gn = (x, y, z) => { const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z); x -= X; y -= Y; z -= Z; const u = x * x * (3 - 2 * x), v = y * y * (3 - 2 * y), w = z * z * (3 - 2 * z); let s = 0;
    for (let k = 0; k < 8; k++) { const i = k & 1, j = (k >> 1) & 1, l = k >> 2, h = perm[perm[perm[(X + i) & 255] + ((Y + j) & 255)] + ((Z + l) & 255)] * 3; s += (i ? u : 1 - u) * (j ? v : 1 - v) * (l ? w : 1 - w) * (G[h] * (x - i) + G[h + 1] * (y - j) + G[h + 2] * (z - l)); } return s; };
  const oct = level >= 6 ? 6 : 5; for (let i = 0; i < nv; i++) for (let c = 0; c < 4; c++) { let s = 0, f = 1.7; for (let k = 0; k < oct; k++) { s += gn(P[i * 3] * f + c * 37.3, P[i * 3 + 1] * f + 9.1 * k, P[i * 3 + 2] * f - c * 11.7) / Math.pow(f, 1.06); f *= 2.03; } N[i * 4 + c] = s; }
  /* crack edges: key(a,b) → class + size of the parent piece */
  const key = (a, b) => a < b ? a * 1048576 + b : b * 1048576 + a, flag = new Map(), graph = []; // graph: a, b, class, speed
  const fval = new Float32Array(MAXV), stamp = new Int32Array(MAXV); let st = 0;
  const lerpV = (a, b, t) => { const m = nv++; let x = P[a * 3] + (P[b * 3] - P[a * 3]) * t, y = P[a * 3 + 1] + (P[b * 3 + 1] - P[a * 3 + 1]) * t, z = P[a * 3 + 2] + (P[b * 3 + 2] - P[a * 3 + 2]) * t; const s = 1 / Math.sqrt(x * x + y * y + z * z); P[m * 3] = x * s; P[m * 3 + 1] = y * s; P[m * 3 + 2] = z * s; for (let c = 0; c < 4; c++) N[m * 4 + c] = N[a * 4 + c] + (N[b * 4 + c] - N[a * 4 + c]) * t; return m; };
  const stats = T => { let A = 0, c = [0, 0, 0]; for (let i = 0; i < T.length; i += 3) { const a = T[i] * 3, b = T[i + 1] * 3, d = T[i + 2] * 3, ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[d] - P[a], vy = P[d + 1] - P[a + 1], vz = P[d + 2] - P[a + 2], nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, w = .5 * Math.sqrt(nx * nx + ny * ny + nz * nz); A += w; c[0] += w * (P[a] + P[b] + P[d]); c[1] += w * (P[a + 1] + P[b + 1] + P[d + 1]); c[2] += w * (P[a + 2] + P[b + 2] + P[d + 2]); }
    const l = V.len(c); c = l > 1e-9 ? V.mul(c, 1 / l) : [0, 0, 1]; return { A, c }; };
  const cut = (T, st0, cls) => { // → [A, B] or null
    const c = st0.c, size = Math.sqrt(st0.A), th = Math.acos(clamp(c[2], -1, 1)); let n, at = c;
    const t1 = V.norm(V.cross(Math.abs(c[1]) < .9 ? [0, 1, 0] : [1, 0, 0], c)), t2 = V.cross(c, t1); let xx = 0, xy = 0, yy = 0; for (let i = 0; i < T.length; i += 3) { const v = T[i] * 3, x = P[v] * t1[0] + P[v + 1] * t1[1] + P[v + 2] * t1[2], y = P[v] * t2[0] + P[v + 1] * t2[1] + P[v + 2] * t2[2]; xx += x * x; xy += x * y; yy += y * y; }
    const a0 = .5 * Math.atan2(2 * xy, xx - yy), L = Math.sqrt((xx + yy + Math.hypot(xx - yy, 2 * xy)) / (T.length / 3) * .5 * 2);      // long axis, rms half length
    let ang = a0 + gauss() * .38;
    if (st0.rays > 0) { const w = r() * 6.2832; n = [Math.cos(st0.az), Math.sin(st0.az), 0]; at = [.02 * Math.cos(w), .02 * Math.sin(w), 1]; }      // the first rifts run through the wound itself
    else { let e = V.add(V.mul(t1, Math.cos(ang)), V.mul(t2, Math.sin(ang)));
      if (th > .05 && th < 1.5 && r() < .75) { const rad = V.norm([c[0] * c[2], c[1] * c[2], c[2] * c[2] - 1]), az = V.norm(V.cross(c, rad)), dr = V.dot(e, rad), da = V.dot(e, az), k = .75 * smooth(1.5, .5, th); e = V.norm(V.lerp(e, Math.abs(dr) > Math.abs(da) ? V.mul(rad, Math.sign(dr)) : V.mul(az, Math.sign(da)), k)); }   // near the impact: radial and concentric breaks
      n = e; at = V.norm(V.mad(c, e, (r() - .5) * .75 * L)); }
    const m = [gauss(), gauss(), gauss(), gauss()], ml = Math.hypot(...m) || 1, amp = (cls === 0 ? .62 : .5) / ml * (size > .5 ? 1 : .9); st++;
    // noise at the anchor: nearest vertex
    let bi = T[0], bd = -9; for (let i = 0; i < T.length; i += 3) { const v = T[i], d = P[v * 3] * at[0] + P[v * 3 + 1] * at[1] + P[v * 3 + 2] * at[2]; if (d > bd) { bd = d; bi = v; } }
    const F = v => P[v * 3] * n[0] + P[v * 3 + 1] * n[1] + P[v * 3 + 2] * n[2] + amp * (m[0] * N[v * 4] + m[1] * N[v * 4 + 1] + m[2] * N[v * 4 + 2] + m[3] * N[v * 4 + 3]);
    const f0 = F(bi) + V.dot(n, V.sub(at, [P[bi * 3], P[bi * 3 + 1], P[bi * 3 + 2]])), f = v => { if (stamp[v] !== st) { stamp[v] = st; let x = F(v) - f0; if (Math.abs(x) < 1e-5) x = 1e-5; fval[v] = x; } return fval[v]; };
    const A = [], B = [], E = new Map(), sp = (cls === 0 ? .8 + .55 * r() : cls === 1 ? .45 + .5 * r() : .3 + .4 * r()), delay = r() * .5, id = graph.length;
    const X = (a, b) => { const k = key(a, b); let m = E.get(k); if (m === undefined) { let t = f(a) / (f(a) - f(b)); t = clamp(t, .03, .97); m = lerpV(a, b, t); E.set(k, m); const fl = crackV[a] && crackV[b] ? flag.get(k) : undefined; crackV[m] = 1; if (fl !== undefined) { flag.set(key(a, m), fl); flag.set(key(m, b), fl); graph.push([a, m, 3, 1.2, 0], [m, b, 3, 1.2, 0]); } } return m; };
    const wsize = size * (.55 + .9 * r());
    for (let i = 0; i < T.length; i += 3) { let a = T[i], b = T[i + 1], c = T[i + 2]; const sa = f(a) > 0, sb = f(b) > 0, sc = f(c) > 0;
      if (sa === sb && sb === sc) { (sa ? A : B).push(a, b, c); continue; }
      if (sb !== sa && sb !== sc) { const t = a; a = b; b = c; c = t; } else if (sc !== sa && sc !== sb) { const t = c; c = b; b = a; a = t; }                                   // a = the odd one out
      const x = X(a, b), y = X(a, c), S = f(a) > 0 ? A : B, O = f(a) > 0 ? B : A; S.push(a, x, y); O.push(x, b, c, x, c, y); flag.set(key(x, y), [cls, wsize]); graph.push([x, y, cls, sp, delay]); }
    return A.length && B.length ? [A, B] : null; };
  /* recursion */
  const plates = [], cells = []; const area0 = c => { const th = Math.acos(clamp(c[2], -1, 1)); return mix(.024, .15, smooth(0, 2.4, th)); }, area1 = c => { const th = Math.acos(clamp(c[2], -1, 1)); return mix(.0036, .016, smooth(0, 2.2, th)); };
  const split0 = (T, rays, az) => { const s = stats(T); if (rays <= 0 && (s.A < area0(s.c) * s0(s) || (s.A < .42 && r() < .10))) { if (s.A > 1.5e-3 || T.length > 24) plates.push({ T, A: s.A, c: s.c }); else plates.push({ T, A: s.A, c: s.c, tiny: true }); return; }
    s.rays = rays; s.az = az; const h = cut(T, s, 0); if (!h) { plates.push({ T, A: s.A, c: s.c }); return; }
    const near = a => { for (let i = 0; i < a.length; i++) if (P[a[i] * 3 + 2] > .9985) return true; return false; };
    split0(h[0], near(h[0]) ? rays - 1 : 0, az + 1.1 + (r() - .5) * .9); split0(h[1], near(h[1]) ? rays - 1 : 0, az + 1.9 + (r() - .5) * .9); };
  const s0 = () => 1; split0(Array.from(tris), 3, .4);
  plates.sort((a, b) => b.c[2] - a.c[2]);
  const gA = () => Math.exp(gauss() * .65);
  plates.forEach((p, pi) => { p.cell0 = cells.length; const go = (T, d) => { const s = stats(T); if (d > 9 || s.A < area1(s.c) * gA() || T.length < 18) { cells.push({ T, A: s.A, c: s.c, plate: pi }); return; } const h = cut(T, s, 1); if (!h) { cells.push({ T, A: s.A, c: s.c, plate: pi }); return; } go(h[0], d + 1); go(h[1], d + 1); }; go(p.T, 0); p.cell1 = cells.length; });
  /* hairlines: keep cutting copies of the fragments, only the lines are kept */
  const nvMesh = nv; for (const c of cells) { const go = (T, d) => { const s = stats(T); if (d > 3 || s.A < 7e-4 * gA() * (1 + 3 * smooth(.3, 2, Math.acos(clamp(s.c[2], -1, 1)))) || T.length < 9) return; const h = cut(T, s, 2); if (!h) return; go(h[0], d + 1); go(h[1], d + 1); }; go(c.T.slice(), 0); }
  /* when does each point of the network crack? Dijkstra from the impact, with a speed and a hesitation per crack */
  const arr = new Float32Array(nv).fill(1e9); { const deg = new Int32Array(nv + 1); for (const g of graph) { deg[g[0] + 1]++; deg[g[1] + 1]++; } for (let i = 0; i < nv; i++) deg[i + 1] += deg[i]; const pos = deg.slice(), adj = new Int32Array(graph.length * 2), cst = new Float32Array(graph.length * 2);
    for (const g of graph) { const [a, b, cl, sp, dl] = g, d = Math.hypot(P[a * 3] - P[b * 3], P[a * 3 + 1] - P[b * 3 + 1], P[a * 3 + 2] - P[b * 3 + 2]), w = d / sp * (1 + dl); adj[pos[a]] = b; cst[pos[a]++] = w; adj[pos[b]] = a; cst[pos[b]++] = w; }
    const H = new Float64Array(graph.length * 2 + 64), Hi = new Int32Array(graph.length * 2 + 64); let hn = 0; const push = (k, i) => { let c = hn++; while (c > 0) { const p = (c - 1) >> 1; if (H[p] <= k) break; H[c] = H[p]; Hi[c] = Hi[p]; c = p; } H[c] = k; Hi[c] = i; };
    const pop = () => { const i = Hi[0], k = H[--hn], v = Hi[hn]; let c = 0; for (;;) { let q = 2 * c + 1; if (q >= hn) break; if (q + 1 < hn && H[q + 1] < H[q]) q++; if (H[q] >= k) break; H[c] = H[q]; Hi[c] = Hi[q]; c = q; } H[c] = k; Hi[c] = v; return i; };
    for (let i = 0; i < nv; i++) if (crackV[i] && P[i * 3 + 2] > .9985) { arr[i] = 0; push(0, i); }
    const done = new Uint8Array(nv); while (hn) { const i = pop(); if (done[i]) continue; done[i] = 1; for (let e = deg[i]; e < deg[i + 1]; e++) { const j = adj[e], d = arr[i] + cst[e]; if (d < arr[j]) { arr[j] = d; push(d, j); } } } }
  return { P, nv, nvMesh, plates, cells, flag, arr, crackV, key, N, r };
};
/* ═════════════════════════ network → GPU buffers ═════════════════════════ */
function buildMesh(level) {
  const f = Frac.build({ level }), { flag, key, crackV, arr, plates, cells } = f; let nv = f.nv; const P0 = new Float32Array(f.nv * 3 + 900000); P0.set(f.P.subarray(0, f.nv * 3)); const ar = new Float32Array(P0.length / 3); ar.set(arr.subarray(0, f.nv));
  // the same small tangential wobble for every point of the network keeps the two sides of a crack identical
  const s1 = (x, y, z, k) => Math.sin(x * 71 + k * 1.7 + 2.3 * Math.sin(y * 53 + k)) * Math.sin(y * 83 + 1.1 * k + 1.9 * Math.sin(z * 67)) + .55 * Math.sin(z * 191 + k * 2.9 + 1.7 * Math.sin(x * 143 + k)) * Math.sin(x * 167 + y * 121 + k) + .3 * Math.sin(x * 403 + y * 377 + 2 * k) * Math.sin(z * 431 + y * 211 + k * 3);
  const wob = i => { const x = P0[i * 3], y = P0[i * 3 + 1], z = P0[i * 3 + 2], a = .0016, X = x + a * s1(x, y, z, 1), Y = y + a * s1(x, y, z, 5), Z = z + a * s1(x, y, z, 9), l = 1 / Math.hypot(X, Y, Z); return [X * l, Y * l, Z * l]; };
  const W = new Float32Array(P0.length); for (let i = 0; i < nv; i++) if (crackV[i]) W.set(wob(i), i * 3); else W.set([P0[i * 3], P0[i * 3 + 1], P0[i * 3 + 2]], i * 3);
  // extra points along every crack edge: finer, rougher break lines than the base mesh
  const sub = new Map(); for (const [k, [cls]] of flag) { const a = Math.floor(k / 1048576), b = k % 1048576, L = Math.hypot(P0[a * 3] - P0[b * 3], P0[a * 3 + 1] - P0[b * 3 + 1], P0[a * 3 + 2] - P0[b * 3 + 2]), n = cls === 0 ? (L > .0095 ? 2 : L > .005 ? 1 : 0) : L > .0095 ? 1 : 0; if (!n || (nv + n) * 3 > P0.length) continue; sub.set(k, nv * 4 + n);
    for (let j = 1; j <= n; j++) { const t = j / (n + 1), i = nv++; for (let c = 0; c < 3; c++) P0[i * 3 + c] = P0[a * 3 + c] + (P0[b * 3 + c] - P0[a * 3 + c]) * t; ar[i] = ar[a] + (ar[b] - ar[a]) * t; W.set(wob(i), i * 3); } }
  const line = (a, b) => { const s = sub.get(key(a, b)); if (!s) return [a, b]; const i = s >> 2, n = s & 3, o = [a]; for (let j = 0; j < n; j++) o.push(a < b ? i + j : i + n - 1 - j); o.push(b); return o; };
  /* tops: vertices are private to a fragment */
  let cap = 900000, vb = new Float32Array(cap), vn = 0, ib = new Uint32Array(1500000), in_ = 0; const walls = [[], []], loc = new Int32Array(nv + 64), st = new Int32Array(nv + 64).fill(-1);
  cells.forEach((c, ci) => { const id = v => { if (st[v] !== ci) { st[v] = ci; loc[v] = vn; vb[vn * 4] = W[v * 3]; vb[vn * 4 + 1] = W[v * 3 + 1]; vb[vn * 4 + 2] = W[v * 3 + 2]; vb[vn * 4 + 3] = ci; vn++; } return loc[v]; }; c.i0 = in_;
    for (let i = 0; i < c.T.length; i += 3) { const t = [c.T[i], c.T[i + 1], c.T[i + 2]], e = []; let any = 0; for (let k = 0; k < 3; k++) { const a = t[k], b = t[(k + 1) % 3], fl = crackV[a] && crackV[b] ? flag.get(key(a, b)) : undefined; if (fl) { const l = line(a, b); e.push(l); any++; const w = walls[fl[0] === 0 ? 0 : 1]; for (let j = 0; j + 1 < l.length; j++) w.push(l[j], l[j + 1], ci); } else e.push([a, b]); }
      if (e[0].length + e[1].length + e[2].length === 6) { ib[in_++] = id(t[0]); ib[in_++] = id(t[1]); ib[in_++] = id(t[2]); continue; }
      const k = e[0].length === 2 && e[2].length === 2 ? 0 : e[0].length === 2 && e[1].length === 2 ? 1 : e[1].length === 2 && e[2].length === 2 ? 2 : -1;           // apex opposite the only subdivided edge
      if (k >= 0) { const l = e[(k + 1) % 3], a = id(t[k]); for (let j = 0; j + 1 < l.length; j++) { ib[in_++] = a; ib[in_++] = id(l[j]); ib[in_++] = id(l[j + 1]); } }
      else { const m = vn++; for (let q = 0; q < 3; q++) vb[m * 4 + q] = (W[t[0] * 3 + q] + W[t[1] * 3 + q] + W[t[2] * 3 + q]) / 3; vb[m * 4 + 3] = ci; for (const l of e) for (let j = 0; j + 1 < l.length; j++) { ib[in_++] = m; ib[in_++] = id(l[j]); ib[in_++] = id(l[j + 1]); } } }
    c.i1 = in_; delete c.T; });
  const nw0 = walls[0].length / 3, nw1 = walls[1].length / 3, wb = new Float32Array((nw0 + nw1) * 8); let o = 0; for (const w of walls) for (let i = 0; i < w.length; i += 3) { const a = w[i] * 3, b = w[i + 1] * 3; wb[o++] = W[a]; wb[o++] = W[a + 1]; wb[o++] = W[a + 2]; wb[o++] = w[i + 2]; wb[o++] = W[b]; wb[o++] = W[b + 1]; wb[o++] = W[b + 2]; wb[o++] = w === walls[0] ? 0 : 1; }
  /* line segments for the crack map: a, b, arrival a/b, width, class */
  const seg = new Float32Array((flag.size + nv - f.nv + 1000) * 10); let sn = 0; for (const [k, [cls, size]] of flag) { const l = line(Math.floor(k / 1048576), k % 1048576), w = cls === 0 ? clamp(.32 + .42 * size, .36, 1.25) : cls === 1 ? clamp(size * 3.2, .35, 1.1) : clamp(size * 3.6, .10, .34); for (let j = 0; j + 1 < l.length; j++) { const a = l[j], b = l[j + 1]; seg.set([W[a * 3], W[a * 3 + 1], W[a * 3 + 2], W[b * 3], W[b * 3 + 1], W[b * 3 + 2], Math.min(ar[a], ARR), Math.min(ar[b], ARR), w, cls], sn * 10); sn++; } }
  for (const p of plates) delete p.T;
  return { plates, cells, vb: vb.slice(0, vn * 4), ib: ib.slice(0, in_), wb, nw0, nw1, seg: seg.subarray(0, sn * 10), sn };
}
/* ═════════════════════════ shared GLSL ═════════════════════════ */
// The planet's own shading chunk, with the city brightness turned into a variable so that the lights can die region by region.
const surfaceChunk = () => { const s = Film.glsl.planetSurface, a = s.replace(/(uniform float [^;]*?)uPlCityGain,/, '$1').replace(/uPlCityGain/g, 'dsCity'); return 'float dsCity=1.;\n' + a; };

// broken stone. r: position in rock radii, foot: pixel size in rock radii. Every octave fades out by itself through its mip level. Needs nz().
Film.glsl.dsRock = `struct RockS{ vec3 g,alb; float cav; vec4 a,b,c; };
RockS rockS(vec3 r,float seed,float foot){ const vec3 MID=vec3(.56,.5,.5); vec3 q=r*.31+seed*vec3(7.1,3.7,5.3); float l=log2(max(foot*128.*.31,1e-7)); RockS k;
  vec4 a=nz(q*.9,max(l,0.)),b=nz(q.zxy*3.1+.2,max(l+1.7,0.)),c=nz(q.yzx*10.3,max(l+3.4,0.)),d=nz(q*33.,max(l+5.1,0.)),e=nz(q.zxy*107.,max(l+6.8,0.));
  // stepped fracture faces (quantised low octaves) + grain
  float st=b.b*4.+a.g*2.,stp=abs(fract(st)-.5); k.g=(b.gba-MID)*.70+(c.gba-MID)*.95+(d.gba-MID)*.85+(e.gba-MID)*.60+(vec3(a.a,b.r,c.r)-.5)*smoothstep(.16,.0,stp)*.9;
  k.cav=clamp(.55+1.1*(b.b-.42)+1.0*(c.b-.42)+.7*(d.b-.42),.18,1.15); float crack=smoothstep(.035,.0,abs(b.a-.5))*smoothstep(.45,.60,a.b)+smoothstep(.05,.0,abs(c.a-.5))*smoothstep(.48,.62,b.g)*.6;
  // minerals: every rock its own base tone, coarse speckle, dusty pale patches; faint bedding on a third of them, only where the big noise allows it
  float s1=fract(seed*13.7),s2=fract(seed*41.3); vec3 base=s1<.45?mix(vec3(.13,.122,.118),vec3(.20,.185,.17),s2):s1<.8?mix(vec3(.23,.185,.145),vec3(.32,.265,.21),s2):mix(vec3(.17,.105,.08),vec3(.26,.17,.125),s2);
  vec3 alb=base*(.55+.75*b.g+.35*c.g); alb=mix(alb,base*1.9+.03,smoothstep(.60,.74,d.g*.6+e.g*.45)*.55); alb=mix(alb,base*.35,smoothstep(.62,.78,d.r*.6+e.r*.45)*.6); alb=mix(alb,vec3(.36,.32,.275),smoothstep(.52,.74,a.r*.55+b.r*.45)*.55);
  if(s2>.66){ float bed=nz(vec3(.3,(r.y+r.x*.35+(a.b-.5)*.55+(b.b-.5)*.22)*.55,.7),max(l+.5,0.)).b; alb*=1.+(bed-.45)*1.5*smoothstep(.42,.62,a.a); }
  k.alb=alb*k.cav*(1.-.72*crack); k.a=a; k.b=b; k.c=c; return k; }`;
// glow of matter at T kelvin (compressed so that 1100 K is dull red and 2500 K blinding)
Film.glsl.dsHeat = `vec3 blackbodyD(float T){T=clamp(T,800.,40000.)/100.;vec3 c;c.r=T<=66.?1.:1.2929362*pow(T-60.,-.1332047592);c.g=T<=66.?.39008158*log(T)-.63184144:1.1298909*pow(T-60.,-.0755148492);c.b=T>=66.?1.:(T<=19.?0.:.54320679*log(T-10.)-1.19625408);c=pow(clamp(c,0.,4.),vec3(2.2));return c/max(dot(c,vec3(.2126,.7152,.0722)),.02);}
vec3 incand(float T){ T=clamp(T,300.,9000.); float x=T/1900.,p=x*x*x; p=p*p*x*6.; if(T<900.) p*=smoothstep(600.,900.,T); return blackbodyD(max(T,900.))*min(p,900.); }`;
Film.glsl.ds = `
#include <math>
#include <hash>
#include <frame>
uniform float uAge,uDet,uTau;            // seconds since impact / since the detonation (−1 before) / decelerated detonation time
uniform mat3 uImp;                       // canonical frame (impact at +Z) → planet space
uniform vec3 uEye;                       // camera, planet space
uniform vec2 uDepth;                     // near, far of the planet pass (radii)
uniform samplerCube uCrack; uniform sampler3D uNoise3D;
#define DS_ARR ${ARR.toFixed(1)}
// what a glowing body looks like: colour of the temperature, brightness on a compressed (∝T^7) scale. 1000 K dull red … 1500 K orange ≈1 … 2400 K yellow-white ≈30
#include <dsHeat>
uniform mat4 uSunM; uniform float uSunPass; // orthographic view from the sun, used while drawing the shadow map
vec4 dsClip(vec3 rel){ if(uSunPass>.5) return uSunM*vec4(rel+uEye,1.); // camera-relative planet-space vector → clip space
  vec3 v=vec3(dot(rel,uCamRight),dot(rel,uCamUp),dot(rel,uCamFwd)); float n=uDepth.x,f=uDepth.y; return vec4(v.xy/uTanHalf+uJitter*v.z,(f+n)/(f-n)*v.z-2.*f*n/(f-n),v.z); }
float dsDist(float d){ float n=uDepth.x,f=uDepth.y; return 2.*n*f/(f+n-(d*2.-1.)*(f-n)); }  // window depth → distance along camera forward
vec3 qrot(vec4 q,vec3 v){ vec3 t=2.*cross(q.xyz,v); return v+q.w*t+cross(q.xyz,t); }
vec3 qrotI(vec4 q,vec3 v){ vec3 t=2.*cross(v,q.xyz); return v+q.w*t+cross(t,q.xyz); }
vec4 nz(vec3 p,float l){ return textureLod(uNoise3D,p,l); }
// after the blast the wreckage settles into a disc around what is left of the planet: heights above the plane ON shrink, everything starts to circle (faster further in)
uniform vec4 uOrb;                       // flattening 0..1, orbital phase at radius 1 (rad), radius of the remnant, swelling glow of the last second before the blast 0..1
const vec3 ON=vec3(-.29551,.90518,.30548);
vec3 dsOrbit(vec3 p,float id){ float k=uOrb.x; if(k<=0.) return p; float z=dot(p,ON); vec3 q=p-ON*z; float r=length(p),rp=max(length(q),1e-4); q/=rp; float rn=mix(rp,r,k),zz=z*(1.-k*(.95-.13*id*id)),a=uOrb.y/(rn*sqrt(rn)),c=cos(a),s=sin(a); return (q*c+cross(ON,q)*s)*rn+ON*zz; }
// sun hidden behind the remnant
float remShade(vec3 p){ float b=dot(p,uSunDir); return b>0.?1.:smoothstep(uOrb.z*.86,uOrb.z*1.08,length(p-uSunDir*b)); }
// when a point of the crack network opens, from its stored arrival value 0..1
float dsWhen(float a){ return .35+pow(a,1.12)*16.5; }
// ground angle reached by the shock front
float dsFront(float t){ return t<=0.?-1.:.015+.37*pow(t,.74); }
float dsFrontAge(float th){ return pow(max(th-.015,0.)/.37,1.351); }   // inverse: when the front passes angle th
float dsCrater(float t){ return .010+.052*(1.-exp(-max(t,0.)/2.6)); }
// how much of the air is left at angle th from the impact
float dsFade(float th,float t){ return (1.-smoothstep(1.,9.,t-dsFrontAge(th)*.8-1.2)*.85)*(1.-smoothstep(11.,19.,t+(1.6-th)*1.5)); }
`;
// blackbody colour, safe variant with its own name (the shared chunk is not pulled into every program)
Film.glsl.ds = `` + Film.glsl.ds;
// sunlight blocked by other plates. p: planet space, already pushed off the surface
Film.glsl.dsShadow = `uniform highp sampler2DShadow uShadow; uniform float uHasSh,uShTexel;
float sunMap(vec3 p){ if(uHasSh<.5) return 1.; vec4 q=uSunM*vec4(p,1.); vec3 s=q.xyz*.5+.5; if(any(lessThan(s,vec3(.002)))||any(greaterThan(s,vec3(.998)))) return 1.; return textureLod(uShadow,vec3(s.xy,s.z),0.); }
float sunMap4(vec3 p,float j){ if(uHasSh<.5) return 1.; vec4 q=uSunM*vec4(p,1.); vec3 s=q.xyz*.5+.5; if(any(lessThan(s,vec3(.002)))||any(greaterThan(s,vec3(.998)))) return 1.; float a=0.,r=1.3/2048.; float c=cos(j*6.283),d=sin(j*6.283); a+=textureLod(uShadow,vec3(s.xy+vec2(c,d)*r,s.z),0.); a+=textureLod(uShadow,vec3(s.xy+vec2(-d,c)*r,s.z),0.); a+=textureLod(uShadow,vec3(s.xy-vec2(c,d)*r,s.z),0.); a+=textureLod(uShadow,vec3(s.xy-vec2(-d,c)*r,s.z),0.); return a*.25; }`;
// rigid motions, one row of three texels per fragment: rotation quaternion · translation, heat · separation 0..1, size, seed, plate-level light
Film.glsl.dsMove = `uniform highp sampler2D uMove; ivec2 dsCell(float c,int k){ int i=int(c+.5); return ivec2((i%128)*3+k,i/128); }`;
/* ═════════════════════════ solid parts: crack map bake, crust tops, walls, mantle ═════════════════════════ */
const FACE_GLSL = `vec3 cubeDir(int f, vec2 uv){ vec2 s=uv*2.-1.; vec3 d;
  if(f==0)d=vec3(1.,-s.y,-s.x); else if(f==1)d=vec3(-1.,-s.y,s.x); else if(f==2)d=vec3(s.x,1.,s.y);
  else if(f==3)d=vec3(s.x,-1.,-s.y); else if(f==4)d=vec3(s.x,-s.y,1.); else d=vec3(-s.x,-s.y,-1.); return normalize(d); }`;
// every crack segment becomes a small quad on the cube faces it touches; the depth test keeps the nearest crack. rg: plate borders (distance/width, arrival), ba: finer cracks
const SEG_VS = `
layout(location=0) in vec3 aA; layout(location=1) in vec3 aB; layout(location=2) in vec4 aI; // arrival a, b, width, class
uniform int uFace; uniform vec2 uRange; flat out vec3 vA,vB; flat out vec4 vI; out vec3 vDir;
void main(){ vec2 q=vec2(float(gl_VertexID==1||gl_VertexID==2||gl_VertexID==4),float(gl_VertexID==2||gl_VertexID==4||gl_VertexID==5)); vA=aA; vB=aB; vI=aI; bool fine=aI.w>.5; float R=(fine?uRange.y:uRange.x)*min(aI.z*1.35,1.);
  vec3 t=normalize(aB-aA+1e-9),n=normalize(cross(aA+aB,t)); vec3 p=mix(aA-t*R,aB+t*R,q.x)+n*R*(q.y*2.-1.); vDir=p; vec3 c; // face coordinates with the major axis as w
  if(uFace==0)c=vec3(-p.z,-p.y,p.x); else if(uFace==1)c=vec3(p.z,-p.y,-p.x); else if(uFace==2)c=vec3(p.x,p.z,p.y); else if(uFace==3)c=vec3(p.x,-p.z,-p.y); else if(uFace==4)c=vec3(p.x,-p.y,p.z); else c=vec3(-p.x,-p.y,-p.z);
  gl_Position=vec4(c.xy,0.,c.z); }`;
const SEG_FS = `flat in vec3 vA,vB; flat in vec4 vI; in vec3 vDir; out vec4 o; uniform vec2 uRange;
void main(){ vec3 p=normalize(vDir),ba=vB-vA,pa=p-vA; float h=clamp(dot(pa,ba)/max(dot(ba,ba),1e-12),0.,1.); float d=length(pa-ba*h),w=vI.z; float n=d/w/(vI.w>.5?uRange.y:uRange.x); if(n>=1.) discard; float a=mix(vI.x,vI.y,h)/${ARR.toFixed(1)}; o=vec4(n,a,n,a); gl_FragDepth=n; }`;

const MOVE_VS = `
#include <dsMove>
vec3 wallNoise(vec3 p,float v){ return (textureLod(uNoise3D,p*3.1+v*.09,1.).gbr-vec3(.55,.5,.4))*1.2+(textureLod(uNoise3D,p.yzx*8.3+v*.23+.4,0.).gbr-vec3(.55,.5,.4))*1.25+(textureLod(uNoise3D,p.zxy*17.+v*.6,0.).gbr-vec3(.55,.5,.4))*.38; }
float botDepth(vec3 d){ return 1.+.5*(textureLod(uNoise3D,d*5.,1.).b-.5)+1.1*(textureLod(uNoise3D,d.zxy*12.+.7,0.).b-.45); }   // depth of the underside, in plate thicknesses
`;
const TOP_VS = `#include <ds>
${MOVE_VS}
layout(location=0) in vec4 aPos; uniform float uSide; // 0 top, 1 underside
flat out vec4 vQ,vP,vS; out vec3 vRest,vRel; out float vV;
void main(){ vQ=texelFetch(uMove,dsCell(aPos.w,0),0); vP=texelFetch(uMove,dsCell(aPos.w,1),0); vS=texelFetch(uMove,dsCell(aPos.w,2),0); vec3 d=normalize(aPos.xyz),p=d; vV=uSide;
  if(uSide>.5){ float H=vS.y*(vS.w>.001?mix(.22,1.,vS.w):1.); p=d*(1.-H*botDepth(d))+wallNoise(d,1.)*H*(vS.w>.001?mix(.06,.42,vS.w):.42); } if(vS.w>.001) p-=d*(1.-vS.w);
  vRest=p; vec3 w=qrot(vQ,uImp*p)+vP.xyz; vRel=w-uEye; gl_Position=vS.x<-1.?vec4(2.,2.,2.,1.):dsClip(vRel); }`;

const CRUST_FS = `
#include <dsSurface>
#include <ds>
#include <dsShadow>
flat in vec4 vQ,vP,vS; in vec3 vRest,vRel; out vec4 o; uniform vec4 uFlash; uniform vec3 uFlashCol,uGasE;
// light of the crack network at canonical direction c. x: emission temperature (0 = closed), y: how much lava light falls on the surroundings
void main(){
  vec3 rd=rayDir(gl_FragCoord.xy/uRes),ro=uPlCam; vec3 roR=qrotI(vQ,ro-vP.xyz),rdR=qrotI(vQ,rd),sunR=qrotI(vQ,uPlSun);
  vec3 cr=cross(roR,rdR); float hc=dot(cr,cr)-1.,tc=-dot(roR,rdR),tg=tc-sqrt(max(-hc,0.)); if(uDet>0.) tg=length(vRel);
  vec3 X=uDet>0.?normalize(uImp*vRest):normalize(roR+rdR*tg); float foot=uPlPix*tg,nv=max(dot(X,-rdR),.0),fm=foot/sqrt(max(nv,.07));
  vec3 C=X*uImp; float th=atan(length(C.xy),C.z),t=uAge,sep=vS.x;
  float ln=log2(max(fm*128.,1e-6));
  vec4 n1=nz(C*2.3+.1,max(ln+1.2,0.)),n2=nz(C.zxy*9.7+.3,max(ln+3.3,0.)),n3=nz(C.yzx*41.,max(ln+5.4,0.)),n4=nz(C*173.,max(ln+7.4,0.));
  /* shock front racing outwards through the cloud deck */
  float fr=dsFront(t),wob=(n1.b-.5)*.07+(n2.b-.5)*.035+(n3.b-.5)*.012,dl=th-fr+wob*min(t,1.)*(1.+.3*t*.2); float behind=t>0.?smoothstep(0.,-.045,dl):0.,after=t>0.?smoothstep(-.01,-.34,dl):0.;
  float shred=smoothstep(.40,.72,n2.g*.6+n3.g*.45+n1.b*.15); float keep=1.-behind*mix(.35,.66,after)*mix(1.,.22,smoothstep(.30,1.1,th))*(1.-.85*shred); keep*=1.-smoothstep(9.,17.,t+(1.6-th)*2.); float band=t>0.?exp(-sq((dl+.012)/.013))+.35*exp(-sq((dl+.040)/.024)):0.; band*=exp(-th*.55)*smoothstep(0.,.35,t);
  dsCity=1.; { float die=smoothstep(-.02,-.10,dl+(n2.a-.5)*.2); dsCity=1.-die; dsCity*=1.-smoothstep(5.,13.,t-th*2.+n3.a*3.); }
  PlSurf s; vec3 col; float shade=1.;
  if(uDet<=0.) col=planetShade(X,-rdR,sunR,foot,uPlCloudGain*keep*(1.+1.1*band),s);
  else { vec3 q=plTex(X); s.albedo=textureLod(uPlSurf,q,max(log2(fm/7.7e-4),0.)).rgb; s.cloud=0.; s.top=0.; s.water=0.; s.city=0.; s.n=X; col=s.albedo*uPlSunE*max(dot(X,sunR),0.)/PI; }
  if(uHasSh>.5){ vec3 Xw=qrot(vQ,X); float sh=sunMap4(vRel+uEye+Xw*uShTexel*2.5+uSunDir*uShTexel*1.5,ign(gl_FragCoord.xy)); shade=mix(1.,.06+.94*sh,smoothstep(0.,.25,uHasSh-.5+max(uDet,0.))); col*=shade; }
  float nl=dot(X,sunR),sunl=max(nl,0.); vec3 Ts=planetSunT(1.001,nl)*uPlSunE*shade;

  /* scoured, burning ground; dust and steam driven outwards behind the front */
  if(t>0.){
    vec2 az=C.xy/max(length(C.xy),1e-4); float lr=ln-log2(max(sin(min(th,1.57)),.04)); float r0_=nz(vec3(az*1.3,th*.9+.2),max(lr+1.,0.)).b,r1_=nz(vec3(az*4.7,th*1.7),max(lr+3.,0.)).b,r2_=nz(vec3(az*15.,th*4.5),max(lr+4.6,0.)).b,r3_=nz(vec3(az*47.,th*13.),max(lr+6.2,0.)).b; float rad=r0_*.34+r1_*.28+r2_*.22+r3_*.16; float fil=smoothstep(.49,.645,rad+.10*exp(-sq(th/.22))-.035*smoothstep(.2,1.2,th)); float reach=mix(1.-smoothstep(.35,1.3,th)*.72,1.,smoothstep(6.,15.,t));
    float burn=smoothstep(0.,-.16,dl)*reach*smoothstep(.2,2.,t); vec3 Eg=Ts*(sunl*.9+.04)+planetSkyE(nl)*.8;
    float du=burn*clamp(fil*(.35+.65*smoothstep(.3,.62,n2.b*.6+n3.b*.4))+.55*exp(-sq(th/.13))+.35*smoothstep(7.,14.,t+(1.-th)*2.)*(1.6*(n1.b-.2)+1.5*(n2.b-.5)),0.,.95); float relief=clamp(1.+.9*(n3.b-nz(C.yzx*41.+(uPlSun*uImp).yzx*.10,max(ln+5.4,0.)).b)+1.0*(n4.g-.55),.40,1.7);
    vec3 dust=mix(mix(vec3(.17,.128,.096),vec3(.37,.30,.235),n2.g),mix(mix(vec3(.40,.43,.46),vec3(.70,.72,.74),n2.g),mix(vec3(.12,.102,.087),vec3(.43,.36,.295),n3.g*.6+n2.g*.4),smoothstep(7.,13.,t+(1.2-th)*2.)),s.water*.85)*Eg*relief/PI;                                              // brown dust over land, spray and steam over the sea
    col=mix(col*mix(1.,.5,burn*(1.-s.water)),dust,du*mix(.88,.52,s.water));
    col=mix(col,(Ts*(sunl*.82+.08)*(.70+.6*n3.b)+planetSkyE(nl)*.8)*.90/PI,clamp(band*(.35+1.3*(n2.b-.3)+.9*(n3.b-.5)),0.,.9));
    float em=smoothstep(.60,.80,n4.a*.55+n3.a*.38+rad*.18)*burn*(1.-s.water)*(1.-smoothstep(.25,1.3,th)); col+=incand(1250.+420.*n4.g)*em*(.35+.9*exp(-t*.12));                                                 // fires
    col+=incand(1950.)*exp(-sq((dl+.02)/.014))*(.15+n3.g)*exp(-th*7.5)*1.5*smoothstep(.05,.2,t);
  }
  /* cracks */
  vec3 em=vec3(0); float cut=0.;
  if(t>.3){
    vec3 Cw=normalize(C+(n3.bga-vec3(.5,.56,.5))*.0022+(n4.bga-vec3(.5,.56,.5))*.0009); float lc=max(log2(fm/7.7e-4)+.0,0.); vec4 k=textureLod(uCrack,Cw,lc); float hot=n2.b*.55+n3.b*.45; // patchy supply of magma along the cracks
    float a0=t-dsWhen(k.g),a1=t-dsWhen(k.a)-9.*smoothstep(.44,.60,n1.g*.5+n2.a*.5),W0=.0074*(.24+.86*smoothstep(.34,.64,n2.a*.5+n1.g*.5))*(1.-exp(-max(a0,0.)/2.4))*(1.+.35*smoothstep(10.,18.,t))*(1.-.70*smoothstep(.02,.10,length(vP.xyz))),W1=.0052*(1.-exp(-max(a1,0.)/2.6)); float d0=k.r*.05,d1=k.b*.03; float close=1.-.82*smoothstep(0.,60.,uDet);
    // look into the canyon: where does the sight line meet the magma level below the rim?
    vec3 Vt=(-rdR-X*nv)*uImp; float dep=.0105; vec3 C2=normalize(Cw-Vt*dep/max(nv,.22)); vec4 k2=textureLod(uCrack,C2,lc); float e0=k2.r*.05;
    float in0=clamp((W0-d0)/(fm*1.6)+.5,0.,1.)*step(0.,a0)*step(k.r,.98)*smoothstep(0.,.0006,W0),in1=clamp((W1-d1)/(fm*4.5)+.5,0.,1.)*step(0.,a1)*step(k.b,.98)*smoothstep(0.,.0006,W1);
    float x=clamp(e0/max(W0,1e-4),0.,1.6); float Tm=mix(2350.,1180.,pow(min(x,1.),1.4))-(1.-hot)*520.*(1.-.6*exp(-a0*.35)); Tm+=(n4.b-.5)*760.+(n3.g-.56)*420.; vec3 lava=incand(Tm)*1.0; lava*=mix(1.,.10,smoothstep(.85,1.25,x)); lava+=vec3(.02)*Ts*.05;
    float x1=clamp(d1/max(W1,1e-4),0.,1.); float T1=mix(1800.,980.,sqrt(x1))-(1.-hot)*760.+260.*exp(-max(a1,0.)*.8)+250.*(n1.g-.55); vec3 lv1=incand(T1);
    float young=exp(-max(a0,0.)*.7)*step(0.,a0); lava*=1.+2.*young;
    vec3 sp=incand(1500.)*(exp(-d0/.0065)*(1.-exp(-max(a0,0.)*.5))*step(k.r,.97)*(.35+.9*hot)*.75+exp(-d1/.0028)*(1.-exp(-max(a1,0.)*.5))*step(k.b,.97)*.10*hot);
    sp+=incand(1420.)*exp(-d0/.021)*smoothstep(8.,17.,t)*step(k.r,.97)*(.25+.75*n1.b)*max(1.+2.2*(n3.g-n3.b)+1.6*(n4.g-n4.b),.12)*.95; sp+=incand(1530.)*(exp(-d0/.0095)*1.25+exp(-d0/.030)*.34)*step(k.r,.985)*smoothstep(8.5,15.,t)*(.08+2.4*smoothstep(.36,.66,n1.a*.6+n2.b*.4))*max(1.+2.4*(n3.g-n3.b)+1.9*(n4.g-n4.b),.10); sp+=incand(1330.)*smoothstep(9.,20.,t)*(.16+.7*n2.b*n1.b)*.95*max(1.+2.6*(n3.g-n3.b)+1.8*(n4.g-n4.b),.1);       // light of the open mantle raking over the plates
    float scorch=exp(-d0/.0055)*(1.-exp(-max(a0,0.)*.45))*step(0.,a0)*(1.-s.cloud); col*=1.-.75*scorch;
    vec3 rec=mix(s.albedo*.9+.02+vec3(.17,.145,.125)*smoothstep(7.,13.,t)*(.25+1.3*n3.g*n2.g+.5*n4.g),vec3(.62),s.cloud); col+=sp*rec;
    col=mix(col,lv1+col*.42*(1.-smoothstep(1000.,1350.,T1)),in1*(1.-s.cloud*.75)); col=mix(col,lava,in0*(1.-s.cloud*.35));
  }
  /* the wound */
  if(t>0.){ float rc=dsCrater(t),rh=2.*sin(th*.5),rw=rh*(1.+.42*(n2.b-.5)+.30*(n3.b-.5)); float in_=smoothstep(rc,rc*.86,rw); float lake=clamp(rw/rc,0.,1.);
    float cv=nz(C*61.+vec3(0,0,t*.05),max(ln+5.9,0.)).b; float T2=mix(3400.,1500.,lake*lake)+(cv-.5)*1500.*lake-120.*max(t-5.,0.); vec3 hole=incand(T2)*(1.+3.*exp(-t));
    float rim=smoothstep(rc*2.6,rc*1.02,rw)*(1.-in_); float ray=nz(vec3(C.xy/max(length(C.xy),1e-4)*3.3,rh*4.),max(ln+3.,0.)).b; col*=1.-.8*rim*smoothstep(.3,.6,ray+.25*rim); col+=incand(1150.+900.*exp(-t*.5)-700.*(rw/rc-1.)+500.*(ray-.5)+400.*(n4.b-.5))*rim*.8;
    col=mix(col,hole,in_); }
  /* flash and fireball light raking over ground and clouds */
  if(uFlash.x>0.){ vec3 Lv=uImp[2]*(1.+uFlash.y)-X; float d2=dot(Lv,Lv); vec3 Ln=Lv/sqrt(d2); float g=max(dot(X,Ln),0.),gc=g*.75+.25*smoothstep(-.15,.25,dot(X,Ln)); col+=uFlashCol*uFlash.x/(d2+uFlash.z)*(s.albedo*g*(1.-s.cloud)+.72*gc*s.cloud+.03*s.water*g)/PI; }
  /* air in front */
  float fade=dsFade(th,t); vec3 A=vec3(0),Tr=vec3(1);
  if(fade>.003&&uDet<=0.){ vec3 c0=cross(ro,rd); float h0=dot(c0,c0)-1.,tc0=-dot(ro,rd),xt=sqrt(max(PL_TOP*PL_TOP-1.-h0,0.)),t0=max(tc0-xt,0.); float te=tg; if(sep<=0.){ float e=s.top*(2.+s.top)-hc; te=e>0.?tc-sqrt(e):tg; } A=planetAir(ro,rd,t0,te,true,fade,Tr); col=col*Tr+A;
    if(uPlGlow>0.){ float nt=1.-smoothstep(-.32,-.05,dot(normalize(ro+rd*te),uPlSun)); if(nt>0.) col+=plAirglow(hc,0.,true,X)*nt*uPlGlow*fade*mix(1.,.30,smoothstep(1.25,2.4,length(ro))); } }
  o=vec4(min(max(col,vec3(0)),vec3(6e4)),1.);
}`;

// everything past the limb: air, airglow, cloud tops standing above the horizon (same maths as planetPixel's sky branch)
const LIMB_FS = `
#include <dsSurface>
#include <ds>
in vec2 vUv; out vec4 o;
void main(){ vec3 ro=uPlCam,rd=rayDir(gl_FragCoord.xy/uRes); vec3 cr=cross(ro,rd); float hc=dot(cr,cr)-1.,tc=-dot(ro,rd),ht=PL_TOP*PL_TOP-1.-hc; o=vec4(0); if(ht<=0.||tc<=0.) discard; float xt=sqrt(ht);
  vec3 X=normalize(ro+rd*tc),C=X*uImp; float th=atan(length(C.xy),C.z),fade=dsFade(th,uAge); float dl=th-dsFront(uAge); vec3 T,A; A=planetAir(ro,rd,max(tc-xt,0.),tc+xt,false,fade,T); vec3 col=A; float cover=0.;
  float hcl=PL_HC*(2.+PL_HC)-hc; if(hcl>0.&&hc>0.){ float h=length(ro+rd*tc)-1.,foot=uPlPix*tc; vec4 c=planetClouds(X,foot*2.); float tp=plTop(c); float a=smoothstep(-foot,foot,tp-h)*plAlpha(plOpt(c)*3.)*uPlCloudGain*smoothstep(-.1,.0,dl);
    if(a>.003){ float nl=dot(X,uPlSun); vec3 w=(planetSunT(1.+tp,nl)*uPlSunE*(.12+.6*max(nl,0.))+planetSkyE(nl)*.8+.01*uPlMoon)*.8/PI; vec3 T2,A2; A2=planetAir(ro,rd,max(tc-xt,0.),tc,true,fade,T2); col=mix(A,w*T2+A2,a); cover=a; } }
  if(uPlGlow>0.){ float nt=1.-smoothstep(-.32,-.05,dot(X,uPlSun)); if(nt>0.) col+=plAirglow(hc,0.,false,X)*nt*uPlGlow*fade*mix(1.,.30,smoothstep(1.25,2.4,length(ro))); }
  float edge=clamp(.5+hc*.5/(uPlPix*tc),0.,1.); o=vec4(max(col,vec3(0)),cover); }`;

/* side walls: one instance per border segment, a strip of rows from the surface down */
const WALL_VS = `#include <ds>
${MOVE_VS}
layout(location=0) in vec4 aA; layout(location=1) in vec4 aB; uniform float uRows;
flat out vec4 vQ,vP,vS; out vec3 vRest,vRel; out float vV;
void main(){ vS=texelFetch(uMove,dsCell(aA.w,2),0); if(vS.x<=0.||(aB.w>.5&&vS.w<.001)){ vQ=vP=vec4(0.); vRest=vRel=vec3(0.); vV=0.; gl_Position=vec4(2.,2.,2.,1.); return; } vQ=texelFetch(uMove,dsCell(aA.w,0),0); vP=texelFetch(uMove,dsCell(aA.w,1),0); int k=gl_VertexID%6; float row=float(gl_VertexID/6); vec2 q=vec2(float(k==2||k==4||k==5),float(k==1||k==2||k==4)); // quad: a-top, a-bottom, b-bottom · a-top, b-bottom, b-top
  if(k==0){q=vec2(0,0);} else if(k==1){q=vec2(0,1);} else if(k==2){q=vec2(1,1);} else if(k==3){q=vec2(0,0);} else if(k==4){q=vec2(1,1);} else q=vec2(1,0);
  float v=(row+q.y)/uRows; v=v*(.55+.45*v); if(row+q.y>=uRows) v=1.; vV=v; vec3 d=normalize(mix(aA.xyz,aB.xyz,q.x)); float H=vS.y*(vS.w>.001?mix(.22,1.,vS.w):1.); float bot=botDepth(d);
  vec3 p=d*(1.-H*v*mix(1.,bot,v))+wallNoise(d,v)*H*(vS.w>.001?mix(.06,.42,vS.w):.42)*smoothstep(0.,.35,v)*clamp(vS.x,0.,1.); if(vS.w>.001) p-=d*(1.-vS.w); vRest=p; vec3 w=qrot(vQ,uImp*p)+vP.xyz; vRel=w-uEye;
  gl_Position=dsClip(vRel); }`;
const ROCK_FS = `
#include <ds>
#include <dsShadow>
flat in vec4 vQ,vP,vS; in vec3 vRest,vRel; in float vV; out vec4 o; uniform vec3 uGasE,uHotL; // ambient light from glowing gas; central light: rgb·distance²
void main(){
  vec3 rd=normalize(vRel); float dist=length(vRel),foot=dist*2.*uTanHalf.y/uRes.y,ln=log2(max(foot*128.,1e-6)); vec3 q=vRest;
  vec3 n=normalize(cross(dFdx(vRel),dFdy(vRel))); if(dot(n,rd)>0.) n=-n;
  float sd=vS.z; vec4 a=nz(q*5.3+sd,max(ln+2.4,0.)),b=nz(q.zxy*19.+sd,max(ln+4.2,0.)),c=nz(q.yzx*67.,max(ln+6.1,0.)),e=nz(q*230.,max(ln+7.8,0.)),f=nz(q.zxy*790.,max(ln+9.6,0.)); const vec3 MD=vec3(.56,.5,.5);
  // broken faces: terraces where the low octaves are quantised, then grain at every scale the pixel can still resolve
  float st=b.b*4.5+a.g*2.5,stp=smoothstep(.17,.0,abs(fract(st)-.5)); vec3 g=(a.gba-MD)*.45+(b.gba-MD)*.95+(c.gba-MD)*1.05+(e.gba-MD)*.85+(f.gba-MD)*.6+(vec3(a.a,b.r,c.r)-.5)*stp*1.2; g=qrot(vQ,uImp*g); n=normalize(n+g*.95); if(dot(n,rd)>0.) n=normalize(n-rd*dot(n,rd)*1.05);
  float cav=clamp(.62+1.0*(b.b-.42)+.85*(c.b-.42)+.6*(e.b-.42),.22,1.12);
  // faint beds that follow depth, folded and broken by the noise, only on some faces; every fragment has its own tint
  float v=vV+(a.b-.5)*.30+(b.b-.5)*.10; float bed=nz(vec3(.37,v*1.3,.11+sd),0.).b*.55+nz(vec3(.71,v*4.1,.51),0.).b*.45; vec3 base=sd<.4?mix(vec3(.150,.138,.130),vec3(.21,.19,.172),sd*2.5):sd<.75?mix(vec3(.24,.19,.15),vec3(.31,.255,.205),(sd-.4)*2.8):mix(vec3(.19,.125,.098),vec3(.26,.175,.13),(sd-.75)*4.);
  vec3 alb=base*(.62+.55*b.g+.30*c.g)*(1.+(bed-.45)*1.3*smoothstep(.40,.62,a.a)); alb=mix(alb,base*1.7+.02,smoothstep(.60,.76,e.g*.6+f.g*.45)*.45); alb=mix(alb,base*.40,smoothstep(.62,.78,e.r*.6+f.r*.45)*.5); alb=mix(alb,vec3(.33,.285,.235),smoothstep(.50,.74,a.r*.55+b.r*.45)*.5); alb=mix(alb,vec3(.29,.225,.165),smoothstep(.10,.02,vV+(b.b-.5)*.08)); alb*=cav;
  float heat=vP.w; // temperature of the underside in K/1000
  float Tk=mix(520.,1.,.0)+0.; float h=clamp(vV+(a.g-.55)*.50+(b.b-.5)*.45+(bed-.5)*.35,0.,1.2); Tk=mix(420.,heat*1000.,smoothstep(.34,1.08,h)); float vein=1.-smoothstep(.0,.055,abs(b.b-.5)+.5*abs(a.b-.5)); Tk+=vein*heat*300.*smoothstep(.25,.7,vV); Tk-=(1.-c.g)*heat*150.;
  vec3 L=incand(Tk); vec3 up=normalize(vRel+uEye);
  float sh=sunMap4(vRel+uEye+n*uShTexel*2.2+uSunDir*uShTexel*1.6,ign(gl_FragCoord.xy)); vec3 col=alb/PI*(uSunCol*max(dot(n,uSunDir),0.)*sh+uGasE*(.6+.4*dot(n,-up))+vec3(.010,.012,.016)); vec3 pc=vRel+uEye; float r2=max(dot(pc,pc),.2); col+=alb/PI*uHotL*max(dot(n,-up)*.8+.2,0.)/r2; o=vec4(min(max(col+L,vec3(0)),vec3(6e4)),1.); }`;

/* what is left of the planet, baked once into a cube map: r radius (1 = mean), g glowing fissures, b the open wound, a tone of the block */
const REM_FS = `#include <math>
#include <hash>
in vec2 vUv; out vec4 o; uniform int uFace; uniform sampler3D uNoise3D; ${FACE_GLSL}
vec4 nz(vec3 p){ return textureLod(uNoise3D,p,0.); }
const vec3 MD=vec3(.5,.56,.5);
// jittered lattice: distance to the two nearest centres, id and centre of the nearest
void cells(vec3 p,out float d1,out float d2,out vec3 id,out vec3 ce){ vec3 i=floor(p); d1=9.; d2=9.; id=i; ce=p; for(int k=0;k<27;k++){ vec3 g=i+vec3(float(k%3),float((k/3)%3),float(k/9))-1.; vec3 c=g+.1+.8*hash33(g); float d=length(c-p); if(d<d1){d2=d1;d1=d;id=g;ce=c;} else if(d<d2)d2=d; } }
vec3 bc,W; float A,RB; vec4 N1,N2;
// large shape: great blocks each tipped its own way, the wound (half a hemisphere blown out), a second bite that spoils the outline, a rift right around the body
float big(vec3 d,out float g1,out vec3 r1,out float in_,out float x,out float rift){
  float a1,a2; vec3 i1,c1,q1=(d+W)*1.55+3.7; cells(q1,a1,a2,i1,c1); r1=hash33(i1+31.); vec3 t1=hash33(i1+77.)-.5; g1=a2-a1; float h=.99+(r1.x-.5)*.10+dot(q1-c1,t1)*.23+(N1.b-.5)*.09;
  A=acos(clamp(dot(normalize(d+W*.45),bc),-1.,1.)); RB=.74+.42*(N1.g-.56)+.05*(N2.b-.5); in_=smoothstep(RB+.03,RB-.05,A); x=clamp(A/max(RB,.1),0.,1.4); float fl=.66+.34*pow(x,2.0)+.04*(N1.b-.5); { float te=fl*13.+N2.b*1.1; fl+=(smoothstep(.12,.88,fract(te))-fract(te))*.062*smoothstep(.45,.75,x); } h+=.05*exp(-sq((A-RB-.05)/.08))*(.3+1.4*r1.y); h=mix(h,min(h,fl),in_);
  vec3 bd=normalize(vec3(.70,.67,-.05)); float a_=acos(clamp(dot(normalize(d+W*.5),bd),-1.,1.)); h=mix(h,min(h,.77+.17*sq(a_/.5)),smoothstep(.52,.36,a_+.5*(N1.a-.5)));
  vec3 rn=normalize(cross(bc,vec3(.95,.18,-.20))); float rf=abs(dot(normalize(d+W*1.1),rn)),fa=smoothstep(2.7,.6,A),rw=.006+.030*fa; rift=(1.-smoothstep(rw*.2,rw,rf))*smoothstep(.15,.4,fa); return h-rift*.07*(1.-in_); }
void main(){ vec3 d=cubeDir(uFace,vUv); W=(nz(d*.31+.1).bga-MD)*.75+(nz(d.zxy*1.1+.3).bga-MD)*.22+(nz(d.yzx*4.1+.3).bga-MD)*.045; bc=normalize(vec3(-.373,-.180,.911)); N1=nz(d*1.3+.7); N2=nz(d.zxy*5.3);
  float g1,in_,x,rift; vec3 r1; float h0=big(d,g1,r1,in_,x,rift);
  // everything finer is laid out in 3-D on that shape, so that steep walls carry the same detail as flat ground
  vec3 P=d*h0,ws=(nz(P*2.3+.1).bga-MD)*.16+(nz(P.yzx*9.+.3).bga-MD)*.035; float b1,b2,e1,e2; vec3 i2,c2,i3,c3,q2=(P+ws)*4.7+1.3,q3=(P+ws*.8)*12.5+5.1; cells(q2,b1,b2,i2,c2); cells(q3,e1,e2,i3,c3); vec3 r2=hash33(i2+13.),t2=hash33(i2+57.)-.5,r3=hash33(i3+3.),t3=hash33(i3+91.)-.5; float g2=b2-b1,g3=e2-e1;
  vec4 n3=nz(P*9.),n4=nz(P.yzx*27.); float rough=1.-in_*(1.-smoothstep(.42,.75,x)); float gap1=(1.-smoothstep(.0,.03+.07*r1.y,g1))*(1.-in_),gap2=(1.-smoothstep(.0,.04+.09*r2.y,g2))*smoothstep(.25,.5,r2.z),gap3=(1.-smoothstep(.0,.16,g3))*smoothstep(.45,.6,r3.z);
  float h=h0-gap1*.055+rough*mix(1.,.42,in_)*((r2.x-.5)*.040+dot(q2-c2,t2)*.040+(r3.x-.5)*.010+dot(q3-c3,t3)*.016-gap2*.020-gap3*.006+(n3.b-.5)*.008+(n4.b-.5)*.005+(nz(P*61.).b-.5)*.0035);
  // supply of heat: strong around the wound, patchy elsewhere
  float act=smoothstep(.26,.60,nz(d*.55+.15).b*.62+N2.b*.18+.32*exp(-sq(A/1.25))-.02); float f=max(max(gap1*gap1*act,rift*(.25+.75*act)),max(gap2*gap2*act*.60,gap3*gap3*act*act*.30)); f*=1.-.7*in_;
  float melt=in_*(1.-smoothstep(.47,.80,x+(N2.b-.5)*.30+(n3.b-.5)*.22+(r3.x-.5)*.08)); // lava lake at the bottom, plates of dark skin with bright seams
  float s2=1.-smoothstep(.0,.13,g2+(n4.b-.5)*.10),s3=1.-smoothstep(.0,.16,g3+(n4.b-.5)*.18); f=mix(f,max(s2,s3*.62),smoothstep(.15,.5,melt)); f=max(f,in_*smoothstep(.45,.75,x)*(1.-smoothstep(.8,1.05,x))*gap2*.75);
  o=vec4(h,clamp(f,0.,1.),melt,clamp(r1.z*.45+r2.y*.35+r3.y*.2,0.,1.)); }`;
/* mantle: the incandescent inside; later the cooling remnant */
const MANT_VS = `#include <ds>
layout(location=0) in vec3 aPos; uniform vec4 uMan; uniform samplerCube uRem; out vec3 vRest,vRel; // radius, relief, crust 0..1, brightness
void main(){ vec3 d=normalize(aPos); vRest=d; float h=uDet>0.?mix(1.,textureLod(uRem,d,1.8).r,uMan.y):1.+uMan.y*((textureLod(uNoise3D,d*.23+.37,0.).b-.5)*1.9+(textureLod(uNoise3D,d.zxy*.61+.1,0.).b-.5)*1.1); vec3 p=uImp*d*uMan.x*h; vRel=p-uEye; gl_Position=dsClip(vRel); }`;
const MANT_FS = `#include <ds>
#include <dsShadow>
in vec3 vRest,vRel; out vec4 o; uniform vec4 uMan; uniform samplerCube uRem;
float rh(vec3 d,float l){ return textureLod(uRem,d,l).r; }
void main(){ vec3 d=normalize(vRest),rd=normalize(vRel); float dist=length(vRel),foot=dist*2.*uTanHalf.y/uRes.y/max(uMan.x,.1),ln=log2(max(foot*128.,1e-6)); float tm=uAge,z=uMan.z;
  vec3 n=normalize(cross(dFdx(vRel),dFdy(vRel))); if(dot(n,rd)>0.) n=-n;
  // slow overturning: coordinates drift along a curl-ish field
  vec3 w=(textureLod(uNoise3D,d*.9+vec3(0,tm*.0016,0),0.).bga-vec3(.5,.56,.5))*.55+(textureLod(uNoise3D,d.zxy*3.1+tm*.003,max(ln+1.7,0.)).bga-vec3(.5,.56,.5))*.13; vec3 q=d+w;
  float l=max(ln-7.+9.+.35,0.); vec4 m=uDet>0.?textureLod(uRem,d,l):vec4(1.,0.,0.,0.); vec3 D3=d*mix(1.,m.r,uMan.y); q+=D3-d; // position in 3-D, so that patterns do not smear down steep walls
  vec4 a=nz(q*2.1,max(ln+1.1,0.)),b=nz(q.yzx*7.3+.2,max(ln+2.9,0.)),c=nz(q*29.,max(ln+4.9,0.)),e=nz(D3.zxy*97.,max(ln+6.6,0.));
  float up=smoothstep(.36,.66,a.b*.7+b.b*.3);                                                 // upwelling
  float seam=min(abs(a.b-.5)*2.2,abs(b.b-.5)*1.5+.02); float ln1=1.-smoothstep(.0,.10,seam+(c.b-.5)*.10); float skin=smoothstep(.40,.68,b.g*.55+c.g*.35+e.g*.25-.25*up)*(1.-ln1);  // solidified skin between the seams
  float T=mix(1250.,2150.,up)+ln1*520.+(c.b-.5)*420.+(e.b-.5)*240.; T=mix(T,mix(700.,980.,c.b),skin*.6);
  vec3 alb=vec3(.115,.100,.090)*(.45+1.0*c.g),glow=vec3(0.); vec3 g=(b.gba-vec3(.56,.5,.5))*1.0+(c.gba-vec3(.56,.5,.5))*1.1+(e.gba-vec3(.56,.5,.5))*.8; float cav=1.;
  if(uDet>0.){ // the broken body: relief from the baked map, lit rock, lava in the wound and in the fissures
    vec3 t1=normalize(cross(abs(d.y)<.9?vec3(0,1,0):vec3(1,0,0),d)),t2=cross(d,t1); float ee=.0032*exp2(l); vec2 gr=vec2(rh(normalize(d+t1*ee),l)-rh(normalize(d-t1*ee),l),rh(normalize(d+t2*ee),l)-rh(normalize(d-t2*ee),l))/(2.*ee)*uMan.y;
    n=normalize(uImp*(d*mix(1.,m.r,uMan.y)-t1*gr.x-t2*gr.y)); cav=clamp(1.+(m.r-rh(d,l+3.))*7.,.35,1.25);
    vec4 f1=nz(D3*13.,max(ln+3.7,0.)),f2=nz(D3.yzx*41.+.2,max(ln+5.4,0.)); g=(f1.gba-vec3(.56,.5,.5))*.55+(f2.gba-vec3(.56,.5,.5))*.8+(e.gba-vec3(.56,.5,.5))*.7;
    float dust=smoothstep(.45,.80,f1.b*.6+m.a*.5); alb=mix(mix(vec3(.050,.047,.046),vec3(.100,.088,.080),m.a),vec3(.175,.152,.130),dust*.62)*(.50+.95*f2.g);
    // lava: rafts of dark skin drifting on the melt, bright seams between them; walls glow where they are still being undermined
    float melt=m.b; float open_=smoothstep(.52,.68,a.b*.62+b.b*.38+.05*melt); float Tl=mix(mix(980.,1520.,open_),1960.,pow(m.g,1.25))+260.*(c.b-.5)+170.*(e.b-.5);
    float fs=clamp(m.g*1.25-.55*(1.-f1.b)*(1.-m.g),0.,1.); float Tf=mix(560.,1690.,pow(fs,1.1))+(f2.b-.5)*260.; float Tr=mix(430.,Tf,smoothstep(.10,.34,fs)); Tr=mix(Tr,max(Tl,Tr),smoothstep(.10,.42,melt));
    glow=incand(1420.)*(sq(textureLod(uRem,d,4.6).g)*2.2+textureLod(uRem,d,4.).b*.9+textureLod(uRem,d,6.2).b*1.5)*(1.-smoothstep(.3,.7,melt)*.6);   // lava light on the rock around it
    T=mix(T,Tr,smoothstep(.0,.8,z)); }
  T+=uMan.w*1000.; vec3 L=incand(T); vec3 nn=normalize(n+uImp*g*.75); if(dot(nn,rd)>0.) nn=normalize(nn-rd*dot(nn,rd)*1.05);
  vec3 col=L+alb*glow*cav+alb/PI*cav*uSunCol*max(dot(nn,uSunDir),0.)*sunMap4(vRel+uEye+n*uShTexel*2.+uSunDir*uShTexel*2.,ign(gl_FragCoord.xy));
  o=vec4(min(max(col,vec3(0)),vec3(6e4)),1.); }`;
/* ═════════════════════════ ray-marched media ═════════════════════════ */
Film.glsl.dsVol = `
#include <ds>
uniform sampler2D uPre; uniform vec2 uVolRes; uniform float uDither,uHasPre;
in vec2 vUv; layout(location=0) out vec4 o;
// distance along the ray to the first solid thing; full-res depth texel that belongs to this low-res pixel
float solidT(vec3 rd){ if(uHasPre<.5){ vec2 h=raySphere(uEye,rd,1.); return h.x>0.&&h.x<h.y?h.x:1e9; } float d=texelFetch(uPre,ivec2(gl_FragCoord.xy/uVolRes*uRes),0).r; return d>=1.?1e9:dsDist(d)/max(dot(rd,uCamFwd),.05); }
float dith(){ return fract(ign(gl_FragCoord.xy)+uDither); }
// is the sun hidden behind the (still round) planet at p?
float sunVis(vec3 p){ float b=dot(p,uSunDir); if(b>0.) return 1.; float r=length(p-uSunDir*b); return smoothstep(.985,1.015,r); }
`;
/* before the detonation: steam and ash along the rifts, the wall of the shock front, ejecta crown, vapour column, glow in the opening gaps */
const VOLA_FS = `#include <dsVol>
#include <dsShadow>
uniform float uGap; uniform vec4 uFlash; uniform vec3 uFlashCol; uniform samplerCube uPlSurf; uniform vec2 uPlSpin;
const float GRAV=.0075;
float sea(vec3 q){ q=vec3(uPlSpin.x*q.x-uPlSpin.y*q.z,q.y,uPlSpin.y*q.x+uPlSpin.x*q.z); return smoothstep(.52,.47,textureLod(uPlSurf,q,2.).a); }
// ejecta crown in velocity space (noise lives there, so every ray stretches with the flow). returns density 0..1; ry = strength of the ray here
float crown(vec3 x,float lod,out float ry,out float s){ vec3 y=x+vec3(0,0,.5*GRAV*uAge*uAge),v=y/max(uAge+.12,.12); s=length(v); float ca=v.z/max(s,1e-5); vec2 az=v.xy/max(length(v.xy),1e-5); float al=acos(clamp(ca,-1.,1.));
  vec4 r1=nz(vec3(az*.42,s*1.4+.3),1.),r2=nz(vec3(az*1.5,s*3.+al*.35),0.),r3=nz(vec3(az*5.3,s*8.+al*1.6),max(lod-1.,0.)),bl=nz(v*21.+.4,max(lod+1.,0.)),b2=nz(v*71.,max(lod+2.6,0.));
  float r4=nz(vec3(az*17.,s*24.+al*4.),max(lod-.2,0.)).b; ry=r1.b*.28+r2.b*.26+r3.b*.25+r4*.21; ry=.5+(ry-.5)*1.95; float a0=.78+(r1.g-.55)*.8+(r2.g-.5)*.2,wid=.060+.10*r2.a; float cur=exp(-sq((al-a0)/wid))+.17*exp(-sq((al-.35)/.40)); float rs=.5+(ry-.5)*.62; float sm=.094*(.36+2.1*max(rs-.26,0.)); float body=smoothstep(sm,sm*.45,s*(1.+.5*(bl.b-.5)));
  return clamp((cur*body*1.5-(1.-ry*.85-bl.g*.34-b2.g*.36)*.86)*1.9,0.,1.); }
void main(){
  vec3 rd=rayDir(vUv),ro=uEye; float tm=uAge,ts=solidT(rd); vec3 I0=uImp[2]; vec3 sunC=uSunDir*uImp;
  float Re=min(.03+.115*tm,.62)+.05; float Ra=1.052+.24*uGap; vec2 a=raySphere(ro,rd,Ra),b=raySphere(ro-I0,rd,Re); bool ha=a.x<a.y&&a.y>0.,hb=b.x<b.y&&b.y>0.; vec3 L=vec3(0); float Tr=1.; float fpx=2.*uTanHalf.y/uVolRes.y,tc=-dot(ro,rd);
  float t0=max(min(ha?a.x:1e9,hb?b.x:1e9),0.),t1=min(ts,max(ha?a.y:-1e9,hb?b.y:-1e9)); vec3 glowC=incand(1650.); float rc=dsCrater(tm),front=dsFront(tm);
  if((ha||hb)&&t1>t0){
  float n=float(VSTEPS),u0=dith(); bool gnd=ts<1e8; float pw=1.6,x0=t0-tc,x1=t1-tc; if(!gnd&&(x0>=0.||x1<=0.)) gnd=true;       // samples crowd towards the ground, or towards the tangent point of rays that miss it
  float tp=t0;
  for(int i=0;i<VSTEPS;i++){
    float s1=(float(i)+1.)/n,sm=(float(i)+u0)/n,t,tb; if(gnd){ t=t1-(t1-t0)*pow(max(1.-sm,0.),pw); tb=t1-(t1-t0)*pow(max(1.-s1,0.),pw); } else { float e=sm*2.-1.; t=tc+(e<0.?-x0:x1)*sign(e)*pow(abs(e),pw); e=s1*2.-1.; tb=tc+(e<0.?-x0:x1)*sign(e)*pow(abs(e),pw); }
    float dx=max(tb-tp,0.); tp=tb; vec3 p=ro+rd*t; float r=length(p),h=r-1.; vec3 dir=p/r,c=dir*uImp; float lod=log2(max(max(fpx*t,dx*.55)*128.,1e-4)); // noise is pre-filtered to the pixel and to the step length
    float dens=0.; vec3 S=vec3(0),E=vec3(0); float vis=sunVis(p),mu=dot(dir,uSunDir); vec3 Esun=uSunCol*vis*smoothstep(-.06,.12,mu); vec3 x=(p-I0)*uImp; float R=length(x);
    if(h<.052&&h>-.12){ float hp=max(h,0.); vec4 k=textureLod(uCrack,c,1.); float a0=tm-dsWhen(k.g),d0=k.r*.05; vec4 n2=nz(c*31.-vec3(0,0,tm*.006)+hp*4.,max(lod+4.9,0.)); 
      if(a0>0.&&k.r<.97){ // rifts: clustered plumes, white steam over water, brown ash over land
        vec4 n1=nz(c*3.7+.2,0.),n3=nz(c.yzx*93.+tm*.012+hp*20.,max(lod+6.5,0.)); float act=smoothstep(.42,.64,n1.b*.62+n1.g*.38+.05*sin(tm*.3+n1.r*9.)); float hm=(.0022+.0115*act)*(1.-exp(-a0/3.5)),wd=.0022+.0070*(1.-exp(-a0/4.))*(.35+act)+hp*.55;
        float e=exp(-sq(d0/wd))*exp(-hp/max(hm,1e-4))*(.04+1.25*act); e=max(e*1.45-(1.-.45*n2.r-.45*n2.g-.80*(n3.g-.45)-.65*(n3.b-.5))*.76,0.); if(e>0.){ float se=sea(dir); vec3 al=mix(vec3(.27,.235,.21),vec3(.86,.88,.91),se*exp(-max(a0-6.,0.)*.10)); float ds=e*mix(70.,95.,se)*(1.-uGap*.7);
        float lit=clamp(.30+hp*22.-e*.55+1.3*(n2.b-.45),.08,1.); dens+=ds; S+=ds*al*(Esun*lit*.30+vec3(.35,.45,.62)*.14*max(mu,0.)); E+=ds*al*glowC*(exp(-hp/.0016)*exp(-d0/.0035)*.45+.05*exp(-hp/.010)*act*n2.b); } }
      // the shock front as a wall: air squeezed until it turns white, dust right behind it
      float th=atan(length(c.xy),c.z),dl=th-front+(n2.b-.5)*.016+(nz(c*2.3+.1,0.).b-.5)*.07*min(tm,1.); if(abs(dl)<.09){ vec4 n5=nz(c*83.+hp*30.,max(lod+6.4,0.)); float w=(exp(-sq((dl+.006)/.0060))+.34*exp(-sq((dl+.030)/.024)))*exp(-hp/(.0026+.0065*exp(-th*1.2)*(.3+1.4*n2.a)))*exp(-th*.75)*smoothstep(.03,.3,tm); w=max(w*1.25-(1.-n2.g*.55-n5.g*.55-.5*(n5.b-.5))*.62,0.); if(w>0.){ float ds=w*150.; dens+=ds; vec3 fL=uFlashCol*uFlash.x/(R*R+.02)*.0085; S+=ds*vec3(.86,.89,.93)*(Esun*.27*clamp(.35+hp*60.+(n2.b-.4),0.1,1.)+fL+vec3(.35,.45,.62)*.16*max(mu,0.)); E+=ds*incand(1900.)*exp(-th*9.)*.5; } }
    }
    // the crust is opening: glowing gas in the gaps, smoke drawn up out of them, and the air itself streaming off into space
    if(uGap>0.&&h>-.12&&r<Ra){ float hp=max(h,0.); vec4 k=textureLod(uCrack,c,2.); float d0=k.r*.05; vec4 n1=nz(c*4.3+vec3(0,0,r*.9-tm*.022),max(lod+2.1,0.)),n2=nz(c.yzx*14.+vec3(r*5.-tm*.10),max(lod+3.8,0.)),n3=nz(c.zxy*41.+vec3(r*15.-tm*.28),max(lod+5.3,0.));
      float g=exp(-sq(d0/(.004+.010*uGap+hp*.30)))*step(k.r,.97)*exp(-hp/(.010+.075*uGap)); float sm=clamp(g*1.5-(1.08-n1.g*.45-n2.r*.55-n2.g*.35-n3.g*.35)*1.05,0.,1.)*uGap; float dg=sm*30.*smoothstep(-.022,.012,h);
      float thin=exp(-hp/(.012+.05*uGap))*uGap*(.10+1.6*sq(max(n1.b*.6+n2.b*.4-.30,0.)*2.))*smoothstep(Ra,Ra-.10,r)*2.6; vec3 al=vec3(.23,.20,.18),air=vec3(.62,.72,.95);
      dens+=dg+thin; S+=(dg*al+thin*air*.9)*Esun*sunMap(p+uSunDir*.004)*.26*(.5+.8*n3.g); E+=dg*al*glowC*(1.3*exp(-hp/.012)+.10*exp(-hp/.06))+thin*glowC*(.005+.085*exp(-d0/.018)*n2.b)*exp(-hp/.028); float gl=exp(-sq(d0/(.004+.008*uGap)))*step(k.r,.97)*exp(-hp/.012)*uGap; dens+=gl*2.; E+=gl*incand(1500.)*(.6+14.*n2.b*n2.b*n1.b)*.55; }
    if(R<Re&&h>-.002){ float ry,s; float de=crown(x,lod+log2(1./max(tm+.12,.12))+0.,ry,s);
      // vapour column along the beam, billowing
      float zz=max(x.z,0.),rr=length(x.xy); vec4 b1=nz(vec3(x.xy*5.,x.z*4.-tm*.16),0.),b2=nz(vec3(dot(x,vec3(.64,.60,-.48)),dot(x,vec3(-.77,.50,-.40)),dot(x,vec3(0.,.62,.78)))*16.+vec3(.3,.3,.3-tm*.5),max(lod+4.,0.)),b3=nz(vec3(dot(x,vec3(.48,-.60,.64)),dot(x,vec3(.80,0.,-.60)),dot(x,vec3(.36,.80,.48)))*51.+vec3(0.,0.,-tm*1.6),max(lod+5.7,0.)); float cw=rc*.62+zz*.26; float col=exp(-sq(rr/cw*(1.45-1.5*(b1.b-.4))))*smoothstep(.40*(1.-exp(-tm*.33))*(1.+.8*(b1.g-.5)),.0,zz); float dc=clamp(col*1.5-(1.-b2.r*.5-b2.g*.42-b3.g*.25)*.80,0.,1.)*(1.-.75*smoothstep(8.,14.,tm))*smoothstep(.1,.8,tm);
      // first second: expanding ball of vapour
      float fr=.155*(1.-exp(-tm/.42)),rf=R*(1.+.42*(b1.b-.5)+.62*(b2.b-.5)+.50*(b3.b-.5)); float fb=smoothstep(fr,fr*.80,rf)*exp(-tm/.62)*90.*step(.001,tm);
      float edge=smoothstep(Re,Re*.78,R)*(1.-smoothstep(10.,20.,tm)); float kd=de*(150./(1.+tm*.9))*mix(1.,.42,smoothstep(4.4,8.,tm))*smoothstep(.15,.8,tm)*edge,kc=dc*110.*edge; float dd=kd+kc; if(dd+fb>.001){ float q=R/(.045+.024*tm); float hot=exp(-q*q*.8)*exp(-tm*.03); float Tc=mix(850.,3100.*exp(-tm*.03),clamp(exp(-zz/(.07+.012*tm))*(.55+1.1*(b2.b-.25)),0.,1.)),Te=mix(600.,2400.*exp(-tm*.05),clamp(exp(-R/(.026+.0075*tm))*(.35+1.6*(ry-.2)),0.,1.));
        vec3 alb=mix(vec3(.13,.108,.092),vec3(.31,.265,.23),b1.g); float r2_,s2_; float occ=crown(x+sunC*(.020+.010*tm),lod+2.,r2_,s2_)+.6*crown(x+sunC*(.050+.020*tm),lod+3.,r2_,s2_); float sh=exp(-occ*4.2-de*.5); vec3 inc=glowC*(rc*rc*26.)/(R*R+rc*rc*2.)*(1.2*exp(-tm*.05))*exp(-de*.9-R*7.);
        dens+=dd+fb*.6; S+=dd*alb*(Esun*.34*sh+inc+vec3(.35,.45,.62)*.05)+dd*alb*uFlashCol*uFlash.x*.07/(R*R+.006); E+=kc*incand(Tc)*.8+kd*incand(Te)*.8+fb*incand(mix(1500.+900.*b3.b,8200.,exp(-tm*1.25)*pow(smoothstep(1.06,.10,rf/max(fr,1e-3)+.6*(b3.b-.5)),1.35)))*.14; } }
    if(dens>1e-4){ float ex=exp(-dens*dx); L+=Tr*(S+E)/dens*(1.-ex); Tr*=ex; if(Tr<.01) break; } }
  }
  /* blast dome: a thin shell, bright near the ground where there is air to compress, gone after two seconds */
  { float Rd=2.*sin(min(front,2.6)*.5)*.97; vec3 oc=ro-I0; float bb=dot(oc,rd),cc=dot(oc,oc)-Rd*Rd,hh=bb*bb-cc; if(hh>0.&&tm<2.6&&tm>0.){ float hq=sqrt(hh); for(int k=0;k<2;k++){ float t=k==0?-bb-hq:-bb+hq; if(t<0.||t>ts) continue; vec3 p=ro+rd*t; float hgt=length(p)-1.; if(hgt<0.) continue; vec3 N=(p-I0)/Rd; float m=abs(dot(N,rd)); float nn=nz(N*1.3+.2,0.).b; float w=sq(min(.07/max(m,.07),1.)); L+=Tr*mix(vec3(.7,.85,1.2),vec3(1.2,.85,.6),smoothstep(.2,1.6,tm))*w*(.1+1.7*nn)*2.2*exp(-tm*1.5)*smoothstep(0.,.1,tm)*exp(-hgt/(.010+.05*exp(-tm*2.))); } } }
  o=min(max(vec4(L,1.-Tr),vec4(0.)),vec4(6e4)); }`;

/* composite: pick, among the four low-res neighbours, those at the same depth as this pixel */
const COMP_FS = `
#include <ds>
in vec2 vUv; out vec4 o; uniform sampler2D uVol,uPre; uniform vec2 uVolRes; uniform float uHasPre,uGain;
float dz(ivec2 c){ if(uHasPre<.5){ vec3 rd=rayDir((vec2(c)+.5)/uRes); vec2 h=raySphere(uEye,rd,1.); return h.x>0.&&h.x<h.y?h.x:30.; } float d=texelFetch(uPre,clamp(c,ivec2(0),ivec2(uRes)-1),0).r; return d>=1.?30.:dsDist(d); }
void main(){ vec2 p=vUv*uVolRes; ivec2 i=ivec2(floor(p)); ivec2 g=ivec2(gl_FragCoord.xy); float z=max(dz(g),max(max(dz(g+ivec2(1,0)),dz(g-ivec2(1,0))),max(dz(g+ivec2(0,1)),dz(g-ivec2(0,1))))); vec4 s=vec4(0); float W=0.;   // the farther side wins on antialiased edges; tent over 3×3 (smooths the dither), restricted to neighbours at the same depth
  for(int k=0;k<9;k++){ ivec2 c=clamp(i+ivec2(k%3,k/3)-1,ivec2(0),ivec2(uVolRes)-1); vec2 d=abs(vec2(c)+.5-p); vec2 w2=max(1.5-d,0.); float zc=dz(ivec2((vec2(c)+.5)/uVolRes*uRes)); float w=w2.x*w2.y*exp(-min(abs(zc-z)*24.,18.))+1e-6; s+=texelFetch(uVol,c,0)*w; W+=w; }
  s/=W; o=vec4(s.rgb*uGain,s.a); }`;
/* after the detonation: photosphere → filamentary hot gas with dark dust in front of it → thin brown-grey dust in sunlight */
const VOLC_FS = `#include <dsVol>
uniform vec4 uGas;      // outer radius, optical-depth scale, core temperature (K), dust scale
uniform vec4 uCore;     // photosphere radius, radiance of the halo, shock radius, shock power
uniform float uShaft,uRem,uSunK,uSteps; uniform vec3 uHotL; 
#include <dsShadow>
// structure of the ejecta in co-moving coordinates. x: gas, y: dust, z: ridge (0..1, bright filament centres)
vec3 field(vec3 u,float s,vec3 d,float lod,bool fine){
  vec4 w=nz(u*.55+.13,0.); vec3 wv=(w.gba-vec3(.56,.5,.5)); vec4 a=nz(d*.55+.21,0.),b=nz(d*1.75+wv*.35+u*.25,0.);
  float edge=.50+.75*(a.b-.30)+.34*(b.b-.5)+.10*(b.g-.55); float x=s/max(edge,.2); if(x>1.12) return vec3(0.);                                              // ragged outer boundary: long fingers, deep bays
  vec3 q=u*1.35+d*.85+wv*.55; vec4 f1=nz(q,0.),f2=nz(q.zxy*2.7+wv*.6,max(lod+2.,0.)); float r1=1.-abs(f1.b-.5)*3.2,r2=1.-abs(f2.b-.5)*2.9; r1=max(r1,0.); r2=max(r2,0.); float ridge=r1*r1*.62+r2*r2*r1*.75;
  float f3g=.5; if(fine){ vec4 f3=nz(q.yzx*7.9+wv,max(lod+3.6,0.)); float r3=max(1.-abs(f3.b-.5)*2.6,0.); ridge*=.72+.55*r3*r3; vec4 f4=nz(q.zxy*23.+wv*2.,max(lod+5.2,0.)); f3g=f3.g*.38+f3.b*.27+f4.g*.35; }
  float body=smoothstep(1.12,.72,x); float shell=smoothstep(.25,.85,x)*body; float eq=1.+.55*exp(-sq(dot(d,normalize(vec3(.25,.9,.2)))/.24));
  float gas=body*(.10+1.25*ridge*(.35+.65*shell))*eq; float late=uRem; float du=body*smoothstep(.38+.155*late,.70+.06*late,f2.r*.45+f1.g*.45+.22*x*(1.-.6*late)+.12*ridge+(f3g-.5)*(.34+.30*late))*(.25+shell*(1.-.45*late))*eq*mix(1.,1.7*smoothstep(.36,.62,w.b*.5+b.b*.5+.10*(f1.g-.55)),late)*(1.+2.2*late*ridge); return vec3(gas,du,ridge); }
// just the dust, coarse: how much of it stands between p and the sun
float dustLo(vec3 u,float s,vec3 d){ float x=s/(.50+.75*(nz(d*.55+.21,0.).b-.30)+.06); if(x>1.12) return 0.; vec3 q=u*1.35+d*.85; vec4 f1=nz(q,1.),f2=nz(q.zxy*2.7,2.); float body=smoothstep(1.12,.72,x); return body*smoothstep(.38+.155*uRem,.70+.06*uRem,f2.r*.45+f1.g*.45+.22*x*(1.-.6*uRem)+.04)*(.25+smoothstep(.25,.85,x)*body*(1.-.45*uRem))*(1.+.5*uRem); }
uniform vec4 uDisc; // density, scale height, brightness, –
// back to where this matter was before it started circling: the pattern winds up by itself. u in the disc plane, returns the direction; w: the radius, warped differently at every azimuth so that nothing closes into a ring
vec3 discBack(vec3 u,float r,out float w){ float a=-uOrb.y/(r*sqrt(r)),c=cos(a),s=sin(a); vec3 v=(u*c+cross(ON,u)*s)/r; vec4 n=nz(vec3(v.x,v.z,r)*.83+.4,0.); w=r+.55*(n.b-.5)+.20*(nz(vec3(v.x*2.3,v.z*2.3,r*2.1)+.17,0.).b-.5); return v+.22*(vec3(n.g,0.,n.a)-.5); }
// fine structure of the disc (mean ≈ 1). The disc is thin, so this is read once per pixel where the ray crosses the mid-plane, as sharp as the pixel allows: short filaments and gaps, drawn out along the orbit about 3 : 1. fp: pixel size in radii
float discFine(vec3 q,float fp){ vec3 u=q-ON*dot(q,ON); float r=length(u); if(r<uOrb.z*.9||r>4.4) return 1.; float w; vec3 v=discBack(u,r,w); float l=log2(max(fp*128.,1e-3)); vec4 a=nz(vec3(v.x*1.5,v.z*1.5,w*3.9)+.23,max(l+2.2,0.)); vec3 g=a.gba-.5; vec4 b=nz(vec3(v.x*4.3,v.z*4.3,w*10.5)+g*.40,max(l+3.6,0.)),c=nz(vec3(v.x*11.,v.z*11.,w*25.)+g*.65,max(l+4.8,0.));
  float r1=max(1.-abs(a.b-.5)*3.2,0.),r2=max(1.-abs(b.b-.5)*3.,0.),e=smoothstep(.34,.66,b.r*.45+c.b*.55); r2*=r2; return .26+.80*r1*r1*(.40+.50*r2+.55*e)+.50*(.35*r2+.65*e)*(.55+.9*c.g); }   // ridges only in the two coarse octaves: ridged fine noise curls like marble
// dust of the young debris disc. q canonical position; returns extinction, a: how much of it is still hot
vec2 discDust(vec3 q,float lod){ float z=dot(q,ON); vec3 u=q-ON*z; float r=length(u); if(r<uOrb.z*1.02||r>4.4) return vec2(0.); float rw; vec3 v=discBack(u,r,rw);
  vec4 n1=nz(vec3(v.x,v.z,r*.50)*.50+v.y*.31+.2,0.),n2=nz(vec3(v.x*.75,v.z*.75,rw*1.35)+.5,max(lod+1.4,0.)),n3=nz(vec3(v.x*1.6,v.z*1.6,rw*4.3+n1.g*.9),max(lod+3.1,0.)),n4=nz(q*5.3+vec3(0.,r,0.),max(lod+2.4,0.));
  float H=uDisc.y*(.40+.60*r)*(.6+.9*n1.g); float zz=(z+(n1.b-.5)*uDisc.y*1.2)/H; float band=.10+1.25*sq(smoothstep(.33,.70,n2.b*.60+n3.b*.40)); band*=.25+1.5*smoothstep(.36,.62,n1.b*.55+n2.g*.4);
  float rad=smoothstep(uOrb.z*1.10,uOrb.z*1.5,r)*(1.-smoothstep(1.35,3.1,r+.6*(n1.a-.5)))*(1.-.85*smoothstep(.09,.03,abs(r-1.62-.1*(n1.b-.5))))*(1.-.7*smoothstep(.05,.015,abs(r-1.22-.06*(n1.a-.5)))); float d=rad*band*exp(-zz*zz)*(.55+.9*n4.g); return vec2(max(d,0.)*uDisc.x,smoothstep(1.5,.62,r+.5*(n3.b-.5))); }
void main(){ vec3 rd=rayDir(vUv),ro=uEye; float ts=solidT(rd); vec3 L=vec3(0); float Tr=1.; float Rg=uGas.x;
  if(uDisc.x>.001){ vec3 o1=ro*uImp,d1=rd*uImp; float oz=dot(o1,ON),dz=dot(d1,ON),hm=uDisc.y*5.5; dz=abs(dz)<1e-3?1e-3:dz; float ta=(-hm-oz)/dz,tb=(hm-oz)/dz; vec2 sph=raySphere(o1,d1,4.4); float a=max(max(min(ta,tb),sph.x),.05),b=min(min(max(ta,tb),sph.y),ts);
    if(b>a){ float n=float(VSTEPS)*.50,dt=(b-a)/n,u0=dith(); float mu=dot(rd,uSunDir); float ph=.55+.35*mu*mu+.9*pow(max(mu,0.),6.); float fp=2.*uTanHalf.y/uVolRes.y; float tm=-oz/dz,fine=tm>0.?discFine(o1+d1*tm,fp*tm*1.4):1.; for(int i=0;i<VSTEPS;i++){ if(float(i)>=n) break; float t=a+(float(i)+u0)*dt; vec3 q=o1+d1*t; vec2 k=discDust(q,log2(max(max(fp*t,dt*.25)*128.,1e-3))); k.x*=fine; if(k.x<1e-4) continue; vec3 p=ro+rd*t; float r2=dot(p,p);
      vec3 J=k.x*(mix(vec3(.60,.565,.53),vec3(.62,.52,.42),k.y)*uSunCol*remShade(p)*ph*.13*uDisc.z+uHotL*vec3(.62,.46,.34)*.16*exp(-max(sqrt(r2)-uOrb.z,0.)*1.1)/(r2+.05)+incand(1250.)*k.y*k.y*.10*uDisc.w); float ex=exp(-k.x*dt); L+=Tr*J*(1.-ex)/max(k.x,1e-4); Tr*=ex; if(Tr<.02) break; } }
    { float bb=-dot(ro,rd),r0=length(ro+rd*max(bb,0.)); vec3 pc=ro+rd*max(min(bb,ts),0.); float hz=exp(-max(r0-uOrb.z*.93,0.)*7.5)*smoothstep(uOrb.z*.55,uOrb.z*1.02,r0)*min(uDisc.x*.3,1.); L+=Tr*hz*(uHotL*.030*(.5+1.*nz(pc*1.7+uDet*.004,0.).b)+uSunCol*vec3(.55,.52,.50)*.016*remShade(pc*1.02+uSunDir*.3)); Tr*=1.-.16*hz; } }
  // the marched sphere must hold the gas, the ragged photosphere (its noise reaches out to about 1.9 × its mean radius) and the shafts of light, whose reach shrinks while they fade: no radius may ever jump
  float shR=.25+2.6*uDet*smoothstep(0.,.10,uShaft); vec2 h=raySphere(ro,rd,max(max(Rg,uCore.x*1.9),uShaft>.001?1.+shR:1.02)); float t0=max(h.x,.02),t1=min(h.y,ts); float tc=-dot(ro,rd),b2=dot(ro,ro)-tc*tc; float fpx=2.*uTanHalf.y/uVolRes.y;
  if(h.x<h.y&&t1>t0){ float n=uSteps,dt=(t1-t0)/n,u0=dith();
    for(int i=0;i<VSTEPS;i++){ if(float(i)>=n) break; float t=t0+(float(i)+u0)*dt; vec3 p=ro+rd*t; float r=length(p); vec3 d=p*uImp/r,u=p*uImp/Rg; float s=r/Rg; float lod=log2(max(fpx*t/Rg*128.,1e-3));
      vec3 f=field(u,s,d,lod,true); float ph=uCore.x<.01?0.:1.-smoothstep(uCore.x*.72,uCore.x*1.05,r*(1.+.25*(f.z-.4)+.55*(nz(u*Rg*.95+d*.6+.3,0.).b-.5)+.34*(nz(u*Rg*3.4+.1,0.).b-.5)+.20*(nz(u*Rg*10.3,1.).b-.5)));                                          // still opaque fireball
      float kg=f.x*uGas.y*(1.-uRem*.8*smoothstep(.55,.2,s)),kd=f.y*uGas.w*(1.-uRem*.85*smoothstep(.46,.16,s))*(1.-uRem*.62*exp(-b2*1.6)); float T=uGas.z*(1.19-.70*smoothstep(.0,.95,s)+.30*(f.z-.4))+uRem*280.*smoothstep(.45,.12,s); vec3 em=incand(T);
      vec3 inc=uHotL/(r*r+.12)*exp(-kd*.10-s*1.1); float vis=1.; { float b=dot(p,uSunDir); if(b<0.) vis=smoothstep(.36,.50,length(p-uSunDir*b)); } vis*=sunMap(p); float k2=0.; if(kd*dt>.0015){ vec3 us=(p+uSunDir*.10*Rg)*uImp/Rg; float ls=length(us); k2=dustLo(us,ls,us/max(ls,1e-4)); } { float tau=(k2*1.1+f.y*.45)*uGas.w*.24*Rg; vis*=.72*exp(-tau)+.28*exp(-tau*.22); }
      vec3 alb=mix(vec3(.33,.245,.180),vec3(.50,.415,.340),f.z); float mu=dot(rd,uSunDir); float phs=.62+.55*mu*mu+.25*mu;
      vec3 J=kg*em+kd*alb*(uSunCol*vis*uSunK*phs+inc*(.30+.35*uRem)); float k=kg*.42+kd+ph*40.; J+=ph*40.*incand(uGas.z*1.45);
      // light escaping through the gaps before everything is blown apart
      if(uShaft>.001&&r>.93){ vec4 c=textureLod(uCrack,d,2.); float g=exp(-sq(c.r*.05/(.0045+.010*uDet)))*step(c.r,.97)*smoothstep(.30,.75,nz(d*5.3,0.).b*.6+nz(d*17.,1.).b*.4); J+=g*uShaft*incand(3300.)*.62*exp(-(r-1.)/(.05+.42*uDet))*(1.+.5*uDet)*smoothstep(.98,1.09,r)*(1.-smoothstep(.6,1.,(r-1.)/shR)); }
      float ex=exp(-k*dt); L+=Tr*J*(k*dt>1e-3?(1.-ex)/max(k,1e-5):dt); Tr*=ex; if(Tr<.008) break; } }
  // light scattered by the thin gas all around
  float bb=max(b2,.02); vec3 axn=normalize(ro),pn=normalize(ro+rd*tc); pn-=axn*dot(pn,axn); pn=normalize(pn+1e-5)*uImp; if(tc>0.&&uCore.y>.001){ float ry=nz(pn*.7+.2,0.).b*.30+nz(pn*2.3+sqrt(bb)*.05,0.).b*.30+nz(pn*6.7+.4+sqrt(bb)*.09,0.).b*.22+nz(pn*19.+sqrt(bb)*.13,1.).b*.18; ry=smoothstep(.36,.66,ry); L+=Tr*uCore.y*mix(vec3(1.,.72,.44),vec3(1.,.93,.80),ry)/(bb*(1.+.25*bb)+.35)*mix(1.,.22+1.45*ry*ry,smoothstep(.6,2.2,bb))*(ts<1e8?.35:1.); }
  // blast wave: a very thin shell, visible where the line of sight grazes it
  { float n0=nz(pn*.5+.6,3.).b,n1=nz(pn*2.1,2.).b; float Rs=uCore.z*(1.+.08*(n0-.5)); float hh=Rs*Rs-b2; if(uCore.w>.001){ float th=.0060*Rs; float x1=sqrt(max(hh,0.)),x0=sqrt(max(hh-th*(2.*Rs-th),0.)); float path=(x1-x0); float ntex=.03+1.9*smoothstep(.40,.68,nz(pn*1.3,1.).b*.6+n1*.4); float cam=length(ro)<Rs?.0:2.; path=path*path*6.5/Rs; if(ts<1e8) cam*=.5; if(hh>0.) L+=Tr*vec3(.72,.86,1.10)*path*uCore.w*ntex*cam*(tc>0.||cam<1.5?1.:0.); } }
  o=min(max(vec4(L,1.-Tr),vec4(0.)),vec4(6e4)); }`;

/* ═════════════════════════ rocks: shapes, planet-scale debris, streaks ═════════════════════════ */
// a rock = unit sphere cut by random planes (flat broken faces, sharp edges) plus a little roughness
function rockShape(seed, level, rough = .05, chips = 0) {
  const r = rng(seed * 131 + 7), pl = []; for (let i = 0; i < (chips ? 9 : 13); i++) pl.push([...Film.randDir(r), chips ? .36 + .40 * r() : .42 + .50 * r()]); for (let i = 0; i < chips; i++) { const u = Film.randDir(r); let h = 1; for (const q of pl) { const c = V.dot(u, q); if (c > .05) h = Math.min(h, q[3] / c); } pl.push([...u, h * (.90 + .085 * r())]); } /* chips: small cuts that mostly take off corners and edges */ const sc = [.7 + .6 * r(), .6 + .5 * r(), .8 + .5 * r()]; const ph = [r() * 9, r() * 9, r() * 9];
  const g = (1 + Math.sqrt(5)) / 2; let v = [[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]].map(V.norm), t = [0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1];
  for (let l = 0; l < level; l++) { const E = new Map(), o = []; const mid = (a, b) => { const k = a < b ? a * 65536 + b : b * 65536 + a; let m = E.get(k); if (m === undefined) { m = v.length; v.push(V.norm(V.add(v[a], v[b]))); E.set(k, m); } return m; }; for (let i = 0; i < t.length; i += 3) { const [a, b, c] = [t[i], t[i + 1], t[i + 2]], x = mid(a, b), y = mid(b, c), z = mid(c, a); o.push(a, x, z, b, y, x, c, z, y, x, y, z); } t = o; }
  const sn = (p, f, k) => Math.sin(p[0] * f + ph[0] * k + 1.3 * Math.sin(p[1] * f * .8 + ph[1])) * Math.sin(p[1] * f * 1.1 + ph[1] * k + Math.sin(p[2] * f * .7)) * Math.sin(p[2] * f * .9 + ph[2] * k + Math.sin(p[0] * f * .9));
  const P = v.map(d => { let h = 1; for (const q of pl) { const c = d[0] * q[0] + d[1] * q[1] + d[2] * q[2]; if (c > .05) h = Math.min(h, q[3] / c); } h *= 1 + rough * (1.4 * sn(d, 5, 1) + .8 * sn(d, 11, 2) + .5 * sn(d, 23, 3)); return [d[0] * h * sc[0], d[1] * h * sc[1], d[2] * h * sc[2]]; });
  const N = P.map(() => [0, 0, 0]); for (let i = 0; i < t.length; i += 3) { const a = P[t[i]], b = P[t[i + 1]], c = P[t[i + 2]], n = V.cross(V.sub(b, a), V.sub(c, a)); for (let k = 0; k < 3; k++) { const m = N[t[i + k]]; m[0] += n[0]; m[1] += n[1]; m[2] += n[2]; } }
  const out = new Float32Array(P.length * 6); P.forEach((p, i) => { out.set(p, i * 6); out.set(V.norm(N[i]), i * 6 + 3); }); return { v: out, i: new Uint32Array(t) }; }
// one instance buffer per size class, drawn with several shapes: aDir (birth place, canonical) + size; aVel (direction·speed) + seed; aAxis + spin
const DEBRIS_VS = `#include <ds>
layout(location=0) in vec3 aP; layout(location=1) in vec3 aN; layout(location=2) in vec4 iA; layout(location=3) in vec4 iB; layout(location=4) in vec4 iC;
flat out vec4 vQ,vP,vS; out vec3 vRest,vRel,vN; out float vV; uniform float uPre0; // uPre0: time code before the blast
void main(){ vec3 d=normalize(iA.xyz); float sz=length(iA.xyz)-1.,th=acos(clamp(d.z,-1.,1.)); vec3 pos; float s=max(uDet-iC.w,0.),k=0.,seed=iB.w;
  float t0=9.6+2.9*th+3.*fract(seed*7.13),u=max(uPre0-t0,0.); float lift=(.05+.16*fract(seed*3.7))*(1.-exp(-pow(u/7.,1.5)))*exp(-th*.4); pos=d*(.972+lift*1.15); k=smoothstep(0.,1.5,u);
  if(uDet>=0.){ float e=1.-exp(-s/7.5); pos+=iB.xyz*(7.5*e+.035*s)*smoothstep(-.1,.8,s); float gr=fract(seed*31.7); gr*=gr; k=mix(1.,.30+.85*gr*gr*gr,smoothstep(8.,12.5,uDet)); pos=dsOrbit(pos,fract(seed*17.3)); }
  float a=iC.y*(uDet>0.?6.*(1.-exp(-s/6.))+.22*s:0.)+iC.y*u*.3+seed*40.; float z=iC.x*2.-1.,q=sqrt(max(1.-z*z,0.)); vec3 ax=vec3(cos(iC.z*6.283)*q,sin(iC.z*6.283)*q,z); vec4 Qr=vec4(ax*sin(a*.5),cos(a*.5));
  float heat=uDet<0.?1.35+1.32*uOrb.w:.45+1.9*exp(-uDet/(2.2+sz*60.))+.32*exp(-uDet/14.); vQ=Qr; vP=vec4(0,0,0,heat); vS=vec4(seed,sz,0,0); vec3 lp=aP*sz*k; vRest=aP; vN=uImp*qrot(Qr,aN); vV=clamp(dot(normalize(aP),normalize(vec3(seed-.5,fract(seed*5.)-.5,fract(seed*9.)-.5)))*.75+.45,0.,1.);
  vec3 w=uImp*(pos+qrot(Qr,lp)); vRel=w-uEye; float near=length(uImp*pos-uEye); gl_Position=k<=0.||near<sz*2.+.05?vec4(2.,2.,2.,1.):dsClip(vRel); }`;
const DEBRIS_FS = `#include <ds>
#include <dsShadow>
#include <dsRock>
flat in vec4 vQ,vP,vS; in vec3 vRest,vRel,vN; in float vV; out vec4 o; uniform vec3 uGasE,uHotL; uniform float uFade;
void main(){ vec3 rd=normalize(vRel),pc=vRel+uEye; float dist=length(vRel),foot=dist*2.*uTanHalf.y/uRes.y,fr=foot/max(vS.y,1e-5); RockS k=rockS(vRest,vS.x,fr); vec4 a=k.a,b=k.b; vec3 n0=normalize(vN),n=normalize(n0+uImp*qrot(vQ,k.g)*.85); if(dot(n,rd)>0.) n=normalize(n-rd*dot(n,rd)*1.05);
  vec3 alb=k.alb; float h=clamp(vV+(a.g-.55)*.8+(b.b-.5)*.5,0.,1.); float T=mix(420.,vP.w*1000.,smoothstep(.25,.85,h)); T+=(1.-smoothstep(0.,.06,abs(b.b-.5)))*vP.w*180.;
  float b0=dot(pc,uSunDir),vis=sunMap(pc+n*uShTexel*2.+uSunDir*uShTexel*2.); float r2=max(dot(pc,pc),.2); vec3 up=pc/sqrt(r2); vec3 col=alb/PI*(uSunCol*vis*max(dot(n,uSunDir),0.)+uGasE*(.6-.4*dot(n,up))+uHotL*max(-dot(n,up)*.85+.15,0.)/r2+vec3(.010,.012,.016)); o=vec4(min(max(col+incand(T),vec3(0)),vec3(6e4)),1.); }`;

// ballistic streaks: glowing fragments drawn as ribbons along their path (before: fountain at the wound, after: blast)
const STREAK_VS = `#include <ds>
layout(location=0) in vec4 iA; layout(location=1) in vec4 iB; // random 0..1
flat out vec3 vC; out vec2 vK; uniform float uPxW,uPre0;
vec3 fount(float a,vec3 v){ return vec3(0,0,1)*1.0+v*a-vec3(0,0,.5*.0075*a*a); }
void main(){ float seg=float(gl_VertexID/6); int k=gl_VertexID%6; vec2 q=k==0?vec2(0,-1):k==1?vec2(1,-1):k==2?vec2(1,1):k==3?vec2(0,-1):k==4?vec2(1,1):vec2(0,1); float f=(seg+q.x)/3.; // 0 head … 1 tail
  vec3 P,Pn; float I=0.,T=0.,wid; vec3 v;
  if(uDet<0.){ float t0=iA.w*iA.w*7.5,a=uAge-t0; float phi=iA.x*6.2831853+1.1*sin(iA.x*31.)+.5*sin(iA.x*77.); float al=mix(.18,1.12,pow(iA.y,.8)); float sp=(.008+.088*pow(iB.x,2.6))*(1.-.45*iA.w)*(.75+.45*sin(phi*3.+2.)*sin(phi*7.)); v=vec3(cos(phi)*sin(al),sin(phi)*sin(al),cos(al))*sp; float len=min(.10+.28*iB.y,a*.6); float a1=max(a-len*f,0.),a2=max(a1-.03,0.); P=fount(a1,v); Pn=fount(a1+.03,v); P.xy+=.02*vec2(cos(phi),sin(phi))*min(a,1.); Pn.xy+=.02*vec2(cos(phi),sin(phi))*min(a,1.);
    vec3 Ph=fount(max(a,0.),v); bool dead=a<=.02||length(Ph)<1.001; T=mix(2250.,1350.,iB.z)*exp(-a*(.035+.06*iB.w)); wid=.00014+.00042*pow(iB.y,7.); I=dead?0.:smoothstep(.02,.15,a); }
  else { float d0=.45+.7*iA.w*iA.w,s=uDet-d0; float z=iA.x*2.-1.,ph=iA.y*6.2831853,r=sqrt(max(1.-z*z,0.)); vec3 d=vec3(cos(ph)*r,sin(ph)*r,z); vec4 cl=textureLod(uNoise3D,d*.75+.4,0.); float sp=(.10+.30*pow(iB.x,1.6))*(.45+1.3*smoothstep(.35,.65,cl.b)); float e=s<=0.?0.:7.5*(1.-exp(-s/7.5))+.035*s; float len=(.35+1.9*iB.y)*(.35+.65*exp(-s*.2)); float e1=max(e-len*f*min(e,1.),0.); vec3 vv=normalize(d+(iB.zwx-.5)*.22)*sp; P=d*.95+vv*e1; Pn=P+vv*.02; T=mix(2900.,1900.,iB.z)*exp(-max(s,0.)*(.045+.06*iB.w)); wid=.0007+.0027*iB.y*iB.y*iB.y*iB.y; I=s<=0.?0.:smoothstep(0.,.2,s)*(1.-smoothstep(9.,16.,s)); }
  vec3 a3=uImp*P-uEye,b3=uImp*Pn-uEye; vec3 sd=cross(a3,b3-a3); sd/=max(length(sd),1e-9); float dist=length(a3),px=uPxW*dist,w=max(wid*(1.-.75*f),px*.55); I*=min(wid/max(px*.55,1e-6),1.)*smoothstep(.12,.42,dist); vec3 p=a3+sd*w*q.y; vK=vec2(q.y,f); T*=1.-.28*f; vC=incand(T)*I*(uDet<0.?1.1:.9); gl_Position=I<=0.||dist<.1?vec4(2.,2.,2.,1.):dsClip(p); }`;
const STREAK_FS = `flat in vec3 vC; in vec2 vK; out vec4 o; void main(){ float a=max(1.-vK.x*vK.x,0.)*pow(max(1.-vK.y,0.),1.6); o=vec4(vC*a,0.); }`;
/* dust-fine wreckage: hundreds of thousands of points, each a ballistic path; sunlit once it has cooled */
const GRAIN_VS = `#include <ds>
flat out vec4 vC; uniform float uPxW;
float dsCoast(float s){ return s<=0.?0.:7.5*(1.-exp(-s/7.5))+.035*s; }
void main(){ uint i0=uhash(uint(gl_VertexID)*7u+3u),i1=uhash(i0+1u),i2=uhash(i1+1u),i3=uhash(i2+1u),i4=uhash(i3+1u),i5=uhash(i4+1u); vec4 r=vec4(i0,i1,i2,i3)/4294967295.; vec2 r2=vec2(i4,i5)/4294967295.;
  if(uDet<0.){ float t0=r.w*r.w*r.w*5.,a=uAge-t0,ph=r.y*6.2831853; vec2 az=vec2(cos(ph),sin(ph)); float u=pow(r.z,1.5); vec4 r1=textureLod(uNoise3D,vec3(az*.42,.2+u*.10),1.),r2_=textureLod(uNoise3D,vec3(az*1.5,.3*u+.2),0.); float r3=textureLod(uNoise3D,vec3(az*5.3,.8*u),0.).b,r4=textureLod(uNoise3D,vec3(az*17.,1.7*u),0.).b,ry=.5+(r1.b*.28+r2_.b*.26+r3*.25+r4*.21-.5)*1.45;
    float al=.78+(r1.g-.55)*.8+(r2_.g-.5)*.2+(r.x+fract(r.x*91.)-1.)*.17,sp=.094*(.36+2.1*max(.5+(ry-.5)*.8-.26,0.))*(.10+1.05*u)*(1.-.4*r.w); vec3 v=vec3(az*sin(al),cos(al))*sp,P=vec3(0,0,1.)+vec3(az*.015,0.)+v*max(a,0.)-vec3(0,0,.5*.0075*a*a); float R=length(P-vec3(0,0,1.)); vec3 w=uImp*P,rel=w-uEye; float dist=length(rel),sz=.00010+.00055*pow(r2.y,14.),px=sz/(dist*uPxW),ps=max(px*2.,1.35);
    vec3 alb=mix(vec3(.16,.13,.105),vec3(.40,.34,.28),r2.x); float T=mix(2500.,1500.,r2.x)*exp(-max(a,0.)*mix(.10,.42,r2.y)); vec3 c=alb/PI*uSunCol*.5+alb*incand(1750.)*.0030/(R*R+.004)+incand(T)*.9; float cov=min(sq(px*2./ps),1.)*smoothstep(.05,.3,a)*smoothstep(.3,.6,ry+.12)*smoothstep(.35,1.3,uAge)*step(1.0005,length(P))*smoothstep(.05,.14,dist); vC=vec4(c*cov,cov); gl_PointSize=ps+1.; gl_Position=a<=0.||cov<1e-4?vec4(2.,2.,2.,1.):dsClip(rel); return; }
  float z=r.x*2.-1.,ph=r.y*6.2831853,q=sqrt(max(1.-z*z,0.)); vec3 d=vec3(cos(ph)*q,sin(ph)*q,z); vec4 cl=textureLod(uNoise3D,d*.8+.4,0.),c2=textureLod(uNoise3D,d.zxy*2.9,0.); float clump=smoothstep(.36,.66,cl.b*.6+c2.b*.4);
  float s=uDet-.5-.6*r.w,sp=(.012+.30*pow(r.z,1.25))*(.45+1.1*clump); vec3 v=normalize(d+(vec3(r2,fract(r2.x*37.+r2.y))-.5)*.34)*sp; vec3 P=dsOrbit(d*.97+v*dsCoast(s),r2.x); vec3 w=uImp*P; vec3 rel=w-uEye; float dist=length(rel);
  float sz=.00055+.0030*pow(r2.y,9.),px=sz/(dist*uPxW),ps=max(px*2.,1.35); float T=mix(2700.,1700.,r.w)*exp(-max(s,0.)*(.055+.05*r2.x)); vec3 alb=mix(vec3(.16,.14,.125),vec3(.42,.36,.30),r2.x);
  vec3 c=alb/PI*uSunCol*remShade(w)*.62+incand(T)*.8; float cov=min(sq(px*2./ps),1.)*mix(.35,1.,clump)*smoothstep(0.,.5,s)*smoothstep(.25,.7,dist); vC=vec4(c*cov,cov); gl_PointSize=ps+1.; gl_Position=s<=0.||cov<1e-4?vec4(2.,2.,2.,1.):dsClip(rel); }`;
const GRAIN_FS = `flat in vec4 vC; out vec4 o; void main(){ vec2 p=gl_PointCoord*2.-1.; float a=clamp(1.35-dot(p,p)*1.2,0.,1.); if(a<=0.) discard; o=vC*a; }`;
/* ═════════════════════════ choreography: one rigid motion per fragment ═════════════════════════ */
let MESH, moveData, rowsN;
// time runs slower and slower after the blast: matter keeps coasting, the picture settles
const TAU = 7.5, coast = s => s <= 0 ? 0 : TAU * (1 - Math.exp(-s / TAU)) + .035 * s;
// fixed random character of every plate and fragment
function character() {
  const r = rng(404), g = () => (r() + r() + r() - 1.5) * 1.15;
  for (const p of MESH.plates) { const c = p.c, th = p.th = Math.acos(clamp(c[2], -1, 1)), s = Math.sqrt(p.A), sm = clamp(.30 / s, .45, 2.2); const rad = th > .02 ? V.norm([c[0] * c[2], c[1] * c[2], c[2] * c[2] - 1]) : [1, 0, 0], az = V.cross(c, rad);        // rad: towards increasing angle from the impact
    p.rad = rad; p.H = clamp(.030 + .024 * r() + .030 * smooth(.1, .5, s), .028, .085); p.t0 = 9.4 + 2.9 * th + 2.2 * r() * r() * (r() < .5 ? 1 : -.4); p.lift = mix(.20, .105, smooth(0, 2.4, th)) * (.55 + .8 * r()) * Math.pow(sm, .35); p.tau = 5.4 + 2.6 * r();
    p.axis = V.norm(V.add(V.mul(az, (th < 1.2 ? -1 : 1) * .8), V.add(V.mul(rad, g()), V.mul(c, g() * .5)))); p.tilt = (.10 + .30 * r()) * Math.pow(sm, .6); p.slide = .5 * r();
    p.dir = V.norm(V.add(c, V.mul(Film.randDir(r), .26))); p.speed = mix(.255, .16, smooth(0, 3, th)) * (.45 + .95 * r()) * Math.pow(sm, .28); p.d0 = .55 + .5 * r(); p.spinAx = Film.randDir(r); p.spin = (.05 + .16 * r()) * sm; p.breakAt = .5 + 4.5 * r() * r(); }
  for (const c of MESH.cells) { const p = MESH.plates[c.plate], s = Math.sqrt(c.A), sm = clamp(.075 / s, .4, 3); c.s = s; c.t1 = p.breakAt + 2.2 * r(); c.rel = V.add(V.mul(V.sub(c.c, p.c), .16 + .22 * r()), V.mul(Film.randDir(r), .035 * sm)); c.rel = V.add(c.rel, V.mul(p.dir, g() * .05)); c.ax = Film.randDir(r); c.spin = (.05 + .30 * r()) * Math.pow(sm, .9); c.cool = (.7 + .8 * r()) * Math.pow(sm, .5); c.seed = r(); c.shrink = r() < .10 && c.s > .055 ? .34 + .40 * r() : 0; c.fall = 5 + 5 * r(); }
}
const ON = [-.29551, .90518, .30548];                        // axis of the debris disc, canonical frame (same as in the shaders)
const orbState = det => [smooth(4.5, 22, det) * .97, det < 5 ? 0 : .046 * (det - 5) ** 2 / (det - 2)];
const orbit = (p, id, o) => { const k = o[0]; if (k <= 0) return p; const z = V.dot(p, ON), q = V.mad(p, ON, -z), r = V.len(p), rp = Math.max(V.len(q), 1e-4), rn = mix(rp, r, k), zz = z * (1 - k * (.95 - .13 * id * id)), a = o[1] / (rn * Math.sqrt(rn)), u = V.mul(q, 1 / rp), c = Math.cos(a), s = Math.sin(a); return V.mad(V.mul(V.add(V.mul(u, c), V.mul(V.cross(ON, u), s)), rn), ON, zz); };
// F → moves (planet frame); also returns the sort order needed for culling
function motions(F, Rq) {
  const det = F.planet.detAge, age = F.planet.impactAge, pre = Math.min(age - Math.max(det, 0), 23.2), out = moveData, pl = MESH.plates, ce = MESH.cells; const cam = Q.rot(Q.conj(Rq), F.planet.cam), orb = orbState(det), sw = swellOf(F.planet, det);
  for (const p of pl) { const u = Math.max(0, pre - p.t0), k = 1 - Math.exp(-Math.pow(u / p.tau, 1.7)); let q = u > 0 ? Q.axis(p.axis, p.tilt * k) : [0, 0, 0, 1]; const L = p.lift * k, piv = V.mul(p.c, 1 - p.H * .5); let pos = V.add(V.mad(piv, p.c, L), V.mul(p.rad, p.slide * L * .35)); p.sep = smooth(0, .035, L + p.tilt * k * .1); p.fast = 0;
    if (det >= 0) { const s = det - p.d0; if (s > 0) { const c = coast(s) * smooth(-.2, 1.0, s); pos = V.mad(pos, p.dir, p.speed * c); q = Q.mul(Q.axis(p.spinAx, p.spin * (5 * (1 - Math.exp(-s / 5)) + .22 * s)), q); } pos = V.mad(pos, p.c, .05 * smooth(0, 1.2, det)); }
    p.q = q; p.x = V.sub(pos, Q.rot(q, piv)); p.moved = u > 0 || det >= 0; }
  ce.forEach((c, i) => { const p = pl[c.plate]; let q = p.q, x = p.x, split = 0; const s = det - c.t1;
    if (det >= 0 && s > 0) { split = 1; const e = coast(det) - coast(c.t1), ez = e * smooth(0, 1.2, s), piv = V.mul(c.c, 1 - p.H * .5), at = V.add(Q.rot(q, piv), x), q2 = Q.mul(Q.axis(c.ax, c.spin * (6 * (1 - Math.exp(-s / 6)) + .25 * s) * smooth(0, 1, s)), q), rel = Q.rot(p.q, c.rel); q = q2; const np = V.mad(at, rel, ez); split = Math.max(mix(1, c.shrink, smooth(2.2, c.fall, s)), .002); const no = orbit(np, c.seed, orb); x = V.sub(no, Q.rot(q2, V.mad(piv, c.c, split - 1))); c.w = no; }   /* split: 0 = still part of its plate, otherwise the remaining width: edges crumble away while the thickness stays, so sheets end up as blocks */
    const j = (Math.floor(i / 128) * 128 * 3 + (i % 128) * 3) * 4, qp = Q.mul(Q.mul(Rq, q), Q.conj(Rq)), xp = Q.rot(Rq, x); const heat = det < 0 ? 1.62 + 1.10 * sw : .62 + 1.75 * Math.exp(-det / (5.5 / c.cool)) + .35 * Math.exp(-det / 16);
    let push = null; if (det > .5) { const w = V.add(Q.rot(q, c.c), x), r = V.sub(w, cam), dd = Math.max(V.len(r), 1e-4), d0 = 9 * c.s + .35; if (dd < d0 * 3) { const f = Math.pow(dd ** 4 + (d0 * smooth(.5, 5, det)) ** 4, .25); push = V.mul(r, f / dd - 1); } }   /* nothing drifts right into the lens: fragments give way to the camera, big ones earlier */
    if (push) { const u = Q.rot(Rq, push); xp[0] += u[0]; xp[1] += u[1]; xp[2] += u[2]; x = V.add(x, push); }
    let hide = split > 0 && split < .03 ? 1 : 0; if (det > 0) { const w = V.add(Q.rot(q, c.c), x); if (V.dist(w, cam) < c.s * 1.2 + .12) hide = 1; }
    out[j] = qp[0]; out[j + 1] = qp[1]; out[j + 2] = qp[2]; out[j + 3] = qp[3]; out[j + 4] = xp[0]; out[j + 5] = xp[1]; out[j + 6] = xp[2]; out[j + 7] = heat; out[j + 8] = hide ? -2 : p.sep; out[j + 9] = p.H; out[j + 10] = c.seed; out[j + 11] = split; });
  // before the blast the far side is hidden behind the mantle: draw only what can be seen
  const cd = V.len(cam), cn = V.mul(cam, 1 / cd), runs = []; for (const p of pl) { p.vis = det >= 0 || Math.acos(clamp(V.dot(p.c, cn), -1, 1)) < Math.acos(1 / cd) + Math.sqrt(p.A) * .95 + .62 * (p.moved ? 1 : 0) + .05; if (p.vis) { const l = runs[runs.length - 1], a = ce[p.cell0].i0, b = ce[p.cell1 - 1].i1; if (l && l[1] === a) l[1] = b; else runs.push([a, b]); } }
  return runs;
}
/* ═════════════════════════ rocks around the camera (world space, metres) ═════════════════════════ */
const RVS = `
#include <frame>
layout(location=0) in vec3 aP; layout(location=1) in vec3 aN; layout(location=2) in vec4 iP; layout(location=3) in vec4 iQ; layout(location=4) in vec4 iS; // iP: position relative to the camera, size · iS: seed, heat, stretch, fade
vec3 qr(vec4 q,vec3 v){ return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v); }
out vec3 vRel,vN,vR; flat out vec4 vS; flat out vec4 vQ; flat out float vSz;
void main(){ vec3 st=vec3(iS.z,1.,1./sqrt(iS.z)); vec3 p=aP*st*iP.w; vRel=iP.xyz+qr(iQ,p); vN=qr(iQ,aN/st); vR=aP*st; vS=iS; vQ=iQ; vSz=iP.w; gl_Position=uProj*vec4(mat3(uView)*vRel,1.); }`;
const RFS = `
#include <frame>
in vec3 vRel,vN,vR; flat in vec4 vS; flat in vec4 vQ; flat in float vSz; out vec4 o;
uniform sampler3D uNoise3D;
#include <dsHeat>
vec3 qr(vec4 q,vec3 v){ return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v); }
vec4 nz(vec3 p,float l){ return textureLod(uNoise3D,p,l); }
const float PI_=3.14159265;
#include <dsRock>
void main(){
  vec3 rd=normalize(vRel); float dist=length(vRel),foot=dist*2.*uTanHalf.y/uRes.y/vSz; // pixel size in rock radii
  RockS k=rockS(vR,vS.x,foot); vec4 b=k.b,c=k.c; vec3 n0=normalize(vN),n=normalize(n0+qr(vQ,k.g)*.85),alb=k.alb; float cav=k.cav; if(dot(n,rd)>0.) n=normalize(n-rd*dot(n,rd)*1.05);
  float nl=max(dot(n,uSunDir),0.),mic=smoothstep(-.02,.16,dot(n0,uSunDir)); vec3 E=uSunCol*nl*mic+uPlanetLightCol*(max(dot(n,uPlanetLightDir)*.8+.2,0.))*cav+vec3(.016,.017,.020)*cav;
  for(int i=0;i<8;i++){ if(uLightCol[i].a<.5) continue; vec3 L=uLightPos[i].xyz-uCamPos-vRel; float r2=dot(L,L)+uLightPos[i].w*uLightPos[i].w; E+=uLightCol[i].rgb/r2*max(dot(n,L)/sqrt(r2),0.); }
  vec3 col=alb/PI_*E; vec3 h=normalize(uSunDir-rd); col+=uSunCol*nl*mic*pow(max(dot(n,h),0.),18.)*.012*cav;
  float heat=vS.y; if(heat>.001){ float w=smoothstep(.10,.0,abs(b.a-.5))*.75+smoothstep(.14,.0,abs(c.a-.5))*.35; col+=incand(mix(520.,680.+900.*heat,clamp(w*smoothstep(.40,.60,k.a.b*.6+b.g*.4)+.25*(c.b-.5),0.,1.))); }
  o=vec4(min(max(col,vec3(0)),vec3(6e4)),1.); }`;
let RK = null;
function rocksInit() { const mk = (seed, lv, r, ch) => rockShape(seed, lv, r, ch); const q = Film.quality, L = q === 0 ? [4, 3, 1] : [5, 3, 1]; RK = { buf: gl.createBuffer(), lod: [], cache: null };
  L.forEach((lv, k) => { const row = []; for (let s = 0; s < 6; s++) { const g = mk(71 + s, lv, lv > 3 ? .035 : .03, 26), vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, g.v, gl.STATIC_DRAW);
    const ib = gl.createBuffer(); const m = Film.mesh({ attribs: { 0: { buffer: vb, size: 3, stride: 24, offset: 0 }, 1: { buffer: vb, size: 3, stride: 24, offset: 12 } }, index: g.i, instanced: { 2: { buffer: ib, size: 4, stride: 48, offset: 0 }, 3: { buffer: ib, size: 4, stride: 48, offset: 16 }, 4: { buffer: ib, size: 4, stride: 48, offset: 32 } } }); m.ib_ = ib; row.push(m); } RK.lod.push(row); }); }
// the field is a periodic box fixed in the world: when `center` follows the camera, rocks stay where they are and new ones enter at the far sides (scaled up from nothing)
D.drawRocks = F => { const K = F.rocks; if (!K || !(K.n > 0)) return; if (!RK) rocksInit(); const key = [K.seed, K.n].join(); if (!RK.cache || RK.cache.key !== key) { const r = rng((K.seed || 1) * 977 + 5), chips = Math.round(K.n * (F.q === 0 ? 5 : 14)), a = []; for (let i = 0; i < K.n + chips; i++) a.push({ p: [r() * 2, r() * 2, r() * 2], u: r(), ax: Film.randDir(r), ph: r() * 6.283, sp: (.25 + r()) * (r() < .5 ? -1 : 1), dv: V.mul(Film.randDir(r), r()), sd: r(), st: .75 + .8 * r() * r(), sh: Math.floor(r() * 6), chip: i >= K.n }); { const k = [1, 2, 3].map(() => [0, 1, 2].map(() => Math.round(r() * 4 - 2))), f = [r() * 6, r() * 6, r() * 6]; for (const o of a) { let m = 0; k.forEach((w, j) => { m += Math.sin(Math.PI * (w[0] * o.p[0] + w[1] * o.p[1] + w[2] * o.p[2]) + f[j]) / (1 + j * .35); }); o.keep = smooth(-.9, .9, m); } } RK.cache = { key, a }; }
  const S = K.spread || 1000, c = K.center || F.cam.pos, cam = F.cam.pos, v = K.vel || [0, 0, 0], t = F.t, mn = K.sizeMin || 1, mx = K.sizeMax || 50, pxk = F.H / (2 * F.cam.tanHalf[1]), fw = F.cam.fwd, sp0 = K.spin ?? .1, W = 2 * S, drift = V.len(v) * .35 + .02 * mn; const out = RK.lod.map(row => row.map(() => []));
  for (const o of RK.cache.a) { const d = [0, 1, 2].map(k => { const x = o.p[k] * S + (v[k] + o.dv[k] * drift) * t - c[k] + S; return x - Math.floor(x / W) * W - S; }); const rel = V.sub(V.add(c, d), cam), dist = V.len(rel), e = Math.max(Math.abs(d[0]), Math.abs(d[1]), Math.abs(d[2])) / S;
    let sz = o.chip ? mn * .10 * Math.pow(1 - o.u * .99, -.45) * (o.keep > o.sd * .9 ? 1 : 0) : mn * Math.pow(1 - o.u * (1 - Math.pow(mn / mx, 2.1)), -1 / 2.1) * (o.u < .97 ? o.keep : 1); sz = Math.min(sz, dist * .13) * smooth(1, .86, e); const px = sz / Math.max(dist, 1) * pxk; if (px < .25 || V.dot(rel, fw) < -sz * 2 || dist < sz * 1.5) continue;
    const ang = o.ph + o.sp * sp0 * Math.pow(mn / Math.max(sz, mn), .35) * t, qt = Q.axis(o.ax, ang), hot = o.sd < .30 ? (K.heat || 0) * (1 - o.sd / .30) : 0; const l = px > 90 ? 0 : px > 9 ? 1 : 2; out[l][o.sh].push(...rel, sz, ...qt, o.sd, hot, o.st, 1); }
  Film.renderer.ms.bind(); Film.state({ depth: 'write', cull: 'back' }); P.rock.use(F.U);
  out.forEach((row, l) => row.forEach((d, s) => { if (!d.length) return; const m = RK.lod[l][s]; gl.bindBuffer(gl.ARRAY_BUFFER, m.ib_); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d), gl.STREAM_DRAW); m.draw(d.length / 12); })); Film.state(); };

/* light that the dying planet throws at the ships: {dir (towards it), col (irradiance, same scale as F.sunCol)} */
const L_DET = Film.curve([[0, 1.6], [.35, 9], [.7, 38], [1, 60], [1.4, 47], [2, 29], [3, 16], [4.5, 9], [7, 4.8], [10, 2.7], [16, 1.7], [40, 1.35]]), L_HUE = Film.curve([[0, .25], [.5, .85], [1, 1], [1.8, .75], [3.5, .30], [8, .06], [14, 0]]);
D.light = F => { if (!D.active(F)) return null; const p = F.planet, cam = p.cam, d = Math.max(V.len(cam), 1.05), age = Math.max(p.impactAge, 0), det = p.detAge, dir = V.mul(cam, -1 / d);
  if (det >= 0) { const k = L_DET(det) * Math.min((3.9 / d) ** 2, 2.2), h = L_HUE(det); return { dir, col: V.mul(V.lerp([1, .46, .19], [1, .85, .67], h), k) }; }
  const site = V.sub(V.mul(V.norm(p.impactDir), 1.05), cam), d2 = Math.max(V.dot(site, site), .02), see = smooth(-.25, .35, V.dot(V.norm(p.impactDir), V.mul(cam, 1 / d))); const fl = age <= 0 ? 0 : smooth(0, .05, age) * (230 * Math.exp(-age / .16) + 20 * Math.exp(-age / 1.0) + 3.2 * Math.exp(-age / 5));
  const c1 = V.mul(V.lerp([1.35, .62, .22], [.82, .95, 1.25], Math.exp(-age / .8)), Math.min(fl / d2, 60) * see), g = smooth(3, 21, age) * Math.min((2.75 / d) ** 2, 2.5), c2 = [1.25 * g, .50 * g, .15 * g]; const w1 = c1[0] + c1[1] + c1[2], w2 = c2[0] + c2[1] + c2[2]; if (w1 + w2 <= 0) return null;
  return { dir: V.norm(V.add(V.mul(V.norm(site), w1), V.mul(dir, w2))), col: V.add(c1, c2) }; };
/* ═════════════════════════ module interface ═════════════════════════ */
D.init = () => { gl = Film.gl; const q = Film.quality, t0 = performance.now(), tick = D.timing = {}, mark = n => { tick[n] = Math.round(performance.now() - t0); };
  Film.glsl.dsSurface = surfaceChunk(); const defs = Film.planet.defines || {};
  P.seg = Film.program('ds-crackmap', SEG_VS, SEG_FS); P.top = Film.program('ds-crust', TOP_VS, CRUST_FS, defs); P.limb = Film.program('ds-limb', `uniform vec4 uBox; out vec2 vUv; void main(){ vec2 q=vec2(float(gl_VertexID==1||gl_VertexID==2||gl_VertexID==4),float(gl_VertexID==2||gl_VertexID==4||gl_VertexID==5)),n=mix(uBox.xy,uBox.zw,q); vUv=n*.5+.5; gl_Position=vec4(n,0.,1.); }`, LIMB_FS, defs);
  const VS = { VSTEPS: q === 0 ? 30 : q === 2 ? 110 : 52 }; P.volA = Film.program('ds-ejecta', null, VOLA_FS, VS); P.volC = Film.program('ds-blast', null, VOLC_FS, { VSTEPS: q === 0 ? 34 : q === 2 ? 120 : 60 }); P.debris = Film.program('ds-debris', DEBRIS_VS, DEBRIS_FS); P.preDebris = Film.program('ds-depth-debris', DEBRIS_VS, 'out vec4 o; void main(){ o=vec4(0); }'); P.streak = Film.program('ds-streak', STREAK_VS, STREAK_FS); P.grain = Film.program('ds-grain', GRAIN_VS, GRAIN_FS); P.rem = Film.program('ds-remnant', null, REM_FS); P.comp = Film.program('ds-composite', null, COMP_FS);
  P.preTop = Film.program('ds-depth-top', TOP_VS, 'out vec4 o; void main(){ o=vec4(0); }'); P.preWall = Film.program('ds-depth-wall', WALL_VS, 'out vec4 o; void main(){ o=vec4(0); }'); P.preMantle = Film.program('ds-depth-mantle', MANT_VS, 'out vec4 o; void main(){ o=vec4(0); }');
  P.rock = Film.program('ds-rocks', RVS, RFS); P.wall = Film.program('ds-wall', WALL_VS, ROCK_FS); P.under = Film.program('ds-under', TOP_VS, ROCK_FS); P.mantle = Film.program('ds-mantle', MANT_VS, MANT_FS);
  mark('compile queued'); MESH = buildMesh(q === 0 ? 5 : 6); mark('mesh'); character();
  B.top = Film.mesh({ attribs: { 0: { data: MESH.vb, size: 4 } }, index: MESH.ib });
  const wb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, wb); gl.bufferData(gl.ARRAY_BUFFER, MESH.wb, gl.STATIC_DRAW); B.wall = Film.mesh({ instanced: { 0: { buffer: wb, size: 4, stride: 32, offset: 0 }, 1: { buffer: wb, size: 4, stride: 32, offset: 16 } } });
  { const g = grid(q === 0 ? 48 : 96); B.sphere = Film.mesh({ attribs: { 0: { data: g.v, size: 3 } }, index: g.i }); const h = grid([96, 144, 256][q] ?? 144); B.sphereHi = Film.mesh({ attribs: { 0: { data: h.v, size: 3 } }, index: h.i }); }
  debrisInit(q); T.shadow = Film.target({ w: 2048, h: 2048, colors: [], depth: 'depth32f', compare: true }); T.black = Film.texture({ w: 1, h: 1, format: 'depth32f', filter: 'nearest', compare: true, data: new Float32Array([1]) });
  rowsN = Math.ceil(MESH.cells.length / 128); moveData = new Float32Array(384 * rowsN * 4); T.move = Film.texture({ w: 384, h: rowsN, format: 'rgba32f', filter: 'nearest' });
  bakeCracks(q === 0 ? 1024 : 2048); bakeRemnant(512); mark('cracks'); delete MESH.vb; delete MESH.ib; delete MESH.wb; delete MESH.seg;
};
/* debris: three size classes (few big detailed ones, many specks), born along the plate borders, faster when smaller */
function debrisInit(q) { const r = rng(909), K = q === 0 ? [40, 240, 1100, 4000] : q === 2 ? [130, 800, 5000, 26000] : [110, 650, 2800, 11000], lv = q === 2 ? [4, 3, 2, 0] : [3, 2, 1, 0]; B.debris = []; const nw = MESH.nw0;
  K.forEach((n, c) => { const shapes = c < 2 ? 5 : 3, per = Math.ceil(n / shapes); for (let k = 0; k < shapes; k++) { const g = rockShape(20 + c * 10 + k, lv[c], c > 1 ? .02 : .05), a = new Float32Array(per * 12); for (let i = 0; i < per; i++) { const w = Math.floor(r() * nw) * 8; let d = [MESH.wb[w], MESH.wb[w + 1], MESH.wb[w + 2]]; d = V.norm(V.mad(d, Film.randDir(r), .05)); const u = r(), sz = c === 0 ? .038 * Math.pow(1 - u * .75, -.50) : c === 1 ? .014 * Math.pow(1 - u * .84, -.55) : c === 2 ? .0052 * Math.pow(1 - u * .95, -.45) : .0017 * Math.pow(1 - u * .96, -.42);
      const sp = (.07 + .27 * Math.pow(r(), 1.3)) * Math.pow(.006 / sz, .10) * 1.05, vd = V.norm(V.mad(d, Film.randDir(r), .33)), A = V.mul(d, 1 + sz), vv = V.mul(vd, sp); a.set([...A, 0, ...vv, r(), r(), (.1 + .8 * r()) * Math.min(2.2, Math.pow(.006 / sz, .5)), r(), .5 + .6 * r()], i * 12); }
    const ib = gl.createBuffer(), vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, ib); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, g.v, gl.STATIC_DRAW);
    const m = Film.mesh({ attribs: { 0: { buffer: vb, size: 3, stride: 24, offset: 0 }, 1: { buffer: vb, size: 3, stride: 24, offset: 12 } }, index: g.i, instanced: { 2: { buffer: ib, size: 4, stride: 48, offset: 0 }, 3: { buffer: ib, size: 4, stride: 48, offset: 16 }, 4: { buffer: ib, size: 4, stride: 48, offset: 32 } } }); m.n = per; m.cls = c; B.debris.push(m); } });
  const ns = B.nStreak = q === 0 ? 5000 : q === 2 ? 30000 : 18000, sa = new Float32Array(ns * 8); for (let i = 0; i < sa.length; i++) sa[i] = r(); const sb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, sb); gl.bufferData(gl.ARRAY_BUFFER, sa, gl.STATIC_DRAW); B.streak = Film.mesh({ instanced: { 0: { buffer: sb, size: 4, stride: 32, offset: 0 }, 1: { buffer: sb, size: 4, stride: 32, offset: 16 } } }); }
// cube-sphere grid for the mantle
function grid(n) { const v = [], idx = []; for (let f = 0; f < 6; f++) { const o = v.length / 3; for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) { const a = Math.tan((i / n * 2 - 1) * Math.PI / 4), b = Math.tan((j / n * 2 - 1) * Math.PI / 4), d = V.norm([[1, b, -a], [-1, b, a], [a, 1, -b], [a, -1, b], [a, b, 1], [-a, b, -1]][f]); v.push(...d); } for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const k = o + j * (n + 1) + i; idx.push(k, k + 1, k + n + 2, k, k + n + 2, k + n + 1); } } return { v: new Float32Array(v), i: new Uint32Array(idx) }; }
function bakeCracks(n) { const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, MESH.seg, gl.STATIC_DRAW); const m = Film.mesh({ instanced: { 0: { buffer: buf, size: 3, stride: 40, offset: 0 }, 1: { buffer: buf, size: 3, stride: 40, offset: 12 }, 2: { buffer: buf, size: 4, stride: 40, offset: 24 } } });
  T.crack = Film.texture({ w: n, h: n, format: 'rgba8', cube: true, filter: 'mip' }); const fb = gl.createFramebuffer(), rb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, rb); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, n, n); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb);
  // two passes with their own depth: plate borders into rg, finer cracks into ba (segments are drawn in class order: discard by class through the instance range is not possible, so the shader's width of the other class is zeroed)
  for (let f = 0; f < 6; f++) { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, T.crack.tex, 0); gl.viewport(0, 0, n, n); Film.state({ depth: 'write' }); gl.clearColor(1, 1, 1, 1); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    for (const [range, mask] of [[[.05, 0], [true, true, false, false]], [[0, .03], [false, false, true, true]]]) { gl.colorMask(...mask); gl.clear(gl.DEPTH_BUFFER_BIT); P.seg.use({ uFace: f, uRange: range }); m.draw(MESH.sn, gl.TRIANGLES, 0, 6); } gl.flush(); }
  gl.colorMask(true, true, true, true); gl.clearColor(0, 0, 0, 1); Film.state(); gl.deleteFramebuffer(fb); gl.deleteRenderbuffer(rb); gl.deleteBuffer(buf); gl.bindFramebuffer(gl.FRAMEBUFFER, null); T.crack.mips(); }

function bakeRemnant(n) { T.rem = Film.texture({ w: n, h: n, format: 'rgba16f', cube: true, filter: 'mip' }); const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, n, n); Film.state();
  for (let f = 0; f < 6; f++) { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, T.rem.tex, 0); P.rem.use({ uFace: f, uNoise3D: Film.tex.noise3D }); Film.fsDraw(); } gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fb); T.rem.mips(); }
D.active = F => F.planet.impactAge >= 0;
// rotation canonical (+Z = impact) → planet space
const impQuat = d => { const z = V.norm(d), c = [0, 0, 1], w = 1 + z[2]; if (w < 1e-6) return [1, 0, 0, 0]; const a = V.cross(c, z); return Q.norm([a[0], a[1], a[2], w]); };
const mat3 = q => { const a = Q.rot(q, [1, 0, 0]), b = Q.rot(q, [0, 1, 0]), c = Q.rot(q, [0, 0, 1]); return new Float32Array([...a, ...b, ...c]); };
const REM_R = .57, remR = det => mix(.93, REM_R, smooth(.8, 6.5, det));      // radius of the incandescent core, later of the remnant
// the last second before the blast (impactAge 22 → 23) the inside brightens
const swellOf = (p, det) => det < 0 ? smooth(22, 23, p.impactAge) ** 2 : 0;
function setup(F) { if (F._ds) return F._ds; const p = F.planet, age = Math.max(p.impactAge, 0), det = p.detAge >= 0 ? p.detAge : -1, Rq = impQuat(p.impactDir), d = V.len(p.cam); const runs = motions(F, Rq);
  const near = det >= 0 ? .012 : Math.max(.004, (d - 1.02) * .35), far = d + 9; const U = { uAge: age, uDet: det, uTau: coast(det), uImp: mat3(Rq), uEye: p.cam, uDepth: [near, far], uShadow: T.black, uHasSh: 0, uShTexel: 0, uSunPass: 0, uCrack: T.crack, uMove: T.move, uRem: T.rem, uOrb: [...orbState(det), remR(det), swellOf(p, det)], uNoise3D: Film.tex.noise3D };
  // light of the flash and of the vapour above the wound: blue-white, collapsing to orange
  const fl = age <= 0 ? 0 : smooth(0, .05, age) * (230 * Math.exp(-age / .16) + 20 * Math.exp(-age / 1.0) + 3.2 * Math.exp(-age / 5)), k = Math.exp(-age / .8); U.uFlash = [fl, .035 + .02 * Math.min(age, 3), .0012, 0]; U.uFlashCol = V.lerp([1.35, .62, .22], [.82, .95, 1.25], k);
  U.uPre0 = Math.min(age - Math.max(det, 0), 23.2); const X = blast(det); const swell = swellOf(p, det); U.uGasE = det < 0 ? V.lerp([1.5, .5, .12], X.gasE, swell) : X.gasE; U.uHotL = det < 0 ? V.mul(X.hot, swell) : X.hot;
  return F._ds = { U, runs, age, det, X, swell }; }
// everything about the fireball that depends only on the time since the detonation
function blast(det) { const t = Math.max(det, 0), e = coast(Math.max(t - .35, 0)), R = .98 + .30 * e, T = Film.curve([[0, 2300], [.5, 3600], [1.0, 4200], [1.7, 3000], [2.5, 2600], [3.5, 2380], [5, 2130], [8, 1770], [12, 1430], [20, 1090], [32, 900]])(t);
  const lum = 6 * Math.pow(T / 1900, 7), L = Math.min(lum, 900), c = [2.4, .9, .28]; return { R, T, gas: [R * 1.32, 9.5 * Math.pow(1 / R, 1.9) * smooth(.3, 1.2, t) * (1 - .985 * smooth(7.5, 13, t)), T, 15 * Math.pow(1 / R, 1.75) * smooth(.9, 3.2, t) * (1 - .955 * smooth(7.5, 13, t)) * (1 - .75 * smooth(12.5, 19, t))], photo: t < .35 ? 0 : Math.max(0, .93 + .34 * (t - .35) - .30 * Math.max(0, t - 1.4) ** 2), halo: 125 * smooth(.35, .95, t) * Math.exp(-Math.max(0, t - 1) / .40), shock: [.95 + .642 * t, 5.5 * smooth(.6, 1.2, t) * Math.exp(-t / 3.2)], gasE: c.map(x => x * Math.min(L * .55, 14) * .8 + .02), hot: c.map((x, i) => x * Math.min(L * 1.5, 60) + [1.5, .40, .085][i] * smooth(4, 10, t) * (1.1 - .5 * smooth(14, 30, t))), rem: smooth(6.5, 12, t), disc: [3.3 * smooth(7, 15, t), mix(.13, .021, smooth(7, 19, t)), 1.15, 1 - .75 * smooth(14, 32, t)], sunK: mix(.15, .115, smooth(7, 15, t)), shaft: smooth(0, .35, t) * (1 - smooth(.9, 1.5, t)) }; }
D.prepare = F => { if (!F.planet.visible || !D.active(F)) return; const S = setup(F); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, T.move.tex); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 384, rowsN, gl.RGBA, gl.FLOAT, moveData);
  targets(F); const { U, runs, age, det } = S, solid = S.solid = age > 8.5 || det >= 0;
  if (solid) { const s = F.sunDir, up = Math.abs(s[1]) < .9 ? [0, 1, 0] : [1, 0, 0], R = det < 0 ? 1.32 : Math.min(1.3 + .3 * coast(det), 3.3); U.uSunM = M.mul(M.ortho(-R, R, -R, R, -R, R), M.view([0, 0, 0], V.neg(s), up)); U.uShTexel = 2 * R / 2048; U.uHasSh = det < 0 ? .5001 + .25 * smooth(8.5, 10.5, age) : 1; U.uShadow = T.black;
    T.shadow.bind(); gl.depthMask(true); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT); U.uSunPass = 1; Film.state({ depth: 'write', cull: 'back', color: false }); solids(F, S, true); U.uSunPass = 0; U.uShadow = T.shadow.depth; }
  if (solid) { T.pre.bind(); gl.depthMask(true); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT); Film.state({ depth: 'write', cull: 'back', color: false }); solids(F, S, true); Film.state(); }
  const VU = S.VU = { uPre: solid ? T.pre.depth : Film.tex.white, uHasPre: solid ? 1 : 0, uVolRes: [T.vol.w, T.vol.h], uDither: ((F.sub || 0) * .618034) % 1, uGap: smooth(9.5, 19, age) };
  T.vol.bind(); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); Film.state();
  if (det < 0) P.volA.use(F.U, Film.planet.uniforms(F), U, VU); else { const X = S.X; P.volC.use(F.U, U, VU, { uGas: X.gas, uDisc: X.disc, uCore: [X.photo, X.halo, ...X.shock], uShaft: X.shaft, uRem: X.rem, uSunK: X.sunK, uSteps: Math.round((F.q === 0 ? 34 : F.q === 2 ? 120 : 50) * (1 - .60 * smooth(9, 13.5, det))) }); } Film.fsDraw();
};
function targets(F) { const k = [.5, .5, .75][F.q] ?? .5, w = Math.round(F.W * k), h = Math.round(F.H * k); if (T.vol && T.vol.w === w && T.vol.h === h && T.pre.w === F.W && T.pre.h === F.H) return; if (T.vol) { T.vol.free(); T.pre.free(); }
  T.vol = Film.target({ w, h, colors: ['rgba16f'] }); T.pre = Film.target({ w: F.W, h: F.H, colors: [], depth: 'depth32f' }); }
// all opaque geometry, either shaded or as depth only
function solids(F, S, pre) { const { U, runs, age, det } = S, PU = S.PU || (S.PU = Film.planet.uniforms(F)), hot = det < 0 ? smooth(8, 22, age) : 0;
  const m = pre ? P.preMantle : P.mantle, w = pre ? P.preWall : P.wall, t = pre ? P.preTop : P.top, st = (cull) => Film.state({ depth: 'write', cull, color: !pre });
  if (age > 8.5 || det >= 0) { const X = S.X, k = smooth(3, 9, det); st('back'); m.use(F.U, U, { uMan: det < 0 ? [.93, .012 * (1 - S.swell), .15 * (1 - S.swell), mix(.05 + .25 * hot, .4, S.swell)] : [remR(det), smooth(1, 6, det), smooth(5, 11.5, det), Math.max(-.35, (X.T - 1900) / 1000) * (1 - smooth(8, 12, det)) + .10 * smooth(9, 12, det) - .16 * smooth(14, 34, det)] }); (det > 1 ? B.sphereHi : B.sphere).draw();
    st(null); const rows = F.q < 2 && det > .8 ? 3 : 4; w.use(F.U, U, { uRows: rows }); B.wall.draw(det >= 0 && !U.uSunPass ? MESH.nw0 + MESH.nw1 : MESH.nw0, gl.TRIANGLES, 0, rows * 6);
    st('back'); const d = pre ? P.preDebris : P.debris; d.use(F.U, U); for (const g of B.debris) if (!(pre && (g.cls === 3 || (g.cls === 2 && U.uSunPass > .5)))) g.draw(g.n); }
  st('back'); t.use(F.U, PU, U, { uSide: 0 }); for (const [a, b] of runs) B.top.draw(0, gl.TRIANGLES, a, b - a);
  if (det >= 0) { st('front'); const u = pre ? P.preTop : P.under; u.use(F.U, U, { uSide: 1 }); for (const [a, b] of runs) B.top.draw(0, gl.TRIANGLES, a, b - a); } }
const box6 = () => { gl.bindVertexArray(Film.emptyVAO); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.bindVertexArray(null); };
D.draw = F => { const S = setup(F), { U, runs, age, det } = S, PU = Film.planet.uniforms(F); Film.renderer.ms.bind();
  const fade = det >= 0 ? 0 : (1 - .85 * smooth(1, 9, age - 4)) * (1 - smooth(11, 19, age + 1.5));
  if (det < 0) { const b = Film.planet.bounds(F); if (b) { Film.planet.drawTransmittance(F, fade, PU); Film.state({ blend: 'premul' }); P.limb.use(F.U, PU, U, { uBox: b }); box6(); } }
  solids(F, S, false);
  const streaks = () => { if ((det < 0 && age < 19) || (det >= .45 && det < 17)) { Film.state({ blend: 'add', depth: 'read' }); P.streak.use(F.U, U, { uPxW: 2 * F.cam.tanHalf[1] / F.H }); B.streak.draw(det < 0 ? B.nStreak : B.nStreak / 3 | 0, gl.TRIANGLES, 0, 18); } };
  const grains = () => { Film.state({ blend: 'premul', depth: 'read' }); P.grain.use(F.U, U, { uPxW: 2 * F.cam.tanHalf[1] / F.H }); gl.bindVertexArray(Film.emptyVAO); gl.drawArrays(gl.POINTS, 0, [30000, 110000, 320000][F.q] ?? 110000); gl.bindVertexArray(null); };
  if (det >= 0) { streaks(); if (det > .5) grains(); } Film.state({ blend: 'premul' }); P.comp.use(F.U, U, S.VU, { uVol: T.vol.color[0], uGain: 1 }); Film.fsDraw(); if (det < 0) { if (age < 17) grains(); streaks(); }
  Film.state(); };

})();
