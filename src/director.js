// director.js — the film itself: staging toolkit + the shot list. Picture and sound come from the same event data, so they cannot drift apart.
(function () {
'use strict';
const Film = globalThis.Film, { V, Q, rng, clamp, mix, smooth, smoother, curve, keys, shake3, noise1 } = Film;
const D = Film.director = { shots: [] }, val = (x, u) => typeof x === 'function' ? x(u) : x, TAU = Math.PI * 2, rad = d => d * Math.PI / 180;

/* ───────── staging toolkit ─────────
   Every shot is staged in a local frame that sits in orbit: +Y = away from the planet, +Z = heading. Metres.
   place(latitude, longitude, radius in planet radii, heading) gives that frame; build() converts everything to world space at the end. */
const place = (lat, lon, r, heading = 0) => { const a = rad(lat), o = rad(lon), h = rad(heading), n = [Math.cos(a) * Math.sin(o), Math.sin(a), Math.cos(a) * Math.cos(o)], e = V.norm(V.cross([0, 1, 0], n)), no = V.cross(n, e); return { n, orbit: V.mul(n, r), r, q: Q.look(V.add(V.mul(no, Math.cos(h)), V.mul(e, Math.sin(h))), n) }; };
const azel = (az, el) => { const a = rad(az), e = rad(el); return [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)]; };   // az 0 = +Z, 90 = +X
const spec = t => Film.ships ? Film.ships.spec[t] : null;

class Stage {
  constructor(id, t0, t1, o) { Object.assign(this, { id, t0, t1, dur: t1 - t0, ships: [], bolts: [], booms: [], fx: [], cues: [], shakes: [], muzz: [] }, o); this.rand = rng(o.seed || t0 * 97 + 13); }
  ship(o) { const s = Object.assign({ burns: [], seed: this.ships.length * 7 + 1, thrust: .7, lights: 1, scale: 1, hitsTaken: [] }, o); this.ships.push(s); return s; }
  // world transform of a ship at local time u
  at(s, u, p) { return V.add(val(s.pos, u), Q.rot(val(s.quat, u), V.mul(p, s.scale))); }
  hitPoint(s, i, facing) { const h = spec(s.type).hits, r = this.rand; if (!facing) return h[Math.floor(r() * h.length)]; const q = Q.conj(val(s.quat, 0)), f = Q.rot(q, facing); let best = h[0], bs = -9; for (let k = 0; k < 14; k++) { const c = h[Math.floor(r() * h.length)], sc = V.dot(c.n, f) + r() * .5; if (sc > bs) { bs = sc; best = c; } } return best; }
  boom(o) { const b = Object.assign({ kind: 0, life: o.radius < 60 ? .75 + o.radius * .022 : 2.4 + Math.sqrt(o.radius) * .16, seed: Math.floor(this.rand() * 1e4), snd: 1, shake: 1 }, o); this.booms.push(b); if (b.on && b.burn !== 0 && b.on.burns) { b.on.burns.push({ p: b.p, r: b.burn || b.radius * .45, u: b.u }); } return b; }
  // position of a boom (attached to a ship or free-flying)
  bpos(b, u) { return b.on ? V.add(this.at(b.on, u, b.p), V.mul(Q.rot(val(b.on.quat, u), b.n || [0, 1, 0]), (b.lift || .15) * b.radius)) : V.mad(b.pos, b.vel || [0, 0, 0], u - b.u); }
  // One energy bolt from a → b with travel time; if it hits a ship it leaves a small blast, sparks and a burn mark.
  shot(o) { const s = Object.assign({ speed: 3000, width: 2.2, len: 90, col: [60, 14, 5], snd: 1 }, o); s.dur = V.dist(s.a, s.b) / s.speed; this.bolts.push(s); if (s.hit) { const h = s.hit; this.boom(Object.assign({ u: s.u + s.dur, snd: .8, shake: .5 }, h)); } return s; }
  // A salvo from ship `from` (its turrets) to ship `to`
  salvo({ from, to, u, n = 6, gap = .09, spread = 40, side, col, speed = 3000, width = 2.4, len = 110, hitP = .5, boom = 26, snd = 1, turrets, kind = 0 }) {
    const r = this.rand, sp = spec(from.type), T = sp && sp.turrets.length ? sp.turrets : [{ p: [0, 0, 0], up: [0, 1, 0], barrel: 10 }];
    const dirW = V.norm(V.sub(val(to.pos, u), val(from.pos, u))), dl = Q.rot(Q.conj(val(from.quat, u)), dirW); let c = T.map((t, i) => [i, V.dot(t.up, dl) * 1.0 + r() * .3 + (t.p[0] * dl[0] > 0 ? .5 : 0)]).sort((a, b) => b[1] - a[1]).slice(0, turrets || Math.max(2, Math.ceil(T.length / 2))).map(x => x[0]);
    for (let i = 0; i < n; i++) { const uf = u + i * gap + r() * gap * .7, t = T[c[i % c.length]], hp = this.hitPoint(to, i, V.neg(dirW)), will = r() < hitP; let a = this.at(from, uf, V.add(t.p, V.mul(t.up, t.barrel * .15))); a = V.mad(a, dirW, t.barrel * 1.05);
      let b = this.at(to, uf + V.dist(a, val(to.pos, uf)) / speed, hp.p); if (!will) { const miss = V.mul([r() - .5, r() - .5, r() - .5], spread * 14); b = V.mad(V.add(b, miss), dirW, 9000); }
      this.shot({ u: uf, a, b, col, speed, width, len, snd: snd * (i % 2 ? .75 : 1), muzzle: from.type.length ? width * 9 : 0, hit: will ? { on: to, p: hp.p, n: hp.n, radius: boom * (.6 + r() * .9), kind } : null }); } }
  spat(p, u) { const c = this.camAt(u), d = V.sub(p, c.pos), l = V.len(d) || 1, rt = V.norm(V.cross(c.fwd || V.sub(c.target, c.pos), c.up || [0, 1, 0])); return { pan: +(clamp(V.dot(d, rt) / l * 1.1, -.95, .95)).toFixed(3), dist: +clamp(Math.log(l / 50) / Math.log(12000 / 50)).toFixed(3) }; }
  camAt(u) { const c = Object.assign({}, this.cam(u)); let sh = [0, 0, 0], a = 0; for (const b of this.booms) { const age = u - b.u; if (age > 0 && age < 2.5 && b.shake) { const d = V.dist(this.bpos(b, b.u), c.pos); a += b.shake * clamp(b.radius / (d + b.radius) * 2.2, 0, 1.4) * Math.exp(-age * 2.6) * Math.min(1, age * 14); } } for (const s of this.shakes) { const age = u - s[0]; if (age > 0) a += s[1] * Math.exp(-age / s[2]) * Math.min(1, age * 12); } a = Math.min(a, 2.2);
    const hh = c.hand === undefined ? 1 : c.hand, n = shake3(u + this.t0, .55, this.t0), m = shake3(u + this.t0, 7.5, this.t0 + 50); sh = [n[0] * .0032 * hh + m[0] * .011 * a, n[1] * .0032 * hh + m[1] * .011 * a, n[2] * .004 * hh + m[2] * .012 * a];
    const f = V.norm(c.fwd || V.sub(c.target, c.pos)), up = c.up || [0, 1, 0], rt = V.norm(V.cross(f, up)), k = (c.fov || 35) / 35; c.fwd = V.norm(V.add(V.add(f, V.mul(rt, sh[0] * k)), V.mul(V.cross(rt, f), sh[1] * k))); c.roll = (c.roll || 0) + sh[2]; delete c.target; return c; }
  // Evaluate everything at local time u → local-space F
  build(u) {
    const F = Object.assign({ cam: this.camAt(u), ships: [], bolts: [], explosions: [], sparks: [], debris: [], flashes: [], fires: [], trails: [], shocks: [], beams: [], charges: [] }, {});
    for (const s of this.ships) { if (s.from !== undefined && u < s.from) continue; if (s.until !== undefined && u > s.until) continue; const o = { type: s.type, pos: val(s.pos, u), quat: val(s.quat, u), scale: s.scale, thrust: val(s.thrust, u), lights: val(s.lights, u), seed: s.seed, prev: { pos: val(s.pos, u - 1 / 48), quat: val(s.quat, u - 1 / 48) }, burns: s.burns.filter(b => u > b.u).map(b => ({ p: b.p, r: b.r, age: u - b.u })).sort((a, b) => a.age - b.age).slice(0, 8) };
      for (const k of ['open', 'charge', 'aim', 'cut']) if (s[k] !== undefined) { const v = val(s[k], u); if (v !== null && v !== undefined) o[k] = v; } if (o.cut && o.cut.both) { const { both, ...c } = o.cut; for (const h of both(u)) F.ships.push(Object.assign({}, o, { pos: h.pos, quat: h.quat, prev: undefined, cut: Object.assign({}, c, { side: h.side }), thrust: h.side > 0 ? 0 : o.thrust })); } else F.ships.push(o); }
    for (const b of this.bolts) { const age = u - b.u; if (age < -.02 || age > b.dur + .02) { if (!(age > -.02 && age < .12)) continue; } const L = V.dist(b.a, b.b), d = V.mul(V.sub(b.b, b.a), 1 / L), h = age * b.speed; if (age >= 0 && age <= b.dur) F.bolts.push({ a: V.mad(b.a, d, Math.max(0, h - b.len)), b: V.mad(b.a, d, Math.min(L, h)), width: b.width, col: b.col });
      if (b.muzzle && age >= 0 && age < .12) F.flashes.push({ pos: V.mad(b.a, d, b.muzzle * .3), size: b.muzzle, dir: d, col: b.col.map(x => x / Math.max(...b.col)), power: 60 * (1 - age / .12) ** 2 }); }
    for (const b of this.booms) { const age = u - b.u; if (age < 0) continue; const p = this.bpos(b, u), n = b.on ? Q.rot(val(b.on.quat, u), b.n || [0, 1, 0]) : (b.dir || [0, 1, 0]), R = b.radius; if (age < b.life) F.explosions.push({ pos: p, radius: R, age, life: b.life, seed: b.seed, kind: b.kind, ...(b.on ? { dir: n } : {}) });
      const small = R < 60; const sl = small ? 1.6 : 3.2; if (b.sparks !== 0 && age < sl) F.sparks.push({ pos: p, dir: n, cone: b.on ? 1.25 : 3.14, n: Math.round((small ? 90 : 420) * (b.sparks || 1)), speed: R * (small ? 5 : 2.4), size: Math.max(.12, R * .008), age, life: sl, seed: b.seed + 3, temp: b.kind ? 5200 : 3200 });
      const dl = small ? 3 : 9; if (b.debris !== 0 && R > 14 && age < dl) F.debris.push({ pos: p, dir: n, cone: b.on ? 1.3 : 3.14, n: Math.round((small ? 14 : 90) * (b.debris || 1)), speed: R * (small ? 1.6 : .75), size: [R * .008, R * (small ? .07 : .06)], age, life: dl, seed: b.seed + 5, hot: 1 });
      if (R > 300 && b.kind === 2 && age < .9) F.shocks.push({ pos: p, radius: R * 6, age, life: .9, col: [.7, .85, 1], power: .2 }); }   // fast and faint: a slow bright shell reads as a soap bubble
    for (const f of this.fx) f(F, u); return F;
  }
}
const shot = (id, t0, t1, o) => { D.shots.push({ id, t0, t1, o }); };
const cue = (S, u, type, o = {}) => S.cues.push(Object.assign({ t: S.t0 + u, type }, o));
D.cue = cue;

/* flight path through keyed points; orientation follows the velocity and banks into turns */
const flight = (K, bank = 1) => { const c = curve(K), e = .05, pos = u => c(u), vel = u => V.mul(V.sub(c(u + e), c(u - e)), .5 / e);
  return { pos, vel, quat: u => { const v = vel(u), a = V.mul(V.sub(vel(u + .22), vel(u - .22)), 1 / .44), f = V.norm(v), side = V.cross([0, 1, 0], f), lat = V.dot(a, V.norm(side)); return Q.look(f, [0, 1, 0], clamp(-lat / 190 * bank, -1.25, 1.25)); } }; };
const drift = (p, v) => u => V.mad(p, v, u);
Object.assign(D, { place, azel, Stage, shot, flight, drift, curve, V, Q, val, rad });

/* ───────── assemble ───────── */
const xf = (q, F, keep) => { const R = p => Q.rot(q, p), list = (a, ...f) => { for (const o of a || []) for (const k of f) if (o[k]) o[k] = R(o[k]); };
  list(F.ships, 'pos', 'aim'); for (const s of F.ships) { s.quat = Q.mul(q, s.quat); if (s.prev) s.prev = { pos: R(s.prev.pos), quat: Q.mul(q, s.prev.quat) }; } list(F.bolts, 'a', 'b'); list(F.beams, 'a', 'b'); list(F.charges, 'pos', 'dir'); list(F.shocks, 'pos', 'normal'); list(F.fires, 'pos', 'dir', 'vel'); list(F.vents, 'pos', 'dir'); list(F.flashes, 'pos', 'dir'); for (const k of ['explosions', 'sparks', 'debris']) list(F[k], 'pos', 'dir', 'vel'); for (const t of F.trails) t.pts = t.pts.map(R); if (F.rocks) { F.rocks = Object.assign({}, F.rocks, { center: R(F.rocks.center || [0, 0, 0]), vel: R(F.rocks.vel || [0, 0, 0]) }); } if (F.dust && F.dust.vel) F.dust = Object.assign({}, F.dust, { vel: R(F.dust.vel) });
  const c = F.cam; for (const k of ['pos', 'fwd', 'target', 'up']) if (c[k]) c[k] = R(c[k]); else if (k === 'up') c.up = R([0, 1, 0]); return F; };
D.init = () => { if (D.stages) return; D.stages = D.shots.map(s => { const S = new Stage(s.id, s.t0, s.t1, s.o); if (s.o.setup) s.o.setup.call(S, S); return S; }); D.duration = D.stages[D.stages.length - 1].t1; Film.scenes.film.duration = D.duration; };
const find = t => { const a = D.stages; for (let i = 0; i < a.length; i++) if (t < a[i].t1) return a[i]; return a[a.length - 1]; };
Film.scenes = Film.scenes || {};
Film.scenes.film = { duration: 110, init: D.init,
  build(t) { D.init(); const S = find(t), u = t - S.t0, F = S.build(u), fr = S.frame; F.planet = Object.assign({ orbit: fr.orbit, spin: S.spin || 0 }, S.planet ? S.planet(u) : {}); F.grade = Object.assign({}, S.grade ? S.grade(u) : {}); F.shot = S.id;
    xf(fr.q, F); F.sunDir = S.sunWorld ? S.sunWorld : Q.rot(fr.q, val(S.sun, u)); if (S.world) S.world(F, u); if (D.title) F.title = D.title(t); return F; },
  bounds(t) { const S = find(t); return [S.t0, S.t1]; },
  camera(t, ref = t) { const S = find(ref), u = t - S.t0, c = S.camAt(Math.max(u, -.1)); const R = p => Q.rot(S.frame.q, p); return Object.assign(c, { pos: R(c.pos), fwd: R(c.fwd), up: R(c.up || [0, 1, 0]) }); } };
/* every sound event of the film, sorted */
D.events = () => { D.init(); const E = []; for (const S of D.stages) { E.push(...S.cues);
    const inShot = u => u > -.05 && u < S.dur + .05; let last = -1;
    for (const b of S.bolts) if (b.snd && inShot(b.u)) { const s = S.spat(b.a, b.u); if (b.sound === 'none') continue; E.push(Object.assign({ t: S.t0 + b.u, type: b.sound || 'turret', gain: b.snd * .8, size: clamp(b.width / 4) }, s)); }
    for (const b of S.booms) if (b.snd && inShot(b.u)) { const s = S.spat(S.bpos(b, b.u), b.u), t = b.sound || (b.kind === 2 && b.radius > 120 ? 'reactor' : b.on && b.radius < 34 ? 'hit' : 'explosion'); E.push(Object.assign({ t: S.t0 + b.u, type: t, gain: b.snd, size: +clamp(Math.log(b.radius / 8) / Math.log(60)).toFixed(3), seed: b.seed }, s)); } }
  // thin out sounds that would pile up within a few ms of each other
  E.sort((a, b) => a.t - b.t); const out = []; for (const e of E) { const k = out.findIndex(o => o.type === e.type && ['turret', 'hit', 'explosion', 'bolt'].includes(e.type) && Math.abs(o.t - e.t) < .035 && Math.abs(o.pan - e.pan) < .4); if (k >= 0) { if (e.gain * (1 - e.dist) > out[k].gain * (1 - out[k].dist)) out[k] = e; } else { if (e.type === 'turret') { const q = e.gain * (1 - e.dist * .8); if (q < .06) continue; if (e.gain < .5 && out.some(o => o.type === 'turret' && o.gain < .5 && e.t - o.t < .11)) continue; } out.push(e); } } return out.map((e, i) => Object.assign({ seed: i * 31 + 7 }, e)); };
})();
