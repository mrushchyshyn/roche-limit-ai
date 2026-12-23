// audio.js — the whole soundtrack, synthesised sample by sample in plain JavaScript.
// No Web Audio, no samples, no libraries: runs in node, in a Worker and in a page. Deterministic.
//
//   Film.audio.render({events, duration, sampleRate=48000, stem='mix'|'sfx'|'score', onProgress}) → {L, R, sampleRate, stats}
//
// How it is built
//   • every event type has a "voice" that synthesises a mono/stereo buffer; short, frequent sounds come from small pools of
//     pre-rendered variations that are re-pitched, layered and re-filtered per instance, long ones are made on the spot
//   • `put` places a buffer in the scene: distance (level, low-pass, reverb share, delay), panning, and sends into three
//     convolution reverbs (huge space / hull interior / scoring hall) that run at half rate through our own FFT
//   • ducking curves are computed from the event list, not from the signal, so everything before `master` is LINEAR in the
//     events: partial renders can simply be summed (see `parts`) and mastered once
//   • `master` = DC block, mono bass, glue compression, loudness normalisation, soft clip, true-peak limiter
//
// Events: {t, type, gain=1, pan −1..1 | pan0→pan1, dist 0..1, wet=1 (reverb multiplier), size 0..1, dur, seed}. gain is linear; every
// type is loudness-calibrated, so gain 1 is already balanced against the others. What `t` means and extra fields:
//   ambience dur · flyover dur size (t = overhead) · flyby dur kind speed (t = closest) · engine dur kind gainCurve [[s,g],…] ·
//   cannon dur rate kind · turret size · bolt (t = passes the ear) · hit size · explosion size · reactor (t = boom, suck starts 0.75 s
//   earlier) · groan dur size · jump size (t = boom, suck 0.5 s earlier) · debris dur · alarm dur · unfold dur, or the full
//   schedule clamps[{t,pan}] moves[{kind,p,t0,t1,lock,pan}] ring views[{t,near}], seconds after t (see unfoldSchedule, clankTimes) ·
//   charge dur (stops dead at t+dur) · beam dur touch=0.7 (contact, s after t; chokes from dur−0.5 to dur+0.2, 3.2 s tail) · beamImpact lead=0.16 (t = visible hit; everything ducks, wave at t+lead) ·
//   explosion/reactor: gain above ~0.9 marks a story moment, it is also brought nearer and made heavier ·
//   crustcrack dur (see crackTimes) · detonation delay=1.8 (t = flash; everything else is muted until the blast at t+delay) ·
//   shockwave (t = slam, whoosh starts 1.3 s earlier) · silence dur depth (0..1, or dB if > 1) attack release (ends early, hard, if a big hit falls into it) ·
//   score: drone dur note · pulse dur bpm intensity note · braam note dur · riser dur note (cuts at t+dur) · strings dur notes · piano note
(function audioModule() {
'use strict';
const Film = (globalThis.Film = globalThis.Film || {}), A = (Film.audio = {});

/* ───────────────────────── small helpers ───────────────────────── */
const TAU = Math.PI * 2, HOP = 64;                                   // HOP = control-rate step in samples (1.33 ms)
let SR = 48000;
const clamp = (x, a = 0, b = 1) => x < a ? a : x > b ? b : x, lerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const dB = x => Math.pow(10, x / 20), S = s => Math.max(0, Math.round(s * SR)), buf = n => new Float32Array(n);
const rng = seed => { let a = (seed * 2654435761) >>> 0 || 1; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const hash = (...n) => { let h = 0x9E3779B9; for (const x of n) { h = Math.imul(h ^ (Math.round(x * 1000) | 0), 0x85EBCA6B); h = Math.imul(h ^ (h >>> 13), 0xC2B2AE35); h ^= h >>> 15; } return (h >>> 0) % 1000003 + 1; };
const strHash = s => { let h = 7; for (let i = 0; i < s.length; i++) h = (Math.imul(h, 31) + s.charCodeAt(i)) | 0; return (h >>> 0) % 100003; };
const gauss = r => Math.sqrt(-2 * Math.log(1 - r() * 0.999999)) * Math.cos(TAU * r());
const pick = (r, a) => a[(r() * a.length) | 0], range = (r, a, b) => a + (b - a) * r(), logRange = (r, a, b) => a * Math.pow(b / a, r());
const sat = x => { if (x > 3) return 1; if (x < -3) return -1; const y = x * x; return x * (27 + y) / (27 + 9 * y); };   // tanh-like, saturates exactly at ±1

/* control-rate signals: one value every HOP samples, linearly interpolated by the audio loops */
const nCtl = n => Math.ceil(n / HOP) + 2;
const ctl = (n, f) => { const m = nCtl(n), o = new Float32Array(m), k = HOP / SR; for (let i = 0; i < m; i++) o[i] = f(i * k, i); return o; };
// smooth random signal, ~unit variance, `rate` new values per second (cubic interpolated)
const cnoise = (n, rate, r) => { const m = nCtl(n), o = new Float32Array(m), st = rate * HOP / SR; let a = gauss(r), b = gauss(r), c = gauss(r), d = gauss(r), u = r();
  if (st >= 1) { for (let i = 0; i < m; i++) o[i] = gauss(r); return o; }
  for (let i = 0; i < m; i++) { const u2 = u * u, u3 = u2 * u; o[i] = 1.12 * (b + 0.5 * u * (c - a) + u2 * (a - 2.5 * b + 2 * c - 0.5 * d) + u3 * (1.5 * (b - c) + 0.5 * (d - a))); u += st; if (u >= 1) { u -= 1; a = b; b = c; c = d; d = gauss(r); } } return o; };
// piecewise envelope through [[t, value], …], `exp` interpolates geometrically
const keysAt = (k, t) => { if (t <= k[0][0]) return k[0][1]; for (let i = 1; i < k.length; i++) if (t <= k[i][0]) { const u = (t - k[i - 1][0]) / ((k[i][0] - k[i - 1][0]) || 1e-9); return lerp(k[i - 1][1], k[i][1], u); } return k[k.length - 1][1]; };

/* ───────────────────────── FFT (radix-4 Stockham, double precision) ───────────────────────── */
const twiddles = new Map(), fftTmp = new Map();
function twiddle(N) { let t = twiddles.get(N); if (!t) { const c = new Float64Array(N), s = new Float64Array(N); for (let i = 0; i < N; i++) { c[i] = Math.cos(TAU * i / N); s[i] = Math.sin(TAU * i / N); } twiddles.set(N, t = { c, s }); } return t; }
function fft(re, im, inverse) {
  const N = re.length, { c: C, s: Z } = twiddle(N), g = inverse ? 1 : -1; let tmp = fftTmp.get(N); if (!tmp) fftTmp.set(N, tmp = [new Float64Array(N), new Float64Array(N)]);
  let x = re, y = im, u = tmp[0], v = tmp[1], n = N, s = 1;
  while (n >= 4) {
    const m = n >> 2, sm = s * m;
    for (let p = 0; p < m; p++) {
      const k = p * s, c1 = C[k], s1 = g * Z[k], c2 = C[2 * k], s2 = g * Z[2 * k], c3 = C[3 * k], s3 = g * Z[3 * k];
      let i0 = s * p, i1 = i0 + sm, i2 = i1 + sm, i3 = i2 + sm, o0 = 4 * s * p, o1 = o0 + s, o2 = o1 + s, o3 = o2 + s;
      for (let q = 0; q < s; q++, i0++, i1++, i2++, i3++, o0++, o1++, o2++, o3++) {
        const ar = x[i0], ai = y[i0], br = x[i1], bi = y[i1], cr = x[i2], ci = y[i2], dr = x[i3], di = y[i3];
        const pr = ar + cr, pi = ai + ci, mr = ar - cr, mi = ai - ci, qr = br + dr, qi = bi + di, jr = -g * (bi - di), ji = g * (br - dr);
        u[o0] = pr + qr; v[o0] = pi + qi;
        const e1 = mr + jr, f1 = mi + ji, e2 = pr - qr, f2 = pi - qi, e3 = mr - jr, f3 = mi - ji;
        u[o1] = c1 * e1 - s1 * f1; v[o1] = c1 * f1 + s1 * e1; u[o2] = c2 * e2 - s2 * f2; v[o2] = c2 * f2 + s2 * e2; u[o3] = c3 * e3 - s3 * f3; v[o3] = c3 * f3 + s3 * e3;
      }
    }
    let t = x; x = u; u = t; t = y; y = v; v = t; n >>= 2; s <<= 2;
  }
  if (n === 2) { for (let q = 0; q < s; q++) { const ar = x[q], ai = y[q], br = x[q + s], bi = y[q + s]; u[q] = ar + br; v[q] = ai + bi; u[q + s] = ar - br; v[q + s] = ai - bi; } let t = x; x = u; u = t; t = y; y = v; v = t; }
  if (x !== re) { re.set(x); im.set(y); }
  if (inverse) { const k = 1 / N; for (let i = 0; i < N; i++) { re[i] *= k; im[i] *= k; } }
}
A.fft = fft;

/* ───────────────────────── noise material ───────────────────────── */
// Seamless loops of band-limited Gaussian noise (2/3-octave bands, RMS 1). Everything "airy, fiery, rumbling" is a sum of
// these with an individual, irregular envelope per band — that gives frequency-dependent decay for free.
const BF = [22, 35, 55, 88, 140, 220, 350, 550, 880, 1400, 2200, 3500, 5600, 9000, 14000], NB = BF.length, NL = 1 << 18, MASK = NL - 1;
let bankCache = null;
function bank() {
  if (bankCache) return bankCache; const r = rng(90210), out = [], lr = Math.log(1.6);
  for (let b = 0; b < NB; b += 2) {
    const re = new Float64Array(NL), im = new Float64Array(NL);
    for (let j = 0; j < 2 && b + j < NB; j++) {
      const f0 = BF[b + j], k0 = Math.max(1, Math.floor(f0 / 1.6 * NL / SR)), k1 = Math.min(NL / 2 - 1, Math.ceil(f0 * 1.6 * NL / SR));
      for (let k = k0; k <= k1; k++) { const d = Math.log(k * SR / NL / f0) / lr; if (Math.abs(d) >= 1) continue; const a = Math.cos(d * Math.PI / 2) * Math.sqrt(-Math.log(1 - r() * 0.99999)), ph = TAU * r(), cr = a * Math.cos(ph), ci = a * Math.sin(ph);
        // two real signals share one complex transform: spectrum = X1 + i·X2 with both Hermitian
        if (j === 0) { re[k] += cr; im[k] += ci; re[NL - k] += cr; im[NL - k] -= ci; } else { re[k] -= ci; im[k] += cr; re[NL - k] += ci; im[NL - k] += cr; } }
    }
    fft(re, im, true);
    for (let j = 0; j < 2 && b + j < NB; j++) { const x = j ? im : re, w = buf(NL); let e = 0; for (let i = 0; i < NL; i++) e += x[i] * x[i]; const g = 1 / Math.sqrt(e / NL || 1); for (let i = 0; i < NL; i++) w[i] = x[i] * g; out.push(w); }
  }
  return bankCache = out;
}
// Add Σ_b g_b(t)·band_b. G[b] = null | number | control array. Stereo is mid/side (mono sum never combs), bass stays mono.
function bandSum(L, R, n, G, r, width = 1) {
  const B = bank();
  for (let b = 0; b < NB; b++) {
    const g = G[b], a = (r() * NL) | 0, c = (r() * NL) | 0; if (!g) continue; const W = B[b], arr = typeof g === 'number' ? null : g;
    const s = R ? (BF[b] < 100 ? 0 : width * Math.min(0.66, 0.2 + 0.085 * (b - 3))) : 0, m = Math.sqrt(1 - s * s);
    for (let i = 0, h = 0; i < n; h++) {
      const e = Math.min(n, i + HOP); let g0 = arr ? arr[h] : g; const dg = arr ? (arr[h + 1] - g0) / HOP : 0; if (Math.abs(g0) < 1e-7 && Math.abs(dg) < 1e-9) { i = e; continue; }
      if (!R) for (; i < e; i++) { L[i] += W[(a + i) & MASK] * g0; g0 += dg; }
      else if (!s) for (; i < e; i++) { const x = W[(a + i) & MASK] * g0; L[i] += x; R[i] += x; g0 += dg; }
      else for (; i < e; i++) { const x = W[(a + i) & MASK] * m * g0, y = W[(c + i) & MASK] * s * g0; L[i] += x + y; R[i] += x - y; g0 += dg; }
    }
  }
}
// log-normal turbulence: irregular multiplicative modulation, mean ≈ 1
const turb = (n, rate, sigma, r) => { const c = cnoise(n, rate, r), k = -sigma * sigma / 2; for (let i = 0; i < c.length; i++) c[i] = Math.exp(sigma * Math.min(1.9, c[i]) + k); return c; };

/* ───────────────────────── filters ───────────────────────── */
function onePoleLP(x, n, fc) { const a = 1 - Math.exp(-TAU * Math.min(fc, SR * 0.45) / SR); let z = 0; for (let i = 0; i < n; i++) { z += a * (x[i] - z); x[i] = z; } }
function onePoleHP(x, n, fc) { const a = 1 - Math.exp(-TAU * fc / SR); let z = 0; for (let i = 0; i < n; i++) { z += a * (x[i] - z); x[i] -= z; } }
// state-variable filter with moving cutoff. fc = number | control array. mode: 'lp'|'hp'|'bp'(peak gain 1)|'peak'(x + g·bp)
function svf(x, n, fc, Q, mode, g = 1, dst = x) {
  let s1 = 0, s2 = 0; const k = 1 / Q, arr = typeof fc === 'number' ? null : fc;
  for (let i = 0, h = 0; i < n; h++) {
    const e = Math.min(n, i + HOP), f = clamp(arr ? arr[h] : fc, 5, SR * 0.46), w = Math.tan(Math.PI * f / SR), a1 = 1 / (1 + w * (w + k)), a2 = w * a1, a3 = w * a2;
    if (mode === 'lp') for (; i < e; i++) { const v3 = x[i] - s2, v1 = a1 * s1 + a2 * v3, v2 = s2 + a2 * s1 + a3 * v3; s1 = 2 * v1 - s1; s2 = 2 * v2 - s2; dst[i] = v2; }
    else if (mode === 'hp') for (; i < e; i++) { const y = x[i], v3 = y - s2, v1 = a1 * s1 + a2 * v3, v2 = s2 + a2 * s1 + a3 * v3; s1 = 2 * v1 - s1; s2 = 2 * v2 - s2; dst[i] = y - k * v1 - v2; }
    else if (mode === 'bp') for (; i < e; i++) { const v3 = x[i] - s2, v1 = a1 * s1 + a2 * v3, v2 = s2 + a2 * s1 + a3 * v3; s1 = 2 * v1 - s1; s2 = 2 * v2 - s2; dst[i] = k * v1; }
    else for (; i < e; i++) { const y = x[i], v3 = y - s2, v1 = a1 * s1 + a2 * v3, v2 = s2 + a2 * s1 + a3 * v3; s1 = 2 * v1 - s1; s2 = 2 * v2 - s2; dst[i] = y + g * k * v1; }
  }
}
const mulCtl = (x, n, c) => { for (let i = 0, h = 0; i < n; h++) { const e = Math.min(n, i + HOP); let g = c[h]; const d = (c[h + 1] - g) / HOP; for (; i < e; i++) { x[i] *= g; g += d; } } };
const addTo = (d, x, n, g = 1, at = 0) => { const m = Math.min(n, d.length - at); for (let i = Math.max(0, -at); i < m; i++) d[at + i] += x[i] * g; };
const drive = (x, n, d, post = 1) => { if (typeof d === 'number') { for (let i = 0; i < n; i++) x[i] = sat(x[i] * d) * post; } else for (let i = 0, h = 0; i < n; h++) { const e = Math.min(n, i + HOP), g = d[h]; for (; i < e; i++) x[i] = sat(x[i] * g) * post; } };
// scale a stereo pair so that its RMS between t0 and t1 seconds is `rms` — keeps the following saturator in its musical range
const setRms = (L, R, t0, t1, rms) => { const a = S(t0), b = Math.min(L.length, S(t1)); let e = 1e-12; for (let i = a; i < b; i++) e += L[i] * L[i] + R[i] * R[i]; const g = rms / Math.sqrt(e / (2 * (b - a))); for (let i = 0; i < L.length; i++) { L[i] *= g; R[i] *= g; } };
const punch = (L, R, n, a, tau, t0 = 0) => { const c = ctl(n, t => t < t0 ? 1 : 1 + a * Math.exp(-(t - t0) / tau)); mulCtl(L, n, c); mulCtl(R, n, c); };
// broad presence lift: the 0.4–3 kHz "crunch" that lets a big sound read on small speakers
const crunch = (L, R, n, g = 1.4) => { for (const x of [L, R]) { svf(x, n, 720, 0.45, 'peak', g); svf(x, n, 2300, 0.6, 'peak', g * 0.6); } };
const fade = (x, n, a, b) => { const na = Math.min(n, S(a)), nb = Math.min(n, S(b)); for (let i = 0; i < na; i++) x[i] *= 0.5 - 0.5 * Math.cos(Math.PI * i / na); for (let i = 0; i < nb; i++) x[n - 1 - i] *= 0.5 - 0.5 * Math.cos(Math.PI * i / nb); };

/* ───────────────────────── tonal building blocks ───────────────────────── */
// One wandering partial: frequency & amplitude at control rate, rotation recursion inside a hop. L/R gains.
function partial(L, R, n, freq, amp, gL, gR, ph = 0) {
  const fa = typeof freq === 'number' ? null : freq, k = TAU / SR;
  for (let i = 0, h = 0; i < n; h++) {
    const e = Math.min(n, i + HOP), f = fa ? 0.5 * (fa[h] + fa[h + 1]) : freq, w = f * k; let a = amp[h]; const da = (amp[h + 1] - a) / HOP;
    if ((a < 1e-6 && da <= 0) || f > SR * 0.45) { ph = (ph + w * HOP) % TAU; i = e; continue; }
    const cw = Math.cos(w), sw = Math.sin(w); let c = Math.cos(ph), s = Math.sin(ph);
    if (R) for (; i < e; i++) { const y = s * a; L[i] += y * gL; R[i] += y * gR; const t = c * cw - s * sw; s = s * cw + c * sw; c = t; a += da; }
    else for (; i < e; i++) { L[i] += s * a * gL; const t = c * cw - s * sw; s = s * cw + c * sw; c = t; a += da; }
    ph = (ph + w * HOP) % TAU;
  }
}
// "Machine" partial: narrow-band noise around f(t) rather than a sine — random walk in pitch plus Rayleigh-like fading.
function machine(L, R, n, f, amp, r, { bw = 1.5, depth = 0.7, gL = 0.707, gR = 0.707 } = {}) {
  const m = nCtl(n), a = cnoise(n, bw, r), b = cnoise(n, bw, r), j = cnoise(n, bw * 2.2, r), F = new Float32Array(m), G = new Float32Array(m), fa = typeof f === 'number', aa = typeof amp === 'number';
  for (let i = 0; i < m; i++) { F[i] = (fa ? f : f[i]) + bw * 0.55 * j[i]; const fd = Math.sqrt((a[i] * a[i] + b[i] * b[i]) * 0.5); G[i] = (aa ? amp : amp[i]) * (1 - depth + depth * fd); }
  partial(L, R, n, F, G, gL, gR, r() * TAU);
}
// Bank of decaying resonators driven by `exc` (length m). list = [{f, t60, a, pan?}] ; a = peak amplitude for a unit impulse.
function modes(L, R, n, exc, m, list) {
  for (const q of list) {
    if (q.f > SR * 0.45 || q.f < 12) continue; const w = TAU * q.f / SR, rr = Math.pow(0.001, 1 / (q.t60 * SR)), b1 = 2 * rr * Math.cos(w), b2 = -rr * rr, g = q.a * Math.sin(w), N = Math.min(n, m + S(q.t60 * 1.35)); let y1 = 0, y2 = 0;
    const p = q.pan || 0, gl = R ? Math.cos((p + 1) * Math.PI / 4) * 1.414 : 1, gr = R ? Math.sin((p + 1) * Math.PI / 4) * 1.414 : 0, M = Math.min(m, N);
    if (R) { for (let i = 0; i < M; i++) { const y = g * exc[i] + b1 * y1 + b2 * y2; y2 = y1; y1 = y; L[i] += y * gl; R[i] += y * gr; } for (let i = M; i < N; i++) { const y = b1 * y1 + b2 * y2; y2 = y1; y1 = y; L[i] += y * gl; R[i] += y * gr; } }
    else { for (let i = 0; i < M; i++) { const y = g * exc[i] + b1 * y1 + b2 * y2; y2 = y1; y1 = y; L[i] += y; } for (let i = M; i < N; i++) { const y = b1 * y1 + b2 * y2; y2 = y1; y1 = y; L[i] += y; } }
  }
}
// Steel-plate-like mode set: roughly constant modal density, heavier damping towards high frequencies, close pairs that beat.
function plate(r, { lo = 90, hi = 5000, n = 40, t60 = 1, tilt = 0.6, damp = 0.55, spread = 0.7 }) {
  const out = []; for (let i = 0; i < n; i++) { const u = (i + r() * 0.9) / n, f = lo * Math.pow(hi / lo, 0.35 * u * u + 0.65 * u) * (1 + 0.04 * gauss(r)), a = Math.pow(lo / f, tilt) * (0.25 + 0.75 * r()) * (r() < 0.5 ? -1 : 1), t = t60 * Math.pow(lo / f, damp) * (0.55 + 0.9 * r()), pan = (r() * 2 - 1) * spread * smooth(80, 500, f);
    out.push({ f, t60: t, a, pan }); if (r() < 0.35) out.push({ f: f * (1 + 0.003 + 0.009 * r()), t60: t * 0.8, a: a * 0.7, pan: -pan }); } return out;
}
// Impact excitation: hard contact of a few hundred µs plus a short noise tail
const strike = (r, ms, noise = 0.6) => { const n = S(ms / 1000) + 8, x = buf(n); for (let i = 0; i < n; i++) { const u = i / n; x[i] = (Math.sin(Math.PI * Math.min(1, u * 1.6)) * (1 - noise) + (r() * 2 - 1) * noise) * Math.exp(-3.5 * u); } let e = 0; for (const v of x) e += v * v; const g = 1 / Math.sqrt(e); for (let i = 0; i < n; i++) x[i] *= g; return x; };
// Blast pressure pulse (Friedlander wave): instant rise, decay, long negative phase
function friedlander(x, at, T, a) { const n = Math.min(x.length - at, S(T * 7)), up = Math.max(2, S(0.00008)); for (let i = 0; i < n; i++) { const u = i / (T * SR); x[at + i] += a * (1 - u) * Math.exp(-1.15 * u) * Math.min(1, i / up); } }
// Broadband crack: noise with a fast + slower decay, brightness set by hp/lp
function crack(L, R, at, ms, a, r, { hp = 400, lp = 15000, width = 0.35 } = {}) {
  const n = Math.min(L.length - at, S(ms * 0.007)); if (n <= 0) return; const x = buf(n), y = buf(n), t1 = ms * 0.001 * SR, up = Math.max(3, S(0.0001));
  for (let i = 0; i < n; i++) { const e = (0.75 * Math.exp(-i / (t1 * 0.35)) + 0.25 * Math.exp(-i / (t1 * 1.3))) * Math.min(1, i / up); x[i] = (r() * 2 - 1) * e; y[i] = (r() * 2 - 1) * e * width; }
  svf(x, n, hp, 0.7, 'hp'); svf(x, n, lp, 0.6, 'lp'); svf(y, n, hp * 1.5, 0.7, 'hp'); svf(y, n, lp, 0.6, 'lp'); for (let i = 0; i < n; i++) { L[at + i] += a * (x[i] + y[i]); if (R) R[at + i] += a * (x[i] - y[i]); }
}
// Sub "thump": sine whose pitch falls f0→f1, driven a little so small speakers still hear it
function sub(L, R, at, { f0 = 90, f1 = 28, tau = 0.12, atk = 0.006, dec = 0.5, a = 1, drv = 1.6, r }) {
  const n = Math.min(L.length - at, S(dec * 7)); let ph = r ? r() * 0.4 : 0; const k = TAU / SR, ka = 1 / (atk * SR), kt = Math.exp(-1 / (tau * SR)), kd = Math.exp(-1 / (dec * SR)); let df = f0 - f1, e = 1; const nf = Math.min(n, S(0.05));
  for (let i = 0; i < n; i++) { ph += (f1 + df) * k; df *= kt; e *= kd; const env = e * (1 - Math.exp(-i * ka * 3)) * (i > n - nf ? (n - i) / nf : 1), y = sat(Math.sin(ph) * drv * (0.4 + 0.6 * env) * 1.2) * env * a; L[at + i] += y; if (R) R[at + i] += y; }
}
// Dispersive impulse: what a struck steel guy-wire does — bending waves at high frequency arrive first, low ones trail behind,
// and every reflection from the far end is more smeared. D = delay (s) of 1 kHz. This is the core of all energy weapons here.
function wire(len, { D = 0.02, refl = 3, loss = 0.5, lo = 120, hi = 12000, tilt = 0.5, rough = 1, r }) {
  let N = 1024; while (N < len * 1.05) N <<= 1; const re = new Float64Array(N), im = new Float64Array(N), df = SR / N, kMax = Math.min(N / 2 - 1, Math.floor(hi * 1.3 / df)), kr = Math.sqrt(1000), t0 = D * kr / Math.sqrt(hi) - 0.0015;
  // slightly irregular magnitude (1/8-octave grain) so that no two shots have the same colour
  const col = Array.from({ length: 96 }, () => 1 + 0.55 * rough * gauss(r)), jit = Array.from({ length: refl }, (_, j) => (2 * j + 1) * (1 + 0.05 * gauss(r) * (j ? 1 : 0)));
  for (let k = Math.max(1, Math.floor(lo * 0.5 / df)); k <= kMax; k++) {
    const f = k * df, o = Math.log2(f / 20) * 8, oi = Math.min(94, Math.max(0, Math.floor(o))), cu = o - oi, c = Math.max(0.1, lerp(col[oi], col[oi + 1], smooth(0, 1, cu))), A0 = c * Math.pow(f / 1000, -tilt) * smooth(lo * 0.5, lo, f) * (1 - smooth(hi * 0.7, hi * 1.3, f)), ph0 = 2 * TAU * D * kr * Math.sqrt(f); let sr = 0, si = 0;
    for (let j = 0; j < refl; j++) { const a = Math.pow(loss, j) * Math.exp(-j * f / 9000), p = -ph0 * jit[j] + TAU * f * t0; sr += a * Math.cos(p); si += a * Math.sin(p); }
    re[k] = A0 * sr; im[k] = A0 * si; re[N - k] = re[k]; im[N - k] = -im[k];
  }
  fft(re, im, true); const x = buf(len); let pk = 1e-9; for (let i = 0; i < len; i++) { x[i] = re[i]; pk = Math.max(pk, Math.abs(re[i])); } for (let i = 0; i < len; i++) x[i] /= pk; fade(x, len, 0, 0.03); return x;
}

/* ───────────────────────── grains ───────────────────────── */
// Tables of tiny sounds that get scattered by the hundred: dry cracks, electric snaps, stones, metal ticks.
const grainCache = {};
function grains(kind) {
  if (grainCache[kind]) return grainCache[kind]; const r = rng(strHash(kind) + 11), out = [], N = { crack: 48, spark: 32, rock: 28, tick: 28, shard: 24 }[kind];
  for (let g = 0; g < N; g++) {
    let x;
    if (kind === 'crack') { const ms = logRange(r, 0.6, 9), n = S(ms * 0.006) + 32; x = buf(n); for (let i = 0; i < n; i++) x[i] = (r() * 2 - 1) * Math.exp(-i / (ms * 0.001 * SR)); svf(x, n, logRange(r, 500, 6500), range(r, 0.6, 1.8), 'bp'); }
    else if (kind === 'spark') { const n = S(range(r, 0.002, 0.007)); x = buf(n); const f = logRange(r, 1800, 9000), d = range(r, 0.0002, 0.0012) * SR; for (let i = 0; i < n; i++) x[i] = Math.sin(TAU * f * i / SR + 2 * r()) * Math.exp(-i / d) + (i < 3 ? 1.2 : 0); }
    else { const metal = kind !== 'rock', n = S(metal ? range(r, 0.12, 0.6) : range(r, 0.03, 0.12)); x = buf(n); const e = strike(r, metal ? range(r, 0.2, 0.8) : range(r, 1, 4), 0.7), f = metal ? logRange(r, 500, 3400) : logRange(r, 130, 1300), list = [], M = metal ? 9 : 6;
      for (let i = 0; i < M; i++) { const q = f * (1 + i * range(r, 0.35, 1.15)); list.push({ f: q, a: Math.pow(0.78, i) * range(r, 0.3, 1) * Math.exp(-q / 6500), t60: (metal ? range(r, 0.05, 0.45) * (kind === 'shard' ? 1.3 : 0.6) : range(r, 0.012, 0.06)) / (1 + i * 0.22) }); } modes(x, null, n, e, e.length, list); if (!metal) for (let i = 0; i < e.length; i++) x[i] += e[i] * 0.25; fade(x, n, 0, 0.01); }
    onePoleHP(x, x.length, 60); let p = 1e-9; for (const v of x) p = Math.max(p, Math.abs(v)); for (let i = 0; i < x.length; i++) x[i] /= p; const nf = Math.min(x.length, 24); for (let i = 0; i < nf; i++) x[x.length - 1 - i] *= i / nf; out.push(x);
  }
  return grainCache[kind] = out;
}
// Poisson process of grains. rate & amp: number | control array. heavy = exponent of the size distribution (bigger = sparser big ones)
function scatter(L, R, n, kind, rate, amp, r, { heavy = 3, lo = 0.6, hi = 1.6, spread = 0.8, pan = 0, t0 = 0 } = {}) {
  const P = grains(kind), ra = typeof rate === 'number', aa = typeof amp === 'number'; let t = t0 * SR;
  for (let guard = 0; guard < 60000; guard++) {
    const h0 = Math.min(nCtl(n) - 1, (t / HOP) | 0), q = Math.max(0.02, ra ? rate : rate[h0]); const dt = -Math.log(1 - r() * 0.9999) / q * SR; if (dt > SR * 0.1 && !ra) { t += SR * 0.1; if (t >= n) break; continue; } t += dt; if (t >= n) break;
    const h = (t / HOP) | 0, g = (aa ? amp : amp[h]) * Math.pow(r(), heavy), x = P[(r() * P.length) | 0], sp = logRange(r, lo, hi), p = clamp(pan + (r() * 2 - 1) * spread, -1, 1); if (g < 1e-5) continue;
    const gl = g * Math.cos((p + 1) * Math.PI / 4), gr = g * Math.sin((p + 1) * Math.PI / 4), i0 = Math.ceil(t), m = Math.min(n - i0, Math.floor((x.length - 2) / sp)); let u = (i0 - t) * sp;
    if (R) for (let i = 0; i < m; i++) { const k = u | 0, y = x[k] + (x[k + 1] - x[k]) * (u - k); L[i0 + i] += y * gl; R[i0 + i] += y * gr; u += sp; }
    else for (let i = 0; i < m; i++) { const k = u | 0; L[i0 + i] += (x[k] + (x[k + 1] - x[k]) * (u - k)) * g; u += sp; }
  }
}

/* ───────────────────────── loudness (ITU-R BS.1770 K-weighting) ───────────────────────── */
function kCoefs() {
  const b = (f0, Q, Vh) => { const K = Math.tan(Math.PI * f0 / SR), a0 = 1 + K / Q + K * K; if (Vh) { const Vb = Math.pow(Vh, 0.4996667741545416); return [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]; } return [1, -2, 1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]; };
  return [b(1681.974450955533, 0.7071752369554196, Math.pow(10, 3.999843853973347 / 20)), b(38.13547087602444, 0.5003270373238773)];
}
// K-weighted energy per 100 ms block (sum over channels)
function kBlocks(L, R, n = L.length) {
  const [p, q] = kCoefs(), hop = Math.round(SR * 0.1), m = Math.ceil(n / hop), E = new Float64Array(m);
  for (const x of R ? [L, R] : [L, L]) { let a1 = 0, a2 = 0, b1 = 0, b2 = 0; for (let j = 0; j < m; j++) { const e = Math.min(n, (j + 1) * hop); let s = 0; for (let i = j * hop; i < e; i++) { const v = x[i] + 1e-20, y = p[0] * v + a1; a1 = p[1] * v - p[3] * y + a2; a2 = p[2] * v - p[4] * y; const z = q[0] * y + b1; b1 = q[1] * y - q[3] * z + b2; b2 = q[2] * y - q[4] * z; s += z * z; } E[j] += s / hop; } }
  return E;
}
const lufs = e => -0.691 + 10 * Math.log10(e + 1e-12);
A.loudness = (L, R) => {
  const E = kBlocks(L, R), win = (w, i) => { let s = 0, c = 0; for (let j = Math.max(0, i - w + 1); j <= i; j++) { s += E[j]; c++; } return s / w; };
  const mom = Array.from(E, (_, i) => win(4, i)), st = Array.from(E, (_, i) => win(30, i)); let g = mom.filter(e => lufs(e) > -70); const mean = a => a.reduce((x, y) => x + y, 0) / (a.length || 1); const rel = lufs(mean(g)) - 10; g = g.filter(e => lufs(e) > rel);
  const s2 = st.filter(e => lufs(e) > -70), rl = lufs(mean(s2)) - 20, s3 = s2.map(lufs).filter(x => x > rl).sort((a, b) => a - b);
  return { integrated: lufs(mean(g)), momentary: mom.map(lufs), shortTerm: st.map(lufs), range: s3.length ? s3[Math.floor(s3.length * 0.95)] - s3[Math.floor(s3.length * 0.1)] : 0 };
};
// Scale a voice so that its loudest 200 ms measure `level` LUFS: all types get a predictable level for gain = 1
function level(v, target) { const E = kBlocks(v.L, v.R); let m = 1e-12; for (let i = 0; i < E.length; i++) m = Math.max(m, (E[i] + (E[i + 1] || 0)) * 0.5); const g = dB(target - lufs(m)); for (const x of v.R ? [v.L, v.R] : [v.L]) for (let i = 0; i < x.length; i++) x[i] *= g; return v; }
const stereo = (sec) => { const n = S(sec); return { n, L: buf(n), R: buf(n), at: 0 }; };

/* ═════════════════════════ sound design: effects ═════════════════════════ */
const pools = new Map();
// One of `count` pre-rendered variations of a short sound (independent of event order, so split renders stay identical)
const pooled = (name, i, make) => { const k = name + '#' + i; let v = pools.get(k); if (!v) pools.set(k, v = make(rng(strHash(name) * 61 + i * 977 + 5))); return v; };

// Per-band envelopes of a blast: several overlapping bursts, each band with its own attack/decay/turbulence, plus a rolling low tail.
function blastEnv(n, r, { peak, lowSlope = 0.55, highSlope = 0.36, tau, tauPow = 0.42, atk = 0.004, bursts, roll = 0.16, rollTau = 1, sigma = 0.45, punch = 0.9 }) {
  const swell = turb(n, 2.6, 0.75, r), swell2 = turb(n, 5.5, 0.6, r);
  return BF.map((f, b) => {
    const oct = Math.log2(f / peak), tilt = oct < 0 ? Math.pow(2, oct * lowSlope) : Math.pow(2, -oct * highSlope), T = tau * Math.pow(clamp(f / 120, 0.3, 200), -tauPow) * range(r, 0.8, 1.25), at = atk * clamp(Math.sqrt(90 / f), 0.12, 2.5), tb = turb(n, clamp(f / 14, 3.5, 70), sigma, r), rl = roll * Math.pow(Math.min(1, 130 / f), 0.8), rT = rollTau * Math.pow(Math.min(1, 130 / f), 0.4), jit = bursts.map(() => range(r, 0.6, 1.4));
    return ctl(n, (t, i) => { let e = 0; for (let j = 0; j < bursts.length; j++) { const u = t - bursts[j][0]; if (u > 0) { const x = u / (T * (j ? 0.8 : 1)); if (x < 40) e += bursts[j][1] * (j ? jit[j] : 1 + punch * Math.exp(-u / 0.045)) * (1 - Math.exp(-u / at)) * Math.exp(-Math.pow(x, 0.8)); } } return tilt * tb[i] * (e + rl * (i < swell.length ? (f < 160 ? swell[i] : swell2[i]) : 0) * (1 - Math.exp(-t / 0.12)) * Math.exp(-t / rT)); });
  });
}
// Discrete late reflections (big structures around the source): dull, spread left/right
function slap(v, r, { n = 2, t0 = 0.05, t1 = 0.16, g = 0.3, fc = 1100 }) { const x = v.L.slice(), y = v.R.slice(); onePoleLP(x, v.n, fc); onePoleLP(y, v.n, fc); onePoleHP(x, v.n, 70); onePoleHP(y, v.n, 70); for (let i = 0; i < n; i++) { const d = S(range(r, t0, t1) * (1 + i * 0.8)), a = g * Math.pow(0.65, i), q = S(range(r, 0.002, 0.009)); addTo(v.L, i & 1 ? y : x, v.n - d, a, d); addTo(v.R, i & 1 ? x : y, v.n - d - q, a, d + q); } }
// Air being pulled in: noise and pitch rising into a hard stop, written so that it ends at sample `end`
function suck(L, R, end, sec, a, r, { f0 = 160, f1 = 3800, gap = 0.02 } = {}) {
  const n = Math.min(end, S(sec)), x = buf(n), y = buf(n), t1 = n / SR, tb = turb(n, 24, 0.35, r);
  bandSum(x, y, n, BF.map(f => f < 50 ? null : ctl(n, (t, i) => { const u = clamp(t / t1); return Math.pow(300 / Math.max(300, f), 0.25) * Math.pow(u, 1.6 + Math.log2(f / 50) * 0.3) * Math.exp(4 * (u - 1)) * tb[i]; })), r);
  const fc = ctl(n, t => f0 * Math.pow(f1 / f0, Math.pow(clamp(t / t1), 1.7))); svf(x, n, fc, 1.6, 'peak', 2.2); svf(y, n, fc, 1.6, 'peak', 2.2); fade(x, n, 0.03, Math.min(0.02, gap)); fade(y, n, 0.03, Math.min(0.02, gap));
  let e = 1e-9; const tail = S(0.08); for (let i = Math.max(0, n - tail); i < n; i++) e += x[i] * x[i] + y[i] * y[i]; a /= Math.sqrt(e / (2 * tail));   // a = RMS level reached at the end
  const g = S(gap); addTo(L, x, n, a, end - n - g); addTo(R, y, n, a, end - n - g);
}

function explosionVoice(r, s, o = {}) {
  const v = stereo(o.dur || 1.2 + 5.2 * Math.pow(s, 1.2)), { n, L, R } = v, bursts = [[0, 1]]; let t = 0;
  for (let i = 0, nb = Math.round(1 + s * 5 + r() * 2); i < nb; i++) { t += (0.025 + 0.17 * s) * (0.25 + 1.6 * r()); bursts.push([t, (0.25 + 0.5 * r()) * Math.exp(-t * (3 - 1.7 * s))]); }
  const peak = lerp(520, 170, Math.sqrt(s)) * range(r, 0.8, 1.25);
  bandSum(L, R, n, blastEnv(n, r, { peak, lowSlope: 0.5, highSlope: 0.17, tauPow: 0.36, tau: 0.075 + 0.34 * s, atk: 0.0025 + 0.012 * s, bursts, roll: 0.10 + 0.13 * s, rollTau: 0.4 + 1.5 * s }), r);
  // resonant colour of the fireball/cavity, sliding down as it expands
  for (let i = 0; i < 3; i++) { const f = logRange(r, 110, 1500) * lerp(1.4, 0.8, s), q = range(r, 1.2, 3), fc = ctl(n, t => f * (0.55 + 0.45 * Math.exp(-t / (0.15 + 0.5 * s)))), g = range(r, 0.5, 1.3); svf(L, n, fc, q, 'peak', g); svf(R, n, fc, q, 'peak', g); }
  setRms(L, R, 0, 0.12 + 0.12 * s, 0.5);
  const T = 0.003 + 0.016 * s; friedlander(L, 0, T, 1.4); friedlander(R, 0, T, 1.4); for (let i = 1; i < Math.min(4, bursts.length); i++) { const a = bursts[i][1] * 0.8, k = S(bursts[i][0]); if (k < n - 100) { friedlander(L, k, T * range(r, 0.5, 1.1), a); friedlander(R, k + 7, T * range(r, 0.5, 1.1), a); } }
  sub(L, R, 0, { f0: lerp(125, 78, s), f1: lerp(48, 25, s), tau: 0.05 + 0.16 * s, atk: 0.003 + 0.008 * s, dec: 0.1 + 0.42 * s, a: 0.4, r });
  drive(L, n, 1.35); drive(R, n, 1.35); crunch(L, R, n, 1.6); punch(L, R, n, 0.9, 0.03 + 0.05 * s);
  const lp = ctl(n, t => 2600 + 15000 * Math.exp(-t / (0.16 + 0.5 * s))); svf(L, n, lp, 0.6, 'lp'); svf(R, n, lp, 0.6, 'lp');
  crack(L, R, 0, 4 + 9 * s, 2.3, r, { hp: 450, lp: 13000 }); for (let i = 1; i < Math.min(4, bursts.length); i++) crack(L, R, S(bursts[i][0]), 4 + 7 * s, 1.1 * bursts[i][1], r, { hp: 300, lp: 8000 });
  // grit: burning crackle and torn material, density falling roughly like 1/t
  scatter(L, R, n, 'crack', ctl(n, t => 700 / (1 + t * (14 - 9 * s))), ctl(n, t => (0.34 + 0.1 * s) * Math.exp(-t / (0.25 + 1.1 * s))), r, { heavy: 3.5, lo: 0.35, hi: 1.4 });
  if (s > 0.25) scatter(L, R, n, 'rock', ctl(n, t => 60 * s * smooth(0.05, 0.3, t) / (1 + 3 * t)), ctl(n, t => 0.22 * Math.exp(-t / (0.3 + s))), r, { heavy: 2.5, lo: 0.5, hi: 1.3 });
  slap(v, r, { n: 2 + (s > 0.5), t0: 0.04 + 0.05 * s, t1: 0.12 + 0.2 * s, g: 0.26 }); fade(L, n, 0, 0.35); fade(R, n, 0, 0.35); return level(v, -14);
}

function reactorVoice(r, s) {
  const pre = 0.75, e = explosionVoice(r, 1, { dur: 9 }), v = stereo(pre + 9), at = v.at = S(pre), { n, L, R } = v; addTo(L, e.L, e.n, 1.5, at); addTo(R, e.R, e.n, 1.5, at);
  const e2 = explosionVoice(r, 0.75), d = S(range(r, 0.16, 0.26)); addTo(L, e2.L, e2.n, 0.7, at + d); addTo(R, e2.R, e2.n, 0.7, at + d);
  suck(L, R, at, pre, 0.10, r, { f0: 120, f1: 3200, gap: 0.045 });
  // the core spinning down: a cluster of heavy tones collapsing in pitch, buried in the roar
  const m = n - at, x = buf(m), y = buf(m); for (const q of [1, 1.41, 1.93, 2.72, 3.66]) machine(x, y, m, ctl(m, t => q * (34 + 118 * Math.exp(-t / 0.9))), ctl(m, t => 0.16 / q * smooth(0, 0.06, t) * Math.exp(-t / 1.5)), r, { bw: 7, depth: 0.8, gL: 0.5 + r() * 0.4, gR: 0.5 + r() * 0.4 });
  drive(x, m, 1.8, 0.6); drive(y, m, 1.8, 0.6); addTo(L, x, m, 1, at); addTo(R, y, m, 1, at);
  sub(L, R, at, { f0: 86, f1: 27, tau: 0.42, atk: 0.01, dec: 1.05, a: 0.34, drv: 2.4, r }); crunch(L, R, n, 1.1); crack(L, R, at, 16, 2.6, r, { hp: 240, lp: 13000, width: 0.7 }); scatter(L, R, n, 'shard', ctl(n, t => t < pre + 0.25 ? 0.02 : 26 / (1 + 1.2 * (t - pre))), ctl(n, t => 0.07 * Math.exp(-Math.max(0, t - pre) / 2.5)), r, { heavy: 2.5, lo: 0.4, hi: 1.2, t0: pre });
  fade(L, n, 0.02, 1.5); fade(R, n, 0.02, 1.5); return level(v, -9);
}

function turretVoice(r, s) {
  const v = stereo(1.7 + 1.9 * s), { n, L, R } = v, w = S(0.45 + 0.5 * s);
  bandSum(L, R, n, blastEnv(n, r, { peak: lerp(330, 150, s), highSlope: 0.26, tau: 0.05 + 0.15 * s, atk: 0.002, bursts: [[0, 1], [range(r, 0.03, 0.06), 0.45], [range(r, 0.09, 0.16), 0.22]], roll: 0.09, rollTau: 0.35 + 0.6 * s }), r);
  setRms(L, R, 0, 0.1, 0.36);
  friedlander(L, 0, 0.004 + 0.011 * s, 1.5); friedlander(R, 0, 0.004 + 0.011 * s, 1.5);
  sub(L, R, 0, { f0: lerp(150, 98, s), f1: lerp(52, 31, s), tau: 0.05 + 0.08 * s, atk: 0.003, dec: 0.08 + 0.17 * s, a: 0.5, drv: 2.4, r }); drive(L, n, 2.1); drive(R, n, 2.1); crunch(L, R, n, 2); punch(L, R, n, 1.5, 0.035);
  // the discharge itself: dispersive snap, mid + decorrelated side, slightly overdriven
  const D = (0.009 + 0.021 * s) * range(r, 0.85, 1.2), o = { D, refl: 4, loss: 0.5, lo: 95, hi: lerp(10500, 7500, s), tilt: 0.1, r }, a = wire(w, o), b = wire(w, { ...o, D: D * 1.07 }); for (let i = 0; i < w; i++) { const m = sat(a[i] * 3) * 1.75, d = sat(b[i] * 2) * 0.65; L[i] += m + d; R[i] += m - d; }
  crack(L, R, 0, 5 + 6 * s, 4, r, { hp: 500, lp: 12500 }); scatter(L, R, n, 'spark', ctl(n, t => 900 * Math.exp(-t / 0.06) + 0.02), 0.45, r, { heavy: 2 });
  // breech slam, then the recoil carriage running back into its stop
  const e = strike(r, 1.2 + 1.6 * s, 0.6), P = plate(r, { lo: lerp(130, 58, s), hi: 3000, n: 34, t60: 0.55 + 0.75 * s, tilt: 0.5, spread: 0.5 }); for (const q of P) q.a *= 0.5; const mL = buf(n), mR = buf(n), k = S(0.006); modes(mL, mR, n - k, e, e.length, P); addTo(L, mL, n - k, 1, k); addTo(R, mR, n - k, 1, k);
  const t2 = S(range(r, 0.2, 0.34) + 0.12 * s); mL.fill(0); mR.fill(0); modes(mL, mR, n - t2, strike(r, 3, 0.8), S(0.003), plate(r, { lo: lerp(210, 110, s), hi: 2600, n: 16, t60: 0.3, tilt: 0.7 })); addTo(L, mL, n - t2, 0.16, t2); addTo(R, mR, n - t2, 0.16, t2);
  bandSum(L, R, n, BF.map(f => f > 700 && f < 8000 ? ctl(n, t => 0.03 * Math.pow(900 / f, 0.4) * smooth(0.09, 0.15, t) * Math.exp(-Math.max(0, t - 0.15) / (0.09 + 0.07 * s))) : null), r);
  slap(v, r, { n: 2, t0: 0.05, t1: 0.17 + 0.1 * s, g: 0.24, fc: 1500 }); fade(L, n, 0, 0.3); fade(R, n, 0, 0.3); return level(v, -12.5);
}

function cannonVoice(r, kind) {
  const K = kind === 'shrike', v = stereo(0.62), { n, L, R } = v;
  bandSum(L, R, n, blastEnv(n, r, { peak: K ? 210 : 320, highSlope: 0.3, tau: K ? 0.034 : 0.026, atk: 0.0012, bursts: [[0, 1], [0.021, 0.3]], roll: 0.03, rollTau: 0.12 }), r); setRms(L, R, 0, 0.03, 0.4);
  friedlander(L, 0, K ? 0.004 : 0.0028, 1.3); friedlander(R, 0, K ? 0.004 : 0.0028, 1.3); sub(L, R, 0, { f0: K ? 135 : 170, f1: K ? 48 : 62, tau: 0.025, atk: 0.002, dec: K ? 0.055 : 0.042, a: 0.5, r }); drive(L, n, K ? 2.6 : 2); drive(R, n, K ? 2.6 : 2);
  const w = S(0.3), D = (K ? 0.0095 : 0.0062) * range(r, 0.92, 1.1), a = wire(w, { D, refl: 3, loss: 0.42, lo: K ? 130 : 200, hi: K ? 8000 : 11000, tilt: 0.15, r }); for (let i = 0; i < w; i++) { const m = sat(a[i] * (K ? 3.2 : 2.2)) * 0.95; L[i] += m; R[i] += m; }
  crack(L, R, 0, 1.6, 0.75, r, { hp: 1200 }); const e = strike(r, 0.5, 0.6), P = plate(r, { lo: K ? 260 : 380, hi: 5200, n: 16, t60: 0.1, tilt: 0.3, spread: 0.5 }); for (const q of P) q.a *= 0.35; modes(L, R, n, e, e.length, P);   // action cycling
  fade(L, n, 0, 0.1); fade(R, n, 0, 0.1); return level(v, -20);
}

function boltVoice(r) {
  const v = stereo(0.75), { n } = v, at = v.at = S(0.16), x = v.L, w = range(r, 0.010, 0.022), y = buf(n); v.R = null;
  bandSum(x, null, n, BF.map(f => f < 300 ? null : ctl(n, t => { const u = (t - 0.16) / w; return Math.pow(f / 1500, -0.2) * (u < 0 ? Math.exp(u * 1.4) : Math.exp(-u * 0.75)); })), r);
  svf(x, n, ctl(n, t => 700 + 3800 / (1 + Math.exp((t - 0.17) / 0.03))), 1.3, 'bp'); for (let i = 0; i < n; i++) x[i] *= 0.42;
  const m = S(0.5), a = wire(m, { D: range(r, 0.011, 0.024), refl: 3, loss: 0.55, lo: 170, hi: range(r, 6500, 10000), tilt: 0.05, r }); addTo(x, a, m, 1.5, at - S(0.004)); friedlander(y, at, 0.0025, 0.35); addTo(x, y, n); drive(x, n, 1.5); fade(x, n, 0.02, 0.15); return level(v, -25);
}

function hitVoice(r, s) {
  const v = stereo(1.5 + 1.9 * s), { n, L, R } = v, exc = buf(S(0.12)), e = strike(r, 0.7 + 2.2 * s, 0.65); addTo(exc, e, e.length); addTo(exc, e, e.length, range(r, 0.3, 0.55), S(range(r, 0.018, 0.05))); addTo(exc, e, e.length, range(r, 0.1, 0.3), S(range(r, 0.055, 0.1)));
  const P = plate(r, { lo: lerp(210, 88, s), hi: 6000, n: 30, t60: 1 + 1.1 * s, tilt: 0.28, damp: 0.42, spread: 0.6 }); for (const q of P) q.a *= 0.6; modes(L, R, n, exc, exc.length, P); drive(L, n, 1.3); drive(R, n, 1.3);
  const x = buf(n), y = buf(n); bandSum(x, y, n, blastEnv(n, r, { peak: lerp(480, 210, s), highSlope: 0.2, tau: 0.022 + 0.06 * s, atk: 0.0015, bursts: [[0, 1], [range(r, 0.02, 0.05), 0.5], [range(r, 0.08, 0.14), 0.25]], roll: 0.05, rollTau: 0.3 }), r); friedlander(x, 0, 0.002 + 0.006 * s, 2); friedlander(y, 0, 0.002 + 0.006 * s, 2); for (let i = 0; i < n; i++) { L[i] += sat(x[i]) * 0.6; R[i] += sat(y[i]) * 0.6; }
  sub(L, R, 0, { f0: lerp(150, 105, s), f1: lerp(55, 36, s), tau: 0.04, atk: 0.002, dec: 0.06 + 0.11 * s, a: 0.42, r }); crack(L, R, 0, 2 + 3 * s, 1.5, r, { hp: 900, lp: 16000 });
  scatter(L, R, n, 'spark', ctl(n, t => 420 * Math.exp(-t / 0.14) + 0.02), ctl(n, t => 0.2 * Math.exp(-t / 0.3)), r, { heavy: 2.5 });
  scatter(L, R, n, 'shard', ctl(n, t => 34 * smooth(0.05, 0.2, t) * Math.exp(-t / (0.35 + 0.4 * s)) + 0.02), 0.13, r, { heavy: 1.8, lo: 0.5, hi: 1.8, spread: 1 }); fade(L, n, 0, 0.25); fade(R, n, 0, 0.25); return level(v, -17);
}

// Stick–slip friction: surfaces stick, load up, slip. Slow slips = creak, fast = groan/screech. When the motion "locks" the
// slips are almost periodic (a clear, bending pitch); now and then it loses lock and breaks up into chatter.
function stickSlip(L, R, at, n, f, amp, list, r, jitter = 0.09, hard = 0.0008) {
  const exc = buf(n), end = n - S(0.02), tail = S(hard * 3), lock = cnoise(n, 2.4, r); let t = 0, odd = 0;
  while (t < end) { const h = (t / HOP) | 0, fr = Math.max(4, f[h]), j = jitter * lerp(0.12, 1, smooth(0.35, 1.3, lock[h])), dt = SR / fr * (1 + j * gauss(r)); t += Math.max(12, dt); const k = t | 0; if (k >= end) break; odd ^= 1;
    const w = t - k, a = amp[h] * (1 + 4 * j * (r() - 0.5)) * (odd ? 1 : 1 - 0.35 * smooth(-0.2, -1.2, lock[h])) * (r() < 0.03 ? 1.6 : 1), m = Math.min(tail, n - k); for (let i = 0; i < m; i++) exc[k + i] += a * ((r() * 2 - 1) * 0.3 * Math.exp(-i / (hard * 0.4 * SR)) + Math.exp(-i / (hard * SR))) * Math.min(1, (i + 1 - w) / 3); }
  onePoleHP(exc, n, 45); const m = Math.min(L.length - at, n + S(1)); modes(L.subarray(at, at + m), R.subarray(at, at + m), m, exc, n, list);
}
// Hull tearing: a sequence of phrases, each ringing its own set of beams.
const GROAN = {   //  start pitch, end pitch, length, modes, jitter, contact hardness, level
  wail:    { f0: [88, 150], f1: [170, 410], len: [1.2, 2.8], P: { lo: [120, 230], hi: 3600, n: 15, t60: 0.45, tilt: 0.5, damp: 0.5 }, j: 0.05, hard: 0.0009, g: 0.24 },
  moan:    { f0: [36, 58], f1: [62, 118], len: [1.3, 2.8], P: { lo: [62, 110], hi: 1900, n: 16, t60: 0.6, tilt: 0.6, damp: 0.6 }, j: 0.07, hard: 0.0016, g: 0.26 },
  creak:   { f0: [9, 20], f1: [26, 70], len: [0.6, 1.6], P: { lo: [150, 330], hi: 4200, n: 15, t60: 0.14, tilt: 0.35, damp: 0.4 }, j: 0.16, hard: 0.0005, g: 0.14 },
  screech: { f0: [240, 420], f1: [520, 1250], len: [0.4, 1.3], P: { lo: [500, 900], hi: 7000, n: 13, t60: 0.2, tilt: 0.25, damp: 0.3 }, j: 0.035, hard: 0.00025, g: 0.09 },
};
function groanVoice(r, dur, weight = 0.6) {
  const v = stereo(dur + 1.6), { n, L, R } = v; let t = 0, k = 0, last = '';
  while (t < dur - 0.25) {
    let kind = k === 0 ? (weight > 0.45 ? 'wail' : 'creak') : pick(r, weight > 0.45 ? ['creak', 'wail', 'moan', 'screech', 'wail', 'moan'] : ['creak', 'wail', 'screech', 'creak']); if (kind === last) kind = pick(r, ['creak', 'moan', 'wail']); last = kind; k++;
    const G = GROAN[kind], len = Math.min(dur - t, range(r, ...G.len)), m = S(len), at = S(t), up = r() < 0.62, ctr = range(r, 0.22, 0.7), nz = cnoise(m, 2.6, r), nz2 = cnoise(m, 9, r), pw = Math.log(0.5) / Math.log(ctr), bell = ctl(m, (q, i) => Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(clamp(q / len), pw))), 0.85) * (0.8 + 0.2 * nz2[i])), pan = range(r, -0.55, 0.55), f0 = range(r, ...G.f0), f1 = range(r, ...G.f1), hook = range(r, 0.7, 1);
    // pitch follows the load: climbs (or sags) along a curve, overshoots, sometimes lets go at the end
    const f = ctl(m, (q, i) => { const u = clamp(q / len), w = up ? smooth(0, hook, u) - 0.35 * smooth(hook, 1, u) * (1 - hook) * 3 : 1 - smooth(0, 1, u); return f0 * Math.pow(f1 / f0, w) * (1 + 0.035 * nz[i] + 0.008 * nz2[i]); });
    const P = plate(r, { ...G.P, lo: range(r, ...G.P.lo), spread: 0.3 }); for (const q of P) q.pan = clamp(q.pan + pan, -1, 1); { const M = m + S(1), x = buf(M), y = buf(M); stickSlip(x, y, 0, m, f, bell, P, r, G.j, G.hard); setRms(x, y, 0, len, G.g * range(r, 0.6, 1.1)); addTo(L, x, Math.min(M, n - at), 1, at); addTo(R, y, Math.min(M, n - at), 1, at); }
    if (r() < 0.7) { const x = buf(m), y = buf(m), gate = turb(m, 38, 1.1, r); bandSum(x, y, m, BF.map(q => q < 800 || q > 9500 ? null : ctl(m, (_, i) => 0.007 * bell[i] * gate[i] * Math.pow(1000 / q, 0.3))), r); addTo(L, x, m, 1, at); addTo(R, y, m, 1, at); scatter(L.subarray(at, at + m), R.subarray(at, at + m), m, 'crack', ctl(m, (_, i) => 3 + 60 * bell[i] * gate[i]), 0.2, r, { heavy: 3, lo: 0.4, hi: 1.2, pan, spread: 0.3 }); }   // tearing fibres riding on the load
    if (weight > 0.5 && r() < 0.5) { const x = clankVoice(r, 0.8), a = range(r, 0.15, 0.5), q = S(t + len * range(r, 0.7, 1)); addTo(L, x.L, x.n, a, q); addTo(R, x.R, x.n, a, q); }   // a member lets go
    t += len * (kind === 'moan' ? range(r, 0.6, 1) : range(r, 0.7, 1.25));
  }
  drive(L, n, 2.6, 0.7); drive(R, n, 2.6, 0.7); crunch(L, R, n, 2.2); bandSum(L, R, n, BF.map(f => f < 180 && f > 30 ? ctl(n, q => 0.02 * smooth(0, 0.4, q) * (1 - smooth(dur - 0.3, dur + 0.8, q))) : null), r); fade(L, n, 0.02, 0.6); fade(R, n, 0.02, 0.6); return level(v, -20);
}

function jumpVoice(r, s) {
  const pre = 0.5, v = stereo(pre + 5.5), at = v.at = S(pre), { n, L, R } = v, bursts = [[pre, 1], [pre + 0.085, 0.75], [pre + range(r, 0.3, 0.45), 0.3]];
  bandSum(L, R, n, blastEnv(n, r, { peak: 130, highSlope: 0.3, tau: 0.27, atk: 0.006, bursts, roll: 0, sigma: 0.5 }).map((g, b) => { const roll = turb(n, 2.2, 0.7, r); return g.map((x, i) => { const t = i * HOP / SR - pre; return x + (t > 0 ? 0.17 * roll[i] * Math.pow(Math.min(1, 120 / BF[b]), 0.8) * smooth(0, 0.2, t) * Math.exp(-t / (1.2 * Math.pow(Math.min(1, 120 / BF[b]), 0.4))) : 0); }); }), r); setRms(L, R, pre, pre + 0.25, 0.38);
  for (const [t, a] of [[pre, 1.7], [pre + 0.085, 1.3]]) { friedlander(L, S(t), 0.024, a); friedlander(R, S(t), 0.024, a); } sub(L, R, at, { f0: 92, f1: 21, tau: 0.33, atk: 0.006, dec: 0.62, a: 0.36, drv: 2.4, r }); drive(L, n, 1.8); drive(R, n, 1.8); crunch(L, R, n, 1.5); punch(L, R, n, 0.8, 0.09, pre);
  // space snapping back: a very long dispersive smear, high to low, over more than a second
  const m = S(2.6), a = wire(m, { D: 0.085, refl: 3, loss: 0.55, lo: 34, hi: 7500, tilt: 0.75, r }), b = wire(m, { D: 0.092, refl: 3, loss: 0.55, lo: 60, hi: 7000, tilt: 0.7, r }); for (let i = 0; i < m && at + i < n; i++) { L[at + i] += 1.0 * a[i] + 0.5 * b[i]; R[at + i] += 1.0 * a[i] - 0.5 * b[i]; }
  crack(L, R, at, 7, 1.8, r, { hp: 300, lp: 10000 }); crack(L, R, S(pre + 0.085), 7, 1.3, r, { hp: 250, lp: 7000 }); suck(L, R, at, pre, 0.11, r, { f0: 90, f1: 2100, gap: 0.012 });
  for (let i = 0; i < 7; i++) { const f = logRange(r, 120, 640); machine(L, R, n, ctl(n, t => f * (0.9 + 0.35 * Math.exp(-Math.max(0, t - pre) / 0.6))), ctl(n, t => t < pre ? 0 : 0.028 * smooth(0, 0.1, t - pre) * Math.exp(-(t - pre) / 1.3)), r, { bw: 5, depth: 0.85, gL: r(), gR: r() }); }
  fade(L, n, 0.02, 1.2); fade(R, n, 0.02, 1.2); return level(v, -13);
}

function clankVoice(r, s) {
  const v = stereo(3.6), { n, L, R } = v, exc = buf(S(0.2)), hits = 2 + (r() * 2 | 0); let t = 0; for (let i = 0; i < hits; i++) { const e = strike(r, range(r, 1.5, 4), 0.55); addTo(exc, e, e.length, i ? range(r, 0.25, 0.6) : 1, S(t)); t += range(r, 0.018, 0.07); }
  const P = plate(r, { lo: lerp(78, 52, s), hi: 3800, n: 54, t60: 1.5 + 0.9 * s, tilt: 0.4, damp: 0.6, spread: 0.7 }); for (const q of P) q.a *= 0.4; modes(L, R, n, exc, exc.length, P);
  const x = buf(n), y = buf(n); bandSum(x, y, n, blastEnv(n, r, { peak: 105, highSlope: 0.45, tau: 0.09, atk: 0.003, bursts: [[0, 1], [0.045, 0.5]], roll: 0.1, rollTau: 0.6 }), r); friedlander(x, 0, 0.011, 1.8); friedlander(y, 0, 0.011, 1.8); for (let i = 0; i < n; i++) { L[i] = sat(L[i] + x[i] * 0.4); R[i] = sat(R[i] + y[i] * 0.4); } punch(L, R, n, 1.3, 0.05);
  sub(L, R, 0, { f0: 96, f1: 38, tau: 0.07, atk: 0.003, dec: 0.18, a: 0.5, r }); crack(L, R, 0, 4, 1.5, r, { hp: 400, lp: 9000 }); scatter(L, R, n, 'shard', ctl(n, t => 9 * Math.exp(-t / 0.7) + 0.02), 0.06, r, { heavy: 2, lo: 0.3, hi: 0.9 }); slap(v, r, { n: 3, t0: 0.09, t1: 0.24, g: 0.3, fc: 1300 }); fade(L, n, 0, 0.6); fade(R, n, 0, 0.6); return level(v, -15);
}

function crustCrackVoice(r, s) {
  // rock failing: a cascade of fractures whose rate decays like aftershocks, then the slab moves
  const v = stereo(3 + 2.5 * s), { n, L, R } = v, bursts = [[0, 1]]; let t = 0; for (let i = 0; i < 8; i++) { t += range(r, 0.02, 0.075) * (1 + i * 0.6); bursts.push([t, range(r, 0.15, 0.7) * Math.exp(-t * 1.5)]); }
  bandSum(L, R, n, blastEnv(n, r, { peak: 240, lowSlope: 0.45, highSlope: 0.18, tau: 0.055 + 0.07 * s, atk: 0.002, bursts, roll: 0.2, rollTau: 0.9 + s, sigma: 0.6, punch: 1.5 }), r); setRms(L, R, 0, 0.2, 0.34); for (const [q, a] of bursts) { const T = range(r, 0.003, 0.012); friedlander(L, S(q), T, a * 1.4); friedlander(R, S(q) + (r() * 12 | 0), T, a * 1.4); }
  sub(L, R, 0, { f0: 84, f1: 30, tau: 0.14, atk: 0.006, dec: 0.34, a: 0.34, r }); drive(L, n, 1.2); drive(R, n, 1.2); crunch(L, R, n, 1.5); for (const [q, a] of bursts) crack(L, R, S(q), range(r, 2, 7), a * 2.5, r, { hp: 350, lp: range(r, 4500, 11000), width: 0.6 });
  scatter(L, R, n, 'rock', ctl(n, t => 170 / (1 + 5 * t)), ctl(n, t => 0.5 * Math.exp(-t / (0.7 + s * 0.6))), r, { heavy: 2.4, lo: 0.3, hi: 1.1 }); scatter(L, R, n, 'crack', ctl(n, t => 380 / (1 + 9 * t)), ctl(n, t => 0.35 * Math.exp(-t / 0.6)), r, { heavy: 3, lo: 0.25, hi: 0.9 }); slap(v, r, { n: 3, t0: 0.12, t1: 0.34, g: 0.3, fc: 900 }); fade(L, n, 0, 0.8); fade(R, n, 0, 0.8); return level(v, -15);
}

/* ── engines ── */
// Sound of a fighter drive as emitted at the source, mono: exhaust roar (rear), turbine scream (front), torn-air edge.
function fighterSource(kind, n, r, thr) {
  const K = kind === 'shrike', roar = buf(n), scream = buf(n), tear = buf(n), wob = cnoise(n, 6.5, r), wob2 = cnoise(n, 1.3, r);
  bandSum(roar, null, n, BF.map(f => { const o = Math.log2(f / (K ? 175 : 260)), a = o < 0 ? Math.pow(2, o * 0.5) : Math.pow(2, -o * 0.5), tb = turb(n, clamp(f / 16, 4, 60), 0.3, r); return ctl(n, (_, i) => a * tb[i] * (0.25 + 0.75 * thr[i] * thr[i])); }), r);
  // steep pressure fronts: positive excursions sharpen, which is what makes jets "crackle"
  for (let i = 0; i < n; i++) { const x = roar[i] * 0.75; roar[i] = sat(x + (x > 0 ? 0.55 * x * x : 0)) * 0.8; }
  const src = buf(n); bandSum(src, null, n, BF.map(f => f < 250 || f > 9500 ? null : Math.pow(f / 1000, -0.1)), r);
  const F = K ? [[287, 9, 1], [431, 11, 0.9], [718, 13, 0.75], [1163, 14, 0.5], [2290, 12, 0.28]] : [[612, 11, 0.8], [941, 15, 1], [1433, 16, 0.75], [2376, 17, 0.5], [3650, 14, 0.3]], tmp = buf(n);
  for (const [f, Q, a] of F) { const fc = ctl(n, (_, i) => f * (0.72 + 0.28 * thr[i]) * (1 + 0.012 * wob[i] + 0.02 * wob2[i])); svf(src, n, fc, Q, 'bp', 1, tmp); for (let i = 0; i < n; i++) scream[i] += tmp[i] * a * 1.5; machine(scream, null, n, fc, ctl(n, (_, i) => 0.26 * a * thr[i]), r, { bw: 16, depth: 0.85, gL: 1 }); }
  if (K) { let ph = 0; const j = cnoise(n, 28, r), am = ctl(n, (_, i) => { ph += 71 * (0.7 + 0.3 * thr[i]) * (1 + 0.16 * j[i]) * HOP / SR; const u = ph - Math.floor(ph); return 0.35 + 1.3 * Math.exp(-u * 3.2); }); mulCtl(scream, n, am); drive(scream, n, 2.4, 0.75); } else drive(scream, n, 1.5, 0.8);
  const gate = turb(n, 70, 0.7, r), g2 = turb(n, 7, 0.35, r); bandSum(tear, null, n, BF.map(f => f < 1300 ? null : ctl(n, (_, i) => 0.34 * gate[i] * g2[i] * Math.pow(2200 / f, 0.4) * thr[i])), r); return { roar, scream, tear };
}
function flybyVoice(ev, r) {
  const dur = clamp(ev.dur || 3, 0.8, 8), kind = ev.kind || 'kestrel', sp = clamp(ev.speed == null ? 1 : ev.speed, 0.3, 3), c = 340, v0 = Math.min(0.62 * c, 120 * Math.pow(sp, 0.6)), d0 = 17, h = dur / 2, te = tr => { const T = tr + d0 / c, q = c * c - v0 * v0; return (c * c * T - Math.sqrt(Math.max(0, c ** 4 * T * T - q * (c * c * T * T - d0 * d0)))) / q; };
  const t0 = te(-h) - 0.05, t1 = te(h) + 0.05, m = S(t1 - t0) + 8, src = fighterSource(kind, m, r, ctl(m, () => 1)), v = stereo(dur), { n, L, R } = v; v.at = S(h); const p0 = ev.pan0 == null ? -0.9 : ev.pan0, p1 = ev.pan1 == null ? 0.9 : ev.pan1; let zl = 0, zr = 0, zl2 = 0, zr2 = 0;
  const st = k => { const tr = k * HOP / SR - h, e = te(tr), x = v0 * e, d = Math.hypot(d0, x), d2 = Math.hypot(d0 + 9, x), cosA = -x / d, near = d0 / d, pan = lerp(p0, p1, 0.5 + Math.atan2(x, d0) / Math.PI); return { p: (e - t0) * SR, q: (e - t0 - (d2 - d) / c) * SR, roar: Math.pow(near, 1.05) * (0.45 + 0.75 * (0.5 - 0.5 * cosA)), scr: Math.pow(near, 0.95) * (0.35 + 0.75 * (0.5 + 0.5 * cosA)), tear: Math.pow(near, 1.6) * 0.75, a: 1 - Math.exp(-TAU * Math.min(19000, 900 + 17000 * Math.pow(near, 0.7)) / SR), gl: Math.cos((pan + 1) * Math.PI / 4), gr: Math.sin((pan + 1) * Math.PI / 4), itd: pan * 0.00026 * SR }; };
  const rd = (x, u) => { if (u < 1 || u > m - 3) return 0; const i = u | 0, f = u - i, a = x[i - 1], b = x[i], e = x[i + 1], g = x[i + 2]; return b + 0.5 * f * (e - a + f * (2 * a - 5 * b + 4 * e - g + f * (3 * (b - e) + g - a))); };
  let A0 = st(0); for (let i = 0, k = 0; i < n; k++) { const B0 = st(k + 1), e = Math.min(n, i + HOP); for (let j = 0; i < e; i++, j++) { const w = j / HOP, g = q => A0[q] + (B0[q] - A0[q]) * w, p = A0.p + (B0.p - A0.p) * w, q = A0.q + (B0.q - A0.q) * w, itd = A0.itd + (B0.itd - A0.itd) * w, ro = A0.roar + (B0.roar - A0.roar) * w, sc = A0.scr + (B0.scr - A0.scr) * w, ta = A0.tear + (B0.tear - A0.tear) * w, a = A0.a, pl = p - Math.max(0, itd), pr = p + Math.min(0, itd);
      const gh = 0.38 * (rd(src.roar, q) * ro + rd(src.scream, q) * sc), yl = rd(src.roar, pl) * ro + rd(src.scream, pl) * sc * 1.35 + rd(src.tear, pl) * ta + gh, yr = rd(src.roar, pr) * ro + rd(src.scream, pr) * sc * 1.35 + rd(src.tear, pr) * ta + gh;
      zl += a * (yl - zl); zl2 += a * (zl - zl2); zr += a * (yr - zr); zr2 += a * (zr - zr2); L[i] = zl2 * (A0.gl + (B0.gl - A0.gl) * w); R[i] = zr2 * (A0.gr + (B0.gr - A0.gr) * w); } A0 = B0; }
  // wake: the push of displaced gas arriving just after the ship
  const k = 0.07 + 0.05 / sp; bandSum(L, R, n, BF.map(f => f > 420 ? null : ctl(n, t => { const u = (t - h - 0.03) / k; return (f < 30 ? 0.12 : 0.3) * Math.pow(90 / Math.max(90, f), 0.7) * (u < 0 ? Math.exp(u * 2) : Math.exp(-Math.pow(u * 0.55, 0.9))); })), r);
  fade(L, n, Math.min(0.5, dur * 0.2), Math.min(0.7, dur * 0.25)); fade(R, n, Math.min(0.5, dur * 0.2), Math.min(0.7, dur * 0.25)); return level(v, kind === 'shrike' ? -18 : -16.5);
}
function engineVoice(ev, r) {
  const dur = ev.dur || 5, v = stereo(dur), { n, L, R } = v, slow = cnoise(n, 0.55, r), quick = cnoise(n, 2.6, r), gc = ev.gainCurve, gOf = !gc ? () => 1 : typeof gc === 'function' ? gc : t => keysAt(gc, t), g = ctl(n, gOf);
  const thr = ctl(n, (_, i) => clamp(0.82 + 0.17 * slow[i] + 0.06 * quick[i], 0.45, 1.25)), a = fighterSource(ev.kind || 'kestrel', n, r, thr), b = fighterSource(ev.kind || 'kestrel', n, r, thr);
  for (let i = 0; i < n; i++) { const m = a.roar[i] * 0.9 + a.scream[i] * 0.85 + a.tear[i] * 0.12, s = b.roar[i] * 0.45 + b.scream[i] * 0.42 + b.tear[i] * 0.12; L[i] = m + s; R[i] = m - s; }
  const buff = turb(n, 7, 0.6, r); bandSum(L, R, n, BF.map(f => f > 260 ? null : ctl(n, (_, i) => (f < 30 ? 0.12 : 0.34) * buff[i] * Math.pow(60 / Math.max(60, f), 0.5))), r); // airframe buffeting
  for (const x of [L, R]) { svf(x, n, 5200, 0.6, 'lp'); mulCtl(x, n, g); fade(x, n, 0.25, 0.35); } level(v, -24); if (gc) { let mx = 1e-3; for (const q of g) mx = Math.max(mx, q); for (const x of [L, R]) for (let i = 0; i < n; i++) x[i] *= mx; } return v;
}
// Kilometre-long hull overhead: several machines along its length pass one after another
function flyoverVoice(ev, r) {
  const dur = ev.dur || 12, size = ev.size == null ? 0.9 : ev.size, v = stereo(dur), { n, L, R } = v, h = dur / 2; v.at = S(h); const p0 = ev.pan0 == null ? -0.35 : ev.pan0, p1 = ev.pan1 == null ? 0.35 : ev.pan1;
  const X = t => (t - h) / h, prox = (x, w) => 1 / Math.pow(1 + (x / w) * (x / w), 0.9), edge = t => Math.pow(smooth(0, dur * 0.42, t), 1.4) * (1 - smooth(dur * 0.7, dur, t)), dop = x => 1 - 0.05 * x / Math.sqrt(x * x + 0.06);
  bandSum(L, R, n, BF.map(f => { const w = clamp(0.5 * Math.pow(60 / f, 0.2), 0.13, 0.5), a = (f < 30 ? 0.3 : f < 45 ? 0.6 : 0.8) * Math.pow(55 / Math.max(55, f), 0.55), tb = turb(n, clamp(f / 30, 1.2, 24), 0.38, r), pl = turb(n, 1.7, f > 100 && f < 1500 ? 0.55 : 0.2, r); return ctl(n, (t, i) => a * prox(X(t) - 0.06, w) * edge(t) * tb[i] * pl[i]); }), r, 0.9);
  // turbine groups: bow, midships, stern
  for (const [off, base, g0] of [[-0.24, 1, 0.55], [0.04, 0.749, 0.8], [0.3, 0.667, 1]]) { const f0 = lerp(70, 46, size) * base * range(r, 0.97, 1.03); for (const [q, a] of [[1, 0.9], [1.5, 0.6], [2.01, 0.95], [3.02, 0.75], [4.03, 0.5], [5.05, 0.42], [6.04, 0.4], [8.1, 0.25], [12.2, 0.14]]) { const pan = range(r, -0.5, 0.5); machine(L, R, n, ctl(n, t => f0 * q * dop(X(t) - off)), ctl(n, t => 0.62 * a * g0 * prox(X(t) - off, 0.24) * edge(t)), r, { bw: 0.7 + q * 0.35, depth: 0.7, gL: 0.707 - pan * 0.4, gR: 0.707 + pan * 0.4 }); } }
  for (const f of [871, 1306, 1742, 2790]) machine(L, R, n, ctl(n, t => f * (1 + 0.6 * (dop(X(t) - 0.2) - 1) * 2)), ctl(n, t => 0.05 * Math.pow(900 / f, 0.4) * prox(X(t) - 0.2, 0.17) * edge(t)), r, { bw: 9, depth: 0.9, gL: range(r, 0.4, 0.9), gR: range(r, 0.4, 0.9) });
  drive(L, n, 1.25, 0.8); drive(R, n, 1.25, 0.8); crunch(L, R, n, 0.9);
  // plates of the hull answering: big slow modes nudged at random
  const ex = buf(n); for (let t = dur * 0.18; t < dur * 0.85; t += range(r, 0.25, 1.1)) { const e = strike(r, range(r, 4, 12), 0.7); addTo(ex, e, e.length, range(r, 0.2, 1) * prox(X(t), 0.4), S(t)); } const P = plate(r, { lo: 52, hi: 900, n: 22, t60: 2.6, tilt: 0.6, damp: 0.5, spread: 0.8 }); for (const q of P) q.a *= 0.16; modes(L, R, n, ex, n, P);
  // reflection off the camera-side structure: a slow comb sweep, the classic "something huge is moving over you"
  const cx = L.slice(), cy = R.slice(); for (let i = 0; i < n; i++) { const x = X(i / SR), d = (0.0007 + 0.0085 * Math.pow(Math.abs(x - 0.05), 0.85)) * SR, u = i - d, k = u | 0, w = u - k; if (k < 1) continue; L[i] = 0.75 * (L[i] + 0.62 * (cx[k] + (cx[k + 1] - cx[k]) * w)); R[i] = 0.75 * (R[i] + 0.62 * (cy[k] + (cy[k + 1] - cy[k]) * w)); }
  for (let i = 0; i < n; i++) { const p = lerp(p0, p1, smooth(-0.6, 0.6, X(i / SR))), a = 1 - 0.5 * Math.max(0, p), b = 1 - 0.5 * Math.max(0, -p); L[i] *= a; R[i] *= b; } fade(L, n, 0.4, 0.8); fade(R, n, 0.4, 0.8); return level(v, -20);
}

/* ── superweapon ── */
// Electric arcs: buzzing discharges (irregular ~100 Hz re-strikes that climb) scattered over time. dens = arcs per second.
function arcs(L, R, n, dens, amp, r, { lo = 0.03, hi = 0.28 } = {}) {
  const P = grains('spark'), C = grains('crack'); let t = 0; for (let guard = 0; guard < 4000; guard++) { const h = Math.min(dens.length - 1, (t / HOP) | 0), q = Math.max(0.05, dens[h]), dt = -Math.log(1 - r() * 0.999) / q; if (dt > 0.1) { t += 0.1 * SR; if (t >= n) break; continue; } t += dt * SR; if (t >= n) break;
    const len = logRange(r, lo, hi) * SR, f = range(r, 75, 190), a = amp[Math.min(amp.length - 1, (t / HOP) | 0)] * range(r, 0.25, 1), pan = range(r, -0.9, 0.9), gl = Math.cos((pan + 1) * Math.PI / 4), gr = Math.sin((pan + 1) * Math.PI / 4); let u = t; const sp = range(r, 0.5, 1.2);
    while (u < t + len && u < n) { const w = (u - t) / len, x = r() < 0.7 ? pick(r, P) : pick(r, C), g = a * (0.3 + r()) * (1 - w * 0.6), i0 = u | 0, m = Math.min(n - i0, Math.floor((x.length - 2) / sp)); for (let i = 0; i < m; i++) { const z = i * sp, k = z | 0, y = (x[k] + (x[k + 1] - x[k]) * (z - k)) * g; L[i0 + i] += y * gl; R[i0 + i] += y * gr; } u += SR / (f * (1 + 0.9 * w)) * (1 + 0.35 * gauss(r) * 0.6); if (u <= i0) u = i0 + 40; } }
}
/* ── the superweapon opens ──
   Everything hangs on the picture's own schedule (CONTRACT section 7): eight clamps let go, eight arms swing out, sixteen wings fan
   open, the ring closes. A part travels as 6x⁵−15x⁴+10x³, so its angular speed is 16x²(1−x)² of the maximum: pitch, roughness, level
   and tooth rate of every arm and wing follow that number. All layers are written with most of their energy above 300 Hz (plate modes,
   contact noise, saturation) so that nine kilometres of steel still read on a laptop speaker. */
/* The arms are driven differently (ships.js armSwing): break free with a jolt, a pause, then a steady swing that brakes into the lock. */
const turnSpeed = (m, t) => { const x = clamp((t - m.t0) / (m.t1 - m.t0));
  if (m.kind === 'arm') return x <= 0 || x >= 0.93 ? 0 : x < 0.022 ? 0.35 * (1 - x / 0.022) : x < 0.055 ? 0 : x < 0.235 ? (x - 0.055) / 0.18 : x < 0.76 ? 1 : 0.16 + 0.84 * (0.93 - x) / 0.17;
  const q = x * (1 - x); return 16 * q * q; };
// The schedule in the event, or the same choreography scaled to `dur` when it carries none
function unfoldSchedule(ev) {
  if (ev.moves && ev.moves.length) return { clamps: ev.clamps || [], moves: ev.moves, ring: ev.ring == null ? Math.max(...ev.moves.map(m => m.lock)) : ev.ring, views: ev.views && ev.views.length ? ev.views : [{ t: 0, near: 0.8 }] };
  const k = (ev.dur || 15.5) / 15.57, at = o => k * (0.3 + 14.6 * o), lag = [0, 0.05, 0.02, 0.09, 0.03, 0.07, 0.01, 0.06], moves = [];
  for (const [kind, a, b] of [['arm', 0, 0.62], ['inner', 0.4, 0.78], ['wing', 0.52, 0.9]]) lag.forEach((g, p) => moves.push({ kind, p, t0: at(a + g), t1: at(b + g), lock: at(g + a + (b - a) * 0.93), pan: 0.7 * Math.cos(p * TAU / 8 + 0.4) }));
  return { clamps: lag.map((g, p) => ({ t: Math.max(0, at(g) - 0.15 * k + (p % 3) * 0.06 * k), pan: 0.6 * Math.cos(p * TAU / 8 + 0.4) })), moves, ring: at(0.09 + 0.52 + 0.38 * 0.93), views: [{ t: 0, near: 0.8 }] };
}
// Pressurised gas leaving a joint: valve slap, choked roar, then a long uneven bleed whose colour sinks as the pressure drops
function gasVoice(r, sec) {
  const v = stereo(sec * 2.4), { n, L, R } = v, fl = turb(n, 26, 0.35, r), sl = turb(n, 5, 0.3, r), pk = range(r, 1500, 2600);
  bandSum(L, R, n, BF.map(f => f < 300 || f > 12000 ? null : ctl(n, (t, i) => Math.pow(Math.min(1, f / 1400), 0.9) * Math.pow(Math.min(1, 3500 / f), 0.45) * (1 - Math.exp(-t / 0.006)) * (0.72 * Math.exp(-t / (sec * 0.16)) + 0.28 * Math.exp(-t / (sec * 0.62 * Math.pow(1500 / f, 0.25)))) * fl[i] * sl[i])), r, 1.2);
  const fc = ctl(n, t => pk * (0.45 + 0.55 * Math.exp(-t / (sec * 0.4)))); svf(L, n, fc, 1.5, 'peak', 1.6); svf(R, n, fc, 1.5, 'peak', 1.6); fade(L, n, 0, sec * 0.8); fade(R, n, 0, sec * 0.8); return level(v, -20);
}
// A clamp the size of a house lets go: pawl knocked out, stored tension cracks through the plate, the jaw falls back against its stop
function clampVoice(r, k) {
  const v = stereo(2.8), { n, L, R } = v, exc = buf(S(0.25)), e = strike(r, 0.7, 0.55), e2 = strike(r, 1.8, 0.6), back = range(r, 0.05, 0.085); addTo(exc, e, e.length); addTo(exc, e2, e2.length, range(r, 0.4, 0.6), S(back)); addTo(exc, e, e.length, 0.2, S(back + range(r, 0.05, 0.09)));
  const P = plate(r, { lo: 150 * Math.pow(2, k * 0.19), hi: 7000, n: 40, t60: 1.15, tilt: 0.12, damp: 0.4, spread: 0.5 }); for (const q of P) q.a *= 0.5; modes(L, R, n, exc, exc.length, P); drive(L, n, 1.3); drive(R, n, 1.3);
  const x = buf(n), y = buf(n); bandSum(x, y, n, blastEnv(n, r, { peak: 380, highSlope: 0.12, tau: 0.028, atk: 0.0012, bursts: [[0, 1], [back, 0.6]], roll: 0.03, rollTau: 0.3 }), r); friedlander(x, 0, 0.005, 2.2); friedlander(y, 0, 0.005, 2.2); friedlander(x, S(back), 0.009, 1.2); friedlander(y, S(back), 0.009, 1.2); for (let i = 0; i < n; i++) { L[i] += sat(x[i]) * 0.7; R[i] += sat(y[i]) * 0.7; }
  sub(L, R, 0, { f0: 140, f1: 46, tau: 0.05, atk: 0.002, dec: 0.12, a: 0.45, r }); crack(L, R, 0, 3.5, 3.2, r, { hp: 900, lp: 15000 }); crack(L, R, S(back), 3, 1.3, r, { hp: 600, lp: 9000 }); punch(L, R, n, 2, 0.03); slap(v, r, { n: 2, t0: 0.13, t1: 0.27, g: 0.2, fc: 1800 }); fade(L, n, 0, 0.6); fade(R, n, 0, 0.6); return level(v, -17);
}
// An arm a kilometre long seats in its lock. lo = lowest plate mode; the ring is inharmonic and outlasts the boom by seconds
function slamVoice(r, lo) {
  const v = stereo(5.2), { n, L, R } = v, exc = buf(S(0.4)), hits = [0]; for (let i = 0, a = 1, t = 0; i < 3; i++) { const e = strike(r, range(r, 1.1, 2.2) * (1 + i * 0.5), 0.6); addTo(exc, e, e.length, a, S(t)); t += range(r, 0.05, 0.085) * (1 + i * 0.4); a *= range(r, 0.3, 0.48); hits.push(t); }
  const P = plate(r, { lo, hi: 5200, n: 62, t60: 4, tilt: 0.24, damp: 0.46, spread: 0.65 }); for (const q of P) q.a *= 0.36; modes(L, R, n, exc, exc.length, P); drive(L, n, 1.3); drive(R, n, 1.3);
  const x = buf(n), y = buf(n); bandSum(x, y, n, blastEnv(n, r, { peak: 130, lowSlope: 0.5, highSlope: 0.2, tau: 0.075, atk: 0.0018, bursts: [[0, 1], [hits[1], 0.45], [hits[2], 0.2]], roll: 0.07, rollTau: 1.1, punch: 1.6 }), r); for (const z of [x, y]) { friedlander(z, 0, 0.013, 2.4); friedlander(z, S(hits[1]), 0.017, 0.9); } for (let i = 0; i < n; i++) { L[i] += sat(x[i] * 1.2) * 0.75; R[i] += sat(y[i] * 1.2) * 0.75; }
  sub(L, R, 0, { f0: 98, f1: range(r, 29, 37), tau: 0.09, atk: 0.003, dec: 0.36, a: 0.6, drv: 2.2, r }); crunch(L, R, n, 1.1); crack(L, R, 0, 6, 3.2, r, { hp: 450, lp: 13000 }); crack(L, R, S(hits[1]), 5, 1.2, r, { hp: 350, lp: 8000 });
  scatter(L, R, n, 'shard', ctl(n, t => 16 * smooth(0.06, 0.2, t) * Math.exp(-t / 0.8) + 0.02), 0.13, r, { heavy: 2, lo: 0.35, hi: 1.1, spread: 0.9 }); punch(L, R, n, 2.5, 0.04); slap(v, r, { n: 4, t0: 0.21, t1: 0.38, g: 0.3, fc: 1500 }); fade(L, n, 0, 1.4); fade(R, n, 0, 1.4); level(v, -15.5);
  // equal strike: the first 20 ms above 300 Hz decide whether a slam cuts through, so they are matched from slam to slam
  const m = S(0.02), z = buf(m); for (let i = 0; i < m; i++) z[i] = 0.5 * (L[i] + R[i]); svf(z, m, 300, 0.7, 'hp'); let e = 0; for (const q of z) e += q * q; const g = clamp(0.19 / Math.sqrt(e / m), 0.8, 1.4); for (let i = 0; i < n; i++) { L[i] *= g; R[i] *= g; } return v;
}
// A wing locks: bolt strikes, slides home. Short, clean, no rattle
function latchVoice(r, lo, wing) {
  const v = stereo(2.6), { n, L, R } = v, exc = buf(S(0.2)), home = range(r, 0.04, 0.058), e = strike(r, 0.6, 0.45), e2 = strike(r, 1.3, 0.5); addTo(exc, e, e.length, 0.9); addTo(exc, e2, e2.length, 1, S(home));
  const P = plate(r, { lo, hi: 6500, n: 34, t60: wing ? 1.9 : 1.2, tilt: 0.2, damp: 0.42, spread: 0.4 }); for (const q of P) q.a *= 0.5; modes(L, R, n, exc, exc.length, P); drive(L, n, 1.2); drive(R, n, 1.2);
  const x = buf(n); for (const [t, a] of [[0, 1.5], [home, 2]]) friedlander(x, S(t), 0.007, a); for (let i = 0; i < n; i++) { const q = sat(x[i]) * 0.55; L[i] += q; R[i] += q; } sub(L, R, S(home), { f0: 120, f1: 44, tau: 0.05, atk: 0.002, dec: wing ? 0.17 : 0.1, a: 0.5, r }); crack(L, R, 0, 2.6, 2.8, r, { hp: 800, lp: 14000 }); crack(L, R, S(home), 4, 1.9, r, { hp: 450, lp: 10000 });
  punch(L, R, n, 2, 0.04); slap(v, r, { n: 2, t0: 0.16, t1: 0.3, g: 0.2, fc: 1600 }); fade(L, n, 0, 0.7); fade(R, n, 0, 0.7); return level(v, wing ? -18 : -20);
}
// The ring closes: the whole circumference takes the load at once. Boom, bolt salvo, a kilometre-wide bell on the score's D, echoes
function ringVoice(r) {
  const v = stereo(9), { n, L, R } = v, exc = buf(S(0.6)), T = [0, 0.088, 0.171, 0.29]; T.forEach((t, i) => { const e = strike(r, [1.4, 2.4, 2, 3][i], 0.6); addTo(exc, e, e.length, [1, 0.6, 0.42, 0.3][i], S(t)); });
  const P = plate(r, { lo: 37, hi: 6000, n: 92, t60: 6.5, tilt: 0.2, damp: 0.44, spread: 0.9 }); for (const q of P) q.a *= 0.4;
  for (const [f, a] of [[73.4, 1], [110.2, 0.7], [147.1, 0.8], [220.4, 0.6], [294, 0.6], [441, 0.45], [589, 0.36], [882, 0.24], [1177, 0.14]]) for (const s of [-1, 1]) P.push({ f: f * (1 + s * 0.0021), t60: 7.5 * Math.pow(73 / f, 0.36), a: 0.2 * a, pan: 0.6 * s });
  modes(L, R, n, exc, exc.length, P); drive(L, n, 1.35); drive(R, n, 1.35);
  const x = buf(n), y = buf(n); bandSum(x, y, n, blastEnv(n, r, { peak: 95, lowSlope: 0.5, highSlope: 0.17, tau: 0.27, atk: 0.002, bursts: T.map((t, i) => [t, [1, 0.6, 0.35, 0.3][i]]), roll: 0.2, rollTau: 1.6, punch: 1.1 }), r); for (const z of [x, y]) T.forEach((t, i) => friedlander(z, S(t), 0.026 - 0.004 * i, [2.8, 1.5, 1, 0.9][i])); for (let i = 0; i < n; i++) { L[i] += sat(x[i] * 1.3) * 0.85; R[i] += sat(y[i] * 1.3) * 0.85; }
  sub(L, R, 0, { f0: 104, f1: 27, tau: 0.17, atk: 0.003, dec: 0.85, a: 0.8, drv: 2.4, r }); crunch(L, R, n, 1.2); T.forEach((t, i) => crack(L, R, S(t), [9, 6, 5, 7][i], [4.2, 2.4, 1.9, 1.5][i], r, { hp: 380, lp: 13000, width: 0.5 }));
  scatter(L, R, n, 'shard', ctl(n, t => 26 * smooth(0.1, 0.3, t) * Math.exp(-t / 1.1) + 0.02), 0.16, r, { heavy: 2, lo: 0.3, hi: 1, spread: 1 }); punch(L, R, n, 0.8, 0.12); slap(v, r, { n: 4, t0: 0.33, t1: 0.47, g: 0.3, fc: 1700 }); fade(L, n, 0, 3); fade(R, n, 0, 3); return level(v, -7.5);
}
// One arm swinging: L/R from m.t0 on. k = 0..7 tunes it; heave(t) = the drive's power surges; calls = [[centre, length, level, shriek?]]
// in event time: when this hinge takes the load and sings
function armVoice(r, m, k, heave, calls) {
  const run = m.lock - m.t0, v = stereo(run + 1.3), { n, L, R } = v, N = S(run), M = nCtl(n), own = turb(n, 0.8, 0.45, r), load = ctl(n, (t, i) => own[i] * (0.16 + 1.05 * heave(m.t0 + t))), slow = cnoise(n, 1.8, r), fast = cnoise(n, 8, r), sp = ctl(n, t => turnSpeed(m, m.t0 + t) * (1 - smooth(run - 0.02, run + 0.03, t))), x = buf(n), y = buf(n);
  // bearing: single slips while it crawls, a growl at full speed. The slip rate is the speed
  const f0 = 30 * Math.pow(2, k * 0.2), f = new Float32Array(M), a = new Float32Array(M); for (let i = 0; i < M; i++) { f[i] = 3 + f0 * Math.pow(sp[i], 0.85) * (0.86 + 0.24 * heave(m.t0 + i * HOP / SR) + 0.05 * slow[i] + 0.012 * fast[i]); a[i] = Math.pow(sp[i], 0.5) * load[i]; }
  stickSlip(x, y, 0, N, f, a, plate(r, { lo: 72 * Math.pow(2, k * 0.12), hi: 5200, n: 30, t60: 0.4, tilt: -0.04, damp: 0.42, spread: 0.3 }), r, 0.13, 0.00028); setRms(x, y, run * 0.3, run * 0.7, 0.13); drive(x, n, 1.7, 0.75); drive(y, n, 1.7, 0.75); addTo(L, x, n); addTo(R, y, n);
  // the hinge sings: long bending steel, its note climbs and sinks with the speed
  const g0 = 102 * Math.pow(2, k * 0.17); for (const [c, len, lv, hi] of calls) { const at = S(c - len / 2 - m.t0), q = Math.min(S(len), N - at); if (q < S(0.3)) continue; const h0 = Math.floor(at / HOP), up = r() < 0.7, bend = range(r, 0.2, 0.42), give = range(r, 0.6, 0.85), j = cnoise(q, 7, r), u = buf(q + S(1)), w = buf(q + S(1)), ctr = range(r, 0.35, 0.65), pw = Math.log(0.5) / Math.log(ctr);
    stickSlip(u, w, 0, q, ctl(q, (t, i) => g0 * (hi ? 3.1 : 1) * (0.42 + 0.66 * sp[Math.min(M - 1, h0 + i)]) * (up ? 0.86 + bend * smooth(0, give * len, t) - 1.5 * bend * smooth(give * len, len, t) : 1.12 - bend * smooth(0, len, t) + 0.03 * slow[Math.min(M - 1, h0 + i)] + 0.006 * j[i])), ctl(q, (t, i) => Math.pow(Math.max(0, Math.sin(Math.PI * Math.pow(clamp(t / len), pw))), 0.8) * (0.85 + 0.15 * j[i])), plate(r, hi ? { lo: range(r, 620, 900), hi: 5200, n: 15, t60: 0.22, tilt: 0.1, damp: 0.3, spread: 0.35 } : { lo: range(r, 210, 400), hi: 5200, n: 22, t60: 0.36, tilt: -0.08, damp: 0.36, spread: 0.35 }), r, hi ? 0.03 : range(r, 0.02, 0.055), hi ? 0.0001 : 0.00022); setRms(u, w, len * 0.25, len * 0.75, (hi ? 0.17 : 0.42) * lv); const z = Math.min(u.length, n - at); drive(u, z, 2, 0.8); drive(w, z, 2, 0.8); addTo(L, u, z, 1, at); addTo(R, w, z, 1, at); }
  // dry steel dragged over steel: torn noise plus fibres letting go
  const gate = turb(n, 34, 1, r); bandSum(L, R, n, BF.map(q => q < 500 || q > 7000 ? null : ctl(n, (_, i) => 0.03 * Math.pow(sp[i], 0.8) * gate[i] * load[i] * Math.pow(900 / q, 0.25))), r); scatter(L, R, n, 'crack', ctl(n, (_, i) => 0.05 + 34 * sp[i] * load[i]), ctl(n, (_, i) => 0.42 * Math.pow(sp[i], 0.5)), r, { heavy: 3.2, lo: 0.3, hi: 1, spread: 0.4 });
  fade(L, n, 0.02, 0.4); fade(R, n, 0.02, 0.4); return v;
}
// One wing: hydraulic oil through an opening valve, and the ram seal chattering. Livelier towards the latch
function wingVoice(r, m, k) {
  const run = m.lock - m.t0, inner = m.kind === 'inner', v = stereo(run + 0.7), { n, L, R } = v, N = S(run), M = nCtl(n), load = turb(n, 1.6, 0.35, r), sp = ctl(n, t => turnSpeed(m, m.t0 + t) * (0.65 + 0.6 * clamp(t / run)) * (1 - smooth(run - 0.015, run + 0.03, t))), x = buf(n), y = buf(n), fl = turb(n, 30, 0.45, r);
  bandSum(x, y, n, BF.map(q => q < 500 || q > 10000 ? null : ctl(n, (_, i) => 0.3 * Math.pow(sp[i], 0.9) * fl[i] * Math.pow(1500 / q, 0.2))), r); const fc = ctl(n, (_, i) => (inner ? 380 : 620) * (1 + 3.4 * Math.pow(sp[i], 0.8))); svf(x, n, fc, 1.1, 'bp'); svf(y, n, fc, 1.1, 'bp'); addTo(L, x, n, 0.8); addTo(R, y, n, 0.8); x.fill(0); y.fill(0);
  const f0 = (inner ? 46 : 71) * Math.pow(2, k * 0.11), f = new Float32Array(M), a = new Float32Array(M), j = cnoise(n, 5, r); for (let i = 0; i < M; i++) { f[i] = 6 + f0 * Math.pow(sp[i], 0.8) * (1 + 0.04 * j[i]); a[i] = Math.pow(sp[i], 0.7) * load[i]; }
  stickSlip(x, y, 0, N, f, a, plate(r, { lo: (inner ? 170 : 260) * Math.pow(2, k * 0.08), hi: 5600, n: 15, t60: 0.17, tilt: 0.1, damp: 0.3, spread: 0.3 }), r, 0.11, 0.0004); setRms(x, y, run * 0.4, run * 0.8, 0.13); drive(x, n, 1.7); drive(y, n, 1.7); addTo(L, x, n); addTo(R, y, n); fade(L, n, 0.02, 0.2); fade(R, n, 0.02, 0.2); return v;
}
function unfoldVoice(ev, r, put) {
  const q = unfoldSchedule(ev), ring = q.ring, n = S(ring + 9.2), swing = new Mixer(0, n), fan = new Mixer(0, n), hits = new Mixer(0, n), plan = [], hit = (v, t, o, push = 0) => plan.push([t, v, o, push]), by = k => q.moves.filter(m => m.kind === k), arms = by('arm'), TUNE = [2, 6, 0, 4, 7, 1, 5, 3], tune = m => TUNE[(m.p | 0) % 8];
  const cut = q.views.length > 1 ? q.views[1].t : 1e9, cp = q.clamps.map(c => c.pan || 0), cm = cp.reduce((a, b) => a + b, 0) / (cp.length || 1);
  // clamps: crack + ring + gas, each pitched and placed on its own
  const wide = p => clamp(cm * 0.5 + (p - cm) * 2.4, -0.8, 0.8); q.clamps.forEach((c, i) => { hit(clampVoice(r, (i * 3) % 8), c.t, { pan: wide(c.pan || 0), gain: range(r, 1.15, 1.35) }, 0.55); hit(pooled('ufgas', i % 6, z => gasVoice(z, 0.8)), c.t + range(r, 0.016, 0.03), { pan: wide(c.pan || 0), gain: range(r, 0.55, 0.85), rate: range(r, 0.85, 1.2) }); });
  // the drives pull in surges, a second or so apart and never regular. On each one a hinge takes the load and sings, another answers
  const surges = [], calls = arms.map(() => []), a0 = arms.length ? arms[0].t0 : 0, a1 = arms.length ? arms[arms.length - 1].lock : 0; for (let t = a0 + 1.15; t < a1 - 0.45; t += range(r, 0.95, 1.75)) surges.push([t, range(r, 0.7, 1.15)]);
  const heave = t => { let h = 0; for (const [q, g] of surges) if (t > q - 0.5 && t < q + 3) h += g * smooth(q - 0.5, q, t) * Math.exp(-Math.max(0, t - q) / 0.42); return Math.min(1.4, h); }; let last = -1;
  surges.forEach(([t, g], i) => { for (const [dt, lv, l0, l1, hi] of [[0.1, 1, 0.95, 1.75], [range(r, 0.35, 0.7), 0.5, 0.6, 1.2], ...(i % 3 === 1 ? [[range(r, 0.1, 0.35), 1, 0.7, 1.2, true]] : [])]) { const c = t + dt, ok = arms.map((m, j) => j).filter(j => j !== last && turnSpeed(arms[j], c) > 0.05 && c < arms[j].lock - 0.4); if (!ok.length) continue; const j = last = ok[(i * 3 + ((r() * 2) | 0)) % ok.length]; calls[j].push([c, range(r, l0, l1), lv * g, hi]); } });
  for (const [t, g] of surges) hit(pooled('ufshift', (r() * 3) | 0, z => { const v = slamVoice(z, 58); onePoleLP(v.L, v.n, 1900); onePoleLP(v.R, v.n, 1900); return v; }), t + range(r, 0.02, 0.09), { gain: 0.3 * g * Math.pow(Math.max(...arms.map(m => turnSpeed(m, t)), 0), 0.5), rate: range(r, 0.85, 1.25), pan: range(r, -0.5, 0.5) });   // the load shifting in the joint
  // arms: panned as seen from the first camera until the cut, then where they lock on screen. Rack teeth: slow, huge, irregular
  const teeth = (m, rate, name, make, g, o = {}, bus = o.bus) => { let ph = r(), j = 0; for (let t = m.t0; t < m.lock - 0.06; t += 0.004) { const s = turnSpeed(m, t); ph += rate(s, (t - m.t0) / (m.lock - m.t0)) * 0.004; if (ph >= 1) { ph -= 1 + 0.22 * gauss(r); if (s > 0.012) bus.put(pooled(name, (r() * 8) | 0, make), t, { gain: g * Math.pow(s, 0.45) * range(r, 0.45, 1) * (j++ % 5 === 2 ? 1.35 : 1), rate: (o.rate || 1) * range(r, 0.92, 1.08), pan: t < cut && m.kind === 'arm' ? m.pan0 : m.pan || 0 }); } } };
  const knock = (lo, hi, t60, ms) => z => { const v = stereo(t60 * 2.2 + 0.1), e = strike(z, ms * range(z, 0.8, 1.3), 0.5), P = plate(z, { lo, hi, n: 20, t60, tilt: 0.16, damp: 0.36, spread: 0.3 }); modes(v.L, v.R, v.n, e, e.length, P); crack(v.L, v.R, 0, ms * 1.6, 1.4, z, { hp: 500, lp: 8000 }); drive(v.L, v.n, 1.2); drive(v.R, v.n, 1.2); fade(v.L, v.n, 0, t60 * 0.6); fade(v.R, v.n, 0, t60 * 0.6); return level(v, -21); };
  arms.forEach((m0, i) => { const near = q.clamps.reduce((a, c) => Math.abs(c.t - m0.t0 + 0.09) < Math.abs(a.t - m0.t0 + 0.09) ? c : a, q.clamps[0] || { t: 0, pan: m0.pan }), m = { ...m0, pan0: wide(near.pan || 0) }, v = armVoice(r, m, tune(m), heave, calls[i]), split = cut > m.t0 && cut < m.lock; if (split) v.at = S(cut - m.t0); swing.put(v, split ? cut : m.t0, { gain: 0.62, pan0: split ? m.pan0 : m.pan || 0, pan1: m.pan || 0 }); teeth(m, s => 0.4 + 2.7 * s, 'uftooth', knock(118, 3400, 0.34, 2.6), 1.1, { bus: swing, rate: Math.pow(2, (tune(m) - 3.5) * 0.09) }); });
  for (const m of q.moves) if (m.kind !== 'arm') { const inner = m.kind === 'inner'; fan.put(wingVoice(r, m, tune(m)), m.t0, { gain: inner ? 0.42 : 0.38, pan: m.pan || 0 }); teeth(m, inner ? (s, x) => 0.9 + 3 * s * (0.7 + 0.6 * x) : (s, x) => 1.2 + 4.6 * s * (0.65 + 0.7 * x), inner ? 'ufpawlA' : 'ufpawlB', inner ? knock(300, 5200, 0.15, 1) : knock(430, 6500, 0.11, 0.7), inner ? 0.6 : 0.5, { bus: fan, rate: Math.pow(2, (tune(m) - 3.5) * 0.07) }); }
  // the mass itself: ground-shaking rumble of everything that moves, saturated so that its upper harmonics carry it
  { const x = buf(n), y = buf(n), sum = ctl(n, t => { let s = 0; for (const m of q.moves) if (t > m.t0 && t < m.lock) s += (m.kind === 'arm' ? 1 : 0.32) * turnSpeed(m, t); return s / 6.5 * (0.35 + 0.8 * heave(t)); }), roll = turb(n, 1.3, 0.35, r); bandSum(x, y, n, BF.map(f => { const tb = turb(n, clamp(f / 14, 3, 40), 0.45, r); return f > 380 ? null : ctl(n, (_, i) => (f < 30 ? 0.12 : 0.34) * Math.pow(70 / Math.max(70, f), 0.5) * Math.pow(sum[i], 0.8) * tb[i] * roll[i]); }), r); drive(x, n, 2, 0.7); drive(y, n, 2, 0.7); addTo(swing.L, x, n, 0.7); addTo(swing.R, y, n, 0.7); }
  // locks
  for (const m of arms) { hit(slamVoice(r, 46 * Math.pow(2, tune(m) * 0.085)), m.lock, { pan: 0.75 * (m.pan || 0), gain: range(r, 1, 1.14) }, 0.72); hit(pooled('ufvent', (m.p | 0) % 4, z => gasVoice(z, 1.7)), m.lock + range(r, 0.07, 0.11), { pan: m.pan || 0, gain: range(r, 0.26, 0.38), rate: range(r, 0.8, 1.1) }); }
  const inner = by('inner'), wing = by('wing').filter(m => Math.abs(m.lock - ring) > 0.03); inner.forEach((m, i) => hit(latchVoice(r, 210 * Math.pow(2, ((i * 3) % 8) * 0.07), false), m.lock, { pan: m.pan || 0, gain: 0.8 + 0.03 * i }, 0.45));
  wing.forEach((m, i) => { hit(latchVoice(r, 178 * Math.pow(2, -i * 0.085), true), m.lock, { pan: m.pan || 0, gain: 0.85 + 0.07 * i }, 0.5); hit(pooled('ufgas', i % 6, z => gasVoice(z, 0.8)), m.lock + 0.03, { pan: m.pan || 0, gain: 0.4, rate: range(r, 0.95, 1.3) }); });   // each one lower and harder: a run-up to the ring
  hit(ringVoice(r), ring, { gain: 1.45 }, 0.8); hit(pooled('ufvent', 1, z => gasVoice(z, 1.7)), ring + 0.12, { gain: 0.7, rate: 0.75 });
  // the structure settles: one long sinking groan, then ticks further and further apart
  { const m = S(2.6), x = buf(m + S(1)), y = buf(m + S(1)), j = cnoise(m, 3, r); stickSlip(x, y, 0, m, ctl(m, (t, i) => (36 + 74 * Math.exp(-t / 0.9)) * (1 + 0.04 * j[i])), ctl(m, t => smooth(0, 0.5, t) * (1 - smooth(1.2, 2.6, t))), plate(r, { lo: 95, hi: 3200, n: 20, t60: 0.7, tilt: 0.2, damp: 0.45, spread: 0.6 }), r, 0.08); setRms(x, y, 0.4, 1.4, 0.08); hit({ n: x.length, L: x, R: y, at: 0 }, ring + 0.55, {}); const w = stereo(4.5); scatter(w.L, w.R, w.n, 'tick', ctl(w.n, t => 11 * Math.exp(-t / 1.3)), ctl(w.n, t => 0.3 * Math.exp(-t / 2)), r, { heavy: 2, lo: 0.3, hi: 0.9, spread: 1 }); hit(w, ring + 0.35, {}); }
  // power comes on: mains-like hum climbing to the 43.6 Hz on which the charge voice starts (ring + 0.53 s), then bowing out under it
  { const on = 0.53, m = S(4.4), x = buf(m), y = buf(m), f = ctl(m, t => 43.6 * (t < on ? lerp(0.62, 1, smooth(0, on, t)) : Math.pow(2, 1.7 * Math.pow((t - on) / 5.5, 1.7)))), a = ctl(m, t => smooth(0.04, on + 0.25, t) * (1 - smooth(on + 1.5, on + 3.8, t))), fl = turb(m, 11, 0.25, r); for (let h = 1; h <= 30; h++) for (const s of [-1, 1]) partial(x, y, m, f.map(v => v * h * (1 + s * 0.0016) + s * 0.25), a.map((v, i) => v * fl[i] * (h & 1 ? 0.42 : 1) * Math.pow(h, -0.55) * 0.3), 0.707 + s * 0.24, 0.707 - s * 0.24, r() * TAU); drive(x, m, 2); drive(y, m, 2); svf(x, m, 900, 0.6, 'peak', 0.8); svf(y, m, 900, 0.6, 'peak', 0.8); arcs(x, y, m, a.map(v => 0.05 + 7 * v), a.map(v => 0.02 + 0.5 * v), r); const v = level({ n: m, L: x, R: y, at: 0 }, -20.5); hit(v, ring, {}); }
  // each hit pushes the ringing of the older ones down (the heavy ones from 45 ms ahead), so eight slams in 1.3 s stay eight slams
  plan.sort((x, y) => x[0] - y[0]); for (const [t, v, o, push] of plan) { if (push) { const lead = push > 0.6 ? 0.045 : 0.012, i0 = Math.max(0, S(t - lead)), pre = S(lead - 0.002), tau = 0.3 * SR; for (let i = i0; i < n; i++) { const u = i - i0, w = u < pre ? push * smooth(0, pre, u) : push * Math.exp(-(u - pre) / tau); if (w < 1e-3 && u > pre) break; hits.L[i] *= 1 - w; hits.R[i] *= 1 - w; } } hits.put(v, t, o); }
  // film mix: hits push the machinery down for a moment, and it holds its breath before the ring
  const dips = q.moves.map(m => m.kind === 'arm' ? [m.lock, 0.65, 0.045] : [m.lock, 0.45, 0.012]), duck = ctl(n, t => { let g = 1; for (const [a, d, lead] of dips) if (t > a - lead && t < a + 1.2) g *= 1 - d * smooth(a - lead, a, t) * Math.exp(-Math.max(0, t - a) / 0.16); return g * (1 - 0.75 * smooth(ring - 0.26, ring - 0.04, t)); }); for (const b of [swing, fan]) { mulCtl(b.L, n, duck); mulCtl(b.R, n, duck); } for (const x of [swing.L, swing.R]) { svf(x, n, 1250, 0.5, 'peak', 0.9); svf(x, n, 2700, 0.6, 'peak', 0.8); } level(swing, -13.3); level(fan, -21);
  // camera distance of the current view: level, brightness and room change within 60 ms of a cut
  const near = ctl(n, t => { let a = q.views[0].near; for (const w of q.views.slice(1)) a = lerp(a, w.near, smooth(w.t - 0.01, w.t + 0.05, t)); return clamp(a, 0.1, 1); }), fc = near.map(v => 17000 * Math.pow(v, 2.1)), dry = near.map(v => dB(-11 * (1 - v))), wet = near.map(v => dB(3.5 * (1 - v)));
  for (const [b, space, hull] of [[swing, 0.09, 0.14], [fan, 0.08, 0.1], [hits, 0.24, 0.1]]) { for (const x of [b.L, b.R]) { svf(x, n, fc, 0.6, 'lp'); fade(x, n, 0.01, 1.5); } const w = { n, L: b.L.slice(), R: b.R.slice(), at: 0 }; for (const x of [b.L, b.R]) mulCtl(x, n, dry); for (const x of [w.L, w.R]) mulCtl(x, n, wet); put({ n, L: b.L, R: b.R, at: 0 }, ev.t, {}); put(w, ev.t, { dry: 0, space, hull }); }
}
function chargeVoice(ev, r) {
  const dur = ev.dur || 8, v = stereo(dur), { n, L, R } = v, P = t => clamp(t / dur), x = buf(n), y = buf(n);
  // beating tone pairs: stacked in slightly impure fifths, climbing 1.7 octaves, beat rate accelerating
  const base = 43.6; [[1, 0, 1], [1.5, 0.05, 0.7], [2, 0.12, 0.8], [3.01, 0.25, 0.5], [4, 0.38, 0.45], [6.03, 0.52, 0.3], [8.05, 0.66, 0.22], [12.1, 0.78, 0.12]].forEach(([q, st, a]) => { for (const sg of [-1, 1]) machine(x, y, n, ctl(n, t => { const p = P(t); return base * q * Math.pow(2, 1.7 * Math.pow(p, 1.7)) + sg * (0.35 + 6.5 * p * p) * (0.6 + 0.4 * q * 0.3); }), ctl(n, t => { const p = P(t); return 0.5 * a * smooth(st - 0.06, st + 0.24, p) * (0.55 + 0.45 * p); }), r, { bw: 0.8 + q * 0.4, depth: 0.45, gL: 0.707 + sg * 0.28, gR: 0.707 - sg * 0.28 }); });
  const dr = ctl(n, t => 0.8 + 1.3 * P(t) ** 2); drive(x, n, dr); drive(y, n, dr); const fc = ctl(n, t => 780 * Math.pow(9.7, Math.pow(P(t), 1.2))); svf(x, n, fc, 0.8, 'lp'); svf(y, n, fc, 0.8, 'lp'); const lvl = ctl(n, t => 0.95 + 0.35 * P(t) ** 1.5); mulCtl(x, n, lvl); mulCtl(y, n, lvl); addTo(L, x, n); addTo(R, y, n);
  // air/field roar that opens upward, with rolling irregular surges
  const surge = turb(n, 2.2, 0.35, r); x.fill(0); y.fill(0); bandSum(x, y, n, BF.map(f => { const on = clamp(Math.log2(f / 45) / 9.5) * 0.75, tb = turb(n, clamp(f / 18, 3, 45), 0.45, r); return ctl(n, (t, i) => { const p = P(t); return (f < 40 ? 0.08 : 0.17) * Math.pow(100 / Math.max(100, f), 0.12) * smooth(on - 0.12, on + 0.33, p) * Math.pow(p, 1.1) * tb[i] * surge[i]; }); }), r); const cb = ctl(n, t => 180 * Math.pow(15, P(t))); svf(x, n, cb, 2.2, 'peak', 1.5); svf(y, n, cb, 2.2, 'peak', 1.5); addTo(L, x, n); addTo(R, y, n);
  for (const f of [27.5, 28.9, 36.7]) machine(L, R, n, ctl(n, t => f * (1 + 0.35 * P(t) ** 2)), ctl(n, t => 0.2 * Math.pow(P(t), 1.2)), r, { bw: 0.8, depth: 0.5 });
  arcs(L, R, n, ctl(n, t => 2.6 + 15 * Math.pow(P(t), 1.8)), ctl(n, t => 0.3 + 0.36 * P(t)), r); scatter(L, R, n, 'spark', ctl(n, t => 2 + 260 * Math.pow(P(t), 3)), ctl(n, t => 0.1 + 0.18 * P(t)), r, { heavy: 3 });
  // final 0.35 s tightens, then stops dead
  const g = ctl(n, t => 1 + 0.5 * smooth(dur - 0.5, dur, t)); mulCtl(L, n, g); mulCtl(R, n, g); drive(L, n, 0.7); drive(R, n, 0.7); fade(L, n, 0.8, 0.006); fade(R, n, 0.8, 0.006); return level(v, -13);
}
// Air torn open: noise re-lit many times a second by an unstable arc. rate = strikes per second; every interval and every strength
// differs, so it growls and rips but never hums
function ripper(out, n, rate, amp, r, { drift = 0.3, sharp = 3.4, lo = 300, hi = 9500, tilt = 0.3 } = {}) {
  const x = buf(n); bandSum(x, null, n, BF.map(f => f < lo || f > hi ? null : Math.pow(700 / Math.max(700, f), tilt)), r); let u = 1, du = 0, k = 0;
  for (let i = 0, h = 0; i < n; h++) { const q = Math.min(n, i + HOP); let a = amp[h]; const da = (amp[h + 1] - a) / HOP; if (a < 1e-5 && amp[h + 1] < 1e-5) { i = q; u = 1; continue; }
    for (; i < q; i++, a += da, u += du) { if (u >= 1) { u = 0; du = rate[h] / SR * Math.exp(drift * gauss(r)); k = (0.35 + 0.9 * r()) * (r() < 0.06 ? 1.9 : 1); } out[i] += x[i] * a * k * (0.13 + Math.exp(-u * sharp)); } }
}
// The superweapon's beam. It strikes like lightning and stutters, runs thin and bright until it meets the planet (`touch`, s), is slammed by
// the back-pressure, then tears at the air with drop-outs, re-strikes and rips that crowd together until the supply chokes (dur−0.5 → dur+0.2).
function beamVoice(ev, r) {
  const dur = ev.dur || 5, touch = ev.touch == null ? 0.7 : ev.touch, end = dur + 0.2, burn = Math.max(touch + 0.5, dur - 0.5), v = stereo(dur + 3.4), { n, L, R } = v, x = buf(n), y = buf(n), B = t => clamp((t - burn) / (end - burn)), age = t => clamp(t / dur);
  const slow = cnoise(n, 0.9, r), wob = cnoise(n, 3.4, r), fl = turb(n, 34, 0.5, r), sw0 = turb(n, 1.7, 0.36, r), jt = cnoise(n, 4.5, r);
  // power supply: [start, length, depth] of every drop-out, and the last gasps while it burns out
  const faults = [[0.07, 0.04, 0.85], [0.175, 0.03, 0.65], [touch - 0.07, 0.064, 0.88]], gasps = [0.22, 0.47, 0.66, 0.85, 0.97].map(u => burn + (end - burn) * (u + range(r, -0.03, 0.03))); for (let t = touch + 0.55; t < burn - 0.12; t += range(r, 0.28, 1.15) * (1 - 0.45 * age(t))) faults.push([t, range(r, 0.02, 0.065), range(r, 0.5, 0.92)]);
  let cp = 0; const flow = ctl(n, (t, i) => { if (t > end + 0.01) return 0; let g = smooth(-0.001, 0.003, t); for (const [a, w, d] of faults) if (t > a && t < a + w + 0.35) g *= t < a + w ? 1 - d * smooth(a, a + 0.006, t) : 1 - d + d * smooth(a + w, a + w + 0.004, t) * (1 + 0.55 * Math.exp(-(t - a - w) / 0.055));
    const b = B(t); if (b > 0) { cp += (25 - 15 * b) * (1 + 0.35 * jt[i]) * HOP / SR; const c = cp - Math.floor(cp); g *= Math.pow(1 - b, 0.75) * (1 - Math.min(0.95, 1.5 * b) * smooth(0.25, 0.75, c)); for (const q of gasps) if (t > q) g = Math.max(g, (0.95 - 0.45 * b) * Math.min(1, (t - q) / 0.002) * Math.exp(-(t - q) / 0.045)); } return g * (1 - smooth(end - 0.004, end + 0.008, t)); });
  let tp = 0; const swell = ctl(n, (t, i) => { const u = age(t); tp += TAU * (5.5 + 6 * u) * Math.max(0.2, 1 + 0.5 * jt[i]) * HOP / SR; return sw0[i] * (1 - (0.2 + 0.22 * u) * (1 - Math.pow(0.5 + 0.5 * Math.sin(tp), 0.7))); }), go = ctl(n, (t, i) => flow[i] * swell[i] * (t < touch ? 1 : 1 - 0.6 * Math.exp(-(t - touch) / 0.8)));   // the planet's answer covers the beam for a moment
  const pitch = ctl(n, (t, i) => (1 + 0.2 * Math.exp(-t / 0.07) - (t > touch ? 0.17 * Math.exp(-(t - touch) / 0.3) : 0) + 0.13 * age(t) ** 2) * (1 - 0.6 * Math.pow(B(t), 1.4)) * (1 + 0.03 * slow[i] + 0.022 * wob[i])), load = t => t < touch ? 0.5 : 1 + 0.6 * Math.exp(-(t - touch) / 0.45);
  // roar: every band wanders on its own, so the colour never stands still
  bandSum(L, R, n, BF.map(f => { const o = Math.log2(f / 110), a = o < 0 ? Math.pow(2, o * 0.45) : Math.pow(2, -o * 0.27), tb = turb(n, clamp(f / 12, 4, 90), 0.5, r), own = cnoise(n, 1.9, r); return ctl(n, (t, i) => (f < 30 ? 0.35 : 1) * 0.27 * a * go[i] * tb[i] * Math.exp(0.3 * own[i]) * (f < 230 ? load(t) : 1)); }), r);
  // tonal core: a low cluster with narrow-band instability; intermodulates with the roar in the shared saturator
  for (const [f, a] of [[41.2, 1], [61.9, 0.8], [82.6, 0.75], [123.4, 0.55], [165.5, 0.5], [233, 0.36], [331, 0.34], [495, 0.28], [661, 0.2], [992, 0.13], [1323, 0.08]]) for (const sg of [-1, 1]) machine(x, y, n, ctl(n, (t, i) => f * pitch[i] * (1 + sg * 0.0035)), ctl(n, (t, i) => 0.72 * a * go[i] * (0.7 + 0.3 * fl[i]) * (f < 100 ? load(t) : 1)), r, { bw: 1.2 + f * 0.008, depth: 0.5, gL: 0.707 + sg * 0.25, gR: 0.707 - sg * 0.25 });
  addTo(L, x, n); addTo(R, y, n); for (const z of [L, R]) { friedlander(z, 0, 0.028, 2.4); friedlander(z, S(touch), 0.045, 2.6); } sub(L, R, 0, { f0: 110, f1: 27, tau: 0.16, atk: 0.003, dec: 0.45, a: 0.62, drv: 2.4, r }); sub(L, R, S(touch), { f0: 84, f1: 25, tau: 0.3, atk: 0.004, dec: 0.7, a: 0.66, drv: 2.4, r }); drive(L, n, 1.6, 0.9); drive(R, n, 1.6, 0.9);
  for (let i = 0; i < 3; i++) { const c = cnoise(n, 2.3, r), f = [360, 850, 2100][i], fc = ctl(n, (_, k) => f * Math.pow(2, 0.7 * c[k])); svf(L, n, fc, 1.5, 'peak', 1.1); svf(R, n, fc, 1.5, 'peak', 1.1); }
  // tearing body: three rippers (left, right, centre) that slowly take over, then single long rips across the picture
  const rag = turb(n, 5.5, 0.8, r), body = ctl(n, (t, i) => 0.36 * go[i] * rag[i] * (t < touch ? 0.6 : 0.8 + 0.4 * age(t))), c = buf(n); x.fill(0); y.fill(0); ripper(x, n, ctl(n, (t, i) => (58 + 40 * age(t)) * pitch[i]), body, r); ripper(y, n, ctl(n, (t, i) => (67 + 46 * age(t)) * pitch[i]), body, r); ripper(c, n, ctl(n, (t, i) => (39 + 30 * age(t)) * pitch[i]), body, r, { lo: 200, hi: 6000, sharp: 2.4 }); addTo(x, c, n); addTo(y, c, n);
  { const f = ctl(n, (_, i) => 1050 * Math.pow(2, 0.75 * wob[i] + 0.35 * slow[i])); svf(x, n, f, 1, 'peak', 1.6); svf(y, n, f, 1, 'peak', 1.6); }
  for (let t = 0.28; t < burn - 0.05; t += range(r, 0.16, 0.8) * (1 - 0.35 * age(t))) { const len = range(r, 0.09, 0.42), m = S(len), z = buf(m), up = r() < 0.65, f0 = logRange(r, 480, 1500), k = range(r, 2, 4.2), p = range(r, -0.75, 0.75), a = range(r, 0.6, 1.5) * (t < touch ? 0.5 : 1); ripper(z, m, ctl(m, q => (up ? 70 + 170 * q / len : 210 - 130 * q / len) * range(r, 0.9, 1.1)), ctl(m, q => a * Math.min(1, q / 0.006) * (0.55 + 0.45 * q / len) * (1 - smooth(len - 0.02, len - 0.001, q))), r, { lo: 350, hi: 10000, tilt: 0.1, sharp: 2.6 }); svf(z, m, ctl(m, q => f0 * Math.pow(k, up ? q / len : 1 - q / len)), 1.3, 'bp'); addTo(x, z, m, 2.3 * Math.cos((p + 1) * Math.PI / 4), S(t)); addTo(y, z, m, 2.3 * Math.sin((p + 1) * Math.PI / 4), S(t)); }
  arcs(x, y, n, ctl(n, (t, i) => 14 * flow[i] + 0.05), ctl(n, (t, i) => 0.34 * flow[i] + 0.02), r); drive(x, n, 1.5, 0.62); drive(y, n, 1.5, 0.62); addTo(L, x, n); addTo(R, y, n);
  const kick = ctl(n, t => 0.86 + 1.7 * Math.exp(-t / 0.15) + (t > touch ? 0.7 * Math.exp(-(t - touch) / 0.16) : 0)); mulCtl(L, n, kick); mulCtl(R, n, kick);
  // strike: lightning crack, dispersive scream of the discharge, a crack on every re-strike
  const w = S(1.1), o = { D: 0.046, refl: 3, loss: 0.5, lo: 90, hi: 9500, tilt: 0.25, r }, a1 = wire(w, o), b1 = wire(w, { ...o, D: 0.05 }); for (let i = 0; i < w && i < n; i++) { const m = sat(a1[i] * 2.4) * 0.95, d = sat(b1[i] * 1.8) * 0.4; L[i] += m + d; R[i] += m - d; }
  crack(L, R, 0, 16, 4.6, r, { hp: 280, lp: 15000, width: 0.6 }); for (const [a, l, d] of faults) crack(L, R, S(a + l), 5 + 8 * r(), 1.9 * d, r, { hp: 320, lp: 9500, width: 0.7 }); for (const q of gasps) crack(L, R, S(q), 6, 1.5, r, { hp: 350, lp: 9000, width: 0.7 });
  // first contact with the planet: a boom that comes back up the beam through the structure
  { const e = explosionVoice(r, 0.95, { dur: 5 }), g = 1.5; for (const z of [e.L, e.R]) { onePoleLP(z, e.n, 5200); } addTo(L, e.L, e.n, g, S(touch)); addTo(R, e.R, e.n, g, S(touch)); crack(L, R, S(touch), 15, 4, r, { hp: 220, lp: 10000, width: 0.7 }); }
  // the frame takes recoil at the strike, at contact and when the field collapses; then hot metal, venting coolant and a sinking rumble
  for (const [t, g] of [[0, 0.075], [touch, 0.085], [end, 0.1]]) { const k = S(t), m = n - k, e = strike(r, 4, 0.6), P = plate(r, { lo: 74, hi: 3400, n: 40, t60: 2.2, tilt: 0.1, damp: 0.5, spread: 0.7 }); for (const q of P) q.a *= g; x.fill(0); y.fill(0); modes(x, y, m, e, e.length, P); addTo(L, x, m, 1, k); addTo(R, y, m, 1, k); }
  { const k = S(end), m = n - k, q = gasVoice(r, 1.25); crack(L, R, k, 11, 2.6, r, { hp: 240, lp: 9000, width: 0.7 }); friedlander(L, k, 0.016, 1.8); friedlander(R, k, 0.016, 1.8); addTo(L, q.L, Math.min(q.n, m - S(0.06)), 0.8, k + S(0.06)); addTo(R, q.R, Math.min(q.n, m - S(0.06)), 0.8, k + S(0.06)); x.fill(0); y.fill(0);
    bandSum(x, y, m, BF.map(f => { const tb = turb(m, clamp(f / 14, 3, 30), 0.55, r); return f > 900 ? null : ctl(m, (t, i) => 0.13 * Math.pow(80 / Math.max(80, f), 0.35) * tb[i] * Math.exp(-t / (0.75 * Math.pow(90 / Math.max(90, f), 0.25)))); }), r); scatter(x, y, m, 'tick', ctl(m, t => 0.05 + 22 * Math.exp(-t / 1.1)), ctl(m, t => 0.28 * Math.exp(-t / 1.6)), r, { heavy: 2.2, lo: 0.35, hi: 1.1, spread: 1 }); addTo(L, x, m, 1, k); addTo(R, y, m, 1, k); }
  fade(L, n, 0, 1.2); fade(R, n, 0, 1.2);
  // calibrated on the running body (−16.4 LUFS), so strike and contact stand out above it
  const E = kBlocks(L, R), i0 = Math.ceil((touch + 0.5) * 10), i1 = Math.max(i0 + 1, Math.floor(burn * 10)); let e = 0; for (let i = i0; i < i1; i++) e += E[i] / (i1 - i0); const g = dB(-16.4 - lufs(e)); for (let i = 0; i < n; i++) { L[i] *= g; R[i] *= g; } return v;
}
const beamImpactLead = 0.16;    // s between the visible hit (a crack in the beam voice) and its pressure wave: a gulp, not a pause
function beamImpactVoice(r) {
  const v = stereo(9), { n, L, R } = v, bursts = [[0.02, 1], [range(r, 0.3, 0.5), 0.7], [range(r, 0.8, 1.2), 0.6], [range(r, 1.6, 2.2), 0.4]]; bandSum(L, R, n, blastEnv(n, r, { peak: 90, lowSlope: 0.6, highSlope: 0.3, tau: 0.62, tauPow: 0.3, atk: 0.04, bursts, roll: 0.22, rollTau: 2.4, sigma: 0.45, punch: 0.6 }), r); setRms(L, R, 0.02, 0.5, 0.36);
  friedlander(L, 0, 0.06, 1.4); friedlander(R, 0, 0.06, 1.4); sub(L, R, 0, { f0: 70, f1: 26, tau: 0.6, atk: 0.008, dec: 0.8, a: 0.42, drv: 2.4, r }); drive(L, n, 2.1); drive(R, n, 2.1); crunch(L, R, n, 1.7); punch(L, R, n, 0.9, 0.35); const lp = ctl(n, t => 1300 + 11000 * Math.exp(-t / 0.7)); svf(L, n, lp, 0.6, 'lp'); svf(R, n, lp, 0.6, 'lp');
  { const e = explosionVoice(r, 1, { dur: 7 }), e2 = explosionVoice(r, 0.8), d = S(bursts[1][0]); addTo(L, e.L, e.n, 1.1); addTo(R, e.R, e.n, 1.1); addTo(L, e2.L, e2.n, 0.7, d); addTo(R, e2.R, e2.n, 0.7, d); crack(L, R, 0, 20, 2.6, r, { hp: 200, lp: 11000, width: 0.7 }); crack(L, R, d, 14, 1.3, r, { hp: 180, lp: 7000, width: 0.7 }); }
  scatter(L, R, n, 'rock', ctl(n, t => 75 * smooth(0.05, 0.9, t) * Math.exp(-t / 2.6)), ctl(n, t => 0.34 * Math.exp(-t / 3)), r, { heavy: 2.6, lo: 0.2, hi: 0.9, spread: 1 }); scatter(L, R, n, 'crack', ctl(n, t => 420 / (1 + 2.5 * t)), ctl(n, t => 0.34 * Math.exp(-t / 1.6)), r, { heavy: 3.2, lo: 0.25, hi: 1, spread: 1 }); fade(L, n, 0, 2.5); fade(R, n, 0, 2.5); return level(v, -14.6);
}

/* ── planet ── */
const detonationDelay = 1.8;
// The blast. Three detonations a few frames apart, a pressure pulse with a long negative phase, a second wave, and eight seconds of falling world.
function blastVoice(r) {
  const v = stereo(13), { n, L, R } = v, a = explosionVoice(r, 1, { dur: 8 }), b = explosionVoice(r, 0.95, { dur: 7 }), c = explosionVoice(r, 0.6), bursts = [[0, 1], [0.13, 0.7], [0.37, 0.5], [1.05, 0.95], [1.9, 0.5], [2.9, 0.42], [4.4, 0.24]];
  bandSum(L, R, n, blastEnv(n, r, { peak: 140, lowSlope: 0.55, highSlope: 0.15, tau: 0.72, tauPow: 0.3, atk: 0.006, bursts, roll: 0.34, rollTau: 3.6, sigma: 0.5, punch: 1.2 }), r); setRms(L, R, 0, 0.4, 0.45);
  for (const [t, g, T] of [[0, 1.8, 0.045], [0.13, 1.3, 0.03], [1.05, 1.3, 0.05]]) { friedlander(L, S(t), T, g); friedlander(R, S(t), T, g); } sub(L, R, 0, { f0: 96, f1: 24, tau: 0.7, atk: 0.006, dec: 1.2, a: 0.62, drv: 2.2, r }); sub(L, R, S(1.05), { f0: 66, f1: 30, tau: 0.5, atk: 0.03, dec: 0.8, a: 0.3, r });
  drive(L, n, 1.5); drive(R, n, 1.5); crunch(L, R, n, 1.5); punch(L, R, n, 1.3, 0.25); const lp = ctl(n, t => 1100 + 16000 * Math.exp(-t / 1.0)); svf(L, n, lp, 0.6, 'lp'); svf(R, n, lp, 0.6, 'lp');
  const g = 1.5; addTo(L, a.L, a.n, g); addTo(R, a.R, a.n, g); addTo(L, b.L, b.n, g * 0.7, S(0.13)); addTo(R, b.R, b.n, g * 0.7, S(0.13)); addTo(L, c.L, c.n, g * 0.6, S(1.03)); addTo(R, c.R, c.n, g * 0.6, S(1.03)); crack(L, R, 0, 22, 2.8, r, { hp: 180, lp: 15000, width: 0.7 }); crack(L, R, S(0.13), 16, 0.9, r, { hp: 160, lp: 11000, width: 0.7 });
  // the planet's own voice: a huge low cluster sagging in pitch under the debris
  const x = buf(n), y = buf(n); for (const q of [1, 1.335, 1.78, 2.51, 3.2, 4.7]) machine(x, y, n, ctl(n, t => q * (31 + 24 * Math.exp(-t / 1.8))), ctl(n, t => 0.3 / Math.pow(q, 0.7) * smooth(0.1, 0.9, t) * Math.exp(-t / 3.2)), r, { bw: 3.5, depth: 0.85, gL: range(r, 0.45, 0.95), gR: range(r, 0.45, 0.95) }); drive(x, n, 2.2, 0.5); drive(y, n, 2.2, 0.5); addTo(L, x, n); addTo(R, y, n);
  scatter(L, R, n, 'rock', ctl(n, t => 150 * smooth(0.05, 0.5, t) / (1 + 0.5 * t * t * 0.5)), ctl(n, t => 0.55 * Math.exp(-t / 2.4)), r, { heavy: 2.6, lo: 0.2, hi: 0.95, spread: 1 }); scatter(L, R, n, 'crack', ctl(n, t => 900 / (1 + 2.2 * t)), ctl(n, t => 0.5 * Math.exp(-t / 1.7)), r, { heavy: 3.4, lo: 0.25, hi: 1.2, spread: 1 }); scatter(L, R, n, 'shard', ctl(n, t => 10 * smooth(1, 3, t) * Math.exp(-t / 5)), ctl(n, t => 0.05 * Math.exp(-t / 5)), r, { heavy: 2, lo: 0.25, hi: 0.8, spread: 1 });
  slap(v, r, { n: 4, t0: 0.18, t1: 0.42, g: 0.3, fc: 1000 }); fade(L, n, 0, 3.5); fade(R, n, 0, 3.5); return level(v, -1.5);
}
// What is left while the film holds its breath: a thin, very quiet cluster of near-inaudible high tones and air going the wrong way
function holdVoice(r, dur) {
  const v = stereo(dur), { n, L, R } = v; for (const [f, a] of [[3127, 0.4], [3141.5, 0.36], [4683, 0.3], [6271, 0.22], [6297, 0.2], [8390, 0.12]]) machine(L, R, n, ctl(n, t => f * (1 - 0.012 * t)), ctl(n, t => 0.04 * a * smooth(0.02, 0.35, t) * (0.45 + 0.55 * smooth(0, dur, t))), r, { bw: 2.2, depth: 0.85, gL: range(r, 0.3, 1), gR: range(r, 0.3, 1) });
  suck(L, R, n, dur * 0.72, 0.045, r, { f0: 60, f1: 1500, gap: 0.05 }); fade(L, n, 0.02, 0.01); fade(R, n, 0.02, 0.01); return level(v, -33);
}
function shockwaveVoice(r, s) {
  const pre = 1.3, v = stereo(pre + 5), at = v.at = S(pre), { n, L, R } = v, x = buf(n), y = buf(n);
  bandSum(L, R, n, BF.map(f => { const tb = turb(n, clamp(f / 20, 4, 50), 0.4, r); return ctl(n, (t, i) => { const u = t - pre; return u > 0 ? 0 : 0.055 * (f < 30 ? 0.4 : 1) * Math.pow(120 / Math.max(120, f), 0.3) * Math.exp(u * (2.6 + Math.log2(f / 20) * 0.45)) * tb[i]; }); }), r); const fc = ctl(n, t => 150 * Math.pow(14, clamp(t / pre))); svf(L, n, fc, 1.2, 'peak', 1.4); svf(R, n, fc, 1.2, 'peak', 1.4); for (let i = 0; i < S(0.006); i++) { const k = 1 - i / S(0.006); L[at - S(0.006) + i] *= k; R[at - S(0.006) + i] *= k; }
  const e = explosionVoice(r, 0.92); addTo(L, e.L, e.n, 2.4, at); addTo(R, e.R, e.n, 2.4, at); friedlander(L, at, 0.022, 1.4); friedlander(R, at, 0.022, 1.4); sub(L, R, at, { f0: 90, f1: 30, tau: 0.2, atk: 0.005, dec: 0.45, a: 0.34, drv: 2.4, r }); drive(L, n, 1.25); drive(R, n, 1.25); crunch(L, R, n, 1.5); crack(L, R, at, 14, 3.4, r, { hp: 260, lp: 13000, width: 0.7 }); crack(L, R, at + S(0.07), 9, 1.4, r, { hp: 220, lp: 8000, width: 0.7 });
  // everything bolted to the hull rattles against its mounts, chatter slowing as it dies
  for (let i = 0; i < 9; i++) { const m = n - at, ex = buf(m), P = plate(r, { lo: logRange(r, 150, 900), hi: 5200, n: 9, t60: 0.13, tilt: 0.3, spread: 0.3 }), pan = range(r, -0.9, 0.9), T = range(r, 0.6, 1.5), f0 = range(r, 13, 31); let t = range(r, 0.04, 0.22); for (const q of P) { q.a *= 0.12; q.pan = pan; } while (t < 3.2) { const st = strike(r, range(r, 0.4, 1.4), 0.7), a = Math.exp(-t / T) * (1 - smooth(0.5 + 0.5 * T, 1.4 + 1.2 * T, t)) * Math.pow(range(r, 0.3, 1), 1.8); if (a > 0.004) addTo(ex, st, st.length, a, S(t)); t += 1 / (f0 * (0.35 + 0.65 * Math.exp(-t / 1.4))) * range(r, 0.6, 1.5); } modes(x, y, m, ex, m, P); }
  addTo(L, x, n - at, 1, at); addTo(R, y, n - at, 1, at); const g = groanVoice(r, 2.4, 0.9); addTo(L, g.L, g.n, 0.9, at + S(0.45)); addTo(R, g.R, g.n, 0.9, at + S(0.45)); fade(L, n, 0.2, 1); fade(R, n, 0.2, 1); return level(v, -9.5);
}

/* ═════════════════════════ score ═════════════════════════ */
const NOTE = { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 };
// 'D2', 'Bb3', 'F#1' or a MIDI number → MIDI number
const midi = x => { if (typeof x === 'number') return x; const m = /^([a-gA-G])([#b]?)(-?\d)$/.exec(String(x).trim()); return m ? NOTE[m[1].toLowerCase()] + (m[2] === '#' ? 1 : m[2] === 'b' ? -1 : 0) + 12 * (+m[3] + 1) : 38; };
const hz = m => 440 * Math.pow(2, (m - 69) / 12);
const tables = new Map();
// Band-limited single-cycle wave with harmonic amplitudes spec(h, hz); keyed by note so nothing aliases
function table(key, f0, spec, fMax = 9000) { const k = key + '|' + f0.toFixed(2); let t = tables.get(k); if (t) return t; const N = 2048, r = rng(strHash(key) + 3); t = new Float32Array(N + 1); const H = Math.min(90, Math.floor(fMax / f0)); for (let h = 1; h <= H; h++) { const a = spec(h, h * f0); if (!a) continue; const ph = r() * 0.9 * Math.min(1, h / 5); for (let i = 0; i < N; i++) t[i] += a * Math.sin(TAU * h * i / N + ph); } let e = 0; for (let i = 0; i < N; i++) e += t[i] * t[i]; e = 1 / Math.sqrt(e / N || 1); for (let i = 0; i < N; i++) t[i] *= e; t[N] = t[0]; tables.set(k, t); return t; }
function osc(L, R, at, n, tb, freq, amp, gl, gr, ph, tb2 = null, mixc = null) {
  ph *= 2048; const k = 2048 / SR; n = Math.min(n, L.length - at);
  for (let i = 0, h = 0; i < n; h++) { const e = Math.min(n, i + HOP); let d = freq[h] * k, a = amp[h], w = mixc ? mixc[h] : 0; const dd = (freq[h + 1] - freq[h]) * k / HOP, da = (amp[h + 1] - a) / HOP; if (a < 1e-6 && da <= 0) { ph = (ph + d * HOP) % 2048; i = e; continue; }
    if (tb2) for (; i < e; i++) { const j = ph | 0, f = ph - j, y = ((tb[j] + (tb[j + 1] - tb[j]) * f) * (1 - w) + (tb2[j] + (tb2[j + 1] - tb2[j]) * f) * w) * a; L[at + i] += y * gl; R[at + i] += y * gr; ph += d; d += dd; a += da; if (ph >= 2048) ph -= 2048; }
    else for (; i < e; i++) { const j = ph | 0, y = (tb[j] + (tb[j + 1] - tb[j]) * (ph - j)) * a; L[at + i] += y * gl; R[at + i] += y * gr; ph += d; d += dd; a += da; if (ph >= 2048) ph -= 2048; } }
}
const cents = c => Math.pow(2, c / 1200);
function stringsVoice(ev, r) {
  // notes: [50,57,62] = one chord; [[…],[…]] = progression spread over dur
  let ch = ev.notes || [38, 50, 57, 62, 65]; if (!Array.isArray(ch[0])) ch = [ch]; const dur = ev.dur || 12, rel = 2.2, v = stereo(dur + rel + 0.5), { n, L, R } = v, seg = dur / ch.length, cx = buf(n), cy = buf(n);
  const swell = cnoise(n, 0.28, r);
  ch.forEach((c, ci) => { const notes = c.map(midi).sort((a, b) => a - b), t0 = ci * seg, len = seg + rel, at = S(t0), m = Math.min(n - at, S(len)); notes.forEach((nt, ni) => { const f0 = hz(nt), T = table('bow', f0, (h, f) => Math.pow(h, -1.05) * (1 + 0.35 * Math.sin(h * 2.4)) / (1 + Math.pow(f / 3800, 2)), 9500), V2 = table('vox', f0, (h, f) => Math.pow(h, -1.3) * (0.15 + Math.exp(-Math.pow((f - 480) / 260, 2)) + 0.55 * Math.exp(-Math.pow((f - 820) / 220, 2)) + 0.18 * Math.exp(-Math.pow((f - 2650) / 420, 2))), 5000), base = nt < 48 ? 0.55 : 0, place = clamp((nt - 52) / 30, -1, 1);
      const entry = range(r, 0, 0.35) + (ci ? 0 : ni * 0.45), atk = range(r, 1.1, 1.9), players = nt < 48 ? 3 : 5;
      for (let p = 0; p < players; p++) { const det = gauss(r) * 5, vr = range(r, 4.6, 5.9), vd = range(r, 5, 13) * (nt < 48 ? 0.5 : 1), vp = r() * TAU, drift = cnoise(m, 0.8, r), bow = cnoise(m, 1.4, r), pan = clamp(-place * 0.55 + gauss(r) * 0.28, -0.9, 0.9), ph = r(), e0 = entry + range(r, 0, 0.12);
        const F = ctl(m, (t, i) => f0 * cents(det + 3.5 * drift[i] + vd * smooth(0.7, 2.2, t - e0) * Math.sin(TAU * vr * t + vp + 0.6 * drift[i])));
        const E = ctl(m, (t, i) => { const u = t - e0; return (0.2 + base * 0.12) / Math.sqrt(players) * smooth(0, atk, u) * (1 - smooth(len - rel, len, t)) * (0.86 + 0.16 * bow[i]) * (0.88 + 0.12 * swell[Math.min(swell.length - 1, i + ((at / HOP) | 0))]); });
        osc(L, R, at, m, T, F, E, Math.cos((pan + 1) * Math.PI / 4), Math.sin((pan + 1) * Math.PI / 4), ph); if (p < 2 && nt >= 45) osc(cx, cy, at, m, V2, F, E, Math.cos((1 - pan) * Math.PI / 4), Math.sin((1 - pan) * Math.PI / 4), 1 - ph); }
    }); });
  // instrument bodies: fixed resonances under moving pitch give each vibrato its shimmer
  for (const x of [L, R]) { for (const [f, q, g] of [[275, 2.4, 0.7], [460, 3, 0.55], [1050, 3, 0.4], [2500, 2, 0.4]]) svf(x, n, f * range(r, 0.96, 1.04), q, 'peak', g); svf(x, n, ctl(n, (t, i) => 2700 + 700 * swell[i] * 0.6), 0.55, 'lp'); }
  bandSum(L, R, n, BF.map(f => f < 700 || f > 6500 ? null : ctl(n, (t, i) => 0.0065 * smooth(0.2, 1.5, t) * (1 - smooth(dur, dur + rel, t)) * (0.8 + 0.3 * swell[i]))), r); // bow hair
  addTo(L, cx, n, 0.55); addTo(R, cy, n, 0.55); onePoleHP(L, n, 45); onePoleHP(R, n, 45); fade(L, n, 0.05, 0.6); fade(R, n, 0.05, 0.6); return level(v, -26);
}
function droneVoice(ev, r) {
  const dur = ev.dur || 12, v = stereo(dur + 1.5), { n, L, R } = v, f0 = hz(midi(ev.note == null ? 26 : ev.note)), env = t => smooth(0, Math.min(2.4, dur * 0.3), t) * (1 - smooth(dur - Math.min(2.5, dur * 0.25), dur + 1.3, t)), breath = cnoise(n, 0.18, r), x = buf(n), y = buf(n);
  for (const [q, a] of [[1, 1], [2, 0.75], [3, 0.42], [4, 0.36], [5, 0.12], [6, 0.17], [8, 0.1], [9, 0.05], [12, 0.045]]) for (const sg of [-1, 1]) { const own = cnoise(n, 0.16 + 0.02 * q, r); machine(x, y, n, ctl(n, t => f0 * q * (1 + sg * 0.0011)), ctl(n, (t, i) => 0.3 * a * env(t) * clamp(0.65 + 0.45 * own[i], 0, 1.8)), r, { bw: 0.5 + q * 0.1, depth: 0.45, gL: 0.707 + sg * 0.3 * Math.min(1, q / 3), gR: 0.707 - sg * 0.3 * Math.min(1, q / 3) }); }
  drive(x, n, 1.4); drive(y, n, 1.4); const fc = ctl(n, (t, i) => 420 * Math.pow(2, 0.7 * breath[i])); svf(x, n, fc, 0.8, 'lp'); svf(y, n, fc, 0.8, 'lp'); addTo(L, x, n); addTo(R, y, n);
  // bowed-metal air around the harmonics
  const z = buf(n), w = buf(n); bandSum(z, w, n, BF.map(f => f < 120 || f > 3000 ? null : 0.5), r); const acc = [buf(n), buf(n)], tmp = buf(n); for (const q of [4, 6, 8, 12, 16]) for (const [s, d] of [[z, acc[0]], [w, acc[1]]]) { svf(s, n, f0 * q, 45, 'bp', 1, tmp); addTo(d, tmp, n, 0.5 / Math.sqrt(q)); } const e2 = ctl(n, (t, i) => env(t) * clamp(0.5 + 0.5 * breath[Math.max(0, i - 700)])); mulCtl(acc[0], n, e2); mulCtl(acc[1], n, e2); addTo(L, acc[0], n, 0.55); addTo(R, acc[1], n, 0.55); fade(L, n, 0.3, 0.8); fade(R, n, 0.3, 0.8); return level(v, -31);
}
function braamVoice(ev, r) {
  const nt = midi(ev.note == null ? 38 : ev.note), dur = ev.dur || 3.8, v = stereo(dur + 1.2), { n, L, R } = v, x = buf(n), y = buf(n), e = t => smooth(0, 0.10, t) * (0.72 + 0.28 * smooth(0.08, 0.55, t)) * Math.exp(-Math.max(0, t - 0.7) / (dur * 0.33)) * (1 - smooth(dur * 0.8, dur + 1, t));
  for (const [o, a, k] of [[-12, 0.9, 3], [0, 1, 4], [7, 0.4, 2], [12, 0.55, 3]]) { const f0 = hz(nt + o), dark = table('hornD', f0, h => Math.pow(h, -1.9), 3000), bright = table('hornB', f0, (h, f) => Math.pow(h, -0.55) / (1 + Math.pow(f / 2600, 3)) * (1 + 0.6 * Math.exp(-Math.pow((f - 1250) / 420, 2))), 8000);
    for (let p = 0; p < k; p++) { const det = gauss(r) * 7, late = range(r, 0, 0.045), sc = range(r, -90, -30), dr = cnoise(n, 1.5, r), gr = cnoise(n, 26, r), pan = range(r, -0.75, 0.75); osc(x, y, 0, n, dark, ctl(n, (t, i) => f0 * cents(det + 5 * dr[i] + 6 * gr[i] * e(t) + sc * Math.exp(-Math.max(0, t - late) / 0.05))), ctl(n, (t, i) => 0.17 * a * e(t - late) * (1 + 0.07 * gr[i])), Math.cos((pan + 1) * Math.PI / 4), Math.sin((pan + 1) * Math.PI / 4), r(), bright, ctl(n, (t, i) => clamp(Math.pow(e(t - late), 2.2) * (0.85 + 0.1 * dr[i])))); } }
  drive(x, n, 2, 0.6); drive(y, n, 2, 0.6); bandSum(x, y, n, BF.map(f => f < 300 || f > 5000 ? null : ctl(n, t => 0.02 * e(t))), r); const fc = ctl(n, t => 350 + 3600 * Math.pow(e(t), 1.6)); svf(x, n, fc, 0.7, 'lp'); svf(y, n, fc, 0.7, 'lp'); addTo(L, x, n); addTo(R, y, n);
  machine(L, R, n, hz(nt - 24 < 21 ? nt - 12 : nt - 24), ctl(n, t => 0.3 * e(t)), r, { bw: 0.5, depth: 0.2 }); sub(L, R, 0, { f0: 75, f1: hz(nt - 12), tau: 0.05, atk: 0.004, dec: 0.25, a: 0.35, r }); fade(L, n, 0.004, 0.7); fade(R, n, 0.004, 0.7); return level(v, -18);
}
// Low ostinato: col-legno/spiccato low strings and a soft big drum
function pulseHit(r, f0, drum) {
  const v = stereo(drum ? 1.6 : 0.7), { n, L, R } = v; if (drum) { const e = strike(r, 4, 0.25), P = [[1, 1, 0.75], [1.59, 0.6, 0.4], [2.14, 0.4, 0.3], [2.3, 0.32, 0.26], [2.65, 0.22, 0.2], [2.92, 0.2, 0.17], [3.6, 0.12, 0.12]].map(([q, a, t]) => ({ f: f0 * q * (1 + 0.01 * gauss(r)), a: a * 0.5, t60: t * 1.3, pan: (r() - 0.5) * 0.5 })); modes(L, R, n, e, e.length, P); sub(L, R, 0, { f0: f0 * 1.7, f1: f0 * 0.98, tau: 0.03, atk: 0.003, dec: 0.2, a: 0.5, r }); bandSum(L, R, n, BF.map(f => f < 200 || f > 4000 ? null : ctl(n, t => 0.09 * Math.exp(-t / 0.018))), r); fade(L, n, 0, 0.3); fade(R, n, 0, 0.3); return level(v, -24); }
  const w = table('bass', f0, (h, f) => Math.pow(h, -1.1) * Math.abs(Math.sin(h * 0.42)) / (1 + Math.pow(f / 1800, 2)), 6000); for (let p = 0; p < 4; p++) { const d = gauss(r) * 6, pan = range(r, -0.5, 0.5), l = range(r, 0, 0.012); osc(L, R, 0, n, w, ctl(n, t => f0 * cents(d + 25 * Math.exp(-t / 0.02))), ctl(n, t => 0.25 * smooth(l, l + 0.012, t) * Math.exp(-Math.max(0, t - l) / 0.13)), Math.cos((pan + 1) * Math.PI / 4), Math.sin((pan + 1) * Math.PI / 4), r()); }
  const fc = ctl(n, t => 260 + 1500 * Math.exp(-t / 0.05)); svf(L, n, fc, 0.8, 'lp'); svf(R, n, fc, 0.8, 'lp'); bandSum(L, R, n, BF.map(f => f < 250 || f > 6000 ? null : ctl(n, t => 0.05 * smooth(0, 0.004, t) * Math.exp(-t / 0.022))), r); fade(L, n, 0.002, 0.2); fade(R, n, 0.002, 0.2); return level(v, -27);
}
function riserVoice(ev, r) {
  const dur = ev.dur || 6, v = stereo(dur), { n, L, R } = v, P = t => clamp(t / dur), x = buf(n), y = buf(n), f0 = hz(midi(ev.note == null ? 50 : ev.note)); bandSum(x, y, n, BF.map(f => { const on = clamp(Math.log2(f / 90) / 9) * 0.7, tb = turb(n, 14, 0.3, r); return f < 90 ? null : ctl(n, (t, i) => 0.2 * Math.pow(P(t), 2) * smooth(on, on + 0.4, P(t)) * tb[i]); }), r); const fc = ctl(n, t => 300 * Math.pow(14, P(t))); svf(x, n, fc, 1.8, 'bp'); svf(y, n, fc, 1.8, 'bp'); addTo(L, x, n, 0.8); addTo(R, y, n, 0.8);
  // string cluster sliding apart, bowed tremolo speeding up
  const T = table('bow', f0, (h, f) => Math.pow(h, -1.05) * (1 + 0.35 * Math.sin(h * 2.4)) / (1 + Math.pow(f / 3800, 2)), 7000); for (let i = 0; i < 10; i++) { const s = i * 0.45 - 2, up = range(r, 9, 14), dr = cnoise(n, 1.2, r), pan = range(r, -0.85, 0.85), tp = r() * TAU, trem = range(r, 0.85, 1.15); let ph = tp; const A2 = ctl(n, t => { ph += TAU * (4.5 + 8 * P(t)) * trem * HOP / SR; return 0.07 * Math.pow(P(t), 1.5) * (0.7 + 0.3 * Math.sin(ph)); }); osc(L, R, 0, n, T, ctl(n, (t, k) => f0 * Math.pow(2, (s + up * Math.pow(P(t), 1.8) + 0.12 * dr[k]) / 12)), A2, Math.cos((pan + 1) * Math.PI / 4), Math.sin((pan + 1) * Math.PI / 4), r()); }
  const lp = ctl(n, t => 500 + 5200 * P(t) ** 2); svf(L, n, lp, 0.6, 'lp'); svf(R, n, lp, 0.6, 'lp'); fade(L, n, 0.5, 0.012); fade(R, n, 0.5, 0.012); return level(v, -21);
}
function pianoVoice(ev, r) {
  const nt = midi(ev.note == null ? 62 : ev.note), f0 = hz(nt), v = stereo(ev.dur || 7), { n, L, R } = v, B = 0.00035 * Math.pow(2, (nt - 60) / 14), T = clamp(9 * Math.pow(2, -(nt - 50) / 20), 2, 14);
  for (let h = 1; h <= 16; h++) { const f = h * f0 * Math.sqrt(1 + B * h * h); if (f > 5200) break; const a = Math.pow(h, -1.25) * (0.35 + Math.abs(Math.sin(Math.PI * h / 7.6))) * Math.exp(-f / 1050) * range(r, 0.8, 1.2), ts = T / (1 + 0.32 * (h - 1)), tf = ts * 0.17; for (const sg of [-1, 1]) partial(L, R, n, f * cents(sg * range(r, 0.3, 0.9)), ctl(n, t => 0.2 * a * (1 - Math.exp(-t / 0.0045)) * (0.62 * Math.exp(-6.9 * t / tf) + 0.38 * Math.exp(-6.9 * t / ts))), 0.707 + sg * 0.16, 0.707 - sg * 0.16, r() * 0.6); }
  // felt and key-bed: the small wooden noises that make it a real instrument in a real room
  bandSum(L, R, n, BF.map(f => f < 80 || f > 2600 ? null : ctl(n, t => 0.013 * Math.pow(200 / Math.max(200, f), 0.8) * (1 - Math.exp(-t / 0.002)) * Math.exp(-t / 0.028))), r); const e = strike(r, 5, 0.3); modes(L, R, n, e, e.length, [{ f: 96, t60: 0.11, a: 0.02 }, { f: 171, t60: 0.09, a: 0.015 }, { f: 288, t60: 0.06, a: 0.01 }]); fade(L, n, 0, 1); fade(R, n, 0, 1); return level(v, -25);
}

/* ═════════════════════════ event handlers ═════════════════════════ */
// Each handler turns one event into `put(voice, time, options)` calls. Only ev and its own rng are used → order-independent.
const SCORE = new Set(['drone', 'pulse', 'braam', 'riser', 'strings', 'piano']);
// Sync points the picture can use: seconds after ev.t of each locking clank / rock crack, with strength 0..1
A.clankTimes = ev => { const q = unfoldSchedule(ev); return q.moves.map(m => ({ t: m.lock, a: q.ring - m.lock < 0.03 ? 1 : { arm: 0.85, inner: 0.45, wing: 0.55 }[m.kind] })).sort((a, b) => a.t - b.t); };
A.crackTimes = ev => { const dur = ev.dur || 8, r = rng(hash(ev.seed || 1, 78)), o = []; let t = range(r, 0.05, 0.3), first = true; while (t < dur - 0.4) { o.push({ t, a: first ? 1 : 0.35 + 0.65 * Math.pow(r(), 1.4) }); first = false; t += 0.28 + -Math.log(1 - r() * 0.95) * 0.75; } return o; };
A.detonationDelay = detonationDelay; A.beamImpactLead = beamImpactLead;

// 0..1: how much of a story moment an explosion is (the director marks those with a gain of 1 or more, background fire gets 0.8 and less)
const hero = ev => smooth(0.82, 1.16, ev.gain == null ? 1 : ev.gain);
// pool index that walks through all variants in film order, so shots that follow each other never use the same buffer (_k = running number per type)
const turn = (ev, N, step, r) => { const q = (r() * N) | 0; return ev._k == null ? q : (ev._k * step) % N; };
const H = {
  ambience(ev, r, put) {
    const dur = ev.dur || 10, v = stereo(dur), { n, L, R } = v, W = [0.35, 0.8, 0.85, 0.6, 0.34, 0.2, 0.12, 0.065, 0.036, 0.02, 0.011, 0.007, 0.004, 0.002, 0]; bandSum(L, R, n, BF.map((f, b) => { if (!W[b]) return null; const c = cnoise(n, f < 200 ? 0.35 : 0.13, r); return ctl(n, (_, i) => W[b] * clamp(1 + 0.32 * c[i], 0.2, 2)); }), r);
    for (const [f, a] of [[49.4, 0.42], [58.7, 0.28], [98.9, 0.2], [148.1, 0.1], [197.6, 0.05], [396, 0.012]]) machine(L, R, n, f, a, r, { bw: 0.35, depth: 0.55, gL: range(r, 0.5, 0.9), gR: range(r, 0.5, 0.9) }); fade(L, n, Math.min(2.5, dur * 0.3), Math.min(2.5, dur * 0.3)); fade(R, n, Math.min(2.5, dur * 0.3), Math.min(2.5, dur * 0.3)); level(v, -47); put(v, ev.t, { space: 0, hull: 0.1 });
    // the ship settling: a rare soft tick or knock, far down some corridor
    for (let t = range(r, 1.5, 4); t < dur - 2; t += range(r, 3, 8)) put(pooled('settle', (r() * 5) | 0, q => { const u = stereo(1.2), e = strike(q, range(q, 2, 6), 0.4); modes(u.L, u.R, u.n, e, e.length, plate(q, { lo: range(q, 110, 260), hi: 1500, n: 10, t60: 0.35, tilt: 0.9 })); fade(u.L, u.n, 0, 0.3); fade(u.R, u.n, 0, 0.3); return level(u, -42); }), ev.t + t, { gain: range(r, 0.3, 0.9), pan: range(r, -0.8, 0.8), rate: range(r, 0.7, 1.4), space: 0, hull: 1.1, lp: 1800 });
  },
  flyover(ev, r, put) { put(flyoverVoice(ev, r), ev.t, { space: 0.12, hull: 0.16, dist: ev.dist, noPan: true }); },
  flyby(ev, r, put) { put(flybyVoice(ev, r), ev.t, { space: 0.14, dist: ev.dist, noPan: true }); },
  engine(ev, r, put) { put(engineVoice(ev, r), ev.t, { space: 0.05, hull: 0.10 }); },
  cannon(ev, r, put) { const rate = ev.rate || 11, k = Math.max(1, Math.round((ev.dur || 0.5) * rate)), kind = ev.kind || 'kestrel'; let last = -1; for (let i = 0; i < k; i++) { let q = (r() * 8) | 0; if (q === last) q = (q + 3) % 8; last = q; put(pooled('cannon-' + kind, q, z => cannonVoice(z, kind)), ev.t + (i + (i ? 0.14 * (r() - 0.5) : 0)) / rate, { gain: range(r, 0.82, 1.08), rate: range(r, 0.94, 1.06), pan: (ev.pan || 0) + (i & 1 ? 0.18 : -0.18), space: 0.16, hull: 0.08 }); } },
  turret(ev, r, put) { const s = ev.size == null ? 0.7 : ev.size, b = s < 0.4 ? 0.25 : s < 0.75 ? 0.6 : 0.95; put(pooled('turret' + b, turn(ev, 9, 4, r), z => turretVoice(z, b)), ev.t, { gain: dB(lerp(-8, 0, s)), rate: Math.pow(2, (b - s) * 0.5) * range(r, 0.92, 1.08), space: 0.3 }); },
  bolt(ev, r, put) { const p0 = ev.pan0 != null ? ev.pan0 : clamp((ev.pan || 0) - 0.75 * (r() < 0.5 ? 1 : -1), -1, 1), p1 = ev.pan1 != null ? ev.pan1 : clamp(2 * (ev.pan || 0) - p0, -1, 1); put(pooled('bolt', turn(ev, 12, 5, r), boltVoice), ev.t, { rate: range(r, 0.82, 1.22), pan0: p0, pan1: p1, space: 0.14 }); },
  hit(ev, r, put) { const s = ev.size == null ? 0.5 : ev.size, b = s < 0.35 ? 0.2 : s < 0.7 ? 0.5 : 0.85; put(pooled('hit' + b, turn(ev, 8, 3, r), z => hitVoice(z, b)), ev.t, { gain: dB(lerp(-7, 1, s)), rate: Math.pow(2, (b - s) * 0.6) * range(r, 0.88, 1.13), space: 0.14, hull: 0.34 }); },
  explosion(ev, r, put) {
    const s = ev.size == null ? 0.5 : clamp(ev.size), B = [0.08, 0.25, 0.42, 0.6, 0.78, 0.95]; let b = 0; for (let i = 1; i < 6; i++) if (Math.abs(B[i] - s) < Math.abs(B[b] - s)) b = i; const V0 = (i, k = (r() * 7) | 0) => pooled('explosion' + i, k, z => explosionVoice(z, B[i])), h = hero(ev), dd = -0.2 * h - 0.1 * s, g = dB(lerp(-12, 0, Math.pow(s, 0.8)) + 5 * h), rt = Math.pow(2, (B[b] - s) * 0.6);
    put(V0(b, turn(ev, 7, 3, r)), ev.t, { gain: g, rate: rt * range(r, 0.88, 1.12), ddist: dd, space: 0.34 }); if (h > 0.5) put(V0(Math.min(5, b + 2)), ev.t + 0.012, { gain: g * 0.75 * h, rate: range(r, 0.9, 1.1), ddist: dd, space: 0.4 }); if (b > 1 || r() < 0.4) put(V0(Math.max(0, b - 1 - ((r() * 2) | 0))), ev.t + range(r, 0.03, 0.09) * (1 + 2 * s), { gain: g * range(r, 0.3, 0.55), rate: rt * range(r, 0.78, 1.2), dpan: range(r, -0.5, 0.5), ddist: dd, space: 0.4 });
  },
  reactor(ev, r, put) { put(reactorVoice(r, ev.size == null ? 1 : ev.size), ev.t, { ddist: -0.26 * hero(ev), space: 0.4 }); },
  groan(ev, r, put) { put(groanVoice(r, ev.dur || 3, ev.size == null ? 0.6 : ev.size), ev.t, { space: 0.2, hull: 0.55 }); },
  jump(ev, r, put) { const s = ev.size == null ? 0.7 : ev.size; put(pooled('jump', (r() * 4) | 0, z => jumpVoice(z, 0.7)), ev.t, { gain: dB(lerp(-9, 1.5, s)), rate: Math.pow(2, (0.7 - s) * 0.5) * range(r, 0.92, 1.08), space: 0.45 }); },
  debris(ev, r, put) {
    const dur = ev.dur || 3, v = stereo(dur + 0.9), { n, L, R } = v, busy = turb(n, 1.4, 0.7, r), win = ctl(n, t => smooth(0, Math.min(0.3, dur * 0.2), t) * (1 - smooth(dur * 0.55, dur, t))); scatter(L, R, n, 'tick', ctl(n, (_, i) => 11 * busy[i] * win[i] + 0.02), 0.5, r, { heavy: 2.4, lo: 0.4, hi: 1.7, spread: 1 }); scatter(L, R, n, 'shard', ctl(n, (_, i) => 3.2 * busy[i] * win[i] + 0.02), 0.42, r, { heavy: 1.8, lo: 0.3, hi: 1.1, spread: 1 }); scatter(L, R, n, 'rock', ctl(n, (_, i) => 5 * busy[i] * win[i] + 0.02), 0.6, r, { heavy: 2, lo: 0.4, hi: 1.1, spread: 0.9 });
    const P = grains('tick'); for (let i = 0, k = Math.round(dur * 0.9); i < k; i++) { const x = pick(r, P), rt = range(r, 0.4, 1), pan = range(r, -1, 1), gl = Math.cos((pan + 1) * Math.PI / 4), gr = Math.sin((pan + 1) * Math.PI / 4); let t = range(r, 0, dur * 0.7), dt = range(r, 0.09, 0.28), a = 0.06 + 0.3 * Math.pow(r(), 2); for (let j = 0; j < 9 && dt > 0.018; j++) { const at = S(t), m = Math.min(n - at, Math.floor((x.length - 2) / rt)); for (let q = 0; q < m; q++) { const y = x[(q * rt) | 0] * a; L[at + q] += y * gl; R[at + q] += y * gr; } t += dt; dt *= range(r, 0.6, 0.78); a *= 0.72; } }   // pieces bouncing to rest
    for (let i = 0, k = Math.round(dur * 0.8); i < k; i++) { const e = strike(r, range(r, 1.5, 5), 0.5), P2 = plate(r, { lo: range(r, 90, 230), hi: 2200, n: 12, t60: 0.5, tilt: 0.6, spread: 0.4 }), at = S(range(r, 0.05, dur * 0.8)), g = 0.02 + 0.09 * Math.pow(r(), 2); for (const q of P2) q.a *= g; const m = n - at, x = buf(m), y = buf(m); modes(x, y, m, e, e.length, P2); addTo(L, x, m, 1, at); addTo(R, y, m, 1, at); }
    fade(L, n, 0, 0.3); fade(R, n, 0, 0.3); level(v, -22.5); put(v, ev.t, { space: 0.05, hull: 0.5 });
  },
  alarm(ev, r, put) {
    const dur = ev.dur || 5, v = stereo(dur + 0.4), { n, L, R } = v, cyc = range(r, 1.5, 1.7), x = buf(n), jit = cnoise(n, 9, r), P = t => { const q = Math.floor(t / cyc); return [q, t - q * cyc]; };   // a tired electromechanical horn: motor spins up, holds, sags
    const f = ctl(n, (t, i) => { const [, u] = P(t); return 246 * (0.62 + 0.38 * (1 - Math.exp(-u / 0.07))) * (u > 0.82 ? Math.exp(-(u - 0.82) * 1.1) : 1) * (1 + 0.006 * jit[i]); }), a = ctl(n, t => { const [, u] = P(t); return smooth(0, 0.05, u) * (1 - smooth(0.82, 1.02, u)) * (t > dur - 0.1 ? 0 : 1); }); for (let h = 1; h <= 15; h++) { const F = f.map(q => q * h), g = [0, 0.4, 0.7, 1, 0.85, 0.5, 0.6, 0.45, 0.3, 0.32, 0.2, 0.16, 0.12, 0.1, 0.07, 0.05][h]; partial(x, null, n, F, a.map(q => q * g * 0.4), 1, 0, r() * TAU); }
    drive(x, n, 2.2); svf(x, n, 760, 2.4, 'peak', 1.4); svf(x, n, 1480, 3, 'peak', 0.9); svf(x, n, 420, 0.7, 'hp'); svf(x, n, 1700, 0.7, 'lp'); svf(x, n, 2400, 0.7, 'lp'); L.set(x); R.set(x); level(v, -33); put(v, ev.t, { gain: 0.55, space: 0.1, hull: 1.1 });
  },
  unfold(ev, r, put) { unfoldVoice(ev, r, put); },
  charge(ev, r, put) { put(chargeVoice(ev, r), ev.t, { space: 0.07 }); },
  beam(ev, r, put) { put(beamVoice(ev, r), ev.t, { space: 0.28 }); },
  beamImpact(ev, r, put) { put(beamImpactVoice(r), ev.t + (ev.lead == null ? beamImpactLead : ev.lead), { space: 0.35 }); },
  crustcrack(ev, r, put) {
    const dur = ev.dur || 8, v = stereo(dur + 2), { n, L, R } = v, E = ctl(n, t => smooth(0, 0.8, t) * (1 - smooth(dur - 0.8, dur + 1.6, t))), heave = turb(n, 0.9, 0.5, r); bandSum(L, R, n, BF.map(f => { const tb = turb(n, clamp(f / 16, 2.5, 45), 0.6, r); return f > 2500 ? null : ctl(n, (_, i) => (f < 30 ? 0.3 : 0.6) * Math.pow(50 / Math.max(50, f), 0.6) * E[i] * tb[i] * heave[i]); }), r); drive(L, n, 1.3); drive(R, n, 1.3);
    const m = nCtl(n), f = new Float32Array(m), am = new Float32Array(m), nz = cnoise(n, 1.1, r); for (let i = 0; i < m; i++) { f[i] = clamp(17 + 8 * nz[i], 5, 45); am[i] = 0.3 * E[i] * clamp(0.3 + 0.7 * nz[i], 0, 1.5); } const P = plate(r, { lo: 34, hi: 620, n: 18, t60: 0.16, tilt: 0.7, damp: 0.4, spread: 0.6 }); stickSlip(L, R, 0, n - S(1), f, am, P, r, 0.3); scatter(L, R, n, 'rock', ctl(n, (_, i) => 26 * E[i] * heave[i] + 0.02), 0.32, r, { heavy: 3, lo: 0.18, hi: 0.8, spread: 1 });   // plates grinding, boulders
    fade(L, n, 0.2, 1); fade(R, n, 0.2, 1); level(v, -23); put(v, ev.t, { space: 0.25 }); for (const c of A.crackTimes(ev)) put(pooled('crust', (r() * 7) | 0, z => crustCrackVoice(z, 0.6)), ev.t + c.t, { gain: Math.pow(c.a, 1.5), rate: range(r, 0.72, 1.15), dpan: range(r, -0.8, 0.8), ddist: 0.3 * (1 - c.a), space: 0.5 });
  },
  detonation(ev, r, put) { const d = ev.delay == null ? detonationDelay : ev.delay; if (d > 0.3) put(holdVoice(r, d), ev.t, { over: true, dry: 1, space: 0 }); put(blastVoice(r), ev.t + d, { space: 0.42 }); },
  shockwave(ev, r, put) { put(shockwaveVoice(r, ev.size == null ? 1 : ev.size), ev.t, { space: 0.3, hull: 0.16 }); },
  silence() {},
  drone(ev, r, put) { put(droneVoice(ev, r), ev.t, { space: 0, hall: 0.35 }); },
  strings(ev, r, put) { put(stringsVoice(ev, r), ev.t, { space: 0, hall: 0.6 }); },
  braam(ev, r, put) { put(braamVoice(ev, r), ev.t, { space: 0, hall: 0.5 }); },
  riser(ev, r, put) { put(riserVoice(ev, r), ev.t, { space: 0, hall: 0.22 }); },
  piano(ev, r, put) { put(pianoVoice(ev, r), ev.t, { space: 0, hall: 0.8 }); },
  pulse(ev, r, put) {
    const bpm = ev.bpm || 96, I = ev.intensity == null ? 0.6 : ev.intensity, st = 30 / bpm, k = Math.floor((ev.dur || 8) / st), nt = midi(ev.note == null ? 38 : ev.note), pat = [1, 0.42, 0.55, 0.4, 0.8, 0.42, 0.62, 0.5]; for (let i = 0; i < k; i++) { const u = i / k, sw = smooth(0, 0.18, u + 0.05) * (0.75 + 0.25 * u), g = pat[i % 8] * sw * (0.45 + 0.55 * I) * range(r, 0.88, 1.08), t = ev.t + i * st + range(r, -0.006, 0.006); if (I > 0.35 || i % 2 === 0) put(pooled('ost' + nt + (i % 16 === 14 ? 'b' : ''), (r() * 4) | 0, z => pulseHit(z, hz(nt + (i % 16 === 14 ? 1 : 0)), false)), t, { gain: g, space: 0, hall: 0.28 }); if (i % 8 === 0 || (I > 0.5 && i % 8 === 5) || (I > 0.8 && i % 8 === 3)) put(pooled('drum', (r() * 4) | 0, z => pulseHit(z, 52, true)), t, { gain: (i % 8 ? 0.6 : 1) * sw * (0.4 + 0.6 * I), rate: range(r, 0.96, 1.04), space: 0, hall: 0.4 }); }
  },
};
A.types = Object.keys(H);

/* ═════════════════════════ reverbs ═════════════════════════ */
let irCache = {};
// Impulse responses at half rate. Decorrelated left/right, decay time per band; flat-ish magnitude ≈ 1 around 300 Hz, so a send of 1 carries as much energy as the dry sound.
function impulse(name) {
  if (irCache[name]) return irCache[name]; const r = rng(strHash(name) + 99), sec = { space: 5.2, hull: 1.7, hall: 4.2 }[name], v = stereo(sec), { n, L, R } = v;
  const rt = { space: f => 5.6 * Math.pow(clamp(f / 160, 1, 1e3), -0.44), hull: f => f < 90 ? 0.7 : 1.35 * Math.pow(clamp(f / 400, 1, 1e3), -0.45), hall: f => 4 * Math.pow(clamp(f / 300, 1, 1e3), -0.38) }[name], g = { space: f => (f < 40 ? 0.35 : f < 80 ? 0.7 : 1) * Math.pow(300 / Math.max(300, f), 0.35), hull: f => (f < 60 ? 0.3 : 1) * Math.pow(900 / Math.max(900, f), 0.3), hall: f => (f < 50 ? 0.3 : f < 90 ? 0.7 : 1) * Math.pow(500 / Math.max(500, f), 0.55) }[name], on = { space: 0.055, hull: 0.004, hall: 0.03 }[name];
  let want = 0; for (const f of BF) if (f <= 10500) want += g(f) * g(f) * 0.94 * f / (SR / 2);
  bandSum(L, R, n, BF.map(f => { const T = rt(f), a = g(f); return f > 10500 ? null : ctl(n, t => a * Math.sqrt(f / T) * (1 - Math.exp(-t / on)) * Math.exp(-6.9 * t / T)); }), r, 1.12);
  const early = { space: [11, 0.05, 0.75, 1.5], hull: [26, 0.003, 0.09, 1.6], hall: [16, 0.012, 0.11, 0.8] }[name]; for (let i = 0; i < early[0]; i++) for (const x of [L, R]) { const at = S(logRange(r, early[1], early[2])), m = S(name === 'space' ? 0.012 : 0.0015), a = early[3] * range(r, 0.3, 1) * Math.pow(0.93, i) * (r() < 0.5 ? -1 : 1), y = buf(m); for (let k = 0; k < m; k++) y[k] = (r() * 2 - 1) * Math.exp(-4 * k / m); onePoleLP(y, m, name === 'space' ? 1800 : 5000); addTo(x, y, m, a * (name === 'space' ? 2 : 1.2), at); }
  if (name === 'hull') { const e = buf(8); e[0] = 1; const P = plate(r, { lo: 95, hi: 3200, n: 60, t60: 1.5, tilt: 0.25, damp: 0.35, spread: 1 }); for (const q of P) q.a *= 0.16; modes(L, R, n, e, 8, P); }
  fade(L, n, 0, sec * 0.3); fade(R, n, 0, sec * 0.3); const h = { n: n >> 1, L: buf(n >> 1), R: buf(n >> 1) }; for (const c of ['L', 'R']) { const x = v[c], y = h[c]; let e = 0; for (let i = 0; i < h.n; i++) { const j = 2 * i; y[i] = 0.5 * x[j] + 0.28125 * ((x[j - 1] || 0) + (x[j + 1] || 0)) - 0.03125 * ((x[j - 3] || 0) + (x[j + 3] || 0)); e += y[i] * y[i]; } e = Math.sqrt(want / e); for (let i = 0; i < h.n; i++) y[i] *= e; } return irCache[name] = h;
}
// Stereo overlap-add convolution: left/right travel as real/imaginary part of one complex transform. Adds into outL/outR at full rate.
function reverb(inL, inR, n, name, outL, outR, gain) {
  const h = impulse(name), N = 1 << Math.max(16, Math.ceil(Math.log2(h.n * 2.2))), step = N - h.n; let H2 = h.spec;
  if (!H2) { const a = new Float64Array(N), b = new Float64Array(N); a.set(h.L); b.set(h.R); fft(a, b, false); H2 = h.spec = { pr: new Float64Array(N), pi: new Float64Array(N), mr: new Float64Array(N), mi: new Float64Array(N) }; for (let k = 0; k < N; k++) { const j = (N - k) & (N - 1), lr = 0.5 * (a[k] + a[j]), li = 0.5 * (b[k] - b[j]), rr = 0.5 * (b[k] + b[j]), ri = -0.5 * (a[k] - a[j]); H2.pr[k] = 0.5 * (lr + rr); H2.pi[k] = 0.5 * (li + ri); H2.mr[k] = 0.5 * (lr - rr); H2.mi[k] = 0.5 * (li - ri); } }
  const re = new Float64Array(N), im = new Float64Array(N), wr = new Float64Array(N), wi = new Float64Array(N), oL = buf(n + 8), oR = buf(n + 8), { pr, pi, mr, mi } = H2;
  for (let p = 0; p < n; p += step) {
    const m = Math.min(step, n - p); let any = 0; for (let i = 0; i < m; i++) { re[i] = inL[p + i]; im[i] = inR[p + i]; any += Math.abs(re[i]) + Math.abs(im[i]); } if (any < 1e-6) continue; re.fill(0, m); im.fill(0, m); fft(re, im, false);
    for (let k = 0; k < N; k++) { const j = (N - k) & (N - 1), a = re[k], b = im[k], c = re[j], d = -im[j]; wr[k] = a * pr[k] - b * pi[k] + c * mr[k] - d * mi[k]; wi[k] = a * pi[k] + b * pr[k] + c * mi[k] + d * mr[k]; } fft(wr, wi, true); const q = Math.min(N, n - p); for (let i = 0; i < q; i++) { oL[p + i] += wr[i]; oR[p + i] += wi[i]; }
  }
  // back to full rate with a 6-point half-band interpolator
  const c0 = 0.5859375 * gain, c1 = -0.09765625 * gain, c2 = 0.01171875 * gain, M = Math.min(outL.length, 2 * n); for (const [x, o] of [[oL, outL], [oR, outR]]) for (let i = 0, j = 0; j < M; i++, j += 2) { o[j] += x[i] * gain; if (j + 1 < M) o[j + 1] += c0 * (x[i] + x[i + 1]) + (i > 1 ? c1 * (x[i - 1] + x[i + 2]) + c2 * (x[i - 2] + x[i + 3]) : 0); }
}

/* ═════════════════════════ mixer ═════════════════════════ */
const scratch = []; const scr = (i, n) => { if (!scratch[i] || scratch[i].length < n) scratch[i] = buf(Math.ceil(n * 1.25)); return scratch[i]; };
class Mixer {
  constructor(base, n) { this.base = base; this.n = n; this.L = buf(n); this.R = buf(n); this.send = {}; this.over = []; }
  bus(name) { return this.send[name] || (this.send[name] = [buf((this.n >> 1) + 8), buf((this.n >> 1) + 8)]); }
  put(v, t, o) {
    const dist = clamp(o.dist || 0), rate = o.rate || 1, i0 = Math.round((t + 0.07 * dist * dist) * SR) - Math.round(v.at / rate) - this.base; let n = rate === 1 ? v.n : Math.floor((v.n - 4) / rate); if (i0 >= this.n || i0 + n <= 0) return;
    let L = v.L, R = v.R || v.L; const mono = !v.R;
    if (rate !== 1) { const a = scr(0, n), b = mono ? a : scr(1, n); for (const [x, y] of mono ? [[L, a]] : [[L, a], [R, b]]) for (let i = 0, u = 0; i < n; i++, u += rate) { const k = u | 0, f = u - k, p = k ? x[k - 1] : 0, q = x[k], s = x[k + 1], w = x[k + 2]; y[i] = q + 0.5 * f * (s - p + f * (2 * p - 5 * q + 4 * s - w + f * (3 * (q - s) + w - p))); } L = a; R = b; }
    const fc = Math.min(o.lp || 20000, 19000 * Math.pow(0.028, dist)); if (fc < 17000) { const k = 1 - Math.exp(-TAU * fc / SR), a = scr(2, n), b = mono ? a : scr(3, n); for (const [x, y] of mono ? [[L, a]] : [[L, a], [R, b]]) { let z = 0, w = 0; for (let i = 0; i < n; i++) { z += k * (x[i] - z); w += k * (z - w); y[i] = w; } } L = a; R = b; }
    const g = o.gain == null ? 1 : o.gain, dry = (o.dry == null ? 1 : o.dry) * g * dB(-19 * Math.pow(dist, 1.15)) * (1 - 0.45 * dist), wet = g * dB(-11 * dist) * (o.wet == null ? 1 : o.wet), pan = q => { q = clamp(q, -1, 1); return mono ? [1.414 * Math.cos((q + 1) * Math.PI / 4), 0, 0, 1.414 * Math.sin((q + 1) * Math.PI / 4)] : q > 0 ? [1 - 0.85 * q, 0, 0.42 * q, 1] : [1, -0.42 * q, 0, 1 + 0.85 * q]; };
    const p0 = o.pan0 != null ? o.pan0 : o.pan || 0, p1 = o.pan1 != null ? o.pan1 : p0, moving = p0 !== p1, c = v.at / rate, wd = 0.11 * SR, M0 = pan(p0), s = Math.max(0, -i0), e = Math.min(n, this.n - i0); let [a, b, cc, d] = M0;
    const over = o.over ? { at: i0, L: buf(n), R: buf(n) } : null; if (over) this.over.push(over); const oL = over ? over.L : this.L, oR = over ? over.R : this.R, off = over ? 0 : i0;
    const buses = [['space', o.space], ['hull', o.hull], ['hall', o.hall]].filter(q => q[1] > 0).map(q => [...this.bus(q[0]), q[1] * wet * (q[0] === 'space' ? 1 + 0.9 * dist : 1)]);
    const panAt = i => pan(lerp(p0, p1, 0.5 + Math.atan((i - c) / wd) / Math.PI));
    for (let i = s; i < e;) { const m = Math.min(e, (i | 255) + 1); if (moving) { const A0 = panAt(i & ~255), A1 = panAt((i | 255) + 1), k = 1 / 256; let u = (i & 255) * k; for (let j = i; j < m; j++, u += k) { const x = L[j], y = R[j]; oL[off + j] += dry * ((A0[0] + (A1[0] - A0[0]) * u) * x + (A0[1] + (A1[1] - A0[1]) * u) * y); oR[off + j] += dry * ((A0[2] + (A1[2] - A0[2]) * u) * x + (A0[3] + (A1[3] - A0[3]) * u) * y); } [a, b, cc, d] = A0; }
      else for (let j = i; j < m; j++) { const x = L[j], y = R[j]; oL[off + j] += dry * (a * x + b * y); oR[off + j] += dry * (cc * x + d * y); }
      for (const [bl, br, w] of buses) for (let j = i + ((i0 + i) & 1); j < m; j += 2) { const x = 0.5 * L[j] + 0.25 * ((j ? L[j - 1] : 0) + (j + 1 < n ? L[j + 1] : 0)), y = 0.5 * R[j] + 0.25 * ((j ? R[j - 1] : 0) + (j + 1 < n ? R[j + 1] : 0)), l = (a * x + b * y) * w, q = (cc * x + d * y) * w, h = (i0 + j) >> 1; bl[h] += 0.78 * l + 0.22 * q; br[h] += 0.78 * q + 0.22 * l; } i = m; }
  }
}

const BIG = new Set(['reactor', 'beam', 'beamImpact', 'detonation', 'shockwave']);
// Ducking, derived purely from the event list. Returns gains at control rate over [base, base+n).
function duckCurves(events, base, n) {
  const m = nCtl(n), all = new Float32Array(m).fill(1), score = new Float32Array(m), k = HOP / SR, T0 = base / SR, each = (a, b, f) => { for (let i = Math.max(0, Math.floor((a - T0) / k)); i < Math.min(m, Math.ceil((b - T0) / k) + 1); i++) f(T0 + i * k, i); };
  const dip = (a, b, floor, atk, rel) => each(a - atk, b + rel, (t, i) => { const w = smooth(a - atk, a, t) * (1 - smooth(b, b + rel, t)); all[i] *= Math.exp(Math.log(Math.max(floor, 1e-3)) * w); });
  const duck = (t, db, hold, rel) => each(t - 0.03, t + hold + rel * 5, (x, i) => { score[i] += db * smooth(t - 0.03, t + 0.01, x) * Math.exp(-Math.max(0, x - t - hold) / rel); });
  for (const e of events) { const g = Math.min(1.5, e.gain == null ? 1 : e.gain) * (1 - 0.8 * (e.dist || 0)), s = e.size == null ? 0.6 : e.size;
    if (e.type === 'silence') { const d = e.depth == null ? 0.9 : e.depth, hit = events.reduce((a, k) => BIG.has(k.type) && k.t > e.t + 0.03 && k.t < e.t + (e.dur || 0.5) + (e.release || 0.4) ? Math.min(a, k.t) : a, 1e9), b = Math.min(e.t + (e.dur || 0.5), hit - 0.02); dip(e.t, b, d > 1 ? dB(-d) : 1 - d, e.attack || 0.014, Math.min(e.release || 0.4, hit - 0.003 - b)); }   // whatever breaks the silence must strike at full level
    else if (e.type === 'detonation') { const d = e.delay == null ? detonationDelay : e.delay; if (d > 0.1) dip(e.t + 0.01, e.t + d - 0.012, 0.006, 0.02, 0.011); duck(e.t + d, 11, 5, 2.5); }
    else if (e.type === 'beamImpact') { const d = e.lead == null ? beamImpactLead : e.lead; if (d > 0.1) dip(e.t + 0.06, e.t + d - 0.012, 0.2, 0.02, 0.011); duck(e.t + d, 5 * g, 1.5, 1.5); }
    else if (e.type === 'explosion') duck(e.t, 5 * s * g, 0.15 + 0.4 * s, 0.35 + 0.5 * s); else if (e.type === 'turret') duck(e.t, 2.2 * s * g, 0.1, 0.3); else if (e.type === 'reactor') duck(e.t, 8 * g, 1.6, 1.5); else if (e.type === 'jump') duck(e.t, 4 * g, 0.4, 0.8); else if (e.type === 'shockwave') { duck(e.t, 8 * g, 1.2, 1.2); if (s > 0.7) dip(e.t - 0.13, e.t - 0.016, 0.3, 0.16, 0.013); } else if (e.type === 'beam') duck(e.t, 6 * g, e.dur || 5, 0.6);
    else if (e.type === 'unfold') { const q = unfoldSchedule(e), a = e.t + 0.1, b = e.t + q.ring; each(a, b + 2, (t, i) => { score[i] += 7 * g * smooth(a, a + 1.2, t) * (1 - smooth(b + 0.3, b + 2, t)); }); } }   // the machine is the music here
  for (let i = 0; i < m; i++) score[i] = dB(-9 * (1 - Math.exp(-score[i] / 9))) * all[i]; return { all, score };
}

// Rough cost (ms) of an event, for progress and for splitting work between Workers
const COST = { ambience: 14, flyover: 45, flyby: 90, engine: 75, cannon: 6, turret: 9, bolt: 3, hit: 8, explosion: 12, reactor: 120, groan: 55, jump: 25, debris: 18, alarm: 20, unfold: 2000, charge: 80, beam: 300, beamImpact: 160, crustcrack: 45, detonation: 350, shockwave: 200, silence: 0, drone: 45, pulse: 8, braam: 90, riser: 60, strings: 70, piano: 40 };
const PERSEC = new Set(['ambience', 'flyover', 'engine', 'groan', 'debris', 'alarm', 'charge', 'beam', 'crustcrack', 'drone', 'riser', 'strings', 'pulse']);
const cost = e => (COST[e.type] || 10) * (PERSEC.has(e.type) ? 0.25 + (e.dur || 4) / 5 : 1);

/* render({events, duration, sampleRate, stem, onProgress, from, to, part, parts, master, target})
   stem   'mix' | 'sfx' | 'score'.
   from/to  render only that window of the film (seconds) — sample-identical to the same window of the full raw mix.
   part/parts  render only a cost-balanced share of the events, full length. RAW results of all parts (or of both stems) simply ADD.
   master  default true for a complete mix, false as soon as stem ≠ 'mix' or a part is requested (raw, un-limited, may exceed ±1).
   → {L, R, sampleRate, raw, stats?} */
A.render = ({ events, duration, sampleRate = 48000, stem = 'mix', onProgress, from = 0, to, part = 0, parts = 1, master, target = -16 } = {}) => {
  if (sampleRate !== SR) { SR = sampleRate; bankCache = null; pools.clear(); tables.clear(); irCache = {}; for (const k in grainCache) delete grainCache[k]; }
  const evs = (events || []).map((e, i) => ({ ...e, t: +e.t || 0, _i: i })).filter(e => { if (!H[e.type]) { if (typeof console !== 'undefined') console.warn('audio: unknown event type "' + e.type + '"'); return false; } return true; }); { const c = {}; for (const e of [...evs].sort((a, b) => a.t - b.t || a._i - b._i)) e._k = c[e.type] = (c[e.type] == null ? -1 : c[e.type]) + 1; }
  const dur = duration || evs.reduce((a, e) => Math.max(a, e.t + (e.dur || 0) + 3), 1), t1 = to == null ? dur : Math.min(to, dur), pre = from > 0 ? Math.min(from, 5.6) : 0, base = Math.max(0, Math.floor((from - pre) * SR / HOP) * HOP), want = Math.round(t1 * SR) - base, n = t1 < dur ? want + HOP : want, skip = Math.round(from * SR) - base, full = stem === 'mix' && parts <= 1;
  const wantMaster = master == null ? full : master, wS = stem !== 'score', wM = stem !== 'sfx', mx = { sfx: new Mixer(base, n), score: wM ? new Mixer(base, n) : null };
  // cost-balanced, deterministic assignment of events to parts
  let mine = evs.filter(e => SCORE.has(e.type) ? wM : wS); if (parts > 1) { const load = new Array(parts).fill(0), own = new Map(); for (const e of [...mine].sort((a, b) => cost(b) - cost(a) || a._i - b._i)) { let k = 0; for (let i = 1; i < parts; i++) if (load[i] < load[k]) k = i; load[k] += cost(e) + 0.5; own.set(e._i, k); } mine = mine.filter(e => own.get(e._i) === part); }
  const total = mine.reduce((a, e) => a + cost(e), 0) + 60 * (1 + (wantMaster ? 1 : 0)) + 1; let done = 0, lastP = -1; const tick = (c, label) => { done += c; const p = Math.min(0.999, done / total); if (onProgress && p - lastP > 0.01) { lastP = p; onProgress(p, label); } };
  for (const e of mine) {
    const M = SCORE.has(e.type) ? mx.score : mx.sfx, r = rng(hash(e.seed == null ? e._i + 1 : e.seed, strHash(e.type), Math.round(e.t * 100))), g = e.gain == null ? 1 : e.gain;
    if (g > 0) H[e.type](e, r, (v, t, o) => M.put(v, t, { ...o, wet: e.wet, gain: (o.gain == null ? 1 : o.gain) * g, dist: clamp((e.dist || 0) + (o.ddist || 0)), pan: o.noPan ? 0 : o.pan != null ? o.pan : clamp((e.pan != null ? e.pan : e.pan0 != null ? e.pan0 : 0) + (o.dpan || 0), -1, 1), pan1: o.noPan ? undefined : o.pan1 != null ? o.pan1 : o.pan == null && e.pan0 != null && e.pan1 != null ? clamp(e.pan1 + (o.dpan || 0), -1, 1) : undefined })); tick(cost(e), e.type);
  }
  const D = duckCurves(evs, base, n), L = mx.sfx.L, R = mx.sfx.R;
  for (const [k, g] of [['space', 1], ['hull', 1]]) if (mx.sfx.send[k]) reverb(mx.sfx.send[k][0], mx.sfx.send[k][1], n >> 1, k, L, R, g); mulCtl(L, n, D.all); mulCtl(R, n, D.all); for (const o of mx.sfx.over) { addTo(L, o.L, o.L.length, 1, o.at); addTo(R, o.R, o.R.length, 1, o.at); }
  if (wM && mx.score.send.hall) reverb(mx.score.send.hall[0], mx.score.send.hall[1], n >> 1, 'hall', mx.score.L, mx.score.R, 1); if (wM) { mulCtl(mx.score.L, n, D.score); mulCtl(mx.score.R, n, D.score); addTo(L, mx.score.L, n); addTo(R, mx.score.R, n); }
  tick(60, 'reverb'); const cut = skip || n !== want, oL = cut ? L.slice(skip, want) : L, oR = cut ? R.slice(skip, want) : R; const out = { L: oL, R: oR, sampleRate: SR, raw: true }; if (wantMaster) { out.stats = A.master(oL, oR, { sampleRate: SR, target }); out.raw = false; } if (onProgress) onProgress(1, 'done'); return out;
};
// Sum raw partial renders (in place, into the first one)
A.sum = list => { const a = list[0]; for (let k = 1; k < list.length; k++) { addTo(a.L, list[k].L, a.L.length); addTo(a.R, list[k].R, a.R.length); } return a; };

/* ═════════════════════════ mastering (in place) ═════════════════════════ */
A.master = (L, R, { sampleRate = SR, target = -16, ceiling = -1, fadeIn = 0.25, fadeOut = 0.6 } = {}) => {
  if (sampleRate !== SR) { SR = sampleRate; bankCache = null; pools.clear(); tables.clear(); irCache = {}; for (const k in grainCache) delete grainCache[k]; }
  const n = L.length, m = nCtl(n); for (let i = 0; i < n; i++) { if (!(Math.abs(L[i]) < 1e4)) L[i] = 0; if (!(Math.abs(R[i]) < 1e4)) R[i] = 0; }
  svf(L, n, 21, 0.7, 'hp'); svf(R, n, 21, 0.7, 'hp');                                                       // DC / subsonic block
  { const a = 1 - Math.exp(-TAU * 105 / SR); let z = 0, w = 0; for (let i = 0; i < n; i++) { const M = 0.5 * (L[i] + R[i]); let s = 0.5 * (L[i] - R[i]); z += a * (s - z); s -= z; w += a * (s - w); s -= w; L[i] = M + s; R[i] = M - s; } }   // mono bass
  const integ = () => A.loudness(L, R).integrated, l0 = integ(); if (!(l0 > -69)) return { integrated: l0, gain: 0, gr: 0 }; const g0 = dB(target - l0);
  // glue: slow, gentle, RMS-driven; release adapts so dense passages breathe but single hits recover quickly
  const G = new Float32Array(m).fill(1); { let e1 = 0, e2 = 0, g = 0; const a1 = 1 - Math.exp(-HOP / (0.012 * SR)), a2 = 1 - Math.exp(-HOP / (0.25 * SR)), up = 1 - Math.exp(-HOP / (0.02 * SR)), dn = 1 - Math.exp(-HOP / (0.28 * SR)); for (let h = 0; h < m; h++) { let s = 0; const e = Math.min(n, (h + 1) * HOP); for (let i = h * HOP; i < e; i++) s += L[i] * L[i] + R[i] * R[i]; s = s * g0 * g0 / (2 * HOP); e1 += a1 * (s - e1); e2 += a2 * (s - e2); const x = 10 * Math.log10(Math.max(e2, e1 * 0.4) + 1e-9), over = x + 15, red = over <= -5 ? 0 : over < 5 ? (over + 5) * (over + 5) / 20 * 0.33 : over * 0.33; g += (red > g ? up : dn) * (red - g); G[h] = dB(-g); } }
  let gain = g0; mulCtl(L, n, G); mulCtl(R, n, G); gain = dB(target - integ()); const cL = dB(ceiling), keepL = L.slice(), keepR = R.slice(); let stats;
  for (let pass = 0; pass < 3; pass++) {
    if (pass) { L.set(keepL); R.set(keepR); } const T = 0.72, W = 0.75; for (const x of [L, R]) for (let i = 0; i < n; i++) { const v = x[i] * gain, a = Math.abs(v); x[i] = a <= T ? v : Math.sign(v) * (T + W * sat((a - T) / W)); }
    // true-peak-aware look-ahead limiter working on control blocks: gain at a node never exceeds what either neighbouring block allows
    const P = new Float32Array(m).fill(1); let tp = 0; for (const x of [L, R]) for (let h = 0; h * HOP < n; h++) { let p = 0; const e = Math.min(n, (h + 1) * HOP); for (let i = h * HOP; i < e; i++) { const a = Math.abs(x[i]); if (a > p) p = a; if (a > cL * 0.6 && i > 2 && i < n - 4) { const q = Math.abs(0.5859375 * (x[i] + x[i + 1]) - 0.09765625 * (x[i - 1] + x[i + 2]) + 0.01171875 * (x[i - 2] + x[i + 3])) * 1.03; if (q > p) p = q; } } if (p > cL) P[h] = Math.min(P[h], cL / p); }
    const Q = new Float32Array(m), LA = 5; for (let h = 0; h < m; h++) { let q = 1; for (let j = Math.max(0, h - 1); j <= Math.min(m - 1, h + LA); j++) if (P[j] < q) q = P[j]; Q[h] = q; } let g = 1; const rel = 1 - Math.exp(-HOP / (0.13 * SR)); for (let h = 0; h < m; h++) { g = Q[h] < g ? Q[h] : g + rel * (Q[h] - g); Q[h] = Math.min(g, Q[h]); } const G2 = new Float32Array(m); for (let h = 0; h < m; h++) { let s = 0, c = 0; for (let j = Math.max(0, h - LA + 1); j <= h; j++) { s += Q[j]; c++; } G2[h] = Math.min(s / c, 1); }
    for (let h = 0; h < m; h++) G2[h] = Math.min(G2[h], P[h], h ? P[h - 1] : 1); mulCtl(L, n, G2); mulCtl(R, n, G2); const lo = integ(); let gr = 1; for (const q of G2) gr = Math.min(gr, q); stats = { integrated: lo, preGain: gain, maxLimiting: 20 * Math.log10(gr), pass: pass + 1 }; const err = target - lo; if (Math.abs(err) < 0.35) break; gain *= dB(err * 1.15);
  }
  fade(L, n, fadeIn, fadeOut); fade(R, n, fadeIn, fadeOut); for (let i = 0; i < n; i++) { L[i] = clamp(L[i], -cL, cL); R[i] = clamp(R[i], -cL, cL); } return stats;
};
// 16-bit (TPDF-dithered) or 24-bit WAV file as ArrayBuffer
A.wav = (L, R, sampleRate = 48000, bits = 16) => { const n = L.length, B = bits / 8, d = new ArrayBuffer(44 + n * 2 * B), v = new DataView(d), w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); }; w(0, 'RIFF'); v.setUint32(4, 36 + n * 2 * B, true); w(8, 'WAVEfmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2 * B, true); v.setUint16(32, 2 * B, true); v.setUint16(34, bits, true); w(36, 'data'); v.setUint32(40, n * 2 * B, true);
  if (bits === 16) { const o = new Int16Array(d, 44), r = rng(4242); for (let i = 0; i < n; i++) { o[2 * i] = Math.round(clamp(L[i] * 32767 + (L[i] ? r() - r() : 0), -32768, 32767)); o[2 * i + 1] = Math.round(clamp(R[i] * 32767 + (R[i] ? r() - r() : 0), -32768, 32767)); } } else for (let i = 0, o = 44; i < n; i++) for (const x of [L[i], R[i]]) { const q = Math.round(clamp(x, -1, 0.9999999) * 8388607); v.setUint8(o++, q & 255); v.setUint8(o++, (q >> 8) & 255); v.setUint8(o++, (q >> 16) & 255); } return d; };
// Render on background threads: renderAsync({events, duration, sampleRate}, {workers:3, onProgress}) → Promise<{L,R,sampleRate,stats}>.
// Workers are built from this very function's source text, so it also works in a single inlined HTML file. Falls back to a plain call.
A.renderAsync = async (args, { workers = 3, onProgress = () => {} } = {}) => {
  const events = (args.events || []).map(e => typeof e.gainCurve === 'function' ? { ...e, gainCurve: Array.from({ length: Math.ceil((e.dur || 5) * 10) + 1 }, (_, i) => [i / 10, e.gainCurve(i / 10)]) } : e), plain = { ...args, events, onProgress: undefined };
  if (typeof Worker === 'undefined' || typeof Blob === 'undefined' || typeof URL === 'undefined' || !URL.createObjectURL) return A.render({ ...plain, onProgress });
  const src = `(${audioModule})();onmessage=e=>{const A=globalThis.Film.audio,d=e.data;let r;if(d.args)r=A.render({...d.args,onProgress:p=>postMessage({p})});else r={L:d.L,R:d.R,stats:A.master(d.L,d.R,d.opt)};postMessage({done:1,L:r.L,R:r.R,stats:r.stats},[r.L.buffer,r.R.buffer]);};`, url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
  const pool = Array.from({ length: workers }, () => new Worker(url)), prog = new Array(workers).fill(0), ask = (w, msg, tr, k) => new Promise((ok, no) => { w.onerror = e => no(new Error('audio worker: ' + (e.message || e))); w.onmessage = e => { if (e.data.done) ok(e.data); else if (k != null) { prog[k] = e.data.p; onProgress(0.88 * prog.reduce((a, b) => a + b, 0) / workers, 'sound'); } }; w.postMessage(msg, tr || []); });
  try { const res = await Promise.all(pool.map((w, k) => ask(w, { args: { ...plain, part: k, parts: workers, master: false } }, null, k))), sum = A.sum(res); onProgress(0.9, 'mastering'); const sr = args.sampleRate || 48000; if (args.master === false || (args.stem && args.stem !== 'mix')) return { L: sum.L, R: sum.R, sampleRate: sr, raw: true };
    const m = await ask(pool[0], { L: sum.L, R: sum.R, opt: { sampleRate: sr, target: args.target } }, [sum.L.buffer, sum.R.buffer]); onProgress(1, 'done'); return { L: m.L, R: m.R, sampleRate: sr, stats: m.stats, raw: false };
  } finally { pool.forEach(w => w.terminate()); URL.revokeObjectURL(url); }
};
// synthesis internals, for the lab tool only
A._ = { beamVoice, beamImpactVoice, shockwaveVoice, chargeVoice, reactorVoice, clampVoice, slamVoice, latchVoice, ringVoice, armVoice, wingVoice, gasVoice, turnSpeed, explosionVoice, turretVoice, hitVoice, cannonVoice, clankVoice, crustCrackVoice, jumpVoice, groanVoice, blastVoice, boltVoice, wire, impulse, rng, bank };
})();
