// renderer.js — frame assembly: turns a scene description at time t into a finished picture.
(function () {
'use strict';
const Film = globalThis.Film, { V, M } = Film; let gl;

Film.PLANET_R = 600000;           // world units (metres) per planet radius. The planet lives in its own space: radius 1, centre at the origin.
Film.quality = 1;                 // 0 = low (weak GPU), 1 = normal realtime, 2 = offline / video export

// Convert between world space and planet space (planet space = planet radii, same axes)
Film.worldToPlanet = (F, p) => V.mad(F.planet.orbit, p, 1 / Film.PLANET_R);
Film.planetToWorld = (F, p) => V.mul(V.sub(p, F.planet.orbit), Film.PLANET_R);

/* Build a complete frame description F from scene.build(t). Scenes return a partial object; defaults are filled here. */
Film.buildFrame = (scene, t, W, H, jitter = [0, 0]) => {
  const F = Object.assign({ t, W, H, q: Film.quality, sunDir: V.norm([0.55, 0.28, 0.79]), sunCol: [10, 9.65, 9.1], ships: [], bolts: [], beams: [], explosions: [], sparks: [], debris: [], flashes: [], fires: [], trails: [], shocks: [], charges: [], dust: null, plumes: [], rocks: null, lights: [] }, scene.build(t));
  F.t = t; F.W = W; F.H = H; F.aspect = W / H; F.jitter = jitter; F.sunDir = V.norm(F.sunDir);
  F.planet = Object.assign({ orbit: [0, 0, 2.6], spin: 0, impactDir: [0, 0, 1], impactAge: -1, detAge: -1, visible: true }, F.planet || {});
  F.grade = Object.assign({ exposure: 1, bloom: 1, flare: 1, contrast: 1, saturation: 1, tint: [1, 1, 1], vignette: 1, grain: 1, ca: 1, fade: 1, flash: 0, shutter: 0.5, dof: null }, F.grade || {});
  const c = F.cam = finishCam(Object.assign({ pos: [0, 0, 0], up: [0, 1, 0], roll: 0, fov: 35, near: 1, far: 400000 }, F.cam), F.aspect, jitter);
  // previous camera (one shutter interval earlier) for camera motion blur
  if (scene.camera) F.camPrev = finishCam(Object.assign({ pos: [0, 0, 0], up: [0, 1, 0], roll: 0, fov: 35, near: c.near, far: c.far }, scene.camera(t - F.grade.shutter / 24, t)), F.aspect, jitter);
  F.planet.cam = Film.worldToPlanet(F, c.pos);
  if (Film.ships && Film.ships.collect && F.ships.length) Film.ships.collect(F);          // pushes engine plumes and lights
  if (Film.fx && Film.fx.collect) Film.fx.collect(F);                                      // explosions / flashes / bolts → point lights
  // keep the 8 most important point lights
  const w = l => (l.col[0] + l.col[1] + l.col[2]) / (V.dist(l.pos, c.pos) ** 2 + 1e4); F.lights = F.lights.filter(l => l.col[0] + l.col[1] + l.col[2] > 0).sort((a, b) => w(b) - w(a)).slice(0, 8);
  const pl = Film.planet && Film.planet.light ? Film.planet.light(F) : null; F.planetLight = pl || { dir: V.norm(V.neg(F.planet.cam)), col: [0.25, 0.32, 0.42] };
  return F;
};
function finishCam(c, aspect, j) {
  c.fwd = V.norm(c.fwd || V.sub(c.target, c.pos)); let up = c.up; if (c.roll) { up = Film.Q.rot(Film.Q.axis(c.fwd, c.roll), up); }
  c.view = M.view(c.pos, c.fwd, up); c.right = [c.view[0], c.view[4], c.view[8]]; c.upv = [c.view[1], c.view[5], c.view[9]];
  c.proj = M.persp(c.fov, aspect, c.near, c.far, j[0], j[1]); c.viewProj = M.mul(c.proj, c.view); c.invViewProj = M.inv(c.viewProj);
  const th = Math.tan(c.fov * Math.PI / 360); c.tanHalf = [th * aspect, th]; return c;
}
Film.frameUniforms = F => {
  const c = F.cam, lp = new Float32Array(32), lc = new Float32Array(32);
  F.lights.forEach((l, i) => { lp.set([l.pos[0], l.pos[1], l.pos[2], l.radius || 1], i * 4); lc.set([l.col[0], l.col[1], l.col[2], 1], i * 4); });
  return { uView: c.view, uProj: c.proj, uViewProj: c.viewProj, uInvViewProj: c.invViewProj, uCamPos: c.pos, uCamRight: c.right, uCamUp: c.upv, uCamFwd: c.fwd, uTanHalf: c.tanHalf, uRes: [F.W, F.H], uNearFar: [c.near, c.far], uJitter: F.jitter,
    uTime: F.t, uFrameSeed: (F.t * 60.0) % 1024, uSunDir: F.sunDir, uSunCol: F.sunCol, uPlanetLightDir: F.planetLight.dir, uPlanetLightCol: F.planetLight.col, uLightPos: lp, uLightCol: lc, uNoise3D: Film.tex.noise3D };
};

/* ───────────── pipeline ───────────── */
const R = Film.renderer = { samples: 4, W: 0, H: 0 };
R.init = () => { gl = Film.gl; Film.bakeShared();
  R.copy = Film.program('copy', null, `in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform float uGain; void main(){ o=texture(uTex,vUv)*uGain; }`);
};
R.resize = (W, H) => { if (R.W === W && R.H === H) return; for (const k of ['ms', 'scene', 'accum']) R[k] && R[k].free(); R.W = W; R.H = H;
  R.ms = Film.target({ w: W, h: H, colors: ['rgba16f'], depth: 'depth32f', samples: R.samples });      // multisampled opaque geometry
  R.scene = Film.target({ w: W, h: H, colors: ['rgba16f'], depth: 'depth32f' });                       // resolved HDR colour + depth texture
  R.fx = { fbo: gl.createFramebuffer(), w: W, h: H, bind() { gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo); gl.viewport(0, 0, W, H); } };   // same colour texture, no depth attached → uSceneDepth may be sampled while blending
  gl.bindFramebuffer(gl.FRAMEBUFFER, R.fx.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, R.scene.color[0].tex, 0);
  R.accum = Film.target({ w: W, h: H, colors: ['rgba32f'] });
  if (Film.post && Film.post.resize) Film.post.resize(W, H);
};
// Render one instant into R.scene (linear HDR, premultiplied, scene-referred)
R.renderScene = F => {
  const U = F.U = Film.frameUniforms(F); gl = Film.gl;
  if (Film.planet && Film.planet.prepare) Film.planet.prepare(F);
  if (Film.destruct && Film.destruct.prepare) Film.destruct.prepare(F);
  if (Film.ships && F.ships.length) Film.ships.drawShadow(F);
  if (Film.fx && Film.fx.prepare) Film.fx.prepare(F);
  R.ms.bind(); gl.depthMask(true); gl.colorMask(true, true, true, true); gl.clearColor(0, 0, 0, 1); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (Film.sky) Film.sky.draw(F);                                                         // stars, sun disc (behind everything)
  if (F.planet.visible) { const broken = Film.destruct && Film.destruct.active(F); if (broken) Film.destruct.draw(F); else if (Film.planet) Film.planet.draw(F); }
  R.ms.bind(); gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT);                         // planet used its own depth range
  if (Film.ships && F.ships.length) Film.ships.draw(F);
  if (Film.destruct && Film.destruct.drawRocks && F.rocks) Film.destruct.drawRocks(F);    // world-space rock fragments near the camera
  if (Film.fx && Film.fx.drawOpaque) Film.fx.drawOpaque(F);                               // lit metal debris
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, R.ms.fbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, R.scene.fbo);
  gl.blitFramebuffer(0, 0, R.W, R.H, 0, 0, R.W, R.H, gl.COLOR_BUFFER_BIT, gl.NEAREST); gl.blitFramebuffer(0, 0, R.W, R.H, 0, 0, R.W, R.H, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
  U.uSceneDepth = R.scene.depth;
  if (Film.post && Film.post.ao && (F.ships.length || F.rocks)) Film.post.ao(F, R.scene);
  if (Film.fx) Film.fx.draw(F, R);                                                        // transparent effects; see CONTRACT.md for how to bind targets
  return R.scene;
};
// scene → screen (or into `out` target). samples>1 averages several instants across the shutter: real motion blur + supersampled edges.
R.frame = (scene, t, { samples = 1, out = null } = {}) => {
  const jit = i => { const h = (b, k) => { let f = 1, r = 0; while (k > 0) { f /= b; r += f * (k % b); k = Math.floor(k / b); } return r; }; return [(h(2, i + 1) - .5) * 2 / R.W, (h(3, i + 1) - .5) * 2 / R.H]; };
  let F; const mid = Film.buildFrame(scene, t, R.W, R.H);
  if (samples <= 1) { F = mid; R.renderScene(F); if (Film.post) Film.post.draw(F, R.scene, out); else blitOut(out); if (Film.overlay) Film.overlay.draw(F, out); return F; }
  const shut = mid.grade.shutter / 24, [cut0, cut1] = scene.bounds ? scene.bounds(t) : [-1e9, 1e9];   // sub-frames never cross a cut
  for (let i = 0; i < samples; i++) { const f = Film.buildFrame(scene, Film.clamp(t + ((i + .5) / samples - .5) * shut, cut0, cut1 - 1e-4), R.W, R.H, jit(i)); f.sub = i; f.subN = samples; R.renderScene(f);
    R.accum.bind(); Film.state({ blend: i ? 'add' : null }); R.copy.use({ uTex: R.scene.color[0], uGain: 1 / samples }); Film.fsDraw(); if (i === (samples >> 1)) F = f; }
  Film.state(); F.accumulated = true; if (Film.post) Film.post.draw(F, { color: [R.accum.color[0]], depth: R.scene.depth, w: R.W, h: R.H }, out); if (Film.overlay) Film.overlay.draw(F, out); return F;
};
function blitOut(out) { gl.bindFramebuffer(gl.FRAMEBUFFER, out ? out.fbo : null); gl.viewport(0, 0, R.W, R.H); Film.state(); R.copy.use({ uTex: R.scene.color[0], uGain: 1 }); Film.fsDraw(); }

/* ───────────── module loading ───────────── */
// Each module: { init(): void|Promise, name }. Order matters only where noted in CONTRACT.md.
Film.loadModules = async (names, onProgress = () => {}) => {
  let i = 0; for (const n of names) { const m = Film[n]; if (m && m.init) { onProgress(i / names.length, n); await new Promise(r => setTimeout(r, 0)); await m.init(); } i++; }
  await Film.programsReady((a, b) => onProgress(1, `shaders ${a}/${b}`));
};
Film.MODULES = ['sky', 'planet', 'destruct', 'ships', 'fx', 'post'];
Film.scenes = {};
})();
