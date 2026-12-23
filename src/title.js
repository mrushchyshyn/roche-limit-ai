// title.js — hand-drawn monoline lettering for ROCHE LIMIT (the O is a world past its limit), used by the page (SVG) and inside the film (texture).
(function () {
'use strict';
const Film = globalThis.Film = globalThis.Film || {};
const P = (a, r = 50) => [50 + Math.cos(a * Math.PI / 180) * r, 50 + Math.sin(a * Math.PI / 180) * r].map(x => +x.toFixed(2)), arc = (a, b, r = 50, dx = 0, dy = 0) => { const p = P(a, r), q = P(b, r); return `M${p[0] + dx},${p[1] + dy}A${r},${r} 0 ${Math.abs(b - a) > 180 ? 1 : 0} 1 ${q[0] + dx},${q[1] + dy}`; };
// [path, advance width] on a 100-unit cap height
const G = {
  R: ['M0,100V0H40A28,28 0 0 1 40,56H0M36,56L70,100', 74], C: [arc(42, 318), 90], H: ['M0,0V100M72,0V100M0,50H72', 74], E: ['M58,0H0V100H58M0,50H50', 60], L: ['M0,0V100H54', 56], I: ['M0,0V100', 2], M: ['M0,100V0L43,64L86,0V100', 88], T: ['M0,0H74M37,0V100', 74],
  O: [arc(52, 296) + arc(303, 330, 50, 5, -4) + arc(338, 352, 50, 11, -3) + arc(0, 14, 50, 15, 1) + arc(22, 45, 50, 7, 4), 114] };
const TRACK = 40, WORD = 96, letters = []; let x = 0; for (const ch of 'ROCHE LIMIT') { if (ch === ' ') { x += WORD; continue; } letters.push({ d: G[ch][0], x }); x += G[ch][1] + TRACK; }
const W = x - TRACK; Film.title = { letters, width: W, height: 100,
  svg: (stroke = 7) => `<svg viewBox="-8 -8 ${W + 16} 116" role="img" aria-label="Roche Limit" fill="none" stroke="currentColor" stroke-width="${stroke}" stroke-linejoin="miter">${letters.map(l => `<path transform="translate(${l.x} 0)" d="${l.d}"/>`).join('')}</svg>` };
/* in-film title card */
let prog, tex; const O = Film.overlay = { draw(F, out) { const T = F.title; if (!T || O.off || T.alpha < .003 || !Film.gl) return; const gl = Film.gl;
  if (!prog) { const c = document.createElement('canvas'); c.width = 2048; c.height = 256; const g = c.getContext('2d'); g.translate(24, 60); const k = 2000 / W; g.scale(k, k); g.strokeStyle = '#fff'; g.lineWidth = 6.5; g.miterLimit = 6; for (const l of letters) { g.save(); g.translate(l.x, 0); g.stroke(new Path2D(l.d)); g.restore(); }
    tex = Film.texture({ w: 2048, h: 256, format: 'rgba8', filter: 'mip' }); gl.bindTexture(gl.TEXTURE_2D, tex.tex); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, c); tex.mips();
    prog = Film.program('title', `uniform vec4 uBox; out vec2 vUv; void main(){ vec2 p=vec2(gl_VertexID&1,gl_VertexID>>1); vUv=vec2(p.x,1.-p.y); gl_Position=vec4(uBox.xy+p*uBox.zw,0.,1.); }`, `in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform float uA; void main(){ float a=texture(uTex,vUv).a*uA; o=vec4(vec3(.93,.95,.97)*a,a); }`); }
  gl.bindFramebuffer(gl.FRAMEBUFFER, out ? out.fbo : null); gl.viewport(0, 0, F.W, F.H); const w = .84 * (1 + .012 * T.t), h = w * F.W / F.H * 256 / 2048; Film.state({ blend: 'premul' });
  prog.use({ uBox: [-w / 2, .30 - h / 2, w, h], uTex: tex, uA: T.alpha }); gl.bindVertexArray(Film.emptyVAO); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.bindVertexArray(null); Film.state(); } };
})();
