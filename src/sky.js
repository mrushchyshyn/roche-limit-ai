// sky.js — star field, faint Milky Way and the sun's disc. Everything is at infinity and depends only on F.
//
// Optional scene overrides:  F.sky = { stars:1, milky:1, sunRadius:.0052 (rad), sunPower:20000 }
//   stars / milky  multiply brightness (e.g. .3 for shots exposed for the day side, where a real camera would lose the stars).
// The planet pass afterwards multiplies what is drawn here by the atmosphere's transmittance (reddened, dimmed sun at the limb)
// and covers it with the ground. Nothing here paints a halo; glare is the job of post.
(function () {
'use strict';
const Film = globalThis.Film, { V } = Film; let gl;
const S = Film.sky = {};
let pStars, pMilky, pSun, mStars, nStars = 0, milky;

const DIR = `
// direction of texel uv on cube face f (GL cube-map convention)
vec3 cubeDir(int f, vec2 uv){ vec2 s=uv*2.-1.; vec3 d;
  if(f==0)d=vec3(1.,-s.y,-s.x); else if(f==1)d=vec3(-1.,-s.y,s.x); else if(f==2)d=vec3(s.x,1.,s.y);
  else if(f==3)d=vec3(s.x,-1.,-s.y); else if(f==4)d=vec3(s.x,-s.y,1.); else d=vec3(-s.x,-s.y,-1.);
  return normalize(d); }`;

// galactic frame: G = north galactic pole, C = towards the galactic centre (chosen so the band crosses the film's sky diagonally)
const G = V.norm([0.42, 0.78, -0.46]), C = V.norm(V.cross(G, V.norm([0.3, 0.55, 0.78]))), D = V.cross(G, C);

S.init = () => { gl = Film.gl;
  /* stars: apparent magnitudes follow the real count law (≈ ×3.2 per magnitude), temperatures a plausible naked-eye mix */
  const r = Film.rng(4021), N = nStars = 11000, a = new Float32Array(N * 8);
  const bb = T => { T /= 100; let R = T <= 66 ? 1 : 1.2929 * Math.pow(T - 60, -.1332), g = T <= 66 ? .39008 * Math.log(T) - .63184 : 1.12989 * Math.pow(T - 60, -.0755), b = T >= 66 ? 1 : T <= 19 ? 0 : .5432 * Math.log(T - 10) - 1.19625;
    const c = [R, g, b].map(x => Math.pow(Math.min(1, Math.max(0, x)), 2.2)), l = .2126 * c[0] + .7152 * c[1] + .0722 * c[2]; return c.map(x => x / l); };
  for (let i = 0; i < N; i++) {
    let d = Film.randDir(r);
    if (i > N * .62) {                                                                    // the faintest crowd towards the galactic plane
      const l = r() * 6.2831853, b = (r() + r() + r() - 1.5) * .34; const cl = Math.cos(l), sl = Math.sin(l);
      d = V.norm(V.add(V.add(V.mul(C, cl * Math.cos(b)), V.mul(D, sl * Math.cos(b))), V.mul(G, Math.sin(b)))); }
    const u = r(), m = i > N * .62 ? 4.6 + 2.6 * Math.sqrt(u) : Math.max(-1.2, 6.9 + Math.log10(u + 1e-5) / .5);          // magnitude
    const flux = 7.5 * Math.pow(10, -.29 * m);
    const k = r(), T = k < .1 ? 3300 + r() * 900 : k < .34 ? 4200 + r() * 1200 : k < .62 ? 5400 + r() * 1700 : k < .9 ? 7200 + r() * 3500 : 11000 + r() * 12000;
    const c = bb(T), sat = .75; a.set([d[0], d[1], d[2], flux, 1 + (c[0] - 1) * sat, 1 + (c[1] - 1) * sat, 1 + (c[2] - 1) * sat, r()], i * 8); }
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW);
  mStars = Film.mesh({ instanced: { 0: { buffer: buf, size: 4, stride: 32, offset: 0 }, 1: { buffer: buf, size: 4, stride: 32, offset: 16 } } });

  pStars = Film.program('sky-stars', `#include <frame>
  layout(location=0) in vec4 aDir; layout(location=1) in vec4 aCol; flat out vec3 vCol; flat out vec3 vC; uniform float uGain;
  void main(){ float z=dot(aDir.xyz,uCamFwd); vec2 n=vec2(dot(aDir.xyz,uCamRight),dot(aDir.xyz,uCamUp))/max(z,1e-4)/uTanHalf+uJitter;
    // same angular footprint at every resolution, never below what a pixel can hold without flicker
    float sg=max(.56,.62*uRes.y/804.); sg*=1.+.22*smoothstep(.8,4.,aDir.w); vec2 c=(n*.5+.5)*uRes;
    vCol=aCol.rgb*aDir.w*uGain; vC=vec3(c,sg);
    vec2 q=vec2(float(gl_VertexID==1||gl_VertexID==2||gl_VertexID==4),float(gl_VertexID==2||gl_VertexID==4||gl_VertexID==5))*2.-1.;
    gl_Position=z<=1e-3||max(abs(n.x),abs(n.y))>1.02?vec4(2.,2.,2.,1.):vec4(((c+q*(3.1*sg+.7))/uRes)*2.-1.,0.,1.); }`,
  `flat in vec3 vCol; flat in vec3 vC; out vec4 o; void main(){ vec2 d=gl_FragCoord.xy-vC.xy; o=vec4(vCol*exp(-dot(d,d)/(2.*vC.z*vC.z)),0.); }`);

  /* Milky Way: diffuse light only, baked once. Warm bulge, cooler arms, ragged dust lanes hugging the plane. */
  const N2 = 384; milky = Film.texture({ w: N2, h: N2, format: 'rgba16f', cube: true });
  const bake = Film.program('sky-milky-bake', null, `#include <noise>
  #include <math>
  in vec2 vUv; out vec4 o; uniform int uFace; uniform vec3 uG,uC,uD; ${DIR}
  void main(){ vec3 d=cubeDir(uFace,vUv); vec3 g=vec3(dot(d,uC),dot(d,uD),dot(d,uG)); // galactic coordinates
    float w1=fbm(g*2.3+4.,5),w2=fbm(g*5.1+9.,6); float b=asin(clamp(g.z,-1.,1.))+.05*w1; float cl=g.x/max(length(g.xy),1e-3); // cos longitude
    float bulge=exp(-sq(acos(clamp(g.x,-1.,1.))/.34)*.9)*exp(-sq(b/.17));
    float wid=.105+.05*smoothstep(.2,1.,cl); float disc=exp(-pow(abs(b)/wid,1.35))*(.34+.66*smoothstep(-1.,1.,cl));
    float clouds=.62+1.15*w2+.7*fbm(g*13.+2.,5);
    // dust: ridged filaments, strongest within a few degrees of the plane, branching off it here and there
    float rd=ridged(g*vec3(3.1,3.1,6.5)+vec3(1.3,7.7,2.1)+w1*.9,6); float dust=smoothstep(.32,.72,rd+.35*fbm(g*9.,4))*exp(-sq((b-.02-.05*w1)/(.075+.03*cl)));
    dust=max(dust,.75*exp(-sq((b-.012-.07*w1)/.022))*smoothstep(-.35,.5,cl+w2));
    float I=max((disc*clouds+1.35*bulge*(.8+.5*w2)),0.)*(1.-.9*clamp(dust,0.,1.)); vec3 col=mix(vec3(.78,.9,1.18),vec3(1.22,.98,.72),clamp(bulge*1.3+.32*disc+.3*dust,0.,1.));
    o=vec4(col*I*.021+vec3(.00016,.00019,.00026),1.); }`);
  const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, N2, N2); Film.state();
  for (let f = 0; f < 6; f++) { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, milky.tex, 0); bake.use({ uFace: f, uG: G, uC: C, uD: D }); Film.fsDraw(); }
  gl.deleteFramebuffer(fb); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  pMilky = Film.program('sky-milky', null, `#include <frame>
  in vec2 vUv; out vec4 o; uniform samplerCube uTex; uniform float uGain; void main(){ o=vec4(textureLod(uTex,rayDir(vUv),0.).rgb*uGain,1.); }`);

  /* sun: photosphere with wavelength-dependent limb darkening, edge anti-aliased analytically */
  pSun = Film.program('sky-sun', `#include <frame>
  uniform float uRad; void main(){ float z=dot(uSunDir,uCamFwd); vec2 n=vec2(dot(uSunDir,uCamRight),dot(uSunDir,uCamUp))/max(z,1e-4)/uTanHalf+uJitter;
    vec2 q=vec2(float(gl_VertexID==1||gl_VertexID==2||gl_VertexID==4),float(gl_VertexID==2||gl_VertexID==4||gl_VertexID==5))*2.-1.;
    float sec=1.+dot(n*uTanHalf,n*uTanHalf); // off-axis stretch of a rectilinear lens
    gl_Position=z<=.02?vec4(2.,2.,2.,1.):vec4(n+q*(uRad*1.1*sec/uTanHalf+3./uRes),0.,1.); }`,
  `#include <frame>
  out vec4 o; uniform float uRad,uPower; void main(){ vec3 d=rayDir(gl_FragCoord.xy/uRes); float a=length(cross(d,uSunDir)), px=2.*uTanHalf.y/uRes.y;
    float cov=clamp((uRad-a)/px+.5,0.,1.); float mu=sqrt(max(1.-min(a*a/(uRad*uRad),1.),0.)); vec3 ld=vec3(1.)-vec3(.50,.62,.76)*(1.-mu);
    vec3 c=uSunCol/max(uSunCol.g,1e-3); o=vec4(c*ld*uPower*cov,cov); }`);
};

S.draw = F => { const o = Object.assign({ stars: 1, milky: 1, sunRadius: .0052, sunPower: 20000 }, F.sky || {}), U = F.U;
  gl.bindVertexArray(Film.emptyVAO); Film.state();
  pMilky.use(U, { uTex: milky, uGain: o.milky }); Film.fsDraw();
  if (o.stars > 0) { Film.state({ blend: 'add' }); pStars.use(U, { uGain: o.stars }); mStars.draw(nStars, gl.TRIANGLES, 0, 6); }
  Film.state({ blend: 'premul' }); pSun.use(U, { uRad: o.sunRadius, uPower: o.sunPower }); gl.bindVertexArray(Film.emptyVAO); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.bindVertexArray(null);
};
Film.sky.sunRadius = F => (F.sky && F.sky.sunRadius) || .0052;
})();
