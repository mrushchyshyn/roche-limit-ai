// planet.js — the living world: baked surface / relief / city / cloud cube maps, scattering atmosphere, night side.
//
// ── What other modules can use ─────────────────────────────────────────────────────────────────────────────────────
// GLSL:   #include <planetSurface>          (pulls in <math> and <hash>; every global it adds starts with pl/planet/Pl/uPl/PL_, plus sampler uRnd)
// JS:     const prog = Film.program('mine', VS, FS, Film.planet.defines)   ← pass these defines (PL_STEPS, PL_SHADOW), otherwise the air/shadow
//                                                                            sampling differs from planet.draw. They exist after Film.planet.init().
//         prog.use(F.U, Film.planet.uniforms(F), {...yours})      sets every uniform and sampler of the chunk (9 texture units + uPlCam)
//
// All positions/directions are in PLANET SPACE (centre 0, radius 1, world axes); the camera is F.planet.cam (uPlCam).
// The chunk applies F.planet.spin itself: never rotate anything before calling it.
//
//   vec3 planetPixel(vec3 ro, vec3 rd, float fade, out vec3 T, out float cover)
//        The complete picture along one ray: ground+clouds+city lights+atmosphere+airglow. cover = 1 where ground/thick cloud hides
//        what is behind, T = transmittance of the air for things seen past the limb. fade 1 = living atmosphere, 0 = none.
//        planet.draw is drawTransmittance() followed by o = vec4(planetPixel(uPlCam, rayDir(gl_FragCoord.xy/uRes), 1., T, cover), cover),
//        blend 'premul' → do the same to match planet.draw exactly.
//   vec3 planetShade(vec3 dir, vec3 viewDir, vec3 sunDir, float foot, float cloud, out PlSurf s)
//        Radiance leaving the surface point dir (unit) towards viewDir (unit, surface → eye), clouds and city lights included, NO air in front.
//        foot  = size of one pixel on the ground in planet radii, before grazing stretch: uPlPix * distance.
//        cloud = 0..1, scales cloud opacity (use it to blow the clouds away). The smooth sphere is assumed: for displaced chunks pass the
//        ORIGINAL direction of the crust point as dir, so the picture stays glued to the rock.
//        struct PlSurf { vec3 albedo; float water; vec3 n; float city; float cloud; float height; float top; }
//          albedo bare ground, water 0..1, n unit relief normal (planet space), city light luminance, cloud 0..1 opacity seen,
//          height signed (-1 deep sea .. 0 coast .. 1 peaks), top altitude in radii of what the ray hit (cloud top) → end the air segment there.
//   vec3 planetAir(vec3 ro, vec3 rd, float t0, float t1, bool ground, float fade, out vec3 T)
//        In-scattered light and transmittance between distances t0..t1. ground = the segment ends on the surface (sampling crowds near the end).
//        final colour = colour * T + planetAir(...).
//   vec4 planetClouds(vec3 dir, float foot)   → amount 0..1, top height 0..1 (× PL_HC radii), cirrus 0..1, storminess 0..1
//   vec3 planetSunT(float r, float mu)        → transmittance of direct sunlight at radius r, mu = dot(up, sun); 0 in the planet's shadow
//   vec3 planetSkyE(float mu)                 → diffuse sky irradiance on the ground (already × sun colour)
//
//   Typical use for a cracked planet:   PlSurf s; vec3 c = planetShade(dir0, -rd, uPlSun, uPlPix*t, cloudLeft, s);
//                                       c = mix(c, lava, crack);  vec3 T; vec3 A = planetAir(ro, rd, tEnter, t, true, fade, T);  c = c*T + A;
//
// Textures (Film.planet.tex): surface srgba8 cube (land albedo or sea tint, a = signed height, .5 = coast) · aux rgba8 cube (rg = east/north slope,
//        b = sqrt(population/2.2), a = cube root of light density/6) · clouds rgba8 cube (amount, top, cirrus, storminess) · city rg8 · tau, ms, sky.
//        Cube maps live in the spun frame: use plTex(dir) for look-ups, plUntex() to come back.
// CPU:    Film.planet.probe(dir, spin) → {h, land, city, cloud, top, cirrus, storm}, coarse (64² per face), for finding good framing.
//         Film.planet.drawTransmittance(F, fade) multiplies the bound target by the limb's transmittance. Film.planet.bounds(F, radius) → NDC box.
//         Film.planet.light(F) → {dir, col}: planetshine; adds Film.destruct.light(F) while Film.destruct.active(F).
// Scene options (F.planet): spin (radians about +Y), nightGain (city lights ×, 1), moon (night ambient ×, 1), cloudGain (1), lightning (1),
//         airglow (1), haze (aerosol amount, 1; the baked tables assume 1), debug (1..9 shows a baked map) with debugWin [lon, lat, width] in degrees.
(function () {
'use strict';
const Film = globalThis.Film, { V } = Film; let gl;
const P = Film.planet = { tex: {}, TOP: 1.0185 };

/* ───────────────────── atmosphere: constants + LUT parametrisation shared by bake and runtime ─────────────────────
   Optical depths are Earth's; scale heights are ~15 % larger than real (in radii), so the limb is still razor thin. */
const ATMO = `
#include <math>
#define PL_TOP 1.0185
#define PL_HR .00148            // Rayleigh scale height
#define PL_HM .00030            // aerosol scale height
const vec3  plBR=vec3(.0510,.1020,.2060)/PL_HR;   // Rayleigh scattering at sea level (per radius), at the centres of the sRGB bands (~610/550/465 nm)
const float plBM=.028/PL_HM;                      // aerosol scattering
const float plBMe=.0315/PL_HM;                    // aerosol extinction
const vec3  plBO=vec3(.0440,.0390,.0040)/.0045;   // ozone absorption, tent layer centred at PL_OZ
#define PL_OZ .0040
#define PL_OW .0027
uniform float uPlHaze;
// densities (rayleigh, mie incl. a thin stratospheric haze, ozone) at altitude a
vec3 plDens(float a){ a=max(a,0.); return vec3(exp(-a/PL_HR),(exp(-a/PL_HM)+.030*exp(-a/.0017))*uPlHaze,max(0.,1.-abs(a-PL_OZ)/PL_OW)); }
vec3 plExt(vec3 d){ return plBR*d.x+vec3(plBMe)*d.y+plBO*d.z*.75; }
// Bruneton mapping of (r, mu) to the optical-depth table
const float plH=sqrt(PL_TOP*PL_TOP-1.);
vec2 plTauUv(float r,float mu){ float rho=sqrt(max(r*r-1.,0.)); float d=max(0.,-r*mu+sqrt(max(r*r*(mu*mu-1.)+PL_TOP*PL_TOP,0.)));
  float dmin=PL_TOP-r,dmax=rho+plH; float x=(d-dmin)/max(dmax-dmin,1e-6),y=rho/plH; return vec2((x*255.+.5)/256.,(y*63.+.5)/64.); }
`;
const FACE = `
vec3 cubeDir(int f, vec2 uv){ vec2 s=uv*2.-1.; vec3 d;
  if(f==0)d=vec3(1.,-s.y,-s.x); else if(f==1)d=vec3(-1.,-s.y,s.x); else if(f==2)d=vec3(s.x,1.,s.y);
  else if(f==3)d=vec3(s.x,-1.,-s.y); else if(f==4)d=vec3(s.x,-s.y,1.); else d=vec3(-s.x,-s.y,-1.);
  return normalize(d); }
`;
// noise used by the bakes (rotated octaves: no lattice alignment)
const BNOISE = `
#include <math>
uniform sampler3D uRnd;           // 64³ of random bytes: replaces hashing, which makes the D3D compiler crawl when inlined dozens of times
vec3 rnd(ivec3 i){ return texelFetch(uRnd,i&63,0).rgb; }
float gnoise(vec3 p){ vec3 fl=floor(p),f=p-fl,u=f*f*f*(f*(f*6.-15.)+10.); ivec3 i=ivec3(fl);
#define G_(o) dot(rnd(i+ivec3 o)*2.-1.,f-vec3 o)
 return mix(mix(mix(G_((0,0,0)),G_((1,0,0)),u.x),mix(G_((0,1,0)),G_((1,1,0)),u.x),u.y),mix(mix(G_((0,0,1)),G_((1,0,1)),u.x),mix(G_((0,1,1)),G_((1,1,1)),u.x),u.y),u.z); }
vec2 worley(vec3 p){ vec3 fl=floor(p),f=p-fl; ivec3 i=ivec3(fl); float d1=9.,d2=9.; for(int k=0;k<27;k++){ ivec3 g=ivec3(k%3,(k/3)%3,k/9)-1; vec3 r=vec3(g)+rnd(i+g)-f; float d=dot(r,r); if(d<d1){d2=d1;d1=d;} else if(d<d2)d2=d; } return sqrt(vec2(d1,d2)); }
const mat3 plM=mat3(0.,.8,.6,-.8,.36,-.48,-.6,-.48,.64);
vec4 gnd(vec3 p){ // gradient noise + analytic derivative
  vec3 fl=floor(p),f=p-fl,u=f*f*f*(f*(f*6.-15.)+10.),du=30.*f*f*(f*(f-2.)+1.); ivec3 i=ivec3(fl); vec3 g[8]; float v[8]; for(int k=0;k<8;k++){ ivec3 o=ivec3(k&1,(k>>1)&1,k>>2); g[k]=rnd(i+o)*2.-1.; v[k]=dot(g[k],f-vec3(o)); }
  float k0=v[0],k1=v[1]-v[0],k2=v[2]-v[0],k3=v[4]-v[0],k4=v[0]-v[1]-v[2]+v[3],k5=v[0]-v[2]-v[4]+v[6],k6=v[0]-v[1]-v[4]+v[5],k7=-v[0]+v[1]+v[2]-v[3]+v[4]-v[5]-v[6]+v[7];
  vec3 d=mix(mix(mix(g[0],g[1],u.x),mix(g[2],g[3],u.x),u.y),mix(mix(g[4],g[5],u.x),mix(g[6],g[7],u.x),u.y),u.z)+du*(vec3(k1,k2,k3)+u.yzx*vec3(k4,k5,k6)+u.zxy*vec3(k6,k4,k5)+k7*u.yzx*u.zxy);
  return vec4(k0+k1*u.x+k2*u.y+k3*u.z+k4*u.x*u.y+k5*u.y*u.z+k6*u.z*u.x+k7*u.x*u.y*u.z,d); }
// slopes accumulated from the larger octaves suppress the smaller ones: smooth valley floors, sharp crests, branching gullies
float erode(vec3 p,int oct,float k){ float a=.5,s=0.; vec3 d=vec3(0); mat3 m=mat3(1.); for(int i=0;i<10;i++){ if(i>=oct)break; vec4 n=gnd(p); n.x=.5-abs(n.x)*1.55; n.yzw*=-1.55*sign(.5-n.x); d+=m*n.yzw*.6; s+=a*n.x/(1.+k*dot(d,d)); p=plM*p*2.03+vec3(5.3,1.7,8.9); m=transpose(plM)*m; a*=.52; } return s; }
float fb(vec3 p,int oct,float gain){ float a=.5,s=0.; for(int i=0;i<12;i++){ if(i>=oct)break; s+=a*gnoise(p); p=plM*p*2.02+vec3(17.1,3.7,9.2); a*=gain; } return s; }
vec3 fb3(vec3 p,int oct,float gain){ vec3 r; for(int j=0;j<3;j++) r[j]=fb(p+vec3(31.4,-7.7,12.3)*float(j),oct,gain); return r; }
float rg(vec3 p,int oct,float gain){ float a=.5,s=0.,w=1.; for(int i=0;i<11;i++){ if(i>=oct)break; float n=1.-abs(gnoise(p))*1.7; n*=n; s+=a*n*w; w=clamp(n*1.5,0.,1.); p=plM*p*2.04+vec3(11.3,7.9,3.1); a*=gain; } return s; }
`;

// Road / settlement network: the same function is baked (for distant views) and evaluated per pixel up close, so the lights stay crisp.
// Cities sit at jittered cell points on the sphere, roads join each spot's nearest neighbours. px = pixel size in radii.
const NET = `
uniform sampler3D uRnd;
float plSq(float x){return x*x;}
float plNetLevel(vec3 p,float f,int seed,float pop,float px){
  vec3 x=p*f; ivec3 i=ivec3(floor(x)); vec3 a=vec3(9),b=vec3(9),c=vec3(9); float da=99.,db=99.,dc=99.,pa=0.,pb=0.,pc=0.,w=px*f,sum=0.;
  for(int k=0;k<27;k++){ ivec3 g=i+ivec3(k%3,(k/3)%3,k/9)-1; vec4 h=texelFetch(uRnd,(g+seed)&63,0); vec3 s=vec3(g)+.12+.76*h.xyz; float rr=length(s); if(abs(rr-f)>.60) continue; s/=rr;      // only points close to the sphere: then 27 cells are guaranteed to hold everything within .8
    vec3 dl=(s-p)*f; float d=dot(dl,dl); if(d>.64) continue;
    float P=h.w*h.w*(.25+.75*h.w)*(.25+pop); float R=.010+.075*P,A=R*R,B=A+w*w*.35,win=1.-d/.64;                                                                   // power-law sizes: many hamlets, few metropolises
    sum+=win*((.25+1.25*sqrt(P))*A/B*exp(-d/B)+P*(.20*exp(-sqrt(d)/(R*1.6+w*.5))+.030*exp(-sqrt(d)/(R*4.+w))));                                                         // every nearby town contributes: no cell edges
    if(d<da){dc=db;c=b;pc=pb;db=da;b=a;pb=pa;da=d;a=s;pa=P;} else if(d<db){dc=db;c=b;pc=pb;db=d;b=s;pb=P;} else if(d<dc){dc=d;c=s;pc=P;} }
  float wd=.0032+w*.55,th=.0032/wd; vec3 ab=b-a; float t=clamp(dot(p-a,ab)/max(dot(ab,ab),1e-9),0.,1.); float road=db>9.?0.:exp(-plSq(length(p-a-ab*t)*f/wd))*(.10+sqrt(pa*pb));
  ab=c-a; t=clamp(dot(p-a,ab)/max(dot(ab,ab),1e-9),0.,1.); road+=dc>9.?0.:exp(-plSq(length(p-a-ab*t)*f/wd))*(.06+.8*sqrt(pa*pc));
  return sum+road*th*.70; }
float plNet(vec3 p,sampler3D n3,float pop,float px){ // density of light for a population level 0..2
  vec4 w1=textureLod(n3,p*9.,1.),w2=textureLod(n3,p.zxy*47.,1.); vec3 pw=p+(vec3(w1.b,w1.g,w1.a)-.53)*.0085+(vec3(w2.b,w2.g,w2.a)-.53)*.0022; float d=smoothstep(.05,1.2,pop),D=0.,f=18.,g=2.9;
  for(int l=0;l<4;l++){ D+=g*plNetLevel(pw,f,l*17+3,pop,px)*(l==0?sqrt(pop):l==1?pop:pop*d); f*=2.45; g*=.62; }
  return D+.012*pop*d; }
`;
/* ───────────────────── runtime chunk ───────────────────── */
Film.glsl.planetSurface = `
${ATMO}
#include <hash>
uniform samplerCube uPlSurf,uPlAux,uPlCloud; uniform sampler2D uPlTau,uPlMs,uPlSky,uPlCity; uniform sampler3D uPlNoise;
uniform vec3 uPlSun,uPlSunE;      // direction to the sun, its irradiance
uniform vec2 uPlSpin;             // cos, sin of the planet's rotation
uniform float uPlPix;             // angle of one pixel (rad)
uniform float uPlTime,uPlCityGain,uPlMoon,uPlCloudGain,uPlGlow;
uniform vec4 uPlFlash[6];         // lightning: direction in texture space, power
${NET}
#define PL_HC .0019               // height of the highest cloud tops (radii)

uniform vec3 uPlCam;                                      // camera in planet space
struct PlSurf{ vec3 albedo; float water; vec3 n; float city; float cloud; float height; float top; };   // top: opacity-weighted altitude of what is seen

vec3 plTex(vec3 p){ return vec3(uPlSpin.x*p.x-uPlSpin.y*p.z,p.y,uPlSpin.y*p.x+uPlSpin.x*p.z); }      // planet space → texture space
vec3 plUntex(vec3 p){ return vec3(uPlSpin.x*p.x+uPlSpin.y*p.z,p.y,-uPlSpin.y*p.x+uPlSpin.x*p.z); }

/* — air — */
vec3 plTau(float r,float mu){ return textureLod(uPlTau,plTauUv(r,mu),0.).rgb; }
vec3 planetSunT(float r,float mu){ float mh=-sqrt(max(1.-1./(r*r),0.)); float vis=smoothstep(-.0052,.0052,mu-mh); return vis<=0.?vec3(0):exp(-plTau(r,max(mu,mh+1e-4)))*vis; }
vec3 planetSkyE(float mu){ return textureLod(uPlSky,vec2((clamp(mu,-.3,1.)+.3)/1.3*(255./256.)+.5/256.,.5),0.).rgb*uPlSunE; }
vec3 plMs(float a,float mu){ return textureLod(uPlMs,vec2((clamp(mu,-.35,1.)+.35)/1.35,sqrt(clamp(a/(PL_TOP-1.),0.,1.)))*(31./32.)+.5/32.,0.).rgb; }
#ifndef PL_SHADOW
#define PL_SHADOW 5
#endif
#ifndef PL_STEPS
#define PL_STEPS 14
#endif
vec3 planetAir(vec3 ro,vec3 rd,float t0,float t1,bool ground,float fade,out vec3 T){
  T=vec3(1); if(t1<=t0||fade<=0.) return vec3(0);
  float tc=-dot(ro,rd); vec3 cr=cross(ro,rd); float hc=dot(cr,cr)-1.;                 // hc: tangent radius² − 1 (well conditioned)
  float c=dot(rd,uPlSun); float pr=.0596831*(1.+c*c); const float g=.80; float pm=.1193662*(1.-g*g)*(1.+c*c)/((2.+g*g)*pow(max(1.+g*g-2.*g*c,1e-4),1.5));
  pm=pm*.86+.14*.0795775;
  vec3 L=vec3(0); float x0=t0-tc,x1=t1-tc; const float K=3.1; float ek=exp(K)-1.; float n=float(PL_STEPS);
  float xp=x0;
  for(int i=0;i<PL_STEPS;i++){                                                          // samples crowd towards the densest air
    float u=(float(i)+1.)/n,xn;
    if(ground) xn=x1-(x1-x0)*(exp(K*(1.-u))-1.)/ek;
    else { float s=u*2.-1.; float e=(exp(K*abs(s))-1.)/ek; xn=s<0.?x0*e:x1*e; }
    float dx=xn-xp,x=xp+dx*.5; xp=xn; if(dx<=0.) continue;
    float r2=1.+hc+x*x,r=sqrt(r2),a=(hc+x*x)/(1.+r); vec3 d=plDens(a)*fade; vec3 ext=plExt(d); vec3 tr=exp(-ext*dx);
    vec3 up=(ro+rd*(x+tc))/r; float ms=dot(up,uPlSun);
    float mh=-sqrt(max(1.-1./r2,0.)); float vis=smoothstep(-.0052,.0052,ms-mh);
    vec3 Ts=vis>0.?exp(-plTau(r,max(ms,mh+1e-4))*fade)*vis:vec3(0);
    vec3 sr=plBR*d.x; float sm=plBM*d.y;
    vec3 S=(sr*pr+sm*pm)*Ts+(sr+sm)*plMs(a,ms)*fade;
    L+=T*S*(1.-tr)/max(ext,vec3(1e-5)); T*=tr; }
  // what a polarising filter and a contrasty lens do to photographs from orbit: less veil when looking down, the full air towards the horizon
  if(ground){ vec3 e=ro+rd*t1; float k=smoothstep(.03,.42,-dot(rd,e)/length(e))*mix(1.,.02,smoothstep(1.10,1.55,length(ro))); L*=1.-.50*k; T=pow(T,vec3(1.-.42*k)); }
  // twilight arc: a camera exposed for the night sees the layers of the lit limb far more brightly and in purer colours than a scene-linear day exposure would
  { vec3 e=normalize(ro+rd*(ground?t1:clamp(tc,t0,t1))); float tw=1.-smoothstep(-.02,.22,dot(e,uPlSun)); if(tw>0.){ float fw=exp((c-1.)*11.); L=mix(L,max(mix(vec3(luma(L)),L,1.42),vec3(0))*vec3(1.02,1.07,1.)*(1.5+3.2*fw),tw); } }
  return L*uPlSunE; }

/* — clouds — */
// fine structure below the cube map's resolution. foot = pixel size on the ground (radii). Returns x: cauliflower detail that carves the edges, y: relief of the tops;
// z: field for fair-weather cumulus; x and y are zero-mean and every octave fades out (through the noise's mips) before it drops below a pixel
vec3 plCloudFine(vec3 q,float foot){
  const float f0=33.,f1=101.,f2=331.; float l=log2(max(foot*128.,1e-6));
  vec4 n0=textureLod(uPlNoise,q.yzx*f0,max(l+5.04,0.)),n1=textureLod(uPlNoise,q*f1,max(l+6.66,0.)),n2=textureLod(uPlNoise,plSwz(q)*f2,max(l+8.37,0.));
  float w=.55+.9*n0.b; float puff=(n0.r-.40)*.42+(n0.g-.56)*.55+(n1.r-.40)*.40*w+(n1.g-.56)*.55*w+(n2.g-.56)*.50*w+(n2.a-.5)*.42*w;
  return vec3(puff,(n0.g-.56)*.5+(n1.g-.56)*.65+(n1.a-.5)*.35+(n2.g-.56)*.55*w,n2.g*.62+n1.g*.30+n0.b*.22+(n2.a-.5)*.25); }
vec3 plWarp(vec3 q,float foot){ float l=max(log2(max(foot*128.*83.,1.)),1.); vec4 n=textureLod(uPlNoise,q.zxy*83.,l); return q+(vec3(n.b,n.g,n.a)-vec3(.5,.56,.5))*.0017; }
float plNear(float foot){ return 1.-smoothstep(1.4e-4,5.5e-4,foot); }                  // 1 = close enough to resolve single cumulus towers
// raw baked map with the fine structure folded in
vec4 plCloudAt(vec3 q,vec4 c,float foot){ vec3 f=plCloudFine(q,foot); float a=c.r,k=plNear(foot),hi=smoothstep(.2,.6,c.g); float e=a*(1.-a)*4.; e=e*(.75+.25*a)+.18*a;
  float x=a+f.x*(mix(.42*e,.62*min(e*1.4,1.)*(1.-.35*hi),k)); float w=mix(.40,.20,k),m=mix(.34,.40,k); a=clamp((x-m+w)/(2.*w),0.,1.); a*=mix(1.,smoothstep(.02,.16,c.r),k);
  if(k>0.){ vec4 g=textureLod(uPlNoise,q*3.1+.3,0.); float m=smoothstep(.34,.62,g.b*.55+textureLod(uPlNoise,q.zxy*14.,0.).b*.45)*(1.-smoothstep(.72,.95,abs(q.y))); float t=.84-.25*m-.12*c.r; a=max(a,k*.62*m*smoothstep(t-.06,t+.20,f.z)); c.g=max(c.g,.10*step(c.r,a)); }   // streets and fields of small cumulus   // the window narrows with distance: translucent average far away, crisp-edged towers close up
  c.g=clamp(c.g*(1.+(f.x*.40+f.y*.55)*(.40+.60*hi)),0.,1.); c.r=a; c.b=clamp(c.b*(1.+.8*f.x),0.,1.); return c; }
float plTop(vec4 c){ return PL_HC*c.g*smoothstep(0.,.95,c.r); }                         // cloud-top altitude
float plOpt(vec4 c){ float a=c.r; return 38.*a*a*a+7.*a*a; }                                          // optical thickness
float plAlpha(float tau){ return 1.-1./(1.+.150*tau); }                                               // two-stream reflectance of a conservative cloud, g≈.85
vec4 planetClouds(vec3 dir,float foot){ vec3 q=plWarp(plTex(dir),foot); return plCloudAt(q,textureLod(uPlCloud,q,log2(max(foot/7.7e-4,1.))),foot); }

/* — night lights — */
vec3 plCity(vec3 q,vec3 gx,vec3 gy,float foot){
  vec4 ax=textureGrad(uPlAux,q,gx,gy); float pop=ax.b*ax.b*2.2; if(pop<.004&&ax.a<.01) return vec3(0);
  float d=ax.a*ax.a*ax.a*6.,near=1.-smoothstep(4.5e-4,9e-4,foot); if(near>0.) d=mix(d,plNet(q,uPlNoise,pop,foot*.8),near);      // baked far away, analytic up close
  // street-level grain: tile with mean ≈ 1, only where it is resolvable; multiplies over two scales for a heavy-tailed distribution
  vec3 w=pow(abs(q),vec3(8.)); w/=w.x+w.y+w.z; const float s1=37.,s2=121.; float lod=log2(max(foot*1024.,1e-6)); vec2 t=vec2(0),u=vec2(0);
  if(w.x>.02){ t+=w.x*textureLod(uPlCity,q.zy*s1,lod+5.2).rg; u+=w.x*textureLod(uPlCity,q.zy*s2,lod+6.9).rg; } if(w.y>.02){ t+=w.y*textureLod(uPlCity,q.xz*s1+.37,lod+5.2).rg; u+=w.y*textureLod(uPlCity,q.xz*s2+.37,lod+6.9).rg; }
  if(w.z>.02){ t+=w.z*textureLod(uPlCity,q.xy*s1+.71,lod+5.2).rg; u+=w.z*textureLod(uPlCity,q.xy*s2+.71,lod+6.9).rg; }
  float dense=clamp(d*.35,0.,.45); float L=d*mix(.20+4.4*t.r,1.,dense)*mix(.12+4.8*u.r,1.,dense);
  float led=smoothstep(.40,.72,textureLod(uPlNoise,q*5.3,0.).b*.80+textureLod(uPlNoise,q*41.,1.).b*.18+.06*t.g);                         // districts that switched to white LEDs
  vec3 col=mix(vec3(1.40,.70,.22),vec3(1.02,.99,.92),led*.85); L*=1.+1.6*smoothstep(.0,.9,pop)*(1.-dense); return col*L*uPlCityGain*1.75; }

/* — surface point + everything above it, without the air in front — */
vec3 planetShade(vec3 dir,vec3 V,vec3 sunDir,float foot,float cloudAmt,out PlSurf s){
  vec3 q=plTex(dir),L=plTex(sunDir),Vq=plTex(V); float nv=max(dot(q,Vq),.0),nl=dot(q,L);
  // footprint of the pixel on the ground: minor axis e1, major axis stretched by the grazing view
  vec3 e1=cross(Vq,q); float el=length(e1); e1=el>1e-3?e1/el:normalize(cross(Vq,vec3(.31,.8,.52))); vec3 e2=cross(e1,Vq); vec3 gx=e1*foot,gy=(e2-Vq*dot(e2,q)/max(nv,.07))*foot;
  float fm=foot/sqrt(max(nv,.07));                                                                    // geometric-mean footprint for isotropic lookups
  vec3 st=L-q*nl; float sl=length(st); st/=max(sl,1e-3); float te=nl/max(sl,1e-3);                     // tangent towards the sun, tan(elevation)

  /* clouds: relief-march the cloud-top height field along the view ray */
  vec3 qc=q; vec4 c; float hh=0.;
  { float b=nv; float t=-b+sqrt(b*b+PL_HC*(2.+PL_HC));            // distance from the surface point back to the cloud-top shell
    int N=int(mix(14.,3.,smoothstep(.05,.6,nv))); float lod=max(log2(max(fm/7.7e-4,1.)),smoothstep(.6,.1,nv)*1.2); float pt=t,pd=PL_HC; vec3 pq=q;
    for(int i=1;i<=14;i++){ if(i>N)break; float tt=t*(1.-float(i)/float(N)); vec3 X=q+Vq*tt; float r=length(X); X/=r; float top=plTop(textureLod(uPlCloud,X,lod)); float dd=r-1.-top;
      if(dd<=0.){ float f=pd/max(pd-dd,1e-7); qc=normalize(mix(pq,X,f)); hh=max(r-1.,0.); break; } pd=dd; pq=X; } }
  qc=normalize(plWarp(qc,fm)); c=textureGrad(uPlCloud,qc,gx,gy); float top0=plTop(c); c.b=textureLod(uPlCloud,qc,log2(max(fm/7.7e-4,1.))+1.2).b; float thick=c.r; c=plCloudAt(qc,c,fm); c.r*=cloudAmt; c.b*=cloudAmt;
  float tau=plOpt(c),al=plAlpha(tau*(1.+.5*(1.-nv))); float top=plTop(c);

  /* ground */
  vec4 sf=textureGrad(uPlSurf,q,gx,gy); vec4 ax=textureGrad(uPlAux,q,gx,gy);
  float l1=log2(max(fm*61.*128.,1.)),l2=log2(max(fm*433.*128.,1.)); vec3 qd=q+(textureLod(uPlNoise,q*4.3+.4,0.).bga-vec3(.5,.56,.5))*vec3(.019,.013,.019)+(textureLod(uPlNoise,q.yzx*23.+.1,max(l1-1.4,0.)).bga-vec3(.5,.56,.5))*.0045; // wandering coordinates: the noise tile never lines up with itself
  vec4 n1=textureLod(uPlNoise,qd*61.,l1),n2=textureLod(uPlNoise,plSwz(qd)*433.,l2);
  float dt=(n1.b-.5)*.9+(n2.b-.5)*.8+(n2.a-.5)*.35;
  float hs=(sf.a-.5)*2.; float near=1.-smoothstep(.0,.22,abs(hs)); hs+=dt*.055*near;
  float wd=.012+clamp(fm*9.,0.,.12); float water=1.-smoothstep(-wd,wd,hs);
  #define plCrease(x) sqrt(((x)-.5)*((x)-.5)+.0036)
  float v1=plCrease(n1.b),v2=plCrease(n2.b);                                                          // rounded creases of the noise = little valleys
  vec3 land=sf.rgb*clamp(1.+dt*.20+(n1.a-.5)*.24+(n2.a-.5)*.22+(min(v1,.24)-.13)*.75+(min(v2,.24)-.13)*.6,.5,1.6);
  float depth=clamp(-hs,0.,1.); vec3 deep=mix(vec3(.0035,.0125,.034),sf.rgb,.55*smoothstep(.25,.9,depth));
  float reef=smoothstep(.42,.72,textureLod(uPlNoise,q*1.7+.2,0.).b)*smoothstep(.75,.35,abs(q.y)); float dk=depth*mix(3.4,1.,reef); vec3 sea=mix(mix(vec3(.018,.045,.042),vec3(.034,.120,.118),reef),vec3(.008,.040,.058),smoothstep(.0,.16,dk)); sea=mix(sea,deep,smoothstep(.04,.40,dk));
  s.albedo=mix(land,sea,water); s.water=water; s.height=hs;
  vec2 g2=ax.rg*2.-1.; g2=g2/max(1.-.8*length(g2),.2); vec3 te1=normalize(vec3(q.z,0.,-q.x)+vec3(1e-6,0,0)),te2=cross(q,te1); vec3 gr=te1*g2.x+te2*g2.y;
  float rough=min(length(g2)*.85+.030,.36)*(1.-water); vec3 q5=qd+st*4e-4; float n5=textureLod(uPlNoise,q5*61.,l1).b,n6=textureLod(uPlNoise,plSwz(qd+st*7e-5)*433.,l2).b; float dsl=(plCrease(n5)-v1)*1.5+(n5-n1.b)*.8+(plCrease(n6)-v2)*1.0+(n6-n2.b)*.5;   // finer relief: slope towards the sun
  vec3 n=normalize(q-gr*(1.-water)-st*dsl*rough*6.); s.n=plUntex(n);

  /* sunlight arriving at ground and cloud tops */
  vec3 Ts=planetSunT(1.0001,nl)*uPlSunE,Tc=planetSunT(1.+max(top,.0002),nl)*uPlSunE,Es=planetSkyE(nl); vec3 moon=vec3(.046,.058,.080)*uPlMoon;
  // cloud shadow on the ground, looked up where the sun ray crosses two typical cloud altitudes
  float ite=1./max(te,.045); vec3 s1=q+st*min(PL_HC*.22*ite,.03),s2=q+st*min(PL_HC*.65*ite,.05); float sfoot=max(fm,.0006+.02*PL_HC*ite);
  vec4 c1=textureLod(uPlCloud,s1,log2(max(sfoot/7.7e-4,1.))),c2=textureLod(uPlCloud,s2,log2(max(sfoot*1.6/7.7e-4,1.))); c1.r*=cloudAmt; c2.r*=cloudAmt;
  float sh=1.-.93*plAlpha(plOpt(c1)*2.2)*(1.-smoothstep(.35,.8,c1.g)*.6); sh*=1.-.9*plAlpha(plOpt(c2)*2.2)*smoothstep(.25,.6,c2.g);
  float ndl=max(dot(n,L),0.); float amb=1.-.45*al;
  vec3 E=Ts*sh*ndl+Es*amb*(.75+.25*sh)+moon; vec3 col=s.albedo*E/PI;
  if(water>.002){                                                                                     // sea: sky reflection + wind-roughened sun glint (Cox–Munk)
    vec3 qw=q+(vec3(textureLod(uPlNoise,q*4.1,0.).b,textureLod(uPlNoise,q.yzx*4.1,0.).b,textureLod(uPlNoise,q.zxy*4.1,0.).b)-.5)*.11;                             // slicks and wind lanes drawn out by eddies
    float wind=textureLod(uPlNoise,q*1.3,0.).b*.50+textureLod(uPlNoise,qw*7.,max(l1-3.1,0.)).b*.30+textureLod(uPlNoise,qw*29.,max(l1-1.1,0.)).b*.20; float ss=mix(.014,.052,smoothstep(.28,.72,wind));
    vec3 h=normalize(L+Vq); float hn=max(dot(h,q),.02),vh=max(dot(Vq,h),0.); float h2=hn*hn; float D=exp(-(1.-h2)/(h2*ss))/(PI*ss*h2*h2); float Fr=.02+.98*pow(1.-vh,5.);
    float cl=max(nl,.004),cv=max(nv,.02); float al1=cl/sqrt(ss*(1.-cl*cl)+1e-5),al2=cv/sqrt(ss*(1.-cv*cv)+1e-5);                                                 // Smith shadowing: low sun is hidden behind the waves
    float La=al1<1.6?(1.-1.259*al1+.396*al1*al1)/(3.535*al1+2.181*al1*al1):0.,Lb=al2<1.6?(1.-1.259*al2+.396*al2*al2)/(3.535*al2+2.181*al2*al2):0.;
    float glint=min(D*Fr/(4.*cv*(1.+La+Lb)),6.)*mix(.30,.62,smoothstep(.0,.28,nl));
    float Fs=.02+.98*pow(1.-max(nv,.10),5.)*.55; col+=water*(Ts*sh*glint*smoothstep(-.012,.06,nl)+(Es+moon)/PI*Fs*(1.-.5*al)); }

  /* cloud lighting: slope towards the sun, self-shadow march over the height field, then two-stream brightness */
  vec3 white=vec3(0);
  if(al>.002||c.b>.004){
    float e=max(fm*1.7,mix(.00042,.00016,plNear(fm))); vec3 qa=normalize(qc+st*e),qb=normalize(qc-st*e); float lc=log2(max(fm/7.7e-4,1.));
    vec4 cb0=textureLod(uPlCloud,qc,lc+3.2); vec4 ca=plCloudAt(qa,textureLod(uPlCloud,qa,lc),fm),cb=plCloudAt(qb,textureLod(uPlCloud,qb,lc),fm);
    float slope=(plTop(ca)-plTop(cb))/(2.*e); slope=slope/(1.+.35*abs(slope)); float sinE=nl,cosE=sl; float nn=(sinE-slope*1.7*cosE)/sqrt(1.+slope*slope*2.2);
    float ht0=PL_HC*cb0.g*smoothstep(0.,.95,cb0.r),crev=clamp((top-ht0)/(PL_HC*.16),-1.,1.);                 // how far the spot stands above (below) the deck around it
    float smax=clamp(PL_HC*ite,.0012,.045),occ=0.;
    for(int k=1;k<=PL_SHADOW;k++){ float u=float(k)/float(PL_SHADOW),d=smax*u*u; vec3 X=normalize(qc+st*d); float f=max(fm,d*.12); float tp=plTop(textureLod(uPlCloud,X,log2(max(f/7.7e-4,1.)))); float need=top0+d*max(te,.0)+d*d*.5;
      occ=max(occ,clamp((tp-need)/(PL_HC*.07+d*.10),0.,1.)); }
    float wrap=.16; float lit=clamp((nn+wrap)/(1.+wrap),0.,1.)*(1.-.82*occ);
    lit=mix(lit,max(nl,0.)*.9+.06*smoothstep(-.1,.05,nl),.22);                                         // light diffused inside the cloud evens out the relief
    white=Tc*lit*.93+Es*(.55+.45*c.g)*(1.-.35*occ)+moon*(.8+.4*nn+.4); white*=(.62+.42*al)*mix(1.,.80+.36*smoothstep(.25,.95,thick)+.16*crev,.35+.65*plNear(fm))/PI*vec3(.965,1.,1.05); }
  col=col*(1.-al)+white*al;
  // cirrus: thin ice high above everything else
  float ci=c.b*mix(.62,.80*smoothstep(.02,.75,c.b),plNear(fm)); ci=ci/(1.+.4*ci)*mix(1.6,1.,smoothstep(.1,.6,nv)); ci=clamp(ci,0.,.85); vec3 Ti=planetSunT(1.+PL_HC,nl)*uPlSunE; vec3 ice=(Ti*(max(nl,0.)*.8+.10*smoothstep(-.07,.06,nl))+Es*.7+moon*1.2)*.80/PI;
  col=col*(1.-ci)+ice*ci;

  /* night: city lights (sharp through gaps, a soft glow through cloud) and lightning */
  float night=1.-smoothstep(-.13,.04,nl); s.city=0.;
  if(night>0.){ vec3 cl=plCity(q,gx,gy,foot); float cov=1.-(1.-al)*(1.-ci); vec3 L0=cl*(1.-cov)*(1.-cov);
    if(cov>.03){ float a=textureLod(uPlAux,qc,max(log2(max(fm/7.7e-4,1.)),2.6)).a; L0+=vec3(1.2,.78,.42)*a*a*a*6.*.22*cov*(1.-.75*al)*uPlCityGain; }
    col+=L0*night; s.city=luma(cl);
    for(int i=0;i<6;i++){ if(uPlFlash[i].w<=0.) continue; vec3 dv=qc-uPlFlash[i].xyz*1.; float d2=dot(dv,dv); if(d2>.0025) continue; float sp=exp(-d2/.00006)+.16*exp(-d2/.0005); col+=vec3(.72,.82,1.25)*uPlFlash[i].w*sp*night*(.12+c.r*c.r*(.4+1.2*c.g)); } }
  s.cloud=1.-(1.-al)*(1.-ci); s.top=mix(max(hh,top)*al,PL_HC,ci*.8); return col; }

/* — whole picture along a ray — */
vec3 plAirglow(float hc,float x0,bool ground,vec3 up){ // thin emission layer ~95 km up; path length through nested shells. hc = tangent r²−1
  float s=0.; for(int i=0;i<5;i++){ float k=float(i)-2.; float a0=.0144+k*.0004,a1=a0+.0004; float A=max(a1*(2.+a1)-hc,0.),B=max(a0*(2.+a0)-hc,0.); s+=exp(-k*k*.45)*(sqrt(A)-sqrt(B)); }
  float s2=0.; { float A=max(.0182*2.018-hc,0.),B=max(.0150*2.015-hc,0.); s2=sqrt(A)-sqrt(B); }
  return (vec3(.36,.62,.18)*s*1.4+vec3(.50,.17,.12)*s2*.22)*(ground?.7:2.); }
vec3 planetPixel(vec3 ro,vec3 rd,float fade,out vec3 T,out float cover){
  T=vec3(1); cover=0.; vec3 cr=cross(ro,rd); float hc=dot(cr,cr)-1.,tc=-dot(ro,rd); float ht=PL_TOP*PL_TOP-1.-hc; if(ht<=0.) return vec3(0);
  float xt=sqrt(ht),t0=max(tc-xt,0.),t1=tc+xt; if(t1<=0.) return vec3(0);
  bool ground=hc<0.&&tc>0.; float tg=ground?tc-sqrt(-hc):t1; vec3 col=vec3(0),A;
  float hcl=PL_HC*(2.+PL_HC)-hc; vec3 X; PlSurf s;
  if(ground){ X=normalize(ro+rd*tg); col=planetShade(X,-rd,uPlSun,uPlPix*tg,uPlCloudGain,s); cover=1.; { float e=s.top*(2.+s.top)-hc; tg=e>0.?tc-sqrt(e):tg; } A=planetAir(ro,rd,t0,tg,true,fade,T); col=col*T+A; }
  else {
    A=planetAir(ro,rd,t0,t1,false,fade,T); col=A;
    if(hcl>0.&&tc>0.){ // silhouettes of cloud tops standing above the horizon
      X=normalize(ro+rd*tc); float h=length(ro+rd*tc)-1.; float foot=uPlPix*tc; vec4 c=planetClouds(X,foot*2.); float tp=plTop(c); float a=smoothstep(-foot,foot,tp-h)*plAlpha(plOpt(c)*3.)*uPlCloudGain;
      if(a>.003){ float nl=dot(X,uPlSun); vec3 w=(planetSunT(1.+tp,nl)*uPlSunE*(.12+.6*max(nl,0.))+planetSkyE(nl)*.8+.01*uPlMoon)*.8/PI; vec3 T2,A2; A2=planetAir(ro,rd,t0,tc,true,fade,T2); col=mix(A,w*T2+A2,a); cover=a; } } }
  if(uPlGlow>0.){ vec3 up=normalize(ro+rd*(ground?tg:tc)); float nt=1.-smoothstep(-.32,-.05,dot(up,uPlSun)); if(nt>0.) col+=plAirglow(hc,0.,ground,up)*nt*uPlGlow*fade*mix(1.,.30,smoothstep(1.25,2.4,length(ro))); }
  return col; }
`.replace('vec3 plCloudFine', 'vec3 plSwz(vec3 q){ return vec3(.36*q.x+.48*q.y-.8*q.z,-.8*q.x+.6*q.y,.48*q.x+.64*q.y+.6*q.z); }\nvec3 plCloudFine');

/* ───────────────────── bakes ───────────────────── */
let fbo;
const cube = (n, format, mip = true, aniso = 0) => Film.texture({ w: n, h: n, format, cube: true, filter: mip ? 'mip' : 'linear', aniso });
// run a program over all six faces, in tiles so that slow GPUs never hit the driver's watchdog
function bakeCube(prog, tex, uniforms, level = 0) {
  const n = tex.w >> level, tiles = n > 1024 ? 4 : n > 256 ? 2 : 1, s = Math.ceil(n / tiles); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, n, n); Film.state(); gl.enable(gl.SCISSOR_TEST);
  for (let f = 0; f < 6; f++) { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, tex.tex, level); prog.use(uniforms, { uFace: f, uSize: n });
    for (let y = 0; y < tiles; y++) for (let x = 0; x < tiles; x++) { gl.scissor(x * s, y * s, s, s); Film.fsDraw(); } gl.flush(); }
  gl.disable(gl.SCISSOR_TEST);
}
function bake2D(prog, tex, uniforms) { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex.tex, 0); gl.viewport(0, 0, tex.w, tex.h); Film.state(); prog.use(uniforms); Film.fsDraw(); }

/* — atmosphere tables — */
const TAU_FS = `${ATMO}
in vec2 vUv; out vec4 o; void main(){ vec2 g=vec2((gl_FragCoord.x-.5)/255.,(gl_FragCoord.y-.5)/63.); float rho=g.y*plH,r=sqrt(rho*rho+1.); float dmin=PL_TOP-r,dmax=rho+plH,d=dmin+g.x*(dmax-dmin);
  float mu=d<=0.?1.:clamp((plH*plH-rho*rho-d*d)/(2.*r*d),-1.,1.); vec3 t=vec3(0); const int N=160;
  for(int i=0;i<N;i++){ float u=(float(i)+.5)/float(N); float x=d*u*u,dx=d*2.*u/float(N); float ri=sqrt(r*r+x*x+2.*r*mu*x); t+=plExt(plDens(ri-1.))*dx; } o=vec4(t,1.); }`;
const MS_FS = `${ATMO}
uniform sampler2D uPlTau; in vec2 vUv; out vec4 o;
vec3 sunT(float r,float mu){ float mh=-sqrt(max(1.-1./(r*r),0.)); float v=smoothstep(-.0052,.0052,mu-mh); return exp(-textureLod(uPlTau,plTauUv(r,max(mu,mh+1e-4)),0.).rgb)*v; }
void main(){ vec2 g=(gl_FragCoord.xy-.5)/31.; float mus=g.x*1.35-.35,r=1.+g.y*g.y*(PL_TOP-1.)+1e-5; vec3 sun=vec3(sqrt(max(1.-mus*mus,0.)),mus,0.); vec3 L2=vec3(0),F=vec3(0);
  for(int j=0;j<64;j++){ float z=1.-(float(j)+.5)/32.,ph=float(j)*2.39996; float sz=sqrt(max(1.-z*z,0.)); vec3 d=vec3(cos(ph)*sz,z,sin(ph)*sz),p=vec3(0,r,0); vec2 g0=raySphere(p,d,1.),g1=raySphere(p,d,PL_TOP); bool hit=g0.x>0.&&g0.x<1e8; float tm=hit?g0.x:g1.y; vec3 T=vec3(1); float prev=0.;
    for(int i=0;i<18;i++){ float u=(float(i)+1.)/18.; float x1=tm*(hit?1.-(1.-u)*(1.-u):u*u); float dx=x1-prev,x=prev+dx*.5; prev=x1; vec3 q=p+d*x; float ri=length(q); vec3 de=plDens(ri-1.); vec3 ext=plExt(de),sc=plBR*de.x+plBM*de.y,tr=exp(-ext*dx),w=T*(1.-tr)/max(ext,vec3(1e-6)); L2+=w*sc*sunT(ri,dot(q,sun)/ri)*.0795775; F+=w*sc; T*=tr; }
    if(hit){ vec3 q=normalize(p+d*tm); float nl=max(dot(q,sun),0.); L2+=T*nl*sunT(1.00001,nl)*.30/PI; } }
  L2/=64.; F/=64.; o=vec4(L2/(1.-min(F,vec3(.95))),1.); }`;
const SKY_FS = `${ATMO}
uniform sampler2D uPlTau,uPlMs; in vec2 vUv; out vec4 o;
vec3 sunT(float r,float mu){ float mh=-sqrt(max(1.-1./(r*r),0.)); float v=smoothstep(-.0052,.0052,mu-mh); return exp(-textureLod(uPlTau,plTauUv(r,max(mu,mh+1e-4)),0.).rgb)*v; }
void main(){ float mus=(gl_FragCoord.x-.5)/255.*1.3-.3; vec3 sun=vec3(sqrt(max(1.-mus*mus,0.)),mus,0.),E=vec3(0);
  for(int j=0;j<96;j++){ float z=sqrt((float(j)+.5)/96.),ph=float(j)*2.39996,sz=sqrt(1.-z*z); vec3 d=vec3(cos(ph)*sz,z,sin(ph)*sz),p=vec3(0,1.00001,0); float tm=raySphere(p,d,PL_TOP).y; float c=dot(d,sun); const float g=.76; float pr=.0596831*(1.+c*c),pm=.1193662*(1.-g*g)*(1.+c*c)/((2.+g*g)*pow(max(1.+g*g-2.*g*c,1e-4),1.5)); vec3 T=vec3(1),L=vec3(0); float prev=0.;
    for(int i=0;i<20;i++){ float u=(float(i)+1.)/20.; float x1=tm*u*u,dx=x1-prev,x=prev+dx*.5; prev=x1; vec3 q=p+d*x; float ri=length(q),ms=dot(q,sun)/ri; vec3 de=plDens(ri-1.),ext=plExt(de),tr=exp(-ext*dx),sr=plBR*de.x; float sm=plBM*de.y;
      vec3 S=(sr*pr+sm*pm)*sunT(ri,ms)+(sr+sm)*textureLod(uPlMs,vec2((clamp(ms,-.35,1.)+.35)/1.35,sqrt(clamp((ri-1.)/(PL_TOP-1.),0.,1.)))*(31./32.)+.5/32.,0.).rgb; L+=T*S*(1.-tr)/max(ext,vec3(1e-6)); T*=tr; }
    E+=L; }
  o=vec4(E*PI/96.,1.); }`;

/* — terrain —
   1. BASE: continents (domain-warped fbm), young mountain belts, old uplands, rock hardness.
   2. ERODE: fluvial erosion on the sphere, coarse → fine. Every cell drains to its steepest neighbour, drainage area accumulates downstream,
      rivers cut with the stream-power law  dh/dt = uplift − k·√area·slope  (implicit in the receiver, hence stable). Gives real dendritic valleys.
   3. HEIGHT: final elevation = eroded land + fine relief, sea floor from the continent field.                                                      */
const BASE = `
vec4 base(vec3 p,out float hard){ // x: continent field (0 = shore), y: uplift, z: mountain belt, w: uplands
  vec3 w=fb3(p*1.45+vec3(3.1,8.2,1.7),5,.5); vec3 q=p+.42*w;
  float lo=fb(q*1.05+vec3(7.3,2.2,4.9),3,.5); float c=lo*1.5+.62*fb(q*2.9+vec3(1.,5.,2.),9,.56);           // continents + fractal coasts
  float belt=1.-smoothstep(.0,.17,abs(fb(q*1.25+vec3(12.7,4.4,9.1),3,.5)+.05)); belt*=smoothstep(-.4,.2,fb(p*2.7+21.,3,.5)+.12);
  float arc=1.-smoothstep(.0,.05,abs(fb(q*2.1+vec3(2.7,14.4,1.1),4,.5)));                                     // island arcs / submarine ridges
  float e=c*2.2-.085+belt*.12+arc*.10; float up=smoothstep(-.08,.32,fb(p*3.3+50.,4,.55)); float ru=rg(p*7.5+.35*w,6,.5);
  hard=clamp(.55+1.5*fb(q*9.+8.,5,.6),.15,1.6); float u=.0032+.022*up*up*(.25+1.3*ru*ru)+belt*(.014+.13*ru*ru+.02*up)+arc*.02; return vec4(e,u,belt,up); }
`;
const STATIC_FS = `${BNOISE}${FACE}${BASE}
in vec2 vUv; out vec4 o; uniform int uFace; void main(){ vec3 p=cubeDir(uFace,vUv); float hd; vec4 b=base(p,hd); o=vec4(b.x,b.y,hd,.05*max(b.x,0.)+.02*(b.z+b.w)+.012*fb(p*23.,6,.6)); }`;
const ERODE_FS = `${FACE}
in vec2 vUv; out vec4 o; uniform int uFace; uniform float uSize,uFirst,uDt; uniform samplerCube uS,uSt; // state: height, drainage area, receiver id
float cellId(vec3 d){ vec3 a=abs(d); float f,m; vec2 s; if(a.x>=a.y&&a.x>=a.z){ m=a.x; f=d.x>0.?0.:1.; s=vec2(d.x>0.?-d.z:d.z,-d.y); } else if(a.y>=a.z){ m=a.y; f=d.y>0.?2.:3.; s=vec2(d.x,d.y>0.?d.z:-d.z); } else { m=a.z; f=d.z>0.?4.:5.; s=vec2(d.z>0.?d.x:-d.x,-d.y); }
  vec2 c=clamp(floor((s/m*.5+.5)*uSize),0.,uSize-1.); return (f*uSize+c.y)*uSize+c.x; }
void main(){ vec3 p=cubeDir(uFace,vUv); vec4 st=textureLod(uSt,p,0.); if(st.x<=0.){ o=vec4(0.,0.,-1.,0.); return; }
  vec4 c=textureLod(uS,p,0.); if(uFirst>.5) c=vec4(max(c.x,0.)+(uFirst>1.5?max(st.w,.001):0.),c.y,-1.,0.);
  float me=cellId(p),cs=256./uSize,A=cs*cs,best=0.,hr=c.x,mn=1e9,lap=0.,id=-1.,dr=cs;
  for(int k=0;k<9;k++){ if(k==4) continue; vec2 of=vec2(float(k%3)-1.,float(k/3)-1.); vec3 d=cubeDir(uFace,vUv+of/uSize); vec4 n=textureLod(uS,d,0.); if(uFirst>.5) n.x=max(n.x,0.)+(uFirst>1.5?max(textureLod(uSt,d,0.).w,0.):0.);
    float ds=cs*length(of); if(uFirst<.5&&n.z>=0.&&abs(n.z-me)<.5) A+=n.y; float sl=(c.x-n.x)/ds; if(sl>best){ best=sl; hr=n.x; id=cellId(d); dr=ds; } mn=min(mn,n.x); lap+=(n.x-c.x)/(ds*ds); }
  float h=c.x; if(id<0.) h=mn+.0004*cs;                                                            // pit: fill until it spills
  else { float k=uDt*sqrt(A)*.55/(st.z*dr); h=(h+uDt*st.y+k*hr)/(1.+k); }
  h+=lap*cs*cs*.035; o=vec4(max(h,1e-4),min(A,60000.),id,0.); }`;
const HEIGHT_FS = `${BNOISE}${FACE}${BASE}
in vec2 vUv; out vec4 o; uniform int uFace; uniform samplerCube uE; uniform float uES; // r elevation (0 = sea level, ~1 = highest peaks), g mountain mask, b river size, a inland-ness
void main(){ vec3 p=cubeDir(uFace,vUv); float hd; vec4 b=base(p,hd); float e=b.x,h; float river=0.;
  if(e<=0.) h=e*.55; else {
    vec3 t1=normalize(cross(p,abs(p.y)<.9?vec3(0,1,0):vec3(1,0,0))),t2=cross(p,t1); float s=1.5708/uES; vec3 pw=p+s*1.1*fb3(p*uES*.11,3,.55); vec4 E=vec4(0);
    for(int k=0;k<5;k++){ vec2 of=k==4?vec2(0):vec2(k&1,k>>1)-.5; vec4 v=textureLod(uE,pw+(t1*of.x+t2*of.y)*s*1.15,0.); E+=vec4(v.x,log2(1.+max(v.y,0.)*16.),0.,1.)*(k==4?.28:.18); }
    h=E.x; float er=erode(p*131.,4,1.2); h+=er*(.0035+.075*min(h,.35)); h=max(h,.0006)+.02*smoothstep(0.,.03,e)*.1; river=clamp((textureLod(uE,pw,1.4).z-5.4)/5.5,0.,1.); }
  o=vec4(h,b.z*smoothstep(-.03,.22,e),river,e); }`;

/* — climate, colour, relief gradient, cities — */
const SURF_FS = `${BNOISE}${FACE}
#ifdef AUX
${NET.replace('uniform sampler3D uRnd;', '')}
uniform sampler3D uNoise3D;
#endif
in vec2 vUv; out vec4 o; uniform int uFace; uniform samplerCube uH; uniform float uSize;
float climateP(vec3 p,float al,float inland){ // precipitation 0..1
  al=abs(al+.42*fb(p*1.9+vec3(4.,13.,8.),4,.5)); float P=.95*exp(-sq(al/.22))+.66*exp(-sq((al-.88)/.34))+.13; P+=1.25*fb(p*1.55+vec3(40.,3.,8.),7,.52); P-=.22*smoothstep(.15,.8,inland); P+=.16*exp(-max(inland,0.)/.05); return clamp(P,0.,1.2); }
void main(){ vec3 p=cubeDir(uFace,vUv); vec4 H=textureLod(uH,p,0.); float h=H.r,sl=abs(p.y),lat=asin(clamp(p.y,-1.,1.)),al=abs(lat);
  vec3 t1=normalize(vec3(p.z,0.,-p.x)+vec3(1e-6,0,0)),t2=cross(p,t1); float e=1.5708/uSize; // east, north
  float hx=textureLod(uH,p+t1*e,0.).r-textureLod(uH,p-t1*e,0.).r,hy=textureLod(uH,p+t2*e,0.).r-textureLod(uH,p-t2*e,0.).r; vec3 g=(t1*hx+t2*hy)/(2.*e);
  float slope=length(g)*.0016;
  float nA=fb(p*5.3+11.,6,.55),nB=fb(p*19.+23.,6,.55),nC=fb(p*71.+3.,4,.62);
  float T=29.-44.*pow(sl,2.8)-25.*max(h-.03,0.)+7.*nA+4.*nB; float P=climateP(p,al,H.a);
  float ice=max(smoothstep(-9.,-15.,T-5.*nB)*step(h,0.),0.);                                              // sea ice
  float land=smoothstep(-.004,.006,h);
#ifdef AUX
  { // relief gradient (east, north), population, light density
    vec2 gg=vec2(hx,hy)/(2.*e)*.0072; gg/=1.+.8*length(gg);
    float temp=smoothstep(-3.,9.,T)*(1.-.45*smoothstep(25.,30.,T)); float wet=smoothstep(.16,.42,P)*(1.-.55*smoothstep(.85,1.1,P)); float coast=exp(-max(h,0.)/.012); float river=smoothstep(.02,.4,textureLod(uH,p,2.).b);
    float civ=smoothstep(-.10,.22,fb(p*1.9+vec3(5.,77.,3.),5,.55)); float pop=civ*temp*(wet*.85+.08+.6*river+.35*coast)*(1.-smoothstep(.14,.34,h))*(1.+.8*coast+.5*river); pop*=.45+1.9*max(fb(p*8.+90.,5,.55)+.22,0.);
    pop=clamp(pop,0.,2.2)*land; float D=pop>.004?plNet(p,uNoise3D,pop,e*1.1):0.;
    o=vec4(gg*.5+.5,sqrt(pop/2.2),pow(clamp(D/6.,0.,1.),1./3.)); }
#else
  /* colour. Linear reflectances as measured from orbit. cv: how far the spot stands above its surroundings (−1 valley … +1 crest) */
  float cv=clamp((h-textureLod(uH,p,3.3).r)*34.,-1.,1.)*.6+clamp((h-textureLod(uH,p,1.6).r)*70.,-1.,1.)*.4; vec3 wrp=p+.03*fb3(p*6.,4,.5);
  vec3 rain=vec3(.026,.050,.017),forest=vec3(.042,.064,.027),boreal=vec3(.033,.046,.027),grass=vec3(.120,.122,.056),savan=vec3(.190,.150,.075),steppe=vec3(.245,.200,.120);
  vec3 sandc=mix(vec3(.52,.395,.245),vec3(.43,.275,.150),smoothstep(-.2,.25,fb(p*3.7+61.,4,.5))),rockd=mix(vec3(.240,.165,.108),vec3(.120,.095,.078),smoothstep(-.12,.25,fb(wrp*13.+4.,6,.6))),tundra=vec3(.140,.124,.088),rock=vec3(.165,.142,.118);
  float Pn=P+.20*nB+.10*nC-.11*cv+.20*smoothstep(.0,.5,H.b)*smoothstep(.02,.1,h);
  // deserts: sand seas with wind-combed dunes in the basins, dark varnished rock on the heights, pale wadis in between
  vec3 dw=normalize(vec3(.45,.72,.53)+1.2*fb3(p*3.1,2,.5)); float dune=fb((p+dw*dot(p,dw)*3.2+.02*fb3(p*14.,3,.5))*88.,3,.6);
  float rocky=clamp(smoothstep(-.14,.20,fb(wrp*4.3+17.,6,.6)+.10*cv)+smoothstep(.06,.35,slope)*.9+H.g*.5,0.,1.);
  vec3 dry=mix(sandc*(.95+.30*dune+.25*nC),rockd*(1.+.55*fb(wrp*47.,4,.6)),rocky); dry*=1.-.26*cv*rocky; dry=mix(dry,sandc*1.05,rocky*smoothstep(-.15,-.7,cv)*.6);
  dry=mix(dry,vec3(.60,.56,.49),smoothstep(.30,.40,nB-nA*.4)*.55*(1.-smoothstep(.03,.06,h)));           // salt pans
  vec3 v=mix(dry,steppe*(1.+.5*nC-.15*cv),smoothstep(.17,.31,Pn)); v=mix(v,savan,smoothstep(.27,.41,Pn)*smoothstep(8.,18.,T)); v=mix(v,grass,smoothstep(.35,.52,Pn));
  vec3 wood=mix(boreal,mix(forest,rain,smoothstep(19.,25.,T)),smoothstep(-2.,8.,T))*(1.+.35*nB+.5*nC-.22*cv); float tree=smoothstep(.40,.68,Pn+.14*nC+.05*cv); v=mix(v,wood,tree);
  // farmland: patchwork of tans and greens on temperate/tropical plains
  float farm=smoothstep(.28,.42,Pn)*(1.-smoothstep(.70,.90,Pn))*smoothstep(4.,12.,T)*(1.-smoothstep(.05,.12,h))*smoothstep(-.10,.15,fb(p*6.+33.,4,.5))*(1.-smoothstep(.02,.12,slope)); vec3 cell=rnd(ivec3(floor(p*560.+3.*fb3(p*160.,2,.5)))); v=mix(v,mix(vec3(.175,.150,.080),vec3(.068,.090,.034),cell.x)*(.75+.6*cell.y),farm*.62);
  v=mix(v,tundra*(1.+.6*nC),smoothstep(1.,-5.,T)*(1.-.35*tree)); v=mix(v,rock*(1.+.7*nC),clamp(smoothstep(.10,.45,slope)*.7+smoothstep(.20,.42,h)*.6,0.,1.)*(1.-.65*tree*smoothstep(.40,.12,h)));
  v=mix(v,vec3(.030,.046,.040),smoothstep(.45,1.,H.b)*.45*smoothstep(.18,.4,P)); v*=1.+.30*nB;
  float snow=smoothstep(-5.,-9.,T+5.*nC-3.*cv+3.*nB); snow*=mix(.12,1.,smoothstep(.05,.10,length(p-vec3(.6704,.5720,.4727)))); /* one lone snow massif read as a letter */  vec3 sn=vec3(.72,.76,.80)*(.92+.25*nB); v=mix(v,sn,snow*(.93-.35*tree));
  vec3 seaT=vec3(.0035,.0135,.036)*(1.+.9*nA)+vec3(.000,.006,.0025)*smoothstep(.0,.5,fb(p*3.+70.,5,.55)+.35*smoothstep(.6,1.1,al)); // plankton-green swirls at high latitude
  float hh=h; if(ice>0.){ float k=ice*smoothstep(-.10,.12,nC+nB*.6+(ice-.45)); hh=mix(h,.06,k); v=mix(v,vec3(.60,.66,.71)*(.92+.4*nC),k); }
  float hs=hh<0.?hh*5.5:hh*7.; vec3 col=mix(seaT,v,smoothstep(-.035,-.012,hh));
  o=vec4(clamp(col,0.,1.),clamp(.5+.5*hs/(1.+.55*abs(hs)),0.,1.));
#endif
}`;

/* — street-level light web, tileable. r: web + points (mean ≈ .19), g: per-block variation — */
const CITY_FS = `
#include <hash>
in vec2 vUv; out vec4 o; float sq(float x){return x*x;}
vec2 h2(vec2 p,float n,float s){ p=mod(p,n); return hash22(p+s); }
void lev(vec2 uv,float n,float seed,out float road,out float pt,out float id){ vec2 x=uv*n,i=floor(x); vec2 a=vec2(0),b=vec2(0),c=vec2(0); float da=9.,db=9.,dc=9.;id=0.;
  for(int yy=-1;yy<=1;yy++)for(int xx=-1;xx<=1;xx++){ vec2 g=i+vec2(xx,yy); vec2 h=h2(g,n,seed); vec2 s=g+.1+.8*h; float d=dot(s-x,s-x); if(d<da){dc=db;c=b;db=da;b=a;da=d;a=s;id=fract(h.x*7.13+h.y*3.7);}else if(d<db){dc=db;c=b;db=d;b=s;}else if(d<dc){dc=d;c=s;} }
  float w=.030+n/1024.*.7; vec2 ab=b-a; float t=clamp(dot(x-a,ab)/max(dot(ab,ab),1e-6),0.,1.); road=exp(-sq(length(x-a-ab*t)/w)); ab=c-a; t=clamp(dot(x-a,ab)/max(dot(ab,ab),1e-6),0.,1.); road=max(road,.8*exp(-sq(length(x-a-ab*t)/w)));
  pt=exp(-da/sq(.07+n/1024.*.6))*id*id; }
void main(){ float r,p,i; vec2 u=vUv; float L=0.; lev(u,7.,1.,r,p,i); float g=i; L+=r*.20+p*3.4; lev(u,23.,5.,r,p,i); L+=r*.17+p*3.0; g=g*.5+.5*i; lev(u,67.,9.,r,p,i); L+=r*.10*step(.35,g)+p*2.2; lev(u,190.,13.,r,p,i); L+=p*1.6+.02;
  o=vec4(clamp(L*.33,0.,1.),g,0.,1.); }`;

/* — wind: large vortices + jets + multi-scale curl noise. rgb velocity (radians per unit time), a cyclone proximity — */
const WIND_FS = `${BNOISE}${FACE}
in vec2 vUv; out vec4 o; uniform int uFace; uniform vec4 uVort[36]; uniform vec4 uVpar[36];
float psi(vec3 p){ return .32*gnoise(p*2.1+5.)+.150*gnoise(p*4.3+15.)+.050*gnoise(p*9.1+25.)+.012*gnoise(p*19.+35.)+.0035*gnoise(p*41.+45.); }
void main(){ vec3 p=cubeDir(uFace,vUv); float lat=asin(clamp(p.y,-1.,1.)),al=abs(lat); vec3 east=normalize(vec3(p.z,0.,-p.x)+vec3(1e-5,0,0));
  vec3 v=east*(.34*exp(-sq((al-.80)/.22))-.20*exp(-sq(al/.24)))*smoothstep(0.,.15,length(p.xz)); float prox=0.;
  vec3 t1=normalize(cross(p,abs(p.y)<.9?vec3(0,1,0):vec3(1,0,0))),t2=cross(p,t1); const float e=.004; float a=psi(p); float dx=(psi(normalize(p+t1*e))-a)/e,dy=(psi(normalize(p+t2*e))-a)/e;
  v+=(t2*dx-t1*dy)*.62*(.35+.65*smoothstep(.12,.6,al));
  for(int i=0;i<36;i++){ vec3 c=uVort[i].xyz; float R=uVort[i].w; if(R<=0.) continue; float cd=clamp(dot(c,p),-1.,1.); vec3 tg=cross(c,p); float sd=length(tg); float d=atan(sd,cd); if(d>R*5.) continue; tg/=max(sd,1e-5); float x=d/R;
    float fade=1.-smoothstep(2.4,5.,x); float vt=uVpar[i].x*R*x/pow(1.+x*x,1.18)*fade; vec3 inw=normalize(c-p*cd+1e-6); v+=tg*vt+inw*abs(vt)*uVpar[i].y; prox=max(prox,uVpar[i].z*exp(-x*x*.9)); }
  v-=p*dot(p,v); o=vec4(v,prox); }`;

/* — clouds: r amount, g top height, b cirrus, a storminess — */
const CLOUD_FS = `${BNOISE}${FACE}
in vec2 vUv; out vec4 o; uniform int uFace; uniform samplerCube uWind,uH; uniform sampler3D uNoise3D; uniform vec4 uVort[36]; uniform vec4 uVpar[36];
uniform float uSize;
#ifndef LARGE
uniform samplerCube uAir;
#endif
vec4 nz(vec3 p){ return textureLod(uNoise3D,p,0.); }
vec4 nzf(vec3 p,float f,float o){ return textureLod(uNoise3D,p*f+o,max(0.,log2(f*201./uSize)+.3)); } // no detail finer than a texel
// fibres: noise averaged along the streamline through p (line integral convolution) → cirrus streaks combed by the wind
vec2 comb(vec3 p){ vec2 f=vec2(0); float w=0.; vec3 q=p; for(int i=0;i<30;i++){ vec3 v=textureLod(uWind,q,0.).xyz; q=normalize(q-v/max(length(v),.12)*.0042); float k=1.-float(i)/30.; f+=k*vec2(nzf(q,17.,.3).b,nzf(q,43.,.7).b); w+=k; } return f/w; }
#ifdef LARGE
// air masses: follow the air backwards for a long while. r poleward travel, gba broad cloud noise carried along. Baked small and read back filtered, so fronts are soft and ragged instead of razor-cut
void main(){ vec3 p=cubeDir(uFace,vUv); const int N=44; const float DT=1./44.; vec3 q=p,qm=p;
  for(int i=0;i<N;i++){ vec3 v=textureLod(uWind,q,0.).xyz; v=textureLod(uWind,normalize(q-v*DT*.5),0.).xyz; q=normalize(q-v*DT); if(i==16)qm=q; }
  float hem=p.y>=0.?1.:-1.; o=vec4(hem*(asin(clamp(p.y,-1.,1.))-asin(clamp(q.y,-1.,1.))),fb(qm*2.2+vec3(9.,1.,4.),5,.5),fb(qm*6.3+vec3(2.,8.,5.),5,.55),fb(qm*5.1+vec3(33.,2.,9.),5,.60)); }
#else
vec4 clouds(vec3 p,float fib,float fib2){ float lat=asin(clamp(p.y,-1.,1.)),al=abs(lat),hem=p.y>=0.?1.:-1.;
  const float DT=1./44.; vec3 qs=p; float prox=textureLod(uWind,p,0.).a;                                // a short way back along the wind: stretches the fine detail
  for(int i=0;i<5;i++){ vec3 v=textureLod(uWind,qs,0.).xyz; v=textureLod(uWind,normalize(qs-v*DT*.5),0.).xyz; qs=normalize(qs-v*DT); }
  float ocean=1.-smoothstep(-.02,.05,textureLod(uH,p,2.).r); float loc=fb(qs*17.+vec3(4.,4.,1.),5,.56),fin=fb(qs*57.+vec3(8.,2.,7.),4,.60);
  vec3 rag=(vec3(nz(qs*5.3).b,nz(qs.zxy*5.3+.3).b,nz(qs.yzx*5.3+.6).b)-.5)*.034+(vec3(nz(qs*17.).b,nz(qs.zxy*17.+.3).b,nz(qs.yzx*17.+.6).b)-.5)*.014; vec4 am4=textureLod(uAir,normalize(p+rag),1.7);
  float rise=am4.r,big=am4.g,mid=am4.b;                                                                 // air that travelled poleward rises and condenses
  float puff=nzf(qs,7.3,0.).r*.55+nzf(qs,23.7,.4).r*.45-.45;
  /* climate of cloudiness */
  float itcz=exp(-sq((lat-.10-.10*fb(p*1.6+3.,3,.5))/.085)); float dryb=exp(-sq((al-.40)/.15)); float storm=smoothstep(.62,.95,al);
  float A=.265+.66*big+.50*mid; A-=.20*dryb; A+=.10*storm;
  float front=smoothstep(.02,.15,rise)*smoothstep(.30,.60,al); front*=1.-.55*smoothstep(.22,.42,rise); float cold=smoothstep(.01,.12,-rise)*smoothstep(.35,.60,al);
  A+=.40*front-.24*cold; A+=.30*prox*smoothstep(.3,.6,al);
  float tex=.75*loc+.55*fin+.42*puff;                                                                  // broken, streaky, billowy detail shared by every cloud type
  float am=smoothstep(.26,1.02,A+tex); am*=clamp(.72+.95*loc+.75*fin+.55*mid+.18*big,.16,1.);
  /* tropics: convective clusters with anvils, from continental complexes down to single towers */
  float cl=am4.a+.30*fb(p*13.+vec3(3.,22.,9.),6,.62); float trop=exp(-sq((lat-.05)/.30)); float conv=smoothstep(-.02,.34,cl+.30*itcz-.16+.10*(trop-1.)); conv*=clamp(itcz+.55*trop,0.,1.);
  float tower=smoothstep(.28,.75,nzf(qs,11.,.1).r*.6+nzf(p,31.,0.).r*.4+.45*(conv-.5)+.5*loc+.3*fin); float tr=conv*smoothstep(.05,.70,tower*.9+.35*conv+.3*loc-.05);
  am=max(am*(1.-.45*itcz),tr);
  /* boundary-layer decks: closed and open cells over the sea */
  float reg=smoothstep(.02,.22,fb(p*2.6+vec3(61.,5.,1.),4,.5))*ocean; vec3 pc=qs+.0026*fb3(p*90.,3,.5); vec2 wo=worley(pc*105.),wo2=worley(pc*235.); float edge=wo.y-wo.x,edge2=wo2.y-wo2.x;
  float closed=smoothstep(.02,.30,edge)*(.55+.45*smoothstep(.0,.35,edge2)); float opn=1.-smoothstep(.05,.30,edge); opn=max(opn*(.35+.9*smoothstep(-.2,.3,fin)),.6*(1.-smoothstep(.02,.3,edge2))*smoothstep(.0,.25,fin+loc));
  float deckM=reg*exp(-sq((al-.42)/.20))*smoothstep(-.15,.20,big*.6+mid*.5+.12+loc*.35); float deck=deckM*(.50+.15*closed)*(.75+.6*(fin+.2));
  float openM=cold*ocean*smoothstep(-.25,.15,loc+.1)*(1.-smoothstep(.95,1.15,al)); float open_=openM*opn*.46*smoothstep(-.16,.24,loc+.7*fin);
  /* fair-weather cumulus: specks over warm land and trade-wind sea, in streets and gaps */
  float cuM=(1.-smoothstep(.65,.95,al))*smoothstep(-.10,.25,fb(qs*7.+vec3(1.,71.,5.),5,.6)+.04); vec2 wc=worley((qs+.0008*fb3(p*170.,2,.5))*320.); float cu=cuM*smoothstep(.34,.10,wc.x)*smoothstep(-.12,.3,fb(p*41.+7.,4,.6)+.06)*.62; cu=max(cu,cuM*.62*smoothstep(.02,.34,fin*.8+loc*.55+puff*.3-.02));
  float low=max(max(deck,open_),cu);
  float amt=max(am,low*(1.-am*.7));
  /* tropical cyclones and deep lows: solid shield, spiral gaps, an eye */
  float st=0.,eyeCut=1.,tcs=0.; for(int i=0;i<36;i++){ if(uVpar[i].w<=0.) continue; vec3 c=uVort[i].xyz; float R=uVort[i].w; float d=acos(clamp(dot(c,p),-1.,1.))/R; if(d>4.) continue; vec3 e1=normalize(cross(c,vec3(.2,.9,.4))),e2=cross(c,e1); float an=atan(dot(p,e2),dot(p,e1))*sign(uVpar[i].x)+2.6*log(d+.12)+1.3*loc; vec2 cs=vec2(cos(an),sin(an)); vec3 sq3=vec3(cs*.23,d*.16+float(i)*.37);
    float sp=nz(sq3).b*.55+nz(vec3(cs*.61,d*.35+float(i)*.21)).b*.45; float side=1.+.34*dot(vec2(dot(p,e1),dot(p,e2))/max(length(vec2(dot(p,e1),dot(p,e2))),1e-5),vec2(.8,.6)); float dd=d*side*(1.+.25*loc);
    float core=exp(-pow(dd/.58,2.6)),mid=exp(-pow(dd/1.10,2.8))*(.42+.58*smoothstep(.36,.60,sp)),band=exp(-sq(dd/1.75))*smoothstep(.46,.68,sp)*.92; // solid central overcast → banded shield → ragged feeder bands
    float s=max(max(core*.93,mid*.88),band*(.78+.9*loc+.7*fin))*(.97+.25*fin+.18*loc);
    st=max(st,clamp(s,0.,1.)); tcs=max(tcs,exp(-sq(dd/1.9))); eyeCut=min(eyeCut,smoothstep(.022,.080,d+.05*loc+.03*fin)); }
  amt=max(amt,st); amt*=mix(.12,1.,eyeCut);
  amt*=.90+.35*fin; amt=clamp(amt,0.,1.);
  /* heights: anvils and fronts tall, decks shallow */
  float H=.16+.10*loc; H=mix(H,.55+.35*loc+.2*puff,smoothstep(.2,.8,am)*(.45+.55*front)); H=mix(H,.80+.5*(tower-.5)*.5+.3*loc,smoothstep(.2,.7,tr)); H=mix(H,.80+.10*loc+.05*fin,smoothstep(.25,.85,st)); H=mix(H,.12,smoothstep(.05,.3,low)*(1.-smoothstep(.1,.4,max(am,st))));
  /* cirrus: smeared along the wind; outflow of storms, jet streams, thin veils ahead of fronts */
  float ciM=clamp(.18+.75*front+.55*itcz*smoothstep(-.1,.3,cl+.1)+.8*mid+.45*big+.35*storm-.55*dryb*.6,0.,1.); float ci=ciM*smoothstep(.485,.62,fib*.62+fib2*.38+.10*(ciM-.4)); ci=clamp(ci*(.75+.8*loc),0.,1.); ci=max(ci,.62*tcs*(1.-exp(-2.5*st)*.4)*smoothstep(.40,.62,fib*.55+fib2*.45));
  float stm=clamp(max(tr*smoothstep(.3,.8,tower)*1.1,max(st,prox*smoothstep(.45,.9,am)*.7)),0.,1.);
  return vec4(amt,clamp(H,.04,1.),ci,stm); }
void main(){ o=vec4(0); vec2 fb2=comb(cubeDir(uFace,vUv)); for(int k=0;k<4;k++) o+=.25*clouds(cubeDir(uFace,vUv+(vec2(k&1,k>>1)-.5)*.55/uSize),fb2.x,fb2.y); }
#endif`;

const DEBUG_FS = `#include <planetSurface>
in vec2 vUv; out vec4 o; uniform int uMode; uniform vec3 uWin; // uWin: centre lon, lat (deg), width (deg); 0 = whole map
void main(){ float lon=(vUv.x-.5)*2.*PI,lat=(vUv.y-.5)*PI; if(uWin.z>0.){ lon=radians(uWin.x+(vUv.x-.5)*uWin.z/cos(radians(uWin.y))); lat=radians(uWin.y+(vUv.y-.5)*uWin.z*.5); } vec3 d=vec3(sin(lon)*cos(lat),sin(lat),cos(lon)*cos(lat)); vec4 a=textureLod(uPlSurf,d,0.),b=textureLod(uPlAux,d,0.),c=textureLod(uPlCloud,d,0.);
  vec3 r; if(uMode==1) r=a.rgb*2.5*(a.a>.5?clamp(1.+(b.r-.5)*1.6+(b.g-.5)*1.6,.2,2.):1.); else if(uMode==2) r=vec3(a.a); else if(uMode==3) r=c.rrr; else if(uMode==4) r=c.ggg; else if(uMode==5) r=c.bbb; else if(uMode==6) r=c.aaa; else if(uMode==7) r=vec3(b.a*b.a*b.a)*8.; else if(uMode==8) r=vec3(.5+(b.r-.5)+(b.g-.5)); else r=vec3(b.b*b.b); o=vec4(r,1.); }`;

let pMul, pMain, pDebug, probe;
const VS_BOX = `uniform vec4 uBox; out vec2 vUv; void main(){ vec2 q=vec2(float(gl_VertexID==1||gl_VertexID==2||gl_VertexID==4),float(gl_VertexID==2||gl_VertexID==4||gl_VertexID==5)); vec2 n=mix(uBox.xy,uBox.zw,q); vUv=n*.5+.5; gl_Position=vec4(n,0.,1.); }`;

function makePrograms(q) {
  const steps = q === 0 ? 8 : q === 2 ? 26 : 14, sh = q === 0 ? 3 : q === 2 ? 9 : 5, defs = { PL_STEPS: steps, PL_SHADOW: sh }; P.defines = defs;
  pMain = Film.program('planet', VS_BOX, `#include <planetSurface>
  #include <frame>
  in vec2 vUv; out vec4 o; uniform float uFade; void main(){ vec3 T; float cover; vec3 c=planetPixel(uPlCam,rayDir(gl_FragCoord.xy/uRes),uFade,T,cover); o=vec4(max(c,vec3(0)),cover); }`, defs);
  // transmittance of the whole limb, one table lookup: what stars and sun lose on their way through the air
  pMul = Film.program('planet-limb', VS_BOX, `${ATMO}
  #include <frame>
  uniform sampler2D uPlTau; in vec2 vUv; out vec4 o; uniform vec3 uPlCam; uniform float uFade,uPlPix;
  void main(){ vec3 rd=rayDir(gl_FragCoord.xy/uRes),cr=cross(uPlCam,rd); float hc=dot(cr,cr)-1.,tc=-dot(uPlCam,rd),ht=PL_TOP*PL_TOP-1.-hc; if(ht<=0.||tc<=0.) discard;
    float r=PL_TOP-1e-5,mu=-sqrt(max(1.-(1.+hc)/(r*r),0.)); vec3 t=exp(-textureLod(uPlTau,plTauUv(r,mu),0.).rgb*uFade); float cov=clamp(hc*.5/(uPlPix*tc),0.,1.); o=vec4(hc<0.?vec3(0):t*cov,1.); }`);
  pDebug = Film.program('planet-debug', null, DEBUG_FS, defs);
}

P.init = () => { gl = Film.gl; const q = Film.quality; fbo = gl.createFramebuffer();
  const size = q === 0 ? 1024 : 2048;
  /* cyclones: a train of extratropical lows in each hemisphere's storm track, a few tropical cyclones */
  const r = Film.rng(77), vort = new Float32Array(144), vpar = new Float32Array(144); let k = 0; const list = [];
  const add = (lon, lat, R, s, inflow, prox, tc) => { const c = [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)]; vort.set([...c, R], k * 4); vpar.set([s * Math.sign(lat), inflow, prox, tc], k * 4); list.push({ c, R, tc }); k++; };
  for (const h of [1, -1]) { const n = h > 0 ? 9 : 11, o = r() * 6; for (let i = 0; i < n; i++) add(o + (i + (r() - .5) * .75) / n * 6.2832, h * (.80 + (r() - .5) * .42 + (h < 0 ? .1 : 0)), .085 + .10 * r() * r() + .02, 4.6 + 3.6 * r(), .05 + .05 * r(), .55 + .45 * r(), 0); }
  for (const [la, lo, R] of [[17, -44, .056], [23, 118, .047], [13, -8, .036], [-17, 134, .052], [-15, -30, .040]]) add(lo * Math.PI / 180, la * Math.PI / 180, R, 10 + 4 * r(), .12, 1, 1);   // over warm ocean
  for (let i = 0; i < 8; i++) { const h = r() < .5 ? 1 : -1; add(r() * 6.2832, h * (.45 + .75 * r()), .03 + .035 * r(), (r() < .3 ? -1 : 1) * (2.2 + 2.2 * r()), .02, .25, 0); }  // eddies
  P.vortices = list;

  const T = P.tex, dummy = { uPlHaze: 1 }; const rb = new Uint8Array(64 * 64 * 64 * 4), rr = Film.rng(9001); for (let i = 0; i < rb.length; i++) rb[i] = rr() * 256;
  const uRnd = P.rnd = Film.texture({ w: 64, h: 64, d: 64, format: 'rgba8', data: rb, filter: 'nearest', wrap: 'repeat' });
  const t0 = performance.now(), tick = P.timing = {}, mark = n => { tick[n] = Math.round(performance.now() - t0); };
  // create everything first: the driver compiles them in parallel
  const pr = { tau: Film.program('pl-tau', null, TAU_FS), ms: Film.program('pl-ms', null, MS_FS), sky: Film.program('pl-sky', null, SKY_FS), city: Film.program('pl-city', null, CITY_FS), stat: Film.program('pl-base', null, STATIC_FS), erode: Film.program('pl-erode', null, ERODE_FS), pack: Film.program('pl-pack', null, `${FACE}\nin vec2 vUv; out vec4 o; uniform int uFace; uniform samplerCube uTex; void main(){ o=textureLod(uTex,cubeDir(uFace,vUv),0.); o.z=log2(1.+max(o.y,0.)*16.); }`), height: Film.program('pl-height', null, HEIGHT_FS), surf: Film.program('pl-surface', null, SURF_FS), aux: Film.program('pl-aux', null, SURF_FS, { AUX: 1 }), wind: Film.program('pl-wind', null, WIND_FS), air: Film.program('pl-air', null, CLOUD_FS, { LARGE: 1 }), clouds: Film.program('pl-clouds', null, CLOUD_FS) };
  makePrograms(q);
  T.tau = Film.texture({ w: 256, h: 64, format: 'rgba16f' }); T.ms = Film.texture({ w: 32, h: 32, format: 'rgba16f' }); T.sky = Film.texture({ w: 256, h: 1, format: 'rgba16f' });
  bake2D(pr.tau, T.tau, dummy); bake2D(pr.ms, T.ms, { ...dummy, uPlTau: T.tau }); bake2D(pr.sky, T.sky, { ...dummy, uPlTau: T.tau, uPlMs: T.ms });
  T.city = Film.texture({ w: 1024, h: 1024, format: 'rg8', filter: 'mip', wrap: 'repeat' }); bake2D(pr.city, T.city, {}); mark('luts'); T.city.mips();
  /* erosion */
  let E = null, eS = 0; const setF = (t, f) => { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(t.target, t.tex); gl.texParameteri(t.target, gl.TEXTURE_MIN_FILTER, f); gl.texParameteri(t.target, gl.TEXTURE_MAG_FILTER, f); };
  for (const [n, iters] of q === 0 ? [[256, 260], [512, 90]] : [[256, 300], [512, 130], [1024, 70]]) { const st = cube(n, 'rgba16f', false), a = cube(n, 'rgba32f', false), b = cube(n, 'rgba32f', false); setF(st, gl.NEAREST); setF(a, gl.NEAREST); setF(b, gl.NEAREST);
    bakeCube(pr.stat, st, { uRnd }); let src = a, dst = b; const fbs = [a, b].map(t => [0, 1, 2, 3, 4, 5].map(f => { const x = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, x); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, t.tex, 0); return x; }));
    Film.state(); gl.viewport(0, 0, n, n);
    for (let k = 0; k < iters; k++) { const first = k === 0; if (first && E) setF(E, gl.LINEAR); pr.erode.use({ uS: first ? E || src : src, uSt: st, uSize: n, uFirst: first ? (E ? 1 : 2) : 0, uDt: n === 256 ? .30 : n === 512 ? .16 : .09 });
      for (let f = 0; f < 6; f++) { gl.bindFramebuffer(gl.FRAMEBUFFER, fbs[dst === a ? 0 : 1][f]); pr.erode.use({ uFace: f }); Film.fsDraw(); } if (k % 8 === 7) gl.flush(); if (first && E) { E.free(); E = null; } const t = src; src = dst; dst = t; }
    fbs.flat().forEach(x => gl.deleteFramebuffer(x)); st.free(); dst.free(); E = src; eS = n; }
  mark('erosion'); const E2 = cube(eS, 'rgba16f'); bakeCube(pr.pack, E2, { uTex: E }); E2.mips(); E.free();
  const H = cube(size, 'rgba16f'); bakeCube(pr.height, H, { uRnd, uE: E2, uES: eS }); mark('height'); H.mips(); E2.free();
  T.surface = cube(size, 'srgba8', true, 8); T.aux = cube(size, 'rgba8', true, 8); T.clouds = cube(size, 'rgba8', true, 8);
  bakeCube(pr.surf, T.surface, { uH: H, uRnd }); mark('surface'); bakeCube(pr.aux, T.aux, { uH: H, uRnd, uNoise3D: Film.tex.noise3D }); mark('aux');
  const W = cube(256, 'rgba16f', false); bakeCube(pr.wind, W, { uRnd, uVort: vort, uVpar: vpar });
  const AIR = cube(512, 'rgba16f'); bakeCube(pr.air, AIR, { uRnd, uWind: W, uH: H, uNoise3D: Film.tex.noise3D }); AIR.mips();
  mark('wind'); bakeCube(pr.clouds, T.clouds, { uRnd, uWind: W, uAir: AIR, uH: H, uVort: vort, uVpar: vpar, uNoise3D: Film.tex.noise3D });
  T.surface.mips(); T.aux.mips(); T.clouds.mips(); H.free(); W.free(); AIR.free(); mark('clouds');

  /* coarse CPU copy for probe() and lightning placement */
  const read = tex => { const lv = Math.log2(tex.w / 64), out = []; gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); for (let f = 0; f < 6; f++) { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, tex.tex, lv); const a = new Uint8Array(64 * 64 * 4); gl.readPixels(0, 0, 64, 64, gl.RGBA, gl.UNSIGNED_BYTE, a); out.push(a); } return out; };
  probe = { s: read(T.surface), a: read(T.aux), c: read(T.clouds) }; gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fbo); mark('gpu done');
  storms = []; const rs = Film.rng(5); for (let i = 0; i < 40000 && storms.length < 260; i++) { const d = Film.randDir(rs), v = P.probe(d, 0); if (v.storm > .42 + .3 * rs()) storms.push(d); }
};
let storms = [];

P.probe = (d, spin = 0) => { const c = Math.cos(spin), s = Math.sin(spin); let x = c * d[0] - s * d[2], y = d[1], z = s * d[0] + c * d[2]; const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z); let f, u, v, m;
  if (ax >= ay && ax >= az) { m = ax; f = x > 0 ? 0 : 1; u = x > 0 ? -z : z; v = -y; } else if (ay >= az) { m = ay; f = y > 0 ? 2 : 3; u = x; v = y > 0 ? z : -z; } else { m = az; f = z > 0 ? 4 : 5; u = z > 0 ? x : -x; v = -y; }
  const i = Math.min(63, Math.floor((u / m * .5 + .5) * 64)), j = Math.min(63, Math.floor((v / m * .5 + .5) * 64)), k = (j * 64 + i) * 4, S = probe.s[f], A = probe.a[f], C = probe.c[f];
  return { h: S[k + 3] / 127.5 - 1, land: S[k + 3] > 128 ? 1 : 0, city: (A[k + 3] / 255) ** 3, cloud: C[k] / 255, top: C[k + 1] / 255, cirrus: C[k + 2] / 255, storm: C[k + 3] / 255 }; };

/* lightning: each storm site has its own irregular schedule; a stroke is 2–4 quick pulses */
function flashes(F, amt) { const out = [], t = F.t, cam = F.planet.cam, cs = Math.cos(F.planet.spin), sn = Math.sin(F.planet.spin);
  if (amt > 0) for (let i = 0; i < storms.length && out.length < 6; i++) { const per = 2.2 + 5 * Film.hash(i, 1), ph = t / per + Film.hash(i, 2) * 50, n = Math.floor(ph), u = (ph - n) * per - Film.hash(n, i + 3) * (per - .7); if (u < 0 || u > .6) continue;
    const d = storms[i], w = [cs * d[0] + sn * d[2], d[1], -sn * d[0] + cs * d[2]]; if (V.dot(w, cam) < .9 || V.dot(w, F.sunDir) > .05) continue;
    let p = 0; const np = 2 + Math.floor(3 * Film.hash(n, i + 4)); for (let j = 0; j < np; j++) { const a = u - j * (.07 + .11 * Film.hash(n * 7 + j, i)); if (a > 0) p += Math.exp(-a / .045) * (.4 + .6 * Film.hash(n * 5 + j, i + 9)); }
    if (p > .02) out.push([d[0], d[1], d[2], p * amt * (.35 + .65 * Film.hash(n, i + 5))]); }
  const a = new Float32Array(24); out.forEach((v, i) => a.set(v, i * 4)); return a; }

P.uniforms = F => { const p = F.planet, T = P.tex, o = p; return { uPlSurf: T.surface, uPlAux: T.aux, uPlCloud: T.clouds, uPlTau: T.tau, uPlMs: T.ms, uPlSky: T.sky, uPlCity: T.city, uPlNoise: Film.tex.noise3D, uRnd: P.rnd,
  uPlSun: F.sunDir, uPlSunE: F.sunCol, uPlSpin: [Math.cos(p.spin), Math.sin(p.spin)], uPlPix: 2 * F.cam.tanHalf[1] / F.H, uPlTime: F.t, uPlCam: p.cam, uPlHaze: o.haze ?? 1,
  uPlCityGain: o.nightGain ?? 1, uPlMoon: o.moon ?? 1, uPlCloudGain: o.cloudGain ?? 1, uPlGlow: o.airglow ?? 1, uPlFlash: flashes(F, o.lightning ?? 1) }; };

// NDC rectangle that contains the atmosphere shell; null = not visible
P.bounds = (F, R = P.TOP) => { const c = F.cam, C = V.neg(F.planet.cam), z = V.dot(C, c.fwd); if (z < -R) return null; const ax = (x, th, j) => { const d2 = x * x + z * z, r2 = R * R; if (z <= R || d2 <= r2) return [-1, 1]; const s = R * Math.sqrt(d2 - r2), k = z * z - r2; return [(x * z - s) / k / th + j, (x * z + s) / k / th + j]; };
  const X = ax(V.dot(C, c.right), c.tanHalf[0], F.jitter[0]), Y = ax(V.dot(C, c.upv), c.tanHalf[1], F.jitter[1]), px = 2 / F.W, py = 2 / F.H; const b = [Math.max(-1, X[0] - px), Math.max(-1, Y[0] - py), Math.min(1, X[1] + px), Math.min(1, Y[1] + py)]; return b[0] >= b[2] || b[1] >= b[3] ? null : b; };
const quad = () => { gl.bindVertexArray(Film.emptyVAO); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.bindVertexArray(null); };
P.drawTransmittance = (F, fade = 1, U = P.uniforms(F)) => { const b = P.bounds(F); if (!b) return; Film.state({ blend: 'add' }); gl.blendFunc(gl.ZERO, gl.SRC_COLOR); pMul.use(F.U, U, { uBox: b, uFade: fade }); quad(); Film.state(); };
P.draw = F => { const U = P.uniforms(F);
  if (F.planet.debug) { Film.state(); pDebug.use(F.U, U, { uMode: F.planet.debug, uWin: F.planet.debugWin || [0, 0, 0] }); Film.fsDraw(); return; }
  const b = P.bounds(F); if (!b) return; P.drawTransmittance(F, 1, U);
  Film.state({ blend: 'premul' }); pMain.use(F.U, U, { uBox: b, uFade: 1 }); quad(); Film.state(); };

/* light the planet throws on the ships: irradiance of the visible, sunlit part of the globe, integrated over the disc */
P.light = F => { const cam = F.planet.cam, d = Math.max(V.len(cam), 1.02), up = V.mul(cam, 1 / d), s = F.sunDir, a = Math.abs(up[1]) < .9 ? [0, 1, 0] : [1, 0, 0], t1 = V.norm(V.cross(up, a)), t2 = V.cross(up, t1);
  const N = 48, cm = 1 / d, ca = Math.sqrt(1 - cm * cm); let dir = [0, 0, 0], col = [0, 0, 0]; const e = F.sunCol, dO = 6.2831853 * (1 - ca) / N;
  for (let i = 0; i < N; i++) { const z = 1 - (1 - ca) * (i + .5) / N, sn = Math.sqrt(1 - z * z), ph = i * 2.39996, w = V.add(V.mul(up, -z), V.add(V.mul(t1, sn * Math.cos(ph)), V.mul(t2, sn * Math.sin(ph))));
    const b = -V.dot(cam, w), h = b * b - d * d + 1; if (h < 0) continue; const x = V.mad(cam, w, b - Math.sqrt(h)), mu = V.dot(x, s), sun = Film.smooth(-.1, .12, mu) * Math.max(mu, .02 * Film.smooth(-.12, .02, mu)), warm = Film.smooth(.35, 0, mu);
    const L = [(.21 * sun * (1 + .25 * warm)) / Math.PI * e[0], (.245 * sun) / Math.PI * e[1], (.31 * sun * (1 - .35 * warm)) / Math.PI * e[2]];
    const g = L[1] + .0008; dir = V.mad(dir, w, g); col = V.mad(col, L, dO); }
  col = V.add(col, V.mul([.026, .032, .046], 1 - ca)); let out = { dir: V.norm(dir), col };
  const D = Film.destruct; if (D && D.light && D.active && D.active(F)) { const l = D.light(F); if (l) { const w0 = col[0] + col[1] + col[2], w1 = l.col[0] + l.col[1] + l.col[2]; if (w0 + w1 > 0) out = { dir: V.norm(V.add(V.mul(out.dir, w0), V.mul(l.dir, w1))), col: V.add(col, l.col) }; } }
  return out; };
})();
