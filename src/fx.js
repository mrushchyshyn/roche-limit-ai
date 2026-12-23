// fx.js — explosions, fire, sparks, debris, bolts, beams, plumes, trails, gas vents, shocks, charges, dust.
// Everything is a pure function of the frame description F: particles are analytic in (seed, age), volumes are ray-marched from noise.
// All positions are made camera-relative in JS (doubles) before they reach the GPU, so nothing shimmers far from the origin.
(function () {
'use strict';
const Film = globalThis.Film, { V, Q, M } = Film, { clamp, mix, smooth, hash } = Film; let gl;
const fx = Film.fx = {}, P = {}, B = {};           // programs, buffers
const TAU = Math.PI * 2;

/* ═════════════════════════ shared GLSL ═════════════════════════ */
Film.glsl.fx = `
#include <frame>
#include <math>
#include <hash>
uniform sampler2D uSceneDepth; uniform sampler3D uNoise3D;
uniform float uPix;            // world size of one full-res pixel per metre of distance
uniform float uSubG;            // start of each ray inside its first step: golden-ratio sequence over the sub-frames, so 8 of them cover the step evenly
#define JIT fract(ign(gl_FragCoord.xy)+uSubG)
uniform vec4 uPlanetSph;       // planet: centre relative to the camera in planet radii, w = 1 if it occludes
uniform float uPR;             // metres per planet radius
// camera-relative world vector → (right, up, forward)
vec3 toView(vec3 r){return vec3(dot(r,uCamRight),dot(r,uCamUp),dot(r,uCamFwd));}
// view vector → clip space that never clips at the far plane (effects may be millions of metres away; depth is tested in the shader)
vec4 projV(vec3 v){return vec4(v.xy/uTanHalf+uJitter*v.z,v.z-.04,v.z);}
// emission colour of a hot body: Wien's law per channel, luminance range compressed; =vec3(1) at 6500 K
vec3 hot(float T){float x=1./clamp(T,500.,60000.)-1./6500.;return exp(-vec3(0.,3600.,10500.)*x)*exp(-14400.*x);}
float sceneZ(vec2 uv){float d=texelFetch(uSceneDepth,ivec2(uv*uRes),0).r;return d>=1.?1e9:linDepth(d);}
// distance along a camera ray to the planet's surface (1e12 = miss)
float planetT(vec3 rd){if(uPlanetSph.w<.5)return 1e12;vec2 h=raySphere(-uPlanetSph.xyz,rd,1.);return h.x>0.&&h.x<h.y?h.x*uPR:1e12;}
float erf_(float x){float a=abs(x),t=1.+a*(.278393+a*(.230389+a*(.000972+a*.078108)));t*=t;t*=t;return sign(x)*(1.-1./t);}
vec4 rnd4(uint s){uint a=uhash(s),b=uhash(a^0x51ed270bU),c=uhash(b+0x9e3779b9U),d=uhash(c^0x2545f491U);return vec4(a,b,c,d)/4294967295.;}
vec3 sph(vec2 r){float z=r.x*2.-1.,a=r.y*6.2831853,s=sqrt(max(1.-z*z,0.));return vec3(cos(a)*s,sin(a)*s,z);}`;
// Sampling the composited volumes from other effects: how much of something at view depth z survives the fireballs in front of it
Film.glsl.fxvol = `
uniform sampler2D uVol,uVolZ; uniform float uHasVol;
float volAtt(float z){if(uHasVol<.5)return 1.;vec2 uv=gl_FragCoord.xy/uRes;float a=textureLod(uVol,uv,0.).a;if(a<.004)return 1.;
 float zm=exp2(textureLod(uVolZ,uv,0.).r/a*20.)-1.;return 1.-a*smoothstep(.93,1.07,z/max(zm,.01));}`;

/* ═════════════════════════ volumes ═════════════════════════ */
// One proxy quad per volume (tangent cone of the bounding sphere, or the full screen when the camera is inside/near).
const VOL_VS = `#include <fx>
uniform vec3 uC; uniform float uB,uFull;
void main(){vec2 k=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.; if(uFull>.5){gl_Position=vec4(k,0.,1.);return;}
 float d=length(uC);vec3 n=uC/d,a=normalize(cross(abs(n.y)<.9?vec3(0,1,0):vec3(1,0,0),n)),b=cross(n,a);float s=uB/d;
 vec3 p=uC*(1.-s*s)+(a*k.x+b*k.y)*uB*sqrt(max(1.-s*s,0.))*1.02;gl_Position=projV(toView(p));}`;
const VOL_HEAD = `#include <fx>
layout(location=0) out vec4 oCol; layout(location=1) out vec4 oZ;
uniform vec3 uC; uniform float uB,uR,uN; uniform vec2 uInvVp; uniform mat3 uRotI; uniform vec3 uOff,uSunL; uniform float uAge,uInside;
// 3-D noise, recentred to about ±0.8, with the mip chosen from the footprint fp (in local units) and frequency f
vec4 nz(vec3 q,float fp,float f){return (textureLod(uNoise3D,q,log2(max(fp*f*128.,1.)))-.5)*2.6;}
// smooth, 16-bit noise for domain warps and large shapes (8-bit steps in a warp would show up as fingerprint ripples in the fine octaves)
uniform sampler3D uWarp3D; vec4 wz(vec3 q){return textureLod(uWarp3D,q,0.);}
void outVol(vec3 C,float Tr,float zs,float zw,float zd){float a=1.-Tr;C=min(C,vec3(6e4));float z=zw>1e-5?zs/zw:zd;oCol=vec4(C,a);oZ=vec4(log2(1.+max(z,0.))/20.*a,0,0,a);}`;

// The turbulent fireball. Local space x: unit = current nominal radius.
//   d = "depth under the ragged surface": a lobed star shape (big lobes, blast jets, fine Rayleigh-Taylor fingers) + billowy noise displacement.
//   Heat sits in a handful of off-centre pockets (secondary blasts), not in the middle; soot absorbs blue more than red, so light that has
//   to fight its way out through the cloud turns from cream over orange to deep red.
const EXPL_FS = VOL_HEAD + `
uniform vec4 uJet[5]; uniform float uJetK; uniform vec4 uHot5[5],uSide;
uniform float uTau,uK,uA,uEro,uTc,uTs,uH0,uH1,uFinger,uFa,uFb,uWarp,uGain,uSootA,uGlow,uDetail; uniform vec3 uShell; uniform vec3 uShCol; uniform vec2 uCoreP; uniform vec3 uCoreCol;
uniform float uSharp; uniform vec3 uExtD,uExtC;
float shapeOf(vec3 n,out vec4 D){D=wz(n*.17+uOff);vec4 E=nz(n*.40+uOff.zxy,.01,.40),G=nz(n*1.25+uOff.yxz,.01,1.25);float s=.78+.46*D.b+.26*E.r+.08*G.a,f=max(G.g*.75+G.r*.55+.3*E.g,0.);s+=uFinger*f*f;
 for(int i=0;i<5;i++)s+=uJet[i].w*exp((dot(n,uJet[i].xyz)-1.)*uJetK);return max(s*(1.+uSide.w*(dot(n,uSide.xyz)*.55-.15)),.2);}
void main(){
 vec2 uv=gl_FragCoord.xy*uInvVp;vec3 rd=rayDir(uv);float cz=dot(rd,uCamFwd);vec2 h=raySphere(-uC,rd,uB);
 float t0=max(h.x,0.),t1=min(h.y,sceneZ(uv)/cz);if(t1<=t0)discard;
 float ds0=uB/uN,ext=uB/uR;vec3 ro=uRotI*(-uC)/uR,d=uRotI*rd;
 float jit=JIT,t=t0+ds0*jit;
 vec3 C=vec3(0),Tr=vec3(1);float zs=0.,zw=0.;
 vec3 sunS=uSunCol*uSootA*vec3(1.,.88,.76),core=hot(uTc)*uGain;const vec3 SIG=vec3(.72,1.,1.42);
 for(int i=0;i<420;i++){
  if(t>=t1||Tr.r<.012)break;
  vec3 x=ro+d*(t/uR);float r=length(x),st=ds0*2.;vec3 n=x/(r+1e-4);float fp=max(t*uPix/uR,ds0/uR*.2);
  vec4 D;float sh=shapeOf(n,D),s=r/sh,lin=(1.-s)*uK;
  if(lin+uA*1.05-uEro>0.){
   vec3 w=wz(x*.33+uOff.yzx+uAge*vec3(.021,-.013,.017)).rgb;
   float f1=uFa+uFb/(r+.35);vec3 q=x*f1+w*uWarp;
   vec4 N1=nz(q+uOff,fp,f1),N2=nz(q*2.7+w*.13+uOff.zxy,fp,f1*2.7);
   float disp=N1.r*.72+N1.g*.40+N2.g*.27+N2.a*.10;
   if(uDetail>.5){vec4 N3=nz(q*8.1+N2.rgb*.06,fp,f1*8.1);disp+=N3.a*.15+N3.g*.10;}
   float dep=lin+disp*uA-uEro;
   if(dep>0.){st=ds0;
    float rho=smoothstep(0.,uSharp,dep)*(.40+.60*smoothstep(-.45,.45,N2.b+.4*N1.g));
    rho*=smoothstep(ext,ext*.9,r)*mix(1.,.55*smoothstep(.04,.85,t/uR),uInside);
    float hp=0.;for(int k=0;k<5;k++){vec3 e=x-uHot5[k].xyz+w*.20+N1.gbr*.17;hp=max(hp,uHot5[k].w*exp(-dot(e,e)*5.5));}
    float heat=smoothstep(uH0,uH1,hp+.42*(1.-s)+.22*dep+.40*N1.b+.30*N2.b-.12*N2.g);
    float T=mix(uTs,uTc,heat*(.25+.75*heat))*(1.+.20*N2.b+.10*N1.b);T*=mix(1.,.72+.22*N1.b,uInside);
    vec3 a=1.-exp(-SIG*rho*uTau*min(ds0,t1-t)/uR);
    // light reaching the soot: the sun through the cloud, the fire behind it leaking out through the thin places, other blasts nearby
    vec3 xs=x+uSunL*.13;float rs=length(xs),fs=uFa+uFb/(rs+.35);vec4 NS=nz(xs*fs+w*uWarp+uOff,fp,fs);
    float d0=lin+(N1.r*.72+N1.g*.40)*uA,d1=(1.-rs/sh)*uK+(NS.r*.72+NS.g*.40)*uA;
    float sun=smoothstep(-.10,.42,d0-d1+.12*N2.a)*exp(-max(d1-uEro,0.)*uTau*.10)*1.9+.05;
    float in_=.35;if(uDetail>.5){vec3 xc=x*(1.-.14/(r+.14));float rc=length(xc),fc=uFa+uFb/(rc+.35);vec4 NC=nz(xc*fc+w*uWarp+uOff,fp,fc);in_=smoothstep(.45,-.25,(NC.r*.72+NC.g*.40-N1.r*.72-N1.g*.40)*uA)*.85+.05;}
    vec3 S=hot(T)*uGain*(1.+1.1*uInside)+sunS*sun+core*vec3(1.,.50,.24)*uGlow*in_*exp(-max(s-.30,0.)*2.4)*(.35+hp)+uExtC*uSootA*.75*(.05+1.3*sq(smoothstep(-.5,1.1,dot(n,uExtD)+.9*N1.g+.5*N2.a)));
    C+=Tr*a*S;zs+=Tr.g*a.g*t*cz;zw+=Tr.g*a.g;Tr*=1.-a;
   }
  }else st=ds0*max(1.,floor(-(lin+uA*1.05-uEro)/uK*sh*.6*uR/ds0+1.)); // empty space: skip ahead, but stay on this pixel's jittered sample lattice (else: contour bands)
  // the shock running ahead: a torn, limb-brightened skin of ionised gas knotted into filaments
  if(uShell.z>0.&&r<ext&&r>uShell.x*.35){st=min(st,ds0*2.);vec4 F=nz(n*.62+uOff.yxz+r*.18,fp,.62),F2=nz(n*1.7+uOff.zyx+r*.75+F.rgb*.09,fp,1.9);float rs=r/max((1.+.42*D.b+.24*D.g+.13*F.g+.05*F2.g)*(1.+uSide.w*(dot(n,uSide.xyz)*.5-.2)),.3),g=(rs-uShell.x)/uShell.y;g=g>0.?exp(-g*g*3.):exp(g*1.15);g*=smoothstep(ext,ext*.80,r);
   if(g>.01){float f1=saturate(1.-abs(F.b+.25*F2.r)*2.2),f2=saturate(1.-abs(F2.b)*2.0),veil=smoothstep(-.35,.65,D.a*1.3+.6*F.r);f1*=f1*f1;f2*=f2*f2;
    float e=g*(.02+veil*veil*(.10+2.2*f1*(.35+f2)+.8*f2*f2)+.25*f1*f2);vec3 k=mix(uShCol,vec3(1.,.62,.36)*.8,saturate((uShell.x-rs)/uShell.y*.30)*.75);
    C+=Tr*k*uShell.z*e*(st/uR)*mix(1.,smoothstep(.0,.4,t/uR),uInside);}}
  if(uCoreP.y>0.){float g=exp(-r*r/(uCoreP.x*uCoreP.x));C+=Tr*uCoreCol*uCoreP.y*g*(st/uR);}
  t+=st;
 }
 outVol(C,dot(Tr,vec3(.3,.5,.2)),zs,zw,dot(uC,uCamFwd));
}`;

// Plasma burst: optically thin, blue-white, filamentary shell with a hot heart; gone almost at once.
const PLASMA_FS = VOL_HEAD + `
uniform vec4 uJet[5]; uniform float uJetK,uFinger,uFa,uFb,uWarp,uTau,uGain,uDetail; uniform vec3 uShell,uShCol,uCoreCol; uniform vec2 uCoreP; uniform vec3 uEmb;
void main(){
 vec2 uv=gl_FragCoord.xy*uInvVp;vec3 rd=rayDir(uv);float cz=dot(rd,uCamFwd);vec2 h=raySphere(-uC,rd,uB);
 float t0=max(h.x,0.),t1=min(h.y,sceneZ(uv)/cz);if(t1<=t0)discard;
 float ds0=2.*uB/uN;vec3 ro=uRotI*(-uC)/uR,d=uRotI*rd;float t=t0+ds0*JIT;
 vec3 C=vec3(0);float Tr=1.,zs=0.,zw=0.,st=ds0/uR;
 for(int i=0;i<256;i++){
  if(t>=t1)break;
  vec3 x=ro+d*(t/uR);float r=length(x);vec3 n=x/(r+1e-4);float fp=max(t*uPix/uR,ds0/uR*.12);
  vec4 D=wz(n*.19+uOff);vec4 E=nz(n*.95+uOff.zxy,fp,.95);float f=max(E.g*.8+E.r*.6,0.),sh=.80+.62*D.b+.12*E.a+uFinger*f*f*1.2;
  for(int k=0;k<5;k++)sh+=uJet[k].w*exp((dot(n,uJet[k].xyz)-1.)*uJetK);
  float s=r/max(sh,.25);
  if(s<1.45){
   // a torn bubble of ionised gas: warped ridges (sheets seen edge-on) piled up in a ragged skin, big rents in it, thin veils inside
   vec3 w=wz(x*.31+uOff.yzx).rgb;float f1=uFa*1.25+uFb/(r+.35);vec3 q=x*f1+w*uWarp*1.35-n*s*.16;vec4 N1=nz(q+uOff,fp,f1);vec3 q2=q*2.7+uOff.zxy+N1.gbr*.20;vec4 N2=nz(q2,fp,f1*2.7);
   float n3=uDetail>.5?nz(q2*2.6+N2.brg*.10,fp,f1*7.).b:0.;
   float r1=saturate(1.-abs(N1.b+.25*n3)*2.3),r2=saturate(1.-abs(N2.b+.35*n3)*2.1);r1*=r1*r1;r2*=r2*r2;
   float rent=smoothstep(-.35,.45,D.a+.55*N1.r+.25*N2.g),rs=s*(1.+.13*N1.g+.06*N2.g),g=(rs-uShell.x*.90)/(rs<uShell.x*.90?uShell.y*2.6+.10:uShell.y*1.3);g=exp(-g*g);
   float in_=smoothstep(1.05,.0,s),young=smoothstep(4.,60.,uShell.z);
   float e=g*rent*(.05+1.7*r1*(.25+1.5*r2)+.55*r2*saturate(N1.r+.45))+in_*(.05+.55*r1*r2+.16*r2*rent)+young*in_*in_*.8;e*=mix(1.,smoothstep(.02,.5,t/uR),uInside);
   vec3 col=mix(uShCol*uShCol*vec3(1.+.9*(1.-young)*r2,.82+.25*rent,1.),vec3(.82,.91,1.),saturate(young*.55+e*.30));
   C+=Tr*col*uShell.z*e*1.25*st;C+=Tr*uEmb*r1*r2*in_*st;
   float a=1.-exp(-e*uTau*st);zs+=Tr*a*t*cz;zw+=Tr*a;Tr*=1.-a;
  }
  C+=Tr*uCoreCol*uCoreP.y*exp(-r*r/(uCoreP.x*uCoreP.x))*st;
  t+=ds0;
 }
 outVol(C,Tr,zs,zw,dot(uC,uCamFwd));
}`;

// final composite of the (possibly half-res) volume buffer with a depth-aware upsample
const UPS_FS = `#include <fx>
in vec2 vUv; out vec4 o; uniform sampler2D uVol; uniform float uScale,uSoft;
void main(){if(uScale<1.5){o=texelFetch(uVol,ivec2(gl_FragCoord.xy),0);return;}
 vec2 p=gl_FragCoord.xy/uScale-.5;ivec2 b=ivec2(floor(p)),m=textureSize(uVol,0)-1;vec2 f=p-vec2(b);float z=min(sceneZ(gl_FragCoord.xy/uRes),1e6);vec4 s=vec4(0);float ws=0.;
 if(uSoft>.01){ // camera close to or inside a cloud: everything in it is smooth, so a wider (cubic B-spline) kernel melts the last of the dither pattern away
  vec2 f2=f*f,f3=f2*f,g=1.-f;vec4 X=vec4(g.x*g.x*g.x,3.*f3.x-6.*f2.x+4.,-3.*f3.x+3.*f2.x+3.*f.x+1.,f3.x)/6.,Y=vec4(g.y*g.y*g.y,3.*f3.y-6.*f2.y+4.,-3.*f3.y+3.*f2.y+3.*f.y+1.,f3.y)/6.;X=mix(vec4(0,g.x,f.x,0),X,uSoft);Y=mix(vec4(0,g.y,f.y,0),Y,uSoft);
  for(int j=0;j<4;j++)for(int i=0;i<4;i++){ivec2 c=clamp(b+ivec2(i-1,j-1),ivec2(0),m);float zz=min(sceneZ((vec2(c)+.5)*uScale/uRes),1e6),w=(X[i]*Y[j]+1e-4)/(1.+60.*abs(zz-z)/max(z,1.));s+=texelFetch(uVol,c,0)*w;ws+=w;}
  o=s/ws;return;}
 for(int i=0;i<4;i++){ivec2 k=ivec2(i&1,i>>1),c=clamp(b+k,ivec2(0),m);float w=(k.x==1?f.x:1.-f.x)*(k.y==1?f.y:1.-f.y);
  float zz=min(sceneZ((vec2(c)+.5)*uScale/uRes),1e6);w=(w+1e-3)/(1.+60.*abs(zz-z)/max(z,1.));s+=texelFetch(uVol,c,0)*w;ws+=w;}
 o=s/ws;}`;

/* ═════════════════════════ explosion behaviour over life (u = age/life) ═════════════════════════ */
const K = Film.keys, KEYS = [
  { // 0: fuel / ordnance fireball
    R: u => 1 - Math.exp(-Math.pow(u / .085, .72)) + .30 * u, Tc: K([[0, 11000], [.015, 8000], [.035, 5600], [.07, 4500], [.13, 3950], [.22, 3600], [.35, 3150], [.55, 2650], [.8, 1950], [1, 1400]]), Ts: K([[0, 6000], [.012, 3400], [.035, 2250], [.08, 1750], [.2, 1420], [.45, 1150], [1, 900]]),
    tau: K([[0, 46], [.06, 30], [.15, 22], [.3, 15], [.5, 8.5], [.7, 3.8], [.9, .9], [1, 0]]), k: K([[0, 2.2], [.1, 1.7], [.3, 1.2], [.6, .85], [1, .6]]), a: K([[0, .5], [.08, .8], [.25, 1.0], [.6, 1.15], [1, 1.25]]), ero: K([[0, 0], [.1, .10], [.3, .34], [.6, .68], [1, 1.0]]),
    h0: K([[0, -.2], [.03, 0], [.1, .16], [.2, .24], [.35, .30], [.6, .36], [1, .45]]), h1: K([[0, .2], [.03, .75], [.1, 1.05], [.2, 1.18], [.35, 1.25], [1, 1.35]]), fa: K([[0, .46], [.2, .40], [.6, .33], [1, .28]]), fb: K([[0, .16], [.2, .17], [.6, .17], [1, .18]]), finger: K([[0, .2], [.12, .55], [.5, .8], [1, .9]]),
    gain: 62, soot: .016, glow: K([[0, .02], [.1, .035], [.3, .05], [.6, .05], [1, 0]]), shell: K([[0, 0], [.02, .9], [.08, .34], [.2, .09], [.4, 0]]), shR: K([[0, .9], [.1, 1.14], [.5, 1.5]]), shW: K([[0, .22], [.2, .16], [1, .14]]), shCol: [.55, .66, .9], core: K([[0, 900], [.015, 260], [.05, 0]]), sharp: .42, jet: .46, jetK: 15, light: K([[0, 420], [.015, 260], [.05, 110], [.12, 50], [.25, 16], [.45, 4], [.75, .5], [1, 0]]) },
  { // 1: plasma / ion burst
    R: u => 1.02 * (1 - Math.exp(-Math.pow(u / .13, .8))) + .22 * u, Tc: K([[0, 20000], [1, 9000]]), tau: K([[0, 3], [.3, .8], [1, 0]]), fa: K([[0, .55], [.4, .38], [1, .3]]), fb: K([[0, .15], [1, .3]]), finger: K([[0, .15], [.4, .4], [1, .6]]),
    shell: K([[0, 260], [.04, 70], [.1, 21], [.2, 8.5], [.35, 4], [.6, 1.5], [.85, .3], [1, 0]]), shCol: [.42, .66, 1], shR: K([[0, .5], [.08, .8], [.3, .93], [1, 1]]), shW: K([[0, .3], [.1, .13], [.3, .085], [1, .07]]), core: K([[0, 1500], [.04, 220], [.1, 26], [.18, 3], [.26, 0]]), emb: K([[0, 0], [.2, .5], [.5, .3], [1, 0]]), jet: .38, jetK: 11, light: K([[0, 700], [.05, 330], [.15, 90], [.35, 14], [.7, 1], [1, 0]]) },
  { // 2: reactor / capital ship: flash → white-hot heart in a torn cloud → ragged shock skin and long-lived cooling filaments
    R: u => .84 * (1 - Math.exp(-Math.pow(u / .12, .78))) + .42 * u, Tc: K([[0, 30000], [.03, 13000], [.055, 7000], [.09, 5200], [.15, 4450], [.25, 3850], [.38, 3250], [.55, 2750], [.75, 2150], [1, 1500]]), Ts: K([[0, 16000], [.02, 6000], [.045, 3000], [.09, 2050], [.2, 1600], [.5, 1250], [1, 950]]),
    tau: K([[0, 36], [.08, 26], [.2, 19], [.4, 13], [.65, 8], [.85, 3.6], [1, 0]]), k: K([[0, 2.0], [.1, 1.4], [.3, 1.0], [.6, .75], [1, .55]]), a: K([[0, .6], [.08, .95], [.25, 1.1], [.6, 1.2], [1, 1.3]]), ero: K([[0, 0], [.08, .10], [.25, .34], [.45, .56], [.7, .80], [1, 1.1]]),
    h0: K([[0, -.2], [.04, .0], [.10, .14], [.2, .22], [.5, .30], [1, .4]]), h1: K([[0, .2], [.04, .75], [.10, 1.05], [.2, 1.18], [.5, 1.25], [1, 1.35]]), fa: K([[0, .55], [.2, .50], [.6, .46], [1, .42]]), fb: K([[0, .16], [.2, .22], [.6, .26], [1, .28]]), finger: K([[0, .4], [.15, .95], [.5, 1.3], [1, 1.4]]),
    gain: 62, soot: .02, glow: K([[0, .02], [.1, .04], [.3, .05], [.6, .05], [1, .01]]), shell: K([[0, 0], [.015, 10], [.05, 4.6], [.10, 2.4], [.18, 1.25], [.3, .5], [.5, .12], [.7, 0]]), shR: K([[0, .8], [.05, 1.0], [.2, 1.28], [.6, 1.5]]), shW: K([[0, .3], [.08, .12], [.3, .085], [1, .08]]), shCol: [.66, .80, 1], core: K([[0, 5200], [.02, 2000], [.05, 500], [.09, 110], [.15, 16], [.22, 0]]), sharp: .36, jet: .62, jetK: 17,
    light: K([[0, 3200], [.02, 1500], [.06, 520], [.14, 170], [.3, 45], [.5, 12], [.8, 2], [1, 0]]) }];
const hotJS = T => { const x = 1 / clamp(T, 500, 60000) - 1 / 6500, g = Math.exp(-14400 * x); return [g, g * Math.exp(-3600 * x), g * Math.exp(-10500 * x)]; };
const rel = (F, p) => V.sub(p, F.cam.pos);
// Per-seed constants (orientation, noise offset, jets) are cheap; no caching needed.
const seedRot = s => Q.norm([hash(s, 1) - .5, hash(s, 2) - .5, hash(s, 3) - .5, hash(s, 4) - .5]);
const rotI = (q, s = [1, 1, 1]) => { const c = Q.conj(q), a = V.mulv(Q.rot(c, [1, 0, 0]), s), b = V.mulv(Q.rot(c, [0, 1, 0]), s), d = V.mulv(Q.rot(c, [0, 0, 1]), s); return new Float32Array([...a, ...b, ...d]); };   // world → local, optional per-axis squash
const seedInt = s => Math.floor(((s || 0) * 7919.13) % 1e6);
function exState(e) {
  const life = e.life || 4, u = e.age / life; if (!(e.age >= 0) || u >= 1) return null;
  const k = KEYS[e.kind | 0] || KEYS[0], R = Math.max(e.radius * k.R(u), e.radius * .03); return { e, k, u, R, c: e.vel ? V.mad(e.pos, e.vel, e.age) : e.pos };
}

/* gather explosions, fires and charges into one back-to-front list of volumes */
function gatherVolumes(F) {
  const L = [], pix = 2 * F.cam.tanHalf[1] / F.H, push = (c, B, set) => { const r = rel(F, c), d = V.len(r), z = V.dot(r, F.cam.fwd); if (z < -B) return; if (B / Math.max(d, 1) / pix < .35) return; L.push({ r, d, B, set, px: B / Math.max(d, B * .3) / pix }); };
  for (const e of F.explosions) { const s = exState(e); if (s) push(s.c, s.R * (s.k === KEYS[2] ? 2.0 : 1.75), (v, N) => setExplosion(F, s, v, N)); }
  for (const f of F.fires) { const S = clamp(f.strength ?? 1); if (S <= .01) continue; const d = V.norm(f.dir), len = f.size * 2.1 * (.55 + .45 * S); push(V.mad(f.pos, d, len * .5), len * .82, (v, N) => setFire(F, f, d, len, S, v, N)); }
  for (const c of F.charges) if (c.power > .002) push(c.pos, c.radius * 1.4, (v, N) => setCharge(F, c, v, N));
  // clamp away sub-pixel volumes to at least ~1.2 px, dimming handled by coverage
  return L.sort((a, b) => b.d - a.d).slice(-26);
}
function steps(F, px) { const q = F.q; return q >= 2 ? clamp(30 + px * .5, 30, 210) : q >= 1 ? clamp(18 + px * .28, 18, 126) : clamp(10 + px * .1, 10, 44); }
// Surface normal of the hull an explosion sits on: given as e.dir, else taken from the spark / debris fan the same event throws out.
const samePos = (a, b) => a === b || (Math.abs(a[0] - b[0]) < .01 && Math.abs(a[1] - b[1]) < .01 && Math.abs(a[2] - b[2]) < .01);
function hullDir(F, e) { if (e.dir) return e.dir; for (const L of [F.debris, F.sparks]) for (const o of L) if (o.dir && (o.cone ?? 9) < 2 && samePos(o.pos, e.pos)) return o.dir; return null; }
// Light arriving at a cloud from everything else that burns: one direction, one colour
function extLight(F, c, self) { let D = [0, 0, 0], L = [0, 0, 0]; for (const l of F.lights) { if (l.src === self) continue; const d = V.sub(l.pos, c), r2 = V.dot(d, d) + (l.radius || 1) ** 2 + 1, k = l.col.map(x => x / r2), y = (k[0] + k[1] + k[2]) / 3; L = V.add(L, k); D = V.mad(D, d, y / Math.sqrt(r2)); } const m = Math.max(...L); return { dir: V.norm(D), col: V.mul(L, m > 120 ? 120 / m : 1) }; }
function setExplosion(F, s, v, N) {
  const { e, k, u, R } = s, sd = seedInt(e.seed), h = i => hash(sd, i), q = seedRot(sd), toL = d => Q.rot(Q.conj(q), d), jets = new Float32Array(20), pockets = new Float32Array(20), dir = hullDir(F, e), dl = dir ? V.norm(toL(V.norm(dir))) : [0, 1, 0];
  for (let i = 0; i < 5; i++) { let d = V.norm([h(20 + i) - .5, h(30 + i) - .5, h(40 + i) - .5]); if (dir && V.dot(d, dl) < .1) d = V.norm(V.mad(d, dl, .25 - 1.7 * V.dot(d, dl)));
    jets.set([...d, k.jet * Math.pow(h(50 + i), 1.6) * smooth(0, .12, u)], i * 4);
    const g = V.mad(V.mul([h(60 + i) - .5, h(65 + i) - .5, h(70 + i) - .5], .7), d, i ? .22 + .5 * h(75 + i) : .1); pockets.set([...g, i ? .30 + .62 * h(80 + i) : .95], i * 4); }
  const sq = [mix(.86, 1.5, h(15) * h(15)), mix(.88, 1.25, h(16)), 1], scale = mix(.78, 1.3, h(17)), X = extLight(F, s.c, e);   // every seed gets its own proportions and billow size
  const uni = { uR: R, uRotI: rotI(q, sq), uOff: [h(5), h(6), h(7)], uSunL: toL(F.sunDir), uAge: e.age, uJet: jets, uHot5: pockets, uJetK: k.jetK, uSide: [...dl, dir ? .85 : 0], uExtD: toL(X.dir), uExtC: X.col, uFinger: k.finger(u) * (.75 + .5 * h(8)), uFa: k.fa(u) * scale, uFb: k.fb(u) * mix(scale, 1, .5), uWarp: .16 + .10 * h(9), uDetail: v.px > 60 && (v.in < .6 || F.q >= 2) ? 1 : 0,
    uShell: [k.shR(u), k.shW(u), k.shell(u) * (.8 + .4 * h(10)) * (e.kind === 1 ? 1 : mix(.3, 1, smooth(12, 70, v.px)))], uShCol: k.shCol, uCoreP: [.16 + .25 * u, k.core(u)], uCoreCol: hotJS(k.Tc(u)).map(x => Math.min(x, 6) / 3), uTau: k.tau(u) };
  if (e.kind === 1) return P.plasma.use(F.U, v.U, uni, { uEmb: V.mul([.75, .30, .62], k.emb(u)) });
  P.expl.use(F.U, v.U, uni, { uK: k.k(u), uA: k.a(u), uEro: k.ero(u), uTc: k.Tc(u) * (.94 + .12 * h(11)), uTs: k.Ts(u), uH0: k.h0(u), uH1: k.h1(u), uGain: k.gain, uSootA: k.soot, uGlow: k.glow(u), uSharp: k.sharp });
}

/* ═════════════════════════ fires / venting breaches ═════════════════════════ */
// Local frame: +z = jet axis, unit = jet length. Coordinates stretch with distance (log mapping), so eddies are born small at the breach,
// grow and accelerate as the gas expands into vacuum. No buoyancy, no curl-over.
const FIRE_FS = VOL_HEAD + `
uniform float uS,uFlow,uW0,uTau,uGain,uDetail,uVap; uniform vec3 uBend;
void main(){
 vec2 uv=gl_FragCoord.xy*uInvVp;vec3 rd=rayDir(uv);float cz=dot(rd,uCamFwd);vec2 h=raySphere(-uC,rd,uB);
 float t0=max(h.x,0.),t1=min(h.y,sceneZ(uv)/cz);if(t1<=t0)discard;
 vec3 ro=uRotI*(-uC)/uR+vec3(0,0,.5),d=uRotI*rd;
 // tighten to the slab z∈[-.06,1.02]
 float ia=(-.06-ro.z)/d.z*uR,ib=(1.02-ro.z)/d.z*uR;t0=max(t0,min(ia,ib));t1=min(t1,max(ia,ib));if(t1<=t0)discard;
 float ds=max((t1-t0)/uN,uB*.35/uN),t=t0+ds*JIT;vec3 C=vec3(0),Tr=vec3(1);float zs=0.,zw=0.,st=ds/uR;const vec3 SIG=vec3(.70,1.,1.45);
 for(int i=0;i<256;i++){
  if(t>=t1||Tr.r<.015)break;
  vec3 x=ro+d*(t/uR);float z=max(x.z,0.);x.xy-=uBend.xy*z*z;
  float zeta=log2(1.+z/.16);vec4 A=wz(vec3(uOff.xy,uOff.z+zeta*.16-uFlow*.55));x.xy-=A.rg*z*.42;          // the jet whips about as the pressure behind it surges
  float w=uW0*(1.+.5*A.b)+.40*pow(z,.85),r=length(x.xy)/w;
  if(r<2.1&&x.z>-.06){
   float fp=max(t*uPix/uR,st*.12)/w*.3;
   vec3 q=vec3(x.xy/w*(.24+.10*z),zeta*.17-uFlow)+uOff;
   vec4 W=wz(q*.55+uOff.zxy);vec4 N1=nz(q+W.rgb*vec3(.20,.20,.10),fp,1.),N2=nz(q*2.7+W.gbr*.16,fp,2.7);
   float disp=N1.r*.70+N1.g*.42+N2.g*.32+N2.a*.12;
   if(uDetail>.5)disp+=nz(q*7.1+N2.rgb*.05,fp,7.1).a*.22;
   float dep=(1.-r)*1.05+disp*(.80+.85*z)-.16-.95*z;
   float dil=pow(uW0/w,1.15);
   if(dep>0.){
    float rho=smoothstep(0.,.45,dep)*dil*smoothstep(1.,.55,z)*smoothstep(-.06,.0,x.z)*(.45+.55*smoothstep(-.4,.4,N2.b));
    float hh=saturate(dep*.85+.42*N1.b+.34*N2.b+.05)*exp(-z*1.55);float T=mix(1150.,4300.,hh*(.35+.65*hh))*(1.+.12*N2.b);
    vec3 a=1.-exp(-SIG*rho*uTau*st);C+=Tr*a*(hot(T)*uGain+uSunCol*vec3(.012,.0105,.009)*(.4+smoothstep(-.3,.5,N1.g))+vec3(1.,.38,.12)*uGain*.012*exp(-z*3.));zs+=Tr.g*a.g*t*cz;zw+=Tr.g*a.g;Tr*=1.-a;
   }
   // thin shell of ionised / condensing gas around the flame
   float v=exp(-sq(max(r-.55,0.)/.62))*dil*(.35+max(0.,N1.g+.5*N2.g)*1.4)*exp(-z*1.6)*smoothstep(1.,.5,z)*smoothstep(-.06,.0,x.z);
   C+=Tr*v*st*uVap*(vec3(1.,.42,.16)*uGain*.018*exp(-z*3.)+uSunCol*.012);
  }
  t+=ds;
 }
 outVol(C,dot(Tr,vec3(.3,.5,.2)),zs,zw,dot(uC,uCamFwd));
}`;
function setFire(F, f, d, len, S, v, N) {
  const sd = seedInt(f.seed), h = i => hash(sd, i), t = f.t ?? F.t, q = Q.mul(Q.look(d, Math.abs(d[1]) > .95 ? [1, 0, 0] : [0, 1, 0]), Q.axis([0, 0, 1], h(1) * 6.28)), fl = 1 + .28 * Film.noise1(t * 7.3, sd) + .16 * Film.noise1(t * 19, sd + 3), rate = 1.15 * clamp(Math.sqrt(30 / len), .35, 2.2);
  const bend = f.vel ? V.mul(Q.rot(Q.conj(q), f.vel), .25 / len) : [0, 0, 0];
  P.fire.use(F.U, v.U, { uR: len, uRotI: rotI(q), uOff: [h(5), h(6), h(7)], uS: S, uFlow: t * rate, uW0: .13 + .05 * h(8), uTau: 34 * S, uGain: 60 * (.35 + .65 * S) * fl, uDetail: v.px > 70 ? 1 : 0, uVap: 1.6, uBend: bend });
}

/* ═════════════════════════ energy gathering at an emitter ═════════════════════════ */
const CHARGE_FS = VOL_HEAD + `
uniform float uP,uT,uRc,uGain,uDetail; uniform vec3 uCol;
void main(){
 vec2 uv=gl_FragCoord.xy*uInvVp;vec3 rd=rayDir(uv);float cz=dot(rd,uCamFwd);vec2 h=raySphere(-uC,rd,uB);
 float t0=max(h.x,0.),t1=min(h.y,sceneZ(uv)/cz);if(t1<=t0)discard;
 float ds0=2.*uB/uN;vec3 ro=uRotI*(-uC)/uR,d=uRotI*rd;float t=t0+ds0*JIT;
 vec3 C=vec3(0);float Tr=1.,zs=0.,zw=0.;
 // the core itself is integrated analytically (it is much smaller than a step): gaussian ball + tight corona
 float tc=max(dot(uC,rd),0.),b2=dot(uC-rd*tc,uC-rd*tc)/(uR*uR);float occ=step(tc,t1);
 for(int i=0;i<256;i++){
  if(t>=t1||Tr<.015)break;
  vec3 x=ro+d*(t/uR);float r=length(x),st=min(ds0,t1-t+.001)/uR,near=smoothstep(uRc*.6,uRc*4.,r);
  float fp=max(t*uPix/uR,ds0/uR*.12);
  // spiral inflow: the noise domain winds up towards the centre and drains into it
  float rr=length(x.xy)+1e-4,ph=2.6*log(rr+.05)-uT*(.55+.5*uP);vec2 c=rot2(ph)*x.xy;
  vec3 q=vec3(c*(.42+.14/(rr+.12)),x.z*.8+uT*.07)+uOff;vec4 N1=nz(q,fp,.9),N2=nz(q*2.9+N1.rgb*.1,fp,2.6);
  float fil=saturate(1.-abs(N1.b)*2.4);fil*=fil*fil;float f2=saturate(1.-abs(N2.b)*2.2);f2*=f2*f2;
  float disc=exp(-sq(x.z/(.045+.17*rr+.12*N1.g)))*smoothstep(1.32,.75,r);
  float e=disc*(.02+fil*(.25+1.5*f2)+.25*f2*saturate(N1.r+.1))*pow(uRc/(rr+uRc*.8),1.15);
  // radial surges falling onto the core from everywhere
  vec3 n=x/(r+1e-4);vec4 R1=nz(n*.75+uOff.yzx+vec3(0,0,log2(r+.02)*.16+uT*.55),fp+.004,.8);float ray=saturate(1.-abs(R1.g)*2.6);
  e+=ray*ray*ray*ray*exp(-r*2.6/(.35+uP))*.35*pow(uRc/(r+uRc),1.2);
  vec3 col=mix(uCol*uCol,vec3(1),saturate(e*1.4*uRc/(r+uRc)+.6*exp(-sq(r/(uRc*2.2)))));
  float a=1.-exp(-e*3.*st);C+=Tr*col*e*st*uGain;zs+=Tr*a*t*cz;zw+=Tr*a;Tr*=1.-a;t+=ds0;
 }
 vec3 bp=normalize(uRotI*(rd*tc-uC)+1e-5);vec4 K1=nz(bp*.55+uOff+vec3(0,0,uT*.35),.01,1.),K2=nz(bp*1.9+uOff.zxy-uT*.5,.01,2.);float rb=sqrt(b2)/uRc,g=exp(-b2/(uRc*uRc*.30)),cor=1./(1.+pow(b2/(uRc*uRc*1.1),1.35))*(1.+smoothstep(.6,2.5,rb)*(1.1*K1.g+.9*K2.b));vec3 cc=mix(uCol,vec3(1),.86);
 C+=occ*(cc*g*uGain*55.+mix(uCol*uCol,vec3(1),.12+.5*exp(-rb*rb*.25))*max(cor,0.)*uGain*.62*smoothstep(1.3,.2,sqrt(b2)));
 zs+=occ*g*tc*cz;zw+=occ*g;outVol(C,1.-saturate((1.-Tr)*.6),zs,zw,dot(uC,uCamFwd));
}`;
const hue = c => { const m = Math.max(c[0], c[1], c[2], 1e-4); return [c[0] / m, c[1] / m, c[2] / m]; };
const chargeRc = c => .016 + .060 * Math.pow(clamp(c.power), 1.3);
function setCharge(F, c, v, N) {
  const sd = seedInt(c.seed || 3), t = c.t ?? F.t, p = clamp(c.power), fl = 1 + .10 * Film.noise1(t * 11, sd) + .06 * Film.noise1(t * 31, sd + 1);
  P.charge.use(F.U, v.U, { uR: c.radius, uRotI: rotI(Q.look(c.dir || [0, 0, 1], Math.abs((c.dir || [0, 0, 1])[1]) > .95 ? [1, 0, 0] : [0, 1, 0])), uOff: [hash(sd, 1), hash(sd, 2), hash(sd, 3)], uP: p, uT: t, uRc: chargeRc(c) * fl, uGain: (9 + 38 * p * p) * fl, uCol: hue(c.col || [.5, .75, 1]) });
}
// lightning between the emitter rim and the core + converging streaks are drawn by the tube and streak passes (see below)

/* ═════════════════════════ tubes: bolts, arcs ═════════════════════════ */
// Exact line integral of a gaussian tube of finite length along each view ray → correct from the side, at a slant and end-on, segments join seamlessly.
Film.glsl.fxseg = `
// screen-aligned quad around the segment a→b (view space) with radii ra, rb (metres); k.x ∈ ±1 side, k.y ∈ 0|1 end. minPx: extra pixels
vec4 segQuad(vec3 a,vec3 b,float ra,float rb,vec2 k){
 const float n=.06; if(a.z<n&&b.z<n)return vec4(2,2,2,1); if(a.z<n)a=mix(a,b,(n-a.z)/(b.z-a.z)); else if(b.z<n)b=mix(b,a,(n-b.z)/(a.z-b.z));
 vec2 s=uRes*.5/uTanHalf,pa=a.xy/a.z*s,pb=b.xy/b.z*s;float qa=min(ra/a.z*s.y,3e5)+1.5,qb=min(rb/b.z*s.y,3e5)+1.5;
 vec2 D=pb-pa;float l=length(D);vec2 u=l>1e-3?D/l:vec2(1,0);
 if(l<abs(qa-qb)){if(qa>qb){pb=pa;qb=qa;}else{pa=pb;qa=qb;}}
 // the outline of a cone in perspective: the common tangents of its two end discs
 float g=l>1e-3?clamp((qb-qa)/l,-.97,.97):0.,ic=1.06/sqrt(1.-g*g);
 vec2 p=k.y<.5?pa-u*qa:pb+u*qb;p+=vec2(-u.y,u.x)*k.x*ic*max(k.y<.5?qa*(1.-g):qb*(1.+g),1.5);return vec4(p/(uRes*.5)+uJitter,0,1);}
vec2 corner(){return vec2(float(gl_VertexID&1)*2.-1.,float(gl_VertexID>>1));}
// the tail of a streak is seen by the camera as it was uShut seconds ago → streaks include camera motion
uniform vec3 uTailO,uTailR,uTailU,uTailF; vec3 toTail(vec3 r){r-=uTailO;return vec3(dot(r,uTailR),dot(r,uTailU),dot(r,uTailF));}`;
const TUBE_VS = `#include <fx>
#include <fxseg>
layout(location=0) in vec4 iA; layout(location=1) in vec4 iB; layout(location=2) in vec4 iC; layout(location=3) in vec4 iM;
flat out vec4 vA,vB,vC,vM;
void main(){vA=iA;vB=iB;vC=iC;vM=iM;vec3 a=toView(iA.xyz),b=toView(iB.xyz);float m=1.1*uPix;
 gl_Position=segQuad(a,b,max(iA.w,m*max(a.z,.06))*iM.x,max(iA.w,m*max(b.z,.06))*iM.x,corner());}`;
const TUBE_FS = `#include <fx>
#include <fxvol>
flat in vec4 vA,vB,vC,vM; out vec4 o;  // vA.w core radius; vB.w taper; vC.a whiteness of the core; vM: extent, sheath width×, sheath gain, seed
// integral of exp(-ρ²/w²) along the ray, normalised to 1 for a long tube seen side-on
float tube(float dm,float w,float sn,float x1,float x2){float k=sn/w;return exp(-min(dm*dm/(w*w),40.))*.5/sn*max(erf_(k*x2)-erf_(k*x1),0.);}
void main(){
 vec3 d=rayDir(gl_FragCoord.xy/uRes),a=vA.xyz,u=vB.xyz-a;float L=max(length(u),1e-3);u/=L;
 float b=dot(d,u),D=-dot(d,a),E=-dot(u,a),den=max(1.-b*b,1e-7),t=(b*E-D)/den,s=(E-b*D)/den,sn=sqrt(den);
 float sT=min(sceneZ(gl_FragCoord.xy/uRes)/dot(d,uCamFwd),planetT(d));
 float ts=t+(clamp(s,0.,L)-s)/(abs(b)<1e-4?1e9:b);ts=clamp(ts,.05,1e9);                       // distance where the ray is nearest to the finite part
 float tn=clamp(t,.05,1e9);vec3 pq=d*t-a-u*s;float dm=length(pq);
 float bb=abs(b)<1e-4?(b<0.?-1e-4:1e-4):b,x1=-s/bb,x2=(L-s)/bb;if(x1>x2){float q=x1;x1=x2;x2=q;}x1=max(x1,-t);x2=min(x2,sT-t);if(x2<=x1)discard;
 float zz=max((abs(s-clamp(s,0.,L))<.001*L?tn:ts)*dot(d,uCamFwd),.06),mw=.55*uPix*zz;
 // a bolt is a hot slug with a comet's tail: bright, blunt head; long, thinning wake that breaks up into beads and wisps (only when seen from the side; end-on the full section shows)
 float sc=clamp(s,0.,L)/L,tk=vB.w*smoothstep(1.,6.,sn*L/max(vA.w*4.,mw)),res=smoothstep(.5,2.5,vA.w/mw);
 vec3 e1=normalize(cross(u,abs(u.y)<.9?vec3(0,1,0):vec3(1,0,0)));float side=dot(pq,e1)/vA.w;vec4 N=(textureLod(uNoise3D,vec3(s/vA.w*.0065,side*.018*(1.4-sc),vM.w*3.7),0.)-.5)*2.6,N2=(textureLod(uNoise3D,vec3(s/vA.w*.028,side*.05,vM.w*7.1+.4),0.)-.5)*2.6;
 float ero=vB.w*res*(1.-sc*sc);
 float wt=mix(1.,.16+.84*pow(sc,.8),tk)*mix(1.,sqrt(saturate((1.-sc)*22.)),tk)*(1.+.5*ero*N.g),tp=mix(1.,.012+.988*pow(sc,2.6),tk);dm*=1.+.22*ero*N2.g;
 float w0=vA.w*wt,w=max(w0,mw),dim=w0/w,ws0=vA.w*vM.y*wt*(1.+.35*ero*N.r),ws=max(ws0,mw);
 float c=tube(dm,w,sn,x1,x2),g=tube(dm,ws,sn,x1,x2)*(ws0/ws)/max(dim,1e-3)*vM.z;
 c=c/(1.+c*.12);g=g/(1.+g*.3);
 float bead=mix(1.,saturate(.55+1.25*N.b+.5*N2.b)*1.5,vB.w*(1.-sc*.75)),wisp=mix(1.,saturate(.5+1.1*N2.g+.7*N.g),vB.w*res*.85);
 float mx=max(vC.r,max(vC.g,vC.b));vec3 col=vC.rgb*g*wisp+mix(vC.rgb,vec3(mx),vC.a*mix(.30,1.,res)*saturate(.25+c*.8))*c*bead;
 o=vec4(min(col*dim*tp*volAtt(zz),vec3(3e4)),0.);}`;

/* ═════════════════════════ streaks: sparks and converging charge particles ═════════════════════════ */
// All motion is evaluated in the vertex shader from gl_InstanceID. A streak spans the distance flown during the shutter.
const SPARK_VS = `#include <fx>
#include <fxseg>
uniform vec3 uP,uVel,uDir; uniform float uCone,uSpeed,uSize,uAge,uLife,uTemp,uLoop,uShut,uMode,uRad,uPow,uGainS,uBig; uniform uint uSeed; uniform vec3 uTint;
out vec2 vK; flat out vec4 vCol; flat out vec3 vZ;
vec3 basis(vec3 l,vec3 n){vec3 a=normalize(cross(abs(n.y)<.9?vec3(0,1,0):vec3(1,0,0),n));return a*l.x+cross(n,a)*l.y+n*l.z;}
vec3 cone(vec2 r,float c){float z=mix(1.,c,r.x),s=sqrt(max(1.-z*z,0.)),f=r.y*6.2831853;return vec3(cos(f)*s,sin(f)*s,z);}
vec3 A,B2,E2; float ts; float drag;
#define k_ corner
vec3 at(float t){float k=.55,td=(1.-exp(-k*t))/k;vec3 p=uP+uVel*t+A*mix(t,td,drag);float q=max(t-ts,0.);return p+B2*q;}
void main(){
 uint id=uint(gl_InstanceID);vec4 r=rnd4(id*7u+uSeed),r2=rnd4(id*13u+uSeed*3u+5u);vec2 k=corner();vK=vec2(k.x,k.y);
 float life,age;vec3 p0,p1;float T,I;
 if(uMode<.5){
  uint par=id/5u;vec4 h=rnd4(par*31u+uSeed*5u+11u),h2=rnd4(par*17u+uSeed+91u);bool split=h2.w<.22;   // one in five families breaks up in flight
  vec4 g=split?h:r;
  life=uLife*(.18+.82*r2.x*r2.x);age=uAge;
  if(uLoop>.5){float c=age/life+r2.y;age=fract(c)*life;g=rnd4(uint(int(floor(c)))*97u+id*3u+uSeed);}
  if(age>life||age<=0.){gl_Position=vec4(2,2,2,1);return;}
  // directions bunch up into a few hot clusters instead of filling the cone evenly
  vec4 cl=rnd4(uint(g.z*9.)*101u+uSeed+3u);vec3 dl=cone(vec2(pow(g.x,.8),g.y),cos(uCone));if(g.w<.55)dl=normalize(cone(cl.xy,cos(uCone*.8))+.16*sph(g.xy)*(.3+g.w));
  float sp=uSpeed*(.08+.92*pow(split?h2.x:r2.z,1.7));A=basis(dl,uDir)*sp;ts=split?life*(.12+.35*h2.y):1e9;B2=split?sph(r.xy)*uSpeed*.13*(.3+r.z):vec3(0);drag=r2.w*.8;
  p0=at(age);p1=at(max(age-uShut*1.35,0.));
  float f=age/life,br=rnd4(id*41u+uSeed*7u+1u).x;T=min(uTemp,3300.+(uTemp-3300.)*.25)*mix(1.10,.40,pow(f,mix(.40,.95,r.y)))*(.60+.52*r.w);I=pow(1.-f,1.5)*(split&&age<ts?1.8:1.)*(.05+.14*br*br+4.*pow(br,18.));   // brightness follows a steep power law: a haze of faint flecks, a few that burn
  I*=.65+.6*abs(sin(age*(9.+40.*r.x)+r.y*6.28));                                         // tumbling flakes twinkle
 }else if(uMode>1.5){ // ejecta: burning lumps that punch out ahead of the fireball, each trailing a filament of glowing gas (uRad = blast radius)
  // uBig → 1 for blasts hundreds of metres across: a cloud of fine debris, most of it slow, no trails: each streak is
  // the path flown during the shutter, camera shake included (long thick streaks would shrink the ship to a model)
  float f=uAge/uLife,k=mix(1.6,4.2,r.w),sp=r2.y*r2.y,far=uRad*mix(.75+1.9*sp,.55+2.3*sp*sp,uBig)*(1.+.35*f);life=uLife*(.35+.65*r2.x);if(uAge>life||uAge<=0.){gl_Position=vec4(2,2,2,1);return;}
  vec4 cl=rnd4(uint(r.z*7.)*57u+uSeed+9u);vec3 dl=cone(vec2(r.x,r.y),cos(uCone));if(r2.z<.6)dl=normalize(cone(cl.xy,cos(uCone*.85))+.22*sph(r.xy));
  float g=f*k*3.2,e1=1.-exp(-g),e0=mix(1.-exp(-g*mix(.25,.72,r2.w)),1.-exp(-max(uAge-uShut*1.35,0.)/uLife*k*3.2),uBig);vec3 bn=cross(dl,sph(r.zw))*.05*(1.-uBig);p0=uP+uVel*uAge+basis(dl,uDir)*far*e1;p1=uP+uVel*uAge+basis(dl+bn,uDir)*far*e0;
  float q=uAge/life;T=uTemp*mix(1.05,.36,pow(q,.6))*(.85+.3*r.w);I=(1.-q)*(1.-q)*(.06+1.3*pow(r2.x,7.));
  vec3 a=mix(toView(p1),toTail(p1),uBig),b=toView(p0);float zc=max(b.z,.06),w0=min(uSize*(.2+1.1*r2.x*r2.x)*(1.+1.4*q),mix(.007*length(b-a),1e6,uBig)),w=clamp(w0,.45*uPix*zc,mix(1.25,.62,uBig)*uPix*zc);
  float cov=min(w0/w,1.)*mix(1.,.34*w/(.4*length(b-a)+w),uBig);   // light spread along the path: the same total for any number of sub-frames
  vCol=vec4(hot(T)*uTint*uGainS*I*cov,1.);vZ=vec3(b.z,r.y*7.+1.,length(b-a)/max(w,1e-3));vK=vec2(k_().x,k_().y);gl_Position=segQuad(a,b,w*mix(1.6,2.6,uBig)*clamp(a.z/zc,.02,mix(1.,4.,uBig)),w*2.6,k_());return;
 }else{ // converging on uP from a wide shell/disc, spiralling in and accelerating
  life=uLife*(.5+.8*r2.x);float c=uAge/life+r2.y;uint cy=uint(int(floor(c))+4096);age=fract(c);vec4 g=rnd4(cy*97u+id*3u+uSeed);
  vec3 s=sph(g.xy);s.z*=.38;float R0=uRad*(.55+.95*g.z)*(.6+.5*uPow);
  float e0=uShut/life;
  #define IN_(a) (basis(vec3(rot2(2.1*(1.-pow(max(1.-(a),0.),.35))*(g.w<.85?1.:-.6))*s.xy,s.z),uDir)*R0*pow(max(1.-(a),1e-4),.62))
  p0=uP+IN_(age);p1=uP+IN_(max(age-e0,0.));T=uTemp;I=smoothstep(0.,.25,age)*smoothstep(1.,.93,age)*(.2+1.6*age*age)*uPow;
  I*=.3+1.7*r.x*r.x*r.x;
 }
 vec3 a=toTail(p1),b=toView(p0);float zc=max(.5*(a.z+b.z),.06),sz=pow(uSize*(.12+1.25*pow(r2.y,6.)),.75),w=max(sz*.115,.42*uPix*zc);
 vec2 pa=a.xy/max(a.z,.06),pb=b.xy/max(b.z,.06);float len=length(pa-pb)*zc;
 vec3 u=b-a;
 // energy: a sub-pixel or fast-moving spark spreads its light over the area it covers (softened: film clips the hot core anyway)
 float cover=pow(min(sz*.115/w,1.),1.2)*pow(min(sz/(len+sz),1.),.5);
 vCol=vec4(hot(T)*uTint*uGainS*I*cover,1.);vZ=vec3(b.z,len/(len+5.*w),0.);
 gl_Position=segQuad(a,b,w*2.6,w*2.6,k);
}`;
const SPARK_FS = `#include <fx>
#include <fxvol>
in vec2 vK; flat in vec4 vCol; flat in vec3 vZ; out vec4 o;
uniform float uMode,uBig;
void main(){float z=sceneZ(gl_FragCoord.xy/uRes);if(vZ.x>z*1.0005+.05)discard;
 if(uMode>1.5){float y=vK.y,x=vK.x/mix(.10+.90*smoothstep(0.,.72,y)*sqrt(saturate((1.-y)*5.)),1.,uBig);vec4 N=textureLod(uNoise3D,vec3(y*vZ.z*.012,vK.x*.05,vZ.y),0.)-.5;x+=N.g*1.6*(1.-y);if(abs(x)>=1.)discard;float hd=smoothstep(1.,.80,y),br=smoothstep(-.32,.30,N.b+(y-.55)*.8),a=exp(-5.*x*x)*(1.-x*x)*hd*mix((.015+.16*y*y+.8*pow(y,9.))*br,.34*smoothstep(0.,.2,y),uBig);   // even along the streak when it is pure motion blur: sub-frames join up without beads
  o=vec4(min(vCol.rgb*mix(vec3(1.,.62,.40),vec3(1),pow(y,5.))*a*volAtt(vZ.x),vec3(2e4)),0.);return;}
 float e=1.-vZ.y,y=vK.y,hd=saturate((1.-y)/max(e*.5,.02)),tl=saturate(y/max(e*.5,.02)),x=vK.x/mix(.35+.65*y,1.,e);x*=x;float cx=1.-hd,ct=1.-tl;x+=cx*cx+ct*ct;   // rounded head, thinning tail
 if(x>=1.)discard;float a=exp(-6.5*x)*(1.-x)*mix(.25+.75*y,1.,e);
 o=vec4(min(vCol.rgb*a*volAtt(vZ.x),vec3(2e4)),0.);}`;

/* ═════════════════════════ engine plumes ═════════════════════════ */
const PLUME_VS = `#include <fx>
#include <fxseg>
layout(location=0) in vec4 iA; layout(location=1) in vec4 iD; layout(location=2) in vec4 iC; layout(location=3) in vec4 iM;
flat out vec4 vA,vD,vC,vM;
void main(){vA=iA;vD=iD;vC=iC;vM=iM;vec3 a=toView(iA.xyz-iD.xyz*iA.w*.5),b=toView(iA.xyz+iD.xyz*iD.w);float m=1.2*uPix;
 gl_Position=segQuad(a,b,max(iA.w*2.4,m*max(a.z,.06)),max(iA.w*2.4+iD.w*.36,m*max(b.z,.06)),corner());}`;
const PLUME_FS = `#include <fx>
#include <fxvol>
flat in vec4 vA,vD,vC,vM; out vec4 o; uniform float uN;
void main(){
 vec3 d=rayDir(gl_FragCoord.xy/uRes),a=vA.xyz,u=vD.xyz;float L=vD.w,cz=dot(d,uCamFwd);
 float zc=max(dot(a+u*L*.2,uCamFwd),.1),r0=vA.w,r=max(r0,.75*uPix*zc),dim=(r0*r0)/(r*r);
 // clip the ray to the cylinder around the plume
 float Rm=r*2.3+L*.34,b=dot(d,u),D=-dot(d,a),E=-dot(u,a),den=max(1.-b*b,1e-6),tm=(b*E-D)/den,sm=(E-b*D)/den;vec3 pq=d*tm-a-u*sm;float d2=dot(pq,pq);if(d2>Rm*Rm)discard;
 float hl=sqrt((Rm*Rm-d2)/den),t0=max(tm-hl,.02),t1=min(tm+hl,sceneZ(gl_FragCoord.xy/uRes)/cz);
 float bb=abs(b)<1e-4?1e-4:b,z0=(-r*.6-E)/bb,z1=(L-E)/bb;t0=max(t0,min(z0,z1));t1=min(t1,max(z0,z1));if(t1<=t0)discard;
 float ds=(t1-t0)/uN,t=t0+ds*fract(JIT+vM.y*3.7);vec3 C=vec3(0);vec3 wht=vec3(max(vC.r,max(vC.g,vC.b)));
 float sp=r*2.7,tex=smoothstep(.6,2.5,r0/(uPix*zc));
 for(int i=0;i<40;i++){if(float(i)>=uN)break;
  vec3 y=d*t-a;float z=dot(y,u),zn=max(z,0.)/L,rho2=max(dot(y,y)-z*z,0.)/(r*r);
  float n=.0;if(tex>.01){vec3 e1=normalize(cross(u,abs(u.y)<.9?vec3(0,1,0):vec3(1,0,0)));vec2 c=vec2(dot(y,e1),dot(y,cross(u,e1)))/r;n=(textureLod(uNoise3D,vec3(c*.16/(1.+1.5*zn),z/r*.05-uTime*vM.x)+vM.y,1.).g-.48)*4.*tex;}
  float ex=1.+zn*L/r*.05,wc=.30*(1.-.45*zn)*(1.+.16*n),ws=(.62+.22*n*sqrt(zn))*ex,wb=.95+zn*L/r*.24,win=smoothstep(1.,.35,sqrt(rho2)/(2.1+zn*L/r*.31));
  float k=z/sp+.12,fz=fract(k)-.5,dia=exp(-fz*fz*(fz<0.?14.:60.))*exp(-floor(k)*.42)*smoothstep(0.,r,z)*smoothstep(1.6,.4,floor(k)*.35);     // pressure-ratio "diamonds", dying out downstream
  float on=smoothstep(-.6*r,.2*r,z)*smoothstep(1.,.45,zn),st=saturate(.62+.75*n);
  float core=exp(-rho2/(wc*wc))*on*exp(-zn*6.5)*(.34+.10*n)+exp(-rho2/(.010+.13*abs(fz)))*dia*on*exp(-zn*3.)*.85;            // tight white-hot axis
  float sh=exp(-rho2/(ws*ws))*on*exp(-zn*3.6)*st*1.05+exp(-rho2/(wb*wb))*on*exp(-zn*3.2)/(1.+zn*L/r*.35)*(.075+.05*n);     // streaky coloured sheath, and the wide thin bell of gas expanding into vacuum
  C+=(mix(vC.rgb,wht,.55)*max(core,0.)*1.15+vC.rgb*max(sh,0.)*.075*win)*ds;t+=ds;}
 C/=r;C=C/(1.+C/(wht*9.+1e-3));                                       // looking straight down the exhaust saturates instead of exploding
 o=vec4(min(C*dim*volAtt(zc),vec3(3e4)),0.);}`;

/* ═════════════════════════ the worldbreaker beam ═════════════════════════ */
// Full-screen pass: ray vs. infinite cylinder, then a march through the turbulent sheath; the white-hot core is integrated analytically so it
// stays razor-sharp at any distance. Far away the beam is widened to ~1 px and dimmed accordingly.
const BEAM_FS = `#include <fx>
#include <fxvol>
out vec4 o; uniform vec3 uA,uDirB,uE1,uCol; uniform float uL,uW,uPow,uT,uN,uHit;
vec4 nz(vec3 q,float l){return (textureLod(uNoise3D,q,l)-.5)*2.6;}
void main(){
 vec2 uv=gl_FragCoord.xy/uRes;vec3 d=rayDir(uv);float cz=dot(d,uCamFwd),b=dot(d,uDirB),D=-dot(d,uA),E=-dot(uDirB,uA),den=max(1.-b*b,1e-9),sn=sqrt(den);
 float tm=(b*E-D)/den,sm=(E-b*D)/den,sT=min(sceneZ(uv)/cz,planetT(d)*1.002);
 // nearest approach within the finite length and in front of the camera
 float sc=clamp(sm,0.,uL),tc=max(dot(d,uA+uDirB*sc),.01);sc=clamp(dot(d*tc-uA,uDirB),0.,uL);float dm=length(d*tm-uA-uDirB*sm),dc=length(d*tc-uA-uDirB*sc);
 float W=max(uW*.5,.75*uPix*tc),dim=min(uW*.5/W,1.),RM=W*(9.+3.*exp(-sc/(uW*3.)));if(min(dm,dc)>RM)discard;
 float pxW=W/(uPix*tc);vec3 e2=cross(uDirB,uE1),C=vec3(0),hue=uCol;float Tr=1.;
 float fl=1.+.07*sin(uT*71.)*sin(uT*43.7)+.10*nz(vec3(uT*1.7,.3,sc/uW*.004),1.).g;
 // knots of brighter plasma racing down the column
 float knots=1.+.45*nz(vec3(.2,.7,sc/uW*.031-uT*2.3),1.).g+.25*nz(vec3(.6,.1,sc/uW*.11-uT*5.1),1.).a;
 float bb=abs(b)<1e-5?1e-5:b,z0=(0.-E)/bb,z1=(uL-E)/bb;float ta=max(min(z0,z1),.02),tb=min(max(z0,z1),sT);
 if(tb>ta){
  if(pxW>1.6&&dm<W*(4.6+2.4*exp(-sc/(uW*3.)))){
   float RI=W*(4.6+2.4*exp(-sc/(uW*3.))),hl=sqrt(max(RI*RI-dm*dm,0.)/den),t0=max(tm-hl,ta),t1=min(tm+hl,tb);t1=min(t1,t0+W*90.);
   if(t1>t0){float ds=(t1-t0)/uN,t=t0+ds*JIT,st=ds/W,lod=max(log2(max(uPix*tc/W,st*.10)*.21*128.),0.);
    for(int i=0;i<72;i++){if(float(i)>=uN||Tr<.02)break;
     vec3 y=d*t-uA;float s=dot(y,uDirB),sw=s/uW;y-=uDirB*s;vec2 c=vec2(dot(y,uE1),dot(y,e2))/W;float flare=1.+1.5*exp(-sw*.55);c/=flare;float r=length(c);
     vec2 cr=rot2(sw*.42-uT*3.1)*c;vec4 N1=nz(vec3(cr*.17,sw*.055-uT*1.9),lod),N2=nz(vec3(cr*.43+N1.rg*.07,sw*.17-uT*3.7),lod+1.3);
     float f1=saturate(1.-abs(N1.b)*2.5),f2=saturate(1.-abs(N2.b+.3*N1.g)*2.3);f1*=f1*f1;f2*=f2*f2;
     float rw=r*(1.+.22*N1.g+.10*N2.g);
     float col=exp(-rw*rw/.11)*(.8+.9*N2.r);                                                     // dense inner column
     float sh=exp(-sq((rw-1.0)/.40))*(.015+1.5*f1*(.35+f2)+.30*f2*saturate(N1.r+.35));                               // braided filament sheath
     vec2 h1=1.45*vec2(cos(sw*.9-uT*9.+N1.g),sin(sw*.9-uT*9.+N1.g)),h2=1.75*vec2(cos(2.+sw*.62-uT*6.),sin(2.+sw*.62-uT*6.));
     sh+=(.9*exp(-dot(cr-h1,cr-h1)*16.)+.5*exp(-dot(c-h2,c-h2)*22.))*saturate(.6+1.3*N1.r);
     float hz=.010*exp(-r*1.25)*(1.+.8*N1.g);                                                    // thin glowing gas around it
     float e=(col*1.1+sh+hz)*smoothstep(0.,.5,sw)/(flare*flare);vec3 k=mix(hue*hue*hue,vec3(1),saturate(col*.95+f1*f2*.35));
     float a=1.-exp(-e*.85*st);C+=Tr*k*a*(.55+11.*col+6.*f1*f2);Tr*=1.-a;t+=ds;}
    C*=uPow*fl;}
  }else{float g=dm/(W*1.5);C+=hue*hue*exp(-g*g)*uPow*2.2*fl*step(ta,tm)*step(tm,tb);}
  // core
  float WC=W*.21*(1.+.10*sin(sc/uW*1.7-uT*23.)),k=sn/WC,g=exp(-min(sq(dm/WC),60.))*.5/sn*max(erf_(k*(tb-tm))-erf_(k*(ta-tm)),0.);g=g/(1.+g*.45)*smoothstep(0.,uW*.6,sc+uW*.1);
  float hx=dm/W;C+=(mix(hue,vec3(1),.85)*g*190.+hue*hue*hue*(exp(-sq(dm/(W*.75)))*1.1+.45*pow(1.+hx*hx*.8,-1.5)*sq(saturate(1.-hx/9.)))*step(ta,tm)*step(tm,tb))*uPow*fl*knots;
 }
 if(uHit>.5){vec3 pe=uA+uDirB*uL;float te=dot(pe,d),q=length(pe-d*te)/W;q*=q;if(te>0.)C+=(mix(hue,vec3(1),.35)*3.2*pow(1.+q*.6,-1.25)+vec3(1)*exp(-q*3.)*6.)*sq(saturate(1.-sqrt(q)/9.))*uPow*fl;}
 o=vec4(min(C*dim*volAtt(max(tc*cz,.1)),vec3(4e4)),0.);}`;

/* ═════════════════════════ ribbons: missile / fighter / debris trails ═════════════════════════ */
const TRAIL_VS = `#include <fx>
layout(location=0) in vec4 iP; layout(location=1) in vec4 iT; layout(location=2) in vec4 iC; layout(location=3) in vec4 iW; // pos,side ; tangent,age ; colour,heat ; half width, distance along, seed, fade
out vec4 vC,vW; out vec3 vP; out float vS,vAge;
void main(){vec3 p=iP.xyz,t=normalize(iT.xyz+1e-5),v=normalize(p+1e-5),s=cross(t,v);float l=length(s);s=l>1e-3?s/l:uCamRight;float z=max(dot(p,uCamFwd),.1),w=max(iW.x,.8*uPix*z);
 vC=iC;vW=vec4(iW.x,iW.yz,iW.w*iW.x/w*smoothstep(.02,.25,l));vS=iP.w;vAge=iT.w;vP=p+s*w*iP.w;gl_Position=projV(toView(vP));}`;
const TRAIL_FS = `#include <fx>
#include <fxvol>
in vec4 vC,vW; in vec3 vP; in float vS,vAge; out vec4 o;
void main(){float z=dot(vP,uCamFwd),sd=sceneZ(gl_FragCoord.xy/uRes);float vis=saturate((sd-z)/max(vW.x*.6,.05)+.5)*smoothstep(.4,3.,z);if(vis<=0.)discard;
 vec3 q=vec3(vW.y/max(vW.x,.3)*.035,vS*.22+vW.z,vW.z*3.7+vAge*.07);vec4 N=(textureLod(uNoise3D,q,0.)-.5)*2.6,N2=(textureLod(uNoise3D,q*3.1,0.)-.5)*2.6;
 float s=vS+N.g*.35,prof=max(1.-s*s,0.),br=smoothstep(-.55+min(vAge*.35,.8),.55+min(vAge*.25,.6),N.r+.5*N2.g+.35);
 float dens=prof*sqrt(prof)*br*vW.w*vis,T=mix(900.,vC.a,exp(-vAge*5.))*(1.-.18*abs(vS));
 float mu=dot(normalize(vP),uSunDir);vec3 sun=uSunCol*.055*(1.+3.*pow(saturate(mu),6.))*vC.rgb;
 vec3 e=hot(T)*30.*exp(-vAge*2.5)*prof*step(1000.,vC.a)*(.6+.8*N2.r)+vC.rgb*exp(-vAge*7.)*2.5*prof;
 float a=dens*.42;o=vec4((sun*a+e*dens)*volAtt(z),a*volAtt(z));}`;

/* ═════════════════════════ gas vents: propellant and coolant blown off into vacuum ═════════════════════════ */
// F.vents = [{pos, dir, size (jet length, m), age, life, strength, seed}]. Free expansion: straight streamlines from the nozzle, density ∝ 1/r², a dense
// core and wide faint wings, so no billows and no curl. Gas at distance r left the valve r/v seconds ago: opening, flutter and shut-off of the valve
// travel outwards. The ray is integrated in the angle seen from the nozzle, where 1/r² is constant, so a dozen steps are enough and the root is exact.
const VENT_V = 2.7, ventStop = l => l * .52;         // gas speed in jet lengths per second; when the valve closes
Film.glsl.fxsun = `
uniform highp sampler2DShadow uSunMap; uniform mat4 uSunM; uniform float uSunOn;   // the ships' fitted shadow cascade: all of the machine, a few metres per texel
float sunAt(vec3 r){if(uSunOn<.5)return 1.;vec3 s=(uSunM*vec4(r,1.)).xyz;if(max(abs(s.x),abs(s.y))>.985||abs(s.z)>1.)return 1.;return textureLod(uSunMap,vec3(s.xy*.25+.75,s.z*.5+.4997),0.);}`;
const VENT_VS = `#include <fx>
#include <fxseg>
layout(location=0) in vec4 iA; layout(location=1) in vec4 iD; layout(location=2) in vec4 iM;
flat out vec4 vA,vD,vM;
void main(){vA=iA;vD=iD;vM=iM;vec3 a=toView(iA.xyz),b=toView(iA.xyz+iD.xyz*iA.w*.7);gl_Position=segQuad(a,b,iA.w*.03,iA.w*.72,corner());}`;
const VENT_FS = `#include <fx>
#include <fxvol>
#include <fxsun>
flat in vec4 vA,vD,vM; out vec4 o; uniform float uN; uniform sampler3D uWarp3D;   // vA: nozzle, reach; vD: axis, age; vM: valve closes, fade, strength, seed
const float CM=.74,VENTV=${(VENT_V / 1.25).toFixed(3)};                                                                    // cosine of the widest streamline
void main(){
 vec2 uv=gl_FragCoord.xy/uRes;vec3 d=rayDir(uv),a=vA.xyz,u=vD.xyz;float L=vA.w,cz=dot(d,uCamFwd),tm=dot(d,a);
 vec3 q=d*tm-a;float b=length(q);if(b>=L)discard;
 // directions from the nozzle to points on the ray lie in one plane: the cone is an interval of the angle φ in it
 vec2 p=vec2(dot(u,q)/max(b,1e-3),dot(u,d));float A=length(p);if(A<=CM)discard;float f0=atan(p.y,p.x),dl=acos(CM/A),lo=f0-dl,hi=f0+dl;if(lo>=1.5707||hi<=-1.5707)discard;
 float hl=sqrt(L*L-b*b),t0=lo<=-1.57?-hl:max(b*tan(lo),-hl),t1=hi>=1.57?hl:min(b*tan(hi),hl);t0=max(t0,.05-tm);t1=min(t1,sceneZ(uv)/cz-tm);if(t1<=t0)discard;
 float rs=L*.022,D=sqrt(b*b+rs*rs),p0=atan(t0/D),dp=(atan(t1/D)-p0)/uN,j=JIT,K=17.*vM.z*vM.y*rs/D*dp,mu=dot(d,uSunDir);
 float ph=.5+.375/pow(1.25-mu,1.5);                                                    // ice dust scatters forwards: jets flare up against the light
 vec3 sun=uSunCol*.15*ph,amb=uPlanetLightCol*.05,off=vec3(vM.w,vM.w*7.13,vM.w*3.71);vec3 C=vec3(0);float Tr=1.;
 for(int i=0;i<16;i++){if(float(i)>=uN)break;
  float t=D*tan(p0+(float(i)+j)*dp);vec3 y=q+d*t;float r=max(length(y),1e-2),x=1.-dot(y,u)/r,k=r/L;
  float f=.80*exp(-x/.026)+.10*exp(-x/.085)-.0047;if(f<=0.)continue;
  float s=vD.w-k/VENTV;if(s<=0.)continue;                                              // when this gas left the valve
  float fl=textureLod(uWarp3D,vec3(off.xy,s*1.4+off.z),0.).g,st=textureLod(uWarp3D,y/r*2.3+off+vec3(0.,0.,s*.12),0.).r;   // valve flutter, carried outwards; streamlines: the leaking seal parts the jet into fingers
  f*=exp(2.6*st+1.5*fl)*(.36+2.*exp(-s/.11)+.85*exp(-s/.55))*smoothstep(0.,.02+.10*k,s)*exp(-max(s-vM.x,0.)/(.16+.2*k))*sq(1.-k*k);
  float al=1.-exp(-K*f);C+=Tr*al*(sun*sunAt(a+y)+amb+vec3(1.,.52,.22)*.16*exp(-k*14.));Tr*=1.-al;
 }
 float at=volAtt(tm*cz);o=vec4(C*at,(1.-Tr)*at);}`;
// Ice grains shaken loose by the jet: ballistic, tumbling, glinting in the sun
const GRAIN_VS = `#include <fx>
#include <fxseg>
layout(location=0) in vec4 iA; layout(location=1) in vec4 iB; out vec2 vK; flat out vec4 vC; flat out vec3 vP;
void main(){vP=iB.xyz;vec3 a=toTail(iA.xyz),b=toView(iB.xyz);float w=max(iA.w,.5*uPix*max(b.z,.06)),ln=length(b-a);vec2 k=corner();vK=k;
 vC=vec4(uSunCol*iB.w*sq(iA.w/w)*w/(w+ln*.5),b.z);gl_Position=segQuad(a,b,w*1.7,w*1.7,k);}`;
const GRAIN_FS = `#include <fx>
#include <fxvol>
#include <fxsun>
in vec2 vK; flat in vec4 vC; flat in vec3 vP; out vec4 o;
void main(){if(vC.w>sceneZ(gl_FragCoord.xy/uRes))discard;float y=vK.y*2.-1.;float x=vK.x*vK.x+y*y*y*y;if(x>=1.)discard;o=vec4(vC.rgb*exp(-3.*x)*(1.-x)*(.02+.98*sunAt(vP))*volAtt(vC.w),0.);}`;
// The shadow map is private to ships.js, but drawShadow has just rendered into it when fx.prepare is called: take the texture from the bound framebuffer, once.
let sunTex = null, noSun = null;
function findSunMap(F) { const S = Film.ships, l = S && S.last && S.last(); if (sunTex || !l || l.F !== F || !gl.getParameter(gl.FRAMEBUFFER_BINDING)) return; const q = k => gl.getFramebufferAttachmentParameter(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, k);
  if (q(gl.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE) === gl.TEXTURE) sunTex = { tex: q(gl.FRAMEBUFFER_ATTACHMENT_OBJECT_NAME), target: gl.TEXTURE_2D }; }
function drawVents(F, C, set) {
  const S = Film.ships, l = S && S.last && S.last(), on = sunTex && l && l.F === F && l.casc && l.casc[3], sun = { uSunMap: on ? sunTex : noSun, uSunM: on ? l.casc[3].M : Film.M.id(), uSunOn: on ? 1 : 0 }, gas = [], ice = [], pix = C.uPix;
  for (const e of F.vents) { const L = e.size * 1.25, c = rel(F, e.pos), z = V.dot(c, F.cam.fwd), px = e.size / Math.max(V.len(c), 1) / pix; if (!(e.age > 0) || e.age >= e.life || z < -L || px < 2) continue;
    const sd = seedInt(e.seed), d = V.norm(e.dir), stop = ventStop(e.life), end = smooth(e.life, e.life - .4, e.age); gas.push(...c, L, ...d, e.age, stop, end, e.strength ?? 1, hash(sd, 1));
    if (px < 14) continue; const n = F.q ? 22 : 10, v = e.size * VENT_V, b1 = V.norm(V.cross(Math.abs(d[1]) < .9 ? [0, 1, 0] : [1, 0, 0], d)), b2 = V.cross(d, b1);
    for (let i = 0; i < n; i++) { const h = k => hash(sd + i * 17, k), a = e.age - stop * h(1) * h(1), li = .35 + .9 * h(2); if (a <= 0 || a > li) continue; const an = h(3) * TAU, w = .62 * Math.sqrt(h(4)), g = V.norm(V.add(d, V.add(V.mul(b1, Math.cos(an) * w), V.mul(b2, Math.sin(an) * w)))), sp = v * (.22 + .55 * h(5) * h(5)), at = x => V.mad(c, g, sp * Math.max(x, 0));
      const gl_ = Math.pow(Math.abs(Math.sin(a * (5 + 16 * h(6)) + h(7) * 6.3)), 6), I = (.05 + .95 * gl_) * smooth(.03, .25, a) * smooth(li, li * .55, a) * end; ice.push(...at(a - C.uShut), .4 + 1.1 * h(8) ** 4, ...at(a), 1.7 * I); } }
  if (gas.length) { Film.state({ blend: 'premul' }); set(P.vent, sun, { uN: F.q >= 2 ? 14 : F.q >= 1 ? 11 : 6 }); B.vent.draw(gas); }
  if (ice.length) { Film.state({ blend: 'add' }); set(P.grain, sun); B.grain.draw(ice); }
}

/* ═════════════════════════ shock shells and rings, point flashes, dust ═════════════════════════ */
const SHOCK_FS = `#include <fx>
#include <fxvol>
out vec4 o; uniform vec3 uC,uNrm,uCol; uniform float uB,uR,uTh,uRing,uI,uSd;
void main(){vec2 uv=gl_FragCoord.xy/uRes;vec3 d=rayDir(uv);
 if(uRing>.5){ // a disc of thin gas racing outwards in the plane of the ring: sharp torn front, long streaky wake
  float dn=dot(d,uNrm),t=dot(uC,uNrm)/(abs(dn)<1e-4?1e-4:dn);if(t<=0.||t>min(sceneZ(uv)/dot(d,uCamFwd),planetT(d)))discard;vec3 p=(d*t-uC)/uR,e=normalize(p+1e-5);float r=length(p);if(r>1.02)discard;
  vec4 S=(textureLod(uNoise3D,e*.55+uSd,1.)-.5)*2.6,S2=(textureLod(uNoise3D,e*1.9+uSd+.3+r*.12,0.)-.5)*2.6,S3=(textureLod(uNoise3D,p*.8+uSd+S.rgb*.08,0.)-.5)*2.6;
  float f=r*(1.+.05*(.6+S.g)+.02*S2.g),x=1.-f,fr=x>0.?exp(-x/(.018+uTh))*.55+exp(-x/.16)*(.10+.35*saturate(S3.g+.25)*saturate(S2.b+.5)):exp(-sq(x/(.35*uTh+.004)))*.55;
  float br=.25+.75*smoothstep(-.5,.7,S.b+.5*S2.r);o=vec4(uCol*uI*fr*br*.055*min(1./max(abs(dn),.12),5.)*volAtt(t*dot(d,uCamFwd))*smoothstep(.0,.25,t/uR)*smoothstep(1.02,.99,r),0.);return;}
 float tc=dot(uC,d);vec3 bv=d*tc-uC;float b=length(bv);vec4 L=(textureLod(uNoise3D,bv/(b+1e-3*uR)*.16+uSd*1.7,2.)-.5)*2.6;if(uRing<.5)b*=1.+.035*(.6+L.g)+.012*L.a;if(b>uR*1.02)discard;float sT=min(sceneZ(uv)/dot(d,uCamFwd),planetT(d)),e=0.;
 // path length through the thin shell at its front and back walls; gaussian-ish soft edge at the limb
 float ho=sqrt(max(uR*uR-b*b,0.)),ri=uR*(1.-uTh),hi=sqrt(max(ri*ri-b*b,0.)),len=(ho-hi)/uR*smoothstep(uR*1.0,uR*(1.-uTh*.45),b);
 for(int i=0;i<2;i++){float t=i==0?tc-.5*(ho+hi):tc+.5*(ho+hi);if(t<=0.||t>sT)continue;vec3 p=(d*t-uC)/uR;vec4 N=(textureLod(uNoise3D,p*.55+uSd,0.)-.5)*2.6,N2=(textureLod(uNoise3D,p*2.3+uSd+N.rgb*.05,0.)-.5)*2.6;
  float lim=smoothstep(.86,1.,b/uR),fil=saturate(1.-abs(N2.b+.5*N.g)*2.);float w=(.04+.96*lim)*(.06+1.3*pow(smoothstep(-.45,.6,L.b+.5*N.g),2.))+.4*fil*fil*fil*lim;
  e+=len*w*volAtt(t*dot(d,uCamFwd))*smoothstep(.0,.25,t/uR);}
 o=vec4(uCol*uI*e,0.);}`;
const FLASH_VS = `#include <fx>
layout(location=0) in vec4 iP; layout(location=1) in vec4 iC; layout(location=2) in vec4 iD; out vec2 vK; flat out vec4 vC; flat out vec3 vZ; flat out vec4 vAx;
void main(){vec2 k=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;vec3 v=toView(iP.xyz);float s=max(iP.w,.9*uPix*max(v.z,.1));vZ=vec3(v.z,s,min(iP.w*iP.w/(s*s),1.));
 vec3 dv=toView(iD.xyz);vec2 q=dv.xy-v.xy/max(v.z,.1)*dv.z;float l=length(q);vAx=vec4(l>1e-3?q/l:vec2(1,0),min(l,1.),iD.w);   // blast direction on screen + foreshortening
 float ex=iD.w>.5?3.6:2.4;vK=k*ex;vC=iC;v.xy+=k*ex*s;gl_Position=v.z<.1?vec4(2,2,2,1):projV(v);}`;
const FLASH_FS = `#include <fx>
#include <fxvol>
in vec2 vK; flat in vec4 vC; flat in vec3 vZ; flat in vec4 vAx; out vec4 o;
vec4 nz(vec3 q){return (textureLod(uNoise3D,q,0.)-.5)*2.6;}
void main(){float r=length(vK);float sd=sceneZ(gl_FragCoord.xy/uRes),vis=saturate((sd-vZ.x)/vZ.y*1.2+.75)*smoothstep(.1,.1+vZ.y*.5,vZ.x);if(vis<=0.||planetT(rayDir(gl_FragCoord.xy/uRes))<vZ.x)discard;
 vec3 wht=vec3(max(vC.r,max(vC.g,vC.b)));vec2 n=vK/(r+1e-3);
 if(vAx.w>.5){ // muzzle blast: a tongue of plasma down the bore axis, two brake jets, torn thin gas around; root sits at the muzzle, .7 units behind the centre
  float fs=vAx.z,a=dot(vK,vAx.xy)+.70*fs,b=dot(vK,vec2(-vAx.y,vAx.x));vec2 p=vec2(a,b);float rr=length(p),an=atan(b,a);vec4 N=nz(vec3(cos(an)*.30,sin(an)*.30+.5,vC.a+rr*.05)),N2=nz(vec3(p.x*.10,p.y*.42,vC.a*3.+.3));
  float L=mix(.55,2.9,fs)*(1.+.35*N.g),x=a/L,w=.10+.30*sqrt(max(x,0.))*(1.+.5*N2.g),tg=x>0.&&x<1.?exp(-sq(b/w)*1.4)*(1.-x)*(1.-x)*smoothstep(0.,.05,x+.03)*(.55+.9*saturate(N2.r+.4)):0.;
  float sj=0.;for(int i=0;i<2;i++){float g=i==0?1.:-1.;vec2 e=normalize(vec2(.42*fs+.02,g));float u=dot(p,e)/(1.15+.4*N.r),v=dot(p,vec2(-e.y,e.x));if(u>0.&&u<1.)sj+=exp(-sq(v/(.05+.20*u)))*(1.-u)*(1.-u)*(.6+.7*saturate(N2.g+.5));}
  float core=exp(-rr*rr*26.),gas=exp(-sq(rr/(1.05+.7*N.g+.25*N.a))*1.8)*(.25+.9*saturate(N.b*.8+N2.b*.6+.25));
  float e=tg*1.15+sj*.50+core*1.5+gas*.045;vec3 h=mix(vC.rgb,wht,saturate(core*1.2+tg*.75+sj*.35));
  o=vec4(min(h*e*vis*vZ.z*volAtt(vZ.x),vec3(4e4))*smoothstep(3.6,2.7,r),0.);return;}
 if(r>2.4)discard;vec4 N=nz(vec3(n*.24,vC.a)),N2=nz(vec3(vK*.23,vC.a+.37));
 // a point too bright for the film: pin-point core, smooth power-law glare; the thin gas it lights up only shows once the glare has died
 float hx=r/.085,gl=.55*pow(1.+hx*hx,-1.55),core=2.*exp(-r*r*90.),gas=exp(-sq(r/(.75+.40*N.g+.15*N.a))*2.)*(.15+saturate(N2.g+.35*N2.b))*.004;
 float e=core+gl+gas;vec3 h=mix(vC.rgb*vC.rgb/max(max(vC.r,max(vC.g,vC.b)),1e-3),wht,saturate(core*1.3+gl*1.6));
 o=vec4(min(h*e*vis*vZ.z*volAtt(vZ.x),vec3(4e4))*smoothstep(2.4,1.5,r),0.);}`;
const DUST_VS = `#include <fx>
#include <fxseg>
uniform vec3 uWrap,uMove; uniform float uBox,uAmt; out vec2 vK; flat out vec4 vCol; flat out vec3 vZ;
void main(){uint id=uint(gl_InstanceID);vec4 r=rnd4(id*11u+77u),r2=rnd4(id*5u+901u);vec2 k=corner();vK=k;vec3 p=(fract(r.xyz-uWrap)-.5)*uBox;float dist=length(p);
 vec3 b=toView(p),a=toTail(p-uMove*(.8+.4*r2.y));float zc=max(.5*(a.z+b.z),.06),sz=mix(.004,.02,r2.x*r2.x*r2.x),w=max(sz*.4,.42*uPix*zc);float len=length(a.xy/max(a.z,.06)-b.xy/max(b.z,.06))*zc;
 float cov=min(sq(sz*.4/w)*2.,1.)*pow(sz/(len+sz),.6);float mu=dot(normalize(p),uSunDir);
 float ph=.35+2.6*pow(saturate(mu),5.);vCol=vec4((uSunCol*.30*ph+uPlanetLightCol*.2)*cov*uAmt*smoothstep(.5,.32,dist/uBox)*smoothstep(.4,1.6,dist)*3.,1);vZ=vec3(b.z,len/(len+5.*w),0);gl_Position=segQuad(a,b,w*2.6,w*2.6,k);}`;

/* ═════════════════════════ metal debris (opaque, lit, analytic tumbling) ═════════════════════════ */
const DEBRIS_VS = `#include <fx>
layout(location=0) in vec3 aP; layout(location=1) in vec3 aN; layout(location=2) in vec2 aE;
uniform vec3 uP,uVel,uDir; uniform float uCone,uSpeed,uAge,uHot,uVar,uShut,uK,uBlur; uniform vec2 uSize; uniform uint uSeed; uniform vec3 uTailO,uTailR,uTailU,uTailF;
out vec3 vR,vN,vL; out float vE; flat out vec4 vI; flat out float vA;
vec3 basis(vec3 l,vec3 n){vec3 a=normalize(cross(abs(n.y)<.9?vec3(0,1,0):vec3(1,0,0),n));return a*l.x+cross(n,a)*l.y+n*l.z;}
vec3 rotA(vec3 v,vec3 k,float a){float c=cos(a),s=sin(a);return v*c+cross(k,v)*s+k*dot(k,v)*(1.-c);}
void main(){uint K=uint(uK),cp=uint(gl_InstanceID)%K;float lg=uBlur>.5?(float(cp)+.5)/uK:0.,age=uAge-lg*uShut;uint id=uint(gl_InstanceID)/K*8u+uint(uVar);vec4 r=rnd4(id*7u+uSeed),r2=rnd4(id*13u+uSeed*3u+5u),r3=rnd4(id*29u+uSeed+17u);
 float z=mix(1.,cos(uCone),r.x),s=sqrt(max(1.-z*z,0.)),f=r.y*6.2831853;vec3 dir=basis(vec3(cos(f)*s,sin(f)*s,z),uDir);
 float k=r.z*r.z*r.z*r.z,size=mix(uSize.x,uSize.y,k);                                        // many small, few large
 float sp=uSpeed*(.06+.94*r.w*r.w)*mix(1.,.45,k);vec3 c=uP+(uVel+dir*sp)*age;
 vec3 sc=size*mix(vec3(1),vec3(.55,.6,.55)+vec3(.9,.8,1.)*r3.xyz,.8);
 float w=mix(7.,.9,k)*(.25+1.5*r2.w);vec3 ax=sph(r2.xy),ax2=sph(r3.xy);float a1=r2.z*6.28+age*w,a2=age*w*.31+r3.z*6.28;   // tumble about a precessing axis
 vec3 p=rotA(rotA(aP*sc,ax,a1),ax2,a2);vN=rotA(rotA(normalize(aN/sc),ax,a1),ax2,a2);
 vR=c+p;vL=aP*size*.35+r3.xyz*9.;vE=aE.x;vI=vec4(r3.w,uHot*exp(-uAge*(.30+1.5*r2.y)*(1.+1.*(1.-k))),size,aE.y);
 float cz=dot(c,uCamFwd);if(size<uPix*max(cz,0.)*.35||uAge<=0.||length(c)<size*2.2+1.){gl_Position=vec4(2,2,2,1);return;}    // (nothing may slap the lens)
 if(uBlur>-.5){ // smear during this slice of shutter against apparent size
  vec3 a=toView(c),b=c-(uVel+dir*sp)*uShut-uTailO;b=vec3(dot(b,uTailR),dot(b,uTailU),dot(b,uTailF));float px=length(a.xy/max(a.z,.1)-b.xy/max(b.z,.1))/uPix,sz=size*.8/(max(a.z,.1)*uPix);
  if((px>max(sz*.45,1.6))!=(uBlur>.5)){gl_Position=vec4(2,2,2,1);return;}
  float cv=min(sz/max(px,1e-3),1.);vA=1.-pow(1.-min(cv,.97),1./max(uK*cv,1.));}
 vec3 q=vR-uTailO*lg;gl_Position=uProj*vec4(dot(q,mix(uCamRight,uTailR,lg)),dot(q,mix(uCamUp,uTailU,lg)),-dot(q,mix(uCamFwd,uTailF,lg)),1.);}`;
const DEBRIS_FS = `#include <fx>
#include <light>
in vec3 vR,vN,vL; in float vE; flat in vec4 vI; flat in float vA; out vec4 o;
#ifdef BLUR
#include <fxvol>
#endif
void main(){vec3 n=normalize(vN),v=normalize(-vR);
#ifdef BLUR
 float zz=dot(vR,uCamFwd);if(dot(n,v)<0.||zz>sceneZ(gl_FragCoord.xy/uRes)*1.0005+.05)discard;
#endif
 if(dot(n,v)<0.)n=-n;
 vec4 N=(texture(uNoise3D,vL*.11)-.5)*2.6,N2=(texture(uNoise3D,vL*.47)-.5)*2.6;
 n=normalize(n+(N2.rgb*.16+N.gbr*.12)*.8);
 float paint=smoothstep(-.25,.15,N.g+vI.x-.55)*(1.-smoothstep(.55,.95,vE)),soot=saturate(.25+.75*smoothstep(-.5,.5,N.b+.4*N2.g)+vE*.35);
 vec3 metal=mix(vec3(.30,.29,.28),vec3(.42,.36,.30),vI.x),coat=mix(vec3(.34,.35,.36),vec3(.17,.18,.20),step(.62,vI.x));
 vec3 alb=mix(metal*.10,coat,paint)*mix(1.,.14,soot),f0=mix(metal,vec3(.04),paint)*mix(1.,.35,soot);float ro=clamp(mix(.34,.62,paint)+.25*soot+.12*N2.a,.2,.95);
 vec3 c=uSunCol*ggx(n,v,uSunDir,alb,f0,ro)+uPlanetLightCol*(ggx(n,v,uPlanetLightDir,alb,f0,ro)+alb*.10*(dot(n,uPlanetLightDir)*.5+.5));
 for(int i=0;i<8;i++){if(uLightCol[i].a<.5)break;vec3 l=uLightPos[i].xyz-uCamPos-vR;float d2=dot(l,l),R=uLightPos[i].w;l/=sqrt(d2+1e-4);c+=uLightCol[i].rgb/(d2+R*R)*ggx(n,v,l,alb,f0,ro);}
 float h=saturate(vI.y*(vE*vE*1.0+.42+.55*N.r+.25*N2.g));c+=hot(720.+1350.*h)*1500.*step(.02,h)*smoothstep(.02,.2,h);
#ifdef BLUR
 float al=vA*volAtt(zz);o=vec4(min(c,vec3(2e3))*al,al);
#else
 o=vec4(min(c,vec3(2e3)),1.);
#endif
}`;
// Small fragment library: torn plate, I-beam, crumpled lump, lattice truss, curled strip. e = 1 on torn edges (they stay hot longest).
function debrisMeshes() {
  const make = fn => { const p = [], n = [], e = []; const tri = (a, b, c, ea = 0, eb = 0, ec = 0, m = 0) => { const N = V.norm(V.cross(V.sub(b, a), V.sub(c, a))); p.push(...a, ...b, ...c); n.push(...N, ...N, ...N); e.push(ea, m, eb, m, ec, m); }, quad = (a, b, c, d, ea, eb, ec, ed, m) => { tri(a, b, c, ea, eb, ec, m); tri(a, c, d, ea, ec, ed, m); };
    fn(tri, quad); return Film.mesh({ attribs: { 0: { data: new Float32Array(p), size: 3 }, 1: { data: new Float32Array(n), size: 3 }, 2: { data: new Float32Array(e), size: 2 } } }); };
  const plate = (seed, asp, curl) => make((tri, quad) => { const r = Film.rng(seed), N = 13, T = .028, bend = q => [q[0], q[1], q[2] + curl * (q[0] * q[0] * .5 + .35 * Math.sin(q[1] * 2.6 + seed)) + .10 * q[0] * q[1]];
    const out = [], mid = []; for (let i = 0; i < N; i++) { const a = (i + r() * .55) / N * TAU, sq = 1 / Math.max(Math.abs(Math.cos(a)), Math.abs(Math.sin(a))), R = (.45 + .28 * sq) * (r() < .3 ? .55 + r() * .3 : .9 + r() * .22); out.push([Math.cos(a) * R, Math.sin(a) * R * asp, 0]); mid.push([Math.cos(a) * R * .5, Math.sin(a) * R * .5 * asp, 0]); }
    const up = q => { const b = bend(q); return [b[0], b[1], b[2] + T]; }, dn = q => { const b = bend(q); return [b[0], b[1], b[2] - T]; }, c = [0, 0, 0];
    for (let i = 0; i < N; i++) { const j = (i + 1) % N; tri(up(c), up(mid[i]), up(mid[j])); quad(up(mid[i]), up(out[i]), up(out[j]), up(mid[j]), 0, .8, .8, 0, 0); tri(dn(c), dn(mid[j]), dn(mid[i]), 0, 0, 0, 1); quad(dn(mid[j]), dn(out[j]), dn(out[i]), dn(mid[i]), 0, .8, .8, 0, 1); quad(up(out[i]), dn(out[i]), dn(out[j]), up(out[j]), 1, 1, 1, 1, 1); }
    // two stiffening ribs on the back
    for (const y of [-.22, .2]) for (let i = 0; i < 4; i++) { const x0 = -.42 + i * .21, x1 = x0 + .21, A = dn([x0, y * asp, 0]), Bq = dn([x1, y * asp, 0]), h = .075; const C = [Bq[0], Bq[1], Bq[2] - h], Dq = [A[0], A[1], A[2] - h], w = .02; quad(A, Bq, C, Dq, 0, 0, 0, 0, 1); quad([A[0], A[1] + w, A[2]], [Dq[0], Dq[1] + w, Dq[2]], [C[0], C[1] + w, C[2]], [Bq[0], Bq[1] + w, Bq[2]], 0, 0, 0, 0, 1); quad(Dq, C, [C[0], C[1] + w, C[2]], [Dq[0], Dq[1] + w, Dq[2]], 0, 0, 0, 0, 1); } });
  const beam = seed => make((tri, quad) => { const r = Film.rng(seed), S = 7, w = .10, h = .13, t = .022, tw = .5 + r(), bd = .25 + .3 * r(); const at = (x, y, i) => { const z = i / S * 2 - 1, a = tw * z * z * z, c = Math.cos(a), s = Math.sin(a), k = i === 0 || i === S ? (r() - .5) * .16 : 0; return [x * c - y * s + bd * z * z * .5, x * s + y * c + .12 * z * z * z, z + k]; };
    const box = (x0, y0, x1, y1) => { const L = []; for (let i = 0; i <= S; i++) L.push([at(x0, y0, i), at(x1, y0, i), at(x1, y1, i), at(x0, y1, i)]); for (let i = 0; i < S; i++) for (let k = 0; k < 4; k++) { const j = (k + 1) % 4, e0 = i === 0 ? 1 : 0, e1 = i === S - 1 ? 1 : 0; quad(L[i][k], L[i + 1][k], L[i + 1][j], L[i][j], e0, e1, e1, e0, 1); } quad(L[0][0], L[0][1], L[0][2], L[0][3], 1, 1, 1, 1, 1); quad(L[S][3], L[S][2], L[S][1], L[S][0], 1, 1, 1, 1, 1); };
    box(-w, h - t, w, h); box(-w, -h, w, -h + t); box(-t * .6, -h + t, t * .6, h - t); });
  const lump = seed => make(tri => { const g = (1 + Math.sqrt(5)) / 2, v = [[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]].map(V.norm); let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]].map(t => t.map(i => v[i]));
    for (let k = 0; k < 2; k++) f = f.flatMap(([a, b, c]) => { const ab = V.norm(V.add(a, b)), bc = V.norm(V.add(b, c)), ca = V.norm(V.add(c, a)); return [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]; });
    const sn = (q, f, k) => Math.sin(q[0] * f + seed + k) * Math.sin(q[1] * f * 1.13 + k * 2.1) + Math.sin(q[2] * f * .91 + seed * 1.7 + k * 3) * Math.sin(q[0] * f * .7 - q[1] * f * .5), d = q => { const k = Math.round(q[0] * 91) * 7 + Math.round(q[1] * 83) * 131 + Math.round(q[2] * 77) * 977 + seed, R = Math.max(.12, .5 + .16 * sn(q, 2.3, 0) - .20 * Math.abs(sn(q, 4.7, 1)) + .16 * (hash(k, 1) - .5)); return [[q[0] * R * .8, q[1] * R * .42 + .12 * q[0] * q[0], q[2] * R * .7], hash(k, 2) > .8 ? .9 : .1]; }; for (const t of f) { const [a, b, c] = t.map(d); tri(a[0], b[0], c[0], a[1], b[1], c[1], 1); } });
  const truss = seed => make((tri, quad) => { const r = Film.rng(seed), w = .16, bar = (a, b, t, e0, e1) => { const d = V.norm(V.sub(b, a)), x = V.mul(V.norm(V.cross(d, Math.abs(d[1]) < .9 ? [0, 1, 0] : [1, 0, 0])), t), y = V.mul(V.norm(V.cross(d, x)), t), c = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([i, j]) => V.add(V.mul(x, i), V.mul(y, j))); for (let k = 0; k < 4; k++) { const j = (k + 1) % 4; quad(V.add(a, c[k]), V.add(b, c[k]), V.add(b, c[j]), V.add(a, c[j]), e0, e1, e1, e0, 1); } };
    const bend = p => { const z = p[2]; return [p[0] + .22 * z * z * (z > 0 ? 1 : .3), p[1] - .15 * z * z * z, z]; }, S = 5, nd = (k, i) => bend([k & 1 ? w : -w, k & 2 ? w : -w, i / S * 2 - 1]);
    for (let k = 0; k < 4; k++) for (let i = 0; i < S; i++) if (!(i === S - 1 && r() < .5)) bar(nd(k, i), nd(k, i + 1), .018, i === 0 ? 1 : 0, i === S - 1 ? 1 : 0); for (let i = 0; i < S; i++) for (const [a, b] of [[0, 1], [1, 3], [3, 2], [2, 0]]) { if (r() < .85) bar(nd(a, i), nd(b, i), .012, 0, 0); if (r() < .75) bar(nd(a, i), nd(b, i + 1), .010, 0, i > 2 ? .6 : 0); } });
  const curl = seed => make((tri, quad) => { const S = 16, w = .11, L = []; for (let i = 0; i <= S; i++) { const u = i / S, a = u * (3.4 + seed % 3), R = .25 + .55 * u; L.push([[Math.cos(a) * R, Math.sin(a) * R, -w - .25 * u], [Math.cos(a) * R, Math.sin(a) * R, w * (1 - .6 * u) + .15 * u]]); } for (let i = 0; i < S; i++) { const e = i === 0 || i === S - 1 ? 1 : .35; quad(L[i][0], L[i + 1][0], L[i + 1][1], L[i][1], e, e, .7, .7, 1); quad(L[i][1], L[i + 1][1], L[i + 1][0], L[i][0], .7, .7, e, e, 1); } });
  return [plate(3, .8, .25), lump(5), beam(4), plate(11, .45, .55), truss(8), lump(77), curl(4), plate(29, 1.1, -.18)];
}

/* ═════════════════════════ module ═════════════════════════ */
const dyn = (fields, strip) => { // instance (or vertex) buffer of vec4 fields, refilled each frame
  const vao = gl.createVertexArray(), vb = gl.createBuffer(), st = fields * 16; gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, vb); for (let i = 0; i < fields; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, st, i * 16); if (!strip) gl.vertexAttribDivisor(i, 1); } gl.bindVertexArray(null);
  return { draw(a) { const n = a.length / (fields * 4); if (!n) return; gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(a), gl.DYNAMIC_DRAW); gl.bindVertexArray(vao); strip ? gl.drawArrays(gl.TRIANGLE_STRIP, 0, n) : gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n); gl.bindVertexArray(null); } }; };
fx.init = () => {
  gl = Film.gl; const p = (n, vs, fs) => Film.program('fx-' + n, vs, fs);
  P.expl = p('explosion', VOL_VS, EXPL_FS); P.plasma = p('plasma', VOL_VS, PLASMA_FS); P.fire = p('fire', VOL_VS, FIRE_FS); P.charge = p('charge', VOL_VS, CHARGE_FS); P.ups = p('upsample', null, UPS_FS);
  P.tube = p('tube', TUBE_VS, TUBE_FS); P.spark = p('spark', SPARK_VS, SPARK_FS); P.plume = p('plume', PLUME_VS, PLUME_FS); P.beam = p('beam', null, BEAM_FS); P.trail = p('trail', TRAIL_VS, TRAIL_FS); P.vent = p('vent', VENT_VS, VENT_FS); P.grain = p('grain', GRAIN_VS, GRAIN_FS); P.shock = p('shock', VOL_VS, SHOCK_FS); P.flash = p('flash', FLASH_VS, FLASH_FS); P.dust = p('dust', DUST_VS, SPARK_FS); P.debris = p('debris', DEBRIS_VS, DEBRIS_FS); P.debrisB = p('debris-blur', DEBRIS_VS, '#define BLUR\n' + DEBRIS_FS);
  // 64³ tileable, smooth 16-bit gradient noise (four independent channels, about ±0.8)
  const N = 64, t = Film.tex.fxWarp = Film.texture({ w: N, h: N, d: N, format: 'rgba16f', filter: 'linear', wrap: 'repeat' }), fb = gl.createFramebuffer();
  const W = p('bake-warp', null, `#include <hash>
  in vec2 vUv; out vec4 o; uniform float uZ;
  float pn(vec3 p,float n,float s){vec3 i=floor(p),f=p-i,u=f*f*f*(f*(f*6.-15.)+10.);
  #define H_(q) dot(hash33(mod(i+q,n)+s*31.)*2.-1.,f-q)
   return mix(mix(mix(H_(vec3(0,0,0)),H_(vec3(1,0,0)),u.x),mix(H_(vec3(0,1,0)),H_(vec3(1,1,0)),u.x),u.y),mix(mix(H_(vec3(0,0,1)),H_(vec3(1,0,1)),u.x),mix(H_(vec3(0,1,1)),H_(vec3(1,1,1)),u.x),u.y),u.z);}
  void main(){vec3 p=vec3(vUv,uZ);vec4 q;for(int k=0;k<4;k++){float s=float(k);q=vec4(q.yzw,(pn(p*4.,4.,s)+.5*pn(p*8.,8.,s+5.)+.25*pn(p*16.,16.,s+9.))*1.35);}o=q;}`);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, N, N); Film.state(); for (let z = 0; z < N; z++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, t.tex, 0, z); W.use({ uZ: (z + .5) / N }); Film.fsDraw(); }
  gl.deleteFramebuffer(fb); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  B.tube = dyn(4); B.plume = dyn(4); B.flash = dyn(3); B.trail = dyn(4, true); B.vent = dyn(3); B.grain = dyn(2); noSun = Film.texture({ w: 1, h: 1, format: 'depth32f', filter: 'linear', compare: true }); B.meshes = debrisMeshes();
};
// Radius (m) a bolt needs so that the discrete taps of the motion blur (post, or averaged sub-frames) overlap when the camera pans or rolls across it.
function smear(F, a, b, pix) {
  const c = F.cam, q = F.camPrev; if (!q) return 0; const m = V.lerp(a, b, .5), z = V.dot(m, c.fwd); if (z < 1) return 0; const m1 = V.add(m, V.sub(c.pos, q.pos)), z1 = V.dot(m1, q.fwd); if (z1 < 1 || V.dot(c.fwd, q.fwd) < .8) return 0;
  const dx = V.dot(m, c.right) / z - V.dot(m1, q.right) / z1, dy = V.dot(m, c.upv) / z - V.dot(m1, q.upv) / z1, d = V.sub(b, a); let ux = V.dot(d, c.right) * z - V.dot(m, c.right) * V.dot(d, c.fwd), uy = V.dot(d, c.upv) * z - V.dot(m, c.upv) * V.dot(d, c.fwd); const l = Math.hypot(ux, uy) || 1;
  const perp = Math.abs(dx * uy / l - dy * ux / l); return perp > .3 ? 0 : perp * z * .05;
}
// where a camera-relative point appears f·(sub-shutter) earlier, expressed in the current camera's frame
function lag(F, C, p, f) { const c = F.cam, d = V.sub(p, V.mul(C.uTailO, f)), m = (a, b) => V.lerp(a, b, f), x = V.dot(d, m(c.right, C.uTailR)), y = V.dot(d, m(c.upv, C.uTailU)), z = V.dot(d, m(c.fwd, C.uTailF)); return V.add(V.add(V.mul(c.right, x), V.mul(c.upv, y)), V.mul(c.fwd, z)); }
function sweepCount(F, C, a, b, w) { const m = V.lerp(a, b, .5), z = V.dot(m, F.cam.fwd); if (z < 1) return 1; const q = p => { const k = V.dot(p, F.cam.fwd); return k > .5 ? [V.dot(p, F.cam.right) / k, V.dot(p, F.cam.upv) / k] : null; }; let mx = 0; for (const p of [a, m, b]) { const u = q(p), v = q(lag(F, C, p, 1)); if (u && v) mx = Math.max(mx, Math.hypot(u[0] - v[0], u[1] - v[1])); } return clamp(Math.ceil(mx / Math.max(w / z * 1.2, C.uPix * 1.3)), 1, 12); }
const quadStrip = n => { gl.bindVertexArray(Film.emptyVAO); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n); gl.bindVertexArray(null); };
// half-/full-resolution target for the ray-marched volumes: colour+coverage, and coverage-weighted log depth
let vol = null;
const volTarget = (R, sc) => { const w = Math.ceil(R.W / sc), h = Math.ceil(R.H / sc); if (!vol || vol.w !== w || vol.h !== h) { vol && vol.free(); vol = Film.target({ w, h, colors: ['rgba16f', 'r16f'] }); } vol.sc = sc; return vol; };

/* point lights */
fx.collect = F => {
  const add = (pos, col, radius, src) => { if (col[0] + col[1] + col[2] > 0) F.lights.push({ pos, col, radius, src }); };
  for (const e of F.explosions) { const s = exState(e); if (!s) continue; const sd = seedInt(e.seed), R = Math.max(s.R, .4 * e.radius * 0), fl = 1 + .22 * Film.noise1(e.age * 13, sd) * smooth(0, .1, s.u), h = hotJS(e.kind === 1 ? 14000 : s.k.Tc(s.u)); const m = Math.max(h[0], h[1], h[2], 1e-3), I = s.k.light(s.u) * fl * R * R * 1.6;
    add(s.c, V.mul([h[0] / m, h[1] / m, h[2] / m], I), R * .5, e); }
  for (const f of F.flashes) add(f.pos, V.mul(hue(f.col), (f.power ?? 1) * f.size * f.size * 1.2), f.size * .5);
  for (const f of F.fires) { const S = clamp(f.strength ?? 1), sd = seedInt(f.seed), t = f.t ?? F.t; if (S > .02) add(V.mad(f.pos, V.norm(f.dir), f.size * .2), V.mul([1, .52, .21], S * f.size * f.size * 3.2 * (1 + .35 * Film.noise1(t * 9, sd))), f.size * .15); }
  for (const c of F.charges) { const p = clamp(c.power), rc = chargeRc(c) * c.radius, t = c.t ?? F.t, k = V.lerp(hue(c.col || [.5, .75, 1]), [1, 1, 1], .4); add(V.mad(c.pos, V.norm(c.dir || [0, 0, 1]), rc), V.mul(k, (8 + 260 * p * p) * rc * rc * 9 * (1 + .12 * Film.noise1(t * 11, 3))), rc); }
  for (const b of F.beams) { const d = V.norm(V.sub(b.b, b.a)), L = V.dist(b.a, b.b), k = V.lerp(hue(b.col), [1, 1, 1], .35), w = b.width; let z = 0; for (const s of [1.2, 6, 24]) { const seg = w * (s - z) * 1.6; z = s; if (w * s < L) add(V.mad(b.a, d, w * s * .8), V.mul(k, 30 * (b.power ?? 1) * w * seg), w * .6 + seg * .12); } }
};

const common = F => { const sh = (F.grade.shutter || .5) / 24, orb = F.planet.cam, broken = F.planet.detAge >= 0;
  const dt = F.sub === undefined ? sh : sh / Math.max(2, (F.subN || 8) * .62), c = F.cam, q0 = F.camPrev, q = q0 && V.dist(q0.pos, c.pos) < 400 && V.dot(q0.fwd, c.fwd) > .93 && V.dot(q0.upv, c.upv) > .9 ? q0 : null, k = dt / sh, tail = { uTailO: [0, 0, 0], uTailR: c.right, uTailU: c.upv, uTailF: c.fwd };
  if (q) { const d = V.mul(V.sub(q.pos, c.pos), k); if (V.len(d) < 400) tail.uTailO = d; if (F.sub !== undefined && V.dot(q.fwd, c.fwd) > .8) { tail.uTailR = V.norm(V.lerp(c.right, q.right, k)); tail.uTailU = V.norm(V.lerp(c.upv, q.upv, k)); tail.uTailF = V.norm(V.lerp(c.fwd, q.fwd, k)); } }   // single-sample frames: rotation blur is added by post
  return { ...tail, uPix: 2 * F.cam.tanHalf[1] / F.H, uPlanetSph: [-orb[0], -orb[1], -orb[2], F.planet.visible && !broken ? 1 : 0], uPR: Film.PLANET_R, uSubG: ((F.sub ?? 0) * .6180340 + (F.sub === undefined ? Math.floor(F.t * 60) : Math.round(F.t * 24)) * .7548777) % 1, uShut: dt, uNoise3D: Film.tex.noise3D, uWarp3D: Film.tex.fxWarp }; };
fx.prepare = F => { if (F.vents && F.vents.length) findSunMap(F); };
fx.drawOpaque = F => { if (F.debris.length) { Film.state({ depth: 'write' }); drawDebris(F, common(F), P.debris, false); } };
// does the beam end on the near side of the planet?
function beamHit(F, b, C) { if (!F.planet.visible) return false; const e = V.mul(rel(F, b.b), 1 / Film.PLANET_R), n = V.sub(e, C.uPlanetSph.slice(0, 3)), l = V.len(n); return l < 1.03 && l > .9 && V.dot(n, e) < 0; }
function drawDebris(F, C, prog, blur) {
  for (const d of F.debris) { const life = d.life || 4; if (!(d.age > 0) || d.age > life) continue; const c = rel(F, d.pos), vel = d.vel || [0, 0, 0], far = V.len(c) - (d.speed * 1.1 + V.len(vel)) * d.age, sz = d.size.length ? d.size : [d.size * .2, d.size]; if (sz[1] / Math.max(far, 1) / C.uPix < .35) continue;
    const n = Math.round(d.n * (F.q ? 1 : .5)), M = B.meshes.length, sub = F.sub !== undefined; let Kc = 1;   // single-sample frames get their motion blur from post
    if (blur) { const near = Math.max(far, 10), px = (V.len(V.add(V.mul(C.uTailO, 1 / C.uShut), vel)) + d.speed) * C.uShut / near / C.uPix + V.len(V.sub(C.uTailF, F.cam.fwd)) / C.uPix; if (px < 1.6) continue; Kc = clamp(Math.ceil(px / 3), 2, 20); }
    for (let i = 0; i < M; i++) { const k = Math.floor(n / M) + (i < n % M ? 1 : 0); if (!k) continue; prog.use(F.U, C, { uP: c, uVel: vel, uDir: V.norm(d.dir || [0, 1, 0]), uCone: Math.min(d.cone ?? Math.PI, Math.PI), uSpeed: d.speed, uAge: d.age, uHot: d.hot ?? 1, uVar: i, uSize: sz, uSeed: seedInt(d.seed), uK: Kc, uBlur: blur ? 1 : sub ? 0 : -1 }); B.meshes[i].draw(k * Kc); } }
}

fx.draw = (F, R) => {
  const U = F.U, C = common(F), pix = C.uPix, set = (P, ...u) => P.use(U, C, ...u);
  /* 1 ─ ray-marched volumes, back to front, into their own buffer */
  const vols = gatherVolumes(F); C.uHasVol = 0; C.uVol = Film.tex.black; C.uVolZ = Film.tex.black;
  if (vols.length) { const T = volTarget(R, F.q >= 2 ? 1 : 2); T.bind(); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); Film.state({ blend: 'premul' });
    for (const v of vols) { v.in = smooth(1.15, .75, v.d / v.B); const N = steps(F, v.px) * (F.q >= 2 ? 1 : mix(1, .66, v.in)), z = V.dot(v.r, F.cam.fwd), full = v.d < v.B * 1.15 || z < v.B * 1.05; v.U = Object.assign({ uC: v.r, uB: v.B, uFull: full ? 1 : 0, uN: N, uInvVp: [1 / T.w, 1 / T.h], uInside: v.in }, C); v.set(v, N); quadStrip(1); }
    R.fx.bind(); Film.state({ blend: 'premul' }); set(P.ups, { uVol: T.color[0], uScale: T.sc, uSoft: Math.max(...vols.map(v => smooth(2.6, 1.4, v.d / v.B))) }); Film.fsDraw(); C.uHasVol = 1; C.uVol = T.color[0]; C.uVolZ = T.color[1]; }
  R.fx.bind();
  if (F.debris.length && F.sub !== undefined) { Film.state({ blend: 'premul' }); drawDebris(F, C, P.debrisB, true); }
  /* 2 ─ trails */
  if (F.trails.length) { Film.state({ blend: 'premul' }); set(P.trail); B.trail.draw(buildTrails(F)); }
  if (F.vents && F.vents.length) drawVents(F, C, set);
  Film.state({ blend: 'add' });
  /* 3 ─ engine plumes */
  if (F.plumes.length) { const a = []; for (const p of F.plumes) { if (!(p.power > .003) || !(p.r > 0)) continue; const c = rel(F, p.p), z = V.dot(c, F.cam.fwd), hu = hue(p.col); if (z < -p.len * 1.5 - p.r) continue; const s = hash(Math.round(p.r * 977 + p.len * 13), 3), pw = p.power, k = Math.pow(pw, .7) * PLUME_GAIN; a.push(...c, p.r, ...V.norm(p.d), Math.max(p.len * (.45 + .55 * pw), p.r * 2), hu[0] ** 1.35 * k, hu[1] ** 1.35 * k, hu[2] ** 1.35 * k, 1, 9 + 6 * s, s * 7.3, 0, 0); } set(P.plume, { uN: F.q >= 2 ? 40 : F.q >= 1 ? 22 : 10 }); B.plume.draw(a); }
  /* 4 ─ superweapon beam */
  for (const b of F.beams) { if (!((b.power ?? 1) > .002)) continue; const L = V.dist(b.a, b.b); if (!(L >= 1)) continue; const d = V.mul(V.sub(b.b, b.a), 1 / L), e1 = V.norm(V.cross(Math.abs(d[1]) < .9 ? [0, 1, 0] : [1, 0, 0], d)); set(P.beam, { uA: rel(F, b.a), uDirB: d, uE1: e1, uL: L, uW: b.width, uCol: hue(b.col), uPow: b.power ?? 1, uHit: beamHit(F, b, C) ? 1 : 0, uT: (b.t ?? F.t) % 500, uN: F.q >= 2 ? 72 : F.q >= 1 ? 44 : 18 }); Film.fsDraw(); }
  /* 5 ─ bolts and arcs */
  const tubes = []; for (const b of F.bolts) { const w = b.width * .5, m = Math.max(...b.col); if (!(V.dist(b.a, b.b) >= .5)) continue; let A = rel(F, b.a); const Z = rel(F, b.b), blur = F.sub !== undefined, sm = blur ? 0 : smear(F, A, Z, pix), L = V.dist(A, Z), L2 = Math.min(Math.max(L, sm * 90), L * 4), q0 = Math.max(1, sm / (w * .26)), q = q0 * Math.pow(q0, .25) * L2 / L; if (L2 > L) A = V.lerp(Z, A, L2 / L);
    // sub-frame rendering: sweep the bolt across the slice of shutter this sub-frame stands for, so a rolling camera smears it instead of stacking copies
    const n = blur ? sweepCount(F, C, A, Z, w * .5) : 1; for (let i = 0; i < n; i++) { const f = (i + .5) / n - .5, a = n > 1 ? lag(F, C, A, f) : A, z = n > 1 ? lag(F, C, Z, f) : Z; tubes.push(...a, w * .26 * q0, ...z, 1, ...b.col.map(x => x * 1.5 / (q * n)), .85, Math.max(9 / q0, 1.8), 3.2, .20, (V.len(b.a) * .37) % 1); } }
  for (const c of F.charges) { chargeArcs(F, c, tubes); chargeStreams(F, c, tubes); }
  if (tubes.length) { set(P.tube); B.tube.draw(tubes); }
  /* 6 ─ sparks (and the particle streams of a charging emitter) */
  const sparks = [...F.sparks]; for (const f of F.fires) { const S = clamp(f.strength ?? 1); if (S > .05) sparks.push({ pos: f.pos, dir: f.dir, cone: .42, n: Math.round(26 * S), speed: f.size * 2.4, size: Math.max(.05, f.size * .006), age: f.t ?? F.t, life: .9, seed: (f.seed || 0) + 11, temp: 2700, loop: 1 }); }
  for (const s of sparks) { const life = s.life || 2; if (!s.loop && (!(s.age > 0) || s.age > life)) continue; const c = rel(F, s.pos), reach = (s.speed + V.len(s.vel || [0, 0, 0])) * Math.min(s.age, life); if (V.dot(c, F.cam.fwd) < -reach) continue;
    const px = Math.max(reach, s.size) / Math.max(V.len(c), 1) / pix; if (px < .7) continue; const n = Math.round(s.n * (F.q >= 2 ? 6 : F.q ? 4 : 1.4) * clamp(px / 25, .15, 1));
    set(P.spark, { uP: c, uVel: s.vel || [0, 0, 0], uDir: V.norm(s.dir || [0, 1, 0]), uCone: Math.min(s.cone ?? Math.PI, Math.PI), uSpeed: s.speed, uSize: s.size, uAge: s.age, uLife: life, uTemp: s.temp || 3000, uLoop: s.loop ? 1 : 0, uMode: 0, uGainS: 1300, uTint: s.tint || [1, 1, 1], uSeed: seedInt(s.seed) }); quadStrip(n); }
  for (const e of F.explosions) { const s = exState(e); if (!s || e.kind === 1) continue; const c = rel(F, s.c), px = e.radius / Math.max(V.len(c), 1) / pix; if (px < 9 || V.dot(c, F.cam.fwd) < -e.radius * 3) continue; const dir = hullDir(F, e), big = e.kind === 2 ? smooth(200, 400, e.radius) : 0;   // live frames: post smears the picture with the camera shake, so the fragments' own streaks stay short
    set(P.spark, { uP: c, uVel: [0, 0, 0], uDir: V.norm(dir || [0, 1, 0]), uCone: dir ? 1.25 : Math.PI, uSpeed: 1, uSize: e.radius * .0055 * mix(1, .4, big), uBig: big, uShut: C.uShut * (F.sub === undefined ? mix(1, .25, big) : 1), uAge: e.age, uLife: (e.life || 4) * .62, uTemp: e.kind === 2 ? 4600 : 3700, uLoop: 0, uMode: 2, uRad: e.radius, uPow: 1, uGainS: 420, uTint: [1, 1, 1], uSeed: seedInt(e.seed) + 77 }); quadStrip(Math.round((e.kind === 2 ? mix(170, 1100, big) : 80) * clamp(px / 60, .3, 1) * (F.q ? 1 : .5))); }
  for (const c of F.charges) { if (!(c.power > .01)) continue; const k = c.radius, h = V.lerp(hue(c.col || [.5, .75, 1]), [1, 1, 1], .25); set(P.spark, { uP: rel(F, c.pos), uShut: .045, uVel: [0, 0, 0], uDir: V.norm(c.dir || [0, 0, 1]), uCone: 1, uSpeed: 1, uSize: k * .0040, uAge: c.t ?? F.t, uLife: 1.25 - .5 * clamp(c.power), uTemp: 6500, uLoop: 1, uMode: 1, uRad: k, uPow: clamp(c.power), uGainS: 42, uTint: h, uSeed: seedInt(c.seed || 3) }); quadStrip(Math.round((F.q >= 2 ? 5200 : F.q ? 3200 : 1200) * (.35 + .65 * c.power))); }
  /* 7 ─ shocks, flashes, distant pops, dust */
  for (const s of F.shocks) { const u = s.age / (s.life || 1); if (!(u >= 0) || u >= 1) continue; const r = s.radius * (1 - Math.pow(1 - u, 1.7)) + s.radius * .02, c = rel(F, s.pos), d = V.len(c), z = V.dot(c, F.cam.fwd); if (z < -r) continue; set(P.shock, { uC: c, uB: r * 1.02, uFull: d < r * 1.15 || z < r * 1.05 ? 1 : 0, uR: r, uTh: Math.max(s.normal ? .018 + .035 * u : .009 + .02 * u, Math.min(1.5 * s.radius * 1.7 * Math.pow(1 - u, .7) / (s.life || 1) * C.uShut / r, .5)), uRing: s.normal ? 1 : 0, uNrm: V.norm(s.normal || [0, 1, 0]), uCol: s.col || [.6, .8, 1], uI: (s.power ?? 1) * (s.normal ? 8 : 5) * Math.pow(1 - u, 2.6), uSd: hash(seedInt(s.seed || s.radius), 2) }); quadStrip(1); }
  const fl = []; for (const f of F.flashes) if (f.power > .01) fl.push(...rel(F, f.pos), f.size * .42, ...V.mul(hue(f.col), f.power), hash(Math.floor(f.size * 131 + V.len(f.pos) * 7) | 0, 1), ...muzzleDir(F, f));
  for (const e of F.explosions) { const s = exState(e); if (!s) continue; const c = rel(F, s.c), px = s.R / Math.max(V.len(c), 1) / pix; if (px < 1.6) { const h = hue(hotJS(e.kind === 1 ? 14000 : s.k.Tc(s.u))); fl.push(...c, s.R * .7, ...V.mul(h, s.k.light(s.u) * .5 * smooth(1.6, .9, px)), .3, 0, 0, 0, 0); } }
  if (fl.length) { set(P.flash); B.flash.draw(fl); }
  if (F.dust && F.dust.amount > .005) drawDust(F, C, set);
  Film.state(); gl.activeTexture(gl.TEXTURE0);
};
// Direction of a muzzle flash: f.dir if given, else that of the bolt that has just left this spot (→ [x,y,z,1]; all zero = an undirected flash)
function muzzleDir(F, f) { if (f.dir) return [...V.norm(f.dir), 1]; let best = [0, 0, 0, 0], bd = .4 * f.size; const h = hue(f.col);
  for (const b of F.bolts) { const g = hue(b.col); if (Math.abs(g[0] - h[0]) + Math.abs(g[2] - h[2]) > .2) continue; const d = V.norm(V.sub(b.b, b.a)), r = V.sub(b.b, f.pos), l = V.dot(r, d); if (l < -f.size * .5 || l > 1500) continue; const m = V.len(V.mad(r, d, -l)); if (m < bd) { bd = m; best = [...d, 1]; } } return best; }
const PLUME_GAIN = 25;                              // peak radiance of the exhaust just behind the nozzle; ships only supply the hue
function drawDust(F, C, set) { const box = 90, v = F.dust.vel || [0, 0, 0], w = V.sub(F.cam.pos, V.mul(v, F.t)); set(P.dust, { uWrap: w.map(x => ((x / box) % 1 + 1) % 1), uMove: V.mul(v, C.uShut), uBox: box, uAmt: Math.min(F.dust.amount, 1.5) }); quadStrip(Math.round(900 * clamp(F.dust.amount, .1, 1.5) * (F.q >= 2 ? 1.5 : 1))); }
function buildTrails(F) { const a = []; for (const t of F.trails) { const n = t.pts.length; if (n < 2) continue; const dt = t.dt || .05; let s = 0; const sd = hash(seedInt(t.seed || Math.round(t.width * 97)), 4), col = t.col || [1, 1, 1], tmax = Math.max((t.age0 || 0) + n * dt, .01);
    for (let i = 0; i < n; i++) { const p = t.pts[i], T = V.norm(V.sub(t.pts[Math.max(i - 1, 0)], t.pts[Math.min(i + 1, n - 1)])), age = (t.age0 || 0) + i * dt, w = t.width * (.35 + 1.1 * Math.sqrt(age) + .5 * age), fade = smooth(0, .06, i / n) * Math.pow(1 - age / tmax, 1.3) / (1 + age * .8), c = rel(F, p); if (i) s += V.dist(p, t.pts[i - 1]);
      const vert = side => a.push(...c, side, ...T, age, ...col, t.heat || 0, w, s, sd, fade); if (i === 0 && a.length) { a.push(...a.slice(-16)); vert(-1); } vert(-1); vert(1); } } return a; }
// Plasma drawn from the projector heads into the focus. c.from = [[x,y,z]…] (world); without it the arm tips of an unfolded worldbreaker standing at c.pos are used.
function chargeStreams(F, c, out) {
  const p = clamp(c.power); if (p < .12) return; let H = c.from; if (!H) { const S = Film.ships, w = S && F.ships.find(s => s.type === 'worldbreaker' && (s.open ?? 0) > .97 && S.spec.worldbreaker?.emitter && V.dist(S.toWorld(s, S.spec.worldbreaker.emitter), c.pos) < c.radius * 2); if (!w) return; H = []; for (let i = 0; i < 8; i++) { const a = i / 8 * TAU; H.push(S.toWorld(w, [-Math.sin(a) * 2164, Math.cos(a) * 2164, 2696])); } }
  const t = c.t ?? F.t, sd = seedInt(c.seed || 3), col = hue(c.col || [.5, .75, 1]), rc = chargeRc(c) * c.radius, on = smooth(.12, .75, p), N = F.q ? 72 : 30;
  H.forEach((h, i) => { const D = V.sub(c.pos, h), L = V.len(D), d = V.mul(D, 1 / L), e = V.norm(V.cross(d, Math.abs(d[1]) < .9 ? [0, 1, 0] : [1, 0, 0])), g = V.cross(d, e), n1 = (x, k) => Film.noise1(x, sd + i * 13 + k), fl = on * (.55 + .45 * n1(t * 7, 5)) * (1 - .6 * smooth(.2, .8, n1(t * 1.7, 6)));
    for (let s = 0; s < 2; s++) { const at = x => { const w = Math.sin(x * Math.PI) ** .6 * L, k = s * 31, sl = .0045, hf = .0030 * (1 + s), A = sl * n1(x * 5 - t * 2.1, 1) + hf * n1(x * 23 - t * 13, 11 + k) + .0016 * n1(x * 71 - t * 31, 13 + k), Bn = sl * n1(x * 5 - t * 2.1, 2) + hf * n1(x * 23 - t * 13, 12 + k) + .0016 * n1(x * 71 - t * 31, 14 + k); return rel(F, V.add(V.mad(h, d, (L - rc * .5) * x), V.add(V.mul(e, w * A), V.mul(g, w * Bn)))); };
      let a = at(0); for (let k = 1; k <= N; k++) { const x = k / N, b = at(x), q = n1(x * 13 - t * 9, 3 + s), r = n1(x * 43 - t * 21, 4 + s), I = fl * (s ? .35 : 1) * (.05 + 1.7 * Math.pow(clamp(.5 + .6 * q), 4) + .5 * clamp(r) ** 2) * (.30 + 1.7 * x * x) * smooth(0, .04, x); out.push(...a, c.radius * (s ? .0022 : .0034 + .006 * (1 - x) ** 2), ...b, 0, ...V.mul(col, 26 * I), .45, 11, 3, .16, 0); a = b; } } });
}
// Lightning: midpoint-displaced strokes that jump from the emitter rim to the core, each living a tenth of a second or so.
function chargeArcs(F, c, out) {
  const p = clamp(c.power); if (p < .04) return; const t = c.t ?? F.t, sd = seedInt(c.seed || 3), q = Q.look(c.dir || [0, 0, 1], Math.abs((c.dir || [0, 0, 1])[1]) > .95 ? [1, 0, 0] : [0, 1, 0]), n = Math.round(3 + 8 * p), rc = chargeRc(c) * c.radius, col = hue(c.col || [.5, .75, 1]);
  for (let i = 0; i < n; i++) { const rate = 6 + 5 * hash(sd + i, 1), k = t * rate + hash(sd + i, 2) * 9, j = Math.floor(k), f = k - j, h = m => hash(sd + i * 77 + j * 1013, m); if (h(0) > .35 + .6 * p) continue;
    const br = Math.pow(1 - f, 1.6) * (.6 + .4 * hash(j * 31 + i, Math.floor(f * 5))) * (.4 + p), a = h(1) * TAU, R = c.radius * (1.02 + .12 * h(2)), A = [Math.cos(a) * R, Math.sin(a) * R, (h(3) - .5) * .25 * R], a2 = a + (h(4) - .5) * 1.7, Bq = [Math.cos(a2) * rc * .7, Math.sin(a2) * rc * .7, (h(5) - .5) * rc]; let pts = [A, Bq], amp = .20 * c.radius;
    for (let l = 0; l < 5; l++) { const o = [pts[0]]; for (let m = 1; m < pts.length; m++) { const mp = V.lerp(pts[m - 1], pts[m], .5), w = z => (hash(sd + i * 77 + j * 1013 + l * 131 + m * 17, z) - .5) * amp + (l > 2 ? (hash(i * 7 + m, Math.floor(t * 47) + l) - .5) * amp * .5 : 0); o.push(V.add(mp, [w(11), w(12), w(13) * .6]), pts[m]); } pts = o; amp *= .52; }
    const W = pts.map(x => rel(F, V.add(c.pos, Q.rot(q, x)))), wd = c.radius * .0011 * (.5 + 1.1 * h(6)), g = 105 * br;
    const seg = (x, y, w, g) => out.push(...x, w, ...y, 0, ...V.mul(col, g), .7, 11, 4, .05, 0);
    for (let m = 1; m < W.length; m++) { const v = m / W.length, gl_ = g * (.22 + .78 * v * v) * (.55 + .9 * hash(sd + i * 5 + j, 90 + (m >> 1))); seg(W[m - 1], W[m], wd * (.45 + .75 * v), gl_); if (hash(sd + i + j * 7, 40 + m) < .13) { let x = W[m]; const dir = V.norm(V.add(V.sub(W[m], W[m - 1]), V.mul([hash(m, 1 + j) - .5, hash(m, 2 + j) - .5, hash(m, 3 + j) - .5], c.radius * .05))); for (let b = 0; b < 4; b++) { const y = V.add(V.mad(x, dir, c.radius * .035), V.mul([hash(m + b, 4 + j) - .5, hash(m + b, 5 + j) - .5, hash(m + b, 6 + j) - .5], c.radius * .035)); seg(x, y, wd * .5, g * .4 * (1 - b / 4)); x = y; } } } }
}
})();
