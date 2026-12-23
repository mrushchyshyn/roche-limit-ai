// post.js — everything between scene-linear HDR and the audience: camera, lens and film stock.
//   P.ao(F, target)      ambient occlusion multiplied into the resolved scene colour (before transparent fx)
//   P.draw(F, src, out)  motion blur → depth of field → glare (bloom) → flare (ghosts, starburst, streaks, dirt) → grade → tone curve → edge AA → grain + dither
// Stateless: every lens artefact is derived from the picture itself, so it obeys occlusion and works for any source.
(function () {
'use strict';
const Film = globalThis.Film, { V, Q } = Film; let gl;
const P = Film.post = {};
const S = {};                    // shader programs
let W = 0, H = 0, T = {}, uMap, uUnmap;        // render targets for the current size
const REF_H = 804;               // pixel constants below are quoted for an 804-line picture and scale with it

/* ───────────────────────── tone curve ─────────────────────────
   Sigmoid in log2 exposure around mid grey (0.57 → 46 % code value) with separate toe and shoulder, evaluated per channel in a slightly
   desaturated, rotated RGB so that hot orange walks orange → yellow → white and blue goes straight to white. The two matrices were fitted
   numerically (OKLab hue drift over 11 stops for ten test colours); TONE_OUT undoes most of the desaturation at mid level. */
Film.glsl.tone = `
const mat3 TONE_IN = mat3(0.759722,0.024971,0.016089, 0.184245,0.959011,0.127261, 0.056034,0.016018,0.856649);
const mat3 TONE_OUT= mat3(1.062045,-0.092218,-0.071555, -0.007416,1.073828,-0.008210, -0.054629,0.018390,1.079764);
vec3 toneCurve(vec3 x){ vec3 s=clamp(log2(max(x,vec3(1e-7))/.57),-12.,7.);
  vec3 a=max(s,0.)*(.235/.543652), b=max(-s,0.)*(.235/.471381);
  return .46+.543652*a/pow(1.+pow(a,vec3(3.4)),vec3(1./3.4))-.471381*b/pow(1.+pow(b,vec3(1.75)),vec3(1./1.75)); }
vec3 toneMap(vec3 c){ return clamp(TONE_OUT*toneCurve(max(TONE_IN*c,vec3(0.))),0.,1.); } // scene linear (Rec.709) → display code value`;

Film.glsl.postLib = `
#define LUMA vec3(.2126,.7152,.0722)
// NaN / negative → 0, Inf → large finite: nothing downstream may ever see a bad value
vec3 san(vec3 c){ return min(vec3(c.r>=0.?c.r:0.,c.g>=0.?c.g:0.,c.b>=0.?c.b:0.),vec3(40000.)); }
float inFrame(vec2 uv){ vec2 a=step(vec2(0.),uv)*step(uv,vec2(1.)); return a.x*a.y; }
// share of a pixel's light that the glass scatters: small for ordinary surfaces (clean, contrasty picture), full for real light sources (eased off for the sun disc, which has energy to spare)
float scatter(float L){ return mix(.13,1.,L/(L+12.))/(1.+L/24000.); }`;

const VS_ID = `out vec2 vUv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); vUv=p; gl_Position=vec4(p*2.-1.,0.,1.); }`;

/* ───────────────────────── lens description ───────────────────────── */
// share of glare energy per octave of radius (≈1/r² skirt), per channel; red spreads a touch wider in the middle octaves (film halation)
const GLARE = [[0.72, 0.78, 0.84], [0.86, 0.88, 0.90], [1.04, 0.95, 0.91], [1.16, 1.04, 0.98], [1.12, 1.08, 1.05], [0.95, 0.97, 0.99], [0.72, 0.76, 0.80], [0.52, 0.56, 0.60]];
const GLARE_SUM = [0, 1, 2].map(c => GLARE.reduce((s, w) => s + w[c], 0)), GW = GLARE.map(w => w.map((x, c) => x / GLARE_SUM[c]));
// internal reflections: position along the line source → lens centre (k), radius (of picture height), radiance for a sun-strength source, edge softness, coating colour
const GHOSTS = [
  [-0.22, 0.020, 0.220, 0.30, [0.62, 0.80, 1.00]], [-0.47, 0.052, 0.110, 0.16, [0.95, 0.72, 0.42]], [-0.71, 0.034, 0.090, 0.22, [0.50, 0.85, 0.62]],
  [-1.12, 0.128, 0.042, 0.13, [0.45, 0.72, 0.80]], [-1.58, 0.235, 0.020, 0.20, [0.80, 0.55, 0.42]], [0.42, 0.028, 0.120, 0.28, [0.90, 0.62, 0.70]], [0.63, 0.085, 0.045, 0.14, [0.55, 0.78, 0.60]]];

P.init = () => { gl = Film.gl;
  const prog = (n, fs, def, vs) => S[n] = Film.program('post-' + n, vs || VS_ID, fs, def);
  /* ── glare pyramid ── */
  const DOWN = `#include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform vec2 uPx; uniform float uExp; uniform vec4 uMap; // uMap: pyramid uv → picture uv
  vec3 tap(float x,float y){ vec2 uv=vUv*uMap.xy+uMap.zw+vec2(x,y)*uPx; vec3 c=san(textureLod(uTex,uv,0.).rgb)*inFrame(uv);
  #ifdef FIRST
    c*=uExp; c*=scatter(dot(c,LUMA));
  #endif
    return c; }
  // The first reduction averages four-pixel blocks with a soft inverse-luminance weight so that a lone hot pixel cannot make the glare flicker
  vec4 box(vec3 a,vec3 b,vec3 c,vec3 d,float w){ vec3 m=(a+b+c+d)*.25;
  #ifdef FIRST
    w/=1.+dot(m,LUMA)*.0025;
  #endif
    return vec4(m*w,w); }
  void main(){ vec3 a=tap(-2.,-2.),b=tap(0.,-2.),c=tap(2.,-2.),d=tap(-1.,-1.),e=tap(1.,-1.),f=tap(-2.,0.),g=tap(0.,0.),h=tap(2.,0.),i=tap(-1.,1.),j=tap(1.,1.),k=tap(-2.,2.),l=tap(0.,2.),m=tap(2.,2.);
    vec4 s=box(d,e,i,j,.5)+box(a,b,f,g,.125)+box(b,c,g,h,.125)+box(f,g,k,l,.125)+box(g,h,l,m,.125); o=vec4(s.rgb/s.a,1.); }`;
  prog('down0', DOWN, { FIRST: 1 }); prog('down', DOWN);
  prog('up', `#include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform vec2 uPx; uniform vec3 uGain;
  vec3 t(float x,float y){ return textureLod(uTex,vUv+vec2(x,y)*uPx,0.).rgb; }
  void main(){ o=vec4(uGain*(t(0.,0.)*4.+(t(-1.,0.)+t(1.,0.)+t(0.,-1.)+t(0.,1.))*2.+t(-1.,-1.)+t(1.,-1.)+t(-1.,1.)+t(1.,1.))/16.,1.); }`);

  /* ── flare sources: a coarse grid of cells, each holding the flux, centroid and compactness of the extreme light inside it ── */
  prog('cellA', `#include <postLib>
  in vec2 vUv; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform sampler2D uTex; uniform vec4 uMap;
  void main(){ ivec2 b=ivec2(gl_FragCoord.xy)*8, sz=textureSize(uTex,0); vec3 c=vec3(0.); vec4 m=vec4(0.);
    for(int i=0;i<64;i++){ ivec2 p=b+ivec2(i&7,i>>3); if(p.x>=sz.x||p.y>=sz.y) continue; vec3 t=texelFetch(uTex,p,0).rgb; float L=dot(t,LUMA),w=L*L/(L+900.); w=max(w-2.,0.); c+=t*(w/max(L,1e-3)); vec2 uv=(vec2(p)+.5)/vec2(sz)*uMap.xy+uMap.zw; m+=vec4(uv*w,w,w*w); }
    o0=vec4(c,1.); o1=m; }`);
  prog('cellB', `in vec2 vUv; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform sampler2D uA,uB; uniform ivec2 uStep;
  void main(){ ivec2 b=ivec2(gl_FragCoord.xy)*uStep, sz=textureSize(uA,0); o0=vec4(0.); o1=vec4(0.);
    for(int i=0;i<1024;i++){ if(i>=uStep.x*uStep.y) break; ivec2 p=b+ivec2(i%uStep.x,i/uStep.x); if(p.x>=sz.x||p.y>=sz.y) continue; o0+=texelFetch(uA,p,0); o1+=texelFetch(uB,p,0); } }`);
  // One quad per (cell × lens element). Flux is in half-res texel·radiance; uFlux converts to 804-line pixels so the look does not depend on resolution.
  const CELL = `uniform sampler2D uCell0,uCell1,uSum; uniform ivec2 uCells; uniform vec2 uRes; uniform float uFlux;
  // returns false if the cell holds nothing worth drawing. col = flux·colour, compressed so that a screen-filling fireball does not flare a hundred times harder than the sun
  bool cell(int id,out vec3 col,out vec2 c,out float point){ ivec2 p=ivec2(id%uCells.x,id/uCells.x); vec4 m=texelFetch(uCell1,p,0); col=vec3(0.); c=vec2(0.); point=0.; if(!(m.z>1.)) return false;
    float tot=texelFetch(uSum,ivec2(0),0).z*uFlux; c=m.xy/m.z; col=texelFetch(uCell0,p,0).rgb*uFlux/(1.+tot/2.5e6); point=1./(1.+pow(m.z*m.z/max(m.w,1e-6)*uFlux/420.,2.)); return m.z*uFlux>2e3; }`;
  prog('ghost', `in vec2 vP; flat in vec3 vCol; flat in vec4 vG; flat in vec2 vAx; out vec4 o;
  // rounded seven-blade iris, slightly brighter towards the rim, with the off-axis cat's-eye cut by the lens barrel
  float iris(vec2 p){ float a=atan(p.y,p.x)+.31,s=.8975979,q=mod(a,s)-s*.5,r=length(p),d=mix(r,r*cos(q)/.9009689*.985,.45); float e=1.-smoothstep(1.-vG.w,1.,d);
    float cut=length(p-vAx*vG.z); e*=1.-smoothstep(1.12-vG.w,1.12,cut); return e*(.62+.38*d*d+.05*sin(d*19.+vG.x*7.)); }
  void main(){ vec2 p=vP*1.12; o=vec4(vCol*vec3(iris(p*.985+vAx*.014),iris(p),iris(p*1.018-vAx*.018)),0.); }`, {}, CELL + `
  uniform vec4 uGh[${GHOSTS.length}]; uniform vec3 uGhCol[${GHOSTS.length}]; out vec2 vP; flat out vec3 vCol; flat out vec4 vG; flat out vec2 vAx;
  void main(){ int n=${GHOSTS.length}, g=gl_InstanceID%n; vec2 q=vec2(ivec2((0x1A>>gl_VertexID)&1,(0x34>>gl_VertexID)&1))*2.-1.; vP=q; vec3 col; vec2 c; float pt; gl_Position=vec4(2.,2.,2.,1.); vCol=vec3(0.); vG=vec4(0.); vAx=vec2(0.);
    if(!cell(gl_InstanceID/n,col,c,pt)) return; vec4 G=uGh[g]; vec2 asp=vec2(uRes.x/uRes.y,1.), d=(c-.5)*asp; float off=length(d);
    vec2 e=min(c,1.-c)*asp; col*=smoothstep(0.,.10,min(e.x,e.y));                       // fade out while the source leaves the picture
    vec2 pos=d*G.x; float R=G.y; vG=vec4(float(g),off,min(off*.55,.6)*sign(G.x),G.w); vAx=off>1e-4?d/off:vec2(0.);
    vCol=col*uGhCol[g]*G.z*1.5e-6*smoothstep(0.,.12,off); if(dot(vCol,vec3(1.))<2e-4) return;
    gl_Position=vec4((pos+q*R*1.12)/asp*2.,0.,1.); }`);
  prog('burst', `#include <hash>
  in vec2 vP; flat in vec3 vCol; flat in float vR; out vec4 o; const float N=14.;
  float ray(float a,float f,float sd){ float x=a*f,i=floor(x),u=x-i; u=u*u*(3.-2.*u); return mix(hash12(vec2(mod(i,f),sd)),hash12(vec2(mod(i+1.,f),sd)),u); }
  void main(){ float r=length(vP)+.001, a=atan(vP.y,vP.x)/6.2831853+.5; float x=a*N+.18, id=mod(floor(x),N), d=abs(fract(x)-.5)/N*6.2831853;
    // diffraction spikes from the iris blades: constant pixel width, uneven lengths
    float perp=r*sin(min(d,1.5)), w=1.15+r*.007, len=.35+.65*hash12(vec2(id,3.)); float sp=exp(-perp*perp/(w*w))*len;
    float fine=pow(ray(a,97.,1.),3.)*.55+pow(ray(a,233.,2.),4.)*.6;                          // micro-scratches: thin irregular rays
    float edge=smoothstep(vR,vR*.12,r); vec3 disp=mix(vec3(1.),vec3(1.12,.98,.86),smoothstep(30.,220.,r));
    vec3 c=vCol*(sp*1.6/(1.+pow(r/9.,1.75))+fine*.55/(1.+pow(r/8.,2.05)))*edge*disp; o=vec4(c,0.); }`, {}, CELL + `
  out vec2 vP; flat out vec3 vCol; flat out float vR; void main(){ vec2 q=vec2(ivec2((0x1A>>gl_VertexID)&1,(0x34>>gl_VertexID)&1))*2.-1.; vec3 col; vec2 c; float pt; gl_Position=vec4(2.,2.,2.,1.); vP=vec2(0.); vCol=vec3(0.); vR=1.;
    if(!cell(gl_InstanceID,col,c,pt)) return; vCol=col*pt*1.35e-5; float v=dot(vCol,vec3(.333)); if(v<.02) return; vR=min(9.*pow(900.*v,.57),360.); float R=vR/${REF_H}.; vP=q*vR; gl_Position=vec4((c+q*R*vec2(uRes.y/uRes.x,1.))*2.-1.,0.,1.); }`);
  /* ── anamorphic streak: a pyramid that only shrinks horizontally ── */
  prog('streak0', `#include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform vec2 uPx; uniform vec4 uUnmap; void main(){ vec3 s=vec3(0.); for(int i=-1;i<=1;i++){ vec3 c=textureLod(uTex,vUv*uUnmap.xy+uUnmap.zw+vec2(float(i),0.)*uPx,0.).rgb; float L=dot(c,LUMA); s+=c*(max(L-60.,0.)/(L+2200.))*.011*(i==0?.5:.25); } o=vec4(s,1.); }`);
  prog('streakD', `#include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform vec2 uPx; vec3 t(float x){ vec2 uv=vUv+vec2(x,0.)*uPx; return textureLod(uTex,uv,0.).rgb*inFrame(uv); }
  void main(){ o=vec4(t(0.)*.375+(t(-1.)+t(1.))*.25+(t(-2.)+t(2.))*.0625,1.); }`);
  prog('streakU', `#include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform vec2 uPx; uniform vec3 uGain; vec3 t(float x){ vec2 uv=vUv+vec2(x,0.)*uPx; return textureLod(uTex,uv,0.).rgb*inFrame(uv); }
  void main(){ o=vec4(uGain*(t(0.)*.375+(t(-.75)+t(.75))*.25+(t(-1.5)+t(1.5))*.0625),1.); }`);

  /* ── ambient occlusion (GTAO, half resolution) ── */
  Film.glsl.postDepth = `
  uniform sampler2D uDepth; uniform vec2 uNearFar,uTanHalf,uJitter;
  // window depth → distance along the view axis; written with (1−d) so that far ships keep their precision
  float lin(float d){ return uNearFar.x*uNearFar.y/(uNearFar.x+(1.-d)*(uNearFar.y-uNearFar.x)); }
  vec3 vpos(vec2 uv,float D){ return vec3((uv*2.-1.-uJitter)*uTanHalf*D,D); }`;
  prog('ao', `#include <postDepth>
  #include <hash>
  in vec2 vUv; out vec4 o; uniform vec2 uFull; uniform float uSub; uniform float uPix; // uPix: full-res pixels per unit of (metres / metres distance)
  uniform int uSL,uST;
  float dz(ivec2 p){ return lin(texelFetch(uDepth,clamp(p,ivec2(0),ivec2(uFull)-1),0).r); }
  void main(){ ivec2 ip=ivec2(gl_FragCoord.xy)*2; float d0=texelFetch(uDepth,ip,0).r; if(d0>=1.){ o=vec4(1.,60000.,0.,1.); return; }
    float D=lin(d0); vec2 px=1./uFull, uv=(vec2(ip)+.5)*px; vec3 C=vpos(uv,D);
    float r=clamp(D*.055,.6,28.), rp=r/D*uPix, vis=smoothstep(1.5,6.,rp);                    // radius in metres and in full-res pixels; details below a few pixels fade out
    if(vis<=0.){ o=vec4(1.,min(D,60000.),0.,1.); return; }
    // face normal from the flatter neighbour on each axis
    float l=dz(ip-ivec2(2,0)),R=dz(ip+ivec2(2,0)),b=dz(ip-ivec2(0,2)),t=dz(ip+ivec2(0,2)), l2=dz(ip-ivec2(4,0)),R2=dz(ip+ivec2(4,0)),b2=dz(ip-ivec2(0,4)),t2=dz(ip+ivec2(0,4));
    vec2 ex=vec2(2.*px.x,0.), ey=vec2(0.,2.*px.y);
    vec3 dx=abs(2.*l-l2-D)<abs(2.*R-R2-D)?C-vpos(uv-ex,l):vpos(uv+ex,R)-C, dy=abs(2.*b-b2-D)<abs(2.*t-t2-D)?C-vpos(uv-ey,b):vpos(uv+ey,t)-C;
    vec3 N=normalize(cross(dy,dx)+vec3(0.,0.,-1e-12)); vec3 Vv=normalize(-C); if(dot(N,Vv)<0.) N=-N;
    C*=1.-(3e-4+D*2.5e-7);                                                                    // pull towards the camera by a little more than the depth quantisation
    float n1=ign(gl_FragCoord.xy+uSub*vec2(5.588,3.247)), n2=fract(n1*7.13+uSub*.618+hash12(gl_FragCoord.xy)); float rad=min(rp,170.), sum=0.; float inv=1./r;
    for(int s=0;s<4;s++){ if(s>=uSL) break; float ph=(float(s)+n1)*3.14159265/float(uSL); vec2 om=vec2(cos(ph),sin(ph)); vec3 dir=vec3(om,0.), ortho=dir-dot(dir,Vv)*Vv, ax=normalize(cross(ortho,Vv)), pn=N-ax*dot(N,ax);
      float pl=max(length(pn),1e-4), cn=clamp(dot(pn,Vv)/pl,0.,1.), n=(dot(ortho,pn)<0.?-1.:1.)*acos(cn); vec2 low=vec2(cos(n+1.5707963),cos(n-1.5707963)), hc=low;
      for(int k=0;k<8;k++){ if(k>=uST) break; float u=(float(k)+n2)/float(uST); u=u*u*rad+1.6; vec2 of=om*u;
        for(int e=0;e<2;e++){ vec2 su=uv+(e==0?of:-of)*px; ivec2 sp=ivec2(su*uFull); if(sp.x<0||sp.y<0||sp.x>=int(uFull.x)||sp.y>=int(uFull.y)) continue;
          vec3 q=vpos((vec2(sp)+.5)*px,lin(texelFetch(uDepth,sp,0).r))-C; float ds=length(q), c=dot(q,Vv)/max(ds,1e-5), w=clamp(2.2-2.2*ds*inv,0.,1.);
          if(e==0) hc.x=max(hc.x,mix(low.x,c,w)); else hc.y=max(hc.y,mix(low.y,c,w)); } }
      float h0=-acos(clamp(hc.y,-1.,1.)), h1=acos(clamp(hc.x,-1.,1.)), sn=sin(n);
      sum+=pl*(cn+2.*h0*sn-cos(2.*h0-n)+cn+2.*h1*sn-cos(2.*h1-n))*.25; }
    float a=clamp(sum/float(uSL),0.,1.); a=pow(a,1.6); o=vec4(mix(1.,a,vis),min(D,60000.),0.,1.); }`);
  prog('aoBlur', `in vec2 vUv; out vec4 o; uniform sampler2D uTex; uniform ivec2 uDir; void main(){ ivec2 p=ivec2(gl_FragCoord.xy), sz=textureSize(uTex,0); vec4 c=texelFetch(uTex,p,0); if(c.g>=60000.){ o=c; return; }
    float s=c.r*.22,w=.22; for(int i=1;i<=3;i++){ float g=i==1?.19:i==2?.12:.06; vec4 a=texelFetch(uTex,clamp(p-uDir*i,ivec2(0),sz-1),0), b=texelFetch(uTex,clamp(p+uDir*i,ivec2(0),sz-1),0);
      // compare against the plane through both neighbours so that steeply receding hull is not treated as an edge
      float k=.5*abs(a.g-b.g), wa=g*exp(-max(abs(a.g-c.g)-k,0.)/(c.g*.004)), wb=g*exp(-max(abs(b.g-c.g)-k,0.)/(c.g*.004)); if(abs(a.g-c.g)>c.g*.06) wa=0.; if(abs(b.g-c.g)>c.g*.06) wb=0.; s+=a.r*wa+b.r*wb; w+=wa+wb; }
    o=vec4(s/w,c.g,0.,1.); }`);
  prog('aoApply', `#include <postDepth>
  #include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uAO,uColor; uniform float uGain; void main(){ ivec2 p=ivec2(gl_FragCoord.xy); float d=texelFetch(uDepth,p,0).r; if(d>=1.) discard; float D=lin(d);
    ivec2 h=p/2, sz=textureSize(uAO,0)-1, q=(p&1); vec2 f=vec2(q)*.5; float s=0.,w=1e-4,m=1.;
    for(int i=0;i<4;i++){ ivec2 e=ivec2(i&1,i>>1); vec4 a=texelFetch(uAO,min(h+e,sz),0); vec2 bw=mix(1.-f,f,vec2(e)); float k=bw.x*bw.y+.02; k*=1./(1.+abs(a.g-D)/(D*.004)*4.); s+=a.r*k; w+=k; }
    float ao=(s+1e-4)/w, L=dot(san(texelFetch(uColor,p,0).rgb),LUMA);
    ao=mix(1.,ao,uGain*mix(1.,.14,smoothstep(.10,.95,L))); o=vec4(vec3(ao)*vec3(1.)+(1.-ao)*ao*vec3(.05,.03,.0),1.); }`);   // tiny warm lift stands in for inter-reflection

  /* ── motion blur: per-pixel screen velocity from depth and the previous camera, McGuire-style tile gather ── */
  prog('vel', `in vec2 vUv; out vec4 o; uniform sampler2D uDepth; uniform vec2 uNearFar,uTanHalf,uTanPrev,uRes,uJitter; uniform vec3 uCamRight,uCamUp,uCamFwd,uPrevRight,uPrevUp,uPrevFwd,uDelta; uniform float uMax,uScale;
  uniform int uObjN; uniform vec4 uObjS[8]; uniform vec4 uObjA[24]; // rigid motion of the ships nearest the camera (bounding sphere, 3×4 matrix)
  void main(){ ivec2 b=ivec2(gl_FragCoord.xy)*2, sz=textureSize(uDepth,0)-1, ip=b; float d=2.; for(int i=0;i<4;i++){ ivec2 e=min(b+ivec2(i&1,i>>1),sz); float t=texelFetch(uDepth,e,0).r; if(t<d){ d=t; ip=e; } } // nearest of the four pixels
    float D=uNearFar.x*uNearFar.y/(uNearFar.x+(1.-d)*(uNearFar.y-uNearFar.x)); vec2 uv=(vec2(ip)+.5)/uRes, n=uv*2.-1.-uJitter;
    vec3 r=uCamFwd+uCamRight*n.x*uTanHalf.x+uCamUp*n.y*uTanHalf.y, q=r; 
    if(d<1.){ vec3 rel=r*D; q=rel+uDelta; for(int i=0;i<8;i++){ if(i>=uObjN) break; vec3 e=rel-uObjS[i].xyz; if(dot(e,e)<uObjS[i].w*uObjS[i].w){ if(uObjA[i*3].w>1e8){ o=vec4(0.,0.,min(D,60000.),1.); return; } vec4 h=vec4(rel,1.); q=vec3(dot(uObjA[i*3],h),dot(uObjA[i*3+1],h),dot(uObjA[i*3+2],h)); break; } } }
    float z=dot(q,uPrevFwd); vec2 v=vec2(0.); if(z>1e-3){ vec2 pn=vec2(dot(q,uPrevRight),dot(q,uPrevUp))/(z*uTanPrev); v=(n-pn)*.5*uRes*uScale; } // pixels travelled during the shutter
    float l=length(v); if(!(l<1e6)) { v=vec2(0.); l=0.; } if(l>uMax) v*=uMax/l; o=vec4(v,min(D,60000.),1.); }`);
  prog('velTile', `out vec4 o; uniform sampler2D uTex; uniform int uK; void main(){ ivec2 b=ivec2(gl_FragCoord.xy)*uK, sz=textureSize(uTex,0)-1; vec2 m=vec2(0.); float l=0.; for(int i=0;i<256;i++){ if(i>=uK*uK) break; vec2 v=texelFetch(uTex,min(b+ivec2(i%uK,i/uK),sz),0).xy; float k=dot(v,v); if(k>l){ l=k; m=v; } } o=vec4(m,0.,1.); }`, {}, VS_ID);
  prog('velNb', `out vec4 o; uniform sampler2D uTex; void main(){ ivec2 b=ivec2(gl_FragCoord.xy), sz=textureSize(uTex,0)-1; vec2 m=vec2(0.); float l=0.; for(int i=0;i<9;i++){ vec2 v=texelFetch(uTex,clamp(b+ivec2(i%3-1,i/3-1),ivec2(0),sz),0).xy; float k=dot(v,v); if(k>l){ l=k; m=v; } } o=vec4(m,0.,1.); }`);
  prog('mblur', `#include <postLib>
  #include <hash>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex,uVel,uNb; uniform vec2 uRes; uniform int uN;
  void main(){ vec2 px=1./uRes; float j=ign(gl_FragCoord.xy); vec3 c0=san(textureLod(uTex,vUv,0.).rgb); vec2 vm=textureLod(uNb,vUv+(vec2(j,fract(j*7.77))-.5)*.5/vec2(textureSize(uNb,0)),0.).xy; float lm=length(vm); if(lm<.6){ o=vec4(c0,1.); return; }
    vec4 vc=textureLod(uVel,vUv,0.); float lc=max(length(vc.xy),.5), w0=1./max(lc,1.); vec3 s=c0*w0; float w=w0; float Zs=vc.z*.03+.5;
    for(int i=0;i<24;i++){ if(i>=uN) break; float t=(float(i)+j)/float(uN)-.5; vec2 dir=(i&1)==0||lc<1.?vm:vc.xy; vec2 uv=vUv+dir*t*px; if(inFrame(uv)<.5) continue; float ds=abs(t)*length(dir); vec4 v=textureLod(uVel,uv,0.); float lv=max(length(v.xy),.5);
      float fg=clamp(1.+(vc.z-v.z)/Zs,0.,1.), bg=clamp(1.-(vc.z-v.z)/Zs,0.,1.); // sample in front / behind
      float k=fg*clamp(1.-ds/(lv*.5+.5),0.,1.)+bg*clamp(1.-ds/(lc*.5+.5),0.,1.)+2.*(1.-smoothstep(.95*lv*.5,1.05*lv*.5+.5,ds))*(1.-smoothstep(.95*lc*.5,1.05*lc*.5+.5,ds)); k/=max(lv,1.); s+=san(textureLod(uTex,uv,0.).rgb)*k; w+=k; }
    o=vec4(s/w,1.); }`);

  /* ── depth of field: half-resolution disc gather, near and far fields separate ── */
  prog('coc', `#include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex,uDepth; uniform vec2 uNearFar; uniform vec3 uLens; // focus distance, half-res blur radius at infinity, max radius
  float coc(ivec2 p){ float d=texelFetch(uDepth,p,0).r, D=uNearFar.x*uNearFar.y/(uNearFar.x+(1.-d)*(uNearFar.y-uNearFar.x)); return clamp(uLens.y*(1.-uLens.x/D),-uLens.z,uLens.y); }
  void main(){ ivec2 b=ivec2(gl_FragCoord.xy)*2, sz=textureSize(uTex,0)-1; vec4 s=vec4(0.); float w=0.,near=0.; vec4 c[4]; float m=0.; for(int i=0;i<4;i++){ ivec2 p=min(b+ivec2(i&1,i>>1),sz); c[i]=vec4(san(texelFetch(uTex,p,0).rgb),coc(p)); m=i==0?c[i].a:(abs(c[i].a)<abs(m)?c[i].a:m); near=min(near,c[i].a); }
    float t=near<-1.?near:m; for(int i=0;i<4;i++){ float k=1./(1.+abs(c[i].a-t)*2.); s+=c[i]*k; w+=k; } s/=w; o=vec4(s.rgb,t); }`);
  prog('cocTile', `out vec4 o; uniform sampler2D uTex; uniform int uK; void main(){ ivec2 b=ivec2(gl_FragCoord.xy)*uK, sz=textureSize(uTex,0)-1; float m=0.; for(int i=0;i<256;i++){ if(i>=uK*uK) break; m=min(m,texelFetch(uTex,min(b+ivec2(i%uK,i/uK),sz),0).a); } o=vec4(-m,0.,0.,1.); }`);
  prog('cocNb', `out vec4 o; uniform sampler2D uTex; void main(){ ivec2 b=ivec2(gl_FragCoord.xy), sz=textureSize(uTex,0)-1; float m=0.; for(int i=0;i<25;i++) m=max(m,texelFetch(uTex,clamp(b+ivec2(i%5-2,i/5-2),ivec2(0),sz),0).r); o=vec4(m,0.,0.,1.); }`);
  prog('bokeh', `#include <hash>
  in vec2 vUv; layout(location=0) out vec4 oFar; layout(location=1) out vec4 oNear; uniform sampler2D uTex,uNb; uniform vec2 uRes; uniform int uN; uniform float uSub; const vec2 OVAL=vec2(.86,1.); // slightly tall discs: anamorphic glass
  void main(){ vec2 px=1./uRes; vec4 c=textureLod(uTex,vUv,0.); float Rn=textureLod(uNb,vUv,0.).r, Rf=max(c.a,0.), rot=(ign(gl_FragCoord.xy)+uSub*.618)*6.2831853; float nf=float(uN);
    vec3 fs=c.rgb*1e-3; float fw=1e-3; vec3 ns=vec3(0.),bs=vec3(0.); float nw=0.,bw=0.; float lf=log2(max(Rf*sqrt(3.14159/nf)*.9,1.)), ln=log2(max(Rn*sqrt(3.14159/nf)*.9,1.));
    for(int i=0;i<160;i++){ if(i>=uN) break; float u=sqrt((float(i)+.5)/nf), a=float(i)*2.3999632+rot; vec2 dir=vec2(cos(a),sin(a))*OVAL; float rim=.82+.36*u*u*u*u;
      if(Rf>.5){ float r=u*Rf; vec4 s=textureLod(uTex,vUv+dir*r*px,lf); float k=smoothstep(-.75,.75,min(s.a,Rf*1.02)-r+.25)*rim*step(0.,s.a); fs+=s.rgb*k; fw+=k; }
      if(Rn>.5){ float r=u*Rn; vec4 s=textureLod(uTex,vUv+dir*r*px,ln); float cn=max(-s.a,0.), k=smoothstep(-.75,.75,cn-r+.25)*step(.5,cn)*rim*(Rn*Rn)/max(cn*cn,.25); ns+=s.rgb*k; nw+=k; float bk=1.-smoothstep(.3,1.5,cn); bs+=s.rgb*bk; bw+=bk; } }
    // behind a foreground edge the true background is hidden: guess it from what is visible around the edge
    if(c.a<-.4) fs=bw>0.?bs/bw:nw>0.?ns/nw:c.rgb; else fs/=fw; oFar=vec4(fs,1.); float al=clamp(nw/nf*1.12,0.,1.); oNear=nw>0.?vec4(ns/nw*al,al):vec4(0.); }`);
  prog('bokehFill', `in vec2 vUv; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform sampler2D uA,uB; uniform vec2 uPx; void main(){ vec4 a=vec4(0.),b=vec4(0.); for(int i=0;i<4;i++){ vec2 uv=vUv+(vec2(i&1,i>>1)-.5)*1.7*uPx; a+=textureLod(uA,uv,0.); b+=textureLod(uB,uv,0.); } o0=a*.25; o1=b*.25; }`);
  prog('dofMix', `#include <postLib>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex,uDepth,uFar,uNear; uniform vec2 uNearFar; uniform vec3 uLens;
  void main(){ float d=texelFetch(uDepth,ivec2(gl_FragCoord.xy),0).r, D=uNearFar.x*uNearFar.y/(uNearFar.x+(1.-d)*(uNearFar.y-uNearFar.x)), c=uLens.y*(1.-uLens.x/D); vec3 s=san(textureLod(uTex,vUv,0.).rgb); s=mix(s,textureLod(uFar,vUv,0.).rgb,smoothstep(.35,1.2,abs(c))); vec4 n=textureLod(uNear,vUv,0.); o=vec4(s*(1.-n.a)+n.rgb,1.); }`);

  /* ── lens dirt: out-of-focus dust, wiped smears. Only ever multiplied with strong glare ── */
  prog('dirtBake', `#include <noise>
  in vec2 vUv; out vec4 o; void main(){ vec2 p=vUv*vec2(2.39,1.); float s=0.;
    for(int L=0;L<3;L++){ float f=L==0?5.:L==1?13.:31.; vec2 g=p*f,i=floor(g); for(int k=0;k<9;k++){ vec2 c=i+vec2(k%3-1,k/3-1), h=hash22(c+float(L)*57.), h2=hash22(c+float(L)*57.+19.); float R=mix(.10,.62,h2.x*h2.x*h2.x), d=length(g-c-h+gnoise(vec3(g*1.7,3.))*.06); float on=step(L==0?.86:L==1?.80:.72,h2.y);
        s+=on*smoothstep(R,R*.72,d)*(.55+.45*smoothstep(R*.4,R,d))*(L==0?.16:L==1?.18:.22)*fract(h2.y*17.); } }
    float smear=fbm(vec3(p.x*1.3+p.y*.9,(p.y-p.x*.35)*7.,1.5),5), film=fbm(vec3(p*2.2,7.),5); s+=.42*smoothstep(-.05,.5,smear+film*.7)+.16*smoothstep(-.3,.5,film);
    o=vec4(clamp(s,0.,1.)); }`);

  /* ── lens + grade → display-referred picture (still 16-bit) ── */
  prog('comp', `#include <postLib>
  #include <tone>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex,uGlare,uVeil,uStreak,uFlare,uDirt; uniform vec2 uRes; uniform float uExp,uBloom,uFl,uContrast,uSat,uVig,uCA,uFade,uFlash; uniform vec3 uTint; uniform vec4 uUnmap; // uUnmap: picture uv → pyramid uv
  // Catmull-Rom resampling (5 bilinear taps) in a compressed range: the lens distortion must neither soften detail nor ring around hot pixels
  vec3 cz(vec3 c){ c=san(c)*uExp; return c/(1.+max(c.r,max(c.g,c.b))); }
  vec3 crom(vec2 uv){ vec2 p=uv*uRes, c=floor(p-.5)+.5, f=p-c, a=f*(-.5+f*(1.-.5*f)), b=1.+f*f*(-2.5+1.5*f), g=f*(.5+f*(2.-1.5*f)), d=f*f*(-.5+.5*f), m=b+g; vec2 t0=(c-1.)/uRes, t1=(c+g/m)/uRes, t3=(c+2.)/uRes;
    vec3 A=cz(textureLod(uTex,vec2(t1.x,t0.y),0.).rgb),B=cz(textureLod(uTex,vec2(t0.x,t1.y),0.).rgb),C=cz(textureLod(uTex,t1,0.).rgb),D=cz(textureLod(uTex,vec2(t3.x,t1.y),0.).rgb),E=cz(textureLod(uTex,vec2(t1.x,t3.y),0.).rgb);
    vec3 s=(A*m.x*a.y+B*a.x*m.y+C*m.x*m.y+D*d.x*m.y+E*m.x*d.y)/(m.x*a.y+a.x*m.y+m.x*m.y+d.x*m.y+m.x*d.y);
    s=clamp(s,min(min(A,B),min(C,min(D,E))),max(max(A,B),max(C,max(D,E)))); return s/max(1.-max(s.r,max(s.g,s.b)),2e-5); }
  void main(){ vec2 asp=vec2(uRes.x/uRes.y,1.), e=(vUv-.5)*asp; float r2=dot(e,e)/(dot(asp,asp)*.25);                  // 0 centre … 1 corner
    float k=.011*uCA; vec2 dv=(vUv-.5)*(1.+k*(r2-1.)); float ca=.0011*uCA*r2;                                       // barrel distortion and lateral colour, both nil in the centre
    vec3 cR=crom(.5+dv*(1.+ca)), cG=crom(.5+dv), cB=crom(.5+dv*(1.-ca*.8)); vec3 c=vec3(cR.r,cG.g,cB.b); vec2 uv=.5+dv;
    // light removed by scattering comes back as glare: energy is conserved
    vec2 gv=uv*uUnmap.xy+uUnmap.zw; vec3 B=textureLod(uGlare,gv,0.).rgb; float ss=.09*uBloom; c=c*(1.-ss*scatter(dot(c,LUMA)))+B*ss;
    vec3 veil=textureLod(uVeil,gv,0.).rgb; float vl=dot(veil,LUMA); float dirt=textureLod(uDirt,vUv,0.).r;
    vec3 st=textureLod(uStreak,uv,0.).rgb; st=st/(1.+dot(st,LUMA)*1.2);
    c+=uFl*(textureLod(uFlare,uv,0.).rgb*(.85+.3*dirt)+st*vec3(.62,.86,1.15)+(veil+st*2.)*dirt*ss*.75*smoothstep(.15,3.,vl));
    float vg=1.+.24*uVig*r2*(.45+.55*r2); c/=vg*vg;
    // printer lights: tint, contrast around mid grey, saturation
    c*=uTint; c=.57*pow(max(c,vec3(0.))/.57,vec3(uContrast)); float Y=dot(c,LUMA); c=max(mix(vec3(Y),c,uSat),vec3(0.));
    c=c*(1.+uFlash*3.)+vec3(1.,.985,.96)*uFlash*uFlash*42.;                                                           // white-out: overexposure, so it rolls off like one
    c*=pow(uFade,2.2);
    vec3 v=toneMap(c); float y=dot(v,LUMA);
    // print stock: shadows lean a hair towards cyan-blue, upper mids towards warm; white and black stay neutral
    v*=mix(vec3(.955,1.004,1.045),vec3(1.),smoothstep(.02,.42,y)); v*=mix(vec3(1.),vec3(1.012,1.,.978),smoothstep(.42,.72,y)*(1.-smoothstep(.82,1.,y)));
    v=clamp(v,0.,1.)*smoothstep(0.,.12,uFade); o=vec4(v,dot(v,vec3(.299,.587,.114))); }`);

  /* ── edge anti-aliasing on the displayed picture (hot HDR edges survive MSAA), then grain and dither ── */
  prog('final', `#include <hash>
  in vec2 vUv; out vec4 o; uniform sampler2D uTex,uGrain; uniform vec2 uRes; uniform vec4 uGrainXf; uniform float uGrainAmt,uSeed,uAA,uOn;
  float Lm(vec2 uv){ return textureLod(uTex,uv,0.).a; }
  vec3 fxaa(vec2 uv){ vec2 p=1./uRes; vec4 m=textureLod(uTex,uv,0.); float n=Lm(uv+vec2(0.,p.y)),s=Lm(uv-vec2(0.,p.y)),e=Lm(uv+vec2(p.x,0.)),w=Lm(uv-vec2(p.x,0.)); float hi=max(m.a,max(max(n,s),max(e,w))), lo=min(m.a,min(min(n,s),min(e,w))), rg=hi-lo;
    if(rg<max(.045,hi*.14)||uAA<.5) return m.rgb;
    float ne=Lm(uv+p),sw=Lm(uv-p),nw=Lm(uv+vec2(-p.x,p.y)),se=Lm(uv+vec2(p.x,-p.y));
    float eh=abs(nw+sw-2.*w)+2.*abs(n+s-2.*m.a)+abs(ne+se-2.*e), ev=abs(nw+ne-2.*n)+2.*abs(w+e-2.*m.a)+abs(sw+se-2.*s); bool hz=eh>=ev;
    float a=hz?s:w, b=hz?n:e, ga=abs(a-m.a), gb=abs(b-m.a); float stp=hz?p.y:p.x; float g=max(ga,gb)*.25, avg; if(ga>=gb){ stp=-stp; avg=.5*(a+m.a); } else avg=.5*(b+m.a);
    vec2 q=uv+(hz?vec2(0.,stp*.5):vec2(stp*.5,0.)), of=hz?vec2(p.x,0.):vec2(0.,p.y), u1=q,u2=q; float l1=0.,l2=0.; bool d1=false,d2=false;
    for(int i=0;i<9;i++){ float k=i<4?1.:i<7?2.:4.; if(!d1){ u1-=of*k; l1=Lm(u1)-avg; d1=abs(l1)>=g; } if(!d2){ u2+=of*k; l2=Lm(u2)-avg; d2=abs(l2)>=g; } if(d1&&d2) break; }
    float x1=hz?uv.x-u1.x:uv.y-u1.y, x2=hz?u2.x-uv.x:u2.y-uv.y, len=x1+x2, px=hz?p.x:p.y; if(len<2.5*px) return m.rgb;            // isolated points (stars, windows) stay untouched
    bool near=x1<x2; float le=near?l1:l2; float off=((m.a-avg)<0.)!=(le<0.)?.5-min(x1,x2)/len:0.; return textureLod(uTex,uv+(hz?vec2(0.,off*stp):vec2(off*stp,0.)),0.).rgb; }
  void main(){ vec3 c=fxaa(vUv); float y=dot(c,vec3(.299,.587,.114));
    vec3 g=(textureLod(uGrain,gl_FragCoord.xy*uGrainXf.xy+uGrainXf.zw,0.).rgb-.5)*8.; g=mix(vec3(g.g),g,.45);           // unit-variance, mostly monochrome
    c+=g*uGrainAmt*(.0020+.0088*smoothstep(0.,.30,y)*(1.-.80*smoothstep(.35,.95,y)));
    vec3 k=vec3(gl_FragCoord.xy,uSeed); c+=(hash33(k)+hash33(k+vec3(0.,0.,4096.))-1.)/255.;                                 // triangular dither: no banding in dark gradients
    o=vec4(clamp(c,0.,1.)*uOn,1.); }`);

  /* baked helpers */
  T.dirt = Film.target({ w: 1024, h: 428, colors: ['r8'] }); T.dirt.bind(); Film.state(); S.dirtBake.use(); Film.fsDraw();
  T.grain = bakeGrain(384); P.fbo = gl.createFramebuffer();
};

// Film grain tile: Gaussian noise blurred to ≈1.4 px clumps, unit variance stored as .5 + n/8
function bakeGrain(N) {
  const r = Film.rng(77), a = new Float32Array(N * N * 3), b = new Float32Array(N * N * 3), out = new Uint8Array(N * N * 4), K = [0.24, 0.52, 0.24];
  for (let i = 0; i < a.length; i += 2) { const m = Math.sqrt(-2 * Math.log(r() + 1e-9)), t = r() * 6.2831853; a[i] = m * Math.cos(t); if (i + 1 < a.length) a[i + 1] = m * Math.sin(t); }
  const pass = (s, d, dx, dy) => { for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) for (let c = 0; c < 3; c++) { let v = 0; for (let k = -1; k <= 1; k++) v += K[k + 1] * s[(((y + k * dy + N) % N) * N + ((x + k * dx + N) % N)) * 3 + c]; d[(y * N + x) * 3 + c] = v; } };
  pass(a, b, 1, 0); pass(b, a, 0, 1); let v = 0; for (const x of a) v += x * x; v = 1 / Math.sqrt(v / a.length);
  for (let i = 0; i < N * N; i++) { for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.max(0, Math.min(255, Math.round((a[i * 3 + c] * v / 8 + .5) * 255))); out[i * 4 + 3] = 255; }
  return Film.texture({ w: N, h: N, data: out, wrap: 'repeat' });
}

/* ───────────────────────── render targets ───────────────────────── */
const freeAll = () => { for (const k in T) { if (k === 'dirt' || k === 'grain') continue; (Array.isArray(T[k]) ? T[k] : [T[k]]).forEach(t => t && t.free()); delete T[k]; } };
const tgt = (w, h, colors = ['rgba16f'], filter) => Film.target({ w: Math.max(1, Math.round(w)), h: Math.max(1, Math.round(h)), colors, filter });
const lazy = (k, f) => T[k] || (T[k] = f());                                    // depth of field, motion blur and AO buffers exist only once a shot needs them
P.resize = (w, h) => {
  freeAll(); W = w; H = h; T.ldr = tgt(W, H);
  // the pyramid covers the picture plus a dark margin, so that light can leave the frame sideways instead of piling up at (or vanishing into) its border
  const pad = Math.round(H * .08), pw = Math.ceil(W / 2) + 2 * pad, ph = Math.ceil(H / 2) + 2 * pad, sx = 2 * pw / W, sy = 2 * ph / H, ox = -2 * pad / W, oy = -2 * pad / H; uMap = [sx, sy, ox, oy]; uUnmap = [1 / sx, 1 / sy, -ox / sx, -oy / sy];
  T.mip = []; for (let i = 0, a = pw, b = ph; i < GLARE.length && Math.min(a, b) >= 2; i++, a /= 2, b /= 2) T.mip.push(tgt(Math.ceil(a), Math.ceil(b)));
  const m = T.mip[0]; T.cellA = tgt(Math.ceil(m.w / 8), Math.ceil(m.h / 8), ['rgba32f', 'rgba32f'], 'nearest');
  const st = Math.max(1, Math.min(16, Math.round(T.cellA.w / 24))); T.cellStep = { v: st, free() {} }; T.cellB = tgt(Math.ceil(T.cellA.w / st), Math.ceil(T.cellA.h / st), ['rgba32f', 'rgba32f'], 'nearest'); T.sum = tgt(1, 1, ['rgba32f', 'rgba32f'], 'nearest');
  T.flare = tgt(W / 2, H / 2); T.streak = []; for (let i = 0; i < 6; i++) T.streak.push(tgt(Math.ceil(W / (8 << i)), H / 4));
};
const pass = (t, p, ...u) => { t.bind(); p.use(...u); Film.fsDraw(); return t; };
const texel = t => [1 / t.w, 1 / t.h];

/* ───────────────────────── ambient occlusion ───────────────────────── */
P.ao = (F, scene) => {
  const w = scene.w, h = scene.h; if (w !== W || h !== H) P.resize(w, h);
  const a = lazy('ao0', () => tgt(Math.ceil(W / 2), Math.ceil(H / 2), ['rgba16f'], 'nearest')), b = lazy('ao1', () => tgt(Math.ceil(W / 2), Math.ceil(H / 2), ['rgba16f'], 'nearest')), full = lazy('full0', () => tgt(W, H));
  const U = F.U, q = F.q, c = F.cam, D = { uDepth: scene.depth, uNearFar: [c.near, c.far], uTanHalf: c.tanHalf, uJitter: F.jitter }; Film.state();
  pass(a, S.ao, D, { uFull: [W, H], uSub: F.sub || 0, uPix: H * .5 / c.tanHalf[1], uSL: q >= 2 ? 4 : q >= 1 ? 3 : 1, uST: q >= 2 ? 8 : q >= 1 ? 6 : 4 });
  pass(b, S.aoBlur, { uTex: a.color[0], uDir: [1, 0] }); pass(a, S.aoBlur, { uTex: b.color[0], uDir: [0, 1] });
  // the factor depends on how bright the pixel already is, so work from a copy of the colour and multiply in through blending
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, scene.fbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, full.fbo); gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  gl.bindFramebuffer(gl.FRAMEBUFFER, P.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, scene.color[0].tex, 0); gl.viewport(0, 0, W, H);
  Film.state({ blend: 'add' }); gl.blendFunc(gl.ZERO, gl.SRC_COLOR); S.aoApply.use(D, { uAO: a.color[0], uColor: full.color[0], uGain: F.grade.ao === undefined ? 1 : F.grade.ao }); Film.fsDraw(); Film.state();
};

/* ───────────────────────── motion blur ───────────────────────── */
// Rigid motion of the ships nearest the camera: F.shipsPrev (the same ship list one shutter earlier, same order) or ship.prev = {pos, quat}.
// Without that information big ships are taken as standing still, and fighters close to the lens as flying along with it (that is why the camera is near them).
function shipMotion(F) {
  const S4 = [], A = [], c = F.cam, p = F.camPrev, same = F.shipsPrev && F.shipsPrev.length === F.ships.length;
  const list = F.ships.map((s, i) => { const sp = Film.ships && Film.ships.spec && Film.ships.spec[s.type], r = ((sp && (sp.radius || sp.length * .55)) || 20) * (s.scale || 1) * 1.05, d = V.dist(s.pos, c.pos), pr = s.prev || (same ? F.shipsPrev[i] : null);
    return pr && pr.pos ? { s, pr, r, k: r / Math.max(d - r, 1) } : r < 16 && d < 140 ? { s, r, k: r / Math.max(d - r, 1) } : null; }).filter(Boolean).sort((a, b) => b.k - a.k).slice(0, 8).sort((a, b) => a.r - b.r);
  for (const { s, pr, r } of list) { S4.push(...V.sub(s.pos, c.pos), r); if (!pr) { A.push(0, 0, 0, 1e9, 0, 0, 0, 0, 0, 0, 0, 0); continue; }
    const q = Q.mul(pr.quat || s.quat, Q.conj(s.quat)), ex = Q.rot(q, [1, 0, 0]), ey = Q.rot(q, [0, 1, 0]), ez = Q.rot(q, [0, 0, 1]), b = V.add(Q.rot(q, V.sub(c.pos, s.pos)), V.sub(pr.pos, p.pos)); for (let i = 0; i < 3; i++) A.push(ex[i], ey[i], ez[i], b[i]); }
  while (S4.length < 32) S4.push(0); while (A.length < 96) A.push(0); return { uObjN: list.length, uObjS: new Float32Array(S4), uObjA: new Float32Array(A) };
}
// A camera that jumps between two instants 1/48 s apart is a cut, not a movement
const isCut = (c, p) => V.dot(c.fwd, p.fwd) < .99 || V.dist(c.pos, p.pos) > 400 || Math.abs(c.fov - p.fov) > 6;
function motionBlur(F, col, depth, scale) {
  const c = F.cam, p = F.camPrev, K = 16, v = lazy('vel', () => tgt(Math.ceil(W / 2), Math.ceil(H / 2))), t = lazy('velT', () => tgt(Math.ceil(v.w / K), Math.ceil(v.h / K), ['rgba16f'], 'nearest')), n = lazy('velN', () => tgt(t.w, t.h, ['rgba16f'], 'nearest')), o = lazy('full1', () => tgt(W, H));
  pass(v, S.vel, { uDepth: depth, uNearFar: [c.near, c.far], uTanHalf: c.tanHalf, uTanPrev: p.tanHalf, uRes: [W, H], uJitter: F.jitter, uCamRight: c.right, uCamUp: c.upv, uCamFwd: c.fwd, uPrevRight: p.right, uPrevUp: p.upv, uPrevFwd: p.fwd, uDelta: V.sub(c.pos, p.pos), uMax: 4 * K, uScale: scale }, shipMotion(F));
  pass(t, S.velTile, { uTex: v.color[0], uK: K }); pass(n, S.velNb, { uTex: t.color[0] });
  return pass(o, S.mblur, { uTex: col, uVel: v.color[0], uNb: n.color[0], uRes: [W, H], uN: F.q >= 2 ? 24 : F.q >= 1 ? 15 : 8 }).color[0];
}

/* ───────────────────────── depth of field ───────────────────────── */
function depthOfField(F, col, depth, dof) {
  const hw = Math.ceil(W / 2), hh = Math.ceil(H / 2), K = 16, R = Math.max(0, dof.aperture) * H / REF_H * .5; if (R < .4) return col;
  const c0 = lazy('dofIn', () => { const t = Film.texture({ w: hw, h: hh, format: 'rgba16f', filter: 'mip' }), fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t.tex, 0);
    return { w: hw, h: hh, color: [t], bind() { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, hw, hh); }, free() { t.free(); gl.deleteFramebuffer(fbo); } }; });
  const tile = lazy('dofT', () => tgt(Math.ceil(hw / K), Math.ceil(hh / K), ['r16f'], 'nearest')), nb = lazy('dofN', () => tgt(tile.w, tile.h, ['r16f'])), g = lazy('dofG', () => tgt(hw, hh, ['rgba16f', 'rgba16f'])), g2 = lazy('dofG2', () => tgt(hw, hh, ['rgba16f', 'rgba16f'])), o = lazy('full2', () => tgt(W, H));
  const L = { uDepth: depth, uNearFar: [F.cam.near, F.cam.far], uLens: [Math.max(dof.focus, .01), R, Math.min(R * 2.5, 2 * K)] };
  pass(c0, S.coc, L, { uTex: col }); c0.color[0].mips(); pass(tile, S.cocTile, { uTex: c0.color[0], uK: K }); pass(nb, S.cocNb, { uTex: tile.color[0] });
  pass(g, S.bokeh, { uTex: c0.color[0], uNb: nb.color[0], uRes: [hw, hh], uN: F.q >= 2 ? 150 : F.q >= 1 ? 80 : 28, uSub: 0 }); pass(g2, S.bokehFill, { uA: g.color[0], uB: g.color[1], uPx: texel(g) });
  return pass(o, S.dofMix, L, { uTex: col, uFar: g2.color[0], uNear: g2.color[1] }).color[0];
}

/* ───────────────────────── the whole chain ───────────────────────── */
P.draw = (F, src, out) => {
  let col = src.color[0]; const g = F.grade; if (col.w !== W || col.h !== H) P.resize(col.w, col.h); Film.state();
  // realtime: the whole shutter interval. Averaged sub-frames (F.sub = middle index of N): only the gap between two neighbours, so fast detail does not strobe
  if (F.camPrev && src.depth && !isCut(F.cam, F.camPrev)) col = motionBlur(F, col, src.depth, F.accumulated ? 1 / (2 * (F.sub || 0) + 1) : 1);
  if (g.dof && g.dof.aperture > 0 && src.depth) col = depthOfField(F, col, src.depth, g.dof);

  // glare: down the pyramid …
  const M = T.mip; let t = pass(M[0], S.down0, { uTex: col, uPx: texel(col), uExp: g.exposure, uMap }); for (let i = 1; i < M.length; i++) t = pass(M[i], S.down, { uTex: t.color[0], uPx: texel(t), uMap: [1, 1, 0, 0] });
  // … flare sources and streaks are read before the pyramid is collapsed …
  const flare = g.flare > 0; let streak = Film.tex.black, fl = Film.tex.black;
  if (flare) {
    const st = T.cellStep.v, A = pass(T.cellA, S.cellA, { uTex: M[0].color[0], uMap }), B = pass(T.cellB, S.cellB, { uA: A.color[0], uB: A.color[1], uStep: [st, st] }); pass(T.sum, S.cellB, { uA: B.color[0], uB: B.color[1], uStep: [32, 32] });
    const C = { uCell0: B.color[0], uCell1: B.color[1], uSum: T.sum.color[1], uCells: [B.w, B.h], uRes: [W, H], uFlux: (2 * REF_H / H) ** 2 }, n = B.w * B.h;
    T.flare.bind(); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); Film.state({ blend: 'add' }); gl.bindVertexArray(Film.emptyVAO);
    S.ghost.use(C, { uGh: GH, uGhCol: GHC }); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, n * GHOSTS.length);
    S.burst.use(C); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, n); gl.bindVertexArray(null); Film.state(); fl = T.flare.color[0];
    const K = T.streak; let s = pass(K[0], S.streak0, { uTex: M[1].color[0], uPx: texel(M[1]), uUnmap }); for (let i = 1; i < K.length; i++) s = pass(K[i], S.streakD, { uTex: s.color[0], uPx: texel(s) });
    gl.enable(gl.BLEND); for (let i = K.length - 2; i >= 0; i--) { gl.blendColor(1, 1, 1, 1); gl.blendFunc(gl.ONE, gl.CONSTANT_COLOR); const k = .62; pass(K[i], S.streakU, { uTex: K[i + 1].color[0], uPx: texel(K[i + 1]), uGain: [k, k, k] }); } Film.state(); streak = K[0].color[0];
  }
  // … and back up, each octave blended in with its share of the energy
  gl.enable(gl.BLEND); for (let i = M.length - 2; i >= 0; i--) { gl.blendColor(...GW[i], 1); gl.blendFunc(gl.ONE, gl.CONSTANT_COLOR); pass(M[i], S.up, { uTex: M[i + 1].color[0], uPx: texel(M[i + 1]), uGain: i === M.length - 2 ? GW[i + 1] : [1, 1, 1] }); } Film.state();

  pass(T.ldr, S.comp, { uTex: col, uGlare: M[0].color[0], uVeil: M[Math.min(3, M.length - 1)].color[0], uStreak: streak, uFlare: fl, uDirt: T.dirt.color[0], uRes: [W, H], uExp: g.exposure, uBloom: g.bloom, uFl: g.flare,
    uContrast: g.contrast, uSat: g.saturation, uVig: g.vignette, uCA: g.ca, uFade: Film.clamp(g.fade), uFlash: Math.max(0, g.flash), uTint: g.tint, uUnmap });
  const seed = Math.round(F.t * 240), h = k => Film.hash(seed, k), gs = 1 / (T.grain.w * Math.max(1, H / REF_H));
  gl.bindFramebuffer(gl.FRAMEBUFFER, out ? out.fbo : null); gl.viewport(0, 0, out ? out.w : W, out ? out.h : H);
  S.final.use({ uTex: T.ldr.color[0], uGrain: T.grain, uRes: [W, H], uGrainXf: [h(1) < .5 ? gs : -gs, h(2) < .5 ? gs : -gs, h(3), h(4)], uGrainAmt: g.grain, uSeed: seed & 2047, uAA: F.q > 0 ? 1 : 0, uOn: g.fade > 0 ? 1 : 0 }); Film.fsDraw();
};
const GH = new Float32Array(GHOSTS.flatMap(g => g.slice(0, 4))), GHC = new Float32Array(GHOSTS.flatMap(g => g[4]));
})();
