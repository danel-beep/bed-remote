// 3D room: Danel's bed, curtains and window, drawn with plain WebGL2 (no libraries, the board serves this file itself).
// Axes in metres: x to the window, y up, z from the headboard to the feet. Half 0 ("Левая", as you lie) is at the window.
'use strict';
function makeRoom(box, on){
const cv=box.querySelector('canvas'), gl=cv.getContext('webgl2',{antialias:true,alpha:false,powerPreference:'low-power'});
if(!gl) return null;

// ---------- small maths ----------
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]], dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],
  cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]], norm=a=>{const l=Math.hypot(...a)||1;return[a[0]/l,a[1]/l,a[2]/l]},
  clamp=(x,a,b)=>Math.min(b,Math.max(a,x)), mix=(a,b,t)=>a+(b-a)*t, smooth=(a,b,x)=>{x=clamp((x-a)/(b-a),0,1);return x*x*(3-2*x)};
function mul(a,b){const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o}
function look(e,t){const z=norm(sub(e,t)),x=norm(cross([0,1,0],z)),y=cross(z,x);return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,e),-dot(y,e),-dot(z,e),1])}
function persp(f,a,n,r){const t=1/Math.tan(f/2);return new Float32Array([t/a,0,0,0,0,t,0,0,0,0,(r+n)/(n-r),-1,0,0,2*r*n/(n-r),0])}
const ortho=(w,h,n,f)=>new Float32Array([1/w,0,0,0,0,1/h,0,0,0,0,-2/(f-n),0,0,0,-(f+n)/(f-n),1]);

// ---------- room dimensions ----------
const WX=1.55, WY=2.8, FX=-1.75, FZ=3.0, WIN={z:1.3,w:.52,y0:.16,y1:2.66}, BED={z:.17,w:.89,x:[.452,-.452],th:.23,y:.27};
const HEAD_MAX=62*Math.PI/180, FOOT_MAX=36*Math.PI/180, LEN=2.0;

// ---------- meshes: pos3 nor3 uv2 ----------
const mesh=(dyn)=>({v:[],i:[],dyn});
function put(m){ if(!m.vao){ m.vao=gl.createVertexArray(); m.vb=gl.createBuffer(); m.ib=gl.createBuffer(); gl.bindVertexArray(m.vao); gl.bindBuffer(gl.ARRAY_BUFFER,m.vb);
    [[0,3,0],[1,3,12],[2,2,24]].forEach(([l,n,o])=>{gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,32,o)}) }
  gl.bindVertexArray(m.vao); gl.bindBuffer(gl.ARRAY_BUFFER,m.vb); gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(m.v),m.dyn?gl.DYNAMIC_DRAW:gl.STATIC_DRAW);
  if(m.n!==m.i.length){ gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,m.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(m.i),gl.STATIC_DRAW); m.n=m.i.length }
  if(!m.dyn) m.v=m.i=null; gl.bindVertexArray(null); return m }
function quad(m,a,b,c,d,uv=[0,0,1,0,1,1,0,1]){ const n=norm(cross(sub(b,a),sub(d,a))),k=m.v.length/8; [a,b,c,d].forEach((p,i)=>m.v.push(...p,...n,uv[i*2],uv[i*2+1])); m.i.push(k,k+1,k+2,k,k+2,k+3) }
// grid of points f(u,v)->[x,y,z] with smooth normals; "wrap" closes it in v
function grid(m,nu,nv,f,wrap,uvf){ const P=[],k=m.v.length/8; for(let i=0;i<nu;i++) for(let j=0;j<nv;j++) P.push(f(i,j));
  const at=(i,j)=>P[clamp(i,0,nu-1)*nv+(wrap?(j+nv)%nv:clamp(j,0,nv-1))];
  for(let i=0;i<nu;i++) for(let j=0;j<nv;j++){ const n=norm(cross(sub(at(i+1,j),at(i-1,j)),sub(at(i,j+1),at(i,j-1)))),uv=uvf?uvf(i,j):[i/(nu-1),j/(nv-1)]; m.v.push(...at(i,j),...n,uv[0],uv[1]) }
  if(m.n===undefined||!m.dyn||!m.i.length||m.build) for(let i=0;i<nu-1;i++) for(let j=0;j<(wrap?nv:nv-1);j++){ const a=k+i*nv+j,b=k+i*nv+(j+1)%nv; m.i.push(a,a+nv,b,b,a+nv,b+nv) } }
// box with round edges; "puff" swells the faces (cushions)
function rbox(m,c,h,r,puff=0,xf){ const n=9, U=[...Array(n)].map((_,i)=>{const t=i/(n-1)*2-1;return Math.sign(t)*Math.pow(Math.abs(t),puff?.75:.45)});
  for(let ax=0;ax<3;ax++) for(const s of [-1,1]){ const a1=(ax+1)%3,a2=(ax+2)%3,k=m.v.length/8;
    for(let i=0;i<n;i++) for(let j=0;j<n;j++){ const q=[0,0,0]; q[ax]=s*h[ax]; q[a1]=U[i]*h[a1]; q[a2]=U[j]*h[a2];
      const cc=q.map((v,d)=>clamp(v,-(h[d]-r),h[d]-r)); let N=norm(sub(q,cc)); let p=cc.map((v,d)=>v+N[d]*r);
      if(puff){ p[ax]+=s*puff*(1-U[i]**2)*(1-U[j]**2); N=norm(N.map((v,d)=>v+(d===a1?U[i]*puff/h[a1]*2.2*(1-U[j]**2):d===a2?U[j]*puff/h[a2]*2.2*(1-U[i]**2):0))) }
      if(xf){ p=xf(p,0); N=xf(N,1) } else p=p.map((v,d)=>v+c[d]);
      m.v.push(...p,...N,U[i],U[j]) }
    if(!m.full) for(let i=0;i<n-1;i++) for(let j=0;j<n-1;j++){ const a=k+i*n+j; s>0?m.i.push(a,a+n,a+1,a+1,a+n,a+n+1):m.i.push(a,a+1,a+n,a+1,a+n+1,a+n) } } }
function tube(m,pts,r){ grid(m,pts.length,8,(i,j)=>{ const t=norm(sub(pts[Math.min(i+1,pts.length-1)],pts[Math.max(i-1,0)])),a=norm(cross(t,[.3,.2,1])),b=cross(t,a),q=-j/8*6.2832,R=Array.isArray(r)?r[i]:r; return pts[i].map((v,d)=>v+R*(Math.cos(q)*a[d]+Math.sin(q)*b[d])) },true) }

// ---------- bed profile: how the mattress bends ----------
function profile(hp,fp){ const A=HEAD_MAX*hp/100,B=FOOT_MAX*fp/100,N=100,ds=LEN/N,S0=46,P=Array(N+1),T=Array(N+1);
  const ang=s=>s<.94?-A*(1-smooth(.60,.92,s)):B*smooth(.96,1.16,s)-B*1.3*smooth(1.30,1.62,s);      // slope towards the feet
  for(let i=0;i<=N;i++) T[i]=ang(i*ds);
  P[S0]=[BED.y,BED.z+S0*ds];
  for(let i=S0+1;i<=N;i++){const t=(T[i]+T[i-1])/2;P[i]=[P[i-1][0]+Math.sin(t)*ds,P[i-1][1]+Math.cos(t)*ds]}
  for(let i=S0-1;i>=0;i--){const t=(T[i]+T[i+1])/2;P[i]=[P[i+1][0]-Math.sin(t)*ds,P[i+1][1]-Math.cos(t)*ds]}
  return (s,x,o)=>{ const f=clamp(s/ds,0,N),i=Math.min(N-1,f|0),k=f-i,t=mix(T[i],T[i+1],k); return [x,mix(P[i][0],P[i+1][0],k)+Math.cos(t)*o,mix(P[i][1],P[i+1][1],k)-Math.sin(t)*o,t] } }
// rounded slab along the profile
const RING=(()=>{const a=[0,.008,.02,.04,.07];return [...a,...[...Array(37)].map((_,i)=>.1+i*(LEN-.2)/36),...a.map(v=>LEN-v).reverse()]})();
function slab(m,pr,x0,w,o0,o1,r,s0=0,s1=LEN){ const C=[]; const h=(o1-o0)/2,cy=(o0+o1)/2;
  for(let q=0;q<4;q++) for(let k=0;k<=5;k++){ const a=(q+k/5)*Math.PI/2; C.push([[1,-1,-1,1][q],[1,1,-1,-1][q],Math.cos(a),Math.sin(a)]) }
  const R=RING.map(s=>s0+(s/LEN)*(s1-s0)), M=C.length;
  grid(m,R.length,M,(i,j)=>{ const d=Math.min(R[i]-s0,s1-R[i]),ins=d<r?r-Math.sqrt(Math.max(0,r*r-(r-d)**2)):0,c=C[j]; const p=pr(R[i],x0+c[0]*(w/2-r)+c[2]*(r-ins),cy+c[1]*(h-r)+c[3]*(r-ins)); return [p[0],p[1],p[2]] },true,(i,j)=>{const c=C[j];return [c[0]*(w/2-r)+c[2]*r,R[i]]});
  for(const [i,s] of [[0,-1],[R.length-1,1]]){ const k=m.v.length/8; for(let j=0;j<M;j++){ const b=(m.base||0)+i*M+j; const t=pr(R[i],0,0)[3]; m.v.push(m.v[b*8],m.v[b*8+1],m.v[b*8+2],0,s*Math.sin(t),s*Math.cos(t),C[j][0]*w/2,R[i]) }
    if(!m.full) for(let j=1;j<M-1;j++) s>0?m.i.push(k,k+j+1,k+j):m.i.push(k,k+j,k+j+1) } }

// ---------- static things ----------
const G=[]; // {m,mat,col,half?,cast}
const add=(m,mat,col,o={})=>{ G.push({m,mat,col,cast:1,...o}); return m };
{ const m=mesh(); quad(m,[FX,0,FZ],[WX,0,FZ],[WX,0,0],[FX,0,0]); add(put(m),2,[.70,.50,.31],{cast:0});
  const w=mesh(); quad(w,[FX,0,0],[WX,0,0],[WX,WY,0],[FX,WY,0]); add(put(w),1,[.90,.875,.80],{cast:0});
  const s=mesh(),z0=WIN.z-WIN.w,z1=WIN.z+WIN.w,q=(a,b,c,d)=>quad(s,[WX,c,b],[WX,c,a],[WX,d,a],[WX,d,b]);   // wall with a window hole
  q(0,z0,0,WY); q(z1,FZ,0,WY); q(z0,z1,0,WIN.y0); q(z0,z1,WIN.y1,WY);
  const D=WX+.16; quad(s,[WX,WIN.y0,z1],[D,WIN.y0,z1],[D,WIN.y0,z0],[WX,WIN.y0,z0]); quad(s,[WX,WIN.y0,z0],[D,WIN.y0,z0],[D,WIN.y1,z0],[WX,WIN.y1,z0]); quad(s,[D,WIN.y0,z1],[WX,WIN.y0,z1],[WX,WIN.y1,z1],[D,WIN.y1,z1]);
  add(put(s),0,[.86,.85,.82],{cast:0});
  const v=mesh(); quad(v,[D,WIN.y0,z1],[D,WIN.y0,z0],[D,WIN.y1,z0],[D,WIN.y1,z1],[1,1,0,1,0,0,1,0]); add(put(v),5,[1,1,1],{cast:0});
  const f=mesh(),my=mix(WIN.y1,WIN.y0,.27); for(const [y,z,hy,hz] of [[my,WIN.z,.035,WIN.w],[WIN.y0+.02,WIN.z,.02,WIN.w],[WIN.y1-.02,WIN.z,.02,WIN.w],[(WIN.y0+WIN.y1)/2,z0+.02,1.25,.02],[(WIN.y0+WIN.y1)/2,z1-.02,1.25,.02]]) rbox(f,[D-.03,y,z],[.025,hy,hz],.004); add(put(f),0,[.62,.63,.64],{cast:0});
  const e=mesh(),T=.07; quad(e,[FX,WY,0],[WX,WY,0],[WX+T,WY,-T],[FX,WY,-T]); quad(e,[WX,WY,FZ],[WX+T,WY,FZ],[WX+T,WY,-T],[WX,WY,0]); quad(e,[WX,0,FZ],[WX+T,0,FZ],[WX+T,WY,FZ],[WX,WY,FZ]); quad(e,[FX,-T,FZ],[WX+T,-T,FZ],[WX+T,0,FZ],[FX,0,FZ]); quad(e,[FX,-T,-T],[FX,-T,FZ],[FX,0,FZ],[FX,0,-T]); quad(e,[FX,0,-T],[FX,0,0],[FX,WY,0],[FX,WY,-T]);
  add(put(e),0,[.93,.92,.90],{cast:0});
  // bed box and headboard, charcoal fabric
  const b=mesh(),bz0=.12,bz1=BED.z+LEN+.09; for(const [x,z,hx,hz] of [[-.955,(bz0+bz1)/2,.045,(bz1-bz0)/2],[.955,(bz0+bz1)/2,.045,(bz1-bz0)/2],[0,bz1-.045,.955,.045]]) rbox(b,[x,.19,z],[hx,.17,hz],.035);
  for(let i=-1;i<2;i++) for(const [y,h] of [[.50,.20],[.90,.215]]) rbox(b,[i*.66,y,.105],[.325,h,.075],.07,.022);
  add(put(b),3,[.335,.32,.315]);
  const d=mesh(); quad(d,[-.92,.2,bz1],[.92,.2,bz1],[.92,.2,.1],[-.92,.2,.1]); add(put(d),0,[.07,.07,.075],{cast:0});
  // night tables: black body, oak top
  const n=mesh(),o=mesh(); for(const x of [-1.33,1.27]){ const hw=x<0?.23:.2; rbox(n,[x,.27,.27],[hw-.03,.21,.18],.006); rbox(n,[x,.03,.27],[hw-.05,.03,.16],.006); rbox(o,[x,.495,.27],[hw,.014,.21],.01) } add(put(n),0,[.10,.10,.11]); add(put(o),0,[.76,.60,.42]);
  const g=mesh(); rbox(g,[-1.33,.30,.452],[.17,.09,.004],.003); add(put(g),0,[.02,.02,.022],{cast:0});
  const mug=mesh(); tube(mug,[[-1.2,.51,.36],[-1.2,.512,.36],[-1.2,.6,.36],[-1.2,.601,.36]],[.001,.038,.042,.034]); add(put(mug),0,[.36,.06,.06]);
  const tb=mesh(); rbox(tb,[-1.42,.565,.24],[.06,.055,.06],.008); add(put(tb),0,[.72,.71,.69]); const ts=mesh(); rbox(ts,[-1.42,.64,.24],[.035,.03,.012],.011,.01); add(put(ts),0,[.97,.97,.96]);
  // wall lamps: arc and cone
  for(const x of [-1.2,1.2]){ const s=x<0?1:-1,l=mesh(); rbox(l,[x-.12*s,1.06,.02],[.05,.05,.015],.005); tube(l,[...Array(17)].map((_,i)=>{const a=i/16*Math.PI*1.02;return [x-.1*s*Math.cos(a)-.02*s,1.1+.20*Math.sin(a)+.02*(i/16),.05+.14*Math.sin(a/2)]}),.007); tube(l,[[x+.08*s,1.12,.19],[x+.08*s,1.115,.19],[x+.08*s,1.02,.19],[x+.08*s,1.021,.19]],[.001,.015,.075,.06]); add(put(l),0,[.13,.12,.115]) }
  // paper lantern
  const lp=mesh(),LR=.30; grid(lp,15,24,(i,j)=>{const a=(i/14-.5)*2.75,q=-j/24*6.2832;return [.05+LR*Math.cos(a)*Math.cos(q),2.60+.15*Math.sin(a),1.55+LR*Math.cos(a)*Math.sin(q)]},true); add(put(lp),7,[.96,.90,.78],{cast:0});
}

// ---------- moving things ----------
const half=[0,1].map(h=>({mat:mesh(1),fr:mesh(1),pil:mesh(1),duv:h?null:mesh(1),gho:mesh(1)}));
half.forEach((o,h)=>{ add(o.fr,0,[.12,.12,.13],{half:h}); add(o.mat,4,[.55,.415,.345],{half:h}); add(o.pil,3,[.93,.93,.94],{half:h}); if(o.duv) add(o.duv,6,[.62,.565,.565],{half:h,two:1}) });
const cur=mesh(1); add(cur,8,[.66,.64,.605],{two:1,cast:0}); const curG=mesh(1);
const noise=(a,b)=>Math.sin(a*7.1+b*3.3)*.5+Math.sin(a*13.7-b*9.1+1.7)*.3+Math.sin(a*3.1+b*15.3+.6)*.2;
const re=(m,f)=>{ m.v=[]; m.full=m.i.length>0; m.build=!m.full; f(m); put(m) };
function buildHalf(h,hp,fp){ const o=half[h],pr=profile(hp,fp),x=BED.x[h]; o.pr=pr;
  re(o.mat,m=>slab(m,pr,x,BED.w,0,BED.th,.055)); re(o.fr,m=>slab(m,pr,x,BED.w-.1,-.045,-.004,.012,.05,LEN-.05));
  re(o.pil,m=>{ const c=pr(.25,x+(h?-.02:.02),BED.th+.075),t=c[3],cs=Math.cos(t),sn=Math.sin(t),yaw=h?.10:-.16,cy=Math.cos(yaw),sy=Math.sin(yaw);
    rbox(m,null,[.33,.05,.20],.048,.045,(p,isN)=>{ const X=p[0]*cy+p[2]*sy,Z=-p[0]*sy+p[2]*cy,q=[X,p[1]*cs+Z*sn,Z*cs-p[1]*sn]; return isN?q:[q[0]+c[0],q[1]+c[1],q[2]+c[2]] }) });
  if(o.duv) re(o.duv,m=>grid(m,44,30,(i,j)=>{ const s=.86+i/43*1.19, e=smooth(0,.1,s-.86), c=j/29; let u=mix(-.40+.05*noise(s,1),.78,c), dx=Math.min(u,.475), dr=Math.max(0,u-.475);
      const puf=.03+.035*smooth(.0,.22,c)*e+.022*noise(s*1.3,u*1.6)*e, fold=.055*Math.exp(-(((s-.93)/.05)**2)), end=Math.max(0,s-2.0);
      const p=pr(Math.min(s,2.0),x+dx+Math.min(dr,.03)+.012*noise(s*2.4,3)*(dr>0?1:0),BED.th+(dr>0||end>0?0:0)+(puf+fold)*(dr>0?Math.max(.25,1-dr*6):1)-dr*.95-end*1.6-(c<.03?.03:0)); return [p[0],p[1],p[2]+end*.5] },false)) }
const curtainEdges=o=>{ const k=o/100; return [[.05,mix(WIN.z+.05,WIN.z-WIN.w-.03,k)],[FZ-.38,mix(WIN.z-.05,WIN.z+WIN.w+.03,k)]] };
function buildCurtain(m,o){ re(m,m=>curtainEdges(o).forEach(([a,b],side)=>{ const W=Math.abs(b-a),A=clamp(.085-.045*W,.022,.06),k=m.v.length/8;
    const f=(i,j)=>{ const u=i/110,w=u*12.5*6.2832+side*1.3+.6*Math.sin(u*9),y=j?2.76:.015; return [WX-.12+A*Math.sin(w)*(j?.8:1),y,mix(a,b,u)+.25*A*Math.sin(w*2+1)] };
    grid(m,111,2,f,false,(i,j)=>[i/110,j]) })) }

// ---------- shaders ----------
const VS=`#version 300 es
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec2 t; uniform mat4 VP,LP; uniform vec3 off; out vec3 P,N; out vec2 T; out vec4 L;
void main(){ P=p+off; N=n; T=t; L=LP*vec4(P+n*.012,1.); gl_Position=VP*vec4(P,1.); }`;
const FS=`#version 300 es
precision highp float; precision highp sampler2DShadow; in vec3 P,N; in vec2 T; in vec4 L; out vec4 O;
uniform int mat; uniform vec3 col,eye,sky,LD; uniform float open,day,lamp,sel,time; uniform vec2 glow; uniform sampler2D wal,vie; uniform sampler2DShadow sh;
const vec3 BMIN=vec3(-1.,0.,.1),BMAX=vec3(1.,.36,2.26);
float h1(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h1(i),h1(i+vec2(1,0)),f.x),mix(h1(i+vec2(0,1)),h1(i+vec2(1,1)),f.x),f.y); }
vec3 lin(vec3 c){ return pow(c,vec3(2.2)); }
float shadow(){ vec3 q=L.xyz/L.w*.5+.5; float s=0.; for(int i=-2;i<=2;i++) for(int j=-2;j<=2;j++) s+=texture(sh,vec3(q.xy+vec2(i,j)*.0022,q.z-.0012)); return s/25.; }
void main(){
  vec3 n=normalize(N),V=normalize(eye-P); if(dot(n,V)<0.) n=-n; vec3 c=lin(col); float ao=1.,trans=0.,rough=1.;
  if(mat==9){ float f=pow(1.-abs(dot(n,V)),1.6); O=vec4(mix(vec3(.30,.52,1.),vec3(.75,.88,1.),f),(.34+.5*f)*sel); return; }
  if(mat==5){ vec2 u=vec2(.06+.88*T.x,T.y)+vec2((eye.z-1.3)*.012,0.); vec3 v=lin(texture(vie,clamp(u,.002,.998)).rgb); float b=step(.54,T.y);
    vec3 night=v*vec3(.05,.075,.17)+vec3(.004,.007,.018); vec2 g=floor(u*vec2(90.,260.)); float bl=max(step(.12,u.x)*step(u.x,.41)*step(.55,u.y)*step(u.y,.82),max(step(.52,u.x)*step(u.x,.97)*step(.62,u.y)*step(u.y,.97),step(u.x,.24)*step(.68,u.y)*step(u.y,.86)));
    night+=vec3(1.,.72,.36)*step(.80,h1(g))*bl*.55*h1(g+3.); night+=vec3(1.,.8,.5)*step(.90,h1(g+9.))*step(.605,u.y)*step(u.y,.64)*.4;
    O=vec4(pow(mix(night,v*sky*1.12,day),vec3(1./2.2)),1.); return; }
  if(mat==1){ vec2 u=vec2((P.x+.79)/2.34,(P.y-1.21)/1.10); vec2 m=abs(mod(u+1.,2.)-1.); float k=texture(wal,vec2(m.x,1.-m.y)).r; c=mix(c,lin(vec3(.41,.53,.56)),min(1.,k*1.25)); vec2 q=max(abs(P.xy-vec2(0.,.62))-vec2(1.,.5),0.); ao=1.-.42*exp(-length(q)*9.); ao*=1.-.3*exp(-P.y*9.); ao*=1.-.3*exp(-(1.55-P.x)*7.); }
  if(mat==0&&P.x>1.5&&abs(N.x)>.5){ ao=(1.-.3*exp(-P.y*9.))*(1.-.3*exp(-P.z*7.)); }
  if(mat==2){ vec2 r=mat2(.7071,-.7071,.7071,.7071)*P.xz/.105; vec2 i=floor(r),f=fract(r); float d=mod(i.x-i.y,10.); vec2 id; vec2 e;
    if(d<5.){ id=vec2(i.x-d,i.y); e=vec2((d+f.x)/5.,f.y); } else { float a=9.-d; id=vec2(i.x,i.y-a)+.37; e=vec2((a+f.y)/5.,f.x); }
    float g=h1(id),w=vn(vec2(e.x*5.+g*40.,e.y*9.+g*17.))*.6+vn(vec2(e.x*14.+g*9.,e.y*38.))*.4; c*=.80+.26*g+.22*(w-.5); vec2 j=min(e,1.-e)*vec2(5.,1.); c*=mix(.62,1.,smoothstep(0.,.035,min(j.x,j.y))); rough=.45;
    vec2 q=max(max(BMIN.xz-P.xz,P.xz-BMAX.xz),0.); float bd=length(q); ao=1.-.62*exp(-bd*7.); vec2 qt=max(abs(P.xz-vec2(-1.33,.27))-vec2(.2,.18),0.); ao*=1.-.55*exp(-length(qt)*11.); ao*=1.-.35*exp(-P.z*7.); ao*=1.-.35*exp(-(1.5-P.x)*5.);
    c+=0.; }
  if(mat==3){ float w=vn(P.xy*420.+P.z*310.)+vn(P.zy*420.); c*=.86+.14*w; ao=.55+.45*smoothstep(.0,.35,P.y); }
  if(mat==4){ vec2 u=T*vec2(1.,1.); vec2 cell=floor(u/.115); vec2 f=fract(u/.115); float dir=mod(cell.x+cell.y,2.)<.5?1.:-1.; float ln=abs(fract((f.x*dir+f.y)*3.)-.5)*2.; float edge=smoothstep(.0,.2,min(min(f.x,1.-f.x),min(f.y,1.-f.y)));
    float hgt=smoothstep(.25,.75,ln)*edge; c*=.86+.18*hgt+.10*(vn(u*300.)-.5); ao=.60+.40*smoothstep(.27,.47,P.y); c*=1.+.10*(vn(u*5.)-.5); }
  if(mat==6){ c*=.93+.12*vn(P.xz*260.); ao=.72+.28*smoothstep(.35,.62,P.y); }
  if(mat==8){ c*=.93+.1*vn(vec2(P.y*420.,P.z*420.)); trans=1.; ao=.86+.14*smoothstep(0.,.4,P.y); }
  vec3 W=vec3(1.55,1.65,1.3)-P; float wd=length(W); vec3 wl=W/wd; float dk=max(0.,dot(n,wl)*.75+.25), front=mat==0&&P.x>1.5?0.:1.; if(mat==8) dk=.10+.25*max(0.,-n.z*.6+.2);
  float s=(mat==8||P.x>1.52)?1.:shadow();
  vec3 lit=(vec3(.40,.42,.47)*(.62+.38*n.y)*(.35+.65*open)*sky)*day;                                             // sky light filling the room
  lit+=sky*vec3(1.,.93,.84)*dk*open*day*front*3.1/(1.+wd*wd*.62)*mix(.35,1.,s);                                 // the window itself
  lit+=vec3(.20,.195,.19)*(.7+.3*dot(n,normalize(vec3(-.5,.7,.6))));                                              // so nothing is ever black
  vec3 K=vec3(.05,2.45,1.55)-P; float kd=length(K); lit+=vec3(1.,.74,.47)*lamp*max(0.,dot(n,K/kd)*.8+.2)*1.75/(1.+kd*kd*.55);
  if(trans>0.) lit+=sky*vec3(1.,.95,.86)*day*.75*(1.-smoothstep(.45,.75,abs(P.z-1.3)))*(.55+.45*n.x*n.x);          // daylight through the cloth in front of the glass
  vec3 r=c*lit*ao;
  { vec2 q=max(max(BMIN.xz-P.xz,P.xz-BMAX.xz),0.); float bd=length(q); float side=P.x<0.?glow.y:P.x>0.?glow.x:0.; if(mat==2) r+=c*vec3(1.,.55,.18)*side*2.6*exp(-bd*5.); if(mat==1||mat==0||mat==8) r+=c*vec3(1.,.55,.18)*side*.35*exp(-P.y*4.)*exp(-bd*2.); }
  if(mat==2){ vec3 h=normalize(wl+V); r+=sky*day*open*.30*pow(max(0.,dot(n,h)),38.)*s; }
  if(mat==7){ r=lin(col)*(.55*day+.25+1.5*lamp)*(.86+.14*sin(P.y*190.)); }
  r=r*1.08; r=(r*(2.51*r+.03))/(r*(2.43*r+.59)+.14); O=vec4(pow(clamp(r,0.,1.),vec3(1./2.2)),1.); if(sel>1.) O.rgb=mix(O.rgb,vec3(.36,.55,1.),(sel-1.)); }`;
const FSD=`#version 300 es
precision highp float; void main(){}`;
function prog(v,f){ const p=gl.createProgram(); for(const [t,s] of [[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){ const o=gl.createShader(t); gl.shaderSource(o,s); gl.compileShader(o); if(!gl.getShaderParameter(o,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o)); gl.attachShader(p,o) } gl.linkProgram(p); if(!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  const u={}; for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){const n=gl.getActiveUniform(p,i).name;u[n]=gl.getUniformLocation(p,n)} return {p,u} }
const main=prog(VS,FS), dep=prog(VS,FSD);
function tex(unit,url,px){ const t=gl.createTexture(); gl.activeTexture(gl.TEXTURE0+unit); gl.bindTexture(gl.TEXTURE_2D,t); gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(px));
  const im=new Image(); im.onload=()=>{ gl.activeTexture(gl.TEXTURE0+unit); gl.bindTexture(gl.TEXTURE_2D,t); gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,im); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    const af=gl.getExtension('EXT_texture_filter_anisotropic'); if(af) gl.texParameterf(gl.TEXTURE_2D,af.TEXTURE_MAX_ANISOTROPY_EXT,8); kick() }; im.src=url }
tex(0,box.dataset.wall,[0,0,0,255]); tex(1,box.dataset.view,[150,190,230,255]);
const SM=1024, st=gl.createTexture(), fb=gl.createFramebuffer(); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D,st); gl.texStorage2D(gl.TEXTURE_2D,1,gl.DEPTH_COMPONENT24,SM,SM);
for(const [k,v] of [[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR],[gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D,k,v);
gl.bindFramebuffer(gl.FRAMEBUFFER,fb); gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,st,0); gl.bindFramebuffer(gl.FRAMEBUFFER,null);
const LDIR=norm([1.35,1.5,.12]), LP=mul(ortho(2.1,2.1,.1,8),look([LDIR[0]*4-.2,LDIR[1]*4+.3,LDIR[2]*4+1.3],[-.2,.3,1.3]));

// ---------- state ----------
const S={h:[{p:[0,0],r:[0,0],g:[null,null],ok:0,mass:0,b:[-1,-1],gb:[-1,-1]},{p:[0,0],r:[0,0],g:[null,null],ok:0,mass:0,b:[-1,-1],gb:[-1,-1]}],
  c:{p:100,r:100,g:null,ok:0,b:-1,gb:-1},light:[0,0],glow:[0,0],first:1,view:0,v:0,yaw:0,pit:0,drag:null,sel:null};
let raf=0,last=0,VP=null,W=0,H=0;
const CAMS=[{e:[-2.75,2.62,4.75],t:[.17,.82,1.12],f:36},{e:[-2.45,1.75,2.85],t:[1.05,1.14,1.22],f:43}];
function camera(){ const k=S.v,a=CAMS[0],b=CAMS[1],e=a.e.map((x,i)=>mix(x,b.e[i],k)),t=a.t.map((x,i)=>mix(x,b.t[i],k)),d=sub(e,t),r=Math.hypot(...d),y=Math.atan2(d[0],d[2])+S.yaw,p=clamp(Math.asin(d[1]/r)+S.pit,.05,1.2);
  const asp=W/H,f=mix(a.f,b.f,k)*Math.PI/180, fy=asp<1.15?2*Math.atan(Math.tan(f/2)*1.15/asp):f;
  S.eye=[t[0]+r*Math.cos(p)*Math.sin(y),t[1]+r*Math.sin(p),t[2]+r*Math.cos(p)*Math.cos(y)]; VP=mul(persp(fy,asp,.3,14),look(S.eye,t)) }
const proj=p=>{ const w=VP[3]*p[0]+VP[7]*p[1]+VP[11]*p[2]+VP[15]; return [((VP[0]*p[0]+VP[4]*p[1]+VP[8]*p[2]+VP[12])/w*.5+.5)*W,(.5-(VP[1]*p[0]+VP[5]*p[1]+VP[9]*p[2]+VP[13])/w*.5)*H] };
// sun over Dubai -> how light it is outside
function sun(){ const o=new URLSearchParams(location.search).get('hour'),d=new Date(),n=(Date.UTC(d.getUTCFullYear(),d.getUTCMonth(),d.getUTCDate())-Date.UTC(d.getUTCFullYear(),0,0))/864e5,hr=o!=null?+o-.31:d.getUTCHours()+d.getUTCMinutes()/60+55.35/15,dc=-23.44*Math.cos((n+10)*2*Math.PI/365)*Math.PI/180,la=25.2*Math.PI/180;
  return Math.asin(Math.sin(la)*Math.sin(dc)+Math.cos(la)*Math.cos(dc)*Math.cos((hr-12)*Math.PI/12))*180/Math.PI }

// ---------- labels that sit on the parts ----------
const pills=[]; const pill=(kind,h,ax)=>{ const e=document.createElement('div'); e.className='pill'; box.appendChild(e); pills.push({e,kind,h,ax}) };
for(const h of [1,0]) for(const a of [0,1]) pill('bed',h,a); pill('cur',0,0);
const anchor=q=>{ if(q.kind==='cur'){ const o=S.drag?.kind==='cur'?S.drag.v:S.c.p, e=curtainEdges(o); return [WX-.14,S.view?1.25:1.45,S.view?e[1][1]+.05:e[1][1]-.12] }
  const o=S.h[q.h],v=[0,1].map(a=>o.g[a]??o.p[a]),pr=profile(...v); return pr(q.ax?1.62:.30,BED.x[q.h]+(q.h?-.14:.14)*(q.ax?1:1),BED.th+(q.ax?.03:.16)).slice(0,3) };
function labels(){ for(const q of pills){ const cu=q.kind==='cur',o=cu?S.c:S.h[q.h],a=q.ax,cur=Math.round(cu?o.r:o.r[a]),g=cu?o.g:o.g[a],show=cu?S.c.ok&&S.c.has!==0:S.view===0; q.e.style.display=show?'':'none'; if(!show) continue;
    const p=proj(anchor(q)); q.x=clamp(p[0],34,W-36); q.y=clamp(p[1],14,H-14); q.e.style.transform=`translate(${q.x}px,${q.y}px) translate(-50%,-50%)`;
    const t=!cu&&!o.ok?'?':g!=null&&Math.abs(g-cur)>1?`${cur}→${Math.round(g)}%`:`${cur}%`, tx=(cu?'⇆ ':'⇅ ')+t; if(q.t!==tx) q.e.textContent=q.t=tx;
    q.e.classList.toggle('go',g!=null); q.e.classList.toggle('hot',!!S.drag&&S.drag.kind===q.kind&&(cu||S.drag.ax===a&&S.drag.hs.includes(q.h))) } }

// ---------- draw ----------
function frame(now){ raf=0; if(!box.offsetParent||document.hidden){ last=0; return }
  const w=box.clientWidth,h=box.clientHeight,dp=Math.min(2,devicePixelRatio||1); if(cv.width!==Math.round(w*dp)||cv.height!==Math.round(h*dp)){ cv.width=Math.round(w*dp); cv.height=Math.round(h*dp) } W=w; H=h;
  const dt=last?Math.min(.1,(now-last)/1000):.016; last=now; let live=!!S.drag;
  const ease=(a,b,tau)=>{ if(a===b) return b; const v=b+(a-b)*Math.exp(-dt/tau); if(Math.abs(v-b)<.03){ return b } live=true; return v };
  S.h.forEach((o,i)=>{ for(const a of [0,1]) o.p[a]=S.first>1?o.r[a]:ease(o.p[a],o.r[a],.22); if(o.p[0]!==o.b[0]||o.p[1]!==o.b[1]){ buildHalf(i,...o.p); o.b=[...o.p] }
    const g=[0,1].map(a=>o.g[a]??o.p[a]); o.gs=[0,1].some(a=>o.g[a]!=null&&Math.abs(o.g[a]-o.p[a])>1); if(o.gs&&(g[0]!==o.gb[0]||g[1]!==o.gb[1])){ re(half[i].gho,m=>slab(m,profile(...g),BED.x[i],BED.w+.012,-.006,BED.th+.006,.06)); o.gb=g } if(o.mass) live=true });
  S.c.p=S.first>1?S.c.r:ease(S.c.p,S.c.r,.35); if(S.c.p!==S.c.b){ buildCurtain(cur,S.c.p); S.c.b=S.c.p } const cg=S.c.g!=null&&Math.abs(S.c.g-S.c.p)>1; if(cg&&S.c.g!==S.c.gb){ buildCurtain(curG,S.c.g); S.c.gb=S.c.g }
  S.first=1; S.v=ease(S.v*100,S.view*100,.16)/100; for(const i of [0,1]) S.glow[i]=ease(S.glow[i]*100,S.light[i]*100,.12)/100;
  if(!S.drag) for(const k of ['yaw','pit']) if(S.back) S[k]=ease(S[k]*100,0,.15)/100;
  camera();
  const el=sun(),day=smooth(-7,6,el),gold=1-smooth(6,24,el),sky=[mix(.96,1.08,gold),mix(1.0,.97,gold),mix(1.07,.90,gold)],lamp=1-smooth(-5,3,el),off=G=>{ const m=G.half!=null&&S.h[G.half].mass?.0035*(.5+S.h[G.half].mass/6):0; return [m*Math.sin(now*.11+(G.half||0)),m*Math.sin(now*.087),0] };
  gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D,null); gl.bindFramebuffer(gl.FRAMEBUFFER,fb); gl.viewport(0,0,SM,SM); gl.clear(gl.DEPTH_BUFFER_BIT); gl.useProgram(dep.p); gl.uniformMatrix4fv(dep.u.VP,false,LP); if(dep.u.LP) gl.uniformMatrix4fv(dep.u.LP,false,LP); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(2,4);
  for(const g of G) if(g.cast&&g.m.vao){ gl.uniform3fv(dep.u.off,off(g)); gl.bindVertexArray(g.m.vao); gl.drawElements(gl.TRIANGLES,g.m.n,gl.UNSIGNED_SHORT,0) }
  gl.disable(gl.POLYGON_OFFSET_FILL); gl.bindFramebuffer(gl.FRAMEBUFFER,null); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D,st);
  gl.viewport(0,0,cv.width,cv.height); gl.clearColor(.063,.071,.086,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const u=main.u; gl.useProgram(main.p); gl.uniformMatrix4fv(u.VP,false,VP); gl.uniformMatrix4fv(u.LP,false,LP); gl.uniform1i(u.wal,0); gl.uniform1i(u.vie,1); gl.uniform1i(u.sh,2); gl.uniform3fv(u.eye,S.eye); gl.uniform3fv(u.sky,sky);
  gl.uniform1f(u.open,.04+.96*S.c.p/100); gl.uniform1f(u.day,day); gl.uniform1f(u.lamp,lamp); gl.uniform2fv(u.glow,S.glow);
  const draw=(g,mat,sel)=>{ if(!g.m.vao) return; gl.uniform1i(u.mat,mat); gl.uniform3fv(u.col,g.col); gl.uniform3fv(u.off,off(g)); gl.uniform1f(u.sel,sel); gl.bindVertexArray(g.m.vao); gl.drawElements(gl.TRIANGLES,g.m.n,gl.UNSIGNED_SHORT,0) };
  for(const g of G) draw(g,g.mat,1);
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
  const ghosts=[...S.h.map((o,i)=>o.gs?half[i].gho:null),cg?curG:null].filter(Boolean);
  for(const m of ghosts){ const g={m,col:[1,1,1]}; gl.disable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); draw(g,9,m===curG?.3:.28); if(m===curG) gl.disable(gl.CULL_FACE); gl.enable(gl.DEPTH_TEST); draw(g,9,.75); gl.disable(gl.CULL_FACE) }
  gl.depthMask(true); gl.bindVertexArray(null); labels(); if(live) kick(); else last=0 }
function kick(){ if(!raf) raf=requestAnimationFrame(frame) }
new ResizeObserver(kick).observe(box); document.addEventListener('visibilitychange',kick); setInterval(kick,60000);

// ---------- touch: grab a part and pull ----------
function hull(p){ p=[...p].sort((a,b)=>a[0]-b[0]||a[1]-b[1]); const c=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]),f=q=>{const h=[];for(const x of q){while(h.length>1&&c(h[h.length-2],h[h.length-1],x)<=0)h.pop();h.push(x)}h.pop();return h}; return f(p).concat(f(p.reverse())) }
const inside=(h,x,y)=>h.every((a,i)=>{const b=h[(i+1)%h.length];return (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])>=0});
function hit(x,y){ let best=null,bd=30; for(const q of pills){ if(q.e.style.display==='none') continue; const d=Math.hypot(x-q.x,(y-q.y)*1.3); if(d<bd){bd=d;best=q} } if(best) return best;
  if(S.view===0) for(const h of [1,0]) for(const a of [1,0]){ const pr=half[h].pr; if(!pr) continue; const P=[]; for(const s of a?[.92,1.2,1.45,1.7,2]:[0,.3,.6,.92]) for(const o of [0,BED.th+.05]) for(const d of [-1,1]) P.push(proj(pr(s,BED.x[h]+d*BED.w/2,o))); if(inside(hull(P),x,y)) return {kind:'bed',h,ax:a} }
  if(S.c.ok) for(const [a,b] of curtainEdges(S.c.p)) if(inside(hull([[WX-.1,0,a],[WX-.1,2.7,a],[WX-.1,0,b],[WX-.1,2.7,b]].map(proj)),x,y)) return {kind:'cur',side:a>1?1:0};
  if(S.c.ok&&S.c.p>50&&inside(hull([[WX,.2,WIN.z-WIN.w],[WX,2.6,WIN.z-WIN.w],[WX,.2,WIN.z+WIN.w],[WX,2.6,WIN.z+WIN.w]].map(proj)),x,y)) return {kind:'cur',side:y<0?0:1};
  return null }
const pos=e=>{ const r=cv.getBoundingClientRect(); return [e.clientX-r.left,e.clientY-r.top] };
cv.addEventListener('pointerdown',e=>{ e.preventDefault(); if(S.drag||!VP) return; const [x,y]=pos(e),q=hit(x,y); try{ cv.setPointerCapture(e.pointerId) }catch(_){}
  if(!q){ S.back=0; S.drag={kind:'cam',id:e.pointerId,x,y,yaw:S.yaw,pit:S.pit}; return kick() }
  if(q.kind==='cur'){ const v=S.c.g??S.c.p,side=q.side??1,E=o=>proj([WX-.12,1.3,curtainEdges(o)[side][1]])[0],d=E(100)-E(0); S.drag={kind:'cur',id:e.pointerId,x,y,v0:v,v,k:Math.sign(d)*100/Math.max(120,Math.abs(d))}; S.c.g=v; on.grab?.('cur') }
  else { const hs=on.halves(q.h); if(!hs.length) return on.dead?.(q.h); const v=S.h[q.h].g[q.ax]??S.h[q.h].p[q.ax],pr=k=>{const a=[...S.h[q.h].p];a[q.ax]=k;return proj(profile(...a)(q.ax?1.5:0,BED.x[q.h],BED.th))[1]};
    S.drag={kind:'bed',id:e.pointerId,ax:q.ax,hs,x,y,v0:v,v,k:-100/Math.max(120,Math.abs(pr(100)-pr(0)))}; for(const h of hs) S.h[h].g[q.ax]=v; on.grab?.('bed',q.ax,hs) }
  kick() });
cv.addEventListener('pointermove',e=>{ const d=S.drag; if(!d||e.pointerId!==d.id) return; const [x,y]=pos(e);
  if(d.kind==='cam'){ S.yaw=clamp(d.yaw-(x-d.x)*.006,-.45,.75); S.pit=clamp(d.pit+(y-d.y)*.005,-.3,.45); return kick() }
  d.moved=d.moved||Math.hypot(x-d.x,y-d.y)>5; if(!d.moved) return; let v=clamp(d.v0+(d.kind==='cur'?x-d.x:y-d.y)*d.k,0,100); v=v<3?0:v>97?100:Math.round(v); d.v=v;
  if(d.kind==='cur') S.c.g=v; else for(const h of d.hs) S.h[h].g[d.ax]=v; kick() });
const drop=ok=>e=>{ const d=S.drag; if(!d||e.pointerId!==d.id) return; S.drag=null; if(d.kind==='cam') return kick();
  const send=ok&&d.moved; if(d.kind==='cur'){ if(send) on.curtain(d.v); else S.c.g=null } else if(send) on.move(d.hs,d.ax,d.v); else for(const h of d.hs) S.h[h].g[d.ax]=null; on.after?.(); kick() };
cv.addEventListener('pointerup',drop(true)); cv.addEventListener('pointercancel',drop(false)); cv.addEventListener('dblclick',()=>{ S.back=1; kick() }); cv.addEventListener('contextmenu',e=>e.preventDefault());

return { S, kick, pills, proj:()=>VP&&proj, sunEl:sun,
  view(v){ S.view=v; S.back=1; kick() },
  // halves: [{ok,pos:[%|null,%|null],goal:[%|null,%|null],mass,light}], curtain: {ok,pos,goal}
  set(hs,c){ hs.forEach((x,i)=>{ const o=S.h[i]; if(x.ok&&!o.ok&&!o.seen){ o.p=x.pos.map(v=>v??0); o.seen=1 } o.ok=x.ok; for(const a of [0,1]){ if(x.pos[a]!=null) o.r[a]=x.pos[a]; if(!(S.drag?.kind==='bed'&&S.drag.ax===a&&S.drag.hs.includes(i))) o.g[a]=x.goal[a] } o.mass=x.mass; S.light[i]=x.light?1:0 });
    if(c){ if(c.ok&&!S.c.seen&&c.pos!=null){ S.c.p=c.pos; S.c.seen=1 } S.c.ok=c.ok; if(c.pos!=null) S.c.r=c.pos; if(S.drag?.kind!=='cur') S.c.g=c.goal } kick() } };
}
