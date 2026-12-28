'use strict';
const cv=document.getElementById('c');
const gl=cv.getContext('webgl2',{antialias:false,powerPreference:'high-performance'});
if(!gl){document.getElementById('err').textContent='Este celular não suporta WebGL2';throw 0}
const HDR=!!gl.getExtension('EXT_color_buffer_float');

/* ---------- matemática ---------- */
const clamp=(v,a,b)=>v<a?a:v>b?b:v;
let seed=7;const rnd=()=>(seed=(seed*16807)%2147483647)/2147483647;
function mul(a,b){const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o}
function persp(f,a,n,far){const t=1/Math.tan(f/2);return new Float32Array([t/a,0,0,0,0,t,0,0,0,0,(far+n)/(n-far),-1,0,0,2*far*n/(n-far),0])}
function look(e,t){let z=[e[0]-t[0],e[1]-t[1],e[2]-t[2]];const n=v=>{const l=Math.hypot(...v)||1;return v.map(x=>x/l)};z=n(z);
const x=n([z[2],0,-z[0]]),y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];const d=(a)=>-(a[0]*e[0]+a[1]*e[1]+a[2]*e[2]);
return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,d(x),d(y),d(z),1])}
function model(x,y,z,yaw,pitch){const c=Math.cos(yaw),s=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
return new Float32Array([c,0,-s,0, s*sp,cp,c*sp,0, s*cp,-sp,c*cp,0, x,y,z,1])}

/* ---------- shaders ---------- */
function prog(vs,fs){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){const h=gl.createShader(t);gl.shaderSource(h,'#version 300 es\nprecision highp float;\n'+s);gl.compileShader(h);if(!gl.getShaderParameter(h,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(h));gl.attachShader(p,h)}
gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p));const u={};return{p,u:n=>u[n]!==undefined?u[n]:u[n]=gl.getUniformLocation(p,n)}}

const VOUT=`out vec3 vW,vN,vC,vL;out vec4 vM;out float vD;uniform mat4 uVP;`;
const vsInst=`layout(location=0)in vec3 aP;layout(location=1)in vec3 aN;
layout(location=6)in vec3 iPos;layout(location=7)in vec3 iSize;layout(location=8)in vec4 iCol;layout(location=9)in vec4 iMat;${VOUT}
void main(){float c=cos(iCol.a),s=sin(iCol.a);mat3 R=mat3(c,0,-s,0,1,0,s,0,c);
vec3 w=R*(aP*iSize)+iPos;vW=w;vN=normalize(R*(aN/iSize));vC=iCol.rgb;vM=iMat;vD=0.;vL=aP*iSize;gl_Position=uVP*vec4(w,1);}`;
const vsMesh=`layout(location=0)in vec3 aP;layout(location=1)in vec3 aN;layout(location=2)in vec3 aC;layout(location=3)in vec4 aM;layout(location=4)in vec3 aO;layout(location=5)in float aD;${VOUT}
uniform mat4 uModel;
void main(){vec4 w=uModel*vec4(aP,1);vW=w.xyz;vN=mat3(uModel)*aN;vC=aC;vM=aM;vD=aD;vL=aO;gl_Position=uVP*w;}`;
const fsScene=`in vec3 vW,vN,vC,vL;in vec4 vM;in float vD;out vec4 o;
uniform vec3 uEye,uFwd,uCar;uniform vec3 uLamp[8];uniform sampler2D uNoise,uRefl;uniform vec2 uRes;uniform float uIsRefl;
float h2(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
vec3 sky(vec3 d){float y=max(d.y,0.);vec3 c=mix(vec3(.16,.07,.22),vec3(.012,.014,.05),pow(y,.45));
c+=vec3(.55,.55,.8)*pow(max(dot(d,normalize(vec3(.4,.55,.3))),0.),300.)*3.;return c;}
float voro(vec2 p){vec2 i=floor(p),f=fract(p);float a=8.,b=8.;for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec2 g=vec2(x,y);
vec2 r=g+vec2(h2(i+g),h2(i+g+7.3))-f;float d=dot(r,r);if(d<a){b=a;a=d;}else if(d<b)b=d;}return sqrt(b)-sqrt(a);}
vec3 brdf(vec3 N,vec3 V,vec3 L,vec3 rad,vec3 alb,float rough,float metal){
vec3 H=normalize(V+L);float nl=max(dot(N,L),0.),nv=max(dot(N,V),.001),nh=max(dot(N,H),0.),vh=clamp(dot(V,H),0.,1.);
float a=rough*rough,a2=a*a;float dn=nh*nh*(a2-1.)+1.;float D=a2/(3.14159*dn*dn+1e-5);
float k=(rough+1.)*(rough+1.)/8.;float G=nl/(nl*(1.-k)+k)*nv/(nv*(1.-k)+k);
vec3 F0=mix(vec3(.04),alb,metal);vec3 F=F0+(1.-F0)*pow(1.-vh,5.);
return ((1.-F)*(1.-metal)*alb+min(D*G*F/(4.*nl*nv+1e-4)*3.14159,vec3(6)))*rad*nl;}
void main(){
int t=int(vM.w+.5);vec3 alb=vC;float rough=vM.x,metal=vM.y,emis=vM.z;vec3 N=normalize(dot(vN,vN)>1e-8?vN:vec3(0,1,0));vec3 V=normalize(uEye-vW);float wet=0.;
if(t>=3&&vD>.03){vec3 f=normalize(cross(dFdx(vW),dFdy(vW)));if(dot(f,V)<0.)f=-f;N=f;}
if(!gl_FrontFacing&&t>=3)N=-N;
// textura PBR: albedo, rugosidade e relevo
if(t==1||t==2||t==5){vec3 an=abs(N);vec2 uv=an.y>.5?vW.xz:(an.x>.5?vW.zy:vW.xy);float s=t==2?.16:.11;
vec4 n=texture(uNoise,uv*s);vec4 n2=texture(uNoise,uv*s*.13);alb*=.6+.8*n.r;rough*=.7+.6*n.g;
float e=1./256.;float hx=texture(uNoise,uv*s+vec2(e,0)).r-n.r,hy=texture(uNoise,uv*s+vec2(0,e)).r-n.r;
vec3 b=an.y>.5?vec3(hx,0,hy):(an.x>.5?vec3(0,hy,hx):vec3(hx,hy,0));N=normalize(N-b*2.2);
if(t==2){wet=smoothstep(.5,.68,n2.r);vec2 m=mod(vW.xz+22.,44.)-22.;
 float cx=step(abs(m.x),.14)*step(7.,abs(m.y))*step(.45,fract(vW.z/5.));float cz=step(abs(m.y),.14)*step(7.,abs(m.x))*step(.45,fract(vW.x/5.));
 float edge=step(abs(abs(m.x)-6.2),.1)*step(7.,abs(m.y))+step(abs(abs(m.y)-6.2),.1)*step(7.,abs(m.x));
 alb=mix(alb,vec3(.7,.55,.12),min(cx+cz,1.));alb=mix(alb,vec3(.55),min(edge,1.));rough=mix(rough,.08,wet);alb*=1.-wet*.5;N=normalize(mix(N,vec3(0,1,0),wet*.9));}}
vec3 glow=vec3(0);
// janelas emissivas dos prédios
if(t==1&&abs(vN.y)<.5){vec2 uv=vec2(abs(vN.x)>.5?vW.z:vW.x,vW.y);vec2 g=uv/vec2(2.2,2.8),c=floor(g),f=fract(g);
float win=step(.2,f.x)*step(f.x,.8)*step(.25,f.y)*step(f.y,.78)*step(3.,vW.y);float r=h2(c+floor(vL.xz*0.)+floor(vC.rg*97.));
if(win>0.){alb=vec3(.02);rough=.12;metal=.4;if(r>.62)glow=(r>.9?vec3(.5,.8,1.):r>.78?vec3(1,.75,.4):vec3(.75,.5,1.))*1.5;}}
if(t==3){float s=texture(uNoise,(vL.xz+vL.y)*.9).b;alb*=.85+.3*s;
 float scr=smoothstep(.62,.75,texture(uNoise,vec2(vL.x+vL.y,vL.z*.12)*1.7).a);alb=mix(alb,vec3(.34,.33,.36),clamp(vD*1.6,0.,1.)*scr);alb*=1.-clamp(vD,0.,1.)*.35;rough=mix(rough,.6,clamp(vD*1.4,0.,1.));}
float crack=0.;if(t==4&&vD>.04){vec2 p=(vL.xy+vL.zz*vec2(.7,.9))*7.;crack=1.-smoothstep(.02,.02+.09*clamp(vD,0.,1.),voro(p));
 rough=mix(rough,.7,crack);alb=mix(alb,vec3(.75,.8,.9),crack);metal*=1.-crack;glow+=vec3(.12,.13,.17)*crack;}
vec3 col=brdf(N,V,normalize(vec3(.4,.55,.3)),vec3(.55,.6,.95),alb,rough,metal);
col+=alb*mix(vec3(.045,.03,.06),vec3(.11,.11,.2),N.y*.5+.5)*(1.-metal*.6);
for(int i=0;i<8;i++){vec3 d=uLamp[i]-vW;float l=length(d);float at=clamp(1.-l/24.,0.,1.);if(at>0.)col+=brdf(N,V,d/l,vec3(3.4,2.3,1.9)*at*at,alb,rough,metal);}
{vec3 d=uCar+vec3(0,2.2,0)-uFwd*1.2-vW;float l=length(d);float at=clamp(1.-l/6.,0.,1.);col+=brdf(N,V,d/l,vec3(2.2,1.7,1.5)*at*at,alb,rough,metal);}
vec3 R=reflect(-V,N);vec3 F0=mix(vec3(.04),alb,metal);vec3 F=F0+(max(vec3(1.-rough),F0)-F0)*pow(clamp(1.-dot(N,V),0.,1.),5.);
vec3 env=mix(sky(R),vec3(.09,.06,.13),rough);if(t>=3){env+=vec3(.5,.35,.9)*smoothstep(.93,1.,sin(R.x*7.)*sin(R.z*6.))*(1.-rough)*step(0.,R.y);}
col+=env*F*(t>=3?2.2:1.);
// reflexo planar no asfalto
if(t==2&&uIsRefl<.5){vec2 uv=gl_FragCoord.xy/uRes+N.xz*.018;float bl=(1.-wet)*.006;
vec3 r=(texture(uRefl,uv+vec2(bl,bl*2.)).rgb+texture(uRefl,uv-vec2(bl,bl*2.)).rgb+texture(uRefl,uv+vec2(0,bl*4.)).rgb)/3.;
float fr=.04+.96*pow(clamp(1.-V.y,0.,1.),4.);col+=r*mix(fr*.25+.02,fr*.7+.18,wet);}
col+=glow+vC*emis;
float fog=1.-exp(-pow(length(uEye-vW)*.0065,1.7));col=mix(col,vec3(.09,.045,.14),fog);
o=vec4(${HDR?'col':'col/(1.+col*.35)'},1);}`;

const pInst=prog(vsInst,fsScene),pMesh=prog(vsMesh,fsScene);
const pSky=prog(`out vec2 v;void main(){vec2 p=vec2(gl_VertexID==1?3:-1,gl_VertexID==2?3:-1);v=p;gl_Position=vec4(p,.9999,1);}`,
`in vec2 v;out vec4 o;uniform vec3 uF,uR,uU;float h(vec2 p){return fract(sin(dot(p,vec2(12.9,78.2)))*43758.5);}
void main(){vec3 d=normalize(uF+uR*v.x+uU*v.y);float y=max(d.y,0.);vec3 c=mix(vec3(.16,.07,.22),vec3(.012,.014,.05),pow(y,.45));
c+=vec3(.7,.7,1.)*pow(max(dot(d,normalize(vec3(.4,.55,.3))),0.),900.)*4.;vec2 g=floor(vec2(atan(d.x,d.z),d.y)*220.);c+=step(.996,h(g))*step(.06,d.y)*.7;o=vec4(c,1);}`);
// luz volumétrica (cones) e efeitos transparentes
const pFx=prog(`layout(location=0)in vec3 aP;layout(location=1)in vec3 aN;layout(location=2)in vec4 aC;uniform mat4 uVP,uModel;out vec3 vW,vN;out vec4 vC;
void main(){vec4 w=uModel*vec4(aP,1);vW=w.xyz;vN=mat3(uModel)*aN;vC=aC;gl_Position=uVP*w;}`,
`in vec3 vW,vN;in vec4 vC;out vec4 o;uniform vec3 uEye;uniform float uMode;
void main(){if(uMode>.5){o=vC;return;}vec3 V=normalize(uEye-vW);float f=pow(abs(dot(normalize(vN),V)),2.5);
float near=smoothstep(1.5,9.,length(uEye-vW));o=vec4(vC.rgb*vC.a*f*near,1);}`);
const QUAD=`out vec2 v;void main(){vec2 p=vec2(gl_VertexID==1?3:-1,gl_VertexID==2?3:-1);v=p*.5+.5;gl_Position=vec4(p,0,1);}`;
const pBlur=prog(QUAD,`in vec2 v;out vec4 o;uniform sampler2D uT;uniform vec2 uD;uniform float uCut;
vec3 s(vec2 p){vec3 c=texture(uT,p).rgb;return max(c-uCut,0.);}
void main(){vec3 c=s(v)*.227;c+=(s(v+uD*1.385)+s(v-uD*1.385))*.316;c+=(s(v+uD*3.23)+s(v-uD*3.23))*.07;o=vec4(c,1);}`);
// correção de cor
const pFinal=prog(QUAD,`in vec2 v;out vec4 o;uniform sampler2D uT,uB;
void main(){vec3 c=texture(uT,v).rgb+texture(uB,v).rgb*.85;c*=1.15;
c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);float l=dot(c,vec3(.299,.587,.114));c=mix(vec3(l),c,1.16);
c*=mix(vec3(.93,.95,1.12),vec3(1.06,.99,.97),smoothstep(.1,.8,l));c=pow(clamp(c,0.,1.),vec3(1./2.2));
vec2 q=v-.5;c*=1.-dot(q,q)*.5;o=vec4(c,1);}`);

/* ---------- textura de ruído (gerada no aparelho) ---------- */
function noiseTex(){const S=256,d=new Uint8Array(S*S*4);for(let ch=0;ch<4;ch++){const acc=new Float32Array(S*S);
for(const[f,a]of[[8,.35],[32,.3],[64,.2],[128,.15]]){const g=Array.from({length:f*f},rnd);const st=S/f;
for(let y=0;y<S;y++)for(let x=0;x<S;x++){const i=x/st|0,j=y/st|0;let u=x/st-i,v=y/st-j;u=u*u*(3-2*u);v=v*v*(3-2*v);
const at=(p,q)=>g[(q%f)*f+(p%f)];acc[y*S+x]+=a*((at(i,j)*(1-u)+at(i+1,j)*u)*(1-v)+(at(i,j+1)*(1-u)+at(i+1,j+1)*u)*v)}}
for(let i=0;i<S*S;i++)d[i*4+ch]=acc[i]*255}
const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,S,S,0,gl.RGBA,gl.UNSIGNED_BYTE,d);gl.generateMipmap(gl.TEXTURE_2D);
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);return t}
const noise=noiseTex();

/* ---------- geometria instanciada ---------- */
function boxTris(){const o=[];for(let a=0;a<3;a++)for(const s of[-1,1]){const n=[0,0,0];n[a]=s;const u=(a+1)%3,v=(a+2)%3;
const p=(i,j)=>{const q=[0,0,0];q[a]=s*.5;q[u]=i*.5;q[v]=j*.5;return q};let c=[p(-1,-1),p(1,-1),p(1,1),p(-1,-1),p(1,1),p(-1,1)];if(s<0)c=[c[0],c[2],c[1],c[3],c[5],c[4]];
for(const q of c)o.push(...q,...n)}return o}
function wedgeTris(){const o=[],t=(a,b,c)=>{const u=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],v=[c[0]-a[0],c[1]-a[1],c[2]-a[2]];
const n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];const l=Math.hypot(...n);for(const p of[a,b,c])o.push(...p,n[0]/l,n[1]/l,n[2]/l)};
const A=[-.5,0,-.5],B=[.5,0,-.5],C=[.5,1,.5],D=[-.5,1,.5],E=[-.5,0,.5],F=[.5,0,.5];
t(A,C,B);t(A,D,C);t(E,F,C);t(E,C,D);t(A,E,D);t(B,C,F);return o}
function instanced(verts,list){const vao=gl.createVertexArray();gl.bindVertexArray(vao);
let b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(verts),gl.STATIC_DRAW);
for(const[l,off]of[[0,0],[1,12]]){gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,3,gl.FLOAT,false,24,off)}
b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(list.flat()),gl.STATIC_DRAW);
for(const[l,n,off]of[[6,3,0],[7,3,12],[8,4,24],[9,4,40]]){gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,56,off);gl.vertexAttribDivisor(l,1)}
return{vao,n:verts.length/6,count:list.length}}

/* ---------- cidade ---------- */
const boxes=[],wedges=[],colliders=[],lamps=[],LIM=150;
const inst=(x,y,z,sx,sy,sz,col,mat,yaw=0)=>[x,y,z,sx,sy,sz,...col,yaw,...mat];
function solid(x,z,sx,sz,h,col,mat){boxes.push(inst(x,h/2,z,sx,h,sz,col,mat));colliders.push([x-sx/2,x+sx/2,z-sz/2,z+sz/2,h])}
boxes.push(inst(0,-.5,0,LIM*2+40,1,LIM*2+40,[.06,.06,.075],[.75,0,0,2]));
for(let i=-3;i<3;i++)for(let j=-3;j<3;j++){const x=i*44+22,z=j*44+22;
boxes.push(inst(x,.03,z,30,.06,30,[.2,.19,.22],[.85,0,0,5]));
if(i===0&&j===0){solid(x+7,z+7,10,10,16,[.14,.08,.1],[.7,.1,0,1]);continue}
const n=rnd()<.5?2:1;for(let q=0;q<n;q++){const k=n===2?(q?1:-1):0,h=18+rnd()*40,tone=.07+rnd()*.12;
const col=[tone*(.8+rnd()*.6),tone*.9,tone*(.9+rnd()*.7)],w=n===2?10.5:23;solid(x+k*6.8,z,w,23,h,col,[.7,.1,0,1]);
boxes.push(inst(x+k*6.8,h+.2,z,w+.4,.4,23.4,rnd()<.5?[1,.45,.1]:[.1,.9,.75],[.5,0,1.6,0]),inst(x+k*6.8,h+1.6,z+rnd()*8-4,3,2.4,3,[.12,.12,.14],[.6,.4,0,5]))}}
for(const s of[-1,1]){solid(s*LIM,0,2,LIM*2,3,[.3,.28,.34],[.7,0,0,5]);solid(0,s*LIM,LIM*2,2,3,[.3,.28,.34],[.7,0,0,5])}
for(let i=-3;i<=3;i++)for(let j=-3;j<3;j++)for(const[x,z,dx,dz]of[[i*44+7.6,j*44+22,-1,0],[j*44+22,i*44-7.6,0,1]]){
if(Math.abs(x)>146||Math.abs(z)>146)continue;solid(x,z,.3,.3,6,[.1,.1,.12],[.4,.8,0,0]);
boxes.push(inst(x+dx*.9,6,z+dz*.9,dx?2:.14,.14,dz?2:.14,[.1,.1,.12],[.4,.8,0,0]),inst(x+dx*1.7,5.85,z+dz*1.7,.6,.16,.6,[1,.75,.55],[.5,0,3.5,0]));
lamps.push([x+dx*1.7,5.6,z+dz*1.7])}
const gBox=instanced(boxTris(),boxes);

/* ---------- malhas com cor (carros, cones) ---------- */
function meshVAO(data,layout,dynamic){const vao=gl.createVertexArray();gl.bindVertexArray(vao);const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
gl.bufferData(gl.ARRAY_BUFFER,data,dynamic?gl.DYNAMIC_DRAW:gl.STATIC_DRAW);const st=layout.reduce((a,l)=>a+l[1],0)*4;let off=0;
for(const[l,n]of layout){gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,st,off);off+=n*4}return{vao,buf}}
const CAR_L=[[0,3],[1,3],[2,3],[3,4],[4,3],[5,1]],STR=17;
// sh(p): deforma a caixa para dar formato ao carro
function part(out,c,s,col,mat,sh){const B=boxTris();for(let f=0;f<6;f++){const q=B.slice(f*36,f*36+36),n=q.slice(3,6);
const P=i=>q.slice(i*6,i*6+3),o=P(0),corners=[P(0),P(1),P(2),P(5)];
// cantos da face em ordem
const a=corners[0],b=corners[1],d=corners[2],e=corners[3];const len=(u,v)=>Math.hypot(...u.map((x,k)=>(v[k]-x)*s[k]));
const nu=Math.max(1,Math.ceil(len(a,b)/.22)),nv=Math.max(1,Math.ceil(len(a,e)/.22));
const at=(u,v)=>{let p=[0,1,2].map(k=>{const t=a[k]+(b[k]-a[k])*u,w=e[k]+(d[k]-e[k])*u;return t+(w-t)*v});let r=p.map((x,k)=>x*s[k]+c[k]);if(sh)r=sh(r,p);return r};
for(let i=0;i<nu;i++)for(let j=0;j<nv;j++){const Q=[at(i/nu,j/nv),at((i+1)/nu,j/nv),at((i+1)/nu,(j+1)/nv),at(i/nu,(j+1)/nv)];
const u=[0,1,2].map(k=>Q[2][k]-Q[0][k]),v=[0,1,2].map(k=>Q[3][k]-Q[1][k]);let m=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];const l=Math.hypot(...m)||1;m=m.map(x=>x/l);
if(m[0]*n[0]+m[1]*n[1]+m[2]*n[2]<0)m=m.map(x=>-x);for(const k of[0,1,2,0,2,3])out.push(...Q[k],...m,...col,...mat,...Q[k],0)}}}
function carModel(paint,player){const o=[],pm=[.22,.75,0,3],blk=[.015,.015,.02],bm=[.35,.6,0,3],gm=[.05,.9,0,4],glass=[.05,.06,.11],white=[.8,.8,.86];
const nose=r=>{const t=clamp((r[2]-.8)/1.4,0,1);if(r[1]>.8)r[1]-=t*t*.22;const e=clamp((Math.abs(r[2])-1.6)/.65,0,1);r[0]*=1-e*e*.14;return r};
part(o,[0,.68,0],[2,.5,4.4],paint,pm,nose);
part(o,[0,.42,0],[2.06,.16,4.1],blk,bm,nose);
part(o,[0,.55,2.2],[1.86,.34,.22],blk,bm);part(o,[0,.58,-2.22],[1.9,.34,.2],blk,bm);
const cab=(r,p)=>{if(p[1]>0){r[0]*=.82;r[2]=p[2]>0?r[2]-.65:r[2]+.38}return r};
part(o,[0,1.17,-.3],[1.78,.5,2.35],glass,gm,cab);
part(o,[0,1.45,-.43],[1.5,.09,1.36],paint,pm);
for(const x of[-.3,.3]){part(o,[x,.945,1.42],[.2,.02,1.5],white,pm,nose);part(o,[x,1.505,-.43],[.2,.02,1.36],white,pm);part(o,[x,.945,-1.82],[.2,.02,.72],white,pm)}
for(const x of[-1,1]){part(o,[x*.99,.74,-.1],[.04,.09,2.1],blk,bm);part(o,[x*1.03,1.02,.55],[.22,.13,.24],blk,bm);
part(o,[x*.66,.76,2.215],[.46,.12,.06],[.9,.92,1],[.2,0,3.2,3]);part(o,[x*.64,.78,-2.24],[.55,.11,.05],[1,.03,.08],[.2,0,2.6,3]);
part(o,[x*.62,1.08,-2.02],[.1,.3,.16],blk,bm);
part(o,[x*1.04,.36,0],[.05,.07,2.1],[.62,.35,1],[.4,0,player?3.4:.6,3])}
part(o,[0,1.27,-2.06],[1.96,.08,.42],blk,bm);part(o,[0,1.3,-2.28],[1.96,.05,.03],[.62,.35,1],[.4,0,player?2.6:.4,3]);
return new Float32Array(o)}
function wheelModel(){const o=[],N=18,R=.42,w=.18;const v=(p,n,c,m)=>o.push(...p,...n,...c,...m,...p,0);
const tri=(a,b,c,n,col,m)=>{v(a,n,col,m);v(b,n,col,m);v(c,n,col,m)};
for(let i=0;i<N;i++){const a=i/N*6.2832,b=(i+1)/N*6.2832,P=(an,r,x)=>[x,Math.sin(an)*r,Math.cos(an)*r];const nm=[0,Math.sin((a+b)/2),Math.cos((a+b)/2)];
tri(P(a,R,-w),P(b,R,-w),P(b,R,w),nm,[.012,.012,.014],[.85,0,0,3]);tri(P(a,R,-w),P(b,R,w),P(a,R,w),nm,[.012,.012,.014],[.85,0,0,3]);
for(const s of[-1,1]){const x=s*w,n=[s,0,0];tri(P(a,R,x),P(b,R,x),P(b,.3,x),n,[.015,.015,.018],[.8,0,0,3]);tri(P(a,R,x),P(b,.3,x),P(a,.3,x),n,[.015,.015,.018],[.8,0,0,3]);
tri(P(a,.3,x),P(b,.3,x),P(b,.23,x*1.04),n,[.62,.35,1],[.3,0,1.3,3]);tri(P(a,.3,x),P(b,.23,x*1.04),P(a,.23,x*1.04),n,[.62,.35,1],[.3,0,1.3,3]);
tri([x*.9,0,0],P(a,.23,x*1.04),P(b,.23,x*1.04),n,i%4<2?[.55,.55,.62]:[.04,.04,.05],[.25,1,0,3])}}
return new Float32Array(o)}
const wheelData=wheelModel(),wheel={...meshVAO(wheelData,CAR_L),n:wheelData.length/STR};

/* ---------- cones de luz ---------- */
function cone(o,a,b,r0,r1,col,al){const d=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],l=Math.hypot(...d),z=d.map(v=>v/l);let x=Math.abs(z[1])>.9?[1,0,0]:[z[2],0,-z[0]];
const y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];const N=16;
const P=(c,r,i)=>{const t=i/N*6.2832,n=[0,1,2].map(k=>x[k]*Math.cos(t)+y[k]*Math.sin(t));return[[c[0]+n[0]*r,c[1]+n[1]*r,c[2]+n[2]*r],n]};
for(let i=0;i<N;i++){const q=[[P(a,r0,i),al],[P(a,r0,i+1),al],[P(b,r1,i+1),0],[P(b,r1,i),0]];for(const k of[0,1,2,0,2,3]){const[[p,n],aa]=q[k];o.push(...p,...n,...col,aa)}}}
const lampCones=[];for(const p of lamps)cone(lampCones,p,[p[0],.1,p[2]],.3,3,[1,.66,.5],.11);
const fxL=[[0,3],[1,3],[2,4]];
const vLamp={...meshVAO(new Float32Array(lampCones),fxL),n:lampCones.length/10};
/* ---------- render targets ---------- */
function target(w,h,depth){const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);
gl.texImage2D(gl.TEXTURE_2D,0,HDR?gl.RGBA16F:gl.RGBA8,w,h,0,gl.RGBA,HDR?gl.HALF_FLOAT:gl.UNSIGNED_BYTE,null);
for(const[p,v]of[[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,p,v);
const f=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,f);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);let d=null;
if(depth){d=gl.createRenderbuffer();gl.bindRenderbuffer(gl.RENDERBUFFER,d);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT24,w,h);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,d)}
return{f,t,d,w,h}}
let main,refl,b1,b2;
function resize(){const s=Math.min(devicePixelRatio||1,1280/Math.max(innerWidth,innerHeight));const w=Math.max(2,innerWidth*s|0),h=Math.max(2,innerHeight*s|0);
for(const t of[main,refl,b1,b2])if(t){gl.deleteFramebuffer(t.f);gl.deleteTexture(t.t);if(t.d)gl.deleteRenderbuffer(t.d)}
cv.width=w;cv.height=h;main=target(w,h,true);refl=target(w>>1,h>>1,true);b1=target(w>>2,h>>2);b2=target(w>>2,h>>2)}
addEventListener('resize',resize);resize();

/* ---------- trânsito ---------- */
function makeMesh(d){return{...meshVAO(d,CAR_L),n:d.length/STR}}
const PAINTS=[[.5,.5,.55],[.02,.2,.35],[.4,.03,.05],[.45,.28,.02],[.03,.25,.12],[.3,.02,.3]];
const carMeshes=PAINTS.map(p=>makeMesh(carModel(p,false)));
const cars=[];
for(let i=0;i<14;i++){const road=((i*3)%5-2)*44,dir=i%2?1:-1,onX=i%4<2;
cars.push({onX,road,dir,p:-140+(i*47)%280,v:0,max:8+i%5,mesh:carMeshes[i%6],x:0,z:0,yaw:0});}
function carPos(c){const lane=road=>road;if(c.onX){c.x=c.p;c.z=c.road+c.dir*3;c.yaw=c.dir>0?Math.PI/2:-Math.PI/2}else{c.z=c.p;c.x=c.road-c.dir*3;c.yaw=c.dir>0?0:Math.PI}}
cars.forEach(carPos);
function traffic(dt){cars.forEach((c,i)=>{const fx=Math.sin(c.yaw),fz=Math.cos(c.yaw);
const blocked=cars.some((o,j)=>{if(j>=i&&!(o.onX===c.onX&&o.dir===c.dir))return false;if(o===c)return false;const dx=o.x-c.x,dz=o.z-c.z,a=dx*fx+dz*fz;return a>0&&a<7&&Math.abs(dx*fz-dz*fx)<2.4});
c.v+=((blocked?0:c.max)-c.v)*Math.min(1,dt*(blocked?8:1.5));c.p+=c.dir*c.v*dt;if(c.p>146)c.p=-146;if(c.p<-146)c.p=146;carPos(c)})}

/* ---------- herói (personagem original) ---------- */
const TEAL=[.012,.2,.19],DARK=[.018,.022,.035],ORG=[.9,.28,.015],NEON=[.1,1,.8];
const mS=[.55,.15,0,0],mG=[.2,.3,2.2,0],mC=[.8,0,0,0];
// tubo arredondado de y=0 até y=-len
function limb(o,len,r0,r1,col,mat,cy=0,sx=1,sz=1){const N=12,rings=[[r0*.45,r0*.55],[r0*.85,r0*.25],[r0,0],[r1,-len],[r1*.85,-len-r1*.25],[r1*.45,-len-r1*.55]];
const P=(k,i)=>{const a=i/N*6.2832;return[Math.cos(a)*rings[k][0]*sx,rings[k][1]+cy,Math.sin(a)*rings[k][0]*sz]};
for(let k=0;k<rings.length-1;k++)for(let i=0;i<N;i++){const Q=[P(k,i),P(k+1,i),P(k+1,i+1),P(k,i+1)];
for(const q of[0,1,2,0,2,3]){const p=Q[q];let n=[p[0]/(sx*sx),(k===0?.12:k===4?-.12:0),p[2]/(sz*sz)];const l=Math.hypot(...n)||1;o.push(...p,...n.map(v=>v/l),...col,...mat,...p,0)}}}
function ball(o,c,rx,ry,rz,col,mat){const N=14,M=10,P=(i,j)=>{const a=i/N*6.2832,b=j/M*3.1416-1.5708;const n=[Math.cos(b)*Math.cos(a),Math.sin(b),Math.cos(b)*Math.sin(a)];return[[c[0]+n[0]*rx,c[1]+n[1]*ry,c[2]+n[2]*rz],n]};
for(let i=0;i<N;i++)for(let j=0;j<M;j++){const Q=[P(i,j),P(i,j+1),P(i+1,j+1),P(i+1,j)];for(const q of[0,1,2,0,2,3]){const[p,n]=Q[q];o.push(...p,...n,...col,...mat,...p,0)}}}
const build=f=>{const o=[];f(o);return makeMesh(new Float32Array(o))};
const hero={
torso:build(o=>{limb(o,.5,.27,.17,TEAL,mS,.52,1,.68);ball(o,[0,.0,0],.19,.13,.14,DARK,mC);
part(o,[0,.36,.175],[.07,.34,.03],ORG,[.4,.2,.5,0]);part(o,[0,.04,0],[.37,.07,.27],ORG,mC);
part(o,[0,.36,-.21],[.26,.32,.09],DARK,mC);part(o,[0,.36,-.262],[.05,.22,.02],NEON,mG)}),
head:build(o=>{ball(o,[0,.17,0],.165,.185,.165,DARK,mS);ball(o,[0,.19,-.035],.198,.21,.19,TEAL,mC);
part(o,[0,.185,.158],[.25,.065,.05],NEON,mG);part(o,[0,.075,.14],[.17,.08,.05],ORG,mC);
part(o,[-.09,.02,-.19],[.09,.04,.3],ORG,mC);part(o,[.02,-.03,-.2],[.08,.035,.36],ORG,mC)}),
uarm:build(o=>limb(o,.3,.095,.072,TEAL,mS)),
farm:build(o=>{limb(o,.27,.072,.052,DARK,mS);limb(o,.07,.082,.079,ORG,mC,-.17);ball(o,[0,-.34,0],.062,.082,.05,DARK,mC);part(o,[0,-.22,.075],[.04,.09,.02],NEON,mG)}),
thigh:build(o=>limb(o,.4,.125,.09,DARK,mS)),
shin:build(o=>{limb(o,.38,.088,.062,DARK,mS);limb(o,.18,.084,.072,TEAL,mC,-.24);part(o,[0,-.46,.06],[.14,.1,.29],ORG,mC);part(o,[0,-.515,.06],[.15,.03,.3],[.8,.8,.8],mC)})};
const ropeMesh=build(o=>part(o,[0,0,.5],[.035,.035,1],NEON,[.3,0,3,0]));

/* ---------- matrizes ---------- */
const T=(x,y,z)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
const RX=a=>{const c=Math.cos(a),s=Math.sin(a);return new Float32Array([1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1])};
const RY=a=>{const c=Math.cos(a),s=Math.sin(a);return new Float32Array([c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1])};
const RZ=a=>{const c=Math.cos(a),s=Math.sin(a);return new Float32Array([c,s,0,0,-s,c,0,0,0,0,1,0,0,0,0,1])};
const chain=(...m)=>m.reduce(mul);
const norm=v=>{const l=Math.hypot(...v)||1;return v.map(x=>x/l)};
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
// matriz em p com o eixo pedido (y ou z) apontando para d
function aim(p,d,axis){d=norm(d);const up=Math.abs(d[1])>.95?[1,0,0]:[0,1,0];
if(axis==='z'){const x=norm(cross(up,d)),y=cross(d,x);return new Float32Array([...x,0,...y,0,...d,0,...p,1])}
const y=d.map(v=>-v),z=norm(cross(up,y)),x=cross(y,z);return new Float32Array([...x,0,...y,0,...z,0,...p,1])}

/* ---------- controles ---------- */
const P={x:0,y:0,z:0,vx:0,vy:0,vz:0,yaw:0,ground:true,rope:null,phase:0,land:0,air:0,hand:1,push:0};
const key={j:0,w:0},stick={x:0,y:0,id:null},look_={yaw:0,pitch:.28,id:null,x:0,y:0,idle:9};
const $=id=>document.getElementById(id);
const base=$('stick'),knob=$('knob');
function moveStick(e){const b=base.getBoundingClientRect(),R=b.width/2;let x=(e.clientX-b.left-R)/(R*.75),y=(e.clientY-b.top-R)/(R*.75);const l=Math.hypot(x,y);if(l>1){x/=l;y/=l}stick.x=x;stick.y=-y;knob.style.transform=`translate(${x*R*.6}px,${y*R*.6}px)`}
const endStick=e=>{if(e.pointerId!==stick.id)return;stick.id=null;stick.x=stick.y=0;knob.style.transform=''};
base.addEventListener('pointerdown',e=>{e.preventDefault();stick.id=e.pointerId;base.setPointerCapture(e.pointerId);moveStick(e)});
base.addEventListener('pointermove',e=>{if(e.pointerId===stick.id)moveStick(e)});
for(const ev of['pointerup','pointercancel','lostpointercapture'])base.addEventListener(ev,endStick);
function button(id,k,down,up){const el=$(id);el.addEventListener('pointerdown',e=>{e.preventDefault();el.setPointerCapture(e.pointerId);key[k]=1;el.classList.add('on');down()});
for(const ev of['pointerup','pointercancel','lostpointercapture'])el.addEventListener(ev,()=>{if(!key[k])return;key[k]=0;el.classList.remove('on');up&&up()})}
button('jump','j',jump);button('web','w',shoot,release);
// arrastar o dedo na tela gira a câmera
cv.addEventListener('pointerdown',e=>{look_.id=e.pointerId;look_.x=e.clientX;look_.y=e.clientY;cv.setPointerCapture(e.pointerId)});
cv.addEventListener('pointermove',e=>{if(e.pointerId!==look_.id)return;look_.yaw-=(e.clientX-look_.x)*.007;look_.pitch=clamp(look_.pitch+(e.clientY-look_.y)*.005,-.5,1.1);look_.x=e.clientX;look_.y=e.clientY;look_.idle=0});
for(const ev of['pointerup','pointercancel'])cv.addEventListener(ev,()=>look_.id=null);
const KB={};addEventListener('keydown',e=>{KB[e.key]=1;if(e.repeat)return;if(e.key===' ')jump();if(e.key==='e'){key.w=1;shoot()}});
addEventListener('keyup',e=>{KB[e.key]=0;if(e.key==='e'){key.w=0;release()}});

/* ---------- física ---------- */
function input(){let x=stick.x+(KB.ArrowRight?1:0)-(KB.ArrowLeft?1:0),y=stick.y+(KB.ArrowUp?1:0)-(KB.ArrowDown?1:0);
const l=Math.hypot(x,y);if(l>1){x/=l;y/=l}const fx=Math.sin(look_.yaw),fz=Math.cos(look_.yaw);
return{x:fx*y-fz*x,z:fz*y+fx*x,m:Math.min(1,l)}}
function jump(){if(P.ground){P.vy=10.5;P.ground=false;P.air=0}else if(P.rope){release();P.vy+=6}}
// prende o cabo no prédio mais próximo
function shoot(){const i=input();let fx=Math.sin(look_.yaw),fz=Math.cos(look_.yaw);if(i.m>.2){fx=i.x/i.m;fz=i.z/i.m}
const ax=P.x+fx*12,az=P.z+fz*12;let best=null,bs=1e9;
for(const[a,b,c,d,h]of colliders){if(h<10||h<P.y+4||b-a>100||d-c>100)continue;
const qx=clamp(ax,a,b),qz=clamp(az,c,d),qy=Math.min(h,P.y+17);const dist=Math.hypot(qx-P.x,qy-P.y,qz-P.z);if(dist>55)continue;
const behind=(qx-P.x)*fx+(qz-P.z)*fz<-2?14:0;const s=Math.hypot(qx-ax,qz-az)+behind;if(s<bs){bs=s;best=[qx,qy,qz]}}
if(!best)return;const dist=Math.hypot(best[0]-P.x,best[1]-P.y-1.2,best[2]-P.z);
P.rope={a:best,len:Math.max(6,Math.min(dist,best[1]-2.5))};P.hand=-P.hand;
if(P.ground){P.vy=11;P.ground=false;P.vx+=fx*9;P.vz+=fz*9}else if(P.vy<0)P.vy*=.55}
function release(){if(!P.rope)return;P.rope=null;const s=Math.hypot(P.vx,P.vz);if(s>5){P.vx*=1.08;P.vz*=1.08;P.vy+=3.5}}
const RAD=.42;
function floorAt(x,z,y){let h=0;for(const[a,b,c,d,t]of colliders)if(x>a-.2&&x<b+.2&&z>c-.2&&z<d+.2&&t<=y+.45&&t>h)h=t;return h}
function walls(){for(const[a,b,c,d,h]of colliders){if(P.y>h-.45)continue;const qx=clamp(P.x,a,b),qz=clamp(P.z,c,d);let dx=P.x-qx,dz=P.z-qz,l=Math.hypot(dx,dz);
if(l>=RAD)continue;if(l<1e-4){const o=[[P.x-a,-1,0],[b-P.x,1,0],[P.z-c,0,-1],[d-P.z,0,1]].sort((u,v)=>u[0]-v[0])[0];dx=o[1];dz=o[2];l=1;P.x+=dx*(o[0]+RAD);P.z+=dz*(o[0]+RAD)}else{dx/=l;dz/=l;P.x+=dx*(RAD-l);P.z+=dz*(RAD-l)}
const vn=P.vx*dx+P.vz*dz;if(vn<0){P.vx-=dx*vn;P.vz-=dz*vn;if(P.rope&&P.vy<6)P.vy=Math.max(P.vy,6)}}}
function carHits(){if(P.y>1.6)return;for(const c of cars){const dx=P.x-c.x,dz=P.z-c.z,s=Math.sin(c.yaw),co=Math.cos(c.yaw);
let lx=dx*co-dz*s,lz=dx*s+dz*co;const hx=1.05+RAD,hz=2.3+RAD;if(Math.abs(lx)>=hx||Math.abs(lz)>=hz)continue;
let nx,nz;if(hx-Math.abs(lx)<hz-Math.abs(lz)){const g=Math.sign(lx)||1;P.x+=co*g*(hx-Math.abs(lx));P.z-=s*g*(hx-Math.abs(lx));nx=co*g;nz=-s*g}else{const g=Math.sign(lz)||1;P.x+=s*g*(hz-Math.abs(lz));P.z+=co*g*(hz-Math.abs(lz));nx=s*g;nz=co*g}
const rel=Math.max(0,(s*c.v)*nx+(co*c.v)*nz);P.vx=nx*(3+rel*1.2);P.vz=nz*(3+rel*1.2);P.push=.45;if(P.ground&&c.v>2){P.vy=3.5;P.ground=false}}}
function step(dt){traffic(dt);const i=input();P.push-=dt;P.land=Math.max(0,P.land-dt*3.5);
if(P.ground){if(P.push<=0){const sp=10.5*i.m;const k=Math.min(1,dt*10);P.vx+=(i.x/(i.m||1)*sp-P.vx)*k;P.vz+=(i.z/(i.m||1)*sp-P.vz)*k}else{P.vx*=Math.exp(-3*dt);P.vz*=Math.exp(-3*dt)}}
else{P.air+=dt;const a=P.rope?20:11;P.vx+=i.x*a*dt;P.vz+=i.z*a*dt;const drag=Math.exp(-(P.rope?.08:.25)*dt);P.vx*=drag;P.vz*=drag}
P.vy-=22*dt;const s=Math.hypot(P.vx,P.vy,P.vz);if(s>38){P.vx*=38/s;P.vy*=38/s;P.vz*=38/s}
P.x+=P.vx*dt;P.y+=P.vy*dt;P.z+=P.vz*dt;
if(P.rope){const[ax,ay,az]=P.rope.a;P.rope.len=Math.max(6,P.rope.len-1.5*dt);
let dx=P.x-ax,dy=P.y+1.2-ay,dz=P.z-az;const d=Math.hypot(dx,dy,dz);if(d>P.rope.len){dx/=d;dy/=d;dz/=d;const e=d-P.rope.len,fix=Math.min(e,30*dt);P.x-=dx*fix;P.y-=dy*fix;P.z-=dz*fix;
const vr=P.vx*dx+P.vy*dy+P.vz*dz;if(vr>0){P.vx-=dx*vr;P.vy-=dy*vr;P.vz-=dz*vr}}
if(P.y>ay+1)release()}
walls();carHits();P.x=clamp(P.x,-148,148);P.z=clamp(P.z,-148,148);
const f=floorAt(P.x,P.z,P.y);
if(P.y<=f&&P.vy<=0){if(!P.ground&&P.vy<-6)P.land=1;P.y=f;P.vy=0;P.ground=true}else if(P.y>f+.05){if(P.ground)P.air=0;P.ground=false}
const hs=Math.hypot(P.vx,P.vz);if(hs>1&&P.push<=0){let d=Math.atan2(P.vx,P.vz)-P.yaw;d=Math.atan2(Math.sin(d),Math.cos(d));P.yaw+=d*Math.min(1,dt*12)}
P.phase+=hs*dt*(hs>7?1.15:1.9)}

/* ---------- animação ---------- */
const J={lean:0,twist:0,bob:0,head:0,aLx:0,aLz:0,eL:0,aRx:0,aRz:0,eR:0,lLx:0,kL:0,lRx:0,kR:0};
let time=0;
// ângulos: x negativo leva o braço/perna para a frente
function pose(){const hs=Math.hypot(P.vx,P.vz);const t={lean:0,twist:0,bob:0,head:0,aLx:0,aLz:.12,eL:-.2,aRx:0,aRz:-.12,eR:-.2,lLx:0,kL:.04,lRx:0,kR:.04};
if(P.ground&&hs>.6){const run=clamp((hs-3)/6,0,1),s=Math.sin(P.phase),c=Math.cos(P.phase),leg=.55+run*.5;
t.lLx=-s*leg-run*.15;t.lRx=s*leg-run*.15;t.kL=.12+Math.max(0,c)*(.9+run*1.0);t.kR=.12+Math.max(0,-c)*(.9+run*1.0);
t.aLx=s*(.5+run*.6);t.aRx=-s*(.5+run*.6);t.eL=t.eR=-.35-run*1.1;t.lean=.07+run*.25;t.twist=s*.14;t.bob=Math.abs(c)*(.04+run*.07)-.04;t.head=-run*.18}
else if(P.ground){const b=Math.sin(time*2.2);t.bob=b*.008;t.aLz=.14+b*.02;t.aRz=-.14-b*.02;t.head=b*.02}
else if(P.rope){const k=clamp(P.vy/14,-1,1);t.lean=.15-k*.25;t.lLx=-.55-k*.4;t.kL=.9;t.lRx=.25-k*.3;t.kR=1.3;t.aLx=t.aRx=.5;t.aLz=.55;t.aRz=-.55;t.eL=t.eR=-.5}
else if(P.vy>0){t.lean=.12;t.lLx=-1.25;t.kL=1.75;t.lRx=.15;t.kR=.45;t.aLx=-2.3;t.aRx=-.3;t.eL=-.3;t.eR=-1.1;t.aLz=.3;t.aRz=-.5;t.head=-.1}
else{const d=clamp(-P.vy/25,0,1),w=Math.sin(time*9)*.08*d;t.lean=.1+d*.5;t.lLx=-.55+w;t.kL=.9;t.lRx=-.15-w;t.kR=.7;t.aLx=t.aRx=-.3;t.aLz=1.25+w;t.aRz=-1.25+w;t.eL=t.eR=-.45;t.head=-d*.4}
if(P.land>0){const l=P.land*(hs>5?.45:1);t.bob-=.3*l;t.lLx-=.9*l;t.kL+=1.7*l;t.lRx-=.6*l;t.kR+=1.5*l;t.lean+=.35*l;t.aLz+=.5*l;t.aRz-=.5*l}
return t}
function animate(dt){time+=dt;const t=pose(),k=Math.min(1,dt*(P.ground?18:10));for(const n in J)J[n]+=(t[n]-J[n])*k}
function heroDraw(draw){const root=chain(T(P.x,P.y+.93+J.bob,P.z),RY(P.yaw),RX(J.lean));
const torso=chain(root,RY(J.twist));draw(hero.torso,torso);draw(hero.head,chain(torso,T(0,.62,0),RY(-J.twist),RX(J.head)));
let hand=null;
for(const[side,ax,az,el]of[[1,J.aLx,J.aLz,J.eL],[-1,J.aRx,J.aRz,J.eR]]){const sh=chain(torso,T(side*.3,.49,0));
if(P.rope&&side===P.hand){const o=[sh[12],sh[13],sh[14]],d=norm(P.rope.a.map((v,i)=>v-o[i]));const m=aim(o,d,'y');draw(hero.uarm,m);draw(hero.farm,chain(m,T(0,-.3,0)));hand=o.map((v,i)=>v+d[i]*.63);continue}
const u=chain(sh,RZ(az),RX(ax));draw(hero.uarm,u);draw(hero.farm,chain(u,T(0,-.3,0),RX(el)))}
for(const[side,lx,kn]of[[1,J.lLx,J.kL],[-1,J.lRx,J.kR]]){const th=chain(root,T(side*.12,0,0),RX(lx));draw(hero.thigh,th);draw(hero.shin,chain(th,T(0,-.4,0),RX(kn)))}
if(hand){const d=P.rope.a.map((v,i)=>v-hand[i]),len=Math.hypot(...d);const m=aim(hand,d,'z');for(let i=8;i<11;i++)m[i]*=len;draw(ropeMesh,m)}}

/* ---------- desenho ---------- */
let camD=6,camDist=6,fovS=1.05;const camDir=[0,.3,-1];const lampU=new Float32Array(24);
function scene(vp,eye,isRefl){const fwd=[Math.sin(look_.yaw),0,Math.cos(look_.yaw)];
for(const p of[pInst,pMesh]){gl.useProgram(p.p);gl.uniformMatrix4fv(p.u('uVP'),false,vp);gl.uniform3fv(p.u('uEye'),eye);gl.uniform3fv(p.u('uFwd'),fwd);
gl.uniform3f(p.u('uCar'),P.x,P.y,P.z);gl.uniform3fv(p.u('uLamp[0]'),lampU);gl.uniform1f(p.u('uIsRefl'),isRefl);gl.uniform2f(p.u('uRes'),main.w,main.h);
gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,noise);gl.uniform1i(p.u('uNoise'),0);
gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,isRefl?null:refl.t);gl.uniform1i(p.u('uRefl'),1)}
gl.useProgram(pInst.p);const g=isRefl?boxNoFloor:gBox;gl.bindVertexArray(g.vao);gl.drawArraysInstanced(gl.TRIANGLES,0,g.n,g.count);
gl.useProgram(pMesh.p);const draw=(mesh,m)=>{gl.uniformMatrix4fv(pMesh.u('uModel'),false,m);gl.bindVertexArray(mesh.vao);gl.drawArrays(gl.TRIANGLES,0,mesh.n)};
for(const c of cars){const m=model(c.x,0,c.z,c.yaw,0);draw(c.mesh,m);for(const x of[-.98,.98])for(const z of[1.45,-1.45])draw(wheel,mul(m,model(x,.42,z,0,c.p*c.dir/.42%6.2832)))}
heroDraw(draw)}
const boxNoFloor=instanced(boxTris(),boxes.slice(1));
const I=model(0,0,0,0,0);
function render(dt){const hs=Math.hypot(P.vx,P.vz);
look_.idle+=dt;if(look_.idle>1.5&&hs>3){let d=P.yaw-look_.yaw;d=Math.atan2(Math.sin(d),Math.cos(d));if(Math.abs(d)<2.4)look_.yaw+=d*Math.min(1,dt*(P.rope?1.8:.9))}
camD+=((P.ground?5.6:8)-camD)*Math.min(1,dt*2);fovS+=(1.05+clamp((hs-12)/60,0,.3)-fovS)*Math.min(1,dt*3);
const at=[P.x,P.y+1.5,P.z];
const free=yaw=>{const cp=Math.cos(look_.pitch),d=[-Math.sin(yaw)*cp,Math.sin(look_.pitch),-Math.cos(yaw)*cp];
for(let q=.4;q<=camD;q+=.25){const x=at[0]+d[0]*q,y=at[1]+d[1]*q,z=at[2]+d[2]*q;if(y<.3||colliders.some(([a,b,c,e,h])=>h>7&&x>a-.3&&x<b+.3&&z>c-.3&&z<e+.3&&y<h+.3))return[Math.max(.6,q-.3),d]}return[camD,d]};
// perto de parede, gira um pouco a câmera para não colar no herói
let best=free(look_.yaw);if(best[0]<4)for(const o of[.4,-.4,.8,-.8,1.3,-1.3]){const c=free(look_.yaw+o);if(c[0]>best[0]+.5){best=c;if(c[0]>=4)break}}
camDist+=(best[0]-camDist)*Math.min(1,dt*(best[0]<camDist?20:4));const k=Math.min(camDist,best[0]);for(let i=0;i<3;i++)camDir[i]+=(best[1][i]-camDir[i])*Math.min(1,dt*10);
const eye=at.map((v,i)=>v+camDir[i]*k);
const asp=cv.width/cv.height,proj=persp(fovS,asp,.2,420),view=look(eye,at),vp=mul(proj,view);
const near=lamps.map(p=>[(p[0]-P.x)**2+(p[2]-P.z)**2,p]).sort((a,b)=>a[0]-b[0]);
for(let i=0;i<8;i++)lampU.set(near[i][1],i*3);
gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.depthMask(true);
// 1) reflexo planar
gl.bindFramebuffer(gl.FRAMEBUFFER,refl.f);gl.viewport(0,0,refl.w,refl.h);gl.clearColor(.09,.045,.14,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
scene(mul(vp,new Float32Array([1,0,0,0,0,-1,0,0,0,0,1,0,0,0,0,1])),eye,1);
// 2) cena principal
gl.bindFramebuffer(gl.FRAMEBUFFER,main.f);gl.viewport(0,0,main.w,main.h);gl.clear(gl.DEPTH_BUFFER_BIT);
gl.depthMask(false);gl.disable(gl.DEPTH_TEST);gl.useProgram(pSky.p);const t=Math.tan(fovS/2);
gl.uniform3f(pSky.u('uF'),-view[2],-view[6],-view[10]);gl.uniform3f(pSky.u('uR'),view[0]*t*asp,view[4]*t*asp,view[8]*t*asp);gl.uniform3f(pSky.u('uU'),view[1]*t,view[5]*t,view[9]*t);
gl.bindVertexArray(null);gl.drawArrays(gl.TRIANGLES,0,3);gl.enable(gl.DEPTH_TEST);gl.depthMask(true);
scene(vp,eye,0);
// luz volumétrica
gl.useProgram(pFx.p);gl.uniformMatrix4fv(pFx.u('uVP'),false,vp);gl.uniform3fv(pFx.u('uEye'),eye);gl.enable(gl.BLEND);gl.depthMask(false);
gl.uniformMatrix4fv(pFx.u('uModel'),false,I);gl.uniform1f(pFx.u('uMode'),0);gl.blendFunc(gl.ONE,gl.ONE);gl.bindVertexArray(vLamp.vao);gl.drawArrays(gl.TRIANGLES,0,vLamp.n);
// 3) brilho (bloom) e correção de cor
gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);gl.depthMask(true);gl.bindVertexArray(null);gl.activeTexture(gl.TEXTURE0);
gl.useProgram(pBlur.p);gl.uniform1i(pBlur.u('uT'),0);
let src=main;for(const[dst,dx,dy,cut]of[[b1,1/b1.w,0,HDR?1:.6],[b2,0,1/b1.h,0],[b1,2.5/b1.w,0,0],[b2,0,2.5/b1.h,0]]){
gl.bindFramebuffer(gl.FRAMEBUFFER,dst.f);gl.viewport(0,0,dst.w,dst.h);gl.bindTexture(gl.TEXTURE_2D,src.t);gl.uniform2f(pBlur.u('uD'),dx,dy);gl.uniform1f(pBlur.u('uCut'),cut);gl.drawArrays(gl.TRIANGLES,0,3);src=dst}
gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,cv.width,cv.height);gl.useProgram(pFinal.p);
gl.bindTexture(gl.TEXTURE_2D,main.t);gl.uniform1i(pFinal.u('uT'),0);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,b2.t);gl.uniform1i(pFinal.u('uB'),1);gl.drawArrays(gl.TRIANGLES,0,3)}

let prev=performance.now();
function frame(now){const dt=Math.min(.05,(now-prev)/1000);prev=now;step(dt/2);step(dt/2);animate(dt);render(dt);requestAnimationFrame(frame)}
requestAnimationFrame(frame);
window.jogo={P,cars,key,stick,look_,colliders,jump,shoot,release};
