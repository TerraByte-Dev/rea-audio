uniform vec3 ball;
vec3 env(vec3 d){
 vec3 sky=mix(vec3(.012,.018,.028),vec3(.11,.055,.026),d.y*.5+.5);
 sky+=vec3(2.,.83,.22)*pow(max(dot(d,normalize(vec3(-1,.4,-.3))),0.),30.);
 sky+=vec3(4.,3.8,3.5)*smoothstep(.95,.99,d.y)*(.3+.7*step(0.,cos(d.x*37.)));
 sky+=vec3(.38,.63,1.1)*smoothstep(.88,.94,d.x)*smoothstep(-.1,.4,d.y);
 sky+=vec3(1.,.51,.25)*smoothstep(.985,1.,sin(d.x*8.+d.z*5.))*smoothstep(0.,.4,d.y);
 sky+=vec3(.86,.54,.32)*pow(1.-abs(d.y),12.);
 return sky;
}
float box(vec3 p,vec3 b){vec3 q=abs(p)-b;return min(max(q.x,max(q.y,q.z)),0.)+length(max(q,0.));}
float keyZ(float i){return (texelFetch(info,ivec2(int(clamp(i,0.,count-1.)),0),0).r-.5)*1.33;}
float keyDist(vec3 p,float i){
 vec3 v=p-vec3(i,-.46*i-.135,keyZ(i));
 float a=box(v,vec3(.41,.088,1.56))-.046;
 float b=box(v+vec3(0,.19,0),vec3(.39,.078,1.47))-.029;
 float c=box(v+vec3(0,.34,0),vec3(.295,.05,1.2))-.021;
 float rod=length(vec2(v.x,abs(v.z)-1.02))-.058;
 float shape=min(a,min(b,min(c,max(rod,v.y+.38))));
 return shape;
}
vec2 dist(vec3 p){
 float i=clamp(floor(p.x+.5),0.,count-1.);
 float val=keyDist(p,i);
 float lower=max(0.,i-1.);
 float upper=min(count-1.,i+1.);
 float a=keyDist(p,lower),b=keyDist(p,upper);
 float nearID=a<val?lower:i;
 if(b<min(a,val))nearID=upper;
 return vec2(min(1.01,min(b,min(a,val))),nearID);
}
vec3 normal(vec3 p){
 vec2 e=vec2(.002,0.);
 return normalize(vec3(dist(p+e.xyy).x-dist(p-e.xyy).x,dist(p+e.yxy).x-dist(p-e.yxy).x,dist(p+e.yyx).x-dist(p-e.yyx).x));
}
void main(){
 vec2 uv=(gl_FragCoord.xy-.5*size)/size.x;
 float follow=min(count-1.,phase);
 float pull=smoothstep(.5,.92,time/duration);
 float turn=.45*sin(time*.47);
 vec3 aim=vec3(follow,-follow*.46+.57,0);
 vec3 eye=aim+vec3(2.3+3.*turn,3.1+pull*2.7,6.2+pull*2.6);
 vec3 rd=ray(eye,aim,uv,1.47-.19*pull);
 vec3 col=vec3(.004,.011,.027)+vec3(.023,.019,.013)*max(0.,1.-length(uv+vec2(.33,-.22)));
 vec2 df=uv+vec2(phase*.017,time*.013);
 for(int j=1;j<=3;j++){
  vec2 u=df*(13.+float(j)*7.);float r=hash(floor(u));
  col+=vec3(1.,.56,.22)*smoothstep(.83,1.,r)*exp(-length(fract(u)-.5)*(22.+r*52.));
 }
 vec3 oc=eye-ball;float b=dot(oc,rd),q=b*b-dot(oc,oc)+.32*.32;
 float tb=q>0.?-b-sqrt(q):1e4;
 float t=.05;vec2 f;
 for(int i=0;i<86;i++){
  vec3 p=eye+rd*t;
  f=dist(p);
  if(f.x<.0015||t>24.||t>tb)break;
  t+=max(.002,f.x*.92);
 }
 vec3 p=eye+rd*t;
 vec3 sun=normalize(vec3(-.5,1.,.5));
 if(tb<=t+.002 && tb<24.){
  vec3 n=normalize(eye+rd*tb-ball),r=reflect(rd,n);
  col=vec3(1.,.39,.048)*(.14+env(r)*2.65);
  col+=vec3(12.,6.,2.)*pow(max(dot(r,sun),0.),64.)+vec3(.7,.25,.04)*pow(1.+dot(n,rd),3.);
  col+=vec3(1,.45,.13)*hit*max(0.,-n.y);
 }else if(t<24.&&f.x<.002){
  vec3 n=normal(p),r=reflect(rd,n); float i=f.y;
  float h=p.y+.46*i;
  vec3 base=h>-.27?vec3(.89,.837,.746):h>-.31?vec3(.39,.15,.04):vec3(.022,.027,.043);
  float lit=exp(-abs(phase-i)*3.3);
  if(h<-.48)base=vec3(.22,.112,.041);
  float shade=1.-.75*exp(-6.*dot(p.xz-ball.xz,p.xz-ball.xz)-max(0.,ball.y-p.y-.32)*2.);
  col=base*(.18+max(dot(sun,n),0.)*.94)*shade + env(r)*(.065+.34*pow(1.+dot(rd,n),4.));
  col+=vec3(1.,.37,.052)*lit*(.26+hit*2.);
  if(h<-.25&&h>-.37)col+=vec3(1,.32,.044)*(.2+2.*lit);
  col*=exp(-.15*max(0.,length(p.xz-aim.xz)-1.5)-.48*max(0.,aim.y-p.y-1.6));
 }
 if(tb>t&&q<0.){
   vec3 rayPt=eye+rd*(-b);
   float sparks=0.;
   for(int h=0;h<14;h++){
     float ang=float(h)*2.399;
     float a=1.-hit;
     vec3 off=vec3(cos(ang)*(.23+a*.56),-.27+sin(PI*a)*(.2+.31*hash(vec2(h,5))),sin(ang)*(.32+a*.7));
     vec3 delta=rayPt-ball-off;
     float dd=length(delta-dot(delta,rd)*rd);
     sparks+=exp(-dd*98.)*hit;
   }
   col+=vec3(6.,3.,.5)*sparks;
 }
 col+=vec3(1.,.4,.07)*exp(-max(0.,-q)*3.)*.087*hit;
 frag=vec4(finishColor(col,uv),1.);
}
