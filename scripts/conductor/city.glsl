vec3 sky(vec3 d){
 float h=max(.0,d.y);
 vec3 c=mix(vec3(1.4,.345,.16),vec3(.036,.025,.118),smoothstep(-.1,.21,h));
 c=mix(c,vec3(.003,.006,.024),smoothstep(.15,.49,h));
 vec3 sun=normalize(vec3(-.41,.115,-1));
 float r=length(d-sun);
 c+=vec3(1.8,.83,.26)*exp(-7.*r);
 if(r<.097&&sin(d.y*380.)<.42+d.y*3.)c+=vec3(6.,2.,.66);
 return c;
}
void main(){
 vec2 uv=(gl_FragCoord.xy-.5*size)/size.x;
 float k=smoothstep(.0,1.,time/duration);
 vec3 eye=vec3(0.,5.35+1.7*sin(k*PI)-1.25*k,8.85+4.55*k);
 eye.xz=rot(.59-.99*k)*eye.xz;
 vec3 rd=ray(eye,vec3(0.,1.25+1.75*k,0.),uv,1.05+.09*k);
 vec3 col=sky(rd);
 float maxD=rd.y<-.001?-eye.y/rd.y:1000.;
 vec3 gp=eye+maxD*rd;
 vec2 street=gp.xz;
 vec2 lane=abs(fract(street)-.5);
 float road=max(lane.x,lane.y);
 if(maxD<100.){
  col=vec3(.004,.011,.02)+sky(reflect(rd,vec3(0,1,0)))*.05;
  float vel=lane.x>lane.y?street.y:street.x;
  vec3 car=mix(vec3(.015,.18,.27),vec3(2.,.84,.33),smoothstep(.85,1.,sin(vel*8.+time*5.)));
  col+=car*(smoothstep(.45,.49,road)+smoothstep(.37,.48,road)*.11);
  col+=vec3(.03,.1,.24)*exp(-abs(length(street)-mod(time*3.,8.))*5.);
 }
 vec2 cell=floor(eye.xz);
 vec2 inv=1./(rd.xz+1.e-7);
 vec2 stepDir=sign(rd.xz),sid=(cell+.5+.5*stepDir-eye.xz)*inv;
 float depth=maxD; vec3 n=vec3(0),loc=vec3(0);float H=0.,seed=0.,hot=0.,wid=0.;
 for(int i=0;i<56;i++){
  vec2 id=cell+.5;
  vec4 block=texelFetch(info,ivec2(clamp(cell+16.,vec2(0),vec2(31))),0);
  float r=hash(cell);
  float age=time-block.x;
  float height=block.y*smoothstep(0.,.33,age);
  if(length(id)>7.2)height=(.02+1.2*r)*smoothstep(7.,10.,length(id));
  if(height>.01){
   vec2 w=vec2(.28+.11*r);
   vec3 rad=vec3(w.x,height*.5,w.y);
   vec3 rel=eye-vec3(id.x,rad.y,id.y);
   vec3 a=(-rad-rel)/rd,b=(rad-rel)/rd;
   vec3 lo=min(a,b),hi=max(a,b);
   float t=max(max(lo.x,lo.y),lo.z);
   if(t<min(hi.x,min(hi.y,hi.z)) && t>0. && t<depth){
    depth=t;wid=w.x;n=-step(vec3(t-.0001),lo)*sign(rd);loc=rel+t*rd;
    H=height;seed=r;hot=exp(-5.*abs(age-.25));break;
   }
  }
  if(min(sid.x,sid.y)>min(45.,depth))break;
  if(sid.x<sid.y){sid.x+=abs(inv.x);cell.x+=stepDir.x;}else{sid.y+=abs(inv.y);cell.y+=stepDir.y;}
 }
 if(H>0.){
  vec3 neon=seed<.54?vec3(.06,1.24,1.82):vec3(2.1,.47,.12);
  if(seed>.91)neon=vec3(1.34,.21,1.25);
  float y=loc.y+H*.5;
  float side=n.x!=0.?loc.z:loc.x;
  vec2 panel=vec2((side+wid)*11.,y*8.);
  vec2 f=abs(fract(panel)-.5);
  float window=smoothstep(.46,.29,f.x)*smoothstep(.44,.19,f.y);
  float a=hash(floor(panel)+seed*32.);
  col=vec3(.006,.013,.038)*(.54+seed);
  col+=vec3(.081,.012,.024)*max(0.,-n.x);
  col+=neon*window*step(.59,a)*(.23+.59*a+.48*air);
  col+=neon*(.22+.54*bass)*exp(-abs(side-wid+.045)*85.);
  col+=neon*(.42+hot*5.)*smoothstep(H-.115,H,y);
  if(n.y>.5){
   float edge=wid-max(abs(loc.x),abs(loc.z));
   col=vec3(.025,.045,.085)+neon*(exp(-edge*66.)*(.84+bass)+hot*1.7);
   col+=neon*step(.77,seed)*smoothstep(.018,.0,abs(length(loc.xz)-.165));
  }
  col*=.4+.6*smoothstep(0.,1.,y);
 }
 if(H>0.){
    col+=vec3(.084,.028,.011)*smoothstep(.44,.5,fract(loc.y*1.05))*.23;
 }
 float haze=smoothstep(11.+k*6.,34.,depth);
 if(depth<100.)col=mix(col,sky(rd)*.68,haze);
 frag=vec4(finishColor(col,uv),1.);
}
