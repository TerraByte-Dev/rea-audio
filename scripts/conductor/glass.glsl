uniform vec4 modes;
uniform float blend;
float cym(vec2 v,vec2 mn){
 vec2 a=cos(v*mn.x*PI),b=cos(v*mn.y*PI);
 return a.x*b.y-b.x*a.y;
}
float field(vec2 v){
 float a=cym(v,modes.xy),b=cym(v,modes.zw);
 return mix(a,b,blend);
}
void main(){
 vec2 uv=(gl_FragCoord.xy-.5*size)/size.x;
 float cam=time/duration;
 float angle=.74-.54*smoothstep(.0,.36,cam)+.24*sin(time*.39);
 vec3 eye=vec3(0.,sin(angle)*3.,cos(angle)*3.);
 vec3 rd=ray(eye,vec3(0),uv,1.16+.43*exp(-.64*time)+.14*power);
 vec3 col=vec3(.003,.005,.009);
 // Lens looks down onto the plate with a shallow turn.
 vec2 p=uv*2.59/(1.+uv.y*.44*sin(angle));
 p.y/=cos(angle);
 p*=1.-.35*exp(-.75*time)-.04*power;
 float r=length(p);
 float theta=atan(p.y,p.x);
 float l=pow(abs(cos(theta*1.5+time*.32)),8.);
 vec3 rim=vec3(.92,.61,.25)*(.086+1.45*l);
 col+=vec3(.01,.023,.042)*exp(-r*r*1.4);
 if(r<1.087){
   col+=rim*(.13+.25*sin(r*640.)+.32*l);
   if(r<1.067)col=vec3(.008,.017,.023);
   if(r<1.045 && r>1.013)col+=rim*step(.78,cos(160.*theta));
   if(r<1.005)col=vec3(.004,.008,.014)+rim*.075;
   col+=rim*exp(-340.*abs(r-1.005))*1.8;
 }
 if(r<1.){
   p=rot(.38*time+.12*sin(time))*p;
   vec2 w=p*.57;
   float z=field(w);
   vec2 U=vec2(.002,0.);
   float grad=length(vec2(field(w+U.xy)-z,field(w+U.yx)-z));
   float dn=abs(z)*.003/max(.003,grad);
   float vib=power*.42+hit*.21;
   vec3 sand=mix(vec3(.09,1.17,1.55),vec3(1.5,.49,.1),.5+.5*cos(5.*r-1.8*time/duration*PI+1.4));
   col+=sand*.024*exp(-dn*19.)+rim*.04*r;
   for(int i=0;i<3;i++){
     vec2 q=p*(128.+float(i)*69.);
     vec2 cell=floor(q);
     float h=hash(cell);
     vec2 f=fract(q)-.15-.7*vec2(h,hash(cell+39.));
     f+=.095*vib*sin(time*42.+h*457.);
     float grain=exp(-dot(f,f)*(31.+62.*h));
     float intensity=exp(-dn*(122.-vib*62.)/(.1+h));
     col+=(sand+vec3(.53,.28,.12)*h)*grain*(intensity*(9.+power*7.)+.05*h+.2*vib*pow(h,8.));
   }
   col+=sand*(.21+power*.3)*exp(-dn*137.);
   col+=sand*.035*exp(-dn*27.)*power;
   col+=vec3(.32,.28,.24)*pow(1.-r,33.);
 }
 col+=rim*exp(-72.*abs(r-1.077))*.15;
 frag=vec4(finishColor(col,uv),1.);
}
