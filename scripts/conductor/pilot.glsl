float noise(float p){
 float u=floor(p);
 return mix(hash(vec2(u,1)),hash(vec2(u+1.,1)),smoothstep(0.,1.,fract(p)));
}
void main(){
 vec2 uv=floor(gl_FragCoord.xy/(size.x/360.))/vec2(360.,450.);
 float s=time/duration;
 vec3 top=mix(vec3(.025,.035,.16),vec3(.13,.018,.19),s);
 vec3 mid=mix(vec3(.47,.24,.66),vec3(.14,.3,.68),s);
 vec3 sun=vec3(1.,.69,.37);
 vec3 col=mix(top,mid,smoothstep(.93,.42,uv.y));
 col=mix(col,sun,smoothstep(.61,.27,uv.y));
 vec2 moon=(uv-vec2(.71-.32*s,.53+.045*sin(time*.5)))*vec2(1.,1.25);
 float r=length(moon);
 col+=vec3(.39,.14,.06)*exp(-r*6.);
 if(r<.182&& (moon.y>-.05 || mod(moon.y,.023)>.006))
    col=mix(vec3(1.,.52,.36),vec3(1.,.97,.61),smoothstep(-.12,.17,moon.y));
 vec2 star=uv*vec2(360,450)+vec2(time*7.,0);
 vec2 offset=abs(fract(star/36.)-.5);
 float h=hash(floor(star/36.));
 if(h>.38&&min(offset.x,offset.y)<.015&&max(offset.x,offset.y)<.023+h*.07)
    col+=.56*smoothstep(.46,.8,uv.y)*(.6+.4*sin(time*5.+h*45.));
 for(int j=0;j<4;j++){
   float k=float(j);
   float x=uv.x*5.+time*(.52+.45*k)+k*705.;
   float ht=.36-.058*k+noise(x*.43)*.126+.05*noise(x*1.75)+.018*noise(x*7.);
   ht=floor(ht*130.)/130.;
   if(uv.y<ht){
     col=mix(vec3(.405,.214,.52),vec3(.039,.034,.156),k/3.);
     if(uv.y>ht-.008)col+=vec3(.23,.056,.113);
     if(uv.y<.24-k*.035){
       float a=hash(vec2(floor(x*2.),k));
       col*=.58+.22*a;
       if(fract(x*12.)>.5 && fract(uv.y*92.)>.55&&hash(floor(vec2(x*12.,uv.y*92.)))>.79)col+=sun*.65;
     }
   }
 }
 col*=1.-.07*step(.5,fract(uv.y*225.));
 frag=vec4(col,1.);
}
