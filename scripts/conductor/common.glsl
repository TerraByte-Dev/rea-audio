#version 330
uniform vec2 size;
uniform float time, phase, power, peak, duration, hit, count, bass, air;
uniform sampler2D info;
out vec4 frag;
const float PI=3.14159265;
float hash(vec2 p){vec3 q=fract(p.xyx*vec3(.1031,.1030,.0973));q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
mat2 rot(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
vec3 ray(vec3 eye,vec3 aim,vec2 uv,float zoom){
 vec3 w=normalize(aim-eye),r=normalize(cross(w,vec3(0,1,0)));
 return normalize(w*zoom+r*uv.x+cross(r,w)*uv.y);
}
vec3 finishColor(vec3 col,vec2 uv){
 col=col/(1.+col);col=pow(col,vec3(.4545));
 col*=1.-.34*dot(uv,uv);
 return col+(hash(gl_FragCoord.xy+fract(time))-.5)*.023;
}
