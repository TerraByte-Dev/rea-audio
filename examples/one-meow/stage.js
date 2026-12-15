// 360 x 360 pixel art, shared by the downloadable player and the film.
// Each cat listens to note starts in the exported score, not a second animation score.
function makeStage(data, colors, edition={}) {
 const w=360, frame=new Uint8ClampedArray(w*w*4), buf=new Uint32Array(frame.buffer);
 const black=0x100e23, cream=0xfff4d5, grey=0xafa3c5, dark=0x26213f;
 const ink=colors.map(x=>parseInt(x.slice(1),16));
 const names=['KICK','SNARE','HI-HAT','BASS','KEYS','LEAD','ORIGINAL'];
 const roles=[...data.roles,'source'], notes=roles.map(r=>data.events.filter(e=>e.role===r));
 const regions=roles.map(r=>data.recipes[r].regions.map(k=>data.regions[k]));
 const episode=data.episode;
 const peaks=data.waveform, bar=60/(episode?.bpm||128)*4;
 const countIn=episode&&!notes[5].some(e=>e.start<data.rate*bar*(episode.intro/4)-1);
 const font={
  '@':'0e11171517100e',t:'08081e08080906',d:'01010d1311110f',e:'00000e111f100e',v:'00001111110a04',
  A:'0e11111f111111',B:'1e11111e11111e',C:'0f10101010100f',D:'1e11111111111e',
  E:'1f10101e10101f',F:'1f10101e101010',G:'0f10101711110f',H:'1111111f111111',
  I:'1f04040404041f',J:'0702020212120c',K:'11121418141211',L:'1010101010101f',
  M:'111b1515111111',N:'11191513111111',O:'0e11111111110e',P:'1e11111e101010',
  Q:'0e11111115120d',R:'1e11111e141211',S:'0f10100e01011e',T:'1f040404040404',
  U:'1111111111110e',V:'11111111110a04',W:'1111111515150a',X:'11110a040a1111',
  Y:'11110a04040404',Z:'1f01020408101f','-':'0000001f000000','+':'0004041f040400',
  0:'0e11131519110e',1:'040c040404040e',2:'0e11010204081f',3:'1e01010e01011e',
  4:'02060a121f0202',5:'1f10101e01011e',6:'0e10101e11110e',7:'1f010204080808',
  8:'0e11110e11110e',9:'0e11110f01010e','.':'00000000000606','/':'01010204081010',
  '?':'0e110102040004','!':'04040404040004',"'":'04040000000000','&':'0c12140815120d'
 };
 function mix(a,b,r){
   const v=i=>Math.round(((a>>i)&255)*(1-r)+((b>>i)&255)*r);
   return v(16)*65536+v(8)*256+v(0);
 }
 function box(x,y,sx,sy,c){
   x=Math.round(x); y=Math.round(y);
   const start=Math.max(0,x),end=Math.min(w,x+sx);
   if(end<=start)return;
   const pix=(0xff000000|((c&255)<<16)|(c&65280)|(c>>16))>>>0;
   for(let j=Math.max(0,y);j<Math.min(y+sy,w);j++)buf.fill(pix,j*w+start,j*w+end);
 }
 function label(txt,x,y,k,c,thick=0){
   let xp=x-((txt.length*6-1)*k+thick)/2;
   for(const ch of txt){
     if(font[ch])for(let j=0;j<7;j++){
       const mask=parseInt(font[ch].slice(j*2,j*2+2),16);
       for(let i=0;i<5;i++)if(mask&(16>>i))box(xp+i*k,y+j*k,k+thick,k,c);
     }
     xp+=k*6;
   }
 }
 const rnd=n=>{let z=Math.sin(39.764*n+1.2)*123456.7;return z-Math.floor(z)};
 function star(x,y,s,c){box(x-s,y,2*s+1,1,c);box(x,y-s,1,2*s+1,c)}
 function skyline(gold=false){
   for(let y=0;y<331;y++){
     const t=Math.min(1,y/220);
     const skies=[[0x141026,0x4d315c,0xd16773],[0x0b1329,0x194066,0x5bbead],[0x110f34,0x5632a2,0xd269ef],[0x190d22,0x782350,0xf3825d]];
     const shade=gold?[0x231129,0x994457,0xffc461]:skies[((episode?.round||1)-1)%skies.length];
     box(0,y,w,1,t<.7?mix(shade[0],shade[1],t/.7):mix(shade[1],shade[2],(t-.7)/.3));
   }
   for(let i=0;i<122;i++)box(360*rnd(i),192*rnd(i+200),1,1,mix(0x50336a,0xffd5a2,rnd(i+98)));
   for(let j=-39;j<40;j++){
     const dx=Math.round(Math.sqrt(39*39-j*j));
     if(j<0||j%7<5)box(283-dx,140+j,dx*2,1,gold?mix(0xfff6ce,0xffba40,(j+40)/80):mix(0xffd78d,0xe48082,(j+40)/80));
   }
   for(let i=0;i<33;i++){
     const x=rnd(111+i)*360,y=115+rnd(234+i)*84;
     box(x,y,13+rnd(i)*64,2,0xac5f7b);box(x+12,y-2,9+rnd(i*7)*18,2,0xac5f7b);
   }
   for(let d=0;d<3;d++)for(let x=-2;x<364;){
     let n=x+100*d, width=10+Math.round(rnd(n)*23), y=138+Math.floor(d*27+rnd(n+51)*63);
     const wall=[0x623960,0x382a52,0x1d1a36][d];
     box(x,y,width,300-y,wall);
     if(rnd(n+3)<.5){box(x+3,y-5,7,6,wall);box(x+6,y-15,1,11,wall);box(x+6,y-16,1,1,0xff8396)}
     for(let a=3;a<width-2;a+=4)for(let b=3;b<270-y;b+=6){
       const q=rnd((x+a)*47+b);
       if(q>.5)box(x+a,y+b,2,3,mix(wall,q>.79?0xffb080:0xb481b4,q*.72));
     }
     x+=width+1;
   }
   box(0,278,w,69,black);
   box(0,277,w,2,0x493951);
 }
 skyline();
 const base=buf.slice();
 skyline(true);
 const sunrise=buf.slice();
 // Box geometry in sprite pixels. Paws, eyelids, ears and instruments have independent motion.
 function cat(x,y,k,i,h,t,key,hitNo){
   const accent=ink[i], peak=h>.52, dir=hitNo%2?1:-1;
   const [fur,shadow,patch]=[
    [0xf3904e,0xb5493b,0xce6137],[0xf0dfd4,0xb6899f,0x545167],
    [0x7675a5,0x403963,0x4e4873],[0x817199,0x483758,0x4f4267],
    [0xffd093,0xbd7560,0xdf9659],[0xf9ddd8,0xd98575,0xf18e52],
    [0xf39946,0xc05a33,0xd16a30]][i];
   const b=(u,v,r,s,c)=>box(x+k*u,y+k*v,r*k,s*k,c);
   const q=(u,v,r,s,c)=>{b(u-1,v-1,r+2,s+2,black);b(u,v,r,s,c)};
   const jump=Math.round(h*2), sway=Math.round(Math.sin(t*6+i)*.85);
   const asym=(i===1||i===5);
   // Tail curls behind the desk.
   const tail=Math.round(2*Math.sin(5*t+i));
   q(10,-8,6,3,fur);q(14,-10+tail,3,5-tail,patch);q(15,-13+tail,3,4,fur);b(15,-13+tail,3,2,cream);
   q(-9,-11-jump,18,11+jump,shadow);b(-7,-9-jump,14,8+jump,fur);
   b(-4,-9,8,9,cream);b(-7,-10-jump,14,2,accent);b(-1,-9-jump,2,2,0xffd466);
   const shift=-12-jump, L=(u,v,a,d,c)=>b(u+sway,v+shift,a,d,c);
   const Q=(u,v,a,d,c)=>q(u+sway,v+shift,a,d,c);
   // Thick outside silhouette, stepped ears and cheek tufts.
   Q(-11,-14,22,14,shadow);Q(-13,-11,26,10,shadow);Q(-10,-15,20,16,shadow);
   for(let side of [-1,1]){
     const anc=side<0?-11:11;
     for(let row=0;row<7;row++){
       const width=row+2;
       L(anc+(side<0?0:-width)-1,-20+row,width+2,3,black);
     }
   }
   L(-11,-14,22,14,fur);L(-13,-11,26,9,fur);L(-9,-15,18,15,fur);L(-9,0,18,1,shadow);
   for(let side of [-1,1]){
     const anc=side<0?-11:11;
     for(let row=0;row<7;row++){
       const width=row+2, u=anc+(side<0?0:-width);
       L(u,-19+row,width,2,asym&&side<0?patch:fur);
       if(row>1)L(anc+(side<0?1:1-width),-19+row,width-2,1,0xf49894);
     }
     const u=side<0?-13:10;
     L(u,-9,3,1,patch);L(u,-6,3,1,patch);
     L(side<0?-16:10,-4,6,1,cream);L(side<0?-15:11,-2,4,1,black);
   }
   if(asym){L(-11,-14,8,5,patch);L(-11,-12,6,6,patch);L(-10,-9,6,4,patch);L(-7,-8,4,4,fur)}
   else for(let j=-1;j<=1;j++)L(j*4-1,-15,2,j===0?5:3,patch);
   L(-7,-4,14,4,cream);L(-4,-5,8,1,cream);
   L(-10,-5,3,1,0xff8c91);L(7,-5,3,1,0xff8c91);
   const blink=(t+i*.53)%2.7<.085;
   if(i===3){
     L(-12,-9,24,1,black);
     for(let j of [-10,1]){L(j,-8,9,3,black);L(j+1,-5,7,1,black);L(j+2,-8,3,1,0x9e8bc0);L(j+1,-7,2,1,grey)}
   }else for(let j of [-8,5]){
     if(blink||peak&&i!==6){L(j,-8,3,1,black);L(j-1,-7,1,1,black);L(j+3,-7,1,1,black)}
     else{L(j,-9,3,4,black);L(j,-9,1,1,cream)}
   }
   L(-1,-5,2,1,black);
   if(h>.29||i===6&&h>.05){
     const wide=Math.round(2+h*2);L(-wide+1,-3,2*wide-2,2+Math.round(2*h),black);
     L(-wide+2,-2+Math.round(2*h),2*wide-4,1,0xfb7679);
   }else{L(-1,-4,2,1,black);L(-3,-3,2,1,black);L(1,-3,2,1,black)}
   if(i!==6){
     for(let j of [-15,12]){
       Q(j,-11,3,6,accent);L(j,-10,3,1,cream);L(j+1,-13,1,2,black);
     }
     L(-9,-17,18,2,black);L(-8,-17,16,1,accent);
   }
   const metal=mix(accent,black,.48);
   if(i===0||i===1){
     // Drum shell, hoops and lugs
     const lift=peak?1:0;
     q(-10,-5+lift,20,7,metal);q(-11,-6+lift,22,2,cream);
     b(-11,1,22,1,accent);
     for(let j of [-9,-5,4,8])b(j,-3+lift,1,4-lift,accent);
     if(i===0){q(-5,-4,10,7,cream);b(-4,-5,8,1,cream);b(-4,3,8,1,cream);b(1,0,2,2,black)}
   }else if(i===2){
     b(-1,-10,2,12,black);b(0,-8,1,11,cream);q(-10,-3,20,1,metal);
     q(-10,-6+Math.round(h*2),20,1,accent);b(-4,-7+Math.round(h*2),8,1,cream);
   }else if(i===3){
     q(-12,-5,13,7,accent);b(-10,-6,4,1,accent);b(-7,-3,22,2,black);q(13,-4,4,3,0xd99467);
     for(let j=-3;j<13;j+=3)b(j,-3,1,2,cream);
     b(-10,-4,4,4,metal);b(-11,-3,6,2,cream);
   }else if(i===4){
     q(-13,-5,26,7,metal);b(-12,-4,24,5,cream);
     for(let j=0;j<12;j++){if(peak&&(key+j)%6===0)b(j*2-12,-4,2,5,accent);b(j*2-11,-4,1,(j%4===1)?1:3,black)}
   }else{
     q(7,-7,2,9,0x7a6587);Q(5,-6,6,6,black);L(6,-6,4,5,accent);
     for(let j of [-5,-3])L(5,j,6,1,black);
   }
   for(let side of [-1,1]){
     let u=side===-1?-10:6,v=-6;
     if(i<3){
       v-=Math.round((dir===side?1-h:.6)*4);
       for(let j=0;j<6;j++)b(u+1-side*j,v+Math.round(j*(peak?.1:-.65)),2,1,cream);
     }else if(i===3){u+=side===1?-(key%5):1;v=-4}
     else if(i===4){u+=key%4-2;v=peak?-4:-7}
     else {v=side===-1?-5+Math.round(2*h):-3}
     q(u,v,4,3,cream);b(u+1,v+2,1,1,shadow);
   }
 }
 function draw(seconds,solo){
   const on=seconds*data.rate, t=seconds/bar;
   const beat=t*4, reveal=episode?episode.reveal:28, winner=episode&&beat>=reveal&&!solo;
   buf.set(winner?sunrise:base);
   const current=notes.map(list=>list.findLastIndex(e=>e.start<=on));
   const act=current.map((num,i)=>{
     const note=notes[i][num];
     if(!note||solo&&solo!==roles[i])return 0;
     const age=(on-note.start)/data.rate;
     if(i===6)return Math.min(1,1.9*(peaks[Math.floor((on-note.start)/data.samples*peaks.length)]||0));
     return Math.min(1,Math.exp(-age*(i>2?8:13))*note.velocity/93)
   });
   function player(x,y,k,i){
     const n=notes[i][current[i]],h=act[i];
     cat(x,y,k,i,h,seconds,n?.key||0,current[i]);
     if(h>.06){
       const s=(1-h)*k;
       for(let j of [-1,1]){
         const a=x+j*(14*k+3*s),b=y-25*k-6*s;
         star(a,b,Math.max(1,Math.round(k*h)),ink[i]);
         box(a+j*k,b-2*k,k,k,cream);
       }
     }
   }
   for(let j=0;j<16;j++){
     const bright=Math.sin(seconds*3+j*18);
     if(bright>.32)star(rnd(j+7)*355,rnd(j+333)*153,bright>.78?2:1,mix(0x37224f,cream,bright));
   }
   const roll=countIn&&!solo&&beat>=6&&beat<episode.intro;
   const group=roll?[0,1,2]:episode&&!solo&&beat>=3&&beat<Math.min(6,episode.intro??6)?(beat<4.5?[0,1,2]:[3,4]):null;
   const focus=solo?roles.indexOf(solo):episode?
     (beat<3?6:group?group[0]:beat<episode.intro?5:-1):
     (t<1||t>=7?-1:t<2?6:t<2.5?0:t<3?1:t<4?2:t<5?3:t<6?4:5);
   const sourceIntro=episode&&!solo&&beat<3;
   const title=roll?'READY?':group?(group.length===3?'DRUMS':'BASS+KEYS'):focus<0?(episode?(winner?episode.title:edition.question||'NAME IT'):'ONE MEOW'):sourceIntro?'ONE '+episode.sound:names[focus];
   const hue=winner?0xffe483:focus<0?cream:ink[focus];
   const scale=Math.min(focus<0?7:6,Math.floor(338/(title.length*6-1)));
   const yTop=Math.round((focus<0?38:35)-3.5*scale),bold=scale>3?2:0;
   if(winner){
     for(let i=0;i<7;i++){
       const age=((beat-reveal)+i*.72)%4/4;
       for(let j=0;j<12;j++){
         const angle=j*Math.PI/6+0.25;
         const sx=180+(i%2?1:-1)*(125+rnd(89+i)*50)+Math.cos(angle)*age*50;
         const sy=56+rnd(38+i)*95+Math.sin(angle)*age*50+age*age*19;
         if(sy>64||Math.abs(sx-180)>title.length*scale*3+8)
           star(sx,sy,age<.55?1:0,mix(j%2?0xffd445:cream,0x844159,age));
       }
     }
   }
   label(title,180,yTop+7,scale,0x0c0c20,bold);
   label(title,180,yTop+4,scale,winner?0xdd7717:focus<0?0xe97356:mix(hue,0x842952,.62),bold);
   label(title,180,yTop,scale,hue,bold);
   if(winner){
     const center=(beat-reveal)%4*125-10;
     for(let i=0;i<7*scale;i++)for(let j=0;j<9;j++){
       const x=Math.round(center-i/2+j),ix=(yTop+i)*w+x;
       if(x>0&&x<360&&buf[ix]===0xff83e4ff)buf[ix]=0xffe4ffff;
     }
   }
   const desc=['PITCH DROP + CLICK','4 TREBLE BURSTS','90 MS OF TREBLE',
    (regions[3][0][1]-regions[3][0][0])+' SAMPLE LOOP','3 DETUNED LOOPS',episode&&!episode.solo_meow?'PITCHED CLIP + LOOP':'PITCHED CRY + LOOP',
    (data.samples/data.rate).toFixed(2)+' SECOND RECORDING'];
   const line=sourceIntro?(edition.prompt||'GUESS THE SONG'):group?(group.length===3?'KICK  SNARE  HAT':desc[3]):focus<0?(episode?(winner?episode.artist:
    Math.ceil((reveal-beat)*60/episode.bpm)+' SECONDS LEFT'):(t<1?'MADE ALL OF THIS':'SIX INSTRUMENTS')):desc[focus];
   const top=focus<0?76:68;
   if(episode&&focus<0&&!winner){
     const start=edition.countFrom??episode.intro;
     const part=1-(beat-start)/(reveal-start);
     for(let j=0;j<8;j++)box(63+30*j,78,22,7,j<8*part?ink[(j+2)%6]:0x483151);
   }else{
     label(line,180,top+1,2,black);label(line,180,top,2,focus<0?0xffcb80:cream);
   }
   if(focus<0){
     if(beat>=reveal)for(let j=0;j<72;j++){
       const z=(beat-reveal)/4*(.51+rnd(j)*.41);
       let r=rnd(j+91),x=180+Math.sin(j*43)*(60+170*r)*z;
       let y=200-(315+320*r)*z+430*z*z;
       if(y>97&&y<298)box(x,y,1+Math.round(r*2),3,winner&&j%2?0xffd154:ink[j%6]);
     }
     for(let i=0;i<6;i++){
       let x=62+118*(i%3),y=i<3?173:279;
       box(x-53,y-2,106,28,black);box(x-52,y,104,25,dark);
       box(x-51,y,102,3,ink[i]);box(x-51,y+23,102,2,mix(ink[i],black,.6));
       label(names[i],x,y+6,2,ink[i]);
       player(x,y-7,2,i);
       if(episode){
         for(const e of notes[i]){
           const elapsed=(on-e.start)/data.rate;
           if(elapsed<0||elapsed>.46)continue;
           const dy=Math.round(elapsed*81);
           const sign=e.key%2?1:-1;
           const nx=x+sign*(34+Math.sin(elapsed*6)*9),ny=y-36-dy;
           const accent=mix(winner?0xffe37b:ink[i],0x653858,elapsed*1.35);
           if(elapsed<.35){
             box(nx,ny,5,3,accent);box(nx+3,ny-8,2,9,accent);box(nx+5,ny-8,3,2,accent);
           }else star(nx,ny,Math.round((.46-elapsed)*19),accent);
         }
       }
     }
   }else{
     const size=4;
     box(0,235,360,81,black);box(0,232,360,3,hue);
     if(group){
       if(group.length===3){
         for(let j=0;j<3;j++) player(61+119*j,217,3,j);
       }else{
         player(91,230,4,3);player(264,230,4,4);
       }
     }else player(180,230,size,focus);
     const selected=group?group.flatMap(i=>regions[i]):regions[focus];
     const cursor=(on-(notes[6][current[6]]?.start||0))/data.samples;
     for(let j=0;j<312;j++){
       const height=1+Math.round(peaks[Math.floor(j/312*peaks.length)]**.67*23);
       const lit=focus===6?cursor>j/312:selected.some(([a,b])=>j>=Math.round(a/data.samples*312)&&j<=Math.round(b/data.samples*312));
       box(j+24,272-height,1,height*2,lit?hue:0x72618c);
     }
     if(focus===6)box(24+312*Math.min(1,Math.max(0,cursor)),243,2,55,0xff9d60);
     else for(let [a,b] of selected){
       let l=24+Math.round(312*a/data.samples),width=Math.max(3,Math.round(312*(b-a)/data.samples));
       box(l,245,width>4?1:3,53,hue);
       box(l,245,width,1,hue);box(l,297,width,1,hue);
       box(l+width-1,245,1,53,hue);
       box(l+width/2-3,243,6,2,cream);box(l+width/2-3,298,6,2,cream);
     }
     label(focus===6?'SOURCE WAVEFORM':'TAKEN FROM THE '+(episode?.sound||'MEOW'),180,304,1,grey);
   }
   // The complete MIDI arrangement. No unrelated background music or decorative metering.
   box(0,315,w,45,black);
   notes.forEach((list,i)=>{
     const y=320+i*3;
     for(const e of list){
       const a=e.start/data.length,b=e.end/data.length;
       box(16+a*328,y,Math.max(1,Math.round((b-a)*328)),2,mix(ink[i],black,on<e.start?.66:0));
     }
   });
   box(16+on/data.length*328,317,1,26,cream);
   if(episode){
     label('REA-AUDIO',180,344,2,winner?0xffdd75:cream);
     label('ONE '+episode.sound,59,347,1,grey);
     label(Math.round(episode.bpm)+' BPM',314,347,1,grey);
   }else{label('REA-AUDIO',43,347,1,cream);label('128 BPM',321,347,1,cream)}
   if(edition.signature)label(edition.signature,180,344,2,0xffd773);
   return frame;
 }
 // Keep the player square. Compose the short in native pixels, with safe margins
 // around the cats and a scrolling piano roll keyed to the very same note starts.
 draw.short=seconds=>{
   const on=seconds*data.rate, beat=seconds/bar*4;
   const page=new Uint32Array(360*640);
   const reveal=episode?episode.reveal:28;
   const win=beat>=reveal;
   const hue=win?0xffd773:0x8fdcfb;
   const banner=episode?.round?'ROUND '+String(episode.round).padStart(2,'0'):'REA-AUDIO';
   draw(seconds);
   page.set(buf.subarray(0,315*360),360*128);
   box(0,0,360,360,black);
   for(let j=1;j<114;j++){
     const x=rnd(j+941)*360,y=rnd(j+725)*119;
     box(x,y,1,1,mix(black,hue,.24+.21*Math.sin(seconds*2+j)));
   }
   for(let x=0;x<110;x++){
     const amp=data.waveform[Math.floor(x*data.waveform.length/110)];
     const h=1+Math.round(amp**.68*20);
     const c=x/110<Math.min(1,seconds*data.rate/data.samples)?mix(black,hue,.6):grey;
     box(16+3*x,54-h,2,h*2,c);
   }
   label(edition.banner||(win?'MAKE YOUR OWN':banner),180,91,2,hue);
   for(const sign of [-1,1])star(180+sign*100,98,4+Math.round(2*Math.cos(beat*Math.PI*2)),hue);
   page.set(buf.subarray(0,360*128),0);
   box(0,0,360,360,black);
   for(const list of notes)for(const e of list){
     const x=(e.start-on)/data.rate*74+70;
     const len=(e.end-e.start)/data.rate*74;
     if(x+len<0||x>360)continue;
     const i=roles.indexOf(e.role), y=i<3?36+i*5:i===3?31:i===4?23:3+Math.round((85-e.key)*.65);
     box(x,y,Math.max(2,Math.round(len)),3,x<=70&&x+len>=70?cream:mix(ink[i],black,x>70?.25:.65));
   }
   box(70,2,1,49,cream);
   if(edition.signature){
     label('REA-AUDIO',127,64,2,grey);
     star(192,71,3,win?0xff895d:0x8fdcfb);
     label(edition.signature,245,64,2,win?hue:cream);
   }else label(win?'T8.DEV/CATS':'REA-AUDIO',180,64,win?3:2,win?hue:grey);
   page.set(buf.subarray(0,360*197),360*443);
   return new Uint8ClampedArray(page.buffer);
 };
 return draw;
}
if(typeof module!=='undefined')module.exports=makeStage;
