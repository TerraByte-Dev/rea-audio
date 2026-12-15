// node examples/one-meow/build.cjs path/to/flip-folder path/to/new-output
// Only Node 18+ and FFmpeg. No browser automation or font installation.
const fs = require('node:fs'), path = require('node:path'), cp=require('node:child_process');
const {once}=require('node:events');
const [src,dest]=process.argv.slice(2);
if(!src||!dest) throw Error("Give the flip folder and a new destination");
const join=p=>path.join(dest,p);
const page=fs.readFileSync(path.join(src,'Play.html'),'utf8');
const data=JSON.parse(page.match(/^const data=(.*);$/m)[1]);
const doc=JSON.parse(fs.readFileSync(path.join(src,'flip.json'),'utf8'));
const episode=process.argv.includes('--episode')?JSON.parse(fs.readFileSync(path.join(src,'../episode.json'),'utf8')):null;
if(!episode&&(doc.input_sha256!=='f03862bbf71599e324b4091381acb34915f38fb459f0a3ae62413bd05c6ee4b5'||
 doc.arrangement!=='written demo'||doc.length!==1080000)) throw Error('Use the example source and default score.');
data.episode=episode;
const colors=JSON.parse(page.match(/colors=(\[.*?\]);/)[1].replaceAll("'",'"'));
const art=fs.readFileSync(path.join(__dirname,'stage.js'),'utf8');
const setup=`
$('show').hidden=false;
$('show').style.cursor='pointer';
$('show').title='Click the scene to play or pause';
$('show').onclick=()=>$('play').click();
$('show').getContext('2d').imageSmoothingEnabled=false;
data.episode=${JSON.stringify(episode).replaceAll('<','\\u003c')};
const paint=makeStage(data,colors);
let revealed=false,answer=null,answerAt=null;
const clean=s=>s.toUpperCase().replace(/[^A-Z0-9]/g,'');
scene=(t,solo)=>{
 $('show').getContext('2d').putImageData(new ImageData(paint(t,solo),360,360),0,0);
 if(!data.episode)return;
 if(!revealed&&t>=data.episode.reveal*60/data.episode.bpm){
   revealed=true;
   $('guess').textContent=data.episode.title+' / '+data.episode.artist;
   $('call').hidden=true;
   $('verdict').textContent=answer?(clean(answer)===clean(data.episode.title)?
     'You got it in '+answerAt.toFixed(1)+' seconds!':'Your guess was “'+answer+'”. Try a solo to pick out the melody.'):'Try a solo or make your own episode.';
 }
};
if(data.episode){
 const form=document.createElement('form');
 form.id='quiz';form.className='row';
 form.innerHTML='<button type="button" id="call">I know it</button><input id="entry" hidden maxlength="50" aria-label="Song title" placeholder="Song title"><button id="lock" hidden>Lock in</button><span id="verdict" aria-live="polite"></span>';
 $('seek').before(form);
 const clear=()=>{
   $('call').hidden=false;$('entry').hidden=$('lock').hidden=true;
   $('entry').value='';$('verdict').textContent='';$('guess').textContent='Can you name it?';
   revealed=false;answer=null;
 };
 $('reset').addEventListener('click',clear);
 $('call').onclick=()=>{
   if(!playing&&!offset){start();return}
   {
     answerAt=pos();stop();
     $('entry').hidden=$('lock').hidden=false;$('call').hidden=true;
     $('entry').focus();
   }
 };
 form.onsubmit=e=>{
   e.preventDefault();
   answer=$('entry').value.trim();
   $('entry').hidden=$('lock').hidden=true;
   $('verdict').textContent='Guess saved. The answer is coming up.';
   start();
 };
}
{
 const copy=document.createElement('button');
 copy.textContent='Make yours';
 $('download').after(copy);
 copy.onclick=()=>{
   const hint=data.episode&&!data.episode.solo_meow?
     'Use the rea-audio skill. Turn my short sound and my hook into a private guess-the-song video with rea-audio episode. Give me the player, kit and editable MIDI. Check the reveal and listen before sharing.':
     'Catify my attached song or MIDI with rea-audio cats in a fresh folder. If I gave you no song, run rea-audio cats for the One Meow demo. With the portable cat kit, use uv run --script run.py instead of rea-audio cats. Check playback and give me the local film, player, stems and editable MIDI. Keep everything private.';
   const field=document.createElement('textarea');
   field.readOnly=true;field.value=hint;field.rows=5;field.style.width='100%';
   field.setAttribute('aria-label','Copy this prompt for your agent');
   $('panel').append(field);field.select();copy.remove();
   if(navigator.clipboard)navigator.clipboard.writeText(hint).then(()=>{$('about').textContent='Prompt copied. Paste into your audio agent.'}).catch(()=>{});
 };
}
`;
const player=page.replace('// SCENE',()=>art+setup)
  .replace('One sound ·',episode?'Name the song ·':'One Meow ·')
  .replace('One sound. Six instruments.',episode?'<span id="guess">Can you name it?</span>':'One Meow')
  .replace('Offline preview · MP3',episode&&!episode.solo_meow?'Private preview · MP3':'CC0 recording by skymary · MP3 preview');
const draw=require('./stage.js')(data,colors);
const vertical=process.argv.includes('--vertical');
const scale=vertical?'scale=1080:1920:flags=neighbor':'scale=1080:1080:flags=neighbor';
const input=['-v','error','-n','-f','rawvideo','-pixel_format','rgba','-s',vertical?'360x640':'360x360'];
const picture=t=>vertical?draw.short(t):draw(t);
fs.mkdirSync(dest);
fs.writeFileSync(join(episode?'Play.html':'One Meow.html'),player);
fs.writeFileSync(join('Kit.zip'),Buffer.from(data.download,'base64'));
function poster(t,name){
 cp.execFileSync('ffmpeg',[...input,'-i','-','-frames:v','1','-vf',scale,join(name)],{input:picture(t)});
}
async function film(solo){
 // The web sampler plays a bar from the actual stems, synchronized to the same score.
 const fps=solo?32:vertical?30:60, start=solo?(solo==='source'?1.875:13.125):0;
 const seconds=solo?1.875:doc.length/doc.rate;
 const audio=solo?['-ss',String(start),'-t',String(seconds),'-i',path.join(src,'Stems',solo+'.wav'),
  '-af','afade=t=out:st=1.8:d=0.075']:['-i',path.join(src,'Mix.wav')];
 const child=cp.spawn('ffmpeg',[...input,'-r',String(fps),'-i','-',...audio,
  '-filter:v',solo?'scale=720:720:flags=neighbor,format=yuv420p':scale+',format=yuv420p','-c:v','libx264','-crf','14','-preset','fast',
  '-threads','5','-c:a','aac','-b:a','256k','-movflags','+faststart',join(solo?solo+'.mp4':episode?'Quiz.mp4':'One Meow.mp4')],
 {stdio:['pipe','inherit','inherit'],windowsHide:true});
 const result=once(child,'close');
 for(let i=0;i<Math.round(seconds*fps);i++){
   const pixels=Buffer.from(solo?draw(start+i/fps,solo):picture(i/fps));
   if(!child.stdin.write(pixels)) await once(child.stdin,'drain');
 }
 child.stdin.end();
 if((await result)[0]!==0)throw Error('Encoding failed.');
}
function teaser(){
 // Accelerated silent README preview. Source and six solos, then the ensemble.
 const frames=[];
 for(const [start,end,count] of [[0,1.875,20],[1.875,3.75,20],[3.75,13.125,60],[13.125,15,24]]){
   for(let i=0;i<count;i++)frames.push(Buffer.from(draw(start+(end-start)*i/count)));
 }
 const filter='split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=none';
 cp.execFileSync('ffmpeg',[...input,'-r','12','-i','-','-filter_complex',filter,'-loop','0',join('One-Meow.gif')],{input:Buffer.concat(frames)});
}
if(process.argv.includes('--solos')&&!episode){
 (async()=>{for(const role of [...data.roles,'source'])await film(role)})().catch(e=>{console.error(e);process.exitCode=1});
}else if(process.argv.includes('--teaser')){
 teaser();
}else if(process.argv.includes('--player-only')){
 console.log('Built One Meow.html');
}else if(episode){
 poster((episode.intro+.2)*60/episode.bpm,'Poster.png');
 film().catch(e=>{console.error(e);process.exitCode=1});
}else if(process.argv.includes('--proof')){
 [0.04,2.53,3.8,5.15,6.35,7.8,9.53,11.96,15.1].forEach((t,i)=>poster(t,'shot-'+i+'.png'));
}else{
 poster(15.1,'One Meow.png');
 if(!vertical)teaser();
 film().catch(e=>{console.error(e);process.exitCode=1});
}
