const el = s => document.querySelector(s)
const repo = 'https://github.com/TerraByte-Dev/rea-audio'
const views = {
  diff: ['Hear just the edit.', 'Two exports of Night Bus. Switch to A − B to pull out the lead.',
    ['Mix A','Bed B','A − B'], ['mix','bed','Difference'],
    'Both takes share the same backing. Subtraction leaves the new melody and its delay. This needs two aligned recordings.'],
  restore: ['Lose the hum.', 'One noisy keyboard take. Listen to what came out of it.',
    ['Noisy','Repaired','Removed'], ['noisy','Restored','Removed'],
    'We added an electrical buzz to the keys. The detector found 60, 120, 180 and 240 Hz in both channels. Listen for lost notes in Removed.'],
  arrange: ['Keep the climb.', 'A band score on 49 keys. Hear the same tune with two different left hands.',
    ['Held','Answer','Melody'], ['Held','Answer','Melody'],
    'Both phrases move down one octave together. At 9.33 seconds the bass changes from F to G while the top note rings. Try Answer to hear the left hand play between attacks.'],
  kit: ['Cut a playable kit.', 'One drum loop. Four slices. A new pattern at 120 BPM.',
    ['Break','New beat'], ['break','Groove'],
    'The sampler chose a kick, snare, hat and percussion hit from Pocket Break. Take the WAVs, SFZ, MIDI and slice times into your DAW.']
}
let id, take, duration, elapsed, start, ctx, clips, sources = [], playing, version = 0, local
let peaks = {}, recipe
const seek = el('#seek'), play = el('#play'), canvas = el('canvas')
function action(text, href, fn) {
  const node = document.createElement(href ? 'a' : 'button')
  node.textContent = text
  if (href) node.href = href
  if (fn) node.onclick = fn
  el('#actions').append(node)
  return node
}
function route() {
  const key = location.hash.slice(1)
  if (!Object.hasOwn(views,key) && id && key) return
  stop()
  id = Object.hasOwn(views,key) ? key : 'diff'
  clips = local = null
  el('#local').hidden = true
  el('#result').textContent = ''
  const [title, hint, labels, , note] = views[id]
  el('h1').textContent = title
  el('#hint').textContent = hint
  el('#status').textContent = note
  el('#song').textContent = id==='arrange' ? 'Four bars / 90 BPM' : id==='kit' ? 'Pocket Break / 120 BPM' : 'Night Bus / 120 BPM'
  elapsed = 0
  seek.max = duration = id==='arrange' ? 12 : id==='kit' ? 4 : 8
  el('#tracks').replaceChildren()
  labels.forEach((label,i)=>{
    const b = document.createElement('button')
    b.textContent = label
    b.onclick = () => select(i)
    el('#tracks').append(b)
  })
  document.querySelectorAll('nav a').forEach(a=>{
    if (a.hash==='#'+id) a.setAttribute('aria-current','page')
    else a.removeAttribute('aria-current')
  })
  el('#actions').replaceChildren()
  if(id==='diff') action('Use my files +',null,()=>{
    el('#local').hidden = !el('#local').hidden
    if(!el('#local').hidden) el('#local').scrollIntoView({block:'nearest'})
  })
  if(id==='diff') action('Written MIDI ↓','Lead.mid').download = ''
  if(id==='arrange') action('Band + piano MIDI ↓','Piano.zip')
  if(id==='kit'){
    action('Play pads ↗','Pads.html')
    action('Kit + MIDI ↓','Pocket.zip')
  }
  action('Get recipe ↓','#recipes',()=>pick(id))
  action('Download WAV ↓',views[id][3][0]+'.wav').id = 'save'
  el('#save').download = ''
  select(0)
  if(recipe) pick(id)
}
function select(i) {
  take = i
  Array.from(el('#tracks').children).forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
  if(!local) el('#save').href = views[id][3][i]+'.wav'
  for(const [j,{gain}] of sources.entries()) gain.gain.setTargetAtTime(i===j ? 1 : 0,ctx.currentTime,.004)
  draw()
}
function position() {
  return playing ? (elapsed+Math.max(0,ctx.currentTime-start))%duration : elapsed
}
function stop() {
  version++
  if(playing) elapsed = position()
  playing = false
  for(const {source} of sources) source.stop()
  sources = []
  play.textContent = '▶ Play'
  play.disabled = el('#subtract').disabled = false
}
function startLoop() {
  start = ctx.currentTime+.025
  sources = clips.map((buffer,i)=>{
    const source = ctx.createBufferSource(), gain = ctx.createGain()
    source.buffer = buffer
    source.loop = true
    source.loopEnd = duration
    gain.gain.value = i===take ? 1 : 0
    source.connect(gain).connect(ctx.destination)
    source.start(start,elapsed%duration)
    return {source,gain}
  })
  playing = true
  play.textContent = 'Ⅱ Pause'
  const ticket = version
  function frame(){
    if(ticket!==version) return
    draw()
    requestAnimationFrame(frame)
  }
  frame()
}
play.onclick = async()=>{
  if(playing) { stop(); draw(); return }
  const ticket = ++version
  play.disabled = el('#subtract').disabled = true
  play.textContent = 'Loading…'
  try {
    ctx ??= new AudioContext()
    await ctx.resume()
    if(ticket!==version) return
    const buffers = clips || await Promise.all(views[id][3].map(async name=>{
      const r = await fetch(name+'.wav')
      if(!r.ok) throw Error()
      return ctx.decodeAudioData(await r.arrayBuffer())
    }))
    if(ticket!==version) return
    clips = buffers
    play.disabled = el('#subtract').disabled = false
    startLoop()
  } catch {
    if(ticket===version) { stop(); el('#status').textContent = 'Playback failed. Retry or download the selected WAV.' }
  }
}
seek.oninput = ()=>{
  const resume = playing
  if(resume) stop()
  elapsed = Number(seek.value)
  if(resume) startLoop()
  else draw()
}
el('#reset').onclick = ()=>{
  el('#left').value = el('#right').value = ''
  history.replaceState(null,'','#diff')
  route()
}
el('#subtract').onclick = async()=>{
  const files = [el('#left').files[0], el('#right').files[0]]
  if(files.some(f=>!f || f.size>25e6)){
    el('#result').textContent = 'Select two WAVs up to 25 MB each.'
    return
  }
  stop()
  const ticket = version
  play.disabled = el('#subtract').disabled = true
  try{
    ctx ??= new AudioContext()
    const [a,b] = await Promise.all(files.map(async f=>ctx.decodeAudioData(await f.arrayBuffer())))
    if(ticket!==version) return
    if(a.numberOfChannels!==b.numberOfChannels || a.numberOfChannels>2) throw Error()
    const n = Math.min(a.length,b.length,30*ctx.sampleRate)
    if(n<ctx.sampleRate*.1) throw Error()
    const d = ctx.createBuffer(a.numberOfChannels,n,ctx.sampleRate)
    let peak = 1, nullPeak = 0
    for(let c=0;c<a.numberOfChannels;c++){
      const x=a.getChannelData(c), y=b.getChannelData(c), z=d.getChannelData(c)
      for(let i=0;i<n;i++){
        z[i] = x[i]-y[i]
        nullPeak=Math.max(nullPeak,Math.abs(z[i]))
        peak=Math.max(peak,nullPeak,Math.abs(x[i]),Math.abs(y[i]))
      }
    }
    clips = [a,b,d]
    local = clips.map(buf=>{
      const env = Array(480).fill(0)
      for(let c=0;c<buf.numberOfChannels;c++){
        const s=buf.getChannelData(c)
        for(let i=0;i<n;i++){
          s[i] *= .65/peak
          const j=Math.floor(i*480/n)
          env[j]=Math.max(env[j],255*Math.abs(s[i]))
        }
      }
      return env
    })
    elapsed=0
    seek.max=duration=d.duration
    el('#song').textContent='Local / A − B'
    el('#hint').textContent='A and B start at zero. All three previews share the same gain.'
    el('#status').textContent=el('#result').textContent=nullPeak===0 ?
      'Perfect cancellation in this preview. A − B is silent.' :
      'Difference peak before playback gain '+(20*Math.log10(nullPeak)).toFixed(1)+' dBFS. Check alignment if you still hear both takes.'
    el('#save').hidden=true
    el('[href="Lead.mid"]').hidden=true
    select(2)
  }catch{
    if(ticket===version) el('#result').textContent='Use matching mono or stereo WAVs at least 0.1 seconds long.'
  }finally{
    if(ticket===version) play.disabled = el('#subtract').disabled = false
  }
}
// Cache the point cloud for each measured envelope. Only the scan line moves.
const field=document.createElement('canvas')
let last, roll
function pianoRoll(notes,w,h,sec,scale){
  if(canvas.width!==w || canvas.height!==h){canvas.width=w;canvas.height=h}
  last=null
  const g=canvas.getContext('2d')
  g.clearRect(0,0,w,h)
  g.font=12*scale+'px monospace'
  for(const [beat,label] of [[0,'C'],[4,'G/B'],[8,'Am'],[12,'F'],[14,'G']]){
    const x=w*beat/18
    g.fillStyle='#443221'
    g.fillRect(x,h*.12,scale,h*.83)
    g.fillStyle='#ffbf85'
    g.fillText(label,x+4*scale,h*.1)
  }
  for(const [a,b,key,hand] of notes){
    const on=a<=sec && sec<b
    g.shadowBlur=on ? 16*scale : 0
    g.shadowColor=hand ? '#ff651c' : '#ffaa55'
    g.fillStyle=on ? '#fff3cc' : hand ? '#d76935' : '#ffc385'
    g.fillRect(w*a/12,h*(.18+(74-key)*.022),Math.max(1,w*(b-a)/12-2*scale),h*.019)
  }
  g.shadowBlur=0
  g.fillStyle='#fff5d2'
  g.fillRect(w*sec/12,h*.13,scale,h*.82)
}
fetch('roll.json').then(r=>r.json()).then(data=>{roll=data;draw()})
function draw(){
  const data=local ? local[take] : peaks[views[id][3][take]]
  const ratio=Math.min(devicePixelRatio,2)
  const w=Math.round(canvas.clientWidth*ratio), h=Math.round(canvas.clientHeight*ratio)
  if(!w || !h) return
  const sec=position()
  seek.value=sec
  el('#clock').textContent=sec.toFixed(2)+' / '+duration.toFixed(2)+' s'
  if(id==='arrange') return pianoRoll(roll?.[views[id][3][take]] || [],w,h,sec,ratio)
  if(!data) return
  if(last!==data || canvas.width!==w || canvas.height!==h){
    last=data
    field.width=canvas.width=w
    field.height=canvas.height=h
    const g=field.getContext('2d')
    const max=Math.max(...data,32)
    let seed=49
    const rand=()=> (seed=seed*16807%2147483647)/2147483647
    g.globalCompositeOperation='lighter'
    for(let i=0;i<data.length;i++){
      const a=(data[i]/max)**.69
      const x=(i+.5)*w/data.length
      const radius=h*.405*a
      g.fillStyle='#ff7b2518'
      g.fillRect(x,h/2-radius,ratio*.6,radius*2)
      for(let j=0;j<210*a*Math.min(1,canvas.clientWidth/910)+2;j++){
        const z=rand()*2-1
        const y=h/2+radius*z*(.6+rand()*.65)
        const dx=(rand()-.5)*(w/240+12*ratio*z*z)
        g.fillStyle=Math.abs(z)<.28?'#ffbc7260':Math.abs(z)<.68?'#ff802e61':'#ff4a193b'
        const size=ratio*(.45+rand()*1.25)
        if(j%47===0){g.font=8*ratio+'px monospace';g.fillText(String(i%10),x+dx,y)}
        else g.fillRect(x+dx,y,size,size)
      }
    }
    g.filter='blur('+5*ratio+'px)'
    g.globalAlpha=.65
    g.drawImage(field,0,0)
  }
  const c=canvas.getContext('2d')
  c.clearRect(0,0,w,h)
  c.drawImage(field,0,0)
  const x=w*sec/duration
  c.fillStyle='#ffe0a9'
  c.fillRect(x,h*.075,ratio,h*.85)
  c.fillRect(x-3*ratio,h*.075,7*ratio,3*ratio)
}
function pick(key){
  if(!recipe) return
  const [, ,title,goal,cmd,limit,anchor]=recipe.find(row=>row[0]===key)
  el('h3').textContent=title
  el('#goal').textContent=goal
  el('#limit').textContent=limit
  el('#guide').href=repo+'/blob/main/GUIDE.md#'+anchor
  el('pre').textContent=cmd.split('\n').map(line=>'uv run --python 3.11 '+line).join('\n')
  el('textarea').value=['Use '+repo+' in a fresh checkout or reuse the existing clone. Read skills/rea-audio/SKILL.md and check uv, Python 3.11, ffmpeg and ffprobe.',
    goal, 'Adapt these example commands to the input paths and use fresh output folders.', el('pre').textContent,
    limit,'Keep files local. Ask before model downloads. Verify the output and report what you measured, what you heard and what remains uncertain.'].join('\n')
  for(const b of el('#list').children) b.setAttribute('aria-pressed',b.id===key+'-recipe')
  el('#copy').textContent='Copy agent prompt'
}
el('#copy').onclick=async()=>{
  try{
    await navigator.clipboard.writeText(el('textarea').value)
    el('#copy').textContent='Copied ✓'
  }catch{
    el('details').open=true
    el('textarea').select()
    el('#copy').textContent='Copy selected text'
  }
}
route()
window.onhashchange=()=>{if(location.hash!=='#recipes') route()}
window.onresize=draw
fetch('wave.json').then(r=>r.json()).then(data=>{peaks=data;draw()})
fetch('recipes.json').then(r=>r.json()).then(data=>{
  recipe=data
  for(const [key,label] of recipe){
    const b=document.createElement('button')
    b.id=key+'-recipe'
    b.textContent=label
    b.onclick=()=>pick(key)
    el('#list').append(b)
  }
  pick(id)
  if(location.hash==='#recipes') el('#recipes').scrollIntoView()
})
