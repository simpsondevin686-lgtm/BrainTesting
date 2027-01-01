(() => {
const canvas=document.getElementById("world"),ctx=canvas.getContext("2d"),el=id=>document.getElementById(id);
const brain=new NeuralBrain(),restored=brain.load();
const W=900,H=620;let running=true,drag=false,steps=0,reward=0,lastDistance=null,lastWallDistance=null,saveTick=0,energy=.8,touchingTree=false,previousTreeContact=false;
const bug={x:450,y:310,a:Math.random()*Math.PI*2,gaze:0,v:0};
let trees=[{x:170,y:145,r:30},{x:710,y:155,r:32},{x:700,y:470,r:29},{x:195,y:475,r:27}];
const visit=new Uint16Array(14*10);
try{const saved=JSON.parse(localStorage.getItem("little-life-world-v5"));if(saved){bug.x=saved.x??bug.x;bug.y=saved.y??bug.y;bug.a=saved.a??bug.a;bug.gaze=saved.gaze??0;bug.v=saved.v??0;energy=saved.energy??energy;steps=saved.steps??0;if(Array.isArray(saved.visit)&&saved.visit.length===visit.length)visit.set(saved.visit);if(Array.isArray(saved.trees)&&saved.trees.length)trees=saved.trees;}}catch(e){}
function nearest(){let t=trees[0],d=Infinity;for(const q of trees){const n=Math.hypot(q.x-bug.x,q.y-bug.y);if(n<d){d=n;t=q}}return {t,d}}
function cell(){return Math.min(9,Math.floor(bug.y/H*10))*14+Math.min(13,Math.floor(bug.x/W*14))}
function sense(){
 const {t,d}=nearest(),bearing=Math.atan2(t.y-bug.y,t.x-bug.x)-bug.a-bug.gaze;
 // Four short-range ray sensors, relative to the creature's heading.
 // Each ray reports clear space (near 1) or a nearby wall (near 0).
 const wallAngles=[0,Math.PI/2,Math.PI,-Math.PI/2];
 const wall=wallAngles.map(offset=>{
   const angle=bug.a+offset,dx=Math.cos(angle),dy=Math.sin(angle);
   const hits=[];
   if(dx>1e-6)hits.push((W-18-bug.x)/dx);else if(dx< -1e-6)hits.push((18-bug.x)/dx);
   if(dy>1e-6)hits.push((H-18-bug.y)/dy);else if(dy< -1e-6)hits.push((18-bug.y)/dy);
   const distance=Math.min(...hits.filter(v=>v>=0));
   return Number.isFinite(distance)?Math.tanh(distance/180):1;
 });
 const treeSignals=trees.slice(0,4).map(q=>{const b=Math.atan2(q.y-bug.y,q.x-bug.x)-bug.a-bug.gaze;return Math.exp(-Math.hypot(q.x-bug.x,q.y-bug.y)/260)*Math.cos(b)});
 const treeDetails=[];for(let i=0;i<4;i++){const q=trees[i];if(q){const dx=q.x-bug.x,dy=q.y-bug.y,dist=Math.hypot(dx,dy),b=Math.atan2(dy,dx)-bug.a-bug.gaze;treeDetails.push(Math.sin(b),Math.cos(b),Math.min(1,dist/700),Math.exp(-dist/240));}else treeDetails.push(0,0,1,0);}
 const sectors=Array(8).fill(0);for(const q of trees){const b=Math.atan2(q.y-bug.y,q.x-bug.x)-bug.a-bug.gaze;const sector=(Math.round(((b+Math.PI*2)%(Math.PI*2))/(Math.PI/4))%8);sectors[sector]=Math.max(sectors[sector],Math.exp(-Math.hypot(q.x-bug.x,q.y-bug.y)/300));}
 const c=cell(),novelty=1/(1+visit[c]);
 const visitAround=[];for(let i=0;i<8;i++){const x=Math.min(13,Math.max(0,Math.floor(bug.x/W*14)+Math.round(Math.cos(i*Math.PI/4))));const y=Math.min(9,Math.max(0,Math.floor(bug.y/H*10)+Math.round(Math.sin(i*Math.PI/4))));visitAround.push(1/(1+visit[y*14+x]));}
 const edge=Math.min(bug.x,bug.y,W-bug.x,H-bug.y);
 const extras=[Math.min(1,trees.length/8),Math.max(0,1-d/260),Math.tanh(bug.v/2),energy<.25?1:0,Math.min(1,Math.abs(brain.dopamineTrace)),Math.min(1,steps/10000),Math.sin(bug.a*2),Math.cos(bug.a*2),Math.sin(bug.gaze),Math.cos(bug.gaze),Math.min(1,edge/200),Math.min(1,energy*2)];
 const vals=[Math.sin(bearing),Math.cos(bearing),Math.min(1,d/700),Math.sin(bug.a),Math.cos(bug.a),bug.v,bug.x/W-.5,bug.y/H-.5,...treeSignals,...wall,...treeDetails,...sectors,...visitAround,energy,novelty,brain.dopamineTrace,brain.dopamine,Math.sin(steps*.01),Math.cos(steps*.01),...extras];
 while(vals.length<64)vals.push(0);return vals.slice(0,64);
}
function saveAll(){const brainOK=brain.save();let worldOK=true;try{localStorage.setItem("little-life-world-v5",JSON.stringify({x:bug.x,y:bug.y,a:bug.a,gaze:bug.gaze,v:bug.v,energy,steps,visit:Array.from(visit),trees}));}catch(e){worldOK=false;}return brainOK&&worldOK;}
function update(){
 const {t,d}=nearest(),proximity=Math.max(0,1-d/260),c=cell(),novelty=1/(1+visit[c]);
 const treeContact=d<=t.r+19;
 const leftTree=previousTreeContact&&!treeContact;
 previousTreeContact=treeContact;
 touchingTree=treeContact;visit[c]=Math.min(65535,visit[c]+1);
 const progress=lastDistance===null?0:(lastDistance-d)/45;lastDistance=d;
 const wallDistance=Math.min(bug.x,bug.y,W-bug.x,H-bug.y);
 // Continuous wall-risk feedback begins well before physical contact.
 const danger=clamp((190-wallDistance)/190,0,1);
 const wallClearanceChange=lastWallDistance===null?0:clamp((wallDistance-lastWallDistance)/28,-1,1);
 lastWallDistance=wallDistance;
 // These are outcome rewards, not instructions to turn in a fixed direction.
 const exploreBonus=novelty*.002;
 const curiosityBonus=clamp(brain.predictionError*.012,0,.008);
 const treeReward=proximity*.055;
 const progressReward=clamp(progress*.055,-.045,.045);
 const dangerPenalty=danger*.14;
 const wallEscapeReward=wallClearanceChange*.035;
 const energyPenalty=energy<.2?.012:0;
 // Reward sustained contact, and make losing a rewarding contact noticeable.
 // This teaches a preference through consequences; it does not command the creature to stay.
 const treeStayReward=treeContact?.12:0;
 const treeExitPenalty=leftTree?.18:0;
 reward=clamp(progressReward+treeReward+exploreBonus+curiosityBonus+wallEscapeReward-dangerPenalty-energyPenalty-.006+treeStayReward-treeExitPenalty,-.35,.45);
 if(!drag){
   const action=brain.act(sense(),reward,treeContact?.35:0);
   bug.a+=action.turn*.16;
   bug.gaze=clamp(bug.gaze+action.gaze*.045,-.9,.9);
   bug.v=clamp((bug.v+action.thrust*.28)*.99,0,5.0);
   const nextX=bug.x+Math.cos(bug.a)*bug.v*2.5;
   const nextY=bug.y+Math.sin(bug.a)*bug.v*2.5;
   const hitX=nextX<18||nextX>W-18,hitY=nextY<18||nextY>H-18;
   bug.x=clamp(nextX,18,W-18);
   bug.y=clamp(nextY,18,H-18);
   // Resolve physical boundary contact instead of allowing endless wall pressure.
   if(hitX||hitY){
     bug.v=0;
     if(hitX)bug.a=Math.PI-bug.a;
     if(hitY)bug.a=-bug.a;
   }
   energy=clamp(energy-Math.abs(bug.v)*.00055+(proximity*.0022),0,1);
 } else {brain.last=null;}
 steps++;if(++saveTick%1200===0)saveAll();
 el("age").textContent=steps.toLocaleString();el("reward").textContent=brain.dopamine.toFixed(2);el("distance").textContent=Math.round(d)+" px";el("learn").textContent=brain.updates.toLocaleString();
 if(el("replay"))el("replay").textContent=brain.replay.length.toLocaleString();
 if(el("energy"))el("energy").textContent=Math.round(energy*100)+"%";
 if(el("curiosity"))el("curiosity").textContent=novelty.toFixed(2);
 if(el("mode"))el("mode").textContent=running?"Learning":"Paused";
}
function draw(){
 ctx.clearRect(0,0,W,H);ctx.fillStyle="#b8c9a3";ctx.fillRect(0,0,W,H);
 for(let i=0;i<100;i++){ctx.fillStyle="#526c4b22";ctx.beginPath();ctx.arc((i*137)%W,(i*83)%H,2,0,7);ctx.fill()}
 for(const t of trees){ctx.fillStyle="#755438";ctx.fillRect(t.x-5,t.y+8,10,27);ctx.fillStyle="#36824d";ctx.beginPath();ctx.arc(t.x,t.y,t.r,0,7);ctx.fill();ctx.fillStyle="#64ad67";ctx.beginPath();ctx.arc(t.x-8,t.y-8,t.r*.62,0,7);ctx.fill()}
 ctx.save();ctx.translate(bug.x,bug.y);ctx.rotate(bug.a);ctx.fillStyle="#3d8fd4";ctx.beginPath();ctx.ellipse(0,0,19,14,0,0,7);ctx.fill();ctx.fillStyle="#e9f6ff";ctx.beginPath();ctx.save();ctx.rotate(bug.gaze);ctx.arc(9,-5,4,0,7);ctx.fill();ctx.fillStyle="#172d40";ctx.beginPath();ctx.arc(10,-5,2,0,7);ctx.fill();ctx.restore();ctx.restore();requestAnimationFrame(draw);
}
function loop(){if(running)for(let i=0;i<2;i++)update();requestAnimationFrame(loop)}
function pos(e){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*W/r.width,y:(e.clientY-r.top)*H/r.height}}
canvas.style.touchAction="none";
canvas.addEventListener("pointerdown",e=>{const p=pos(e);if(Math.hypot(p.x-bug.x,p.y-bug.y)<140){e.preventDefault();drag=true;try{canvas.setPointerCapture(e.pointerId)}catch(err){}bug.v=0;brain.last=null}});

canvas.addEventListener("pointermove",e=>{if(drag){e.preventDefault();const p=pos(e),dx=p.x-bug.x,dy=p.y-bug.y;if(Math.hypot(dx,dy)>3)bug.a=Math.atan2(dy,dx);bug.x=clamp(p.x,18,W-18);bug.y=clamp(p.y,18,H-18);bug.v=0;brain.last=null;lastDistance=nearest().d}});

function release(){drag=false;lastDistance=nearest().d;lastWallDistance=Math.min(bug.x,bug.y,W-bug.x,H-bug.y)}canvas.addEventListener("pointerup",release);canvas.addEventListener("pointercancel",release);
el("run").onclick=()=>{running=!running;el("run").textContent=running?"⏸ Pause":"▶ Resume";el("mode").textContent=running?"Learning":"Paused"};
el("reset").onclick=()=>{localStorage.removeItem("little-brain-v5");localStorage.removeItem("little-brain-v6");localStorage.removeItem("little-life-world-v5");location.reload()};
el("save").onclick=()=>{const ok=saveAll();el("log").textContent=ok?"Brain, recurrent memory, replay samples, creature state, and exploration history saved.":"Could not save everything. Check available browser storage and try again."};
if(el("addTree"))el("addTree").onclick=()=>trees.push({x:60+Math.random()*(W-120),y:60+Math.random()*(H-120),r:22+Math.random()*10});
el("log").textContent=restored?"Restored learned weights, internal memory, and recent replay experiences.":"New 2,048-neuron brain. It learns continuously from rewards, exploration, and repeated experience.";
draw();loop();
})();