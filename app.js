(() => {
const canvas=document.getElementById("world"),ctx=canvas.getContext("2d"),el=id=>document.getElementById(id);
const brain=new NeuralBrain(),restored=brain.load();
const W=900,H=620;let running=true,drag=false,steps=0,reward=0,lastDistance=null,saveTick=0;
const bug={x:450,y:310,a:Math.random()*Math.PI*2,v:0};
let trees=[{x:170,y:145,r:30},{x:710,y:155,r:32},{x:700,y:470,r:29},{x:195,y:475,r:27}];
function nearest(){let t=trees[0],d=Infinity;for(const q of trees){const n=Math.hypot(q.x-bug.x,q.y-bug.y);if(n<d){d=n;t=q}}return {t,d}}
function sense(){const {t,d}=nearest(),bearing=Math.atan2(t.y-bug.y,t.x-bug.x)-bug.a;
 const wallAngles=[0,Math.PI/2,Math.PI,-Math.PI/2];
 const wall=wallAngles.map(a=>{const dx=Math.cos(a+bug.a),dy=Math.sin(a+bug.a);const tx=dx>0?(W-18-bug.x)/dx:dx<0?(18-bug.x)/dx:Infinity;const ty=dy>0?(H-18-bug.y)/dy:dy<0?(18-bug.y)/dy:Infinity;return Math.tanh(Math.min(Math.abs(tx),Math.abs(ty))/180)});
 const treeSignals=trees.slice(0,4).map(q=>{const b=Math.atan2(q.y-bug.y,q.x-bug.x)-bug.a;return Math.exp(-Math.hypot(q.x-bug.x,q.y-bug.y)/260)*Math.cos(b)});
 const nearestSignals=[Math.sin(bearing),Math.cos(bearing),Math.min(1,d/700)];
 return [...nearestSignals,Math.sin(bug.a),Math.cos(bug.a),bug.v,bug.x/W-.5,bug.y/H-.5,...treeSignals,...wall,brain.dopamineTrace,Math.tanh(brain.dopamine),Math.min(1,Math.abs(bug.v)/2)];
}
function update(){const {d}=nearest(),proximity=Math.max(0,1-d/390);let progress=lastDistance===null?0:(lastDistance-d)/45;lastDistance=d;
 reward=clamp(progress*.055+proximity*.012-.002,-.08,.08);
 if(!drag){const action=brain.act(sense(),reward);bug.a+=action.turn*.19;bug.v=clamp(bug.v+action.thrust*.075,-.65,2.2);bug.x=clamp(bug.x+Math.cos(bug.a)*bug.v*2.1,18,W-18);bug.y=clamp(bug.y+Math.sin(bug.a)*bug.v*2.1,18,H-18)}
 steps++;if(++saveTick%180===0)brain.save();
 el("age").textContent=steps.toLocaleString();el("reward").textContent=brain.dopamine.toFixed(3);el("distance").textContent=Math.round(d)+" px";el("learn").textContent=brain.updates.toLocaleString();
}
function draw(){ctx.clearRect(0,0,W,H);ctx.fillStyle="#b8c9a3";ctx.fillRect(0,0,W,H);
 for(let i=0;i<100;i++){ctx.fillStyle="#526c4b22";ctx.beginPath();ctx.arc((i*137)%W,(i*83)%H,2,0,7);ctx.fill()}
 for(const t of trees){ctx.fillStyle="#755438";ctx.fillRect(t.x-5,t.y+8,10,27);ctx.fillStyle="#36824d";ctx.beginPath();ctx.arc(t.x,t.y,t.r,0,7);ctx.fill();ctx.fillStyle="#64ad67";ctx.beginPath();ctx.arc(t.x-8,t.y-8,t.r*.62,0,7);ctx.fill()}
 ctx.save();ctx.translate(bug.x,bug.y);ctx.rotate(bug.a);ctx.fillStyle="#3d8fd4";ctx.beginPath();ctx.ellipse(0,0,19,14,0,0,7);ctx.fill();ctx.fillStyle="#e9f6ff";ctx.beginPath();ctx.arc(9,-5,4,0,7);ctx.fill();ctx.fillStyle="#172d40";ctx.beginPath();ctx.arc(10,-5,2,0,7);ctx.fill();ctx.restore();requestAnimationFrame(draw)}
function loop(){if(running)for(let i=0;i<2;i++)update();requestAnimationFrame(loop)}
function pos(e){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*W/r.width,y:(e.clientY-r.top)*H/r.height}}
canvas.addEventListener("pointerdown",e=>{const p=pos(e);if(Math.hypot(p.x-bug.x,p.y-bug.y)<38){drag=true;canvas.setPointerCapture(e.pointerId);bug.v=0}});
canvas.addEventListener("pointermove",e=>{if(drag){const p=pos(e),dx=p.x-bug.x,dy=p.y-bug.y;if(Math.hypot(dx,dy)>3)bug.a=Math.atan2(dy,dx);bug.x=p.x;bug.y=p.y;bug.v=0;lastDistance=nearest().d}});
function release(){drag=false;lastDistance=nearest().d}canvas.addEventListener("pointerup",release);canvas.addEventListener("pointercancel",release);
el("run").onclick=()=>{running=!running;el("run").textContent=running?"⏸ Pause":"▶ Resume";el("mode").textContent=running?"Learning":"Paused"};
el("reset").onclick=()=>{localStorage.removeItem("little-brain-save-v3");location.reload()};
el("save").onclick=()=>{const ok=brain.save();el("log").textContent=ok?"1,024-neuron brain saved in this browser.":"This browser blocked local saving."};
el("log").textContent=restored?"Saved 1,024-neuron brain restored. Continuous motor control and dopamine-sensitive emotion neurons are active.":"Fresh 1,024-neuron brain: random initial connections, continuous motor output, and dopamine-based reward learning.";
draw();loop();
})();