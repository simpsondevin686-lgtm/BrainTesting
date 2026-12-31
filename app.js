(() => {
const canvas=document.getElementById("world"),ctx=canvas.getContext("2d");
const el=id=>document.getElementById(id);
const brain=new NeuralBrain();const restored=brain.load();
const W=900,H=620;let running=true,drag=false,steps=0,reward=0,saveTick=0;
const bug={x:450,y:310,a:Math.random()*6.28,v:0};
let trees=[{x:170,y:145,r:30},{x:710,y:155,r:32},{x:700,y:470,r:29},{x:195,y:475,r:27}];
const actions=[-.25,-.14,0,.14,.25,-.18,0,.18],push=[.1,.18,.28,.18,.1,-.08,.35,.35];
function nearest(){let t=trees[0],d=1e9;for(const q of trees){const n=Math.hypot(q.x-bug.x,q.y-bug.y);if(n<d){d=n;t=q}}return {t,d}}
function inputs(){const {t,d}=nearest(),b=Math.atan2(t.y-bug.y,t.x-bug.x)-bug.a;return [Math.sin(b),Math.cos(b),Math.min(1,d/700),Math.sin(bug.a),Math.cos(bug.a),bug.v,bug.x/W-.5,bug.y/H-.5]}
function update(){const {d}=nearest();reward=Math.max(0,1-d/390);if(!drag){const a=brain.act(inputs(),reward*.1-.015);bug.a+=actions[a];bug.v=clamp(bug.v*.9+push[a]*.1,-.35,2);bug.x=clamp(bug.x+Math.cos(bug.a)*bug.v*2.2,18,W-18);bug.y=clamp(bug.y+Math.sin(bug.a)*bug.v*2.2,18,H-18)}steps++;saveTick++;if(saveTick%180===0)brain.save();el("age").textContent=steps.toLocaleString();el("reward").textContent=reward.toFixed(2);el("distance").textContent=Math.round(d)+" px";el("learn").textContent=brain.updates.toLocaleString()}
function draw(){ctx.clearRect(0,0,W,H);ctx.fillStyle="#b8c9a3";ctx.fillRect(0,0,W,H);
 for(let i=0;i<100;i++){ctx.fillStyle="#526c4b22";ctx.beginPath();ctx.arc((i*137)%W,(i*83)%H,2,0,7);ctx.fill()}
 for(const t of trees){ctx.fillStyle="#755438";ctx.fillRect(t.x-5,t.y+8,10,27);ctx.fillStyle="#36824d";ctx.beginPath();ctx.arc(t.x,t.y,t.r,0,7);ctx.fill();ctx.fillStyle="#64ad67";ctx.beginPath();ctx.arc(t.x-8,t.y-8,t.r*.62,0,7);ctx.fill()}
 ctx.save();ctx.translate(bug.x,bug.y);ctx.rotate(bug.a);ctx.fillStyle="#3d8fd4";ctx.beginPath();ctx.ellipse(0,0,19,14,0,0,7);ctx.fill();ctx.fillStyle="#e9f6ff";ctx.beginPath();ctx.arc(9,-5,4,0,7);ctx.fill();ctx.fillStyle="#172d40";ctx.beginPath();ctx.arc(10,-5,2,0,7);ctx.fill();ctx.restore();requestAnimationFrame(draw)}
function loop(){if(running)for(let i=0;i<2;i++)update();requestAnimationFrame(loop)}
function pos(e){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*W/r.width,y:(e.clientY-r.top)*H/r.height}}
canvas.addEventListener("pointerdown",e=>{const p=pos(e);if(Math.hypot(p.x-bug.x,p.y-bug.y)<38){drag=true;canvas.setPointerCapture(e.pointerId);bug.v=0}});
canvas.addEventListener("pointermove",e=>{if(drag){const p=pos(e),dx=p.x-bug.x,dy=p.y-bug.y;if(Math.hypot(dx,dy)>3)bug.a=Math.atan2(dy,dx);bug.x=p.x;bug.y=p.y;bug.v=0}});
function release(){drag=false}canvas.addEventListener("pointerup",release);canvas.addEventListener("pointercancel",release);
el("run").onclick=()=>{running=!running;el("run").textContent=running?"⏸ Pause":"▶ Resume";el("mode").textContent=running?"Learning":"Paused"};
el("reset").onclick=()=>{localStorage.removeItem("little-brain-save");location.reload()};
el("save").onclick=()=>{const ok=brain.save();el("log").textContent=ok?"Brain saved in this browser.":"This browser blocked local saving."};
el("log").textContent=restored?"Saved brain restored. It can continue learning.":"New brain: its connections start random and change with reward.";
draw();loop();
})();