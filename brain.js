/*
 * 512-neuron continuous actor-critic brain.
 * 16 sensory neurons + 493 hidden neurons + 3 output neurons
 * (continuous turn, continuous thrust, predicted value).
 *
 * The TD prediction error is the dopamine-like teaching signal:
 * delta = reward + gamma * nextValue - currentValue.
 */
class NeuralBrain {
  constructor() {
    this.inputCount=16; this.hiddenCount=493; this.outputCount=3;
    this.w1=Array.from({length:493},()=>Array.from({length:16},()=> (Math.random()-.5)*.10));
    this.b1=Array(493).fill(0);
    this.w2=Array.from({length:3},()=>Array.from({length:493},()=> (Math.random()-.5)*.10));
    this.b2=[0,0,0]; this.last=null; this.updates=0; this.dopamine=0;
    this.gamma=.96; this.lr=.0008; this.sigma=.34;
  }
  forward(input) {
    const h=this.w1.map((row,i)=>Math.tanh(row.reduce((s,w,j)=>s+w*input[j],this.b1[i])));
    const z=this.w2.map((row,i)=>row.reduce((s,w,j)=>s+w*h[j],this.b2[i]));
    return {h,turn:Math.tanh(z[0]),thrust:Math.tanh(z[1]),value:z[2]};
  }
  act(input,reward) {
    const current=this.forward(input);
    if(this.last) this.learn(this.last,reward,current.value);
    const turn=clamp(current.turn+gaussian()*this.sigma,-1,1);
    const thrust=clamp(current.thrust+gaussian()*this.sigma,-1,1);
    this.last={input:input.slice(),h:current.h,turnMean:current.turn,thrustMean:current.thrust,turn,thrust,value:current.value};
    return {turn,thrust};
  }
  learn(s,reward,nextValue) {
    const delta=clamp(reward+this.gamma*nextValue-s.value,-1.5,1.5);
    this.dopamine=delta;
    const g1=delta*(s.turn-s.turnMean)/(this.sigma*this.sigma);
    const g2=delta*(s.thrust-s.thrustMean)/(this.sigma*this.sigma);
    const actorScale=this.lr;
    const criticScale=this.lr*.7;
    const hiddenGrad=Array(493).fill(0);
    for(let j=0;j<493;j++){
      const oldTurn=this.w2[0][j],oldThrust=this.w2[1][j],oldValue=this.w2[2][j];
      hiddenGrad[j]=g1*(1-s.turnMean*s.turnMean)*oldTurn+g2*(1-s.thrustMean*s.thrustMean)*oldThrust+delta*oldValue;
      this.w2[0][j]=clamp(oldTurn+actorScale*g1*(1-s.turnMean*s.turnMean)*s.h[j],-2,2);
      this.w2[1][j]=clamp(oldThrust+actorScale*g2*(1-s.thrustMean*s.thrustMean)*s.h[j],-2,2);
      this.w2[2][j]=clamp(oldValue+criticScale*delta*s.h[j],-2,2);
    }
    this.b2[0]=clamp(this.b2[0]+actorScale*g1*(1-s.turnMean*s.turnMean),-2,2);
    this.b2[1]=clamp(this.b2[1]+actorScale*g2*(1-s.thrustMean*s.thrustMean),-2,2);
    this.b2[2]=clamp(this.b2[2]+criticScale*delta,-3,3);
    for(let j=0;j<493;j++){
      const back=hiddenGrad[j]*(1-s.h[j]*s.h[j]);
      this.b1[j]=clamp(this.b1[j]+criticScale*back,-2,2);
      for(let k=0;k<16;k++)this.w1[j][k]=clamp(this.w1[j][k]+criticScale*back*s.input[k],-2,2);
    }
    this.updates++;
  }
  save(){try{localStorage.setItem("little-brain-save-v2",JSON.stringify({version:2,w1:this.w1,b1:this.b1,w2:this.w2,b2:this.b2,updates:this.updates}));return true}catch(e){return false}}
  load(){try{const d=JSON.parse(localStorage.getItem("little-brain-save-v2"));if(!d||d.version!==2||!Array.isArray(d.w1)||d.w1.length!==493)return false;Object.assign(this,d);this.last=null;return true}catch(e){return false}}
}
function gaussian(){let u=0,v=0;while(!u)u=Math.random();while(!v)v=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function clamp(v,a,b){return Math.max(a,Math.min(b,v))}