/*
 * Little Life v3 — 1,024-neuron continuous actor-critic brain.
 * 16 sensory + 880 association + 64 dopamine-sensitive emotion + 64 motor = 1,024.
 * Motor population is decoded into continuous turn/thrust values; no preset movement list.
 * Dopamine is a temporal-difference reward prediction error, not a literal chemical.
 */
class NeuralBrain {
  constructor() {
    this.sensory=16; this.association=880; this.emotionCount=64; this.motorCount=64;
    this.wSense=matrix(880,16,.075); this.bSense=Array(880).fill(0);
    this.wEmotion=matrix(64,881,.065); this.bEmotion=Array(64).fill(0);
    this.wMotor=matrix(64,64,.075); this.bMotor=Array(64).fill(0);
    this.readout=matrix(3,64,.08); this.readoutBias=[0,0,0];
    this.dopamineWeights=Array.from({length:64},()=>.15+Math.random()*.25);
    this.dopamine=0; this.dopamineTrace=0; this.updates=0; this.last=null;
    this.gamma=.97; this.lr=.00022; this.sigma=.32;
  }
  forward(input,dopamineSignal=this.dopamineTrace) {
    const h=this.wSense.map((r,i)=>Math.tanh(dot(r,input)+this.bSense[i]));
    const emotionInput=h.concat([clamp(dopamineSignal,-1,1)]);
    const e=this.wEmotion.map((r,i)=>Math.tanh(dot(r,emotionInput)+this.bEmotion[i]+this.dopamineWeights[i]*dopamineSignal));
    const m=this.wMotor.map((r,i)=>Math.tanh(dot(r,e)+this.bMotor[i]));
    const z=this.readout.map((r,i)=>dot(r,m)+this.readoutBias[i]);
    return {h,e,m,turn:Math.tanh(z[0]),thrust:Math.tanh(z[1]),value:Math.tanh(z[2])};
  }
  act(input,reward) {
    const before=this.forward(input,this.dopamineTrace);
    if(this.last) this.learn(this.last,reward,before.value);
    const turnNoise=gaussian()*this.sigma, thrustNoise=gaussian()*this.sigma;
    const turn=clamp(before.turn+turnNoise,-1,1), thrust=clamp(before.thrust+thrustNoise,-1,1);
    this.last={input:input.slice(),h:before.h,e:before.e,m:before.m,turnMean:before.turn,thrustMean:before.thrust,turnNoise,thrustNoise,value:before.value,oldDopamine:this.dopamineTrace};
    return {turn,thrust};
  }
  learn(s,reward,nextValue) {
    const delta=clamp(reward+this.gamma*nextValue-s.value,-1,1);
    this.dopamine=delta;
    this.dopamineTrace=clamp(this.dopamineTrace*.82+delta*.55,-1,1);
    const actorTurn=delta*s.turnNoise/(this.sigma*this.sigma);
    const actorThrust=delta*s.thrustNoise/(this.sigma*this.sigma);
    const lr=this.lr, critic=delta*.65;
    const motorGrad=Array(64).fill(0);
    for(let j=0;j<64;j++) {
      const gTurn=actorTurn*(1-s.turnMean*s.turnMean)*this.readout[0][j];
      const gThrust=actorThrust*(1-s.thrustMean*s.thrustMean)*this.readout[1][j];
      const gValue=critic*(1-s.value*s.value)*this.readout[2][j];
      motorGrad[j]=gTurn+gThrust+gValue;
      this.readout[0][j]=clamp(this.readout[0][j]+lr*actorTurn*(1-s.turnMean*s.turnMean)*s.m[j],-2,2);
      this.readout[1][j]=clamp(this.readout[1][j]+lr*actorThrust*(1-s.thrustMean*s.thrustMean)*s.m[j],-2,2);
      this.readout[2][j]=clamp(this.readout[2][j]+lr*critic*(1-s.value*s.value)*s.m[j],-2,2);
    }
    this.readoutBias[0]+=lr*actorTurn*(1-s.turnMean*s.turnMean);
    this.readoutBias[1]+=lr*actorThrust*(1-s.thrustMean*s.thrustMean);
    this.readoutBias[2]+=lr*critic*(1-s.value*s.value);
    const emotionGrad=Array(64).fill(0);
    for(let j=0;j<64;j++) {
      const back=motorGrad.reduce((sum,g,i)=>sum+g*this.wMotor[i][j],0)*(1-s.e[j]*s.e[j]);
      emotionGrad[j]=back;
      for(let k=0;k<64;k++)this.wMotor[k][j]=clamp(this.wMotor[k][j]+lr*motorGrad[k]*s.e[j],-2,2);
      this.bMotor[j]=clamp(this.bMotor[j]+lr*motorGrad[j],-2,2);
      this.dopamineWeights[j]=clamp(this.dopamineWeights[j]+lr*back*s.oldDopamine,-2,2);
    }
    const hGrad=Array(880).fill(0);
    for(let j=0;j<64;j++) {
      const g=emotionGrad[j];
      for(let k=0;k<881;k++)this.wEmotion[j][k]=clamp(this.wEmotion[j][k]+lr*g*(k===880?s.oldDopamine:s.h[k]),-2,2);
      this.bEmotion[j]=clamp(this.bEmotion[j]+lr*g,-2,2);
      for(let k=0;k<880;k++)hGrad[k]+=g*this.wEmotion[j][k];
    }
    for(let j=0;j<880;j++) {
      const g=hGrad[j]*(1-s.h[j]*s.h[j]);
      this.bSense[j]=clamp(this.bSense[j]+lr*g,-2,2);
      for(let k=0;k<16;k++)this.wSense[j][k]=clamp(this.wSense[j][k]+lr*g*s.input[k],-2,2);
    }
    this.updates++;
  }
  save(){try{localStorage.setItem("little-brain-save-v3",JSON.stringify({version:3,wSense:this.wSense,bSense:this.bSense,wEmotion:this.wEmotion,bEmotion:this.bEmotion,wMotor:this.wMotor,bMotor:this.bMotor,readout:this.readout,readoutBias:this.readoutBias,dopamineWeights:this.dopamineWeights,dopamineTrace:this.dopamineTrace,updates:this.updates}));return true}catch(e){return false}}
  load(){try{const d=JSON.parse(localStorage.getItem("little-brain-save-v3"));if(!d||d.version!==3||!Array.isArray(d.wSense)||d.wSense.length!==880)return false;Object.assign(this,d);this.last=null;return true}catch(e){return false}}
}
function matrix(rows,cols,scale){return Array.from({length:rows},()=>Array.from({length:cols},()=> (Math.random()-.5)*scale*2))}
function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s}
function gaussian(){let u=0,v=0;while(!u)u=Math.random();while(!v)v=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function clamp(v,a,b){return Math.max(a,Math.min(b,v))}