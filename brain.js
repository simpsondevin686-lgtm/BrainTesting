/* 256-neuron policy network: 8 sensory + 240 hidden + 8 motor neurons. */
class NeuralBrain {
  constructor() {
    this.inputCount=8; this.hiddenCount=240; this.outputCount=8;
    this.w1=Array.from({length:240},()=>Array.from({length:8},()=> (Math.random()-.5)*.16));
    this.b1=Array(240).fill(0);
    this.w2=Array.from({length:8},()=>Array.from({length:240},()=> (Math.random()-.5)*.16));
    this.b2=Array(8).fill(0); this.baseline=0; this.updates=0; this.last=null;
  }
  forward(input) {
    const h=this.w1.map((row,i)=>Math.tanh(row.reduce((s,w,j)=>s+w*input[j],this.b1[i])));
    const logits=this.w2.map((row,i)=>row.reduce((s,w,j)=>s+w*h[j],this.b2[i]));
    const m=Math.max(...logits), ex=logits.map(v=>Math.exp(Math.max(-25,v-m))), sum=ex.reduce((a,b)=>a+b,0);
    return {h,p:ex.map(v=>v/sum)};
  }
  act(input,reward) {
    if(this.last) this.learn(this.last,reward);
    const {h,p}=this.forward(input); let r=Math.random(),a=7;
    for(let i=0;i<8;i++){r-=p[i];if(r<=0){a=i;break;}}
    this.last={input:input.slice(),h,p,a}; return a;
  }
  learn(s,reward) {
    const adv=Math.max(-.15,Math.min(.15,reward-this.baseline));
    this.baseline=.985*this.baseline+.015*reward;
    const lr=.009;
    for(let o=0;o<8;o++){
      const g=adv*((o===s.a?1:0)-s.p[o])*lr;
      const old=this.w2[o].slice();
      this.b2[o]=clamp(this.b2[o]+g,-3,3);
      for(let j=0;j<240;j++){
        this.w2[o][j]=clamp(this.w2[o][j]+g*s.h[j],-2,2);
        const back=g*old[j]*(1-s.h[j]*s.h[j]);
        this.b1[j]=clamp(this.b1[j]+back,-2,2);
        for(let k=0;k<8;k++)this.w1[j][k]=clamp(this.w1[j][k]+back*s.input[k],-2,2);
      }
    }
    this.updates++;
  }
  save(){try{localStorage.setItem("little-brain-save",JSON.stringify({w1:this.w1,b1:this.b1,w2:this.w2,b2:this.b2,baseline:this.baseline,updates:this.updates}));return true}catch(e){return false}}
  load(){try{const d=JSON.parse(localStorage.getItem("little-brain-save"));if(!d||!Array.isArray(d.w1)||d.w1.length!==240)return false;Object.assign(this,d);this.last=null;return true}catch(e){return false}}
}
function clamp(v,a,b){return Math.max(a,Math.min(b,v))}