/*
 * LITTLE LIFE v4
 * 2,048 neural units:
 * 64 sensory, 1,280 association, 128 emotion, 64 reward,
 * 128 motor, 384 recurrent memory.
 *
 * Continuous Gaussian actor + learned value critic (actor-critic).
 * Temporal-difference error is the dopamine-like teaching signal.
 * Experience replay trains from stored transitions; memory has sparse
 * recurrent synapses and reward-modulated plasticity.
 */
class NeuralBrain {
  constructor() {
    this.sizes={sensory:64,association:1280,emotion:128,reward:64,motor:128,memory:384};
    this.wSA=randMatrix(1280,64,.075); this.bA=new Float32Array(1280);
    this.wEA=randMatrix(128,1280+64,.035); this.bE=new Float32Array(128);
    this.wME=randMatrix(128,128+384,.05); this.bM=new Float32Array(128);
    this.readout=randMatrix(4,128,.07); this.readoutBias=new Float32Array(4);
    this.memAIndex=new Uint16Array(384*8); this.memRIndex=new Uint16Array(384*4);
    this.memAWeight=new Float32Array(384*8); this.memRWeight=new Float32Array(384*4);
    this.memBias=new Float32Array(384);
    for(let i=0;i<384;i++){
      for(let j=0;j<8;j++){const p=i*8+j;this.memAIndex[p]=Math.floor(Math.random()*1280);this.memAWeight[p]=(Math.random()-.5)*.24;}
      for(let j=0;j<4;j++){const p=i*4+j;this.memRIndex[p]=Math.floor(Math.random()*384);this.memRWeight[p]=(Math.random()-.5)*.18;}
    }
    this.rewardGain=Float32Array.from({length:64},(_,i)=>.7+i/64);
    this.rewardDecay=Float32Array.from({length:64},(_,i)=>.72+(i%8)*.03);
    this.rewardState=new Float32Array(64); this.memory=new Float32Array(384);
    this.replay=[]; this.replayLimit=1200; this.last=null;
    this.dopamine=0; this.dopamineTrace=0; this.updates=0; this.totalExperience=0;
    this.gamma=.985; this.learningRate=.000035; this.baseLearningRate=.000035; this.tdSurprise=0; this.eligibilityLambda=.72; this.sigma=.14; this.trainCounter=0;
    this.predictW=randMatrix(64,130,.04); this.predictB=new Float32Array(64); this.predictionError=0; this.actorEligibility=new Float32Array(4*128+4);
  }
  forward(input,previousMemory,dopamineTrace,rewardState=this.rewardState) {
    const a=new Float32Array(1280);
    for(let i=0;i<1280;i++){let z=this.bA[i],row=this.wSA[i];for(let j=0;j<64;j++)z+=row[j]*input[j];a[i]=Math.tanh(z);}
    const rewardCells=new Float32Array(64);
    for(let i=0;i<64;i++)rewardCells[i]=Math.tanh(rewardState[i]*this.rewardDecay[i]+dopamineTrace*this.rewardGain[i]);
    const e=new Float32Array(128);
    for(let i=0;i<128;i++){let z=this.bE[i],row=this.wEA[i];for(let j=0;j<1280;j++)z+=row[j]*a[j];for(let j=0;j<64;j++)z+=row[1280+j]*rewardCells[j];e[i]=Math.tanh(z);}
    const mState=new Float32Array(384);
    for(let i=0;i<384;i++){let z=this.memBias[i],p=i*8,q=i*4;for(let j=0;j<8;j++)z+=this.memAWeight[p+j]*a[this.memAIndex[p+j]];for(let j=0;j<4;j++)z+=this.memRWeight[q+j]*previousMemory[this.memRIndex[q+j]];mState[i]=Math.tanh(z);}
    const motor=new Float32Array(128);
    for(let i=0;i<128;i++){let z=this.bM[i],row=this.wME[i];for(let j=0;j<128;j++)z+=row[j]*e[j];for(let j=0;j<384;j++)z+=row[128+j]*mState[j];motor[i]=Math.tanh(z);}
    const out=new Float32Array(4);
    for(let i=0;i<4;i++){let z=this.readoutBias[i],row=this.readout[i];for(let j=0;j<128;j++)z+=row[j]*motor[j];out[i]=Math.tanh(z);}
    return {a,rewardCells,e,mState,motor,turn:out[0],thrust:out[1],gaze:out[2],value:out[3]};
  }
  predict(motor,action){
    const out=new Float32Array(64);
    for(let i=0;i<64;i++){let z=this.predictB[i],row=this.predictW[i];for(let j=0;j<128;j++)z+=row[j]*motor[j];z+=row[128]*action.turn+row[129]*action.thrust;out[i]=Math.tanh(z);}
    return out;
  }
  act(input,reward,externalRewardPulse=0) {
    const prevMem=this.memory.slice(),prevTrace=this.dopamineTrace,prevRewardState=this.rewardState.slice();
    const current=this.forward(input,prevMem,prevTrace,prevRewardState);
    if(this.last){
      let predictionError=0;for(let i=0;i<64;i++)predictionError+=Math.abs(input[i]-this.last.prediction[i]);
      this.predictionError=this.predictionError*.85+(predictionError/64)*.15;
      const transition={state:this.last.state,memory:this.last.memory,rewardState:this.last.rewardState,trace:this.last.trace,action:this.last.action,reward,nextState:input.slice(),nextMemory:current.mState.slice(),nextRewardState:prevRewardState,done:false};
      this.pushReplay(transition);
      const nextValue=current.value;
      const tdError=clamp(reward+this.gamma*nextValue-this.last.value,-1,1);
      const teachingError=clamp(tdError+Math.max(0,externalRewardPulse)*.35,-1,1);
      this.applyEligibility(this.last,teachingError);
      this.applyDopamine(tdError,externalRewardPulse);
      this.totalExperience++;
      if(++this.trainCounter%10===0)this.trainReplay(1);
    }
    const turn=clamp(current.turn+gaussian()*this.sigma,-1,1);
    const thrust=clamp(current.thrust+gaussian()*this.sigma,-1,1);
    const gaze=clamp(current.gaze+gaussian()*this.sigma,-1,1);
    const action={turn,thrust,gaze};
    const prediction=this.predict(current.motor,action);
    this.last={state:input.slice(),memory:prevMem,rewardState:prevRewardState,trace:prevTrace,action,means:[current.turn,current.thrust,current.gaze,current.value],motor:current.motor.slice(),value:current.value,prediction};
    this.memory=current.mState;
    for(let i=0;i<64;i++)this.rewardState[i]=clamp(this.rewardState[i]*this.rewardDecay[i]+this.dopamineTrace*this.rewardGain[i]*.025,-1,1);
    return action;
  }
  applyEligibility(previous,td){
    const decay=this.gamma*this.eligibilityLambda;
    for(let o=0;o<4;o++){
      const mean=previous.means[o],chosen=o===0?previous.action.turn:o===1?previous.action.thrust:o===2?previous.action.gaze:mean;
      const score=o===3?0:(chosen-mean)/(this.sigma*this.sigma)*(1-mean*mean);
      const offset=o*128;
      for(let j=0;j<128;j++){
        const k=offset+j;
        this.actorEligibility[k]=clamp(this.actorEligibility[k]*decay+score*previous.motor[j],-30,30);
        this.readout[o][j]=clamp(this.readout[o][j]+this.learningRate*td*this.actorEligibility[k]*.015,-2,2);
      }
      const biasIndex=512+o;
      this.actorEligibility[biasIndex]=clamp(this.actorEligibility[biasIndex]*decay+score,-30,30);
      this.readoutBias[o]=clamp(this.readoutBias[o]+this.learningRate*td*this.actorEligibility[biasIndex]*.015,-2,2);
    }
  }
  applyDopamine(error,externalRewardPulse=0){
    // Cumulative reward meter can grow very large; neural teaching signals stay normalized for numerical stability.
    this.dopamine=clamp(this.dopamine+Math.max(0,error)*.08+Math.max(0,externalRewardPulse)*.25,0,1e9);
    const teachingSignal=clamp(error+Math.max(0,externalRewardPulse)*.35,-1,1);
    this.dopamineTrace=clamp(this.dopamineTrace*.84+teachingSignal*.5,-1,1);
    const surprise=Math.max(Math.abs(error),Math.min(1,Math.max(0,externalRewardPulse)));
    this.tdSurprise=this.tdSurprise*.97+surprise*.03;
    // Adapt learning speed to prediction surprise, with conservative stability limits.
    this.learningRate=clamp(this.baseLearningRate*(.65+Math.min(2.5,this.tdSurprise*5)),.000012,.00011);
  }
  pushReplay(t){
    t.priority=Math.max(.02,Math.abs(t.reward)+this.tdSurprise+.05);
    if(this.replay.length>=this.replayLimit)this.replay.shift();
    this.replay.push(t);
  }
  trainReplay(batchSize){
    if(this.replay.length<8)return;
    // Prioritized replay revisits transitions with larger prediction/reward errors.
    let total=0;for(const s of this.replay)total+=Math.max(.001,s.priority||.05);
    for(let n=0;n<batchSize;n++){
      let pick=Math.random()*total,s=this.replay[this.replay.length-1];
      for(const item of this.replay){pick-=Math.max(.001,item.priority||.05);if(pick<=0){s=item;break;}}
      this.trainOne(s);
    }
  }
  trainOne(s){
    const f=this.forward(s.state,s.memory,s.trace,s.rewardState),nf=this.forward(s.nextState,s.nextMemory,s.trace,s.nextRewardState);
    const td=clamp(s.reward+this.gamma*nf.value-f.value,-1,1);
    s.priority=Math.max(.02,Math.abs(td)+.03);
    const lr=this.learningRate, gTurn=td*(s.action.turn-f.turn)/(this.sigma*this.sigma),gThrust=td*(s.action.thrust-f.thrust)/(this.sigma*this.sigma),gGaze=td*((s.action.gaze||0)-f.gaze)/(this.sigma*this.sigma),gValue=td;
    const motorGrad=new Float32Array(128),oldRead=this.readout.map(r=>r.slice());
    for(let j=0;j<128;j++){
      const d0=gTurn*(1-f.turn*f.turn),d1=gThrust*(1-f.thrust*f.thrust),d2=gGaze*(1-f.gaze*f.gaze),d3=gValue*(1-f.value*f.value);
      motorGrad[j]=(d0*oldRead[0][j]+d1*oldRead[1][j]+d2*oldRead[2][j]+d3*oldRead[3][j])*(1-f.motor[j]*f.motor[j]);
      const ds=[d0,d1,d2,d3];for(let o=0;o<4;o++)this.readout[o][j]=clamp(this.readout[o][j]+lr*ds[o]*f.motor[j],-2,2);
    }
    const biasGrad=[gTurn*(1-f.turn*f.turn),gThrust*(1-f.thrust*f.thrust),gGaze*(1-f.gaze*f.gaze),gValue*(1-f.value*f.value)];
    for(let o=0;o<4;o++)this.readoutBias[o]=clamp(this.readoutBias[o]+lr*biasGrad[o],-2,2);
    const emotionGrad=new Float32Array(128);
    // Back-propagate through the motor layer using the pre-update weights.
    for(let j=0;j<128;j++){
      let back=0;
      for(let i=0;i<128;i++)back+=motorGrad[i]*this.wME[i][j];
      emotionGrad[j]=back*(1-f.e[j]*f.e[j]);
    }
    for(let i=0;i<128;i++){
      const row=this.wME[i];
      for(let j=0;j<128;j++)row[j]=clamp(row[j]+lr*motorGrad[i]*f.e[j],-2,2);
      for(let j=0;j<384;j++)row[128+j]=clamp(row[128+j]+lr*motorGrad[i]*f.mState[j],-2,2);
      this.bM[i]=clamp(this.bM[i]+lr*motorGrad[i],-2,2);
    }
    const assocGrad=new Float32Array(1280);
    for(let j=0;j<128;j++){
      const row=this.wEA[j],g=emotionGrad[j];
      for(let k=0;k<1280;k++){assocGrad[k]+=g*row[k];row[k]=clamp(row[k]+lr*g*f.a[k],-2,2);}
      for(let k=0;k<64;k++)row[1280+k]=clamp(row[1280+k]+lr*g*f.rewardCells[k],-2,2);
      this.bE[j]=clamp(this.bE[j]+lr*g,-2,2);
    }
    for(let k=0;k<1280;k++){
      const g=assocGrad[k]*(1-f.a[k]*f.a[k]),row=this.wSA[k];
      for(let j=0;j<64;j++)row[j]=clamp(row[j]+lr*g*s.state[j],-2,2);
      this.bA[k]=clamp(this.bA[k]+lr*g,-2,2);
    }
    // Reward-modulated Hebbian plasticity in the recurrent memory population.
    const hebb=lr*td*.18;
    for(let i=0;i<384;i++){
      const p=i*8,q=i*4;
      for(let j=0;j<8;j++){const idx=this.memAIndex[p+j];this.memAWeight[p+j]=clamp(this.memAWeight[p+j]+hebb*f.a[idx]*f.mState[i],-.8,.8);}
      for(let j=0;j<4;j++){const idx=this.memRIndex[q+j];this.memRWeight[q+j]=clamp(this.memRWeight[q+j]+hebb*s.memory[idx]*f.mState[i],-.8,.8);}
    }
    const predicted=this.predict(f.motor,s.action);
    for(let i=0;i<64;i++){const err=clamp(s.nextState[i]-predicted[i],-2,2),row=this.predictW[i];
      for(let j=0;j<128;j++)row[j]=clamp(row[j]+lr*.08*err*f.motor[j],-2,2);
      row[128]=clamp(row[128]+lr*.08*err*s.action.turn,-2,2);row[129]=clamp(row[129]+lr*.08*err*s.action.thrust,-2,2);
      this.predictB[i]=clamp(this.predictB[i]+lr*.08*err,-2,2);
    }
    this.updates++;
  }
  save(){
    try{
      const arrays=["wSA","bA","wEA","bE","wME","bM","readout","readoutBias","predictW","predictB","memAIndex","memRIndex","memAWeight","memRWeight","memBias","rewardGain","rewardDecay","rewardState","memory"];
      const data={version:6,arrays:{},dopamine:this.dopamine,dopamineTrace:this.dopamineTrace,updates:this.updates,totalExperience:this.totalExperience,
        replay:this.replay.slice(-48).map(s=>({state:Array.from(s.state),memory:Array.from(s.memory),rewardState:Array.from(s.rewardState),trace:s.trace,action:s.action,reward:s.reward,nextState:Array.from(s.nextState),nextMemory:Array.from(s.nextMemory),nextRewardState:Array.from(s.nextRewardState),done:s.done}))};
      for(const name of arrays){
        const value=this[name],isIndex=name.endsWith("Index"),flat=Array.isArray(value)?value.flatMap(row=>Array.from(row)):Array.from(value);
        data.arrays[name]=packNumbers(flat,isIndex);
      }
      localStorage.setItem("little-brain-v6",JSON.stringify(data));return true;
    }catch(e){return false}
  }
  load(){
    try{
      const d=JSON.parse(localStorage.getItem("little-brain-v6"));if(!d||d.version!==6)return false;
      const specs={wSA:1280*64,bA:1280,wEA:128*(1280+64),bE:128,wME:128*(128+384),bM:128,readout:4*128,readoutBias:4,predictW:64*130,predictB:64,memAIndex:384*8,memRIndex:384*4,memAWeight:384*8,memRWeight:384*4,memBias:384,rewardGain:64,rewardDecay:64,rewardState:64,memory:384};
      for(const [name,size] of Object.entries(specs)){
        const v=d.arrays?.[name];if(typeof v!=="string")return false;
        const decoded=unpackNumbers(v,name.endsWith("Index"));
        if(decoded.length!==size)return false;
        this[name]=decoded;
      }
      this.wSA=rowsFromFlat(this.wSA,1280,64);this.wEA=rowsFromFlat(this.wEA,128,1344);this.wME=rowsFromFlat(this.wME,128,512);this.readout=rowsFromFlat(this.readout,4,128);this.predictW=rowsFromFlat(this.predictW,64,130);
      this.dopamine=d.dopamine||0;this.dopamineTrace=d.dopamineTrace||0;this.updates=d.updates||0;this.totalExperience=d.totalExperience||0;
      this.replay=Array.isArray(d.replay)?d.replay.slice(-48).map(s=>({...s,memory:Float32Array.from(s.memory),rewardState:Float32Array.from(s.rewardState),nextMemory:Float32Array.from(s.nextMemory),nextRewardState:Float32Array.from(s.nextRewardState)})):[];
      this.last=null;return true;
    }catch(e){return false}
  }
}
function randMatrix(r,c,scale){return Array.from({length:r},()=>Float32Array.from({length:c},()=> (Math.random()-.5)*scale*2))}
function gaussian(){let u=0,v=0;while(!u)u=Math.random();while(!v)v=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function clamp(v,a,b){return Math.max(a,Math.min(b,v))}
function packNumbers(values,asIndex){
  const typed=asIndex?Uint16Array.from(values):Float32Array.from(values);
  const bytes=new Uint8Array(typed.buffer);let binary="";
  for(let i=0;i<bytes.length;i+=0x8000)binary+=String.fromCharCode(...bytes.subarray(i,Math.min(i+0x8000,bytes.length)));
  return btoa(binary);
}
function unpackNumbers(encoded,asIndex){
  const binary=atob(encoded),bytes=new Uint8Array(binary.length);
  for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);
  const copy=bytes.buffer.slice(0),typed=asIndex?new Uint16Array(copy):new Float32Array(copy);
  return typed;
}
function rowsFromFlat(flat,rows,cols){const out=[];for(let i=0;i<rows;i++)out.push(flat.slice(i*cols,(i+1)*cols));return out;}
