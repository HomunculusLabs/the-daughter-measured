
// Appended AFTER the page worker except for a separate fully untouched generation path.
// Public mode appends only; tap mode additionally exposes the internal log and cache
// and observes sample()'s actual weights and sum. Never send states/tensors to disk.
const ordinaryMessage = self.onmessage;
const probe = {};
const different = (a,b) => {
  if (a.length!==b.length) throw Error('shape');
  let n=0; for(let i=0;i<a.length;i++) n+= !Object.is(a[i],b[i]);
  return n;
};
function compareState(context, letters, expected) {
  const fresh=model.context();
  fresh.write(expected.map(k=>letters[k]).join(''));
  const a=context.peek(), b=fresh.peek();
  const ids=a.mem.map(o=>o.word);
  const stat={ids,logDiff:different(context.logProbs(),fresh.logProbs()),
              innerDiff:different(a.logs,b.logs),cells:{k:0,next:0,v:0},diff:{k:0,next:0,v:0},zeroErrors:0};
  if(ids.length!==expected.length || different(ids,expected)) return stat;
  for(let i=0;i<ids.length;i++) {
    const x=a.mem[i],y=b.mem[i];
    const names=Object.keys(x).filter(n=>n!=='word');
    if(names.length!==5) throw Error('address count');
    for (const n of names) {
      for(const f of n==='pointer'?['k','next']:['k','next','v']) {
        const p=x[n][f],q=y[n][f];
        stat.cells[f]+=p.length; stat.diff[f]+=different(p,q);
      }
      if(i===0) stat.zeroErrors+=different(x[n].k.slice(0,64),new Float64Array(64));
    }
  }
  return stat;
}
function inspect(d) {
  const letters=Array.from(model.page);
  const {ids,mode,temps,uniforms,edges}=d;
  const result={edges:{},scope:self.constructor.name};
  const tapped=mode==='tap';
  if(mode!=='reverse') result.pub=new Float32Array(ids.length*letters.length);
  if(tapped || mode==='reverse') result.internal=new Float64Array(ids.length*letters.length);
  if(tapped) result.copy=new Float64Array(ids.length);
  let c=model.context();
  for (let i=0; i<ids.length; i++) {
    const t=i+1;
    c.write(letters[ids[i]]);
    if(result.pub) result.pub.set(c.logProbs(),i*letters.length);
    if(result.internal) result.internal.set(c.peek().logs,i*letters.length);
    if(tapped) result.copy[i]=probe.copy;
    if(d.isStream && edges.includes(t) && (tapped || mode==='public')) {
      const edge={samples:[]}; result.edges[t]=edge;
      if(tapped) {
        const len=(t===128||t===192)?128:65;
        edge.state=compareState(c,letters,ids.slice(t-len,t));
      }
      for(const temp of temps) {
        const draws=uniforms.map(u=>sample(c.logProbs(),temp,()=>u));
        const row={draws};
        if(tapped) row.p=probe.weights.map(w=>w/probe.total);
        edge.samples.push(row);
      }
      if(d.replay && t===128 && mode==='public') {
        const rng=generator(136), branch=c.fork();
        edge.replay=[];
        for(let j=0;j<8;j++) {
          const u=rng(), k=sample(branch.logProbs(),0.85,()=>u);
          edge.replay.push([u,k]); branch.write(letters[k]);
        }
      }
    }
    // Match the forked generation path on the first full page.
    if(d.isStream && t===128) c=c.fork();
  }
  return result;
}
self.onmessage=e=>{
  if(!e.data.inspect) return ordinaryMessage(e);
  try {
    const result=inspect(e.data);
    const transfer=Object.values(result).filter(ArrayBuffer.isView).map(x=>x.buffer);
    self.postMessage({result},transfer);
  } catch(error) { self.postMessage({error:String(error.stack||error)}); }
};
