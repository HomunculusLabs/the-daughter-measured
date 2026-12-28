
// Additional messages after the archived handler. 'public' just calls public APIs.
const nativeMessage=self.onmessage;
let seenDraw, seenCopy, brokenRow;
function sameCells(a,b) {
  if(a.length!==b.length) throw Error('size changed');
  let changes=0;
  for (let i=0;i<a.length;++i) if(!Object.is(a[i],b[i])) ++changes;
  return changes;
}
function buffers(x) {
  return new Uint8Array(x.buffer,x.byteOffset,x.byteLength).toBase64();
}
function testPage(task) {
  const {text,mode,temps,probes,edges}=task, letters=Array.from(model.page), tokens=Array.from(text);
  const size=tokens.length*letters.length;
  const rows=new Float32Array(size);
  const inner=(mode==='tap'||mode==='reverse')?new Float64Array(size):null;
  const last=mode==='tap'?new Float32Array(size):null;
  const ans={global:self.constructor.name,details:[],copy:[]};
  // No fork needed for this loop: a continuing context should agree with a fork.
  const live=model.context();
  for(let n=1;n<=tokens.length;++n) {
    live.write(tokens[n-1]);
    const log=live.logProbs();
    const offset=(n-1)*letters.length;
    rows.set(log,offset);
    if(inner) inner.set(live.unrounded,offset);
    if(last) {last.set(brokenRow,offset); ans.copy.push(seenCopy);}
    if(!edges.includes(n)||tokens.length<=128||!(mode==='tap'||mode==='public')) continue;
    const details={n,choices:[],weights:[]};
    if(mode==='tap') {
      const ids=live.notes.map(x=>x.word);
      const other=model.context();
      other.write(tokens.slice(n-ids.length,n).join(''));
      const tally={k:0,v:0,next:0};
      let diff=0,zero=0;
      for (let i=0;i<ids.length;++i) {
        const note=live.notes[i], check=other.notes[i];
        if(note.word!==check.word) throw Error('inconsistent text');
        for (const key in note) {
          if (key==='word') continue;
          const z=note[key];
          for (const kind in z) {
            if (!(kind in tally)) throw Error('unknown memory');
            tally[kind]+=z[kind].length;
            diff+=sameCells(z[kind],check[key][kind]);
          }
          if(!i) zero+=z.k.slice(0,z.next.length).filter(v=>v!==0).length;
        }
      }
      details.state={ids,tally,diff,zero,logs:sameCells(log,other.logProbs()),precise:sameCells(live.unrounded,other.unrounded)};
    }
    for (const T of temps) {
      details.choices.push(probes.map(r=>sample(live.logProbs(),T,()=>r)));
      if(mode==='tap') details.weights.push(buffers(new Float64Array(seenDraw)));
    }
    ans.details.push(details);
  }
  ans.public=buffers(rows);
  if(inner) ans.internal=buffers(inner);
  if(last) ans.last=buffers(last);
  return ans;
}
self.onmessage=function(e){
  if(!e.data.mode) return nativeMessage(e);
  try {
    if(e.data.mode==='random') {
      const rng=generator(e.data.seed);
      self.postMessage({value:Array.from({length:e.data.n},()=>rng())});
    } else self.postMessage({value:testPage(e.data)});
  } catch(err) {self.postMessage({error:String(err)});}
};
