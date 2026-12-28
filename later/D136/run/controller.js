// about:blank in a brand-new browser. Inputs arrive on its private pipe, not a URL.
// No packaged weights or worker text are part of this file.
let worker;
const pack = typed => {
  const u = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
  let s = '';
  for (let i=0; i<u.length; i+=16384) s+=String.fromCharCode(...u.subarray(i,i+16384));
  return btoa(s);
};
function send(data, transfer=[]) {
  return new Promise((resolve,reject)=>{
    let text;
    worker.onerror = e => reject(Error('worker '+e.lineno+': '+e.message));
    worker.onmessage = ({data:x})=>{
      if (x.error) reject(Error(x.error));
      else if (x.ready) resolve(true);
      else if (x.done) resolve(text);
      else if (x.i===0) text=x.text;
      else if (x.result) {
        const r=x.result;
        for(const k of ['pub','internal','copy']) if(r[k]) r[k]=pack(r[k]);
        resolve(r);
      } else reject(Error('unexpected response'));
    };
    worker.postMessage(data,transfer);
  });
}
async function launch(source) {
  if(worker) worker.terminate();
  const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
  worker=new Worker(url);
  // Same decoder and transfer as sampler-page.html's init().
  const bytes=Uint8Array.from(atob(packed),c=>c.charCodeAt(0)).buffer;
  const ok=await send({meta,bytes},[bytes]);
  URL.revokeObjectURL(url);
  return ok;
}
true;
