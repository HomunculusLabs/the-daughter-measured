// Local controller, running on about:blank. Only the worker receives the buffers.
async function checkWorker(source, tasks) {
  const blob = new Blob([source], {type:'text/javascript'});
  const path = URL.createObjectURL(blob);
  const job = new Worker(path);
  function call(d,transfer) {
    return new Promise((resolve,reject)=>{
      let latest = '';
      job.onerror = err=>reject(new Error(err.message+' @'+err.lineno));
      job.onmessage = ({data})=>{
        if(data.error) reject(new Error(data.error));
        else if(data.ready) resolve(true);
        else if(data.done) resolve(latest);
        else if('text' in data) latest=data.text;
        else if(data.value) resolve(data.value);
        else reject(new Error('invalid response'));
      };
      job.postMessage(d, transfer || []);
    });
  }
  try {
    const block=Uint8Array.fromBase64(globalThis.encodedWeights).buffer;
    if(await call({meta:globalThis.spec,bytes:block},[block])!==true) throw Error('init');
    const answers=[];
    for(const request of tasks) answers.push(await call(request));
    return answers;
  } finally { job.terminate(); URL.revokeObjectURL(path); }
}
true
