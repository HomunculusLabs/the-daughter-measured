"""Fresh, RAM-only, network-isolated Chromium; just the locally launched process's pipes."""
import sys
sys.dont_write_bytecode = True
import json, os, re, select, subprocess, time, shutil, resource
from pathlib import Path

class Browser:
    def __init__(self):
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        # A single logical CPU, inherited by all browser processes including the JS worker.
        core=sorted(os.sched_getaffinity(0))[-1]
        cmd=['taskset','-c',str(core),'bwrap','--unshare-all','--unshare-net','--die-with-parent',
             '--new-session','--clearenv','--ro-bind','/usr','/usr',
             '--symlink','usr/lib','/lib','--symlink','usr/lib','/lib64','--symlink','usr/bin','/bin',
             '--ro-bind','/etc/fonts','/etc/fonts','--ro-bind-try','/etc/ld.so.cache','/etc/ld.so.cache',
             '--ro-bind',str(Path('browser.sh').resolve()),'/launch.sh',
             '--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/work',
             '--chdir','/work','--setenv','PATH','/usr/bin','--setenv','HOME','/work',
             '--setenv','TMPDIR','/work','--setenv','LANG','C.UTF-8',
             '/bin/sh','/launch.sh']
        self.version=subprocess.check_output(['bwrap','--version'],text=True).strip()
        self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                close_fds=True,bufsize=0)
        self.left=b''; self.log=bytearray();self.n=0;self.sid=None
        try:
            info=self.call('Browser.getVersion')
            proof=re.search(rb'sandbox net=(net:\[\d+\]) devices=lo routes=0\n',self.log)
            host=os.readlink('/proc/self/ns/net')
            if not proof or proof.group(1).decode()==host:
                raise RuntimeError('no proof of external network isolation')
            print('isolation',self.version,proof.group(0).decode().strip(),'host_net_different=True cpu_affinity_size=1 private_tmpfs=True pipe_only=True')
            print('browser',info['product'],'v8',info['jsVersion'],flush=True)
            target=self.call('Target.createTarget',url='about:blank')['targetId']
            self.sid=self.call('Target.attachToTarget',targetId=target,flatten=True)['sessionId']
        except Exception:
            self.__exit__(Exception,None,None); raise

    def call(self,method,**args):
        self.n+=1
        msg={'id':self.n,'method':method,'params':args}
        if self.sid and method.startswith('Runtime.'):msg['sessionId']=self.sid
        data=memoryview(json.dumps(msg,separators=(',',':')).encode()+b'\0')
        while data:
            data=data[self.p.stdin.write(data):]
        until=time.monotonic()+140
        while True:
            buf=bytearray(self.left);start=0
            while True:
                i=buf.find(b'\0',start)
                if i>=0: break
                start=len(buf)
                ready,_,_=select.select([self.p.stdout,self.p.stderr],[],[],max(0,until-time.monotonic()))
                if not ready or time.monotonic()>until:raise TimeoutError(method)
                if self.p.stderr in ready:
                    d=os.read(self.p.stderr.fileno(),65536)
                    if d:self.log.extend(d)
                if self.p.stdout in ready:
                    d=os.read(self.p.stdout.fileno(),65536)
                    if not d:raise RuntimeError('browser pipe closed at '+method)
                    buf.extend(d)
            self.left=bytes(buf[i+1:]); x=json.loads(buf[:i])
            if x.get('id')!=self.n:continue
            if 'error' in x:raise RuntimeError(str(x['error'])[:300])
            return x['result']

    def js(self,expr):
        x=self.call('Runtime.evaluate',expression=expr,returnByValue=True,awaitPromise=True)
        if 'exceptionDetails' in x:
            e=x['exceptionDetails'];raise RuntimeError(e.get('exception',{}).get('description',e.get('text','JS error'))[:400])
        return x['result'].get('value')

    def __enter__(self):return self
    def __exit__(self,etype,exc,tb):
        try:
            if not etype:self.call('Browser.close')
        finally:
            self.p.stdin.close()
            try:self.p.wait(timeout=7)
            except subprocess.TimeoutExpired:
                self.p.terminate();self.p.wait(timeout=7)
            if etype or self.p.returncode:
                print('Chromium exit',self.p.returncode,'startup log:',bytes(self.log[:1600]).decode(errors='replace'),file=sys.stderr)
            self.p.stderr.close();self.p.stdout.close()

if __name__=='__main__':
    with Browser() as b:
        print('smoke:',b.js('new Promise((ok,bad)=>{let w=new Worker(URL.createObjectURL(new Blob(["postMessage(self.constructor.name)"],{type:"text/javascript"}))); w.onmessage=e=>ok(e.data);w.onerror=e=>bad(Error(e.message))})'))
