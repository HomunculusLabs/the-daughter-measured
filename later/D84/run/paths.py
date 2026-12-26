"""D84 exploration added after primary result; dpy paths.py (appends to output.txt).
Does L0H0's current-value edge work even against the unextended prefix?
"""
import sys
sys.dont_write_bytecode=True
import csv,io,json,math
from pathlib import Path
import analyze as a
import torch
from daughter import rms_norm as norm
from contextlib import redirect_stdout
from types import SimpleNamespace as NS

# Parallel conditions for the same recipient. The value-only edit leaves attention and the
# entire cached history unchanged. Direct skips to readout remain included in all arms.
LABEL=['stock','H','Vself','H-fix8','H-fixMLPs','H-plus8','8-alone','Vself-fix8','H-fix0','H-fix1']

def run(src,don,ids):
    head=src.heads[0]; value=head+src.sa[0]*(don.sv[0]-src.sv[0])
    hs=torch.cat([head if k in ('stock','8-alone') else value if k.startswith('Vself') else don.heads[0] for k in LABEL],1)
    x=src.e+(hs+src.heads[1]); acts=[]
    for l,(u,v) in enumerate(a.M):
        if l:
            r=norm(x);x=x+(src.site.head(2,r)+src.site.head(3,r))
        act=(norm(x)@u).relu()
        units=[j%128 for j in ids if j//128==l]
        for n,label in enumerate(LABEL):
            if label in ('H-fix8','Vself-fix8'):act[:,n,units]=src.acts[l][:,0,units]
            if label in ('H-plus8','8-alone'):act[:,n,units]=don.acts[l][:,0,units]
            if label in ('H-fixMLPs','H-fix'+str(l)):act[:,n,:]=src.acts[l][:,0,:]
        acts.append(act);x=x+act@v
    u=norm(x);mass=src.site.mix(u@a.m.unembed.T+src.site.bias,src.site.scores(4,u,False)).pow(1/a.TEMP)
    z=mass@a.sets; q=z[:,:,1:]/z[:,:,:1]
    return torch.stack([q[:,:,0],q[:,:,0]/(1-q[:,:,1]),q[:,:,2],q[:,:,1]],2),torch.cat(acts,2)[:,:,ids]

def pair(t,c,ids):
    l,lt=run(t,c,ids);r,rt=run(c,t,ids)
    e=max(float((l[:,0,0]-t.y[:,0]).abs().max()),float((r[:,0,0]-c.y[:,0]).abs().max()))
    out=torch.stack([l[:,:1]-l,r-r[:,:1]],3)
    # Per-unit shifts, T minus C / induced by full head / induced by Vself. Average the two directions.
    act=torch.stack([lt[:,0]-rt[:,0],(lt[:,0]-lt[:,1]+rt[:,1]-rt[:,0])/2,(lt[:,0]-lt[:,2]+rt[:,2]-rt[:,0])/2],2)
    return out,act,e

def main():
    print('\nD84 EXPLORATORY PATH TEST (post-primary; not in verdict). paths.py sha256',a.sha(__file__))
    print('registration with dated notes sha256',a.sha('PREREG.md'))
    a.gate('weights before paths '+a.sha(a.WEIGHTS),a.sha(a.WEIGHTS)==a.SHA);a.init()
    with open('neurons.tsv') as f:ranking=list(csv.DictReader(f,delimiter='\t'))
    ids=[a.UNIT.index(r['unit']) for r in ranking[:8]]
    with open('primary-sites.tsv') as f:rows=list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
    rows.sort(key=lambda r:int(r['prefix_length']))
    vals={'A':[],'C':[]};acts={'A':[],'C':[]};e=0
    for chunk in a.take(rows,64):
        p=a.Pages([json.loads(row['prefix_json']) for row in chunk])
        t=p.add.endpoint('~')
        for letter,don in [('A',p.asis.endpoint('。')),('C',p.add.endpoint('。'))]:
            y,act,err=pair(t,don,ids); vals[letter].append(y);acts[letter].append(act);e=max(e,err)
            if letter=='C':
                for label,name in [('H','L0H0'),('8-alone','top8')]:
                    ref=torch.tensor([[float(r[name+'_'+k]) for k in ['loss','rescue']] for r in chunk],dtype=torch.float64)
                    e=max(e,float((y[:,LABEL.index(label),0]-ref).abs().max()))
    a.gate('rebuild stock + L0H0 and top8 vs primary per-page losses/rescues max %.3g'%e,e<1e-9)
    print('H = transplant L0H0 output; Vself = transplant current value only using recipient attention, historical values and residual. fix = clamp to recipient; plus = clamp to donor; 0/1 = MLP layer.')
    print('L0H0 self value T vs C and A: Vself entries are actual one-edge swaps, unlike attention/value Shapley averaged over swap orders.')
    boot=a.Boot(len(rows),84090)
    for label in ('C','A'):
        z=torch.cat(vals[label]); act=torch.cat(acts[label]); d=z.mean(0); bs=boot(z[:,:,0].mean(2))
        print('Contrast T−'+label,'n',len(rows))
        print('condition  loss(pp) rescue(pp) score pp [95% CI]   image-if-nonperson pp   image-no-names pp   person pp   (last three = symmetric scores)')
        for j,k in enumerate(LABEL):
            print('%-12s %s %s %s   %s   %s   %s'%(k,a.pp(d[j,0,0]),a.pp(d[j,0,1]),a.fmt(100*bs[:,j]),*(a.pp(v) for v in d[j,1:].mean(1))))
        for msg,n0,n1 in [('self-value / H',2,1),('H left fixing eight',3,1),('H left fixing both MLPs',4,1),('joint H+eight / T−'+label,5,None)]:
            denom=bs[:,n1] if n1 is not None else boot(torch.tensor([float(r['T_image'])-float(r[label+'_image']) for r in rows],dtype=a.D))
            print(msg,a.fmt(bs[:,n0]/denom))
        print('H loss of score if eight fixed pp',a.fmt((bs[:,1]-bs[:,3])*100))
        print('ReLU mean shifts as T−'+label+': actual / caused by H / caused by Vself alone; latter two average back- and forward-transplants')
        for j,idx in enumerate(ids): print(' ',a.UNIT[idx],*(f'{v:+.5f}' for v in act[:,j].mean(0)))
    a.gate('weights after paths '+a.sha(a.WEIGHTS),a.sha(a.WEIGHTS)==a.SHA)
    print('END D84 EXPLORATION')

if __name__=='__main__':
    text=Path('output.txt').read_text();assert 'END D84' in text and 'D84 EXPLORATORY PATH TEST' not in text
    stream=io.StringIO()
    with redirect_stdout(stream):main()
    with open('output.txt','a') as f:f.write(stream.getvalue())
    print(stream.getvalue(),flush=True)
    # Keep the supplementary checks in this same dpy slot, sequentially.
    import runpy
    runpy.run_path('crosscheck.py',run_name='__main__')
    runpy.run_path('verify.py',run_name='__main__')
