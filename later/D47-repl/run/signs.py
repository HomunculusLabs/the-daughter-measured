"""Paired interventions on stock causal forward, not sampled continuations."""
import copy
import torch
from registers import D, IMAGES, PERSONS, IGNORED, report
from replay import TEMP


def pick(candidates,gen):
    # In document order; selecting one site does not change availability for the other kind.
    result={}
    for (i,at),u in zip(candidates,torch.rand(len(candidates),generator=gen,dtype=D).tolist()):
        if i not in result or u<result[i][0]:result[i]=(u,at)
    return [(i,v[1]) for i,v in result.items()]


def evaluate(m,texts,sites,style):
    # The first response comes from the token before the added sign, the second
    # from the sign itself. Restrict softmax to word outcomes in each prefix.
    out=torch.zeros((len(texts),8,5),dtype=D)
    take=torch.tensor([ch not in IGNORED for ch in m.vocab])
    classes=torch.tensor([[ch in IMAGES,ch in PERSONS] for ch in m.vocab if ch not in IGNORED],dtype=D)
    ordered=sorted(sites,key=lambda it:it[1])
    for j in range(0,len(ordered),48):
        entries=ordered[j:j+48]
        batch=[]
        for i,t in entries:
            if style=='append':pre=texts[i][:t]+'~'
            elif style=='period':pre=texts[i][:t]+'。'
            elif style=='local':pre=texts[i][:t-1]+'。'
            else:pre=texts[i][:t]
            batch.append(torch.tensor(m.encode(pre)))
        ids=torch.nn.utils.rnn.pad_sequence(batch,batch_first=True)
        rows=torch.arange(len(entries))
        last=torch.tensor([len(x)-1 for x in batch])
        logits=m.forward(ids)[rows[:,None],torch.stack([last-1,last],dim=1)]
        mass=torch.softmax(logits[:,:,take]/TEMP,-1)@classes
        i,t=torch.tensor(entries).T
        out[i,(t-1)//10,0]=1.
        out[i,(t-1)//10,1:]=mass.flatten(1)
    return out


def contrast(m,texts,sites,seed,w,fresh,log):
    g=torch.Generator().manual_seed(seed)
    inside,between=(pick(options,g) for options in sites)
    log(f'site seed {seed}: inside={len(inside)}, between={len(between)}')
    i=m.id['~']; j=m.id['。']
    d=m.W['descriptors']
    assert torch.equal(d[:,i],d[:,j])
    alt=copy.copy(m);alt.embed=m.embed.clone();alt.embed[i]=m.embed[j]
    assert torch.equal(m.embed[i],m.embed[j]) is False
    log('~ and 。 identical descriptor columns; all-tilde input swap leaves output and copied IDs intact. PASS')
    def acc(model,subset,mode):
        raw=evaluate(model,texts,subset,mode)
        return (w@raw.flatten(1)).view(len(w),8,5)
    ref=acc(m,between,'intact')
    dist=ref[:,:,0]/ref[:,:,0].sum(1,keepdim=True)
    def std(x):
        assert ((x[:,:,0]>0)|(dist==0)).all()
        return ((dist/x[:,:,0].clamp_min(1))[:,:,None]*x[:,:,1:]).sum(1)
    out={}
    def record(z,pre,post):
        for j,tag in enumerate(('image','person')):
            if pre:out[pre+'_'+tag]=z[:,j]
            out[post+'_'+tag]=z[:,j+2]
    record(std(ref),'remove','intact')
    record(std(acc(m,inside,'append')),'base','insert')
    record(std(acc(alt,between,'swap')),None,'global')
    if fresh:
        record(std(acc(m,inside,'period')),None,'secondPeriod')
        # Changing the current token ID also moves its copy destination. This is
        # invisible to P(word identity | word) because both destinations are signs.
        record(std(acc(m,between,'local')),None,'current')
    log('Stock next draw conditional on word; percentages with paired 95% intervals')
    for name,x in out.items():report(name+' %',x,100,4,log)
    out['insert_gain']=out['insert_image']-out['base_image']
    out['global_drop']=out['intact_image']-out['global_image']
    for k in ('insert_gain','global_drop'):report(k+' pp',out[k],100,4,log)
    if fresh:
        report('insert minus period pp',out['insert_image']-out['secondPeriod_image'],100,4,log)
        report('current-only drop pp',out['intact_image']-out['current_image'],100,4,log)
        report('current minus global pp',out['current_image']-out['global_image'],100,4,log)
        report('current fraction of global drop',(out['intact_image']-out['current_image'])/out['global_drop'],1,5,log)
    anchor=tuple(f'{out[k+"_image"][0]*100:.1f}%' for k in ('base','insert','intact','global'))
    log('Image % inside base → insert, between intact → global: '+' '.join(anchor))
    if not fresh:
        assert (len(inside),len(between))==(9592,8914)
        assert anchor==('8.5%','19.0%','18.5%','7.4%'),anchor
    return out
