"""Descriptive stress checks on the rounded tables. No D74 gate uses these."""
from basis import *

def robustness():
    print('D74-v descriptive sensitivity, post hoc; not preregistered tests or additional gates.')
    q=table('atlas'); idx=['n','n_calibration','zero','queryMean','shVoc']
    data=t.tensor([[float(row[k]) for k in idx] for row in q if int(row['n'])>0]); n,ncal,zero,qmean,voc=data.T
    for minimum in (1,100,500):
        weights=n*(ncal>=minimum)
        print('minimum aux frequency',minimum,'steps',int(weights.sum()),'mean replacement / zero, vocab share',*[f'{(weights@z)/(weights@zero):.5f}' for z in (qmean,voc)])
    rows=table('endings'); cols=['seed','f15','f0','L1H0','V2(愛)','V1(你)','aa2','aa1','pa','pa_cut']
    ids,hi,lo,head,v2,v1,att2,att1,pon,pcut=t.tensor([[float(row[k]) for k in cols] for row in rows]).T
    seeds,group,counts=t.unique(ids,return_inverse=True,return_counts=True)
    stat=t.stack([hi-lo,head,v2,v1,att2,att1,pcut-pon],1)
    equal=t.zeros(len(seeds),stat.size(1)).index_add_(0,group,stat)/counts[:,None]
    first=t.ones(len(group),dtype=t.bool); first[1:]=group[:-1]!=group[1:]
    print('Gain, L1H0 nats, V2, V1, attention at 愛, attention at 你, change in local closure P')
    for label,matr in [('all sites',stat),('equal poem',equal),('first eligible/poem',stat[first]),('single eligible only',equal[counts==1]),('donor ending in 你',stat[t.tensor([row['ending'][-1]=='你' for row in rows])])]:
        print(label,len(matr),*[f'{v:.5f}' for v in matr.mean(0)])
    print('Why the heading is an average contrast, not exclusivity: sites with more weight on 你 than 愛',int((att1>att2).sum()),'of',len(att1),'sites V1 > V2',int((v1>v2).sum()),'sites where a local cut raises closure probability',int((pcut>pon).sum()))
    print('The V1 term is contextual; even unchanged terminal identity need not imply zero. D74 explicitly describes values as contextualized.')
