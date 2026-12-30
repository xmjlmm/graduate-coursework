"""Additional 32-draw point estimates. Same noise per method."""
from evaluate import *
truth=air()[2]
with open(R/'ensemble.csv','w',newline='') as fp:
    writer=csv.writer(fp)
    writer.writerow(['seed','c','method','mae','rmse','coverage90','width90'])
    for seed in (42,43,44):
        for c in (10,30,50,70):
            h=round(48*c/100)
            a=(48-h)//2
            m=np.ones(48,bool)
            m[a:a+h]=False
            y=(np.tile(truth,(32,1))-80)/80
            P=lambda x:np.where(m,y,np.maximum(-1,x))
            z=np.random.default_rng(1800+seed).normal(size=y.shape)
            for met in ('fixed','adaptive','cps','end'):
                w=model('air','ddim' if met=='cps' else 'psd',seed)
                raw,x,cost=sample(w,z,7 if met in ('end','cps') else 4,met,P)
                assert cost==7
                vals=(80*x+80).reshape(32,len(truth),48)[:,:,~m]
                lo,mid,hi=np.quantile(vals,[.05,.5,.95],axis=0)
                target=truth[:,~m]
                e=mid-target
                writer.writerow([seed,c,met,abs(e).mean(),np.sqrt((e**2).mean()),((target>=lo)&(target<=hi)).mean(),(hi-lo).mean()])
