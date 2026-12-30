"""Matched masks and shared starting noise for every sampler."""
from train import *
def model(k,m,seed):
    with np.load(R/f'{k}_{m}_{seed}.npz') as f:
        return [f[f'arr_{j}'] for j in range(6)]
def sample(w,z,N,method,P):
    x=z.copy()
    cost=0
    for i in range(N):
        s,t=i/N,(i+1)/N
        cost+=1
        if method in ('ddim','cps'):
            a,b=np.cos((1-s)*np.pi/2),np.sin((1-s)*np.pi/2)
            v=net(w,x,1-s,1-s)
            y=a*x-b*v
            e=b*x+a*v
            if method=='cps':
                g=10*t*t
                y=y+g/(1+g)*(P(y)-y)
            x=np.cos((1-t)*np.pi/2)*y+np.sin((1-t)*np.pi/2)*e
        elif method=='fm':
            x=x+net(w,x,s,s)/N
        else:
            u=x+net(w,x,s,t)/N
            if method!='end' and i<N-1:
                y=x+(1-s)*net(w,x,s,1.)
                cost+=1
                d=P(y)-y
                if method=='adaptive':
                    f=np.sqrt((d*d).mean(1,keepdims=True))
                    weight=t*(1+f)/(1+t*f)
                else:
                    weight={'fixed':.5,'linear':t,'square':t*t}[method]
                u+=weight*d
            x=u
    return x,P(x),cost
def project(x,c):
    y=x.copy()
    if c in ('plane','both'):
        y[:,0]=np.maximum(y[:,0],-.25)
    if c in ('disk','both'):
        y*=np.minimum(1,1.5/np.maximum(1e-10,np.linalg.norm(y,axis=1,keepdims=True)))
    return y
def ok(x,c):
    return np.linalg.norm(project(x,c)-x,axis=1)<1e-7
def test(seed,k,c):
    r=np.random.default_rng(1100+seed)
    if k=='air':
        truth=air()[2]
        length=round(48*c/100)
        start=(48-length)//2
        mask=np.ones(48,bool)
        mask[start:start+length]=False
        y=(truth-80)/80
        P=lambda x:np.where(mask,y,np.maximum(-1,x))
        z=r.normal(size=y.shape)
        interp=np.array([np.interp(np.arange(48),np.where(mask)[0],v[mask]) for v in truth])
        def scores(x,u):
            e=x[:,~mask]-truth[:,~mask]
            return dict(mae=abs(e).mean(),rmse=np.sqrt(np.mean(e*e)),obs=abs(x[:,mask]-truth[:,mask]).max(),pre=abs(80*u[:,mask]+80-truth[:,mask]).mean())
        yield dict(seed=seed,k=k,c=c,method='interp',steps=0,nfe=0,ms='',**scores(interp,(interp-80)/80))
        if seed==42 and c==30:
            show={'truth':truth,'interp':interp}
    else:
        ref=synth(r,15000,k)
        ref=ref[ok(ref,c)][:1024]
        assert len(ref)==1024
        z=r.normal(size=ref.shape)
        P=lambda x:project(x,c)
        direction=np.linspace(0,np.pi,64,endpoint=False)
        A=np.stack([np.cos(direction),np.sin(direction)])
        refproj=np.sort(ref@A,axis=0)
        # Gaussian kernel approximated by common random Fourier features.
        W=r.normal(size=(2,256))/.5
        phi=r.uniform(0,2*np.pi,256)
        embed=lambda x:np.cos(x@W+phi).mean(0)*np.sqrt(2/256)
        base=embed(ref)
        if seed==42 and c=='plane':
            show={'ref':ref}
    models={m:model(k,m,seed) for m in ['psd','fm','ddim']}
    for method in ['ddim','cps','fm','end','fixed','linear','square','adaptive']:
        w=models[{'ddim':'ddim','cps':'ddim','fm':'fm'}.get(method,'psd')]
        for N in [1,2,4,8,16]+([3,7,15,31] if method in ('end','cps','fm','ddim') else []):
            tic=time.perf_counter()
            raw,out,cost=sample(w,z,N,method,P)
            ms=1000*(time.perf_counter()-tic)
            row=dict(seed=seed,k=k,c=c,method=method,steps=N,nfe=cost,ms=ms)
            if k=='air':
                x=out*80+80
                row.update(scores(x,raw))
                assert row['obs']<1e-6 and x.min()>=-1e-6
                if seed==42 and c==30 and (N==4 or (method=='cps' and N==7)):
                    show[method]=x
            else:
                row.update(pre=ok(raw,c).mean(),post=ok(out,c).mean(),cvm=np.linalg.norm(out-raw,axis=1).mean(),
                    sw=np.abs(np.sort(out@A,axis=0)-refproj).mean(),mmd=np.linalg.norm(embed(out)-base))
                assert row['post']==1.
                if seed==42 and c=='plane' and N==4:
                    show[method]=out
                    if method=='end':show['raw']=raw
            yield row
    if seed==42 and c in (30,'plane'):
        np.savez(R/(k+'_examples.npz'),**show)
if __name__=='__main__':
    for name,kinds,cs in [('air',['air'],[10,30,50,70]),('toy',['ring','moons','checker'],['plane','disk','both'])]:
        with open(R/(name+'.csv'),'w',newline='') as fp:
            writer=None
            for seed in (42,43,44):
                for k in kinds:
                    for c in cs:
                        for row in test(seed,k,c):
                            if writer is None:
                                writer=csv.DictWriter(fp,fieldnames=row.keys())
                                writer.writeheader()
                            writer.writerow(row)
                    fp.flush()
                    print(seed,k,flush=True)
