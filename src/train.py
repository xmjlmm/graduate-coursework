"""CPU reference implementation. Train flow matching, PSD-M and v-DDIM."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
import zipfile, csv, io, time
from pathlib import Path
R=Path('results')
R.mkdir(exist_ok=True)
def air():
    with zipfile.ZipFile('data/air.zip') as z:
        rows=list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())))
    assert len(rows)==43824
    def windows(years,stride):
        a=np.array([float(i['pm2.5']) if i['pm2.5']!='NA' else np.nan for i in rows if int(i['year']) in years])
        X=np.lib.stride_tricks.sliding_window_view(a,48)[::stride]
        return X[np.isfinite(X).all(1)]
    return windows([2010,2011,2012],3),windows([2013],48),windows([2014],48)
def synth(r,n,k):
    if k=='ring':
        a=r.integers(8,size=n)*np.pi/4
        return 1.4*np.c_[np.cos(a),np.sin(a)]+r.normal(0,.14,(n,2))
    if k=='moons':
        a=r.random(n)*np.pi
        h=r.choice([-1,1],n)
        return np.c_[h*(np.cos(a)-.5),h*(np.sin(a)-.25)]+r.normal(0,.06,(n,2))
    if k=='checker':
        i=r.integers(4,size=n)
        return (np.c_[i,2*r.integers(2,size=n)+i%2]+r.random((n,2))-2)*.75
    raise ValueError(k)
def features(x,s,t):
    s=np.broadcast_to(s,(len(x),1))
    t=np.broadcast_to(t,(len(x),1))
    return np.hstack([x,2*s-1,2*t-1,np.sin(np.pi*s),np.sin(np.pi*t),t-s])
def net(w,x,s,t,cache=False):
    u=features(x,s,t)
    a=np.tanh(u@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    out=b@w[4]+w[5]
    return (out,(u,a,b)) if cache else out
def backward(w,c,d):
    u,a,b=c
    e=(d@w[4].T)*(1-b*b)
    f=(e@w[2].T)*(1-a*a)
    return [u.T@f,f.sum(0),a.T@e,e.sum(0),b.T@d,d.sum(0)]
def init(r,d,h):
    return [v for i,j in [(d+5,h),(h,h),(h,d)] for v in [r.normal(size=(i,j))/np.sqrt(i),np.zeros(j)]]
def data(k):
    if k=='air':
        tr,va,te=air()
        return (tr-80)/80
    return synth(np.random.default_rng(62),30000,k)
def train(k,mode,seed=42,N=4400):
    r=np.random.default_rng(seed)
    X=data(k)
    n,d=128,X.shape[1]
    w=init(r,d,96 if d==48 else 64)
    avg=[p.copy() for p in w]
    m=[np.zeros_like(p) for p in w]
    v=[np.zeros_like(p) for p in w]
    loss=[]
    for i in range(1,N+1):
        y=X[r.integers(len(X),size=n)]
        z=r.normal(size=y.shape)
        s=r.random((n,1))
        t=s.copy()
        x=(1-s)*z+s*y
        target=y-z
        if mode=='ddim':
            a=np.cos(np.pi*s/2)
            b=np.sin(np.pi*s/2)
            x=a*y+b*z
            target=a*z-b*y
        elif mode=='psd' and i>N//3:
            # Midpoint composition with a stop-gradient EMA teacher.
            j=slice(0,n//2)
            h=r.random((n//2,1))*min(1.,(i-N//3)/(N/3))
            h[:n//8]=min(1.,(i-N//3)/(N/3))
            s[j]*=1-h
            t[j]=s[j]+h
            x[j]=(1-s[j])*z[j]+s[j]*y[j]
            mid=s[j]+h/2
            p=net(avg,x[j],s[j],mid)
            q=net(avg,x[j]+h*p/2,mid,t[j])
            target[j]=(p+q)/2
        pred,c=net(w,x,s,t,True)
        e=pred-target
        loss.append((e**2).mean())
        g=backward(w,c,2*e/e.size)
        lr=.002*(.15+.85*np.cos(np.pi*i/(2*N))**2)
        for j in range(6):
            m[j]=.9*m[j]+.1*g[j]
            v[j]=.999*v[j]+.001*g[j]**2
            w[j]-=lr*m[j]/(1-.9**i)/(np.sqrt(v[j]/(1-.999**i))+1e-8)
            avg[j]+=.05*(w[j]-avg[j])
    assert np.isfinite(loss).all()
    np.savez(R/f'{k}_{mode}_{seed}.npz',*avg,loss=loss)
    print(k,mode,seed,round(np.mean(loss[-100:]),5),time.ctime(),flush=True)
if __name__=='__main__':
    print([x.shape for x in air()],flush=True)
    for seed in (42,43,44):
        for k in ('air','ring','moons','checker'):
            for mode in ('psd','fm','ddim'):
                train(k,mode,seed)
