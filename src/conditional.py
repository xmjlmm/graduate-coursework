"""Masked residual flow, no test-set tuning."""
from train import *
D=Path('v2')
D.mkdir(exist_ok=True)
sizes=[5,14,24,34]
def design(X,h):
    a=(48-h)//2
    l=X[:,a-1:a]; r=X[:,a+h:a+h+1]
    u=np.arange(1,h+1)/(h+1)
    line=l*(1-u)+r*u
    obs=np.hstack([X[:,a-6:a],X[:,a+h:a+h+6]])
    c=np.hstack([np.log((obs+10)/70),obs/100,np.diff(obs,axis=1)/40])
    return c,line,X[:,a:a+h]
def predict(w,x,c,s,t,grad=False):
    return net(w,np.hstack([x,c]),s,t,grad)
def fit(X,h,seed):
    c,line,y=design(X,h)
    y=np.log((y+10)/(line+10))
    r=np.random.default_rng(seed)
    w=init(r,h,64)
    w[0]=r.normal(size=(h+c.shape[1]+5,64))/np.sqrt(h+c.shape[1]+5)
    ema=[a.copy() for a in w]
    m=[0]*6;v=[0]*6
    for i in range(1,2101):
        ids=r.integers(len(y),size=96)
        b=c[ids]; target=y[ids];z=r.normal(size=target.shape)
        s=r.random((96,1)); t=s.copy()
        j=slice(48)
        if i>700:
            delta=r.random((48,1))*min(1,(i-700)/700)
            delta[:16]=min(1,(i-700)/700)
            s[j]*=1-delta;t[j]=s[j]+delta
        x=(1-s)*z+s*target
        vel=target-z
        if i>700:
            mid=(s[j]+t[j])/2
            p=predict(ema,x[j],b[j],s[j],mid)
            q=predict(ema,x[j]+delta*p/2,b[j],mid,t[j])
            vel[j]=(p+q)/2
        out,ctx=predict(w,x,b,s,t,True)
        grad=backward(w,ctx,2*(out-vel)/out.size)
        for n,g in enumerate(grad):
            m[n]=.9*m[n]+.1*g;v[n]=.999*v[n]+.001*g*g
            w[n]-=.0015*(.2+.8*np.cos(i*np.pi/4200)**2)*m[n]/(1-.9**i)/(np.sqrt(v[n]/(1-.999**i))+1e-8)
            ema[n]+=.05*(w[n]-ema[n])
    np.savez(D/f'cond_{h}_{seed}.npz',*ema)
def forecast(X,h,seed):
    with np.load(D/f'cond_{h}_{seed}.npz') as f:w=[f['arr_'+str(i)] for i in range(6)]
    b,line,y=design(X,h)
    z=np.random.default_rng(1800+seed).normal(size=(32*len(y),h))
    def decode(x):return np.maximum(0,(line+10)*np.exp(x)-10)
    center=decode(predict(w,np.zeros_like(y),b,0,1))
    draws=decode((z+predict(w,z,np.tile(b,(32,1)),0,1)).reshape(32,len(y),h))
    return center,draws
if __name__=='__main__':
    train,val,test=air()
    for h in sizes:
        for seed in [42,43,44]:
            fit(train,h,seed)
            print(h,seed,flush=True)
