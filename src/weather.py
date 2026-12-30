"""Pointwise weather-conditioned PSD for marginal imputation. Weather remains observed."""
from conditional import *
def weather(years,stride):
    with zipfile.ZipFile('data/air.zip') as z:
        rows=[i for i in csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())) if int(i['year']) in years]
    a=np.array([[float(i['pm2.5']) if i['pm2.5']!='NA' else np.nan,float(i['TEMP']),float(i['DEWP']),float(i['PRES']),np.log1p(float(i['Iws'])),float(i['Ir']),float(i['hour']),float(i['month'])]+[int(i['cbwd']==w) for w in ['NW','NE','SE','cv']] for i in rows])
    b=np.lib.stride_tricks.sliding_window_view(a,48,axis=0)[::stride].transpose(0,2,1)
    b=b[np.isfinite(b).all((1,2))]
    x,t,d,p,v,r,hr,mo=b[:,:,:8].transpose(2,0,1)
    phase=hr*np.pi/12
    c=np.stack([(t-10)/15,d/15,(t-d)/10,(p-1015)/12,v/3,np.minimum(r,1),np.sin(phase),np.cos(phase),np.sin(mo*np.pi/6),np.cos(mo*np.pi/6),*b[:,:,8:].transpose(2,0,1)],2)
    return x,c
def inputs(X,C,h,j,k,met):
    a=(48-h)//2;b=a+h
    l=X[j,a-1];r=X[j,b]
    u=(k+1)/(h+1)
    line=l*(1-u)+u*r
    f=np.stack([l/100,r/100,np.log((l+10)/70),np.log((r+10)/70),line/100,u,1-u,np.broadcast_to(h/24,u.shape),(l-X[j,a-2])/50,(r-X[j,b+1])/50,(l-X[j,a-4])/70,(r-X[j,b+3])/70],1)
    if met:
        c=C[j,a+k]
        f=np.c_[f,c,c-C[j,a-1],c-C[j,b]]
    return f,line,X[j,a+k]
def learn(X,C,seed,met,reg):
    r=np.random.default_rng(seed)
    d=54 if met else 12
    w=init(r,1,64)
    w[0]=r.normal(size=(d+6,64))/np.sqrt(d+6)
    ema=[p.copy() for p in w];m=[0]*6;v=[0]*6
    for i in range(1,4501):
        h=r.choice(sizes,192);j=r.integers(len(X),size=192)
        c,line,y=inputs(X,C,h,j,r.integers(h),met)
        s=r.random((192,1));z=r.normal(size=s.shape)
        if reg:
            out,ctx=predict(w,np.zeros_like(z),c,0,1,True)
            e=out-(y-line)[:,None]/60
            delta=e/np.sqrt(e*e+.0025)/192
        else:
            y=np.log((y+10)/(line+10))[:,None]
            t=s.copy()
            if i>1500:
                gap=r.random((96,1))*min(1,(i-1500)/1500)
                gap[:32]=min(1,(i-1500)/1500)
                s[:96]*=1-gap;t[:96]=s[:96]+gap
            x=(1-s)*z+s*y
            tar=y-z
            if i>1500:
                mid=(s[:96]+t[:96])/2
                p=predict(ema,x[:96],c[:96],s[:96],mid)
                q=predict(ema,x[:96]+gap*p/2,c[:96],mid,t[:96])
                tar[:96]=(p+q)/2
            out,ctx=predict(w,x,c,s,t,True)
            delta=2*(out-tar)/192
        for n,g in enumerate(backward(w,ctx,delta)):
            m[n]=.9*m[n]+.1*g;v[n]=.999*v[n]+.001*g*g
            w[n]-=.002*(.15+.85*np.cos(i*np.pi/9000)**2)*m[n]/(1-.9**i)/(np.sqrt(v[n]/(1-.999**i))+1e-8)
            ema[n]+=.04*(w[n]-ema[n])
    np.savez(D/f'w_{met}_{reg}_{seed}.npz',*ema)
if __name__=='__main__':
    X,C=weather([2010,2011,2012],3)
    assert np.array_equal(X,air()[0])
    for seed in (42,43,44):
        for met,reg in [(1,0),(1,1),(0,0)]:
            learn(X,C,seed,met,reg)
            print(seed,met,reg,flush=True)

