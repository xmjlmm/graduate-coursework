from conditional import *
train,val,test=air()
def run(X,h):
    c,line,y=design(X,h)
    centers,draws=zip(*(forecast(X,h,j) for j in (42,43,44)))
    paths=np.vstack(draws)
    a=(48-h)//2
    xx=X.copy();xx[:,a:a+h]=999
    assert np.array_equal(forecast(xx,h,42)[0],centers[0])
    u=np.arange(1,h+1)/(h+1)
    logline=np.exp(np.log(X[:,a-1:a]+10)*(1-u)+np.log(X[:,a+h:a+h+1]+10)*u)-10
    c0,l0,y0=design(train,h)
    x0=np.c_[c0,np.ones(len(c0))]
    beta=np.linalg.solve(x0.T@x0+50*np.eye(x0.shape[1]),x0.T@np.log((y0+10)/(l0+10)))
    ridge=np.maximum(0,(line+10)*np.exp(np.c_[c,np.ones(len(c))]@beta)-10)
    return y,dict(line=line,logline=logline,ridge=ridge,center=np.mean(centers,0),median=np.median(paths,0),single=paths[0]),paths
alpha=np.arange(0,1.01,.1)
valid=[]
for h in sizes:
    y,f,_=run(val,h)
    valid.append([abs(f['line']+a*(f['median']-f['line'])-y).mean() for a in alpha])
np.savetxt(D/'validation.csv',np.c_[alpha,np.array(valid).T],delimiter=',',header='alpha,5,14,24,34',comments='')
a=alpha[np.argmin(np.mean(valid,axis=0))]
print('alpha',a)
rows=[];errs={};errs2={}
for h in sizes:
    y,f,paths=run(test,h)
    f['blend']=f['line']+a*(f['median']-f['line'])
    np.savez(D/f'test_{h}.npz',truth=y,paths=paths,**f)
    lo,hi=np.quantile(paths,[.05,.95],axis=0)
    print(h,'coverage',((y>=lo)&(y<=hi)).mean(),'width',(hi-lo).mean())
    for k,p in f.items():
        e=p-y
        errs.setdefault(k,[]).append(abs(e).mean(1))
        errs2.setdefault(k,[]).append((e**2).mean(1))
        rows.append([h,k,abs(e).mean(),np.sqrt((e**2).mean())])
with open(D/'metrics.csv','w',newline='') as fp:
    w=csv.writer(fp);w.writerow(['hours','method','mae','rmse']);w.writerows(rows)
i=np.random.default_rng(2026).integers(0,len(test),(5000,len(test)))
for k,e in errs.items():
    diff=np.mean(np.array(e)-errs['line'],0)
    print(k,np.mean(e,1).round(3),round(np.mean(e),4),np.sqrt(np.mean(errs2[k],1)).mean().round(3),np.quantile(diff[i].mean(1),[.025,.975]).round(3))
