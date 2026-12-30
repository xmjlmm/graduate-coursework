from weather import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def draws_for(X,C,h,met,reg):
    j,k=np.indices((len(X),h)).reshape(2,-1)
    c,line,y=inputs(X,C,h,j,k,met)
    masked=X.copy()
    a=(48-h)//2
    masked[:,a:a+h]=np.nan
    b,ll,_=inputs(masked,C,h,j,k,met)
    assert np.array_equal(c,b) and np.array_equal(line,ll)
    vals=[]
    for seed in (42,43,44):
        with np.load(D/f'w_{met}_{reg}_{seed}.npz') as f:w=[f['arr_'+str(i)] for i in range(6)]
        if reg:
            v=line+60*predict(w,np.zeros((len(c),1)),c,0,1).ravel()
            vals.append(np.maximum(0,v.reshape(-1,h)))
        else:
            for z in [0.,-1.644854,1.644854]:
                vel=predict(w,np.full((len(c),1),z),c,0,1).ravel()
                vals.append(np.maximum(0,(line+10)*np.exp(z+vel)-10).reshape(-1,h))
    return np.mean(np.array(vals).reshape(3,-1,len(X),h),axis=0)
def score(X,C,h):
    c,l,y=design(X,h)
    p,lo,hi=draws_for(X,C,h,1,0)
    return y,dict(line=l,plain=draws_for(X,C,h,0,0)[0],reg=draws_for(X,C,h,1,1)[0],psd=p),lo,hi
tr,va,te=air()
V,A=weather([2013],48)
T,B=weather([2014],48)
assert np.array_equal(va,V) and np.array_equal(te,T)
weights=np.arange(11)/10
loss=[]
for h in sizes:
    y,f,_,_=score(V,A,h)
    loss.append([abs(f['line']+a*(f['psd']-f['line'])-y).mean() for a in weights])
np.savetxt(D/'weather_validation.csv',np.c_[weights,np.array(loss).T],delimiter=',',header='alpha,5,14,24,34',comments='')
w=weights[np.argmin(np.mean(loss,0))]
print('val weight',w,np.mean(loss,0))
errs={};rows=[]
for h in sizes:
    y,f,lo,hi=score(T,B,h)
    f['mix']=f['line']+w*(f['psd']-f['line'])
    print(h,'cross',np.mean(lo>hi),'coverage',np.mean((y>=lo)&(y<=hi)),'width',np.mean(hi-lo))
    np.savez(D/f'weather_{h}.npz',truth=y,lo=lo,hi=hi,**f)
    for name,p in f.items():
        e=p-y
        errs.setdefault(name,[]).append(abs(e).mean(1))
        rows.append([h,name,abs(e).mean(),np.sqrt((e**2).mean())])
with open(D/'weather_metrics.csv','w',newline='') as fp:
    writer=csv.writer(fp);writer.writerow(['h','method','mae','rmse']);writer.writerows(rows)
# Paired circular moving block resampling, 4 windows/block
i=(np.random.default_rng(2026).integers(0,len(T),(5000,38,1))+np.arange(4))%len(T)
for k,e in errs.items():
    print(k,np.mean(e,1).round(3),np.mean(e).round(4),np.mean([row[-1] for row in rows if row[1]==k]).round(3))
    for base in ['line','reg']:
        diff=np.mean(np.array(e)-errs[base],0)
        print(base,np.quantile(diff[i].mean((1,2)),[.025,.975]).round(3),np.mean(diff<0))
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(9,3.3))
for ax,j in zip(axs,[0,1]):
    a=(48-24)//2
    d=np.load(D/'weather_24.npz')
    ax.axvspan(a-.5,a+23.5,color='#e3edf2')
    ax.plot(T[j],color='#142d54',label='真实浓度')
    for key,col,label in [('line','#bb4a28','线性插值'),('psd','#008979','气象条件 PSD')]:
        ax.plot(range(a-1,a+25),np.r_[T[j,a-1],d[key][j],T[j,a+24]],color=col,ls='--' if key=='line' else '-',label=label)
    ax.set(title='测试窗口 '+str(j+1),ylabel='PM2.5（μg/m³）',xlabel='小时序号',xlim=(0,47))
axs[0].legend(fontsize=8,frameon=False)
plt.tight_layout();plt.savefig(D/'weather.png',dpi=250,bbox_inches='tight')
