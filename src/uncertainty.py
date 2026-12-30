"""Calibrate marginal prediction bands on 2013, assess 2014."""
from weather_test import *
def evaluate(y,p,s,q):
    lo=np.maximum(0,p-q*s);hi=p+q*s
    loss=hi-lo+20*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
    return [(hi-lo).mean(),((y>=lo)&(y<=hi)).mean(),loss.mean()],loss.mean(1)
allloss={}
with open(D/'interval.csv','w',newline='') as fp:
    out=csv.writer(fp);out.writerow(['hours','method','q','width','coverage','score'])
    for h in sizes:
        y,f,lo,hi=score(V,A,h);z,g,L,H=score(T,B,h)
        for name,s,S in [('constant',1,1),('level',f['reg']+30,g['reg']+30),('flow',np.maximum(10,hi-lo),np.maximum(10,H-L))]:
            q=np.quantile(abs(y-f['reg'])/s,.90)
            row,loss=evaluate(z,g['reg'],S,q)
            out.writerow([h,name,q,*row]);allloss.setdefault(name,[]).append(loss)
            print(name,h,np.round(row,3))
for k,e in allloss.items():
    diff=np.mean(np.array(e)-allloss['constant'],0)
    print(k,np.mean(e),np.quantile(diff[i].mean((1,2)),[.025,.975]))
