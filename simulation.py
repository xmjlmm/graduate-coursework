"""双组分拣机器人通道调度。Python 3 和 NumPy 即可运行。动作 0/1/2 对应停、甲、乙。"""
import numpy as np
from itertools import product
gamma=.9
def model(K=2,p=.45):
    s=np.array(list(product(range(K+1),repeat=2)))
    n=len(s)
    b=np.array([[0,0],[1,0],[0,1]])
    valid=(s[:,None]>=b).all(2)
    r=(s[:,None]-b).clip(0)
    x=np.array(list(product(range(2),repeat=2)))
    prob=np.prod(np.where(x,p,1-p),1)
    y=r[:,:,None]+x
    loss=(y>K).sum(3)
    cost=s.sum(1)[:,None,None]+6*loss
    ix=y.clip(max=K)@np.array([K+1,1])
    P=(prob@np.eye(n)[ix])
    c=cost@prob
    c[~valid]=np.inf
    V=np.zeros(n)
    for it in range(5000):
        Q=c+gamma*P@V
        W=Q.min(1)
        if abs(V-W).max()<1e-12:break
        V=W
    return s,valid,ix,cost,P,c,V,Q,loss@prob
def evaluate(m,policy):
    s,valid,ix,cost,P,c,V,Q,loss=m
    n=len(s)
    pi=np.eye(3)[policy] if policy.ndim==1 else policy
    assert np.all(pi[~valid]==0)
    A=np.eye(n)-gamma*np.einsum('ia,iaj->ij',pi,P)
    vals=np.linalg.solve(A,np.column_stack([s.sum(1),(loss*pi).sum(1),s[:,0],s[:,1],pi[:,1],pi[:,2]]))
    a,b,u,v,t1,t2=vals[0]
    return np.array([a,b,a+6*b,u,v,t1,t2])
def policies(m):
    s=m[0]
    a,b=s.T
    fixed=np.where(a>0,1,np.where(b>0,2,0))
    urgent=np.where(a==a.max(),1,np.where(b>0,2,np.where(a>0,1,0)))
    coin=.5*(np.eye(3)[(a>0).astype(int)]+np.eye(3)[2*(b>0).astype(int)])
    return [coin,fixed,urgent,m[7].argmin(1)]
def difference(p):
    m=model(2,p)
    return m[7][7,2]-m[7][7,1]
def threshold():
    lo,hi=.46,.47
    for _ in range(35):
        mid=(lo+hi)/2
        if difference(mid)>0: lo=mid
        else: hi=mid
    return mid
