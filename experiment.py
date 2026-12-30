"""运行 python experiment.py 生成逐次试验、汇总、策略与扫描数据。"""
import numpy as np
import csv
from simulation import model,evaluate,policies,difference,threshold,gamma
CHECKS=(1,5,10,20,50,100,200,500,1000,2000,5000,10000)

def protocol(states,r):
    # 各自读取本地队长，双方同时发送一位。甲本地重建乙指令。
    a,b=states.T
    ma=(a==r)
    mb=(b>0)
    act_b=mb & ~ma
    act_a=(a>0)& ~(mb & ~(a==r))
    assert not np.any(act_a & act_b)
    return act_a.astype(int)+2*act_b

def train(p,seed,R=40):
    m=model(p=p)
    s,valid,ix,cost,P,c,V,Q,loss=m
    i,j=np.where(valid)
    h=np.arange(R)[:,None]
    T=np.broadcast_to(np.where(valid,0.,np.inf),(R,*valid.shape)).copy()
    rng=np.random.default_rng(seed)
    count=np.zeros(R,dtype=int)
    X=np.array([[0,0],[0,1],[1,0],[1,1]])
    F=np.eye(9)[ix[i,j]].transpose(1,0,2).reshape(4,-1)
    acts=np.stack([protocol(s,r) for r in (1,2)])
    def planning(phat):
        # 两种处理共享每次到达。规划仅知道缓冲结构、成本和到达分布族。
        pr=np.prod(np.where(X[None],phat[:,None,None],1-phat[:,None,None]),2)
        C=pr@cost[i,j].T
        kernel=(pr@F).reshape(R,len(i),len(s))
        U=np.zeros((R,len(s)))
        B=np.full_like(T,np.inf)
        for _ in range(500):
            B[:,i,j]=C+gamma*(kernel@U[:,:,None])[:,:,0]
            W=B.min(2)
            if np.abs(W-U).max()<1e-11: break
            U=W
        else:raise ArithmeticError('规划未收敛')
        return B.argmin(2)
    for k in range(1,max(CHECKS)+1):
        xx=rng.random((R,len(i),2))<p
        z=xx@np.array([2,1])
        count+=xx.sum(axis=(1,2))
        Y=cost[i,j,z]+gamma*T.min(2)[h,ix[i,j,z]]
        T[:,i,j]+=(Y-T[:,i,j])*k**(-.6)
        if k not in CHECKS: continue
        d1=T[:,7,2]-T[:,7,1]
        d2=T[:,5,1]-T[:,5,2]
        r=1+((d1+d2)>=0).astype(int)
        phat=count/(2*k*len(i))
        choices=(T.argmin(2),acts[r-1],planning(phat))
        rows=[]
        for pol in choices:
            inc=np.array([evaluate(m,t)[2]-V[0] for t in pol])
            good=(Q[np.arange(len(s)),pol]-V<1e-8).all(1)
            assert inc.min()>-1.e-8
            inc[np.abs(inc)<1.e-9]=0
            rows.extend([good.astype(int),inc])
        err=np.abs(T[:,i,j]-Q[i,j]).max(1)
        for n in range(R):
            yield [p,seed,n,k,count[n],phat[n],d1[n],d2[n],r[n],err[n],*[v[n] for v in rows],*[''.join(map(str,pol[n])) for pol in choices]]

def run():
    rows=[]
    for p,start in [(.45,267),(.5,367)]:
        for seed in range(start,start+10):
            rows.extend(train(p,seed))
    with open('trials.csv','w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow('p seed trial k arrivals phat gap21 gap12 r sup_error raw_ok raw_costgap protocol_ok protocol_costgap planning_ok planning_costgap raw_actions protocol_actions planning_actions'.split())
        w.writerows(rows)
    data=np.array([r[:16] for r in rows])
    summary=[]
    for p in [.45,.50]:
        for k in CHECKS:
            d=data[(data[:,0]==p)&(data[:,3]==k)]
            assert len(d)==400
            diff=d[:,11]-d[:,13]
            summary.append([p,k,len(d),*d[:,[10,12,14]].sum(0),*d[:,[11,13,15]].mean(0),diff.mean(),diff.std(ddof=1)/np.sqrt(len(d)),np.median(d[:,9]),(d[:,6]*d[:,7]<0).sum()])
    np.savetxt('summary.csv',summary,delimiter=',',header='p,k,N,raw_ok,protocol_ok,planning_ok,raw_costgap,protocol_costgap,planning_costgap,paired_saving,se_saving,median_sup_error,opposite_signs')
    for row in summary:
        if row[1] in [10,100,500,10000]:print(' '.join(f'{a:.7g}' for a in row))
    sweep=[]
    for p in np.linspace(.15,.85,141):
        m=model(p=p)
        v=np.stack([evaluate(m,t) for t in policies(m)])
        delta=m[7][7,2]-m[7][7,1]
        pi=protocol(m[0],2 if delta>=0 else 1)
        assert np.max(m[7][np.arange(9),pi]-m[6])<1e-8
        sweep.append([p,delta,*v[:,2],v[2,0]-v[1,0],6*(v[1,1]-v[2,1])])
    np.savetxt('load.csv',sweep,delimiter=',',header='p,action_gap,coin,fixed,full_first,optimal,extra_inventory,avoided_loss_cost')
    print('变号点',threshold())
if __name__=='__main__':run()

