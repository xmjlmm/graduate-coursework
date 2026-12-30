"""计算策略成本、动作成本差和可行消息集。"""
from fractions import Fraction as R
from itertools import product
import csv
states=sorted(product(range(3),repeat=2),key=sum)
discount=R(9,10)
def solve(A):
    for i in range(9):
        pivot=next(j for j in range(i,9) if A[j][i]!=0)
        A[pivot],A[i]=A[i],A[pivot]
        A[i]=[v/A[i][i] for v in A[i]]
        for j in range(9):
            if i==j:continue
            A[j]=[v-A[j][i]*w for v,w in zip(A[j],A[i])]
    return [row[9:] for row in A]

def kernel(p):
    K={}
    for a,b in states:
        for u in [0]+([1] if a else [])+([2] if b else []):
            row=[R(0)]*9
            loss=R(0)
            for x,y in product((0,1),repeat=2):
                w=(p if x else 1-p)*(p if y else 1-p)
                aa=a+x-(u==1);bb=b+y-(u==2)
                loss+=w*((aa==3)+(bb==3))
                row[states.index((min(aa,2),min(bb,2)))]+=w
            K[a,b,u]=(row,[R(a),R(b),loss,R(u>0)])
    return K

def action(a,b,kind):
    if kind=='coin':return [int(a>0),2*int(b>0)]
    if kind=='fixed':return [1 if a else 2 if b else 0]
    if not a*b:return [1 if a else 2 if b else 0]
    if kind=='long':return [1 if a>=b else 2]
    if kind=='full':return [1 if a==2 else 2]
    if kind=='short':return [1 if a==1 else 2]
    raise ValueError(kind)

def assess(K,kind):
    system=[]
    for i,(a,b) in enumerate(states):
        actions=action(a,b,kind)
        rows=[sum(K[a,b,u],[]) for u in actions]
        avg=[sum(col)/len(rows) for col in zip(*rows)]
        system.append([R(i==j)-discount*v for j,v in enumerate(avg[:9])]+avg[9:])
    sol=solve(system)
    V=[a+b+6*l for a,b,l,s in sol]
    H1,H2,L,S=sol[0]
    gaps={(a,b,u):a+b+6*cost[2]+discount*sum(x*y for x,y in zip(row,V))-V[states.index((a,b))] for (a,b,u),(row,cost) in K.items()}
    return [H1,H2,L,S,V[0]],V,gaps

def exact():
    with open('exact_values.csv','w',newline='') as f,open('exact_gaps.csv','w',newline='') as g:
        w,z=csv.writer(f),csv.writer(g)
        w.writerow(['p','rule','H_A','H_B','L','S','J','J_exact'])
        z.writerow(['p','q_A','q_B','action','value','gap','gap_exact'])
        for p,best in [(R(9,20),'full'),(R(1,2),'short')]:
            K=kernel(p)
            metrics,V,gaps=assess(K,best)
            for (a,b,u),v in gaps.items():
                val=V[states.index((a,b))]
                z.writerow([float(p),a,b,u,float(val),float(v),str(v)])
            print('p =',float(p),'min positive gap',float(min(x for x in gaps.values() if x>0)),'optimal J',float(metrics[-1]))
            for kind in ['coin','fixed','full','long','short']:
                out,values,adv=assess(K,kind)
                print(kind,*[round(float(x),7) for x in out])
                w.writerow([float(p),kind,*map(float,out),str(out[-1])])
            x=assess(K,'full')[0];y=assess(K,'fixed')[0]
            print('罚值交点',float((x[0]+x[1]-y[0]-y[1])/(y[2]-x[2])))
            # 在两个固定负载下枚举二值消息划分是否满足严格最优约束
            for fixedtie in [False,True]:
                counts=[]
                for na,nb in product((1,2,3),repeat=2):
                    count=0
                    for ea in product(range(na),repeat=3):
                        for eb in product(range(nb),repeat=3):
                            # 枚举两个等长非空状态选哪一组
                            for ties in ([(1,1)] if fixedtie else product([1,2],repeat=2)):
                                A={};B={};ok=True
                                for a,b in states:
                                    u=ties[a-1] if a==b and a else action(a,b,best)[0]
                                    if A.setdefault((a,eb[b]),u==1)!=(u==1) or B.setdefault((b,ea[a]),u==2)!=(u==2):
                                        ok=False;break
                                count+=ok
                    if count:counts.append((na,nb))
                print('固定平局' if fixedtie else '保留平局',counts)

if __name__ == "__main__":
    exact()
