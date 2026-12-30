import numpy as np,csv
from simulation import model,evaluate
m=model(p=np.array([.30,.60]))
with open('hetero.csv') as f: rows=list(csv.DictReader(f))
with open('separate.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow('seed trial pa pb ok gap actions'.split())
 out=[]
 for seed in range(467,477):
  rng=np.random.default_rng(seed)
  cnt=np.zeros((40,2),int)
  for j in range(100):
   cnt+=(rng.random((100,40,21,2))<[.3,.6]).sum((0,2))
  for n,x in enumerate(cnt):
   row=rows[len(out)]
   assert abs(x.sum()/420000-float(row['phat']))<1e-12
   for method in ('raw','pooled'):
    pol=np.array(list(map(int,row[method+'_policy'])))
    assert abs(evaluate(m,pol)[2]-m[6][0]-float(row[method+'_gap']))<1e-9
   a=model(p=x/210000)[7].argmin(1)
   ok=int((m[7][np.arange(9),a]-m[6]<1e-8).all())
   gap=evaluate(m,a)[2]-m[6][0]
   out.append([ok,gap])
   w.writerow([seed,n,*(x/210000),ok,gap,''.join(map(str,a))])
 print(np.mean(out,axis=0))
