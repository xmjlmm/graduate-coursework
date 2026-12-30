import numpy as np,csv
from experiment import train,model,evaluate
p=np.array([.30,.60])
m=model(p=p)
print(m[7].argmin(1),m[6][0])
def excess(t):return evaluate(m,np.array(list(map(int,t))))[2]-m[6][0]
t=model()[7].argmin(1)
for a in (1,2):
 for b in (1,2):
  t[4],t[8]=a,b
  print(t,excess(t))
with open('hetero.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow('seed trial phat raw_ok raw_gap pooled_ok pooled_gap raw_policy pooled_policy'.split())
 data=[]
 for seed in range(467,477):
  for x in train(p,seed):
   if x[3]==10000:
    w.writerow([x[i] for i in (1,2,5,10,11,14,15,16,18)])
    data.append(x[10:16])
 a=np.array(data)
 print(a.mean(0),a.sum(0),np.std(a[:,5]-a[:,1],ddof=1)/20)
