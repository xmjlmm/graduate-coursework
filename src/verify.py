from evaluate import *
import hashlib
assert hashlib.sha256(Path('data/air.zip').read_bytes()).hexdigest()=='40cdd29c24918e855133dce280ff59779bb0b5852898e05bafcf422a4cc0a175'
r=np.random.default_rng(8)
w=init(r,2,4)
x=r.normal(size=(8,2))
z,cache=net(w,x,.2,.7,True)
grad=backward(w,cache,2*z/z.size)
for v,g in zip(w,grad):
    for idx in np.ndindex(v.shape):
        a=v[idx]
        v[idx]=a+1e-6
        high=np.mean(net(w,x,.2,.7)**2)
        v[idx]=a-1e-6
        low=np.mean(net(w,x,.2,.7)**2)
        v[idx]=a
        assert abs((high-low)/2e-6-g[idx])<1e-7
for k in ('ring','checker','air','moons'):
    for seed in (42,43,44):
        for mode in ('psd','fm','ddim'):
            w=model(k,mode,seed)
            assert all(np.isfinite(a).all() for a in w)
for name,count in [('toy',1512),('air',684),('ensemble',48)]:
    with open(R/(name+'.csv')) as fp:
        rows=list(csv.DictReader(fp))
        assert len(rows)==count
        for row in rows:
            assert all(np.isfinite(float(x)) for key,x in row.items() if x and key not in ('method','k','c'))
            if name=='toy':assert float(row['post'])==1
            if name=='air':assert float(row['obs'])<1e-6
    print(name,count,'OK')
print('Derivative, data, checkpoints and constraints verified.')
