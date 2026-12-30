"""Aggregate paper tables 3–8 from the current experiment directory."""
from train import air, np, Path, csv
from statistics import mean

weights = [p for pattern in ('results/*_4?.npz','v2/cond_*.npz','v2/w_*.npz')
           for p in Path('.').glob(pattern)]
assert len(weights) == 57
for path in weights:
    with np.load(path, allow_pickle=False) as f:
        assert all(np.isfinite(f['arr_'+str(i)]).all() for i in range(6))
print('Models:',len(weights),'  Windows (train / validation / test):',*[len(x) for x in air()])

def read(name):
    with open(name+'.csv',newline='') as fp:
        return list(csv.DictReader(fp))

def avg(rows, field, **conditions):
    return mean(float(r[field]) for r in rows if all(r[k]==str(v) for k,v in conditions.items()))

def row(method, values):
    print(f'{method:10}',*(f'{v:10.5f}' for v in values))

toy, air_rows, ens, vector, weather, interval = map(read,[
    'results/toy','results/air','results/ensemble','v2/metrics','v2/weather_metrics','v2/interval'])
print('Table 3 | SW, MMD, pre (fraction), ms')
for m in ['ddim','cps','fm','end','fixed','linear','square','adaptive']:
    row(m,[avg(toy,key,method=m,nfe=7) for key in ['sw','mmd','pre','ms']])
print('Table 4 | SW: plane, disk, both')
for m in ['fm','cps','end','fixed','adaptive']:
    row(m,[avg(toy,'sw',method=m,nfe=7,c=c) for c in ['plane','disk','both']])
print('Table 5 | MAE by gap (5,14,24,34 h), mean MAE, mean RMSE')
for m in ['interp','ddim','cps','fm','end','fixed','adaptive']:
    n = 0 if m=='interp' else 7
    row(m,[avg(air_rows,'mae',method=m,nfe=n,c=c) for c in [10,30,50,70]]+
          [avg(air_rows,k,method=m,nfe=n) for k in ['mae','rmse']])
print('Table 6 | MAE, RMSE, coverage (fraction), width')
for m in ['end','cps','fixed','adaptive']:
    row(m,[avg(ens,key,method=m) for key in ['mae','rmse','coverage90','width90']])
for name in ['v2/validation','v2/weather_validation']:
    best=min(read(name),key=lambda r:mean(float(r[str(h)]) for h in [5,14,24,34]))
    print(name,'alpha =',round(float(best['alpha']),1))
print('Section 4.5 | mean MAE')
for m in ['line','median','blend']:
    row(m,[avg(vector,'mae',method=m)])
print('Table 7 | MAE by gap (5,14,24,34 h), mean MAE, mean RMSE')
for m in ['line','plain','psd','mix','reg']:
    row(m,[avg(weather,'mae',method=m,h=h) for h in [5,14,24,34]]+
          [avg(weather,k,method=m) for k in ['mae','rmse']])
print('Table 8 | coverage (fraction), width, interval score')
for m in ['constant','level','flow']:
    row(m,[avg(interval,key,method=m) for key in ['coverage','width','score']])
