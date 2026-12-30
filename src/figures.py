from train import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
if Path('C:/Windows/Fonts/msyh.ttc').exists():plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':10,'axes.labelcolor':'#20384a','axes.edgecolor':'#94a3b8'})
def read(n):
    return np.genfromtxt(R/(n+'.csv'),delimiter=',',dtype=None,names=True,encoding='utf8')
T=read('toy')
B=read('air')
E=read('ensemble')
def save(n):
    plt.tight_layout()
    plt.savefig(R/(n+'.png'),dpi=260,bbox_inches='tight')
    plt.close()
fig,axs=plt.subplots(2,4,figsize=(9,4.4))
for axes,k in zip(axs,['ring','moons']):
    d=np.load(R/(k+'_examples.npz'))
    for ax,name,title in zip(axes,['ref','raw','end','fixed'],['条件参考','未校正','仅末端投影','逐步校正']):
        x=d[name]
        ax.axvspan(-2,-.25,color='#f6e5de')
        ax.axvline(-.25,c='#c36b42',lw=.8)
        ax.scatter(*x.T,s=2,color='#0c7181',alpha=.52,linewidths=0)
        ax.set(xlim=(-2,2),ylim=(-2,2),xticks=[-1,0,1],yticks=[-1,0,1])
        if k=='ring':ax.set_title(title)
        if name=='ref':ax.set_ylabel('八高斯' if k=='ring' else '双月')
save('geometry')
colors=['#a2482a','#34528a','#007c76','#836199']
fig,axs=plt.subplots(1,2,figsize=(8.4,3.25))
for col,met,label in zip(colors,['end','cps','fixed','adaptive'],['末端投影','CPS 简化版','固定权重','自适应']):
    for ax,d,var,ylabel in zip(axs,[T,B],['sw','mae'],['平均切片距离','缺口 MAE（μg/m³）']):
        xs=[1,3,7,15,31]
        ax.plot(xs,[d[var][(d['method']==met)&(d['nfe']==n)].mean() for n in xs],marker='o',markersize=4,lw=1.6,color=col,label=label)
        ax.set(xticks=xs,xlabel='网络调用次数',ylabel=ylabel)
        ax.grid(axis='y',alpha=.25)
axs[0].legend(fontsize=8,frameon=False,ncol=2)
save('budget')
fig,axs=plt.subplots(1,2,figsize=(8.4,3.1))
for col,met,label in zip(colors,['end','cps','fixed','adaptive'],['末端投影','CPS 简化版','固定权重','自适应']):
    for ax,d in zip(axs,[B[B['nfe']==7],E]):
        xs=[10,30,50,70]
        ax.plot(xs,[d['mae'][(d['method']==met)&(d['c']==n)].mean() for n in xs],marker='o',markersize=4,color=col,label=label)
for ax,title in zip(axs,['单次生成','32 次生成的中位数']):
    ax.plot(xs,[B['mae'][(B['method']=='interp')&(B['c']==n)].mean() for n in xs],'k--',label='线性插值')
    ax.set(title=title,xticks=xs,xlabel='名义缺失比例（%）',ylabel='MAE（μg/m³）',ylim=(0,104))
    ax.grid(axis='y',alpha=.2)
axs[1].legend(fontsize=8,frameon=False,ncol=2)
save('gap')
d=np.load(R/'air_examples.npz')
fig,axs=plt.subplots(1,2,figsize=(8.6,3.1))
for ax,i in zip(axs,[0,1]):
    ax.axvspan(16.5,30.5,color='#e3edf2')
    for k,l,c in zip(['truth','interp','fixed'],['真实值','线性插值','逐步校正'],['#173044','#bd5b30','#007d77']):
        ax.plot(d[k][i],color=c,lw=1.5,ls='--' if k=='interp' else '-',label=l,zorder=3 if k=='truth' else 2)
    ax.set(xlabel='窗口内小时序号',ylabel='PM2.5（μg/m³）',title='测试窗口 '+str(i+1),xlim=(0,47))
axs[0].legend(fontsize=8,frameon=False)
save('series')
