from pathlib import Path
Path('figures').mkdir(exist_ok=True)
from PIL import Image,ImageDraw,ImageFont
import math,numpy as np,re
S=5;W=448
ink='#172E42';A='#155673';B='#A3461D';teal='#006B62';light='#DCE9F0';orange='#F9E6D8';gray='#526676';grid='#CED9DE';white='white'
def start(h):
 global im,d
 im=Image.new('RGB',(S*W,int(S*h)),white);d=ImageDraw.Draw(im)
def rect(x,y,w,h,c,outline=None):
 d.rectangle(tuple(round(k*S) for k in (x,y,x+w,y+h)),fill=c,outline=outline,width=4)
def line(points,col=ink,w=1):
 d.line([(round(x*S),round(y*S)) for x,y in points],fill=col,width=round(w*S),joint='curve')
def arrow(x,y,u,v,c=gray):
 line([(x,y),(u,v)],c,1.15);t=math.atan2(v-y,u-x)
 d.polygon([(u*S,v*S)]+[((u-5*math.cos(t+a))*S,(v-5*math.sin(t+a))*S) for a in [-.48,.48]],fill=c)
def txt(x,y,s,c=ink,fs=9,anchor='m',bold=False):
 fonts=[ImageFont.truetype('C:/Windows/Fonts/'+f,round(fs*S)) for f in ['simsun.ttc','timesbd.ttf' if bold else 'times.ttf']]
 bits=[(r,fonts[int(ord(r[0])<128)]) for r in re.findall('[ -~]+|[^ -~]+',str(s))]
 size=sum(f.getlength(r) for r,f in bits)
 x=x*S-{'m':.5,'l':0,'r':1}[anchor]*size
 for r,f in bits:
  d.text((x,y*S),r,font=f,fill=c,anchor='lm',stroke_width=int(bold and f==fonts[0]))
  x+=f.getlength(r)
def save(i):im.save('figures/fig%d.png'%i,dpi=(360,360))
start(91)
for y,col,bg,g,n in [(22,A,light,'甲',2),(68,B,orange,'乙',1)]:
 txt(19,y,g+'组',col,10,bold=True)
 for j in range(2):
  x=42+j*25;rect(x,y-10,21,20,bg if j<n else white,col)
  txt(x+10.5,y,'单' if j<n else '空',col if j<n else gray,8.7)
 arrow(95,y,120,y,col)
 for k in (-1,1):
  rect(126,y+k*9-6.5,37,13,bg,col);txt(144.5,y+k*9,g+str((k+3)//2)+' 车',col,8)
 line([(168,y-9),(173,y-9),(173,y+9),(168,y+9)],col)
 arrow(173,y,197,y,col);rect(199,y-11,59,22,bg,col);txt(228.5,y,'同步放行',col,9)
 line([(258,y),(280,y),(301,45)],col,1.4)
arrow(301,45,321,45)
rect(323,31,70,28,'#E4F2EF',teal);txt(358,45,'单向共享段',teal,9.5,bold=True)
arrow(393,45,411,45)
txt(430,45,'出口',ink)
arrow(215,34,215,56,gray);arrow(242,56,242,34,gray)
txt(229,45,'互报',ink,8.2)
txt(357,16,'每时隙至多一组',gray,8.8)
txt(357,74,'每组两车共运一单',gray,8.8)
save(1)
start(87)
for k,(lab,val,c) in enumerate([('时隙初','各读本组队长',A),('交换消息','判定通行权',teal),('完成服务','获准组移出一单',teal),('新单到达','各组独立试验',B),('时隙末','截断并登记丢单',A)]):
 x=4+k*91
 rect(x,6,76,33,light if c==A else orange if c==B else '#E4F2EF',c)
 txt(x+38,16,lab,c,9,bold=True);txt(x+38,29,val,ink,8.4)
 if k<4:arrow(x+76,22,x+90,22)
for y,g,t1,t2,c in [(55,'甲通行','(1, 1)','(2, 2)    无丢单',A),(75,'乙通行','(2, 0)','(2, 1)    甲丢一单',B)]:
 for x,st in zip([42,133,224,315,405],['(2, 1)',g,t1,'(1, 1)',t2]):
  txt(x,y,st,c,9.5,bold=True)
 for x in [65,157,248,335]:arrow(x,y,x+29,y,c)
save(2)
start(110)
for left,title,mat in [(0,'集中决策的最优动作集',[['停','乙','乙'],['甲','甲或乙','乙'],['甲','甲','甲或乙']]),(231,'双向各一比特的执行结果',[['停','乙','乙'],['甲','乙','乙'],['甲','甲','甲']])]:
 txt(left+108,9,title,ink,10,bold=True)
 txt(left+27,29,'甲＼乙',gray,8.8)
 for j in range(3):
  txt(left+76+j*52,29,j,gray,10)
  txt(left+27,48+24*j,j,gray,10)
  for k in range(3):
   lab=mat[j][k];x=left+51+k*52;y=37+24*j
   c={'甲':A,'乙':B,'停':gray,'甲或乙':teal}[lab]
   rect(x,y,50,22,{'甲':light,'乙':orange,'停':'#EAECEE','甲或乙':'#DDEFEA'}[lab])
   txt(x+25,y+11,lab,c,9.7,bold=True)
arrow(211,70,236,70)
save(3)
load=np.loadtxt('load.csv',delimiter=',')
learn=np.loadtxt('summary.csv',delimiter=',')
def point(x,y,c,r=2,sq=False):
 if sq:d.polygon([(x*S,(y-r*1.4)*S),((x+r*1.25)*S,(y+r)*S),((x-r*1.25)*S,(y+r)*S)],fill=c)
 else:d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
def plot(x0,x1,lo,hi,ticks,ys,xtitle,ytitle,series,log=False,height=121,mark=False):
 y0=22;y1=height-28
 def X(x):return x0+(x1-x0)*((math.log10(x)-math.log10(lo))/(math.log10(hi)-math.log10(lo)) if log else (x-lo)/(hi-lo))
 def Y(y):return y1-(y1-y0)*(y-ys[0])/(ys[-1]-ys[0])
 txt((x0+x1)/2,8,ytitle,ink,9.2,bold=True)
 for t in ys:
  y=Y(t);line([(x0,y),(x1,y)],gray if t==0 else grid,.65)
  txt(x0-5,y,f'{t:g}',gray,8.7,'r')
 for t in ticks:txt(X(t),y1+9,f'{t:g}',gray,8.5)
 line([(x0,y0),(x0,y1),(x1,y1)],gray,.7);txt((x0+x1)/2,y1+22,xtitle,ink,8.5)
 for i,(xs,vs,c) in enumerate(series):
  pts=[(X(x),Y(y)) for x,y in zip(xs,vs)]
  line(pts,c,1.45)
  if mark:
   for x,y in pts:point(x,y,c,1.8,i)
 return X,Y
start(131)
p=load[:,0]
X,Y=plot(29,211,.15,.85,[.15,.3,.45,.6,.75,.85],[-1.2,-.8,-.4,0,.4,.8],'单组到达概率','关键状态的动作成本差',[(p,load[:,1],A)],height=130)
x=X(.463757);y=Y(0);point(x,y,B,2.3);arrow(x+28,y-15,x+2,y-2,B);txt(x+44,y-20,'0.46376',B,9,bold=True)
txt(72,76,'满队优先',A,8.7);txt(180,49,'短队优先',B,8.7)
X,Y=plot(257,437,.15,.85,[.15,.3,.45,.6,.75,.85],[-.5,0,.5,1,1.5,2,2.5],'单组到达概率','满队优先相对固定优先的成本增量',[(p,load[:,4]-load[:,3],B)],height=130)
point(X(.45),Y(load[60,4]-load[60,3]),A,2.3)
txt(300,55,'低于零表示节省',gray,8.7);save(4)
start(119)
for p,x0,x1 in [(0.45,25,204),(0.5,249,428)]:
 rows=learn[learn[:,0]==p]
 k=rows[:,1]
 X,Y=plot(x0,x1,1,10000,[1,10,100,1000,10000],[0,25,50,75,100],'轮次（对数轴）','到达概率 '+format(p,'.2f')+'  /  最优率（%）',[(k,rows[:,3]/4,A),(k,rows[:,4]/4,B),(k,rows[:,5]/4,teal)],True,103,False)
 for series,col in [(3,A),(4,B),(5,teal)]:
  for x,y in zip(k,rows[:,series]/4):point(X(x),Y(y),col,1.6,series==4)
for pos,txt0,c in [(84,'直接贪心',A),(183,'分散协议',B),(280,'估计模型后规划',teal)]:
 line([(pos,112),(pos+16,112)],c,1.5);point(pos+8,112,c,1.7,c==B);txt(pos+20,112,txt0,c,9,'l')
save(5)
