"""Manuscript graphics from saved aggregate results only."""
from pathlib import Path
import numpy as np,json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
D=Path(__file__).resolve().parent
P=D.parents[1]/'figures' if D.name=='ranking' else D.parent/'figures'
P.mkdir(exist_ok=True)
a=json.loads((D/'summary.json').read_text())['norman']
m=np.arange(454,910)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#61717c','xtick.color':'#293c49','ytick.color':'#293c49','axes.labelcolor':'#233742','axes.titlesize':9,'axes.titleweight':'bold','pdf.fonttype':42,'axes.linewidth':.6,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.6,'ytick.major.size':2.6,'legend.fontsize':7.3,'text.color':'#102f40'})
blue='#104e71';teal='#008374';red='#b0441e';grey='#69757b'
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.78,2.52),gridspec_kw={'width_ratios':[1.17,1]})
fig.subplots_adjust(left=.095,right=.991,top=.855,bottom=.195,wspace=.287)
ax.set_title('(a)  GEARS minus scGPT',loc='left',pad=7)
for i,col,lab in [(0,'#c3dce8','Moments only'),(-1,blue,'After 1,024 draws')]:
 lo,hi=np.array(a[i]['intervals']).T*1000
 ax.fill_between(m,lo,hi,color=col,label=lab,lw=.45,edgecolor=col)
ax.axhline(0,c='#435462',linestyle=(0,(3,2)),lw=.7)
ax.set(xlim=(454,909),ylim=(-13,20),xticks=[454,550,642,750,825,909],yticks=[-10,-5,0,5,10,15,20],xlabel='Controls per group',ylabel='Expected gap  (× 1,000)')
ax.legend(handlelength=1.05,frameon=False,loc='upper right',borderaxespad=.22)
ax.annotate('27 unresolved sizes',xy=(645,0),xytext=(467,-9.7),arrowprops=dict(arrowstyle='->',lw=.7,color=grey),size=7.4)
bx.set_title('(b)  Sizes with a certified leader',loc='left',pad=7)
for key,col,marker,dash,lab in [(0,teal,'o','-','Strict lead'),(1,red,'s','--','Lead > 0.005')]:
 vals=[z['refined'][1][key] for z in a]
 bx.plot(range(len(a)),vals,marker=marker,color=col,ls=dash,lw=1.5,markersize=3.1,label=lab)
 for j in (0,8):bx.text(j,vals[j]+(18 if key==0 else -36),str(vals[j]),color=col,ha='center',fontsize=7.6,fontweight='bold')
bx.set_axisbelow(True);bx.grid(axis='y',c='#d7e2e6',lw=.45)
bx.set(xticks=[0,1,3,5,7,8],xticklabels=['0','8','32','128','512','1,024'],xlim=(-.5,8.67),ylim=(0,490),yticks=[0,100,200,300,400,456],xlabel='Complete permutations')
bx.tick_params(axis='x',labelsize=7)
bx.text(2,303,'Strict lead',c=teal,size=7.6);bx.text(3,95,'Lead > 0.005',c=red,size=7.6)
fig.savefig(P/'decision.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.78,2.14),gridspec_kw={'width_ratios':[1.06,1]})
fig.subplots_adjust(left=.088,right=.986,top=.83,bottom=.235,wspace=.4)
ax.set_title('(a)  Neural leader by feature count',loc='left',pad=7)
def read(rel):
 if D.name=='ranking':return json.loads((D.parents[1]/rel).read_text())
 import zipfile
 with zipfile.ZipFile(D.parent/'Paper1_ICML2027_R11_Replay.zip') as z:return json.loads(z.read(rel))
def changes(group,bank):
 rows=[r for r in read('analysis/split_anchor/summary.json')['rows'] if (r["fold"],r["m"],r["draw"],r["group"],r["bank"])==(1,454,"paired",group,bank)]
 assert len(rows)==8
 return sum(r['changed'] for r in rows)
panels=[r for r in json.loads((D/'gridreport.json').read_text()) if r['fold']==1 and not r['calibrated']]
assert len(panels)==8
for j,q in enumerate(panels):
 for left,right,k in q['updated']['runs']:
  ax.barh(7-j,right-left+1,left=left-.5,color=[blue,teal,'#895482','#d4dfe5'][k],height=.83)
  if right-left>=45:ax.text((right+left)/2,7-j,['G','S','F',''][k],ha='center',va='center',color='white',size=7.3,fontweight='bold')
ax.set(yticks=np.arange(8)[::-1],yticklabels=[format(z['width'],',') for z in panels],ylim=(-.6,7.6),xlim=(453.5,909.5),xticks=[454,550,650,750,850,909],xlabel='Controls per group')
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y',length=0,labelsize=7.0)
ax.tick_params(axis='x',labelsize=7.0)
bx.set_title('(b)  Paired draws at 454 controls',loc='left',pad=7)
for i,label in enumerate(['Random','By lane']):
 for j,(a1,c) in enumerate([(changes(['uniform','lane'][i],key),c) for key,c in [('raw',blue),('calibrated',teal)]]):
  v=a1/80;u=2-i*2-.62*j
  bx.barh(u,v,color=c,height=.49)
  bx.text(max(v,1)+1.8,u,str(round(v,1))+'%' if v else '0%',va='center',fontsize=7.5)
  if j:bx.plot([0],[u],marker='|',markersize=8,c=teal,clip_on=False)
bx.set(xlim=(0,123),ylim=(-1.1,3.04),yticks=[1.69,-.31],yticklabels=['Random','By lane'],xticks=[0,25,50,75,100],xlabel='Reference winner displaced (%)')
bx.text(0,2.65,'Original',color=blue,fontsize=7.6,fontweight='bold');bx.text(48,2.65,'Calibrated',color=teal,fontsize=7.6,fontweight='bold')
fig.savefig(P/'limits.pdf',metadata={'CreationDate':None,'ModDate':None})

plt.close(fig)
from matplotlib.patches import Patch
A=D.parent/('transfer' if D.name=='ranking' else 'ICML_R20')
data=json.loads((A/'joint_report.json').read_bytes())['rows']
assert len(data)==100
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.78,2.06),gridspec_kw={'width_ratios':[1,.94]})
fig.subplots_adjust(left=.081,right=.981,top=.833,bottom=.237,wspace=.36)
ax.set_title('(a)  Expected leaders certified',loc='left',pad=7)
orange='#b5481a'
for j,line in enumerate(['HepG2','Jurkat','K562','RPE1']):
 rows=[r['four'] for r in data if r['tag'].split('_')[0]==line.lower()]
 counts=[sum(x[k] is not None for x in rows) for k in ['base','first','winner']]+[len(rows)]
 for k,(l,u,c) in enumerate(zip([0]+counts[:-1],counts,[blue,teal,orange,'#dde4e9'])):
  ax.barh(-j,u-l,left=l,height=.61,color=c)
  if u>l:ax.text((u+l)/2,-j,str(u-l),va='center',ha='center',fontsize=7.4,color='white' if k!=3 else blue,fontweight='bold')
ax.set(yticks=-np.arange(4),yticklabels=['HepG2','Jurkat','K562','RPE1'],xlim=(0,25),ylim=(-3.51,.5),xticks=[])
ax.spines['left'].set_visible(False);ax.spines['bottom'].set_visible(False);ax.tick_params(axis='y',length=0,pad=3)
ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip([blue,teal,orange,'#dde4e9'],['Moments','By 1,024','Later','Open'])],loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,-.34),handlelength=.84,handletextpad=.34,columnspacing=.85,fontsize=7.3)
bx.set_title('(b)  Reference winner displaced',loc='left',pad=7)
bx.plot([0,100],[0,100],ls='--',lw=.8,c='#708493')
for q,c,shape in [(0,'#8799a5','o'),(1,blue,'o'),(-1,orange,'^')]:
 v=[x['four'] for x in data if x['four']['paired_reduces']==q]
 bx.scatter([x['independent']['n']/10.24 for x in v],[x['paired']['n']/10.24 for x in v],s=15 if q!=-1 else 26,c=c,marker=shape,alpha=.95,edgecolors='white',linewidths=.38,zorder=3)
bx.set(ylim=(-5,106),xlim=(-4,104),xlabel='Independent draws (%)',ylabel='Paired draws (%)',xticks=[0,25,50,75,100],yticks=[0,25,50,75,100])
bx.annotate('Jurkat 0, m=750',xy=(539/10.24,750/10.24),xytext=(1,59),fontsize=7.3,color=orange,arrowprops=dict(arrowstyle='-',color=orange,shrinkB=3,lw=.8))
bx.annotate('K562 fold 3',xy=(61,100),xytext=(11,90),fontsize=7.3,color=orange,arrowprops=dict(arrowstyle='-',color=orange,shrinkB=3,lw=.8))
fig.savefig(P/'transfer.pdf',metadata={'CreationDate':None,'ModDate':None})
