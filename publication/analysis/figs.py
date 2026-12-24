import json,numpy as np,pickle,collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O='/mnt/user-data/outputs/publication/fig/'; G='/mnt/user-data/uploads/python/gen_fig/'
B,OR,AQ,GR,TX,T2='#257de0','#f47230','#00b894','#b8b8b8','#191919','#666666'
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.edgecolor':'#9a9a9a','axes.linewidth':.7,'xtick.color':T2,'ytick.color':T2,'axes.labelcolor':TX,'text.color':TX,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,'axes.axisbelow':True,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight'})
# ---------- P1 fig1: pipeline
fig,ax=plt.subplots(figsize=(7.2,2.7)); ax.set_xlim(0,100); ax.set_ylim(0,40); ax.axis('off')
def box(x,y,w,h,t,s='',c='#eef4fc',e=B):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=c,ec=e,lw=.9)); ax.text(x+w/2,y+h/2+(1.9 if s else 0),t,ha='center',va='center',fontsize=8.5,weight='bold'); 
    if s: ax.text(x+w/2,y+h/2-2.4,s,ha='center',va='center',fontsize=7,color=T2,linespacing=1.15)
def arr(x1,y1,x2,y2): ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#777',lw=1,shrinkA=0,shrinkB=0))
box(0,16,11,9,'Audio','1 channel')
box(15,24,18,11,'Harmonic score','0.26 s frames,\nwhitened, 90–700 Hz'); box(37,24,18,11,'Site map','first 60 s learned\nper candidate'); box(59,24,17,11,'5 s tracking','dynamic\nprogramming')
box(59,8,17,12,'Stage 2','track features,\nboosted trees')
box(15,2,40,9,'Random forest (baseline)','1 s windows, 116 features','#fdf1ea',OR)
box(81,14,19,12,'Decision','hit every 0.5 s;\nalarm on 6 of 8','#e8f8f4',AQ)
arr(11,22,15,28);arr(33,29.5,37,29.5);arr(55,29.5,59,29.5);arr(67.5,24,67.5,20);arr(76,14.5,81,18);arr(76,28,81,23);arr(11,18.5,15,8);ax.plot([55,90.5],[5,5],color='#777',lw=1); arr(90.5,5,90.5,14)
fig.savefig(O+'p1_fig1_pipeline.png'); plt.close()
# ---------- P1 fig2: detection vs SNR
c=json.load(open(G+'combined_range.json'))['rows']; sn={};pr={}
for fn in('det_range_300.json','det_range.json'):
    for r in json.load(open(G+fn))['rows']: k=(r['drone'],int(r['distance_m']),int(r['height_m']),int(r['background_dba'])); sn[k]=r['snr_band_db']; pr[k]=r['pd']
A=collections.defaultdict(list)
for r in c:
    if r['drone']: A[(r['drone'],r['distance_m'],r['height_m'],r['background_dba'])].append(r['hit'])
S=np.array([sn[k] for k in A]);P=np.array([pr[k] for k in A]);C=np.array([np.mean(v) for v in A.values()])
t=json.load(open('tint.json'))['8|5']
fig,ax=plt.subplots(figsize=(4.6,3.1)); x=np.linspace(-26,10,200); lg=lambda a,b:1/(1+np.exp(-(x-a)/b))
ax.plot(t['snr'],t['pd'],'-',color=AQ,lw=2)
ax.plot(x,lg(-8.205,3.107),color=B,lw=2); ax.plot(x,lg(.080,2.896),color=OR,lw=2)
for lo in range(-26,10,4):
    m=(S>=lo)&(S<lo+4)
    if m.sum()>=5: ax.plot(lo+2,C[m].mean(),'o',color=B,ms=6,mec='w',mew=1); ax.plot(lo+2,P[m].mean(),'s',color=OR,ms=6,mec='w',mew=1)
ax.axhline(.5,color='#aaa',lw=.8,ls=':')
ax.text(-20.6,.66,'Tracker alone',ha='center',fontsize=8.5); ax.text(-5.2,.60,'Full\nsystem',fontsize=8.5,ha='left',va='center') ; ax.text(3.6,.52,'Random\nforest',fontsize=8.5,va='center')
for col,yy,xx in((AQ,.66,-25.2),(B,.60,-6.1),(OR,.52,2.5)): ax.plot([xx-.5,xx+.5],[yy,yy],color=col,lw=3,solid_capstyle='butt')
ax.set_xlabel('Band SNR, 50–4000 Hz (dB)'); ax.set_ylabel('Share of decisions detected'); ax.set_ylim(-.02,1.03); ax.set_xlim(-26,10)
fig.savefig(O+'p1_fig2_snr.png'); plt.close()
# ---------- P1 fig3: integration time
J=json.load(open('tint.json')); T=[1,2,5,10]; y=[J[f'8|{k}']['snr50'] for k in T]
fig,ax=plt.subplots(figsize=(4.2,2.9))
for i,d in enumerate(['mini','mavic','fpv','h520e','m300']):
    v=[J[f'8|{k}']['snr50_per'][d] for k in T]; ax.plot(T,v,'-',color=GR,lw=1.1); ax.text(10.5,v[-1],{'mini':'Mini','mavic':'Mavic','fpv':'FPV','h520e':'H520E','m300':'Matrice 300'}[d],fontsize=7.5,color=T2,va='center')
ax.plot(T,y,'o-',color=B,lw=2,ms=6,mec='w',mew=1); th=[y[0]-5*np.log10(k) for k in T]; ax.plot(T,th,'--',color=TX,lw=1)
ax.set_xscale('log'); ax.set_xticks(T); ax.set_xticklabels(T); ax.minorticks_off(); ax.set_xlim(.9,17); ax.set_xlabel('Integration time (s)'); ax.set_ylabel('SNR for 50 % detection (dB)')
ax.annotate('mean of five',(1,y[0]),(1.0,-11.0),fontsize=8,color=TX); ax.annotate('incoherent sum\n(−5 log$_{10}$ T)',(5,th[2]),(1.55,-20.2),fontsize=8,arrowprops=dict(arrowstyle='-',color='#888',lw=.7)); ax.set_ylim(-22.5,-4.5)
fig.savefig(O+'p1_fig3_integration.png'); plt.close()
# ---------- P1 fig4: real drones by range
d=json.load(open(G+'ddl_detect.json')); R=d['rows']; cb=json.load(open(G+'combined.json'))['ddl']; bins=[(0,30),(30,60),(60,100),(100,130),(130,160),(160,210),(210,260)]
fig,axs=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
for ax,dr,ti in zip(axs,('PRO4','MINI'),('Phantom 4 Pro, rural','Mini 2, suburban')):
    bb=[b for b in bins if f'{dr}|{b[0]}-{b[1]}' in cb]; X=np.arange(len(bb))
    rf=[np.mean([r['score']>d['rf_threshold'] for r in R if r['det']=='rf' and r['drone']==dr and lo<=r['range_m']<hi]) for lo,hi in bb]
    al=[cb[f'{dr}|{lo}-{hi}']['alarm'] for lo,hi in bb]
    ax.bar(X-.2,rf,.36,color=OR); ax.bar(X+.2,al,.36,color=B)
    for i,(p,q) in enumerate(zip(rf,al)): ax.text(i-.2,p+.015,f'{p*100:.0f}',ha='center',fontsize=7,color=T2); ax.text(i+.2,q+.015,f'{q*100:.0f}',ha='center',fontsize=7,color=TX)
    if dr=='PRO4':
        n=[(i,np.mean([abs(np.log(r['f0']/176))<.06 for r in R if r['det']=='nb' and r['drone']==dr and lo<=r['range_m']<hi])) for i,(lo,hi) in enumerate(bb) if lo>=130]
        for i,v in n: ax.plot(i+.2,v,'D',color=AQ,ms=7,mec='w',mew=1)
    ns=[len({r['session'] for r in R if r['det']=='nb' and r['drone']==dr and lo<=r['range_m']<hi and sum(1 for q in R if q['det']=='nb' and q['session']==r['session'] and lo<=q['range_m']<hi)>=20}) for lo,hi in bb]
    ax.set_xticks(X); ax.set_xticklabels([f'{lo}–{hi}\n{k} flight{"s" if k!=1 else ""}' for (lo,hi),k in zip(bb,ns)],fontsize=7); ax.set_title(ti,fontsize=9.5,loc='left'); ax.grid(axis='x',visible=False); ax.set_xlabel('Horizontal range (m)')
axs[0].set_ylabel('Share of decisions'); axs[0].set_ylim(0,1.12); axs[0].set_yticks([0,.25,.5,.75,1])
h=[plt.Rectangle((0,0),1,1,color=OR),plt.Rectangle((0,0),1,1,color=B),plt.Line2D([],[],marker='D',ls='',color=AQ,ms=7,mec='w')]
axs[1].legend(h,['Random forest detects (0.58)','Full system in alarm','Track on the blade-pass tone'],fontsize=7.5,loc='upper right')
fig.tight_layout(w_pad=1.5); fig.savefig(O+'p1_fig4_real.png'); plt.close()
# ---------- P2
from ev import D,DR
E=json.load(open('ens.json')); EN=pickle.load(open('en.pkl','rb'))['EN']; NM={'m300':'Matrice 300','mini':'Mini 3 Pro','fpv':'FPV','h520e':'H520E'}
fig,axs=plt.subplots(1,4,figsize=(7.4,2.6),sharey=True)
for ax,n in zip(axs,DR):
    a=E['fit_all']['inplane'][n][1]
    for av,col,mk in((0.0,GR,'o'),(a,B,'o')):
        if av==0.0 and col==B: pass
        g=EN[n,round(av,2)]; by=collections.defaultdict(list)
        for r in D[n]['rows']:
            if r['tau_s'] in g: q=g[r['tau_s']]; by[r['tau_s']].append((q[1],r['band_real_db']-10*np.log10(q[2]+10**(r['band_bg_db']/10))))
        if col==B or a>0:
            for v in by.values(): ax.plot([u[0] for u in v],[u[1] for u in v],'o',color=col,ms=2.6,alpha=.45,mew=0)
            eb=[(3,6),(6,10),(10,17),(17,30),(30,91)]; al=[u for v in by.values() for u in v]; mm=[(np.exp(np.mean(np.log([u[0] for u in al if lo<=u[0]<hi]))),np.mean([u[1] for u in al if lo<=u[0]<hi])) for lo,hi in eb if any(lo<=u[0]<hi for u in al)]
            ax.plot(*zip(*mm),'-',color=col if col==B else '#8a8a8a',lw=2)
    ax.axhline(0,color=TX,lw=.7); ax.set_xscale('log'); ax.set_xticks([4,10,30,90]); ax.set_xticklabels([4,10,30,90]); ax.minorticks_off(); ax.set_title(f'{NM[n]}\nin-plane share {a:g}',fontsize=8.5,loc='left'); ax.set_xlabel('Elevation (°)')
axs[0].set_ylabel('Real − generated (dB)'); axs[0].set_ylim(-8,10)
axs[3].plot([],[],color='#8a8a8a',lw=2,label='axial only'); axs[3].plot([],[],color=B,lw=2,label='with in-plane'); axs[3].legend(fontsize=7,loc='upper right',handlelength=1.4)
fig.tight_layout(w_pad=.6); fig.savefig(O+'p2_fig1_elevation.png'); plt.close()
fig,axs=plt.subplots(1,2,figsize=(6.4,2.6)); M=[('none','Hover fit only'),('inplane','+ in-plane share'),('gain','+ level offset'),('both','+ both')]; rep=(2.37,.99)
for ax,k,i,ti in zip(axs,('3-25','25-90'),(0,1),('Elevation 3–25°','Elevation 25–90°')):
    v=[E[m][k][1] for m,_ in M]; y=np.arange(4)[::-1]; ax.barh(y,v,.6,color=[GR,B,OR,AQ]); ax.axvline(rep[i],color=TX,lw=1.1,ls='--')
    for a,b in zip(y,v): ax.text(b-.06,a,f'{b:.1f}',va='center',ha='right',fontsize=8.5,weight='bold')
    ax.set_yticks(y); ax.set_yticklabels([q for _,q in M] if i==0 else []); ax.set_title(ti,fontsize=9.5,loc='left'); ax.set_xlim(0,3.4 if i==0 else 2.5); ax.grid(axis='y',visible=False); ax.set_xlabel('rms error on held-out flights (dB)'); ax.text(rep[i]+.03,3.47,'spread of repeat flights',fontsize=7,color=T2,va='bottom')
    ax.set_ylim(-.5,3.95)
fig.tight_layout(); fig.savefig(O+'p2_fig2_heldout.png'); plt.close()
AB=json.load(open('ablation.json'))['ablation']; V=[('full','Full model'),('no_thickness','No thickness noise'),('no_absorption','No air absorption'),('ip0','No in-plane share'),('no_rpm','No rotor-speed spread'),('no_loadmod','No slow load drift'),('no_turbulence','No turbulence'),('no_hf','No high-order shaping'),('no_ground','No ground reflection'),('steady_only','Steady loading only')]
fig,ax=plt.subplots(figsize=(5.6,3.5)); y=np.arange(len(V))[::-1]; lo=[AB[v][0]['rms'] for v,_ in V]; hi=[AB[v][1]['rms'] for v,_ in V]
ax.barh(y+.19,lo,.34,color=B,label='3–25°'); ax.barh(y-.19,hi,.34,color=OR,label='25–90°')
for a,b,c_ in zip(y,lo,hi): ax.text(b+.08,a+.19,f'{b:.1f}',va='center',fontsize=7.5); ax.text(c_+.08,a-.19,f'{c_:.1f}',va='center',fontsize=7.5)
ax.set_yticks(y); ax.set_yticklabels([q for _,q in V]); ax.set_xlabel('rms error, real − generated (dB)'); ax.grid(axis='y',visible=False); ax.legend(title='Elevation',fontsize=8,title_fontsize=8,loc='upper right'); ax.set_xlim(0,11)
fig.savefig(O+'p2_fig3_ablation.png'); plt.close()
fig,ax=plt.subplots(figsize=(4.6,2.3)); 
for i,n in enumerate(DR[::-1]):
    v=E['fit_by_seed'][n]; cn=collections.Counter(v)
    for a,k in cn.items():
        for j in range(k): ax.plot(a,i+(j-(k-1)/2)*.17,'o',color=GR if False else B,ms=5.5,alpha=.75,mec='w',mew=.8)
    ax.plot([E['fit_all']['inplane'][n][1]]*2,[i-.38,i+.38],color=TX,lw=2)
ax.set_yticks(range(4)); ax.set_yticklabels([NM[n] for n in DR[::-1]]); ax.set_xlabel('Fitted in-plane share'); ax.set_xlim(-.07,1.3); ax.grid(axis='y',visible=False); ax.set_ylim(-.6,3.6)
fig.savefig(O+'p2_fig4_seeds.png'); plt.close()
