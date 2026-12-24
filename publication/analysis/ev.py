import json,numpy as np,sys,os,collections
sys.path.insert(0,'/home/claude/gen')
from scipy.signal import butter,sosfiltfilt,welch
from ana_salf import band_env,blocks,f0_search,psd,OFFSETS,FS
from ana_wsu_h import harmonics
D=json.load(open('/mnt/user-data/uploads/python/gen_fig/salford_track.json'))['results']
DR=['m300','mini','fpv','h520e']
def load(n,v):
    z=np.load(f'sims/{n}_{v}.npz'); return z['p'].astype(float),z['t'],z['rr'],float(z['bpf'])
cache={}
def gen(p,t,rr,bpf,tones=True):
    """per offset: range, elevation, band power (SPL lin), harmonic dB (sim only)"""
    c=np.argmax(band_env(p,FS))/FS; out={}
    for tau,b in zip(OFFSETS,blocks(p,c)):
        if b is None: continue
        rng=float(np.interp(c+tau,t,rr)); el=float(np.degrees(np.arcsin(min(1,9.99/rng))))
        f,S=psd(b); m=(f>=100)&(f<=4000); bp=S[m].sum()*(f[1]-f[0])/4e-10
        h=None
        if tones:
            f0=f0_search(f,S,bpf); h=10*np.log10(harmonics(f,S,f0,8)[0]+1e-30)[:6]
        out[float(tau)]=(rng,el,bp,h)
    return out
def score(name,G,files=None):
    rows=[]
    for r in D[name]['rows']:
        if files is not None and r['file'] not in files: continue
        g=G.get(r['tau_s']); 
        if g is None: continue
        gb=10*np.log10(g[2]+10**(r['band_bg_db']/10))
        d=dict(drone=name,file=r['file'],tau=r['tau_s'],el=g[1],rng=g[0],e=r['band_real_db']-gb,real=r['band_real_db'],bg=r['band_bg_db'],gd=10*np.log10(g[2]))
        if g[3] is not None:
            fl=np.array(r['harm_floor_db'][:6]); d['vr']=np.array(r['harm_real_db'][:6])>fl+6; d['vg']=g[3]>fl+6
        rows.append(d)
    return rows
def summ(rows,lo,hi):
    s=[r for r in rows if lo<=r['el']<hi]
    if not s: return None
    e=np.array([r['e'] for r in s]); o=dict(n=len(s),mean=e.mean(),rms=np.sqrt((e**2).mean()))
    if 'vr' in s[0]: o['vr']=np.mean([r['vr'] for r in s]); o['vg']=np.mean([r['vg'] for r in s])
    return o
