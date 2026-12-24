import numpy as np,json,time,warnings,sys
warnings.filterwarnings("ignore")
from multiprocessing import Pool
from da_gen_env import EnvSpec,environment,band_power
from da_det_narrowband import NarrowbandDetector,NBConfig
FS=16000; SN=list(range(-26,7,2)); DN=["mini","mavic","fpv","h520e","m300"]
def bg(n,seed):
    a,_=environment(np.zeros((1,n)),FS,EnvSpec(layers=("pink","wind"),weights=(0.8,0.2),level_db=50.0,floor_mic="none",infra_db=-15.0,seed=seed)); return a[0]
DET={8:NarrowbandDetector(NBConfig(k_max=8)),4:NarrowbandDetector(NBConfig(k_max=4))}
CF=[(8,1.0),(8,2.0),(8,5.0),(8,10.0),(4,5.0)]
def allscores(x):
    """same steps as NarrowbandDetector.scores, frame statistic shared between integration times"""
    o={}
    for K in (8,4):
        d=DET[K]; c=d.cfg; Z,tf=d.frame_scores(x); a=c.avg; nb=len(tf)//a
        Z=np.minimum(Z[:nb*a].reshape(nb,a,-1).sum(axis=1)/np.sqrt(a),c.z_cap)
        for k,T in CF:
            if k!=K: continue
            nT=max(2,int(round(T*FS/(c.hop*a)))); o[f"{k}|{T:g}"]=[d.track(Z[e-nT:e])[0] for e in range(nT,nb+1)]
    return o
def noise(s): return allscores(bg(60*FS,s))
def sig(j):
    d,s,q=j; p=np.load(f"sims/hov_{d}_{s}.npy"); b=bg(len(p),1000+s*37+SN.index(q)); g=np.sqrt(band_power(b,FS)*10**(q/10)/band_power(p,FS)); return d,q,allscores(b+g*p)
if __name__=="__main__":
    t=time.time(); N={}; S={}
    with Pool(2) as P:
        for r in P.imap_unordered(noise,range(5000,5040)):
            for k,v in r.items(): N.setdefault(k,[]).extend(v)
        print("noise",round(time.time()-t),{k:len(v) for k,v in N.items()},flush=True)
        for d,q,r in P.imap_unordered(sig,[(d,s,q) for d in DN for s in (1,2) for q in SN]):
            for k,v in r.items(): S.setdefault((k,d,q),[]).extend(v)
    out={}; s=np.array(SN,float)
    def s50(y):
        y=np.maximum.accumulate(np.array(y)); i=int(np.argmax(y>=.5)); return float(np.interp(.5,[y[i-1],y[i]],[s[i-1],s[i]])) if y.max()>=.5 and i>0 else None
    for k in N:
        th=float(np.quantile(N[k],0.99)); per={d:[float(np.mean(np.array(S[k,d,q])>th)) for q in SN] for d in DN}; pd=np.mean([per[d] for d in DN],0)
        out[k]=dict(threshold=th,snr=SN,pd=pd.tolist(),per=per,snr50=s50(pd),snr50_per={d:s50(per[d]) for d in DN},n_noise=len(N[k])); print(k,"th",round(th,2),"SNR50",out[k]['snr50'],{a:None if b is None else round(b,1) for a,b in out[k]['snr50_per'].items()},flush=True)
    json.dump(out,open('tint.json','w'),indent=1); print(round(time.time()-t))
