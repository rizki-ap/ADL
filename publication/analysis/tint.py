import numpy as np,json,os,time
from multiprocessing import Pool
import da_gen_physic as phys
from da_gen_env import EnvSpec,environment,band_power
from da_det_narrowband import NarrowbandDetector,NBConfig
FS=16000
def bg(n,seed):
    a,_=environment(np.zeros((1,n)),FS,EnvSpec(layers=("pink","wind"),weights=(0.8,0.2),level_db=50.0,floor_mic="none",infra_db=-15.0,seed=seed)); return a[0]
CF={"T=1 s":dict(T=1.0,k_max=8),"T=2 s":dict(T=2.0,k_max=8),"T=5 s":dict(T=5.0,k_max=8),"T=10 s":dict(T=10.0,k_max=8),"T=5 s, 4 harmonics":dict(T=5.0,k_max=4)}
SN=list(range(-26,7,2))
def drone(j):
    d,s=j; fn=f"sims/hov_{d}_{s}.npy"
    if not os.path.exists(fn):
        r=phys.simulate(phys.PRESETS[d],phys.hover(150.0,0.0,60.0),np.array([[0,0,1.2]]),24.0,phys.Air(15.0,70.0),phys.Options(seed=s),progress=lambda *a:None); np.save(fn,r.p[0])
    return fn
def noise(j):
    k,s=j; x=bg(60*FS,s); d=NarrowbandDetector(NBConfig(**CF[k])); return k,d.scores(x)[1].tolist()
def sig(j):
    k,d,s,snr=j; p=np.load(f"sims/hov_{d}_{s}.npy"); n=len(p); b=bg(n,1000+s*37+SN.index(snr)); g=np.sqrt(band_power(b,FS)*10**(snr/10)/band_power(p,FS))
    return k,d,snr,NarrowbandDetector(NBConfig(**CF[k])).scores(b+g*p)[1].tolist()
if __name__=="__main__":
    t=time.time(); DN=["mini","mavic","fpv","h520e","m300"]
    with Pool(2) as P:
        P.map(drone,[(d,s) for d in DN for s in (1,2)],chunksize=1); print("sims",time.time()-t,flush=True)
        N={k:[] for k in CF}
        for k,v in P.imap_unordered(noise,[(k,s) for k in CF for s in range(5000,5040)]): N[k]+=v
        print("noise",time.time()-t,{k:len(v) for k,v in N.items()},flush=True)
        S={}
        for k,d,q,v in P.imap_unordered(sig,[(k,d,s,q) for k in CF for d in DN for s in (1,2) for q in SN]): S.setdefault((k,d,q),[]).extend(v)
    from scipy.optimize import minimize
    out={}
    for k in CF:
        th=float(np.quantile(N[k],0.99)); pd={q:float(np.mean([np.mean(np.array(S[k,d,q])>th) for d in DN])) for q in SN}
        s=np.array(SN,float); 
        def s50(y):
            y=np.maximum.accumulate(y); i=int(np.argmax(y>=.5)); 
            return float(np.interp(.5,[y[i-1],y[i]],[s[i-1],s[i]])) if y.max()>=.5 and i>0 else None
        out[k]=dict(threshold=th,pd=pd,snr50=s50(np.array([pd[q] for q in SN])),per={d:s50(np.array([np.mean(np.array(S[k,d,q])>th) for q in SN])) for d in DN})
        print(k,round(th,2),out[k]['snr50'],out[k]['per'],flush=True)
    json.dump(out,open('tint.json','w'),indent=1); print(time.time()-t)
