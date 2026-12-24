import sys,os,time,numpy as np
from multiprocessing import Pool
import da_gen_physic as phys
DR=[("m300",None),("mini",None),("fpv",None),("h520e",1.983)]
V={ "full":{}, "ip0":dict(inplane=0.0), "ip1":dict(inplane=1.0),
 "no_ground":dict(ground=None), "no_absorption":dict(absorption=False), "no_turbulence":dict(turbulence=0.0),
 "no_periodic":dict(harm_amp=0.0), "steady_only":dict(harm_amp=0.0,turbulence=0.0),
 "no_hf":dict(harm_hf_roll=0.0,harm_hf_jitter=0.0,harm_hf_mod=0.0), "no_rpm":dict(rpm_jitter=0.0,rpm_spread=0.0),
 "no_loadmod":dict(load_mod=0.0), "no_thickness":dict(thickness=False),
 "ip0_s3":dict(inplane=0.0,seed=3),"ip1_s3":dict(inplane=1.0,seed=3),"ip0_s4":dict(inplane=0.0,seed=4),"ip1_s4":dict(inplane=1.0,seed=4)}
def run(j):
    name,mass,v=j; fn=f"sims/{name}_{v}.npz"
    if os.path.exists(fn): return
    t=time.time(); spec=phys.PRESETS[name]
    if mass: spec=phys.replace(spec,mass=mass)
    o=dict(V[v]); g=o.pop("ground",1.0); seed=o.pop("seed",2)
    r=phys.simulate(spec,phys.flyover(10.0,15.0,20.0),np.array([[0,0,0.01]]),20.0,phys.Air(10.0,80.0),phys.Options(ground=g,seed=seed,**o),progress=lambda *a:None)
    np.savez(fn,p=r.p[0].astype(np.float32),t=r.truth["t"],rr=r.truth["range_m"][0],bpf=np.mean(r.truth["bpf_hz"]))
    print(name,v,round(time.time()-t),flush=True)
if __name__=="__main__":
    os.makedirs("sims",exist_ok=True); os.environ["OMP_NUM_THREADS"]="1"
    J=[(n,m,v) for v in V for n,m in DR]
    with Pool(2) as p: p.map(run,J,chunksize=1)
