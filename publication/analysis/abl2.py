import abl
from multiprocessing import Pool
for s in (5,6,7,8,9):
    abl.V[f"ip0_s{s}"]=dict(inplane=0.0,seed=s); abl.V[f"ip1_s{s}"]=dict(inplane=1.0,seed=s)
if __name__=="__main__":
    J=[(n,m,f"ip{i}_s{s}") for s in (5,6,7,8,9) for i in (0,1) for n,m in abl.DR]
    with Pool(2) as p: p.map(abl.run,J,chunksize=1)
