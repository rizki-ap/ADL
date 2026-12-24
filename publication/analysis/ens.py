from ev import *
A=np.round(np.arange(0,1.61,0.1),2); GN=np.round(np.arange(-4,8.01,0.5),2); SD=["","_s3","_s4","_s5","_s6","_s7","_s8","_s9"]
S={}
for n in DR:
    for sd in SD:
        p0,t,rr,b=load(n,"ip0"+sd); p1,*_=load(n,"ip1"+sd)
        for a in A: S[n,sd,a]=gen(p0+a*(p1-p0),t,rr,b,tones=False)
EN={}
for n in DR:
    for a in A:
        o={}
        for tau in OFFSETS:
            q=[S[n,sd,a][tau] for sd in SD if tau in S[n,sd,a]]
            if len(q)>=4: o[float(tau)]=(np.mean([x[0] for x in q]),np.mean([x[1] for x in q]),np.mean([x[2] for x in q]))
        EN[n,a]=o
print("realisation scatter (sd over 8 seeds of the generated band level, dB), a=0")
for n in DR:
    for lab,lo,hi in(("3-25",3,25),("25-90",25,91)):
        v=[np.var([10*np.log10(S[n,sd,0.0][tau][2]) for sd in SD if tau in S[n,sd,0.0]],ddof=1) for tau in OFFSETS if tau in EN[n,0.0] and lo<=EN[n,0.0][tau][1]<hi]
        print(n,lab,round(float(np.sqrt(np.mean(v))),2),end='; ')
print()
def err(G,n,g,files,lo,hi):
    out=[]
    for r in D[n]['rows']:
        if r['file'] in files and r['tau_s'] in G:
            q=G[r['tau_s']]
            if lo<=q[1]<hi: out.append(r['band_real_db']-10*np.log10(q[2]*10**(g/10)+10**(r['band_bg_db']/10)))
    return np.array(out)
def fit(src,n,files,model):
    best=(9e9,0,0)
    for a in (A if model in("inplane","both") else [0.0]):
        for g in (GN if model in("gain","both") else [0.0]):
            c=np.sqrt(np.mean(err(src(n,a),n,g,files,3,91)**2))
            if c<best[0]-1e-9: best=(c,float(a),float(g))
    return best
ens=lambda n,a:EN[n,a]
FL={n:sorted({r['file'] for r in D[n]['rows']}) for n in DR}
OUT={}; fe={}
for m in("none","inplane","gain","both"):
    E={}; P={}
    for n in DR:
        P[n]=[]
        for f in FL[n]:
            _,a,g=fit(ens,n,[x for x in FL[n] if x!=f],m); P[n].append((a,g))
            E[n,f]=(err(EN[n,a],n,g,[f],3,25),err(EN[n,a],n,g,[f],25,91))
    fe[m]=E
    st=lambda i,ns=DR:(np.concatenate([E[n,f][i] for n in ns for f in FL[n]]))
    rr=lambda x:(round(float(x.mean()),2),round(float(np.sqrt((x**2).mean())),2),len(x))
    OUT[m]={"3-25":rr(st(0)),"25-90":rr(st(1)),"per_drone":{n:(rr(st(0,[n])),rr(st(1,[n]))) for n in DR},"params":P}
    print(m,"held-out 3-25",OUT[m]["3-25"],"25-90",OUT[m]["25-90"]); print("    ",{n:v for n,v in OUT[m]["per_drone"].items()}); print("    ",{n:sorted(set(v)) for n,v in P.items()})
rng=np.random.default_rng(1)
def boot(m1,m2,i,B=5000):
    d=[]
    for _ in range(B):
        x=[];y=[]
        for n in DR:
            for f in rng.choice(FL[n],len(FL[n])): x.append(fe[m1][n,f][i]); y.append(fe[m2][n,f][i])
        x=np.concatenate(x);y=np.concatenate(y); d.append(np.sqrt((x**2).mean())-np.sqrt((y**2).mean()))
    return [round(float(v),2) for v in np.percentile(d,[2.5,50,97.5])]
print("bootstrap over flights, rms difference (first - second):")
for a,b in(("none","inplane"),("none","gain"),("gain","inplane")): print(a,b,"3-25",boot(a,b,0),"25-90",boot(a,b,1)); OUT[f"{a}-{b}"]={"3-25":boot(a,b,0),"25-90":boot(a,b,1)}
OUT["fit_all"]={m:{n:fit(ens,n,FL[n],m) for n in DR} for m in("inplane","gain","both")}; print("all flights:",OUT["fit_all"])
OUT["fit_by_seed"]={n:[fit(lambda k,a,sd=sd:S[k,sd,a],n,FL[n],"inplane")[1] for sd in SD] for n in DR}; print("in-plane fitted per seed:",OUT["fit_by_seed"])
print("RMSE curve vs a (all flights, ens):",{n:[round(float(np.sqrt(np.mean(err(EN[n,a],n,0,FL[n],3,91)**2))),2) for a in A[::2]] for n in DR})
OUT["curve"]={n:[float(np.sqrt(np.mean(err(EN[n,a],n,0,FL[n],3,91)**2))) for a in A] for n in DR}
E={"none":[],"inplane":[],"gain":[]}
for n in DR:
    for m in E:
        a=float(A[np.argmin(abs(A-np.mean([OUT["fit_all"]["inplane"][k][1] for k in DR if k!=n])))]) if m=="inplane" else 0.0
        g=float(np.mean([OUT["fit_all"]["gain"][k][2] for k in DR if k!=n])) if m=="gain" else 0.0
        E[m]+=list(err(EN[n,a],n,g,FL[n],3,25))
OUT["lodo"]={m:rr(np.array(v)) for m,v in E.items()}; print("leave-one-drone-out 3-25",OUT["lodo"])
# tones: visible share per band for none / in-plane / gain, averaged over 4 seeds
print("tones visible 3-25 / 25-90: real, none, in-plane, gain")
OUT["tones"]={}
for n in DR:
    for m in("none","inplane","gain"):
        _,a,g=(0,0.,0.) if m=="none" else OUT["fit_all"][m][n]
        acc={"3-25":[[],[]],"25-90":[[],[]]}
        for sd in SD[:4]:
            p0,t,rr_,b=load(n,"ip0"+sd); p1,*_=load(n,"ip1"+sd); G=gen(p0+a*(p1-p0),t,rr_,b)
            for r in D[n]['rows']:
                q=G.get(r['tau_s']); 
                if q is None: continue
                k="3-25" if q[1]<25 else "25-90"; fl=np.array(r['harm_floor_db'][:6])
                acc[k][0]+=list(np.array(r['harm_real_db'][:6])>fl+6); acc[k][1]+=list(q[3]+g>fl+6)
        OUT["tones"][f"{n}|{m}"]={k:(float(np.mean(v[0])),float(np.mean(v[1]))) for k,v in acc.items()}
    print(n,{m:{k:tuple(round(x,2) for x in v) for k,v in OUT["tones"][f"{n}|{m}"].items()} for m in("none","inplane","gain")})
json.dump(OUT,open('ens.json','w'),indent=1,default=float)
import pickle; pickle.dump({"EN":{k:v for k,v in EN.items()}},open('en.pkl','wb'))
