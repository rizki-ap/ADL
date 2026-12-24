from ev import *
import pickle
G={}
VS=["full","ip0","no_ground","no_absorption","no_turbulence","no_periodic","steady_only","no_hf","no_rpm","no_loadmod","no_thickness"]
for n in DR:
    for v in VS: G[n,v]=gen(*load(n,v))
print("check vs stored v1.6 file:")
for n in DR:
    d=[ (10*np.log10(G[n,'full'][r['tau_s']][2]) - r['band_drone_gen_db']) for r in D[n]['rows'] if r['tau_s'] in G[n,'full']]
    vs=[np.mean((np.array(r['harm_gen_db'][:6])>np.array(r['harm_floor_db'][:6])+6)==(G[n,'full'][r['tau_s']][3]>np.array(r['harm_floor_db'][:6])+6)) for r in D[n]['rows'] if r['tau_s'] in G[n,'full']]
    print(n,'max |diff| dB',round(max(map(abs,d)),3),'visible agreement',round(np.mean(vs),3), 'windows',len(d))
print("\nABLATION pooled 4 drones: mean / rms / visible real,gen")
AB={}
for v in VS:
    R=[r for n in DR for r in score(n,G[n,v])]
    a,b=summ(R,3,25),summ(R,25,91); AB[v]=(a,b)
    print(f"{v:14s} 3-25: {a['mean']:+5.1f}/{a['rms']:4.1f} vis {a['vr']:.2f}/{a['vg']:.2f} n{a['n']}  25-90: {b['mean']:+5.1f}/{b['rms']:4.1f} vis {b['vr']:.2f}/{b['vg']:.2f} n{b['n']}")
# per drone
print("\nper drone 3-25 mean/rms")
PD={}
for v in VS:
    PD[v]={n:summ(score(n,G[n,v]),3,25) for n in DR}
    print(f"{v:14s}",{n:(round(s['mean'],1),round(s['rms'],1)) for n,s in PD[v].items()})
# only windows where the real drone stands out of the background
print("\nwindows with real >= 3 dB over background")
for v in ("full","ip0"):
    R=[r for n in DR for r in score(n,G[n,v]) if r['real']>=r['bg']+3]
    print(v,{k:(round(s['mean'],2),round(s['rms'],2),s['n']) for k,s in (("3-25",summ(R,3,25)),("25-90",summ(R,25,91)))})
# repeatability of the real flights: rms spread between events at same offset
print("\nrepeatability of real band level (event-to-event sd at the same offset)")
REP={}
for n in DR:
    by=collections.defaultdict(list)
    for r in score(n,G[n,'full']): by[r['tau']].append((r['el'],r['real']))
    for lab,lo,hi in(("3-25",3,25),("25-90",25,91)):
        q=[np.var([x[1] for x in w],ddof=1) for w in by.values() if len(w)>1 and lo<=w[0][0]<hi]
        REP[n,lab]=np.sqrt(np.mean(q)); 
    print(n,{l:round(REP[n,l],1) for l in("3-25","25-90")}, 'files',len({r['file'] for r in D[n]['rows']}))
print({l:round(float(np.sqrt(np.mean([REP[n,l]**2 for n in DR]))),2) for l in("3-25","25-90")})
json.dump({"ablation":{v:[{k:float(x) for k,x in s.items()} for s in AB[v]] for v in VS},"per_drone":{v:{n:{k:float(x) for k,x in s.items()} for n,s in PD[v].items()} for v in VS},"repeat":{f"{a}|{b}":float(x) for (a,b),x in REP.items()}},open('ablation.json','w'),indent=1)
