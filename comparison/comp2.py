import numpy as np, sys
import comp
from comp import *
def sh(f): return lambda T,I,F:(f*T,I,f*F)
def run2(fs,R=100,seed=7):
    out={}
    for f in fs:
        comp.shift=sh(f)
        out[f]=comp.run(R,seed)
    return out
fs=[1.0,0.8,0.6,0.5,0.4]
out=run2(fs)
rows=[]
for f in fs:
    for r in RULES:
        d=out[f][r]
        dp=(np.mean(d['sh_chg'])-np.mean(d['sh_plc']))/(np.std(d['sh_plc'])+1e-12)
        rows.append((f,r,np.mean(d['nuis_h']),np.mean(d['nuis_c']),auc(d['sh_chg'],d['sh_plc']),dp,np.mean(d['sh_plc'])))
        print('f=%.1f %-7s ham %.4f cdi_shift %.4f | AUC %.2f d %.1f | placebo-with-shift CDI %.3f'%rows[-1])
import json
json.dump([[float(x) if not isinstance(x,str) else x for x in r] for r in rows],open('comparison_results.json','w'))
