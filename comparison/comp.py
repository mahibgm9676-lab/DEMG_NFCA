import sys, numpy as np
import importlib.util
import os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'drift_lib.py')).read()
# take only the pure helpers (concepts, _J, _sim, cdi, auc) to avoid the data-loading code
ns={'np':np}
import re
def grab(name):
    m=re.search(r'^def %s\(.*?(?=^\S)'%name, src, re.S|re.M); return m.group(0)
for n in ['concepts','_J','_sim','cdi','auc']:
    exec(grab(n), ns)
concepts,cdi,auc=ns['concepts'],ns['cdi'],ns['auc']

G,M=40,8
def make(rng, z, doubt):
    yes=z.astype(bool)
    T=np.where(yes, rng.beta(6,2,(G,M)), rng.beta(1.5,6,(G,M)))
    F=np.where(yes, rng.beta(1.5,6,(G,M)), rng.beta(6,2,(G,M)))
    I=rng.beta(1.5,6,(G,M))
    I=np.where(doubt, rng.beta(6,2,(G,M)), I)
    return T,I,F
def rule(name,T,I,F):
    if name=='fixed':  return (T>=.5)&(I<=.5)&(F<=.5)
    if name=='fuzzyT': return (T>=.5)
    if name=='demg':   return (T>=T.mean())&(I<=I.mean())&(F<=F.mean())
RULES=['fixed','fuzzyT','demg']
def ham(a,b): return float((a!=b).mean())
def shift(T,I,F): return np.clip(0.7*T+0.0,0,1), I, np.clip(0.7*F+0.0,0,1)   # recalibration: both T and F scaled by 0.7
def shift2(T,I,F): return 0.6*T+0.1, I+0.0, F   # T affine
def run(R=60,seed=1):
    rng=np.random.default_rng(seed)
    res={r:{'nuis_h':[], 'nuis_c':[], 'plc':[], 'pl_chg':[], 'sh_plc':[], 'sh_chg':[], 'nc':[]} for r in RULES}
    for _ in range(R):
        p=rng.uniform(.35,.65,M); z=(rng.random((G,M))<p).astype(int); doubt=rng.random((G,M))<.15
        t1=make(rng,z,doubt)
        # t2 placebo: same latent, fresh noise
        t2=make(rng,z,doubt)
        # planted: flip latent for 30% of objects in 3 attributes
        z2=z.copy(); cols=rng.choice(M,3,replace=False); rows=rng.choice(G,int(.3*G),replace=False)
        z2[np.ix_(rows,cols)]=1-z2[np.ix_(rows,cols)]
        t2c=make(rng,z2,doubt)
        t1s=shift(*t1)  # same observation, recalibrated
        for r in RULES:
            b1=rule(r,*t1); C1=concepts(b1)
            bs=rule(r,*t1s); res[r]['nuis_h'].append(ham(b1,bs)); res[r]['nuis_c'].append(cdi(C1,concepts(bs)))
            b2=rule(r,*t2); b2c=rule(r,*t2c)
            res[r]['plc'].append(cdi(C1,concepts(b2))); res[r]['pl_chg'].append(cdi(C1,concepts(b2c)))
            s2=rule(r,*shift(*t2)); s2c=rule(r,*shift(*t2c))
            res[r]['sh_plc'].append(cdi(C1,concepts(s2))); res[r]['sh_chg'].append(cdi(C1,concepts(s2c)))
            res[r]['nc'].append(len(C1))
    return res
if __name__=='__main__':
    R=int(sys.argv[1]) if len(sys.argv)>1 else 60
    res=run(R)
    for r in RULES:
        d=res[r]; f=lambda k: np.mean(d[k])
        dp=lambda a,b:(np.mean(d[a])-np.mean(d[b]))/(np.std(d[b])+1e-12)
        print(r,'concepts %.1f'%f('nc'),'| shift: ham %.4f cdi %.4f'%(f('nuis_h'),f('nuis_c')),
              '| plain AUC %.2f dprime %.1f'%(auc(d['pl_chg'],d['plc']),dp('pl_chg','plc')),
              '| shifted AUC %.2f dprime %.1f'%(auc(d['sh_chg'],d['sh_plc']),dp('sh_chg','sh_plc')),
              '| placebo cdi %.3f shifted placebo cdi %.3f'%(f('plc'),f('sh_plc')))
