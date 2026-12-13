import numpy as np, itertools
t1={'h1':[(1.0,.2,.3),(.9,.1,.3),(.1,.7,.3)],
'h2':[(.9,.1,.1),(.9,.9,.9),(.1,.2,.9)],
'h3':[(.1,.2,.9),(.1,.6,.2),(.2,.3,.8)],
'h4':[(.6,0,.1),(.1,.1,.9),(.1,.3,.9)],
'h5':[(.9,.1,.2),(.1,.9,.1),(.1,.1,.9)],
'h6':[(0,0,1.0),(.9,.1,.1),(.2,.1,.9)]}
t2={k:list(v) for k,v in t1.items()}
t2['h5'][0]=(.2,.1,.8); t2['h6'][2]=(.8,.1,.2)
def scores(ctx):
    out={}
    for m,c in ctx.items():
        a=np.array(c); T,I,F=a.T
        d=abs(T-F)*(1-I); U=1-d.mean(); S=T-F; D=S.std()
        out[m]=(U,D,d)
    return out
for name,c in (('t1',t1),('t2',t2)):
    print(name,{m:(round(u,4),round(dl,4)) for m,(u,dl,d) in scores(c).items()})
print('h1 d',scores(t1)['h1'][2].round(2), 'S',(np.array(t1['h1'])[:,0]-np.array(t1['h1'])[:,2]).round(2),'meanS',np.mean(np.array(t1['h1'])[:,0]-np.array(t1['h1'])[:,2]).round(4))
def reduced(cs,tu=.6,td=.3):
    return [m for m in t1 if all(scores(c)[m][0]<=tu and scores(c)[m][1]>=td for c in cs)]
print('M\'',reduced([t1,t2]))
for tu in (.25,.45,.6,.62,.7): print(tu,reduced([t1],tu))
def binar(ctx,Mp):
    allv=np.array([x for c in ctx.values() for x in c]); a,b,g=allv.mean(0)
    print(' thresholds',allv.sum(0).round(2),round(a,4),round(b,4),round(g,4))
    return {m:[int(T>=a and I<=b and F<=g) for (T,I,F) in ctx[m]] for m in Mp}
Mp=reduced([t1,t2])
b1=binar(t1,Mp); b2=binar(t2,Mp); print(b1,b2)
def concepts(b,Mp):
    G=[0,1,2]; res=set()
    for r in range(len(Mp)+1):
        for B in itertools.combinations(Mp,r):
            A=frozenset(g for g in G if all(b[m][g] for m in B))
            Bc=frozenset(m for m in Mp if all(b[m][g] for g in A))
            res.add((A,Bc))
    return sorted(res,key=lambda x:(len(x[0]),sorted(x[0])))
C1=concepts(b1,Mp);C2=concepts(b2,Mp)
for c in C1: print('c',sorted(c[0]),sorted(c[1]))
for c in C2: print('e',sorted(c[0]),sorted(c[1]))
J=lambda A,B:1 if not A and not B else len(A&B)/len(A|B)
sim=lambda c,e:.5*(J(c[0],e[0])+J(c[1],e[1]))
M=np.array([[sim(c,e) for e in C2] for c in C1]); print(M.round(3)); 
bm1=M.max(1);bm2=M.max(0);print(bm1,bm1.mean(),bm2.mean(),1-.5*(bm1.mean()+bm2.mean()))
# entropy
for name,c in (('t1',t1),):
    for m,v in c.items():
        H=[]
        for (T,I,F) in v:
            p=np.array([T,I,F]); p=p/p.sum(); q=p[p>0]; H.append(-(q*np.log(q)).sum()/np.log(3))
        print(m,round(np.mean(H),3),np.round(H,3))
