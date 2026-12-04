import math, numpy as np
DIM=1<<15
def text_of(name,tag,spec): return f" {name} | {tag} | {spec} ".lower()
def fnv(s):
    h=0x811c9dc5
    for ch in s:
        h^=ord(ch); h=(h*0x01000193)&0xffffffff
    return h
def featurize(t):
    v={}
    for n in (2,3,4):
        for i in range(len(t)-n+1):
            k=fnv(t[i:i+n])%DIM; v[k]=v.get(k,0)+1
    x=np.zeros(DIM,dtype=np.float32)
    for k,c in v.items(): x[k]=1+math.log(c)
    nrm=np.linalg.norm(x); 
    return x/nrm if nrm>0 else x
