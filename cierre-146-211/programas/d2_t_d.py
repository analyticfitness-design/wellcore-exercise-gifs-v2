import numpy as np
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
for k in (0,10,14,17,20,24,28,32,40,57,90,96,104):
    q=round(plan(k)[0],2);s=float(np.interp(q,range(len(L)),L))
    print(k,q,s,[round(float(np.interp(s,range(len(TRK)),[t[c] for t in TRK])),1) for c in (0,1)])
