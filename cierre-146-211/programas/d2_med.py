import numpy as np
for i in range(40,61):
    f=np.load(f'/tmp/d2_h/{i}.npy').astype(np.float32);a=f[...,3]>120
    rows=np.where(a.sum(1)>6)[0];top,bot=rows[0],rows[-1]
    b=a[640:]; L=np.where(b[:,:260].any(0))[0]; R=np.where(b[:,260:].any(0))[0]+260
    yl=np.where(a[:,:260].any(1))[0][-1]; yr=np.where(a[:,260:].any(1))[0][-1]
    print(i,top,bot,'izq',L[0],L[-1],yl,'der',R[0],R[-1],yr)
