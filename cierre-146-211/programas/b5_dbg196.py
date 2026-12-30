import b5_196 as m,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara(sys.argv[1])
out=[]
for u in (0,.5,1):
    o=fin(m.cuadro(c,k,u,.3+.7*u,0),c['suelo']-30)
    o=np.asarray(o).astype(float)
    g=np.zeros((752,560,3));g[:]=(120,190,120)
    a=o[...,3:4]/255.
    out.append((o[...,:3]*a+g*(1-a)).astype(np.uint8)[...,::-1])
cv2.imwrite('v/b5_ver.jpg',np.hstack(out))
