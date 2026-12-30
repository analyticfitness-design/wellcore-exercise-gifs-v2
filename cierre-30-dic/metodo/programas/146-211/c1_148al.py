from a1_base import *
import numpy as np,cv2
F=carga('curl-biceps-con-barra')
def g(f):
    q=f[...,:3].astype(np.float32)*(f[...,3:]/255.)+128*(1-f[...,3:]/255.);return cv2.cvtColor(q.astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)
G=[g(f) for f in F[:25]]
reg={'pies':(600,700,130,390),'piernas':(430,620,150,390),'short':(300,420,215,345),'torso':(140,300,245,320),'cabeza':(20,130,230,330),'brazoD':(140,230,335,385),'brazoI':(150,240,215,250)}
for i in (6,10,14,18,24):
    out=[]
    for n,(y0,y1,x0,x1) in reg.items():
        t=G[0][y0:y1,x0:x1]; s=G[i][y0-14:y1+14,x0-22:x1+22]
        r=cv2.matchTemplate(s,t,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r)
        out.append((n,l[0]-22,l[1]-14,round(float(v),2)))
    print(i,out)
