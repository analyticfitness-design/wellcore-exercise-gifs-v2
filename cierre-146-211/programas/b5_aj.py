# ajuste de cada cuadro del air-squat-mujer para que los pies queden donde estan en el 36
import numpy as np,cv2,json
from b5_com import *
def gris(f):
    p=pre(f);return (p[...,:3]@np.array([.3,.59,.11],np.float32)+(p[...,3])*.3).astype(np.float32)
R=gris(carga('air-squat-mujer',36))
# dos zapatos por separado (x0,y0,x1,y1)
Z=[(170,625,290,712),(325,650,430,727)]
M={}
for i in range(0,41):
    g=gris(carga('air-squat-mujer',i));P=[]
    for x0,y0,x1,y1 in Z:
        t=R[y0:y1,x0:x1];cx,cy=(x0+x1)/2,(y0+y1)/2
        best=None
        for s in np.arange(.94,1.065,.005):
            ts=cv2.resize(t,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA)
            sx0,sy0=max(0,x0-75),max(0,y0-60);zona=g[sy0:min(H,y1+30),sx0:min(W,x1+40)]
            if zona.shape[0]<ts.shape[0] or zona.shape[1]<ts.shape[1]:continue
            r=cv2.matchTemplate(zona,ts,cv2.TM_CCOEFF_NORMED);_,v,_,loc=cv2.minMaxLoc(r)
            if best is None or v>best[0]:best=(v,s,sx0+loc[0]+ts.shape[1]/2,sy0+loc[1]+ts.shape[0]/2)
        P.append((best,(cx,cy)))
    src=np.array([[b[2],b[3]] for b,c in P]);dst=np.array([c for b,c in P])
    s=np.linalg.norm(dst[1]-dst[0])/np.linalg.norm(src[1]-src[0])
    d=dst.mean(0)-s*src.mean(0)
    M[i]=[float(s),float(d[0]),float(d[1]),float(min(P[0][0][0],P[1][0][0]))]
    if i%4==0:print(i,[round(v,3) for v in M[i]])
json.dump(M,open('v/b5_aj.json','w'))
