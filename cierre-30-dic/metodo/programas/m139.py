import numpy as np,cv2,json
from reparar import leer
F,D=leer('m/curl-martillo-en-polea-con-cuerda-mujer.webp')
# negro del tope del cable: plantilla del cuadro 0
def gris(f):
    a=f[...,3:]/255.;return (f[...,:3].mean(-1)*a[...,0]+160*(1-a[...,0])).astype(np.float32)
G=[gris(f) for f in F]
S=[];t=G[0][425:452,314:332];prev=(314,425)
for i in range(len(F)):
    x0,y0=prev;reg=G[i][max(0,y0-90):y0+117,max(0,x0-45):x0+63]
    r=cv2.matchTemplate(reg,t,cv2.TM_CCOEFF_NORMED);_,v,_,p=cv2.minMaxLoc(r)
    x=max(0,x0-45)+p[0];y=max(0,y0-90)+p[1];prev=(x,y);S.append((x+10,y+18,round(float(v),2)))
print(S)
# punto de abajo del cable
E=[]
for i,f in enumerate(F):
    al=f[...,3].astype(float);xs=[];ys=[]
    for y in range(702,724):
        c=np.where(al[y,340:460]>60)[0]
        if len(c) and len(c)<14:xs.append(340+np.average(c,weights=al[y,340+c]));ys.append(y)
    A=np.polyfit(ys,xs,1);E.append((round(float(np.polyval(A,710)),1),710,len(ys)))
print(E)
json.dump([[s[:2] for s in S],[e[:2] for e in E]],open('m139.json','w'))
