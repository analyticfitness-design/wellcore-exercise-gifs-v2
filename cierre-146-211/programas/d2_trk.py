import sys,json,numpy as np,cv2
from reparar import leer,verde
def gris(f):return (f[...,:3].mean(-1)*(f[...,3]/255.)+150*(1-f[...,3]/255.)).astype(np.uint8)
s=sys.argv[1];ref=int(sys.argv[2]);boxes={k:tuple(map(int,v.split(','))) for k,v in (a.split('=') for a in sys.argv[3:])}
F,_=leer(f'g/{s}.webp');F=np.array([verde(x[None])[0] for x in F]) if False else F
W=F[0].shape[1];e=W/560
out={}
for nm,(x0,y0,x1,y1) in boxes.items():
    t=gris(F[ref])[int(y0*e):int(y1*e),int(x0*e):int(x1*e)]
    pos=[]
    for i,f in enumerate(F):
        r=cv2.matchTemplate(gris(f),t,cv2.TM_CCOEFF_NORMED);l=cv2.minMaxLoc(r)
        pos.append((round((l[3][0])/e-x0,1),round((l[3][1])/e-y0,1),round(float(l[1]),2)))
    out[nm]=pos
json.dump(out,open(f'v/d2_trk_{s}.json','w'))
for nm in out:print(nm,[(i,)+tuple(p) for i,p in enumerate(out[nm])][::4])
