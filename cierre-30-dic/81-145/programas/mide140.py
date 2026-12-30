from comun import *
P=[np.load(f'prep/140-mujer-{i}.npy') for i in range(1,6)]
g=[(p[...,:3].mean(-1)+(255-p[...,3])*.8).astype(np.float32) for p in P]
def busca(box,pad=130):
    x0,y0,x1,y1=box; t=g[2][y0:y1,x0:x1]; out=[]
    for i in range(5):
        best=None
        for s in (0.94,0.97,1.0,1.03,1.06):
            ts=cv2.resize(t,None,fx=s,fy=s)
            ys,ye=max(0,y0-pad),min(752,y1+pad); xs,xe=max(0,x0-60),min(560,x1+60)
            r=cv2.matchTemplate(g[i][ys:ye,xs:xe],ts,cv2.TM_CCOEFF_NORMED); _,v,_,l=cv2.minMaxLoc(r)
            cx=l[0]+xs+ts.shape[1]/2; cy=l[1]+ys+ts.shape[0]/2
            if best is None or v>best[0]: best=(v,round(cx,1),round(cy,1),s)
        out.append(best)
    return [(round(float(a),2),float(b),float(c),d) for a,b,c,d in out]
print('izq',busca((78,215,120,260)))
print('der',busca((448,343,490,388)))
