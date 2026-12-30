# 151: quita el logo de la espalda de la camiseta en todos los cuadros
import numpy as np,cv2
from reparar import leer,guardar
F,D=leer('t3/extension-de-triceps-a-un-brazo-con-mancuerna.webp');H,W=752,560
T=cv2.cvtColor(F[0][...,:3],cv2.COLOR_RGB2GRAY)[298:324,297:329];o=[];pos=[]
S0=np.zeros((H,W),np.uint8);S0[298:324,297:329]=(T>40).astype(np.uint8);S0=cv2.dilate(cv2.morphologyEx(S0,cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((5,5)))
for f in F:
    g=cv2.cvtColor(f[...,:3],cv2.COLOR_RGB2GRAY);r=cv2.matchTemplate(g[275:350,275:355],T,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r);x,y=l[0]+275,l[1]+275;pos.append((x,y,round(float(v),2)))
    s=f[...,:3].astype(int);z=np.zeros((H,W),bool);z[y+2:y+28,x-3:x+34]=True
    gris=(s.max(-1)-s.min(-1)<45)&(g>44)&z
    piel=(s[...,0]-s[...,2]>30)
    m=(gris&~piel).astype(np.uint8);n,lb,st,_=cv2.connectedComponentsWithStats(m);m=np.isin(lb,[k for k in range(1,n) if st[k,4]>1]).astype(np.uint8)
    m=cv2.dilate(m,np.ones((5,5)));m=np.maximum(m,cv2.warpAffine(S0,np.float32([[1,0,x-297],[0,1,y-298]]),(W,H),flags=cv2.INTER_NEAREST));m[cv2.dilate((piel&(np.arange(H)[:,None]<y+8)).astype(np.uint8),np.ones((3,3)))>0]=0;m[:y+1]=0;m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7)));m[piel]=0
    c=cv2.inpaint(f[...,:3].copy(),m,6,cv2.INPAINT_NS)
    # la tela conserva su grano
    rng=np.random.default_rng(3).normal(0,1.1,(H,W)).astype(np.float32);rng=np.roll(rng,(y,x),(0,1))
    w=cv2.GaussianBlur(m.astype(np.float32),(0,0),.8)[...,None];q=f.copy();q[...,:3]=np.clip(f[...,:3]*(1-w)+(c.astype(np.float32)+rng[...,None])*w,0,255).round();q[...,3]=np.where((m>0)&(f[...,3]>200),255,f[...,3]);o.append(q)
guardar(np.stack(o),D,'rG/extension-de-triceps-a-un-brazo-con-mancuerna.webp',90)
print(pos[::9])
