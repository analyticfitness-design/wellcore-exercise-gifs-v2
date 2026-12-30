# 167 crunch en maquina (hombre): huecos encerrados y blancos rellenos en las 21 claves; paso parejo
import sys,numpy as np,cv2,os,time
from reparar import guardar
from pose import des
import orilla
from a3_24 import en
from a1_base import medio,rampa
P=np.load('/tmp/b4_167P.npy').astype(np.float32);H,W=752,560;Y,X=np.mgrid[:H,:W]
def arregla(p,i):
    a=(p[...,3]<200).astype(np.uint8);n,l,st,c=cv2.connectedComponentsWithStats(a,connectivity=4);bg=l[0,0]
    A=np.zeros((H,W),np.uint8);G=np.zeros((H,W),np.uint8)
    for j in range(1,n):
        if j==bg:continue
        x,y,w,h,ar=st[j];cx,cy=c[j]
        if 294<=x and x+w<=320 and 222<=y and y+h<=312:A[l==j]=1
        elif 428<=x and x+w<=456 and y>=243 and y+h<=290 and w<=24:A[l==j]=1
        elif i<=3 and 444<=x and x+w<=465 and 238<=y and y+h<=292:G[l==j]=1
    d=des(p);s=d[...,:3].astype(int);sat=s.max(-1)-s.min(-1);lum=s.mean(-1)
    oscuro=np.float32([34,34,37])
    if G.any():   # ranura del tubo: se rellena con el gris del tubo
        Gd=cv2.dilate(G,np.ones((3,3)));rgb=cv2.inpaint(d[...,:3].copy(),Gd,4,cv2.INPAINT_TELEA);d[...,:3]=np.where(Gd[...,None]>0,rgb,d[...,:3]);d[...,3]=np.where(Gd>0,255,d[...,3]);p=np.dstack([d[...,:3]*(d[...,3:]/255.),d[...,3]]).astype(np.float32)
    zona=cv2.dilate(A,np.ones((5,5)))
    AB=A.copy();AB[:,:420]=0;cer=cv2.morphologyEx(AB,cv2.MORPH_CLOSE,np.ones((13,13)))
    # restos claros dentro o pegados al hueco
    blanco=((zona>0)&(sat<30)&(lum>62)&(X>=297)&(X<320)&(Y>218)&(Y<306))
    blanco|=(cer>0)&(sat<34)&(lum>60)
    blanco|=(cv2.dilate(AB,np.ones((5,5)))>0)&(sat<34)&(lum>165)
    if i>=16:blanco|=(sat<30)&(lum>172)&(((X>=466)&(X<479)&(Y>=216)&(Y<246))|((X>=422)&(X<441)&(Y>=274)&(Y<287))|((X>=445)&(X<454)&(Y>=259)&(Y<267)))
    if i>=15:
        pg=np.zeros((H,W),np.uint8);cv2.fillPoly(pg,[np.array([(434,259),(451,260),(449,268),(443,276),(437,281),(427,282),(421,279),(425,268)])],1);blanco|=(pg>0)&(lum>50)&(sat<45)
    blanco&=d[...,3]>30
    if blanco.any():
        m=cv2.GaussianBlur(cv2.dilate(blanco.astype(np.uint8),np.ones((3,3))).astype(np.float32),(0,0),.7)[...,None]
        al=p[...,3:]/255;p[...,:3]=p[...,:3]*(1-m)+oscuro*al*m
    if A.any():
        Ad=cv2.GaussianBlur(cv2.dilate(A,np.ones((3,3))).astype(np.float32),(0,0),.6)[...,None]
        fondo=np.dstack([np.full((H,W,3),oscuro,np.float32),np.full((H,W),255,np.float32)])*Ad
        p=p+fondo*(1-p[...,3:]/255)
    return p.astype(np.float32)
Q=[arregla(P[i].copy(),i) for i in range(21)]
np.save('/tmp/b4_167Q.npy',np.stack(Q))
D=np.array([np.abs(Q[i+1]-Q[i]).mean() for i in range(20)]);D=D+.1*D.mean();C=np.r_[0,np.cumsum(D)];C/=C[-1]
n=108
def avance(i):
    t=i/n
    if t<.05:return 0.
    if t<.48:return rampa((t-.05)/.43,.28)
    if t<.55:return 1.
    if t<.98:return 1-rampa((t-.55)/.43,.28)
    return 0.
def llave(i):
    s=float(avance(i));k=float(np.interp(s,C,np.arange(21)));return float(np.clip(k+.06*np.sin(i*2*np.pi/n*4)+.06,0,20))
if __name__=='__main__':
    if sys.argv[1:]==['k']:
        from PIL import Image
        G=Image.new('RGBA',(7*360,3*300),(255,0,255,255))
        for i in range(21):
            x=Image.fromarray(des(Q[i]));G.alpha_composite(x.crop((230,170,530,420)).resize((360,300),3),((i%7)*360,(i//7)*300))
        G.convert('RGB').save('v/b4_167Q.png');sys.exit()
    print(np.round([llave(i) for i in range(0,n,4)],2).tolist())
    t0=time.time();os.makedirs('/tmp/b4_167c',exist_ok=True);q=8
    for i in range(n):
        f=f'/tmp/b4_167c/f{i}.npy'
        if os.path.exists(f):continue
        if time.time()-t0>40:break
        k=llave(i);a=int(np.floor(k));u=round((k-a)*q)/q
        if u==1:a+=1;u=0
        a=min(a,20)
        c=f'/tmp/b4_167c/{a}_{int(u*q)}.npy'
        if os.path.exists(c):r=np.load(c)
        else:
            if u==0 or a==20:r=Q[a]
            else:r=en(Q,[a+u],False,q)[0]
            np.save(c,r)
        np.save(f,orilla.orilla(des(r)))
    m=len([x for x in os.listdir('/tmp/b4_167c') if x.startswith('f')]);print('hechos',m)
    if m==n:guardar(np.stack([np.load(f'/tmp/b4_167c/f{i}.npy') for i in range(n)]),[42,42,41]*(n//3),'rG/crunch-abdominal-en-maquina-total.webp',90)
