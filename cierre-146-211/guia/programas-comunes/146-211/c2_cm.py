"""c2 · crunch en máquina mujer: repara sobre t5 (mismos 58 cuadros y tiempos).
1 apoyo del brazo entero · 2 sin restos claros entre piernas y máquina · 3 mano derecha y mango nítidos · 4 tenis macizo."""
import sys,numpy as np,cv2
from PIL import Image
from reparar import leer,guardar
from pose import ciclo
F,D=leer('t5/crunch-abdominal-en-maquina-total-mujer.webp');A,_=leer('t4/crunch-abdominal-en-maquina-total-mujer.webp')
G,_=leer('g/crunch-sentado-en-maquina-mujer.webp')
yy,xx=np.mgrid[:752,:560].astype(np.float32)
def poly(P,s=.7):
    m=np.zeros((752*4,560*4),np.uint8);cv2.fillPoly(m,[(np.array(P,float)*4).astype(np.int32)],255,cv2.LINE_AA)
    m=cv2.resize(m,(560,752),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),s) if s else m
def pm(f):a=f[...,3:]/255.;return np.dstack([f[...,:3]*a,f[...,3]]).astype(np.float32)
def des(z):a=z[...,3:];return np.dstack([np.clip(z[...,:3]*255/np.maximum(a,1),0,255),np.clip(a,0,255)]).round().astype(np.uint8)
def sobre(a,b):return a+b*(1-a[...,3:]/255.)
def capsula(p0,p1,r0,r1):
    p0=np.float32(p0);d=np.float32(p1)-p0
    t=np.clip(((xx-p0[0])*d[0]+(yy-p0[1])*d[1])/(d@d),0,1)
    q=np.hypot(xx-p0[0]-t*d[0],yy-p0[1]-t*d[1]);return np.clip(r0+(r1-r0)*t-q+.5,0,1)
# ---------- 1. apoyo del brazo: la parte borrada vuelve del cuadro equivalente
def apoyo(i,f):
    # i se usa para seguir el borde del apoyo, que baja con la palanca
    a=A[i];lum=a[...,:3].astype(int).mean(2)
    z=(xx>=184)&(xx<=240)&(yy>=226)&(yy<=262)
    falta=z&(a[...,3].astype(int)-f[...,3]>40)&(lum<100)
    if falta.sum()<40:return f
    m=cv2.dilate(falta.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&z
    m&=(a[...,3]>f[...,3])
    f=f.copy();f[m]=a[m]
    c=f[...,:3].astype(int)
    k_=i if i<29 else 57-i
    baja={4:8,5:10,6:14,7:18,8:22}.get(k_,0)
    top=np.interp(xx,[196,200,226,232,246],[246,240,239,242,252])+baja
    arriba=(xx>=204)&(xx<=246)&(yy>=226)&(yy<top)&((c[...,0]-c[...,2])<34)
    ab=cv2.morphologyEx(f[...,3],cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    f[...,3][arriba]=np.minimum(f[...,3],ab)[arriba]
    resto=(xx>=214)&(xx<=238)&(yy>=226)&(yy<top-1)&((c[...,0]-c[...,2])<34)&(c.mean(2)>42)
    f[...,3][resto]=0;return f
# ---------- 4. tenis bajo el rodillo (quieto): color real de la fuente, opaco
def tenis():
    s=G[16].astype(np.float32);al=np.maximum(s[...,3:],1)
    col=np.clip(s[...,:3]*255/al,0,255).astype(np.uint8)
    col=cv2.inpaint(col,(G[16][...,3]<60).astype(np.uint8),4,cv2.INPAINT_TELEA).astype(np.float32)
    # mismo gris que el otro tenis
    der=poly([(244,660),(268,648),(292,662),(290,678),(262,680),(244,672)],0)>.5
    ref=F[0][...,:3].astype(float)[der&(F[0][...,3]>250)&(F[0][...,:3].mean(2)>90)]
    org=col[der&(G[16][...,3]>120)&(col.mean(2)>120)]
    k=np.median(ref)/np.median(org)
    m=poly([(166,658),(169,648),(174,639),(179,631),(181,625),(200,627),(215,630),(231,630),(229,640),(222,645),(216,651),(207,658),(196,663),(182,666),(170,666)],.6)
    y_r=np.interp(xx,[150,160,180,200,215,228,240],[618,621,626,630,634,634,637])
    m*=np.clip(yy-y_r+1.5,0,1)
    return col*min(k,1.0),m
TC,TM=tenis()
def zapato(f):
    f=f.copy().astype(np.float32)
    z=pm(f);z=sobre(np.dstack([TC*TM[...,None],TM*255]).astype(np.float32),z)
    return des(z)
# ---------- 2. restos claros encerrados
def limpiar(f):
    f=f.copy();c=f[...,:3].astype(int);a=f[...,3]
    piel=((c[...,0]-c[...,2])>30)&(c[...,0]>80)&(a>150)
    piel=cv2.morphologyEx(piel.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0
    piel=cv2.dilate(piel.astype(np.uint8),np.ones((3,3),np.uint8))>0
    for x0,y0,x1,y1 in ((214,440,250,600),(292,466,324,600)):
        z=(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
        al=a.astype(np.float32);nit=np.clip((al-110)/110,0,1)*255
        a[z&~piel]=np.minimum(al,nit)[z&~piel].astype(np.uint8)
        # hilos finos
        ab=cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        a[z&~piel]=np.minimum(a,ab)[z&~piel]
    # huecos rotos de la placa de la máquina: se tapan con su mismo gris oscuro
    zona=poly([(316,488),(352,488),(350,520),(338,540),(326,540),(316,515)],0)>0
    hueco=zona&(a<235)
    if hueco.any():
        rgb=cv2.inpaint(np.ascontiguousarray(f[...,:3]),(a<250).astype(np.uint8),4,cv2.INPAINT_TELEA)
        gris=cv2.GaussianBlur(rgb,(0,0),1.5)
        lum=gris.mean(2,keepdims=True);gris=np.clip(np.repeat(np.minimum(lum,72),3,2),0,255)
        f[...,:3][hueco]=gris[hueco].astype(np.uint8);a[hueco]=255
    return f
# ---------- 3. mano derecha (izquierda de la imagen) nítida en los cuadros movidos
KU={2:.22,3:.4,4:.65}
H={2:np.float32((232,148)),3:np.float32((209,177)),4:np.float32((176,220))}
T={2:np.float32((184,139)),3:np.float32((150,184)),4:np.float32((130,245))}
LEJ={2:[(258,156),(285,135),(320,138),(350,170)],3:[(218,175),(238,150),(265,145),(300,165)],4:[(196,198),(218,172),(240,160),(268,170)]}
GRIS=(((92,92,96,255),19,0,0),((160,160,164,255),16,-1,-1),((196,196,199,255),10,-4,-4),((222,222,224,255),3,-9,-9))
def tubo(u):
    P=np.float32([np.interp(u,[.22,.4,.65],[LEJ[2][k][c] for k,c in [(k,0)]]+[0]) for k in range(1) for c in range(1)]) if False else None
    P=np.float32([[np.interp(u,[.22,.4,.65],[LEJ[j][k][c] for j in (2,3,4)]) for c in (0,1)] for k in range(4)])
    t=np.linspace(0,1,80)[:,None];pts=(1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t*t*P[2]+t**3*P[3]
    L=np.zeros((752*3,560*3,4),np.uint8)
    for col,gr,dx,dy in GRIS:cv2.polylines(L,[(pts*3+(dx,dy)).astype(np.int32)],False,col,gr*3,cv2.LINE_AA)
    return pm(cv2.resize(L,(560,752),interpolation=cv2.INTER_AREA).astype(np.float32))
def guante(j):
    """mano + mango + muñeca del cuadro clave j, recortados limpios (premultiplicado)."""
    k=np.array(Image.open(f'v/c2_cm_k{j}.png').convert('RGBA'));c=k[...,:3].astype(int);h=H[j];t=T[j]
    zona=np.maximum.reduce([capsula(h+(-3,-1),h+(3,0),24,23),capsula(t,h,11,14),capsula(h+(-2,4),h+(1,48),21,16)])
    piel=((c[...,0]-c[...,2])>24)&(c[...,0]>62)
    negro=(c.max(2)<75)&(capsula(t,h+(10,2),12,13)>0)
    m=((piel|negro)&(k[...,3]>120)&(zona>0)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,l,s,_=cv2.connectedComponentsWithStats(m,8);m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
    al=cv2.GaussianBlur(m.astype(np.float32),(0,0),.7)*(k[...,3]/255.)*zona
    al*=np.clip((h[1]+48-yy)/10,0,1)
    return np.dstack([k[...,:3]*al[...,None],al*255]).astype(np.float32)
GU={j:guante(j) for j in (2,3,4)}
def mano(i,f,u):
    j=min(KU,key=lambda k:abs(KU[k]-u))
    ht=np.float32([np.interp(u,[.22,.4,.65],[H[k][c] for k in (2,3,4)]) for c in (0,1)])
    tt=np.float32([np.interp(u,[.22,.4,.65],[T[k][c] for k in (2,3,4)]) for c in (0,1)])
    ang=lambda h,t:np.degrees(np.arctan2(*(h-t)[::-1]))
    M=cv2.getRotationMatrix2D((float(H[j][0]),float(H[j][1])),float(ang(H[j],T[j])-ang(ht,tt)),1.0);M[:,2]+=ht-H[j]
    g=cv2.warpAffine(GU[j],M,(560,752),flags=cv2.INTER_LINEAR)
    z=pm(f.astype(np.float32))
    borra=np.maximum.reduce([capsula(ht+(-3,-1),ht+(3,0),31,30),capsula(tt+(-6,0),ht,16,19),capsula(ht+(-2,4),ht+(-1,8),22,20)])
    cara=np.clip((xx-(ht[0]+27))/6,0,1) if u>.3 else np.zeros_like(xx)
    cara=np.maximum(cara,np.clip((yy-(ht[1]+15))/6,0,1)*(xx>ht[0]-40))
    borra=cv2.GaussianBlur(borra*(1-cara),(0,0),1.5)
    z=z*(1-borra[...,None])
    z=sobre(z,tubo(u)*cv2.GaussianBlur((capsula(ht,ht+(1,0),55,55)).astype(np.float32),(0,0),3)[...,None])
    return des(sobre(g,z))
t=0;TL=[]
for d in D:TL.append(int(round(t*24/1000)));t+=d
def U(i):return float(ciclo(TL[i],96,(0,0),(.07,0),(.45,1),(.57,1),(.95,0),(1,0)))
def huecos(f):
    """huecos chicos encerrados en el pecho (junto a la tira del top)."""
    a=(f[...,3]<150).astype(np.uint8);n,l,s,c=cv2.connectedComponentsWithStats(a,8)
    m=np.zeros_like(a)
    for k in range(1,n):
        x,y,w,h,ar=s[k]
        if ar<200 and 200<=c[k][0]<=262 and 215<=c[k][1]<=272:m[l==k]=1
    if not m.any():return f
    m=cv2.dilate(m,np.ones((3,3),np.uint8));f=f.copy()
    rgb=cv2.inpaint(np.ascontiguousarray(f[...,:3]),m,4,cv2.INPAINT_TELEA);f[...,:3][m>0]=rgb[m>0];f[...,3][m>0]=255
    return f
def arreglar(i):
    f=F[i].copy()
    if i<=8 or i>=49:f=apoyo(i,f)
    if 16<=i<=40:f=huecos(f)
    f=limpiar(f)
    f=zapato(f)
    if 9<=i<=15:f=mano(i,f,U(i))
    return f
if len(sys.argv)>1:
    for i in map(int,sys.argv[1].split(',')):Image.fromarray(arreglar(i)).save(f'v/c2_cm_p{i}.png')
    sys.exit()
guardar(np.stack([arreglar(i) for i in range(len(F))]),D,'rL/crunch-abdominal-en-maquina-total-mujer.webp',92);print('ok')
