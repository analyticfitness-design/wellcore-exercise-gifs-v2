"""198 figura 4 (mujer): tronco y cabeza del puente de glúteo (acostada), piernas y brazo del dead bug (espejado)."""
import numpy as np,cv2
from PIL import Image
from d3_lib import *
import d3_lib; d3_lib.WO=560
import orilla
import d3_198 as h
h.G=(1.,0.,0.)
from pose import ciclo
d3_lib.WO=WO=620                     # ancho de trabajo (el pie sale de 560 antes de encuadrar)
XW,YW=np.meshgrid(np.arange(WO,dtype=np.float32),np.arange(H,dtype=np.float32))

def nativa(src,i,M,espejo=False):
    im=Image.open(f'g/{src}.webp');im.seek(i);f=np.array(im.convert('RGBA'))
    k=560/f.shape[1]
    A=np.array([[k,0,0],[0,k,0],[0,0,1]],float)
    if espejo:A=np.array([[-1,0,560],[0,1,0],[0,0,1]],float)@A
    A=(np.vstack([M,[0,0,1]])@A)[:2]
    return cv2.warpAffine(pre(f),A.astype(np.float32),(W,H),flags=cv2.INTER_AREA if np.hypot(*A[:,0])<.8 else cv2.INTER_CUBIC).clip(0,255).astype(np.float32)

HIP=np.array((345.,425.));E=1.3;HM=np.array((320.,398.))
def dl(P,s=E,a=HM,b=HIP):   # puntos del dead bug (sin espejar) -> cuadro
    return [tuple(s*(np.array((560-x,y),float)-a)+b) for x,y in P]
def T_(s,a,b):return np.float32([[s,0,b[0]-s*a[0]],[0,s,b[1]-s*a[1]]])
K0=np.array(dl([(259,275)])[0]);A0=np.array(dl([(150,276)])[0])
ZAPATO=dl([(78,234),(92,224),(101,228),(112,244),(131,245),(148,256),(156,262),(152,290),(148,296),(136,314),(127,320),(115,314),(104,300),(101,285),(88,273),(79,250)])
PIERNA=dl([(148,258),(166,261),(200,260),(235,256),(262,256),(274,266),(279,286),(279,318),(275,346),(270,372),(270,384),(267,398),(266,420),(250,436),(225,436),(208,415),(207,392),(214,366),(219,348),(228,322),(240,296),(232,299),(210,305),(188,299),(168,292),(148,292)])
# brazo
SHm=np.array((179.,420.));SH=np.array((150.,431.));EB=1.18
def br(P):return dl(P,EB,SHm,SH)
BRAZO=br([(386,193),(381,222),(380,258),(381,270),(377,287),(369,320),(368,342),(365,366),(365,386),(365,406),(360,421),(366,433),(380,440),(392,436),(399,428),(400,414),(397,396),(394,380),(393,352),(397,330),(400,302),(398,270),(402,263),(401,240),(399,213),(396,193)])
Sh=np.array(br([(381,418)])[0]);El=np.array(br([(383,334)])[0]);Wr=np.array(br([(391,267)])[0])

# tronco del puente sin piernas ni brazo
TOR=[(8,300),(300,300),(322,380),(346,390),(394,430),(398,447),(390,462),(370,470),(8,470)]
ARR=[(150,396),(178,419),(200,427),(250,437),(300,443),(350,449),(398,462)]    # borde de arriba del brazo
PISO=[(150,457),(172,453),(200,459),(250,455),(300,458),(350,462),(398,466)]              # línea de la espalda
def torso():
    f=cargar('puente-de-gluteo-bodyweight-mujer',0);p=pre(f)
    xs=np.arange(W,dtype=np.float32)
    a=np.interp(xs,*zip(*ARR))-4;fl=np.interp(xs,*zip(*PISO));y0=394.
    mx=X.copy();my=Y.copy()
    t=np.clip((Y-y0)/np.maximum(fl[None,:]-y0,1),0,1)
    sy=y0+t*(a[None,:]-y0)
    w=np.clip((X-158)/20,0,1)*np.clip((402-X)/6,0,1)*(Y>y0)
    my=(Y*(1-w)+sy.astype(np.float32)*w).astype(np.float32)
    q=cv2.remap(p,mx,my,cv2.INTER_LINEAR)
    fuera=np.clip((Y-fl[None,:]-1)/2,0,1)*np.clip((X-136)/10,0,1)
    q=q*(1-fuera)[...,None]
    som=np.exp(-(((X-172)/20.)**2+((Y-452)/17.)**2)**2)             # sombra de axila donde estaba el brazo
    q=q.copy();q[...,:3]*=(1-.55*som)[...,None]
    q=(q*poli(TOR,.8)[...,None]).astype(np.float32)
    return np.pad(q,((0,0),(0,WO-W),(0,0)))

def parte(capa):
    H0=HIP;n=None
    u1=(K0-H0)/np.linalg.norm(K0-H0);u2=(A0-K0)/np.linalg.norm(A0-K0)
    n=u1+u2;n/=np.linalg.norm(n)
    lado=(X-K0[0])*n[0]+(Y-K0[1])*n[1]
    disco=np.clip((27-np.hypot(X-K0[0],Y-K0[1]))/7+.5,0,1)
    z=poli(ZAPATO,.8);s2=(X-A0[0])*u2[0]+(Y-A0[1])*u2[1]
    dp=np.clip((15-np.hypot(X-A0[0],Y-A0[1]))/4+.5,0,1)
    pie=np.maximum(z,dp)
    pier=np.maximum(np.clip(lado+.8,0,1),disco)*np.maximum(1-z,dp)*np.clip(.8-s2+8,0,1)
    mus=np.maximum(np.clip(.8-lado,0,1),disco)*(1-z)*(s2<-6)
    return [Malla((capa*m[...,None]).astype(np.float32)) for m in (mus,pier,pie)]

def parche():
    f=cargar('puente-de-gluteo-bodyweight-mujer',0).astype(np.float32)
    r,gg=f[...,0],f[...,1]
    red=np.clip((r-gg-60)/110,0,1)*np.clip((.45*r-gg)/(.2*r+1),0,1)*(f[...,3]/255.)
    n,lab,st,cen=cv2.connectedComponentsWithStats((red>.35).astype(np.uint8))
    k=1+np.argmax(st[1:,4]);c=cen[k]
    zona=cv2.GaussianBlur(cv2.dilate((lab==k).astype(np.uint8),np.ones((9,9),np.uint8)).astype(np.float32),(0,0),3)
    m=np.clip(red*1.2,0,1)*zona
    return f[...,:3]*m[...,None],m,c

def prepara():
    D=nativa('dead-bug-mujer',0,T_(E,HM,HIP),True)
    B=nativa('dead-bug-mujer',0,T_(EB,SHm,SH),True)
    pm_=np.clip((cv2.GaussianBlur(poli(PIERNA,0),(0,0),3.2)-.5)*4+.5,0,1)
    leg=(D*np.maximum(pm_,poli(ZAPATO,.8))[...,None]).astype(np.float32)
    M=dict(torso=torso(),pierna=parte(leg),brazo=Malla((B*(poli(BRAZO,.6)*np.maximum(np.clip((Sh[1]+9-Y)/3,0,1),np.clip((19-np.hypot(X-Sh[0],Y-Sh[1]))/3+.5,0,1)))[...,None]).astype(np.float32)),parche=parche())
    return M

L1=np.linalg.norm(K0-HIP);L2=np.linalg.norm(A0-K0)
TH0,TH1=62.,108.
def metas(d):
    th=np.radians(TH0+(TH1-TH0)*d)
    u=np.array((np.cos(th),-np.sin(th)));n=np.array((np.sin(th),np.cos(th)))
    K=HIP+L1*u
    bend=np.radians(-68+73*d)
    A=K+L2*np.array((np.cos(bend),-np.sin(bend)))
    Ac=HIP+.90*L1*u-38*n
    Kc=ik(HIP,Ac,L1,L2,-1)
    return u,K,A,Kc,Ac

def brazo(M,d):
    u=metas(d)[0]
    s=float(suav(d/.45))
    grip=HIP+(.34+.36*d)*L1*u+np.array((2.,6.))
    ga=np.radians(-38.-6*d)
    W2=grip-30*np.array((np.cos(ga),np.sin(ga)))
    W0=np.array((318.,456.))
    W1=W0+(W2-W0)*s+np.array((0.,6.))*np.sin(np.pi*s)
    l1=np.linalg.norm(El-Sh);l2=np.linalg.norm(Wr-El);f=max(1.,np.linalg.norm(W1-Sh)/((l1+l2)*.997))
    Ee=ik(Sh,W1,l1*f,l2*f,1)
    Vb=M['brazo'].V;sa,_=arco(Vb,[Sh,El,Wr])
    wh=suav((sa-(l1+l2)+9)/18);wf=suav((sa-l1+16)/32)*(1-wh);wt=1-suav((sa+4)/30);wu=np.clip(1-wh-wf-wt,0,1);tt=wt+wu+wf+wh
    a0=np.degrees(np.arctan2(*(Wr-El)[::-1]))
    ang_m=np.degrees(np.arctan2(.02,1.))*(1-s)+np.degrees(ga)*s      # giro de la mano
    ang=ang_m-a0
    Mh=np.column_stack([R(ang),W1-R(ang)@Wr])
    Mt=np.column_stack([np.eye(2),(0,0)])
    Mu=seg(Sh,El,Sh,Ee);Mf=seg(El,Wr,Ee,W1)
    ud=(Wr-El)/l2;kn=Wr+ud*44                                       # nudillos
    wd=suav((sa-(l1+l2)-36)/18)
    Vd=Vb*(1-wd)[:,None]+((Vb-kn)@R(30*s).T+kn)*wd[:,None]
    Dn=(ap(Mu,Vb)*(wt+wu)[:,None]+ap(Mf,Vb)*wf[:,None]+ap(Mh,Vd)*wh[:,None])/tt[:,None]
    return M['brazo'].pinta(Dn)

def rojo(M,o,cru,d,v,brazo_delante):
    prgb,pm,c=M['parche']
    k=1.0;cx,cy=GL[0]-3*d,GL[1]-2*d;ang=4+8*d
    A=np.column_stack([R(ang)*k,np.array((cx,cy))-R(ang)*k@c]).astype(np.float32)
    rgb=cv2.warpAffine(prgb,A,(WO,H),flags=cv2.INTER_LINEAR);m=cv2.warpAffine(pm,A,(WO,H),flags=cv2.INTER_LINEAR)
    al=np.maximum(o[...,3:],1e-3);base=o[...,:3]/al*255
    L_=cv2.GaussianBlur((base@np.array([.3,.59,.11],np.float32)).astype(np.float32),(0,0),.8)
    redb=np.clip((base[...,0]-base[...,1]-45)/40,0,1)*(base[...,1]<.45*base[...,0])
    tela=np.maximum(np.clip((80-L_)/25,0,1),redb)                  # sobre tela negra (o el rojo que ya traía)
    w=np.clip(m*tela*np.clip((o[...,3]-60)/180,0,1)*(.55+.45*v)*(1-np.clip(brazo_delante*1.3,0,1)),0,1)[...,None]
    col=rgb/np.maximum(m,1e-3)[...,None]
    base=base*(1-w)+col*w
    # el rojo del puente que quede fuera de la mancha se apaga con el nivel
    r2=(redb*(1-np.clip(m*1.5,0,1)))[...,None]*(1-.6*v)
    gris=np.minimum(base[...,1:2],28)*np.ones(3)
    base=base*(1-r2)+gris*r2
    o=o.copy();o[...,:3]=np.clip(base,0,255)*o[...,3:]/255
    return o
GL=(336.,441.)

def lisa(c,K):
    a0=c[...,3]/255;liso=np.clip((cv2.GaussianBlur(a0,(0,0),2.4)-.5)*3.2+.5,0,1)
    zona=suav((58-np.hypot(XW-K[0],YW-K[1]))/10)
    f_=1-zona*(1-np.clip(liso/np.maximum(a0,1e-3),0,1));return (c*f_[...,None]).astype(np.float32)

def cuadro(M,d,v):
    u,K,A,Kc,Ac=metas(d)
    lej=lisa(h.pone(M['pierna'],HIP,K0,A0,HIP,K,A,-24*(1-d)),K)
    cru=lisa(h.pone(M['pierna'],HIP,K0,A0,HIP,Kc,Ac),Kc)
    bra=brazo(M,d)
    lejano=cv2.warpAffine(bra,np.float32([[1,0,13],[0,1,-13]]),(WO,H)).copy()     # otra mano: rodea el muslo por fuera
    lejano[...,:3]*=.70
    lej=lej.copy();lej[...,:3]*=.87
    s=float(suav(d/.45))
    grip=HIP+(.34+.36*d)*L1*u
    post=(XW-grip[0])*(-u[1])+(YW-grip[1])*u[0]                       # lado de atrás del muslo
    cerca=suav((62-np.hypot(XW-grip[0],YW-grip[1]))/12)
    tras=suav((post-19)/5)*cerca*s*(1-np.clip(lej[...,3]/255,0,1))
    bra=(bra*(1-tras)[...,None]).astype(np.float32)
    som=cv2.GaussianBlur(bra[...,3],(0,0),5)/255*.35*s                # sombra de la mano sobre el muslo
    lej[...,:3]*=(1-som*(bra[...,3]<40))[...,None]
    base=sobre(M['torso'],lejano).astype(np.float32)
    atras=sobre(cru,sobre(bra,sobre(lej,base))).astype(np.float32)
    fw=1-float(suav((s-.12)/.3))
    if fw>0:
        delante=sobre(bra,sobre(cru,sobre(lej,base))).astype(np.float32)
        atras=atras*(1-fw)+delante*fw
    return rojo(M,atras.astype(np.float32),cru,d,v,bra[...,3]/255*fw),(lej,bra,cru)

MOV=np.float32([[.92,0,280-.92*302],[0,.92,478-.92*466]])
def fin(o):
    o=cv2.warpAffine(o,MOV,(W,H),flags=cv2.INTER_AREA)
    o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    f=orilla.orilla(des(o))
    n,lab,st,_=cv2.connectedComponentsWithStats((f[...,3]>8).astype(np.uint8))
    for k in range(1,n):
        if st[k,4]<150:f[lab==k]=0                                     # motas sueltas
    return f

def plan(i,n):
    d=ciclo(i,n,(0,0),(.05,0),(.42,1),(.74,1),(.995,0))
    res=np.sin(2*np.pi*(i/n-.42)/.32) if .42<i/n<.74 else 0.
    return float(np.clip(d-.035*res,0,1)),float(np.clip(d,0,1))

def animar(sal='rR/estiramiento-de-gluteo-en-figura-4-mujer.webp',n=108):
    M=prepara()
    guardar([fin(cuadro(M,*plan(i,n))[0]) for i in range(n)],sal)

def fotos(ds,pref):
    M=prepara()
    for k,d in enumerate(ds):
        f=fin(cuadro(M,d,d)[0]);Image.fromarray(f).save(f'v/{pref}_{k}.png')
        ys,xs=np.where(f[...,3]>8);print(d,xs.min(),ys.min(),xs.max(),ys.max())
