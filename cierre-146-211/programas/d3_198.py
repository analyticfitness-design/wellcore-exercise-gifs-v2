"""198 figura 4 (hombre): tronco y brazos del estiramiento de isquiotibiales (acostado, cabeza en el piso);
piernas cruzadas del crunch codo a rodilla (espejado). python3 d3_198.py h [foto d...]"""
import sys,os,numpy as np,cv2
from PIL import Image
from d3_lib import *
import d3_lib; d3_lib.WO=560
import musculo,orilla
from pose import ciclo

G=(1.06,6.,4.)                       # coordenadas 560 -> cuadro final
def g(p):return np.array(p,float)*G[0]+(G[1],G[2])
def gl(P):return [tuple(g(p)) for p in P]
def nativa(src,i,espejo,M):
    """carga a resolución nativa y la lleva al cuadro final con M (2x3 desde coordenadas 560)."""
    im=Image.open(f'g/{src}.webp');im.seek(i);f=np.array(im.convert('RGBA'))
    k=560/f.shape[1]
    A=np.array([[k,0,0],[0,k,0],[0,0,1]],float)
    if espejo:A=np.array([[-1,0,560],[0,1,0],[0,0,1]],float)@A
    A=(np.vstack([M,[0,0,1]])@A)[:2]
    p=pre(f)
    return cv2.warpAffine(p,A.astype(np.float32),(W,H),flags=cv2.INTER_AREA if np.hypot(*A[:,0])<.8 else cv2.INTER_CUBIC).clip(0,255).astype(np.float32)
def Z(px,k,y0):return [(a/k,y0+b/k) for a,b in px]

# ---- hombre ----
S112=.92;H112=np.array((280.,410.));HIP=np.array((262.,432.))
def m112(P):return [tuple(HIP+S112*(np.array(p,float)-H112)) for p in P]
CRUZ=m112(Z([(560,545),(536,420),(528,340),(530,290),(560,252),(610,240),(680,254),(760,272),(850,286),(888,286),(893,268),(940,262),(1000,238),(1058,214),(1082,230),(1076,280),(1040,332),(1000,372),(962,422),(922,432),(895,402),(866,372),(868,356),(790,370),(700,382),(678,374),(720,420),(752,470),(770,540),(745,600),(690,620),(620,600)],2.5,170))
LEJOS=m112(Z([(668,520),(742,452),(790,428),(840,402),(872,385),(930,420),(958,372),(990,366),(1032,402),(1072,462),(1132,560),(1172,618),(1192,628),(1215,640),(1262,678),(1340,708),(1352,732),(1338,762),(1280,772),(1180,762),(1102,752),(1094,720),(1108,664),(1128,648),(1072,600),(1000,540),(962,482),(940,512),(892,582),(850,620),(790,660),(720,650),(660,590)],2.5,170))
SHORT=m112(Z([(570,520),(640,480),(720,500),(790,560),(830,620),(800,668),(700,732),(640,738),(590,722),(568,660)],2.5,170))
TORSO=Z([(15,570),(28,515),(85,418),(130,398),(182,408),(186,440),(232,448),(300,430),(335,452),(400,492),(412,540),(430,558),(480,505),(560,442),(640,408),(700,420),(735,448),(800,500),(880,520),(960,540),(975,640),(975,800),(930,825),(800,845),(600,852),(450,850),(350,830),(300,772),(270,722),(200,702),(100,702),(40,645)],4.5,290)
BRAZO=Z([(300,680),(330,645),(420,600),(520,558),(640,500),(720,430),(800,372),(842,300),(866,232),(888,160),(925,108),(948,128),(928,192),(985,142),(1055,122),(1070,148),(1098,150),(1114,186),(1096,214),(1104,236),(1042,268),(1012,312),(952,332),(925,398),(876,478),(806,560),(722,642),(642,702),(560,760),(480,802),(410,804),(345,782),(308,730)],4.5,290)
# articulaciones (coordenadas 560, ya en el sistema del tronco)
def j112(p):return HIP+S112*(np.array(p,float)-H112)
Kf0=j112((392,338));Af0=j112((462,448))                        # pierna de apoyo (lejana)
Kc0=j112((229,289));Ac0=j112((360,316))                        # pierna cruzada (cercana)
Sh=np.array((80.,449.));El=np.array((138.,433.));Wr=np.array((204.,359.));Gr=np.array((226.,342.))

def neutro(z):
    """quita el rojo oscuro que la fuente traía sobre la tela."""
    f=des(z).astype(np.float32);r,gg,b=f[...,0],f[...,1],f[...,2]
    m=((r>28)&(gg<.42*r)).astype(np.float32);m=np.clip(cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)),(0,0),.8),0,1)[...,None]
    gris=np.minimum(gg,30)[...,None]*[1.,1.,1.]
    f[...,:3]=f[...,:3]*(1-m)+gris*m
    return pre(f).astype(np.float32)

def sinpuas(c,k=11):
    a=(c[...,3]>60).astype(np.uint8)
    o=cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    o=cv2.GaussianBlur(cv2.dilate(o,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.8)
    return (c*np.clip(o,0,1)[...,None]).astype(np.float32)

# glúteo del banco (puente de glúteo, cuadro 12): se toma la mancha roja con sus fibras
def parche():
    f=cargar('puente-de-gluteo-bodyweight',12).astype(np.float32)
    r,gg=f[...,0],f[...,1]
    red=np.clip((r-gg-60)/110,0,1)*np.clip((.45*r-gg)/(.2*r+1),0,1)*(f[...,3]/255.)
    n,lab,st,cen=cv2.connectedComponentsWithStats((red>.35).astype(np.uint8))
    k=1+np.argmax(st[1:,4]);c=cen[k]
    zona=cv2.GaussianBlur(cv2.dilate((lab==k).astype(np.uint8),np.ones((13,13),np.uint8)).astype(np.float32),(0,0),4)
    m=np.clip(red*1.15,0,1)*zona
    return f[...,:3]*m[...,None],m,c

def prepara():
    F273=nativa('estiramiento-dinamico-isquiotibiales',0,False,np.float32([[G[0],0,G[1]],[0,G[0],G[2]]]))
    k=S112*G[0];t=g(HIP-S112*H112)
    F112=nativa('crunch-codo-a-rodilla',0,True,np.float32([[k,0,t[0]],[0,k,t[1]]]))
    P=lambda im,z,b=.8:(im*poli(gl(z),b)[...,None]).astype(np.float32)
    # tronco sin brazo: se rellena lo que el brazo tapaba
    br=poli(gl(BRAZO),.6);tor=poli(gl(TORSO),.8)
    f8=des(F273).astype(int);rojo=((f8[...,0]-f8[...,1]>70)&(f8[...,0]>110)).astype(np.uint8);rojo=cv2.GaussianBlur(cv2.dilate(rojo,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)
    d=des(F273);hueco=((cv2.dilate((br>.3).astype(np.uint8),np.ones((5,5),np.uint8))>0)&(tor>.3)).astype(np.uint8)
    rgb=cv2.inpaint(d[...,:3].copy(),hueco,5,cv2.INPAINT_TELEA)
    a=d[...,3].copy().astype(np.float32);a[hueco>0]=255
    T=np.dstack([rgb*(a[...,None]/255.),a]).astype(np.float32)
    T=(T*tor[...,None]).astype(np.float32)
    bd=des(F273);q=((rojo>.3)&(bd[...,3]>0)).astype(np.uint8);bd[...,:3]=cv2.inpaint(bd[...,:3].copy(),q,3,cv2.INPAINT_TELEA);F273_b=pre(bd).astype(np.float32)
    lj=des(P(F112,LEJOS));kx,ky=g(Kf0)
    L_=lj[...,:3]@np.array([.3,.59,.11])
    q=((np.hypot(X-kx,Y-ky)<36)&(L_<75)&(lj[...,3]>10)).astype(np.uint8);q=cv2.dilate(q,np.ones((3,3),np.uint8))
    lj[...,:3]=cv2.inpaint(np.ascontiguousarray(lj[...,:3]),q,4,cv2.INPAINT_TELEA)
    sinrojo=lambda z:neutro(z)
    CAP=dict(torso=T,lejos=sinrojo(pre(lj).astype(np.float32)),short=sinrojo(P(F112,SHORT)),brazo=(F273_b*br[...,None]).astype(np.float32),cruz=sinrojo(P(F112,CRUZ)))
    M=dict(brazo=Malla(CAP['brazo']),lejos=parte(CAP['lejos'],HIP,Kf0,Af0,23,13),cruz=parte(CAP['cruz'],HIP,Kc0,Ac0,25,13))
    M['torso']=CAP['torso'];M['short']=CAP['short'];M['parche']=parche()
    return M

def tres(V,P0,P1,pie_rigido=True,sa=16,sb=10):
    """huesos hip-rodilla-tobillo + pie rígido. P0/P1 = [cadera,rodilla,tobillo] reposo y destino."""
    s,_=arco(V,P0);l1=np.linalg.norm(P0[1]-P0[0]);l2=np.linalg.norm(P0[2]-P0[1])
    w2=suav((s-l1+sa)/(2*sa));w3=suav((s-(l1+l2)+sb)/(2*sb));w2=w2*(1-w3);w1=1-w2-w3
    M1=seg(P0[0],P0[1],P1[0],P1[1]);M2=seg(P0[1],P0[2],P1[1],P1[2])
    u=P0[2]-P0[1];v=P1[2]-P1[1];an=np.degrees(np.arctan2(v[1],v[0])-np.arctan2(u[1],u[0]))
    M3=np.column_stack([R(an),P1[2]-R(an)@P0[2]])
    return ap(M1,V)*w1[:,None]+ap(M2,V)*w2[:,None]+ap(M3,V)*w3[:,None]

def parte(capa,H0,K0,A0,rk,ra):
    """muslo / pierna / pie rígidos, con un disco repetido en cada articulación."""
    H0,K0,A0=g(H0),g(K0),g(A0)
    u1=(K0-H0)/np.linalg.norm(K0-H0);u2=(A0-K0)/np.linalg.norm(A0-K0)
    n=u1+u2;n/=np.linalg.norm(n)                          # corte por la bisectriz de la rodilla
    lado=(X-K0[0])*n[0]+(Y-K0[1])*n[1]
    disco=np.clip((rk*G[0]-np.hypot(X-K0[0],Y-K0[1]))/7+.5,0,1)
    mus=np.maximum(np.clip(.8-lado,0,1),disco)
    pier=np.maximum(np.clip(lado+.8,0,1),disco)
    s2=(X-A0[0])*u2[0]+(Y-A0[1])*u2[1]
    dp=np.clip(ra*G[0]-np.hypot(X-A0[0],Y-A0[1])+.5,0,1)
    d_=des(capa);L_=d_[...,:3]@np.array([.3,.59,.11])
    zz=((L_<45)&(np.hypot(X-A0[0],Y-A0[1])<55)&(d_[...,3]>60)).astype(np.uint8)
    zz=cv2.morphologyEx(zz,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    zap=cv2.GaussianBlur(cv2.dilate(zz,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)
    pie=np.maximum(np.maximum(np.clip(s2+.8,0,1),dp),zap)*(lado>0)
    pier=pier*np.maximum(np.clip(.8-s2,0,1),dp)*np.maximum(1-zap,dp)
    mus=mus*np.where(s2>-6,0,1)
    return [Malla((capa*m[...,None]).astype(np.float32)) for m in (mus,pier,pie)]

def pone(M3,H0,K0,A0,H1,K1,A1,fa=0.):
    H0,K0,A0,H1,K1,A1=g(H0),g(K0),g(A0),g(H1),g(K1),g(A1)
    Mm=seg(H0,K0,H1,K1);Mp=seg(K0,A0,K1,A1)
    u=A0-K0;v=A1-K1;an=np.degrees(np.arctan2(v[1],v[0])-np.arctan2(u[1],u[0]))
    Mf=np.column_stack([R(an+fa),A1-R(an+fa)@A0])
    mus,pier,pie=[m.pinta(ap(X_,m.V)) for m,X_ in zip(M3,(Mm,Mp,Mf))]
    return sobre(pie,sobre(pier,mus)).astype(np.float32)

TH0,TH1=47.,108.                     # muslo de apoyo: pie en el piso -> rodilla al pecho
def metas(d):
    th=np.radians(TH0+(TH1-TH0)*d)
    u=np.array((np.cos(th),-np.sin(th)));n=np.array((np.sin(th),np.cos(th)))
    Lf=148.;K=HIP+Lf*u
    bend=np.radians(-80+85*d)
    A=K+132*np.array((np.cos(bend),-np.sin(bend)))
    Ac=HIP+.90*Lf*u-36*n
    Kc=np.array((180.,332.))*(1-d)+np.array((126.,388.))*d
    grip=HIP+(.52+.22*d)*Lf*u+np.array((3.,0.))
    Sh1=Sh+np.array((10.,-3.))*(1-d)
    return K,A,Kc,Ac,grip,Sh1

def cuadro(M,d,v):
    K,A,Kc,Ac,grip,Sh1=metas(d)
    lej=pone(M['lejos'],HIP,Kf0,Af0,HIP,K,A,-30*(1-d))
    cru=pone(M['cruz'],HIP,Kc0,Ac0,HIP,Kc,Ac)
    kx,ky=g(Kc);dd=des(cru);L_=dd[...,:3]@np.array([.3,.59,.11])
    am=(dd[...,3]>60).astype(np.uint8);borde=(am>0)&(cv2.erode(am,np.ones((9,9),np.uint8))==0)
    q=(borde&(L_<52)&(np.hypot(X-kx,Y-ky)<60)).astype(np.float32)
    q=cv2.GaussianBlur(cv2.dilate(q,np.ones((3,3),np.uint8)),(0,0),.7)
    cru=sinpuas((cru*(1-np.clip(q,0,1))[...,None]).astype(np.float32),9)
    # contorno de la rodilla liso
    a0=cru[...,3]/255;liso=np.clip((cv2.GaussianBlur(a0,(0,0),2.4)-.5)*3.2+.5,0,1)
    zona=suav((66-np.hypot(X-kx,Y-ky))/10)
    f_=1-zona*(1-np.clip(liso/np.maximum(a0,1e-3),0,1));cru=(cru*f_[...,None]).astype(np.float32)
    # brazo: hombro-codo-muñeca + mano rígida que sigue al agarre
    W1=grip+(Wr-Gr)
    l1=np.linalg.norm(El-Sh);l2=np.linalg.norm(Wr-El);f=max(1.,np.linalg.norm(W1-Sh1)/((l1+l2)*.998))
    E=ik(Sh1,W1,l1*f,l2*f,1)
    Vb=M['brazo'].V;s,_=arco(Vb,[g(Sh),g(El),g(Wr)]);L1=l1*G[0];L2=l2*G[0]
    wh=suav((s-(L1+L2)+10)/20);wf=suav((s-L1+18)/36)*(1-wh);wt=1-suav((s-4)/44);wu=np.clip(1-wh-wf-wt,0,1);tt=wt+wu+wf+wh
    ang=-6*(1-d)*1.0+(d-1)*14
    Mh=np.column_stack([R(-ang),g(W1)-R(-ang)@g(Wr)])
    D=(Vb*wt[:,None]+ap(seg(g(Sh),g(El),g(Sh1),g(E)),Vb)*wu[:,None]+ap(seg(g(El),g(Wr),g(E),g(W1)),Vb)*wf[:,None]+ap(Mh,Vb)*wh[:,None])/tt[:,None]
    bra=M['brazo'].pinta(D)
    a_=np.maximum(lej[...,3],1e-3);lej=(lej*(np.clip((a_-70)*1.4,0,a_)/a_)[...,None]).astype(np.float32)   # sin velo gris
    # glúteo de la pierna cruzada, bajo la tela
    sh=M['short']
    lej=lej.copy();lej[...,:3]*=.90
    lej=alisar(lej);cru=alisar(cru);sh=alisar(sh,4.0)
    o=M['torso']
    for capa in (lej,sh,bra):o=sobre(capa,o).astype(np.float32)
    o=sobre(cru,o).astype(np.float32)
    return rojo(M,o,cru,sh,d,v),(lej,sh,bra,cru)

def alisar(c,s=2.0):
    a0=c[...,3]/255;liso=np.clip((cv2.GaussianBlur(a0,(0,0),s)-.5)*3+.5,0,1)
    return (c*np.clip(liso/np.maximum(a0,1e-3),0,1)[...,None]).astype(np.float32)

def rojo(M,o,cru,sh,d,v):
    prgb,pm,c=M['parche']
    cx,cy=GL[0]-4*d,GL[1]-1*d;ang=20+6*d;k=GL[2]
    A=np.column_stack([R(ang)*k,np.array((cx,cy))-R(ang)*k@c]).astype(np.float32)
    rgb=cv2.warpAffine(prgb,A,(W,H),flags=cv2.INTER_LINEAR);m=cv2.warpAffine(pm,A,(W,H),flags=cv2.INTER_LINEAR)
    al=np.maximum(o[...,3:],1e-3);base=o[...,:3]/al*255
    L_=cv2.GaussianBlur((base@np.array([.3,.59,.11],np.float32)).astype(np.float32),(0,0),.8)
    tela=np.clip((80-L_)/25,0,1)                                   # solo sobre la tela negra
    cubre=np.clip((np.maximum(cru[...,3],sh[...,3])-40)/180,0,1)
    w=np.clip(m*tela*cubre*(.50+.50*v),0,1)[...,None]
    col=rgb/np.maximum(m,1e-3)[...,None]
    pliegue=np.clip(.90+(L_-22)/90,.82,1.18)[...,None]               # pliegues de la tela
    base=base*(1-w)+np.clip(col*pliegue,0,255)*w
    o=o.copy();o[...,:3]=base*o[...,3:]/255
    return o

GL=(287.,484.,.92)                       # centro y escala del glúteo (cuadro final)

MOV=np.float32([[1,0,22],[0,1,-24]])      # centrado como las acostadas del banco
def fin(o):
    o=cv2.warpAffine(o,MOV,(W,H),flags=cv2.INTER_LINEAR);o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    return orilla.orilla(des(o))

def capas(d,pref):
    M=prepara();o,L=cuadro(M,d,.5)
    for n,c in zip(('lej','short','bra','cru'),L):
        Image.fromarray(des(c)).save(f'v/{pref}_{n}.png')

def plan(i,n):
    d=ciclo(i,n,(0,0),(.05,0),(.40,1),(.74,1),(.995,0))
    res=np.sin(2*np.pi*(i/n-.40)/.34) if .40<i/n<.74 else 0.
    return float(np.clip(d-.035*res,0,1)),float(np.clip(d,0,1))

def animar(sal='rR/estiramiento-de-gluteo-en-figura-4.webp',n=108):
    M=prepara()
    F=[fin(cuadro(M,*plan(i,n))[0]) for i in range(n)]
    guardar(F,sal)

def fotos(ds,pref):
    M=prepara()
    for k,d in enumerate(ds):Image.fromarray(fin(cuadro(M,d,d)[0])).save(f'v/{pref}_{k}.png')
