"""205 libro abierto (hombre): el pecho rueda sobre su eje (como un cilindro) siguiendo el brazo; el hombro viaja al lado de la espalda.
python3 c4_libro.py [foto]"""
import sys,os,time,hashlib
from PIL import Image
foto=len(sys.argv)>1
sys.argv=['x','h']
exec(open('b5_205.py').read().split("if __name__")[0])
TOP=[(240,394),(300,390),(340,384),(362,381),(385,384),(400,388),(418,390),(428,398),(436,404),(448,404)]
BOT=[(240,449),(300,457),(340,461),(375,461),(395,456),(408,450),(420,442),(429,434),(436,426),(448,424)]
xs=np.arange(W,dtype=np.float32)
YT=np.interp(xs,*zip(*TOP)).astype(np.float32)[None,:];YB=np.interp(xs,*zip(*BOT)).astype(np.float32)[None,:]
def suav(x):x=np.clip(x,0,1);return x*x*(3-2*x)
PESO=(suav((X-282)/55)*(1-suav((X-418)/24))).astype(np.float32)   # la pelvis no gira
AMAX=np.radians(84)
from scipy import ndimage as nd
ZT=((Y>YT+2.5)&(Y<YB-2.5)&(X>236)&(X<448))
def lleno(p,zona,lum_min=42):
    """color sin premultiplicar en toda la zona: lo que no es piel firme toma el de la piel más cercana."""
    a=p[...,3];rgb=p[...,:3]*255/np.maximum(a,1)[...,None]
    bueno=(a>240)&zona&((rgb@np.array([.3,.59,.11],np.float32))>lum_min)
    _,(iy,ix)=nd.distance_transform_edt(~bueno,return_indices=True)
    o=rgb[iy,ix];o=np.where(bueno[...,None],rgb,cv2.GaussianBlur(o.astype(np.float32),(0,0),2.5))
    return o.astype(np.float32)
def frente():
    """pecho y abdomen de frente (círculos de hombros, cuadro 22) acostados con la cabeza a la derecha."""
    f=carga('circulos-de-hombros-y-brazos',22)
    r_,g_,b_=[f[...,i].astype(np.float32) for i in range(3)]
    rojo=((r_-g_>62)&(r_>105)&(g_<85)).astype(np.uint8)
    rojo=cv2.dilate(rojo*((((Y<215)&(Y>140)&((X<232)|(X>285)))|((Y<195)&(Y>125))).astype(np.uint8)),np.ones((9,9)))
    f[...,:3]=cv2.inpaint(f[...,:3].copy(),rojo,6,cv2.INPAINT_TELEA)
    P=[(238,150),(262,150),(270,162),(298,166),(316,172),(322,188),(312,205),(305,230),(298,260),(293,290),(294,314),(216,320),(214,290),(213,260),(206,230),(199,212),(196,190),(194,176),(202,165),(228,163),(236,158)]
    p=pre(f).astype(np.float32)*poli(P,.8)[...,None]
    # (x,y) de la fuente -> pantalla: cabeza a la derecha
    M=np.float32([[0,-.885,430+.885*160],[.81,0,420-.81*250]])
    w=warp(p,M)
    zona=(cv2.erode((w[...,3]>240).astype(np.uint8),np.ones((3,3)))>0)&(X<419)
    return lleno(w,zona,30)
FR=frente()
def rueda(p,r):
    """p premultiplicada; r 0..1 cuánto ha abierto: el tronco gira sobre su eje y va mostrando el frente."""
    if r<=1e-3:return p
    yc=(YT+YB)/2;R=(YB-YT)/2
    th=np.arcsin(np.clip((yc-Y)/R,-1,1));ts=th+AMAX*r*PESO
    lado_y=np.clip(yc-R*np.sin(np.minimum(ts,np.radians(80))),YT+3,YB-3).astype(np.float32)
    base=lleno(p,ZT)
    # el pezón de la vista de lado se apaga al rodar (el de frente toma su lugar)
    pz=np.zeros((H,W),np.uint8);cv2.circle(pz,(364,406),6,255,-1)
    sin_pz=cv2.inpaint(base.clip(0,255).astype(np.uint8),pz,5,cv2.INPAINT_TELEA).astype(np.float32)
    q=(suav((r-.15)/.35)*poli([(357,399),(371,399),(371,413),(357,413)],1.2))[...,None]
    base=(base*(1-q)+sin_pz*q).astype(np.float32)
    lado=cv2.remap(base,X,lado_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    fr_y=(yc+R*np.cos(np.clip(ts,0,np.pi))-R*np.sin(np.radians(6))*r).astype(np.float32)
    fr=cv2.remap(FR,X,fr_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    m=suav((np.degrees(ts)-32)/36)*suav((X-296)/34)*suav((434-X)/14)*suav((r-.08)/.5)
    g=lado*(1-m[...,None])+fr*m[...,None]
    a=p[...,3]
    dentro=(np.clip(Y-YT+.5,0,3)/3*np.clip(YB-Y+1,0,3)/3*suav((X-283)/22)*suav((440-X)/10)*suav(r*6)).astype(np.float32)[...,None]
    rgb=p[...,:3]*255/np.maximum(a,1)[...,None]
    o=rgb*(1-dentro)+g*dentro
    # sin el brazo de arriba queda una muesca junto al hombro lejano: se rellena con el tronco
    mu=poli([(382,381),(394,383),(408,385),(420,388),(424,402),(384,402)],.8)*suav(r*3)
    nuevo=np.clip(mu*255-a,0,255)
    o=(o*a[...,None]+g*nuevo[...,None])/np.maximum(a+nuevo,1)[...,None];a=a+nuevo
    return np.dstack([o*a[...,None]/255,a]).astype(np.float32)
def donde(P,r):
    """a dónde llega en pantalla el punto P del tronco."""
    x,y=P;xi=int(round(x));yt,yb=YT[0,xi],YB[0,xi];yc=(yt+yb)/2;R=(yb-yt)/2
    th=np.arcsin(np.clip((yc-y)/R,-1,1))-AMAX*r*PESO[int(round(y)),xi]
    return np.array((x,yc-R*np.sin(np.clip(th,-1.45,1.45))),float)
def al_frente(P):return [(430-.885*(y-160),420+.81*(x-250)) for x,y in P]
PECS=[al_frente([(253,184),(270,178),(292,183),(306,196),(301,214),(286,225),(264,227),(252,214)]),al_frente([(243,185),(228,180),(212,188),(203,200),(206,214),(220,224),(238,226),(245,212)])]
def _hombro():
    P=al_frente([(288,168),(300,165),(315,171),(323,186),(316,201),(303,204),(291,196),(284,180)])
    return (np.dstack([FR*poli(P,1.3)[...,None],255*poli(P,1.3)]).astype(np.float32)*1),np.array(P,float).mean(0)
HOMBRO,HC=_hombro();HOMBRO[...,:3]=HOMBRO[...,:3]*HOMBRO[...,3:]/np.maximum(HOMBRO[...,3:],1)
CAB=[(414,330),(490,330),(490,402),(452,404),(436,396),(424,384),(414,372)]
def cuadro_(c,k,phi,v,br,dy=-24):
    h=float(np.sin(np.radians(phi)));r=float(suav(phi/165.))
    cuerpo=k['cuerpo']
    mc=poli(CAB,1.2)[...,None]
    cab=cuerpo*mc;tronco=rueda(cuerpo,r)
    lado=sum(poli(P,3.2) for P in c['rojos'])
    pechos=sum(poli(P,2.6) for P in PECS)
    tronco=enciende(tronco,np.clip(lado*(1-r)+pechos*r,0,1),k['fib'],v,.85-.25*r)
    # la cabeza sigue al brazo: se inclina unos grados desde el cuello
    tronco=tronco*(1-poli(CAB,2.2)[...,None]*np.clip((436-Y)/1,0,1)[...,None]*np.clip((396-Y)/8,0,1)[...,None])
    cab=rota(cab,(440,398),-9*r,(0,2.5*r))
    tronco=sobre(cab,tronco).astype(np.float32)
    J=np.array(c['J'],float);dJ=donde(J,r)-J
    arr=mov(brazo(c,k,phi),tuple(dJ))
    # la raíz borrosa del brazo se recorta redonda cuando ya cuelga
    w_=float(suav((r-.45)/.3))
    if w_>0:
        J2=J+dJ
        corte=suav((X-J2[0]-9)/4)*suav((J2[1]+15-Y)/5)
        arr=(arr*(1-w_*corte)[...,None]).astype(np.float32)
    # el hombro de frente viaja con el arranque del brazo
    bola=rota(HOMBRO,HC,0,tuple(J+dJ+np.array((0.,-1.))-HC))*suav((r-.35)/.5)
    arr=sobre(arr,bola.astype(np.float32)).astype(np.float32)
    so=cv2.GaussianBlur(mov(arr,(5+12*h,7+14*h))[...,3],(0,0),3+6*h)/255*(.34-.12*h)
    fig=tronco.copy();fig[...,:3]*=(1-so*(fig[...,3]/255))[...,None]
    o=junta(fig,arr)
    o=mov(o,(0,dy-br*.55))
    o=o.copy();o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    r_=fin(o)
    mat,m=colchoneta(dy)
    e=1.08;G=[[e,0,(1-e)*278],[0,e,(1-e)*382]]
    s1=sombra(warp(mov(tronco,(0,dy)),G)[...,3],(8,11),6,.42)
    s2=sombra(warp(mov(arr,(0,dy)),G)[...,3],(8+34*h,11+38*h),4+9*h,.42-.16*h)
    for s in (s1,s2):mat=mat.copy();mat[...,:3]*=(1-s[...,3]/255*m)[...,None]
    fg=warp(pre(r_).astype(np.float32),G);fg[...,:3]=np.minimum(fg[...,:3],fg[...,3:])
    z=junta(mat,fg)
    return des(z)
c,k=prepara('h');n=120
k['cuerpo']=(k['cuerpo']*(1-poli([(396,296),(424,296),(424,350),(419,366),(414,370),(396,370)],.6))[...,None]).astype(np.float32)
if foto:
    for j,p in enumerate((0,45,90,135,176)):
        Image.fromarray(cuadro_(c,k,p,.35+.6*p/176,0)).save(f'v/c4_libro_{j}.png')
else:
    t0=time.time();ver=hashlib.md5(open('c4_libro.py','rb').read()).hexdigest()[:8];rutas=[]
    os.makedirs('v/c4_tmp',exist_ok=True)
    for i in range(n):
        ruta=f'v/c4_tmp/libro_{ver}_{i}.npy';rutas.append(ruta)
        if os.path.exists(ruta):continue
        if time.time()-t0>42:print('falta, correr otra vez',i);sys.exit()
        u=float(ciclo(i,n,(0,0),(.09,0),(.45,1),(.64,1),(.95,0)))
        resp=np.sin(2*np.pi*3*i/n)
        phi=172*u+2.2*resp*u+.6*np.sin(2*np.pi*4*i/n)*(1-u)
        np.save(ruta,cuadro_(c,k,phi,float(min(1,.36+.6*u+.03*resp)),resp))
    if time.time()-t0>25:print('cuadros listos, correr otra vez');sys.exit()
    guardar(np.stack([np.load(r) for r in rutas]),[42,42,41]*(n//3),'rN/libro-abierto.webp',90);print('ok')
