"""174 flexión lateral en banco 45 (mujer): banco de hiperextension-mujer + cuerpo de jumping-jack-mujer."""
import sys,numpy as np,cv2
from PIL import Image
from musculo import mascara,fibras
from orilla import orilla
def pm(a):
    o=a.astype(np.float32);o[...,:3]*=o[...,3:]/255.;return o
def rgba(o):
    al=o[...,3];return np.dstack([np.clip(o[...,:3]*255/np.maximum(al,1)[...,None],0,255),np.clip(al,0,255)]).round().astype(np.uint8)
def sobre(a,b):return a+b*(1-a[...,3:]/255.)
def poli(pts,forma=(752,560),suave=1.0):
    m=np.zeros(forma,np.float32);cv2.fillPoly(m,[np.round(np.float32(pts)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),suave) if suave else m
def lee(n,i,tam=True):
    im=Image.open(f'g/{n}.webp');im.seek(i);im=im.convert('RGBA')
    if im.size!=(560,752):im=im.resize((560,752),Image.LANCZOS)
    return np.array(im)
J0=orilla(lee('jumping-jack-mujer',0));J4=orilla(lee('jumping-jack-mujer',42))
def sin_logo(img,cx,cy,r=13):
    z=np.zeros((752,560),np.uint8);cv2.circle(z,(cx,cy),r,1,-1)
    m=((z>0)&(img[...,:3].mean(2)>62)&(img[...,3]>200)&((img[...,:3].max(2).astype(int)-img[...,:3].min(2))<45)).astype(np.uint8)
    m=cv2.dilate(m,np.ones((5,5),np.uint8));o=img.copy();o[...,:3]=cv2.inpaint(img[...,:3].copy(),m,4,cv2.INPAINT_TELEA);print('logo',int(m.sum()));return o
J0=sin_logo(J0,238,255);J4=sin_logo(J4,230,367)
def axila(a,cx,cy,r=30):
    """suaviza el escalón entre el brazo y el costado."""
    yy,xx=np.mgrid[:752,:560];z=np.hypot(xx-cx,yy-cy)<r
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25));al=a[...,3]
    nuevo=cv2.GaussianBlur(cv2.morphologyEx(cv2.morphologyEx(al,cv2.MORPH_CLOSE,k),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))),(0,0),1.0)
    n=np.where(z,nuevo,al)
    col=np.clip(a[...,:3]*255/np.maximum(al,1)[...,None],0,255).astype(np.uint8)
    fill=cv2.inpaint(col,(al<235).astype(np.uint8),6,cv2.INPAINT_TELEA)
    col=np.where((z&(al<235))[...,None],fill,col)
    return np.dstack([col*(n/255.)[...,None],n]).astype(np.float32)
def capa(img,pts,s=1.0):return pm(img)*poli(pts,suave=s)[...,None]
# --- piernas juntas (cuadro 42 bajado hasta el ombligo del cuadro 0)
y,x=np.mgrid[:752,:560]
P=pm(J4)*((x>=190)&(x<=372))[...,None]
P=cv2.warpAffine(P,np.float32([[1,0,-3],[0,1,15]]),(560,752),flags=cv2.INTER_LINEAR)
corte=cv2.GaussianBlur(((y>=350+((x-278)/60.)**2*-7)).astype(np.float32),(0,0),1.0)
P*=corte[...,None]
# --- tronco (cuadro 0) con la cabeza, sin brazos
T=capa(J0,[(249,112),(280,108),(308,113),(313,150),(311,178),(306,196),(306,210),(318,216),(330,226),(333,244),(329,258),(322,272),(317,300),(321,330),(326,348),(332,368),(226,368),(232,348),(238,330),(241,300),(236,272),(229,258),(224,244),(227,226),(239,216),(252,210),(251,196),(246,178),(246,150)])
# --- brazos: piezas rígidas
def sin_tira(a,zona):
    """quita del arranque del brazo los restos negros del top."""
    al=np.maximum(a[...,3],1);L=(a[...,:3]/al[...,None])@[.3,.59,.11]
    m=cv2.dilate(((L<.3)&(a[...,3]>20)&zona).astype(np.uint8),np.ones((5,5),np.uint8))>0
    a=a.copy();a[m]=0;return a
BI=capa(J0,[(252,213),(232,210),(212,216),(190,221),(150,222),(138,230),(138,244),(152,251),(190,256),(214,262),(232,264),(244,250),(254,232)])
AI=capa(J0,[(162,222),(150,222),(100,222),(62,224),(45,212),(20,205),(0,210),(0,240),(30,246),(62,243),(100,248),(150,254),(165,246)])
BD=capa(J0,[(308,213),(328,210),(346,216),(370,222),(410,225),(422,234),(421,248),(408,254),(370,257),(346,262),(328,264),(316,250),(306,232)])
AD=capa(J0,[(398,225),(410,224),(460,226),(495,226),(515,214),(548,208),(559,214),(559,240),(530,246),(495,246),(460,250),(410,257),(396,249)])
BI=sin_tira(BI,x>214);BD=sin_tira(BD,x<344)
def pieza(tex,p0,p1,q0,q1,ancho=1.0):
    p0,p1,q0,q1=map(np.float32,(p0,p1,q0,q1))
    def normal(a,b):
        d=(b-a)/np.linalg.norm(b-a);n=np.float32((-d[1],d[0]));return n if n[1]<0 else -n
    M=cv2.getAffineTransform(np.float32([p0,p1,p0+normal(p0,p1)*30]),np.float32([q0,q1,q0+normal(q0,q1)*30*ancho]))
    return cv2.warpAffine(tex,M,(560,752),flags=cv2.INTER_LINEAR)
SI,SD=(240,234),(318,234);EI,ED=(170,184),(388,184);WI,WD=(236,160),(322,160)
def capsula(a,p0,p1,r=21.5):
    """recorta el arranque del brazo para que no asomen aletas en la axila."""
    yy,xx=np.mgrid[:752,:560].astype(np.float32);p0=np.float32(p0);d=np.float32(p1)-p0
    t=np.clip(((xx-p0[0])*d[0]+(yy-p0[1])*d[1])/(d@d),0,1)
    q=np.hypot(xx-p0[0]-t*d[0],yy-p0[1]-t*d[1]);rad=r-3.5*np.clip(1-t/.25,0,1)
    m=np.clip(rad-q+.5,0,1);m=np.where(t>.6,1,m)
    return a*m[...,None]
def brazos():
    atras=sobre(pieza(AI,(152,237),(64,234),EI,WI),pieza(AD,(408,240),(495,236),ED,WD))
    delante=sobre(capsula(pieza(BI,(240,234),(152,237),SI,EI),SI,EI),capsula(pieza(BD,(318,234),(408,240),SD,ED),SD,ED))
    return atras,delante
# --- músculo: oblicuos (el de arriba es el que trabaja) y recto
def rojo(a,v):
    al=np.maximum(a[...,3],1);rgb=a[...,:3]/al[...,None];L=rgb@[.3,.59,.11]
    piel=((L>.2)&(rgb[...,0]-rgb[...,2]>.07)&(a[...,3]>190)).astype(np.float32)
    B=cv2.GaussianBlur((L*piel).astype(np.float32),(0,0),5)/np.maximum(cv2.GaussianBlur(piel,(0,0),5),1e-3)
    oi=mascara((752,560),[(240,297),(253,300),(259,314),(263,332),(268,348),(258,352),(245,344),(239,328),(241,312)],2.0)
    od=mascara((752,560),[(318,297),(306,300),(300,314),(296,332),(291,348),(301,352),(313,344),(320,328),(318,312)],2.0)
    ab=mascara((752,560),[(262,299),(279,297),(297,299),(297,322),(292,340),(284,350),(274,350),(266,340),(261,322)],2.0)
    surco=np.zeros((752,560),np.float32)
    cv2.line(surco,(279,299),(279,346),1.,2,cv2.LINE_AA)
    for yy in (314,330):cv2.polylines(surco,[np.array([(267,yy+1),(274,yy-1),(279,yy),(284,yy-1),(291,yy+1)])],False,.6,1,cv2.LINE_AA)
    surco=cv2.GaussianBlur(surco,(0,0),.9)
    md=np.median(L[((oi+ab)>.5)&(piel>0)])
    d=np.clip(L/np.maximum(B,.05),.65,1.35)**1.4*np.clip(B/md,.55,1.45)**.7
    f1=np.clip(fibras((752,560),58,7,1.0,9),-2,2);f2=np.clip(fibras((752,560),122,11,1.0,9),-2,2);f0=np.clip(fibras((752,560),90,5,1.0,8),-2,2)
    d*=(1-.46*surco)*(1+.022*f1*oi*(1-ab)+.022*f2*od*(1-ab));d=np.clip(d,.3,1.6)
    red=np.stack([.84*d**.72,.12*d**1.4,.12*d**1.4],-1)+np.clip(d-1.2,0,1)[...,None]*[.03,.1,.09]
    w=np.clip(np.maximum(np.maximum(oi*.96,od*.82),ab*.84)*v,0,1)*cv2.GaussianBlur(piel,(0,0),.8)
    out=a.copy();out[...,:3]=(rgb*(1-w[...,None])+np.clip(red,0,1)*w[...,None])*a[...,3:]
    return out.astype(np.float32)
# --- flexión en la cintura: giro suave alrededor del talle
C=np.float32((279,338))
def dobla(a,th,forma):
    """th>0: la cabeza cae hacia la derecha (en la figura parada)."""
    H,W=forma;yy,xx=np.mgrid[:H,:W].astype(np.float32);xx-=DX;yy-=DY
    sx,sy=xx.copy(),yy.copy();r=np.radians(th)
    for _ in range(4):
        t=np.clip((362-sy)/(362-296),0,1);t=t*t*(3-2*t);g=-r*t
        dx,dy=xx-C[0],yy-C[1];sx=C[0]+np.cos(g)*dx-np.sin(g)*dy;sy=C[1]+np.sin(g)*dx+np.cos(g)*dy
    return cv2.remap(a,sx,sy,cv2.INTER_LINEAR,borderValue=0)
DX,DY=150,120;GR=(900,1000)   # lienzo de trabajo de la figura parada
def lienzo(a):return cv2.warpAffine(a,np.float32([[1,0,DX],[0,1,DY]]),(GR[1],GR[0]))
def cuerpo(th,v):
    atras,delante=brazos()
    tr=rojo(T,v)
    arriba=sobre(delante,sobre(tr,atras))
    arriba=axila(axila(arriba,222,236),338,236)
    # la flexión se aplica sobre un lienzo más grande para no cortar codos
    yy,xx=np.mgrid[:GR[0],:GR[1]].astype(np.float32)
    ar=lienzo(arriba);X,Y=xx-DX,yy-DY;sx,sy=X.copy(),Y.copy();r=np.radians(th)
    for _ in range(5):
        t=np.clip((362-sy)/(362-294),0,1);t=t*t*(3-2*t);g=-r*t
        dx,dy=X-C[0],Y-C[1];sx=C[0]+np.cos(g)*dx-np.sin(g)*dy;sy=C[1]+np.sin(g)*dx+np.cos(g)*dy
    ar=cv2.remap(ar,(sx+DX).astype(np.float32),(sy+DY).astype(np.float32),cv2.INTER_LINEAR,borderValue=0)
    return sobre(lienzo(P),ar)
# --- banco
H0=orilla(lee('hiperextension-mujer',0))
def banco():
    a=H0.copy();c=a[...,:3].astype(int)
    piel=((c[...,0]-c[...,2])>24)&(c[...,0]>60)
    fuera=np.maximum(poli([(172,462),(190,440),(225,421),(250,400),(275,356),(299,335),(303,300),(326,272),(372,256),(560,0),(560,300),(455,270),(412,312),(392,341),(355,366),(331,394),(319,411),(305,420),(290,431),(270,446),(254,452),(231,461),(213,477),(190,492),(178,504),(166,516),(150,500),(160,478)],suave=0),
                     poli([(103,505),(130,497),(146,512),(166,505),(180,515),(174,530),(186,545),(170,560),(178,590),(169,607),(150,601),(124,576),(98,546),(96,524)],suave=0))
    cerca=cv2.dilate((fuera>.5).astype(np.uint8),np.ones((15,15),np.uint8))>0
    m=((~(cv2.dilate(piel.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&cerca))&(fuera<.5))
    m[:330]=False
    a[...,3][~m]=0
    n,l,st,_=cv2.connectedComponentsWithStats((a[...,3]>60).astype(np.uint8))
    for j in range(1,n):
        if st[j,4]<220:a[...,3][l==j]=0
    a[...,3][488:590,96:222]=0
    # la viga inclinada, que las piernas de la figura de origen tapaban: el mismo tubo de la barra del suelo
    tramo=capa(H0,[(196,592),(336,592),(336,622),(196,622)],.6)
    q0,q1=np.float32((163,601)),np.float32((338,417))
    d=(q1-q0)/np.linalg.norm(q1-q0);n=np.float32((-d[1],d[0]))
    M=cv2.getAffineTransform(np.float32([(198,607),(334,607),(198,637)]),np.float32([q0,q1,q0-n*31]))
    viga=cv2.warpAffine(tramo,M,(560,752),flags=cv2.INTER_LINEAR)
    o=sobre(pm(a),viga)
    # la plataforma de los pies, entera (la del origen quedaba mordida por el zapato)
    pl=np.zeros((752*3,560*3,4),np.uint8)
    cv2.fillPoly(pl,[np.int32(np.float32([(80,547),(93,531),(101,532),(188,603),(192,614),(175,640),(165,638),(81,558)])*3)],(27,26,28,255),cv2.LINE_AA)
    cv2.line(pl,(264,1641),(504,1884),(62,62,66,255),4,cv2.LINE_AA);cv2.line(pl,(285,1602),(555,1812),(48,48,52,255),3,cv2.LINE_AA)
    pl=pm(cv2.resize(pl,(560,752),interpolation=cv2.INTER_AREA))
    return sobre(pl,o)
def rodillo():
    return capa(H0,[(127,500),(140,491),(154,492),(163,500),(162,520),(150,536),(136,538),(125,528),(122,512)],.7)
BANCO=banco();ROD=rodillo()
# --- figura parada -> banco
PIE=np.float32((278,712));CAD=np.float32((279,390))
BPIE=np.float32((138,566));BCAD=np.float32((311,338))
def a_banco(o,forma):
    d=BCAD-BPIE;s=.93;d=d/np.linalg.norm(d);u=(CAD-PIE)/np.linalg.norm(CAD-PIE)
    ang=np.arctan2(d[1],d[0])-np.arctan2(u[1],u[0])
    R=s*np.float32([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    p=PIE+(DX,DY);t=BPIE-R@p
    M=np.float32(np.c_[R,t+np.float32((0,0))])
    return cv2.warpAffine(o,M,(forma[1],forma[0]),flags=cv2.INTER_LINEAR)
ANCHO=(800,760)
def escena(th,v):
    f=a_banco(cuerpo(th,v),ANCHO)
    b=np.zeros((*ANCHO,4),np.float32);b[:752,:560]=BANCO
    o=sobre(f,b)
    r=np.zeros((*ANCHO,4),np.float32);r[:752,:560]=ROD
    return sobre(r,o)
if __name__=='__main__':
    if sys.argv[1]=='prueba':
        ths=[float(t) for t in sys.argv[2].split(',')]
        o=Image.new('RGBA',(760*len(ths),800),(150,200,150,255))
        for k,t in enumerate(ths):o.alpha_composite(Image.fromarray(rgba(escena(t,1.0))),(760*k,0))
        o.convert('RGB').save('v/b2_t174p.jpg',quality=92)
    if sys.argv[1] in ('caja','todo'):
        from pose import ciclo
        from reparar import guardar
        n=96
        def th(i):return ciclo(i,n,(0,-7),(.10,-7),(.48,34),(.56,34),(.92,-7),(1,-7))
        def vi(i):return ciclo(i,n,(0,1.0),(.10,.96),(.48,.6),(.56,.66),(.86,1.0),(1,1.0))
        # encaje: todo lo que se mueve, dentro de 560x752 con margen
        u=np.zeros(ANCHO,bool)
        for t in (-7,0,10,20,28,34):u|=escena(t,1.0)[...,3]>10
        ys,xs=np.nonzero(u);x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
        s=min(540/(x1-x0),724/(y1-y0),1.0)
        M=np.float32([[s,0,280-s*(x0+x1)/2],[0,s,min(736-s*y1,376-s*(y0+y1)/2+40)]])
        print('caja',x0,x1,y0,y1,'escala %.3f'%s)
        if sys.argv[1]=='todo':
            o=[rgba(cv2.warpAffine(escena(float(th(i)),float(vi(i))),M,(560,752),flags=cv2.INTER_AREA if s<.8 else cv2.INTER_LINEAR)) for i in range(n)]
            guardar(np.stack(o),[42,42,41]*(n//3),'rE/flexion-lateral-de-torso-en-banco-45-mujer.webp',90);print('ok')
