"""182 mujer: limpia los cuadros clave del press TRX (quita brazo lejano, cintas y logo)."""
import numpy as np,cv2
from PIL import Image
from b2_lib import *
from pose import pre
from orilla import orilla
def poly(P):
    m=np.zeros((752,560),np.uint8);cv2.fillPoly(m,[np.array(P,np.int32)],1);return m>0
def leer(i):
    im=Image.open('g/press-de-pecho-trx-mujer.webp');im.seek(i);return np.array(im.convert('RGBA'))
K=dict()
K[2]=dict(apex=(142,252),quita=[(0,40),(128,40),(140,150),(150,200),(240,200),(233,228),(222,245),(216,262),(214,282),(205,292),(190,297),(170,298),(160,303),(140,320),(140,362),(0,362)],
  asa=[(134,238),(149,238),(172,298),(172,338),(116,344),(110,325),(117,296)],puno=[(119,303),(127,296),(142,296),(153,303),(162,310),(161,325),(150,334),(126,333),(119,322)])
K[4]=dict(apex=(180,256),quita=[(0,40),(165,40),(185,240),(200,245),(204,262),(202,280),(204,290),(198,298),(184,303),(172,304),(151,311),(151,362),(0,362)],
  asa=[(171,246),(188,246),(207,298),(207,342),(154,346),(146,325),(153,298)],puno=[(154,303),(163,296),(176,296),(186,302),(192,312),(191,328),(180,336),(160,335),(154,323)])
K[6]=dict(apex=(201,258),quita=[(0,40),(182,40),(206,225),(202,250),(199,270),(193,286),(186,291),(181,302),(181,330),(196,348),(150,357),(0,362)],
  asa=[(192,246),(210,246),(226,300),(225,345),(178,348),(172,324),(180,298)],puno=[(178,303),(187,295),(199,295),(209,302),(215,312),(214,328),(203,336),(184,335),(178,323)])
K[9]=dict(apex=(227,258),ymax=124,quita=[(0,40),(150,40),(180,200),(183,250),(185,280),(182,300),(183,318),(188,332),(196,346),(170,356),(0,362)])
K[11]=dict(apex=(238,258),ymax=136,quita=[(0,40),(152,40),(160,200),(170,240),(176,255),(173,270),(171,300),(170,336),(167,347),(0,362)])
K[14]=dict(apex=(251,256),ymax=148,quita=[(0,40),(150,40),(152,200),(158,240),(164,256),(162,292),(161,346),(0,362)])
def limpia(i,con_asa=False):
    k=K[i];f=leer(i).copy();o=f.copy();c=f[...,:3].astype(int);osc=c.max(2)<80;os2=(c.max(2)<112)&((c.max(2)-c.min(2))<26)
    am=(c[...,0]>140)&(c[...,1]>110)&(c[...,2]<120)&(c[...,1]>c[...,0]*.68)
    q=poly(k['quita'])
    ax,ay=k['apex']
    if 'asa' in k:
        am2=(c[...,0]>150)&(c[...,2]<80)&(c[...,1]>c[...,0]*.78)
        q=q&~poly(k['puno'])
        if con_asa:hm=cv2.morphologyEx((poly(k['asa'])&(os2|am2)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0;q=q&~hm
    o[...,3][q]=0
    # cinta cercana: solo se borra donde tiene fondo a un lado
    cx=float(ax);st=np.zeros((752,560),bool);cinta=(osc|am)&(f[...,3]>60)
    for y in range(ay-6,-1,-1):
        x0,x1=int(cx)-10,int(cx)+11;xs=np.nonzero(cinta[y,x0:x1])[0]+x0
        if len(xs):
            g=np.split(xs,np.nonzero(np.diff(xs)>2)[0]+1);s=min(g,key=lambda v:abs(v.mean()-cx))
            if len(s)<=19: cx=.6*cx+.4*s.mean();st[y,max(int(s[0])-2,0):int(s[-1])+3]=True
            else: st[y,int(cx)-8:int(cx)+9]=True
    sol=(o[...,3]>200)
    for y in np.nonzero(st.any(1))[0]:
        xs=np.nonzero(st[y])[0];a,b=xs[0],xs[-1]
        if sol[y,max(a-7,0):max(a-1,0)].mean()>.6 and sol[y,b+2:b+8].mean()>.6:st[y]=False
    if 'ymax' in k: st[k['ymax']:]=False
    o[...,3][st]=0
    # logo del short
    z=np.zeros((752,560),bool);z[350:470,285:390]=True
    claro=(c.min(2)>85)&z&(f[...,3]>200)
    n_,l,s,cen=cv2.connectedComponentsWithStats(claro.astype(np.uint8));lm=np.zeros((752,560),np.uint8)
    for j in range(1,n_):
        x,y,w,h,ar=s[j]
        if ar<120 and w<18 and h<18:
            an=(l[max(y-6,0):y+h+6,max(x-6,0):x+w+6]!=j);zona=c[max(y-6,0):y+h+6,max(x-6,0):x+w+6].max(2)
            if np.median(zona[an])<60:lm[l==j]=1
    if lm.any():
        lm=cv2.dilate(lm,np.ones((5,5),np.uint8));o[...,:3]=cv2.inpaint(o[...,:3].copy(),lm,4,cv2.INPAINT_TELEA)
    n_,l,s,_=cv2.connectedComponentsWithStats((o[...,3]>30).astype(np.uint8));big=1+np.argmax(s[1:,4])
    for j in range(1,n_):
        if j!=big and s[j,4]<700 and s[j,1]<420:o[...,3][l==j]=0
    return o
CAB=[(195,86),(302,86),(302,124),(290,140),(284,160),(276,176),(266,188),(254,197),(242,205),(230,207),(216,212),(198,208),(188,190),(186,145)]
def con_cabeza(i,ref=4,ver_=False):
    """cuadro i con la cabeza del cuadro ref (la cinta le pasaba por la cara; la cinta nueva se dibuja encima)."""
    o=limpia(i);r=limpia(ref);a=leer(i);b=leer(ref)
    g=lambda f:(f[...,:3].mean(-1)*(f[...,3]/255.)+200*(1-f[...,3]/255.)).astype(np.float32)
    x0,y0,x1,y1=250,132,292,182;t=g(b)[y0:y1,x0:x1];z=g(a)[y0-15:y1+55,x0-60:x1+25]
    _,v,_,l=cv2.minMaxLoc(cv2.matchTemplate(z,t,cv2.TM_CCOEFF_NORMED));dx,dy=l[0]-60,l[1]-15
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.array(CAB,np.int32)],1.);m=cv2.GaussianBlur(m,(0,0),2.0)
    M=np.float32([[1,0,dx],[0,1,dy]]);wp=lambda w:cv2.warpAffine(w,M,(560,752),flags=cv2.INTER_LINEAR)
    pr=lambda f:(lambda g_:np.dstack([g_[...,:3]*g_[...,3:]/255.,g_[...,3]]))(f.astype(np.float32))
    mm=wp(m);X=pr(o)*(1-mm[...,None])+wp(pr(r))*mm[...,None]
    al=X[...,3];out=np.dstack([np.clip(X[...,:3]*255/np.maximum(al,1)[...,None],0,255),al]).round().astype(np.uint8)
    print('cabeza',i,dx,dy,round(float(v),2));return out
SPR=4
def asa():
    """asa con la mano (rígida) del cuadro SPR, premultiplicada; el ápice queda en K[SPR]['apex']."""
    k=K[SPR];o=orilla(limpia(SPR,True)).astype(np.float32);c=o[...,:3];osc=(c.max(2)<112)&((c.max(2)-c.min(2))<26)
    m=((poly(k['asa'])&osc)|poly(k['puno'])).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(np.float32);m=cv2.GaussianBlur(m,(0,0),.7)
    w=poly([(186,304),(210,305),(232,307),(240,309),(240,330),(222,338),(205,335),(186,333)]).astype(np.float32)
    w=cv2.GaussianBlur(w,(0,0),.8)*np.clip((236-np.arange(560))/10.,0,1)[None,:];m=np.maximum(m,w.astype(np.float32))
    ax,ay=k['apex'];m[:ay-2]=0
    n_,l,st_,_=cv2.connectedComponentsWithStats((m>.3).astype(np.uint8));m*=cv2.dilate((l==1+np.argmax(st_[1:,4])).astype(np.uint8),np.ones((3,3),np.uint8))
    a=o[...,3]/255.*m;return np.dstack([c*a[...,None],a*255]).astype(np.float32)
EXTRA={7:[[(206,226),(200,245),(195,268),(188,295),(183,325)]]}
RELOJ={2:(186,313),4:(219,322),6:(245,324),7:(251,325),9:(275,328),11:(286,329),14:(298,325)}
BAJO={2:218,4:218,6:218,7:214,9:230,11:226,14:238}
TOP={2:146,4:166,6:181,7:184,9:196,11:204,14:208}
def sin_equipo(o,i):
    """borra las correas originales (la cinta y el asa se dibujan encima, nítidas): así RIFE no las duplica."""
    ax,ay=K[i]['apex'];m=np.zeros((752,560),np.uint8);P_=lambda dx,dy:(ax+dx,ay+dy)
    xt=lambda y:int(round(TOP[i]+(ax-TOP[i])*y/ay))
    y0=BAJO[i];cv2.line(m,(xt(y0),y0),P_(0,0),1,17)
    for L in ([(0,0),(-13,22),(-27,45),(-31,70),(-24,88)],[(0,0),(12,22),(21,44),(27,66),(27,82)],[(-30,72),(-22,87),(14,89),(27,80)]):
        cv2.polylines(m,[np.array([P_(*p) for p in L],np.int32)],False,1,14)
    for L in EXTRA.get(i,[]):cv2.polylines(m,[np.array(L,np.int32)],False,1,14)
    c=o[...,:3].astype(int);am=((c[...,0]>130)&(c[...,1]>100)&(c[...,2]<110)&(c[...,1]>c[...,0]*.7)).astype(np.uint8)
    z=np.zeros_like(m);cv2.line(z,(xt(205),205),P_(0,0),1,36);m|=cv2.dilate(am&z,np.ones((5,5),np.uint8))
    cv2.ellipse(m,RELOJ[i],(12,16),15,0,360,1,-1)
    op=(o[...,3]>10)
    m=(m>0)&cv2.dilate(op.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    rgb=o[...,:3].copy();rgb=cv2.inpaint(rgb,((o[...,3]<235)|m).astype(np.uint8),4,cv2.INPAINT_TELEA)
    al=cv2.inpaint(o[...,3].copy(),m.astype(np.uint8),4,cv2.INPAINT_TELEA)
    out=o.copy();out[...,:3][m]=rgb[m];out[...,3][m]=al[m];return out
def cuadros():return [pre(orilla(sin_equipo(con_cabeza(i) if i in (7,9) else limpia(i),i))) for i in K]
def _mueve(P,dx,dy=0):return [(x+dx if x>0 else x,y+dy) for x,y in P]
def _copia(base,apex,dx,**kw):
    k=K[base];n=dict(apex=apex,quita=_mueve(k['quita'],dx))
    if 'asa' in k:n['asa']=_mueve(k['asa'],apex[0]-k['apex'][0],apex[1]-k['apex'][1]);n['puno']=_mueve(k['puno'],apex[0]-k['apex'][0],apex[1]-k['apex'][1])
    n.update(kw);return n
K[7]=dict(apex=(212,258),ymax=115,quita=[(0,40),(181,40),(186,180),(196,215),(198,232),(196,248),(193,262),(190,278),(185,296),(181,302),(181,335),(196,348),(150,357),(0,362)],
  asa=[(203,246),(221,246),(237,300),(236,345),(189,348),(183,324),(191,298)],puno=[(189,303),(198,295),(210,295),(220,302),(226,312),(225,328),(214,336),(195,335),(189,323)])
K=dict(sorted(K.items()))
if __name__=='__main__':
    L=[limpia(i) for i in K]
    for i,o in zip(K,L):Image.fromarray(o).save(f'v/b2_k182m_{i}.png')
    ver(L[:3],'v/b2_k182ma.jpg',z=1.7,caja=(40,60,390,480));ver(L[3:],'v/b2_k182mb.jpg',z=1.7,caja=(40,60,390,480))
