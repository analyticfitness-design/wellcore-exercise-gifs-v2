"""182: limpia los cuadros clave del press TRX del hombre (quita brazo lejano y cintas)."""
import numpy as np,cv2
from PIL import Image
from b2_lib import *
F={}
def poly(P):
    m=np.zeros((752,560),np.uint8);cv2.fillPoly(m,[np.array(P,np.int32)],1);return m>0
def leer(i):
    im=Image.open('g/press-de-pecho-trx.webp');im.seek(i);return np.array(im.convert('RGBA'))
K=dict()
K[0]=dict(apex=(138,213),quita=[(0,40),(108,40),(120,215),(150,222),(168,218),(175,222),(180,232),(187,241),(197,243),(197,249),(172,251),(158,250),(150,249),(138,247),(118,250),(112,268),(150,277),(140,300),(0,300)],
  asa=[(133,206),(149,208),(162,252),(159,284),(148,292),(116,292),(110,277),(113,254)],puno=[(117,249),(136,243),(152,250),(153,272),(140,281),(120,279)])
K[4]=dict(apex=(169,222),quita=[(0,40),(135,40),(166,190),(163,214),(172,214),(186,234),(192,248),(196,262),(196,273),(188,278),(176,276),(160,282),(150,292),(143,312),(150,325),(0,335)],
  asa=[(163,214),(178,214),(192,270),(190,300),(182,316),(144,316),(137,306),(140,287)],puno=[(146,274),(166,268),(181,276),(183,298),(170,308),(150,304)])
K[7]=dict(apex=(195,222),ymax=86,quita=[(0,40),(150,40),(150,190),(157,240),(158,262),(172,272),(178,292),(184,308),(188,322),(192,335),(0,345)],asa=[(186,214),(202,214),(216,270),(214,306),(204,318),(170,316),(164,304),(168,280)],puno=[(170,272),(192,268),(205,276),(206,300),(194,309),(174,305)])
K[10]=dict(apex=(237,228),lim=186,quita=[(0,40),(150,40),(150,180),(157,238),(159,256),(164,262),(171,272),(175,284),(179,297),(185,308),(191,319),(196,330),(0,345)])
K[12]=dict(apex=(261,235),quita=[(0,40),(134,40),(134,170),(137,184),(142,195),(141,206),(145,214),(147,223),(150,233),(154,241),(152,255),(156,272),(161,288),(167,300),(171,314),(181,326),(189,336),(196,346),(0,352)])
K[14]=dict(apex=(281,232),quita=[(0,40),(116,40),(116,190),(119,200),(120,212),(125,226),(124,234),(127,240),(130,244),(131,252),(134,259),(141,264),(143,272),(145,280),(147,292),(152,308),(156,325),(163,338),(168,348),(0,352)])
K[16]=dict(apex=(292,230),quita=[(0,40),(95,40),(95,196),(101,211),(102,231),(108,242),(106,251),(109,260),(112,270),(115,278),(120,287),(128,290),(134,299),(140,313),(146,327),(152,341),(159,349),(0,356)])
def limpia(i):
    k=K[i];f=leer(i).copy();o=f.copy();c=f[...,:3].astype(int);osc=c.max(2)<75
    am=(c[...,0]>140)&(c[...,1]>110)&(c[...,2]<100)&(c[...,1]>c[...,0]*.68)
    q=poly(k['quita']);o[...,3][q]=0
    if 'asa' in k:
        r=q&((poly(k['asa'])&(osc|am))|poly(k['puno']));o[...,3][r]=f[...,3][r]
    # cinta cercana: se sigue desde el asa hacia arriba
    ax,ay=k['apex'];cx=float(ax);st=np.zeros((752,560),bool)
    cinta=(osc|am)&(f[...,3]>60)
    lim=k.get('lim',-1)
    for y in range(ay-3,lim,-1):
        x0,x1=int(cx)-9,int(cx)+10;xs=np.nonzero(cinta[y,x0:x1])[0]+x0
        if len(xs):
            g=np.split(xs,np.nonzero(np.diff(xs)>2)[0]+1);s=min(g,key=lambda v:abs(v.mean()-cx))
            if len(s)<=18: cx=.6*cx+.4*s.mean();st[y,max(int(s[0])-2,0):int(s[-1])+3]=True
            else: st[y,int(cx)-7:int(cx)+8]=True
    solido=(f[...,3]>200)&~cinta&~q
    for y in np.nonzero(st.any(1))[0]:
        xs=np.nonzero(st[y])[0];a,b=xs[0],xs[-1]
        if solido[y,max(a-6,0):a].any() and solido[y,b+1:b+7].any():st[y]=False
    if 'ymax' in k:st[k['ymax']:]=False
    o[...,3][st]=0
    o[:70,:,3]=0
    # motas sueltas
    n,l,s,_=cv2.connectedComponentsWithStats((o[...,3]>30).astype(np.uint8))
    big=1+np.argmax(s[1:,4])
    for j in range(1,n):
        if j!=big and s[j,4]<600 and s[j,1]<400:o[...,3][l==j]=0
    return o
if __name__=='__main__':
    L=[]
    for i in K:
        o=limpia(i);Image.fromarray(o).save(f'v/b2_k182_{i}.png');L.append(o)
    ver(L[:4],'v/b2_k182a.jpg',z=1.7,caja=(20,40,380,440));ver(L[4:],'v/b2_k182b.jpg',z=1.7,caja=(20,40,380,440))
def sin_cinta(o,apex,arriba):
    """quita la cinta y la hebilla que quedaban sobre el pecho y el cuello (se redibuja encima)."""
    ax,ay=apex;m=np.zeros((752,560),np.uint8);c=o[...,:3].astype(int)
    cinta=(c.max(2)<75)|((c[...,0]>140)&(c[...,1]>110)&(c[...,2]<100)&(c[...,1]>c[...,0]*.68))
    z=np.zeros((752,560),bool);z[arriba:ay-8,ax-14:ax+15]=True
    m[z&cinta&(o[...,3]>60)]=1;m=cv2.dilate(m,np.ones((3,3),np.uint8))
    o=o.copy();rgb=cv2.inpaint(o[...,:3].copy(),m,5,cv2.INPAINT_TELEA);o[...,:3][m>0]=rgb[m>0];return o
def con_cabeza(i,ref=4):
    """cuadro i con la cabeza del cuadro ref (la cinta le pasaba por la cara)."""
    o=sin_cinta(limpia(i),K[i]['apex'],150);r=limpia(ref);a=leer(i);b=leer(ref)
    g=lambda f:(f[...,:3].mean(-1)*(f[...,3]/255.)+200*(1-f[...,3]/255.)).astype(np.float32)
    x0,y0,x1,y1=212,88,250,150;t=g(b)[y0:y1,x0:x1];z=g(a)[y0-25:y1+25,x0-10:x1+45]
    res=cv2.matchTemplate(z,t,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(res);dx,dy=l[0]-10,l[1]-25
    cab=[(150,60),(262,60),(262,130),(246,150),(232,160),(222,170),(208,176),(196,172),(184,160),(176,140),(160,110)]
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.array(cab,np.int32)],1.);m=cv2.GaussianBlur(m,(0,0),2.0)
    M=np.float32([[1,0,dx],[0,1,dy]]);wp=lambda v_:cv2.warpAffine(v_,M,(560,752),flags=cv2.INTER_LINEAR)
    mm=wp(m);R=wp(r.astype(np.float32))
    pre_=lambda f:np.dstack([f[...,:3]*f[...,3:]/255.,f[...,3]])
    X=pre_(o.astype(np.float32))*(1-mm[...,None])+pre_(R)*mm[...,None]
    al=X[...,3];out=np.dstack([np.clip(X[...,:3]*255/np.maximum(al,1)[...,None],0,255),al]).round().astype(np.uint8)
    print('cabeza',dx,dy,round(float(v),2));return out
