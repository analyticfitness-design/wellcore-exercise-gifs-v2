"""c2: press TRX hombre, limpia sobre t5. python3 c2_th.py mira | hace"""
import sys,numpy as np,cv2
from PIL import Image
from reparar import guardar
from orilla import orilla
im=Image.open('t5/press-a-un-brazo-en-trx.webp');F=[];D=[]
for i in range(im.n_frames):
    im.seek(i);F.append(np.array(im.convert('RGBA')));D.append(im.info['duration'])
def gris(f):a=f[...,3]/255.;return (f[...,:3].mean(-1)*a+200*(1-a)).astype(np.float32)
def mueve(ref,i,caja=(222,98,262,172)):
    x0,y0,x1,y1=caja;t=gris(F[ref])[y0:y1,x0:x1];z=gris(F[i])[y0-30:y1+30,x0-30:x1+30]
    r=cv2.matchTemplate(z,t,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r);return l[0]-30,l[1]-30,v
def alinea(ref,i,caja=(212,95,268,192)):
    dx,dy,_=mueve(ref,i)
    a=gris(F[ref]);b=gris(F[i]);x0,y0,x1,y1=caja
    m=np.zeros(a.shape,np.uint8);m[y0:y1,x0:x1]=1
    W=np.float32([[1,0,dx],[0,1,dy]])
    try:cc,W=cv2.findTransformECC(a,b,W,cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-6),m,5)
    except cv2.error:cc=0
    return W,cc
def pm(f):a=f[...,3:]/255.;return np.dstack([f[...,:3]*a,f[...,3].astype(np.float32)]).astype(np.float32)
def dp(z):a=z[...,3:];return np.dstack([(z[...,:3]*255/np.maximum(a,1)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def cinta_de(f):
    """máscara suave de la cinta nueva (negro y amarillo) del cuadro."""
    c=f[...,:3].astype(int);am=(c[...,0]>190)&(c[...,1]>150)&(c[...,2]<70)&(f[...,3]>200)
    z=am.copy();z[:175]=0;z[205:]=0;z[:,300:]=0;ys,xs=np.nonzero(z);cx=np.median(xs);cy=np.median(ys)
    osc=(c.max(2)<60)&(f[...,3]>200);Y=[];X=[]
    for y in range(20,int(cy)+20):
        s=np.nonzero(osc[y,int(cx)-20:int(cx)+21])[0]+int(cx)-20
        if not len(s):continue
        g=np.split(s,np.nonzero(np.diff(s)>1)[0]+1);s=min(g,key=lambda v:abs(v.mean()-cx))
        if 8<=len(s)<=17:Y.append(y);X.append(s.mean())
    p=np.polyfit(Y,X,1)
    for k in range(3):
        r=np.abs(np.polyval(p,Y)-np.array(X));mm=r<max(np.percentile(r,70),1.5);p=np.polyfit(np.array(Y)[mm],np.array(X)[mm],1)
    rel=np.arange(560)[None,:]-np.polyval(p,np.arange(752))[:,None]
    w=np.clip(8.2-np.abs(rel),0,1)*((c.max(2)<75)|am|((c[...,0]>120)&(c[...,1]>90)&(c[...,2]<60)))
    w=np.maximum(w,np.clip(7.2-np.abs(rel),0,1))
    w[252:]=0
    return w.astype(np.float32),p
REG=[(189,135),(246,135),(246,178),(238,196),(230,208),(218,221),(196,224),(190,214),(189,150)]
def cabeza(i,ref):
    W,cc=alinea(ref,i);f=F[i];w,p=cinta_de(f)
    m=np.zeros((752,560),np.float32);cv2.fillPoly(m,[np.array(REG,np.int32)],1.);m=cv2.GaussianBlur(m,(0,0),2.5)
    wp=lambda x:cv2.warpAffine(x,W,(560,752),flags=cv2.INTER_CUBIC)
    mm=wp(m).clip(0,1)[...,None]
    r=pm(F[ref]).copy();wr,_=cinta_de(F[ref]);wr=cv2.dilate(wr,np.ones((3,3),np.uint8));r*=1-wr[...,None]
    X=pm(f)*(1-mm)+wp(r).clip(0,255)*mm
    cur=pm(f);ww=w[...,None];X=X*(1-ww)+cur*ww
    return dp(X),cc,p
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='mira':
    for i,ref in [(22,75),(23,75),(24,75),(25,75),(26,75),(72,75),(73,75),(74,75)]:
        o,cc,p=cabeza(i,ref);Image.fromarray(o).save(f'v/c2_th_c{i}.png');print(i,round(float(cc),3),np.round(p,3))

def limpia_hombro(o,i):
    w,p=cinta_de(o);cin=(np.abs(np.arange(560)[None,:]-np.polyval(p,np.arange(752))[:,None])<=7.3)&(np.arange(752)[:,None]<252)&(o[...,3]>60)
    c=o[...,:3].astype(np.float32);r,g,b=c[...,0],c[...,1],c[...,2];a=o[...,3]
    hsv=cv2.cvtColor(o[...,:3],cv2.COLOR_RGB2HSV).astype(int);lum=c@np.array([.3,.59,.11],np.float32)
    def caja(x0,y0,x1,y1):z=np.zeros(a.shape,bool);z[y0:y1,x0:x1]=1;return z
    ama=(hsv[...,0]>=17)&(hsv[...,0]<=45)&(hsv[...,1]>105)&(g>r*.69)&(g-b>35)&caja(214,168,268,216)&(a>20)&~cin
    piel=(a>240)&(r-b>45)&(lum>95)&~cin
    med=cv2.medianBlur(np.where(piel,lum,140).astype(np.uint8),31).astype(np.float32)
    osc=(lum<med-30)&caja(228,200,278,236)&(a>60)&~cin&~((r<70)&(a<200))
    bla=((c.min(2)>165)|((lum>185)&(r-b<65)))&caja(244,188,312,246)&(a>40)&~cin
    n_,l,s,_=cv2.connectedComponentsWithStats(osc.astype(np.uint8));osc=np.isin(l,[j for j in range(1,n_) if s[j,4]>=8])
    k3=np.ones((3,3),np.uint8)
    ama=cv2.dilate(ama.astype(np.uint8),k3,iterations=2)>0;osc=cv2.dilate(osc.astype(np.uint8),k3,iterations=3)>0;bla=cv2.dilate(bla.astype(np.uint8),k3,iterations=2)>0
    m=(ama|osc|bla)&~cin&(a>0)
    mal=(m|cin|(a<215)).astype(np.uint8)
    fill=cv2.inpaint(o[...,:3].copy(),mal,6,cv2.INPAINT_NS)
    fill=np.where(m[...,None],cv2.GaussianBlur(fill,(0,0),1.6),fill)
    al=cv2.inpaint(a.copy(),((ama&~cin)|cin).astype(np.uint8),3,cv2.INPAINT_TELEA)
    out=o.copy();q=m&(a>150);out[...,:3][q]=fill[q];y_=ama&~cin&(a>0);out[...,3][y_]=np.minimum(a[y_],np.where(al[y_]>140,al[y_],0));out[...,:3][y_&(out[...,3]>0)]=fill[y_&(out[...,3]>0)]
    # muesca del hombro junto a la cinta
    if 29<=i<=38 or 60<=i<=68:
        z=caja(226,206,278,238);sil=((out[...,3]>128)&z).astype(np.uint8)
        cl=cv2.morphologyEx(sil,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23)),borderType=cv2.BORDER_REPLICATE)
        nuevo=(cl>0)&(out[...,3]<=200)&z&~cin
        if nuevo.any():
            inv=(nuevo|cin|(out[...,3]<215)).astype(np.uint8);f2=cv2.inpaint(out[...,:3].copy(),inv,5,cv2.INPAINT_NS)
            out[...,:3][nuevo]=f2[nuevo];out[...,3][nuevo]=255
    # filo claro del contorno
    q=caja(232,180,322,240)&~cin&(out[...,3]>0);o2=orilla(out);out[q]=o2[q]
    return out,int(m.sum())
def suaviza(o):
    c=o[...,:3].astype(np.float32);lum=c@np.array([.3,.59,.11],np.float32);a=o[...,3]
    z=np.zeros(a.shape,bool);z[180:236,258:318]=1
    m=z&(a>60)&((c.min(2)>165)|((lum>188)&(c[...,0]-c[...,2]<65)))
    if not m.any():return o
    md=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8),iterations=2)
    fill=cv2.inpaint(o[...,:3].copy(),(md.astype(bool)|(a<215)).astype(np.uint8),6,cv2.INPAINT_NS).astype(np.float32)
    w=cv2.GaussianBlur(md.astype(np.float32),(0,0),1.2)[...,None]*.75*(a>150)[...,None]
    out=o.copy();out[...,:3]=np.clip(c*(1-w)+fill*w,0,255).astype(np.uint8);return out
def procesa(i):
    o=F[i]
    if i in (22,23,24,25,26,72,73,74):o,_,_=cabeza(i,75)
    if 20<=i<=36 or 62<=i<=75:o,n=limpia_hombro(o,i)
    else:o=suaviza(o)
    return o
if __name__=='__main__' and sys.argv[1]=='prueba':
    for i in [int(x) for x in sys.argv[2].split(',')]:Image.fromarray(procesa(i)).save(f'v/c2_th_p{i}.png')
if __name__=='__main__' and sys.argv[1]=='hace':
    o=[procesa(i) for i in range(len(F))];guardar(np.stack(o),D,'rL/press-a-un-brazo-en-trx.webp',90);print('ok',len(o),sum(D))
