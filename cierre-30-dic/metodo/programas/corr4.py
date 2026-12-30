"""correcciones de la segunda revisión, tanda 4: jalón cerrado y curls"""
import sys,numpy as np,cv2;from reparar import leer,guardar;from tinte import rojo,entre
def jalon():
    F,D=leer('r3/jalon-al-pecho-agarre-supino.webp');F=[f.copy() for f in F];H,W=F[0].shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32)
    f=F[4].astype(np.float32);zo=((Y>338)&(Y<416)&(X>238)&(X<366));al=(np.clip((f[...,0]-f[...,1]*1.6-22)/90,0,1)*zo).astype(np.float32);al=cv2.morphologyEx(al,cv2.MORPH_CLOSE,np.ones((5,5)));col=f[...,:3].copy();ma=(al<.35);col=cv2.inpaint(col.astype(np.uint8),(ma&zo).astype(np.uint8),5,cv2.INPAINT_TELEA).astype(np.float32);al=cv2.GaussianBlur(al,(0,0),1.6)
    for i in range(len(F)):
        g=F[i].astype(np.float32);r,gg,b=g[...,0],g[...,1],g[...,2]
        if 5<=i<=24: # la camiseta tapa la espalda baja, como en el resto
            q=np.interp(i,[5,8,18,22],[-6,0,2,2]);lim=np.where(X<316,418-2.1*np.maximum(X-287,0),412)+q;ku=1/(1+np.exp((Y-lim)/3.5));z=((Y>355)&(Y<464)&(X>255)&(X<362)).astype(np.float32);z=cv2.GaussianBlur(z,(0,0),3)*np.where(r>1.9*gg,1-ku,(Y>385));sk=((r-b>8)&(r>26)).astype(np.float32);sk=cv2.GaussianBlur(cv2.dilate(sk,np.ones((3,3))),(0,0),1)
            m=(z*sk)[...,None];l=(.3*r+.59*gg+.11*b)[...,None];g[...,:3]=g[...,:3]*(1-m)+(l*.13+13)*m
        if i>=21 or i==31:
            k=[20,22,25,29,31];dx=np.interp(i,k,[11,10,9,0,-2]);dy=np.interp(i,k,[20,18,12,1,-1]);M=np.float32([[1,0,dx],[0,1,dy]]);a=cv2.warpAffine(al,M,(W,H));c=cv2.warpAffine(col,M,(W,H));r,gg,b=g[...,0],g[...,1],g[...,2]
            os_=cv2.GaussianBlur((((r-b<26)|(r>1.9*gg))&(g[...,3]>200)).astype(np.float32),(0,0),1);n=np.interp(i,[21,22,24,29,31],[.3,.6,.7,.8,.95]);m=(a*os_*n)[...,None];g[...,:3]=g[...,:3]*(1-m)+c*m
        F[i]=g.clip(0,255).round().astype(np.uint8)
    guardar(F,D,'r3/jalon-al-pecho-agarre-cerrado.webp',90)
def curlh():
    F,D=leer('r3b/curl-biceps-con-mancuerna.webp');H,W=F[0].shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32);n=len(F)
    pr=lambda f:np.dstack([f[...,:3]*(f[...,3:]/255.),f[...,3]]).astype(np.float32);g=lambda f:cv2.cvtColor((pr(f)[...,:3]+150*(1-f[...,3:]/255.)).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    d=cv2.DISOpticalFlow_create(2);d.setFinestScale(0);fl=d.calc(g(F[0]),g(F[-1]),None);fl=cv2.GaussianBlur(fl,(0,0),6);print('mov',np.percentile(np.hypot(fl[...,0],fl[...,1]),[50,90,99]).round(1))
    o=list(F);a0=26
    for i in range(a0,n):
        t=(i-a0+1)/(n-a0+1);t=t*t*(3-2*t)
        p=cv2.remap(pr(F[i]),X+fl[...,0]*t,Y+fl[...,1]*t,cv2.INTER_CUBIC).clip(0,255);a=p[...,3:];o[i]=np.dstack([(p[...,:3]*255/np.maximum(a,1)).clip(0,255),a]).round().astype(np.uint8)
    guardar(o,D,'r3/curl-biceps-con-mancuerna.webp',90)
def curlm():
    F,D=leer('r3b/curl-biceps-alternado-con-mancuerna-mujer.webp');n=len(F);o=[]
    L=[(204,178),(228,180),(231,200),(224,222),(208,224),(200,200)]
    R={0:[(316,214),(330,210),(339,235),(336,258),(324,254),(318,236)],6:[(318,205),(332,200),(341,228),(338,252),(326,250),(318,230)],12:[(322,188),(338,180),(344,212),(339,240),(327,246),(322,220)],18:[(322,206),(339,204),(344,226),(340,248),(330,250),(322,232)],24:[(322,198),(337,198),(341,222),(338,246),(330,250),(322,228)]}
    for i in range(n):
        j=min(i,n-i);f=rojo(F[i],L,np.interp(j,[5,9,14,20],[0,.8,.55,.45]),6);f=rojo(f,entre(R,j),np.interp(j,[0,6,11,18,24],[.4,.5,.85,1,1]),4);o.append(f)
    guardar(o,D,'r3/curl-biceps-alternado-con-mancuerna-mujer.webp',90)
{'j':jalon,'h':curlh,'m':curlm}[sys.argv[1]]()
