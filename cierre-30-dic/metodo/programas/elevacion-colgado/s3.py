from s2 import *
from mez import mezcla
from musculo import mascara,fibras,encender
from concurrent.futures import ThreadPoolExecutor
def rack():
    o=np.zeros((H,W,4),np.float32);A,B=pm(F[1]),pm(F[4])
    L=A[:,:64].copy()
    for y0,y1 in((85,118),):                                      # huecos borroneados bajo la barra: se copian de abajo
        for y in range(y0,y1): L[y,30:64]=A[y+int(23.7*7),29:63]
    o[:752,:64]=L;pz=A[592:592+142,:64]
    for y in range(734,H,142): h=min(142,H-y);o[y:y+h,:64]=pz[:h]
    R=B[625:751,498:542].copy();R[...,:]*=1                       # 6 huecos de 21
    P=np.zeros((H,W,4),np.float32)
    for y in range(751-126*6,H,126):
        a,b=max(0,y),min(H,y+126);P[a:b,498:542]=R[a-y:b-y]
    P[:96]=0;P[96:98]*=.6
    yy=np.mgrid[0:H,0:W][0];P*=(yy<900)[...,None];o*=(yy<940)[...,None]
    b=np.zeros((H,W,4),np.float32);bar=A[:,60:516].copy();s=bar[...,:3]/np.maximum(bar[...,3:],1e-3);b[:752,60:516]=bar
    y=np.arange(H)[:,None];x=np.arange(W)[None];lin=62+(x-66)*(140-62)/(512-66.);b*=((np.abs(y-lin)<11))[...,None]
    # donde van las manos la barra se copia de al lado
    for x0,x1 in((158,206),(340,380)):
        for X in range(x0,x1):
            f=x0-1-(X-x0)%24 if x0<300 else x1+1+(X-x0)%30;d=int(round((X-f)*78/446.));b[:,X]=np.roll(b[:,f],d,0)
    def base(cx,cy,w,h):
        c=np.zeros((H,W,4),np.float32);
        for dy,col in((5,.10),(0,.20)):
            m=np.zeros((H,W),np.uint8);p=np.array([(cx-w,cy),(cx-w*.25,cy-h),(cx+w,cy-h*.35),(cx+w*.25,cy+h)])+[0,dy];cv2.fillPoly(m,[np.round(p*16).astype(np.int32)],255,cv2.LINE_AA,4);m=(m/255.)[...,None];c=c*(1-m)+np.dstack([np.full((H,W,3),col),np.ones((H,W,1))])*m
        return c.astype(np.float32)
    o=sobre(o,base(36,938,42,13));P=sobre(P,base(520,898,36,11));return sobre(sobre(o,b),P)
R=rack();np.save('rack.npy',R);K=[16,14,13,12,11,10,9,8,7,6,5];C=[clave(k) for k in K]
def manos(c):
    """la barra que traía cada cuadro se quita: queda la fija"""
    y,x=np.mgrid[0:H,0:W];lin=62+(x-66)*78/446.;s=c[...,:3]/np.maximum(c[...,3:],1e-3);g=(s[...,0]-s[...,2]<.09)&(np.abs(y-lin)<13)&((x<164)|((x>200)&(x<344))|(x>374));return c*(1-g)[...,None]
C=[manos(c).astype(np.float32) for c in C];R=R.astype(np.float32)
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);dis.setFinestScale(0)
gr=lambda X:(cv2.cvtColor(X[...,:3].copy(),cv2.COLOR_RGB2GRAY)*190+(1-X[...,3])*255).clip(0,255).astype(np.uint8)
n=len(C);FL=[(dis.calc(gr(C[i]),gr(C[i+1]),None),dis.calc(gr(C[i+1]),gr(C[i]),None)) for i in range(n-1)];yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
M=mascara((H,W),[(222,418),(262,420),(318,410),(322,440),(318,468),(262,472),(226,474),(222,448)],5);FB=fibras((H,W),90);MS=[M]
for i in range(n-1):
    b=cv2.GaussianBlur(FL[i][1],(0,0),4);MS.append(cv2.remap(MS[-1],xx+b[...,0],yy+b[...,1],1))
def cuadro(u,nv):
    i=int(min(np.floor(u),n-2));w=float(u-i);A,B=C[i],C[i+1];a,b=FL[i]
    def va(I,fl,t):
        m=fl.copy()
        for _ in range(3): m=cv2.remap(fl,xx-t*m[...,0],yy-t*m[...,1],1)
        return cv2.remap(I,xx-t*m[...,0],yy-t*m[...,1],1)
    o=A if w<.01 else B if w>.99 else mezcla(va(A,a,w),va(B,b,1-w),w,VEL[i])
    m=MS[i]*(1-w)+MS[i+1]*w;s=o[...,0]-o[...,2];m=m*cv2.GaussianBlur((s>.10).astype(np.float32),(0,0),1.)
    if nv>.02:o=encender(o.astype(np.float32),[(m,FB,.85)],float(nv))
    o=sobre(R,o);e=752/972.;w2=int(560/e);return cv2.resize(o[:972],None,fx=e,fy=e,interpolation=cv2.INTER_AREA)
def u8(C):
    C=np.pad(C,((0,0),(40,600),(0,0)))[:752,:560];a=C[...,3:].clip(0,1);r=np.where(a>1e-4,C[...,:3]/np.maximum(a,1e-4),0).clip(0,1);return (np.concatenate([r,((a-.05)/.95).clip(0,1)],-1)*255+.5).astype(np.uint8)
s=lambda x:.5-.5*np.cos(np.pi*x)
AG=[9.3,14.6,21,29,33.5,52,57.5,85,103,113,136]
def rigido(fl,m,p,q,g):
    """dentro de m el movimiento es un giro limpio de p a q (g grados, positivo = manecillas)"""
    c,z=np.cos(np.radians(g)),np.sin(np.radians(g));dx,dy=xx-p[0],yy-p[1];r=np.dstack([q[0]+c*dx-z*dy-xx,q[1]+z*dx+c*dy-yy]);w=np.clip(cv2.GaussianBlur(cv2.dilate((m>.3).astype(np.uint8),np.ones((61,61))).astype(np.float32),(0,0),8)*1.4,0,1)[...,None]
    return (fl*(1-w)+r*w).astype(np.float32)
i9=K.index(9);zs=sobre(zapato((454,652),45,.77),zapato((412,663),50,.79))[...,3]
FL[i9]=(rigido(FL[i9][0],zs,(430,658),(452,572),-30),rigido(FL[i9][1],suelas((447,576),24)[...,3],(452,572),(430,658),30))
VEL=[float(np.clip((np.percentile(np.hypot(*np.moveaxis(f[0],-1,0))[(P if "P" in globals() and "C" not in globals() else C)[i][...,3]>.5],97)-22)/14,0,1)) for i,f in enumerate(FL)];print(np.round(VEL,1))
UD=lambda q:float(np.interp(AG[0]+q*(AG[-1]-AG[0]),AG,range(n)))
Qs=[s(x) for x in np.concatenate([np.linspace(0,1,34,endpoint=False),np.ones(7),np.linspace(1,0,46,endpoint=False),np.zeros(9)])]
if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as X:O=np.stack(list(X.map(lambda q:u8(cuadro(min(UD(q),n-1.001),np.clip((q-.15)/.6,0,1))),Qs)))
    np.save('mu.npy',O);S=Image.new('RGB',(6*400,2*537),'white')
    for i,f in enumerate((0,8,11,14,18,19,20,22,24,28,36,60)):
        im=Image.fromarray(O[f]).resize((400,537),3);S.paste(im,(i%6*400,i//6*537),im)
    S.save('m.png');d=np.abs(np.diff(np.concatenate([O,O[:1]]).astype(int),axis=0)).mean((1,2,3));print(np.round(d,1).tolist())
