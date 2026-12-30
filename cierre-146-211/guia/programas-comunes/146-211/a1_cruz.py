"""149 curl martillo cruzado, hombre: el curl martillo de frente; un brazo cruza hacia el pecho contrario y el otro queda abajo. python3 a1_cruz.py [ver '[idx]' caja]"""
import sys
from a1_base import *
IX=[48,47,46,45,44,43,42,41,40,39,38,37,36,35,34,32]
#      disco de arriba x,y,rx,ry,giro   disco de abajo
DI={48:[(174.5,373.5,35,35,0),(178,372,34,34,0)],44:[(184,351.5,34.8,35,0),(174.5,377,31.5,32.5,0)],42:[(197,318.5,35.5,30,12),(182.5,369,33.5,28,8)],41:[(203,302,35.5,28,12),(187.5,360,33.5,25,8)],40:[(212,272,36,20.5,10),(197.5,341.5,34,20,8)],
 39:[(219,251.5,36,17,8),(205.5,323,35,17,8)],38:[(226,224,36,16,5),(216,300.5,35,18,5)],37:[(231,209.5,35.5,20,3),(223.5,283,35,20,3)],36:[(234.5,192,35,23,2),(230.5,263.5,35,24,2)],35:[(236,184,34.5,24,2),(233,254.5,35,26,1)],34:[(237,176,34,23.5,2),(235,246,35,27,0)],32:[(237,175,34,23.5,2),(236,245,35,27,0)]}
HO=np.array([190.,150.]);SU=lambda x:x*x*(3-2*x)
def elip(H,W,e):
    m=np.zeros((H*2,W*2),np.uint8);x,y,a,b,g=e;a-=1.;b-=1.;cv2.ellipse(m,((x*2,y*2),(a*4,b*4),g),255,-1,cv2.LINE_AA);return cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
#   bíceps y braquial en la foto
MU={48:[(204,186),(214,190),(219,212),(217,238),(208,246),(201,232),(198,208)],40:[(204,186),(213,190),(218,208),(214,230),(206,238),(199,226),(196,206)],36:[(202,186),(211,189),(214,202),(210,217),(203,222),(196,214),(194,200)],32:[(201,186),(210,189),(213,200),(208,213),(201,218),(195,210),(193,198)]}
def fuente():
    F=carga('curl-martillo-con-mancuerna',IX);H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32);R=[];C=[]
    for f in F:
        s=f[...,:3].astype(int);lg=(np.hypot(X-315,Y-167)<14)&(s.min(-1)>60)&(s.max(-1)-s.min(-1)<60);f[:]=tapa(f,cv2.dilate(lg.astype(np.uint8),np.ones((5,5)))>0,4)
    piel=lambda f:cv2.morphologyEx((((f[...,0].astype(int)-f[...,2])>26)&(f[...,3]>150)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)))
    # cuerpo sin el brazo
    P=pre(F[0]);P2=pre(F[-1]);w=(np.clip((Y-312)/6,0,1)*np.clip((285-X)/6,0,1))[...,None];P=P*(1-w)+P2*w
    pi=cv2.dilate(piel(F[0]),np.ones((11,11)));fu=(X<np.interp(Y,[125,150,175,190,260,330],[205,216,226,224,226,226]))&(Y<330)&((pi>0)|(Y>200)&(X<np.interp(Y,[200,230,262,300,330],[219,221,223,221,216])))
    P=P*(1-cv2.GaussianBlur((fu&(Y>131)).astype(np.float32),(0,0),.8)[...,None])
    for f,i in zip(F,IX):
        a,b=[np.array(v,float) for v in llave({k:DI[k] for k in DI},i)] if i not in DI else [np.array(v,float) for v in DI[i]]
        D=np.maximum(elip(H,W,a),elip(H,W,b));D=np.maximum(D,tubo(H,W,[a[:2],b[:2]],5.5));s=f[...,:3].astype(int);cl=((s.min(-1)>128)&(s.max(-1)-s.min(-1)<40)&(np.abs(X-(a[0]+b[0])/2)<26)&(np.abs(Y-(a[1]+b[1])/2)<abs(a[1]-b[1])/2+4)&(36<i<43))&(np.maximum(elip(H,W,a-[0,0,3,3,0]),elip(H,W,b-[0,0,3,3,0]))<.5)&~(tubo(H,W,[a[:2],b[:2]],4.5)>.5);D*=1-cv2.GaussianBlur(cv2.dilate(cl.astype(np.uint8),np.ones((3,3))).astype(np.float32),(0,0),.5);M=(a[:2]+b[:2])/2;p=piel(f).astype(np.float32)
        man=tubo(H,W,[M],[24])*p if i<45 else 0*p;D=np.maximum(D,cv2.GaussianBlur(man,(0,0),.5))
        br=p*(X<np.interp(Y,[120,150,175,190,400],[214,224,229,228,232]))*(Y>128)*(Y<345);br=cv2.GaussianBlur(cv2.morphologyEx(br,cv2.MORPH_CLOSE,np.ones((5,5))),(0,0),.7)
        n,l,st,_=cv2.connectedComponentsWithStats((np.maximum(br,D)>.4).astype(np.uint8));ok=(l==1+np.argmax(st[1:,4])).astype(np.float32);ok=cv2.dilate(ok,np.ones((3,3)))
        R.append((pre(f),np.maximum(br,D)*ok,D,M,a[:2],b[:2],(a[3],b[3])))
    return P,R
def llave_i(K,i):return llave(K,i)
def cuadro(P,r,i,q,ua,fr):
    """q 0 abajo .. 1 cruzado"""
    f,A,D,M,a,b,ry=r;H,W=A.shape;Y,X=np.mgrid[:H,:W].astype(np.float32)
    th=np.radians(-8*q);ph=np.radians(-17*q);t=np.array([50.,-15.])*q
    h=cv2.distanceTransform((D<.5).astype(np.uint8),cv2.DIST_L2,5);E=llave({32:(180,262),36:(183,262),38:(184,258),40:(182,254),42:(185,250),48:(185,250)},i);hE=max(14.,h[int(E[1]),int(E[0])]);w=np.clip(1.06-h/hE,0,1);w=cv2.GaussianBlur(SU(w).astype(np.float32),(0,0),3).astype(np.float32)
    def disp(x,y):
        s=SU(np.clip((y-142)/60,0,1))*th;dx,dy=x-HO[0],y-HO[1];ax=np.cos(s)*dx-np.sin(s)*dy-dx;ay=np.sin(s)*dx+np.cos(s)*dy-dy
        cx,cy=x-M[0],y-M[1];bx=np.cos(ph)*cx-np.sin(ph)*cy-cx+t[0];by=np.sin(ph)*cx+np.cos(ph)*cy-cy+t[1];v=cv2.remap(w,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR);v=v
        return ax*(1-v)+bx*v,ay*(1-v)+by*v
    u,v=X.copy(),Y.copy()
    for _ in range(90):
        a_,b_=disp(u,v);u=u*.72+(X-a_)*.28;v=v*.72+(Y-b_)*.28
    D3=cv2.dilate((D>.15).astype(np.uint8),np.ones((5,5))).astype(np.float32);D3=cv2.GaussianBlur(D3,(0,0),.7)
    y0=np.interp(i,[32,36,38,40],[226,236,246,262]);cor=np.clip((Y-(y0-(X-178)*np.interp(i,[32,36,38,40],[.85,.7,.4,.1])))/7,0,1) if i<41 else 1.
    L=f*(A*(1-D3)*cor)[...,None] if i<41 else f*(A*(1-D3))[...,None]
    if i>=41:
        yt=a[1]-ry[0];x_,r_=np.interp(i,[41,42,44,48],[193,193,184,182]),np.interp(i,[41,42,44,48],[13.5,13.5,8.5,8.]);g=pre(np.dstack([tapa(des(f),D3>.05,4)[...,:3],np.full((H,W),255,np.uint8)]));L=sobre(L,g*tubo(H,W,[(x_,yt-6),(x_,yt+12)],r_,.8)[...,None])
    if i>=41:
        m=pol(H,W,[llave(MU,i)],3)*(1-np.clip(D*1.5,0,1))*cv2.GaussianBlur((f[...,0]-f[...,2]>26).astype(np.float32),(0,0),1.);L=(encender(L/255.,[(m,fibras((H,W),80),.85)],.34+.6*q)*255).astype(np.float32)
    g=lambda z:np.clip(cv2.remap(z.astype(np.float32),u.astype(np.float32),v.astype(np.float32),cv2.INTER_CUBIC),0,255)
    # el disco viaja rígido (sin la red deformada)
    Mx=np.float32([[np.cos(ph),-np.sin(ph),0],[np.sin(ph),np.cos(ph),0]]);Mx[:,2]=M+t-Mx[:,:2]@M;Ld=np.clip(cv2.warpAffine(f*D[...,None],Mx,(W,H),flags=cv2.INTER_CUBIC),0,255)
    z=g(L);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);Ld[...,:3]=np.minimum(Ld[...,:3],Ld[...,3:]);# lo que el disco tapaba del brazo de arriba sale de un cuadro con el brazo libre
    fu,Au,Du=ua[:3];Lu=fu*(Au*(1-Du)*np.clip((262-Y)/10,0,1))[...,None];mu=pol(H,W,[llave(MU,41)],3)*cv2.GaussianBlur((fu[...,0]-fu[...,2]>26).astype(np.float32),(0,0),1.);Lu=(encender(Lu/255.,[(mu,fibras((H,W),80),.85)],.34+.6*q)*255).astype(np.float32)
    uu,vv=X.copy(),Y.copy()
    for _ in range(8):
        s=SU(np.clip((vv-142)/60,0,1))*th;dx,dy=uu-HO[0],vv-HO[1];uu,vv=X-(np.cos(s)*dx-np.sin(s)*dy-dx),Y-(np.sin(s)*dx+np.cos(s)*dy-dy)
    Lu=np.clip(cv2.remap(Lu,uu.astype(np.float32),vv.astype(np.float32),cv2.INTER_CUBIC),0,255);Lu[...,:3]=np.minimum(Lu[...,:3],Lu[...,3:])
    if i>41:return sobre(z,P),Ld,np.array([M+t,M+t+Mx[:,:2]@(a-[0,ry[0]]-M),M+t+Mx[:,:2]@(b+[0,ry[1]]-M)])
    # antebrazo: el del brazo colgado, girado del codo al puño
    E0=np.array([186.,252.]);W0=np.array([181.,334.]);ff,Af=fr[0],fr[1]*(1-fr[2])
    ds=max(np.hypot(*(M-np.array([184.,254.]))),1);of=np.interp(i,[32,37,40],[-22,-15,-2]);R=np.array([[np.cos(ph),-np.sin(ph)],[np.sin(ph),np.cos(ph)]]);we=M+t+R@np.array([of,5.])
    sE=th;d=np.array([184.,256.])-HO;Ee=HO+np.array([np.cos(sE)*d[0]-np.sin(sE)*d[1],np.sin(sE)*d[0]+np.cos(sE)*d[1]])
    mk=Af*tubo(H,W,[(188,257),(190,272),(188,295),(181,336)],[15.5,20.5,21,13],.8)*np.clip((342-Y)/4,0,1);u0=(W0-E0);l0=np.hypot(*u0);u0/=l0;v1=we-Ee;l1=np.hypot(*v1);v1/=l1;g_=np.arctan2(v1[1],v1[0])-np.arctan2(u0[1],u0[0]);an=np.array([-u0[1],u0[0]]);k=np.clip(1.02-.0*q,.9,1.1)
    G=np.array([[np.cos(g_),-np.sin(g_)],[np.sin(g_),np.cos(g_)]])@(np.outer(u0,u0)*(l1/l0)+np.outer(an,an)*k);Mf=np.c_[G,Ee-G@E0].astype(np.float32);Fa=np.clip(cv2.warpAffine(ff*mk[...,None],Mf,(W,H),flags=cv2.INTER_AREA if l1<l0 else cv2.INTER_CUBIC),0,255);Fa[...,:3]=np.minimum(Fa[...,:3],Fa[...,3:])
    return sobre(Fa,sobre(Lu,P)),Ld,np.array([M+t,M+t+Mx[:,:2]@(a-[0,ry[0]]-M),M+t+Mx[:,:2]@(b+[0,ry[1]]-M)])
def claves():
    P,R=fuente();o=[];C=[];G=[]
    for r,i in zip(R,IX):
        q=SU(np.clip((R[0][3][1]-r[3][1]-8)/(R[0][3][1]-R[-1][3][1]-8),0,1));f,l,c=cuadro(P,r,i,q,R[IX.index(41)],R[0]);o.append(f);G.append(l);C.append(c)
    return o,G,np.array(C)
def pesa(G,C,y):
    """mancuerna y puño enteros entre dos cuadros, alineados por los dos discos"""
    H,W=G[0].shape[:2];j=min(int(y),len(G)-2);t=y-j;c=C[j]*(1-t)+C[j+1]*t;w=float(np.clip((t-.47)/.06,0,1));o=np.zeros((H,W,4),np.float32)
    for q,v in((j,1-w),(j+1,w)):
        if v<=0:continue
        k=C[q];u=k[2]-k[1];n=c[2]-c[1];l,m=np.hypot(*u),np.hypot(*n)
        if l<5:A=np.eye(2)
        else:
            g=np.arctan2(n[1],n[0])-np.arctan2(u[1],u[0]);e=u/l;A=np.array([[np.cos(g),-np.sin(g)],[np.sin(g),np.cos(g)]])@(np.eye(2)+(m/l-1)*np.outer(e,e))
        o+=v*np.clip(cv2.warpAffine(G[q],np.c_[A,(c[1]+c[2])/2-A@((k[1]+k[2])/2)].astype(np.float32),(W,H),flags=cv2.INTER_CUBIC),0,255)
    o[...,:3]=np.minimum(o[...,:3],o[...,3:]);return o
def todo():
    o,L,C=claves();D=np.hypot(*np.diff(C[:,0],axis=0).T);print(D.round(1));D=D+.1*D.mean();S=Paso(o,56,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(108);G=[]
    for i in range(108):
        p,y=S(PS[i]);p=sobre(pesa(L,C,y),p);p=cv2.warpAffine(p,np.float32([[1,0,0],[0,1,.1*np.sin(i*.8)+15]]),(560,752));G.append(orilla.orilla(des(p)))
    guardar(np.stack(G),[42,42,41]*36,'rA/curl-martillo-cruzado.webp',90)
if __name__=='__main__':
    if len(sys.argv)<2:todo()
    else:
        o,L,C=claves();J=eval(sys.argv[2]);ver([des(sobre(pesa(L,C,j),o[int(round(j))])) for j in J],'va1/c.jpg',6,2.2,0,caja=eval(sys.argv[3]) if len(sys.argv)>3 else (120,110,350,420))
