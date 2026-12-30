# 92 H: apertura en poleas al medio. Cable recto de la polea a la mano, con el herraje real (argolla y tope) de la toma.
exec(open('t81.py').read().split("\nif __name__")[0])
ix=[0,2,4,6,8,10,12,14,16,18,20,24];P=[lienzo(f) for f in carga('apertura-en-poleas-al-medio',ix)];k=[0,3,6,9,12,14,16,18,20,24]
# herraje: del último cuadro, lado derecho (argolla y tope sobre transparente)
ult=np.clip(P[-1],0,255).copy();herr=np.zeros_like(ult)
x0,y0,x1,y1=444,240,478,264;herr[y0:y1,x0:x1]=ult[y0:y1,x0:x1]
# la toma de t=0 y t=2 no trae la correa de arriba del agarre izquierdo: se toma la de t=4
def correa(A1,B1):
    zz=np.zeros((752,560),np.float32);cv2.fillPoly(zz,[np.int32([(123,223),(147,216),(153,220),(150,224),(127,230)])],1);tira=P[2]*cv2.GaussianBlur(zz,(3,3),0)[...,None]
    a0,b0=np.array([124.,226.]),np.array([150.,220.]);va,vb=b0-a0,np.array(B1,float)-np.array(A1,float);e=np.linalg.norm(vb)/np.linalg.norm(va);t=np.arctan2(vb[1],vb[0])-np.arctan2(va[1],va[0]);R_=e*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return cv2.warpAffine(tira,np.float32(np.column_stack([R_,np.array(A1,float)-R_@a0])),(560,752),flags=cv2.INTER_LINEAR)
P[0]=mezcla(P[0],correa((110,219),(134,217)));P[1]=mezcla(P[1],correa((115,221),(137,219)))
I=[(95,220),(103,223),(125,233),(168,246),(219,251),(256,253),(286,251),(299,250),(303,250),(303,250)];D=[(503,228),(518,231),(545,239),(556,250),(542,254),(524,255),(503,255),(481,252),(470,252),(471,252)];EI=[221,222,227,230,231,231,231,230,230,230];ED=[230,233,241,248,249,248,244,241,239,239]
D=[(x-27,y) for x,y in D]
I=[(x-dx,y) for (x,y),dx in zip(I,[20,20,20,18,14,10,8,8,8,8])]   # a la izquierda se deja la argolla de la toma, con las dos correas
P=sincorrea(P,ix,{t:[(i,(0,a)),(d,(562,b))] for t,i,d,a,b in zip(k,I,D,EI,ED)},ancho=9,desde=2)
Y,X=np.mgrid[:752,:560].astype(np.float32);R6=np.clip(P[6][...,:3]-34,0,255)*(pol([(300,166),(322,156),(384,158),(394,180),(392,212),(372,226),(318,226),(302,206)],5.)[...,:1])*((P[6][...,1]<P[6][...,0]*.55)[...,None])
for i_,(dx,am) in enumerate([(-3,.8),(-3,.8),(-1,.8),(-1,.8),(0,.62),(0,.3)]):
    f=P[i_];sh=((f[...,:3].max(2)<95)&(f[...,3]>200)|(f[...,1]<f[...,0]*.6)).astype(np.float32);sh=cv2.GaussianBlur(cv2.morphologyEx(sh,cv2.MORPH_OPEN,np.ones((3,3))),(3,3),0)[...,None];P[i_]=np.dstack([np.maximum(f[...,:3],np.minimum(f[...,:3]*.5+cv2.warpAffine(R6,np.float32([[1,0,dx],[0,1,0]]),(560,752))*am,f[...,3:]))*sh+f[...,:3]*(1-sh),f[...,3]])
pos=np.array([[[np.interp(t,k,[p[v] for p in Q]) for v in(0,1)] for Q in(I,D)] for t in ix])
import torre as TT
H,W=752,560;N=len(P)-1;kk,cx,piso,fy,ks,polea,pol_=.62,335,640,20,.6,48,(206,214)
M=np.float32([[kk,0,280-kk*cx],[0,kk,piso+fy-kk*712]]);P=[cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_AREA).clip(0,255) for p in P]
ty=piso-ks*705;xi=6-ks*14;R=[(xi+pol_[0]*ks,ty+pol_[1]*ks),(559-xi-pol_[0]*ks,ty+pol_[1]*ks)]
def fin(p,x):
    q=INDICE(x) if x is not None else p[1];p=p if x is not None else p[0];t=TT.torre(50*q/N);t=mezcla(baja_y(t*pol([(192,112),(224,112),(224,192),(192,192)]),polea),t);t=TT.poner(t,ks,xi,ty);z=mezcla(t,t[:,::-1]);d_=[]
    for w in R:z=mezcla(rueda(w[0],w[1],9),rect(w[0]-9,w[1]-15,w[0]+9,w[1]+15,(44,46,50),.4),z)
    for a,w in enumerate(R):
        m=M@np.array([np.interp(q,range(N+1),pos[:,a,0]),np.interp(q,range(N+1),pos[:,a,1]),1.]);w=np.array(w,float);d=(w-m)/np.linalg.norm(w-m)
        if a==0:
            d_.append(cable(np.zeros((H,W,4),np.float32),w,m,1.5,(40,38,40)));continue
        # herraje: punto de origen (449,253) con eje hacia el tope (472,250)
        o=np.array([449.,253.]);e=np.array([23.,-3.]);e/=np.linalg.norm(e);n_=np.array([-e[1],e[0]]);nd=np.array([-d[1],d[0]])
        if nd[1]<0: nd=-nd   # que no quede boca abajo
        if n_[1]<0: n_=-n_
        A=np.column_stack([d,nd])@np.column_stack([e,n_]).T*kk;tr=m-A@o
        h=cv2.warpAffine(herr,np.float32(np.column_stack([A,tr])),(W,H),flags=cv2.INTER_LINEAR)
        L=cable(np.zeros((H,W,4),np.float32),w,m+d*16,1.5,(40,38,40));d_.append(mezcla(h,L))
    bajo=np.zeros((H,W,4),np.float32)   # el cable vertical de cada torre llega hasta la polea
    for x_ in(127.3,431.7):bajo=cable(bajo,np.array([x_,R[0][1]+8]),np.array([x_,478.]),1.1,(48,48,50))
    z=mezcla(z,bajo)
    return mezcla(d_[0],p,d_[1],z)
if os.environ.get('VER'):
    for n in (0,4,8,11): pass
sale('apertura-en-poleas-al-medio',P,fin=fin)
