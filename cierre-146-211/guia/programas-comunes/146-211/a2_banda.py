"""161 extensión de tríceps con banda. python3 a2_banda.py h|m [foto]"""
import sys
from a2_lib import *
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
C=dict(m=dict(s='extension-de-triceps-en-polea-con-cuerda-mujer',K=[0,3,4,5,6,7,8,9,10,11,12,14,16],y0=306,ytela=310,front=[(0,239),(168,239),(176,206),(200,212),(215,222),(230,231),(246,230),(258,223),(270,219),(752,219)],
   pun={0:[(258,186),(231,197)],4:[(271,214),(242,220)],6:[(274,249),(247,256)],8:[(274,287),(247,300)],10:[(264,313),(236,320)],12:[(249,345),(225,350)],16:[(231,381),(215,386)]},
   pie=[(131,664),(131,650),(136,622),(142,619),(158,628),(160,612),(188,612),(192,622),(197,630),(206,634),(214,637),(217,645),(216,651),(230,656),(239,661),(240,668),(234,675),(222,679),(205,680.5),(185,678.5),(150,678),(145,670),(146,665)],yp=618),
 h=dict(s='extension-de-triceps-en-polea-con-cuerda',K=[0,5,7,8,9,10,11,12,13,15,17,19,21,23,26],y0=322,ytela=322,front=[(0,241),(172,241),(182,204),(200,210),(225,218),(752,219)],
   pun={0:[(267,199),(241,205)],7:[(279,230),(251,230)],11:[(283,293),(251,293)],15:[(272,343),(243,350)],19:[(253,384),(226,390)],26:[(231,403),(215,403)]},
   pie=[(125,698),(124,685),(127,664),(130,656),(186,640),(190,652),(197,658),(210,664),(224,667),(230,674),(228,682),(222,687),(238,691),(250,695),(255,702),(252,709),(243,714),(225,720),(200,721),(150,719.5),(142,714),(143,701)],yp=655))
def limpio(q):
    c=C[q];F,_=leer('g/'+c['s']+'.webp');F=verde(F);f0=F[0].copy();fx=np.interp(np.arange(H),*zip(*c['front']))[:,None];o=[]
    # pies macizos
    piem=pol(H,W,[c['pie']],.6);
    def base(f,arm=False):
        s=sat(f);m=S(f);piel=cv2.morphologyEx(((s>26)&(m[...,0]>45)&(f[...,3]>120)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)));piel=cv2.morphologyEx(piel,cv2.MORPH_CLOSE,np.ones((3,3)))>0;return piel
    b0=pre(f0);p0=base(f0);k0=((X<=fx)|p0);w0=cv2.GaussianBlur(k0.astype(np.float32),(0,0),.7);b0=b0*w0[...,None]
    dark=np.array([24,24,26],np.float32);pp=pre(f0);pp=np.dstack([pp[...,:3]+dark*(1-pp[...,3:]/255),np.full((H,W),255.)])*piem[...,None]
    zz=np.clip((Y-c['yp'])/3,0,1)[...,None];b0=sobre(pp*zz,b0)
    for i in c['K']:
        f=F[i];p=base(f);k=(X<=fx)|(p&(X<330));w=cv2.GaussianBlur(k.astype(np.float32),(0,0),.7);w=np.where(X<=fx-3,1,w)*(X<330)
        t=pre(f)*np.minimum(w,1)[...,None];y0=c['y0'];d=np.clip((Y-y0)/6,0,1)[...,None]
        br=p&(Y>y0)&(Y<430)&(X>150)
        n,l,st,_=cv2.connectedComponentsWithStats(br.astype(np.uint8));br=np.isin(l,[j for j in range(1,n) if st[j,4]>120 and st[j,1]<y0+14 or 0])
        br=cv2.GaussianBlur(cv2.morphologyEx(br.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5))).astype(np.float32),(0,0),.7)[...,None]
        z=t*(1-d)+b0*d;ar=pre(f)*br;z=np.where(Y[...,None]>y0,ar+z*(1-ar[...,3:]/255),z)
        if q=='h':
            def ext(a,y,d=1):
                k=np.nonzero((a[y,:,3]>128)&(a[y,:,0]-a[y,:,2]<26))[0];return k.min(),k.max()
            (l1,r1),(l2,r2)=ext(t,y0-3),ext(b0,y0+7);cr=[]
            if l1<l2-1:cr.append([(l1+.5,y0-4),(l2+3,y0-4),(l2+3,y0+34),(l2+.8,y0+30)])
            if r1>r2+1 and r1-r2<14:cr.append([(r1+.3,y0-4),(r2-3,y0-4),(r2-3,y0+34),(r2-.2,y0+30)])
            if cr:
                cm=pol(H,W,cr,.7);cu=np.zeros((H,W,4),np.float32);cu[...]=(23,23,25,255);z=sobre(z,cu*cm[...,None])
        g=des(z);u=S(g);bl=(u.min(-1)>150)&(sat(g)<45)&(Y>118)&(Y<600);g[...,3][cv2.dilate(bl.astype(np.uint8),np.ones((3,3)))>0]=0
        o.append(mayor(orilla.orilla(g)))
    return o
def poste(x0,dy=0):
    F,_=leer('g/chop-en-polea-alta-de-rodillas.webp');f=verde(F[0][None])[0];z=pre(f);e=f.shape[1]/560
    z=z if e==1 else a560(f);z=z[:H];z=z.copy()
    m=pol(z.shape[0],W,[[(56,20),(56,650),(28,655),(28,684),(78,684),(108,678),(146,677),(158,674),(158,655),(150,652),(108,570),(105,530),(100,520),(100,20)]],.5);z=z*m[...,None]
    q=z.copy();q[8:67]=z[70:129];q[:8]=0;yy,xx=np.mgrid[:z.shape[0],:W];r=7
    for cx in(66,91):
        a=(yy<8+r)&((xx<cx) if cx<80 else (xx>cx));q[a&(np.hypot(xx-cx,yy-8-r)>r)]=0
    q=pre(mayor(des(q)));q=q[:,::-1];M=np.float32([[1,0,x0-(W-1-79)],[0,1,dy]]);return cv2.warpAffine(q,M,(W,H),flags=cv2.INTER_LINEAR)
def tapa(g,q):
    g=g.copy();n,l,st,_=cv2.connectedComponentsWithStats((g[...,3]<225).astype(np.uint8));k=np.isin(l,[j for j in range(1,n) if st[j,4]<50])
    a=(g[...,3]>150).astype(np.uint8);k|=(cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(7,7)))>a)&(Y<560)&((X<150)|(Y>300))
    if q=='m':
        d=des(g);k|=(d[...,:3].min(-1)>120)&(sat(d)<30)&(Y>88)&(Y<116)&(X>165)&(X<205)&(g[...,3]>60)
        b=(X>184)&(X<210)&(Y>334)&(Y<362)&(sat(g)<26);v=g[...,:3].max(-1);e=np.where(b&(v>40),40/np.maximum(v,1),1)[...,None];g[...,:3]*=e
    if k.any():
        k0=k;k=cv2.dilate(k.astype(np.uint8),np.ones((3,3),np.uint8));f=cv2.inpaint(g[...,:3].clip(0,255).astype(np.uint8),((k>0)|(g[...,3]<200)).astype(np.uint8),3,cv2.INPAINT_TELEA);b=(k>0)&((g[...,3]>200)|k0);g[...,:3][b]=f[b];g[...,3][b]=255
    return g
COL=(92,93,97);LUZ=[(-.5,-.36,(58,59,62)),(.30,.5,(120,121,126)),(-.02,.06,(82,83,87))]
def cinta(a,b,L0=1.):
    a,b=np.array(a,float),np.array(b,float);L=np.linalg.norm(b-a);an=9.6*np.sqrt(L0/L);t=np.linspace(0,1,30)[:,None];P=a+(b-a)*t;u=(b-a)/L
    v=u*.45+np.array([0,.9]);v/=np.linalg.norm(v);T=np.linspace(0,1,14)[1:,None];co=b+u*30*T*(1-T)+v*30*T;return trazo(H,W,np.r_[P,co],an,COL,LUZ)
def go(q,foto=False):
    c=C[q];K=c['K'];P=[pre(g) for g in limpio(q)]
    if foto:o=[]
    XP=360;an=(XP-17.,58.);po=poste(XP)
    ab=[trazo(H,W,[(XP-21,56+d),(XP+21,54+d)],9,COL,[(-.5,-.36,(120,121,126)),(.3,.5,(58,59,62))]) for d in(0,)]
    n=108
    if foto:r=np.linspace(0,1,len(P));G,ix=P,np.arange(len(P),dtype=float)
    else:r=recorrido(n,.44,.07,.47);G,ix=cuadros(P,r)
    k=np.interp(ix,np.arange(len(K)),K);kk=sorted(c['pun']);o=[];mus=MUS[q];km=sorted(mus)
    from musculo import fibras,encender
    from reparar import rojez
    fb=fibras((H,W),80)
    for j,(g,t) in enumerate(zip(G,k)):
        g=tapa(g,q)
        N,Fa=inter(kk,[c['pun'][a] for a in kk],t);e=(t-K[0])/(K[-1]-K[0])
        pg=inter(km,[mus[a] for a in km],t);pi=cv2.GaussianBlur((g[...,0]-g[...,2]>25).astype(np.float32),(0,0),1.);m=pol(H,W,[pg],3)*pi
        from_=rojez(des(g));lv=max(0,(.4+.6*e)-1.3*(from_*m).sum()/max(m.sum(),1));g=np.minimum(encender(g/255.,[(m,fb,.85)],lv),1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:])
        L0=170.;v=0.03*np.sin(2*np.pi*j/8);an2=(an[0]+1,an[1]-2)
        z=sobre(cinta((an[0]+1,an[1]-1.5),N+(0,v),L0),cinta((an[0]+2,an[1]+1.5),Fa+(0,v),L0));z=sobre(ab[0],sobre(z,po));z=sobre(g,z)
        A=np.float32([[ .96,0,42],[0,.96,752*.02+(4 if q=='m' else -6)]]);o.append(des(cv2.warpAffine(z.astype(np.float32),A,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)))
    o=np.stack(o)
    if foto:guardar(o,100,f'va2/banda_{q}.webp')
    else:guardar(o,[42,42,41]*(n//3),f'rB/extension-de-triceps-con-banda{"-mujer" if q=="m" else ""}.webp',90)
MUS=dict(m={0:[(177,214),(190,218),(203,234),(213,250),(221,264),(212,264),(198,254),(184,236)],8:[(168,214),(180,222),(186,240),(187,262),(184,274),(176,262),(168,244),(164,228)],16:[(164,208),(180,214),(192,228),(195,248),(188,274),(180,270),(170,248),(164,228)]},
 h={0:[(163,222),(178,226),(192,246),(205,268),(213,282),(202,282),(180,262),(166,242)],11:[(149,220),(165,226),(176,246),(180,272),(179,292),(168,284),(156,262),(148,242)],26:[(154,220),(172,230),(188,246),(190,262),(180,288),(172,284),(160,264),(153,242)]})
if __name__=='__main__':
    for q in sys.argv[1]:go(q,len(sys.argv)>2)
