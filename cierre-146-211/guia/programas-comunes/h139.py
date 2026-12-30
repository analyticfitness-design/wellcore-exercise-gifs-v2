"""139 H, curl martillo en polea con cuerda (Dann). Base: la toma de tríceps en polea con cuerda (misma figura y agarre neutro).
Se quita la máquina y la cuerda de arriba, la cuerda se voltea hacia la polea baja de la torre real y el rojo pasa del tríceps al bíceps."""
import sys,numpy as np,cv2
sys.path.insert(0,'/root/w/t3')
from reparar import leer,guardar
from torre import torre,poner
from t81 import pre,mezcla
F,D=leer('m/extension-de-triceps-en-polea-con-cuerda.webp');F=[np.asarray(f,np.float32).copy() for f in F];N=len(F);Hh,W=752,560
# cuadro: mano (centro del puño cercano)
HAND={0:(268,202),3:(268,202),6:(266,214),9:(279,264),12:(279,306),15:(266,347),18:(252,372),21:(234,392),24:(223,402),
      27:(222,403),30:(221,400),33:(220,399),36:(234,394),39:(255,370),42:(268,340),45:(273,299),48:(273,270),49:(276,240),50:(265,213)}
ELB={0:(228,288),3:(228,288),6:(225,286),9:(200,296),12:(188,298),15:(187,297),18:(185,294),24:(188,291),33:(188,291),39:(187,296),42:(187,299),45:(190,300),48:(198,300),49:(212,296),50:(224,292)}
def interp(T,x):
    k=sorted(T);x=x%N
    xs=[k[-1]-N]+k+[k[0]+N];v=[T[k[-1]]]+[T[i] for i in k]+[T[k[0]]]
    return np.array([np.interp(x,xs,[p[j] for p in v]) for j in(0,1)])
S0,Sa,Sb=(243,299),(233,386),(214,382)     # puntas de la cuerda en la toma (cuadro 24)
KT,TX,TY=.99,-9,16;PL=np.array([342*KT+TX,628*KT+TY])
def unp(f):
    a=f[...,3:]/255;return (f[...,:3]/np.maximum(a,1e-3)).clip(0,255).astype(np.uint8)
def lab(f): return cv2.cvtColor(unp(f),cv2.COLOR_RGB2LAB).astype(np.float32)
def pol(p,soft=0.):
    m=np.zeros((Hh*4,W*4),np.uint8);cv2.fillPoly(m,[(np.array(p,np.float32)*4).astype(np.int32)],255)
    m=cv2.resize(m,(W,Hh),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),soft) if soft else m
def piel(f):
    l=lab(f);m=((l[...,1]>137)&(l[...,0]>38)&(f[...,3]>110)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    return m
def limpia(f,H,i):
    """quita la máquina; devuelve (figura, zona donde estaban la cuerda, el cable y las bolas)"""
    q=f.copy();q[:,298:]=0;q[440:525,268:]=0;q[525:,266:]=0
    c={0:(279,135),6:(280,150),9:(278,160),12:(275,215),15:(269,262),18:(258,287),21:(250,300),24:(243,300),33:(242,300),
       39:(259,290),42:(267,252),45:(276,205),48:(280,155),49:(281,143)}
    C=interp(c,i)
    z=pol([H+(-30,-6),H+(24,-6),C+(24,0),C+(24,-30),(318,20),(258,20),C+(-30,-20),C+(-30,6)])
    K=H+(1,25);kn=np.zeros((Hh,W),np.float32);cv2.ellipse(kn,(int(K[0]-5),int(K[1]+1)),(31,21),0,0,360,1,-1)
    z=np.maximum(z,kn)
    if H[1]>335: z=np.maximum(z,pol([(196,386),(300,386),(300,540),(196,540)]))
    z[:192,:240]=0;z[:150,:262]=0          # cabeza, pelo y barba no se tocan
    return q,z
def halo(f):
    a=f[...,3];u=unp(f);f[(a<120)&(u.min(2)>185)]=0;return f
def brazo(q,H,E):
    l=lab(q);sk=((l[...,1]>137)&(l[...,0]>52)&(q[...,3]>110)).astype(np.uint8)
    sk=cv2.morphologyEx(sk,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    sk=cv2.morphologyEx(sk,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    r=np.zeros((Hh,W),np.uint8)
    cv2.line(r,tuple(E.astype(int)),tuple(H.astype(int)),1,44)
    cv2.ellipse(r,tuple(H.astype(int)),(28,22),0,0,360,1,-1)
    cv2.ellipse(r,tuple((H+(-24,-4)).astype(int)),(20,20),0,0,360,1,-1)
    r[:H[1].astype(int)-24 if H[1]>300 else 0]=r[:H[1].astype(int)-24 if H[1]>300 else 0]
    m=sk&r
    m=cv2.dilate(m,np.ones((2,2),np.uint8)).astype(np.float32)
    return cv2.GaussianBlur(m,(0,0),.7)*(q[...,3]>20)
BORDE={12:([-70,-55,-40,-28,-12],[17,17.5,17,16,15]),13:([-62,-50,-37,-25,-12],[12,13.5,15.5,17,18]),
       15:([-56,-44,-31,-21,-12],[-10,-1,5,12.5,18]),17:([-46,-31,-21,-16,-10],[-11,-4,5,10,16]),19:([-40,-31,-21,-15,-10],[-15,-5,5,14,18]),
       37:([-37,-27,-19,-12],[-20,-7,5,12]),39:([-46,-37,-25,-17,-10],[-15,-7.5,1,11,17]),41:([-69,-50,-37,-25,-17,-10],[-10,-1,4,10,15,18]),
       43:([-62,-50,-37,-25,-12],[6,7.5,9.5,11,15])}
_dx=np.arange(-72,-7,4.)
def borde_brazo(i):
    for lo,hi in((12,20),(36,44)):
        if lo<=i<=hi:
            k=[j for j in sorted(BORDE) if lo-1<=j<=hi+1]
            V=np.array([np.interp(_dx,*BORDE[j]) for j in k])
            return np.array([np.interp(i,k,V[:,c]) for c in range(len(_dx))])
def sin_brazo_atras(q,i,H):
    c=borde_brazo(i)
    if c is None: return q
    xs=np.arange(W)-H[0];y1=H[1]+np.interp(xs,_dx,c)+1.0
    yy=np.arange(Hh)[:,None].astype(np.float32);xx=np.arange(W)[None,:].astype(np.float32)
    bajo=np.clip(yy-y1[None,:],0,1)*(yy<y1[None,:]+34)*((xs>=-90)&(xs<=-10))[None,:]
    e=np.clip(219-(yy-290)*.13,207,219)               # borde del pecho a la cintura
    _l0=lab(q);fuera=bajo*np.clip(xx-e+.5,0,1)*((_l0[...,1]>131)|(yy<368))   # el pantalón no se toca
    q=q*(1-fuera[...,None])
    l=lab(q);piel_=((l[...,1]>134)&(l[...,0]>30)&(q[...,3]>60)).astype(np.uint8)
    piel_=cv2.dilate(piel_,np.ones((3,3),np.uint8))
    dentro=bajo*(1-fuera)*piel_*(xx>e-30)
    camisa=np.array([30,30,32],np.float32)*q[...,3:]/255
    q[...,:3]=q[...,:3]*(1-dentro[...,None])+camisa*dentro[...,None]
    return q
# placa: cuadro 0 limpio, para reponer el torso, el pantalón y la pierna
_q,_z=limpia(F[0],np.array(HAND[0],np.float32),0);PLACA=halo(_q.copy())
_l=lab(PLACA);PLACA[:330][(_l[:330,:,1]>135)&(np.arange(W)[None,:]>178)]=0;PLACA[:296]=0
_g0=cv2.cvtColor(unp(F[0]),cv2.COLOR_RGB2GRAY).astype(np.float32)*(F[0][...,3]/255)
def figura(i):
    H=interp(HAND,i);E=interp(ELB,i);q,z=limpia(F[i],H,i)
    g=cv2.cvtColor(unp(F[i]),cv2.COLOR_RGB2GRAY).astype(np.float32)*(F[i][...,3]/255)
    (dx,dy),_=cv2.phaseCorrelate(_g0[430:620,100:215],g[430:620,100:215])
    p=cv2.warpAffine(PLACA,np.float32([[1,0,dx],[0,1,dy]]),(W,Hh))
    # el pecho y la camisa del cuadro se conservan: la cuerda solo se borra por fuera del cuerpo
    borde=W-1-np.argmax((p[...,3]>128)[:,::-1],1)
    if H[1]>335:    # hasta la cintura queda el pecho de la toma
        e0=196+int(np.median(np.argmax(F[i][272:294,196:,3]<128,1)));z[200:298,:e0+4]=0
    zs=cv2.GaussianBlur(z.astype(np.float32),(0,0),1.2)
    m=brazo(q,H,E)
    w=(zs*(1-m))[...,None]
    if H[1]>335: w[200:298,:e0+4]=0
    q0=q.copy()
    q=q*(1-w)+p*w
    if H[1]>335:    # borde del torso: una línea limpia desde el de la toma hasta el del pantalón
        e1=float(borde[392])
        base=p*(1-q0[...,3:]/255)+q0
        X=np.arange(W,dtype=np.float32)
        for y in range(298,392):
            e=e0+(e1-e0)*(y-298)/94.
            c=np.clip(e+.5-X,0,1)[:,None]
            fila=base[y]*c;fila[:175]=q[y,:175]
            q[y]=fila*(1-m[y][:,None])+q0[y]*m[y][:,None]
    q=sin_brazo_atras(q,i,H)
    c=borde_brazo(i)
    if c is not None and H[1]>335:    # cadera y muslo: los de la placa limpia, con solo el brazo de adelante encima
        y1=H[1]+np.interp(np.arange(W)-H[0],_dx,c)+1.0
        cerca=brazo(q0,H,E)*np.clip(np.where(np.arange(W)>H[0]-25,np.interp(np.arange(W),[H[0]-25,H[0]-12],[np.interp(H[0]-25,np.arange(W),y1),H[1]+40]),y1)[None,:]+1.5-np.arange(Hh)[:,None],0,1)
        cerca*=(unp(q0).min(-1)<165)
        r=(slice(356,470),slice(188,244))
        q[r]=p[r]*(1-cerca[r][...,None])+q0[r]*cerca[r][...,None]
        ancho=cv2.dilate((cerca>.3).astype(np.uint8),np.ones((5,5),np.uint8))
        for y in range(330,356):
            e=int(219-(y-290)*.13)+1
            q[y,e:244]*=ancho[y,e:244][:,None]
    if H[1]>335:    # muesca que dejó la bola en el borde de abajo del puño
        x0,y0=int(H[0])-22,int(H[1])+6;r=(slice(y0,y0+22),slice(x0,x0+24))
        al=q[y0-4:y0+26,x0-4:x0+28,3];cl=cv2.morphologyEx((al>128).astype(np.uint8),cv2.MORPH_CLOSE,el(7))
        falta=((cl>0)&(al<=128)).astype(np.uint8)
        if falta.any():
            u=unp(q[y0-4:y0+26,x0-4:x0+28]);u=cv2.inpaint(u,falta*255,3,cv2.INPAINT_TELEA)
            a2=np.where(falta>0,255,al);v=q[y0-4:y0+26,x0-4:x0+28]
            v[...,:3]=np.where(falta[...,None]>0,u,v[...,:3]);v[...,3]=a2
    if H[1]>300:    # borde de abajo de la muñeca, sin dientes
        x0,y0=int(H[0])-34,int(H[1])+2;v=q[y0:y0+28,x0:x0+30]
        al=v[...,3];s_=cv2.GaussianBlur(al,(0,0),1.2)/255
        nuevo=np.minimum(al,np.clip((s_-.55)*2.4+.55,0,1)*255)
        v[...,:3]*=(nuevo/np.maximum(al,1))[...,None];v[...,3]=nuevo
    # restos sueltos
    n,lb,st,_=cv2.connectedComponentsWithStats((q[...,3]>12).astype(np.uint8),8)
    big=1+np.argmax(st[1:,4]);q[(lb!=big)&(lb>0)]=0
    return halo(q)
# ---- músculo
def elipse(c,u,a,b,soft):
    m=np.zeros((Hh*4,W*4),np.uint8);ang=np.degrees(np.arctan2(u[1],u[0]))
    cv2.ellipse(m,(int(c[0]*4),int(c[1]*4)),(int(a*4),int(b*4)),ang,0,360,255,-1)
    return cv2.GaussianBlur(cv2.resize(m,(W,Hh),interpolation=cv2.INTER_AREA).astype(np.float32)/255,(0,0),soft)
def musculo(q,i,flex):
    H=interp(HAND,i);E=interp(ELB,i);S=np.array([188.,222.])
    l=lab(q);L,a,b=l[...,0],l[...,1],l[...,2]
    zona=pol([(150,190),(225,190),(262,250),(262,318),(150,325)],3)
    sk=((a>134)&(L>35)&(q[...,3]>60)).astype(np.float32)
    ref=sk*(a<153)*(zona>.01)
    def media(x):return cv2.GaussianBlur((x*ref).astype(np.float32),(0,0),22)/np.maximum(cv2.GaussianBlur(ref.astype(np.float32),(0,0),22),1e-4)
    ar,br=media(a),media(b)
    w=np.clip((a-(ar+3))/10,0,1)*zona*sk
    w=cv2.GaussianBlur(w.astype(np.float32),(0,0),.8)*sk
    a2=a*(1-w)+np.minimum(a,ar+2)*w;b2=b*(1-w)+np.minimum(b,br+2)*w
    u=E-S;Lu=np.linalg.norm(u);u=u/Lu;n=np.array([u[1],-u[0]])
    if n[0]<0:n=-n
    v=H-E;Lv=np.linalg.norm(v);v=v/Lv;m=np.array([v[1],-v[0]])
    if m[1]>0:m=-m
    bic=elipse(S+u*Lu*.64+n*9,u,Lu*.30,8.5,3.2)
    bra=elipse(E+v*Lv*.24+m*5,v,Lv*.25,6.0,2.6)*.85
    mask=np.maximum(bic,bra)*sk*(.42+.58*flex)
    mask=mask*np.clip((L-35)/60,0,1)
    a3=a2+mask*(184-a2);b3=b2+mask*(163-b2);L3=L*(1-.07*mask)
    out=cv2.cvtColor(np.dstack([L3,a3,b3]).clip(0,255).astype(np.uint8),cv2.COLOR_LAB2RGB).astype(np.float32)
    cambia=((w>.02)|(mask>.02))[...,None]
    al=q[...,3:]/255
    q2=q.copy();q2[...,:3]=np.where(cambia,out*al,q[...,:3])
    return q2
# ---- cuerda, cable y bolas
_s=F[24]
_l=lab(_s)
CUERDA=halo(_s.copy())*((pol([(236,296),(250,296),(245,335),(241,388),(228,388),(229,352),(218,390),(206,386),(227,336),(235,318)])*(~(((_l[...,1]>135)&(_l[...,0]>36))|((_l[...,1]>131)&(_l[...,2]>131)))))[...,None])
def bola():
    s=halo(F[45].copy());l=lab(s)
    m=((l[...,1]<136)|(l[...,0]<34)).astype(np.float32)*pol([(243,322),(250,316),(262,319),(268,316),(286,316),(291,324),(290,336),(281,343),(270,342),(264,338),(257,344),(248,341),(243,333)],.5)
    par=(s*m[...,None])[::-1].copy()          # volteada: lo que se veía abajo queda arriba
    cy=(Hh-1)-330.0;cx=267.0
    for hx,hy in((257,0),(278,0)):
        br=elipse((hx-2,cy-6.5),(1,-.35),4.2,2.0,1.1)*.32*(par[...,3]/255)
        par[...,:3]+=br[...,None]*(150-par[...,:3]*.5)
    u=par[...,:3]*255/np.maximum(par[...,3:],1);claro=(u.min(-1)>72)&(par[...,3]>0)
    par[...,:3]=np.where(claro[...,None],par[...,:3]*.22,par[...,:3])
    return par.clip(0,255),np.array([cx,cy])
BOLA,BC=bola()
def mover(img,d):return cv2.warpAffine(img,np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,Hh),flags=cv2.INTER_CUBIC).clip(0,255)
def cable(p0,p1):
    k=4;c=np.zeros((Hh*k,W*k),np.uint8);h=np.zeros_like(c)
    cv2.line(c,tuple((p0*k).astype(int)),tuple((p1*k).astype(int)),255,int(3.6*k),cv2.LINE_AA)
    cv2.line(h,tuple((p0*k-(k,0)).astype(int)),tuple((p1*k-(k,0)).astype(int)),255,int(1.0*k),cv2.LINE_AA)
    c=cv2.resize(c,(W,Hh),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    h=cv2.resize(h,(W,Hh),interpolation=cv2.INTER_AREA).astype(np.float32)/255*.5
    col=np.full((Hh,W,3),40,np.float32)*(1-h[...,None])+120*h[...,None]
    return np.dstack([col*c[...,None],c*255])
def largo(i):
    H=interp(HAND,i);u=PL-H;u/=np.linalg.norm(u);return np.linalg.norm(PL-(H+(0,13)+86*u))
Ls=[largo(i) for i in np.arange(0,N,.5)];LMIN,LMAX=min(Ls),max(Ls)
el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
Y,X=np.mgrid[:Hh,:W]
def _torre139(sb):
    t=np.array(poner(torre(sb),.99,-59,5,espejo=True),np.float32);al=t[...,3]
    col=(t[...,:3]*255/np.maximum(al[...,None],1)).clip(0,255).astype(np.uint8)
    m=(al>110).astype(np.uint8)
    nh,lab,st,_=cv2.connectedComponentsWithStats(1-m,connectivity=4)
    hueco=np.isin(lab,[q for q in range(1,nh) if st[q,4]<110])
    m[hueco]=1
    dentro=(cv2.erode(m,el(3))>0)&(al<250)
    col2=cv2.inpaint(col,(al<=110).astype(np.uint8)*255,3,cv2.INPAINT_TELEA)
    col[hueco]=col2[hueco]
    # la pata traía un filo claro
    claro=(Y>=655)&(Y<705)&(X>=375)&(X<440)&(col.min(-1)>110)&(al>0)
    col[claro]=(col[claro]*.38).astype(np.uint8)
    al=np.where(dentro|hueco,255,al)
    t[...,:3]=col*al[...,None]/255.;t[...,3]=al
    t[193:297,270:292]=t[303:304,270:292]
    return t
def torre_(sb):
    return cv2.warpAffine(_torre139(sb),np.float32([[1,0,TX+59],[0,1,TY-5]]),(W,Hh))
def compone(fig,i):
    H=interp(HAND,i);u=PL-H;u/=np.linalg.norm(u)
    D0=H+(0,13)+86*u;Da=H+(6,8);Db=H+(-9,7)
    M=cv2.getAffineTransform(np.float32([S0,Sa,Sb]),np.float32([D0,Da,Db]))
    rope=cv2.warpAffine(CUERDA,M,(W,Hh),flags=cv2.INTER_CUBIC).clip(0,255)
    cab=cable(D0-u*3,PL)
    b1=mover(BOLA,H+(0,-21)-BC)
    sb=float(np.clip((largo(i)-LMIN)/(LMAX-LMIN)*55,0,55))
    return mezcla(fig,b1,rope,cab,torre_(sb)).clip(0,255)
def flexion(i):
    H=interp(HAND,i);return float(np.clip((402-H[1])/200,0,1))
def cuadro(i):
    fig=musculo(figura(i),i,flexion(i));return compone(fig,i),fig
def ver(ids,out,box=(150,90,310,470),z=3):
    o=[]
    for i in ids:
        f,_=cuadro(i)
        g=(f[...,:3]+np.array([150,200,150],np.float32)*(1-f[...,3:]/255)).clip(0,255).astype(np.uint8)
        g=cv2.resize(g[box[1]:box[3],box[0]:box[2]],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC).copy()
        cv2.putText(g,str(i),(5,20),0,.7,(0,0,0),2);o.append(g)
    cv2.imwrite(out,np.hstack(o)[...,::-1])
if __name__=='__main__':
    ver([int(x) for x in sys.argv[1:]] or [0,9,15,24,42],'h139/p.jpg')

def final(dest='r81/curl-martillo-en-polea-con-cuerda.webp',ini=30):
    import vfi,os
    from entre24 import des
    c='h139/figs.npz'
    if os.path.exists(c): z=np.load(c);FIG=z['fig'];MID=z['mid']
    else:
        FIG=np.array([musculo(figura(i),i,flexion(i)) for i in range(N)],np.float32)
        MID=np.array([vfi.medio(FIG[i],FIG[(i+1)%N],.5) for i in range(N)],np.float32)
        np.savez_compressed(c,fig=FIG,mid=MID)
    out=[];Dm=[]
    for k,i in enumerate([(ini+j)%N for j in range(N)]):
        for fig,x in((FIG[i],i),(MID[i],i+.5)):
            f=des(compone(fig,x).clip(0,255));d=[42,42,41][len(out)%3]
            if out and np.array_equal(out[-1],f):Dm[-1]+=d
            else:out.append(f);Dm.append(d)
    guardar(out,Dm,dest,q=82)
    print(len(out),'cuadros',sum(Dm),'ms',os.path.getsize(dest)//1024,'KB')
