"""Capas del Dann en Smith: cuerpo+banco sin máquina, discos rígidos, máquina fija."""
import sys
from a2_lib import *
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
F=verde(leer('g/jm-press-en-banca-en-smith.webp')[0])
def cu(i):
    p=pre(F[i]);o=np.zeros((H,W,4),np.float32);h=min(H,p.shape[0]);o[:h]=p[:h];return o
DN=[-25,-21,-12,0,10,22,36,50,60,72,83,93,102,106,106,107,107,107];DF=[-19,-15,-9,0,8,18,29,39,47,57,65,73,79,83,83,83,83,83];DX=[-1,-1,0,0,0,1,1,1,2,2,2,2,3,3,3,3,3,3]
_pol=pol
def rect(P,s=.5):
    m=np.zeros((H,W),np.uint8)
    for q in P:cv2.fillPoly(m,[np.round(np.array(q,float)*16).astype(np.int32)],255,cv2.LINE_AA,4)
    m=m.astype(np.float32)/255;return cv2.GaussianBlur(m,(0,0),s) if s>.1 else m
def lum(p):return p[...,:3].max(-1)/np.maximum(p[...,3]/255,.02)
CONN=[(175,244),(191,245.5),(205,254),(216,266),(223.5,283),(226.5,302),(224,320),(216,335),(205,345),(191,350.5),(176,350.5),(162,344),(150,333),(141,316),(136.5,298),(136,280),(140,263),(149,251),(161,245)]
def cerr(P,n=12):
    P=np.array(P,float);o=[];m=len(P)
    for j in range(m):
        a,b,c,d=P[j-1],P[j],P[(j+1)%m],P[(j+2)%m]
        for t in np.arange(n)/n:o.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.array(o)
def cerca():
    p=cu(3);m=np.maximum(rect([cerr(CONN)],.5),rect([[(176,287),(184,298),(182,307),(168,309),(122,319),(114,318),(111,311),(113,304),(118,302),(140,297)]],.5));return p*m[...,None],(228,289)
def lejos(limpio=True):
    p=cu(3);m=np.zeros((H,W),np.uint8);cv2.ellipse(m,(int(374*16),int(257.5*16)),(int(33.2*16),int(42*16)),0,0,360,255,-1,cv2.LINE_AA,4);m=m/255.
    if limpio:
        q=np.zeros_like(p);q[...]=(28,28,29,255);w=np.clip((X-376)/8,0,1)[...,None];p=p*w+q*(1-w);st=trazo(H,W,[(400,252),(411,249)],8,(50,50,53),[(-.4,-.1,(74,74,78))]);an=trazo(H,W,cerr([(374,223),(400,240),(400,272),(376,292),(350,276),(349,240)]),1.2,(44,44,46));p=sobre(an*.8,p)
        hub=trazo(H,W,[(354,257.6),(369,254)],11.5,(40,40,43),[(-.4,-.1,(62,62,66))]);p=sobre(hub,p*m[...,None]);p=sobre(p,st);return p,(355,257)
    return p*m[...,None],(355,257)
def agarre(i):
    t=(DN[i]+25)/132.;xn,xf=266.5+5.5*t,306.5+6.5*t;A,B=barra(i);y=lambda x:A[1]+(B[1]-A[1])*(x-A[0])/(B[0]-A[0]);return np.array([(xn,y(xn)),(xf,y(xf))])
def barra(i):return np.array((228+DX[i],289+DN[i]),float),np.array((355+min(DX[i],2),257+DF[i]),float)
def distb(i):
    A,B=barra(i);u=(B-A)/np.linalg.norm(B-A);return np.abs((X-A[0])*u[1]-(Y-A[1])*u[0]),(X-A[0])*u[0]+(Y-A[1])*u[1]
_low=None
def tapa(g,mx=60):
    n,l,st,_=cv2.connectedComponentsWithStats((g[...,3]<235).astype(np.uint8));k=np.isin(l,[j for j in range(1,n) if st[j,4]<mx])
    if not k.any():return g
    kk=cv2.dilate(k.astype(np.uint8),np.ones((3,3),np.uint8));f=cv2.inpaint(g[...,:3].clip(0,255).astype(np.uint8),((kk>0)|(g[...,3]<200)).astype(np.uint8),3,cv2.INPAINT_TELEA);b=(kk>0)&((g[...,3]>200)|k);g=g.copy();g[...,:3][b]=f[b];g[...,3][b]=255;return g
def hueco(z):
    """el claro entre la pierna lejana y el banco, con borde limpio"""
    d=des(z);b=(X>450)&(X<479)&(Y>464)&(Y<484)&(d[...,3]<245);b=cv2.dilate(b.astype(np.uint8),np.ones((3,3),np.uint8))
    f=cv2.inpaint(d[...,:3].copy(),b,4,cv2.INPAINT_TELEA);d=d.copy();d[b>0]=np.dstack([f,np.full((H,W),255,np.uint8)])[b>0];return pre(d)*(1-rect([[(458,470.5),(475,467),(474.5,478.5),(466,477),(458,474.5)]],.5))[...,None]
def persona(i,crudo=False):
    """cuerpo y banco sin máquina ni barra; devuelve capa y manos"""
    global _low
    p=cu(i);L=lum(p);sk=((sat(p)/np.maximum(p[...,3]/255,.02)>22)&(p[...,3]>110)).astype(np.uint8);sk[(L>165)&(sat(p)/np.maximum(p[...,3]/255,.02)<42)&(X>318)&(Y<420)]=0;sk=cv2.morphologyEx(cv2.morphologyEx(sk,cv2.MORPH_OPEN,np.ones((3,3))),cv2.MORPH_CLOSE,np.ones((3,3)))
    e_=np.clip(i/9.,0,1);tc=[tuple(np.array(a)*(1-e_)+np.array(b)*e_) for a,b in zip([(322,379),(331,389.5),(340,397.5),(350,405),(362,412),(380,418.5)],[(322,377),(331,384),(338,390),(350,397),(362,405),(380,411)])]
    U=rect([[(204,452),(203,400),(212,366),(250,362),(290,384),(300,372),*tc,(400,417.5),(445,414),(560,420),(560,660),(400,660),(400,483),(204,483)]],0.01)>.5
    osc=((L<66)&(p[...,3]>120)&U).astype(np.uint8);osc=cv2.morphologyEx(osc,cv2.MORPH_OPEN,np.ones((3,3)))
    s5=cv2.morphologyEx(sk,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(9,9)));sk=np.where((X>318)&(Y>300)&(Y<415),s5,sk).astype(np.uint8)
    d,s=distb(i);g=agarre(i);A,B=barra(i);r=np.minimum(np.hypot(X-g[0][0],Y-g[0][1]),np.hypot(X-g[1][0],Y-g[1][1]))
    br=(d<np.where(X<g[0][0]-8,8.6,6.6))&(r>10.5)&(s>-6)&(s<150)&(X<360);m=np.maximum(sk*(Y<560),osc);
    pu=((d<5.6)&(r<=10.5)&(L<70)&(p[...,3]>120)).astype(np.uint8);m=np.maximum(m,pu)
    if _low is None:
        q=cu(11);x=np.ones((H,W),np.float32);ex=rect([[(246.5,476.8),(330,490),(419.5,508),(419,524),(421,539.5),(330,522.5),(246.5,506)],[(180,440),(206,455),(211,469),(231,474),(231,541),(209,555),(207,560),(219,561),(219,640),(180,640)]],.5);x=x*(1-ex)*(X>206)
        Lq=lum(q);x=np.maximum(x,cv2.GaussianBlur(((sat(q)>25)&(X>405)&(q[...,3]>150)).astype(np.float32),(0,0),.5));bl=(((Lq>150)&(sat(q)<30)&(Y<482))|((Lq>60)&(sat(q)<25)&(Y<421.5)&(X<450))|((Y<424)&(X<440)&(q[...,3]<200))).astype(np.float32);x=x*(1-cv2.dilate(bl,np.ones((3,3))));_low=q*x[...,None]
    m=np.clip((cv2.GaussianBlur(m.astype(np.float32),(0,0),1.25)-.5)*1.7+.5,0,1)
    z=p*m[...,None]
    # barra fuera: rellena donde detrás hay cuerpo
    dz=des(z);bi=(br&(z[...,3]>40)).astype(np.uint8)
    al=cv2.morphologyEx(((m>.5)&~br).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(27,27)))
    f=cv2.inpaint(dz[...,:3].clip(0,255).astype(np.uint8),cv2.dilate((br|(m<.6)).astype(np.uint8),np.ones((5,5),np.uint8)),5,cv2.INPAINT_TELEA).astype(np.float32) if 1 else 0
    cara=(br&(al>0)&(X<g[0][0]-6)&(Y>362)).astype(np.float32);w=cv2.GaussianBlur(br.astype(np.float32),(0,0),.5)[...,None]
    z=z*(1-w);ca=cv2.GaussianBlur(cara,(0,0),.5)[...,None];z=z*(1-ca)+np.dstack([f,np.full((H,W),255,np.float32)])*ca
    k=np.clip(np.maximum((Y-470)/8,(X-392)/8),0,1)[...,None]
    if True:
        codo=(cv2.GaussianBlur(sk.astype(np.float32),(0,0),.5)*(X<320)*(Y>440))[...,None];low=_low*k;z=sobre(z*(1-k)+0,low) if 0 else z*(1-k)+_low*k*(1-0);z=sobre(p*codo,z)
    pad=rect([[(209,442),(216,435),(245,431),(300,442),(400,470),(419,505),(330,487),(246,474),(214,466.5),(213,458),(208,451)]],.7)[...,None];co=np.zeros((H,W,4),np.float32);co[...]=(21,21,22,255);z=sobre(z,co*pad)
    if i>=10:
        dz=des(z);n_=((sat(dz)<20)&(dz[...,:3].max(-1)>75)&(X>216)&(X<266)&(Y>355)&(Y<405)).astype(np.uint8);n_=cv2.dilate(n_,np.ones((3,3),np.uint8))
        f=cv2.inpaint(dz[...,:3].clip(0,255).astype(np.uint8),n_,4,cv2.INPAINT_TELEA).astype(np.float32);n_=(n_>0)&(z[...,3]>150);z[...,:3][n_]=f[n_]*z[...,3:][n_]/255
    man=np.zeros((H,W),np.float32)
    for a in g:man=np.maximum(man,(np.hypot((X-a[0]-1.5)/14.5,(Y-a[1])/19)<1)*1.)
    man=cv2.GaussianBlur(man*np.maximum(sk,pu)*(m>.4),(0,0),.5);return hueco(tapa(pre(mayor(des(z.clip(0,255)))))),p*man[...,None]
_d=None
def T(p,x,y):return cv2.warpAffine(p,np.float32([[1,0,x],[0,1,y]]),(W,H),flags=cv2.INTER_LINEAR)
def tubo(A,B,ez,a=6.):
    N=160 if ez else 24;t=np.linspace(0,1,N)[:,None];u=(B-A)/np.linalg.norm(B-A);n=np.array([u[1],-u[0]]);P=A-u*3+(B-A+u*6)*t
    if ez:
        D=np.interp(t[:,0],[0,.07,.16,.23,.30,.355,.42,.50,.565,.62,.69,.76,.88,1],[0,0,-1,-.6,-.05,.15,1,1,.15,-.05,-.6,-1,-.2,0]);D=cv2.GaussianBlur(D[None].astype(np.float32),(0,0),2.2)[0];P=P+n*(D*a)[:,None]
    b=trazo(H,W,P,np.linspace(9.4,8.2,N),(52,52,55),[(-.5,-.3,(32,32,35)),(-.24,.04,(92,92,96)),(.28,.5,(30,30,32))]);return cv2.GaussianBlur(b,(0,0),.4)
def libre(i,ez):
    """Dann con barra libre"""
    global _d
    if _d is None:_d=(cerca()[0],lejos()[0])
    z,m=persona(i);A,B=barra(i);return np.round(sobre(T(_d[0],DX[i],DN[i]),sobre(m,sobre(tubo(A,B,ez),sobre(z,T(_d[1],min(DX[i],2),DF[i])))))).clip(0,255)
NE={0:[(270,345),(284,350),(287,368),(282,388),(272,397),(265,385),(266,362)],3:[(268,366),(284,370),(288,388),(284,408),(272,418),(265,402),(265,384)],5:[(270,392),(284,392),(290,406),(285,424),(272,434),(264,420),(265,404)],7:[(262,434),(275,432),(287,424),(290,438),(282,450),(268,456),(258,446)],11:[(249,434),(255,438),(262,449),(269,462),(261,464),(252,456),(248,444)],17:[(248,434),(254,438),(259,452),(263,468),(257,468),(250,456),(246,444)]}
FE={0:[(324,338),(332,342),(335,360),(331,374),(323,368),(321,352)],3:[(350,352),(354,362),(347,378),(334,388),(335,374),(344,360)],5:[(364,372),(361,382),(348,394),(336,390),(342,379),(354,374)],9:[(378,388),(372,394),(360,402),(352,398),(360,391),(370,387)]}
_f=[None]
def luz(g,k,lv):
    from musculo import fibras,encender
    from reparar import rojez
    if _f[0] is None:_f[0]=fibras((H,W),80)
    pi=cv2.GaussianBlur((g[...,0]-g[...,2]>25).astype(np.float32),(0,0),1.);R=rojez(des(g))
    for D,w in((NE,1.),(FE,np.clip((9.5-k)/3,0,1))):
        if w<=0:continue
        m=pol(H,W,[inter(sorted(D),[D[a] for a in sorted(D)],k)],2.5)*pi;l=max(0,lv*w-1.0*(R*m).sum()/max(m.sum(),1))
        if l>.03:g=np.clip(encender((g/255.).astype(np.float32),[(m*(1-.8*R),_f[0],.85)],l),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:])
    return g
def sale(g,A=np.float32([[1,0,-42],[0,1,-32]])):return des(cv2.warpAffine(g.astype(np.float32),A,(W,H)).clip(0,255))
KS=[0,2,3,4,5,6,7,8,9,10,11,12,13,17]
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='jm':
        K=KS[::-1];P=[libre(i,True) for i in K];n=108;r=recorrido(n,.42,.08,.46);G,ix=cuadros(P,r);k=np.interp(ix,np.arange(len(K)),K)
        guardar(np.stack([sale(luz(g,t,.4+.6*r[j]+.02*np.sin(j*1.3))) for j,(g,t) in enumerate(zip(G,k))]),[42,42,41]*(n//3),'rB/jm-press-banca-barra-ez.webp',90);sys.exit()
    guardar(np.stack([des(luz(libre(i,True),i,1-.6*i/17)) for i in (0,3,5,7,9,11,13,17)]),100,'va2/sm.webp')
