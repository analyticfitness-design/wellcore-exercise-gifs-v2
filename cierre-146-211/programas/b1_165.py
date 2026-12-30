"""165 press de banca cerrado, MUJER. Cuerpo y banco de a2_silvia (momento 16, sin brazos ni barra); brazos en piezas
(hombro y codo) como en a2_cerrado, barra recta y discos rigidos.  python3 b1_165.py ver | todo"""
import sys
from PIL import Image
from a2_silvia import *
from musculo import fibras,encender
def poli(P,b=.6):
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),b) if b else m
def elip(c,rx,ry,b=.6):
    m=np.zeros((H,W),np.float32);cv2.ellipse(m,(int(c[0]*16),int(c[1]*16)),(int(rx*16),int(ry*16)),0,0,360,1.,-1,cv2.LINE_AA,4);return cv2.GaussianBlur(m,(0,0),b)
def pon(p,a,b,A,B,g=1.):
    """lleva a->A y b->B; grosor g"""
    a,b,A,B=[np.array(v,float) for v in(a,b,A,B)];u=b-a;U=B-A;n=np.array([-u[1],u[0]])/np.linalg.norm(u);N=np.array([-U[1],U[0]])/np.linalg.norm(U)
    M=cv2.getAffineTransform(np.float32([a,b,a+n*10]),np.float32([A,B,A+N*10*g]));return cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def mueve(p,dx,dy):return cv2.warpAffine(p,np.float32([[1,0,dx],[0,1,dy]]),(W,H),flags=cv2.INTER_LINEAR)
S_N,E_N,H_N=np.array((327.,400.)),np.array((340.,292.)),np.array((392.,174.))
S_F,E_F,H_F=np.array((412.,372.)),np.array((407.,281.)),np.array((431.,164.))
# piezas sobre el momento 16
PUN=[(297,385),(299,350),(304,325),(316,300),(324,282),(332,272),(352,272),(357,297),(357,325),(352,342),(355,362),(357,384),(352,404),(340,419),(324,426),(309,417),(300,402)]
PAN=[(322,296),(326,270),(332,250),(342,232),(354,214),(362,196),(371,184),(372,172),(380,160),(386,151),(397,146),(408,148),(415,156),(416,170),(411,181),(402,188),(390,190),(382,196),(377,212),(372,236),(367,260),(361,284),(355,298),(340,303),(328,303)]
PUF=[(392,292),(389,270),(428,270),(429,292),(429,330),(436,350),(435,372),(428,388),(408,390),(396,372),(388,340),(388,315)]
PAF=[(392,288),(389,262),(392,238),(399,215),(402,196),(403,180),(411,172),(412,158),(419,148),(431,144),(444,148),(452,157),(453,170),(447,180),(437,185),(428,188),(425,198),(428,224),(430,250),(429,272),(428,292),(410,298)]
TRI=[(321,300),(337,288),(344,315),(340,345),(330,368),(314,382),(304,372),(306,340),(312,318)]
# contorno del torso: por encima de esta linea solo habia brazos y barra
FUERA=[(196,0),(560,0),(560,376),(466,392),(449,398),(440,396),(436,392),(430,372),(420,352),(408,346),(398,342),(388,348),(374,348),(358,346),(346,353),(332,356),(318,351),(307,342),(298,336),(286,336),(272,340),(262,343),(246,335),(234,322),(222,300),(210,260),(196,200)]
_d=None
def piezas():
    global _d
    if _d is None:
        c=sinrojo(np.round(cuerpo(16)).astype(np.float32))
        def pz(P):return c*poli(P,.6)[...,None]
        # torso sin brazos
        t=c*(1-poli(FUERA,1.))[...,None]
        # copa del top donde estaba el arranque del brazo cercano (tela, no muñon de piel)
        cp=poli([(286,334),(300,335),(316,340),(332,350),(344,358),(341,368),(333,378),(318,384),(306,384),(297,376),(290,356)],1.1)[...,None]
        L=(t[...,:3]*[.3,.5,.2]).sum(-1,keepdims=True)
        t[...,:3]=t[...,:3]*(1-cp)+np.minimum(14+.12*L,48)*[1.04,1.,1.]*(t[...,3:]/255)*cp
        # disco cercano y lejano (rigidos) y puno
        pc=c*np.maximum(elip((313,180),50.5,50.5),poli([(262,172),(268,164),(300,166),(318,170),(318,196),(268,198),(262,188)],.5))[...,None]
        pc=pc*(1-poli([(352,222),(362,190),(385,155),(420,140),(420,230),(372,240),(340,240)],.5)*(((c[...,0]-c[...,2])>22*c[...,3]/255)).astype(np.float32))[...,None]
        pl=c*elip((500,154),43.5,43.5)[...,None]
        _d=dict(t=t,un=pz(PUN),an=pz(PAN),uf=pz(PUF),af=pz(PAF),pc=pc,pl=pl,tri=poli(TRI,3.),tri_f=poli([(394,300),(406,292),(408,322),(410,350),(402,366),(392,350),(390,322)],3.),fb=fibras((H,W),80))
    return _d
def barra(a,b):
    """barra recta de acero entre los centros de los discos, con las mangas"""
    a,b=np.array(a,float),np.array(b,float);u=(b-a)/np.linalg.norm(b-a)
    t=np.linspace(0,1,24)[:,None];P=a+(b-a)*t
    z=trazo(H,W,P,np.linspace(9.6,8.2,24),(52,52,55),[(-.5,-.3,(30,30,33)),(-.24,.04,(112,112,116)),(.28,.5,(28,28,30))]);return cv2.GaussianBlur(z,(0,0),.4)
def sinrojo(p):
    d=des(p).astype(np.float32);r=np.clip((d[...,0]-1.60*d[...,1]-4)/16,0,1)*(d[...,0]>90);r=cv2.GaussianBlur(cv2.dilate(r.astype(np.float32),np.ones((5,5))),(0,0),1.6)[...,None]
    skin=cv2.GaussianBlur(((d[...,0]-d[...,2]>22)&(d[...,3]>100)).astype(np.float32),(0,0),.8)[...,None];r=r*skin
    L=(d[...,:3]*[.42,.40,.18]).sum(-1,keepdims=True);t=np.concatenate([L*1.32,L*.90,L*.70],-1);d[...,:3]=(d[...,:3]*(1-r)+t*r).clip(0,255);return pre(d)
def estado(f):
    """f: 0 arriba, 1 barra en la parte baja del pecho"""
    ph=np.radians(-7+115*f);EN=S_N+np.array([-86*np.sin(ph)+.0,-112*np.cos(ph)])+(2,3)*np.array(1-f)
    th=np.radians(24.2-9*f);HN=EN+128.5*np.array([np.sin(th),-np.cos(th)])
    top=S_N+np.array([-86*np.sin(np.radians(-7)),-112*np.cos(np.radians(-7))])+(2,3)
    EF=E_F+(EN-top)*np.array([.74,.93]);HF=HN+np.array([60.,-13.])
    return EN,HN,EF,HF
def escena(f,lv):
    D=piezas();EN,HN,EF,HF=estado(f)
    ca=HN+np.array([-88.,17.]);cb=HF+np.array([63.,-14.])
    lej=pon(D['uf'],S_F,E_F,S_F,EF);af=pon(D['af'],E_F,H_F,EF,HF);an=pon(D['an'],E_N,H_N,EN,HN);un=pon(D['un'],S_N,E_N,S_N,EN)
    # el antebrazo se funde con el brazo en el codo (sin borde recto)
    def codo(p,E,H_):
        v=(H_-E)/np.linalg.norm(H_-E);t=(X-E[0])*v[0]+(Y-E[1])*v[1];return p*np.clip((t+7)/15,0,1)[...,None]
    an=codo(an,EN,HN);af=codo(af,EF,HF)
    # el hombro se funde con el torso
    u=(EN-S_N)/np.linalg.norm(EN-S_N);s=(X-S_N[0])*u[0]+(Y-S_N[1])*u[1];un=un*np.clip((s+34)/18,0,1)[...,None]
    uf=(EF-S_F)/np.linalg.norm(EF-S_F);lej=lej*np.clip(((X-S_F[0])*uf[0]+(Y-S_F[1])*uf[1]+16)/22,0,1)[...,None]
    al=lej[...,3:]/255;lej=lej*np.clip((al-.35)/.5,0,1)/np.maximum(al,1e-3)
    def luz(p,m,A0,B0,A,B,nivel):
        mm=pon(np.dstack([m*255]*4).astype(np.float32),A0,B0,A,B)[...,0]/255
        mm=mm*cv2.GaussianBlur(((p[...,0]-p[...,2]>22)&(p[...,3]>200)).astype(np.float32),(0,0),.8)
        r=np.clip((p[...,0]-p[...,1]-np.maximum(40,p[...,0]*.38))/28,0,1);ya=(r*mm).sum()/max(mm.sum(),1);l=max(0,nivel-1.15*ya)
        if l<.02:return p
        g=np.clip(encender((p/255.).astype(np.float32),[(mm*(1-.7*r),D['fb'],.9)],l),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
    lej=luz(lej,D['tri_f'],S_F,E_F,S_F,EF,lv*.9);un=luz(un,D['tri'],S_N,E_N,S_N,EN,lv)
    pl=mueve(D['pl'],*(cb-(500,154)));pc=mueve(D['pc'],*(ca-(313,180)))
    z=sobre(af,lej)                      # brazo lejano
    z=sobre(z,pl)                        # disco lejano al fondo
    z=sobre(D['t'],z)                    # torso delante
    z=sobre(barra(ca,cb),z)
    puno=af*elip((HF[0]-2,HF[1]+3),23,24,.8)[...,None];z=sobre(puno,z)
    z=sobre(un,z);z=sobre(an,z)
    z=sobre(pc,z)
    return np.round(z).clip(0,255)
M_=np.float32([[.93,0,4],[0,.93,30]])
def sale(g):return orilla.orilla(des(cv2.warpAffine(g.astype(np.float32),M_,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)),1)
def ver_():
    o=[sale(escena(f,.4+.6*(1-f))) for f in (0,.25,.5,.75,1)]
    for i,x in enumerate(o):Image.fromarray(x).save(f'v/b1_165k{i}.png')
    g=Image.new('RGBA',(560*5,752),(120,190,120,255))
    for i,x in enumerate(o):g.alpha_composite(Image.fromarray(x),(560*i,0))
    g.convert('RGB').resize((1900,510)).save('v/b1_165k.jpg',quality=92)
def todo(ruta='rD/press-banca-con-barra-cerrado-mujer.webp'):
    n=108;r=recorrido(n,.41,.08,.46);G=[]
    for j in range(n):G.append(sale(escena(float(1-r[j]),.36+.62*float(r[j])+.03*np.sin(j*1.3))))
    guardar(np.stack(G),[42,42,41]*(n//3),ruta,90)
if __name__=='__main__':
    ver_() if sys.argv[1]=='ver' else todo()
