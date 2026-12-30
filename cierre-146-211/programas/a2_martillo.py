"""163 hombre: Dann del press declinado (cuerpo y brazos) + antebrazo, puno y mancuerna neutros de la extension declinada + patas del banco plano de Silvia.
python3 a2_martillo.py [foto]"""
import sys,pickle
from a2_lib import *
from a2_frances import pon
from a2_fijo import carga,rect,hammer,logo
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
def datos():
    P=carga('press-de-banca-declinado-con-mancuerna');f=verde(leer('g/extension-de-triceps-con-mancuerna-en-banco-declinado.webp')[0])[18];p=a560(orilla.orilla(f.copy()));z=np.zeros((H,W,4),np.float32);h=min(H,p.shape[0]);z[:h]=p[:h];return P,z
P,E=datos();T0=np.float32([[.95,-.058,35.8],[.058,.95,.35]])
warp=lambda p,M:cv2.warpAffine(p,np.float32(M),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def lleno(c):o=np.zeros((H,W,4),np.float32);o[...]=(*c,255);return o
def piel(p,u=22):
    m=((sat(p)>u)&(p[...,3]>90)).astype(np.uint8);m=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3))),cv2.MORPH_CLOSE,np.ones((5,5)));return cv2.GaussianBlur(m.astype(np.float32),(0,0),.6)
def gira(p,c,a,s=1.,d=(0,0)):
    M=cv2.getRotationMatrix2D(c,a,s);M[:,2]+=d;return warp(p,M)
def placa():
    p=P[16].copy();q=warp(P[0],T0)
    # brazos fuera
    na=rect([[(250,60),(312,60),(312,250),(316,300),(329,335),(330,362),(318,376),(290,371),(262,355),(246,330),(256,300),(258,240)]],.8)
    fa=rect([[(340,40),(440,40),(440,318),(418,318),(404,314),(394,310),(386,300),(381,288),(374,279),(366,271),(357,263),(346,256.5),(340,254)]],.8)
    p=p*(1-fa)[...,None]
    pe=rect([[(301,253),(330,262),(340,262),(340,345),(325,345),(308,328),(300,322),(292,300)]],3.5)[...,None]
    cu=sobre(q*pe,sobre(warp(P[16],[[1,0,54],[0,1,30]])*np.clip((330-Y)/14,0,1)[...,None]*(1-piel(warp(P[16],[[1,0,54],[0,1,30]]),14))[...,None],lleno((22,22,23))));nb=cv2.GaussianBlur(rect([[(300,256),(320,262),(326,300),(337,338),(334,345),(300,345)]],.1),(0,0),3.5);na=np.maximum(na,nb*(Y>258));p=p*(1-na)[...,None]+cu*(na*rect([[(256,213),(262,219),(278,233),(300,247),(313,251),(324,254.5),(345,258),(345,390),(240,370),(246,300)]],.6))[...,None]
    # banco: solo tapizado; fuera patas y rodillos
    tap=rect([[(-5,100),(300,150),(520,250),(520,380),(466,398),(463.5,421),(459,430),(450,434),(405,451.5),(396,456),(386,457.5),(374,455),(362,448),(118,282.5),(-5,200)]],.6)
    logo(p,153,238,11,(27,27,29));leg=p*np.maximum(tap,0)[...,None]
    return leg,P[16]
def pierna():
    p=P[16].copy();k=piel(p);R=(np.hypot(X-95,Y-261)<13.5)|rect([[(90,247),(118,263),(124,278),(112,278),(96,275),(84,268)]],.1).astype(bool)
    d=des(p);f=cv2.inpaint(d[...,:3].copy(),cv2.dilate((R|(k<.5)).astype(np.uint8),np.ones((3,3),np.uint8)),7,cv2.INPAINT_TELEA).astype(np.float32)
    m=np.maximum(k,R*1.)*rect([[(60,190),(120,262),(121,300),(119,312),(117,330),(118,352),(117,374),(92,380),(88,366),(84,320),(72,270),(70,240)]],.7)
    m=np.minimum(m,1);return np.dstack([f*m[...,None],m*255]).astype(np.float32)

def cerr(P,n=10):
    P=np.array(P,float);o=[];m=len(P)
    for j in range(m):
        a,b,c,d=P[j-1],P[j],P[(j+1)%m],P[(j+2)%m]
        for t in np.arange(n)/n:o.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.array(o)
def sinrojo(p):
    d=des(p).astype(np.float32);r=np.clip((d[...,0]-1.62*d[...,1]-2)/12,0,1);r=cv2.GaussianBlur(cv2.dilate(r.astype(np.float32),np.ones((3,3))),(0,0),1.2)[...,None];L=(d[...,:3]*[.45,.35,.2]).sum(-1,keepdims=True);t=np.concatenate([L*1.25,L*.875,L*.66],-1);d[...,:3]=(d[...,:3]*(1-r)+t*r).clip(0,255);return pre(d)
ZAP=[(38,392),(44,384),(52,377),(60,368),(64,350),(67,346),(80,352),(95,343),(98,344),(100,356),(104,364),(113,371),(112,378),(95,386),(75,392),(55,401),(44,402)]
def zapato(dst,s,a=-28):
    p=E*rect([ZAP],.6)[...,None];return gira(p,(83,349),a,s,(dst[0]-83,dst[1]-349))
def patas():
    q=hammer()[0][8].copy();b_=((X-178)**2+(Y-414)**2<64);q[b_]=np.median(q[404:424,186:192].reshape(-1,4),0);m=rect([[(146,345),(180,362),(290,425),(395,484),(403,488),(438,470),(446,520),(462,640),(380,640),(380,560),(215,440),(125,482),(106,490),(88,484),(85,466),(96,455),(146,428)]],.5);m*=1-rect([[(178,366),(300,431),(405,490),(405,512),(300,455),(178,384)]],.3)*(q[...,3]<200)
    u=q[...,:3];w=((u.min(-1)>85)&(X<150)).astype(np.uint8);w=cv2.GaussianBlur(cv2.dilate(w,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),.7);u[:]=np.where((w[...,None]>.1),np.minimum(u,42),u)
    return warp(q*m[...,None],[[1,0,-15],[.09,1,-72]])
def base():
    A,_=placa();L=warp(pierna(),[[1,0,0],[0,1.1,-26.]]);n=np.clip((Y-262)/6,0,1)[...,None]
    far=P[16]*(piel(P[16])*rect([[(150,300),(182,300),(180,358),(150,358)]],.5))[...,None]
    z=patas();fz=sobre(zapato((166,356),.86),far);z=sobre(z,fz);z=sobre(A,z)
    # rodillo de la rodilla fuera: la pierna reparada lo tapa
    z=sobre(zapato((104,378),1.),sobre(L,z));d=des(z);w=((d[...,:3].min(-1)>130)&(sat(d)<30)&(X>430)&(Y<420)).astype(np.uint8);w=cv2.GaussianBlur(cv2.dilate(w,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.6)[...,None];z=z*(1-w)+lleno((24,24,25))*w*(z[...,3:]/255);return pre(mayor(des(z)))
SN,SF=np.array((307.,345.)),np.array((400.,306.))
UN=((307,345),(248,278),[(244,270),(241,290),(243,311),(254,335),(272,356),(292,369),(312,378),(324,372),(329,350),(326,335),(316,322),(301,313),(290,292),(272,277),(262,263),(247,252)])
UF=((400,306),(412,230),[(386,262),(391,240),(398,226),(412,214),(429,222),(431,262),(425,290),(422,312),(414,326),(402,322),(393,305),(386,288)])
DN=[(319,100),(322,82),(332,69),(346,64),(358,68),(368,78),(373.5,92),(374,108),(368.5,123),(359,139),(348,149),(334,146),(324,134),(319,118)]
AN=((290,230),(305,104),[(243,55),(290,55),(306,80),(322,84),(322,136),(316,150),(314,200),(313,226),(304,243),(290,250),(277,243),(272,225),(272,185),(284,140),(243,142)])
AF=((380,226),(385,93),[(373,78),(378,73),(398,76),(400,54),(450,54),(450,138),(402,138),(397,150),(402,185),(400,215),(396,234),(380,242),(364,236),(357,215),(357,180),(367,150),(378,124),(379.5,112),(376,98)])
_z={}
def pz(n):
    if n not in _z:
        if n in('un','uf'):
            D=UN if n=='un' else UF;p=P[11];m=rect([cerr(D[2])],.6)*piel(p)
            if n=='un':a_,b_=np.array(D[0],float),np.array(D[1],float);m=m*np.clip((1.03-((X-a_[0])*(b_-a_)[0]+(Y-a_[1])*(b_-a_)[1])/((b_-a_)@(b_-a_)))/.02,0,1)
            z=p*m[...,None]
        elif n=='an':
            D=AN;p=sinrojo(E);z=p*np.maximum(rect([D[2]],.5),rect([cerr(DN)],.5))[...,None]
        else:
            D=AF;p=sinrojo(E);z=p*(rect([D[2]],.5)*(1-rect([cerr(DN)],.6)))[...,None];r=E*rect([[(243,55),(290,55),(304,78),(302,94),(292,96),(290,110),(289,142),(243,142)]],.5)[...,None]*(1-cv2.dilate(piel(E),np.ones((3,3))))[...,None]
            el=np.zeros((H,W),np.uint8);cv2.ellipse(el,(276*16,98*16),(26*16,39*16),0,0,360,255,-1,cv2.LINE_AA,4);r=sobre(r,lleno((25,25,27))*(el/255.)[...,None].astype(np.float32));z=sobre(z,warp(r,[[.92,0,362-.92*276],[0,.92,88-.92*98]]))
        _z[n]=(pre(mayor(des(z),400)),D)
    return _z[n]
_b=None
def pose(f):
    an=np.radians(-(8+100*f));EN=SN+np.array([np.sin(an),-np.cos(an)])*(101-6*f);aF=np.radians(-9+72*f);EF=SF+np.array([np.sin(aF),-np.cos(aF)])*(86-40*f)
    tn=np.radians(5+2*f);tf=np.radians(0-3*f);s1,s2=1-.06*f,.95-.13*f
    return EN,EN+127*s1*np.array([np.sin(tn),-np.cos(tn)]),s1,EF,EF+133*s2*np.array([np.sin(tf),-np.cos(tf)]),s2
TN=[(243,284),(252,298),(263,316),(277,334),(293,350),(287,360),(270,350),(254,331),(243,307)]
_t={}
def apaga(b,lv):
    if 'r' not in _t:d=b[...,0]-1.9*b[...,1];_t['r']=cv2.GaussianBlur(np.clip((d-8)/30,0,1)*rect([[(270,230),(400,240),(400,345),(270,345)]],1.)*(1-piel_(b)),(0,0),1.)[...,None]
    k=1-.42*(1-lv)*_t['r'];g=b.copy();g[...,:3]*=k;return g
def piel_(b):return (b[...,1]>95).astype(np.float32)
def luces(z,S_,E_,lv):
    from musculo import fibras,encender
    if 'f' not in _t:_t['f']=fibras((H,W),40);_t['n']=np.repeat(pol(H,W,[TN],2.5)[...,None],4,2)*255
    m=pon(_t['n'],UN[0],UN[1],S_,E_,1.)[...,0]/255*cv2.GaussianBlur((z[...,0]-z[...,2]>25).astype(np.float32),(0,0),1.)
    g=np.clip(encender((z/255.).astype(np.float32),[(m,_t['f'],.85)],lv*.85),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
def escena(f,lv=None):
    global _b
    if _b is None:_b=base()
    EN,HN,s1,EF,HF,s2=pose(f);SG=SF+np.array([-6,3])*f+np.array([-3,1]);p=lambda n,A,B,g:pon(pz(n)[0],pz(n)[1][0],pz(n)[1][1],A,B,g)
    B=_b if lv is None else apaga(_b,lv);z=sobre(B,sobre(p('af',EF,HF,s2),p('uf',SG,EF,.95-.1*f)));z=sobre(p('un',SN,EN,1.),z)
    if lv is not None:z=luces(z,SN,EN,lv)
    z=sobre(p('an',EN,HN,s1),z);return z
def sale(g,A=np.float32([[1,0,0],[0,1,40]])):return des(warp(g,A))
if __name__=='__main__':
    if len(sys.argv)>1:guardar(np.stack([sale(_b if _b is not None else base())]+[sale(escena(f,1-.6*f)) for f in np.linspace(0,1,7)]),100,'va2/ma.webp');sys.exit()
    n=108;r=recorrido(n,.41,.08,.46);guardar(np.stack([sale(escena(1-r[j],.4+.6*r[j]+.02*np.sin(j*1.3))) for j in range(n)]),[42,42,41]*(n//3),'rB/hammer-press-acostado-con-mancuerna.webp',90)
