"""197 estiramiento de dorsal: manos en una mesa, cadera atrás, pecho entre los brazos.
python3 d3_197.py h|m [foto d1 d2 ...]"""
import sys,os,numpy as np,cv2
from PIL import Image
from d3_lib import *
from d3_rojo import sinrojo
import musculo,orilla
from pose import ciclo

def Z(px,x0=20,y0=190,k=2.6):return [(x0+a/k,y0+b/k) for a,b in px]

C={}
C['h']=dict(src='flexion-en-pica',n='estiramiento-de-dorsal',
 far=Z([(345,380),(318,430),(300,490),(280,575),(250,665),(220,745),(205,815),(188,900),(176,930),(100,950),(32,975),(38,998),(150,995),(195,995),(228,975),(228,935),(262,855),(300,770),(337,700),(362,645),(382,600),(392,558),(392,520),(422,500),(432,470),(422,420),(398,378)]),
 near=Z([(522,430),(560,405),(622,418),(658,470),(660,560),(642,640),(622,712),(602,792),(578,880),(548,962),(524,1002),(505,1032),(420,1048),(338,1048),(328,1028),(382,1006),(452,985),(478,968),(492,910),(502,820),(500,750),(522,700),(532,650),(522,600),(520,520),(508,472)]),
 top=[(262,204),(276,186),(296,173),(330,168),(362,173),(385,190),(398,216),(380,232),(340,215),(300,195),(270,210)],
 torso=Z([(615,40),(700,10),(800,30),(805,120),(780,220),(760,300),(720,380),(665,440),(625,480),(580,500),(520,500),(470,490),(420,470),(395,430),(400,370),(430,290),(500,180),(560,100)]),
 short=Z([(610,40),(700,-5),(890,-5),(945,80),(1022,252),(1012,285),(995,298),(988,290),(975,320),(910,345),(890,320),(830,355),(780,360),(750,315),(780,220),(805,120),(800,30)]),
 pn=Z([(890,300),(1000,282),(1022,262),(1070,360),(1130,450),(1200,540),(1225,640),(1245,730),(1265,790),(1300,860),(1295,895),(1210,940),(1080,940),(1075,915),(1140,860),(1165,800),(1150,750),(1095,660),(1000,500),(950,420)]),
 pf=Z([(770,330),(890,320),(940,400),(990,470),(1035,560),(1045,640),(1065,740),(1085,780),(1115,850),(1110,880),(990,915),(890,915),(885,880),(960,830),(990,785),(1000,750),(975,700),(920,620),(880,520),(840,420)]),
 H=(362,238),Hf=(322,238),pelo_c=(197,445),Kn=(435,375),An=(485,494),Kf=(383,375),Af=(422,488),
 Sn=(247,359),En=(237,459),Wn=(212,571),Sf=(166,352),Ef=(141,444),Wf=(95,555),
 # cabeza del momento 40
 cab_i=40,cab=[(167,448),(188,436),(212,440),(222,460),(224,478),(232,483),(238,488),(237,500),(232,505),(238,514),(235,522),(228,528),(230,540),(224,550),(215,560),(222,570),(210,575),(185,576),(160,570),(145,555),(141,530),(148,505),(162,488)],
 cab_a=(192,482),cuello=(200,392),baja=(14,5),
 lat=[[(262,352),(276,322),(294,300),(306,268),(298,248),(280,250),(262,268),(246,296),(240,322),(248,344)],
      [(172,348),(186,310),(204,276),(230,252),(240,262),(228,290),(216,318),(208,340),(192,352)]],
 lat_f=[[(337,313),(350,296),(374,278),(402,261),(432,246),(453,242),(462,255),(452,277),(420,292),(386,306),(354,319)],
        [(297,280),(318,260),(342,242),(372,228),(404,223),(398,236),(372,248),(346,267),(322,288)]],
 fib=(135,140),
 Hs=(465.,216.),He=(505.,222.),patas=(562,566,528,522),
 G=(0.90,14,92))

def Z4(px):return [(120+a/5,420+b/5) for a,b in px]
C['m']=dict(src='flexion-en-pica-mujer',n='estiramiento-de-dorsal',
 far=Z([(400,505),(375,540),(355,600),(340,660),(320,730),(290,800),(250,880),(215,950),(190,1020),(175,1040),(90,1055),(28,1072),(35,1083),(100,1085),(140,1085),(210,1078),(215,1050),(250,990),(290,920),(320,860),(345,810),(365,780),(385,730),(420,680),(440,640),(445,580),(435,540),(420,510)],y0=130),
 near=Z([(530,520),(560,480),(610,500),(640,560),(640,650),(630,720),(600,780),(580,850),(550,950),(520,1030),(500,1085),(490,1110),(470,1150),(420,1170),(330,1180),(270,1165),(290,1145),(360,1120),(430,1095),(445,1050),(470,990),(480,920),(500,850),(520,780),(535,720),(520,640),(522,580)],y0=130),
 torso=Z([(630,150),(700,140),(800,250),(795,300),(790,340),(770,400),(770,500),(740,560),(690,580),(640,590),(590,570),(540,540),(490,510),(460,470),(470,420),(500,350),(540,300),(580,220)],y0=130),
 short=[(259,192),(265,170),(284,146),(310,131),(350,126),(384,138),(406,160),(421,194),(424,212),(400,228),(380,240),(358,246),(350,250),(335,244),(320,247),(312,235),(305,215),(290,190),(272,180)],
 pn=Z([(890,290),(940,270),(1022,235),(1070,285),(1100,350),(1110,430),(1120,500),(1150,560),(1200,640),(1235,680),(1240,760),(1250,830),(1262,900),(1272,965),(1185,975),(1180,880),(1170,800),(1130,720),(1080,620),(1030,560),(1000,500),(960,430),(920,350)],y0=130),
 pf=Z([(808,322),(888,296),(915,372),(940,420),(990,500),(1030,560),(1050,620),(1070,700),(1085,800),(1095,900),(1100,935),(1030,940),(1020,860),(990,780),(950,660),(920,560),(900,500),(870,440),(840,405)],y0=130),
 pies=[Z([(1075,1050),(1130,990),(1170,930),(1260,920),(1285,970),(1322,1040),(1302,1075),(1180,1098),(1085,1085)],y0=130),Z([(905,1000),(960,950),(1010,890),(1100,885),(1132,960),(1100,1030),(990,1045),(910,1030)],y0=130)],
 H=(358,207),Hf=(320,207),pelo_c=(175,430),pelo_r=55,Kn=(455,361),An=(489,468),Kf=(393,345),Af=(426,465),
 Sn=(247,338),En=(235,445),Wn=(199,542),Sf=(181,338),Ef=(143,426),Wf=(95,526),
 cab_i=40,cab=Z4([(335,150),(420,120),(540,140),(580,240),(652,300),(662,345),(642,380),(652,420),(632,460),(622,505),(570,522),(560,565),(522,625),(470,655),(400,672),(320,672),(250,642),(200,582),(165,520),(150,420),(180,330),(250,255),(330,230)]),
 cab_a=(212,462),cuello=(200,362),baja=(22,-2),baja_fin=(22,14),
 cola=Z([(345,780),(368,790),(374,850),(386,900),(394,960),(392,1040),(372,1082),(330,1102),(280,1105),(258,1095),(300,1083),(320,1050),(318,990),(310,920),(308,860),(322,808)],y0=130),cola_a=(157,434),lazo=(157,516),
 lat_f=[[(337,313),(350,296),(374,278),(402,261),(432,246),(453,242),(462,255),(452,277),(420,292),(386,306),(354,319)],
        [(297,280),(318,260),(342,242),(372,228),(404,223),(398,236),(372,248),(346,267),(322,288)]],
 fib=(135,140),pelo_y=500,rf=15,sube_pf=(7,13),
 Hs=(469.,182.),He=(507.,190.),patas=(550,554,518,512),
 G=(0.90,14,98))

# ---------- metas (coordenadas de la fuente) ----------
ROT_S,ROT_E=71.,35.

def al_reposo(c,pts):
    """puntos anotados sobre la postura final (coordenadas del cuadro) -> figura en reposo."""
    P=(np.array(pts,float)-(18,80))/.93
    Hn=np.array(c['H'],float);Q=(P-np.array(c['He']))@R(-ROT_E).T+Hn;o=Q.copy()
    for _ in range(6):o=o+(Q-aprieta(c,o))
    return o

def tapa(S,E,r):
    """detrás del hombro el brazo termina redondo."""
    S=np.array(S,float);u=np.array(E,float)-S;u/=np.linalg.norm(u)
    s=(X-S[0])*u[0]+(Y-S[1])*u[1];d=np.hypot(X-S[0],Y-S[1])
    return np.where(s<0,np.clip(r-d+.5,0,1),1.).astype(np.float32)

def prepara(q):
    c=C[q]
    F=cargar(c['src'],0);p=pre(sinrojo(F))
    cut=lambda m:(p*m[...,None]).astype(np.float32)
    mf=poli(c['far'])*tapa(c['Sf'],c['Ef'],c.get('rf',20));mn=poli(c['near'])*tapa(c['Sn'],c['En'],c.get('rn',30))
    mpn=poli(c['pn']);mpf=poli(c['pf']);mt=poli(c['torso']);ms=poli(c['short'])
    if 'top' in c:ms=np.clip(ms+poli(c['top']),0,1)
    # los brazos no llevan negro: fuera el filo de pelo que quedó del recorte
    oscuro=cv2.dilate((F[...,:3].max(-1)<c.get('pelo',58)).astype(np.uint8),np.ones((3,3),np.uint8))
    def sinpelo(m):
        borde=cv2.distanceTransform((m>.5).astype(np.uint8),cv2.DIST_L2,3)<7
        cab=np.hypot(X-c['pelo_c'][0],Y-c['pelo_c'][1])<c.get('pelo_r',72)
        oscuro2=cv2.dilate((F[...,:3].max(-1)<c.get('pelo2',80)).astype(np.uint8),np.ones((3,3),np.uint8))
        q=(((oscuro>0)&borde&(Y<c.get('pelo_y',540)))|((oscuro2>0)&cab)).astype(np.float32)
        return m*(1-cv2.GaussianBlur(q,(0,0),.7))
    mf=sinpelo(mf);mn=sinpelo(mn)
    cuerpo=np.clip(mt+ms+mpn+mpf+sum(poli(z) for z in c.get('pies',[])),0,1)
    # lats en la piel, antes de mover
    BODY=cut(cuerpo);A=cut(mf);B=cut(mn)
    fh=pre(sinrojo(cargar(c['src'],c['cab_i'])));CAB=(fh*poli(c['cab'],.7)[...,None]).astype(np.float32)
    M=dict(far=Malla(A),near=Malla(B),body=Malla(BODY),cab=Malla(CAB))
    if 'cola' in c:M['cola']=Malla((p*poli(c['cola'],.7)[...,None]).astype(np.float32))
    lat=np.clip(sum(f*musculo.mascara((H,W),al_reposo(c,z),3.) for z,f in zip(c['lat_f'],(1.,.8))),0,1)
    fibs=[musculo.fibras((H,W),a,7+i,1.3,16) for i,a in enumerate(c['fib'])]
    negro=(F[...,:3].max(-1)<62).astype(np.float32);negro=cv2.GaussianBlur(negro,(0,0),1.2)
    lat=lat*(1-negro)*cv2.GaussianBlur(cv2.erode(mt,np.ones((3,3),np.uint8)),(0,0),1.)
    # pesos fijos del cuerpo: tronco+short en una capa, cada pierna en la suya
    Hn=np.array(c['H'],float);Hf=np.array(c['Hf'],float)
    Lf_=Malla((p*mpf[...,None]).astype(np.float32));Ln_=Malla((p*mpn[...,None]).astype(np.float32))
    pies=c.get('pies',[])
    if pies:
        Ln_.capa=(p*np.clip(mpn+poli(pies[0]),0,1)[...,None]).astype(np.float32);Lf_.capa=(p*np.clip(mpf+poli(pies[1]),0,1)[...,None]).astype(np.float32)
        Ln_=Malla(Ln_.capa);Lf_=Malla(Lf_.capa)
    M['pf']=Lf_;M['pn']=Ln_
    Fi=F.astype(int);piel=((Fi[...,0]-Fi[...,2]>28)&(Fi[...,0]>60)).astype(np.float32)
    piel=cv2.GaussianBlur(piel,(0,0),.7)
    union=np.clip(mt+ms*(1-piel*(1-np.clip(cv2.dilate(mt,np.ones((7,7),np.uint8)),0,1))),0,1);union=np.maximum(union,cv2.morphologyEx(union,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))))
    ropa=((F[...,:3].max(-1)<50)&(Y<c.get('pelo_y',540)-150)&(np.clip(mpn+mpf,0,1)>.02)).astype(np.float32)
    ropa=cv2.GaussianBlur(cv2.dilate(ropa,np.ones((3,3),np.uint8)),(0,0),.6)
    union=np.maximum(union,ropa*(F[...,3]>0))
    for k_ in ('pn','pf'):
        capa=(M[k_].capa*(1-ropa)[...,None]).astype(np.float32)
        # el muslo sigue hacia arriba por detrás del short (la fuente lo tiene tapado)
        Hr,K=((c['H'],c['Kn']) if k_=='pn' else (c['Hf'],c['Kf']));u=np.subtract(K,Hr).astype(float);u/=np.linalg.norm(u)
        out=capa
        for paso in c.get('sube_'+k_,(9,18,27)):
            sub=cv2.warpAffine(capa,np.float32([[1,0,-u[0]*paso],[0,1,-u[1]*paso]]),(W,H))
            sub=(sub*(Y<c['An'][1]-80)[...,None]).astype(np.float32)
            out=sobre(out,sub).astype(np.float32)
        M[k_]=Malla(out)
    n_,lab,st,_=cv2.connectedComponentsWithStats((union*F[...,3]>30).astype(np.uint8),connectivity=8)
    for k_ in range(1,n_):
        if st[k_,4]<600:union[lab==k_]=0
    M['body'].capa=(p*union[...,None]).astype(np.float32);M['body']=Malla(M['body'].capa)
    BODY=M['body'].capa;M['lat']=(BODY,lat,fibs[0])
    def pesos(V,fijo=None):
        def dist(pol):
            m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(np.array(pol)).astype(np.int32)],1)
            d=cv2.distanceTransform(1-m,cv2.DIST_L2,5)
            xi=np.clip(V[:,0],0,W-1).astype(int);yi=np.clip(V[:,1],0,H-1).astype(int);return d[yi,xi]
        en=dist(c['pn']);ef=dist(c['pf']);et=dist(c['torso']);el=np.minimum(en,ef) if fijo is None else (en if fijo else ef)
        wl=suav(np.where(et+el>0,et/np.maximum(et+el,1e-6),.5))
        lado=suav(.5+(ef-en)/16) if fijo is None else np.full(len(V),float(fijo))
        san,_=arco(V,[Hn,c['Kn'],c['An']]);saf,_=arco(V,[Hf,c['Kf'],c['Af']])
        Ln=np.linalg.norm(np.array(c['Kn'],float)-Hn);Lf=np.linalg.norm(np.array(c['Kf'],float)-Hf)
        sh_n=suav((san-Ln+18)/36);sh_f=suav((saf-Lf+18)/36)
        ft_n=suav((V[:,1]-(c['An'][1]-6))/14);ft_f=suav((V[:,1]-(c['An'][1]-12))/14)
        ft=np.where(lado>.5,ft_n,ft_f)*(V[:,1]>420)
        if fijo is not None:ft=suav((V[:,1]-(c['An' if fijo else 'Af'][1]-6))/14)
        W_=dict(torso=1-wl,
                tn=wl*lado*(1-sh_n)*(1-ft),sn=wl*lado*sh_n*(1-ft),
                tf=wl*(1-lado)*(1-sh_f)*(1-ft),sf=wl*(1-lado)*sh_f*(1-ft),pie=wl*ft)
        W_['lejos']=np.exp(-((V-np.array(c['Sf'],float))**2).sum(1)/(2*48**2))*(1-wl)
        return W_
    M['W']=pesos(M['body'].V);M['Wf']=pesos(M['pf'].V,0);M['Wn']=pesos(M['pn'].V,1)
    # brazos: pesos por arco
    for k,S,E,Wr in (('far',c['Sf'],c['Ef'],c['Wf']),('near',c['Sn'],c['En'],c['Wn'])):
        Vv=M[k].V;s,_=arco(Vv,[S,E,Wr]);l1=np.linalg.norm(np.subtract(E,S));l2=np.linalg.norm(np.subtract(Wr,E))
        wh=suav((s-(l1+l2)+9)/18);wf=suav((s-l1+16)/32)*(1-wh);wt=1-suav((s+14)/52)
        wu=np.clip(1-wh-wf-wt,0,1)
        t=wu+wf+wh+wt
        M['w_'+k]=(wt/t,wu/t,wf/t,wh/t)
    return c,M

def metas(c,d):
    """d=0 arriba (cadera adelante, pecho alto), d=1 estiramiento completo."""
    Hn=np.array(c['H'],float)
    Hx=np.array(c['Hs'])+(np.array(c['He'])-np.array(c['Hs']))*d
    rot=ROT_S+(ROT_E-ROT_S)*d
    T=np.column_stack([R(rot),Hx-R(rot)@Hn])
    Sn=ap(T,np.array([c['Sn']],float))[0]
    Sf=Sn+np.array((-38.,-24.))*(1-d)+np.array((-40.,-24.))*d
    Wn=np.array(c['wn_m'],float);Wf=np.array(c['wf_m'],float)
    return Hx,T,Sn,Sf,Wn,Wf,rot

def brazo(c,M,k,S,W1,T):
    s,e,w=[np.array(c[n],float) for n in (('Sf','Ef','Wf') if k=='far' else ('Sn','En','Wn'))]
    l1=np.linalg.norm(e-s);l2=np.linalg.norm(w-e)
    L=np.linalg.norm(W1-S);f=max(1.,L/((l1+l2)*.997))
    E=ik(S,W1,l1*f,l2*f,c['codo'])
    Mu=seg(s,e,S,E);Mf=seg(e,w,E,W1);Mh=np.column_stack([np.eye(2),W1-w])
    V=M[k].V;wt,wu,wf,wh=M['w_'+k]
    St=ap(T,np.array([s]))[0]
    Tt=np.column_stack([T[:,:2],T[:,2]+(S-St)])
    D=ap(Tt,V)*wt[:,None]+ap(Mu,V)*wu[:,None]+ap(Mf,V)*wf[:,None]+ap(Mh,V)*wh[:,None]
    return M[k].pinta(D)

def mueve(c,M,capa,pes,Hx,T,Sf):
    Hn=np.array(c['H'],float);Hf=np.array(c['Hf'],float)
    V=M[capa].V;W_=M[pes]
    D=ap(T,aprieta(c,V))*W_['torso'][:,None]
    for lado,Hr,K,A,tk,sk in (('n',Hn,c['Kn'],c['An'],'tn','sn'),('f',Hf,c['Kf'],c['Af'],'tf','sf')):
        K=np.array(K,float);A=np.array(A,float)
        H1=Hx+(Hr-Hn)
        l1=np.linalg.norm(K-Hr);l2=np.linalg.norm(A-K);L=np.linalg.norm(A-H1);f=max(1.,L/((l1+l2)*.999))
        K1=ik(H1,A,l1*f,l2*f,c['rod'])
        D+=ap(seg(Hr,K,H1,K1),V)*W_[tk][:,None]+ap(seg(K,A,K1,A),V)*W_[sk][:,None]
    D+=V*W_['pie'][:,None]
    D+=np.outer(W_['lejos'],Sf-ap(T,np.array([c['Sf']],float))[0])
    return D

def cuerpo(c,M,Hx,T,Sf,d,v):
    pf=M['pf'].pinta(mueve(c,M,'pf','Wf',Hx,T,Sf));pn=M['pn'].pinta(mueve(c,M,'pn','Wn',Hx,T,Sf))
    BODY,lat,fib=M['lat']
    m=M['body'];m.capa=(musculo.encender(BODY/255.,[(lat,fib,.92)],v)*255).astype(np.float32)
    t=m.pinta(mueve(c,M,'body','W',Hx,T,Sf))
    return sobre(t,sobre(pn,pf)).astype(np.float32)

def aprieta(c,V):
    """el lado de abajo del tronco se ve de frente en la pica: se recoge hacia la columna cerca del hombro."""
    Hn=np.array(c['H'],float);S=(np.add(c['Sn'],c['Sf'])/2);e=S-Hn;L=np.linalg.norm(e);e/=L
    n=np.array((-e[1],e[0]));n*=1 if n[1]>0 else -1
    s=(V-Hn)@e/L;h=(V-Hn)@n
    k=c.get('aprieta',.34)*suav((s-.28)/.55)
    ex=np.clip(h-6,0,None)*k
    return V-np.outer(ex,n)

def cabeza(c,M,T,rot,d):
    cu=ap(T,np.array([c['cuello']],float))[0]+np.array(c['baja'],float)*(1-d)+np.array(c.get('baja_fin',c['baja']),float)*d
    # la coronilla sigue la columna
    Hn=np.array(c['H'],float)
    col=ap(T,np.array([(np.add(c['Sn'],c['Sf'])/2)],float))[0]-ap(T,np.array([Hn]))[0]
    ang=np.degrees(np.arctan2(-col[1],col[0]))%360
    obj=ang+c.get('nuca',6)
    g=270-obj            # giro horario desde "coronilla abajo"
    a=np.array(c['cab_a'],float)
    Mh=np.column_stack([R(g),cu-R(g)@a])
    return M['cab'].pinta(ap(Mh,M['cab'].V)),Mh

def figura(c,M,d,v):
    Hx,T,Sn,Sf,Wn,Wf,rot=metas(c,d)
    far=brazo(c,M,'far',Sf,Wf,T)
    far[...,:3]*=.93
    bod=cuerpo(c,M,Hx,T,Sf,d,v)
    hd,Mh=cabeza(c,M,T,rot,d)
    if 'cola' in c:
        lazo=ap(Mh,np.array([c['lazo']],float))[0];a=np.array(c['cola_a'],float)
        G_=R(-9+14*d);Mc=np.column_stack([G_,lazo-G_@a])
        hd=sobre(M['cola'].pinta(ap(Mc,M['cola'].V)),hd).astype(np.float32)
    near=brazo(c,M,'near',Sn,Wn,T)
    return far,bod,hd,near

def mesa(c):
    """mesa del remo invertido, rehecha a medida: tablero, faldón y patas con la textura original."""
    f=cargar('remo-invertido-bajo-la-mesa',0);p=pre(f)
    def quad(src,dst,b=.8,sombra=1.):
        src=np.float32(src);dst=np.float32(dst)
        M=cv2.getPerspectiveTransform(src,dst)
        q=cv2.warpPerspective(p,M,(WO,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        m=poli(dst,.6,WO)
        q=q.copy();q[...,3]=255;q[...,:3]*=sombra
        return (q*m[...,None]).astype(np.float32)
    FL,FR,BR,BL=c['tab']
    alto=np.array((0,19.))
    piso=c['patas']   # y del piso bajo FL,FR,BR,BL
    def pata(tx,ty,fy,ancho,src,sombra):
        return quad(src,[(tx,ty),(tx+ancho,ty),(tx+ancho,fy),(tx,fy)],sombra=sombra)
    pat_f=[(61,215),(82,215),(82,390),(61,390)]
    pat_b=[(159,215),(177,215),(177,365),(159,365)]
    out=np.zeros((H,WO,4),np.float32)
    out=sobre(pata(BL[0]+5,BL[1]+6,piso[3],13,pat_b,.9),out)
    out=sobre(pata(BR[0]-18,BR[1]+6,piso[2],13,pat_b,.9),out)
    out=sobre(pata(FL[0]+2,FL[1]+8,piso[0],19,pat_f,1.),out)
    out=sobre(pata(FR[0]-21,FR[1]+8,piso[1],19,pat_f,1.),out)
    out=sobre(quad([(124,171),(190,175),(190,188),(76,184)],[BL,BR,FR,FL],sombra=1.05),out)
    out=sobre(quad([(70,193),(185,198),(185,207),(70,202)],[FL,FR,FR+alto,FL+alto],sombra=.9),out)
    return out

def config_metas(c):
    """posición fija de las muñecas sobre la mesa (se calcula con la postura final)."""
    Hn=np.array(c['H'],float)
    T=np.column_stack([R(ROT_E),np.array(c['He'])-R(ROT_E)@Hn])
    Sn=ap(T,np.array([c['Sn']],float))[0]
    Sf=Sn+np.array((-40.,-24.))
    s,e,w=[np.array(c[n],float) for n in ('Sn','En','Wn')];L=(np.linalg.norm(e-s)+np.linalg.norm(w-e))*.992
    a=np.deg2rad(c.get('ang_n',5.));Wn=Sn+L*np.array((-np.cos(a),-np.sin(a)))
    s,e,w=[np.array(c[n],float) for n in ('Sf','Ef','Wf')];L=(np.linalg.norm(e-s)+np.linalg.norm(w-e))*.992
    a=np.deg2rad(c.get('ang_f',2.));Wf=Sf+L*np.array((-np.cos(a),-np.sin(a)))
    c['wn_m']=Wn;c['wf_m']=Wf
    y1=Wn[1]+34;y0=Wf[1]+1
    xa=Wf[0]-62
    c['tab']=[np.array(v,float) for v in ((xa-4,y1-3),(Wn[0]+22,y1+4),(Wn[0]+34,y0+4),(xa+14,y0-3))]
    return c

def cuadro(c,M,MESA,d,v,sw=0):
    far,bod,hd,near=figura(c,M,d,v)
    o=MESA
    for capa in (far,hd,bod,near):o=sobre(capa,o)
    return o

def rellena(c,f,d):
    """cierra la muesca en V que queda encima del hombro (entre brazo y tronco)."""
    s,tx,ty=c['G'];Sn=s*metas(c,d)[2]+(tx,ty)
    Yg,Xg=np.mgrid[:H,:W]
    zona=(np.hypot(Xg-(Sn[0]-16),Yg-(Sn[1]-36))<34)&(Yg<Sn[1]-12)
    a=(f[...,3]>110).astype(np.uint8)
    cer=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
    nuevo=((cer>0)&(a==0)&zona).astype(np.uint8)
    if nuevo.sum()==0:return f
    hueco=cv2.dilate(nuevo,np.ones((9,9),np.uint8))&zona.astype(np.uint8)&(cv2.dilate(a,np.ones((3,3),np.uint8))|nuevo)
    rgb=f[...,:3].copy();rgb[f[...,3]<200]=0
    mala=(hueco>0)|((f[...,3]<200)&(cv2.dilate(nuevo,np.ones((13,13),np.uint8))>0))
    rgb=cv2.inpaint(rgb,mala.astype(np.uint8),4,cv2.INPAINT_TELEA)
    al=np.maximum(f[...,3].astype(np.float32),np.clip(cv2.GaussianBlur(nuevo.astype(np.float32),(0,0),.7)*1.6,0,1)*255)
    g=f.copy();q=hueco>0;g[...,:3][q]=rgb[q];g[...,3]=al.astype(np.uint8)
    # costura translúcida dentro de lo cerrado
    lleno=np.maximum(a,nuevo);dentro=(cv2.erode(lleno,np.ones((3,3),np.uint8))>0)&zona&(g[...,3]<252)
    if dentro.any():
        t=g[...,:3].copy();t=cv2.inpaint(t,cv2.dilate(dentro.astype(np.uint8),np.ones((3,3),np.uint8)),3,cv2.INPAINT_TELEA)
        g[...,:3][dentro]=t[dentro];g[...,3][dentro]=255
    return g

def fin(c,o,d=None):
    s,tx,ty=c['G']
    A=np.float32([[s,0,tx],[0,s,ty]])
    o=cv2.warpAffine(o.astype(np.float32),A,(W,H),flags=cv2.INTER_CUBIC).clip(0,255).astype(np.float32)
    o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    f=des(o)
    return orilla.orilla(f if d is None else rellena(c,f,d))

if __name__=='__main__':
    q=sys.argv[1];c,M=prepara(q);c.setdefault('codo',1);c.setdefault('rod',1)
    config_metas(c);MESA=mesa(c)
    print('Wn',c['wn_m'].round(),'Wf',c['wf_m'].round())
    if len(sys.argv)>2:
        ds=[float(x) for x in sys.argv[3:]] or [0,.5,1]
        S=[fin(c,cuadro(c,M,MESA,d,.3+.7*d)) for d in ds]
        mostrar(S,f'v/d3_197{q}.jpg')

def fotos(q,ds,pref):
    c,M=prepara(q);c.setdefault('codo',1);c.setdefault('rod',1);config_metas(c);MESA=mesa(c)
    for k,d in enumerate(ds):Image.fromarray(fin(c,cuadro(c,M,MESA,d,.3+.7*d))).save(f'v/{pref}_{k}.png')

def plan(i,n):
    d=float(ciclo(i,n,(0,0),(.06,0),(.40,1.),(.72,1.),(.995,0)))
    t=i/n
    env=float(np.clip((t-.40)/.07,0,1)*np.clip((.72-t)/.07,0,1));env=env*env*(3-2*env)
    d2=d-.045*env*(1-np.cos(2*np.pi*(t-.40)/.16))/2+ .006*np.sin(2*np.pi*t*5)*(1-env)
    v=.3+.62*d+.07*env*np.sin(2*np.pi*(t-.40)/.18)
    return float(d2),float(np.clip(v,.3,1.))

def animar(q):
    c,M=prepara(q);c.setdefault('codo',1);c.setdefault('rod',1);config_metas(c);MESA=mesa(c)
    n=108;out=[]
    for i in range(n):
        d,v=plan(i,n)
        out.append(fin(c,cuadro(c,M,MESA,d,v),d))
    os.makedirs('rR',exist_ok=True)
    nom=c['n']+('' if q=='h' else '-mujer')
    guardar(out,f'rR/{nom}.webp',90)
    b=np.stack([o[...,3] for o in out]).max(0);ys,xs=np.where(b>8);print(nom,'ok caja',xs.min(),ys.min(),xs.max(),ys.max())
