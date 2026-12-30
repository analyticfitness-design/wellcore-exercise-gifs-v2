"""190 vacuum sentado. python3 b3_sentado.py h|m [foto]
Hombre: torso de pogo-hops (brazos abajo) sobre las piernas y la silla de sentadilla-en-silla; antebrazos a las rodillas.
Mujer: sentadilla-en-silla-mujer, brazos bajados a los muslos."""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde,tintar
from pose import *
import orilla
from b3_acostado import poli,hueso,rota,sobre

def carga(s,i):
    F,_=leer(f'g/{s}.webp');f=verde(F[i][None])[0]
    if f.shape[1]!=560:f=des(cv2.resize(pre(f),(560,752),interpolation=cv2.INTER_AREA))
    n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>40).astype(np.uint8));k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    return f
H,W=752,560
Y,X=np.mgrid[:H,:W].astype(np.float32)

def capas_h():
    s=carga('sentadilla-en-silla',58);g=carga('pogo-hops',0);ps=pre(s)
    c1=np.array((282,283.5));c2=np.array((269,376.));k=1.03
    T=np.float32([[k,0,c2[0]-k*c1[0]],[0,k,c2[1]-k*c1[1]]]);tr=lambda p:cv2.warpAffine(p,T,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    m=lambda p:tuple(c2+k*(np.array(p)-c1))
    pg=pre(g)
    # tono de piel del torso de pie igual al del torso sentado
    def piel(p,x0,y0,x1,y1):
        a=p[y0:y1,x0:x1].reshape(-1,4);a=a[(a[:,3]>250)&(a[:,0]-a[:,2]>40)];return np.median(a[:,:3],0)
    gan=piel(ps,220,320,300,380)/piel(pg,232,230,330,295);gan=1+(gan-1)*.85
    w=np.clip((pg[...,0]-pg[...,2]-14)/22,0,1)[...,None];pg[...,:3]*=1+(gan-1)*w;pg[...,:3]=np.minimum(pg[...,:3],pg[...,3:])
    iz=poli(H,W,[(146,258),(172,251),(197,254),(203,268),(204,300),(202,345),(200,394),(146,394)],.6)
    de=poli(H,W,[(350,268),(357,254),(382,250),(412,258),(414,394),(350,394),(350,300)],.6)
    E1,E2=(184,255),(371,253)
    tapa=poli(H,W,[],.6,[(E1[0]-1,E1[1]+1,13.5),(E2[0]+1,E2[1]+1,13.5)])
    torso=pg*(1-np.maximum(iz,de)*(1-tapa))[...,None]*np.clip((336-Y)/2,0,1)[...,None]
    brazos=[pg*np.maximum(iz,poli(H,W,[],.6,[(E1[0]-1,E1[1]+1,13)]))[...,None]*np.clip((Y-242)/6,0,1)[...,None],
            pg*np.maximum(de,poli(H,W,[],.6,[(E2[0]+1,E2[1]+1,13)]))[...,None]*np.clip((Y-242)/6,0,1)[...,None]]
    torso=tr(torso)
    wb=np.interp(X[0],[120,180,197,230,262,295,312,330,440],[386,391,391,398,400,397,389,392,392])
    torso*=np.clip((wb[None]+9-Y),0,1)[...,None]
    bajo=np.clip((Y-wb[None])+.5,0,1)[...,None];lower=ps*bajo
    silla=ps*(poli(H,W,[(126,290),(150,290),(186,298),(186,325),(158,327),(160,402),(134,402)],.5)*(1-bajo[...,0]))[...,None]
    # listón del espaldar detrás del cuerpo
    xs=np.arange(W,dtype=np.float32);src=160+np.abs(((xs-160)%40)-20);mx=np.tile(src,(H,1))
    lis=cv2.remap(ps,mx,(Y-(xs[None]-src[None])*.04).astype(np.float32),cv2.INTER_LINEAR)*poli(H,W,[(172,299),(232,301),(232,325),(172,325)],.5)[...,None]
    base=sobre(silla,lis)
    # etiqueta clara en la cadera y ranura blanca entre pierna y pata de la silla
    for x0,y0,x1,y1,col in((308,384,328,408,(12,11,12)),(252,536,274,606,None)):
        r=lower[y0:y1,x0:x1];u=r[...,:3]*255/np.maximum(r[...,3:],1);z=(u.min(-1)>140)&(u.max(-1)-u.min(-1)<50)&(r[...,3]>20)
        z=cv2.dilate(z.astype(np.uint8),np.ones((3,3)))>0
        if col:r[z,:3]=np.array(col,np.float32)*(r[z,3:]/255)
        else:r[z]=0
    # antebrazos a las rodillas
    Ei,Ed=m(E1),m(E2);Fi,Fd=m((172,366)),m((384,366))
    a1=hueso(tr(brazos[0]),Ei,Fi,Ei,(233,438));a2=hueso(tr(brazos[1]),Ed,Fd,Ed,(355,438))
    br=sobre(a1,a2)
    return base,torso,lower,br

C=dict(
 h=dict(n='vacuum-sentado',
   # (punto, hundido, al tomar aire)
   mueve=[((202,330),(3,-2),(-2,0)),((204,348),(11,-3),(-3,0)),((206,366),(13,-4),(-4,0)),((204,384),(7,-3),(-2,0)),
          ((312,330),(-3,-2),(2,0)),((310,348),(-11,-3),(3,0)),((308,366),(-13,-4),(4,0)),((311,384),(-7,-3),(2,0)),
          ((269,375),(0,-9),(0,2)),((269,345),(0,-7),(0,1)),((240,358),(6,-6),(-1,1)),((298,358),(-6,-6),(1,1)),
          ((232,297),(-2,-5),(0,-2)),((312,294),(2,-5),(0,-2)),((269,300),(0,-6),(0,-2)),((210,305),(-5,-3),(-1,0)),((306,305),(5,-3),(1,0))],
   fijo=[(232,398),(262,402),(295,398),(195,392),(322,392),(186,290),(180,320),(172,345),(160,280),(350,290),(356,320),(362,345),(378,280),
         (269,235),(269,190),(230,140),(310,140),(269,120),(190,250),(350,250),(100,300),(450,300),(100,500),(450,500),(269,450),(269,600),(150,400),(390,400),(150,150),(400,150),(150,330),(400,330)],
   mus=[[(203,340),(230,348),(252,362),(269,366),(288,362),(308,346),(312,362),(309,384),(300,397),(269,402),(238,398),(204,386),(201,362)]],ang=4,
   somb=[(269,349,24,19,.36),(219,362,12,22,.30),(296,362,12,22,.30),(269,386,24,9,.16)],reb=[(241,329,16,5,.28,34),(298,329,16,5,.28,-34)],k=1.0,cierra=[(366,332,394,356)]),
 m=dict(n='vacuum-sentado-mujer',
   mueve=[((274,272),(-2,-2),(-1,0)),((276,291),(3,-2),(-1,0)),((276,302),(14,-4),(-3,0)),((277,315),(23,-5),(-5,0)),((277,328),(23,-5),(-5,0)),((276,341),(15,-5),(-4,0)),
          ((278,349),(8,-3),(-2,0)),((295,342),(17,-7),(-4,0)),((300,315),(14,-4),(-3,0)),((322,320),(6,-2),(-1,0))],
   fijo=[(281,362),(290,376),(320,385),(360,385),(392,370),(374,340),(373,318),(376,292),(383,274),(340,289),(310,290),(282,250),(350,230),(390,200),(360,150),(300,150),
         (340,353),(372,339),(250,376),(100,300),(200,300),(470,300),(100,100),(470,100),(230,450),(420,450),(200,250),(450,200)],
   mus=[[(279,297),(305,294),(336,297),(358,310),(357,332),(340,341),(306,349),(281,341),(277,318)]],ang=8,
   somb=[(292,318,17,24,.42),(325,332,22,10,.18)],reb=[(300,296,20,5,.22,-12)],k=1.0),
 )

ARM=[(116,173),(170,177),(199,175),(260,172),(300,174),(328,177),(345,172),(362,168),(379,167),(393,176),(401,190),(403,206),(397,219),(386,228),(370,232),(349,229),(320,219),(294,213),(233,204),(199,196),(181,197),(159,192),(141,186),(121,178)]
LEJOS=[(30,150),(299,150),(299,168),(308,176),(308,240),(30,240)]
def capas_m():
    f=orilla.orilla(carga('sentadilla-en-silla-mujer',0))
    rojo=[[(245,428),(256,409),(272,395),(300,383),(327,382),(349,391),(362,408),(354,425),(312,438),(264,445),(246,440)],[(234,415),(258,402),(280,392),(262,414),(240,422)],
          [(140,416),(168,393),(200,378),(232,372),(258,381),(252,398),(224,412),(190,418),(166,415)],[(372,438),(388,420),(398,398),(408,394),(410,432),(396,450),(380,457),(370,453)]]
    z=np.zeros((H,W),np.uint8)
    for r_ in rojo:cv2.fillPoly(z,[np.array(r_,np.int32)],1)
    v=f[...,:3].astype(np.float32);roj=(v[...,0]-v[...,1]>62)&(f[...,3]>200)
    z=((cv2.dilate(z,np.ones((13,13)))>0)&(cv2.dilate((roj&(z>0)).astype(np.uint8),np.ones((15,15)))>0)).astype(np.uint8)
    opaco=(f[...,3]>235);piel=cv2.erode((opaco&(v[...,0]-v[...,2]>45)&(v[...,0]>115)&(v[...,1]>65)).astype(np.uint8),np.ones((5,5)))>0
    malo=((z>0)|~piel).astype(np.uint8)
    base_=cv2.inpaint(f[...,:3],((z>0)|(~piel&(cv2.dilate(z,np.ones((61,61)))>0))).astype(np.uint8),9,cv2.INPAINT_TELEA).astype(np.float32)
    base_=cv2.GaussianBlur(base_,(0,0),4)
    R=v[...,0];nz=cv2.GaussianBlur(R*(z>0),(0,0),7)/np.maximum(cv2.GaussianBlur((z>0).astype(np.float32),(0,0),7),.05)
    det=np.clip((R+6)/(nz+6),.72,1.3);det=cv2.GaussianBlur(det.astype(np.float32),(0,0),.8)
    nuevo=np.clip(base_*(det[...,None]**np.array([.8,.95,1.05],np.float32)),0,255)
    w=cv2.GaussianBlur(z.astype(np.float32),(0,0),2.5)[...,None]*(cv2.GaussianBlur((f[...,:3].max(-1)>70).astype(np.float32),(0,0),.7)*opaco)[...,None]
    f[...,:3]=(v*(1-w)+nuevo*w).round()
    # sombra arrastrada del short sobre el muslo lejano: piel del mismo muslo
    mz=(poli(H,W,[(204,379),(228,375),(250,376),(261,381),(252,392),(228,393),(206,388)],1.4)*(f[...,3]>60))[...,None]
    cl=cv2.warpAffine(f[...,:3],np.float32([[1,0,30],[0,1,-11]]),(W,H)).astype(np.float32);cl_a=cv2.warpAffine(f[...,3],np.float32([[1,0,30],[0,1,-11]]),(W,H))
    mz=mz*(cl_a[...,None]>200);f=f.copy();f[...,:3]=(f[...,:3]*(1-mz)+cl*mz).round()
    # short completo por detrás: lo que en la fuente era glúteo encendido queda de la misma tela
    ms=cv2.GaussianBlur((poli(H,W,[(362,416),(378,398),(394,398),(404,408),(404,430),(398,441),(388,449),(376,453),(372,448),(374,440),(370,428)],0)*(f[...,3]>40)).astype(np.float32),(0,0),.7)[...,None]
    tela=np.array((25,23,23),np.float32)
    g_=f[...,:3].astype(np.float32);L_=cv2.GaussianBlur(g_[...,0],(0,0),1.5);rel=np.clip(L_/max(np.median(L_[ms[...,0]>.5]),1),.75,1.25)[...,None]
    gr=cv2.GaussianBlur(np.random.default_rng(3).normal(size=(H,W)).astype(np.float32),(0,0),.8)[...,None]
    f=f.copy();f[...,:3]=np.clip(g_*(1-ms)+(tela*rel*np.clip(1.08-(Y-400)[...,None]*.003,.8,1.08)+gr*3)*ms,0,255).round()
    p=pre(f);S=(376,196)
    brazo=poli(H,W,ARM,.6);cir=poli(H,W,[],.6,[(S[0],S[1]+2,23)])
    brazo=brazo*(1-cv2.GaussianBlur(((f[...,:3].max(-1)<58)&(f[...,3]>200)&(X>268)&(X<368)&(Y>np.maximum(207,213+.26*(X-294)))).astype(np.float32),(0,0),.6))
    near=p*brazo[...,None]
    osc=(f[...,:3].max(-1)<70)&(X>270)&(Y>212)
    lejos=poli(H,W,LEJOS,.6)*(1-cv2.GaussianBlur(osc.astype(np.float32),(0,0),.6))
    hueco=np.maximum(brazo*(1-cir),lejos*(X<309))
    base=p*(1-hueco)[...,None]
    # pecho, cuello y top: de ella misma de pie y de perfil (volteada), que ya los tiene con el brazo abajo
    esp=carga('aterrizaje-a-dos-piernas-desde-cajon-drop-landing-mujer',0)[:,::-1].copy();e_=pre(esp)
    k=1.45;c1=np.array((291,189.));c2=np.array((277,286.))
    e_=cv2.warpAffine(e_,np.float32([[k,0,c2[0]-k*c1[0]],[0,k,c2[1]-k*c1[1]]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    e_=(e_*1.0+np.clip((e_-cv2.GaussianBlur(e_,(0,0),1.3))*.6,-18,18)).clip(0,255)
    def med(q_,x0,y0,x1,y1):
        a=q_[y0:y1,x0:x1].reshape(-1,4);a=a[(a[:,3]>250)&(a[:,0]-a[:,2]>35)];return np.median(a[:,:3],0)
    gan=med(p,312,150,345,175)/med(e_,312,150,345,175)
    wp=np.clip((e_[...,0]-e_[...,2]-14)/20,0,1)[...,None];e_[...,:3]*=(1+(gan-1)*wp);e_[...,:3]=np.minimum(e_[...,:3],e_[...,3:])
    zona_=poli(H,W,[(296,154),(330,152),(356,160),(372,172),(366,205),(348,230),(345,292),(266,295),(236,270),(240,228),(278,205),(294,176)],1.4)
    base=base*(1-zona_[...,None]);pecho=e_*zona_[...,None]
    base=(pecho+base).clip(0,255).astype(np.float32)
    def quita_rayas(q_):
        z_=poli(H,W,[(339,220),(358,220),(352,250),(353,270),(350,292),(337,292),(337,268),(344,250)],0)>.5
        u=(q_[...,:3]*255/np.maximum(q_[...,3:],1)).clip(0,255).astype(np.uint8);malo=(z_&(q_[...,3]>60)&((u.max(-1)<85)|(u.min(-1)>150))).astype(np.uint8)
        malo=cv2.dilate(malo,np.ones((3,3)));fix=cv2.inpaint(u,malo,5,cv2.INPAINT_TELEA).astype(np.float32)*q_[...,3:]/255
        return np.where(malo[...,None]>0,np.dstack([fix,q_[...,3]]),q_).astype(np.float32)
    base=quita_rayas(base)
    # corte: tronco (se deforma) y piernas con silla (quietas)
    yc=np.interp(X[0],[0,250,300,340,372,392,560],[376,376,382,392,392,376,376])[None]
    arriba=base*np.clip(yc+1.5-Y,0,1)[...,None];abajo=base*np.clip(Y-yc+1.5,0,1)[...,None]
    # brazo cercano: rígido desde el hombro, mano apoyada en el muslo
    Wr=(197,187);W2=(338,394)
    b=hueso(near,S,Wr,S,W2)
    bs=hueso(near*(1-poli(H,W,[(110,165),(197,165),(197,206),(110,200)],.5))[...,None],S,Wr,S,W2)
    # mano relajada (dorso y dedos) de ella misma de pie, apoyada sobre el muslo
    h_=carga('aterrizaje-a-dos-piernas-desde-cajon-drop-landing-mujer',0)[:,::-1].copy();h_=pre(h_)
    hp=[(559-x,y) for x,y in [(223,286),(222,298),(221.5,307),(222,317),(223.5,325),(224,334),(227,340),(229.5,343.5),(232,342),(234,345.5),(237.5,345),(239,340),(241.5,338),(244,333),(249,327),(251,318),(251,310),(249,304),(245,297),(242,288),(238,283),(229,282)]]
    mk=poli(H,W,hp,.6);h_=h_*mk[...,None]
    def tono(q_,x0,y0,x1,y1):
        a=q_[y0:y1,x0:x1].reshape(-1,4);a=a[(a[:,3]>250)&(a[:,0]-a[:,2]>30)];return np.median(a[:,:3],0)
    gh=tono(bs,int(W2[0])-4,W2[1]-24,int(W2[0])+14,W2[1]-4)/tono(h_,316,292,336,318);h_[...,:3]=np.minimum(h_[...,:3]*gh,h_[...,3:])
    wm=(327,288);mn=rota(h_,wm,-58,(W2[0]-wm[0]+1,W2[1]-wm[1]-3),1.36)
    br=sobre(mn,bs)
    br=br.copy();r_=br[200:300,336:385];z_=cv2.morphologyEx(r_,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)));w_=np.clip((z_[...,3:]-r_[...,3:])/60,0,1);r_[:]=r_*(1-w_)+z_*w_
    br=quita_rayas(br)
    # brazo lejano: la misma pieza, más oscura, hacia el muslo lejano
    d=np.array((-70,-6.))
    lj=rota(br,S,0,tuple(d),1.0);lj=lj.copy();lj[...,:3]*=.84;lj*=np.clip((Y-262)/12,0,1)[...,None]
    return lj,arriba.astype(np.float32),abajo.astype(np.float32),br.astype(np.float32)

def go(q,foto=False):
    c=C[q];base,torso,lower,br=globals()['capas_'+q]()
    n=108;o=[]
    rgb=des(torso);sat=rgb[...,0].astype(int)-rgb[...,2];pi=cv2.GaussianBlur(((sat>26)&(rgb[...,3]>200)).astype(np.float32),(0,0),1.)
    mm=pol(H,W,c['mus'],6)*pi;fb=fibras((H,W),c['ang'],fino=1.7,largo=28)
    som=np.zeros((H,W),np.float32);luz_=np.zeros((H,W),np.float32)
    for x,y,a,b,f in c['somb']:som=np.maximum(som,f*np.exp(-((X-x)/a)**2-((Y-y)/b)**2))
    for x,y,a,b,f,ang in c['reb']:
        t=np.radians(ang);u=(X-x)*np.cos(t)-(Y-y)*np.sin(t);v_=(X-x)*np.sin(t)+(Y-y)*np.cos(t);luz_=np.maximum(luz_,f*np.exp(-(u/a)**2-(v_/b)**2))
    K=c['k']
    for i in ([0,54] if foto else range(n)):
        t_=i/n
        d=ciclo(i,n,(0,0),(.12,-.35),(.47,1),(.68,1),(.995,0));v,r=max(d,0),max(-d,0)
        h=v+.05*np.sin(2*np.pi*t_*9)*v+.04*np.sin(2*np.pi*t_*2)*(1-v)
        tx=encender(torso/255.,[(mm,fb,.9)],.34+.66*v).astype(np.float32)
        tx[...,:3]*=(1-(v*som*pi)[...,None]*np.array([.78,1.0,1.1],np.float32)+(v*luz_*pi)[...,None]);tx[...,:3]=np.minimum(tx[...,:3],tx[...,3:])
        P=[a for a,_,_ in c['mueve']]+c['fijo']
        hund=lambda a,bx:(.68 if (q=='m' and bx>0) or (q=='h' and (a[0]-269)*bx<0) else 1)
        Q=[(a[0]+b[0]*h*hund(a,b[0])+r*z[0],a[1]+b[1]*h+r*z[1]) for a,b,z in c['mueve']]+c['fijo']
        g=deforma((tx*255).astype(np.float32),P,Q)
        so=cv2.GaussianBlur(cv2.warpAffine(br[...,3],np.float32([[1,0,2],[0,1,5]]),(W,H)),(0,0),3)/255
        lw=lower.copy();lw[...,:3]*=(1-.3*so)[...,None]
        if q=='h':o.append(sobre(br,sobre(lw,sobre(g,base))))
        else:
            lj=base;so=cv2.GaussianBlur(cv2.warpAffine(br[...,3],np.float32([[1,0,-4],[0,1,3]]),(W,H)),(0,0),3)/255
            fondo=sobre(lj,lower);r_=sobre(g,fondo);r_=r_.copy();r_[...,:3]*=(1-.28*so)[...,None];o.append(sobre(br,r_))
    sal=[]
    for x in o:
        if K!=1:x=cv2.warpAffine(x.astype(np.float32),np.float32([[K,0,280*(1-K)],[0,K,400*(1-K)]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
        x=x.copy()
        for x0,y0,x1,y1 in c.get('cierra',()):
            r=x[y0:y1,x0:x1];z=cv2.morphologyEx(r,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)),borderType=cv2.BORDER_REPLICATE);w=np.clip((z[...,3:]-r[...,3:])/60,0,1);r[:]=r*(1-w)+z*w
        x[...,:3]=np.minimum(x[...,:3],x[...,3:]);sal.append(orilla.orilla(des(x)))
    guardar(np.stack(sal),80 if foto else [42,42,41]*(n//3),(f'v/b3_f_{c["n"]}' if foto else f'rF/{c["n"]}')+'.webp',90)
if __name__=='__main__':
    for q in sys.argv[1]:go(q,len(sys.argv)>2)
