"""Pies en TRX: cuerpo quieto de una plancha y una pierna articulada (muslo, rodilla, pierna) que se usa dos veces. python3 a3_susp.py rod_h|rod_m [foto]"""
import sys,numpy as np,cv2
from reparar import *;from pose import *;from a3_trx import *;from a3_piso import carga,mayor,logo,sale,lienzo
from scipy.optimize import brentq
def pie(H,W,a,t,ancla,k,osc=1.,L1=52):
    """a tobillo, t punta del tenis, ancla arriba. La cinta abraza el empeine."""
    a,t,ancla=[np.array(z,float) for z in(a,t,ancla)];L=np.linalg.norm(t-a);u=(t-a)/L;n=np.array([-u[1],u[0]]);n=n if n[0]<0 else -n
    c=a+u*L*.36;f=c+n*L*.25;b=c-n*L*.20;v=ancla-c;v/=np.linalg.norm(v);J=c+v*L1*k*1.15;w=10.5*k;g=np.array([44,44,46.])*osc
    D,F=Lienzo(H,W),Lienzo(H,W);D.banda(f,J,w*.7,g*.42,5);D.banda(J-v*3*k,ancla,w,g,7);B=J+v*70*k
    D.banda(B-v*20*k,B-v*1*k,w*1.28,g*.8,7);D.banda(B-v*1*k,B+v*8*k,w*1.12,(218*osc,192*osc,24*osc),14);D.banda(B+v*8*k,B+v*16*k,w*1.28,g*.72,7);D.banda(J-v*5*k,J+v*3*k,w*1.1,g*.75,6)
    F.banda(c,J,w*.80,g,8);F.banda(c-n*w*.2,f,w*1.05,g*.9,7);return D.sale(),F.sale()
FIG=dict(
 h=dict(src='mountain-climber',i=41,cad=(352,330),kn=(400,424),an=(503,412),toe=(514,478),hom=(210,280),logos=[],
  leg=[(334,318),(331,345),(332,368),(340,391),(344,396),(350,408),(358,424),(367,438),(377,447),(383,451),(400,450),(430,443),(455,436),(465,431.5),(480,430),(497,430),(502,440),(505,450),(502,466),(500,480),(508,486),(522,481),(535,462),(536.5,440),(531,402),(522,395.5),(505,394),(498,398),(480,401),(466,402),(455,397.5),(440,392),(415,392),(405.5,392),(403,372),(401,355),(392,335),(386,318)],
  pel=[(300,250),(330,262),(355,272),(372,290),(385,310),(391,328),(386,346),(368,358),(345,364),(322,358),(308,350),(300,342)],corta=[(262,350),(300,347),(345,366),(374,353),(389,333),(420,322),(560,330),(560,560),(300,560)],
  sup=[(340,322),(384,322)],hem=[(400,357),(337,384)],mus=[(403,375),(354,414)],rod=[(406,394),(384,450),(402,449)],pan=[(440,392),(440,441),(472,402),(470,431)],pie=[(504,395),(500,430),(502,480),(522,480),(535,440)],
  fijo=[(35,290),(125,262),(105,330),(193,242),(210,280),(170,335),(110,400),(150,400),(195,400),(242,400),(110,485),(60,494),(165,526),(222,520),(250,300),(245,345)],tor=[(277,259),(277,343),(330,262),(372,290),(391,328),(345,364),(310,350)],
  mz=[(228,325),(238,298),(262,288),(290,296),(300,318),(292,342),(262,344)]),
 m=dict(src='bear-crawl-mujer',i=20,cad=(362,302),kn=(376,430),an=(466,421),toe=(481,500),hom=(258,236),logos=[(330,280,346,294),(213,310,226,326)],
  leg=[(329,300),(329,322),(330,348),(333,375),(337,405),(341,425),(346,445),(356,456),(366,463),(380,463),(400,459),(420,454),(435,447),(448,439.5),(457,440),(459,448),(465,455),(466,475),(464,500),(470,507),(482,507),(500,496),(510,472),(512,452),(508.5,440),(514,422),(511,404),(500,394),(487,393),(470,399),(466,404),(450,405),(430,402.5),(415,403),(405,404),(399,408),(398.5,385),(401,330),(400,300)],
  pel=[(310,205),(335,213),(360,222),(380,240),(393,265),(400,295),(397,318),(380,332),(355,337),(330,334),(305,325),(292,316)],corta=[(283,322),(330,336),(380,334),(401,300),(560,300),(560,560),(270,560),(278,340)],
  negc=[(314,321),(326,317),(340,317),(340,348),(312,348)],neg=[(322,290),(346,290),(346,334),(322,338)],sup=[(336,304),(396,304)],hem=[(400,328),(330,348)],mus=[(399,365),(335,390)],rod=[(399,407),(362,461),(345,440)],pan=[(430,403),(425,452),(452,405),(448,440)],pie=[(486,394),(462,452),(468,506),(500,495),(511,440)],
  fijo=[(50,235),(140,190),(110,300),(215,215),(258,236),(190,330),(100,420),(130,420),(245,420),(272,420),(80,540),(30,546),(200,570),(262,560),(270,300)],tor=[(305,250),(287,308),(335,213),(380,240),(400,295),(355,337)],
  mz=[(289,306),(292,285),(296,262),(306,256),(313,275),(308,298),(298,312)]))
def limpia(p,r=2):
    """quita el filo claro: el color del borde se toma del cuerpo"""
    a=p[...,3];d=des(p) if False else p[...,:3]/np.maximum(a[...,None],1)*255;ok=cv2.erode((a>248).astype(np.uint8),np.ones((3,3),np.uint8),iterations=r)
    _,lb=cv2.distanceTransformWithLabels(1-ok,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL);T=np.zeros((lb.max()+1,3),np.float32);T[lb[ok>0]]=d[ok>0];c=T[lb];v=(ok==0)&(cv2.boxFilter(ok.astype(np.float32),-1,(15,15))>0)
    d=np.where(v[...,None],c,d);return np.dstack([d*a[...,None]/255,a]).astype(np.float32)
def parte(c):
    f=carga(c['src'],c['i']);e=f.shape[1]/560
    for b in c['logos']:logo(f,b,48)
    f=mayor(f,90);p=pre(f);H,W=p.shape[:2]
    def z(P,b):m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.array(P)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b)[...,None]
    leg=p*z(c['leg'],.8);cu=p*(1-z(c['corta'],1.2));m=z(c['pel'],1.5)*(p[...,3:]/255);cu=cu+np.dstack([m*15,m*15,m*16,m*255])*(1-cu[...,3:]/255);cu,leg=limpia(cu),limpia(leg,3)
    if 'neg' in c:cu,leg=[x*(1-m)+np.dstack([m*17,m*17,m*18,m*255]) for x,m in((cu,z(c['negc'],1)*(cu[...,3:]/255)),(leg,z(c['neg'],1)*(leg[...,3:]/255)))]
    return cu,leg
def rod(q,foto,nom,ant,pos,clave,sep=(-22,5),n=108,fuera=False):
    c=FIG[q];cu,leg=parte(c);T=pos;cu,leg=lienzo(cu,*T),lienzo(leg,*T);M=lambda L:[(x*T[0]+T[1],y*T[0]+T[2]) for x,y in L];M1=lambda z:np.array(M([z])[0]);H,W=752,560;o=[];k=T[0]
    cad,hom,K0,a0,t0=[M1(c[z]) for z in('cad','hom','kn','an','toe')];m=pol(H,W,[M(c['mz'])],6*k)*(cu[...,3]/255);m=m*(cv2.GaussianBlur(cv2.erode((cu[...,:3].max(2)<88).astype(np.float32),np.ones((3,3))),(0,0),1.2) if q=='h' else 1);fb=fibras((H,W),20);A=np.array(ant,float);ts=[z[0] for z in clave];lejos=leg*np.array([.74,.74,.74,1.],np.float32)
    from scipy.interpolate import PchipInterpolator;pc=PchipInterpolator(ts,np.array([z[1] for z in clave],float))
    for i in ([0,14,24,54] if foto else range(n)):
        x=min(max(ciclo(i,n,(0,0),(.42,1),(.54,1),(.96,0)),0),1);x=x*.985+.0075+.0075*np.sin(6*np.pi*i/n);g=pc(x)
        def tob(g,dy): # la cinta no se estira: la cadera sube lo justo para que el tobillo siga en su circulo
            d=(g[:2]+(0,dy))*k;return gira([a0],K0,g[3],*(gira([K0],cad,g[2],*d)[0]-K0))[0]
        LC=np.linalg.norm(tob(pc(0.),0)-A);g[1]+=brentq(lambda d:np.linalg.norm(tob(g,d)-A)-LC,-150,150);dh=g[:2]*k;gt,gs,gp=g[2:5]
        tr=M(c['tor']);wt=[np.clip((z[0]-hom[0])/(cad[0]-hom[0]),0,1) for z in tr];fi=M(c['fijo'])
        Qt=[np.array(z)*(1-u)+gira([z],cad,gp,*dh)[0]*u for z,u in zip(tr,wt)]
        t_=encender(cu/255.,[(m,fb,.85)],.4+.55*x);t_[...,:3]=np.minimum(t_[...,:3],t_[...,3:]);b=deforma((t_*255).astype(np.float32),fi+tr,fi+Qt)
        def pierna(im,off):
            d=dh+np.array(off)*k;P,Q=[],[]
            def pon(a,b_):P.extend([tuple(z) for z in a]);Q.extend([tuple(z) for z in b_])
            dk=gira([K0],cad,gt,*d)[0]-K0;S=M(c['sup']);pon(S,[u*.45+v*.55 for u,v in zip(gira(S,cad,gp,*d),gira(S,cad,gt,*d))]);R=M(c['hem'])+M(c['mus']);pon(R,gira(R,cad,gt,*d));R=M(c['rod']);pon(R,gira(R,K0,(gt+gs)/2,*dk));R=M(c['pan'])+M(c['pie']);pon(R,gira(R,K0,gs,*dk))
            mid=[(K0+a0)/2,(cad+K0)/2];pon([mid[0]],gira([mid[0]],K0,gs,*dk));pon([mid[1]],gira([mid[1]],cad,gt,*d));return deforma(im,P,Q),gira([a0,t0],K0,gs,*dk)
        L,pl=pierna(lejos,sep);N,pc_=pierna(leg,(0,0));d1,f1=pie(H,W,*pc_,A,k);d0,f0=pie(H,W,*pl,A+np.array(sep)*k*(.6,0),k,.75)
        r=sobre(f0,sobre(L,sobre(d0,0*L)));r=r if fuera else sobre(d1,r);r=sobre(b,r);r=sobre(N,r);r=sobre(d1,r) if fuera else r;r=sobre(f1,r);o.append(r)
        if i%27==0:print((pc_[0]).round(),np.linalg.norm(pc_[0]-A).round(1),end=' ')
    sale(o,len(o) if foto else n,nom,foto)
if __name__=='__main__':
    a=sys.argv[1];F_=len(sys.argv)>2
    if a=='rod_h':rod('h',F_,'rodillas-al-pecho-en-trx',(400,-900),(.82,10,140),[(0,(16,-4,-56,12,-10)),(.45,(12,-14,-6,-19,-3)),(1,(-14,-18,27,-14,6))])
    if a=='rod_m':rod('m',F_,'rodillas-al-pecho-en-trx-mujer',(400,-900),(.82,10,140),[(0,(6,14,-74,8,-16)),(.45,(6,4,-20,-24,-3)),(1,(-10,-8,20,-22,6))],sep=(-24,4))
    if a=='pica_m':rod('m',F_,'pica-en-trx-mujer',(400,-900),(.82,10,170),[(0,(6,14,-74,8,-16)),(.5,(2,-45,-52,28,-32)),(1,(-8,-100,-32,52,-48))],fuera=True,sep=(-24,4))
    if a=='pica_h':rod('h',F_,'pica-en-trx',(400,-900),(.82,10,170),[(0,(16,-4,-56,12,-10)),(.5,(8,-45,-36,30,-25)),(1,(-6,-95,-14,52,-42))],fuera=True)
