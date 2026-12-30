"""173 pica en TRX: brazos quietos, cuerpo rigido que gira en el hombro y piernas rectas de flexion-en-pica. python3 a3_pica.py m|h [f]"""
import sys;from a3_piernas import *
F_=dict(
 m=dict(src='bear-crawl-mujer',i=20,hom=(235,262),cad=(354,280),R=52,man=(65,540),logos=[(330,280,346,294),(213,310,226,326),(136,306,152,328)],
  arm=[(185,252),(187,243),(192,234),(201,226.5),(215,222.5),(232,221.5),(248,222),(258,224.5),(267,231),(274,240),(278,251),(278.5,262),(276,274),(270,283),(264,288.5),(266,298),(269,308),(272,320),(275,334),(275.5,345),(274,380),(274.5,430),(272.5,480),(270.5,540),(275,575),(275,600),(150,600),(150,545),(225,545),(225,340),(221,326),(212,316),(204,303),(198,290),(192,276),(186,258)],
  far=[(76,280),(116,280),(125,318),(128,420),(110,560),(0,570),(0,520),(68,500),(70,420)],yb=292,ftop=(103,322),fr=21,corte=344,
  negro=[(214,300),(290,288),(284,322),(278,328),(255,340),(226,347.5),(214,345)],cu=[(0,100),(262,100),(420,150),(403,290),(398,314),(381,331),(354,335.5),(320,331),(283,322),(226,348),(170,348),(140,320),(122,320),(100,324),(60,300),(0,260)],
  mz=[(264,222),(283,225),(302,233),(311,250),(313,268),(309,287),(300,303),(285,312),(272,317),(284,300),(292,280),(292,260),(284,243),(272,231)],
  leg='flexion-en-pica-mujer',lp=[(420,200),(428,225),(437,245),(442,270),(445,290),(451,310),(465,334),(478,351),(488,369),(495,385),(498,410),(500,440),(502,463),(508,488),(516,490),(521,505),(528,525),(522,541),(495,549),(460,551),(436,547),(431,537),(443,526),(460,514),(472,504),(472,485),(475.5,465),(470,450),(465,435),(455,410),(440,385),(426,364),(415,345),(405,331),(397,307),(385.5,285),(373,262),(364,241),(345,238),(330,237),(323,217),(309,197),(292,184),(280,180),(280,130),(420,130)],lc=(364,190),lR=51,an=(490,484),toe=(438,541),kL=1.02,rot=-70,a0=2,le=0,mzL=1.),
 h=dict(src='mountain-climber',i=41,hom=(207,288),cad=(342,313),R=48,man=(105,490),logos=[],
  arm=[(163,265),(170,256),(181,249),(198,246.5),(212,246.5),(226,251),(238,258),(247,269),(251.5,283),(251,297),(245,306),(236,311.5),(240,324),(244,338),(245.5,344.5),(262,350),(262,570),(130,570),(130,505),(188,505),(191,349),(181,341),(172,330),(168,316),(169,305),(172,296),(165,284),(162,275)],
  far=[(112,300),(170,300),(165,352),(160,420),(130,520),(30,520),(50,480),(104,465)],yb=308,ftop=(136,345),fr=21,corte=350,
  negro=[(160,290),(262,290),(262,343.5),(246,344.5),(191,349),(178,349),(165,345)],cu=[(0,180),(420,180),(394,300),(388,330),(372,350),(350,360),(330,357),(300,347),(262,344),(191,349),(160,345),(140,336),(130,330),(118,334),(100,338),(60,330),(0,300)],
  mz=[(247,322),(256,298),(272,286),(296,290),(303,316),(296,343),(262,344),(248,343)],
  leg='flexion-en-pica',lp=[(392,215),(402,243),(420,277),(419.5,288),(427,310),(430,330),(437,344),(450,357),(465,374),(480,397),(483,415),(487,440),(492,465),(500,490),(508,503),(512,518),(519,530),(507,541),(485,552),(455,554),(437,550),(434,540),(449,528),(462,514),(466,500),(470,492),(469,478),(462,455),(450,435),(437,415),(425,395),(411,376),(400,361),(396,353),(388,335),(377,321.5),(366,321),(352,302),(334,287),(331,250),(327,224),(318,208),(301,199),(284,197),(284,170),(370,165)],lc=(338,226),lR=50,an=(486,502),toe=(440,546),kL=.95,rot=-66,a0=2))
def piel(p):
    "quita el rojo de una piel iluminada"
    r=p[...,0];q=p.copy();s=(r-p[...,2]>25);q[...,1]=np.where(s,np.maximum(p[...,1],r*.665),p[...,1]);q[...,2]=np.where(s,np.maximum(p[...,2],r*.49),p[...,2]);return q
def hacer(q,foto):
    c=F_[q];f=carga(c['src'],c['i']);H,W=f.shape[:2];e=W/560
    for b in c['logos']:logo(f,b,48)
    p=pre(mayor(f,90));cp=parte(FIG[q])[0];Y,X=np.mgrid[:H,:W]/e
    def zz(P,b,hh=H,ww=W,ee=e):m=np.zeros((hh,ww),np.uint8);cv2.fillPoly(m,[(np.array(P)*ee*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b*ee)[...,None]
    A=zz(c['arm'],.4);A0=A*np.clip((Y-c['yb'])*e/4+.5,0,1)[...,None];arm=limpia(p*A,1);p=cp;far=p*zz(c['far'],.5)*np.clip((Y-c['ftop'][1]+4)*e,0,1)[...,None]
    disc=lambda o,r:np.clip((r-np.hypot(X-o[0],Y-o[1]))*e+.5,0,1)[...,None]
    # remate redondo del brazo lejano con su propio color
    col=np.median(p[(np.hypot(X-c['ftop'][0],Y-c['ftop'][1]-12)<9)&(p[...,3]>250)][:,:3],0);d=disc(c['ftop'],c['fr']);far=sobre(far,np.dstack([np.repeat(d,3,2)*col,d*255]).astype(np.float32))
    yb_=c['yb']-6;n=zz(c['negro'],.5);ne=np.dstack([n*21,n*21,n*22,n*255]);base=p*(1-A0)*(1-n)*zz(c['cu'],.6)+ne;ds=disc(c['cad'],c['R']);base=sobre(base,np.dstack([ds*21,ds*21,ds*22,ds*255]).astype(np.float32))
    w=zz([(196,yb_),(286,yb_),(284,322),(226,347),(206,345)] if q=='m' else [(176,yb_),(262,yb_),(262,343.5),(191,348.5),(176,343)],.5);base=sobre(base,np.dstack([w*21,w*21,w*22,w*255]).astype(np.float32))
    # detras del hombro: piel, para que no quede hueco al girar
    h=disc(c['hom'],34);cs=np.array([178,122,92.]);base=sobre(base,np.dstack([np.repeat(h,3,2)*cs,h*255]).astype(np.float32))
    S=(.735,8,215) if q=='m' else (.74,20,205);k=S[0];M=lambda L:[(x*k+S[1],y*k+S[2]) for x,y in L];arm,far,base=[lienzo(x.astype(np.float32),*S) for x in(arm,far,base)]
    g=carga(c['leg'],0);h2,w2=g.shape[:2];e2=w2/560;kl=k*c['kL'];h0=np.array(M([c['cad']])[0]);TL=(kl,h0[0]-c['lc'][0]*kl,h0[1]-c['lc'][1]*kl);l=pre(g);l=limpia(l*zz(c['lp'],.5,h2,w2,e2),2);l=lienzo(l,*TL)
    ML=lambda z:np.array((z[0]*TL[0]+TL[1],z[1]*TL[0]+TL[2]));an,toe=ML(c['an']),ML(c['toe']);ang=np.degrees(np.arctan2(*(an-h0)[::-1]))
    YY,XX=np.mgrid[:752,:560];u=(an-h0)/np.linalg.norm(an-h0);sd=(XX-h0[0])*u[0]+(YY-h0[1])*u[1];rr=np.hypot(XX-h0[0],YY-h0[1]);l=l*np.maximum(np.clip(sd+.5,0,1),np.clip(c['lR']*kl-rr+.5,0,1))[...,None]
    # dentro del disco de la cadera todo es tela
    fa=np.clip((sd+(16 if q=='m' else 34)*k)/(24*k),0,1);fa=(fa*fa*(3-2*fa))[...,None];l=l*fa
    m=pol(752,560,[M(c['mz'])],2.2 if q=='m' else 5)*(base[...,3]/255)
    m=m*(cv2.GaussianBlur((base[...,0]-base[...,2]>28).astype(np.float32),(0,0),.8) if q=='m' else 1);fb=fibras((752,560),20);hom=np.array(M([c['hom']])[0]);man=np.array(M([c['man']])[0]);n=108;o=[]
    pe=pol(752,560,[M([(172,298),(207,298),(230,300),(230,352),(168,350),(150,335),(160,320)])],1.5)[...,None]
    pos=lambda x,t:gira([h0],hom,c['rot']*x)[0]+gira([an],h0,t-ang)[0]-h0
    AN=np.array((pos(0,3)[0]-14,-900.));LC=np.linalg.norm(pos(0,3)-AN);sep=np.array((-20,4))*k
    for i in ([0,12,20,28,40,54] if foto else range(n)):
        x=min(max(ciclo(i,n,(0,0),(.42,1),(.54,1),(.96,0)),0),1);x=x*.985+.0075+.0075*np.sin(6*np.pi*i/n);r=c['rot']*x;th=brentq(lambda t:np.linalg.norm(pos(x,t)-AN)-LC,-25,75);dh=gira([h0],hom,r)[0]-h0
        t=encender(base/255.,[(m,fb,.82)],.55+.45*x);t[...,:3]=np.minimum(t[...,:3],t[...,3:]);y_=np.clip((x-.5)/.3,0,1)*(q=='m');y_=y_*y_*(3-2*y_);t=t*255*(1-pe*y_)+np.array([21,21,22,255.])*pe*y_*(t[...,3:]);b=rg(t.astype(np.float32),hom,r)
        def pierna_(off):d=dh+off;return rg(l,h0,th-ang,d),gira([an,toe],h0,th-ang,*d)
        N,pn=pierna_(np.zeros(2));L,pl=pierna_(sep);d1,f1=pie(752,560,*pn,AN,k);d0,f0=pie(752,560,*pl,AN+sep*(.8,0),k,.75)
        s=sobre(f0,sobre(L*OSC,d0));s=sobre(b,s);s=sobre(rg(far,man,(13 if q=='m' else 9)*x),0*s) if 0 else sobre(s,rg(far,man,(13 if q=='m' else 8)*x))
        s=sobre(f1,sobre(d1*0,sobre(N,sobre(d1,s))));s=sobre(b*rg(np.repeat(np.clip(m*1.6,0,1)[...,None],4,2).astype(np.float32),hom,r),s) if q=='m' else s;o.append(sobre(arm,s))
    print(LC,AN,th);sale(o,n,'pica-en-trx'+('-mujer' if q=='m' else ''),foto)
if __name__=='__main__':hacer(sys.argv[1],len(sys.argv)>2)
