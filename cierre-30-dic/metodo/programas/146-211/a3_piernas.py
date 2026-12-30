"""Muneco acostado de una sola pose: torso + muslo + pierna (la de cerca se usa dos veces). python3 a3_piernas.py bici_m|bici_h|codo_m [f]"""
import sys,numpy as np,cv2
from a3_susp import *;from a3_180 import dos;from scipy.interpolate import PchipInterpolator as PI
PF=dict(
 m=dict(src='crunch-sobre-bosu-mujer',i=48,cad=(277,408),R=53,kn=(152,355),r=35,bm=(192,408),bp=(158,426),Lc=58,hu=13.5,an=(118,480),toe=(24,546),
  leg=[(262,358),(247,357),(230,350),(213,340),(200,332),(183,326),(165,321),(150,319),(138,321),(129,328),(122,340),(118,352),(117,366),(116,380),(114,393),(111,410),(108,430),(103,450),(100,465),(98,476),(94,488),(86,492),(79,500),(72,508),(65,515),(52,523),(45,530),(28,537),(20,545),(22,553),(32,563),(48,566),(75,566),(100,560),(132,554),(143,543),(141,533),(134,522),(133,500),(126,498),(131,481),(141,460),(152,440),(159,424),(164,408),(164.5,390),(163,376),(168,384),(176,393),(190,406),(203,419),(214,429),(222,436),(236,447),(250,457),(262,461.5),(277,462),(300,440),(300,370)],
  cu=[(262,300),(560,190),(560,430),(500,440),(494,400),(448,391),(437,390),(424,389.5),(405,390),(387,391),(372,393),(357,397),(345,401.5),(333,408.5),(325,424),(311,443),(296,456),(277,462),(230,440),(230,380)],
  negro=[(200,340),(285,352),(296,372),(296,462),(200,462)],
  hue=[(468,306),(506,318),(506,336),(490,337),(466,334)],
  pel=[(505,250),(560,250),(545,440),(494,440)],
  mz=[(292,350),(318,341),(338,333),(352,340),(366,358),(378,382),(372,392),(345,398),(334,398),(326,376),(310,362)],
  fijo=[(262,360),(277,408),(277,462),(300,362),(320,430),(300,450),(290,400)],tor=[(338,332),(384,391),(372,360),(345,312),(400,318),(415,390),(372,280),(400,262),(440,390),(470,230),(425,290),(530,265),(553,335),(510,420),(500,350)]),
 h=dict(src='crunch-codo-a-rodilla',i=26,cad=(277,408),R=49,kn=(185,333),r=35,bm=(199,386),bp=(172,394.5),Lc=62,hu=11,an=(104,440),toe=(16,455),
  leg=[(275,352),(261,344),(250,337),(240,329),(228,319.5),(215,311),(203,302.5),(192,298.6),(180,299),(170,304.5),(162,314),(156,324),(149,336),(143,348),(136,361),(128,376),(119,392),(107,407),(98,417),(90,424.5),(82,424),(74,432),(60,438),(50,443),(36,447.5),(22,450),(15,460),(16,470),(26,480),(45,484.5),(60,484),(78,480.5),(110,480),(122,477),(129.5,466),(126,456),(123,442),(130,429),(140,420.5),(150,411),(160,402),(172,394.5),(180,384),(186,371),(188,360),(191,365),(195,376),(200,387),(207,399.5),(206,412),(209,418.5),(222,428),(230,437),(240,447),(252,454),(265,458),(277,459),(300,450),(310,400),(300,368)],
  cu=[(277,352),(290,361),(303,367),(350,362),(400,340),(425,280),(560,290),(560,470),(400,462),(355,450.5),(310,451.5),(292,456),(277,459),(225,430),(225,380)],
  negro=[(200,340),(303,366),(303,460),(200,460)],
  hue=[(474,398),(492,398),(494,412),(470,412)],pel=None,
  mz=[(303,366),(350,362),(383,362),(383,440),(312,444)],
  fijo=[(262,365),(277,408),(277,459),(300,366),(300,455),(290,400)],tor=[(383,362),(375,450),(380,410),(400,348),(403,452),(425,310),(470,297),(400,400),(440,456),(505,322),(540,350),(460,370),(545,428),(520,455),(480,420)]))
OSC=np.array([.72,.72,.72,1.],np.float32)
def dos2(leg,c,r,T):
    mu,pi,k=dos(leg,c,r,T);H,W=leg.shape[:2];Y,X=np.mgrid[:H,:W];M=lambda z:np.array([z[0]*T[0]+T[1],z[1]*T[0]+T[2]]);h,a=M(c['cad']),M(c['an'])
    u=(k-h)/np.linalg.norm(k-h);v=(a-k)/np.linalg.norm(a-k);s=(X-k[0])*(u+v)[0]+(Y-k[1])*(u+v)[1];s/=np.linalg.norm(u+v);d=np.hypot(X-k[0],Y-k[1]);R=r*T[0];F=np.clip((R-d)/(R*.55),0,1);F=F*F*(3-2*F)
    return leg*np.maximum(np.clip(.5-s/1.,0,1),F)[...,None],pi,k
YX=np.mgrid[:752,:560].astype(np.float32)
def corva(p,K,gt,gs,d,dk):
    "con la rodilla casi estirada, el disco no sobresale por detras: recta (con curva leve) entre muslo y pantorrilla"
    a=gira(K['M']([K['c']['bm']]),K['cad'],gt,*d)[0];b=gira(K['M']([K['c']['bp']]),K['kn'],gs,*dk)[0];kn=K['kn']+dk;w=b-a;L=np.linalg.norm(w);w=w/L;n=np.array([-w[1],w[0]]);n=n if (a-kn)@n>0 else -n
    s=(YX[1]-a[0])*n[0]+(YX[0]-a[1])*n[1];t=((YX[1]-a[0])*w[0]+(YX[0]-a[1])*w[1])/L;f=np.clip((L/K['k']-K['c']['Lc'])/14,0,1);sn=np.sin(np.pi*np.clip(t,0,1));cu=-(3+K['c']['hu']*f)*K['k']*sn
    m=np.clip(cu+(1-f)*60-s+.5,0,1);m=np.where((t>0)&(t<1)&(np.hypot(YX[1]-kn[0],YX[0]-kn[1])<62*K['k']),m,1) if f>0 else np.ones_like(s);so=1-.22*f*np.clip(1+(s-cu)/(14*K['k']),0,1)*np.clip(np.sin(np.pi*np.clip(t,0,1)),0,1)
    if f>0: # el pliegue de la corva se alisa al estirar
        z=np.clip((s-cu)/K['k']+24,0,10)/10*np.clip(sn*2.2-.35,0,1)*f;z=cv2.GaussianBlur(z.astype(np.float32),(0,0),3)[...,None];A=np.maximum(p[...,3:],1);p=p.copy();S=8*K['k'];g=cv2.GaussianBlur(p,(0,0),S);g=g[...,:3]/np.maximum(g[...,3:],1)*A;p[...,:3]=np.minimum(p[...,:3]*(1-z)+g*z,p[...,3:])
    q=p*m[...,None];q[...,:3]*=so[...,None];return q
def capas(q,T):
    c=PF[q];f=carga(c['src'],c['i']);H,W=f.shape[:2];e=W/560
    def z(P,b):m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.array(P)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b*e)[...,None]
    d=f[...,:3].astype(int);s=d.max(2)-d.min(2);g=(z(c['hue'],.4)[...,0]>.4)&(((d.min(2)>150)&(s<45)) if q=='h' else (((d[...,0]-d[...,1])<14)&(d.min(2)>45)));f[...,3][cv2.dilate(g.astype(np.uint8),np.ones((3,3)),iterations=2 if q=='h' else 1)*(z(c['hue'],.4)[...,0]>.4)>0]=0
    if q=='h':f[...,3]=(np.clip((f[...,3]/255.-.4)/.5,0,1)*255).astype(np.uint8)
    p=pre(f);leg=limpia(p*z(c['leg'],.5),2);
    # torso: sin pierna; la cadera se rellena de tela negra
    Y,X=np.mgrid[:H,:W]/e;h=np.array(c['cad']);D=np.hypot(X-h[0],Y-h[1]);di=np.clip((c['R']-D)*e+.5,0,1)[...,None];cu=p*z(c['cu'],.5)
    lado=np.clip((X-(c['cad'][0]-2))*e+.5,0,1)[...,None];cu=cu*np.maximum(lado,di);tela=((cu[...,:3].max(2)<70)&(cu[...,3]>240)&(z(c['negro'],1)[...,0]>.5)).astype(np.float32)
    n=np.array([19,19,20.]);k=np.maximum(z(c['negro'],3)*(1-cv2.GaussianBlur(cv2.erode(tela,np.ones((3,3))),(0,0),1.2*e)[...,None]),0)*np.clip((300-X)/8,0,1)[...,None]
    di2=di*(np.clip((c['cad'][0]+20-X)/6,0,1)[...,None]);a=np.maximum(cu[...,3:]/255,di2);cu=np.dstack([cu[...,:3]*(1-k)+n*k*a,a*255]);cu[...,:3]=np.minimum(cu[...,:3],a*255);cu=limpia(cu.astype(np.float32),2) if q=='h' else cu.astype(np.float32)
    if q=='m':
        cl=limpia(cu,2);m=1-z(c['pel'],2);cu=cl*m+cu*(1-m)
    cu,leg=lienzo(cu,*T),lienzo(leg,*T);M=lambda L:[(x*T[0]+T[1],y*T[0]+T[2]) for x,y in L]
    K=dict(cad=np.array(M([c['cad']])[0]),kn=np.array(M([c['kn']])[0]),an=np.array(M([c['an']])[0]),toe=np.array(M([c['toe']])[0]),R=c['R']*T[0],k=T[0],M=M,c=c)
    mu,pi,_=dos2(leg,dict(cad=c['cad'],kc=c['kn'],an=c['an']),c['r'],T)
    # borde interior del disco de arriba: difuminado, el contorno lo da la pieza de abajo
    K['mu0']=mu;YY,XX=np.mgrid[:752,:560];u=K['kn']-K['cad'];u=u/np.linalg.norm(u);sd=(XX-K['cad'][0])*u[0]+(YY-K['cad'][1])*u[1];di=np.clip(K['R']-np.hypot(XX-K['cad'][0],YY-K['cad'][1])+.5,0,1);mu=mu*np.maximum(np.clip(sd+.5,0,1)*np.clip(K['R']+np.maximum(sd,0)*.35-np.hypot(XX-K['cad'][0],YY-K['cad'][1])+.5+np.maximum(sd-24*T[0],0)*9,0,1),di)[...,None]
    return cu,mu,pi,K
def rg(im,ce,an,d=(0,0)):
    R=cv2.getRotationMatrix2D((float(ce[0]),float(ce[1])),-an,1);R[:,2]+=d;return cv2.warpAffine(im,R.astype(np.float32),(560,752),flags=cv2.INTER_CUBIC).clip(0,255)
def tobillo(pi,K,g):
    "gira el tenis sobre el tobillo"
    if abs(g)<.3:return pi
    M=K['M'];F=M([(152,320),(118,350),(164,390),(104,450),(98,470),(134,470),(150,440),(160,420)]);t=M([(24,546),(48,566),(100,560),(143,543),(132,505),(80,500),(45,530)]);c=M([(114,488)])[0];return deforma(pi,F+t,F+list(gira(t,c,g)))
def pierna(mu,pi,K,gt,gs,off):
    """gt giro del muslo, gs giro de la pierna (absolutos, + = reloj)"""
    d=np.array(off,float);dk=gira([K['kn']],K['cad'],gt,*d)[0]-K['kn'];return corva(sobre(rg(mu,K['cad'],gt,d),rg(pi,K['kn'],gs,dk)),K,gt,gs,d,dk),gira([K['toe'],K['an']],K['kn'],gs,*dk)
def musculo(q,cu,K):
    m=pol(752,560,[K['M'](K['c']['mz'])],(6 if q=='m' else 3.5)*K['k'])*(cu[...,3]/255)
    if q=='m':m=m*cv2.GaussianBlur(((cu[...,0]-cu[...,2])>30).astype(np.float32),(0,0),1.)
    return m
def tono(q,cu,m,fb,x):
    if q=='m':
        t=encender(cu/255.,[(m,fb,.74)],x);t[...,:3]=np.minimum(t[...,:3],t[...,3:]);return (t*255).astype(np.float32)
    g=(cu[...,:3]*[.3,.59,.11]).sum(2,keepdims=True);s=np.clip((cu[...,:1]-cu[...,1:2]-22)/40,0,1)*m[...,None];o=cu.copy();y=.45+.55*x;o[...,:3]=cu[...,:3]*(1-s)+(cu[...,:3]*y+(g*.55+8)*(1-y))*s;return o
def torso(cu,K,g,gc,piv,ro=(0,0)):
    """giro rigido g en la cadera y despegue gc de la espalda alta alrededor de piv"""
    if gc:
        F,T_=[K['M'](K['c'][z]) for z in('fijo','tor')];cu=deforma(cu,F+T_,F+list(gira(T_,K['M']([piv])[0],gc)))
    return rg(cu,K['cad'],g,ro)
def bici(q,foto):
    T,piv,G,C,nom,A=dict(m=((.84,80,160),(338,398),6,-7,'bicicleta-abdominal-mujer',dict(d=(56,42),e=(-9,80))),h=((.88,62,170),(335,440),0,-24,'bicicleta-abdominal',dict(d=(42,24),e=(-26,57))))[q]
    cu,mu,pi,K=capas(q,T);m=musculo(q,cu,K);fb=fibras((752,560),20);n=120;o=[];s=np.array([-7,-5])*T[0]
    for i in ([0,15,30,45,60] if foto else range(n)):
        w=2*np.pi*i/n;x=.5+.5*np.sin(np.pi/2*np.cos(w)*1.0)/1.0;y=1-x;tq=[a+(b-a)*x for a,b in zip(A['e'],A['d'])];tl=[a+(b-a)*y for a,b in zip(A['e'],A['d'])]
        # la pierna sube un poco al volver: pedaleo, no tijera
        v=np.sin(w);tq[1]-=9*v;tl[1]+=9*v;tq[0]+=4*v;tl[0]-=4*v
        b=tono(q,cu,m,fb,.62+.33*abs(np.cos(w))**1.5);b=torso(b,K,G+1.2*np.cos(w),C-2.2*np.cos(w),piv)
        n1,_=pierna(mu,pi,K,*tq,(0,0));l1,_=pierna(mu,pi,K,*tl,s);o.append(sobre(n1,sobre(b,l1*OSC)))
    sale(o,n,nom,foto)
def codo(q,foto):
    T=(.84,78,170);cu,mu,pi,K=capas(q,T);m=musculo(q,cu,K);fb=fibras((752,560),20);n=108;o=[]
    cu=cu*(1-pol(752,560,[K['M']([(488,379),(498,377),(505,375.5),(512,373),(520,370.5),(526,368),(529.5,366.5),(534,367),(550,440),(488,445)])],.4)[...,None])
    pt=PI([0,.5,1],[(21,3),(4,-3),(-15,-8)]);pn=PI([0,.4,1],[(32,31,-31),(50,46,-14),(76,46,0)]);pl=PI([0,1],[(32,31,-31),(34,29.5,-29.5)]);s=np.array((-26,-9))*T[0]
    for i in ([0,14,22,30,54] if foto else range(n)):
        x=min(max(ciclo(i,n,(0,0),(.42,1),(.54,1),(.96,0)),0),1);x=x*.985+.0075+.0075*np.sin(6*np.pi*i/n);b=torso(tono(q,cu,m,fb,.4+.55*x),K,*pt(x),(338,398))
        a=pn(x);n1,_=pierna(mu,tobillo(pi,K,a[2]),K,a[0],a[1],(0,0));a=pl(x);l1,_=pierna(mu,tobillo(pi,K,a[2]),K,a[0],a[1],s);o.append(sobre(n1,sobre(b,l1*OSC)))
    sale(o,n,'crunch-codo-a-rodilla-mujer',foto)
def banco():
    """banco declinado sin la persona, en espejo; devuelve (banco, rodillos) en 560x752"""
    f=carga('abdominales-en-banco-declinado',28);H,W=f.shape[:2];e=W/560;d=f[...,:3].astype(int);f[...,3]=(np.clip((f[...,3]/255.-.35)/.5,0,1)*255).astype(np.uint8);p=pre(f)
    def z(P,b):m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.array(P)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b*e)[...,None]
    q=z([(90,330),(228,349),(236,357),(250,361),(266,362),(285,356),(300,349),(318,346.5),(330,347),(341,360),(345,372),(352,383),(364,396),(376,410),(390,425),(399.5,438),(396,446),(400,460),(407,467),(409,480),(414,487),(434,486),(560,486),(560,752),(90,752)],.4)
    b=p*q
    M=np.float32([[1,0,-23*e],[0,1,-40*e]]);po=cv2.warpAffine(p*z([(405,488),(440,488),(475,530),(420,530)],.3),M,(W,H));M2=np.float32([[1,0,-46*e],[0,1,-80*e]]);po2=cv2.warpAffine(p*z([(405,488),(440,488),(475,530),(420,530)],.3),M2,(W,H));po=sobre(po,po2)*z([(385,440),(480,440),(480,500),(385,500)],.4)
    ca=z([(226,350.5),(262,338),(300,325),(340,314),(370,307),(386,306.5),(392,314),(424,394),(411,407),(393,424),(376,441),(366,428),(352,398),(337,368),(326,352),(318,347.5),(290,352),(262,362),(240,360)],.6);Y,X=np.mgrid[:H,:W]/e
    g=np.interp(X,[226,300,360,424],[70,44,26,22])[...,None]*(1+.02*np.random.default_rng(3).normal(size=(H,W,1)));c=np.dstack([g*ca,g*ca,g*1.02*ca,ca*255])
    b=sobre(sobre(b,po),c.astype(np.float32));b[...,0]=np.minimum(b[...,0],b[...,2]+3);b[...,1]=np.minimum(b[...,1],b[...,2]+3)
    r1=[(399,437),(438,404),(446,402.5),(455,407),(462,416),(462,428),(456,437),(430,464),(418,469.5),(408,467),(400,460),(396.5,449)];r2=[(441,400),(452,388),(470,370),(481,365),(492,369),(500,381),(500,391),(484,406),(470,423),(462,430),(462,416),(455,407),(446,402.5)]
    ro=p*np.maximum(z(r1,.4),z(r2,.4))
    return [lienzo(limpia(x.astype(np.float32),1)[:,::-1].copy(),1,0,0) for x in(b,ro)]
def decl(q,foto):
    S=(.86,20,62);T=(.95*S[0],52*S[0]+S[1],-76*S[0]+S[2]);cu,mu,pi,K=capas(q,T);m=musculo(q,cu,K);fb=fibras((752,560),20);B,R=[lienzo(b,*S) for b in banco()];n=108;o=[];pc=PI([0,.5,1],[(40,4),(-14,-7),(-57,-3)])
    n1,_=pierna(mu,pi,K,-19.6,7.5,(0,0));l1,_=pierna(mu,pi,K,-19.6,9,np.array((-38,-22))*S[0]);A=K['cad'];w=np.array((-38,-22.))*S[0];t=np.clip(((YX[1]-A[0])*w[0]+(YX[0]-A[1])*w[1])/(w@w),0,1);h=np.clip((K['R']-3)-np.hypot(YX[1]-A[0]-t*w[0],YX[0]-A[1]-t*w[1])+.5,0,1)[...,None];atras=sobre(sobre(l1*OSC,np.dstack([h*14,h*14,h*15,h*255]).astype(np.float32)),B);fr=sobre(R,n1)
    for i in ([0,12,20,28,50] if foto else range(n)):
        x=min(max(ciclo(i,n,(0,0),(.42,1),(.54,1),(.96,0)),0),1);x=x*.985+.0075+.0075*np.sin(6*np.pi*i/n);g,gc=pc(x)
        b=torso(tono(q,cu,m,fb,.42+.53*np.sin(np.pi*min(x*.72,1))),K,g,gc,(338,398));o.append(sobre(fr,sobre(b,atras)))
    sale(o,n,'abdominales-en-banco-declinado-mujer',foto)
if __name__=='__main__':
    a,q=sys.argv[1].split('_');globals()[a](q,len(sys.argv)>2)
