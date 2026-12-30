"""147 y 150, hombre (corrección): curl de muñeca de verdad: antebrazos quietos sobre los muslos, solo giran las manos con la barra; banco completo y quieto. python3 a1_mun.py 147|150 [ver '[q]' caja k cols]"""
import sys
from a1_base import *
from a1_cruz import elip,SU
DX,DY,DR,DS=276.,404.,39.,59.
CF={
147:dict(src='curl-de-muneca-inverso-con-barra',sal='curl-de-muneca-inverso-con-barra',i=1,alto=16,co=352,dc=(246,399,35,57,0),ma=[(168,408),(238,400)],rm=9.8,ba=[(262,394),(490,365)],rb=7,dl=(501,364,40.5,53.5,0),ml=[(500,364),(556,356.5)],rl=8.5,
  bra=[dict(p=(316,362),u=(.57,.82),lim=[(258,300),(265,302),(285,318),(301,338),(310,350),(322,357),(333,366),(339,381),(339,394),(331,401),(318,407),(309,399),(303,386),(299,367),(288,350),(272,336),(250,330),(240,318),(244,300)]),dict(p=(430,350),u=(.64,.77),lim=[(396,286),(402,290),(412,306),(425,330),(439,344),(452,354),(458,369),(456,386),(440,391),(423,386),(420,372),(411,360),(399,348),(379,333),(365,314),(360,292),(376,284)])],
  luz=[[(258,300),(268,302),(288,318),(300,335),(308,352),(300,350),(284,335),(266,318)],[(372,300),(392,296),(408,312),(420,334),(424,346),(412,342),(392,326),(376,314)]],logo=(361,240),yb=([225,232,296,304,350,358,390,398],[318,338,338,318,318,331,331,318])),
150:dict(src='curl-muñeca-con-barra',sal='curl-muñeca-con-barra',i=18,alto=0,co=375,dc=(DX,DY,DR,DS,0),ma=[(198,411),(268,405)],rm=11.5,ba=[(300,396),(500,372)],rb=9,dl=(503,371,35.5,53.5,0),ml=[(500,372),(557,366)],rl=13,
  bra=[dict(p=(326,382),u=(.6,.8),lim=[(299,296),(307,318),(319,338),(327,363),(333,375),(346,376),(354,383),(363,384),(370,398),(369,413),(359,421),(345,425),(332,419),(325,409),(322,396),(314,386),(303,370),(287,352),(270,338),(260,318),(258,298)]),dict(p=(440,356),u=(.75,.66),lim=[(424,296),(434,320),(438,346),(448,359),(462,359.5),(471,364),(469,373),(475,384),(474,397),(466,404),(452,408),(441,402),(438,388),(428,377),(411,366),(394,353),(385,338),(382,315),(380,298)])],
  luz=[[(284,308),(298,312),(312,335),(322,360),(326,376),(316,372),(300,345),(286,322)],[(396,330),(410,326),(428,340),(440,354),(436,364),(418,360),(402,346)]],logo=(0,0),yb=([244,250,300,310,376,381,393,401],[330,343,343,330,330,339,344,330]))}
def recto(H,W,L,b=.6):
    m=np.zeros((H*2,W*2),np.uint8)
    for q in L:cv2.fillPoly(m,[np.round(np.array(q,float)*32).astype(np.int32)],255,cv2.LINE_AA,4)
    m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255;return cv2.GaussianBlur(m,(0,0),b)
def banco(c):
    """banco completo en coordenadas de 147"""
    F=carga(CF[147]['src']).astype(np.float32);H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32);w=(F[...,3]>128).astype(np.float32);w*=(F[...,:3].max(-1)<90);n=w.sum(0);C=(F[...,:3]*w[...,None]).sum(0)/np.maximum(n,1)[...,None]
    Z=np.zeros((H,W,4),np.float32)
    def pon(m,col):
        nonlocal Z
        Z=Z*(1-m[...,None])+np.dstack([col*m[...,None],m*255])
    # pata de atrás: poste (textura del de adelante) y travesaño
    f=F[12];tx=np.zeros((H,W,3),np.float32);g=f[440:530,283:297,:3];tx[404:494,65:79]=g;tx[494:500,65:79]=g[:6]
    pon(tubo(H,W,[(72,410),(72,488)],0,0)*0+((X>=65)&(X<79)&(Y>=404)&(Y<497)).astype(np.float32),tx)
    tv=recto(H,W,[[(3,492),(8,490),(60,486),(118,480),(124,484),(122,489),(70,502),(26,512),(6,512),(3,508)]],.8);ok=n>0;c2=C.copy();c2=cv2.inpaint(c2.clip(0,255).astype(np.uint8),(~ok).astype(np.uint8),5,cv2.INPAINT_TELEA).astype(np.float32);pon(tv,c2)
    # poste de adelante
    pf=((X>=282)&(X<299.5)&(Y>410)&(Y<560)).astype(np.float32);t2=np.zeros((H,W,3),np.float32);q=f[435:545,282:300,:3];t2[410:520,282:300]=q;t2[520:560,282:300]=f[520:560,282:300,:3];pon(pf,t2);bf=recto(H,W,[[(262,556),(300,554),(307,558),(306,563),(284,566),(262,566)]],.6);pon(bf,np.full((H,W,3),30.,np.float32))
    # asiento
    s=recto(H,W,[[(9,370),(13,364),(28,362),(80,361),(150,370),(230,384),(300,388),(359,394),(360,414),(300,422),(225,432),(150,421),(70,407),(50,400),(12,391),(9,386)]],.8);k=(n>0)&(X<158);k&=~((Y<372)&(X>150));c3=cv2.inpaint(np.where(k[...,None],C,0).clip(0,255).astype(np.uint8),((~k)&(X<235)&(Y>350)&(Y<440)).astype(np.uint8),6,cv2.INPAINT_TELEA).astype(np.float32)
    # tapa lisa: de x=60 en adelante la cara de arriba y la de costado siguen la misma franja
    c3=cv2.medianBlur(c3.clip(0,255).astype(np.uint8),5).astype(np.float32).mean(-1,keepdims=True)*np.array([.98,1,1.03]);v=np.clip((X-120)/70,0,1)[...,None];c3=np.minimum(c3,62)*(1-v)+np.array([21.,21.,23.])*v;pon(s,c3.astype(np.float32));d=F[14];r=(X>298)&(X<361)&(Y>384)&(Y<424)&(d[...,3]>128)&(d[...,:3].max(-1)<70);r=r&(s>.9);Z=np.where(r[...,None],np.dstack([d[...,:3],np.full((H,W),255,np.float32)]),Z)
    if c==150:
        M=np.float32([[1.071,0,5-10*1.071],[0,1.071,419-404*1.071]]);Z=np.clip(cv2.warpAffine(Z,M,(W,H),flags=cv2.INTER_CUBIC),0,255);Z[...,:3]=np.minimum(Z[...,:3],Z[...,3:])
    return Z
def capas(c):
    K=CF[c];F=carga(K['src']);H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32);f=F[K['i']].copy();h=F[K['alto']]
    if c==150:      # el disco lejano salió cortado arriba en este cuadro: se toma entero del vecino
        a=F[17].astype(np.float32);g=lambda q:(q[...,:3].astype(np.float32).mean(-1)*(q[...,3]/255.)+200*(1-q[...,3]/255.)).astype(np.float32);m=np.zeros((H,W),np.uint8);m[335:425,478:558]=255;_,M=cv2.findTransformECC(g(f.astype(np.float32)),g(a),np.eye(2,3,dtype=np.float32),cv2.MOTION_TRANSLATION,(3,200,1e-6),m,3);print('disco',M[:,2].round(2));q=cv2.warpAffine(pre(F[17]),M,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP).clip(0,255);v=((Y<432)&(X>476))[...,None];f=des(np.where(v,q,pre(f))).copy()
    s=f[...,:3].astype(int);x,y=K['logo'];lg=(s.min(-1)>70)&(s.max(-1)-s.min(-1)<45)&(np.abs(X-x)<14)&(np.abs(Y-y)<14);z=cv2.GaussianBlur(cv2.dilate(lg.astype(np.uint8),np.ones((5,5))).astype(np.float32),(0,0),.7)[...,None];f[...,:3]=f[...,:3]*(1-z)+np.array([22,22,24])*z
    if c==150:      # el rojo del bíceps vuelve a piel
        g=f[...,:3].astype(np.float32);r=np.clip((g[...,0]-g[...,1]-np.maximum(52,.34*g[...,0]))/26,0,1)*(X>366)*(Y>225)*(Y<350);r=cv2.GaussianBlur(cv2.dilate(r.astype(np.float32),np.ones((5,5))),(0,0),2.5)*np.clip((X-368)/4,0,1);lu=g[...,0]*.62+g[...,1]*.38;sk=np.dstack([lu*1.12,lu*.735,lu*.54]);t=((g[...,0]-g[...,2])>24)[...,None]*r[...,None];f[...,:3]=np.clip(g*(1-t)+sk*t,0,255)
    if c==147:
        g=f[...,:3].astype(np.float32);r=np.clip((g[...,0]-g[...,1]-np.maximum(56,.36*g[...,0]))/24,0,1)*pol(H,W,[[(250,292),(272,296),(312,350),(306,364),(286,348),(256,316)],[(362,292),(396,286),(414,304),(432,340),(424,356),(396,342),(370,320)]],1.5);r=cv2.GaussianBlur(cv2.dilate(r.astype(np.float32),np.ones((3,3))),(0,0),1.2);lu=g[...,0]*.62+g[...,1]*.38;sk=np.dstack([lu*1.14,lu*.8,lu*.62]);t=((g[...,0]-g[...,2])>24)[...,None]*r[...,None]*.8;f[...,:3]=np.clip(g*(1-t)+sk*t,0,255)
    piel=((f[...,0].astype(int)-f[...,2])>24)&(f[...,3]>120)
    p=pre(f);ph=pre(h)
    if c==150:
        e=(ph[...,:3].max(-1)>48)&((ph[...,:3].max(-1)-ph[...,:3].min(-1))<26)&(X>296)&(X<388)&(Y>400)&(Y<432);ph[cv2.dilate(e.astype(np.uint8),np.ones((3,3)))>0]=0
    dc=np.maximum(elip(H,W,K['dc']),tubo(H,W,K['ma'],K['rm']));osc=((s.max(-1)-s.min(-1)<34)).astype(np.float32);cer=np.maximum(elip(H,W,K['dc']),tubo(H,W,K['ma'],K['rm']-.7));cer*=(f[...,3]>100)
    fo=np.maximum(np.maximum(elip(H,W,K['dl']),tubo(H,W,K['ml'],K['rl'])),tubo(H,W,K['ba'],K['rb']-.6))*(f[...,3]>100)
    # manos y antebrazos
    A=np.zeros((H,W),np.float32);w=np.zeros((H,W),np.float32)
    for b in K['bra']:
        L=pol(H,W,[b['lim']],.8);u=np.array(b['u']);t=(X-b['p'][0])*u[0]+(Y-b['p'][1])*u[1];A=np.maximum(A,L*(1-cer));w=np.where((X<K['co']) if b is K['bra'][0] else (X>=K['co']),SU(np.clip(t/36+.62,0,1)),w)
    mu=pol(H,W,K['luz'],2.5)*cv2.GaussianBlur(piel.astype(np.float32),(0,0),.8)*(1-cer)
    pk=cv2.morphologyEx(piel.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5))).astype(np.float32)
    enba=np.clip(tubo(H,W,K['ba'],K['rb']+1)*1.,0,1)
    A*=cv2.GaussianBlur(pk,(0,0),.6)
    # el fondo: lo que barra, discos y manos tapaban sale del cuadro con la barra arriba
    hu=np.maximum(np.maximum(dc,fo),0);e4=lambda e:(e[0],e[1],e[2]+3,e[3]+3,e[4]);hm=np.maximum(np.maximum(np.maximum(dc,np.maximum(elip(H,W,e4(K['dc'])),tubo(H,W,K['ma'],K['rm']+4))),np.maximum(elip(H,W,e4(K['dl'])),tubo(H,W,K['ml'],K['rl']+1))),tubo(H,W,K['ba'],K['rb']+1.5));hm=np.maximum(hm,np.clip((Y-np.interp(X,*K['yb']))/6,0,1));hm=np.clip(cv2.GaussianBlur(cv2.dilate((hm>.1).astype(np.uint8),np.ones((5,5))).astype(np.float32),(0,0),.8),0,1)
    B=p*(1-hm[...,None])+ph*hm[...,None]
    return dict(p=p,B=B,A=A,w=w,cer=cer,fo=fo,mu=mu,ph=ph,K=K)
def pinta(L,q,bn,am=23.):
    """q 0 abajo .. 1 arriba"""
    p,A,w=L['p'],L['A'],L['w'];H,W=A.shape;Y,X=np.mgrid[:H,:W].astype(np.float32);d=np.array([-2.5*q,-am*SU(q)*.5-am*q*.5],np.float32)
    mv=lambda z:(lambda r:np.dstack([np.minimum(r[...,:3],r[...,3:]),r[...,3]]))(np.clip(cv2.warpAffine(z,np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,H),flags=cv2.INTER_CUBIC),0,255))
    t=(encender(p/255.,[(L['mu'],fibras((H,W),60),.85)],.12+.8*q)*255).astype(np.float32);a=t*A[...,None]
    ww=cv2.GaussianBlur(w.astype(np.float32),(0,0),1.);d=[float(x) for x in d];u,v=X.copy(),Y.copy()
    for _ in range(40):
        k=cv2.remap(ww,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR);u=u*.5+(X-d[0]*k)*.5;v=v*.5+(Y-d[1]*k)*.5
    a=np.clip(cv2.remap(a.astype(np.float32),u.astype(np.float32),v.astype(np.float32),cv2.INTER_CUBIC),0,255);a[...,:3]=np.minimum(a[...,:3],a[...,3:])
    B=(encender(L['B']/255.,[(L['mu'],fibras((H,W),60),.85)],.12+.8*q)*255).astype(np.float32);o=sobre(B,bn);o=sobre(mv(p*L['fo'][...,None]),o);o=sobre(a,o);return sobre(mv(p*L['cer'][...,None]),o)
if __name__=='__main__':
    c=int(sys.argv[1]);L=capas(c);bn=banco(c)
    if len(sys.argv)>2:
        J=eval(sys.argv[3]);R=[des(L['B']),des(bn)]+[des(pinta(L,q,bn)) for q in J];ver(R,'va1/c.jpg',int(sys.argv[6]),float(sys.argv[5]),0,caja=eval(sys.argv[4]))
    else:
        am=23. if c==147 else 20.;PS=pasos(108,44,8);G=[];V={}
        for i in range(108):
            q=round(PS[i],4)
            if q not in V:V[q]=pinta(L,q,bn,am)
            G.append(orilla.orilla(des(cv2.warpAffine(V[q],np.float32([[.93,0,20],[0,.93,38+.12*np.sin(i*.8)]]),(560,752),flags=cv2.INTER_AREA))))
        guardar(np.stack(G),[42,42,41]*36,f"rA/{L['K']['sal']}.webp",90)
