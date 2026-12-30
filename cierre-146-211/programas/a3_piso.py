"""En el piso, de una sola pose: hollow (179) y rodillas al pecho con cadera arriba (178). python3 a3_piso.py hollow_h|hollow_m|rodi_m|rodi_h [foto]"""
import sys,numpy as np,cv2
from reparar import *;from pose import *;import orilla
def carga(s,i):
    F,_=leer(f'g/{s}.webp');return verde(F[i][None])[0]
def logo(f,b,mn=62):
    e=f.shape[1]/560;x0,y0,x1,y1=[int(v*e) for v in b];r=f[y0:y1,x0:x1];c=r[...,:3].astype(int);m=cv2.dilate(((c.max(-1)>mn)&(c.max(-1)-c.min(-1)<40)).astype(np.uint8),np.ones((5,5)));r[...,:3]=cv2.inpaint(r[...,:3].copy(),m,4,cv2.INPAINT_TELEA)
def mayor(f,u=60):
    n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>u).astype(np.uint8));k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0;return f
def sale(o,n,nombre,foto=False):
    o=np.stack([orilla.orilla(des(x)) for x in o]);guardar(o,80 if foto else [42,42,41]*(n//3),('va3/f_' if foto else 'rC/')+nombre+'.webp',90)
def lienzo(p,k,x,y,H=752,W=560):
    """560 de ancho: escala k alrededor del origen y corrimiento"""
    s=k*560/p.shape[1];q=cv2.GaussianBlur(p,(0,0),max(.01,.35*(1/s-1)+.05)) if s<1 else p
    return cv2.warpAffine(q.astype(np.float32),np.float32([[s,0,x],[0,s,y]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
HO=dict(
 h=dict(src='jackknife-abdominales',i=0,pier=[(32,316),(36,396),(64,368),(60,384),(152,354),(160,402),(100,360),(100,398)],mus=[(208,350),(212,408)],cad=(250,398),fijo=[(278,364),(278,408),(248,414),(310,412),(320,362)],
   tor=[(360,356),(368,414)],arr=[(392,352),(428,322),(446,350),(400,376),(384,392),(480,380),(552,344),(472,352),(520,370)],piv=(322,410),extra=None,pos=(.93,20,40),nom='hollow-abdomen-sostenido-en-el-piso',g=(15,-9,-21)),
 m=dict(src='jackknife-abdominales-mujer',i=0,pier=[(34,456),(50,528),(68,490),(80,514),(152,482),(144,522),(110,486),(110,520)],mus=[(234,472),(232,523)],cad=(262,505),fijo=[(288,474),(290,523),(250,527),(320,522),(312,476)],
   tor=[(336,478),(344,526),(360,467)],arr=[(372,502),(396,478),(424,456),(444,480),(452,500),(552,450),(508,462),(496,454),(450,494)],piv=(320,522),extra=([(512,523),(480,518)],[(507,527),(482,519)]),pos=(.93,20,-70),nom='hollow-abdomen-sostenido-en-el-piso-mujer',g=(15,-9,-21)))
def hollow(q,foto=False):
    c=HO[q];f=carga(c['src'],c['i'])
    if q=='m':
        logo(f,(244,472,270,500),42)
    f=mayor(f);p=pre(f);n=108;o=[];P=c['pier']+c['mus']+c['fijo']+c['tor']+c['arr']+(c['extra'][0] if c['extra'] else [])
    a,b,g=c['g'];L=[0,54] if foto else range(n)
    for i in L:
        d=ciclo(i,n,(0,0),(.25,1),(.74,1),(.97,0));v=np.sin(2*np.pi*i/n*4)*.035+.01*np.sin(2*np.pi*i/n*11);d=d*(1+v)-.12*(1-d)
        T=c['tor'];Q=gira(c['pier'],c['cad'],a*d)+gira(c['mus'],c['cad'],a*.8*d)+c['fijo']+gira(T,c['piv'],b*d);cu=c['tor'][0];nw=gira([cu],c['piv'],b*d)[0]-np.array(cu)
        Q+=gira(c['arr'],np.array(c['tor'][-1]) if 0 else (c['piv'][0]+45,c['piv'][1]-15),g*d,*(gira([(c['piv'][0]+45,c['piv'][1]-15)],c['piv'],b*d)[0]-np.array((c['piv'][0]+45,c['piv'][1]-15))))
        if c['extra']:Q+=[tuple(np.array(x)*(1-max(d,0))+np.array(y)*max(d,0)) for x,y in zip(*c['extra'])]
        # cadera: la zona lumbar baja al piso
        o.append(lienzo(deforma(p,P,Q),*c['pos']))
    sale(o,n,c['nom'],foto)
BR=[(122,592),(135,583),(165,566),(213,564),(214,558),(233,558),(234,562),(262,555),(285,548),(322,542),(345,521),(375,502),(378,480),(395,470),(410,467),(440,478),(447,490),(445,505),(430,530),(410,548),(380,560),(345,574),(320,586),(280,593),(210,599),(140,604)]
def capa(p,P,b=.7):
    m=pol(*p.shape[:2],[P],b) if 0 else None;e=p.shape[1]/560;z=np.zeros(p.shape[:2],np.uint8);cv2.fillPoly(z,[(np.array(P)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);z=cv2.GaussianBlur(z.astype(np.float32),(0,0),b)[...,None];return p*z,p*(1-z)
def rodi_m(foto):
    f=carga('elevacion-de-piernas-acostado-mujer',26);e=f.shape[1]/560;Y,X=np.mgrid[:f.shape[0],:f.shape[1]]/e
    logo(f,(268,494,284,512),42);logo(f,(370,456,388,470),42)
    s=f[...,:3].astype(int);z=(s.min(-1)>135)&(s.max(-1)-s.min(-1)<40)&(((X>200)&(X<300)&(Y>535)&(Y<560))|((X>395)&(X<420)&(Y>440)&(Y<460)));f[...,3][cv2.dilate(z.astype(np.uint8),np.ones((5,5)))>0]=0
    z=(s.min(-1)>118)&(s.max(-1)-s.min(-1)<30)&(X>455)&(Y>465);f[...,3][cv2.dilate(z.astype(np.uint8),np.ones((3,3)))>0]=0
    f=mayor(f,90);p=pre(f)
    br,_=capa(p,BR);cu=p.copy();_,q=capa(p,[(118,594),(135,580),(165,563),(213,560),(214,555),(233,555),(262,552),(285,549),(322,545),(330,548),(345,574),(320,590),(280,600),(120,610)],.8);cu=q
    # mano lejana: capa quieta, con el antebrazo prolongado detrás de la cadera
    lj,cu=capa(cu,[(130,550),(170,524),(196,527),(213,526),(222,536),(236,546),(236,556),(130,560)],.7);lj=lj*(cv2.GaussianBlur(cv2.erode((lj[...,0]-lj[...,2]>.10*lj[...,3]).astype(np.uint8),np.ones((3,3))).astype(np.float32),(0,0),.8))[...,None];c=lj.copy();W=f.shape[1]
    x0=int(205*e)
    # antebrazo lejano: cilindro liso con su propia sombra, desde la muñeca hasta detrás de la cadera
    yy=np.mgrid[:f.shape[0],:W][0]/e;xx=np.mgrid[:f.shape[0],:W][1]/e;t_=np.clip((xx-203)/110,0,1);ce=539+7*t_;ra=9.5+3.5*t_;v=(yy-ce)/ra;al=np.clip((1-np.abs(v))*ra*e*.8,0,1)*np.clip((xx-201)/7,0,1)*(xx<330)
    so=np.interp(v,[-1,-.5,0,.5,1],[.86,1.,.93,.78,.55])*np.clip(1.02-.25*t_,0,1);ba=np.array([164,104,72.]);ext=np.dstack([ba[None,None]*so[...,None]*al[...,None],al*255]).astype(np.float32);lj=ext+c*(1-ext[...,3:]/255)*0+c*(1-ext[...,3:]/255)
    LEG=dict(pie=[(35,214),(56,323),(81,311),(95,275),(60,270)],esp=[(130,330),(125,290)],rod=[(216,323),(182,365),(240,345)],mus=[(270,395),(191,428)],hem=[(279,445),(203,478)],glu=[(241,549),(208,512),(275,500)])
    fijo=[(300,466),(302,505),(300,540),(342,445),(340,500),(417,487),(451,403),(400,430),(392,554),(489,545),(500,420),(350,560),(440,520),(415,398),(425,425),(452,368),(478,395),(380,448),(375,495),(520,540)]
    mus=[(303,470),(326,466),(332,490),(338,515),(330,530),(306,535),(302,500)]
    mueve(cu,lj,br,LEG,fijo,(300,522),(250,495),(205,345),mus,(-3,20),(-24,42),(-40,22),(.84,74,70),'elevacion-cadera-acostado-flexionado-mujer',foto)
def mueve(cu,lj,br,LEG,fijo,piv,cad,kn,mus,ga,gt,gk,T,nom,foto):
    k_,tx,ty=T;M=lambda L:[(x*k_+tx,y*k_+ty) for x,y in L];cu,br=[lienzo(z,*T) for z in(cu,br)];lj=lienzo(lj,*T) if lj is not None else np.zeros_like(cu)
    LEG={a:M(b) for a,b in LEG.items()};fijo=M(fijo);piv,cad,kn=[np.array(M([z])[0]) for z in(piv,cad,kn)];n=108;o=[];P=LEG['glu']+LEG['hem']+LEG['mus']+LEG['rod']+LEG['esp']+LEG['pie']+fijo
    m=pol(752,560,[M(mus)],5)*cv2.GaussianBlur((cu[...,0]-cu[...,2]>28).astype(np.float32),(0,0),1.);fb=fibras((752,560),80)
    for i in ([0,14,54] if foto else range(n)):
        d=ciclo(i,n,(0,0),(.40,1),(.55,1),(.95,0))+.012*np.sin(6*np.pi*i/n);a,t,k=[g[0]+(g[1]-g[0])*d for g in(ga,gt,gk)]
        R=lambda L,c,g,v=(0,0):gira(L,c,g,*v);v1=R([cad],piv,a)[0]-cad;v2=R([kn],cad,t,v1)[0]-kn
        Q=R(LEG['glu'],piv,a)+[x*.45+y*.55 for x,y in zip(R(LEG['hem'],cad,t,v1),R(LEG['hem'],cad,a,v1))]+R(LEG['mus'],cad,t,v1)+R(LEG['rod'],kn,(t+k)/2,v2)+R(LEG['esp'],kn,k,v2)+R(LEG['pie'],kn,k,v2)+fijo
        w=encender(cu/255.,[(m,fb,.9)],.4+.55*max(d,0));w[...,:3]=np.minimum(w[...,:3],w[...,3:]);g=deforma((w*255).astype(np.float32),P,Q);r=g+lj*(1-g[...,3:]/255);o.append(br+r*(1-br[...,3:]/255))
    sale(o,n,nom,foto)
BH=[(187,540),(194,532),(201,527),(222,518.5),(248,521),(269,519),(302,515),(323,507),(337,506),(355,508),(373,497),(392,492),(400,489),(392,478),(406,468),(427,472),(448,486),(457,505),(451,523),(429,539),(406,547),(335,548),(302,548),(271,539),(252,539),(243,544),(200,546)]
def rodi_h(foto):
    f=mayor(carga('elevacion-de-piernas-acostado',0),90);p=pre(f);H,W=f.shape[:2];e=W/560;Y,X=np.mgrid[:H,:W]/e;br,_=capa(p,BH)
    t=p*np.clip((X-(np.where(Y<462,301,298)+np.maximum(Y-445,0)*.03))*e/3+.5,0,1)[...,None];_,t=capa(t,[(180,524),(302,513),(323,505),(337,504),(355,506),(373,495),(392,490),(400,487),(420,500),(440,520),(420,560),(180,560)],.7)
    re=np.zeros((H,W),np.uint8);cv2.fillPoly(re,[(np.array([(299,498),(330,496),(378,488),(388,470),(412,474),(440,520),(425,537),(360,530),(300,519)])*e).astype(np.int32)],1);re=cv2.GaussianBlur(re.astype(np.float32),(0,0),1.2)[...,None];re=np.dstack([re*13,re*13,re*14,re*255]);t=t+re*(1-t[...,3:]/255)
    d=mayor(carga('dead-bug',0));e2=d.shape[1]/560;y,x=np.mgrid[:d.shape[0],:d.shape[1]]/e2;d=pre(d);xb=np.interp(y,[350,395,405,425,440,453,462],[330,287,290,296,298,297,292]);d=d*np.clip((xb-x)*e2/2,0,1)[...,None]
    fz=np.zeros(d.shape[:2],np.uint8);cv2.fillPoly(fz,[(np.array([(205,356),(224,325),(236,320.5),(235,326),(230,341),(224.5,353),(222,362),(219,383),(214,412),(209.5,430),(198,430)])*e2).astype(np.int32)],1);d=d*(1-cv2.GaussianBlur(fz.astype(np.float32),(0,0),1.))[...,None]
    K=1.12;A=np.float32([[K*e/e2,0,(301-293*K)*e],[0,K*e/e2,(479-425*K)*e]]);d=cv2.warpAffine(d,A,(W,H),flags=cv2.INTER_CUBIC).clip(0,255);d[...,:3]=np.minimum(d[...,:3],d[...,3:]);q=lambda L:[((a-293)*K+301,(b-425)*K+479) for a,b in L]
    cu=t+d*(1-t[...,3:]/255)
    LEG=dict(pie=q([(91,262),(141,329),(158,304),(150,279)]),esp=q([(195,280),(195,312)]),rod=q([(259,275),(288,284),(225,317)]),mus=q([(289,330),(222,335)]),hem=q([(286,358),(216,356)]),glu=q([(209,405),(220,445),(262,461),(286,392)]))
    fijo=[(304,446),(312,480),(306,515),(340,445),(340,500),(385,440),(400,520),(450,470),(530,440),(500,500),(440,540),(350,525),(395,478),(412,500),(430,468),(365,460),(365,500)]
    mus=[(304,449),(362,447),(364,470),(355,495),(330,500),(312,480)]
    mueve(cu,None,br,LEG,fijo,q([(292,446)])[0],q([(250,425)])[0],q([(258,300)])[0],mus,(-2,20),(-38,40),(-42,14),(.9,52,30),'elevacion-cadera-acostado-flexionado',foto)
if __name__=='__main__':
    a,q=sys.argv[1].split('_');(hollow(q,len(sys.argv)>2) if a=='hollow' else globals()[sys.argv[1]](len(sys.argv)>2))
