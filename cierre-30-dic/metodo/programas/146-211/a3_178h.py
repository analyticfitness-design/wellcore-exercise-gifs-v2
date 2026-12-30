"""178 hombre: torso y brazo de elevacion-de-piernas-acostado + piernas de dos piezas (a3_piernas) y pelvis rigida. [f]"""
import sys;from a3_piernas import *;from a3_piso import BH,capa
f=mayor(carga('elevacion-de-piernas-acostado',0),90);H,W=f.shape[:2];e=W/560;Y,X=np.mgrid[:H,:W]/e;f[...,3]=(np.clip((f[...,3]/255.-.35)/.5,0,1)*255).astype(np.uint8);logo(f,(414,448,432,464),75);p=pre(f)
def z(P,b):m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.array(P)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b*e)[...,None]
br,_=capa(p,BH);_,t=capa(p,[(180,524),(302,513),(323,505),(337,504),(355,506),(373,495),(392,490),(400,487),(420,500),(440,520),(420,560),(180,560)],.7);t=t*np.clip((X-286)*e+.5,0,1)[...,None]
re=z([(286,498),(330,496),(378,488),(388,470),(412,474),(440,520),(425,537),(360,530),(286,519)],1.2);re=np.dstack([re*13,re*13,re*14,re*255]);t=t+re*(1-t[...,3:]/255)
# rojo: se apaga todo y se enciende dentro de una forma redondeada
g=(t[...,:3]*[.3,.59,.11]).sum(2,keepdims=True);zo=z([(286,430),(372,430),(372,505),(286,505)],1.5);OFF=np.minimum(g*.30+13,t[...,3:]);RO=z([(309,452),(318,447.5),(345,447),(358,450),(364,460),(363,476),(354,489),(338,494),(322,489),(311,476),(306,463)],4.2);RO=np.clip(RO*1.12,0,1)
S=(.9,52,30);k=S[0];MS=lambda L:[(x*k+S[1],y*k+S[2]) for x,y in L];h0=np.array(MS([(271,480.5)])[0]);kL=.835;TL=(kL,h0[0]-277*kL,h0[1]-408*kL)
cu,mu,pi,K=capas('h',TL);pel=cu*np.clip(pol(752,560,[K['M']([(200,330),(297,330),(299,366),(304,400),(306,452),(306,480),(200,480)])],1.2),0,1)[...,None]
def cara(y):c=OFF+(t[...,:3]-OFF)*RO*y;q=t.copy();q[...,:3]=np.minimum(t[...,:3]*(1-zo)+c*zo,t[...,3:]);return lienzo(q.astype(np.float32),*S)
C0,C1=cara(.5),cara(1.);br=lienzo(limpia(br),*S);piv=np.array(MS([(338,514)])[0]);foto=len(sys.argv)>1;n=108;o=[]
cint=MS([(290,442),(290,478),(290,512)]);med=MS([(312,447),(312,500)]);fijo=MS([(345,446),(345,505),(372,441),(385,439),(400,490),(430,455),(470,500),(470,440),(540,440),(540,500),(440,540),(365,475)])
for i in ([0,14,22,30,45,54] if foto else range(n)):
    d=min(max(ciclo(i,n,(0,0),(.42,1),(.55,1),(.96,0)),0),1);d=d*.985+.0075+.0075*np.sin(6*np.pi*i/n);a=1+22*max(d-.12,0)/.88;dh=gira([h0],piv,a)[0]-h0
    b=C0*(1-d)+C1*d;b=deforma(b,cint+med+fijo,gira(cint,piv,a)+gira(med,piv,a*.45)+fijo)
    P=rg(pel,h0,a,dh);gt,gs=8+82*d,14+44*d;N,_=pierna(mu,pi,K,gt,gs,dh);L,_=pierna(mu,pi,K,gt-3,gs-3,dh+np.array((-5,-4)))
    o.append(sobre(br,sobre(N,sobre(P,sobre(b,L*OSC)))))
sale(o,n,'elevacion-cadera-acostado-flexionado',foto)
