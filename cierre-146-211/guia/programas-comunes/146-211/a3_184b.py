"""184 v2: rojo solo en la pierna de apoyo y su gluteo (sube al bajar); muslo levantado con piel limpia. python3 a3_184b.py m|h [f]"""
import sys,a3_184 as Z;from a3_184 import *
T3=dict(m=dict(k=[0,3,7,11,15,21],p=[[(224,408),(275,351),(300,380)],[(226,409),(276,352),(301,380)],[(232,414),(283,358),(306,386)],[(236,422),(290,367),(314,396)],[(241,436),(301,378),(323,407)],[(249,449),(314,397),(333,429)]]),
 h=dict(k=[0,3,6,9,12,16],p=[[(231,433),(281,373),(292,415)],[(235,442),(287,384),(292,424)],[(239,452),(290,392),(297,434)],[(242,458),(293,402),(298,443)],[(244,463),(294,410),(299,450)],[(245,468),(296,415),(300,455)]]))
PIEL=dict(m=[(214,410),(221,392),(232,378),(250,362),(274,347),(287,361),(300,379),(290,399),(266,417),(240,434),(216,449),(208,442)],h=[(222,434),(228,410),(247,387),(268,374),(289.5,418),(300,440),(286,434),(272,428),(250,436),(232,444)])
TELA=dict(m=[(275,349),(300,340),(318,362),(322,396),(312,398),(300,380),(288,363)],h=[(267,374),(284,366),(322,380),(332,415),(320,438),(301,440),(290.5,418)])
GL=dict(m=([(354,336),(372,342),(377,360),(369,384),(350,398),(338,394),(347,374),(352,352)],[(388,366),(405,373),(416,398),(413,424),(396,445),(376,452),(382,430),(390,400)]),h=([(356,352),(372,352),(381,375),(377,398),(362,416),(347,418),(357,396),(362,374)],[(374,402),(389,402),(397,422),(394,444),(379,464),(361,466),(371,446),(378,424)]))
QU=dict(m=([(288,446),(305,426),(332,430),(334,454),(321,475),(299,482)],[(262,489),(288,477),(340,467),(352,473),(322,488),(284,498)]),h=([(258,462),(286,450),(318,464),(300,478),(282,487),(260,480)],[(243,496),(262,489),(299,488),(300,495),(268,499),(250,504)]))
def zz(H,W,P,b):m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.array(P)*W/560*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b*W/560) if b else m.astype(np.float32)
def limpio(q,G):
    o=[];S=[];c=T3[q];P=np.array(c['p'],float);H,W=G.shape[1:3]
    for i,g in enumerate(G):
        t=np.array([[np.interp(i,c['k'],P[:,a,b]) for b in(0,1)] for a in range(3)]);A=cv2.getAffineTransform(P[0].astype(np.float32),t.astype(np.float32));af=lambda L:(np.c_[np.array(L,float),np.ones(len(L))]@A.T)
        S.append((t[1,1]-P[0,1,1])/(P[-1,1,1]-P[0,1,1]));f=g[...,:3].astype(np.float32);al=g[...,3].astype(np.float32)/255;L=f@np.float32([.3,.59,.11])
        # tela: sin rojo ni violeta
        mt=zz(H,W,af(TELA[q]),1.2);gl=np.array(GL[q][0])*(1-S[-1])+np.array(GL[q][1])*S[-1];ce=gl.mean(0);mg=zz(H,W,(gl-ce)*np.array([2.1,1.7])+ce+np.array([-4,0]),4);osc=np.clip((60-f[...,1])/25,0,1) if 0 else 1
        no=1-np.clip((f[...,1]-95)/25,0,1)*np.clip((f[...,2]-70)/20,0,1);Yy=np.mgrid[:H,:W][0]*560/W;no=np.where((q=='m')&(Yy>gl[:,1].min()-19)&(Yy<gl[:,1].max()+1),1,no);mm=np.maximum(mt,mg*no*(al>.5))[...,None]
        gr=np.clip((22 if q=='m' else 15)+(.03 if q=='m' else .10)*(np.minimum(f[...,2],f[...,1])-20),12,34);f=f*(1-mm)+np.dstack([gr,gr,gr+1])*mm
        # tendones grises -> piel
        if q=='h':
            Y,X=np.mgrid[:H,:W]*560/W;s=f.max(2)-f.min(2);w=np.clip((.40*f[...,0]-s)/(.12*f[...,0]+1),0,1)*np.clip((L-92)/22,0,1)*((X>150)&(X<262)&(Y>400)&(Y<505)&(al>.6));w=cv2.GaussianBlur(cv2.dilate(w.astype(np.float32),np.ones((3,3))),(0,0),1.1)[...,None];R=np.clip(f[...,0]*.9,0,205);f=f*(1-w)+np.dstack([R,R*.68,R*.49])*w
        # piel del muslo levantado, con el color de la piel vecina y el relieve muy suave
        zo=zz(H,W,af(PIEL[q]),0);zo=cv2.dilate(zo,np.ones((3,3)));ok=((zo<.5)&(al>.98)&(f[...,0]-f[...,2]>45)&(f[...,1]>.55*f[...,0])&(f[...,0]>105));ok=cv2.erode(ok.astype(np.uint8),np.ones((3,3))).astype(np.float32)
        ok*=zz(H,W,af([(150,470),(190,405),(255,340),(330,400),(318,412),(280,430),(235,440),(190,500)]),0);gg=lambda x:sum(w*cv2.GaussianBlur(x,(0,0),sg) for w,sg in((1,12),(.15,28),(.02,70)));N=gg(ok);C_=np.dstack([gg(f[...,k]*ok) for k in range(3)])/np.maximum(N,1e-6)[...,None]
        L2=cv2.GaussianBlur(L,(0,0),2.2);re=np.clip(L2/np.maximum(cv2.GaussianBlur(L,(0,0),12),1),.6,1.5)**.22
        rng=np.random.default_rng(5).normal(size=(H,W)).astype(np.float32);re=re+cv2.GaussianBlur(rng,(0,0),.7)*.018
        D=cv2.distanceTransform((al>.5).astype(np.uint8),cv2.DIST_L2,5);re=re*(1-.16*np.exp(-D/4.));mk=cv2.GaussianBlur(zo,(0,0),1.6)
        he=af([PIEL[q][k] for k in((4,5,6) if q=='m' else (3,4,5))]);mk=mk*(1-mt*0);mk=np.where(zz(H,W,af(TELA[q]),0)>.5,0,mk);mk=cv2.GaussianBlur(mk.astype(np.float32),(0,0),.5)[...,None]
        f=f*(1-mk)+np.clip(C_*re[...,None],0,255)*mk;a2=al
        if q=='h' and i>=7:
            k=[7,9,12,16];pts=[[(307,468),(301,465),(300.5,469),(303,474),(308,479),(314,482),(322,474)],[(309,474),(301,473),(299.5,478),(302,484),(307,488),(314,490),(322,478)],[(309,478),(300,479),(298.5,484),(301,490),(306,494.5),(314,497),(323,485)],[(309,484),(299.5,486),(298,491),(300,496),(305,500.5),(312,503),(324,490)]];pt=[[np.interp(i,k,[p[a][b] for p in pts]) for b in(0,1)] for a in range(7)];m=zz(H,W,pt,.6)
            if i>=13:m=np.maximum(m,zz(H,W,[(311,502.5),(334,492.5),(352,483),(369,472.5),(366,452),(320,478)],.5))
            m=m[...,None];f=f*(1-m)+14*m;a2=np.maximum(al,m[...,0])
        o.append(np.dstack([f,a2*255]).clip(0,255).round().astype(np.uint8))
    return np.stack(o),S
def enciende(q,G,S):
    o=[];H,W=G.shape[1:3]
    for g,s in zip(G,S):
        p=pre(g)/255.;fb=fibras((H,W),-20);fg=fibras((H,W),60);L=lambda D:np.array(D[q][0],float)*(1-s)+np.array(D[q][1],float)*s;sk=cv2.GaussianBlur(((p[...,0]-p[...,2]>.12)&(p[...,3]>.9)).astype(np.float32),(0,0),1.)
        o.append(encender(p,[(zz(H,W,L(GL),5)*(p[...,3]>.9)*(1-sk),fg,.92),(zz(H,W,L(QU),3.2)*sk,fb,.86)],1.)*255)
    return [np.minimum(x,np.dstack([x[...,3:]]*3+[x[...,3:]*0+255])).astype(np.float32) for x in o]
def claves(q):
    c=C[q];G,S=limpio(q,sinsilla(q,list(c['ix'])));A0=[pre(g) for g in G];A1=enciende(q,G,S);r=[]
    for V in(A0,A1):
        K=[]
        if c['a']:
            A=np.array(c['a'],float);U=np.array(c['up'],float)
            for t in np.linspace(1,.15,7):K.append(deforma(V[0],A,A+U*t))
        K+=V;B=np.array(c['b'],float);D=np.array(c['dn'],float)
        for t in np.linspace(.12,1,7):K.append(deforma(V[-1],B,B+D*t))
        r.append(K)
    n=len(r[0]);lv=np.linspace(0,1,n);lv=.42+.58*lv*lv*(3-2*lv);return [(a+(b-a)*l).astype(np.float32) for a,b,l in zip(*r,lv)]
if __name__=='__main__':
    q=sys.argv[1]
    if len(sys.argv)>2:
        K=claves(q);n=len(K);guardar(np.stack([des(K[i]) for i in (0,n//5,2*n//5,3*n//5,4*n//5,n-1)]),80,f'va3/k184{q}.webp')
    else:
        Z.claves=claves;G,n,_=arma(q);G=np.stack([orilla.orilla(g) for g in G]);guardar(G,[42,42,41]*(n//3),f'rC/sentadilla-a-una-pierna-en-trx{"-mujer" if q=="m" else ""}.webp',90)
