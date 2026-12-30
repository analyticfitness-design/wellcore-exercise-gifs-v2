"""149 curl martillo cruzado, mujer: el curl alternado de Silvia; el brazo de la izquierda cruza al hombro contrario con la mancuerna en martillo y el otro queda abajo. python3 a1_cruzm.py [ver '[idx]' caja k]"""
import sys
from a1_base import *
from a1_cruz import elip,pesa,SU
IX=[24,22,20,18,16,15,14,13,12,11,10,9,8,7,6,5,4]
DI={24:[(210.5,384.5,30,36,0),(179,376,29.5,33.5,0)],22:[(214,383,30,35.5,0),(177,375.5,30.5,33.5,0)],20:[(220,376.5,29.5,36,0),(178.5,376.5,30.5,34.5,0)],18:[(228,368,30,36,0),(184,377,32.5,35.5,0)],
16:[(240.5,352,30,35.5,-8),(196,374.5,33.5,35,0)],15:[(245.5,343,30,35.5,-12),(203,372,34.5,35,0)],14:[(254,330.5,29.5,37,-24),(214.5,367,34,33.5,0)],13:[(260,310,31,37,-52),(232.5,359.5,39,31,0)],
12:[(262,294,34,28.5,8),(248,349,40,28,0)],11:[(262,277.5,34.5,28,5),(262.5,335,39,29.5,0)],10:[(263,257.5,34.5,27.5,-10),(279.5,315,38.5,26,-17)],9:[(264.5,237.5,34.5,27,-25),(296,285,37.5,28,-33)],
8:[(264,217,34,27.5,-45),(306,256.5,35.5,26.5,-50)],7:[(263,203,35.5,26.5,-62),(311,232,34.8,27.3,-60)],6:[(262,190.5,34,25,-75),(314.5,208,34.8,25.8,-78)],5:[(260.7,176.5,34,25.5,-82),(316,187,35.5,25.5,-85)],4:[(258.3,167.5,34.5,25.5,-88),(313.5,174,35.5,24.5,90)]}
HUB={10:(295.5,335,8,6),9:(309,307,9,7)}
#  puño (piel entre los discos): centro y radio
PU={8:(287,240,17),7:(293,215,17),6:(295,192,17),5:(293,177,17),4:(289,165,17)}
GI={8:0,7:9,6:17,5:23,4:27}
#  antebrazo que tapaba el disco
AN={7:[(236,228),(262,226),(288,212),(296,226),(276,250),(236,254)],6:[(240,218),(262,212),(286,190),(296,206),(266,240),(234,248)],5:[(240,212),(258,205),(280,176),(296,190),(264,228),(232,242)],4:[(236,206),(254,198),(277,166),(294,178),(261,218),(232,238)]}
def base(F):
    H,W=F.shape[1:3];Y=np.mgrid[:H,:W][0];X=np.mgrid[:H,:W][1].astype(np.float32);Y=Y.astype(np.float32)
    w=np.clip((222-Y)/8,0,1);w=np.where(X>326,np.clip((214-Y)/6,0,1),w).astype(np.float32);w=cv2.GaussianBlur(w,(0,0),1.)[...,None];a=pre(F[12]);k=np.clip((X-322)/10,0,1)*np.clip((Y-160)/45,0,1);a=cv2.remap(a,X+COR*k,Y,cv2.INTER_LINEAR)
    z=(k>.02)&(a[...,0]-a[...,1]>.27*a[...,0]+18);t=cv2.GaussianBlur(z.astype(np.float32),(0,0),2.5)[...,None]*np.clip(k*2,0,1)[...,None];lu=a[...,:3]@np.array([.45,.4,.15],np.float32);piel=np.dstack([lu*1.33,lu*.86,lu*.62]);a=np.dstack([a[...,:3]*(1-t)+np.minimum(piel,a[...,3:])*t,a[...,3]]).astype(np.float32)
    return a*w+pre(F[4])*(1-w)
COR=5.
def claves():
    F=carga('curl-biceps-con-mancuerna-mujer');H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32);B=base(F);O=[];G=[];C=[]
    # a la derecha de esta línea manda la base (brazo que queda abajo)
    xs=np.interp(np.arange(H),[95,105,185,200,225,290,300,330,360,385,752],[330,290,290,322,322,323,326,334,340,344,344])[:,None]
    for i in IX:
        f=pre(F[i]);a,b=[np.array(v,float) for v in DI[i]];D=np.maximum(elip(H,W,a),elip(H,W,b))
        if i in HUB:x,y,r,s=HUB[i];D=np.maximum(D,elip(H,W,(x,y,r,s,-40)))
        M=(a[:2]+b[:2])/2;s=F[i][...,:3].astype(int);piel=(s[...,0]-s[...,2]>26)
        cx,cy,r=PU.get(i,(M[0],M[1],16));fi=tubo(H,W,[(cx,cy)],r)*(piel if i>7 else 1);n=np.maximum(np.clip((X-xs)/5+.5,0,1),elip(H,W,(359,373,23,30,0)))[...,None]
        L=f*np.maximum(D,cv2.GaussianBlur(np.asarray(fi,np.float32),(0,0),.6))[...,None]
        q=B.copy() if i<8 else None
        g=f*(1-n)+B*n
        if i<8:
            h=np.maximum(D,tubo(H,W,[(cx,cy)],r));h=np.maximum(h,tubo(H,W,[(292,171)],11)) if i==6 else h;h=cv2.GaussianBlur(cv2.dilate((h>.1).astype(np.uint8),np.ones((9,9))).astype(np.float32),(0,0),.8)[...,None]
            z=B
            if i in AN:
                p=pol(H,W,[AN[i]],1.2);nh=(D>.05)|(~piel);t=pre(np.dstack([tapa(F[i],cv2.dilate(nh.astype(np.uint8),np.ones((7,7)))>0,5)[...,:3],np.full((H,W),255,np.uint8)]));z=z*(1-p[...,None])+t*p[...,None]
            g=g*(1-h)+z*h
        an=GI.get(i,0);R=cv2.getRotationMatrix2D((cx,cy),-an,1.) ;L=np.clip(cv2.warpAffine(L,R,(W,H),flags=cv2.INTER_CUBIC),0,255) if an else L;L[...,:3]=np.minimum(L[...,:3],L[...,3:])
        p=lambda v:R@np.r_[v,1]
        O.append(g);G.append(L);C.append([p(M),p(a[:2]),p(b[:2])])
    return O,G,np.array(C)
def todo():
    o,L,C=claves();D=np.hypot(*np.diff(C[:,0],axis=0).T);print(D.round(1));D=D+.1*D.mean();S=Paso([sobre(l,p) for l,p in zip(L,o)],56,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(108);G=[]
    for i in range(108):
        p,y=S(PS[i]);p=sobre(pesa(L,C,y),p);p=cv2.warpAffine(p,np.float32([[1,0,0],[0,1,.1*np.sin(i*.8)+4]]),(560,752));G.append(orilla.orilla(des(p)))
    guardar(np.stack(G),[42,42,41]*36,'rA/curl-martillo-cruzado-mujer.webp',90)
if __name__=='__main__':
    if len(sys.argv)<2:todo()
    else:
        o,L,C=claves();J=eval(sys.argv[2]);ver([des(sobre(L[j],o[j])) for j in J],'va1/c.jpg',int(sys.argv[5]) if len(sys.argv)>5 else 6,float(sys.argv[4]) if len(sys.argv)>4 else 2,0,caja=eval(sys.argv[3]))
