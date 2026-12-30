"""151 mujer v2: cuerpo quieto (momento 16), antebrazo rigido que gira en el codo, una sola mancuerna rigida y puno que
agarra el mango.  python3 b1_151n.py ver|todo"""
import sys;A=sys.argv[1:];sys.argv=['x','no']
exec(open('/home/user/w/b1_151.py').read().split("if __name__=='__main__':")[0])
from PIL import Image,ImageDraw
from a2_lib import trazo
def pl(P,b=.6):return poli(P,b,H)
E0=np.array((213.5,137.));L=79.;ANG0,ANG1=6.,-86.        # doblado -> estirado
base0=np.round(cuerpo(16))
def salida(p):return pre(monta(p,9)).astype(np.float32)
B=salida(base0)
yy,xx=Y,X
dist=np.hypot(xx-E0[0],yy-E0[1])
# antebrazo de la foto: del codo a la muneca
FA=B*(pl([(201,140),(199.5,122),(203,104),(208,88),(211,70),(212.5,57),(229.5,57),(229,75),(227,92),(228,112),(226.5,130),(227,142),(214,151),(202,146)],.6))[...,None]
FA=FA*np.maximum(np.clip((E0[1]-yy)/2+.5,0,1),np.clip(13.5-dist,0,1))[...,None]
ANG_F=float(np.degrees(np.arctan2(60-E0[1],221-E0[0])))
# disco (el de arriba de la foto)
DS=B*pl([(212,50),(211,34),(215,24),(224,20),(240,19),(258,24),(266,34),(266,42),(262,52),(254,59),(238,61),(222,58)],.6)[...,None]
CD=np.array((238.5,40.))
def limpia_piel(z):          # quita del disco el trozo de muneca
    d=des(z).astype(int);sk=cv2.GaussianBlur(cv2.dilate(((d[...,0]-d[...,2]>28)&(d[...,0]>70)).astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.5)[...,None]
    t=z*(1-sk);o=t.copy();o[...,:3]=z[...,:3]*(1-sk)+np.array((30,29,31.))*(z[...,3:]/255)*sk;o[...,3:]=z[...,3:];return o.astype(np.float32)
DS=limpia_piel(DS)
upper=B*np.maximum(np.clip((yy-E0[1])/2+.5,0,1),((xx>229)&(yy>146)).astype(np.float32))[...,None]
def gira(p,c,dst,ang,s=1.):
    t=np.radians(ang);R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])*s
    M=np.float32(np.c_[R,np.array(dst)-R@np.array(c)]);z=np.clip(cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z
# puno (elevacion de talones sentada): centro del agarre y direccion del antebrazo en la foto
def puno_base():
    F=carga('elevacion-de-talones-sentado-mujer',[0])[0];p=pre(orilla.orilla(F,2,8)).astype(np.float32)
    p=pre(np.dstack([des(p)[...,:3],np.clip((des(p)[...,3].astype(float)-105)*255/140,0,255)]).astype(np.uint8)).astype(np.float32)
    d=des(p).astype(int);sk=cv2.morphologyEx(((d[...,0]-d[...,2]>22)&(d[...,0]>70)&(d[...,3]>150)).astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5)))
    P=[(310,270),(318,268.5),(327,269),(336,270),(343,273),(347,277),(349,282),(349,289),(347,294),(342,297.5),(336,299.5),(329,300),(325.5,297),(324.5,292),(325,286),(322.5,282),(317,280),(311,279),(308.5,275)]
    return (p*(pl(P,.6)*cv2.GaussianBlur(sk,(0,0),.5))[...,None]).astype(np.float32)
PU=puno_base();CP=np.array((329.,284.))
def espejo(p,c,ang):
    """refleja la pieza sobre el eje de direccion ang que pasa por c"""
    t=np.radians(ang);u=np.array([np.cos(t),np.sin(t)]);R=2*np.outer(u,u)-np.eye(2);M=np.float32(np.c_[R,c-R@c]);return cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
PU=espejo(PU,CP,28.)
def mancuerna(C,ang):
    t=np.radians(ang+90);u=np.array([np.cos(t),np.sin(t)]);a,b=C-u*33,C+u*33
    m=trazo(H,W,[a,b],[5.2,5.2],(122,122,128),[(-.5,-.2,(62,62,66)),(-.05,.22,(196,196,202)),(.34,.5,(74,74,78))])
    z=m
    for c in (a,b):z=sobre(gira(DS,CD,c,ang+90),z)
    return z
def cuadro(x,lv):
    """x 0 doblado .. 1 estirado"""
    ang=ANG0+(ANG1-ANG0)*x;t=np.radians(ang);u=np.array([np.cos(t),np.sin(t)]);W_=E0+u*L*.93;C=E0+u*(L+4)
    base=salida(rojo(base0.copy(),9,lv))
    up=base*np.maximum(np.clip((yy-E0[1])/2+.5,0,1),((xx>229)&(yy>146)).astype(np.float32))[...,None]
    fa=gira(FA,E0,E0,ang-ANG_F);fa=fa*np.clip(((E0+u*(L+1))[0]-xx)*u[0]+((E0+u*(L+1))[1]-yy)*u[1]+.5,0,1)[...,None]
    pu=gira(PU,CP,C,ang-28.)
    arm=sobre(pu,sobre(fa,mancuerna(C,ang)))
    z=sobre(up,arm)
    # codo redondo sobre la union
    cap=np.clip(13.-dist,0,1)*np.clip((E0[1]+4-yy)/6,0,1)
    return np.round(z).clip(0,255)
def fin(z):return orilla.orilla(des(z),1)
if A[0]=='ver':
    S=[fin(cuadro(x,.35+.65*x)) for x in (0,.25,.5,.75,1)]
    G=Image.new('RGB',(900*5,1000))
    for j,a in enumerate(S):
        x=Image.fromarray(a).crop((140,40,340,260)).resize((900,990),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);G.paste(q.convert('RGB'),(900*j,0))
    G.resize((2250,500)).save('v/b1_151n.jpg',quality=93)
else:
    n=108;PS=pasos(n,47,6);G=[fin(cuadro(float(PS[i]),.34+.62*PS[i]+.035*np.sin(i*1.3))) for i in range(n)]
    guardar(np.stack(G),[42,42,41]*36,'rD/extension-de-triceps-a-un-brazo-con-mancuerna-mujer.webp',90);print('listo')
