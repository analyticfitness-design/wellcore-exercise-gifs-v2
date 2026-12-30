"""182 press a un brazo en TRX. python3 b2_182.py h|m [prueba]"""
import sys,numpy as np,cv2
from PIL import Image
from b2_lib import *
from pose import pre,des,ciclo,suave
from musculo import mascara,fibras,encender
from reparar import guardar
from a3_trx import Lienzo,sobre
from a3_vfi import medio
import b2_176 as P
def brazo_libre(q,esc,ang_u,ang_f,ang_h):
    """brazo lejano de la plancha armado colgando; devuelve capa premultiplicada y hombro en (280,200) del lienzo."""
    f=np.array(Image.open(f'v/b2_sk_{q}.png'));import orilla;p=pre(orilla.orilla(f));a=P.C[q]['far']
    S,E,W=[np.array(a[k],float) for k in ('S','E','W')]
    U=[(S[0]-32,S[1]+22),(S[0]-28,S[1]-6),(S[0]-8,S[1]-20),(S[0]+14,S[1]-14),(S[0]+24,S[1]+18)]+[tuple(v) for v in a['U'][3:-2]]
    if q=='m':U=[(S[0]-24,S[1]+18),(S[0]-20,S[1]-8),(S[0]-4,S[1]-18),(S[0]+14,S[1]-10),(S[0]+22,S[1]+16)]+[tuple(v) for v in a['U'][3:-2]]
    u=p*P.masc(U,.9)[...,None];fa=p*P.masc(a['F'],.8)[...,None];h=p*P.masc(a['H'],.8)[...,None]
    ang=P.ang;Mu=P.M_rot(S,ang_u-ang(E-S));E1=Mu[:,:2]@E+Mu[:,2];Mf=P.M_rot(E,ang_f-ang(W-E),E1);W1=Mf[:,:2]@W+Mf[:,2];Mh=P.M_rot(W,ang_h-ang(np.array(a['tip0'])-W),W1)
    arm=sobre(P.warp(h,Mh),sobre(P.warp(fa,Mf),P.warp(u,Mu)))
    M=np.float32([[esc,0,280-esc*S[0]],[0,esc,200-esc*S[1]]]);return cv2.warpAffine(arm,M,(560,752),flags=cv2.INTER_AREA if esc<1 else cv2.INTER_CUBIC)
def mueve(a,hombro):
    M=np.float32([[1,0,hombro[0]-280],[0,1,hombro[1]-200]]);return cv2.warpAffine(a,M,(560,752),flags=cv2.INTER_LINEAR)
def tono(a,ref):
    """iguala el tono de la piel del brazo con el del cuerpo."""
    def med(z):
        c=z[...,:3]*255/np.maximum(z[...,3:],1);m=(z[...,3]>240)&(c[...,0]>80)&(c[...,0]-c[...,2]>30)&(c[...,0]<235)
        return np.median(c[m],0)
    g=med(ref)/med(a);g=np.clip(g,.8,1.2);o=a.copy();o[...,:3]=np.minimum(a[...,:3]*g,a[...,3:]);return o
def cinta(top,apex,ancho=11.5,largo=33):
    L=Lienzo(752,560);a=np.array(apex,float)+(0,3);d=a-np.array((top,0.));u=d/np.linalg.norm(d);n=np.array([-u[1],u[0]])
    ini=np.array((top,0.))-u*14;neg=(27,27,29)
    L.banda(ini,a,ancho,neg,9)
    b=np.array(apex,float)-u*largo;am=(8,190,236) if False else (236,188,14)
    L.banda(b-u*7,b+u*5,ancho*1.2,am,14)
    L.banda(b+u*5,b+u*7.5,ancho*1.22,(20,20,20),4);L.banda(b-u*9.5,b-u*7,ancho*1.22,(20,20,20),4)
    L.banda(a-u*13,a-u*5,ancho*1.12,(40,40,43),8)
    return L.sale()
CH=dict(
 h=dict(u=[0,.20,.37,.64,.80,.93,1.0],
  apex=[(138,213),(169,222),(195,222),(237,228),(261,235),(281,232),(292,230)],
  top=[138.5,172,199,221,245,257,268],
  hom=[(197,223),(201,227),(193,236),(180,247),(172,260),(164,274),(158,288)],
  pec={0:[(232,213),(250,207),(272,208),(294,220),(299,236),(284,245),(264,248),(247,252),(233,246)],
       1:[(234,226),(250,217),(270,216),(286,224),(296,240),(292,254),(282,265),(266,273),(248,275),(235,268),(232,248)],
       3:[(224,238),(244,230),(266,232),(284,244),(294,262),(286,280),(270,292),(250,296),(232,290),(228,268),(224,252)],
       6:[(214,276),(228,262),(252,256),(272,262),(284,276),(274,296),(254,314),(232,322),(216,308)]},
  fib=-20,esc=.6,dirs=(91,101,103)),
 m=dict(u=[0,.35,.54,.64,.78,.88,1.0],
  apex=[(142,252),(180,256),(201,258),(212,258),(227,258),(238,258),(251,256)],
  top=[146,166,181,184,196,204,208],
  hom=[(238,240),(228,244),(216,250),(209,255),(199,262),(188,272),(177,282)],
  pec={0:[(226,243),(240,222),(258,211),(270,216),(262,235),(248,258),(236,268),(224,258)],
       1:[(212,250),(228,226),(248,214),(264,222),(254,242),(238,266),(224,270),(212,262)],
       4:[(190,272),(202,255),(222,244),(240,250),(236,272),(222,290),(204,296),(190,286)],
       6:[(176,288),(190,268),(214,256),(234,262),(226,288),(212,312),(194,318),(178,304)]},
  fib=20,esc=.6,dirs=(91,101,103),dm=68,ancho=13,largo=36),
)
def lerp(u,K,V):
    V=np.array(V,float);return np.array([np.interp(u,K,V[...,j]) for j in range(V.shape[-1])]) if V.ndim>1 else float(np.interp(u,K,V))
def remuestra(P,n=24):
    P=np.array(P,float);j=np.argmin(P[:,0]+P[:,1]);P=np.roll(P,-j,0);Q=np.vstack([P,P[:1]]);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))];t=np.linspace(0,d[-1],n,endpoint=False)
    return np.stack([np.interp(t,d,Q[:,0]),np.interp(t,d,Q[:,1])],1)
def pec_en(c,u):
    ks=sorted(c['pec']);K=[c['u'][k] for k in ks];V=np.array([remuestra(c['pec'][k]) for k in ks])
    return np.stack([[np.interp(u,K,V[:,p,j]) for j in (0,1)] for p in range(V.shape[1])])
def cuerpos(q):
    if q=='h':
        import b2_182k as k
        from orilla import orilla
        return [pre(orilla(k.con_cabeza(i) if i==7 else k.sin_cinta(k.limpia(i),k.K[i]['apex'],184) if i==10 else k.limpia(i))) for i in (0,4,7,10,12,14,16)]
    import b2_182m as k
    return k.cuadros()
_MEM={}
def cuerpo_en(B,c,u):
    K=c['u'];j=min(max(np.searchsorted(K,u,side='right')-1,0),len(K)-2);t=(u-K[j])/(K[j+1]-K[j]);n=max(int(round((K[j+1]-K[j])*48)),1);t=round(min(max(t,0),1)*n)/n
    if (j,t) not in _MEM:_MEM[(j,t)]=medio(B[j],B[j+1],t)
    return _MEM[(j,t)]
def cuadro(q,c,B,arm,u,v):
    cu=cuerpo_en(B,c,u).copy()
    # músculo: pectoral del brazo que empuja
    rgb=cu[...,:3]/np.maximum(cu[...,3:]/255.,1e-3);sat=rgb[...,0]-rgb[...,2]
    piel=cv2.GaussianBlur(((sat>30)&(rgb[...,0]>70)).astype(np.float32),(0,0),1.0)
    ax,ay=lerp(u,c['u'],c['apex']);Y,X=np.mgrid[:752,:560];mano=np.clip((np.hypot((X-(ax-6))/1.15,Y-(ay+c.get('dm',74)))-17)/6,0,1)
    P_=pec_en(c,u);m=mascara((752,560),P_,2.2)*piel*mano;ins=P_.max(0)*[1,0]+P_.mean(0)*[0,1]+[14,-2]
    cu=(encender((cu/255.).astype(np.float32),[(m,abanico(ins),.9)],v)*255).astype(np.float32)
    o=sobre(cu,mueve(arm,lerp(u,c['u'],c['hom'])))
    if 'spr' in c:
        ap=lerp(u,c['u'],c['apex']);a0=c['spr'][1];g=float(np.interp(u,[0,.35,.64,1.0],[6,0,1,3]));M=cv2.getRotationMatrix2D((a0[0]-7,a0[1]+62),g,1.0);M[0,2]+=ap[0]-a0[0];M[1,2]+=ap[1]-a0[1];o=sobre(cv2.warpAffine(c['spr'][0],M,(560,752),flags=cv2.INTER_LINEAR),o)
    o=sobre(cinta(lerp(u,c['u'],c['top']),lerp(u,c['u'],c['apex']),c.get('ancho',11.5),c.get('largo',33)),o)
    return motas(o)
def motas(o):
    n,l,s,_=cv2.connectedComponentsWithStats((o[...,3]>20).astype(np.uint8));big=1+np.argmax(s[1:,4])
    o=o.copy()
    for j in range(1,n):
        if j!=big and s[j,4]<150:o[l==j]=0
    return o
if __name__=='__main__':
    q=sys.argv[1];c=CH[q];B=cuerpos(q);arm=tono(brazo_libre(q,c["esc"],*c["dirs"]),B[3])
    if q=='m':
        import b2_182m as km;c['spr']=(km.asa(),km.K[km.SPR]['apex'])
    if len(sys.argv)>2:
        us=[float(x) for x in sys.argv[2].split(',')]
        S=[des(cuadro(q,c,B,arm,u,.9)) for u in us]
        ver(S,f'v/b2_182{q}_p.jpg',z=1.6,caja=(20,40,400,480));sys.exit()
    n=96;o=[]
    for i in range(n):
        # baja 1,6 s, pausa, empuja 1,3 s, pausa
        u=min(max(ciclo(i,n,(0,.0),(.07,0),(.47,1),(.58,1),(.90,0),(1,0)),0),1)
        u=.004+.992*u+.004*np.sin(6*np.pi*i/n)
        subiendo=.58<i/n<.90
        v=ciclo(i,n,(0,.6),(.3,.65),(.52,.85),(.72,1.0),(.92,.7),(1,.6))+.02*np.sin(8*np.pi*i/n)
        o.append(des(cuadro(q,c,B,arm,u,v)));
    guardar(np.stack(o),[42,42,41]*(n//3),f'rE/press-a-un-brazo-en-trx{"-mujer" if q=="m" else ""}.webp',90);print('ok')
