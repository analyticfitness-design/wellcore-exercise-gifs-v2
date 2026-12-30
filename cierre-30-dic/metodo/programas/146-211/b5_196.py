"""196 deslizamiento de manos en la pared (ficha: DE FRENTE a la pared, antebrazos apoyados). python3 b5_196.py h|m [foto]
Perfil mirando a la derecha; piezas ya armadas en b5_195 (tronco de wall-drill, pierna de apoyo de peso-muerto, pared)."""
import sys
from b5_com import *
from pose import ciclo,suave
import b5_195 as A
from b5_rojo import limpia

def cuadro(c,k,u,v,br,f=.87):
    esc=c['esc']*f;cint=np.array(c['cint'],float);cw=np.array(c['cw'],float)
    C=np.array((300.,c['suelo']));G=lambda p:(np.array(p,float)-C)*f+C+(-30,0)    # todo se arma ya reducido: nada se corta arriba
    MG=np.float32([[f,0,(1-f)*C[0]-30],[0,f,(1-f)*C[1]]])
    cw2=G(cw);dv=cw2-cint
    tor=rota(k['torso'],cint,c['gi'],dv+(0,-br),esc)
    S=rp(c['sh'],cint,c['gi'],dv,esc)+(0,-br)
    legs=warp(espejo(capa(k['p'],c['legs'],.7)),MG)
    Y0=np.maximum(G((0,420))[1],450+(X-272)*1.7)          # el muslo de atrás sale de debajo del short, sin escalón
    lejos_p=mov(legs*np.clip((Y-Y0)/3,0,1)[...,None],(15,-4))*np.array((.66,.63,.63,1.),np.float32)
    l1=np.linalg.norm(np.subtract(c['el'],c['sh']))*esc;l2=np.linalg.norm(np.subtract(c['wr'],c['el']))*esc
    xp=S[0]+104*f                                 # cara de la pared
    xa=xp-13*esc                                  # eje del antebrazo apoyado
    ey=S[1]+(66-(66+30)*u)*f                      # codo: baja -> arriba
    lf=l2*(.80+.14*u)                             # antebrazo (algo recogido abajo: codos abiertos)
    def brazo(d,oscuro):
        s=S+d;E=np.array((xa,ey+d[1]*1.6));Wm=E+(2,-lf)
        fo=hueso(k['fore'],c['el'],c['wr'],E,Wm,esc)
        ma=rota(k['hand'],c['wr'],-4,Wm-np.array(c['wr'],float),esc)
        ua=hueso(k['ua'],c['sh'],c['el'],s,E,esc)
        # el borde del antebrazo se difumina solo donde monta sobre el brazo (codo sin disco pegado)
        duro=cv2.erode((fo[...,3]>128).astype(np.float32),np.ones((7,7),np.uint8))
        suave_=np.clip(cv2.GaussianBlur(duro,(0,0),3.2),0,1)
        w=np.clip(cv2.GaussianBlur(cv2.erode((ua[...,3]>128).astype(np.float32),np.ones((3,3),np.uint8)),(0,0),1.5),0,1)
        w=w*np.clip((Y-(E[1]-30*f))/8,0,1)
        fo=fo*(1-w+w*suave_)[...,None]
        o=junta(ua,fo,ma)
        return o*np.array((oscuro,oscuro*.98,oscuro*.98,1.),np.float32)
    lejos=brazo(np.array((10.,-6.)),.72);cerca=brazo(np.array((0.,0.)),1.)
    # rojo: deltoides y serrato bajo la axila
    mid=(S+np.array((xa,ey)))/2
    m1=np.clip(poli([],4,[(S[0]+(mid[0]-S[0])*t,S[1]+(mid[1]-S[1])*t,(12-6*t)*f) for t in (.02,.14,.26)]),0,1)
    cerca=enciende(cerca,m1,k['fib'],v,.9)
    if c['suf']:    # mujer: el top cubre el serrato; el rojo va en la escápula, donde hay piel
        ser=[(S[0]+a,S[1]+b) for a,b in ((-31,-5),(-13,-1),(-7,15),(-12,31),(-25,38),(-35,18))]
        tor=tor*(1-np.clip(poli([(150,326),(230,326),(221,363),(221,420),(150,420)],1),0,1))[...,None]   # sin solapa de la pretina
    else:ser=[(S[0]+a*f,S[1]+b*f) for a,b in ((-2,30),(20,42),(16,52),(27,62),(18,70),(25,82),(8,92),(-12,78),(-16,52))]
    rgb=tor[...,:3]/np.maximum(tor[...,3:4]/255.,1e-3)
    piel_=cv2.GaussianBlur(((rgb.mean(2)>68)&(rgb[...,0]-rgb[...,2]>18)).astype(np.float32),(0,0),1.6)
    tor=enciende(tor,poli(ser,4)*piel_,k['fib'],v,.85)
    op=cv2.morphologyEx((lejos_p[...,3]>128).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    lejos_p=lejos_p*np.clip(cv2.GaussianBlur(op.astype(np.float32),(0,0),.8),0,1)[...,None]     # sin puntas sueltas en la pierna de atrás
    if c['suf']:lejos_p=lejos_p*(1-np.clip(poli([(297,452),(299.5,465),(295.5,487),(295,512),(335,512),(335,452)],1),0,1))[...,None]
    pa=pared(int(round(xp)),12,c['suelo'],40)*np.array((.86,.86,.87,1.),np.float32)
    o=junta(pa,lejos,lejos_p,tor,legs)
    so=cv2.GaussianBlur(mov(cerca,(5,3))[...,3],(0,0),5)/255*.28*(o[...,3]/255)
    o[...,:3]*=(1-so[...,None])
    return junta(o,cerca)

def prepara(q):
    c,k=A.prepara(q);d=des(k['p'])
    z=[(150,280),(420,280),(420,520),(150,520)]
    d=limpia(d,z,c['piel']);k['p']=pre(d).astype(np.float32)
    if q=='h':   # quitar la puntita de la mano que venía pegada al antebrazo (salía como un dedo de más)
        k['fore']=k['fore']*(1-np.clip(poli([(484,140),(532,140),(532,184),(484,187.5)],1),0,1))[...,None]
        k['hand']=k['hand']*(1-np.clip(poli([(470,160),(498.5,172),(497.5,186),(503.5,203),(470,203)],1),0,1))[...,None]
    return c,k
def go(q,foto=False):
    c,k=prepara(q);n=108
    if foto:
        L=[fin(cuadro(c,k,u,.3+.7*u,0),c['suelo']-30) for u in (0,.33,.66,1)]
        vista(L,f'v/b5_196{q}.jpg');return
    out=[]
    for i in range(n):
        u=float(ciclo(i,n,(0,0),(.08,0),(.42,1),(.58,1),(.93,0)))
        br=1.1*np.sin(2*np.pi*3*i/n)
        out.append(fin(cuadro(c,k,u,float(min(1,.32+.66*u+.02*np.sin(2*np.pi*4*i/n))),br),c['suelo']-30))
    salva(out,'deslizamiento-de-manos-en-la-pared'+c['suf'])
if __name__=='__main__':go(sys.argv[1],len(sys.argv)>2)
