"""flexor de cadera (mujer): figura de la zancada (cuadro 18) con los brazos extendidos y las manos en la rodilla de adelante."""
import sys,numpy as np,cv2
from b5_com import *
from d2_m2 import empuja,_R
def X2(px,py):return (170+(px-581)/1.875,140+py/1.875)      # zoom de la zancada
def Xm(px,py):return (40+px/1.45,60+py/1.45)                  # zoom de movilidad mujer
def PL(f,L):return [f(*p) for p in L]
def sim(a1,b1,a2,b2):
    """semejanza que lleva a1->a2 y b1->b2."""
    z=lambda p:complex(*p)
    m=(z(b2)-z(a2))/(z(b1)-z(a1));t=z(a2)-m*z(a1)
    return np.float32([[m.real,-m.imag,t.real],[m.imag,m.real,t.imag]])
def mv(img,M):return cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255).astype(np.float32)
def corta(p,pol,suave=.7,circ=()):return (p*poli(pol,suave,circ)[...,None]).astype(np.float32)
SH=(287,215);EL=(369,289)
# brazo de la zancada (se queda) y antebrazo con manos (se quitan)
UA=PL(X2,[(748,130),(790,96),(842,100),(884,146),(924,188),(954,213),(978,238),(980,292),(956,306),(920,302),(878,282),(828,252),(788,222),(756,192),(736,158)])
ANT=PL(X2,[(874,138),(896,106),(918,90),(964,96),(994,128),(994,170),(978,184),(982,252),(974,300),(950,306),(930,262),(926,204),(898,194),(868,162)])
# contorno de adelante del torso ya sin brazos
PECHO=[(296,184),(304,196),(314,210),(321,224),(327,238),(331,251),(330,262),(325,272),(319,281),(317,292),(318,300),(290,300),(280,240)]
UAF=[(257,224),(261,206),(281,193),(299,195),(310,212),(320,228.5),(328,235.5),(341,243.5),(357,254),(370,264.5),(379,279),(378,296),(368,301),(354,299),(341,290),(328,280),(315,275),(302,266),(289,253),(276,243),(262,236)]
def torso_sin_brazo(f):
    u=des(f).astype(np.float32);rgb=u[...,:3];al=u[...,3]
    quitar=np.clip(poli(UA,1.0)+poli(ANT,1.0),0,1)
    quitar=(cv2.dilate((quitar>.25).astype(np.uint8),np.ones((5,5)))>0)
    delante=poli([(296,180),(420,180),(420,310),(317,310),(317,292),(319,281),(325,272),(330,262),(331,251),(327,238),(321,224),(314,210),(304,196)],.8)
    dentro=poli(ESPALDA,.8)
    r,g,b=rgb[...,0],rgb[...,1],rgb[...,2]
    libre=(~quitar)&(al>250)
    piel=libre&(r>70)&(r-b>20)&(Y>185)&(Y<300)&(X>220)&(X<345)
    negro=libre&(rgb.max(-1)<45)&(Y>240)&(Y<300)&(X>220)&(X<340)
    cp=empuja(rgb,piel)+_R[...,None]*2.0;cn=empuja(rgb,negro)+_R[...,None]*1.0
    # escote y borde del top
    top=poli([(225,262),(250,263),(272,263),(290,260),(305,254),(316,247),(325,243),(332,246),(333,262),(326,272),(320,281),(318,297),(285,296),(245,292),(225,290)],.7)
    # luz: borde de adelante en sombra, pecho alto con brillo
    g2=lambda x,y,sx,sy:np.exp(-((X-x)/sx)**2-((Y-y)/sy)**2)
    cp=cp*(1.08-.22*g2(322,232,7,26)+.16*g2(308,226,10,18)-.14*g2(314,247,14,6)+.07*g2(290,215,16,14))[...,None]
    cn=cn*(1+.9*g2(318,262,7,13)+.45*g2(300,282,22,3))[...,None]
    col=cp*(1-top[...,None])+cn*top[...,None]
    hueco=(quitar|(al<250))&(poli(ESPALDA,0)>.5)
    w=cv2.GaussianBlur(hueco.astype(np.float32),(0,0),1.0)
    res=rgb*(1-w[...,None])+col*w[...,None]
    a2=al*(1-w)+255*dentro*w
    # fuera todo lo que quedaba delante del pecho
    a2=a2*(1-delante*(Y<300)*np.clip(1-dentro,0,1))
    a2=np.where((quitar)&(dentro<.5),0,a2)
    rend=(poli([(253,205),(272,200),(272,252),(254,252)],0)>.5)&(a2<252)
    res=np.where(rend[...,None],cp,res);a2=np.where(rend,255,a2)
    u[...,:3]=res;u[...,3]=a2
    return pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32)
def fuentes():
    f=pre(carga('zancada-con-rotacion-toracica-mujer',18)).astype(np.float32)
    g=pre(carga('movilidad-de-tobillo-rodilla-a-pared-mujer',0,False)).astype(np.float32)
    return f,g
ANTM=[(357,322),(385,322),(383,350),(379,380),(374,400),(370,418),(369,427),(367,440),(365,458),(360,470),(353,479),(340,487),(331,488),(328,470),(330,454),(336,438),(342,427),(343,415),(347,400),(350,380),(351,360),(355,340)]
EM=(371,329);WM=(356,420)
ESPALDA=[(261,200),(270,190),(284,184),(296,184),(304,196),(314,210),(321,224),(327,238),(331,251),(330,262),(325,272),(319,281),(317,292),(318,304),(262,304),(252,270),(249,240),(251,218)]
RODILLA=(421,392)
def ik(a,b,l1,l2,lado):
    a=np.array(a,float);b=np.array(b,float);d=b-a;D=min(np.linalg.norm(d),l1+l2-.3);u=d/np.linalg.norm(d);n=np.array((-u[1],u[0]))*lado
    x=(l1*l1-l2*l2+D*D)/(2*D);return a+u*x+n*np.sqrt(max(l1*l1-x*x,0))
def figura(muneca=(403,372),hombro=SH,largo=100.,lado=1,ver=False):
    f,g=fuentes()
    base=torso_sin_brazo(f)
    l1=float(np.hypot(EL[0]-SH[0],EL[1]-SH[1]))
    codo=ik(hombro,muneca,l1,largo,lado)
    Mu=sim(SH,EL,hombro,tuple(codo))
    brazo=mv(corta(f,UAF,.8),Mu)
    Ma=sim(EM,WM,tuple(codo),muneca)
    q=corta(g,ANTM,.8,[(EM[0],EM[1],13)])
    u=des(q).astype(np.float32)
    reloj=poli([(340,411),(373,417),(371,432),(340,426)],.6)
    tela=cv2.dilate(((u[...,:3].max(-1)<62)&(reloj<.5)&(u[...,3]>5)).astype(np.uint8),np.ones((3,3)))
    u[...,3]*=1-cv2.GaussianBlur(tela.astype(np.float32),(0,0),.7)*(1-reloj)
    def med(z):
        x=des(z);m=(x[...,3]>250)&(x[...,0]>80)&(x[...,0].astype(int)-x[...,2]>30);return np.median(x[m][:,:3],0)
    k=np.clip(med(brazo)/med(pre(u.round().astype(np.uint8)).astype(np.float32)),.75,1.15)
    u[...,:3]=np.where(((reloj>.5)&(u[...,:3].max(-1)<80))[...,None],u[...,:3],np.clip(u[...,:3]*k,0,255))
    ante=mv(pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32),Ma)
    return base,brazo,ante,codo
def lejana_en(ante,muneca):
    dx,dy=muneca[0]-403,muneca[1]-372
    m=cv2.GaussianBlur((np.clip((X-414-dx)/4.,0,1)*np.clip((Y-366-dy)/3.,0,1)).astype(np.float32),(0,0),1.0)
    h=mv((ante*m[...,None]).astype(np.float32),np.float32([[1,0,7],[0,1,-7]]))
    h[...,:3]*=.68;return h
def lejana(ante):
    """la otra mano, apoyada en la misma rodilla por detras: asoma un poco y va en sombra."""
    m=cv2.GaussianBlur((np.clip((X-414)/4.,0,1)*np.clip((Y-366)/3.,0,1)).astype(np.float32),(0,0),1.0)
    h=mv((ante*m[...,None]).astype(np.float32),np.float32([[1,0,7],[0,1,-7]]))
    h[...,:3]*=.68;return h
if __name__=='__main__':
    base,brazo,ante,codo=figura()
    print('codo',codo)
    a=sobre(brazo,base);b=sobre(ante,sobre(lejana(ante),a))
    guardar(np.stack([des(fuentes()[0]),des(base),des(a),des(b)]),[500]*4,'v/d2_fm.webp',97)
