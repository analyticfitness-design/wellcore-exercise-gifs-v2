"""flexor de cadera en media rodilla (mujer y hombre): la cadera avanza, la rodilla de adelante pasa sobre el pie, manos en la rodilla."""
import sys,numpy as np,cv2
from b5_com import *
from pose import ciclo,deforma
import musculo
N=114
FIB=musculo.fibras((H,W),96,3,1.5,18)
def plan(k):
    t=k/N
    u=float(ciclo(k,N,(0,0),(.07,0),(.40,1.),(.74,1.),(.96,0)))
    env=float(np.clip((t-.40)/.07,0,1)*np.clip((.74-t)/.07,0,1));env=env*env*(3-2*env)
    resp=env*np.sin(2*np.pi*(t-.40)/.17)
    ocio=(1-env)*np.sin(2*np.pi*k/N*4)
    v=.34+.62*u+.04*env*np.sin(2*np.pi*(t-.41)/.17)
    return u,float(env),float(resp),float(ocio),float(min(1,max(.3,v)))
def rojo(o,polis,v):
    m=np.clip(sum(poli(q,s) for q,s in polis),0,1)*np.clip((o[...,3]-60)/180,0,1)
    al=np.maximum(o[...,3:],1e-3);rgb=o[...,:3]/al*255;Lu=rgb@np.array([.3,.59,.11],np.float32)
    tela=cv2.GaussianBlur((Lu<40).astype(np.float32),(0,0),1.5)
    pn=(musculo.encender((o/255.).astype(np.float32),[(m*(1-tela),FIB,.9)],v)*255).astype(np.float32)
    al=np.maximum(pn[...,3:],1e-3);rgb=pn[...,:3]/al
    Ls=cv2.GaussianBlur((Lu/255).astype(np.float32),(0,0),2.0);lum=np.clip(1+(Ls-.06)*2.4+.09*np.clip(FIB,-2,2),.6,1.3)
    r_=np.dstack([.80*lum**.8,.10*lum,.09*lum])
    w=np.clip(m*tela*.9*(.15+.8*v),0,1)[...,None]
    rgb=rgb*(1-w)+r_*w;pn[...,:3]=np.clip(rgb,0,1)*pn[...,3:]
    return pn
def anima(k,cfg):
    """cfg: base(), brazos(hombro,muneca) -> [capas de atras a adelante], puntos, rojo, escala."""
    u,env,resp,ocio,v=plan(k)
    T=np.array(cfg['T'],float)*u;K=np.array(cfg['K'],float)*u
    sw=np.array((0,-2.2*resp-0.7*ocio))
    P=[];Q=[]
    for p in cfg['fijos']:P.append(p);Q.append(p)
    for lista,d in ((cfg['cadera'],T),(cfg['tronco'],T+sw),(cfg['rodilla'],K),(cfg['muslo_atras'],T*.5),(cfg['muslo_adelante'],(T+K)*.5),(cfg['canilla'],K*.5)):
        for p in lista:P.append(p);Q.append((p[0]+d[0],p[1]+d[1]))
    o=deforma(cfg['base'],P,Q) if u>1e-4 or abs(sw[1])>1e-3 else cfg['base']
    o=rojo(np.clip(o,0,255).astype(np.float32),[([(x+T[0]*f,y+T[1]*f) for (x,y),f in zip(q,fs)],s) for q,fs,s in cfg['rojo']],v)
    o=np.nan_to_num(o).astype(np.float32)
    hombro=tuple(np.array(cfg['hombro'],float)+T+sw);muneca=tuple(np.array(cfg['muneca'],float)+K)
    capas=cfg['brazos'](hombro,muneca)
    if isinstance(capas,dict):
        o=sobre(o,capas['detras']);capas=capas['delante']
    for c in capas:o=sobre(c,o)
    for x,y,r_ in cfg.get('motas',[]):
        import cv2
        u_=des(o);m=np.zeros(u_.shape[:2],np.uint8);cv2.circle(m,(int(round(x+T[0])),int(round(y+T[1]+sw[1]))),r_,255,-1)
        u_[...,:3]=cv2.inpaint(u_[...,:3].copy(),m,4,cv2.INPAINT_TELEA);u_[...,3]=np.where(m>0,255,u_[...,3]);o=pre(u_).astype(np.float32)
    s,cx,cy=cfg['escala']
    o=warp(o,np.float32([[s,0,cx-s*cx],[0,s,cy-s*cy]]))
    a=o[...,3:];n=np.clip((a-48)*255/207,0,255);o=(o*np.where(a>0,n/np.maximum(a,1),0)).astype(np.float32)   # sin motas fuera del filo
    d=fin(o);d[...,3][d[...,3]<10]=0
    b=np.ones(d.shape[:2],bool);b[5:-5,5:-5]=False;d[b&(d[...,3]<48)]=0
    return d
def corre(cfg,dir_,args):
    import os;os.makedirs(dir_,exist_ok=True)
    for k in args:np.save(f'{dir_}/o{k}.npy',anima(k,cfg))
