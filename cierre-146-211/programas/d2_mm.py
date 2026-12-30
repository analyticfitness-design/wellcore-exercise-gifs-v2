"""cuadros compuestos de la mujer (goblet-mujer 56..96): sin mancuerna, manos juntas, sin rojo en cuadriceps."""
import sys,os,json,numpy as np,cv2
from b5_com import *
from d2_m import TRK,manos,sombra_manos,P
from d2_m2 import sin_pesa
from d2_piel import rojo_a_piel
KF=[56,68,80,96]
ADI={56:[(272,350),(288,362),(280,388),(268,415),(256,438),(250,420),(256,385),(262,362)],
     68:[(290,424),(296,436),(270,452),(245,464),(222,470),(212,460),(240,448),(268,436)],
     80:[(282,484),(284,500),(262,508),(236,510),(214,504),(206,494),(236,492),(262,486)],
     96:[(280,508),(282,524),(260,532),(236,532),(212,526),(204,516),(232,514),(260,510)]}
ADD={56:[(302,360),(316,348),(322,375),(326,405),(330,432),(322,440),(312,405),(304,380)],
     68:[(318,420),(332,428),(338,450),(340,478),(344,500),(332,498),(326,470),(318,444)],
     80:[(318,462),(330,468),(332,490),(334,510),(338,528),(326,526),(318,505),(314,484)],
     96:[(316,494),(328,500),(330,522),(332,542),(336,560),(324,558),(316,537),(312,515)]}
def interp(T,i):return np.array([[np.interp(i,KF,[T[k][j][c] for k in KF]) for c in (0,1)] for j in range(8)])
HEAD=[(230,20),(375,20),(376,150),(350,172),(335,166),(322,150),(310,156),(290,154),(270,142),(252,126),(236,95)]
_H=None
ESCALA=np.float32([[.92,0,280-.92*280],[0,.92,716-.92*691]])
def encuadra(o,s):
    """reduce a 0,92 con los pies quietos; si la cabeza del video venia cortada arriba, se pone la del cuadro 68."""
    global _H
    out=warp(o,ESCALA)
    if s<68:
        if _H is None:_H=pre(carga('goblet-squat-mujer',68)).astype(np.float32)*poli(HEAD,1.0)[...,None]
        a=int(np.floor(s));b=min(a+1,96);q=s-a
        d=np.array(TRK[a][:2])*(1-q)+np.array(TRK[b][:2])*q-np.array(TRK[68][:2])
        M=ESCALA.copy();M[:,2]+=.92*d
        out=sobre(warp(_H,M),out)
    return out
def parejo(p,d):
    """quita los filos rosados que quedan del musculo pintado: iguala el color (no la luz) de la piel del muslo y la rodilla."""
    u=des(p);rgb=u[...,:3].astype(np.float32);al=u[...,3]
    lab=cv2.cvtColor(rgb/255.,cv2.COLOR_RGB2LAB).astype(np.float32)
    r,g,b=rgb[...,0],rgb[...,1],rgb[...,2];sat=(r-g)/np.maximum(r,1);bg=b/np.maximum(g,1)
    y0=440+d[1]*.6
    z=poli([(120,y0),(440,y0),(440,y0+190),(120,y0+190)],3)*((al>200)&(rgb.max(-1)>70)&(r>b+12)&(r<250))
    bueno=((z>.5)&(sat>.2)&(sat<.37)&(bg<.81)&(r>90)).astype(np.float32)
    den=cv2.GaussianBlur(bueno,(0,0),16)
    for k in (1,2):
        m=cv2.GaussianBlur(lab[...,k]*bueno,(0,0),16)/np.maximum(den,1e-4)
        w=cv2.GaussianBlur(z.astype(np.float32),(0,0),1.0)*np.clip(den/.02,0,1)*.88
        lab[...,k]=lab[...,k]*(1-w)+m*w
    n=(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)*255).clip(0,255)
    u[...,:3]=n.round().astype(np.uint8);return pre(u).astype(np.float32)
def comp(i):
    d=np.array(TRK[i][:2],float)
    f=pre(carga('goblet-squat-mujer',i)).astype(np.float32)
    zona=poli([(0,440+d[1]*.6),(560,440+d[1]*.6),(560,700),(0,700)],2)
    skin=poli([(150,545),(250,545),(250,590),(150,590)],0)+poli([(310,545),(400,545),(400,590),(310,590)],0)+poli(P([(170,330),(215,330),(215,420),(170,420)],d),0)+poli(P([(320,330),(365,330),(365,420),(320,420)],d),0)
    if i<=72:a=parejo(rojo_a_piel(f,zona,np.clip(skin,0,1),lineas=13,u0=.41),d)
    elif i<=77:a=rojo_a_piel(f,zona,np.clip(skin,0,1),u0=.5)
    else:a=f
    h=manos(d);return sobre(h,sombra_manos(sin_pesa(a,d),h,d))
if __name__=='__main__':
    os.makedirs('/tmp/d2_m',exist_ok=True)
    for i in map(int,sys.argv[1:]):
        o=comp(i);np.save(f'/tmp/d2_m/{i}.npy',o.astype(np.float16))
