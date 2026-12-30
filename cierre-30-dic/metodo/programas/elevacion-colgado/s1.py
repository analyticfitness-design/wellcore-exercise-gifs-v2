import sys,numpy as np,cv2;sys.path.insert(0,'/home/user/wellcore-laravel/scripts/ejercicios/animar')
from reparar import leer;from PIL import Image
H,W=990,620
F,_=leer('/root/w/aud/g/toes-to-bar-mujer.webp');SQ=leer('/root/w/aud/g/squeeze-de-aductores-con-balon-entre-rodillas-mujer.webp')[0][0]
def pm(f): f=f.astype(np.float32)/255;f[...,:3]*=f[...,3:];return f
def lz(I): o=np.zeros((H,W,4),np.float32);o[:I.shape[0],:I.shape[1]]=I;return o
def sobre(a,b): return b+a*(1-b[...,3:])
def warp(I,M): return cv2.warpAffine(I,np.float32(M),(W,H),flags=cv2.INTER_AREA if 0 else cv2.INTER_LINEAR)
def sim(p,q,ang,s,sy=None):
    """lleva p→q girando ang grados (positivo = la punta va a la derecha) ; sy: estira a lo largo del eje vertical propio"""
    sy=sy or s;a=np.radians(-ang);c,n=np.cos(a),np.sin(a);R=np.array([[c,-n],[n,c]])@np.diag([s,sy]);t=np.array(q)-R@np.array(p);return np.c_[R,t]
def poli(I,P,b=1.2):
    m=np.zeros(I.shape[:2],np.uint8);cv2.fillPoly(m,[np.int32(P)],255);return I*(cv2.GaussianBlur(m,(0,0),b)/255.)[...,None]
# --- soporte completo
def soporte():
    o=np.zeros((H,W,4),np.float32);A,B=pm(F[1]),pm(F[4])
    L=A.copy();L[:,64:]=0;o[:752,:560]+=L
    pz=A[592:736,:64].copy()                      # 6 huecos de 24 px
    for y in range(736,H,144): h=min(144,H-y);o[y:y+h,:64]=pz[:h]
    r=B[470:470+252+20,496:545].copy();return o,r
if __name__=='__main__':
    # periodo de los huecos
    for k,x in((1,46),(4,528)):
        g=F[k][380:752,x-2:x+3,:3].mean((1,2));g=g-g.mean();c=[ (g[:-d]*g[d:]).mean() for d in range(15,60)];print(k,15+int(np.argmax(c)),np.round(sorted(c)[-3:],1))
    print(F[4][600,500:540,3],F[1][740,8:62,3])
    S=Image.new('RGB',(1500,620),'white');im=Image.fromarray(SQ[500:710,120:280]).resize((480,630),3);S.paste(im,(0,0),im)
    im=Image.fromarray(F[6][200:420,380:560]).resize((500,611),3);S.paste(im,(500,0),im);im=Image.fromarray(F[5][230:400,380:560]).resize((500,472),3);S.paste(im,(1000,0),im);S.save('d.png')
