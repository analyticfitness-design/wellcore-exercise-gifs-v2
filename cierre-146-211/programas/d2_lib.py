"""libro abierto: tronco de frente (brazos en cruz, de circulos de hombros) acostado sobre las piernas del dead-bug."""
import sys,numpy as np,cv2
from b5_com import *
from pose import deforma
from b5_205 import prepara,C
q=sys.argv[1] if len(sys.argv)>1 and sys.argv[1] in 'hm' else 'h'
def fuente_t(q):
    n='circulos-de-hombros-y-brazos'+('' if q=='h' else '-mujer')
    return pre(carga(n,34 if q=='h' else 34)[:,::-1].copy()).astype(np.float32)
S=.88
def pant(p,cin,wc):
    """foto de pie -> pantalla (cabeza a la derecha): cin=cintura en la foto, wc=cintura en pantalla."""
    x,y=p;return (wc[0]+S*(cin[1]-y),wc[1]+S*(x-cin[0]))
if __name__=='__main__':
    f=fuente_t(q)
    cin=(297,316);wc=(293,429)
    M=np.float32([[0,-S,wc[0]+S*cin[1]],[S,0,wc[1]-S*cin[0]]])
    b=warp(f,M)
    A=pre(carga(C[q]['s'],0)).astype(np.float32)
    piernas=A*(1-poli([(292,370),(560,300),(560,500),(302,500)],2))[...,None]
    bb=b*poli([(290,0),(560,0),(560,752),(290,752)],2)[...,None]
    o=sobre(bb,piernas)
    guardar(np.stack([des(A),des(b),des(o)]),[500]*3,'v/d2_lib0.webp',97)
