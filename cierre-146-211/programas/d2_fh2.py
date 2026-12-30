"""flexor hombre v2: dedos envolviendo la rodilla y sin la muesca del short."""
import sys,numpy as np,cv2
from b5_com import *
import d2_fh as F
from d2_fan import *
from d2_fanh import cfg as cfg0
GIRO=float(__import__('os').environ.get('GIRO','94'))
MUESCA=[(335.3,411.6),(328.0,412.0),(318.0,418.0),(321.0,428.0),(326.0,434.5),(328.3,433.0)]
def sin_muesca(c,pol):
    m=poli(pol,.5)*np.clip(c[...,3]/255,0,1)
    tela=cv2.warpAffine(c,np.float32([[1,0,17],[0,1,5]]),(W,H),flags=cv2.INTER_LINEAR)
    return (tela*m[...,None]+c*(1-m[...,None])).astype(np.float32)
def cfg():
    k=cfg0()
    def brazos(hombro,muneca):
        lejos,brazo=F.brazos(hombro,muneca,GIRO)
        return {'detras':lejos,'delante':[brazo]}
    k['brazos']=brazos
    k['base']=sin_muesca(k['base'],MUESCA)
    return k
if __name__=='__main__':
    corre(cfg(),'/tmp/d2_fh2',[int(a) for a in sys.argv[1:]])
