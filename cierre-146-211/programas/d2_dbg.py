import sys,numpy as np
from b5_com import *
from d2_mm import TRK,manos,sombra_manos
from d2_m2 import sin_pesa
from d2_piel import rojo_a_piel
i=96
d=np.array(TRK[i][:2],float)
f=pre(carga('goblet-squat-mujer',i)).astype(np.float32)
a=sin_pesa(f,d);h=manos(d)
guardar(np.stack([des(f),des(a),des(h),des(sobre(h,a))]),[500]*4,'v/d2_dbg.webp',97)
