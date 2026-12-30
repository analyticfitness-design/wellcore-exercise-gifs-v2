import b5_205 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara('m')
o=m.cuadro(c,k,0,.6,0).astype(float)
b5_vz.amplia(o,[(225,355,410,485)],'v/b5_wm.jpg',420)
