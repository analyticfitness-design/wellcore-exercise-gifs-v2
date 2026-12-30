import b5_196 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara(sys.argv[1])
o=fin(m.cuadro(c,k,0,.5,0),c['suelo']-30)
o=np.asarray(o).astype(float)
b5_vz.amplia(o,[(260,90,400,310)],'v/b5_d1.jpg',800)
b5_vz.amplia(o,[(200,330,360,520)],'v/b5_d2.jpg',800)
a=cv2.imread('v/b5_d1.jpg');b=cv2.imread('v/b5_d2.jpg')
cv2.imwrite('v/b5_ver.jpg',np.hstack([a,b]))
