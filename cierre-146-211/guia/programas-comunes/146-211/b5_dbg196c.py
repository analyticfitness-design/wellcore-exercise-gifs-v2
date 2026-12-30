import b5_196 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara(sys.argv[1])
b5_vz.amplia(des(k['hand']),[(478,160,528,210)],'v/b5_d1.jpg',600)
o=fin(m.cuadro(c,k,0,.5,0),c['suelo']-30)
o=np.asarray(o).astype(float)
b5_vz.amplia(o,[(310,150,370,210)],'v/b5_d3.jpg',600)
b5_vz.amplia(o,[(200,400,360,560)],'v/b5_d2.jpg',600)
cv2.imwrite('v/b5_ver.jpg',np.hstack([cv2.imread(f'v/b5_d{i}.jpg') for i in (1,3,2)]))
