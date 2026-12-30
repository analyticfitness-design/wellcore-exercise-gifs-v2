import b5_196 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara(sys.argv[1])
o=fin(m.cuadro(c,k,0,.5,0),c['suelo']-30)
o=np.asarray(o).astype(float)
b5_vz.amplia(o,[(310,150,370,210)],'v/b5_d3.jpg',600)
b5_vz.amplia(des(k['p']),[(190,330,340,520)],'v/b5_d2.jpg',600)
cv2.imwrite('v/b5_ver.jpg',np.hstack([cv2.imread(f'v/b5_d{i}.jpg') for i in (3,2)]))
