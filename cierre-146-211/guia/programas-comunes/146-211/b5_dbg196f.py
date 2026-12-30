import b5_196 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara(sys.argv[1])
o=fin(m.cuadro(c,k,0,.5,0),c['suelo']-30)
o=np.asarray(o).astype(float)
ims=[]
for n,box in enumerate([(180,310,280,400),(240,420,320,520),(200,190,300,300)]):
    b5_vz.amplia(o,[box],f'v/b5_e{n}.jpg',600);ims.append(cv2.imread(f'v/b5_e{n}.jpg'))
cv2.imwrite('v/b5_ver.jpg',np.hstack(ims))
