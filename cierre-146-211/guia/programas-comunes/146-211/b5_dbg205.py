import b5_205 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
q=sys.argv[1];c,k=m.prepara(q)
J=c['J'];ims=[]
for n,p in enumerate((0,45,90,135,176)):
    o=m.cuadro(c,k,p,.35+.6*p/176,0).astype(float)
    b5_vz.amplia(o,[(J[0]-70,J[1]-80,J[0]+40,J[1]+40)],f'v/b5_e{n}.jpg',480);ims.append(cv2.imread(f'v/b5_e{n}.jpg'))
cv2.imwrite('v/b5_ver.jpg',np.hstack(ims))
