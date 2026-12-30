import b5_205 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
q=sys.argv[1];c,k=m.prepara(q)
ims=[]
for n,p in enumerate((0,90,176)):
    o=m.cuadro(c,k,p,1.0,0).astype(float)
    b5_vz.amplia(o,[(240,330,440,450)],f'v/b5_e{n}.jpg',480);ims.append(cv2.imread(f'v/b5_e{n}.jpg'))
cv2.imwrite('v/b5_ver.jpg',np.vstack(ims))
