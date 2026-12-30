import b5_196 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara(sys.argv[1])
ims=[]
for n,u in enumerate((0,.55,1)):
    o=fin(m.cuadro(c,k,u,.3+.7*u,0),c['suelo']-30)
    o=np.asarray(o).astype(float)
    ey=[(240,200,380,340),(240,150,380,290),(240,120,380,260)][n]
    b5_vz.amplia(o,[ey],f'v/b5_e{n}.jpg',600);ims.append(cv2.imread(f'v/b5_e{n}.jpg'))
cv2.imwrite('v/b5_ver.jpg',np.hstack(ims))
