import sys;sys.path.insert(0,'.')
import b5_208 as m,b5_vz,json,numpy as np,cv2
from b5_com import *
c=m.CFG['m'];M=json.load(open(f"v/b5_208_{c['s']}.json"))
g=m.brazos_rigidos(c,M,m.destino(c,0))
f=pre(carga(c['s'],4)).astype(np.float32);quit=np.clip(sum(poli(p,.8) for p in m.QUITA),0,1)
b5_vz.amplia(des(f*(1-quit)[...,None]),[(200,170,290,260)],'v/b5_d1.jpg',540)
b5_vz.amplia(des(g),[(200,170,290,260)],'v/b5_d2.jpg',540)
cv2.imwrite('v/b5_ver.jpg',np.hstack([cv2.imread('v/b5_d1.jpg'),cv2.imread('v/b5_d2.jpg')]))
