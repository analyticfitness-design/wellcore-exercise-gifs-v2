from a2_t5 import g
from a2_silvia import *
import pickle
C={i:np.round(cuerpo(i)).astype(np.float32) for i in(0,4,8,16)};pickle.dump(C,open('/tmp/a2_sil.pkl','wb'))
im=lambda n,q:cv2.imwrite(n,q[...,::-1])
im('va2/k1.jpg',np.hstack([g(C[16],220,90,500,480,3.3),g(C[0],180,200,500,480,3.3)[:0] if 0 else g(C[0],220,90,500,480,3.3)]))
