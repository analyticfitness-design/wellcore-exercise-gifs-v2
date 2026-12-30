from a2_smith import *
import pickle
o=[]
Zs={i:persona(i) for i in(2,5,7,9,11,13)};pickle.dump(Zs,open('/tmp/a2_p2.pkl','wb'))
for i in(2,7,9,11,13):
    z,m=Zs[i];b=np.zeros((H,W,4),np.float32);b[...]=(150,200,150,255);g=sobre(m,sobre(z,b))[360:480,200:330,:3];g=cv2.resize(g,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC).clip(0,255).copy()
    for k in range(0,130,10):g[:, int(k*5)]=(60,60,255) if k%50==0 else (90,90,160)
    for k in range(0,120,10):g[int(k*5)]=(60,60,255) if k%50==40 else(90,90,160)
    o.append(g)
o.append(o[0]*0)
cv2.imwrite('va2/k1.jpg',np.vstack([np.hstack(o[:3]),np.hstack(o[3:])])[...,::-1].astype(np.uint8))
