from a2_smith import *
Z=[persona(i) for i in (0,3,5,7,9,11,17)]
import pickle;pickle.dump(Z,open('/tmp/a2_pers.pkl','wb'))
o=[]
for z,m in Z:
    b=np.zeros((H,W,4),np.float32);b[...]=(150,200,150,255);g=sobre(z,b)[330:500,190:450,:3];g=cv2.resize(g,None,fx=2.5,fy=2.5,interpolation=cv2.INTER_CUBIC).clip(0,255)
    for k in range(0,260,20):g[:, int(k*2.5)]=(60,60,255) if k%100==10 else (90,90,160)
    for k in range(0,170,20):g[int(k*2.5)]=(60,60,255) if k%100==70 else(90,90,160)
    o.append(g)
o.append(o[0]*0)
S=np.vstack([np.hstack(o[:3]),np.hstack(o[3:6])]);cv2.imwrite('va2/k1.jpg',S[...,::-1]);cv2.imwrite('va2/k2.jpg',o[6][...,::-1])
