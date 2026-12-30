from a2_smith import *
o=[]
for i in (1,2):
    z,m=persona(i);b=np.zeros((H,W,4),np.float32);b[...]=(150,200,150,255);g=sobre(m,sobre(z,b))[220:470,200:400,:3];g=cv2.resize(g,None,fx=3.2,fy=3.2,interpolation=cv2.INTER_CUBIC).clip(0,255).copy();o.append(g)
cv2.imwrite('va2/k1.jpg',np.hstack(o)[...,::-1].astype(np.uint8))
