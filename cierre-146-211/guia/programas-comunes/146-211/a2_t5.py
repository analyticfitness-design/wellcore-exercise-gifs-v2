import sys
from a2_lib import *
from a2_fijo import carga
import pickle
P=carga('press-de-banca-declinado-con-mancuerna')
E=verde(leer('g/extension-de-triceps-con-mancuerna-en-banco-declinado.webp')[0]);o=[]
for f in E[14:26]:
    p=a560(orilla.orilla(f.copy()));z=np.zeros((752,560,4),np.float32);h=min(752,p.shape[0]);z[:h]=p[:h];o.append(z)
pickle.dump((P,o),open('/tmp/a2_163.pkl','wb'))
def g(z,x0,y0,x1,y1,e,s=10):
    b=np.zeros_like(z);b[...]=(150,200,150,255);q=cv2.resize(sobre(z,b)[y0:y1,x0:x1,:3],None,fx=e,fy=e,interpolation=cv2.INTER_CUBIC).clip(0,255).astype(np.uint8).copy()
    for x in range(x0-x0%-s,x1,s):
        q[:,int((x-x0)*e)]=(200,60,60) if x%50==0 else (80,80,150)
        if x%50==0:cv2.putText(q,str(x),(int((x-x0)*e),10),0,.35,(0,0,0))
    for y in range(y0-y0%-s,y1,s):
        q[int((y-y0)*e)]=(200,60,60) if y%50==0 else(80,80,150)
        if y%50==0:cv2.putText(q,str(y),(0,int((y-y0)*e)),0,.35,(0,0,0))
    return q
if __name__=='__main__':
    im=lambda n,q:cv2.imwrite(n,q[...,::-1])
    im('va2/k1.jpg',np.vstack([np.hstack([g(P[i],100,60,480,420,1.7,20) for i in a]) for a in((0,2,4),(6,8,11))]))
    im('va2/k2.jpg',np.hstack([g(o[k],240,10,450,240,3.) for k in (4,8)]))
    im('va2/k3.jpg',g(P[16],100,240,520,480,3.4))
    print([round(float(np.abs(P[i][280:400,150:240]-P[16][280:400,150:240]).mean()),1) for i in range(0,17,2)])
