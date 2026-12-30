import numpy as np,cv2,json
from PIL import Image
from reparar import leer
F,D=leer('r81/fondos-de-pecho-con-lastre.webp')
def g(a):
    al=a[...,3:]/255.;return cv2.cvtColor((a[...,:3]*al+np.array([255,0,255])*(1-al)).astype(np.uint8),cv2.COLOR_RGB2GRAY)
G=[g(a) for a in F]
T=G[0][700:842,395:505];P=[]
for i in range(len(F)):
    R=G[i][560:1040,340:600];r=cv2.matchTemplate(R,T,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r)
    P.append((340+l[0]-395+433,560+l[1]-700+746,round(float(v),2)))
json.dump(P,open('p97.json','w'))
for i in range(0,49,2): print(i,P[i],end='; ')
