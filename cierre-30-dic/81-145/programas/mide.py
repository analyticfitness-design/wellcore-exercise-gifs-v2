from comun import *
P=[np.load(f'prep/101-mujer-{i}.npy') for i in range(1,6)]
g=[(p[...,:3].mean(-1)+(255-p[...,3])).astype(np.float32) for p in P]
# zona de cada disco en la postura 3 (se mira y se busca en las demas)
def busca(box):
    x0,y0,x1,y1=box; t=g[2][y0:y1,x0:x1]; out=[]
    for i in range(5):
        r=cv2.matchTemplate(g[i][max(0,y0-130):y1+130,max(0,x0-25):x1+25].astype(np.float32),t,cv2.TM_CCOEFF_NORMED)
        _,v,_,l=cv2.minMaxLoc(r); out.append((l[0]+max(0,x0-25)-x0,l[1]+max(0,y0-130)-y0,round(float(v),2)))
    return out
import sys
for b in sys.argv[1:]:
    print(b,busca(tuple(map(int,b.split(',')))))
c=Image.fromarray(sobre(des(P[2]))[190:380,0:560]).resize((1680,570),Image.LANCZOS)
from PIL import ImageDraw
d=ImageDraw.Draw(c)
for x in range(0,560,20): d.line([(x*3,0),(x*3,10)],fill=(0,90,255)); d.text((x*3-6,12),str(x),fill=(0,60,200))
for y in range(200,380,20): d.line([(0,(y-190)*3),(10,(y-190)*3)],fill=(0,90,255)); d.text((12,(y-190)*3-5),str(y),fill=(0,60,200))
c.save('prep/barra3.png')
