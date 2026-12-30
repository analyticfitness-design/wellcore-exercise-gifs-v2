import sys,numpy as np,cv2
from PIL import Image,ImageDraw
import b2_182 as T
from pose import des
B=T.cuerpos('h');np.save('v/b2_B182.npy',np.stack(B))
S=[]
for k in range(7):
    im=Image.fromarray(des(B[k]));q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(im)
    q=q.crop((110,140,360,390)).resize((750,750),3);d=ImageDraw.Draw(q,'RGBA')
    for v in range(120,360,20):
        X=(v-110)*3;d.line([(X,0),(X,750)],fill=(0,0,255,60));d.text((X+2,2),str(v),fill=(0,0,0))
    for v in range(160,390,20):
        Y=(v-140)*3;d.line([(0,Y),(750,Y)],fill=(0,0,255,60));d.text((2,Y+2),str(v),fill=(0,0,0))
    d.text((300,730),'k%d'%k,fill=(0,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(3040,1506))
for k,q in enumerate(S):G.paste(q,(k%4*760,k//4*756))
G.save('v/b2_g.jpg',quality=92)
