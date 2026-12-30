"""rejilla: a3_rej.py salida slug cuadro x0 y0 x1 y1 escala paso (coordenadas de 560)"""
import sys,cv2,numpy as np
from PIL import Image
o,s,i,*r=sys.argv[1:];x0,y0,x1,y1,k,p=map(int,r);im=Image.open(f'g/{s}.webp' if '/' not in s else s);im.seek(int(i));x=im.convert('RGBA');e=im.width/560
x=x.crop([int(v*e) for v in(x0,y0,x1,y1)]).resize(((x1-x0)*k,(y1-y0)*k),3);b=Image.new('RGBA',x.size,(255,0,255,255));b.alpha_composite(x);b=np.array(b.convert('RGB'))[...,::-1].copy();b=np.clip(b.astype(int)*13//10+18,0,255).astype(np.uint8)
for v in range(-(-x0//p)*p,x1,p):
    cv2.line(b,((v-x0)*k,0),((v-x0)*k,9999),(0,255,255) if v%(5*p)==0 else (90,170,90),1);cv2.putText(b,str(v),((v-x0)*k+2,10),0,.38,(255,255,0))
for v in range(-(-y0//p)*p,y1,p):
    cv2.line(b,(0,(v-y0)*k),(9999,(v-y0)*k),(0,255,255) if v%(5*p)==0 else (90,170,90),1);cv2.putText(b,str(v),(2,(v-y0)*k-2),0,.38,(255,255,0))
cv2.imwrite(o,b)
