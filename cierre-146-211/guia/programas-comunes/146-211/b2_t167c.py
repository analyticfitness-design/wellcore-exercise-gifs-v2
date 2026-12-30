import sys,numpy as np,cv2
from PIL import Image
from reparar import leer
F,D=leer('g/crunch-sentado-en-maquina-mujer.webp')
idx=[0,8,12,16,24]
o=Image.new('RGBA',(360*5,360),(150,200,150,255))
for k,i in enumerate(idx):o.alpha_composite(Image.fromarray(F[i][360:720,100:460]),(360*k,0))
for k in range(5):
    for y in (400,440,480,560,640):
        cv2_=None
from PIL import ImageDraw
d=ImageDraw.Draw(o)
for k in range(5):
    for y in range(400,720,40):
        d.line([(360*k,y-360),(360*k+12,y-360)],fill=(0,0,200,255));d.text((360*k+14,y-366),str(y),fill=(0,0,200,255))
    for x in range(150,460,50):
        d.line([(360*k+x-100,0),(360*k+x-100,10)],fill=(0,0,200,255));d.text((360*k+x-108,12),str(x),fill=(0,0,200,255))
o.convert('RGB').resize((o.width*3//2,o.height*3//2),3).save('v/b2_t167c.jpg',quality=92)
