import sys,numpy as np,cv2
from PIL import Image,ImageDraw
slug,fr,x0,y0,x1,y1,z,out=sys.argv[1],int(sys.argv[2]),*map(int,sys.argv[3:8]),sys.argv[8]
a=Image.open(f'g/{slug}.webp');a.seek(fr);a=a.convert('RGBA').resize((560,752),Image.LANCZOS)
o=Image.new('RGBA',(560,752),(120,190,120,255));o.alpha_composite(a)
o=o.crop((x0,y0,x1,y1)).resize(((x1-x0)*z,(y1-y0)*z),Image.BICUBIC)
d=ImageDraw.Draw(o)
for x in range((x0//10+1)*10,x1,10):
    X=(x-x0)*z;d.line([(X,0),(X,o.size[1])],fill=(0,0,255,90) if x%50 else (255,0,0,150));d.text((X+1,1),str(x),fill=(0,0,0,255))
for y in range((y0//10+1)*10,y1,10):
    Y=(y-y0)*z;d.line([(0,Y),(o.size[0],Y)],fill=(0,0,255,90) if y%50 else (255,0,0,150));d.text((1,Y+1),str(y),fill=(0,0,0,255))
o.convert('RGB').save(out)
