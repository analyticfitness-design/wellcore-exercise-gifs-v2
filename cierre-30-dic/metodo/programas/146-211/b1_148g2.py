from a1_base import *
from PIL import Image,ImageDraw
F=carga('curl-biceps-con-barra-mujer')
G=Image.new('RGB',(1680*2,1500))
for j,i in enumerate((0,12)):
    x=Image.fromarray(F[i]).crop((0,0,560,500)).resize((1680,1500),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
    for v in range(0,561,20):d.line([(v*3,0),(v*3,1500)],fill=(0,0,0,80));d.text((v*3+2,2),str(v),fill=(0,0,0))
    for v in range(0,500,20):d.line([(0,v*3),(1680,v*3)],fill=(0,0,0,80));d.text((2,v*3+2),str(v),fill=(0,0,0))
    G.paste(q.convert('RGB'),(1680*j,0))
G.save('v/b1_148g2.jpg',quality=92)
