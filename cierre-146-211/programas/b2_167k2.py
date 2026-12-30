from PIL import Image,ImageDraw
from b2_167b import cuadro
I=[0,3,5,24,9,12,16]
o=Image.new('RGBA',(900*4,900*2),(150,200,150,255))
for k,i in enumerate(I):
    c=Image.new('RGBA',(300,300),(150,200,150,255));c.alpha_composite(Image.fromarray(cuadro(i)).crop((260,60,560,360)))
    c=c.resize((900,900),3);d=ImageDraw.Draw(c)
    for v in range(260,560,20):
        d.text(((v-260)*3,2),str(v),fill='black');d.line([((v-260)*3,14),((v-260)*3,24)],fill='black')
    for v in range(80,360,20):
        d.text((2,(v-60)*3-5),str(v),fill='black');d.line([(20,(v-60)*3),(28,(v-60)*3)],fill='black')
    d.text((400,870),'f%d'%i,fill='black')
    o.alpha_composite(c,((k%4)*900,(k//4)*900))
o.convert('RGB').resize((1800,900)).save('v/b2_k2.jpg',quality=93)
o.crop((0,0,1800,900)).convert('RGB').save('v/b2_k2a.jpg',quality=93)
o.crop((1800,0,3600,900)).convert('RGB').save('v/b2_k2b.jpg',quality=93)
