from PIL import Image,ImageDraw
from b2_167b import cuadro
I=[0,3,5,24,9,12,16]
o=Image.new('RGBA',(360*3*4,360*3*2),(150,200,150,255));d=ImageDraw.Draw(o)
for k,i in enumerate(I):
    c=Image.new('RGBA',(360,360),(150,200,150,255));c.alpha_composite(Image.fromarray(cuadro(i)).crop((100,40,460,400)))
    c=c.resize((1080,1080),3);dc=ImageDraw.Draw(c)
    for v in range(120,460,20):
        dc.text(((v-100)*3,2),str(v),fill='black');dc.line([((v-100)*3,14),((v-100)*3,22)],fill='black')
    for v in range(60,400,20):dc.text((2,(v-40)*3),str(v),fill='black')
    dc.text((20,1050),'f%d'%i,fill='black')
    o.alpha_composite(c,((k%4)*1080,(k//4)*1080))
o.crop((0,0,4320,2160)).resize((1920,960),1).convert('RGB').save('v/b2_k.jpg',quality=92)
for k,i in enumerate(I):
    o.crop(((k%4)*1080,(k//4)*1080,(k%4+1)*1080,(k//4+1)*1080)).convert('RGB').save('v/b2_k%d.jpg'%i,quality=92)
