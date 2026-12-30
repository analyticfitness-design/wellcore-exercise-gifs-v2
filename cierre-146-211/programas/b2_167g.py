from PIL import Image,ImageDraw
from b2_167b import cuadro
S=[]
for i in (0,3,5,24,9,12,16):
    q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(cuadro(i)))
    q=q.crop((150,50,510,350)).resize((720,600),3);d=ImageDraw.Draw(q,'RGBA')
    for v in range(160,510,20):
        X=(v-150)*2;d.line([(X,0),(X,600)],fill=(0,0,255,50));d.text((X+1,2),str(v),fill=(0,0,0))
    for v in range(60,350,20):
        Y=(v-50)*2;d.line([(0,Y),(720,Y)],fill=(0,0,255,50));d.text((1,Y+1),str(v),fill=(0,0,0))
    d.text((300,580),'f%d'%i,fill=(0,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(2900,1210))
for k,q in enumerate(S):G.paste(q,(k%4*726,k//4*606))
G.save('v/b2_g.jpg',quality=92)
