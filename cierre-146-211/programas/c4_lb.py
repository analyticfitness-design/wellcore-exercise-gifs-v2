import sys
sys.argv=['x','h']
exec(open('b5_205.py').read().split("if __name__")[0])
from PIL import Image,ImageDraw
c,k=prepara('h')
f=carga(c['s'],0)
def big(p):
    d=des(p.astype(np.float32)) if p.dtype!=np.uint8 else p
    x=Image.fromarray(d);bg=Image.new('RGBA',x.size,(150,200,150,255));bg.alpha_composite(x)
    z=bg.crop((340,320,480,470)).resize((560,600),3);dr=ImageDraw.Draw(z)
    for v in range(340,480,10):dr.line([((v-340)*4,0),((v-340)*4,600)],fill=(0,0,255) if v%50 else (255,0,0));dr.text(((v-340)*4+1,1),str(v),fill=(0,0,0))
    for v in range(320,470,10):dr.line([(0,(v-320)*4),(560,(v-320)*4)],fill=(0,0,255));dr.text((1,(v-320)*4),str(v),fill=(0,0,0))
    return z
L=[big(f),big(k['cuerpo']),big(sobre(k['mano'],k['resto']))]
G=Image.new('RGB',(560*3,600))
for i,z in enumerate(L):G.paste(z,(i*560,0))
G.save('v/c4_lb.jpg',quality=92)
