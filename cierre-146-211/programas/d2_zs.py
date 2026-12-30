import sys
from PIL import Image
from reparar import leer
# out archivo cuadro_a cuadro_b
F,_=leer(sys.argv[2])
def crop(i,box,z=4,bg=(225,222,215,255)):
    x=Image.fromarray(F[i]).convert('RGBA');q=Image.new('RGBA',x.size,bg);q.alpha_composite(x)
    c=q.crop(box);return c.resize((c.width*z,c.height*z),Image.LANCZOS).convert('RGB')
g=Image.new('RGB',(1610,640),(255,0,255))
g.paste(crop(int(sys.argv[3]),(320,380,520,540)),(0,0));g.paste(crop(int(sys.argv[4]),(320,380,520,540),bg=(26,26,28,255)),(810,0));g.save(sys.argv[1])
