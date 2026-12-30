import sys,numpy as np
from PIL import Image
sys.argv=['x','h']
exec(open('b5_205.py').read().split("if __name__")[0])
c,k=prepara('h');cu=k['cuerpo']
def vista(p):
    x=Image.fromarray(des(p) if p.dtype!=np.uint8 else p).convert('RGBA').crop((360,310,500,450)).resize((720,720),0)
    bg=Image.new('RGBA',x.size,(235,235,235,255));bg.alpha_composite(x);return bg.convert('RGB')
G=Image.new('RGB',(1440,720));G.paste(vista(cu),(0,0))
exec(open('c4_libro.py').read().split("def frente")[0].split("exec(open('b5_205.py').read().split(\"if __name__\")[0])")[1])
G.paste(vista(np.dstack([FR if False else cu[...,i] for i in range(4)]).astype(np.float32)),(720,0))
G.save('v/c4_cuerpo.jpg',quality=95)
print(cu.dtype,cu.shape)
