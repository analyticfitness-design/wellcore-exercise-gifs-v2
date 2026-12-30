from a1_base import *
from PIL import Image,ImageDraw
A=carga('fondos-de-triceps-mujer');B=carga('extension-de-piernas-en-maquina-mujer',[0])
print(len(A))
def v(a):
    q=Image.new('RGBA',(560,752),(120,190,120,255));q.alpha_composite(Image.fromarray(a));d=ImageDraw.Draw(q)
    for x in range(0,560,40):d.line([(x,0),(x,752)],fill=(0,0,90,255));d.text((x+2,2),str(x),fill=(0,0,0))
    for y in range(0,752,40):d.line([(0,y),(560,y)],fill=(0,0,90,255));d.text((2,y+2),str(y),fill=(0,0,0))
    return q.convert('RGB')
S=[v(A[i]) for i in (0,8,16,24)]+[v(B[0])]
G=Image.new('RGB',(560*5,752))
for j,q in enumerate(S):G.paste(q,(560*j,0))
G.save('v/b1_155s.jpg',quality=92)
