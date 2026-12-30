# quita el rojo de hombros de la figura fuente y deja la piel
import sys,numpy as np,cv2
from PIL import Image
from reparar import tintar,rojez
from d3_lib import cargar
def sinrojo(f):
    z=[(60,250),(330,250),(330,470),(60,470)]
    o=tintar(f[None],{0:[z]})[0]
    return o
if __name__=='__main__':
    S=[]
    for s in ('flexion-en-pica','flexion-en-pica-mujer'):
        for i in (0,):
            f=cargar(s,i);S.append(f);S.append(sinrojo(f))
    G=Image.new('RGB',(560*4,752),(150,200,150))
    for k,f in enumerate(S):
        im=Image.fromarray(f);G.paste(im,(k*560,0),im)
    G.crop((0,150,2240,620)).save('v/d3_sr.jpg',quality=92)
