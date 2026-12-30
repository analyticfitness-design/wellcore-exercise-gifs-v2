import sys,numpy as np
from PIL import Image
sys.argv=['x','h']
src=open('c4_libro.py').read().split("c,k=prepara('h');n=120")[0]
src=src.replace("foto=len(sys.argv)>1","foto=True")
exec(src)
c,k=prepara('h');cu=(k['cuerpo']*(1-poli([(396,296),(424,296),(424,350),(419,366),(414,370),(396,370)],.6))[...,None]).astype(np.float32);phi=135;r=float(suav(phi/165.))
def vista(p):
    x=Image.fromarray(des(p.clip(0,255).astype(np.float32))).convert('RGBA').crop((390,330,470,430)).resize((576,720),0)
    bg=Image.new('RGBA',x.size,(150,200,150,255));bg.alpha_composite(x);return bg.convert('RGB')
t=rueda(cu,r)
mc=poli(CAB,1.2)[...,None];cab=cu*mc
pechos=sum(poli(P,2.6) for P in PECS);lado=sum(poli(P,3.2) for P in c['rojos'])
t2=enciende(t,np.clip(lado*(1-r)+pechos*r,0,1),k['fib'],.8,.85-.25*r)
G=Image.new('RGB',(576*5,720))
for i,p in enumerate((cu,t,t2,cab,brazo(c,k,phi))):G.paste(vista(p),(576*i,0))
Image.fromarray(FR.clip(0,255).astype(np.uint8)[360:500,330:450]).resize((720,840),0).save('v/c4_fr_tex.jpg')
G.save('v/c4_cuerpo.jpg',quality=95)
