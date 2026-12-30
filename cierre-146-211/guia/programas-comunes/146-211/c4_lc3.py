import sys,numpy as np
from PIL import Image
sys.argv=['x','h']
src=open('c4_libro.py').read().split("if foto:\n    for j")[0].replace("foto=len(sys.argv)>1","foto=True")
exec(src)
r=float(suav(135/165.))
def vista(p):
    x=Image.fromarray(des(p.clip(0,255).astype(np.float32))).convert('RGBA').crop((340,430,390,475)).resize((500,450),0)
    bg=Image.new('RGBA',x.size,(150,200,150,255));bg.alpha_composite(x);return bg.convert('RGB')
t=rueda(k['cuerpo'],r)
pechos=sum(poli(P,2.6) for P in PECS);lado=sum(poli(P,3.2) for P in c['rojos'])
t2=enciende(t,np.clip(lado*(1-r)+pechos*r,0,1),k['fib'],.8,.85-.25*r)
G=Image.new('RGB',(1500,450))
for i,p in enumerate((k['cuerpo'],t,t2)):G.paste(vista(p),(500*i,0))
G.save('v/c4_dot.png')
J=np.array(c['J'],float);dJ=donde(J,r)-J
arr=mov(brazo(c,k,135),tuple(dJ))
bola=rota(HOMBRO,HC,0,tuple(J+dJ+np.array((0.,-1.))-HC))*suav((r-.35)/.5)
def v2(p):
    x=Image.fromarray(des(p.clip(0,255).astype(np.float32))).convert('RGBA').crop((370,390,480,500)).resize((550,550),0)
    bg=Image.new('RGBA',x.size,(150,200,150,255));bg.alpha_composite(x);return bg.convert('RGB')
G=Image.new('RGB',(1650,550))
for i,p in enumerate((arr,bola,sobre(arr,bola.astype(np.float32)))):G.paste(v2(p),(550*i,0))
G.save('v/c4_dot.png');print(J,dJ,J+dJ)
