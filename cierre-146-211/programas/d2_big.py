import sys;from PIL import Image
# salida ruta:cuadro:fondo ...  (d=oscuro, c=claro, m=magenta)
S=[]
for a in sys.argv[2:]:
    r,f,b=a.split(':');im=Image.open(r);im.seek(int(f));x=im.convert('RGBA');q=Image.new('RGBA',x.size,{'d':(22,22,24,255),'c':(240,238,232,255),'m':(255,0,255,255)}[b]);q.alpha_composite(x);S.append(q.convert('RGB'))
G=Image.new('RGB',(560*len(S),752))
for i,q in enumerate(S):G.paste(q,(560*i,0))
G.save(sys.argv[1],quality=92)
