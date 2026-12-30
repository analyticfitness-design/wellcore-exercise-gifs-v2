# cerca2.py salida ruta x0 y0 x1 y1 cuadros... : recorte ampliado, oscuro / claro / magenta
import sys;from PIL import Image
o,r,*z=sys.argv[1:];x0,y0,x1,y1,*L=map(int,z);im=Image.open(r);k=im.width/560;R=[];s=min(5,640/(x1-x0))
for j,f in enumerate(L):
    im.seek(f%im.n_frames);x=im.convert('RGBA').crop([int(v*k) for v in(x0,y0,x1,y1)]).resize((int((x1-x0)*s),int((y1-y0)*s)),Image.LANCZOS);b=Image.new('RGBA',x.size,[(20,20,22,255),(240,240,240,255),(255,0,255,255)][j%3]);b.alpha_composite(x);R.append(b.convert('RGB'))
C=min(3,len(R));G=Image.new('RGB',(R[0].width*C,R[0].height*-(-len(R)//C)))
for i,q in enumerate(R):G.paste(q,(i%C*q.width,i//C*q.height))
G.save(o,quality=90)
