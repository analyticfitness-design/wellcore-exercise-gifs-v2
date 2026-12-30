import sys
from PIL import Image
r,c,ini,fin,pas=sys.argv[1],eval(sys.argv[2]),*map(int,sys.argv[3:6]);im=Image.open(r);L=list(range(ini,fin,pas));k=400/(c[2]-c[0]);h=int((c[3]-c[1])*k);G=Image.new('RGB',(2000,-(-len(L)//5)*h))
for n,i in enumerate(L):
    im.seek(i%im.n_frames);q=Image.new('RGBA',(400,h),(24,24,26,255) if n%2 else (225,225,225,255));q.alpha_composite(im.convert('RGBA').crop(c).resize((400,h),3));G.paste(q.convert('RGB'),(n%5*400,n//5*h))
G.save(sys.argv[6])
