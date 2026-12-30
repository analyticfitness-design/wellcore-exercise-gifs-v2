import sys,numpy as np
from PIL import Image
q=sys.argv[1];sys.argv=['x',q,'foto','0']
src=open('c4_nino.py').read().split("n=108\n")[0]
exec(src)
Q=puntos(1.)
w=tps(BAJO,Q,S)
im=Image.fromarray(des(w)).crop((300,340,480,490))
bg=Image.new('RGBA',im.size,(150,200,150,255));bg.alpha_composite(im);bg=bg.resize((1080,900),3).convert('RGB')
from PIL import ImageDraw
d=ImageDraw.Draw(bg)
for k,(x,y) in enumerate(Q):
    x=(x-300)*6;y=(y-340)*6;d.ellipse((x-4,y-4,x+4,y+4),fill=(0,0,255));d.text((x+5,y),str(k),fill=(0,0,255))
bg.save('v/c4_bajo.png')
