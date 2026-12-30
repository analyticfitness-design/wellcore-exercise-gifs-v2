import sys,numpy as np
from PIL import Image,ImageDraw
sys.argv=['x','m','foto','0']
src=open('c4_nino.py').read().split("n=108\n")[0]
exec(src)
G=Image.new('RGBA',(2*900,900),(150,200,150,255))
for k,im in enumerate((TOR,BAJO)):
    x=Image.fromarray(des(im)).crop((150,250,450,550)).resize((900,900),3)
    d=ImageDraw.Draw(x)
    for v in range(160,450,20):
        d.text(((v-150)*3,2),str(v),fill=(0,0,0,255))
    for v in range(260,550,20):
        d.text((2,(v-250)*3),str(v),fill=(0,0,0,255))
    G.alpha_composite(x,(900*k,0))
G.save('v/c4_tor.png')
