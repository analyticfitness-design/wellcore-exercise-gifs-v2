from b4_ph import *
from PIL import Image
G,L=prep()
def sh(z,n=None):
    im=Image.fromarray(des(z));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);return bg.crop((180,150,460,500)).resize((840,1050),3).convert('RGB')
J=[0,2,4,12,14,16]
g=Image.new('RGB',(840*3,2100))
for k,i in enumerate(J):
    x=sh(fin(G[i],L))
    from PIL import ImageDraw
    d=ImageDraw.Draw(x)
    for gx in range(200,460,20):d.line([((gx-180)*3,0),((gx-180)*3,10)],fill=(0,0,0));d.text(((gx-180)*3-9,12),str(gx),fill=(0,0,0))
    for gy in range(160,500,20):d.line([(0,(gy-150)*3),(10,(gy-150)*3)],fill=(0,0,0));d.text((12,(gy-150)*3-5),str(gy),fill=(0,0,0))
    d.text((400,30),f'i{i}',fill=(0,0,0));g.paste(x,((k%3)*840,(k//3)*1050))
g.save('v/b4_ph2.png')
