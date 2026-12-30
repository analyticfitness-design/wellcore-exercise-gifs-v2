from a1_base import *
from PIL import Image
from PIL import ImageDraw
def pinta(im,x0,y0,x1,y1,s):
    bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im)
    c=bg.crop((x0,y0,x1,y1)).resize(((x1-x0)*s,(y1-y0)*s),3).convert('RGB');d=ImageDraw.Draw(c)
    for x in range(x0-x0%10+10,x1,10): d.line([((x-x0)*s,0),((x-x0)*s,8)],fill=(0,0,0));d.text(((x-x0)*s-8,9),str(x),fill=(0,0,0))
    for y in range(y0-y0%10+10,y1,10): d.line([(0,(y-y0)*s),(8,(y-y0)*s)],fill=(0,0,0));d.text((10,(y-y0)*s-5),str(y),fill=(0,0,0))
    return c
A=pinta(Image.fromarray(carga('curl-de-muneca-inverso-con-barra',[1])[0]),260,300,500,450,5)
B=pinta(Image.fromarray(carga('elevacion-de-talones-sentado',[0])[0]),250,200,370,300,8)
Image.fromarray(np.array(A)).save('v/b4_mv0.png');B.save('v/b4_mv1.png')
