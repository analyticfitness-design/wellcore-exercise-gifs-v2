import numpy as np
from PIL import Image,ImageDraw
def g(a,box,z=2,bg=(255,255,255)):
    im=Image.fromarray(np.array(a));x0,y0,x1,y1=box
    im=im.crop(box).resize(((x1-x0)*z,(y1-y0)*z),3);S=Image.new('RGB',im.size,bg);S.paste(im,(0,0),im);d=ImageDraw.Draw(S)
    for x in range((x0+19)//20*20,x1,20):
        d.line([((x-x0)*z,0),((x-x0)*z,S.height)],fill=(0,120,255) if x%100==0 else (190,215,240))
        if x%40==0:d.text(((x-x0)*z+2,1),str(x),fill='red')
    for y in range((y0+19)//20*20,y1,20):
        d.line([(0,(y-y0)*z),(S.width,(y-y0)*z)],fill=(0,120,255) if y%100==0 else (190,215,240))
        if y%40==0:d.text((1,(y-y0)*z+1),str(y),fill='red')
    return S
if __name__=='__main__':
    h=np.load('../chk/h.npy',mmap_mode='r');m=np.load('../chk/m.npy',mmap_mode='r')
    A=g(h[21],(260,120,560,540));B=g(m[33],(260,120,560,540));S=Image.new('RGB',(1220,840));S.paste(A,(0,0));S.paste(B,(620,0));S.save('c.png')
