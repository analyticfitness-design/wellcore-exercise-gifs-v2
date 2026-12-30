exec(open('a3_piernas.py').read().split("if __name__")[0])
from PIL import Image
out=[]
for q,T in (('h',(.88,62,170)),('m',(.84,80,160))):
    cu,mu,pi,K=capas(q,T)
    for z in (cu,):
        im=Image.fromarray(des(z));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);out.append(bg.crop((200,350,560,600)).resize((1080,750),3).convert('RGB'))
g=Image.new('RGB',(2160,750))
for j,x in enumerate(out):g.paste(x,(1080*j,0))
g.save('v/b4_bc0.png')
