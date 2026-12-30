import sys
exec(open('c4_libro.py').read().replace("c,k=prepara('h');n=120","c,k=prepara('h');n=120\nif False:").split("if foto:\n    for j,p")[0].replace("if False:","") )
from PIL import Image,ImageDraw
P=[(232,140),(268,140),(276,158),(298,166),(316,172),(322,188),(312,205),(305,230),(298,260),(293,290),(294,314),(216,320),(214,290),(213,260),(206,230),(199,212),(196,190),(194,176),(202,165),(226,160),(236,150)]
f=carga('circulos-de-hombros-y-brazos',22)
M=np.float32([[0,-.885,430+.885*160],[.75,0,420-.75*250]])
p=pre(f).astype(np.float32)*poli(P,.8)[...,None]
w=des(warp(p,M))
bg=Image.new('RGBA',(560,752),(150,200,150,255));bg.alpha_composite(Image.fromarray(w))
bg2=Image.fromarray(FR.clip(0,255).astype(np.uint8)).convert('RGBA')
G=Image.new('RGBA',(1440,640))
for i,z in enumerate((bg,bg2)):G.paste(z.crop((280,340,460,500)).resize((720,640),3),(720*i,0))
G.convert('RGB').save('v/c4_frdbg.jpg',quality=93)
