from a1_mun import *
from PIL import Image
L=capas(147)
def sh(z,n):
    im=Image.fromarray(des(z));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);bg.crop((220,260,500,460)).resize((840,600),3).convert('RGB').save(n)
sh(L['B'],'v/b4_mB.png');sh(L['p']*L['A'][...,None],'v/b4_mA.png');sh(L['p']*L['fo'][...,None],'v/b4_mF.png')
g=Image.new('RGB',(2520,600))
for j,n in enumerate(['v/b4_mB.png','v/b4_mA.png','v/b4_mF.png']):g.paste(Image.open(n),(j*840,0))
g.save('v/b4_mL.png')
