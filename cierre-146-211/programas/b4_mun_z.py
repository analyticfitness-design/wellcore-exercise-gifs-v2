from b4_mun import *
R=[]
for q in (0,.5,1):
    im=Image.fromarray(final(pinta2(q)));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);R.append(bg.crop((270,320,450,440)).resize((900,600),3).convert('RGB'))
g=Image.new('RGB',(2700,600))
for j,x in enumerate(R):g.paste(x,(900*j,0))
g.save('v/b4_mun_z.png')
