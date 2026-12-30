from b4_ph_r import *
R=[]
for r in (0,.3,.6,1.):
    im=Image.fromarray(final(pinta(r)));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);R.append(bg.crop((250,130,460,340)).resize((630,630),3).convert('RGB'))
g=Image.new('RGB',(2520,630))
for j,x in enumerate(R):g.paste(x,(630*j,0))
g.save('v/b4_ph7.png')
