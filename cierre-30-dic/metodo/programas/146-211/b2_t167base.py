from b2_167b import *
from PIL import Image
for n,p in (('s',F[0]),('b',B)):
    o=Image.new('RGBA',(560,252),(150,200,150,255));o.alpha_composite(Image.fromarray(p[460:712]));o.resize((1120,504),3).convert('RGB').save('v/b2_t167base_%s.jpg'%n)
o=Image.new('RGB',(1120,1010),(0,0,0));o.paste(Image.open('v/b2_t167base_s.jpg'),(0,0));o.paste(Image.open('v/b2_t167base_b.jpg'),(0,506));o.save('v/b2_t167base.jpg')
im=F[0][460:712,:,3];Image.fromarray(im).resize((1120,504)).save('v/b2_t167base_a.jpg')
