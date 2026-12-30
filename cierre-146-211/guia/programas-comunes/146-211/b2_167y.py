from PIL import Image
from b2_167b import cuadro
o=Image.new('RGBA',(560,752),(150,200,150,255));o.alpha_composite(Image.fromarray(cuadro(0)))
o.crop((100,560,360,740)).resize((1040,720),3).convert('RGB').save('v/b2_y.jpg')
