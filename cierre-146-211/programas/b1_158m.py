import sys;sys.argv=['x']
exec(open('/home/user/w/a2_smithm.py').read().split("if __name__=='__main__':")[0])
from PIL import Image
m=maquina();np.save('v/b1_158_maq.npy',m)
q=Image.new('RGBA',(560,752),(255,0,255,255));q.alpha_composite(Image.fromarray(des(m)).transpose(Image.FLIP_LEFT_RIGHT));q.convert('RGB').save('v/b1_158m.jpg')
