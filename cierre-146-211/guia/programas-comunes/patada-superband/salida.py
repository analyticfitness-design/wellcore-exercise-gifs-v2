import numpy as np,subprocess;from PIL import Image,ImageDraw,ImageFont
D='/mnt/project-files/ejercicios-animados/muestra-patada-superband/';A={}
for s,n in (('h',''),('m','-mujer')):
    a=np.load(s+'out.npy');A[s]=a;f=[Image.fromarray(x) for x in a];d=[42,42,41]*32
    f[0].save(f'{D}patada-en-cuadrupedia-con-superband{n}.webp',save_all=True,append_images=f[1:],duration=d,loop=0,quality=86,method=4,minimize_size=False)
G=ImageFont.truetype('../aud/r/g.ttf',36);T=ImageFont.truetype('../aud/r/f.ttf',32)
W,H=1080,1350;p=subprocess.Popen(f'ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r 24 -i - -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart {D}patada-superband.mp4'.split(),stdin=subprocess.PIPE)
B=Image.new('RGB',(W,H),(238,236,232));d=ImageDraw.Draw(B);d.text((60,60),'Patada en cuadrupedia',font=G,fill=(20,20,20));d.text((60,108),'Con superband. Dann y Silvia.',font=T,fill=(90,90,90))
for k in range(288):
    s=B.copy()
    for j,g in enumerate('hm'):
        im=Image.fromarray(A[g][k%96]).crop((0,220,560,520)).resize((1008,540),Image.LANCZOS);s.paste(im,(36,190+j*570),im)
    p.stdin.write(s.tobytes())
    if k==38:s.save(D+'patada-superband.jpg',quality=90)
p.stdin.close();p.wait()
