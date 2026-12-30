exec(open('b4_ph_w.py').read().split("box=(180")[0])
p=fin(np.load('/tmp/b4_ph_c20.npy'),L)
sh(p,(180,90,500,330),4).save('v/b4_ph5.png')
