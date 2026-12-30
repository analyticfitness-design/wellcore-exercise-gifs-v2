exec(open('c4_pase.py').read().split("from PIL import Image\nif __name__")[0])
for q in 'mh':
    c=CFG[q];M=json.load(open(f"v/b5_208_{c['s']}.json"));H_=manos_fuente(c,M)
    for h in H_:
        al=h['t'][...,3]
        print(q,'w',round(h['w'],1),'sC',round(h['sC'],1),'a',h['a'].round(2),'C',h['C'])
        for t in (0,6,12,18,24,30,40,50):
            r=corrida(al,(h['O']+h['a']*t).astype(np.float32),h['n'].astype(np.float32))
            print('   t',t,r)
