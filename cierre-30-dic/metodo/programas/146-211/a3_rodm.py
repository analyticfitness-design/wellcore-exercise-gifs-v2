import sys,inspect,a3_180,a3_susp
# mismo pie del TRX, con la banda del empeine mas corta: no sobresale por delante del tobillo
s=inspect.getsource(a3_susp.pie).replace('n*L*.25','n*L*.13').replace('n*L*.20','n*L*.12');exec(s,a3_180.__dict__)
a3_180.hacer('m',len(sys.argv)>1,'rodillas-al-pecho-en-trx-mujer',(.82,10,140),[(0,(6,14,-66,-4,-16)),(.45,(6,4,-20,-24,-3)),(1,(-10,-8,20,-22,6))],(400,-900),(-24,4),32,(375,434))
