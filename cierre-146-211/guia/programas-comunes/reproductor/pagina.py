"""Arma la ventana «Demostración» del reproductor con el CSS compilado de la app, sin tocarla."""
import sys
B='/home/user/wellcore-laravel/public/'
css=[f'assets/{x}' for x in('app-pVGjTLls.css','app-Cf3rVaD1.css','ReproductorEstudio-Cxxzsbd0.css','escenario-CcF0Du6R.css','medidor-dL5lNLMW.css')]
def html(src,oscuro=True,titulo='Remo TRX',etiqueta='',cabeza=''):
    return f'''<!doctype html><html lang="es" class="wc-tipo-ancha {'dark' if oscuro else ''}"><head><meta charset="utf-8"><base href="/build/">
<meta name="viewport" content="width=device-width,initial-scale=1">{''.join(f'<link rel="stylesheet" href="/build/{c}">' for c in css)}{cabeza}
<style>body{{margin:0;min-height:100dvh}}.rot{{position:fixed;z-index:9999;top:18px;left:50%;transform:translateX(-50%);font:800 20px/1 'Archivo Ancha',Archivo,sans-serif;font-variation-settings:'wdth' 125;color:#fff;background:#0009;padding:10px 16px;border-radius:999px;white-space:nowrap}}</style></head>
<body class="wcv2 client-v2">{f'<div class="rot">{etiqueta}</div>' if etiqueta else ''}
<div class="wcv2 est-tokens est-capa-hoja" data-hoja="demostracion"><div class="est-velo"></div>
<section class="est-hoja" role="dialog"><div class="est-hoja-agarre"><div class="est-hoja-asa"><i></i></div><div class="est-hoja-cab"><h2 class="est-hoja-titulo">Demostración</h2></div></div>
<div class="est-hoja-cuerpo"><div class="est-demo-hoja"><span class="est-rotulo est-demo-hoja-nombre">{titulo}</span>
<div class="est-demo-marco est-demo-marco--img est-demo-hoja-gif"><img id="ani" src="{src}" alt="{titulo}"></div>
<p class="est-demo-hoja-nota">Al cerrar se detiene el video.</p></div></div>
<div class="est-hoja-acciones"><button class="est-boton est-boton--lleno">Volver a la sesión</button></div></section></div></body></html>'''
if __name__=='__main__':
    import os; os.makedirs('www',exist_ok=True)
    if not os.path.exists('www/build'): os.symlink(B+'build','www/build'); os.symlink(B+'fonts','www/fonts'); os.symlink(os.path.abspath('../ref/remo-trx.webp'),'www/actual.webp')
    if not os.path.exists('www/nuevo.webp'): os.symlink(os.path.abspath('../remo-trx-app.webp'),'www/nuevo.webp')
    for n,s,o,e in(('actual-osc','/actual.webp',1,'1 · El actual'),('actual-cla','/actual.webp',0,'1 · El actual'),('nuevo-osc','/nuevo.webp',1,'2 · El nuevo'),('nuevo-cla','/nuevo.webp',0,'2 · El nuevo')): open(f'www/{n}.html','w').write(html(s,o,etiqueta=e))
