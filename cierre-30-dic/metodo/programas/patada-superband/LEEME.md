# Patada en cuadrupedia con superband
Sale completa de dos animaciones del banco (`patada-de-gluteo-en-cuadrupedia` y su versión `-mujer`), sin generar imágenes nuevas.
1. `ajusta.py h|m` sigue la pierna en cada cuadro (rodilla, ángulo del muslo y de la espinilla) y guarda `hV.npy` / `mV.npy`.
2. `rig.py` abre la rodilla doblando una malla: la piel de la corva se estira sin deformar muslo ni pantorrilla.
3. `pinta.py h|m todo` arma cada cuadro: pierna de apoyo fija, tramo lejano de la banda, pierna que patea, cuerpo real del banco y tramo cercano. 20 segundos cada figura.
4. `salida.py` escribe los WebP y el video de muestra.
Entradas: los cuadros del banco en RGBA (`h.npy`, `m.npy`). Las rutas de trabajo están al inicio de cada archivo.
Sirve igual para otras patadas y extensiones: cambia el objetivo `tope` y el equipo que se dibuja.
