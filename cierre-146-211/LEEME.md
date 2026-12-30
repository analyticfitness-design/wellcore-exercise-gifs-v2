# Cierre: animaciones de los ejercicios 146 al 211 (30-dic-2026)

Dani pidió cerrar los hilos y seguir por el CLI. No queda ningún agente corriendo.

## Dónde está todo
- Banco `analyticfitness-design/wellcore-exercise-gifs-v2`, rama `claude/cierre-146-211`, carpeta `cierre-146-211/`. **No se une a main**: es solo para guardar.
  - `a-medias/`: 26 `.webp`, una por animación pendiente de revisar o limpiar.
  - `intentos/`: versiones que no sirvieron, como referencia.
  - `programas/`: todos los programas; `guia/`: método, guía rápida, catálogo de las 790 figuras, fichas y cuentas.
  - `codex-posturas/`: encargo de ocho posturas (`LISTA.md`) con sus bases.
- Las rutas `/home/user/w` y `/mnt/project-files` de los programas son de la nube: hay que cambiarlas.

## Listo: 84 animaciones aprobadas
| PR del banco | Aprobadas | Estado |
|---|---|---|
| 5 | 10 | Unido |
| 14 | 46 | Unido |
| 24 | 16 de 22 | Sexta entrega |
| 29 | 12 de 14 (commit e92b8d77e2) | Séptima entrega; revisar si ya se unió |

No se cambian los archivos aprobados: están atados a sus bytes. Al unir el 24 y el 29, ojo con las devueltas que pisen archivos que ya están en la app.

## A medias: 26, en `a-medias/`
Todas las corrigió o armó un agente con su propia revisión. **A ninguna de las 24 primeras le hicieron la segunda revisión.**

### Devueltas que ya se corrigieron (13)
| Archivo | Por qué volvió | Hasta dónde llegó |
|---|---|---|
| pantorrilla-en-la-pared | Rojo en la espinilla; hueco en el tobillo | Rojo movido a la pantorrilla, hueco tapado |
| pantorrilla-en-la-pared-mujer | Rojo en la espinilla | Rojo movido a la pantorrilla |
| vacuum-sentado-mujer | Franja rota en la axila y restos bajo el mentón | Limpio |
| press-banca-con-barra-cerrado-mujer | Top roto y hombro de atrás | Corregido; mirar el hombro lejano hacia el cuadro 20 |
| curl-inverso-biceps-con-barra-mujer | El antebrazo tapaba la barra | Antebrazos detrás; queda una colita tenue junto al codo |
| curl-de-biceps-con-banda-mujer | Banda como marco rígido; mano que cambiaba de golpe | Banda real y un solo puño por brazo |
| press-a-un-brazo-en-trx-mujer | Cintura cortada; cinta que se adelgazaba | Corregido |
| sentadilla-profunda-sostenida | Solo llegaba a paralelo | Baja del todo; mirar unión de camiseta y pantaloneta |
| sentadilla-profunda-sostenida-mujer | Igual | Baja del todo; la más dudosa: el short cambia de forma en los cuadros 17 a 33 |
| flexor-de-cadera-media-rodilla-en-el-piso | Pared que la ficha no lleva, piel plana, codos dentados | Sin pared, manos en la rodilla; el rojo puede leerse como mancha |
| flexor-de-cadera-media-rodilla-en-el-piso-mujer | Igual | Igual; se nota la unión del codo |
| libro-abierto | Hombro pegado, no seguía la mirada | Giran pecho y cabeza; dos o tres cuadros borrosos |
| libro-abierto-mujer | Solo se movía el brazo | Igual |

### Nuevas de movilidad (11)
estiramiento-de-dorsal y -mujer · estiramiento-de-gluteo-en-figura-4 y -mujer · isquiotibial-acostado-con-banda y -mujer · estiramiento-de-pecho-en-la-puerta y -mujer · extension-de-espalda-alta-en-rodillo y -mujer · estiramiento-dinamico-isquiotibiales-mujer.
Mirar: la puerta y el rodillo están dibujados con código; en la figura 4, él empieza con las manos detrás del muslo y ella con las manos en el piso.

### Devueltas del PR 29, sin tocar (2)
- crunch-abdominal-en-maquina-total-mujer: a la mitad, puntos blancos en el pelo sobre la oreja, mancha clara detrás de la cabeza y borde claro en la máquina.
- pase-de-hombros-con-banda-o-palo-mujer: a la mitad, corte blanco en triángulo en la axila y pelitos en los antebrazos.
El movimiento de las dos está bien: es solo limpieza.

## Sin hacer
- Esperan postura nueva de Codex (8): giro-ruso-abdominal y -mujer (deben ir a los dos lados), hilo-en-la-aguja y -mujer, 90-90-de-cadera y -mujer, 155 mujer y 170 mujer (silla capitán).
- Sin empezar (4): 162 mujer (tríceps en banco declinado), 169 mujer (crunch oblicuo acostado), 210 rana para aductores, hombre y mujer.

## Cómo seguir
1. Segunda revisión de las 24 de `a-medias/` que no son del PR 29. En cada tanda ha vuelto entre un tercio y la mitad.
2. Limpiar las dos del PR 29.
3. Pasar a `.gif` con `programas/gif2.py`, y correr `guia/revisar-tanda.py`.
4. PR nuevo en el banco. Las dos del PR 29 van sobre la rama de ese PR si aún no se unió.
5. Posturas de Codex, en la fila única de los tres grupos. Después, las cuatro sin empezar.

## Decisiones de Dani que mandan
- Siempre hombre y mujer, iguales a Dann y Silvia de la app. Calidad antes que cantidad.
- Arma Sonnet en extra alto; revisa Opus en bajo. Codex, permitido donde haga falta (30-dic).
- No hace falta quitar las marcas de la ropa (30-dic).
- Las que pasan las dos revisiones se suben sin preguntarle; une y sube el computador.

## Medido
| | Opus medio | Sonnet extra alto |
|---|---|---|
| Pasaron a la primera | 33 de 50 | 14 de 24 |
| Minutos por animación nueva | 4 a 9 | 5 a 12 |

## Lección
- `rev.py` toma el primer argumento como imagen de SALIDA: si se le pasa el `.webp`, lo daña.
- Con varios RIFE a la vez, `LP_NUM_THREADS=1`.
- Cuando el cuerpo debe girar y el banco no tiene esa vista, deformar no alcanza: pedir la postura.
