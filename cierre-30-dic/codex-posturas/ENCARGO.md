# Encargo para Codex: posturas de Silvia en tres ejercicios (prueba)

## Pedido literal de Dani (30-dic)
- En la tarjeta «¿Dejas que Codex dibuje las posturas que faltan?»: «Sí, probar con 3».
- Después: «Todo lo que necesites hacer por códex hazlo».

## Objetivo
Tener las posturas de Silvia para animar tres ejercicios que hoy solo existen con Dann: 101 press de banca plano en Smith, 140 curl predicador con barra y 143 curl bayesian en polea. Codex solo dibuja las posturas. El hilo «Animar ejercicios del 81 al 145» las recorta, las anima a 24 cuadros por segundo, pone el rojo del músculo y las revisa.

## Tipo de diseño y nivel
Imagen de catálogo de la app (render 3D de los personajes de WellCore), no mercadeo. Nivel: igual a las animaciones ya aprobadas del banco. Sin texto, sin logos nuevos, sin piso ni sombra.

## Qué hay en esta carpeta
/mnt/project-files/ejercicios-animados/codex-posturas/
- `101-mujer/`, `140-mujer/`, `143-mujer/`: `pose1-hombre.png` a `pose5-hombre.png` (1024×1536, fondo verde #00FF00). Son cuadros de la animación de Dann ya aprobada: fijan máquina, cámara y postura.
- `silvia/silvia-de-pie.png`, `silvia/silvia-perfil.png`, `silvia/silvia-acostada.png`: cómo es Silvia.
- `lienzo.json`: de qué cuadro sale cada referencia.

## Pasos
1. Una tarea por ejercicio. Máximo dos a la vez contando todos los hilos. Empezar por 140, seguir con 143 y 101.
2. Con image_gen en modo edición, para cada ejercicio hacer primero la postura 1: imagen base `pose1-hombre.png`, referencias de identidad las de `silvia/`.
3. Para las posturas 2 a 5: imagen base `poseN-hombre.png`, y además de `silvia/`, la postura 1 ya aprobada como referencia, para que sea la misma Silvia en las cinco.
4. Mirar cada imagen. Si cambió la máquina o la cámara, o las manos o piernas están mal, corregir editando esa imagen. Máximo dos intentos; si sigue mal, entregar la mejor y decirlo.

## Prompt base (en inglés)
> Edit the first image. Replace the man with the woman shown in the reference images, keeping EXACTLY the same pose, the same joint positions, the same camera angle and framing, and the same equipment in the same place and at the same size. Her hands grip the bar or handle at exactly the same points as his, and the bar, plates, cable, bench, pads and frame do not move, change shape or change color.
> The woman: same satin 3D-render finish and soft studio light as the references; long black high ponytail; tanned skin; athletic and muscular, with deep separation between muscles, visible definition and soft highlights; black cross-back sports top; tight black short shorts; black ankle socks; white and grey sneakers; small ankle tattoo; black wristwatch.
> Remove all red muscle highlighting: natural skin everywhere.
> Keep the background as one flat solid green #00FF00, with no floor, no shadow, no text and no logo. Anatomically correct hands and feet. Whole subject and equipment inside the frame. Output 1024x1536 PNG.

## Frase extra por ejercicio
- 140: «She is seated at the preacher bench, armpits at the top edge of the pad, back of the upper arms resting on the pad, supinated grip on the straight bar.»
- 143: «She stands with her back to the low pulley, staggered stance, one arm holding the single handle behind the body; the elbow stays slightly behind the torso in all poses.»
- 101: «She lies on the flat bench inside the Smith machine, feet on the floor, grip slightly wider than shoulders; the bar runs on the vertical guides.»

## Reglas duras
- Solo image_gen de Codex. Nada dibujado con código, CSS o SVG.
- No usar fotos de personas reales; solo los renders de esta carpeta.
- No subir nada a producción ni fusionar. Sin firma de IA.

## Entregable
`<ejercicio>/salida/pose1.png` a `pose5.png` (1024×1536) en esta misma carpeta. Si el computador no puede escribir aquí, en la rama `codex/posturas-81-145` del banco `analyticfitness-design/wellcore-exercise-gifs-v2`, carpeta `codex-posturas/<ejercicio>/`. Más una línea por ejercicio: cuántos intentos tomó y qué quedó dudoso.

## Criterios de aceptación
- Es Silvia, la misma en las cinco posturas.
- Máquina, cámara, tamaño y posición iguales a la referencia: al poner una sobre otra, el equipo coincide.
- Manos y pies bien formados, músculo definido, fondo verde parejo, sin rojo, texto ni sombra.
