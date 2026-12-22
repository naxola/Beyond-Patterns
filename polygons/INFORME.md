# Experimento 2 — Informe: ¿generaliza el modelo a más puntos de los entrenados?

## Resultado en una frase
Entrenado solo con 4 y 7 puntos, el modelo de **puntero** dibuja polígonos válidos (todos los puntos, sin cruces) con 8, 9, **10, 12** y 16 puntos con una tasa de acierto del 98–100 % en las 5 semillas, incluso en los casos donde el atajo "ir al punto más cercano" falla. El modelo de **coordenadas libres**, con los mismos datos, falla: dibuja siempre 7 vértices y para (0 % con 8 o más puntos).

## Qué se midió
- **Tarea:** N puntos barajados → orden de recorrido que forma un polígono cerrado sin cruces. Datos y criterios fijados en `PREREGISTRO.md` antes de entrenar.
- **Modelo:** Transformer con salida de tipo puntero (elige el siguiente punto entre los dados). Ninguna parte usa el número de paso ni N. 763.000 parámetros, 30 épocas, unos 6 minutos por semilla en CPU.
- **Entrenamiento:** 20.000 problemas con 4 puntos + 20.000 con 7 puntos (niveles casi regular, irregular y estrecho, todos convexos).
- **Prueba:** N = 5, 6, 8, 9, 10, 12, 16, con un nivel más (no convexo) que no se vio nunca. Se usaron los primeros 1.500 problemas de cada conjunto.

## Resultados
Control (competencia, umbral 95 %): 100 % con N=4 y con N=7 en todas las semillas.

Criterio de éxito (≥ 90 % de válidos con N=10 y N=12 en cada nivel convexo, en ≥ 4 de 5 semillas): **se cumple en las 5 semillas**. El mínimo observado fue 98,1 %.

| N | regular | irregular | estrecho | no convexo | Vecino más cercano en `estrecho` |
|---|---|---|---|---|---|
| 10 | 100 % | 100 % | 99,5–100 % | 99,7–100 % | 2 % |
| 12 | 99,2–100 % | 99,7–100 % | 98,1–100 % | 99,7–100 % | 10 % |

(Rangos entre las 5 semillas. Orden angular: 100 %; azar: 0 %.) Figuras: `results/acierto_vs_n.png`, `results/predicciones_10_12.png`.

### Los fallos
Aparecen sobre todo con N=16. De 269 fallos entre las 5 semillas (N = 10, 12, 16), el 80 % se corrige intercambiando dos puntos vecinos del recorrido. Con N=10 y N=12 son 34 de 34. No hay recorridos caóticos. Figura: `results/fallos.png`.

### ¿Hacen falta dos tamaños de entrenamiento? (una semilla por variante)
| Entrenado con | N=8 | N=10 | N=12 | N=16 |
|---|---|---|---|---|
| Solo 4 puntos (irregular) | 83 % | 42 % | 12 % | 0 % |
| Solo 7 puntos (irregular) | 100 % | 100 % | 100 % | 99 % |
| 4 y 7 puntos (irregular) | 100 % | 100 % | 100 % | 100 % |

Con solo 4 puntos el modelo no llega a aprender la regla: con 4 puntos solo hay 3 recorridos posibles y casi cualquier atajo sirve. Con 7 puntos sí. Figura: `results/variantes.png`.

## Lo que se puede y no se puede afirmar
**Se puede afirmar:**
- Con estos datos, el modelo aplica correctamente la regla "une todos los puntos en un contorno sin cruces" a cantidades de puntos que nunca vio (hasta 16), y no lo hace con un atajo local: supera ampliamente al vecino más cercano donde este falla.
- Basta un tamaño de entrenamiento si tiene estructura suficiente (7 sí, 4 no).

**No se puede afirmar:**
- *Que sea una solución nueva en el sentido fuerte.* El decágono sale de aplicar la misma regla a más puntos. Es generalización al tamaño, no una clase de solución distinta como la que busca el experimento de los nueve puntos.
- *Que valga para cualquier arquitectura.* El modelo de puntero obliga a visitar cada punto una vez y no depende de N por construcción; eso hace posible la generalización. No se probó el modelo de coordenadas libres (fase 5 del plan), que es el que podría "inventar" vértices o parar en 7.
- *Que valga para formas arbitrarias.* Los datos son convexos o estrellados respecto al centro; hay recorridos válidos para los que el orden angular no sirve y no se probaron.
- Las variantes tienen una sola semilla.

## Modelo B: coordenadas libres

El modelo de puntero obliga a visitar cada punto una vez y no depende de N. Para saber qué pasa sin esas ayudas, se entrenó un segundo modelo que **escribe las coordenadas de cada vértice y decide cuándo parar** (símbolo FIN), con los mismos datos, la misma tarea y el mismo entrenamiento. Puede inventar vértices, repetir puntos o parar cuando quiera. Categorías de resultado y emparejado fijados en `PREREGISTRO.md` antes de entrenar.

### Resultado: aprende la longitud de los ejemplos, no la regla
Entrenado con 4 y 7 puntos (3 semillas, 1.000 problemas por tamaño y semilla):

| N | Polígono correcto | Qué hace |
|---|---|---|
| 4 y 7 (entrenados) | 99,6–99,9 % | Bien |
| 5 | 5–15 % | Emite 4 vértices (72 %) o 7 (17 %) |
| 6 | 4–7 % | Emite 7 vértices (89 %) |
| **8, 9, 10, 12, 16** | **0–0,1 %** | **Emite 7 vértices (98–100 %) y para, dejando puntos sin visitar** |

Solo emite longitudes 4 o 7, nunca 10 aunque reciba 10 puntos, y elige la longitud entrenada más cercana a N. Los vértices que dibuja son casi siempre puntos reales: el fallo es de dónde parar. Con N=16, el 7 % de las salidas incluye algún vértice que no es un punto. Figura: `results/modelo_libre.png`.

### ¿Es falta de variedad de tamaños? (1 semilla, 500 problemas por tamaño)
Se entrenó una variante con N = 4, 5, 6 y 7 (condición preregistrada antes de entrenarla).

| N | Correcto (todos los niveles) | Correcto (convexos) | Vértices que emite |
|---|---|---|---|
| 5, 6 (entrenados) | 100 % | 100 % | N |
| 8 | 95 % | 97,5 % | 8 |
| 9 | 73 % | 83,6 % | 9 (74 %) u 8 |
| 10 | 36 % | 44,7 % | 9 (44 %) o 10 (36 %) |
| 12 | 0,6 % | 0,7 % | 9–10 |
| 16 | 0 % | 0 % | 9–10 |

La variedad ayuda: pasa de 0 % a 95 % con 8 puntos, que ya no se vieron. Pero **la longitud se satura alrededor de 9–10 vértices** y la generalización se deshace deprisa con la distancia al máximo entrenado. Ninguna de las dos lecturas preregistradas se cumple del todo: no es solo falta de variedad (con ella, 12 y 16 siguen en 0 %), ni es una incapacidad total de extrapolar (llega 2–3 por encima de lo visto). Los niveles no convexos caen antes (con N=9, 42 % frente a 96 % en casi regular). Figura comparativa: `results/comparacion_modelos.png`.

### Qué significa
- **Misma tarea, mismos datos, resultados opuestos.** El modelo de puntero llega al 98–100 % con 16 puntos y el de coordenadas libres al 0 %. La capacidad de generalizar al tamaño depende de cómo está construida la salida, no solo de los datos.
- **Lo que hace el modelo libre con 10 puntos sí es una "solución distinta a lo esperado"**: un heptágono que ignora tres puntos. Es válido como polígono, pero no cumple la tarea. Es un fallo, no creatividad: no cumple la condición de validez del experimento 1.
- **Limitación de este resultado:** la posición del vértice en la salida se codifica con una función sinusoidal; es posible que el modelo use esa posición para decidir cuándo parar. No se probó otra codificación ni otros tamaños de modelo.
- La variante de 4, 5, 6 y 7 tiene una sola semilla.

## Aprendizaje federado: los de 4 puntos en un nodo y los de 7 en otro

Diseño, condiciones y criterios fijados en `PREREGISTRO.md` antes de entrenar. Modelo de puntero, FedAvg con dos nodos simulados en una máquina: solo se comparten pesos. Mismas pasadas por los datos y mismos pasos que el centralizado.

### Resultado
**El modelo federado aprende la misma regla e iguala al centralizado hasta 12 puntos. A partir de ahí generaliza peor, y la diferencia crece con el número de puntos.** Los dos criterios preregistrados se cumplen: ≥ 90 % con N=10 y 12 en las 5 semillas, y una diferencia con el centralizado de −0,5 puntos en el peor nivel convexo (margen: −2).

Polígonos válidos, media entre semillas (mín–máx):

| N | Centralizado | Federado, cada época | Federado, cada 5 épocas | Nodo B solo (7) | Nodo A solo (4) |
|---|---|---|---|---|---|
| 4 a 9 | 100 % | 100 % | 99,8–100 % | 99,9–100 % | 100 % → 75,5 % |
| 10 | 100 % | 99,9 % | 99,8 % | 100 % | 59,0 % (48–69) |
| 12 | 99,8 % | 99,5 % (98,7–99,8) | 98,8 % (98,1–99,2) | 100 % | 32,0 % (22–43) |
| 16 | 97,8 % (95,7–99,6) | 96,1 % (95,0–97,9) | 92,8 % (86,6–95,9) | 99,4 % (99,3–99,5) | 10,5 % (9–13) |
| 20 | 95,0 % (89,5–99,0) | 89,7 % (85,6–92,7) | 77,6 % (57,0–88,3) | 98,2 % (97,2–99,1) | 6,8 % (4–9) |
| 24 | 89,3 % (79,3–95,7) | 77,9 % (70,6–85,3) | 58,7 % (29,5–75,4) | 92,7 % (88,7–95,1) | 3,3 % (2–6) |
| 32 | 74,8 % (56,9–87,7) | 53,1 % (39,9–64,3) | 33,1 % (15,9–44,4) | 78,5 % (69,5–83,8) | 0,9 % (0–2) |

Semillas: 5, 5, 3, 3 y 3. Con N ≥ 20 no hay nivel `estrecho`, así que esas filas no son comparables en dificultad con las anteriores. Todos los polígonos válidos de todos los modelos giran en sentido antihorario. Figura: `results/federado_vs_centralizado.png`.

Diferencia federado (cada época) − centralizado, test de permutación exacto entre semillas: −1,7 puntos con N=16 (p = 0,10), −5,3 con N=20 (p = 0,06), −11,4 con N=24 (p = 0,02), −21,7 con N=32 (p = 0,02). Son análisis exploratorios sin corregir por comparaciones múltiples.

### Quién gana al federar
- **El nodo A gana mucho:** solo se queda en el 59 % con 10 puntos; con el modelo federado llega al 99,9 % sin haber visto nunca un problema de 7.
- **El nodo B no gana nada:** entrenado solo iguala al federado hasta 12 puntos y lo supera con 16 o más (−3,3 puntos con N=16, −25,4 con N=32; p = 0,02). Tampoco los datos juntos mejoran claramente al nodo B: las diferencias con el centralizado no son significativas. La información útil está en los problemas de 7 puntos; los de 4 no aportan.

### Por qué pierde con muchos puntos (interpretación)
En las primeras rondas, una época local con problemas de 4 puntos borra parte de lo aprendido: entre las rondas 3 y 11 el modelo global acierta de media el 92–98 % con 10 puntos y el nodo A cae al 39–63 % antes de promediar. El promedio lo recupera casi todo, y hacia la ronda 23 los nodos coinciden. Que promediar con menos frecuencia (cada 5 épocas) empeore el resultado es coherente con que la causa sea esa deriva, pero no se ha comprobado directamente. Figura: `results/federado_rondas.png`.

### Límites
- Reparto extremo (un tamaño por nodo) y solo dos nodos, simulados. No se probó un reparto mezclado ni algoritmos contra la deriva (FedProx, SCAFFOLD).
- "Federado" aquí significa que los datos no se mueven. No se añadió privacidad diferencial ni agregación segura.
- El centralizado es un reentrenamiento, porque los pesos originales no están en el repositorio. Reproduce los resultados publicados (con N=16, 95,7–99,6 % frente a 95,3–99,6 %).

### Reproducir
```
python3 -m polygons.make_data
python3 -m polygons.train --seed 0 --out polygons/results/model_s0.pt                              # centralizado
python3 -m polygons.train_federated --seed 0 --out polygons/results/fed_e1_s0.pt                   # federado
python3 -m polygons.train_federated --local-epochs 5 --seed 0 --out polygons/results/fed_e5_s0.pt
python3 -m polygons.train_federated --clients 7 --seed 0 --out polygons/results/nodo7_s0.pt        # nodo aislado
python3 -m polygons.run_eval_federated && python3 -m polygons.visualize federated
```

## Siguientes pasos posibles
1. Variar la codificación de posición de salida del modelo B (¿depende de ella la parada?).
2. Formas donde el orden angular no es válido (espirales, formas en U).
3. Generalizar a más puntos aún (32, 64) y a otras densidades.
4. Federado con corrección de deriva (FedProx) o con más peso para el nodo de 7 puntos.
