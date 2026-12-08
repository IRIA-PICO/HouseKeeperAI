# HouseKeeperAI: dónde estamos y qué falta (8 de diciembre)

## En una frase

Hay **dos niveles** de aprendizaje: **alto nivel** (decidir *qué* hacer, `AssistEnv`) y **bajo nivel** (decidir *cómo moverse*, `NavEnv`). Los dos funcionan y se pueden conectar. Lo que no existe todavía es nada relacionado con preferencias.

## 1. Arquitectura

```
                    AssistEnv  (1 decision per second)
      observation (41 values: exact positions, what the person is doing...)
                                  |
              WHO DECIDES:  Lucia's PPO | BC | DAgger | fixed rule
                                  |
                  one of 7 actions (APPROACH, FOLLOW, WAIT,
                  OFFER_HELP, MOVE_AWAY, ALERT, RETURN_HOME)
                                  |
              BehaviorExecutor  (hand-written, 10 times per second)
              - A* plans the route
              - gives way to the walking person
              - picks a nearby waypoint on the route
                                  |
                 LOW-LEVEL CONTROLLER (configurable)
                 |                                  |
        ScriptedController (default)      PolicyController
        hand-written steering             runs a NavEnv PPO (e.g. curr_s3)
                 |                                  |
                 +-------- speed and turn ----------+
                                  |
                       MuJoCo (house, robot, person)


      Separately, only for training and measuring navigation:
      NavEnv (24 values in, speed and turn out)  <-- our PPO models
      ExpertNavPolicy = A* + ScriptedController  --> demonstrations --> navigation BC
```

| Pieza | ¿Conectada al asistente? |
|---|---|
| MuJoCo, A*, BehaviorExecutor, ScriptedController | Sí, siempre |
| PPO de Lucía, BC y DAgger de Lucía, regla fija | Sí, como el que decide |
| PolicyController + un PPO de navegación | Sí, opcional (`--nav-model`) |
| NavEnv | Solo para entrenar y evaluar navegación |
| ExpertNavPolicy y nuestro BC de navegación | Independientes del asistente |

### ¿Por qué el modelo de Lucía no choca?

**Porque no conduce.** Solo elige una de 7 acciones. La ruta (A*), el ceder el paso y el volante (`ScriptedController`) están programados a mano. Se entrenó con ese controlador.

Si se cambia el controlador por un PPO de navegación, **A\* y ceder el paso siguen activos**: el PPO solo sustituye al volante.

## 2. Experimentos

"Medido" significa que hay números. "Hipótesis" es lo que creemos pero no hemos probado.

### Bajo nivel (NavEnv)

Todos reciben **24 valores** (16 haces LiDAR, distancia y dirección al objetivo, velocidad, giro, choque, acción anterior), generan **2 acciones** (avanzar y girar) y usan la misma recompensa salvo que se indique. Evaluación: 200 tareas de validación (semillas 25000–25199), con persona.

| Experimento | Cómo aprende | Éxito | Éxito sin choque | Archivos |
|---|---|---|---|---|
| Azar | no aprende | 9% | 6% | `rl/policies.py` |
| Greedy (recto al objetivo) | no aprende | 83% | 76% | `rl/policies.py` |
| Experto A* | no aprende | 99,5% | 98,5% | `rl/policies.py` |
| Primer PPO | 500k pasos, 1 entorno | 82% | 74% | `experiments/archive/early_navigation/nav_ppo_500k.zip` |
| PPO optimizado | 300k, 8 entornos | 96% | 84% | `models/nav/ppo_person/` |
| PPO convencional (3 semillas) | 300k | 96% | 84% | `models/nav/conv_s*/` |
| Curriculum (3 semillas) | 300k, 5 niveles | 97% | 85% | `models/nav/curr_s*/` |
| Penalización de choque −2 / −5 / −8 | 150k, 1 semilla | 94 / 94 / 97% | 82 / 80 / 82% | `models/nav/abl_*/`, `results/comparison/` |
| BC desde el experto A* | 200 demostraciones, sin PPO | 84% | 77% | `models/nav/bc_200/`, `data/demos/` |

- **Medido:** el curriculum no mejoró al PPO convencional. Todos sus cambios de nivel fueron por límite de tiempo.
- **Medido:** subir la penalización no mejoró nada (piloto de una semilla).
- **Medido:** solo algunos PPO conducen marcha atrás (`conv_s1` y el primer PPO, más del 85% del tiempo). `conv_s2`, `conv_s3` y los tres de curriculum van sobre todo de frente. Antes generalizamos a partir de dos modelos de la misma semilla.
- **Medido:** la marcha atrás no causa los choques. Forzar a cada modelo a conducir en el otro sentido apenas cambia su tasa de colisión.
- **Medido:** cerca de las puertas hay unas 3 veces más choques por metro. Reducir la velocidad al 70% no ayuda.
- El curriculum de navegación de Lucía está en `experiments/archive/lucia_nav_curriculum/`, sin modelos ni logs.

### Alto nivel (AssistEnv)

Todos reciben **41 valores** (posiciones exactas, actividad de la persona, si pide ayuda, últimas acciones) y eligen entre **7 acciones**. Evaluación: 100 episodios de 60 s (semillas 25000–25099).

| Experimento | Cómo aprende | Peticiones atendidas | Caídas avisadas | Recompensa | Archivos |
|---|---|---|---|---|---|
| Regla fija | no aprende | 80 de 83 | 23 de 24 | +10,2 | `scripts/demo.py` |
| PPO + curriculum | 502k decisiones, 4 etapas, 3,8 h, 1 semilla | 75 de 84 | 23 de 23 | +8,8 | `models/ppo_curriculum/ppo01/` |
| BC | copia al PPO (20k decisiones) | 73 de 83 | 23 de 23 | +8,6 | `models/il/il01/bc_round0.zip` |
| DAgger | copia al PPO (25 rondas, 500k) | 75 de 83 | 23 de 23 | +8,8 | `models/il/il01/latest.zip` |

El margen de error de cada recompensa es de ±0,9. Sin falsas alarmas, ofertas no pedidas ni choques en los cuatro.

- **Medido:** PPO aprende un comportamiento correcto, parecido a la regla fija.
- **Medido:** DAgger coincide con el PPO en el 99% de las decisiones.
- **Hipótesis:** el curriculum ayudó. No hay un PPO sin curriculum para comparar. Las etapas 1 a 3 se superaron en unas 39k decisiones.

## 3. Integración de los dos niveles

**Ya es configurable, sin cambiar código.** Para ver el mismo asistente con cada controlador (desde la carpeta del proyecto):

```bat
rem Scripted controller
.venv\Scripts\python.exe -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --eval --render --episodes 3

rem Our navigation PPO
.venv\Scripts\python.exe -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --eval --render --episodes 3 --nav-model models\nav\curr_s3\final_model.zip
```

`curr_s3` está en `models/nav/`, disponible para las dos. Índice de todos los modelos: `models/README.md`.

PPO de Lucía en 40 episodios (semillas 25000–25039):

| Controlador | Peticiones | Caídas | Choques por episodio |
|---|---|---|---|
| ScriptedController | 29 de 33 | 9 de 9 | 0,00 |
| `curr_s3` | 29 de 31 | 10 de 11 | 0,12 (choca en el 10% de los episodios) |

Ningún controlador tocó a la persona. El número de peticiones y caídas cambia porque la persona reacciona a lo que hace el robot.

**Recomendación:** usar `ScriptedController` para todo el trabajo de preferencias y enseñar `curr_s3` en la demo como integración de los dos niveles.

## 4. Qué puede hacer HK-01 hoy

| Capacidad | ¿Existe? | Detalle |
|---|---|---|
| Acompañar a una persona | Sí | `FOLLOW`, a unos 1,5 m |
| Acercarse, alejarse, esperar, volver a la base | Sí | |
| Atender una petición de ayuda | Sí, simplificada | Acercarse y elegir `OFFER_HELP`. No hay tipos de ayuda |
| Avisar de una caída | Sí | Si la ve a menos de 2,5 m. La detección es perfecta, no se aprende |
| Transportar o manipular objetos | **No** | |
| Gestionar varias peticiones | **No** | Una persona y como mucho una petición |
| Gestionar prioridades | **No** | Nunca coinciden dos cosas urgentes |
| Batería | **No** | La base de carga es solo un punto en el suelo |
| Aprender preferencias | **No** | No hay perfiles, ni recogida de preferencias, ni modelo de recompensa |

### Métrica de caídas y formas de hacer trampa

1. **Las caídas sin avisar al acabar el episodio no cuentan.** Una caída dura 45–60 s y el episodio 60 s. Solo cuenta como ignorada si la persona se levanta antes del final. Prueba: una regla que **nunca avisa** dejó sin atender 8 caídas de 8 en 40 episodios y la métrica registró **0 ignoradas**. La recompensa sí la penaliza (+4,4 frente a unos +9 de las que avisan).
2. Las peticiones que siguen abiertas al acabar (duran 30–40 s) tampoco cuentan.
3. La métrica del curriculum ignora las falsas alarmas y las ofertas no pedidas. Una política que alterna `ALERT` y `OFFER_HELP` sin mirar saca un 100%.
4. En la recompensa son gratis ofrecer ayuda desde demasiado lejos y repetir una alarma ya dada.

**Los modelos de Lucía no se aprovechan de esto:** en los 100 episodios avisaron las 23 caídas que hubo. Aun así, la memoria debe usar *caídas avisadas / caídas totales*.

## 5. Siguiente fase: RLHF

### Seguridad fuera del aprendizaje

Una regla fija por encima de cualquier política: **si hay una caída sin avisar, el robot va y avisa**, diga lo que diga el modelo. Las preferencias solo deciden cuando no hay emergencia. Ceder el paso ya funciona así.

### Pasos

1. **Perfiles.** Dos son suficientes, por ejemplo «independiente» (que le dejen espacio) y «quiere compañía».
2. **Fragmentos.** Clips de 10–15 s sin emergencias, generados con la regla, el PPO y variantes que se comporten distinto (si todos se parecen, no hay nada que elegir).
3. **Etiquetado.** Ver dos clips y elegir uno según el perfil. Objetivo inicial: unas 200 comparaciones por perfil.
4. **Modelo de recompensa.** Red pequeña con pérdida Bradley-Terry. Se reserva un 20% de comparaciones para medir cuánto acierta.
5. **Adaptación.** Continuar el entrenamiento **desde el PPO de Lucía**, una copia por perfil, con:
   `recompensa = términos de seguridad y ayuda (manuales) + preferencia aprendida`
   La preferencia sustituye a distancia cómoda, ofertas no pedidas y cambios de acción.

### Qué comparar

PPO con recompensa manual frente a PPO adaptado a cada perfil:
- **Seguridad y utilidad:** caídas avisadas, peticiones atendidas, falsas alarmas, choques. No deben empeorar.
- **Comportamiento:** distancia media, tiempo cerca de la persona.
- **Preferencia humana:** voto a ciegas entre clips de ambas políticas.

No comparar recompensas totales: cada política usa una distinta. El test final (semillas 40000+) se usa una sola vez.

**Fuera de alcance (recomendación):** varias peticiones y prioridades. Habría que cambiar el entorno y reentrenar. Se puede describir como trabajo futuro.

**Riesgo:** el PPO de partida puede estar muy decidido y adaptarse poco. Hay que comprobarlo pronto con una preferencia exagerada.

## 6. Plan hasta el 7 de enero

| Fechas | Lucía: alto nivel | Iria: preferencias |
|---|---|---|
| 8–13 dic | Corregir métrica y añadir la regla de seguridad | Definir perfiles; probar la herramienta de clips |
| 14–20 dic | PPO sin curriculum (≈4 h) y función para continuar el PPO con otra recompensa | Etiquetar y entrenar el modelo de recompensa |
| 21–27 dic | Adaptar el PPO a cada perfil | Medir el acierto del modelo; ajustar con Lucía |
| 28 dic–2 ene | Evaluación de seguridad y comportamiento | Voto humano a ciegas |
| 3–7 ene | Test final, memoria (alto nivel) | Demo, memoria (navegación y preferencias) |

Las dos etiquetan clips. La herramienta de clips la puede preparar Claude.

**Para no duplicar:** una sola rama (`main`), cada una en sus archivos, y avisar antes de crear un script nuevo. Navegación: queda **una última fase de experimentos** (Iria), en paralelo a las preferencias y con fecha de cierre el 20 de diciembre.

### Última fase de navegación (Iria)

Objetivo: un controlador neuronal suficientemente fiable para usarlo dentro del asistente de Lucía.

1. Métricas adicionales de navegación.
2. Experimentos de penalización por proximidad desde 30 cm (ahora empieza a 15 cm).
3. Más presupuesto de entrenamiento, si hace falta.
4. Behavioral Cloning + PPO.
5. Evaluación e integración con el agente de Lucía.

No se penaliza la marcha atrás: las pruebas indican que no es la causa principal de los choques.
