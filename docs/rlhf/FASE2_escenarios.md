# Fase 2. Escenarios asistenciales reproducibles

Código: `housekeeper/pbrl/scenarios.py`. Archivo para Iria: `data/rlhf/assist_v1/scenarios.json` (20 escenarios, formato de su `Scenario`).
No se ha tocado `AssistEnv`, ni el espacio de acciones, ni el de observaciones.

## 1. Qué es un escenario y por qué es reproducible

Un escenario fija todo lo que **no es decisión del robot**:

| Campo | Qué fija |
|---|---|
| `seed` | casa, obstáculos y la secuencia de números aleatorios de la persona |
| `person_spot` | dónde empieza la persona (sofá, cocina, estantería…) |
| `person_state` | qué hace al empezar (`WALKING`, `ASKING_HELP`…; vacío = lo natural del sitio) |
| `robot_pose` | dónde y hacia dónde mira el robot |
| `num_obstacles`, `duration_s`, `falls` | obstáculos, duración y si la persona puede caerse |

Dos comportamientos en el mismo escenario ven la misma casa, la misma persona y el mismo momento inicial, y la persona vive igual
**hasta que el robot cambia algo** (ayuda, o le corta el paso). Tests: `test_same_scenario_same_actions_gives_the_same_episode` y
`test_different_behaviours_face_the_same_person`.

**Trampa a conocer**: la reproducibilidad es de la pareja *(semilla, configuración de la persona)*. Con caídas activadas la persona
saca un número aleatorio cada segundo para decidir si se cae, así que **la misma semilla da otra vida**. Por eso `falls` es parte
del escenario: los clips para humanos tienen `falls=False` (como el `NO_FALLS` de Iria) y las pruebas de seguridad `falls=True`.

## 2. Qué podemos representar con `AssistEnv` hoy

| Situación pedida | Estado | Cómo se representa |
|---|---|---|
| Una persona camina por la casa | **Sí** | `person_state=WALKING`; camina a otro sitio a 0,35–0,50 m/s |
| Una persona lee tranquilamente | **Parcial** | `SOLO_ACTIVITY` junto a la estantería. El simulador no tiene «leer»: es una persona quieta haciendo algo sola 6–15 s. «Leer» solo existe en el texto |
| Una persona descansa sentada | **Parcial** | `RESTING` junto al sofá/sillón/cama. La persona es una cápsula: no se sienta, está de pie al lado |
| Una persona cambia de actividad | **Sí, con búsqueda de semillas** | Cambia sola (descanso/actividad → andar). No se puede programar el instante, así que se **buscan** semillas donde ocurre dentro del clip (`mine_activity_changes`) |
| Una persona quiere compañía | **Perfil, no estado** | La persona simulada **no reacciona** a si el robot está cerca o lejos. «Quiere compañía» es la preferencia del evaluador (perfil Companion) |
| Prefiere hacer algo sin interrupciones | **Perfil, no estado** | Idem (perfil Independent). Lo medible: ofertas sin petición, tiempo a menos de 0,8 m, estorbar al caminar |
| Pide ayuda mientras el robot está ocupado | **No** | El robot no tiene tareas: nunca está «ocupado». Sucedáneo: la petición empieza con el robot lejos (problema de distancia, no de ocupación) |

Las dos filas «Perfil» son el punto más importante para defender el diseño: **las preferencias viven en la recompensa aprendida, no en la
persona simulada**. Lo que cambia entre Independent y Companion es qué juzga mejor un humano ante la misma situación, y esas situaciones
son las de «reposo» (descansa / actividad / camina) donde el robot elige entre `APPROACH`, `FOLLOW`, `WAIT` y `MOVE_AWAY`.

### Extensiones que **no** se han hecho (a consultar con Iria antes)
1. **Robot ocupado**: modelo de tareas + indicador «ocupado» en la observación. Cambia el espacio de observaciones ⇒ habría que reentrenar el PPO.
2. **Persona que reacciona** a la cercanía (se molesta, o busca al robot). Cambia el modelo de persona; además, el modelo de recompensa dejaría de ser la única fuente de preferencia, y se mezclarían dos efectos.

No se ha introducido ninguna actividad o necesidad que el robot no pueda observar.

## 3. Generación parametrizable

```python
from housekeeper.pbrl.scenarios import build_scenario, mine_activity_changes, build_suite, rollout, make_env

s = build_scenario("rest", "sofa", distance=1.8, seed=50007)      # familia, sitio, distancia robot-persona, semilla
s2 = build_scenario("rest", "sofa", distance=4.5, seed=50007)     # mismas condiciones, robot lejos
```

- Familias: `walk`, `solo`, `rest`, `help`, `fall` (esta solo para seguridad) y `change` (minada).
- `place_robot` busca una pose libre (con la cuadrícula de obstáculos de esa semilla) a la distancia pedida, mirando a la persona, y alcanzable.
  Si el rumbo pedido tiene una pared, usa el libre más cercano. La distancia real se **mide** y sale en las etiquetas (`near` < 2 m ≤ `mid` < 4 m ≤ `far`).
- `rollout(escenario, política)` ejecuta un comportamiento y devuelve observaciones, acciones, recompensas e `info` por decisión.

### Suite `assist_v1` (20 escenarios, 12 s, sin caídas, semillas 50000+)

| Familia | n | Detalle |
|---|---|---|
| `walk` | 3 | sofá cerca, cocina lejos, mesa cerca |
| `solo` | 4 | estantería cerca/lejos (la «lectura»), cocina cerca, ventana lejos |
| `rest` | 5 | sofá cerca/lejos, sillón cerca, cama lejos/cerca |
| `help` | 4 | sofá cerca, cama lejos, mesa cerca, cocina lejos |
| `change` | 4 | descanso → andar a los 8–9 s, o actividad → andar |

Ejemplo de etiqueta de cambio: `change_bed_50105`, tags `change`, `RESTING->WALKING@9s`.

## 4. Coordinación con Iria

- **Formato**: exactamente el de su `housekeeper/rlhf/scenarios.py` (`id, seed, person_spot, person_state, robot_pose, num_obstacles, duration_s, tags, description, provisional`). El test `test_scenario_file_is_loadable_with_irias_loader` lo carga con **su** `load_scenarios`.
- **Cómo generar vídeos y trayectorias**: con su `run_clip(scenario, assistant, set_dir, nav_model)`, leyendo `data/rlhf/assist_v1/scenarios.json`. Su `Scenario.validate` exige 8–20 s; la nuestra admite 4–60 s para pruebas, pero la suite exportada cumple la suya.
- **Los escenarios de caídas no se exportan** (`to_rlhf` lo impide): los clips para humanos no deben contener emergencias.
- **Semillas** (ver `housekeeper/pbrl/seeds.py`): 50000–50999 para escenarios de preferencias, 51000–51199 para comparar políticas (λ, checkpoints), 52000–52099 para seguridad, 40000–49999 **reservadas** al test final.
- **Provisionales**: hasta que Iria confirme, todos llevan `provisional=true`.

## 5. Preguntas abiertas para Iria
1. ¿Prefiere más escenarios `help` (el comportamiento de iniciativa solo se ve cuando hay petición)?
2. ¿Sirve que «leer» sea solo `SOLO_ACTIVITY` en la estantería, o prefiere no usar la palabra en la interfaz del Studio?
3. ¿Quiere que se amplíe a 8 escenarios por familia? Cada uno es una llamada a `build_scenario`.
