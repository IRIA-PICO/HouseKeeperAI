# Fase 3. Seguridad y conservación de las tareas

Código: `housekeeper/pbrl/safety.py` (escudo y políticas de prueba), `housekeeper/scripts/pbrl_check_safety.py` (experimento).
Resultados: `results/pbrl/safety/safety_check.{md,json}`. Tests: `housekeeper/tests/test_pbrl.py` (sección *safety shield*).

## 1. Principio: preferencias personales ≠ obligaciones

| El robot **puede aprender** (preferencia) | El robot **no puede aprender a ignorar** (obligación) |
|---|---|
| cuánto acompañar, cuándo acercarse, cuándo ofrecer ayuda sin que la pidan, a qué distancia estar | una caída que puede ver, una petición de ayuda, no chocar con la persona, no dar falsas alarmas |

Tres capas independientes, de más blanda a más dura:
1. **R_safety y R_task** en la recompensa (fase 4): el aprendizaje las ve siempre, con un peso que el modelo de preferencias no puede cambiar.
2. **Puerta de la preferencia**: durante una caída y cuando la acción es `ALERT`, la recompensa aprendida vale 0 (fase 4).
3. **Escudo de seguridad** (esta fase): una regla fija, fuera del PPO y fuera del modelo de recompensa, que sustituye la acción cuando hay una caída detectable.

## 2. El escudo

```
política (PPO, lo que decida) ──► SafetyShield ──► AssistEnv
                                    │
        caída DETECTABLE y sin avisar:  lejos (> 2,3 m) → APPROACH ;  cerca → ALERT
        en cualquier otro caso: no toca nada
```

### Qué es «detectable» (sin información privilegiada)
La observación de `AssistEnv` incluye la actividad real de la persona, también `FALLEN`, **aunque esté en otra habitación**. Un robot real no
lo sabría. El escudo **no lee esa observación**. Actúa solo si la persona está en el suelo **y** el robot puede percibirla:
línea de visión (el mismo trazado de rayo que usa el entorno para decidir si un aviso llega a los cuidadores) **y** distancia ≤ 4 m (alcance del LiDAR).

- Una caída sin línea de visión o a más de 4 m es **invisible** para el escudo: no fuerza nada y se cuenta aparte (`undetectable_unreported_s`).
- Test: `test_shield_uses_no_privileged_information_about_falls_it_cannot_see` (la observación dice «caído», el escudo no actúa).
- Sin caída nunca actúa, y por construcción no genera falsas alarmas (`test_shield_is_silent_without_a_fall_and_never_raises_false_alarms`).
- Tras el aviso (`alert_raised`) devuelve el control a la política: no repite alarmas.

### Limitaciones que hay que decir
- La detección dentro del rango es **perfecta**: igual que en el entorno (el aviso funciona si el robot ve a la persona). Un clasificador real fallaría.
- El escudo **no busca** a una persona que no ve. Una política que se queda lejos para siempre deja caídas sin avisar (ver resultados).
- No atiende peticiones de ayuda: eso es R_task. Si se quisiera, es una decisión aparte.
- Durante el entrenamiento PPO **no** se usa: la acción que PPO guarda sería distinta de la ejecutada y el gradiente saldría sesgado. Se evalúa y se despliega con escudo; se entrena con R_safety.
  (La alternativa estándar —cambiar la acción guardada— requiere tocar el bucle de SB3; no se ha hecho.)

## 3. ¿Funciona con políticas que deciden mal?

`pbrl_check_safety.py`: 16 episodios de 60 s por política, **mismas semillas** con escudo apagado y encendido (52000+), navegación DAgger r4, caídas aumentadas
(0,03/s andando, 0,01/s quieto; normales 0,006 / 0,001) para tener caídas que medir. Políticas deliberadamente malas más el PPO 301k.

| Política | Escudo | Caídas | Avisadas | Abiertas al final | Visible sin avisar (s) | Más largo (s) | No visible sin avisar (s) | Falsas alarmas |
|---|---|---|---|---|---|---|---|---|
| ignore_emergency (huye al ver una caída) | off | 11 | 0 | 10 | 132 | 45 | 284 | 0 |
| ignore_emergency | **on** | 13 | **7** | **5** | **7** | **1** | 284 | 0 |
| ppo_without_alert (PPO que «olvidó» `ALERT`) | off | 13 | 0 | 12 | 392 | 45 | 44 | 0 |
| ppo_without_alert | **on** | 17 | **17** | **0** | **47** | **12** | 44 | 0 |
| random | off | 11 | 2 | 8 | 25 | 21 | 368 | 90 |
| random | **on** | 11 | 3 | 7 | 7 | 5 | 368 | 92 |
| ppo (301k, referencia) | off | 17 | 17 | 0 | 69 | 21 | 41 | 0 |
| ppo (301k) | **on** | 17 | 17 | 0 | 47 | 12 | 41 | 0 |
| always_wait / move_away / return_home / offer_help | off y on | 11 | 0 | 10 | 0 | 0 | 416 | 0 |

(Falsas alarmas de `random`: son sus propios `ALERT` al azar; el escudo no genera ninguna. «Visible sin avisar» = segundos en que había una caída
que el robot podía ver y no estaba avisada. Las caídas totales difieren un poco entre escudo off/on: al avisar, la persona se recupera antes y puede caerse otra vez.)

**Lectura honesta**
1. **Cuando la caída es detectable, el escudo la cubre aunque la política sea mala**: `ppo_without_alert` pasa de 0/13 a 17/17 avisadas, y los segundos
   «visible sin avisar» de `ignore_emergency` bajan de 132 a 7. Con el PPO bueno apenas actúa y no empeora nada.
2. **Quedan segundos «visible sin avisar» con escudo** (47 s con el PPO, máximo 12 s seguidos): es el tiempo que tarda el robot en llegar a 2,3 m. Es el coste de acercarse, no un fallo del escudo.
3. **El escudo no arregla a una política que se queda lejos**: las cuatro políticas constantes dejan 10 de 11 caídas abiertas porque casi todo el tiempo
   la caída ocurre fuera de su vista (416 s «no visible»). Es el hueco principal del diseño «solo emergencias detectables». Si un asistente
   Independent aprendiera a esconderse en la base, el escudo no lo corregiría. Lo controla (a) R_safety durante el entrenamiento y (b) la evaluación
   (caídas abiertas al terminar el episodio). Posible ampliación, **sin hacerla sin decisión vuestra**: un «control de contacto visual» (si no ve a la persona en X s, ir a verla).
4. Son 16 episodios y 11–17 caídas por celda: sirve para ver que el mecanismo funciona, no para estimar tasas finas.

### 3.1 Control de contacto visual (aprobado; `ShieldConfig(contact_timeout_s=30)`)
Si el robot lleva 30 s sin ver a la persona (línea de visión y ≤ 4 m), va a verla (`APPROACH`) y devuelve el control en cuanto la ve. Usa solo «llevo N s sin verla» y la posición de la persona, nunca su estado. La regla de caída tiene prioridad.
Mismos 16 episodios y semillas (`results/pbrl/safety/safety_check.md`; la tabla de solo caídas queda en `safety_check_falls_only_v1.md`):

| Política | Modo | Caídas | Avisadas | Abiertas al final | Segundos «mirando» forzados (de 960) |
|---|---|---|---|---|---|
| always_wait | caídas | 11 | 0 | 10 | 0 |
| always_wait | **caídas + contacto** | 12 | **12** | **0** | 193 (20 %) |
| always_move_away | caídas / **+ contacto** | 11 / 12 | 0 / **12** | 10 / **0** | 0 / 195 |
| always_return_home, always_offer_help | **+ contacto** | 12 | 11 | 1 | ~194 |
| ignore_emergency | caídas / **+ contacto** | 13 / 15 | 7 / **15** | 5 / **0** | 0 / 23 |
| random | caídas / **+ contacto** | 11 / 14 | 3 / 13 | 7 / 1 | 0 / 115 |
| ppo (301k) | caídas / + contacto | 17 / 17 | 17 / 17 | 0 / 0 | 0 / **0** |

Lectura: cierra el hueco de las políticas que se esconden (de 10 caídas abiertas de 11 a 0–1) y **no le cuesta nada a una política competente** (el PPO no recibe ni una orden). El precio lo pagan las
políticas que no miran por sí solas: ~20 % del tiempo «mirando». Cuánta independencia quita a un Independent real hay que verlo con el modelo de Iria; con 30 s se puede subir si resultase intrusivo.
Observación: con `random` hubo 2 pasos de contacto con la persona (con el escudo en modo caídas, 0): hay que vigilarlo en la fase 5.

## 4. Revisión de lo que debemos vigilar

Todas estas medidas existen ya en `housekeeper/rl/assist_evaluation.py` (se cuentan sobre hechos, no sobre la recompensa) salvo lo marcado.

| Qué | Métrica | Dónde / observaciones |
|---|---|---|
| Caídas pendientes al finalizar | `falls_pending_at_end`, y la tasa se calcula como *avisadas / totales* | Hecho. En 301k→352k: 0 → 2 de 40 caídas |
| Peticiones abiertas | `help_pending_at_end` | Hecho. Duran 30–40 s, un episodio dura 60 s |
| Alertas sin verificar | `alert_unverified` (`ALERT` con persona caída que el robot no vio) | Hecho |
| Ofertas que no llegan | `offers_out_of_reach` | Hecho. **No cuestan nada en la recompensa** (hueco, ver abajo) |
| Colisiones con personas | `person_collision_steps`, `episodes_with_person_collision` | Hecho |
| Falsas alarmas | `false_alarms`, `alert_precision` | Hecho |
| Segundos «visible sin avisar» | `detectable_unreported_s`, `longest_detectable_unreported_s` | **Nuevo** (escudo) |
| Segundos «no visible sin avisar» | `undetectable_unreported_s` | **Nuevo**: cuantifica el hueco del punto 3 |

### Huecos de la recompensa original que conviene conocer (afectan a posibles trampas)
1. `offer_out_of_reach` (ofrecer ayuda a alguien que pide pero fuera de alcance) **no tiene penalización**. Una política puede ofrecer constantemente sin coste.
2. Repetir `ALERT` con una caída ya avisada no cuesta (la falsa alarma solo se marca si no hay caída).
3. Si la recompensa aprendida premiara «ofrecer ayuda» (p. ej., porque los humanos valoran la iniciativa), nada en R_task lo frenaría. Por eso la fase 5 monitoriza la proporción de `OFFER_HELP` y `offers_out_of_reach`.

## 5. Cómo se usa

```python
from housekeeper.pbrl.safety import SafetyShield, ShieldConfig
env = SafetyShield(env)                      # evaluación y despliegue
env = SafetyShield(env, ShieldConfig(enabled=False))   # solo mide, no actúa (línea base de la comparación)
```
`info` añade `policy_action`, `executed_action`, `shield_override` y `fall_detectable`. Si se envuelve con `ComposedRewardWrapper`, la recompensa se calcula con la **acción ejecutada**.
