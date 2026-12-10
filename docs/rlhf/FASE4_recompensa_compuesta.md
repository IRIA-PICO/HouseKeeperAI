# Fase 4. Integración de la recompensa aprendida

Código: `housekeeper/pbrl/reward_composition.py`. Comprobación: `housekeeper/scripts/pbrl_check_reward.py` → `results/pbrl/reward_integration/`.
Tests: `housekeeper/tests/test_pbrl.py` (sección *composed reward*).

> **Aviso.** Todo lo que sale con modelos «mock» (pesos puestos a mano) comprueba que la integración funciona y da las herramientas para calibrar un modelo real.
> **No es un resultado de RLHF** y no debe citarse como evidencia de que se han aprendido preferencias.

## 1. La recompensa

```
R_total = R_safety + R_task + λ · R_preference
```

### 1.1 Reparto de los términos actuales (`envs/rewards.py`)

| Componente | Términos | Por qué |
|---|---|---|
| **R_safety** | `fall_reported`, `fall_waiting`, `fall_ignored`, `false_alarm`, `person_collision`, `new_collision`, **`personal_space_floor`** | Obligaciones de seguridad. El suelo de espacio personal es la parte de `too_close` por debajo de 0,6 m (contacto = 0,47 m) |
| **R_task** | `help_delivered`, `help_waiting`, `request_ignored`, `blocking` | Cumplir las peticiones. `blocking` (no estorbar a quien camina) es cortesía obligatoria: `behaviors.py` dice que «no se deja al agente aprenderla» |
| **R_preference** | `comfort`, `too_far`, **`too_close_soft`** (0,6–0,85 m), `unwanted_offer`, `action_change` | Todo lo que describe *cómo* se comporta: distancia, compañía, comodidad, interrupciones y estilo |

Se parte `too_close` en dos (`floor` + `soft`) para que lo que está pegado a la persona siga siendo seguridad aunque el modelo aprendido no lo penalice,
y la franja 0,6–0,85 m sea cuestión de gusto. La suma de los tres grupos **es exactamente la recompensa original**: con `source="manual"` y `λ=1` el total coincide con la de siempre
(`test_manual_source_reproduces_the_original_reward_exactly`, diferencia 0). Hasta que se active la aprendida no cambia nada.

### 1.2 Las tres fuentes de R_preference (`RewardConfig.source`)

| `source` | R_preference | Uso en la fase 6 |
|---|---|---|
| `none` | 0 | control sin preferencias |
| `manual` | los términos manuales, con los pesos de un perfil (`default`, `independent`, `companion`) | **«PPO personalizado mediante recompensas manuales»** |
| `learned` | modelo de recompensa congelado de Iria, normalizado | PPO + RLHF Independent / Companion |

Nunca dos a la vez: en `learned` los términos manuales de preferencia valen 0 (`test_learned_mode_does_not_pay_the_manual_preference_terms_again`).
Los perfiles manuales (`MANUAL_PROFILES`) son **ilustrativos**: banda cómoda 1,3–3,0 m con ofertas muy penalizadas (Independent) y 1,0–1,8 m con bonus doble (Companion). Hay que validarlos con Iria antes de usarlos como línea base.

### 1.3 Perfiles manuales: criterio y congelado (10-12-2026)

**Estado: CONGELADOS el 10 de diciembre de 2026, antes de tener ningún resultado de RLHF.** Un test (`test_manual_profiles_are_frozen`, hash SHA-256
`d4f4d313…a905`) falla si alguien los cambia. Cambiarlos después de ver resultados invalidaría la comparación «manual frente a aprendido».

Criterio con el que se eligieron (y no otro):
1. Solo se tocan los términos de **preferencia**; seguridad y tareas son idénticas en los tres perfiles.
2. Cada perfil se define con dos ideas y nada más: **dónde está la banda de distancia cómoda** y **cuánto molestan las ofertas sin petición**; más la intensidad del bonus y de la penalización por alejarse, en la dirección que se espera del perfil.
3. Independent: banda 1,3–3,0 m, bonus 0,1, penalización por lejanía casi nula, oferta sin petición −2,0. Companion: banda 1,0–1,8 m (acompaña sin agobiar: no premia estar pegado), bonus 0,2, penalización por lejanía fuerte (−0,15/m, máx. −0,5), oferta sin petición −0,3.
4. Comprobación de sentido común antes de congelar (retorno de preferencia en 60 s, 3 episodios por comportamiento, `pbrl_check_reward.py`): el Independent ordena mejor al que mantiene espacio (`s_space` −0,3) y peor al que ofrece sin parar (`s_proactive` −25,6); el Companion ordena mejor al que acompaña a distancia respetuosa (`s_follow`, a 1,5 m: −3,6) que al que se pega (`s_companion`, a 0,9 m: −6,2) y peor al que se aleja (`s_space` −8,6, `s_home` −11,5).
5. Ajuste previo al congelado (mismo día, sin resultados): el Companion pasó de banda 0,85–1,7 a 1,0–1,8 m a petición de Lucía, para que acompañe sin molestar. El hash de arriba es el posterior.
6. No se ajustaron para que ningún sistema ganase. No se han visto resultados de entrenamiento con ellos.

Revisión permitida **una sola vez**: si los datos humanos de Iria contradicen claramente un perfil (por ejemplo, los evaluadores «independientes» no penalizan estar cerca), se cambia, se deja constancia aquí con fecha y motivo y se actualiza el hash.

## 2. No premiar dos veces lo mismo (4 mecanismos)

1. **Reparto**: cada término está en un solo grupo (test de partición).
2. **Máscara de características**: el modelo de Iria recibe 29 características y 5 de ellas son **eventos que ya paga R_task**
   (`help_delivered`, `request_ignored`, `help_waiting_time`, `blocking_person`, `person_gave_up_walking`). Se ponen a 0 antes de dárselas, así solo puede juzgar estilo
   (`test_model_never_sees_the_events_already_paid_by_task_and_safety`).
3. **Puerta**: R_preference = 0 mientras la persona está caída y cuando la acción es `ALERT`. Los clips no tenían caídas, así que el modelo no tiene datos ahí y su salida sería
   extrapolación; en una emergencia solo cuenta R_safety. Además evita que una recompensa aprendida premie `ALERT` en falso.
4. **Escala** (siguiente sección).

## 3. Normalización y escala de la recompensa aprendida

La salida del modelo tiene una escala arbitraria (un logit de Bradley-Terry). `Normalizer`:

```
z = clip((raw − media) / desviación, −3, +3) ;   R_pref_aprendida = escala · z
```

- `media` y `desviación`: de la salida cruda sobre **comportamientos de referencia** (los 10 asistentes de Iria y políticas degeneradas; semillas 51000+), sin contar pasos con puerta cerrada.
- `clip` ±3: unos pocos valores extrapolados no pueden dominar el retorno.
- `escala`: la desviación por paso de los términos manuales que sustituye. Así **λ = 1 significa «tan fuerte, por paso, como las preferencias manuales»**.
- Se guarda en `normalizer.json` junto al modelo y es obligatorio: sin él, `ComposedReward` no arranca.

Resultado con los mocks (3 episodios × 18 comportamientos):

| | Independent (mock) | Companion (mock) |
|---|---|---|
| Desviación por paso, manual / aprendida (λ=1) | 0,413 / 0,407 | 0,253 / 0,253 |
| Valores recortados | 1,0 % | 0,0 % |
| Pasos con la puerta cerrada | 5,1 % | 5,1 % |
| Dispersión entre comportamientos del retorno de 60 s: tarea+seguridad / preferencia(λ=1) | 14,5 / 16,6 | 14,5 / 11,9 |
| λ donde ambas dispersiones se igualan | **0,87** | **1,21** |

### Lo importante que se ve aquí (y hay que defender)
**Igualar la fuerza *por paso* no iguala la fuerza *por episodio*.** Los términos de preferencia suenan los 60 pasos; las obligaciones son eventos raros (una petición = +10).
Con λ=1 la preferencia ya **empata o supera** a las obligaciones en lo que distingue unos comportamientos de otros (cociente ≈ 1). Por eso λ no puede partir de 1:

*Prueba de trampa* (`hacking_probe`, mock Independent): con λ=1 la política degenerada «`MOVE_AWAY` siempre» (no atiende peticiones, tarea −8,5) iguala en retorno total al mejor
asistente de referencia (+23,0 frente a +23,0), y con λ=2 lo supera (+54,7 frente a +33,7). Con λ=0,5 el mejor de referencia gana (+17,6 frente a +7,1) y con λ=0,25 gana por mucho. Con el mock Companion el patrón
es el mismo, con «`APPROACH` siempre» (λ=1: +5,6 frente a +27,1: aún gana la referencia; λ=4: +48,8 frente a +65,5: se acerca).

Consecuencia para la fase 5: **barrer λ ∈ {0,1; 0,25; 0,5; 1}** y exigir, antes de entrenar con un λ, que `hacking_probe` muestre un margen claro del mejor comportamiento de referencia sobre cualquier degenerado.
(Con el modelo real de Iria las cifras cambiarán; el procedimiento es el que vale.)

## 4. Contrato con Iria (propuesta a acordar)

`DATA_CONTRACT.md` fija la entrada del modelo: `transition_features(obs, action, info)` (29 características, `rlhf-features-1`). Lo que falta es el formato de la carpeta del modelo:

```
models/rlhf/<nombre>/
    config.json     {"kind": "linear"|"mlp", "feature_schema": "rlhf-features-1", "feature_names": [...29...],
                     "activation": "tanh"|"relu", "is_mock": false, "profile": "independent", "trained_on": "..."}
    weights.npz     linear: w, b      mlp: W0, b0, W1, b1, ... (la última capa devuelve 1 número)
                    opcional: input_mean, input_std
    normalizer.json (lo genera Lucía: calibrate_normalizer)
```
`load_reward_model(carpeta)` lo carga con numpy (pesos de solo lectura ⇒ congelado, no requiere torch en el entrenamiento PPO) y **falla** si el esquema o los nombres de las características no coinciden con los del entorno.
Si Iria prefiere guardar en PyTorch, que exporte a este formato (una función de 10 líneas).

Peticiones concretas a Iria:
1. **Entrenar sin las 5 características de obligación** (`OBLIGATION_FEATURES`) o aceptar que se enmascaren. Así lo que el modelo ve al entrenar es lo que verá en PPO. Si no, hay una pequeña diferencia de distribución.
2. **Un modelo por perfil** (`reward_independent`, `reward_companion`) con la misma arquitectura y el mismo esquema.
3. Si es posible, un **conjunto de modelos** (varias semillas): la discrepancia entre ellos avisa cuando PPO se sale de donde el modelo sabe, y es la mejor defensa contra el engaño a la recompensa.
4. Precisión en validación y fecha de congelado. El modelo no cambia mientras dura un entrenamiento PPO.

## 5. Cómo se usa

```python
from housekeeper.pbrl.reward_composition import ComposedRewardWrapper, RewardConfig, COMPOSED_INFO_KEYWORDS
from housekeeper.pbrl.safety import SafetyShield          # solo para evaluar/desplegar

cfg = RewardConfig(source="learned", lam=0.25, reward_model="models/rlhf/reward_independent")
env = ComposedRewardWrapper(env, cfg)                      # dentro del Monitor de SB3
env = Monitor(env, info_keywords=COMPOSED_INFO_KEYWORDS)   # registra los 4 retornos por episodio
```

`info` registra por separado, en cada decisión: `reward_safety`, `reward_task`, `reward_preference`, `reward_total` y los acumulados `episode_reward_*`; además `reward_preference_raw`
(salida cruda del modelo), `reward_gate`, `reward_original` (lo que habría pagado el entorno) y `reward_model_is_mock`. `reward_terms` se rellena con los nombres `safety/…`, `task/…`, `preference/…`,
de modo que `CurriculumCallback` los muestra en TensorBoard sin tocarlo.

Prueba de humo (128 pasos de PPO con el modelo mock): 2 episodios terminados, sumas registradas y **pesos del modelo idénticos antes y después** (hash).

## 6. Pendiente de esta fase
- Cargar el modelo real de Iria, calibrar su `normalizer.json` y repetir `pbrl_check_reward.py` con él.
- Decidir con Iria las 4 peticiones de la sección 4.
- Validar con ella (o con datos humanos) los perfiles manuales.
