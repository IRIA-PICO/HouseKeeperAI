# Modelos de recompensa (Bradley-Terry): Independent y Companion

Código: `housekeeper/rlhf/reward_model.py`. Tests: `housekeeper/tests/test_reward_model.py`.

## Resultado con votos reales (30-12-2026): versión preliminar
CSV de la web del 30-12-2026: 609 filas, 355 marcadas `real`, de 21 sesiones. Se descartan dos sesiones que no son evaluaciones válidas: una automática de cuando se probó la web (15 respuestas en 2 s, todas con `response_ms = 15000`) y otra que votó siempre la izquierda en 1 s. Quedan **19 personas y 307 votos utilizables** (descontados también 18 «no lo sé»).

| | Independent (9 personas, 146 votos) | Companion (10 personas, 161 votos) |
|---|---|---|
| Acierto en test, modelo elegido (MLP) | 38 % [25, 54] | 60 % [45, 73] |
| Acierto en test, lineal | 41 % [27, 57] | 60 % [45, 73] |
| Dejando fuera un escenario cada vez, MLP / lineal | 53 % / 49 % | 53 % / 60 % |
| Perfil manual de Lucía en test | 49 % | 56 % |
| Lo que vota la mayoría de los demás acierta el voto de cada persona | 48 % | 50 % |

- **Ninguno de los dos predice de forma demostrable mejor que el azar.** Independent no muestra señal; Companion, como mucho, una señal débil.
- La causa principal está en los datos: ante la misma pareja las personas no coinciden entre sí. Ni un modelo perfecto por pareja pasaría del 66 % en estos votos.
- Companion elige el clip más cercano el 61 % de las veces e Independent el 42 %. Va en la dirección esperada, pero con 19 personas puede ser casualidad (permutación por persona, p = 0,20).
- La rejilla de L2 se amplió hasta 100 después de ver el primer resultado, porque Independent elegía el extremo. Los modelos MLP elegidos no cambiaron.
- El modelo sirve para poner en marcha el fine-tuning, no como evidencia de preferencias aprendidas.

## Cómo se usa
```
python -m housekeeper.scripts.train_reward_models --votes votos.csv        # votos reales -> models/rlhf/
python -m housekeeper.scripts.plot_reward_models models/rlhf               # gráficas (necesita matplotlib)
python -m housekeeper.scripts.check_reward_integration --models models/rlhf   # normalizer.json + prueba con PPO
python -m housekeeper.scripts.train_reward_models --synthetic              # comprobación con votos simulados -> runs/
```
El CSV de votos no se sube a git: contiene las respuestas de los participantes.

## Formato de los votos
El CSV de `Store.to_csv()` (Preference Lab) más dos columnas:

`judgment_id, presentation_id, set_name, participant, profile, pair_id, left_trajectory, right_trajectory, choice, preferred_trajectory, response_ms, watched_fully, answered_at, synthetic, vote_type, session_complete`

| Voto | Qué se hace |
|---|---|
| `vote_type` distinto de `real`, o sin esa columna (los 17 primeros) | se descarta |
| respuesta en menos de 10 s (cada clip dura 12 s) | se descarta |
| sesión pasada en `--exclude-participants` | se descarta |
| `synthetic=1` | se descarta (y al revés: `--synthetic` no acepta votos humanos) |
| `choice=unsure`, `watched_fully=0` | se descarta |
| la pareja tiene `exclusion` en `pairs.json` | se descarta |
| la misma persona repite la misma pareja | cuenta solo el primero |
| `choice=equal` | empate: objetivo 0,5 |
| `session_complete=0` | se usa y se cuenta en el informe |

## Modelo
- Recompensa por decisión `r(x)`, con `x = transition_features(obs, action, info)`. Un clip vale `R = Σ r(x_t)` y `P(A preferido) = sigmoid(R_A − R_B)`.
- **Lineal**: `r = w·z`, con regularización L2. **MLP**: una capa tanh de 16 unidades, media de 5 semillas. Esa media se guarda como una sola MLP equivalente.
- Las 5 características de obligación valen 0 y las decisiones con `ALERT` o caída no cuentan, igual que en `ComposedReward`.
- Una característica que nunca varía en los clips de entrenamiento tiene peso 0 (`never_seen_features` en el informe).
- Datos separados por escenario con el `split` de `pairs.json`. Se entrena con train, se elige la regularización y la época con val, y test solo se mide. El programa se para si un escenario o un clip está en dos partes.
- Se entrega el lineal salvo que la MLP mejore la log-loss de val en más de 0,01.

## Qué se guarda en `models/rlhf/`
- `reward_independent/` y `reward_companion/`: el modelo elegido, en el formato de `FASE4_recompensa_compuesta.md` §4 (`config.json`, `weights.npz`). También `_linear` y `_mlp`.
- `normalizer.json`: lo genera `check_reward_integration` con la función de Lucía. Al reentrenar se borra, porque depende de los pesos.
- `report_<perfil>.json`: métricas, votos descartados, pesos, curvas y predicción por pareja. `figures/`: gráficas.

## Cómo leer los resultados
- **accuracy**: votos no empatados que el modelo acierta (50 % = azar), con intervalo de Wilson. Varios votos de una misma persona o pareja no son independientes, así que el intervalo real es algo más ancho.
- **log-loss**: incluye empates; 0,693 = azar.
- **leave_one_scenario_out**: deja fuera un escenario cada vez. Es más estable que test, pero la regularización se eligió viendo parte de esos datos.
- **manual profile**: cuántos votos acierta el perfil escrito a mano por Lucía, sin entrenar.
- `status = preliminary` con menos de 100 votos no empatados en train o menos de 30 en test.

## Cuántos votos hacen falta (estimación con votantes simulados)
Las 25 parejas de `participants_v1` que se votan (15 train, 4 val, 6 test), 15 votos por persona, 6 repeticiones. Correlación con la recompensa verdadera en escenarios de test, media (peor caso):

| Personas por perfil | Votos de train | Independent lineal | Independent MLP | Companion lineal | Companion MLP |
|---|---|---|---|---|---|
| 5 | 45 | 0,64 (0,34) | 0,79 (0,56) | 0,68 (0,27) | 0,80 (0,63) |
| 10 | 85 | 0,76 (0,57) | 0,87 (0,72) | 0,69 (0,30) | 0,84 (0,75) |
| 15 | 125 | 0,74 (0,49) | 0,87 (0,73) | 0,69 (0,41) | 0,84 (0,58) |
| 20 | 170 | 0,76 (0,51) | 0,86 (0,71) | 0,73 (0,45) | 0,84 (0,62) |
| 40 | 345 | 0,87 (0,71) | 0,91 (0,88) | 0,79 (0,57) | 0,89 (0,85) |

- De 10 a 20 personas apenas mejora: limitan más las 15 parejas de train que el número de votantes.
- La MLP sale mejor que la lineal porque promedia redes y para a tiempo con val. La elección entre las dos se hace con solo 4 parejas de val, así que es ruidosa.
- Con 10 personas el modelo queda marcado `preliminary` (menos de 100 votos en train); con unas 15 deja de estarlo.
- Las personas reales discrepan más que las simuladas, así que esto es un mínimo.
