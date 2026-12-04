# Покрытие CUDA0

Прогон 4 декабря 2026, лог `/tmp/cuda-ops-2026-12-04.log`. Сверка с CPU: 20488 из 20488, падений нет.

Отказ устройства в этот счёт не входит. Строка `not supported [CUDA0]` без CPU означает: тест не сравнивал числа, бэкенд сказал, что случай не берёт.

Таких строк 3963 по операциям ниже. Ещё 3082 отказа совпали с CPU: оба не берут, это не дыра CUDA.

| операция | отказов только CUDA0 |
| --- | ---: |
| FLASH_ATTN_EXT | 1339 |
| IM2COL_3D | 1024 |
| SET_ROWS | 420 |
| CPY | 252 |
| MUL_MAT | 197 |
| MUL_MAT_ID | 193 |
| MUL_MAT_FUSION | 168 |
| OUT_PROD | 160 |
| ADD_ID | 36 |
| GET_ROWS | 24 |
| CONV_2D | 24 |
| ROPE | 20 |
| LIGHTNING_INDEXER | 18 |
| CONCAT | 15 |
| MUL_MAT_PREC_SRC1_BF16 | 12 |
| MUL_MAT_PREC_SRC1_F32 | 12 |
| NORM | 10 |
| L2_NORM | 10 |
| SWIGLU_OAI | 8 |
| REPEAT | 6 |
| ADD | 6 |
| GET_ROWS_BACK | 2 |
| SUM | 2 |
| ACC | 2 |
| XIELU | 2 |
| MUL_MAT_ID_FUSION | 1 |

Крупное. Flash attention отказывает на типах вроде `iq4_nl`, не на `f16`. Сборка была с `GGML_CUDA_FA_ALL_QUANTS=OFF`. Умножение матриц отказывает на `tq2_0`.

Следующий ход: собрать с `GGML_CUDA_FA_ALL_QUANTS=ON` и повторить только `FLASH_ATTN_EXT`. Сервер модели на 18081 при этом не снимать: он держит обе карты.
