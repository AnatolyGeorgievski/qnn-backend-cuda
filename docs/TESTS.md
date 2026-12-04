# Прогон test-backend-ops

Устройство: arc3, CUDA0, RTX PRO 4000, архитектура 120a. Бинарь `/home/george/src/llama.cpp/build/bin/test-backend-ops`, сборка 14 ноября 2026, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120a`.

Команда:

```bash
./build/bin/test-backend-ops -b CUDA0
```

Лог на arc3: `/tmp/cuda-ops-2026-12-04.log`.

## Итог

4 декабря 2026. CUDA0: 20488 из 20488. Строка `Backend CUDA0: OK`. Падений нет.

ADD внутри этого прогона: 167 из 167.

«not supported», когда отказ и у CUDA0, и у CPU, в счёт не входит.
