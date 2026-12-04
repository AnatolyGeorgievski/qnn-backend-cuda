# Прогон test-backend-ops

Устройство: arc3, CUDA0, RTX PRO 4000, архитектура 120a. Бинарь `/home/george/src/llama.cpp/build/bin/test-backend-ops`, сборка 14 ноября 2026, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120a`.

Команда полного прогона:

```bash
./build/bin/test-backend-ops -b CUDA0
```

Лог на arc3: `/tmp/cuda-ops-2026-12-04.log`. Процесс `test-backend-ops` pid 255422.

## Уже сошлось

ADD, CUDA0: 167 из 167. Строка `Backend CUDA0: OK`.

«not supported» на паре CUDA0 и CPU не считается падением: обе стороны отказ, тест это пропускает.
