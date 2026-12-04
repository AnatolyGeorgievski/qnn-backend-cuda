# QNN Backend-CUDA

Свой CUDA-бэкенд для llama.cpp. Кладётся на место `ggml/src/ggml-cuda`, как OpenCL-бэкенд кладётся на место `ggml/src/ggml-opencl`.

Цель: пройти все тесты `test-backend-ops` на своей машине. Сейчас в дереве тот исходник, который уже собирается. Это каталог `ggml/src/ggml-cuda` из llama.cpp, тот же `CMakeLists.txt`, что на arc3 (`md5 4c4935c800ab6057038624749df4e94a`). Сервер arc3 поднимает устройство вызовом `ggml_backend_cuda_init` в `qnn-backend-rpc/src/rpc-server.cpp`. Готового cubin в репозитории RPC нет: ядра приходят из этого дерева и из ggml-cuda при сборке.

Заголовок `ggml/include/ggml-cuda.h` остаётся из llama.cpp.

## Наложение

```bash
DEST=ggml/src/ggml-cuda
rm -rf "$DEST"
mkdir -p "$DEST"
cp -a /path/to/qnn-backend-cuda/src/. "$DEST/"
```

Сборка на arc3, две RTX PRO 4000, архитектура `120a`, toolkit `/usr/local/cuda-13.2`:

```bash
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DLLAMA_CURL=OFF
cmake --build build-cuda -j 4
```

На Ampere и Ada `120a` не ставить. Там `86` и `89`.

## Что уже известно

Сборка этого дерева на arc3 живая: llama-server на порту 18081 поднимается с ним. Разделение «тест прошёл / тест не прошёл» по операциям сюда ещё не перенесено. Следующий шаг — прогон `test-backend-ops` и вынос в этот репозиторий только того, что проходит, с тем же видом каталогов, что у `qnn-backend-ocl`: `src/`, ядра, `ChangeLog`.
