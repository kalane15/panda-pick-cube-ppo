# Воспроизведение результатов PandaPickCube

## Проверка отчёта без обучения

Склонируйте репозиторий и перейдите в каталог с `analyze.py`. Для проверки достаточно Python 3.12 и пакетов из [requirements-report.txt](requirements-report.txt). В отдельном виртуальном окружении выполните команды ниже. В Windows команда `python` должна указывать на интерпретатор этого окружения.

```sh
python -m pip install -r requirements-report.txt
python analyze.py --source evidence --out recheck
python -m tensorboard.main --logdir evidence --host 127.0.0.1 --port 6006 --load_fast false --samples_per_plugin scalars=10000
```

Сравните `recheck` с [results](results/). В [TensorBoard](http://127.0.0.1:6006/) откройте Scalars, тег `Training/mean_reward`, ось Step. Выберите `baseline` и `max_iters_500` и отключите сглаживание. До шага 499 кривые совпадают. Сервер останавливается сочетанием Ctrl+C.

[analyze.py](analyze.py) проверяет различия конфигураций, считывает награду из TensorBoard и заново вычисляет успех по координатам куба. При наличии консольных журналов после нового запуска он дополнительно сверяет их с этими результатами. Запускайте без флага `-O`. Скрипт не загружает веса в модель. Данные в [evidence](evidence/) относятся к исходным запускам на GPU.

| Данные | Что можно проверить |
|---|---|
| `run.json`, `config.json` | Параметры среды и PPO, сид, бюджет и устройство |
| `events.out.tfevents.*` | Динамика награды и её компонентов |
| `model_N.pt` | Финальные веса. Индекс 499 для 500 итераций и 1000 для 1001 итерации |
| `episodes.csv` | Успех, подъём, награда при проверке и ошибка в каждом эпизоде |
| `paths.npz` | Сцены 42–51. В строке 0 состояние после сброса. Столбцы 0–2, 3–5 и 6–8 содержат координаты куба, захвата и цели в метрах |
| [summary.csv](results/summary.csv) | Пять итогов, отличия от baseline, длительность в секундах и SHA-256 пяти моделей |
| [learning.csv](results/learning.csv) | 4492 точки TensorBoard с компонентами награды до умножения на веса |
| [evaluation.csv](results/evaluation.csv) | 50 эпизодов. `closest_m` — минимальное расстояние с первого шага, `first_near_step` — первый шаг ближе 1,2 см, `near_steps` — число таких шагов, `max_displacement_m` — наибольшее смещение куба от исходной позиции |

**Повтор опыта A.** Анализ использует только полные [данные повтора](evidence/box_target_strong/). Для запуска одного этого опыта в настроенном окружении используйте `python run_all.py --only box_target_strong`. Для просмотра траекторий используйте `np.load("evidence/box_target_strong/paths.npz")` из NumPy.

## Обучение в Google Colab

1. Откройте [PandaPickCube-GPU.ipynb](PandaPickCube-GPU.ipynb) в новой среде Colab и выберите GPU. Первая ячейка проверит доступность ускорителя в PyTorch и JAX.
2. Запустите ячейки по порядку. Блокнот содержит код проекта. Модель Franka Panda загружается из [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/1b86ece576591213e2b666ebf59508454200ca97/franka_emika_panda). Для каждого опыта запускаются `run_all.py --only <имя>`, обучение и оценка на десяти сценах.
3. После каждого опыта проверьте, что архив `PandaGPU-<имя>.zip` скачался и открывается. Его можно забрать из `/content/panda_gpu` до завершения сессии. Последняя ячейка собирает `PandaGPU-results.zip` после всех пяти опытов. Файлы виртуальной машины временные.

На Tesla T4 суммарное время пяти включённых в таблицу вызовов `runner.learn` составило около 5 ч 14 мин. Установка, подготовка среды и инференс занимают дополнительное время. В блокноте зафиксированы ключевые версии. Для точного выбора остальных зависимостей используйте списки ниже. Чтобы обновить блокнот полной серии после редактирования скриптов, выполните `python make_colab.py`.

## Обучение в Linux с CUDA

Основа — [Practice_1, Яндекс Практикум](https://git.sourcecraft.dev/practicum/ap-physicalai-1.git), ревизия `70ea0fe0e039846126bd0f87f38738b710a0d515`. Файлы `config.py` и `device_utils.py` взяты без изменений. В `train.py` добавлены фиксация генераторов случайных чисел, ограничение числа потоков PyTorch, выбор одного веса по имени эксперимента и запись настроек и времени в `run.json`. В `inference.py` добавлен режим `--metrics`. Он использует исходную функцию `rollout_single_episode`, сохраняет траектории и не открывает окно. Веса награды при оценке всегда исходные.

Потребуются Git, Python 3.12, GPU NVIDIA с поддержкой CUDA 12 и EGL. Исходные версии — PyTorch 2.8.0, JAX 0.6.2, MuJoCo и MJX 3.5.0, Playground 0.1.0, RSL-RL 6.1.0. Для baseline и короткого запуска используйте [requirements.txt](requirements.txt), для `qpos_strong` и `no_gripper_box` — [requirements-19.txt](requirements-19.txt), для повтора `box_target_strong` — [requirements-22.txt](requirements-22.txt). Между 17 и 19 декабря изменились версии filelock, onnx, platformdirs, protobuf и wandb. В сеансе 22 декабря дополнительно изменились pygments (2.21.1) и trimesh (5.2.6).

Запускайте в чистой копии без каталога `logs`. Первый блок создаёт три окружения и проверяет GPU.

```bash
set -e
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for day in 17 19 22; do
    req=requirements.txt
    if [ "$day" != 17 ]; then req="requirements-$day.txt"; fi
    python3 -m venv ".venv-$day"
    py=".venv-$day/bin/python"
    "$py" -m pip install -r "$req"
    "$py" -c "import torch,jax; assert torch.cuda.is_available() and jax.default_backend()=='gpu'"
    "$py" prepare_assets.py
done
```

Из того же каталога в том же терминале запустите серию и анализ.

```bash
.venv-17/bin/python run_all.py --only baseline
.venv-17/bin/python run_all.py --only max_iters_500
.venv-22/bin/python run_all.py --only box_target_strong
.venv-19/bin/python run_all.py --only qpos_strong
.venv-19/bin/python run_all.py --only no_gripper_box
.venv-19/bin/python analyze.py --source logs --out results-repeat
```

[run_all.py](run_all.py) вызывает команды из [отчёта](README.md) выбранным интерпретатором с `-u` и пишет консольные журналы. Можно выбрать `--stage train` или `--stage eval`. Если уже есть финальный чекпоинт и длительность в `run.json`, обучение пропускается. Для незавершённых запусков с промежуточными весами скрипт останавливается. Используйте отдельную копию для нового опыта.

## Повторная проверка весов

В подготовленном окружении скопируйте доверенный чекпоинт в отдельную папку, поскольку `--metrics` пишет `paths.npz` и `episodes.csv` рядом с весами. Пример для baseline в Linux

```bash
mkdir -p reevaluation/baseline
cp evidence/baseline/model_1000.pt reevaluation/baseline/
.venv-17/bin/python inference.py --checkpoint reevaluation/baseline/model_1000.pt --episodes 10 --metrics
```

Для просмотра в графическом окне запустите инференс без `--metrics` при доступном графическом контексте. Для записи видео используйте `--record baseline.mp4`.
