"""Build a self-contained Colab notebook from this project's experiment code."""
import json
from pathlib import Path

cells = []


def cell(source, kind="code"):
    source = source.strip()
    data = dict(cell_type=kind, source=source.splitlines(keepends=True),
                metadata={"id": f"panda-{len(cells)}"})
    if kind == "code":
        compile(source, "<colab>", "exec")
        data.update(execution_count=None, outputs=[])
    cells.append(data)


cell("""
# PandaPickCube · пять опытов PPO на GPU

Выберите GPU в меню «Среда выполнения» и запустите все ячейки. Используйте бесплатный ускоритель.
Модели обучаются с нуля. Данные записываются в /content/panda_gpu. Доступ к Диску не требуется.
После каждого опыта блокнот предложит скачать архив. В конце он подготовит общую копию с графиками.
Повторный запуск в той же сессии пропускает готовые модели.
""", "markdown")
cell(r"""
import os, sys, shutil, subprocess as sp, json, zipfile, time
from pathlib import Path
from google.colab import files
work = Path("/content/panda_gpu")
work.mkdir(exist_ok=True)
os.chdir(work)
if str(work) not in sys.path:
    sys.path.insert(0, str(work))
assert shutil.which("nvidia-smi"), "Сначала выберите GPU в настройках среды выполнения."
gpu = sp.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                       "--format=csv,noheader"], text=True).strip()
print("GPU", gpu, flush=True)
os.environ.update(MUJOCO_GL="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=str(work / "jax_cache"),
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUTF8="1")
def checked(*cmd):
    p = sp.run(list(map(str, cmd)), stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    if p.returncode:
        print(p.stdout[-3500:])
        p.check_returncode()
    return p.stdout
if not shutil.which("uv"):
    checked(sys.executable, "-m", "pip", "install", "-q", "uv")
py = work / "venv/bin/python"
if not py.exists():
    checked("uv", "venv", "--python", "3.12", "venv")
print("Установка зависимостей в отдельное окружение", flush=True)
checked("uv","pip","install","--python",py,"torch==2.8.0","jax[cuda12]==0.6.2",
        "jaxlib==0.6.2","playground==0.1.0","rsl-rl-lib==6.1.0","mujoco==3.5.0",
        "mujoco-mjx==3.5.0","numpy==2.2.6","brax==0.14.2","flax==0.11.2",
        "tensorboard==2.21.0","tensordict==0.14.3","matplotlib","wandb")
Path("requirements-gpu.txt").write_text(sp.check_output(["uv","pip","freeze","--python",str(py)], text=True))
Path("gpu.txt").write_text(gpu)
print(checked(py,"-c","import torch,jax; print(torch.__version__,jax.devices()); assert torch.cuda.is_available() and jax.default_backend()=='gpu'"))
""")
cell("## Исходный код и модель Franka Panda", "markdown")
for file in ["config.py", "device_utils.py", "prepare_assets.py", "train.py", "inference.py", "run_all.py", "analyze.py"]:
    src = Path(file).read_text(encoding="utf-8")
    compile(src, file, "exec")
    assert "'''" not in src
    cell(f"Path('{file}').write_text(r'''{src}''', encoding='utf-8')")
cell(r"""
print(checked(py, "prepare_assets.py"))
from run_all import RUNS
def bundle(names, target):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [*work.glob("*.py"),work/"gpu.txt",work/"requirements-gpu.txt",*(work/"results").glob("*")]:
            if path.is_file():
                z.write(path,path.relative_to(work))
        for name in names:
            for path in Path("logs", name).iterdir():
                if path.is_file() and (path.suffix != ".pt" or path.name == f"model_{RUNS[name]-1}.pt"):
                    z.write(path)
    print(target, Path(target).stat().st_size, "bytes", flush=True)

def experiment(name):
    folder = Path("logs", name)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"model_{RUNS[name]-1}.pt"
    if not checkpoint.exists() and any(folder.glob("model_*.pt")):
        folder.rename(folder.with_name(name + "_interrupted_" + str(time.time_ns())))
        folder.mkdir()
    print("Старт",name, RUNS[name], "итераций", flush=True)
    p = sp.Popen([str(py),"-u","run_all.py","--only",name],stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
    last = -1
    while p.poll() is None:
        latest = max([int(f.stem.split("_")[1]) for f in folder.glob("model_*.pt")],default=-1)
        if latest != last:
            print(name, "чекпоинт", latest, flush=True)
            last = latest
        time.sleep(10)
    if p.returncode:
        print(p.stdout.read()[-1500:])
        for f in folder.glob("*.log"):
            print(f, f.read_text()[-2400:])
        raise RuntimeError(name)
    meta = json.loads((folder/"run.json").read_text())
    assert meta["device"]=="cuda:0" and meta["num_envs"]==4096 and meta["iterations"]==RUNS[name]
    print(name, "секунд", round(meta["seconds"]), (folder/"inference.log").read_text().splitlines()[-1])
    print([x.strip() for x in (folder/"train.log").read_text().splitlines() if "Mean reward:" in x][-1])
    bundle([name], "PandaGPU-"+name+".zip")
""")
for name in ["baseline","max_iters_500","box_target_strong","qpos_strong","no_gripper_box"]:
    backup = f"\ntry:\n    files.download('PandaGPU-{name}.zip')\nexcept Exception as exc:\n    print(exc)"
    cell(f"experiment('{name}')" + backup)
cell("""
print(checked(py,"analyze.py","--source","logs"))
bundle(RUNS,"PandaGPU-results.zip")
files.download("PandaGPU-results.zip")
""")
notebook = dict(nbformat=4, nbformat_minor=0, cells=cells, metadata={
    "accelerator":"GPU","colab":{"name":"PandaPickCube-GPU.ipynb","provenance":[]},
    "kernelspec":{"name":"python3","display_name":"Python 3"}})
Path("PandaPickCube-GPU.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1),encoding="utf8")
