"""Install just the Panda assets that Playground 0.1.0 uses in this task."""
from importlib.util import find_spec
from pathlib import Path
from shutil import copytree
from subprocess import run
from tempfile import TemporaryDirectory

REVISION = "1b86ece576591213e2b666ebf59508454200ca97"
MODEL = "franka_emika_panda"


def main():
    root = Path(find_spec("mujoco_playground").origin).parent
    target = root / "external_deps" / "mujoco_menagerie" / MODEL
    if (target / "assets").is_dir():
        print("Already installed:", target)
        return
    with TemporaryDirectory() as tmp:
        run(["git", "clone", "--no-checkout", "--filter=blob:none",
             "https://github.com/google-deepmind/mujoco_menagerie.git", tmp], check=True)
        run(["git", "sparse-checkout", "set", MODEL], cwd=tmp, check=True)
        run(["git", "checkout", "--detach", REVISION], cwd=tmp, check=True)
        copytree(Path(tmp) / MODEL, target)
    print("Installed:", target)


if __name__ == "__main__":
    main()
