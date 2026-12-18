"""Скачать неизменённую авторскую реализацию на фиксированном commit."""
import subprocess
from settings import ROOT, AUTHOR_COMMIT


def main():
    dest = ROOT / "author_code"
    if not dest.exists():
        subprocess.run(["git", "clone", "https://github.com/marcelkollovieh/TSFlow.git", str(dest)], check=True)
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=dest, text=True).strip():
        raise RuntimeError("В author_code есть локальные изменения; не перезаписываю их")
    subprocess.run(["git", "checkout", "--detach", AUTHOR_COMMIT], cwd=dest, check=True)


if __name__ == "__main__":
    main()
