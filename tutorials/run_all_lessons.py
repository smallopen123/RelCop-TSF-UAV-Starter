"""一键运行全部可执行的入门教程（自动检测是否已安装 PyTorch）。"""
import importlib.util
import subprocess
import sys

LESSONS = [
    ("tutorials/lesson01_why_joint_matters.py", False),
    ("tutorials/lesson02_gravity_frame_and_3d_los.py", False),
    ("tutorials/lesson03_nested_woodbury_copula.py", True),
    ("tutorials/lesson04_annealed_semantic_kd.py", True),
    ("tutorials/lesson05_conformal_aci_risk.py", False),
]


def has_working_torch() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    p = subprocess.run([sys.executable, "-c", "import torch"], capture_output=True)
    return p.returncode == 0


def main():
    torch_ok = has_working_torch()
    print(f"[Starter Runner] Python={sys.version.split()[0]} | PyTorch Ready={torch_ok}\n")
    for path, needs_torch in LESSONS:
        if needs_torch and not torch_ok:
            print(f"[SKIP] {path} (需要先安装可正常加载的 PyTorch，见 requirements.txt)\n")
            continue
        rc = subprocess.call([sys.executable, path])
        if rc != 0:
            raise SystemExit(f"Lesson failed: {path} (rc={rc})")
        print()
    if torch_ok:
        print("[RUN] mini_relcop 极简版端到端训练演示...")
        rc = subprocess.call([sys.executable, "-m", "mini_relcop.minimal_relcop_tsf"])
        if rc != 0:
            raise SystemExit(f"mini_relcop failed (rc={rc})")
    print("ALL READY LESSONS PASSED!")


if __name__ == "__main__":
    main()
