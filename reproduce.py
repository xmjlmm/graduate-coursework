"""在临时目录复算，保留仓库中的基准数据。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import csv
import math

root = Path(__file__).resolve().parent

def match(left, right):
    if left == right:
        return True
    if len(left) == 9 and left.startswith('0') and left.isdecimal():
        return False
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-10)
    except ValueError:
        return False

def verify(work, filename):
    with (root/filename).open(encoding="utf-8-sig", newline="") as a, (work/filename).open(encoding="utf-8-sig", newline="") as b:
        for n,(expected, actual) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True),1):
            for x,y in zip(expected,actual,strict=True):
                if not match(x,y):
                    raise ValueError(f"{filename} row {n}: {x} != {y}")
    print(f"OK {filename}")

if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        work=Path(folder)
        for script in ("experiment.py","exact_check.py","hetero.py","separate.py"):
            subprocess.run([sys.executable,"-X","utf8",str(root/script)],cwd=work,check=True)
        for name in ("trials","summary","load","exact_values","exact_gaps","hetero","separate"):
            verify(work,name+".csv")
        if "--figures" in sys.argv:
            subprocess.run([sys.executable,str(root/"graphs.py")],cwd=work,check=True)
            from PIL import Image,ImageChops
            for i in range(1,6):
                path=Path("figures")/f"fig{i}.png"
                with Image.open(work/path) as a, Image.open(root/path) as b:
                    if a.size!=b.size or ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox():
                        raise ValueError(f"Image differs: {path}")
                print(f"OK {path}")
