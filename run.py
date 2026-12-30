"""Reproduce experiments in a fresh directory; keep the paper's outputs intact."""
import argparse
import csv
import hashlib
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ['results/toy.csv', 'results/air.csv', 'results/ensemble.csv',
          'v2/metrics.csv', 'v2/validation.csv', 'v2/weather_metrics.csv',
          'v2/weather_validation.csv', 'v2/interval.csv']

def verify_files():
    entries = (ROOT / 'SHA256SUMS.txt').read_text('utf8').splitlines()
    for line in entries:
        digest, name = line.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError('File changed: ' + name)
    print('Verified files:', len(entries), flush=True)

def compare(work):
    count = 0
    for name in TABLES:
        def read(folder):
            with (folder / name).open(encoding='utf8', newline='') as fp:
                return list(csv.reader(fp))
        ref, got = read(ROOT), read(work)
        if ref[0] != got[0] or len(ref) != len(got):
            raise ValueError(name + ' shape/header mismatch')
        for i, (a, b) in enumerate(zip(ref[1:], got[1:]), 2):
            if len(a) != len(b):
                raise ValueError(f'{name} row {i}')
            for key, x, y in zip(ref[0], a, b):
                if key == 'ms' or x == y:
                    continue
                if not math.isclose(float(x), float(y), abs_tol=1e-8, rel_tol=1e-8):
                    raise ValueError(f'{name} row {i} {key}: {x} vs {y}')
        count += len(ref)-1
    print(f'OK: {count} rows match the paper archive (timing excluded).')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check','evaluate','train'], nargs='?', default='check')
    mode = parser.parse_args().mode
    verify_files()
    work = ROOT
    if mode != 'check':
        work = Path(tempfile.mkdtemp(prefix=mode+'_',dir=str(ROOT)))
        print('Output:', work, flush=True)
        shutil.copytree(ROOT/'data',work/'data')
        for folder, pattern in [('results','*_4?.npz'),('v2','cond_*.npz'),('v2','w_*.npz')]:
            (work/folder).mkdir(exist_ok=True)
            if mode == 'evaluate':
                for file in (ROOT/folder).glob(pattern):
                    shutil.copy2(file, work/folder)
    def run(name):
        print('Running', name, flush=True)
        cmd = [sys.executable,'-B','-X','utf8',str(ROOT/'src'/(name+'.py'))]
        if mode == 'check':
            subprocess.run(cmd,cwd=work,check=True)
        else:
            with (work/(name+'.log')).open('wb') as fp:
                subprocess.run(cmd,cwd=work,stdout=fp,check=True)
    if mode == 'train':
        for name in ['train','conditional','weather']:
            run(name)
    if mode != 'check':
        for name in ['evaluate','ensemble','compare','uncertainty','figures']:
            run(name)
    run('verify')
    run('report')
    if mode != 'check':
        print((work/'report.log').read_text('utf8'))
        compare(work)

if __name__ == '__main__':
    main()
