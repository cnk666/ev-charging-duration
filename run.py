"""Run from the extracted package. Use --full to run all 480 fits in a clean work copy."""
import argparse,subprocess,sys,os,shutil
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('--full',action='store_true',help='Recompute the 480 candidates; original cache retained.')
ap.add_argument('--figures',action='store_true',help='Redraw all figures (Windows YaHei fonts).')
ap.add_argument('--retrain-ablation',action='store_true',help='Fit both sets of 61 models from scratch')
args=ap.parse_args()
base=Path(__file__).resolve().parent
def call(name,*flags):
    print('Running',name,flush=True)
    subprocess.run([sys.executable,str(base/name),*flags],cwd=base,check=True)
call('复现/download.py')
call('LightGBM_811_C/compare.py')
call('LightGBM_811_C/mae_reductions.py')
path='LightGBM_811_C_480'
if args.full:
    src=base/path
    path='LightGBM_811_C_480_fresh'
    dst=base/path
    dst.mkdir(exist_ok=True)
    for f in src.glob('*.py'):
        shutil.copyfile(f,dst/f.name)
    os.environ.setdefault('GRID_JOBS','4')
call(path+'/search.py')
call(path+'/evaluate.py')
call(path+'/summary.py')
if args.full:
    import pandas as pd,numpy as np
    def metric(p):
        return pd.read_csv(base/p/'validation_search.csv').sort_values('candidate').validation_mae
    np.testing.assert_allclose(metric(path),metric('LightGBM_811_C_480'),rtol=0,atol=1.e-5)
call('diagnostics.py')
call('cohort.py')
os.environ.setdefault('ABL_JOBS','3')
flags=[] if args.retrain_ablation else ['--cache']
call('逐项特征消融_542轮/ablate.py', *flags)
call('check.py')
if args.figures:
    call('figures.py')
    call(path+'/charts.py')
print('PASS')
