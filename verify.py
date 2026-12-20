"""Offline replay. Executed inside a private working copy by reproduce.py."""
from pathlib import Path
import hashlib,sys,os,json,shutil,tempfile,subprocess,math
import numpy as np
if not __debug__:raise RuntimeError('Assertions required')
root=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
def same(a,b,path=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:same(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for j,(l,r) in enumerate(zip(a,b)):same(l,r,path+'/'+str(j))
    elif type(a) is float:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1.e-10),(path,a,b)
    else:assert a==b,(path,a,b)
def run(p,script,target=None):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
             MPLCONFIGDIR=str(p/'mpl'),XDG_CACHE_HOME=str(p/'cache'),TMPDIR=str(p))
    if target: (p/target).unlink()
    a=subprocess.run([sys.executable,'-B',script],cwd=p,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
    if a.returncode:raise RuntimeError(a.stdout.decode(errors='replace')[-1600:])
    if target:same(read(root/target),read(p/target),target)
    print('PASS',script,flush=True)
def run_all():
    h=read(root/'files.json')
    for n,v in h.items():
        f=root/n
        if f.is_symlink() or not f.resolve().is_relative_to(root):raise RuntimeError(n)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==v,n
    print('Verified',len(h),'digests',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for n in h:
            if '/' in n:
                (p/n).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(root/n,p/n)
        scores=np.load(p/'feature_panels/feature_means.npy')
        assert scores.shape==(5,8,4,2,2000)
        from importlib.util import spec_from_file_location,module_from_spec
        spec=spec_from_file_location('features',p/'feature_panels/aggregate.py')
        ag=module_from_spec(spec);spec.loader.exec_module(ag)
        for i,s in enumerate(read(p/'feature_panels/outcomes.json')['splits']):
            for j,x in enumerate(s['panels']):
                for k in [0,1]:
                    same(x['main'][k],ag.margins(scores[i,j,:3,k]))
                    same(x['augmented'][k],ag.margins(scores[i,j,:,k]))
        print('PASS 80 feature settings',flush=True)
        for script,target in [
            ('analysis/calibration/join.py','analysis/calibration/scalars.json'),
            ('analysis/calibration/grid.py','analysis/calibration/grid.json'),
            ('analysis/calibration/new_summary.py','analysis/calibration/new_results.json'),
            ('analysis/split_anchor/summarize.py','analysis/split_anchor/summary.json'),
            ('analysis/replay_adamson.py','analysis/adamson.json'),
            ('analysis/calibration/adamson_v3.py','analysis/calibration/adamson_grid_v3.json'),
            ('analysis/ranking/replay.py','analysis/ranking/summary.json'),
            ('analysis/ranking/checks.py','analysis/ranking/checks.json'),
            ('analysis/ranking/ablation.py','analysis/ranking/ablation.json'),
            ('analysis/ranking/triple.py','analysis/ranking/triple.json'),
            ('analysis/ranking/rank_audit.py',None),('analysis/ranking/panels_summary.py','analysis/ranking/panels_summary.json'),
            ('analysis/ranking/verify_panels.py','analysis/ranking/conditional.json'),
            ('analysis/ranking/roles_summary.py','analysis/ranking/roles_summary.json'),
            ('analysis/ranking/power.py','analysis/ranking/power.json'),
            ('analysis/ranking/wide_grid.py','analysis/ranking/wide_grid.json'),('analysis/ranking/gridreport.py','analysis/ranking/gridreport.json'),('analysis/ranking/mixtures.py','analysis/ranking/mixtures.json'),('analysis/ranking/budget_value.py','analysis/ranking/budget_value.json'),('analysis/ranking/halfpool.py','analysis/ranking/halfpool.json'),('analysis/ranking/overlap_v2.py','analysis/ranking/overlap.json'),('analysis/ranking/exclusive_summary.py','analysis/ranking/exclusive_summary.json'),('analysis/transfer/joint_report_v2.py','analysis/transfer/joint_report.json'),('analysis/transfer/rematch20.py','analysis/transfer/rematch20.json'),('analysis/transfer/fresh_review.py','analysis/transfer/fresh_results.json'),('analysis/transfer/fixed_side.py','analysis/transfer/fixed_results.json'),('analysis/transfer/fixed_checks.py',None),('analysis/ranking/figures.py',None)]:
            run(p,script,target)
        for file in ['wide_grid.npz','gridfinal.npz','mixture_flags.npz','halfpool.npz']:
            with np.load(root/'analysis/ranking'/file) as old,np.load(p/'analysis/ranking'/file) as new:
                assert set(old.files)==set(new.files)
                for key in old.files:
                    if old[key].dtype==np.bool_:np.testing.assert_array_equal(new[key],old[key])
                    else:np.testing.assert_allclose(new[key],old[key],rtol=1e-10,atol=1e-10,equal_nan=False)
            print('PASS',file,flush=True)
        for x in (p/'moments/external').glob('moments_*.npz'):
            assert np.load(x)['separation'].min()>.00046
        assert len(list((p/'moments/external').glob('moments_*.npz')))==11
        print('PASS stored margins on all external banks',flush=True)
        for n in ['decision','limits','transfer']:
            assert (p/'figures'/f'{n}.pdf').stat().st_size>8000
        shutil.copytree(p/'figures',root/'figures',dirs_exist_ok=True)
        for fp in (p/'analysis').rglob('*.json'):
            shutil.copyfile(fp, root / fp.relative_to(p))
    print('PASS matched manuscript analyses and regenerated three figures')
if __name__=='__main__':
    if not (root / '_results').is_dir():
        raise SystemExit('Run python reproduce.py to use a temporary working copy.')
    run_all()
