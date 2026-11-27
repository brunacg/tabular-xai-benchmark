"""Capture environment, source revision and artifact digests."""
import platform, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from ..data.loader import sha256_file

def environment():
    versions={}
    for name in ('tabular-xai-benchmark','numpy','pandas','scipy','scikit-learn','xgboost','optuna','joblib','pyarrow','PyYAML','shap','numba','matplotlib'):
        try: versions[name]=version(name)
        except PackageNotFoundError: versions[name]=None
    try:
        revision=subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
        dirty=bool(subprocess.check_output(['git','status','--porcelain'],stderr=subprocess.DEVNULL,text=True).strip())
    except (OSError,subprocess.CalledProcessError): revision=dirty=None
    return dict(python=sys.version,platform=platform.platform(),libraries=versions,git_revision=revision,git_dirty=dirty)

def artifact_hashes(root):
    return {p.relative_to(root).as_posix():sha256_file(p) for p in sorted(Path(root).rglob('*')) if p.is_file() and p.name!='manifest.json'}
