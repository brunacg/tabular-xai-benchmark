"""End-to-end orchestration; each stage is independently immutable."""
from pathlib import Path
import subprocess, sys
from ..experiment import run_experiment
from ..explainability import run_explanations
from ..analysis import run_analysis
from ..visualization import run_visualization
from ..experiment.artifacts import new_run, write_json
from ..utils.reproducibility import environment, artifact_hashes
from ..data.loader import sha256_file
from ..config import validate_config


def run_all(config):
    validate_config(config)
    root=Path(config['output']['root']).resolve()
    dest=new_run(root/'workflows'); meta={'status':'running','mode':config['mode'],'stages':{}}
    write_json(dest/'manifest.json',meta)
    try:
        write_json(dest/'environment.json',environment())
        freeze=subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True)
        (dest/'environment-freeze.txt').write_text(freeze,encoding='utf-8')
        def record(name,path):
            path=Path(path).resolve(); meta['stages'][name]={'path':str(path.relative_to(root)),'manifest_sha256':sha256_file(path/'manifest.json')}; write_json(dest/'manifest.json',meta); return path
        p=record('predictive',run_experiment(config)); x=record('xai',run_explanations(p)); a=record('analysis',run_analysis(p,x)); record('visualization',run_visualization(p,x,a))
        meta['status']='complete'
    except BaseException as exc:
        meta.update(status='failed',error_type=type(exc).__name__); raise
    finally:
        meta['artifacts']=artifact_hashes(dest); write_json(dest/'manifest.json',meta)
    return dest
