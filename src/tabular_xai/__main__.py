"""Configuration validation and private data audit."""
import argparse
from .config import ConfigError, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a tabular XAI experiment configuration")
    parser.add_argument("--config")
    parser.add_argument("--all", action="store_true", help="Run all four private stages")
    parser.add_argument("--visualize-run", nargs=3, metavar=("PREDICTIVE", "XAI", "ANALYSIS"))
    parser.add_argument("--analyze-run", nargs=2, metavar=("PREDICTIVE_RUN", "XAI_RUN"), help="Analyze paired completed runs")
    parser.add_argument("--explain-run", help="Completed predictive run directory (trusted local artifacts only)")
    parser.add_argument("--methods", nargs="+", choices=["pfi", "shap", "ale"], default=["pfi", "shap", "ale"])
    parser.add_argument("--dataset-path", help="Optional relocated copy of original dataset")
    parser.add_argument("--template", action="store_true", help="Allow unset dataset path and target")
    parser.add_argument("--audit", action="store_true", help="Write a private descriptive audit")
    parser.add_argument("--predictive", action="store_true", help="Run private nested predictive experiment")
    args = parser.parse_args()
    if args.visualize_run:
        if args.config or args.audit or args.template or args.predictive or args.all or args.explain_run or args.analyze_run or args.dataset_path:
            parser.error("--visualize-run is standalone")
        from .visualization import run_visualization
        print(f"Private figures and tables written to {run_visualization(*args.visualize_run)}")
        return 0
    if args.all and (args.audit or args.template or args.predictive or args.explain_run or args.analyze_run or args.dataset_path):
        parser.error("--all requires only --config")
    if args.analyze_run:
        if args.config or args.audit or args.template or args.predictive or args.explain_run or args.dataset_path:
            parser.error("--analyze-run is a standalone action")
        from .analysis import run_analysis
        print(f"Private analysis written to {run_analysis(*args.analyze_run)}")
        return 0
    if args.explain_run:
        if args.config or args.audit or args.template or args.predictive:
            parser.error("--explain-run is a standalone action")
        from .explainability import run_explanations
        print(f"Private XAI run written to {run_explanations(args.explain_run, args.methods, args.dataset_path)}")
        return 0
    if not args.config:
        parser.error("--config is required unless --explain-run is supplied")
    if args.predictive and (args.audit or args.template):
        parser.error("--predictive cannot be combined with --audit or --template")
    if args.audit and args.template:
        parser.error("--audit and --template are incompatible")
    try:
        config = load_config(args.config, require_input=not args.template)
    except ConfigError as exc:
        parser.error(str(exc))
    if args.all:
        from .workflow import run_all
        print(f"Private workflow written to {run_all(config)}")
    elif args.predictive:
        from .experiment import run_experiment
        print(f"Private predictive run written to {run_experiment(config)}")
    elif args.audit:
        from .data import write_audit, DataError
        try:
            destination = write_audit(config)
        except (DataError, OSError, ValueError, ImportError) as exc:
            parser.error(str(exc))
        print(f"Private audit written to {destination}")
    else:
        print(f"Configuration valid ({config['mode']} mode). No data loaded or training performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
