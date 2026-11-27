"""Configuration validation and private data audit."""
import argparse
from .config import ConfigError, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a tabular XAI experiment configuration")
    parser.add_argument("--config", required=True)
    parser.add_argument("--template", action="store_true", help="Allow unset dataset path and target")
    parser.add_argument("--audit", action="store_true", help="Write a private descriptive audit")
    parser.add_argument("--predictive", action="store_true", help="Run private nested predictive experiment")
    args = parser.parse_args()
    if args.predictive and (args.audit or args.template):
        parser.error("--predictive cannot be combined with --audit or --template")
    if args.audit and args.template:
        parser.error("--audit and --template are incompatible")
    try:
        config = load_config(args.config, require_input=not args.template)
    except ConfigError as exc:
        parser.error(str(exc))
    if args.predictive:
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
