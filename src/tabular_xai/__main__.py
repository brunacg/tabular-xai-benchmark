"""Block 00 CLI: configuration validation only."""
import argparse
from .config import ConfigError, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a tabular XAI experiment configuration")
    parser.add_argument("--config", required=True)
    parser.add_argument("--template", action="store_true", help="Allow unset dataset path and target")
    args = parser.parse_args()
    try:
        config = load_config(args.config, require_input=not args.template)
    except ConfigError as exc:
        parser.error(str(exc))
    print(f"Configuration valid ({config['mode']} mode). Block 00 only; no data loaded or training performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
