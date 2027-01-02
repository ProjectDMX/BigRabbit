"""CLI: python -m bigrabbit.quality {capture,compare,validate} ..."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bigrabbit.quality",
                                     description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    from .capture import add_capture_arguments
    cap = sub.add_parser("capture", help="capture a reference from one build (needs GPU)")
    add_capture_arguments(cap)

    from .compare import add_compare_arguments
    cmp = sub.add_parser("compare", help="compare a build against a reference (gate)")
    add_compare_arguments(cmp)

    val = sub.add_parser("validate", help="validate a reference file")
    val.add_argument("reference")

    args = parser.parse_args(argv)
    if args.command == "capture":
        from .capture import cmd_capture
        return cmd_capture(args)
    if args.command == "compare":
        from .compare import cmd_compare
        return cmd_compare(args)
    from .schema import validate_reference
    try:
        with open(args.reference, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read {args.reference}: {exc}", file=sys.stderr)
        return 2
    errors = validate_reference(data)
    if errors:
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 2
    print(f"{args.reference}: valid schema version {data['schema_version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())