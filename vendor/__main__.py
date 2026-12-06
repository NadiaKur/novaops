"""Run the vendor extractor on a source file, traced in Langfuse (one trace per source).

    python -m vendor ../project/novaops-enterprise-agent-dataset/workflows/vendor/sources/formal_vendor_intake.md
    python -m vendor --all          # the three supplied sources
"""

import argparse
import json
import sys

import config
from vendor.traced import SUPPLIED, extract_traced


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", nargs="?")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--type", default=None, help="formal_document | email_chain | call_transcript")
    args = parser.parse_args()
    if args.all:
        jobs = [(config.VENDOR_DIR / "sources" / f"{name}.md", sid, stype) for name, (sid, stype) in SUPPLIED.items()]
    elif args.path:
        from pathlib import Path
        path = Path(args.path)
        sid, stype = SUPPLIED.get(path.stem, (path.stem, args.type or "formal_document"))
        jobs = [(path, sid, args.type or stype)]
    else:
        parser.print_help()
        return 2
    for path, sid, stype in jobs:
        result, trace_id = extract_traced(path.read_text(encoding="utf-8"), sid, stype,
                                          tags=["cli"])
        print(json.dumps(result, indent=1, ensure_ascii=False))
        print(f"-> {sid}: {len(result['missing_required_fields'])} missing required "
              f"{result['missing_required_fields']}  trace={trace_id}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
