"""Export/check operation schemas and validate the shared JSON examples."""
import argparse
import inspect
import json
from pathlib import Path
from typing import get_type_hints
from pydantic import TypeAdapter, ValidationError
from . import contract as c

ROOT = Path(__file__).resolve().parent
ports = {}
for interface in (c.Tools, c.App):
    for name, fn in inspect.getmembers(interface, inspect.isfunction):
        if not name.startswith("_"):
            types = get_type_hints(fn, include_extras=True)
            ports[f"{interface.__name__}.{name}"] = (types["args"], types["return"])
ports["Eval.case"] = (c.Case, c.Run)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    schemas = {op: {k: TypeAdapter(t).json_schema() for k,t in zip(("input","output"),pair)}
               for op,pair in ports.items()}
    path = ROOT / "schemas.json"
    if args.export:
        path.write_text(json.dumps(schemas, indent=2) + "\n")
    assert json.loads(path.read_text()) == schemas, "Schema drift: review and re-export"
    count = 0
    covered = set()
    for path in sorted((ROOT / "examples").glob("*.json")):
        for ex in json.loads(path.read_text()):
            op = ex["operation"]
            for index, key in enumerate(("input","output")):
                if key in ex:
                    try:
                        TypeAdapter(ports[op][index]).validate_json(json.dumps(ex[key]))
                    except ValidationError:
                        if ex.get("invalid") != key:
                            raise
                    else:
                        assert ex.get("invalid") != key, f"Invalid example accepted: {path}"
                        covered.add((op,key))
                    count += 1
    assert covered == {(op,key) for op in ports for key in ("input","output")}
    print(f"{len(ports)} operation pairs verified; {count} example payloads checked.")

if __name__ == "__main__":
    main()
