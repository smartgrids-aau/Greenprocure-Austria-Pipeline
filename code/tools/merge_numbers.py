"""Add numbers from another script (format of paper_outputs/numbers.json) to numbers.json and numbers.tex.

Usage: python merge_numbers.py PAPER_OUTPUTS_DIR NEW_NUMBERS_JSON LABEL INPUT_FILE...
Refuses keys that already exist with another value. Records LABEL, the sha256 of the new numbers file and of
each INPUT_FILE under meta['added'][LABEL]. Rewrites the block '% added: LABEL' at the end of numbers.tex.
"""
import hashlib, json, sys
from pathlib import Path

po, new, label, inputs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = json.loads((po / "numbers.json").read_text(encoding="utf-8"))
add = json.loads(new.read_text(encoding="utf-8"))
old_keys = set(d.get("meta", {}).get("added", {}).get(label, {}).get("keys", []))
for k, v in add.items():
    if k in d["numbers"] and k not in old_keys and d["numbers"][k]["tex"] != v["tex"]:
        sys.exit(f"key {k} exists with another value")
for k in old_keys - set(add):
    d["numbers"].pop(k, None)
d["numbers"].update(add)
d["meta"].setdefault("added", {})[label] = {"numbers_file": new.name, "numbers_sha256": sha(new),
                                            "inputs_sha256": {Path(p).name: sha(p) for p in inputs}, "keys": sorted(add)}
(po / "numbers.json").write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
tex = (po / "numbers.tex").read_text(encoding="utf-8")
mark = f"% added: {label}\n"
if mark in tex:
    a = tex.index(mark)
    b = tex.find("% added: ", a + len(mark))
    tex = tex[:a] + (tex[b:] if b >= 0 else "")
def macro(k, v):
    return "\\newcommand{\\pn" + k[0].upper() + k[1:] + "}{" + v["tex"].replace("%", "\\%") + "}\n"
tex = tex.rstrip("\n") + "\n" + mark + "".join(macro(k, v) for k, v in sorted(add.items()))
(po / "numbers.tex").write_text(tex, encoding="utf-8")
print(f"{label}: {len(add)} numbers added; numbers.json now {len(d['numbers'])}")
