"""One real mixed page on the GPU: Eruku prose with KaTeX equations flowed in.

    python tests/e2e_mixed.py [out_name]

Not part of the CPU suite. Uses the real style image, the two fixture layouts,
and writes the page under data/_test_out/mixed/.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, eruku, mathdoc, profiles

STYLE = config.DATA_DIR / "profiles" / "c1c15dd1fafe" / "style" / "839bdda5ef.png"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "katex_layouts.json"

TEXT = ("The first eigenvalue is {0} which we substitute back into the matrix. "
        "{1} So the matrix is singular and the system has a solution.")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "page"
    fx = json.loads(FIXTURES.read_text(encoding="utf-8"))
    math = [{"display": False, "latex": fx["inline"]["latex"], "layout": fx["inline"]},
            {"display": True, "latex": fx["display"]["latex"], "layout": fx["display"]}]
    tpl = sys.argv[2] if len(sys.argv) > 2 else TEXT
    text = tpl.format(chr(mathdoc.PUA), chr(mathdoc.PUA + 1))
    prof = profiles.load("c1c15dd1fafe")
    t0 = time.time()
    r = eruku.render(prof, text, STYLE, math=math)
    out = config.DATA_DIR / "_test_out" / "mixed"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (name + ".png")
    r["pages"][0].save(path)
    print("seconds %.1f  failed %d  cancelled %s" % (time.time() - t0, r["failed"],
                                                   r["cancelled"]))
    for rep in r["reports"]:
        print("  unit %-60r %.1fs cached=%s ok=%s" % (rep.get("text"), rep.get("seconds", 0),
                                                    rep.get("cached"), rep["ok"]))
    print("rows %d  words %d  units %d" % (r["lines"], len(r["words"]), len(r["reports"])))
    for w in r["words"][:60]:
        print("  word %2d %-12r unit %d row %d box %s" % (w["index"], w["text"], w["unit"],
                                                          w["row"], w["box"]))
    print("math", r["math"])
    print("page", path, r["pages"][0].size)


if __name__ == "__main__":
    main()
