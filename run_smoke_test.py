from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "ver11r_easy_reproduce.ipynb"


SMOKE_DEFAULTS = {
    "MPLBACKEND": "Agg",
    "KD_BATCH_SIZE": "2",
    "KD_NUM_WORKERS": "0",
    "KD_SMOKE_TRAIN_SUBSET": "2",
    "KD_SMOKE_TEST_SUBSET": "2",
    "KD_STAGE_A_EPOCHS": "1",
    "KD_STAGE_B_EPOCHS": "1",
    "KD_RUN_STAGE_C": "0",
    "KD_STAGE_C_EPOCHS": "0",
    "KD_AUTO_PLOT_HISTORY": "0",
    "KD_AUTO_VISUALIZE_TARGETS": "0",
    "KD_AUTO_SAVE_PLOTS": "0",
    "KD_OUT_DIR": "results_ver11r_smoke",
}


CODE_CELLS = [2, 4, 6, 8, 10, 12, 14, 16, 17, 19, 20, 22, 23]


def main() -> int:
    for key, value in SMOKE_DEFAULTS.items():
        os.environ.setdefault(key, value)

    os.chdir(ROOT)
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}

    start = time.time()
    print(f"smoke root: {ROOT}", flush=True)
    print(f"smoke notebook: {NOTEBOOK.name}", flush=True)
    print("smoke env:", flush=True)
    for key in sorted(SMOKE_DEFAULTS):
        print(f"  {key}={os.environ.get(key)}", flush=True)

    try:
        for idx in CODE_CELLS:
            cell = nb["cells"][idx]
            src = "".join(cell.get("source", []))
            print(f"\n===== EXEC CELL {idx} =====", flush=True)
            cell_start = time.time()
            exec(compile(src, f"{NOTEBOOK.name}:cell_{idx}", "exec"), ns)
            print(f"===== CELL {idx} OK in {time.time() - cell_start:.1f}s =====", flush=True)
    except Exception:
        print("\nSMOKE FAILED", flush=True)
        traceback.print_exc()
        return 1

    print(f"\nSMOKE PASSED in {time.time() - start:.1f}s", flush=True)
    out_dir = Path(os.environ["KD_OUT_DIR"]).resolve()
    print(f"smoke outputs: {out_dir}", flush=True)
    for path in sorted(out_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(ROOT)} ({path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
