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
    "KD_ALLOW_TEACHER_TRAIN_IF_MISSING": "1",
    "KD_TEACHER_TRAIN_EPOCHS": "1",
    "KD_STAGE_A_EPOCHS": "1",
    "KD_RUN_STAGE_B": "0",
    "KD_STAGE_B_EPOCHS": "0",
    "KD_RUN_STAGE_C": "0",
    "KD_STAGE_C_EPOCHS": "0",
    "KD_AUTO_PLOT_HISTORY": "0",
    "KD_AUTO_VISUALIZE_TARGETS": "0",
    "KD_AUTO_SAVE_PLOTS": "0",
    "KD_OUT_DIR": "results_ver11r_teacher_distill_smoke",
}


CODE_CELLS = [2, 4, 6, 8, 10, 12, 14, 16, 17, 19, 20, 22, 23]


def assert_file(path: Path) -> None:
    if not path.exists() or path.stat().st_size <= 0:
        raise AssertionError(f"expected non-empty file: {path}")


def main() -> int:
    for key, value in SMOKE_DEFAULTS.items():
        os.environ.setdefault(key, value)

    os.chdir(ROOT)
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}

    start = time.time()
    print(f"teacher/distill smoke root: {ROOT}", flush=True)
    print("teacher/distill smoke env:", flush=True)
    for key in sorted(SMOKE_DEFAULTS):
        print(f"  {key}={os.environ.get(key)}", flush=True)

    try:
        for idx in CODE_CELLS:
            src = "".join(nb["cells"][idx].get("source", []))
            print(f"\n===== EXEC CELL {idx} =====", flush=True)
            cell_start = time.time()
            exec(compile(src, f"{NOTEBOOK.name}:cell_{idx}", "exec"), ns)
            print(f"===== CELL {idx} OK in {time.time() - cell_start:.1f}s =====", flush=True)

        out_dir = Path(os.environ["KD_OUT_DIR"]).resolve()
        teacher_log = out_dir / "logs" / "teacher_v11_history.json"
        stage_a_log = out_dir / "logs" / "version11_stage_a_auxhead_history.json"
        teacher_ckpt = out_dir / "checkpoints" / "vit_teacher_gray_cifar10_best.pth"
        stage_a_ckpt = out_dir / "checkpoints" / "version11_stage_a_auxhead_best.pth"

        for path in [teacher_log, stage_a_log, teacher_ckpt, stage_a_ckpt]:
            assert_file(path)

        teacher = json.loads(teacher_log.read_text(encoding="utf-8"))
        stage_a = json.loads(stage_a_log.read_text(encoding="utf-8"))
        teacher_hist = teacher.get("history", [])
        stage_hist = stage_a.get("history", [])
        if not teacher_hist:
            raise AssertionError("teacher history is empty")
        if not stage_hist:
            raise AssertionError("stage A history is empty")

        last = stage_hist[-1]
        fixed = float(last.get("fixed_map_loss", 0.0))
        grouped = float(last.get("grouped_map_loss", 0.0))
        ce = float(last.get("ce_loss", 0.0))
        total = float(last.get("train_loss", 0.0))
        if fixed <= 0.0 or grouped <= 0.0 or ce <= 0.0 or total <= 0.0:
            raise AssertionError(
                f"expected positive distillation/CE losses, got fixed={fixed}, grouped={grouped}, ce={ce}, total={total}"
            )

        print("\nTEACHER TRAIN CHECK PASSED", flush=True)
        print(json.dumps(teacher_hist[-1], ensure_ascii=False, indent=2), flush=True)
        print("\nDISTILLATION CHECK PASSED", flush=True)
        print(json.dumps(last, ensure_ascii=False, indent=2), flush=True)
        print(f"\nTEACHER/DISTILL SMOKE PASSED in {time.time() - start:.1f}s", flush=True)
        return 0
    except Exception:
        print("\nTEACHER/DISTILL SMOKE FAILED", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
