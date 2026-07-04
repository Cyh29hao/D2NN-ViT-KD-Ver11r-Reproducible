# Version Notes / 版本说明

## Selected Release

| Field | Value |
| --- | --- |
| Public repo version | `Ver11r` |
| Source package | `第一阶段成果总结/ver11r_easy_reproduce_package` |
| Underlying experiment line | `ver11_kd_v11_auxhead_best67` |
| Clean reproducible basis | `ver11r_reproducible_clean_best67` |
| Selected because | It is the clean reproducible archive of the best verified Version 11 auxiliary-head KD result |

## Evidence From Local Version Overview

The local version overview marks:

- `ver11_kd_v11_auxhead_best67`: Version 11 auxiliary-head KD, best 67%.
- `ver11r_reproducible_clean_best67`: v11 clean reproducible package, based on the v11 fullyrun_67 result, used as the archive/publish version.

Later branches such as v12/v13/v16 were marked as train-only, options, or unrunned experiments in the same local overview, so they are not used as the public "best verified" release.

## Public Version Boundary

This GitHub release is not a binary checkpoint release. It is a source-and-procedure release:

- Code and notebook: included.
- Smoke scripts: included.
- CPU diagnostic logs/plots: included.
- Dataset files: excluded.
- ViT `.pth` weight: excluded.
- Generated checkpoints: excluded.
- Old teacher/student checkpoint branches: documented but not bundled.

## Result Claims

- The `67%` label refers to the verified local Version 11 line recorded in the version overview and source package naming.
- The included CPU diagnostic run is not a 67% reproduction. It only proves that the public code path can train, evaluate, save histories/checkpoints, and produce meaningful loss/accuracy movement on a 256/256 CPU subset.
- Full-result reproduction should be run on a CUDA GPU using the documented Stage A/B/C workflow.
