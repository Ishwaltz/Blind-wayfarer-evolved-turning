# Reproducibility record

Verified locally on 20 December 2026 using fresh Python 3.12.3 virtual environments on Linux (AMD Ryzen 7 7435HS, 8 cores / 16 threads). Each repository was installed from its own pinned `requirements.txt`. The later original search ran on Python 3.8.10; this package does not claim bitwise-identical retraining across Python/NumPy versions.

The host exports ROS paths through `PYTHONPATH`. Unsetting `PYTHONPATH` and `PYTHONHOME`, as shown in the README, prevents unrelated host packages from entering the virtual environment. No host ROS packages were changed.

## Verified evidence

| Check | Result |
|---|---|
| Tables 6–7 | Counts, paired means and confidence intervals matched |
| Table 8 | Every branch, exact threshold and leaf matched the saved model/export |
| Final and independent-repeat narratives | Paired counts, reliability changes and efficiency summaries matched |
| Memory / random turns / reduced observations | Reported comparisons matched |
| Turn-stage counts | All 4,000 extracted-tree journeys replayed exactly; 66,111 first and 43,418 repeat commands verified |
| Layout 185 | Both new timeouts and their paired baseline arrivals replayed exactly; trajectories saved |
| Other lost arrivals | Nine right-side exits reproduced from saved coordinates/outcomes |
| Main quick replay | 24 policy outcomes plus six original/wrapped baseline checks |
| Earlier-search quick replay | 18 exact baseline/recurrent/tree outcomes |
| Tests | 11 tests passed |
| Earlier-search statistics | 1,994 / 1,992 / 1,991 escapes and both intervals matched |

**Unresolved wording:** the report says the same gap was tried ten times in each layout-185 timeout. Repeated looping is visible in exact replays, but an operational counting definition was not saved. The precise count is not certified. Neither the report nor numerical outcomes were modified to force agreement.

Full evolutionary training, observation-removal training and the full all-controller final/legacy/repeat suites were **not** rerun during packaging. The 4,000-trial tree replay is a complete verification of that one frozen controller’s final test. The supplied learning curves come from 3,300 archived generation summaries across 51 searches, not new optimisation.

## Verification procedure

`python run_experiment.py --quick` compares outcomes against frozen records and fails on a mismatch. `python reproduce_results.py` rebuilds report tables/figures and checks reported values at their printed precision; original saved confidence limits are checked where supplied. Exact replay checks include cycles, path and terminal coordinates, not just success totals.

`configs/packaging_verification.json` records final commands, exit codes and measured runtimes. Commands were launched from outside the repository to check path independence. Detailed numerical checks are under `results/reproduced/*verification.json`. The expensive `--full` command is provided but is not presented as fully rerun during packaging.

## Data and source integrity

Frozen release assets have an archive SHA-256 and per-file hashes in `configs/assets.json`; the downloader validates both and refuses conflicting overwrites. Smoke/unit-test maps, redundant populations and caches are excluded. `configs/source_manifest.json` records original source hashes and packaged-file hashes; package reconstruction scripts are identified in `configs/packaging_changes.json`.

The original experimental workspaces were read only. A before/after inventory of 88,175 original files found no content, size, modification-time or file-list changes. Virtual environments, Git internals, caches and duplicate archive directories were outside that inventory. No original Git history was imported.

## Interpretation limits

Escape and arrival are different outcomes. Means conditioned on paired successes exclude failures and must be read alongside failure counts. Control cycles are not calibrated seconds. The authors’ original seeds were unavailable, whole-rover clearance is unverified, and the upstream code’s public redistribution licence remains unresolved. See README and NOTICE.

The first simulator run downloads pinned upstream files. If GitHub’s raw-file endpoint fails, the downloader uses GitHub’s contents API for the same commit and verifies the same SHA-256. This addresses connection resets observed during clean-folder installation checks; it does not change experimental code.

Final distribution checks also passed in separate clean folders containing only the Git payload and the downloader patch, using the already-verified dependency environments. Quick demonstrations and table/figure regeneration required neither the original workspace nor the full frozen-input archive. The API fallback was independently exercised for all four upstream files and all checksums matched.
