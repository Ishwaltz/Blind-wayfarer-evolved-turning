# Blind-Wayfarer: evolved turning

## 1. Research question

Can evolutionary policy search identify a simple adaptive turn rule that improves efficiency using limited sensing?

## 2. Motivation

Learn from complete journeys, extract a small deployable tree, and test both aggregate improvement and losses on baseline-successful trials.

## 3. Experimental setup

Training: 2,000 layouts ×2 noise trials; selection: 500×2; final: 1,000×4; legacy reproduction: 500×2; independent repeat: 1,000 new layouts ×4. Half of each generated split uses the public generator; the other half covers isolated trunks, clustered trunks, narrow passages and concave pockets. Exact family counts, seed offsets and generation parameters are in `configs/experiment.json` and `src/engine.py`.

**Escape:** crossing the destination line or another boundary. **Destination success (arrival):** crossing the goal line, y < 0. **Wrong-boundary exit:** leaving through a side or the bottom; an escape, but not an arrival. **Timeout:** reaching 8,100 controller iterations; the separate 20,000-pixel path cap is also a failure. **Control cycle:** one controller iteration, not measured physical time. Larger recovery angles cost no extra cycles in this simulator. **Paired comparison:** same forest and trial seed; efficiency includes only pairs satisfying the success criterion stated below. A new failure is a trial the baseline completed but the candidate did not.

Table 7 efficiency uses actual travelled pixels ×0.05 m, only where both policies reached the destination. Stratified layout bootstrap intervals use 5,000 resamples and seed 84021. Reported 95% intervals are descriptive; the original protocol also calculates 97.5% intervals for its two primary efficiency claims.

## 4. Methods and controller logic

The selector chooses from 10°–50° in 5° steps **at every recovery pivot**, including repeats within one recovery. This differs from the handwritten rules, which hold one angle for a complete recovery. Forest-Pledge still controls reversal, probing, waypoint actions and the turn counter. A fresh blockage reading is taken before each recovery command.

Observation: heading error, heading change since the previous pivot, forward-command cycles, elapsed cycles, current blockage, previous angle, signed turn counter and first-pivot flag. Log scaling and trigonometric heading encoding are defined exactly in `src/policies.py`. Position, forest label and future outcomes are excluded.

Three independent searches each train a feedforward and a recurrent 16-unit policy: population 64, 150 generations, 256 paired training scenarios per generation. The best eight are checked on selection layouts every ten generations. Three depth-three tree searches use population 32 for 100 generations. Extraction fits trees to the learned policy’s training actions; selection chooses the final tree. Separate observation-removal searches use their recorded budget.

Fitness first ranks new escape failures, new arrival failures and total arrival failures, then destination-budgeted cycles; failed arrivals cost 8,100 cycles. A secondary exploration ranking is also retained. This is evolutionary optimisation, not online look-ahead during deployment. A recurrent state resets for every journey. The exact extracted tree is in `results/reference/simple_rule/rule.json` and a dependency-free implementation in `rule.py`.

| Elapsed cycles since pivot | Next condition | Final test | True | False |
|---|---|---|---:|---:|
| 1 | Previous angle ≤35° | cos(heading error) ≤0.3416828066110611 | 40° | 45° |
| 1 | Previous angle >35° | — | 35° | 35° |
| ≥2 | sin(heading change) ≤0.11254973709583282 | Forward-command cycles ≤65 | 10° | 30° |
| ≥2 | sin(heading change) >0.11254973709583282 | Blocked before pivot | 20° | 15° |

The machine-readable tree retains the exact feature thresholds and float32 encoding; use it for numerical replication.

## 5. Installation

Tested on Linux with Python 3.12.3. Dependencies are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH PYTHONHOME  # prevent unrelated ROS/system packages entering this environment
python -m pip install -r requirements.txt
```

The quick demonstration uses included frozen inputs. On its first run it downloads four unchanged simulator files from the pinned upstream commit and checks their SHA-256 hashes. Numerical table regeneration needs no upstream download. Full simulations use the release asset:

```bash
python download_assets.py
# Alternatively, download frozen-inputs.zip from Releases, then:
python download_assets.py --archive /path/to/frozen-inputs.zip
```

Automatic private-release downloading uses an authenticated GitHub CLI (`gh`); manual download needs only your browser. Both routes check the archive and every extracted file against `configs/assets.json`. No original workspace or sibling repository is required.

## 6. Quick start

```bash
python run_experiment.py --quick --workers 4
python -I -m pytest tests -q
```

The quick run checks 24 saved policy outcomes plus six original/wrapped-baseline equivalence checks. It does not train.

## 7. Reproducing the reported results

```bash
python reproduce_results.py
# Evaluate frozen policies; no fitting:
python run_experiment.py --evaluate --split final --workers 4
python run_experiment.py --evaluate --split legacy --workers 4
python run_experiment.py --evaluate --split information_confirmation --workers 4
# Full original training, extraction, selection and testing:
python run_experiment.py --train --workers 20
# --full is an alias for --train.
```

The earlier recurrent search is also preserved as a separate protocol:

```bash
python src/earlier_search/evaluate_saved.py --quick
python src/earlier_search/evaluate_saved.py --split new_test
python src/earlier_search/evaluate_saved.py --split original_test
python src/earlier_search/run_pipeline.py --phase all --workers 20
```

The first three commands use saved models. The last performs the earlier search from scratch, using `configs/earlier_search.json` and the supplied frozen maps. It is separate from the later full-journey protocol.

Full training originally took 156,829 seconds (43.6 hours) with 20 CPU workers on Python 3.8.10. It was not rerun while packaging. GPU hardware is unnecessary. Recorded throughput was 329 episodes/s at 20 workers; 24 and 28 were slower. Runtime depends on CPU and workload; the measured local 4,000-trial tree audit took 47 seconds at eight workers. Allow several GB of RAM and extra disk space for training checkpoints.

| Report item | Saved evidence in `results/reference/` | Regenerated output |
|---|---|---|
| Tables 6–7 | `episodes/final/`, `episodes/information_confirmation/` | `table_6_tree.csv`, `table_7.csv` |
| Table 8 | `simple_rule/` | `table_8.json` |
| Losses, memory, observations | `episodes/`, `turn_audit/` | `lost_arrivals.csv`, `additional_comparisons.json` |
| Earlier search | `earlier_search/` | `earlier_search.json` |

All numerical outputs go to `results/reproduced/`. Learning-curve summaries retain all 3,300 saved generations across 51 searches without redundant population checkpoints. Frozen models can be evaluated without recreating training. Treat pickle files as executable inputs; load only the supplied trusted files.

## 8. Main quantitative results

| Final test | Fixed 30° | Learned feedforward | Extracted tree |
|---|---:|---:|---:|
| Escapes /4,000 | 3,997 | 3,997 | 3,995 |
| Arrivals | 3,930 | 3,984 | 3,980 |
| Arrivals gained / lost | — | 62 / 8 | 61 / 11 |
| Path saved, paired arrivals (m) | — | 1.21 [0.63, 1.76] | 1.46 [0.97, 1.97] |
| Cycles saved, paired arrivals | — | 6.98 [−1.69, 15.05] | 11.55 [4.18, 19.16] |

Brackets are 95% intervals. The tree improved the average but did not meet the zero-new-failure requirement. Its independent repeat saved 1.46 m and 12.32 cycles on 3,930 paired arrivals, while losing eight baseline arrivals. Neither recurrence nor a previous-command-only policy established a general improvement.

## 9. Representative figures

![Tree efficiency and forest groups](figures/tree_efficiency.png)

![Two verified layout-185 timeouts](figures/layout185_timeouts.png)

![Recorded training progress](figures/learning_curves.png)

## 10. Limitations and known discrepancies

The authors’ original seeds and trial-level results were unavailable. “Original” layouts here mean the saved local reproduction layouts, not verified published scenarios. The 8×8-pixel rover represents 0.4×0.4 m at 0.05 m/pixel. The simulator’s point-based collision checks do not certify whole-body clearance. No result establishes a universal reliability guarantee or a reduction in measured robot travel time.

All ten learned candidates lost at least one baseline arrival. The tree’s two new timeouts occur on layout 185; nine other lost arrivals are right-boundary exits. These outcomes were verified. The report’s exact wording “the same gap ten times” is **not independently verified**: the saved report supplies no operational definition for counting gap revisits. Repeated looping is reproduced; no arbitrary counting threshold is substituted to force ten. Earlier-search statistics use a different bootstrap (equal-weight successful-layout means), retained in `src/earlier_search/evolution.py`. Additional observation-removal and family comparisons remain exploratory.

## 11. Repository structure

`src/` contains controllers and analysis; `configs/` contains protocols, seeds and provenance; `results/reference/` contains frozen evidence and models; `results/reproduced/` contains regenerated summaries; `figures/` contains plots; `data/` contains small frozen demonstrations. Fresh simulations write to ignored `results/reruns/`. Virtual environments, runtime caches and full input assets are excluded from Git.

## 12. References and acknowledgements

Xu, Y., Zauner, K.-P. and Tarapore, D. (2025). *Blind-Wayfarer: A Minimalist, Probing-Driven Framework for Resilient Navigation in Perception-Degraded Environments.* [Paper](https://arxiv.org/abs/2503.07492); [upstream simulator](https://github.com/Xu-Yanran/blind_wayfarer), commit `ecd1764bcbc4888c280a1c62b4cf1b4c4bb1ab62`.

Research and report: Khushi Mhamane, *Adaptive Recovery Turning in Blind-Wayfarer*, December 2026. Upstream attribution and the unresolved licensing status are recorded in `NOTICE.md` and `LICENSE`. `configs/source_manifest.json` maps archived source files to this package; `configs/identifier_mapping.json` preserves historical experiment names.

## 13. Related experiment repositories

- [Blind-wayfarer-reproduction](https://github.com/Ishwaltz/Blind-wayfarer-reproduction)
- [Blind-wayfarer-feedback-rules](https://github.com/Ishwaltz/Blind-wayfarer-feedback-rules)
- [Blind-wayfarer-adaptation-analysis](https://github.com/Ishwaltz/Blind-wayfarer-adaptation-analysis)
- [Blind-wayfarer-evolved-turning](https://github.com/Ishwaltz/Blind-wayfarer-evolved-turning)
