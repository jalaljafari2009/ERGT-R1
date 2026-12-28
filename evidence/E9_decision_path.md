# E9 · Tracing a decision in A3

[Evidence index](../00_READ_FIRST.md) · [Records and commands](../revision/results/decision_path/README.md) · [Evaluation code](../revision/common/decision_path.py)

Can a second solver recover the answer from the events ERGT admitted? Does the answer follow a change to a fact in the text? These checks extend the [comparison of decision rules](E1_decoders.csv) and [fixed-weight interventions](A3_error_sources.csv). They use the single-path rule and the same four frozen ERGT readers (21101, 22307, 23509 and 24733).

The short panel contains 4- and 8-hop development inputs. The long panel contains only the 32-hop subset of `dev_long`. Each panel has 512 supported questions and 256 that require abstention. Removing the mesh repeats the long panel. A decision can be A, B or abstention.

## 1. Can a second solver reproduce the decision?

[Replay counts](E9_decision_replay.csv) · [Graph decoding](../review_controls/a3_decision_rules.py)

The second solver enumerates walks on the predicted graph and composes the three A3 permutations along each walk. It takes the admitted event attributes, source, two candidates and required registers from the reader. It uses the same horizon, feasibility limits and decision margin as the single-path search. Both implementations use the same graph decoding and relation conventions.

| Development evaluation | Decision and both costs matched | Model correct, including rejections |
| --- | ---: | ---: |
| Short, intact | 768 / 768 | 767 / 768 |
| 32 hops, intact | 768 / 768 | 761 / 768 |
| 32 hops, mesh removed | 768 / 768 | 317 / 768 |

Across 1,536 distinct inputs, the solver reproduced all 2,304 decisions and both candidate costs, including decisions that disagreed with the label. No enumeration exceeded its budget. On reference facts the second solver matched the label in every evaluation.

For each candidate, both solvers must report infeasibility or give finite costs differing by less than 10⁻⁶. The files store the model costs, the replay answer and a joint cost-match flag. The summary recounts that flag. Running `rows` recomputes the two replay costs. This check establishes agreement at the decision stage. It does not independently reconstruct the neural reading of the text.

## 2. Does the answer follow a change to one fact?

[Edit counts](E9_fact_edits.csv) · [Reference solver](../review_controls/prototype_benchmark.py)

Each edit changes a single relation or action in the original short input. The control solver parses the edited text to obtain its new label. An event is on a route if it lies on a structural connection from the source to either candidate. The route need not be feasible or selected. The code samples an eligible event for each edit type when available. Off-route edits change relations only.

| Edited field | Recorded edits | Initially correct | Followed a changed label | Kept an unchanged answer |
| --- | ---: | ---: | ---: | ---: |
| Relation on a route | 704 | 703 | 339 / 339 | 364 / 364 |
| Action on a route | 704 | 703 | 146 / 146 | 557 / 557 |
| Relation off all routes | 768 | 767 | No label changed | 767 / 767 |
| **Total** | **2,176** | **2,173** | **485 / 485** | **1,688 / 1,688** |

One of the 768 original answers was incorrect. Its three edits remain in the raw files and fall outside the conditional comparison. The 2,173 eligible edits come from 767 inputs. Several edits can refer to one input. The results describe the changes tested on the short panel.

## 3. Can geometry change a registered event cost?

[Action counts](E9_action_resolution.csv) · [Event measurements](../ergt_runtime/ergt_reviewer/native_solver.py)

The hard rule rounds the local action to the nearest half unit before applying a geometric correction and rounding again. The correction has magnitude at most 0.15, below the 0.25 distance to a rounding boundary. The stored maximum reflects floating-point precision. The correction moved zero of 112,341 admitted event observations to another cell. The intact evaluations contribute 64,364 observations and the repeated 32-hop panel contributes 47,977.

| Evaluation | Admitted events | Changes with local action alone | Changes with continuous local and world terms |
| --- | ---: | ---: | ---: |
| Short, intact | 12,160 | 0 | 2 |
| 32 hops, intact | 52,204 | 0 | 52 |
| 32 hops, mesh removed | 47,977 | 0 | 1 |

Both alternatives use continuous local actions. The combined score uses the soft world correction. It therefore changes more than the last rounding operation. Every changed decision in this comparison was previously correct.

At 32 hops with the mesh intact, the 52 additional errors comprise 48 false accepts on unsupported inputs, one wrong candidate on a supported input and three abstentions on supported inputs. The two changes on short inputs and the one after mesh removal were false accepts.

## 4. Which step fails when the mesh is removed?

[Gate and closure counts](E9_reachability_gate.csv) · [Earlier error analysis](A3_error_sources.csv)

Removing the multiscale links and their weight floor leaves iterative closure active. Opening the reachability gate sets that one test to pass for every event. The other event tests and the search remain in place.

| Seed | Intact | Mesh removed | Mesh removed, gate open | Maximum sweeps without mesh |
| --- | ---: | ---: | ---: | ---: |
| 21101 | 125 / 128 | 5 / 128 | 125 / 128 | 18 |
| 22307 | 128 / 128 | 2 / 128 | 128 / 128 | 17 |
| 23509 | 128 / 128 | 1 / 128 | 128 / 128 | 14 |
| 24733 | 128 / 128 | 70 / 128 | 128 / 128 | 26 |
| **Supported, 32 hops** | **509 / 512** | **78 / 512** | **509 / 512** | **26** |

With the mesh in place, opening the gate changed none of the 1,536 short and long decisions. Without the mesh, opening it reproduced the intact decision on all 768 long inputs, including the seven original mistakes. Closure reached its stopping criterion on every input within 26 of the 40 available sweeps. These runs locate the loss at event admission. All reached convergence before exhausting the sweep budget.

**Why two error counts appear.** Without the mesh, 451 of 768 decisions were incorrect. Of those, 415 had all scored event fields correct. This includes 15 unsupported inputs and six supported inputs with a question-reading error. Requiring a supported input and a correct reading of the source, candidates and registers leaves 394 of 434 supported errors. In each of these 394 cases, the gate rejected at least one reference event. There were 372 abstentions and 22 wrong candidates. The earlier 534 cases combine these 394 with 140 at 16 hops.

## Reconstructing the counts

From the extracted `ERGT-reviewer` directory, use Python 3.11 or later.

```sh
python evidence/decision_path_summary.py --check
python evidence/decision_path_summary.py
```

The first command compares all four tables in memory. The second writes fresh CSV files under `verify_out/evidence/`. Both read saved records with the Python standard library. Neither runs a model.

Select `seed=pooled` for combined counts or use the four individual seeds. Columns ending in `source` give paths relative to the package root for individual input files. The program joins intervention records by example ID within each seed to check reference decisions and question fields. In replay and action tables, `intact_both` combines the two intact panels and `all_evaluations` includes the repeated panel. In the edit table, `all_edits` combines the three edit types. These totals overlap their component rows.
