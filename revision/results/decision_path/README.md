# Decision path of ERGT

Model: ERGT, four seeds (`revision/results/p2_kernel_swap/kernel_identity/seed_*`), weights fixed.
Inputs: dev_short (192 per seed) and the 32-hop rows of dev_long (192 per seed), 1,536 distinct
inputs. The 768 32-hop inputs are evaluated a second time with the multiscale links removed, giving
2,304 evaluations. This population is separate from the 2,304 rows of the threshold check
(`decision_thresholds/`: dev_short and all of dev_long, including 16 hops), which has the same total.
Code: `revision/common/decision_path.py` (column definitions in its docstring).

```
dev_short/seed_<s>/rows.csv                                  full model
dev_long_hop32/seed_<s>/rows.csv                             full model
dev_long_hop32_no_multiscale_backbone/seed_<s>/rows.csv      multiscale links and their floor removed; closure iterations kept
edits_dev_short/seed_<s>/rows.csv                            one fact of the raw text changed
```

`python -m revision.common.decision_path summary` prints every number below from these files;
`python evidence/decision_path_summary.py --check` rebuilds the four E9 tables and compares them with
`evidence/E9_*.csv` without writing.

## The answer can be replayed from the printed facts

A separately written solver (explicit enumeration of walks with S3 composition)
reads only the list of facts the model predicted and the question it read. It
reproduces the model's decision and both candidate costs in every evaluation: 2,304 of
2,304 over the three row sets and four seeds (1,536 distinct inputs), including the 451
erroneous decisions after the multiscale links are removed. On the reference facts it agrees
with the label in every evaluation. This checks the computation given the decoded inputs; it
does not check the reading itself.

## The answer follows the facts

One fact of the raw text of a dev_short input is changed; the new label is computed by the
control solver from the edited text. Of 2,176 edits, three come from the one input the model
answered incorrectly before the edit; the other 2,173 come from 767 initially correct inputs and
are counted below (several edits can share an input). "On a path" means on some directed path from
the source to either candidate, including infeasible and losing paths:

| Edit | Label changed: model followed | Label not changed: model kept its answer |
| --- | ---: | ---: |
| relation of a fact on a source-to-candidate path | 339/339 | 364/364 |
| action of a fact on a source-to-candidate path | 146/146 | 557/557 |
| relation of a fact on no such path | | 767/767 |

## Actions are read on a discrete lattice

The solver receives each fact's action on a lattice of resolution 0.5. The world
term adds a bounded correction (at most 0.15) that cannot leave the cell of the
local action: over 112,341 admitted event observations it never did. With admission fixed,
the continuous local action alone (no world term) changes no decision in the 2,304
evaluations. The combined continuous cost (local action plus world correction, unrounded)
introduces 52 errors on the intact 32-hop panel (12, 16, 12 and 12 for seeds 21101, 22307,
23509 and 24733; 192 inputs each): 48 false accepts on unsupported inputs, one wrong candidate
and three abstentions on supported inputs. The 49 incorrect choices exclude the abstentions.
On dev_short it introduces 2 errors in 768 inputs and after mesh removal 1 in 768, all false
accepts (`evidence/E9_action_resolution.csv`).

## Where the world geometry enters the decision

The world fields reach the decision through one quantity per fact: whether the
geodesic closure over the token-by-world graph connects the fact's source to its
target (the world reachability gate). In the full model this gate admits every
fact the solver needs: setting it open changes no decision (0 of 1,536 rows).

Without the multiscale links the gate rejects correctly read facts. Supported
32-hop questions, of 128 per seed:

| Seed | ERGT | Multiscale links removed | Links removed, gate open |
| ---: | ---: | ---: | ---: |
| 21101 | 125 | 5 | 125 |
| 22307 | 128 | 2 | 128 |
| 23509 | 128 | 1 | 128 |
| 24733 | 128 | 70 | 128 |

Without the multiscale links the closure still reaches its stopping criterion in every
input (at most 26 of the 40 allowed sweeps), and 415 of the 451 errors occur with every event
edge read correctly; for 394 supported errors the question roles are also correct, and each of
them has a rejected reference event. Opening the gate restores all 509 intact successes and
reproduces every intact decision. The multiscale links therefore provide the connectivity of
the reachability graph under this admission rule; extra sweeps over the same links would not
restore a missing route. A model retrained without these links is a different experiment
(`ergt_settings/retrain_no_closure`).
