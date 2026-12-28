# A decision that changes when resources stay on one path

Read the second data record in `review_controls/a3_seeds/seed_21101/test_id.jsonl` and the row with the following example ID in `revision/results/p2_kernel_swap/kernel_identity/seed_21101/eval/test_id/full/rows.csv`.

`seed_21101:test_id:two_corridors:4:typed:0:degraded_0:bypass_1`

The query starts at node 272. A is node 225 and B is node 138. Both require register 2. The model reads all 14 events and the query roles correctly. The values below follow by adding the stated costs and deficits and multiplying the transmissions along the raw event sequence. Every terminal factor is one.

| Route (node numbers) | Register | Action | Mass | Deficit | Valid |
| --- | ---: | ---: | ---: | ---: | --- |
| A via 272 → 41 → 136 → 416 → 225 | 1 | 44 | 1 | 0 | No |
| A via 272 → 41 → 136 → 424 → 416 → 225 | 2 | 42 | 1 | 0 | Yes |
| B via 272 → 96 → 354 → 26 → 315 → 138 | 2 | 38 | 0.25 | 2 | No |
| B via 272 → 96 → 354 → 315 → 138 | 2 | 44 | 1 | 0 | Yes |

B's cheap path violates both thresholds. Independent extrema can attach a mass of 1 and a deficit of 0 to its cost of 38. With a common path, the least valid actions are 42 and 44. The model's original decision is B and the single-path decision is A.

## What the guarantee covers

Each state retains the current node, the register modulo 3, the cumulative deficit capped at 2 and the exact product of measured mass factors. The source starts at register 0, deficit 0 and mass 1. Each update extends one existing state by one predicted admissible event. A lower cost can replace a previous cost only at the same complete state. Since deficits are nonnegative and the ceiling is 1, capping at 2 cannot restore feasibility. The resulting score is attained on one path in the decoded graph. No claim of correct event extraction follows from this invariant.

Candidate nodes are absorbing. The search allows at most min(40, number of nodes − 1) rounds on A3. A state overflow raises an error. The A3 inputs are directed acyclic graphs. The guarantee does not imply completeness for unrestricted cyclic inputs. The upstream token–world reachability check and this final event-path search have different state spaces.

Source files are `review_controls/a3_decision_rules.py`, `review_controls/constrained_replica.py` and `review_controls/prototype_benchmark.py`.
