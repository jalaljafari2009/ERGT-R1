"""Prototype-only direct supervision floor and fixed-probe field diagnostics."""
import torch

SCALES = {"event_relation_loss": 1/6, "physical_action_loss": 2/5,
          "physical_effective_action_loss": 2/5, "registered_measurement_margin_loss": 2.}
ACTION_VALUES = (1, 2, 3, 4, 5, 11, 15)
COUNTS = ("gold_event_n", "selected_gold_event_n", "selected_gold_null_n",
          "gold_event_null_n", "boundary_channel_n",
          *(f"boundary_{c}_correct_n" for c in ("local", "routed", "final")),
          *(f"action_{v}_{m}" for v in ACTION_VALUES for m in ("n", "correct")))
METRICS = (*COUNTS, *(f"boundary_{c}_accuracy" for c in ("local", "routed", "final")),
           *(f"action_{v}_accuracy" for v in ACTION_VALUES))
COEFFICIENT_FIELDS = tuple(f"{key}_coefficient" for key in SCALES)


def coefficients(teacher, floor):
    return {f"{key}_coefficient": scale * max(teacher, floor) for key, scale in SCALES.items()}


def apply_field_floor(loss, parts, teacher, floor):
    if not 0 <= floor <= 1:
        raise ValueError("field teacher floor must be in [0, 1]")
    delta = max(0., floor-teacher)
    extra = sum(scale*parts[key] for key, scale in SCALES.items())*delta if delta else loss.new_zeros(())
    total = loss+extra if delta else loss
    return total, {**parts, "total_loss": total, "field_supervision_extra_loss": extra}


def validate_field_resume(state, floor):
    if float(state.get("field_teacher_floor", 0.)) != floor:
        raise ValueError("checkpoint field teacher floor mismatch; use a new run directory")


def probe_field_counts(outputs, batch, examples, eps=1e-8):
    # Deferred import avoids the pilot/evaluation-module import cycle.
    from .eval_boundary_channels import channel_values
    counts = dict.fromkeys(COUNTS, 0)
    channels = channel_values(outputs, batch.base.valid_token_mask, examples, eps)
    for row, example in enumerate(examples):
        selected = {int(anchor): slot for slot, anchor in enumerate(outputs["selected_event_indices"][row])}
        presence = outputs["event_presence"][row]
        decoded = torch.cat(((1-presence).unsqueeze(-1), outputs["event_relation_probability"][row]), -1).argmax(-1)
        for physical in example.physical_edges:
            anchor, target = physical.event_anchor_position, physical.action_cost
            if target not in ACTION_VALUES:
                raise ValueError(f"Unregistered probe action value: {target}")
            target = int(target)
            counts["gold_event_n"] += 1
            counts["gold_event_null_n"] += int(outputs["event_relation_logits"][row,anchor].argmax(-1)) == 0
            counts[f"action_{target}_n"] += 1
            slot = selected.get(anchor)
            if slot is not None:
                counts["selected_gold_event_n"] += 1
                counts["selected_gold_null_n"] += int(decoded[slot]) == 0
                counts[f"action_{target}_correct"] += abs(float(outputs["event_hard_action"][row,slot])-target) < 1e-5
        for side, gold in enumerate(example.base.boundary_labels):
            counts["boundary_channel_n"] += 1
            for channel in ("local", "routed", "final"):
                counts[f"boundary_{channel}_correct_n"] += int(channels[channel][row,side].argmax()) == gold
    return counts


def finalize_counts(counts):
    result = dict(counts)
    for channel in ("local", "routed", "final"):
        n = counts["boundary_channel_n"]
        result[f"boundary_{channel}_accuracy"] = counts[f"boundary_{channel}_correct_n"]/n if n else None
    for value in ACTION_VALUES:
        n = counts[f"action_{value}_n"]
        result[f"action_{value}_accuracy"] = counts[f"action_{value}_correct"]/n if n else None
    return result
