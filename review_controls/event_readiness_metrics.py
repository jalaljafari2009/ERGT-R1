"""Read-only reproduction of evaluation_v9.py event readiness metrics."""
import torch


def event_readiness_rows(outputs, batch, config):
    selected = outputs["selected_event_indices"]
    presence = outputs["event_presence"]
    relation = torch.cat(((1 - presence).unsqueeze(-1), outputs["event_relation_probability"]), -1).argmax(-1)
    active = (presence >= config.event_presence_floor) & (relation > 0) & outputs["event_valid_mask"].bool()
    selected_gold = batch.physical.event_mask.gather(1, selected).bool()
    rows = []
    for i in range(selected.shape[0]):
        positions = torch.where(batch.physical.event_mask[i])[0].tolist()
        gold = {(p, int(batch.base.supervision.relation_anchor_labels[i, p]),
                 int(batch.base.supervision.event_source_positions[i, p]),
                 int(batch.base.supervision.event_target_positions[i, p])) for p in positions}
        predicted = {(int(selected[i, j]), int(relation[i, j]),
                      int(outputs["event_source_index"][i, j]), int(outputs["event_target_index"][i, j]))
                     for j in torch.where(active[i])[0].tolist()}
        gates = outputs["event_world_closure_hard_gate"][i][selected_gold[i]].float()
        valid_positions = set(selected[i][outputs["event_valid_mask"][i].bool()].tolist())
        rows.append({"gold_events": len(gold), "matched_events": len(gold & predicted),
                     "program_event_recall": len(gold & predicted) / max(1, len(gold)),
                     "selected_event_recall": len(valid_positions & set(positions)) / max(1, len(gold)),
                     "closure_gate_sum": float(gates.sum()), "selected_gold_slots": gates.numel(),
                     "closure_coverage_all_gold": float(gates.sum()) / max(1, len(gold))})
    return rows


def aggregate_readiness(rows):
    slots = sum(r["selected_gold_slots"] for r in rows)
    return {"n": len(rows),
            "program_event_recall": sum(r["program_event_recall"] for r in rows) / max(1, len(rows)),
            "selected_event_recall": sum(r["selected_event_recall"] for r in rows) / max(1, len(rows)),
            "event_world_path_coverage": sum(r["closure_gate_sum"] for r in rows) / max(1, slots),
            "selected_gold_slots": slots,
            "closure_coverage_all_gold": sum(r["closure_coverage_all_gold"] for r in rows) / max(1, len(rows))}
