"""Optional literal post-gate role CE; no surrogate gradient or gate change."""
import torch.nn.functional as F


def role_coefficient(teacher, floor):
    # floor is the actual multiplier on each individual role CE, not teacher/6.
    return max(teacher / 6, floor)


def validate_role_resume(state, floor):
    if float(state.get("role_floor", 0.)) != floor:
        raise ValueError("checkpoint role floor mismatch; use a new run directory")


def apply_role_floor(loss, parts, outputs, supervision, teacher, floor):
    if not 0 <= floor <= 1:
        raise ValueError("role floor must be in [0, 1]")
    if not floor:
        zero = loss.new_zeros(())
        return loss, {**parts, "role_post_source_loss": zero,
                      "role_post_candidate_loss": zero, "role_objective_delta_loss": zero}
    source = F.cross_entropy(outputs["source_logits"], supervision.source_positions)
    a = F.cross_entropy(outputs["candidate_logits"][:, 0], supervision.candidate_positions[:, 0])
    b = F.cross_entropy(outputs["candidate_logits"][:, 1], supervision.candidate_positions[:, 1])
    # Remove the original pre-gate source and averaged-candidate direct terms.
    # Other losses/gradients remain. Each of source, A and B gets >= floor.
    delta = role_coefficient(teacher, floor) * (source + a + b)
    delta = delta - (teacher / 6) * (parts["source_loss"] + parts["candidate_loss"])
    total = loss + delta
    return total, {**parts, "total_loss": total, "role_post_source_loss": source,
                   "role_post_candidate_loss": (a+b)/2, "role_objective_delta_loss": delta}
