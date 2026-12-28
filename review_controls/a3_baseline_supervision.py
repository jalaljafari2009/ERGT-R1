"""Arm-A S3 auxiliary labels shared with the ERGT converter.

No unique chain target. Geometry/closure losses are ERGT-specific and are not
claimed to be matched. All direct field losses retain fixed positive weights
through training.
"""
import torch
from torch.nn import functional as F


STRUCTURAL = ("entity","query_role","pair_relation","event_relation","event_source",
              "event_target","source","candidates","query_pointer","boundary_final","boundary_token")
PHYSICAL = ("action","cone","transmission","deficit","terminal")


def auxiliary_loss(fields, batch):
    s,p = batch.base.supervision,batch.physical
    valid = batch.base.valid_token_mask.bool()
    events = s.relation_event_mask & valid
    pair = s.entity_pair_mask & valid[:,:,None] & valid[:,None,:]
    relation_weights = fields["event_relation"].new_tensor([.15,1.,1.,1.])
    entity_targets = s.entity_labels[valid].to(fields["entity"].dtype)
    positive = ((entity_targets.numel()-entity_targets.sum())/entity_targets.sum().clamp_min(1)).clamp(1,8)
    losses = {"entity":F.binary_cross_entropy_with_logits(fields["entity"][valid],entity_targets,pos_weight=positive),
              "query_role":F.cross_entropy(fields["query_role"][valid],s.question_role_labels[valid],weight=relation_weights.new_tensor([.15,1,1,1,1,1])),
              "pair_relation":F.cross_entropy(fields["pair_relation"][pair],s.relation_labels[pair],weight=relation_weights),
              "event_relation":F.cross_entropy(fields["event_relation"][valid],s.relation_anchor_labels[valid],weight=relation_weights),
              "source":F.cross_entropy(fields["role_pointer"][:,0],s.source_positions),
              "candidates":.5*(F.cross_entropy(fields["role_pointer"][:,1],s.candidate_positions[:,0])+F.cross_entropy(fields["role_pointer"][:,2],s.candidate_positions[:,1])),
              "boundary_final":F.cross_entropy(fields["boundary_final"].reshape(-1,3),s.boundary_labels.reshape(-1))}
    for name,targets in (("event_source",s.event_source_positions),("event_target",s.event_target_positions)):
        losses[name]=F.cross_entropy(fields[name][events],targets[events]) if events.any() else fields[name].sum()*0
    roles=s.question_role_labels
    qmask=(roles==1)|(roles==2)|(roles==4)
    targets=torch.where(roles==1,s.source_positions[:,None],torch.where(roles==2,s.candidate_positions[:,0,None],s.candidate_positions[:,1,None]))
    losses["query_pointer"]=F.cross_entropy(fields["query_pointer"][qmask],targets[qmask])
    bmask=s.question_boundary_value_labels>=0
    losses["boundary_token"]=F.cross_entropy(fields["boundary_token"][bmask],s.question_boundary_value_labels[bmask])
    pmask=p.event_mask & valid
    for name,targets in (("action",p.action_cost),("deficit",p.boundary_deficit)):
        losses[name]=F.smooth_l1_loss(fields[name][pmask],targets[pmask])
    for name,targets in (("cone",p.cone_admissible),("transmission",p.transmission),("terminal",p.terminal_capacity)):
        losses[name]=F.binary_cross_entropy_with_logits(fields[name][pmask],targets[pmask])
    total = sum(losses[k] for k in STRUCTURAL)/len(STRUCTURAL) + sum(losses[k] for k in PHYSICAL)/len(PHYSICAL)
    return total,losses
