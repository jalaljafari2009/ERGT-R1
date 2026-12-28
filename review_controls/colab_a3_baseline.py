"""Colab Arm-A S1/S3 baselines. Train: train only. Eval: canonical dev_short only.

Final checkpoint, argmax A/B/abstain; no hard graph solver or gold fields in
model input. The architecture/supervision distinction from ERGT is explicit.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from . import a3_dataset
from .a3_training_input import convert_row, fit_train_only_tokenizer
from .a3_sequence_baselines import BaselineConfig, SequenceBaseline, parameter_counts
from .a3_baseline_supervision import auxiliary_loss
from .colab_a3_pilot import training_suffix
from .seed_config import add_seed_argument
from .eval_suffix_controls import add_suffix
from ergt_reviewer.data_schema import TrainOnlyTokenizer
from ergt_reviewer.matched_data import collate_matched_topology_examples


def parameter_comparison(model, tokenizer):
    from ergt_reviewer.native_solver import ERGT43Config, NativeGeometricBoundaryModel
    from ergt_reviewer.matched_data import RawTokenInputContract
    # Count architecture only; preserve initialization/dropout RNG exactly.
    with torch.random.fork_rng(devices=[]):
        reference = NativeGeometricBoundaryModel(ERGT43Config(vocab_size=tokenizer.vocab_size,
            max_tokens=768,raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer),max_hops=40))
        count = parameter_counts(reference)["parameters"]
    counts = parameter_counts(model)
    return {**counts,"ergt_parameters":count,"parameter_ratio_to_ergt":counts["parameters"]/count,
            "within_25_percent":.75 <= counts["parameters"]/count <= 1.25}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprints(seed):
    return {"master_hash":(a3_dataset.HERE/"MASTER_HASH.txt").read_text(encoding="utf-8").strip(),
            "train_hash":digest(a3_dataset.HERE/f"a3_seeds/seed_{seed}/train.jsonl")}


def implementation_hashes():
    return {name:digest(Path(__file__).with_name(name)) for name in
            ("colab_a3_baseline.py","a3_sequence_baselines.py","a3_baseline_supervision.py")}


def load_examples(split, seed):
    if split not in ("train","dev_short"):
        raise PermissionError("Baselines permit train and dev_short only")
    purpose = "training" if split == "train" else "tuning"
    return [convert_row(r) for r in a3_dataset.load_split(split,purpose=purpose,seed=seed)]


def token_batch(examples, tokenizer, device):
    if any(len(e.tokens)>760 for e in examples):
        raise ValueError("Input exceeds 760 tokens")
    encoded = [tokenizer.encode(e.tokens) for e in examples]
    ids = torch.full((len(encoded),max(map(len,encoded))),tokenizer.pad_id,dtype=torch.long,device=device)
    mask = torch.zeros_like(ids,dtype=torch.bool)
    for row, values in enumerate(encoded):
        ids[row,:len(values)] = torch.tensor(values,dtype=torch.long,device=device)
        mask[row,:len(values)] = True
    return ids,mask


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state,temporary)
    os.replace(temporary,path)


def validate_checkpoint(state, seed, *, final=True):
    if state.get("seed") != seed or state.get("kind") != "a3_arm_a_baseline_v1":
        raise ValueError("Checkpoint seed/type mismatch")
    for key,value in fingerprints(seed).items():
        if state.get(key) != value:
            raise ValueError(f"Checkpoint {key} mismatch")
    if final and (state.get("step") is None or state.get("planned_steps") is None or state["step"] != state["planned_steps"]):
        raise ValueError("Evaluation requires final checkpoint")


def train(args):
    if args.steps<1 or args.checkpoint_every<1 or args.lr<=0:
        raise ValueError("Invalid training budget")
    # Protocol fixes BS2 and uniform0_32. No hidden batch or suffix overrides.
    args.out.mkdir(parents=True,exist_ok=True)
    checkpoint = args.out/"checkpoint.pt"
    log = args.out/"baseline_losses.jsonl"
    if not args.resume and (checkpoint.exists() or log.exists()):
        raise FileExistsError("Use a new output directory or --resume")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    examples = load_examples("train",args.seed)
    tokenizer = fit_train_only_tokenizer(args.seed)
    config = BaselineConfig(args.model,tokenizer.vocab_size,tokenizer.pad_id,
                            args.width,args.layers,args.heads,args.dropout,args.supervision,
                            tokenizer.token_to_id["facts"],tokenizer.token_to_id["query"])
    model = SequenceBaseline(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    sample_rng, suffix_rng = random.Random(args.seed), random.Random(args.seed)
    pools = {b:[e for e in examples if bool(e.base.metadata["bypass"]) == b] for b in (False,True)}
    start, training_seconds, suffix_counts = 0,0.,[0]*33
    contract = {"kind":"a3_arm_a_baseline_v1","seed":args.seed,
                **fingerprints(args.seed), "config":asdict(config),"planned_steps":args.steps,
                "batch_size":2,"suffix_policy":"uniform0_32","lr":args.lr,"weight_decay":.01,
                "decision_rule":"argmax A/B/abstain","supervision":args.supervision,
                "implementation_hashes":implementation_hashes(),
                "auxiliary_objective":"mean of 11 structural direct losses + mean of 5 physical losses, coefficient 1 each; no decay",
                "token_to_id":dict(tokenizer.token_to_id),"hash_bucket_count":128}
    if args.resume:
        state = torch.load(checkpoint,map_location="cpu",weights_only=False)
        validate_checkpoint(state,args.seed,final=False)
        if any(state.get(k)!=v for k,v in contract.items()):
            raise ValueError("Resume training contract changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for item in optimizer.state.values():
            for key,value in item.items():
                if torch.is_tensor(value):
                    item[key] = value.to(device)
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        sample_rng.setstate(state["sample_rng"])
        suffix_rng.setstate(state["suffix_rng"])
        start,training_seconds,suffix_counts = state["step"],state["training_seconds"],state["suffix_counts"]
        if log.exists():
            kept = [line for line in log.read_text().splitlines() if json.loads(line)["step"]<=start]
            log.write_text("".join(line+"\n" for line in kept),encoding="utf-8")
    comparison = parameter_comparison(model,tokenizer)
    print(json.dumps({"device":str(device),"config":asdict(config),**comparison,"start_step":start}),flush=True)
    for step in range(start+1,args.steps+1):
        model.train()
        synchronize(device)
        begin = time.perf_counter()
        sampled = sample_rng.sample(pools[bool(step%2)],2)
        augmented = [training_suffix(e,"uniform0_32",suffix_rng,tokenizer) for e in sampled]
        group = [e for e,_ in augmented]
        lengths = [n for _,n in augmented]
        for n in lengths:
            suffix_counts[n] += 1
        ids,mask = token_batch(group,tokenizer,device)
        labels = torch.tensor([e.answer_id for e in group],device=device)
        components = {}
        if args.supervision == "S3":
            logits, fields = model(ids,mask,return_fields=True)
            batch = collate_matched_topology_examples(group,tokenizer).to(device)
            if not torch.equal(batch.base.token_ids,ids) or not torch.equal(batch.base.valid_token_mask,mask):
                raise AssertionError("Baseline and ERGT converted tokens differ")
            auxiliary, components = auxiliary_loss(fields,batch)
        else:
            logits = model(ids,mask)
            auxiliary = logits.new_zeros(())
        answer_loss = F.cross_entropy(logits,labels)
        loss = answer_loss+auxiliary
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        synchronize(device)
        elapsed = time.perf_counter()-begin
        training_seconds += elapsed
        with log.open("a",encoding="utf-8") as handle:
            handle.write(json.dumps({"step":step,"seed":args.seed,"answer_loss":float(answer_loss.detach()),
                "total_loss":float(loss.detach()),"auxiliary_loss":float(auxiliary.detach()),
                "components":{k:float(v.detach()) for k,v in components.items()},
                "suffix_lengths":lengths,"example_ids":[e.example_id for e in group],
                "step_seconds":elapsed,"training_seconds":training_seconds})+"\n")
        if step%args.checkpoint_every==0 or step==args.steps:
            state = {**contract,"step":step,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                     "sample_rng":sample_rng.getstate(),"suffix_rng":suffix_rng.getstate(),
                     "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None,
                     "training_seconds":training_seconds,"suffix_counts":suffix_counts}
            atomic_save(state,checkpoint)
            print(f"step={step} loss={float(loss.detach()):.6f} train_seconds={training_seconds:.1f}",flush=True)
    report = {"seed":args.seed,"steps":args.steps,"model":args.model,**comparison,
              "device":str(device),"torch_version":torch.__version__,
              "device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
              "training_seconds":training_seconds,"timing":"Synchronized augmentation+forward+backward+optimizer; excludes IO/evaluation/startup",
              "checkpoint_sha256":digest(checkpoint),"splits_read":["train"],
              "suffix_policy":"uniform0_32","suffix_counts":suffix_counts,"batch_size":2,
              "supervision":args.supervision,"arm":"A",
              "supervision_note":"S3 shares direct gold field labels; ERGT geometry-specific losses are not reproduced"}
    (args.out/"baseline_training_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        population = "supported" if r["gold"]!=2 else r["scenario"]
        for hops in ("all",str(r["hops"])):
            for bypass in ("all",str(int(r["bypass"]))):
                cells[r.get("view","canonical"),population,hops,bypass].append(r)
    result=[]
    for (view,population,hops,bypass), group in sorted(cells.items()):
        units=defaultdict(list)
        for r in group:
            units[r["group_id"]].append(int(r["prediction"]==r["gold"]))
        accuracy=sum(r["prediction"]==r["gold"] for r in group)/len(group)
        result.append(dict(view=view,population=population,hops=hops,bypass=bypass,n=len(group),n_groups=len(units),
            accuracy=accuracy,group_accuracy=sum(sum(v)/len(v) for v in units.values())/len(units),
            abstain_rate=sum(r["prediction"]==2 for r in group)/len(group),
            false_accept_rate=None if population=="supported" else 1-accuracy))
    return result


def evaluate(args):
    checkpoint=args.out/"checkpoint.pt"
    before=digest(checkpoint)
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    validate_checkpoint(state,args.seed)
    tokenizer=TrainOnlyTokenizer(state["token_to_id"],hash_bucket_count=state["hash_bucket_count"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=SequenceBaseline(BaselineConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    rows=[]
    # There is no split option. Neither dev_long nor any test can enter this path.
    examples=load_examples("dev_short",args.seed)
    with torch.inference_mode():
        for view,suffix in (("canonical",()),("plus16",tuple(f"noise_{i:02d}" for i in range(16)))):
            for original in examples:
                example=add_suffix(original,suffix,tokenizer)
                ids,mask=token_batch((example,),tokenizer,device)
                logits=model(ids,mask)[0]
                rows.append({"view":view,"example_id":example.example_id,**example.base.metadata,
                             "gold":example.answer_id,"prediction":int(logits.argmax()),"logits":logits.tolist()})
    if digest(checkpoint)!=before or any(not torch.equal(v.cpu(),state["model"][k]) for k,v in model.state_dict().items()):
        raise AssertionError("Evaluation changed weights")
    report={"seed":args.seed,"model":state["config"]["model"],"checkpoint_sha256":before,
            "dev_short_sha256":digest(a3_dataset.HERE/f"a3_seeds/seed_{args.seed}/dev_short.jsonl"),
            "batch_size":1,"views":["canonical","plus16"],"primary_view":"canonical","splits_read":["dev_short"],"tokenizer_fit":False,
            "decision_rule":"argmax A/B/abstain (no gold fields or graph solver)","arm":"A","supervision":state["supervision"],
            "weights_unchanged":True,**parameter_comparison(model,tokenizer),"training_seconds":state["training_seconds"],
            "summary":summarize(rows)}
    (args.out/"baseline_dev_short_rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    (args.out/"baseline_dev_short_summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("train","eval"))
    add_seed_argument(parser)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",choices=("alibi","lru"))
    parser.add_argument("--steps",type=int,default=1800)
    parser.add_argument("--supervision",choices=("S1","S3"),default="S3")
    parser.add_argument("--width",type=int,default=64)
    parser.add_argument("--layers",type=int,default=2)
    parser.add_argument("--heads",type=int,default=4)
    parser.add_argument("--dropout",type=float,default=.1)
    parser.add_argument("--lr",type=float,default=3e-4)
    parser.add_argument("--checkpoint-every",type=int,default=100)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.mode=="train":
        if args.model is None:
            parser.error("train requires --model")
        train(args)
    else:
        evaluate(args)


if __name__=="__main__":
    main()
