"""Train one model on CLUTRR and evaluate it on the free splits.

    python -m ergt_text.train --model ergt --seed 21101 --out results/final/ergt/seed_21101
    python -m ergt_text.train --model arm_b --seed 21101 --train-hops 2,3 --out results/proxy/...

`--train-hops 2,3` is the development protocol: train on stories with two and
three edges and look at four-edge stories of the training split, a length
extrapolation that needs no test data. The final runs use `--train-hops 2,3,4`
and are evaluated on `test` only by `ergt_text.evaluate final`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from . import anchors, data, kinship, wordvec
from .model import ERGT_MODELS, MODELS, build_model
from .runtime import PACKAGE_ROOT, runtime_fingerprint

RECIPES = {
    # defaults; every final run sets them explicitly (protocol.py)
    "ergt": dict(lr=2.5e-3, batch=8, steps=6000),
    "transformer": dict(lr=5.0e-4, batch=32, steps=6000),
}


def lr_multiplier(step: int, total: int, warmup: int = 0) -> float:
    """Linear warm-up over `warmup` steps, then cosine_tail of the A3 study: 1 up to half, cosine to 0.1."""
    if warmup and step <= warmup:
        return step / warmup
    half = total / 2
    if step <= half:
        return 1.0
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - half) / max(1.0, total - half)))


TOKEN_BUDGET = 16 * 256 * 256      # evaluation batch size times squared length (pairwise tensors)


def _batches(ordered, budget: int):
    start = 0
    while start < len(ordered):
        size = 1
        while (start + size < len(ordered) and size < 64
               and (size + 1) * len(ordered[start + size].tokens) ** 2 <= budget):
            size += 1
        yield ordered[start:start + size]
        start += size


def evaluate(model, stories, vocabulary, type_rules, device, *, intervention: str = "full",
             batch_size: int = 16) -> tuple[dict, list[dict]]:
    """Per-row outcomes and per-hop summary. Abstentions and wrong answers are counted separately.
    Batches are cut by a token budget; on a GPU memory error the budget is halved and the batch redone.
    A story with `answerable` false (NT3 panel t4) is correct when the model abstains."""
    model.eval()
    rows: list[dict] = []
    ordered = sorted(stories, key=lambda story: len(story.tokens))
    budget = TOKEN_BUDGET
    with torch.inference_mode():
        pending = list(_batches(ordered, budget))
        while pending:
            chunk = pending.pop(0)
            try:
                batch = data.collate(chunk, vocabulary, append_query=model.append_query).to(device)
                out = model(batch, intervention=intervention)
            except torch.cuda.OutOfMemoryError:
                if len(chunk) == 1:
                    raise
                torch.cuda.empty_cache()
                budget //= 2
                rest = [story for part in [chunk] + pending for story in part]
                pending = list(_batches(rest, budget))
                continue
            predicted = out["pair_logits"].argmax(-1).cpu() if "pair_logits" in out else None
            answers = out["answer_logits"].argmax(-1).cpu() if "answer_logits" in out else None
            confidence = (torch.softmax(out["answer_logits"].float(), -1).amax(-1).cpu()
                          if "answer_logits" in out else None)
            for index, story in enumerate(chunk):
                people = len(story.names)
                row = {"id": story.story_id, "hops": story.hops, "target": story.target,
                       "tokens": len(story.tokens), "people": people, "answerable": int(story.answerable),
                       "kind": story.kind}
                gold = kinship.solve(story.gold_edges(), story.query[0], story.query[1], type_rules)
                row["determined"] = int(gold["answer"] == story.target)
                if predicted is not None:
                    table = predicted[index, :people, :people]
                    labels = torch.tensor(story.reading_targets())
                    off = ~torch.eye(people, dtype=torch.bool)
                    row["pairs"] = int(off.sum())
                    row["gold_pairs"] = int(((labels > 0) & off).sum())
                    row["missed_edges"] = int(((labels > 0) & (table == 0) & off).sum())
                    row["spurious_edges"] = int(((labels == 0) & (table > 0) & off).sum())
                    row["mislabelled_edges"] = int(((labels > 0) & (table > 0) & (table != labels) & off).sum())
                    row["graph_correct"] = int(row["missed_edges"] + row["spurious_edges"]
                                               + row["mislabelled_edges"] == 0)
                if model.uses_solver:
                    edges = [(a, b, kinship.WORDS[int(table[a, b]) - 1])
                             for a in range(people) for b in range(people) if a != b and int(table[a, b]) > 0]
                    solved = kinship.solve(edges, story.query[0], story.query[1], type_rules)
                    row["prediction"], row["status"] = solved["answer"] or "", solved["status"]
                else:
                    row["prediction"], row["status"] = kinship.WORDS[int(answers[index])], "answered"
                    row["confidence"] = round(float(confidence[index]), 6)
                if story.answerable:
                    row["correct"] = int(row["status"] == "answered" and row["prediction"] == story.target)
                else:
                    row["correct"] = int(row["status"] != "answered")
                rows.append(row)
    return summarise(rows), rows


def summarise(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[f"hop_{row['hops']}"].append(row)
    summary = {}
    for name, members in groups.items():
        count = len(members)
        status = Counter(row["status"] for row in members)
        determined = [row for row in members if row["determined"]]
        entry = {"n": count, "correct": sum(row["correct"] for row in members),
                 "abstain": status["no_path"] + status["tie"],
                 "abstain_no_path": status["no_path"], "abstain_tie": status["tie"],
                 "n_determined": len(determined),
                 "correct_determined": sum(row["correct"] for row in determined)}
        entry["wrong"] = count - entry["correct"] - entry["abstain"]
        entry["accuracy"] = entry["correct"] / count
        entry["accuracy_determined"] = entry["correct_determined"] / max(1, len(determined))
        if "graph_correct" in members[0]:
            entry["graph_correct"] = sum(row["graph_correct"] for row in members) / count
            pairs = sum(row["pairs"] for row in members)
            entry["pair_error_rate"] = sum(row["missed_edges"] + row["spurious_edges"] + row["mislabelled_edges"]
                                           for row in members) / max(1, pairs)
        summary[name] = entry
    return summary


def write_eval(out: Path, name: str, summary: dict, rows: list[dict]) -> None:
    target = out / "eval" / name
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    fields = sorted({key for row in rows for key in row})
    with (target / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _pieces(size: int, count: int) -> list[list[int]]:
    step = -(-size // count)
    return [list(range(start, min(size, start + step))) for start in range(0, size, step)]


def _rows(batch: "data.Batch", rows: list[int]) -> "data.Batch":
    """The given rows of a batch (padding widths unchanged)."""
    index = torch.tensor(rows, dtype=torch.long)
    return data.Batch(*(getattr(batch, name)[index] for name in (
        "token_ids", "valid", "fibre", "mention_positions", "mention_entities", "entity_valid", "pair_labels",
        "query", "query_positions", "answer")), tuple(batch.stories[row] for row in rows))


def model_options(args) -> dict:
    vectors = None if args.word_vectors == "none" else args.word_vectors
    if args.model in ERGT_MODELS:
        return dict(hidden_dim=args.hidden_dim or 48, field_steps=args.field_steps, sparse_top_k=args.sparse_top_k,
                    reader=args.reader, word_vectors=vectors, physics_weight=args.physics_weight)
    return dict(hidden_dim=args.hidden_dim or 96, layers=args.layers, heads=args.heads, reader=args.reader,
                dropout=args.dropout, word_vectors=vectors)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-hops", default="2,3,4")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--field-steps", type=int, default=3)
    parser.add_argument("--sparse-top-k", type=int, default=16)
    parser.add_argument("--reader", choices=("pair", "anchor", "anchor_stencil"), default="pair")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1, help="Transformer baselines only")
    parser.add_argument("--physics-weight", type=float, default=0.5, help="ERGT models only")
    parser.add_argument("--dev-panels", action="store_true",
                        help="also evaluate the free generated panels dev_t1 and dev_t4 (final runs)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-position-offset", type=int, default=192,
                        help="training stories start at a random absolute position up to this value")
    parser.add_argument("--no-gender-symbols", action="store_true",
                        help="one person symbol for everybody (the gender a first name tells is dropped)")
    parser.add_argument("--word-vectors", choices=("none", *wordvec.TABLES), default="none")
    parser.add_argument("--warmup", type=int, default=0, help="linear learning-rate warm-up steps")
    parser.add_argument("--template-split", choices=("none", "tuning"), default="none",
                        help="tuning: train without the held-out sentence templates and score on stories written "
                             "mostly with them")
    parser.add_argument("--max-train-rows", type=int, help="smoke tests only")
    parser.add_argument("--max-eval-rows", type=int, help="smoke tests only")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args(argv)

    out = args.out if args.out.is_absolute() else PACKAGE_ROOT / args.out
    if (out / "DONE").exists():
        print(f"{out} is complete; nothing to do")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    recipe = dict(RECIPES["ergt" if args.model in ERGT_MODELS else "transformer"])
    for key in ("steps", "batch", "lr"):
        if getattr(args, key) is not None:
            recipe[key] = getattr(args, key)
    hops = tuple(int(value) for value in args.train_hops.split(","))
    smoke = args.max_train_rows is not None or args.max_eval_rows is not None

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    hashes = data.download(("train", "validation"))
    train_rows = data.read_rows("train")
    all_train = [data.parse_row(row) for row in train_rows]
    validation = data.load_split("validation")
    extra = wordvec.words(args.word_vectors) if args.word_vectors != "none" else ()
    vocabulary = data.Vocabulary.fit(all_train, gendered=not args.no_gender_symbols, extra_words=extra)
    type_rules = kinship.derive_type_rules(row["proof_state"] for row in train_rows)
    train = [story for story in all_train if story.hops in hops]
    held_out = [story for story in all_train if story.hops not in hops]
    template_sets: dict[str, list] = {}
    if args.template_split == "tuning":
        unseen = data.held_out_templates(all_train)
        train = [story for story in train if data.held_out_share(story, unseen) == 0.0]
        template_sets["held_out_templates"] = [story for story in held_out
                                               if data.held_out_share(story, unseen) >= data.HELD_OUT_SHARE]
        template_sets["seen_templates"] = [story for story in held_out if data.held_out_share(story, unseen) == 0.0]
    if args.max_train_rows:
        train = train[:args.max_train_rows]
    device = torch.device(args.device)
    options = model_options(args)
    model = build_model(args.model, len(vocabulary), symbols=vocabulary.symbols, **options).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"])
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{args.model}/seed {args.seed}] {parameters} parameters, {len(train)} training stories "
          f"(hops {hops}), device {device}", flush=True)

    order: list[int] = []
    generator = random.Random(args.seed)
    log = (out / "losses.jsonl").open("a", encoding="utf-8")
    window: dict[str, list[float]] = defaultdict(list)
    accumulate = max_accumulate = 1
    for step in range(1, recipe["steps"] + 1):
        if len(order) < recipe["batch"]:
            fresh = list(range(len(train)))
            generator.shuffle(fresh)
            order = fresh + order
        chunk = [train[order.pop()] for _ in range(recipe["batch"])]
        offset = generator.randrange(0, args.max_position_offset + 1)
        batch = data.collate(chunk, vocabulary, append_query=model.append_query, offset=offset,
                             generator=generator)
        model.train()
        multiplier = lr_multiplier(step, recipe["steps"], args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = recipe["lr"] * multiplier
        size = len(chunk)
        while True:
            # The batch is cut into `accumulate` pieces whose gradients add up to the gradient of the whole
            # batch; `accumulate` doubles whenever the GPU runs out of memory, so the run never stops for it.
            try:
                optimizer.zero_grad(set_to_none=True)
                parts = defaultdict(float)
                for rows in _pieces(size, accumulate):
                    loss, piece = model.loss(_rows(batch, rows).to(device))
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"non-finite loss at step {step}")
                    (loss * len(rows) / size).backward()
                    for key, value in piece.items():
                        parts[key] += value * len(rows) / size
                break
            except torch.cuda.OutOfMemoryError:
                if accumulate >= size:
                    raise
                accumulate *= 2
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"[{args.model}/seed {args.seed}] out of GPU memory at step {step}: "
                      f"gradient accumulation over {accumulate} pieces", flush=True)
        max_accumulate = max(max_accumulate, accumulate)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        for key, value in parts.items():
            window[key].append(value)
        if step % args.log_every == 0 or step == recipe["steps"]:
            mean = {key: sum(values) / len(values) for key, values in window.items()}
            window.clear()
            log.write(json.dumps({"step": step, "lr": recipe["lr"] * multiplier, **mean}) + "\n")
            log.flush()
            print(f"[{args.model}/seed {args.seed}] step {step}/{recipe['steps']} "
                  + " ".join(f"{key} {value:.4f}" for key, value in sorted(mean.items())), flush=True)
    log.close()

    checkpoint = out / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "model_name": args.model, "options": options,
                "vocabulary": vocabulary.symbols, "type_rules": [[*key, value] for key, value in type_rules.items()],
                "train_hops": hops, "seed": args.seed}, checkpoint)
    splits = {"validation": validation}
    if held_out:
        splits["train_held_out_hops"] = held_out
    splits.update({name: stories for name, stories in template_sets.items() if stories})
    if args.dev_panels:
        from . import generator
        for name in ("dev_t1", "dev_t4"):
            splits[name] = generator.load_generated(name)
    results = {}
    for name, stories in splits.items():
        if args.max_eval_rows:
            stories = stories[::max(1, len(stories) // args.max_eval_rows)][:args.max_eval_rows]
        summary, rows = evaluate(model, stories, vocabulary, type_rules, device)
        write_eval(out, name, summary, rows)
        anchored = anchors.analyse(model, stories, vocabulary, device)
        if anchored is not None:
            anchors.write(out, name, *anchored)
            print(f"[{args.model}/seed {args.seed}] {name} anchors: "
                  + json.dumps({key: round(value, 3) for key, value in anchored[0]["all"].items()})
                  + f" chance {anchored[0]['chance_kinship_word']:.3f}", flush=True)
        results[name] = {key: {"accuracy": round(value["accuracy"], 4), "abstain": value["abstain"],
                               "wrong": value["wrong"], "n": value["n"]} for key, value in summary.items()}
        print(f"[{args.model}/seed {args.seed}] {name}: " + json.dumps(results[name]), flush=True)
    run = {"model": args.model, "seed": args.seed, "train_hops": hops, "recipe": recipe, "options": options,
           "max_position_offset": args.max_position_offset, "gender_symbols": not args.no_gender_symbols,
           "warmup": args.warmup, "template_split": args.template_split, "gradient_accumulation": max_accumulate, "training_stories": len(train),
           "evaluation_sizes": {name: len(stories) for name, stories in splits.items()},
           "parameters": parameters, "smoke": smoke, "status": "complete", "eligible": not smoke,
           "started_utc": started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "device": str(device), "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "torch": torch.__version__, "python": sys.version.split()[0],
           "data_sha256": hashes, "vocabulary_sha256": vocabulary.sha256(), "vocabulary_size": len(vocabulary),
           "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
           "runtime_sha256": runtime_fingerprint(), "splits_read": ["train", "validation"],
           "results": results}
    (out / "run.json").write_text(json.dumps(run, indent=2, sort_keys=True), encoding="utf-8")
    (out / "DONE").write_text(run["finished_utc"] + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
