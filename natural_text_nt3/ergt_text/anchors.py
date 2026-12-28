"""Where do the anchors of the anchor reader sit? (mechanism analysis)

The anchor reader is never told which token states a relation: only the relation of
each pair of persons is trained. For every relation the model reads, this module
records the token that carried it (the best anchor) and asks:

  on_kinship_word     is the anchor one of the twenty kinship words of the lexicon?
  word_is_relation    is the anchor exactly the word of the relation that was read?
  word_same_type      is it a word of the same abstract type or of the inverse type
                      (e.g. anchor "mother" for a read relation "son")?
  same_sentence       no sentence end between the anchor and the two names it points to
  between_names       the anchor lies between the two names

`chance_kinship_word` is the share of kinship words among all story tokens: what
`on_kinship_word` would be if anchors were placed at random.

    python -m ergt_text.anchors --run results/final/ergt/seed_21101          # validation (free split)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch

from . import data, kinship

SENTENCE_END = {".", "!", "?"}


def _same_sentence(tokens, first: int, second: int) -> bool:
    low, high = sorted((first, second))
    return not any(token in SENTENCE_END for token in tokens[low:high])


def _nearest(positions, anchor: int) -> int:
    return min(positions, key=lambda position: abs(position - anchor))


def analyse(model, stories, vocabulary, device, *, intervention: str = "full", batch_size: int = 16):
    """Returns (summary, rows); rows has one line per relation the model read. None if no anchor reader."""
    model.eval()
    rows: list[dict] = []
    tokens_total = kinship_total = window_total = 0
    stencil = getattr(model.reader, "stencil", 0)
    ordered = sorted(stories, key=lambda story: len(story.tokens))
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start:start + batch_size]
            batch = data.collate(chunk, vocabulary, append_query=model.append_query).to(device)
            out = model(batch, intervention=intervention)
            if "anchor_tokens" not in out:
                return None
            predicted = out["pair_logits"].argmax(-1).cpu()
            where = out["anchor_tokens"].cpu()
            for index, story in enumerate(chunk):
                words = [token for token in story.tokens if not token.startswith("[")]
                tokens_total += len(words)
                kinship_total += sum(kinship.normalise(token) in kinship.LEXICON for token in words)
                is_kin = [kinship.normalise(token) in kinship.LEXICON for token in story.tokens]
                window_total += sum(not story.tokens[i].startswith("[")
                                    and any(is_kin[max(0, i - stencil):i + stencil + 1])
                                    for i in range(len(story.tokens)))
                labels = story.reading_targets()
                mentions: dict[int, list[int]] = {}
                for position, entity in zip(story.mention_positions, story.mention_entities):
                    mentions.setdefault(entity, []).append(position)
                people = len(story.names)
                for source in range(people):
                    for target in range(people):
                        label = int(predicted[index, source, target])
                        if source == target or label == 0:
                            continue
                        anchor = int(where[index, source, target, label - 1])
                        token = story.tokens[anchor] if anchor < len(story.tokens) else "<query>"
                        word = kinship.normalise(token)
                        read = kinship.WORDS[label - 1]
                        read_type = kinship.LEXICON[read][0]
                        near_source, near_target = _nearest(mentions[source], anchor), _nearest(mentions[target], anchor)
                        anchor_type = kinship.LEXICON[word][0] if word in kinship.LEXICON else ""
                        window = [kinship.normalise(t) for t in story.tokens[max(0, anchor - stencil):anchor + stencil + 1]]
                        window_types = {kinship.LEXICON[t][0] for t in window if t in kinship.LEXICON}
                        rows.append({
                            "id": story.story_id, "hops": story.hops, "source": source, "target": target,
                            "read": read, "gold": kinship.WORDS[labels[source][target] - 1] if labels[source][target] else "",
                            "read_correct": int(labels[source][target] == label),
                            "anchor_position": anchor, "anchor_token": "<name>" if token.startswith("[") else token,
                            "on_kinship_word": int(word in kinship.LEXICON),
                            "word_is_relation": int(word == read),
                            "word_same_type": int(anchor_type in (read_type, kinship.INVERSE_TYPE[read_type])),
                            "window_has_kinship_word": int(bool(window_types)),
                            "window_same_type": int(bool(window_types & {read_type, kinship.INVERSE_TYPE[read_type]})),
                            "same_sentence": int(anchor < len(story.tokens)
                                                 and _same_sentence(story.tokens, anchor, near_source)
                                                 and _same_sentence(story.tokens, anchor, near_target)),
                            "between_names": int(min(near_source, near_target) < anchor < max(near_source, near_target)),
                            "offset_to_source": near_source - anchor, "offset_to_target": near_target - anchor,
                        })
    summary = summarise(rows, kinship_total / max(1, tokens_total))
    summary["stencil"] = stencil
    summary["chance_window_has_kinship_word"] = window_total / max(1, tokens_total)
    return summary, rows


def summarise(rows: list[dict], chance: float) -> dict:
    def rates(members: list[dict]) -> dict:
        count = max(1, len(members))
        return {"read_relations": len(members),
                **{key: sum(row[key] for row in members) / count
                   for key in ("on_kinship_word", "word_is_relation", "word_same_type",
                               "window_has_kinship_word", "window_same_type", "same_sentence",
                               "between_names")}}
    summary = {"chance_kinship_word": chance, "all": rates(rows),
               "correctly_read": rates([row for row in rows if row["read_correct"]]),
               "wrongly_read": rates([row for row in rows if not row["read_correct"]]),
               "top_anchor_tokens": Counter(row["anchor_token"] for row in rows).most_common(25)}
    for hop in sorted({row["hops"] for row in rows}):
        summary[f"hop_{hop}"] = rates([row for row in rows if row["hops"] == hop])
    return summary


def write(run: Path, name: str, summary: dict, rows: list[dict]) -> None:
    target = run / "eval" / name
    target.mkdir(parents=True, exist_ok=True)
    (target / "anchors.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if rows:
        with (target / "anchors.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None) -> int:
    from .evaluate import load_run
    from .runtime import PACKAGE_ROOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "train_held_out_hops"), default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args(argv)
    run = args.run if args.run.is_absolute() else PACKAGE_ROOT / args.run
    model, vocabulary, _ = load_run(run, torch.device(args.device))
    if args.split == "validation":
        stories = data.load_split("validation")
    else:
        hops = set(json.loads((run / "run.json").read_text())["train_hops"])
        stories = [story for story in data.load_split("train") if story.hops not in hops]
    if args.max_rows:
        stories = stories[::max(1, len(stories) // args.max_rows)][:args.max_rows]
    result = analyse(model, stories, vocabulary, torch.device(args.device))
    if result is None:
        raise SystemExit("this run has no anchor reader")
    summary, rows = result
    write(run, args.split, summary, rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
