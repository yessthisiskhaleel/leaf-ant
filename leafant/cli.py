"""Leaf Ant CLI — `leafant predict|eval|train`.

Installed via `pip install -e .` (console script `leafant`). Also runnable as
`python -m leafant.cli`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _load_agent(path, device):
    from .agent import LeafAnt

    return LeafAnt.load(path, device)


def cmd_predict(args):
    agent = _load_agent(args.checkpoint, args.device)
    if args.questions:
        questions = json.loads(args.questions)
    elif args.option:
        questions = {"label": {"type": "choice", "instructions": "Which label fits this text?",
                               "criteria": {c: None for c in args.option}}}
    else:
        questions = {
            "department": {"type": "choice", "instructions": "Which team should handle this message?",
                           "criteria": {"billing": "refunds, invoices, charges",
                                        "technical": "bugs, crashes, outages",
                                        "shipping": "packages, delivery, tracking",
                                        "returns": "exchanges, damaged items, return labels"}},
            "urgent": {"type": "noul", "instructions": "Does this need an answer today?"}}
    if args.interactive:
        print("type a message (empty line quits):")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                break
            print(json.dumps(agent.predict(line, questions)["answers"], indent=2))
        return 0
    state = args.state or args.text
    if not state:
        raise SystemExit("provide --state, --interactive, or positional text")
    out = agent.predict(state, questions)["answers"]
    print(json.dumps(out, indent=2))
    return 0


def cmd_eval(args):
    from .data import read_jsonl
    from .evals import metrics_from_predictions, collect_predictions

    agent = _load_agent(args.checkpoint, args.device)
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    preds = collect_predictions(agent, rows, batch_size=args.batch_size)
    rep = metrics_from_predictions(preds, args.data)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    rc = 0
    if args.min_accuracy is not None and rep.get("overall", {}).get("accuracy", 0) < args.min_accuracy:
        rc = 1
    return rc


def cmd_train(args):
    from .data import read_jsonl
    from .util import seed_everything
    from .train import TrainConfig, finetune

    seed_everything(args.seed)
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                      lr=args.lr, seed=args.seed, device=args.device,
                      max_state_len=args.max_state_len, max_opt_len=args.max_opt_len)
    agent, hist = finetune(rows, cfg, out_dir=args.out, resume=args.resume)
    print(json.dumps({"loss": [round(x, 4) for x in hist["loss"]],
                      "out": args.out, "n_items": hist["n_items"]}, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="leafant",
                                 description="Leaf Ant decision engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="predict answers for a state")
    p.add_argument("text", nargs="?", help="state text (or use --interactive)")
    p.add_argument("--state", dest="state", default=None)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--checkpoint", default="results/leafant-demo-checkpoint")
    p.add_argument("--questions", default=None,
                   help='JSON questions dict; default asks a choice over --option')
    p.add_argument("--option", action="append", default=[],
                   help="ad-hoc choice option labels (repeatable)")
    p.add_argument("--device", default="cpu")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("eval", help="evaluate a checkpoint on a JSONL suite")
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--min-accuracy", type=float, default=None,
                   help="exit 1 when accuracy falls below this gate")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("train", help="fine-tune on a JSONL dataset")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-state-len", type=int, default=128)
    p.add_argument("--max-opt-len", type=int, default=48)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", default=None,
                   help="checkpoint dir with last.ckpt to resume from")
    p.set_defaults(fn=cmd_train)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except ModuleNotFoundError as error:
        if error.name in {"torch", "transformers", "safetensors", "sentencepiece"}:
            ap.error('Install the text extra with pip install "leafant[text]".')
        raise


if __name__ == "__main__":
    sys.exit(main())
