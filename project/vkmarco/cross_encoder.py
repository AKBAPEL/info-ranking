"""Fine-tune and run a query-document cross-encoder on VK MARCO."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .dataset import load_dataset, make_split, ndcg_per_query
from .documents import load_document_cache


_LOG = logging.getLogger(__name__)


class EncodedPairs(Dataset):
    def __init__(self, input_ids, attention_mask, labels=None):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        item = {
            "input_ids": torch.from_numpy(self.input_ids[index].astype(np.int64)),
            "attention_mask": torch.from_numpy(self.attention_mask[index].astype(np.int64)),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.float32)
        return item


def _doc_text(title, body):
    return (title + " " + body).strip()


def encode_pairs(pairs, queries, documents, tokenizer, max_length, batch_size=1024):
    size = len(pairs)
    input_ids = np.zeros((size, max_length), dtype=np.int32)
    attention_mask = np.zeros((size, max_length), dtype=np.int32)
    qids = pairs["qid"].to_numpy()
    dids = pairs["did"].to_numpy()
    started = perf_counter()
    for start in range(0, size, batch_size):
        stop = min(start + batch_size, size)
        query_texts = [queries[int(qid)] for qid in qids[start:stop]]
        doc_texts = [_doc_text(*documents.get(str(did), ("", ""))) for did in dids[start:stop]]
        encoded = tokenizer(
            query_texts, doc_texts, padding="max_length", truncation=True,
            max_length=max_length, return_tensors="np",
        )
        input_ids[start:stop] = encoded["input_ids"]
        attention_mask[start:stop] = encoded["attention_mask"]
        if start and start % (batch_size * 20) == 0:
            _LOG.info("Encoded %d/%d pairs in %.1fs", stop, size, perf_counter() - started)
    _LOG.info("Encoded %d pairs in %.1fs", size, perf_counter() - started)
    return input_ids, attention_mask


def evaluate(model, dataset, qids, labels, pairs, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions = []
    model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            logits = model(**batch).logits.squeeze(-1)
            predictions.append(logits.float().cpu().numpy())
    scores = np.concatenate(predictions)
    metric = ndcg_per_query(pairs, scores)
    return float(metric.mean()), scores


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, problem_type="regression"
    ).to(device)
    if args.init_checkpoint:
        model.load_state_dict(torch.load(args.init_checkpoint, map_location=device))
    queries, pairs = load_dataset(args.data_dir)
    documents = load_document_cache(args.documents)
    split = make_split(queries, pairs, seed=args.seed)
    parts = pairs["qid"].map(split)
    train_rows = parts.eq("train").to_numpy()
    dev_rows = parts.eq("dev").to_numpy()
    train_pairs = pairs.loc[train_rows].reset_index(drop=True)
    dev_pairs = pairs.loc[dev_rows].reset_index(drop=True)
    if args.train_fraction < 1.0:
        train_qids = np.array(sorted(set(train_pairs["qid"])))
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(train_qids, size=max(1, int(len(train_qids) * args.train_fraction)),
                          replace=False)
        train_pairs = train_pairs[train_pairs["qid"].isin(set(keep))].reset_index(drop=True)
        _LOG.info("Sampled %d/%d train queries (%d pairs)",
                  len(keep), len(train_qids), len(train_pairs))
    if args.max_train:
        train_pairs = train_pairs.iloc[:args.max_train].reset_index(drop=True)
    if args.max_dev:
        dev_pairs = dev_pairs.iloc[:args.max_dev].reset_index(drop=True)

    _LOG.info("Encoding train pairs")
    train_ids, train_mask = encode_pairs(train_pairs, queries, documents, tokenizer,
                                         args.max_length, args.encode_batch)
    _LOG.info("Encoding dev pairs")
    dev_ids, dev_mask = encode_pairs(dev_pairs, queries, documents, tokenizer,
                                     args.max_length, args.encode_batch)
    train_data = EncodedPairs(train_ids, train_mask, train_pairs["label"].to_numpy())
    dev_data = EncodedPairs(dev_ids, dev_mask)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    steps = len(train_loader) * args.epochs
    warmup = int(steps * args.warmup)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_function = torch.nn.SmoothL1Loss()

    args.output.mkdir(parents=True, exist_ok=True)
    best_path = args.output / "best.pt"
    best_metric = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        started = perf_counter()
        for step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(**batch).logits.squeeze(-1)
                loss = loss_function(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if step % args.log_every == 0:
                _LOG.info("Epoch %d step %d/%d loss %.4f %.1fs", epoch, step, len(train_loader),
                          running / step, perf_counter() - started)
        metric, _ = evaluate(model, dev_data, dev_pairs["qid"].to_numpy(),
                             dev_pairs["label"].to_numpy(), dev_pairs, device, args.batch_size * 2)
        history.append({"epoch": epoch, "loss": running / max(1, len(train_loader)),
                        "dev_ndcg": metric, "seconds": perf_counter() - started})
        _LOG.info("Epoch %d dev nDCG@10 %.6f", epoch, metric)
        if metric > best_metric:
            best_metric = metric
            torch.save(model.state_dict(), best_path)
            (args.output / "best.json").write_text(json.dumps(
                {"model": args.model, "epoch": epoch, "dev_ndcg": metric, "args": vars(args)},
                indent=2, default=str) + "\n")
    pd.DataFrame(history).to_csv(args.output / "history.csv", index=False)
    _LOG.info("Best dev nDCG@10 %.6f", best_metric)
    return best_path, best_metric


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=1, problem_type="regression"
    ).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)
    model.eval()
    queries, pairs = load_dataset(args.data_dir)
    documents = load_document_cache(args.documents)
    split = make_split(queries, pairs, seed=args.seed)
    parts = pairs["qid"].map(split)
    test = pairs["label"].lt(0).to_numpy()
    wanted = np.zeros(len(pairs), dtype=bool)
    if "train" in args.splits:
        wanted |= parts.eq("train").to_numpy()
    if "dev" in args.splits:
        wanted |= parts.eq("dev").to_numpy()
    if "holdout" in args.splits:
        wanted |= parts.eq("holdout").to_numpy()
    if "test" in args.splits:
        wanted |= test
    selected = pairs.loc[wanted].reset_index(drop=True)
    ids, mask = encode_pairs(selected, queries, documents, tokenizer, args.max_length,
                             args.encode_batch)
    dataset = EncodedPairs(ids, mask)
    loader = DataLoader(dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    predictions = []
    started = perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for step, batch in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            predictions.append(model(**batch).logits.squeeze(-1).float().cpu().numpy())
            if step % args.log_every == 0:
                _LOG.info("Scored %d/%d batches in %.1fs", step, len(loader), perf_counter() - started)
    scores = np.zeros(len(pairs), dtype=np.float32)
    scores[wanted] = np.concatenate(predictions)
    args.output_scores.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_scores.with_suffix(".tmp.npz")
    np.savez(temporary, scores=scores)
    temporary.replace(args.output_scores)
    submission = pd.DataFrame({"ObjectId": pairs.loc[test, "oid"].to_numpy(),
                               "Score": scores[test]})
    submission.sort_values("ObjectId").to_csv(args.submission, index=False)
    _LOG.info("Saved scores for %d selected pairs and submission for %d objects",
              wanted.sum(), test.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("ir-project-data"))
    parser.add_argument("--documents", type=Path, default=Path("artifacts/documents.pkl"))
    parser.add_argument("--model", default="cointegrated/rubert-tiny2")
    parser.add_argument("--revision", help="Hugging Face model revision for prediction")
    parser.add_argument("--output", type=Path, default=Path("artifacts/cross_encoder"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--output-scores", type=Path, default=Path("artifacts/ce_scores.npz"))
    parser.add_argument("--submission", type=Path, default=Path("submission_ce.csv"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--encode-batch", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-dev", type=int, default=0)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--mode", choices=("train", "predict"), default="train")
    parser.add_argument("--splits", default="dev,test")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.mode == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
