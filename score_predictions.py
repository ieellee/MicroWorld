import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

VQA_COUNTS = {"Hypothesis Generation": 420, "Perception": 392, "Experiment Proposal": 230}
COARSE = ("Modality", "Sub-modality", "Domain", "Sub-domain", "Stain")
TASKS = {"microvqa": tuple(VQA_COUNTS), "microbench": (*COARSE, "Classification")}


def _unique_keys(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON field")
    return row


def _read(path):
    rows = {}
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for line, raw in enumerate(f, 1):
            digest.update(raw)
            try:
                row = json.loads(raw, object_pairs_hook=_unique_keys)
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            key = row.get("id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key or key.strip() != key:
                raise ValueError(f"{path}:{line}: expected a nonempty string id without padding")
            if key in rows:
                raise ValueError(f"{path}:{line}: duplicate id {key!r}")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: empty file")
    return rows, digest.hexdigest()


def _task_key(name):
    return name.lower().replace(" ", "").replace("-", "").replace("_", "") if isinstance(name, str) else ""


def _summary(counts):
    n = counts["n"]
    return {"correct": counts["correct"], "n": n, "failed": counts["failed"],
            "accuracy_pct": 100 * counts["correct"] / n}


def score(benchmark, run_id, gold_path, prediction_path, *, subset=False):
    if not isinstance(run_id, str) or not run_id.strip() or run_id.strip() != run_id:
        raise ValueError("expected a nonempty run_id without padding")
    gold, gold_hash = _read(gold_path)
    predictions, pred_hash = _read(prediction_path)
    missing = gold.keys() - predictions.keys()
    extra = predictions.keys() - gold.keys()
    if missing or extra:
        raise ValueError(f"ID mismatch: missing={len(missing)} {sorted(missing)[:3]}, "
                         f"extra={len(extra)} {sorted(extra)[:3]}")
    tasks = TASKS[benchmark]
    canonical = {_task_key(t): t for t in tasks}
    counts = {t: Counter() for t in tasks}
    for key, item in gold.items():
        task = canonical.get(_task_key(item.get("task")))
        if task is None:
            raise ValueError(f"{key}: expected one of {tasks}")
        answer = item.get("answer")
        if type(answer) not in (int, str) or not str(answer).strip():
            raise ValueError(f"{key}: invalid gold answer")
        row = predictions[key]
        if row.get("run_id") != run_id:
            raise ValueError(f"{key}: missing or mismatched run_id, expected {run_id!r}")
        if "prediction" not in row or row.get("status", "ok") not in ("ok", "failed"):
            raise ValueError(f"{key}: prediction required, optional status must be ok or failed")
        value = row["prediction"]
        if value is not None and type(value) not in (int, str):
            raise ValueError(f"{key}: expected an option label or null")
        failed = row.get("status") == "failed" or value is None or not str(value).strip()
        counts[task]["n"] += 1
        counts[task]["failed"] += int(failed)
        counts[task]["correct"] += int(not failed and str(value).strip() == str(answer).strip())

    sizes = {task: c["n"] for task, c in counts.items()}
    if not subset and (not all(sizes.values()) or (benchmark == "microvqa" and sizes != VQA_COUNTS)):
        raise ValueError(f"unexpected manifest task counts {sizes}. Check the benchmark split "
                         "or use --subset for a deliberately limited evaluation")
    result = {"benchmark": benchmark, "run_id": run_id, "subset": subset,
              "gold_sha256": gold_hash, "predictions_sha256": pred_hash,
              "tasks": {t: _summary(c) for t, c in counts.items() if c["n"]},
              "overall": _summary(sum(counts.values(), Counter()))}
    if benchmark == "microbench":
        coarse = sum((counts[t] for t in COARSE), Counter())
        if coarse["n"]:
            result["coarse"] = _summary(coarse)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Score one run against an independent JSONL answer manifest.', formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", choices=TASKS, required=True)
    parser.add_argument("--run-id", required=True, help="unique for each configuration, seed and repeat")
    parser.add_argument("--subset", action="store_true", help="allow a partial gold manifest, still require every ID")
    parser.add_argument("gold_path")
    parser.add_argument("prediction_path")
    try:
        print(json.dumps(score(**vars(parser.parse_args())), indent=2, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
