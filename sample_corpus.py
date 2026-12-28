import argparse
import hashlib
import json
import platform
import random
from pathlib import Path


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def sample_corpus(source: Path, output_dir: Path, *, pool: str, count: int,
                  seed: int, id_field: str = "id") -> dict:
    if not pool.strip() or not id_field.strip() or count < 1 or seed < 0:
        raise ValueError("provide pool, id field, positive count and nonnegative seed")
    if output_dir.exists():
        raise FileExistsError(f"choose a new output directory: {output_dir}")
    source_hash = hashlib.sha256()
    sample_hash = hashlib.sha256()
    offsets = {}
    with source.open("rb") as file:
        offset = 0
        for line_no, raw in enumerate(file, 1):
            source_hash.update(raw)
            try:
                obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
            except ValueError as exc:
                raise ValueError(f"line {line_no}: {exc}") from exc
            key = obj.get(id_field) if isinstance(obj, dict) else None
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"line {line_no}: expected nonblank string {id_field}")
            if key in offsets:
                raise ValueError(f"line {line_no}: duplicate ID {key!r}")
            offsets[key] = offset
            offset += len(raw)

        if count > len(offsets):
            raise ValueError(f"requested {count} records from {len(offsets)}")
        ids = sorted(offsets)
        random.Random(seed).shuffle(ids)
        selected = ids[:count]
        output_dir.mkdir(parents=True, exist_ok=False)
        with (output_dir / "sample.jsonl").open("xb") as sample:
            for key in selected:
                file.seek(offsets[key])
                row = file.readline().rstrip(b"\r\n") + b"\n"
                sample.write(row)
                sample_hash.update(row)

    manifest = {
        "pool": pool, "source": str(source), "source_sha256": source_hash.hexdigest(),
        "pool_size": len(ids), "id_field": id_field, "seed": seed, "count": count,
        "method": "First count IDs after random.Random(seed).shuffle on sorted string IDs",
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "sample_sha256": sample_hash.hexdigest(), "selected_ids": selected,
    }
    with (output_dir / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description='Draw a reproducible subset from a JSONL corpus.')
    parser.add_argument("--input", dest="source", type=Path, required=True,
                        help="UTF-8 JSONL with a unique string ID per record")
    parser.add_argument("--output-dir", type=Path, required=True, help="new run directory")
    parser.add_argument("--pool", required=True, help="source population label and version")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--id-field", default="id")
    args = parser.parse_args()
    try:
        sample_corpus(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
