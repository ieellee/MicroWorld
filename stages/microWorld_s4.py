import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

SUPPORT_DIR  = Path(__file__).parent / "support"
IMAGE_INSTRUCTION = "Represent this microscopy image for knowledge graph node retrieval"

MODEL_PATHS = {
    '2B': str(Path(__file__).parent / "Qwen3-VL-Embedding" / "models" / "Qwen3-VL-Embedding-2B"),
    '8B': str(Path(__file__).parent / "Qwen3-VL-Embedding" / "models" / "Qwen3-VL-Embedding-8B"),
}

def load_embedder(model_size: str, device: str):
    sys.path.insert(0, str(Path(__file__).parent / "Qwen3-VL-Embedding"))
    from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
    model_path = MODEL_PATHS[model_size]
    print(f"[S4] ：{model_path}  (device={device})")
    embedder = Qwen3VLEmbedder(
        model_name_or_path=model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    return embedder


@torch.no_grad()
def embed_batch(embedder, inputs: list[dict], device: str) -> torch.Tensor:
    embs = embedder.process(inputs)
    if isinstance(embs, torch.Tensor):
        embs = embs.to(device)
    else:
        embs = torch.tensor(embs, dtype=torch.float32, device=device)
    # L2 ， = 
    embs = torch.nn.functional.normalize(embs, dim=-1)
    return embs.cpu()


def embed_images(embedder, image_paths: list[str], captions: list[str],
                 batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:

    img_embs_all   = []
    mixed_embs_all = []
    n = len(image_paths)

    for i in range(0, n, batch_size):
        batch_paths   = image_paths[i: i + batch_size]
        batch_captions = captions[i: i + batch_size]
        b = len(batch_paths)

        print(f"   {i+1}~{i+b}/{n} ...", end='\r')

        img_inputs = [
            {"image": p,
             "instruction": IMAGE_INSTRUCTION}
            for p in batch_paths
        ]
        mixed_inputs = [
            {"image": p,
             "text": f"Caption: {cap}",
             "instruction": "Represent this image-text pair for biomedical knowledge retrieval"}
            for p, cap in zip(batch_paths, batch_captions)
        ]

        img_embs_all.append(embed_batch(embedder, img_inputs, device))
        mixed_embs_all.append(embed_batch(embedder, mixed_inputs, device))

    print()
    return torch.cat(img_embs_all, dim=0), torch.cat(mixed_embs_all, dim=0)


def embed_entities(embedder, entity_names: list[str],
                   batch_size: int, device: str) -> torch.Tensor:
    """。"""
    all_embs = []
    n = len(entity_names)
    for i in range(0, n, batch_size):
        batch = entity_names[i: i + batch_size]
        b = len(batch)
        print(f"   {i+1}~{i+b}/{n} ...", end='\r')
        inputs = [
            {"text": name,
             "instruction": "Represent this biomedical entity name for visual alignment"}
            for name in batch
        ]
        all_embs.append(embed_batch(embedder, inputs, device))
    print()
    return torch.cat(all_embs, dim=0)


def compute_visually_similar_edges(
    image_embs: torch.Tensor,
    image_ids: list[str],
    threshold: float,
    chunk_size: int = 256,
) -> list[tuple[str, str]]:

    n = len(image_ids)
    if image_embs.ndim != 2 or image_embs.shape[0] != n or len(set(image_ids)) != n:
        raise ValueError("Expected one image embedding per unique image ID")
    if not -1 <= threshold <= 1 or chunk_size < 1:
        raise ValueError("Invalid threshold or chunk size")
    image_embs = image_embs.float()
    norms = image_embs.norm(dim=1, keepdim=True)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Non-finite or zero image vector")
    image_embs = image_embs / norms
    pairs: list[tuple[str, str]] = []

    for i in range(0, n, chunk_size):
        chunk_i = image_embs[i: i + chunk_size]
        for j in range(i, n, chunk_size):
            chunk_j = image_embs[j: j + chunk_size]
            sim = chunk_i @ chunk_j.T      # (ci, cj)
            #  (row, col)
            rows, cols = (sim >= threshold).nonzero(as_tuple=True)
            for r, c in zip(rows.tolist(), cols.tolist()):
                global_i = i + r
                global_j = j + c
                if global_i < global_j:
                    pairs.append((image_ids[global_i], image_ids[global_j]))

    print(f"[S4]  {len(pairs)}  visually_similar （threshold={threshold}）")
    return pairs


def replace_visual_edges(edges_path, image_ids, pairs):
    graph_path = edges_path.with_name("graph.json")
    if edges_path == graph_path:
        raise ValueError("edges and graph must have different paths")
    with edges_path.open(encoding="utf-8") as f:
        edges = [e for e in json.load(f) if e["relation_type"] != "visually_similar"]
    next_id = max((e["relation_id"] for e in edges), default=-1) + 1
    edges.extend(dict(src_id=a, dst_id=b, relation_type="visually_similar", relation_id=i)
                 for i, (a, b) in enumerate(pairs, next_id))
    graph = defaultdict(list)
    for image_id in image_ids:
        graph[image_id] = []
    for edge in edges:
        a, b, rel = edge["src_id"], edge["dst_id"], edge["relation_type"]
        graph[a].append({"neighbor": b, "relation": rel})
        if rel != "shown_in":
            graph[b].append({"neighbor": a, "relation": rel})
    with TemporaryDirectory(dir=edges_path.parent) as tmp:
        for path, obj in [(edges_path, edges), (graph_path, graph)]:
            with (Path(tmp) / path.name).open("w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
        for path in (edges_path, graph_path):
            (Path(tmp) / path.name).replace(path)
    print(f"[S4] {graph_path}: {len(pairs)} visually_similar edges")


def main():
    parser = argparse.ArgumentParser(description="MicroWorld S4")
    parser.add_argument('--model', choices=['2B', '8B'], help="Default 2B or cached image encoder")
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--sim_threshold', type=float, default=0.85)
    parser.add_argument('--skip_images', action='store_true', help="Reuse indexed image vectors")
    parser.add_argument('--skip_entities', action='store_true')
    parser.add_argument('--skip_edges', action='store_true', help="Leave edges and graph untouched")
    parser.add_argument('--support_dir', type=Path, default=SUPPORT_DIR)
    for key in ("index", "nodes", "edges", "vis_dir"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if not -1 <= args.sim_threshold <= 1 or args.batch <= 0:
        parser.error("Expected -1 <= sim_threshold <= 1 and batch > 0")
    if args.skip_images and args.skip_entities and args.skip_edges:
        return

    sd = args.support_dir
    vis_dir = args.vis_dir or sd / 'visual_embeddings'
    edges_path = args.edges or sd / 'KG' / 'edges.json'
    with (args.index or sd / 'dataset_index.json').open(encoding="utf-8") as f:
        rows = [r for r in json.load(f) if r.get('valid', True)]
    with (args.nodes or sd / 'KG' / 'nodes.json').open(encoding="utf-8") as f:
        nodes = [n for n in json.load(f) if n['node_type'] != 'image']
    image_ids = [r['id'] for r in rows]
    paths = [r['image_path'] for r in rows]
    captions = [r.get('caption', '') for r in rows]
    if not image_ids or not all(image_ids) or len(set(image_ids)) != len(image_ids):
        raise ValueError("Dataset needs nonempty, unique image IDs")
    entity_ids = [n['entity_id'] for n in nodes]
    names = [n['canonical_name'] for n in nodes]
    manifest = hashlib.sha256(json.dumps([image_ids, paths, captions]).encode()).hexdigest()
    entity_manifest = hashlib.sha256(json.dumps([entity_ids, names]).encode()).hexdigest()

    vis_dir.mkdir(parents=True, exist_ok=True)
    index_path = vis_dir / 'index.json'
    old = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    img_path = vis_dir / 'image_embs.pt'
    reuse = args.skip_images and (img_path.exists() or not args.skip_edges)
    model = args.model or (old.get("model") if reuse else None) or "2B"
    if reuse:
        if (model not in MODEL_PATHS or old.get("image_ids") != image_ids or old.get("model") != model
                or old.get("image_manifest_sha256", manifest) != manifest
                or old.get("image_instruction", IMAGE_INSTRUCTION) != IMAGE_INSTRUCTION):
            raise ValueError("Cached image metadata differs, rerun without --skip_images")
        if "image_manifest_sha256" not in old:
            print("[S4] Legacy index, verify paths, captions and image content before reuse")
        image_embs = torch.load(img_path, map_location="cpu", weights_only=True)
        if image_embs.ndim != 2 or tuple(image_embs.shape) != (len(image_ids), old.get("dim")):
            raise ValueError("Cached image vectors do not match the index")
    else:
        image_embs = None

    write_entities = bool(names) and not args.skip_entities
    if write_entities or not args.skip_images:
        embedder = load_embedder(model, args.device)
    if not args.skip_images:
        image_embs, mixed = embed_images(embedder, paths, captions, args.batch, args.device)
        if image_embs.ndim != 2 or image_embs.shape[0] != len(rows) or mixed.shape != image_embs.shape:
            raise ValueError("Encoder output does not match the image manifest")
    dim = image_embs.shape[1] if image_embs is not None else None
    if write_entities:
        entities = embed_entities(embedder, names, args.batch, args.device)
        if (entities.ndim != 2 or entities.shape[0] != len(names)
                or (dim is not None and entities.shape[1] != dim)):
            raise ValueError("Inconsistent entity embedding dimensions")
        dim = entities.shape[1]
    elif (not (vis_dir / 'entity_embs.pt').exists() or old.get("entity_ids") != entity_ids
          or old.get("entity_manifest_sha256", entity_manifest) != entity_manifest
          or old.get("model") != model or old.get("dim") != dim):
        entity_ids = []

    meta = dict(
        image_ids=image_ids if image_embs is not None else [], entity_ids=entity_ids,
        dim=dim, model=model, image_instruction=IMAGE_INSTRUCTION,
        model_name_or_path=old.get("model_name_or_path") if reuse else MODEL_PATHS[model],
        visual_edge_count=old.get("visual_edge_count") if reuse else None,
        sim_threshold=old.get("sim_threshold") if reuse else None,
    )
    if not args.skip_images or (reuse and "image_manifest_sha256" in old):
        meta["image_manifest_sha256"] = manifest
    if entity_ids and (write_entities or "entity_manifest_sha256" in old):
        meta["entity_manifest_sha256"] = entity_manifest
    with TemporaryDirectory(dir=vis_dir) as tmp:
        tmp = Path(tmp)
        if not args.skip_images:
            torch.save(image_embs, tmp / img_path.name)
            torch.save(mixed, tmp / 'image_mixed_embs.pt')
        if write_entities:
            torch.save(entities, tmp / 'entity_embs.pt')
        if not args.skip_edges:
            pairs = compute_visually_similar_edges(image_embs, image_ids, args.sim_threshold)
            replace_visual_edges(edges_path, image_ids, pairs)
            meta.update(sim_threshold=args.sim_threshold, visual_edge_count=len(pairs))
        for path in tmp.glob("*.pt"):
            path.replace(vis_dir / path.name)
        (tmp / 'index.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        (tmp / 'index.json').replace(index_path)
    print(f"[S4] {index_path}")


if __name__ == '__main__':
    main()
