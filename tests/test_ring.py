import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from microworld import MicroWorld
from prepare_ablation import prepare
from stages.microWorld_s4 import compute_visually_similar_edges, replace_visual_edges

N = 24


def vector(k):
    angle = math.tau * k / N
    return [math.cos(angle), math.sin(angle)]


class RingEncoder:
    def __init__(self, **kwargs):
        pass

    def process(self, inputs):
        return torch.tensor([vector(int(item['image']) + .1) for item in inputs])


def ring_check(root):
    kg = root / 'KG'
    vis = root / 'visual_embeddings'
    kg.mkdir()
    vis.mkdir()
    images = [f'img_{i:05}' for i in range(N)]
    entities = [f'entity_{i:05}' for i in range(N)]
    names = [f'object-{i:02}' for i in range(N)]
    nodes = [dict(entity_id=e, canonical_name=n, node_type='structure')
             for e, n in zip(entities, names)]
    nodes += [dict(entity_id=k, canonical_name=k, node_type='image') for k in images]
    (kg/'nodes.json').write_text(json.dumps(nodes))
    edges = []
    for i, image in enumerate(images):
        if i not in (1, 23):
            edges.append(dict(src_id=image, dst_id=entities[i], relation_type='shown_in'))
        edges.append(dict(src_id=entities[i], dst_id=entities[(i+1) % N], relation_type='part_of'))
    (kg/'edges.json').write_text(json.dumps([dict(e, relation_id=j) for j, e in enumerate(edges)]))
    embs = torch.tensor([vector(i) for i in range(N)])
    pairs = compute_visually_similar_edges(embs, images, .85)
    replace_visual_edges(kg/'edges.json', images, pairs)
    torch.save(embs, vis/'image_embs.pt')
    (vis/'index.json').write_text(json.dumps(dict(image_ids=images, dim=2, model='2B',
                                                visual_edge_count=len(pairs), sim_threshold=.85)))
    rounds = [dict(id=f'q{i}', question='Identify this object.', image_path=str(i),
                   entities=[names[i]]) for i in range(N)]
    questions = root/'round1.jsonl'
    questions.write_text(''.join(json.dumps(row)+'\n' for row in rounds))
    mw = MicroWorld(str(root), no_nlp=True)
    fake = SimpleNamespace(Qwen3VLEmbedder=RingEncoder)
    with patch.dict(sys.modules, {'src.models.qwen3_vl_embedding': fake}):
        report = prepare(mw, questions, root/'runs')
    changed = {'expanded_images': 0, 'selected_visual_ids': 0, 'prompt_sha256': 0}
    for row in rounds:
        mw.no_visually_similar = False
        on = mw.build_prompt(row['question'], row['image_path'])['retrieval']
        mw.no_visually_similar = True
        off = mw.build_prompt(row['question'], row['image_path'])['retrieval']
        for metric in changed:
            changed[metric] += int(on[metric] != off[metric])
    return dict(queries=N, undirected_edges=len(pairs), single_pass_changes=changed,
                two_pass_prompt_changes=report['prompt_changes'])


class RingTest(unittest.TestCase):
    def test_fixed_vectors_allow_expansion_but_not_every_prompt_must_change(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            report = ring_check(Path(tmp))
        print('Synthetic CPU fixture:', json.dumps(report))
        self.assertEqual(report['undirected_edges'], 48)
        self.assertEqual(report['single_pass_changes']['expanded_images'], N)
        self.assertGreater(report['single_pass_changes']['prompt_sha256'], 0)
        self.assertGreater(report['two_pass_prompt_changes']['hop3_on_vs_off'], 0)
        self.assertEqual(report['two_pass_prompt_changes']['vis0_on_vs_text_only'], 0)
