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


class Encoder:
    def __init__(self, **kwargs):
        pass

    def process(self, inputs):
        return torch.tensor([[1., 0.]] * len(inputs))


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'KG').mkdir()
        (self.root / 'visual_embeddings').mkdir()
        images = ['img_a', 'img_b', 'img_c']
        labels = ['direct', 'expanded', 'distant', 'anchor']
        self.write('KG/nodes.json', [
            dict(entity_id=i, canonical_name=i, node_type='image' if i in images else 'structure')
            for i in images + labels
        ])
        self.graph = {i: [dict(relation='shown_in', neighbor=e)]
                      for i, e in zip(images, labels)}
        for a, b in [('img_a', 'img_b'), ('img_b', 'img_c')]:
            self.graph[a].append(dict(relation='visually_similar', neighbor=b))
            self.graph[b].append(dict(relation='visually_similar', neighbor=a))
        self.write('KG/graph.json', self.graph)
        self.write('entity_descriptions.json', {'expanded': 'A real definition.'})
        self.write('visual_embeddings/index.json', dict(image_ids=images, dim=2))
        vectors = torch.tensor([[math.cos(t), math.sin(t)] for t in (0., .45, .9)])
        torch.save(vectors, self.root / 'visual_embeddings/image_embs.pt')
        fake = SimpleNamespace(Qwen3VLEmbedder=Encoder)
        encoder = patch.dict(sys.modules, {'src.models.qwen3_vl_embedding': fake})
        encoder.start()
        self.addCleanup(encoder.stop)

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def model(self, **opts):
        return MicroWorld(str(self.root), no_nlp=True, visual_top_k_images=1,
                          freq_skip_ratio=1., **opts)

    @staticmethod
    def ids(result):
        return [e['entity_id'] for e in result['matched_entities']]

    def test_single_pass_one_image_hop_then_shown_in(self):
        on = self.model().build_prompt('Q', 'q.png')
        off = self.model(no_visually_similar=True).build_prompt('Q', 'q.png')
        self.assertEqual(self.ids(on), ['expanded', 'direct'])
        self.assertEqual(self.ids(off), ['direct'])
        self.assertIn('A real definition.', on['prompt'])
        self.assertNotIn('A real definition.', off['prompt'])
        self.assertNotIn('distant', on['prompt'])

    def test_two_pass_unions_before_formatting_and_preserves_text_only_call(self):
        mw = self.model()
        text = mw.build_context_from_entities(['anchor', 'anchor'])
        self.assertIn('anchor', text)
        self.assertNotIn('expanded', text)
        ctx = mw.build_context_from_entities(['anchor'], image_path='q.png')
        result = mw.build_prompt('Q', 'q.png', entities=['anchor', 'anchor'])
        self.assertEqual(ctx, result['knowledge_context'])
        self.assertEqual(result['prompt'], ctx + '\n\nQ')
        self.assertEqual(self.ids(result), ['anchor', 'expanded', 'direct'])
        self.assertEqual(self.ids(mw.build_prompt('Q', 'q.png', entities=['direct'])),
                         ['direct', 'expanded'])
        self.assertEqual(self.ids(mw.build_prompt('Q', 'q.png', entities=[])),
                         ['expanded', 'direct'])
        self.assertEqual(self.model(max_visual_entities=0).build_context_from_entities(
            ['anchor'], image_path='q.png'), text)

    def test_precompute_keeps_fixed_input_but_recomputes_retrieval_per_condition(self):
        mw = self.model(max_visual_entities=1)
        mw.precompute_visual_nn(['q.png'])
        mw.unload_visual_embedder()
        on = mw.build_prompt('Q', 'q.png', entities=['anchor'])
        mw.no_visually_similar = True
        off = mw.build_prompt('Q', 'q.png', entities=['anchor'])
        self.assertEqual(self.ids(on), ['anchor', 'expanded'])
        self.assertEqual(self.ids(off), ['anchor', 'direct'])
        self.assertEqual(on['retrieval']['nearest_images'], ['img_a'])
        self.assertEqual(on['retrieval']['expanded_images'], ['img_b'])
        self.assertEqual(off['retrieval']['expanded_images'], [])
        self.assertNotEqual(on['retrieval']['prompt_sha256'], off['retrieval']['prompt_sha256'])
        mw.no_visually_similar = False
        self.assertEqual(mw.build_prompt('Q', 'q.png', entities=['anchor']), on)

    def test_missing_or_stale_visual_files_fail_instead_of_scoring_as_text(self):
        index = self.root / 'visual_embeddings/index.json'
        content = json.loads(index.read_text())
        index.unlink()
        with self.assertRaises(FileNotFoundError):
            self.model().build_prompt('Q', 'q.png')
        self.assertEqual(self.ids(self.model(max_visual_entities=0).build_prompt(
            'Q', 'q.png', entities=['anchor'])), ['anchor'])
        for changed in (dict(visual_edge_count=None), dict(visual_edge_count=1),
                        dict(dim=9), dict(image_instruction='other'),
                        dict(image_ids=['img_a', 'img_a', 'img_c'])):
            with self.subTest(changed=changed):
                self.write('visual_embeddings/index.json', dict(content, **changed))
                with self.assertRaises(ValueError):
                    self.model().build_prompt('Q', 'q.png')

    def test_corpus_ids_need_no_prefix_and_query_uses_index_encoder(self):
        for name in ('KG/nodes.json', 'KG/graph.json', 'visual_embeddings/index.json'):
            p = self.root / name
            p.write_text(p.read_text().replace('img_', 'record-'))
        meta = json.loads((self.root / 'visual_embeddings/index.json').read_text())
        self.write('visual_embeddings/index.json', dict(meta, model='2B', visual_edge_count=2))
        mw = self.model()
        result = mw.build_prompt('Q', 'q.png', entities=[])
        self.assertEqual(self.ids(result), ['expanded', 'direct'])
        self.assertIn('2B', mw.visual_embedding_model)
        with self.assertRaises(ValueError):
            self.model(visual_embedding_model='Qwen3-VL-Embedding-8B').build_prompt('Q', 'q.png')

    def test_two_hop_limit_uses_full_unique_degree_before_truncation(self):
        self.graph['anchor'] = [dict(relation='part_of', neighbor=x)
                                for x in ['direct', 'expanded', 'distant']]
        self.graph['direct'] = [dict(relation='part_of', neighbor='second')]
        self.write('KG/graph.json', self.graph)
        nodes = json.loads((self.root / 'KG/nodes.json').read_text())
        self.write('KG/nodes.json', nodes + [dict(entity_id=k, canonical_name=k, node_type='structure')
                                            for k in ['second', 'fourth']])
        self.assertIn('second', self.model().build_context_from_entities(['anchor']))
        for kwargs in (dict(max_2hop=0), dict(no_2hop=True), dict(max_neighbors=0)):
            self.assertNotIn('second', self.model(**kwargs).build_context_from_entities(['anchor']))
        self.graph['anchor'].append(dict(relation='part_of', neighbor='fourth'))
        self.write('KG/graph.json', self.graph)
        self.assertNotIn('second', self.model(max_neighbors=1).build_context_from_entities(['anchor']))

    def test_control_export_pairs_frozen_inputs_and_refuses_overwrites(self):
        from prepare_ablation import prepare
        from hashlib import sha256
        question = dict(id='q1', question='Identify', image_path='q.png', entities=['anchor'])
        questions = self.root / 'round1.jsonl'
        questions.write_text(json.dumps(question) + '\n')
        out = self.root / 'trial'
        summary = prepare(self.model(), questions, out)
        self.assertEqual(summary['n'], 1)
        self.assertEqual(summary['prompt_changes']['hop3_on_vs_off'], 1)
        rows = {f.stem: json.loads(f.read_text()) for f in out.glob('*.jsonl')}
        self.assertEqual(set(rows), {'hop3_on', 'hop3_off', 'hop0_on', 'hop0_off', 'vis0_on', 'text_only'})
        self.assertEqual(rows['vis0_on']['prompt'], rows['text_only']['prompt'])
        self.assertTrue(rows['vis0_on']['retrieval']['visual_edges_enabled'])
        self.assertFalse(rows['text_only']['retrieval']['visual_edges_enabled'])
        self.assertEqual(summary['prompt_changes']['vis0_on_vs_text_only'], 0)
        for k, row in rows.items():
            self.assertEqual(row['id'], 'q1')
            self.assertEqual(row['image_path'], 'q.png')
            self.assertEqual(row['retrieval']['prompt_sha256'], sha256(row['prompt'].encode()).hexdigest())
            self.assertEqual('expanded' in row['prompt'], k in ('hop0_on', 'hop3_on'))
            self.assertEqual('direct' in row['prompt'], k not in ('vis0_on', 'text_only'))
        with self.assertRaises(FileExistsError):
            prepare(self.model(), questions, out)

    def test_node_definitions_and_inactive_control_are_explicit(self):
        from prepare_ablation import prepare
        (self.root / 'entity_descriptions.json').unlink()
        nodes = json.loads((self.root / 'KG/nodes.json').read_text())
        for node in nodes:
            if node['entity_id'] == 'direct':
                node['description'] = 'Definition in S3 node'
        self.write('KG/nodes.json', nodes)
        for key in self.graph:
            self.graph[key] = [e for e in self.graph[key] if e['relation'] == 'shown_in']
        self.write('KG/graph.json', self.graph)
        mw = self.model()
        self.assertIn('Definition in S3 node', mw.build_prompt('Q', 'q.png')['prompt'])
        questions = self.root / 'round1.jsonl'
        self.write('round1.jsonl', dict(id='q', question='Q', image_path='q.png', entities=[]))
        report = prepare(mw, questions, self.root / 'trial')
        self.assertEqual(report['visual_adjacency_count'], 0)
        self.assertIn('zero_visual_edges', report['warnings'])
        self.assertIn('unchanged_edge_prompts', report['warnings'])
        self.assertEqual(report['prompt_changes']['hop3_on_vs_off'], 0)

    def test_rank_by_frequency_before_cosine_and_handle_empty_candidates(self):
        (self.root / 'entity_descriptions.json').unlink()
        self.graph['img_c'].append(dict(relation='shown_in', neighbor='direct'))
        self.write('KG/graph.json', self.graph)
        mw = self.model(max_visual_entities=1)
        result = mw.build_prompt('Q', 'q.png', entities=[])
        self.assertEqual(self.ids(result), ['expanded'])
        self.assertAlmostEqual(result['matched_entities'][0]['visual_sim'], math.cos(.45), places=4)
        mw.freq_skip_ratio = .3
        self.assertEqual(mw.build_prompt('Q', 'q.png', entities=[])['prompt'], 'Q')
        mw.freq_skip_ratio = 1.
        mw.visual_top_k_images = 0
        self.assertEqual(mw.build_prompt('Q', 'q.png', entities=[])['prompt'], 'Q')
