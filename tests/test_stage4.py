import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from stages import microWorld_s4 as s4


class Stage4Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.kg = self.root / 'KG'
        self.kg.mkdir()
        self.vis = self.root / 'visual_embeddings'
        self.ids = ['photo_a', 'photo_b', 'photo_c']
        self.rows = [dict(id=k, image_path=k+'.jpg') for k in self.ids]
        self.index = self.root / 'dataset_index.json'
        self.index.write_text(json.dumps(self.rows))
        nodes = [dict(entity_id=k, node_type='image') for k in self.ids]
        nodes.append(dict(entity_id='e', canonical_name='object', node_type='structure'))
        (self.kg/'nodes.json').write_text(json.dumps(nodes))
        self.base = dict(src_id='photo_a', dst_id='e', relation_id=7, relation_type='shown_in')
        self.edges = self.kg / 'edges.json'
        old = dict(src_id='photo_a', dst_id='photo_c', relation_id=8, relation_type='visually_similar')
        self.edges.write_text(json.dumps([self.base, old]))
        self.features = torch.tensor([[1., 0.], [.96, .28], [0., 1.]])

    def run_cli(self, *args):
        argv = ['s4', '--support_dir', str(self.root), '--device', 'cpu', *args]
        with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()), \
                patch.object(s4, 'load_embedder') as load, \
                patch.object(s4, 'embed_images', return_value=(self.features, self.features)), \
                patch.object(s4, 'embed_entities', return_value=torch.tensor([[0., 1.]])):
            s4.main()
        return load

    def test_rebuild_replaces_edges_and_can_be_empty(self):
        self.run_cli('--model', '8B')
        edges = json.loads(self.edges.read_text())
        self.assertEqual(edges, [self.base, dict(src_id='photo_a', dst_id='photo_b',
                                                relation_type='visually_similar', relation_id=8)])
        graph = json.loads((self.kg/'graph.json').read_text())
        self.assertEqual(graph['photo_a'], [{'neighbor': 'e', 'relation': 'shown_in'},
                                            {'neighbor': 'photo_b', 'relation': 'visually_similar'}])
        self.assertEqual(graph['photo_b'], [{'neighbor': 'photo_a', 'relation': 'visually_similar'}])
        self.assertFalse(graph.get('e'))
        old = self.edges.read_bytes()
        self.run_cli('--skip_images', '--skip_entities', '--model', '8B').assert_not_called()
        self.assertEqual(self.edges.read_bytes(), old)
        self.run_cli('--skip_images', '--skip_entities', '--model', '8B', '--sim_threshold', '0.99')
        self.assertEqual(json.loads(self.edges.read_text()), [self.base])
        self.assertNotIn('visually_similar', (self.kg/'graph.json').read_text())
        meta = json.loads((self.vis/'index.json').read_text())
        self.assertEqual((meta['model'], meta['dim'], meta['sim_threshold'], meta['visual_edge_count']),
                         ('8B', 2, .99, 0))

    def test_custom_edges_graph_and_skip(self):
        alt = self.root / 'alternate'
        alt.mkdir()
        path = alt / 'custom.json'
        path.write_bytes(self.edges.read_bytes())
        self.run_cli('--edges', str(path), '--skip_entities')
        self.assertTrue((alt/'graph.json').is_file())
        self.assertFalse((self.kg/'graph.json').exists())
        self.assertIn('photo_c', self.edges.read_text())
        before = path.read_bytes()
        self.run_cli('--edges', str(path), '--skip_edges')
        self.assertEqual(path.read_bytes(), before)
        self.assertIsNone(json.loads((self.vis/'index.json').read_text())['visual_edge_count'])

    def test_refuse_stale_cache(self):
        self.run_cli('--skip_entities')
        old = (self.vis/'index.json').read_bytes()
        with self.assertRaises(ValueError):
            self.run_cli('--skip_images', '--skip_entities', '--model', '8B')
        self.index.write_text(json.dumps(self.rows[::-1]))
        with self.assertRaises(ValueError):
            self.run_cli('--skip_images', '--skip_entities')
        self.index.write_text(json.dumps([dict(r, caption='changed') for r in self.rows]))
        with self.assertRaises(ValueError):
            self.run_cli('--skip_images', '--skip_entities')
        self.assertEqual((self.vis/'index.json').read_bytes(), old)
        self.index.write_text(json.dumps(self.rows))
        torch.save(self.features[:2], self.vis/'image_embs.pt')
        with self.assertRaises(ValueError):
            self.run_cli('--skip_images', '--skip_entities')

    def test_legacy_cache_with_known_model_and_ids(self):
        self.vis.mkdir()
        index = self.vis / 'index.json'
        index.write_text(json.dumps(dict(image_ids=self.ids, model='8B', dim=2)))
        torch.save(self.features, self.vis/'image_embs.pt')
        self.run_cli('--skip_images', '--skip_entities').assert_not_called()
        meta = json.loads(index.read_text())
        self.assertNotIn('image_manifest_sha256', meta)
        self.assertEqual(meta['model'], '8B')
        self.assertEqual(meta['visual_edge_count'], 1)
        self.assertEqual(meta['entity_ids'], [])

    def test_cosine_boundary_and_chunks(self):
        vectors = torch.tensor([[1., 0.], [.6, .8], [0., 1.]])
        pairs = s4.compute_visually_similar_edges(vectors, self.ids, .8, chunk_size=2)
        self.assertEqual(pairs, [('photo_b', 'photo_c')])
        with self.assertRaises(ValueError):
            s4.compute_visually_similar_edges(torch.zeros_like(vectors), self.ids, .85)
