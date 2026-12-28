import argparse
import copy
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

from microworld import MicroWorld

CONDITIONS = {'hop3_on': (3, True, True), 'hop3_off': (3, False, True),
              'hop0_on': (0, True, True), 'hop0_off': (0, False, True),
              'vis0_on': (3, True, False), 'text_only': (3, False, False)}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_questions(path):
    rows = []
    seen = set()
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                    not isinstance(row.get(k), str) or not row[k].strip()
                    for k in ('id', 'question', 'image_path')):
                raise ValueError(f'Row {i}: require string id, question and image_path')
            if row['id'] in seen or row['id'] != row['id'].strip():
                raise ValueError(f"Row {i}: duplicate or padded question ID")
            seen.add(row['id'])
            terms = row.get('entities')
            if (not isinstance(terms, list) or len(terms) > 8
                    or not all(isinstance(t, str) and t.strip() for t in terms)):
                raise ValueError(f'Row {i}: expected up to eight frozen Round-1 entity strings')
            rows.append(row)
    if not rows:
        raise ValueError('No input questions')
    return rows


def prepare(mw, questions, output_dir):
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if mw.max_visual_entities <= 0 or mw.visual_top_k_images <= 0 or mw.definition_only:
        raise ValueError('Start from a full retrieval configuration')
    rows = load_questions(questions)
    support = Path(mw.support_dir)
    files = ('KG/nodes.json', 'KG/graph.json', 'entity_descriptions.json',
             'visual_embeddings/index.json', 'visual_embeddings/image_embs.pt')
    report = dict(n=len(rows), round1_sha256=digest(questions),
                  support_sha256={p: digest(support/p) for p in files if (support/p).is_file()},
                  retrieval_sha256=digest(Path(__file__).with_name('microworld.py')),
                  settings={k: getattr(mw, k) for k in (
                      'max_text_entities', 'max_method_entities', 'max_visual_entities',
                      'freq_skip_ratio', 'freq_compact_ratio', 'max_neighbors', 'max_context_chars',
                      'fuzzy_cutoff', 'visual_top_k_images', 'visual_sim_threshold')})
    report['visual_adjacency_count'] = mw.visual_adjacency_count
    report['warnings'] = []
    if not report['visual_adjacency_count']:
        report['warnings'].append('zero_visual_edges')
    if not mw.descriptions:
        report['warnings'].append('check_node_definitions')
    mw.precompute_visual_nn([r['image_path'] for r in rows])
    mw.unload_visual_embedder()
    arms = {}
    for name, (budget, edges, visual) in CONDITIONS.items():
        arm = copy.copy(mw)
        arm.no_2hop = False
        arm.max_2hop = budget
        arm.no_visually_similar = not edges
        arm.max_visual_entities = mw.max_visual_entities if visual else 0
        arms[name] = arm
    pairs = {
        'hop3_on_vs_off': ('hop3_on', 'hop3_off'),
        'hop0_on_vs_off': ('hop0_on', 'hop0_off'),
        'hop3_on_vs_hop0_on': ('hop3_on', 'hop0_on'),
        'hop3_off_vs_hop0_off': ('hop3_off', 'hop0_off'),
        'hop3_on_vs_text_only': ('hop3_on', 'text_only'),
        'vis0_on_vs_text_only': ('vis0_on', 'text_only'),
    }
    changes = dict.fromkeys(pairs, 0)
    output_dir.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        streams = {k: stack.enter_context((output_dir / (k+'.jsonl')).open('x', encoding='utf-8'))
                   for k in arms}
        for row in rows:
            hashes = {}
            for name, arm in arms.items():
                result = arm.build_prompt(row['question'], row['image_path'], entities=row['entities'])
                hashes[name] = result['retrieval']['prompt_sha256']
                result.pop('knowledge_context')
                record = dict(id=row['id'], condition=name, entities=row['entities'], **result)
                streams[name].write(json.dumps(record, ensure_ascii=False) + '\n')
            for key, (a, b) in pairs.items():
                changes[key] += int(hashes[a] != hashes[b])
    report['prompt_changes'] = changes
    if not changes['hop3_on_vs_off'] and not changes['hop0_on_vs_off']:
        report['warnings'].append('unchanged_edge_prompts')
    report['output_sha256'] = {k: digest(output_dir / (k+'.jsonl')) for k in arms}
    (output_dir/'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare paired retrieval prompts from frozen Round-1 entities.')
    parser.add_argument('--support-dir', required=True)
    parser.add_argument('--round1', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--embedding-model', help='Local path matching the S4 image encoder')
    args = parser.parse_args()
    model = MicroWorld(support_dir=args.support_dir, no_nlp=True,
                       visual_embedding_model=args.embedding_model)
    summary = prepare(model, args.round1, args.output_dir)
    print(json.dumps(summary['prompt_changes'], indent=2))
    for warning in summary['warnings']:
        print('WARNING:', warning, '— inspect data and retrieval traces before scoring.')
