"""Generate a report for one study with a complete flowchart_v1 checkpoint.

Uses the fine-tuned network state and its matching report bank. No training,
reference report input, or clinical evaluator is needed. Asset paths may move
between hosts; the saved architecture and bank fingerprints are checked.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def prepare(case_path, image_dir, run_dir, assets, allow_unknown=False):
    case = json.loads(Path(case_path).read_text(encoding='utf-8-sig'))
    images = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not images:
        raise ValueError('No JPG/PNG images in the study directory')
    expected = set(case['view_positions'])
    missing = expected - {p.name for p in images}
    if missing:
        raise ValueError(f'Manifest images are missing: {sorted(missing)}')
    unknown = [p.name for p in images if p.name not in expected]
    if unknown and not allow_unknown:
        raise ValueError(f'No view label for {unknown}; supply labels or explicitly use --allow-unknown-views')
    anchor = case['anchor_image']
    if anchor not in expected:
        raise ValueError('The anchor must have an explicit view label')
    images.sort(key=lambda p: (p.name != anchor, p.name))
    ckpt = Path(run_dir) / 'finetune/best_model.ckpt'
    bank = Path(run_dir) / 'train_report_bank'
    files = [ckpt, *[bank / name for name in ('metadata.json', 'reports.faiss', 'sentences.npy')]]
    problems = [f'{p}: missing or empty' for p in files if not p.is_file() or p.stat().st_size == 0]
    asset_paths = {
        'rad_dino_path': Path(assets) / 'checkpoints/microsoft/rad-dino',
        'cxr_bert_path': Path(assets) / 'checkpoints/microsoft/BiomedVLP-CXR-BERT-specialized',
        'distilgpt2_path': Path(assets) / 'checkpoints/distilbert/distilgpt2',
        'view_position_embed': Path(assets) / 'radiology report/view_position.json',
    }
    for key, path in asset_paths.items():
        if not path.exists():
            problems.append(f'{key}: {path} is missing')
    # The sweep manifest was saved on the training host and identifies the same run.
    manifest_path = Path(run_dir) / 'inference_sensitivity/k_val/manifest.json'
    hashes = {}
    if manifest_path.is_file():
        hashes = json.loads(manifest_path.read_text(encoding='utf-8-sig'))['fingerprints']
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        relative = path.relative_to(run_dir).as_posix()
        expected_hash = [v for k, v in hashes.items() if k.replace('\\', '/').endswith('/' + relative)]
        if expected_hash and digest(path) != expected_hash[0]:
            problems.append(f'{path}: differs from the run manifest')
    return dict(case=case, images=images, views=[case['view_positions'].get(p.name, 'UNK') for p in images],
                unknown_views=unknown, checkpoint=ckpt, bank=bank, assets=asset_paths, problems=problems)


def predict(prepared, device_name='auto'):
    import numpy as np
    import torch
    from transformers import AutoImageProcessor
    from cxrg.models.cxrg_model import AlignmentModel, ReportGenerator
    from cxrg.retrieval.report_bank import ReportBank
    from cxrg.runtime.tokenizer_factory import build_tokenizer
    from cxrg.data.image_loading import load_processed_image
    from cxrg.data.model_batch import visual_batch

    payload = torch.load(prepared['checkpoint'], map_location='cpu')
    signature = payload.get('cxrg', {})
    if signature.get('stage') != 'finetune' or signature.get('model_revision') != 'flowchart_v1':
        raise ValueError('A complete flowchart_v1 fine-tuning checkpoint is required; legacy weights cannot be substituted')
    if signature.get('ablation_variant', 'full') != 'full':
        raise ValueError('Use the full-model checkpoint')
    args = dict(payload.get('cxrg_training_config', {}))
    if not args:
        raise ValueError('Checkpoint has no saved training configuration')
    if args.get('is_indication', False) or args.get('ablation_variant', 'full') != 'full':
        raise ValueError('Unsupported training configuration for this full-model predictor')
    if signature.get('report_style') != args.get('report_style') or signature.get('is_prior_report') != args.get('is_prior_report'):
        raise ValueError('Checkpoint signature and saved training configuration disagree')
    if digest(prepared['bank'] / 'metadata.json') != signature['bank_sha256']:
        raise ValueError('Report bank does not match the fine-tuned checkpoint')
    training_dataset = args.get('data_name', args.get('name', 'unknown'))
    training_data_source = args.get('ann_path', '')
    args.update({k: str(v.resolve()) for k, v in prepared['assets'].items()})
    # Warm-start weights are unnecessary: every network tensor is loaded strictly below.
    args['cvt2distilgpt2_path'] = None
    views = {key.upper(): int(value) for key, value in json.loads(Path(args['view_position_embed']).read_text(encoding='utf-8-sig')).items()}
    views.setdefault('UNK', max(views.values(), default=-1) + 1)
    if any(v.upper() not in views for v in prepared['views']):
        raise ValueError('An image view is absent from the training view vocabulary')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_name == 'auto' else device_name)
    torch.manual_seed(int(args.get('seed', 9233)))
    bank = ReportBank(prepared['bank'], signature['stage1_sha256'])
    try:
        tokenizer = build_tokenizer(args)
        aligned = AlignmentModel(args, max(views.values()) + 1)
        model = ReportGenerator(aligned, args, max(views.values()) + 1, bank, tokenizer)
        state = {k[len('network.'):]: v for k, v in payload['state_dict'].items() if k.startswith('network.')}
        model.load_state_dict(state, strict=True)
        del state, payload
        model.to(device).eval()
        processor = AutoImageProcessor.from_pretrained(args['rad_dino_path'])
        images = torch.cat([load_processed_image(str(p.parent), p.name, processor) for p in prepared['images']], dim=0).to(device)
        case = prepared['case']
        key = case['patient_id'] + '_' + case['study_id']
        batch = visual_batch(images, np.array([key] * len(images)), np.array(prepared['views']), 1, views)
        # This command uses current images only. Reference Findings never enters the model.
        with torch.inference_mode():
            reports = model(batch, [''], [''])
        return dict(study_id=case['study_id'], patient_id=case['patient_id'],
                    source_split=case.get('source_split', 'unknown'), training_dataset=training_dataset,
                    training_data_source=training_data_source, images=[str(p.resolve()) for p in prepared['images']],
                    views=prepared['views'], anchor_image=case['anchor_image'],
                    inference_k=args['rag_topk'], reject_threshold=args['reject_threshold'],
                    checkpoint=str(prepared['checkpoint'].resolve()), report_bank=str(prepared['bank'].resolve()),
                    prior_images_used=False, prior_report_used=False, generated_report=reports[0],
                    reference_findings=case.get('reference_findings', ''),
                    reference_note='Reference is for comparison only and was not passed to the model.')
    finally:
        bank.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, type=Path)
    parser.add_argument('--image-dir', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--asset-root', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow-unknown-views', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    options = parser.parse_args()
    try:
        data = prepare(options.case, options.image_dir, options.run_dir, options.asset_root, options.allow_unknown_views)
        print(json.dumps(dict(images=[str(p) for p in data['images']], views=data['views'],
                              checkpoint=str(data['checkpoint']), problems=data['problems']), ensure_ascii=False, indent=2))
        if data['problems']:
            raise ValueError('Preflight failed; obtain the complete files listed above before inference')
        if options.check_only:
            print('File preflight passed. Full model loading and generation have not been tested.')
            return
        if options.output is None:
            raise ValueError('--output is required for inference')
        if options.output.exists():
            raise FileExistsError(f'Output already exists; choose a new filename: {options.output}')
        result = predict(data, options.device)
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print('Generated report:', result['generated_report'])
        print('Saved:', options.output.resolve())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, str(error) + '\n')


if __name__ == '__main__':
    main()
