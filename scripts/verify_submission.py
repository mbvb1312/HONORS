"""Check the submission and optionally replay one scene without changing evidence."""
from pathlib import Path
import argparse
import base64
import contextlib
import importlib.util
import io
import json
import math
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / 'revisions/indicon_2026'

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def check_integrity():
    annotations = list((ROOT / 'experiment/ground_truth').glob('*.json'))
    directions = list((ROOT / 'experiment/derived_directions').glob('MVI_*.json'))
    sensitivity = load(REV / 'PARAMETER_SENSITIVITY/summary.json')
    comparison = load(REV / 'comparison_summary.json')
    timing = load(REV / 'fresh_runtime_all47_summary.json')
    assert len(annotations) == len(directions) == 47
    assert len(sensitivity['scenes']) == 47 and len(sensitivity['configurations']) == 9
    assert comparison['complete'] == len(comparison['rows']) == 47 and not comparison['failures']
    assert len(timing) == 94 and len({r['scene'] for r in timing}) == 47
    for metric, summary in comparison['metrics'].items():
        for name, key in (('mrll', 'mrll_mean'), ('stride', 'stride_mean')):
            actual = statistics.mean(r[name][metric] for r in comparison['rows'])
            assert math.isclose(actual, summary[key], abs_tol=1e-12), metric
    for path in ROOT.rglob('*.py'):
        if any(part in ('.git', '.venv', '__pycache__') for part in path.parts):
            continue
        compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
    return {'annotations': 47, 'directed_sidecars': 47, 'sensitivity_settings': 9,
            'mrll_scenes': 47, 'timing_runs': 94,
            'mrll_aggregates_recalculated': True, 'python_syntax': 'passed'}

def replay_scene(scene, scratch):
    spec = importlib.util.spec_from_file_location('submission_sensitivity', REV / 'run_parameter_sensitivity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = scratch / 'replayed_sensitivity'
    module.OUT.mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        result = module.run_scene(scene)
    assert result['baseline_reproduced'] and len(result['configurations']) == 9
    return {'scene': scene, 'baseline_reproduced': True, 'settings_executed': 9}

def app_smoke(scratch):
    import cv2
    import numpy as np
    application = ROOT / 'application'
    # Remove research module aliases before checking the application's vendored code.
    for name in ('STRIDE', 'STRIDE_R'):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(application))
    from app import app, transcode_for_browser
    from run_pipeline import run
    client = app.test_client()
    assert client.get('/').status_code == 200
    missing = client.post('/api/jobs', data={}, content_type='multipart/form-data')
    assert missing.status_code == 400
    annotation = load(ROOT / 'experiment/ground_truth/MVI_40213.json')
    image = cv2.imdecode(np.frombuffer(base64.b64decode(annotation['imageData']), np.uint8), 1)
    assert image is not None
    sequence = scratch / 'sequence'
    sequence.mkdir()
    for i in range(24):
        assert cv2.imwrite(str(sequence / f'img{i+1:05}.jpg'), image)
    raw, encoded = scratch / 'working.mp4', scratch / 'browser_h264.mp4'
    published = []
    summary = run(str(sequence), application / 'data/MVI_40213_stride_results.json', raw,
                  {'sequence_fps': 25, 'pixels_per_meter': 15}, max_frames=24,
                  frame_callback=lambda frame, index, total: published.append(index))
    assert summary['frames'] == 24 and len(published) == 24
    transcode_for_browser(raw, encoded)
    cap = cv2.VideoCapture(str(encoded))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 24
    ok, frame = cap.read()
    assert ok and frame.size
    cap.release()
    return {'home_http': 200, 'missing_input_http': 400, 'image_sequence_frames': 24,
            'frame_callbacks': len(published), 'h264_output_decodes': True,
            'scope': 'Repeated annotated frame functional test, not accuracy or throughput validation'}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay-scene')
    parser.add_argument('--app-smoke', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = {'integrity': check_integrity()}
    with tempfile.TemporaryDirectory(prefix='stride_btp_check_') as folder:
        scratch = Path(folder)
        if args.replay_scene:
            report['independent_replay'] = replay_scene(args.replay_scene, scratch)
        if args.app_smoke:
            report['application'] = app_smoke(scratch)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
