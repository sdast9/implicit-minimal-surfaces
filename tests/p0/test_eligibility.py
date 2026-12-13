"""Headless P0 checks. Use a fresh directory so failure cannot reuse old outputs."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT/'tests/blender_validation/fixtures'
sys.path.insert(0, str(ROOT/'houdini_hda/src'))
import ims_stats_core as stats
import hashlib


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def require(value, message):
    if not value:
        raise AssertionError(message)


def rejected(reader, value):
    try:
        reader(value)
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError(f'{reader.__name__} accepted {value}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--solver', type=Path, default=ROOT/'build/bin/implicit-minimal-matcher')
    args = parser.parse_args()
    out, solver = args.out.resolve(), args.solver.resolve()
    out.mkdir(parents=True)
    calls = {}
    initial = digest(solver)

    def run(tag, expected, *argv):
        directory = out/tag
        cmd = list(map(str, (solver, '--headless', '--threads', 3, '--output', directory, *argv)))
        log = out/(tag+'.log')
        with log.open('w') as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=out).returncode
        calls[tag] = dict(command=cmd, expected=expected, exit=rc, log=digest(log))
        save(out/'calls.json', dict(binary=initial, calls=calls))
        require(rc == expected, f'{tag} returned {rc}, expected {expected}. See {log}')
        if rc:
            require(not (directory/'ssm_modes.bin').exists() and
                    not list(directory.glob('*_projection.json')) and
                    not list(directory.glob('*_projected.vtk')), f'published {tag}')
        return directory

    # A complete but folded registration. A third subject forces the worker path.
    inputs = out/'folded'
    inputs.mkdir()
    for tag in 'ABC':
        shutil.copyfile(FIX/'lobe'/('B.vtk' if tag == 'B' else 'A.vtk'), inputs/(tag+'.vtk'))
    base = ('--atlas', inputs, '--template', '0', '--init-mode', 'closest', '--atlas-iters', 1)
    for workers in (1, 2):
        run(f'blocked-{workers}', 3, *base, '--atlas-workers', workers)
        require('iteration 1' in (out/f'blocked-{workers}.log').read_text(), 'wrong failure')
    diag = run('diagnostic', 0, *base, '--allow-incomplete')
    rejected(stats.load_atlas_bundle_from_disk, diag)
    report = json.loads((diag/'atlas_report.json').read_text())
    require(report['diagnosticOnly'] and any(q['qa']['status'] == 'FAIL' for q in report['subjects']),
            'diagnostic evidence lost')
    diagnostic_projection = ('--project-subject', inputs/'A.vtk', '--atlas-model', diag)
    run('blocked-diagnostic', 1, *diagnostic_projection)
    d = run('projection-diagnostic', 0, *diagnostic_projection, '--allow-incomplete')
    pdata = json.loads((d/'A_projection.json').read_text())
    require(pdata['diagnosticOnly'], 'projection lost diagnostic status')
    rejected(stats.checked_projection_scores, pdata)

    # The model is eligible here. Only the new registration should fail.
    pair = out/'pair'
    pair.mkdir()
    for tag in 'AC':
        shutil.copyfile(inputs/(tag+'.vtk'), pair/(tag+'.vtk'))
    pair_args = ('--atlas', pair, '--template', '0', '--init-mode', 'closest', '--atlas-iters', 1)
    run('capped-pair', 3, *pair_args, '--max-iters', 1)
    require('iteration_limit' in (out/'capped-pair.log').read_text(), 'wrong cap failure')
    # At the original 300-step budget the second alignment was still iterating.
    # Let this positive control converge before testing a separate failed projection.
    model = run('unmarked-model', 0, *pair_args, '--max-iters', 2000)
    projection = ('--project-subject', inputs/'B.vtk', '--atlas-model', model, '--init-mode', 'closest')
    run('blocked-new-registration', 3, *projection)
    failed = run('retained-new-registration', 0, *projection, '--allow-incomplete')
    record = json.loads((failed/'B_projection.json').read_text())
    require(record['diagnosticOnly'] and record['qa']['status'] == 'FAIL', 'failed projection promoted')
    rejected(stats.checked_projection_scores, record)

    good = run('accepted', 0, '--atlas', FIX/'train', '--template', '0', '--atlas-iters', 2,
               '--atlas-workers', 2)
    loaded = stats.load_atlas_bundle_from_disk(good)
    require(loaded['X_all'].shape == (3, 384, 3), 'cohort dimensions')
    report_file = good/'atlas_report.json'
    report = json.loads(report_file.read_text())
    history = report['initializationHistory']
    require(len(history) == 6 and all(r['reverseSlices'] and r['reverseFaces'] for r in history),
            'missing reverse checks')
    subject = FIX/'heldout/subject3.vtk'
    def project(tag, folder, expected):
        return run(tag, expected, '--project-subject', subject, '--atlas-model', folder,
                   '--landmarks-b', subject.with_suffix('.pinned'))
    proj = project('projection', good, 0)
    pdata = json.loads((proj/'subject3_projection.json').read_text())
    scores = stats.checked_projection_scores(pdata)
    require(scores == pdata['pcScoresMM'] and scores != pdata['pcScoresSD'], 'wrong units')
    rejected(stats.checked_projection_scores, dict(pdata, qa={'status':'FAIL', 'failures':['test']}))
    rejected(stats.checked_projection_scores, dict(pdata, diagnosticOnly=True))

    for defect in ('earlier-failure', 'missing-iteration', 'reordered', 'missing-report', 'legacy', 'broken-json',
                   'bad-counts', 'no-reverse', 'failed-stage', 'missing-stages', 'old-schema', 'inexact', 'bad-template'):
        bad = out/defect
        shutil.copytree(good, bad, ignore=shutil.ignore_patterns('atlas_report.json'))
        target = bad/'atlas_report.json'
        obj = json.loads(report_file.read_text())
        if defect == 'earlier-failure':
            obj['initializationHistory'][1]['qa'] = {'status':'FAIL', 'failures':['planted']}
        elif defect == 'bad-counts':
            obj['subjects'][1]['missing'] = 1
        elif defect == 'no-reverse':
            del obj['initializationHistory'][1]['reverseUnique']
        elif defect == 'failed-stage':
            obj['initializationHistory'][1]['optimizerStages'][0].update(ret=-1008, reason='iteration_limit')
        elif defect == 'missing-stages':
            obj['initializationHistory'][1]['optimizerStages'] = []
        elif defect == 'inexact':
            obj['initializationHistory'][1]['phiExact'] = False
        elif defect == 'bad-template':
            obj['initialTemplateIndex'] = len(obj['subjects'])
        elif defect == 'old-schema':
            obj['registrationGate'] = 1
        elif defect == 'missing-iteration':
            obj['initializationHistory'].pop()
        elif defect == 'legacy':
            del obj['registrationGate']
        elif defect == 'reordered':
            obj['subjects'].reverse()
        if defect == 'broken-json':
            target.write_text('{')
        elif defect != 'missing-report':
            save(target, obj)
        rejected(stats.load_atlas_bundle_from_disk, bad)
        project('block-'+defect, bad, 1)
    require(initial == digest(solver), 'binary changed during tests')
    print('PASS: serial, worker, diagnostic, projection, reload and per-iteration QA controls')


if __name__ == '__main__':
    main()
