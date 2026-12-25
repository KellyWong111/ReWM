#!/usr/bin/env python3
"""Train official LeWM, the standard controlled pair or the tuned Table 9 pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    'reacher': ('dmc', 'reacher'),
    'tworoom': ('tworoom', 'tworoom'),
    'cube': ('ogb', 'ogbench/cube_single_expert'),
    'puzzle3x3': ('ogb', 'ogbench/puzzle3x3_train'),
    'pusht': ('pusht', 'pusht_expert_train'),
}


def verify_tuned_run(run, profile):
    """Check the realized optimizer, schedule and saved training prefix."""
    info = json.loads((run/'training_manifest.json').read_text())
    groups = info["optimizer_groups"]
    grid = profile["save_steps"]
    budget = max(grid)
    if (info["protocol"] != "table9" or info["world_size"] != profile["devices"]
            or info["per_gpu_batch"] != profile["batch_per_device"]
            or info["steps_per_epoch"] != profile["steps_per_epoch"]
            or info["max_epochs"] != profile["epochs"]
            or info["estimated_stepping_batches"] != profile["epochs"] * profile["steps_per_epoch"]
            or info["intervention"]["warmup_steps"] != profile["warmup"]
            or info["checkpoint_grid"] != grid or int((run/'TRAIN_COMPLETE').read_text()) != budget):
        raise ValueError("Table 9 schedule, batch or budget mismatch")
    if (info["optimizer"] != "AdamW" or not groups or any(
            g["betas"] != profile["betas"] or g["weight_decay"] != profile["weight_decay"]
            or g["initial_lr"] != profile["lr"] for g in groups)):
        raise ValueError("Table 9 AdamW parameters differ from the requested recipe")
    if not all((run/f"checkpoints/step_{step}_object.ckpt").is_file() for step in grid):
        raise ValueError("Missing Table 9 checkpoint")


def verify_pair(reference, output, devices):
    """Check the paired initialization and two input batches on every training rank."""
    def read(run, name):
        return json.loads((run/name).read_text())

    initial = read(reference, 'initial_tensor_hashes.json')
    if not initial or initial != read(output, 'initial_tensor_hashes.json'):
        raise ValueError('Table 9 model initialization differs between arms')
    for rank in range(devices):
        name = f'batch_hashes_rank{rank}.jsonl'
        batches = [[json.loads(line) for line in (run/name).read_text().splitlines()]
                   for run in (reference, output)]
        if (batches[0] != batches[1] or [r['step'] for r in batches[0]] != [0, 1]
                or any(set(r['hashes']) != {'pixels', 'action'} for r in batches[0])):
            raise ValueError(f'Table 9 input mismatch on rank {rank}')
    def lr_trace(run):
        rows = (json.loads(line) for line in (run/'learning_curve.jsonl').read_text().splitlines())
        return [(r["step"], r["lr_used"]) for r in rows]

    trace = lr_trace(reference)
    steps = int((reference/'TRAIN_COMPLETE').read_text())
    if (steps != int((output/'TRAIN_COMPLETE').read_text()) or trace != lr_trace(output)
            or [s for s, _ in trace] != list(range(1, steps + 1))):
        raise ValueError("Table 9 learning-rate trace mismatch")
    record = dict(passed=True, shared_parameters=len(initial), ranks=devices, first_batches=2,
                  matched_lr_updates=steps)
    (output/'PAIR_VALIDATED.json').write_text(json.dumps(record, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=['official', 'controlled', 'table9'], required=True)
    parser.add_argument('--arm', choices=['reference', 'lewm_moda'], default='reference')
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path,
                        help='Trusted, completed Table 9 reference run for the matching LeWM+MoDA seed.')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--lr', default=None, help='Encoder learning rate (default 2e-4 controlled, 5e-5 official).')
    parser.add_argument('--stop-after', type=int, default=None, help='Stop a prefix without shortening the 100-epoch scheduler.')
    parser.add_argument('--save-steps', default=None, help='Comma-separated update checkpoints; the stop point is also saved.')
    parser.add_argument('--dry-run', action='store_true', help='Print command and settings without reading data or starting training.')
    a = parser.parse_args()
    if a.protocol == 'official' and a.arm != 'reference':
        parser.error('The official protocol uses the original LeWM encoder. Use controlled for LeWM+MoDA.')
    profile = None
    if a.protocol == 'table9':
        if a.task not in ('cube', 'pusht'):
            parser.error('Table 9 covers Cube and PushT.')
        tuned = json.loads((ROOT/'configs/table9.json').read_text())
        profile = tuned[a.task]
        if a.seed is None:
            a.seed = profile['seeds'][0]
        if a.seed not in profile['seeds']:
            parser.error(f"Table 9 seeds for {a.task} are {profile['seeds']}.")
        if any(x is not None for x in (a.stop_after, a.lr, a.save_steps)):
            parser.error('Table 9 fixes the budget, LR and save grid in configs/table9.json.')
        a.stop_after = max(profile['save_steps'])
        a.save_steps = ','.join(map(str, profile['save_steps']))
        a.lr = str(profile['lr'])
    paired = profile is not None and a.arm == 'lewm_moda'
    if paired and a.reference_run is None:
        parser.error('Use --reference-run to initialize Table 9 LeWM+MoDA from the paired reference.')
    if not paired and a.reference_run is not None:
        parser.error('--reference-run is specific to the Table 9 LeWM+MoDA arm.')
    if a.save_steps is None:
        a.save_steps = '0,8,16,32,64,128,256,512'
    seed = a.seed if a.seed is not None else (3072 if a.protocol == 'official' else 78101)
    budget = a.stop_after if a.stop_after is not None else (0 if a.protocol == 'official' else 512)
    if budget < 0 or (a.protocol == 'controlled' and budget == 0):
        parser.error('controlled requires a positive prefix budget; official zero means full training.')
    try:
        save_steps = [int(s.strip()) for s in a.save_steps.split(',') if s.strip()]
    except ValueError:
        parser.error('--save-steps must contain comma-separated nonnegative integers')
    if any(s < 0 for s in save_steps):
        parser.error('save steps must be nonnegative')
    controlled = a.protocol != 'official'
    batch, devices = (112, 8) if controlled else (128, 1)
    wd, betas, warmup = '1e-3', '[0.9,0.999]', '16' if controlled else 'official'
    if profile:
        batch, devices = profile['batch_per_device'], profile['devices']
        wd, warmup = str(profile['weight_decay']), str(profile['warmup'])
        betas = json.dumps(profile['betas'], separators=(',', ':'))
    lr = a.lr if a.lr is not None else ('2e-4' if controlled else '5e-5')
    arm = 'combo_qrm' if a.arm == 'lewm_moda' else 'combo_base'
    output, data_root = a.output.resolve(), a.data_root.resolve()
    data, name = TASKS[a.task]
    command = [sys.executable, str(ROOT/'controlled'/('train_dense.py' if controlled else 'official_entry.py')),
               f'data={data}', f'data.dataset.name={name}', f'trainer.devices={devices}',
               f'loader.batch_size={batch}', f'optimizer.lr={lr}', f'optimizer.weight_decay={wd}',
               f'seed={seed}', f'subdir={output}', 'output_model_name=lewm', 'wandb.enabled=false']
    if profile:
        command[1:1] = ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc_per_node={devices}']
    if a.task == 'puzzle3x3':
        command.append('~data.dataset.keys_to_merge')
    if controlled:
        command += ['+trainer.strategy=ddp_clean_timeout', f'+optimizer.betas={betas}']
    save = sorted(set(save_steps + ([budget] if budget else []) + [0]))
    if budget:
        save = [s for s in save if s <= budget]
    env_settings = dict(STABLEWM_HOME=str(data_root), RUN_SEED=str(seed), CELL_ROOT=str(output),
                        TRAIN_BUDGET=str(budget), SAVE_STEPS=json.dumps(save), ARM=arm,
                        TRAIN_LR=lr, TRAIN_WD=wd, WARMUP_STEPS=warmup,
                        TRAIN_EPOCH_TARGET='0', CANONICAL_INIT_CHECKPOINT='', CANONICAL_INIT_SHA256='',
                        FLA_LIGHT_IMPORT='1', MODA_TRITON_ROOT=str(ROOT/'third_party/moda_triton'),
                        PYTHONPATH=os.pathsep.join([str(ROOT/'controlled'),str(ROOT/'src'),str(ROOT/'third_party/moda_triton')]))
    if controlled:
        env_settings.update(TRAIN_PROTOCOL=a.protocol, TRAIN_PER_GPU=str(batch),
                            TRAIN_STEPS_PER_EPOCH=str(profile['steps_per_epoch'] if profile else 0))
    if paired:
        reference = a.reference_run.resolve()
        anchor = reference/'checkpoints/step_0_object.ckpt'
        env_settings['CANONICAL_INIT_CHECKPOINT'] = str(anchor)
        if not a.dry_run:
            if not all((reference/name).is_file() for name in
                       ['launch.json', 'TRAIN_COMPLETE', 'initial_tensor_hashes.json']) or not anchor.is_file():
                parser.error('Incomplete Table 9 reference run or missing step-0 object.')
            ref_plan = json.loads((reference/'launch.json').read_text())
            if (tuple(ref_plan[k] for k in ('protocol', 'task', 'arm', 'seed')) !=
                    ('table9', a.task, 'reference', seed) or
                    int((reference/'TRAIN_COMPLETE').read_text()) != budget):
                parser.error('Reference task, training protocol, arm, seed or budget differs.')
            verify_tuned_run(reference, profile)
            env_settings['CANONICAL_INIT_SHA256'] = hashlib.sha256(anchor.read_bytes()).hexdigest()
    plan = dict(protocol=a.protocol, arm=a.arm, task=a.task, seed=seed,
                global_batch=batch*devices, devices=devices, schedule_epochs=100,
                stop_after=budget or None, save_steps=save, command=command, environment=env_settings)
    if profile:
        plan["recipe"] = profile
        plan["controller"] = tuned["controller"]
    if a.dry_run:
        print(json.dumps(plan, indent=2)); return
    expected = data_root/(name+'.h5')
    if not expected.is_file():
        parser.error(f'Dataset missing: {expected}. See docs/data.md.')
    if output.exists() and any(output.iterdir()):
        parser.error('Output is nonempty; choose a fresh output directory to avoid overwriting a run.')
    output.mkdir(parents=True, exist_ok=True)
    (output/'launch.json').write_text(json.dumps(plan, indent=2)+'\n')
    env = os.environ.copy(); env.update(env_settings)
    subprocess.run(command, env=env, check=True, cwd=ROOT)
    if profile:
        verify_tuned_run(output, profile)
    if paired:
        verify_pair(reference, output, devices)

if __name__ == '__main__':
    main()
