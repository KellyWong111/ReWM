"""Check paper presets and new-fit defaults without a GPU or datasets."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_validation
import evaluate
import train_comparison


def preview(script, *options, reject=False):
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "output"
        command = [sys.executable, "-B", str(ROOT / "scripts" / script), "--dry-run",
                   "--data-root", tmp, "--output", str(run), *options]
        result = subprocess.run(command, text=True, capture_output=True)
        if (result.returncode != 0) != reject or run.exists():
            raise AssertionError(result.stderr or result.stdout)
        return result.stdout


class ReproductionTests(unittest.TestCase):
    def test_tuned_training_both_arms(self):
        for task, seed0, devices, batch, wd, grid in [
            ("cube", 60105, 7, 128, 0.003, [0, 64, 128, 256, 512]),
            ("pusht", 76104, 8, 112, 0.001, [0, 995, 1990, 3980, 5970]),
        ]:
            for seed in range(seed0, seed0 + 3):
                for arm in ("reference", "lewm_moda"):
                    args = ["--reference-run", "ref"] if arm == "lewm_moda" else []
                    plan = json.loads(preview("train_comparison.py", "--protocol", "table9", "--task", task,
                                              "--arm", arm, "--seed", str(seed), *args))
                    self.assertEqual((plan["seed"], plan["devices"], plan["global_batch"]), (seed, devices, 896))
                    self.assertEqual((plan["stop_after"], plan["save_steps"]), (max(grid), grid))
                    self.assertEqual(plan["schedule_epochs"], 100)
                    for opt in (f"loader.batch_size={batch}", "optimizer.lr=0.00035",
                                f"optimizer.weight_decay={wd}", "+optimizer.betas=[0.9,0.98]"):
                        self.assertIn(opt, plan["command"])
                    self.assertEqual(plan["environment"]["WARMUP_STEPS"], "8")
                    self.assertEqual(bool(plan["environment"]["CANONICAL_INIT_CHECKPOINT"]), bool(args))

    def test_fixed_recipe_rejects_conflicts(self):
        for opt in (["--seed", "1"], ["--lr", "0.0001"], ["--stop-after", "512"], ["--save-steps", "4"],
                    ["--arm", "lewm_moda"], ["--reference-run", "wrong"]):
            preview("train_comparison.py", "--protocol", "table9", "--task", "pusht", *opt, reject=True)
        for task, family in (("reacher", "controlled"), ("cube", "full"), ("pusht", "official")):
            preview("evaluate.py", "--task", task, "--model-family", family, "--checkpoint", "a.ckpt",
                    "--protocol", "table9", reject=True)

    def test_existing_training_protocols(self):
        for protocol, devices, seed, stop in (("controlled", 8, 78101, 512), ("official", 1, 3072, None)):
            run = json.loads(preview("train_comparison.py", "--protocol", protocol, "--task", "reacher"))
            self.assertEqual((run["devices"], run["seed"], run["stop_after"]), (devices, seed, stop))
            if protocol == "controlled":
                self.assertIn("+optimizer.betas=[0.9,0.999]", run["command"])
                self.assertEqual(run["environment"]["WARMUP_STEPS"], "16")

    def test_controller_plans(self):
        for task in ("cube", "pusht"):
            plan = preview("evaluate.py", "--task", task, "--protocol", "table9", "--checkpoint", "a.ckpt")
            self.assertIn("--validation-reduction legacy", plan)
            self.assertIn("--max-goal-horizon 50", plan)
            self.assertIn("eval_gcidm_planner.py --dataset " + task, plan)
            self.assertEqual(plan.count("[rollout_"), 1)
            self.assertIn("--num-eval 100 --goal-offset 25 --eval-budget 50 --seed 42", plan)
        sensitivity = preview("evaluate.py", "--task", "pusht", "--protocol", "table9",
                              "--checkpoint", "a.ckpt", "--validation-reduction", "sample")
        self.assertEqual(sensitivity.count("[rollout_"), 1)
        self.assertIn("--validation-reduction sample", sensitivity)
        for task in evaluate.TASKS:
            plan = preview("evaluate.py", "--task", task, "--checkpoint", "a.ckpt")
            self.assertIn("--validation-reduction sample", plan)
            self.assertEqual(plan.count("[rollout_"), 3 if task == "pusht" else 1)
            if task == "pusht":
                self.assertIn("--max-goal-horizon 25", plan)
                self.assertIn("eval_gcidm_ensemble.py", plan)
        replay = preview("evaluate.py", "--task", "pusht", "--checkpoint", "a.ckpt",
                         "--validation-reduction", "legacy")
        self.assertIn("--validation-reduction legacy", replay)
        self.assertEqual(replay.count("[rollout_"), 3)

    def test_score_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            for record in ({"success_rate": 85}, {"metrics": {"success_rate": 85}}):
                (Path(tmp) / "bank42.json").write_text(json.dumps(record))
                self.assertEqual(evaluate.bank_success_percent(Path(tmp), "pusht", 42), 85)

    def test_check_pair_detects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, other = Path(tmp) / "reference", Path(tmp) / "other"
            for run in (ref, other):
                run.mkdir()
                (run / "initial_tensor_hashes.json").write_text('{"p":"same"}')
                (run / "TRAIN_COMPLETE").write_text("2")
                (run / "learning_curve.jsonl").write_text('\n'.join(
                    json.dumps(dict(step=s, lr_used=[s*1e-5])) for s in (1, 2)))
                for rank in range(7):
                    rows = [dict(step=s, rank=rank, hashes={"action": "a", "pixels": "p"}) for s in (0, 1)]
                    (run / f"batch_hashes_rank{rank}.jsonl").write_text("\n".join(map(json.dumps, rows)))
            train_comparison.verify_pair(ref, other, 7)
            (other / "learning_curve.jsonl").write_text("")
            with self.assertRaises(ValueError):
                train_comparison.verify_pair(ref, other, 7)
            (other / "learning_curve.jsonl").write_bytes((ref / "learning_curve.jsonl").read_bytes())
            (other / "batch_hashes_rank6.jsonl").write_text("")
            with self.assertRaises(ValueError):
                train_comparison.verify_pair(ref, other, 7)

    def test_realized_recipe(self):
        profile = json.loads((ROOT / "configs/table9.json").read_text())["cube"]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "checkpoints").mkdir()
            for step in profile["save_steps"]:
                (run / f"checkpoints/step_{step}_object.ckpt").touch()
            (run / "TRAIN_COMPLETE").write_text("512")
            group = dict(initial_lr=0.00035, weight_decay=0.003, betas=[0.9, 0.98])
            meta = dict(protocol="table9", world_size=7, per_gpu_batch=128, steps_per_epoch=1828,
                        estimated_stepping_batches=182800, max_epochs=100, optimizer="AdamW",
                        optimizer_groups=[group], intervention={"warmup_steps": 8},
                        checkpoint_grid=profile["save_steps"])
            manifest = run / "training_manifest.json"
            manifest.write_text(json.dumps(meta))
            train_comparison.verify_tuned_run(run, profile)
            for change in (dict(intervention={"warmup_steps": 16}), dict(steps_per_epoch=1990),
                           dict(optimizer_groups=[dict(group, betas=[0.9, 0.999])])):
                manifest.write_text(json.dumps({**meta, **change}))
                with self.assertRaises(ValueError):
                    train_comparison.verify_tuned_run(run, profile)

    def test_stage_protocol_isolation(self):
        # Stub only the external GPU processes to exercise the launcher's real artifact checks.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "output"
            (root / "a.ckpt").touch()
            (root / "pusht_expert_train.h5").touch()
            cli = ["evaluate.py", "--task", "pusht", "--protocol", "table9",
                   "--checkpoint", str(root / "a.ckpt"), "--output", str(work), "--data-root", tmp]

            def stage(command, **kwargs):
                if "extract" in command:
                    (work / "z.npz").touch()
                elif "train" in command:
                    (work / "idm.pt").touch()
                    history = dict(train_loss=[1.] * 300, val_loss=[1.] * 300, val_loss_legacy=[1.] * 300,
                                   best_epoch=1, validation_reduction="legacy")
                    (work / "idm_history.json").write_text(json.dumps(history))
                else:
                    (work / "bank42.json").write_text(json.dumps({"success_rate": 53.0}))
                return subprocess.CompletedProcess(command, 0)

            with patch.object(evaluate.subprocess, "run", side_effect=stage), contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys, "argv", cli):
                    evaluate.main()
                summary = json.loads((work / "summary.json").read_text())
                self.assertEqual((summary["rollout_banks"], summary["success_percent"]), ([42], 53.0))
                self.assertEqual(summary["validation_reduction"], "legacy")
                with patch.object(sys, "argv", [*cli, "--validation-reduction", "sample"]):
                    with self.assertRaisesRegex(SystemExit, "different checkpoint/protocol"):
                        evaluate.main()

    def test_historical_selection(self):
        old = dict(val_loss=[0.5, 0.2, 0.2], val_mse_per_dim=[[0.1, 0.1], [0.2, 0.2], [0.2, 0.2]])
        result = compare_validation.compare(old)
        self.assertEqual(result["best_epoch"], {"sample": 1, "legacy": 2})
        self.assertTrue(result["changed"])
        with self.assertRaises(ValueError):
            compare_validation.compare(dict(old, val_loss=[0.5]))


if __name__ == "__main__":
    unittest.main()
