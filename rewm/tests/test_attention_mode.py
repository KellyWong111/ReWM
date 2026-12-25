"""CPU checks for the released attention presets. No training data required."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("src", "controlled")]
# Import the torch implementations in the test process. CUDA kernels are
# outside this test's scope.
previous_fla = sys.modules.get("fla")
sys.modules["fla"] = None
try:
    import moda_module as mm
finally:
    if previous_fla is None:
        del sys.modules["fla"]
    else:
        sys.modules["fla"] = previous_fla
from full_ablation import make_variant, make_component_control


def encoder(**kwargs):
    return mm.MoDAVisualEncoder(img_size=8, patch_size=4, hidden_size=16,
                                depth=2, heads=2, dim_head=8, **kwargs)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        kernels = patch.object(mm, "MODA_TRITON_AVAILABLE", True)
        kernels.start()
        self.addCleanup(kernels.stop)

    def test_conflicting_keywords(self):
        for create in (encoder, lambda **kw: mm.MoDATransformer(16,16,16,2,2,8,**kw),
                       lambda **kw: mm.MoDABlock(16,2,8,**kw),
                       lambda **kw: mm.MoDAAttention(16,2,8,**kw)):
            for enabled in (True, False):
                with self.assertRaises(ValueError):
                    create(use_moda=enabled, qk_norm=not enabled)
        with self.assertRaises(TypeError):
            encoder(use_moda="false")

    def test_read_only(self):
        for enabled in (True, False):
            tr = encoder(use_moda=enabled).transformer
            self.assertIs(tr.use_moda, enabled)
            self.assertTrue(all(b.attn.qk_norm is enabled for b in tr.layers))
            with self.assertRaises(AttributeError):
                tr.use_moda = not enabled
            with self.assertRaises(AttributeError):
                tr.layers[0].attn.qk_norm = not enabled

    def test_full_and_vanilla_forward(self):
        anchor = encoder()
        for arm, enabled in (("full", True), ("full_no_moda_qknorm", False)):
            model = make_variant(anchor, arm, seed=1)
            self.assertEqual(list(model.state_dict()), list(anchor.state_dict()))
            events = []
            attn = model.transformer.layers[1].attn
            def record(name):
                return lambda *args: events.append(name)
            for name in ("q_norm", "k_norm", "rotary"):
                getattr(attn, name).register_forward_hook(record(name))
            def observe(q, k, v, cached_k, cached_v, **kwargs):
                events.append("history" if cached_k is not None else "current")
                return v
            with patch.object(mm, "parallel_moda", observe):
                model(torch.zeros(1,3,8,8))
            expected = ["current", "q_norm", "k_norm", "rotary", "history"]
            self.assertEqual(events, expected if enabled else ["current", "rotary", "current"])
        self.assertTrue(anchor.transformer.use_moda)

    def test_runtime_validation(self):
        tr = encoder().transformer
        tr.layers[1].attn._attention_mode = mm.AttentionMode.VANILLA
        with self.assertRaisesRegex(ValueError, "differs across layers"):
            tr(torch.zeros(1,5,16))
        x = torch.zeros(1,5,16)
        with self.assertRaisesRegex(ValueError, "historical"):
            encoder(use_moda=False).transformer.layers[0].attn(x, x, x)
        with self.assertRaisesRegex(ValueError, "No layer"):
            encoder(depth_start_layer=2).transformer.check_attention_mode()

    def test_diagnostic_labels_survive_serialization(self):
        anchor = encoder()
        for history in (False, True):
            variant = make_component_control(anchor, history=history, qk_norm=not history)
            data = io.BytesIO()
            torch.save(variant, data)
            data.seek(0)
            loaded = torch.load(data, map_location="cpu", weights_only=False)
            self.assertEqual(loaded.transformer.attention_mode.value, (history, not history))
            with self.assertRaisesRegex(ValueError, "DIAGNOSTIC"):
                make_variant(loaded, "full")

    def test_training_record(self):
        from release_hooks import build_arm
        with tempfile.TemporaryDirectory() as folder:
            for arm, enabled in (("full", True), ("full_no_moda_qknorm", False)):
                model = torch.nn.Module()
                model.encoder = encoder()
                build_arm(model, arm, 0, Path(folder))
                record = json.loads((Path(folder) / "INITIALIZATION.json").read_text())
                self.assertEqual((record["cross_depth"], record["qk_norm"]), (enabled, enabled))
                self.assertEqual(record["attention_mode"], "MODA" if enabled else "VANILLA")

    def test_anchor_keeps_its_identity(self):
        from release_hooks import build_arm
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "anchor.pt"
            model = torch.nn.Module()
            model.encoder = encoder()
            control = torch.nn.Module()
            control.encoder = make_component_control(model.encoder, history=False, qk_norm=True)
            torch.save(control, path)
            with self.assertRaisesRegex(ValueError, "DIAGNOSTIC"):
                build_arm(model, "full", 0, Path(folder), anchor=path)
            self.assertFalse((Path(folder) / "INITIALIZATION.json").exists())

    def test_five_task_recipes(self):
        from omegaconf import OmegaConf
        for task in ("pusht", "cube", "puzzle3x3", "tworoom", "reacher"):
            cfg = OmegaConf.load(ROOT / "configs" / "full" / (task + ".yaml"))
            resolved = OmegaConf.to_container(cfg.model.encoder, resolve=True)
            self.assertEqual(resolved.pop("_target_"), "moda_module.MoDAVisualEncoder")
            model = mm.MoDAVisualEncoder(**resolved)
            model.transformer.check_attention_mode(mm.AttentionMode.MODA)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 5427841)
            variant = make_variant(model, "full_no_moda_qknorm", seed=0)
            variant.transformer.check_attention_mode(mm.AttentionMode.VANILLA)
            self.assertTrue(all(isinstance(b.attn.rotary, mm.RotaryEmbedding)
                                for b in variant.transformer.layers))

    def test_controlled_presets(self):
        import clean_vit_moda as cv
        import component_controls as cc
        with patch.object(cv, "_load_moda_kernel", return_value=object()), \
             patch.object(cc, "_load_moda_kernel", return_value=object()):
            for arm, enabled in (("combo_base", False), ("combo_qrm", True)):
                model = cc.make_encoder(arm, img_size=28, patch_size=14)
                model.check_arm(arm)
                self.assertEqual((model.use_moda,model.qk_rope), (enabled,enabled))
                with self.assertRaises(AttributeError):
                    model.qk_rope = not enabled
                with self.assertRaises(AttributeError):
                    model.use_moda = not enabled
                with self.assertRaises(ValueError):
                    cc.ComboEncoder(arm, qk_norm=not enabled)


if __name__ == "__main__":
    unittest.main()
