"""CPU tests with synthetic data. No patient files or network access required."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from asbf.model import ClassEvidence, EvidentialConflictSynergyFusion
from asbf.trainer import (
    TrainConfigHAGF, _effective_width, _fit_stop_split, _prepare_modality_views,
    _select_completion, load_checkpoint_bundle_hagf, predict_bundle_hagf, run_hagf_experiment,
)
from asbf.data import LoadedCohort


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_width_and_stop(self):
        x = torch.randn(100, 1).repeat(1, 200)
        self.assertLess(_effective_width(x, 1), 1.1)
        self.assertGreater(_effective_width(torch.randn_like(x), 1), 50)
        y = np.array([0] * 16 + [1] * 3 + [2])
        train, stop = _fit_stop_split(np.arange(len(y)), y, .15, 22)
        self.assertFalse(set(train) & set(stop))
        self.assertEqual(set(y[train]), {0, 1, 2})
        self.assertEqual(len(train) + len(stop), len(y))

    def test_class_map(self):
        layer = ClassEvidence(3, 4, "matrix")
        x = torch.randn(12, 3, 4)
        self.assertEqual(layer(x).abs().sum().item(), 0)
        (layer(x) * torch.randn_like(x)).sum().backward()
        for p in layer.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        with torch.no_grad():
            layer.cross.normal_()
            single = torch.zeros_like(x)
            single[:, :, 2] = 1
            self.assertLess(layer(single)[:, :, 2].abs().max().item(), 1e-6)
            layer.diagonal.normal_()
            self.assertLess(layer(x).sum(-1).abs().max().item(), 3e-6)
            self.assertEqual(layer(x * 0).abs().sum().item(), 0)
        self.assertIsNone(ClassEvidence(3, 2, "matrix").cross)

    def test_hidden_values_and_temperatures(self):
        head = EvidentialConflictSynergyFusion(3, 4, 16, class_evidence="matrix", calibrate_missing=True).eval()
        e, s = torch.randn(3, 3, 16), torch.randn(3, 3, 2, 4)
        av = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0]], dtype=torch.bool)
        head.missing_scale.copy_(torch.tensor([[1., 2., 3.], [1., .5, .25]]))
        with torch.no_grad():
            for mode in (True, False):
                head.ablation = replace(head.ablation, use_evidential_imp=mode)
                raw = head(e, s, av, apply_missing_calibration=False)["logits"]
                z = head(e, s, av)["logits"]
                torch.testing.assert_close(z, raw * head.missing_scale[int(mode), :, None])
                ee, ss = e.clone(), s.clone()
                ee[~av] = float("nan")
                ss[~av] = float("nan")
                torch.testing.assert_close(z, head(ee, ss, av)["logits"], atol=0, rtol=0)
            with self.assertRaises(ValueError):
                head(e, s, av & False)

    def test_completion_selection(self):
        y = np.arange(20) % 2
        good = np.eye(2)[y] * 3
        for a, b, expected in [(good, -good, 0), (-good, good, 1), (good, good, 0)]:
            rows = [(m, k, z, y) for k in (1, 2) for m, z in enumerate([a, b])]
            self.assertEqual(_select_completion(rows, np.ones((2, 3)), 1), expected)
        self.assertEqual(_select_completion([], np.ones((2, 3)), 1), 0)

    def test_multiclass_round_trip(self):
        rng = np.random.default_rng(28)
        n = 90
        y = np.arange(n) % 3
        features = {m: rng.normal(size=(n, d)).astype("float32")
                    for m, d in zip(["mRNA", "Methy", "miRNA"], [96, 24, 16])}
        avail = {m: np.ones(n, bool) for m in features}
        avail["Methy"][::7] = False
        for x in features.values():
            x[:, :3] += 2 * np.eye(3)[y]
        d = LoadedCohort("synthetic", "tissue", "cross", np.arange(n).astype(str), y, y.astype(str),
                         features, {m: list(map(str, range(x.shape[1]))) for m, x in features.items()}, avail, 3)
        splits = []
        for i in range(2):
            tr, te = np.where(np.arange(n) % 2 != i)[0], np.where(np.arange(n) % 2 == i)[0]
            splits.append(dict(repeat=1, fold=i + 1, split_seed=11 + i, train_idx=tr[:-9],
                               val_idx=tr[-9:], train_val_idx=tr, test_idx=te))
        cfg = TrainConfigHAGF(inner_folds=2, min_epochs=1, max_epochs=2, fusion_min_epochs=1,
                              fusion_epochs=2, num_layers=1, d_model=16, num_submodels=2, rank_blend=.5,
                              class_evidence="matrix", stop_fraction=.15, calibrate_missing=True,
                              select_completion=True, isolate_masked=True)
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            run_hagf_experiment(d, splits, out, cfg, device_str="cpu", save_checkpoints=True,
                                save_stage1_cache=True)
            bundle = load_checkpoint_bundle_hagf(out / "repeat_1/fold_1/checkpoint.pt", dev)
            raw = list(features.values())
            shape, qual = _prepare_modality_views(raw, d.modality_names, list(d.feature_names.values()))
            test = splits[0]["test_idx"]
            inputs = [[v[test] for v in view] for view in (raw, shape, qual)]
            def predict(**options):
                return predict_bundle_hagf(bundle, *inputs, device=dev, **options)
            pred = predict(sample_avail=d.availability_matrix()[test])
            self.assertEqual(pred["class_evidence_delta"].shape, (len(test), 3, 3))
            expected = pd.read_csv(out / "oof_predictions.csv").query("fold==1")
            np.testing.assert_allclose(pred["probs"], expected[["Prob_0", "Prob_1", "Prob_2"]], atol=1e-6)
            pattern = [False, True, True]
            a = predict(pattern_avail=pattern, disable_imputation=True)["probs"]
            b = predict(pattern_avail=pattern, completion_mix=1)["probs"]
            for rho in (0, .25, .75):
                p = predict(pattern_avail=pattern, completion_mix=rho)["probs"]
                np.testing.assert_allclose(p, (1 - rho) * a + rho * b, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "Stage 1 cache"):
                run_hagf_experiment(d, splits, out / "different", replace(cfg, rank_blend=0),
                                    device_str="cpu", stage1_cache_dir=out)


if __name__ == "__main__":
    unittest.main()
