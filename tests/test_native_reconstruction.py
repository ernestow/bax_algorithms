"""Native beam equations and legacy failure semantics, not convergence acceptance."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from bax_algorithms import emittance as reference
from bax_algorithms import native_reconstruction as native


class NativeReconstructionTests(unittest.TestCase):
    def _check_device(self, device):
        k = torch.tensor([-3.0, 0.0, 2.0], dtype=torch.float64, device=device)
        for thin in (False, True):
            result = native.quad_transport(k, 0.08, thin)
            expected = reference.build_quad_rmat(k.cpu().numpy(), 0.08, thin)
            np.testing.assert_allclose(
                result.cpu().numpy(), expected, rtol=1e-9, atol=1e-12
            )
        q = torch.linspace(-2, 2, 11, dtype=torch.float64, device=device)
        r = torch.eye(2, dtype=q.dtype, device=device).repeat(2, 11, 1, 1)
        r[..., 0, 1] = q
        params = torch.tensor(
            [[1.4, 1.0, 0.2], [1.0, 1.4, -0.1]], dtype=q.dtype, device=device
        )
        a = native.design_matrix(r)
        y = a @ native.beam_matrix(params).unsqueeze(-1)
        twiss = q.new_tensor([1.0, 0.0]).expand(2, 1, 2)
        outputs = native.beam_outputs(params.flatten(), r, y, twiss)
        sigma = outputs["beam_matrix"].cpu().numpy()
        em = outputs["emittance"].cpu().numpy()
        initial = np.stack((sigma[..., 0], -sigma[..., 1], sigma[..., 2]), -1) / em
        expected = reference.propagate_twiss(initial[:, None], r.cpu().numpy())
        np.testing.assert_allclose(
            outputs["twiss_at_screen"].cpu().numpy(), expected, rtol=1e-9, atol=1e-12
        )
        expected_bmag = reference.bmag_func(
            expected[..., 0], expected[..., 1], 1.0, 0.0
        )
        np.testing.assert_allclose(
            outputs["bmag"].cpu().numpy(), expected_bmag, rtol=1e-9, atol=1e-12
        )
        self.assertTrue(bool((outputs["emittance"] > 0).all()))
        # NaN in one scan poisons the legacy joint starting point. Do not fit healthy neighbor independently.
        y[1, :3] = torch.nan
        with patch(
            "torch_numerics.lbfgsb_compatible.minimize_lbfgsb_compatible",
            side_effect=AssertionError("must abort whole batch"),
        ):
            got = native.compute_emit_bmag_native(y, r, twiss)
        self.assertFalse(got["fit"].success)
        self.assertEqual(got["fit"].message, "NONFINITE_INITIAL_POINT")
        self.assertEqual(got["fit"].nit, 0)
        expected = reference.compute_emit_bmag(
            y.cpu().numpy(), r.cpu().numpy(), twiss.cpu().numpy(), 20
        )
        for name in ("emittance", "beam_matrix", "twiss_at_screen", "bmag"):
            self.assertEqual(got[name].dtype, torch.float64)
            self.assertEqual(got[name].device.type, device)
            np.testing.assert_allclose(
                got[name].cpu().numpy(),
                expected[name],
                rtol=1e-9,
                atol=1e-12,
                equal_nan=True,
            )
        # Negative prediction is omitted by nansum, but its sqrt gradient is nonfinite.
        bad_a = q.new_tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        p = q.new_tensor([1.0, 1.0, 0.0]).requires_grad_(True)
        loss = native.joint_loss(p, bad_a, q.new_ones(3, 1))
        (grad,) = torch.autograd.grad(loss, p)
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertFalse(bool(torch.isfinite(grad).all()))
        with self.assertRaises(TypeError):
            native.compute_emit_bmag_native(y.float(), r, twiss)

    def test_cpu(self):
        self._check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self._check_device("cuda")


if __name__ == "__main__":
    unittest.main()
