"""``group_fake_quant_ue8m0_to_bf16`` must stay bit-identical to quantizing with
``sglang_per_token_group_quant_fp8(..., scale_ue8m0=True)`` and expanding with
``dequant_group_fp8_to_bf16``: the BF16-weight path of ``triton_w8a8_block_fp8_linear``
swapped the two-kernel round trip for it, so any drift in either side's scale or
rounding would silently change prefill numerics against the FP8 (decode) path.
"""

import unittest

import torch

from sglang.srt.utils.common import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="stage-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_hip(), "the HIP UE8M0 group quant path is the reference")
class TestGroupFakeQuantUe8m0(unittest.TestCase):
    def test_bit_identical_to_quant_then_dequant(self):
        from sglang.kernels.ops.quantization.fp8_kernel import (
            dequant_group_fp8_to_bf16,
            group_fake_quant_ue8m0_to_bf16,
            sglang_per_token_group_quant_fp8,
        )

        torch.manual_seed(0)
        # Row counts straddle the 4096-group switch of groups per program; rows span
        # 2^-20..2^11 so the scales cover many exponents, with outlier columns and a
        # zero group (eps floor).
        for rows, cols in [(1, 8192), (63, 4096), (130, 1280), (4232, 8192)]:
            with self.subTest(rows=rows, cols=cols):
                x = torch.randn(rows, cols, device="cuda")
                x = x * torch.exp2(
                    torch.randint(-20, 12, (rows, 1), device="cuda").float()
                )
                x[:, ::97] *= 300
                x[0, :32] = 0
                x = x.bfloat16()
                ref = dequant_group_fp8_to_bf16(
                    *sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
                )
                out = group_fake_quant_ue8m0_to_bf16(x, 32)
                self.assertTrue(
                    torch.equal(out.view(torch.int16), ref.view(torch.int16))
                )


if __name__ == "__main__":
    unittest.main()
