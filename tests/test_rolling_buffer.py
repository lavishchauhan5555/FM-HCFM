from __future__ import annotations

import torch

from fd_hcfm.inference.rolling_buffer import RollingDenoisingBuffer


def test_each_frame_completes_four_flow_steps_before_emission() -> None:
    buffer = RollingDenoisingBuffer(window_size=3, latent_dim=1, mask_token_id=4)
    emitted = None

    for tick in range(4):
        buffer.append_frame(torch.tensor([tick]), torch.tensor([[float(tick)]]))
        buffer.x_buf[0, -1, 0] = 0.0
        emitted = buffer.step_and_pop(
            sem_logits_cfg=torch.zeros((1, buffer.K, 4)),
            vel_cfg=torch.ones((1, buffer.K, 1)),
            text_logits_cond=torch.zeros((1, buffer.K, 5)),
        )
        if tick < 3:
            assert emitted is None

    assert emitted is not None
    assert torch.isclose(emitted.r_tilde[0], torch.tensor(1.0))
    assert emitted.c_sem.item() != buffer.mask_token_id
    assert emitted.u_sem.item() == 0
    assert emitted.u_ac.item() == 0.0
    assert buffer.K == 3
