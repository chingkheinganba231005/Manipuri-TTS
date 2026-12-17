"""BigVGAN fine-tuning is sized to the GPU: an L4 ran out of memory with NVIDIA's batch of 4 x 65,536."""
from scripts.prepare_bigvgan_finetune import BATCH_CHOICES, FIXED_GB, GB_PER_1K_SAMPLES, auto_batch


def _need_gb(batch, segment):
    return FIXED_GB + batch * segment / 1000 * GB_PER_1K_SAMPLES


def test_auto_batch_by_gpu():
    assert auto_batch(79.2) == (4, 65536)      # A100 80 GB: NVIDIA's own setting
    assert auto_batch(39.4) == (2, 65536)      # A100 40 GB
    assert auto_batch(22.0) == (2, 32768)      # L4: 4 x 65,536 ran out of memory there
    assert auto_batch(14.7) == (1, 32768)      # T4
    assert auto_batch(4.0) == BATCH_CHOICES[-1]


def test_auto_batch_fits():
    for gb in (14.7, 22.0, 39.4, 79.2):
        assert _need_gb(*auto_batch(gb)) <= gb
    assert _need_gb(4, 65536) > 22.0           # what failed on the L4
    for _, segment in BATCH_CHOICES:
        assert segment % 256 == 0
