"""The gated neural engine must match the entire pulse train, including chunk edges."""

import mlx.core as mx
import numpy as np
import pytest

from lif import core, engine_fused

pytestmark = pytest.mark.skipif(
    not (core.PACK_DIR / "manifest.json").exists(), reason="no v630 pack"
)


@pytest.mark.parametrize("chunk", [7, 50])
def test_feedback_chunking_and_state(chunk):
    pack = core.load_pack()
    n = 163
    stimulus = core.make_stimulus(pack, n, 5432, n_targets=30, rate_hz=700)
    enabled = (np.arange(n) // chunk) % 3 != 1
    gated = core.Stimulus(
        stimulus.targets,
        mx.array(np.asarray(stimulus.draws) & enabled[:, None]),
        n,
        700.0,
        5432,
    )
    reference = engine_fused.run(pack, gated, record=True, edge_split=1)
    calls = []

    class Gate:
        def sense(self, t):
            assert t == len(calls) * chunk
            return enabled[t]

        def advance(self, end, counts):
            calls.append(end)
            np.testing.assert_array_equal(
                counts,
                np.bincount(
                    reference.events[reference.events[:, 0] < end, 1],
                    minlength=pack.n_neurons,
                ),
            )
            counts.fill(-100)  # isolated callback snapshot

    result = engine_fused.run(
        pack, stimulus, feedback=Gate(), chunk=chunk, edge_split=1, record=True
    )
    assert calls == list(range(chunk, n, chunk)) + [n]
    assert result.total_spikes() > 0
    for key in ("events", "spike_counts", "v_final", "g_final"):
        np.testing.assert_array_equal(getattr(result, key), getattr(reference, key))
