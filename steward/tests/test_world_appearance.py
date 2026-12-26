"""Live appearance changes exercise the same endpoints as the World State panel."""

from io import BytesIO
import json
import time
from urllib.request import urlopen

import numpy as np
from PIL import Image
import pytest

from steward.net import HttpError, call
from steward.world.pandaomron_observation import policy_state
from steward.world.server import StewardHost
from tests.wca_auth import wca_url


def _frame(host, appearance):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        with urlopen(wca_url(host, "/console/frame?view=world"), timeout=2) as response:
            if response.status == 200 and json.loads(response.headers["X-Frame-Meta"])["appearance"] == appearance:
                with Image.open(BytesIO(response.read())) as frame:
                    return frame.convert("RGB")
        time.sleep(0.05)
    raise AssertionError(f"World State did not render in {appearance} mode")


def test_console_switches_world_appearance_without_reloading_the_episode(tmp_path):
    host = StewardHost(tmp_path, scenario="robocasa365-open-cabinet", phase="phase0").start()
    try:
        sim = host.sim
        before = sim.step_pandaomron([0.0] * 12)
        ticket = (sim.episode, sim.step_count, sim.time)

        state = call("GET", wca_url(host, "/console/state"))
        assert state["worldAppearance"] == "textured"
        call("POST", wca_url(host, "/console/view"), {"camera": state["view"], "width": 320, "height": 240, "fps": 10})
        textured = _frame(host, "textured")
        appearance_url = wca_url(host, "/console/world-appearance")
        with pytest.raises(HttpError, match="appearance must be flat or textured"):
            call("POST", appearance_url, {"appearance": "unknown"})

        assert call("POST", appearance_url, {"appearance": "flat"}) == {"appearance": "flat"}
        flat = _frame(host, "flat")
        assert call("GET", wca_url(host, "/console/state"))["worldAppearance"] == "flat"
        assert np.count_nonzero(np.ptp(np.asarray(textured), axis=2) > 20) > 1000
        assert textured.tobytes() != flat.tobytes()
        assert host.sim is sim
        assert sim.appearance == "textured"
        assert (sim.episode, sim.step_count, sim.time) == ticket
        assert policy_state(sim.data) == before

        call("POST", appearance_url, {"appearance": "textured"})
        assert _frame(host, "textured").tobytes() == textured.tobytes()
    finally:
        host.stop()
