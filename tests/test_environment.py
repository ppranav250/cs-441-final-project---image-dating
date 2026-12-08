import sys

import pytest
import torch

from photodate.data.http import build_user_agent
from photodate.device import get_device


@pytest.mark.mps
@pytest.mark.skipif(sys.platform != "darwin", reason="MPS only exists on macOS")
def test_mps_available_and_computes() -> None:
    device = get_device()
    assert device.type == "mps"
    x = torch.randn(64, 64, device=device)
    assert torch.allclose((x @ torch.eye(64, device=device)).cpu(), x.cpu())


def test_cpu_fallback_requires_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    if torch.backends.mps.is_available():
        pytest.skip("MPS present; fallback path not reachable")
    monkeypatch.delenv("PHOTODATE_ALLOW_CPU", raising=False)
    with pytest.raises(RuntimeError, match="MPS"):
        get_device()
    assert get_device(allow_cpu=True).type == "cpu"


def test_user_agent_has_contact_and_no_email(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHOTODATE_CONTACT", raising=False)
    ua = build_user_agent("https://github.com/example/repo")
    assert ua.startswith("photodate/")
    assert "+https://github.com/example/repo" in ua
    assert "@" not in ua
