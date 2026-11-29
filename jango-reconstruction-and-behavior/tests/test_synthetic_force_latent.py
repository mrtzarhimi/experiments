from zipfile import ZipFile

import pytest

from jango_rnn.synthetic_force_latent import recording_paths, resolve_device, unpack_fixture


def test_fixture_requires_exact_synthetic_recordings(tmp_path):
    archive = tmp_path / "fixture.zip"
    with ZipFile(archive, "w") as fixture:
        for path in recording_paths():
            fixture.writestr(path, path)
    output = tmp_path / "data"
    unpack_fixture(archive, output)
    assert all((output / path).read_text() == path for path in recording_paths())

    with ZipFile(archive, "a") as fixture:
        fixture.writestr("../unexpected.mat", "invalid")
    with pytest.raises(ValueError, match="recordings"):
        unpack_fixture(archive, tmp_path / "invalid")
    assert not (tmp_path / "unexpected.mat").exists()


def test_resolve_device_defaults_to_cpu_and_rejects_unavailable_cuda():
    import torch

    assert resolve_device("cpu") == torch.device("cpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA was requested but is unavailable"):
            resolve_device("cuda")
