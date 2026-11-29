from zipfile import ZipFile

import pytest

from jango_rnn.synthetic_force_latent import recording_paths, unpack_fixture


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
