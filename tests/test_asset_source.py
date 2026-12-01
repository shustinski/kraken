import hashlib
import io

import pytest

from kraken_core.asset_source import FileAssetSource, ServerAssetSource
from kraken_core.asset_source import AssetDownloadProfile
from kraken_core.plugin_protocol import PluginFrameInput


def input_item(content):
    return PluginFrameInput(
        "frame", 1, 1, "version", hashlib.sha256(content).hexdigest(), "image/png", "inputs/1_1.png"
    )


def test_file_source_verifies_and_keeps_file_mode(tmp_path):
    content = b"local image"
    item = input_item(content)
    target = tmp_path / item.relative_path
    target.parent.mkdir()
    target.write_bytes(content)
    source = FileAssetSource(tmp_path, {item.relative_path: item})
    with source.open(item.relative_path) as stream:
        assert stream.read() == content
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        with source.open(item.relative_path):
            pytest.fail("Unverified stream exposed")


@pytest.mark.parametrize(
    "actual,limit,valid", [(b"server image", 100, True), (b"damaged", 100, False), (b"server image", 4, False)]
)
def test_server_source_verifies_seekable_memory_stream(monkeypatch, actual, limit, valid):
    item = input_item(b"server image")
    responses = []

    def open_response(request, *, timeout):
        assert request.full_url == "http://localhost/api/v1/agent/jobs/job/inputs/version"
        assert request.get_header("Authorization") == "Bearer secret"
        response = io.BytesIO(actual)
        responses.append(response)
        return response

    monkeypatch.setattr("urllib.request.urlopen", open_response)
    source = ServerAssetSource(
        "http://localhost", "job", {item.relative_path: item}, "secret", maximum_input_bytes=limit
    )
    assert "secret" not in repr(source)
    if valid:
        with source.open(item.relative_path) as stream:
            assert stream.read() == actual
            stream.seek(0)
            assert stream.read(6) == b"server"
        assert stream.closed
    else:
        with pytest.raises(ValueError):
            with source.open(item.relative_path):
                pytest.fail("Unverified input exposed")
    assert responses[0].closed
    with pytest.raises(KeyError):
        with source.open("../unknown.png"):
            pytest.fail("Unknown input opened")


def test_server_source_rejects_non_http_url():
    with pytest.raises(ValueError, match="HTTP"):
        ServerAssetSource("file:///project", "job", {}, "secret")


def test_server_source_profiles_headers_body_and_verified_size(monkeypatch):
    content = b"server image"
    item = input_item(content)

    class Response(io.BytesIO):
        headers = {
            "X-Kraken-Transfer-Id": "transfer-1",
            "X-Kraken-Input-Prepare-Ms": "12.5",
            "X-Kraken-Input-Auth-Ms": "40.0",
            "X-Kraken-Input-Manifest-Ms": "5.0",
            "X-Kraken-Input-Metadata-Ms": "6.0",
            "X-Kraken-Input-Stream-Setup-Ms": "1.0",
        }

    def open_response(request, *, timeout):
        assert request.get_header("X-kraken-profile-input") == "1"
        return Response(content)

    monkeypatch.setattr("urllib.request.urlopen", open_response)
    source = ServerAssetSource("http://localhost", "job", {item.relative_path: item}, "secret")
    profile = AssetDownloadProfile()

    with source.open(item.relative_path, profile=profile) as stream:
        assert stream.read() == content

    assert profile.bytes_received == len(content)
    assert profile.transfer_id == "transfer-1"
    assert profile.server_prepare_ms == 12.5
    assert profile.server_auth_ms == 40.0
    assert profile.server_manifest_ms == 5.0
    assert profile.server_metadata_ms == 6.0
    assert profile.server_stream_setup_ms == 1.0
    assert profile.headers_ms >= 0
    assert profile.body_ms >= 0
    assert profile.read_ms >= 0
    assert profile.hash_ms >= 0
    assert profile.verify_ms >= 0
