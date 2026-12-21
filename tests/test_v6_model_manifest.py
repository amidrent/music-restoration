"""Offline v6 pin, policy and pre-deserialization proofs (no torch or GPU needed)."""
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import pickle
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rnext.cloud import model_manifest as manifest


def test_all_pins_match_frozen_spec_and_exclude_reference_models():
    spec = Path(__file__).resolve().parents[1] / "docs/specs/v6-stem-apollo-restoration.md"
    rows = re.findall(r"`(https://[^`]+)`\)? \| `([\d,]+)` \| `([a-f0-9]{64})`",
                      spec.read_text(encoding="utf-8"))
    expected = {url: (int(size.replace(",", "")), digest) for url, size, digest in rows}
    models, configs = manifest.RUNTIME_MODELS, manifest.RUNTIME_CONFIGS
    assert len(models) == 8 and len(configs) == 5 and len(expected) == 13
    # Bind URLs to roles, not just the set of downloads: e.g. swapping two
    # equally sized fine-tuned Demucs stems must also fail the contract.
    weight_roles = ("bs_roformer", "mel_band_roformer", "htdemucs_ft_drums", "htdemucs_ft_bass",
                    "htdemucs_ft_other", "htdemucs_ft_vocals", "htdemucs", "apollo")
    config_roles = ("bs_roformer", "mel_band_roformer", "htdemucs_ft", "htdemucs", "apollo")
    assert [models[role].url for role in weight_roles] == [url for url, _, _ in rows[:8]]
    assert [configs[role].source_url for role in config_roles] == [url for url, _, _ in rows[8:]]
    for role, entry in models.items():
        assert entry.config_role == ("htdemucs_ft" if role.startswith("htdemucs_ft_") else role)
    for group in (models, configs):
        assert not re.search("sonicmaster|a2sb", repr(group), re.IGNORECASE)
        for entry in group.values():
            assert entry.url.startswith("https://") and "/main/" not in entry.url
            if group is configs:
                assert re.search(r"/[0-9a-f]{40}/", entry.url)
                assert re.sub(r"/[0-9a-f]{40}/", "/main/", entry.url) == entry.source_url
                manifest.check_license_policy(entry)
            elif entry.filename.endswith(".th"):
                assert entry.filename.endswith(f"-{entry.sha256[:8]}.th")
            else:
                assert re.search(r"/resolve/[0-9a-f]{40}/", entry.url)
            assert type(entry.size_bytes) is int and entry.size_bytes > 0
            assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
            assert expected.pop(entry.source_url or entry.url) == (entry.size_bytes, entry.sha256)
            assert entry.code_license and entry.weights_license
            assert entry.license_evidence_url.startswith("https://") and entry.attribution.strip()
            assert entry.approved_scope == "private_noncommercial_personal"
            assert entry.redistributable is False
    assert not expected


def test_only_apollo_has_verified_weight_permission():
    for role, entry in manifest.RUNTIME_MODELS.items():
        config = manifest.RUNTIME_CONFIGS[entry.config_role]
        assert config.weights_license == entry.weights_license
        if role == "apollo":
            for artifact in (entry, config):
                assert artifact.code_license == artifact.weights_license == "cc-by-sa-4.0"
                assert artifact.license_evidence_url == "https://github.com/JusperLee/Apollo/blob/main/LICENSE"
                assert artifact.attribution == (
                    "Apollo by JusperLee / Look2Hear (Tsinghua University & Tencent AI Lab), "
                    "licensed under CC BY-SA 4.0 — https://github.com/JusperLee/Apollo/blob/main/LICENSE")
                manifest.check_license_policy(artifact)
            continue
        assert entry.code_license == "MIT" and entry.license_status == "unresolved"
        if role.startswith("htdemucs"):
            assert entry.weights_license == "research-only-noncommercial"
            assert entry.license_evidence_url.endswith("/demucs/issues/384#issuecomment-1262197483")
            assert entry.unsafe_global == "demucs.htdemucs.HTDemucs"
        else:
            assert entry.weights_license == "community-unknown"
            assert "KitsuneX07/Music_Source_Sepetration_Models/blob/" in entry.license_evidence_url
        with pytest.raises(manifest.LicenseUnapproved, match="^LICENSE_UNAPPROVED$"):
            manifest.check_license_policy(entry)


def _local(tmp_path, template, data):
    path = tmp_path / template.filename
    path.write_bytes(data)
    return path, replace(template, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize("defect", ["missing", "directory", "symlink", "parent_link", "size", "digest"])
def test_verify_artifact_checks_the_whole_regular_file(tmp_path, defect):
    data = b"x" * (1024 * 1024) + b"a"
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["apollo"], data)
    manifest.verify_artifact(path, entry)
    if defect == "missing":
        path.unlink()
    elif defect == "directory":
        path = tmp_path
    elif defect == "symlink":
        link = tmp_path / "alias"
        link.symlink_to(path)
        path = link
    elif defect == "parent_link":
        link = tmp_path / "alias"
        link.symlink_to(tmp_path, target_is_directory=True)
        path = link / path.name
    elif defect == "size":
        entry = replace(entry, size_bytes=len(data) + 1)
    else:
        path.write_bytes(data[:-1] + b"b")
    with pytest.raises(manifest.ModelHashMismatch, match="^MODEL_HASH_MISMATCH$"):
        manifest.verify_artifact(path, entry)


def test_rejected_directory_does_not_leak_an_open_descriptor(tmp_path, monkeypatch):
    opened = []
    original = os.open

    def record_open(*args, **kwargs):
        fd = original(*args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", record_open)
    with pytest.raises(manifest.ModelHashMismatch):
        manifest.verify_artifact(tmp_path, manifest.RUNTIME_MODELS["apollo"])
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("change", [
    {"license_status": "unresolved"}, {"approved_scope": "commercial"},
    {"license_evidence_url": ""}, {"license_evidence_url": None},
    {"attribution": None}, {"attribution": "  "}, {"redistributable": True},
])
def test_integrity_does_not_authorize_use(tmp_path, change):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["apollo"], b"valid bytes")
    denied = replace(entry, **change)
    manifest.verify_artifact(path, denied)
    with pytest.raises(manifest.LicenseUnapproved, match="^LICENSE_UNAPPROVED$"):
        manifest.check_license_policy(denied)


def test_a_different_intended_scope_is_denied():
    with pytest.raises(manifest.LicenseUnapproved, match="^LICENSE_UNAPPROVED$"):
        manifest.check_license_policy(manifest.RUNTIME_MODELS["apollo"], intended_scope="commercial")


@pytest.mark.parametrize("kind", ["yaml", "torch"])
@pytest.mark.parametrize("defect", ["size", "digest", "license", "missing", "symlink"])
def test_no_parser_or_loader_runs_before_both_gates(tmp_path, monkeypatch, kind, defect):
    spy = Mock(side_effect=AssertionError("premature deserialization"))
    if kind == "yaml":
        monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=spy))
        load, template = manifest.safe_load_yaml, manifest.RUNTIME_CONFIGS["apollo"]
    else:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=spy))
        load, template = manifest.safe_load_torch, manifest.RUNTIME_MODELS["apollo"]
    path, entry = _local(tmp_path, template, b"model: {}\n")
    expected = manifest.ModelHashMismatch
    if defect == "size":
        entry = replace(entry, size_bytes=entry.size_bytes + 1)
    elif defect == "digest":
        entry = replace(entry, sha256="0" * 64)
    elif defect == "license":
        entry = replace(entry, license_status="unresolved")
        expected = manifest.LicenseUnapproved
    elif defect == "missing":
        path.unlink()
    else:
        link = tmp_path / "alias"
        link.symlink_to(path)
        path = link
    with pytest.raises(expected):
        load(path, entry)
    spy.assert_not_called()


def test_only_safe_yaml_parser_is_used(tmp_path, monkeypatch):
    path, entry = _local(tmp_path, manifest.RUNTIME_CONFIGS["apollo"], b"model: {}\n")
    safe_load = Mock(side_effect=lambda stream: stream.read())
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=safe_load))
    assert manifest.safe_load_yaml(path, entry) == b"model: {}\n"
    safe_load.assert_called_once()


def test_default_torch_loader_uses_cpu_and_weights_only(tmp_path, monkeypatch):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["apollo"], b"weights")
    loader = Mock()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=loader))
    assert manifest.safe_load_torch(path, entry) is loader.return_value
    loader.assert_called_once_with(path, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("error", [pickle.UnpicklingError("unsafe"), RuntimeError("Unsupported global: GLOBAL")])
def test_weights_only_failure_has_no_pickle_retry(tmp_path, error):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["apollo"], b"weights")
    loader = Mock(side_effect=error)
    with pytest.raises(manifest.UnsafeCheckpointFormat, match="^UNSAFE_CHECKPOINT_FORMAT$") as caught:
        manifest.safe_load_torch(path, entry, loader=loader)
    assert caught.value.__cause__ is error
    loader.assert_called_once_with(path, map_location="cpu", weights_only=True)


def test_unrelated_torch_error_is_not_relabelled_or_retried(tmp_path):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["apollo"], b"weights")
    loader = Mock(side_effect=RuntimeError("global memory exhausted"))
    with pytest.raises(RuntimeError, match="global memory exhausted"):
        manifest.safe_load_torch(path, entry, loader=loader)
    loader.assert_called_once()


def test_demucs_format_remains_blocked_even_after_license_clearance(tmp_path):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["htdemucs"], b"weights")
    loader = Mock()
    with pytest.raises(manifest.UnsafeCheckpointFormat, match="^UNSAFE_CHECKPOINT_FORMAT$"):
        manifest.safe_load_torch(path, replace(entry, license_status="approved"), loader=loader)
    loader.assert_not_called()


@pytest.mark.parametrize("which", ["model", "config"])
@pytest.mark.parametrize("defect", ["missing_key", "missing_file", "digest", "license"])
def test_preflight_requires_both_model_and_paired_config(tmp_path, monkeypatch, which, defect):
    models, configs = {}, {}
    weight, models["apollo"] = _local(tmp_path, manifest.RUNTIME_MODELS["apollo"], b"weights")
    config, configs["apollo"] = _local(tmp_path, manifest.RUNTIME_CONFIGS["apollo"], b"model: {}\n")
    monkeypatch.setattr(manifest, "RUNTIME_MODELS", models)
    monkeypatch.setattr(manifest, "RUNTIME_CONFIGS", configs)
    paths = {weight.name: weight, config.name: config}
    manifest.verify_all_required(paths, "apollo")
    path, entries = (weight, models) if which == "model" else (config, configs)
    expected = manifest.ModelHashMismatch
    if defect == "missing_key":
        del paths[path.name]
    elif defect == "missing_file":
        path.unlink()
    elif defect == "digest":
        path.write_bytes(b"!" * path.stat().st_size)
    else:
        entries["apollo"] = replace(entries["apollo"], license_status="unresolved")
        expected = manifest.LicenseUnapproved
    with pytest.raises(expected):
        manifest.verify_all_required(paths, "apollo")
