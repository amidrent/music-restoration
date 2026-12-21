"""Offline v6 pin, policy and pre-deserialization proofs (no torch or GPU needed)."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
from types import SimpleNamespace
import typing
from unittest.mock import ANY, Mock

import pytest

from rnext.cloud import model_manifest as manifest


# V6-T6-PRE supersedes only the five historical .th rows of the frozen spec.
DEMUCS_PINS = {
    "htdemucs_ft_drums": ("f7e0c4bc", "2c85ab3c62dd6edd8e0b965e38b16fd1cdde357cc25de6b6bc9ce7c83f60925f"),
    "htdemucs_ft_bass": ("d12395a8", "5b01a97567ae9a3178a6236fb520251045c03eb8834bc8c24a4eec11d6c8fb56"),
    "htdemucs_ft_other": ("92cfc3b6", "a241863551f30d01c42bd7b97da40839922ead3acb0f1fcab25682f55b4eeb59"),
    "htdemucs_ft_vocals": ("04573f0d", "68854b0d7c2b3274723b5761f6fd9f5aec5f1bcd3f0de7c1669546fdb7871b7c"),
    "htdemucs": ("955717e8", "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"),
}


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
    for role, (url, _, digest) in zip(weight_roles, rows[:8]):
        if role in DEMUCS_PINS:
            assert url.endswith(".th") and manifest.DEMUCS_COMPATIBILITY_EVIDENCE[role].sha256 == digest
            del expected[url]
            stem, digest = DEMUCS_PINS[role]
            repo, rev = (("HTDemucs", "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003") if role == "htdemucs" else
                         ("HTDemucs-ft", "d74ac89c3a1e874fc78f152555cf4d8533f06cd4"))
            url = f"https://huggingface.co/adefossez/{repo}/resolve/{rev}/{stem}.safetensors"
            expected[url] = (84_025_440, digest)
        assert models[role].url == url
        assert models[role].unsafe_global is None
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
                assert entry.allow_omegaconf_config is False and entry.owner_waiver is False
            else:
                assert re.search(r"/resolve/[0-9a-f]{40}/", entry.url)
            manifest.check_license_policy(entry)
            assert type(entry.size_bytes) is int and entry.size_bytes > 0
            assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
            assert expected.pop(entry.source_url or entry.url) == (entry.size_bytes, entry.sha256)
            assert entry.code_license and entry.weights_license
            assert entry.license_evidence_url.startswith("https://") and entry.attribution.strip()
            assert entry.approved_scope == "private_noncommercial_personal"
            assert entry.redistributable is False
    assert not expected


def test_private_weight_waivers_are_distinct_from_apollo_license():
    for role, entry in manifest.RUNTIME_MODELS.items():
        config = manifest.RUNTIME_CONFIGS[entry.config_role]
        assert config.weights_license == entry.weights_license
        assert entry.license_status == "approved"
        assert entry.allow_omegaconf_config is (role == "apollo")
        assert entry.owner_waiver is (role != "apollo")
        if role == "apollo":
            for artifact in (entry, config):
                assert artifact.code_license == artifact.weights_license == "cc-by-sa-4.0"
                assert artifact.license_evidence_url == "https://github.com/JusperLee/Apollo/blob/main/LICENSE"
                assert artifact.attribution == (
                    "Apollo by JusperLee / Look2Hear (Tsinghua University & Tencent AI Lab), "
                    "licensed under CC BY-SA 4.0 — https://github.com/JusperLee/Apollo/blob/main/LICENSE")
                manifest.check_license_policy(artifact)
            continue
        assert entry.code_license == "MIT" and "MIT" not in entry.weights_license
        assert "Owner-authorized private non-commercial personal use only" in entry.attribution
        assert "no redistribution" in entry.weights_license
        repo, path = entry.url.split("/resolve/")
        assert entry.license_evidence_url == f"{repo}/blob/{path.split('/')[0]}/README.md"
        with pytest.raises(manifest.LicenseUnapproved, match="^LICENSE_UNAPPROVED$"):
            manifest.check_license_policy(replace(entry, owner_waiver=False))


def test_demucs_legacy_static_evidence_is_immutable_and_not_a_runtime_pin():
    evidence = manifest.DEMUCS_COMPATIBILITY_EVIDENCE
    assert set(evidence) == set(DEMUCS_PINS)
    for role, observation in evidence.items():
        assert observation.sha256 != manifest.RUNTIME_MODELS[role].sha256
        assert observation.unsafe_global == "demucs.htdemucs.HTDemucs"
        assert observation.verified_date == "2026-12-21"
        assert "pickletools.genops" in observation.method
        assert (observation.member, observation.opcode_offset) == ("archive/data.pkl", 18)
    with pytest.raises(TypeError):
        evidence["htdemucs"] = None
    with pytest.raises(FrozenInstanceError):
        evidence["htdemucs"].unsafe_global = None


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


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("defect", ["directory", "parent_swap", "parent_renamed", "missing_leaf", "digest"])
def test_descriptor_walk_pins_parent_and_closes_all_fds(tmp_path, monkeypatch, relative, defect):
    parent = tmp_path / "artifacts"
    parent.mkdir()
    path, entry = _local(parent, manifest.RUNTIME_MODELS["apollo"], b"valid")
    if defect == "directory":
        path = parent
    elif defect == "missing_leaf":
        path.unlink()
    elif defect == "digest":
        path.write_bytes(b"wrong")
    if relative:
        monkeypatch.chdir(tmp_path)
        path = path.relative_to(tmp_path)
    opened = []
    original = os.open

    def record_open(component, flags, **kwargs):
        if defect == "parent_swap" and component == parent.name:
            # A link to the exact same bytes must fail even when inserted at open time.
            saved = parent.rename(tmp_path / "saved")
            parent.symlink_to(saved, target_is_directory=True)
        fd = original(component, flags, **kwargs)
        opened.append(fd)
        if defect == "parent_renamed" and component == parent.name:
            # After the directory is open, the leaf must be addressed by dir_fd.
            parent.rename(tmp_path / "saved")
        return fd

    monkeypatch.setattr(os, "open", record_open)
    if defect == "parent_renamed":
        manifest.verify_artifact(path, entry)
        assert not parent.exists()
    else:
        with pytest.raises(manifest.ModelHashMismatch, match="^MODEL_HASH_MISMATCH$"):
            manifest.verify_artifact(path, entry)
    assert opened
    if defect == "parent_swap":
        assert parent.is_symlink()
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_relative_path_is_anchored_at_cwd_and_rejects_lexical_traversal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "weights"
    folder.mkdir()
    path, entry = _local(folder, manifest.RUNTIME_MODELS["apollo"], b"valid")
    manifest.verify_artifact(path.relative_to(tmp_path), entry)
    for bad in ("", ".", "/", "bad\x00name", f"weights/{path.name}\x00suffix",
                f"weights/../weights/{path.name}", folder / ".." / "weights" / path.name):
        with pytest.raises(manifest.ModelHashMismatch, match="^MODEL_HASH_MISMATCH$"):
            manifest.verify_artifact(bad, entry)


def test_fifo_without_a_writer_is_rejected_without_blocking(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    # Bound the regression itself if a future opener drops O_NONBLOCK.
    code = """
from dataclasses import replace
import hashlib
import sys
from rnext.cloud import model_manifest as m
empty = replace(m.RUNTIME_MODELS['apollo'], size_bytes=0, sha256=hashlib.sha256(b'').hexdigest())
try:
    m.verify_artifact(sys.argv[1], empty)
except m.ModelHashMismatch as exc:
    assert str(exc) == 'MODEL_HASH_MISMATCH'
else:
    raise AssertionError('accepted a FIFO')
"""
    subprocess.run([sys.executable, "-c", code, str(fifo)], check=True, timeout=10,
                   cwd=Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("change", [
    {"license_status": "unresolved"}, {"approved_scope": "commercial"},
    {"license_evidence_url": ""}, {"license_evidence_url": None},
    {"attribution": None}, {"attribution": "  "}, {"redistributable": True},
])
@pytest.mark.parametrize("role", ["apollo", "htdemucs", "bs_roformer"])
def test_integrity_does_not_authorize_use(tmp_path, change, role):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS[role], b"valid bytes")
    denied = replace(entry, **change)
    manifest.verify_artifact(path, denied)
    with pytest.raises(manifest.LicenseUnapproved, match="^LICENSE_UNAPPROVED$"):
        manifest.check_license_policy(denied)


def test_a_different_intended_scope_is_denied():
    with pytest.raises(manifest.LicenseUnapproved, match="^LICENSE_UNAPPROVED$"):
        manifest.check_license_policy(manifest.RUNTIME_MODELS["apollo"], intended_scope="commercial")


@pytest.mark.parametrize("kind", ["yaml", "torch", "safetensors"])
@pytest.mark.parametrize("defect", ["size", "digest", "license", "missing", "symlink"])
def test_no_parser_or_loader_runs_before_both_gates(tmp_path, monkeypatch, kind, defect):
    spy = Mock(side_effect=AssertionError("premature deserialization"))
    if kind == "yaml":
        monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=spy))
        load, template = manifest.safe_load_yaml, manifest.RUNTIME_CONFIGS["apollo"]
    elif kind == "safetensors":
        monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load=spy))
        load, template = manifest.safe_load_safetensors, manifest.RUNTIME_MODELS["htdemucs"]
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


@pytest.mark.parametrize("kind", ["yaml", "torch", "injected_torch"])
@pytest.mark.parametrize("mutation", ["replace", "overwrite"])
def test_loaders_consume_only_verified_bytes_after_disk_mutation(tmp_path, monkeypatch, kind, mutation):
    template = manifest.RUNTIME_CONFIGS["apollo"] if kind == "yaml" else manifest.RUNTIME_MODELS["bs_roformer"]
    data = b"model: {}\n" if kind == "yaml" else b"x" * (1024 * 1024) + b"weights"
    path, entry = _local(tmp_path, template, data)
    changed = b"!" * len(data)
    read_verified = manifest._read_verified

    def swap_after_verification(*args):
        snapshot = read_verified(*args)
        if mutation == "replace":
            other = tmp_path / "replacement"
            other.write_bytes(changed)
            other.replace(path)
        else:
            path.write_bytes(changed)
        return snapshot

    def consume(stream, **kwargs):
        assert path.read_bytes() == changed
        assert isinstance(stream, io.BytesIO)
        return stream.read()

    monkeypatch.setattr(manifest, "_read_verified", swap_after_verification)
    loader = Mock(side_effect=consume)
    if kind == "yaml":
        monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=loader))
        assert manifest.safe_load_yaml(path, entry) == data
        loader.assert_called_once_with(ANY)
    else:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=loader))
        injected = loader if kind == "injected_torch" else None
        assert manifest.safe_load_torch(path, entry, loader=injected) == data
        loader.assert_called_once_with(ANY, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("role", ["bs_roformer", "mel_band_roformer"])
def test_viperx_yaml_keeps_safe_loader_and_restores_msst_tuple_inputs(tmp_path, monkeypatch, role):
    data = b"model:\n  multi_stft_resolutions_window_sizes: !!python/tuple\n  - 4096\n  - 2048\n"
    if role == "bs_roformer":
        data += b"  freqs_per_bands: !!python/tuple\n    - 2\n    - 2\n"
    path, entry = _local(tmp_path, manifest.RUNTIME_CONFIGS[role], data)
    monkeypatch.setattr(manifest, "RUNTIME_CONFIGS", {**manifest.RUNTIME_CONFIGS, role: entry})

    def safe_load(snapshot):
        assert snapshot.read() == data.replace(b" !!python/tuple", b"")
        model = {"multi_stft_resolutions_window_sizes": [4096, 2048]}
        if role == "bs_roformer":
            model["freqs_per_bands"] = [2, 2]
        return {"model": model}

    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=safe_load))
    model = manifest.safe_load_yaml(path, entry)["model"]
    assert model["multi_stft_resolutions_window_sizes"] == (4096, 2048)
    if role == "bs_roformer":
        assert model["freqs_per_bands"] == (2, 2)


def test_safetensors_metadata_and_tensors_share_one_verified_open(tmp_path, monkeypatch):
    metadata = {"kwargs": '{"channels": 48}', "args": "[]"}
    header = json.dumps({"__metadata__": metadata, "x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}})
    data = len(header).to_bytes(8, "little") + header.encode() + b"x"
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["htdemucs"], data)
    read_verified = manifest._read_verified

    def remove_after_verification(*args):
        snapshot = read_verified(*args)
        assert isinstance(snapshot, io.BytesIO)
        path.unlink()
        return snapshot

    loader = Mock(return_value={"x": 120})
    monkeypatch.setattr(manifest, "_read_verified", remove_after_verification)
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load=loader))
    assert manifest.safe_load_safetensors(path, entry) == ({"x": 120}, metadata)
    loader.assert_called_once_with(data)
    path.write_bytes(data)
    with pytest.raises(manifest.UnsafeCheckpointFormat):
        manifest.safe_load_torch(path, entry, loader=pytest.fail)


@pytest.fixture
def apollo_loader(tmp_path, monkeypatch):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["apollo"], b"weights")
    monkeypatch.setattr(manifest, "RUNTIME_MODELS", {**manifest.RUNTIME_MODELS, "apollo": entry})
    expected = [dict, list, int, defaultdict, typing.Any]
    for module, names in [("omegaconf.dictconfig", ["DictConfig"]), ("omegaconf.listconfig", ["ListConfig"]),
                          ("omegaconf.base", ["ContainerMetadata", "Metadata"]), ("omegaconf.nodes", ["AnyNode"])]:
        classes = {name: type(name, (), {}) for name in names}
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**classes))
        expected.extend(classes.values())
    expected.append(type("TorchVersion", (), {}))
    active = []

    @contextmanager
    def safe_globals(allowed):
        assert len(allowed) == len(expected) and set(allowed) == set(expected)
        active.extend(allowed)
        try:
            yield
        finally:
            active.clear()

    torch = SimpleNamespace(serialization=SimpleNamespace(safe_globals=safe_globals),
                            torch_version=SimpleNamespace(TorchVersion=expected[-1]))
    monkeypatch.setitem(sys.modules, "torch", torch)
    return path, entry, torch, active


def test_only_apollo_uses_scoped_metadata_globals(apollo_loader, tmp_path):
    path, entry, torch, active = apollo_loader

    def consume(snapshot, *, map_location, weights_only):
        assert active and map_location == "cpu" and weights_only is True
        return snapshot.read()

    def raw(snapshot, **kwargs):
        assert not active and kwargs == {"weights_only": True, "map_location": "cpu"}
        return snapshot.read()

    torch.load = Mock(side_effect=consume)
    assert manifest.safe_load_torch(path, entry) == b"weights"
    assert not active
    torch.load.assert_called_once()
    for role, other in manifest.RUNTIME_MODELS.items():
        if role == "apollo":
            continue
        other_path, other = _local(tmp_path, other, b"weights")
        with pytest.raises(manifest.UnsafeCheckpointFormat, match="^UNSAFE_CHECKPOINT_FORMAT$"):
            manifest.safe_load_torch(other_path, replace(other, allow_omegaconf_config=True), loader=pytest.fail)
        if role.endswith("roformer"):
            assert manifest.safe_load_torch(other_path, other, loader=raw) == b"weights"


def test_apollo_fails_closed_without_safe_globals(apollo_loader):
    path, entry, torch, active = apollo_loader
    del torch.serialization.safe_globals
    with pytest.raises(manifest.UnsafeCheckpointFormat, match="^UNSAFE_CHECKPOINT_FORMAT$"):
        manifest.safe_load_torch(path, entry, loader=pytest.fail)
    assert not active


@pytest.mark.parametrize("error", [pickle.UnpicklingError("Unsupported global: GLOBAL builtins.dict"),
                                   RuntimeError("Unsupported global: GLOBAL other.Class")])
def test_weights_only_failure_has_no_pickle_retry(apollo_loader, error):
    path, entry, _, active = apollo_loader
    loader = Mock(side_effect=error)
    with pytest.raises(manifest.UnsafeCheckpointFormat, match="^UNSAFE_CHECKPOINT_FORMAT$") as caught:
        manifest.safe_load_torch(path, entry, loader=loader)
    assert caught.value.__cause__ is error and not active
    loader.assert_called_once_with(ANY, map_location="cpu", weights_only=True)
    assert isinstance(loader.call_args.args[0], io.BytesIO)


def test_unrelated_torch_error_is_not_relabelled_or_retried(tmp_path):
    path, entry = _local(tmp_path, manifest.RUNTIME_MODELS["bs_roformer"], b"weights")
    loader = Mock(side_effect=RuntimeError("global memory exhausted"))
    with pytest.raises(RuntimeError, match="global memory exhausted"):
        manifest.safe_load_torch(path, entry, loader=loader)
    loader.assert_called_once()


@pytest.mark.parametrize("role", manifest.DEMUCS_COMPATIBILITY_EVIDENCE)
def test_legacy_demucs_format_remains_blocked_even_after_license_clearance(tmp_path, monkeypatch, role):
    legacy = replace(manifest.RUNTIME_MODELS[role], url="https://example.invalid/legacy.th",
                     unsafe_global=manifest.DEMUCS_COMPATIBILITY_EVIDENCE[role].unsafe_global)
    path, entry = _local(tmp_path, legacy, b"weights")
    cleared = replace(entry, license_status="approved")
    loader = Mock()
    with pytest.raises(manifest.UnsafeCheckpointFormat, match="^UNSAFE_CHECKPOINT_FORMAT$"):
        manifest.safe_load_torch(path, cleared, loader=loader)
    loader.assert_not_called()

    config, yaml = _local(tmp_path, manifest.RUNTIME_CONFIGS[entry.config_role], b"models: []\n")
    monkeypatch.setattr(manifest, "RUNTIME_MODELS", {role: cleared})
    monkeypatch.setattr(manifest, "RUNTIME_CONFIGS", {entry.config_role: yaml})
    with pytest.raises(manifest.UnsafeCheckpointFormat, match="^UNSAFE_CHECKPOINT_FORMAT$"):
        manifest.verify_all_required({path.name: path, config.name: config}, role)


def test_all_eight_roles_pass_preflight_with_matching_files(tmp_path, monkeypatch):
    paths = {}
    for name in ("RUNTIME_MODELS", "RUNTIME_CONFIGS"):
        local = {}
        for role, entry in getattr(manifest, name).items():
            paths[entry.filename], local[role] = _local(tmp_path, entry, entry.filename.encode())
        monkeypatch.setattr(manifest, name, local)
    for role in manifest.RUNTIME_MODELS:
        manifest.verify_all_required(paths, role)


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
