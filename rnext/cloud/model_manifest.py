"""Offline v6 model pins and pre-deserialization gates for the Colab worker.

Only manifest entries determine integrity and usage permissions. Config grants
cover the YAML alone; their weights_license describes the paired checkpoint.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import stat
from types import MappingProxyType
from typing import Any, Literal, Mapping


class ModelHashMismatch(ValueError):
    """The expected regular file is absent or does not match its pin."""


class LicenseUnapproved(ValueError):
    """There is no verified grant for the requested use."""


class UnsafeCheckpointFormat(ValueError):
    """The checkpoint cannot be read as weights only."""


PRIVATE_SCOPE = "private_noncommercial_personal"
_APOLLO_LICENSE = "https://github.com/JusperLee/Apollo/blob/main/LICENSE"
APOLLO_ATTRIBUTION = (
    "Apollo by JusperLee / Look2Hear (Tsinghua University & Tencent AI Lab), "
    f"licensed under CC BY-SA 4.0 — {_APOLLO_LICENSE}"
)


@dataclass(frozen=True)
class Artifact:
    """An immutable download pin, its usage policy and optional YAML pairing."""

    url: str
    size_bytes: int
    sha256: str
    code_license: str
    weights_license: str
    attribution: str
    license_evidence_url: str
    license_status: Literal["approved", "unresolved"]
    approved_scope: str = PRIVATE_SCOPE
    redistributable: bool = False
    config_role: str | None = None
    source_url: str | None = None
    unsafe_global: str | None = None
    owner_waiver: bool = False
    allow_omegaconf_config: bool = False

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[1]


_ROFORMER_REPO = "https://huggingface.co/KitsuneX07/Music_Source_Sepetration_Models"
_ROFORMER_REV = "b7b7daa869684790fb1704a050f737fefc77e469"
_DEMUCS_FT_REV = "d74ac89c3a1e874fc78f152555cf4d8533f06cd4"
_DEMUCS_BASE_REV = "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003"
# The model cards document provenance, not an upstream grant for these weights.
_OWNER_WAIVER = "Owner-authorized private non-commercial personal use only (2026-12-21); no redistribution"
_WAIVED_WEIGHTS = f"Upstream weights license unconfirmed. {_OWNER_WAIVER}"
_PRIVATE_TERMS = dict(
    code_license="MIT", weights_license=_WAIVED_WEIGHTS, owner_waiver=True,
    license_status="approved", approved_scope=PRIVATE_SCOPE, redistributable=False,
)
_APOLLO_TERMS = dict(
    code_license="cc-by-sa-4.0", weights_license="cc-by-sa-4.0",
    attribution=APOLLO_ATTRIBUTION, license_evidence_url=_APOLLO_LICENSE,
    license_status="approved",
)


def _roformer(role, filename, size, digest):
    return Artifact(
        f"{_ROFORMER_REPO}/resolve/{_ROFORMER_REV}/vocal_models/{filename}", size, digest,
        config_role=role,
        attribution=f"ViperX RoFormer weights via KitsuneX07; MSST / audio-separator (MIT code). {_OWNER_WAIVER}",
        license_evidence_url=f"{_ROFORMER_REPO}/blob/{_ROFORMER_REV}/README.md", **_PRIVATE_TERMS,
    )


@dataclass(frozen=True)
class DemucsCompatibilityEvidence:
    """Historical evidence for the rejected .th archives, not the runtime safetensors."""

    sha256: str
    unsafe_global: str = "demucs.htdemucs.HTDemucs"
    method: str = "zipfile.ZipFile + pickletools.genops (GLOBAL, no unpickling)"
    member: str = "archive/data.pkl"
    opcode_offset: int = 18
    verified_date: str = "2026-12-21"


DEMUCS_COMPATIBILITY_EVIDENCE = MappingProxyType({
    "htdemucs_ft_drums": DemucsCompatibilityEvidence(
        "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066"),
    "htdemucs_ft_bass": DemucsCompatibilityEvidence(
        "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6"),
    "htdemucs_ft_other": DemucsCompatibilityEvidence(
        "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2"),
    "htdemucs_ft_vocals": DemucsCompatibilityEvidence(
        "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49"),
    "htdemucs": DemucsCompatibilityEvidence(
        "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"),
})


def _demucs(role, filename, digest):
    repo = "https://huggingface.co/adefossez/HTDemucs"
    revision = _DEMUCS_BASE_REV
    if role == "htdemucs_ft":
        repo += "-ft"
        revision = _DEMUCS_FT_REV
    return Artifact(
        f"{repo}/resolve/{revision}/{filename}", 84_025_440, digest,
        config_role=role,
        attribution=f"Hybrid Transformer Demucs v4 by Rouard, Massa and Défossez / Meta FAIR. {_OWNER_WAIVER}",
        license_evidence_url=f"{repo}/blob/{revision}/README.md", **_PRIVATE_TERMS,
    )


RUNTIME_MODELS = MappingProxyType({
    "bs_roformer": _roformer(
        "bs_roformer", "model_bs_roformer_ep_317_sdr_12.9755.ckpt", 639_331_213,
        "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa"),
    "mel_band_roformer": _roformer(
        "mel_band_roformer", "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt", 1_007_816_988,
        "21b9d0958e35b8ebfbe2afe69bbd5444e5ffe2f5d80ae0d583b833d2f3c0d139"),
    "htdemucs_ft_drums": _demucs(
        "htdemucs_ft", "f7e0c4bc.safetensors",
        "2c85ab3c62dd6edd8e0b965e38b16fd1cdde357cc25de6b6bc9ce7c83f60925f"),
    "htdemucs_ft_bass": _demucs(
        "htdemucs_ft", "d12395a8.safetensors",
        "5b01a97567ae9a3178a6236fb520251045c03eb8834bc8c24a4eec11d6c8fb56"),
    "htdemucs_ft_other": _demucs(
        "htdemucs_ft", "92cfc3b6.safetensors",
        "a241863551f30d01c42bd7b97da40839922ead3acb0f1fcab25682f55b4eeb59"),
    "htdemucs_ft_vocals": _demucs(
        "htdemucs_ft", "04573f0d.safetensors",
        "68854b0d7c2b3274723b5761f6fd9f5aec5f1bcd3f0de7c1669546fdb7871b7c"),
    "htdemucs": _demucs(
        "htdemucs", "955717e8.safetensors",
        "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"),
    "apollo": Artifact(
        "https://huggingface.co/JusperLee/Apollo/resolve/c68bd80fdd9c0d93d2f4a833cb154624f660a561/"
        "pytorch_model.bin", 66_541_845,
        "99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76",
        config_role="apollo", allow_omegaconf_config=True, **_APOLLO_TERMS),
})


def _config(repo, revision, path, size, digest, **terms):
    # §2.2's branch links are provenance only. Download the byte-identical
    # commit-pinned files, never floating main.
    base = f"https://raw.githubusercontent.com/{repo}"
    return Artifact(f"{base}/{revision}/{path}", size, digest,
                    source_url=f"{base}/main/{path}", **terms)


_MSST_REV = "dfb586a162cf498a7e2b16ae9bf14c58d8b5ec3e"
_DEMUCS_REV = "e976d93ecc3865e5757426930257e200846a520a"
_MSST_CONFIG = dict(
    repo="ZFTurbo/Music-Source-Separation-Training", revision=_MSST_REV,
    code_license="MIT", weights_license=_WAIVED_WEIGHTS, license_status="approved",
    attribution="Music Source Separation Training, Copyright (c) 2024 Roman Solovyev (ZFTurbo), MIT",
    license_evidence_url=f"https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/{_MSST_REV}/LICENSE",
)
_DEMUCS_CONFIG = dict(
    repo="facebookresearch/demucs", revision=_DEMUCS_REV,
    code_license="MIT", weights_license=_WAIVED_WEIGHTS, license_status="approved",
    attribution="Demucs, Copyright (c) Meta Platforms, Inc. and affiliates, MIT",
    license_evidence_url=f"https://github.com/facebookresearch/demucs/blob/{_DEMUCS_REV}/LICENSE",
)
RUNTIME_CONFIGS = MappingProxyType({
    "bs_roformer": _config(
        path="configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml", size=1_881,
        digest="42e5635ceab7287b83d9591c9880966f0b61cff26a0a40a29d236bacb32e5f2c", **_MSST_CONFIG),
    "mel_band_roformer": _config(
        path="configs/viperx/model_mel_band_roformer_ep_3005_sdr_11.4360.yaml", size=1_404,
        digest="4e0a24c9078b007caeea94efaad78ed4f29d4f44a80a6aefc4295bff09490314", **_MSST_CONFIG),
    "htdemucs_ft": _config(
        path="demucs/remote/htdemucs_ft.yaml", size=149,
        digest="69470b8c1bbd674437b51bc9fb491327a10ab0396b702c93389b9cf750016346", **_DEMUCS_CONFIG),
    "htdemucs": _config(
        path="demucs/remote/htdemucs.yaml", size=21,
        digest="239c445d0b14454d541ad8bd9bb271c9e536d267e8a4625208744cbb2e7bb66c", **_DEMUCS_CONFIG),
    "apollo": _config(
        "JusperLee/Apollo", "e84bcacc59d5455f05d86a5c97dd4aeb3c14dbb6", "configs/apollo.yaml", 2_078,
        "27a428650ede81dc77cefee56f196d4e9f8ab169fb481178eb282192ac98bf91", **_APOLLO_TERMS),
})


def check_license_policy(entry: Artifact, *, intended_scope: str = PRIVATE_SCOPE) -> None:
    """Require explicit approval, evidence and attribution independently of integrity."""
    if (entry.license_status != "approved" or entry.approved_scope != intended_scope
            or intended_scope != PRIVATE_SCOPE or entry.redistributable is not False
            or (entry.config_role not in (None, "apollo") and entry.owner_waiver is not True)
            or not isinstance(entry.license_evidence_url, str)
            or not entry.license_evidence_url.startswith("https://")
            or not isinstance(entry.attribution, str) or not entry.attribution.strip()):
        raise LicenseUnapproved("LICENSE_UNAPPROVED")


def _open_no_links(path, flags):
    # Path.parts is purely lexical: never resolve links or collapse '..'.
    path = Path(path)
    anchor = "/" if path.is_absolute() else "."
    parts = path.parts[1:] if path.is_absolute() else path.parts
    if not parts or ".." in parts:
        raise ValueError("invalid artifact path")
    with ExitStack() as directories:
        parent = None
        for component in (anchor, *parts[:-1]):
            parent = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            directories.callback(os.close, parent)
        # Nonblocking until fstat rejects FIFOs. open() owns the final fd.
        return os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)


def _verify_into(path: str | Path, entry: Artifact, snapshot: io.BytesIO | None) -> None:
    try:
        with open(os.fspath(path), "rb", opener=_open_no_links) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != entry.size_bytes:
                raise ValueError("expected a regular file of the pinned size")
            digest = hashlib.sha256()
            remaining = entry.size_bytes
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("truncated artifact")
                digest.update(chunk)
                if snapshot is not None:
                    snapshot.write(chunk)
                remaining -= len(chunk)
            if stream.read(1) or digest.hexdigest() != entry.sha256:
                raise ValueError("artifact grew or digest changed")
    except (OSError, ValueError) as exc:
        raise ModelHashMismatch("MODEL_HASH_MISMATCH") from exc


def verify_artifact(path: str | Path, entry: Artifact) -> None:
    """Preflight a regular file in bounded memory without retaining its bytes."""
    _verify_into(path, entry, None)


def _read_verified(path: str | Path, entry: Artifact) -> io.BytesIO:
    """Return only the bytes hashed on the original descriptor, never a path."""
    check_license_policy(entry)
    snapshot = io.BytesIO()
    _verify_into(path, entry, snapshot)
    snapshot.seek(0)
    return snapshot


def safe_load_yaml(path: str | Path, entry: Artifact):
    """Read a verified YAML config with the worker's optional PyYAML dependency."""
    snapshot = _read_verified(path, entry)
    import yaml

    if entry in (RUNTIME_CONFIGS.get("bs_roformer"), RUNTIME_CONFIGS.get("mel_band_roformer")):
        # ViperX marks two sequence fields as Python tuples. Keep SafeLoader's
        # constructor set untouched and restore only the typed MSST arguments.
        data = snapshot.getvalue().replace(b": !!python/tuple\n", b":\n")
        config = yaml.safe_load(io.BytesIO(data))
        for field in ("freqs_per_bands", "multi_stft_resolutions_window_sizes"):
            if field in config["model"]:
                config["model"][field] = tuple(config["model"][field])
        return config
    return yaml.safe_load(snapshot)


def safe_load_safetensors(path: str | Path, entry: Artifact) -> tuple[dict, dict]:
    """Read tensors and string metadata from the same verified, immutable bytes."""
    data = _read_verified(path, entry).getvalue()
    if entry.unsafe_global or not entry.filename.endswith(".safetensors"):
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT")
    from safetensors.torch import load

    # The in-memory loader validates the file but only returns tensors. The
    # first little-endian u64 gives the JSON header size, excluding itself.
    tensors = load(data)
    header_size = int.from_bytes(data[:8], "little")
    metadata = json.loads(data[8:8 + header_size]).get("__metadata__", {})
    return tensors, metadata


def _apollo_safe_globals(entry: Artifact):
    # The flag alone must never extend the loader for a different checkpoint.
    if entry != RUNTIME_MODELS.get("apollo"):
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT")
    try:
        import torch
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.dictconfig import DictConfig
        from omegaconf.listconfig import ListConfig
        from omegaconf.nodes import AnyNode

        safe_globals = torch.serialization.safe_globals
        version = torch.torch_version.TorchVersion  # infos.software_versions in apollo/data.pkl
    except (ImportError, AttributeError) as exc:
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT") from exc
    if not callable(safe_globals):
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT")
    # Also allow the three pure Python builtins used for legacy __builtin__
    # dict/list/long entries in apollo/data.pkl (zero executable code).
    return safe_globals([dict, list, int, defaultdict, Any, DictConfig, ListConfig,
                         ContainerMetadata, Metadata, AnyNode, version])


def safe_load_torch(path: str | Path, entry: Artifact, *, loader=None):
    """Load verified CPU weights with torch.load or an equivalent injected loader."""
    snapshot = _read_verified(path, entry)
    if entry.unsafe_global or entry.filename.endswith(".safetensors"):
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT")
    context = _apollo_safe_globals(entry) if entry.allow_omegaconf_config else nullcontext()
    if loader is None:
        import torch
        loader = torch.load
    try:
        with context:
            return loader(snapshot, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT") from exc
    except RuntimeError as exc:
        markers = ("unsupported global", "allowed global", "weights only", "weights_only")
        if not any(marker in str(exc).lower() for marker in markers):
            raise
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT") from exc


def verify_all_required(paths: Mapping[str, str | Path], role: str) -> None:
    """Preflight a model role and its config in a filename-to-local-path mapping."""
    model = RUNTIME_MODELS[role]
    for entry in (model, RUNTIME_CONFIGS[model.config_role]):
        check_license_policy(entry)
        try:
            path = paths[entry.filename]
        except KeyError as exc:
            raise ModelHashMismatch("MODEL_HASH_MISMATCH") from exc
        verify_artifact(path, entry)
    if model.unsafe_global:
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT")
