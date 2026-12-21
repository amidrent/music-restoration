"""Offline v6 model pins and pre-deserialization gates for the Colab worker.

Use only manifest entries, never metadata supplied by a download. Config grants
cover the YAML alone; their weights_license describes the paired checkpoint.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import pickle
import stat
from types import MappingProxyType
from typing import Literal, Mapping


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

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[1]


_ROFORMER_REPO = "https://huggingface.co/KitsuneX07/Music_Source_Sepetration_Models"
_ROFORMER_REV = "b7b7daa869684790fb1704a050f737fefc77e469"
_APOLLO_TERMS = dict(
    code_license="cc-by-sa-4.0", weights_license="cc-by-sa-4.0",
    attribution=APOLLO_ATTRIBUTION, license_evidence_url=_APOLLO_LICENSE,
    license_status="approved",
)


def _roformer(role, filename, size, digest):
    return Artifact(
        f"{_ROFORMER_REPO}/resolve/{_ROFORMER_REV}/vocal_models/{filename}", size, digest,
        code_license="MIT", weights_license="community-unknown", config_role=role,
        attribution="ViperX RoFormer weights via KitsuneX07; MSST / audio-separator (MIT code)",
        license_evidence_url=f"{_ROFORMER_REPO}/blob/{_ROFORMER_REV}/README.md",
        license_status="unresolved",  # The pinned model card declares license: unknown.
    )


@dataclass(frozen=True)
class DemucsCompatibilityEvidence:
    """Static observation on the SHA-256-verified archive, not a pickle load."""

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


def _demucs(role, filename, size, evidence: DemucsCompatibilityEvidence):
    # The author's scientific-only (#327) and personal/research (#384) statements
    # predate the v4 release. The MIT code license is not a v4 weights grant.
    return Artifact(
        f"https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/{filename}", size, evidence.sha256,
        code_license="MIT", weights_license="research-only-noncommercial", config_role=role,
        attribution="Hybrid Transformer Demucs v4 by Rouard, Massa and Défossez / Meta FAIR",
        license_evidence_url="https://github.com/facebookresearch/demucs/issues/384#issuecomment-1262197483",
        license_status="unresolved", unsafe_global=evidence.unsafe_global,
    )


RUNTIME_MODELS = MappingProxyType({
    "bs_roformer": _roformer(
        "bs_roformer", "model_bs_roformer_ep_317_sdr_12.9755.ckpt", 639_331_213,
        "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa"),
    "mel_band_roformer": _roformer(
        "mel_band_roformer", "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt", 1_007_816_988,
        "21b9d0958e35b8ebfbe2afe69bbd5444e5ffe2f5d80ae0d583b833d2f3c0d139"),
    "htdemucs_ft_drums": _demucs(
        "htdemucs_ft", "f7e0c4bc-ba3fe64a.th", 84_141_271, DEMUCS_COMPATIBILITY_EVIDENCE["htdemucs_ft_drums"]),
    "htdemucs_ft_bass": _demucs(
        "htdemucs_ft", "d12395a8-e57c48e6.th", 84_141_271, DEMUCS_COMPATIBILITY_EVIDENCE["htdemucs_ft_bass"]),
    "htdemucs_ft_other": _demucs(
        "htdemucs_ft", "92cfc3b6-ef3bcb9c.th", 84_141_271, DEMUCS_COMPATIBILITY_EVIDENCE["htdemucs_ft_other"]),
    "htdemucs_ft_vocals": _demucs(
        "htdemucs_ft", "04573f0d-f3cf25b2.th", 84_141_271, DEMUCS_COMPATIBILITY_EVIDENCE["htdemucs_ft_vocals"]),
    "htdemucs": _demucs(
        "htdemucs", "955717e8-8726e21a.th", 84_141_911, DEMUCS_COMPATIBILITY_EVIDENCE["htdemucs"]),
    "apollo": Artifact(
        "https://huggingface.co/JusperLee/Apollo/resolve/c68bd80fdd9c0d93d2f4a833cb154624f660a561/"
        "pytorch_model.bin", 66_541_845,
        "99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76",
        config_role="apollo", **_APOLLO_TERMS),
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
    code_license="MIT", weights_license="community-unknown", license_status="approved",
    attribution="Music Source Separation Training, Copyright (c) 2024 Roman Solovyev (ZFTurbo), MIT",
    license_evidence_url=f"https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/{_MSST_REV}/LICENSE",
)
_DEMUCS_CONFIG = dict(
    repo="facebookresearch/demucs", revision=_DEMUCS_REV,
    code_license="MIT", weights_license="research-only-noncommercial", license_status="approved",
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

    return yaml.safe_load(snapshot)


def safe_load_torch(path: str | Path, entry: Artifact, *, loader=None):
    """Load verified CPU weights with torch.load or an equivalent injected loader."""
    snapshot = _read_verified(path, entry)
    if entry.unsafe_global:
        raise UnsafeCheckpointFormat("UNSAFE_CHECKPOINT_FORMAT")
    if loader is None:
        import torch
        loader = torch.load
    try:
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
