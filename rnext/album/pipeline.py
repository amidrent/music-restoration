"""The six album stages, with per-edition, per-track and per-destination checkpoints."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
import secrets
import shutil

import numpy as np

from rnext import cue
from rnext.album import delivery, masters, metadata, peaks, quality, report, sources
from rnext.album.blocks import checkpoint_solver
from rnext.album.critic import MAX_USD_MICRO, NativeCritic, OfflineCritic
from rnext.album.gpu import recover_interrupted, run_neural
from rnext.album.pcm import write_flac24
from rnext.album.store import STAGES, State, exclusive, fingerprint, inventory
from rnext.cloud.metrics import sha256_file
from rnext.dsp.mastering import DEFAULT_ITERATIONS, EXTENDED_ITERATIONS
from rnext.dsp.rust_backend import use_backend

DISCOVER, DIAGNOSE, RESTORE, QA, TAG, PUBLISH = STAGES


class FidelityError(quality.SafetyError):
    """Final tagged audio failed the independent anti-hallucination gate."""


class MetadataRequired(ValueError):
    """The caller requested verified metadata and coverage is incomplete."""


@dataclass(frozen=True)
class Request:
    """Fully resolved user settings. No credentials are stored with a job."""
    name: str
    dest: str
    sources: tuple[str, ...] = ()
    library: str | None = None
    offline: bool = False
    tracker: bool = False
    drive: bool = True
    phone: str | None = None
    usd_micro: int = MAX_USD_MICRO
    cu_micro: int = 0
    allow_clean_trim: bool = False
    require_metadata: bool = False
    version: int = 4
    extended_declip: bool = False
    backend: str = "rust"
    auto: bool = False
    enable_colab: bool = False

    def __post_init__(self):
        if not self.name.strip() or self.version != 4:
            raise ValueError("empty name or unsupported pipeline version")
        if self.offline and (self.tracker or self.cu_micro or self.phone is not None):
            raise ValueError("offline mode does not use tracker, Colab or ADB")
        if self.backend not in ("rust", "python"):
            raise ValueError("unknown DSP backend")
        if type(self.auto) is not bool or type(self.enable_colab) is not bool:
            raise ValueError("invalid album mode")
        if type(self.extended_declip) is not bool:
            raise ValueError("invalid declipping schedule")
        for value, limit in ((self.usd_micro, MAX_USD_MICRO), (self.cu_micro, 10000000)):
            if type(value) is not int or not 0 <= value <= limit:
                raise ValueError("invalid spend limit")

    def saved_config(self):
        """Keep every existing default job ID, including its listening ledger."""
        config = asdict(self)
        for field in ("extended_declip", "auto", "enable_colab"):
            if not config[field]:
                del config[field]
        if self.backend == "rust":
            del config["backend"]
        return config


def _split(path, tracks, dest):
    """Image+CUE splitting keeps INDEX 00 audio with the preceding track."""
    if len(tracks) < 2:
        raise ValueError("expected a multi-track CUE image")
    x, rate = quality.decode(path)
    bounds = cue.track_bounds(tracks, len(x), rate)
    if any(a < 0 or a >= b or b > len(x) for a, b in bounds):
        raise ValueError("invalid CUE indices")
    entries = []
    for i, ((start, end), track) in enumerate(zip(bounds, tracks), 1):
        start = start if i > 1 else 0
        name = f"{i:03d}.flac"
        write_flac24(dest / name, x[start:end], rate)
        pcm, decoded_rate = quality.decode(dest / name)
        if decoded_rate != rate or not np.array_equal(pcm, x[start:end]):
            raise ValueError("CUE split changed source samples")
        entries.append({"name": name, "title": track["title"], "performer": track["performer"],
                        "start": start, "end": end})
    return {"entries": entries}


def _expand_images(state, job, chosen, formats):
    """Split an image per numbered disc without following any paths supplied by the CUE."""
    paths = [Path(p) for p in chosen["tracks"]]
    items = []
    for i, (path, fmt) in enumerate(zip(paths, formats, strict=True)):
        source_hash = chosen["hashes"][str(path)]
        parts = []
        if sum(t.parent == path.parent for t in paths) == 1:
            sheets = [p for p in path.parent.iterdir() if p.is_file() and p.suffix.lower() == ".cue"
                      and str(p) in chosen["hashes"]]
            for sheet in sorted(sheets):
                text = sources.text_file(sheet)
                if len(re.findall(r"^\s*TRACK\s+\d+\s+AUDIO", text, re.I | re.M)) < 2:
                    continue
                if len(re.findall(r"^\s*FILE\s+", text, re.I | re.M)) > 1:
                    raise ValueError("multi-file CUE cannot be applied to a single image")
                tracks = cue.parse_cue_text(text, strict=True)
                if parts and tracks != parts:
                    raise ValueError("ambiguous CUE sheets")
                parts = tracks
        common = {"bits": fmt["bps"] or 24, "origin": path}
        if parts:
            split = state.step(job, DISCOVER, f"cue-{i+1}", [source_hash, parts],
                               lambda out: _split(path, parts, out))
            for entry in split.data["entries"]:
                file = entry["name"]
                items.append({**common, "source": split.path / file, "sha256": split.files[file],
                              "cue_title": entry["title"], "cue_artist": entry["performer"]})
        else:
            items.append({**common, "source": path, "sha256": source_hash,
                          "cue_title": None, "cue_artist": None})
    return [dict(item, id=f"{i:03d}") for i, item in enumerate(items, 1)]


def _locate(state, job, request, drive_client=None):
    roots = [Path(p) for p in request.sources]
    if not roots:
        roots = sources.local_editions(request.name, Path(request.library) if request.library else None,
                                       exclude=Path(request.dest))
    acquisition = {"origin": "local"}
    if not roots:
        if request.offline:
            raise FileNotFoundError("album absent from local inbox")
        acquired = state.step(job, DISCOVER, "acquire", request.name, lambda _: sources.acquire(
            request.name, drive_client=drive_client if request.drive else None, tracker=request.tracker))
        acquisition = acquired.data
        if acquisition["origin"] == "drive":
            if acquisition.get("manifest"):
                acquired = state.step(job, DISCOVER, "drive-intake", acquisition, lambda out:
                    drive_client.pull(acquisition["label"], acquisition["manifest"], out / "album"),
                    resume_transfer=True)
            roots = [acquired.path / acquisition["relative"]]
    descriptions, rows = [], []

    def measure(root):
        if not root.is_absolute():
            raise ValueError("sources must be absolute")
        for directory, paths in sources.editions(root):
            if root.is_dir() and (Path(request.dest).resolve().is_relative_to(root.resolve())
                                  or state.root.is_relative_to(root.resolve())):
                raise ValueError("use destination and working directories outside the source")
            description = sources.describe_source(directory, paths)
            descriptions.append(description)
            # Supplier evidence affects ranking. Adding missing art or lyrics
            # must never remeasure the audio or repeat a tracker search.
            evidence = {p: sha for p, sha in description["hashes"].items()
                        if Path(p).suffix.lower() in sources.AUDIO | {".html", ".log"}}
            inputs = {**description, "hashes": evidence}
            stage = state.step(job, DISCOVER, f"edition-{len(descriptions)}", inputs,
                               lambda _: sources.rank_edition(inputs))
            rows.append(stage.data)

    for root in roots:
        measure(root)
    if acquisition["origin"] == "tracker":
        # A forum post cannot establish the ancestry of the decoded audio.
        # Try the next ranked topic only when the downloaded release fails.
        for topic in acquisition["ranked"]:
            unit = "topic-" + topic["topic"]
            album = state.step(job, DISCOVER, unit, topic["topic"],
                               lambda out: sources.fetch_topic(topic["topic"], out), resume_transfer=True)
            measure(album.path / album.data["relative"])
            if any(row["eligible"] for row in rows):
                acquisition = {**acquisition, "chosen": topic}
                break
    choice = state.step(job, DISCOVER, "select", rows,
                        lambda _: {"index": sources.choose(rows)})
    chosen = descriptions[choice.data["index"]]
    state.pin(job, "selected audio", [[p, chosen["hashes"][p]] for p in chosen["tracks"]])
    root = Path(chosen["root"])
    items = _expand_images(state, job, chosen, rows[choice.data["index"]]["tracks"])
    state.pin(job, "expanded track order", [t["sha256"] for t in items])
    audit = {"origin": acquisition["origin"], "selected": choice.data["index"], "editions": rows}
    label = acquisition.get("label")
    if not label:
        intake = next((p for p in roots if root.is_relative_to(p)), root)
        if sources.matches(intake.name, request.name):
            label = intake.name
            if (request.library and intake.parent.parent == Path(request.library)
                    and not sources.identity(label)[0]):
                label = f"{intake.parent.name} - {label}"
    if label and not sources.identity(request.name)[0]:
        audit["artist_hint"] = sources.identity(label)[0]
    if "chosen" in acquisition:
        audit["topic"] = acquisition["chosen"]["topic"]
        audit["topic_rankings"] = acquisition["ranked"]
    return root, items, audit, chosen


def _gpu_batch(state, job, tracks, cap, work):
    """Transfer only affected PCM under anonymous names, never metadata or clean tracks."""
    stage = work / "input"
    stage.mkdir()
    for track in tracks:
        x, rate = quality.decode(track["source"])
        write_flac24(stage / (track["id"] + ".flac"), x, rate)
    try:
        return run_neural(state, job, stage, work / "output", cap)
    finally:
        shutil.rmtree(stage)


def _tag_one(item, release, total, plan, catalog, out):
    source = item["source"]
    target = out / (item["id"] + ".flac")
    choice = item["qa"].data
    proposal = item["proposal"].path
    diagnosis = item["diagnosis"].data
    track_plan = (plan if choice["accepted"] or item.get("approved") is not None or "identity_gain_db" not in plan
                  else {**plan, "gain_db": plan["identity_gain_db"]})
    if plan.get("exact_qa") and choice["accepted"]:
        # A full-track tool candidate is already a lossless, peak-controlled master.
        shutil.copyfile(item["approved"], target)
    else:
        quality.render(source, choice, proposal, track_plan, target)
    disc = re.fullmatch(r"(?:cd|disc|disk)[ _.-]*(\d+)", item["origin"].parent.name, re.I)
    tags = metadata.tag(source, target, release, int(item["id"]), total,
                        diagnosis["frames"] / diagnosis["sample_rate"], catalog,
                        cue_title=item["cue_title"], cue_artist=item["cue_artist"],
                        disc=int(disc[1]) if disc else None, sidecars=item["sidecars"])
    try:
        qc = quality.verify(source, target, diagnosis, choice, proposal, track_plan)
    except quality.SafetyError as exc:
        raise quality.SafetyError(f"track {item['id']}: {exc}") from exc
    return {**tags, "qc": qc, "filename": target.name}


def verify_apollo_tags(path, source_sha256):
    """Read single-valued Vorbis comments independently of the worker receipt and file hash."""
    from mutagen import MutagenError
    from mutagen.flac import FLAC
    from rnext.cloud.v6_worker import apollo_tags

    try:
        audio = FLAC(path)
    except (OSError, MutagenError) as exc:
        raise quality.SafetyError('unreadable Apollo FLAC') from exc
    if audio.info.bits_per_sample != 24 or 'MR_SYNTHESIZED_HF' in audio:
        raise quality.SafetyError('expected a distinct PCM24 Apollo companion')
    for name, value in apollo_tags(source_sha256).items():
        if audio.get(name) != [value]:
            raise quality.SafetyError(f'missing or conflicting Apollo Vorbis tag: {name}')


def _copy_preview(preview, package):
    directory = package / 'previews'
    directory.mkdir(exist_ok=True)
    for role, path in preview['preview_artifacts'].items():
        target = directory / Path(path).name
        with Path(path).open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        if sha256_file(target) != preview['preview_sha256'][role]:
            raise quality.SafetyError('preview changed during assembly')
        if role == 'derivative_flac' and preview.get('preview_kind') == 'apollo_rescue':
            verify_apollo_tags(target, preview['source_sha256'])


def _write_report(package, summary):
    (package / 'report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + '\n', encoding='utf-8')
    report.html_report(summary, package / 'report.html')
    hashes = inventory(package)
    (package / 'SHA256SUMS').write_text(''.join(f'{sha}  {path}\n' for path, sha in hashes.items()),
                                         encoding='utf-8')
    return len(hashes) + 1


def _assemble(tracks, release, summary, out):
    """Never put keys, secrets, source paths or working files into the public tree."""
    package = out / "release"
    package.mkdir()
    cover = release.data["cover"]
    if cover:
        shutil.copyfile(release.path / cover["file"], package / cover["file"])
    answers = {}
    for track in tracks:
        number = track["id"]
        name = number + " - " + delivery.component(track["tagged"].data["title"])
        tagged = track["tagged"]
        for filename, digest in tagged.files.items():
            file = tagged.path / filename
            if file.is_symlink() or filename not in (number + ".flac", number + ".lrc"):
                raise quality.SafetyError(f"track {number}: unexpected tagged artifact")
            target = package / (name + file.suffix)
            shutil.copyfile(file, target)
            if sha256_file(target) != digest:
                raise quality.SafetyError(f"track {number}: tagged file SHA-256 changed during assembly")
        for kind in ('preview', 'apollo'):
            if preview := track.get(kind):
                _copy_preview(preview, package)
        materials = track["view"].path
        shutil.copytree(materials / "public", package / "listening" / number)
        if (materials / "answer.json").exists():
            answers[number] = json.loads((materials / "answer.json").read_text())
    (out / "abx-key.json").write_text(json.dumps(answers, indent=2) + "\n")
    return {"files": _write_report(package, summary), "abx_trials": len(answers)}


def _publish(state, job, request, bundle, drive_client, phone_client):
    package = bundle.path / "release"
    hashes = {name[8:]: value for name, value in bundle.files.items() if name.startswith("release/")}
    dest = Path(request.dest)
    local = state.step(job, PUBLISH, "local", hashes,
                       lambda _: delivery.local_copy(package, dest, hashes),
                       valid=lambda _: delivery.same_tree(dest, hashes))
    receipts = {"local": local.data}
    if request.drive and not request.offline:
        remote = drive_client or delivery.Drive()
        state.pin(job, "Drive destination", remote.base)
        receipt = state.step(job, PUBLISH, "drive", hashes,
                             lambda _: remote.publish(dest, request.name, hashes),
                             valid=lambda a: remote.existing(dest, a.data["uri"], hashes))
        receipts["drive"] = receipt.data
    if request.phone is not None:
        phone = phone_client or delivery.Phone(request.phone or None)
        state.pin(job, "ADB device", phone.serial)
        # If MediaStore removed an entire album, a verified re-publication
        # needs new scans even when every byte matches the previous release.
        def publish_phone(_):
            return {**phone.publish(dest, request.name, hashes), "generation": secrets.token_hex(8)}

        receipt = state.step(job, PUBLISH, "phone", [hashes, phone.serial],
                             publish_phone,
                             valid=lambda a: phone.existing(a.data["directory"], hashes))
        scans = []
        for index, name in enumerate(sorted(hashes)):
            if "/" in name or not name.endswith(".flac"):
                continue
            path = receipt.data["directory"] + "/" + name
            scan = state.step(job, PUBLISH, f"rescan-{index}", [receipt.digest, phone.serial, path],
                              lambda _: phone.rescan(path))
            scans.append(scan.data)
        receipts["phone"] = {**receipt.data, "scans": scans}
    return receipts


def finalize_companions(state, job, request, tracks, *, tool_ledger, before_publish, publish):
    """An isolated MP3 release path: no tagging, master, listening pack or private ABX answer."""
    ledger, scope = tool_ledger
    records = [t['agent_record'] for t in tracks]
    summary = dict(schema='mr-album/v6', companion_only=True, job=job, job_id=scope, album=request.name,
                   tracks=records, spend_or_reserved_micro={c: ledger.spent(scope, c) for c in ('CU', 'USD')})

    def assemble(out):
        package = out / 'release'
        package.mkdir()
        for track in tracks:
            _copy_preview(track['apollo'], package)
        return {'files': _write_report(package, summary)}

    bundle = state.step(job, PUBLISH, 'bundle', summary, assemble)
    allowed = {'release/report.json', 'release/report.html', 'release/SHA256SUMS'}
    for row in records:
        for role, path in row['preview_artifacts'].items():
            name = 'release/' + path
            if bundle.files.get(name) != row['preview_sha256'][role]:
                raise quality.SafetyError('unverified Apollo release artifact')
            allowed.add(name)
    if set(bundle.files) != allowed:
        raise quality.SafetyError('unexpected file in companion-only release')
    before_publish()
    receipts = _publish(state, job, request, bundle, None, None) if publish else {}
    directory = Path(request.dest) if publish else bundle.path / 'release'
    result = dict(job=job, job_id=scope, published=publish, companion_only=True, tracks=len(tracks),
                  processed=0, companions=len(records), report=str(directory / 'report.html'),
                  report_json=str(directory / 'report.json'), delivery=receipts,
                  spend_or_reserved_micro=summary['spend_or_reserved_micro'],
                  exposure_micro={c: ledger.exposure(scope, c) for c in ('CU', 'USD')})
    state.finish(job, result)
    return result


def _track_record(track):
    decision = track["qa"].data
    proposal = track["proposal"].data
    return {"track": track["id"], "source_sha256": track["sha256"], "accepted": decision["accepted"],
            "diagnosis": track["diagnosis"].data, "proposal": proposal,
            "reason": proposal.get("reason") if not decision["accepted"] else None,
            "critic": {k: v for k, v in decision.items() if k not in ('excerpt', 'second_critic')},
            **({'second_critic': decision['second_critic']} if 'second_critic' in decision else {}),
            **{k: v for k, v in track["tagged"].data.items() if k != "filename"},
            "listening": track["view"].data, **track.get("agent_record", {})}


def process(state: State, request: Request, *, critic=None, catalog=None, drive_client=None,
            phone_client=None, progress=None, retry_failed=False):
    """Run or resume one immutable request. Dependency keys include every upstream decision."""
    notify = progress or (lambda stage, job: None)
    dest = Path(request.dest)
    if not dest.is_absolute() or state.root.is_relative_to(dest.resolve()):
        raise ValueError("use an absolute delivery directory separate from private state")
    # Different options create different job IDs and budgets. Serialize jobs
    # competing for the same local destination before either can spend.
    lock = state.root / ("dest-" + fingerprint(str(dest.resolve())) + ".lock")
    schedule = "v5_tuned" if request.auto and request.backend == "rust" else "v4_default"
    with (use_backend(request.backend, schedule=schedule), exclusive(lock),
          state.run(request.saved_config()) as job):
        notify(DISCOVER, job)
        if request.cu_micro:
            recover_interrupted()
        previous = state.recorded_bundle(job)
        if dest.exists() or dest.is_symlink():
            report_file = dest / "report.json"
            if (not previous or dest.is_symlink() or report_file.is_symlink() or not report_file.is_file()
                    or sha256_file(report_file) != previous.files.get("release/report.json")):
                raise FileExistsError(f"refusing to overwrite different release at {dest}")
        if request.drive and not request.offline:
            drive_client = drive_client or delivery.Drive()
            drive_client.account()
            state.pin(job, "Drive destination", drive_client.base)
            if not previous:
                drive_client.require_vacant(request.name)
        if request.phone is not None:
            phone_client = phone_client or delivery.Phone(request.phone or None)
            state.pin(job, "ADB device", phone_client.serial)
            if not previous:
                phone_client.require_vacant(request.name)
        root, tracks, ranking, selected = _locate(state, job, request, drive_client)
        notify(DIAGNOSE, job)
        for t in tracks:
            t["diagnosis"] = state.step(job, DIAGNOSE, t["id"], [t["sha256"], t["bits"]],
                                         lambda out: quality.diagnose(t["source"], t["bits"], out))
        notify(RESTORE, job)
        damaged = [t for t in tracks if t["diagnosis"].data["evidence"] == "hard_clip"]
        gpu = None
        if damaged and request.cu_micro:
            gpu = state.step(job, RESTORE, "gpu", [t["sha256"] for t in damaged],
                             lambda out: _gpu_batch(state, job, damaged, request.cu_micro, out))
        protect = any(t["diagnosis"].data["evidence"] == "preserve" for t in tracks)
        for i, t in enumerate(tracks):
            gpu_data = None
            if gpu and gpu.data["status"] == "gpu":
                row = gpu.data["tracks"].get(t["id"] + ".flac")
                if row:
                    gpu_data = (gpu.path / "output" / row["output_name"], row, gpu.data["gain_db"])
            deps = [t["sha256"], t["diagnosis"].digest, gpu.digest if gpu_data else None,
                    i > 0, i+1 < len(tracks), protect]
            t["proposal"] = state.step(job, RESTORE, t["id"], deps, lambda out: quality.tune(
                t["source"], t["diagnosis"], out, left=i > 0, right=i+1 < len(tracks),
                preserve_gain=protect and not request.allow_clean_trim, gpu=gpu_data,
                iterations=EXTENDED_ITERATIONS if request.extended_declip else DEFAULT_ITERATIONS,
                execute=checkpoint_solver(state, job, t["id"])))
        notify(QA, job)
        if critic is None:
            critic = OfflineCritic() if request.offline else NativeCritic(
                state, job, request.usd_micro, retry_failed=retry_failed and previous is None)

        def terminal(decision):
            return request.offline or decision["status"] in {
                "native", "no_candidate", "identical_excerpts", "unmatchable"}

        def adjudicate(track, out):
            decision = quality.listen(track["source"], track["id"], track["proposal"], critic, out)
            if not terminal(decision):
                raise RuntimeError(f"Audio QA stopped ({decision['status']}) for {job}. "
                                   "Check provider and remaining budget before mr resume.")
            return decision

        for t in tracks:
            t["qa"] = state.step(job, QA, t["id"], [t["sha256"], t["proposal"].digest],
                                  lambda out: adjudicate(t, out),
                                  valid=lambda saved: terminal(saved.data))
        choices = [[t["sha256"], t["qa"].digest, t["proposal"].digest] for t in tracks]
        # A v4 ledger can resume under Rust, but its three-meter headroom
        # checkpoint must not bypass the additional native grids.
        policy = peaks.RUST_POLICY if request.backend == "rust" else peaks.POLICY
        plan = state.step(job, QA, "headroom", [choices, policy], lambda _: {
            **quality.plan_album(tracks, allow_clean_trim=request.allow_clean_trim),
            "peak_policy": policy}).data
        for t in tracks:
            if t["id"] in plan.get("reverted", ()):
                # Preserve the paid or mock decision in its original checkpoint.
                decision = t["qa"].data
                t["qa"] = replace(t["qa"], data={**decision, "accepted": False,
                                  "listening_status": decision["status"], "status": "album_headroom_fallback"})
        return finalize_album(state, job, request, tracks, choices, plan, root, ranking, selected,
                              catalog=catalog, gpu=gpu, notify=notify, drive_client=drive_client,
                              phone_client=phone_client)


def finalize_album(state, job, request, tracks, choices, plan, root, ranking, selected, *,
                   catalog=None, gpu=None, notify=None, drive_client=None, phone_client=None,
                   tool_ledger=None, before_publish=None, publish=True):
    """Tag, reopen, verify, report and optionally publish the adjudicated album in source order."""
    ledger, scope = tool_ledger or (state, job)
    if notify:
        notify(TAG, job)
    catalog = catalog or metadata.Catalog(request.offline)
    artist, title = sources.identity(request.name)
    artist = artist or ranking.get("artist_hint", "")
    # Explicit artist and title are already part of the immutable request.
    album_files = {p: sha for p, sha in selected["hashes"].items()
                   if Path(p).suffix.casefold() != ".lrc"}
    release_deps = [{**selected, "hashes": album_files}, len(tracks)]
    if ranking.get("artist_hint"):
        release_deps.append(artist)
    release = state.step(job, TAG, "release", release_deps, lambda out: catalog.album(
        root, [t["origin"] for t in tracks], artist, title, out),
        valid=lambda a: not request.require_metadata or bool(a.data["cover"]))
    if request.require_metadata and not release.data["cover"]:
        raise MetadataRequired("verified artwork of at least 1000 x 1000 missing")
    for t, choice in zip(tracks, choices, strict=True):
        t["sidecars"] = metadata.lyric_files(t["source"], map(Path, selected["hashes"]),
                                             origin=t["origin"], cue_title=t["cue_title"])
        lyrics = {str(p): selected["hashes"][str(p)] for p in t["sidecars"]}
        tag_inputs = [release.digest, choice, plan, str(t["origin"]), t["cue_title"],
                      t["cue_artist"], lyrics]
        t["tagged"] = state.step(job, TAG, t["id"], tag_inputs,
                                 lambda out: _tag_one(t, release, len(tracks), plan, catalog, out),
                                 valid=lambda a: not request.require_metadata or a.data["synced"]
                                 or a.data["lyrics_source"] == "instrumental")
        data = t["tagged"].data
        if request.require_metadata and not data["synced"] and data["lyrics_source"] != "instrumental":
            raise MetadataRequired(f"synced lyrics missing for track {t['id']}")
        t["master"] = t["tagged"].path / data["filename"]
        if gate := t.get('agent_record', {}).get('anti_hallucination'):
            from rnext.dsp.anti_hallucination import verify_file_pair
            cutoff = t['diagnosis'].data['transcode_screen']['cutoff_hz']
            final = verify_file_pair(t['source'], t['master'], mode='stem', cutoff_hz=cutoff,
                                     identity=gate['skipped_identity'])
            if final['passed'] is not True:
                raise FidelityError(f"track {t['id']}: tagged delivery failed the fidelity gate")
        t["view"] = state.step(job, TAG, "view-" + t["id"], [t["sha256"], t["tagged"].digest],
                               lambda out: report.listening_material(
                                   t["source"], t["master"], t["qa"].data["accepted"], out))
    boundaries = state.step(job, TAG, "boundaries", [t["tagged"].digest for t in tracks],
                            lambda _: {"seams": quality.verify_boundaries(
                                tracks, [t["master"] for t in tracks], plan)}).data["seams"]
    records = [_track_record(t) for t in tracks]
    shifts = [r["qc"]["loudness_change_lu"] for r in records]
    arc = max(shifts) - min(shifts)
    if not np.isfinite(arc) or arc > quality.MAX_ARC_LU:
        raise quality.SafetyError(f"inter-track loudness arc changed: arc_drift_lu={arc}")
    delivered_shifts = [
        r["qc"]["lufs"] - r["diagnosis"]["lufs_i"]
        for r in records
        if r["qc"].get("lufs") is not None and r["diagnosis"].get("lufs_i") is not None
    ]
    delivered_arc = (max(delivered_shifts) - min(delivered_shifts)) if delivered_shifts else 0.
    # A sealed tool job cannot authorize reads from an adjacent masters/ directory.
    comparisons = [] if tool_ledger else masters.evaluate(state, job, root, tracks)
    summary = {"schema": "mr-album/v5" if tool_ledger else "mr-album/v4", "job": job,
               "release": release.data, "ranking": ranking,
               "album_gain_db": plan["gain_db"],
               **({"identity_gain_db": plan["identity_gain_db"]} if "identity_gain_db" in plan else {}),
               "boundaries": boundaries,
               "new_edge_clicks": sum(b["new_click"] for b in boundaries),
               "max_tp_dbtp": max([r["qc"]["tp_dbtp"] for r in records] + [s["tp_dbtp"] for s in boundaries]),
               "arc_drift_lu": arc, "delivered_arc_drift_lu": delivered_arc, "tracks": records, "gpu": gpu.data if gpu else {"status": "disabled"},
               "spend_or_reserved_micro": {c: ledger.spent(scope, c) for c in ("CU", "USD")}}
    if tool_ledger:
        summary["job_id"] = scope
        if any({'anti_hallucination', 'apollo_rescue', 'second_critic'} & r.keys() for r in records):
            summary['schema'] = 'mr-album/v6'
        if ledger.answers(scope, 'CU'):
            summary['gpu'] = {'status': 'gpu'}
    if comparisons:
        summary["independent_masters"] = comparisons
    if notify:
        notify(PUBLISH, job)
    bundle = state.step(job, PUBLISH, "bundle", [summary, [t["view"].digest for t in tracks]],
                        lambda out: _assemble(tracks, release, summary, out))
    # Recheck pins immediately before publication, including local sidecars.
    if before_publish:
        before_publish()
    if any(sha256_file(p) != digest for p, digest in selected["hashes"].items()):
        raise ValueError("selected source changed during mastering")
    receipts = _publish(state, job, request, bundle, drive_client, phone_client) if publish else {}
    directory = Path(request.dest) if publish else bundle.path / "release"
    result = {"job": job, "tracks": len(tracks), "processed": sum(r["accepted"] for r in records),
              "origin": ranking["origin"], "selected_edition": ranking["editions"][ranking["selected"]]["edition"],
              "critic_status": dict(Counter(r["critic"]["status"] for r in records)),
              "new_edge_clicks": summary["new_edge_clicks"], "album_gain_db": plan["gain_db"],
              "gpu": summary["gpu"]["status"],
              "vetoes": [r["track"] for r in records if not r["accepted"]
                         and r["proposal"]["status"] == "processed_candidate"],
              "report": str(directory / "report.html"),
              "abx_key": str(bundle.path / "abx-key.json"), "delivery": receipts,
              "cover": release.data["cover"], "synced": sum(r["synced"] for r in records),
              "max_tp_dbtp": summary["max_tp_dbtp"], "arc_drift_lu": arc,
              "spend_or_reserved_micro": summary["spend_or_reserved_micro"],
              "exposure_micro": {c: ledger.exposure(scope, c) for c in ("CU", "USD")}}
    if tool_ledger:
        result.update(job_id=scope, published=publish, report_json=str(directory / "report.json"),
                      abx_work_dir=str(state.root))
    if bundle.data["abx_trials"]:
        result["blind_report"] = Path(result["report"]).as_uri() + "#blind"
    state.finish(job, result)
    return result
