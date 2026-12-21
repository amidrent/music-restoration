"""Offline album report and anonymous level-matched ABX listening fixtures."""
from __future__ import annotations

import base64
import hashlib
from html import escape
import json
from pathlib import Path
import secrets
import struct

import numpy as np
from scipy.signal import stft

from rnext.album.critic import worst_delta_pair
from rnext.album.quality import decode
from rnext.cloud.metrics import sha256_file

BG = "#101922"
INK = "#d6e1e8"


def spectrogram(original, delivered, rate, path):
    """Compare both channels on one dB scale, avoiding cancellation in inverted stereo."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    fig = Figure(figsize=(10.8, 4.15), dpi=130, facecolor=BG)
    axes = fig.subplots(2, 1, sharex=True)
    size = min(2048, len(original))
    for ax, samples, label in zip(axes, (original, delivered), ("Source", "Delivery")):
        freq, times, z = stft(samples.T, rate, nperseg=size, noverlap=size*3//4)
        db = 10*np.log10(np.maximum(1e-12, np.mean(abs(z)**2, axis=0)))
        ax.imshow(db, origin="lower", aspect="auto", interpolation="nearest",
                  extent=[0, max(times[-1], 1/rate), 0, freq[-1]/1000],
                  cmap="magma", vmin=-95, vmax=-12)
        ax.set_ylabel("kHz", color=INK, fontsize=9)
        ax.tick_params(colors=INK, labelsize=8, length=2)
        ax.spines[:].set_visible(False)
        ax.text(.014, .83, label, color="white", transform=ax.transAxes, size=9,
                bbox=dict(facecolor=BG, edgecolor="none", alpha=.88, pad=3))
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    fig.subplots_adjust(left=.07, right=.99, top=.99, bottom=.09, hspace=.08)
    fig.savefig(path, facecolor=BG)


def listening_material(source, master, changed, dest):
    """Render up to 15 seconds from actual output. Keep the answer outside the release."""
    x, sr = decode(source)
    y, _ = decode(master)
    pack = dest / "public"
    pack.mkdir()
    start = 0
    info = None
    if changed:
        pair = worst_delta_pair(x, y, sr)
        info = pair.info
        start = round(info["start_seconds"]*sr)
        flip = secrets.randbits(1)
        samples = (pair.b, pair.a) if flip else (pair.a, pair.b)
        answer = secrets.randbits(1)
        for letter, data in zip("ABX", (*samples, samples[answer])):
            # An ignored RIFF chunk gives each file an independent checksum,
            # so SHA256SUMS does not disclose X. Decoded PCM remains identical.
            pad = b"JUNK" + struct.pack("<I", 16) + secrets.token_bytes(16)
            size = struct.pack("<I", len(data) + len(pad) - 8)
            (pack / (letter + ".wav")).write_bytes(data[:4] + size + data[8:] + pad)
        private = {"source": "AB"[flip], "X": "AB"[answer]}
        (dest / "answer.json").write_text(json.dumps(private) + "\n")
    sl = slice(start, start + 15*sr)
    spectrogram(x[sl], y[sl], sr, pack / "spectrum.png")
    # Do not disclose original/candidate hashes or individual levels in the blind pack.
    return {"start_s": start / sr, "seconds": len(x[sl])/sr, "abx": changed,
            "level_difference_db": abs(info["levels_db"][0]-info["levels_db"][1]) if info else None}


STYLE = """
:root{color-scheme:dark;--paper:#101922;--ink:#edf3f6;--sub:#a6b9c5;--teal:#81e1cb}
*{box-sizing:border-box}body{margin:0;background:var(--paper);font:16px/1.55 system-ui,sans-serif;color:var(--ink)}
main{max-width:1080px;margin:auto;padding:clamp(20px,5vw,70px)}
header{display:flex;align-items:center;justify-content:space-between;gap:24px}
header img{width:24%;max-width:200px;aspect-ratio:1;object-fit:cover;border-radius:6px}
h1{font:normal clamp(32px,5vw,64px)/1.08 Georgia,serif;letter-spacing:-.04em;margin:.2em 0}
h2{font-size:24px;line-height:1.3;letter-spacing:-.025em;margin:.6em 0}
small,.kicker{font-weight:600;font-size:12px;text-transform:uppercase;color:var(--teal);letter-spacing:.13em}
p,figcaption{color:var(--sub);margin:.55em 0}section{border-top:1px solid #324655;margin-top:36px;padding-top:24px}
strong{color:var(--ink)}figure{margin:18px 0}figure img{display:block;width:100%}
figcaption{font-size:13px}dl{display:flex;flex-wrap:wrap;gap:12px 36px;margin:20px 0}
dd{margin:0;font:500 22px/1.5 ui-monospace,monospace;font-variant-numeric:tabular-nums}
dt{font-size:13px;color:var(--sub)}.comparison{display:grid;gap:10px;grid-template-columns:repeat(3,1fr)}
audio{width:100%;margin:6px 0;height:42px}a{color:var(--teal)}.number{color:var(--teal);font-weight:400;margin-right:12px}
audio[data-active]{outline:2px solid var(--teal);outline-offset:3px;border-radius:30px}
details{color:var(--sub);font-size:14px}summary{cursor:pointer;color:var(--teal)}
summary:focus-visible,a:focus-visible,button:focus-visible{outline:2px solid var(--ink);outline-offset:3px}
main{overflow-wrap:anywhere}
.recipe{padding-left:1.4em;margin:.5em 0 1em}.recipe code{color:var(--teal)}
.hf-badge,.badge{display:inline-block;border:1px solid currentColor;border-radius:4px;padding:2px 7px;color:#ffd497}
.badge{font-size:14px;font-weight:600}.fidelity{color:var(--teal)}.second{color:#b7cdfc}
.recipe ul{margin:.4em 0;padding-left:1.2em}figure,.recipe,.badge{break-inside:avoid}
body.blind .measurement,main:target .measurement,body:not(.blind) .blind-only{display:none}
nav,.ballot{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin:20px 0}
button{cursor:pointer;font:600 14px system-ui;padding:11px 17px;color:var(--paper);
background:var(--teal);border:0;border-radius:6px}button:disabled{opacity:.5;cursor:default}
button.secondary{background:transparent;color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
fieldset{padding:6px 12px;margin:0;min-width:0;border:1px solid #405764;border-radius:6px}
legend{font-size:14px;color:var(--sub);padding:0 5px}
fieldset label{cursor:pointer;display:inline-flex;gap:6px;align-items:center;padding:9px}
input{accent-color:var(--teal);width:17px;height:17px;margin:0}
@media(max-width:760px){.comparison{grid-template-columns:1fr}header img{display:none}main{padding:24px}}
"""

# No network requests, answer key or third-party libraries in the player.
PLAYER = """
const players = Array.from(document.querySelectorAll('audio'));
for (const current of players) {
  current.addEventListener('play', () => {
    for (const other of players) {
      if (current === other) continue;
      delete other.dataset.active;
      if (!other.paused) {
        const at = other.currentTime;
        other.pause();
        if (other.parentNode.parentNode === current.parentNode.parentNode) {
          current.currentTime = at;
          current.volume = other.volume;
          current.playbackRate = other.playbackRate;
        }
      }
    }
    current.dataset.active = '';
  });
  current.addEventListener('pause', () => { delete current.dataset.active; });
}
const mode = document.querySelector('#mode');
if (mode) {
  const save = document.querySelector('#save');
  const tally = document.querySelector('#tally');
  const boxes = Array.from(document.querySelectorAll('.ballot'));
  const setMode = blind => {
    document.body.classList.toggle('blind', blind);
    mode.setAttribute('aria-pressed', String(blind));
    mode.textContent = blind ? 'Show measurements' : 'Blind listening';
  };
  mode.addEventListener('click', () => {
    const blind = !document.body.classList.contains('blind');
    setMode(blind);
    location.hash = blind ? 'blind' : '';
  });
  window.addEventListener('hashchange', () => setMode(location.hash === '#blind'));
  setMode(location.hash === '#blind');
  const trials = () => boxes.map(box => {
    const read = field => box.querySelector('input[name="' + field + box.dataset.track + '"]:checked')?.value;
    return { track: box.dataset.track, sample: box.dataset.sample, match: read('match'), prefer: read('prefer') };
  });
  const refresh = () => {
    const answered = trials().filter(row => row.match && row.prefer).length;
    tally.textContent = answered + ' of ' + boxes.length + ' complete';
    save.disabled = answered !== boxes.length;
  };
  for (const box of boxes) box.addEventListener('change', refresh);
  refresh();
  save.addEventListener('click', () => {
    const ballot = { schema: 'mr-abx/v1', job: save.dataset.job, trials: trials() };
    const blob = new Blob([JSON.stringify(ballot, null, 2)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'abx-' + ballot.job + '.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });
}
"""


def _stats(items):
    return "<dl>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in items) + "</dl>"


def _fmt(number):
    return "—" if number is None else f"{number:.2f}"


def _ballot(track, checksum):
    def options(field, prompt, answers):
        choices = "".join(
            f'<label><input type="radio" name="{field}{track}" value="{value}">{label}</label>'
            for value, label in answers)
        return f"<fieldset><legend>{prompt}</legend>{choices}</fieldset>"

    choices = (("A", "A"), ("B", "B"))
    return (f'<div class="ballot blind-only" data-track="{track}" data-sample="{checksum}">'
            + options("match", "Which sample matches X?", choices)
            + options("prefer", "Which do you prefer?", (*choices, ("none", "No preference")))
            + "</div>")


def _fidelity(gate):
    status = 'Pass' if gate['passed'] else 'Failed'
    if gate['skipped_identity']:
        status = 'Bit-exact identity'
    labels = {'lag_ms': 'Lag (ms)', 'onset_r': 'Onset r', 'chroma_cos': 'Chroma cosine',
              'obs_band_rms_db': 'Band gap (dB)', 'corr_delta': 'L/R Δ'}
    stats = [(title, _fmt(gate['metrics'][key])) for key, title in labels.items() if key in gate['metrics']]
    return (f'<p><span class="badge fidelity" data-check="anti_hallucination">'
            f'Anti-hallucination · {escape(gate["mode"])} · {status}</span></p>' + (_stats(stats) if stats else ''))


def _companion(row):
    files = row['preview_artifacts']
    return ('<h3>Apollo companion</h3><p><span class="badge" data-kind="apollo_rescue">'
            'Synthesized Codec Rescue · CC BY-SA 4.0 · Not Original Restoration</span></p>'
            f'<p>{escape(row["attribution"])}</p>' + _fidelity(row['anti_hallucination'])
            + f'<p><a href="{escape(files["derivative_flac"])}">Companion FLAC</a> · '
              f'<a href="{escape(files["sidecar_json"])}">Sidecar JSON</a></p>')


def _second_opinion(result):
    status = result.get('verdict') or result.get('status') or 'Unknown'
    label = ' · '.join(filter(None, ('Second critic', result.get('model'), status)))
    return (f'<p><span class="badge second" data-check="second_critic">{escape(label)}</span> '
            f'{escape(result.get("evidence", ""))}</p>')


def _stem_recipe(params):
    lines = []
    for stem, recipe in params['stem_recipes'].items():
        edits = []
        for name, values in recipe.items():
            if name == 'gain_db':
                edits.append(f'gain_db={values:+g} dB')
            else:
                fields = ', '.join(f'{k}={v}' for k, v in values.items())
                edits.append(name + (f' ({fields})' if fields else ''))
        if edits:
            lines.append(f'<li>{escape(stem)} · <code>{escape(", ".join(edits))}</code></li>')
    detail = '<ul>' + ''.join(lines) + '</ul>' if lines else ' · Identity'
    return f'<li><code>stem_mix</code> · {escape(params["mode"])}{detail}</li>'


def _agent_details(row):
    """Only render escaped, public recipe data inside the measurements panel."""
    def recipe(steps):
        items = []
        for step in steps:
            if step['tool'] == 'stem_mix':
                items.append(_stem_recipe(step['params']))
                continue
            params = ", ".join(f"{k}={v}" for k, v in step["params"].items())
            label = step["tool"] + (f" ({params})" if params else "")
            items.append(f'<li><code translate="no">{escape(label)}</code></li>')
        return '<ol class="recipe">' + ''.join(items) + '</ol>'

    parts = []
    if trace := row.get("agent_trace"):
        parts.append(f'<h3>Agent recipe</h3><p>{escape(trace["rationale"])}</p>' + recipe(trace["steps"]))
        if rejected := trace.get("rejected_trials"):
            parts.append(f'<details><summary>Rejected trials ({len(rejected)})</summary>')
            for trial in rejected:
                reason = ", ".join([trial["reason"], *trial.get("defects", [])]).replace("_", " ")
                parts.append(f'<p>{escape(trial["scope"])} · {escape(reason)}</p>' + recipe(trial["steps"]))
                if second := trial.get('second_critic'):
                    parts.append(_second_opinion(second))
            parts.append('</details>')
    if gate := row.get('anti_hallucination'):
        parts.append(_fidelity(gate))
    if second := row.get('second_critic'):
        primary = row['critic']
        parts.append(f'<p>Primary critic · {escape(primary["model"])} · {escape(primary["verdict"])}</p>')
        parts.append(_second_opinion(second))
    if companion := row.get('apollo_rescue'):
        parts.append(_companion(companion))
    if row.get("synthesized_hf_band"):
        parts.append('<p><code class="hf-badge" translate="no">synthesized_hf_band</code> '
                     'Preview only. The synthesized band is not part of the master.</p>')
    return ''.join(parts)


def html_report(doc, target: Path):
    """Render a standalone local HTML index. All untrusted album text is escaped."""
    if doc.get('companion_only'):
        title = escape(doc['album'])
        sections = ''.join(f'<section><h2>Track {escape(row["track_id"])}</h2>{_companion(row)}</section>'
                           for row in doc['tracks'])
        target.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{title} · Apollo companions</title><style>{STYLE}</style><main><h1>{title}</h1>
<p>Companions only. No restored master was created.</p>{sections}
<section><a href="report.json">Full measurements</a> · <a href="SHA256SUMS">File checksums</a></section>
</main></html>''', encoding='utf-8')
        return
    agent = doc.get("schema") in ("mr-album/v5", "mr-album/v6")
    version = 6 if doc.get('schema') == 'mr-album/v6' else 5 if agent else 4

    def media(name, mime):
        if not agent:
            return escape(name)
        # A single downloaded report must play without its Drive folder or network access.
        path = target.parent / name
        if path.is_symlink() or not path.resolve().is_relative_to(target.parent.resolve()):
            raise ValueError("report media outside release")
        return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')

    album = doc["release"]
    art = ""
    if cover := album["cover"]:
        src = media(cover["file"], "image/png" if cover["file"].endswith(".png") else "image/jpeg")
        art = f'<img alt="Front cover" src="{src}">'
    title, artist = escape(album["album"]), escape(album["artist"])
    rows = doc["tracks"]
    gain = doc["album_gain_db"]
    native = sum(t["critic"]["status"] == "native" or
                 t["critic"].get("listening_status") == "native" for t in rows)
    checks = sum(t["proposal"]["status"] == "processed_candidate" for t in rows)
    lyrics = sum(t["synced"] for t in rows)
    artwork = (f'{album["cover"]["width"]} × {album["cover"]["height"]} cover'
               if album["cover"] else "No verified high-resolution cover")
    ranking = doc["ranking"]
    edition = escape(ranking["editions"][ranking["selected"]]["edition"])
    script_hash = base64.b64encode(hashlib.sha256(PLAYER.encode()).digest()).decode()
    stats = _stats([("Tracks", len(rows)), ("Repaired", sum(t["accepted"] for t in rows)),
                    ("Album gain", f"{gain:.2f} dB"), ("Highest peak", f'{doc["max_tp_dbtp"]:.2f} dBTP'),
                    ("Arc drift", f'{doc["arc_drift_lu"]:.3f} LU'), ("New edge clicks", doc["new_edge_clicks"])])
    media_policy = "data:" if agent else "'self' file:"
    body = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{script_hash}'; img-src {media_policy}; media-src {media_policy}">
<title>{title} · Mastering report</title><style>{STYLE}</style><main id="blind">
<header><div><div class="kicker">Mastering report &nbsp; / &nbsp; MR {version}</div>
<h1>{title}</h1><p>{artist}</p></div>{art}</header>"""]
    if any(t["listening"]["abx"] for t in rows):
        body.append(f"""<nav aria-label="Listening test"><button id="mode" class="secondary">Blind listening</button>
<span id="tally" class="blind-only" aria-live="polite"></span>
<button id="save" class="blind-only" data-job="{escape(doc["job"])}" disabled>Save answers</button></nav>
<p class="blind-only">Switch between A, B and X during playback to compare the same passage.
Keep the volume fixed. Choose the sample that matches X and record your preference separately.
Save your answers at the top of the page when every comparison is complete.
The answers stay on this device.</p>""")
    body.append(f"""<div class="measurement">{stats}
<p>Selected edition <strong>{edition}</strong> · {artwork} · {lyrics} tracks with synced lyrics</p>
<p>Native listening verdicts for <strong>{native} of {checks}</strong> candidates.
The main readings come from the delivered audio. Each spectrogram uses the same scale, from −95 to −12 dBFS.</p></div>""")
    if doc.get("independent_masters"):
        body.append('<section class="measurement"><h2>Independent masters</h2><p>Each comparison uses matched track numbers '
                    "and a shared stereo time offset. Agreement alone says nothing about preference.</p>")
        for side in doc["independent_masters"]:
            count = side["matched"]
            body.append(f"<p><strong>{escape(side['name'])}</strong> · {count} of {len(rows)} matched</p>")
        body.append("</section>")
    for i, row in enumerate(rows, 1):
        name = escape(row["title"])
        qc, view = row["qc"], row["listening"]
        label = "Repaired" if row["accepted"] else "Original retained"
        if not row["accepted"] and not qc["bit_exact_pcm"]:
            label = "Shared attenuation only"
        status = escape(row["critic"]["status"].replace("_", " "))
        directory = f"listening/{i:03d}"
        stats = _stats([("True peak", _fmt(qc["tp_dbtp"]) + " dBTP"), ("Loudness", _fmt(qc["lufs"]) + " LUFS"),
                        ("L/R correlation", _fmt(qc["correlation"])),
                        ("Sample rate", f'{qc["rate"]/1000:g} kHz')])
        evidence = escape(row["critic"].get("evidence") or row.get("reason") or "")
        before = row["diagnosis"]
        meters = qc.get("peak_meters")
        peak_comparison = f'True peak {_fmt(before["tp_dbfs"])} → {_fmt(qc["tp_dbtp"])} dBTP'
        if meters:
            peak_comparison = (
                f'4× true peak {_fmt(before["tp_dbfs"])} → {_fmt(meters["polyphase4_dbtp"])} dBTP · '
                f'8× delivery {_fmt(meters["kaiser8_dbtp"])} dBTP · '
                f'R128 delivery upper bound {_fmt(meters["r128_upper_dbtp"])} dBTP'
            )
        defects = ", ".join(escape(d.replace("_", " ")) for d in row["critic"].get("defects", ()))
        if defects:
            evidence = f"<strong>{defects}</strong> · {evidence}"
        spectrum = media(f"{directory}/spectrum.png", "image/png")
        section = "<section>" if view["abx"] else '<section class="measurement">'
        body.append(f"""{section}<small class="measurement">{label} · {status}</small>
<h2><span class="number">{i:02d}</span>{name}</h2><div class="measurement">{_agent_details(row)}<p>{evidence}</p>{stats}
<details><summary>Compare source and delivery</summary>
<p>{peak_comparison} ·
Loudness {_fmt(before["lufs_i"])} → {_fmt(qc["lufs"])} LUFS ·
L/R correlation {_fmt(before["correlation"])} → {_fmt(qc["correlation"])}</p>
<p>Dynamic range {_fmt(before["dr"])} → {_fmt(qc.get("dr"))} dB ·
Crest factor {_fmt(before["crest_db"])} → {_fmt(qc.get("crest_db"))} dB ·
Lyrics from {escape(row["lyrics_source"])}</p></details>
<figure><img loading="lazy" alt="Source and delivery spectra" src="{spectrum}">
<figcaption>Excerpt begins at {view['start_s']:.2f} s · {view['seconds']:.2f} seconds</figcaption></figure></div>""")
        if view["abx"]:
            body.append(f'<p class="measurement">Blind comparison · level difference {view["level_difference_db"]:.3f} dB</p>')
            body.append('<div class="comparison">')
            for letter in "ABX":
                audio = media(f"{directory}/{letter}.wav", "audio/wav")
                body.append(f'<label><strong>{letter}</strong><audio controls preload="metadata" '
                            f'src="{audio}"></audio></label>')
            body.append("</div>")
            body.append(_ballot(f"{i:03d}", sha256_file(target.parent / directory / "X.wav")))
        body.append("</section>")
    body.append('<section class="measurement"><a href="report.json">Full measurements</a> · '
                f'<a href="SHA256SUMS">File checksums</a></section></main><script>{PLAYER}</script></html>')
    target.write_text("\n".join(body), encoding="utf-8")
