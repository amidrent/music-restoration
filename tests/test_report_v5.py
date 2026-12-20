"""A downloaded v5 report plays privately; blind mode hides every decision clue."""
import base64
import hashlib
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np

from rnext.album.pcm import write_flac24
from rnext.tools.handlers import call_tool


def test_report_embeds_playable_media_and_hides_trace_and_hf_in_blind_mode(tmp_path):
    src, out, work = tmp_path / 'tracks', tmp_path / 'out', tmp_path / 'work'
    src.mkdir()
    sr = 48000
    x = np.random.default_rng(972).normal(0., .09, (sr, 2))
    f = np.fft.rfft(x, axis=0)
    f[np.fft.rfftfreq(len(x), 1/sr) >= 8000] = 0.
    write_flac24(src / '01 - Music.flac', np.fft.irfft(f, axis=0) + .04, sr)
    job = call_tool('init_job', {'album_name': 'Artist - <script>Example</script>', 'offline': True,
                                'input_roots': [str(src)], 'dest_local': str(out)}, work)['job_id']
    ids = {'job_id': job, 'track_id': '001'}

    def render(tool, **params):
        result = call_tool('render_candidate', dict(ids, scope='full', steps=[dict(tool=tool, params=params)]), work)
        return result['candidate_id']

    render('de_dc', mode='hpf')
    selected = render('de_dc')
    preview = render('hf_preview', cutoff_hz=8000)
    assert call_tool('compare_candidates', dict(ids, candidates=[selected], source_full=True, listen=True),
                     work)['accepted']
    result = call_tool('commit_album', {'job_id': job, 'plan': [
        {'track_id': '001', 'recipe_candidate_id': selected, 'preview_candidate_id': preview}]}, work)
    html = Path(result['report']).read_text()
    page = BeautifulSoup(html, 'html.parser')
    assert page.h1.text == '<script>Example</script>' and len(page.select('script')) == 1
    assert 'abx-key' not in html and str(tmp_path) not in html
    assert 'Agent recipe' in page.text and 'persistent DC offset' in page.text
    assert 'de_dc' in page.text and 'mode=constant' in page.text and 'mode=hpf' in page.text
    assert 'Rejected trials (1)' in page.text and page.select_one('.hf-badge').text == 'synthesized_hf_band'
    csp = page.select_one('meta[http-equiv="Content-Security-Policy"]')['content']
    assert "default-src 'none'" in csp and 'media-src data:' in csp and 'img-src data:' in csp
    script = page.script.string
    assert 'sha256-' + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() in csp
    assert not page.select('script[src], link, iframe')
    assert all(tag['src'].startswith('data:') for tag in page.select('[src]'))
    assert {link['href'] for link in page.select('[href]')} == {'report.json', 'SHA256SUMS'}
    players = page.select('.comparison audio[controls]')
    assert len(players) == 3
    for letter, player in zip('ABX', players):
        prefix, data = player['src'].split(',', 1)
        assert prefix == 'data:audio/wav;base64'
        assert base64.b64decode(data) == (out / 'listening' / '001' / f'{letter}.wav').read_bytes()
    assert 'body.blind .measurement,main:target .measurement' in page.style.string
    assert "setMode(location.hash === '#blind')" in script and 'current.currentTime = at' in script
    # Apply the CSS exclusion to the DOM, not only to the outer track section.
    for hidden in page.select('.measurement'):
        hidden.decompose()
    for clue in ['de_dc', 'Agent recipe', 'persistent DC', 'Rejected trials', 'synthesized_hf_band', 'dBTP', 'LUFS']:
        assert clue not in page.get_text()
    assert len(page.select('audio')) == 3 and page.select_one('#save')['data-job'] == result['job']
    assert page.select_one('.ballot')['data-sample'] == hashlib.sha256((out / 'listening/001/X.wav').read_bytes()).hexdigest()
    assert len(page.select('.ballot input[type=radio]')) == 5
