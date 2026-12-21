"""Drive the real CLI stdio process, including notifications and recovery from bad input."""
import json
from pathlib import Path
import subprocess

import numpy as np

from rnext.album.pcm import write_flac24
from rnext.tools.handlers import call_tool

ROOT = Path(__file__).resolve().parents[1]


def _request(index, method, **params):
    return json.dumps({'jsonrpc': '2.0', 'id': index, 'method': method, 'params': params})


def _run(work, lines):
    result = subprocess.run([str(ROOT / 'mr'), 'tools-mcp', '--work-dir', str(work)],
                            cwd=work.parent, input='\n'.join(lines) + '\n', capture_output=True, text=True,
                            timeout=60, check=True)
    assert '\x1b' not in result.stdout
    responses = [json.loads(line) for line in result.stdout.splitlines()]
    assert all(r['jsonrpc'] == '2.0' for r in responses)
    return responses


def test_mcp_job_scoped_discovery_and_calls(tmp_path):
    work = tmp_path / 'work'
    root = tmp_path / 'audio'
    root.mkdir()
    write_flac24(root / 'one.flac', np.zeros((8000, 1)), 8000)
    args = {'album_name': 'Example', 'offline': True, 'input_roots': [str(root)], 'dest_local': str(tmp_path / 'dest')}
    ordinary = call_tool('init_job', args, work)['job_id']
    enabled = dict(args, enable_colab=True, cu_cap_micro=4_000_000)
    lines = [_request(0, 'initialize', protocolVersion='2025-06-18', capabilities={}),
             json.dumps({'jsonrpc': '2.0', 'method': 'notifications/initialized'}),
             _request(1, 'tools/list'), _request(2, 'tools/call', name='init_job', arguments=enabled),
             _request(3, 'tools/list'), _request(4, 'tools/list', job_id=ordinary),
             _request(5, 'tools/call', name='colab_tool', arguments={'job_id': ordinary}),
             _request(6, 'tools/call', name='analyze_track', arguments={'job_id': ordinary, 'track_id': '001'}),
             _request(7, 'tools/call', name='analyze_album', arguments={'job_id': '../foreign'}),
             _request(8, 'tools/call', name='analyze_album', arguments={'job_id': ordinary, 'usd_cap_micro': 42})]
    replies = _run(work, lines)
    assert [r['id'] for r in replies] == list(range(9))
    values = [r['result'] for r in replies]
    assert values[0]['protocolVersion'] == '2025-06-18' and 'tools' in values[0]['capabilities']
    basic = {'init_job', 'analyze_album', 'analyze_track', 'extract_excerpt', 'render_candidate', 'compare_candidates'}
    for i in (1, 3, 4):
        tools = values[i]['tools']
        # Under v6 §3.5, offline=True hides all 3 GPU tools even when enable_colab=True.
        assert {t['name'] for t in tools} == basic
        assert all(t['inputSchema']['type'] == 'object' and not t['inputSchema']['additionalProperties'] for t in tools)
    assert values[2]['structuredContent']['job_id'] != ordinary and not values[2]['isError']
    assert values[6]['structuredContent']['v5_preserve'] and not values[6]['isError']
    for i, code in [(5, 'PLUGIN_DISABLED'), (7, 'PATH_FORBIDDEN'), (8, 'INVALID_ARGUMENT')]:
        assert values[i]['isError'] and values[i]['structuredContent']['error']['code'] == code
    for i in (2, 5, 6, 7, 8):
        assert json.loads(values[i]['content'][0]['text']) == values[i]['structuredContent']


def test_mcp_protocol_errors_do_not_break_next_frame(tmp_path):
    replies = _run(tmp_path / 'work', ['{bad', '[]', '{"jsonrpc":"2.0","id":2,"method":3}',
        _request('a', 'no/such/method'), _request('b', 'tools/call', name='not_a_tool'),
        _request('c', 'tools/call', name='init_job', arguments=1), _request('d', 'initialize')])
    assert [r['error']['code'] for r in replies[:-1]] == [-32700, -32600, -32600, -32601, -32602, -32602]
    assert [r['id'] for r in replies] == [None, None, None, 'a', 'b', 'c', 'd']
    assert replies[-1]['result']['serverInfo']['name'] == 'mr'


def test_mcp_rejects_oversized_and_invalid_utf8_frames_and_recovers(tmp_path):
    work = tmp_path / 'work'
    oversized = b'{"x":"' + b'a' * (1_048_576 + 128) + b'"}\n'
    payload = b'\xff\xfe\n' + oversized + (_request('ok', 'initialize') + '\n').encode('utf-8')
    result = subprocess.run([str(ROOT / 'mr'), 'tools-mcp', '--work-dir', str(work)],
                            cwd=tmp_path, input=payload, capture_output=True, timeout=60, check=True)
    replies = [json.loads(line) for line in result.stdout.decode('utf-8').splitlines()]
    assert [r['error']['code'] for r in replies[:-1]] == [-32700, -32600]
    assert replies[-1]['id'] == 'ok' and replies[-1]['result']['serverInfo']['name'] == 'mr'


def test_mcp_oversized_frame_without_trailing_newline(tmp_path):
    work = tmp_path / 'work'
    payload = b'{' * (1_048_576 + 64)
    result = subprocess.run([str(ROOT / 'mr'), 'tools-mcp', '--work-dir', str(work)],
                            cwd=tmp_path, input=payload, capture_output=True, timeout=60, check=True)
    replies = [json.loads(line) for line in result.stdout.decode('utf-8').splitlines()]
    assert len(replies) == 1 and replies[0]['error']['code'] == -32600
