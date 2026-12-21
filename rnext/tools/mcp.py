"""Newline-framed MCP over stdio using JSON-RPC 2.0, without an MCP SDK."""
from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
import sys
from typing import TextIO

from rnext.album.store import canonical, strict_json
from rnext.tools import handlers, schema
from rnext.tools.manifest import ToolError

_VERSIONS = ('2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25')
MAX_LINE_BYTES = 1_048_576


def _error(request_id, code, message):
    return {'jsonrpc': '2.0', 'id': request_id, 'error': {'code': code, 'message': message}}


def _content(data: dict, *, failed=False) -> dict:
    return {'content': [{'type': 'text', 'text': canonical(data)}], 'structuredContent': data, 'isError': failed}


class Server:
    """One session selects one job for discovery. Calls always require their own job_id."""

    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.job_id = None

    def dispatch(self, request) -> dict | None:
        if (not isinstance(request, dict) or request.get('jsonrpc') != '2.0'
                or not isinstance(request.get('method'), str)
                or type(request.get('id')) not in (str, int, type(None))):
            return _error(None, -32600, 'Invalid Request')
        if 'id' not in request:
            return None  # Notifications (including notifications/initialized) have no response.
        method, request_id = request['method'], request['id']
        params = request.get('params', {})
        if not isinstance(params, dict):
            return _error(request_id, -32602, 'Expected named parameters')
        if method == 'initialize':
            self.job_id = None
            version = params.get('protocolVersion')
            data = {'protocolVersion': version if version in _VERSIONS else _VERSIONS[-1],
                    'capabilities': {'tools': {}}, 'serverInfo': {'name': 'mr', 'version': '6'}}
        elif method == 'tools/list':
            job_id = params.get('job_id', self.job_id)
            if job_id is not None and not isinstance(job_id, str):
                return _error(request_id, -32602, 'Invalid job_id')
            cursor = params.get('cursor')
            if cursor not in (None, 'publication'):
                return _error(request_id, -32602, 'Invalid tools cursor')
            try:
                tools = handlers.list_tools(self.work_dir, job_id)
            except ToolError as exc:
                return _error(request_id, -32602, exc.code)
            # Keep the v5 analysis page stable when no separation is available.
            # CPU rendering is not itself a GPU operation; it remains discoverable.
            publication = {'commit_album'}
            if not any(t['name'] == 'stem_separate' for t in tools):
                publication.add('render_stem_candidate')
            if cursor is None:
                data = {'tools': [t for t in tools if t['name'] not in publication], 'nextCursor': 'publication'}
            else:
                data = {'tools': [t for t in tools if t['name'] in publication]}
        elif method == 'tools/call':
            name, arguments = params.get('name'), params.get('arguments', {})
            if not isinstance(name, str) or name not in schema.SCHEMAS or not isinstance(arguments, dict):
                return _error(request_id, -32602, 'Invalid tool name or arguments')
            try:
                result = handlers.call_tool(name, arguments, self.work_dir)
                self.job_id = result['job_id'] if name == 'init_job' else arguments['job_id']
                data = _content(result)
            except Exception as exc:
                data = _content(handlers.error_payload(exc), failed=True)
        else:
            return _error(request_id, -32601, 'Method not found')
        return {'jsonrpc': '2.0', 'id': request_id, 'result': data}


def _iter_frames(stream, max_bytes: int):
    """Yield bounded UTF-8 lines as (text, error) without buffering unbounded input."""
    raw = getattr(stream, 'buffer', None)
    while True:
        chunk = (raw or stream).readline(max_bytes + 1)
        if not chunk:
            return
        if raw is not None:
            size = len(chunk)
            newline = chunk.endswith(b'\n')
        else:
            size = len(chunk.encode('utf-8', errors='replace'))
            newline = chunk.endswith('\n')
        if size > max_bytes:
            if not newline:
                while True:
                    tail = (raw or stream).readline(65536)
                    if not tail or tail.endswith(b'\n' if raw is not None else '\n'):
                        break
            yield None, _error(None, -32600, 'Frame exceeds size limit')
            continue
        if raw is not None:
            try:
                line = chunk.decode('utf-8')
            except UnicodeDecodeError:
                yield None, _error(None, -32700, 'Parse error')
                continue
        else:
            line = chunk
        yield line, None


def serve(work_dir: Path, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Serve one request per bounded UTF-8 line, reserving stdout exclusively for protocol frames."""
    server = Server(work_dir)
    output = stdout or sys.stdout
    for line, frame_error in _iter_frames(stdin or sys.stdin, MAX_LINE_BYTES):
        if frame_error is not None:
            response = frame_error
        else:
            try:
                request = strict_json(line)
            except (ValueError, RecursionError):
                response = _error(None, -32700, 'Parse error')
            else:
                try:
                    with redirect_stdout(sys.stderr):
                        response = server.dispatch(request)
                except Exception:
                    response = _error(request.get('id') if isinstance(request, dict) else None,
                                      -32603, 'Internal error')
        if response is not None:
            print(canonical(response), file=output, flush=True)
    return 0
