"""The small JSON Schema subset advertised by MCP is also enforced on CLI input."""
from __future__ import annotations

import math

from rnext.album.critic import MAX_USD_MICRO
from rnext.dsp.multiband_expand import HARD_BOOST_CAP_DB, MAX_BOOST_DB
from rnext.tools.manifest import ToolError


def _object(fields, *required):
    return {'type': 'object', 'properties': fields, 'required': list(required), 'additionalProperties': False}


def _enum(*values):
    return {'type': 'string', 'enum': list(values)}


_STRING = {'type': 'string', 'minLength': 1}
_BOOL = {'type': 'boolean', 'default': False}
_BACKEND = _enum('rust', 'python')
_JOB = {'job_id': _STRING}
_TRACK = {**_JOB, 'track_id': _STRING}
_PARAMS = {
    'identity': _object({}),
    'declip': _object({
        'iterations': {'type': 'integer', 'minimum': 100, 'maximum': 1200, 'default': 400},
        'block_seconds': {'type': 'number', 'minimum': 4., 'maximum': 18., 'default': 9.},
        'schedule': {**_enum('v4_default', 'v5_tuned'), 'default': 'v5_tuned',
                     'description': 'Use v4_default explicitly for the Python reference backend.'},
        'backend': _BACKEND}),
    'de_dc': _object({
        'mode': {**_enum('constant', 'hpf'), 'default': 'constant'},
        'hpf_hz': {'type': 'number', 'minimum': 2., 'maximum': 10., 'default': 5.}}),
    'transient_expand': _object({
        'strength': {'type': 'number', 'minimum': 0., 'maximum': 1.},
        'max_boost_db': {'type': 'number', 'exclusiveMinimum': 0., 'maximum': MAX_BOOST_DB,
                         'default': MAX_BOOST_DB},
        'hard_cap_db': {'type': 'number', 'exclusiveMinimum': 0., 'maximum': HARD_BOOST_CAP_DB,
                        'default': HARD_BOOST_CAP_DB}}, 'strength'),
    'hf_preview': _object({'cutoff_hz': {'type': 'number', 'exclusiveMinimum': 0.}}),
}
_STEPS = {name: _object({'tool': _enum(name), 'params': params}, 'tool', 'params')
          for name, params in _PARAMS.items()}
SCHEMAS = {
    'init_job': _object({
        'album_name': _STRING, 'input_roots': {'type': 'array', 'minItems': 1, 'items': _STRING},
        'dest_local': _STRING, 'offline': _BOOL, 'drive': {'type': 'boolean', 'default': True},
        'phone_serial': {'type': ['string', 'null'], 'default': None},
        'usd_cap_micro': {'type': 'integer', 'minimum': 0, 'maximum': MAX_USD_MICRO, 'default': MAX_USD_MICRO},
        'allow_clean_trim': _BOOL, 'require_metadata': _BOOL, 'enable_colab': _BOOL,
        'cu_cap_micro': {'type': 'integer', 'minimum': 0, 'default': 0},
        'backend': {**_BACKEND, 'default': 'rust'}}, 'album_name', 'input_roots', 'dest_local'),
    'analyze_album': _object(_JOB, 'job_id'),
    'analyze_track': _object(_TRACK, 'job_id', 'track_id'),
    'extract_excerpt': _object({**_TRACK, 'start_sample': {'type': 'integer', 'minimum': 0},
                                'end_sample': {'type': 'integer', 'minimum': 1}},
                               'job_id', 'track_id', 'start_sample', 'end_sample'),
    'render_candidate': _object({**_TRACK, 'scope': _enum('excerpt', 'full'), 'excerpt_id': _STRING,
                                 'steps': {'type': 'array', 'minItems': 1, 'maxItems': 3,
                                           'items': {'oneOf': list(_STEPS.values())}}},
                                'job_id', 'track_id', 'scope', 'steps'),
    'compare_candidates': _object({**_TRACK, 'source_excerpt_id': _STRING, 'source_full': {'type': 'boolean'},
                                   'candidates': {'type': 'array', 'items': _STRING, 'minItems': 1, 'maxItems': 2},
                                   'listen': _BOOL}, 'job_id', 'track_id', 'candidates'),
    'colab_tool': _object(_JOB, 'job_id'),
}


def _validate(value, rule, field):
    if 'oneOf' in rule:  # Step schemas have a unique tool discriminator.
        name = value.get('tool') if isinstance(value, dict) else None
        if not isinstance(name, str) or name not in _STEPS:
            raise ToolError('INVALID_ARGUMENT', 'unknown DSP tool')
        rule = _STEPS[name]
    kind = rule['type']
    if kind == ['string', 'null']:
        if value is None:
            return None
        kind = 'string'
    if kind == 'object' and isinstance(value, dict):
        props = rule['properties']
        if value.keys() - props.keys() or set(rule['required']) - value.keys():
            raise ToolError('INVALID_ARGUMENT', f'missing or unexpected field in {field}')
        return {k: _validate(value[k] if k in value else spec['default'], spec, k)
                for k, spec in props.items() if k in value or 'default' in spec}
    if kind == 'array' and isinstance(value, list):
        if rule['minItems'] <= len(value) <= rule.get('maxItems', math.inf):
            return [_validate(item, rule['items'], field) for item in value]
    if kind == 'string' and isinstance(value, str) and value.strip() and ('enum' not in rule or value in rule['enum']):
        return value
    if kind == 'boolean' and type(value) is bool:
        return value
    if (kind == 'integer' and type(value) is int) or (kind == 'number' and type(value) in (float, int)):
        if (rule.get('minimum', -math.inf) <= value <= rule.get('maximum', math.inf)
                and rule.get('exclusiveMinimum', -math.inf) < value < math.inf):
            return value
    raise ToolError('INVALID_ARGUMENT', f'invalid {field}')


def validate(name: str, args: dict) -> dict:
    """Reject extension fields (in particular late budget/path overrides) before any work."""
    if name not in SCHEMAS:
        raise ToolError('UNKNOWN_TOOL', 'unknown tool name')
    return _validate(args, SCHEMAS[name], name)
