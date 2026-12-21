"""The small JSON Schema subset advertised by MCP is also enforced on CLI input."""
from __future__ import annotations

import math

from rnext.album.critic import MAX_USD_MICRO, SECOND_MODEL
from rnext.dsp.multiband_expand import HARD_BOOST_CAP_DB, MAX_BOOST_DB
from rnext.dsp.stems import STEM_ORDER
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
_MODE = _enum('roformer_htdemucs', 'htdemucs_only')
_GAIN = {'type': 'number', 'minimum': -1.5, 'maximum': 1.5}
_EXPAND = _object({'strength': {'type': 'number', 'minimum': 0., 'maximum': .5}}, 'strength')
_DE_ESS = _object({'max_reduction_db': {'type': 'number', 'exclusiveMinimum': 0., 'maximum': 3.5, 'default': 3.}})


def _de_mud(limit):
    return _object({'cut_db': {'type': 'number', 'minimum': 0., 'maximum': limit}}, 'cut_db')


_STEM_RECIPES = _object({
    'bass': _object({'declip': _object({}), 'de_mud': _de_mud(2.), 'gain_db': _GAIN}),
    'drums': _object({'declip': _object({}), 'transient_expand': _EXPAND, 'gain_db': _GAIN}),
    'other': _object({'declip': _object({}), 'transient_expand': _EXPAND, 'de_mud': _de_mud(1.5), 'gain_db': _GAIN}),
    'vocals': _object({'de_ess': _DE_ESS, 'gain_db': _GAIN}),
})
_STEM_MIX = _object({'stems_artifact_id': _STRING, 'mode': _MODE, 'stem_recipes': _STEM_RECIPES},
                    'stems_artifact_id', 'mode', 'stem_recipes')
_ENTRY = _object({'track_id': _STRING, 'recipe_candidate_id': {
    **_STRING, 'description': 'Full reviewed candidate ID or literal identity (lossless jobs only)'},
    'preview_candidate_id': _STRING, 'apollo_candidate_id': _STRING}, 'track_id')
_ENTRY['anyOf'] = [{'required': ['recipe_candidate_id']}, {'required': ['apollo_candidate_id']}]

SCHEMAS = {
    'init_job': _object({
        'album_name': _STRING, 'input_roots': {'type': 'array', 'minItems': 1, 'items': _STRING},
        'dest_local': _STRING, 'offline': _BOOL, 'drive': {'type': 'boolean', 'default': True},
        'phone_serial': {'type': ['string', 'null'], 'default': None},
        'usd_cap_micro': {'type': 'integer', 'minimum': 0, 'maximum': MAX_USD_MICRO, 'default': MAX_USD_MICRO},
        'allow_clean_trim': _BOOL, 'require_metadata': _BOOL, 'enable_colab': _BOOL,
        'allow_lossy_input': _BOOL, 'second_critic': _enum(SECOND_MODEL),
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
    'stem_separate': _object({**_TRACK, 'mode': {**_MODE, 'default': 'roformer_htdemucs'},
                              'allow_inspect_stems': _BOOL}, 'job_id', 'track_id'),
    'render_stem_candidate': _object({**_TRACK, 'scope': _enum('excerpt', 'full'), 'excerpt_id': _STRING,
                                      'stems_artifact_id': _STRING, 'stem_recipes': _STEM_RECIPES},
                                     'job_id', 'track_id', 'scope', 'stems_artifact_id', 'stem_recipes'),
    'apollo_rescue': _object({**_TRACK, 'allow_lossy_override': _BOOL}, 'job_id', 'track_id'),
    'commit_album': _object({**_JOB, 'publish': {'type': 'boolean', 'default': True},
                             'plan': {'type': 'array', 'minItems': 1, 'items': _ENTRY}}, 'job_id', 'plan'),
}
SCHEMAS['render_stem_candidate'].update({
    'if': {'properties': {'scope': {'const': 'excerpt'}}}, 'then': {'required': ['excerpt_id']},
    'else': {'not': {'required': ['excerpt_id']}},
})


def _closed(fields):
    return _object(fields, *fields)


_SHA = {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}
_CU = {'type': 'integer', 'minimum': 0}
_TRUE = {'type': 'boolean', 'const': True}
_NUMBER = {'type': 'number'}
_METRICS = _object({key: _NUMBER for key in ('lag_ms', 'lag_start_ms', 'lag_middle_ms', 'lag_end_ms',
                                            'g_align', 'onset_r', 'chroma_cos', 'obs_band_rms_db', 'corr_delta')})
_LIMITS = _closed({key: _NUMBER for key in ('max_lag_ms', 'min_onset_r', 'min_chroma_cos',
                                           'max_obs_band_rms_db', 'max_stereo_corr_delta')})


def _gate(mode):
    return _closed({'passed': _TRUE, 'skipped_identity': {'type': 'boolean'}, 'mode': _enum(mode),
                    'metrics': _METRICS, 'thresholds': _LIMITS, 'reasons': {'type': 'array', 'items': _STRING},
                    'candidate_sha256': _SHA})


_TRIAL_METRICS = _closed({
    **dict.fromkeys(('dr14_delta', 'corr_delta'), {'type': ['number', 'null']}),
    **dict.fromkeys(('crest_delta', 'spectral_drift_db', 'tp_dbfs', 'side_delta', 'pumping_p95_db'), _NUMBER),
    'spikes': {'type': 'integer'}, 'clips': {'type': 'integer'},
})
OUTPUT_SCHEMAS = {
    'stem_separate': _closed({
        'stems_artifact_id': _STRING, 'track_id': _STRING, 'source_sha256': _SHA, 'mode': _MODE,
        'model_manifest_ids': {'type': 'array', 'minItems': 1, 'items': _STRING},
        'stem_files': _closed(dict.fromkeys(STEM_ORDER, _STRING)),
        'stem_sha256s': _closed(dict.fromkeys(STEM_ORDER, _SHA)), 'residual_rms_db': _NUMBER, 'cu_micro': _CU}),
    'render_stem_candidate': _closed({
        'candidate_id': _STRING, 'track_id': _STRING, 'scope': _enum('excerpt', 'full'),
        'excerpt_id': {'type': ['string', 'null']}, 'source_sha256': _SHA, 'path': _STRING,
        'sha256': _SHA, 'candidate_sha256': _SHA, 'no_op': {'type': 'boolean'}, 'output_gain_db': _NUMBER,
        'steps': {'type': 'array', 'minItems': 1, 'maxItems': 1,
                  'items': _closed({'tool': _enum('stem_mix'), 'params': _STEM_MIX})},
        'anti_hallucination': _gate('stem'), 'metrics': _TRIAL_METRICS, 'wall_s': _NUMBER}),
    'apollo_rescue': _closed({
        'candidate_id': _STRING, 'preview_kind': _enum('apollo_rescue'), 'is_generative_preview': _TRUE,
        'not_original_restoration': _TRUE, 'synthesized_codec_rescue': _TRUE,
        'preview_artifacts': _closed({'derivative_flac': _STRING, 'sidecar_json': _STRING}),
        'preview_sha256': _closed({'derivative_flac': _SHA, 'sidecar_json': _SHA}),
        'model_sha256': _SHA, 'model_license': _enum('CC-BY-SA-4.0'), 'attribution': _STRING,
        'resampled_for_apollo': {'type': 'boolean'}, 'anti_hallucination': _gate('apollo'), 'cu_micro': _CU}),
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
        if rule is _STEM_RECIPES:
            for stem, recipe in value.items():
                if stem in props and isinstance(recipe, dict):
                    unsupported = recipe.keys() - props[stem]['properties'].keys()
                    if unsupported.intersection({'declip', 'transient_expand', 'de_mud', 'de_ess'}):
                        raise ToolError('UNSUPPORTED_EDIT', f'tool not permitted on {stem}')
        if (value.keys() - props.keys() or set(rule['required']) - value.keys()
                or ('anyOf' in rule and not any(set(alt['required']) <= value.keys() for alt in rule['anyOf']))):
            raise ToolError('INVALID_ARGUMENT', f'missing or unexpected field in {field}')
        if 'if' in rule and (value['scope'] == 'excerpt') != ('excerpt_id' in value):
            raise ToolError('INVALID_ARGUMENT', 'excerpt_id required only for excerpt scope')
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


def validate_stem_mix(params: dict) -> dict:
    """Revalidate the stored nested recipe, not just the original tool arguments."""
    return _validate(params, _STEM_MIX, 'stem_mix')


def validate(name: str, args: dict) -> dict:
    """Reject extension fields (in particular late budget/path overrides) before any work."""
    if name not in SCHEMAS:
        raise ToolError('UNKNOWN_TOOL', 'unknown tool name')
    return _validate(args, SCHEMAS[name], name)
