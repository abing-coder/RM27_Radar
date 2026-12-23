from __future__ import annotations

from dataclasses import dataclass
import math
import time


ROBOT_ROLE_IDS = ('1', '2', '3', '4', '6', '7')
VALID_2027_ROLES = ('1', '3', '4', '7')
RESERVED_V1_ROLES = ('2', '6')


@dataclass(frozen=True)
class ModelClassMapping:
    raw_label: str
    role_name: str | None
    accepted: bool
    reason: str


def map_model_class_name(label: object) -> ModelClassMapping:
    """Map actual armor model label strings to RMUC 2027 ground roles without index shifting."""
    raw = str(label or '').strip().upper()
    if len(raw) == 2 and raw[0] in ('R', 'B'):
        role = raw[1]
        if role in VALID_2027_ROLES:
            return ModelClassMapping(raw_label=raw, role_name=raw, accepted=True, reason='ok')
        if role == '2':
            return ModelClassMapping(raw_label=raw, role_name=None, accepted=False, reason='reserved_role_2')
        if role == '5':
            return ModelClassMapping(raw_label=raw, role_name=None, accepted=False, reason='deprecated_role_5')
        if role == '6':
            return ModelClassMapping(raw_label=raw, role_name=None, accepted=False, reason='reserved_role_6')
    return ModelClassMapping(raw_label=raw, role_name=None, accepted=False, reason='unknown_label')


def classify_legacy_target_names(
    measured_names: set,
    hold_cache_names: set,
) -> tuple[set, set]:
    """Return (valid, occlusion) without misclassifying fresh measurements."""
    measured = set(measured_names)
    occlusion = set(hold_cache_names) - measured
    return measured | occlusion, occlusion


def build_vision_telemetry(
    *,
    side: str,
    send_map: dict,
    valid_names: set,
    guess_list: dict,
    occlusion_names: set,
    camera_ready: bool,
    fps: float,
    inference_ms: float,
    filter_type: str,
    camera_fps: float | None = None,
    source_time: float | None = None,
    observed_at_map: dict | None = None,
    publish_policy: str = 'fresh_measured_only',
    captured_at: float | None = None,
) -> dict:
    if publish_policy not in ('fresh_measured_only', 'allow_hold_valid'):
        raise ValueError(f'Unknown publish_policy: {publish_policy!r}')
    robots = {}
    now = float(source_time if source_time is not None else time.time())
    obs_map = observed_at_map or {}
    for prefix in ('R', 'B'):
        for role in ROBOT_ROLE_IDS:
            name = f'{prefix}{role}'
            if role in RESERVED_V1_ROLES:
                robots[name] = {
                    'position_cm': {'x': 0, 'y': 0},
                    'valid': False,
                    'state': 'missing',
                    'confidence': None,
                    'observed_at': None,
                    'age_s': None,
                }
                continue
            raw = send_map.get(name, (0, 0))
            try:
                fx, fy = float(raw[0]), float(raw[1])
                coord_finite = math.isfinite(fx) and math.isfinite(fy)
                x, y = int(fx), int(fy)
            except (TypeError, ValueError, IndexError):
                coord_finite = False
                x, y = 0, 0
            coord_valid = coord_finite and (x != 0 or y != 0) and 0 <= x <= 2800 and 0 <= y <= 1500
            if not coord_valid:
                x, y = 0, 0
                state = 'missing'
                obs_at = None
            elif name in occlusion_names:
                state = 'occlusion_hold'
                obs_at = obs_map.get(name)
            elif bool(guess_list.get(name, False)):
                state = 'blind_prediction'
                obs_at = obs_map.get(name)
            else:
                state = 'measured'
                obs_at = obs_map.get(name, now)

            if obs_at is not None:
                obs_at = float(obs_at)
                age_s = round(max(0.0, now - obs_at), 4)
            else:
                age_s = None

            if not coord_valid:
                out_valid = False
            elif publish_policy == 'fresh_measured_only':
                out_valid = state == 'measured'
            else:
                out_valid = True

            robots[name] = {
                'position_cm': {'x': x, 'y': y},
                'valid': out_valid,
                'state': state,
                'confidence': 1.0 if name in valid_names and state == 'measured' else None,
                'observed_at': obs_at,
                'age_s': age_s,
            }
    processing_fps = round(max(float(fps), 0.0), 2)
    measured_camera_fps = (
        None
        if camera_fps is None
        else round(max(float(camera_fps), 0.0), 2)
    )
    return {
        'schema': 'uprising.radar.telemetry.v1',
        'source_time': now,
        'captured_at': float(captured_at) if captured_at is not None else now,
        'publish_policy': publish_policy,
        'side': 'red' if str(side).upper() == 'R' else 'blue',
        'vision': {
            'camera_ready': bool(camera_ready),
            'model_ready': True,
            # Keep fps as a compatibility alias for existing radio consumers.
            'fps': processing_fps,
            'processing_fps': processing_fps,
            'camera_fps': measured_camera_fps,
            'inference_ms': round(max(float(inference_ms), 0.0), 2),
            'filter_type': str(filter_type),
        },
        'robots': robots,
    }
