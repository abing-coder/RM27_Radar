import re

import cv2
import numpy as np


def detect_armor_light_color(
        armor_image,
        min_saturation=70,
        min_value=80,
        min_pixels=6,
        dominance_ratio=1.5,
        side_strip_ratio=0.28):
    """Detect R/B from the two side light strips, excluding the center number."""
    if armor_image is None or armor_image.size == 0:
        return None

    hsv = cv2.cvtColor(armor_image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    width = hue.shape[1]
    strip_ratio = min(max(float(side_strip_ratio), 0.05), 0.5)
    strip_width = max(1, min(width, int(round(width * strip_ratio))))
    side_strip_mask = np.zeros(hue.shape, dtype=bool)
    side_strip_mask[:, :strip_width] = True
    side_strip_mask[:, width - strip_width:] = True

    visible = (
        (saturation >= int(min_saturation))
        & (value >= int(min_value))
        & side_strip_mask
    )
    red = visible & ((hue <= 15) | (hue >= 165))
    blue = visible & (hue >= 90) & (hue <= 140)
    red_count = int(np.count_nonzero(red))
    blue_count = int(np.count_nonzero(blue))

    required = max(1, int(min_pixels))
    ratio = max(1.0, float(dominance_ratio))
    if red_count < required and blue_count < required:
        return None
    if red_count >= required and red_count >= blue_count * ratio:
        return 'R'
    if blue_count >= required and blue_count >= red_count * ratio:
        return 'B'
    return None


class VehicleColorMemory:
    """Remember the latest reliable camp color for spatially matched vehicles."""

    def __init__(self,
                 max_center_distance=120.0,
                 max_size_change_ratio=0.5,
                 min_box_iou=0.3,
                 max_missed_frames=1):
        self.max_center_distance = float(max_center_distance)
        self.max_size_change_ratio = float(max_size_change_ratio)
        self.min_box_iou = min(max(float(min_box_iou), 0.0), 1.0)
        self.max_missed_frames = max(0, int(max_missed_frames))
        self.tracks = []

    @staticmethod
    def _box_signature(car_box):
        left, top, width, height = car_box
        return {
            'center': (float(left + width * 0.5), float(top + height * 0.5)),
            'size': (float(width), float(height)),
            'box': (float(left), float(top), float(left + width), float(top + height)),
        }

    @staticmethod
    def _box_iou(first_box, second_box):
        left = max(first_box[0], second_box[0])
        top = max(first_box[1], second_box[1])
        right = min(first_box[2], second_box[2])
        bottom = min(first_box[3], second_box[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        first_area = max(0.0, first_box[2] - first_box[0]) * max(0.0, first_box[3] - first_box[1])
        second_area = max(0.0, second_box[2] - second_box[0]) * max(0.0, second_box[3] - second_box[1])
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _label_number(label):
        match = re.search(r'(\d+)$', str(label))
        return match.group(1) if match else None

    @staticmethod
    def _label_color(label):
        color = str(label).upper()[:1]
        return color if color in ('R', 'B') else None

    def _find_track(self, signature, number, current_frame):
        self.tracks[:] = [
            track for track in self.tracks
            if current_frame - track['last_seen_frame'] <= self.max_missed_frames
        ]
        max_dist2 = self.max_center_distance * self.max_center_distance
        best_track = None
        best_iou = -1.0
        best_dist2 = max_dist2
        for track in self.tracks:
            if track.get('updated_frame') == current_frame:
                continue
            if track['number'] != number:
                continue
            # Color can only follow a continuously tracked original box. A
            # disappeared track is never eligible for a later vehicle.
            if current_frame - track['last_seen_frame'] != 1:
                continue
            old_width, old_height = track['size']
            width, height = signature['size']
            if old_width <= 1 or old_height <= 1:
                continue
            if abs(width - old_width) / old_width > self.max_size_change_ratio:
                continue
            if abs(height - old_height) / old_height > self.max_size_change_ratio:
                continue
            dx = signature['center'][0] - track['center'][0]
            dy = signature['center'][1] - track['center'][1]
            dist2 = dx * dx + dy * dy
            if dist2 > max_dist2:
                continue
            iou = self._box_iou(signature['box'], track['box'])
            if iou < self.min_box_iou:
                continue
            if best_track is None or iou > best_iou or (iou == best_iou and dist2 < best_dist2):
                best_track = track
                best_iou = iou
                best_dist2 = dist2
        return best_track

    def resolve(self, model_label, detected_color, car_box, current_frame):
        """Return (resolved label, used_hold) for the current vehicle."""
        label = str(model_label)
        number = self._label_number(label)
        if number is None:
            return label, False

        signature = self._box_signature(car_box)
        track = self._find_track(signature, number, current_frame)
        reliable_color = str(detected_color).upper() if detected_color is not None else None
        if reliable_color not in ('R', 'B'):
            reliable_color = None

        used_hold = False
        if reliable_color is not None:
            resolved_color = reliable_color
            if track is None:
                track = {'color': reliable_color, 'number': number}
                self.tracks.append(track)
            else:
                track['color'] = reliable_color
        elif track is not None:
            resolved_color = track['color']
            used_hold = True
        else:
            resolved_color = self._label_color(label)

        if track is not None:
            track.update({
                'center': signature['center'],
                'size': signature['size'],
                'box': signature['box'],
                'last_seen_frame': int(current_frame),
                'updated_frame': int(current_frame),
            })

        if resolved_color is None:
            return label, False
        return f'{resolved_color}{number}', used_hold
