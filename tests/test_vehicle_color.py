import unittest

import numpy as np

from vehicle_color import VehicleColorMemory, detect_armor_light_color


class ArmorLightColorTest(unittest.TestCase):
    def test_detects_clear_red_and_blue(self):
        red = np.zeros((8, 8, 3), dtype=np.uint8)
        red[:, :] = (0, 0, 255)
        blue = np.zeros((8, 8, 3), dtype=np.uint8)
        blue[:, :] = (255, 0, 0)

        self.assertEqual(detect_armor_light_color(red), 'R')
        self.assertEqual(detect_armor_light_color(blue), 'B')

    def test_overexposed_or_balanced_color_is_ambiguous(self):
        white = np.full((8, 8, 3), 255, dtype=np.uint8)
        balanced = np.zeros((8, 8, 3), dtype=np.uint8)
        balanced[:, :4] = (0, 0, 255)
        balanced[:, 4:] = (255, 0, 0)

        self.assertIsNone(detect_armor_light_color(white))
        self.assertIsNone(detect_armor_light_color(balanced))

    def test_center_number_color_is_ignored(self):
        armor = np.zeros((10, 20, 3), dtype=np.uint8)
        armor[:, 6:14] = (0, 0, 255)

        self.assertIsNone(detect_armor_light_color(armor, min_pixels=4))

    def test_side_lights_win_over_opposite_center_number(self):
        armor = np.zeros((10, 20, 3), dtype=np.uint8)
        armor[:, :6] = (255, 0, 0)
        armor[:, 6:14] = (0, 0, 255)
        armor[:, 14:] = (255, 0, 0)

        self.assertEqual(detect_armor_light_color(armor, min_pixels=4), 'B')


class VehicleColorMemoryTest(unittest.TestCase):
    def test_ambiguous_color_keeps_last_reliable_color_for_same_box(self):
        memory = VehicleColorMemory(max_center_distance=50, max_missed_frames=5)
        first_box = (100, 100, 80, 50)
        moved_box = (105, 103, 82, 52)

        self.assertEqual(memory.resolve('R1', 'R', first_box, 1), ('R1', False))
        self.assertEqual(memory.resolve('B1', None, moved_box, 2), ('R1', True))

    def test_new_reliable_color_replaces_held_color(self):
        memory = VehicleColorMemory(max_center_distance=50, max_missed_frames=5)
        box = (100, 100, 80, 50)

        memory.resolve('R1', 'R', box, 1)
        self.assertEqual(memory.resolve('B1', 'B', box, 2), ('B1', False))
        self.assertEqual(memory.resolve('R1', None, box, 3), ('B1', True))

    def test_continuously_visible_vehicle_keeps_color_during_long_ambiguity(self):
        memory = VehicleColorMemory(max_center_distance=50, max_missed_frames=1)
        box = (100, 100, 80, 50)

        memory.resolve('R1', 'R', box, 1)
        for frame in range(2, 20):
            self.assertEqual(memory.resolve('B1', None, box, frame), ('R1', True))

    def test_expired_track_does_not_leak_color_to_new_vehicle(self):
        memory = VehicleColorMemory(max_center_distance=50, max_missed_frames=5)
        box = (100, 100, 80, 50)

        memory.resolve('R1', 'R', box, 1)
        self.assertEqual(memory.resolve('B1', None, box, 3), ('B1', False))

    def test_nearby_non_overlapping_box_does_not_inherit_color(self):
        memory = VehicleColorMemory(max_center_distance=120, min_box_iou=0.3)
        original_box = (100, 100, 80, 50)
        other_box = (175, 100, 80, 50)

        memory.resolve('R1', 'R', original_box, 1)
        self.assertEqual(memory.resolve('B1', None, other_box, 2), ('B1', False))

    def test_different_robot_number_does_not_inherit_color(self):
        memory = VehicleColorMemory(max_center_distance=50)
        box = (100, 100, 80, 50)

        memory.resolve('R1', 'R', box, 1)
        self.assertEqual(memory.resolve('B3', None, box, 2), ('B3', False))


if __name__ == '__main__':
    unittest.main()
