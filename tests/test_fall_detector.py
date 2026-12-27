"""Unit tests for fall_detector.py using real COCO-17 responses from /v1/pose/image.

Run: python3 -m unittest discover -s tests -v
"""
import copy, json, os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fall_detector as fd  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def load(name):
    with open(os.path.join(FIX, name)) as fh:
        return json.load(fh)


def horizontal_person(person_id=0):
    """Synthetic person lying flat: shoulders and hips share the same y, separated along x."""
    pts = {"nose": (120, 400), "left_eye": (125, 390), "right_eye": (125, 410), "left_ear": (140, 388),
           "right_ear": (140, 412), "left_shoulder": (220, 380), "right_shoulder": (220, 420),
           "left_elbow": (300, 370), "right_elbow": (300, 430), "left_wrist": (370, 365),
           "right_wrist": (370, 435), "left_hip": (420, 385), "right_hip": (420, 415),
           "left_knee": (520, 385), "right_knee": (520, 415), "left_ankle": (620, 385),
           "right_ankle": (620, 415)}
    return {"id": person_id, "bbox": [100.0, 350.0, 640.0, 450.0], "score": 0.9,
            "keypoints": [{"name": n, "x": float(x), "y": float(y), "confidence": 0.9} for n, (x, y) in pts.items()]}


def shifted(result, dy):
    """Copy a response with every keypoint and bbox moved down by dy pixels."""
    out = copy.deepcopy(result)
    for p in out["people"]:
        for kp in p["keypoints"]:
            kp["y"] += dy
        p["bbox"][1] += dy
        p["bbox"][3] += dy
    return out


class FallHeuristicTest(unittest.TestCase):
    def test_fixture_schema_matches_live_api(self):
        r = load("runner.json")
        for key in ("model", "width", "height", "people", "processing_ms", "cost_usd"):
            self.assertIn(key, r)
        person = r["people"][0]
        self.assertEqual(len(person["keypoints"]), 17)
        self.assertEqual(set(person["keypoints"][0]), {"name", "x", "y", "confidence"})
        self.assertEqual(len(person["bbox"]), 4)

    def test_upright_runner_does_not_trigger(self):
        r = load("runner.json")
        f = fd.analyze_person(r["people"][0], r["height"])
        self.assertLess(f["torso_angle_deg"], 15)
        self.assertEqual(fd.FallDetector(single_image=True).update(r), [])
        stream = fd.FallDetector()
        self.assertEqual([stream.update(r) for _ in range(5)], [[]] * 5)

    def test_deep_squat_does_not_trigger(self):
        r = load("squat.json")
        self.assertEqual(fd.FallDetector(single_image=True).update(r), [])

    def test_horizontal_keypoints_trigger(self):
        r = {"width": 800, "height": 600, "people": [horizontal_person()]}
        f = fd.analyze_person(r["people"][0], r["height"])
        self.assertAlmostEqual(f["torso_angle_deg"], 90.0, delta=0.5)
        self.assertGreater(f["aspect_ratio"], 1.0)
        events = fd.FallDetector(single_image=True).update(r)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "fall_detected")

    def test_real_fall_photo_triggers_on_single_image(self):
        events = fd.FallDetector(single_image=True).update(load("fall.json"))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["reason"], "persisted")

    def test_stream_drop_confirms_immediately(self):
        det = fd.FallDetector()
        self.assertEqual(det.update(load("runner.json")), [])
        events = det.update(shifted(load("fall.json"), 0))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["reason"], "drop")
        self.assertEqual(det.update(load("fall.json")), [])  # one alert per fall

    def test_stream_persistence_confirms_without_drop(self):
        det = fd.FallDetector(confirm_frames=2)
        lying = {"width": 800, "height": 600, "people": [horizontal_person()]}
        self.assertEqual(det.update(lying), [])  # first DOWN sample: not yet confirmed
        events = det.update(lying)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["reason"], "persisted")

    def test_realert_after_getting_back_up(self):
        det = fd.FallDetector(single_image=False, confirm_frames=1)
        lying = {"width": 800, "height": 600, "people": [horizontal_person()]}
        self.assertEqual(len(det.update(lying)), 1)
        self.assertEqual(det.update(load("runner.json")), [])
        self.assertEqual(len(det.update(lying)), 1)

    def test_low_confidence_torso_is_ignored(self):
        r = load("fall.json")
        for kp in r["people"][0]["keypoints"]:
            if "hip" in kp["name"] or "shoulder" in kp["name"]:
                kp["confidence"] = 0.1
        self.assertEqual(fd.FallDetector(single_image=True).update(r), [])


if __name__ == "__main__":
    unittest.main()
