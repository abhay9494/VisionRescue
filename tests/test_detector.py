"""Run with:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detector import (  # noqa: E402
    SHORT_CLIP_SAMPLE_SEC, VLM_EVENT_DEFAULTS, AccidentClassifier, EventConfig, EventTracker,
    FrameSampler, ModelInfo, event_config_for, load_detector, resolve_model_path, sample_period,
)
from vlm_detector import (  # noqa: E402
    CONFIRM_GATE, VLMAccidentJudge, combine_scores, p_yes_from_answer, resolve_vlm_dir, vlm_available,
)

FPS = 15.0  # scored frames per second (e.g. 30 fps video, every 2nd frame)


def feed(tracker, probs, start=0.0, fps=FPS):
    return [tracker.update(start + i / fps, p) for i, p in enumerate(probs)]


class EventTrackerTests(unittest.TestCase):
    def test_single_confident_frame_is_not_an_accident(self):
        tr = EventTracker(EventConfig(threshold=0.5))
        out = feed(tr, [0.05] * 20 + [0.99] + [0.05] * 20)
        self.assertFalse(any(d.event_started for d in out))
        self.assertEqual(tr.event_count, 0)

    def test_sustained_accident_is_counted_once(self):
        tr = EventTracker(EventConfig(threshold=0.5))
        out = feed(tr, [0.1] * 15 + [0.9] * 90 + [0.1] * 15)
        self.assertEqual(sum(d.event_started for d in out), 1)
        self.assertEqual(sum(d.alert for d in out), 1)
        self.assertEqual(tr.event_count, 1)

    def test_short_clear_crash_is_detected(self):
        # ~0.7 s of confident frames: enough for the vote, even though a
        # long moving average of probabilities would wash it out.
        tr = EventTracker(EventConfig(threshold=0.5))
        out = feed(tr, [0.05] * 30 + [0.95] * 11 + [0.05] * 30)
        self.assertEqual(tr.event_count, 1)
        self.assertTrue(any(d.alert for d in out))

    def test_threshold_is_respected(self):
        probs = [0.1] * 10 + [0.6] * 30
        self.assertEqual(feed(EventTracker(EventConfig(threshold=0.7)), probs)[-1].in_event, False)
        self.assertEqual(feed(EventTracker(EventConfig(threshold=0.5)), probs)[-1].in_event, True)

    def test_release_then_new_event(self):
        cfg = EventConfig(threshold=0.5, release_sec=2.0, cooldown_sec=0.0)
        tr = EventTracker(cfg)
        feed(tr, [0.9] * 30)                       # event 1
        feed(tr, [0.05] * 60, start=2.0)           # 4 s quiet -> closes
        self.assertFalse(tr.in_event)
        feed(tr, [0.9] * 30, start=6.0)            # event 2
        self.assertEqual(tr.event_count, 2)

    def test_cooldown_suppresses_repeat_alerts(self):
        cfg = EventConfig(threshold=0.5, release_sec=0.5, cooldown_sec=30.0)
        tr = EventTracker(cfg)
        a = feed(tr, [0.9] * 20)
        feed(tr, [0.05] * 30, start=20 / FPS)
        b = feed(tr, [0.9] * 20, start=50 / FPS)
        self.assertEqual(tr.event_count, 2)
        self.assertEqual(sum(d.alert for d in a + b), 1)

    def test_low_frame_rate_still_needs_several_frames(self):
        tr = EventTracker(EventConfig(threshold=0.5, min_frames=3))
        out = feed(tr, [0.95, 0.95], fps=1.0)
        self.assertFalse(any(d.event_started for d in out))
        self.assertTrue(feed(tr, [0.95], start=2.0, fps=1.0)[0].event_started)


class ModelPathTests(unittest.TestCase):
    def test_env_model_path_wins(self):
        with mock.patch.dict(os.environ, {"MODEL_PATH": "saved_models/custom.pth"}):
            self.assertEqual(resolve_model_path(), ROOT / "saved_models" / "custom.pth")

    def test_env_vlm_dir_wins(self):
        with mock.patch.dict(os.environ, {"VLM_MODEL_DIR": "models/other"}):
            self.assertEqual(resolve_vlm_dir(), ROOT / "models" / "other")

    def test_falls_back_to_cnn_without_vlm(self):
        with mock.patch("vlm_detector.vlm_available", return_value=False), \
             mock.patch("detector.resolve_model_path", return_value=None):
            self.assertIsNone(load_detector("vlm"))


class VLMAnswerTests(unittest.TestCase):
    """P(accident) from the model's one-token Yes/No answer and its log-probability."""

    def test_confident_yes(self):
        self.assertAlmostEqual(p_yes_from_answer("Yes", np.log(0.94)), 0.94, places=6)

    def test_no_is_mirrored(self):
        self.assertAlmostEqual(p_yes_from_answer(" No", np.log(0.76)), 0.24, places=6)

    def test_case_and_unknown_answers(self):
        self.assertAlmostEqual(p_yes_from_answer("yes.", 0.0), 1.0)
        self.assertEqual(p_yes_from_answer("<think>", -0.1), 0.5)


def _fake_model(arch, threshold=0.4, sample_sec=0.0):
    info = ModelInfo(arch=arch, input_hw=(448, 448), mean=(), std=(), accident_index=0,
                     threshold=threshold, metrics={}, sample_sec=sample_sec)
    return mock.Mock(info=info)


class VLMEventTests(unittest.TestCase):
    """VLM frames are confirmed inside the model (two questions), so one frame decides."""

    def setUp(self):
        self.cfg = event_config_for(_fake_model("qwen3.5-vlm", sample_sec=1.0))

    def test_config_comes_from_vlm_defaults(self):
        self.assertEqual(self.cfg.threshold, VLM_EVENT_DEFAULTS["threshold"])
        self.assertEqual(self.cfg.min_frames, VLM_EVENT_DEFAULTS["min_frames"])
        cnn = event_config_for(_fake_model("mobilenet_v3_large", threshold=0.4))
        self.assertEqual(cnn.threshold, 0.4)
        self.assertEqual(event_config_for(_fake_model("qwen3.5-vlm"), threshold=0.9).threshold, 0.9)

    def test_brief_crash_in_one_frame_is_detected(self):
        # pavi_FrontEndCarCollision_45: the crash is visible in a single analysed frame
        tr = EventTracker(self.cfg)
        out = feed(tr, [0.02, 0.93, 0.05], fps=2.0)
        self.assertTrue(out[1].event_started and out[1].alert)
        self.assertEqual(tr.event_count, 1)

    def test_normal_video_peaks_stay_quiet(self):
        # highest combined scores seen on normal benchmark videos (0.48 dashcam, 0.30 ambulance)
        tr = EventTracker(self.cfg)
        out = feed(tr, [0.1, 0.48, 0.2, 0.30, 0.44, 0.05] * 20, fps=1.0)
        self.assertFalse(any(d.in_event for d in out))

    def test_sustained_crash_is_one_event(self):
        tr = EventTracker(self.cfg)
        out = feed(tr, [0.1, 0.1, 0.95, 0.97, 0.53, 0.9, 0.1, 0.1], fps=1.0)
        self.assertEqual(sum(d.event_started for d in out), 1)
        self.assertTrue(out[2].event_started)

    def test_confirmation_window_needs_two_frames(self):
        cfg = event_config_for(_fake_model("qwen3.5-vlm", sample_sec=1.0), window_sec=2.0)
        self.assertEqual(cfg.min_frames, 2)
        tr = EventTracker(cfg)
        out = feed(tr, [0.95, 0.1, 0.9, 0.92, 0.1], fps=1.0)
        self.assertEqual([d.event_started for d in out], [False, False, False, True, False])

    def test_separate_crashes_are_separate_events(self):
        tr = EventTracker(self.cfg)
        feed(tr, [0.9, 0.9] + [0.05] * 6 + [0.9], fps=1.0)
        self.assertEqual(tr.event_count, 2)


class _ScriptedJudge(VLMAccidentJudge):
    """VLMAccidentJudge with the model replaced by fixed answers (no weights needed)."""

    def __init__(self, scene, confirm):
        self._chat, self._confirm_chat = "scene", "confirm"
        self.confirm_gate = CONFIRM_GATE
        self.asked = []
        self._replies = {"scene": scene, "confirm": confirm}

    def _tensor(self, frame_bgr):
        return frame_bgr

    def _ask(self, chat, image):
        self.asked.append(chat)
        return self._replies[chat]


class TwoQuestionTests(unittest.TestCase):
    FRAME = np.zeros((8, 8, 3), np.uint8)

    def test_combined_score_is_geometric_mean(self):
        self.assertAlmostEqual(combine_scores(0.81, 0.49), 0.63, places=6)
        self.assertEqual(combine_scores(0.2, None), 0.2)

    def test_confirmation_needed_for_an_alarm(self):
        # first question fooled (ambulance at night), strict question says No -> below threshold
        self.assertLess(combine_scores(0.73, 0.12), VLM_EVENT_DEFAULTS["threshold"])
        self.assertGreater(combine_scores(0.96, 0.77), VLM_EVENT_DEFAULTS["threshold"])

    def test_gate_never_hides_a_possible_alarm(self):
        # a frame skipped by the gate could not have reached the threshold anyway
        self.assertLess(combine_scores(CONFIRM_GATE, 1.0), VLM_EVENT_DEFAULTS["threshold"])

    def test_second_question_skipped_for_clear_no(self):
        j = _ScriptedJudge(scene=0.05, confirm=0.9)
        self.assertAlmostEqual(j.predict(self.FRAME), 0.05)
        self.assertEqual(j.asked, ["scene"])
        self.assertEqual(j.last_answers, (0.05, None))

    def test_second_question_asked_when_unsure(self):
        j = _ScriptedJudge(scene=0.64, confirm=0.81)
        self.assertAlmostEqual(j.predict(self.FRAME), (0.64 * 0.81) ** 0.5)
        self.assertEqual(j.asked, ["scene", "confirm"])


class FrameSamplerTests(unittest.TestCase):
    def test_one_frame_per_second_of_video(self):
        s = FrameSampler(sample_sec=1.0)
        taken = [i for i in range(300) if s.take(i / 30.0)]   # 10 s of 30 fps video
        self.assertEqual(len(taken), 10)
        self.assertEqual(taken[:3], [0, 30, 60])

    def test_every_nth_frame_without_sample_sec(self):
        s = FrameSampler(sample_sec=0.0, every=3)
        self.assertEqual([i for i in range(10) if s.take(i / 30.0)], [0, 3, 6, 9])

    def test_short_clips_are_sampled_twice_per_second(self):
        vlm = _fake_model("qwen3.5-vlm", sample_sec=1.0)
        self.assertEqual(sample_period(vlm, duration_sec=5.0), SHORT_CLIP_SAMPLE_SEC)
        self.assertEqual(sample_period(vlm, duration_sec=60.0), 1.0)
        self.assertEqual(sample_period(vlm, duration_sec=None), 1.0)        # live stream
        self.assertEqual(sample_period(vlm, duration_sec=60.0, requested=2.0), 2.0)
        self.assertEqual(sample_period(vlm, duration_sec=5.0, requested=0.25), 0.25)
        self.assertEqual(sample_period(_fake_model("mobilenet_v3_large"), duration_sec=5.0), 0.0)


@unittest.skipUnless(os.getenv("RUN_VLM_TESTS") and vlm_available(), "set RUN_VLM_TESTS=1 with the VLM installed")
class VLMSmokeTests(unittest.TestCase):
    """Loads the real model (about 1 min the first time): python -m unittest tests.test_detector"""

    def test_real_model_separates_crash_from_normal_frames(self):
        model = load_detector("vlm")
        acc = model.predict_batch(_sample("Accident", 4)).mean()
        non = model.predict_batch(_sample("Non Accident", 4)).mean()
        self.assertGreater(acc, non)


def _sample(cls, n=12):
    files = sorted((ROOT / "data" / "test" / cls).glob("*.jpg"))[:n]
    return [cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR) for f in files]


@unittest.skipUnless((ROOT / "data" / "test" / "Accident").is_dir(), "dataset not present")
class ClassifierOrientationTests(unittest.TestCase):
    """Guards against reading the wrong softmax index (P(no accident) as P(accident))."""

    def _check(self, path):
        clf = AccidentClassifier(path)
        acc = clf.predict_batch(_sample("Accident")).mean()
        non = clf.predict_batch(_sample("Non Accident")).mean()
        self.assertGreater(acc, 0.5, f"{path.name}: accident frames scored {acc:.2f}")
        self.assertLess(non, 0.5, f"{path.name}: normal frames scored {non:.2f}")

    @unittest.skipUnless((ROOT / "saved_models/accident_model.pth").exists(), "legacy model missing")
    def test_legacy_model(self):
        self._check(ROOT / "saved_models/accident_model.pth")

    @unittest.skipUnless((ROOT / "saved_models/accident_mobilenetv3.pth").exists(), "new model missing")
    def test_mobilenet_model(self):
        self._check(ROOT / "saved_models/accident_mobilenetv3.pth")


if __name__ == "__main__":
    unittest.main()
