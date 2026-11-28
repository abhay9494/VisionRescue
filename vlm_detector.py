"""Vision-language accident judge: Qwen3.5 running locally through OpenVINO.

Instead of a small CNN that has only seen ~30 CCTV clips, every analysed frame
is shown to Qwen3.5, a vision-language model trained on billions of image-text
pairs, together with a precise question ("is a road accident visible...?").
The model's probability of answering "Yes" is used as P(accident). Because it
reasons about the scene (crashed or overturned vehicles, debris, a collision in
progress) rather than matching the look of its training clips, it carries over
to dashcam, CCTV, drone and phone footage it has never seen, and it says "No"
to look-alikes that fool frame classifiers (ambulances, police lights, traffic
jams, parked cars).

Everything runs on this machine: the weights live in models/ and inference uses
Intel OpenVINO on the integrated GPU (Iris Xe) when present, else the CPU.
Nothing is sent over the network.

    python download_model.py          # once: fetch the model into models/
    python detector.py clip.mp4       # per-second scores and detected events
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent

# Hugging Face repository -> folder under models/. The first entry is the default.
VLM_MODELS = {
    "OpenVINO/Qwen3.5-2B-int8-ov": "qwen3.5-2b-int8-ov",
}
DEFAULT_VLM_REPO = next(iter(VLM_MODELS))

# Two differently worded questions. The first is a broad screen; the second, asked
# only when the first is not clearly "No", is strict about look-alikes (emergency
# crews, jams, parked cars). A frame's score is the geometric mean of the two
# answers, so an alarm needs both to agree. On the 90-video benchmark this cut the
# highest score of any normal video from 0.83 to 0.48 while real crashes kept
# 0.58-0.98 (your own crash videos 0.86+).
ACCIDENT_PROMPT = (
    "Look carefully at this image from a video. Is a road/vehicle accident happening or visible "
    "(for example a collision or crash between vehicles, a vehicle hitting a person, object or barrier, "
    "or a crashed, overturned, burning or badly damaged vehicle on or beside the road)? "
    "Normal driving, traffic jams, parked cars, or emergency vehicles without a visible crash do not count. "
    "Answer with Yes or No."
)
CONFIRM_PROMPT = (
    "You are monitoring road camera footage. Answer Yes only if this image clearly shows a road accident: "
    "vehicles colliding or having just collided, a vehicle crashing into something or someone, a vehicle "
    "overturned or on fire, or wrecked vehicles and crash debris. Answer No for normal traffic, stopped or "
    "parked vehicles, traffic jams, road works, and emergency services (ambulance, police, fire crews) when "
    "no crashed vehicle is visible. Does this image show a road accident? Answer Yes or No."
)
# Below this first answer the frame is clearly normal and the second question is
# skipped (saves ~half the time on normal footage). Any threshold >= 0.55 is
# unaffected: sqrt(0.3 * 1.0) < 0.55.
CONFIRM_GATE = 0.3

# Longest image side handed to the model. On the 90-video benchmark 768 px caught
# far more distant CCTV crashes than 448 px (small cars keep enough pixels) for
# ~2-2.5 s per frame on an Iris Xe iGPU instead of ~1 s. VLM_MAX_SIDE overrides.
DEFAULT_MAX_SIDE = int(os.getenv("VLM_MAX_SIDE", "768") or 768)


def default_vlm_dir(repo: str = DEFAULT_VLM_REPO) -> Path:
    return PROJECT_DIR / "models" / VLM_MODELS.get(repo, repo.split("/")[-1].lower())


def resolve_vlm_dir(explicit: str | os.PathLike | None = None) -> Path:
    """VLM_MODEL_DIR from the environment wins, then the bundled default folder."""
    candidate = str(explicit or os.getenv("VLM_MODEL_DIR", "")).strip()
    if candidate:
        p = Path(candidate)
        return p if p.is_absolute() else PROJECT_DIR / p
    return default_vlm_dir()


def vlm_available(model_dir: Path | None = None) -> bool:
    """True when the OpenVINO runtime is installed and the model files are present."""
    model_dir = model_dir or resolve_vlm_dir()
    if not (model_dir / "openvino_language_model.xml").exists():
        return False
    try:
        import openvino_genai  # noqa: F401
    except ImportError:
        return False
    return True


def chat_prompt(question: str) -> str:
    """One user turn holding the image and the question, with Qwen's thinking switched off.

    Written out instead of relying on the bundled chat template because some
    Qwen3.5 sizes (4B and up) default to a long "thinking" answer, which would
    put prose instead of Yes/No in the first output token.
    """
    return ("<|im_start|>user\n<ov_genai_image_0>" + question + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def p_yes_from_answer(text: str, logprob: float) -> float:
    """P("Yes") from the model's one-token answer and that token's log-probability.

    The model puts essentially all its probability on "Yes" or "No", so when it
    answers "No" with probability p, P(Yes) is 1 - p.
    """
    p = math.exp(min(0.0, float(logprob)))
    word = text.strip().lower()
    if word.startswith("yes"):
        return p
    if word.startswith("no"):
        return 1.0 - p
    return 0.5  # anything else: undecided


def combine_scores(p_scene: float, p_confirm: float | None) -> float:
    """Frame score from the two answers: their geometric mean, or the first alone when
    the second was skipped (first answer below CONFIRM_GATE, so the frame is normal)."""
    if p_confirm is None:
        return float(p_scene)
    return math.sqrt(max(0.0, p_scene) * max(0.0, p_confirm))


def pick_device(requested: str | None = None) -> str:
    """GPU (Intel iGPU/dGPU) when OpenVINO sees one, else CPU. VLM_DEVICE overrides."""
    requested = (requested or os.getenv("VLM_DEVICE", "") or "AUTO").strip().upper()
    if requested != "AUTO":
        return requested
    import openvino as ov

    return "GPU" if any(d.startswith("GPU") for d in ov.Core().available_devices) else "CPU"


class VLMAccidentJudge:
    """Scores BGR frames (as read by OpenCV) with P(accident) using a local VLM.

    Exposes the same ``info`` / ``predict`` / ``predict_batch`` interface as
    detector.AccidentClassifier, so the app and the CLI can use either.
    """

    def __init__(self, model_dir: str | os.PathLike | None = None, device: str | None = None,
                 max_side: int = DEFAULT_MAX_SIDE, prompt: str = ACCIDENT_PROMPT,
                 confirm_prompt: str | None = CONFIRM_PROMPT, confirm_gate: float = CONFIRM_GATE):
        import openvino as ov
        import openvino_genai as og

        from detector import ModelInfo, VLM_EVENT_DEFAULTS

        self.model_dir = resolve_vlm_dir(model_dir)
        if not (self.model_dir / "openvino_language_model.xml").exists():
            raise FileNotFoundError(
                f"VLM not found in {self.model_dir}. Run `python download_model.py` once.")
        self.device = pick_device(device)
        self.max_side = int(max_side)
        self.prompt = prompt
        self._ov = ov
        cache_dir = self.model_dir / ".ov_cache"  # compiled-kernel cache: later loads take seconds
        try:
            self.pipe = og.VLMPipeline(str(self.model_dir), self.device, CACHE_DIR=str(cache_dir))
        except Exception:
            if self.device == "CPU":
                raise
            self.device = "CPU"  # GPU driver problem: fall back rather than fail
            self.pipe = og.VLMPipeline(str(self.model_dir), "CPU", CACHE_DIR=str(cache_dir))

        cfg = og.GenerationConfig()
        cfg.max_new_tokens = 1      # we only need the first answer token
        cfg.do_sample = False
        cfg.logprobs = 1            # -> results.scores holds that token's log-probability
        cfg.apply_chat_template = False  # we write the chat turn ourselves (see chat_prompt)
        self._cfg = cfg
        self._chat = chat_prompt(self.prompt)
        self._confirm_chat = chat_prompt(confirm_prompt) if confirm_prompt else None
        self.confirm_gate = float(confirm_gate)
        self.last_answers: tuple[float, float | None] = (0.0, None)  # (first, second) for the UI
        # Identifies how scores are produced, so cached scores (evaluate.py) are not mixed up
        self.score_tag = f"qwen3.5-vlm-{self.max_side}px-{'2q' if self._confirm_chat else '1q'}"

        name = self.model_dir.name
        self.info = ModelInfo(
            arch="qwen3.5-vlm", input_hw=(self.max_side, self.max_side), mean=(0.5,) * 3, std=(0.5,) * 3,
            accident_index=0, threshold=VLM_EVENT_DEFAULTS["threshold"], metrics={},
            name=f"Qwen3.5 VLM ({name}, OpenVINO {self.device})", sample_sec=VLM_EVENT_DEFAULTS["sample_sec"],
        )

    def _tensor(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        s = self.max_side / max(h, w)
        img = frame_bgr
        if s < 1:
            img = cv2.resize(frame_bgr, (max(32, round(w * s)), max(32, round(h * s))), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[None])
        return self._ov.Tensor(rgb)

    def _ask(self, chat: str, image) -> float:
        r = self.pipe.generate(chat, images=[image], generation_config=self._cfg)
        return p_yes_from_answer(r.texts[0], r.scores[0])

    def answers(self, frame_bgr: np.ndarray) -> tuple[float, float | None]:
        """P(Yes) for the screening question and, unless it is clearly No, the strict one."""
        image = self._tensor(frame_bgr)
        p_scene = self._ask(self._chat, image)
        p_confirm = None
        if self._confirm_chat is not None and p_scene >= self.confirm_gate:
            p_confirm = self._ask(self._confirm_chat, image)
        self.last_answers = (p_scene, p_confirm)
        return p_scene, p_confirm

    def predict(self, frame_bgr: np.ndarray) -> float:
        """P(accident) of one frame: both questions combined (see combine_scores)."""
        return combine_scores(*self.answers(frame_bgr))

    def predict_batch(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        return np.asarray([self.predict(f) for f in frames_bgr], dtype=np.float32)
