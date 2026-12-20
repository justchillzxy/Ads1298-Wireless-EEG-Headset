"""State classifier: threshold rules by default, StandardScaler + LDA once trained."""

from collections import Counter, deque
from dataclasses import dataclass
import math
import threading
from typing import Deque, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    BLINK_HOLD_TICKS,
    BLINK_PEAK_THRESHOLD_UV,
    BLINK_THRESHOLD_MAX_UV,
    BLINK_THRESHOLD_MIN_UV,
    CHANNEL_NAMES,
    CLASSIFIER_SMOOTHING_WINDOW,
    EMG_BETA_RATIO_CEILING,
    EMG_RATIO_CEILING_MAX,
    EMG_RATIO_CEILING_MIN,
    FOCUS_INDEX_THRESHOLD,
    FOCUS_THRESHOLD_MAX,
    FOCUS_THRESHOLD_MIN,
    LATERALIZATION_THRESHOLD,
    LDA_MIN_CONFIDENCE,
    MOTOR_LEFT,
    MOTOR_RIGHT,
    POST_BLINK_BLANK_TICKS,
    STATE_BLINK,
    STATE_FOCUS,
    STATE_LEFT,
    STATE_NEUTRAL_HOVER,
    STATE_REST,
    STATE_RIGHT,
)
from core.dsp import EEGFeatures


@dataclass
class ClassificationResult:
    state: str        # smoothed output
    raw_state: str    # this tick's unsmoothed decision
    confidence: float
    mode: str         # "SAFETY_LOCK", "RULE" or "LDA"


def _clamp_finite(value: float, lo: float, hi: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be a boolean")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return max(lo, min(hi, val))


class BCIClassifier:
    def __init__(
        self,
        blink_threshold_uv: float = BLINK_PEAK_THRESHOLD_UV,
        focus_threshold: float = FOCUS_INDEX_THRESHOLD,
        lateralization_threshold: float = LATERALIZATION_THRESHOLD,
        emg_ratio_ceiling: float = EMG_BETA_RATIO_CEILING,
        smoothing_window: int = CLASSIFIER_SMOOTHING_WINDOW,
        blink_hold_ticks: int = BLINK_HOLD_TICKS,
        post_blink_blank_ticks: int = POST_BLINK_BLANK_TICKS,
        lda_min_confidence: float = LDA_MIN_CONFIDENCE,
    ) -> None:
        if (
            isinstance(smoothing_window, bool)
            or isinstance(blink_hold_ticks, bool)
            or isinstance(post_blink_blank_ticks, bool)
        ):
            raise ValueError("tick/window counts must be integers, not bool")
        self._lock = threading.Lock()
        self.blink_threshold_uv = _clamp_finite(
            blink_threshold_uv, BLINK_THRESHOLD_MIN_UV, BLINK_THRESHOLD_MAX_UV, "blink_threshold_uv"
        )
        self.focus_threshold = _clamp_finite(
            focus_threshold, FOCUS_THRESHOLD_MIN, FOCUS_THRESHOLD_MAX, "focus_threshold"
        )
        self.lateralization_threshold = _clamp_finite(
            lateralization_threshold, 0.05, 0.95, "lateralization_threshold"
        )
        self.emg_ratio_ceiling = _clamp_finite(
            emg_ratio_ceiling, EMG_RATIO_CEILING_MIN, EMG_RATIO_CEILING_MAX, "emg_ratio_ceiling"
        )
        self.lda_min_confidence = _clamp_finite(lda_min_confidence, 0.0, 1.0, "lda_min_confidence")
        self.blink_hold_ticks = max(1, int(blink_hold_ticks))
        self.post_blink_blank_ticks = max(0, int(post_blink_blank_ticks))

        self.pipeline = self._make_pipeline()
        self.is_fitted = False
        self.use_ml = False
        self.last_cv_accuracy: float = 0.0

        self._c3_baseline: float = 1.0
        self._c4_baseline: float = 1.0
        self._has_rest_baseline: bool = False

        self._history: Deque[str] = deque(maxlen=max(1, int(smoothing_window)))
        self._last_state = STATE_REST
        self._blink_hold = 0
        self._blink_hold_conf = 0.0
        self._post_blink_blank = 0

    @staticmethod
    def _make_pipeline() -> Pipeline:
        return Pipeline(
            [("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]
        )

    def _reset_unlocked(self) -> None:
        self._history.clear()
        self._last_state = STATE_REST
        self._blink_hold = 0
        self._blink_hold_conf = 0.0
        self._post_blink_blank = 0

    def reset(self) -> None:
        with self._lock:
            self._reset_unlocked()

    @property
    def rest_baseline(self) -> Tuple[float, float]:
        with self._lock:
            return (self._c3_baseline, self._c4_baseline)

    @property
    def has_rest_baseline(self) -> bool:
        with self._lock:
            return self._has_rest_baseline

    def set_rest_baseline(self, c3_power: float, c4_power: float) -> Tuple[float, float]:
        if isinstance(c3_power, bool) or isinstance(c4_power, bool):
            raise ValueError("rest baseline powers must not be booleans")
        c3 = float(c3_power)
        c4 = float(c4_power)
        if not (math.isfinite(c3) and math.isfinite(c4)) or c3 <= 0.0 or c4 <= 0.0:
            raise ValueError(f"rest baseline powers must be finite and > 0, got ({c3_power!r}, {c4_power!r})")
        with self._lock:
            self._c3_baseline = c3
            self._c4_baseline = c4
            self._has_rest_baseline = True
            return (self._c3_baseline, self._c4_baseline)

    def clear_rest_baseline(self) -> None:
        with self._lock:
            self._c3_baseline = 1.0
            self._c4_baseline = 1.0
            self._has_rest_baseline = False

    def clear_model(self) -> None:
        with self._lock:
            self.use_ml = False
            self.is_fitted = False
            self._reset_unlocked()

    def set_blink_threshold_uv(self, threshold_uv: float) -> float:
        clamped = _clamp_finite(
            threshold_uv, BLINK_THRESHOLD_MIN_UV, BLINK_THRESHOLD_MAX_UV, "blink_threshold_uv"
        )
        with self._lock:
            self.blink_threshold_uv = clamped
            return self.blink_threshold_uv

    def set_focus_threshold(self, threshold: float) -> float:
        clamped = _clamp_finite(threshold, FOCUS_THRESHOLD_MIN, FOCUS_THRESHOLD_MAX, "focus_threshold")
        with self._lock:
            self.focus_threshold = clamped
            return self.focus_threshold

    def set_emg_ratio_ceiling(self, ceiling: float) -> float:
        clamped = _clamp_finite(ceiling, EMG_RATIO_CEILING_MIN, EMG_RATIO_CEILING_MAX, "emg_ratio_ceiling")
        with self._lock:
            self.emg_ratio_ceiling = clamped
            return self.emg_ratio_ceiling

    def fit(self, X: np.ndarray, y: Sequence[str], n_blocks: int = 5) -> float:
        """Train the LDA on (n, 35) feature vectors; returns chronological block-CV accuracy."""
        raw_x = np.asarray(X)
        if raw_x.dtype == np.bool_:
            raise ValueError("X must be numeric, not bool")
        X_arr = raw_x.astype(np.float64, copy=False)
        labels = np.asarray(list(y), dtype=str)
        if X_arr.ndim != 2 or X_arr.shape[0] != labels.shape[0] or X_arr.shape[0] == 0:
            raise ValueError("X must be non-empty 2-D with one row per label")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("X must contain only finite values")
        unique_classes, class_counts = np.unique(labels, return_counts=True)
        if unique_classes.size < 2:
            raise ValueError("need at least two classes")

        # Contiguous chronological per-class blocks with an edge embargo gap prevent
        # 98%-overlapping 50 Hz sliding windows from leaking across train/validation boundaries.
        min_cls = int(class_counts.min())
        k = min(max(2, int(n_blocks)), min_cls)
        embargo = min(50, min_cls // 10)
        cv_score: float
        if min_cls >= 2 and k >= 2:
            per_class_blocks = {cls: np.array_split(np.flatnonzero(labels == cls), k) for cls in unique_classes}
            fold_scores: List[float] = []
            for fold_i in range(k):
                val_idx = np.concatenate([per_class_blocks[cls][fold_i] for cls in unique_classes])
                if val_idx.size == 0:
                    continue
                val_mask = np.zeros(X_arr.shape[0], dtype=bool)
                val_mask[val_idx] = True
                train_mask = ~val_mask
                if embargo > 0:
                    purged_mask = train_mask.copy()
                    padded = np.concatenate(([False], val_mask, [False]))
                    edges = np.flatnonzero(padded[1:] != padded[:-1])
                    for r_start, r_end in zip(edges[0::2], edges[1::2]):
                        lo = max(0, int(r_start) - embargo)
                        hi = min(X_arr.shape[0], int(r_end) + embargo)
                        purged_mask[lo:hi] = False
                    if np.unique(labels[purged_mask]).size == unique_classes.size:
                        train_mask = purged_mask
                if np.unique(labels[train_mask]).size < unique_classes.size:
                    continue
                fold_pipe = self._make_pipeline()
                fold_pipe.fit(X_arr[train_mask], labels[train_mask])
                fold_scores.append(float(fold_pipe.score(X_arr[val_idx], labels[val_idx])))
            cv_score = float(np.mean(fold_scores)) if fold_scores else float("nan")
        else:
            cv_score = float("nan")

        final_pipe = self._make_pipeline()
        final_pipe.fit(X_arr, labels)
        if not math.isfinite(cv_score):
            cv_score = float(final_pipe.score(X_arr, labels))

        with self._lock:
            self.pipeline = final_pipe
            self.is_fitted = True
            self.use_ml = True
            self.last_cv_accuracy = cv_score
            self._reset_unlocked()
            return cv_score

    def save_model(self, path: str) -> None:
        with self._lock:
            if not self.is_fitted:
                raise RuntimeError("model has not been trained")
            payload = {
                "pipeline": self.pipeline,
                "blink_threshold_uv": self.blink_threshold_uv,
                "focus_threshold": self.focus_threshold,
                "lateralization_threshold": self.lateralization_threshold,
                "emg_ratio_ceiling": self.emg_ratio_ceiling,
                "lda_min_confidence": self.lda_min_confidence,
                "has_rest_baseline": self._has_rest_baseline,
                "c3_baseline": self._c3_baseline,
                "c4_baseline": self._c4_baseline,
            }
        joblib.dump(payload, path)

    def load_model(self, path: str) -> None:
        payload = joblib.load(path)
        with self._lock:
            blink_thr = self.blink_threshold_uv
            focus_thr = self.focus_threshold
            lat_thr = self.lateralization_threshold
            emg_ceil = self.emg_ratio_ceiling
            lda_conf = self.lda_min_confidence
            c3_base = 1.0
            c4_base = 1.0
            has_base = False

            if isinstance(payload, Pipeline):
                cand = payload
                if not (hasattr(cand, "predict_proba") and hasattr(cand, "classes_")):
                    raise ValueError(f"loaded pipeline is missing predict_proba/classes_: {path}")
            elif isinstance(payload, dict) and "pipeline" in payload:
                cand = payload["pipeline"]
                if not (hasattr(cand, "predict_proba") and hasattr(cand, "classes_")):
                    raise ValueError(f"loaded pipeline is missing predict_proba/classes_: {path}")
                if "blink_threshold_uv" in payload:
                    blink_thr = _clamp_finite(
                        payload["blink_threshold_uv"],
                        BLINK_THRESHOLD_MIN_UV,
                        BLINK_THRESHOLD_MAX_UV,
                        "blink_threshold_uv",
                    )
                if "focus_threshold" in payload:
                    focus_thr = _clamp_finite(
                        payload["focus_threshold"],
                        FOCUS_THRESHOLD_MIN,
                        FOCUS_THRESHOLD_MAX,
                        "focus_threshold",
                    )
                if "lateralization_threshold" in payload:
                    lat_thr = _clamp_finite(
                        payload["lateralization_threshold"],
                        0.05,
                        0.95,
                        "lateralization_threshold",
                    )
                if "emg_ratio_ceiling" in payload:
                    emg_ceil = _clamp_finite(
                        payload["emg_ratio_ceiling"],
                        EMG_RATIO_CEILING_MIN,
                        EMG_RATIO_CEILING_MAX,
                        "emg_ratio_ceiling",
                    )
                if "lda_min_confidence" in payload:
                    lda_conf = _clamp_finite(payload["lda_min_confidence"], 0.0, 1.0, "lda_min_confidence")
                if payload.get("has_rest_baseline"):
                    raw_c3 = payload.get("c3_baseline", 1.0)
                    raw_c4 = payload.get("c4_baseline", 1.0)
                    if (
                        isinstance(raw_c3, bool)
                        or isinstance(raw_c4, bool)
                        or not math.isfinite(float(raw_c3))
                        or not math.isfinite(float(raw_c4))
                        or float(raw_c3) <= 0.0
                        or float(raw_c4) <= 0.0
                    ):
                        raise ValueError(f"invalid rest baseline in model file: {path}")
                    c3_base = float(raw_c3)
                    c4_base = float(raw_c4)
                    has_base = True
            else:
                raise ValueError(f"unrecognised model file: {path}")

            # Commit all validated fields atomically so a malformed payload leaves prior state untouched.
            self.pipeline = cand
            self.blink_threshold_uv = blink_thr
            self.focus_threshold = focus_thr
            self.lateralization_threshold = lat_thr
            self.emg_ratio_ceiling = emg_ceil
            self.lda_min_confidence = lda_conf
            self._c3_baseline = c3_base
            self._c4_baseline = c4_base
            self._has_rest_baseline = has_base
            self.is_fitted = True
            self.use_ml = True
            self._reset_unlocked()

    def effective_lateralization(self, features: EEGFeatures) -> float:
        with self._lock:
            return self._effective_lateralization(features)

    def _effective_lateralization(self, features: EEGFeatures) -> float:
        if not self._has_rest_baseline:
            return float(features.lateralization_index)
        c3 = float(features.c3_mu_beta)
        c4 = float(features.c4_mu_beta)
        if c3 <= 0.0 and c4 <= 0.0 and isinstance(features.bandpowers, dict):
            alpha = features.bandpowers.get("alpha")
            beta = features.bandpowers.get("beta")
            if alpha is not None and beta is not None and MOTOR_LEFT in CHANNEL_NAMES and MOTOR_RIGHT in CHANNEL_NAMES:
                i_c3 = CHANNEL_NAMES.index(MOTOR_LEFT)
                i_c4 = CHANNEL_NAMES.index(MOTOR_RIGHT)
                if alpha.size > max(i_c3, i_c4) and beta.size > max(i_c3, i_c4):
                    c3 = float(alpha[i_c3] + beta[i_c3])
                    c4 = float(alpha[i_c4] + beta[i_c4])
        if c3 <= 0.0 and c4 <= 0.0:
            return float(features.lateralization_index)
        c3_norm = c3 / max(self._c3_baseline, 1e-12)
        c4_norm = c4 / max(self._c4_baseline, 1e-12)
        return float((c3_norm - c4_norm) / max(c3_norm + c4_norm, 1e-12))

    def _blink(self, features: EEGFeatures, mode: str, floor: float) -> ClassificationResult:
        conf = max(floor, min(1.0, features.blink_peak_uv / (self.blink_threshold_uv * 1.6)))
        return ClassificationResult(STATE_BLINK, STATE_BLINK, conf, mode)

    def _predict_rule(self, features: EEGFeatures) -> ClassificationResult:
        if features.blink_peak_uv >= self.blink_threshold_uv:
            return self._blink(features, "RULE", 0.65)

        if features.emg_ratio >= self.emg_ratio_ceiling:
            return ClassificationResult(STATE_REST, STATE_REST, 0.80, "RULE")

        lat = self._effective_lateralization(features)
        if abs(lat) >= self.lateralization_threshold:
            state = STATE_LEFT if lat > 0 else STATE_RIGHT
            conf = max(0.6, min(1.0, abs(lat) / (2.0 * self.lateralization_threshold)))
            return ClassificationResult(state, state, conf, "RULE")

        if features.focus_index >= self.focus_threshold:
            conf = max(0.6, min(1.0, features.focus_index / (2.0 * self.focus_threshold)))
            return ClassificationResult(STATE_FOCUS, STATE_FOCUS, conf, "RULE")

        return ClassificationResult(STATE_REST, STATE_REST, 0.85, "RULE")

    def _predict_lda(self, features: EEGFeatures) -> ClassificationResult:
        if features.blink_peak_uv >= self.blink_threshold_uv:
            return self._blink(features, "LDA", 0.7)
        vec = np.asarray(features.feature_vector, dtype=np.float64).reshape(1, -1)
        expected_dim = getattr(self.pipeline, "n_features_in_", None)
        if not np.all(np.isfinite(vec)) or (expected_dim is not None and vec.shape[1] != int(expected_dim)):
            return ClassificationResult(STATE_REST, STATE_REST, 0.50, "LDA")
        probs = self.pipeline.predict_proba(vec)[0]
        best = int(np.argmax(probs))
        conf = float(probs[best])
        state = str(self.pipeline.classes_[best])
        if state in (STATE_FOCUS, STATE_LEFT, STATE_RIGHT) and features.emg_ratio >= self.emg_ratio_ceiling:
            return ClassificationResult(STATE_REST, STATE_REST, 0.75, "LDA")
        if conf < self.lda_min_confidence:
            return ClassificationResult(STATE_REST, STATE_REST, conf, "LDA")
        return ClassificationResult(state, state, conf, "LDA")

    def predict(self, features: EEGFeatures, safety_ok: bool = True) -> ClassificationResult:
        with self._lock:
            if not safety_ok:
                self._reset_unlocked()
                self._last_state = STATE_NEUTRAL_HOVER
                return ClassificationResult(STATE_NEUTRAL_HOVER, STATE_NEUTRAL_HOVER, 1.0, "SAFETY_LOCK")

            raw = self._predict_lda(features) if (self.use_ml and self.is_fitted) else self._predict_rule(features)

            if raw.raw_state == STATE_BLINK:
                self._history.clear()
                self._blink_hold = self.blink_hold_ticks
                self._blink_hold_conf = raw.confidence
                self._post_blink_blank = 0
                self._last_state = STATE_BLINK
                return raw
            if self._blink_hold > 1:
                self._blink_hold -= 1
                return ClassificationResult(STATE_BLINK, raw.raw_state, self._blink_hold_conf, raw.mode)
            if self._blink_hold == 1:
                self._blink_hold = 0
                self._blink_hold_conf = 0.0
                self._post_blink_blank = self.post_blink_blank_ticks
            if self._post_blink_blank > 0:
                self._post_blink_blank -= 1
                self._history.clear()
                self._last_state = STATE_REST
                return ClassificationResult(STATE_REST, raw.raw_state, raw.confidence, raw.mode)

            self._history.append(raw.raw_state)
            counts = Counter(self._history)
            win_cap = self._history.maxlen or 1
            min_dwell = (win_cap // 2) + 1
            top = max(counts.values())
            leaders = [s for s, c in counts.items() if c == top]
            if len(leaders) == 1:
                candidate = leaders[0]
            elif self._last_state in leaders:
                candidate = self._last_state
            else:
                candidate = raw.raw_state

            # Require min_dwell majority ticks before emitting an active non-REST command after _history clears.
            if candidate != STATE_REST and counts[candidate] < min_dwell:
                if self._last_state != STATE_REST and counts.get(self._last_state, 0) >= min_dwell:
                    state = self._last_state
                else:
                    state = STATE_REST
            else:
                state = candidate

            self._last_state = state
            return ClassificationResult(state, raw.raw_state, raw.confidence, raw.mode)
