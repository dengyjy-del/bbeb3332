# src/bot/learning.py
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import Settings
from .episode_store import EpisodeStore


# ============================================================
#  Public models
# ============================================================


@dataclass(frozen=True)
class LearningPrediction:
    """kNN prediction overlay.

    Backward-compatible fields:
      - prob_pump / prob_dump: 24h probabilities for primary thresholds
      - expected_max_up_24h / expected_max_down_24h: neighbor means for 24h

    Extended fields:
      - pump_probs[horizon][threshold]: probabilities for multiple horizons/thresholds
      - dump_probs[horizon]: probabilities for multiple horizons (single dump threshold)
      - expected_max_up[horizon], expected_max_down[horizon]: neighbor means per horizon
    """

    prob_pump: float
    prob_dump: float
    expected_max_up_24h: float
    expected_max_down_24h: float
    neighbors: List[Dict[str, Any]]

    pump_probs: Dict[str, Dict[str, float]]
    dump_probs: Dict[str, float]
    expected_max_up: Dict[str, float]
    expected_max_down: Dict[str, float]


# ============================================================
#  Payload extraction (nested + flat + aliases)
# ============================================================


_KEY_ALIASES: Dict[str, List[str]] = {
    # delta naming
    "dt.cum_delta_60m": ["dt.cumulative_delta_60m", "dt.cumDelta60m", "dt.cum_delta"],
    "dt.cvd_slope_30m": ["dt.cvdSlope30m", "dt.cvd_slope30m", "dt.cvd_slope_0_5h"],
    "dt.cvd_slope_60m": ["dt.cvdSlope60m", "dt.cvd_slope60m", "dt.cvd_slope_1h"],
    "dt.divergence_flags": ["dt.div_flags", "dt.divergence", "dt.divergenceFlags"],
    # futures naming
    "fut.oi": ["fut.open_interest", "fut.openInterest", "fut.oi_usd"],
    "fut.oi_change_5m": ["fut.open_interest_change_5m"],
    "fut.oi_change_15m": ["fut.open_interest_change_15m"],
    "fut.oi_change_60m": ["fut.open_interest_change_60m"],
    "fut.oi_zscore": ["fut.open_interest_zscore", "fut.oi_z"],
    "fut.funding_rate": ["fut.funding", "fut.fundingRate"],
    "fut.funding_z": ["fut.funding_extreme_score", "fut.funding_zscore"],
    "fut.basis_percent": ["fut.basis", "fut.basis_pct"],
    "fut.basis_change_15m": ["fut.basis_delta_15m"],
    "fut.oi_to_price_ratio_15m": ["fut.oi_price_ratio_15m", "fut.oi_to_px_ratio_15m"],
    "fut.oi_to_price_ratio_60m": ["fut.oi_price_ratio_60m", "fut.oi_to_px_ratio_60m"],
    "fut.oi_accumulation_score": ["fut.oi_accum_score", "fut.oiAccumulationScore"],
    "fut.funding_change_30m": ["fut.funding_delta_30m", "fut.fundingChange30m"],
    "fut.funding_turn_flag": ["fut.funding_turn", "fut.fundingTurnFlag"],
    # liquidation (legacy short keys) + new 1m keys
    "fut.long_liq_5m": ["fut.long_liquidation_volume_5m", "fut.longLiq5m", "fut.long_liq_usdt_5m"],
    "fut.long_liq_15m": ["fut.long_liquidation_volume_15m", "fut.longLiq15m", "fut.long_liq_usdt_15m"],
    "fut.liq_long_1m_usdt": ["fut.liq_long_1m", "fut.liqLong1mUsdt", "fut.liq_long_60s_usdt"],
    "fut.liq_short_1m_usdt": ["fut.liq_short_1m", "fut.liqShort1mUsdt", "fut.liq_short_60s_usdt"],
    # volume naming
    "pv.volume_24h": ["pv.volume_24h_quote", "pv.volume_24h_usdt", "pv.vol_24h"],
    # NEW: POC location
    "pv.poc_location": ["pv.poc_loc", "pv.pocLocation", "pv.poc_location_0_1"],
    # orderbook naming
    "ob.spread_percent": ["ob.spread_pct", "ob.spread"],
    "ob.wall_persistence_bid_s": ["ob.wall_persist_bid_s", "ob.bid_wall_persistence_s"],
    "ob.wall_persistence_ask_s": ["ob.wall_persist_ask_s", "ob.ask_wall_persistence_s"],
    "ob.wall_pull_event": ["ob.wall_pull", "ob.wallPullEvent"],
    # NEW: refill rate
    "ob.depth_refill_rate": ["ob.refill_rate", "ob.depthRefillRate", "ob.refill_rate_usdt_s", "ob.refill_rate_usdt_min"],
    # context naming
    "ctx.btc_ret_5m": ["ctx.btc_ret5m", "ctx.btc_return_5m"],
    "ctx.alt_btc_divergence_1h": ["ctx.alt_btc_div_1h", "ctx.alt_btc_divergence_60m"],
    "ctx.correlation_short_window": ["ctx.corr_short", "ctx.corr_short_window"],
    "ctx.market_volatility_regime": ["ctx.mkt_vol_regime", "ctx.market_vol_regime"],
    "ctx.distance_to_recent_high": ["ctx.dist_to_high", "ctx.distance_high"],
    "ctx.distance_to_recent_low": ["ctx.dist_to_low", "ctx.distance_low"],
    "ctx.breakout_pressure": ["ctx.break_pressure", "ctx.breakoutPressure"],
    "ctx.volume_to_range_ratio": ["ctx.vol_to_range", "ctx.volume_range_ratio"],
    "ctx.price_impact": ["ctx.impact", "ctx.priceImpact"],
    "ctx.compression": ["ctx.compress", "ctx.compression_score"],
    # volatility extras (if stored under vol.*)
    "vol.atr_15m": ["vol.atr15m"],
    "vol.sigma_15m": ["vol.sigma15m"],
    "vol.compression": ["vol.compress", "vol.compression_score"],
    "vol.volume_to_range_ratio": ["vol.vol_to_range", "vol.volume_range_ratio"],
    "vol.price_impact": ["vol.impact", "vol.priceImpact"],
}

# Categorical encoders (string -> numeric). Missing/unknown => 0.0
_CATEGORICAL_MAP: Dict[str, Dict[str, float]] = {
    # analytics.py sets "low" | "normal" | "high"
    "ctx.market_volatility_regime": {"low": -1.0, "normal": 0.0, "high": 1.0},
}


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if v != v:  # NaN
            return default
        if v in (float("inf"), float("-inf")):
            return default
        return v
    except Exception:
        return default


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _encode_categorical(key: str, raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if key not in _CATEGORICAL_MAP:
        return None
    if isinstance(raw, str):
        v = _CATEGORICAL_MAP[key].get(raw.strip().lower())
        return v
    try:
        return float(raw)
    except Exception:
        return None


def _extract_from_payload(payload: Dict[str, Any], key: str) -> Optional[float]:
    """
    Пытаемся извлечь значение feature по ключу вида:
      - flat: "pv.ret_1m"
      - nested: payload["pv"]["ret_1m"]
    Поддерживаем алиасы _KEY_ALIASES.
    """
    if not payload:
        return None

    def _postprocess(k: str, v: Any) -> Optional[float]:
        cat = _encode_categorical(k, v)
        if cat is not None:
            return cat
        return _safe_float(v, None)  # type: ignore[arg-type]

    # 1) прямой flat ключ
    if key in payload:
        return _postprocess(key, payload.get(key))

    # 2) alias keys (flat)
    for alias in _KEY_ALIASES.get(key, []):
        if alias in payload:
            return _postprocess(key, payload.get(alias))

    # 3) nested: "pv.ret_1m" -> payload["pv"]["ret_1m"]
    if "." in key:
        a, b = key.split(".", 1)
        obj = payload.get(a)
        if isinstance(obj, dict) and b in obj:
            return _postprocess(key, obj.get(b))

        for alias in _KEY_ALIASES.get(key, []):
            if "." in alias:
                aa, bb = alias.split(".", 1)
                obj2 = payload.get(aa)
                if isinstance(obj2, dict) and bb in obj2:
                    return _postprocess(key, obj2.get(bb))

    return None


def _flatten_payload_to_vector(payload: Dict[str, Any], keys: List[str]) -> List[float]:
    out: List[float] = []
    for k in keys:
        v = _extract_from_payload(payload, k)
        out.append(_safe_float(v, 0.0))
    return out


def _default_feature_keys() -> List[str]:
    # Должен соответствовать payload (decision.py / episode_collector.py).
    # Backward-compat: если ключей нет в старых эпизодах — будут 0.0, модель не ломается.
    return [
        # ---------------------------
        # price/volume
        # ---------------------------
        "pv.ret_1m",
        "pv.ret_3m",
        "pv.ret_5m",
        "pv.ret_15m",
        "pv.ret_60m",
        "pv.ret_240m",
        "pv.ret_1440m",
        "pv.volume_spike_1m",
        "pv.volume_spike_5m",
        "pv.volume_spike_15m",
        "pv.volume_24h",
        # NEW
        "pv.poc_location",
        # ---------------------------
        # volatility (base + new)
        # ---------------------------
        "vol.sigma_1h",
        "vol.sigma_24h",
        "vol.move_sigma_score_1h",
        "vol.sigma_15m",
        "vol.atr_15m",
        "vol.compression",
        "vol.volume_to_range_ratio",
        "vol.price_impact",
        # ---------------------------
        # delta / orderflow (base + new)
        # ---------------------------
        "dt.delta_5m",
        "dt.delta_60m",
        "dt.cum_delta_60m",
        "dt.buy_sell_ratio_5m",
        "dt.sell_share_5m",
        "dt.cvd_slope_30m",
        "dt.cvd_slope_60m",
        "dt.divergence_flags",
        # ---------------------------
        # orderbook (base + new)
        # ---------------------------
        "ob.bid_depth_near",
        "ob.ask_depth_near",
        "ob.spread_percent",
        "ob.depth_imbalance_near",
        "ob.wall_persistence_bid_s",
        "ob.wall_persistence_ask_s",
        "ob.wall_pull_event",
        # NEW
        "ob.depth_refill_rate",
        # ---------------------------
        # futures (base + new)
        # ---------------------------
        "fut.oi",
        "fut.oi_change_5m",
        "fut.oi_change_15m",
        "fut.oi_change_60m",
        "fut.oi_zscore",
        "fut.funding_rate",
        "fut.funding_z",
        "fut.basis_percent",
        "fut.basis_change_15m",
        "fut.long_liq_5m",
        "fut.long_liq_15m",
        "fut.oi_to_price_ratio_15m",
        "fut.oi_to_price_ratio_60m",
        "fut.oi_accumulation_score",
        "fut.funding_change_30m",
        "fut.funding_turn_flag",
        # NEW
        "fut.liq_long_1m_usdt",
        "fut.liq_short_1m_usdt",
        # ---------------------------
        # context (base + new)
        # ---------------------------
        "ctx.htf_ret_4h",
        "ctx.htf_ret_24h",
        "ctx.btc_ret_5m",
        "ctx.alt_btc_divergence_1h",
        "ctx.correlation_short_window",
        "ctx.market_volatility_regime",
        "ctx.distance_to_recent_high",
        "ctx.distance_to_recent_low",
        "ctx.breakout_pressure",
        "ctx.volume_to_range_ratio",
        "ctx.price_impact",
        "ctx.compression",
        # ---------------------------
        # components
        # ---------------------------
        "cmp.trend",
        "cmp.orderflow",
        "cmp.oi",
        "cmp.liq",
        # ---------------------------
        # meta strength
        # ---------------------------
        "score.max",
        # ---------------------------
        # fundamentals (optional)
        # ---------------------------
        "fund.market_cap_usd",
        "fund.age_days",
        "fund.rank",
    ]


# ============================================================
#  Scaling + similarity
# ============================================================


def _standard_fit(vectors: List[List[float]]) -> Tuple[List[float], List[float]]:
    if not vectors:
        return [], []

    dim = len(vectors[0])
    center = [0.0] * dim
    scale = [1.0] * dim

    for j in range(dim):
        xs = [v[j] for v in vectors]
        mean = sum(xs) / float(len(xs))
        var = sum((x - mean) ** 2 for x in xs) / float(max(1, len(xs) - 1))
        std = math.sqrt(max(1e-9, var))
        center[j] = mean
        scale[j] = std
    return center, scale


def _quantile(xs: List[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    if q <= 0:
        return xs[0]
    if q >= 1:
        return xs[-1]
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if hi == lo:
        return xs[lo]
    w = pos - lo
    return xs[lo] * (1.0 - w) + xs[hi] * w


def _robust_fit(vectors: List[List[float]]) -> Tuple[List[float], List[float]]:
    if not vectors:
        return [], []
    dim = len(vectors[0])
    center = [0.0] * dim
    scale = [1.0] * dim

    for j in range(dim):
        xs = [v[j] for v in vectors]
        med = _quantile(xs, 0.5)
        q1 = _quantile(xs, 0.25)
        q3 = _quantile(xs, 0.75)
        iqr = max(1e-9, q3 - q1)
        center[j] = med
        scale[j] = iqr
    return center, scale


def _norm(v: List[float], center: List[float], scale: List[float]) -> List[float]:
    if not v or not center or not scale:
        return v
    out = []
    for x, c, s in zip(v, center, scale):
        s = s if abs(s) > 1e-12 else 1.0
        out.append((x - c) / s)
    return out


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2(a: List[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _cosine(a: List[float], b: List[float]) -> float:
    na = _l2(a)
    nb = _l2(b)
    if na <= 0 or nb <= 0:
        return 0.0
    return _dot(a, b) / (na * nb)


# ============================================================
#  kNN learning engine
# ============================================================


class KNNLearningEngine:
    """
    Онлайн kNN по историческим размеченным эпизодам.

    Требования:
    - tick() обязателен (main.py вызывает learning.tick(...)).
    - Никаких заглушек: индекс строится из episodes+labels (EpisodeStore),
      нормализация стандартная или robust, поиск похожих через cosine.
    """

    _CACHE_VERSION = 2

    def __init__(self, settings: Settings, store: EpisodeStore) -> None:
        self._settings = settings
        self._store = store

        lcfg = settings.learning

        self._enabled: bool = bool(lcfg.enabled)

        # kNN params
        self._k: int = int(lcfg.knn_k)
        self._min_neighbors: int = int(lcfg.min_neighbors)
        self._min_total_episodes: int = int(getattr(lcfg, "min_total_episodes", 0) or 0)

        # thresholds for labels
        self._pump_threshold_24h: float = float(getattr(lcfg, "pump_threshold_percent_24h", 30.0))
        self._dump_threshold_24h: float = float(getattr(lcfg, "dump_threshold_percent_24h", -20.0))

        # secondary pump threshold
        self._pump_threshold_small: float = float(
            getattr(lcfg, "pump_threshold_percent_small", getattr(lcfg, "pump_threshold_small_percent", 10.0))
        )

        # horizons we support (must match EpisodeStore label columns)
        self._horizons: List[str] = ["24h", "6h", "1h", "15m"]

        # decision confidence
        self._min_confidence: float = float(getattr(lcfg, "min_confidence", 0.0))

        # scaler
        self._scaler: str = str(getattr(lcfg, "scaler", "standard") or "standard").lower()
        if self._scaler not in ("standard", "robust"):
            self._scaler = "standard"

        # feature space
        self._feature_keys: List[str] = list(getattr(lcfg, "feature_keys", None) or _default_feature_keys())

        # cache
        self._cache_path: str = str(getattr(lcfg, "index_path", "data/learning_index.json") or "data/learning_index.json")
        self._cache_enabled: bool = bool(getattr(lcfg, "cache_enabled", True))
        self._index_refresh_seconds: float = float(getattr(lcfg, "index_refresh_seconds", 60.0) or 60.0)
        self._index_max_episodes: int = int(getattr(lcfg, "index_max_episodes", 5000) or 5000)

        # runtime data
        self._center: List[float] = []
        self._scale: List[float] = []
        self._vectors: List[List[float]] = []
        self._meta: List[Dict[str, Any]] = []

        self._last_refresh_mono: float = 0.0

        if self._enabled:
            self._try_load_cache()
            try:
                self.refresh_index(limit=self._index_max_episodes)
            except Exception:
                return

    # --------------------------------------------------------
    # tick(): main-loop friendly API
    # --------------------------------------------------------

    def tick(self, *args: Any, **kwargs: Any) -> None:
        """
        main.py вызывает:
          learning.tick(now=now)

        api/symbols нам не нужны, но tick должен существовать и не падать.
        """
        if not self._enabled:
            return
        if self._index_refresh_seconds <= 0:
            return

        if (time.monotonic() - self._last_refresh_mono) < self._index_refresh_seconds:
            return
        self._last_refresh_mono = time.monotonic()

        try:
            self.refresh_index(limit=self._index_max_episodes)
        except Exception:
            return

    # --------------------------------------------------------
    # index build
    # --------------------------------------------------------

    def refresh_index(self, limit: Optional[int] = None) -> None:
        if not self._enabled:
            self._vectors = []
            self._meta = []
            self._center = []
            self._scale = []
            return

        if limit is None:
            limit = self._index_max_episodes

        rows = self._store.list_labeled_episodes(limit=int(limit))
        if not rows:
            self._vectors = []
            self._meta = []
            self._center = []
            self._scale = []
            return

        raw_vectors: List[List[float]] = []
        meta: List[Dict[str, Any]] = []

        for r in rows:
            payload = r.get("payload") or {}
            vec = _flatten_payload_to_vector(payload, self._feature_keys)
            raw_vectors.append(vec)
            meta.append(
                {
                    "episode_id": r.get("episode_id"),
                    "symbol": r.get("symbol"),
                    "ts": r.get("ts"),
                    "scenario": r.get("scenario"),
                    "ret_1h": _safe_float(r.get("ret_1h")),
                    "ret_4h": _safe_float(r.get("ret_4h")),
                    "ret_24h": _safe_float(r.get("ret_24h")),
                    "max_up_15m": _safe_float(r.get("max_up_15m")),
                    "max_down_15m": _safe_float(r.get("max_down_15m")),
                    "max_up_1h": _safe_float(r.get("max_up_1h")),
                    "max_down_1h": _safe_float(r.get("max_down_1h")),
                    "max_up_6h": _safe_float(r.get("max_up_6h")),
                    "max_down_6h": _safe_float(r.get("max_down_6h")),
                    "max_up_24h": _safe_float(r.get("max_up_24h")),
                    "max_down_24h": _safe_float(r.get("max_down_24h")),
                }
            )

        # fit scaler
        if self._scaler == "robust":
            center, scale = _robust_fit(raw_vectors)
        else:
            center, scale = _standard_fit(raw_vectors)

        vectors = [_norm(v, center, scale) for v in raw_vectors]

        self._center = center
        self._scale = scale
        self._vectors = vectors
        self._meta = meta

        if self._cache_path:
            try:
                self._save_cache(Path(self._cache_path))
            except Exception:
                pass

    def _try_load_cache(self) -> None:
        if not self._cache_enabled:
            return
        if not self._cache_path:
            return
        path = Path(self._cache_path)
        if not path.exists():
            return
        try:
            self._load_cache(path)
        except Exception:
            return

    def _save_cache(self, path: Path) -> None:
        if not self._cache_enabled:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": self._CACHE_VERSION,
            "scaler": self._scaler,
            "feature_keys": self._feature_keys,
            "center": self._center,
            "scale": self._scale,
            "vectors": self._vectors,
            "meta": self._meta,
            "saved_at": time.time(),
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _load_cache(self, path: Path) -> bool:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)

        if not isinstance(data, dict):
            return False
        if int(data.get("version", 0)) != self._CACHE_VERSION:
            return False

        self._scaler = str(data.get("scaler") or self._scaler)
        self._feature_keys = list(data.get("feature_keys") or self._feature_keys)

        self._center = list(data.get("center") or [])
        self._scale = list(data.get("scale") or [])
        self._vectors = list(data.get("vectors") or [])
        self._meta = list(data.get("meta") or [])

        if not self._vectors or not self._meta or len(self._vectors) != len(self._meta):
            return False
        return True

    # --------------------------------------------------------
    # prediction
    # --------------------------------------------------------

    def predict(self, payload: Dict[str, Any]) -> Optional[LearningPrediction]:
        if not self._enabled:
            return None
        if self._min_total_episodes and len(self._vectors) < self._min_total_episodes:
            return None
        if not self._vectors or not self._meta:
            return None

        q_raw = _flatten_payload_to_vector(payload, self._feature_keys)
        q = _norm(q_raw, self._center, self._scale)

        scored: List[Tuple[float, int]] = []
        for idx, v in enumerate(self._vectors):
            sim = _cosine(q, v)
            scored.append((sim, idx))
        scored.sort(key=lambda x: x[0], reverse=True)

        k = max(1, min(self._k, len(scored)))
        top = scored[:k]

        if k < max(1, self._min_neighbors):
            return None

        neighbors: List[Dict[str, Any]] = []

        horizon_fields: List[Tuple[str, str, str]] = [
            ("24h", "max_up_24h", "max_down_24h"),
            ("6h", "max_up_6h", "max_down_6h"),
            ("1h", "max_up_1h", "max_down_1h"),
            ("15m", "max_up_15m", "max_down_15m"),
        ]

        pump_thr_main = float(self._pump_threshold_24h)
        pump_thr_small = float(self._pump_threshold_small)
        pump_thresholds: List[float] = sorted({pump_thr_main, pump_thr_small}, reverse=True)

        dump_thr = float(self._dump_threshold_24h)
        if dump_thr > 0:
            dump_thr = -abs(dump_thr)

        pump_hits: Dict[str, Dict[float, int]] = {h: {thr: 0 for thr in pump_thresholds} for h, _, _ in horizon_fields}
        dump_hits: Dict[str, int] = {h: 0 for h, _, _ in horizon_fields}
        sum_up: Dict[str, float] = {h: 0.0 for h, _, _ in horizon_fields}
        sum_down: Dict[str, float] = {h: 0.0 for h, _, _ in horizon_fields}

        for sim, idx in top:
            m = self._meta[idx]

            per_h: Dict[str, Tuple[float, float]] = {}
            for h, up_key, down_key in horizon_fields:
                up = _safe_float(m.get(up_key))
                down = _safe_float(m.get(down_key))
                per_h[h] = (up, down)

                for thr in pump_thresholds:
                    if up >= thr:
                        pump_hits[h][thr] += 1

                if down <= dump_thr:
                    dump_hits[h] += 1

                sum_up[h] += up
                sum_down[h] += down

            nrow: Dict[str, Any] = {
                "episode_id": m.get("episode_id"),
                "symbol": m.get("symbol"),
                "ts": m.get("ts"),
                "scenario": m.get("scenario"),
                "sim": float(sim),
            }
            for h, (up, down) in per_h.items():
                nrow[f"max_up_{h}"] = up
                nrow[f"max_down_{h}"] = down
            neighbors.append(nrow)

        def _thr_key(thr: float) -> str:
            if float(thr).is_integer():
                return str(int(thr))
            return str(thr)

        pump_probs: Dict[str, Dict[str, float]] = {}
        dump_probs: Dict[str, float] = {}
        expected_max_up: Dict[str, float] = {}
        expected_max_down: Dict[str, float] = {}

        for h, _, _ in horizon_fields:
            pump_probs[h] = {_thr_key(thr): _clamp01(pump_hits[h][thr] / float(k)) for thr in pump_thresholds}
            dump_probs[h] = _clamp01(dump_hits[h] / float(k))
            expected_max_up[h] = sum_up[h] / float(k)
            expected_max_down[h] = sum_down[h] / float(k)

        prob_pump = pump_probs.get("24h", {}).get(_thr_key(pump_thr_main), 0.0)
        prob_dump = dump_probs.get("24h", 0.0)
        exp_up_24h = expected_max_up.get("24h", 0.0)
        exp_down_24h = expected_max_down.get("24h", 0.0)

        return LearningPrediction(
            prob_pump=_clamp01(prob_pump),
            prob_dump=_clamp01(prob_dump),
            expected_max_up_24h=exp_up_24h,
            expected_max_down_24h=exp_down_24h,
            neighbors=neighbors,
            pump_probs=pump_probs,
            dump_probs=dump_probs,
            expected_max_up=expected_max_up,
            expected_max_down=expected_max_down,
        )


LearningEngine = KNNLearningEngine