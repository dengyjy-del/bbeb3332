# src/bot/gb/features.py
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


# ============================================================
# Utilities (safe conversions / access)
# ============================================================

_EPS = 1e-12
_RE_LIST_COL_DUNDER = re.compile(r"^(?P<base>.+)__(?P<idx>\d+)$")
_RE_LIST_COL_BRACKETS = re.compile(r"^(?P<base>.+)\[(?P<idx>\d+)\]$")


def _nan() -> float:
    return float("nan")


def _sf(x: Any, default: float = 0.0) -> float:
    try:
        if x is None or isinstance(x, bool):
            return float(default)
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return float(default)
        return v
    except Exception:
        return float(default)


def _si(x: Any, default: int = 0) -> int:
    try:
        if x is None or isinstance(x, bool):
            return int(default)
        return int(float(x))
    except Exception:
        return int(default)


def _as_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return str(v)
    except Exception:
        return ""


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    try:
        bb = float(b)
        if abs(bb) <= _EPS:
            return float(default)
        return float(a) / bb
    except Exception:
        return float(default)


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    """
    Nested get for dict-like objects by dot-path.
    """
    cur = obj
    for part in str(path).split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
        if cur is None:
            return default
    return cur


def _try_parse_json_list_any(v: Any) -> Optional[List[float]]:
    """
    Accepts:
      - Python list/tuple
      - JSON TEXT list "[1,2,3]"

    Returns list[float] or None.
    """
    if isinstance(v, (list, tuple)):
        return [float(_sf(x, 0.0)) for x in v]
    if not isinstance(v, str):
        return None
    t = v.strip()
    if not t or not t.startswith("["):
        return None
    try:
        parsed = json.loads(t)
    except Exception:
        return None
    if isinstance(parsed, list):
        return [float(_sf(x, 0.0)) for x in parsed]
    return None


def _read_json_best_effort(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _normalize_key(k: str) -> str:
    """
    Keep keys stable, but normalize the common 'gb.*' -> 'gb_*' variant.
    """
    if not isinstance(k, str):
        return ""
    if k.startswith("gb."):
        return k.replace(".", "_")
    return k


def _alias_keys_for(name: str) -> List[str]:
    """
    Alias candidates for a feature name:
      - exact
      - dot <-> underscore (full replace)
      - gb. <-> gb_ prefix normalization (first separator only)
    """
    name = str(name or "").strip()
    if not name:
        return []
    out = [name]
    if "." in name:
        out.append(name.replace(".", "_"))
    if "_" in name and "." not in name:
        out.append(name.replace("_", "."))
    if name.startswith("gb."):
        out.append(name.replace(".", "_"))
    if name.startswith("gb_"):
        out.append(name.replace("_", ".", 1))
    # de-dup preserving order
    seen = set()
    uniq: List[str] = []
    for x in out:
        if x and x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq


def _extract_list_spec(feature_name: str) -> Optional[Tuple[str, int]]:
    """
    If feature_name is like base__7 or base[7], returns (base, 7).
    """
    if not feature_name:
        return None
    m = _RE_LIST_COL_DUNDER.match(feature_name)
    if m:
        return str(m.group("base")), int(m.group("idx"))
    m2 = _RE_LIST_COL_BRACKETS.match(feature_name)
    if m2:
        return str(m2.group("base")), int(m2.group("idx"))
    return None


# ============================================================
# Contract model
# ============================================================

@dataclass(frozen=True)
class FeatureContract:
    """
    A minimal “contract” describing what the model expects:
      - all feature names
      - categorical feature names (optional)
      - list-expansion specs derived from feature names (base__i)
    """
    feature_names: Tuple[str, ...]
    categorical_names: Tuple[str, ...]
    list_bases: Tuple[Tuple[str, int], ...]  # (base, length) where length = max_idx+1

    def is_categorical(self, name: str) -> bool:
        return str(name) in set(self.categorical_names)

    @staticmethod
    def from_metadata(meta: Dict[str, Any]) -> Optional["FeatureContract"]:
        if not isinstance(meta, dict) or not meta:
            return None

        # 1) feature names
        fn = meta.get("feature_names") or meta.get("features") or meta.get("columns")
        if not isinstance(fn, list) or not fn:
            # some trainers keep it under nested key
            fn = _get_nested(meta, "train.feature_names", None) or _get_nested(meta, "dataset.feature_names", None)
        if not isinstance(fn, list) or not fn:
            return None

        feature_names = [str(x) for x in fn if str(x)]
        if not feature_names:
            return None

        # 2) categorical names (best-effort)
        cat = meta.get("cat_feature_names") or meta.get("categorical_features") or meta.get("cat_features_names")
        cat_names: List[str] = []
        if isinstance(cat, list) and cat:
            cat_names = [str(x) for x in cat if str(x)]
        else:
            # cat indices + feature_names
            cat_idx = meta.get("cat_feature_indices") or meta.get("cat_features")
            if isinstance(cat_idx, list) and cat_idx:
                idxs = []
                for x in cat_idx:
                    try:
                        idxs.append(int(float(x)))
                    except Exception:
                        continue
                for i in idxs:
                    if 0 <= i < len(feature_names):
                        cat_names.append(feature_names[i])

        # 3) list bases from feature names (base__i / base[i])
        base_to_max: Dict[str, int] = {}
        for name in feature_names:
            sp = _extract_list_spec(name)
            if not sp:
                continue
            base, idx = sp
            if not base:
                continue
            base_to_max[base] = max(int(idx), int(base_to_max.get(base, -1)))

        list_bases = sorted([(b, mx + 1) for b, mx in base_to_max.items() if mx >= 0], key=lambda x: x[0])

        return FeatureContract(
            feature_names=tuple(feature_names),
            categorical_names=tuple(sorted(set(cat_names))),
            list_bases=tuple(list_bases),
        )


# ============================================================
# Feature Builder
# ============================================================

class GBFeatureBuilder:
    """
    Builds a flat feature dict for GB inference/training.

    Goals for Step 3.1:
      - ensure every feature that the model expects exists (or has a deterministic default)
      - expand list/JSON list features into base__i (and base[i] fallback) columns when contract requires
      - normalize basic system fields: symbol/scenario/timestamp_ms/entry_price
      - keep it CatBoost-agnostic (no dependency on catboost)
    """

    def __init__(
        self,
        *,
        contract: Optional[FeatureContract] = None,
        missing_numeric: str = "nan",   # "nan" or "zero"
        missing_categorical: str = "NA",
        list_missing_value: float = 0.0,  # aligns with dataset-side list expansion default
    ) -> None:
        self._contract = contract
        self._missing_numeric = str(missing_numeric).strip().lower() or "nan"
        self._missing_categorical = str(missing_categorical or "NA")
        self._list_missing_value = float(list_missing_value)

    # -----------------------------
    # Public
    # -----------------------------

    def build(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Build a row that is safe for both training and inference.
        If a FeatureContract is present, the output will contain all contract.feature_names.
        """
        row = self._base_row(payload)

        # If we don't have a contract, we still do minimal normalization and return.
        if self._contract is None:
            return row

        # 1) expand list bases required by contract (base__i / base[i])
        self._expand_required_lists(row, payload, self._contract)

        # 2) compute a few common derived features if required by contract
        self._compute_common_derived(row, self._contract)

        # 3) fill missing features as per contract, while respecting type expectations
        self._fill_to_contract(row, payload, self._contract)

        return row

    # -----------------------------
    # Internals
    # -----------------------------

    def _base_row(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a permissive flat row:
          - copy payload root keys
          - merge payload["gb"] dict into row
          - normalize gb.* to gb_* (keeping originals if they exist)
        """
        row: Dict[str, Any] = {}

        if isinstance(payload, dict):
            for k, v in payload.items():
                if not isinstance(k, str):
                    continue
                row[k] = v
                nk = _normalize_key(k)
                if nk and nk not in row:
                    row[nk] = v

        gb_block = payload.get("") if isinstance(payload, dict) else None
        if isinstance(gb_block, dict):
            for k, v in gb_block.items():
                if not isinstance(k, str):
                    continue
                # gb block values overwrite only if key absent (keep explicit root priority)
                if k not in row:
                    row[k] = v
                nk = _normalize_key(k)
                if nk and nk not in row:
                    row[nk] = v

        # normalize the most important identifiers
        sym = self._infer_symbol(payload)
        scn = self._infer_scenario(payload)
        ts = self._infer_ts_ms(payload)
        entry = self._infer_entry_price(payload)

        if "gb_01_symbol" not in row:
            row["gb_01_symbol"] = sym
        if "gb_02_scenario" not in row:
            row["gb_02_scenario"] = scn
        if "timestamp_ms" not in row and ts:
            row["timestamp_ms"] = int(ts)
        if "entry_price" not in row and entry is not None:
            row["entry_price"] = float(entry)

        return row

    @staticmethod
    def _infer_symbol(payload: Dict[str, Any]) -> str:
        try:
            v = payload.get("gb.01_symbol") or payload.get("gb_01_symbol") or payload.get("symbol") or ""
            return str(v).strip()
        except Exception:
            return ""

    @staticmethod
    def _infer_scenario(payload: Dict[str, Any]) -> str:
        try:
            v = payload.get("gb.02_scenario") or payload.get("gb_02_scenario") or payload.get("scenario") or ""
            return str(v).strip()
        except Exception:
            return ""

    @staticmethod
    def _infer_ts_ms(payload: Dict[str, Any]) -> int:
        try:
            return int(_si(payload.get("timestamp_ms"), 0))
        except Exception:
            return 0

    @staticmethod
    def _infer_entry_price(payload: Dict[str, Any]) -> Optional[float]:
        # keep same heuristic as predictor
        v = payload.get("pv.last_price")
        if v is None:
            v = payload.get("entry_price")
        if v is None:
            v = payload.get("price") or payload.get("last_price")
        px = _sf(v, 0.0)
        return float(px) if px > 0 else None

    def _expand_required_lists(self, row: Dict[str, Any], payload: Dict[str, Any], contract: FeatureContract) -> None:
        """
        Expand list/JSON-list values into base__i columns *only* for bases that exist in contract.
        """
        # cache parsed arrays per base name / alias
        parsed_cache: Dict[str, Optional[List[float]]] = {}

        def _get_arr_for_base(base: str) -> Optional[List[float]]:
            if base in parsed_cache:
                return parsed_cache[base]

            # try resolve base value from row/payload using aliases and nested
            val = None
            for k in _alias_keys_for(base):
                if k in row:
                    val = row.get(k)
                    break
                nv = _get_nested(payload, k, None)
                if nv is not None:
                    val = nv
                    break

            arr = _try_parse_json_list_any(val)
            parsed_cache[base] = arr
            return arr

        for base, length in contract.list_bases:
            if not base or length <= 0:
                continue

            arr = _get_arr_for_base(base)
            for i in range(int(length)):
                key_dunder = f"{base}__{i}"
                key_br = f"{base}[{i}]"

                if arr is None:
                    # no source list -> deterministic fill
                    v = float(self._list_missing_value)
                else:
                    if 0 <= i < len(arr):
                        v = float(_sf(arr[i], float(self._list_missing_value)))
                    else:
                        v = float(self._list_missing_value)

                # only set if absent; allow upstream to override explicitly
                row.setdefault(key_dunder, v)
                row.setdefault(key_br, v)

    def _compute_common_derived(self, row: Dict[str, Any], contract: FeatureContract) -> None:
        """
        A small set of safe, widely-used derived features.
        Computed only if the feature is required by contract and missing in row.
        """
        req = set(contract.feature_names)

        # vol_mcap_24h_pct = volume_24h_usd / market_cap_usd * 100
        if "vol_mcap_24h_pct" in req and "vol_mcap_24h_pct" not in row:
            mc = row.get("market_cap_usd", row.get("cmc_market_cap_usd"))
            vol = row.get("volume_24h_usd", row.get("cmc_volume_24h_usd"))
            mc_f = _sf(mc, 0.0)
            vol_f = _sf(vol, 0.0)
            if mc_f > 0:
                row["vol_mcap_24h_pct"] = float(_safe_div(vol_f, mc_f, default=0.0) * 100.0)

        # fdv_mcap_ratio = fdv_usd / market_cap_usd
        if "fdv_mcap_ratio" in req and "fdv_mcap_ratio" not in row:
            mc = row.get("market_cap_usd", row.get("cmc_market_cap_usd"))
            fdv = row.get("fdv_usd", row.get("cmc_fdv_usd"))
            mc_f = _sf(mc, 0.0)
            fdv_f = _sf(fdv, 0.0)
            if mc_f > 0:
                row["fdv_mcap_ratio"] = float(_safe_div(fdv_f, mc_f, default=0.0))

    def _fill_to_contract(self, row: Dict[str, Any], payload: Dict[str, Any], contract: FeatureContract) -> None:
        """
        Ensure all contract.feature_names exist.
        Resolve from:
          - row direct
          - row alias keys
          - payload nested dot-path
        If still missing:
          - categorical -> missing_categorical ("NA")
          - numeric -> NaN or 0.0 depending on config
        Also normalize types to be stable.
        """
        cat_set = set(contract.categorical_names)

        for fn in contract.feature_names:
            if fn in row:
                row[fn] = self._normalize_value(fn, row.get(fn), is_cat=(fn in cat_set))
                continue

            # try alias keys
            val = None
            found = False
            for ak in _alias_keys_for(fn):
                if ak in row:
                    val = row.get(ak)
                    found = True
                    break
                nv = _get_nested(payload, ak, None)
                if nv is not None:
                    val = nv
                    found = True
                    break

            if found:
                row[fn] = self._normalize_value(fn, val, is_cat=(fn in cat_set))
                continue

            # missing -> deterministic default
            if fn in cat_set:
                row[fn] = str(self._missing_categorical)
            else:
                row[fn] = self._default_numeric_missing()

    def _default_numeric_missing(self) -> float:
        if self._missing_numeric == "zero":
            return 0.0
        return _nan()

    def _normalize_value(self, fn: str, v: Any, *, is_cat: bool) -> Any:
        """
        Normalize values to stable types:
          - categorical: str, empty -> "NA"
          - numeric: float, invalid -> NaN/0.0 (based on missing_numeric)
        """
        if is_cat:
            if v is None:
                return str(self._missing_categorical)
            if isinstance(v, str):
                t = v.strip()
                return t if t else str(self._missing_categorical)
            if isinstance(v, bool):
                return "1" if v else "0"
            s = _as_text(v).strip()
            return s if s else str(self._missing_categorical)

        # numeric
        if v is None:
            return self._default_numeric_missing()
        if isinstance(v, bool):
            return float(1.0 if v else 0.0)
        if isinstance(v, (int, float)):
            f = float(v)
            if (f != f) or (f in (float("inf"), float("-inf"))):
                return self._default_numeric_missing()
            return f

        try:
            s = str(v).strip()
            if not s:
                return self._default_numeric_missing()
            f2 = float(s)
            if (f2 != f2) or (f2 in (float("inf"), float("-inf"))):
                return self._default_numeric_missing()
            return f2
        except Exception:
            # keep deterministic; align with inference adapter's “unparsable numeric -> 0.0”
            return 0.0


# ============================================================
# Contract loading (from models_dir metadata)
# ============================================================

_contract_lock = threading.RLock()
_contract_cache: Dict[str, FeatureContract] = {}


def load_contract_from_models_dir(
    models_dir: Union[str, Path],
    *,
    metadata_file: str = "metadata.json",
    latest_file: str = "latest.json",
) -> Optional[FeatureContract]:
    """
    Best-effort contract loader.
    Priority:
      1) latest.json (if it contains feature_names / cat_feature_names)
      2) metadata.json
    """
    try:
        md = Path(models_dir).resolve()
    except Exception:
        return None

    cache_key = f"{str(md)}::{metadata_file}::{latest_file}"
    with _contract_lock:
        if cache_key in _contract_cache:
            return _contract_cache[cache_key]

    latest = _read_json_best_effort(md / str(latest_file))
    meta = _read_json_best_effort(md / str(metadata_file))

    contract = None
    if isinstance(latest, dict):
        contract = FeatureContract.from_metadata(latest)
    if contract is None and isinstance(meta, dict):
        contract = FeatureContract.from_metadata(meta)

    if contract is not None:
        with _contract_lock:
            _contract_cache[cache_key] = contract

    if contract is None:
        logger.warning("GBFeatureBuilder: could not load feature contract from %s", str(md))
    return contract


def build_gb_features(
    payload: Dict[str, Any],
    *,
    contract: Optional[FeatureContract] = None,
    models_dir: Optional[Union[str, Path]] = None,
    metadata_file: str = "metadata.json",
    latest_file: str = "latest.json",
    missing_numeric: str = "nan",
    missing_categorical: str = "NA",
    list_missing_value: float = 0.0,
) -> Dict[str, Any]:
    """
    Convenience wrapper used by upstream (signals/snapshot) in Step 3.x.

    Typical usage in src/bot/signals.py (later step 3.3):
      features = build_gb_features(payload, models_dir=settings.gb.models_dir)

    If contract is not provided, but models_dir is, we try to load it from artifacts.
    """
    if contract is None and models_dir is not None:
        contract = load_contract_from_models_dir(models_dir, metadata_file=metadata_file, latest_file=latest_file)

    builder = GBFeatureBuilder(
        contract=contract,
        missing_numeric=missing_numeric,
        missing_categorical=missing_categorical,
        list_missing_value=list_missing_value,
    )
    return builder.build(payload)


__all__ = [
    "FeatureContract",
    "GBFeatureBuilder",
    "load_contract_from_models_dir",
    "build_gb_features",
]