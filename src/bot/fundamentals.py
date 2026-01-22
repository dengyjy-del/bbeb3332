# src/bot/fundamentals.py
from __future__ import annotations

import json
import logging
import requests
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import Settings

logger = logging.getLogger(__name__)

# Optional import (so project doesn't crash if file not added yet)
try:
    from .cmc_api import CMCAPI, CMCClientConfig
except Exception:  # noqa: BLE001
    CMCAPI = None  # type: ignore[assignment]
    CMCClientConfig = None  # type: ignore[assignment]


@dataclass(frozen=True)
class FundamentalsSnapshot:
    """
    Snapshot of fundamentals at fetched_at.
    Compatible with signals.py (rank/source/fetched_at).

    NEW (for new CMC fundamentals block):
      - volume_24h_usd
      - fdv_usd
      - vol_mcap_24h_pct = volume_24h_usd / market_cap_usd * 100
    """
    symbol: str
    fetched_at: datetime
    source: str  # "coinmarketcap" | "coinranking" | "cryptocompare" | "mixed" | "none"

    market_cap_usd: Optional[float] = None
    fdv_usd: Optional[float] = None

    # NEW: vol/mcap ratio (24h), percent
    vol_mcap_24h_pct: Optional[float] = None

    circulating_supply: Optional[float] = None
    total_supply: Optional[float] = None
    max_supply: Optional[float] = None

    listed_at: Optional[datetime] = None
    age_days: Optional[float] = None

    rank: Optional[float] = None

    price_usd: Optional[float] = None
    volume_24h_usd: Optional[float] = None

    # --- Tokenomics / holders (kept for compatibility; may be unused in output now) ---
    holders_count: Optional[float] = None
    holders_top10_percent: Optional[float] = None
    holders_others_percent: Optional[float] = None

    extra: Dict[str, Any] = field(default_factory=dict)


# -----------------------------
# utils
# -----------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


def _safe_div_pct(num: Optional[float], den: Optional[float]) -> Optional[float]:
    try:
        if num is None or den is None:
            return None
        d = float(den)
        if d == 0.0:
            return None
        return (float(num) / d) * 100.0
    except Exception:
        return None


def _ms_or_s_to_dt(x: Any) -> Optional[datetime]:
    try:
        v = float(x)
    except Exception:
        return None
    if v > 1_000_000_000_000:
        v = v / 1000.0
    try:
        return datetime.fromtimestamp(v, tz=timezone.utc)
    except Exception:
        return None


def _parse_dt(x: Any) -> Optional[datetime]:
    """
    CMC date_added / last_updated usually ISO8601.
    """
    if x is None:
        return None
    if isinstance(x, datetime):
        return x.astimezone(timezone.utc)
    s = str(x).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _extract_asset_symbol(pair_symbol: str) -> str:
    s = str(pair_symbol).upper().strip()
    for quote in ("USDT", "USDC"):
        if s.endswith(quote) and len(s) > len(quote):
            return s[: -len(quote)]
    return s


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 8.0) -> Dict[str, Any]:
    req = Request(url, method="GET")
    req.add_header("accept", "application/json")
    req.add_header("user-agent", "salesdlya-bot/1.0")
    if headers:
        for k, v in headers.items():
            if v:
                req.add_header(k, v)

    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read()
    except Exception as e:  # noqa: BLE001
        logger.debug("HTTP GET failed %s: %s", url, e)
        return {}

    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        logger.warning("Failed to decode JSON from %s: %r", url, raw[:200])
        return {}


def _is_snapshot_empty(s: FundamentalsSnapshot) -> bool:
    """
    "Empty" means no useful values.
    (Used to decide whether to fallback to CoinRanking/CryptoCompare.)
    """
    return (
        s.market_cap_usd is None
        and s.rank is None
        and s.price_usd is None
        and s.volume_24h_usd is None
        and s.listed_at is None
        and s.age_days is None
        and s.fdv_usd is None
    )


def _chunks(items: List[str], n: int) -> List[List[str]]:
    n = max(1, int(n))
    return [items[i : i + n] for i in range(0, len(items), n)]


def _dig(d: Any, path: List[str]) -> Any:
    cur = d
    for k in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _extract_tokenomics_fields(node: Any) -> Dict[str, Optional[float]]:
    """
    Robustly extract tokenomics/holders fields from various possible shapes.
    Kept for compatibility, even if the UI no longer prints these.
    """
    if not isinstance(node, dict) or not node:
        return {
            "holders_count": None,
            "holders_top10_percent": None,
            "holders_others_percent": None,
            "total_supply": None,
            "max_supply": None,
            "circulating_supply": None,
        }

    holders_count = (
        _safe_float(node.get("holders_count"))
        or _safe_float(node.get("holder_count"))
        or _safe_float(_dig(node, ["holders", "count"]))
        or _safe_float(_dig(node, ["data", "holders", "count"]))
    )

    top10 = (
        _safe_float(node.get("holders_top10_percent"))
        or _safe_float(node.get("top10_percent"))
        or _safe_float(_dig(node, ["holders_distribution", "top10_percent"]))
        or _safe_float(_dig(node, ["distribution", "top10_percent"]))
        or _safe_float(_dig(node, ["holders", "distribution", "top10_percent"]))
        or _safe_float(_dig(node, ["holders", "top10_percent"]))
        or _safe_float(_dig(node, ["top10", "percent"]))
    )
    others = (
        _safe_float(node.get("holders_others_percent"))
        or _safe_float(node.get("others_percent"))
        or _safe_float(_dig(node, ["holders_distribution", "others_percent"]))
        or _safe_float(_dig(node, ["distribution", "others_percent"]))
        or _safe_float(_dig(node, ["holders", "distribution", "others_percent"]))
        or _safe_float(_dig(node, ["holders", "others_percent"]))
        or _safe_float(_dig(node, ["others", "percent"]))
    )

    total_supply = (
        _safe_float(node.get("total_supply"))
        or _safe_float(node.get("totalSupply"))
        or _safe_float(_dig(node, ["supply", "total"]))
        or _safe_float(_dig(node, ["data", "supply", "total"]))
    )
    max_supply = (
        _safe_float(node.get("max_supply"))
        or _safe_float(node.get("maxSupply"))
        or _safe_float(_dig(node, ["supply", "max"]))
        or _safe_float(_dig(node, ["data", "supply", "max"]))
    )
    circulating_supply = (
        _safe_float(node.get("circulating_supply"))
        or _safe_float(node.get("circulatingSupply"))
        or _safe_float(_dig(node, ["supply", "circulating"]))
        or _safe_float(_dig(node, ["data", "supply", "circulating"]))
    )

    return {
        "holders_count": holders_count,
        "holders_top10_percent": top10,
        "holders_others_percent": others,
        "total_supply": total_supply,
        "max_supply": max_supply,
        "circulating_supply": circulating_supply,
    }


# -----------------------------
# provider
# -----------------------------


class FundamentalsProvider:
    """
    Fundamentals from:
      - CoinMarketCap (primary, batched refresh + cache)
      - CoinRanking (fallback)
      - CryptoCompare (fallback-2)

    Important: signals.py expects FundamentalsService.get(symbol) -> Optional[FundamentalsSnapshot].
    """

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        fcfg = getattr(settings, "fundamentals", None)

        cr_node = getattr(fcfg, "coinranking", None)
        cc_node = getattr(fcfg, "cryptocompare", None)
        cmc_node = getattr(fcfg, "coinmarketcap", None)

        # -----------------------
        # CoinMarketCap
        # -----------------------
        self._cmc_enabled = bool(
            getattr(cmc_node, "enabled", getattr(fcfg, "cmc_enabled", False)) if fcfg is not None else False
        )
        self._cmc_base_url = str(
            getattr(cmc_node, "base_url", getattr(fcfg, "cmc_base_url", "https://pro-api.coinmarketcap.com/v1"))
            if fcfg is not None
            else "https://pro-api.coinmarketcap.com/v1"
        )
        self._cmc_api_key = str(
            getattr(cmc_node, "api_key", getattr(fcfg, "cmc_api_key", "")) if fcfg is not None else ""
        ) or ""
        self._cmc_timeout = float(
            getattr(cmc_node, "timeout_seconds", getattr(fcfg, "cmc_timeout_seconds", 8.0))
            if fcfg is not None
            else 8.0
        )

        self._cmc_refresh_sec = float(
            getattr(cmc_node, "refresh_seconds", getattr(fcfg, "cmc_refresh_seconds", 300.0))
            if fcfg is not None
            else 300.0
        )
        self._cmc_ttl_sec = float(
            getattr(cmc_node, "ttl_seconds", getattr(fcfg, "cmc_ttl_seconds", 3600.0))
            if fcfg is not None
            else 3600.0
        )
        self._cmc_info_ttl_sec = float(
            getattr(cmc_node, "info_ttl_seconds", getattr(fcfg, "cmc_info_ttl_seconds", 86400.0))
            if fcfg is not None
            else 86400.0
        )

        self._cmc_tokenomics_refresh_sec = float(
            getattr(cmc_node, "tokenomics_refresh_seconds", getattr(fcfg, "cmc_tokenomics_refresh_seconds", 1800.0))
            if fcfg is not None
            else 1800.0
        )
        self._cmc_tokenomics_ttl_sec = float(
            getattr(cmc_node, "tokenomics_ttl_seconds", getattr(fcfg, "cmc_tokenomics_ttl_seconds", 21600.0))
            if fcfg is not None
            else 21600.0
        )
        if self._cmc_tokenomics_refresh_sec < 0:
            self._cmc_tokenomics_refresh_sec = 0.0
        if self._cmc_tokenomics_ttl_sec < 0:
            self._cmc_tokenomics_ttl_sec = 0.0

        self._cmc_safe_batch = int(
            getattr(cmc_node, "safe_batch_size", getattr(fcfg, "cmc_safe_batch_size", 40))
            if fcfg is not None
            else 40
        )
        if self._cmc_safe_batch <= 0:
            self._cmc_safe_batch = 40

        self._cmc_info_min_interval_sec = float(
            getattr(cmc_node, "info_min_interval_sec", getattr(fcfg, "cmc_info_min_interval_sec", 30.0))
            if fcfg is not None
            else 30.0
        )
        if self._cmc_info_min_interval_sec < 0:
            self._cmc_info_min_interval_sec = 0.0

        self._cmc_info_fail_retry_sec = float(
            getattr(cmc_node, "info_fail_retry_sec", getattr(fcfg, "cmc_info_fail_retry_sec", 600.0))
            if fcfg is not None
            else 600.0
        )
        if self._cmc_info_fail_retry_sec < 0:
            self._cmc_info_fail_retry_sec = 0.0

        self._cmc_client: Optional[Any] = None
        if self._cmc_enabled and self._cmc_api_key and CMCAPI is not None and CMCClientConfig is not None:
            try:
                self._cmc_client = CMCAPI(
                    CMCClientConfig(
                        base_url=self._cmc_base_url,
                        api_key=self._cmc_api_key,
                        timeout_seconds=self._cmc_timeout,
                        max_symbols_per_request=100,
                    )
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("CMC client init failed: %s", e)
                self._cmc_client = None

        # -----------------------
        # CoinRanking (legacy fallback)
        # -----------------------
        self._cr_enabled = bool(
            getattr(cr_node, "enabled", getattr(fcfg, "coinranking_enabled", True)) if fcfg is not None else True
        )
        self._cr_base_url = str(
            getattr(cr_node, "base_url", getattr(fcfg, "coinranking_base_url", "https://api.coinranking.com/v2"))
            if fcfg is not None
            else "https://api.coinranking.com/v2"
        )
        self._cr_api_key = str(
            getattr(cr_node, "api_key", getattr(fcfg, "coinranking_api_key", "")) if fcfg is not None else ""
        ) or ""
        self._cr_timeout = float(
            getattr(cr_node, "timeout_seconds", getattr(fcfg, "coinranking_timeout_seconds", 8.0))
            if fcfg is not None
            else 8.0
        )
        self._cr_refresh_sec = float(
            getattr(cr_node, "refresh_seconds", getattr(fcfg, "coinranking_refresh_seconds", 300.0))
            if fcfg is not None
            else 300.0
        )

        # -----------------------
        # CryptoCompare (legacy fallback)
        # -----------------------
        self._cc_enabled = bool(
            getattr(cc_node, "enabled", getattr(fcfg, "cryptocompare_enabled", True)) if fcfg is not None else True
        )
        self._cc_base_url = str(
            getattr(cc_node, "base_url", getattr(fcfg, "cryptocompare_base_url", "https://min-api.cryptocompare.com"))
            if fcfg is not None
            else "https://min-api.cryptocompare.com"
        )
        self._cc_api_key = str(
            getattr(cc_node, "api_key", getattr(fcfg, "cryptocompare_api_key", "")) if fcfg is not None else ""
        ) or ""
        self._cc_timeout = float(
            getattr(cc_node, "timeout_seconds", getattr(fcfg, "cryptocompare_timeout_seconds", 8.0))
            if fcfg is not None
            else 8.0
        )
        self._cc_refresh_sec = float(
            getattr(cc_node, "refresh_seconds", getattr(fcfg, "cryptocompare_refresh_seconds", 300.0))
            if fcfg is not None
            else 300.0
        )

        # Bybit fundamentals (CMC replacement)
        self._bybit_fund_enabled = bool(getattr(fcfg, "bybit_fundamentals_enabled", False) if fcfg is not None else False)
        self._bybit_fund_refresh_sec = float(getattr(fcfg, "bybit_fundamentals_refresh_seconds", 300.0) if fcfg is not None else 300.0)
        self._bybit_fund_ttl_sec = float(getattr(fcfg, "bybit_fundamentals_ttl_seconds", 3600.0) if fcfg is not None else 3600.0)

        cats = None
        try:
            cats = getattr(fcfg, "bybit_fundamentals_categories", None) if fcfg is not None else None
        except Exception:
            cats = None
        if cats is None:
            cats = ["spot", "linear"]
        if isinstance(cats, str):
            cats = [c.strip() for c in cats.split(",") if c.strip()]
        self._bybit_fund_categories: List[str] = [str(c).strip() for c in (cats or []) if str(c).strip()]
        if not self._bybit_fund_categories:
            self._bybit_fund_categories = ["spot", "linear"]
        self._bybit_fund_cache: Dict[str, Tuple[FundamentalsSnapshot, float]] = {}
        self._last_bybit_fund_refresh_mono: float = 0.0
        self._bybit_fund_session: Optional[requests.Session] = None
        if self._bybit_fund_enabled:
            try:
                self._bybit_fund_session = requests.Session()
                self._bybit_fund_session.headers.update({"User-Agent": "TradingBot/1.0"})
            except Exception as e:
                logger.warning("Bybit fundamentals session init failed: %s", e)
                self._bybit_fund_session = None

        overrides = {}
        if fcfg is not None:
            overrides = getattr(fcfg, "symbol_overrides", None) or {}
            if not overrides:
                ov_node = getattr(fcfg, "overrides", None)
                overrides = getattr(ov_node, "symbol_overrides", None) or {}
        self._symbol_overrides: Dict[str, str] = dict(overrides or {})

        # -----------------------
        # Caches
        # -----------------------
        self._cache_quotes: Dict[str, Tuple[FundamentalsSnapshot, float]] = {}
        self._cache_info: Dict[str, Tuple[Optional[datetime], float]] = {}
        self._cache_tokenomics: Dict[str, Tuple[Dict[str, Any], float]] = {}
        self._cmc_info_fail: Dict[str, float] = {}

        self._legacy_cache: Dict[str, Tuple[float, FundamentalsSnapshot]] = {}
        self._cr_uuid_cache: Dict[str, str] = {}

        self._last_tick_mono: float = 0.0
        self._last_cmc_quotes_refresh_mono: float = 0.0
        self._last_cmc_info_refresh_mono: float = 0.0
        self._last_cmc_tokenomics_refresh_mono: float = 0.0

    # -------- public --------

    def get(self, pair_symbol: str, now: Optional[datetime] = None) -> Optional[FundamentalsSnapshot]:
        snap = self.get_snapshot(pair_symbol, now=now)
        if snap.source == "none":
            return None
        return snap

    def get_snapshot(self, pair_symbol: str, now: Optional[datetime] = None) -> FundamentalsSnapshot:
        now = now or _utc_now()
        now_m = time.monotonic()

        asset_symbol_raw = _extract_asset_symbol(pair_symbol)
        asset_symbol = self._symbol_overrides.get(asset_symbol_raw, asset_symbol_raw)

        # 1) Primary: CMC cached quotes if fresh
        snap = self._get_cmc_cached(asset_symbol, now=now, now_m=now_m)
        if snap is not None and not _is_snapshot_empty(snap):
            return snap

        # 2) Optional on-demand CMC refresh for a single symbol (useful on cold start).
        if self._cmc_client is not None:
            try:
                self._refresh_cmc_quotes([asset_symbol], now=now)
                self._refresh_cmc_info_if_needed([asset_symbol], now=now)
                self._refresh_cmc_tokenomics_if_needed([asset_symbol], now=now)
            except Exception:
                pass

            snap2 = self._get_cmc_cached(asset_symbol, now=now, now_m=now_m)
            if snap2 is not None and not _is_snapshot_empty(snap2):
                return snap2

        # 3) Fallback: CoinRanking -> CryptoCompare -> Bybit (with caching)
        cr = self._fetch_from_coinranking(asset_symbol, now) if self._cr_enabled else None
        cc = self._fetch_from_cryptocompare(asset_symbol, now) if self._cc_enabled else None

        # CoinGecko gives market_cap/FDV (free)
        coingecko_snap = self._fetch_from_coingecko(asset_symbol, now)

        # Bybit gives fresh price/volume (for futures)
        bybit_snap = self._fetch_from_bybit(asset_symbol, now) if self._bybit_fund_enabled else None

        # Merge: CoinGecko fundamentals + Bybit price/volume
        if coingecko_snap is not None and coingecko_snap.market_cap_usd is not None:
            if bybit_snap is not None and bybit_snap.price_usd is not None:
                coingecko_snap = FundamentalsSnapshot(
                    symbol=coingecko_snap.symbol,
                    fetched_at=now,
                    source=f"{coingecko_snap.source}+bybit",
                    market_cap_usd=coingecko_snap.market_cap_usd,
                    fdv_usd=coingecko_snap.fdv_usd,
                    vol_mcap_24h_pct=coingecko_snap.vol_mcap_24h_pct,
                    circulating_supply=coingecko_snap.circulating_supply,
                    total_supply=coingecko_snap.total_supply,
                    max_supply=coingecko_snap.max_supply,
                    listed_at=coingecko_snap.listed_at,
                    age_days=coingecko_snap.age_days,
                    rank=coingecko_snap.rank,
                    price_usd=bybit_snap.price_usd,
                    volume_24h_usd=bybit_snap.volume_24h_usd or coingecko_snap.volume_24h_usd,
                    holders_count=coingecko_snap.holders_count,
                    holders_top10_percent=coingecko_snap.holders_top10_percent,
                    holders_others_percent=coingecko_snap.holders_others_percent,
                    extra={**dict(coingecko_snap.extra), **dict((bybit_snap.extra or {}))},
                )

        base = self._merge(cr, cc, asset_symbol, now)

        # Prefer CoinGecko snapshot if it has market cap/FDV
        if coingecko_snap is not None and not _is_snapshot_empty(coingecko_snap):
            base = coingecko_snap

        if bybit_snap is not None and not _is_snapshot_empty(bybit_snap):
            if base.price_usd is None and bybit_snap.price_usd is not None:
                base = FundamentalsSnapshot(
                    symbol=base.symbol,
                    fetched_at=base.fetched_at,
                    source=f"{base.source}+bybit",
                    market_cap_usd=base.market_cap_usd or bybit_snap.market_cap_usd,
                    fdv_usd=base.fdv_usd or bybit_snap.fdv_usd,
                    vol_mcap_24h_pct=base.vol_mcap_24h_pct or bybit_snap.vol_mcap_24h_pct,
                    circulating_supply=base.circulating_supply or bybit_snap.circulating_supply,
                    total_supply=base.total_supply,
                    max_supply=base.max_supply,
                    listed_at=base.listed_at,
                    age_days=base.age_days,
                    rank=base.rank,
                    price_usd=bybit_snap.price_usd,
                    volume_24h_usd=bybit_snap.volume_24h_usd or base.volume_24h_usd,
                    holders_count=base.holders_count,
                    holders_top10_percent=base.holders_top10_percent,
                    holders_others_percent=base.holders_others_percent,
                    extra={**dict(base.extra), **dict(bybit_snap.extra)},
                )

        return base

    def tick(self, *args: Any, **kwargs: Any) -> None:
        """
        Key behavior: scheduled refresh + reuse.
        main.py calls: fundamentals.tick(symbols=..., now=..., api=...).
        We ignore api.
        """
        if (time.monotonic() - self._last_tick_mono) < 1.0:
            return
        self._last_tick_mono = time.monotonic()

        symbols = kwargs.get("symbols")
        if symbols is None and args:
            for a in args:
                if isinstance(a, (list, tuple, set)) and a and isinstance(next(iter(a)), str):
                    symbols = list(a)
                    break
        if not symbols:
            return

        now = kwargs.get("now")
        if not isinstance(now, datetime):
            now = _utc_now()

        assets: List[str] = []
        seen = set()
        for s in list(symbols):
            a = _extract_asset_symbol(s)
            a = self._symbol_overrides.get(a, a)
            if a and a not in seen:
                seen.add(a)
                assets.append(a)

        if self._cmc_client is not None:
            now_m = time.monotonic()

            if self._cmc_refresh_sec <= 0 or (now_m - self._last_cmc_quotes_refresh_mono) >= self._cmc_refresh_sec:
                try:
                    self._refresh_cmc_quotes(assets, now=now)
                    self._last_cmc_quotes_refresh_mono = now_m
                except Exception as e:  # noqa: BLE001
                    logger.debug("CMC quotes refresh failed: %s", e)

            try:
                self._refresh_cmc_info_if_needed(assets, now=now)
            except Exception as e:  # noqa: BLE001
                logger.debug("CMC info refresh failed: %s", e)

            try:
                if (
                    self._cmc_tokenomics_refresh_sec <= 0
                    or (now_m - self._last_cmc_tokenomics_refresh_mono) >= self._cmc_tokenomics_refresh_sec
                ):
                    self._refresh_cmc_tokenomics_if_needed(assets, now=now)
                    self._last_cmc_tokenomics_refresh_mono = now_m
            except Exception as e:  # noqa: BLE001
                logger.debug("CMC tokenomics refresh failed: %s", e)

    # -------- internal: CMC cache helpers --------

    def _get_cmc_tokenomics_cached(self, asset_symbol: str, *, now_m: float) -> Optional[Dict[str, Any]]:
        c = self._cache_tokenomics.get(asset_symbol)
        if c is None:
            return None
        node, fetched_m = c
        if self._cmc_tokenomics_ttl_sec > 0 and (now_m - fetched_m) > self._cmc_tokenomics_ttl_sec:
            return None
        return node if isinstance(node, dict) else None

    def _apply_tokenomics_cached(
        self,
        asset_symbol: str,
        snap: FundamentalsSnapshot,
        *,
        now_m: float,
    ) -> FundamentalsSnapshot:
        node = self._get_cmc_tokenomics_cached(asset_symbol, now_m=now_m)
        if node is None:
            return snap

        fields = _extract_tokenomics_fields(node)

        needs = False
        if snap.holders_count is None and fields["holders_count"] is not None:
            needs = True
        if snap.holders_top10_percent is None and fields["holders_top10_percent"] is not None:
            needs = True
        if snap.holders_others_percent is None and fields["holders_others_percent"] is not None:
            needs = True
        if snap.total_supply is None and fields["total_supply"] is not None:
            needs = True
        if snap.max_supply is None and fields["max_supply"] is not None:
            needs = True
        if snap.circulating_supply is None and fields["circulating_supply"] is not None:
            needs = True

        if not needs:
            return snap

        extra = dict(snap.extra)
        extra.setdefault("cmc_tokenomics", node)

        # IMPORTANT: vol_mcap_24h_pct is always derived from price/quotes values
        vol_mcap = snap.vol_mcap_24h_pct
        if vol_mcap is None:
            vol_mcap = _safe_div_pct(snap.volume_24h_usd, snap.market_cap_usd)

        return FundamentalsSnapshot(
            symbol=snap.symbol,
            fetched_at=snap.fetched_at,
            source=snap.source,
            market_cap_usd=snap.market_cap_usd,
            fdv_usd=snap.fdv_usd,
            vol_mcap_24h_pct=vol_mcap,
            circulating_supply=snap.circulating_supply if snap.circulating_supply is not None else fields["circulating_supply"],
            total_supply=snap.total_supply if snap.total_supply is not None else fields["total_supply"],
            max_supply=snap.max_supply if snap.max_supply is not None else fields["max_supply"],
            listed_at=snap.listed_at,
            age_days=snap.age_days,
            rank=snap.rank,
            price_usd=snap.price_usd,
            volume_24h_usd=snap.volume_24h_usd,
            holders_count=snap.holders_count if snap.holders_count is not None else fields["holders_count"],
            holders_top10_percent=snap.holders_top10_percent if snap.holders_top10_percent is not None else fields["holders_top10_percent"],
            holders_others_percent=snap.holders_others_percent if snap.holders_others_percent is not None else fields["holders_others_percent"],
            extra=extra,
        )

    def _get_cmc_cached(self, asset_symbol: str, *, now: datetime, now_m: float) -> Optional[FundamentalsSnapshot]:
        cached = self._cache_quotes.get(asset_symbol)
        if cached is None:
            return None

        snap, fetched_m = cached
        if self._cmc_ttl_sec > 0 and (now_m - fetched_m) > self._cmc_ttl_sec:
            return None

        snap_out = snap

        if snap_out.listed_at is None:
            inf = self._cache_info.get(asset_symbol)
            if inf is not None:
                listed_at, inf_m = inf
                if listed_at is not None and (
                    self._cmc_info_ttl_sec <= 0 or (now_m - inf_m) <= self._cmc_info_ttl_sec
                ):
                    age_days = (now - listed_at).total_seconds() / 86400.0
                    # preserve derived ratio if present; else derive
                    vol_mcap = snap_out.vol_mcap_24h_pct
                    if vol_mcap is None:
                        vol_mcap = _safe_div_pct(snap_out.volume_24h_usd, snap_out.market_cap_usd)

                    snap_out = FundamentalsSnapshot(
                        symbol=snap_out.symbol,
                        fetched_at=snap_out.fetched_at,
                        source=snap_out.source,
                        market_cap_usd=snap_out.market_cap_usd,
                        fdv_usd=snap_out.fdv_usd,
                        vol_mcap_24h_pct=vol_mcap,
                        circulating_supply=snap_out.circulating_supply,
                        total_supply=snap_out.total_supply,
                        max_supply=snap_out.max_supply,
                        listed_at=listed_at,
                        age_days=age_days,
                        rank=snap_out.rank,
                        price_usd=snap_out.price_usd,
                        volume_24h_usd=snap_out.volume_24h_usd,
                        holders_count=snap_out.holders_count,
                        holders_top10_percent=snap_out.holders_top10_percent,
                        holders_others_percent=snap_out.holders_others_percent,
                        extra=dict(snap_out.extra),
                    )

        snap_tok = self._apply_tokenomics_cached(asset_symbol, snap_out, now_m=now_m)
        if snap_tok is not snap_out:
            self._cache_quotes[asset_symbol] = (snap_tok, fetched_m)
            return snap_tok

        # ensure derived ratio is present if we have enough data
        if snap_out.vol_mcap_24h_pct is None:
            vol_mcap = _safe_div_pct(snap_out.volume_24h_usd, snap_out.market_cap_usd)
            if vol_mcap is not None:
                snap2 = FundamentalsSnapshot(
                    symbol=snap_out.symbol,
                    fetched_at=snap_out.fetched_at,
                    source=snap_out.source,
                    market_cap_usd=snap_out.market_cap_usd,
                    fdv_usd=snap_out.fdv_usd,
                    vol_mcap_24h_pct=vol_mcap,
                    circulating_supply=snap_out.circulating_supply,
                    total_supply=snap_out.total_supply,
                    max_supply=snap_out.max_supply,
                    listed_at=snap_out.listed_at,
                    age_days=snap_out.age_days,
                    rank=snap_out.rank,
                    price_usd=snap_out.price_usd,
                    volume_24h_usd=snap_out.volume_24h_usd,
                    holders_count=snap_out.holders_count,
                    holders_top10_percent=snap_out.holders_top10_percent,
                    holders_others_percent=snap_out.holders_others_percent,
                    extra=dict(snap_out.extra),
                )
                self._cache_quotes[asset_symbol] = (snap2, fetched_m)
                return snap2

        return snap_out

    # -------- internal: CMC refresh --------

    def _refresh_cmc_quotes(self, asset_symbols: List[str], *, now: datetime) -> None:
        if self._cmc_client is None:
            return
        if not asset_symbols:
            return

        now_m = time.monotonic()
        batches = _chunks([str(s).upper() for s in asset_symbols if s], self._cmc_safe_batch)

        for batch in batches:
            if not batch:
                continue
            try:
                quotes = self._cmc_client.quotes_latest(batch, convert="USD")  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001
                self._refresh_cmc_quotes_split(batch, now=now, now_m=now_m, err=e)
                continue

            if not isinstance(quotes, dict) or not quotes:
                continue

            for sym, q in quotes.items():
                if not sym:
                    continue
                sym_u = str(sym).upper()

                # Accept both "new contract" and legacy keys (cmc_api.py now provides both)
                price = _safe_float(q.get("price"))
                mcap = _safe_float(q.get("market_cap_usd")) or _safe_float(q.get("market_cap"))
                vol24 = _safe_float(q.get("volume_24h_usd")) or _safe_float(q.get("volume_24h"))
                fdv = _safe_float(q.get("fdv_usd")) or _safe_float(q.get("fully_diluted_market_cap")) or _safe_float(q.get("fdv"))
                rank = _safe_float(q.get("cmc_rank"))
                last_updated = _parse_dt(q.get("last_updated"))

                circ = _safe_float(q.get("circulating_supply"))
                total = _safe_float(q.get("total_supply"))
                max_supply = _safe_float(q.get("max_supply"))

                vol_mcap = _safe_div_pct(vol24, mcap)

                tok = self._get_cmc_tokenomics_cached(sym_u, now_m=now_m) or {}
                tf = _extract_tokenomics_fields(tok) if tok else {}

                extra = dict(q)
                extra["provider"] = "cmc"
                if last_updated is not None:
                    extra["last_updated_dt"] = last_updated.isoformat()

                listed_at = None
                age_days = None
                inf = self._cache_info.get(sym_u)
                if inf is not None:
                    la, inf_m = inf
                    if la is not None and (self._cmc_info_ttl_sec <= 0 or (now_m - inf_m) <= self._cmc_info_ttl_sec):
                        listed_at = la
                        age_days = (now - la).total_seconds() / 86400.0

                snap = FundamentalsSnapshot(
                    symbol=sym_u,
                    fetched_at=now,
                    source="coinmarketcap",
                    market_cap_usd=mcap,
                    fdv_usd=fdv,
                    vol_mcap_24h_pct=vol_mcap,
                    circulating_supply=circ if circ is not None else (tf.get("circulating_supply") if isinstance(tf, dict) else None),
                    total_supply=total if total is not None else (tf.get("total_supply") if isinstance(tf, dict) else None),
                    max_supply=max_supply if max_supply is not None else (tf.get("max_supply") if isinstance(tf, dict) else None),
                    listed_at=listed_at,
                    age_days=age_days,
                    rank=rank,
                    price_usd=price,
                    volume_24h_usd=vol24,
                    holders_count=(tf.get("holders_count") if isinstance(tf, dict) else None),
                    holders_top10_percent=(tf.get("holders_top10_percent") if isinstance(tf, dict) else None),
                    holders_others_percent=(tf.get("holders_others_percent") if isinstance(tf, dict) else None),
                    extra=extra,
                )
                self._cache_quotes[sym_u] = (snap, now_m)

    def _refresh_cmc_quotes_split(self, batch: List[str], *, now: datetime, now_m: float, err: Exception) -> None:
        if not batch:
            return
        if len(batch) == 1:
            s = batch[0]
            logger.debug("CMC quotes skip symbol=%s (batch failed): %s", s, err)
            return

        mid = len(batch) // 2
        left = batch[:mid]
        right = batch[mid:]

        for part in (left, right):
            if not part:
                continue
            try:
                quotes = self._cmc_client.quotes_latest(part, convert="USD")  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001
                self._refresh_cmc_quotes_split(part, now=now, now_m=now_m, err=e)
                continue

            if not isinstance(quotes, dict) or not quotes:
                continue

            for sym, q in quotes.items():
                if not sym:
                    continue
                sym_u = str(sym).upper()

                price = _safe_float(q.get("price"))
                mcap = _safe_float(q.get("market_cap_usd")) or _safe_float(q.get("market_cap"))
                vol24 = _safe_float(q.get("volume_24h_usd")) or _safe_float(q.get("volume_24h"))
                fdv = _safe_float(q.get("fdv_usd")) or _safe_float(q.get("fully_diluted_market_cap")) or _safe_float(q.get("fdv"))
                rank = _safe_float(q.get("cmc_rank"))
                last_updated = _parse_dt(q.get("last_updated"))

                circ = _safe_float(q.get("circulating_supply"))
                total = _safe_float(q.get("total_supply"))
                max_supply = _safe_float(q.get("max_supply"))

                vol_mcap = _safe_div_pct(vol24, mcap)

                tok = self._get_cmc_tokenomics_cached(sym_u, now_m=now_m) or {}
                tf = _extract_tokenomics_fields(tok) if tok else {}

                extra = dict(q)
                extra["provider"] = "cmc"
                if last_updated is not None:
                    extra["last_updated_dt"] = last_updated.isoformat()

                listed_at = None
                age_days = None
                inf = self._cache_info.get(sym_u)
                if inf is not None:
                    la, inf_m = inf
                    if la is not None and (self._cmc_info_ttl_sec <= 0 or (now_m - inf_m) <= self._cmc_info_ttl_sec):
                        listed_at = la
                        age_days = (now - la).total_seconds() / 86400.0

                snap = FundamentalsSnapshot(
                    symbol=sym_u,
                    fetched_at=now,
                    source="coinmarketcap",
                    market_cap_usd=mcap,
                    fdv_usd=fdv,
                    vol_mcap_24h_pct=vol_mcap,
                    circulating_supply=circ if circ is not None else (tf.get("circulating_supply") if isinstance(tf, dict) else None),
                    total_supply=total if total is not None else (tf.get("total_supply") if isinstance(tf, dict) else None),
                    max_supply=max_supply if max_supply is not None else (tf.get("max_supply") if isinstance(tf, dict) else None),
                    listed_at=listed_at,
                    age_days=age_days,
                    rank=rank,
                    price_usd=price,
                    volume_24h_usd=vol24,
                    holders_count=(tf.get("holders_count") if isinstance(tf, dict) else None),
                    holders_top10_percent=(tf.get("holders_top10_percent") if isinstance(tf, dict) else None),
                    holders_others_percent=(tf.get("holders_others_percent") if isinstance(tf, dict) else None),
                    extra=extra,
                )
                self._cache_quotes[sym_u] = (snap, now_m)

    def _refresh_cmc_tokenomics_if_needed(self, asset_symbols: List[str], *, now: datetime) -> None:
        if self._cmc_client is None:
            return
        if not hasattr(self._cmc_client, "tokenomics"):
            return
        if not asset_symbols:
            return

        now_m = time.monotonic()

        need: List[str] = []
        for s in [str(x).upper() for x in asset_symbols if x]:
            c = self._cache_tokenomics.get(s)
            if c is None:
                need.append(s)
                continue
            _, fetched_m = c
            if self._cmc_tokenomics_ttl_sec > 0 and (now_m - fetched_m) > self._cmc_tokenomics_ttl_sec:
                need.append(s)

        if not need:
            return

        batches = _chunks(need, self._cmc_safe_batch)

        for batch in batches:
            if not batch:
                continue
            try:
                data = self._cmc_client.tokenomics(batch)  # type: ignore[attr-defined]
            except Exception as e:  # noqa: BLE001
                logger.debug("CMC tokenomics batch failed (%s): %s", ",".join(batch[:5]), e)
                continue

            if not isinstance(data, dict) or not data:
                continue

            for sym, node in data.items():
                sym_u = str(sym).upper()
                if not sym_u or not isinstance(node, dict):
                    continue
                self._cache_tokenomics[sym_u] = (node, now_m)

                q = self._cache_quotes.get(sym_u)
                if q is not None:
                    snap, fetched_m = q
                    enriched = self._apply_tokenomics_cached(sym_u, snap, now_m=now_m)
                    if enriched is not snap:
                        self._cache_quotes[sym_u] = (enriched, fetched_m)

    def _refresh_cmc_info_if_needed(self, asset_symbols: List[str], *, now: datetime) -> None:
        if self._cmc_client is None:
            return
        if not asset_symbols:
            return

        now_m = time.monotonic()

        if self._cmc_info_min_interval_sec > 0 and (now_m - self._last_cmc_info_refresh_mono) < self._cmc_info_min_interval_sec:
            return

        need: List[str] = []
        for s in [str(x).upper() for x in asset_symbols if x]:
            last_fail = self._cmc_info_fail.get(s)
            if last_fail is not None and self._cmc_info_fail_retry_sec > 0:
                if (now_m - last_fail) < self._cmc_info_fail_retry_sec:
                    continue

            c = self._cache_info.get(s)
            if c is None:
                need.append(s)
                continue
            listed_at, fetched_m = c
            if listed_at is None:
                need.append(s)
                continue
            if self._cmc_info_ttl_sec > 0 and (now_m - fetched_m) > self._cmc_info_ttl_sec:
                need.append(s)

        if not need:
            return

        batches = _chunks(need, self._cmc_safe_batch)

        any_success = False
        for batch in batches:
            if not batch:
                continue
            try:
                info = self._cmc_client.info(batch)  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001
                self._refresh_cmc_info_split(batch, now_m=now_m, err=e)
                continue

            if not isinstance(info, dict) or not info:
                continue

            any_success = True
            for sym, node in info.items():
                sym_u = str(sym).upper()
                listed_at = _parse_dt((node or {}).get("date_added"))

                prev = self._cache_info.get(sym_u)
                if listed_at is None and prev is not None and prev[0] is not None:
                    continue

                self._cache_info[sym_u] = (listed_at, now_m)

                if listed_at is None:
                    self._cmc_info_fail[sym_u] = now_m
                else:
                    self._cmc_info_fail.pop(sym_u, None)

        if any_success:
            self._last_cmc_info_refresh_mono = now_m

    def _refresh_cmc_info_split(self, batch: List[str], *, now_m: float, err: Exception) -> None:
        if not batch:
            return
        if len(batch) == 1:
            s = batch[0]
            self._cmc_info_fail[s] = now_m
            logger.debug("CMC info skip symbol=%s (batch failed): %s", s, err)
            return

        mid = len(batch) // 2
        left = batch[:mid]
        right = batch[mid:]

        for part in (left, right):
            if not part:
                continue
            try:
                info = self._cmc_client.info(part)  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001
                self._refresh_cmc_info_split(part, now_m=now_m, err=e)
                continue

            if not isinstance(info, dict) or not info:
                continue

            for sym, node in info.items():
                sym_u = str(sym).upper()
                listed_at = _parse_dt((node or {}).get("date_added"))

                prev = self._cache_info.get(sym_u)
                if listed_at is None and prev is not None and prev[0] is not None:
                    continue

                self._cache_info[sym_u] = (listed_at, now_m)
                if listed_at is None:
                    self._cmc_info_fail[sym_u] = now_m
                else:
                    self._cmc_info_fail.pop(sym_u, None)

    # -------- merge / legacy providers --------

    def _merge(
        self,
        cr: Optional[FundamentalsSnapshot],
        cc: Optional[FundamentalsSnapshot],
        symbol: str,
        now: datetime,
    ) -> FundamentalsSnapshot:
        if cr and cc:
            extra = dict(cr.extra)
            extra.update({f"cc_{k}": v for k, v in cc.extra.items()})
            mcap = cr.market_cap_usd if cr.market_cap_usd is not None else cc.market_cap_usd
            vol24 = cc.volume_24h_usd if cc.volume_24h_usd is not None else cr.volume_24h_usd
            vol_mcap = _safe_div_pct(vol24, mcap)
            return FundamentalsSnapshot(
                symbol=symbol,
                fetched_at=now,
                source="mixed",
                market_cap_usd=mcap,
                fdv_usd=cr.fdv_usd if cr.fdv_usd is not None else cc.fdv_usd,
                vol_mcap_24h_pct=vol_mcap,
                circulating_supply=cr.circulating_supply if cr.circulating_supply is not None else cc.circulating_supply,
                total_supply=cr.total_supply if cr.total_supply is not None else cc.total_supply,
                max_supply=cr.max_supply if cr.max_supply is not None else cc.max_supply,
                listed_at=cr.listed_at if cr.listed_at is not None else cc.listed_at,
                age_days=cr.age_days if cr.age_days is not None else cc.age_days,
                rank=cr.rank if cr.rank is not None else cc.rank,
                price_usd=cc.price_usd if cc.price_usd is not None else cr.price_usd,
                volume_24h_usd=vol24,
                holders_count=cr.holders_count if cr.holders_count is not None else cc.holders_count,
                holders_top10_percent=cr.holders_top10_percent if cr.holders_top10_percent is not None else cc.holders_top10_percent,
                holders_others_percent=cr.holders_others_percent if cr.holders_others_percent is not None else cc.holders_others_percent,
                extra=extra,
            )
        if cr:
            # ensure derived ratio (best-effort)
            if cr.vol_mcap_24h_pct is None:
                v = _safe_div_pct(cr.volume_24h_usd, cr.market_cap_usd)
                if v is not None:
                    return FundamentalsSnapshot(
                        symbol=cr.symbol,
                        fetched_at=cr.fetched_at,
                        source=cr.source,
                        market_cap_usd=cr.market_cap_usd,
                        fdv_usd=cr.fdv_usd,
                        vol_mcap_24h_pct=v,
                        circulating_supply=cr.circulating_supply,
                        total_supply=cr.total_supply,
                        max_supply=cr.max_supply,
                        listed_at=cr.listed_at,
                        age_days=cr.age_days,
                        rank=cr.rank,
                        price_usd=cr.price_usd,
                        volume_24h_usd=cr.volume_24h_usd,
                        holders_count=cr.holders_count,
                        holders_top10_percent=cr.holders_top10_percent,
                        holders_others_percent=cr.holders_others_percent,
                        extra=dict(cr.extra),
                    )
            return cr
        if cc:
            if cc.vol_mcap_24h_pct is None:
                v = _safe_div_pct(cc.volume_24h_usd, cc.market_cap_usd)
                if v is not None:
                    return FundamentalsSnapshot(
                        symbol=cc.symbol,
                        fetched_at=cc.fetched_at,
                        source=cc.source,
                        market_cap_usd=cc.market_cap_usd,
                        fdv_usd=cc.fdv_usd,
                        vol_mcap_24h_pct=v,
                        circulating_supply=cc.circulating_supply,
                        total_supply=cc.total_supply,
                        max_supply=cc.max_supply,
                        listed_at=cc.listed_at,
                        age_days=cc.age_days,
                        rank=cc.rank,
                        price_usd=cc.price_usd,
                        volume_24h_usd=cc.volume_24h_usd,
                        holders_count=cc.holders_count,
                        holders_top10_percent=cc.holders_top10_percent,
                        holders_others_percent=cc.holders_others_percent,
                        extra=dict(cc.extra),
                    )
            return cc

        return FundamentalsSnapshot(
            symbol=symbol,
            fetched_at=now,
            source="none",
            extra={"reason": "all providers disabled or failed"},
        )

    # -------- CoinRanking --------

    def _cr_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self._cr_api_key:
            headers["x-access-token"] = self._cr_api_key
        return headers

    def _fetch_from_coinranking(self, asset_symbol: str, now: datetime) -> Optional[FundamentalsSnapshot]:
        cached = self._legacy_cache.get(asset_symbol)
        if cached is not None and (time.monotonic() - cached[0]) <= max(5.0, self._cr_refresh_sec):
            return cached[1]

        try:
            qs = urlencode({"symbols[]": asset_symbol, "limit": 100}, doseq=True)
            url = f"{self._cr_base_url}/coins?{qs}"
            data = _http_get_json(url, headers=self._cr_headers(), timeout=self._cr_timeout)

            coins = (((data or {}).get("data") or {}).get("coins")) or []
            if not isinstance(coins, list) or not coins:
                return None

            coin = None
            for c in coins:
                if str(c.get("symbol", "")).upper() == asset_symbol.upper():
                    coin = c
                    break
            if coin is None:
                coin = coins[0]

            uuid = str(coin.get("uuid") or "")
            if uuid:
                self._cr_uuid_cache[asset_symbol] = uuid
            else:
                uuid = self._cr_uuid_cache.get(asset_symbol, "")

            market_cap = _safe_float(coin.get("marketCap"))
            rank = _safe_float(coin.get("rank"))

            listed_at_dt = None
            age_days = None
            if coin.get("listedAt") is not None:
                listed_at_dt = _ms_or_s_to_dt(coin.get("listedAt"))
                if listed_at_dt:
                    age_days = (now - listed_at_dt).total_seconds() / 86400.0

            circulating = total = max_supply = None
            fdv = None
            vol24 = None
            price = None

            extra: Dict[str, Any] = {"name": coin.get("name"), "uuid": uuid}

            if uuid:
                url2 = f"{self._cr_base_url}/coin/{uuid}"
                d2 = _http_get_json(url2, headers=self._cr_headers(), timeout=self._cr_timeout)
                coin2 = (((d2 or {}).get("data") or {}).get("coin")) or {}
                if isinstance(coin2, dict) and coin2:
                    supply = coin2.get("supply") or {}
                    if isinstance(supply, dict):
                        circulating = _safe_float(supply.get("circulating"))
                        total = _safe_float(supply.get("total"))
                        max_supply = _safe_float(supply.get("max"))

                    fdv = _safe_float(coin2.get("fullyDilutedMarketCap")) or _safe_float(coin2.get("fdv"))

                    # not always present, but try (best-effort)
                    price = _safe_float(coin2.get("price"))
                    vol24 = _safe_float(coin2.get("24hVolume")) or _safe_float(coin2.get("volume"))

            vol_mcap = _safe_div_pct(vol24, market_cap)

            snap = FundamentalsSnapshot(
                symbol=asset_symbol,
                fetched_at=now,
                source="coinranking",
                market_cap_usd=market_cap,
                fdv_usd=fdv,
                vol_mcap_24h_pct=vol_mcap,
                circulating_supply=circulating,
                total_supply=total,
                max_supply=max_supply,
                listed_at=listed_at_dt,
                age_days=age_days,
                rank=rank,
                price_usd=price,
                volume_24h_usd=vol24,
                extra=extra,
            )
            self._legacy_cache[asset_symbol] = (time.monotonic(), snap)
            return snap

        except Exception as e:  # noqa: BLE001
            logger.debug("CoinRanking fundamentals fetch failed for %s: %s", asset_symbol, e)
            return None

    # -------- CryptoCompare --------

    def _cc_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self._cc_api_key:
            headers["authorization"] = f"Apikey {self._cc_api_key}"
        return headers

    def _fetch_from_cryptocompare(self, asset_symbol: str, now: datetime) -> Optional[FundamentalsSnapshot]:
        key = f"cc:{asset_symbol}"
        cached = self._legacy_cache.get(key)
        if cached is not None and (time.monotonic() - cached[0]) <= max(5.0, self._cc_refresh_sec):
            return cached[1]

        try:
            qs = urlencode({"fsyms": asset_symbol, "tsyms": "USD"})
            url = f"{self._cc_base_url}/data/pricemultifull?{qs}"
            data = _http_get_json(url, headers=self._cc_headers(), timeout=self._cc_timeout)

            raw = (data or {}).get("RAW") or {}
            if not isinstance(raw, dict):
                return None

            node = raw.get(asset_symbol) or {}
            if not isinstance(node, dict):
                return None

            usd = node.get("USD") or {}
            if not isinstance(usd, dict) or not usd:
                return None

            price = _safe_float(usd.get("PRICE"))
            vol24 = _safe_float(usd.get("VOLUME24HOURTO")) or _safe_float(usd.get("VOLUMEDAYTO"))
            mcap = _safe_float(usd.get("MKTCAP"))
            circ = _safe_float(usd.get("CIRCULATINGSUPPLY"))
            supply = _safe_float(usd.get("SUPPLY"))

            vol_mcap = _safe_div_pct(vol24, mcap)

            extra = {
                "cryptocompare_market": usd.get("MARKET"),
                "cryptocompare_lastupdate": usd.get("LASTUPDATE"),
            }

            snap = FundamentalsSnapshot(
                symbol=asset_symbol,
                fetched_at=now,
                source="cryptocompare",
                market_cap_usd=mcap,
                vol_mcap_24h_pct=vol_mcap,
                circulating_supply=circ,
                total_supply=supply,
                price_usd=price,
                volume_24h_usd=vol24,
                extra=extra,
            )
            self._legacy_cache[key] = (time.monotonic(), snap)
            return snap

        except Exception as e:  # noqa: BLE001
            logger.debug("CryptoCompare fundamentals fetch failed for %s: %s", asset_symbol, e)
            return None


class FundamentalsService(FundamentalsProvider):
    """
    Backward-compatible alias for older imports.
    signals.py imports FundamentalsService and expects .get(symbol).
    """
    pass

    def _fetch_from_coingecko(self, asset_symbol: str, now: datetime) -> Optional[FundamentalsSnapshot]:
        """
        Fetch fundamentals from CoinGecko (free API).
        
        CoinGecko provides market_cap, fdv, volume_24h, and other data for free.
        Rate limit: 10-50 calls/minute depending on IP.
        
        Returns snapshot with market_cap_usd, fdv_usd, volume_24h_usd, price_usd.
        """
        # Check cache first
        now_m = time.monotonic()
        cache_key = f"coingecko:{asset_symbol}"
        cached = self._bybit_fund_cache.get(cache_key)  # reuse cache dict
        if cached is not None:
            snap, fetched_m = cached
            if (now_m - fetched_m) <= 600.0:  # 10 min TTL for CoinGecko
                return snap
        
        # Map asset symbol to CoinGecko ID
        # Common mappings (можно расширить)
        symbol_lower = asset_symbol.lower()
        
        # CoinGecko uses different IDs than ticker symbols
        # This is a basic mapping - можно добавить больше
        coingecko_id_map = {
            "btc": "bitcoin",
            "eth": "ethereum",
            "sol": "solana",
            "xrp": "ripple",
            "ada": "cardano",
            "doge": "dogecoin",
            "shib": "shiba-inu",
            "avax": "avalanche-2",
            "dot": "polkadot",
            "link": "chainlink",
            "matic": "matic-network",
            "uni": "uniswap",
            "atom": "cosmos",
            "ltc": "litecoin",
            "etc": "ethereum-classic",
            "xlm": "stellar",
            "near": "near",
            "algo": "algorand",
            "ftm": "fantom",
            "ape": "apecoin",
            "sand": "the-sandbox",
            "mana": "decentraland",
            "aave": "aave",
            "axs": "axie-infinity",
            "crv": "curve-dao-token",
            "ldo": "lido-dao",
            "mkr": "maker",
            "snx": "synthetix-network-token",
            "comp": "compound-governance-token",
            "arb": "arbitrum",
            "op": "optimism",
            "sui": "sui",
            "apt": "aptos",
            "inj": "injective-protocol",
            "sei": "sei-network",
            "tia": "celestia",
            "jup": "jupiter-exchange-solana",
            "wif": "dogwifhat",
            "pepe": "pepe",
            "bonk": "bonk",
            "floki": "floki",
            "rndr": "render-token",
            "fet": "fetch-ai",
            "grt": "the-graph",
            "fil": "filecoin",
            "imx": "immutable-x",
            "blur": "blur",
            "strk": "starknet",
            "zro": "layerzero",
            "io": "io-net",
            "not": "notcoin",
            "ton": "the-open-network",
            "wld": "worldcoin-wld",
            "zk": "zksync",
            "turbo": "turbo",
            "mew": "cat-in-a-dogs-world",
            "brett": "brett",
            "popcat": "popcat",
            "1000pepe": "pepe",
            "1000shib": "shiba-inu",
            "1000bonk": "bonk",
            "1000floki": "floki",
            "1000lunc": "terra-luna",
        }
        
        # Handle 1000X symbols
        search_symbol = symbol_lower
        if search_symbol.startswith("1000"):
            search_symbol = search_symbol[4:]
        
        coin_id = coingecko_id_map.get(search_symbol)
        
        if not coin_id:
            # Try direct symbol as ID (works for many coins)
            coin_id = search_symbol
        
        try:
            # CoinGecko API endpoint
            url = f"https://api.coingecko.com/api/v3/coins/{coin_id}?localization=false&tickers=false&market_data=true&community_data=false&developer_data=false&sparkline=false"
            
            resp = requests.get(url, timeout=10.0, headers={"accept": "application/json"})
            
            if resp.status_code == 404:
                # Coin not found, try search
                search_url = f"https://api.coingecko.com/api/v3/search?query={search_symbol}"
                search_resp = requests.get(search_url, timeout=8.0)
                if search_resp.status_code == 200:
                    search_data = search_resp.json()
                    coins = search_data.get("coins", [])
                    if coins:
                        # Take first match
                        coin_id = coins[0].get("id")
                        if coin_id:
                            url = f"https://api.coingecko.com/api/v3/coins/{coin_id}?localization=false&tickers=false&market_data=true&community_data=false&developer_data=false&sparkline=false"
                            resp = requests.get(url, timeout=10.0)
            
            if resp.status_code != 200:
                logger.debug("CoinGecko API returned %d for %s", resp.status_code, asset_symbol)
                return None
            
            data = resp.json()
            market_data = data.get("market_data", {})
            
            if not market_data:
                return None
            
            # Extract values
            price = _safe_float(market_data.get("current_price", {}).get("usd"))
            market_cap = _safe_float(market_data.get("market_cap", {}).get("usd"))
            fdv = _safe_float(market_data.get("fully_diluted_valuation", {}).get("usd"))
            volume_24h = _safe_float(market_data.get("total_volume", {}).get("usd"))
            
            circulating_supply = _safe_float(market_data.get("circulating_supply"))
            total_supply = _safe_float(market_data.get("total_supply"))
            max_supply = _safe_float(market_data.get("max_supply"))
            
            # Market cap rank
            rank = _safe_float(data.get("market_cap_rank"))
            
            # Calculate vol/mcap ratio
            vol_mcap_pct = None
            if market_cap and market_cap > 0 and volume_24h:
                vol_mcap_pct = (volume_24h / market_cap) * 100.0
            
            snap = FundamentalsSnapshot(
                symbol=asset_symbol,
                fetched_at=now,
                source="coingecko",
                market_cap_usd=market_cap,
                fdv_usd=fdv,
                vol_mcap_24h_pct=vol_mcap_pct,
                circulating_supply=circulating_supply,
                total_supply=total_supply,
                max_supply=max_supply,
                listed_at=None,
                age_days=None,
                rank=rank,
                price_usd=price,
                volume_24h_usd=volume_24h,
                holders_count=None,
                holders_top10_percent=None,
                holders_others_percent=None,
                extra={"coingecko_id": coin_id},
            )
            
            self._bybit_fund_cache[cache_key] = (snap, now_m)
            return snap
            
        except Exception as e:
            logger.debug("CoinGecko fetch failed for %s: %s", asset_symbol, e)
            return None


# ============================================================
# ИСПРАВЛЕННЫЙ МЕТОД _fetch_from_bybit:
# (заменить существующий полностью)
# ============================================================


    def _fetch_from_bybit(self, asset_symbol: str, now: datetime) -> Optional[FundamentalsSnapshot]:
        """Fetch best-effort fundamentals from Bybit.
        
        Important: Bybit tickers endpoint provides price + 24h volume/turnover.
        Market Cap and FDV are NOT available from Bybit API directly.
        
        For market cap/FDV, use CoinGecko (via _fetch_from_coingecko method).
        
        This method now:
          - Prioritizes LINEAR (futures) category since most tracked symbols are futures-only
          - Falls back to spot if linear not available
          - Returns price and volume data (market_cap/fdv will be None)
        """
        if not self._bybit_fund_enabled or self._bybit_fund_session is None:
            return None

        now_m = time.monotonic()
        cached = self._bybit_fund_cache.get(asset_symbol)
        if cached is not None:
            snap, fetched_m = cached
            if self._bybit_fund_ttl_sec > 0 and (now_m - fetched_m) <= self._bybit_fund_ttl_sec:
                return snap

        symbol = f"{asset_symbol}USDT"
        
        # IMPORTANT: Try LINEAR (futures) FIRST since most coins are futures-only on Bybit
        categories_to_try = ["linear", "spot"]
        if self._bybit_fund_categories:
            # If user specified categories, respect that order but ensure linear is tried
            categories_to_try = list(self._bybit_fund_categories)
            if "linear" not in categories_to_try:
                categories_to_try.insert(0, "linear")
        
        for cat in categories_to_try:
            cat_s = str(cat).strip().lower()
            if not cat_s:
                continue

            try:
                url = f"https://api.bybit.com/v5/market/tickers?category={cat_s}&symbol={symbol}"
                resp = self._bybit_fund_session.get(url, timeout=8.0)
                resp.raise_for_status()
                data = resp.json()
                
                if data.get("retCode") != 0:
                    continue
                    
                tickers = data.get("result", {}).get("list", [])
                if not tickers:
                    continue

                ticker = tickers[0]
                price = _safe_float(ticker.get("lastPrice"))

                # Bybit uses different volume fields across categories
                turnover_24h = _safe_float(ticker.get("turnover24h"))
                vol_24h = _safe_float(ticker.get("volume24h"))
                vol_quote = turnover_24h or _safe_float(ticker.get("volume24hQuote")) or turnover_24h

                if price is None or price <= 0:
                    continue

                # NOTE: market_cap and fdv are NOT available from Bybit tickers
                # They will be fetched from CoinGecko separately
                snap = FundamentalsSnapshot(
                    symbol=asset_symbol,
                    fetched_at=now,
                    source=f"bybit:{cat_s}",
                    market_cap_usd=None,  # Not available from Bybit
                    fdv_usd=None,  # Not available from Bybit
                    vol_mcap_24h_pct=None,
                    circulating_supply=None,
                    total_supply=None,
                    max_supply=None,
                    listed_at=None,
                    age_days=None,
                    rank=None,
                    price_usd=price,
                    volume_24h_usd=vol_quote or vol_24h,
                    holders_count=None,
                    holders_top10_percent=None,
                    holders_others_percent=None,
                    extra={"bybit_category": cat_s, "bybit_ticker": ticker},
                )

                self._bybit_fund_cache[asset_symbol] = (snap, now_m)
                return snap

            except Exception as e:
                logger.debug("Bybit fundamentals fetch failed for %s (cat=%s): %s", asset_symbol, cat_s, e)
                continue

        return None
