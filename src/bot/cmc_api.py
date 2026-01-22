# src/bot/cmc_api.py
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CMCClientConfig:
    """
    Минимальная конфигурация клиента CMC.

    base_url: "https://pro-api.coinmarketcap.com/v1"
    api_key:  ключ CMC (X-CMC_PRO_API_KEY)
    timeout_seconds: таймаут HTTP
    max_symbols_per_request: батчинг symbols=... (для ~30 можно 1 запросом)
    """
    base_url: str
    api_key: str
    timeout_seconds: float = 8.0
    max_symbols_per_request: int = 100  # безопасно для ваших ~30


class CoinMarketCapAPIError(RuntimeError):
    pass


class CMCAPI:
    """
    Лёгкий клиент CoinMarketCap API (v1) для fundamentals.

    Реализованы:
      - quotes_latest(symbols, convert="USD")     (Pro API)
      - info(symbols)                             (Pro API)
      - tokenomics(symbols): holders / distribution (через CMC веб-страницу /__NEXT_DATA__)

    ВАЖНО (контракт на выход quotes_latest):
    - Возвращаем per-symbol dict, где для USD присутствуют:
        market_cap_usd
        volume_24h_usd
        fdv_usd
      (плюс legacy-ключи market_cap/volume_24h/fully_diluted_market_cap для обратной совместимости)

    Быстрая проверка (debug):
    - включи DEBUG для логгеров "bot.cmc_api" и "bot.fundamentals"
    - смотри строки вида:
        "CMC WEB GET ... status=... dt=...s len=..."
      и сообщения:
        "__NEXT_DATA__ missing ..."
      Если __NEXT_DATA__ missing, чаще всего это блокировка/капча/антибот или изменение шаблона страницы.
    """

    _NEXT_DATA_RE = re.compile(
        r'<script[^>]+id="__NEXT_DATA__"[^>]*>\s*(\{.*?\})\s*</script>',
        re.DOTALL | re.IGNORECASE,
    )

    _CMC_WEB_BASE = "https://coinmarketcap.com"

    def __init__(self, cfg: CMCClientConfig) -> None:
        self._cfg = cfg

        # session for pro-api
        self._session = requests.Session()
        self._session.headers.update(
            {
                "X-CMC_PRO_API_KEY": cfg.api_key,
                "Accepts": "application/json",
                "User-Agent": "SalesdlyaTG/1.0 (CMC client)",
            }
        )

        # session for website (no api key required; keep headers browser-ish)
        self._web = requests.Session()
        self._web.headers.update(
            {
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9",
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
                "Connection": "keep-alive",
            }
        )

        # cache slugs so tokenomics() doesn't call info() every time
        self._slug_cache: Dict[str, str] = {}

        # light pacing to reduce rate-limit risk
        self._last_web_req_mono: float = 0.0

    # ----------------------------
    # Public API (Pro API)
    # ----------------------------

    def quotes_latest(self, symbols: List[str], convert: str = "USD") -> Dict[str, Dict[str, Any]]:
        """
        /cryptocurrency/quotes/latest

        Контракт:
          - market_cap_usd, volume_24h_usd, fdv_usd (если есть в ответе CMC)
          - plus legacy keys for compatibility
        """
        syms = self._normalize_symbols(symbols)
        if not syms:
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        for batch in self._batches(syms, self._cfg.max_symbols_per_request):
            params = {"symbol": ",".join(batch), "convert": convert}
            data = self._get_json("/cryptocurrency/quotes/latest", params=params)
            out.update(self._parse_quotes_latest(data, convert=convert))
        return out

    def info(self, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        /cryptocurrency/info
        """
        syms = self._normalize_symbols(symbols)
        if not syms:
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        for batch in self._batches(syms, self._cfg.max_symbols_per_request):
            params = {"symbol": ",".join(batch)}
            data = self._get_json("/cryptocurrency/info", params=params)
            out.update(self._parse_info(data))
        return out

    # ----------------------------
    # Public API (Web scrape)
    # ----------------------------

    def tokenomics(self, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Tokenomics / holders / holders distribution (best-effort).

        Алгоритм:
          1) получаем slug через info() (и кешируем)
          2) идём на https://coinmarketcap.com/currencies/{slug}/holders/ (fallback: /tokenomics/)
          3) парсим __NEXT_DATA__ JSON и пытаемся вытащить:
             - holders_count
             - holders_top10_percent
             - holders_others_percent (если нет, считаем как 100 - top10 при адекватном top10)
             - supply: circulating/total/max (опционально)

        Возвращаем per-symbol dict с нормализованными ключами:
          holders_count, holders_top10_percent, holders_others_percent,
          circulating_supply, total_supply, max_supply
        """
        syms = self._normalize_symbols(symbols)
        if not syms:
            return {}

        # ensure slugs (use cache + fetch missing)
        missing = [s for s in syms if s not in self._slug_cache]
        if missing:
            try:
                info = self.info(missing)
                for sym, node in info.items():
                    slug = str((node or {}).get("slug") or "").strip()
                    if slug:
                        self._slug_cache[str(sym).upper()] = slug
            except Exception as e:  # noqa: BLE001
                # tokenomics is nice-to-have; don't hard-fail
                logger.debug("CMC tokenomics: info() failed for slug bootstrap: %s", e)

        out: Dict[str, Dict[str, Any]] = {}

        for sym in syms:
            slug = self._slug_cache.get(sym)
            if not slug:
                continue

            # page 1: holders
            nd = self._fetch_next_data(slug, page="holders")
            if nd is None:
                # fallback page 2: tokenomics
                nd = self._fetch_next_data(slug, page="tokenomics")
            if nd is None:
                continue

            parsed = self._extract_tokenomics_from_next_data(nd)
            if not parsed:
                continue

            # include minimal context
            parsed.setdefault("provider", "cmc_web_next_data")
            parsed.setdefault("slug", slug)
            out[sym] = parsed

        return out

    # ----------------------------
    # HTTP helpers (Pro API)
    # ----------------------------

    def _get_json(self, path: str, *, params: Dict[str, Any]) -> Dict[str, Any]:
        url = self._cfg.base_url.rstrip("/") + path
        t0 = time.monotonic()
        try:
            r = self._session.get(url, params=params, timeout=self._cfg.timeout_seconds)
        except Exception as e:  # noqa: BLE001
            raise CoinMarketCapAPIError(f"CMC request failed: {e}") from e

        dt = time.monotonic() - t0
        if r.status_code != 200:
            try:
                j = r.json()
                status = j.get("status") or {}
                err_msg = status.get("error_message") or r.text
                err_code = status.get("error_code")
                raise CoinMarketCapAPIError(f"CMC HTTP {r.status_code} error_code={err_code} msg={err_msg}")
            except ValueError:
                raise CoinMarketCapAPIError(f"CMC HTTP {r.status_code}: {r.text[:500]}")

        try:
            j = r.json()
        except ValueError as e:
            raise CoinMarketCapAPIError(f"CMC bad JSON: {e}") from e

        status = j.get("status") or {}
        if isinstance(status, dict):
            err_code = status.get("error_code", 0)
            if err_code not in (0, None, "0"):
                err_msg = status.get("error_message") or "unknown"
                raise CoinMarketCapAPIError(f"CMC error_code={err_code} msg={err_msg}")

        logger.debug("CMC GET %s dt=%.3fs params=%s", path, dt, params)
        return j

    # ----------------------------
    # HTTP helpers (website)
    # ----------------------------

    def _pace_web(self, min_interval_sec: float = 0.15) -> None:
        now = time.monotonic()
        dt = now - self._last_web_req_mono
        if dt < min_interval_sec:
            time.sleep(min_interval_sec - dt)
        self._last_web_req_mono = time.monotonic()

    def _fetch_next_data(self, slug: str, *, page: str) -> Optional[Dict[str, Any]]:
        """
        Fetch CMC currency page and extract __NEXT_DATA__ JSON.

        page: "holders"   -> /holders/
              "tokenomics"-> /tokenomics/
        """
        slug = str(slug).strip().strip("/")
        if not slug:
            return None

        self._pace_web()

        url = f"{self._CMC_WEB_BASE}/currencies/{slug}/{page}/"
        t0 = time.monotonic()
        try:
            r = self._web.get(url, timeout=self._cfg.timeout_seconds)
        except Exception as e:  # noqa: BLE001
            logger.debug("CMC web GET failed %s: %s", url, e)
            return None

        dt = time.monotonic() - t0
        html = r.text or ""

        # Quick confirmation lines you asked for:
        logger.debug("CMC WEB GET %s status=%s dt=%.3fs len=%d", url, r.status_code, dt, len(html))

        if r.status_code != 200:
            return None

        m = self._NEXT_DATA_RE.search(html)
        if not m:
            logger.debug("CMC web: __NEXT_DATA__ missing for %s (dt=%.3fs)", url, dt)
            return None

        raw = m.group(1)
        try:
            j = json.loads(raw)
            return j if isinstance(j, dict) else None
        except Exception as e:  # noqa: BLE001
            logger.debug("CMC web: failed to parse __NEXT_DATA__ for %s: %s", url, e)
            return None

    # ----------------------------
    # Parsing helpers (Pro API)
    # ----------------------------

    def _parse_quotes_latest(self, j: Dict[str, Any], *, convert: str) -> Dict[str, Dict[str, Any]]:
        """
        Ожидаем:
          j["data"] = {"BTC": {...}, "ETH": {...}}

        Контракт (USD):
          - market_cap_usd: quote[USD].market_cap
          - volume_24h_usd: quote[USD].volume_24h
          - fdv_usd: quote[USD].fully_diluted_market_cap (fallbacks supported)

        При этом оставляем legacy-поля:
          market_cap, volume_24h, fully_diluted_market_cap, fdv
        чтобы старый код не сломался.
        """
        data = j.get("data") or {}
        if not isinstance(data, dict):
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        conv = str(convert or "USD").upper()

        def _get_quote_num(qd: Dict[str, Any], *keys: str) -> Any:
            for k in keys:
                if k in qd and qd.get(k) not in (None, ""):
                    return qd.get(k)
            return None

        for sym, item in data.items():
            if not isinstance(item, dict):
                continue

            quote = item.get("quote") or {}
            q = quote.get(conv) if isinstance(quote, dict) else None
            if not isinstance(q, dict):
                q = {}

            market_cap = _get_quote_num(q, "market_cap")
            volume_24h = _get_quote_num(q, "volume_24h", "volume24h")
            # CMC обычно: fully_diluted_market_cap
            fdv = _get_quote_num(q, "fully_diluted_market_cap", "fdv")

            # some payloads might have nested / alternative representations; keep best-effort fallbacks
            if fdv is None:
                # very defensive: try root-level fields if ever present (unlikely)
                fdv = item.get("fully_diluted_market_cap") or item.get("fdv")

            out[str(sym).upper()] = {
                "name": item.get("name"),
                "symbol": item.get("symbol") or sym,
                "cmc_rank": item.get("cmc_rank"),
                "last_updated": item.get("last_updated"),
                "price": _get_quote_num(q, "price"),
                # legacy
                "market_cap": market_cap,
                "volume_24h": volume_24h,
                "fully_diluted_market_cap": fdv,
                "fdv": fdv,
                # new explicit USD contract keys
                "market_cap_usd": market_cap,
                "volume_24h_usd": volume_24h,
                "fdv_usd": fdv,
                # supply (root-level in quotes/latest payload) оставляем, хотя дальше в сигнале не используем
                "circulating_supply": item.get("circulating_supply"),
                "total_supply": item.get("total_supply"),
                "max_supply": item.get("max_supply"),
                # changes (optional)
                "percent_change_1h": _get_quote_num(q, "percent_change_1h"),
                "percent_change_24h": _get_quote_num(q, "percent_change_24h"),
                "percent_change_7d": _get_quote_num(q, "percent_change_7d"),
            }

        return out

    def _parse_info(self, j: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        data = j.get("data") or {}
        if not isinstance(data, dict):
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        for sym, item in data.items():
            if not isinstance(item, dict):
                continue
            out[str(sym).upper()] = {
                "id": item.get("id"),
                "name": item.get("name"),
                "symbol": item.get("symbol") or sym,
                "slug": item.get("slug"),
                "date_added": item.get("date_added"),
                "cmc_rank": item.get("rank") or item.get("cmc_rank"),
                "category": item.get("category"),
                "tags": item.get("tags"),
                "platform": item.get("platform"),
                "contract_address": item.get("contract_address"),
            }
        return out

    # ----------------------------
    # Next.js tokenomics extraction
    # ----------------------------

    @staticmethod
    def _to_float(x: Any) -> Optional[float]:
        try:
            if x is None or x == "":
                return None
            v = float(x)
            if v != v:  # NaN
                return None
            return v
        except Exception:
            return None

    @staticmethod
    def _pct(v: Optional[float]) -> Optional[float]:
        """
        Нормализует долю/процент:
        - если 0..1 => считаем долей и переводим в %,
        - если 1..100 => уже процент.
        """
        if v is None:
            return None
        if 0.0 <= v <= 1.0:
            return v * 100.0
        return v

    @staticmethod
    def _walk_dicts(obj: Any) -> Iterable[Dict[str, Any]]:
        stack: List[Any] = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                yield cur
                for v in cur.values():
                    stack.append(v)
            elif isinstance(cur, list):
                for v in cur:
                    stack.append(v)

    def _find_first_number_by_keys(self, obj: Any, keys: List[str]) -> Optional[float]:
        keys_l = {k.lower() for k in keys}
        for node in self._walk_dicts(obj):
            for k, v in node.items():
                if str(k).lower() in keys_l:
                    f = self._to_float(v)
                    if f is not None:
                        return f
        return None

    def _find_best_distribution(self, obj: Any) -> Tuple[Optional[float], Optional[float]]:
        """
        Best-effort to locate top10/others percentages in unknown schemas.
        Tries common key names first, then heuristic matches.
        """
        top10 = self._find_first_number_by_keys(
            obj,
            [
                "holders_top10_percent",
                "top10_percent",
                "top10percentage",
                "top10holderpercentage",
                "top10share",
                "top_10_percent",
                "top_10_percentage",
                "toptenpercent",
                "toptenshare",
            ],
        )
        others = self._find_first_number_by_keys(
            obj,
            [
                "holders_others_percent",
                "others_percent",
                "other_percent",
                "otherspercentage",
                "othersshare",
                "othershare",
                "restpercent",
                "restshare",
            ],
        )

        # heuristic scan inside dicts that contain top10/others-ish keys
        if top10 is None or others is None:
            for node in self._walk_dicts(obj):
                keys_l = {str(k).lower(): k for k in node.keys()}
                t_key = None
                o_key = None
                for kl, orig in keys_l.items():
                    if "top10" in kl and ("percent" in kl or "share" in kl or kl.endswith("pct")):
                        t_key = orig
                    if ("others" in kl or kl == "other" or "rest" in kl) and (
                        "percent" in kl or "share" in kl or kl.endswith("pct")
                    ):
                        o_key = orig
                if top10 is None and t_key is not None:
                    top10 = self._to_float(node.get(t_key))
                if others is None and o_key is not None:
                    others = self._to_float(node.get(o_key))
                if top10 is not None and others is not None:
                    break

        top10 = self._pct(top10)
        others = self._pct(others)
        return top10, others

    def _extract_tokenomics_from_next_data(self, next_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracts normalized tokenomics fields from __NEXT_DATA__ dict.

        Output keys (aligned with fundamentals._extract_tokenomics_fields()):
          holders_count, holders_top10_percent, holders_others_percent,
          circulating_supply, total_supply, max_supply
        """
        obj: Any = next_data

        # holders count
        holders = self._find_first_number_by_keys(
            obj,
            [
                "holders_count",
                "holder_count",
                "holderscount",
                "holdercount",
                "totalholders",
                "holderstotal",
                "uniqueholders",
                "addressescount",
                "addresscount",
            ],
        )

        # distribution
        top10, others = self._find_best_distribution(obj)

        # infer missing side if plausible
        if others is None and top10 is not None and 0.0 <= top10 <= 100.0:
            others = 100.0 - top10
        if top10 is None and others is not None and 0.0 <= others <= 100.0:
            top10 = 100.0 - others

        # supply (optional)
        circ = self._find_first_number_by_keys(
            obj,
            ["circulating_supply", "circulatingsupply", "circulatingsupplynumbers", "circulating"],
        )
        total = self._find_first_number_by_keys(
            obj,
            ["total_supply", "totalsupply", "totalsupplynumbers", "total"],
        )
        mx = self._find_first_number_by_keys(
            obj,
            ["max_supply", "maxsupply", "maxsupplynumbers", "max"],
        )

        out: Dict[str, Any] = {}
        if holders is not None:
            out["holders_count"] = holders
        if top10 is not None:
            out["holders_top10_percent"] = top10
        if others is not None:
            out["holders_others_percent"] = others
        if circ is not None:
            out["circulating_supply"] = circ
        if total is not None:
            out["total_supply"] = total
        if mx is not None:
            out["max_supply"] = mx

        return out

    # ----------------------------
    # Misc helpers
    # ----------------------------

    @staticmethod
    def _normalize_symbols(symbols: List[str]) -> List[str]:
        out: List[str] = []
        for s in symbols or []:
            if not s:
                continue
            t = str(s).strip().upper()
            if t.endswith("USDT"):
                t = t[:-4]
            if t.endswith("USD"):
                t = t[:-3]
            out.append(t)

        seen = set()
        uniq: List[str] = []
        for s in out:
            if s in seen:
                continue
            seen.add(s)
            uniq.append(s)
        return uniq

    @staticmethod
    def _batches(items: List[str], batch_size: int) -> List[List[str]]:
        if batch_size <= 0:
            batch_size = 100
        return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]