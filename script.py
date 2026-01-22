import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen


def post_info(api_url: str, payload: Dict[str, Any], timeout: int = 30) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = Request(api_url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body


def get_first(mapping: Dict[str, Any], keys: List[str]) -> Optional[Any]:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def now_ms() -> int:
    return int(time.time() * 1000)


def ema(values: List[float], period: int) -> Optional[float]:
    if period <= 0 or len(values) < period:
        return None
    k = 2 / (period + 1)
    e = sum(values[:period]) / period
    for v in values[period:]:
        e = v * k + e * (1 - k)
    return e


def atr(candles: List[Dict[str, Any]], period: int) -> Optional[float]:
    if len(candles) < period + 1:
        return None
    trs: List[float] = []
    for i in range(1, len(candles)):
        high = to_float(candles[i].get("h"))
        low = to_float(candles[i].get("l"))
        prev_close = to_float(candles[i - 1].get("c"))
        if high is None or low is None or prev_close is None:
            return None
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        trs.append(tr)
    if len(trs) < period:
        return None
    return sum(trs[-period:]) / period


def typical_price(candle: Dict[str, Any]) -> Optional[float]:
    o = to_float(candle.get("o"))
    h = to_float(candle.get("h"))
    l = to_float(candle.get("l"))
    c = to_float(candle.get("c"))
    if None in (o, h, l, c):
        return None
    return (o + h + l + c) / 4


def parse_meta_and_ctxs(
    resp: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    if isinstance(resp, list) and len(resp) == 2:
        meta, ctxs = resp
        if isinstance(meta, dict) and isinstance(ctxs, list):
            return meta, ctxs
    if isinstance(resp, dict):
        meta = resp.get("meta")
        ctxs = resp.get("assetCtxs") or resp.get("assetContexts")
        if isinstance(meta, dict) and isinstance(ctxs, list):
            return meta, ctxs
    return None, None


def parse_spot_meta_and_ctxs(
    resp: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    if isinstance(resp, list) and len(resp) == 2:
        meta, ctxs = resp
        if isinstance(meta, dict) and isinstance(ctxs, list):
            return meta, ctxs
    if isinstance(resp, dict):
        meta = resp.get("spotMeta") or resp.get("meta")
        ctxs = resp.get("assetCtxs") or resp.get("assetContexts")
        if isinstance(meta, dict) and isinstance(ctxs, list):
            return meta, ctxs
    return None, None


def coin_list_from_meta(meta: Dict[str, Any]) -> List[str]:
    universe = meta.get("universe")
    if not isinstance(universe, list):
        return []
    coins: List[str] = []
    for entry in universe:
        if isinstance(entry, dict):
            name = entry.get("name")
            if isinstance(name, str):
                coins.append(name)
    return coins


def spot_universe_from_meta(meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    universe = meta.get("universe")
    if not isinstance(universe, list):
        return []
    entries: List[Dict[str, Any]] = []
    for entry in universe:
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def build_spot_symbol_map(meta: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not meta:
        return {}
    tokens = meta.get("tokens")
    token_symbols: Dict[int, str] = {}
    if isinstance(tokens, list):
        for idx, t in enumerate(tokens):
            if isinstance(t, dict):
                name = t.get("name") or t.get("symbol") or t.get("token")
                if isinstance(name, str):
                    token_symbols[idx] = name
    universe = spot_universe_from_meta(meta)
    mapping: Dict[str, str] = {}
    for entry in universe:
        name = entry.get("name")
        if isinstance(name, str):
            mapping[name] = name
        pair_tokens = entry.get("tokens")
        if isinstance(pair_tokens, list) and len(pair_tokens) == 2:
            base = token_symbols.get(pair_tokens[0])
            quote = token_symbols.get(pair_tokens[1])
            if isinstance(base, str) and isinstance(quote, str):
                mapping[f"{base}/{quote}"] = name
    return mapping


def build_candle_req(coin: str, interval: str, start_ms: int, end_ms: int) -> Dict[str, Any]:
    return {
        "type": "candleSnapshot",
        "req": {
            "coin": coin,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
        },
    }


def sum_depth_within_bps(levels: List[Dict[str, Any]], mid: float, bps: float, is_bid: bool) -> float:
    if mid <= 0:
        return 0.0
    limit = mid * (1 - bps / 10000) if is_bid else mid * (1 + bps / 10000)
    total = 0.0
    for level in levels:
        px = to_float(level.get("px"))
        sz = to_float(level.get("sz"))
        if px is None or sz is None:
            continue
        if is_bid and px >= limit:
            total += sz
        if not is_bid and px <= limit:
            total += sz
    return total


def compute_trade_flow(trades: List[Dict[str, Any]], window_ms: int, whale_usd: float) -> Tuple[Optional[float], Optional[float]]:
    if not trades:
        return None, None
    cutoff = now_ms() - window_ms
    delta = 0.0
    whale_sum = 0.0
    for t in trades:
        ts = t.get("time") or t.get("timestamp") or t.get("T")
        try:
            ts_int = int(ts)
        except (TypeError, ValueError):
            continue
        if ts_int < cutoff:
            continue
        px = to_float(t.get("px") or t.get("price"))
        sz = to_float(t.get("sz") or t.get("size"))
        if px is None or sz is None:
            continue
        notional = px * sz
        side = t.get("side") or t.get("dir")
        sign = 0.0
        if isinstance(side, str):
            if side.upper().startswith("B") or "BUY" in side.upper():
                sign = 1.0
            elif side.upper().startswith("A") or "SELL" in side.upper():
                sign = -1.0
        delta += sign * notional
        if notional >= whale_usd:
            whale_sum += notional
    return delta, whale_sum


def main() -> int:
    api_url = os.environ.get("HYPERLIQUID_URL", "https://api.hyperliquid.xyz/info")
    coins_env = os.environ.get("HYPERLIQUID_COINS", "")
    max_coins = int(os.environ.get("HYPERLIQUID_MAX_COINS", "30"))
    interval = os.environ.get("HYPERLIQUID_INTERVAL", "1h")
    range_hours = int(os.environ.get("HYPERLIQUID_RANGE_HOURS", "24"))
    atr_period = int(os.environ.get("HYPERLIQUID_ATR_PERIODS", "14"))
    vol_avg_hours = int(os.environ.get("HYPERLIQUID_VOL_AVG_HOURS", "24"))
    whale_usd = float(os.environ.get("HYPERLIQUID_WHALE_USD", "250000"))
    enable_trades = os.environ.get("HYPERLIQUID_ENABLE_TRADES", "1") == "1"
    enable_spot = os.environ.get("HYPERLIQUID_ENABLE_SPOT", "1") == "1"

    try:
        meta_and_ctxs = post_info(api_url, {"type": "metaAndAssetCtxs"})
        meta, asset_ctxs = parse_meta_and_ctxs(meta_and_ctxs)
    except Exception as exc:
        print(f"metaAndAssetCtxs failed: {exc}", file=sys.stderr)
        meta, asset_ctxs = None, None

    spot_meta = None
    spot_ctxs = None
    if enable_spot:
        try:
            spot_meta_and_ctxs = post_info(api_url, {"type": "spotMetaAndAssetCtxs"})
            spot_meta, spot_ctxs = parse_spot_meta_and_ctxs(spot_meta_and_ctxs)
        except Exception as exc:
            print(f"spotMetaAndAssetCtxs failed: {exc}", file=sys.stderr)
            spot_meta, spot_ctxs = None, None
        if spot_meta is None:
            try:
                spot_meta = post_info(api_url, {"type": "spotMeta"})
            except Exception as exc:
                print(f"spotMeta failed: {exc}", file=sys.stderr)
                spot_meta = None

    perp_coins = coin_list_from_meta(meta) if meta else []
    spot_universe = spot_universe_from_meta(spot_meta) if spot_meta else []
    spot_coin_names = [entry.get("name") for entry in spot_universe if isinstance(entry.get("name"), str)]
    spot_coin_names = [name for name in spot_coin_names if isinstance(name, str)]
    spot_symbol_map = build_spot_symbol_map(spot_meta) if enable_spot else {}

    if coins_env:
        raw = [c.strip() for c in coins_env.split(",") if c.strip()]
        coins = []
        for c in raw:
            mapped = spot_symbol_map.get(c, c)
            coins.append(mapped)
    else:
        coins = perp_coins + (spot_coin_names if enable_spot else [])
    if max_coins > 0:
        coins = coins[:max_coins]

    try:
        mids = post_info(api_url, {"type": "allMids"})
    except Exception as exc:
        print(f"allMids failed: {exc}", file=sys.stderr)
        mids = {}

    perp_index_map = {coin: idx for idx, coin in enumerate(perp_coins)}
    spot_index_map = {name: idx for idx, name in enumerate(spot_coin_names)}

    result: Dict[str, Any] = {
        "timestamp": now_ms(),
        "products": {},
    }

    for coin in coins:
        is_spot = coin in spot_index_map
        product: Dict[str, Any] = {
            "product": {"coin": coin, "market_type": "spot" if is_spot else "perp"},
            "market": {},
            "microstructure": {},
            "flow": {},
            "derivatives": {},
            "levels": {},
            "signals": {},
            "scores": {},
            "raw": {},
        }

        mid = None
        if isinstance(mids, dict):
            mid = to_float(mids.get(coin))

        asset_ctx = None
        if is_spot:
            if spot_ctxs and coin in spot_index_map:
                asset_ctx = spot_ctxs[spot_index_map[coin]]
            if spot_universe and coin in spot_index_map:
                entry = spot_universe[spot_index_map[coin]]
                product["product"]["name"] = entry.get("name")
                product["product"]["tokens"] = entry.get("tokens")
        else:
            if asset_ctxs and coin in perp_index_map:
                asset_ctx = asset_ctxs[perp_index_map[coin]]

        if isinstance(asset_ctx, dict):
            product["raw"]["assetCtx"] = asset_ctx
            product["market"]["mark"] = to_float(
                get_first(asset_ctx, ["markPx", "mark", "markPrice"])
            )
            product["market"]["index"] = to_float(
                get_first(asset_ctx, ["indexPx", "index", "indexPrice", "oraclePx"])
            )
            product["derivatives"]["funding_rate"] = to_float(
                get_first(asset_ctx, ["funding", "fundingRate", "fundingRate8h"])
            )
            product["derivatives"]["open_interest"] = to_float(
                get_first(asset_ctx, ["openInterest", "openInterestUsd", "oi"])
            )
            product["derivatives"]["oi_change_1h"] = to_float(
                get_first(asset_ctx, ["openInterestChange", "oiChange1h"])
            )

        try:
            book = post_info(api_url, {"type": "l2Book", "coin": coin})
        except Exception as exc:
            print(f"l2Book failed for {coin}: {exc}", file=sys.stderr)
            book = None

        if isinstance(book, dict):
            product["raw"]["l2Book"] = book
            levels = book.get("levels")
            if isinstance(levels, list) and len(levels) == 2:
                bids = levels[0] if isinstance(levels[0], list) else []
                asks = levels[1] if isinstance(levels[1], list) else []
                best_bid = to_float(bids[0].get("px")) if bids else None
                best_ask = to_float(asks[0].get("px")) if asks else None
                if best_bid and best_ask and best_bid > 0:
                    mid = mid or (best_bid + best_ask) / 2
                    spread_bps = (best_ask - best_bid) / mid * 10000 if mid else None
                    product["microstructure"]["spread_bps"] = spread_bps
                    if mid:
                        bid_depth = sum_depth_within_bps(bids, mid, 10, True)
                        ask_depth = sum_depth_within_bps(asks, mid, 10, False)
                        product["microstructure"]["depth_0_10bps_bid"] = bid_depth
                        product["microstructure"]["depth_0_10bps_ask"] = ask_depth
                        denom = bid_depth + ask_depth
                        if denom > 0:
                            product["microstructure"]["book_imbalance_10"] = (
                                (bid_depth - ask_depth) / denom
                            )

        product["market"]["mid"] = mid

        end_time = now_ms()
        start_time = end_time - range_hours * 60 * 60 * 1000
        candles: List[Dict[str, Any]] = []
        try:
            candles = post_info(api_url, build_candle_req(coin, interval, start_time, end_time))
            if not isinstance(candles, list):
                candles = []
        except Exception as exc:
            print(f"candleSnapshot failed for {coin}: {exc}", file=sys.stderr)

        if candles:
            product["raw"]["candles"] = candles
            highs = [to_float(c.get("h")) for c in candles]
            lows = [to_float(c.get("l")) for c in candles]
            highs = [h for h in highs if h is not None]
            lows = [l for l in lows if l is not None]
            if highs and lows:
                product["market"]["range_24h"] = max(highs) - min(lows)

            last = candles[-1]
            last_vol = to_float(last.get("v"))
            last_close = to_float(last.get("c"))
            if last_vol is not None and last_close is not None:
                product["market"]["volume_quote_1h"] = last_vol * last_close

            if len(candles) >= vol_avg_hours:
                vols = []
                for c in candles[-vol_avg_hours:]:
                    v = to_float(c.get("v"))
                    cpx = to_float(c.get("c"))
                    if v is not None and cpx is not None:
                        vols.append(v * cpx)
                if vols:
                    avg_vol = sum(vols) / len(vols)
                    if avg_vol > 0 and last_vol is not None and last_close is not None:
                        product["market"]["volume_vs_avg"] = (last_vol * last_close) / avg_vol

            tps = []
            vws = []
            for c in candles:
                tp = typical_price(c)
                v = to_float(c.get("v"))
                if tp is not None and v is not None:
                    tps.append(tp * v)
                    vws.append(v)
            if vws and sum(vws) > 0:
                product["levels"]["vwap"] = sum(tps) / sum(vws)

            closes = [to_float(c.get("c")) for c in candles if to_float(c.get("c")) is not None]
            if closes:
                product["levels"]["ema_50"] = ema(closes, 50)
                product["levels"]["ema_200"] = ema(closes, 200)

            product["market"]["atr_14"] = atr(candles, atr_period)
            product["market"]["vol_expansion"] = None
            atr_short = atr(candles, atr_period)
            atr_long = atr(candles, max(atr_period * 3, atr_period + 1))
            if atr_short and atr_long and atr_long > 0:
                product["market"]["vol_expansion"] = atr_short / atr_long

        try:
            daily_candles = post_info(
                api_url,
                build_candle_req(coin, "1d", end_time - 3 * 24 * 60 * 60 * 1000, end_time),
            )
            if isinstance(daily_candles, list) and len(daily_candles) >= 2:
                prev = daily_candles[-2]
                product["levels"]["prev_day_high"] = to_float(prev.get("h"))
                product["levels"]["prev_day_low"] = to_float(prev.get("l"))
        except Exception as exc:
            print(f"daily candleSnapshot failed for {coin}: {exc}", file=sys.stderr)

        if enable_trades:
            try:
                trades = post_info(api_url, {"type": "recentTrades", "coin": coin})
                if not isinstance(trades, list):
                    trades = []
            except Exception as exc:
                print(f"recentTrades failed for {coin}: {exc}", file=sys.stderr)
                trades = []
            if trades:
                product["raw"]["recentTrades"] = trades
                delta_5m, whale_5m = compute_trade_flow(trades, 5 * 60 * 1000, whale_usd)
                delta_15m, whale_15m = compute_trade_flow(trades, 15 * 60 * 1000, whale_usd)
                product["flow"]["delta_5m"] = delta_5m
                product["flow"]["delta_15m"] = delta_15m
                product["flow"]["whale_trade_notional_sum"] = whale_15m

        result["products"][coin] = product

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("Saved response to result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
