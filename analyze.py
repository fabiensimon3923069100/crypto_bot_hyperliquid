import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


CONFIG: Dict[str, Any] = {
    # Price selection: "mid" or "mark".
    "entry_price_source": "mid",
    # Funding period in hours (for annualization). Typical: 1 or 8.
    "funding_period_hours": 1,
    # Hard filters (liquidity/risk). Units are bps / notional / ratios.
    # max_spread_bps: 1-15 typical.
    "max_spread_bps": 8.0,
    # min_depth_25bps_total: sum bid+ask size within 25 bps. Typical: 10-500.
    "min_depth_25bps_total": 20.0,
    # max_impact_bps: from impactPxs (if available). Typical: 3-30.
    "max_impact_bps": 15.0,
    # max_realized_vol_24h: std of 1h returns over 24h. Typical: 0.05-0.20.
    "max_realized_vol_24h": 0.12,
    # min_volume_quote_1h: 1h notional volume. Typical: 100k-50m.
    "min_volume_quote_1h": 200000.0,
    # Require flags: if True and field missing -> exclude.
    "require_spread": True,
    "require_depth": True,
    "require_volume": True,
    "require_impact": False,
    # EMA periods on 1h closes.
    "ema_periods": [20, 50, 200],
    # Donchian channel window (hours). Typical: 10-40.
    "donchian_period": 20,
    # Compression detection (range_6h / avg(range_6h, lookback)).
    "compression_lookback": 20,
    "compression_range_hours": 6,
    # compression_threshold: <0.5-0.8 typical.
    "compression_threshold": 0.6,
    # Flow windows (ms) and fallback counts if timestamps missing.
    "flow_window_ms_1m": 60000,
    "flow_window_ms_5m": 300000,
    "flow_fallback_trades_1m": 30,
    "flow_fallback_trades_5m": 120,
    # Whale thresholds (USD notional).
    "whale_usd_default": 250000.0,
    "whale_usd_by_coin": {},
    # Strategy style toggles.
    "style_trend_breakout": True,
    # Enable short candidate selection.
    "enable_short": True,
    # Weights for trend vs breakout in setup score.
    "trend_weight": 0.6,
    "breakout_weight": 0.4,
    # Donchian proximity threshold in bps. Typical: 5-30.
    "donchian_proximity_bps": 15.0,
    # Volume boost threshold (ratio vs avg). Typical: 1.2-3.0.
    "volume_boost_threshold": 1.5,
    # Risk targets (lower is stricter).
    "risk_vol_target": 0.06,
    "risk_atr_pct_target": 0.01,
    # Funding/basis extremes.
    "risk_funding_abs_max": 0.002,
    "risk_basis_bps_max": 50.0,
    # Liquidity scoring anchors (good/bad bounds).
    "score_spread_good": 1.0,
    "score_spread_bad": 8.0,
    "score_depth_good": 200.0,
    "score_depth_bad": 20.0,
    "score_impact_good": 3.0,
    "score_impact_bad": 15.0,
    # Stop/TP parameters.
    "min_stop_atr_mult": 1.2,
    "min_stop_bps": 20.0,
    # Ensure stop not too tight vs spread.
    "min_spread_stop_mult": 2.0,
    "tp1_R": 1.2,
    "tp2_R": 2.2,
    # Optional clamp to previous day levels.
    "tp_clamp_to_prev_high": False,
    "tp_clamp_to_prev_low": False,
    # Leverage gating by liquidity/risk.
    "leverage_20_min_liquidity": 75.0,
    "leverage_20_max_risk": 40.0,
    "leverage_10_min_liquidity": 60.0,
    "leverage_10_max_risk": 55.0,
    # Final score weights (setup/liquidity/risk).
    "final_score_weights": {"setup": 0.45, "liquidity": 0.35, "risk": 0.20},
    # Max shortlist size.
    "max_shortlist": 10,
}


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_div(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den in (None, 0):
        return None
    return num / den


def ema_series(values: List[float], period: int) -> List[Optional[float]]:
    if period <= 0 or len(values) < period:
        return [None] * len(values)
    k = 2 / (period + 1)
    ema_vals: List[Optional[float]] = [None] * len(values)
    seed = sum(values[:period]) / period
    ema_vals[period - 1] = seed
    prev = seed
    for i in range(period, len(values)):
        prev = values[i] * k + prev * (1 - k)
        ema_vals[i] = prev
    return ema_vals


def stddev(values: List[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var)


def candle_times(candle: Dict[str, Any]) -> Optional[int]:
    for key in ("t", "T", "time", "timestamp"):
        if key in candle:
            try:
                return int(candle[key])
            except (TypeError, ValueError):
                return None
    return None


def candle_value(candle: Dict[str, Any], key: str) -> Optional[float]:
    return to_float(candle.get(key))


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


def best_bid_ask(levels: Any) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(levels, list) or len(levels) != 2:
        return None, None
    bids = levels[0] if isinstance(levels[0], list) else []
    asks = levels[1] if isinstance(levels[1], list) else []
    best_bid = to_float(bids[0].get("px")) if bids else None
    best_ask = to_float(asks[0].get("px")) if asks else None
    return best_bid, best_ask


def compute_returns(closes: List[float], periods: int) -> Optional[float]:
    if len(closes) < periods + 1:
        return None
    last = closes[-1]
    prev = closes[-1 - periods]
    if prev == 0:
        return None
    return (last / prev) - 1


def donchian(highs: List[float], lows: List[float], period: int) -> Tuple[Optional[float], Optional[float]]:
    if len(highs) < period or len(lows) < period:
        return None, None
    return max(highs[-period:]), min(lows[-period:])


def compute_trades_window(
    trades: List[Dict[str, Any]],
    window_ms: int,
    fallback_count: int,
) -> Tuple[List[Dict[str, Any]], Optional[int]]:
    times = [candle_times(t) for t in trades]
    times = [t for t in times if t is not None]
    if times:
        max_ts = max(times)
        cutoff = max_ts - window_ms
        window = [t for t in trades if (candle_times(t) or 0) >= cutoff]
        return window, max_ts
    if fallback_count <= 0:
        return trades, None
    return trades[-fallback_count:], None


def trade_side(trade: Dict[str, Any]) -> Optional[str]:
    side = trade.get("side") or trade.get("dir")
    if not isinstance(side, str):
        return None
    s = side.upper()
    if s.startswith("B") or "BUY" in s:
        return "B"
    if s.startswith("A") or "SELL" in s:
        return "A"
    return None


def trade_notional(trade: Dict[str, Any]) -> Optional[float]:
    px = to_float(trade.get("px") or trade.get("price"))
    sz = to_float(trade.get("sz") or trade.get("size"))
    if px is None or sz is None:
        return None
    return px * sz


def basis_bps(mark: Optional[float], index: Optional[float]) -> Optional[float]:
    if mark is None or index in (None, 0):
        return None
    return (mark - index) / index * 10000


def funding_annualized(funding_rate: Optional[float], period_hours: int) -> Optional[float]:
    if funding_rate is None or period_hours <= 0:
        return None
    return funding_rate * (24 * 365 / period_hours)


def liquidity_score(spread_bps: Optional[float], depth_total: Optional[float], impact_bps: Optional[float]) -> Optional[float]:
    if spread_bps is None or depth_total is None:
        return None
    spread_score = 100 * (1 - (spread_bps - CONFIG["score_spread_good"]) /
                          (CONFIG["score_spread_bad"] - CONFIG["score_spread_good"]))
    spread_score = clamp(spread_score, 0, 100)
    depth_score = 100 * (depth_total - CONFIG["score_depth_bad"]) / (
        CONFIG["score_depth_good"] - CONFIG["score_depth_bad"]
    )
    depth_score = clamp(depth_score, 0, 100)
    parts = [("spread", spread_score), ("depth", depth_score)]
    if impact_bps is not None:
        impact_score = 100 * (1 - (impact_bps - CONFIG["score_impact_good"]) /
                              (CONFIG["score_impact_bad"] - CONFIG["score_impact_good"]))
        impact_score = clamp(impact_score, 0, 100)
        parts.append(("impact", impact_score))
    return sum(p[1] for p in parts) / len(parts)


def risk_score(
    realized_vol_24h: Optional[float],
    atr_pct_14: Optional[float],
    funding_rate: Optional[float],
    basis_bps_val: Optional[float],
    spread_bps: Optional[float],
) -> float:
    scores: List[float] = []
    if realized_vol_24h is not None:
        scores.append(
            clamp(100 * realized_vol_24h / CONFIG["risk_vol_target"], 0, 100)
        )
    if atr_pct_14 is not None:
        scores.append(
            clamp(100 * atr_pct_14 / CONFIG["risk_atr_pct_target"], 0, 100)
        )
    if funding_rate is not None:
        scores.append(
            clamp(100 * abs(funding_rate) / CONFIG["risk_funding_abs_max"], 0, 100)
        )
    if basis_bps_val is not None:
        scores.append(
            clamp(100 * abs(basis_bps_val) / CONFIG["risk_basis_bps_max"], 0, 100)
        )
    if spread_bps is not None:
        scores.append(clamp(100 * spread_bps / CONFIG["max_spread_bps"], 0, 100))
    if len(scores) < 2:
        return 70.0
    return sum(scores) / len(scores)


def setup_score_long(
    trend_state: Optional[str],
    ret_4h: Optional[float],
    ema_slope_50: Optional[float],
    mid: Optional[float],
    donchian_high: Optional[float],
    volume_vs_avg: Optional[float],
    delta_ratio_5m: Optional[float],
) -> float:
    trend_points = 0.0
    if trend_state == "bull":
        trend_points += 60.0
    if ret_4h is not None and ret_4h > 0:
        trend_points += 20.0
    if ema_slope_50 is not None and ema_slope_50 > 0:
        trend_points += 20.0
    breakout_points = 0.0
    if mid is not None and donchian_high is not None:
        proximity = (donchian_high - mid) / mid * 10000 if mid else None
        if proximity is not None and proximity <= CONFIG["donchian_proximity_bps"]:
            breakout_points += 40.0
        if mid >= donchian_high:
            breakout_points += 20.0
    if volume_vs_avg is not None and volume_vs_avg >= CONFIG["volume_boost_threshold"]:
        breakout_points += 30.0
    if delta_ratio_5m is not None and delta_ratio_5m > 0:
        breakout_points += 30.0
    if not CONFIG["style_trend_breakout"]:
        return 50.0
    return CONFIG["trend_weight"] * clamp(trend_points, 0, 100) + CONFIG["breakout_weight"] * clamp(
        breakout_points, 0, 100
    )


def setup_score_short(
    trend_state: Optional[str],
    ret_4h: Optional[float],
    ema_slope_50: Optional[float],
    mid: Optional[float],
    donchian_low: Optional[float],
    volume_vs_avg: Optional[float],
    delta_ratio_5m: Optional[float],
) -> float:
    trend_points = 0.0
    if trend_state == "bear":
        trend_points += 60.0
    if ret_4h is not None and ret_4h < 0:
        trend_points += 20.0
    if ema_slope_50 is not None and ema_slope_50 < 0:
        trend_points += 20.0
    breakout_points = 0.0
    if mid is not None and donchian_low is not None:
        proximity = (mid - donchian_low) / mid * 10000 if mid else None
        if proximity is not None and proximity <= CONFIG["donchian_proximity_bps"]:
            breakout_points += 40.0
        if mid <= donchian_low:
            breakout_points += 20.0
    if volume_vs_avg is not None and volume_vs_avg >= CONFIG["volume_boost_threshold"]:
        breakout_points += 30.0
    if delta_ratio_5m is not None and delta_ratio_5m < 0:
        breakout_points += 30.0
    if not CONFIG["style_trend_breakout"]:
        return 50.0
    return CONFIG["trend_weight"] * clamp(trend_points, 0, 100) + CONFIG["breakout_weight"] * clamp(
        breakout_points, 0, 100
    )


@dataclass
class AnalysisResult:
    enriched: Dict[str, Any]
    shortlist: Dict[str, Any]
    debug: Dict[str, Any]


class Analyzer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def analyze(self, data: Dict[str, Any]) -> AnalysisResult:
        products = data.get("products")
        if products is None and isinstance(data, dict):
            products = data
        if not isinstance(products, dict):
            raise ValueError("Invalid input JSON structure: missing products map")

        enriched_products: Dict[str, Any] = {}
        debug: Dict[str, Any] = {}
        shortlist: List[Dict[str, Any]] = []

        timestamp = data.get("timestamp")
        for coin, payload in products.items():
            enriched, info = self._analyze_one(coin, payload, timestamp)
            enriched_products[coin] = enriched
            debug[coin] = info["debug"]
            if info["shortlist_item"] is not None:
                shortlist.append(info["shortlist_item"])

        shortlist.sort(key=lambda x: x["final_score"], reverse=True)
        shortlist = shortlist[: self.config["max_shortlist"]]

        enriched_snapshot: Dict[str, Any] = dict(data)
        enriched_snapshot["products"] = enriched_products
        enriched_snapshot["analysis_timestamp"] = timestamp

        shortlist_output = {
            "timestamp": timestamp,
            "disclaimer": "This shortlist is a candidate list only and not financial advice.",
            "items": shortlist,
        }

        return AnalysisResult(enriched_snapshot, shortlist_output, debug)

    def _analyze_one(
        self, coin: str, payload: Dict[str, Any], timestamp: Optional[int]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        market = dict(payload.get("market") or {})
        micro = dict(payload.get("microstructure") or {})
        flow = dict(payload.get("flow") or {})
        deriv = dict(payload.get("derivatives") or {})
        levels = dict(payload.get("levels") or {})
        signals = dict(payload.get("signals") or {})
        scores = dict(payload.get("scores") or {})
        raw = dict(payload.get("raw") or {})

        candles = raw.get("candles") or []
        if isinstance(candles, list):
            candles = sorted(
                [c for c in candles if isinstance(c, dict)],
                key=lambda c: candle_times(c) or 0,
            )
        else:
            candles = []

        closes = [candle_value(c, "c") for c in candles]
        closes = [c for c in closes if c is not None]
        highs = [candle_value(c, "h") for c in candles if candle_value(c, "h") is not None]
        lows = [candle_value(c, "l") for c in candles if candle_value(c, "l") is not None]

        if closes:
            market["ret_1h"] = compute_returns(closes, 1)
            market["ret_4h"] = compute_returns(closes, 4)
            market["ret_24h"] = compute_returns(closes, 24)

            returns_1h = [
                (closes[i] / closes[i - 1]) - 1
                for i in range(1, len(closes))
                if closes[i - 1] != 0
            ]
            if len(returns_1h) >= 24:
                market["realized_vol_24h"] = stddev(returns_1h[-24:])
            else:
                market["realized_vol_24h"] = None

            for period in self.config["ema_periods"]:
                ema_vals = ema_series(closes, period)
                if period == 20 and market.get("ema_20") is None:
                    market["ema_20"] = ema_vals[-1]
                if period == 50:
                    if levels.get("ema_50") is None:
                        levels["ema_50"] = ema_vals[-1]
                    if market.get("ema_50") is None:
                        market["ema_50"] = ema_vals[-1]
                    if len(ema_vals) >= 2 and ema_vals[-1] is not None and ema_vals[-2] is not None:
                        market["ema_slope_50"] = (ema_vals[-1] - ema_vals[-2]) / ema_vals[-2]
                if period == 200:
                    if levels.get("ema_200") is None:
                        levels["ema_200"] = ema_vals[-1]
                    if market.get("ema_200") is None:
                        market["ema_200"] = ema_vals[-1]

            donchian_high, donchian_low = donchian(highs, lows, self.config["donchian_period"])
            market["donchian_20_high"] = donchian_high
            market["donchian_20_low"] = donchian_low

            if len(candles) >= self.config["compression_range_hours"]:
                last_range = (
                    max(highs[-self.config["compression_range_hours"] :])
                    - min(lows[-self.config["compression_range_hours"] :])
                )
                ranges = []
                if len(candles) >= self.config["compression_range_hours"] + self.config["compression_lookback"]:
                    for i in range(self.config["compression_lookback"]):
                        start = -self.config["compression_range_hours"] - i
                        end = -i if i != 0 else None
                        window_high = max(highs[start:end])
                        window_low = min(lows[start:end])
                        ranges.append(window_high - window_low)
                if ranges:
                    avg_range = sum(ranges) / len(ranges)
                    if avg_range > 0:
                        market["compression_flag"] = (last_range / avg_range) < self.config[
                            "compression_threshold"
                        ]
                    else:
                        market["compression_flag"] = None
                else:
                    market["compression_flag"] = None
            else:
                market["compression_flag"] = None
        else:
            market["ret_1h"] = None
            market["ret_4h"] = None
            market["ret_24h"] = None
            market["realized_vol_24h"] = None
            market["ema_slope_50"] = None
            market["donchian_20_high"] = None
            market["donchian_20_low"] = None
            market["compression_flag"] = None

        last_close = closes[-1] if closes else None
        market["atr_pct_14"] = safe_div(market.get("atr_14"), last_close)
        market["range_24h_pct"] = safe_div(market.get("range_24h"), market.get("mid"))

        if market.get("ema_50") and market.get("ema_200") and last_close is not None:
            if last_close > market["ema_200"] and market["ema_50"] > market["ema_200"]:
                signals["trend_state"] = "bull"
            elif last_close < market["ema_200"] and market["ema_50"] < market["ema_200"]:
                signals["trend_state"] = "bear"
            else:
                signals["trend_state"] = "range"
        else:
            signals["trend_state"] = None

        levels_data = raw.get("l2Book") or {}
        best_bid, best_ask = best_bid_ask(levels_data.get("levels"))
        micro["best_bid"] = best_bid
        micro["best_ask"] = best_ask
        if best_bid is not None and best_ask is not None:
            micro["spread_abs"] = best_ask - best_bid

        mid = market.get("mid") or safe_div(best_bid + best_ask if best_bid and best_ask else None, 2)
        if mid is not None:
            for bps in (25, 50):
                bid_depth = sum_depth_within_bps(
                    levels_data.get("levels", [[], []])[0] if isinstance(levels_data.get("levels"), list) else [],
                    mid,
                    bps,
                    True,
                )
                ask_depth = sum_depth_within_bps(
                    levels_data.get("levels", [[], []])[1] if isinstance(levels_data.get("levels"), list) else [],
                    mid,
                    bps,
                    False,
                )
                micro[f"depth_0_{bps}bps_bid"] = bid_depth
                micro[f"depth_0_{bps}bps_ask"] = ask_depth

            for bps in (1, 5, 20):
                bid_depth = sum_depth_within_bps(
                    levels_data.get("levels", [[], []])[0] if isinstance(levels_data.get("levels"), list) else [],
                    mid,
                    bps,
                    True,
                )
                ask_depth = sum_depth_within_bps(
                    levels_data.get("levels", [[], []])[1] if isinstance(levels_data.get("levels"), list) else [],
                    mid,
                    bps,
                    False,
                )
                denom = bid_depth + ask_depth
                micro[f"book_imbalance_{bps}"] = (bid_depth - ask_depth) / denom if denom > 0 else None

        impact_mid_bps = None
        asset_ctx = raw.get("assetCtx") or {}
        impact = asset_ctx.get("impactPxs")
        if isinstance(impact, dict):
            bid_px = to_float(impact.get("bidPx") or impact.get("bid"))
            ask_px = to_float(impact.get("askPx") or impact.get("ask"))
            if mid:
                deltas = []
                if bid_px is not None:
                    deltas.append((mid - bid_px) / mid * 10000)
                if ask_px is not None:
                    deltas.append((ask_px - mid) / mid * 10000)
                if deltas:
                    impact_mid_bps = max(deltas)
        micro["impact_mid_bps"] = impact_mid_bps
        micro["book_thinning_flag"] = None

        trades = raw.get("recentTrades") or []
        trades = [t for t in trades if isinstance(t, dict)]
        window_1m, _ = compute_trades_window(
            trades,
            self.config["flow_window_ms_1m"],
            self.config["flow_fallback_trades_1m"],
        )
        window_5m, _ = compute_trades_window(
            trades,
            self.config["flow_window_ms_5m"],
            self.config["flow_fallback_trades_5m"],
        )
        flow["trade_count_1m"] = len(window_1m) if trades else None
        flow["trade_count_5m"] = len(window_5m) if trades else None

        buy_notional = 0.0
        sell_notional = 0.0
        largest_trade = None
        whale_count = 0
        whale_sum = 0.0
        whale_threshold = self.config["whale_usd_by_coin"].get(coin, self.config["whale_usd_default"])

        for t in window_5m:
            notional = trade_notional(t)
            if notional is None:
                continue
            side = trade_side(t)
            if side == "B":
                buy_notional += notional
            elif side == "A":
                sell_notional += notional
            if largest_trade is None or notional > largest_trade:
                largest_trade = notional
            if notional >= whale_threshold:
                whale_count += 1
                whale_sum += notional

        flow["buy_notional"] = buy_notional if trades else None
        flow["sell_notional"] = sell_notional if trades else None
        flow["delta_5m_usd"] = (buy_notional - sell_notional) if trades else None
        volume_quote_5m = (buy_notional + sell_notional) if trades else None
        flow["volume_quote_5m"] = volume_quote_5m
        flow["delta_ratio_5m"] = safe_div(flow.get("delta_5m_usd"), volume_quote_5m)
        flow["largest_trade_usd_window"] = largest_trade if trades else None
        flow["whale_trade_count_window"] = whale_count if trades else None
        flow["whale_trade_notional_sum_window"] = whale_sum if trades else None

        deriv["basis_mark_index_bps"] = basis_bps(market.get("mark"), market.get("index"))
        deriv["premium"] = to_float(asset_ctx.get("premium"))
        deriv["funding_annualized"] = funding_annualized(
            deriv.get("funding_rate"), self.config["funding_period_hours"]
        )

        oi_change = deriv.get("oi_change_1h")
        ret_1h = market.get("ret_1h")
        if oi_change is not None and ret_1h is not None:
            if ret_1h > 0 and oi_change > 0:
                deriv["oi_price_regime"] = "longs_building"
            elif ret_1h < 0 and oi_change > 0:
                deriv["oi_price_regime"] = "shorts_building"
            elif ret_1h > 0 and oi_change < 0:
                deriv["oi_price_regime"] = "shorts_covering"
            elif ret_1h < 0 and oi_change < 0:
                deriv["oi_price_regime"] = "longs_liquidating"
            else:
                deriv["oi_price_regime"] = "flat"
        else:
            deriv["oi_price_regime"] = None

        if levels.get("vwap") is not None and market.get("mid") is not None:
            levels["distance_to_vwap_bps"] = (
                (market["mid"] - levels["vwap"]) / levels["vwap"] * 10000
            )
        else:
            levels["distance_to_vwap_bps"] = None

        if levels.get("prev_day_high") is not None and market.get("mid") is not None:
            levels["distance_to_prev_high_bps"] = (
                (levels["prev_day_high"] - market["mid"]) / market["mid"] * 10000
            )
        else:
            levels["distance_to_prev_high_bps"] = None

        if levels.get("prev_day_low") is not None and market.get("mid") is not None:
            levels["distance_to_prev_low_bps"] = (
                (market["mid"] - levels["prev_day_low"]) / market["mid"] * 10000
            )
        else:
            levels["distance_to_prev_low_bps"] = None

        if market.get("mid") is not None and levels.get("prev_day_high") is not None:
            levels["break_prev_high_flag"] = market["mid"] > levels["prev_day_high"]
        else:
            levels["break_prev_high_flag"] = None
        if market.get("mid") is not None and levels.get("prev_day_low") is not None:
            levels["break_prev_low_flag"] = market["mid"] < levels["prev_day_low"]
        else:
            levels["break_prev_low_flag"] = None

        if levels.get("prev_day_high") is not None and levels.get("prev_day_low") is not None:
            if market.get("mid") is not None:
                levels["inside_prev_day_range"] = (
                    levels["prev_day_low"] <= market["mid"] <= levels["prev_day_high"]
                )
            else:
                levels["inside_prev_day_range"] = None
        else:
            levels["inside_prev_day_range"] = None

        depth_total = None
        if micro.get("depth_0_25bps_bid") is not None and micro.get("depth_0_25bps_ask") is not None:
            depth_total = micro["depth_0_25bps_bid"] + micro["depth_0_25bps_ask"]

        liq_score = liquidity_score(micro.get("spread_bps"), depth_total, micro.get("impact_mid_bps"))
        setup_long = setup_score_long(
            signals.get("trend_state"),
            market.get("ret_4h"),
            market.get("ema_slope_50"),
            market.get("mid"),
            market.get("donchian_20_high"),
            market.get("volume_vs_avg"),
            flow.get("delta_ratio_5m"),
        )
        setup_short = setup_score_short(
            signals.get("trend_state"),
            market.get("ret_4h"),
            market.get("ema_slope_50"),
            market.get("mid"),
            market.get("donchian_20_low"),
            market.get("volume_vs_avg"),
            flow.get("delta_ratio_5m"),
        )
        risk = risk_score(
            market.get("realized_vol_24h"),
            market.get("atr_pct_14"),
            deriv.get("funding_rate"),
            deriv.get("basis_mark_index_bps"),
            micro.get("spread_bps"),
        )

        scores["liquidity_score"] = liq_score
        scores["setup_score_long"] = setup_long
        scores["setup_score_short"] = setup_short
        scores["risk_score"] = risk

        final_score_long = None
        final_score_short = None
        if liq_score is not None:
            weights = self.config["final_score_weights"]
            final_score_long = (
                weights["setup"] * setup_long
                + weights["liquidity"] * liq_score
                + weights["risk"] * (100 - risk)
            )
            final_score_short = (
                weights["setup"] * setup_short
                + weights["liquidity"] * liq_score
                + weights["risk"] * (100 - risk)
            )
        scores["final_score_long"] = final_score_long
        scores["final_score_short"] = final_score_short

        reasons_long = []
        if signals.get("trend_state") == "bull":
            reasons_long.append("trend_bull")
        if market.get("ret_4h") is not None and market["ret_4h"] > 0:
            reasons_long.append("ret_4h_positive")
        if market.get("ema_slope_50") is not None and market["ema_slope_50"] > 0:
            reasons_long.append("ema_slope_positive")
        if market.get("donchian_20_high") is not None and market.get("mid") is not None:
            proximity = (market["donchian_20_high"] - market["mid"]) / market["mid"] * 10000
            if proximity <= self.config["donchian_proximity_bps"]:
                reasons_long.append("near_donchian_high")
        if flow.get("delta_ratio_5m") is not None and flow["delta_ratio_5m"] > 0:
            reasons_long.append("positive_flow")
        if liq_score is not None and liq_score >= self.config["leverage_10_min_liquidity"]:
            reasons_long.append("liquidity_ok")

        reasons_short = []
        if signals.get("trend_state") == "bear":
            reasons_short.append("trend_bear")
        if market.get("ret_4h") is not None and market["ret_4h"] < 0:
            reasons_short.append("ret_4h_negative")
        if market.get("ema_slope_50") is not None and market["ema_slope_50"] < 0:
            reasons_short.append("ema_slope_negative")
        if market.get("donchian_20_low") is not None and market.get("mid") is not None:
            proximity = (market["mid"] - market["donchian_20_low"]) / market["mid"] * 10000
            if proximity <= self.config["donchian_proximity_bps"]:
                reasons_short.append("near_donchian_low")
        if flow.get("delta_ratio_5m") is not None and flow["delta_ratio_5m"] < 0:
            reasons_short.append("negative_flow")
        if liq_score is not None and liq_score >= self.config["leverage_10_min_liquidity"]:
            reasons_short.append("liquidity_ok")

        filters_pass, excluded_reason = self._apply_filters(
            market, micro, depth_total, flow, deriv
        )

        leverage = None
        if filters_pass and liq_score is not None:
            if liq_score >= self.config["leverage_20_min_liquidity"] and risk <= self.config["leverage_20_max_risk"]:
                leverage = 20
            elif liq_score >= self.config["leverage_10_min_liquidity"] and risk <= self.config["leverage_10_max_risk"]:
                leverage = 10

        scores["pass_filters"] = filters_pass
        scores["leverage"] = leverage

        entry = None
        if self.config["entry_price_source"] == "mark":
            entry = market.get("mark") or market.get("mid")
        else:
            entry = market.get("mid") or market.get("mark")

        sl = tp1 = tp2 = None
        direction = None
        best_reasons: List[str] = []
        best_setup = None
        best_final = None
        if filters_pass and leverage is not None and entry is not None:
            if final_score_long is not None and final_score_short is not None and self.config["enable_short"]:
                if final_score_long >= final_score_short:
                    direction = "long"
                    best_reasons = reasons_long
                    best_setup = setup_long
                    best_final = final_score_long
                else:
                    direction = "short"
                    best_reasons = reasons_short
                    best_setup = setup_short
                    best_final = final_score_short
            elif final_score_long is not None:
                direction = "long"
                best_reasons = reasons_long
                best_setup = setup_long
                best_final = final_score_long
            elif final_score_short is not None and self.config["enable_short"]:
                direction = "short"
                best_reasons = reasons_short
                best_setup = setup_short
                best_final = final_score_short

        if entry is not None and leverage is not None and direction is not None:
            stop_distance = max(
                (self.config["min_stop_atr_mult"] * market.get("atr_14"))
                if market.get("atr_14") is not None
                else 0.0,
                self.config["min_stop_bps"] * entry / 10000,
            )
            spread_abs = micro.get("spread_abs")
            if spread_abs is not None:
                stop_distance = max(stop_distance, spread_abs * self.config["min_spread_stop_mult"])
            if direction == "long":
                sl = entry - stop_distance
                tp1 = entry + self.config["tp1_R"] * stop_distance
                tp2 = entry + self.config["tp2_R"] * stop_distance
                if self.config["tp_clamp_to_prev_high"] and levels.get("prev_day_high") is not None:
                    tp1 = min(tp1, levels["prev_day_high"])
                    tp2 = min(tp2, levels["prev_day_high"])
            else:
                sl = entry + stop_distance
                tp1 = entry - self.config["tp1_R"] * stop_distance
                tp2 = entry - self.config["tp2_R"] * stop_distance
                if self.config["tp_clamp_to_prev_low"] and levels.get("prev_day_low") is not None:
                    tp1 = max(tp1, levels["prev_day_low"])
                    tp2 = max(tp2, levels["prev_day_low"])

        shortlist_item = None
        if (
            filters_pass
            and leverage is not None
            and best_final is not None
            and entry is not None
            and direction is not None
        ):
            shortlist_item = {
                "coin": coin,
                "direction": direction,
                "entry": entry,
                "sl": sl,
                "tp1": tp1,
                "tp2": tp2,
                "leverage": leverage,
                "final_score": best_final,
                "liquidity_score": liq_score,
                "setup_score": best_setup,
                "risk_score": risk,
                "reasons": best_reasons,
                "timestamp": timestamp,
            }

        debug_info = {
            "pass_filters": filters_pass,
            "excluded_reason": excluded_reason,
            "scores": scores,
            "metrics": {
                "spread_bps": micro.get("spread_bps"),
                "depth_0_25bps_total": depth_total,
                "impact_mid_bps": micro.get("impact_mid_bps"),
                "volume_quote_1h": market.get("volume_quote_1h"),
                "realized_vol_24h": market.get("realized_vol_24h"),
            },
            "reasons_long": reasons_long,
            "reasons_short": reasons_short,
            "selected_direction": direction,
        }

        enriched_payload = dict(payload)
        enriched_payload["market"] = market
        enriched_payload["microstructure"] = micro
        enriched_payload["flow"] = flow
        enriched_payload["derivatives"] = deriv
        enriched_payload["levels"] = levels
        enriched_payload["signals"] = signals
        enriched_payload["scores"] = scores

        return enriched_payload, {"debug": debug_info, "shortlist_item": shortlist_item}

    def _apply_filters(
        self,
        market: Dict[str, Any],
        micro: Dict[str, Any],
        depth_total: Optional[float],
        flow: Dict[str, Any],
        deriv: Dict[str, Any],
    ) -> Tuple[bool, List[str]]:
        reasons: List[str] = []

        spread = micro.get("spread_bps")
        if spread is None and self.config["require_spread"]:
            reasons.append("missing_spread")
        elif spread is not None and spread > self.config["max_spread_bps"]:
            reasons.append("spread_too_wide")

        if depth_total is None and self.config["require_depth"]:
            reasons.append("missing_depth")
        elif depth_total is not None and depth_total < self.config["min_depth_25bps_total"]:
            reasons.append("depth_too_low")

        impact = micro.get("impact_mid_bps")
        if impact is None and self.config["require_impact"]:
            reasons.append("missing_impact")
        elif impact is not None and impact > self.config["max_impact_bps"]:
            reasons.append("impact_too_high")

        realized_vol = market.get("realized_vol_24h")
        if realized_vol is not None and realized_vol > self.config["max_realized_vol_24h"]:
            reasons.append("vol_too_high")

        volume_quote_1h = market.get("volume_quote_1h")
        if volume_quote_1h is None and self.config["require_volume"]:
            reasons.append("missing_volume")
        elif volume_quote_1h is not None and volume_quote_1h < self.config["min_volume_quote_1h"]:
            reasons.append("volume_too_low")

        return len(reasons) == 0, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Hyperliquid snapshot JSON")
    parser.add_argument("--input", required=True, help="Path to market snapshot JSON")
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    data = read_json(args.input)
    analyzer = Analyzer(CONFIG)
    result = analyzer.analyze(data)

    os.makedirs(args.outdir, exist_ok=True)
    write_json(os.path.join(args.outdir, "enriched_snapshot.json"), result.enriched)
    write_json(os.path.join(args.outdir, "shortlist.json"), result.shortlist)
    write_json(os.path.join(args.outdir, "debug_explanations.json"), result.debug)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
