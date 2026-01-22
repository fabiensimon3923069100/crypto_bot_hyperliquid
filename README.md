# Hyperliquid Analyzer

Module offline d'analyse et scoring des snapshots Hyperliquid. Aucun appel reseau.

## Windows: installation et execution

### Installer Python
1) Telecharge Python depuis python.org (version 3.10+ conseillee).
2) Coche "Add Python to PATH" pendant l'installation.
3) Ouvre PowerShell et verifie:

```bash
python --version
```

### Generer le snapshot (script.py)
Dans le dossier du projet:

```bash
python script.py
```

Cela produit `result.json` (snapshot brut).

### Lancer l'analyse

```bash
python analyze.py --input result.json --outdir out/
```


Sorties dans `out/`:
- `enriched_snapshot.json` : snapshot enrichi (indicateurs + scores + signaux)
- `shortlist.json` : max 10 candidats long/short avec entry/SL/TP/leverage
- `debug_explanations.json` : details des scores et raisons d'exclusion

## Structure d'entree attendue
- JSON avec `products.{coin}` contenant `product/market/microstructure/flow/derivatives/levels/raw`.
- Les bougies 1h sont lues via `raw.candles`.
- L2 book via `raw.l2Book`.
- Trades via `raw.recentTrades`.

## CONFIG
Tous les seuils sont dans `CONFIG` en haut de `analyze.py`.
Exemples importants :
- `max_spread_bps`, `min_depth_25bps_total`, `min_volume_quote_1h`
- `min_stop_atr_mult`, `min_stop_bps`, `tp1_R`, `tp2_R`
- `whale_usd_default`, `whale_usd_by_coin`

## Notes
- Si une donnee est absente, elle reste `null` et les scores s'adaptent.
- La shortlist est une liste de candidats, pas un conseil financier.
- Le champ `direction` indique `long` ou `short`.

## Indicateurs utilises pour les scores

### Liquidity Score (0-100)
Base sur la microstructure :
- `spread_bps` (plus bas = mieux)
- `depth_0_25bps_bid/ask` (somme bid+ask)
- `impact_mid_bps` si disponible (plus bas = mieux)

### Setup Score (0-100)
Mode par defaut : trend + breakout.
- Trend : `trend_state`, `ret_4h`, `ema_slope_50`
- Breakout : proximite `donchian_20_high` (long) ou `donchian_20_low` (short),
  `volume_vs_avg`, `delta_ratio_5m`

### Risk Score (0-100)
Plus le score est haut, plus le risque est eleve :
- `realized_vol_24h`
- `atr_pct_14`
- `funding_rate` (abs)
- `basis_mark_index_bps` (abs)
- `spread_bps`

### Final Score
`final_score = 0.45*setup + 0.35*liquidity + 0.20*(100 - risk)`

### Levier recommande
- Levier 20 si `liquidity_score >= 75` ET `risk_score <= 40`
- Levier 10 si `liquidity_score >= 60` ET `risk_score <= 55`
Sinon exclu.

## Tests

```bash
python -m unittest discover -s tests
```
