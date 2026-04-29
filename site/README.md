# MAIF Testing Framework — website

Public showcase for the MAIF backtester. Default site URL is `maif.sachittumuluri.github.dev`.

## Local dev

```bash
cd site
npm install
npm run dev     # http://localhost:4321
```

The named local terminal route is `http://127.0.0.1:4321/sachittumuluri/terminal`.

## Build

```bash
npm run build   # outputs to dist/
npm run preview # preview the built site locally
```

## Deploy

The terminal is server-rendered and starts Python subprocesses, so it needs a long-running Node host with Python installed. Do not deploy the terminal to a static-only Cloudflare Pages build.

Recommended demo deploy:

```bash
docker build -t maif-terminal ..
docker run --rm -p 4321:4321 \
  -e MAIF_TERMINAL_KEY="choose-a-demo-code" \
  -e PUBLIC_SITE_URL="https://maif.sachittumuluri.github.dev" \
  -v maif-runs:/data \
  maif-terminal
```

Then point a reverse proxy or platform domain at port `4321`.

Runtime environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAIF_TERMINAL_KEY` | unset | Optional access code required to start/list runs. Set this before sharing a live terminal. |
| `MAIF_TERMINAL_ENABLED` | `true` | Set to `false` to disable execution while keeping the site online. |
| `MAIF_RUNS_DIR` | repo `.maif-runs` | Persistent run records, logs, JSON, and generated scorecard PNGs. |
| `MAIF_PYTHON` | `python3` | Python interpreter used by the Node API. |
| `MAIF_RUN_TIMEOUT_MS` | `300000` | Per-run timeout. |
| `PUBLIC_SITE_URL` | `https://maif.sachittumuluri.github.dev` | Canonical URL used by Astro metadata. |

For a non-Docker host:

```bash
pip install -r ../requirements.txt
npm ci
npm run build
MAIF_TERMINAL_KEY="choose-a-demo-code" PUBLIC_SITE_URL="https://maif.sachittumuluri.github.dev" node dist/server/entry.mjs
```

The individual `/sachittumuluri/terminal/runs/:id` pages and scorecard artifacts are public links. The access code only gates creating runs and viewing the recent-run list.

## Structure

```
site/
  public/
    brand/         MAIF logo
    scorecards/    Scorecard PNGs for the 5 built-in strategies (copies from repo root)
    gan/           cGAN regime output PNGs
  src/
    components/    Astro + React islands
    data/          Strategy metadata, representative chart data
    layouts/       Base layout (header + footer)
    pages/         pages and API routes
    styles/        global.css (tokens, typography, prose)
```

Terminal run artifacts live outside `site/` in `.maif-runs/` by default and are ignored by git.

## Brand tokens

See `tailwind.config.mjs` — colors and font families live there. To adjust the palette, edit those tokens; nothing else should need to change.

| Token | Hex | Use |
| --- | --- | --- |
| `primary` | `#881C1C` | Minuteman Maroon — links, pills, eyebrow labels |
| `primary-dark` | `#5F1111` | Hover/pressed |
| `ink` | `#0F0F0F` | Body text |
| `paper` | `#FAF7F2` | Background (warm off-white) |
| `muted` | `#8B8680` | Secondary text, axis labels |
| `hair` | `#E8E4DE` | Hairline rules, borders |
| `positive` | `#2E7D32` | Positive returns / A grades |
| `negative` | `#C62828` | Negative returns / F grades |
| `aux` | `#7B6D5C` | Secondary chart series |

Fonts: `Cormorant Garamond` (display), `Inter` (body), `JetBrains Mono` (code / tickers).

## Content pipeline (future work)

The interactive equity-race chart on the landing page uses representative data in `src/data/equity_race.ts`. To swap in real per-day equity series, add `export_scorecard_json()` to `backtester/scorecard.py`, regenerate scorecards for the five built-ins, and replace the hardcoded `values` arrays.

Scorecard detail pages (`/scorecards/[id]`) currently render the PNG pages only. Once JSON data is exported, add interactive chart components that read from `/public/scorecards/{id}.json` and replace the appropriate PNG sections.

## TODOs to finish

Search for `TODO` in the codebase. The ones that matter most:

- Pull exact return / Sharpe / grade figures for Turtle, Bracket Breakout, and BTC SMA from the scorecard PNGs into `src/data/strategies.ts` — currently marked `null`.
