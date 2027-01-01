"""
Climate overview from Climate Reanalyzer (University of Maine):

  1. Global 2 m air temperature (ERA5), with a pre-industrial (1850-1900) line
     Pre-industrial = daily 1991-2020 mean minus 0.88 °C (Copernicus/C3S offset)
  2. Sea surface temperature, world 60°S-60°N (NOAA OISST v2.1)
  3. El Niño region 3.4 sea surface temperature (NOAA OISST v2.1)

Usage:
    pip install requests matplotlib numpy
    python daily_air_temp.py                  # downloads data, opens window
                                              # (keys 1/2/3 or ←/→ switch chart)
    python daily_air_temp.py --daily FOLDER   # no window: saves the PNGs

If a download fails, save the JSON file from your browser into the same
folder as this script (with the file name shown in the error); it is then
picked up automatically.
"""

import calendar
import json
import os
import re
import sys
from datetime import date, datetime, timedelta

import matplotlib
if "--daily" in sys.argv:
    matplotlib.use("Agg")      # no window, safe for scheduled runs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

CR = "https://climatereanalyzer.org/clim"
PREINDUSTRIAL_OFFSET = 0.88    # °C, 1850-1900 -> 1991-2020 (C3S), air only
# Sea: no official daily offset exists. IPCC AR6: ocean surface +0.88 °C from
# 1850-1900 to 2011-2020, +0.60 °C of it since 1980 (~0.17 °C/decade). The
# 1991-2020 mean is centred ~10 years earlier -> roughly 0.88 - 0.17 ≈ 0.70.
SST_PI_ESTIMATE = 0.70         # °C, ESTIMATE (uncertainty roughly ±0.15)
HIGHLIGHT = {2023: "#f4a261", 2024: "#e76f51", 2025: "#9b5de5"}

DATASETS = [
    dict(key="air", name="Air", title="Global air temperature",
         sub="ERA5 · 2 m air temperature · world",
         urls=[f"{CR}/t2_daily/json/era5_world_t2_day.json"],
         # Copernicus Climate Pulse: same ERA5 data, published ~2 days sooner
         pulse_csv="https://sites.ecmwf.int/data/climatepulse/data/series/"
                   "era5_daily_series_2t_global.csv",
         ref="pi",                                   # anomalies vs pre-industrial
         ref_label="pre-industrial", ref_short="PI",
         thresholds=[(1.5, "+1.5 °C", "#e85d04"), (2.0, "+2 °C", "#c1121f")],
         streaks=[("above 1.5 °C", 1.5), ("above 2.0 °C", 2.0)],
         levels=(1.5, 2.0)),
    dict(key="sst", name="Sea", title="Sea surface temperature",
         sub="NOAA OISST v2.1 · world 60°S–60°N",
         urls=[f"{CR}/sst_daily/json/oisst2.1_world2_sst_day.json",
               f"{CR}/sst_daily/json_2clim/oisst2.1_world2_sst_day.json"],
         ref="clim", ref_label="1991–2020", ref_short="1991–2020",
         pi_est=SST_PI_ESTIMATE,
         thresholds=[(0.25, "+0.25 °C", "#e85d04"), (0.5, "+0.5 °C", "#c1121f")],
         streaks=[("record for the date", "record"), ("above +0.5 °C", 0.5)],
         levels=(0.25, 0.5)),
    dict(key="nino", name="El Niño", title="El Niño 3.4 sea temperature",
         sub="NOAA OISST v2.1 · Niño 3.4 (5°N–5°S, 170°–120°W)",
         urls=[f"{CR}/sst_daily/json/oisst2.1_nino3.4_sst_day.json",
               f"{CR}/sst_daily/json_2clim/oisst2.1_nino3.4_sst_day.json"],
         ref="clim", ref_label="1991–2020", ref_short="1991–2020",
         thresholds=[(0.5, "El Niño +0.5", "#e85d04"),
                     (1.5, "Strong +1.5", "#c1121f"),
                     (-0.5, "La Niña −0.5", "#1d70b8")],
         streaks=[("El Niño (> +0.5 °C)", 0.5), ("strong (> +1.5 °C)", 1.5)],
         # relative index (RONI-style): needs the tropical-mean SST series
         tropics_urls=[f"{CR}/sst_daily/json_2clim/oisst2.1_world_tropics_sst_day.json",
                       f"{CR}/sst_daily/json_2clim/oisst2.1_tropics_sst_day.json",
                       f"{CR}/sst_daily/json/oisst2.1_tropics_sst_day.json",
                       f"{CR}/sst_daily/json_2clim/oisst2.1_trop_sst_day.json"],
         levels=(0.5, 1.5)),
]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # PNGs are saved here


def now_local():
    """Current time in Amsterdam, also on GitHub's servers (which run on UTC)."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Europe/Amsterdam"))
    except Exception:                 # no time-zone data: use the computer's clock
        return datetime.now().astimezone()
MOBILE_ASPECT = 0.85       # window width/height below this -> phone layout
MOBILE_SIZE = (3.9, 8.45)  # inches, iPhone aspect ratio (saved PNG 1170x2535)
RED, ORANGE, BLUE, GREY, DARK, TEAL = ("#c1121f", "#e76f51", "#1d70b8",
                                       "#6b6b6b", "#111111", "#2a9d8f")
MONTH_STARTS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
YEAR_RE = re.compile(r"^\s*(\d{4})(?!\s*[-–]\s*\d{4})")


def year_of(name):
    """'2025', '2025 (prelim)' -> 2025;  '1991-2020 mean' -> None."""
    m = YEAR_RE.match(str(name))
    return int(m.group(1)) if m else None


def newest_year(raw):
    best = 0
    for e in raw:
        y = year_of(e.get("name", ""))
        if y and any(v is not None for v in e.get("data", [])):
            best = max(best, y)
    return best


def load_data(ds, path=None):
    """Local file (argument or saved next to the script) or download.
    All candidate URLs are tried and the one with the newest data wins."""
    fname = os.path.basename(ds["urls"][0])
    local = path or os.path.join(SCRIPT_DIR, fname)
    errors, found = [], []
    if not path:
        import requests
        for url in ds["urls"]:
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"},
                                 timeout=60)
                r.raise_for_status()
                raw = r.json()
                found.append((newest_year(raw), url, raw))
            except Exception as e:          # try next URL / local file
                errors.append(f"{url}: {e}")
    if found:
        year, url, raw = max(found, key=lambda f: f[0])
        print(f"[{ds['name']}] data up to {year} from {url}")
        return raw
    if os.path.exists(local):
        print(f"[{ds['name']}] using local file {local}")
        with open(local, encoding="utf-8") as f:
            return json.load(f)
    print(f"[{ds['name']}] could not load data, skipped.\n  "
          + "\n  ".join(errors)
          + f"\n  Tip: save the JSON from your browser as {fname} "
          f"in {SCRIPT_DIR}")
    return None


def load_pulse(ds):
    """Copernicus Climate Pulse CSV -> [{'name': '1940', 'data': [...]}, ...,
    {'name': '1991-2020 mean', ...}, {'name': 'Preliminary', ...}]"""
    import csv
    import io
    url = ds["pulse_csv"]
    fname = os.path.basename(url)
    text = None
    try:
        import requests
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        text = r.text
    except Exception as e:
        local = os.path.join(SCRIPT_DIR, fname)
        if os.path.exists(local):
            print(f"[{ds['name']}] Climate Pulse download failed, using {local}")
            with open(local, encoding="utf-8") as f:
                text = f.read()
        else:
            print(f"[{ds['name']}] Climate Pulse not available ({e})")
            return None
    rows = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(rows)))
    cols = {c.lower().strip(): c for c in reader.fieldnames or []}
    c_date = next((cols[k] for k in cols if "date" in k), None)
    c_val = cols.get("2t") or next((cols[k] for k in cols
                                    if k.startswith("2t") and "clim" not in k
                                    and "ano" not in k), None)
    c_clim = next((cols[k] for k in cols if "clim" in k), None)
    c_stat = next((cols[k] for k in cols if "status" in k), None)
    if not (c_date and c_val):
        print(f"[{ds['name']}] Climate Pulse CSV has unexpected columns: "
              f"{reader.fieldnames}")
        return None

    years, prelim, clim, clim_year = {}, {}, [None] * 366, {}
    for row in reader:
        try:
            d = datetime.strptime(row[c_date].strip()[:10], "%Y-%m-%d").date()
            v = float(row[c_val])
        except (ValueError, TypeError):
            continue
        i = (d - date(d.year, 1, 1)).days
        final = not c_stat or row[c_stat].strip().lower() in ("final", "")
        target = years if final else prelim
        target.setdefault(d.year, [None] * 366)[i] = v
        if not final:
            years.setdefault(d.year, [None] * 366)
        if c_clim and row.get(c_clim):
            try:   # keep Copernicus' own climatology (latest year wins)
                cv = float(row[c_clim])
                if clim_year.get(i, 0) <= d.year:
                    clim[i], clim_year[i] = cv, d.year
            except ValueError:
                pass
    if not years:
        return None
    raw = [{"name": str(y), "data": years[y]} for y in sorted(years)]
    cy = max(years)
    if cy in prelim:
        raw.append({"name": "Preliminary", "data": prelim[cy]})
    for y in prelim:                      # older prelim days: treat as data
        if y != cy:
            raw[[r["name"] for r in raw].index(str(y))]["data"] = [
                a if a is not None else b for a, b in zip(years[y], prelim[y])]
    if any(v is not None for v in clim):
        raw.append({"name": "1991-2020 mean", "data": clim})
    return raw


def to_array(values, length=366):
    arr = np.array([np.nan if v is None else v for v in values], dtype=float)
    if len(arr) < length:
        arr = np.pad(arr, (0, length - len(arr)), constant_values=np.nan)
    return arr[:length]


def is_leap(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def compute_records(ds, years, ref, rel=None):
    """Continuous daily series -> records, monthly records and streaks.
    rel: optional {year: relative-index array}; streak thresholds then use it."""
    dates, vals, anoms, is_rec, rels = [], [], [], [], []
    running_max = np.full(366, -np.inf)
    for y in sorted(years):
        for i in range(366 if is_leap(y) else 365):
            v = years[y][i]
            if np.isnan(v):
                continue
            dates.append(date(y, 1, 1) + timedelta(days=i))
            vals.append(v)
            anoms.append(v - ref[i])
            rels.append(rel[y][i] if rel and y in rel else np.nan)
            is_rec.append(v > running_max[i] and np.isfinite(running_max[i]))
            running_max[i] = max(running_max[i], v)
    vals, anoms, is_rec = np.array(vals), np.array(anoms), np.array(is_rec)
    rels = np.array(rels)
    use_rel = rel is not None and np.any(~np.isnan(rels))

    def streak(mask):
        cur = 0
        for m in mask[::-1]:
            if not m:
                break
            cur += 1
        best, best_end, run = 0, None, 0
        for k, m in enumerate(mask):
            run = run + 1 if m else 0
            if run > best:
                best, best_end = run, k
        return dict(now=cur, since=dates[-cur] if cur else None, max=best,
                    start=dates[best_end - best + 1] if best else None,
                    end=dates[best_end] if best else None)

    streaks = []
    for label, rule in ds["streaks"]:
        if rule == "record":
            mask = is_rec
        elif use_rel:
            mask = np.nan_to_num(rels, nan=-99) > rule
            label = label.replace("El Niño", "rel. El Niño").replace("strong", "rel. strong")
        else:
            mask = anoms > rule
        streaks.append((label, streak(mask)))

    months = {}
    for d, v, a in zip(dates, vals, anoms):
        months.setdefault((d.year, d.month), []).append((v, a))
    complete = {k: v for k, v in months.items()
                if len(v) == calendar.monthrange(*k)[1]}

    def mmean(k, j):
        return float(np.mean([x[j] for x in months[k]]))

    m_val = max(complete, key=lambda k: mmean(k, 0))
    m_anom = max(complete, key=lambda k: mmean(k, 1))
    last_key = (dates[-1].year, dates[-1].month)
    partial = None
    if last_key not in complete:
        partial = (date(*last_key, 1), mmean(last_key, 1), len(months[last_key]))

    i_v, i_a = int(np.argmax(vals)), int(np.argmax(anoms))
    return dict(latest=dates[-1],
                warmest=(vals[i_v], dates[i_v]),
                max_anom=(anoms[i_a], dates[i_a]),
                warm_month=(mmean(m_val, 0), date(*m_val, 1)),
                anom_month=(mmean(m_anom, 1), date(*m_anom, 1)),
                partial=partial, streaks=streaks)


def prepare(ds, raw):
    years, clim, prelim = {}, None, None
    for entry in raw:
        name = str(entry.get("name", "")).strip()
        data = to_array(entry.get("data", []))
        y = year_of(name)
        if "prelim" in name.lower():
            prelim = data               # not-yet-final values (plotted as dots)
        elif y:
            years[y] = data
        elif "1991" in name and "2020" in name and "mean" in name.lower():
            clim = data
    if not years:
        return None

    # Merge preliminary values into the current year (fill the gaps only)
    cy = max(years)
    is_prelim = np.zeros(366, dtype=bool)
    cur_final = years[cy].copy()
    if prelim is not None and np.any(~np.isnan(prelim)):
        fill = np.isnan(years[cy]) & ~np.isnan(prelim)
        years[cy] = np.where(fill, prelim, years[cy])
        is_prelim = fill
    if clim is None:
        stack = np.vstack([years[y] for y in range(1991, 2021) if y in years])
        clim = np.nanmean(stack, axis=0)
    ref = clim - PREINDUSTRIAL_OFFSET if ds["ref"] == "pi" else clim
    cur = years[cy]
    if np.all(np.isnan(cur)):           # new year without data yet
        del years[cy]
        cy = max(years)
        cur = years[cy]
        cur_final, is_prelim = cur.copy(), np.zeros(366, dtype=bool)
    last = int(np.where(~np.isnan(cur))[0].max())
    first_prelim = (date(cy, 1, 1) + timedelta(days=int(np.argmax(is_prelim)))
                    if is_prelim.any() else None)
    return dict(ds=ds, years=years, clim=clim, ref=ref, cy=cy, cur=cur,
                cur_final=cur_final, is_prelim=is_prelim,
                first_prelim=first_prelim,
                last=last, day=date(cy, 1, 1) + timedelta(days=last),
                gap=cur[last] - ref[last], x=np.arange(366),
                rec=compute_records(ds, years, ref), rel=None)


def add_relative_index(c, trop):
    """RONI-style: (Niño3.4 anomaly − tropical-mean anomaly) × k, with k chosen
    so the variance matches the plain Niño3.4 anomaly (daily, not 3-month)."""
    n_anom = {y: c["years"][y] - c["clim"] for y in c["years"]}
    t_anom = {y: trop["years"][y] - trop["clim"] for y in trop["years"]}
    common = [y for y in n_anom if y in t_anom]
    if not common:
        return
    a = np.concatenate([n_anom[y] for y in common])
    d = np.concatenate([n_anom[y] - t_anom[y] for y in common])
    ok = ~np.isnan(a) & ~np.isnan(d)
    if ok.sum() < 365:
        return
    k = np.std(a[ok]) / np.std(d[ok])
    rel = {y: (n_anom[y] - t_anom[y]) * k for y in common}
    cy, last = c["cy"], c["last"]
    if cy not in rel or np.isnan(rel[cy][last]):
        return
    c["rel"], c["rel_k"] = rel, k
    c["rel_now"] = rel[cy][last]
    c["rec"] = compute_records(c["ds"], c["years"], c["ref"], rel=rel)


def level_color(ds, v):
    lo, hi = ds["levels"]
    if ds["key"] == "nino" and v <= -0.5:
        return BLUE
    return RED if v >= hi else ORANGE if v >= lo else DARK


def state_text(c):
    """Short description under the headline number."""
    ds, g = c["ds"], c["gap"]
    t = c["cur"][c["last"]]
    if ds["key"] == "nino":
        if c.get("rel") is not None:
            r = c["rel_now"]
            return f"vs 1991–2020 · relative index {r:+.2f} → {enso_state(r)} · {t:.2f} °C"
        return f"vs 1991–2020 · {enso_state(g)} · {t:.2f} °C"
    if ds.get("pi_est"):
        return (f"above 1991–2020 · ≈{g + ds['pi_est']:+.2f} vs pre-ind. (est.)"
                f" · {t:.2f} °C")
    return f"above {ds['ref_label']}  ·  {t:.2f} °C"


def enso_state(v):
    return ("strong El Niño level" if v >= 1.5 else "El Niño level" if v >= 0.5
            else "La Niña level" if v <= -0.5 else "neutral")


# ---------------------------------------------------------------------------
# Text blocks
# ---------------------------------------------------------------------------
def records_compact(c):
    rec, ds = c["rec"], c["ds"]
    ref = ds["ref_short"]
    t, td = rec["warmest"]
    a, ad = rec["max_anom"]
    mt, md = rec["warm_month"]
    ma, mad = rec["anom_month"]
    rows = [("Warmest day", f"{t:6.2f} °C  {td:%d %b %y}"),
            ("Warmest month", f"{mt:6.2f} °C  {md:%b %Y}"),
            (f"Day vs {ref}", f"{a:+6.2f} °C  {ad:%d %b %y}"),
            (f"Month vs {ref}", f"{ma:+6.2f} °C  {mad:%b %Y}")]
    if rec["partial"]:
        pd, pa, _ = rec["partial"]
        rows.append((f"{pd:%b %Y} so far", f"{pa:+6.2f} °C"))
    w = max(len(r[0]) for r in rows) + 2
    lines = [f"RECORDS · data to {rec['latest']:%d %b %Y}"
             + (f" (prelim. from {c['first_prelim']:%d %b})"
                if c["first_prelim"] else "")]
    lines += [label.ljust(w) + value for label, value in rows]
    if c.get("rel") is not None:
        lines.append(f"Relative index".ljust(w)
                     + f"{c['rel_now']:+6.2f} °C  {enso_state(c['rel_now'])}")
    if ds.get("pi_est"):
        lines.append(f"vs pre-ind. (est.)".ljust(w)
                     + f"{c['gap'] + ds['pi_est']:+6.2f} °C  (±0.15)")
    for label, s in rec["streaks"]:
        lines.append(f"Streak {label}: now {s['now']} d · max {s['max']} d")
    return "\n".join(lines)


def days(n):
    return f"{n} day" if n == 1 else f"{n} days"


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def plot_lines(ax, c, mobile):
    ds, x, years, cy = c["ds"], c["x"], c["years"], c["cy"]
    groups = {}
    grey = [y for y in sorted(years) if y not in HIGHLIGHT and y != cy]
    glabel = (f"{grey[0]}–{grey[-1]}" if mobile
              else f"Other years ({grey[0]}–{grey[-1]})") if grey else None
    for k, y in enumerate(grey):
        line, = ax.plot(x, years[y], color="#c4c4c4", lw=0.4 if mobile else 0.6,
                        alpha=0.6, zorder=1,
                        label=glabel if k == 0 else "_nolegend_")
        groups.setdefault(glabel, []).append(line)
    for y, col in HIGHLIGHT.items():
        if y in years and y != cy:
            line, = ax.plot(x, years[y], color=col, lw=1.1 if mobile else 1.6,
                            label=str(y), zorder=3)
            groups[str(y)] = [line]
    cur_line, = ax.plot(x, c["cur_final"], color=DARK, lw=2.0 if mobile else 2.6,
                        label=str(cy), zorder=5)
    groups[str(cy)] = [cur_line]
    if c["is_prelim"].any():
        # connect the last final day to the first dot, like Climate Reanalyzer
        pts = np.where(c["is_prelim"], c["cur"], np.nan)
        prev = np.argmax(c["is_prelim"]) - 1
        if prev >= 0 and not np.isnan(c["cur_final"][prev]):
            pts[prev] = c["cur_final"][prev]
        pl, = ax.plot(x, pts, ls="none", marker="o", ms=2.2 if mobile else 3,
                      color="#9d0208", zorder=6, label="Preliminary")
        groups["Preliminary"] = [pl]

    line, = ax.plot(x, c["clim"], color="#333333", lw=1.2, ls="--", zorder=4,
                    label="1991–2020" if mobile else "1991–2020 mean")
    groups[line.get_label()] = [line]
    if ds["ref"] == "pi":
        line, = ax.plot(x, c["ref"], color=TEAL, lw=1.8 if mobile else 2.2,
                        zorder=4, label="Pre-industrial" if mobile
                        else "Pre-industrial (1850–1900)")
        groups[line.get_label()] = [line]
    if ds.get("pi_est"):
        line, = ax.plot(x, c["clim"] - ds["pi_est"], color=TEAL,
                        lw=1.6 if mobile else 2.0, ls=(0, (6, 3)), zorder=4,
                        label="Pre-ind. (est.)" if mobile
                        else "Pre-industrial (estimate)")
        groups[line.get_label()] = [line]
    if c.get("rel") is not None:
        line, = ax.plot(x, c["clim"] + c["rel"][cy], color="#2d6a4f",
                        lw=1.2 if mobile else 1.6, ls="--", zorder=4,
                        label=f"{cy} relative" if mobile
                        else f"{cy} relative (RONI-style)")
        groups[line.get_label()] = [line]
    for off, label, col in ds["thresholds"]:
        line, = ax.plot(x, c["ref"] + off, color=col, lw=0.9, ls=":",
                        zorder=2, label=label)
        groups[label] = [line]
    return groups, cur_line


def style_axes(ax, mobile, fs=1.0):
    ax.set_xlim(0, 365)
    ax.set_xticks(MONTH_STARTS)
    ax.set_xticklabels(list("JFMAMJJASOND") if mobile else
                       ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                       fontsize=(8.5 if mobile else 10) * fs)
    ax.tick_params(axis="y", labelsize=(8.5 if mobile else 10) * fs)
    ax.set_ylabel("°C", fontsize=(8.5 if mobile else 10) * fs)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def add_interaction(fig, ax, c, groups, leg, cur_line, cids, mobile, fs=1.0,
                    extra_hide=(), on_toggle=None):
    """Hover tooltip on the current year + click-to-toggle legend."""
    ds, cur, ref, clim, cy = c["ds"], c["cur"], c["ref"], c["clim"], c["cy"]
    marker, = ax.plot([], [], "o", color=DARK, ms=6, zorder=40)
    vline = ax.axvline(0, color="#888888", lw=0.8, ls="--", zorder=0,
                       visible=False)
    tip = ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
                      fontsize=(7.5 if mobile else 9) * fs, zorder=50,
                      visible=False,
                      bbox=dict(boxstyle="round,pad=0.5", fc="white",
                                ec=DARK, alpha=0.95))

    def hide():
        if tip.get_visible():
            tip.set_visible(False)
            vline.set_visible(False)
            marker.set_data([], [])
            canvas_of(fig).draw_idle()

    def on_move(event):
        if (event.inaxes is not ax or event.xdata is None
                or not cur_line.get_visible()):
            return hide()
        i = int(round(event.xdata))
        if not 0 <= i < len(cur) or np.isnan(cur[i]):
            return hide()
        t = cur[i]
        d = date(cy, 1, 1) + timedelta(days=i)
        lines = [f"{d:%d %b %Y}" + ("  (preliminary)" if c["is_prelim"][i] else ""),
                 f"Temperature: {t:.2f} °C"]
        if ds["ref"] == "pi":
            lines += [f"Pre-industrial: {ref[i]:.2f} °C",
                      f"vs 1991–2020: {t - clim[i]:+.2f} °C",
                      f"vs pre-industrial: {t - ref[i]:+.2f} °C"]
        else:
            lines += [f"1991–2020 mean: {clim[i]:.2f} °C",
                      f"Anomaly: {t - clim[i]:+.2f} °C"]
            if ds.get("pi_est"):
                lines += [f"Pre-industrial (est.): {clim[i] - ds['pi_est']:.2f} °C",
                          f"vs pre-industrial (est.): {t - clim[i] + ds['pi_est']:+.2f} °C"]
            if c.get("rel") is not None and not np.isnan(c["rel"][cy][i]):
                r = c["rel"][cy][i]
                lines += [f"Relative index: {r:+.2f} °C ({enso_state(r)})"]
        tip.set_text("\n".join(lines))
        tip.xy = (i, t)
        right = i > (200 if mobile else 270)
        tip.set_position((-10, 10) if right else (10, 10))
        tip.set_horizontalalignment("right" if right else "left")
        marker.set_data([i], [t])
        vline.set_xdata([i, i])
        vline.set_visible(True)
        tip.set_visible(True)
        canvas_of(fig).draw_idle()

    entries = [(t.get_text(), h, t) for h, t in zip(leg.legend_handles,
                                                     leg.get_texts())
               if t.get_text() in groups]

    def on_click(event):
        if event.button != 1 or event.x is None:
            return
        r = canvas_of(fig).get_renderer()
        for label, handle, text in entries:
            bb = Bbox.union([handle.get_window_extent(r),
                             text.get_window_extent(r)]).padded(4)
            if bb.contains(event.x, event.y):
                break
        else:
            return
        visible = not groups[label][0].get_visible()
        for a in groups[label]:
            a.set_visible(visible)
        handle.set_alpha(1.0 if visible else 0.2)
        text.set_alpha(1.0 if visible else 0.35)
        if label == str(cy):
            for a in extra_hide:
                a.set_visible(visible)
            if not visible:
                hide()
        if on_toggle:
            on_toggle()
        canvas_of(fig).draw_idle()

    canvas_of(fig).mpl_connect  # noqa (ensure canvas exists)
    cids.append(canvas_of(fig).mpl_connect("motion_notify_event", on_move))
    cids.append(canvas_of(fig).mpl_connect("button_press_event", on_click))


def canvas_of(fig):
    return fig.figure.canvas          # works for Figure and SubFigure


def size_in(fig):
    dpi = fig.figure.dpi
    return fig.bbox.width / dpi, fig.bbox.height / dpi


def footer(fig, c, mobile, fs=1.0):
    ds = c["ds"]
    src = ("ERA5" if ds["key"] == "air" else "NOAA OISST v2.1")
    via = c.get("source", "Climate Reanalyzer")
    note = (f"Pre-industrial = 1991–2020 mean − {PREINDUSTRIAL_OFFSET} °C (C3S)"
            if ds["ref"] == "pi" else
            "Anomalies vs 1991–2020 daily mean"
            + (" (official ONI uses 3-month means)" if ds["key"] == "nino" else ""))
    if ds.get("pi_est"):
        note += (f" · Pre-industrial ESTIMATE = 1991–2020 − {ds['pi_est']:.2f} °C"
                 " (derived from IPCC AR6, ±0.15)")
    if c.get("rel") is not None:
        note += (" · Relative index = (Niño3.4 − tropical 20°S–20°N anomaly) × "
                 f"{c['rel_k']:.2f}, RONI-style (daily)")
    if c["first_prelim"]:
        note += f" · Dots = preliminary since {c['first_prelim']:%d %b}"
    sep = "\n" if mobile else " · "
    if mobile:
        import textwrap
        note = "\n".join(textwrap.wrap(note.replace(" · ", "; "), 82))
    fig.text(0.06 if mobile else 0.01, 0.012,
             f"Data: {src} via {via}" + sep
             + note + sep + f"Updated {now_local():%d %b %Y %H:%M}",
             fontsize=(5.5 if mobile else 8) * fs, color=GREY)


# ---------------------------------------------------------------------------
# Wide layout
# ---------------------------------------------------------------------------
def draw_desktop(fig, c, cids, hint=""):
    ds = c["ds"]
    ax = fig.add_subplot(111)
    groups, cur_line = plot_lines(ax, c, mobile=False)
    cur, last, day, gap = c["cur"], c["last"], c["day"], c["gap"]

    latest = ax.annotate(f"{day:%d %b %Y}"
                         + (" (prelim.)" if c["is_prelim"][last] else "")
                         + f"\n{cur[last]:.2f} °C\n"
                         f"{gap:+.2f} °C vs {ds['ref_label']}",
                         xy=(last, cur[last]),
                         xytext=(-15, 30) if last > 300 else (15, 25),
                         ha="right" if last > 300 else "left",
                         textcoords="offset points", fontsize=9,
                         arrowprops=dict(arrowstyle="-", color=DARK))
    style_axes(ax, mobile=False)
    ax.set_title(f"{ds['title']}, {min(c['years'])}–{c['cy']} · {ds['sub']}",
                 loc="left", fontsize=14, fontweight="bold")
    if hint:
        fig.text(0.99, 0.985, hint, ha="right", va="top", fontsize=8, color=GREY)
    leg = ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=2,
                    title="Click an item to show/hide", title_fontsize=8)
    leg.get_title().set_color("#888888")
    footer(fig, c, mobile=False)

    box = ax.text(0.99, 0.985, records_compact(c), transform=ax.transAxes,
                  ha="right", va="top", fontsize=8, family="monospace",
                  linespacing=1.25, multialignment="left", zorder=20,
                  bbox=dict(boxstyle="round,pad=0.5", fc="white",
                            ec="#cccccc", alpha=0.9))

    lines = [a for g in groups.values() for a in g]
    y_bottom = np.nanmin([np.nanmin(l.get_ydata()) for l in lines]) - 0.2
    y_top_min = np.nanmax([np.nanmax(l.get_ydata()) for l in lines]) + 0.2
    span = y_top_min - y_bottom
    y_bottom -= 0.02 * span

    def layout():
        """Scale the box with the window; lift the y-axis so it covers no line."""
        r = canvas_of(fig).get_renderer()
        bb = ax.get_window_extent(r)
        H, W = bb.height, bb.width
        if H < 50 or W < 50:
            return
        fs = min(9.0, max(6.0, H / 60))
        while True:
            box.set_fontsize(fs)
            tb = box.get_window_extent(r)
            pad = 2 * 0.5 * fs * fig.figure.dpi / 72
            frac_h = (tb.height + pad + 0.03 * H) / H
            if frac_h <= 0.45 or fs <= 6.0:
                break
            fs -= 0.5
        frac_w = (tb.width + pad + 0.02 * W) / W
        x_left = int(365 * (1 - frac_w))
        tops = [np.nanmax(l.get_ydata()[x_left:]) for l in lines
                if l.get_visible() and np.any(~np.isnan(l.get_ydata()[x_left:]))]
        m = (max(tops) if tops else y_bottom) + 0.03 * span
        top = max((m - frac_h * y_bottom) / (1 - frac_h), y_top_min)
        ax.set_ylim(y_bottom, top)
        if latest.get_visible():
            for _ in range(20):
                a, b = latest.get_window_extent(r), box.get_window_extent(r)
                if a.y1 + pad < b.y0 or a.x1 < b.x0 - pad:
                    break
                top += 0.04 * (top - y_bottom)
                ax.set_ylim(y_bottom, top)

    add_interaction(fig, ax, c, groups, leg, cur_line, cids, mobile=False,
                    extra_hide=[latest], on_toggle=layout)
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.11,
                        top=0.88 if hint else 0.91)
    layout()
    return layout


# ---------------------------------------------------------------------------
# Phone layout: headline -> chart -> records
# ---------------------------------------------------------------------------
def record_rows(c):
    """(label, value, sub, colour-or-'h') rows shared by phone PNG and web page."""
    ds, rec = c["ds"], c["rec"]
    ref = ds["ref_short"]
    t, td = rec["warmest"]
    a, ad = rec["max_anom"]
    mt, md = rec["warm_month"]
    ma, mad = rec["anom_month"]
    rows = [("RECORDS", None, None, "h"),
            ("Warmest day", f"{t:.2f} °C", f"{td:%d %b %Y}", None),
            ("Warmest month", f"{mt:.2f} °C", f"{md:%b %Y}", None),
            (f"Record day vs {ref}", f"{a:+.2f} °C", f"{ad:%d %b %Y}",
             level_color(ds, a)),
            (f"Record month vs {ref}", f"{ma:+.2f} °C", f"{mad:%b %Y}",
             level_color(ds, ma))]
    if rec["partial"]:
        pd, pa, n = rec["partial"]
        rows.append((f"{pd:%B} so far", f"{pa:+.2f} °C", days(n),
                     level_color(ds, pa)))
    if c.get("rel") is not None:
        r = c["rel_now"]
        rows.append(("Relative index now", f"{r:+.2f} °C", enso_state(r),
                     level_color(ds, r)))
    if ds.get("pi_est"):
        v = c["gap"] + ds["pi_est"]
        rows.append(("vs pre-industrial (est.)", f"≈{v:+.2f} °C", "estimate ±0.15 °C",
                     None))
    rows.append(("STREAKS", None, None, "h"))
    for k, (label, s) in enumerate(rec["streaks"]):
        now_col = (ORANGE if k == 0 else RED) if s["now"] else None
        rows.append((f"Now {label}", days(s['now']),
                     f"since {s['since']:%d %b %Y}" if s["now"] else "", now_col))
        rows.append((f"Longest {label}", days(s['max']),
                     f"{s['start']:%d %b %y} – {s['end']:%d %b %y}"
                     if s["max"] else "", None))
    return rows


def draw_mobile(fig, c, cids, hint=""):
    ds = c["ds"]
    w_in, h_in = size_in(fig)
    fs = min(1.6, max(0.6, h_in / MOBILE_SIZE[1]), max(0.6, w_in / MOBILE_SIZE[0]))
    cur, last, day, gap, rec = c["cur"], c["last"], c["day"], c["gap"], c["rec"]
    col = level_color(ds, gap)
    L, R = 0.06, 0.94

    # 1. Current value & anomaly
    fig.text(L, 0.975, ds["title"], fontsize=14 * fs, fontweight="bold", va="top")
    fig.text(L, 0.945, f"Latest: {day:%a %d %b %Y}"
             + (" (preliminary)" if c["is_prelim"][last] else "")
             + f" · {ds['sub']}",
             fontsize=6.8 * fs, color=GREY, va="top")
    if hint:
        fig.text(R, 0.995, hint, ha="right", va="top", fontsize=6 * fs, color=GREY)
    fig.text(L, 0.92, f"{gap:+.2f} °C", fontsize=30 * fs, fontweight="bold",
             color=col, va="top")
    fig.text(L, 0.865, state_text(c), fontsize=8.5 * fs, va="top")

    # 2. Chart
    ax = fig.add_axes([0.13, 0.55, 0.83, 0.28])
    groups, cur_line = plot_lines(ax, c, mobile=True)
    dot, = ax.plot([last], [cur[last]], "o", color=col, ms=5 * fs, zorder=6)
    style_axes(ax, mobile=True, fs=fs)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=4,
                    fontsize=6.8 * fs, frameon=False, handlelength=1.4,
                    columnspacing=0.9)

    # 3. Records
    rows = record_rows(c)
    yy = 0.445
    need = sum(0.034 if r[3] == "h" else 0.0315 for r in rows)
    sc = min(1.0, (yy - 0.065) / need)            # squeeze if many rows
    for label, value, sub, style in rows:
        if style == "h":
            yy -= 0.008 * sc
            fig.text(L, yy, label, fontsize=8 * fs, fontweight="bold",
                     color=GREY, va="top")
            fig.add_artist(plt.Line2D([L, R], [yy - 0.019, yy - 0.019],
                                      color="#dddddd", lw=0.8))
            yy -= 0.026 * sc
            continue
        fig.text(L, yy, label, fontsize=9 * fs, color=DARK, va="top")
        fig.text(R, yy, value, fontsize=9.5 * fs, fontweight="bold", ha="right",
                 va="top", color=style or DARK)
        if sub:
            fig.text(R, yy - 0.0165 * max(sc, 0.9), sub, fontsize=7 * fs, ha="right", va="top",
                     color=GREY)
        yy -= 0.0315 * sc
    footer(fig, c, mobile=True, fs=fs)

    add_interaction(fig, ax, c, groups, leg, cur_line, cids, mobile=True, fs=fs,
                    extra_hide=[dot])
    return None


# ---------------------------------------------------------------------------
# Window: switches layout when narrow, keys 1/2/3 or arrows switch dataset
# ---------------------------------------------------------------------------
class Dashboard:
    def __init__(self, fig, contexts):
        self.fig, self.contexts = fig, contexts
        self.idx, self.cids, self.mode, self.layout = 0, [], None, None
        fig.canvas.mpl_connect("resize_event", self.on_resize)
        fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.render(self.pick_mode())

    def hint(self):
        if len(self.contexts) < 2:
            return ""
        parts = [f"[{k + 1}] {c['ds']['name']}" if k != self.idx
                 else f"▶ {c['ds']['name']}" for k, c in enumerate(self.contexts)]
        return "   ".join(parts) + "   (keys 1-3 / ← →)"

    def pick_mode(self):
        w, h = self.fig.get_size_inches()
        return "mobile" if w / h < MOBILE_ASPECT else "desktop"

    def render(self, mode):
        for cid in self.cids:
            self.fig.canvas.mpl_disconnect(cid)
        self.cids = []
        self.fig.clear()
        self.mode = mode
        draw = draw_mobile if mode == "mobile" else draw_desktop
        self.layout = draw(self.fig, self.contexts[self.idx], self.cids,
                           hint=self.hint())
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        n = len(self.contexts)
        if event.key in ("right", "left"):
            self.idx = (self.idx + (1 if event.key == "right" else -1)) % n
        elif event.key and event.key.isdigit() and 1 <= int(event.key) <= n:
            self.idx = int(event.key) - 1
        else:
            return
        self.render(self.pick_mode())

    def on_resize(self, event=None):
        mode = self.pick_mode()
        if mode != self.mode or mode == "mobile":
            self.render(mode)
        else:
            self.layout()
            self.fig.canvas.draw_idle()


def run_scroll_window(contexts):
    """One scrollable page: air -> sea -> El Niño. Wide window = chart panels,
    narrow window = phone panels. Mouse wheel / scrollbar / keys 1-3 to jump."""
    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    if sys.platform == "win32":                 # sharp text + exact clicks
        try:
            from matplotlib import _c_internal_utils
            _c_internal_utils.Win32_SetProcessDpiAwareness_max()
        except Exception:
            pass
    root = tk.Tk()
    root.title("Climate overview — scroll ↓  (keys 1-3 jump to a chart)")
    root.geometry("1400x820")
    outer = tk.Canvas(root, highlightthickness=0, bg="white")
    bar = tk.Scrollbar(root, orient="vertical", command=outer.yview)
    outer.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    outer.pack(side="left", fill="both", expand=True)

    fig = Figure(dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=outer)
    canvas.figure.set_dpi(100)
    widget = canvas.get_tk_widget()
    win = outer.create_window(0, 0, anchor="nw", window=widget)
    state = dict(cids=[], size=None, job=None)

    def render():
        state["job"] = None
        w, h = outer.winfo_width(), outer.winfo_height()
        if w < 200 or h < 200:
            return
        mobile = w / h < MOBILE_ASPECT
        panel_h = int(w * MOBILE_SIZE[1] / MOBILE_SIZE[0]) if mobile \
            else int(min(max(430, w * 0.5), h * 0.98))
        total_h = panel_h * len(contexts)
        if state["size"] == (w, total_h, mobile):
            return
        state["size"] = (w, total_h, mobile)
        for cid in state["cids"]:
            canvas.mpl_disconnect(cid)
        state["cids"] = []
        fig.clear()
        fig.set_size_inches(w / fig.dpi, total_h / fig.dpi)
        outer.itemconfigure(win, width=w, height=total_h)
        outer.configure(scrollregion=(0, 0, w, total_h))
        subs = fig.subfigures(len(contexts), 1, hspace=0)
        for k, (sf, c) in enumerate(zip(subs, contexts)):
            draw = draw_mobile if mobile else draw_desktop
            draw(sf, c, state["cids"])
            if k:   # thin separator between panels
                sf.add_artist(plt.Line2D([0.02, 0.98], [0.999, 0.999],
                                         color="#dddddd", lw=1))
        canvas.draw_idle()

    def schedule(event=None):
        if state["job"]:
            root.after_cancel(state["job"])
        state["job"] = root.after(250, render)

    def on_wheel(event):
        step = -1 if (getattr(event, "delta", 0) > 0 or event.num == 4) else 1
        outer.yview_scroll(step * 3, "units")

    def on_key(event):
        if event.char in "123" and event.char and int(event.char) <= len(contexts):
            outer.yview_moveto((int(event.char) - 1) / len(contexts))
        elif event.keysym in ("Next", "Down"):
            outer.yview_scroll(1, "pages" if event.keysym == "Next" else "units")
        elif event.keysym in ("Prior", "Up"):
            outer.yview_scroll(-1, "pages" if event.keysym == "Prior" else "units")

    outer.configure(yscrollincrement=40)
    outer.bind("<Configure>", schedule)
    root.bind_all("<MouseWheel>", on_wheel)          # Windows / macOS
    root.bind_all("<Button-4>", on_wheel)            # Linux
    root.bind_all("<Button-5>", on_wheel)
    root.bind_all("<Key>", on_key)
    root.protocol("WM_DELETE_WINDOW", lambda: (root.quit(), root.destroy()))
    root.mainloop()


def save_pngs(contexts, outdir):
    """Fixed file names: every run overwrites yesterday's files."""
    for c in contexts:
        key = c["ds"]["key"]
        for mobile in (False, True):
            fig = Figure(figsize=MOBILE_SIZE if mobile else (14, 7))
            FigureCanvasAgg(fig)
            (draw_mobile if mobile else draw_desktop)(fig, c, [])
            name = f"climate_{key}_{'mobile' if mobile else 'desktop'}.png"
            path = os.path.join(outdir, name)
            fig.savefig(path, dpi=300 if mobile else 200)
            print(f"Saved {path}")

    # One scrollable phone overview: air -> sea -> El Niño
    from matplotlib.backends.backend_pdf import PdfPages
    pdf_path = os.path.join(outdir, "climate_overview_mobile.pdf")
    with PdfPages(pdf_path) as pdf:
        for c in contexts:
            fig = Figure(figsize=MOBILE_SIZE)
            FigureCanvasAgg(fig)
            draw_mobile(fig, c, [])
            pdf.savefig(fig)
    print(f"Saved {pdf_path}")

    w, h = MOBILE_SIZE
    fig = Figure(figsize=(w, h * len(contexts)))
    FigureCanvasAgg(fig)
    for k, (sf, c) in enumerate(zip(fig.subfigures(len(contexts), 1, hspace=0),
                                    contexts)):
        draw_mobile(sf, c, [])
        if k:
            sf.add_artist(plt.Line2D([0.04, 0.96], [0.998, 0.998],
                                     color="#cccccc", lw=1.2))
    png_path = os.path.join(outdir, "climate_overview_mobile.png")
    fig.savefig(png_path, dpi=250)
    print(f"Saved {png_path}")


# ---------------------------------------------------------------------------
# AMOC tab: SST fingerprint index (monthly) + RAPID 26°N measurements
# ---------------------------------------------------------------------------
ERSST_URL = "https://downloads.psl.noaa.gov/Datasets/noaa.ersst.v5/sst.mnmean.nc"
# Caesar et al. (2018)-type index: subpolar gyre SST minus global mean SST.
# Box 41-60°N, 20-55°W as used in follow-up work (Menary et al. 2020).
SPG_LAT, SPG_LON = (41.0, 60.0), (-55.0, -20.0)
AMOC_BASE = (1870, 1899)          # anomalies relative to this period


def _download(url, fname, max_age_days=3):
    """Download once, reuse a recent local copy; returns a path or None."""
    import time
    path = os.path.join(SCRIPT_DIR, fname)
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_days * 86400:
        return path
    try:
        import requests
        with requests.get(url, headers={"User-Agent": "Mozilla/5.0"},
                          timeout=300, stream=True) as r:
            r.raise_for_status()
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        os.replace(tmp, path)
        return path
    except Exception as e:
        print(f"[AMOC] download failed ({e})")
        return path if os.path.exists(path) else None


def _nc_dates(tvar):
    """'days/hours since YYYY-M-D ...' -> list of date objects."""
    m = re.match(r"\s*(days|hours)\s+since\s+(\d{1,4})-(\d{1,2})-(\d{1,2})",
                 getattr(tvar, "units", ""))
    if not m:
        raise ValueError(f"unknown time units: {getattr(tvar, 'units', '')}")
    unit, y, mo, d = m.group(1), *map(int, m.groups()[1:])
    base = datetime(y, mo, d)
    k = 1.0 if unit == "days" else 1 / 24
    return [(base + timedelta(days=float(v) * k)).date() for v in np.asarray(tvar[:])]


def _running(a, n=12):
    out = np.full(len(a), np.nan)
    for i in range(n - 1, len(a)):
        w = a[i - n + 1:i + 1]
        if np.all(np.isfinite(w)):
            out[i] = w.mean()
    return out


def amoc_index():
    try:
        import netCDF4
    except ImportError:
        print("[AMOC] package netCDF4 missing (pip install netCDF4)")
        return None
    path = _download(ERSST_URL, "ersst_v5_sst.mnmean.nc")
    if not path:
        return None
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(True)
        lat = np.asarray(nc.variables["lat"][:], dtype=float)
        lon = np.asarray(nc.variables["lon"][:], dtype=float)
        dates = _nc_dates(nc.variables["time"])
        sst = np.ma.filled(nc.variables["sst"][:].astype(np.float32), np.nan)
    sst[np.abs(sst) > 100] = np.nan
    lon180 = (lon + 180) % 360 - 180
    w = np.repeat(np.cos(np.deg2rad(lat))[:, None], len(lon), axis=1).astype(np.float32)
    spg = ((lat >= SPG_LAT[0]) & (lat <= SPG_LAT[1]))[:, None] & \
          ((lon180 >= SPG_LON[0]) & (lon180 <= SPG_LON[1]))[None, :]

    def wmean(mask):
        ww = np.where(mask, w, 0)[None]
        valid = np.isfinite(sst)
        num = np.nansum(np.where(valid, sst, 0) * ww, axis=(1, 2))
        den = np.sum(np.where(valid, ww, 0), axis=(1, 2))
        return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)

    raw = wmean(spg) - wmean(np.ones_like(spg))
    months = np.array([d.month for d in dates])
    yrs = np.array([d.year for d in dates])
    base = (yrs >= AMOC_BASE[0]) & (yrs <= AMOC_BASE[1])
    clim = np.array([np.nanmean(raw[base & (months == m)]) for m in range(1, 13)])
    idx = raw - clim[months - 1]
    keep = yrs >= AMOC_BASE[0]
    idx, dates, yrs = idx[keep], [d for d, k in zip(dates, keep) if k], yrs[keep]
    run12 = _running(idx)

    full = [y for y in sorted(set(yrs)) if (yrs == y).sum() == 12]
    ann = np.array([np.nanmean(idx[yrs == y]) for y in full])
    slope, icpt = np.polyfit(full, ann, 1)
    last = len(idx) - 1
    i_min12 = int(np.nanargmin(run12))
    rows = [("INDEX (vs 1870–1899)", None, None, "h"),
            ("Now (12-month mean)", f"{run12[last]:+.2f} °C",
             f"through {dates[last]:%b %Y}", BLUE if run12[last] < 0 else None),
            ("Latest month", f"{idx[last]:+.2f} °C", f"{dates[last]:%b %Y}", None),
            ("Trend since 1870", f"{slope * 100:+.2f} °C",
             "per century (annual means)", BLUE if slope < 0 else None),
            ("Lowest year", f"{ann.min():+.2f} °C", str(full[int(ann.argmin())]),
             BLUE),
            ("Lowest 12-month mean", f"{run12[i_min12]:+.2f} °C",
             f"through {dates[i_min12]:%b %Y}", BLUE)]
    print(f"[AMOC] index to {dates[last]:%b %Y}, trend {slope * 100:+.2f} °C/century")
    return dict(
        months=[f"{d:%Y-%m}-15" for d in dates],
        index=[None if not np.isfinite(v) else round(float(v), 3) for v in idx],
        run12=[None if not np.isfinite(v) else round(float(v), 3) for v in run12],
        trend=dict(x0=f"{full[0]}-07-01", x1=f"{full[-1]}-07-01",
                   y0=round(float(slope * full[0] + icpt), 3),
                   y1=round(float(slope * full[-1] + icpt), 3)),
        latest=f"{dates[last]:%b %Y}", now=round(float(run12[last]), 2),
        rows=[dict(label=l, value=v, sub=s, color=None if c in (None, "h") else c,
                   header=c == "h") for l, v, s, c in rows])


def rapid_series():
    """RAPID 26°N AMOC strength (Sv) from moc_transports*.nc next to the script."""
    import glob
    files = sorted(glob.glob(os.path.join(SCRIPT_DIR, "moc_transports*.nc")))
    if not files:
        print("[AMOC] no RAPID file (moc_transports.nc) found - section shows a note")
        return None
    try:
        import netCDF4
        with netCDF4.Dataset(files[-1]) as nc:
            names = list(nc.variables)
            var = next((n for n in names if n.lower() == "moc_mar_hc10"), None) or \
                next((n for n in names if n.lower().startswith("moc")), None)
            tname = next(n for n in names if n.lower() == "time")
            vals = np.ma.filled(nc.variables[var][:].astype(float), np.nan).ravel()
            dates = _nc_dates(nc.variables[tname])
    except Exception as e:
        print(f"[AMOC] could not read RAPID file ({e})")
        return None
    monthly = {}
    for d, v in zip(dates, vals):
        if np.isfinite(v):
            monthly.setdefault((d.year, d.month), []).append(v)
    keys = sorted(monthly)
    mv = np.array([np.mean(monthly[k]) for k in keys])
    run12 = _running(mv)
    first5 = mv[:60].mean()
    last5 = mv[-60:].mean()
    i_min = int(mv.argmin())
    rows = [("MEASURED AT 26°N (RAPID)", None, None, "h"),
            ("First 5 years", f"{first5:.1f} Sv",
             f"{keys[0][1]:02d}/{keys[0][0]} – {keys[min(59, len(keys)-1)][1]:02d}/"
             f"{keys[min(59, len(keys)-1)][0]}", None),
            ("Last 5 years", f"{last5:.1f} Sv",
             f"{keys[-60][1]:02d}/{keys[-60][0]} – {keys[-1][1]:02d}/{keys[-1][0]}",
             BLUE if last5 < first5 else None),
            ("Change", f"{last5 - first5:+.1f} Sv",
             f"{(last5 - first5) / first5 * 100:+.0f} %", BLUE if last5 < first5 else None),
            ("Lowest month", f"{mv[i_min]:.1f} Sv",
             f"{keys[i_min][1]:02d}/{keys[i_min][0]}", None),
            ("Data through", f"{date(*keys[-1], 1):%b %Y}", os.path.basename(files[-1]),
             None)]
    print(f"[AMOC] RAPID {var} to {keys[-1][1]:02d}/{keys[-1][0]}")
    return dict(
        months=[f"{y}-{m:02d}-15" for y, m in keys],
        sv=[round(float(v), 2) for v in mv],
        run12=[None if not np.isfinite(v) else round(float(v), 2) for v in run12],
        rows=[dict(label=l, value=v, sub=s, color=None if c in (None, "h") else c,
                   header=c == "h") for l, v, s, c in rows])


def amoc_block():
    try:
        idx = amoc_index()
    except Exception as e:
        print(f"[AMOC] index failed ({e})")
        idx = None
    try:
        rap = rapid_series()
    except Exception as e:
        print(f"[AMOC] RAPID failed ({e})")
        rap = None
    if not idx and not rap:
        return None
    return dict(index=idx, rapid=rap)


def monthly_means(c):
    """Year x month grid of mean values and anomalies (None where no data)."""
    import calendar
    years = sorted(c["years"])
    mean, anom, days = [], [], []
    for y in years:
        v = c["years"][y]
        mr, ar, dr = [], [], []
        start = 0
        for m in range(1, 13):
            n = calendar.monthrange(y, m)[1]
            seg, ref = v[start:start + n], c["ref"][start:start + n]
            ok = ~np.isnan(seg)
            if ok.sum() >= 5:
                mr.append(round(float(np.mean(seg[ok])), 2))
                ar.append(round(float(np.mean(seg[ok] - ref[ok])), 2))
            else:
                mr.append(None)
                ar.append(None)
            dr.append(int(ok.sum()))
            start += n
        mean.append(mr)
        anom.append(ar)
        days.append(dr)
    return dict(years=years, mean=mean, anom=anom, days=days)


def annual_means(c):
    """Per calendar year: mean value and mean anomaly vs the reference line."""
    out = []
    for y in sorted(c["years"]):
        n = 366 if is_leap(y) else 365
        v = c["years"][y][:n]
        ok = ~np.isnan(v)
        if ok.sum() < 20:                      # (almost) no data this year
            continue
        anom = float(np.mean(v[ok] - c["ref"][:n][ok]))
        out.append(dict(year=y, mean=round(float(np.mean(v[ok])), 3),
                        anom=round(anom, 3), days=int(ok.sum()),
                        complete=bool(ok.sum() == n)))
    return out


def export_json(contexts, outdir):
    """data.json for the interactive web page (docs/index.html)."""
    def arr(a):
        return [None if (v is None or not np.isfinite(v)) else round(float(v), 3)
                for v in a]

    now = now_local()
    trigger = {"schedule": "automatisch", "workflow_dispatch": "handmatig"}.get(
        os.environ.get("GITHUB_EVENT_NAME", ""), "lokaal")
    out = dict(updated=f"{now:%d %b %Y %H:%M}", updated_iso=now.isoformat(),
               trigger=trigger, datasets=[])
    for c in contexts:
        ds, cy = c["ds"], c["cy"]
        rows = [dict(label=l, value=v, sub=sb,
                     color=None if st in (None, "h") else st, header=st == "h")
                for l, v, sb, st in record_rows(c)]
        item = dict(
            key=ds["key"], name=ds["name"], title=ds["title"], sub=ds["sub"],
            source=c.get("source", "Climate Reanalyzer"),
            ref_kind=ds["ref"], ref_label=ds["ref_label"],
            pi_est=ds.get("pi_est"),
            cy=cy, last=c["last"], day=f"{c['day']:%a %d %b %Y}",
            day_prelim=bool(c["is_prelim"][c["last"]]),
            value=round(float(c["cur"][c["last"]]), 2),
            gap=round(float(c["gap"]), 2), gap_color=level_color(ds, c["gap"]),
            state=state_text(c),
            first_prelim=(f"{c['first_prelim']:%d %b}" if c["first_prelim"] else None),
            highlight={str(y): col for y, col in HIGHLIGHT.items()
                       if y in c["years"] and y != cy},
            years={str(y): arr(v) for y, v in c["years"].items() if y != cy},
            cur_final=arr(c["cur_final"]),
            cur=arr(c["cur"]),
            is_prelim=[bool(b) for b in c["is_prelim"]],
            clim=arr(c["clim"]), ref=arr(c["ref"]),
            thresholds=[dict(off=o, label=l, color=col)
                        for o, l, col in ds["thresholds"]],
            rel=arr(c["rel"][cy]) if c.get("rel") is not None else None,
            annual=annual_means(c),
            monthly=monthly_means(c),
            rows=rows,
        )
        out["datasets"].append(item)
    out["amoc"] = amoc_block()
    path = os.path.join(outdir, "data.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Saved {path}")


def load_all(args):
    """args may contain local JSON paths: first one is used for air (legacy)."""
    contexts = []
    for k, ds in enumerate(DATASETS):
        path = args[0] if (k == 0 and args) else None
        c = None
        if ds.get("pulse_csv") and not path:
            praw = load_pulse(ds)
            cp = prepare(ds, praw) if praw else None
            if cp:
                cp["source"] = "Copernicus Climate Pulse"
        else:
            cp = None
        raw = load_data(ds, path)
        cr = prepare(ds, raw) if raw else None
        if cr:
            cr["source"] = "Climate Reanalyzer"
        options = [x for x in (cp, cr) if x]
        if options:
            c = max(options, key=lambda x: x["day"])   # newest data wins
            if len(options) > 1:
                print(f"[{ds['name']}] using {c['source']} "
                      f"(data to {c['day']:%d %b %Y}; other source to "
                      f"{min(options, key=lambda x: x['day'])['day']:%d %b %Y})")
        if c and ds.get("tropics_urls"):
            tds = dict(ds, name="Tropics", urls=ds["tropics_urls"], streaks=[])
            traw = load_data(tds)
            trop = prepare(tds, traw) if traw else None
            if trop:
                add_relative_index(c, trop)
            else:
                print("  -> El Niño shown without the relative index.")
        if c:
            c.setdefault("source", "Climate Reanalyzer")
            contexts.append(c)
    if not contexts:
        sys.exit("No data could be loaded.")
    return contexts


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--daily" in args:
        i = args.index("--daily")
        outdir = args[i + 1] if i + 1 < len(args) else SCRIPT_DIR
        os.makedirs(outdir, exist_ok=True)
        contexts = load_all(args[:i] + args[i + 2:])
        save_pngs(contexts, outdir)
        export_json(contexts, outdir)
        print(f"Done {now_local():%Y-%m-%d %H:%M}")
    else:
        contexts = load_all(args)
        save_pngs(contexts, SCRIPT_DIR)
        try:
            run_scroll_window(contexts)
        except ImportError:                  # no tkinter: one chart at a time
            fig = plt.figure(figsize=(14, 7))
            dash = Dashboard(fig, contexts)
            plt.show()
