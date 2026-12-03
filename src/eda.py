from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:  # optional dependencies - every one has a fallback
    import scipy.stats as sst
    from scipy.cluster.hierarchy import leaves_list, linkage
except ImportError:  # pragma: no cover
    sst = None
try:
    from statsmodels.tsa.seasonal import STL
except ImportError:  # pragma: no cover
    STL = None
try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 100,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})
C_MAIN, C_ACC, C_BAD, C_GOOD, C_GREY = "#2f6db5", "#e07b39", "#c0392b", "#2e8b57", "#8a8f98"
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

SECTIONS = {
    "overview": "1. Data scope & health",
    "trend": "2. Sales trend, growth & decomposition",
    "seasonality": "3. Seasonality (weekday / month / payday)",
    "families": "4. Product families",
    "intermittency": "5. Demand patterns & forecastability",
    "stores": "6. Stores",
    "promotions": "7. Promotions",
    "holidays": "8. Holidays & events",
    "oil": "9. Oil price (macro)",
    "transactions": "10. Transactions & basket size",
    "lags": "11. Autocorrelation & lag structure",
    "baselines": "12. Naive baselines (the score to beat)",
    "anomalies": "13. Anomalies, outages & closures",
    "test_preview": "14. Test window preview",
    "correlation": "15. Feature relationships",
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def pct(x, d=1):
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def mfmt(x):
    return f"{x / 1e6:,.1f}M"


def project_root(start=None) -> Path:
    """Walk up from `start` until a folder containing Data/Processed (or data/processed) is found."""
    p = Path(start or Path.cwd()).resolve()
    for cand in [p, *p.parents]:
        for d in ("Data", "data"):
            for s in ("Processed", "processed"):
                if (cand / d / s).exists():
                    return cand
    return p


def _find(root: Path, *options) -> Path | None:
    for o in options:
        if (root / o).exists():
            return root / o
    return None


def weekday_baseline(x, weeks=(1, 2, 3), min_n=3):
    """Expected value for each day = median of the same weekday 1-3 weeks before AND after.
    A robust, local baseline that removes trend + weekday effect (used for event studies)."""
    arrs = [x.shift(7 * w).to_numpy(float) for w in weeks] + [x.shift(-7 * w).to_numpy(float) for w in weeks]
    st = np.stack(arrs)
    cnt = np.sum(~np.isnan(st), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(st, axis=0)
    med = np.where(cnt >= min_n, med, np.nan)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(med, index=x.index, columns=x.columns)
    return pd.Series(med, index=x.index)


def pooled_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    x, y = a.to_numpy(float), b.to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = np.asarray(x, float)
    x = x - x.mean()
    denom = np.dot(x, x)
    return np.array([np.dot(x[: len(x) - k], x[k:]) / denom for k in range(nlags + 1)])


def longest_run(a: np.ndarray):
    best = cur = 0
    end = -1
    for i, v in enumerate(a):
        cur = cur + 1 if v else 0
        if cur > best:
            best, end = cur, i
    return best, end


def decompose(y: pd.Series, period=7):
    """STL (robust) when statsmodels is installed, otherwise a simple classical fallback."""
    if STL is not None:
        r = STL(y, period=period, robust=True).fit()
        return r.trend, r.seasonal, r.resid
    t1 = y.rolling(period, center=True, min_periods=4).mean()
    seas = (y - t1).groupby(y.index.dayofweek).transform("mean")
    seas = seas - seas.mean()
    trend = (y - seas).rolling(15, center=True, min_periods=8).mean()
    return trend, seas, y - trend - seas


# --------------------------------------------------------------------------- #
# Main class
# --------------------------------------------------------------------------- #
class EDA:
    REQUIRED = ["date", "store_nbr", "family", "sales", "onpromotion", "is_pre_opening",
                "zero_sales_store_day", "use_for_training", "promo_data_available"]

    def __init__(self, train, test, stores, transactions=None, holidays=None, out_dir="reports"):
        missing = [c for c in self.REQUIRED if c not in train.columns]
        if missing:
            raise ValueError(f"train is missing {missing}. Run notebooks/01_Data_Engineering.ipynb first "
                             "and pass Data/Processed/train_clean.parquet.")
        self.out = Path(out_dir)
        self.fig_dir = self.out / "figures"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.findings: dict[str, dict] = {}
        self.insights: list[dict] = []
        self.files: dict[str, list[str]] = {}

        t = train.copy()
        t["date"] = pd.to_datetime(t["date"])
        for c, f in {"year": lambda d: d.dt.year, "month": lambda d: d.dt.month,
                     "dayofweek": lambda d: d.dt.dayofweek}.items():
            if c not in t.columns:
                t[c] = f(t["date"])
        t["ym"] = (t["year"].astype("int32") * 100 + t["month"].astype("int32")).astype("int32")
        self.train = t
        self.test = test.copy() if test is not None else None
        if self.test is not None:
            self.test["date"] = pd.to_datetime(self.test["date"])
        self.stores = stores.rename(columns={"type": "store_type"}).set_index("store_nbr")
        self.holidays = None
        if holidays is not None:
            h = holidays.copy()
            h["date"] = pd.to_datetime(h["date"])
            h["transferred"] = h["transferred"].astype(str).str.lower().eq("true")
            self.holidays = h
        self.trans = None
        if transactions is not None:
            tr = transactions.copy()
            tr["date"] = pd.to_datetime(tr["date"])
            self.trans = tr

        self._prep()

    # ------------------------------------------------------------------ #
    @classmethod
    def from_project(cls, root=None, out_dir=None):
        root = Path(root) if root else project_root()
        proc = _find(root, "Data/Processed", "data/processed", "Data/processed")
        raw = _find(root, "Data/raw", "data/raw", "Data/Raw", "Data/UnProcessed")
        if proc is None:
            raise FileNotFoundError(f"Processed folder not found under {root}. Run notebook 01 first.")
        train = pd.read_parquet(proc / "train_clean.parquet")
        test = pd.read_parquet(proc / "test_clean.parquet")
        stores = pd.read_parquet(proc / "store_features.parquet")
        trans = hol = None
        if raw is not None:
            if (raw / "transactions.csv").exists():
                trans = pd.read_csv(raw / "transactions.csv", parse_dates=["date"])
            if (raw / "holidays_events.csv").exists():
                hol = pd.read_csv(raw / "holidays_events.csv", parse_dates=["date"])
        return cls(train, test, stores, trans, hol, out_dir or root / "reports")

    # ------------------------------------------------------------------ #
    def _ins(self, section, text, level="info", key=False):
        self.insights.append(dict(section=section, level=level, text=text, key=key))

    def _prep(self):
        t = self.train
        self.cal = pd.date_range(t["date"].min(), t["date"].max(), freq="D")
        self.n_series = t.groupby(["store_nbr", "family"], observed=True).ngroups
        self.n_stores = t["store_nbr"].nunique()

        # store-day panels (calendar x store). Dec-25 (absent from data) stays NaN.
        g = t.groupby(["date", "store_nbr"], observed=True)
        self.SD = g["sales"].sum().unstack("store_nbr").reindex(self.cal)
        pre = g["is_pre_opening"].max().unstack("store_nbr").reindex(self.cal).fillna(False).astype(bool)
        zero = g["zero_sales_store_day"].max().unstack("store_nbr").reindex(self.cal).fillna(False).astype(bool)
        self.PRE, self.ZERO = pre, zero
        self.SDa = self.SD.where(~pre & ~zero)            # "active" store-day sales

        self.daily = self.SD.sum(axis=1, min_count=1)     # chain total (NaN on Dec 25)
        self.core = self.daily.copy()
        self.core[(self.core.index.month == 1) & (self.core.index.day == 1)] = np.nan   # Jan-1 = closure

        ma28 = self.core.rolling(28, center=True, min_periods=21).mean()
        r = (self.core / ma28).dropna()
        di = r.groupby(r.index.dayofweek).mean()
        self.dow_idx = di / di.mean()

        self.T = None
        if self.trans is not None:
            self.T = (self.trans.pivot(index="date", columns="store_nbr", values="transactions")
                      .reindex(index=self.cal, columns=self.SD.columns))
        self._cache: dict = {}

    # ----- cached heavy objects ---------------------------------------- #
    def _decomp(self):
        if "decomp" not in self._cache:
            y = np.log(self.core.interpolate(limit_direction="both"))
            tr, se, re_ = decompose(y)
            self._cache["decomp"] = dict(y=y, trend=tr, seasonal=se, resid=re_)
        return self._cache["decomp"]

    def _panel(self):
        """date x series matrices (calendar-complete). Needs the complete store x family grid."""
        if "panel" in self._cache:
            return self._cache["panel"]
        cols = ["date", "store_nbr", "family", "sales", "use_for_training", "zero_sales_store_day"]
        tt = self.train[cols].sort_values(["date", "store_nbr", "family"], kind="stable")
        ns = self.n_series
        if len(tt) % ns:
            raise ValueError("Incomplete store x family grid; cannot build the series panel.")
        nd = len(tt) // ns
        st = tt["store_nbr"].to_numpy().reshape(nd, ns)
        if not (st == st[0]).all():
            raise ValueError("Series order differs between days; cannot build the series panel.")
        dates = pd.DatetimeIndex(tt["date"].to_numpy()[::ns])
        cidx = pd.MultiIndex.from_arrays([st[0], tt["family"].to_numpy()[:ns]], names=["store_nbr", "family"])
        P = pd.DataFrame(tt["sales"].to_numpy(float).reshape(nd, ns), index=dates, columns=cidx).reindex(self.cal)
        USE = pd.DataFrame(tt["use_for_training"].to_numpy(bool).reshape(nd, ns), index=dates, columns=cidx)
        USE = USE.reindex(self.cal, fill_value=False)
        ZER = pd.DataFrame(tt["zero_sales_store_day"].to_numpy(bool).reshape(nd, ns), index=dates, columns=cidx)
        ZER = ZER.reindex(self.cal, fill_value=False)
        self._cache["panel"] = dict(P=P, USE=USE, ACT=USE & ~ZER)
        return self._cache["panel"]

    # ------------------------------------------------------------------ #
    # Runner
    # ------------------------------------------------------------------ #
    def run(self, name, strict=False):
        if name in self.files:
            return
        try:
            figs = getattr(self, f"sec_{name}")() or []
        except Exception as e:  # keep the pipeline alive, record the failure
            if strict:
                raise
            traceback.print_exc()
            self._ins(name, f"Section failed: {type(e).__name__}: {e}", level="error")
            self.files[name] = []
            plt.close("all")
            return
        paths = []
        for fname, fig in figs:
            p = self.fig_dir / f"{name}__{fname}.png"
            fig.savefig(p, dpi=130, bbox_inches="tight")
            plt.close(fig)
            paths.append(str(p))
        self.files[name] = paths

    def run_all(self, sections=None, strict=False):
        for s in sections or SECTIONS:
            print(f"[eda] {SECTIONS.get(s, s)} ...", flush=True)
            self.run(s, strict=strict)

    def show(self, name, strict=True):
        """Notebook helper: run a section, display its figures and print its findings."""
        from IPython.display import Image, Markdown, display
        self.run(name, strict=strict)
        for p in self.files[name]:
            display(Image(filename=p))
        lines = [f"- {'**WARNING** ' if i['level'] == 'warn' else ''}{i['text']}"
                 for i in self.insights if i["section"] == name]
        if lines:
            display(Markdown("**Reading**\n\n" + "\n".join(lines)))

    # ================================================================== #
    # 1. OVERVIEW
    # ================================================================== #
    def sec_overview(self):
        t = self.train
        n = len(t)
        trading_zero = (t["sales"] == 0) & ~t["is_pre_opening"] & ~t["zero_sales_store_day"]
        comp = pd.Series({
            "Pre-opening\n(structural)": int(t["is_pre_opening"].sum()),
            "Closed / outage\nstore-day": int(t["zero_sales_store_day"].sum()),
            "Zero on a\ntrading day": int(trading_zero.sum()),
            "Positive sales": int((t["sales"] > 0).sum()),
        })
        zero_pct = float((t["sales"] == 0).mean())
        true_zero = float(trading_zero.mean())
        promo_start = t.loc[t["promo_data_available"], "date"].min()

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        colors = [C_GREY, C_BAD, C_ACC, C_MAIN]
        ax[0].bar(comp.index, comp.values / n * 100, color=colors)
        for i, v in enumerate(comp.values):
            ax[0].text(i, v / n * 100 + 0.8, f"{v / n * 100:.1f}%", ha="center", fontsize=10)
        ax[0].set_ylabel("% of train rows")
        ax[0].set_title(f"{zero_pct:.0%} of rows are zero, but only {true_zero:.0%} are real zero-demand")
        pos = np.log1p(t.loc[t["sales"] > 0, "sales"].sample(min(400_000, int((t["sales"] > 0).sum())), random_state=0))
        ax[1].hist(pos, bins=70, color=C_MAIN)
        ax[1].set_xlabel("log1p(sales)  (positive sales only)")
        ax[1].set_title("Distribution of positive sales on a log1p scale")
        fig1 = fig

        M = self.SDa.resample("MS").sum(min_count=1)
        fig, ax = plt.subplots(figsize=(14, 7.5))
        sns.heatmap(np.log10(M.T.astype(float)), cmap="viridis", cbar_kws={"label": "log10 monthly sales"},
                    mask=M.T.isna(), ax=ax, xticklabels=False)
        ticks = list(range(0, len(M), 6))
        ax.set_xticks([i + 0.5 for i in ticks])
        ax.set_xticklabels([M.index[i].strftime("%Y-%m") for i in ticks], rotation=45, ha="right")
        ax.set_yticklabels(M.columns, rotation=0, fontsize=7)
        ax.set_ylabel("store_nbr")
        ax.set_title("Store activity timeline: white = not trading (pre-opening or closed whole month)")
        fig2 = fig

        late = int((self.SDa.apply(lambda c: c.first_valid_index()) > self.cal[0] + pd.Timedelta(days=30)).sum())
        self.findings["overview"] = dict(
            train_rows=n, test_rows=0 if self.test is None else len(self.test),
            date_min=str(self.cal[0].date()), date_max=str(self.cal[-1].date()),
            n_stores=int(self.n_stores), n_families=int(t["family"].nunique()), n_series=int(self.n_series),
            zero_pct=zero_pct, structural_pct=float(comp.iloc[0] / n), outage_pct=float(comp.iloc[1] / n),
            true_zero_pct=true_zero, late_opening_stores=late, promo_start=str(promo_start.date()),
        )
        self._ins("overview",
                  f"{n:,} rows = {self.n_stores} stores x {t['family'].nunique()} families "
                  f"({self.n_series:,} series) from {self.cal[0].date()} to {self.cal[-1].date()}.")
        self._ins("overview",
                  f"{zero_pct:.1%} of rows are zero, but {comp.iloc[0] / n:.1%} are pre-opening and "
                  f"{comp.iloc[1] / n:.1%} are closed store-days. Only {true_zero:.1%} are genuine zero-demand "
                  f"on a trading day. Mixing them would bias every average and every model.", key=True)
        self._ins("overview", f"{late} stores opened >30 days after the data starts - the network grew during the "
                              f"period, so raw totals mix organic growth with expansion.")
        return [("composition", fig1), ("store_timeline", fig2)]

    # ================================================================== #
    # 2. TREND
    # ================================================================== #
    def sec_trend(self):
        d = self.daily
        ma7, ma28 = d.rolling(7, min_periods=4).mean(), d.rolling(28, min_periods=21).mean()
        ma365 = d.rolling(365, min_periods=180).mean()
        n_act = self.SDa.notna().sum(axis=1)

        fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
        ax[0].plot(d.index, d, color=C_GREY, lw=0.6, alpha=0.6, label="daily")
        ax[0].plot(ma28.index, ma28, color=C_MAIN, lw=1.6, label="28-day mean")
        ax[0].plot(ma365.index, ma365, color=C_BAD, lw=2, label="365-day mean")
        ax[0].set_ylabel("chain sales / day")
        ax[0].legend(loc="upper left")
        ax[1].fill_between(n_act.index, n_act, step="mid", color=C_ACC, alpha=0.6)
        ax[1].set_ylabel("trading stores")
        fig1 = fig

        # like-for-like stores (trading from the beginning)
        first = self.SDa.apply(lambda c: c.first_valid_index())
        lfl = first.index[first <= self.cal[0] + pd.Timedelta(days=31)]
        sd_lfl = self.SD[lfl].sum(axis=1, min_count=1)
        last = self.cal[-1]
        ytd = (self.cal.month < last.month) | ((self.cal.month == last.month) & (self.cal.day <= last.day))
        all_y = d[ytd].groupby(self.cal[ytd].year).sum()
        lfl_y = sd_lfl[ytd].groupby(self.cal[ytd].year).sum()
        g_all, g_lfl = all_y.pct_change(), lfl_y.pct_change()

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
        x = np.arange(len(all_y))
        ax[0].bar(x - 0.2, all_y / 1e6, 0.4, color=C_MAIN, label=f"All stores (Jan 1 - {last:%b %d})")
        ax[0].bar(x + 0.2, lfl_y / 1e6, 0.4, color=C_ACC, label=f"Like-for-like ({len(lfl)} stores)")
        for i, y in enumerate(all_y.index):
            if i:
                ax[0].text(i - 0.2, all_y.iloc[i] / 1e6, f"{g_all.iloc[i]:+.0%}", ha="center", va="bottom", fontsize=9)
                ax[0].text(i + 0.2, lfl_y.iloc[i] / 1e6, f"{g_lfl.iloc[i]:+.0%}", ha="center", va="bottom", fontsize=9)
        ax[0].set_xticks(x, all_y.index)
        ax[0].set_ylabel("sales (millions)")
        ax[0].legend()
        ax[0].set_title("Same-period sales: all stores vs like-for-like")
        yoy_all = ma28 / ma28.shift(364) - 1
        yoy_lfl = sd_lfl.rolling(28, min_periods=21).mean()
        yoy_lfl = yoy_lfl / yoy_lfl.shift(364) - 1
        ax[1].plot(yoy_all.index, yoy_all * 100, color=C_MAIN, label="All stores")
        ax[1].plot(yoy_lfl.index, yoy_lfl * 100, color=C_ACC, label="Like-for-like")
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].set_ylabel("YoY growth of 28-day mean (%)")
        ax[1].legend()
        ax[1].set_title("Year-over-year momentum")
        ax[1].tick_params(axis="x", rotation=30)
        fig2 = fig

        dc = self._decomp()
        fig, ax = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
        ax[0].plot(dc["y"], color=C_GREY, lw=0.7)
        ax[0].set_ylabel("log(sales)")
        ax[1].plot(dc["trend"], color=C_MAIN)
        ax[1].set_ylabel("trend")
        ax[2].plot(dc["seasonal"], color=C_ACC, lw=0.7)
        ax[2].set_ylabel("weekly seasonal")
        rs = dc["resid"]
        ax[3].plot(rs, color=C_GREY, lw=0.7)
        s_ = 1.4826 * np.nanmedian(np.abs(rs - np.nanmedian(rs)))
        ax[3].axhline(3.5 * s_, color=C_BAD, ls="--", lw=0.8)
        ax[3].axhline(-3.5 * s_, color=C_BAD, ls="--", lw=0.8)
        ax[3].set_ylabel("residual")
        fig.suptitle("STL decomposition of log daily sales" + ("" if STL is not None else " (fallback decomposition)"),
                     fontweight="bold")
        fig3 = fig

        var = lambda s: float(np.nanvar(s))
        Ft = max(0, 1 - var(dc["resid"]) / var(dc["trend"] + dc["resid"]))
        Fs = max(0, 1 - var(dc["resid"]) / var(dc["seasonal"] + dc["resid"]))
        ann = d.groupby(self.cal.year).agg(["sum", "count"])
        full = ann[ann["count"] >= 360]["sum"]
        cagr = (full.iloc[-1] / full.iloc[0]) ** (1 / (len(full) - 1)) - 1 if len(full) > 1 else np.nan
        lfl_cagr = np.nan
        lfl_full = sd_lfl.groupby(self.cal.year).sum()[full.index]
        if len(full) > 1:
            lfl_cagr = (lfl_full.iloc[-1] / lfl_full.iloc[0]) ** (1 / (len(full) - 1)) - 1
        last_yoy = float(g_all.iloc[-1]) if len(g_all) else np.nan
        last_lfl = float(g_lfl.iloc[-1]) if len(g_lfl) else np.nan
        self.findings["trend"] = dict(trend_strength=Ft, weekly_seasonal_strength=Fs, cagr_all=float(cagr),
                                      cagr_lfl=float(lfl_cagr), ytd_yoy_all=last_yoy, ytd_yoy_lfl=last_lfl,
                                      n_lfl_stores=int(len(lfl)),
                                      annual_totals={int(k): float(v) for k, v in full.items()})
        self._ins("trend", f"Chain sales grew {pct(cagr)} per year over {full.index[0]}-{full.index[-1]} "
                           f"(like-for-like stores: {pct(lfl_cagr)}), so roughly "
                           f"{(cagr - lfl_cagr) * 100:.1f} percentage points per year come from new stores rather than organic growth.", key=True)
        self._ins("trend", f"Latest same-period growth (Jan 1 - {last:%b %d}): all stores {pct(last_yoy)}, "
                           f"like-for-like {pct(last_lfl)}.")
        self._ins("trend", f"Trend strength = {Ft:.2f}, weekly seasonality strength = {Fs:.2f} "
                           f"(0 = none, 1 = fully deterministic). "
                           + ("Both are strong: lag/seasonal features will carry most of the signal." if min(Ft, Fs) > 0.6
                              else "At least one component is moderate: expect more noise to be left unexplained."))
        return [("daily_trend", fig1), ("growth", fig2), ("decomposition", fig3)]

    # ================================================================== #
    # 3. SEASONALITY
    # ================================================================== #
    def sec_seasonality(self):
        core = self.core
        ma28 = core.rolling(28, center=True, min_periods=21).mean()
        ma365 = core.rolling(365, center=True, min_periods=300).mean()
        r28, r365 = (core / ma28).dropna(), (core / ma365).dropna()

        st = r28.groupby(r28.index.dayofweek).agg(["mean", "std", "count"])
        base = st["mean"].mean()
        dow = st["mean"] / base
        dow_err = 1.96 * st["std"] / np.sqrt(st["count"]) / base
        mo = r365.groupby(r365.index.month).mean()
        mo = mo / mo.mean()

        dom_r = (core / ma28) / self.dow_idx.reindex(core.index.dayofweek).to_numpy()
        dom_r = dom_r[(dom_r.index.month != 12)].dropna()
        dom = dom_r.groupby(dom_r.index.day).mean()
        pay_mask = (dom_r.index.day == 15) | dom_r.index.is_month_end

        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ax[0].bar(DOW_NAMES, dow.values, yerr=dow_err.values, color=[C_ACC if i >= 5 else C_MAIN for i in range(7)],
                  capsize=3)
        ax[0].axhline(1, color="k", lw=0.8)
        ax[0].set_ylim(min(dow.min() - 0.1, 0.8), dow.max() + 0.1)
        ax[0].set_title(f"{DOW_NAMES[int(dow.idxmax())]} peak ({dow.max():.2f}x), {DOW_NAMES[int(dow.idxmin())]} low ({dow.min():.2f}x)")
        ax[0].set_ylabel("index vs 28-day mean (95% CI)")
        ax[1].bar(mo.index, mo.values, color=[C_BAD if m == 12 else C_MAIN for m in mo.index])
        ax[1].axhline(1, color="k", lw=0.8)
        ax[1].set_xticks(range(1, 13))
        ax[1].set_ylim(min(mo.min() - 0.05, 0.85), mo.max() + 0.05)
        ax[1].set_title("Month-of-year index (vs 365-day mean)")
        ax[2].bar(dom.index, dom.values, color=[C_ACC if d_ in (15, 30, 31) else C_MAIN for d_ in dom.index])
        ax[2].axhline(1, color="k", lw=0.8)
        ax[2].set_ylim(min(dom.min() - 0.05, 0.9), dom.max() + 0.05)
        ax[2].set_title("Day-of-month index (weekday-adjusted, Dec excluded)")
        fig1 = fig

        hm = r365.groupby([r365.index.dayofweek, r365.index.month]).mean().unstack()
        hm.index = DOW_NAMES
        t = self.train
        fd = t.groupby(["family", "dayofweek"], observed=True)["sales"].sum().unstack()
        top = fd.sum(axis=1).sort_values(ascending=False).head(18).index
        fd = fd.loc[top]
        fd = fd.div(fd.mean(axis=1), axis=0)
        fd.columns = DOW_NAMES
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw=dict(width_ratios=[1.2, 1]))
        sns.heatmap(hm, cmap="RdYlBu_r", center=1, annot=True, fmt=".2f", annot_kws=dict(size=8), ax=ax[0],
                    cbar_kws={"label": "sales / 365-day mean"})
        ax[0].set_title("Weekday x month profile (sales / 365-day mean)")
        ax[0].set_xlabel("month")
        sns.heatmap(fd, cmap="RdYlBu_r", center=1, annot=True, fmt=".2f", annot_kws=dict(size=8), ax=ax[1],
                    cbar_kws={"label": "share vs family average day"})
        ax[1].set_title("Weekly profile by family (top 18 by volume)")
        ax[1].set_ylabel("")
        fig2 = fig

        weekend = float(dow.iloc[5:].mean() / dow.iloc[:5].mean() - 1)
        early = float(dom.loc[1:3].mean() / dom.loc[4:27].mean() - 1)
        payday = float(dom_r[pay_mask].mean() / dom_r[~pay_mask].mean() - 1)
        dec = float(mo.loc[12] - 1)
        spread = (fd.max(axis=1) - fd.min(axis=1)).sort_values(ascending=False)
        self.findings["seasonality"] = dict(
            dow_index={DOW_NAMES[int(k)]: float(v) for k, v in dow.items()},
            peak_day=DOW_NAMES[int(dow.idxmax())], low_day=DOW_NAMES[int(dow.idxmin())],
            weekend_lift=weekend, month_start_lift=early, payday_lift=payday, december_index=float(mo.loc[12]),
            month_index={int(k): float(v) for k, v in mo.items()},
            most_weekly_family=str(spread.index[0]))
        self._ins("seasonality", f"Weekend days sell {pct(weekend)} more than weekdays; strongest day is "
                                 f"{DOW_NAMES[int(dow.idxmax())]} ({dow.max():.2f}x), weakest is "
                                 f"{DOW_NAMES[int(dow.idxmin())]} ({dow.min():.2f}x).", key=True)
        self._ins("seasonality", f"December runs {pct(dec)} above the yearly mean - the single biggest seasonal peak.")
        self._ins("seasonality", f"Days 1-3 of the month sell {pct(early)} more than days 4-27, while the 15th / "
                                 f"month-end candidates show {pct(payday)} vs other days. "
                                 + ("The 'payday on 15th/last day' hypothesis is NOT supported; the effect sits at the start of the month."
                                    if early > 0.05 and abs(payday) < early / 2 else "Check whether payday flags help in validation."))
        self._ins("seasonality", f"{spread.index[0]} has the most distinct weekly profile -> weekday interactions "
                                 "with family matter (use family x dayofweek features or per-family models).")
        return [("dow_month_dom", fig1), ("heatmaps", fig2)]

    # ================================================================== #
    # 4. FAMILIES
    # ================================================================== #
    def sec_families(self):
        t = self.train
        fam = t.groupby("family", observed=True)["sales"].sum().sort_values(ascending=False)
        share = fam / fam.sum()
        cum = share.cumsum()
        n80 = int((cum < 0.8).sum() + 1)

        fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
        ax[0].bar(range(len(fam)), share.values * 100, color=C_MAIN)
        ax[0].set_xticks(range(len(fam)), fam.index, rotation=90, fontsize=8)
        ax[0].set_ylabel("% of total sales")
        a2 = ax[0].twinx()
        a2.plot(range(len(fam)), cum.values * 100, color=C_BAD, marker="o", ms=3)
        a2.axhline(80, color=C_GREY, ls="--", lw=0.8)
        a2.set_ylim(0, 105)
        a2.grid(False)
        a2.spines["right"].set_visible(True)
        ax[0].set_title(f"Pareto: {n80} of {len(fam)} families = 80% of sales")
        top6 = list(fam.index[:6])
        ys = t.assign(fg=np.where(t["family"].isin(top6), t["family"].astype(str), "OTHER")) \
            .groupby(["year", "fg"])["sales"].sum().unstack()
        ys = ys.div(ys.sum(axis=1), axis=0)
        ys = ys[top6 + ["OTHER"]]
        ys.plot.bar(stacked=True, ax=ax[1], colormap="tab10", width=0.8)
        ax[1].set_ylabel("share of sales")
        ax[1].set_xlabel("")
        ax[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
        ax[1].set_title("Sales mix by year (top 6 families)")
        plt.setp(ax[1].get_xticklabels(), rotation=0)
        fig1 = fig

        yr = t.groupby(["family", "year"], observed=True)["sales"].sum().unstack()
        full_years = [y for y in yr.columns if t.loc[t["year"] == y, "date"].nunique() >= 360]
        y0, y1 = full_years[0], full_years[-1]
        if len(full_years) >= 3:
            y0 = full_years[1]       # skip first year (network ramp-up)
        span = y1 - y0
        cg = ((yr[y1] / yr[y0].replace(0, np.nan)) ** (1 / span) - 1).dropna().sort_values()
        chain_cg = (yr[y1].sum() / yr[y0].sum()) ** (1 / span) - 1
        act = t[t["use_for_training"] & ~t["zero_sales_store_day"]]
        zs = act.assign(z=act["sales"] == 0).groupby("family", observed=True)["z"].mean()
        pr = t[t["promo_data_available"]].assign(p=lambda d: d["onpromotion"] > 0) \
            .groupby("family", observed=True)["p"].mean()
        fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
        ax[0].barh(cg.index.astype(str), cg.values * 100, color=[C_GOOD if v > chain_cg else C_BAD for v in cg.values])
        ax[0].axvline(chain_cg * 100, color="k", ls="--", lw=1)
        ax[0].set_xlabel(f"CAGR {y0}-{y1} (%)   dashed = chain ({chain_cg:.1%})")
        ax[0].tick_params(axis="y", labelsize=8)
        ax[0].set_title("Which families grow faster / slower than the chain")
        sc = ax[1].scatter(fam.reindex(zs.index), zs * 100, c=pr.reindex(zs.index) * 100, cmap="viridis", s=70,
                           edgecolor="k", linewidth=0.4)
        ax[1].set_xscale("log")
        ax[1].set_xlabel("total sales (log)")
        ax[1].set_ylabel("% zero rows on trading days")
        plt.colorbar(sc, ax=ax[1], label="% rows on promotion")
        for f_ in zs.index:
            if zs[f_] > 0.4 or fam[f_] > fam.iloc[2]:
                ax[1].annotate(str(f_), (fam[f_], zs[f_] * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax[1].set_title("Family size vs sparsity (colour = promo frequency)")
        fig2 = fig

        self.findings["families"] = dict(
            top5={str(k): float(v) for k, v in share.head(5).items()}, n_for_80pct=n80,
            fastest=str(cg.index[-1]), fastest_cagr=float(cg.iloc[-1]), slowest=str(cg.index[0]),
            slowest_cagr=float(cg.iloc[0]), chain_cagr=float(chain_cg),
            sparse_families=[str(k) for k in zs[zs > 0.5].index], growth_window=[int(y0), int(y1)])
        self._ins("families", f"{n80} of {len(fam)} families generate 80% of sales; the top 3 "
                              f"({', '.join(map(str, fam.index[:3]))}) alone are {pct(share.head(3).sum())}. "
                              "Forecast accuracy on the big families dominates any volume-weighted metric.", key=True)
        self._ins("families", f"Fastest-growing family {cg.index[-1]} ({pct(cg.iloc[-1])} CAGR {y0}-{y1}); "
                              f"weakest {cg.index[0]} ({pct(cg.iloc[0])}) vs chain {pct(chain_cg)}.")
        if len(zs[zs > 0.5]):
            self._ins("families", f"{len(zs[zs > 0.5])} families are zero on >50% of trading days "
                                  f"({', '.join(map(str, zs[zs > 0.5].index[:5]))}...): treat as sparse/intermittent demand.", level="warn")
        return [("pareto_mix", fig1), ("growth_sparsity", fig2)]

    # ================================================================== #
    # 5. INTERMITTENCY / FORECASTABILITY
    # ================================================================== #
    def sec_intermittency(self):
        t = self.train
        last = self.cal[-1]
        ser = ["store_nbr", "family"]
        w = t.loc[(t["date"] >= last - pd.Timedelta(days=364)) & t["use_for_training"] & ~t["zero_sales_store_day"],
                  ser + ["sales"]]
        w = w.assign(pos=w["sales"].where(w["sales"] > 0))
        g = w.groupby(ser, observed=True).agg(n=("sales", "size"), nz=("pos", "count"), mu=("pos", "mean"),
                                              sd=("pos", "std"), vol=("sales", "sum")).reset_index()
        g["adi"] = g["n"] / g["nz"].replace(0, np.nan)
        g["cv2"] = ((g["sd"].fillna(0)) / g["mu"]) ** 2
        g["cls"] = np.select(
            [g["nz"] == 0, (g["adi"] < 1.32) & (g["cv2"] < 0.49), g["adi"] < 1.32, g["cv2"] < 0.49],
            ["no sales", "smooth", "erratic", "intermittent"], "lumpy")
        order = ["smooth", "erratic", "intermittent", "lumpy", "no sales"]
        cols = dict(zip(order, [C_GOOD, C_MAIN, C_ACC, C_BAD, C_GREY]))
        cnt = g["cls"].value_counts(normalize=True).reindex(order).fillna(0)
        vol = g.groupby("cls")["vol"].sum().reindex(order).fillna(0)
        vol = vol / vol.sum()

        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        gg = g[g["nz"] > 0]
        for c in order[:4]:
            s = gg[gg["cls"] == c]
            ax[0].scatter(s["adi"], s["cv2"].clip(lower=1e-3), s=10, alpha=0.5, color=cols[c], label=f"{c} ({len(s):,})")
        ax[0].axvline(1.32, color="k", lw=0.8, ls="--")
        ax[0].axhline(0.49, color="k", lw=0.8, ls="--")
        ax[0].set_xscale("log")
        ax[0].set_yscale("log")
        ax[0].set_xlabel("ADI (days per non-zero sale)")
        ax[0].set_ylabel("CV² of non-zero sales")
        ax[0].legend()
        ax[0].set_title("Syntetos-Boylan demand classification (last 365 days)")
        x = np.arange(len(order))
        ax[1].bar(x - 0.2, cnt.values * 100, 0.4, color=C_GREY, label="% of series")
        ax[1].bar(x + 0.2, vol.values * 100, 0.4, color=C_MAIN, label="% of sales volume")
        ax[1].set_xticks(x, order)
        ax[1].set_ylabel("%")
        ax[1].legend()
        ax[1].set_title("Share of series vs share of sales volume, by demand class")
        fig1 = fig

        topf = g.groupby("family", observed=True)["vol"].sum().sort_values(ascending=False).head(20).index
        mix = pd.crosstab(g["family"], g["cls"], normalize="index").reindex(columns=order).fillna(0).loc[topf[::-1]]
        fig, ax = plt.subplots(figsize=(11, 6.5))
        mix.plot.barh(stacked=True, ax=ax, color=[cols[c] for c in order], width=0.85)
        ax.set_xlabel("share of the family's series")
        ax.set_ylabel("")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        ax.set_title("Demand pattern mix by family (top 20 by volume)")
        fig2 = fig

        lastsale = t.loc[t["sales"] > 0].groupby(ser, observed=True)["date"].max()
        gap = (last - lastsale).dt.days
        dormant = int((gap >= 60).sum())
        never = int(self.n_series - len(lastsale))
        hard = float(cnt["intermittent"] + cnt["lumpy"])
        self.findings["intermittency"] = dict(
            share_series={k: float(v) for k, v in cnt.items()}, share_volume={k: float(v) for k, v in vol.items()},
            hard_series_share=hard, hard_volume_share=float(vol["intermittent"] + vol["lumpy"]),
            dormant_series_60d=dormant, never_sold_series=never)
        self._ins("intermittency", f"{pct(hard)} of series are intermittent or lumpy, yet they hold only "
                                   f"{pct(vol['intermittent'] + vol['lumpy'])} of sales volume; smooth series are "
                                   f"{pct(cnt['smooth'])} of series but {pct(vol['smooth'])} of volume.", key=True)
        if dormant or never:
            self._ins("intermittency", f"{dormant} series have not sold for 60+ days at the end of train and {never} never sold "
                                       "at all: predict 0 for them by rule instead of letting a model guess.", level="warn")
        else:
            self._ins("intermittency", "No series is dormant at the end of train (every series sold in the last 60 days).")
        return [("classification", fig1), ("by_family", fig2)]

    # ================================================================== #
    # 6. STORES
    # ================================================================== #
    def sec_stores(self):
        S = self.stores
        rec = self.SDa.iloc[-365:]
        avg = rec.mean().rename("avg_daily")
        df = S.join(avg)
        df["last365"] = rec.sum()
        order = df.sort_values("avg_daily", ascending=False)
        types = sorted(df["store_type"].unique())
        pal = dict(zip(types, sns.color_palette("Set2", len(types))))

        fig, ax = plt.subplots(2, 2, figsize=(15, 9))
        ax[0, 0].bar(order.index.astype(str), order["avg_daily"], color=[pal[x] for x in order["store_type"]])
        ax[0, 0].set_xticks(range(len(order)), order.index.astype(str), rotation=90, fontsize=7)
        ax[0, 0].set_title("Average daily sales per store (last 365 days, trading days)")
        ax[0, 0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=pal[k]) for k in types], labels=types, title="type")
        sns.boxplot(data=df, x="store_type", y="avg_daily", order=types, ax=ax[0, 1], palette=pal, fliersize=0)
        sns.stripplot(data=df, x="store_type", y="avg_daily", order=types, ax=ax[0, 1], color="k", size=3)
        ax[0, 1].set_title("Store size by store type")
        cl = df.groupby("cluster")["avg_daily"].agg(["mean", "std", "count"]).sort_index()
        ax[1, 0].bar(cl.index.astype(str), cl["mean"], yerr=cl["std"].fillna(0), color=C_MAIN, capsize=2)
        ax[1, 0].set_xlabel("cluster")
        ax[1, 0].set_title("Cluster: average +- std of store daily sales")
        st = df.groupby("state")["last365"].sum().sort_values(ascending=False)
        st = (st / st.sum()).head(10)[::-1]
        ax[1, 1].barh(st.index, st.values * 100, color=C_ACC)
        ax[1, 1].set_xlabel("% of last-365-day sales")
        ax[1, 1].set_title("Geographic concentration (top 10 states)")
        fig.tight_layout()
        fig1 = fig

        figs = [("size_type_cluster", fig1)]
        spt_med = np.nan
        if self.T is not None:
            Tr = self.T.iloc[-365:]
            ok = rec.notna() & Tr.notna()
            spt = rec.where(ok).sum() / Tr.where(ok).sum()
            trx = Tr.where(ok).mean()
            dd = pd.DataFrame({"trx": trx, "spt": spt}).join(S)
            spt_med = float(spt.median())
            fig, ax = plt.subplots(figsize=(8.5, 6))
            for k in types:
                s = dd[dd["store_type"] == k]
                ax.scatter(s["trx"], s["spt"], s=60, color=pal[k], label=k, edgecolor="k", linewidth=0.4)
            for i, r_ in dd.sort_values("spt").iloc[[0, 1, -2, -1]].iterrows():
                ax.annotate(f"#{i}", (r_["trx"], r_["spt"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
            ax.set_xlabel("avg transactions / day")
            ax.set_ylabel("sales per transaction")
            ax.legend(title="type")
            ax.set_title("Traffic vs basket value by store")
            figs.append(("basket", fig))

        sf = self.train.loc[self.train["date"] >= self.cal[-365]].groupby(["store_nbr", "family"], observed=True)["sales"] \
            .mean().unstack("family")
        shr = sf.div(sf.sum(axis=1), axis=0)
        z = ((shr - shr.mean()) / shr.std().replace(0, np.nan)).fillna(0)
        if sst is not None:
            g_ = sns.clustermap(z, cmap="vlag", center=0, vmin=-3, vmax=3, figsize=(13, 10),
                                cbar_kws={"label": "z-score of family share"}, yticklabels=True, xticklabels=True)
            g_.ax_heatmap.tick_params(axis="x", labelsize=7)
            g_.ax_heatmap.tick_params(axis="y", labelsize=6)
            g_.fig.suptitle("Store assortment fingerprint (clustered): stores with similar demand mix", y=1.0, fontweight="bold")
            figs.append(("store_family_fingerprint", g_.fig))

        grow = pd.Series(dtype=float)
        if len(self.SDa) >= 730:
            cur, prev = self.SDa.iloc[-365:], self.SDa.iloc[-730:-365]
            ok = (cur.notna().sum() >= 250) & (prev.notna().sum() >= 250)
            grow = (cur.mean()[ok] / prev.mean()[ok] - 1).sort_values()
            fig, ax = plt.subplots(figsize=(13, 4))
            ax.bar(grow.index.astype(str), grow.values * 100, color=[C_GOOD if v > 0 else C_BAD for v in grow.values])
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(range(len(grow)), grow.index.astype(str), rotation=90, fontsize=7)
            ax.set_ylabel("growth of avg daily sales (%)")
            ax.set_title("Store momentum: last 365 days vs previous 365")
            figs.append(("store_growth", fig))

        top10 = float(order["last365"].head(10).sum() / order["last365"].sum())
        type_share = (df.groupby("store_type")["last365"].sum() / df["last365"].sum()).sort_values(ascending=False)
        self.findings["stores"] = dict(
            top_store=int(order.index[0]), top_store_avg_daily=float(order["avg_daily"].iloc[0]),
            smallest_store=int(order.index[-1]), size_ratio_max_min=float(order["avg_daily"].iloc[0] / order["avg_daily"].iloc[-1]),
            top10_share=top10, type_share={str(k): float(v) for k, v in type_share.items()},
            median_sales_per_transaction=spt_med,
            declining_stores=[int(i) for i in grow[grow < 0].index] if len(grow) else [])
        self._ins("stores", f"Store #{order.index[0]} is the largest ({order['avg_daily'].iloc[0]:,.0f}/day), "
                            f"{order['avg_daily'].iloc[0] / order['avg_daily'].iloc[-1]:.0f}x the smallest; "
                            f"the top 10 stores generate {pct(top10)} of sales.", key=True)
        self._ins("stores", f"Type {type_share.index[0]} contributes {pct(type_share.iloc[0])} of sales.")
        if len(grow):
            self._ins("stores", f"{int((grow < 0).sum())} of {len(grow)} stores with full history are shrinking vs last year "
                                f"({', '.join('#' + str(i) for i in grow.index[:4])}...) - watch for level shifts.",
                      level="warn" if (grow < 0).sum() else "info")
        return figs

    # ================================================================== #
    # 7. PROMOTIONS
    # ================================================================== #
    def sec_promotions(self):
        t = self.train
        pa = t[t["promo_data_available"]]
        cov = pa.assign(p=pa["onpromotion"] > 0).groupby("date")["p"].mean()
        mean_cnt = pa.groupby("date")["onpromotion"].mean()
        share_rows = float((pa["onpromotion"] > 0).mean())

        d = pa.loc[pa["use_for_training"] & ~pa["zero_sales_store_day"],
                   ["store_nbr", "family", "date", "sales", "onpromotion", "ym"]].copy()
        d["adj"] = d["sales"] / d["date"].dt.dayofweek.map(self.dow_idx).to_numpy()
        d["promo"] = d["onpromotion"] > 0
        keys = ["store_nbr", "family", "ym"]
        g = d.groupby(keys + ["promo"], observed=True)["adj"].mean().unstack("promo").dropna()
        g = g[(g[True] > 0) & (g[False] > 0)].reset_index()
        g["lr"] = np.log(g[True] / g[False])
        g["w"] = g[False]
        wl = float(np.average(g["lr"], weights=g["w"]))
        uplift = float(np.exp(wl) - 1)
        se = float(g["lr"].std() / math.sqrt(len(g)))
        ci = (math.exp(wl - 1.96 * se) - 1, math.exp(wl + 1.96 * se) - 1)

        g["wl"] = g["lr"] * g["w"]
        fam = g.groupby("family", observed=True).agg(w=("w", "sum"), wl=("wl", "sum"), n=("lr", "size"), med=("lr", "median"))
        fam = fam[fam["n"] >= 30]
        fam["uplift"] = np.exp(fam["wl"] / fam["w"]) - 1
        fam = fam.sort_values("uplift")

        bins = [-1, 0, 1, 3, 6, 10, 20, 1e9]
        labs = ["0", "1", "2-3", "4-6", "7-10", "11-20", "21+"]
        d["bin"] = pd.cut(d["onpromotion"], bins=bins, labels=labs)
        gb = d.groupby(keys + ["bin"], observed=True)["adj"].mean().unstack("bin")
        dose = []
        for b in labs[1:]:
            s = gb[["0", b]].dropna()
            s = s[(s > 0).all(axis=1)]
            if len(s) < 50:
                continue
            lr = np.log(s[b] / s["0"])
            m = float(np.average(lr, weights=s["0"]))
            e = float(lr.std() / math.sqrt(len(lr)))
            dose.append((b, math.exp(m) - 1, math.exp(m - 1.96 * e) - 1, math.exp(m + 1.96 * e) - 1, len(s)))
        dose = pd.DataFrame(dose, columns=["bin", "uplift", "lo", "hi", "n"])

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
        ax[0].plot(cov.resample("MS").mean() * 100, color=C_MAIN, marker="o", ms=3)
        ax[0].set_ylabel("% of rows on promotion")
        ax[0].set_title("Promotion coverage over time (monthly mean)")
        ax[0].tick_params(axis="x", rotation=30)
        ax[1].hist(g["lr"].clip(-1.5, 1.5), bins=60, color=C_ACC)
        ax[1].axvline(0, color="k", lw=0.8)
        ax[1].axvline(wl, color=C_BAD, lw=1.5)
        ax[1].set_xlabel("log(promo days / non-promo days) within series-month")
        ax[1].set_title(f"Average uplift {uplift:+.0%} (95% CI {ci[0]:+.0%} to {ci[1]:+.0%})")
        if len(dose):
            ax[2].errorbar(range(len(dose)), dose["uplift"] * 100,
                           yerr=[(dose["uplift"] - dose["lo"]) * 100, (dose["hi"] - dose["uplift"]) * 100],
                           color=C_MAIN, marker="o", capsize=3)
            ax[2].set_xticks(range(len(dose)), dose["bin"])
            ax[2].axhline(0, color="k", lw=0.8)
        ax[2].set_xlabel("items on promotion in the series-day")
        ax[2].set_ylabel("sales uplift (%)")
        ax[2].set_title("Dose-response")
        fig.tight_layout()
        fig1 = fig

        fig, ax = plt.subplots(figsize=(9, 8))
        ax.barh(fam.index.astype(str), fam["uplift"] * 100, color=[C_GOOD if v > 0 else C_BAD for v in fam["uplift"]])
        ax.axvline(uplift * 100, color="k", ls="--", lw=1)
        ax.set_xlabel("sales uplift on promo days (%), weighted by baseline volume")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title("Promotion uplift by family (within store x family x month)")
        fig2 = fig

        extreme = int((pa["onpromotion"] > 200).sum())
        ex_store = pa.loc[pa["onpromotion"] > 200, "store_nbr"].value_counts()
        self.findings["promotions"] = dict(
            promo_start=str(pa["date"].min().date()), share_rows_on_promo=share_rows, overall_uplift=uplift,
            uplift_ci=[float(ci[0]), float(ci[1])], top_family=str(fam.index[-1]), top_family_uplift=float(fam["uplift"].iloc[-1]),
            bottom_family=str(fam.index[0]), bottom_family_uplift=float(fam["uplift"].iloc[0]),
            dose=dose.to_dict("records"), extreme_promo_rows=extreme,
            extreme_promo_stores=[int(i) for i in ex_store.index[:3]])
        self._ins("promotions", f"On promotion days a series sells {pct(uplift)} more than on non-promotion days of the "
                                f"same store x family x month (95% CI {pct(ci[0])} to {pct(ci[1])}), after removing weekday effects. "
                                f"{pct(share_rows)} of rows after {pa['date'].min().date()} carry a promotion.", key=True)
        self._ins("promotions", f"Strongest uplift: {fam.index[-1]} ({pct(fam['uplift'].iloc[-1])}); weakest: "
                                f"{fam.index[0]} ({pct(fam['uplift'].iloc[0])}). The effect is family-specific -> "
                                "let the model interact onpromotion with family.")
        if len(dose) >= 3:
            self._ins("promotions", "Dose-response: " + ", ".join(f"{r.bin} items -> {r.uplift:+.0%}" for r in dose.itertuples())
                      + ". Use log1p(onpromotion) rather than the raw count.")
        self._ins("promotions", "This is an association, not causality: promotions are targeted at items/days with expected "
                                "demand, so the true causal lift is probably smaller.", level="warn")
        if extreme:
            self._ins("promotions", f"{extreme:,} rows have >200 items on promotion (mostly store(s) "
                                    f"{', '.join('#' + str(i) for i in ex_store.index[:3])}) - extreme values, consider capping or clipping.", level="warn")
        return [("coverage_uplift", fig1), ("by_family", fig2)]

    # ================================================================== #
    # 8. HOLIDAYS
    # ================================================================== #
    def sec_holidays(self):
        figs = []
        idx = self.cal
        seas = ((idx.month == 12) & (idx.day >= 15)) | ((idx.month == 1) & (idx.day <= 8))
        rc = (self.core / weekday_baseline(self.core)).rename("ratio")
        f = dict()

        if self.holidays is not None:
            h = self.holidays
            h = h[(h["locale"] == "National") & ~h["transferred"]].copy()
            h["key"] = h["description"].str.replace(r"^Traslado\s+", "", regex=True)
            h.loc[h["description"].str.contains("Terremoto", na=False), "key"] = "Terremoto Manabi (Apr-2016 window)"
            m = h.merge(rc, left_on="date", right_index=True).dropna(subset=["ratio"])
            normal = rc[~rc.index.isin(h["date"]) & ~seas].dropna()

            bytype = m.groupby("type")["ratio"].agg(["mean", "count"])
            bytype.loc["Normal day"] = [normal.mean(), len(normal)]
            bytype = bytype.sort_values("mean")
            byname = m.groupby("key")["ratio"].agg(["mean", "count"])
            byname = byname[byname["count"] >= 2].assign(eff=lambda x: x["mean"] - 1)
            byname = byname.reindex(byname["eff"].abs().sort_values(ascending=False).index).head(16).sort_values("eff")

            fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw=dict(width_ratios=[1, 1.4]))
            ax[0].barh(bytype.index, (bytype["mean"] - 1) * 100,
                       color=[C_GOOD if v > 1 else C_BAD for v in bytype["mean"]])
            for i, (k, r_) in enumerate(bytype.iterrows()):
                ax[0].text((r_["mean"] - 1) * 100, i, f" n={int(r_['count'])}", va="center", fontsize=8)
            ax[0].axvline(0, color="k", lw=0.8)
            ax[0].set_xlabel("sales vs same weekday +-3 weeks (%)")
            ax[0].set_title("Chain-level effect by national record type")
            ax[1].barh(byname.index, byname["eff"] * 100, color=[C_GOOD if v > 0 else C_BAD for v in byname["eff"]])
            ax[1].axvline(0, color="k", lw=0.8)
            ax[1].set_xlabel("sales vs same weekday +-3 weeks (%)")
            ax[1].tick_params(axis="y", labelsize=8)
            ax[1].set_title("Largest named events (>= 2 occurrences)")
            fig.tight_layout()
            figs.append(("chain_events", fig))
            f["chain_by_type"] = {str(k): float(v) for k, v in bytype["mean"].items()}
            f["top_event_up"] = (str(byname.index[-1]), float(byname["eff"].iloc[-1]))
            f["top_event_down"] = (str(byname.index[0]), float(byname["eff"].iloc[0]))
            hol_eff = float(bytype["mean"].get("Holiday", np.nan) - 1)
            self._ins("holidays", f"Largest positive event: {byname.index[-1]} ({pct(byname['eff'].iloc[-1])}); largest drop: "
                                  f"{byname.index[0]} ({pct(byname['eff'].iloc[0])}) vs a normal same-weekday baseline.", key=True)
            self._ins("holidays", f"A plain national 'Holiday' day moves chain sales by {pct(hol_eff)} - "
                                  + ("small on average, so holiday impact depends on the specific event rather than the flag alone."
                                     if abs(hol_eff) < 0.05 else "a material effect."))
        else:
            self._ins("holidays", "holidays_events.csv not provided: chain-level event study skipped.", level="warn")

        flag_cols = ["date", "store_nbr", "is_holiday", "has_national_holiday", "has_regional_holiday",
                     "has_local_holiday", "holiday_moved_away"]
        if all(c in self.train.columns for c in flag_cols):
            fl = self.train[flag_cols].drop_duplicates(["date", "store_nbr"])
            RS = (self.SDa / weekday_baseline(self.SDa)).rename_axis("date").reset_index() \
                .melt(id_vars="date", var_name="store_nbr", value_name="ratio").dropna()
            RS["store_nbr"] = RS["store_nbr"].astype(fl["store_nbr"].dtype)
            m = fl.merge(RS, on=["date", "store_nbr"])
            sm = (m["date"].dt.month == 12) & (m["date"].dt.day >= 15) | (m["date"].dt.month == 1) & (m["date"].dt.day <= 8)
            m = m[~sm]
            nat, reg, loc = m["has_national_holiday"], m["has_regional_holiday"], m["has_local_holiday"]
            m["grp"] = np.select(
                [nat & m["is_holiday"], reg & ~nat, loc & ~nat & ~reg, m["holiday_moved_away"] & ~m["is_holiday"],
                 ~m["is_holiday"] & ~m["holiday_moved_away"]],
                ["National day off", "Regional day off", "Local day off", "Holiday moved away", "Normal day"], "other")
            m = m[m["grp"] != "other"]
            m["lr"] = np.log(m["ratio"].clip(0.05, 5))
            s = m.groupby("grp")["lr"].agg(["mean", "std", "count"])
            s["eff"] = np.exp(s["mean"]) - 1
            s["err"] = 1.96 * s["std"] / np.sqrt(s["count"])
            s = s.sort_values("eff")
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.barh(s.index, s["eff"] * 100, xerr=s["err"] * 100, color=[C_GOOD if v > 0 else C_BAD for v in s["eff"]], capsize=3)
            for i, (k, r_) in enumerate(s.iterrows()):
                ax.text(r_["eff"] * 100, i + 0.32, f"n={int(r_['count']):,}", fontsize=8, ha="center")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_xlabel("store sales vs own same-weekday baseline (%)")
            ax.set_title("Store-level effect by holiday scope (Dec 15 - Jan 8 excluded)")
            figs.append(("store_scope", fig))
            f["store_scope_effect"] = {str(k): float(v) for k, v in s["eff"].items()}
            self._ins("holidays", "Store-level effect vs own baseline: " +
                      ", ".join(f"{k} {v:+.1%}" for k, v in s["eff"].items()) + ".")
            if "Holiday moved away" in s.index and abs(s.loc["Holiday moved away", "eff"]) < 0.03:
                self._ins("holidays", "Days where a holiday was transferred away behave like normal days -> the "
                                      "`transferred` handling in notebook 01 is correct.")
        self.findings["holidays"] = f
        return figs

    # ================================================================== #
    # 9. OIL
    # ================================================================== #
    def sec_oil(self):
        if "dcoilwtico" not in self.train.columns:
            self._ins("oil", "dcoilwtico not available.", level="warn")
            return []
        oil = self.train.groupby("date")["dcoilwtico"].first().reindex(self.cal)
        core = self.core
        lv = pd.concat([core, oil], axis=1, keys=["s", "o"]).dropna()
        rho_lv = float(lv.corr(method="spearman").iloc[0, 1]) if sst is not None else float(lv.corr().iloc[0, 1])

        ma_s = core.rolling(28, min_periods=21).mean()
        ma_o = oil.rolling(28, min_periods=21).mean()
        yy = pd.concat([ma_s / ma_s.shift(364) - 1, ma_o / ma_o.shift(364) - 1], axis=1, keys=["s", "o"]).dropna()
        rho_yoy = float(yy.corr().iloc[0, 1])

        dt = lambda s: np.log(s) - np.log(s).rolling(91, center=True, min_periods=60).mean()
        ys, xo = dt(core.interpolate(limit_direction="both")), dt(oil.ffill().bfill())
        lags = range(-30, 91)
        ccf = pd.Series({k: ys.corr(xo.shift(k)) for k in lags})
        best = int(ccf.abs().idxmax())

        t = self.train
        mo_s = t.groupby(["ym", "family"], observed=True)["sales"].sum().unstack()
        last = self.cal[-1]
        if not last.is_month_end:
            mo_s = mo_s.iloc[:-1]
        mo_o = oil.groupby([oil.index.year * 100 + oil.index.month]).mean().reindex(mo_s.index)
        ys_m = mo_s.pct_change(12)
        yo_m = mo_o.pct_change(12)
        okm = yo_m.notna()
        fam_c = ys_m[okm].apply(lambda c: c.corr(yo_m[okm])).dropna().sort_values()

        fig, ax = plt.subplots(2, 2, figsize=(14, 9))
        a = ax[0, 0]
        a.plot(core.rolling(28, min_periods=21).mean(), color=C_MAIN)
        a.set_ylabel("sales (28d mean)", color=C_MAIN)
        a2 = a.twinx()
        a2.plot(oil, color=C_ACC, lw=1)
        a2.set_ylabel("WTI oil", color=C_ACC)
        a2.grid(False)
        a2.spines["right"].set_visible(True)
        a.set_title("Sales (28-day mean) vs WTI oil price")
        ax[0, 1].scatter(lv["o"], lv["s"], s=4, alpha=0.4, color=C_GREY)
        ax[0, 1].set_xlabel("oil")
        ax[0, 1].set_ylabel("daily sales")
        ax[0, 1].set_title(f"Levels: Spearman {rho_lv:.2f} (two trending series -> spurious)")
        ax[1, 0].bar(ccf.index, ccf.values, color=[C_BAD if k == best else C_MAIN for k in ccf.index], width=1)
        ax[1, 0].set_xlabel("lag (days): positive = oil leads sales")
        ax[1, 0].set_title(f"Detrended cross-correlation (max |r| = {ccf[best]:.2f} at lag {best})")
        if len(fam_c):
            ax[1, 1].barh(fam_c.index.astype(str), fam_c.values, color=[C_GOOD if v > 0 else C_BAD for v in fam_c.values])
            ax[1, 1].tick_params(axis="y", labelsize=6)
            ax[1, 1].set_title(f"Family YoY growth vs oil YoY change (n={int(okm.sum())} months)")
            ax[1, 1].axvline(0, color="k", lw=0.8)
        fig.tight_layout()
        self.findings["oil"] = dict(level_spearman=rho_lv, yoy_corr=rho_yoy, best_lag=best, best_lag_corr=float(ccf[best]),
                                    most_oil_sensitive=str(fam_c.index[-1]) if len(fam_c) else None,
                                    most_oil_sensitive_corr=float(fam_c.iloc[-1]) if len(fam_c) else None)
        strong = abs(ccf[best]) > 0.3
        self._ins("oil", f"Level correlation is {rho_lv:.2f} but it is mostly two opposite trends; on a YoY basis it is {rho_yoy:.2f}, "
                         f"and on detrended daily data the strongest link is only {ccf[best]:.2f} (lag {best}d).", key=True)
        self._ins("oil", "Oil is a slow macro variable, not a daily driver: " +
                         ("keep it as a low-priority feature (trees can ignore it) and check importance." if not strong
                          else "there is a measurable short-term link; test lagged oil features."))
        return [("oil_relationships", fig)]

    # ================================================================== #
    # 10. TRANSACTIONS
    # ================================================================== #
    def sec_transactions(self):
        if self.T is None:
            self._ins("transactions", "transactions.csv not provided: section skipped.", level="warn")
            return []
        SDa, T = self.SDa, self.T
        ok = SDa.notna() & T.notna() & (T > 0) & (SDa > 0)
        Ls, Lt = np.log(SDa.where(ok)), np.log(T.where(ok))
        Ls_c, Lt_c = Ls - Ls.mean(), Lt - Lt.mean()
        r0 = pooled_corr(Ls_c, Lt_c)

        ks = list(range(0, 43))
        c_trx = [pooled_corr(Ls_c, Lt_c.shift(k)) for k in ks]
        c_sal = [pooled_corr(Ls_c, Ls_c.shift(k)) for k in ks]

        spt_all = SDa.where(ok).sum(axis=1) / T.where(ok).sum(axis=1)
        spt_m = spt_all.resample("MS").mean()
        types = self.stores["store_type"]
        by_t = {}
        for k in sorted(types.unique()):
            cs = types.index[types == k]
            by_t[k] = (SDa[cs].where(ok[cs]).sum(axis=1) / T[cs].where(ok[cs]).sum(axis=1)).resample("MS").mean()

        fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
        xs = Lt_c.to_numpy().ravel()
        ys = Ls_c.to_numpy().ravel()
        mk = np.isfinite(xs) & np.isfinite(ys)
        ax[0].hexbin(xs[mk], ys[mk], gridsize=60, cmap="viridis", mincnt=1, bins="log")
        ax[0].set_xlabel("log transactions (store-demeaned)")
        ax[0].set_ylabel("log sales (store-demeaned)")
        ax[0].set_title(f"Same day: r = {r0:.2f}")
        ax[1].plot(ks, c_trx, marker="o", ms=3, color=C_MAIN, label="sales(t) vs transactions(t-k)")
        ax[1].plot(ks, c_sal, marker="s", ms=3, color=C_ACC, label="sales(t) vs sales(t-k)")
        ax[1].axvline(16, color=C_BAD, ls="--", lw=1)
        ax[1].text(16.3, min(c_trx + c_sal) + 0.02, "forecast horizon", color=C_BAD, fontsize=8)
        ax[1].set_xlabel("lag k (days)")
        ax[1].set_ylabel("within-store correlation")
        ax[1].legend()
        ax[1].set_title("What is still known at forecast time? (lags >= 16)")
        for k, s in by_t.items():
            ax[2].plot(s, label=k, lw=1.2)
        ax[2].plot(spt_m, color="k", lw=2, label="chain")
        ax[2].legend(ncol=3, fontsize=8)
        ax[2].set_title("Sales per transaction (basket value) over time")
        fig.tight_layout()

        usable = [(k, c_trx[k]) for k in ks if k >= 16]
        kbest = max(usable, key=lambda x: x[1])
        spt_g = float(spt_m.iloc[-1] / spt_m.iloc[max(0, len(spt_m) - 13)] - 1) if len(spt_m) > 13 else np.nan
        self.findings["transactions"] = dict(same_day_corr=r0, lag16_corr=float(c_trx[16]), best_lag_ge16=int(kbest[0]),
                                             best_lag_ge16_corr=float(kbest[1]), sales_lag16_corr=float(c_sal[16]),
                                             basket_yoy=spt_g)
        self._ins("transactions", f"Same-day transactions explain sales very well (within-store r = {r0:.2f}) - but they are NOT known "
                                  f"for the test period. At lag 16 the correlation falls to {c_trx[16]:.2f}; the best usable lag "
                                  f"(>=16) is {kbest[0]} days (r = {kbest[1]:.2f}).", key=True)
        self._ins("transactions", f"Lags that are multiples of 7 beat the others (weekly pattern): use lag 21/28/35 rather than 16-20. "
                                  f"Sales' own lag-16 correlation is {c_sal[16]:.2f}, so transaction lags add information only if they beat that.")
        self._ins("transactions", f"Basket value (sales per transaction) changed {pct(spt_g)} over the last 12 months: part of "
                                  "growth is basket size/prices, not traffic.")
        return [("transactions", fig)]

    # ================================================================== #
    # 11. LAGS / ACF
    # ================================================================== #
    def sec_lags(self):
        dc = self._decomp()
        x = (dc["y"] - dc["trend"]).to_numpy()
        a = acf(x, 60)
        a364 = float(acf(x, 364)[364]) if len(x) > 500 else np.nan

        pan = self._panel()
        Z = np.log1p(pan["P"].where(pan["ACT"]))
        Z = Z - Z.mean()
        lag_list = [7, 14, 16, 21, 28, 35, 42, 56, 91, 182, 364]
        lag_list = [k for k in lag_list if k < len(Z) - 100]
        rl = pd.Series({k: pooled_corr(Z, Z.shift(k)) for k in lag_list})

        fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
        ax[0].bar(range(61), a, color=[C_BAD if k % 7 == 0 and k else C_MAIN for k in range(61)])
        ax[0].axhline(2 / np.sqrt(len(x)), color="k", ls="--", lw=0.8)
        ax[0].axhline(-2 / np.sqrt(len(x)), color="k", ls="--", lw=0.8)
        ax[0].set_xlabel("lag (days)")
        ax[0].set_title(f"ACF of chain sales (trend removed): weekly spikes; lag 364 = {a364:.2f}")
        cols = [C_GREY if k < 16 else C_MAIN for k in rl.index]
        ax[1].bar(rl.index.astype(str), rl.values, color=cols)
        for i, v in enumerate(rl.values):
            ax[1].text(i, v + 0.005, f"{v:.2f}", ha="center", fontsize=8)
        ax[1].set_ylim(max(0, rl.min() - 0.1), min(1, rl.max() + 0.06))
        ax[1].set_xlabel("lag k (days); grey = not usable for a 16-day horizon")
        ax[1].set_ylabel("pooled within-series correlation of log1p(sales)")
        ax[1].set_title("Series-level lag correlation")
        fig.tight_layout()

        usable = rl[rl.index >= 16]
        best = int(usable.idxmax())
        self.findings["lags"] = dict(acf_lag7=float(a[7]), acf_lag14=float(a[14]), acf_lag364=a364,
                                     series_lag_corr={int(k): float(v) for k, v in rl.items()},
                                     best_usable_lag=best, best_usable_lag_corr=float(usable.max()))
        self._ins("lags", f"Chain sales are strongly weekly (ACF lag 7 = {a[7]:.2f}, lag 14 = {a[14]:.2f}). "
                          f"Across series the best lag usable at a 16-day horizon is {best} days (r = {usable.max():.2f}); "
                          f"same-weekday-last-year (364) gives {rl.get(364, np.nan):.2f}.", key=True)
        self._ins("lags", "Build features from lags 21/28/35/42 + rolling means shifted by >= 16 days, and add lag 364 "
                          "if the validation score improves (it costs one year of history).")
        return [("acf_lags", fig)]

    # ================================================================== #
    # 12. BASELINES
    # ================================================================== #
    def sec_baselines(self):
        pan = self._panel()
        P, USE, ACT = pan["P"], pan["USE"], pan["ACT"]
        n = 16
        win, cutoff = self.cal[-n:], self.cal[-n - 1]
        H = P.where(ACT)
        actual = P.loc[win].where(USE.loc[win])

        def tile(v):
            return pd.DataFrame(np.tile(np.asarray(v, float), (n, 1)), index=win, columns=P.columns)

        hist = H.loc[:cutoff]
        last7, last28 = hist.iloc[-7:].mean(), hist.iloc[-28:].mean()
        preds = {"Flat: last 7-day mean": tile(last7), "Flat: last 28-day mean": tile(last28)}
        rows = []
        for d in win:
            k0 = math.ceil((d - cutoff).days / 7)
            arr = np.stack([H.loc[d - pd.Timedelta(days=7 * (k0 + i))].to_numpy(float) for i in range(4)])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rows.append(np.nanmean(arr, axis=0))
        preds["Same weekday, last 4 weeks"] = pd.DataFrame(np.array(rows), index=win, columns=P.columns)
        preds["Level x weekday index"] = tile(last28) * self.dow_idx.reindex(win.dayofweek).to_numpy()[:, None]
        if len(self.cal) > 400:
            preds["Seasonal naive (t-364)"] = pd.DataFrame(
                np.array([H.loc[d - pd.Timedelta(days=364)].to_numpy(float) for d in win]), index=win, columns=P.columns)

        res, per_fam = {}, {}
        for k, pr in preds.items():
            pr = pr.fillna(0).clip(lower=0)
            err = (np.log1p(pr) - np.log1p(actual)) ** 2
            res[k] = float(np.sqrt(np.nanmean(err.to_numpy())))
            sse, cn = err.sum(), err.notna().sum()
            per_fam[k] = (sse.groupby(level="family").sum() / cn.groupby(level="family").sum()) ** 0.5
        tot = actual.sum(axis=1)
        wape = {k: float(abs(pr.fillna(0).sum(axis=1) - tot).sum() / tot.sum()) for k, pr in preds.items()}
        res = pd.Series(res).sort_values()
        best = res.index[0]

        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        ax[0].barh(res.index[::-1], res.values[::-1], color=[C_GOOD if k == best else C_MAIN for k in res.index[::-1]])
        for i, v in enumerate(res.values[::-1]):
            ax[0].text(v, i, f" {v:.3f}", va="center", fontsize=9)
        ax[0].set_xlabel("RMSLE on the last 16 days of train")
        ax[0].set_title("Baselines: your model must beat this")
        pf = per_fam[best].sort_values()
        ax[1].barh(pf.index.astype(str), pf.values, color=C_ACC)
        ax[1].tick_params(axis="y", labelsize=7)
        ax[1].set_xlabel(f"RMSLE ({best})")
        ax[1].set_title("Where the best baseline fails (by family)")
        ax[2].plot(win, tot / 1e6, color="k", marker="o", label="actual")
        ax[2].plot(win, preds[best].fillna(0).sum(axis=1) / 1e6, color=C_GOOD, marker="s", label=best)
        ax[2].legend(fontsize=8)
        ax[2].set_ylabel("chain sales (M)")
        ax[2].set_xticks(win[::3])
        ax[2].set_xticklabels([d.strftime("%m-%d") for d in win[::3]])
        ax[2].set_title(f"Aggregate fit (WAPE {wape[best]:.1%})")
        fig.tight_layout()

        self.findings["baselines"] = dict(window=[str(win[0].date()), str(win[-1].date())], rmsle=res.to_dict(),
                                          best=best, best_rmsle=float(res.iloc[0]), best_wape=wape[best],
                                          worst_family=str(pf.index[-1]), worst_family_rmsle=float(pf.iloc[-1]))
        self._ins("baselines", f"On the last 16 days of train ({win[0].date()} to {win[-1].date()}) the best naive method is "
                               f"'{best}' with RMSLE {res.iloc[0]:.3f} (worst: {res.iloc[-1]:.3f}). Any ML model that does not beat "
                               "this on the same window adds no value.", key=True)
        self._ins("baselines", f"The hardest family for baselines is {pf.index[-1]} (RMSLE {pf.iloc[-1]:.2f}): "
                               "usually sparse/intermittent demand where RMSLE is driven by zeros.")
        return [("baselines", fig)]

    # ================================================================== #
    # 13. ANOMALIES
    # ================================================================== #
    def sec_anomalies(self):
        dc = self._decomp()
        rs = dc["resid"]
        z = (rs - np.nanmedian(rs)) / (1.4826 * np.nanmedian(np.abs(rs - np.nanmedian(rs))))
        z = z.where(self.core.notna())
        top = z.abs().sort_values(ascending=False).head(12).index.sort_values()
        names = {}
        if self.holidays is not None:
            hh = self.holidays[~self.holidays["transferred"]]
            for dte in top:
                nm = hh.loc[hh["date"] == dte, "description"].drop_duplicates().head(2).tolist()
                names[dte] = "; ".join(nm)
        exp_ = np.exp(dc["trend"] + dc["seasonal"])
        tab = pd.DataFrame({"actual": self.core.loc[top], "expected": exp_.loc[top], "z": z.loc[top]})
        tab["delta_%"] = (tab["actual"] / tab["expected"] - 1) * 100
        tab["event"] = pd.Series(names)

        Z = self.ZERO.copy()
        jan1 = (Z.index.month == 1) & (Z.index.day == 1)
        Z.loc[jan1] = False
        runs = {c: longest_run(Z[c].to_numpy()) for c in Z.columns}
        outs = pd.DataFrame({"zero_days": Z.sum(), "longest_run": {c: v[0] for c, v in runs.items()},
                             "run_end": {c: Z.index[v[1]] if v[1] >= 0 else pd.NaT for c, v in runs.items()}})
        outs = outs[outs["zero_days"] > 0].sort_values("zero_days", ascending=False)
        outs["run_start"] = outs["run_end"] - pd.to_timedelta(outs["longest_run"] - 1, unit="D")
        long_out = outs[outs["longest_run"] >= 7]

        fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
        ax[0].plot(z.index, z, color=C_GREY, lw=0.6)
        ax[0].axhline(3.5, color=C_BAD, ls="--", lw=0.8)
        ax[0].axhline(-3.5, color=C_BAD, ls="--", lw=0.8)
        ax[0].scatter(top, z.loc[top], color=C_BAD, zorder=3)
        for dte in top:
            ax[0].annotate(f"{dte:%Y-%m-%d}", (dte, z.loc[dte]), fontsize=7, xytext=(2, 4), textcoords="offset points", rotation=45)
        ax[0].set_ylabel("robust z-score of STL residual")
        ax[0].set_title("Chain-level anomalous days (Jan 1 / Dec 25 are handled separately)")
        o = outs.head(15)[::-1]
        ax[1].barh(o.index.astype(str), o["zero_days"], color=[C_BAD if r >= 7 else C_ACC for r in o["longest_run"]])
        ax[1].set_xlabel("zero-sales days after opening (excl. Jan 1)")
        ax[1].set_ylabel("store")
        ax[1].set_title("Closure/outage days by store (red = run of 7+ days)")
        fig.tight_layout()

        self.findings["anomalies"] = dict(
            n_anomalous_days=int((z.abs() > 3.5).sum()),
            top_days=[dict(date=str(i.date()), delta_pct=float(r["delta_%"]), event=r["event"] if isinstance(r["event"], str) else "")
                      for i, r in tab.sort_values("z", key=abs, ascending=False).head(6).iterrows()],
            stores_with_outages=int(len(outs)), stores_with_long_outage=[int(i) for i in long_out.index],
            longest_outage=dict(store=int(outs["longest_run"].idxmax()), days=int(outs["longest_run"].max())) if len(outs) else None)
        n_an = int((z.abs() > 3.5).sum())
        self._ins("anomalies", f"{n_an} days deviate by more than 3.5 robust sigma from the expected level; the most extreme are "
                               + ", ".join(f"{i:%Y-%m-%d} ({r['delta_%']:+.0f}%)" for i, r in tab.sort_values('z', key=abs, ascending=False).head(4).iterrows())
                               + ". Review them against known events before deciding to clip or flag.", key=True)
        if len(long_out):
            self._ins("anomalies", f"{len(long_out)} store(s) had an outage of 7+ consecutive zero-sales days "
                                   f"(longest: store #{outs['longest_run'].idxmax()}, {int(outs['longest_run'].max())} days) - "
                                   "likely renovation/closure. Mask these days in the training loss rather than learning zeros.", level="warn")
        return [("anomalies", fig)]

    # ================================================================== #
    # 14. TEST PREVIEW
    # ================================================================== #
    def sec_test_preview(self):
        if self.test is None:
            return []
        te = self.test
        tdates = pd.DatetimeIndex(sorted(te["date"].unique()))
        n = len(tdates)
        last_win = self.cal[-n:]
        one_year = pd.Timedelta(days=364)
        an_last, an_test = last_win - one_year, tdates - one_year
        have = an_last.isin(self.cal).all() and an_test.isin(self.cal).all()

        factor = proj = np.nan
        if have:
            factor = self.daily.loc[last_win].sum() / self.daily.reindex(an_last).sum()
            proj = self.daily.reindex(an_test) * factor
        t = self.train
        w_last = t[t["date"].isin(last_win)]
        w_prev = t[t["date"].isin(an_test)]
        stat = lambda d: (float((d["onpromotion"] > 0).mean()) if len(d) else np.nan,
                          float(d["onpromotion"].mean()) if len(d) else np.nan)
        s_tr, s_te, s_pv = stat(w_last), stat(te), stat(w_prev)
        ks = np.nan
        if sst is not None:
            ks = float(sst.ks_2samp(te["onpromotion"].sample(min(30000, len(te)), random_state=0),
                                    w_last["onpromotion"].sample(min(30000, len(w_last)), random_state=0)).statistic)

        fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
        hist = self.daily.iloc[-90:]
        ax[0].plot(hist.index, hist / 1e6, color="k", label="actual (train)")
        if have:
            prev = self.daily.reindex(hist.index - one_year) * factor
            ax[0].plot(hist.index, prev.to_numpy() / 1e6, color=C_GREY, ls=":", label=f"same weekday last year x {factor:.3f}")
            ax[0].plot(tdates, proj.to_numpy() / 1e6, color=C_BAD, marker="o", ms=4, label="sanity projection (test window)")
        ax[0].axvspan(tdates[0], tdates[-1], color=C_ACC, alpha=0.12)
        ax[0].legend(fontsize=8)
        ax[0].set_ylabel("chain sales (M)")
        ax[0].tick_params(axis="x", rotation=30)
        ax[0].set_title("Aggregate sanity check for the final forecast")
        labs = ["train: last 16d", "TEST window", "last year same window"]
        x = np.arange(3)
        ax[1].bar(x - 0.2, [s_tr[0] * 100, s_te[0] * 100, s_pv[0] * 100], 0.4, color=C_MAIN, label="% rows on promo")
        a2 = ax[1].twinx()
        a2.bar(x + 0.2, [s_tr[1], s_te[1], s_pv[1]], 0.4, color=C_ACC, label="mean items on promo")
        a2.grid(False)
        a2.spines["right"].set_visible(True)
        ax[1].set_xticks(x, labs, fontsize=8)
        ax[1].set_ylabel("% rows on promo", color=C_MAIN)
        a2.set_ylabel("mean items on promo", color=C_ACC)
        ax[1].set_title(f"Promotion level in test (KS vs train = {ks:.2f})")
        fig.tight_layout()

        hol_days = int(te.groupby("date")["is_holiday"].mean().gt(0).sum()) if "is_holiday" in te else 0
        tot_proj = float(proj.sum()) if have else None
        self.findings["test_preview"] = dict(
            start=str(tdates[0].date()), end=str(tdates[-1].date()), n_days=int(n),
            weekday_start=DOW_NAMES[tdates[0].dayofweek], yoy_factor=float(factor) if have else None,
            projected_total=tot_proj, promo_share_test=s_te[0], promo_share_train_last=s_tr[0], promo_share_last_year=s_pv[0],
            ks_promo=ks, holiday_days_in_test=hol_days,
            projected_daily={str(d.date()): float(v) for d, v in proj.items()} if have else {})
        self._ins("test_preview", f"The test window is {n} days ({tdates[0].date()} to {tdates[-1].date()}, starts on a "
                                  f"{DOW_NAMES[tdates[0].dayofweek]}); {hol_days} day(s) carry a holiday flag in at least one store.")
        if have:
            self._ins("test_preview", f"Sanity projection: last-year same-weekday sales x YoY factor {factor:.3f} = "
                                      f"{mfmt(tot_proj)} for the whole window. The sum of your final predictions should land "
                                      "within a few percent of it - a large gap means a bug or an unexplained shift.", key=True)
        self._ins("test_preview", f"Promotion level: {pct(s_te[0])} of test rows on promo vs {pct(s_tr[0])} in the last 16 train days "
                                  f"(KS = {ks:.2f}). " + ("Distribution is stable." if not np.isfinite(ks) or ks < 0.1
                                                          else "There is a visible shift: check onpromotion handling in validation."),
                  level="info" if not np.isfinite(ks) or ks < 0.1 else "warn")
        return [("test_preview", fig)]

    # ================================================================== #
    # 15. CORRELATION
    # ================================================================== #
    def sec_correlation(self):
        t = self.train
        a = t[t["use_for_training"] & ~t["zero_sales_store_day"]]
        s = a.sample(min(400_000, len(a)), random_state=0).copy()
        s["y"] = np.log1p(s["sales"])
        grp = s.groupby(["store_nbr", "family"], observed=True)["y"]
        s["target"] = (s["y"] - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)
        s["log_promo"] = np.log1p(s["onpromotion"])
        s["is_weekend"] = s["dayofweek"] >= 5
        cand = ["log_promo", "dcoilwtico", "trx_lag_16", "trx_lag_21", "trx_lag_28", "trx_roll7_mean_lag16",
                "trx_roll28_mean_lag16", "cluster", "dayofweek", "is_weekend", "day", "month", "days_since_open",
                "is_holiday", "has_local_holiday", "is_payday_candidate", "is_month_start"]
        feats = [c for c in cand if c in s.columns]
        X = s[["target"] + feats].astype(float)
        method = "spearman" if sst is not None else "pearson"
        C = X.corr(method=method)
        tgt = C["target"].drop("target").sort_values(key=abs, ascending=False)

        fig, ax = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw=dict(width_ratios=[1, 1.15]))
        ax[0].barh(tgt.index[::-1], tgt.values[::-1], color=[C_GOOD if v > 0 else C_BAD for v in tgt.values[::-1]])
        ax[0].axvline(0, color="k", lw=0.8)
        ax[0].set_xlabel(f"{method} correlation with within-series z-score of log1p(sales)")
        ax[0].set_title("Which features move sales WITHIN a series?")
        mask = np.triu(np.ones_like(C, dtype=bool), 1)
        sns.heatmap(C, mask=mask, cmap="vlag", center=0, vmin=-1, vmax=1, annot=True, fmt=".1f",
                    annot_kws=dict(size=6), ax=ax[1], cbar_kws={"shrink": 0.7})
        ax[1].set_title("Feature correlation matrix (redundancy check)")
        ax[1].tick_params(labelsize=7)
        fig.tight_layout()

        red = [(i, j, C.loc[i, j]) for ii, i in enumerate(feats) for j in feats[ii + 1:] if abs(C.loc[i, j]) > 0.9]
        self.findings["correlation"] = dict(method=method, target_corr={k: float(v) for k, v in tgt.items()},
                                            redundant_pairs=[(i, j, float(c)) for i, j, c in red[:8]])
        self._ins("correlation", f"Within-series, the strongest linear/rank links to sales are "
                                 + ", ".join(f"{k} ({v:+.2f})" for k, v in tgt.head(4).items()) + ".", key=True)
        if red:
            self._ins("correlation", f"{len(red)} feature pairs have |corr| > 0.9 (e.g. {red[0][0]} / {red[0][1]}): "
                                     "harmless for trees, but drop duplicates for linear/NN models.")
        return [("correlation", fig)]

    # ================================================================== #
    # REPORT
    # ================================================================== #
    def modelling_implications(self):
        F = self.findings
        out = []
        out.append("**Target & loss.** Model `log1p(sales)` (or Tweedie/Poisson loss) - the metric is RMSLE-style and sales are "
                   f"heavily skewed. Exclude `is_pre_opening` rows; mask `zero_sales_store_day` rows in the loss.")
        if "seasonality" in F:
            s = F["seasonality"]
            out.append(f"**Calendar.** Add day-of-week (peak {s['peak_day']}, weekend lift {pct(s['weekend_lift'])}), month/December, "
                       f"and day-of-month 1-3 (lift {pct(s['month_start_lift'])}). Drop `is_payday_candidate` unless validation says otherwise. "
                       "Interactions family x weekday are worth testing.")
        if "lags" in F:
            l = F["lags"]
            out.append(f"**Lag features.** Use lags/rolling means that respect the 16-day horizon: best usable lag = {l['best_usable_lag']}d; "
                       "prefer multiples of 7 (21, 28, 35, 42) and rolling means shifted by >= 16. Test lag 364 for annual seasonality.")
        if "transactions" in F:
            t = F["transactions"]
            out.append(f"**Transactions.** Same-day r = {t['same_day_corr']:.2f} cannot be used; lagged versions retain r = "
                       f"{t['lag16_corr']:.2f} (lag 16). Keep `trx_lag_*` features as NaN-able inputs; compare against sales lags.")
        if "intermittency" in F:
            i = F["intermittency"]
            out.append(f"**Sparse series.** {pct(i['hard_series_share'])} of series are intermittent/lumpy (only "
                       f"{pct(i['hard_volume_share'])} of volume). "
                       + (f"Predict 0 for the {i['dormant_series_60d']} dormant series by rule; " if i['dormant_series_60d'] else "")
                       + "use one global model with store/family categoricals rather than one local model per series.")
        if "promotions" in F:
            p = F["promotions"]
            out.append(f"**Promotions.** Uplift ~{pct(p['overall_uplift'])}, family-specific and saturating. Use `log1p(onpromotion)` x family, "
                       f"restrict training signal to dates >= {p['promo_start']} (or keep `promo_data_available`), cap extreme values.")
        if "holidays" in F and F["holidays"].get("store_scope_effect"):
            out.append("**Holidays.** Use the store-level flags from notebook 01 (national/regional/local) plus named-event indicators for "
                       "the few events with large effects (Christmas window, New Year, Black Friday/Cyber Monday, Mother's Day, earthquake).")
        if "oil" in F:
            out.append(f"**Oil.** Weak short-term signal (max |r| = {abs(F['oil']['best_lag_corr']):.2f}); keep as low-priority feature.")
        if "baselines" in F:
            b = F["baselines"]
            out.append(f"**Validation.** Use time-based folds ending at the last 16-day window (and 1-2 earlier windows incl. a December one). "
                       f"Beat the naive RMSLE of {b['best_rmsle']:.3f} ('{b['best']}') and check the aggregate against the sanity projection.")
        return out

    def build_report(self):
        F = self.findings
        L = ["# Store Sales - Exploratory Data Analysis", "",
             f"_Generated automatically from `Data/Processed` - {self.cal[0].date()} to {self.cal[-1].date()}. "
             "Every number is computed from the data._", ""]
        keys = [i for i in self.insights if i["key"]]
        L += ["## Executive summary", ""] + [f"- **{SECTIONS[i['section']].split('. ', 1)[1]}:** {i['text']}" for i in keys] + [""]
        warns = [i for i in self.insights if i["level"] == "warn"]
        if warns:
            L += ["## Watch-outs", ""] + [f"- {i['text']}" for i in warns] + [""]
        L += ["## Modelling implications", ""] + [f"{n}. {t}" for n, t in enumerate(self.modelling_implications(), 1)] + [""]
        L += ["---", "", "## Detailed findings", ""]
        for s, title in SECTIONS.items():
            if s not in self.files:
                continue
            L += [f"### {title}", ""]
            for i in self.insights:
                if i["section"] == s:
                    L.append(f"- {'**Warning:** ' if i['level'] == 'warn' else ''}{i['text']}")
            L.append("")
            for p in self.files[s]:
                rel = Path(p).relative_to(self.out).as_posix()
                L += [f"![{Path(p).stem}]({rel})", ""]
        L += ["---", "", "## Method notes", "",
              "- Demand statistics use only trading rows (`use_for_training`) outside closed store-days (`zero_sales_store_day`).",
              "- Chain totals include all rows (they are real revenue); Jan 1 is excluded from seasonality baselines (closure).",
              "- Event effects are measured against the median of the same weekday 1-3 weeks before and after (removes trend and weekday).",
              "- Promotion uplift compares promo and non-promo days inside the same store x family x month after removing weekday effects; "
              "it is an association, not a causal estimate.",
              "- Same-day transactions and oil values are for understanding only; they are not available at forecast time.", ""]
        path = self.out / "EDA_report.md"
        path.write_text("\n".join(L), encoding="utf-8")
        return path

    def save_findings(self):
        def j(o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return None if not np.isfinite(o) else float(o)
            if isinstance(o, (pd.Timestamp,)):
                return str(o.date())
            return str(o)
        p = self.out / "findings.json"
        p.write_text(json.dumps(dict(findings=self.findings, insights=self.insights), indent=2, default=j), encoding="utf-8")
        return p

    def log_mlflow(self, report, findings):
        if mlflow is None:
            print("[eda] mlflow not installed - skipped")
            return

        def flat(d, pre=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    yield from flat(v, f"{pre}{k}.")
                elif isinstance(v, (int, float)) and np.isfinite(v) and not isinstance(v, bool):
                    yield f"{pre}{k}"[:240].replace(" ", "_"), float(v)
        mlflow.set_experiment("store-sales-eda")
        with mlflow.start_run(run_name="eda"):
            for k, v in flat(self.findings):
                try:
                    mlflow.log_metric(k.replace("(", "").replace(")", "").replace("/", "_"), v)
                except Exception:
                    pass
            mlflow.log_artifact(str(report))
            mlflow.log_artifact(str(findings))
            for s, paths in self.files.items():
                for p in paths:
                    mlflow.log_artifact(p, artifact_path="figures")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="Professional EDA for Store Sales forecasting")
    ap.add_argument("--root", default=None, help="project root (auto-detected if omitted)")
    ap.add_argument("--out-dir", default=None, help="default: <root>/reports")
    ap.add_argument("--sections", default="all", help=f"comma list from: {', '.join(SECTIONS)}")
    ap.add_argument("--strict", action="store_true", help="stop at the first failing section")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args(argv)

    plt.switch_backend("Agg")
    eda = EDA.from_project(a.root, a.out_dir)
    secs = list(SECTIONS) if a.sections == "all" else [s.strip() for s in a.sections.split(",")]
    eda.run_all(secs, strict=a.strict)
    report, findings = eda.build_report(), eda.save_findings()
    print(f"\n[eda] report   : {report}\n[eda] findings : {findings}")
    errs = [i for i in eda.insights if i["level"] == "error"]
    if errs:
        print("[eda] sections with errors:", ", ".join(i["section"] for i in errs))
    if not a.no_mlflow:
        eda.log_mlflow(report, findings)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
