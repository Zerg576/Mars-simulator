#!/usr/bin/env python3
"""
Симулятор межпланетных запусков Земля → Марс.
4 последовательных окна:
    1) ввод параметров;
    2) расчёт с прогресс-баром;
    3) визуализация (календарь + траектория + анимация перелёта);
       окно «Численный итог» открывается по кнопке;
    4) мини-игра Geometry Mars (ракета + астероиды + космический мусор).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    pass

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import numpy as np
import requests
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle
from matplotlib.widgets import Button, Slider


# ============================================================
# ПУТИ
# ============================================================
def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


APP_DIR = app_dir()
CACHE_PATH = APP_DIR / "horizons_cache.json"


# ============================================================
# КОНСТАНТЫ
# ============================================================
MU_SUN   = 1.32712440018e11
AU       = 149597870.7
MU_EARTH = 398600.4418
MU_MARS  = 42828.37
R_EARTH  = 6378.137
R_MARS   = 3396.19

TWO_PI   = 2.0 * math.pi
DAY_SEC  = 86400.0
J2000_JD = 2451545.0

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"


# ============================================================
# HORIZONS + ЭФЕМЕРИДЫ + ЛАМБЕРТ + DayResult
# ============================================================
class HorizonsClient:
    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.cache: dict[str, list[list[float]]] = {}
        self._load_cache()

    def _load_cache(self):
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}

    def _save_cache(self):
        try:
            self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")
        except Exception as e:
            print(f"[Horizons] Не удалось сохранить кэш: {e}")

    def fetch(self, body_id: str, start: str, stop: str,
              step: str = "1d") -> list[list[float]]:
        key = f"{body_id}_{start}_{stop}_{step}"
        if key in self.cache and len(self.cache[key]) > 5:
            print(f"[Horizons] Из кэша: {body_id}, {len(self.cache[key])} точек")
            return self.cache[key]

        print(f"[Horizons] Запрос {body_id}: {start} … {stop}, шаг {step}")
        params = {
            "format": "json",
            "COMMAND": f"'{body_id}'",
            "OBJ_DATA": "'NO'",
            "MAKE_EPHEM": "'YES'",
            "EPHEM_TYPE": "'VECTORS'",
            "CENTER": "'500@10'",
            "REF_PLANE": "'ECLIPTIC'",
            "REF_SYSTEM": "'ICRF'",
            "START_TIME": f"'{start}'",
            "STOP_TIME": f"'{stop}'",
            "STEP_SIZE": f"'{step}'",
            "VEC_TABLE": "'2'",
            "OUT_UNITS": "'KM-S'",
            "VEC_LABELS": "'NO'",
            "CSV_FORMAT": "'YES'",
        }
        r = requests.get(HORIZONS_URL, params=params, timeout=60)
        r.raise_for_status()
        text = r.json().get("result", "")
        rows = self._parse(text)
        if not rows:
            raise RuntimeError(f"Horizons не вернул данные для {body_id}")
        self.cache[key] = rows
        self._save_cache()
        return rows

    @staticmethod
    def _parse(text: str) -> list[list[float]]:
        rows: list[list[float]] = []
        inside = False
        for line in text.splitlines():
            if "$$SOE" in line:
                inside = True
                continue
            if "$$EOE" in line:
                break
            if not inside:
                continue
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")] if "," in line else line.split()
            if len(parts) < 8:
                continue
            try:
                jd = float(parts[0])
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                vx, vy, vz = float(parts[5]), float(parts[6]), float(parts[7])
            except (ValueError, IndexError):
                continue
            rows.append([jd, x, y, z, vx, vy, vz])
        return rows


@dataclass
class State:
    x: float; y: float; z: float
    vx: float; vy: float; vz: float

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    @property
    def vel(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.vz])


class Ephemeris:
    def __init__(self, earth_rows, mars_rows):
        self.earth = np.array(earth_rows, dtype=float)
        self.mars  = np.array(mars_rows,  dtype=float)

    @staticmethod
    def _interp(table: np.ndarray, jd: float) -> State:
        jds = table[:, 0]
        if jd <= jds[0]:
            row = table[0]
        elif jd >= jds[-1]:
            row = table[-1]
        else:
            idx = np.searchsorted(jds, jd)
            a, b = table[idx - 1], table[idx]
            t = (jd - a[0]) / (b[0] - a[0])
            row = a + (b - a) * t
        return State(row[1], row[2], row[3], row[4], row[5], row[6])

    def earth_at(self, jd: float) -> State:
        return self._interp(self.earth, jd)

    def mars_at(self, jd: float) -> State:
        return self._interp(self.mars, jd)


def lambert(r1, r2, dt, mu, prograde=True):
    r1n = float(np.linalg.norm(r1))
    r2n = float(np.linalg.norm(r2))
    cosd = float(np.clip(np.dot(r1, r2) / (r1n * r2n), -1.0, 1.0))
    dnu = math.acos(cosd)
    cross_z = r1[0] * r2[1] - r1[1] * r2[0]
    if prograde and cross_z < 0:
        dnu = TWO_PI - dnu
    elif not prograde and cross_z > 0:
        dnu = TWO_PI - dnu
    if abs(dnu - math.pi) < 1e-6:
        dnu += 1e-6

    A = math.sin(dnu) * math.sqrt(r1n * r2n / (1 - math.cos(dnu)))
    if not math.isfinite(A) or abs(A) < 1e-12:
        return None

    psi = 0.0
    lo, hi = -4 * math.pi ** 2, 4 * math.pi ** 2
    c2, c3 = 0.5, 1 / 6
    y = chi = dtc = 0.0

    for _ in range(60):
        if psi > 1e-6:
            sp = math.sqrt(psi)
            c2 = (1 - math.cos(sp)) / psi
            c3 = (sp - math.sin(sp)) / (psi * sp)
        elif psi < -1e-6:
            sp = math.sqrt(-psi)
            c2 = (1 - math.cosh(sp)) / psi
            c3 = (math.sinh(sp) - sp) / (-psi) ** 1.5
        else:
            c2, c3 = 0.5, 1 / 6

        y = r1n + r2n + A * (psi * c3 - 1) / math.sqrt(c2)

        if A > 0 and y < 0:
            k = 0
            while y < 0 and k < 400:
                psi += 0.05
                k += 1
                if psi > 1e-6:
                    sp = math.sqrt(psi)
                    c2 = (1 - math.cos(sp)) / psi
                    c3 = (sp - math.sin(sp)) / (psi * sp)
                else:
                    c2, c3 = 0.5, 1 / 6
                y = r1n + r2n + A * (psi * c3 - 1) / math.sqrt(c2)

        chi = math.sqrt(y / c2)
        dtc = (chi ** 3 * c3 + A * math.sqrt(y)) / math.sqrt(mu)

        if dtc <= dt:
            lo = psi
        else:
            hi = psi

        prev = psi
        psi = 0.5 * (lo + hi)
        if abs(dtc - dt) < 1e-7 * dt or abs(psi - prev) < 1e-13:
            break

    f = 1 - y / r1n
    g = A * math.sqrt(y / mu)
    if abs(g) < 1e-12:
        return None
    gd = 1 - y / r2n
    v1 = (r2 - f * r1) / g
    v2 = (gd * r2 - r1) / g
    return v1, v2


def dv_from_parking(v_inf: float, r_park: float, mu_planet: float) -> float:
    v_park = math.sqrt(mu_planet / r_park)
    return math.sqrt(v_inf ** 2 + 2 * mu_planet / r_park) - v_park


@dataclass
class DayResult:
    jd: float
    tof: float
    dv: float
    dv_dep: float
    dv_arr: float
    v_inf_dep: float
    v_inf_arr: float
    c3: float
    r1: np.ndarray
    v1: np.ndarray
    r2: np.ndarray
    v2: np.ndarray
    earth_dep: State
    mars_dep: State
    mars_arr: State
    success: bool
    reasons: dict = field(default_factory=dict)
    score: float = 0.0


def evaluate_day(eph: Ephemeris, jd: float, opts: dict):
    earth_dep = eph.earth_at(jd)
    mars_dep  = eph.mars_at(jd)
    r1 = earth_dep.pos
    best = None

    for tof in opts["tof_list"]:
        arr_jd = jd + tof
        mars_arr = eph.mars_at(arr_jd)
        r2 = mars_arr.pos
        sol = lambert(r1, r2, tof * DAY_SEC, MU_SUN, True)
        if sol is None:
            continue
        v1, v2 = sol

        v_inf_dep = float(np.linalg.norm(v1 - earth_dep.vel))
        v_inf_arr = float(np.linalg.norm(mars_arr.vel - v2))
        c3 = v_inf_dep ** 2

        dv_dep = dv_from_parking(v_inf_dep, opts["r_park_e"], MU_EARTH)
        dv_arr = dv_from_parking(v_inf_arr, opts["r_park_m"], MU_MARS)
        dv = dv_dep + dv_arr

        if best is None or dv < best.dv:
            best = DayResult(
                jd=jd, tof=tof, dv=dv,
                dv_dep=dv_dep, dv_arr=dv_arr,
                v_inf_dep=v_inf_dep, v_inf_arr=v_inf_arr, c3=c3,
                r1=r1, v1=v1, r2=r2, v2=v2,
                earth_dep=earth_dep, mars_dep=mars_dep, mars_arr=mars_arr,
                success=False,
            )

    if best is None:
        return None

    reasons = {
        "dv":  best.dv <= opts["dv_budget"],
        "tof": best.tof <= opts["tof_max"],
    }
    best.reasons = reasons
    best.success = all(reasons.values())
    best.score = max(0.0, min(1.0,
        (opts["dv_budget"] - best.dv) / (0.35 * opts["dv_budget"])))
    return best


def _fallback_ephemeris(start: str, stop: str):
    d0 = dt.date.fromisoformat(start).toordinal() + 1721424.5
    d1 = dt.date.fromisoformat(stop).toordinal() + 1721424.5
    T_E = 365.256363 * DAY_SEC
    T_M = 686.980 * DAY_SEC
    R_E = 1.00000011 * AU
    R_M = 1.523679 * AU
    L0_E = 100.46435 * math.pi / 180
    L0_M = 355.45332 * math.pi / 180
    nE = TWO_PI / T_E
    nM = TWO_PI / T_M

    earth_rows, mars_rows = [], []
    jd = d0
    while jd <= d1:
        t = (jd - 2451545.0) * DAY_SEC
        thE = L0_E + nE * t
        thM = L0_M + nM * t
        earth_rows.append([jd,
                           R_E * math.cos(thE), R_E * math.sin(thE), 0.0,
                           -R_E * nE * math.sin(thE),
                            R_E * nE * math.cos(thE), 0.0])
        mars_rows.append([jd,
                          R_M * math.cos(thM), R_M * math.sin(thM), 0.0,
                          -R_M * nM * math.sin(thM),
                           R_M * nM * math.cos(thM), 0.0])
        jd += 2.0
    return earth_rows, mars_rows


# ============================================================
# КОНФИГУРАЦИЯ И РЕЗУЛЬТАТЫ
# ============================================================
@dataclass
class SimulationConfig:
    start_year: int = 2026
    end_year: int = 2035
    dv_budget: float = 6.0
    h_park_e: float = 200.0
    h_park_m: float = 400.0
    tof_max: float = 350.0
    tof_mode: str = "auto"
    tof_fixed: float = 250.0


@dataclass
class SimulationResults:
    config: SimulationConfig
    results: dict[float, DayResult] = field(default_factory=dict)
    best_jd: float | None = None


# ============================================================
# ЭТАП 1 — ВВОД ПАРАМЕТРОВ
# ============================================================
def run_input_stage() -> SimulationConfig | None:
    cfg = SimulationConfig()
    state = {"cfg": None}

    fig = plt.figure(figsize=(10, 8), dpi=100, num="Марс · этап 1: параметры")
    fig.patch.set_facecolor("#0b1117")
    fig.canvas.manager.set_window_title("Этап 1 · Ввод параметров")

    ax_title = fig.add_axes([0.0, 0.90, 1.0, 0.08])
    ax_title.axis("off")
    ax_title.text(0.5, 0.5, "ЭТАП 1 · ВВОД ПАРАМЕТРОВ",
                  transform=ax_title.transAxes, color="#4fc3f7",
                  fontsize=14, ha="center", va="center",
                  family="monospace", weight="bold")

    specs = [
        ("dv",  "Δv budget, км/с",   4.5, 12.0, cfg.dv_budget, 0.1),
        ("he",  "h парк. Земли, км", 150, 1200, cfg.h_park_e, 10),
        ("hm",  "h парк. Марса, км", 150, 2000, cfg.h_park_m, 10),
        ("tf",  "TOF max, сут",      180, 500,  cfg.tof_max,  5),
        ("fx",  "Фиксир. TOF, сут",  120, 450,  cfg.tof_fixed,5),
        ("y0",  "Год начала",        2020, 2050, cfg.start_year, 1),
        ("y1",  "Год конца",         2025, 2060, cfg.end_year,   1),
    ]
    sliders = {}

    y = 0.78
    for key, label, lo, hi, init, step in specs:
        ax_s = fig.add_axes([0.42, y, 0.45, 0.03])
        s = Slider(ax_s, label, lo, hi, valinit=init, valstep=step,
                   color="#4fc3f7")
        s.label.set_color("#8b98a8")
        s.label.set_fontsize(9)
        s.valtext.set_color("#d8e2ec")
        sliders[key] = s
        y -= 0.09

    ax_go = fig.add_axes([0.40, 0.05, 0.22, 0.06])
    b_go = Button(ax_go, "ДАЛЕЕ →", color="#4fc3f7", hovercolor="#7ad0ff")
    b_go.label.set_color("#04121b")

    def on_go(_):
        cfg.dv_budget  = float(sliders["dv"].val)
        cfg.h_park_e   = float(sliders["he"].val)
        cfg.h_park_m   = float(sliders["hm"].val)
        cfg.tof_max    = float(sliders["tf"].val)
        cfg.tof_fixed  = float(sliders["fx"].val)
        cfg.start_year = int(sliders["y0"].val)
        cfg.end_year   = int(sliders["y1"].val)
        if cfg.end_year <= cfg.start_year:
            cfg.end_year = cfg.start_year + 1
        state["cfg"] = cfg
        plt.close(fig)

    b_go.on_clicked(on_go)
    plt.show()
    return state["cfg"]


# ============================================================
# ЭТАП 2 — РАСЧЁТ С ПРОГРЕССОМ
# ============================================================
def run_compute_stage(cfg: SimulationConfig) -> SimulationResults:
    fig = plt.figure(figsize=(9, 4), num="Марс · этап 2: расчёт")
    fig.patch.set_facecolor("#0b1117")
    fig.canvas.manager.set_window_title("Этап 2 · Расчёт")

    ax = fig.add_axes([0.08, 0.25, 0.84, 0.6])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("ЭТАП 2 · РАСЧЁТ ОКОН", color="#4fc3f7",
                 fontsize=13, family="monospace", weight="bold")

    bar_fg = ax.barh([0.6], [0.0], height=0.15, color="#4fc3f7")[0]
    status = ax.text(0.5, 0.85, "Загрузка эфемерид…",
                     ha="center", color="#8b98a8", family="monospace")
    plt.show(block=False)

    def set_progress(frac, msg):
        bar_fg.set_width(max(0.001, frac))
        status.set_text(msg)
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    client = HorizonsClient(CACHE_PATH)
    start = f"{cfg.start_year}-01-01"
    stop  = f"{cfg.end_year + 1}-01-01"

    try:
        set_progress(0.05, "Земля: запрос Horizons…")
        earth_rows = client.fetch("399", start, stop, step="2d")
        set_progress(0.15, "Марс: запрос Horizons…")
        mars_rows  = client.fetch("499", start, stop, step="2d")
    except Exception as e:
        print(f"Horizons недоступен: {e}; fallback")
        earth_rows, mars_rows = _fallback_ephemeris(start, stop)

    eph = Ephemeris(earth_rows, mars_rows)

    tof_list = ([cfg.tof_fixed] if cfg.tof_mode == "fixed"
                else [float(t) for t in range(120, 421, 20)])
    opts = {
        "dv_budget": cfg.dv_budget,
        "r_park_e": R_EARTH + cfg.h_park_e,
        "r_park_m": R_MARS  + cfg.h_park_m,
        "tof_max": cfg.tof_max,
        "tof_list": tof_list,
    }

    out = SimulationResults(config=cfg)
    total = (cfg.end_year - cfg.start_year + 1) * 366
    done = 0
    for year in range(cfg.start_year, cfg.end_year + 1):
        jd0 = dt.date(year, 1, 1).toordinal() + 1721424.5
        jd1 = dt.date(year + 1, 1, 1).toordinal() + 1721424.5
        jd = jd0
        while jd < jd1:
            r = evaluate_day(eph, jd, opts)
            if r is not None:
                out.results[jd] = r
            jd += 1.0
            done += 1
            if done % 30 == 0:
                set_progress(0.2 + 0.8 * done / total,
                             f"{year}: {len(out.results)} дат")

    successes = [r for r in out.results.values() if r.success]
    pool = successes or list(out.results.values())
    if pool:
        out.best_jd = min(pool, key=lambda r: r.dv).jd

    set_progress(1.0, f"Готово: {len(out.results)} дат. Нажмите кнопку ниже.")
    ax_ok = fig.add_axes([0.4, 0.05, 0.2, 0.08])
    b_ok = Button(ax_ok, "К ГРАФИКЕ →", color="#3cdc82")
    b_ok.label.set_color("#04121b")
    b_ok.on_clicked(lambda _: plt.close(fig))
    plt.show()
    return out


# ============================================================
# ЭТАП 3 — ВИЗУАЛИЗАЦИЯ + АНИМАЦИЯ
# «Численный итог» — по кнопке. Кнопки — крупные и активные.
# ============================================================
class MarsVisualizer:
    def __init__(self, sim_results: SimulationResults):
        self.cfg = sim_results.config
        self.results = sim_results.results
        self.start_year = self.cfg.start_year
        self.end_year = self.cfg.end_year
        self.selected_jd = sim_results.best_jd

        self.anim = None
        self.anim_running = False
        self.anim_index = 0
        self.anim_pts = None
        self.anim_frames = 160
        self.anim_interval_ms = 40
        self.play_requested = False

        self.fig = plt.figure(figsize=(15, 8.5), num="Марс · этап 3: графики")
        self.fig.canvas.manager.set_window_title(
            "Этап 3 · Симулятор межпланетных запусков")
        gs = GridSpec(2, 3, width_ratios=[2.6, 0.9, 0.9],
                      height_ratios=[2.2, 1.0],
                      hspace=0.30, wspace=0.25,
                      bottom=0.12, top=0.95, figure=self.fig)

        self.ax_sky = self.fig.add_subplot(gs[0, 0])
        self.ax_cal = self.fig.add_subplot(gs[0, 1:])

        self._setup_sky()
        self._setup_calendar()
        self._setup_info_panel()
        self._add_buttons()

        self._refresh()
        self._start_animation()

    # ---------- сцена ----------
    def _setup_sky(self):
        ax = self.ax_sky
        ax.set_aspect("equal")
        ax.set_facecolor("#060a0f")
        ax.set_xlim(-2.0 * AU, 2.0 * AU)
        ax.set_ylim(-2.0 * AU, 2.0 * AU)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#22303d")

        ax.add_patch(Circle((0, 0), 1.0 * AU, fill=False,
                            color="#5a96c8", lw=0.7, alpha=0.35))
        ax.add_patch(Circle((0, 0), 1.524 * AU, fill=False,
                            color="#dc785a", lw=0.7, alpha=0.35))
        ax.add_patch(Circle((0, 0), 0.05 * AU, color="#ffe9a8", zorder=5))
        ax.add_patch(Circle((0, 0), 0.12 * AU, color="#ffb040",
                            alpha=0.35, zorder=4))

        self.earth_dot, = ax.plot([], [], "o", color="#4fa8ff", ms=9, zorder=6)
        self.mars_dot,  = ax.plot([], [], "o", color="#e05555", ms=8, zorder=6)
        self.mars_arr_dot, = ax.plot([], [], "o", color="#e05555", ms=8,
                                     mfc="none", mec="#e05555",
                                     mew=1.6, zorder=6)
        self.traj_line, = ax.plot([], [], "--", color="#ffd24a",
                                  lw=1.6, zorder=5, alpha=0.6)
        self.traj_done, = ax.plot([], [], "-", color="#ffd24a",
                                  lw=2.2, zorder=5)
        self.sat_dot,  = ax.plot([], [], "o", color="#fffbe6", ms=8, zorder=7)

    # ---------- календарь ----------
    def _setup_calendar(self):
        ax = self.ax_cal
        ax.set_facecolor("#0b1117")
        ax.set_title("Календарь окон запуска", color="#8b98a8",
                     fontsize=10, loc="left")
        for spine in ax.spines.values():
            spine.set_color("#22303d")

        n_years = self.end_year - self.start_year + 1
        self.cal_grid = np.full((n_years, 366), -1.0)
        self.cal_im = ax.imshow(
            self.cal_grid, aspect="auto", interpolation="nearest",
            cmap=self._make_cmap(), vmin=-1.0, vmax=1.0,
            extent=[0, 366, n_years, 0],
        )
        ax.set_yticks(np.arange(n_years) + 0.5)
        ax.set_yticklabels([str(self.start_year + i)
                            for i in range(n_years)],
                           color="#8b98a8", fontsize=8)
        ax.set_xticks([1, 32, 60, 91, 121, 152,
                       182, 213, 244, 274, 305, 335])
        ax.set_xticklabels(["Янв", "Фев", "Мар", "Апр", "Май", "Июн",
                            "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"],
                           color="#8b98a8", fontsize=8)
        ax.tick_params(colors="#8b98a8", length=0)

        self.fig.canvas.mpl_connect("button_press_event",
                                    self._on_calendar_click)

    @staticmethod
    def _make_cmap():
        from matplotlib.colors import LinearSegmentedColormap
        return LinearSegmentedColormap.from_list(
            "cal", ["#161f29", "#3c1f1f", "#e05555", "#f0b429", "#3cdc82"])

    # ---------- флаги ленивого окна ----------
    def _setup_info_panel(self):
        self.fig_info = None
        self.ax_info = None
        self.info_window = None
        self._info_artists = []
        self.verdict_text = None

    # ---------- ленивое окно «Численный итог» ----------
    def _open_info_window(self):
        try:
            if self.fig_info is None or not plt.fignum_exists(self.fig_info.number):
                self._build_info_window()
            self._draw_info()
            self._raise_info_window()
            print("[Info] Окно «Численный итог» открыто/поднято.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[Info] Ошибка открытия окна: {e}")

    def _build_info_window(self):
        self.fig_info = plt.figure(figsize=(8.5, 7.0),
                                   num="Марс · численный итог")
        self.fig_info.canvas.manager.set_window_title(
            "Численный итог · Земля → Марс")
        self.fig_info.patch.set_facecolor("#121b24")

        self.ax_info = self.fig_info.add_subplot(111)
        self.ax_info.set_facecolor("#121b24")
        self.ax_info.set_xticks([]); self.ax_info.set_yticks([])
        self.ax_info.set_xlim(0, 1); self.ax_info.set_ylim(0, 1)
        for spine in self.ax_info.spines.values():
            spine.set_color("#22303d")

        self.ax_info.text(
            0.5, 0.965, "ЧИСЛЕННЫЙ ИТОГ МОДЕЛИРОВАНИЯ",
            transform=self.ax_info.transAxes,
            color="#8b98a8", fontsize=12, ha="center", va="top",
            family="monospace", weight="bold")

        self.ax_info.plot([0.05, 0.95], [0.925, 0.925],
                          color="#2b3a4a", lw=1.0,
                          transform=self.ax_info.transAxes)

        self.verdict_text = self.ax_info.text(
            0.5, 0.045, "— ОЖИДАНИЕ —",
            transform=self.ax_info.transAxes,
            color="#8b98a8", fontsize=13, ha="center", va="center",
            family="monospace", weight="bold")

        self.ax_info.plot([0.05, 0.95], [0.095, 0.095],
                          color="#2b3a4a", lw=1.0,
                          transform=self.ax_info.transAxes)

        ax_btn = self.fig_info.add_axes([0.30, 0.905, 0.40, 0.055])
        ax_btn.set_facecolor("#16212c")
        self.b_raise = Button(ax_btn, "◀ ПЕРЕЙТИ К ГРАФИКЕ",
                              color="#16212c", hovercolor="#22303d")
        self.b_raise.label.set_color("#4fc3f7")
        self.b_raise.on_clicked(lambda _: self._raise_main_window())

        self.info_window = self.ax_info.figure
        self.info_window.canvas.mpl_connect(
            "button_press_event", self._on_info_click)

    def _raise_main_window(self):
        try:
            mng = self.fig.canvas.manager
            if hasattr(mng, "window"):
                mng.window.raise_()
            self.fig.canvas.draw_idle()
        except Exception:
            pass

    def _raise_info_window(self):
        if self.info_window is None:
            return
        try:
            mng = self.info_window.canvas.manager
            if hasattr(mng, "window"):
                mng.window.raise_()
            self.info_window.canvas.draw_idle()
        except Exception:
            pass

    def _on_info_click(self, event):
        if self.ax_info is not None and event.inaxes is self.ax_info:
            self._draw_info()

    # ---------- кнопки — крупные и активные ----------
    def _add_buttons(self):
        # Нижняя панель — над нижним краем фигуры, чтобы не перекрывалась
        ax_anim = self.fig.add_axes([0.04, 0.020, 0.16, 0.055])
        ax_play = self.fig.add_axes([0.21, 0.020, 0.14, 0.055])
        ax_best = self.fig.add_axes([0.36, 0.020, 0.16, 0.055])
        ax_info = self.fig.add_axes([0.53, 0.020, 0.24, 0.055])

        self.b_anim = Button(ax_anim, "▶ АНИМАЦИЯ",
                             color="#ffd24a", hovercolor="#ffe58a")
        self.b_play = Button(ax_play, "🎮 ИГРАТЬ",
                             color="#3cdc82", hovercolor="#7af0b0")
        self.b_best = Button(ax_best, "ЛУЧШЕЕ ОКНО",
                             color="#16212c", hovercolor="#22303d")
        # Кнопка «Численный итог» — голубая, чтобы было видно, что она активна
        self.b_info = Button(ax_info, "📊 ЧИСЛЕННЫЙ ИТОГ",
                             color="#4fc3f7", hovercolor="#7ad0ff")

        self.b_anim.label.set_color("#04121b")
        self.b_play.label.set_color("#04121b")
        self.b_best.label.set_color("#d8e2ec")
        self.b_info.label.set_color("#04121b")

        self.b_anim.on_clicked(lambda _: self._toggle_animation())
        self.b_play.on_clicked(lambda _: self._launch_game())
        self.b_best.on_clicked(lambda _: (self._pick_best(), self._refresh()))
        self.b_info.on_clicked(lambda _: self._open_info_window())

    def _launch_game(self):
        self._stop_animation()
        self.play_requested = True
        plt.close(self.fig)
        if self.fig_info is not None and plt.fignum_exists(self.fig_info.number):
            plt.close(self.fig_info)

    def _pick_best(self):
        if not self.results:
            return
        successes = [r for r in self.results.values() if r.success]
        pool = successes if successes else list(self.results.values())
        best = min(pool, key=lambda r: r.dv)
        self.selected_jd = best.jd

    # ---------- анимация ----------
    def _toggle_animation(self):
        if self.anim is None or self.anim_pts is None:
            self._start_animation()
            return
        if self.anim_running:
            self.anim.event_source.stop()
            self.anim_running = False
            self.b_anim.label.set_text("▶ АНИМАЦИЯ")
        else:
            self.anim.event_source.start()
            self.anim_running = True
            self.b_anim.label.set_text("❚❚ ПАУЗА")
        self.fig.canvas.draw_idle()

    def _start_animation(self):
        self._stop_animation()

        jd = self.selected_jd
        if jd is None or jd not in self.results:
            return
        r = self.results[jd]

        pts = self._arc_points(r, n=self.anim_frames)
        self.anim_pts = pts[:, :2].copy()
        self.anim_index = 0

        self.traj_line.set_data(self.anim_pts[:, 0], self.anim_pts[:, 1])
        self.traj_done.set_data([], [])
        self.sat_dot.set_data([self.anim_pts[0, 0]], [self.anim_pts[0, 1]])

        def update(i):
            self.anim_index = i
            done = self.anim_pts[:i + 1]
            self.traj_done.set_data(done[:, 0], done[:, 1])
            self.sat_dot.set_data([self.anim_pts[i, 0]],
                                  [self.anim_pts[i, 1]])
            return self.traj_done, self.sat_dot

        self.anim = animation.FuncAnimation(
            self.fig, update,
            frames=len(self.anim_pts),
            interval=self.anim_interval_ms,
            blit=True, repeat=True,
        )
        self.anim_running = True
        self.b_anim.label.set_text("❚❚ ПАУЗА")
        self.fig.canvas.draw_idle()

    def _stop_animation(self):
        if self.anim is not None:
            try:
                self.anim.event_source.stop()
            except Exception:
                pass
            self.anim = None
        self.anim_running = False
        self.b_anim.label.set_text("▶ АНИМАЦИЯ")

    # ---------- отрисовка ----------
    def _refresh(self):
        self._draw_calendar()
        self._draw_sky_static()
        if self.ax_info is not None:
            self._draw_info()
        if self.anim_pts is None or self.anim_index == 0:
            self._start_animation()
        self.fig.canvas.draw_idle()
        if self.info_window is not None:
            self.info_window.canvas.draw_idle()

    def _draw_calendar(self):
        n_years = self.end_year - self.start_year + 1
        grid = np.full((n_years, 366), -1.0)

        for jd, r in self.results.items():
            d = dt.date.fromordinal(int(jd - 1721424.5))
            if d.year < self.start_year or d.year > self.end_year:
                continue
            yi = d.year - self.start_year
            di = (d - dt.date(d.year, 1, 1)).days
            if r.success:
                grid[yi, di] = 0.2 + 0.8 * r.score
            else:
                excess = max(0.0, (r.dv - self.cfg.dv_budget) / 2.5)
                grid[yi, di] = -min(0.9, 0.3 + 0.6 * excess)

        self.cal_im.set_data(grid)
        self.cal_im.set_clim(-1.0, 1.0)

        for ln in list(self.ax_cal.lines):
            ln.remove()
        if self.selected_jd is not None:
            d = dt.date.fromordinal(int(self.selected_jd - 1721424.5))
            if self.start_year <= d.year <= self.end_year:
                yi = d.year - self.start_year
                di = (d - dt.date(d.year, 1, 1)).days
                self.ax_cal.plot(
                    [di, di + 1, di + 1, di, di],
                    [yi, yi, yi + 1, yi + 1, yi],
                    color="white", lw=1.4)

    def _draw_sky_static(self):
        jd = self.selected_jd
        if jd is None or jd not in self.results:
            return
        r = self.results[jd]
        e = r.earth_dep.pos
        m0 = r.mars_dep.pos
        m1 = r.mars_arr.pos

        self.earth_dot.set_data([e[0]], [e[1]])
        self.mars_dot.set_data([m0[0]], [m0[1]])
        self.mars_arr_dot.set_data([m1[0]], [m1[1]])

    @staticmethod
    def _arc_points(r: DayResult, n: int = 160) -> np.ndarray:
        mu = MU_SUN
        pos = r.r1.astype(float).copy()
        vel = r.v1.astype(float).copy()
        h = (r.tof * DAY_SEC) / n
        pts = [pos.copy()]

        def acc(p):
            rr = math.sqrt(p[0] ** 2 + p[1] ** 2)
            return -mu * p / rr ** 3

        for _ in range(n):
            k1v = acc(pos); k1r = vel
            k2v = acc(pos + 0.5 * h * k1r); k2r = vel + 0.5 * h * k1v
            k3v = acc(pos + 0.5 * h * k2r); k3r = vel + 0.5 * h * k2v
            k4v = acc(pos + h * k3r);       k4r = vel + h * k3v
            pos = pos + (h / 6) * (k1r + 2 * k2r + 2 * k3r + k4r)
            vel = vel + (h / 6) * (k1v + 2 * k2v + 2 * k3v + k4v)
            pts.append(pos.copy())
        return np.array(pts)

    def _clear_info_artists(self):
        for a in self._info_artists:
            try:
                a.remove()
            except Exception:
                pass
        self._info_artists.clear()

    def _draw_info(self):
        if self.ax_info is None:
            return
        self._clear_info_artists()

        jd = self.selected_jd
        if jd is None or jd not in self.results:
            t = self.ax_info.text(
                0.5, 0.5, "Выберите дату в календаре главного окна.",
                transform=self.ax_info.transAxes,
                color="#8b98a8", fontsize=11, ha="center", va="center",
                family="monospace")
            self._info_artists.append(t)
            self.verdict_text.set_text("— ОЖИДАНИЕ —")
            self.verdict_text.set_color("#8b98a8")
            return

        r = self.results[jd]
        e_angle = math.atan2(r.earth_dep.y, r.earth_dep.x) * 180 / math.pi
        m_angle = math.atan2(r.mars_dep.y, r.mars_dep.x) * 180 / math.pi
        phase = ((m_angle - e_angle) % 360 + 360) % 360

        dep_date = dt.date.fromordinal(int(jd - 1721424.5))
        arr_date = dt.date.fromordinal(int(jd + r.tof - 1721424.5))

        rows = [
            ("СТАРТ", "Дата старта",            dep_date.isoformat(), ""),
            ("",      "Дата прибытия",          arr_date.isoformat(), ""),
            ("",      "Время полёта",           f"{r.tof:.0f}",       "сут"),
            ("",      "Фазовый угол на старте", f"{phase:.1f}",       "°"),

            ("ГЕОМЕТРИЯ ПЕРЕЛЁТА",
             "v∞ отхода",                       f"{r.v_inf_dep:.3f}", "км/с"),
            ("",      "v∞ прилёта",             f"{r.v_inf_arr:.3f}", "км/с"),
            ("",      "C3",                     f"{r.c3:.2f}",        "км²/с²"),

            ("ИМПУЛЬСЫ",
             "Δv отхода от Земли",              f"{r.dv_dep:.3f}",    "км/с"),
            ("",      "Δv торможения у Марса",  f"{r.dv_arr:.3f}",    "км/с"),
            ("",      "Суммарная Δv",           f"{r.dv:.3f}",        "км/с"),
            ("",      "Бюджет Δv",              f"{self.cfg.dv_budget:.2f}", "км/с"),
        ]

        y_top = 0.885
        y_step = 0.058
        x_label = 0.06
        x_value = 0.62
        x_unit = 0.80

        y = y_top
        for section, label, value, unit in rows:
            if section:
                t = self.ax_info.text(
                    x_label, y, section,
                    transform=self.ax_info.transAxes,
                    color="#4fc3f7", fontsize=10, ha="left", va="center",
                    family="monospace", weight="bold")
                self._info_artists.append(t)
                y -= y_step * 0.8

                ln = self.ax_info.plot(
                    [x_label, 0.94], [y + 0.005, y + 0.005],
                    color="#22303d", lw=0.8,
                    transform=self.ax_info.transAxes)[0]
                self._info_artists.append(ln)
                y -= y_step * 0.4

            t_label = self.ax_info.text(
                x_label, y, label,
                transform=self.ax_info.transAxes,
                color="#8b98a8", fontsize=10, ha="left", va="center",
                family="monospace")
            t_value = self.ax_info.text(
                x_value, y, value,
                transform=self.ax_info.transAxes,
                color="#d8e2ec", fontsize=10, ha="right", va="center",
                family="monospace", weight="bold")
            t_unit = self.ax_info.text(
                x_unit, y, unit,
                transform=self.ax_info.transAxes,
                color="#8b98a8", fontsize=9, ha="left", va="center",
                family="monospace")
            self._info_artists.extend([t_label, t_value, t_unit])
            y -= y_step

        if r.success:
            self.verdict_text.set_text("✔ ЗАПУСК ВОЗМОЖЕН")
            self.verdict_text.set_color("#3cdc82")
        else:
            reasons = []
            if not r.reasons["dv"]:
                reasons.append(
                    f"Δv превышен на {r.dv - self.cfg.dv_budget:.3f} км/с")
            if not r.reasons["tof"]:
                reasons.append(
                    f"TOF {r.tof:.0f} сут > {self.cfg.tof_max:.0f} сут")
            self.verdict_text.set_text(
                "✖ ЗАПУСК НЕВОЗМОЖЕН\n" + "; ".join(reasons))
            self.verdict_text.set_color("#e05555")

    # ---------- клик по календарю ----------
    def _on_calendar_click(self, event):
        if event.inaxes is not self.ax_cal or event.xdata is None:
            return
        xi = int(event.xdata)
        yi = int(event.ydata)
        if not (0 <= yi < (self.end_year - self.start_year + 1)):
            return
        year = self.start_year + yi
        if not (1 <= xi <= 365):
            return
        d = dt.date(year, 1, 1) + dt.timedelta(days=xi - 1)
        jd = d.toordinal() + 1721424.5
        if jd in self.results:
            self.selected_jd = jd
            self._stop_animation()
            self.anim_pts = None
            self._refresh()
            self._start_animation()

    def run(self):
        plt.show()


# ============================================================
# ЭТАП 4 — МИНИ-ИГРА «GEOMETRY MARS» (встроена)
# ============================================================
class GeometryMarsGame:
    """Раннер: ракета летит над Марсом, уклоняясь от астероидов."""

    WORLD_W = 14.0
    WORLD_H = 8.0
    GROUND_Y = 1.2
    GRAVITY = -55.0
    JUMP_VELOCITY = 16.0
    ROCKET_SIZE = 0.7
    ROCKET_X = 3.0
    ROCKET_R = 0.35

    BASE_SPEED = 6.0
    SPEED_GROWTH = 0.04

    def __init__(self):
        self.fig = plt.figure(figsize=(10, 6), dpi=100,
                              num="Марс · мини-игра Geometry Mars")
        self.fig.patch.set_facecolor("#0b1117")
        self.fig.canvas.manager.set_window_title("Geometry Mars")

        self.ax = self.fig.add_axes([0.03, 0.10, 0.94, 0.86])
        self.ax.set_facecolor("#05080c")
        self.ax.set_xlim(0, self.WORLD_W)
        self.ax.set_ylim(0, self.WORLD_H)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_color("#22303d")

        rng = np.random.default_rng(7)
        self.ax.scatter(rng.uniform(0, self.WORLD_W, 70),
                        rng.uniform(self.GROUND_Y + 0.5, self.WORLD_H, 70),
                        s=4, c="#3a4a5a", zorder=1)
        self.ax.scatter(rng.uniform(0, self.WORLD_W, 10),
                        rng.uniform(self.GROUND_Y + 0.5, self.WORLD_H, 10),
                        s=10, c="#8bb8e0", zorder=1, alpha=0.7)

        self.ax.add_patch(Circle((self.WORLD_W - 1.2, self.WORLD_H - 1.2),
                                 0.9, color="#e05555", alpha=0.20, zorder=1))

        self.ax.add_patch(mpatches.Rectangle(
            (0, 0), self.WORLD_W, self.GROUND_Y,
            facecolor="#1a2a1a", edgecolor="#3cdc82",
            lw=1.5, zorder=2))

        self._build_rocket()

        self.obstacle_patches: list = []

        self.score_text = self.ax.text(
            0.5, 0.95, "0", transform=self.ax.transAxes,
            color="#d8e2ec", fontsize=26, ha="center", va="top",
            family="monospace", weight="bold")
        self.title_text = self.ax.text(
            0.5, 0.82, "GEOMETRY MARS", transform=self.ax.transAxes,
            color="#4fc3f7", fontsize=14, ha="center", va="top",
            family="monospace", weight="bold")
        self.gameover_text = self.ax.text(
            0.5, 0.5, "", transform=self.ax.transAxes,
            color="#e05555", fontsize=16, ha="center", va="center",
            family="monospace", weight="bold", zorder=10)
        self.hint_text = self.ax.text(
            0.5, 0.03, "ПРОБЕЛ / КЛИК — прыжок.  R — рестарт.",
            transform=self.ax.transAxes,
            color="#8b98a8", fontsize=9, ha="center", va="bottom",
            family="monospace")

        self.state = "ready"
        self.rocket_y = self.GROUND_Y
        self.rocket_vy = 0.0
        self.on_ground = True

        self.obstacles: list[dict] = []
        self.score = 0
        self.best_score = 0
        self.time_since_last = 0.0
        self.dt = 0.016
        self.speed = self.BASE_SPEED

        self._anim = None
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

        # Начальная поза
        self._set_rocket_pose(self.rocket_y)

        self._start_loop()

    # ---------- построение ракеты ----------
    def _build_rocket(self):
        x0 = self.ROCKET_X
        y0 = self.GROUND_Y + self.ROCKET_SIZE / 2

        self.rocket_body = mpatches.Ellipse(
            (x0, y0), width=0.40, height=0.80,
            facecolor="#e8f1fb", edgecolor="#4fc3f7", lw=1.5, zorder=6)
        self.ax.add_patch(self.rocket_body)

        self.rocket_nose = mpatches.Polygon(
            [(x0, y0 + 0.55), (x0 - 0.16, y0 + 0.30), (x0 + 0.16, y0 + 0.30)],
            closed=True, facecolor="#e05555", edgecolor="#b03030",
            lw=1.0, zorder=7)
        self.ax.add_patch(self.rocket_nose)

        self.rocket_window = Circle(
            (x0, y0 + 0.12), 0.09,
            facecolor="#4fc3f7", edgecolor="#04121b", lw=1.0, zorder=7)
        self.ax.add_patch(self.rocket_window)

        self.rocket_fin_l = mpatches.Polygon(
            [(x0 - 0.18, y0 - 0.22), (x0 - 0.36, y0 - 0.40),
             (x0 - 0.18, y0 - 0.40)],
            closed=True, facecolor="#e05555", edgecolor="#b03030",
            lw=1.0, zorder=5)
        self.ax.add_patch(self.rocket_fin_l)

        self.rocket_fin_r = mpatches.Polygon(
            [(x0 + 0.18, y0 - 0.22), (x0 + 0.36, y0 - 0.40),
             (x0 + 0.18, y0 - 0.40)],
            closed=True, facecolor="#e05555", edgecolor="#b03030",
            lw=1.0, zorder=5)
        self.ax.add_patch(self.rocket_fin_r)

        self.rocket_flame = mpatches.Polygon(
            [(x0 - 0.12, y0 - 0.40), (x0 + 0.12, y0 - 0.40), (x0, y0 - 0.70)],
            closed=True, facecolor="#ff9a3a", edgecolor="#ffd24a",
            lw=1.0, zorder=4, alpha=0.9)
        self.ax.add_patch(self.rocket_flame)

        self.rocket_flame_inner = mpatches.Polygon(
            [(x0 - 0.06, y0 - 0.40), (x0 + 0.06, y0 - 0.40),
             (x0, y0 - 0.58)],
            closed=True, facecolor="#ffe58a", edgecolor="none",
            zorder=5, alpha=0.9)
        self.ax.add_patch(self.rocket_flame_inner)

    # ---------- пересчёт позы ракеты ----------
    def _set_rocket_pose(self, bottom_y):
        """Абсолютные координаты всех частей ракеты от нижней грани bottom_y.
        Вызывается каждый кадр — ракета и пламя двигаются вместе."""
        x0 = self.ROCKET_X
        cy = bottom_y + self.ROCKET_SIZE / 2

        self.rocket_body.center = (x0, cy)

        self.rocket_nose.set_xy(np.array([
            [x0, cy + 0.55],
            [x0 - 0.16, cy + 0.30],
            [x0 + 0.16, cy + 0.30],
        ]))

        self.rocket_window.center = (x0, cy + 0.12)

        self.rocket_fin_l.set_xy(np.array([
            [x0 - 0.18, cy - 0.22],
            [x0 - 0.36, cy - 0.40],
            [x0 - 0.18, cy - 0.40],
        ]))
        self.rocket_fin_r.set_xy(np.array([
            [x0 + 0.18, cy - 0.22],
            [x0 + 0.36, cy - 0.40],
            [x0 + 0.18, cy - 0.40],
        ]))

        flame_scale = 0.6 + 0.4 * random.random()
        base_y = cy - 0.40
        tip_y = base_y - 0.30 * flame_scale
        self.rocket_flame.set_xy(np.array([
            [x0 - 0.12, base_y],
            [x0 + 0.12, base_y],
            [x0, tip_y],
        ]))
        self.rocket_flame_inner.set_xy(np.array([
            [x0 - 0.06, base_y],
            [x0 + 0.06, base_y],
            [x0, tip_y + 0.06],
        ]))

    # ---------- управление ----------
    def _on_key(self, event):
        if event.key in (" ", "space"):
            self._jump_or_start()
        elif event.key in ("r", "R"):
            self._reset()

    def _on_click(self, event):
        if event.inaxes is self.ax:
            self._jump_or_start()

    def _jump_or_start(self):
        if self.state == "ready":
            self.state = "playing"
            self.title_text.set_text("")
        elif self.state == "playing":
            if self.on_ground:
                self.rocket_vy = self.JUMP_VELOCITY
                self.on_ground = False
        elif self.state == "gameover":
            self._reset()

    def _reset(self):
        self.state = "ready"
        self.rocket_y = self.GROUND_Y
        self.rocket_vy = 0.0
        self.on_ground = True
        self.obstacles.clear()
        for p in self.obstacle_patches:
            try:
                p.remove()
            except Exception:
                pass
        self.obstacle_patches.clear()
        self.score = 0
        self.best_score = 0
        self.time_since_last = 0.0
        self.speed = self.BASE_SPEED
        self.score_text.set_text("0")
        self.gameover_text.set_text("")
        self.title_text.set_text("GEOMETRY MARS")
        self._set_rocket_pose(self.rocket_y)

    # ---------- генерация препятствий ----------
    def _spawn_obstacle(self):
        if random.random() < 0.6:
            self.obstacles.append({
                "type": "asteroid",
                "x": self.WORLD_W + 1.0,
                "w": 0.9,
                "h": 1.1,
                "passed": False,
                "seed": random.randint(0, 10_000_000),
            })
        else:
            self.obstacles.append({
                "type": "debris",
                "x": self.WORLD_W + 1.0,
                "w": 2.0,
                "h": 0.4,
                "y": self.GROUND_Y + random.uniform(1.6, 2.6),
                "passed": False,
                "seed": random.randint(0, 10_000_000),
            })

    # ---------- физика ----------
    def _update_physics(self):
        if self.state != "playing":
            return

        self.rocket_vy += self.GRAVITY * self.dt
        self.rocket_y  += self.rocket_vy * self.dt

        landed = False
        for ob in self.obstacles:
            if ob["type"] != "debris":
                continue
            dl = ob["x"]
            dr = ob["x"] + ob["w"]
            dtop = ob["y"] + ob["h"]
            rl = self.ROCKET_X - self.ROCKET_R
            rr = self.ROCKET_X + self.ROCKET_R
            horizontally_over = (rr > dl) and (rl < dr)
            if horizontally_over and self.rocket_vy <= 0:
                if (self.rocket_y <= dtop) and (self.rocket_y >= dtop - 0.35):
                    self.rocket_y = dtop
                    self.rocket_vy = 0.0
                    self.on_ground = True
                    landed = True
                    break

        if not landed and self.rocket_y <= self.GROUND_Y:
            self.rocket_y = self.GROUND_Y
            self.rocket_vy = 0.0
            self.on_ground = True
        elif not landed:
            self.on_ground = False

        for ob in self.obstacles:
            ob["x"] -= self.speed * self.dt

        self.time_since_last += self.dt
        spawn_interval = max(0.9, 1.6 - 0.02 * self.score)
        if self.time_since_last >= spawn_interval:
            self.time_since_last = 0.0
            self._spawn_obstacle()

        self.obstacles = [ob for ob in self.obstacles
                          if ob["x"] + ob["w"] > -1.0]

        rl = self.ROCKET_X - self.ROCKET_R
        rr = self.ROCKET_X + self.ROCKET_R
        rb = self.rocket_y
        rt = self.rocket_y + self.ROCKET_SIZE

        for ob in self.obstacles:
            ol = ob["x"]
            orr = ob["x"] + ob["w"]
            overlap_x = (rr > ol) and (rl < orr)

            if ob["type"] == "asteroid":
                otop = self.GROUND_Y + ob["h"]
                if overlap_x and (rb < otop) and (rt > self.GROUND_Y):
                    self._die()
                    return
            else:
                dtop = ob["y"] + ob["h"]
                if overlap_x:
                    if rt > ob["y"] and rb < dtop:
                        if not (abs(rb - dtop) < 0.15 and self.rocket_vy <= 0):
                            self._die()
                            return

            if not ob["passed"] and orr < rl:
                ob["passed"] = True
                self.score += 1
                self.best_score = max(self.best_score, self.score)
                self.score_text.set_text(str(self.score))
                self.speed = self.BASE_SPEED + self.SPEED_GROWTH * self.score

        if self.rocket_y < -1.0:
            self._die()

    def _die(self):
        self.state = "gameover"
        self.gameover_text.set_text(
            f"GAME OVER\nсчёт: {self.score}   лучший: {self.best_score}\n"
            f"клик / пробел — заново")

    # ---------- генерация форм ----------
    def _make_asteroid_shape(self, x_left, y_bottom, w, h, seed):
        rng = np.random.default_rng(seed)
        n = 10
        angles = np.linspace(0, TWO_PI, n, endpoint=False)
        cx = x_left + w / 2
        cy = y_bottom + h / 2
        rx = w / 2
        ry = h / 2
        radii = rng.uniform(0.78, 1.0, n)
        verts = [(cx + rx * r * math.cos(a),
                  cy + ry * r * math.sin(a))
                 for a, r in zip(angles, radii)]

        patches = []
        body = mpatches.Polygon(
            verts, closed=True,
            facecolor="#5a4a3a", edgecolor="#2a2018",
            lw=1.2, zorder=5)
        patches.append(body)

        for _ in range(3):
            cr_x = cx + rng.uniform(-rx * 0.5, rx * 0.5)
            cr_y = cy + rng.uniform(-ry * 0.5, ry * 0.5)
            cr_r = rng.uniform(0.05, 0.10)
            cr = Circle((cr_x, cr_y), cr_r,
                        facecolor="#3a2e22", edgecolor="#2a2018",
                        lw=0.5, zorder=6, alpha=0.85)
            patches.append(cr)

        return patches

    def _make_debris_shape(self, x_left, y_bottom, w, h, seed):
        rng = np.random.default_rng(seed)
        patches = []

        n = 12
        angles = np.linspace(0, TWO_PI, n, endpoint=False)
        cx = x_left + w / 2
        cy = y_bottom + h / 2
        rx = w / 2
        ry = h / 2
        radii = rng.uniform(0.85, 1.0, n)
        verts = [(cx + rx * r * math.cos(a),
                  cy + ry * r * math.sin(a))
                 for a, r in zip(angles, radii)]
        body = mpatches.Polygon(
            verts, closed=True,
            facecolor="#4a4a52", edgecolor="#2a2a30",
            lw=1.2, zorder=5)
        patches.append(body)

        gl = mpatches.Rectangle(
            (x_left + 0.15, y_bottom + h * 0.55),
            w * 0.30, h * 0.20,
            facecolor="#8b9aa8", edgecolor="none",
            alpha=0.7, zorder=6)
        patches.append(gl)

        for _ in range(2):
            bx = x_left + rng.uniform(0.2, w - 0.2)
            by = y_bottom + rng.uniform(0.1, h - 0.1)
            bolt = Circle((bx, by), 0.04,
                          facecolor="#1a1a20", edgecolor="#0a0a0e",
                          lw=0.5, zorder=6)
            patches.append(bolt)

        ant = mpatches.Polygon(
            [(cx - 0.02, y_bottom + h), (cx + 0.02, y_bottom + h),
             (cx + 0.02, y_bottom + h + 0.25),
             (cx - 0.02, y_bottom + h + 0.25)],
            closed=True, facecolor="#2a2a30", edgecolor="none",
            zorder=4)
        patches.append(ant)

        return patches

    # ---------- отрисовка ----------
    def _render(self):
        self._set_rocket_pose(self.rocket_y)

        for p in self.obstacle_patches:
            try:
                p.remove()
            except Exception:
                pass
        self.obstacle_patches.clear()

        for ob in self.obstacles:
            if ob["type"] == "asteroid":
                if self.GROUND_Y + ob["h"] > self.GROUND_Y + 0.1:
                    patches = self._make_asteroid_shape(
                        ob["x"], self.GROUND_Y, ob["w"], ob["h"],
                        ob["seed"])
                    for p in patches:
                        self.ax.add_patch(p)
                    self.obstacle_patches.extend(patches)
            else:
                patches = self._make_debris_shape(
                    ob["x"], ob["y"], ob["w"], ob["h"], ob["seed"])
                for p in patches:
                    self.ax.add_patch(p)
                self.obstacle_patches.extend(patches)

    # ---------- цикл ----------
    def _tick(self, _frame):
        self._update_physics()
        self._render()

    def _start_loop(self):
        self._anim = animation.FuncAnimation(
            self.fig, self._tick, interval=int(self.dt * 1000),
            blit=False, cache_frame_data=False)
        plt.show()


# ============================================================
# ТОЧКА ВХОДА
# ============================================================
def main():
    print("Симулятор межпланетных запусков Земля → Марс")
    print("=" * 50)

    # Этап 1
    cfg = run_input_stage()
    if cfg is None:
        print("Отменено на этапе ввода.")
        return

    # Этап 2
    sim_results = run_compute_stage(cfg)
    if not sim_results.results:
        print("Нет результатов расчёта.")
        return

    # Этап 3 — графики (окно «Численный итог» — по кнопке)
    viz = MarsVisualizer(sim_results)
    viz.run()

    # Этап 4 — Geometry Mars (встроен)
    if not viz.play_requested:
        print("[Игра] Окно графиков закрыто — открываю Geometry Mars.")
    GeometryMarsGame()


if __name__ == "__main__":
    main()