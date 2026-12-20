"""
Dashboard FastHTML montata su FastAPI sotto /dashboard.

Simulazione a flusso continuo con HTMX polling.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

import httpx
from fastcore.xml import to_xml
from fasthtml.common import *
from starlette.responses import HTMLResponse

from src.analytics import load_xgb_evaluation
from src.engine.wrapper import FraudWrapper
from src.web.scenarios import (
    SCENARIO_ORDER,
    WALLS,
    build_scenario,
    lab_sentence,
    stream_sentence,
    winning_wall,
)
from src.web.stream_generator import TICK_SECONDS, lab_session
from src.web.stream_metrics import StreamMetrics

# Host backend per HTMX quando la dashboard è embeddata in Astro (:4321).
# Path relativi risolverebbero sulla origine della pagina host → richieste sulla porta sbagliata.
BACKEND_BASE_URL = os.getenv("SENTINEL_BACKEND_URL", "http://localhost:8000").rstrip("/")
DASHBOARD_PREFIX = "/dashboard"

TAILWIND_CDN = Link(
    rel="stylesheet",
    href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css",
)

HTMX_INDICATOR_CSS = Style(
    """
    .htmx-indicator { opacity: 0; transition: opacity 300ms ease-in; }
    .htmx-request .htmx-indicator,
    .htmx-request.htmx-indicator { opacity: 1; }

    /* Card KPI: sfondo opaco slate-600 se Tailwind embed non applica le classi */
    #sentinel-simulation-widget [id^="kpi-"] {
      background-color: #475569;
      border-color: #64748b;
    }

    #sentinel-simulation-widget .sentinel-panel-opaque {
      background-color: #334155;
      border-color: #64748b;
    }

    #sentinel-simulation-widget .sentinel-kpi-label {
      color: #94a3b8;
    }
    html[data-theme="light"] #sentinel-simulation-widget .sentinel-kpi-label {
      color: #0f172a;
    }

    #sentinel-simulation-widget .sentinel-kpi-gains {
      color: #d4e8c4;
    }

    /* Pulsanti opachi slate-600 (Start / Reset) */
    #sentinel-simulation-widget .sentinel-btn-outline {
      border-radius: 0.75rem;
      border: 1px solid #64748b;
      padding: 0.625rem 1.25rem;
      font-size: 0.875rem;
      font-weight: 600;
      background-color: #475569;
      color: #f1f5f9;
      transition: background-color 0.15s ease;
    }
    #sentinel-simulation-widget .sentinel-btn-outline:hover {
      background-color: #64748b;
    }

    #sentinel-simulation-widget .sentinel-wall {
      border: 1px solid #64748b;
      background-color: #1e293b;
      color: #e2e8f0;
      opacity: 0.45;
    }
    #sentinel-simulation-widget .sentinel-wall.is-on {
      opacity: 1;
      border-color: #34d399;
      background-color: #064e3b;
      color: #ecfdf5;
    }
    #sentinel-simulation-widget .sentinel-wall-kicker {
      color: #94a3b8;
      font-size: 0.7rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }
    #sentinel-simulation-widget .sentinel-wall.is-on .sentinel-wall-kicker {
      color: #a7f3d0;
    }
    #sentinel-simulation-widget .sentinel-wall-title {
      color: #f8fafc;
      font-size: 1.125rem;
      font-weight: 800;
    }
    #sentinel-simulation-widget .sentinel-wall-score {
      margin-top: 0.75rem;
      font-size: 1.5rem;
      font-weight: 800;
      color: #cbd5e1;
    }
    #sentinel-simulation-widget .sentinel-wall.is-on .sentinel-wall-score {
      color: #a7f3d0;
    }
    #sentinel-simulation-widget .sentinel-sentence {
      margin-top: 1rem;
      color: #f8fafc;
      font-size: 1rem;
      line-height: 1.6;
    }
    #sentinel-simulation-widget .sentinel-quiet {
      color: #94a3b8;
      font-size: 0.8rem;
      line-height: 1.5;
    }

    #sentinel-simulation-widget .sentinel-motion {
      display: flex;
      align-items: center;
      gap: 1rem;
      margin-top: 1rem;
      max-width: 28rem;
      opacity: 0;
      max-height: 0;
      overflow: hidden;
      pointer-events: none;
    }
    #sentinel-simulation-widget .sentinel-motion.htmx-request,
    #sentinel-simulation-widget .sentinel-motion.is-hold {
      opacity: 1;
      max-height: 5.5rem;
      overflow: visible;
    }
    #sentinel-simulation-widget .sentinel-motion-copy {
      min-width: 0;
      flex: 1;
    }
    #sentinel-simulation-widget .sentinel-motion-label {
      color: #a7f3d0;
      font-size: 0.875rem;
      font-weight: 600;
    }
    #sentinel-simulation-widget .sentinel-motion-pct {
      color: #ecfdf5;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.875rem;
      font-weight: 700;
    }
    #sentinel-simulation-widget .sentinel-motion-track {
      margin-top: 0.45rem;
      height: 0.55rem;
      width: 100%;
      overflow: hidden;
      border-radius: 999px;
      background-color: #1e293b;
    }
    #sentinel-simulation-widget .sentinel-motion-fill {
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background-color: #34d399;
      transition: width 80ms linear;
    }

    #sentinel-simulation-widget .sentinel-curve {
      display: block;
      width: 100%;
      height: 240px;
    }
    #sentinel-simulation-widget .sentinel-curve-axis {
      stroke: #94a3b8;
      stroke-width: 1;
    }
    #sentinel-simulation-widget .sentinel-curve-grid {
      stroke: #475569;
      stroke-width: 0.6;
    }
    #sentinel-simulation-widget .sentinel-curve-line {
      fill: none;
      stroke: #9bb8d4;
      stroke-width: 1.7;
      stroke-linejoin: round;
      stroke-linecap: round;
    }
    #sentinel-simulation-widget .sentinel-curve-tick,
    #sentinel-simulation-widget .sentinel-curve-label {
      fill: #94a3b8;
      font-size: 10px;
      font-family: ui-sans-serif, system-ui, sans-serif;
    }
    html[data-theme="light"] #sentinel-simulation-widget .sentinel-curve-axis {
      stroke: #64748b;
    }
    html[data-theme="light"] #sentinel-simulation-widget .sentinel-curve-grid {
      stroke: #cbd5e1;
    }
    html[data-theme="light"] #sentinel-simulation-widget .sentinel-curve-tick,
    html[data-theme="light"] #sentinel-simulation-widget .sentinel-curve-label {
      fill: #475569;
    }
    """
)

BTN_OUTLINE_CLS = "sentinel-btn-outline bg-slate-600 hover:bg-slate-500"
KPI_LABEL_CLS = "sentinel-kpi-label text-xs font-bold uppercase tracking-wider text-slate-400"
KPI_GAINS_CLS = "sentinel-kpi-gains"

LDRS_GRID = Script(
    src="https://cdn.jsdelivr.net/npm/ldrs/dist/auto/grid.js",
    type="module",
)

MOTION_JS = """
function armSentinelMotion() {
  if (window.__sentinelMotion) return;
  window.__sentinelMotion = true;
  var timer = null;
  var hold = null;
  var active = null;
  var started = 0;

  function rootFrom(evt) {
    var elt = evt.detail && evt.detail.elt;
    if (!elt || !elt.getAttribute) return null;
    var sel = elt.getAttribute("hx-indicator");
    if (!sel) return null;
    var root = document.querySelector(sel);
    if (!root || !root.classList.contains("sentinel-motion")) return null;
    return root;
  }

  function requestPath(evt) {
    var elt = evt.detail && evt.detail.elt;
    if (!elt || !elt.getAttribute) return "";
    return elt.getAttribute("hx-post") || elt.getAttribute("hx-get") || "";
  }

  function paint(root, pct) {
    var n = Math.max(0, Math.min(100, Math.round(pct)));
    var label = root.querySelector("[data-motion-pct]");
    var fill = root.querySelector("[data-motion-fill]");
    if (label) label.textContent = n + "%";
    if (fill) fill.style.width = n + "%";
    root.setAttribute("aria-valuenow", String(n));
  }

  function curve(root, seconds) {
    if (root.getAttribute("data-motion-until") === "feed") {
      return 4 + 90 * (1 - Math.exp(-seconds / 18));
    }
    return 6 + 86 * (1 - Math.exp(-seconds / 1.6));
  }

  function dismiss(root, ok) {
    if (!root) return;
    clearInterval(timer);
    clearTimeout(hold);
    if (ok) paint(root, 100);
    setTimeout(function () {
      root.classList.remove("is-hold");
      if (!ok) paint(root, 0);
      if (active === root) active = null;
    }, ok ? 700 : 0);
  }

  function bootWaiting() {
    var boot = document.getElementById("stream-boot-loading");
    if (!boot || boot.getAttribute("data-motion-until") !== "feed") return null;
    if (!boot.classList.contains("is-hold")) return null;
    return boot;
  }

  document.body.addEventListener("htmx:beforeRequest", function (evt) {
    var root = rootFrom(evt);
    if (!root) return;
    clearInterval(timer);
    clearTimeout(hold);
    active = root;
    root.classList.add("is-hold");
    started = performance.now();
    paint(root, 4);
    timer = setInterval(function () {
      var t = (performance.now() - started) / 1000;
      paint(root, curve(root, t));
    }, 80);
  });

  document.body.addEventListener("htmx:afterRequest", function (evt) {
    var path = requestPath(evt);
    if (path.indexOf("/stream/stop") !== -1) {
      dismiss(document.getElementById("stream-boot-loading"), false);
      return;
    }
    var root = rootFrom(evt);
    if (!root) return;
    var ok = !!(evt.detail && evt.detail.successful);
    if (root.getAttribute("data-motion-until") === "feed") {
      if (!ok) dismiss(root, false);
      return;
    }
    var elapsed = performance.now() - started;
    if (ok && elapsed < 900) hold = setTimeout(function () { dismiss(root, true); }, 900 - elapsed);
    else dismiss(root, ok);
  });

  document.body.addEventListener("htmx:afterSwap", function () {
    var boot = bootWaiting();
    if (!boot) return;
    if (document.querySelector("#transaction-feed .sentinel-feed-row")) dismiss(boot, true);
  });

  document.body.addEventListener("htmx:responseError", function (evt) {
    var elt = evt.detail && evt.detail.elt;
    var path = "";
    if (elt && elt.getAttribute) path = elt.getAttribute("hx-post") || elt.getAttribute("hx-get") || "";
    var text = "The lab request failed. The server did not return a transaction.";
    if (path.indexOf("/scenario/") !== -1) {
      var stage = document.getElementById("scenario-stage");
      if (stage) stage.innerHTML = '<p class="sentinel-sentence">' + text + "</p>";
    }
    if (path.indexOf("/stream/") !== -1) {
      var feed = document.getElementById("transaction-feed");
      if (feed) feed.innerHTML = '<p class="sentinel-feed-row text-sm text-red-300">' + text + "</p>";
      dismiss(document.getElementById("stream-boot-loading"), false);
    }
  });
}
"""

dashboard_app, rt = fast_app(
    hdrs=(TAILWIND_CDN, LDRS_GRID, HTMX_INDICATOR_CSS),
    pico=False,
    title="SentinelGraph Live Simulation",
)

fraud_wrapper = FraudWrapper()


def _p(path: str) -> str:
    """URL assoluto verso FastAPI (es. http://127.0.0.1:8000/dashboard/stream/tick)."""
    if not path.startswith("/"):
        path = f"/{path}"
    return f"{BACKEND_BASE_URL}{DASHBOARD_PREFIX}{path}"


def _api(path: str) -> str:
    if not path.startswith("/"):
        path = f"/{path}"
    return f"{BACKEND_BASE_URL}{path}"


def _html_response(*parts: Any) -> HTMLResponse:
    return HTMLResponse("".join(to_xml(p) for p in parts), media_type="text/html")


def _fetch_backend_json(path: str) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(_api(path))
            response.raise_for_status()
            return response.json()
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def _xgb_evaluation_payload() -> dict[str, Any]:
    """Load the holdout artifact in-process. The dashboard is mounted on the same API."""
    try:
        return load_xgb_evaluation()
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def _clean_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if not str(k).startswith("_")}


def run_inference(payload: dict[str, Any]) -> dict[str, Any]:
    return fraud_wrapper.predict_all(_clean_payload(payload))


# ---------------------------------------------------------------------------
# KPI + controlli + feed
# ---------------------------------------------------------------------------


def _kpi_card(kpi_id: str, label: str, value: str, accent: str) -> Any:
    return Div(
        id=kpi_id,
        cls="rounded-xl border border-slate-500 bg-slate-600 p-4 text-center",
    )(
        P(label, cls=KPI_LABEL_CLS),
        P(value, cls=f"mt-2 text-2xl font-black {accent}"),
    )


def _pct_text(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1f}%"


def _kpi_panel(metrics: StreamMetrics | None = None) -> Any:
    m = metrics or StreamMetrics()
    return Div(
        id="kpi-panel",
        cls="mb-6",
        hx_swap_oob="true",
    )(
        Div(cls="grid grid-cols-2 gap-3 md:grid-cols-4")(
            _kpi_card("kpi-analyzed", "Rows in this feed", str(m.transactions_analyzed), "text-slate-100"),
            _kpi_card(
                "kpi-vanity-accuracy",
                "Always legitimate",
                _pct_text(m.always_accuracy_pct),
                "text-amber-300",
            ),
            _kpi_card(
                "kpi-damages",
                "Missed fraud",
                f"€ {m.missed_fraud_eur:,.2f}",
                "text-red-400",
            ),
            _kpi_card(
                "kpi-friction",
                "Friction",
                f"€ {m.friction_eur:,.2f}",
                "text-amber-300",
            ),
        ),
        P(
            (
                f"Always legitimate is the share a silent model would keep. "
                f"Missed fraud € {m.missed_fraud_eur:,.2f} · "
                f"friction € {m.friction_eur:,.2f} · "
                f"losses avoided € {m.losses_avoided_eur:,.2f}. "
                "Counted on these ticks. In the file about 0.17% of rows are fraud; "
                "this feed shows one fraud in every nine draws."
            ),
            cls="sentinel-quiet mt-3",
        ),
    )


def _enterprise_metric_card(label: str, value: str, hint: str, accent: str) -> Any:
    return Div(cls="rounded-xl border border-slate-500 bg-slate-700/80 p-4")(
        P(label, cls=KPI_LABEL_CLS),
        P(value, cls=f"mt-2 text-2xl font-black {accent}"),
        P(hint, cls="mt-2 text-xs text-slate-400"),
    )


def _recent_prediction_item(item: dict[str, Any]) -> Any:
    rules = ", ".join(item.get("triggered_rules") or []) or "No static rules"
    models = item.get("models") or {}
    model_bits = [f"{name}: {score:.2f}" for name, score in models.items() if score is not None]
    models_text = " | ".join(model_bits) if model_bits else "No model scores stored"
    return Div(cls="rounded-xl border border-slate-600 bg-slate-900/60 p-3")(
        Div(cls="flex flex-wrap items-center justify-between gap-2")(
            P(
                f"{item.get('transaction_id', '—')} · {item.get('decision', 'PASS')}",
                cls="font-mono text-sm font-semibold text-slate-100",
            ),
            Span(
                item.get("scenario_name") or item.get("source", "api"),
                cls="rounded-full bg-slate-700 px-2 py-1 text-[11px] text-slate-300",
            ),
        ),
        P(
            f"{item.get('country', '--')} · € {float(item.get('amount', 0.0)):,.2f} · score {float(item.get('final_score', 0.0)):.4f}",
            cls="mt-2 text-xs text-slate-300",
        ),
        P(rules, cls="mt-2 text-xs text-amber-300"),
        P(models_text, cls="mt-1 text-[11px] text-slate-400"),
    )


def _recent_run_item(item: dict[str, Any]) -> Any:
    return Div(cls="rounded-xl border border-slate-600 bg-slate-900/60 p-3")(
        P(item.get("scenario_name") or "Unnamed run", cls="text-sm font-semibold text-slate-100"),
        P(
            f"{item.get('status', 'running')} · {item.get('total_events', 0)} events · {item.get('source', 'simulator')}",
            cls="mt-1 text-xs text-slate-400",
        ),
    )


def _enterprise_snapshot_panel(stats: dict[str, Any], recent_payload: dict[str, Any]) -> Any:
    database = stats.get("database") or {}
    status = stats.get("status", "online")
    status_text = "Connected" if database.get("connected") else "Unavailable"
    status_accent = "text-emerald-300" if database.get("connected") else "text-amber-300"
    recent_items = recent_payload.get("items") or []
    recent_runs = stats.get("recent_runs") or []

    return Div(cls="rounded-2xl border border-slate-500 bg-slate-800/90 p-6")(
        Div(cls="flex flex-wrap items-start justify-between gap-4")(
            Div()(
                H3("Enterprise snapshot", cls="text-lg font-black text-slate-100"),
                P(
                    "Reusable backend analytics for both FastHTML and the external Astro frontend.",
                    cls="mt-2 text-sm text-slate-400",
                ),
            ),
            Span(
                f"Backend {status}",
                cls="rounded-full bg-slate-700 px-3 py-1 text-xs font-semibold text-slate-200",
            ),
        ),
        Div(cls="mt-5 grid grid-cols-2 gap-3 xl:grid-cols-4")(
            _enterprise_metric_card(
                "Total predictions",
                str(stats.get("total_predictions", 0)),
                "Persisted decisions in PostgreSQL",
                "text-slate-100",
            ),
            _enterprise_metric_card(
                "Alerts today",
                str(stats.get("alerts_today", 0)),
                "ALERT + BLOCK from the current UTC day",
                "text-amber-300",
            ),
            _enterprise_metric_card(
                "Blocked total",
                str(stats.get("blocked_total", 0)),
                "Historical hard blocks across all stored runs",
                "text-red-300",
            ),
            _enterprise_metric_card(
                "Database status",
                status_text,
                "Shared source of truth for dashboards and blog widgets",
                status_accent,
            ),
        ),
        Div(cls="mt-6 grid gap-4 lg:grid-cols-2")(
            Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
                H4("Recent decisions", cls=KPI_LABEL_CLS),
                P(
                    "Operational trail from `/api/analytics/recent`.",
                    cls="mt-2 text-xs text-slate-400",
                ),
                Div(cls="mt-4 space-y-3")(
                    *(
                        [_recent_prediction_item(item) for item in recent_items]
                        if recent_items
                        else [P("No persisted predictions yet.", cls="text-sm text-slate-500")]
                    )
                ),
            ),
            Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
                H4("Recent simulation runs", cls=KPI_LABEL_CLS),
                P(
                    "Stored scenario batches help separate live serving from evaluation logic.",
                    cls="mt-2 text-xs text-slate-400",
                ),
                Div(cls="mt-4 space-y-3")(
                    *(
                        [_recent_run_item(item) for item in recent_runs]
                        if recent_runs
                        else [P("No simulation runs recorded yet.", cls="text-sm text-slate-500")]
                    )
                ),
            ),
        ),
    )


def _scenario_button(kind: str, title: str, hint: str) -> Any:
    return Button(
        P(title, cls="text-sm font-semibold text-slate-100"),
        P(hint, cls="mt-1 text-xs font-normal text-slate-300"),
        type="button",
        cls=BTN_OUTLINE_CLS + " text-left",
        hx_post=_p(f"/scenario/{kind}"),
        hx_target="#scenario-stage",
        hx_swap="innerHTML",
        hx_indicator="#scenario-loading",
    )


def _wall_card(wall_id: str, title: str, hint: str, score: str, lit: bool) -> Any:
    state = "is-on" if lit else ""
    score_cls = "sentinel-wall-score"
    return Div(cls=f"sentinel-wall rounded-xl p-4 {state}")(
        P(hint, cls="sentinel-wall-kicker"),
        P(title, cls="sentinel-wall-title mt-2"),
        P(score, cls=score_cls),
        P("Decided" if lit else "Off", cls="mt-2 text-xs font-semibold uppercase tracking-wide"),
    )


def _format_wall_score(value: float | None) -> str:
    if value is None:
        return "not consulted"
    return f"{value:.2f}"


def _scenario_stage(
    result: dict[str, Any] | None,
    payload: dict[str, Any] | None = None,
    sentence: str | None = None,
) -> Any:
    winner = winning_wall(result) if result else "none"
    models = (result or {}).get("models") or {}
    rules = (result or {}).get("rules") or {}
    scores = {
        "rules": _format_wall_score(float(rules["score"])) if result and "score" in rules else "—",
        "xgb": _format_wall_score(models.get("xgb")) if result else "—",
        "autoencoder": _format_wall_score(models.get("autoencoder")) if result else "—",
    }
    cards = [
        _wall_card(wall_id, title, hint, scores[wall_id], lit=(wall_id == winner))
        for wall_id, title, hint in WALLS
    ]
    if result is None:
        sentence = sentence or "Pick an attack. One click sends a single transaction through the three walls."
        meta = ""
    else:
        if sentence is None:
            sentence = "No wall crossed its line. On this transaction the lab still says legitimate."
        amount = float((payload or {}).get("amount", 0.0))
        decision = result.get("decision", "PASS")
        if (payload or {}).get("source") == "card-file":
            meta = f"{decision} · card file · € {amount:,.2f}"
        else:
            country = (payload or {}).get("country", "--")
            meta = f"{decision} · {country} · € {amount:,.2f}"

    return Div()(
        Div(cls="grid grid-cols-3 gap-3")(*cards),
        P(sentence, cls="sentinel-sentence"),
        P(meta, cls="mt-2 font-mono text-xs text-slate-400") if meta else "",
    )


def _scenario_lab() -> Any:
    return Div(id="scenario-lab", cls="mb-10")(
        P("First screen", cls=KPI_LABEL_CLS),
        H2("Three attacks", cls="mt-2 text-2xl font-black text-slate-100"),
        P(
            "One click, one transaction. The wall that decides lights up. The other two stay dark.",
            cls="mt-2 max-w-2xl text-sm text-slate-300",
        ),
        Div(cls="mt-5 flex flex-wrap gap-3")(
            _scenario_button(SCENARIO_ORDER[0], "Financial engineer", "A fraud row from the card file"),
            _scenario_button(SCENARIO_ORDER[1], "Zero-day", "The fraud this model scores lowest"),
            _scenario_button(SCENARIO_ORDER[2], "Clumsy clone", "Rome, then Singapore, five minutes later. Not in the file."),
        ),
        _motion_panel("scenario-loading", "The walls are scoring this transaction"),
        Div(id="scenario-stage", cls="mt-6")(_scenario_stage(None)),
    )


def _run_lab_scenario(kind: str) -> HTMLResponse:
    if kind not in SCENARIO_ORDER:
        return _html_response(P("Unknown scenario.", cls="text-sm text-red-300"))

    try:
        seeds, payload = build_scenario(kind)
    except FileNotFoundError:
        return _html_response(
            P(
                "The card file is not on this server, so this attack cannot be read.",
                cls="sentinel-sentence",
            )
        )
    except Exception as exc:
        return _html_response(P(str(exc), cls="text-sm text-red-300"))
    for seed in seeds:
        fraud_wrapper._store.seed_transaction(**seed)
    try:
        result = run_inference(payload)
    except Exception as exc:
        return _html_response(P(str(exc), cls="text-sm text-red-300"))
    return _html_response(_scenario_stage(result, payload, sentence=lab_sentence(kind, result)))


def _stream_controls(running: bool) -> Any:
    if running:
        buttons = Div(cls="mt-4 flex flex-wrap gap-3")(
            Button(
                "⏹ Stop stream",
                cls=(
                    "rounded-xl bg-red-600 px-5 py-2.5 text-sm font-semibold text-white "
                    "shadow-md hover:bg-red-700 transition"
                ),
                hx_post=_p("/stream/stop"),
                hx_target="#stream-controls-slot",
                hx_swap="innerHTML",
            ),
            Span(
                f"Active · one row every {TICK_SECONDS}s",
                cls="inline-flex items-center rounded-full bg-emerald-900/50 px-3 py-1 text-xs text-emerald-300",
            ),
        )
    else:
        buttons = Div(cls="mt-4 flex flex-wrap gap-3")(
            Button(
                "▶ Start stream",
                cls=BTN_OUTLINE_CLS,
                hx_post=_p("/stream/start"),
                hx_target="#stream-controls-slot",
                hx_swap="innerHTML",
                hx_indicator="#stream-boot-loading",
            ),
            Button(
                "↻ Reset metrics",
                cls=BTN_OUTLINE_CLS,
                hx_post=_p("/stream/stop"),
                hx_target="#stream-controls-slot",
                hx_swap="innerHTML",
            ),
        )

    return Div(
        cls="sentinel-panel-opaque rounded-2xl border border-slate-500 bg-slate-700 p-6",
    )(
        H2("Live transaction stream", cls="mt-2 text-lg font-black text-slate-100"),
        P(
            "Rows from the 2013 European card-payment file. V1–V28 are anonymized components: "
            "no country, no account. One row every 3 seconds. "
            "Each draw is eight legitimate rows and one fraud, shuffled, so a fraud shows up within a few ticks.",
            cls="mt-2 text-sm text-slate-300",
        ),
        buttons,
    )


def _transaction_feed_container(running: bool) -> Any:
    base_cls = (
        "mt-3 max-h-96 overflow-y-auto rounded-xl border border-slate-600 "
        "bg-slate-900/50 p-3 space-y-2"
    )
    if running:
        return Div(
            id="transaction-feed",
            cls=base_cls,
            hx_get=_p("/stream/tick"),
            hx_trigger=f"load, every {TICK_SECONDS}s",
            hx_swap="afterbegin",
            hx_swap_oob="true",
        )()
    return Div(
        id="transaction-feed",
        cls=base_cls + " min-h-[120px] flex items-center justify-center",
        hx_swap_oob="true",
    )(
        P("Waiting for the first tick…", cls="text-sm font-bold text-slate-500"),
    )


def _feed_row(payload: dict[str, Any], result: dict[str, Any]) -> Any:
    meta = payload.get("_stream_meta", {})
    profile = meta.get("label", "Transaction")
    decision = result.get("decision", "PASS")
    amount = payload.get("amount", 0)
    is_block = decision == "BLOCK"

    row_cls = (
        "rounded-lg border-l-4 p-3 shadow-sm "
        + ("border-red-500 bg-red-950/40" if is_block else "border-emerald-500 bg-emerald-950/30")
    )
    badge_cls = (
        "rounded-full px-2 py-0.5 text-xs font-bold "
        + ("bg-red-600 text-white" if is_block else "bg-emerald-600 text-white")
    )

    return Div(cls=row_cls + " sentinel-feed-row")(
        Div(cls="flex flex-wrap items-center justify-between gap-2")(
            Div(cls="flex items-center gap-2")(
                Span(decision, cls=badge_cls),
                Span(profile, cls="text-xs text-slate-400"),
            ),
            Span(f"€ {amount:,.2f}", cls="font-mono text-sm font-semibold text-white"),
        ),
        P(
            f"{result.get('transaction_id', '—')} · score {result.get('final_score', 0):.4f}",
            cls="mt-1 font-mono text-xs text-slate-400",
        ),
    )


# ---------------------------------------------------------------------------
# Componenti UI dettaglio (ultima analisi)
# ---------------------------------------------------------------------------


def _format_score(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _score_bar_colors(value: float | None) -> tuple[str, str, int]:
    if value is None:
        return "bg-gray-300", "bg-gray-200", 0
    pct = int(min(100, max(0, round(value * 100))))
    if value < 0.3:
        return "bg-green-500", "bg-gray-200", pct
    if value < 0.7:
        return "bg-orange-500", "bg-gray-200", pct
    return "bg-red-500", "bg-gray-200", pct


def _score_progress_bar(value: float | None) -> Any:
    fill_cls, track_cls, pct = _score_bar_colors(value)
    if value is None:
        return Div(cls=f"mt-3 h-2.5 w-full rounded-full {track_cls} opacity-40")
    return Div(cls=f"mt-3 h-2.5 w-full overflow-hidden rounded-full {track_cls}")(
        Div(
            cls=f"h-full rounded-full transition-all duration-700 ease-out {fill_cls}",
            style=f"width: {pct}%",
        ),
    )


def _loading_indicator() -> Any:
    return Div(
        id="sim-loading",
        cls=(
            "htmx-indicator rounded-2xl border border-slate-600/60 "
            "bg-slate-800/95 p-10 text-center shadow-xl backdrop-blur-sm"
        ),
    )(
        Div(
            cls=(
                "mx-auto h-14 w-14 animate-spin rounded-full border-4 "
                "border-slate-600 border-t-emerald-400"
            ),
        ),
        P(
            "🛡️ The 3 walls are analyzing the transaction…",
            cls="mt-6 animate-pulse text-lg font-semibold text-emerald-300",
        ),
    )


def _motion_panel(panel_id: str, caption: str, *, until: str | None = None) -> Any:
    extra: dict[str, str] = {}
    if until:
        extra["data_motion_until"] = until
    return Div(
        id=panel_id,
        cls="sentinel-motion htmx-indicator",
        role="progressbar",
        aria_label=caption,
        aria_valuemin="0",
        aria_valuemax="100",
        aria_valuenow="0",
        **extra,
    )(
        ft("l-grid", size="60", speed="1.4", color="#34d399"),
        Div(cls="sentinel-motion-copy")(
            Div(cls="flex items-center justify-between gap-3")(
                Span(caption, cls="sentinel-motion-label"),
                Span("0%", cls="sentinel-motion-pct", data_motion_pct="1"),
            ),
            Div(cls="sentinel-motion-track")(
                Div(cls="sentinel-motion-fill", data_motion_fill="1"),
            ),
        ),
    )


def _stream_boot_loader() -> Any:
    return _motion_panel(
        "stream-boot-loading",
        "Waking the server. The bar stays up until the first transaction.",
        until="feed",
    )


def _serialize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    main_keys = ("transaction_id", "user_id", "amount", "country", "timestamp")
    serialized: dict[str, Any] = {}
    for key in main_keys:
        if key in payload:
            val = payload[key]
            serialized[key] = val.isoformat() if isinstance(val, datetime) else val
    for key in sorted(k for k in payload if k.startswith("V")):
        serialized[key] = payload[key]
    for key, val in payload.items():
        if str(key).startswith("_"):
            continue
        if key not in serialized:
            serialized[key] = val.isoformat() if isinstance(val, datetime) else val
    return serialized


def _payload_inspector(payload: dict[str, Any]) -> Any:
    formatted = json.dumps(_serialize_payload(payload), indent=2, ensure_ascii=False)
    return Details(cls="mt-6 overflow-hidden rounded-xl border border-gray-200 bg-gray-50")(
        Summary(
            "🔍 Inspect transaction technical payload",
            cls="cursor-pointer select-none px-5 py-4 text-sm font-semibold text-gray-700",
        ),
        Pre(
            cls="overflow-x-auto border-t border-gray-700 bg-gray-900 p-5 font-mono text-xs text-green-400",
        )(formatted),
    )


def _decision_badge(decision: str) -> Any:
    if decision == "PASS":
        return Div(cls="rounded-2xl bg-green-500 px-8 py-5 text-center shadow-lg")(
            P("🟢 PASS", cls="text-3xl font-black text-white"),
        )
    return Div(cls="rounded-2xl bg-red-600 px-8 py-5 text-center shadow-lg")(
        P("🔴 BLOCK", cls="text-3xl font-black text-white"),
    )


def _rules_panel(rules: dict) -> Any:
    triggered = rules.get("triggered") or []
    ml_bypassed = rules.get("ml_bypassed", False)
    rules_list = (
        Ul(cls="mt-2 list-disc list-inside text-sm text-gray-700")(
            *[Li(n.replace("_", " ").title()) for n in triggered]
        )
        if triggered
        else P("No rules triggered.", cls="mt-2 text-sm text-gray-500")
    )
    return Div(cls="rounded-xl border border-gray-200 bg-gray-50 p-5")(
        H4("Rule details", cls="text-sm font-bold uppercase text-gray-500"),
        P(f"ml_bypassed: {ml_bypassed}", cls="mt-2 font-mono text-sm"),
        rules_list,
    )


def _model_score_card(label: str, value: float | None, accent: str) -> Any:
    return Div(cls="rounded-xl border border-gray-200 bg-white p-4 shadow-sm")(
        P(label, cls="text-xs font-bold uppercase text-gray-500"),
        P(_format_score(value), cls=f"mt-2 text-2xl font-mono font-bold {accent}"),
        _score_progress_bar(value),
    )


def _models_grid(models: dict[str, Any] | None) -> Any:
    models = models or {}
    return Div(cls="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3")(
        _model_score_card("XGBoost", models.get("xgb"), "text-amber-600"),
        _model_score_card("Isolation Forest", models.get("isolation_forest"), "text-violet-600"),
        _model_score_card("Autoencoder", models.get("autoencoder"), "text-indigo-600"),
    )


def _curve_xy(points: list[dict[str, Any]], *, x_key: str = "x", y_key: str = "y") -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for point in points:
        if x_key not in point or y_key not in point:
            continue
        pairs.append((float(point[x_key]), float(point[y_key])))
    return pairs


def _curve_chart(
    points: list[dict[str, Any]],
    title: str,
    x_label: str,
    y_label: str,
    *,
    x_key: str = "x",
    y_key: str = "y",
) -> Any:
    pairs = _curve_xy(points, x_key=x_key, y_key=y_key)
    if not pairs:
        return Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
            H4(title, cls=KPI_LABEL_CLS),
            P("Artifact not generated yet.", cls="mt-3 text-sm text-slate-500"),
        )

    width = 360
    height = 230
    left = 46
    right = 16
    top = 14
    bottom = 42
    plot_w = width - left - right
    plot_h = height - top - bottom

    sampled = pairs

    def _px(value: float) -> float:
        clipped = min(1.0, max(0.0, value))
        return left + clipped * plot_w

    def _py(value: float) -> float:
        clipped = min(1.0, max(0.0, value))
        return top + (1.0 - clipped) * plot_h

    coords = [f"{_px(x):.1f},{_py(y):.1f}" for x, y in sampled]
    ticks = (0.0, 0.5, 1.0)
    tick_markup = []
    for tick in ticks:
        x = _px(tick)
        y = _py(tick)
        tick_markup.append(
            f'<line x1="{x:.1f}" y1="{top + plot_h:.1f}" x2="{x:.1f}" y2="{top + plot_h + 4:.1f}" '
            f'class="sentinel-curve-axis" />'
        )
        tick_markup.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 16:.1f}" text-anchor="middle" '
            f'class="sentinel-curve-tick">{tick:.1f}</text>'
        )
        tick_markup.append(
            f'<line x1="{left - 4:.1f}" y1="{y:.1f}" x2="{left:.1f}" y2="{y:.1f}" '
            f'class="sentinel-curve-axis" />'
        )
        tick_markup.append(
            f'<text x="{left - 8:.1f}" y="{y + 3:.1f}" text-anchor="end" '
            f'class="sentinel-curve-tick">{tick:.1f}</text>'
        )
        if tick not in (0.0, 1.0):
            tick_markup.append(
                f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
                f'class="sentinel-curve-grid" />'
            )
            tick_markup.append(
                f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
                f'class="sentinel-curve-grid" />'
            )

    # Raw SVG: FastHTML's wildcard import does not expose Line/Polyline helpers.
    svg_markup = f"""
    <svg class="sentinel-curve mt-4" viewBox="0 0 {width} {height}" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{title}">
      <line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" class="sentinel-curve-axis" />
      <line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" class="sentinel-curve-axis" />
      {''.join(tick_markup)}
      <polyline points="{' '.join(coords)}" class="sentinel-curve-line" />
      <text x="{left + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" class="sentinel-curve-label">{x_label}</text>
      <text x="14" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 14 {top + plot_h / 2:.1f})" class="sentinel-curve-label">{y_label}</text>
    </svg>
    """

    return Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
        H4(title, cls=KPI_LABEL_CLS),
        NotStr(svg_markup),
    )


def _confusion_matrix_panel(matrix: dict[str, Any]) -> Any:
    return Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
        H4("Confusion matrix", cls=KPI_LABEL_CLS),
        Div(cls="mt-4 grid grid-cols-2 gap-3")(
            _enterprise_metric_card("True negatives", str(matrix.get("tn", 0)), "Legit transactions correctly passed", "text-slate-100"),
            _enterprise_metric_card("False positives", str(matrix.get("fp", 0)), "Customer friction from unnecessary alerts", "text-amber-300"),
            _enterprise_metric_card("False negatives", str(matrix.get("fn", 0)), "Missed frauds with real business cost", "text-red-300"),
            _enterprise_metric_card("True positives", str(matrix.get("tp", 0)), "Frauds correctly captured", KPI_GAINS_CLS),
        ),
    )


def _shap_panel(items: list[dict[str, Any]]) -> Any:
    if not items:
        return Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
            H4("SHAP explainability", cls=KPI_LABEL_CLS),
            P("Run offline evaluation to compute XGBoost SHAP feature importance.", cls="mt-3 text-sm text-slate-500"),
        )

    max_value = max(float(item.get("mean_abs_shap", 0.0)) for item in items) or 1.0
    bars = []
    for item in items[:8]:
        value = float(item.get("mean_abs_shap", 0.0))
        width = max(6, int((value / max_value) * 100))
        bars.append(
            Div(cls="space-y-1")(
                Div(cls="flex items-center justify-between gap-3 text-xs")(
                    Span(item.get("feature", "feature"), cls="font-mono text-slate-200"),
                    Span(f"{value:.4f}", cls="text-slate-400"),
                ),
                Div(cls="h-2 overflow-hidden rounded-full bg-slate-700")(
                    Div(cls="h-full rounded-full bg-indigo-400", style=f"width: {width}%")
                ),
            )
        )

    return Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
        H4("SHAP explainability", cls=KPI_LABEL_CLS),
        P("Mean absolute SHAP impact for top XGBoost features on the later temporal holdout sample.", cls="mt-2 text-xs text-slate-400"),
        Div(cls="mt-4 space-y-3")(*bars),
    )


def _format_run_date(value: Any) -> str:
    if not value:
        return "run date unavailable"
    text = str(value).replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return str(value)
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def _xgb_evaluation_panel(payload: dict[str, Any]) -> Any:
    live_threshold = float(payload.get("threshold", 0.7))
    matrix = payload.get("confusion_matrix") or {}
    note = payload.get("note")
    run_date = _format_run_date(payload.get("generated_at"))

    return Div(cls="rounded-2xl border border-slate-500 bg-slate-800/90 p-6")(
        Div(cls="flex flex-wrap items-start justify-between gap-4")(
            Div()(
                H3("XGBoost evaluation", cls="text-lg font-black text-slate-100"),
                P(
                    "Temporal holdout on later card payments. Recall, F1 and PR-AUC matter more than raw accuracy.",
                    cls="mt-2 text-sm text-slate-400",
                ),
                P(f"Run date: {run_date}", cls="mt-2 text-xs font-semibold uppercase tracking-wide text-slate-300"),
            ),
            Span(
                payload.get("status", "unavailable"),
                cls="rounded-full bg-slate-700 px-3 py-1 text-xs font-semibold text-slate-200",
            ),
        ),
        Div(cls="mt-5 grid grid-cols-2 gap-3 xl:grid-cols-5")(
            _enterprise_metric_card("Precision", f"{float(payload.get('precision', 0.0)):.3f}", "Share of blocks that were fraud", "text-amber-300"),
            _enterprise_metric_card("Recall", f"{float(payload.get('recall', 0.0)):.3f}", "Share of fraud the wall caught", KPI_GAINS_CLS),
            _enterprise_metric_card("F1-score", f"{float(payload.get('f1', 0.0)):.3f}", "Balance of precision and recall", "text-slate-100"),
            _enterprise_metric_card("PR AUC", f"{float(payload.get('pr_auc', 0.0)):.3f}", "Ranking quality under class imbalance", "text-violet-300"),
            _enterprise_metric_card("ROC AUC", f"{float(payload.get('roc_auc', 0.0)):.3f}", "Ranking quality across thresholds", "text-cyan-300"),
        ),
        P(
            note or "These numbers come from later rows the model did not train on.",
            cls="mt-4 text-sm text-slate-400",
        ),
        Div(cls="mt-6 grid gap-4 xl:grid-cols-2")(
            _confusion_matrix_panel(matrix),
            Div(cls="rounded-xl border border-slate-600 bg-slate-900/50 p-4")(
                H4("Why accuracy is the wrong headline", cls=KPI_LABEL_CLS),
                P(
                    "A silent model that always says legitimate would look accurate on this holdout, because fraud is rare. It would still miss every fraud.",
                    cls="mt-3 text-sm text-slate-300",
                ),
                P(
                    (
                        f"Live wall threshold {live_threshold:.2f} · "
                        f"F1 {float(payload.get('f1', 0.0)):.3f} · "
                        f"FN {int(matrix.get('fn', 0))} · FP {int(matrix.get('fp', 0))}."
                    ),
                    cls="mt-3 text-sm text-slate-300",
                ),
                P(
                    "False negatives miss fraud and burn money. False positives create friction.",
                    cls="mt-2 text-xs text-slate-400",
                ),
                P(
                    (
                        f"Train rows: {int(payload.get('train_rows', 0))} · "
                        f"holdout rows: {int(payload.get('dataset_rows', 0))} · "
                        f"holdout fraud rate: {float(payload.get('positive_rate', 0.0)):.4f}"
                    ),
                    cls="mt-2 text-xs text-slate-400",
                ),
                P(
                    (
                        f"Time cutoff: {float(payload['time_cutoff']):.0f}s from the first transaction. "
                        "Train is strictly earlier; holdout starts at the cutoff."
                    )
                    if payload.get("time_cutoff") is not None
                    else "Temporal split metadata appears after the next training run.",
                    cls="mt-2 text-xs text-slate-400",
                ),
            ),
        ),
        Div(cls="mt-6 grid gap-4 xl:grid-cols-2")(
            _curve_chart(
                payload.get("roc_curve") or [],
                "ROC curve",
                "False positive rate",
                "True positive rate",
            ),
            _curve_chart(
                payload.get("pr_curve") or [],
                "Precision-Recall curve",
                "Recall",
                "Precision",
            ),
        ),
        Div(cls="mt-6 grid gap-4 xl:grid-cols-2")(
            _curve_chart(
                payload.get("threshold_analysis") or [],
                "Threshold vs F1",
                "Threshold",
                "F1",
                x_key="threshold",
                y_key="f1",
            )
        ),
        Div(cls="mt-6")(_shap_panel(payload.get("shap_summary") or [])),
    )


def render_transaction_result(label: str, result: dict, payload: dict[str, Any]) -> Any:
    return Div(
        id="simulation-results",
        cls="rounded-2xl border border-white/20 bg-white p-6 shadow-2xl",
        hx_swap_oob="true",
    )(
        Div(cls="border-b border-gray-100 pb-4")(
            H3(f"Latest analysis — {label}", cls="text-xl font-bold text-gray-900"),
            P(
                f"{result.get('transaction_id')} · score {result.get('final_score', 0):.4f}",
                cls="font-mono text-xs text-gray-500",
            ),
        ),
        Div(cls="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-3")(
            Div(cls="lg:col-span-1")(_decision_badge(result.get("decision", "PASS"))),
            Div(cls="lg:col-span-2")(
                _rules_panel(result.get("rules") or {}),
                _models_grid(result.get("models")),
            ),
        ),
        _payload_inspector(_clean_payload(payload)),
    )


def _xgb_eval_panel(*, eager: bool) -> Any:
    """
    eager=True: render the holdout panel server-side for /dashboard/embed.
    eager=False: HTMX placeholder on the full /dashboard/ page.
    Enterprise snapshot stays off the public lab until Render has a database.
    """
    if eager:
        evaluation = _xgb_evaluation_payload()
        return Div(
            id="xgb-eval-snapshot",
            cls="mt-8",
            hx_get=_p("/xgb-eval-snapshot"),
            hx_trigger="every 45s",
            hx_swap="innerHTML",
        )(_xgb_evaluation_panel(evaluation))

    return Div(
        id="xgb-eval-snapshot",
        cls="mt-8",
        hx_get=_p("/xgb-eval-snapshot"),
        hx_trigger="load, every 45s",
        hx_swap="innerHTML",
    )(P("Loading XGBoost evaluation…", cls="text-sm text-slate-500"))


def _dashboard_core(*, eager_analytics: bool = False) -> Any:
    return Div(id="sentinel-simulation-widget", cls="w-full")(
        _scenario_lab(),
        Div(cls="mt-2 border-t border-slate-600 pt-8")(
            P("Second mode", cls=KPI_LABEL_CLS),
            _kpi_panel(),
            Div(id="stream-controls-slot")(_stream_controls(running=False)),
            _stream_boot_loader(),
            Div(id="stream-stage", cls="mt-6")(
                P(
                    "Start the feed to see each row light a wall.",
                    cls="sentinel-quiet",
                )
            ),
            Div(cls="mt-6")(
                H3("Transaction feed", cls="text-sm font-bold uppercase tracking-wider text-slate-400"),
                _transaction_feed_container(running=False),
            ),
            Div(cls="mt-10 space-y-4")(
                _loading_indicator(),
                Div(id="simulation-results")(
                    P(
                        "The latest tick lands here.",
                        cls="text-center text-sm text-slate-500 py-6",
                    ),
                ),
            ),
        ),
        _xgb_eval_panel(eager=eager_analytics),
    )


def _embed_assets() -> Any:
    return Div(id="sentinel-embed-assets", cls="hidden")(
        Link(rel="stylesheet", href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css"),
        HTMX_INDICATOR_CSS,
    )


# ---------------------------------------------------------------------------
# Rotte pagina
# ---------------------------------------------------------------------------


@rt("/")
def dashboard_home():
    return Titled(
        "SentinelGraph Live Simulation",
        Div(cls="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900")(
            Header(cls="border-b border-white/10 bg-black/20 backdrop-blur-sm")(
                Div(cls="container mx-auto px-4 py-8 text-center")(
                    H1(
                        "🛡️ SentinelGraph Live Simulation",
                        cls="text-3xl font-extrabold text-white md:text-4xl",
                    ),
                    P(
                        "Three attacks first. The wall that decides lights up.",
                        cls="mx-auto mt-3 max-w-2xl text-sm text-slate-300",
                    ),
                ),
            ),
            Main(cls="container mx-auto px-4 py-10")(
                _dashboard_core(),
                Script(
                    MOTION_JS
                    + """
                    function enableSentinelHtmx() {
                      if (window.htmx) window.htmx.config.selfRequestsOnly = false;
                      let sid = sessionStorage.getItem("sentinel_lab");
                      if (!sid) {
                        sid = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now());
                        sessionStorage.setItem("sentinel_lab", sid);
                      }
                      document.body.addEventListener("htmx:configRequest", function (evt) {
                        evt.detail.headers["X-Sentinel-Session"] = sid;
                      });
                      armSentinelMotion();
                    }
                    if (document.readyState === 'loading') {
                      document.addEventListener('DOMContentLoaded', enableSentinelHtmx);
                    } else {
                      enableSentinelHtmx();
                    }
                    """
                ),
            ),
        ),
    )


@rt("/embed")
def dashboard_embed():
    """
    Fragment HTML per Astro SSR (`set:html`).

    The XGBoost holdout panel is rendered eagerly so the first HTML payload
    already contains F1, recall, PR-AUC, ROC AUC, the holdout curves, SHAP and the run date.
    """
    fragment = Div(cls="w-full")(_embed_assets(), _dashboard_core(eager_analytics=True))
    return HTMLResponse(content=to_xml(fragment), media_type="text/html")


@rt("/enterprise-snapshot")
def enterprise_snapshot():
    stats = _fetch_backend_json("/api/stats")
    recent = _fetch_backend_json("/api/analytics/recent?limit=5")
    return _html_response(_enterprise_snapshot_panel(stats, recent))


@rt("/xgb-eval-snapshot")
def xgb_eval_snapshot():
    payload = _xgb_evaluation_payload()
    return _html_response(_xgb_evaluation_panel(payload))


# ---------------------------------------------------------------------------
# Rotte stream (HTMX)
# ---------------------------------------------------------------------------


@rt("/scenario/engineer", methods=["POST"])
def scenario_engineer():
    return _run_lab_scenario(SCENARIO_ORDER[0])


@rt("/scenario/zero-day", methods=["POST"])
def scenario_zero_day():
    return _run_lab_scenario(SCENARIO_ORDER[1])


@rt("/scenario/coarse", methods=["POST"])
def scenario_coarse():
    return _run_lab_scenario(SCENARIO_ORDER[2])


def _session_id(request) -> str:
    return request.headers.get("x-sentinel-session", "")


def _stream_stage(result: dict[str, Any], payload: dict[str, Any], sentence: str) -> Any:
    return Div(id="stream-stage", cls="mt-6", hx_swap_oob="true")(
        _scenario_stage(result, payload, sentence=sentence)
    )


@rt("/stream/start", methods=["POST"])
def stream_start(request):
    session = lab_session(_session_id(request))
    session.metrics.reset()
    session.generator.reset()
    session.generator.start()

    return _html_response(
        _stream_controls(running=True),
        _kpi_panel(session.metrics),
        _transaction_feed_container(running=True),
    )


@rt("/stream/tick", methods=["GET"])
def stream_tick(request):
    session = lab_session(_session_id(request))
    if not session.generator.is_running:
        return HTMLResponse("", media_type="text/html")

    try:
        payload = session.generator.next_transaction()
    except FileNotFoundError:
        return _html_response(
            Div(cls="sentinel-feed-row rounded-lg bg-red-900/50 p-3 text-red-200 text-sm")(
                "The card file is not on this server, so the feed cannot start."
            )
        )
    meta = payload.get("_stream_meta", {})
    is_fraud = bool(meta.get("is_fraud"))
    label = meta.get("label", "Live")

    try:
        result = run_inference(payload)
    except Exception as exc:
        return _html_response(
            Div(cls="sentinel-feed-row rounded-lg bg-red-900/50 p-3 text-red-200 text-sm")(str(exc)),
            _kpi_panel(session.metrics),
        )

    session.metrics.apply_tick(
        amount=float(payload.get("amount", 0)),
        decision=result.get("decision", "PASS"),
        is_fraud=is_fraud,
    )

    clean = _clean_payload(payload)
    return _html_response(
        _feed_row(payload, result),
        _kpi_panel(session.metrics),
        _stream_stage(result, clean, stream_sentence(result, is_fraud=is_fraud)),
        render_transaction_result(label, result, clean),
    )


@rt("/stream/stop", methods=["POST"])
def stream_stop(request):
    session = lab_session(_session_id(request))
    session.generator.stop()
    session.metrics.reset()

    return _html_response(
        _stream_controls(running=False),
        _kpi_panel(session.metrics),
        _transaction_feed_container(running=False),
        Div(id="stream-stage", cls="mt-6", hx_swap_oob="true")(
            P("Feed stopped.", cls="sentinel-quiet")
        ),
    )
