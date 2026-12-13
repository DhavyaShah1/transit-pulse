import re
import os
import json
import urllib.request
import urllib.error

import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR, ROOT
from src.models.inference import forecast_latest
from src.optimizer.solver import solve_allocation


NOTICE = "Synthetic demonstration only; not PMPML data or a real-world recommendation."


def _get_genai_config():
    """Read optional provider configuration from environment variables.

    Streamlit Community Cloud can define OPENAI_API_KEY or GEMINI_API_KEY as a
    secret. Gemini and OpenAI-compatible providers use the same chat-completions
    interface. The app remains usable without a key via grounded local text.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    provider = "openai"
    try:
        import streamlit as st

        if not api_key:
            api_key = st.secrets.get("OPENAI_API_KEY")
        if not api_key:
            api_key = st.secrets.get("GEMINI_API_KEY")
            if api_key:
                provider = "gemini"
    except Exception:
        pass
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            provider = "gemini"
    base_url_default = (
        "https://generativelanguage.googleapis.com/v1beta/openai"
        if provider == "gemini"
        else "https://api.openai.com/v1"
    )
    model_default = "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"
    return {
        "api_key": api_key,
        "provider": provider,
        "base_url": os.getenv("OPENAI_BASE_URL", base_url_default).rstrip("/"),
        "model": os.getenv("OPENAI_MODEL", model_default),
    }


def generate_grounded_response(question: str, facts: str) -> str:
    """Use an optional LLM only to explain verified tool/retrieval facts."""
    config = _get_genai_config()
    if not config["api_key"]:
        return facts
    system = (
        "You are a grounded transit operations assistant. Explain only the verified facts "
        "provided in the user message. Never estimate, invent, or complete passenger counts. "
        "Never recommend bypassing maintenance, stale-GPS, capacity, route, or ETA constraints. "
        "If the facts say data is missing, say data is missing. End with: Synthetic demonstration only."
    )
    payload = {
        "model": config["model"],
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": "Operator question:\n{}\n\nVerified facts from tools/document retrieval:\n{}\n\nWrite a concise operator-friendly explanation.".format(
                    question, facts
                ),
            },
        ],
    }
    request = urllib.request.Request(
        "{}/chat/completions".format(config["base_url"]),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": "Bearer {}".format(config["api_key"]),
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        if not content:
            return facts
        if "synthetic demonstration" not in content.lower():
            content = "{} Synthetic demonstration only.".format(content)
        return content
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError):
        return "GenAI provider unavailable; using verified local data instead.\n{}".format(facts)


def get_stop_forecast(stop_query: str) -> str:
    stops = pd.read_csv(RAW_DIR / "stops.csv")
    match = stops.loc[
        (stops.stop_id.str.lower() == stop_query.lower())
        | (stops.stop_name.str.lower() == stop_query.lower())
    ]
    if match.empty:
        return "Stop is not present in the synthetic reference data; no count is available."
    forecasts = forecast_latest(pd.read_csv(RAW_DIR / "stop_times.csv"))
    row = forecasts.loc[forecasts.stop_id == match.iloc[0].stop_id].iloc[0]
    return (
        "{} ({}): forecast {:.1f} passengers for {}; class {}, model spread {:.2f} (not calibrated)."
    ).format(
        row.stop_name,
        row.stop_id,
        row.predicted_boardings,
        row.timestamp,
        row.demand_class,
        row.uncertainty,
    )


def get_bus_status(bus_query: str) -> str:
    fleet = pd.read_csv(RAW_DIR / "fleet.csv")
    match = fleet.loc[fleet.bus_id.str.lower() == bus_query.lower()]
    if match.empty:
        return "Bus is not present in the synthetic fleet; status is unavailable."
    row = match.iloc[0]
    return "{}: status {}, route {}, current stop {}, occupancy {}/{}; GPS age {} min.".format(
        row.bus_id, row.status, row.route_id, row.current_stop, row.occupancy, row.capacity, row.gps_age_minutes
    )


def run_allocation_solver() -> str:
    stop_times = pd.read_csv(RAW_DIR / "stop_times.csv")
    fleet = pd.read_csv(RAW_DIR / "fleet.csv")
    stops = pd.read_csv(RAW_DIR / "stops.csv")
    routes = pd.read_csv(RAW_DIR / "routes.csv")
    forecasts = forecast_latest(stop_times)
    result = solve_allocation(forecasts, fleet, stops, routes)
    if not result["assignments"]:
        return "Solver status {}. {} Unmet synthetic demand: {}.".format(
            result["status"], result["reason"], result["total_unmet_demand"]
        )
    details = [
        "{} → {} (ETA {} min; forecast {}): {}".format(
            item["bus_id"], item["stop_id"], item["eta_minutes"], item["forecast_demand"], item["rationale"]
        )
        for item in result["assignments"]
    ]
    return "Solver status {}. Unmet synthetic demand {}. {}".format(
        result["status"], result["total_unmet_demand"], " ".join(details)
    )


def _retrieve(query: str, top_k: int = 2):
    docs = []
    for path in (ROOT / "docs" / "data_dictionary.md", ROOT / "docs" / "dispatch_policy.md"):
        if path.exists():
            docs.extend((path.name, line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for filename, line in docs:
        tokens = set(re.findall(r"[a-z0-9]+", line.lower()))
        score = len(words & tokens)
        if score:
            scored.append((score, filename, line))
    return [(filename, line) for score, filename, line in sorted(scored, reverse=True)[:top_k]]


def answer_question(query: str) -> str:
    """Route questions only to the documented local data tools or retrieved docs."""
    lowered = query.lower()
    answer = None
    if any(token in lowered for token in ("allocate", "dispatch", "assign buses", "solver")):
        answer = run_allocation_solver()
    elif "bus" in lowered and any(token in lowered for token in ("status", "where", "gps")):
        fleet = pd.read_csv(RAW_DIR / "fleet.csv")
        bus_id = next((value for value in fleet.bus_id if value.lower() in lowered), None)
        if bus_id is None:
            match = re.search(r"\bbus\s+([a-z0-9_-]+)", lowered)
            bus_id = match.group(1).upper() if match else None
        answer = get_bus_status(bus_id) if bus_id else "Please use a known synthetic bus ID; no matching bus was specified."
    elif any(token in lowered for token in ("forecast", "demand", "boardings")):
        stops = pd.read_csv(RAW_DIR / "stops.csv")
        stop_id = next((value for value in stops.stop_id if value.lower() in lowered), None)
        stop_name = next((value for value in stops.stop_name if value.lower() in lowered), None)
        stop_query = stop_id or stop_name
        answer = get_stop_forecast(stop_query) if stop_query else "Please specify a known stop ID or exact synthetic stop name."
    if answer is not None:
        facts = "{} {}".format(answer, NOTICE)
        return generate_grounded_response(query, facts)
    snippets = _retrieve(query)
    if snippets:
        facts = "Retrieved project documentation:\n" + "\n".join(
            "- {}: {}".format(filename, line) for filename, line in snippets
        ) + "\n" + NOTICE
        return generate_grounded_response(query, facts)
    facts = (
        "I can retrieve documented synthetic-data definitions, stop forecasts, bus status, or run the constrained "
        "allocation solver. The requested information is not available in the local data or policy documents; "
        "I will not invent passenger counts or override solver constraints. " + NOTICE
    )
    return generate_grounded_response(query, facts)
