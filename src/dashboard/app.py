import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
import joblib

# Streamlit may put only this script's directory on sys.path; add the project
# root so `streamlit run src/dashboard/app.py` can import the src package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR
from src.features.pipeline import FEATURES
from src.optimizer.solver import solve_allocation
from src.agent.assistant import answer_question

st.set_page_config(page_title="Pune Transit Pulse", page_icon="🚌", layout="wide")
st.title("Pune Transit Pulse")
st.warning(
    "SYNTHETIC DATA ONLY — fictional Pune-style routes and generated demand. "
    "Not PMPML data; no real-world accuracy is claimed. Do not use for live dispatch.",
    icon="⚠️",
)


@st.cache_data
def load_table(table_name):
    with sqlite3.connect(DB_PATH) as connection:
        return pd.read_sql_query("SELECT * FROM {}".format(table_name), connection)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def save_decision(action, records):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS dispatch_decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('approve', 'reject', 'edit')),
                assignment_json TEXT NOT NULL
            )"""
        )
        connection.execute(
            "INSERT INTO dispatch_decisions (created_at, action, assignment_json) VALUES (?, ?, ?)",
            (pd.Timestamp.now().isoformat(), action, json.dumps(records, default=str)),
        )
        connection.commit()
    st.cache_data.clear()


required = [
    DB_PATH,
    RAW_DIR / "stop_times.csv",
    PROCESSED_DIR / "best_demand_model.joblib",
    PROCESSED_DIR / "heldout_predictions.csv",
    PROCESSED_DIR / "model_metrics.json",
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    st.info("Generate synthetic data and train a model first: `python -m src.cli gen-data` then `python -m src.cli train`.")
    st.stop()

stop_times = load_table("stop_times")
stops = load_table("stops")
fleet = load_table("fleet")
routes = load_table("routes")
predictions = load_csv(str(PROCESSED_DIR / "heldout_predictions.csv"))
feature_data = load_csv(str(PROCESSED_DIR / "features.csv"))
with (PROCESSED_DIR / "model_metrics.json").open(encoding="utf-8") as handle:
    metrics = json.load(handle)
best_model = metrics["best_model"]
stop_times["timestamp"] = pd.to_datetime(stop_times.timestamp)
predictions["timestamp"] = pd.to_datetime(predictions.timestamp)
feature_data["timestamp"] = pd.to_datetime(feature_data.timestamp)

route_names = dict(zip(routes.route_id, routes.route_name))
route_ids = ["All routes"] + list(routes.route_id)
selected_route = st.sidebar.selectbox(
    "Route filter", route_ids, format_func=lambda value: value if value == "All routes" else route_names[value]
)
route_stops = stops if selected_route == "All routes" else stops.loc[stops.route_id == selected_route]
filtered_data = stop_times if selected_route == "All routes" else stop_times.loc[stop_times.route_id == selected_route]
available_dates = sorted(pd.to_datetime(filtered_data.timestamp).dt.date.unique())
selected_date = st.sidebar.selectbox("Service date", available_dates, index=len(available_dates) - 1)
daily = filtered_data.loc[pd.to_datetime(filtered_data.timestamp).dt.date == selected_date]
available_times = sorted(pd.to_datetime(daily.timestamp).unique())
selected_time = st.sidebar.selectbox(
    "15-minute interval",
    available_times,
    format_func=lambda value: pd.Timestamp(value).strftime("%H:%M"),
    index=len(available_times) - 1,
)

left, right = st.columns([1.3, 1])
with left:
    st.subheader("Stops and fleet")
    selected_fleet = fleet if selected_route == "All routes" else fleet.loc[fleet.route_id == selected_route]
    stop_layer = pdk.Layer(
        "ScatterplotLayer",
        data=route_stops,
        get_position="[longitude, latitude]",
        get_radius=90,
        get_fill_color=[37, 99, 235, 190],
        pickable=True,
    )
    bus_layer = pdk.Layer(
        "ScatterplotLayer",
        data=selected_fleet,
        get_position="[longitude, latitude]",
        get_radius=130,
        get_fill_color=[220, 38, 38, 210],
        pickable=True,
    )
    center_lat = float(route_stops.latitude.mean())
    center_lon = float(route_stops.longitude.mean())
    st.pydeck_chart(
        pdk.Deck(
            layers=[stop_layer, bus_layer],
            initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=11, pitch=0),
            tooltip={"text": "{stop_name}{bus_id}"},
        ),
        use_container_width=True,
    )
    st.caption("Blue markers: fictional stops. Red markers: synthetic bus GPS positions.")
    st.dataframe(selected_fleet[["bus_id", "route_id", "current_stop", "capacity", "occupancy", "status", "gps_age_minutes"]], hide_index=True)

with right:
    st.subheader("Stop detail")
    selected_stop_id = st.selectbox(
        "Stop",
        route_stops.stop_id.tolist(),
        format_func=lambda value: "{} — {}".format(
            value, route_stops.loc[route_stops.stop_id == value, "stop_name"].iloc[0]
        ),
    )
    stop_history = predictions.loc[
        (predictions.stop_id == selected_stop_id)
        & (predictions.timestamp.dt.date == selected_date)
    ].sort_values("timestamp")
    if not stop_history.empty:
        chart = stop_history[["timestamp", "target_boardings", best_model]].rename(
            columns={"target_boardings": "Observed", best_model: "Predicted"}
        ).set_index("timestamp")
        st.line_chart(chart)
        selected_row = stop_history.loc[stop_history.timestamp == pd.Timestamp(selected_time)]
        if not selected_row.empty:
            row = selected_row.iloc[0]
            spread = float(row[["linear_regression", "random_forest", "xgboost"]].std())
            st.metric("Forecast at selected interval", "{:.1f}".format(row[best_model]), "passengers / 15 min")
            st.caption("Model disagreement (std. dev.): {:.2f}; descriptive only, not a calibrated interval.".format(spread))
            matching_features = feature_data.loc[
                (feature_data.stop_id == selected_stop_id)
                & (feature_data.timestamp == pd.Timestamp(selected_time))
            ]
            if not matching_features.empty:
                classifier = joblib.load(PROCESSED_DIR / "demand_classifier.joblib")["model"]
                label = classifier.predict(matching_features[FEATURES])[0]
                st.write("Training-tertile demand class:", str(label))
    else:
        st.info("No held-out forecast is available for this stop and selected date.")

st.divider()
st.subheader("Dispatch allocation")
st.caption(
    "Recommendations use the selected route and 15-minute interval. "
    "Capacity, route, GPS-freshness and ETA constraints are enforced; dispatcher review is required."
)
if st.button("Generate recommendations", type="primary"):
    scenario = predictions.loc[
        (predictions.timestamp == pd.Timestamp(selected_time))
        & (predictions.route_id.isin(route_stops.route_id.unique()))
    ].copy()
    scenario["predicted_boardings"] = scenario[best_model]
    scenario = scenario[["stop_id", "route_id", "predicted_boardings"]]
    allocation_fleet = fleet.loc[fleet.route_id.isin(route_stops.route_id.unique())].copy()
    allocation_stops = stops.loc[stops.route_id.isin(route_stops.route_id.unique())].copy()
    allocation_routes = routes.loc[routes.route_id.isin(route_stops.route_id.unique())].copy()
    st.session_state["allocation"] = solve_allocation(
        scenario, allocation_fleet, allocation_stops, allocation_routes
    )

allocation = st.session_state.get("allocation")
if allocation:
    st.write("Solver status:", allocation["status"])
    if allocation["reason"]:
        st.info(allocation["reason"])
    st.write(
        "Forecast load: **{}** · uncovered: **{}**".format(
            allocation["total_forecast_demand"], allocation["total_unmet_demand"]
        )
    )
    records = allocation["assignments"]
    if records:
        edit_mode = st.checkbox("Edit recommendation rows before saving", key="edit_mode")
        editable = pd.DataFrame(records)
        display_columns = [
            "bus_id", "stop_id", "route_id", "forecast_demand",
            "capacity", "eta_minutes", "distance_km", "rationale",
        ]
        edited = st.data_editor(
            editable[display_columns],
            hide_index=True,
            disabled=not edit_mode,
            key="assignment_editor",
            use_container_width=True,
        )
        approve, reject, save_edit = st.columns(3)
        if approve.button("Approve", disabled=edit_mode):
            save_decision("approve", records)
            st.success("Approval logged to SQLite.")
        if reject.button("Reject", disabled=edit_mode):
            save_decision("reject", records)
            st.warning("Rejection logged to SQLite.")
        if save_edit.button("Save edits", disabled=not edit_mode):
            edited_records = edited.to_dict(orient="records")
            save_decision("edit", edited_records)
            st.success("Edited recommendation logged to SQLite.")
    else:
        st.info("No feasible dispatch assignment was produced.")

with st.expander("Synthetic-data model metrics"):
    st.caption(
        "Held-out synthetic test results. The forecast model was selected using validation MAE; "
        "these scores do not claim real-world accuracy."
    )
    score_rows = []
    for model_name, model_metrics in metrics["models"].items():
        score_rows.append(
            {
                "Model": model_name.replace("_", " ").title(),
                "Selection": "Selected" if model_name == best_model else "",
                "MAE": model_metrics["mae"],
                "RMSE": model_metrics["rmse"],
                "R²": model_metrics["r2"],
            }
        )
    naive_metrics = metrics["seasonal_naive"]
    score_rows.append(
        {
            "Model": "Seasonal naive (previous day)",
            "Selection": "",
            "MAE": naive_metrics["mae"],
            "RMSE": naive_metrics["rmse"],
            "R²": naive_metrics["r2"],
        }
    )
    st.dataframe(
        pd.DataFrame(score_rows).style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R²": "{:.3f}"}),
        hide_index=True,
        use_container_width=True,
    )
    detail_options = ["Per stop", "Time of day"]
    detail_type = st.selectbox("Metric breakdown", detail_options, key="metric_breakdown")
    model_options = ["Seasonal naive"] + list(metrics["models"])
    selected_metric_model = st.selectbox(
        "Breakdown for",
        model_options,
        index=model_options.index(best_model),
        format_func=lambda value: (
            "Seasonal naive (previous day)" if value == "Seasonal naive" else value.replace("_", " ").title()
        ),
        key="metric_model",
    )
    selected_metrics = (
        naive_metrics if selected_metric_model == "Seasonal naive" else metrics["models"][selected_metric_model]
    )
    breakdown_key = "per_stop" if detail_type == "Per stop" else "per_time_of_day"
    breakdown_frame = (
        pd.DataFrame.from_dict(selected_metrics[breakdown_key], orient="index")
        .rename_axis("Stop" if detail_type == "Per stop" else "Period")
        .reset_index()
    )
    st.dataframe(
        breakdown_frame.style.format({"mae": "{:.3f}", "rmse": "{:.3f}", "r2": "{:.3f}"}),
        hide_index=True,
        use_container_width=True,
    )

with st.expander("GenAI operator assistant"):
    st.caption(
        "Tool-using, grounded assistant. It can explain synthetic forecasts, bus status, policy "
        "documentation, and CP-SAT results. It cannot invent passenger counts or alter solver constraints."
    )
    try:
        genai_enabled = bool(
            st.secrets.get("OPENAI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
        )
    except Exception:
        genai_enabled = False
    if genai_enabled:
        st.success("Provider-backed GenAI is enabled.")
    else:
        st.info(
            "Local grounded mode is active. Set Streamlit secret OPENAI_API_KEY "
            "or GEMINI_API_KEY (and optionally OPENAI_BASE_URL and OPENAI_MODEL) "
            "to enable natural-language provider responses."
        )
    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Ask about a synthetic stop forecast, bus status, allocation policy, "
                    "or the CP-SAT recommendation."
                ),
            }
        ]
    for message in st.session_state["assistant_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    assistant_prompt = st.chat_input("Ask the operator assistant", key="operator_chat")
    if assistant_prompt:
        st.session_state["assistant_messages"].append(
            {"role": "user", "content": assistant_prompt}
        )
        with st.chat_message("user"):
            st.markdown(assistant_prompt)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving verified facts..."):
                assistant_reply = answer_question(assistant_prompt)
            st.markdown(assistant_reply)
        st.session_state["assistant_messages"].append(
            {"role": "assistant", "content": assistant_reply}
        )
