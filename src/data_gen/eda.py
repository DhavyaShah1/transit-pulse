from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import PROCESSED_DIR, RAW_DIR


def create_eda(stop_times: pd.DataFrame, output_dir: Path = PROCESSED_DIR) -> Path:
    """Save reproducible demand plots and a brief structure summary."""
    plot_dir = output_dir / "eda"
    plot_dir.mkdir(parents=True, exist_ok=True)
    data = stop_times.copy()
    data["timestamp"] = pd.to_datetime(data.timestamp)
    data["hour"] = data.timestamp.dt.hour
    data["is_weekend"] = data.timestamp.dt.dayofweek >= 5

    hourly = data.groupby(["stop_name", "hour"], as_index=False).boardings.mean()
    plt.figure(figsize=(13, 6))
    for stop_name, subset in hourly.groupby("stop_name"):
        plt.plot(subset.hour, subset.boardings, alpha=0.48, linewidth=1, label=stop_name)
    plt.title("Synthetic mean hourly boardings per stop")
    plt.xlabel("Hour of day")
    plt.ylabel("Mean boardings per 15-minute interval")
    plt.xticks(range(0, 24, 2))
    plt.tight_layout()
    plt.savefig(plot_dir / "hourly_demand_per_stop.png", dpi=140)
    plt.close()

    weekend = data.groupby(["is_weekend", "hour"], as_index=False).boardings.mean()
    plt.figure(figsize=(10, 5))
    for is_weekend, group in weekend.groupby("is_weekend"):
        plt.plot(group.hour, group.boardings, marker="o", label="Weekend" if is_weekend else "Weekday")
    plt.title("Synthetic weekday vs weekend demand")
    plt.xlabel("Hour of day")
    plt.ylabel("Mean boardings per 15-minute interval")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "weekday_weekend.png", dpi=140)
    plt.close()

    route_totals = data.groupby("route_id").boardings.sum().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    route_totals.plot(kind="bar", color="#3b82f6")
    plt.title("Synthetic boardings by route")
    plt.xlabel("Fictional route")
    plt.ylabel("Total boardings")
    plt.tight_layout()
    plt.savefig(plot_dir / "route_totals.png", dpi=140)
    plt.close()

    heatmap = data.pivot_table(index="stop_name", columns="hour", values="boardings", aggfunc="mean")
    plt.figure(figsize=(14, 8))
    sns.heatmap(heatmap, cmap="YlOrRd", cbar_kws={"label": "Mean boardings / 15 min"})
    plt.title("Synthetic stop × hour demand heatmap")
    plt.xlabel("Hour of day")
    plt.ylabel("Fictional stop")
    plt.tight_layout()
    plt.savefig(plot_dir / "stop_hour_heatmap.png", dpi=140)
    plt.close()

    peaks = data.groupby("hour").boardings.mean()
    weekday_mean = data.loc[~data.is_weekend].boardings.mean()
    weekend_mean = data.loc[data.is_weekend].boardings.mean()
    summary = (
        "# EDA summary\n\n"
        "**Synthetic data only; no real-world accuracy is claimed.**\n\n"
        "- Rows: {:,} stop-interval observations across {} fictional stops and {} routes.\n"
        "- Mean weekday boardings: {:.2f}; weekend: {:.2f} per stop-interval.\n"
        "- Strongest mean hour: {:02d}:00 ({:.2f} boardings per 15-minute interval).\n"
        "- Event-spike share: {:.2%}; rain share: {:.2%}.\n\n"
        "The generated series has learnable structure by construction: morning/evening peaks, lower weekend demand, route/stop multipliers, occasional events, rain suppression, and temporal autocorrelation. These patterns demonstrate pipeline behavior only; they are not fitted to PMPML observations.\n"
    ).format(
        len(data),
        data.stop_id.nunique(),
        data.route_id.nunique(),
        weekday_mean,
        weekend_mean,
        int(peaks.idxmax()),
        peaks.max(),
        data.event_spike.mean(),
        data.weather_rain.mean(),
    )
    summary_path = output_dir / "eda_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    return plot_dir


if __name__ == "__main__":
    create_eda(pd.read_csv(RAW_DIR / "stop_times.csv"))
