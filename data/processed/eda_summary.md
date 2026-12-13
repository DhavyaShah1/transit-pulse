# EDA summary

**Synthetic data only; no real-world accuracy is claimed.**

- Rows: 172,800 stop-interval observations across 30 fictional stops and 5 routes.
- Mean weekday boardings: 1.98; weekend: 1.35 per stop-interval.
- Strongest mean hour: 17:00 (3.86 boardings per 15-minute interval).
- Event-spike share: 2.01%; rain share: 11.02%.

The generated series has learnable structure by construction: morning/evening peaks, lower weekend demand, route/stop multipliers, occasional events, rain suppression, and temporal autocorrelation. These patterns demonstrate pipeline behavior only; they are not fitted to PMPML observations.
