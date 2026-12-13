# Synthetic dispatch policy (prototype)

Recommendations are not live dispatch instructions. All fleet and demand information in the demo is synthetic.

- A bus can receive at most one stop assignment.
- A bus is eligible only when it is active, its GPS age is within the configured maximum, it serves the requested route, and route travel time is within the configured ETA limit.
- Assigned capacity can cover, but never exceed, the forecast load used by the objective. Uncovered forecast load is reported as unmet demand.
- The CP-SAT objective trades passenger-load coverage against deadheading distance using explicit configurable weights. It does not silently relax eligibility or ETA limits.
- No eligible candidate is reported as a reason; the optimizer does not invent a fallback recommendation.
- A dispatcher must review every result. Approval, rejection and edited recommendations are written to SQLite for demonstration feedback tracking.

For production, policy owners must define validated vehicle capacity/occupancy semantics, live ETA constraints, service priorities, accessibility and safety rules, and authorized data provenance.
