"""Versioned rule index. Zone weights describe baseline exposure, not probabilities."""
VERSION = "event-zone-v2"
EVENT, ZONE, ZONE_ONLY = 0.70, 0.30, 0.40


def index(event: float, zone: float) -> float:
    value = event * EVENT + zone * ZONE if event > 0 and zone > 0 else event if event > 0 else zone * ZONE_ONLY
    return round(min(value, 1.0), 4)


ZONE_BASE_RISK: dict[str, float] = {
    # Conflict zones — highest base risk
    "Ukraine War Zone":           0.90,
    "Gaza / Southern Israel":     0.95,
    "Yemen":                      0.80,
    "Sudan / Darfur":             0.75,
    "Afghanistan":                0.70,
    "Somalia / Horn of Africa":   0.65,
    "Syria / Northern Iraq":      0.65,
    "Myanmar Conflict Zone":      0.55,
    "Eastern Libya":              0.55,
    "Sahel Region":               0.50,

    # Maritime / chokepoints — elevated risk
    "Red Sea / Bab el-Mandeb":    0.70,
    "Bab el-Mandeb Shipping Advisory Area": 0.68,
    "Strait of Hormuz":           0.65,
    "Hormuz Tanker Disruption Area": 0.66,
    "Gulf of Aden":               0.60,
    "Black Sea":                  0.55,
    "South China Sea":            0.40,
    "Taiwan Strait":              0.45,
    "Suez Canal":                 0.30,
    "Strait of Malacca":          0.20,
    "Panama Canal":               0.15,

    # Sanctions zones
    "North Korea Buffer":         0.80,
    "Iran Sanctions Zone":        0.60,
    "Crimea / Annexed Territories": 0.70,

    # Log10: Airspace zones (AIR-only)
    "Ukraine Airspace Closure":   0.95,
    "Iran-Iraq Missile Corridor": 0.75,
    "Eastern Mediterranean NOTAM": 0.50,
    "Red Sea Drone Corridor":     0.60,
    "Persian Gulf Air Defense Corridor": 0.45,
}


def band(score: float) -> str:
    if score < 0.25: return "LOW"
    if score < 0.50: return "MEDIUM"
    if score < 0.75: return "HIGH"
    return "CRITICAL"
