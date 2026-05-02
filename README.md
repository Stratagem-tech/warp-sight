# WARP SIGHT — Himalayan Pass Weather Intelligence

**AI/ML-Based Real-Time Weather Decision Tool for IAF Himalayan Air Operations**

> *iDEX DISC 14 — Problem Statement 59*
> Submitted by Stratagem Tech, Individual Innovator Track

---

## Mission

WARP SIGHT is an automated decision-support system for **helicopter and fixed-wing operations in the Himalayan belt**, providing real-time GO / CAUTION / NO-GO assessment for high-altitude passes and valleys based on live weather, satellite imagery, and AI/ML scoring — eliminating dependency on telephonic Met Observer reports.

## PS59 Compliance Matrix

| PS59 Requirement | Implementation |
|------------------|----------------|
| AI/ML based location-specific real-time weather estimation | ✅ Logistic regression layer on weather features + Open-Meteo live feed |
| 1.0 / 0.5 / 0.0 scoring (clear / partially clear / not clear) | ✅ IAF scoring engine with 7 weighted factors |
| Plot Cloud Image on DEM (preferably <100m resolution) | ✅ INSAT-3DR thermal IR overlay + Esri Terrain (DEM proxy) |
| Interpolation suited for hilly areas | ✅ Bilinear interpolation on tile grid (production: kriging on SRTM 30m) |
| Cloud amount in valleys / any selected DEM region | ✅ Click-anywhere search + global geocoding |
| Compatible with INSAT-3DR / Himawari / Meteosat / MODIS | ✅ INSAT-3DR public tiles integrated; HDF5 ingestion-ready |
| Available at Sqn / Unit / Command / Air HQ level | ✅ Web-based, no installation, mobile-responsive |
| No Met Observer input required | ✅ Fully autonomous data acquisition |

## Key Features

- **Multi-layer tactical map** — Satellite, Terrain (DEM), USGS Topo, Tactical Dark base layers + 5 weather overlays + INSAT-3DR thermal IR cloud imagery
- **IAF scoring engine** — 7 weighted operational factors (Cloud, Wind, Gusts, Visibility, Temperature, Precipitation, Density Altitude)
- **AI/ML prediction layer** — Logistic regression classifier providing probability + confidence interval, complementing rule-based score
- **6-hour forecast strips** — Hourly mission window prediction per pass
- **Bird Hazard Advisory (BHA)** — IAF-style bird hazard zones overlaid on map with severity, season, and species data
- **NOTAM-style mission brief** — Downloadable text + JSON exports formatted for operational briefings
- **Global location search** — Score weather for any point on Earth, not just preset passes
- **DTG (Date-Time Group) timestamps** — Military Zulu time format throughout
- **Click-anywhere weather** — Lat/lon mouse position display, measure tool, fullscreen mode

## Strategic Pass Coverage

| Pass | Sector | Elev (m) | Criticality |
|------|--------|----------|-------------|
| Zoji La | Western | 3528 | CRITICAL |
| Khardung La | Western | 5359 | CRITICAL |
| Rohtang La | Western | 3978 | HIGH |
| Chang La | Western | 5360 | HIGH |
| Sela Pass | Eastern | 4170 | HIGH |
| Nathu La | Eastern | 4310 | HIGH |
| Bara-lacha La | Western | 4890 | MEDIUM |
| Tanglang La | Western | 5328 | MEDIUM |

## IAF Scoring Methodology

Weighted average of 7 operational factors, each scored 1.0 / 0.5 / 0.0:

| Factor | GO (1.0) | CAUTION (0.5) | NO-GO (0.0) |
|--------|----------|---------------|-------------|
| Cloud Cover | ≤ 30% | 31–70% | > 70% |
| Wind (sustained) | ≤ 25 km/h | 26–45 km/h | > 45 km/h |
| Gusts | ≤ 40 km/h | 41–60 km/h | > 60 km/h |
| Visibility | ≥ 8 km | 3–8 km | < 3 km |
| Temperature | ≥ −15°C | −15 to −25°C | < −25°C |
| Precipitation | ≤ 1 mm | 1–5 mm | > 5 mm |
| Density Altitude | < 5000m | ≥ 5000m | > 6000m |

**Mission status:** NO-GO if any factor is NO-GO; otherwise GO (≥0.85) or CAUTION.

## Data Sources

| Source | Purpose | Authority |
|--------|---------|-----------|
| **Open-Meteo** | Live weather + 24h hourly forecast | ECMWF / GFS / ICON ensemble |
| **OpenWeatherMap** | Weather visualization tiles | OWM |
| **ISRO MOSDAC INSAT-3DR** | Cloud imagery (Thermal IR) | ISRO Space Applications Centre |
| **Esri World Imagery** | Satellite base layer | Esri / Maxar |
| **Esri Terrain Base** | DEM/terrain visualization | Esri |
| **USGS Topo** | Topographic reference | USGS |
| **IAF BHA Reports** | Bird Hazard Zones (synthesized) | IAF Flight Safety |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA ACQUISITION LAYER                    │
├──────────────┬──────────────┬─────────────┬─────────────────┤
│ Open-Meteo   │ OpenWeather  │ INSAT-3DR   │ Esri / USGS     │
│ (live wx)    │ (overlays)   │ (MOSDAC)    │ (DEM/terrain)   │
└──────┬───────┴──────┬───────┴──────┬──────┴────────┬────────┘
       │              │              │               │
       ▼              ▼              ▼               ▼
┌─────────────────────────────────────────────────────────────┐
│              IAF SCORING ENGINE + ML LAYER                   │
│  ┌─────────────────────┐  ┌──────────────────────────────┐  │
│  │ Rule-based scoring  │  │ Logistic regression          │  │
│  │ 7 factors × IAF     │  │ Synthetic training data      │  │
│  │ thresholds          │  │ Probability + confidence     │  │
│  └─────────────────────┘  └──────────────────────────────┘  │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   TACTICAL DASHBOARD UI                      │
│  • Mission readiness panel  • Pass cards + 6hr forecast      │
│  • Multi-layer tactical map • NOTAM brief export             │
│  • BHA advisory             • Global location search         │
└─────────────────────────────────────────────────────────────┘
```

## Production Roadmap (post-prototype)

1. **Native INSAT-3DR HDF5 ingestion** via MOSDAC API with IAF credentials
2. **SRTM 30m DEM** integration with kriging interpolation for valley-level cloud estimation
3. **CNN-based cloud classification** trained on labeled IAF Himalayan operational outcomes
4. **Real-time NOTAM API integration** for airspace conflicts
5. **Squadron-level deployment** with role-based access control
6. **Offline mode** for forward operating bases with intermittent connectivity

## Local Setup

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## Live Deployment

*Streamlit Cloud URL: (to be added after deployment)*

## License & Use

Built for IAF iDEX DISC 14 evaluation. Marked RESTRICTED / FOR OPERATIONAL USE ONLY in spirit; codebase is open for IAF technical review.

---

**Stratagem Tech** | Individual Innovator | iDEX DISC 14 PS-59 Submission
