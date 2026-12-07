"""Domain profiles. Each domain sets defaults for loaders, alignment, thresholds and caveats.

Validate every domain separately before trusting its output (see docs/ROADMAP.md).
"""

DOMAINS = {
    "industrial": {
        "label": "Industrial inspection",
        "formats": ["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        "align": True,
        "diff_threshold": 0.12,      # 0-1 change level considered "changed"
        "min_region_px": 150,
        "anomaly_sensitivity": 0.7,
        "caveat": "Highlights are visual observations, not proof of cause. Validate on your own parts.",
    },
    "satellite": {
        "label": "Satellite / remote sensing",
        "formats": ["jpg", "jpeg", "png", "tif", "tiff"],
        "align": True,
        "diff_threshold": 0.18,
        "min_region_px": 400,
        "anomaly_sensitivity": 0.6,
        "caveat": "Plain image differencing. Clouds, shadows and season cause false changes; "
                  "use co-registered, cloud-masked scenes. GeoTIFF georeferencing is not parsed yet.",
    },
    "medical": {
        "label": "Medical imaging (research only)",
        "formats": ["jpg", "jpeg", "png", "tif", "tiff"],
        "align": True,
        "diff_threshold": 0.15,
        "min_region_px": 200,
        "anomaly_sensitivity": 0.6,
        "caveat": "Research assistance only. Not for diagnosis. Requires expert review. "
                  "Use de-identified, license-cleared data. DICOM/NIfTI loading is not implemented yet.",
    },
    "general": {
        "label": "General",
        "formats": ["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        "align": True,
        "diff_threshold": 0.15,
        "min_region_px": 150,
        "anomaly_sensitivity": 0.7,
        "caveat": "Highlights are visual observations, not proof of cause.",
    },
}


def get_domain(name: str) -> dict:
    return DOMAINS.get(name) or DOMAINS["general"]
