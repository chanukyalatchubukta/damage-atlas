import numpy as np

HAZARDS = [
    "Unknown",
    "Wildfire",
    "Hurricane",
    "Flood",
    "Earthquake",
    "Tsunami",
    "Volcano",
]
EVENT_TYPES = {
    "socal-fire": "Wildfire",
    "santa-rosa-wildfire": "Wildfire",
    "hurricane-harvey": "Hurricane",
    "hurricane-matthew": "Hurricane",
    "hurricane-michael": "Hurricane",
    "hurricane-florence": "Hurricane",
    "midwest-flooding": "Flood",
    "mexico-earthquake": "Earthquake",
    "palu-tsunami": "Tsunami",
    "guatemala-volcano": "Volcano",
}


def adjust(scores, hazards, config):
    multipliers = np.array(
        [config["ratios"].get(h, [1.0, 1.0, 1.0, 1.0]) for h in hazards]
    )
    adjusted = scores * multipliers ** config["strength"]
    return adjusted / adjusted.sum(axis=1, keepdims=True)
