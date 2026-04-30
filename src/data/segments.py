"""
Latent consumer segments + dietary patterns. These are the *true* generative
factors driving purchase patterns in the synthetic dataset, which gives the
GNN a real signal to learn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class ConsumerSegment:
    """A latent purchase-driving segment."""
    name: str
    base_share: float                       # population prior
    category_affinity: Dict[str, float]     # multiplier on category sample weight
    nutri_score_tilt: Dict[str, float]      # multiplier per nutri-score letter
    age_bias: tuple = (None, None)          # (mean, std); None = no bias
    constraints: List[str] = field(default_factory=list)
    notes: str = ""


# A consumer can belong to multiple segments simultaneously (multi-label),
# with sampling weights derived from base_share and noise.
SEGMENTS: List[ConsumerSegment] = [
    ConsumerSegment(
        name="coffee_loyalist",
        base_share=0.32,
        category_affinity={"Coffee": 3.4, "Confectionery": 1.2, "Culinary": 0.9, "Pet Care": 1.0,
                            "Infant Nutrition": 0.7, "Health Science": 0.95},
        nutri_score_tilt={"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0},
        age_bias=(38, 12),
        notes="Daily coffee drinkers, broad demographic.",
    ),
    ConsumerSegment(
        name="health_conscious",
        base_share=0.18,
        category_affinity={"Coffee": 1.0, "Confectionery": 0.4, "Culinary": 1.3, "Pet Care": 1.0,
                            "Infant Nutrition": 1.1, "Health Science": 3.2},
        nutri_score_tilt={"A": 2.2, "B": 1.6, "C": 1.0, "D": 0.5, "E": 0.25},
        age_bias=(42, 13),
        notes="Looks for low sugar, high protein, organic.",
    ),
    ConsumerSegment(
        name="parent_with_young_children",
        base_share=0.14,
        category_affinity={"Coffee": 1.4, "Confectionery": 1.6, "Culinary": 1.5, "Pet Care": 1.0,
                            "Infant Nutrition": 4.5, "Health Science": 0.8},
        nutri_score_tilt={"A": 1.4, "B": 1.2, "C": 1.0, "D": 0.9, "E": 0.7},
        age_bias=(33, 6),
        notes="Drives 80%+ of infant nutrition purchases.",
    ),
    ConsumerSegment(
        name="pet_owner_dog",
        base_share=0.16,
        category_affinity={"Coffee": 1.0, "Confectionery": 1.0, "Culinary": 1.0, "Pet Care": 4.0,
                            "Infant Nutrition": 0.6, "Health Science": 0.9},
        nutri_score_tilt={"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0},
        age_bias=(45, 14),
        notes="Buys dog food (Purina ONE/Pro Plan, Beneful).",
    ),
    ConsumerSegment(
        name="pet_owner_cat",
        base_share=0.18,
        category_affinity={"Coffee": 1.0, "Confectionery": 1.0, "Culinary": 1.0, "Pet Care": 3.6,
                            "Infant Nutrition": 0.6, "Health Science": 0.9},
        nutri_score_tilt={"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0},
        age_bias=(43, 14),
        notes="Buys cat food (Felix, Friskies, Gourmet).",
    ),
    ConsumerSegment(
        name="indulgence_seeker",
        base_share=0.22,
        category_affinity={"Coffee": 1.1, "Confectionery": 3.8, "Culinary": 0.9, "Pet Care": 1.0,
                            "Infant Nutrition": 0.7, "Health Science": 0.6},
        nutri_score_tilt={"A": 0.5, "B": 0.7, "C": 1.0, "D": 1.4, "E": 1.7},
        age_bias=(28, 11),
        notes="High Confectionery share, younger.",
    ),
    ConsumerSegment(
        name="convenience_cooker",
        base_share=0.24,
        category_affinity={"Coffee": 1.1, "Confectionery": 1.0, "Culinary": 3.0, "Pet Care": 1.0,
                            "Infant Nutrition": 0.9, "Health Science": 0.9},
        nutri_score_tilt={"A": 0.9, "B": 1.0, "C": 1.1, "D": 1.0, "E": 0.9},
        age_bias=(35, 12),
        notes="Maggi noodles, Buitoni, instant solutions.",
    ),
    ConsumerSegment(
        name="plant_forward",
        base_share=0.09,
        category_affinity={"Coffee": 1.1, "Confectionery": 0.8, "Culinary": 2.6, "Pet Care": 0.7,
                            "Infant Nutrition": 0.8, "Health Science": 1.6},
        nutri_score_tilt={"A": 1.6, "B": 1.3, "C": 1.0, "D": 0.7, "E": 0.5},
        age_bias=(32, 10),
        notes="Garden Gourmet adopters, plant-based skewed.",
    ),
    ConsumerSegment(
        name="senior_nutrition",
        base_share=0.07,
        category_affinity={"Coffee": 1.2, "Confectionery": 0.7, "Culinary": 1.0, "Pet Care": 1.0,
                            "Infant Nutrition": 0.4, "Health Science": 3.0},
        nutri_score_tilt={"A": 1.5, "B": 1.2, "C": 1.0, "D": 0.8, "E": 0.6},
        age_bias=(67, 8),
        notes="Boost, Compleat, supplements.",
    ),
]


# Country-level brand affinity multipliers (rough cultural patterns)
# Numbers are multipliers on (country, category) joint probability.
COUNTRY_CATEGORY_BIAS: Dict[str, Dict[str, float]] = {
    "DE": {"Coffee": 1.20, "Confectionery": 1.10, "Culinary": 0.95, "Pet Care": 1.10,
           "Infant Nutrition": 1.00, "Health Science": 1.05},
    "FR": {"Coffee": 1.10, "Confectionery": 1.20, "Culinary": 1.10, "Pet Care": 1.15,
           "Infant Nutrition": 1.05, "Health Science": 0.95},
    "IT": {"Coffee": 1.45, "Confectionery": 0.90, "Culinary": 1.30, "Pet Care": 0.95,
           "Infant Nutrition": 0.95, "Health Science": 0.90},
    "ES": {"Coffee": 1.15, "Confectionery": 1.00, "Culinary": 1.10, "Pet Care": 1.00,
           "Infant Nutrition": 1.00, "Health Science": 0.95},
    "UK": {"Coffee": 0.90, "Confectionery": 1.30, "Culinary": 1.00, "Pet Care": 1.20,
           "Infant Nutrition": 0.95, "Health Science": 1.10},
    "PL": {"Coffee": 1.05, "Confectionery": 1.15, "Culinary": 1.10, "Pet Care": 0.85,
           "Infant Nutrition": 1.05, "Health Science": 0.85},
    "NL": {"Coffee": 1.20, "Confectionery": 1.00, "Culinary": 0.95, "Pet Care": 1.05,
           "Infant Nutrition": 1.00, "Health Science": 1.10},
    "BE": {"Coffee": 1.15, "Confectionery": 1.20, "Culinary": 1.00, "Pet Care": 1.00,
           "Infant Nutrition": 1.00, "Health Science": 1.00},
    "AT": {"Coffee": 1.20, "Confectionery": 1.05, "Culinary": 1.00, "Pet Care": 1.00,
           "Infant Nutrition": 1.00, "Health Science": 1.00},
    "PT": {"Coffee": 1.30, "Confectionery": 0.95, "Culinary": 1.10, "Pet Care": 0.95,
           "Infant Nutrition": 0.95, "Health Science": 0.90},
    "CH": {"Coffee": 1.20, "Confectionery": 1.30, "Culinary": 0.95, "Pet Care": 1.00,
           "Infant Nutrition": 1.05, "Health Science": 1.15},
}


# Dietary patterns and their constraints
DIETARY_PATTERNS: Dict[str, Dict] = {
    "omnivore":     {"share": 0.55, "excludes_origin": []},
    "flexitarian":  {"share": 0.22, "excludes_origin": []},
    "pescatarian":  {"share": 0.05, "excludes_origin": ["meat"]},
    "vegetarian":   {"share": 0.12, "excludes_origin": ["meat", "fish"]},
    "vegan":        {"share": 0.04, "excludes_origin": ["meat", "fish", "egg", "dairy"]},
    "halal":        {"share": 0.02, "excludes_origin": []},  # encoded separately
}


# Health condition prevalence (loosely calibrated to European averages)
HEALTH_CONDITIONS = {
    "diabetes_type2":     0.07,
    "hypertension":       0.18,
    "lactose_intolerant": 0.12,
    "gluten_sensitive":   0.06,
    "high_cholesterol":   0.15,
    "obesity":            0.17,
}
