"""
Reference table of ingredients with per-100g nutrient compositions.

Values are drawn from publicly published food composition databases
(USDA FDC, CIQUAL, McCance & Widdowson) — averages per category, used here
as a static reference for synthetic data generation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Ingredient:
    name: str
    category: str
    is_allergen: bool
    allergen_type: str  # e.g., "milk", "gluten", "nuts", "soy", "egg", ""
    origin: str         # "plant", "animal", "synthetic", "mineral"
    energy_kcal: float
    protein_g: float
    fat_g: float
    sat_fat_g: float
    carbs_g: float
    sugars_g: float
    fiber_g: float
    salt_g: float
    calcium_mg: float
    iron_mg: float
    sodium_mg: float


# Per 100g averages — sourced from public food composition databases
INGREDIENTS: List[Ingredient] = [
    # ------ Dairy ------
    Ingredient("Whole Milk Powder",      "dairy",       True,  "milk",   "animal",
               496, 26.3, 26.7, 16.7, 38.4, 38.4, 0,    0.85, 912,  0.5,  340),
    Ingredient("Skimmed Milk Powder",    "dairy",       True,  "milk",   "animal",
               362, 36.2, 1.0,  0.6,  52.0, 52.0, 0,    1.30, 1257, 0.3,  520),
    Ingredient("Whey Protein Concentrate","dairy",      True,  "milk",   "animal",
               412, 80.0, 7.0,  4.5,  6.0,  6.0,  0,    0.65, 540,  1.2,  260),
    Ingredient("Lactose",                "dairy",       True,  "milk",   "animal",
               388, 0.0,  0.0,  0.0,  97.0, 97.0, 0,    0,    23,   0,    8),
    Ingredient("Butter",                 "dairy",       True,  "milk",   "animal",
               717, 0.85, 81.1, 51.4, 0.06, 0.06, 0,    0.05, 24,   0.02, 20),
    Ingredient("Cream",                  "dairy",       True,  "milk",   "animal",
               340, 2.1,  36.0, 22.3, 2.8,  2.8,  0,    0.07, 65,   0.05, 28),
    Ingredient("Cheese (cheddar avg)",   "dairy",       True,  "milk",   "animal",
               402, 25.0, 33.1, 21.1, 1.3,  0.5,  0,    1.80, 721,  0.7,  720),

    # ------ Sweeteners ------
    Ingredient("Sugar (sucrose)",        "sweetener",   False, "",       "plant",
               387, 0.0,  0.0,  0.0,  100.0,99.8, 0,    0,    1,    0.05, 1),
    Ingredient("Glucose Syrup",          "sweetener",   False, "",       "plant",
               320, 0.0,  0.0,  0.0,  80.0, 60.0, 0,    0,    3,    0,    20),
    Ingredient("Honey",                  "sweetener",   False, "",       "plant",
               304, 0.3,  0.0,  0.0,  82.4, 82.1, 0.2,  0.01, 6,    0.4,  4),
    Ingredient("Invert Sugar",           "sweetener",   False, "",       "plant",
               300, 0.0,  0.0,  0.0,  75.0, 75.0, 0,    0,    1,    0.05, 5),
    Ingredient("Maltodextrin",           "sweetener",   False, "",       "plant",
               380, 0.0,  0.0,  0.0,  95.0, 6.0,  0,    0.01, 1,    0,    8),
    Ingredient("Stevia Extract",         "sweetener",   False, "",       "plant",
               0,   0.0,  0.0,  0.0,  0.0,  0.0,  0,    0,    0,    0,    0),

    # ------ Cocoa & coffee ------
    Ingredient("Cocoa Mass",             "cocoa",       False, "",       "plant",
               569, 12.9, 53.9, 32.8, 14.2, 0.6,  10.9, 0.05, 73,   13.9, 21),
    Ingredient("Cocoa Butter",           "cocoa",       False, "",       "plant",
               884, 0.0,  100.0,59.7, 0.0,  0.0,  0,    0,    0,    0,    0),
    Ingredient("Cocoa Powder",           "cocoa",       False, "",       "plant",
               228, 19.6, 13.7, 8.1,  57.9, 1.8,  37.0, 0.05, 128,  13.9, 21),
    Ingredient("Coffee (roasted ground)","cocoa",       False, "",       "plant",
               4,   12.2, 0.5,  0.2,  2.8,  0.0,  0.5,  0.01, 130,  4.4,  4),
    Ingredient("Soluble Coffee",         "cocoa",       False, "",       "plant",
               241, 12.0, 0.5,  0.1,  41.1, 0.0,  0.4,  0.10, 141,  4.4,  41),

    # ------ Cereals & flours ------
    Ingredient("Wheat Flour",            "cereal",      True,  "gluten", "plant",
               364, 10.3, 1.0,  0.2,  76.3, 0.3,  2.7,  0.005,15,   1.2,  2),
    Ingredient("Whole Wheat Flour",      "cereal",      True,  "gluten", "plant",
               340, 13.2, 2.5,  0.4,  72.0, 0.4,  10.7, 0.005,34,   3.6,  2),
    Ingredient("Oats",                   "cereal",      True,  "gluten", "plant",
               389, 16.9, 6.9,  1.2,  66.3, 0.0,  10.6, 0.005,54,   4.7,  2),
    Ingredient("Rice Flour",             "cereal",      False, "",      "plant",
               366, 5.9,  1.4,  0.4,  80.1, 0.1,  2.4,  0,    10,   0.4,  0),
    Ingredient("Corn Starch",            "cereal",      False, "",      "plant",
               381, 0.3,  0.1,  0.0,  91.3, 0.0,  0.9,  0.024,2,    0.5,  9),
    Ingredient("Rolled Oats",            "cereal",      True,  "gluten", "plant",
               379, 13.2, 6.5,  1.1,  67.7, 1.0,  10.1, 0.005,52,   4.2,  2),
    Ingredient("Durum Wheat Semolina",   "cereal",      True,  "gluten", "plant",
               360, 12.7, 1.0,  0.2,  72.8, 0.4,  3.9,  0.005,17,   1.2,  1),
    Ingredient("Barley Malt Extract",    "cereal",      True,  "gluten", "plant",
               318, 4.5,  0.2,  0.0,  76.8, 65.0, 5.2,  0.05, 22,   0.5,  20),

    # ------ Fats & oils ------
    Ingredient("Palm Oil",               "fat",         False, "",      "plant",
               884, 0.0,  100.0,49.3, 0.0,  0.0,  0,    0,    0,    0,    0),
    Ingredient("Sunflower Oil",          "fat",         False, "",      "plant",
               884, 0.0,  100.0,10.3, 0.0,  0.0,  0,    0,    0,    0,    0),
    Ingredient("Rapeseed Oil",           "fat",         False, "",      "plant",
               884, 0.0,  100.0,7.4,  0.0,  0.0,  0,    0,    0,    0,    0),
    Ingredient("Olive Oil",              "fat",         False, "",      "plant",
               884, 0.0,  100.0,13.8, 0.0,  0.0,  0,    0,    1,    0.6,  2),
    Ingredient("Coconut Oil",            "fat",         False, "",      "plant",
               862, 0.0,  100.0,82.5, 0.0,  0.0,  0,    0,    0,    0.05, 0),

    # ------ Meat & fish ------
    Ingredient("Chicken (cooked)",       "meat",        False, "",      "animal",
               165, 31.0, 3.6,  1.0,  0.0,  0.0,  0,    0.18, 15,   1.0,  74),
    Ingredient("Beef (cooked lean)",     "meat",        False, "",      "animal",
               217, 26.1, 11.8, 4.5,  0.0,  0.0,  0,    0.16, 12,   2.6,  66),
    Ingredient("Pork (cooked)",          "meat",        False, "",      "animal",
               242, 27.3, 14.0, 5.2,  0.0,  0.0,  0,    0.15, 19,   1.0,  62),
    Ingredient("Salmon (cooked)",        "fish",        True,  "fish",  "animal",
               208, 20.4, 13.4, 3.1,  0.0,  0.0,  0,    0.14, 15,   0.5,  59),
    Ingredient("Tuna (canned)",          "fish",        True,  "fish",  "animal",
               116, 25.5, 0.8,  0.2,  0.0,  0.0,  0,    0.95, 11,   1.6,  377),
    Ingredient("Chicken Liver",          "meat",        False, "",      "animal",
               172, 25.8, 6.5,  2.2,  0.9,  0.0,  0,    0.20, 11,   11.6, 78),

    # ------ Vegetables, fruits, legumes ------
    Ingredient("Tomato Paste",           "vegetable",   False, "",      "plant",
               82,  4.3,  0.5,  0.07, 18.9, 12.2, 4.1,  0.15, 36,   2.9,  59),
    Ingredient("Onion Powder",           "vegetable",   False, "",      "plant",
               341, 10.4, 1.0,  0.2,  79.1, 32.0, 15.2, 0.07, 384,  3.8,  73),
    Ingredient("Garlic Powder",          "vegetable",   False, "",      "plant",
               331, 16.5, 0.7,  0.2,  72.7, 2.4,  9.0,  0.07, 79,   5.7,  60),
    Ingredient("Carrot",                 "vegetable",   False, "",      "plant",
               41,  0.9,  0.2,  0.04, 9.6,  4.7,  2.8,  0.16, 33,   0.3,  69),
    Ingredient("Potato",                 "vegetable",   False, "",      "plant",
               77,  2.0,  0.1,  0.03, 17.5, 0.8,  2.2,  0.015,12,   0.8,  6),
    Ingredient("Apple Puree",            "fruit",       False, "",      "plant",
               43,  0.2,  0.1,  0.02, 11.3, 9.6,  1.2,  0.005,6,    0.1,  2),
    Ingredient("Banana",                 "fruit",       False, "",      "plant",
               89,  1.1,  0.3,  0.1,  22.8, 12.2, 2.6,  0.003,5,    0.3,  1),
    Ingredient("Strawberry",             "fruit",       False, "",      "plant",
               32,  0.7,  0.3,  0.02, 7.7,  4.9,  2.0,  0.003,16,   0.4,  1),
    Ingredient("Pea Protein",            "legume",      False, "",      "plant",
               381, 80.0, 7.5,  1.0,  3.0,  1.5,  3.5,  3.50, 90,   12.0, 1400),
    Ingredient("Soy Protein Isolate",    "legume",      True,  "soy",   "plant",
               338, 88.0, 3.0,  0.4,  2.6,  0.0,  5.6,  3.50, 178,  16.0, 1400),
    Ingredient("Lentils (cooked)",       "legume",      False, "",      "plant",
               116, 9.0,  0.4,  0.06, 20.1, 1.8,  7.9,  0.005,19,   3.3,  2),
    Ingredient("Chickpeas",              "legume",      False, "",      "plant",
               164, 8.9,  2.6,  0.27, 27.4, 4.8,  7.6,  0.018,49,   2.9,  7),

    # ------ Nuts & seeds ------
    Ingredient("Hazelnut Paste",         "nuts",        True,  "nuts",  "plant",
               628, 14.9, 60.8, 4.5,  16.7, 4.3,  9.7,  0.001,114,  4.7,  0),
    Ingredient("Almond",                 "nuts",        True,  "nuts",  "plant",
               579, 21.2, 49.9, 3.8,  21.6, 4.4,  12.5, 0.003,269,  3.7,  1),
    Ingredient("Peanut",                 "nuts",        True,  "nuts",  "plant",
               567, 25.8, 49.2, 6.3,  16.1, 4.7,  8.5,  0.045,92,   4.6,  18),
    Ingredient("Sunflower Seeds",        "nuts",        False, "",      "plant",
               584, 20.8, 51.5, 4.5,  20.0, 2.6,  8.6,  0.025,78,   5.3,  9),

    # ------ Eggs ------
    Ingredient("Egg (whole)",            "egg",         True,  "egg",   "animal",
               155, 12.6, 10.6, 3.3,  1.1,  1.1,  0,    0.32, 50,   1.8,  124),
    Ingredient("Egg White Powder",       "egg",         True,  "egg",   "animal",
               372, 81.1, 0.0,  0.0,  4.8,  4.8,  0,    3.20, 62,   0.2,  1280),

    # ------ Additives, flavours, vitamins ------
    Ingredient("Salt",                   "additive",    False, "",      "mineral",
               0,   0.0,  0.0,  0.0,  0.0,  0.0,  0,    100.0,24,   0.3,  38758),
    Ingredient("Yeast Extract",          "additive",    False, "",      "plant",
               180, 24.0, 0.5,  0.1,  18.0, 4.0,  6.5,  10.0, 60,   1.6,  4000),
    Ingredient("Lecithin (soy)",         "additive",    True,  "soy",   "plant",
               763, 0.0,  82.0, 13.5, 0.0,  0.0,  0,    0,    0,    0,    0),
    Ingredient("Citric Acid",            "additive",    False, "",      "synthetic",
               247, 0.0,  0.0,  0.0,  62.5, 0.0,  0,    0,    0,    0.04, 6),
    Ingredient("Vanilla Extract",        "flavour",     False, "",      "plant",
               288, 0.06, 0.06, 0.01, 12.7, 12.7, 0,    0.025,11,   0.1,  9),
    Ingredient("Calcium Carbonate",      "mineral",     False, "",      "mineral",
               0,   0.0,  0.0,  0.0,  0.0,  0.0,  0,    0,    40000,0,    0),
    Ingredient("Iron Pyrophosphate",     "mineral",     False, "",      "mineral",
               0,   0.0,  0.0,  0.0,  0.0,  0.0,  0,    0,    0,    24000,0),
    Ingredient("Vitamin Premix",         "vitamin",     False, "",      "synthetic",
               0,   0.0,  0.0,  0.0,  0.0,  0.0,  0,    0,    50,   10,   5),

    # ------ Pet food specific ------
    Ingredient("Meat Meal",              "petfood",     False, "",      "animal",
               469, 65.0, 12.0, 5.4,  6.0,  0.0,  2.8,  4.50, 800,  18.0, 1800),
    Ingredient("Fish Meal",              "petfood",     True,  "fish",  "animal",
               382, 64.0, 9.6,  3.5,  0.0,  0.0,  1.0,  3.80, 380,  21.0, 1500),
    Ingredient("Chicken Meal",           "petfood",     False, "",      "animal",
               412, 60.0, 14.0, 5.2,  0.0,  0.0,  2.0,  3.20, 1100, 12.0, 1280),
    Ingredient("Animal Fat",             "petfood",     False, "",      "animal",
               884, 0.0,  100.0,40.0, 0.0,  0.0,  0,    0,    0,    0,    0),
    Ingredient("Beet Pulp",              "petfood",     False, "",      "plant",
               296, 8.5,  1.0,  0.2,  74.0, 28.0, 22.0, 0.40, 800,  0.5,  160),
    Ingredient("Glucosamine HCl",        "petfood",     False, "",      "synthetic",
               0,   0.0,  0.0,  0.0,  0.0,  0.0,  0,    0,    0,    0,    0),

    # ------ Water ------
    Ingredient("Water",                  "water",       False, "",      "mineral",
               0,   0.0,  0.0,  0.0,  0.0,  0.0,  0,    0.001,2,    0,    1),
]


# ---- Nutrient reference for graph nodes ------------------------------
@dataclass(frozen=True)
class Nutrient:
    name: str
    nutrient_class: str  # macro / micro / energy / fibre / salt
    rdi: float            # adult reference daily intake
    unit: str


NUTRIENTS: List[Nutrient] = [
    Nutrient("Energy",       "energy", 2000.0, "kcal"),
    Nutrient("Protein",      "macro",   50.0,  "g"),
    Nutrient("Total Fat",    "macro",   70.0,  "g"),
    Nutrient("Saturated Fat","macro",   20.0,  "g"),
    Nutrient("Carbohydrates","macro",  260.0,  "g"),
    Nutrient("Sugars",       "macro",   90.0,  "g"),
    Nutrient("Fiber",        "fibre",   25.0,  "g"),
    Nutrient("Salt",         "salt",     6.0,  "g"),
    Nutrient("Sodium",       "salt",  2400.0,  "mg"),
    Nutrient("Calcium",      "micro", 1000.0,  "mg"),
    Nutrient("Iron",          "micro",  14.0,  "mg"),
    Nutrient("Magnesium",    "micro",  375.0,  "mg"),
    Nutrient("Potassium",    "micro", 2000.0,  "mg"),
    Nutrient("Vitamin A",    "micro",  800.0,  "µg"),
    Nutrient("Vitamin B6",   "micro",    1.4,  "mg"),
    Nutrient("Vitamin B12",  "micro",    2.5,  "µg"),
    Nutrient("Vitamin C",    "micro",   80.0,  "mg"),
    Nutrient("Vitamin D",    "micro",    5.0,  "µg"),
    Nutrient("Vitamin E",    "micro",   12.0,  "mg"),
    Nutrient("Zinc",         "micro",   10.0,  "mg"),
]
