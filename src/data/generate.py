"""
Synthetic data generator for the NutriGraph-Reco knowledge graph.

Produces eight tables:
    consumers.csv
    products.csv
    ingredients.csv
    nutrients.csv
    recipes.csv
    product_ingredients.csv
    consumer_purchases.csv
    consumer_recipe_ratings.csv

Patterns intentionally injected (so the GNN has signal to learn):

    1.  Each consumer is assigned 1–3 latent purchase segments. The latent
        segments drive category affinities (e.g., parents → infant nutrition,
        coffee_loyalist → coffee, indulgence_seeker → confectionery + low
        nutri-score tilt).
    2.  Country-level cultural biases (Italy → coffee+culinary, UK → con-
        fectionery, etc.) modulate joint (country, category) affinity.
    3.  Product nutritional profile per 100g is *computed* from sampled
        ingredient composition, not free-floated, so consumers with health
        conditions follow nutritionally-coherent purchase patterns.
    4.  Purchases include recency effects (newer products get a lift),
        seasonality (coffee +20% Nov–Feb, ice products +30% Jun–Aug), and
        promotion sensitivity (-20% price → +35% conversion lift).
    5.  Recipe ratings depend on whether a consumer purchased the products
        used in the recipe (creates the consumer↔product↔recipe meta-path).
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .catalog import (
    CATEGORY_PROFILES,
    COUNTRY_CITIES,
    COUNTRY_WEIGHTS,
    NESTLE_BRAND_LINES,
)
from .ingredients_ref import INGREDIENTS, NUTRIENTS, Ingredient
from .segments import (
    COUNTRY_CATEGORY_BIAS,
    DIETARY_PATTERNS,
    HEALTH_CONDITIONS,
    SEGMENTS,
)


# ----------------------------------------------------------------------
#  Top-level entry
# ----------------------------------------------------------------------
def generate_dataset(
    out_dir: str | Path,
    num_consumers: int = 5_000,
    num_recipes: int = 1_200,
    avg_purchases_per_consumer: int = 38,
    recipe_view_rate: float = 0.55,
    start_date: str = "2024-01-01",
    end_date: str = "2026-04-01",
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate the full synthetic dataset and write CSVs.

    Returns a dict mapping table name → path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    print(f"[generate] seed={seed}  out_dir={out_dir}")

    # 1. Reference tables (small, deterministic shape)
    nutrients_df = _build_nutrients_table()
    ingredients_df = _build_ingredients_table()

    # 2. Products (sampled within category nutritional profiles)
    products_df = _build_products_table(rng)

    # 3. Product → ingredient mapping + recompute product nutrition
    product_ingredients_df, products_df = _build_product_ingredient_links(
        rng, products_df, ingredients_df
    )

    # 4. Recipes that use products
    recipes_df = _build_recipes_table(rng, products_df, num_recipes)

    # 5. Consumers with latent segment assignments
    consumers_df = _build_consumers_table(rng, num_consumers)

    # 6. Purchases driven by segments × country × seasonality
    start = datetime.fromisoformat(start_date)
    end = datetime.fromisoformat(end_date)
    purchases_df = _build_purchases_table(
        rng, consumers_df, products_df, start, end, avg_purchases_per_consumer
    )

    # 7. Recipe ratings driven by purchase overlap with recipe products
    ratings_df = _build_recipe_ratings_table(
        rng, consumers_df, recipes_df, purchases_df, recipe_view_rate
    )

    # Persist
    paths = {
        "consumers":              out_dir / "consumers.csv",
        "products":               out_dir / "products.csv",
        "ingredients":            out_dir / "ingredients.csv",
        "nutrients":              out_dir / "nutrients.csv",
        "recipes":                out_dir / "recipes.csv",
        "product_ingredients":    out_dir / "product_ingredients.csv",
        "consumer_purchases":     out_dir / "consumer_purchases.csv",
        "consumer_recipe_ratings": out_dir / "consumer_recipe_ratings.csv",
    }
    consumers_df.to_csv(paths["consumers"], index=False)
    products_df.to_csv(paths["products"], index=False)
    ingredients_df.to_csv(paths["ingredients"], index=False)
    nutrients_df.to_csv(paths["nutrients"], index=False)
    recipes_df.to_csv(paths["recipes"], index=False)
    product_ingredients_df.to_csv(paths["product_ingredients"], index=False)
    purchases_df.to_csv(paths["consumer_purchases"], index=False)
    ratings_df.to_csv(paths["consumer_recipe_ratings"], index=False)

    # Summary metadata
    meta = {
        "seed": seed,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "rows": {name: int(pd.read_csv(p).shape[0]) for name, p in paths.items()},
    }
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[generate] done. summary: {meta['rows']}")
    return paths


# ----------------------------------------------------------------------
#  Reference tables
# ----------------------------------------------------------------------
def _build_nutrients_table() -> pd.DataFrame:
    rows = [
        {
            "nutrient_id": f"NUT{i:03d}",
            "name": n.name,
            "nutrient_class": n.nutrient_class,
            "rdi": n.rdi,
            "unit": n.unit,
        }
        for i, n in enumerate(NUTRIENTS)
    ]
    return pd.DataFrame(rows)


def _build_ingredients_table() -> pd.DataFrame:
    rows = []
    for i, ing in enumerate(INGREDIENTS):
        d = asdict(ing)
        d["ingredient_id"] = f"ING{i:04d}"
        rows.append(d)
    cols = ["ingredient_id"] + [k for k in rows[0] if k != "ingredient_id"]
    return pd.DataFrame(rows)[cols]


# ----------------------------------------------------------------------
#  Products
# ----------------------------------------------------------------------
def _build_products_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    pid = 0
    for brand, category, variants, n_skus in NESTLE_BRAND_LINES:
        chosen = rng.choice(variants, size=min(n_skus, len(variants)), replace=False)
        prof = CATEGORY_PROFILES[category]
        for variant in chosen:
            launch = datetime(2018, 1, 1) + timedelta(days=int(rng.integers(0, 7 * 365)))
            size_g = float(rng.choice([45, 100, 150, 200, 250, 400, 500, 800, 1000]))
            unit_price = round(
                float(rng.uniform(*prof.price_eur_per_100g)) * size_g / 100.0
                * float(rng.uniform(0.85, 1.15)),  # price noise
                2,
            )
            nutri = (
                rng.choice(list(prof.nutri_score_dist.keys()),
                           p=list(prof.nutri_score_dist.values()))
                if category != "Pet Care"
                else "N/A"
            )
            rows.append({
                "product_id":      f"PRD{pid:05d}",
                "name":            f"{brand} {variant}",
                "brand":           brand,
                "category":        category,
                "subcategory":     _infer_subcategory(brand, variant),
                "unit_price_eur":  unit_price,
                "size_grams":      size_g,
                "launch_date":     launch.date().isoformat(),
                "nutri_score":     nutri,
                "is_organic":      bool(rng.random() < 0.06),
                "is_vegan":        bool(rng.random() < prof.vegan_share),
                "is_gluten_free":  bool(rng.random() < prof.gluten_free_share),
                "is_lactose_free": bool(rng.random() < prof.lactose_free_share),
                # placeholder nutritional values — overwritten after we know
                # the ingredient mix.
                "energy_kcal_100g":  None,
                "protein_g_100g":    None,
                "fat_g_100g":        None,
                "sat_fat_g_100g":    None,
                "carbs_g_100g":      None,
                "sugars_g_100g":     None,
                "fiber_g_100g":      None,
                "salt_g_100g":       None,
            })
            pid += 1
    return pd.DataFrame(rows)


def _infer_subcategory(brand: str, variant: str) -> str:
    v = variant.lower()
    if any(x in v for x in ["espresso", "ristretto", "intenso", "lungo"]):
        return "espresso_dark"
    if any(x in v for x in ["décaf", "decaf"]):
        return "decaffeinated"
    if "puppy" in v or "junior" in v or "stage 1" in v:
        return "early_life"
    if "senior" in v or "7+" in v:
        return "senior"
    if "veterinary" in v or "diet" in v or "sensitive" in v:
        return "therapeutic"
    if "plant" in v or "vegan" in v:
        return "plant_based"
    if "protein" in v or "collagen" in v:
        return "active_nutrition"
    return "core"


# ----------------------------------------------------------------------
#  Product ↔ Ingredient links + recompute nutrition per product
# ----------------------------------------------------------------------
# Templates: which ingredient categories belong in which product category.
# Weights are sampling probabilities for picking ingredients of each category.
_CATEGORY_INGREDIENT_TEMPLATES: Dict[str, Dict[str, Tuple[float, int]]] = {
    "Coffee": {
        # name → (weight, target n ingredients of this category)
        "cocoa":     (3.0, 1),    # coffee/cocoa beans
        "sweetener": (2.5, 1),
        "dairy":     (2.0, 1),
        "additive":  (1.0, 1),
        "flavour":   (0.6, 0),
        "fat":       (0.3, 0),
        "water":     (0.4, 0),
    },
    "Confectionery": {
        "cocoa":     (3.5, 2),
        "sweetener": (4.0, 2),
        "fat":       (2.5, 1),
        "dairy":     (2.0, 1),
        "nuts":      (1.5, 1),
        "cereal":    (1.5, 1),
        "additive":  (1.0, 1),
        "flavour":   (0.8, 0),
        "egg":       (0.5, 0),
    },
    "Culinary": {
        "cereal":    (3.5, 2),
        "vegetable": (3.0, 2),
        "meat":      (2.0, 1),
        "fish":      (0.6, 0),
        "fat":       (1.5, 1),
        "additive":  (2.5, 1),
        "dairy":     (1.0, 1),
        "legume":    (1.5, 1),
        "flavour":   (0.6, 0),
    },
    "Infant Nutrition": {
        "dairy":     (3.0, 1),
        "cereal":    (3.0, 1),
        "fruit":     (2.5, 1),
        "vegetable": (1.5, 1),
        "vitamin":   (3.0, 1),
        "mineral":   (3.0, 1),
        "sweetener": (1.0, 0),
        "additive":  (0.8, 0),
    },
    "Pet Care": {
        "petfood":   (4.5, 2),
        "cereal":    (2.0, 1),
        "vitamin":   (2.0, 1),
        "mineral":   (1.5, 1),
        "fat":       (1.0, 0),
        "additive":  (1.0, 0),
    },
    "Health Science": {
        "dairy":     (3.0, 1),
        "legume":    (2.0, 1),
        "vitamin":   (3.0, 1),
        "mineral":   (3.0, 1),
        "sweetener": (1.5, 1),
        "fat":       (1.0, 0),
        "flavour":   (1.0, 0),
        "additive":  (1.0, 0),
    },
}


def _build_product_ingredient_links(
    rng: np.random.Generator,
    products_df: pd.DataFrame,
    ingredients_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sample ingredients for each product, then recompute nutrition table."""
    # Index ingredients by category
    ing_by_cat: Dict[str, pd.DataFrame] = {
        cat: g.reset_index(drop=True)
        for cat, g in ingredients_df.groupby("category")
    }
    rows = []
    for _, prod in tqdm(products_df.iterrows(), total=len(products_df),
                       desc="prod←ing"):
        template = _CATEGORY_INGREDIENT_TEMPLATES[prod.category]
        used: List[str] = []
        for ing_cat, (weight, n_target) in template.items():
            if ing_cat not in ing_by_cat:
                continue
            n = int(rng.poisson(n_target)) if n_target > 0 else int(rng.random() < weight * 0.4)
            n = min(n, len(ing_by_cat[ing_cat]))
            if n == 0:
                continue
            picks = ing_by_cat[ing_cat].sample(n=n, random_state=int(rng.integers(0, 1 << 31)))
            for _, ing in picks.iterrows():
                used.append(ing.ingredient_id)

        # Always add water as a base solvent for liquids and many products
        if rng.random() < 0.55 and "water" in ing_by_cat:
            used.append(ing_by_cat["water"].iloc[0].ingredient_id)

        # Dirichlet-distributed quantities summing to 100g.  Trace-level
        # ingredients (salt, vitamins, minerals, flavours, lecithin, etc.)
        # get much smaller alphas so their share stays in the realistic
        # 0.01–3 g/100g range rather than being a major mass component.
        if not used:
            continue
        ing_cat_lookup = ingredients_df.set_index("ingredient_id")["category"].to_dict()
        TRACE_CATS = {"additive", "mineral", "vitamin", "flavour"}

        # Edge-case fallback: every selected ingredient is trace-level.  Force
        # at least one bulk ingredient from the template's primary categories
        # so we don't end up with a 100% salt product.
        non_trace_used = [iid for iid in used
                            if ing_cat_lookup.get(iid) not in TRACE_CATS]
        if not non_trace_used:
            primary_cats = [c for c, (w, _) in template.items()
                            if c not in TRACE_CATS and c in ing_by_cat]
            if primary_cats:
                fallback_cat = primary_cats[0]
                fallback_pick = ing_by_cat[fallback_cat].sample(
                    n=1, random_state=int(rng.integers(0, 1 << 31))
                ).iloc[0]
                used.append(fallback_pick.ingredient_id)

        alphas = np.array([
            0.05 if ing_cat_lookup.get(iid) in TRACE_CATS else 1.5
            for iid in used
        ])
        proportions = rng.dirichlet(alphas)
        # Hard-cap any trace ingredient at 4%
        for k, iid in enumerate(used):
            if ing_cat_lookup.get(iid) in TRACE_CATS and proportions[k] > 0.04:
                excess = proportions[k] - 0.04
                proportions[k] = 0.04
                non_trace_idx = [j for j, jid in enumerate(used)
                                 if ing_cat_lookup.get(jid) not in TRACE_CATS]
                if non_trace_idx:
                    j_max = max(non_trace_idx, key=lambda j: proportions[j])
                    proportions[j_max] += excess
        proportions = proportions / proportions.sum()
        # Sort: primary ingredient first
        order = np.argsort(-proportions)
        for rank, idx in enumerate(order):
            rows.append({
                "product_id":     prod.product_id,
                "ingredient_id": used[idx],
                "quantity_per_100g": round(float(proportions[idx] * 100.0), 3),
                "order_position":  rank + 1,
            })

    pi_df = pd.DataFrame(rows)

    # Recompute nutrition from sampled ingredient mix
    products_df = _recompute_product_nutrition(products_df, ingredients_df, pi_df)
    return pi_df, products_df


_NUTRIENT_COLS = [
    ("energy_kcal_100g",  "energy_kcal"),
    ("protein_g_100g",    "protein_g"),
    ("fat_g_100g",        "fat_g"),
    ("sat_fat_g_100g",    "sat_fat_g"),
    ("carbs_g_100g",      "carbs_g"),
    ("sugars_g_100g",     "sugars_g"),
    ("fiber_g_100g",      "fiber_g"),
    ("salt_g_100g",       "salt_g"),
]


def _recompute_product_nutrition(
    products_df: pd.DataFrame,
    ingredients_df: pd.DataFrame,
    pi_df: pd.DataFrame,
) -> pd.DataFrame:
    ing_idx = ingredients_df.set_index("ingredient_id")
    # Weighted per-100g sum
    merged = pi_df.merge(
        ing_idx[[c for _, c in _NUTRIENT_COLS]].reset_index(),
        on="ingredient_id",
        how="left",
    )
    for tgt, src in _NUTRIENT_COLS:
        merged[tgt] = merged[src] * merged["quantity_per_100g"] / 100.0
    agg = merged.groupby("product_id")[[t for t, _ in _NUTRIENT_COLS]].sum().reset_index()
    products_df = products_df.drop(columns=[t for t, _ in _NUTRIENT_COLS]).merge(
        agg, on="product_id", how="left"
    )
    for tgt, _ in _NUTRIENT_COLS:
        products_df[tgt] = products_df[tgt].round(2)
    return products_df


# ----------------------------------------------------------------------
#  Recipes
# ----------------------------------------------------------------------
_CUISINES = ["Italian", "French", "Mediterranean", "Asian", "British",
             "Spanish", "German", "Mexican", "American", "Middle-Eastern"]
_MEAL_TYPES = ["breakfast", "lunch", "dinner", "snack", "dessert"]
_DIFFICULTY = ["easy", "medium", "hard"]

# Recipe templates roughly mapping cuisine → likely product categories used
_CUISINE_CATEGORY_HINTS = {
    "Italian":        ["Culinary", "Culinary", "Confectionery"],
    "French":         ["Culinary", "Culinary", "Confectionery", "Coffee"],
    "Mediterranean":  ["Culinary", "Culinary"],
    "Asian":          ["Culinary", "Culinary"],
    "British":        ["Culinary", "Coffee", "Confectionery"],
    "Spanish":        ["Culinary", "Coffee"],
    "German":         ["Culinary", "Coffee", "Confectionery"],
    "Mexican":        ["Culinary", "Confectionery"],
    "American":       ["Culinary", "Confectionery", "Coffee"],
    "Middle-Eastern": ["Culinary", "Confectionery"],
}


def _build_recipes_table(
    rng: np.random.Generator,
    products_df: pd.DataFrame,
    num_recipes: int,
) -> pd.DataFrame:
    by_cat = {c: g for c, g in products_df.groupby("category")}
    rows = []
    for i in range(num_recipes):
        cuisine = str(rng.choice(_CUISINES, p=_dirichlet_weights(rng, len(_CUISINES))))
        meal = str(rng.choice(_MEAL_TYPES))
        # Pick 1–3 Nestlé products consistent with cuisine
        cats_pool = _CUISINE_CATEGORY_HINTS[cuisine]
        n_prods = int(rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15]))
        picked: List[str] = []
        seen = set()
        for _ in range(n_prods):
            cat = str(rng.choice(cats_pool))
            if cat not in by_cat:
                continue
            sample = by_cat[cat].sample(1, random_state=int(rng.integers(0, 1 << 31)))
            pid = sample.product_id.iloc[0]
            if pid not in seen:
                picked.append(pid)
                seen.add(pid)

        rows.append({
            "recipe_id":         f"REC{i:05d}",
            "name":              _make_recipe_name(rng, cuisine, meal),
            "cuisine":           cuisine,
            "meal_type":         meal,
            "prep_time_min":     int(np.clip(rng.normal(15, 8), 3, 60)),
            "cook_time_min":     int(np.clip(rng.normal(28, 18), 0, 180)),
            "servings":          int(rng.choice([1, 2, 4, 6, 8], p=[0.05, 0.30, 0.45, 0.15, 0.05])),
            "difficulty":        str(rng.choice(_DIFFICULTY, p=[0.55, 0.35, 0.10])),
            "is_vegan":          bool(rng.random() < 0.10),
            "is_gluten_free":    bool(rng.random() < 0.18),
            "is_lactose_free":   bool(rng.random() < 0.20),
            "kcal_per_serving":  int(np.clip(rng.normal(420, 180), 80, 1200)),
            "product_ids":       ";".join(picked),
            "num_products":      len(picked),
        })
    return pd.DataFrame(rows)


def _make_recipe_name(rng: np.random.Generator, cuisine: str, meal: str) -> str:
    descriptors = {
        "breakfast": ["Morning", "Quick", "Power", "Family", "Energising"],
        "lunch":     ["Light", "Hearty", "Bowl", "Wrap", "Salad"],
        "dinner":    ["Classic", "Slow-Cooked", "One-Pot", "Comfort", "Roasted"],
        "snack":     ["Bite-Size", "Mini", "Quick", "Lunchbox"],
        "dessert":   ["Indulgent", "No-Bake", "Layered", "Decadent", "Frozen"],
    }
    nouns = {
        "Italian":        ["Pasta", "Risotto", "Lasagne", "Tiramisu", "Pesto Bowl"],
        "French":         ["Gratin", "Tarte", "Quiche", "Crêpes", "Mousse"],
        "Mediterranean":  ["Bowl", "Salad", "Stew", "Wrap", "Skewers"],
        "Asian":          ["Noodles", "Stir-Fry", "Curry", "Bao Buns", "Rice Bowl"],
        "British":        ["Pie", "Pudding", "Roast", "Crumble", "Bake"],
        "Spanish":        ["Tortilla", "Paella", "Tapas", "Stew"],
        "German":         ["Schnitzel", "Spätzle", "Strudel", "Bowl"],
        "Mexican":        ["Tacos", "Quesadilla", "Burrito Bowl", "Enchiladas"],
        "American":       ["Burger", "Mac & Cheese", "Brownies", "Pancakes", "Muffins"],
        "Middle-Eastern": ["Falafel Bowl", "Hummus Plate", "Shakshuka", "Tagine"],
    }
    desc = rng.choice(descriptors[meal])
    noun = rng.choice(nouns[cuisine])
    return f"{desc} {cuisine} {noun}"


def _dirichlet_weights(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.dirichlet(np.ones(n) * 4.0)


# ----------------------------------------------------------------------
#  Consumers
# ----------------------------------------------------------------------
def _build_consumers_table(rng: np.random.Generator, n: int) -> pd.DataFrame:
    seg_names = [s.name for s in SEGMENTS]
    seg_priors = np.array([s.base_share for s in SEGMENTS])
    seg_priors = seg_priors / seg_priors.sum()

    countries = list(COUNTRY_WEIGHTS.keys())
    country_p = np.array(list(COUNTRY_WEIGHTS.values()))
    country_p = country_p / country_p.sum()

    diet_names = list(DIETARY_PATTERNS.keys())
    diet_p = np.array([DIETARY_PATTERNS[d]["share"] for d in diet_names])
    diet_p = diet_p / diet_p.sum()

    rows = []
    for i in range(n):
        # Country & city
        country = str(rng.choice(countries, p=country_p))
        city_pool = COUNTRY_CITIES[country]
        cities, c_w = zip(*city_pool)
        c_w = np.array(c_w); c_w = c_w / c_w.sum()
        city = str(rng.choice(cities, p=c_w))

        # Segments: 1–3 latent segments (multi-label)
        n_seg = int(rng.choice([1, 2, 3], p=[0.55, 0.35, 0.10]))
        # Mild correlation: sample without replacement weighted by prior
        chosen = list(rng.choice(seg_names, size=n_seg, replace=False, p=seg_priors))

        # Age driven by segment age_bias
        age_targets = []
        for s_name in chosen:
            seg = next(s for s in SEGMENTS if s.name == s_name)
            mu, sigma = seg.age_bias
            if mu is not None:
                age_targets.append(rng.normal(mu, sigma))
        age = float(np.mean(age_targets)) if age_targets else float(rng.normal(38, 14))
        age = float(np.clip(age, 18, 84))

        # Dietary pattern – plant-forward correlates with vegan/vegetarian
        if "plant_forward" in chosen and rng.random() < 0.6:
            diet = str(rng.choice(["vegan", "vegetarian", "flexitarian"], p=[0.25, 0.30, 0.45]))
        else:
            diet = str(rng.choice(diet_names, p=diet_p))

        # Health conditions (independent draws, age-adjusted)
        age_factor = 1.0 + max(0.0, (age - 40) / 40.0)
        conds = []
        for cond, p in HEALTH_CONDITIONS.items():
            adj = p * (age_factor if cond in ("hypertension", "diabetes_type2",
                                                "high_cholesterol") else 1.0)
            if rng.random() < min(adj, 0.55):
                conds.append(cond)

        registered = datetime(2022, 1, 1) + timedelta(days=int(rng.integers(0, 4 * 365)))
        rows.append({
            "consumer_id":          f"CON{i:06d}",
            "age":                  round(age, 1),
            "gender":               str(rng.choice(["F", "M", "X"], p=[0.50, 0.48, 0.02])),
            "country":              country,
            "city":                 city,
            "household_size":       int(rng.choice([1, 2, 3, 4, 5, 6],
                                       p=[0.20, 0.32, 0.20, 0.18, 0.07, 0.03])),
            "income_bracket":       str(rng.choice(["low", "medium", "high", "premium"],
                                       p=[0.20, 0.45, 0.27, 0.08])),
            "has_children":         "parent_with_young_children" in chosen,
            "has_dog":              "pet_owner_dog" in chosen,
            "has_cat":              "pet_owner_cat" in chosen,
            "dietary_pattern":      diet,
            "health_conditions":    ";".join(conds),
            "activity_level":       str(rng.choice(["sedentary", "moderate", "active"],
                                       p=[0.35, 0.50, 0.15])),
            "registration_date":    registered.date().isoformat(),
            "marketing_consent":    bool(rng.random() < 0.78),
            "preferred_channel":    str(rng.choice(["web", "app", "email", "store"],
                                       p=[0.32, 0.34, 0.18, 0.16])),
            "latent_segments":      ";".join(chosen),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
#  Purchases
# ----------------------------------------------------------------------
def _build_purchases_table(
    rng: np.random.Generator,
    consumers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    start: datetime,
    end: datetime,
    avg_purchases: int,
) -> pd.DataFrame:
    """Generate purchases driven by latent factors. Quite a bit of work
    happens here — this is the file that gives the GNN a real signal.
    """
    n_days = (end - start).days
    products_df = products_df.copy()
    products_df["launch_dt"] = pd.to_datetime(products_df["launch_date"])
    seg_lookup = {s.name: s for s in SEGMENTS}

    # Pre-compute base score = country bias × category baseline popularity
    # (one row per (country, product_id), then we adjust per consumer at sample time)
    cat_array = products_df["category"].values
    pid_array = products_df["product_id"].values
    nutri_array = products_df["nutri_score"].values
    launch_array = products_df["launch_dt"].values
    is_vegan_arr = products_df["is_vegan"].values
    is_gf_arr = products_df["is_gluten_free"].values
    sugars_arr = products_df["sugars_g_100g"].fillna(0).values
    salt_arr = products_df["salt_g_100g"].fillna(0).values
    sat_fat_arr = products_df["sat_fat_g_100g"].fillna(0).values

    # Base popularity ~ Pareto-ish distribution (few stars dominate)
    base_pop = rng.pareto(1.6, size=len(products_df)) + 0.5
    base_pop = base_pop / base_pop.sum() * len(products_df)  # normalise to mean 1

    rows = []
    for _, c in tqdm(consumers_df.iterrows(), total=len(consumers_df), desc="purchases"):
        n_buys = max(1, int(rng.poisson(avg_purchases)))
        country = c.country
        diet = c.dietary_pattern
        conds = set((c.health_conditions or "").split(";")) - {""}
        c_segs = (c.latent_segments or "").split(";")

        # Build per-product log-weight
        log_w = np.log(base_pop)

        # Country × category bias
        cb = COUNTRY_CATEGORY_BIAS.get(country, {})
        for cat, mult in cb.items():
            log_w[cat_array == cat] += np.log(mult)

        # Segment category affinity & nutri-score tilt
        for seg_name in c_segs:
            seg = seg_lookup.get(seg_name)
            if seg is None:
                continue
            for cat, mult in seg.category_affinity.items():
                log_w[cat_array == cat] += np.log(mult) * 0.6
            for letter, mult in seg.nutri_score_tilt.items():
                log_w[nutri_array == letter] += np.log(mult) * 0.4

        # Dietary pattern hard exclusions handled later as multiplier
        if diet in ("vegan", "vegetarian", "pescatarian"):
            # Heavy down-weight on Pet Care meaty-meat products only if NOT a pet owner
            if "pet_owner_dog" not in c_segs and "pet_owner_cat" not in c_segs:
                log_w[cat_array == "Pet Care"] -= 4.0
            # Vegan: down-weight non-vegan products
            if diet == "vegan":
                log_w[~is_vegan_arr] -= 1.5

        # Health-condition shaping
        if "diabetes_type2" in conds:
            log_w -= 0.025 * sugars_arr   # penalise high-sugar
        if "hypertension" in conds:
            log_w -= 0.45 * salt_arr      # penalise high-salt
        if "high_cholesterol" in conds:
            log_w -= 0.06 * sat_fat_arr
        if "gluten_sensitive" in conds:
            log_w[~is_gf_arr] -= 0.8
        if "obesity" in conds:
            # Mild downshift on confectionery
            log_w[cat_array == "Confectionery"] -= 0.4

        # Pet-care guardrails: if no pet, purchase rate basically zero
        if "pet_owner_dog" not in c_segs and "pet_owner_cat" not in c_segs:
            log_w[cat_array == "Pet Care"] -= 5.0
        else:
            # Cat/dog specificity: rough subcategory routing
            if "pet_owner_cat" in c_segs and "pet_owner_dog" not in c_segs:
                # Penalize obvious dog brands
                dog_brands = {"Beneful", "Purina Pro Plan"}
                for b in dog_brands:
                    log_w[products_df["brand"].values == b] -= 1.5

        # Softmax → probabilities
        log_w = log_w - log_w.max()
        probs = np.exp(log_w)
        probs = probs / probs.sum()

        # Sample n_buys product indices (with replacement)
        idxs = rng.choice(len(products_df), size=n_buys, replace=True, p=probs)

        # Timestamps with slight clustering (people buy in bursts)
        days = np.sort(rng.integers(0, n_days, size=n_buys))
        for k, idx in enumerate(idxs):
            ts = start + timedelta(days=int(days[k]),
                                   hours=int(rng.integers(7, 22)),
                                   minutes=int(rng.integers(0, 60)))
            # Seasonal nudge: skip ~5% of out-of-season coffee in summer (re-roll)
            if cat_array[idx] == "Coffee" and ts.month in (6, 7, 8) and rng.random() < 0.07:
                continue

            qty = int(rng.choice([1, 1, 1, 2, 2, 3, 4], p=[0.40, 0.25, 0.10, 0.10, 0.08, 0.04, 0.03]))
            promo = bool(rng.random() < 0.18)
            base_price = float(products_df["unit_price_eur"].iloc[idx])
            paid = round(base_price * (0.78 if promo else 1.0) * qty, 2)
            rows.append({
                "transaction_id":    str(uuid.uuid4())[:12],
                "consumer_id":       c.consumer_id,
                "product_id":        pid_array[idx],
                "timestamp":         ts.isoformat(timespec="seconds"),
                "quantity":          qty,
                "channel":           str(rng.choice(["web", "app", "store"], p=[0.30, 0.35, 0.35])),
                "promotion_applied": promo,
                "price_paid_eur":    paid,
            })

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
#  Recipe ratings (consumer ↔ recipe edges)
# ----------------------------------------------------------------------
def _build_recipe_ratings_table(
    rng: np.random.Generator,
    consumers_df: pd.DataFrame,
    recipes_df: pd.DataFrame,
    purchases_df: pd.DataFrame,
    view_rate: float,
) -> pd.DataFrame:
    # Consumers who view recipes
    viewers = consumers_df.sample(frac=view_rate,
                                   random_state=int(rng.integers(0, 1 << 31)))
    purchases_by_consumer = (
        purchases_df.groupby("consumer_id")["product_id"]
        .agg(set)
        .to_dict()
    )

    rows = []
    for _, c in tqdm(viewers.iterrows(), total=len(viewers), desc="recipe-ratings"):
        bought = purchases_by_consumer.get(c.consumer_id, set())
        n_views = int(np.clip(rng.poisson(8), 1, 40))
        sampled_recipes = recipes_df.sample(
            n=min(n_views, len(recipes_df)),
            random_state=int(rng.integers(0, 1 << 31)),
        )
        for _, r in sampled_recipes.iterrows():
            recipe_prods = set((r.product_ids or "").split(";")) - {""}
            overlap = len(bought & recipe_prods)
            cooked = bool(overlap > 0 and rng.random() < (0.30 + 0.20 * overlap))
            # Rating biased upward when overlap > 0
            base = 3.4 + 0.35 * overlap
            rating = float(np.clip(rng.normal(base, 0.9), 1, 5))
            ts = datetime(2024, 1, 1) + timedelta(days=int(rng.integers(0, 800)),
                                                  hours=int(rng.integers(0, 24)))
            rows.append({
                "consumer_id":     c.consumer_id,
                "recipe_id":       r.recipe_id,
                "rating":          round(rating, 1),
                "viewed_at":       ts.isoformat(timespec="seconds"),
                "cooked":          cooked,
                "product_overlap": overlap,
            })
    return pd.DataFrame(rows)
