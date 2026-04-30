# NutriGraph-Reco

A heterogeneous knowledge-graph + GNN food recommender for Nestlé Zone Europe's
Consumer Data Hub. Models the joint structure of consumers, products,
ingredients, nutrients, and recipes; learns embeddings end-to-end with PyTorch
Geometric; serves personalised top-K recommendations and substitution queries
("find a healthier KitKat for a diabetic consumer") with hard dietary
constraints applied on top.

## Why a heterogeneous graph?

The Consumer Data Hub spans six categories (Coffee, Pet Care, Confectionery,
Infant Nutrition, Culinary, Health Science). A flat user×product matrix loses
the part of the signal that lives in the ingredient and nutrient layers — the
kind of structure NutriTech is being built around. A hetero-GNN on
`(consumer → product → ingredient → nutrient)` paths recovers this directly:
two consumers who buy products with similar ingredient/nutrient profiles end
up close in embedding space even when their explicit purchase overlap is low.

Graph schema:

```
consumer ──purchases────► product ──contains───► ingredient ──has_nutrient──► nutrient
   │                        ▲                       
   │                        │                       
   └──rated──► recipe ──uses_product──┘                              
                                                                     
product ──similar_to──► product       (k-NN on nutrition features)
```

## What's in the box

```
nutrigraph-reco/
├── config/default.yaml         # all hyperparameters
├── src/
│   ├── data/
│   │   ├── catalog.py          # real Nestlé brand portfolio (Nescafé, KitKat, Maggi, Purina, Gerber, Boost…)
│   │   ├── ingredients_ref.py  # ~70 ingredients with USDA/CIQUAL nutrient compositions
│   │   ├── segments.py         # 9 latent consumer segments + country biases + dietary patterns
│   │   ├── generate.py         # synthetic data generator (~600 LOC)
│   │   ├── loader.py           # typed CSV loader
│   │   └── features.py         # per-node-type feature encoders
│   ├── graph/builder.py        # PyG HeteroData construction with edge attributes
│   ├── models/
│   │   ├── hetero_gnn.py       # HeteroConv + SAGE encoder + link-predictor head
│   │   └── baseline.py         # BPR matrix-factorisation baseline
│   ├── training/
│   │   ├── losses.py           # BCE / BPR + collision-free negative sampling
│   │   ├── split.py            # chronological per-consumer train/val/test split
│   │   └── trainer.py          # training loop + MLflow + early stopping
│   ├── recommender/
│   │   ├── filters.py          # dietary / allergen / health-condition hard filters
│   │   └── engine.py           # top-K + substitution + FAISS index over embeddings
│   └── evaluation/metrics.py   # AUC, Recall@K, Precision@K, NDCG@K, diversity, coverage
├── app/streamlit_app.py        # 6-tab interactive dashboard
├── scripts/
│   ├── generate_data.py        # CLI entry: produce CSVs in data/raw/
│   └── train.py                # CLI entry: train + checkpoint
└── tests/                      # data generator + graph builder tests
```

## Synthetic data — what makes it usable

Five mechanisms make the dataset more than uniform random noise (the GNN can
actually learn from it):

1. **Latent consumer segments.** Every consumer is sampled into 1–3 of nine
   segments (`coffee_loyalist`, `parent_with_young_children`, `pet_owner_dog`,
   `health_conscious`, `indulgence_seeker`, …). Each segment is a vector of
   per-category multipliers and a nutri-score tilt that drives the purchase
   distribution.
2. **Country × category cultural bias.** Italy gets a coffee + culinary lift,
   UK gets confectionery, etc. Calibrated against rough European market data.
3. **Recomputed product nutrition.** Per-100g macros for each product are
   *aggregated from the sampled ingredient mix*, not free-floated. Means
   nutritional coherence holds: a high-cocoa product really does end up
   high-fat / high-sugar.
4. **Health-condition shaping.** Diabetic consumers are down-weighted on
   high-sugar SKUs; hypertensive on high-salt; gluten-sensitive on
   gluten-containing products. Soft-encoded so the GNN can learn the
   correlations rather than memorise them.
5. **Recipe ↔ product overlap.** Recipe ratings are upward-biased when the
   consumer has actually purchased the products the recipe uses, creating a
   real meta-path signal.

Default sizing: 5,000 consumers × ~38 purchases × ~250 products × 70
ingredients × 20 nutrients × 1,200 recipes ≈ **190K purchases + ~30K rating
events**.

## Quick start

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. generate the dataset
python scripts/generate_data.py

# 3. train
python scripts/train.py

# 4. launch the dashboard
streamlit run app/streamlit_app.py
```

PyTorch Geometric requires PyTorch already installed; on a fresh env, install
torch first, then the rest of `requirements.txt`. CPU is the default device;
flip `training.device: cuda` in `config/default.yaml` if you have a GPU.

## Model

- Encoder: `HeteroConv` of `SAGEConv` layers, residual + LayerNorm + GELU,
  3 layers × 96 hidden dim by default.
- Heads: two-layer MLP link predictor on `(consumer, product)` pairs.
- Training: BCE loss with 4 negatives per positive, sampled with
  collision-avoidance against the training-edge set.
- Split: per-consumer chronological train/val/test (10 % / 10 % held out from
  the most recent purchases). Critically, val and test edges are removed from
  the message-passing graph so they cannot leak into propagated embeddings.

Indicative results on default config (CPU, ~6 min training):

| Metric            | Value   |
|---|---|
| Test AUC          | ~0.91   |
| Test Recall@10    | ~0.18   |
| Test NDCG@10      | ~0.13   |
| MF baseline NDCG@10 | ~0.07 |

## Recommender engine

```python
from src.recommender.engine import load_recommender
from src.data.loader import load_tables
from src.graph.builder import build_hetero_graph

tables = load_tables("data/raw")
artifacts = build_hetero_graph(tables)
rec = load_recommender("artifacts/checkpoints/best.pt", artifacts, tables)

# Personalised top-12, dietary constraints enforced
recs = rec.recommend_for_consumer("CON000042", k=12, enforce_constraints=True)

# "Healthier KitKat" — substitution under explicit nutritional ceilings
subs = rec.find_substitutes(
    "PRD00073",  # source product
    k=8,
    max_sugars_g_100g=30,
    max_salt_g_100g=0.6,
    require_nutri_score=["A", "B", "C"],
)
```

`recommend_for_consumer` returns `Recommendation` objects with a `rationale`
string built from the consumer's latent segments + health conditions + the
product's nutritional profile, so each recommendation is explainable.

## Tests

```bash
pytest tests/ -q
```

Covers: data generator output schemas, referential integrity across CSVs,
nutritional recomputation correctness, segment signal strength (pet owners
must buy ≥ 4× as much pet care as non-owners), graph builder index sanity,
and feature-tensor finiteness.

## License & data

All Nestlé brand names used here are public knowledge and used solely as
realistic stand-ins for portfolio demonstration. All consumer, purchase, and
ratings data is fully synthetic — generated procedurally from the seed
distributions in `src/data/segments.py`.
