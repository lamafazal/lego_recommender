# LEGO Visual Recommender

A recommendation system that learns which LEGO sets you like from how they look. You swipe like or dislike on set images, a model is trained on your swipes, and it ranks the sets you haven't seen yet.

This is my first machine learning project. It covers image embeddings, classification, similarity search, and recommendation.

## How it works

1. **Data:** Set metadata and images come from Rebrickable's free LEGO dataset and API.
2. **Features:** A pretrained CLIP model turns each set image into an embedding, so visually similar sets end up close together.
3. **Personalization:** A swipe interface collects likes and dislikes. A logistic regression classifier is trained on those ratings and retrains as new ratings come in.
4. **Evaluation:** Precision@5 on held-out ratings, compared against a similarity-based baseline built with FAISS.
5. **Recommendations:** Unseen sets are ranked by the model's predicted preference score, and the top five are shown.

## Tech stack

- Python
- CLIP (pretrained image embeddings)
- scikit-learn (logistic regression)
- FAISS (similarity search baseline)
- Streamlit (swipe interface)
- Rebrickable dataset and API
lego-visual-recommender/
├── app.py                    # Streamlit swipe interface
├── requirements.txt          # Python dependencies
├── README.md
├── .gitignore
├── data/                     # Rebrickable metadata and set images (not uploaded)
├── embeddings/               # Saved CLIP embeddings (not uploaded)
└── src/
    ├── collect_data.py       # Downloads set metadata and images
    ├── extract_features.py   # Generates CLIP embeddings for each image
    ├── train_model.py        # Trains the logistic regression on your ratings
    ├── baseline_faiss.py     # FAISS similarity baseline
    └── evaluate.py           # Computes Precision@5

## Evaluation

Precision@5 is the fraction of the top 5 recommended sets that you actually liked, measured on ratings the model did not train on.

| Method | Precision@5 |
|---|---|
| FAISS similarity baseline | TBD |
| Logistic regression | TBD |

## Possible improvements

- Use metadata (theme, piece count, year) along with the image embeddings
- Try other classifiers
- Add text search using CLIP's text encoder

## Credits

Rebrickable for the dataset, OpenAI for CLIP, and Meta AI for FAISS. LEGO is a trademark of the LEGO Group, which does not sponsor or endorse this project.
