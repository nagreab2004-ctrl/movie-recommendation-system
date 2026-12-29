"""Content-based movie recommender written with NumPy and Pandas only."""
import numpy as np
import pandas as pd

# How much each shared attribute matters.
WEIGHTS = {
    "genre": 3.0,
    "director": 2.5,
    "creative_type": 1.5,
    "source": 1.0,
    "mpaa": 0.5,
    "distributor": 0.3,
}


class MovieRecommender:
    def __init__(self, csv_path="movies.csv"):
        self.movies = pd.read_csv(csv_path, dtype={"title": str, "year": "Int64"})
        year = self.movies["year"].astype("string").fillna("unknown year")
        self.movies["label"] = self.movies["title"] + " (" + year + ")"
        self.features = self._build_features()
        self.quality = self._weighted_rating()

    def _build_features(self):
        """One row per movie: weighted one-hot columns, scaled to unit length."""
        blocks = [
            pd.get_dummies(self.movies[column]).to_numpy(dtype=np.float32) * weight
            for column, weight in WEIGHTS.items()
        ]
        matrix = np.hstack(blocks)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1, norms)

    def _weighted_rating(self):
        """IMDB-style weighted rating, so a few votes cannot top the chart."""
        rating = self.movies["rating"]
        votes = self.movies["votes"].fillna(0)
        mean = rating.mean()
        minimum = votes.quantile(0.60)
        score = (votes * rating.fillna(mean) + minimum * mean) / (votes + minimum)
        return score.to_numpy()

    def recommend(self, label, count=10, quality_weight=0.2):
        """Return the movies most similar to the one named by `label`."""
        matches = np.flatnonzero(self.movies["label"].to_numpy() == label)
        if matches.size == 0:
            raise ValueError(f"Movie not found: {label}")
        index = matches[0]

        # Rows are unit length, so the dot product is the cosine similarity.
        similarity = self.features @ self.features[index]
        score = (1 - quality_weight) * similarity + quality_weight * self.quality / 10
        score[index] = -np.inf
        score[similarity <= 0] = -np.inf  # nothing in common

        order = np.argsort(score)[::-1][:count]
        order = order[np.isfinite(score[order])]
        result = self.movies.iloc[order].copy()
        result["match"] = (similarity[order] * 100).clip(0, 100).round()
        return result

    def top_rated(self, genre=None, count=10):
        """Best movies overall, or within one genre."""
        result = self.movies.assign(score=self.quality)
        if genre:
            result = result[result["genre"] == genre]
        return result.sort_values("score", ascending=False).head(count)

    def genres(self):
        return sorted(self.movies["genre"].dropna().unique())
