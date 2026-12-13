"""
tourism_utils.py  -  shared code for the Tourism Experience Analytics project
=============================================================================
Used by BOTH the modelling notebook and the Streamlit app, so that a model saved
with joblib in the notebook can be loaded and used in the app.

Keep this file in the same folder as the notebook / app.py.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODE_ORDER = ["Business", "Couples", "Family", "Friends", "Solo"]

# raw columns a model needs as INPUT (this is what the Streamlit app must supply)
INPUT_COLS = ["UserContinent", "UserRegion", "UserCountry", "VisitYear", "VisitMonth",
              "AttractionId", "AttractionType", "AttractionTheme", "AttractionLocation"]


# ----------------------------------------------------------------------------------
# 1. Feature engineering + leakage-safe target encoding (sklearn-compatible)
# ----------------------------------------------------------------------------------
class BasicFeatures(BaseEstimator, TransformerMixin):
    """Adds the temporal / geography features (stateless, no leakage possible)."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        m, y = X["VisitMonth"], X["VisitYear"]
        X["MonthSin"] = np.sin(2 * np.pi * m / 12)
        X["MonthCos"] = np.cos(2 * np.pi * m / 12)
        X["Quarter"] = (m - 1) // 3 + 1
        X["IsDrySeason"] = m.between(5, 9).astype(int)
        X["IsHolidayMonth"] = m.isin([6, 7, 8, 12]).astype(int)
        X["IsCovidPeriod"] = ((y > 2020) | ((y == 2020) & (m >= 3))).astype(int)
        X["IsDomestic"] = (X["UserCountry"] == "Indonesia").astype(int)
        return X


class TargetStats(BaseEstimator, TransformerMixin):
    """
    Smoothed per-group target statistics, computed from the TRAINING data only.

    kind="mean"  -> group mean of a numeric target       (e.g. attraction average rating)
    kind="share" -> group share of each class of a label (e.g. attraction visit-mode mix)

    Leakage control
    * fit_transform (training rows): OUT-OF-FOLD encoding. Each training row is encoded with
      statistics from the OTHER folds only, so it never sees its own target.
      (Leave-one-out is NOT used on purpose: with LOO the encoded value moves opposite to the
      row's own target inside a group, and tree models can decode the answer from it.)
    * transform (validation / test / app): statistics from the full training data.
    * Unseen groups fall back to the global prior; smoothing handles small groups.
    """
    def __init__(self, group_cols, kind="mean", smoothing=20.0, add_count=False,
                 n_folds=5, random_state=42):
        self.group_cols = group_cols
        self.kind = kind
        self.smoothing = smoothing
        self.add_count = add_count
        self.n_folds = n_folds
        self.random_state = random_state

    def _targets(self, y):
        y = np.asarray(y)
        if self.kind == "mean":
            return y.reshape(-1, 1).astype(float)
        return (y[:, None] == self.classes_[None, :]).astype(float)

    @staticmethod
    def _group_stats(keys, Y):
        df = pd.DataFrame(Y)
        df["_k"] = keys
        grp = df.groupby("_k")
        return grp.sum(), grp.size()

    def _apply(self, stats, keys, prior):
        sums, cnts = stats
        s = np.nan_to_num(sums.reindex(keys).to_numpy(dtype=float))
        n = np.nan_to_num(cnts.reindex(keys).to_numpy(dtype=float))
        return (s + self.smoothing * prior) / (n[:, None] + self.smoothing), n

    def fit(self, X, y):
        y = np.asarray(y)
        if self.kind == "share":
            self.classes_ = np.unique(y)
        Y = self._targets(y)
        self.prior_ = Y.mean(axis=0)
        self.stats_ = {g: self._group_stats(X[g].to_numpy(), Y) for g in self.group_cols}
        return self

    def _names_blocks(self, enc_list, n_list):
        blocks = []
        for enc, n in zip(enc_list, n_list):
            blocks.append(enc)
            if self.add_count:
                blocks.append(np.log1p(n)[:, None])
        return np.hstack(blocks)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        Y = self._targets(y)
        fold = np.random.RandomState(self.random_state).randint(0, self.n_folds, len(X))
        encs, ns = [], []
        for g in self.group_cols:
            keys = X[g].to_numpy()
            enc = np.zeros((len(X), Y.shape[1]))
            for f in range(self.n_folds):
                tr, va = fold != f, fold == f
                stats = self._group_stats(keys[tr], Y[tr])
                enc[va], _ = self._apply(stats, keys[va], self.prior_)
            encs.append(enc)
            ns.append(self._apply(self.stats_[g], keys, self.prior_)[1])   # full-train count
        return self._names_blocks(encs, ns)

    def transform(self, X):
        encs, ns = [], []
        for g in self.group_cols:
            e, n = self._apply(self.stats_[g], X[g].to_numpy(), self.prior_)
            encs.append(e)
            ns.append(n)
        return self._names_blocks(encs, ns)

    def get_feature_names_out(self, input_features=None):
        names = []
        for g in self.group_cols:
            if self.kind == "mean":
                names.append(f"{g}_mean_target")
            else:
                names += [f"{g}_share_{c}" for c in self.classes_]
            if self.add_count:
                names.append(f"{g}_log_count")
        return np.array(names, dtype=object)


class GroupMeanRegressor(BaseEstimator, RegressorMixin):
    """Baseline: predict the (smoothed) mean rating of a group, e.g. each attraction."""
    def __init__(self, col="AttractionId", smoothing=0.0):
        self.col = col
        self.smoothing = smoothing

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.global_ = y.mean()
        g = pd.DataFrame({"k": X[self.col].to_numpy(), "y": y}).groupby("k").y.agg(["sum", "count"])
        self.map_ = (g["sum"] + self.smoothing * self.global_) / (g["count"] + self.smoothing)
        return self

    def predict(self, X):
        return X[self.col].map(self.map_).fillna(self.global_).to_numpy()


def make_preprocessor(task):
    """task = 'regression' (target: Rating)  or  'classification' (target: VisitMode, int-encoded)"""
    kind = "mean" if task == "regression" else "share"
    num = ["VisitYear", "VisitMonth", "MonthSin", "MonthCos", "Quarter",
           "IsDrySeason", "IsHolidayMonth", "IsCovidPeriod", "IsDomestic"]
    low = ["UserContinent", "UserRegion", "AttractionType", "AttractionTheme", "AttractionLocation"]
    return ColumnTransformer([
        ("num", "passthrough", num),
        ("ohe_low", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low),
        ("ohe_country", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=150,
                                      sparse_output=False), ["UserCountry"]),
        ("attr_stats", TargetStats(["AttractionId"], kind, smoothing=20, add_count=True), ["AttractionId"]),
        ("type_stats", TargetStats(["AttractionType"], kind, smoothing=20), ["AttractionType"]),
        ("country_stats", TargetStats(["UserCountry"], kind, smoothing=30), ["UserCountry"]),
        ("region_stats", TargetStats(["UserRegion"], kind, smoothing=30), ["UserRegion"]),
    ], sparse_threshold=0.0)


def make_model_pipeline(task, estimator, scale=False):
    steps = [("basic", BasicFeatures()), ("prep", make_preprocessor(task))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


# ----------------------------------------------------------------------------------
# 2. Helpers for the app: score every attraction for a user profile
# ----------------------------------------------------------------------------------
def profile_frame(items, continent, region, country, month, year):
    """One row per attraction, carrying the user's profile -> ready for model.predict"""
    df = items[["AttractionId", "Attraction", "AttractionType", "AttractionTheme", "AttractionLocation"]].copy()
    df["UserContinent"], df["UserRegion"], df["UserCountry"] = continent, region, country
    df["VisitMonth"], df["VisitYear"] = month, year
    return df


def predict_ratings_for_profile(reg_model, items, continent, region, country, month, year=2019):
    df = profile_frame(items, continent, region, country, month, year)
    df["PredictedRating"] = np.clip(reg_model.predict(df[INPUT_COLS]), 1, 5)
    return df.sort_values("PredictedRating", ascending=False)[["Attraction", "AttractionType", "AttractionLocation", "PredictedRating"]]


def predict_mode_for_profile(clf_model, classes, items, popularity, continent, region, country, month, year=2019):
    """
    Probability of each visit mode for a user profile.
    The user has not chosen an attraction yet, so we average the model's probabilities over all
    attractions, weighted by how popular each attraction is.
    """
    df = profile_frame(items, continent, region, country, month, year)
    proba = clf_model.predict_proba(df[INPUT_COLS])
    w = df["AttractionId"].map(popularity).fillna(0).to_numpy()
    w = w / w.sum()
    return pd.Series(w @ proba, index=classes).sort_values(ascending=False)


# ----------------------------------------------------------------------------------
# 3. Recommender: popularity / segment / item-CF / SVD / content / hybrid
# ----------------------------------------------------------------------------------
def _cos_cols(M):
    n = np.linalg.norm(M, axis=0)
    n[n == 0] = 1.0
    A = M / n
    S = A.T @ A
    np.fill_diagonal(S, 0.0)
    return S


def minmax_rows(S, seen=None):
    """Scale every row to 0-1 over the items that are not yet seen."""
    S = np.asarray(S, float)
    ref = np.where(seen, np.nan, S) if seen is not None else S
    with np.errstate(all="ignore"):
        lo, hi = np.nanmin(ref, axis=1, keepdims=True), np.nanmax(ref, axis=1, keepdims=True)
    lo, hi = np.nan_to_num(lo), np.nan_to_num(hi)
    rng = hi - lo
    out = np.where(rng > 0, (S - lo) / np.where(rng > 0, rng, 1), 0.0)
    return out


class TourismRecommender:
    SEG_KEYS = [(), ("VisitMode",), ("UserContinent",), ("UserCountry",),
                ("UserContinent", "VisitMode"), ("UserCountry", "VisitMode")]

    def __init__(self, items, svd_k=6, shrink=10.0):
        self.items = items.reset_index(drop=True)
        self.item_ids = self.items["AttractionId"].to_numpy()
        self.idx = {a: i for i, a in enumerate(self.item_ids)}
        self.n_items = len(self.item_ids)
        self.svd_k, self.shrink = svd_k, shrink
        # defaults, overwritten after tuning in the notebook
        self.chain_ = [(), ("UserContinent",), ("UserContinent", "VisitMode")]
        self.lam_ = 30.0
        self.weights_ = {"cf": 1, "svd": 0, "content": 1, "segment": 1, "quality": 0}
        self.cold_weights_ = {"segment": 1, "quality": 0}

    # ---- helpers ------------------------------------------------------------------
    def matrix_from(self, inter):
        """(user_ids, R) : mean rating per (user, attraction), 0 = not rated"""
        j = inter["AttractionId"].map(self.idx)
        pair = (inter.assign(j=j).dropna(subset=["j"])
                .groupby(["UserId", "j"]).Rating.mean().reset_index())
        users = pair["UserId"].unique()
        ui = pd.Series(np.arange(len(users)), index=users)
        R = np.zeros((len(users), self.n_items))
        R[ui[pair["UserId"]].to_numpy(), pair["j"].astype(int).to_numpy()] = pair["Rating"].to_numpy()
        return users, R

    # ---- fit ------------------------------------------------------------------------
    def fit(self, inter):
        """inter columns: UserId, AttractionId, Rating, UserContinent, UserCountry, VisitMode"""
        _, R = self.matrix_from(inter)
        mask = R > 0
        gm = R[mask].mean()
        cnt, tot = mask.sum(0), R.sum(0)
        self.global_mean_ = gm
        self.item_mean_ = (tot + self.shrink * gm) / (cnt + self.shrink)
        self.item_pop_ = cnt / cnt.sum()
        self.S_cf_ = _cos_cols(R)
        Rc = (R - self.item_mean_) * mask
        self.S_adj_ = _cos_cols(Rc)
        self.svd_components_ = TruncatedSVD(self.svd_k, random_state=42).fit(Rc).components_
        # content matrix (attraction type / theme / location, L2-normalised)
        parts = []
        for col, w in [("AttractionType", 1.0), ("AttractionTheme", 0.6), ("AttractionLocation", 0.6)]:
            parts.append(pd.get_dummies(self.items[col]).astype(float).to_numpy() * w)
        C = np.hstack(parts)
        self.content_ = C / np.linalg.norm(C, axis=1, keepdims=True)
        # segment popularity tables (counts of visits per attraction in each segment)
        j = inter["AttractionId"].map(self.idx).to_numpy()
        self.seg_tables_ = {}
        for cols in self.SEG_KEYS:
            if cols == ():
                self.seg_tables_[cols] = {(): np.bincount(j, minlength=self.n_items).astype(float)}
                continue
            d = inter[list(cols)].copy()
            d["_j"] = j
            ct = d.groupby(list(cols) + ["_j"]).size().unstack(fill_value=0).reindex(
                columns=range(self.n_items), fill_value=0)
            self.seg_tables_[cols] = {(k if isinstance(k, tuple) else (k,)): row.to_numpy(float)
                                      for k, row in ct.iterrows()}
        return self

    # ---- score components --------------------------------------------------------------
    def segment_probs(self, ctx):
        """Hierarchical (shrunk) probability of each attraction for a segment ctx={'UserContinent':..,...}"""
        p = None
        for cols in self.chain_:
            if any(ctx.get(c) is None for c in cols):
                continue
            counts = self.seg_tables_[cols].get(tuple(ctx[c] for c in cols))
            if cols == ():
                p = counts / counts.sum()
            elif counts is not None:
                p = (counts + self.lam_ * p) / (counts.sum() + self.lam_)
        return p

    def segment_matrix(self, ctx_df):
        cols = sorted({c for ch in self.chain_ for c in ch})
        out = np.zeros((len(ctx_df), self.n_items))
        if not cols:                                   # global popularity only
            out[:] = self.segment_probs({})
            return out
        keys = ctx_df[cols].astype(object).where(ctx_df[cols].notna(), None)
        cache = {}
        for r, row in enumerate(keys.itertuples(index=False, name=None)):
            if row not in cache:
                cache[row] = self.segment_probs(dict(zip(cols, row)))
            out[r] = cache[row]
        return out

    def component_scores(self, R, ctx_df=None):
        mask = R > 0
        pref = np.clip(R - 2, 0, None)                       # 3★->1, 4★->2, 5★->3
        comp = {"quality": np.tile(self.item_mean_, (len(R), 1)),
                "pop": np.tile(self.item_pop_, (len(R), 1)),
                "cf": pref @ self.S_cf_}
        Rc = (R - self.item_mean_) * mask
        comp["svd"] = self.item_mean_ + (Rc @ self.svd_components_.T) @ self.svd_components_
        prof = pref @ self.content_
        nrm = np.linalg.norm(prof, axis=1, keepdims=True)
        comp["content"] = np.where(nrm > 0, prof / np.where(nrm > 0, nrm, 1), 0) @ self.content_.T
        if ctx_df is not None:
            comp["segment"] = self.segment_matrix(ctx_df)
        return comp

    def hybrid_scores(self, comp, weights, seen):
        total = 0.0
        for k, w in weights.items():
            if w and k in comp:
                total = total + w * minmax_rows(comp[k], seen)
        total = np.where(seen, -np.inf, total)
        return total

    # ---- rating prediction (for RMSE) -------------------------------------------------
    def predict_ratings(self, R, method="knn"):
        mask = R > 0
        if method == "item_mean":
            return np.tile(self.item_mean_, (len(R), 1))
        Rc = (R - self.item_mean_) * mask
        if method == "bias":
            n = np.maximum(mask.sum(1, keepdims=True), 1)
            off = Rc.sum(1, keepdims=True) / n
            return np.clip(self.item_mean_ + off, 1, 5)
        if method == "knn":
            num = Rc @ self.S_adj_
            den = mask.astype(float) @ np.abs(self.S_adj_)
            return np.clip(self.item_mean_ + np.where(den > 0, num / np.where(den > 0, den, 1), 0), 1, 5)
        if method == "svd":
            return np.clip(self.item_mean_ + (Rc @ self.svd_components_.T) @ self.svd_components_, 1, 5)
        raise ValueError(method)

    # ---- public API for the app --------------------------------------------------------
    def recommend(self, ctx, ratings=None, k=10, weights=None):
        """
        ctx     : {'UserContinent': 'Europe', 'UserCountry': 'France', 'VisitMode': 'Couples'}  (None allowed)
        ratings : optional {AttractionId: rating} history  -> personalised hybrid
                  none/empty                               -> cold-start segment recommender
        """
        R = np.zeros((1, self.n_items))
        for a, r in (ratings or {}).items():
            if a in self.idx:
                R[0, self.idx[a]] = r
        seen = R > 0
        comp = self.component_scores(R, pd.DataFrame([ctx]))
        w = weights or (self.weights_ if seen.any() else self.cold_weights_)
        S = self.hybrid_scores(comp, w, seen)[0]
        order = [i for i in np.argsort(-S) if np.isfinite(S[i])][:k]
        out = self.items.iloc[order][["Attraction", "AttractionType", "AttractionLocation"]].copy()
        out["Score"] = S[order]
        out["AvgRating"] = self.item_mean_[order]
        out["Popularity"] = self.item_pop_[order]
        return out.reset_index(drop=True)
