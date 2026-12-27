import math
import numpy as np
from sklearn.linear_model import LinearRegression
import xgboost as xgb

from .params import PARAMS_BM25F, PARAMS_WINDOW
from .scorers import AScorer, BM25FScorer, SmallestWindowScorer


class PointwiseLearner:
    def __init__(self):
        self.model = None

    def train_model(self, x, y):
        self.model = LinearRegression(fit_intercept=True)
        self.model.fit(x, y)

    def predict_model(self, x):
        return self.model.predict(x)


class GBDTLearner:
    def __init__(self):
        self.params = None
        self.model = None

    def train_model(self, dtrain, evallist, num_rounds=10):
        self.params = {
            "booster": "gbtree",
            "objective": "rank:pairwise",
            "eval_metric": "ndcg",
            "eta": 0.05,
            "max_depth": 3,
            "gamma": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": 42,
        }
        kwargs = {
            "params": self.params,
            "dtrain": dtrain,
            "num_boost_round": num_rounds,
            "evals": evallist,
            "verbose_eval": False,
        }
        if len(evallist) > 1:
            kwargs["early_stopping_rounds"] = 15
        self.model = xgb.train(**kwargs)

    def predict_model(self, dtest):
        if getattr(self.model, "best_iteration", None) is not None:
            return self.model.predict(
                dtest, iteration_range=(0, self.model.best_iteration + 1)
            )
        return self.model.predict(dtest)


class BestModel:
    """5-fold query-grouped XGBoost ranker over 24 engineered raw + normalized features."""

    def __init__(self):
        self.models = []
        self.params = {
            "booster": "gbtree",
            "objective": "rank:ndcg",
            "eval_metric": "ndcg",
            "eta": 0.03,
            "max_depth": 4,
            "min_child_weight": 2.0,
            "gamma": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "seed": 42,
        }

    def extract_features_and_groups(self, query_dict, idf):
        tfidf_scorer = AScorer(
            idf,
            query_weight_scheme={"tf": "l", "df": "t", "norm": "c"},
            doc_weight_scheme={"tf": "l", "df": "n", "norm": None},
        )
        bm25f_scorer = BM25FScorer(idf, query_dict, PARAMS_BM25F)
        bm25f_text_scorer = BM25FScorer(
            idf, query_dict, {**PARAMS_BM25F, "pagerank_lambda": 0.0}
        )
        window_scorer = SmallestWindowScorer(idf, query_dict, PARAMS_WINDOW)

        features = []
        groups = []

        for query, url_dict in query_dict.items():
            groups.append(len(url_dict))
            q_vec = tfidf_scorer.get_query_vector(query)
            unique_q_terms = {w.lower() for w in query.query_words}
            q_len = float(len(unique_q_terms))

            q_rows = []
            for doc in url_dict.values():
                d_vec = tfidf_scorer.get_doc_vector(query, doc)
                tfidf_feats = [
                    sum(q_vec[t] * d_vec[field].get(t, 0.0) for t in q_vec)
                    for field in tfidf_scorer.TFTYPES
                ]

                bm25f_full = bm25f_scorer.get_sim_score(query, doc)
                bm25f_text = bm25f_text_scorer.get_sim_score(query, doc)
                min_win = window_scorer.get_smallest_window(query, doc)
                win_ratio = (
                    (q_len / min_win) if (q_len > 0 and not math.isinf(min_win)) else 0.0
                )
                win_boost = window_scorer.get_boost_score(query, doc)

                pr = float(doc.pagerank) if doc.pagerank is not None else 0.0
                log_pr = math.log(pr + 1.0)
                body_len = float(doc.body_length) if doc.body_length is not None else 0.0
                url_len = float(len(tfidf_scorer.parse_url(doc.url, token=True)))
                title_len = float(sum(tfidf_scorer.parse_title(doc.title).values()))
                anchor_total = float(sum(doc.anchors.values())) if doc.anchors else 0.0

                matched_terms = sum(
                    1
                    for t in unique_q_terms
                    if any(d_vec[field].get(t, 0.0) > 0.0 for field in tfidf_scorer.TFTYPES)
                )
                term_coverage = (matched_terms / q_len) if q_len > 0 else 0.0

                q_rows.append(
                    tfidf_feats
                    + [
                        bm25f_full,
                        bm25f_text,
                        win_ratio,
                        win_boost,
                        pr,
                        log_pr,
                        body_len,
                        url_len,
                        title_len,
                        anchor_total,
                        q_len,
                        term_coverage,
                    ]
                )

            q_arr = np.asarray(q_rows, dtype=np.float64)
            rel_cols = [0, 1, 2, 5, 6, 9]
            z_cols = []
            for col_idx in rel_cols:
                vals = q_arr[:, col_idx]
                std = np.std(vals)
                z_cols.append(
                    (vals - np.mean(vals)) / std if std > 1e-8 else np.zeros_like(vals)
                )

            bm25f_vals = q_arr[:, 5]
            z_cols.append(bm25f_vals - np.max(bm25f_vals))

            full_q_arr = np.hstack([q_arr, np.column_stack(z_cols)])
            features.extend(full_q_arr.tolist())

        return np.asarray(features, dtype=np.float64), groups

    def _get_kfold_splits(self, X, y, groups, n_splits=5, seed=42):
        rng = np.random.default_rng(seed)
        folds = np.array_split(rng.permutation(len(groups)), n_splits)

        splits = []
        for fold_idx in range(n_splits):
            val_q_set = set(folds[fold_idx].tolist())
            tr_idx, va_idx, tr_groups, va_groups = [], [], [], []
            offset = 0
            for q_idx, g_size in enumerate(groups):
                indices = list(range(offset, offset + g_size))
                if q_idx in val_q_set:
                    va_idx.extend(indices)
                    va_groups.append(g_size)
                else:
                    tr_idx.extend(indices)
                    tr_groups.append(g_size)
                offset += g_size
            splits.append(
                (X[tr_idx], y[tr_idx], tr_groups, X[va_idx], y[va_idx], va_groups)
            )
        return splits

    def _query_zscore(self, preds, groups):
        normed = np.zeros_like(preds, dtype=np.float64)
        offset = 0
        for g_size in groups:
            sl = preds[offset : offset + g_size]
            std = np.std(sl)
            normed[offset : offset + g_size] = (
                (sl - np.mean(sl)) / std if std > 1e-8 else sl
            )
            offset += g_size
        return normed

    def train_and_predict(self, train_query_dict, y_all, test_query_dict, idf):
        X_all, groups_all = self.extract_features_and_groups(train_query_dict, idf)
        X_test, groups_test = self.extract_features_and_groups(test_query_dict, idf)

        dtest = xgb.DMatrix(X_test)
        dtest.set_group(groups_test)

        self.models = []
        ensemble_preds = np.zeros(X_test.shape[0], dtype=np.float64)
        splits = self._get_kfold_splits(X_all, y_all, groups_all, n_splits=5, seed=42)

        for fold_idx, (X_tr, y_tr, g_tr, X_va, y_va, g_va) in enumerate(splits):
            fold_params = {**self.params, "seed": 42 + fold_idx}

            dtrain = xgb.DMatrix(X_tr, label=np.clip(np.rint(y_tr), 0, 3))
            dtrain.set_group(g_tr)

            dval = xgb.DMatrix(X_va, label=np.clip(np.rint(y_va), 0, 3))
            dval.set_group(g_va)

            model = xgb.train(
                fold_params,
                dtrain,
                num_boost_round=500,
                evals=[(dtrain, "train"), (dval, "val")],
                early_stopping_rounds=35,
                verbose_eval=False,
            )
            self.models.append(model)

            if getattr(model, "best_iteration", None) is not None:
                fold_pred = model.predict(
                    dtest, iteration_range=(0, model.best_iteration + 1)
                )
            else:
                fold_pred = model.predict(dtest)

            ensemble_preds += self._query_zscore(fold_pred, groups_test)

        return ensemble_preds / len(self.models)