# MovieIQ — Stage 5 (Streamlit Dashboard)
# ======================================================================
# Import Libraries
# ======================================================================
import ast
import warnings
warnings.filterwarnings("ignore")
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
sns.set_theme(style="darkgrid", palette="viridis")
st.set_page_config(page_title="MovieIQ", page_icon="🎬", layout="wide")
RANDOM_STATE = 42

# ---------- data loading & cleaning ----------
def parse_genres(genre_str):
    try:
        parsed = ast.literal_eval(genre_str)
        return [d["name"] for d in parsed if "name" in d]
    except (ValueError, SyntaxError, TypeError):
        return []
    
@st.cache_data
def get_data():
    df = pd.read_csv("movies.csv")
    df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()
    df["genre_list"] = df["genres"].apply(parse_genres)
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")
    df = df.drop(columns=["genre_list"])  # lists aren't hashable; caching only needs primary_genre
    df["success"] = (df["revenue"] > df["budget"]).astype(int)
    return df

# ---------- model training ----------
def build_feature_matrix(df, encoder=None, fit_encoder=False):
    numeric = df[["budget", "popularity", "runtime", "vote_average"]].reset_index(drop=True)
    genre = df[["primary_genre"]].reset_index(drop=True)
    if fit_encoder:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        genre_encoded = encoder.fit_transform(genre)
    else:
        genre_encoded = encoder.transform(genre)
    genre_cols = encoder.get_feature_names_out(["primary_genre"])
    genre_df = pd.DataFrame(genre_encoded, columns=genre_cols)
    X = pd.concat([numeric, genre_df], axis=1)
    return X, encoder

@st.cache_resource
def get_model(df):
    X_all, encoder = build_feature_matrix(df, fit_encoder=True)
    y_all = df["success"].reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=RANDOM_STATE, stratify=y_all
    )
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=RANDOM_STATE, class_weight="balanced"
    )
    model.fit(X_train, y_train)

    from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, target_names=["Not Successful", "Successful"]),
    }
    feature_importance = pd.Series(model.feature_importances_, index=X_all.columns).sort_values(ascending=False)
    return {"model": model, "encoder": encoder, "metrics": metrics, "feature_importance": feature_importance}

def predict_single(model, encoder, budget, popularity, runtime, vote_average, primary_genre):
    row = pd.DataFrame([{
        "budget": budget, "popularity": popularity, "runtime": runtime,
        "vote_average": vote_average, "primary_genre": primary_genre,
    }])
    X, _ = build_feature_matrix(row, encoder=encoder, fit_encoder=False)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][1]
    return pred, proba

# ================================================================
# APP
# ================================================================
df = get_data()
model_result = get_model(df)
st.sidebar.title("🎬 MovieIQ")
st.sidebar.caption("Filter the dashboard")
all_genres = sorted(df["primary_genre"].unique())
true_min_vote = float(df["vote_average"].min())
true_max_vote = float(df["vote_average"].max())
if st.sidebar.button("🔄 Reset Filters"):
    st.session_state["genre_filter"] = all_genres
    st.session_state["vote_filter"] = true_min_vote
selected_genres = st.sidebar.multiselect("Genre", all_genres, default=all_genres, key="genre_filter")
min_vote = st.sidebar.slider(
    "Minimum vote average",
    true_min_vote, true_max_vote,
    true_min_vote, step=0.1, key="vote_filter",
)
filtered = df[df["primary_genre"].isin(selected_genres) & (df["vote_average"] >= min_vote)]


st.sidebar.markdown("---")
st.sidebar.metric("Movies matching filters", len(filtered))
st.sidebar.metric("Success rate (filtered)", f"{filtered['success'].mean():.1%}" if len(filtered) else "N/A")

st.title("MovieIQ — Predictive Analytics on Film Success")
st.caption("A movie is labeled **successful** when its revenue is greater than its budget.")

tab_problem, tab_overview, tab_eda, tab_stats, tab_model, tab_predict, tab_batch, tab_insights = st.tabs(
    ["🎯 Problem Statement", "📊 Overview", "🔍 EDA", "📈 Statistical Tests", "🌲 Model Performance",
      "🔮 Predict a Movie", "📁 Upload & Batch Predict",  "💡 Insights & Recommendations"]
)

with tab_problem:
    st.subheader("Problem Statement")
    st.markdown(
        """
A movie is labeled **successful** if `revenue > budget`. Simple and transparent, though it
ignores marketing spend, inflation, and time value of money.
        """
    )

    st.subheader("Business Objective")
    st.markdown(
        """
Predict, from a movie's basic attributes (budget, popularity, runtime, rating, genre),
whether it's likely to succeed — and package it as a self-serve dashboard.

**Stakeholders:** studios (flag risky projects before greenlighting) and investors
(gauge risk before co-financing).

**Approach:** clean data → EDA → statistical tests → train a Random Forest → ship as this
dashboard.

**Why classification?** We're predicting a category (success / not), not a number — the
target is the binary `success` column.
        """
    )

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total movies (filtered)", len(filtered))
    c2.metric("Avg. budget", f"${filtered['budget'].mean():,.0f}" if len(filtered) else "N/A")
    c3.metric("Avg. revenue", f"${filtered['revenue'].mean():,.0f}" if len(filtered) else "N/A")
    c4.metric("Success rate", f"{filtered['success'].mean():.1%}" if len(filtered) else "N/A")
    st.dataframe(
        filtered[["title", "primary_genre", "budget", "revenue", "popularity",
                  "runtime", "vote_average", "success"]].reset_index(drop=True),
        width="stretch", height=350,
    )

with tab_eda:
    st.subheader("Budget vs Revenue")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=filtered, x="budget", y="revenue", hue="success",
                     palette={0: "#d9534f", 1: "#5cb85c"}, alpha=0.6, ax=ax)
    if len(filtered):
        max_val = max(filtered["budget"].max(), filtered["revenue"].max())
        ax.plot([0, max_val], [0, max_val], "k--", linewidth=1)
    st.pyplot(fig)
    plt.close(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Movie Count by Genre")
        fig, ax = plt.subplots(figsize=(6, 5))
        counts = filtered["primary_genre"].value_counts()
        sns.barplot(x=counts.values, y=counts.index, ax=ax, color="#5b8def")
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.subheader("Success Rate by Genre")
        fig, ax = plt.subplots(figsize=(6, 5))
        rate = filtered.groupby("primary_genre")["success"].mean().sort_values(ascending=False)
        sns.barplot(x=rate.values, y=rate.index, ax=ax, color="#5cb85c")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Popularity / Runtime / Vote Average vs Success")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col in zip(axes, ["popularity", "runtime", "vote_average"]):
        sns.boxplot(data=filtered, x="success", y=col, ax=ax, hue="success",
                    palette={0: "#d9534f", 1: "#5cb85c"}, legend=False)
        ax.set_xticklabels(["Not Successful", "Successful"])
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(6, 5))
    num_cols = ["budget", "revenue", "popularity", "runtime", "vote_average", "success"]
    sns.heatmap(filtered[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with tab_stats:
    st.subheader("T-Test: popularity, successful vs not successful")
    if filtered["success"].nunique() == 2:
        pop_s = filtered.loc[filtered["success"] == 1, "popularity"]
        pop_f = filtered.loc[filtered["success"] == 0, "popularity"]
        t_stat, p_val = stats.ttest_ind(pop_s, pop_f, equal_var=False)
        st.write("**H0:** mean popularity is the same for both groups.")
        st.write(f"t-statistic = `{t_stat:.3f}`, p-value = `{p_val:.4f}`")
        if p_val < 0.05:
            st.success("Reject H0 — significant difference")
        else:
            st.info("Fail to reject H0 — no significant difference")
    else:
        st.warning("Need both success classes present in the current filter to run this test.")

    st.subheader("Chi-Square Test: genre vs success")
    if filtered["primary_genre"].nunique() > 1 and filtered["success"].nunique() == 2:
        contingency = pd.crosstab(filtered["primary_genre"], filtered["success"])
        chi2, p_val_chi, dof, _ = stats.chi2_contingency(contingency)
        st.write("**H0:** genre and success are independent.")
        st.write(f"chi2 = `{chi2:.3f}`, dof = `{dof}`, p-value = `{p_val_chi:.4f}`")
        if p_val_chi < 0.05:
            st.success("Reject H0 — genre is associated with success")
        else:
            st.info("Fail to reject H0 — no significant association")
    else:
        st.warning("Need more than one genre and both success classes present to run this test.")

with tab_model:
    m = model_result["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("Precision", f"{m['precision']:.1%}")
    c3.metric("Recall", f"{m['recall']:.1%}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(m["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Pred: Not Success", "Pred: Success"],
                    yticklabels=["True: Not Success", "True: Success"], ax=ax)
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.subheader("Feature Importance")
        fig, ax = plt.subplots(figsize=(6, 4))
        fi = model_result["feature_importance"]
        sns.barplot(x=fi.values, y=fi.index, color="#5b8def", ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Full classification report"):
        st.text(m["report"])
                
with tab_predict:
    st.subheader("Will your movie succeed?")
    st.caption("Enter a hypothetical movie's details and get a live prediction from the trained Random Forest.")

    colA, colB = st.columns(2)
    with colA:
        in_budget = st.number_input("Budget ($)", min_value=1000, value=100_000_000, step=1_000_000)
        in_popularity = st.slider("Popularity", 0.0, 100.0, 50.0)
        in_genre = st.selectbox("Primary genre", all_genres)
    with colB:
        in_runtime = st.number_input("Runtime (minutes)", min_value=30, max_value=300, value=120)
        in_vote = st.slider("Expected vote average", 0.0, 10.0, 6.0)

    if st.button("Predict success", type="primary"):
        pred, proba = predict_single(
            model_result["model"], model_result["encoder"],
            in_budget, in_popularity, in_runtime, in_vote, in_genre,
        )
        if pred == 1:
            st.success(f"✅ Predicted: **Success** (probability {proba:.1%})")
        else:
            st.error(f"❌ Predicted: **Not Successful** (probability of success: {proba:.1%})")
        st.caption(
            "Note: revenue was excluded as a feature (it directly defines the success "
            "label), so this predicts from budget scale, audience-facing signals, and genre only."
        )

with tab_batch:
    st.subheader("Upload a CSV for batch prediction")
    st.caption(
        "Upload a CSV containing one row per movie. Required columns: "
        "`budget`, `popularity`, `runtime`, `vote_average`, and either "
        "`primary_genre` (e.g. 'Drama') or `genres` (same list-of-dicts format as movies.csv)."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            upload_df = pd.read_csv(uploaded_file)

            # Derive primary_genre if the user gave `genres` instead (same format as movies.csv)
            if "primary_genre" not in upload_df.columns:
                if "genres" in upload_df.columns:
                    upload_df["genre_list"] = upload_df["genres"].apply(parse_genres)
                    upload_df["primary_genre"] = upload_df["genre_list"].apply(
                        lambda g: g[0] if g else "Unknown"
                    )
                    upload_df = upload_df.drop(columns=["genre_list"])
                else:
                    upload_df["primary_genre"] = "Unknown"

            required_cols = ["budget", "popularity", "runtime", "vote_average", "primary_genre"]
            missing_cols = [c for c in required_cols if c not in upload_df.columns]

            if missing_cols:
                st.error(f"Missing required column(s): {', '.join(missing_cols)}")
            else:
                X_upload, _ = build_feature_matrix(
                    upload_df[required_cols], encoder=model_result["encoder"], fit_encoder=False
                )
                predictions = model_result["model"].predict(X_upload)
                probabilities = model_result["model"].predict_proba(X_upload)[:, 1]

                result_df = upload_df.copy()
                result_df["predicted_success"] = predictions
                result_df["success_probability"] = probabilities.round(3)

                st.success(f"Predicted {len(result_df)} movie(s).")
                st.dataframe(result_df, width="stretch", height=350)

                csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download predictions as CSV",
                    data=csv_bytes,
                    file_name="movieiq_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Could not process file: {e}")
    else:
        st.info("Upload a CSV file above to get predictions for multiple movies at once.")

with tab_insights:
    st.subheader("Key Insights")

    corr_br = df["budget"].corr(df["revenue"])
    means = df.groupby("success")[["popularity", "runtime", "vote_average"]].mean()
    pop_gap = (means.loc[1, "popularity"] - means.loc[0, "popularity"])
    genre_success = df.groupby("primary_genre")["success"].mean().sort_values(ascending=False)
    fi_top = model_result["feature_importance"].head(3)

    st.markdown(
        f"""
- **Budget and revenue are strongly correlated (r = {corr_br:.2f})** — bigger budgets do tend to
  earn more revenue, but with a lot of scatter, so a big budget is not a guarantee of a
  proportionally big return.
- **Genre has almost no effect on success rate.** {genre_success.index[0]} has the highest
  success rate ({genre_success.iloc[0]:.1%}) and {genre_success.index[-1]} the lowest
  ({genre_success.iloc[-1]:.1%}) — only a few points apart. The Chi-Square test in the
  Statistical Tests tab confirms this isn't a statistically significant relationship.
- **Popularity shows the clearest (though still modest) gap between successful and
  unsuccessful movies** (Δ ≈ {pop_gap:.1f} points), and it's the only feature that came back
  statistically significant in testing.
- **The dataset is imbalanced** (~81% of movies are labeled successful), which makes plain
  accuracy a misleading metric — the model is much better at confirming likely hits than at
  flagging likely flops, which is usually the case a studio or investor cares about most.
- **Top predictive features:** {", ".join(fi_top.index)} — genre-based features contribute
  almost nothing to the model's predictions.
        """
    )

    st.subheader("Recommendations")
    st.markdown(
        """
1. **Don't over-index on genre** when greenlighting or evaluating a project — it shows no
   meaningful statistical relationship with financial success in this data. Budget scale,
   audience buzz (popularity), and expected reception (vote average) are more informative
   signals.
2. **Treat this model as a screening tool, not a verdict.** It's noticeably better at
   confirming "this looks like a likely success" than at catching genuine risks — so it should
   support human judgment, not replace it, especially for high-budget green-light decisions.
3. **Address the class imbalance before relying on this more heavily.** Techniques like
   SMOTE oversampling, class-weighted thresholds, or collecting more examples of unsuccessful
   films would likely improve the model's ability to flag actual risk.
4. **Enrich the feature set.** Real-world drivers of box-office outcomes — marketing spend,
   franchise/IP status, star power, release timing/competition, critic reviews — aren't present
   in this dataset. Adding them would likely improve predictive power substantially beyond the
   five columns used here.
5. **Use the "Upload & Batch Predict" tab for slate-level screening** — upload a shortlist of
   candidate projects at once to quickly compare their predicted success probabilities side by
   side, rather than evaluating one project at a time.
        """
    )

st.markdown("---")
st.caption("MovieIQ · Random Forest trained live on movies.csv on app startup (cached).")