# ======================================================================
# Import Libraries
# ======================================================================
import sys
import os
import ast
import warnings
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)
sns.set_theme(style="whitegrid")
ASSETS_DIR = "assets"
RANDOM_STATE = 42

# ======================================================================
# STAGE 1 — DATA PREPARATION
# ======================================================================
def parse_genres(genre_str):
    """Turn "[{'id': 18, 'name': 'Drama'}]" into ['Drama']. Empty/bad -> []."""
    try:
        parsed = ast.literal_eval(genre_str)
        return [d["name"] for d in parsed if "name" in d]
    except (ValueError, SyntaxError, TypeError):
        return []

def load_and_clean(path="movies.csv"):
    df = pd.read_csv(path)

    before = len(df)
    df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()
    dropped = before - len(df)

    df["genre_list"] = df["genres"].apply(parse_genres)
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")
    df["success"] = (df["revenue"] > df["budget"]).astype(int)

    df.attrs["rows_dropped"] = dropped
    return df

def stage1(df):
    print("=" * 60)
    print("STAGE 1 — DATA PREPARATION")
    print("=" * 60)
    print(f"Rows: {df.shape[0]}, Columns (incl. engineered): {df.shape[1]}")
    print(f"Rows dropped for budget/revenue <= 0: {df.attrs['rows_dropped']}")
    print("\nSummary statistics (numeric fields):")
    print(df[["budget", "revenue", "popularity", "runtime", "vote_average"]].describe().round(2))
    success_rate = df["success"].mean()
    print(f"\nProportion successful (revenue > budget): {success_rate:.3f}")
    print(f"Successful: {df['success'].sum()}  |  Not successful: {(df['success'] == 0).sum()}")
    balance = "roughly balanced" if 0.4 <= success_rate <= 0.6 else "imbalanced"
    print(f"Balance verdict: {balance}")

# ======================================================================
# STAGE 2 — EXPLORATORY DATA ANALYSIS
# ======================================================================
def stage2(df):
    print("\n" + "=" * 60)
    print("STAGE 2 — EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # 1. Budget vs Revenue scatter
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x="budget", y="revenue", hue="success",
                     palette={0: "#d9534f", 1: "#5cb85c"}, alpha=0.6, s=25)
    max_val = max(df["budget"].max(), df["revenue"].max())
    plt.plot([0, max_val], [0, max_val], "k--", linewidth=1, label="Revenue = Budget")
    plt.title("Budget vs Revenue")
    plt.xlabel("Budget ($)")
    plt.ylabel("Revenue ($)")
    plt.legend(title="Success")
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/budget_vs_revenue.png", dpi=150)
    plt.close()
    print(f"Correlation(budget, revenue) = {df['budget'].corr(df['revenue']):.3f}")

    # 2. Genre trends
    genre_counts = df["primary_genre"].value_counts()
    genre_success = df.groupby("primary_genre")["success"].mean().sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(x=genre_counts.values, y=genre_counts.index, ax=axes[0], color="#5b8def")
    axes[0].set_title("Movie Count by Genre")
    axes[0].set_xlabel("Count")
    sns.barplot(x=genre_success.values, y=genre_success.index, ax=axes[1], color="#5cb85c")
    axes[1].set_title("Success Rate by Genre")
    axes[1].set_xlabel("Proportion Successful")
    axes[1].axvline(df["success"].mean(), color="black", linestyle="--", linewidth=1)
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/genre_trends.png", dpi=150)
    plt.close()
    print("Most common genre:", genre_counts.index[0], f"({genre_counts.iloc[0]} movies)")
    print("Highest success-rate genre:", genre_success.index[0], f"({genre_success.iloc[0]:.1%})")
    print("Lowest success-rate genre:", genre_success.index[-1], f"({genre_success.iloc[-1]:.1%})")

    # 3. popularity / runtime / vote_average vs success
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col in zip(axes, ["popularity", "runtime", "vote_average"]):
        sns.boxplot(data=df, x="success", y=col, ax=ax, hue="success",
                    palette={0: "#d9534f", 1: "#5cb85c"}, legend=False)
        ax.set_xticklabels(["Not Successful", "Successful"])
        ax.set_title(f"{col} vs success")
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/feature_vs_success.png", dpi=150)
    plt.close()
    means = df.groupby("success")[["popularity", "runtime", "vote_average"]].mean()
    print("\nMean feature value by success class:")
    print(means.round(2))

    # 4. Correlation heatmap
    plt.figure(figsize=(6, 5))
    num_cols = ["budget", "revenue", "popularity", "runtime", "vote_average", "success"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/correlation_heatmap.png", dpi=150)
    plt.close()
    print("\nCorrelation matrix:")
    print(corr.round(2))

# ======================================================================
# STAGE 3 — STATISTICAL TESTING
# ======================================================================
def stage3(df):
    print("\n" + "=" * 60)
    print("STAGE 3 — STATISTICAL TESTING")
    print("=" * 60)

    # T-test: popularity, successful vs not
    pop_success = df.loc[df["success"] == 1, "popularity"]
    pop_fail = df.loc[df["success"] == 0, "popularity"]
    t_stat, p_val_t = stats.ttest_ind(pop_success, pop_fail, equal_var=False)
    print("T-Test — popularity, successful vs not successful")
    print("  H0: mean popularity is the same for both groups")
    print(f"  t-statistic = {t_stat:.3f}, p-value = {p_val_t:.4f}")
    print(f"  Conclusion (α=0.05): {'reject H0' if p_val_t < 0.05 else 'fail to reject H0'}")

    # Chi-square: genre vs success
    contingency = pd.crosstab(df["primary_genre"], df["success"])
    chi2, p_val_chi, dof, _ = stats.chi2_contingency(contingency)
    print("\nChi-Square Test — primary_genre vs success")
    print("  H0: genre and success are independent")
    print(f"  chi2 = {chi2:.3f}, dof = {dof}, p-value = {p_val_chi:.4f}")
    print(f"  Conclusion (α=0.05): {'reject H0' if p_val_chi < 0.05 else 'fail to reject H0'}")

# ======================================================================
# STAGE 4 — PREDICTIVE MODELING (RANDOM FOREST)
# ======================================================================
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

def stage4(df):
    print("\n" + "=" * 60)
    print("STAGE 4 — PREDICTIVE MODELING (RANDOM FOREST)")
    print("=" * 60)

    X_all, encoder = build_feature_matrix(df, fit_encoder=True)
    y_all = df["success"].reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=RANDOM_STATE, stratify=y_all
    )
    print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)} (80/20 stratified split)")
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=RANDOM_STATE, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    print(f"Accuracy:  {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Not Successful", "Successful"]))
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred: Not Success", "Pred: Success"],
                yticklabels=["True: Not Success", "True: Success"])
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/confusion_matrix.png", dpi=150)
    plt.close()
    
    fi = pd.Series(model.feature_importances_, index=X_all.columns).sort_values(ascending=False)
    plt.figure(figsize=(7, 5))
    sns.barplot(x=fi.values, y=fi.index, color="#5b8def")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/feature_importance.png", dpi=150)
    plt.close()

    print("\nTop 5 features by importance:")
    print(fi.head(5).round(3))

# ======================================================================
# MAIN
# ======================================================================
if __name__ == "__main__":
    os.makedirs(ASSETS_DIR, exist_ok=True)

    movies_df = load_and_clean("movies.csv")
    stage1(movies_df)
    stage2(movies_df)
    stage3(movies_df)
    stage4(movies_df)
    print("\nAll charts saved to assets/. Done.")