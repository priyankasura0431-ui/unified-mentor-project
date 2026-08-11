from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_selection import VarianceThreshold
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
FEATURE_DIR = ROOT / 'output' / 'features'
OUTPUT_DIR = ROOT / 'output'
CLUSTER_DIR = OUTPUT_DIR / 'clustering'
CLUSTER_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_PATH = FEATURE_DIR / 'clustering_ready_features.csv'
PROFILES_PATH = FEATURE_DIR / 'learner_profiles.csv'
FEATURE_DICT_PATH = FEATURE_DIR / 'feature_dictionary.json'


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    feature_frame = pd.read_csv(FEATURE_PATH)
    learner_profiles = pd.read_csv(PROFILES_PATH)
    with open(FEATURE_DICT_PATH, 'r', encoding='utf-8') as fh:
        feature_dictionary = json.load(fh)
    return feature_frame, learner_profiles, feature_dictionary


def review_features(feature_frame: pd.DataFrame) -> dict:
    report = {}
    feature_frame = feature_frame.copy()

    # Remove identifier column from review
    review_frame = feature_frame.drop(columns=['UserID'], errors='ignore')

    missing_values = review_frame.isna().sum().to_dict()
    constant_features = [col for col in review_frame.columns if review_frame[col].nunique(dropna=False) <= 1]
    variance_threshold = VarianceThreshold(threshold=0.01)
    variance_threshold.fit(review_frame)
    near_zero_variance = [col for col in review_frame.columns if col not in review_frame.columns[variance_threshold.get_support()]]

    # Duplicate / redundant features (exact duplicate columns)
    duplicate_columns = []
    seen = {}
    for col in review_frame.columns:
        values = review_frame[col].astype(str).tolist()
        if tuple(values) in seen:
            duplicate_columns.append(col)
        else:
            seen[tuple(values)] = col

    # Highly correlated numerical features
    numeric_frame = review_frame.select_dtypes(include=['number'])
    corr_matrix = numeric_frame.corr().abs()
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            if corr_matrix.iloc[i, j] >= 0.95:
                high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], round(float(corr_matrix.iloc[i, j]), 3)))

    report['missing_values'] = missing_values
    report['constant_features'] = constant_features
    report['near_zero_variance_features'] = near_zero_variance
    report['duplicate_columns'] = duplicate_columns
    report['highly_correlated_pairs'] = high_corr_pairs
    return report


def prepare_clustering_features(feature_frame: pd.DataFrame, review_report: dict) -> tuple[pd.DataFrame, list[str]]:
    feature_frame = feature_frame.copy()
    feature_frame = feature_frame.drop(columns=['UserID'], errors='ignore')

    # Keep numeric columns only for clustering, excluding obviously redundant or constant features.
    numeric_cols = feature_frame.select_dtypes(include=['number']).columns.tolist()

    # Remove features that are constant or near-zero variance.
    remove = set(review_report['constant_features']) | set(review_report['near_zero_variance_features'])
    keep_cols = [col for col in numeric_cols if col not in remove]

    # Remove one of each highly correlated pair to reduce redundancy.
    remove_corr = set()
    numeric_frame = feature_frame[keep_cols]
    corr_matrix = numeric_frame.corr().abs()
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            col_a = corr_matrix.columns[i]
            col_b = corr_matrix.columns[j]
            if corr_matrix.iloc[i, j] >= 0.95:
                # Keep the first column and remove the second for simplicity.
                remove_corr.add(col_b)
    keep_cols = [col for col in keep_cols if col not in remove_corr]

    # Keep the selected feature set for clustering.
    clustering_features = feature_frame[keep_cols].copy()
    scaler = StandardScaler()
    scaled_features = pd.DataFrame(scaler.fit_transform(clustering_features), columns=clustering_features.columns, index=feature_frame.index)

    return scaled_features, keep_cols, scaler


def run_kmeans_search(scaled_features: pd.DataFrame, min_k: int = 2, max_k: int = 10) -> tuple[list[int], list[float], list[float]]:
    inertias = []
    sil_scores = []
    ks = list(range(min_k, max_k + 1))
    for k in ks:
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(scaled_features)
        inertias.append(model.inertia_)
        sil_scores.append(silhouette_score(scaled_features, labels))
    return ks, inertias, sil_scores


def generate_plots(ks: list[int], inertias: list[float], sil_scores: list[float]) -> None:
    sns.set_theme(style='whitegrid')

    plt.figure(figsize=(8, 5))
    plt.plot(ks, inertias, marker='o')
    plt.title('Elbow Plot')
    plt.xlabel('Number of clusters (K)')
    plt.ylabel('Inertia')
    plt.xticks(ks)
    plt.tight_layout()
    plt.savefig(CLUSTER_DIR / 'elbow_plot.png', dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(ks, sil_scores, marker='o', color='green')
    plt.title('Silhouette Score by K')
    plt.xlabel('Number of clusters (K)')
    plt.ylabel('Silhouette Score')
    plt.xticks(ks)
    plt.tight_layout()
    plt.savefig(CLUSTER_DIR / 'silhouette_plot.png', dpi=150)
    plt.close()


def select_k(ks: list[int], inertias: list[float], sil_scores: list[float]) -> int:
    # Use elbow change and silhouette together; prefer the first K after the elbow if silhouette is reasonable.
    # We will select the smallest K where the silhouette begins to plateau and the inertia drop slows.
    if len(ks) >= 3:
        inertia_drop = [inertias[i - 1] - inertias[i] for i in range(1, len(inertias))]
        # Find the largest drop reduction (elbow candidate)
        elbow_idx = np.argmax(np.diff(inertia_drop)) if len(inertia_drop) > 1 else 0
        elbow_k = ks[elbow_idx + 1]
        best_sil_k = max(range(len(ks)), key=lambda i: sil_scores[i])
        candidate_k = min(elbow_k, ks[best_sil_k])
        return int(candidate_k)
    return int(ks[len(ks) // 2])


def train_final_model(scaled_features: pd.DataFrame, selected_k: int) -> tuple[KMeans, np.ndarray]:
    model = KMeans(n_clusters=selected_k, random_state=42, n_init=20)
    labels = model.fit_predict(scaled_features)
    return model, labels


def build_cluster_summary(learner_profiles: pd.DataFrame, labels: np.ndarray, feature_frame: pd.DataFrame) -> pd.DataFrame:
    learner_profiles = learner_profiles.copy()
    learner_profiles['Cluster'] = labels
    cluster_summary = learner_profiles.groupby('Cluster').agg(
        learners=('UserID', 'count'),
        avg_age=('Age', 'mean'),
        gender_distribution=('Gender', lambda s: s.value_counts().idxmax()),
        avg_courses_enrolled=('total_courses_enrolled', 'mean'),
        avg_enrollment_frequency=('enrollment_frequency', 'mean'),
        avg_spending=('total_spending', 'mean'),
        avg_course_rating=('average_course_rating_enrolled', 'mean'),
        avg_learning_depth=('learning_depth_index', 'mean'),
        preferred_category=('preferred_course_category', lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan),
        preferred_level=('preferred_course_level', lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan),
        preferred_type=('preferred_course_type', lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan),
        avg_diversity=('diversity_score', 'mean'),
    ).reset_index()
    return cluster_summary


def run_hierarchical_clustering(scaled_features: pd.DataFrame) -> dict:
    linkage_matrix = linkage(scaled_features, method='ward')
    cluster_labels = fcluster(linkage_matrix, t=3, criterion='maxclust')
    return {'linkage_matrix': linkage_matrix, 'cluster_labels': cluster_labels}


def save_outputs(learner_profiles: pd.DataFrame, cluster_summary: pd.DataFrame, metrics: dict, review_report: dict, selected_features: list[str], scaler: StandardScaler, model: KMeans, labels: np.ndarray, hierarchical_result: dict) -> None:
    learner_profiles_with_clusters = learner_profiles.copy()
    learner_profiles_with_clusters['Cluster'] = labels
    learner_profiles_with_clusters.to_csv(CLUSTER_DIR / 'learner_profiles_with_clusters.csv', index=False)
    cluster_summary.to_csv(CLUSTER_DIR / 'cluster_summary.csv', index=False)
    with open(CLUSTER_DIR / 'clustering_metrics.json', 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, indent=2)
    with open(CLUSTER_DIR / 'feature_review_report.json', 'w', encoding='utf-8') as fh:
        json.dump(review_report, fh, indent=2)
    with open(CLUSTER_DIR / 'selected_features.json', 'w', encoding='utf-8') as fh:
        json.dump({'selected_features': selected_features}, fh, indent=2)
    import joblib
    joblib.dump(model, CLUSTER_DIR / 'kmeans_model.joblib')
    joblib.dump(scaler, CLUSTER_DIR / 'scaler.joblib')

    # Save hierarchical comparison summary
    hierarchical_summary = pd.DataFrame({'UserID': learner_profiles['UserID'], 'KMeans_Cluster': labels, 'Hierarchical_Cluster': hierarchical_result['cluster_labels']})
    hierarchical_summary.to_csv(CLUSTER_DIR / 'hierarchical_comparison.csv', index=False)


def main() -> None:
    feature_frame, learner_profiles, _ = load_inputs()
    review_report = review_features(feature_frame)
    scaled_features, selected_features, scaler = prepare_clustering_features(feature_frame, review_report)
    ks, inertias, sil_scores = run_kmeans_search(scaled_features, min_k=2, max_k=10)
    generate_plots(ks, inertias, sil_scores)
    selected_k = select_k(ks, inertias, sil_scores)
    model, labels = train_final_model(scaled_features, selected_k)
    cluster_summary = build_cluster_summary(learner_profiles, labels, feature_frame)
    hierarchical_result = run_hierarchical_clustering(scaled_features)

    metrics = {
        'k_values': ks,
        'inertia': inertias,
        'silhouette_scores': sil_scores,
        'selected_k': selected_k,
        'selected_features': selected_features,
        'scaling_method': 'StandardScaler',
    }
    save_outputs(learner_profiles, cluster_summary, metrics, review_report, selected_features, scaler, model, labels, hierarchical_result)

    print('Stage 3 completed successfully.')
    print('Selected K:', selected_k)
    print('Saved outputs in', CLUSTER_DIR)


if __name__ == '__main__':
    main()
