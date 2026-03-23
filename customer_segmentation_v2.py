"""
Customer Segmentation (v2) - Using different approach
Assignment Date: 18-03-2026
Description: Perform K-Means clustering on a mall dataset
and describe customer groups.
(Different from Assignment 13: uses 3D features, silhouette analysis,
and different visualization approach)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def load_or_create_dataset():
    """Create a richer mall customer dataset with more features."""
    np.random.seed(123)  # Different seed for different data
    n = 250

    customer_id = range(1, n + 1)
    gender = np.random.choice(["Male", "Female"], size=n)
    age = np.random.randint(18, 65, size=n)

    # More nuanced patterns
    annual_income = np.concatenate([
        np.random.randint(15, 35, size=50),    # Low
        np.random.randint(35, 55, size=60),    # Lower-middle
        np.random.randint(55, 75, size=50),    # Upper-middle
        np.random.randint(75, 140, size=50),   # High
        np.random.randint(25, 100, size=40),   # Mixed
    ])

    spending_score = np.concatenate([
        np.random.randint(5, 30, size=50),
        np.random.randint(30, 55, size=60),
        np.random.randint(55, 80, size=50),
        np.random.randint(70, 100, size=50),
        np.random.randint(15, 90, size=40),
    ])

    # Additional feature: Visit frequency per month
    visit_frequency = np.concatenate([
        np.random.randint(1, 5, size=50),
        np.random.randint(3, 8, size=60),
        np.random.randint(5, 12, size=50),
        np.random.randint(8, 20, size=50),
        np.random.randint(2, 15, size=40),
    ])

    df = pd.DataFrame({
        "CustomerID": customer_id,
        "Gender": gender,
        "Age": age,
        "Annual_Income_K": annual_income,
        "Spending_Score": spending_score,
        "Visit_Frequency": visit_frequency
    })
    return df


def silhouette_analysis(X_scaled):
    """Find optimal K using silhouette analysis."""
    print("\n   📊 Silhouette Analysis:")
    print(f"   {'K':>4} {'Silhouette Score':>18} {'Visual':>25}")
    print(f"   {'─' * 50}")

    scores = []
    K_range = range(2, 9)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        scores.append(score)
        bar = "█" * int(score * 40)
        print(f"   {k:>4} {score:>18.4f} {bar}")

    best_k = list(K_range)[np.argmax(scores)]
    print(f"\n   🏆 Best K = {best_k} (Silhouette Score: {max(scores):.4f})")

    # Plot silhouette scores
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(K_range, scores, color=['#27ae60' if s == max(scores) else '#3498db' for s in scores],
           edgecolor='white', linewidth=1.5)
    ax.set_title('Silhouette Score by K', fontsize=16, fontweight='bold')
    ax.set_xlabel('Number of Clusters (K)', fontsize=13)
    ax.set_ylabel('Silhouette Score', fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('silhouette_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Silhouette plot saved as 'silhouette_analysis.png'")

    return best_k


def cluster_and_visualize(df, X_scaled, k):
    """Perform clustering and create 2D visualization."""
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    # 2D scatter plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

    pairs = [
        ("Annual_Income_K", "Spending_Score", "Income vs Spending"),
        ("Annual_Income_K", "Visit_Frequency", "Income vs Visits"),
        ("Spending_Score", "Visit_Frequency", "Spending vs Visits"),
    ]

    for ax, (x_col, y_col, title) in zip(axes, pairs):
        for c in range(k):
            mask = df["Cluster"] == c
            ax.scatter(df[mask][x_col], df[mask][y_col],
                      c=colors[c], label=f"Cluster {c}",
                      s=50, alpha=0.7, edgecolors='white', linewidth=0.5)
        ax.set_xlabel(x_col.replace("_", " "), fontsize=11)
        ax.set_ylabel(y_col.replace("_", " "), fontsize=11)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    plt.suptitle('Customer Segmentation - Multiple Views', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('cluster_views.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ Cluster views saved as 'cluster_views.png'")

    return df, kmeans


def describe_segments(df, k):
    """Describe each customer segment with business recommendations."""
    print(f"\n{'=' * 70}")
    print("   📋 CUSTOMER SEGMENT PROFILES & RECOMMENDATIONS")
    print(f"{'=' * 70}")

    segment_labels = {
        0: "🏷️ Bargain Hunters",
        1: "👔 Regular Customers",
        2: "💎 VIP Shoppers",
        3: "🔍 Window Shoppers",
        4: "🌟 Potential High-Value",
    }

    for c in range(k):
        data = df[df["Cluster"] == c]
        label = segment_labels.get(c, f"Cluster {c}")

        avg_income = data["Annual_Income_K"].mean()
        avg_spending = data["Spending_Score"].mean()
        avg_visits = data["Visit_Frequency"].mean()

        # Generate recommendations based on characteristics
        if avg_spending > 60 and avg_income > 60:
            strategy = "Premium loyalty program, exclusive previews, VIP events"
        elif avg_spending < 35 and avg_income > 50:
            strategy = "Targeted promotions, personalized discounts to boost spending"
        elif avg_spending > 50 and avg_income < 50:
            strategy = "Value bundles, installment options, reward points"
        elif avg_visits > 8:
            strategy = "Frequent visitor rewards, early access deals"
        else:
            strategy = "Engagement campaigns, welcome offers, email marketing"

        print(f"""
   ┌─── {label} ─────────────────────────────────
   │ 👥 Customers    : {len(data)} ({len(data)/len(df)*100:.1f}%)
   │ 💵 Avg Income   : ${avg_income:.0f}K
   │ 🛒 Avg Spending : {avg_spending:.0f}/100
   │ 🔄 Avg Visits   : {avg_visits:.1f}/month
   │ 🎂 Avg Age      : {data['Age'].mean():.0f} years
   │ 📊 Income Range : ${data['Annual_Income_K'].min()}K - ${data['Annual_Income_K'].max()}K
   │
   │ 💡 RECOMMENDED STRATEGY:
   │    {strategy}
   └───────────────────────────────────────────────""")


def main():
    print("=" * 70)
    print("       👥  CUSTOMER SEGMENTATION v2 (Enhanced)  👥")
    print("=" * 70)

    # Load data
    print("\n📊 Loading mall customer data...")
    df = load_or_create_dataset()
    df.to_csv("mall_customers_v2.csv", index=False)
    print(f"   Dataset: {len(df)} customers, {len(df.columns)} features")
    print(f"\n   Feature Summary:")
    print(df.describe().round(1).to_string())

    # Prepare 3D features
    features = ["Annual_Income_K", "Spending_Score", "Visit_Frequency"]
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Silhouette analysis
    print(f"\n{'─' * 70}")
    print("🔍 Finding optimal K using Silhouette Analysis...")
    k = silhouette_analysis(X_scaled)

    # Cluster
    print(f"\n{'─' * 70}")
    print(f"🤖 Performing K-Means clustering (K={k})...")
    df, kmeans = cluster_and_visualize(df, X_scaled, k)

    # Describe
    describe_segments(df, k)

    df.to_csv("segmented_customers_v2.csv", index=False)
    print(f"\n   💾 Results saved as 'segmented_customers_v2.csv'")

    print(f"\n{'=' * 70}")
    print("   ✅ Customer Segmentation v2 complete!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
