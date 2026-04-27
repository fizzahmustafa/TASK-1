# Task 1: Exploring and Visualizing the Iris Dataset

## Objective
Learn how to load, inspect, and visualize a dataset to understand data trends and distributions using the classic Iris dataset.

---

## Dataset
**Iris Dataset** — One of the most well-known datasets in machine learning, containing measurements of 150 iris flowers across 3 species.

| Feature | Description |
|---|---|
| `sepal_length` | Length of the sepal (cm) |
| `sepal_width` | Width of the sepal (cm) |
| `petal_length` | Length of the petal (cm) |
| `petal_width` | Width of the petal (cm) |
| `species` | Target class: setosa, versicolor, virginica |

---

## Requirements

Install the required libraries before running:

```bash
pip install pandas matplotlib seaborn scikit-learn
```

---

## Project Structure

```
task1_iris/
│
├── iris_analysis.py        # Main script
├── README.md               # This file
└── plots/
    ├── scatter_plot.png
    ├── histogram.png
    └── boxplot.png
```

---

## Step-by-Step Instructions

### Step 1 — Load the Dataset

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load via seaborn (no download needed)
iris = sns.load_dataset('iris')

# Alternatively, load from sklearn
# from sklearn.datasets import load_iris
# import pandas as pd
# data = load_iris(as_frame=True)
# iris = data.frame
```

### Step 2 — Inspect the Dataset

```python
# Shape and column names
print("Shape:", iris.shape)
print("Columns:", iris.columns.tolist())

# First few rows
print(iris.head())

# Data types and null values
iris.info()

# Summary statistics
print(iris.describe())
```

**Expected Output:**
- Shape: `(150, 5)`
- Columns: `['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']`
- No missing values
- 3 unique species: setosa, versicolor, virginica

### Step 3 — Scatter Plot (Feature Relationships)

```python
# Pairplot to visualize relationships between all features
sns.pairplot(iris, hue='species', palette='Set2', diag_kind='hist')
plt.suptitle('Iris Dataset - Feature Relationships', y=1.02)
plt.tight_layout()
plt.savefig('plots/scatter_plot.png', dpi=150)
plt.show()

# Single scatter plot example
plt.figure(figsize=(8, 5))
sns.scatterplot(data=iris, x='sepal_length', y='petal_length', hue='species', palette='Set2', s=80)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.savefig('plots/scatter_single.png', dpi=150)
plt.show()
```

### Step 4 — Histograms (Value Distributions)

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

for ax, feature in zip(axes.flatten(), features):
    for species in iris['species'].unique():
        subset = iris[iris['species'] == species]
        ax.hist(subset[feature], bins=15, alpha=0.6, label=species)
    ax.set_title(f'Distribution of {feature.replace("_", " ").title()}')
    ax.set_xlabel('Value (cm)')
    ax.set_ylabel('Frequency')
    ax.legend()

plt.suptitle('Feature Value Distributions by Species', fontsize=14)
plt.tight_layout()
plt.savefig('plots/histogram.png', dpi=150)
plt.show()
```

### Step 5 — Box Plots (Outlier Detection)

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

for ax, feature in zip(axes.flatten(), features):
    sns.boxplot(data=iris, x='species', y=feature, palette='Set2', ax=ax)
    ax.set_title(f'{feature.replace("_", " ").title()} by Species')
    ax.set_xlabel('Species')
    ax.set_ylabel('Value (cm)')

plt.suptitle('Box Plots — Outlier Detection by Feature', fontsize=14)
plt.tight_layout()
plt.savefig('plots/boxplot.png', dpi=150)
plt.show()
```

---

## Key Observations

- **Petal features** (length and width) are the most discriminative — setosa is clearly separated from the other two species.
- **Sepal width** shows the most overlap between versicolor and virginica, making it the least useful feature alone.
- **Box plots** reveal a few outliers in `sepal_width` for the setosa class.
- **Pairplot** confirms petal features produce clear linear boundaries between species.

---

## Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading and inspection |
| `seaborn` | Statistical visualizations |
| `matplotlib` | Plotting and customization |
| `sklearn` | Optional: alternate data source |

---

## How to Run

```bash
python iris_analysis.py
```

All plots will be saved to the `plots/` folder and displayed interactively.
