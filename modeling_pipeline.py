"""Run python3 modeling_pipeline.py after the full LLE run.

Compare five image versions using three feature extractors and two SVMs.
Each model learns from train + val and predicts the matching test version.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from modeling.feature_extraction import extract_view, load_extractors, read_boxes
from modeling.svm import C, CLASSIFIERS, original_gamma, train_and_predict
from preprocessing import CLASSES, LIGHTS

PROJECT = Path(__file__).resolve().parent
METHODS = ["Original", "HE", "CLAHE", "Gamma", "MSR"]
COLORS = ["#72869a", "#3a75af", "#008477", "#c66330", "#7955a1"]
METRICS = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]


def run_experiment(project, method, parts, networks, gammas):
    # Each call reads one image version. Both SVMs share the same feature matrices.
    train = extract_view(project, parts["train"], method, networks)
    val = extract_view(project, parts["val"], method, networks)
    test = extract_view(project, parts["test"], method, networks)

    # With fixed settings, validation can join training. Keep the same row order for labels.
    y_train = np.concatenate([parts["train"].label, parts["val"].label])
    predictions = {}
    for feature in networks:
        x_train = np.concatenate([train[feature], val[feature]], dtype = np.float64)
        if method == "Original":
            gammas[feature] = original_gamma(x_train)

        # Train six independent classifiers per image version and keep only their predictions.
        for classifier in CLASSIFIERS:
            print(f"Training {method} / {feature} / {classifier}", flush = True)
            predicted = train_and_predict(classifier, x_train, y_train, test[feature], gammas[feature])
            predictions[method, feature, classifier] = predicted
    return predictions


def evaluate(test, predictions, gammas):
    truth = test.label.to_numpy()
    overall, classes, lighting = [], [], []
    for (method, feature, classifier), predicted in predictions.items():
        # Keep all three identifiers so that no two experiments share a result row.
        key = [method, feature, classifier]
        gamma = gammas[feature] if classifier == "RBF SVM" else None

        # Precision measures how often a predicted class is correct. Recall measures how many we find.
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, predicted, labels = CLASSES, average = None, zero_division = 0)

        # Macro averages give each of the 12 classes the same weight.
        scores = [accuracy_score(truth, predicted), precision.mean(), recall.mean(), f1.mean()]
        overall.append(key + [C, gamma] + scores)
        for i, label in enumerate(CLASSES):
            classes.append(key + [label, precision[i], recall[i], f1[i], support[i]])

        # Some lighting conditions lack examples of certain classes.
        # Score the same set of true classes for all 30 experiments in each condition.
        for light in LIGHTS:
            mask = test.light.to_numpy() == light
            actual, answers = truth[mask], predicted[mask]
            score = f1_score(actual, answers, labels = np.unique(actual), average = "macro", zero_division = 0)
            lighting.append(key + [light, accuracy_score(actual, answers), score, len(actual)])

    keys = ["Method", "Feature Extractor", "Classifier"]
    overall = pd.DataFrame(overall, columns = keys + ["C", "Gamma"] + METRICS)
    classes = pd.DataFrame(classes, columns = keys + ["Class", "Precision", "Recall", "F1", "Support"])
    lighting = pd.DataFrame(lighting, columns = keys + ["Lighting", "Accuracy", "Macro F1", "Object Count"])

    # Compare each enhancement with Original for the same feature extractor and classifier.
    pair = ["Feature Extractor", "Classifier"]
    baseline = overall[overall.Method == "Original"].set_index(pair)["Macro F1"]
    overall["Δ Macro F1"] = overall["Macro F1"] - overall.join(baseline.rename("Base"), on = pair)["Base"]
    return overall, classes, lighting


def write_sheet(writer, table, name):
    # Keep full precision in Excel and show small RBF gamma values in scientific notation.
    table.to_excel(writer, sheet_name = name, index = False, freeze_panes = (1, 3))
    sheet = writer.sheets[name]
    sheet.auto_filter.ref = sheet.dimensions
    for i, column in enumerate(table.columns, start = 1):
        header = sheet.cell(1, i)
        header.fill = PatternFill("solid", fgColor = "163B57")
        header.font = Font(bold = True, color = "FFFFFF")
        sheet.column_dimensions[get_column_letter(i)].width = max(16, len(column) + 6)
        if column != "C" and pd.api.types.is_float_dtype(table[column]):
            for cell in sheet[get_column_letter(i)][1:]:
                cell.number_format = "0.000000E+00" if column == "Gamma" else "0.0000"


def save_figure(fig, path):
    fig.savefig(path, dpi = 200, bbox_inches = "tight", facecolor = "white")
    plt.close(fig)


def plot_overall(overall, output):
    # Each panel holds the feature extractor and classifier fixed across all five methods.
    pairs = overall.groupby(["Feature Extractor", "Classifier"], sort = False)
    fig, axes = plt.subplots(3, 2, figsize = (23, 13), layout = "constrained")
    positions = np.arange(len(METRICS))
    for ax, ((feature, classifier), rows) in zip(axes.flat, pairs):
        values = rows.set_index("Method")
        for i, method in enumerate(METHODS):
            bars = ax.bar(positions + (i - 2) * 0.17, values.loc[method, METRICS], width = 0.16,
                          color = COLORS[i], label = method)
            ax.bar_label(bars, fmt = "%.3f", padding = 3, fontsize = 8)
        ax.set_xticks(positions, METRICS)
        ax.set(ylim = (0, 1.08), ylabel = "Test score")
        ax.set_title(f"{feature} + {classifier}", loc = "left", weight = "bold", pad = 10)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols = 5, loc = "outside upper center", frameon = False, fontsize = 13)
    save_figure(fig, output / "overall_comparison.png")


def plot_heatmap(table, group, score, order, output):
    # Use the same panel order and colour scale for the class and lighting comparisons.
    pairs = table.groupby(["Feature Extractor", "Classifier"], sort = False)
    fig, axes = plt.subplots(3, 2, figsize = (15, 1.1 * len(order) + 4), layout = "constrained")
    for ax, ((feature, classifier), rows) in zip(axes.flat, pairs):
        values = rows.pivot(index = group, columns = "Method", values = score).loc[order, METHODS]
        image = ax.imshow(values, cmap = "YlGnBu", vmin = 0, vmax = 1, aspect = "auto")
        for i, j in np.ndindex(values.shape):
            value = values.iloc[i, j]
            color = "white" if value > 0.60 else "#102d43"
            ax.text(j, i, f"{value:.3f}", ha = "center", va = "center", color = color)
        ax.set_xticks(range(len(METHODS)), METHODS)
        ax.set_yticks(range(len(order)), order)
        ax.set_title(f"{feature} + {classifier}", weight = "bold", pad = 10)
    fig.suptitle(f"Test {score} by {group.lower()}", weight = "bold", fontsize = 16)
    fig.colorbar(image, ax = axes, shrink = 0.7, label = score)
    save_figure(fig, output / f"{group.lower()}_heatmap.png")


def plot_confusion_matrices(truth, predictions, output):
    # Each row of panels compares one pair across the five image versions.
    pairs = [(feature, classifier) for method, feature, classifier in predictions if method == "Original"]
    fig, axes = plt.subplots(len(pairs), len(METHODS), figsize = (26, 31), layout = "constrained")
    for i, (feature, classifier) in enumerate(pairs):
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            predicted = predictions[method, feature, classifier]

            # Each true class sums to 100% before rounding. The diagonal shows recall.
            matrix = confusion_matrix(truth, predicted, labels = CLASSES, normalize = "true") * 100
            image = ax.imshow(matrix, cmap = "Blues", vmin = 0, vmax = 100)
            for row, col in np.ndindex(matrix.shape):
                value = matrix[row, col]
                if value > 0:
                    text = "<1" if value < 1 else f"{value:.0f}"
                    color = "white" if value > 55 else "#163b57"
                    ax.text(col, row, text, ha = "center", va = "center", color = color, fontsize = 8)
            ax.set_xticks(range(len(CLASSES)), CLASSES, rotation = 45, ha = "right", fontsize = 8)
            ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize = 8)
            ax.set_title(f"{method} · {feature} + {classifier}", weight = "bold", pad = 9)
    fig.supxlabel("Predicted class", fontsize = 15)
    fig.supylabel("True class", fontsize = 15)
    fig.colorbar(image, ax = axes, shrink = 0.65, label = "Percentage of each true class")
    save_figure(fig, output / "confusion_matrices.png")


def main():
    # 1. Read the saved boxes once. All methods use the same objects and official splits.
    splits = ["train", "val", "test"]
    boxes = read_boxes(PROJECT, splits)
    parts = {s: boxes[boxes.split == s].reset_index(drop = True) for s in splits}
    test = parts["test"]
    if set(test.light) != set(LIGHTS):
        raise ValueError("Check the lighting conditions in the full ExDark test set.")

    # 2. Load the frozen networks once. Run Original first to fix the three RBF gamma values.
    networks = load_extractors()
    gammas, predictions = {}, {}
    for method in METHODS:
        predictions.update(run_experiment(PROJECT, method, parts, networks, gammas))

    # 3. Use the test labels only to evaluate the 30 sets of predictions.
    overall, classes, lighting = evaluate(test, predictions, gammas)
    output = PROJECT / "results" / "modeling_results"
    output.mkdir(parents = True, exist_ok = True)
    with pd.ExcelWriter(output / "final_results.xlsx", engine = "openpyxl") as writer:
        write_sheet(writer, overall, "Overall Results")
        write_sheet(writer, classes, "Class-Based Results")
        write_sheet(writer, lighting, "Lighting-Based Results")

    # 4. Show the overall scores, class and lighting results, and common classification errors.
    plot_overall(overall, output)
    plot_heatmap(classes, "Class", "F1", CLASSES, output)
    plot_heatmap(lighting, "Lighting", "Macro F1", LIGHTS, output)
    plot_confusion_matrices(test.label, predictions, output)
    print(overall.round(4).to_string(index = False, na_rep = "-"))
    print(f"Saved the modeling results in {output}")


if __name__ == "__main__":
    main()
