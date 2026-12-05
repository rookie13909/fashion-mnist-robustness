"""Slide-ready figures for the Fashion-MNIST study's recorded metrics."""

from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

from fashion_mnist_common import CLASS_NAMES


CONDITION_LABELS = ("Clean", "Gaussian noise", "Rotation", "Rotation + noise")
CONDITION_TICKS = ("Clean", "Gaussian\nnoise", "Rotation", "Rotation\n+ noise")
PERTURBATION_TICKS = CONDITION_TICKS[1:]
PRIMARY_MODELS = ("baseline", "noise_augmented", "rotation_augmented", "combined_augmented")
MODEL_LABELS = ("Baseline", "Noise augmentation", "Rotation augmentation", "Combined augmentation")
MODEL_COLORS = ("#596579", "#2370a5", "#80569a", "#087d74")
BASELINE, BLUE, PURPLE, COMBINED = MODEL_COLORS
ORANGE = "#bc691f"
INK = "#182a3b"
MUTED = "#4c6072"
GRID = "#dce6ee"
TICK_SIZE = 15
AXIS_SIZE = 16
VALUE_SIZE = 16
DENSE_SIZE = 14
LEGEND_SIZE = 14
PANEL_TITLE_SIZE = 17
SCORE_CMAP = LinearSegmentedColormap.from_list("study_score", ("#eef5fb", "#123a66"))
DELTA_CMAP = LinearSegmentedColormap.from_list(
    "study_delta", ("#a74d18", "#f8fafc", "#116d81")
)
STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
    "font.size": TICK_SIZE,
    "axes.labelsize": AXIS_SIZE,
    "axes.titlesize": PANEL_TITLE_SIZE,
    "text.color": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
}


def _figure(title, rows=1, cols=1, **kwargs):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            rows, cols, figsize=(13.33, 7.5), layout="constrained", squeeze=False, **kwargs,
        )
        fig.suptitle(title, fontsize=28, fontweight="bold", x=0.02, ha="left")
    return fig, axes


def _save(fig, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.png"
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    return path


def _grid(ax, which):
    ax.grid(axis=which, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelsize=TICK_SIZE, pad=5)


def _scale(fig, axes, artist, label):
    colorbar = fig.colorbar(artist, ax=axes, shrink=0.78, pad=0.025)
    colorbar.set_label(label, color=INK, fontsize=DENSE_SIZE, labelpad=9)
    colorbar.ax.tick_params(labelsize=DENSE_SIZE, colors=MUTED)
    colorbar.outline.set_visible(False)


def _heatmap(ax, values, rows, columns, norm, cmap, formatter, *, dense=False, annotate_small=True):
    values = np.asarray(values)
    artist = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    tick_size = DENSE_SIZE if dense else TICK_SIZE
    value_size = DENSE_SIZE if dense else VALUE_SIZE
    ax.set_xticks(np.arange(len(columns)), columns, fontsize=tick_size)
    ax.set_yticks(np.arange(len(rows)), rows, fontsize=tick_size)
    ax.tick_params(length=0, pad=7)
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        if not annotate_small and value < 1:
            continue
        r, g, b, _ = cmap(norm(value))
        luminance = (0.2126 * r) + (0.7152 * g) + (0.0722 * b)
        ax.text(
            column, row, formatter(value), ha="center", va="center",
            color=INK if luminance > 0.67 else "white", fontsize=value_size,
        )
    return artist


def _delta_scale(*matrices):
    limit = max(1.0, *(float(np.abs(matrix).max()) for matrix in matrices))
    return Normalize(-limit, limit)


def _legend(ax, *args, **kwargs):
    return ax.legend(*args, frameon=False, labelcolor=INK, fontsize=LEGEND_SIZE, **kwargs)


def plot_split(split_counts, folder):
    fig, ((ax,),) = _figure("Fashion-MNIST training and validation split")
    y = np.arange(len(split_counts))
    train, val = split_counts["train"], split_counts["validation"]
    ax.barh(y, train, height=0.65, color=BLUE, label=f"Training  {train.sum():,}")
    ax.barh(y, val, left=train, height=0.65, color=COMBINED, label=f"Validation  {val.sum():,}")
    ax.set_yticks(y, split_counts.index)
    ax.set_xlim(0, (train + val).max() * 1.10)
    ax.invert_yaxis()
    ax.set_xlabel("Images per class")
    _grid(ax, "x")
    for i, (n_train, n_val) in enumerate(zip(train, val)):
        ax.text(n_train / 2, i, f"{n_train:,}", ha="center", va="center", color="white", fontsize=VALUE_SIZE)
        ax.text(n_train + n_val / 2, i, f"{n_val:,}", ha="center", va="center", color="white", fontsize=VALUE_SIZE)
    _legend(ax, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    return _save(fig, folder, "02_data_split")


def plot_validation_examples(views, image_ids, labels, folder):
    classes = ("T-shirt/top", "Shirt", "Pullover")
    fig, axes = _figure("Four paired views of the same validation images", len(classes), len(views))
    for row, name in enumerate(classes):
        position = int(np.flatnonzero(labels == CLASS_NAMES.index(name))[0])
        for column, batch in enumerate(views.values()):
            ax = axes[row, column]
            ax.imshow(batch[position].squeeze(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(CONDITION_LABELS[column], fontsize=18, pad=10)
            if column == 0:
                ax.set_ylabel(f"{name}\nID {image_ids[position]}", fontsize=TICK_SIZE, labelpad=11)
    return _save(fig, folder, "03_validation_views")


def _grouped_scores(ax, labels, first, second, names, colors, *, fmt, maximum, xlabel):
    y = np.arange(len(labels))
    for values, offset, label, color in zip((first, second), (-0.18, 0.18), names, colors):
        bars = ax.barh(y + offset, values, height=0.31, label=label, color=color)
        ax.bar_label(bars, labels=[fmt(value) for value in values], padding=5, fontsize=VALUE_SIZE, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, maximum)
    ax.set_xlabel(xlabel)
    _grid(ax, "x")


def plot_baseline(metrics, recall_drop_pp, folder):
    fig, ((ax,),) = _figure("Clean-trained baseline on four validation conditions")
    _grouped_scores(
        ax, CONDITION_LABELS, metrics["accuracy"] * 100, metrics["macro_f1"] * 100,
        ("Accuracy", "Macro-F1"), (BASELINE, BLUE),
        fmt=lambda value: f"{value:.2f}", maximum=107, xlabel="Score on a 0–100 scale",
    )
    _legend(ax, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    scores = _save(fig, folder, "04_baseline_metrics")

    fig, ((ax,),) = _figure("Baseline recall drop under each perturbation")
    norm = _delta_scale(recall_drop_pp.to_numpy())
    marks = _heatmap(
        ax, recall_drop_pp, recall_drop_pp.index, PERTURBATION_TICKS,
        norm, DELTA_CMAP.reversed(), lambda value: f"{value:+.1f}",
    )
    ax.set_xlabel("Validation condition")
    ax.set_ylabel("True class")
    _scale(fig, [ax], marks, "Clean recall minus perturbed recall (pp)")
    sensitivity = _save(fig, folder, "04_baseline_recall_drop")
    return scores, sensitivity


def plot_training_history(training_runs, folder):
    fig, ((loss_ax, accuracy_ax),) = _figure("Training curves for the four primary models", cols=2)
    for key, name, color in zip(PRIMARY_MODELS, MODEL_LABELS, MODEL_COLORS):
        history = training_runs[key][2]
        epochs = [item["epoch"] for item in history]
        loss_ax.plot(epochs, [item["train_loss"] for item in history], "o-", color=color, label=name, linewidth=2.2)
        accuracy_ax.plot(epochs, [100 * item["clean_val_accuracy"] for item in history], "o-", color=color, linewidth=2.2)
    loss_ax.set_title("Training loss", loc="left", fontsize=PANEL_TITLE_SIZE, pad=10)
    accuracy_ax.set_title("Clean validation accuracy", loc="left", fontsize=PANEL_TITLE_SIZE, pad=10)
    for ax in (loss_ax, accuracy_ax):
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        _grid(ax, "y")
    loss_ax.set_ylabel("Mean cross-entropy")
    accuracy_ax.set_ylabel("Accuracy (%)")
    _legend(loss_ax, loc="upper right")
    return _save(fig, folder, "05_primary_training_curves")


def plot_validation_comparison(accuracy_matrix, macro_f1_matrix, folder):
    fig, ((acc_ax, f1_ax),) = _figure(
        "Validation comparison across four training strategies",
        cols=2, gridspec_kw={"width_ratios": [1.15, 1]},
    )
    norm = Normalize(0.70, 0.95)
    for ax, title, matrix, labels, fmt in (
        (acc_ax, "Accuracy", accuracy_matrix, MODEL_LABELS, lambda v: f"{v:.2%}"),
        (f1_ax, "Macro-F1", macro_f1_matrix, ("",) * len(MODEL_LABELS), lambda v: f"{v:.4f}"),
    ):
        mark = _heatmap(ax, matrix, labels, CONDITION_TICKS, norm, SCORE_CMAP, fmt)
        ax.set_title(title, loc="left", fontsize=PANEL_TITLE_SIZE, pad=10)
        ax.set_xlabel("Validation condition")
    _scale(fig, (acc_ax, f1_ax), mark, "Score on a 0–1 scale")
    return _save(fig, folder, "06_validation_comparison")


def plot_milder_effect(all_metrics, folder):
    accuracy = all_metrics["accuracy"].unstack("condition").reindex(columns=(
        "clean", "gaussian_noise", "rotation", "rotation_plus_noise",
    ))
    keys = [key for key in PRIMARY_MODELS[1:] if f"{key}_mild" in accuracy.index]
    if not keys:
        return None
    labels = dict(zip(PRIMARY_MODELS, MODEL_LABELS))
    delta = np.stack([
        100 * (accuracy.loc[f"{key}_mild"] - accuracy.loc[key]).to_numpy() for key in keys
    ])
    fig, ((ax,),) = _figure("Accuracy change after reducing training augmentation")
    mark = _heatmap(
        ax, delta, [labels[key] for key in keys], CONDITION_TICKS,
        _delta_scale(delta), DELTA_CMAP, lambda value: f"{value:+.2f}",
    )
    ax.set_xlabel("Same validation condition")
    _scale(fig, [ax], mark, "Milder training minus first round (pp)")
    return _save(fig, folder, "06_milder_accuracy_change")


def plot_validation_recall_gain(recall_gain, folder):
    options = [("combined_augmented", "First-round combined")]
    if "combined_augmented_mild" in recall_gain.index.get_level_values("model"):
        options.append(("combined_augmented_mild", "Milder combined"))
    matrices = [recall_gain.loc[model].to_numpy() for model, _ in options]
    fig, axes = _figure("Combined augmentation changes recall by class", cols=len(options))
    norm = _delta_scale(*matrices)
    for i, (ax, (_, title), matrix) in enumerate(zip(axes[0], options, matrices)):
        rows = CLASS_NAMES if i == 0 else ("",) * len(CLASS_NAMES)
        mark = _heatmap(ax, matrix, rows, CONDITION_TICKS, norm, DELTA_CMAP, lambda v: f"{v:+.1f}")
        ax.set_title(title, loc="left", fontsize=PANEL_TITLE_SIZE, pad=8)
        ax.set_xlabel("Validation condition")
    _scale(fig, axes[0], mark, "Recall change vs baseline (pp)")
    return _save(fig, folder, "06_combined_recall_gain")


def plot_selection(selection_table, selection, folder):
    fig, ((ax,),) = _figure("Validation model selection")
    baseline_name = selection["baseline_model"]
    selected_name = selection["selected_model"]
    threshold = selection_table.at[baseline_name, "clean_accuracy_pct"] - selection["maximum_clean_accuracy_drop_pp"]
    point_labels = ("Baseline", "Noise", "Rotation", "Combined")
    selected_col = selection_table["mean_perturbed_macro_f1"]
    for model, label, color in zip(PRIMARY_MODELS, point_labels, MODEL_COLORS):
        x = selection_table.at[model, "clean_accuracy_pct"]
        y = selected_col[model]
        is_selected = model == selected_name
        ax.scatter(x, y, s=240 if is_selected else 110, marker="*" if is_selected else "o",
                   color=color, zorder=3)
        ax.annotate(
            f"{label}  {x:.2f}% · {y:.4f}",
            (x, y), xytext=(9, 9), textcoords="offset points", fontsize=TICK_SIZE, color=INK,
        )
    ax.axvline(threshold, color=BASELINE, linewidth=1.5, linestyle="--",
               label=f"Clean-accuracy floor  {threshold:.2f}%")
    ax.set_xlim(
        min(threshold, selection_table.clean_accuracy_pct.min()) - 0.17,
        selection_table.clean_accuracy_pct.max() + 0.50,
    )
    ax.set_ylim(selected_col.min() - 0.008, selected_col.max() + 0.012)
    ax.set_xlabel("Clean validation accuracy (%)")
    ax.set_ylabel("Mean Macro-F1 over the three perturbed conditions")
    _grid(ax, "both")
    _legend(ax, loc="upper right")
    return _save(fig, folder, "07_model_selection")


def plot_joint_confusion(normalized_tables, models, display_names, folder):
    fig, ((left, right),) = _figure("Validation confusion matrices under rotation plus noise", cols=2)
    axes = (left, right)
    for i, (ax, name) in enumerate(zip(axes, models)):
        marks = _heatmap(
            ax, normalized_tables[name, "rotation_plus_noise"],
            CLASS_NAMES if i == 0 else ("",) * len(CLASS_NAMES), CLASS_NAMES,
            Normalize(0, 100), SCORE_CMAP, lambda v: f"{v:.0f}", dense=True, annotate_small=False,
        )
        ax.set_title(display_names[name], loc="left", fontsize=PANEL_TITLE_SIZE, pad=10)
        ax.set_xlabel("Predicted class")
        if i == 0:
            ax.set_ylabel("True class")
        for column, label in enumerate(ax.get_xticklabels()):
            if column % 2:
                label.set_y(-0.055)
        ax.set_aspect("equal")
    _scale(fig, axes, marks, "Share of true class (%)")
    return _save(fig, folder, "08_joint_confusion")


def plot_paired_errors(examples, clean_rows, val_ids, clean_images, perturbed_images, folder):
    fig, axes = _figure(
        "Paired validation examples under rotation plus noise", 4, len(examples),
        gridspec_kw={"height_ratios": [1, 0.29, 1, 0.29]},
    )
    positions = {image_id: i for i, image_id in enumerate(val_ids)}
    for column, (image_id, item) in enumerate(examples.iterrows()):
        position = positions[image_id]
        clean = clean_rows.loc[image_id]
        for row, images, predictions in ((0, clean_images, clean), (2, perturbed_images, item)):
            ax, caption = axes[row:row + 2, column]
            ax.imshow(images[position].squeeze(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            caption.set_xticks([])
            caption.set_yticks([])
            caption.set_axis_off()
            caption.text(
                0.5, 0.5,
                f"Baseline  {CLASS_NAMES[predictions.baseline_prediction]}\n"
                f"Combined  {CLASS_NAMES[predictions.combined_prediction]}",
                transform=caption.transAxes, ha="center", va="center", fontsize=DENSE_SIZE, color=INK,
            )
        title = fill(item.example, width=23, break_long_words=False, break_on_hyphens=False)
        axes[0, column].set_title(f"{title}\nID {image_id}", fontsize=DENSE_SIZE, pad=9)
    axes[0, 0].set_ylabel("Clean", fontsize=AXIS_SIZE)
    axes[2, 0].set_ylabel("Rotation + noise", fontsize=AXIS_SIZE)
    return _save(fig, folder, "08_paired_errors")


def plot_shirt_diagnostics(shirt_errors, angle_recall, baseline_name, selected_name, folder):
    fig, ((left, right),) = _figure("Shirt errors under rotation plus noise", cols=2)
    joint = "rotation_plus_noise"
    metrics = ["shirt_recall", "shirt_precision"]
    first = shirt_errors.loc[(baseline_name, joint), metrics].to_numpy() * 100
    second = shirt_errors.loc[(selected_name, joint), metrics].to_numpy() * 100
    _grouped_scores(
        left, ("Recall", "Precision"), first, second, ("Baseline", "Combined"),
        (BASELINE, COMBINED), fmt=lambda v: f"{v:.1f}%", maximum=109, xlabel="Score (%)",
    )
    left.set_title("Recall and precision", loc="left", fontsize=PANEL_TITLE_SIZE, pad=10)
    by_angle = angle_recall.loc[joint]
    slots = np.arange(len(by_angle))
    right.plot(slots, by_angle["baseline_recall"] * 100, "o-", color=BASELINE, label="Baseline", linewidth=2.2)
    right.plot(slots, by_angle["combined_recall"] * 100, "o-", color=COMBINED, label="Combined", linewidth=2.2)
    right.set_xticks(slots, by_angle.index)
    right.set_ylim(55, 100)
    right.set_xlabel("Absolute rotation angle")
    right.set_ylabel("Shirt recall (%)")
    right.set_title("Recall by rotation angle", loc="left", fontsize=PANEL_TITLE_SIZE, pad=10)
    _grid(right, "y")
    _legend(right, loc="upper right")
    return _save(fig, folder, "08_shirt_diagnostics")


def plot_official_test(test_metrics, recall_change, folder):
    fig, ((acc_ax, f1_ax),) = _figure("Official test results for the frozen models", cols=2)
    for ax, metric, title in ((acc_ax, "accuracy", "Accuracy"), (f1_ax, "macro_f1", "Macro-F1")):
        is_accuracy = metric == "accuracy"
        scale = 100 if is_accuracy else 1
        _grouped_scores(
            ax, CONDITION_LABELS, test_metrics[f"baseline_{metric}"] * scale,
            test_metrics[f"combined_{metric}"] * scale, ("Baseline", "Combined"),
            (BASELINE, COMBINED),
            fmt=(lambda v: f"{v:.2f}%") if is_accuracy else (lambda v: f"{v:.4f}"),
            maximum=110 if is_accuracy else 1.10,
            xlabel="Accuracy (%)" if is_accuracy else "Macro-F1 (0–1)",
        )
        ax.set_title(title, loc="left", fontsize=PANEL_TITLE_SIZE, pad=10)
    _legend(f1_ax, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    metrics_path = _save(fig, folder, "09_official_test_metrics")

    fig, ((ax,),) = _figure("Official test recall changes by class")
    mark = _heatmap(
        ax, recall_change, recall_change.index, CONDITION_TICKS, _delta_scale(recall_change.to_numpy()),
        DELTA_CMAP, lambda v: f"{v:+.1f}",
    )
    ax.set_xlabel("Official test condition")
    ax.set_ylabel("True class")
    _scale(fig, [ax], mark, "Combined augmentation minus baseline (pp)")
    recall_path = _save(fig, folder, "09_official_test_recall_gain")
    return metrics_path, recall_path


def plot_replication(validation_metrics, test_metrics, baseline_name, selected_name, folder):
    order = test_metrics.index
    validation_pp = 100 * (
        validation_metrics.loc[selected_name, "accuracy"].reindex(order)
        - validation_metrics.loc[baseline_name, "accuracy"].reindex(order)
    )
    test_pp = test_metrics["accuracy_change_pp"]
    fig, ((ax,),) = _figure("Accuracy changes from validation to official test")
    y = np.arange(len(order))
    for values, offset, label, color in (
        (validation_pp, -0.17, "Validation", BLUE), (test_pp, 0.17, "Official test", COMBINED),
    ):
        bars = ax.barh(y + offset, values, height=0.29, label=label, color=color)
        ax.bar_label(bars, labels=[f"{value:+.2f}" for value in values], padding=5, fontsize=VALUE_SIZE, color=INK)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(y, CONDITION_LABELS)
    ax.invert_yaxis()
    ax.set_xlim(min(validation_pp.min(), test_pp.min()) - 1.4, max(validation_pp.max(), test_pp.max()) + 1.6)
    ax.set_xlabel("Combined augmentation minus baseline accuracy (pp)")
    _grid(ax, "x")
    _legend(ax, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    return _save(fig, folder, "10_validation_to_test")
