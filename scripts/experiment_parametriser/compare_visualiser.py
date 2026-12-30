import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import json
import math
import re
from pathlib import Path
from matplotlib.ticker import MaxNLocator, LogFormatterSciNotation, SymmetricalLogLocator, FuncFormatter

subplots_horizontal = 2
subplots_vertical = 3

# A4 portrait in inches (width x height).
a4_scale = 1.15
A4_WIDTH_IN = 8.27 * a4_scale
A4_HEIGHT_IN = 11.69 * a4_scale

# Toggle log scaling for latency plots: set True to use log scale
use_log_scale = True
# Choose axis for log scaling: 'y', 'x', or 'both'
log_axis = 'y'
# Toggle drawing exact postfilter/prefilter overlay lines in the graphs.
show_exact_lines = True
save_figures = False

# The two results files to compare. Filenames are resolved relative to results/
# unless an absolute path is given.
original_results_filename = "gist-960-euclidean-1000000-2026-06-30 08:20:02.json"
ablation_results_filename = "gist-960-euclidean-1000000-2026-07-31 15:04:07-ablation.json"

# Colours distinguishing the two runs being compared.
original_color = "tab:blue"
ablation_color = "tab:red"

# Linestyles distinguishing filter approaches within a single colour.
linestyles_by_approach_index = ['-', '--', '-.', ':']

repo_root = Path(__file__).resolve().parents[2]
results_dir = repo_root / "results"


def resolve_results_path(filename):
    path = Path(filename)
    if not path.is_absolute():
        path = results_dir / path
    return path


def load_results(filename):
    path = resolve_results_path(filename)
    print(f"Opened: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


original_data = load_results(original_results_filename)
ablation_data = load_results(ablation_results_filename)


def keys_by_selectivity(experiment_payload):
    keyed = {}
    for key in experiment_payload.keys():
        selectivity = json.loads(key)["a0_selectivity"]
        keyed[selectivity] = key
    return keyed


original_keys_by_selectivity = keys_by_selectivity(original_data)
ablation_keys_by_selectivity = keys_by_selectivity(ablation_data)

shared_selectivities = sorted(
    set(original_keys_by_selectivity) & set(ablation_keys_by_selectivity)
)

if not shared_selectivities:
    raise SystemExit(
        "No matching selectivity levels found between the two results files."
    )

missing_in_original = set(ablation_keys_by_selectivity) - set(original_keys_by_selectivity)
missing_in_ablation = set(original_keys_by_selectivity) - set(ablation_keys_by_selectivity)
if missing_in_original:
    print(f"Warning: selectivities only present in ablation data: {sorted(missing_in_original)}")
if missing_in_ablation:
    print(f"Warning: selectivities only present in original data: {sorted(missing_in_ablation)}")

first_key = original_keys_by_selectivity[shared_selectivities[0]]
n_input_vecs = json.loads(first_key)["n_input_vecs"]

subplot_rows = max(1, math.ceil(len(shared_selectivities) / subplots_horizontal))


def collect_shared_log_bounds(datasets, metric_key, exact_data_key=None):
    all_y_values = []
    for data in datasets:
        for filter_approach in data.keys():
            all_y_values.extend(data[filter_approach].get(metric_key, []))
            if exact_data_key:
                exact_data = data[filter_approach].get(exact_data_key)
                if isinstance(exact_data, dict):
                    for exact_values in exact_data.values():
                        all_y_values.extend(exact_values)
                else:
                    all_y_values.extend(data[filter_approach].get("exact_latencies", []))

    positive_y_values = [value for value in all_y_values if value and value > 0]
    if not positive_y_values:
        return None
    y_min = min(positive_y_values)
    y_max = max(positive_y_values)
    y_min_decade = 10 ** math.floor(math.log10(y_min))
    y_max_decade = 10 ** math.ceil(math.log10(y_max))
    return (y_min_decade, y_max_decade)


def get_dataset_label(experiment_payload):
    first_index_key = next(iter(experiment_payload))
    index_params = json.loads(first_index_key)
    dataset = index_params.get("dataset_file")
    if dataset:
        return Path(dataset).stem
    return "dataset"


original_label = get_dataset_label(original_data)
ablation_label = get_dataset_label(ablation_data)


def plot_comparison_grid(metric_key, fig_title, file_suffix, exact_data_key=None, exact_label_suffix="exact"):
    fig, axes = plt.subplots(
        subplot_rows,
        subplots_horizontal,
        figsize=(A4_WIDTH_IN, A4_HEIGHT_IN),
        constrained_layout=True,
    )
    plt.suptitle(fig_title, fontsize=16)
    axes = axes.flatten()
    all_linestyle_by_approach = {}

    for i, selectivity in enumerate(shared_selectivities):
        ax = axes[i]
        original_key = original_keys_by_selectivity[selectivity]
        ablation_key = ablation_keys_by_selectivity[selectivity]
        original_index_data = original_data[original_key]
        ablation_index_data = ablation_data[ablation_key]

        # Assign a consistent linestyle per filter approach, shared between runs.
        all_approaches = sorted(set(original_index_data.keys()) | set(ablation_index_data.keys()))
        linestyle_by_approach = {
            approach: linestyles_by_approach_index[j % len(linestyles_by_approach_index)]
            for j, approach in enumerate(all_approaches)
        }

        for run_data, color, run_label in (
            (original_index_data, original_color, "original"),
            (ablation_index_data, ablation_color, "ablation"),
        ):
            for filter_approach in run_data.keys():
                recalls = run_data[filter_approach]["recalls"]
                y_values = run_data[filter_approach].get(metric_key, [])
                ax.plot(
                    recalls,
                    y_values,
                    color=color,
                    linestyle=linestyle_by_approach[filter_approach],
                )

            all_linestyle_by_approach.update(linestyle_by_approach)

        subplot_log_bounds = collect_shared_log_bounds(
            [original_index_data, ablation_index_data], metric_key, exact_data_key=None
        )

        ax.set_title(f"{selectivity:.2f} Selectivity")
        ax.tick_params(axis='y', labelrotation=45)
        # Ensure the mouse-hover coordinate readout always shows a real y value;
        # the tick label formatter below (labelOnlyBase=True) returns "" for
        # non-power-of-10 values, which would otherwise make the y coordinate
        # in the hover tooltip appear blank, e.g. "(x,)" instead of "(x, y)".
        ax.fmt_ydata = lambda y: f"{y:.4g}"

        linthresh = subplot_log_bounds[0] if subplot_log_bounds else 1e-2

        if use_log_scale:
            if log_axis in ('y', 'both'):
                ax.set_yscale('symlog', linthresh=linthresh, linscale=1.0)
                ax.margins(y=0.5)
            if log_axis in ('x', 'both'):
                ax.set_xscale('log')
        try:
            if use_log_scale and log_axis in ('y', 'both'):
                top_bound = subplot_log_bounds[1] if subplot_log_bounds else None
                ax.set_ylim(bottom=0, top=top_bound)
                ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10.0, linthresh=linthresh))
                base_formatter = LogFormatterSciNotation(base=10.0, labelOnlyBase=True)
                ax.yaxis.set_major_formatter(
                    FuncFormatter(lambda y, pos, bf=base_formatter: "0" if y == 0 else bf(y, pos))
                )
            else:
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        except Exception:
            pass

    # Hide any unused axes when the grid is larger than the number of selectivities.
    for j in range(len(shared_selectivities), len(axes)):
        axes[j].set_visible(False)

    # Single shared legend explaining the colour (run) and linestyle (approach) pattern,
    # instead of labelling each line individually.
    color_handles = [
        Line2D([0], [0], color=original_color, linestyle='-', label='original'),
        Line2D([0], [0], color=ablation_color, linestyle='-', label='ablation'),
    ]
    approach_handles = [
        Line2D([0], [0], color='black', linestyle=linestyle, label=approach)
        for approach, linestyle in sorted(all_linestyle_by_approach.items())
    ]
    fig.legend(
        handles=color_handles + approach_handles,
        loc='lower center',
        ncol=min(len(color_handles) + len(approach_handles), 4),
        fontsize='small',
        framealpha=0.8,
    )

    if save_figures:
        fig.savefig(
            f"../../figures/{subplots_vertical}x{subplots_horizontal}-{original_label}-vs-{ablation_label}-{file_suffix}.png"
        )
    return fig


approx_fig = plot_comparison_grid(
    metric_key="approximate_latencies",
    fig_title=f"Search Latency ({n_input_vecs} points), {original_label}",
    file_suffix="approximate-recall-latency_matrix",
    exact_data_key="exact_latencies_by_approach",
    exact_label_suffix="exact",
)

filter_fig = plot_comparison_grid(
    metric_key="filter_times",
    fig_title=f"Filter Latency ({n_input_vecs} points), {original_label}",
    file_suffix="filtertime-recall-latency_matrix",
    exact_data_key="exact_filter_times_by_approach",
    exact_label_suffix="exact filter",
)

plt.show()
