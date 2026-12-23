import heapq
import json
import math
import numbers
import numbers
from itertools import count

import altair as alt

from algorithms import minimumSpanningTree, primMinimumSpanningTree
from searching import binarySearch, fibonacciSearch, linearSearch, ternarySearch
from sorting import bucket_sort, counting_sort, heap_sort, pigeonhole_sort, radixSort, shell_sort


SEARCH_ALGORITHMS = (
    "Breadth-first search",
    "Depth-first search",
    "Uniform-cost search",
    "Greedy best-first search",
    "A* search",
    "Depth-limited search",
    "Iterative deepening search",
    "Iterative deepening A* search",
    "Bidirectional search",
)
GRAPH_ALGORITHMS = SEARCH_ALGORITHMS + ("Kruskal's algorithm", "Prim's algorithm")
ARRAY_SEARCH_ALGORITHMS = (
    "Linear search",
    "Binary search",
    "Ternary search",
    "Fibonacci search",
)


ALGORITHM_COMPLEXITIES = {
    "Breadth-first search": ("O(V + E)", "O(V)"),
    "Depth-first search": ("O(V + E)", "O(V)"),
    "Uniform-cost search": ("O((V + E) log V)", "O(V)"),
    "Greedy best-first search": ("O(b^d)", "O(b^d)"),
    "A* search": ("O(b^d)", "O(b^d)"),
    "Depth-limited search": ("O(b^l)", "O(l)"),
    "Iterative deepening search": ("O(b^d)", "O(d)"),
    "Iterative deepening A* search": ("O(b^d)", "O(d)"),
    "Bidirectional search": ("O(b^(d/2))", "O(b^(d/2))"),
    "Kruskal's algorithm": ("O(E log E)", "O(V)"),
    "Prim's algorithm": ("O(E log V)", "O(V + E)"),
    "Linear search": ("O(n)", "O(1)"),
    "Binary search": ("O(log n)", "O(1)"),
    "Ternary search": ("O(log n)", "O(1)"),
    "Fibonacci search": ("O(log n)", "O(1)"),
    "Bubble sort": ("O(n^2) average/worst", "O(1)"),
    "Insertion sort": ("O(n^2) average/worst", "O(1)"),
    "Selection sort": ("O(n^2)", "O(1)"),
    "Merge sort": ("O(n log n)", "O(n)"),
    "Shell sort": ("O(n^2) worst; O(n log^2 n) common", "O(1)"),
    "Heap sort": ("O(n log n)", "O(1)"),
    "Counting sort": ("O(n + k)", "O(k)"),
    "Radix sort": ("O(d(n + b))", "O(n + b)"),
    "Pigeonhole sort": ("O(n + k)", "O(n + k)"),
    "Bucket sort": ("O(n^2) worst; O(n + k) average", "O(n + k)"),
    "Binary GCD": ("O(log(a) + log(b))", "O(1)"),
    "Gradient descent": ("O(i d)", "O(d)"),
    "Hill climbing": ("O(i)", "O(1)"),
    "Bellman-Ford": ("O(VE)", "O(V)"),
    "Dijkstra": ("O((V + E) log V)", "O(V)"),
    "Simulated annealing": ("O(i)", "O(1)"),
    "Minimax": ("O(b^d)", "O(d)"),
    "Alpha-beta pruning": ("O(b^d) worst; O(b^(d/2)) best", "O(d)"),
    "Expectimax": ("O(b^d)", "O(d)"),
    "Nearest neighbors": ("O(nd)", "O(nd)"),
    "Decision tree": ("O(n d^2 log n) training", "O(nodes)"),
    "K-means": ("O(i n k d)", "O(nk + kd)"),
    "LightGBM": ("O(t n log n)", "O(n + t)"),
    "Genetic algorithm": ("O(g p l)", "O(p l)"),
    "Local beam search": ("O(i b d)", "O(b d)"),
    "Belief state": ("O(|S|^2)", "O(|S|)"),
    "Bayesian network": ("O(2^n) exact inference worst", "O(2^n)"),
    "TensorFlow regression": ("O(e n w)", "O(w + b)"),
}


def get_algorithm_complexity(name):
    """Return (time complexity, space complexity) for a named algorithm."""
    try:
        return ALGORITHM_COMPLEXITIES[name]
    except KeyError as error:
        raise KeyError(f"No complexity information is available for {name}.") from error


def belief_state_chart(prior_belief, update_step):
    states = list(
        dict.fromkeys(
            list(prior_belief)
            + list(update_step["predicted_belief"])
            + list(update_step["result_belief"])
        )
    )
    stages = (
        ("Prior", prior_belief),
        ("After transition", update_step["predicted_belief"]),
        ("After observation", update_step["result_belief"]),
    )
    rows = [
        {
            "State": str(state),
            "Stage": stage,
            "Probability": belief.get(state, 0.0),
        }
        for stage, belief in stages
        for state in states
    ]
    return (
        alt.Chart(alt.Data(values=rows))
        .mark_bar()
        .encode(
            x=alt.X("State:N", title="Hidden state"),
            xOffset=alt.XOffset("Stage:N"),
            y=alt.Y("Probability:Q", title="Belief probability", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Stage:N", title="Update stage"),
            tooltip=["State:N", "Stage:N", alt.Tooltip("Probability:Q", format=".3f")],
        )
    )


def neural_network_source(layer_sizes, weights=None, activations=None):
    try:
        layer_sizes = list(layer_sizes)
    except TypeError as error:
        raise ValueError("Layer sizes must be a sequence of positive integers.") from error
    if len(layer_sizes) < 2 or any(
        not isinstance(size, numbers.Integral) or isinstance(size, bool) or size <= 0
        for size in layer_sizes
    ):
        raise ValueError("A network must have at least two layers with positive integer sizes.")

    validated_weights = None
    if weights is not None:
        if not isinstance(weights, (list, tuple)) or len(weights) != len(layer_sizes) - 1:
            raise ValueError("Weights must contain one matrix for each pair of adjacent layers.")
        validated_weights = []
        for index, matrix in enumerate(weights):
            if not isinstance(matrix, (list, tuple)) or len(matrix) != layer_sizes[index]:
                raise ValueError(f"Weight matrix {index + 1} has an invalid number of rows.")
            validated_matrix = []
            for row in matrix:
                if not isinstance(row, (list, tuple)) or len(row) != layer_sizes[index + 1]:
                    raise ValueError(f"Weight matrix {index + 1} has an invalid number of columns.")
                if any(
                    not isinstance(value, numbers.Real) or not math.isfinite(value)
                    for value in row
                ):
                    raise ValueError("Weights must be finite numeric values.")
                validated_matrix.append([float(value) for value in row])
            validated_weights.append(validated_matrix)

    validated_activations = None
    if activations is not None:
        if not isinstance(activations, (list, tuple)) or len(activations) != len(layer_sizes):
            raise ValueError("Activations must contain one vector for each layer.")
        validated_activations = []
        for index, layer_activations in enumerate(activations):
            if (
                not isinstance(layer_activations, (list, tuple))
                or len(layer_activations) != layer_sizes[index]
            ):
                raise ValueError(f"Activation vector {index + 1} has an invalid size.")
            if any(
                not isinstance(value, numbers.Real) or not math.isfinite(value)
                for value in layer_activations
            ):
                raise ValueError("Activations must be finite numeric values.")
            validated_activations.append([float(value) for value in layer_activations])

    max_weight = max(
        (abs(value) for matrix in validated_weights or [] for row in matrix for value in row),
        default=0.0,
    )
    layer_names = ["Input"] + [
        f"Hidden {index}" for index in range(1, len(layer_sizes) - 1)
    ] + ["Output"]
    lines = [
        "digraph NeuralNetwork {",
        '  graph [rankdir=LR, bgcolor="transparent", nodesep="0.25", ranksep="0.8"];',
        '  node [shape=circle, style="filled", fillcolor="#e8eef7", color="#718096", '
        'fontname="Helvetica", fontsize=9, fixedsize=true, width=0.55];',
        '  edge [arrowsize=0.5];',
    ]

    def quote(value):
        return json.dumps(str(value))

    for layer_index, layer_size in enumerate(layer_sizes):
        neuron_word = "neuron" if layer_size == 1 else "neurons"
        lines.extend(
            [
                f"  subgraph cluster_layer_{layer_index} {{",
                f"    label={quote(f'{layer_names[layer_index]} ({layer_size} {neuron_word})')};",
                '    style="rounded"; color="#cbd5e0"; fontname="Helvetica"; fontsize=10;',
            ]
        )
        for neuron_index in range(layer_size):
            activation = (
                f"{validated_activations[layer_index][neuron_index]:.2f}"
                if validated_activations is not None
                else str(neuron_index + 1)
            )
            lines.append(
                f"    L{layer_index}N{neuron_index} [label={quote(activation)}];"
            )
        lines.append("  }")

    for layer_index, matrix in enumerate(validated_weights or []):
        for source_index, row in enumerate(matrix):
            for target_index, weight in enumerate(row):
                color = "#3182ce" if weight > 0 else "#e53e3e" if weight < 0 else "#a0aec0"
                penwidth = 0.5 + 3 * abs(weight) / max_weight if max_weight else 1
                lines.append(
                    f"  L{layer_index}N{source_index} -> "
                    f"L{layer_index + 1}N{target_index} "
                    f"[color={quote(color)}, penwidth={penwidth:.2f}, "
                    f"tooltip={quote(f'Weight: {weight:.4f}') }];"
                )
    lines.append("}")
    return "\n".join(lines)


def minimax_tree_source(scores, minimax_trace=None, alpha_beta_trace=None):
    if len(scores) != 8:
        raise ValueError("The minimax tree requires exactly eight terminal scores.")

    minimax_values = {}
    for step in minimax_trace or []:
        minimax_values[step["node_path"]] = step["score"]

    pruned_paths = set()
    for step in alpha_beta_trace or []:
        if step["event"] not in {"Alpha cut-off", "Beta cut-off"}:
            continue
        parent_path = step["node_path"]
        for offset in range(step.get("pruned", 0)):
            pruned_paths.add(parent_path + (1 + offset,))

    lines = [
        "digraph Minimax {",
        '  graph [rankdir=TB, bgcolor="transparent"];',
        '  node [shape=box, style="filled, rounded", fontname="Helvetica"];',
    ]

    def quote(value):
        return json.dumps(str(value))

    def visit(path, depth, label):
        node_id = "n" if not path else "n" + "_".join(str(index) for index in path)
        if depth == 3:
            leaf_index = sum(index << (2 - position) for position, index in enumerate(path))
            score = scores[leaf_index]
            fill = "#fbe7b2"
            text = f"{label}\\n{score}"
        else:
            score = minimax_values.get(path)
            fill = "#e8eef7" if depth == 0 or depth == 2 else "#f7dada"
            player = "Max" if depth in (0, 2) else "Min"
            text = f"{label}\\n{player}" + (f": {score}" if score is not None else "")

        if path in pruned_paths:
            fill = "#e4e5e7"
            text += "\\nPRUNED"
        lines.append(f"  {node_id} [label={quote(text)}, fillcolor={quote(fill)}];")

        if depth < 3:
            visit(path + (0,), depth + 1, "Left")
            visit(path + (1,), depth + 1, "Right")

    visit((), 0, "Root")

    for parent_path in [(), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)]:
        parent_id = "n" if not parent_path else "n" + "_".join(str(index) for index in parent_path)
        if len(parent_path) < 3:
            for child_index in (0, 1):
                child_path = parent_path + (child_index,)
                child_id = "n" + "_".join(str(index) for index in child_path)
                side = "Left" if child_index == 0 else "Right"
                lines.append(f"  {parent_id} -> {child_id} [label={quote(side)}];")

    lines.append("}")
    return "\n".join(lines)


def expectimax_tree_source(scores, chance_probabilities=None, trace=None):
    if len(scores) not in (4, 8):
        raise ValueError("The expectimax tree requires exactly four or eight terminal scores.")

    probabilities = list(chance_probabilities or [0.5, 0.5])
    if len(probabilities) != 2:
        raise ValueError("Exactly two chance probabilities are required.")
    if any(probability < 0 for probability in probabilities):
        raise ValueError("Chance probabilities must be non-negative.")
    total = sum(probabilities)
    if total <= 0:
        raise ValueError("Chance probabilities must have a positive sum.")
    probabilities = [probability / total for probability in probabilities]

    values = {}
    for step in trace or []:
        values[step["node_path"]] = step["score"]

    lines = [
        "digraph Expectimax {",
        '  graph [rankdir=TB, bgcolor="transparent"];',
        '  node [shape=box, style="filled, rounded", fontname="Helvetica"];',
    ]

    def quote(value):
        return json.dumps(str(value))

    def visit(path, depth, label):
        node_id = "n" if not path else "n" + "_".join(str(index) for index in path)
        if depth == 3:
            leaf_index = sum(index << (2 - position) for position, index in enumerate(path))
            fill = "#fbe7b2"
            text = f"{label}\\n{scores[leaf_index]}"
        elif len(scores) == 4 and depth == 2:
            leaf_index = (path[0] * 2) + path[1]
            fill = "#fbe7b2"
            text = f"{label}\\n{scores[leaf_index]}"
        else:
            score = values.get(path)
            if depth == 0:
                player = "Max"
                fill = "#e8eef7"
            elif depth == 1:
                player = "Chance"
                fill = "#dff1df"
            else:
                player = "Max"
                fill = "#e8eef7"
            text = f"{label}\\n{player}" + (f": {score:g}" if isinstance(score, (int, float)) else "")

        lines.append(f"  {node_id} [label={quote(text)}, fillcolor={quote(fill)}];")

    visit((), 0, "Root")

    if len(scores) == 4:
        for branch in (0, 1):
            visit((branch,), 1, "Left" if branch == 0 else "Right")
            for outcome in (0, 1):
                visit((branch, outcome), 2, "Left outcome" if outcome == 0 else "Right outcome")
    else:
        for chance_branch in (0, 1):
            visit((chance_branch,), 1, "Left" if chance_branch == 0 else "Right")
            for max_branch in (0, 1):
                visit((chance_branch, max_branch), 2, "Left" if max_branch == 0 else "Right")
                for outcome in (0, 1):
                    visit(
                        (chance_branch, max_branch, outcome),
                        3,
                        "Left outcome" if outcome == 0 else "Right outcome",
                    )

    root = "n"
    for branch in (0, 1):
        chance_id = f"n_{branch}"
        if len(scores) == 4:
            lines.append(
                f"  {root} -> {chance_id} "
                f"[label={quote('maximize') }];"
            )
        else:
            probability = probabilities[branch]
            lines.append(
                f"  {root} -> {chance_id} "
                f"[label={quote(f'{probability:.3g}')}, color={quote('#2f855a') }];"
            )

        if len(scores) == 4:
            for outcome in (0, 1):
                outcome_id = f"n_{branch}_{outcome}"
                outcome_probability = probabilities[outcome]
                lines.append(
                    f"  {chance_id} -> {outcome_id} "
                    f"[label={quote(f'{outcome_probability:.3g}')}, color={quote('#2f855a') }];"
                )
        else:
            for max_branch in (0, 1):
                max_id = f"n_{branch}_{max_branch}"
                lines.append(f"  {chance_id} -> {max_id} [label={quote('choice')}];")
                for outcome in (0, 1):
                    outcome_id = f"n_{branch}_{max_branch}_{outcome}"
                    outcome_probability = probabilities[outcome]
                    lines.append(
                        f"  {max_id} -> {outcome_id} "
                        f"[label={quote(f'{outcome_probability:.3g}')}, color={quote('#2f855a') }];"
                    )

    lines.append("}")
    return "\n".join(lines)


def decision_tree_source(classifier, feature_names):
    if classifier.tree is None:
        raise ValueError("The decision tree must be fitted before it can be visualized.")
    if len(feature_names) == 0:
        raise ValueError("At least one feature name is required.")

    def quote(value):
        return json.dumps(str(value))

    lines = [
        "digraph Tree {",
        '  node [shape=box, style="filled, rounded", fontname="Helvetica"];',
    ]
    next_id = 0

    def visit(node, node_id):
        nonlocal next_id
        if "value" in node:
            label = f"{node['value']}\\nsamples = {node['samples']}"
            fill = "#c6e5c6"
        else:
            feature = node["feature"]
            feature_name = feature_names[feature] if feature < len(feature_names) else f"feature_{feature}"
            label = f"{feature_name} <= {node['threshold']:.3g}\\nsamples = {node['samples']}"
            fill = "#e8eef7"
        lines.append(f"  {node_id} [label={quote(label)}, fillcolor={quote(fill)}];")
        if "value" not in node:
            left_id, right_id = next_id + 1, next_id + 2
            next_id += 2
            lines.append(f"  {node_id} -> {left_id} [label=\"True\"];")
            lines.append(f"  {node_id} -> {right_id} [label=\"False\"];")
            visit(node["left"], left_id)
            visit(node["right"], right_id)
        else:
            lines[-1] = lines[-1].replace(
                "];",
                f", xlabel={quote(str(node['value']))}];",
            )

    visit(classifier.tree, 0)
    lines.append("}")
    return "\n".join(lines)


def decision_tree_impurity_details(classifier, criterion=None):
    criterion = classifier.criterion if criterion is None else criterion
    if not isinstance(criterion, str) or criterion not in {"gini", "entropy"}:
        raise ValueError("Criterion must be either 'gini' or 'entropy'.")
    classes = [str(label) for label in classifier.classes_]
    metric = "Gini" if criterion == "gini" else "Entropy"

    def calculate_impurity(class_counts, sample_count):
        probabilities = [count / sample_count for count in class_counts.values()]
        if criterion == "entropy":
            return -sum(probability * math.log2(probability) for probability in probabilities)
        return 1 - sum(probability ** 2 for probability in probabilities)

    details = []

    def visit(node, path):
        sample_count = node["samples"]
        class_counts = node["counts"]
        counts = [class_counts.get(label, 0) for label in classifier.classes_]
        impurity = calculate_impurity(class_counts, sample_count)
        if criterion == "gini":
            terms = " - ".join(f"({count}/{sample_count})²" for count in counts if count)
            calculation = f"1 - {terms} = {impurity:.3f}" if terms else "1"
            weighted_label = "Weighted child Gini"
            gain_label = "Gini gain"
        else:
            terms = " - ".join(
                f"({count}/{sample_count}) log₂({count}/{sample_count})"
                for count in counts if count
            )
            calculation = f"- {terms} = {impurity:.3f}" if terms else "0"
            weighted_label = "Weighted child entropy"
            gain_label = "Information gain"
        item = {
            "Node": path,
            "Samples": sample_count,
            "Class counts": ", ".join(
                f"{label}: {count}" for label, count in zip(classes, counts)
            ),
            f"{metric} calculation": calculation,
            metric: round(impurity, 3),
            weighted_label: "—",
            gain_label: "—",
        }
        details.append(item)
        if "value" not in node:
            left_child = node["left"]
            right_child = node["right"]
            left_count = left_child["samples"]
            right_count = right_child["samples"]
            weighted_child_impurity = (
                left_count / sample_count * calculate_impurity(left_child["counts"], left_count)
                + right_count / sample_count * calculate_impurity(right_child["counts"], right_count)
            )
            item[weighted_label] = round(weighted_child_impurity, 3)
            item[gain_label] = round(impurity - weighted_child_impurity, 3)
            visit(left_child, f"{path} → Left")
            visit(right_child, f"{path} → Right")

    visit(classifier.tree, "Root")
    return details


def decision_tree_gini_details(classifier):
    return decision_tree_impurity_details(classifier, criterion="gini")


def bayesian_network_source(network):
    lines = [
        "digraph BayesianNetwork {",
        '  graph [rankdir="LR"];',
        '  node [shape=ellipse, style="filled", fillcolor="#e8eef7", fontname="Helvetica"];',
    ]
    for variable, parents in network.parents.items():
        label = f"{variable}\\nP({variable}"
        if parents:
            label += f" | {', '.join(parents)}"
        label += ")"
        lines.append(f"  {json.dumps(variable)} [label={json.dumps(label)}];")
        for parent in parents:
            lines.append(f"  {json.dumps(parent)} -> {json.dumps(variable)};")
    lines.append("}")
    return "\n".join(lines)


def parse_graph(graph_data):
    if isinstance(graph_data, str):
        try:
            graph_data = json.loads(graph_data)
        except json.JSONDecodeError as error:
            raise ValueError(f"Graph JSON is invalid: {error.msg}.") from error

    if not isinstance(graph_data, dict) or not graph_data:
        raise ValueError("The graph must be a non-empty JSON object.")

    graph = {}
    for node, neighbors in graph_data.items():
        if not isinstance(node, str) or not node or not isinstance(neighbors, dict):
            raise ValueError("Each node must map to an object of neighbor names and edge costs.")
        graph[node] = {}
        for neighbor, cost in neighbors.items():
            if not isinstance(neighbor, str) or not isinstance(cost, (int, float)):
                raise ValueError("Neighbor names must be strings and edge costs must be numbers.")
            if isinstance(cost, bool) or not math.isfinite(cost) or cost < 0:
                raise ValueError("Edge costs must be finite, non-negative numbers.")
            graph[node][neighbor] = cost

    for neighbors in graph.values():
        for neighbor in neighbors:
            if neighbor not in graph:
                raise ValueError(f"Neighbor {neighbor!r} is not defined as a graph node.")
    return graph


def _undirected_indexed_edges(graph):
    nodes = list(graph)
    node_indices = {node: index for index, node in enumerate(nodes)}
    indexed_edges = []

    for source, neighbors in graph.items():
        for destination, weight in neighbors.items():
            if source not in graph[destination] or graph[destination][source] != weight:
                raise ValueError("A minimum spanning tree requires an undirected graph with matching edge costs.")
            if node_indices[source] < node_indices[destination]:
                indexed_edges.append((node_indices[source], node_indices[destination], weight))

    return nodes, indexed_edges


def minimum_spanning_tree(graph):
    graph = parse_graph(graph)
    nodes, indexed_edges = _undirected_indexed_edges(graph)
    result = minimumSpanningTree(len(nodes), indexed_edges)
    if len(result["edges"]) != len(nodes) - 1:
        raise ValueError("A minimum spanning tree requires a connected graph.")

    return {
        "edges": [
            (nodes[source], nodes[destination], weight)
            for source, destination, weight in result["edges"]
        ],
        "total_weight": result["total_weight"],
    }


def prim_minimum_spanning_tree(graph, start, trace=None):
    graph = parse_graph(graph)
    nodes, indexed_edges = _undirected_indexed_edges(graph)
    if start not in graph:
        raise ValueError("The starting node must exist in the graph.")

    indexed_trace = [] if trace is not None else None
    result = primMinimumSpanningTree(
        len(nodes),
        indexed_edges,
        start=nodes.index(start),
        trace=indexed_trace,
    )
    if trace is not None:
        trace.extend(
            {
                **step,
                "added_vertex": nodes[step["added_vertex"]],
                "visited": [nodes[index] for index in step["visited"]],
                "selected_edges": [
                    (nodes[source], nodes[destination], weight)
                    for source, destination, weight in step["selected_edges"]
                ],
                "edge": (
                    (
                        nodes[step["edge"][0]],
                        nodes[step["edge"][1]],
                        step["edge"][2],
                    )
                    if step["edge"] is not None
                    else None
                ),
            }
            for step in indexed_trace
        )

    return {
        "edges": [
            (nodes[source], nodes[destination], weight)
            for source, destination, weight in result["edges"]
        ],
        "total_weight": result["total_weight"],
    }


def minimum_spanning_tree_source(graph, tree_edges, visited_nodes=None):
    selected_edges = {
        frozenset((source, destination))
        for source, destination, _ in tree_edges
    }
    visited_nodes = set(visited_nodes or ())
    lines = [
        "graph MST {",
        '  graph [rankdir=LR, bgcolor="transparent"];',
        '  node [style=filled, fontname="Helvetica", fillcolor="#e2e8f0"];',
        '  edge [fontname="Helvetica", color="#a0aec0"];',
    ]
    for node in graph:
        fill = "#c6f6d5" if node in visited_nodes else "#e2e8f0"
        lines.append(
            f"  {json.dumps(node)} [label={json.dumps(node)}, fillcolor=\"{fill}\"];"
        )
    for source, neighbors in graph.items():
        for destination, weight in neighbors.items():
            if source >= destination:
                continue
            selected = frozenset((source, destination)) in selected_edges
            color = "#38a169" if selected else "#a0aec0"
            penwidth = "3" if selected else "1"
            lines.append(
                f"  {json.dumps(source)} -- {json.dumps(destination)} "
                f"[label={json.dumps(str(weight))}, color=\"{color}\", penwidth=\"{penwidth}\"];"
            )
    lines.append("}")
    return "\n".join(lines)


def _validate_search(graph, start, goal, algorithm, heuristic, max_depth):
    if not isinstance(start, str) or not isinstance(goal, str):
        raise ValueError("The starting node and goal must be node names.")
    if start not in graph or goal not in graph:
        raise ValueError("The starting node and goal must both exist in the graph.")
    if algorithm not in SEARCH_ALGORITHMS:
        raise ValueError(f"Unknown search algorithm: {algorithm}.")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("Maximum depth must be a non-negative integer.")
    if algorithm in {"Greedy best-first search", "A* search", "Iterative deepening A* search"}:
        if not isinstance(heuristic, dict):
            raise ValueError("Provide a heuristic value for every graph node.")
        for node in graph:
            value = heuristic.get(node)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError("Heuristics must be finite, non-negative numbers for every node.")


def _result(order, path, costs, trace=None):
    return {
        "order": order,
        "path": path,
        "cost": costs.get(path[-1]) if path else None,
        "found": path is not None,
        "expanded": len(order),
        "trace": trace or [],
    }


def search_graph(graph, start, goal, algorithm, heuristic=None, max_depth=20):
    graph = parse_graph(graph)
    _validate_search(graph, start, goal, algorithm, heuristic, max_depth)

    if algorithm == "Bidirectional search":
        return _bidirectional_search(graph, start, goal)
    if algorithm in {"Depth-limited search", "Iterative deepening search"}:
        return _limited_search(graph, start, goal, algorithm, max_depth)
    if algorithm == "Iterative deepening A* search":
        return _ida_star(graph, start, goal, heuristic, max_depth)
    if algorithm in {
        "Greedy best-first search",
        "A* search",
        "Uniform-cost search",
    }:
        return _priority_search(graph, start, goal, algorithm, heuristic)
    return _uninformed_search(graph, start, goal, algorithm)


def search_array(values, target, algorithm, trace=None):
    if algorithm not in ARRAY_SEARCH_ALGORITHMS:
        raise ValueError(f"Unknown array search algorithm: {algorithm}.")
    if not values:
        raise ValueError("Enter at least one number to search.")
    if algorithm != "Linear search" and values != sorted(values):
        raise ValueError(f"{algorithm} requires the input sequence to be sorted.")

    search_functions = {
        "Linear search": linearSearch,
        "Binary search": binarySearch,
        "Ternary search": ternarySearch,
        "Fibonacci search": fibonacciSearch,
    }
    if algorithm == "Binary search":
        return binarySearch(values, target, trace=trace)
    return search_functions[algorithm](values, target)


def _uninformed_search(graph, start, goal, algorithm):
    frontier = [start]
    parent = {start: None}
    costs = {start: 0}
    visited = set()
    order = []

    while frontier:
        node = frontier.pop() if algorithm == "Depth-first search" else frontier.pop(0)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        if node == goal:
            break
        neighbors = graph[node]
        if algorithm == "Depth-first search":
            neighbors = reversed(list(neighbors))
        for neighbor in neighbors:
            if neighbor not in visited and neighbor not in parent:
                parent[neighbor] = node
                costs[neighbor] = costs[node] + graph[node][neighbor]
                frontier.append(neighbor)

    path = _reconstruct_path(parent, goal) if goal in visited else None
    return _result(order, path, costs)


def _priority_search(graph, start, goal, algorithm, heuristic):
    sequence = count()
    frontier = [(heuristic[start] if algorithm == "Greedy best-first search" else 0, next(sequence), start)]
    parent = {start: None}
    costs = {start: 0}
    visited = set()
    order = []

    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        if node == goal:
            break
        for neighbor, edge_cost in graph[node].items():
            new_cost = costs[node] + edge_cost
            if neighbor in visited or new_cost >= costs.get(neighbor, math.inf):
                continue
            costs[neighbor] = new_cost
            parent[neighbor] = node
            priority = (
                heuristic[neighbor]
                if algorithm == "Greedy best-first search"
                else new_cost + (heuristic[neighbor] if algorithm == "A* search" else 0)
            )
            heapq.heappush(frontier, (priority, next(sequence), neighbor))

    path = _reconstruct_path(parent, goal) if goal in visited else None
    return _result(order, path, costs)


def _limited_search(graph, start, goal, algorithm, max_depth):
    order = []
    costs = {}
    found_path = None
    depth_limits = range(max_depth + 1) if algorithm == "Iterative deepening search" else (max_depth,)

    for limit in depth_limits:
        stack = [(start, [start], 0)]
        while stack:
            node, path, cost = stack.pop()
            order.append(node)
            costs[node] = min(cost, costs.get(node, math.inf))
            if node == goal:
                found_path = path
                break
            if len(path) - 1 >= limit:
                continue
            for neighbor, edge_cost in reversed(list(graph[node].items())):
                if neighbor not in path:
                    stack.append((neighbor, path + [neighbor], cost + edge_cost))
        if found_path is not None:
            break

    return _result(order, found_path, costs)


def _ida_star(graph, start, goal, heuristic, max_depth):
    threshold = heuristic[start]
    order = []
    costs = {start: 0}
    found_path = None

    while True:
        next_threshold = math.inf

        def visit(node, path, cost):
            nonlocal next_threshold, found_path
            score = cost + heuristic[node]
            if score > threshold:
                next_threshold = min(next_threshold, score)
                return
            order.append(node)
            costs[node] = min(cost, costs.get(node, math.inf))
            if node == goal:
                found_path = path
                return
            if len(path) - 1 >= max_depth:
                return
            for neighbor, edge_cost in graph[node].items():
                if neighbor not in path and found_path is None:
                    visit(neighbor, path + [neighbor], cost + edge_cost)

        visit(start, [start], 0)
        if found_path is not None or next_threshold == math.inf:
            break
        threshold = next_threshold

    return _result(order, found_path, costs)


def _bidirectional_search(graph, start, goal):
    if start == goal:
        return _result([start], [start], {start: 0})

    reverse_graph = {node: [] for node in graph}
    for node, neighbors in graph.items():
        for neighbor in neighbors:
            reverse_graph[neighbor].append(node)

    from_start = {start: None}
    from_goal = {goal: None}
    queue_start = [start]
    queue_goal = [goal]
    order = []
    meeting = None

    while queue_start and queue_goal and meeting is None:
        meeting = _expand_bidirectional_layer(
            graph, queue_start, from_start, from_goal, order
        )
        if meeting is None:
            meeting = _expand_bidirectional_layer(
                reverse_graph, queue_goal, from_goal, from_start, order
            )

    if meeting is None:
        return _result(order, None, {})
    left = _reconstruct_path(from_start, meeting)
    right = []
    node = from_goal[meeting]
    while node is not None:
        right.append(node)
        node = from_goal[node]
    path = left + right
    route_cost = sum(graph[node][neighbor] for node, neighbor in zip(path, path[1:]))
    return _result(order, path, {path[-1]: route_cost})


def _expand_bidirectional_layer(graph, queue, parents, other_parents, order):
    layer_size = len(queue)
    for _ in range(layer_size):
        node = queue.pop(0)
        order.append(node)
        if node in other_parents:
            return node
        for neighbor in graph[node]:
            if neighbor not in parents:
                parents[neighbor] = node
                queue.append(neighbor)
                if neighbor in other_parents:
                    return neighbor
    return None


def _reconstruct_path(parent, goal):
    if goal not in parent:
        return None
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    return list(reversed(path))


def sorting_trace(values, algorithm):
    supported_algorithms = {
        "Bubble sort",
        "Insertion sort",
        "Selection sort",
        "Merge sort",
        "Shell sort",
        "Heap sort",
        "Counting sort",
        "Radix sort",
        "Pigeonhole sort",
        "Bucket sort",
    }
    if algorithm not in supported_algorithms:
        raise ValueError(f"Unknown sorting algorithm: {algorithm}.")
    if not values:
        raise ValueError("Enter at least one number to sort.")

    items = list(values)
    steps = [{"values": items.copy(), "description": "Initial sequence"}]

    def record(description):
        steps.append({"values": items.copy(), "description": description})

    if algorithm == "Bubble sort":
        for end in range(len(items) - 1, 0, -1):
            changed = False
            for index in range(end):
                if items[index] > items[index + 1]:
                    items[index], items[index + 1] = items[index + 1], items[index]
                    changed = True
                    record(f"Swap positions {index} and {index + 1}")
            if not changed:
                break
    elif algorithm == "Insertion sort":
        for index in range(1, len(items)):
            value = items[index]
            position = index
            while position > 0 and items[position - 1] > value:
                items[position] = items[position - 1]
                position -= 1
            items[position] = value
            record(f"Insert {value} into the sorted prefix")
    elif algorithm == "Selection sort":
        for index in range(len(items) - 1):
            smallest = min(range(index, len(items)), key=items.__getitem__)
            items[index], items[smallest] = items[smallest], items[index]
            record(f"Place the minimum value at position {index}")
    elif algorithm == "Merge sort":
        def merge_sort(left, right):
            if right - left < 2:
                return
            middle = (left + right) // 2
            merge_sort(left, middle)
            merge_sort(middle, right)
            merged = sorted(items[left:right])
            items[left:right] = merged
            record(f"Merge positions {left} through {right - 1}")

        merge_sort(0, len(items))
    else:
        sort_functions = {
            "Shell sort": shell_sort,
            "Heap sort": heap_sort,
            "Counting sort": counting_sort,
            "Radix sort": radixSort,
            "Pigeonhole sort": pigeonhole_sort,
            "Bucket sort": bucket_sort,
        }
        sort_input = items.copy()
        sorted_items = sort_functions[algorithm](sort_input)
        if sorted_items is None:
            sorted_items = sort_input
        items[:] = sorted_items
        record(f"Complete {algorithm.lower()}")

    return steps


def hill_climb_trace(start, minimum=-10, maximum=10):
    if isinstance(start, bool) or not isinstance(start, int) or not minimum <= start <= maximum:
        raise ValueError(f"Starting position must be an integer from {minimum} to {maximum}.")

    points = [start]
    while True:
        current = points[-1]
        neighbors = [point for point in (current - 1, current + 1) if minimum <= point <= maximum]
        next_point = max(neighbors, key=lambda point: -(point - 3) ** 2 + 9, default=current)
        if -(next_point - 3) ** 2 + 9 <= -(current - 3) ** 2 + 9:
            return points
        points.append(next_point)


def kmeans_trace(points, n_clusters, max_iterations=100, tolerance=1e-8):
    try:
        points = [list(point) for point in points]
    except TypeError as error:
        raise ValueError("Points must be a non-empty collection of numeric vectors.") from error
    if not points or not points[0]:
        raise ValueError("Points must be a non-empty collection of numeric vectors.")

    n_features = len(points[0])
    for point in points:
        if len(point) != n_features or any(
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(value)
            for value in point
        ):
            raise ValueError("Each point must have the same number of finite numeric features.")
    points = [[float(value) for value in point] for point in points]

    if (
        isinstance(n_clusters, bool)
        or not isinstance(n_clusters, int)
        or not 1 <= n_clusters <= len(points)
    ):
        raise ValueError("Number of clusters must be an integer from 1 to the number of points.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("Maximum iterations must be a positive integer.")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, numbers.Real)
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Tolerance must be a non-negative finite number.")

    def squared_distance(first, second):
        return sum((left - right) ** 2 for left, right in zip(first, second))

    # Farthest-first initialization makes the trace reproducible without a seed.
    center_indices = [max(
        range(len(points)),
        key=lambda index: squared_distance(
            points[index],
            [sum(point[feature] for point in points) / len(points) for feature in range(n_features)],
        ),
    )]
    while len(center_indices) < n_clusters:
        center_indices.append(
            max(
                (
                    index for index in range(len(points))
                    if index not in center_indices
                ),
                key=lambda index: min(
                    squared_distance(points[index], points[center_index])
                    for center_index in center_indices
                ),
            )
        )
    centroids = [points[index].copy() for index in center_indices]
    trace = []

    for iteration in range(1, max_iterations + 1):
        labels = [
            min(
                range(n_clusters),
                key=lambda cluster: squared_distance(point, centroids[cluster]),
            )
            for point in points
        ]
        new_centroids = []
        for cluster in range(n_clusters):
            members = [point for point, label in zip(points, labels) if label == cluster]
            if members:
                new_centroids.append(
                    [
                        sum(point[feature] for point in members) / len(members)
                        for feature in range(n_features)
                    ]
                )
            else:
                new_centroids.append(centroids[cluster].copy())

        shift = max(
            math.sqrt(squared_distance(old, new))
            for old, new in zip(centroids, new_centroids)
        )
        centroids = new_centroids
        updated_labels = [
            min(
                range(n_clusters),
                key=lambda cluster: squared_distance(point, centroids[cluster]),
            )
            for point in points
        ]
        inertia = sum(
            squared_distance(point, centroids[label])
            for point, label in zip(points, updated_labels)
        )
        trace.append(
            {
                "iteration": iteration,
                "points": [point.copy() for point in points],
                "labels": updated_labels,
                "centroids": [centroid.copy() for centroid in centroids],
                "inertia": inertia,
                "description": f"Update cluster assignments and centroids (inertia {inertia:.3g})",
            }
        )
        if shift <= tolerance and updated_labels == labels:
            break
        labels = updated_labels

    return trace
