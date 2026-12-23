import json
import random

import altair as alt
import streamlit as st

from algorithms import (
    BayesianNetwork,
    alphaBetaPruning,
    bellmanFord,
    beliefStateUpdate,
    binaryGCDAlgorithm,
    dijikstra,
    geneticAlgorithm,
    gradientDescent,
    kNearestNeighbors,
    LightGBM,
    localBeamSearch,
    miniMaxAlgorithm,
    expectimax,
    simulatedAnnealing,
    trainDecisionTreeClassifier,
)
from visualization import (
    ARRAY_SEARCH_ALGORITHMS,
    GRAPH_ALGORITHMS,
    SEARCH_ALGORITHMS,
    belief_state_chart,
    decision_tree_impurity_details,
    bayesian_network_source,
    decision_tree_source,
    hill_climb_trace,
    kmeans_trace,
    minimum_spanning_tree,
    minimum_spanning_tree_source,
    prim_minimum_spanning_tree,
    minimax_tree_source,
    expectimax_tree_source,
    neural_network_source,
    parse_graph,
    get_algorithm_complexity,
    search_array,
    search_graph,
    sorting_trace,
)


DEFAULT_GRAPH = {
    "A": {"B": 2, "C": 4},
    "B": {"A": 2, "D": 5, "E": 1},
    "C": {"A": 4, "F": 3},
    "D": {"B": 5, "G": 2},
    "E": {"B": 1, "G": 4},
    "F": {"C": 3, "G": 1},
    "G": {"D": 2, "E": 4, "F": 1},
}
DEFAULT_HEURISTIC = {"A": 6, "B": 4, "C": 3, "D": 2, "E": 3, "F": 1, "G": 0}
SORTING_ALGORITHMS = (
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
)


class _IntegerState:
    def __init__(self, value, minimum=-10, maximum=10):
        self.value = value
        self.minimum = minimum
        self.maximum = maximum

    def get_neighbors(self):
        return [
            _IntegerState(value, self.minimum, self.maximum)
            for value in (self.value - 1, self.value + 1)
            if self.minimum <= value <= self.maximum
        ]


class _GameState:
    def __init__(self, score=None, children=None):
        self.score = score
        self.children = children or []

    def get_children(self):
        return self.children


def show_complexity(algorithm):
    time_complexity, space_complexity = get_algorithm_complexity(algorithm)
    st.caption(
        f"**Time complexity:** `{time_complexity}`  \n"
        f"**Space complexity:** `{space_complexity}`"
    )


def graphviz_source(graph, start, goal, order, path):
    visited = set(order)
    path_nodes = set(path or [])
    path_edges = set(zip(path or [], (path or [])[1:]))
    lines = [
        "digraph Search {",
        "  graph [rankdir=LR, bgcolor=\"transparent\"];",
        "  node [style=filled, fontname=\"Helvetica\"];",
        "  edge [fontname=\"Helvetica\", color=\"#a0aec0\"];",
    ]
    for node in graph:
        color = "#f6ad55" if node in path_nodes else "#90cdf4" if node in visited else "#e2e8f0"
        if node == start:
            color = "#68d391"
        if node == goal:
            color = "#fc8181" if node not in path_nodes else "#68d391"
        lines.append(f"  {json.dumps(node)} [label={json.dumps(node)}, fillcolor=\"{color}\"];")
    for node, neighbors in graph.items():
        for neighbor, cost in neighbors.items():
            edge_color = "#38a169" if (node, neighbor) in path_edges else "#a0aec0"
            penwidth = "3" if (node, neighbor) in path_edges else "1"
            lines.append(
                f"  {json.dumps(node)} -> {json.dumps(neighbor)} "
                f"[label={json.dumps(str(cost))}, color=\"{edge_color}\", penwidth=\"{penwidth}\"];"
            )
    lines.append("}")
    return "\n".join(lines)


def bellman_ford_graphviz_source(node_names, edges, source, target, trace_step=None):
    active_edge = None
    distances = {node: None for node in node_names}
    predecessors = {node: None for node in node_names}
    if trace_step is not None:
        for index, node in enumerate(node_names):
            distance = trace_step["distances"][index]
            if distance != float("inf"):
                distances[node] = distance
            predecessor = trace_step["predecessors"][index]
            if predecessor is not None:
                predecessors[node] = node_names[predecessor]
        active_edge = (
            node_names[trace_step["source"]],
            node_names[trace_step["destination"]],
        )

    path_nodes = set()
    if target in node_names and predecessors[target] is not None:
        current = target
        visited = set()
        while current is not None and current not in visited:
            path_nodes.add(current)
            visited.add(current)
            current = predecessors[current]
        path_nodes.add(source)

    lines = [
        "digraph BellmanFord {",
        '  graph [rankdir=LR, bgcolor="transparent"];',
        '  node [shape=circle, style="filled", fontname="Helvetica"];',
        '  edge [fontname="Helvetica", color="#a0aec0"];',
    ]
    for node in node_names:
        fill = "#e2e8f0"
        if node == source:
            fill = "#68d391"
        if node == target:
            fill = "#fc8181"
        if node in path_nodes:
            fill = "#f6ad55"
        distance_label = "∞" if distances[node] is None else str(distances[node])
        lines.append(
            f"  {json.dumps(node)} "
            f"[label={json.dumps(node + '\\n' + distance_label)}, fillcolor=\"{fill}\"];"
        )
    for u, v, weight in edges:
        color = "#a0aec0"
        penwidth = "1"
        if (u, v) == active_edge:
            color = "#38a169"
            penwidth = "3"
        if u in path_nodes and predecessors.get(v) == u:
            color = "#dd6b20"
            penwidth = "3"
        lines.append(
            f"  {json.dumps(u)} -> {json.dumps(v)} "
            f"[label={json.dumps(str(weight))}, color=\"{color}\", penwidth=\"{penwidth}\"];"
        )
    lines.append("}")
    return "\n".join(lines)


st.set_page_config(page_title="Algorithm Explorer", page_icon="🔎", layout="wide")
st.title("Algorithm Explorer")
st.caption("Explore graph search, sorting, local optimization, and a TensorFlow neural network.")

search_tab, array_search_tab, sorting_tab, algorithms_tab, optimization_tab, more_algorithms_tab, tensorflow_tab = st.tabs(
    [
        "Graph search",
        "Array search",
        "Sorting",
        "Numeric algorithms",
        "Hill climbing",
        "More algorithms",
        "TensorFlow",
    ]
)

with search_tab:
    st.subheader("Visualize graph searches and minimum spanning trees")
    with st.sidebar:
        st.header("Graph search")
        graph_text = st.text_area(
            "Graph (JSON)",
            value=json.dumps(DEFAULT_GRAPH, indent=2),
            height=280,
            help="Each node maps to neighboring nodes and non-negative edge costs. Minimum spanning trees require matching costs in both directions.",
        )

    try:
        weighted_graph = parse_graph(graph_text)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    nodes = list(weighted_graph)
    default_algorithm = GRAPH_ALGORITHMS.index("A* search")
    with st.form("search-controls"):
        algorithm = st.selectbox("Graph algorithm", GRAPH_ALGORITHMS, index=default_algorithm)
        show_complexity(algorithm)
        start = goal = None
        if algorithm in SEARCH_ALGORITHMS:
            first, second = st.columns(2)
            start = first.selectbox("Start node", nodes)
            goal = second.selectbox("Goal node", nodes, index=len(nodes) - 1)
            max_depth = st.number_input("Maximum depth (limited searches)", min_value=0, max_value=100, value=10)
        elif algorithm == "Prim's algorithm":
            start = st.selectbox("Starting node", nodes)

        heuristic = None
        if algorithm in {
            "Greedy best-first search",
            "A* search",
            "Iterative deepening A* search",
        }:
            initial_heuristic = {node: DEFAULT_HEURISTIC.get(node, 0) for node in nodes}
            heuristic_text = st.text_area(
                "Heuristic values (JSON)",
                value=json.dumps(initial_heuristic, indent=2),
                help="Provide a finite, non-negative value for every node.",
            )
        else:
            heuristic_text = ""
        submitted = st.form_submit_button("Run search", type="primary")

    if submitted:
        try:
            if algorithm == "Kruskal's algorithm":
                result = minimum_spanning_tree(weighted_graph)
                st.session_state["mst_result"] = result
                st.session_state["mst_graph"] = weighted_graph
                st.session_state["mst_algorithm"] = algorithm
                st.session_state["mst_start"] = None
                st.session_state.pop("mst_trace", None)
                st.session_state.pop("search_settings", None)
            elif algorithm == "Prim's algorithm":
                trace = []
                result = prim_minimum_spanning_tree(weighted_graph, start, trace=trace)
                st.session_state["mst_result"] = result
                st.session_state["mst_graph"] = weighted_graph
                st.session_state["mst_algorithm"] = algorithm
                st.session_state["mst_start"] = start
                st.session_state["mst_trace"] = trace
                st.session_state.pop("search_settings", None)
            else:
                heuristic = json.loads(heuristic_text) if heuristic_text else None
                result = search_graph(
                    weighted_graph,
                    start,
                    goal,
                    algorithm,
                    heuristic=heuristic,
                    max_depth=int(max_depth),
                )
                st.session_state["search_result"] = result
                st.session_state["search_settings"] = (algorithm, start, goal, weighted_graph)
                st.session_state.pop("mst_graph", None)
                st.session_state.pop("mst_result", None)
                st.session_state.pop("mst_algorithm", None)
                st.session_state.pop("mst_start", None)
                st.session_state.pop("mst_trace", None)
        except (json.JSONDecodeError, ValueError) as error:
            st.error(f"Could not run graph algorithm: {error}")

    saved_settings = st.session_state.get("search_settings")
    if algorithm in {"Kruskal's algorithm", "Prim's algorithm"}:
        if (
            st.session_state.get("mst_graph") == weighted_graph
            and st.session_state.get("mst_algorithm") == algorithm
            and st.session_state.get("mst_start") == start
        ):
            result = st.session_state["mst_result"]
            trace = st.session_state.get("mst_trace", [])
            current_step = None
            if algorithm == "Prim's algorithm":
                step_index = st.slider(
                    "Prim's algorithm step",
                    min_value=0,
                    max_value=len(trace) - 1,
                    value=len(trace) - 1,
                    format="%d",
                )
                current_step = trace[step_index]
                tree_edges = current_step["selected_edges"]
                visited_nodes = current_step["visited"]
            else:
                tree_edges = result["edges"]
                visited_nodes = None

            first, second, third = st.columns(3)
            first.metric("Edges in tree", len(tree_edges))
            second.metric(
                "Total weight",
                current_step["total_weight"] if current_step else result["total_weight"],
            )
            third.metric(
                "Nodes visited",
                len(visited_nodes) if visited_nodes is not None else len(weighted_graph),
            )
            st.graphviz_chart(
                minimum_spanning_tree_source(weighted_graph, tree_edges, visited_nodes),
                width="stretch",
            )
            if current_step:
                st.caption(
                    f"Step {current_step['step']}: start at {start} and repeatedly add "
                    "the lowest-weight edge connecting a visited node to an unvisited node."
                )
            st.write(
                "**Selected edges:**",
                ", ".join(
                    f"{source} — {destination} ({weight})"
                    for source, destination, weight in tree_edges
                ) or "No edges needed for a single-node graph.",
            )
            if algorithm == "Kruskal's algorithm":
                st.caption("Green edges are included in the minimum spanning tree.")
        elif st.session_state.get("mst_graph") is not None:
            st.info("The graph or algorithm settings have changed. Run the algorithm again to refresh the visualization.")
        else:
            st.info("Choose a graph algorithm and run it to see the visualization.")
    elif saved_settings and saved_settings[3] == weighted_graph:
        algorithm, start, goal, _ = saved_settings
        result = st.session_state["search_result"]
        first, second, third = st.columns(3)
        first.metric("Nodes expanded", result["expanded"])
        second.metric("Path cost", result["cost"] if result["cost"] is not None else "No path")
        third.metric("Path length", len(result["path"]) if result["path"] else 0)
        st.graphviz_chart(
            graphviz_source(
                weighted_graph, start, goal, result["order"], result["path"]
            ),
            width="stretch",
        )
        st.write("**Expansion order:**", " → ".join(result["order"]) or "No nodes expanded")
        st.write(
            "**Path:**",
            " → ".join(result["path"]) if result["path"] else "No path found within the search limits.",
        )
        if result["path"]:
            st.write("**How path cost is calculated**")
            st.caption(
                "Start at 0, then add each traversed edge cost to the previous cumulative cost."
            )
            path_cost_rows = [
                {
                    "Step": 0,
                    "From": "—",
                    "To": result["path"][0],
                    "Edge cost": "—",
                    "Calculation": "0 (starting cost)",
                    "Cumulative cost": 0,
                }
            ]
            cumulative_cost = 0
            for step_number, (source, destination) in enumerate(
                zip(result["path"], result["path"][1:]), start=1
            ):
                edge_cost = weighted_graph[source][destination]
                next_cost = cumulative_cost + edge_cost
                path_cost_rows.append(
                    {
                        "Step": step_number,
                        "From": source,
                        "To": destination,
                        "Edge cost": edge_cost,
                        "Calculation": f"{cumulative_cost} + {edge_cost} = {next_cost}",
                        "Cumulative cost": next_cost,
                    }
                )
                cumulative_cost = next_cost
            st.dataframe(path_cost_rows, hide_index=True, use_container_width=True)
        st.caption(
            "Green marks the start, red the goal, blue expanded nodes, orange route nodes, "
            "and green edges the final route."
        )
    elif saved_settings:
        st.info("The graph has changed. Run the search again to refresh the visualization.")
    else:
        st.info("Choose a graph algorithm and run it to see the visualization.")

with array_search_tab:
    st.subheader("Find a value in a sequence")
    with st.form("array-search-controls"):
        first, second, third = st.columns(3)
        array_search_algorithm = first.selectbox("Search method", ARRAY_SEARCH_ALGORITHMS)
        array_text = second.text_input("Numbers (comma-separated)", "8, 3, 5, 1, 9, 2")
        target_text = third.text_input("Target", "5")
        submitted_array_search = st.form_submit_button("Search", type="primary")
    show_complexity(array_search_algorithm)

    if submitted_array_search:
        try:
            values = [int(value.strip()) for value in array_text.split(",") if value.strip()]
            target = int(target_text.strip())
            search_trace = []
            index = search_array(
                values, target, array_search_algorithm, trace=search_trace
            )
            st.session_state["array_search_result"] = {
                "values": values,
                "target": target,
                "index": index,
                "algorithm": array_search_algorithm,
                "trace": search_trace,
            }
        except ValueError as error:
            st.error(f"Could not run search: {error}")

    array_result = st.session_state.get("array_search_result")
    if array_result:
        if array_result["index"] >= 0:
            st.success(f"Found {array_result['target']} at index {array_result['index']}.")
        else:
            st.info(f"{array_result['target']} was not found.")
        if array_result["algorithm"] == "Binary search":
            st.write("**Binary search steps**")
            st.caption(
                "At each step, compare the target with the midpoint and keep only the half "
                "that could still contain the target."
            )
            st.dataframe(
                array_result["trace"],
                hide_index=True,
                use_container_width=True,
            )
            probe_steps = {
                step["Midpoint index"]: step["Step"]
                for step in array_result["trace"]
            }
            array_rows = [
                {
                    "Index": index,
                    "Value": value,
                    "Probe step": probe_steps.get(index, "Not probed"),
                    "Match": value == array_result["target"],
                }
                for index, value in enumerate(array_result["values"])
            ]
        else:
            array_rows = [
                {"Index": index, "Value": value, "Match": value == array_result["target"]}
                for index, value in enumerate(array_result["values"])
            ]
        st.dataframe(
            array_rows,
            hide_index=True,
            use_container_width=True,
        )
        if array_result["algorithm"] != "Linear search":
            st.caption("Binary, ternary, and Fibonacci search require ascending input.")
    else:
        st.info("Choose a search method, enter a sequence and target, then run the search.")

with sorting_tab:
    st.subheader("Watch a sorting algorithm transform a sequence")
    with st.form("sorting-controls"):
        algorithm = st.selectbox("Sorting method", SORTING_ALGORITHMS)
        numbers_text = st.text_input("Numbers (comma-separated)", "8, 3, 5, 1, 9, 2")
        submitted_sort = st.form_submit_button("Create sorting trace", type="primary")
    show_complexity(algorithm)

    if submitted_sort:
        try:
            values = [int(value.strip()) for value in numbers_text.split(",") if value.strip()]
            if len(values) > 50:
                raise ValueError("Use 50 numbers or fewer so each sorting step remains readable.")
            st.session_state["sorting_trace"] = sorting_trace(values, algorithm)
        except ValueError as error:
            st.error(f"Could not create sorting trace: {error}")

    steps = st.session_state.get("sorting_trace")
    if steps:
        step_number = st.slider("Step", 0, len(steps) - 1, len(steps) - 1)
        step = steps[step_number]
        st.caption(f"Step {step_number + 1} of {len(steps)} — {step['description']}")
        st.bar_chart(step["values"], height=320)
        st.write("**Sorted result:**", steps[-1]["values"])
    else:
        st.info("Enter a sequence and create a trace to inspect each sorting step.")

with algorithms_tab:
    st.subheader("Numeric algorithm demos")
    gcd_tab, gradient_tab = st.tabs(["Binary GCD", "Gradient descent"])
    with gcd_tab:
        st.write("Compute the greatest common divisor using Stein's binary GCD algorithm.")
        show_complexity("Binary GCD")
        first, second = st.columns(2)
        gcd_a = first.number_input("First integer", value=48, step=1, key="gcd_a")
        gcd_b = second.number_input("Second integer", value=18, step=1, key="gcd_b")
        if st.button("Calculate GCD", type="primary"):
            result = binaryGCDAlgorithm(int(gcd_a), int(gcd_b))
            st.metric("Greatest common divisor", result)

    with gradient_tab:
        st.write("Minimize `f(x) = (x - 3)²` with gradient `2(x - 3)`.")
        show_complexity("Gradient descent")
        initial_point = st.number_input("Starting point", value=-8.0, key="gradient_start")
        learning_rate = st.slider("Learning rate", 0.01, 0.5, 0.1, key="gradient_rate")
        iterations = st.slider("Iterations", 1, 100, 25, key="gradient_iterations")
        if st.button("Run gradient descent", type="primary"):
            descent_path = []
            point = gradientDescent(
                lambda position: 2 * (position - 3),
                initial_point,
                learning_rate,
                iterations,
                trace=descent_path,
            )
            st.session_state["gradient_descent_result"] = {
                "path": descent_path,
                "final_position": point,
                "learning_rate": learning_rate,
            }

        descent_result = st.session_state.get("gradient_descent_result")
        if descent_result:
            descent_path = descent_result["path"]
            point = descent_result["final_position"]
            st.metric("Final position", f"{point:.6f}")
            st.metric("Objective value", f"{(point - 3) ** 2:.6f}")

            lower = min(-10.0, min(descent_path) - 1)
            upper = max(10.0, max(descent_path) + 1)
            objective_curve = [
                {
                    "position": lower + (upper - lower) * index / 100,
                    "objective": (lower + (upper - lower) * index / 100 - 3) ** 2,
                }
                for index in range(101)
            ]
            descent_steps = [
                {
                    "iteration": index,
                    "position": position,
                    "objective": (position - 3) ** 2,
                }
                for index, position in enumerate(descent_path)
            ]
            curve = alt.Chart(alt.Data(values=objective_curve)).mark_line(
                color="#9a9a9a",
                strokeWidth=2,
            ).encode(
                x=alt.X("position:Q", title="Position x"),
                y=alt.Y("objective:Q", title="Objective f(x)"),
            )
            steps = alt.Chart(alt.Data(values=descent_steps)).mark_line(
                color="#cc3347",
                point=True,
            ).encode(
                x="position:Q",
                y="objective:Q",
                order="iteration:Q",
                tooltip=[
                    alt.Tooltip("iteration:Q", title="Iteration"),
                    alt.Tooltip("position:Q", title="Position", format=".6f"),
                    alt.Tooltip("objective:Q", title="Objective", format=".6f"),
                ],
            )
            st.caption(
                f"Optimization path with learning rate {descent_result['learning_rate']:.2f}; "
                "hover over a point to inspect each iteration."
            )
            st.altair_chart(curve + steps, use_container_width=True)

with optimization_tab:
    st.subheader("Hill climbing on a simple objective")
    st.write("The search maximizes `f(x) = -(x - 3)² + 9` by moving to a better neighboring integer.")
    show_complexity("Hill climbing")
    initial = st.slider("Starting position", -10, 10, -8)
    if st.button("Run hill climbing", type="primary"):
        st.session_state["hill_climb_path"] = hill_climb_trace(initial)

    path = st.session_state.get("hill_climb_path")
    if path:
        st.write("**Visited positions:**", " → ".join(map(str, path)))
        st.line_chart(
            {"Objective score": [-(point - 3) ** 2 + 9 for point in path]},
            height=280,
        )
        st.success(f"Stopped at x = {path[-1]} with score {-(path[-1] - 3) ** 2 + 9}.")

with more_algorithms_tab:
    st.subheader("Explore additional algorithms")
    bellman_tab, dijkstra_tab, annealing_tab, game_search_tab, expectimax_tab, knn_tab, decision_tree_tab, kmeans_tab, lightgbm_tab, genetic_tab, beam_tab, belief_tab, bayesian_tab = st.tabs(
        [
            "Bellman-Ford",
            "Dijkstra",
            "Simulated annealing",
            "Minimax",
            "Expectimax",
            "Nearest neighbors",
            "Decision tree",
            "K-means",
            "LightGBM",
            "Genetic algorithm",
            "Local beam search",
            "Belief state",
            "Bayesian network",
        ]
    )

    with bellman_tab:
        st.write("Find shortest paths from a source, including graphs with negative edge weights.")
        show_complexity("Bellman-Ford")
        with st.form("bellman-ford-controls"):
            bellman_nodes_text = st.text_input(
                "Node names",
                value="A,B,C,D,E",
                help="Enter comma-separated node names.",
            )
            bellman_edges_text = st.text_area(
                "Edges (source, destination, weight)",
                value="A,B,4\nA,C,5\nB,C,-2\nC,D,3\nD,B,1\nD,E,2",
                height=180,
                help="Use one directed edge per line. Negative weights are supported.",
            )
            node_names = [name.strip() for name in bellman_nodes_text.split(",") if name.strip()]
            if node_names:
                bellman_source = st.selectbox("Source node", node_names, key="bellman_source")
            else:
                bellman_source = None
            bellman_submitted = st.form_submit_button("Run Bellman-Ford", type="primary")

        if bellman_submitted:
            try:
                if not bellman_nodes_text.strip():
                    raise ValueError("Enter at least one node.")
                if len(set(node_names)) != len(node_names):
                    raise ValueError("Node names must be unique.")

                bellman_edges = []
                for line_number, line in enumerate(bellman_edges_text.splitlines(), start=1):
                    if not line.strip():
                        continue
                    fields = [field.strip() for field in line.split(",")]
                    if len(fields) != 3:
                        raise ValueError(f"Edge row {line_number} must contain source, destination, and weight.")
                    u, v, weight_text = fields
                    if u not in node_names or v not in node_names:
                        raise ValueError(f"Edge row {line_number} contains an undefined node.")
                    try:
                        weight = float(weight_text)
                    except ValueError as error:
                        raise ValueError(f"Edge row {line_number} must have a numeric weight.") from error
                    bellman_edges.append((node_names.index(u), node_names.index(v), weight))

                bellman_trace = []
                bellman_distances = bellmanFord(
                    len(node_names),
                    bellman_edges,
                    node_names.index(bellman_source),
                    trace=bellman_trace,
                )
                bellman_result = {
                    "nodes": node_names,
                    "edges": [
                        (node_names[u], node_names[v], weight)
                        for u, v, weight in bellman_edges
                    ],
                    "source": bellman_source,
                    "distances": bellman_distances,
                    "trace": bellman_trace,
                }
                st.session_state["bellman_ford_result"] = bellman_result
            except ValueError as error:
                st.error(f"Could not run Bellman-Ford: {error}")

        bellman_result = st.session_state.get("bellman_ford_result")
        if bellman_result:
            trace = bellman_result["trace"]
            target = st.selectbox(
                "Destination to trace",
                bellman_result["nodes"],
                index=len(bellman_result["nodes"]) - 1,
                key="bellman_target",
            )
            step_index = st.slider(
                "Relaxation step",
                0,
                len(trace) - 1,
                len(trace) - 1,
                key="bellman_step",
            )
            step = trace[step_index]
            u = bellman_result["nodes"][step["source"]]
            v = bellman_result["nodes"][step["destination"]]
            first, second, third = st.columns(3)
            first.metric("Iteration", step["iteration"])
            second.metric("Edge", f"{u} → {v}")
            third.metric("Weight", step["weight"])

            st.graphviz_chart(
                bellman_ford_graphviz_source(
                    bellman_result["nodes"],
                    bellman_result["edges"],
                    bellman_result["source"],
                    target,
                    step,
                ),
                width="stretch",
            )

            action = "Updated" if step["updated"] else "Not updated"
            candidate = "∞" if step["candidate"] == float("inf") else step["candidate"]
            st.caption(
                f"Step {step_index + 1} of {len(trace)} — {u} → {v}: "
                f"candidate {candidate}, destination distance {step['distance_after']}. {action}."
            )

            st.write("**Shortest distances**")
            st.dataframe(
                [
                    {
                        "Node": node,
                        "Distance": (
                            "∞"
                            if bellman_result["distances"][index] == float("inf")
                            else bellman_result["distances"][index]
                        ),
                    }
                    for index, node in enumerate(bellman_result["nodes"])
                ],
                hide_index=True,
                use_container_width=True,
            )

            final_predecessors = step["predecessors"] if step_index == len(trace) - 1 else trace[-1]["predecessors"]
            path = []
            current = bellman_result["nodes"].index(target)
            visited = set()
            while current is not None and current not in visited:
                visited.add(current)
                path.append(bellman_result["nodes"][current])
                current = final_predecessors[current]
            path.reverse()
            if path and path[0] == bellman_result["source"]:
                st.write("**Shortest path:**", " → ".join(path))
            elif target == bellman_result["source"]:
                st.write("**Shortest path:**", bellman_result["source"])
            else:
                st.write("**Shortest path:**", "No path found")
        else:
            st.info("Enter directed edges and run Bellman-Ford to visualize relaxations.")

    with dijkstra_tab:
        st.write("Find the shortest distance from a start node using the weighted graph above.")
        show_complexity("Dijkstra")
        dijkstra_start = st.selectbox("Start node", list(weighted_graph), key="dijkstra_start")
        if st.button("Run Dijkstra", type="primary"):
            distances = dict(dijikstra(weighted_graph, dijkstra_start))
            st.session_state["dijkstra_result"] = [
                {
                    "Node": node,
                    "Distance": distances.get(node, "Unreachable"),
                }
                for node in weighted_graph
            ]
        if "dijkstra_result" in st.session_state:
            st.dataframe(st.session_state["dijkstra_result"], hide_index=True, use_container_width=True)

    with annealing_tab:
        st.write(
            "Maximize `f(x) = -(x - 3)² + 9`. Unlike hill climbing, simulated annealing "
            "can accept a worse move while the temperature is high."
        )
        show_complexity("Simulated annealing")
        annealing_start = st.slider("Starting position", -10, 10, -8, key="annealing_start")
        first, second = st.columns(2)
        temperature = first.slider("Initial temperature", 2, 100, 25, key="annealing_temperature")
        cooling_rate = second.slider("Cooling rate", 0.80, 0.99, 0.90, key="annealing_cooling")
        if st.button("Run simulated annealing", type="primary"):
            objective = lambda state: -(state.value - 3) ** 2 + 9
            annealing_trace = []
            final_state = simulatedAnnealing(
                _IntegerState(annealing_start),
                objective,
                temperature,
                cooling_rate,
                trace=annealing_trace,
            )
            st.session_state["annealing_result"] = {
                "position": final_state.value,
                "score": objective(final_state),
                "trace": annealing_trace,
            }
        annealing_result = st.session_state.get("annealing_result")
        if annealing_result:
            first, second = st.columns(2)
            first.metric("Final accepted position", annealing_result["position"])
            second.metric("Objective score", annealing_result["score"])
            st.caption("The final state may differ between runs because moves are sampled randomly.")
            trace = annealing_result["trace"]
            step_number = st.slider(
                "Annealing step",
                0,
                len(trace) - 1,
                len(trace) - 1,
                key="annealing_trace_step",
            )
            step = trace[step_number]
            if step["candidate_state"] is None:
                st.caption(
                    f"Step 1 of {len(trace)} — starting at x = {step['result_state'].value} "
                    f"with score {step['result_score']}."
                )
            else:
                decision = "accepted" if step["accepted"] else "rejected"
                st.caption(
                    f"Step {step_number + 1} of {len(trace)} — proposed "
                    f"x = {step['candidate_state'].value} (score {step['candidate_score']}) "
                    f"at temperature {step['temperature']:.2f}; {decision}."
                )
            visible_steps = trace[:step_number + 1]
            st.dataframe(
                [
                    {
                        "Step": index + 1,
                        "Temperature": item["temperature"],
                        "Current x": item["current_state"].value,
                        "Proposed x": (
                            item["candidate_state"].value
                            if item["candidate_state"] is not None
                            else None
                        ),
                        "Proposed score": item["candidate_score"],
                        "Decision": (
                            "Start"
                            if item["accepted"] is None
                            else "Accepted" if item["accepted"] else "Rejected"
                        ),
                        "Resulting x": item["result_state"].value,
                        "Resulting score": item["result_score"],
                    }
                    for index, item in enumerate(visible_steps)
                ],
                hide_index=True,
                use_container_width=True,
            )
            st.line_chart(
                {"Objective score": [item["result_score"] for item in visible_steps]},
                height=240,
            )

    with game_search_tab:
        st.write("Set eight terminal scores for a three-ply binary game tree.")
        show_complexity("Minimax")
        show_complexity("Alpha-beta pruning")
        default_scores = [3, 5, 2, 9, 12, 5, 23, 7]
        score_columns = st.columns(4)
        leaf_scores = [
            column.number_input(
                f"Leaf {index + 1}",
                value=score,
                step=1,
                key=f"minimax_leaf_{index}",
            )
            for index, (column, score) in enumerate(zip(score_columns * 2, default_scores))
        ]
        if st.button("Compare minimax methods", type="primary"):
            def build_tree(scores):
                if len(scores) == 1:
                    return _GameState(score=scores[0])
                midpoint = len(scores) // 2
                return _GameState(
                    children=[build_tree(scores[:midpoint]), build_tree(scores[midpoint:])]
                )

            def evaluate(state):
                return state.score

            tree = build_tree(leaf_scores)
            minimax_trace = []
            minimax_score = miniMaxAlgorithm(tree, 3, True, evaluate, trace=minimax_trace)
            st.session_state["alphabeta_trace"] = []
            pruned_score = alphaBetaPruning(
                tree,
                3,
                float("-inf"),
                float("inf"),
                True,
                evaluate,
                trace=st.session_state["alphabeta_trace"],
            )
            st.session_state["game_search_result"] = (minimax_score, pruned_score)
            st.session_state["minimax_trace"] = minimax_trace
        game_search_result = st.session_state.get("game_search_result")
        if game_search_result:
            alpha_trace = st.session_state.get("alphabeta_trace", [])
            pruned_count = sum(step.get("pruned", 0) for step in alpha_trace)
            first, second, third = st.columns(3)
            first.metric("Minimax score", game_search_result[0])
            second.metric("Alpha-beta score", game_search_result[1])
            third.metric("Branches skipped", pruned_count)
            st.caption("Both methods return the same optimal score; alpha-beta skips branches that cannot affect the result.")

            if alpha_trace:
                cutoff_steps = [
                    step
                    for step in alpha_trace
                    if step["event"] in {"Alpha cut-off", "Beta cut-off"}
                ]
                if cutoff_steps:
                    st.write(
                        "**Alpha-beta pruning:** "
                        + ", ".join(
                            f"{step['event']} at depth {step['depth']} "
                            f"(skipped {step['pruned']} branches)"
                            for step in cutoff_steps
                        )
                    )
            st.subheader("Game tree")
            st.graphviz_chart(
                minimax_tree_source(
                    leaf_scores,
                    minimax_trace=st.session_state["minimax_trace"],
                    alpha_beta_trace=alpha_trace,
                ),
                width="stretch",
            )
            trace = st.session_state["minimax_trace"]
            step_number = st.slider(
                "Minimax step",
                0,
                len(trace) - 1,
                len(trace) - 1,
                key="minimax_trace_step",
            )
            step = trace[step_number]

            def format_node_path(node_path):
                if not node_path:
                    return "Root"
                return "Root → " + " → ".join(
                    "Left" if child_index == 0 else "Right"
                    for child_index in node_path
                )

            st.caption(
                f"Step {step_number + 1} of {len(trace)} — {step['event']} at "
                f"{format_node_path(step['node_path'])}: score {step['score']}."
            )
            st.dataframe(
                [
                    {
                        "Step": index + 1,
                        "Node": format_node_path(item["node_path"]),
                        "Depth": item["depth"],
                        "Turn": item["player"],
                        "Action": item["event"],
                        "Score": item["score"],
                    }
                    for index, item in enumerate(trace[:step_number + 1])
                ],
                hide_index=True,
                use_container_width=True,
            )

    with expectimax_tab:
        st.write("Compare chance-outcome expectations with the maximizing move in a binary game tree.")
        show_complexity("Expectimax")
        chance_left = st.slider("Left outcome probability", 0.05, 0.95, 0.50, 0.05)
        with st.form("expectimax-controls"):
            left_score = st.number_input("Left branch leaf 1", value=2, step=1)
            left_score_2 = st.number_input("Left branch leaf 2", value=6, step=1)
            right_score = st.number_input("Right branch leaf 1", value=8, step=1)
            right_score_2 = st.number_input("Right branch leaf 2", value=4, step=1)
            submitted = st.form_submit_button("Run expectimax", type="primary")
        if submitted:
            tree = _GameState(
                children=[
                    _GameState(children=[_GameState(score=left_score), _GameState(score=left_score_2)]),
                    _GameState(children=[_GameState(score=right_score), _GameState(score=right_score_2)]),
                ]
            )
            trace = []
            score = expectimax(
                tree,
                3,
                True,
                lambda state: state.score,
                chance_probabilities=[chance_left, 1 - chance_left],
                trace=trace,
            )
            leaf_scores = [left_score, left_score_2, right_score, right_score_2]
            st.session_state["expectimax_result"] = {
                "score": score,
                "trace": trace,
                "leaf_scores": leaf_scores,
                "probabilities": [chance_left, 1 - chance_left],
            }
        expectimax_result = st.session_state.get("expectimax_result")
        if expectimax_result:
            score = expectimax_result["score"]
            trace = expectimax_result["trace"]
            st.metric("Expectimax score", f"{score:.3f}")
            st.caption("Each chance branch is averaged over its outcome probabilities, then the root chooses the larger expected value.")
            st.subheader("Expectimax game tree")
            st.graphviz_chart(
                expectimax_tree_source(
                    expectimax_result["leaf_scores"],
                    expectimax_result["probabilities"],
                    trace,
                ),
                width="stretch",
            )
            step_number = st.slider(
                "Expectimax step",
                0,
                len(trace) - 1,
                len(trace) - 1,
                key="expectimax_trace_step",
            )
            step = trace[step_number]
            node_name = "Root" if not step["node_path"] else "Root → " + " → ".join(
                "Left" if child_index == 0 else "Right"
                for child_index in step["node_path"]
            )
            st.caption(
                f"Step {step_number + 1} of {len(trace)} — "
                f"{step['event']} at {node_name}: score {step['score']:g}."
            )
            st.dataframe(
                [
                    {
                        "Node": "Root" if not item["node_path"] else "Root → " + " → ".join(
                            "Left" if child_index == 0 else "Right"
                            for child_index in item["node_path"]
                        ),
                        "Turn": item["player"],
                        "Action": item["event"],
                        "Score": item["score"],
                    }
                    for item in trace
                ],
                hide_index=True,
                use_container_width=True,
            )

    with lightgbm_tab:
        st.write("Fit a LightGBM-style gradient-boosted residual model to a simple linear dataset.")
        show_complexity("LightGBM")
        with st.form("lightgbm-controls"):
            estimators = st.slider("Estimators", 1, 100, 20)
            learning_rate = st.slider("Learning rate", 0.01, 1.0, 0.1, 0.01)
            max_depth = st.slider("Maximum depth", 1, 6, 2)
            run_lightgbm = st.form_submit_button("Run LightGBM", type="primary")
        if run_lightgbm:
            X = [[float(value)] for value in range(6)]
            y = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
            model = LightGBM(
                n_estimators=estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                num_leaves=2 ** max_depth,
            ).fit(X, y)
            predictions = model.predict(X)
            st.line_chart(
                {"Target": y, "Prediction": predictions.tolist()},
                height=280,
            )
            st.success(f"Final prediction: {predictions[-1]:.3f}")

    with decision_tree_tab:
        st.write("Train a decision tree classifier on two-dimensional labeled points.")
        show_complexity("Decision tree")
        with st.form("decision-tree-controls"):
            tree_training_text = st.text_area(
                "Training rows (x, y, label)",
                "1, 1, red\n2, 1, red\n2, 1, blue\n4, 4, blue\n5, 4, blue",
                help="Enter one point and label per line, separated by commas.",
            )
            tree_criterion = st.selectbox(
                "Split criterion",
                ["gini", "entropy"],
                format_func=str.title,
                key="decision_tree_criterion",
            )
            tree_max_depth = st.number_input(
                "Maximum tree depth",
                min_value=1,
                max_value=10,
                value=3,
                step=1,
                key="decision_tree_max_depth",
            )
            submitted_tree = st.form_submit_button("Train decision tree", type="primary")

        if submitted_tree:
            try:
                training_features = []
                training_labels = []
                for line_number, line in enumerate(tree_training_text.splitlines(), start=1):
                    if not line.strip():
                        continue
                    fields = [field.strip() for field in line.split(",")]
                    if len(fields) != 3 or not fields[2]:
                        raise ValueError(
                            f"Training row {line_number} must contain x, y, and a non-empty label."
                        )
                    try:
                        training_features.append([float(fields[0]), float(fields[1])])
                    except ValueError as error:
                        raise ValueError(
                            f"Training row {line_number} must have numeric x and y values."
                        ) from error
                    training_labels.append(fields[2])
                if not training_features:
                    raise ValueError("Enter at least one training row.")

                classifier = trainDecisionTreeClassifier(
                    training_features,
                    training_labels,
                    max_depth=int(tree_max_depth),
                    criterion=tree_criterion,
                )
                st.session_state["decision_tree_result"] = {
                    "source": decision_tree_source(classifier, ["x", "y"]),
                    "depth": classifier.get_depth(),
                    "leaves": classifier.get_n_leaves(),
                    "accuracy": classifier.score(training_features, training_labels),
                    "criterion": classifier.criterion,
                    "impurity_details": decision_tree_impurity_details(classifier),
                }
            except ValueError as error:
                st.error(f"Could not train decision tree: {error}")

        tree_result = st.session_state.get("decision_tree_result")
        if tree_result:
            first, second, third = st.columns(3)
            first.metric("Tree depth", tree_result["depth"])
            second.metric("Leaf nodes", tree_result["leaves"])
            third.metric("Training accuracy", f"{tree_result['accuracy']:.1%}")
            st.graphviz_chart(tree_result["source"], width="stretch")
            if tree_result["criterion"] == "gini":
                st.write("**Gini impurity calculations**")
                st.caption(
                    "Gini = 1 − Σ(class count ÷ samples)². "
                    "At a split, weighted child Gini is the children’s Gini weighted by their sample counts; "
                    "Gini gain = parent Gini − weighted child Gini."
                )
            else:
                st.write("**Entropy calculations**")
                st.caption(
                    "Entropy = −Σ p(class) log₂ p(class). "
                    "At a split, information gain = parent entropy − weighted child entropy."
                )
            st.dataframe(
                tree_result["impurity_details"],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("Enter labeled points and train the classifier to visualize its decision tree.")

    with kmeans_tab:
        st.write("Group two-dimensional points into clusters and inspect each centroid update.")
        show_complexity("K-means")
        with st.form("kmeans-controls"):
            kmeans_text = st.text_area(
                "Points (x, y)",
                "0, 0\n0, 1\n1, 0\n10, 10\n10, 11\n11, 10",
                help="Enter one two-dimensional point per line, separated by a comma.",
            )
            kmeans_count = st.slider("Number of clusters", 1, 6, 2, key="kmeans_cluster_count")
            submitted_kmeans = st.form_submit_button("Run K-means", type="primary")

        if submitted_kmeans:
            try:
                kmeans_points = []
                for line_number, line in enumerate(kmeans_text.splitlines(), start=1):
                    if not line.strip():
                        continue
                    fields = [field.strip() for field in line.split(",")]
                    if len(fields) != 2:
                        raise ValueError(
                            f"Point row {line_number} must contain exactly x and y."
                        )
                    try:
                        kmeans_points.append([float(fields[0]), float(fields[1])])
                    except ValueError as error:
                        raise ValueError(
                            f"Point row {line_number} must have numeric x and y values."
                        ) from error
                if not kmeans_points:
                    raise ValueError("Enter at least one point.")
                st.session_state["kmeans_result"] = kmeans_trace(
                    kmeans_points,
                    int(kmeans_count),
                )
            except ValueError as error:
                st.error(f"Could not run K-means: {error}")

        kmeans_result = st.session_state.get("kmeans_result")
        if kmeans_result:
            kmeans_step = st.slider(
                "Clustering iteration",
                0,
                len(kmeans_result) - 1,
                len(kmeans_result) - 1,
                key="kmeans_trace_step",
            )
            state = kmeans_result[kmeans_step]
            first, second = st.columns(2)
            first.metric("Iteration", state["iteration"])
            second.metric("Inertia", f"{state['inertia']:.3f}")
            st.caption(state["description"])

            chart_rows = [
                {
                    "x": point[0],
                    "y": point[1],
                    "Cluster": f"Cluster {label + 1}",
                    "Kind": "Point",
                }
                for point, label in zip(state["points"], state["labels"])
            ]
            chart_rows.extend(
                {
                    "x": centroid[0],
                    "y": centroid[1],
                    "Cluster": f"Cluster {cluster + 1}",
                    "Kind": "Centroid",
                }
                for cluster, centroid in enumerate(state["centroids"])
            )
            kmeans_chart = alt.Chart(alt.Data(values=chart_rows)).mark_point().encode(
                x=alt.X("x:Q", title="x"),
                y=alt.Y("y:Q", title="y"),
                color=alt.Color("Cluster:N"),
                shape=alt.Shape("Kind:N", legend=None),
                size=alt.Size(
                    "Kind:N",
                    scale=alt.Scale(domain=["Point", "Centroid"], range=[80, 260]),
                    legend=None,
                ),
                tooltip=["x:Q", "y:Q", "Cluster:N", "Kind:N"],
            )
            st.altair_chart(kmeans_chart, use_container_width=True)
            st.dataframe(
                [
                    {
                        "Point": index + 1,
                        "x": point[0],
                        "y": point[1],
                        "Cluster": label + 1,
                    }
                    for index, (point, label) in enumerate(
                        zip(state["points"], state["labels"])
                    )
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("Enter points and run K-means to visualize clusters and centroids.")

    with genetic_tab:
        st.write(
            "Maximize the number of 1s in a binary string. Selection, crossover, "
            "and mutation evolve a population toward the all-ones solution."
        )
        show_complexity("Genetic algorithm")
        with st.form("genetic-algorithm-controls"):
            first, second = st.columns(2)
            genome_length = first.slider("Bit-string length", 4, 64, 16, key="genome_length")
            population_size = second.slider("Population size", 4, 100, 24, key="population_size")
            first, second = st.columns(2)
            generations = first.slider("Generations", 1, 100, 30, key="genetic_generations")
            mutation_rate = second.slider(
                "Mutation rate", 0.0, 1.0, 0.1, key="genetic_mutation_rate"
            )
            submitted_genetic = st.form_submit_button("Run genetic algorithm", type="primary")

        if submitted_genetic:
            initial_population = [
                "".join(random.choices("01", k=genome_length))
                for _ in range(population_size)
            ]
            genetic_trace = []
            best_individual = geneticAlgorithm(
                initial_population,
                lambda individual: individual.count("1"),
                generations,
                mutation_rate,
                trace=genetic_trace,
            )
            st.session_state["genetic_result"] = {
                "individual": best_individual,
                "fitness": best_individual.count("1"),
                "genome_length": genome_length,
                "trace": genetic_trace,
            }

        genetic_result = st.session_state.get("genetic_result")
        if genetic_result:
            first, second = st.columns(2)
            first.metric("Best bit string", genetic_result["individual"])
            second.metric(
                "Fitness",
                f"{genetic_result['fitness']} / {genetic_result['genome_length']}",
            )
            st.line_chart(
                {
                    "Generation": [
                        step["generation"] for step in genetic_result["trace"]
                    ],
                    "Best fitness": [
                        step["best_fitness"] for step in genetic_result["trace"]
                    ],
                    "Average fitness": [
                        step["average_fitness"] for step in genetic_result["trace"]
                    ],
                },
                x="Generation",
                height=280,
            )

    with beam_tab:
        st.write(
            "Keep only the strongest K frontier states at each step to explore a broader search space "
            "without fully expanding every candidate."
        )
        show_complexity("Local beam search")
        first, second = st.columns(2)
        beam_start = first.selectbox("Start node", list(weighted_graph), key="beam_start_node")
        beam_width = second.slider("Beam width", 1, 5, 2, key="beam_width")
        if st.button("Run local beam search", type="primary"):
            beam_graph = {node: list(neighbors) for node, neighbors in weighted_graph.items()}
            beam_trace = localBeamSearch(
                beam_graph,
                beam_start,
                beam_width,
                lambda node: len(beam_graph.get(node, [])),
            )
            st.session_state["beam_result"] = beam_trace

        beam_result = st.session_state.get("beam_result")
        if beam_result:
            st.write("**Frontier order:**", " → ".join(beam_result))
            st.caption("The beam size limits how many nodes remain active after each expansion step.")
        else:
            st.info("Run a beam search to see which states remain in the active frontier.")

    with belief_tab:
        st.write(
            "Track a hidden weather state using a transition model and an observation. "
            "The chart compares the prior belief, the transition prediction, and the "
            "posterior after observing whether someone carries an umbrella."
        )
        show_complexity("Belief state")
        with st.form("belief-state-controls"):
            prior_sunny = st.slider(
                "Prior probability of sunny weather",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                key="belief_prior_sunny",
            )
            observation = st.selectbox(
                "Observation",
                ["Umbrella", "No umbrella"],
                key="belief_observation",
            )
            submitted_belief = st.form_submit_button(
                "Update belief",
                type="primary",
            )

        if submitted_belief:
            prior = {"Sunny": prior_sunny, "Rainy": 1.0 - prior_sunny}
            transition_model = {
                "Sunny": {"Sunny": 0.8, "Rainy": 0.2},
                "Rainy": {"Sunny": 0.3, "Rainy": 0.7},
            }
            umbrella_likelihood = {"Sunny": 0.1, "Rainy": 0.8}
            likelihood = (
                umbrella_likelihood
                if observation == "Umbrella"
                else {
                    state: 1.0 - probability
                    for state, probability in umbrella_likelihood.items()
                }
            )
            update_trace = []
            try:
                posterior = beliefStateUpdate(
                    prior,
                    observation,
                    transition_model.__getitem__,
                    lambda state, observed: likelihood[state],
                    trace=update_trace,
                )
                st.session_state["belief_state_result"] = {
                    "prior": prior,
                    "posterior": posterior,
                    "trace": update_trace,
                }
            except ValueError as error:
                st.error(f"Could not update belief state: {error}")

        belief_result = st.session_state.get("belief_state_result")
        if belief_result:
            update_step = belief_result["trace"][-1]
            st.altair_chart(
                belief_state_chart(belief_result["prior"], update_step),
                use_container_width=True,
            )
            first, second = st.columns(2)
            first.metric(
                "Probability of rain after observation",
                f"{belief_result['posterior']['Rainy']:.1%}",
            )
            second.metric(
                "Probability of sun after observation",
                f"{belief_result['posterior']['Sunny']:.1%}",
            )
            st.caption(
                f"Observation: {update_step['observation']}. "
                f"Evidence probability (normalizer): {update_step['normalizer']:.3f}. "
                "Sunny transitions to Sunny with probability 0.8; Rainy transitions "
                "to Sunny with probability 0.3."
            )
        else:
            st.info("Choose a prior and observation, then update the belief to see the chart.")

    with bayesian_tab:
        st.write(
            "Use exact enumeration on a discrete Bayesian network to estimate the chance of rain "
            "from observations about sprinkler use and wet grass."
        )
        show_complexity("Bayesian network")
        network = BayesianNetwork({
            "Rain": {
                "parents": (),
                "cpt": {(): {"Yes": 0.2, "No": 0.8}},
            },
            "Sprinkler": {
                "parents": ("Rain",),
                "cpt": {
                    ("Yes",): {"Yes": 0.01, "No": 0.99},
                    ("No",): {"Yes": 0.4, "No": 0.6},
                },
            },
            "Wet grass": {
                "parents": ("Rain", "Sprinkler"),
                "cpt": {
                    ("Yes", "Yes"): {"Yes": 0.99, "No": 0.01},
                    ("Yes", "No"): {"Yes": 0.8, "No": 0.2},
                    ("No", "Yes"): {"Yes": 0.9, "No": 0.1},
                    ("No", "No"): {"Yes": 0.0, "No": 1.0},
                },
            },
        })
        st.graphviz_chart(bayesian_network_source(network), width="stretch")
        cpt_rows = [
            {
                "Variable": variable,
                "Given": ", ".join(
                    f"{parent} = {value}"
                    for parent, value in zip(network.parents[variable], parent_values)
                ) or "None",
                "State": state,
                "Probability": probability,
            }
            for variable, conditional_rows in network.nodes.items()
            for parent_values, distribution in conditional_rows.items()
            for state, probability in distribution.items()
        ]
        st.caption("Conditional probability tables (CPTs)")
        st.dataframe(cpt_rows, hide_index=True, use_container_width=True)

        with st.form("bayesian-network-controls"):
            first, second = st.columns(2)
            sprinkler_evidence = first.selectbox(
                "Sprinkler observed",
                ["Any", "Yes", "No"],
                key="bayesian_sprinkler_evidence",
            )
            grass_evidence = second.selectbox(
                "Wet grass observed",
                ["Any", "Yes", "No"],
                key="bayesian_grass_evidence",
            )
            submitted_bayesian = st.form_submit_button(
                "Update rain probability",
                type="primary",
            )

        if submitted_bayesian:
            evidence = {}
            if sprinkler_evidence != "Any":
                evidence["Sprinkler"] = sprinkler_evidence
            if grass_evidence != "Any":
                evidence["Wet grass"] = grass_evidence
            try:
                st.session_state["bayesian_network_result"] = {
                    "evidence": evidence,
                    "posterior": network.query("Rain", evidence),
                }
            except ValueError as error:
                st.error(f"Could not run Bayesian network inference: {error}")

        bayesian_result = st.session_state.get("bayesian_network_result")
        if bayesian_result:
            posterior = bayesian_result["posterior"]
            st.metric("Probability of rain", f"{posterior['Yes']:.1%}")
            st.dataframe(
                [
                    {"Rain": state, "Posterior probability": probability}
                    for state, probability in posterior.items()
                ],
                hide_index=True,
                use_container_width=True,
            )
            evidence_text = ", ".join(
                f"{variable} = {value}"
                for variable, value in bayesian_result["evidence"].items()
            ) or "no evidence"
            st.caption(
                f"Evidence: {evidence_text}. The posterior is computed by summing joint "
                "probabilities over all network assignments and normalizing."
            )
        else:
            st.info("Choose evidence and update the probability to see the posterior for rain.")

    with knn_tab:
        st.write("Classify a two-dimensional point using k-nearest neighbors.")
        show_complexity("Nearest neighbors")
        with st.form("knn-controls"):
            training_text = st.text_area(
                "Training rows (x, y, label)",
                "1, 1, red\n2, 1, red\n4, 4, blue\n5, 4, blue",
                help="Enter one point and label per line, separated by commas.",
            )
            first, second, third, fourth = st.columns(4)
            query_x = first.number_input("Query x", value=3.5, key="knn_query_x")
            query_y = second.number_input("Query y", value=3.5, key="knn_query_y")
            neighbor_count = third.number_input(
                "k",
                min_value=1,
                max_value=50,
                value=3,
                step=1,
                key="knn_k",
            )
            metric = fourth.selectbox(
                "Distance metric",
                ["euclidean", "manhattan", "minkowski", "cosine", "chebyshev"],
                format_func=lambda value: {
                    "euclidean": "Euclidean",
                    "manhattan": "Manhattan",
                    "minkowski": "Minkowski",
                    "cosine": "Cosine similarity (distance)",
                    "chebyshev": "Chebyshev",
                }[value],
                key="knn_metric",
            )
            minkowski_p = 3.0
            if metric == "minkowski":
                minkowski_p = st.number_input(
                    "Minkowski p",
                    min_value=1.0,
                    value=3.0,
                    step=1.0,
                    key="knn_minkowski_p",
                )
            submitted_knn = st.form_submit_button("Classify point", type="primary")

        if submitted_knn:
            try:
                training_data = []
                for line in training_text.splitlines():
                    if not line.strip():
                        continue
                    fields = [field.strip() for field in line.split(",")]
                    if len(fields) != 3 or not fields[2]:
                        raise ValueError("Each training row must contain x, y, and a non-empty label.")
                    training_data.append(
                        ((float(fields[0]), float(fields[1])), fields[2])
                    )
                if not training_data:
                    raise ValueError("Enter at least one training row.")
                if neighbor_count > len(training_data):
                    raise ValueError("k cannot exceed the number of training rows.")
                query_point = [query_x, query_y]
                neighbor_trace = []
                st.session_state["knn_result"] = {
                    "knn": kNearestNeighbors(
                        training_data,
                        query_point,
                        int(neighbor_count),
                        trace=neighbor_trace,
                        metric=metric,
                        p=minkowski_p,
                    ),
                    "nearest": neighbor_trace[0]["label"],
                    "query": query_point,
                    "k": int(neighbor_count),
                    "metric": metric,
                    "p": minkowski_p,
                    "trace": neighbor_trace,
                }
            except ValueError as error:
                st.error(f"Could not classify point: {error}")

        knn_result = st.session_state.get("knn_result")
        if knn_result:
            knn_result = dict(knn_result)
            trace = knn_result["trace"]
            metric = knn_result.get("metric", "euclidean")
            minkowski_p = knn_result.get("p", 3.0)
            if trace and "formula" not in trace[0]:
                training_data = [
                    (item["point"], item["label"]) for item in trace
                ]
                trace = []
                kNearestNeighbors(
                    training_data,
                    knn_result["query"],
                    knn_result["k"],
                    trace=trace,
                    metric=metric,
                    p=minkowski_p,
                )
                knn_result.update(
                    {"metric": metric, "p": minkowski_p, "trace": trace}
                )
                st.session_state["knn_result"] = knn_result

            first, second = st.columns(2)
            first.metric("k-NN class", knn_result["knn"])
            second.metric("Nearest-neighbor class", knn_result["nearest"])
            st.caption(f"Query point: ({knn_result['query'][0]}, {knn_result['query'][1]})")
            step_number = st.slider(
                "Neighbor step",
                1,
                len(trace),
                len(trace),
                key="knn_trace_step",
            )
            step = trace[step_number - 1]
            st.caption(
                f"Step {step_number} of {len(trace)} — rank {step['rank']} point "
                f"({step['point'][0]}, {step['point'][1]}) with label {step['label']!r} "
                f"has distance {step['distance']:.3f} using {metric}."
            )
            st.markdown("**Distance formula**")
            st.latex(step["formula"])
            st.markdown("**Substitute the query and neighbor coordinates**")
            st.latex(step["calculation"])
            st.dataframe(
                [
                    {
                        "Rank": item["rank"],
                        "Point": f"({item['point'][0]}, {item['point'][1]})",
                        "Label": item["label"],
                        "Distance": item["distance"],
                        "k-NN vote": (
                            "Included" if item["rank"] <= knn_result["k"] else "Outside k"
                        ),
                    }
                    for item in trace[:step_number]
                ],
                hide_index=True,
                use_container_width=True,
            )

with tensorflow_tab:
    st.subheader("Train a small TensorFlow regression model")
    st.write("A compact neural network learns the curve `sin(2x) + 0.15x` from synthetic data.")
    show_complexity("TensorFlow regression")
    epochs = st.slider("Training epochs", min_value=5, max_value=100, value=25, step=5)

    if st.button("Train TensorFlow model", type="primary"):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(7)
        x = tf.linspace(-2.0, 2.0, 128)
        y = tf.sin(2 * x) + 0.15 * x
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(1,)),
                tf.keras.layers.Dense(32, activation="tanh"),
                tf.keras.layers.Dense(32, activation="tanh"),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        history = model.fit(x[:, tf.newaxis], y[:, tf.newaxis], epochs=epochs, verbose=0)
        prediction = model.predict(x[:, tf.newaxis], verbose=0).reshape(-1).tolist()
        dense_layers = [
            layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)
        ]
        activation_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[layer.output for layer in dense_layers],
        )
        network_activations = activation_model.predict(
            tf.constant([[0.0]], dtype=x.dtype),
            verbose=0,
        )
        st.session_state["tensorflow_result"] = {
            "target": y.numpy().tolist(),
            "prediction": prediction,
            "loss": history.history["loss"],
            "network": {
                "layer_sizes": [int(model.input_shape[-1])]
                + [int(layer.units) for layer in dense_layers],
                "weights": [layer.get_weights()[0].tolist() for layer in dense_layers],
                "activations": [[0.0]]
                + [layer_values[0].tolist() for layer_values in network_activations],
            },
        }

    tensorflow_result = st.session_state.get("tensorflow_result")
    if tensorflow_result:
        network = tensorflow_result.get("network")
        if network:
            st.subheader("Neural network")
            st.graphviz_chart(
                neural_network_source(
                    network["layer_sizes"],
                    network["weights"],
                    network["activations"],
                ),
                width="stretch",
            )
            st.caption(
                "Each neuron shows its activation for input x = 0. Blue connections have "
                "positive weights, red connections have negative weights, and thicker "
                "connections have larger absolute weights."
            )
        st.line_chart(
            {
                "Target": tensorflow_result["target"],
                "Model prediction": tensorflow_result["prediction"],
            },
            height=320,
        )
        st.line_chart({"Training loss (MSE)": tensorflow_result["loss"]}, height=180)
        st.metric("Final training loss", f"{tensorflow_result['loss'][-1]:.5f}")
    else:
        st.info("Start training to see the model prediction and loss curve.")

st.divider()
st.caption("The optional Flask JSON API is documented in the README and can run alongside this app.")
