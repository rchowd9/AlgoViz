import unittest

from api import app as flask_app
from algorithms import trainDecisionTreeClassifier
from visualization import (
    ARRAY_SEARCH_ALGORITHMS,
    bayesian_network_source,
    belief_state_chart,
    decision_tree_gini_details,
    decision_tree_impurity_details,
    decision_tree_source,
    expectimax_tree_source,
    get_algorithm_complexity,
    kmeans_trace,
    minimum_spanning_tree,
    minimum_spanning_tree_source,
    minimax_tree_source,
    neural_network_source,
    parse_graph,
    prim_minimum_spanning_tree,
    search_array,
    search_graph,
    sorting_trace,
    hill_climb_trace,
)


GRAPH = {
    "A": {"B": 4, "C": 1},
    "B": {"D": 1},
    "C": {"B": 1, "D": 8},
    "D": {},
}


class GraphSearchTests(unittest.TestCase):
    def test_astar_returns_lowest_cost_route(self):
        result = search_graph(
            GRAPH,
            "A",
            "D",
            "A* search",
            heuristic={"A": 0, "B": 0, "C": 0, "D": 0},
        )
        self.assertEqual(result["path"], ["A", "C", "B", "D"])
        self.assertEqual(result["cost"], 3)

    def test_bidirectional_search_returns_route_and_weighted_cost(self):
        result = search_graph(GRAPH, "A", "D", "Bidirectional search")
        self.assertEqual(result["path"][0], "A")
        self.assertEqual(result["path"][-1], "D")
        self.assertEqual(result["cost"], 5)

    def test_depth_limited_search_respects_limit(self):
        result = search_graph(GRAPH, "A", "D", "Depth-limited search", max_depth=1)
        self.assertFalse(result["found"])
        self.assertEqual(result["expanded"], 3)

    def test_graph_validation_rejects_undefined_neighbor(self):
        with self.assertRaisesRegex(ValueError, "not defined"):
            parse_graph({"A": {"missing": 1}})

    def test_unreachable_goal_is_reported(self):
        result = search_graph({"A": {}, "B": {}}, "A", "B", "Breadth-first search")
        self.assertFalse(result["found"])
        self.assertIsNone(result["path"])

    def test_every_search_method_returns_a_valid_route(self):
        heuristic = {node: 0 for node in GRAPH}
        algorithms = (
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
        for algorithm in algorithms:
            with self.subTest(algorithm=algorithm):
                result = search_graph(
                    GRAPH,
                    "A",
                    "D",
                    algorithm,
                    heuristic=heuristic,
                    max_depth=4,
                )
                self.assertTrue(result["found"])
                self.assertEqual(result["path"][0], "A")
                self.assertEqual(result["path"][-1], "D")
                route_cost = sum(
                    GRAPH[node][neighbor]
                    for node, neighbor in zip(result["path"], result["path"][1:])
                )
                self.assertEqual(result["cost"], route_cost)

    def test_minimum_spanning_tree_finds_and_visualizes_lowest_weight_edges(self):
        graph = {
            "A": {"B": 4, "C": 1},
            "B": {"A": 4, "C": 2},
            "C": {"A": 1, "B": 2},
        }

        result = minimum_spanning_tree(graph)
        source = minimum_spanning_tree_source(graph, result["edges"])

        self.assertEqual(result["edges"], [("A", "C", 1), ("B", "C", 2)])
        self.assertEqual(result["total_weight"], 3)
        self.assertIn('"A" -- "C" [label="1", color="#38a169"', source)
        self.assertIn('"A" -- "B" [label="4", color="#a0aec0"', source)

    def test_minimum_spanning_tree_requires_undirected_connected_graph(self):
        with self.assertRaisesRegex(ValueError, "undirected"):
            minimum_spanning_tree({"A": {"B": 1}, "B": {}})
        with self.assertRaisesRegex(ValueError, "connected"):
            minimum_spanning_tree({"A": {}, "B": {}})

    def test_prim_visualization_traces_tree_growth_from_selected_start(self):
        graph = {
            "A": {"B": 4, "C": 1},
            "B": {"A": 4, "C": 2, "D": 1},
            "C": {"A": 1, "B": 2, "D": 8},
            "D": {"B": 1, "C": 8},
        }
        trace = []

        result = prim_minimum_spanning_tree(graph, "B", trace=trace)
        partial_source = minimum_spanning_tree_source(
            graph,
            trace[1]["selected_edges"],
            trace[1]["visited"],
        )

        self.assertEqual(result["total_weight"], 4)
        self.assertEqual(trace[0]["visited"], ["B"])
        self.assertEqual(trace[1]["edge"], ("B", "D", 1))
        self.assertEqual(trace[-1]["selected_edges"], result["edges"])
        self.assertIn('"B" [label="B", fillcolor="#c6f6d5"]', partial_source)
        self.assertIn('"B" -- "D" [label="1", color="#38a169"', partial_source)
        self.assertEqual(get_algorithm_complexity("Prim's algorithm"), ("O(E log V)", "O(V + E)"))

    def test_prim_visualization_rejects_unknown_start_and_directed_edges(self):
        with self.assertRaisesRegex(ValueError, "starting node"):
            prim_minimum_spanning_tree({"A": {}}, "missing")
        with self.assertRaisesRegex(ValueError, "undirected"):
            prim_minimum_spanning_tree({"A": {"B": 1}, "B": {}}, "A")


class AlgorithmTraceTests(unittest.TestCase):
    def test_belief_state_chart_compares_prior_prediction_and_posterior(self):
        chart = belief_state_chart(
            {"Sunny": 0.5, "Rainy": 0.5},
            {
                "predicted_belief": {"Sunny": 0.55, "Rainy": 0.45},
                "result_belief": {"Sunny": 0.133, "Rainy": 0.867},
            },
        )

        chart_data = chart.to_dict()["data"]["values"]
        self.assertEqual(len(chart_data), 6)
        self.assertEqual(
            {row["Stage"] for row in chart_data},
            {"Prior", "After transition", "After observation"},
        )
        self.assertIn(
            {"State": "Rainy", "Stage": "After observation", "Probability": 0.867},
            chart_data,
        )

    def test_neural_network_source_renders_activations_and_weight_signs(self):
        source = neural_network_source(
            [2, 1],
            weights=[[[0.5], [-0.25]]],
            activations=[[0.0, 1.0], [0.42]],
        )

        self.assertIn('label="Input (2 neurons)"', source)
        self.assertIn('label="Output (1 neuron)"', source)
        self.assertIn('L0N0 [label="0.00"]', source)
        self.assertIn('L0N1 [label="1.00"]', source)
        self.assertIn('L1N0 [label="0.42"]', source)
        self.assertIn('L0N0 -> L1N0 [color="#3182ce"', source)
        self.assertIn('L0N1 -> L1N0 [color="#e53e3e"', source)

    def test_neural_network_source_rejects_mismatched_weight_shapes(self):
        with self.assertRaisesRegex(ValueError, "invalid number of columns"):
            neural_network_source([2, 1], weights=[[[0.5, 0.1], [-0.25, 0.3]]])

    def test_minimax_tree_source_renders_scores_and_pruned_leaf(self):
        scores = [3, 5, 2, 9, 12, 5, 23, 7]
        minimax_trace = [
            {"node_path": (), "depth": 0, "player": "Max", "event": "Select maximum", "score": 12},
            {"node_path": (1, 1), "depth": 2, "player": "Max", "event": "Select maximum", "score": 23},
        ]
        alpha_trace = [
            {"node_path": (1, 1), "depth": 2, "player": "Max", "event": "Beta cut-off", "score": 23, "pruned": 1},
        ]

        source = minimax_tree_source(scores, minimax_trace, alpha_trace)

        self.assertIn("digraph Minimax", source)
        self.assertIn("Root", source)
        self.assertIn("Max: 12", source)
        self.assertIn("3", source)
        self.assertIn("PRUNED", source)

    def test_expectimax_tree_source_renders_chance_nodes_and_scores(self):
        scores = [2, 6, 8, 4]
        trace = [
            {"node_path": (), "depth": 0, "player": "Max", "event": "Select maximum", "score": 6},
            {"node_path": (0,), "depth": 1, "player": "Chance", "event": "Chance expectation", "score": 4},
            {"node_path": (1,), "depth": 1, "player": "Chance", "event": "Chance expectation", "score": 6},
        ]

        source = expectimax_tree_source(scores, [0.25, 0.75], trace)

        self.assertIn("digraph Expectimax", source)
        self.assertIn("Chance: 4", source)
        self.assertIn("Max: 6", source)
        self.assertIn("0.25", source)
        self.assertIn("2", source)
        self.assertIn("n_0 -> n_0_0", source)

    def test_decision_tree_classifier_can_be_rendered_as_graphviz(self):
        classifier = trainDecisionTreeClassifier(
            [[1, 1], [2, 1], [4, 4], [5, 4]],
            ["red", "red", "blue", "blue"],
            max_depth=2,
        )

        source = decision_tree_source(classifier, ["x", "y"])

        self.assertIn("digraph Tree", source)
        self.assertIn("x", source)
        self.assertIn("red", source)
        self.assertIn("blue", source)

    def test_decision_tree_gini_details_show_node_formula_and_split_gain(self):
        classifier = trainDecisionTreeClassifier(
            [[1, 1], [2, 1], [2, 1], [4, 4], [5, 4]],
            ["red", "red", "blue", "blue", "blue"],
            max_depth=2,
        )

        details = decision_tree_gini_details(classifier)

        self.assertEqual(details[0]["Gini calculation"], "1 - (3/5)² - (2/5)² = 0.480")
        self.assertEqual(details[0]["Weighted child Gini"], 0.267)
        self.assertEqual(details[0]["Gini gain"], 0.213)

    def test_decision_tree_entropy_details_show_entropy_and_information_gain(self):
        classifier = trainDecisionTreeClassifier(
            [[1, 1], [2, 1], [4, 4], [5, 4]],
            ["red", "red", "blue", "blue"],
            max_depth=2,
            criterion="entropy",
        )

        details = decision_tree_impurity_details(classifier)

        self.assertEqual(details[0]["Entropy"], 1.0)
        self.assertEqual(details[0]["Weighted child entropy"], 0.0)
        self.assertEqual(details[0]["Information gain"], 1.0)
        self.assertIn("log₂", details[0]["Entropy calculation"])

    def test_bayesian_network_source_shows_conditional_dependencies(self):
        from algorithms import BayesianNetwork

        network = BayesianNetwork({
            "Rain": {"parents": (), "cpt": {(): {"Yes": 0.2, "No": 0.8}}},
            "Wet grass": {
                "parents": ("Rain",),
                "cpt": {
                    ("Yes",): {"Yes": 0.9, "No": 0.1},
                    ("No",): {"Yes": 0.1, "No": 0.9},
                },
            },
        })

        source = bayesian_network_source(network)

        self.assertIn("digraph BayesianNetwork", source)
        self.assertIn('"Rain" -> "Wet grass"', source)

    def test_sorting_traces_end_with_sorted_values(self):
        for algorithm in (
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
        ):
            with self.subTest(algorithm=algorithm):
                steps = sorting_trace([5, -1, 4, 2], algorithm)
                self.assertEqual(steps[-1]["values"], [-1, 2, 4, 5])

    def test_array_searches_find_values(self):
        for algorithm in ARRAY_SEARCH_ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                values = [1, 2, 3, 4, 5] if algorithm != "Linear search" else [5, 2, 4, 1, 3]
                self.assertEqual(search_array(values, 4, algorithm), values.index(4))

    def test_sorted_array_search_rejects_unsorted_values(self):
        with self.assertRaisesRegex(ValueError, "requires the input sequence to be sorted"):
            search_array([3, 1, 2], 2, "Binary search")

    def test_binary_search_trace_records_midpoints_and_discarded_ranges(self):
        trace = []

        index = search_array(
            [1, 50, 200, 300, 5000, 20000, 30000],
            50,
            "Binary search",
            trace=trace,
        )

        self.assertEqual(index, 1)
        self.assertEqual(
            [
                (step["Active range"], step["Midpoint index"], step["Next range"])
                for step in trace
            ],
            [("0–6", 3, "0–2"), ("0–2", 1, "Found")],
        )
        self.assertIn("300 > 50", trace[0]["Decision"])

    def test_hill_climbing_reaches_peak(self):
        self.assertEqual(hill_climb_trace(-8)[-1], 3)

    def test_kmeans_trace_separates_clear_groups_and_converges(self):
        steps = kmeans_trace([[0, 0], [0, 1], [10, 10], [10, 11]], 2)

        result = steps[-1]
        self.assertEqual(result["labels"][0], result["labels"][1])
        self.assertEqual(result["labels"][2], result["labels"][3])
        self.assertNotEqual(result["labels"][0], result["labels"][2])
        self.assertEqual(result["centroids"], [[0.0, 0.5], [10.0, 10.5]])
        self.assertEqual(result["inertia"], 1.0)
        self.assertLessEqual(len(steps), 100)

    def test_kmeans_trace_validates_data_and_parameters(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            kmeans_trace([[0, 1], [2]], 1)
        with self.assertRaisesRegex(ValueError, "Number of clusters"):
            kmeans_trace([[0], [1]], 3)
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            kmeans_trace([[0], [float("nan")]], 1)


class FlaskApiTests(unittest.TestCase):
    def setUp(self):
        flask_app.config["TESTING"] = True
        self.client = flask_app.test_client()

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_search_endpoint_returns_route(self):
        response = self.client.post(
            "/api/search",
            json={
                "graph": GRAPH,
                "start": "A",
                "goal": "D",
                "algorithm": "Uniform-cost search",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["cost"], 3)

    def test_search_endpoint_reports_invalid_request(self):
        response = self.client.post("/api/search", json={"graph": {}})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())


if __name__ == "__main__":
    unittest.main()
