import math
import unittest
from unittest.mock import patch

from algorithms import (
    BayesianNetwork,
    DBSCAN,
    DecisionTree,
    LightGBM,
    expectimax,
    expectimaxAlgorithm,
    alphaBetaPruning,
    affinity_propagation,
    agglomerative_clustering,
    bellmanFord,
    beliefStateUpdate,
    dijikstra,
    euclideanAlgorithm,
    geneticAlgorithm,
    gradientDescent,
    kNearestNeighbors,
    miniMaxAlgorithm,
    primMinimumSpanningTree,
    simulatedAnnealing,
    k_medoids,
    random_walk,
    sequential_covering,
    self_training,
)


class GameState:
    def __init__(self, score=None, children=None):
        self.score = score
        self.children = children or []

    def get_children(self):
        return self.children


class IntegerState:
    def __init__(self, value):
        self.value = value

    def get_neighbors(self):
        return [IntegerState(self.value + 1)]


class AdditionalAlgorithmTests(unittest.TestCase):
    def test_bayesian_network_exact_inference_updates_rain_probability(self):
        network = BayesianNetwork({
            "Rain": {"parents": (), "cpt": {(): {"Yes": 0.2, "No": 0.8}}},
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

        posterior = network.query("Rain", {"Wet grass": "Yes"})

        self.assertAlmostEqual(posterior["Yes"], 0.3578, places=4)
        self.assertAlmostEqual(sum(posterior.values()), 1.0)

    def test_bayesian_network_rejects_impossible_evidence(self):
        network = BayesianNetwork({
            "Rain": {"parents": (), "cpt": {(): {"Yes": 0.2, "No": 0.8}}},
            "Wet grass": {
                "parents": ("Rain",),
                "cpt": {
                    ("Yes",): {"Yes": 1.0, "No": 0.0},
                    ("No",): {"Yes": 1.0, "No": 0.0},
                },
            },
        })

        with self.assertRaisesRegex(ValueError, "zero probability"):
            network.query("Rain", {"Wet grass": "No"})

    def test_belief_state_update_predicts_merges_and_normalizes(self):
        prior = {"sun": 0.6, "rain": 0.4}
        trace = []

        result = beliefStateUpdate(
            prior,
            "wet",
            lambda state: (
                {"sun": 0.7, "rain": 0.3}
                if state == "sun"
                else {"sun": 0.4, "rain": 0.6}
            ),
            lambda state, observation: (
                0.2 if state == "sun" else 0.8
            ),
            trace=trace,
        )

        self.assertAlmostEqual(result["sun"], 0.2566371681)
        self.assertAlmostEqual(result["rain"], 0.7433628319)
        self.assertAlmostEqual(sum(result.values()), 1.0)
        self.assertEqual(trace[-1]["observation"], "wet")
        self.assertAlmostEqual(trace[-1]["predicted_belief"]["sun"], 0.58)
        self.assertAlmostEqual(trace[-1]["predicted_belief"]["rain"], 0.42)

    def test_belief_state_update_rejects_impossible_observation(self):
        with self.assertRaisesRegex(ValueError, "zero probability"):
            beliefStateUpdate(
                {"sun": 1.0},
                "wet",
                lambda state: {"sun": 1.0},
                lambda state, observation: 0.0,
            )

    def test_belief_state_update_validates_probabilities(self):
        with self.assertRaisesRegex(ValueError, "Prior belief"):
            beliefStateUpdate({}, "wet", lambda state: {"sun": 1.0}, lambda state, observation: 1.0)
        with self.assertRaisesRegex(ValueError, "Transition probabilities"):
            beliefStateUpdate(
                {"sun": 1.0},
                "wet",
                lambda state: {"sun": -0.1},
                lambda state, observation: 1.0,
            )

    def test_gradient_descent_minimizes_scalar_quadratic(self):
        result = gradientDescent(lambda point: 2 * (point - 3), -8.0, 0.1, 25)

        self.assertAlmostEqual(result, 2.958443, places=6)
        self.assertAlmostEqual((result - 3) ** 2, 0.001727, places=6)

    def test_gradient_descent_records_each_point_in_its_trace(self):
        trace = []

        result = gradientDescent(lambda point: 2 * (point - 3), -8.0, 0.1, 2, trace=trace)

        self.assertEqual(len(trace), 3)
        self.assertEqual(trace[0], -8.0)
        self.assertAlmostEqual(trace[-1], result)

    def test_gradient_descent_supports_vectors_without_mutating_input(self):
        initial = [0.0, 4.0]

        result = gradientDescent(lambda point: [2 * point[0], 2 * (point[1] - 3)], initial, 0.1, 10)

        self.assertEqual(initial, [0.0, 4.0])
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0], 0.0)
        self.assertAlmostEqual(result[1], 3.1073741824, places=6)

    def test_gradient_descent_validates_parameters(self):
        with self.assertRaisesRegex(ValueError, "Learning rate"):
            gradientDescent(lambda point: 1, 0, 0, 10)
        with self.assertRaisesRegex(ValueError, "Iterations"):
            gradientDescent(lambda point: 1, 0, 0.1, -1)

    def test_genetic_algorithm_evolves_binary_string_and_records_trace(self):
        population = ["00", "00", "00", "00"]
        trace = []
        with patch("algorithms.random.random", return_value=0), patch(
            "algorithms.random.randrange", return_value=0
        ):
            result = geneticAlgorithm(
                population,
                lambda individual: individual.count("1"),
                1,
                1,
                trace=trace,
            )

        self.assertEqual(result, "10")
        self.assertEqual(population, ["00", "00", "00", "00"])
        self.assertEqual([step["generation"] for step in trace], [0, 1])
        self.assertEqual(trace[-1]["best_fitness"], 1)

    def test_genetic_algorithm_handles_single_member_and_zero_generations(self):
        self.assertEqual(
            geneticAlgorithm(["001"], lambda individual: individual.count("1"), 0, 0),
            "001",
        )

    def test_genetic_algorithm_validates_parameters(self):
        with self.assertRaisesRegex(ValueError, "population"):
            geneticAlgorithm([], lambda individual: 0, 1, 0.1)
        with self.assertRaisesRegex(ValueError, "Mutation rate"):
            geneticAlgorithm(["0"], lambda individual: 0, 1, 1.1)

    def test_dijkstra_returns_shortest_distances(self):
        graph = {
            "A": {"B": 4, "C": 1},
            "B": {"D": 1},
            "C": {"B": 1, "D": 8},
            "D": {},
        }
        self.assertEqual(dict(dijikstra(graph, "A")), {"A": 0, "C": 1, "B": 2, "D": 3})

    def test_prim_minimum_spanning_tree_records_each_added_vertex(self):
        trace = []
        result = primMinimumSpanningTree(
            4,
            [(0, 1, 4), (0, 2, 1), (2, 1, 1), (1, 3, 1), (2, 3, 8)],
            start=0,
            trace=trace,
        )

        self.assertEqual(result["edges"], [(0, 2, 1), (2, 1, 1), (1, 3, 1)])
        self.assertEqual(result["total_weight"], 3)
        self.assertEqual([step["added_vertex"] for step in trace], [0, 2, 1, 3])
        self.assertEqual(trace[-1]["selected_edges"], result["edges"])
        self.assertEqual(trace[-1]["total_weight"], result["total_weight"])

    def test_prim_minimum_spanning_tree_rejects_disconnected_graph(self):
        with self.assertRaisesRegex(ValueError, "connected"):
            primMinimumSpanningTree(2, [])

    def test_bellman_ford_returns_distances_and_records_relaxations(self):
        trace = []

        distances = bellmanFord(
            5,
            [(0, 1, 4), (0, 2, 5), (1, 2, -2), (2, 3, 3), (3, 1, 1), (3, 4, 2)],
            0,
            trace=trace,
        )

        self.assertEqual(distances, [0, 4, 2, 5, 7])
        self.assertTrue(trace)
        self.assertTrue(any(step["updated"] for step in trace))
        self.assertIn("predecessors", trace[-1])

    def test_bellman_ford_detects_negative_weight_cycle(self):
        with self.assertRaisesRegex(ValueError, "Negative weight cycle"):
            bellmanFord(3, [(0, 1, 1), (1, 2, -2), (2, 1, 1)], 0)

    def test_nearest_neighbor_classifiers(self):
        data = [([0, 0], "near"), ([2, 2], "near"), ([9, 9], "far")]
        self.assertEqual(kNearestNeighbors(data, [1, 1], 2), "near")
        self.assertEqual(euclideanAlgorithm(data, [8, 8]), "far")

    def test_alpha_beta_matches_minimax(self):
        tree = GameState(
            children=[
                GameState(children=[GameState(3), GameState(5)]),
                GameState(children=[GameState(2), GameState(9)]),
            ]
        )
        evaluate = lambda state: state.score
        self.assertEqual(miniMaxAlgorithm(tree, 2, True, evaluate), 3)
        self.assertEqual(
            alphaBetaPruning(tree, 2, float("-inf"), float("inf"), True, evaluate),
            3,
        )

    def test_alpha_beta_trace_records_cutoffs_and_skipped_branches(self):
        tree = GameState(
            children=[
                GameState(children=[GameState(3), GameState(5)]),
                GameState(children=[GameState(2), GameState(9)]),
            ]
        )
        trace = []

        score = alphaBetaPruning(
            tree,
            2,
            float("-inf"),
            float("inf"),
            True,
            lambda state: state.score,
            trace=trace,
        )

        cutoff_steps = [
            step
            for step in trace
            if step["event"] in {"Alpha cut-off", "Beta cut-off"}
        ]
        self.assertEqual(score, 3)
        self.assertTrue(cutoff_steps)
        self.assertTrue(all(step["pruned"] >= 1 for step in cutoff_steps))

    def test_minimax_trace_records_leaf_evaluations_and_propagated_scores(self):
        tree = GameState(
            children=[
                GameState(children=[GameState(3), GameState(5)]),
                GameState(children=[GameState(2), GameState(9)]),
            ]
        )
        trace = []

        score = miniMaxAlgorithm(tree, 2, True, lambda state: state.score, trace=trace)

        self.assertEqual(score, 3)
        self.assertEqual(
            [step["score"] for step in trace if step["event"] == "Leaf evaluation"],
            [3, 5, 2, 9],
        )
        self.assertEqual(trace[-1]["event"], "Select maximum")
        self.assertEqual(trace[-1]["score"], score)

    def test_expectimax_averages_chance_nodes(self):
        tree = GameState(
            children=[
                GameState(children=[GameState(2), GameState(6)]),
                GameState(children=[GameState(8), GameState(4)]),
            ]
        )

        score = expectimax(
            tree,
            3,
            True,
            lambda state: state.score,
            chance_probabilities=[0.25, 0.75],
        )

        self.assertEqual(score, 5)
        self.assertEqual(expectimaxAlgorithm(tree, 3, True, lambda state: state.score), 6)

    def test_expectimax_trace_records_chance_expectation(self):
        tree = GameState(children=[GameState(children=[GameState(2), GameState(6)])])
        trace = []

        score = expectimax(
            tree,
            2,
            True,
            lambda state: state.score,
            chance_probabilities=[0.25, 0.75],
            trace=trace,
        )

        self.assertEqual(score, 5)
        chance_steps = [step for step in trace if step["event"] == "Chance expectation"]
        self.assertTrue(chance_steps)
        self.assertEqual(chance_steps[-1]["score"], 5.0)

    def test_lightgbm_fits_and_predicts(self):
        X = [[0], [1], [2], [3], [4], [5]]
        y = [0, 1, 2, 3, 4, 5]
        model = LightGBM(n_estimators=10, learning_rate=0.1, max_depth=2, num_leaves=4)

        fitted = model.fit(X, y)
        predictions = fitted.predict(X)

        self.assertIs(fitted, model)
        self.assertEqual(predictions.shape, (6,))
        self.assertGreater(predictions[5], predictions[0])

    def test_nearest_neighbor_trace_is_sorted_by_distance(self):
        data = [([0, 0], "near"), ([2, 2], "near"), ([9, 9], "far")]
        trace = []

        result = kNearestNeighbors(data, [1, 1], 2, trace=trace)

        self.assertEqual(result, "near")
        self.assertEqual([step["label"] for step in trace], ["near", "near", "far"])
        self.assertEqual(
            [step["distance"] for step in trace],
            sorted(step["distance"] for step in trace),
        )

    def test_knn_supports_multiple_distance_metrics(self):
        data = [([3, 4], "first"), ([0, 2], "second")]
        expected_distances = {
            "euclidean": (["second", "first"], [math.sqrt(5), math.sqrt(20)]),
            "manhattan": (["second", "first"], [3, 6]),
            "minkowski": (["second", "first"], [9 ** (1 / 3), 72 ** (1 / 3)]),
            "cosine": (["first", "second"], [0.4, 1.0]),
            "chebyshev": (["second", "first"], [2, 4]),
        }

        for metric, (expected_labels, expected) in expected_distances.items():
            with self.subTest(metric=metric):
                trace = []
                kNearestNeighbors(data, [1, 0], 1, trace=trace, metric=metric)
                self.assertEqual(
                    [item["label"] for item in trace],
                    expected_labels,
                )
                self.assertTrue(all(item["formula"] for item in trace))
                self.assertTrue(all(item["calculation"] for item in trace))
                for actual, expected_distance in zip(
                    [item["distance"] for item in trace],
                    sorted(expected),
                ):
                    self.assertAlmostEqual(actual, expected_distance)

    def test_knn_metric_changes_neighbor_and_validates_metric_options(self):
        data = [([2, 2], "euclidean-nearest"), ([3, 0], "manhattan-nearest")]

        self.assertEqual(kNearestNeighbors(data, [0, 0], 1), "euclidean-nearest")
        self.assertEqual(
            kNearestNeighbors(data, [0, 0], 1, metric="manhattan"),
            "manhattan-nearest",
        )
        self.assertEqual(
            kNearestNeighbors([([0, 0], "zero")], [0, 0], 1, metric="cosine similarity"),
            "zero",
        )
        with self.assertRaisesRegex(ValueError, "Unknown distance metric"):
            kNearestNeighbors(data, [0, 0], 1, metric="unsupported")
        with self.assertRaisesRegex(ValueError, "Minkowski p"):
            kNearestNeighbors(data, [0, 0], 1, metric="minkowski", p=0.5)

    def test_decision_tree_exposes_metrics_used_by_the_app(self):
        classifier = DecisionTree(max_depth=2).fit(
            [[1, 1], [2, 1], [4, 4], [5, 4]],
            ["red", "red", "blue", "blue"],
        )

        self.assertEqual(classifier.get_depth(), 1)
        self.assertEqual(classifier.get_n_leaves(), 2)
        self.assertEqual(classifier.score([[1, 1], [5, 4]], ["red", "blue"]), 1.0)

    def test_decision_tree_can_split_using_entropy(self):
        classifier = DecisionTree(max_depth=2, criterion="entropy").fit(
            [[1, 1], [2, 1], [4, 4], [5, 4]],
            ["red", "red", "blue", "blue"],
        )

        self.assertEqual(classifier.criterion, "entropy")
        self.assertEqual(classifier.get_depth(), 1)

    def test_clustering_algorithms_separate_two_clear_groups(self):
        points = [[0, 0], [0, 1], [10, 10], [10, 11]]

        dbscan_labels = DBSCAN(points, eps=1.1, min_samples=2)
        hierarchical_labels, merges = agglomerative_clustering(
            points, n_clusters=2, method="average"
        )
        self.assertEqual(dbscan_labels[0], dbscan_labels[1])
        self.assertNotEqual(dbscan_labels[0], dbscan_labels[2])
        self.assertEqual(hierarchical_labels[0], hierarchical_labels[1])
        self.assertNotEqual(hierarchical_labels[0], hierarchical_labels[2])
        self.assertEqual(len(merges), 2)

    def test_random_walk_records_transitions_and_stops_at_dead_end(self):
        graph = {"start": ["middle"], "middle": ["end"], "end": []}
        trace = []

        with patch("algorithms.random.choice", side_effect=lambda neighbors: neighbors[0]):
            path = random_walk(graph, "start", 5, trace=trace)

        self.assertEqual(path, ["start", "middle", "end"])
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[-1]["next_node"], "end")

    def test_random_walk_validates_start_and_step_count(self):
        with self.assertRaisesRegex(ValueError, "Start node"):
            random_walk({"a": []}, "missing", 1)
        with self.assertRaisesRegex(ValueError, "Steps"):
            random_walk({"a": []}, "a", -1)

    def test_self_training_adds_confident_labels_and_leaves_uncertain_points(self):
        labeled = [([0], "left"), ([1], "left"), ([10], "right"), ([11], "right")]
        trace = []

        predictions = self_training(
            labeled,
            [[2], [9], [5.5]],
            k=2,
            confidence_threshold=1.0,
            max_iterations=5,
            trace=trace,
        )

        self.assertEqual(predictions, ["left", "right", None])
        self.assertEqual([step["accepted"] for step in trace[:3]], [True, True, False])
        self.assertEqual({step["iteration"] for step in trace}, {1, 2})

    def test_sequential_covering_learns_rules_for_uncovered_positives(self):
        samples = [["sunny", "hot"], ["sunny", "cool"], ["overcast", "hot"], ["rainy", "cool"]]
        labels = ["play", "play", "play", "stay"]
        trace = []

        rules = sequential_covering(samples, labels, "play", trace=trace)

        self.assertEqual(
            [rule["conditions"] for rule in rules],
            [[(0, "sunny")], [(0, "overcast")]],
        )
        self.assertEqual([step["positive_coverage"] for step in trace], [2, 1])
        self.assertEqual(trace[-1]["uncovered_positives"], 0)

    def test_sequential_covering_respects_rule_limit(self):
        rules = sequential_covering(
            [["a"], ["b"], ["c"]],
            ["yes", "yes", "no"],
            "yes",
            max_rules=1,
        )

        self.assertEqual(len(rules), 1)

    def test_self_training_validates_data_and_parameters(self):
        with self.assertRaisesRegex(ValueError, "Labeled data"):
            self_training([], [[1]])
        with self.assertRaisesRegex(ValueError, "Confidence threshold"):
            self_training([([0], "a")], [[1]], confidence_threshold=1.1)

    def test_k_medoids_clusters_groups_using_input_points_as_medoids(self):
        points = [[0, 0], [0, 1], [10, 10], [10, 11]]
        trace = []

        labels, medoids = k_medoids(points, 2, random_state=4, trace=trace)

        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])
        self.assertTrue(all(any((medoid == point).all() for point in points) for medoid in medoids))
        self.assertTrue(trace)

    def test_k_medoids_validates_cluster_count(self):
        with self.assertRaisesRegex(ValueError, "n_clusters"):
            k_medoids([[0], [1]], 3)

    def test_affinity_propagation_handles_single_sample(self):
        centers, labels = affinity_propagation([[1.0]], max_iter=5)

        self.assertEqual(centers, [0])
        self.assertEqual(labels.tolist(), [0])

    def test_simulated_annealing_trace_records_accepted_moves(self):
        trace = []
        with patch("algorithms.random.choice", side_effect=lambda neighbors: neighbors[-1]), patch(
            "algorithms.random.random", return_value=0
        ):
            result = simulatedAnnealing(
                IntegerState(0),
                lambda state: state.value,
                2,
                0.5,
                trace=trace,
            )

        self.assertEqual(result.value, 1)
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[1]["candidate_state"].value, 1)
        self.assertTrue(trace[1]["accepted"])

    def test_simulated_annealing_trace_records_rejected_moves(self):
        trace = []
        with patch("algorithms.random.choice", side_effect=lambda neighbors: neighbors[-1]), patch(
            "algorithms.random.random", return_value=0.9
        ):
            result = simulatedAnnealing(
                IntegerState(1),
                lambda state: -(state.value ** 2),
                2,
                0.5,
                trace=trace,
            )

        self.assertEqual(result.value, 1)
        self.assertFalse(trace[1]["accepted"])
        self.assertEqual(trace[1]["result_state"].value, 1)


if __name__ == "__main__":
    unittest.main()
