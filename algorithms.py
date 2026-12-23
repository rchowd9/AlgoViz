import random
import heapq
import math
import numbers
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import product, combinations

import numpy as np
import networkx as nx
from sklearn.preprocessing import OneHotEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F

def geneticAlgorithm(population, fitness_function, generations, mutation_rate, trace=None):
    """
    Implements a simple genetic algorithm.

    Parameters:
    - population: List of individuals (solutions).
    - fitness_function: Function to evaluate the fitness of an individual.
    - generations: Number of generations to run the algorithm.
    - mutation_rate: Probability of mutation for each individual.
    - trace: Optional list to receive the best and average fitness per generation.

    Returns:
    - The best individual found after the specified number of generations.
    """
    population = list(population)
    if not population:
        raise ValueError("The population must contain at least one individual.")
    if isinstance(generations, bool) or not isinstance(generations, int) or generations < 0:
        raise ValueError("Generations must be a non-negative integer.")
    if (
        isinstance(mutation_rate, bool)
        or not isinstance(mutation_rate, (int, float))
        or not math.isfinite(mutation_rate)
        or not 0 <= mutation_rate <= 1
    ):
        raise ValueError("Mutation rate must be a number between 0 and 1.")

    def crossover(parent1, parent2):
        """Create a child by combining two sequence-based individuals."""
        crossover_point = random.randint(0, min(len(parent1), len(parent2)))
        return parent1[:crossover_point] + parent2[crossover_point:]

    def mutate(individual):
        """Mutate a binary string by flipping one bit, or swap sequence positions."""
        if isinstance(individual, str) and set(individual) <= {"0", "1"}:
            if not individual:
                return individual
            position = random.randrange(len(individual))
            bit = "1" if individual[position] == "0" else "0"
            return individual[:position] + bit + individual[position + 1:]

        if len(individual) < 2:
            return individual

        first, second = random.sample(range(len(individual)), 2)
        mutated = list(individual)
        mutated[first], mutated[second] = mutated[second], mutated[first]

        if isinstance(individual, str):
            return "".join(mutated)
        if isinstance(individual, tuple):
            return tuple(mutated)
        return mutated

    def record_generation(generation, individuals, fitness_scores):
        if trace is not None:
            best_index = max(range(len(individuals)), key=fitness_scores.__getitem__)
            trace.append(
                {
                    "generation": generation,
                    "best_individual": individuals[best_index],
                    "best_fitness": fitness_scores[best_index],
                    "average_fitness": sum(fitness_scores) / len(fitness_scores),
                }
            )

    fitness_scores = [fitness_function(individual) for individual in population]
    best_index = max(range(len(population)), key=fitness_scores.__getitem__)
    best_individual = population[best_index]
    best_fitness = fitness_scores[best_index]
    record_generation(0, population, fitness_scores)

    for generation in range(1, generations + 1):
        # Select parents with two-way tournaments, allowing a one-member population.
        def select_parent():
            candidates = random.sample(range(len(population)), min(2, len(population)))
            winner = max(candidates, key=fitness_scores.__getitem__)
            return population[winner]

        next_generation = [best_individual]
        while len(next_generation) < len(population):
            child = crossover(select_parent(), select_parent())
            if random.random() < mutation_rate:
                child = mutate(child)
            next_generation.append(child)

        population = next_generation
        fitness_scores = [fitness_function(individual) for individual in population]
        generation_best_index = max(range(len(population)), key=fitness_scores.__getitem__)
        if fitness_scores[generation_best_index] > best_fitness:
            best_individual = population[generation_best_index]
            best_fitness = fitness_scores[generation_best_index]
        record_generation(generation, population, fitness_scores)

    return best_individual

def build_vertical_format(dataset):
    """
    Convert dataset into a vertical format:
    key = sequence element
    value = list of (sequence_id, timestamp) pairs
    """
    vertical_db = defaultdict(list)
    for sid, sequence in enumerate(dataset):
        for timestamp, itemset in enumerate(sequence):
            for item in itemset:
                vertical_db[item].append((sid, timestamp))
    return vertical_db

# ------------------------------
# Helper: Compute support
# ------------------------------
def compute_support(occurrences):
    """
    Support = number of unique sequence IDs in occurrences
    """
    return len(set(sid for sid, _ in occurrences))

# ------------------------------
# Join two sequences in vertical format
# ------------------------------
def join_occurrences(occ1, occ2):
    """
    Join occurrences of two sequences to form a new sequence
    """
    joined = []
    for sid1, t1 in occ1:
        for sid2, t2 in occ2:
            if sid1 == sid2 and t2 > t1:  # sequential constraint
                joined.append((sid1, t2))
    return joined

# ------------------------------
# SPADE main function
# ------------------------------


def spade(dataset, min_support):
    """
    dataset: list of sequences, each sequence is a list of itemsets
    min_support: minimum support threshold (integer)
    """
    vertical_db = build_vertical_format(dataset)
    frequent_sequences = []

    # Step 1: Find frequent 1-sequences
    current_level = []
    for item, occ in vertical_db.items():
        if compute_support(occ) >= min_support:
            frequent_sequences.append(([item], occ))
            current_level.append(([item], occ))

    # Step 2: Iteratively join sequences
    while current_level:
        next_level = []
        for (seq1, occ1), (seq2, occ2) in combinations(current_level, 2):
            # Join sequences if last item of seq1 < first item of seq2 lexicographically
            new_seq = seq1 + seq2
            new_occ = join_occurrences(occ1, occ2)
            if compute_support(new_occ) >= min_support:
                frequent_sequences.append((new_seq, new_occ))
                next_level.append((new_seq, new_occ))
        current_level = next_level

    return [(seq, compute_support(occ)) for seq, occ in frequent_sequences]

def miniMaxAlgorithm(state, depth, maximizing_player, evaluate_function, trace=None):
    """
    Implements the minimax algorithm for decision making in two-player games.

    Parameters:
    - state: The current state of the game.
    - depth: The maximum depth to search.
    - maximizing_player: Boolean indicating if the current player is maximizing or minimizing.
    - evaluate_function: Function to evaluate the score of a given state.

    Returns:
    - The best score for the current player at the given state.
    """
    def search(current_state, remaining_depth, maximizing, node_path):
        children = current_state.get_children() if remaining_depth != 0 else []
        if remaining_depth == 0 or not children:
            score = evaluate_function(current_state)
            if trace is not None:
                trace.append(
                    {
                        "node_path": node_path,
                        "depth": len(node_path),
                        "player": "Max" if maximizing else "Min",
                        "event": "Leaf evaluation",
                        "score": score,
                    }
                )
            return score

        child_scores = [
            search(child, remaining_depth - 1, not maximizing, node_path + (index,))
            for index, child in enumerate(children)
        ]
        score = max(child_scores) if maximizing else min(child_scores)
        if trace is not None:
            trace.append(
                {
                    "node_path": node_path,
                    "depth": len(node_path),
                    "player": "Max" if maximizing else "Min",
                    "event": "Select maximum" if maximizing else "Select minimum",
                    "score": score,
                }
            )
        return score

    return search(state, depth, maximizing_player, ())

def bcu_exact_quadratic(A, b, x0, block_sizes, max_iter=100, tol=1e-6):
    """
    A: block-diagonal + coupling matrix (shape: (n_vars, n_vars))
    b: RHS vector
    x0: initial guess
    block_sizes: list of block sizes
    """
    x = np.array(x0).reshape(-1)
    n_vars = x.shape[0]
    block_size = np.array(block_sizes)
    for it in range(max_iter):
        x_old = x.copy()
        for k, size in enumerate(block_size):
            # Gradient of f w.r.t block k
            grad_block = A @ x - b
            # Exact step (for quadratic: x_k = x_k - (H_k)^{-1} grad_block)
            # Here we use a simple gradient descent step for demonstration
            step = -grad_block[:size] / (block_size[k] * 0.1)  # placeholder
            x[k*size:(k+1)*size] += step
        if np.linalg.norm(x - x_old) < tol:
            break
    return x

def aprioriAlgorithm(transactions, min_support=0.5):
    """
    Find frequent itemsets using the Apriori algorithm.

    Parameters:
        transactions: List of transactions containing items.
        min_support: Minimum support threshold (0 to 1).

    Returns:
        Dictionary of frequent itemsets and their support values.
    """

    if not 0 < min_support <= 1:
        raise ValueError("min_support must be between 0 and 1.")

    if not transactions:
        return {}

    transactions = [set(t) for t in transactions]
    total_transactions = len(transactions)

    # Calculate support
    def calculate_support(itemset):
        count = sum(
            1 for transaction in transactions
            if itemset.issubset(transaction)
        )
        return count / total_transactions

    # Generate frequent 1-itemsets
    unique_items = set()

    for transaction in transactions:
        unique_items.update(transaction)

    current_itemsets = {
        frozenset([item])
        for item in unique_items
    }

    frequent_itemsets = {}

    k = 1

    while current_itemsets:

        valid_itemsets = set()

        # Filter itemsets by minimum support
        for itemset in current_itemsets:
            support = calculate_support(itemset)

            if support >= min_support:
                frequent_itemsets[itemset] = support
                valid_itemsets.add(itemset)

        if not valid_itemsets:
            break

        k += 1

        # Generate candidate itemsets
        candidates = set()

        for itemset1 in valid_itemsets:
            for itemset2 in valid_itemsets:

                union = itemset1.union(itemset2)

                if len(union) == k:
                    # Apriori pruning
                    if all(
                        frozenset(subset).issubset(valid_itemsets)
                        for subset in []
                    ):
                        candidates.add(union)

        # Remove candidates with infrequent subsets
        current_itemsets = set()

        for candidate in candidates:
            if all(
                frozenset(candidate - {item}) in valid_itemsets
                for item in candidate
            ):
                current_itemsets.add(candidate)

    return frequent_itemsets    


def expectimax(state, depth, maximizing_player, evaluate_function, chance_probabilities=None, trace=None):
    """
    Evaluate an adversarial game tree with a maximizing turn and chance turns.

    Maximizing nodes choose the largest child score. Chance nodes return the
    probability-weighted average of their children.
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("Depth must be a non-negative integer.")

    def children_probabilities(current_state, children):
        if chance_probabilities is not None:
            probabilities = chance_probabilities
            if callable(probabilities):
                probabilities = [probabilities(current_state, child, index) for index, child in enumerate(children)]
            elif hasattr(probabilities, "items") and len(probabilities) == len(children):
                try:
                    probabilities = [probabilities[index] for index in range(len(children))]
                except (KeyError, TypeError):
                    probabilities = [probabilities[child] for child in children]
            else:
                probabilities = list(probabilities)
        elif hasattr(current_state, "get_probability"):
            probabilities = [current_state.get_probability(child, index) for index, child in enumerate(children)]
        else:
            probabilities = [1.0 / len(children)] * len(children)

        if len(probabilities) != len(children):
            raise ValueError("Chance probabilities must contain one value per child.")
        probabilities = [float(probability) for probability in probabilities]
        if any(not math.isfinite(probability) or probability < 0 for probability in probabilities):
            raise ValueError("Chance probabilities must be finite and non-negative.")
        total = sum(probabilities)
        if total <= 0:
            raise ValueError("Chance probabilities must have a positive sum.")
        return [probability / total for probability in probabilities]

    def search(current_state, remaining_depth, is_max_node, node_path):
        children = current_state.get_children() if remaining_depth > 0 else []
        if remaining_depth == 0 or not children:
            score = evaluate_function(current_state)
            if trace is not None:
                trace.append({
                    "node_path": node_path,
                    "depth": len(node_path),
                    "player": "Chance" if not is_max_node else "Max",
                    "event": "Leaf evaluation",
                    "score": score,
                })
            return score

        if is_max_node:
            child_scores = [
                search(child, remaining_depth - 1, False, node_path + (index,))
                for index, child in enumerate(children)
            ]
            score = max(child_scores)
            event = "Select maximum"
            player = "Max"
        else:
            child_scores = [
                search(child, remaining_depth - 1, True, node_path + (index,))
                for index, child in enumerate(children)
            ]
            probabilities = children_probabilities(current_state, children)
            score = sum(probability * child_score for probability, child_score in zip(probabilities, child_scores))
            event = "Chance expectation"
            player = "Chance"

        if trace is not None:
            trace.append({
                "node_path": node_path,
                "depth": len(node_path),
                "player": player,
                "event": event,
                "score": score,
                "child_scores": child_scores,
            })
        return score

    return search(state, depth, bool(maximizing_player), ())


expectimaxAlgorithm = expectimax



def hMiniMax(state, depth, maximizing_player, evaluate_function, heuristic_function=None):
    """
    Implements the heuristic minimax algorithm for two-player zero-sum games.

    Parameters:
    - state: The current game state.
    - depth: The maximum depth to search.
    - maximizing_player: Boolean indicating whether the current turn is maximizing.
    - evaluate_function: Function used to evaluate a state when no heuristic is supplied.
    - heuristic_function: Optional function used to estimate the value of a state.

    Returns:
    - The best score for the current player from the given state.
    """
    if depth == 0:
        if heuristic_function is not None:
            return heuristic_function(state)
        return evaluate_function(state)

    children = state.get_children() if hasattr(state, "get_children") else []
    if not children:
        if heuristic_function is not None:
            return heuristic_function(state)
        return evaluate_function(state)

    if maximizing_player:
        best_score = float('-inf')
        for child in children:
            score = hMiniMax(child, depth - 1, False, evaluate_function, heuristic_function)
            best_score = max(best_score, score)
        return best_score

    best_score = float('inf')
    for child in children:
        score = hMiniMax(child, depth - 1, True, evaluate_function, heuristic_function)
        best_score = min(best_score, score)
    return best_score

def alphaBetaPruning(state, depth, alpha, beta, maximizing_player, evaluate_function, trace=None):
    """
    Implements the minimax algorithm with alpha-beta pruning for decision making in two-player games.

    Parameters:
    - state: The current state of the game.
    - depth: The maximum depth to search.
    - alpha: The best value that the maximizer currently can guarantee at that level or above.
    - beta: The best value that the minimizer currently can guarantee at that level or above.
    - maximizing_player: Boolean indicating if the current player is maximizing or minimizing.
    - evaluate_function: Function to evaluate the score of a given state.

    Returns:
    - The best score for the current player at the given state.
    """
    def search(current_state, remaining_depth, alpha_value, beta_value, maximizing, node_path):
        if remaining_depth == 0:
            score = evaluate_function(current_state)
            if trace is not None:
                trace.append(
                    {
                        "node_path": node_path,
                        "depth": len(node_path),
                        "player": "Max" if maximizing else "Min",
                        "event": "Leaf evaluation",
                        "score": score,
                    }
                )
            return score

        children = current_state.get_children()
        if not children:
            score = evaluate_function(current_state)
            if trace is not None:
                trace.append(
                    {
                        "node_path": node_path,
                        "depth": len(node_path),
                        "player": "Max" if maximizing else "Min",
                        "event": "Leaf evaluation",
                        "score": score,
                    }
                )
            return score

        if maximizing:
            max_eval = float('-inf')
            for index, child in enumerate(children):
                eval_value = search(
                    child,
                    remaining_depth - 1,
                    alpha_value,
                    beta_value,
                    False,
                    node_path + (index,),
                )
                max_eval = max(max_eval, eval_value)
                alpha_value = max(alpha_value, eval_value)
                if beta_value <= alpha_value:
                    pruned = len(children) - index - 1
                    if trace is not None:
                        trace.append(
                            {
                                "node_path": node_path,
                                "depth": len(node_path),
                                "player": "Max",
                                "event": "Beta cut-off",
                                "score": max_eval,
                                "pruned": pruned,
                            }
                        )
                    break
            if trace is not None:
                trace.append(
                    {
                        "node_path": node_path,
                        "depth": len(node_path),
                        "player": "Max",
                        "event": "Select maximum",
                        "score": max_eval,
                    }
                )
            return max_eval

        min_eval = float('inf')
        for index, child in enumerate(children):
            eval_value = search(
                child,
                remaining_depth - 1,
                alpha_value,
                beta_value,
                True,
                node_path + (index,),
            )
            min_eval = min(min_eval, eval_value)
            beta_value = min(beta_value, eval_value)
            if beta_value <= alpha_value:
                pruned = len(children) - index - 1
                if trace is not None:
                    trace.append(
                        {
                            "node_path": node_path,
                            "depth": len(node_path),
                            "player": "Min",
                            "event": "Alpha cut-off",
                            "score": min_eval,
                            "pruned": pruned,
                        }
                    )
                break
        if trace is not None:
            trace.append(
                {
                    "node_path": node_path,
                    "depth": len(node_path),
                    "player": "Min",
                    "event": "Select minimum",
                    "score": min_eval,
                }
            )
        return min_eval

    return search(state, depth, alpha, beta, maximizing_player, ())


def hillClimbing(state, evaluate_function):
    """
    Implements the hill climbing algorithm for optimization problems.

    Parameters:
    - state: The initial state of the problem.
    - evaluate_function: Function to evaluate the score of a given state.

    Returns:
    - The best state found after hill climbing.
    """
    current_state = state
    current_score = evaluate_function(current_state)

    while True:
        neighbors = current_state.get_neighbors()
        if not neighbors:
            break

        next_state = max(neighbors, key=evaluate_function)
        next_score = evaluate_function(next_state)

        if next_score <= current_score:
            break  # No better neighbor found

        current_state = next_state
        current_score = next_score

    return current_state

def simulatedAnnealing(state, evaluate_function, initial_temperature, cooling_rate, trace=None):
    """
    Implements the simulated annealing algorithm for optimization problems.

    Parameters:
    - state: The initial state of the problem.
    - evaluate_function: Function to evaluate the score of a given state.
    - initial_temperature: The starting temperature for the annealing process.
    - cooling_rate: The rate at which the temperature decreases.

    Returns:
    - The best state found after simulated annealing.
    """
    current_state = state
    current_score = evaluate_function(current_state)
    temperature = initial_temperature
    if trace is not None:
        trace.append(
            {
                "temperature": temperature,
                "current_state": current_state,
                "current_score": current_score,
                "candidate_state": None,
                "candidate_score": None,
                "accepted": None,
                "result_state": current_state,
                "result_score": current_score,
            }
        )

    while temperature > 1:
        neighbors = current_state.get_neighbors()
        if not neighbors:
            break

        previous_state = current_state
        previous_score = current_score
        next_state = random.choice(neighbors)
        next_score = evaluate_function(next_state)

        # Calculate acceptance probability
        if next_score > current_score:
            acceptance_probability = 1.0
        else:
            acceptance_probability = math.exp((next_score - current_score) / temperature)

        # Decide whether to accept the new state
        accepted = random.random() < acceptance_probability
        if accepted:
            current_state = next_state
            current_score = next_score

        if trace is not None:
            trace.append(
                {
                    "temperature": temperature,
                    "current_state": previous_state,
                    "current_score": previous_score,
                    "candidate_state": next_state,
                    "candidate_score": next_score,
                    "accepted": accepted,
                    "result_state": current_state,
                    "result_score": current_score,
                }
            )

        # Cool down the temperature
        temperature *= cooling_rate

    return current_state

def dijikstra(graph, start):
    import heapq

    visited = set()
    priority_queue = [(0, start)]  # (cost, vertex)
    result = []

    while priority_queue:
        cost, vertex = heapq.heappop(priority_queue)
        if vertex not in visited:
            visited.add(vertex)
            result.append((vertex, cost))
            for neighbor, edge_cost in graph[vertex].items():
                if neighbor not in visited:
                    heapq.heappush(priority_queue, (cost + edge_cost, neighbor))

    return result


def random_walk(graph, start, steps, trace=None):
    """
    Sample a uniform random walk through an adjacency-list graph.

    Returns the visited nodes, including start. A walk stops early if it
    reaches a node with no outgoing neighbors.
    """
    if not isinstance(graph, Mapping):
        raise ValueError("Graph must be a mapping of nodes to neighbors.")
    if start not in graph:
        raise ValueError("Start node must exist in the graph.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("Steps must be a non-negative integer.")

    adjacency = {}
    for node, raw_neighbors in graph.items():
        if isinstance(raw_neighbors, Mapping):
            neighbors = list(raw_neighbors)
        elif isinstance(raw_neighbors, (str, bytes)):
            raise ValueError("Each node's neighbors must be an iterable of nodes.")
        else:
            try:
                neighbors = list(raw_neighbors)
            except TypeError as error:
                raise ValueError("Each node's neighbors must be an iterable of nodes.") from error
        if any(neighbor not in graph for neighbor in neighbors):
            raise ValueError("Every neighbor must exist in the graph.")
        adjacency[node] = neighbors

    path = [start]
    current = start
    for step in range(1, steps + 1):
        neighbors = adjacency[current]
        if not neighbors:
            break
        next_node = random.choice(neighbors)
        if trace is not None:
            trace.append({
                "step": step,
                "current_node": current,
                "next_node": next_node,
            })
        path.append(next_node)
        current = next_node
    return path


def localBeamSearch(graph, start, beam_width, evaluate_function):
    """
    Implements the local beam search algorithm.

    Parameters:
    - graph: A dictionary representing the graph where keys are vertices and values are lists of neighbors.
    - start: The starting vertex for the search.
    - beam_width: The number of best states to keep at each level.
    - evaluate_function: Function that scores a state for selection.

    Returns:
    - A list of the best states found after the search.
    """
    current_states = [start]
    result = []

    while current_states:
        next_states = []
        for state in current_states:
            result.append(state)
            next_states.extend(graph[state])

        # Keep only the best 'beam_width' states
        current_states = sorted(next_states, key=lambda x: evaluate_function(x))[:beam_width]

    return result

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def has_cycle(head):
    slow = fast = head
    while fast and fast.next:
        slow = slow.next          # 1 step
        fast = fast.next.next     # 2 steps
        if slow == fast:
            return True          # cycle found
    return False                 # no cycle

def h_minimax(state, depth, maximizing_player, evaluate_function, heuristic_function=None):
    """
    Implements the heuristic minimax algorithm for two-player zero-sum games.

    Parameters:
    - state: The current game state.
    - depth: The maximum depth to search.
    - maximizing_player: Boolean indicating whether the current turn is maximizing.
    - evaluate_function: Function used to evaluate a state when no heuristic is supplied.
    - heuristic_function: Optional function used to estimate the value of a state.

    Returns:
    - The best score for the current player from the given state.
    """
    if depth == 0:
        if heuristic_function is not None:
            return heuristic_function(state)
        return evaluate_function(state)

    children = state.get_children() if hasattr(state, "get_children") else []
    if not children:
        if heuristic_function is not None:
            return heuristic_function(state)
        return evaluate_function(state)

    if maximizing_player:
        best_score = float('-inf')
        for child in children:
            score = h_minimax(child, depth - 1, False, evaluate_function, heuristic_function)
            best_score = max(best_score, score)
        return best_score

    best_score = float('inf')
    for child in children:
        score = h_minimax(child, depth - 1, True, evaluate_function, heuristic_function)
        best_score = min(best_score, score)
    return best_score

def beliefStateUpdate(prior_belief, observation, transition_model, observation_model, trace=None):
    """
    Updates the belief state based on the prior belief, observation, transition model, and observation model.

    Parameters:
    - prior_belief: A dictionary representing the prior belief state (state -> probability).
    - observation: The current observation.
    - transition_model: A function that takes a state and returns a dictionary of next states with their probabilities.
    - observation_model: A function that takes a state and an observation and returns the probability of that observation given the state.
    - trace: Optional list that receives the prediction and observation update steps.

    Returns:
    - A new belief state as a dictionary (state -> updated probability).
    """
    if not isinstance(prior_belief, dict):
        raise ValueError("Prior belief must be a dictionary.")
    if not prior_belief:
        raise ValueError("Prior belief must contain at least one state.")
    if not callable(transition_model):
        raise ValueError("Transition model must be callable.")
    if not callable(observation_model):
        raise ValueError("Observation model must be callable.")

    for probability in prior_belief.values():
        if (
            isinstance(probability, bool)
            or not isinstance(probability, numbers.Real)
            or not math.isfinite(probability)
            or probability < 0
        ):
            raise ValueError("Prior belief probabilities must be finite non-negative numbers.")
    if sum(prior_belief.values()) <= 0:
        raise ValueError("Prior belief must have a positive total probability.")

    predicted = {}
    for state, prior_probability in prior_belief.items():
        transitions = transition_model(state)
        if not isinstance(transitions, dict):
            raise ValueError("Transition model must return a dictionary.")
        for next_state, transition_probability in transitions.items():
            if (
                isinstance(transition_probability, bool)
                or not isinstance(transition_probability, numbers.Real)
                or not math.isfinite(transition_probability)
                or transition_probability < 0
            ):
                raise ValueError("Transition probabilities must be finite non-negative numbers.")
            predicted[next_state] = predicted.get(next_state, 0.0) + (
                prior_probability * transition_probability
            )

    updated = {}
    for state, probability in predicted.items():
        observation_probability = observation_model(state, observation)
        if (
            isinstance(observation_probability, bool)
            or not isinstance(observation_probability, numbers.Real)
            or not math.isfinite(observation_probability)
            or not 0 <= observation_probability <= 1
        ):
            raise ValueError(
                "Observation probabilities must be finite numbers between 0 and 1."
            )
        updated[state] = probability * observation_probability

    total_probability = sum(updated.values())
    if not math.isfinite(total_probability) or total_probability <= 0:
        raise ValueError("The observation has zero probability under the predicted belief.")

    result = {
        state: probability / total_probability
        for state, probability in updated.items()
    }
    if trace is not None:
        trace.append(
            {
                "observation": observation,
                "predicted_belief": dict(predicted),
                "updated_belief": dict(updated),
                "normalizer": total_probability,
                "result_belief": dict(result),
            }
        )
    return result


class BayesianNetwork:
    """A discrete Bayesian network with exact inference by enumeration."""

    def __init__(self, nodes):
        if not isinstance(nodes, dict) or not nodes:
            raise ValueError("A Bayesian network must contain at least one node.")

        self.nodes = {}
        self.parents = {}
        self.states = {}
        for variable, definition in nodes.items():
            if not isinstance(variable, str) or not variable:
                raise ValueError("Bayesian network variable names must be non-empty strings.")
            if not isinstance(definition, dict):
                raise ValueError(f"Definition for {variable} must be a dictionary.")
            parents = definition.get("parents", ())
            cpt = definition.get("cpt")
            if (
                not isinstance(parents, (list, tuple))
                or any(not isinstance(parent, str) or not parent for parent in parents)
                or len(set(parents)) != len(parents)
            ):
                raise ValueError(f"Parents for {variable} must be a sequence without duplicates.")
            if any(parent not in self.parents for parent in parents):
                raise ValueError(f"Parents of {variable} must appear earlier in topological order.")
            if not isinstance(cpt, dict) or not cpt:
                raise ValueError(f"Conditional probability table for {variable} must not be empty.")

            expected_parent_rows = set(product(*(self.states[parent] for parent in parents)))
            if not parents:
                expected_parent_rows = {()}
            if set(cpt) != expected_parent_rows:
                raise ValueError(
                    f"Conditional probability table for {variable} must contain every parent-value combination."
                )

            first_distribution = next(iter(cpt.values()))
            if not isinstance(first_distribution, dict) or not first_distribution:
                raise ValueError(f"Each probability row for {variable} must be a non-empty dictionary.")
            states = tuple(first_distribution)
            for parent_values, distribution in cpt.items():
                if not isinstance(parent_values, tuple) or len(parent_values) != len(parents):
                    raise ValueError(f"Parent-value keys for {variable} must be tuples matching its parents.")
                if not isinstance(distribution, dict) or set(distribution) != set(states):
                    raise ValueError(f"Every probability row for {variable} must use the same states.")
                probabilities = list(distribution.values())
                if any(
                    isinstance(probability, bool)
                    or not isinstance(probability, numbers.Real)
                    or not math.isfinite(probability)
                    or not 0 <= probability <= 1
                    for probability in probabilities
                ):
                    raise ValueError(f"Probabilities for {variable} must be finite values between 0 and 1.")
                if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Probabilities for each {variable} row must sum to 1.")

            self.nodes[variable] = cpt
            self.parents[variable] = tuple(parents)
            self.states[variable] = states

    def query(self, variable, evidence=None):
        """Return the posterior distribution for a variable given observed values."""
        if variable not in self.nodes:
            raise ValueError(f"Unknown query variable: {variable}.")
        if evidence is None:
            evidence = {}
        if not isinstance(evidence, dict):
            raise ValueError("Evidence must be a dictionary of variable-value pairs.")
        for observed_variable, observed_value in evidence.items():
            if observed_variable not in self.nodes:
                raise ValueError(f"Unknown evidence variable: {observed_variable}.")
            if observed_value not in self.states[observed_variable]:
                raise ValueError(f"Unknown state for evidence variable {observed_variable}: {observed_value}.")

        probabilities = dict.fromkeys(self.states[variable], 0.0)
        variables = tuple(self.nodes)
        for values in product(*(self.states[name] for name in variables)):
            assignment = dict(zip(variables, values))
            if any(assignment[name] != value for name, value in evidence.items()):
                continue
            joint_probability = 1.0
            for name in variables:
                parent_values = tuple(assignment[parent] for parent in self.parents[name])
                joint_probability *= self.nodes[name][parent_values][assignment[name]]
            probabilities[assignment[variable]] += joint_probability

        normalizer = sum(probabilities.values())
        if normalizer <= 0:
            raise ValueError("The evidence has zero probability under this Bayesian network.")
        return {state: probability / normalizer for state, probability in probabilities.items()}

class SAGEConv(nn.Module):
    """Mean aggregation + concatenation + linear projection."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(2 * in_channels, out_channels)

    def forward(self, x, edge_index):
        src, dst = edge_index
        num_nodes = x.size(0)
        neighbor_sum = torch.zeros_like(x)
        neighbor_sum.index_add_(0, dst, x[src])  # sum neighbor features
        degree = torch.bincount(dst, minlength=num_nodes).to(x.dtype).clamp_min(1)
        neighbor_mean = neighbor_sum / degree.unsqueeze(1)  # mean over neighbors
        combined = torch.cat((x, neighbor_mean), dim=1)  # concat self + neighbors
        return self.linear(combined)

class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden, out_channels, num_layers=2, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            SAGEConv(in_channels if i==0 else hidden, hidden) for i in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.out_channels = out_channels

    def forward(self, x, edge_index):
        h = x
        for layer in self.layers:
            h = layer(h, edge_index)
            h = self.dropout(h)
        return h


def _knn_latex_value(value):
    return format(value, ".6g")


def _knn_distance_details(point, query, metric, p):
    values = [_knn_latex_value(value) for value in point]
    query_values = [_knn_latex_value(value) for value in query]
    differences = [abs(x - y) for x, y in zip(point, query)]
    difference_terms = [
        f"({point_value}-{query_value})"
        for point_value, query_value in zip(values, query_values)
    ]
    if metric == "euclidean":
        distance = math.sqrt(sum(difference ** 2 for difference in differences))
        formula = r"d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}"
        calculation = (
            r"\sqrt{" + "+".join(f"{term}^2" for term in difference_terms)
            + r"}=" + _knn_latex_value(distance)
        )
        return distance, formula, calculation
    if metric == "manhattan":
        distance = sum(differences)
        formula = r"d(x,y)=\sum_{i=1}^{n}|x_i-y_i|"
        calculation = (
            r"\sum " + "+".join(f"|{term}|" for term in difference_terms)
            + "=" + _knn_latex_value(distance)
        )
        return distance, formula, calculation
    if metric == "minkowski":
        distance = sum(difference ** p for difference in differences) ** (1 / p)
        formula = r"d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{1/p}"
        terms = "+".join(
            f"|{term}|^{_knn_latex_value(p)}" for term in difference_terms
        )
        calculation = (
            r"\left(" + terms + r"\right)^{1/" + _knn_latex_value(p) + r"}="
            + _knn_latex_value(distance)
        )
        return distance, formula, calculation
    if metric == "chebyshev":
        distance = max(differences)
        formula = r"d(x,y)=\max_i|x_i-y_i|"
        calculation = (
            r"\max\left("
            + ",".join(f"|{term}|" for term in difference_terms)
            + r"\right)=" + _knn_latex_value(distance)
        )
        return distance, formula, calculation

    point_norm = math.sqrt(sum(value ** 2 for value in point))
    query_norm = math.sqrt(sum(value ** 2 for value in query))
    if point_norm == 0 or query_norm == 0:
        distance = 0.0 if point_norm == query_norm else 1.0
        formula = r"d_{\cos}(x,y)=1-\frac{x\cdot y}{\|x\|_2\|y\|_2}"
        calculation = (
            r"\text{zero-vector convention: }d_{\cos}="
            + _knn_latex_value(distance)
        )
        return distance, formula, calculation
    similarity = sum(x * y for x, y in zip(point, query)) / (point_norm * query_norm)
    similarity = max(-1.0, min(1.0, similarity))
    distance = 1.0 - similarity
    dot_terms = "+".join(
        f"({point_value}\\times{query_value})"
        for point_value, query_value in zip(values, query_values)
    )
    point_norm_terms = "+".join(f"({value})^2" for value in values)
    query_norm_terms = "+".join(f"({value})^2" for value in query_values)
    formula = r"d_{\cos}(x,y)=1-\frac{x\cdot y}{\|x\|_2\|y\|_2}"
    calculation = (
        r"1-\frac{" + dot_terms + r"}{\sqrt{" + point_norm_terms
        + r"}\sqrt{" + query_norm_terms + r"}}="
        + _knn_latex_value(distance)
    )
    return distance, formula, calculation


def kNearestNeighbors(data, query_point, k, trace=None, metric="euclidean", p=3.0):
    """
    Implements k-Nearest Neighbors using the selected distance metric.

    Parameters:
    - data: A list of tuples where each tuple contains a point and its label (point, label).
    - query_point: The point for which we want to find the nearest neighbors.
    - k: The number of nearest neighbors to find.
    - metric: 'euclidean', 'manhattan', 'minkowski', 'cosine', or 'chebyshev'.
      Cosine distance is calculated as one minus cosine similarity.
    - p: The Minkowski order, which must be at least 1.

    Returns:
    - A list of the k nearest neighbors' labels.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not data:
        raise ValueError("Training data must not be empty.")
    if k > len(data):
        raise ValueError("k cannot exceed the number of training samples.")
    query = list(query_point)
    if not query:
        raise ValueError("Points must contain at least one coordinate.")
    if not isinstance(metric, str):
        raise ValueError("Unknown distance metric.")
    metric = metric.lower().replace(" ", "_").replace("-", "_")
    if metric == "cosine_similarity":
        metric = "cosine"
    if metric not in {"euclidean", "manhattan", "minkowski", "cosine", "chebyshev"}:
        raise ValueError(f"Unknown distance metric: {metric}.")
    if metric == "minkowski" and (
        isinstance(p, bool)
        or not isinstance(p, (int, float))
        or not math.isfinite(p)
        or p < 1
    ):
        raise ValueError("Minkowski p must be a finite number greater than or equal to 1.")

    distances = []
    for index, (point, label) in enumerate(data):
        point = list(point)
        if len(point) != len(query):
            raise ValueError("Training points and the query must have matching dimensions.")
        distance, formula, calculation = _knn_distance_details(
            point, query, metric, p
        )
        distances.append((distance, index, point, label, formula, calculation))
    distances.sort(key=lambda item: (item[0], item[1]))
    k_nearest_neighbors = distances[:k]

    if trace is not None:
        trace.extend(
            {
                "rank": rank,
                "point": point,
                "label": label,
                "distance": distance,
                "formula": formula,
                "calculation": calculation,
            }
            for rank, (distance, _, point, label, formula, calculation)
            in enumerate(distances, start=1)
        )

    # Extract the labels of the k nearest neighbors
    labels = [label for _, _, _, label, _, _ in k_nearest_neighbors]
    return _majority_label(labels)


def self_training(labeled_data, unlabeled_data, k=3, confidence_threshold=0.8,
                  max_iterations=10, trace=None):
    """
    Iteratively pseudo-label unlabeled points using a k-nearest-neighbor model.

    labeled_data contains (point, label) pairs. The returned list contains one
    predicted label per unlabeled point, or None when its confidence never
    reaches confidence_threshold.
    """
    if not labeled_data:
        raise ValueError("Labeled data must not be empty.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, numbers.Real)
        or not math.isfinite(confidence_threshold)
        or not 0 <= confidence_threshold <= 1
    ):
        raise ValueError("Confidence threshold must be between 0 and 1.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError("Maximum iterations must be a non-negative integer.")

    training_data = []
    feature_count = None
    for sample in labeled_data:
        if not isinstance(sample, (list, tuple)) or len(sample) != 2:
            raise ValueError("Each labeled sample must contain a point and label.")
        point, label = list(sample[0]), sample[1]
        if not point or label is None:
            raise ValueError("Labeled points must have features and non-None labels.")
        if feature_count is None:
            feature_count = len(point)
        if len(point) != feature_count:
            raise ValueError("All points must have the same number of features.")
        training_data.append((point, label))

    unlabeled_points = [list(point) for point in unlabeled_data]
    if any(not point or len(point) != feature_count for point in unlabeled_points):
        raise ValueError("All points must have the same non-zero number of features.")

    predictions = [None] * len(unlabeled_points)
    remaining = set(range(len(unlabeled_points)))
    for iteration in range(1, max_iterations + 1):
        accepted = []
        neighbor_count = min(k, len(training_data))
        for index in sorted(remaining):
            neighbors = []
            predicted_label = kNearestNeighbors(
                training_data,
                unlabeled_points[index],
                neighbor_count,
                trace=neighbors,
            )
            votes = Counter(item["label"] for item in neighbors[:neighbor_count])
            confidence = max(votes.values()) / neighbor_count
            is_accepted = confidence >= confidence_threshold
            if trace is not None:
                trace.append({
                    "iteration": iteration,
                    "point_index": index,
                    "point": unlabeled_points[index],
                    "predicted_label": predicted_label,
                    "confidence": confidence,
                    "accepted": is_accepted,
                })
            if is_accepted:
                accepted.append((index, predicted_label))

        if not accepted:
            break
        for index, label in accepted:
            predictions[index] = label
            training_data.append((unlabeled_points[index], label))
            remaining.remove(index)

    return predictions


def sequential_covering(X, y, target_class, max_rules=None, trace=None):
    """
    Learn a target-class rule set using greedy sequential covering.

    Rules are conjunctions of exact feature-value tests represented as
    dictionaries with ``conditions`` and ``prediction`` fields. Each rule
    covers positive examples not already covered by an earlier rule.
    """
    try:
        samples = [list(sample) for sample in X]
    except TypeError as error:
        raise ValueError("X must be a non-empty two-dimensional sequence.") from error
    labels = list(y)
    if not samples or not samples[0] or len(samples) != len(labels):
        raise ValueError("X and y must contain matching, non-empty samples.")
    feature_count = len(samples[0])
    if any(len(sample) != feature_count for sample in samples):
        raise ValueError("All samples must have the same number of features.")
    if max_rules is not None and (
        isinstance(max_rules, bool) or not isinstance(max_rules, int) or max_rules < 0
    ):
        raise ValueError("Maximum rules must be a non-negative integer.")

    def values_match(value, candidate):
        try:
            return bool(value == candidate)
        except (TypeError, ValueError):
            return False

    positive_indices = {
        index for index, label in enumerate(labels)
        if values_match(label, target_class)
    }
    negative_indices = set(range(len(samples))) - positive_indices
    uncovered_positive = set(positive_indices)
    rules = []

    while uncovered_positive and (max_rules is None or len(rules) < max_rules):
        rule_positive = set(uncovered_positive)
        rule_negative = set(negative_indices)
        available_features = set(range(feature_count))
        conditions = []

        while rule_negative and available_features:
            best = None
            for feature in sorted(available_features):
                candidates = []
                for sample in samples:
                    value = sample[feature]
                    if not any(values_match(value, existing) for existing in candidates):
                        candidates.append(value)
                for value in candidates:
                    matched_positive = {
                        index for index in rule_positive
                        if values_match(samples[index][feature], value)
                    }
                    matched_negative = {
                        index for index in rule_negative
                        if values_match(samples[index][feature], value)
                    }
                    if not matched_positive:
                        continue
                    precision = len(matched_positive) / (
                        len(matched_positive) + len(matched_negative)
                    )
                    score = (precision, len(matched_positive), -len(matched_negative))
                    if best is None or score > best[0]:
                        best = (score, feature, value, matched_positive, matched_negative)

            if best is None:
                break
            _, feature, value, rule_positive, rule_negative = best
            conditions.append((feature, value))
            available_features.remove(feature)

        if not rule_positive:
            break
        rule = {"conditions": conditions, "prediction": target_class}
        rules.append(rule)
        uncovered_positive.difference_update(rule_positive)
        if trace is not None:
            trace.append({
                "rule": rule,
                "positive_coverage": len(rule_positive),
                "negative_coverage": len(rule_negative),
                "uncovered_positives": len(uncovered_positive),
            })

    return rules


def euclideanAlgorithm(data, query_point):
    """
    Implements a simple nearest neighbor search using Euclidean distance.

    Parameters:
    - data: A list of tuples where each tuple contains a point and its label (point, label).
    - query_point: The point for which we want to find the nearest neighbor.

    Returns:
    - The label of the nearest neighbor.
    """
    if not data:
        raise ValueError("Training data must not be empty.")
    query = list(query_point)

    def distance(point):
        point = list(point)
        if len(point) != len(query):
            raise ValueError("Training points and the query must have matching dimensions.")
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(point, query)))

    nearest_neighbor = min(data, key=lambda item: distance(item[0]))
    return nearest_neighbor[1]

def binaryGCDAlgorithm(a, b):
    """
    Implements the binary GCD algorithm (Stein's algorithm) to compute the greatest common divisor of two integers.

    Parameters:
    - a: First integer.
    - b: Second integer.

    Returns:
    - The greatest common divisor of a and b.
    """
    if isinstance(a, bool) or not isinstance(a, int) or isinstance(b, bool) or not isinstance(b, int):
        raise ValueError("Both inputs must be integers.")
    a = abs(a)
    b = abs(b)
    if a == 0:
        return b
    if b == 0:
        return a

    # Find the greatest power of 2 that divides both a and b
    shift = 0
    while ((a | b) & 1) == 0:
        a >>= 1
        b >>= 1
        shift += 1

    while (a & 1) == 0:
        a >>= 1

    while b != 0:
        while (b & 1) == 0:
            b >>= 1

        if a > b:
            a, b = b, a

        b -= a

    return a << shift

def huntsAlgorithm(graph, start):
    """
    Implements Hunt's algorithm for finding the shortest path in a graph.

    Parameters:
    - graph: A dictionary representing the graph where keys are vertices and values are lists of tuples (neighbor, weight).
    - start: The starting vertex for the search.

    Returns:
    - A dictionary mapping each vertex to its shortest distance from the start vertex.
    """
    import heapq

    distances = {vertex: float('inf') for vertex in graph}
    distances[start] = 0
    priority_queue = [(0, start)]  # (distance, vertex)

    while priority_queue:
        current_distance, current_vertex = heapq.heappop(priority_queue)

        if current_distance > distances[current_vertex]:
            continue

        for neighbor, weight in graph[current_vertex]:
            distance = current_distance + weight

            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heapq.heappush(priority_queue, (distance, neighbor))

    return distances

def bagging(data, labels, base_learner, n_estimators):
    """
    Implements the bagging ensemble method.

    Parameters:
    - data: A list of feature vectors (list of lists).
    - labels: A list of labels corresponding to the feature vectors.
    - base_learner: A function that takes data and labels and returns a trained model.
    - n_estimators: The number of base learners to train.

    Returns:
    - A list of trained base learners.
    """
    from random import choices

    models = []
    for _ in range(n_estimators):
        # Create a bootstrap sample
        indices = choices(range(len(data)), k=len(data))
        bootstrapped_data = [data[i] for i in indices]
        bootstrapped_labels = [labels[i] for i in indices]
        # Train the base learner on the bootstrap sample
        model = base_learner(bootstrapped_data, bootstrapped_labels)
        models.append(model)

    return models

class DecisionTree:
    """A small classification tree used by the RandomForest implementation."""

    def __init__(self, max_depth=None, criterion="gini"):
        if max_depth is not None and (
            isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0
        ):
            raise ValueError("Maximum depth must be a non-negative integer.")
        if not isinstance(criterion, str) or criterion not in {"gini", "entropy"}:
            raise ValueError("Criterion must be either 'gini' or 'entropy'.")
        self.max_depth = max_depth
        self.criterion = criterion
        self.tree = None
        self.classes_ = []

    def fit(self, X, y):
        rows, labels = _validated_training_data(X, y)
        self.classes_ = sorted(set(labels), key=str)

        def impurity(counts, sample_count):
            probabilities = [count / sample_count for count in counts.values()]
            if self.criterion == "entropy":
                return -sum(probability * math.log2(probability) for probability in probabilities)
            return 1 - sum(probability ** 2 for probability in probabilities)

        def build(indices, depth):
            counts = {}
            for index in indices:
                counts[labels[index]] = counts.get(labels[index], 0) + 1
            majority = _majority_label([labels[index] for index in indices])
            node_data = {
                "samples": len(indices),
                "counts": counts,
                "impurity": impurity(counts, len(indices)),
            }
            if len(counts) == 1 or (self.max_depth is not None and depth >= self.max_depth):
                return dict(node_data, value=majority)

            parent_impurity = node_data["impurity"]
            best_gain, best_split = 0, None
            for feature in range(len(rows[0])):
                try:
                    values = sorted({float(rows[index][feature]) for index in indices})
                except (TypeError, ValueError):
                    continue
                for left_value, right_value in zip(values, values[1:]):
                    threshold = (left_value + right_value) / 2
                    left = [i for i in indices if float(rows[i][feature]) <= threshold]
                    right = [i for i in indices if float(rows[i][feature]) > threshold]
                    if not left or not right:
                        continue
                    weighted_impurity = 0
                    for subset in (left, right):
                        subset_counts = {}
                        for index in subset:
                            subset_counts[labels[index]] = subset_counts.get(labels[index], 0) + 1
                        weighted_impurity += len(subset) / len(indices) * impurity(
                            subset_counts, len(subset)
                        )
                    gain = parent_impurity - weighted_impurity
                    if gain > best_gain:
                        best_gain, best_split = gain, (feature, threshold, left, right)

            if best_split is None:
                return dict(node_data, value=majority)
            feature, threshold, left, right = best_split
            return dict(node_data, **{
                "feature": feature,
                "threshold": threshold,
                "left": build(left, depth + 1),
                "right": build(right, depth + 1),
            })

        self.tree = build(list(range(len(rows))), 0)
        return self

    def predict(self, X):
        rows = X.tolist() if hasattr(X, "tolist") else list(X)
        if self.tree is None:
            raise ValueError("The decision tree must be fitted before prediction.")

        def classify(row):
            node = self.tree
            while "value" not in node:
                node = node["left"] if float(row[node["feature"]]) <= node["threshold"] else node["right"]
            return node["value"]

        return np.asarray([classify(row) for row in rows])

    def get_depth(self):
        if self.tree is None:
            raise ValueError("The decision tree must be fitted before inspecting it.")

        def depth(node):
            if "value" in node:
                return 0
            return 1 + max(depth(node["left"]), depth(node["right"]))

        return depth(self.tree)

    def get_n_leaves(self):
        if self.tree is None:
            raise ValueError("The decision tree must be fitted before inspecting it.")

        def count(node):
            if "value" in node:
                return 1
            return count(node["left"]) + count(node["right"])

        return count(self.tree)

    def score(self, X, y):
        predictions = self.predict(X).tolist()
        targets = y.tolist() if hasattr(y, "tolist") else list(y)
        if not targets or len(predictions) != len(targets):
            raise ValueError("X and y must contain the same non-zero number of samples.")
        return sum(prediction == target for prediction, target in zip(predictions, targets)) / len(targets)


def trainDecisionTreeClassifier(data, labels, max_depth=3, criterion="gini"):
    """Train a classification tree using Gini impurity or entropy and numeric splits."""
    return DecisionTree(max_depth=max_depth, criterion=criterion).fit(data, labels)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=5, bootstrap=True):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.bootstrap = bootstrap
        self.trees = []

    def _bootstrap_sample(self, X, y):
        import numpy as np

        n = X.shape[0]
        indices = np.random.choice(n, size=n, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
        rows, labels = _validated_training_data(X, y)
        if isinstance(self.n_estimators, bool) or not isinstance(self.n_estimators, int) or self.n_estimators < 1:
            raise ValueError("Number of estimators must be a positive integer.")
        self.trees = []
        for _ in range(self.n_estimators):
            if self.bootstrap:
                indices = [random.randrange(len(rows)) for _ in rows]
                X_boot = [rows[index] for index in indices]
                y_boot = [labels[index] for index in indices]
            else:
                X_boot, y_boot = rows, labels
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
        self.classes_ = list(dict.fromkeys(labels))
        return self

    def predict(self, X):
        if not self.trees:
            raise ValueError("The random forest must be fitted before prediction.")
        predictions = [tree.predict(X).tolist() for tree in self.trees]
        return np.asarray(
            [
                _majority_label([tree_prediction[index] for tree_prediction in predictions])
                for index in range(len(predictions[0]))
            ]
        )

def iterativeDichotomiser3(data, labels, depth=0, max_depth=None):
    """
    Implements the Iterative Dichotomiser 3 (ID3) algorithm for decision tree learning.

    Parameters:
    - data: A list of feature vectors (list of lists).
    - labels: A list of labels corresponding to the feature vectors.
    - depth: The current depth of the tree (used for recursion).
    - max_depth: The maximum depth of the tree (optional).

    Returns:
    - A decision tree represented as a nested dictionary.
    """
    rows, targets = _validated_training_data(data, labels)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("Depth must be a non-negative integer.")
    if max_depth is not None and (
        isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0
    ):
        raise ValueError("Maximum depth must be a non-negative integer.")

    def entropy(values):
        counts = Counter(values)
        total = len(values)
        return -sum((count / total) * math.log2(count / total) for count in counts.values())

    def build(subset, subset_labels, current_depth, available_features):
        majority = _majority_label(subset_labels)
        if (
            len(set(subset_labels)) == 1
            or not available_features
            or (max_depth is not None and current_depth >= max_depth)
        ):
            return majority

        parent_entropy = entropy(subset_labels)
        best_feature = None
        best_gain = 0.0
        best_groups = None
        for feature in available_features:
            groups = {}
            for row, label in zip(subset, subset_labels):
                groups.setdefault(row[feature], []).append((row, label))
            weighted_entropy = sum(
                len(group) / len(subset_labels) * entropy([label for _, label in group])
                for group in groups.values()
            )
            gain = parent_entropy - weighted_entropy
            if gain > best_gain:
                best_feature, best_gain, best_groups = feature, gain, groups

        if best_feature is None:
            return majority
        remaining = [feature for feature in available_features if feature != best_feature]
        branches = {
            value: build(
                [row for row, _ in group],
                [label for _, label in group],
                current_depth + 1,
                remaining,
            )
            for value, group in best_groups.items()
        }
        return {"feature": best_feature, "branches": branches, "default": majority}

    return build(rows, targets, depth, list(range(len(rows[0]))))

def CART(data, labels, depth=0, max_depth=None):
    """
    Implements the Classification and Regression Trees (CART) algorithm for decision tree learning.

    Parameters:
    - data: A list of feature vectors (list of lists).
    - labels: A list of labels corresponding to the feature vectors.
    - depth: The current depth of the tree (used for recursion).
    - max_depth: The maximum depth of the tree (optional).

    Returns:
    - A decision tree represented as a nested dictionary.
    """
    return _cart_classification_tree(data, labels, depth, max_depth)


def _validated_training_data(data, labels):
    rows = data.tolist() if hasattr(data, "tolist") else list(data)
    targets = labels.tolist() if hasattr(labels, "tolist") else list(labels)
    if not rows or not targets:
        raise ValueError("Training data and labels must not be empty.")
    if len(rows) != len(targets):
        raise ValueError("Training data and labels must have the same length.")
    if not rows[0]:
        raise ValueError("Training data must contain at least one feature.")
    feature_count = len(rows[0])
    if any(len(row) != feature_count for row in rows):
        raise ValueError("All training rows must have the same number of features.")
    try:
        for label in targets:
            hash(label)
    except TypeError as error:
        raise ValueError("Labels must be hashable.") from error
    return rows, targets


def _majority_label(labels):
    counts = Counter(labels)
    return max(counts, key=counts.get)


def _cart_classification_tree(data, labels, depth=0, max_depth=None):
    rows, targets = _validated_training_data(data, labels)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("Depth must be a non-negative integer.")
    if max_depth is not None and (
        isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0
    ):
        raise ValueError("Maximum depth must be a non-negative integer.")

    def gini(values):
        counts = Counter(values)
        return 1 - sum((count / len(values)) ** 2 for count in counts.values())

    def build(indices, current_depth):
        current_labels = [targets[index] for index in indices]
        majority = _majority_label(current_labels)
        if (
            len(set(current_labels)) == 1
            or (max_depth is not None and current_depth >= max_depth)
        ):
            return majority

        parent_impurity = gini(current_labels)
        best_split = None
        best_gain = 0.0
        for feature in range(len(rows[0])):
            try:
                values = sorted({float(rows[index][feature]) for index in indices})
            except (TypeError, ValueError):
                continue
            for left_value, right_value in zip(values, values[1:]):
                threshold = (left_value + right_value) / 2
                left = [index for index in indices if float(rows[index][feature]) <= threshold]
                right = [index for index in indices if float(rows[index][feature]) > threshold]
                if not left or not right:
                    continue
                weighted = (
                    len(left) / len(indices) * gini([targets[index] for index in left])
                    + len(right) / len(indices) * gini([targets[index] for index in right])
                )
                gain = parent_impurity - weighted
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold, left, right)

        if best_split is None:
            return majority
        feature, threshold, left, right = best_split
        return {
            "feature": feature,
            "threshold": threshold,
            "left": build(left, current_depth + 1),
            "right": build(right, current_depth + 1),
            "default": majority,
        }

    return build(list(range(len(rows))), depth)

def gradientDescent(gradient_function, initial_point, learning_rate, iterations, trace=None):
    """
    Implements the gradient descent optimization algorithm.

    Parameters:
    - gradient_function: A function that computes the gradient at a given point.
    - initial_point: The starting point for the optimization.
    - learning_rate: The step size for each iteration.
    - iterations: The number of iterations to perform.
    - trace: Optional list to receive the initial point and each updated point.

    Returns:
    - The optimized point after performing gradient descent.
    """
    if not callable(gradient_function):
        raise ValueError("Gradient function must be callable.")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, numbers.Real)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Learning rate must be a positive finite number.")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("Iterations must be a non-negative integer.")

    scalar_point = isinstance(initial_point, numbers.Real) and not isinstance(initial_point, bool)
    if scalar_point:
        point = initial_point
        if not math.isfinite(point):
            raise ValueError("Initial point must contain finite numbers.")
        if trace is not None:
            trace.append(point)

        for _ in range(iterations):
            gradient = gradient_function(point)
            if isinstance(gradient, (list, tuple)) and len(gradient) == 1:
                gradient = gradient[0]
            if (
                isinstance(gradient, bool)
                or not isinstance(gradient, numbers.Real)
                or not math.isfinite(gradient)
            ):
                raise ValueError("Gradient function must return a finite number.")
            point -= learning_rate * gradient
            if not math.isfinite(point):
                raise ValueError("Gradient descent produced a non-finite point.")
            if trace is not None:
                trace.append(point)
        return point

    if not isinstance(initial_point, (list, tuple)):
        raise ValueError("Initial point must be a number or a list/tuple of numbers.")
    if not initial_point:
        raise ValueError("Initial point must contain at least one number.")

    point = list(initial_point)
    for coordinate in point:
        if (
            isinstance(coordinate, bool)
            or not isinstance(coordinate, numbers.Real)
            or not math.isfinite(coordinate)
        ):
            raise ValueError("Initial point must contain finite numbers.")
    if trace is not None:
        trace.append(point.copy())

    for _ in range(iterations):
        gradient = gradient_function(point)
        if not isinstance(gradient, (list, tuple)) or len(gradient) != len(point):
            raise ValueError("Gradient function must return one value per coordinate.")
        updated = []
        for coordinate, component in zip(point, gradient):
            if (
                isinstance(component, bool)
                or not isinstance(component, numbers.Real)
                or not math.isfinite(component)
            ):
                raise ValueError("Gradient function must return finite numbers.")
            next_coordinate = coordinate - learning_rate * component
            if not math.isfinite(next_coordinate):
                raise ValueError("Gradient descent produced a non-finite point.")
            updated.append(next_coordinate)
        point = updated
        if trace is not None:
            trace.append(point.copy())

    return tuple(point) if isinstance(initial_point, tuple) else point

def stochasticGradientDescent(gradient_function, initial_point, learning_rate, iterations):
    """
    Implements the stochastic gradient descent optimization algorithm.

    Parameters:
    - gradient_function: A function that computes the gradient at a given point.
    - initial_point: The starting point for the optimization.
    - learning_rate: The step size for each iteration.
    - iterations: The number of iterations to perform.

    Returns:
    - The optimized point after performing stochastic gradient descent.
    """
    if not callable(gradient_function):
        raise ValueError("Gradient function must be callable.")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, numbers.Real)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Learning rate must be a positive finite number.")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("Iterations must be a non-negative integer.")
    if not isinstance(initial_point, (list, tuple)) or not initial_point:
        raise ValueError("Initial point must be a non-empty list or tuple.")

    point = list(initial_point)
    for coordinate in point:
        if isinstance(coordinate, numbers.Real):
            if isinstance(coordinate, bool) or not math.isfinite(coordinate):
                raise ValueError("Initial point must contain finite numbers.")
        elif not isinstance(coordinate, (list, tuple)) or not coordinate:
            raise ValueError("Data points must be numbers or non-empty lists/tuples.")

    for _ in range(iterations):
        index = random.randrange(len(point))
        sampled_point = point[index]
        gradient = gradient_function(sampled_point)

        if isinstance(sampled_point, numbers.Real) and not isinstance(sampled_point, bool):
            if (
                isinstance(gradient, (list, tuple))
                and len(gradient) == 1
            ):
                gradient = gradient[0]
            if (
                isinstance(gradient, bool)
                or not isinstance(gradient, numbers.Real)
                or not math.isfinite(gradient)
            ):
                raise ValueError("Gradient function must return a finite number.")
            point[index] = sampled_point - learning_rate * gradient
        else:
            if not isinstance(sampled_point, (list, tuple)):
                raise ValueError("Data points must be numbers or lists/tuples of numbers.")
            if not isinstance(gradient, (list, tuple)) or len(gradient) != len(sampled_point):
                raise ValueError("Gradient function must return one value per coordinate.")
            updated = []
            for coordinate, component in zip(sampled_point, gradient):
                if (
                    isinstance(coordinate, bool)
                    or not isinstance(coordinate, numbers.Real)
                    or not math.isfinite(coordinate)
                    or
                    isinstance(component, bool)
                    or not isinstance(component, numbers.Real)
                    or not math.isfinite(component)
                ):
                    raise ValueError("Data points and gradients must contain finite numbers.")
                next_coordinate = coordinate - learning_rate * component
                if not math.isfinite(next_coordinate):
                    raise ValueError("Stochastic gradient descent produced a non-finite point.")
                updated.append(next_coordinate)
            point[index] = tuple(updated) if isinstance(sampled_point, tuple) else updated

    return tuple(point) if isinstance(initial_point, tuple) else point

def decisionTreeLearning(data, labels, depth=0, max_depth=None):
    """
    Implements a generic decision tree learning algorithm.

    Parameters:
    - data: A list of feature vectors (list of lists).
    - labels: A list of labels corresponding to the feature vectors.
    - depth: The current depth of the tree (used for recursion).
    - max_depth: The maximum depth of the tree (optional).

    Returns:
    - A decision tree represented as a nested dictionary.
    """
    return _cart_classification_tree(data, labels, depth, max_depth)

import numpy as np

class DecisionStump:
    """
    A simple weak learner: decision stump (one-level decision tree).
    It classifies based on a single feature threshold.
    """
    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.polarity = 1
        self.alpha = None  # Weight assigned by AdaBoost

    def predict(self, X):
        n_samples = X.shape[0]
        predictions = np.ones(n_samples)
        if self.polarity == 1:
            predictions[X[:, self.feature_index] < self.threshold] = -1
        else:
            predictions[X[:, self.feature_index] >= self.threshold] = -1
        return predictions

class AdaBoost:
    """
    AdaBoost implementation using decision stumps as weak learners.
    """
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.stumps = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # Initialize weights equally
        w = np.full(n_samples, 1 / n_samples)

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            min_error = float('inf')

            # Find best stump for current weights
            for feature_idx in range(n_features):
                feature_values = X[:, feature_idx]
                thresholds = np.unique(feature_values)
                for threshold in thresholds:
                    for polarity in [1, -1]:
                        predictions = np.ones(n_samples)
                        if polarity == 1:
                            predictions[feature_values < threshold] = -1
                        else:
                            predictions[feature_values >= threshold] = -1

                        # Calculate weighted error
                        error = np.sum(w[y != predictions])

                        if error < min_error:
                            min_error = error
                            stump.polarity = polarity
                            stump.threshold = threshold
                            stump.feature_index = feature_idx

            # Compute alpha (learner weight)
            epsilon = 1e-10  # Avoid division by zero
            stump.alpha = 0.5 * np.log((1 - min_error) / (min_error + epsilon))

            # Update weights
            predictions = stump.predict(X)
            w *= np.exp(-stump.alpha * y * predictions)
            w /= np.sum(w)  # Normalize

            self.stumps.append(stump)

    def predict(self, X):
        # Aggregate predictions from all stumps
        stump_preds = [stump.alpha * stump.predict(X) for stump in self.stumps]
        final_pred = np.sign(np.sum(stump_preds, axis=0))
        return final_pred

import numpy as np

def gradient_boosting(X, y, n_estimators=10, learning_rate=0.1, max_depth=3):
    from sklearn.tree import DecisionTreeRegressor

    # Normalize for stability
    X = np.float32(X)
    y = np.float32(y)

    # Initial prediction (mean)
    predictions = np.full(X.shape[0], np.mean(y))

    for i in range(n_estimators):
        # Compute residuals (negative gradient for squared loss)
        residuals = y - predictions

        # Fit weak learner to residuals
        tree = DecisionTreeRegressor(max_depth=max_depth, random_state=0)
        tree.fit(X, residuals)

        # Update predictions
        predictions += learning_rate * tree.predict(X)

    return predictions

import numpy as np

# -----------------------------
# Simple CART Regression Tree
# -----------------------------
class RegressionTree:
    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        # Stop conditions
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return np.mean(y)

        # Find best split
        best_feat, best_thresh, best_loss = None, None, float('inf')
        for feat_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feat_idx])
            for thresh in thresholds:
                left_mask = X[:, feat_idx] <= thresh
                right_mask = ~left_mask
                if len(y[left_mask]) == 0 or len(y[right_mask]) == 0:
                    continue
                loss = self._mse(y[left_mask]) + self._mse(y[right_mask])
                if loss < best_loss:
                    best_feat, best_thresh, best_loss = feat_idx, thresh, loss

        if best_feat is None:
            return np.mean(y)

        # Split recursively
        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        return {
            'feature': best_feat,
            'threshold': best_thresh,
            'left': self._build_tree(X[left_mask], y[left_mask], depth + 1),
            'right': self._build_tree(X[right_mask], y[right_mask], depth + 1)
        }

    def _mse(self, y):
        return np.var(y) * len(y)

    def predict_row(self, row, node):
        if not isinstance(node, dict):
            return node
        if row[node['feature']] <= node['threshold']:
            return self.predict_row(row, node['left'])
        else:
            return self.predict_row(row, node['right'])

    def predict(self, X):
        return np.array([self.predict_row(row, self.tree) for row in X])


# -----------------------------
# Simplified XGBoost Model
# -----------------------------
class XGBoostScratch:
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=3, min_samples_split=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []
        self.base_prediction = None

    def fit(self, X, y):
        # Initial prediction is mean of y
        self.base_prediction = np.mean(y)
        y_pred = np.full(y.shape, self.base_prediction)

        for _ in range(self.n_estimators):
            # Compute residuals (negative gradient for MSE loss)
            residuals = y - y_pred

            # Fit regression tree to residuals
            tree = RegressionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X, residuals)
            self.trees.append(tree)

            # Update predictions
            y_pred += self.learning_rate * tree.predict(X)

    def predict(self, X):
        y_pred = np.full(X.shape[0], self.base_prediction)
        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)
        return y_pred

class isolationTree:
    def __init__(self, depth=0, max_depth=None):
        self.depth = depth
        self.max_depth = max_depth
        self.split_attr = None
        self.split_value = None
        self.left = None
        self.right = None
        self.size = 0

    def fit(self, X):
        self.size = len(X)

        # Stop conditions: max depth reached or only one sample
        if self.depth >= self.max_depth or self.size <= 1:
            return

        # Randomly choose an attribute (column)
        self.split_attr = random.randint(0, X.shape[1] - 1)

        # Randomly choose a split value between min and max of that attribute
        col_values = X[:, self.split_attr]
        min_val, max_val = col_values.min(), col_values.max()

        if min_val == max_val:  # No split possible
            return

        self.split_value = random.uniform(min_val, max_val)

        # Split data into left and right subsets
        left_mask = col_values < self.split_value
        right_mask = ~left_mask

        self.left = isolationTree(depth=self.depth + 1, max_depth=self.max_depth)
        self.left.fit(X[left_mask])

        self.right = isolationTree(depth=self.depth + 1, max_depth=self.max_depth)
        self.right.fit(X[right_mask])

    def path_length(self, x):
        # Path length for a single sample
        if self.split_attr is None or self.left is None or self.right is None:
            # External node: use c(n) adjustment
            return self.depth + c_factor(self.size)
        if x[self.split_attr] < self.split_value:
            return self.left.path_length(x)
        else:
            return self.right.path_length(x)


# ------------------------------
# Helper: Average Path Length c(n)
# ------------------------------
def c_factor(n):
    """Average path length of unsuccessful search in Binary Search Tree."""
    if n <= 1:
        return 0
    return 2 * (math.log(n - 1) + 0.5772156649) - (2 * (n - 1) / n)


# ------------------------------
# Isolation Forest Definition
# ------------------------------
class IsolationForest:
    def __init__(self, n_trees=100, sample_size=256):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.trees = []

    def fit(self, X):
        self.trees = []
        max_depth = math.ceil(math.log2(self.sample_size))
        for _ in range(self.n_trees):
            # Random subsample without replacement
            sample_indices = np.random.choice(len(X), self.sample_size, replace=False)
            sample = X[sample_indices]
            tree = isolationTree(depth=0, max_depth=max_depth)
            tree.fit(sample)
            self.trees.append(tree)

    def anomaly_score(self, X):
        scores = []
        for x in X:
            path_lengths = [tree.path_length(x) for tree in self.trees]
            avg_path_length = np.mean(path_lengths)
            score = 2 ** (-avg_path_length / c_factor(self.sample_size))
            scores.append(score)
        return np.array(scores)

    def predict(self, X, threshold=0.5):
        scores = self.anomaly_score(X)
        return np.where(scores >= threshold, 1, 0)  # 1 = anomaly, 0 = normal

class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        y_ = np.where(y <= 0, -1, 1)

        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(x_i, y_[idx]))
                    self.b -= self.lr * y_[idx]

    def predict(self, X):
        approx = np.dot(X, self.w) - self.b
        return np.sign(approx)


class LinearSVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        """
        Initialize the Linear SVM classifier.
        :param learning_rate: Step size for gradient descent.
        :param lambda_param: Regularization strength.
        :param n_iters: Number of iterations for training.
        """
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        """
        Train the SVM classifier using gradient descent.
        :param X: Feature matrix (shape: [n_samples, n_features]).
        :param y: Labels (-1 or 1).
        """
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        # Ensure labels are -1 or 1
        y_ = np.where(y <= 0, -1, 1)

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                if condition:
                    # Only regularization term
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    # Regularization + hinge loss gradient
                    self.w -= self.lr * (2 * self.lambda_param * self.w - y_[idx] * x_i)
                    self.b -= self.lr * (-y_[idx])

    def predict(self, X):
        """
        Predict class labels for samples in X.
        :param X: Feature matrix.
        :return: Predicted labels (-1 or 1).
        """
        approx = np.dot(X, self.w) + self.b
        return np.sign(approx)

import numpy as np
from scipy.spatial.distance import cdist

def kmeans(X, k, max_iterations=100, tolerance=1e-8):
    """
    K-Means clustering from scratch using NumPy.
    
    Parameters:
    - X: numpy array of shape (n_samples, n_features)
    - k: number of clusters
    - max_iterations: maximum number of iterations
    - tolerance: stop when centroid shift < tolerance
    
    Returns:
    - labels: cluster labels for each point
    - centroids: final centroids
    """
    # Step 1: Randomly initialize centroids
    centroids = X[np.random.choice(len(X), k, replace=False)].copy()
    
    for _ in range(max_iterations):
        # Step 2: Compute distances from each point to all centroids
        distances = cdist(X, centroids, metric='euclidean')
        
        # Step 3: Assign each point to nearest centroid
        labels = np.array([np.argmin(distances[i]) for i in range(len(X))])
        
        # Step 4: Update centroids as mean of assigned points
        new_centroids = np.vstack([
            X[(labels == cluster_idx).nonzero()[0]].mean(axis=0)
            for cluster_idx in range(k)
        ])
        
        # Check convergence
        if np.linalg.norm(new_centroids - centroids) <= tolerance:
            centroids = new_centroids
            break
        
        centroids = new_centroids
    
    return labels, centroids


def k_medoids(X, n_clusters, max_iterations=100, random_state=None, trace=None):
    """
    Cluster points using the Partitioning Around Medoids (PAM) update steps.

    Returns cluster labels and medoid coordinates. Unlike K-means, every
    returned medoid is an input sample.
    """
    X = _validate_cluster_input(X)
    _validate_n_clusters(n_clusters, len(X))
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("Maximum iterations must be a positive integer.")

    rng = np.random.default_rng(random_state)
    medoid_indices = rng.choice(len(X), size=n_clusters, replace=False)
    point_distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    point_indices = np.arange(len(X))

    def assign_points(indices):
        labels = np.argmin(point_distances[:, indices], axis=1)
        labels[indices] = np.arange(n_clusters)
        return labels

    for iteration in range(1, max_iterations + 1):
        labels = assign_points(medoid_indices)
        updated_indices = np.array([
            members[
                np.argmin(point_distances[np.ix_(members, members)].sum(axis=1))
            ]
            for cluster in range(n_clusters)
            for members in [np.flatnonzero(labels == cluster)]
        ])
        if trace is not None:
            trace.append({
                "iteration": iteration,
                "medoid_indices": medoid_indices.copy(),
                "labels": labels.copy(),
                "cost": float(point_distances[point_indices, medoid_indices[labels]].sum()),
            })
        if np.array_equal(updated_indices, medoid_indices):
            break
        medoid_indices = updated_indices

    labels = assign_points(medoid_indices)
    return labels, X[medoid_indices].copy()


def euclidean_distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def merge_clusters(distance_matrix, labels):
    # Find smallest distance > 0
    idx = np.triu_indices(len(distance_matrix), k=1)
    min_val = np.min(distance_matrix[idx])
    row, col = np.where(distance_matrix == min_val)
    # Merge clusters
    labels[labels == col] = row
    labels[labels > col] -= 1
    # Remove merged cluster from matrix
    dist = np.delete(distance_matrix, col, axis=0)
    dist = np.delete(dist, col, axis=1)
    return dist, labels

def agglomerative_clustering(X, method='average'):
    n = X.shape[0]
    # Initialize distance matrix
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            D[i, j] = euclidean_distance(X[i], X[j])
            D[j, i] = D[i, j]
    labels = np.arange(n)
    merges = []
    step = 1
    while step < n:
        # Find closest clusters
        idx = np.triu_indices(len(D), k=1)
        min_val = np.min(D[idx])
        row, col = np.where(D == min_val)
        # Merge
        labels[labels == col] = row
        labels[labels > col] -= 1
        merges.append((row, col, min_val))
        # Remove merged cluster
        D = np.delete(D, col, axis=0)
        D = np.delete(D, col, axis=1)
        step += 1
    return labels, merges



def _validate_cluster_input(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not len(X) or not X.shape[1]:
        raise ValueError("X must be a non-empty two-dimensional array.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite numbers.")
    return X


def _validate_n_clusters(n_clusters, n_samples):
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or not 1 <= n_clusters <= n_samples:
        raise ValueError("n_clusters must be an integer between 1 and the number of samples.")


def agglomartiveClustering(X, n_clusters=1, method="average"):
    """
    Bottom-up hierarchical clustering.

    Every point starts as its own cluster; the two closest clusters are merged
    repeatedly until n_clusters remain.

    Parameters:
    - X: Array of shape (n_samples, n_features).
    - n_clusters: Number of clusters to stop at.
    - method: Linkage — 'single' (min), 'complete' (max) or 'average' distance.

    Returns:
    - labels: Cluster index (0..n_clusters-1) for each sample.
    - merges: List of (cluster_a, cluster_b, distance) in merge order. Original
      points are ids 0..n-1; the cluster created by merge i gets id n + i.
    """
    X = _validate_cluster_input(X)
    _validate_n_clusters(n_clusters, len(X))
    if method not in {"single", "complete", "average"}:
        raise ValueError("method must be 'single', 'complete', or 'average'.")

    point_distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    clusters = {index: [index] for index in range(len(X))}
    merges = []
    next_id = len(X)

    while len(clusters) > n_clusters:
        ids = list(clusters)
        best_pair, best_distance = None, math.inf
        for i, first_id in enumerate(ids):
            for second_id in ids[i + 1:]:
                block = point_distances[np.ix_(clusters[first_id], clusters[second_id])]
                if method == "single":
                    distance = block.min()
                elif method == "complete":
                    distance = block.max()
                else:
                    distance = block.mean()
                if distance < best_distance:
                    best_pair, best_distance = (first_id, second_id), distance
        first_id, second_id = best_pair
        clusters[next_id] = clusters.pop(first_id) + clusters.pop(second_id)
        merges.append((first_id, second_id, float(best_distance)))
        next_id += 1

    labels = np.empty(len(X), dtype=int)
    for label, members in enumerate(clusters.values()):
        labels[members] = label
    return labels, merges


def DivisiveClustering(X, n_clusters=2, max_iterations=100, tolerance=1e-8):
    """
    Top-down hierarchical clustering (bisecting 2-means).

    All points start in one cluster; the cluster with the largest spread is
    repeatedly split in two with 2-means until n_clusters exist.

    Parameters:
    - X: Array of shape (n_samples, n_features).
    - n_clusters: Number of clusters to produce.
    - max_iterations: Max 2-means iterations per split.
    - tolerance: Centroid movement below which a split is considered converged.

    Returns:
    - labels: Cluster index for each sample.
    """
    X = _validate_cluster_input(X)
    _validate_n_clusters(n_clusters, len(X))
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    if isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Real) or tolerance < 0:
        raise ValueError("tolerance must be a non-negative number.")

    clusters = [np.arange(len(X))]
    while len(clusters) < n_clusters:
        # Pick the cluster with the largest sum of squared errors that can be split.
        candidates = [
            (float(np.sum((X[members] - X[members].mean(axis=0)) ** 2)), index)
            for index, members in enumerate(clusters)
            if len(members) > 1
        ]
        if not candidates:
            break
        _, split_index = max(candidates)
        members = clusters.pop(split_index)
        points = X[members]

        # Seed 2-means with the point farthest from the mean and the point farthest from that.
        first = int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))
        second = int(np.argmax(np.linalg.norm(points - points[first], axis=1)))
        centers = points[[first, second]].copy()

        assignment = np.zeros(len(points), dtype=int)
        for _ in range(max_iterations):
            distances = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
            assignment = np.argmin(distances, axis=1)
            new_centers = centers.copy()
            for side in (0, 1):
                if np.any(assignment == side):
                    new_centers[side] = points[assignment == side].mean(axis=0)
            shift = np.max(np.linalg.norm(new_centers - centers, axis=1))
            centers = new_centers
            if shift <= tolerance:
                break

        left, right = members[assignment == 0], members[assignment == 1]
        if not len(left) or not len(right):
            # Identical points: fall back to an even split so progress is guaranteed.
            half = len(members) // 2
            left, right = members[:half], members[half:]
        clusters.extend((left, right))

    labels = np.empty(len(X), dtype=int)
    for label, members in enumerate(clusters):
        labels[members] = label
    return labels


def DBSCAN(X, eps=0.5, min_samples=5):
    """
    Density-Based Spatial Clustering of Applications with Noise.

    A point is a core point if at least min_samples points (including itself)
    lie within eps of it. Clusters grow outward from core points; points that
    are not reachable from any core point are noise.

    Parameters:
    - X: Array of shape (n_samples, n_features).
    - eps: Neighbourhood radius.
    - min_samples: Minimum neighbourhood size for a core point.

    Returns:
    - labels: Cluster index for each sample, with -1 for noise.
    """
    X = _validate_cluster_input(X)
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number.")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer.")

    distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    neighbors = [np.flatnonzero(row <= eps) for row in distances]
    is_core = np.array([len(n) >= min_samples for n in neighbors])

    UNVISITED, NOISE = -2, -1
    labels = np.full(len(X), UNVISITED, dtype=int)
    cluster = 0
    for point in range(len(X)):
        if labels[point] != UNVISITED:
            continue
        if not is_core[point]:
            labels[point] = NOISE  # may later be claimed as a border point
            continue
        labels[point] = cluster
        queue = list(neighbors[point])
        while queue:
            candidate = queue.pop()
            if labels[candidate] == NOISE:
                labels[candidate] = cluster  # border point
            if labels[candidate] != UNVISITED:
                continue
            labels[candidate] = cluster
            if is_core[candidate]:
                queue.extend(neighbors[candidate])
        cluster += 1
    return labels

def affinity_propagation(S, max_iter=200, damping=0.5, convergence_iter=15):
    """
    Affinity Propagation clustering from scratch.
    
    Parameters:
        S (ndarray): Similarity matrix (NxN), where S[i, j] is the similarity between points i and j.
        max_iter (int): Maximum number of iterations.
        damping (float): Damping factor between 0.5 and 1 to avoid oscillations.
        convergence_iter (int): Number of iterations with unchanged exemplars to declare convergence.
    
    Returns:
        cluster_centers_indices (list): Indices of cluster centers.
        labels (ndarray): Cluster label for each point.
    """
    N = S.shape[0]
    # Responsibility matrix
    R = np.zeros((N, N))
    # Availability matrix
    A = np.zeros((N, N))
    
    # Track convergence
    exemplars_history = []
    
    for iteration in range(max_iter):
        # Update responsibilities
        for i in range(N):
            for k in range(N):
                # Max over all other k' except k
                max_val = np.max(A[i, :] + S[i, :])
                max_val2 = np.max(np.delete(A[i, :] + S[i, :], k))
                R[i, k] = damping * R[i, k] + (1 - damping) * (S[i, k] - max_val2)
        
        # Update availabilities
        for k in range(N):
            for i in range(N):
                if i == k:
                    A[k, k] = damping * A[k, k] + (1 - damping) * np.sum(np.maximum(R[:, k], 0) - np.maximum(R[k, k], 0))
                else:
                    A[i, k] = damping * A[i, k] + (1 - damping) * min(0, R[k, k] + np.sum(np.maximum(R[np.arange(N) != i, k], 0)))
        
        # Check convergence
        E = (A + R) > 0
        exemplars = np.where(np.diag(E))[0]
        exemplars_history.append(exemplars)
        
        if iteration >= convergence_iter:
            if np.all(exemplars_history[-convergence_iter] == exemplars):
                break
    
    # Assign labels
    if len(exemplars) == 0:
        labels = np.zeros(N, dtype=int)
        cluster_centers_indices = []
    else:
        labels = np.array([exemplars[np.argmax(S[i, exemplars])] for i in range(N)])
        cluster_centers_indices = exemplars.tolist()
    
    return cluster_centers_indices, labels


class MeanShift:
    def __init__(self, radius=4, max_iter=10):
        self.radius = radius
        self.max_iter = max_iter

    def fit(self, data):
        centroids = {i: data[i].copy() for i in range(len(data))}
        for _ in range(self.max_iter):
            new_centroids = []
            for c in centroids.values():
                neighbors = [
                    x for x in data
                    if np.linalg.norm(x - c) < self.radius
                ]
                if neighbors:
                    new_c = np.mean(neighbors, axis=0)
                    new_centroids.append(new_c)
                else:
                    new_centroids.append(c)
            centroids = {i: np.array(new_centroids[i]) for i in range(len(new_centroids))}
            if np.allclose(list(centroids.values()), list(centroids.values())[:-1], equal_nan=True):
                break
        return centroids

def bellmanFord(vertices, edges, source, trace=None):
    if isinstance(vertices, bool) or not isinstance(vertices, int) or vertices < 1:
        raise ValueError("Vertices must be a positive integer.")
    if isinstance(source, bool) or not isinstance(source, int) or not 0 <= source < vertices:
        raise ValueError("Source must be a valid vertex index.")

    dist = [float('inf')] * vertices
    predecessor = [None] * vertices
    dist[source] = 0

    normalized_edges = []
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ValueError("Each edge must contain source, destination, and weight.")
        u, v, w = edge
        if (
            isinstance(u, bool)
            or isinstance(v, bool)
            or not isinstance(u, int)
            or not isinstance(v, int)
            or not 0 <= u < vertices
            or not 0 <= v < vertices
        ):
            raise ValueError("Edge endpoints must be valid vertex indices.")
        if (
            isinstance(w, bool)
            or not isinstance(w, (int, float))
            or not math.isfinite(w)
        ):
            raise ValueError("Edge weights must be finite numbers.")
        normalized_edges.append((u, v, w))

    def record(step, iteration, u, v, w, changed):
        if trace is not None:
            trace.append({
                "step": step,
                "iteration": iteration,
                "source": u,
                "destination": v,
                "weight": w,
                "distance_before": dist[u],
                "candidate": dist[u] + w if dist[u] != float('inf') else float('inf'),
                "distance_after": dist[v],
                "updated": changed,
                "distances": list(dist),
                "predecessors": list(predecessor),
            })

    step = 0
    for iteration in range(1, vertices):
        changed = False
        for u, v, w in normalized_edges:
            old_distance = dist[v]
            updated = False
            if dist[u] != float('inf') and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                predecessor[v] = u
                changed = True
                updated = True
            record(step, iteration, u, v, w, updated)
            step += 1
        if not changed:
            break

    for u, v, w in normalized_edges:
        if dist[u] != float('inf') and dist[u] + w < dist[v]:
            if trace is not None:
                trace.append({
                    "step": step,
                    "iteration": vertices,
                    "source": u,
                    "destination": v,
                    "weight": w,
                    "distance_before": dist[u],
                    "candidate": dist[u] + w,
                    "distance_after": dist[v],
                    "updated": False,
                    "negative_cycle": True,
                    "distances": list(dist),
                    "predecessors": list(predecessor),
                })
            raise ValueError("Negative weight cycle detected")

    return dist

from collections import deque

def topologicalSort(graph):
    indegree = {}

    for node in graph:
        indegree[node] = indegree.get(node, 0)

        for neighbor in graph[node]:
            indegree[neighbor] = indegree.get(neighbor, 0) + 1

    queue = deque()

    for node in indegree:
        if indegree[node] == 0:
            queue.append(node)

    result = []

    while queue:
        node = queue.popleft()
        result.append(node)

        for neighbor in graph.get(node, []):
            indegree[neighbor] -= 1

            if indegree[neighbor] == 0:
                queue.append(neighbor)

    if len(result) != len(indegree):
        raise ValueError("Graph contains a cycle")

    return result

def minimumSpanningTree(vertices, edges):
    parent = list(range(vertices))

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        parent[find(a)] = find(b)

    edges.sort(key=lambda edge: edge[2])

    mst = []
    total_weight = 0

    for u, v, weight in edges:
        if find(u) != find(v):
            union(u, v)
            mst.append((u, v, weight))
            total_weight += weight

    return {
        "edges": mst,
        "total_weight": total_weight
    }


def primMinimumSpanningTree(vertices, edges, start=0, trace=None):
    if isinstance(vertices, bool) or not isinstance(vertices, int) or vertices < 1:
        raise ValueError("The graph must contain at least one vertex.")
    if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < vertices:
        raise ValueError("The starting vertex must be a valid graph vertex.")

    adjacency = [[] for _ in range(vertices)]
    for edge in edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 3:
            raise ValueError("Each edge must contain two vertices and a weight.")
        source, destination, weight = edge
        if (
            isinstance(source, bool)
            or not isinstance(source, int)
            or isinstance(destination, bool)
            or not isinstance(destination, int)
            or not 0 <= source < vertices
            or not 0 <= destination < vertices
        ):
            raise ValueError("Edge endpoints must be valid graph vertices.")
        if isinstance(weight, bool) or not isinstance(weight, numbers.Real) or not math.isfinite(weight):
            raise ValueError("Edge weights must be finite numbers.")
        adjacency[source].append((destination, weight))
        adjacency[destination].append((source, weight))

    visited = {start}
    selected_edges = []
    total_weight = 0
    if trace is not None:
        trace.append({
            "step": 0,
            "edge": None,
            "added_vertex": start,
            "visited": [start],
            "selected_edges": [],
            "total_weight": total_weight,
        })

    sequence = 0
    frontier = []

    def add_frontier_edges(vertex):
        nonlocal sequence
        for neighbor, weight in adjacency[vertex]:
            if neighbor not in visited:
                heapq.heappush(frontier, (weight, sequence, vertex, neighbor))
                sequence += 1

    add_frontier_edges(start)
    while frontier and len(visited) < vertices:
        weight, _, source, destination = heapq.heappop(frontier)
        if destination in visited:
            continue

        visited.add(destination)
        selected_edges.append((source, destination, weight))
        total_weight += weight
        if trace is not None:
            trace.append({
                "step": len(selected_edges),
                "edge": (source, destination, weight),
                "added_vertex": destination,
                "visited": sorted(visited),
                "selected_edges": selected_edges.copy(),
                "total_weight": total_weight,
            })
        add_frontier_edges(destination)

    if len(visited) != vertices:
        raise ValueError("A minimum spanning tree requires a connected graph.")

    return {"edges": selected_edges, "total_weight": total_weight}

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    return a2, z1, a1, z2

def backward(X, y, a2, z1, a1, W1, W2):
    m = X.shape[0]
    dz2 = (a2 - y) * sigmoid_derivative(a2)
    dW2 = a1.T @ dz2 / m
    db2 = np.sum(dz2, axis=0) / m

    da1 = dz2 @ W2.T
    dz1 = da1 * sigmoid_derivative(z1)
    dW1 = X.T @ dz1 / m
    db1 = np.sum(dz1, axis=0) / m

    return dW1, db1, dW2, db2

def train(X, y, epochs, lr=0.01):
    np.random.seed(42)
    W1, b1 = np.random.randn(X.shape[1], 10) * 0.1, np.zeros((10,))
    W2, b2 = np.random.randn(10, 1) * 0.1, np.zeros((1,))

    for epoch in range(epochs):
        a2, z1, a1, z2 = forward(X, W1, b1, W2, b2)
        dW1, db1, dW2, db2 = backward(X, y, a2, z1, a1, W1, W2)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return W1, b1, W2, b2

# Load graph (Zachary's Karate Club)
G = nx.karate_club_graph()
A = nx.to_numpy_array(G)  # Adjacency matrix

# Add self-loops
A = A + np.eye(A.shape[0])

# Normalize adjacency matrix
D = np.diag(A.sum(axis=1))
D_inv_sqrt = np.linalg.inv(np.sqrt(D + 1e-8))
A_norm = D_inv_sqrt @ A @ D_inv_sqrt

# Dummy node features (random)
num_nodes = A.shape[0]
num_features = 10
X = np.random.rand(num_nodes, num_features)

def relu(values):
    return np.maximum(values, 0)

# Simple GCN layer
def gcn_layer(X, A_norm, W, activation=relu):
    H = X @ W
    H = H @ A_norm  # message passing
    H = activation(H)
    return H



def FloydWarshall(matrix):
    dist = [row[:] for row in matrix]

    n = len(dist)

    for k in range(n):
        for i in range(n):
            for j in range(n):
                if (
                    dist[i][k] != float('inf')
                    and dist[k][j] != float('inf')
                ):
                    dist[i][j] = min(
                        dist[i][j],
                        dist[i][k] + dist[k][j]
                    )

    return dist

def huffmanCompression(text):
    if not text:
        return {}

    freq = {}

    for char in text:
        freq[char] = freq.get(char, 0) + 1

    heap = [[count, [char, ""]] for char, count in freq.items()]

    heapq.heapify(heap)

    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)

        for pair in left[1:]:
            pair[1] = "0" + pair[1]

        for pair in right[1:]:
            pair[1] = "1" + pair[1]

        heapq.heappush(
            heap,
            [left[0] + right[0]] + left[1:] + right[1:]
        )

    codes = {}

    for char, code in heap[0][1:]:
        codes[char] = code

    encoded = ""

    for char in text:
        encoded += codes[char]

    return {
        "codes": codes,
        "encoded": encoded
    }

def bTree(min_degree=2):
    class BTreeNode:
        def __init__(self, leaf=True):
            self.leaf = leaf
            self.keys = []
            self.children = []

    class BTree:
        def __init__(self, degree):
            self.degree = degree
            self.root = BTreeNode()

        def search(self, node, key):
            i = 0

            while i < len(node.keys) and key > node.keys[i]:
                i += 1

            if i < len(node.keys) and key == node.keys[i]:
                return True

            if node.leaf:
                return False

            return self.search(node.children[i], key)

        def contains(self, key):
            return self.search(self.root, key)

    return BTree(min_degree)

import numpy as np

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.learning_rate = learning_rate

        # Initialize weights and biases
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)

        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.output = self.sigmoid(self.z2)

        return self.output

    def backward(self, X, y):
        m = len(X)

        output_error = self.output - y
        output_delta = output_error * self.sigmoid_derivative(self.output)

        hidden_error = np.dot(output_delta, self.W2.T)
        hidden_delta = hidden_error * self.sigmoid_derivative(self.a1)

        self.W2 -= self.learning_rate * np.dot(self.a1.T, output_delta) / m
        self.b2 -= self.learning_rate * np.sum(output_delta, axis=0, keepdims=True) / m

        self.W1 -= self.learning_rate * np.dot(X.T, hidden_delta) / m
        self.b1 -= self.learning_rate * np.sum(hidden_delta, axis=0, keepdims=True) / m

    def train(self, X, y, epochs=1000):
        for epoch in range(epochs):
            self.forward(X)
            self.backward(X, y)

            if epoch % 100 == 0:
                loss = np.mean((y - self.output) ** 2)
                print(f"Epoch {epoch}: Loss = {loss:.6f}")

    def predict(self, X):
        return self.forward(X)

def artificialNeuralNetwork(
    X,
    y,
    hidden_size=8,
    learning_rate=0.01,
    epochs=1000
):
    input_size = X.shape[1]
    output_size = y.shape[1]

    model = NeuralNetwork(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
        learning_rate=learning_rate,
    )

    model.train(X, y, epochs)
    return model

from collections import defaultdict

def ac3(csp):
    """AC-3 arc consistency algorithm for a CSP."""
    # Build domain and constraint lists
    domains = {var: list(csp['domains'][var]) for var in csp['variables']}
    arcs = [(x, y) for x in csp['variables'] for y in csp['variables']
            if x != y and (x, y) in csp['constraints']]
    worklist = arcs[:]

    while worklist:
        (x, y) = worklist.pop()
        domains[x] = list(domains[x])  # make a copy

        # Remove inconsistent values from x
        domains[x] = [v for v in domains[x]
                       if any(y_val in domains[y]
                              for y_val in domains[y]
                              if constraint(x, y, v, y_val, csp['constraints']))]

        if not domains[x]:
            return False  # inconsistent
        if len(domains[x]) == 1:
            # Add all arcs into x to worklist
            for z, w in arcs:
                if z == x and w != y:
                    worklist.append((z, w))

    return True

def constraint(x, y, val_x, val_y, constraints):
    """Check if a binary constraint is satisfied."""
    for c in constraints:
        if c['variables'] == (x, y) or c['variables'] == (y, x):
            return c['constraint'](val_x, val_y)
    return True

# Example CSP
csp = {
    'variables': ['A', 'B'],
    'domains': {'A': [0, 1, 2], 'B': [0, 1, 2, 3]},
    'constraints': [
        {'variables': ('A', 'B'), 'constraint': lambda x, y: (x + y) % 2 == 0}
    ]
}

print(ac3(csp))  # True if arc-consistent

def target_log_prob(x):
    # Example: log of a Gaussian with mean 0, std 1
    return -0.5 * x**2

def proposal_sample(x, step_size=0.1):
    return x + np.random.normal(0, step_size)

def proposal_log_pdf(x_new, x_old):
    # Symmetric proposal, so log ratio = 0
    return 0.0

def metropolis_hastings(target_log_prob_fn, proposal_sample_fn,
                         proposal_log_pdf_fn, x0, num_samples, step_size=0.1):
    x = np.array([x0])
    for _ in range(num_samples):
        x_new = proposal_sample_fn(x[-1], step_size)
        log_alpha = target_log_prob_fn(x_new) - target_log_prob_fn(x[-1]) + \
                    proposal_log_pdf_fn(x_new, x[-1])
        if np.log(np.random.rand()) < log_alpha:
            x = np.append(x, x_new)
        else:
            x = np.append(x, x[-1])
    return x

def forward_algorithm(obs, A, B, pi):
    T = len(obs)
    alpha = np.zeros((T, len(pi)))
    for t in range(T):
        alpha[t, :] = pi * B[obs[t], :]
        if t > 0:
            alpha[t, :] = alpha[t, :] @ A.T
    return alpha

def backward_algorithm(obs, A, B, pi):
    T = len(obs)
    beta = np.zeros((T, len(pi)))
    beta[T-1, :] = 1.0
    for t in range(T-2, -1, -1):
        beta[t, :] = B[obs[t+1], :] @ A.T @ beta[t+1, :]
    return beta

def forward_backward(obs, A, B, pi):
    alpha = forward_algorithm(obs, A, B, pi)
    beta = backward_algorithm(obs, A, B, pi)
    gamma = (alpha * beta.T) / np.sum(alpha * beta.T, axis=1, keepdims=True)
    return alpha, beta, gamma

def value_iteration(states, actions, transition, reward, gamma=0.9, theta=1e-6):
    """
    states: list of states
    actions: list of actions
    transition[s][a] -> list of (prob, s')
    reward[s][a][s'] -> reward for transition
    """
    V = {s: 0.0 for s in states}

    while True:
        delta = 0
        new_V = V.copy()

        for s in states:
            q_values = []
            for a in actions:
                q = 0
                for prob, s_next in transition[s][a]:
                    r = reward[s][a][s_next]
                    q += prob * (r + gamma * V[s_next])
                q_values.append(q)
            new_V[s] = max(q_values)
            delta = max(delta, abs(new_V[s] - V[s]))

        V = new_V
        if delta < theta:
            break

    # Extract optimal policy
    policy = {}
    for s in states:
        best_a = None
        best_q = -np.inf
        for a in actions:
            q = 0
            for prob, s_next in transition[s][a]:
                r = reward[s][a][s_next]
                q += prob * (r + gamma * V[s_next])
            if q > best_q:
                best_q = q
                best_a = a
        policy[s] = best_a

    return V, policy

import numpy as np

class MultiLayerNeuralNetwork:
    def __init__(
        self,
        layer_sizes,
        learning_rate=0.01
    ):
        """
        layer_sizes example:
        [2, 8, 8, 1]

        Input Layer: 2 neurons
        Hidden Layer 1: 8 neurons
        Hidden Layer 2: 8 neurons
        Output Layer: 1 neuron
        """

        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):
            self.weights.append(
                np.random.randn(
                    layer_sizes[i],
                    layer_sizes[i + 1]
                ) * np.sqrt(2 / layer_sizes[i])
            )
            self.biases.append(np.zeros(layer_sizes[i + 1]))

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

X_train = np.random.rand(1000, 20)
y_train = np.random.randint(0, 2, size=(1000, 1))

model = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=(20,)),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

class BatchLossHistory(tf.keras.callbacks.Callback):
    def on_train_batch_end(self, batch, logs=None):
        self.losses.append(logs['loss'])

    def on_epoch_begin(self, epoch, logs=None):
        self.losses = []

batch_loss_history = BatchLossHistory()

history = model.fit(X_train, y_train, epochs=10, batch_size=32, callbacks=[batch_loss_history], verbose=1)

import numpy as np

def sgd(X, y, learning_rate=0.1, epochs=1000):
    m = len(X)
    theta = np.random.randn(2, 1)
    X_bias = np.c_[np.ones((m, 1)), X]

    for epoch in range(epochs):
        for i in range(m):
            random_idx = np.random.randint(m)
            xi = X_bias[random_idx:random_idx+1]
            yi = y[random_idx:random_idx+1]
            gradients = 2 * xi.T @ (xi @ theta - yi)
            theta -= learning_rate * gradients
    return theta

import numpy as np

class MLP:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01, epochs=1000):
        # Initialize weights and biases
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        self.lr = learning_rate
        self.epochs = epochs

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / exp_x.sum(axis=1, keepdims=True)

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2

    def backward(self, X, y):
        m = X.shape[0]
        dz2 = self.a2 - y / m
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * (self.a1 * (1 - self.a1))
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def fit(self, X, y, epochs=None):
        if epochs is None:
            epochs = self.epochs
        for i in range(epochs):
            pred = self.forward(X)
            loss = -np.mean(y * np.log(pred + 1e-10))
            self.backward(X, y)
            if (i+1) % 100 == 0:
                print(f"Epoch {i+1}, Loss: {loss:.4f}")

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int)

import math
import random

class Node:
    def __init__(self, state, parent=None, move=None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children = []
        self.untried = []
        self.visits = 0
        self.value = 0.0

    def add_child(self, move):
        child = Node(self.state, self, move)
        self.children.append(child)
        self.untried.append(child)
        return child

    @property
    def q(self):
        if self.visits == 0:
            return 0.0
        return -self.value / self.visits

    def uct(self, c):
        if self.visits == 0:
            return 0.0
        return self.q + c * math.sqrt(math.log(self.parent.visits) / self.visits)

    def choose_best_child(self, c):
        return max(self.children, key=lambda n: n.uct(c))

    def choose_random_child(self):
        return random.choice(self.children) if self.children else None

    def is_terminal(self):
        return len(self.children) == 0

class MCTS:
    def __init__(self, c=1.4):
        self.c = c

    def search(self, root, budget):
        for _ in range(budget):
            node = root
            while not node.is_terminal() and node.children:
                node = node.choose_best_child(self.c)
            if node.untried:
                move = random.choice(node.untried)
                node = node.add_child(move)
            result = rollout(node.state)
            self.backpropagate(root, result)
        return max(root.children, key=lambda n: n.visits).move

    def backpropagate(self, root, result):
        node = root
        while node:
            node.visits += 1
            node.value += result
            node = node.parent

def rollout(state, rng):
    while True:
        if state.is_terminal():
            return state.reward()
        child = state.choose_random_child(rng)
        if child:
            state = child
        else:
            return 0.0  # no more moves


if __name__ == "__main__":
    # Define a simple game state class here (e.g., Tic‑Tac‑Toe)
    # For demo, just show the MCTS call
    print("MCTS implemented without ML libraries.")


def stochasticGradientDescent(X, y, learning_rate=0.01, epochs=1000):
    m = len(X)
    theta = np.random.randn(X.shape[1], 1)
    X_b = np.c_[np.ones((m, 1)), X]

    for epoch in range(epochs):
        for i in range(m):
            random_index = np.random.randint(m)
            xi = X_b[random_index:random_index+1]
            yi = y[random_index:random_index+1]
            gradients = 2 * xi.T @ (xi @ theta - yi)
            theta -= learning_rate * gradients
    return theta

def miniBatchGradientDescent(X, y, learning_rate=0.01, epochs=1000, batch_size=32):
    m = len(X)
    theta = np.random.randn(X.shape[1], 1)
    X_b = np.c_[np.ones((m, 1)), X]

    for epoch in range(epochs):
        indices = np.random.permutation(m)
        X_b_shuffled = X_b[indices]
        y_shuffled = y[indices]

        for i in range(0, m, batch_size):
            xi = X_b_shuffled[i:i+batch_size]
            yi = y_shuffled[i:i+batch_size]
            gradients = 2 * xi.T @ (xi @ theta - yi) / len(xi)
            theta -= learning_rate * gradients
    return theta


class LightGBM:
    """A small LightGBM-style gradient-boosted regression model.

    This implementation uses shallow regression trees fitted to residuals,
    exposing the familiar n_estimators, learning_rate, max_depth, and
    num_leaves controls without requiring the native LightGBM package.
    """

    def __init__(
        self,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=-1,
        num_leaves=31,
        min_samples_split=2,
        random_state=None,
    ):
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer.")
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a positive number.")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int):
            raise ValueError("max_depth must be an integer.")
        if isinstance(num_leaves, bool) or not isinstance(num_leaves, int) or num_leaves < 2:
            raise ValueError("num_leaves must be an integer of at least 2.")
        if (
            isinstance(min_samples_split, bool)
            or not isinstance(min_samples_split, int)
            or min_samples_split < 2
        ):
            raise ValueError("min_samples_split must be an integer of at least 2.")

        self.n_estimators = n_estimators
        self.learning_rate = float(learning_rate)
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []
        self.base_prediction = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if len(X) == 0 or len(X) != len(y):
            raise ValueError("X and y must contain the same non-zero number of samples.")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values.")

        effective_depth = self.max_depth if self.max_depth >= 0 else max(1, int(math.ceil(math.log2(self.num_leaves))))
        effective_depth = min(effective_depth, max(1, int(math.ceil(math.log2(self.num_leaves)))))

        self.base_prediction = float(np.mean(y))
        predictions = np.full(len(y), self.base_prediction)
        self.trees = []
        for _ in range(self.n_estimators):
            residuals = y - predictions
            tree = RegressionTree(
                max_depth=effective_depth,
                min_samples_split=min(self.min_samples_split, len(y)),
            )
            tree.fit(X, residuals)
            predictions += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if self.base_prediction is None:
            raise ValueError("The model must be fitted before prediction.")
        predictions = np.full(len(X), self.base_prediction)
        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
        return predictions

    def predict_proba(self, X):
        raw_predictions = self.predict(X)
        positive = 1.0 / (1.0 + np.exp(-np.clip(raw_predictions, -709, 709)))
        return np.column_stack((1.0 - positive, positive))


LightGBMRegressor = LightGBM
LightGBMScratch = LightGBM


def lightgbm(X, y, n_estimators=50, learning_rate=0.1, max_depth=-1, num_leaves=31):
    model = LightGBM(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
    )
    model.fit(X, y)
    return model.predict(X)


class XGBoostModel():
    '''XGBoost from Scratch
    '''
    
    def __init__(self, params, random_seed=None):
        self.params = defaultdict(lambda: None, params)
        self.subsample = self.params['subsample'] \
            if self.params['subsample'] else 1.0
        self.learning_rate = self.params['learning_rate'] \
            if self.params['learning_rate'] else 0.3
        self.base_prediction = self.params['base_score'] \
            if self.params['base_score'] else 0.5
        self.max_depth = self.params['max_depth'] \
            if self.params['max_depth'] else 5
        self.rng = np.random.default_rng(seed=random_seed)
                
    def fit(self, X, y, objective, num_boost_round, verbose=False):
        current_predictions = self.base_prediction * np.ones(shape=y.shape)
        self.boosters = []
        for i in range(num_boost_round):
            gradients = objective.gradient(y, current_predictions)
            hessians = objective.hessian(y, current_predictions)
            sample_idxs = None if self.subsample == 1.0 \
                else self.rng.choice(len(y), 
                                     size=math.floor(self.subsample*len(y)), 
                                     replace=False)
            booster = TreeBooster(X, gradients, hessians, 
                                  self.params, self.max_depth, sample_idxs)
            current_predictions += self.learning_rate * booster.predict(X)
            self.boosters.append(booster)
            if verbose: 
                print(f'[{i}] train loss = {objective.loss(y, current_predictions)}')
            
    def predict(self, X):
        return (self.base_prediction + self.learning_rate 
                * np.sum([booster.predict(X) for booster in self.boosters], axis=0))
    
class TreeBooster():
 
    def __init__(self, X, g, h, params, max_depth, idxs=None):
        self.params = params
        self.max_depth = max_depth
        assert self.max_depth >= 0, 'max_depth must be nonnegative'
        self.min_child_weight = params['min_child_weight'] \
            if params['min_child_weight'] else 1.0
        self.reg_lambda = params['reg_lambda'] if params['reg_lambda'] else 1.0
        self.gamma = params['gamma'] if params['gamma'] else 0.0
        self.colsample_bynode = params['colsample_bynode'] \
            if params['colsample_bynode'] else 1.0
        if isinstance(g, pd.Series): g = g.values
        if isinstance(h, pd.Series): h = h.values
        if idxs is None: idxs = np.arange(len(g))
        self.X, self.g, self.h, self.idxs = X, g, h, idxs
        self.n, self.c = len(idxs), X.shape[1]
        self.value = -g[idxs].sum() / (h[idxs].sum() + self.reg_lambda) # Eq (5)
        self.best_score_so_far = 0.
        if self.max_depth > 0:
            self._maybe_insert_child_nodes()

    def _maybe_insert_child_nodes(self):
        for i in range(self.c): self._find_better_split(i)
        if self.is_leaf: return
        x = self.X.values[self.idxs,self.split_feature_idx]
        left_idx = np.nonzero(x <= self.threshold)[0]
        right_idx = np.nonzero(x > self.threshold)[0]
        self.left = TreeBooster(self.X, self.g, self.h, self.params, 
                                self.max_depth - 1, self.idxs[left_idx])
        self.right = TreeBooster(self.X, self.g, self.h, self.params, 
                                 self.max_depth - 1, self.idxs[right_idx])

    @property
    def is_leaf(self): return self.best_score_so_far == 0.
    
    def _find_better_split(self, feature_idx):
        x = self.X.values[self.idxs, feature_idx]
        g, h = self.g[self.idxs], self.h[self.idxs]
        sort_idx = np.argsort(x)
        sort_g, sort_h, sort_x = g[sort_idx], h[sort_idx], x[sort_idx]
        sum_g, sum_h = g.sum(), h.sum()
        sum_g_right, sum_h_right = sum_g, sum_h
        sum_g_left, sum_h_left = 0., 0.

        for i in range(0, self.n - 1):
            g_i, h_i, x_i, x_i_next = sort_g[i], sort_h[i], sort_x[i], sort_x[i + 1]
            sum_g_left += g_i; sum_g_right -= g_i
            sum_h_left += h_i; sum_h_right -= h_i
            if sum_h_left < self.min_child_weight or x_i == x_i_next:continue
            if sum_h_right < self.min_child_weight: break

            gain = 0.5 * ((sum_g_left**2 / (sum_h_left + self.reg_lambda))
                            + (sum_g_right**2 / (sum_h_right + self.reg_lambda))
                            - (sum_g**2 / (sum_h + self.reg_lambda))
                            ) - self.gamma/2 # Eq(7) in the xgboost paper
            if gain > self.best_score_so_far: 
                self.split_feature_idx = feature_idx
                self.best_score_so_far = gain
                self.threshold = (x_i + x_i_next) / 2
                
    def predict(self, X):
        return np.array([self._predict_row(row) for i, row in X.iterrows()])

    def _predict_row(self, row):
        if self.is_leaf: 
            return self.value
        child = self.left if row[self.split_feature_idx] <= self.threshold \
            else self.right
        return child._predict_row(row)
