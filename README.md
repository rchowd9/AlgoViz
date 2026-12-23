# Algorithm Explorer

An interactive learning app for visualizing classic algorithms and search
strategies. The Streamlit UI includes:

- **Graph algorithms:** Kruskal's and Prim's minimum spanning tree algorithms,
  plus breadth-first, depth-first,
  uniform-cost, greedy best-first,
  A*, depth-limited, iterative deepening, iterative deepening A*, and
  bidirectional search. Edit a weighted graph as JSON, choose start and goal
  nodes for searches, or visualize the minimum spanning tree and its total
  weight. The MST view requires a connected undirected graph with matching
  costs listed in both directions. Prim's visualization highlights the growing
  tree one edge at a time from a selected starting node.
- **Array search:** linear, binary, ternary, and Fibonacci search. Ordered
  searches validate that the input is ascending.
- **Sorting:** bubble, insertion, selection, merge, shell, heap, counting,
  radix, pigeonhole, and bucket sort using a sequence of up to 50 integers.
- **Numeric algorithms:** run binary GCD and gradient descent on an editable
  starting value.
- **Hill climbing:** follow a local optimization search on a one-dimensional
  objective.
- **Additional algorithms:** compare Dijkstra distances on the editable graph,
  run simulated annealing on the hill-climbing objective, compare minimax with
  alpha-beta pruning and expectimax on sample game trees, classify points with k-nearest
  neighbors, fit a LightGBM-style gradient booster, and evolve a binary string
  with a genetic algorithm. Step-by-step
  traces show annealing proposals and decisions, minimax evaluations and
  propagated scores, alpha-beta cutoffs and skipped branches, nearest-neighbor
  distances, and genetic-algorithm fitness. Train a decision tree from labeled
  2D points using either Gini impurity or entropy, and inspect its Graphviz
  visualization, depth, leaves, training accuracy, and per-node split
  calculations. Run exact inference on a discrete Bayesian network and inspect
  how sprinkler and wet-grass evidence changes the probability of rain. Run
  K-means clustering on
  editable 2D points and step through assignments, centroid positions, and
  inertia. The belief-state view illustrates prediction and observation updates
  for a hidden weather state. The graph-search view also
  shows the edge cost and cumulative path cost at every route step.
- **TensorFlow:** train a small neural network on synthetic regression data and
  view its predictions, training-loss curve, and a diagram of its neurons,
  sample activations, and learned connection weights. TensorFlow is imported
  only when training is requested.
- **Flask JSON API:** run graph searches from another application or script.

## Complexity information

The visual interface shows the time and auxiliary space complexity for the
selected graph search, array search, sorting, optimization, game-search, and
machine-learning algorithm. The values use standard asymptotic notation:
`n` is the input size, `V` and `E` are graph vertices and edges, `b` is the
branching factor, `d` is search depth, and `k` is the number of clusters or
sorting buckets. Heuristic-search, randomized, and implementation-dependent
values describe their usual or worst-case behavior as applicable.

## Run the Streamlit app

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In the graph editor, each node maps to neighboring nodes and non-negative edge
costs:

```json
{
  "A": {"B": 2, "C": 4},
  "B": {"A": 2},
  "C": {"A": 4}
}
```

Heuristic-based searches require a finite, non-negative heuristic value for
every node. A* finds an optimal route when the heuristic is admissible (and
graph-search A* is guaranteed optimal with a consistent heuristic); greedy
best-first search is not guaranteed to find the lowest-cost route. Breadth-first
and bidirectional search minimize the number of edges, not the total weight.

## Run the Flask API

Run this in a separate terminal; the API and Streamlit app share the same search
implementation:

```bash
python -m flask --app api run --host 127.0.0.1 --port 5000
```

Health check: `GET http://127.0.0.1:5000/health`

Search: `POST http://127.0.0.1:5000/api/search`

```json
{
  "graph": {"A": {"B": 2}, "B": {}},
  "start": "A",
  "goal": "B",
  "algorithm": "Uniform-cost search"
}
```

For A* or greedy best-first search, include a `heuristic` object with a value
for every graph node. Depth-limited methods accept an optional `max_depth`
integer (default `20`). Successful responses include `order`, `path`, `cost`,
`found`, and `expanded`; invalid requests return HTTP 400 with an `error`
message.

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub.
2. Create an app in Streamlit Community Cloud, select the repository, and set
   the main file to `app.py`.
3. Deploy. The platform installs Streamlit, TensorFlow, and Flask from
   `requirements.txt`.

The Streamlit deployment hosts the visual app. The Flask API is a separate
process and should be deployed as its own web service if it needs to be
available publicly.

## Run tests

```bash
python -m unittest
```
