# Wireless Networks - RSF0075 (3a fase 2026 - CPGEI)

Distributed Link-State discovery, QoS routing (Wang & Crowcroft, 1996), and node mobility simulator developed for **Redes sem fio - RSF0075 (3a fase 2026 - CPGEI)**.

## Modules

- `network_discovery.py`: Generates a connected 2D random wireless topology with $N$ nodes and link QoS attributes (`bandwidth` concave, `delay` additive, `success_prob` multiplicative), runs distributed `HELLO` neighbor discovery and `LSA` topology flooding across independent `WirelessNode` instances, computes Shortest-Widest routing tables (maximizing bottleneck bandwidth, breaking ties by minimum delay), and supports 2D node mobility with incremental Link-State re-convergence and Matplotlib visualization.
- `graph.py`: Loads an undirected weighted topology from a text file (`SRC DST WEIGHT`), renders it with Matplotlib, and provides an interactive shortest-path CLI.
- `topology_utils.py`: Shared node sorting, shortest-path calculation, non-blocking Matplotlib rendering (with QoS and scalar edge labels), and interactive CLI prompts.

## Running with `uv`

Run the distributed QoS Link-State and mobility simulator (passing $N$ or entering it interactively):

```bash
uv run network_discovery.py 6
```

Optional flags:

```bash
uv run network_discovery.py 6 --origin 1 --seed 42 --step-size 0.22 --move-ratio 0.5 --move-interval 2
```

Interactive CLI commands inside `network_discovery.py`:
- `<node_id>`: Select source and destination nodes to inspect and highlight the Shortest-Widest QoS path.
- `move [k|all]` (or `m`): Displace nodes in 2D space, trigger `HELLO`/`LSA` re-convergence, recompute QoS routing tables, and refresh the plot.
- `tables` (or `t`): Reprint all nodes' QoS routing tables.
- `exit` / `q` (or `Ctrl+C` / closing the plot window): Exit cleanly.

Run the file-based topology viewer and shortest-path calculator:

```bash
uv run graph.py example.txt
```
