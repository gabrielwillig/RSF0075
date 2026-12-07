import argparse
import heapq
import math
import random
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import networkx as nx

from topology_utils import prompt_node, render_graph, sort_nodes

Coord2D = Tuple[float, float]


@dataclass(frozen=True)
class LinkQoS:
    bandwidth: float
    delay: float
    success_prob: float

    @property
    def loss_prob(self) -> float:
        return max(0.0, 1.0 - self.success_prob)


@dataclass(frozen=True)
class HelloPacket:
    sender_id: str


@dataclass(frozen=True)
class LSALink:
    neighbor_id: str
    qos: LinkQoS


@dataclass(frozen=True)
class LSAPacket:
    origin_id: str
    seq_num: int
    links: Tuple[LSALink, ...]


@dataclass(frozen=True)
class RoutingEntry:
    destination: str
    next_hop: str
    hops: int
    bandwidth: float
    delay: float
    success_prob: float
    path: Tuple[str, ...]

    @property
    def loss_prob(self) -> float:
        return max(0.0, 1.0 - self.success_prob)


@dataclass
class WirelessNode:
    node_id: str
    neighbors: Dict[str, LinkQoS] = field(default_factory=dict)
    lsdb: Dict[str, Dict[str, LinkQoS]] = field(default_factory=dict)
    known_lsas: Dict[str, LSAPacket] = field(default_factory=dict)
    local_graph: nx.Graph = field(default_factory=nx.Graph)
    lsa_seq_num: int = 0
    seen_lsa_seqs: Dict[str, int] = field(default_factory=dict)
    routing_table: Dict[str, RoutingEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.local_graph.add_node(self.node_id)

    def begin_hello_cycle(self) -> Dict[str, LinkQoS]:
        previous = dict(self.neighbors)
        self.neighbors.clear()
        return previous

    def receive_hello(self, packet: HelloPacket, qos: LinkQoS) -> None:
        self.neighbors[packet.sender_id] = qos

    def finalize_hello_cycle(self, previous_neighbors: Dict[str, LinkQoS]) -> Tuple[bool, Set[str]]:
        changed = self.neighbors != previous_neighbors
        new_neighbors = set(self.neighbors.keys()) - set(previous_neighbors.keys())
        self.lsdb[self.node_id] = dict(self.neighbors)
        self._rebuild_local_graph()
        return changed, new_neighbors

    def create_lsa(self) -> LSAPacket:
        self.lsa_seq_num += 1
        links = tuple(
            LSALink(neighbor_id=nbr, qos=self.neighbors[nbr])
            for nbr in sort_nodes(self.neighbors.keys())
        )
        lsa = LSAPacket(
            origin_id=self.node_id,
            seq_num=self.lsa_seq_num,
            links=links,
        )
        self.seen_lsa_seqs[self.node_id] = self.lsa_seq_num
        self.known_lsas[self.node_id] = lsa
        self.lsdb[self.node_id] = dict(self.neighbors)
        self._rebuild_local_graph()
        return lsa

    def receive_lsa(
        self, packet: LSAPacket, from_neighbor: str
    ) -> Tuple[bool, List[str]]:
        if self.seen_lsa_seqs.get(packet.origin_id, 0) >= packet.seq_num:
            return False, []

        self.seen_lsa_seqs[packet.origin_id] = packet.seq_num
        self.known_lsas[packet.origin_id] = packet
        self.lsdb[packet.origin_id] = {
            item.neighbor_id: item.qos for item in packet.links
        }
        self._rebuild_local_graph()

        forward_targets = sort_nodes(
            nbr for nbr in self.neighbors.keys() if nbr != from_neighbor
        )
        return True, forward_targets

    def _rebuild_local_graph(self) -> None:
        graph = nx.Graph()
        graph.add_node(self.node_id)

        for nbr, qos in self.neighbors.items():
            _set_edge_qos(graph, self.node_id, nbr, qos)

        for u, nbr_map in self.lsdb.items():
            if u == self.node_id:
                continue
            for v, qos in nbr_map.items():
                if v == self.node_id:
                    if u in self.neighbors:
                        _set_edge_qos(graph, self.node_id, u, self.neighbors[u])
                    continue
                if v in self.lsdb:
                    if u not in self.lsdb[v]:
                        continue
                    seq_u = self.seen_lsa_seqs.get(u, 0)
                    seq_v = self.seen_lsa_seqs.get(v, 0)
                    chosen_qos = qos if seq_u >= seq_v else self.lsdb[v][u]
                    _set_edge_qos(graph, u, v, chosen_qos)
                else:
                    _set_edge_qos(graph, u, v, qos)

        reachable = nx.node_connected_component(graph, self.node_id)
        self.local_graph = graph.subgraph(reachable).copy()

    def compute_routing_table(self) -> None:
        """Compute Shortest-Widest paths (Wang & Crowcroft, 1996):
        1. Maximize concave bottleneck bandwidth.
        2. Break ties by minimizing additive accumulated delay (then maximizing success_prob).
        """
        self.routing_table.clear()
        self.routing_table[self.node_id] = RoutingEntry(
            destination=self.node_id,
            next_hop="-",
            hops=0,
            bandwidth=math.inf,
            delay=0.0,
            success_prob=1.0,
            path=(self.node_id,),
        )

        # Step 1: Widest-path Dijkstra to find optimal bottleneck bandwidth B*(s, d)
        max_bw: Dict[str, float] = {self.node_id: math.inf}
        widest_pq: List[Tuple[float, str]] = [(-math.inf, self.node_id)]

        while widest_pq:
            neg_bw, u = heapq.heappop(widest_pq)
            curr_bw = -neg_bw
            if curr_bw < max_bw.get(u, -1.0):
                continue
            for v, data in self.local_graph[u].items():
                cand_bw = min(curr_bw, float(data["bandwidth"]))
                if cand_bw > max_bw.get(v, -1.0):
                    max_bw[v] = cand_bw
                    heapq.heappush(widest_pq, (-cand_bw, v))

        # Group destinations by their optimal bottleneck bandwidth
        bw_groups: Dict[float, List[str]] = {}
        for dest in sort_nodes(self.local_graph.nodes()):
            if dest == self.node_id or dest not in max_bw:
                continue
            bw_groups.setdefault(max_bw[dest], []).append(dest)

        # Step 2: Shortest-delay Dijkstra on subgraph {e : bandwidth(e) >= b_star}
        for b_star, targets in bw_groups.items():
            target_set = set(targets)
            best_cost: Dict[str, Tuple[float, float, int]] = {
                self.node_id: (0.0, 0.0, 0)
            }
            best_path: Dict[str, Tuple[str, ...]] = {
                self.node_id: (self.node_id,)
            }
            pq: List[Tuple[float, float, int, Tuple[str, ...], str]] = [
                (0.0, 0.0, 0, (self.node_id,), self.node_id)
            ]
            settled: Set[str] = set()

            while pq and not target_set.issubset(settled):
                acc_delay, neg_log_p, hops, path, u = heapq.heappop(pq)
                if u in settled:
                    continue
                settled.add(u)

                for v, data in self.local_graph[u].items():
                    if float(data["bandwidth"]) < b_star or v in settled:
                        continue
                    edge_delay = float(data["delay"])
                    edge_prob = max(1e-9, min(1.0, float(data["success_prob"])))
                    cand_cost = (
                        round(acc_delay + edge_delay, 6),
                        round(neg_log_p - math.log(edge_prob), 9),
                        hops + 1,
                    )
                    if cand_cost < best_cost.get(v, (math.inf, math.inf, 10**9)):
                        best_cost[v] = cand_cost
                        next_path = path + (v,)
                        best_path[v] = next_path
                        heapq.heappush(
                            pq,
                            (cand_cost[0], cand_cost[1], cand_cost[2], next_path, v),
                        )

            for dest in targets:
                path = best_path[dest]
                edges_data = [
                    self.local_graph[u][v]
                    for u, v in zip(path[:-1], path[1:])
                ]
                bottleneck_bw = min(float(d["bandwidth"]) for d in edges_data)
                total_delay = round(sum(float(d["delay"]) for d in edges_data), 2)
                total_prob = round(
                    math.prod(float(d["success_prob"]) for d in edges_data), 4
                )
                self.routing_table[dest] = RoutingEntry(
                    destination=dest,
                    next_hop=path[1],
                    hops=len(path) - 1,
                    bandwidth=bottleneck_bw,
                    delay=total_delay,
                    success_prob=total_prob,
                    path=path,
                )


def _set_edge_qos(graph: nx.Graph, u: str, v: str, qos: LinkQoS) -> None:
    graph.add_edge(
        u,
        v,
        bandwidth=qos.bandwidth,
        delay=qos.delay,
        success_prob=qos.success_prob,
        weight=qos.delay,
    )


def _derive_link_qos(
    pos_u: Coord2D, pos_v: Coord2D, radio_range: float, rng: random.Random
) -> LinkQoS:
    dist = math.hypot(pos_u[0] - pos_v[0], pos_u[1] - pos_v[1])
    ratio = min(1.0, dist / max(1e-6, radio_range))

    bandwidth = round(
        max(10.0, min(100.0, 96.0 - 76.0 * (ratio**1.7) + rng.uniform(-4.0, 4.0))),
        1,
    )
    delay = round(
        max(1.5, min(35.0, 2.5 + 24.0 * (ratio**1.4) + rng.uniform(-1.0, 1.0))),
        1,
    )
    success_prob = round(
        max(0.82, min(0.998, 0.995 - 0.14 * (ratio**1.8) + rng.uniform(-0.008, 0.008))),
        3,
    )
    return LinkQoS(bandwidth=bandwidth, delay=delay, success_prob=success_prob)


@dataclass
class WirelessEnvironment:
    num_nodes: int
    radio_range: float
    positions: Dict[str, Coord2D]
    graph: nx.Graph
    rng: random.Random
    mobility_step: int = 0

    def move_nodes(
        self, count: int, step_size: float
    ) -> Tuple[Dict[str, Tuple[Coord2D, Coord2D]], List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
        node_ids = sort_nodes(self.positions.keys())
        k = max(1, min(len(node_ids), count))
        moving_ids = sort_nodes(self.rng.sample(node_ids, k))
        old_positions = dict(self.positions)
        old_edges = {tuple(sort_nodes(e)) for e in self.graph.edges()}

        chosen_positions: Optional[Dict[str, Coord2D]] = None
        for attempt in range(30):
            candidate = dict(old_positions)
            pull = 0.0 if attempt < 18 else 0.25
            for nid in moving_ids:
                ox, oy = old_positions[nid]
                angle = self.rng.uniform(0.0, 2.0 * math.pi)
                dist = self.rng.uniform(0.35 * step_size, step_size)
                nx_pos = ox + dist * math.cos(angle) + pull * (0.5 - ox)
                ny_pos = oy + dist * math.sin(angle) + pull * (0.5 - oy)
                candidate[nid] = (
                    max(0.0, min(1.0, nx_pos)),
                    max(0.0, min(1.0, ny_pos)),
                )

            test_adj = nx.Graph()
            test_adj.add_nodes_from(node_ids)
            for i, u in enumerate(node_ids):
                for v in node_ids[i + 1 :]:
                    if math.hypot(
                        candidate[u][0] - candidate[v][0],
                        candidate[u][1] - candidate[v][1],
                    ) <= self.radio_range:
                        test_adj.add_edge(u, v)

            if nx.is_connected(test_adj):
                chosen_positions = candidate
                cand_edges = {tuple(sort_nodes(e)) for e in test_adj.edges()}
                if cand_edges != old_edges or attempt >= 8:
                    break
            elif attempt == 29 and chosen_positions is None:
                chosen_positions = candidate

        assert chosen_positions is not None
        self.mobility_step += 1
        self.positions = chosen_positions
        moved_set = set(moving_ids)

        new_graph = nx.Graph()
        new_graph.add_nodes_from(node_ids)
        added_links: List[Tuple[str, str]] = []
        removed_links: List[Tuple[str, str]] = []
        updated_links: List[Tuple[str, str]] = []

        for i, u in enumerate(node_ids):
            for v in node_ids[i + 1 :]:
                pair = (u, v)
                dist = math.hypot(
                    self.positions[u][0] - self.positions[v][0],
                    self.positions[u][1] - self.positions[v][1],
                )
                was_active = self.graph.has_edge(u, v)
                is_active = dist <= self.radio_range

                if is_active:
                    if was_active and u not in moved_set and v not in moved_set:
                        prev = self.graph[u][v]
                        qos = LinkQoS(
                            bandwidth=float(prev["bandwidth"]),
                            delay=float(prev["delay"]),
                            success_prob=float(prev["success_prob"]),
                        )
                    else:
                        qos = _derive_link_qos(
                            self.positions[u], self.positions[v], self.radio_range, self.rng
                        )
                        if was_active:
                            updated_links.append(pair)
                        else:
                            added_links.append(pair)
                    _set_edge_qos(new_graph, u, v, qos)
                elif was_active:
                    removed_links.append(pair)

        self.graph = new_graph
        movements = {
            nid: (old_positions[nid], self.positions[nid]) for nid in moving_ids
        }
        return movements, added_links, removed_links, updated_links


def generate_wireless_environment(
    num_nodes: int, seed: Optional[int] = None
) -> WirelessEnvironment:
    rng = random.Random(seed)
    radius = max(0.38, min(0.9, math.sqrt(2.3 * math.log(num_nodes) / num_nodes)))

    for _ in range(40):
        attempt_seed = rng.randint(0, 10**9)
        raw_graph = nx.random_geometric_graph(num_nodes, radius, seed=attempt_seed)
        if nx.is_connected(raw_graph):
            positions: Dict[str, Coord2D] = {
                str(i + 1): (
                    float(raw_graph.nodes[i]["pos"][0]),
                    float(raw_graph.nodes[i]["pos"][1]),
                )
                for i in range(num_nodes)
            }
            graph = nx.Graph()
            node_ids = [str(i + 1) for i in range(num_nodes)]
            graph.add_nodes_from(node_ids)
            for u_idx, v_idx in sorted(raw_graph.edges()):
                u, v = str(u_idx + 1), str(v_idx + 1)
                qos = _derive_link_qos(positions[u], positions[v], radius, rng)
                _set_edge_qos(graph, u, v, qos)
            return WirelessEnvironment(
                num_nodes=num_nodes,
                radio_range=radius,
                positions=positions,
                graph=graph,
                rng=rng,
            )
        radius = min(1.5, radius + 0.05)

    # Fallback: connected spatial layout with sufficient radio range
    positions = {
        str(i + 1): (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))
        for i in range(num_nodes)
    }
    radius = 1.45
    graph = nx.Graph()
    node_ids = [str(i + 1) for i in range(num_nodes)]
    graph.add_nodes_from(node_ids)
    for i, u in enumerate(node_ids):
        for v in node_ids[i + 1 :]:
            qos = _derive_link_qos(positions[u], positions[v], radius, rng)
            _set_edge_qos(graph, u, v, qos)
    return WirelessEnvironment(
        num_nodes=num_nodes,
        radio_range=radius,
        positions=positions,
        graph=graph,
        rng=rng,
    )


def _format_tag(origin_id: str, *involved_ids: str) -> str:
    return "[ORIGIN]" if origin_id in involved_ids else "        "


def _node_converged_to_environment(node: WirelessNode, physical_graph: nx.Graph) -> bool:
    expected_nodes = nx.node_connected_component(physical_graph, node.node_id)
    expected_sub = physical_graph.subgraph(expected_nodes)
    if set(node.local_graph.nodes()) != set(expected_sub.nodes()):
        return False
    if node.local_graph.number_of_edges() != expected_sub.number_of_edges():
        return False
    for u, v, data in expected_sub.edges(data=True):
        if not node.local_graph.has_edge(u, v):
            return False
        nd = node.local_graph[u][v]
        if (
            nd.get("bandwidth") != data.get("bandwidth")
            or nd.get("delay") != data.get("delay")
            or nd.get("success_prob") != data.get("success_prob")
        ):
            return False
    return True


def run_link_state_discovery(
    physical_graph: nx.Graph,
    origin_id: str,
    nodes: Optional[Dict[str, WirelessNode]] = None,
    event_label: str = "INITIAL DISCOVERY",
) -> Tuple[Dict[str, WirelessNode], Dict[str, int]]:
    node_ids = sort_nodes(physical_graph.nodes())
    is_initial = nodes is None
    if nodes is None:
        nodes = {nid: WirelessNode(node_id=nid) for nid in node_ids}

    stats = {
        "hello_sent": 0,
        "lsa_originated": 0,
        "lsa_synced": 0,
        "lsa_forwarded": 0,
        "lsa_accepted": 0,
        "lsa_dropped": 0,
        "rounds": 0,
    }

    print("\n" + "=" * 78)
    print(
        f"PHASE 1 ({event_label}): NEIGHBOR & QoS DISCOVERY (HELLO) | "
        f"Highlight: Node {origin_id}"
    )
    print("=" * 78)

    prev_neighbors_map = {
        nid: nodes[nid].begin_hello_cycle() for nid in node_ids
    }

    for sender_id in node_ids:
        packet = HelloPacket(sender_id=sender_id)
        physical_neighbors = sort_nodes(physical_graph.neighbors(sender_id))
        stats["hello_sent"] += 1
        tag = _format_tag(origin_id, sender_id)
        print(
            f"{tag} HELLO TX | Node {sender_id} broadcasts HELLO -> {physical_neighbors}"
        )
        for nbr_id in physical_neighbors:
            edge = physical_graph[sender_id][nbr_id]
            qos = LinkQoS(
                bandwidth=float(edge["bandwidth"]),
                delay=float(edge["delay"]),
                success_prob=float(edge["success_prob"]),
            )
            nodes[nbr_id].receive_hello(packet, qos)
            if nbr_id == origin_id or sender_id == origin_id:
                rx_tag = _format_tag(origin_id, sender_id, nbr_id)
                print(
                    f"{rx_tag} HELLO RX | Node {nbr_id} <- Node {sender_id} "
                    f"[BW={qos.bandwidth:.1f}Mb, Delay={qos.delay:.1f}ms, P_succ={qos.success_prob:.3f}]"
                )

    changed_nodes: List[str] = []
    newly_formed_neighbors: Dict[str, Set[str]] = {}
    for nid in node_ids:
        changed, new_nbrs = nodes[nid].finalize_hello_cycle(prev_neighbors_map[nid])
        if is_initial or changed:
            changed_nodes.append(nid)
        if new_nbrs:
            newly_formed_neighbors[nid] = new_nbrs

    print(
        f"\n[Phase 1 Summary] Node {origin_id} 1-hop neighbors: "
        f"{sort_nodes(nodes[origin_id].neighbors.keys())} | "
        f"Nodes with link/QoS updates: {changed_nodes}"
    )

    print("\n" + "=" * 78)
    print(
        f"PHASE 2 ({event_label}): QoS TOPOLOGY FLOODING (LSA) | "
        f"Highlight: Node {origin_id}"
    )
    print("=" * 78)

    in_flight: deque[Tuple[str, str, LSAPacket]] = deque()

    for nid in changed_nodes:
        lsa = nodes[nid].create_lsa()
        stats["lsa_originated"] += 1
        targets = sort_nodes(nodes[nid].neighbors.keys())
        tag = _format_tag(origin_id, nid)
        nbr_summary = [
            f"{lnk.neighbor_id}({lnk.qos.bandwidth:.0f}M/{lnk.qos.delay:.0f}ms/{lnk.qos.success_prob:.2f})"
            for lnk in lsa.links
        ]
        print(
            f"{tag} LSA ORIGINATE | Node {nid} -> LSA(origin={lsa.origin_id}, "
            f"seq={lsa.seq_num}, links={nbr_summary}) to {targets}"
        )
        for target_id in targets:
            in_flight.append((nid, target_id, lsa))

    # Synchronize known LSDB entries across newly formed adjacencies (partition healing)
    if not is_initial:
        for nid, new_nbrs in newly_formed_neighbors.items():
            for target_id in sort_nodes(new_nbrs):
                for origin_key, known_lsa in nodes[nid].known_lsas.items():
                    if origin_key == nid:
                        continue
                    stats["lsa_synced"] += 1
                    in_flight.append((nid, target_id, known_lsa))

    round_num = 0
    while in_flight:
        round_num += 1
        stats["rounds"] = round_num
        round_size = len(in_flight)
        next_round: deque[Tuple[str, str, LSAPacket]] = deque()
        print(f"\n--- Flooding Round {round_num} ({round_size} packets in transit) ---")

        for _ in range(round_size):
            sender_id, receiver_id, lsa = in_flight.popleft()
            accepted, forward_targets = nodes[receiver_id].receive_lsa(lsa, sender_id)
            tag = _format_tag(origin_id, sender_id, receiver_id, lsa.origin_id)

            if accepted:
                stats["lsa_accepted"] += 1
                fwd_info = (
                    f" -> forward to {forward_targets}"
                    if forward_targets
                    else " -> no further hops"
                )
                if tag.strip():
                    print(
                        f"{tag} LSA RX/ACCEPT | Node {receiver_id} <- from {sender_id} "
                        f"[LSA origin={lsa.origin_id}, seq={lsa.seq_num}]{fwd_info}"
                    )
                for target_id in forward_targets:
                    stats["lsa_forwarded"] += 1
                    next_round.append((receiver_id, target_id, lsa))
            else:
                stats["lsa_dropped"] += 1
                if tag.strip():
                    print(
                        f"{tag} LSA RX/DROP   | Node {receiver_id} <- from {sender_id} "
                        f"[duplicate/older LSA origin={lsa.origin_id}, seq={lsa.seq_num}]"
                    )

        converged_count = sum(
            1
            for node in nodes.values()
            if _node_converged_to_environment(node, physical_graph)
        )
        print(
            f"[Round {round_num} Status] Converged nodes: "
            f"{converged_count}/{len(nodes)}"
        )
        in_flight = next_round

    for node in nodes.values():
        node.compute_routing_table()

    converged_total = sum(
        1
        for node in nodes.values()
        if _node_converged_to_environment(node, physical_graph)
    )
    print("\n" + "=" * 78)
    print(f"CONVERGENCE SUMMARY ({event_label})")
    print("=" * 78)
    print(f"Nodes converged: {converged_total}/{len(nodes)}")
    print(
        f"HELLO broadcasts: {stats['hello_sent']} | "
        f"LSAs originated: {stats['lsa_originated']} | "
        f"LSAs forwarded: {stats['lsa_forwarded']}"
    )
    print(
        f"LSA deliveries accepted: {stats['lsa_accepted']} | "
        f"Duplicates dropped: {stats['lsa_dropped']} | "
        f"Flooding rounds: {stats['rounds']}"
    )

    return nodes, stats


def print_routing_tables(nodes: Dict[str, WirelessNode]) -> None:
    print("\n" + "=" * 92)
    print(
        "COMPUTED QoS ROUTING TABLES (SHORTEST-WIDEST: MAX BOTTLENECK BW, MIN DELAY)"
    )
    print("=" * 92)

    for nid in sort_nodes(nodes.keys()):
        node = nodes[nid]
        print(f"\nNode {nid} Routing Table:")
        header = (
            f"  {'Dest':<6} {'Next Hop':<10} {'Hops':<6} "
            f"{'BW (Mbps)':<11} {'Delay (ms)':<12} {'P_succ (Loss)':<19} {'Full Path'}"
        )
        print(header)
        print("  " + "-" * (len(header) + 12))
        for dest in sort_nodes(node.routing_table.keys()):
            entry = node.routing_table[dest]
            bw_str = "inf" if math.isinf(entry.bandwidth) else f"{entry.bandwidth:.1f}"
            prob_str = f"{entry.success_prob:.4f} ({entry.loss_prob * 100:.2f}%)"
            path_str = " -> ".join(entry.path)
            print(
                f"  {entry.destination:<6} {entry.next_hop:<10} {entry.hops:<6} "
                f"{bw_str:<11} {entry.delay:<12.1f} {prob_str:<19} {path_str}"
            )


def _print_mobility_report(
    step_num: int,
    movements: Dict[str, Tuple[Coord2D, Coord2D]],
    added_links: List[Tuple[str, str]],
    removed_links: List[Tuple[str, str]],
    updated_links: List[Tuple[str, str]],
) -> None:
    print("\n" + "#" * 78)
    print(f"MOBILITY EVENT #{step_num}: {len(movements)} NODE(S) MOVED")
    print("#" * 78)
    for nid in sort_nodes(movements.keys()):
        (ox, oy), (nx_p, ny_p) = movements[nid]
        disp = math.hypot(nx_p - ox, ny_p - oy)
        print(
            f"  Node {nid}: ({ox:.3f}, {oy:.3f}) -> ({nx_p:.3f}, {ny_p:.3f}) "
            f"[delta={disp:.3f}]"
        )
    fmt_pairs = lambda pairs: [f"{u}-{v}" for u, v in pairs] or ["None"]
    print(f"  Links formed : {', '.join(fmt_pairs(added_links))}")
    print(f"  Links broken : {', '.join(fmt_pairs(removed_links))}")
    print(f"  QoS updated  : {', '.join(fmt_pairs(updated_links))}")


def _parse_move_command(entry: str, num_nodes: int, default_count: int) -> Optional[int]:
    parts = entry.strip().lower().split()
    if not parts or parts[0] not in {"m", "move"}:
        return None
    if len(parts) == 1:
        return default_count
    if parts[1] == "all":
        return num_nodes
    try:
        val = int(parts[1])
        if 1 <= val <= num_nodes:
            return val
    except ValueError:
        pass
    print(f"Usage: 'move', 'move all', or 'move <1..{num_nodes}>'.")
    return -1


def run_discovery_cli(
    env: WirelessEnvironment,
    nodes: Dict[str, WirelessNode],
    origin_id: str,
    step_size: float,
    move_ratio: float,
    move_interval: int,
) -> None:
    all_node_ids = sort_nodes(nodes.keys())
    default_move_count = max(1, round(env.num_nodes * move_ratio))
    queries_since_move = 0

    def trigger_mobility(move_count: int) -> None:
        movements, added, removed, updated = env.move_nodes(
            count=move_count, step_size=step_size
        )
        _print_mobility_report(env.mobility_step, movements, added, removed, updated)
        run_link_state_discovery(
            env.graph,
            origin_id=origin_id,
            nodes=nodes,
            event_label=f"MOBILITY STEP #{env.mobility_step}",
        )
        print_routing_tables(nodes)
        discovered = nodes[origin_id].local_graph
        render_graph(
            discovered,
            env.positions,
            title=(
                f"Discovered Wireless QoS Topology | Step #{env.mobility_step} "
                f"(N={discovered.number_of_nodes()}, E={discovered.number_of_edges()})"
            ),
        )

    while True:
        if not plt.fignum_exists(1):
            print("\nTopology window closed. Exiting application.")
            break

        if move_interval > 0 and queries_since_move >= move_interval:
            queries_since_move = 0
            print(
                f"\n[Auto-Mobility] Reached interval of {move_interval} route queries."
            )
            trigger_mobility(default_move_count)

        print("\n" + "-" * 72)
        print(f"Available nodes: {', '.join(all_node_ids)}")
        print(
            "(Commands: <node_id> to inspect route | 'move [k|all]' or 'm' to move nodes | "
            "'tables' or 't' | 'exit' or 'q')"
        )

        src: Optional[str] = None
        while True:
            if not plt.fignum_exists(1):
                print("\nTopology window closed. Exiting application.")
                return

            raw = input("Enter source node or command: ").strip()
            if not raw:
                continue

            lower = raw.lower()
            if lower in {"exit", "quit", "q"}:
                print("\nExiting application. Goodbye!")
                return

            if lower in {"tables", "t"}:
                print_routing_tables(nodes)
                break

            move_req = _parse_move_command(raw, env.num_nodes, default_move_count)
            if move_req is not None:
                if move_req > 0:
                    queries_since_move = 0
                    trigger_mobility(move_req)
                break

            if raw in all_node_ids:
                src = raw
                break

            print(
                f"Error: Unknown node or command '{raw}'. "
                f"Choose a node ({', '.join(all_node_ids)}), 'move', 'tables', or 'q'."
            )

        if src is None:
            continue

        dst = prompt_node(
            prompt_label="destination",
            available_nodes=all_node_ids,
            allow_cancel=True,
        )
        if dst is None:
            print("Selection cancelled. Returning to main prompt.")
            continue

        queries_since_move += 1
        src_node = nodes[src]
        if dst not in src_node.routing_table:
            print(
                f"\n[Result] Destination Node '{dst}' is currently unreachable from Node '{src}'."
            )
            continue

        entry = src_node.routing_table[dst]
        bw_str = (
            "inf (local)"
            if math.isinf(entry.bandwidth)
            else f"{entry.bandwidth:.1f} Mbps"
        )
        print("\n" + "=" * 62)
        print(f"Shortest-Widest Path : {' -> '.join(entry.path)}")
        print(f"Next Hop             : {entry.next_hop} (Hops: {entry.hops})")
        print(f"Bandwidth (Concave)  : {bw_str}")
        print(f"Delay (Additive)     : {entry.delay:.1f} ms")
        print(
            f"Delivery (Mult.)     : {entry.success_prob:.4f} "
            f"({entry.success_prob * 100:.2f}% | Loss: {entry.loss_prob * 100:.2f}%)"
        )
        print("=" * 62)

        if entry.hops > 0:
            path_title = (
                f"Shortest-Widest: {' -> '.join(entry.path)} | "
                f"BW: {entry.bandwidth:.1f}Mb, Delay: {entry.delay:.1f}ms, "
                f"P_succ: {entry.success_prob * 100:.1f}%"
            )
        else:
            path_title = f"Local Node {src} (0 Hops, Delay: 0.0ms, P_succ: 100%)"

        render_graph(
            src_node.local_graph,
            env.positions,
            path=list(entry.path),
            cost=entry.delay,
            path_title=path_title,
        )


def prompt_num_nodes() -> int:
    while True:
        raw = input("Enter the number of wireless nodes (N >= 2): ").strip()
        try:
            value = int(raw)
            if value >= 2:
                return value
            print("Error: Number of nodes must be at least 2.")
        except ValueError:
            print(f"Error: '{raw}' is not a valid integer.")


def prompt_origin_node(available_nodes: List[str]) -> str:
    default_node = available_nodes[0]
    while True:
        raw = input(
            f"Enter origin node to trace discovery log [default: {default_node}]: "
        ).strip()
        if not raw:
            return default_node
        if raw in available_nodes:
            return raw
        print(
            f"Error: Node '{raw}' does not exist. Choose from: {', '.join(available_nodes)}"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Distributed Link-State wireless network discovery simulator "
            "with QoS routing (Wang & Crowcroft, 1996) and node mobility."
        )
    )
    parser.add_argument(
        "num_nodes",
        type=int,
        nargs="?",
        help="Number of wireless nodes to generate (N >= 2)",
    )
    parser.add_argument(
        "--origin",
        type=str,
        default=None,
        help="Origin node ID to highlight in the discovery log",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible topologies and mobility",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.22,
        help="Maximum 2D displacement distance per mobility step (default: 0.22)",
    )
    parser.add_argument(
        "--move-ratio",
        type=float,
        default=0.5,
        help="Fraction of nodes moved per default mobility step in (0, 1] (default: 0.5)",
    )
    parser.add_argument(
        "--move-interval",
        type=int,
        default=0,
        help="Automatically trigger node mobility every K route queries (default: 0 = manual)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.num_nodes is not None:
        if args.num_nodes < 2:
            print("[Error] Number of nodes must be at least 2.", file=sys.stderr)
            sys.exit(1)
        num_nodes = args.num_nodes
    else:
        num_nodes = prompt_num_nodes()

    if args.step_size <= 0:
        print("[Error] --step-size must be positive.", file=sys.stderr)
        sys.exit(1)

    if not (0.0 < args.move_ratio <= 1.0):
        print("[Error] --move-ratio must be in (0.0, 1.0].", file=sys.stderr)
        sys.exit(1)

    if args.move_interval < 0:
        print("[Error] --move-interval cannot be negative.", file=sys.stderr)
        sys.exit(1)

    env = generate_wireless_environment(num_nodes, seed=args.seed)
    available_nodes = sort_nodes(env.graph.nodes())

    if args.origin is not None:
        if args.origin not in available_nodes:
            print(
                f"[Error] Origin node '{args.origin}' is not in 1..{num_nodes}.",
                file=sys.stderr,
            )
            sys.exit(1)
        origin_id = args.origin
    else:
        origin_id = prompt_origin_node(available_nodes)

    nodes, _ = run_link_state_discovery(
        env.graph, origin_id=origin_id, event_label="INITIAL DISCOVERY"
    )
    print_routing_tables(nodes)

    discovered_graph = nodes[origin_id].local_graph

    plt.ion()
    render_graph(
        discovered_graph,
        env.positions,
        title=(
            f"Discovered Wireless QoS Topology "
            f"(N={num_nodes}, E={discovered_graph.number_of_edges()}, R={env.radio_range:.2f})"
        ),
    )

    try:
        run_discovery_cli(
            env=env,
            nodes=nodes,
            origin_id=origin_id,
            step_size=args.step_size,
            move_ratio=args.move_ratio,
            move_interval=args.move_interval,
        )
    finally:
        plt.close("all")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n\nOperation cancelled by user (Ctrl+C). Exiting.")
        sys.exit(0)
