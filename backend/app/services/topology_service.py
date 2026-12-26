"""Network topology graph built only from persisted flows (never invented nodes)."""
from __future__ import annotations

import ipaddress
from datetime import timedelta
from typing import Any

from sqlalchemy.orm import Session

from ..database.base import utcnow
from ..database.models import NetworkFlow

TOPOLOGY_SOURCES = ("synthetic_simulation", "synthetic_monitoring", "live_capture")
MAX_TOPOLOGY_FLOWS = 8000
MAX_NODES = 150
MAX_EDGES = 250


def _ip_kind(ip: str) -> tuple[str, bool]:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return "unknown", False
    if addr.is_loopback:
        return "loopback", False
    if addr.is_private:
        return "private", True
    return "public", False


def build_topology(db: Session, *, hours: int = 24, source: str | None = None) -> dict[str, Any]:
    hours = max(1, min(720, int(hours)))
    since = utcnow() - timedelta(hours=hours)
    q = db.query(NetworkFlow).filter(
        NetworkFlow.timestamp >= since,
        NetworkFlow.source.in_(TOPOLOGY_SOURCES),
        NetworkFlow.src_ip != NetworkFlow.dst_ip,
    )
    if source and source in TOPOLOGY_SOURCES:
        q = q.filter(NetworkFlow.source == source)
    rows = (
        q.order_by(NetworkFlow.timestamp.desc())
        .limit(MAX_TOPOLOGY_FLOWS + 1)
        .with_entities(
            NetworkFlow.src_ip,
            NetworkFlow.dst_ip,
            NetworkFlow.src_port,
            NetworkFlow.dst_port,
            NetworkFlow.protocol_name,
            NetworkFlow.verdict,
            NetworkFlow.risk_score,
            NetworkFlow.byte_count,
            NetworkFlow.timestamp,
            NetworkFlow.source,
        )
        .all()
    )
    truncated = len(rows) > MAX_TOPOLOGY_FLOWS
    rows = rows[:MAX_TOPOLOGY_FLOWS]

    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str], dict[str, Any]] = {}

    def ensure_node(ip: str) -> dict[str, Any]:
        node = nodes.get(ip)
        if node is None:
            kind, private = _ip_kind(ip)
            node = {
                "id": ip,
                "kind": kind,
                "private": private,
                "flows": 0,
                "benign": 0,
                "suspicious": 0,
                "malicious": 0,
                "outbound_flows": 0,
                "inbound_flows": 0,
                "bytes": 0,
                "max_risk": 0.0,
                "ports": set(),
                "last_seen": None,
            }
            nodes[ip] = node
        return node

    for r in rows:
        src = ensure_node(r.src_ip)
        dst = ensure_node(r.dst_ip)
        ts = r.timestamp
        for node, direction in ((src, "out"), (dst, "in")):
            node["flows"] += 1
            node[r.verdict] = node.get(r.verdict, 0) + 1
            node["outbound_flows" if direction == "out" else "inbound_flows"] += 1
            node["bytes"] += int(r.byte_count or 0)
            node["max_risk"] = max(node["max_risk"], float(r.risk_score or 0.0))
            if r.dst_port:
                node["ports"].add(int(r.dst_port))
            if node["last_seen"] is None or ts > node["last_seen"]:
                node["last_seen"] = ts
        key = (r.src_ip, r.dst_ip)
        edge = edges.get(key)
        if edge is None:
            edge = {
                "id": f"{r.src_ip}->{r.dst_ip}",
                "source": r.src_ip,
                "target": r.dst_ip,
                "flows": 0,
                "benign": 0,
                "suspicious": 0,
                "malicious": 0,
                "bytes": 0,
                "max_risk": 0.0,
                "ports": {},
                "protocols": set(),
                "sources": set(),
                "last_seen": ts,
            }
            edges[key] = edge
        edge["flows"] += 1
        edge[r.verdict] = edge.get(r.verdict, 0) + 1
        edge["bytes"] += int(r.byte_count or 0)
        edge["max_risk"] = max(edge["max_risk"], float(r.risk_score or 0.0))
        if r.dst_port:
            edge["ports"][int(r.dst_port)] = edge["ports"].get(int(r.dst_port), 0) + 1
        if r.protocol_name:
            edge["protocols"].add(r.protocol_name)
        edge["sources"].add(r.source)
        if ts > edge["last_seen"]:
            edge["last_seen"] = ts

    # Keep the most significant nodes/edges if the graph would be too large for the UI.
    nodes_truncated = len(nodes) > MAX_NODES
    if nodes_truncated:
        top_nodes = sorted(nodes.values(), key=lambda n: (n["flows"], n["max_risk"]), reverse=True)[:MAX_NODES]
        keep = {n["id"] for n in top_nodes}
        nodes = {k: v for k, v in nodes.items() if k in keep}
        edges = {k: v for k, v in edges.items() if k[0] in keep and k[1] in keep}
    edges_truncated = len(edges) > MAX_EDGES
    if edges_truncated:
        top_edges = sorted(edges.items(), key=lambda kv: (kv[1]["flows"], kv[1]["max_risk"]), reverse=True)[:MAX_EDGES]
        edges = dict(top_edges)

    node_list = []
    for node in nodes.values():
        malicious_ratio = node["malicious"] / max(node["flows"], 1)
        node_list.append(
            {
                "id": node["id"],
                "kind": node["kind"],
                "private": node["private"],
                "flows": node["flows"],
                "benign": node["benign"],
                "suspicious": node["suspicious"],
                "malicious": node["malicious"],
                "outbound_flows": node["outbound_flows"],
                "inbound_flows": node["inbound_flows"],
                "bytes": node["bytes"],
                "max_risk": round(node["max_risk"], 1),
                "malicious_ratio": round(malicious_ratio, 3),
                "ports": sorted(node["ports"])[:20],
                "last_seen": node["last_seen"],
                "role": "internal" if node["private"] else ("loopback" if node["kind"] == "loopback" else "external"),
            }
        )
    edge_list = []
    for edge in edges.values():
        top_ports = sorted(edge["ports"].items(), key=lambda kv: -kv[1])[:6]
        edge_list.append(
            {
                "id": edge["id"],
                "source": edge["source"],
                "target": edge["target"],
                "flows": edge["flows"],
                "benign": edge["benign"],
                "suspicious": edge["suspicious"],
                "malicious": edge["malicious"],
                "bytes": edge["bytes"],
                "max_risk": round(edge["max_risk"], 1),
                "top_ports": [{"port": p, "flows": c} for p, c in top_ports],
                "protocols": sorted(edge["protocols"]),
                "sources": sorted(edge["sources"]),
                "last_seen": edge["last_seen"],
            }
        )
    node_list.sort(key=lambda n: (n["flows"], n["max_risk"]), reverse=True)
    edge_list.sort(key=lambda e: (e["flows"], e["max_risk"]), reverse=True)

    kinds: dict[str, int] = {}
    for n in node_list:
        kinds[n["kind"]] = kinds.get(n["kind"], 0) + 1

    return {
        "generated_at": utcnow(),
        "window_hours": hours,
        "source_filter": source if source in TOPOLOGY_SOURCES else None,
        "sources_included": list(TOPOLOGY_SOURCES),
        "excluded_sources_note": "CSV/dataset analysis rows have no IP endpoints and are never plotted in the topology.",
        "nodes": node_list,
        "edges": edge_list,
        "stats": {
            "nodes": len(node_list),
            "edges": len(edge_list),
            "flows_considered": len(rows),
            "truncated_flows": truncated,
            "truncated_nodes": nodes_truncated,
            "truncated_edges": edges_truncated,
            "node_kinds": kinds,
            "max_nodes": MAX_NODES,
            "max_edges": MAX_EDGES,
        },
    }
