"""
Interactive graph visualization using pyvis.
"""

from typing import Dict
from pyvis.network import Network


class GraphVisualizer:
    def __init__(self) -> None:
        self.type_colors: Dict[str, str] = {
            "PERSON": "#f59e0b",
            "ORG": "#3b82f6",
            "GPE": "#10b981",
            "LOC": "#22c55e",
            "PRODUCT": "#a855f7",
            "EVENT": "#f97316",
            "WORK_OF_ART": "#ec4899",
            "LANGUAGE": "#14b8a6",
            "DATE": "#64748b",
            "TIME": "#475569",
            "UNKNOWN": "#94a3b8"
        }

    def _get_color(self, entity_type: str) -> str:
        return self.type_colors.get(entity_type, "#6b7280")

    def create_interactive_graph(self, graph, output_path: str) -> None:
        net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="#111827")
        net.barnes_hut()

        for node, data in graph.nodes(data=True):
            entity_type = data.get("type", "UNKNOWN")
            count = data.get("count", 1)
            net.add_node(
                node,
                label=node,
                title=f"Type: {entity_type}<br>Mentions: {count}",
                color=self._get_color(entity_type),
                value=count
            )

        for source, target, data in graph.edges(data=True):
            rel = data.get("relation", "RELATED")
            net.add_edge(source, target, label=rel, title=rel)

        net.set_options(
            "var options = {"
            "  \"nodes\": {\"shape\": \"dot\"},"
            "  \"edges\": {\"arrows\": {\"to\": {\"enabled\": true}}},"
            "  \"physics\": {\"stabilization\": {\"iterations\": 150}}"
            "}"
        )

        net.write_html(output_path)

    def create_legend_html(self) -> str:
        items = []
        for label, color in self.type_colors.items():
            items.append(
                f"<div style='display:flex;align-items:center;margin:4px 0;'>"
                f"<span style='width:12px;height:12px;border-radius:50%;"
                f"background:{color};display:inline-block;margin-right:8px;'></span>"
                f"<span style='font-size:14px'>{label}</span>"
                f"</div>"
            )
        legend = "".join(items)
        return f"<div style='padding:8px;border:1px solid #e5e7eb;border-radius:6px'>{legend}</div>"
