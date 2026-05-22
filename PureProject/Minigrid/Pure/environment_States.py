from __future__ import annotations
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import networkx as nx
from minigrid.core.world_object import Goal, Key, Door


# ---------------------------------------------------------------------------
# State variable base classes (paper §III-A)
# ---------------------------------------------------------------------------

class StateVariable:
    ACTIVE     =  1
    INACTIVE   = -1
    UNOBSERVED =  0

    def __init__(self, name: str):
        self.name  = name
        self.state = self.UNOBSERVED

    def __repr__(self):
        labels = {1: "ACTIVE", -1: "INACTIVE", 0: "UNOBSERVED"}
        return f"{type(self).__name__}({self.name}={labels[self.state]})"


class DSV(StateVariable):
    """Delta SV — fires ACTIVE on a BSV boundary (activation or deactivation)."""

    def __init__(self, name: str, is_activation: bool):
        super().__init__(name)
        self.is_activation = is_activation

    def update(self, prev: int, curr: int):
        if self.is_activation:
            self.state = self.ACTIVE if (prev == self.INACTIVE and curr == self.ACTIVE) else self.INACTIVE
        else:
            self.state = self.ACTIVE if (prev == self.ACTIVE and curr == self.INACTIVE) else self.INACTIVE


class BSV(StateVariable):
    """Basic SV — externally observed. Auto-maintains activation/deactivation DSV pair."""

    def __init__(self, name: str):
        super().__init__(name)
        self._prev              = self.UNOBSERVED
        self.activation_dsv     = DSV(f"{name}_A", is_activation=True)
        self.deactivation_dsv   = DSV(f"{name}_D", is_activation=False)

    @property
    def dsvs(self):
        return (self.activation_dsv, self.deactivation_dsv)

    def update(self, new_state: int):
        self._prev = self.state
        self.state = new_state
        self.activation_dsv.update(self._prev, self.state)
        self.deactivation_dsv.update(self._prev, self.state)


class ActionBSV(StateVariable):
    """BSV for action variables — no DSVs attached (paper footnote 4)."""

    @property
    def dsvs(self):
        return ()

    def update(self, new_state: int):
        self.state = new_state


class CSV(StateVariable):
    """Conditioning SV — learned relationship hypothesis (paper §III-A Def. 3)."""

    def __init__(self, name: str):
        super().__init__(name)
        self.positive_sources: list[StateVariable] = []
        self.negative_sources: list[StateVariable] = []
        self.targets:          list[StateVariable] = []

    def sources_satisfied(self) -> bool:
        return (
            all(s.state == self.ACTIVE   for s in self.positive_sources) and
            all(s.state != self.ACTIVE   for s in self.negative_sources)
        )

    def evaluate(self):
        if not self.sources_satisfied():
            self.state = self.UNOBSERVED
            return
        active   = all(t.state == self.ACTIVE   for t in self.targets)
        inactive = all(t.state == self.INACTIVE for t in self.targets)
        if active:
            self.state = self.ACTIVE
        elif inactive:
            self.state = self.INACTIVE
        else:
            self.state = self.UNOBSERVED


# ---------------------------------------------------------------------------
# Information gain tracker
# ---------------------------------------------------------------------------

class InformationTracker:
    """
    Tracks how 'unusual' each (context, event) pair is.

    Key idea from the paper (§III, local variation-selection):
    The Modeller only updates when it encounters something genuinely novel.
    Once a pattern has been seen many times and is fully explained, no update
    is needed — information gain approaches zero.

    Score formula:  I = 1 / (1 + n)
      n=0  → I=1.0  (first time, fully novel  → always update)
      n=1  → I=0.5
      n=4  → I=0.2
      n≥9  → I≤0.1 (well-known pattern       → skip update)

    Threshold: update only when I > UPDATE_THRESHOLD.
    """

    UPDATE_THRESHOLD = 0.15   # skip after ~6 identical observations

    def __init__(self):
        # (frozenset of active BSV/DSV names, frozenset of firing DSV names) → count
        self._counts: dict[tuple, int] = {}
        self.last_score: float = 1.0

    def _key(self, active_sources: list, firing_dsvs: list) -> tuple:
        return (
            frozenset(s.name for s in active_sources),
            frozenset(d.name for d in firing_dsvs),
        )

    def score(self, active_sources: list, firing_dsvs: list) -> float:
        """Return information gain for this observation WITHOUT incrementing count."""
        k = self._key(active_sources, firing_dsvs)
        n = self._counts.get(k, 0)
        return 1.0 / (1.0 + n)

    def observe(self, active_sources: list, firing_dsvs: list) -> float:
        """Record observation and return information gain score."""
        k = self._key(active_sources, firing_dsvs)
        n = self._counts.get(k, 0)
        self._counts[k] = n + 1
        self.last_score = 1.0 / (1.0 + n)
        if firing_dsvs:
            print(
                f"[info] pattern=({', '.join(d.name for d in firing_dsvs)}) "
                f"seen {n+1}x → gain={self.last_score:.2f} "
                f"{'→ LEARNING' if self.last_score > self.UPDATE_THRESHOLD else '→ skip'}"
            )
        return self.last_score

    def is_novel(self, active_sources: list, firing_dsvs: list) -> bool:
        return self.score(active_sources, firing_dsvs) > self.UPDATE_THRESHOLD


# ---------------------------------------------------------------------------
# The Modeller  (paper §IV, Algorithm 1)
# ---------------------------------------------------------------------------

class Modeller:
    def __init__(self, bsvs: dict[str, BSV], use_info_gate: bool = False):
        self.bsvs          = bsvs
        self.csvs          = []
        self._counter      = 0
        self.info          = InformationTracker()
        self.graph         = SPNGraph()
        self.use_info_gate = use_info_gate

    def reset_episode(self):
        """Reset BSV/DSV states each episode; CSVs (learned patterns) persist."""
        for b in self.bsvs.values():
            b.state = StateVariable.UNOBSERVED
            if isinstance(b, BSV):
                b._prev                  = StateVariable.UNOBSERVED
                b.activation_dsv.state   = StateVariable.UNOBSERVED
                b.deactivation_dsv.state = StateVariable.UNOBSERVED
        for csv in self.csvs:
            csv.state = StateVariable.UNOBSERVED

    def _all_svs(self) -> list[StateVariable]:
        svs: list[StateVariable] = list(self.bsvs.values())
        for b in self.bsvs.values():
            svs += list(b.dsvs)
        svs += self.csvs
        return svs

    def _active_sources(self) -> list[StateVariable]:
        """All BSVs, DSVs, and CSVs currently ACTIVE — used for initial formation."""
        result = []
        for b in self.bsvs.values():
            if b.state == StateVariable.ACTIVE:
                result.append(b)
            for d in b.dsvs:
                if d.state == StateVariable.ACTIVE:
                    result.append(d)
        for c in self.csvs:
            if c.state == StateVariable.ACTIVE:
                result.append(c)
        return result

    def _new_name(self) -> str:
        self._counter += 1
        return f"C{self._counter}"

    def step(self):
        """Run one Modeller learning step over the current SV states."""

        # 1 — always evaluate existing CSVs (no gate — prediction is free)
        for csv in self.csvs:
            csv.evaluate()

        active_sources = self._active_sources()
        firing_dsvs    = [s for s in active_sources
                          if isinstance(s, DSV) and s.state == StateVariable.ACTIVE]

        # Compute information gain for this observation (tracked but gate is optional)
        info_gain = self.info.observe(active_sources, firing_dsvs)
        if self.use_info_gate:
            novel = info_gain > InformationTracker.UPDATE_THRESHOLD
        else:
            novel = len(firing_dsvs) > 0

        if novel:
            # 2 — initial formation: create CSV for every unexplained active DSV
            explained_targets: set[int] = set()
            for csv in self.csvs:
                if csv.state == StateVariable.ACTIVE:
                    explained_targets.update(id(t) for t in csv.targets)

            # candidates: only DSV firings — active CSVs are already explanations,
            # not events that need explaining. Including them creates an unbounded
            # chain of wrapper CSVs on every repeat visit.
            candidates: list[StateVariable] = list(firing_dsvs)

            new_csvs = []
            for sv in candidates:
                if id(sv) not in explained_targets:
                    new_csv = CSV(self._new_name())
                    new_csv.positive_sources = list(active_sources)
                    new_csv.targets          = [sv]
                    new_csvs.append(new_csv)

            for c in new_csvs:
                self.csvs.append(c)
                self.graph.add_csv(c)

            # 3 — negative connections formation: sources fired but target did not
            for csv in self.csvs:
                if csv.sources_satisfied() and csv.state == StateVariable.INACTIVE:
                    existing_neg = set(id(s) for s in csv.negative_sources)
                    for src in active_sources:
                        if id(src) not in existing_neg:
                            csv.negative_sources.append(src)
                            self.graph.add_edge(src.name, csv.name, sign="negative")

            # 4 — refinement
            active_ids = set(id(s) for s in active_sources)
            for csv in self.csvs:
                if csv.state == StateVariable.ACTIVE:
                    csv.positive_sources = [s for s in csv.positive_sources if id(s) in active_ids]
                    csv.negative_sources = [s for s in csv.negative_sources if id(s) not in active_ids]
                    self.graph.rebuild_csv_edges(csv)

                elif csv.state == StateVariable.UNOBSERVED:
                    has_active_pos = any(id(s) in active_ids for s in csv.positive_sources)
                    if has_active_pos:
                        csv.negative_sources = [s for s in csv.negative_sources if id(s) in active_ids]
                        self.graph.rebuild_csv_edges(csv)

        self.graph.refresh(self.bsvs, self.csvs)


# ---------------------------------------------------------------------------
# SPN graph visualizer
# ---------------------------------------------------------------------------

_COLORS = {"bsv": "#4a90d9", "dsv": "#27ae60", "csv": "#e74c3c", "off": "#d0d0d0"}

class SPNGraph:
    def __init__(self):
        self.visible = True
        self.G = nx.DiGraph()
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(14, 9))
        self.fig.canvas.manager.set_window_title("SPN — The Modeller")

    def _kind(self, name: str) -> str:
        if name.startswith("C") and name[1:].isdigit():
            return "csv"
        if name.endswith("_A") or name.endswith("_D"):
            return "dsv"
        return "bsv"

    def add_csv(self, csv: CSV):
        self.G.add_node(csv.name, kind="csv")
        for s in csv.positive_sources:
            self.G.add_node(s.name, kind=self._kind(s.name))
            self.G.add_edge(s.name, csv.name, sign="positive")
        for t in csv.targets:
            self.G.add_node(t.name, kind=self._kind(t.name))
            self.G.add_edge(csv.name, t.name, sign="positive")

    def add_edge(self, src: str, dst: str, sign: str):
        self.G.add_node(src, kind=self._kind(src))
        if not self.G.has_edge(src, dst):
            self.G.add_edge(src, dst, sign=sign)

    def rebuild_csv_edges(self, csv: CSV):
        # Remove all incoming edges to this csv node, then re-add
        for pred in list(self.G.predecessors(csv.name)):
            self.G.remove_edge(pred, csv.name)
        for s in csv.positive_sources:
            self.G.add_node(s.name, kind=self._kind(s.name))
            self.G.add_edge(s.name, csv.name, sign="positive")
        for s in csv.negative_sources:
            self.G.add_node(s.name, kind=self._kind(s.name))
            self.G.add_edge(s.name, csv.name, sign="negative")

    def _hierarchical_layout(self):
        G = self.G
        if not G.nodes:
            return {}

        try:
            depth = {}
            for node in nx.topological_sort(G):
                preds = list(G.predecessors(node))
                depth[node] = 0 if not preds else max(depth[p] for p in preds) + 1
        except nx.NetworkXUnfeasible:
            # Graph has cycles (feedback CSVs) — fall back to spring layout
            return nx.spring_layout(G, seed=42)

        layers = {}
        for node, d in depth.items():
            layers.setdefault(d, []).append(node)

        kind_order = {"bsv": 0, "dsv": 1, "csv": 2}
        for d in layers:
            layers[d].sort(key=lambda n: (kind_order.get(G.nodes[n].get("kind", "bsv"), 9), n))

        max_depth = max(layers.keys())
        pos = {}
        for d, nodes in layers.items():
            y = 1.0 - d / max(max_depth, 1)
            for i, node in enumerate(nodes):
                x = (i + 1) / (len(nodes) + 1)
                pos[node] = (x, y)
        return pos

    def refresh(self, bsvs: dict, csvs: list):
        if not self.visible:
            return
        self.ax.clear()

        if not self.G.nodes:
            self.ax.set_title("SPN — no events yet")
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            return

        pos = self._hierarchical_layout()

        # Determine active nodes
        active: set[str] = set()
        for b in bsvs.values():
            if b.state == StateVariable.ACTIVE:
                active.add(b.name)
            for d in b.dsvs:
                if d.state == StateVariable.ACTIVE:
                    active.add(d.name)
        for c in csvs:
            if c.state == StateVariable.ACTIVE:
                active.add(c.name)

        node_colors, node_sizes = [], []
        for n in self.G.nodes:
            kind = self.G.nodes[n].get("kind", "bsv")
            node_colors.append(_COLORS[kind] if n in active else _COLORS["off"])
            node_sizes.append(2200 if n in active else 1400)

        pos_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d["sign"] == "positive"]
        neg_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d["sign"] == "negative"]

        nx.draw_networkx_nodes(self.G, pos, ax=self.ax, node_color=node_colors,
                               node_size=node_sizes, alpha=0.92)

        # Shorten labels so they fit inside the node:
        # in_s3_A  →  s3_A
        # in_s3    →  s3
        # C5       →  C5  (unchanged)
        short = {}
        for n in self.G.nodes:
            if n.startswith("in_"):
                short[n] = n[3:]          # strip "in_"
            else:
                short[n] = n
        nx.draw_networkx_labels(self.G, pos, labels=short, ax=self.ax,
                                font_size=8, font_weight="bold", font_color="white")

        if pos_edges:
            nx.draw_networkx_edges(self.G, pos, edgelist=pos_edges, ax=self.ax,
                                   edge_color="#2c3e50", arrows=True,
                                   arrowstyle="-|>", arrowsize=16, width=1.8,
                                   connectionstyle="arc3,rad=0.08")
        if neg_edges:
            nx.draw_networkx_edges(self.G, pos, edgelist=neg_edges, ax=self.ax,
                                   edge_color="#e67e22", arrows=True,
                                   arrowstyle="-|>", arrowsize=16, width=1.8,
                                   connectionstyle="arc3,rad=0.12", style="dashed")

        legend = [
            mpatches.Patch(color=_COLORS["bsv"], label="BSV  (in_sX — state observed)"),
            mpatches.Patch(color=_COLORS["dsv"], label="DSV  (sX_A/_D — enter/leave)"),
            mpatches.Patch(color=_COLORS["csv"], label="CSV  (C# — learned pattern)"),
            mpatches.Patch(color=_COLORS["off"], label="inactive"),
            mlines.Line2D([], [], color="#2c3e50", lw=2,               label="positive link"),
            mlines.Line2D([], [], color="#e67e22", lw=2, linestyle="--", label="negative link"),
        ]
        self.ax.legend(handles=legend, loc="upper left", fontsize=8,
                       framealpha=0.9, edgecolor="#cccccc")
        self.ax.set_title(
            f"SPN  |  nodes: {self.G.number_of_nodes()}  "
            f"edges: {self.G.number_of_edges()}  "
            f"CSVs: {len(csvs)}",
            fontsize=11, fontweight="bold"
        )
        self.ax.axis("off")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


# ---------------------------------------------------------------------------
# Helper: build BSV dict and extract observations from the env each step
# ---------------------------------------------------------------------------

def make_bsvs() -> dict[str, BSV]:
    return {
        "has_red_key":  BSV("has_red_key"),
        "has_blue_key": BSV("has_blue_key"),
        "door_open":    BSV("door_open"),
        "door_unlocked":BSV("door_unlocked"),
        "past_wall":    BSV("past_wall"),
        "at_goal":      BSV("at_goal"),
    }


def update_bsvs(bsvs: dict[str, BSV], env) -> None:
    """Read environment state and push into BSVs."""
    inventory = getattr(env, "inventory", [])
    wall_col  = getattr(env, "wall_col", 5)

    has_red  = any(isinstance(i, Key)  and i.color == "red"  for i in inventory)
    has_blue = any(isinstance(i, Key)  and i.color == "blue" for i in inventory)

    door_open = door_unlocked = False
    for x in range(env.width):
        for y in range(env.height):
            obj = env.grid.get(x, y)
            if isinstance(obj, Door):
                door_open     = obj.is_open
                door_unlocked = not obj.is_locked

    ax, ay = env.agent_pos
    at_goal = False
    for x in range(env.width):
        for y in range(env.height):
            if isinstance(env.grid.get(x, y), Goal) and (x, y) == (ax, ay):
                at_goal = True

    S = StateVariable
    bsvs["has_red_key"].update(S.ACTIVE   if has_red        else S.INACTIVE)
    bsvs["has_blue_key"].update(S.ACTIVE  if has_blue       else S.INACTIVE)
    bsvs["door_open"].update(S.ACTIVE     if door_open      else S.INACTIVE)
    bsvs["door_unlocked"].update(S.ACTIVE if door_unlocked  else S.INACTIVE)
    bsvs["past_wall"].update(S.ACTIVE     if ax > wall_col  else S.INACTIVE)
    bsvs["at_goal"].update(S.ACTIVE       if at_goal        else S.INACTIVE)
