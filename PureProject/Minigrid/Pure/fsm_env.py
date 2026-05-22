import random
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import networkx as nx

# ── 5-state FSM: s0 (initial) → s1..s3 (intermediate) → s4 (final) ──────────
_TRANSITIONS_5 = {
    ("s0", "a"): "s1", ("s0", "b"): "s2",
    ("s1", "a"): "s3", ("s1", "b"): "s0",   # b loops back
    ("s2", "a"): "s3", ("s2", "b"): "s0",   # b loops back
    ("s3", "a"): "s4", ("s3", "b"): "s1",   # b loops back
    ("s4", "a"): "s4", ("s4", "b"): "s4",   # absorbing final state
}

# ── 10-state FSM: s0 (initial) → s1..s8 (intermediate) → s9 (final) ─────────
_TRANSITIONS_10 = {
    ("s0", "a"): "s1", ("s0", "b"): "s2",
    ("s1", "a"): "s3", ("s1", "b"): "s4",
    ("s2", "a"): "s3", ("s2", "b"): "s5",
    ("s3", "a"): "s6", ("s3", "b"): "s1",   # b loops back
    ("s4", "a"): "s6", ("s4", "b"): "s7",
    ("s5", "a"): "s7", ("s5", "b"): "s2",   # b loops back
    ("s6", "a"): "s8", ("s6", "b"): "s4",   # b loops back
    ("s7", "a"): "s8", ("s7", "b"): "s5",   # b loops back
    ("s8", "a"): "s9", ("s8", "b"): "s6",   # b loops back
    ("s9", "a"): "s9", ("s9", "b"): "s9",   # absorbing final state
}

# ── layouts ───────────────────────────────────────────────────────────────────
_POS_5 = {
    "s0": (2.0,  3.0),
    "s1": (1.0,  2.0), "s2": (3.0,  2.0),
    "s3": (2.0,  1.0),
    "s4": (2.0,  0.0),
}

_POS_10 = {
    "s0": (2.0,  4.0),
    "s1": (1.0,  3.0), "s2": (3.0,  3.0),
    "s3": (1.0,  2.0), "s4": (2.0,  2.0), "s5": (3.0,  2.0),
    "s6": (1.5,  1.0), "s7": (2.5,  1.0),
    "s8": (2.0,  0.0),
    "s9": (2.0, -1.0),
}


class FSMEnv:
    ACTIONS = ["a", "b"]
    INITIAL = "s0"

    def __init__(self, size=10):
        assert size in (5, 10), "size must be 5 or 10"
        self.size        = size
        self.FINAL       = "s4" if size == 5 else "s9"
        self.STATES      = [f"s{i}" for i in range(size)]
        self._transitions = _TRANSITIONS_5 if size == 5 else _TRANSITIONS_10
        self.state       = self.INITIAL
        self.prev_action = None
        self.steps       = 0

    def reset(self):
        self.state       = self.INITIAL
        self.prev_action = None
        self.steps       = 0
        return self.state

    def step(self, action):
        assert action in self.ACTIONS, f"Unknown action '{action}'"
        self.prev_action = action
        self.state       = self._transitions[(self.state, action)]
        self.steps      += 1
        return self.state, self.state == self.FINAL

    def random_action(self):
        return random.choice(self.ACTIONS)

_COLORS = {
    "initial":      "#2ecc71",   # green
    "intermediate": "#3498db",   # blue
    "current":      "#e74c3c",   # red  — highlighted
    "final":        "#f39c12",   # orange
}


def _build_graph(transitions):
    G = nx.DiGraph()
    for (src, act), dst in transitions.items():
        if src != dst:
            G.add_edge(src, dst, action=act)
    return G


def render_fsm(env, ax=None, title=""):
    """Draw the FSM with the current state highlighted in red."""
    transitions = env._transitions
    pos         = _POS_5 if env.size == 5 else _POS_10
    G           = _build_graph(transitions)
    current_state = env.state

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 8))
        plt.ion()

    ax.clear()

    node_colors = []
    for n in G.nodes:
        if n == current_state:
            node_colors.append(_COLORS["current"])
        elif n == env.FINAL:
            node_colors.append(_COLORS["final"])
        elif n == FSMEnv.INITIAL:
            node_colors.append(_COLORS["initial"])
        else:
            node_colors.append(_COLORS["intermediate"])

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=1200, alpha=0.92)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_weight="bold",
                            font_color="white")

    a_edges = [(u, v) for u, v, d in G.edges(data=True) if d["action"] == "a"]
    b_edges = [(u, v) for u, v, d in G.edges(data=True) if d["action"] == "b"]

    nx.draw_networkx_edges(G, pos, edgelist=a_edges, ax=ax,
                           edge_color="#2c3e50", width=2.0, arrows=True,
                           arrowstyle="-|>", arrowsize=18,
                           connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_edges(G, pos, edgelist=b_edges, ax=ax,
                           edge_color="#c0392b", width=1.5, arrows=True,
                           arrowstyle="-|>", arrowsize=18, style="dashed",
                           connectionstyle="arc3,rad=0.15")

    edge_labels_a = {(u, v): "a" for u, v, d in G.edges(data=True) if d["action"] == "a"}
    edge_labels_b = {(u, v): "b" for u, v, d in G.edges(data=True) if d["action"] == "b"}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels_a, ax=ax,
                                 font_size=7, font_color="#2c3e50")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels_b, ax=ax,
                                 font_size=7, font_color="#c0392b")

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend = [
        Patch(color=_COLORS["current"],      label=f"current ({current_state})"),
        Patch(color=_COLORS["initial"],       label="initial (s0)"),
        Patch(color=_COLORS["final"],         label=f"final ({env.FINAL})"),
        Patch(color=_COLORS["intermediate"],  label="intermediate"),
        Line2D([0],[0], color="#2c3e50", lw=2,                label="action a"),
        Line2D([0],[0], color="#c0392b", lw=2, linestyle="--", label="action b"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=7)
    ax.set_title(title or f"FSM  |  current: {current_state}", fontsize=11)
    ax.axis("off")

    if standalone:
        fig.tight_layout()
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        return fig, ax
