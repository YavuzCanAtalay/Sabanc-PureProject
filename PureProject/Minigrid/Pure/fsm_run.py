import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from fsm_env import FSMEnv, render_fsm
from environment_States import BSV, ActionBSV, StateVariable, Modeller
from fsm_planner import FSMPlanner

STEP_DELAY = 0.5  # seconds between steps in auto mode — change this


# ── BSV wiring ────────────────────────────────────────────────────────────────

def make_bsvs(size):
    bsvs = {f"in_s{i}": BSV(f"in_s{i}") for i in range(size)}
    bsvs["did_a"] = ActionBSV("did_a")
    bsvs["did_b"] = ActionBSV("did_b")
    return bsvs


def update_bsvs(bsvs, env):
    S = StateVariable
    for i in range(env.size):
        bsvs[f"in_s{i}"].update(
            S.ACTIVE if env.state == f"s{i}" else S.INACTIVE
        )
    bsvs["did_a"].update(S.ACTIVE if env.prev_action == "a" else S.INACTIVE)
    bsvs["did_b"].update(S.ACTIVE if env.prev_action == "b" else S.INACTIVE)


# ── human-readable learning display ──────────────────────────────────────────

class LearningDisplay:
    """
    Replaces the cryptic SPN graph with a plain-English panel showing:
    - every possible FSM transition
    - how many times the agent has traversed each one
    - whether the Modeller saved a novel pattern on that transition
    """

    def __init__(self, env):
        self.env      = env
        self.counts   = {}   # (src, action, dst) -> times traversed
        self.novel    = set()  # (src, action, dst) that triggered CSV creation

        self.fig, self.ax = plt.subplots(figsize=(7, 8))
        self.fig.canvas.manager.set_window_title("Modeller — What I've Learned")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def record(self, src, action, dst, is_novel):
        key = (src, action, dst)
        self.counts[key] = self.counts.get(key, 0) + 1
        if is_novel:
            self.novel.add(key)

    def save_results(self, filename, modeller, n_episodes, total_steps, size):
        all_trans = sorted(
            {(s, a, t) for (s, a), t in self.env._transitions.items() if s != t},
            key=lambda x: (int(x[0][1:]), x[1])
        )
        lines = []
        lines.append("=" * 60)
        lines.append(f" Results — {filename}")
        lines.append(f" FSM size: {size} states   |   Episodes: {n_episodes}")
        lines.append(f" Avg steps to goal: {total_steps / n_episodes:.1f}"
                     f"   |   Total CSVs learned: {len(modeller.csvs)}")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"{'Transition':<30} {'Times seen':>12} {'Novel save':>12}")
        lines.append("-" * 56)
        for src, act, dst in all_trans:
            key   = (src, act, dst)
            count = self.counts.get(key, 0)
            novel = "YES" if key in self.novel else ("" if count == 0 else "no")
            cnt_str = str(count) if count > 0 else "not visited"
            lines.append(f"  {src} --[{act}]--> {dst:<20} {cnt_str:>12} {novel:>12}")
        seen  = len(self.counts)
        total = len(all_trans)
        lines.append("-" * 56)
        lines.append(f"  Coverage: {seen}/{total} transitions visited"
                     f" ({seen/total*100:.0f}%)" if total else "  Coverage: 0/0")
        lines.append("")
        lines.append("Learned CSV patterns:")
        lines.append("-" * 56)
        for csv in modeller.csvs:
            pos = [s.name for s in csv.positive_sources]
            neg = [s.name for s in csv.negative_sources]
            tgt = [t.name for t in csv.targets]
            lines.append(f"  {csv.name}:")
            lines.append(f"    target  : {tgt}")
            lines.append(f"    pos src : {pos}")
            if neg:
                lines.append(f"    neg src : {neg}")
        lines.append("")
        lines.append("=" * 60)

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename + ".txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\n  Results saved → {path}")

    def refresh(self, n_csvs, episode, step):
        ax = self.ax
        ax.clear()
        ax.axis("off")
        ax.set_facecolor("#f8f9fa")
        self.fig.patch.set_facecolor("#f8f9fa")

        # ── title ────────────────────────────────────────────────────────────
        ax.text(0.5, 0.97, "What the Modeller Has Learned",
                transform=ax.transAxes, fontsize=13, fontweight="bold",
                ha="center", va="top", color="#2c3e50")
        ax.text(0.5, 0.93, f"Episode {episode}  |  Step {step}  |  Patterns saved: {n_csvs}",
                transform=ax.transAxes, fontsize=9,
                ha="center", va="top", color="#7f8c8d")

        # ── column headers ────────────────────────────────────────────────────
        y = 0.88
        ax.text(0.04, y, "Transition",   transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top", color="#34495e")
        ax.text(0.62, y, "Times seen",   transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top", color="#34495e")
        ax.text(0.82, y, "Novel save",   transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top", color="#34495e")

        y -= 0.03
        ax.plot([0.02, 0.98], [y, y], color="#bdc3c7",
                linewidth=1, transform=ax.transAxes)

        # ── one row per transition ────────────────────────────────────────────
        all_trans = sorted(
            {(s, a, t) for (s, a), t in self.env._transitions.items() if s != t},
            key=lambda x: (int(x[0][1:]), x[1])
        )

        row_h = min(0.055, 0.82 / max(len(all_trans), 1))
        y -= row_h * 0.3

        for src, act, dst in all_trans:
            key   = (src, act, dst)
            count = self.counts.get(key, 0)
            novel = key in self.novel

            if count == 0:
                bg      = "#ecf0f1"
                fg      = "#95a5a6"
                cnt_str = "not yet visited"
            else:
                bg  = "#eafaf1" if novel else "#eaf4fb"
                fg  = "#1e8449" if novel else "#1a5276"
                cnt_str = f"{count}×"

            # row background
            ax.add_patch(mpatches.FancyBboxPatch(
                (0.02, y - row_h * 0.85), 0.96, row_h * 0.9,
                boxstyle="round,pad=0.01", linewidth=0,
                facecolor=bg, transform=ax.transAxes, zorder=0
            ))

            label = f"  {src}  ──[{act}]──▶  {dst}"
            ax.text(0.04, y - row_h * 0.35, label,
                    transform=ax.transAxes, fontsize=10,
                    family="monospace", va="center", color=fg)
            ax.text(0.63, y - row_h * 0.35, cnt_str,
                    transform=ax.transAxes, fontsize=10,
                    va="center", color=fg)
            ax.text(0.85, y - row_h * 0.35,
                    "★ NEW" if novel else ("✓" if count > 0 else ""),
                    transform=ax.transAxes, fontsize=10,
                    va="center", color="#e67e22" if novel else fg,
                    fontweight="bold" if novel else "normal")

            y -= row_h

        # ── progress bar ──────────────────────────────────────────────────────
        y -= row_h * 0.3
        ax.plot([0.02, 0.98], [y, y], color="#bdc3c7",
                linewidth=1, transform=ax.transAxes)
        y -= row_h * 0.6

        seen  = len(self.counts)
        total = len(all_trans)
        pct   = seen / total if total else 0

        ax.text(0.04, y, f"Coverage: {seen}/{total} transitions visited ({pct*100:.0f}%)",
                transform=ax.transAxes, fontsize=9, va="center", color="#2c3e50")

        # progress bar
        bar_y = y - row_h * 0.8
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, bar_y), 0.92, row_h * 0.55,
            boxstyle="round,pad=0.005", linewidth=0,
            facecolor="#dfe6e9", transform=ax.transAxes
        ))
        if pct > 0:
            ax.add_patch(mpatches.FancyBboxPatch(
                (0.04, bar_y), 0.92 * pct, row_h * 0.55,
                boxstyle="round,pad=0.005", linewidth=0,
                facecolor="#27ae60", transform=ax.transAxes
            ))

        # ── legend ────────────────────────────────────────────────────────────
        legend = [
            mpatches.Patch(color="#eafaf1", label="visited + novel pattern saved"),
            mpatches.Patch(color="#eaf4fb", label="visited (already known)"),
            mpatches.Patch(color="#ecf0f1", label="not yet visited"),
        ]
        ax.legend(handles=legend, loc="lower center", fontsize=8,
                  framealpha=0.9, ncol=1, bbox_to_anchor=(0.5, 0.0))

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)


# ── helpers ───────────────────────────────────────────────────────────────────

def get_action(manual, planner=None, current_state=None):
    if manual:
        while True:
            raw = input("  Action [a/b]: ").strip().lower()
            if raw in FSMEnv.ACTIONS:
                return raw, "manual"
            print("  Invalid — enter 'a' or 'b'.")
    planned = None
    if planner and current_state:
        planned = planner.select_action(current_state)
    if planned:
        return planned, "planned"
    return FSMEnv.ACTIONS[__import__("random").randint(0, 1)], "random"


# ── runner ────────────────────────────────────────────────────────────────────

def run(n_episodes=20):
    print("\n" + "="*54)
    print(" FSM Learning Environment")
    print("="*54)
    print(" FSM size:")
    print("   1 —  5 states  (simple:  s0 → s1..s3 → s4)")
    print("   2 — 10 states  (complex: s0 → s1..s8 → s9)")
    print("="*54)
    size_choice = input(" Choose [1/2]: ").strip()
    size = 5 if size_choice == "1" else 10

    print("="*54)
    print(" Agent mode:")
    print("   1 — Agent acts randomly (automatic)")
    print("   2 — You control each action  (manual)")
    print("="*54)
    mode_choice = input(" Choose [1/2]: ").strip()
    manual     = (mode_choice == "2")
    mode_label = "MANUAL" if manual else "AUTO"

    env      = FSMEnv(size=size)
    bsvs     = make_bsvs(size)
    modeller = Modeller(bsvs)
    modeller.graph.visible = False   # hide cryptic SPN; we use LearningDisplay
    planner  = FSMPlanner(env.FINAL)

    plt.ion()

    fig_fsm, ax_fsm = plt.subplots(figsize=(6, 8))
    fig_fsm.canvas.manager.set_window_title(f"FSM ({size} states) — current state")

    display  = LearningDisplay(env)

    total_steps = 0

    for ep in range(1, n_episodes + 1):
        env.reset()
        modeller.reset_episode()

        update_bsvs(bsvs, env)
        render_fsm(env, ax=ax_fsm,
                   title=f"[{mode_label}] Episode {ep}  |  step 0  |  state: {env.state}")
        fig_fsm.canvas.draw()
        fig_fsm.canvas.flush_events()
        display.refresh(len(modeller.csvs), ep, 0)
        modeller.step()

        print(f"\n{'='*54}")
        print(f" [{mode_label}] Episode {ep:2d}  |  start: {env.state}")
        print(f"{'='*54}")
        if manual:
            print("  (enter 'a' or 'b' at each step)")

        while True:
            prev_state        = env.state
            action, act_mode  = get_action(manual, planner, prev_state)
            new_state, done   = env.step(action)

            csvs_before = len(modeller.csvs)
            update_bsvs(bsvs, env)
            render_fsm(env, ax=ax_fsm,
                       title=f"[{mode_label}|{act_mode}] Episode {ep}  |  step {env.steps}"
                             f"  |  {prev_state} →[{action}]→ {new_state}")
            fig_fsm.canvas.draw_idle()
            fig_fsm.canvas.flush_events()
            if not manual:
                time.sleep(STEP_DELAY)
            modeller.step()
            planner.update(modeller.csvs)
            new_csvs = len(modeller.csvs) - csvs_before

            is_novel = new_csvs > 0
            display.record(prev_state, action, new_state, is_novel)
            display.refresh(len(modeller.csvs), ep, env.steps)

            marker = ""
            if done:
                marker = "  *** GOAL ***"
            elif is_novel:
                marker = f"  [+{new_csvs} pattern(s) saved — total: {len(modeller.csvs)}]"

            mode_tag = f"[{act_mode}]" if not manual else ""
            print(f"  {prev_state} --[{action}]--> {new_state}  {mode_tag}{marker}")

            if done:
                total_steps += env.steps
                print(f"  steps: {env.steps}  |  CSVs: {len(modeller.csvs)}")
                break

    print(f"\n{'='*54}")
    print(f" Done.  Episodes: {n_episodes}"
          f"  |  Avg steps to goal: {total_steps / n_episodes:.1f}"
          f"  |  Final CSV count: {len(modeller.csvs)}")
    print(f"{'='*54}")
    display.save_results("Ep20", modeller, n_episodes, total_steps, size)
    input("\nPress Enter to close...")


if __name__ == "__main__":
    run()
