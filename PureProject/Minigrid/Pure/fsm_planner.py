from collections import deque


class FSMPlanner:
    """
    Reads learned CSVs from the Modeller and extracts a symbolic transition
    map, then uses BFS to find the shortest known path to the goal.

    Extraction logic
    ----------------
    A CSV whose target is an activation DSV (e.g. in_s1_A) encodes
    "state s1 became active".  Its positive_sources contain:
      - in_sY_D  → the state we came FROM  (sY deactivated)
      - did_a / did_b → the action that caused the transition

    Together these give the learned fact: (sY, action) → s1.
    """

    def __init__(self, goal):
        self.goal     = goal
        self.learned  = {}   # (src_state, action) -> dst_state

    def update(self, csvs):
        """Rebuild transition map from current CSV list."""
        learned = {}
        for csv in csvs:
            if len(csv.targets) != 1:
                continue
            tgt = csv.targets[0]

            # Only care about activation DSVs: name ends with _A and starts with in_s
            if not (tgt.name.endswith("_A") and tgt.name.startswith("in_s")):
                continue
            # in_s1_A  →  s1
            dst_state = tgt.name[len("in_s"):-len("_A")]
            dst_state = "s" + dst_state

            src_state = None
            action    = None
            for s in csv.positive_sources:
                if s.name.endswith("_D") and s.name.startswith("in_s"):
                    # in_s0_D  →  s0
                    src_state = "s" + s.name[len("in_s"):-len("_D")]
                elif s.name == "did_a":
                    action = "a"
                elif s.name == "did_b":
                    action = "b"

            if src_state and action and src_state != dst_state:
                learned[(src_state, action)] = dst_state

        self.learned = learned

    def select_action(self, current_state):
        """
        BFS over learned transitions to find shortest path to goal.
        Returns the first action to take, or None if no path is known.
        """
        if current_state == self.goal:
            return None

        queue   = deque([(current_state, [])])
        visited = {current_state}

        while queue:
            state, path = queue.popleft()
            for action in ("a", "b"):
                next_state = self.learned.get((state, action))
                if next_state is None or next_state in visited:
                    continue
                new_path = path + [action]
                if next_state == self.goal:
                    return new_path[0]
                visited.add(next_state)
                queue.append((next_state, new_path))

        return None  # no known path to goal

    def coverage(self, all_transitions):
        """
        Fraction of ground-truth transitions that appear in learned map.
        all_transitions: iterable of (src, action, dst) triples.
        """
        known = 0
        total = 0
        for src, act, dst in all_transitions:
            total += 1
            if self.learned.get((src, act)) == dst:
                known += 1
        return known, total
