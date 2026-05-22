from environment_reset import AdaptiveEnv as SimpleEnv
from environment_States import make_bsvs, update_bsvs, Modeller
from environment_Planner import CuriousAgent
from minigrid.core.actions import Actions
from minigrid.manual_control import ManualControl


class WASDControl(ManualControl):
    def __init__(self, env, modeller, bsvs):
        super().__init__(env)
        self.modeller = modeller
        self.bsvs     = bsvs

    def step(self, action):
        super().step(action)
        update_bsvs(self.bsvs, self.env.unwrapped)
        self.modeller.step()

    def key_handler(self, event):
        key = event.key

        if key == "escape":
            self.env.close()
            return
        if key == "backspace":
            self.reset()
            self.modeller.reset_episode()
            return

        key_to_action = {
            "w": Actions.forward,
            "a": Actions.left,
            "d": Actions.right,
            "e": Actions.pickup,
            "q": Actions.toggle,
        }

        if key in key_to_action:
            self.step(key_to_action[key])


def main():
    print("=== MiniGrid ===")
    print("1 - Play manually (WASD to move, E to grab, Q to open doors)")
    print("2 - Watch agent play randomly")
    choice = input("Choose [1/2]: ").strip()

    env      = SimpleEnv(render_mode="human")
    bsvs     = make_bsvs()
    modeller = Modeller(bsvs)

    if choice == "1":
        control = WASDControl(env, modeller, bsvs)
        control.start()
    else:
        agent = CuriousAgent()
        obs, info = env.reset()
        modeller.reset_episode()
        for _ in range(2000):
            action = agent.decide(env.unwrapped)
            obs, reward, terminated, truncated, info = env.step(action)
            update_bsvs(bsvs, env.unwrapped)
            agent.update_valences(bsvs)
            modeller.step()
            if terminated or truncated:
                print(f"\n[episode done] memory: {agent.memory.all()}\n")
                obs, info = env.reset()
                modeller.reset_episode()
        env.close()


main()
