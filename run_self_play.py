import time

from skyjo_analysis import save_model
from skyjo_policy import head_to_head, run_self_play

t0 = time.time()
models = run_self_play(n_generations=4, n_states=40, n_value_samples=25, seed=42)
print(f"self-play training done in {time.time()-t0:.1f}s", flush=True)

for i, m in enumerate(models):
    save_model(m, f"models/gen{i}.json")

for i in range(1, len(models)):
    h2h = head_to_head(models[i], models[i - 1], n_games=40)
    print(f"gen{i} vs gen{i-1}: {h2h}", flush=True)

print("done", flush=True)
