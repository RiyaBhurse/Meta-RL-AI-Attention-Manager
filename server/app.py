"""
OpenEnv server for AI Attention Manager.

Exposes the environment via FastAPI endpoints:
  POST /reset   -> Reset environment, return initial observation
  POST /step    -> Take action, return (observation, reward, done, info)
  POST /state   -> Return current state
  GET  /health  -> Health check

Gradio demo mounted at /
"""

import gradio as gr
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from environment.attention_env import AttentionEnv
from environment.dynamics import SHOW_NOW, DELAY, BATCH, IGNORE
from baseline.agent import baseline_agent, random_agent
from grader.grader import grade_episode
from tasks import EasyTask, MediumTask, HardTask


# ─── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI(title="AI Attention Manager - OpenEnv Environment")

# Global environment instance
_env = AttentionEnv(num_notifications=35, difficulty="easy", seed=42)
_episode_log = []


# ─── OpenEnv API Endpoints ────────────────────────────────────────────────────

@app.post("/reset")
async def api_reset(request: Request):
    global _env, _episode_log
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass

    difficulty = body.get("difficulty", "easy")
    seed = body.get("seed", 42)
    num_map = {"easy": 35, "medium": 40, "hard": 50}
    num_notifications = body.get("num_notifications", num_map.get(difficulty, 35))

    _env = AttentionEnv(num_notifications=num_notifications, difficulty=difficulty, seed=seed)
    _episode_log = []
    obs = _env.reset()
    return JSONResponse(content=obs)


@app.post("/step")
async def api_step(request: Request):
    global _episode_log
    body = await request.json()
    action = body.get("action", 0)

    if _env.done:
        return JSONResponse(content={"error": "Episode is done. Call /reset first."}, status_code=400)

    obs, reward, done, info = _env.step(action)
    _episode_log.append(info)

    score = None
    if done:
        score = grade_episode(_env, _episode_log, difficulty=_env.difficulty)

    return JSONResponse(content={
        "observation": obs,
        "reward": round(reward, 4),
        "done": done,
        "info": info,
        "score": round(score, 4) if score is not None else None,
    })


@app.post("/state")
async def api_state_post():
    return JSONResponse(content=_env.state())


@app.get("/reset")
async def api_reset_get():
    global _env, _episode_log
    _env = AttentionEnv(num_notifications=35, difficulty="easy", seed=42)
    _episode_log = []
    obs = _env.reset()
    return JSONResponse(content=obs)


@app.get("/state")
async def api_state_get():
    return JSONResponse(content=_env.state())


@app.get("/health")
async def health():
    return {"status": "ok", "environment": "ai-attention-manager", "version": "1.0.0"}


# ─── Gradio Demo ─────────────────────────────────────────────────────────────

def run_simulation(difficulty, agent_type, seed):
    seed = int(seed)
    agent_map = {
        "Baseline (Rule-Based)": baseline_agent, "Random": random_agent,
        "Always Show": lambda obs: SHOW_NOW, "Always Ignore": lambda obs: IGNORE,
        "Always Batch": lambda obs: BATCH,
    }
    agent_fn = agent_map.get(agent_type, baseline_agent)
    task_map = {"Easy": EasyTask, "Medium": MediumTask, "Hard": HardTask}
    task = task_map[difficulty](seed=seed)
    env = task.env
    obs = env.reset()
    episode_log, steps, step_num = [], [], 0

    while not obs["done"]:
        notif = obs["notification"]
        action = agent_fn(obs)
        pf, ps = obs["focus_level"], obs["stress_level"]
        obs, reward, done, info = env.step(action)
        episode_log.append(info)
        step_num += 1
        steps.append(f"| {step_num} | {notif['app']} | {notif['type']} | {notif['priority']:.2f} | {info['action_name']} | {reward:+.3f} | {pf:.1f}->{obs['focus_level']:.1f} | {ps:.1f}->{obs['stress_level']:.1f} |")

    score = grade_episode(env, episode_log, difficulty=difficulty.lower())
    summary = f"## Results\n| Metric | Value |\n|--------|-------|\n| **Score** | **{score:.4f}** |\n| Reward | {env.total_reward:.4f} |\n| Focus | {env.focus:.1f} |\n| Stress | {env.stress:.1f} |\n| Steps | {len(episode_log)} |"
    log = "## Step Log\n| # | App | Type | Pri | Action | Reward | Focus | Stress |\n|---|-----|------|-----|--------|--------|-------|--------|\n" + "\n".join(steps)
    return summary, log


def compare_agents(difficulty, seed):
    seed = int(seed)
    agents = {"Baseline": baseline_agent, "Random": random_agent,
              "Always Show": lambda obs: SHOW_NOW, "Always Ignore": lambda obs: IGNORE, "Always Batch": lambda obs: BATCH}
    task_map = {"Easy": EasyTask, "Medium": MediumTask, "Hard": HardTask}
    rows = []
    for name, fn in agents.items():
        r = task_map[difficulty](seed=seed).run(fn)
        rows.append(f"| {name} | {r['score']:.4f} | {r['total_reward']:.4f} | {r['final_focus']:.1f} | {r['final_stress']:.1f} |")
    return f"## Comparison ({difficulty}, seed={seed})\n| Agent | Score | Reward | Focus | Stress |\n|-------|-------|--------|-------|--------|\n" + "\n".join(rows)


with gr.Blocks(title="AI Attention Manager", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# AI Attention Manager\n### RL Environment for Smart Notification Control")
    with gr.Tab("Run Episode"):
        with gr.Row():
            d = gr.Dropdown(["Easy", "Medium", "Hard"], value="Easy", label="Difficulty")
            a = gr.Dropdown(["Baseline (Rule-Based)", "Random", "Always Show", "Always Ignore", "Always Batch"], value="Baseline (Rule-Based)", label="Agent")
            s = gr.Number(value=42, label="Seed", precision=0)
        btn = gr.Button("Run Episode", variant="primary")
        o1, o2 = gr.Markdown(), gr.Markdown()
        btn.click(run_simulation, [d, a, s], [o1, o2])
    with gr.Tab("Compare Agents"):
        with gr.Row():
            cd = gr.Dropdown(["Easy", "Medium", "Hard"], value="Easy", label="Difficulty")
            cs = gr.Number(value=42, label="Seed", precision=0)
        cb = gr.Button("Compare All Agents", variant="primary")
        co = gr.Markdown()
        cb.click(compare_agents, [cd, cs], [co])

app = gr.mount_gradio_app(app, demo, path="/")


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
