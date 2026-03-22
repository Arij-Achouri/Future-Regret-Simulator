"""
server.py — Future Regret Simulator API
Flask server exposing ML engine + narrative generation
Run: python3 server.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from ml_engine import engine, HABIT_DB, CATEGORIES, FEATURE_NAMES
import json

app = Flask(__name__)
CORS(app)  # Allow requests from index.html opened locally

# ─────────────────────────────────────────────────────────────
#  NARRATIVE BANK
#  Research-grounded outcome descriptions.
#  Keyed by worst/best habit and trajectory direction.
# ─────────────────────────────────────────────────────────────

BAD_NARRATIVES = {
    "doomscrolled": {
        "title": "The Attention Collapse",
        "body": "Your dopamine receptors have been trained to expect constant micro-stimulation. Reading more than 3 paragraphs now feels physically uncomfortable. The things you used to care about building feel distant — not because they changed, but because your brain's reward threshold did.",
        "keep": "In 30 days, your baseline focus capacity will drop 20–30% — the same range researchers found in heavy digital users. Deep work will feel impossible.",
    },
    "binged social media": {
        "title": "The Comparison Spiral",
        "body": "Social comparison is running 24/7 in the background. Your self-efficacy — your belief that you can actually do hard things — is quietly eroding. The scroll doesn't feel harmful. That's the point.",
        "keep": "In 30 days, your cortisol baseline will be measurably elevated, your sleep architecture disrupted, and your ability to sit with boredom — which is where ideas live — nearly gone.",
    },
    "procrastinated": {
        "title": "The Guilt Loop Deepens",
        "body": "Avoidance creates more anxiety than the task ever would have. The backlog isn't just tasks — it's accumulated self-betrayal. Every time you delay, you send your brain a quiet message: 'I can't trust myself.' That message compounds.",
        "keep": "In 30 days, the gap between who you are and who you meant to be will feel like a wall, not a step.",
    },
    "ate junk food": {
        "title": "The Energy Crash Becomes Default",
        "body": "Your gut microbiome is shifting. The bacteria that produce serotonin precursors — roughly 90% of your serotonin is made in your gut — are being outcompeted by inflammation-driving strains. You won't notice it as food. You'll notice it as mood.",
        "keep": "In 30 days, your baseline energy will be 15–20% lower, sleep quality degraded, and the cravings stronger — not weaker.",
    },
    "drank alcohol": {
        "title": "The Tolerance Trap",
        "body": "Alcohol suppresses REM sleep — the phase where emotional processing and memory consolidation happen. You're not relaxing. You're deferring the stress with compound interest. The mornings keep getting harder.",
        "keep": "In 30 days, your anxiety baseline will be higher on non-drinking nights than it was before. That's the trap: the thing relieving the anxiety is causing it.",
    },
    "slept in": {
        "title": "Circadian Drift",
        "body": "Your cortisol peak — the signal your brain uses to prime focus and motivation — is shifting later and later. Delayed sleep phase disorder doesn't look like insomnia. It looks like never feeling ready to start things.",
        "keep": "In 30 days, your natural wake time will be 1–2 hours later, your morning cortisol curve flattened, and your productive hours compressed.",
    },
    "did nothing": {
        "title": "Inertia Compounds Both Ways",
        "body": "Rest is productive. Absence is different. When nothing is chosen, the nervous system interprets the day as neither recovery nor progress — just drift. Drift has a direction. It's usually down.",
        "keep": "In 30 days, initiating anything — workouts, projects, conversations — will require noticeably more willpower than it does today.",
    },
    "smoked": {
        "title": "The Borrowed Calm",
        "body": "Nicotine relieves the withdrawal it created. The calm you feel isn't nicotine working — it's the baseline returning. You're paying a biological tax just to feel neutral.",
        "keep": "In 30 days, your cardiovascular baseline will be measurably affected, your BDNF production suppressed, and neuroplasticity — your ability to build new habits — reduced.",
    },
    "gamed all day": {
        "title": "The Substitution Trap",
        "body": "Games are engineered to give you the feeling of progress without the cost. Your brain's reward circuitry gets the dopamine hit of achievement — without any external result to show for it. The problem isn't the game. It's what you're not building.",
        "keep": "In 30 days, real-world challenges will feel less rewarding by comparison, and the activation energy to start meaningful work will quietly increase.",
    },
    "default": {
        "title": "Slow Drift Toward the Wrong Version",
        "body": "Nothing catastrophic is happening — that's the danger. Negative habits work quietly, compounding in the background until the cost arrives all at once. You won't notice the drift. Your future self will.",
        "keep": "In 30 days, the gap between where you are and where you meant to be will be measurably wider than it is today.",
    }
}

GOOD_NARRATIVES = {
    "hit the gym": {
        "title": "The Body Rewires the Brain",
        "body": "Exercise triggers the largest natural BDNF (brain-derived neurotrophic factor) spike of any behavior. BDNF is what makes new neural pathways form faster — it literally makes learning easier, emotional regulation stronger, and decision-making sharper. You're not just building muscle.",
        "alt": "→ Schedule it like a meeting: same time, same place, non-negotiable. The brain automates what's consistent.",
    },
    "went for a run": {
        "title": "The Runner's Architecture",
        "body": "Sustained cardio at 60–70% max heart rate produces a neurochemical state that antidepressants were designed to replicate. The 'runner's high' isn't folklore — it's endocannabinoid and BDNF release. By day 30, your resting anxiety baseline will be measurably lower.",
        "alt": "→ 20 minutes, 4x per week. Below that threshold, you get some benefit. Above it, the compound curve turns sharply upward.",
    },
    "studied": {
        "title": "The Compounding Mind",
        "body": "Each study session builds on the last through a process called long-term potentiation — the same synaptic mechanism behind all skill acquisition. By day 30, concepts that feel hard today will feel intuitive. You're not just learning content. You're upgrading the hardware.",
        "alt": "→ Block 45–90 minutes in the first half of your day. Cortisol-driven focus is highest in the morning. That's when the learning sticks fastest.",
    },
    "meditated": {
        "title": "The Cortisol Reset",
        "body": "Eight weeks of consistent meditation measurably reduces amygdala grey matter density — shrinking the brain's fear and stress center while thickening the prefrontal cortex. You're not calming down. You're structurally changing how you respond.",
        "alt": "→ 10 minutes immediately after waking. No phone until after the session. That's the rule that changes everything.",
    },
    "slept well": {
        "title": "The Recovery Multiplier",
        "body": "Sleep is when every other good habit pays off. BDNF from exercise gets consolidated. Emotional memories get processed. Cortisol resets. Without sleep, every other positive habit underperforms by 20–40%.",
        "alt": "→ Protect the same sleep and wake time every day, including weekends. Circadian consistency is the single highest-ROI habit intervention in the research.",
    },
    "ate healthy": {
        "title": "The Gut-Brain Dividend",
        "body": "The gut microbiome produces 90% of your body's serotonin. What you eat today is literally shaping your mood chemistry for the next 48–72 hours. By day 30, your baseline emotional state will be measurably higher.",
        "alt": "→ You don't need a perfect diet. You need 3 changes: more fiber, less refined sugar, more fermented foods. That's enough to shift the microbiome meaningfully.",
    },
    "stayed offline / no social media": {
        "title": "Focus Restored",
        "body": "The average digital-heavy user has a dopamine baseline calibrated to constant micro-stimulation. When you go offline, the first few days are genuinely uncomfortable — that's withdrawal. By day 14, your focus capacity will be measurably higher. By day 30, you'll be able to do things you couldn't before.",
        "alt": "→ One phone-free morning per week to start. Expand from there. The goal isn't to quit — it's to recalibrate.",
    },
    "deep work session": {
        "title": "The Rare Skill Compounds",
        "body": "Deep work — distraction-free, cognitively demanding focus — is one of the most economically and personally valuable skills in the modern world, and one of the rarest. Every session builds the neural circuits for sustained concentration. By day 30, you'll be operating at a level most people never reach.",
        "alt": "→ Start with 90 minutes. No notifications. Nothing else. This is the most important hour of your day.",
    },
    "default": {
        "title": "The Better Version Ships",
        "body": "Consistent action in the right direction compounds quietly. By day 30, you won't just feel different — you'll have evidence. Measurable, undeniable, personal evidence that change is real and that you are capable of it.",
        "alt": "→ Pick one habit from today. Do it every single day for 7 days without breaking the chain. That's how the compounding starts.",
    }
}

def pick_narrative(key: str, bank: dict) -> dict:
    key_lower = key.strip().lower()
    if key_lower in bank:
        return bank[key_lower]
    for k in bank:
        if k in key_lower or key_lower in k:
            return bank[k]
    return bank["default"]

def build_verdict(scores: dict, feature_vec: dict, xp_total: int, n_actions: int) -> str:
    regret = scores["regret_risk"]
    traj   = scores["trajectory"]
    disc   = feature_vec["discipline_signal"]
    cort   = feature_vec["cortisol_impact"]
    bdnf   = feature_vec["bdnf_effect"]

    if regret > 70 and traj < 35:
        return (
            f"The model assigns a {regret:.0f}% probability of meaningful regret along this trajectory. "
            f"That's not a judgment — it's pattern recognition from thousands of similar behavioral profiles. "
            f"The cortisol load in today's habits ({cort:+.1f}) is the dominant driver. "
            f"High cortisol doesn't just feel bad. It physically impairs the prefrontal cortex — the part of the brain that makes it possible to change. "
            f"The question isn't whether this path leads somewhere bad. It's whether you'll recognize it before day 30."
        )
    elif disc > 5 and bdnf > 3:
        return (
            f"Strong discipline signal today (+{disc:.1f}) combined with meaningful BDNF production. "
            f"That combination is rare. Research shows people who hit this profile consistently are in the top 15% of long-term wellbeing outcomes. "
            f"The 30-day trajectory model projects you toward a fundamentally different baseline than where you are now. "
            f"The only question is whether today is a pattern or an exception. "
            f"Which one is it?"
        )
    elif regret > 50:
        return (
            f"Mixed signals: some positive habits, but the regret probability ({regret:.0f}%) is elevated. "
            f"The research is consistent here — it's not the presence of good habits that predicts outcomes. "
            f"It's the ratio. One gym session doesn't cancel three days of doomscrolling neurologically. "
            f"The bad habits in today's log compound faster than the good ones recover. "
            f"Are you building something, or just balancing?"
        )
    else:
        return (
            f"Today logged {n_actions} action{'s' if n_actions != 1 else ''} with a net XP of {'+' if xp_total >= 0 else ''}{xp_total}. "
            f"The trajectory model is cautiously optimistic — but 30 days is where the compounding becomes visible. "
            f"The habits that feel smallest today have the longest shadows. "
            f"What does the version of you 30 days from now think about what you logged today?"
        )


# ─────────────────────────────────────────────────────────────
#  API ROUTES
# ─────────────────────────────────────────────────────────────

@app.route("/habits", methods=["GET"])
def get_habits():
    """Return full habit database for the frontend."""
    habits_list = []
    for label, data in HABIT_DB.items():
        habits_list.append({
            "label": label.title(),
            "icon":  data["icon"],
            "cat":   data["cat"],
            "xp":    data["xp"],
        })
    return jsonify({"habits": habits_list, "categories": CATEGORIES})


@app.route("/simulate", methods=["POST"])
def simulate():
    """
    POST /simulate
    Body: { "actions": ["studied", "doomscrolled", ...] }
    Returns: full simulation result with ML scores + narratives
    """
    data = request.get_json()
    if not data or "actions" not in data or len(data["actions"]) == 0:
        return jsonify({"error": "No actions provided"}), 400

    actions = [a.strip().lower() for a in data["actions"]]

    try:
        result = engine.simulate(actions)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # Build narratives
    bad_narrative  = pick_narrative(result["worst_habit"], BAD_NARRATIVES)
    good_narrative = pick_narrative(result["best_habit"],  GOOD_NARRATIVES)
    verdict        = build_verdict(
        result["scores"],
        result["feature_vector"],
        result["xp_total"],
        len(actions)
    )

    return jsonify({
        "actions":      result["actions"],
        "scores":       result["scores"],
        "raw":          result["raw"],
        "traj_curve":   result["traj_curve"],
        "feature_importance": result["feature_importance"],
        "feature_vector": result["feature_vector"],
        "xp_total":     result["xp_total"],
        "bad_ending":   bad_narrative,
        "good_ending":  good_narrative,
        "verdict":      verdict,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_trained": engine.trained})


if __name__ == "__main__":
    print("\n╔══════════════════════════════════════╗")
    print("║  Future Regret Simulator — API       ║")
    print("║  Running at http://localhost:5000     ║")
    print("╚══════════════════════════════════════╝\n")
    app.run(debug=False, port=5000)
