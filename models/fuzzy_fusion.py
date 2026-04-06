"""
Fuzzy Logic Fusion Module — replaces the FusionMLP with an interpretable,
rule-based system built on scikit-fuzzy.

Architecture
------------
    Inputs (same interface as FusionMLP):
        cv_steering         : float in [-1, 1]  <- from classical CV pipeline
        nn_steering         : float in [-1, 1]  <- from SAS-Net
        weather_probs       : np.ndarray (5,)    <- softmax from WCA-PreNet
            [clear, shadow, rain, night, fog]

    Fuzzy Variables:
        weather_severity    : [0, 1]  <- P(rain) + P(night) + P(fog)
        steering_diff       : [0, 2]  <- |cv_steering - nn_steering|
        cv_confidence       : [0, 1]  <- 1 - steering_diff (proxy)

    Fuzzy Output:
        nn_trust            : [0, 1]  <- how much to weight NN vs CV

    Final Output:
        fused_steering = nn_trust * nn_steering + (1 - nn_trust) * cv_steering

Why Fuzzy Logic here?
    The MLP fusion is a black box — it learns weights but cannot explain
    *why* it trusts one pipeline over the other.  The fuzzy system makes the
    decision process transparent through linguistic rules a human can read:

        "IF weather is severe AND CV and NN disagree THEN trust the neural network"

    The membership functions are fully tunable parameters that change system
    behaviour in a predictable, explainable way.

Tuning Guide
-------------
    All membership function breakpoints are exposed in FUZZY_PARAMS.
    To experiment, change the triangle/trapezoid vertices and re-run
    evaluation/compare_fusion.py to see the effect on MAE/RMSE/R2.

Reference
---------
    Zadeh, L.A., "Fuzzy Sets", Information and Control, 1965.
    Mamdani, E.H., "Application of Fuzzy Logic to Approximate Reasoning
    Using Linguistic Synthesis", IEEE Trans. Computers, 1977.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ============================================================================
# Tunable Parameters — change these to see metric differences
# ============================================================================

FUZZY_PARAMS = {
    # --- Weather severity membership functions ---
    # weather_severity universe: [0, 1]
    # severity = P(rain) + P(night) + P(fog)
    "weather_severity": {
        "low":    [0.0, 0.0, 0.25, 0.40],   # trapmf
        "medium": [0.20, 0.35, 0.55, 0.70],  # trapmf
        "high":   [0.55, 0.70, 1.0, 1.0],    # trapmf
    },

    # --- Steering difference membership functions ---
    # steering_diff universe: [0, 2]  (max possible |cv - nn|)
    "steering_diff": {
        "small":  [0.0, 0.0, 0.15, 0.30],    # trapmf
        "medium": [0.15, 0.30, 0.50, 0.70],   # trapmf
        "large":  [0.50, 0.70, 2.0, 2.0],     # trapmf
    },

    # --- NN trust output membership functions ---
    # nn_trust universe: [0, 1]
    "nn_trust": {
        "very_low":  [0.0, 0.0, 0.15, 0.25],   # trapmf
        "low":       [0.15, 0.25, 0.35, 0.45],  # trapmf
        "medium":    [0.35, 0.45, 0.55, 0.65],  # trapmf
        "high":      [0.55, 0.65, 0.75, 0.85],  # trapmf
        "very_high": [0.75, 0.85, 1.0, 1.0],    # trapmf
    },

    # --- Defuzzification method ---
    # Options: 'centroid', 'bisector', 'mom', 'som', 'lom'
    "defuzz_method": "centroid",
}


# ============================================================================
# Fuzzy Inference System Builder
# ============================================================================

class FuzzyFusion:
    """
    Fuzzy logic fusion system for combining CV and NN steering predictions.

    The system uses two input variables (weather_severity, steering_diff)
    and one output variable (nn_trust) with Mamdani-style inference.

    Parameters
    ----------
    params : dict, optional
        Override default FUZZY_PARAMS. Pass a modified copy to experiment
        with different membership function shapes.

    Example
    -------
    >>> fusion = FuzzyFusion()
    >>> result = fusion.fuse(cv_steering=0.3, nn_steering=0.5,
    ...                      weather_probs=np.array([0.1, 0.1, 0.5, 0.2, 0.1]))
    >>> print(f"Fused: {result['fused_steering']:.3f}, NN trust: {result['nn_trust']:.3f}")
    """

    def __init__(self, params: dict = None):
        self.params = params or FUZZY_PARAMS
        self._build_system()

    def _build_system(self):
        """Construct the fuzzy antecedents, consequent, rules, and control system."""
        p = self.params

        # ---------------------------------------------------------------
        # Define universes of discourse
        # ---------------------------------------------------------------
        self.weather_severity = ctrl.Antecedent(
            np.linspace(0, 1, 201), "weather_severity"
        )
        self.steering_diff = ctrl.Antecedent(
            np.linspace(0, 2, 201), "steering_diff"
        )
        self.nn_trust = ctrl.Consequent(
            np.linspace(0, 1, 201), "nn_trust",
            defuzzify_method=p.get("defuzz_method", "centroid"),
        )

        # ---------------------------------------------------------------
        # Define membership functions — all trapezoidal for smooth control
        # ---------------------------------------------------------------
        ws = p["weather_severity"]
        self.weather_severity["low"] = fuzz.trapmf(
            self.weather_severity.universe, ws["low"]
        )
        self.weather_severity["medium"] = fuzz.trapmf(
            self.weather_severity.universe, ws["medium"]
        )
        self.weather_severity["high"] = fuzz.trapmf(
            self.weather_severity.universe, ws["high"]
        )

        sd = p["steering_diff"]
        self.steering_diff["small"] = fuzz.trapmf(
            self.steering_diff.universe, sd["small"]
        )
        self.steering_diff["medium"] = fuzz.trapmf(
            self.steering_diff.universe, sd["medium"]
        )
        self.steering_diff["large"] = fuzz.trapmf(
            self.steering_diff.universe, sd["large"]
        )

        nt = p["nn_trust"]
        self.nn_trust["very_low"] = fuzz.trapmf(
            self.nn_trust.universe, nt["very_low"]
        )
        self.nn_trust["low"] = fuzz.trapmf(
            self.nn_trust.universe, nt["low"]
        )
        self.nn_trust["medium"] = fuzz.trapmf(
            self.nn_trust.universe, nt["medium"]
        )
        self.nn_trust["high"] = fuzz.trapmf(
            self.nn_trust.universe, nt["high"]
        )
        self.nn_trust["very_high"] = fuzz.trapmf(
            self.nn_trust.universe, nt["very_high"]
        )

        # ---------------------------------------------------------------
        # Fuzzy Rules — the core decision logic
        # ---------------------------------------------------------------
        # These rules encode domain knowledge about when to trust CV vs NN:
        #
        # - In clear weather, CV (thresholding + warp) works well
        # - In bad weather (rain/night/fog), CV degrades → trust NN more
        # - When CV and NN agree, either is fine → slight CV preference
        # - When they disagree strongly, weather context breaks the tie
        # ---------------------------------------------------------------

        self.rules = [
            # Rule 1: Clear weather, both agree → trust CV (it's reliable here)
            ctrl.Rule(
                self.weather_severity["low"] & self.steering_diff["small"],
                self.nn_trust["very_low"],
            ),
            # Rule 2: Clear weather, moderate disagreement → lean CV
            ctrl.Rule(
                self.weather_severity["low"] & self.steering_diff["medium"],
                self.nn_trust["low"],
            ),
            # Rule 3: Clear weather, strong disagreement → balanced (something's off)
            ctrl.Rule(
                self.weather_severity["low"] & self.steering_diff["large"],
                self.nn_trust["medium"],
            ),
            # Rule 4: Moderate weather, both agree → slight NN preference
            ctrl.Rule(
                self.weather_severity["medium"] & self.steering_diff["small"],
                self.nn_trust["medium"],
            ),
            # Rule 5: Moderate weather, moderate disagreement → trust NN
            ctrl.Rule(
                self.weather_severity["medium"] & self.steering_diff["medium"],
                self.nn_trust["high"],
            ),
            # Rule 6: Moderate weather, strong disagreement → trust NN heavily
            ctrl.Rule(
                self.weather_severity["medium"] & self.steering_diff["large"],
                self.nn_trust["very_high"],
            ),
            # Rule 7: Severe weather, both agree → trust NN (CV is unreliable)
            ctrl.Rule(
                self.weather_severity["high"] & self.steering_diff["small"],
                self.nn_trust["high"],
            ),
            # Rule 8: Severe weather, moderate disagreement → trust NN strongly
            ctrl.Rule(
                self.weather_severity["high"] & self.steering_diff["medium"],
                self.nn_trust["very_high"],
            ),
            # Rule 9: Severe weather, strong disagreement → full NN trust
            ctrl.Rule(
                self.weather_severity["high"] & self.steering_diff["large"],
                self.nn_trust["very_high"],
            ),
        ]

        # ---------------------------------------------------------------
        # Build control system and simulation
        # ---------------------------------------------------------------
        self.control_system = ctrl.ControlSystem(self.rules)
        self.simulation = ctrl.ControlSystemSimulation(self.control_system)

    def compute_weather_severity(self, weather_probs: np.ndarray) -> float:
        """
        Compute weather severity from the 5-class softmax output.

        Severity = P(rain) + P(night) + P(fog)
        Classes: [0:clear, 1:shadow, 2:rain, 3:night, 4:fog]

        Parameters
        ----------
        weather_probs : np.ndarray, shape (5,)
            Softmax probabilities from WCA-PreNet.

        Returns
        -------
        float
            Severity score in [0, 1].
        """
        # rain=index 2, night=index 3, fog=index 4
        severity = float(weather_probs[2] + weather_probs[3] + weather_probs[4])
        return np.clip(severity, 0.0, 1.0)

    def fuse(
        self,
        cv_steering: float,
        nn_steering: float,
        weather_probs: np.ndarray,
    ) -> dict:
        """
        Fuse CV and NN steering predictions using fuzzy inference.

        Parameters
        ----------
        cv_steering : float
            Steering angle from classical CV pipeline, in [-1, 1].
        nn_steering : float
            Steering angle from SAS-Net, in [-1, 1].
        weather_probs : np.ndarray, shape (5,)
            Softmax weather class probabilities from WCA-PreNet.

        Returns
        -------
        dict
            {
                'fused_steering': float,   # final output in [-1, 1]
                'nn_trust': float,         # fuzzy output in [0, 1]
                'weather_severity': float, # computed severity
                'steering_diff': float,    # |cv - nn|
            }
        """
        severity = self.compute_weather_severity(weather_probs)
        diff = abs(cv_steering - nn_steering)

        # Clip inputs to universe bounds (avoids skfuzzy warnings)
        severity = np.clip(severity, 0.001, 0.999)
        diff = np.clip(diff, 0.001, 1.999)

        # Run fuzzy inference
        self.simulation.input["weather_severity"] = severity
        self.simulation.input["steering_diff"] = diff

        try:
            self.simulation.compute()
            nn_trust_val = float(self.simulation.output["nn_trust"])
        except Exception:
            # Fallback: equal weighting if fuzzy system fails
            nn_trust_val = 0.5

        # Clamp nn_trust to [0, 1]
        nn_trust_val = np.clip(nn_trust_val, 0.0, 1.0)

        # Weighted fusion
        fused = nn_trust_val * nn_steering + (1.0 - nn_trust_val) * cv_steering

        # Clamp final output to [-1, 1]
        fused = np.clip(fused, -1.0, 1.0)

        return {
            "fused_steering": float(fused),
            "nn_trust": float(nn_trust_val),
            "weather_severity": float(severity),
            "steering_diff": float(diff),
        }

    def fuse_batch(
        self,
        cv_steerings: np.ndarray,
        nn_steerings: np.ndarray,
        weather_probs_batch: np.ndarray,
    ) -> tuple:
        """
        Fuse a batch of samples. Convenience wrapper around fuse().

        Parameters
        ----------
        cv_steerings : np.ndarray, shape (N,)
        nn_steerings : np.ndarray, shape (N,)
        weather_probs_batch : np.ndarray, shape (N, 5)

        Returns
        -------
        fused_steerings : np.ndarray, shape (N,)
        nn_trusts       : np.ndarray, shape (N,)
        """
        n = len(cv_steerings)
        fused = np.zeros(n, dtype=np.float32)
        trusts = np.zeros(n, dtype=np.float32)

        for i in range(n):
            result = self.fuse(
                float(cv_steerings[i]),
                float(nn_steerings[i]),
                weather_probs_batch[i],
            )
            fused[i] = result["fused_steering"]
            trusts[i] = result["nn_trust"]

        return fused, trusts

    def get_rule_descriptions(self) -> list:
        """Return human-readable descriptions of all fuzzy rules."""
        return [
            "R1: IF weather=low    AND diff=small  THEN nn_trust=very_low   (clear + agree → trust CV)",
            "R2: IF weather=low    AND diff=medium THEN nn_trust=low        (clear + some disagree → lean CV)",
            "R3: IF weather=low    AND diff=large  THEN nn_trust=medium     (clear + big disagree → balanced)",
            "R4: IF weather=medium AND diff=small  THEN nn_trust=medium     (moderate weather + agree → slight NN)",
            "R5: IF weather=medium AND diff=medium THEN nn_trust=high       (moderate + disagree → trust NN)",
            "R6: IF weather=medium AND diff=large  THEN nn_trust=very_high  (moderate + big disagree → NN)",
            "R7: IF weather=high   AND diff=small  THEN nn_trust=high       (severe + agree → trust NN)",
            "R8: IF weather=high   AND diff=medium THEN nn_trust=very_high  (severe + disagree → full NN)",
            "R9: IF weather=high   AND diff=large  THEN nn_trust=very_high  (severe + big disagree → full NN)",
        ]


# ============================================================================
# Convenience constructor (matches FusionMLP's build_fusion_model interface)
# ============================================================================

def build_fuzzy_fusion(params: dict = None) -> FuzzyFusion:
    """
    Build a FuzzyFusion instance. Drop-in conceptual replacement for
    build_fusion_model() — no training required.

    Parameters
    ----------
    params : dict, optional
        Custom FUZZY_PARAMS dict for tuning membership functions.

    Returns
    -------
    FuzzyFusion
        Ready-to-use fuzzy fusion system.
    """
    return FuzzyFusion(params=params)


# ============================================================================
# Smoke-test
# ============================================================================

if __name__ == "__main__":
    print("Building FuzzyFusion system ...")
    fuzzy = build_fuzzy_fusion()

    print("\nFuzzy Rules:")
    for rule in fuzzy.get_rule_descriptions():
        print(f"  {rule}")

    # --- Test scenarios ---
    scenarios = [
        {
            "name": "Clear weather, CV and NN agree",
            "cv": 0.2, "nn": 0.22,
            "probs": np.array([0.8, 0.1, 0.05, 0.03, 0.02]),
        },
        {
            "name": "Clear weather, CV and NN disagree",
            "cv": 0.1, "nn": 0.6,
            "probs": np.array([0.7, 0.2, 0.05, 0.03, 0.02]),
        },
        {
            "name": "Rainy weather, CV and NN agree",
            "cv": -0.3, "nn": -0.28,
            "probs": np.array([0.1, 0.05, 0.6, 0.15, 0.1]),
        },
        {
            "name": "Rainy weather, CV and NN disagree",
            "cv": 0.0, "nn": -0.5,
            "probs": np.array([0.05, 0.05, 0.7, 0.1, 0.1]),
        },
        {
            "name": "Night + fog, strong disagreement",
            "cv": 0.1, "nn": -0.7,
            "probs": np.array([0.02, 0.03, 0.05, 0.5, 0.4]),
        },
        {
            "name": "Shadow, moderate disagreement",
            "cv": 0.3, "nn": 0.0,
            "probs": np.array([0.3, 0.4, 0.1, 0.1, 0.1]),
        },
    ]

    print(f"\n{'Scenario':<45} {'CV':>6} {'NN':>6} {'Sev':>6} {'Diff':>6} {'Trust':>6} {'Fused':>7}")
    print("-" * 90)
    for s in scenarios:
        result = fuzzy.fuse(s["cv"], s["nn"], s["probs"])
        print(
            f"{s['name']:<45} "
            f"{s['cv']:>6.2f} "
            f"{s['nn']:>6.2f} "
            f"{result['weather_severity']:>6.2f} "
            f"{result['steering_diff']:>6.2f} "
            f"{result['nn_trust']:>6.3f} "
            f"{result['fused_steering']:>7.3f}"
        )

    # --- Batch test ---
    print("\nBatch test ...")
    cv_batch = np.array([s["cv"] for s in scenarios], dtype=np.float32)
    nn_batch = np.array([s["nn"] for s in scenarios], dtype=np.float32)
    probs_batch = np.array([s["probs"] for s in scenarios], dtype=np.float32)
    fused_batch, trusts_batch = fuzzy.fuse_batch(cv_batch, nn_batch, probs_batch)
    assert fused_batch.shape == (len(scenarios),)
    assert trusts_batch.shape == (len(scenarios),)
    assert np.all(fused_batch >= -1.0) and np.all(fused_batch <= 1.0)
    assert np.all(trusts_batch >= 0.0) and np.all(trusts_batch <= 1.0)
    print(f"  Batch fused range: [{fused_batch.min():.3f}, {fused_batch.max():.3f}]")
    print(f"  Batch trust range: [{trusts_batch.min():.3f}, {trusts_batch.max():.3f}]")

    print("\nAll FuzzyFusion smoke-tests passed.")
