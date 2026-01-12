import numpy as np
import matplotlib.pyplot as plt
 
# Membership Functions
def trap(x, a, b, c, d):
    if x <= a or x >= d:
        return 0
    elif b <= x <= c:
        return 1
    elif a < x < b:
        return (x - a) / (b - a)
    else:
        return (d - x) / (d - c)
 
# Fuzzification Functions
def fuzzify_age(x):
    return {
        "young": trap(x, -1, -1, 20, 35),
        "middle": trap(x, 20, 35, 45, 60),
        "old": trap(x, 45, 60, 100, 100)
    }
 
def fuzzify_bmi(x):
    return {
        "underweight": trap(x, -1, -1, 18, 20),
        "normal": trap(x, 18, 20, 24, 26),
        "overweight": trap(x, 24, 26, 29, 31),
        "obese": trap(x, 29, 31, 40, 42)
    }
 
def fuzzify_fbg(x):
    return {
        "hypo": trap(x, -1, -1, 70, 80),
        "normal": trap(x, 65, 85, 100, 110),
        "prediabetic": trap(x, 100, 110, 125, 135),
        "diabetic": trap(x, 125, 135, 160, 160)
    }
 
def fuzzify_sbp(x):
    return {
        "hypotension": trap(x, -1, -1, 85, 105),
        "normal": trap(x, 85, 105, 120, 130),
        "prehypertension": trap(x, 120, 130, 140, 150),
        "hypertension": trap(x, 140, 150, 300, 300)
    }
 
# Output Membership Functions (Risk)
risk_range = np.linspace(0, 100, 500)

def risk_low(x): return trap(x, -1, -1, 25, 40)
def risk_moderate(x): return trap(x, 25, 40, 55, 70)
def risk_high(x): return trap(x, 55, 70, 80, 95)
def risk_critical(x): return trap(x, 80, 95, 100, 100)
 
# Define all rules as Tuples (Antecedents, Consequent)
rules = [
    # Baseline Mono-Antecedent Rules
    ({"age": "young"}, risk_low),
    ({"age": "middle"}, risk_moderate),
    ({"age": "old"}, risk_high),
    ({"bmi": "underweight"}, risk_moderate),
    ({"bmi": "normal"}, risk_low),
    ({"bmi": "overweight"}, risk_moderate),
    ({"bmi": "obese"}, risk_high),
    ({"sbp": "hypotension"}, risk_moderate),
    ({"sbp": "normal"}, risk_low),
    ({"sbp": "prehypertension"}, risk_moderate),
    ({"sbp": "hypertension"}, risk_high),
    ({"fbg": "hypo"}, risk_moderate),
    ({"fbg": "normal"}, risk_low),
    ({"fbg": "prediabetic"}, risk_moderate),
    ({"fbg": "diabetic"}, risk_high),
 
    # Synergy Multi-Antecedent Rules
    ({"age": "middle", "bmi": "overweight", "sbp": "prehypertension", "fbg": "normal"}, risk_moderate),
    ({"age": "old", "bmi": "obese", "sbp": "hypertension", "fbg": "diabetic"}, risk_critical),
    ({"age": "middle", "bmi": "obese", "sbp": "hypertension", "fbg": "prediabetic"}, risk_high),
    ({"age": "old", "bmi": "normal", "sbp": "hypertension", "fbg": "normal"}, risk_high),
    ({"age": "middle", "bmi": "normal", "sbp": "prehypertension", "fbg": "prediabetic"}, risk_moderate),
    ({"age": "young", "bmi": "underweight", "sbp": "hypotension", "fbg": "hypo"}, risk_moderate),
    ({"age": "middle", "bmi": "underweight", "sbp": "hypotension", "fbg": "hypo"}, risk_high),
    ({"age": "old", "bmi": "underweight", "sbp": "hypotension", "fbg": "hypo"}, risk_critical),
    ({"age": "middle", "bmi": "overweight", "sbp": "prehypertension", "fbg": "prediabetic"}, risk_high),
    ({"age": "old", "bmi": "overweight", "sbp": "hypertension", "fbg": "prediabetic"}, risk_critical),
    ({"age": "middle", "bmi": "obese", "sbp": "prehypertension", "fbg": "prediabetic"}, risk_high),
    ({"age": "old", "bmi": "overweight", "sbp": "prehypertension", "fbg": "normal"}, risk_high)
]
 
# Rule Evaluation using Mamdani Defuzzification
def evaluate_rules(age_f, bmi_f, fbg_f, sbp_f):
    aggregated = np.zeros_like(risk_range)
    fuzzy_inputs = {"age": age_f, "bmi": bmi_f, "fbg": fbg_f, "sbp": sbp_f}
 
    def apply_rule(strength, risk_mf):
        return np.array([min(strength, risk_mf(x)) for x in risk_range])
 
    for antecedents, consequent in rules:
        # Calculate firing strength: min over all specified antecedents
        strength = 1.0
        for var, label in antecedents.items():
            strength = min(strength, fuzzy_inputs[var][label])
        # Clip the consequent MF by the firing strength
        aggregated = np.maximum(aggregated, apply_rule(strength, consequent))
 
    return aggregated
 
# Defuzzification
def defuzzify(x, mf):
    return 0 if np.sum(mf) == 0 else np.sum(x * mf) / np.sum(mf)
 
# Fuzzy Label by Maximum Membership
def risk_label_by_membership(score):
    memberships = {
        "Low": risk_low(score),
        "Moderate": risk_moderate(score),
        "High": risk_high(score),
        "Critical": risk_critical(score)
    }
    return max(memberships, key=memberships.get)
 
# Main Program
while True:
    try:
        print("\n--- Cardiovascular Risk Assessment System ---")
        age = float(input("Enter Age (18–80): "))
        bmi = float(input("Enter BMI (15–40): "))
        fbg = float(input("Enter FBG (50–160 mg/dL): "))
        sbp = float(input("Enter SBP (70–190 mmHg): "))
 
        age_f = fuzzify_age(age)
        bmi_f = fuzzify_bmi(bmi)
        fbg_f = fuzzify_fbg(fbg)
        sbp_f = fuzzify_sbp(sbp)
 
        aggregated = evaluate_rules(age_f, bmi_f, fbg_f, sbp_f)
        score = defuzzify(risk_range, aggregated)
        label = risk_label_by_membership(score)
 
        plt.figure(figsize=(8, 4))
        plt.plot(risk_range, aggregated, label="Aggregated Output", linewidth=3)
        plt.axvline(score, linestyle=":", label=f"Centroid = {score:.2f}")
        plt.legend()
        plt.grid(True)
        plt.show()
 
        print(f"\nEstimated Cardiovascular Risk Score: {score:.2f} / 100")
        print(f"Cardiovascular Risk Level: {label}")
 
    except ValueError:
        print("❌ Invalid input.")
 
    while True:
        cont = input("\nDo you want to continue? (y/n): ").strip().lower()
        if cont == 'y':
            break
        elif cont == 'n':
            exit()
        else:
            print("❌ Please enter 'y' or 'n' only.")

 