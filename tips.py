# tips.py

def generate_health_tips(age, chol, trtbps, thalach, oldpeak):
    tips = []

    if age > 40:
        tips.append("Annual heart check-up is recommended")

    if chol > 200:
        tips.append("Reduce oily & fried food, add oats and nuts")

    if trtbps > 130:
        tips.append("Reduce salt intake and manage stress")

    if thalach < 140:
        tips.append("Daily 30–40 min brisk walk recommended")

    if oldpeak > 1.0:
        tips.append("Avoid intense workouts without medical advice")

    tips.append("7–8 hours sleep and stress control improve heart health")

    return tips

