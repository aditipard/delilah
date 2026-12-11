from fer_engine import FEREngine

# ==================================================
# 1. LOAD FER MODEL ONCE
# ==================================================

fer = FEREngine()

print("\nDelilah facial observation test")

print("Press ENTER to begin a 3-second observation.")
print("Type q to exit.")

# ==================================================
# 2. TEST MULTIPLE OBSERVATIONS
# ==================================================

try:

    while True:

        command = input(
            "\nPress ENTER to start observation: "
        ).strip().lower()

        if command == "q":
            break

        result = fer.observe(
            duration=3.0,
            camera_index=0,
            show_preview=True
        )

        print("\nFINAL RESULT")

        print(f"Facial expression: {result['emotion']}")

        print(
            f"Voting agreement: "
            f"{result['vote_ratio'] * 100:.2f}%"
        )

        print(f"Reason: {result['reason']}")

except KeyboardInterrupt:

    pass

finally:

    print("\nFacial observation test ended.")