from emotion_fusion import EmotionFusion

# ==================================================
# 1. INITIALIZATION
# ==================================================

fusion = EmotionFusion()

passed = 0
failed = 0


# ==================================================
# 2. TEST FUNCTION
# ==================================================

def run_test(name, result, expected_action,
             expected_emotion, expected_object):

    global passed, failed

    success = (
        result["action"] == expected_action
        and result["emotion"] == expected_emotion
        and result["target_object"] == expected_object
    )

    if success:
        passed += 1
        status = "PASS"
    else:
        failed += 1
        status = "FAIL"

    print("\n" + "=" * 60)
    print(f"TEST: {name}")
    print("=" * 60)

    print(f"Action:        {result['action']}")
    print(f"Emotion:       {result['emotion']}")
    print(f"Target object: {result['target_object']}")
    print(f"Response:      {result['response']}")
    print(f"Reason:        {result['reason']}")

    print(f"RESULT: {status}")

    if not success:
        print("\nExpected:")
        print(f"Action: {expected_action}")
        print(f"Emotion: {expected_emotion}")
        print(f"Object: {expected_object}")


# ==================================================
# 3. AGREEMENT TESTS
# ==================================================

run_test(
    "1. Happy speech + Happy face",
    fusion.compare("happy", "Happiness"),
    "accept", "happy", "flower"
)

run_test(
    "2. Sad speech + Sad face",
    fusion.compare("sad", "Sadness"),
    "accept", "sad", "tissue"
)

run_test(
    "3. Angry speech + Angry face",
    fusion.compare("angry", "Anger"),
    "accept", "angry", "candy"
)


# ==================================================
# 4. DISAGREEMENT TESTS
# ==================================================

run_test(
    "4. Happy speech + Sad face",
    fusion.compare("happy", "Sadness"),
    "confirm", "happy", None
)

run_test(
    "5. Sad speech + Happy face",
    fusion.compare("sad", "Happiness"),
    "confirm", "sad", None
)

run_test(
    "6. Angry speech + Happy face",
    fusion.compare("angry", "Happiness"),
    "confirm", "angry", None
)

run_test(
    "7. Bored speech + Happy face",
    fusion.compare("bored", "Happiness"),
    "confirm", "bored", None
)


# ==================================================
# 5. INCONCLUSIVE FACIAL EXPRESSION TESTS
# ==================================================

run_test(
    "8. Happy speech + Neutral face",
    fusion.compare("happy", "Neutral"),
    "accept", "happy", "flower"
)

run_test(
    "9. Sad speech + Uncertain face",
    fusion.compare("sad", "Uncertain"),
    "accept", "sad", "tissue"
)

run_test(
    "10. Angry speech + No face",
    fusion.compare("angry", "No face"),
    "accept", "angry", "candy"
)

run_test(
    "11. Bored speech + Neutral face",
    fusion.compare("bored", "Neutral"),
    "accept", "bored", "toy"
)

run_test(
    "12. Happy speech + Unsupported expression",
    fusion.compare("happy", "Unsupported"),
    "accept", "happy", "flower"
)

run_test(
    "13. Sad speech + Multiple faces",
    fusion.compare("sad", "Multiple faces"),
    "accept", "sad", "tissue"
)


# ==================================================
# 6. VERBAL CONFIRMATION TESTS
# ==================================================

run_test(
    "14. User confirms happy",
    fusion.confirm("yes", "happy"),
    "accept", "happy", "flower"
)

run_test(
    "15. User confirms sad",
    fusion.confirm("yeah", "sad"),
    "accept", "sad", "tissue"
)

run_test(
    "16. User confirms angry",
    fusion.confirm("I am sure", "angry"),
    "accept", "angry", "candy"
)

run_test(
    "17. User confirms bored",
    fusion.confirm("correct", "bored"),
    "accept", "bored", "toy"
)


# ==================================================
# 7. UPDATED EMOTION TESTS
# ==================================================

run_test(
    "18. User changes happy to sad",
    fusion.confirm("actually I am sad", "happy"),
    "accept", "sad", "tissue"
)

run_test(
    "19. User changes sad to angry",
    fusion.confirm("no I am angry", "sad"),
    "accept", "angry", "candy"
)

run_test(
    "20. User changes angry to bored",
    fusion.confirm("I am bored", "angry"),
    "accept", "bored", "toy"
)

run_test(
    "21. User expresses a synonym",
    fusion.confirm("actually I am joyful", "sad"),
    "accept", "happy", "flower"
)


# ==================================================
# 8. EXCEPTION HANDLING TESTS
# ==================================================

run_test(
    "22. User rejects original emotion",
    fusion.confirm("no", "happy"),
    "wait_confirmation", "happy", None
)

run_test(
    "23. Unrelated verbal response",
    fusion.confirm("the weather is nice", "happy"),
    "wait_confirmation", "happy", None
)

run_test(
    "24. Multiple emotions",
    fusion.confirm("I am happy and sad", "happy"),
    "wait_confirmation", "happy", None
)

run_test(
    "25. Negated emotion",
    fusion.confirm("I am not happy", "happy"),
    "wait_confirmation", "happy", None
)

run_test(
    "26. Ambiguous confirmation",
    fusion.confirm("yes and no", "happy"),
    "wait_confirmation", "happy", None
)

run_test(
    "27. User ends conversation",
    fusion.confirm("goodbye", "happy"),
    "exit", None, None
)

run_test(
    "28. Invalid verbal emotion",
    fusion.compare("confused", "Happiness"),
    "wait_emotion", None, None
)


# ==================================================
# 9. FINAL TEST SUMMARY
# ==================================================

total = passed + failed

print("\n" + "=" * 60)
print("MULTIMODAL FUSION TEST SUMMARY")
print("=" * 60)

print(f"Total tests:  {total}")
print(f"Passed:       {passed}")
print(f"Failed:       {failed}")
print(f"Success rate: {passed / total * 100:.2f}%")

if failed == 0:
    print("\nALL TESTS PASSED.")
else:
    print("\nSome tests require further investigation.")

print("=" * 60)