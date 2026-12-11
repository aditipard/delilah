import re


class EmotionFusion:

    # ==================================================
    # 1. INITIALIZATION
    # ==================================================

    def __init__(self):

        # Verbal emotion keywords and synonyms
        self.emotion_keywords = {
            "happy": [
                "happy", "joyful", "delighted",
                "excited", "cheerful", "glad",
                "happiness", "joy"
            ],

            "sad": [
                "sad", "depressed", "unhappy",
                "lonely", "miserable", "upset",
                "sadness"
            ],

            "angry": [
                "angry", "mad", "furious",
                "frustrated", "annoyed",
                "irritated", "anger"
            ],

            "bored": [
                "bored", "boredom",
                "uninterested", "restless"
            ]
        }

        # Facial-to-verbal emotion mapping
        self.facial_mapping = {
            "Happiness": "happy",
            "Sadness": "sad",
            "Anger": "angry"
        }

        # Emotion-to-object mapping
        self.object_mapping = {
            "happy": "sunflower",
            "sad": "tissues",
            "angry": "reeses",
            "bored": "dino"
        }

        # Voice responses
        self.emotion_responses = {
            "happy":
                "That's wonderful! You deserve a sunflower.",

            "sad":
                "Oh no. It's okay to feel sad. "
                "Let me get you a tissue.",

            "angry":
                "That's not good. Here's some candy "
                "to sweeten your day.",

            "bored":
                "You should get a job. Just kidding."
                "Let's find something fun for you. "
                "Here's a toy."
        }

        # Affirmative confirmation
        self.yes_phrases = [
            "yes",
            "yeah",
            "yep",
            "correct",
            "sure",
            "i am sure",
            "i'm sure",
            "that's right",
            "that is right",
            "of course"
        ]

        # Negative confirmation
        self.no_phrases = [
            "no",
            "nope",
            "not really",
            "not sure"
        ]

        # Session-ending phrases
        self.exit_phrases = [
            "bye",
            "goodbye",
            "thanks",
            "thank you"
        ]

    # ==================================================
    # 2. TEXT MATCHING HELPER
    # ==================================================

    def contains_phrase(self, text, phrase):

        pattern = (
            r"\b" + re.escape(phrase) + r"\b"
        )

        return bool(re.search(pattern, text.lower()))

    # ==================================================
    # 3. DETECT VERBAL EMOTION
    # ==================================================

    def detect_emotion(self, text):

        text = text.lower().strip()

        detected = []

        for emotion, keywords in self.emotion_keywords.items():

            for keyword in keywords:

                if self.contains_phrase(text, keyword):

                    detected.append(emotion)

                    break

        if len(detected) == 1:

            return detected[0]

        elif len(detected) > 1:

            return "multiple"

        return None

    # ==================================================
    # 4. DETECT SESSION END
    # ==================================================

    def detect_exit(self, text):

        return any(
            self.contains_phrase(text, phrase)
            for phrase in self.exit_phrases
        )

    # ==================================================
    # 5. CREATE FINAL EMOTION DECISION
    # ==================================================

    def final_decision(self, emotion, reason):

        return {
            "action": "accept",
            "emotion": emotion,
            "target_object": self.object_mapping[emotion],
            "response": self.emotion_responses[emotion],
            "reason": reason
        }

    # ==================================================
    # 6. COMPARE VERBAL AND FACIAL EMOTIONS
    # ==================================================

    def compare(self, verbal_emotion, facial_emotion):

        if verbal_emotion not in self.object_mapping:

            return {
                "action": "wait_emotion",
                "emotion": None,
                "target_object": None,
                "response":
                    "Could you tell me how you're feeling?",
                "reason": "Invalid verbal emotion"
            }

        # Convert facial label into verbal label
        facial = self.facial_mapping.get(
            facial_emotion
        )

        # ==============================================
        # CASE 1: INCONCLUSIVE FACIAL RESULT
        # ==============================================

        if facial is None:

            return self.final_decision(
                verbal_emotion,
                "Facial result inconclusive; "
                "accepted verbal emotion"
            )

        # ==============================================
        # CASE 2: AGREEMENT
        # ==============================================

        if verbal_emotion == facial:

            return self.final_decision(
                verbal_emotion,
                "Verbal and facial emotions agree"
            )

        # ==============================================
        # CASE 3: DISAGREEMENT
        # ==============================================

        return {
            "action": "confirm",
            "emotion": verbal_emotion,
            "target_object": None,

            "response":
                f"Are you sure you're feeling "
                f"{verbal_emotion}? "
                "It's okay if you're feeling "
                "something else.",

            "reason":
                f"Verbal emotion: {verbal_emotion}; "
                f"Facial expression: {facial_emotion}"
        }

    # ==================================================
    # 7. PROCESS VERBAL CONFIRMATION
    # ==================================================

    def confirm(self, text, original_emotion):

        text = text.lower().strip()

        if original_emotion not in self.object_mapping:

            return {
                "action": "wait_emotion",
                "emotion": None,
                "target_object": None,
                "response":
                    "How are you feeling today?",
                "reason": "No valid pending emotion"
            }

        # ==============================================
        # CASE 1: END CONVERSATION
        # ==============================================

        if self.detect_exit(text):

            return {
                "action": "exit",
                "emotion": None,
                "target_object": None,
                "response": "I hope it helped.",
                "reason": "User ended conversation"
            }

        # Check for a new emotion
        new_emotion = self.detect_emotion(text)

        affirmative = any(
            self.contains_phrase(text, phrase)
            for phrase in self.yes_phrases
        )

        negative = any(
            self.contains_phrase(text, phrase)
            for phrase in self.no_phrases
        )

        negated = bool(
            re.search(
                r"\b(not|never|don't|dont)\b",
                text
            )
        )

        # ==============================================
        # CASE 2: MULTIPLE EMOTIONS
        # ==============================================

        if new_emotion == "multiple":

            return {
                "action": "wait_confirmation",
                "emotion": original_emotion,
                "target_object": None,
                "response":
                    "Which emotion are you "
                    "feeling the most?",
                "reason": "Multiple emotions detected"
            }

        # ==============================================
        # CASE 3: NEGATED OR AMBIGUOUS EMOTION
        # ==============================================

        if negated or (affirmative and negative):

            return {
                "action": "wait_confirmation",
                "emotion": original_emotion,
                "target_object": None,
                "response":
                    "Could you clarify how you're feeling?",
                "reason": "Ambiguous confirmation"
            }

        # ==============================================
        # CASE 4: EXPLICIT EMOTION CONFIRMATION
        # ==============================================

        if new_emotion in self.object_mapping:

            return self.final_decision(
                new_emotion,
                "User explicitly stated final emotion"
            )

        # ==============================================
        # CASE 5: NEGATIVE CONFIRMATION
        # ==============================================

        if negative:

            return {
                "action": "wait_confirmation",
                "emotion": original_emotion,
                "target_object": None,
                "response":
                    "Okay. How are you feeling instead?",
                "reason": "User rejected original emotion"
            }

        # ==============================================
        # CASE 6: POSITIVE CONFIRMATION
        # ==============================================

        if affirmative:

            return self.final_decision(
                original_emotion,
                "User confirmed original verbal emotion"
            )

        # ==============================================
        # CASE 7: UNRECOGNIZED CONFIRMATION
        # ==============================================

        return {
            "action": "wait_confirmation",
            "emotion": original_emotion,
            "target_object": None,
            "response":
                "Could you confirm how you're feeling?",
            "reason": "Confirmation not recognized"
        }