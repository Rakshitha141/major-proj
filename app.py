from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
from deepface import DeepFace
import threading
import copy
from datetime import datetime
import random
import atexit

app = Flask(__name__)

camera = None
data_lock = threading.Lock()

emotion_data = {
    "current_emotion": "Neutral",
    "confidence": 0,
    "emoji": "😐",
    "emotion_log": [],
    "trend_data": [],
    "eeg_status": {
        "brain_state": "Beta (Normal waves)",
        "eeg_emotion": "Neutral",
        "alpha": 0,
        "beta": 0,
        "theta": 0,
        "gamma": 0,
    },
}

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
emotion_emojis = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😊",
    "Sad": "😢",
    "Surprise": "😮",
    "Neutral": "😐",
}

eeg_mapping = {
    "Happy": {"brain_state": "Alpha (Relaxed waves)", "eeg_emotion": "Relaxed"},
    "Sad": {"brain_state": "Theta (Drowsy waves)", "eeg_emotion": "Tired"},
    "Angry": {"brain_state": "Beta (Active waves)", "eeg_emotion": "Stressed"},
    "Fear": {"brain_state": "Gamma (Anxious waves)", "eeg_emotion": "Anxious"},
    "Surprise": {"brain_state": "Beta (Alert waves)", "eeg_emotion": "Alert"},
    "Neutral": {"brain_state": "Alpha (Calm waves)", "eeg_emotion": "Calm"},
    "Disgust": {"brain_state": "Beta (Active waves)", "eeg_emotion": "Uncomfortable"},
}

def simulate_eeg(emotion: str) -> dict:
    base = eeg_mapping.get(emotion, eeg_mapping["Neutral"])

    if emotion == "Happy":
        alpha, beta, theta, gamma = random.randint(60, 90), random.randint(30, 60), random.randint(10, 40), random.randint(10, 40)
    elif emotion == "Sad":
        alpha, beta, theta, gamma = random.randint(20, 50), random.randint(10, 40), random.randint(40, 80), random.randint(5, 25)
    elif emotion == "Angry":
        alpha, beta, theta, gamma = random.randint(10, 40), random.randint(60, 95), random.randint(10, 30), random.randint(20, 60)
    elif emotion == "Fear":
        alpha, beta, theta, gamma = random.randint(15, 45), random.randint(50, 90), random.randint(20, 50), random.randint(30, 80)
    elif emotion == "Surprise":
        alpha, beta, theta, gamma = random.randint(40, 70), random.randint(50, 90), random.randint(10, 30), random.randint(30, 70)
    elif emotion == "Disgust":
        alpha, beta, theta, gamma = random.randint(20, 50), random.randint(40, 80), random.randint(20, 45), random.randint(15, 50)
    else:
        alpha, beta, theta, gamma = random.randint(50, 80), random.randint(30, 60), random.randint(20, 40), random.randint(10, 30)

    return {
        "brain_state": base["brain_state"],
        "eeg_emotion": base["eeg_emotion"],
        "alpha": alpha,
        "beta": beta,
        "theta": theta,
        "gamma": gamma,
    }

def detect_emotion(frame):
    resized_frame = cv2.resize(frame, (480, 360))

    try:
        result = DeepFace.analyze(resized_frame, actions=["emotion"], enforce_detection=False)
        if isinstance(result, list):
            result = result[0]
        dominant = result.get("dominant_emotion", "neutral")
        dominant_cap = dominant.capitalize()
        if dominant_cap not in emotion_labels:
            dominant_cap = "Neutral"
        emotion_scores = result.get("emotion", {})
        confidence = int(emotion_scores.get(dominant, 0.0))

    except:
        dominant_cap = "Neutral"
        confidence = 0

    with data_lock:
        timestamp = datetime.now().strftime("%H:%M:%S")
        emotion_data["current_emotion"] = dominant_cap
        emotion_data["confidence"] = confidence
        emotion_data["emoji"] = emotion_emojis[dominant_cap]
        emotion_data["eeg_status"] = simulate_eeg(dominant_cap)

        emotion_data["emotion_log"].append({
            "timestamp": timestamp,
            "emotion": dominant_cap,
            "confidence": f"{confidence}%"
        })
        if len(emotion_data["emotion_log"]) > 50:
            emotion_data["emotion_log"].pop(0)

        emotion_data["trend_data"].append({"time": timestamp, "value": confidence})
        if len(emotion_data["trend_data"]) > 20:
            emotion_data["trend_data"].pop(0)

    return frame

def generate_frames():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)

    while True:
        success, frame = camera.read()
        if not success:
            break
        frame = detect_emotion(frame)
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

# --------------------------
# ADVANCED CHATBOT WITH CONTEXT
# --------------------------

# Store conversation history per session
conversation_history = []

def chatbot_reply(msg, emo):
    msg_lower = msg.lower()
    
    # Greeting detection
    if any(word in msg_lower for word in ["hi", "hello", "hey", "hola"]):
        greetings = {
            "Happy": "Hi! I can see you're feeling happy today! 😊 That's wonderful! What's making you feel so good?",
            "Sad": "Hello... I notice you seem a bit sad right now. 😔 I'm here to listen. What's on your mind?",
            "Angry": "Hey there. I can sense some frustration in your expression. 😤 Want to talk about what's bothering you?",
            "Fear": "Hi. I can see you might be feeling anxious or worried. 😟 Take a deep breath. What's making you feel this way?",
            "Surprise": "Hello! You look surprised! 😮 Did something unexpected just happen?",
            "Disgust": "Hi. I notice you seem uncomfortable about something. 😕 Want to share what's bothering you?",
            "Neutral": "Hello! You seem calm and relaxed. 😊 How can I assist you today?"
        }
        return greetings.get(emo, "Hi there! How are you feeling?")
    
    # Exam-related responses
    if any(word in msg_lower for word in ["exam", "test", "paper", "wrote", "studied"]):
        # Check for negative indicators first
        if any(word in msg_lower for word in ["didn't", "not", "bad", "poor", "fail", "failed", "terrible", "horrible", "worst", "bombed", "disaster"]):
            return "I understand exam stress can be really tough. 😔 But remember, one exam doesn't define you or your abilities. What matters is learning from it. You're capable of so much more! Want to talk about what happened or discuss strategies for next time?"
        # If emotion is negative (Fear, Sad, Angry), assume exam didn't go well
        elif emo in ["Fear", "Sad", "Angry", "Disgust"]:
            return "I can sense you're worried about your exam. 😟 It's natural to feel anxious, but remember - you're more prepared than you think! Even if it didn't go as planned, this is just one step in your journey. Want to talk about it?"
        elif "well" in msg_lower or "good" in msg_lower or "great" in msg_lower or "excellent" in msg_lower or "amazing" in msg_lower:
            return "That's fantastic! 🎉 Your hard work paid off! It's always rewarding when preparation meets success. You should be proud of yourself! Are you celebrating?"
        else:
            return "How did your exam go? I hope your preparation helped you perform well! Remember, you've put in the effort, and that's what counts."
    
    # Project/work related
    if any(word in msg_lower for word in ["project", "work", "assignment", "coding", "programming"]):
        if emo == "Happy":
            return "Great to see you happy about your project! 💻 What feature are you working on? Your enthusiasm will definitely lead to great results!"
        elif emo == "Angry" or emo == "Sad":
            return "Project challenges can be frustrating, I know. 🛠️ But every bug you fix makes you stronger as a developer. Need help breaking down the problem?"
        else:
            return "Projects can be exciting! What are you building? I'd love to hear about it!"
    
    # Stress/anxiety related
    if any(word in msg_lower for word in ["stress", "anxious", "worried", "nervous", "tired"]):
        return "I can understand that feeling. 🧘 Remember to take breaks and breathe. Your mental health is important. Try: 1) Take a 5-minute walk, 2) Listen to calming music, 3) Talk to someone you trust. You've got this!"
    
    # Job/career related
    if any(word in msg_lower for word in ["job", "placement", "interview", "career", "company", "lpa"]):
        if emo == "Happy":
            return "Your positive energy will definitely help in your career journey! 🚀 Keep preparing, stay confident, and opportunities will come. What role are you targeting?"
        else:
            return "The job search can be challenging, but your skills and determination will open doors. 💼 Keep improving, keep applying, and stay positive. Every 'no' brings you closer to a 'yes'!"
    
    # Personal achievement
    if any(word in msg_lower for word in ["achieved", "won", "selected", "got", "success"]):
        return "Congratulations! 🎊 That's amazing! Your hard work is paying off! Moments like these make all the effort worthwhile. You should celebrate this achievement!"
    
    # Feeling down
    if any(word in msg_lower for word in ["sad", "down", "depressed", "upset", "disappointed"]):
        return "I'm sorry you're feeling this way. 😔 Remember, tough times don't last, but tough people do. Want to talk about it? Sometimes sharing helps lighten the burden."
    
    # Thanks/appreciation
    if any(word in msg_lower for word in ["thank", "thanks", "appreciate"]):
        return "You're very welcome! 😊 I'm here to help and support you. Feel free to talk anytime you need!"
    
    # Story request
    if "story" in msg_lower:
        return "Here's one: A student once built an emotion detection system for their final project. Despite countless bugs and late nights, they persisted. On demo day, it worked flawlessly. The panel was so impressed, they got recruited on the spot! The moral? Never give up on your vision. Your persistence today is building your success tomorrow. 🌟"
    
    # Joke request
    if "joke" in msg_lower:
        jokes = [
            "Why did the AI go to therapy? Because it had too many unresolved dependencies! 😄",
            "How does a programmer fix their emotions? They debug their feelings! 🐛",
            "Why was the neural network always happy? Because it had positive reinforcement! 😊"
        ]
        import random
        return random.choice(jokes)
    
    # Help request
    if "help" in msg_lower or "suggest" in msg_lower:
        return f"I'm here to help! Based on your current emotion ({emo}), I can suggest activities, music, or just chat. What would you like to talk about?"
    
    # Motivation request
    if any(word in msg_lower for word in ["motivate", "inspiration", "encourage"]):
        return "Here's some motivation: You're stronger than you think! Every challenge you face is preparing you for something greater. Your final year project, your goals, your dreams - they're all within reach. Keep pushing forward! 💪✨"
    
    # Context-aware response based on last bot message
    if conversation_history:
        last_bot = conversation_history[-1] if len(conversation_history) > 0 else ""
        
        # If bot asked about reason for happiness and user replies
        if "reason" in last_bot.lower() and emo == "Happy":
            if "exam" in msg_lower:
                return "That's wonderful! 🎉 Your hard work in preparing for exams has paid off! Success tastes sweeter when you've earned it. This positive momentum will carry you forward. Keep it up!"
            else:
                return "That's great to hear! 😊 Your positive energy is contagious! Whatever is bringing you joy, cherish these moments. They fuel your motivation for bigger achievements ahead!"
    
    # Emotion-specific fallback responses
    emotion_responses = {
        "Happy": "I love your positive energy! Keep that smile going! What else is on your mind? 😊",
        "Sad": "I'm here for you. Would you like to talk about what's bothering you, or would you prefer some uplifting suggestions? 🤗",
        "Angry": "I understand you're upset. Take a moment, breathe deeply. Want to talk it through or need some calming activities? 😌",
        "Fear": "It's okay to feel worried sometimes. Remember, you're stronger than your fears. Want some grounding exercises? 🧘",
        "Surprise": "That's quite a reaction! Want to share what surprised you? 😮",
        "Disgust": "Something doesn't seem right. Want to talk about it or change your mood with some activities? 🤔",
        "Neutral": "You seem calm and composed. How can I make your day better? 😊"
    }
    
    return emotion_responses.get(emo, "Tell me more about what's on your mind. I'm here to listen and help! 💬")

@app.route("/chatbot", methods=["POST"])
def chatbot():
    user_msg = request.json.get("message", "")
    
    # Get emotion from frontend (real-time) or fallback to stored emotion
    emo = request.json.get("current_emotion", emotion_data["current_emotion"])
    confidence = request.json.get("confidence", emotion_data["confidence"])
    
    # If detection not started → block replies
    if confidence == 0:
        return jsonify({"bot_reply": "Please start the detection first! I need to see your emotions to give you personalized responses. Click 'Start Detection' above. 📹"})
    
    # Generate reply
    reply = chatbot_reply(user_msg, emo)
    
    # Store conversation history
    conversation_history.append(reply)
    if len(conversation_history) > 10:  # Keep last 10 exchanges
        conversation_history.pop(0)
    
    return jsonify({"bot_reply": reply})

# --------------------------
# MUSIC API
# --------------------------
@app.route("/music")
def music():
    emo = emotion_data["current_emotion"]

    music_map = {
        "Happy": [
            {"name": "Good Vibes", "url": "https://open.spotify.com/track/7gHs73wELdeycvS48JfIos"},
            {"name": "Feel The Beat", "url": "https://open.spotify.com/track/5fwSHlTEWpluwOM0Sxnh5k"},
            {"name": "Bright Days", "url": "https://open.spotify.com/track/2X485T9Z5Ly0xyaghN73ed"}
        ],
        "Sad": [
            {"name": "Hopeful Sky", "url": "https://open.spotify.com/track/1bDbXMyjaUIooNwFE9wn0N"},
            {"name": "Soft Breeze", "url": "https://open.spotify.com/track/6KUioIQRl72tLy7vv9UIpP"},
            {"name": "Warm Evening", "url": "https://open.spotify.com/track/0u2P5u6lvoDfwTYjAADbn4"}
        ],
        "Angry": [
            {"name": "Calm Down", "url": "https://open.spotify.com/track/4xhswjghQO9Vf0w8QO2TA3"},
            {"name": "Relax Zone", "url": "https://open.spotify.com/track/3VdT22G9L1i9Wgeu7O6a0H"},
            {"name": "Peaceful Mind", "url": "https://open.spotify.com/track/0H3h2HhGdq6Vxh0SWSQBCv"}
        ],
        "Fear": [
            {"name": "Safe Space", "url": "https://open.spotify.com/track/0RiRZpuVRbi7oqRdSMwhQY"},
            {"name": "Quiet Nights", "url": "https://open.spotify.com/track/1KGi9sZVMeszgZOWivFpxs"},
            {"name": "Breeze Walk", "url": "https://open.spotify.com/track/3KkXRkHbMCARz0aVfEt68P"}
        ],
        "Surprise": [
            {"name": "Unexpected Joy", "url": "https://open.spotify.com/track/6f3Slt0GbA2bPZlz0aIFXN"},
            {"name": "New Journey", "url": "https://open.spotify.com/track/4cG7HUWYHBV6R6tHn1gxrl"},
            {"name": "Bright Start", "url": "https://open.spotify.com/track/2BgEsaKNfHUdlh97KmvFyo"}
        ],
        "Disgust": [
            {"name": "Fresh Air", "url": "https://open.spotify.com/track/3a1lNhkSLSkpJE4MSHpDu9"},
            {"name": "Clean Slate", "url": "https://open.spotify.com/track/5ChkMS8OtdzJeqyybCc9R5"},
            {"name": "New Mood", "url": "https://open.spotify.com/track/1rfofaqEpACxVEHIZBJe6W"}
        ],
        "Neutral": [
            {"name": "Soft Focus", "url": "https://open.spotify.com/track/0tQ6lBmEfCxxWHXG0PvzV4"},
            {"name": "Chill Zone", "url": "https://open.spotify.com/track/2xLMifQCjDGFmkHkpNLD9h"},
            {"name": "Calm Flow", "url": "https://open.spotify.com/track/7BKLCZ1jbUBVqRi2FVlTVw"}
        ]
    }

    return jsonify({"recommendations": music_map[emo]})


# --------------------------
# ACTIVITIES API
# --------------------------
@app.route("/activities")
def activities():
    emo = emotion_data["current_emotion"]

    activity_map = {
        "Happy": [
            {"name": "Go for a walk", "description": "Enjoy your positive energy outdoors", "icon": "🚶"},
            {"name": "Call a friend", "description": "Share the happiness", "icon": "📞"},
            {"name": "Start a fun playlist", "description": "Keep the vibe high", "icon": "🎵"}
        ],
        "Sad": [
            {"name": "Listen to calming music", "description": "Helps relax your mind", "icon": "🎧"},
            {"name": "Write your thoughts", "description": "Express how you feel", "icon": "✍️"},
            {"name": "Drink warm tea", "description": "Soothes the mood", "icon": "☕"}
        ],
        "Angry": [
            {"name": "Deep breaths", "description": "Reduces tension", "icon": "🧘"},
            {"name": "Short walk", "description": "Helps cool down", "icon": "🚶"},
            {"name": "Splash water", "description": "Instant relief", "icon": "💧"}
        ],
        "Fear": [
            {"name": "Look around", "description": "Ground yourself", "icon": "👀"},
            {"name": "Slow breathing", "description": "Reduces anxiety", "icon": "🌬️"},
            {"name": "Sit comfortably", "description": "Relax your muscles", "icon": "🪑"}
        ],
        "Surprise": [
            {"name": "Note what surprised you", "description": "Helps process thoughts", "icon": "📝"},
            {"name": "Talk about it", "description": "Share the moment", "icon": "💬"},
            {"name": "Relax for a moment", "description": "Let your mind settle", "icon": "😌"}
        ],
        "Disgust": [
            {"name": "Fresh air", "description": "Step outside for a minute", "icon": "🌿"},
            {"name": "Drink water", "description": "Refresh yourself", "icon": "💧"},
            {"name": "Change scenery", "description": "Shift your mood", "icon": "🚪"}
        ],
        "Neutral": [
            {"name": "Listen to soft tunes", "description": "Good for calm flow", "icon": "🎵"},
            {"name": "Stretch a bit", "description": "Feel fresh", "icon": "🤸"},
            {"name": "Drink water", "description": "Stay hydrated", "icon": "💧"}
        ]
    }

    return jsonify({"activities": activity_map[emo]})

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/get_emotion_data")
def get_emotion_data():
    with data_lock:
        return jsonify(copy.deepcopy(emotion_data))

@app.route("/reset_data", methods=["POST"])
def reset_data():
    with data_lock:
        emotion_data["emotion_log"] = []
        emotion_data["trend_data"] = []
        emotion_data["current_emotion"] = "Neutral"
        emotion_data["confidence"] = 0
        emotion_data["emoji"] = "😐"
        emotion_data["eeg_status"] = {
            "brain_state": "Beta (Normal waves)",
            "eeg_emotion": "Neutral",
            "alpha": 0,
            "beta": 0,
            "theta": 0,
            "gamma": 0,
        }
    return jsonify({"message": "Data reset done"})

@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    global camera
    if camera is not None and camera.isOpened():
        camera.release()
    return jsonify({"success": True})

@atexit.register
def cleanup():
    global camera
    if camera is not None:
        camera.release()

if __name__ == "__main__":
    print("Deep Learning + EEG + Emotion-Aware Chatbot Running...")
    app.run(debug=True, host="0.0.0.0", port=5000)