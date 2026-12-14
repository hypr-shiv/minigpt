from flask import Flask, jsonify, render_template, request

from interfrence.generate import generate, stoi


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

MAX_MESSAGE_LENGTH = 500
MAX_HISTORY_MESSAGES = 8


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with a message."), 400

    message = payload.get("message")
    if not isinstance(message, str):
        return jsonify(error="Message must be text."), 400

    message = message.strip()
    if not message:
        return jsonify(error="Message cannot be empty."), 400
    if len(message) > MAX_MESSAGE_LENGTH:
        return jsonify(
            error="Messages must be 500 characters or fewer."
        ), 400

    history = payload.get("history", [])
    if not isinstance(history, list) or len(history) > MAX_HISTORY_MESSAGES:
        return jsonify(
            error="Conversation history must contain at most 8 messages."
        ), 400

    prompt_parts = []
    for turn in history:
        if (
            not isinstance(turn, dict)
            or turn.get("role") not in ("user", "assistant")
            or not isinstance(turn.get("content"), str)
            or len(turn["content"]) > MAX_MESSAGE_LENGTH
        ):
            return jsonify(error="Conversation history is invalid."), 400

        speaker = "User" if turn["role"] == "user" else "Assistant"
        prompt_parts.append("{}: {}".format(speaker, turn["content"]))

    prompt_parts.append("User: {}\nAssistant:".format(message))
    prompt = "\n".join(prompt_parts)
    if any(character not in stoi for character in prompt):
        return jsonify(
            error="That message contains characters this model cannot process."
        ), 400

    generated_text = generate(
        prompt,
        max_new_tokens=120,
        temperature=0.8,
        top_k=None,
        top_p=0.9
    )
    reply = generated_text[len(prompt):].strip()
    return jsonify(reply=reply)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
