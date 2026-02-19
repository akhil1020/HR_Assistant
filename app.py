from flask import Flask, render_template, request, jsonify
from main import answer_question  # Import your GPT function

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question", "")
    if not question.strip():
        return jsonify({"answer": "Please ask a valid question."})
    
    answer = answer_question(question)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug=True)