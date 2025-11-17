# 🐨 TaskSimplifier – Multi-Agent AI Task Planner

**TaskSimplifier** is a lightweight multi-agent AI system that converts any user task into a structured, prioritized, and actionable plan.  
It uses a step-by-step agent pipeline implemented inside a simple Gradio application.

This project demonstrates a practical capstone-style multi-agent workflow, deployed using **Hugging Face Spaces**.

---

## 🚀 Features

- **Understanding Agent** – interprets user task & context  
- **Priority Agent** – assigns urgency score  
- **Task Decomposer** – breaks tasks into smaller actionable steps  
- **Scheduling Agent** – estimates durations  
- **Category Agent** – auto-classifies task type  
- **Formatter Agent** – produces clean JSON output  
- **Agent Trace** – shows which agent executed each step  
- Gradio-based UI for quick testing  

---

## 📦 Tech Stack

- Python  
- Gradio  
- Custom Multi-Agent Logic  
- Hugging Face Spaces (deployment)

---

## 🧪 Example Output

```json
{
  "title": "Plan Hyderabad 2-Day Event Trip",
  "description": "Arrange travel, accommodation, and logistics for a 2-day event in Hyderabad.",
  "priority_score": 15,
  "priority_label": "Low",
  "steps": [
    "Book travel (flights/trains) to and from Hyderabad.",
    "Reserve accommodation near the event venue.",
    "Outline event schedule, local transport, and logistics."
  ],
  "estimated_durations": [120, 90, 180],
  "category": "admin",
  "_trace": [
    { "agent": "understanding", "timestamp": "..." },
    { "agent": "optimizer", "timestamp": "..." },
    { "agent": "priority", "timestamp": "..." },
    { "agent": "scheduling", "timestamp": "..." },
    { "agent": "category", "timestamp": "..." },
    { "agent": "formatter", "timestamp": "..." }
  ],
  "_eval": {
    "score": 100,
    "issues": []
  }
}
```

---

## 📁 Project Structure

```
/
│── app.py             # Gradio app + entire agent workflow
│── requirements.txt   # Python dependencies
│── README.md          # GitHub documentation
```

---

## 🛠 Installation (Local)

```bash
git clone https://github.com/rktechedge/TaskSimplifier.git
cd TaskSimplifier
pip install -r requirements.txt
```

---

## ▶️ Run Locally

```bash
python app.py
```

Open browser:

```
http://localhost:7860
```

---

## 🌐 Live Demo

👉 [https://huggingface.co/spaces/<your-space-name>](https://huggingface.co/spaces/rktechedge/TaskSimplifier)

---

## 🔒 Security Notes

- Do **NOT** commit API keys  
- Use HF Secrets for sensitive values  

---

## ⭐ Support

- ⭐ Star the repo  
- 🍴 Fork and explore  
- 🐨 Share feedback  

---

## 📄 License

MIT License
