# CodeMentor AI 🤖

### Your AI-Powered Programming Learning Assistant

CodeMentor AI is an AI-powered programming assistant designed to help students understand programming concepts, debug code, practice Data Structures and Algorithms (DSA), and improve their problem-solving skills.

Powered by Google's Gemini API, CodeMentor AI provides interactive, context-aware programming assistance through a simple and user-friendly interface.

## 🚀 Features

- **Code Debugging:** Identify errors, understand their causes, and get corrected code with explanations.
- **DSA & LeetCode Assistance:** Get help understanding algorithmic problems, developing solutions, and improving problem-solving approaches.
- **Concept Explanations:** Understand programming concepts through clear explanations and examples.
- **Complexity Analysis:** Understand the time and space complexity of your code.
- **Multi-language Support:** Supports C, C++, Java, Python, JavaScript, and SQL.
- **Chat History:** Access previous conversations and continue learning.
- **Usage Tracking:** Monitor API usage.
- **Fallback Model Support:** Alternative Gemini model configuration for handling primary model failures.

## 🛠️ Tech Stack

| Technology        | Purpose                               |
|-------------------|---------------------------------------|
| Python            | Core programming language             |
| Streamlit         | User interface                        |
| Google Gemini API | AI-powered responses                  |
| Google Gen AI SDK | Gemini API integration                |
| JSON              | Local chat history and usage tracking |

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nikijey031-oss/CodeMentor-AI.git
```

### 2. Navigate to the project directory

```bash
cd CodeMentor-AI
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your Gemini API key

Create a `.env` file in the project root directory.

```env
GEMINI_API_KEY=AQ.Ab8RN6LHtuDtIeRhIVc0tfXtrpua46bzSEV3JDcEVxRBsraMpw
```

Get your API key from:

https://aistudio.google.com/apikey

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔐 Environment Variables

| Variable       | Description           |
|----------------|-----------------------|
| GEMINI_API_KEY | Google Gemini API key |

Never commit your API key or `.env` file to GitHub.

## 🌐 Deployment

The application can be deployed using Streamlit Community Cloud.

1. Connect your GitHub repository.
2. Select the `main` branch.
3. Set the application entry point to `app.py`.
4. Add `GEMINI_API_KEY` under App Settings → Secrets.
5. Deploy the application.

## 🎯 Project Objective

The primary objective of CodeMentor AI is to make programming education more interactive and accessible by providing students with an AI-powered learning companion.

Instead of simply providing solutions, the application aims to help learners understand the logic, reasoning, and concepts behind programming problems.

## 👩‍💻 Author

**Nikila**

B.E. Computer Science and Engineering

[GitHub](https://github.com/nikijey031-oss)

---

⭐ If you find this project interesting, consider giving the repository a star!
