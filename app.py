import streamlit as st
import os
import smtplib
import secrets
import time
from datetime import datetime, timedelta
from email.message import EmailMessage

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv(*args, **kwargs):
        return False
from google import genai

from database import (
    register_user,
    login_user,
    get_chat_history,
    get_saved_notes,
    save_chat,
    save_note,
    email_exists,
    update_password
)

from pdf_processor import extract_text, split_text

from ai_engine import (
    create_vector_store,
    search_documents,
    generate_pdf_answer
)


# CONFIGURATION

load_dotenv()

st.set_page_config(
    page_title="AI StudyMate",
    page_icon="📚",
    layout="wide"
)

def get_config_value(name, default=None):
    """Read a setting from environment variables or Streamlit Cloud Secrets."""
    value = os.getenv(name)
    if value:
        return value

    try:
        return st.secrets.get(name, default)
    except (FileNotFoundError, KeyError):
        return default


api_key = get_config_value("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key is not configured.")
    st.info("Add GEMINI_API_KEY to your local .env file or Streamlit Cloud Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"
BACKUP_MODEL = os.getenv("GEMINI_BACKUP_MODEL", "gemini-3.8-flash")


class FriendlyAIError(Exception):
    """A short, user-friendly message for temporary Gemini failures."""


def is_temporary_gemini_error(error):
    message = str(error).upper()
    temporary_markers = (
        "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
        "500", "INTERNAL", "502", "BAD GATEWAY",
        "504", "DEADLINE_EXCEEDED", "TIMEOUT",
    )
    return any(marker in message for marker in temporary_markers)


def build_chat_prompt(messages):
    """Build a short conversation context so follow-up questions make sense."""
    recent_messages = messages[-12:]
    transcript = []
    for item in recent_messages:
        speaker = "Student" if item.get("role") == "user" else "AI StudyMate"
        transcript.append(f"{speaker}: {item.get('content', '')}")

    return (
        "You are AI StudyMate, a helpful study assistant. Answer clearly in simple English. "
        "Use the conversation below to understand follow-up questions. If the student says "
        "'explain more', 'give an example', or similar, refer to the earlier topic. "
        "Do not claim to remember information that is not in this conversation.\n\n"
        + "\n\n".join(transcript)
        + "\n\nAI StudyMate:"
    )


def generate_ai_content(prompt):
    """Retry temporary overloads, then try a second supported model."""
    last_error = None

    # Two attempts on the primary model, with a short exponential delay.
    for attempt in range(2):
        try:
            return client.models.generate_content(model=MODEL, contents=prompt)
        except Exception as error:
            last_error = error
            if not is_temporary_gemini_error(error):
                raise
            if attempt == 0:
                time.sleep(1)

    # If the primary model is still overloaded, try the backup once.
    if BACKUP_MODEL and BACKUP_MODEL != MODEL:
        try:
            return client.models.generate_content(model=BACKUP_MODEL, contents=prompt)
        except Exception as backup_error:
            if not is_temporary_gemini_error(backup_error):
                raise FriendlyAIError(
                    "Gemini is temporarily unavailable. Please try again in a little while."
                ) from backup_error
            last_error = backup_error

    raise FriendlyAIError(
        "Gemini is receiving too many requests right now. Please wait a minute and try again."
    ) from last_error


# CUSTOM DESIGN

st.markdown("""
<style>
/* App canvas and readable default typography */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: #F4F7FB !important;
    color: #172B4D !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp label, .stApp [data-testid="stCaptionContainer"] {
    color: #172B4D;
}
.main-title { font-size: 38px; font-weight: 800; color: #172B4D !important; }
.subtitle { color: #64748B !important; font-size: 16px; }

/* Sidebar */
[data-testid="stSidebar"] { background: #101B35 !important; }
[data-testid="stSidebar"] * { color: #FFFFFF !important; }

/* Welcome banner */
.hero {
    background: linear-gradient(120deg, #172B4D, #2864C5);
    padding: 35px; border-radius: 18px; margin-bottom: 25px;
}
.hero h1 { color: #FFFFFF !important; font-size: 32px; }
.hero p { color: #E0EAFF !important; font-size: 16px; }


/* Dashboard polish */
.dashboard-topline {
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 4px;
}
.dashboard-kicker {
    color: #64748B !important; font-size: 12px; font-weight: 700;
    letter-spacing: 1.2px; text-transform: uppercase;
}
.dashboard-hero {
    background: linear-gradient(115deg, #14284B 0%, #2458A6 58%, #3678D8 100%);
    border-radius: 20px; padding: 30px 34px; margin: 18px 0 22px;
    box-shadow: 0 12px 28px rgba(23, 43, 77, .12);
}
.dashboard-hero h2 { color: #FFFFFF !important; margin: 0 0 8px; font-size: 28px; }
.dashboard-hero p { color: #E7F0FF !important; margin: 0; font-size: 15px; }
.dashboard-stat {
    background: #FFFFFF; border: 1px solid #E3EAF4; border-radius: 16px;
    padding: 20px 22px; min-height: 132px;
    box-shadow: 0 5px 16px rgba(23, 43, 77, .045);
}
.dashboard-stat .label { color: #64748B !important; font-size: 12px; font-weight: 700; letter-spacing: .6px; }
.dashboard-stat .value { color: #172B4D !important; font-size: 29px; font-weight: 800; margin: 8px 0 2px; }
.dashboard-stat .hint { color: #64748B !important; font-size: 12px; }
.dashboard-section-title { color: #172B4D !important; font-size: 21px; font-weight: 750; margin: 24px 0 12px; }
.dashboard-action {
    background: #FFFFFF; border: 1px solid #E3EAF4; border-radius: 16px;
    padding: 20px; min-height: 136px; margin-bottom: 8px;
    box-shadow: 0 5px 16px rgba(23, 43, 77, .04);
}
.dashboard-action h3 { color: #172B4D !important; font-size: 18px; margin: 0 0 8px; }
.dashboard-action p { color: #64748B !important; font-size: 13px; margin: 0; }

/* Dashboard cards */
.stat-card, .feature-card {
    background: #FFFFFF; padding: 23px; border-radius: 15px;
    border: 1px solid #E2E8F0; margin-bottom: 12px;
}
.stat-card h2, .feature-card h3 { color: #172B4D !important; }
.stat-card p, .feature-card p { color: #64748B !important; }

/* Streamlit/BaseWeb inputs: force the OUTER wrapper and actual input to white */
div[data-testid="stTextInput"] div[data-baseweb="input"],
div[data-testid="stTextInput"] div[data-baseweb="base-input"],
div[data-testid="stNumberInput"] div[data-baseweb="input"],
div[data-testid="stTextArea"] div[data-baseweb="textarea"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px !important;
    box-shadow: none !important;
}
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
    caret-color: #172B4D !important;
    border: 0 !important;
}
div[data-testid="stTextInput"] input::placeholder,
div[data-testid="stTextArea"] textarea::placeholder {
    color: #94A3B8 !important; opacity: 1 !important;
    -webkit-text-fill-color: #94A3B8 !important;
}
div[data-testid="stTextInput"] input:-webkit-autofill,
div[data-testid="stTextInput"] input:-webkit-autofill:hover,
div[data-testid="stTextInput"] input:-webkit-autofill:focus {
    -webkit-text-fill-color: #172B4D !important;
    box-shadow: 0 0 0 1000px #FFFFFF inset !important;
}
div[data-testid="stTextInput"] label, div[data-testid="stTextArea"] label {
    color: #172B4D !important; font-weight: 600 !important;
}

/* Buttons */
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    background: #2864C5 !important; color: #FFFFFF !important;
    border: 0 !important; border-radius: 9px !important;
    font-weight: 600 !important;
}
div.stButton > button p, div[data-testid="stFormSubmitButton"] > button p {
    color: #FFFFFF !important;
}
div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background: #174A9B !important; color: #FFFFFF !important;
}
hr { border-color: #E2E8F0 !important; }


/* ChatGPT-style AI chat */
[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    border: 1px solid #E3EAF4 !important;
    border-radius: 16px !important;
    padding: 14px 18px !important;
    margin: 12px 0 !important;
    box-shadow: 0 4px 14px rgba(23, 43, 77, .035) !important;
}
[data-testid="stChatInput"] textarea {
    background: #FFFFFF !important;
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
}
[data-testid="stChatInput"] {
    border-color: #CBD5E1 !important;
}
.chat-welcome {
    background: linear-gradient(120deg, #14284B, #2864C5);
    padding: 25px 28px; border-radius: 18px; margin: 12px 0 20px;
}
.chat-welcome h2 { color: #FFFFFF !important; margin: 0 0 6px; }
.chat-welcome p { color: #E7F0FF !important; margin: 0; }

</style>
""", unsafe_allow_html=True)


# SESSION STATE

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_name" not in st.session_state:
    st.session_state.user_name = ""
if "user_email" not in st.session_state:
    st.session_state.user_email = ""
if "show_reset" not in st.session_state:
    st.session_state.show_reset = False
if "ai_messages" not in st.session_state:
    st.session_state.ai_messages = []
if "ai_chat_owner" not in st.session_state:
    st.session_state.ai_chat_owner = ""


def send_reset_otp(recipient_email, otp):
    """Send a password-reset code using SMTP settings stored in .env."""
    host = get_config_value("SMTP_HOST")
    port = int(get_config_value("SMTP_PORT", "587"))
    username = get_config_value("SMTP_USER")
    smtp_password = get_config_value("SMTP_PASSWORD")
    sender = get_config_value("SMTP_FROM", username or "")

    if not all([host, username, smtp_password, sender]):
        raise RuntimeError(
            "Email sending is not configured. Add SMTP_HOST, SMTP_PORT, "
            "SMTP_USER, SMTP_PASSWORD and SMTP_FROM to your .env file."
        )

    message = EmailMessage()
    message["Subject"] = "AI StudyMate password reset code"
    message["From"] = sender
    message["To"] = recipient_email
    message.set_content(
        f"Your AI StudyMate password reset code is: {otp}\n\n"
        "This code expires in 10 minutes. If you did not request this, "
        "you can ignore this email."
    )

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=20) as server:
            server.login(username, smtp_password)
            server.send_message(message)
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.starttls()
            server.login(username, smtp_password)
            server.send_message(message)


# LOGIN AND SIGNUP

if not st.session_state.logged_in:
    st.title("📚 AI StudyMate")
    st.markdown(
        "<p class='subtitle'>Your Personal AI Learning Assistant</p>",
        unsafe_allow_html=True
    )
    st.divider()

    left, right = st.columns([1, 1])

    with left:
        st.markdown("""
        <div class="hero">
            <h1>Learn Smarter with AI 🚀</h1>
            <p>Upload your study materials, generate notes, prepare for exams
            and learn with your personal AI assistant.</p>
        </div>
        """, unsafe_allow_html=True)
        st.write("### What you can do")
        st.write("📄 Chat with your study PDFs")
        st.write("🧠 Generate intelligent study notes")
        st.write("📝 Prepare exam answers")
        st.write("🎯 Practice AI-generated quizzes")

    with right:
        if st.session_state.show_reset:
            st.subheader("Reset Your Password")
            st.caption("We will email a one-time code to your registered address.")
            reset_email = st.text_input("Registered Email Address", key="reset_email").strip().lower()

            if st.button("Send verification code", use_container_width=True):
                if not reset_email or "@" not in reset_email or "." not in reset_email:
                    st.warning("Enter a valid email address.")
                elif not email_exists(reset_email):
                    st.error("We couldn't find an account with that email address.")
                else:
                    otp = f"{secrets.randbelow(1_000_000):06d}"
                    try:
                        send_reset_otp(reset_email, otp)
                        st.session_state.reset_otp = otp
                        st.session_state.reset_otp_email = reset_email
                        st.session_state.reset_otp_expires = datetime.now() + timedelta(minutes=10)
                        st.success("Verification code sent. Check your email.")
                    except Exception as exc:
                        st.error(f"Could not send the email: {exc}")

            if "reset_otp" in st.session_state:
                st.text_input("6-digit verification code", key="entered_reset_otp", max_chars=6)
                new_password = st.text_input("New Password (minimum 8 characters)", type="password", key="new_reset_password")
                confirm_password = st.text_input("Confirm New Password", type="password", key="confirm_reset_password")

                if st.button("Update Password", use_container_width=True):
                    code_ok = secrets.compare_digest(
                        str(st.session_state.get("entered_reset_otp", "")),
                        st.session_state.reset_otp
                    )
                    not_expired = datetime.now() < st.session_state.reset_otp_expires
                    same_email = reset_email == st.session_state.reset_otp_email

                    if not (code_ok and not_expired and same_email):
                        st.error("The code is incorrect, expired, or belongs to another email. Request a new code.")
                    elif len(new_password) < 8:
                        st.warning("Password must contain at least 8 characters.")
                    elif new_password != confirm_password:
                        st.warning("The passwords do not match.")
                    else:
                        update_password(reset_email, new_password)
                        for key in ("reset_otp", "reset_otp_email", "reset_otp_expires", "entered_reset_otp", "new_reset_password", "confirm_reset_password"):
                            st.session_state.pop(key, None)
                        st.session_state.show_reset = False
                        st.success("Password updated successfully. Please log in.")
                        st.rerun()

            if st.button("Back to Login", use_container_width=True):
                st.session_state.show_reset = False
                st.rerun()

        else:
            choice = st.radio("Choose an option", ["Login", "Signup"], horizontal=True)

            if choice == "Signup":
                st.subheader("Create Your Account")
                name = st.text_input("Full Name", key="signup_name")
                signup_email = st.text_input("Email Address", key="signup_email")
                signup_password = st.text_input("Create Password", type="password", key="signup_password")

                if st.button("Create Account", use_container_width=True):
                    if not name.strip() or not signup_email.strip() or not signup_password:
                        st.warning("Please fill all fields.")
                    elif len(signup_password) < 8:
                        st.warning("Password must contain at least 8 characters.")
                    elif "@" not in signup_email or "." not in signup_email:
                        st.warning("Enter a valid email address.")
                    else:
                        success = register_user(name.strip(), signup_email.strip().lower(), signup_password)
                        if success:
                            st.success("Account created! Please login.")
                        else:
                            st.error("Email already registered.")

            else:
                st.subheader("Welcome Back!")
                login_email = st.text_input("Email Address", key="login_email")
                login_password = st.text_input("Password", type="password", key="login_password")

                if st.button("Login", use_container_width=True):
                    name = login_user(login_email.strip().lower(), login_password)
                    if name:
                        st.session_state.logged_in = True
                        st.session_state.user_name = name
                        st.session_state.user_email = login_email.strip().lower()
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")

                if st.button("Forgot Password?", use_container_width=True):
                    st.session_state.show_reset = True
                    st.rerun()

    st.stop()


# SIDEBAR

st.sidebar.markdown("# 📚 StudyMate")

st.sidebar.caption("GENERATIVE AI LEARNING PLATFORM")

st.sidebar.divider()

st.sidebar.success(
    f"Welcome, {st.session_state.user_name}!"
)

menu_pages = [
    "Dashboard",
    "AI Chat",
    "Chat with PDF",
    "AI Study Tools",
    "My Notes",
    "Chat History",
    "About"
]
requested_page = st.session_state.pop("dashboard_navigation", "Dashboard")
page_index = menu_pages.index(requested_page) if requested_page in menu_pages else 0

page = st.sidebar.radio(
    "MAIN MENU",
    menu_pages,
    index=page_index,
    key="main_menu"
)

st.sidebar.divider()

st.sidebar.caption("AI STUDYMATE")

if st.sidebar.button("Logout", use_container_width=True):

    st.session_state.logged_in = False

    st.session_state.user_name = ""

    st.session_state.user_email = ""

    st.rerun()


email = st.session_state.user_email
if st.session_state.ai_chat_owner != email:
    st.session_state.ai_messages = []
    st.session_state.ai_chat_owner = email


# DASHBOARD

if page == "Dashboard":

    st.markdown("<div class='dashboard-kicker'>Your learning overview</div>", unsafe_allow_html=True)
    st.markdown("<div class='main-title'>Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Your personal learning workspace</p>", unsafe_allow_html=True)

    chats = get_chat_history(email)
    notes = get_saved_notes(email)
    pdf_status = "Ready" if "pdf_index" in st.session_state else "Not uploaded"
    first_name = st.session_state.user_name.split()[0] if st.session_state.user_name else "Student"

    st.markdown(f"""
    <div class="dashboard-hero">
        <h2>Welcome back, {first_name}! 👋</h2>
        <p>Keep learning at your own pace. Your AI study workspace is ready when you are.</p>
    </div>
    """, unsafe_allow_html=True)

    stat1, stat2, stat3 = st.columns(3)
    with stat1:
        st.markdown(f"""
        <div class="dashboard-stat">
            <div class="label">💬 TOTAL CHATS</div>
            <div class="value">{len(chats)}</div>
            <div class="hint">Saved AI conversations</div>
        </div>
        """, unsafe_allow_html=True)
    with stat2:
        st.markdown(f"""
        <div class="dashboard-stat">
            <div class="label">📝 SAVED NOTES</div>
            <div class="value">{len(notes)}</div>
            <div class="hint">Your study notes library</div>
        </div>
        """, unsafe_allow_html=True)
    with stat3:
        st.markdown(f"""
        <div class="dashboard-stat">
            <div class="label">📄 PDF WORKSPACE</div>
            <div class="value" style="font-size:23px;">{pdf_status}</div>
            <div class="hint">{st.session_state.get("pdf_name", "Upload a PDF to get started")}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='dashboard-section-title'>🚀 Quick access</div>", unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="dashboard-action">
            <h3>🤖 AI Chat Assistant</h3>
            <p>Ask questions, understand difficult topics and get clear explanations from Gemini.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open AI Chat →", key="dashboard_chat", use_container_width=True):
            st.session_state.dashboard_navigation = "AI Chat"
            st.rerun()

        st.markdown("""
        <div class="dashboard-action">
            <h3>🧠 AI Study Tools</h3>
            <p>Turn your uploaded material into notes, exam answers and practice quizzes.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Study Tools →", key="dashboard_tools", use_container_width=True):
            st.session_state.dashboard_navigation = "AI Study Tools"
            st.rerun()

    with right:
        st.markdown("""
        <div class="dashboard-action">
            <h3>📄 Chat with PDF</h3>
            <p>Upload class notes or a textbook and ask questions based on the document.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open PDF Chat →", key="dashboard_pdf", use_container_width=True):
            st.session_state.dashboard_navigation = "Chat with PDF"
            st.rerun()

        st.markdown("""
        <div class="dashboard-action">
            <h3>📚 My Notes</h3>
            <p>Find the study notes you have generated and saved in one place.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("View My Notes →", key="dashboard_notes", use_container_width=True):
            st.session_state.dashboard_navigation = "My Notes"
            st.rerun()

    st.markdown("<div class='dashboard-section-title'>🕒 Recent activity</div>", unsafe_allow_html=True)
    if chats:
        for question, answer, date in chats[:5]:
            title = question.strip()[:90] or "Previous conversation"
            with st.expander(title):
                st.markdown(answer)
                st.caption(str(date))
    else:
        st.info("No conversations yet. Open AI Chat or upload a PDF to start your learning journey.")


# AI CHAT

elif page == "AI Chat":

    st.markdown("""
    <div class="chat-welcome">
        <h2>💬 AI Chat Assistant</h2>
        <p>Ask anything about your studies. Gemini will help explain it clearly.</p>
    </div>
    """, unsafe_allow_html=True)

    toolbar_left, toolbar_right = st.columns([5, 1])
    with toolbar_left:
        st.caption("Your current conversation")
    with toolbar_right:
        if st.button("＋ New chat", use_container_width=True, key="new_ai_chat"):
            st.session_state.ai_messages = []
            st.rerun()

    # Display messages from the current conversation.
    if not st.session_state.ai_messages:
        st.info("👋 Hi! Ask me a question to get started. For example: Explain Artificial Intelligence in simple English.")
    else:
        for message in st.session_state.ai_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # Chat input stays at the bottom, like a familiar AI chat interface.
    prompt = st.chat_input("Message AI StudyMate...")

    if prompt:
        st.session_state.ai_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("AI StudyMate is thinking..."):
                try:
                    chat_prompt = build_chat_prompt(st.session_state.ai_messages)
                    response = generate_ai_content(chat_prompt)
                    answer = response.text or "I couldn't generate an answer. Please try again."
                    st.markdown(answer)
                    st.session_state.ai_messages.append({"role": "assistant", "content": answer})
                    save_chat(email, prompt, answer)
                except Exception as e:
                    error_message = str(e) if isinstance(e, FriendlyAIError) else "Sorry, the AI service could not complete that request. Please try again shortly."
                    st.error(error_message)
                    # Keep the question visible; the user can retry it.

    # Saved conversations remain available even after starting a new chat.
    with st.expander("🕘 Recent saved conversations", expanded=False):
        saved_chats = get_chat_history(email)
        if saved_chats:
            for saved_question, saved_answer, saved_date in saved_chats[:10]:
                with st.expander(saved_question.strip()[:90] or "Previous conversation"):
                    st.markdown("**You asked**")
                    st.write(saved_question)
                    st.markdown("**AI StudyMate answered**")
                    st.markdown(saved_answer)
                    st.caption(str(saved_date))
        else:
            st.caption("Your saved conversations will appear here after you ask questions.")


# CHAT WITH PDF

elif page == "Chat with PDF":

    st.title("📄 Chat with Your PDF")

    st.caption("Upload your study materials and ask questions.")

    uploaded_file = st.file_uploader(
        "Upload your college notes PDF",
        type=["pdf"]
    )

    if uploaded_file:

        st.info(f"Selected document: {uploaded_file.name}")

        if st.button("Process PDF"):

            with st.spinner("Processing PDF..."):

                try:

                    text = extract_text(uploaded_file)

                    if not text.strip():

                        st.error("No readable text found.")

                    else:

                        chunks = split_text(text)

                        index = create_vector_store(
                            client,
                            chunks
                        )

                        st.session_state.pdf_text = text

                        st.session_state.pdf_chunks = chunks

                        st.session_state.pdf_index = index

                        st.session_state.pdf_name = uploaded_file.name

                        st.success("PDF processed successfully!")

                except Exception as e:
                    st.error(str(e))

    if "pdf_index" in st.session_state:

        st.success(
            f"PDF Ready: {st.session_state.pdf_name}"
        )

        question = st.text_input(
            "Ask something about your PDF"
        )

        if st.button("Ask AI"):

            if question.strip():

                with st.spinner("Searching your PDF..."):

                    try:

                        context = search_documents(
                            client,
                            st.session_state.pdf_index,
                            st.session_state.pdf_chunks,
                            question
                        )

                        answer = generate_pdf_answer(
                            client,
                            context,
                            question
                        )

                        st.subheader("🤖 AI Answer")

                        st.markdown(answer)

                        save_chat(email, question, answer)

                    except Exception as e:
                        st.error(str(e) if isinstance(e, FriendlyAIError) else "The AI service is temporarily unavailable. Please try again shortly.")

            else:
                st.warning("Enter a question.")


# AI STUDY TOOLS

elif page == "AI Study Tools":

    st.title("🧠 AI Study Tools")

    if "pdf_text" not in st.session_state:

        st.warning(
            "Upload and process a PDF in Chat with PDF first."
        )

    else:

        tool = st.selectbox(
            "Select Study Tool",
            [
                "Generate Notes",
                "Generate Exam Answers",
                "Generate MCQ Quiz"
            ]
        )

        if tool == "Generate Notes":

            st.subheader("📝 Automatic Notes Generator")

            title = st.text_input("Notes Title")

            if st.button("Generate Notes"):

                with st.spinner("Creating notes..."):

                    try:

                        prompt = f"""
                        Create organized study notes
                        from the following material.

                        Include:
                        - Important topics
                        - Definitions
                        - Key points
                        - Simple explanations

                        Material:
                        {st.session_state.pdf_text[:12000]}
                        """

                        response = generate_ai_content(prompt)

                        notes_content = response.text

                        st.session_state.generated_notes = notes_content

                        st.markdown(notes_content)

                    except Exception as e:
                        st.error(str(e) if isinstance(e, FriendlyAIError) else "The AI service is temporarily unavailable. Please try again shortly.")

            if "generated_notes" in st.session_state:

                if st.button("Save Notes"):

                    save_note(
                        email,
                        title.strip() or "My Study Notes",
                        st.session_state.generated_notes
                    )

                    st.success("Notes saved successfully!")

        elif tool == "Generate Exam Answers":

            st.subheader("📖 Exam Answer Generator")

            marks = st.selectbox(
                "Select Marks",
                ["2 Marks", "5 Marks", "10 Marks"]
            )

            topic = st.text_input("Enter Topic")

            if st.button("Generate Exam Answer"):

                if topic.strip():

                    with st.spinner("Preparing answer..."):

                        try:

                            context = search_documents(
                                client,
                                st.session_state.pdf_index,
                                st.session_state.pdf_chunks,
                                topic
                            )

                            prompt = f"""
                            Prepare a {marks} exam answer.

                            Topic: {topic}

                            Material:
                            {context}

                            Instructions:
                            - Use simple English.
                            - Include important points.
                            - Use headings.
                            - Explain according to marks.
                            """

                            response = generate_ai_content(prompt)

                            st.markdown(response.text)

                        except Exception as e:
                            st.error(str(e) if isinstance(e, FriendlyAIError) else "The AI service is temporarily unavailable. Please try again shortly.")

                else:
                    st.warning("Enter a topic.")

        elif tool == "Generate MCQ Quiz":

            st.subheader("🎯 MCQ Quiz Generator")

            number = st.slider(
                "Number of Questions",
                3,
                10,
                5
            )

            if st.button("Generate Quiz"):

                with st.spinner("Generating quiz..."):

                    try:

                        prompt = f"""
                        Generate {number} MCQ questions
                        from this study material.

                        Each question should have:
                        - Four options
                        - One correct answer
                        - Short explanation

                        Material:
                        {st.session_state.pdf_text[:12000]}
                        """

                        response = generate_ai_content(prompt)

                        st.markdown(response.text)

                    except Exception as e:
                        st.error(str(e) if isinstance(e, FriendlyAIError) else "The AI service is temporarily unavailable. Please try again shortly.")


# MY NOTES

elif page == "My Notes":

    st.title("📚 My Saved Notes")

    notes = get_saved_notes(email)

    if notes:

        for title, content, date in notes:

            with st.expander(title):

                st.markdown(content)

                st.caption(str(date))

    else:

        st.info("You haven't saved any notes yet.")


# CHAT HISTORY

elif page == "Chat History":

    st.title("💬 Your Chat History")

    chats = get_chat_history(email)

    if chats:

        for question, answer, date in chats:

            with st.expander(question[:100]):

                st.write("Answer:")

                st.markdown(answer)

                st.caption(str(date))

    else:

        st.info("No chat history available.")


# ABOUT

elif page == "About":

    st.title("ℹ️ About AI StudyMate")

    st.markdown("""
    ### 📚 AI StudyMate

    Your Personal Generative AI Learning Assistant.

    **Features**

    - AI Question Answering
    - PDF Upload
    - RAG-Based PDF Chat
    - Automatic Notes Generation
    - Exam Answer Generator
    - MCQ Quiz Generator
    - Student Login and Signup
    - Chat History
    - Saved Notes

    **Technologies**

    - Python
    - Streamlit
    - Google Gemini API
    - SQLite
    - FAISS
    - NumPy
    - RAG Architecture
    """)

    st.success("AI StudyMate – Learn Smarter with AI.")
