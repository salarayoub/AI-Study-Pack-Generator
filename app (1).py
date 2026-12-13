"""
AI Study Pack Generator
A five-stage, context-aware study-pack workflow built with Streamlit and the OpenAI Responses API.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Set OPENAI_API_KEY as an environment variable, or add it to .streamlit/secrets.toml.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any

import streamlit as st
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError


# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

STAGES = [
    ("Planning", "🧭", "Build a personalized learning roadmap."),
    ("Context Generation", "📖", "Create explanations, notes and examples."),
    ("Assessment", "📝", "Generate practice questions and an answer key."),
    ("Review", "🔍", "Check alignment, coverage and likely weaknesses."),
    ("Refinement", "✨", "Resolve review findings and assemble the final pack."),
]

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
MAX_RETRIES = 2


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
      .main .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
      .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #142d4e, #315b83);
        color: white; margin-bottom: 1.2rem;
      }
      .hero h1 {color: white; margin: 0 0 .35rem 0;}
      .hero p {color: #e5edf6; margin: 0;}
      .stage-card {padding: .9rem 1rem; border: 1px solid rgba(128,128,128,.28);
        border-radius: 12px; min-height: 115px;}
      .muted {opacity: .75; font-size: .9rem;}
      div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22);
        padding: .8rem; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# AI workflow utilities
# ---------------------------------------------------------------------------

def get_api_key() -> str | None:
    """Read the key from Streamlit secrets first, then environment variables."""
    try:
        secret_key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        secret_key = None
    return secret_key or os.getenv("OPENAI_API_KEY")


def call_model(
    client: OpenAI,
    model: str,
    stage_name: str,
    instructions: str,
    context: str,
) -> str:
    """Call the model with bounded retries and actionable error messages."""
    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.responses.create(
                model=model,
                instructions=instructions,
                input=context,
            )
            result = (response.output_text or "").strip()
            if not result:
                raise RuntimeError(f"{stage_name} returned an empty response.")
            return result

        except RateLimitError as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(
                "The API rate limit was reached. Wait briefly, then run the workflow again."
            ) from exc

        except (APIConnectionError, APITimeoutError) as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(
                "Could not connect to the AI service. Check your internet connection and try again."
            ) from exc

        except APIStatusError as exc:
            status = getattr(exc, "status_code", "unknown")
            raise RuntimeError(
                f"{stage_name} failed because the AI service returned HTTP {status}. "
                "Check your API key, model access and billing."
            ) from exc

        except RuntimeError:
            raise

        except Exception as exc:
            last_error = exc
            break

    raise RuntimeError(f"{stage_name} failed: {last_error}") from last_error


def build_student_context(profile: dict[str, Any]) -> str:
    """Create the canonical student context shared by every agent."""
    fields = [
        ("Subject", profile["subject"]),
        ("Academic level", profile["level"]),
        ("Learning goal", profile["goal"]),
        ("Study period", profile["duration"]),
        ("Available study time", profile["daily_time"]),
        ("Current knowledge", profile["knowledge"]),
        ("Preferred learning style", profile["learning_style"]),
        ("Topics to cover", profile["topics"] or "Infer a sensible topic sequence from the subject and goal."),
        ("Additional instructions", profile["instructions"] or "None provided."),
        ("Source material supplied by student", profile["source_material"] or "None supplied."),
    ]
    return "\n".join(f"{label}: {value}" for label, value in fields)


def run_stage(
    client: OpenAI,
    model: str,
    stage_index: int,
    student_context: str,
    previous_outputs: dict[str, str],
) -> str:
    """Run one stage; each stage receives the profile and all earlier outputs."""
    stage_name = STAGES[stage_index][0]

    prompts = {
        "Planning": """
You are the Planning Agent in a personalized education workflow.
Create a realistic, learner-centered study plan. Identify measurable learning
objectives, prerequisite knowledge, a logical topic sequence, time allocation,
milestones, and a short list of likely misconceptions. Respect the student's
available study time and study period. Make assumptions explicit. Do not invent
facts about the learner. Use clear Markdown headings and tables where useful.
""",
        "Context Generation": """
You are the Context Generation Agent. Use the student's profile and the
approved planning roadmap to create the actual learning content. Explain each
topic at the learner's level, define key terms, provide worked examples,
analogies where useful, summaries, and common mistakes. Align content to the
roadmap. If source material was supplied, prioritize it and distinguish its
claims from general explanation. Do not fabricate citations or pretend to have
read sources that were not supplied. Use clear Markdown.
""",
        "Assessment": """
You are the Assessment Agent. Create an assessment mapped to the roadmap and
learning content. Include a balanced mix of recall, understanding and
application questions: MCQs, short-answer questions and at least one practical
or scenario-based task when suitable. Provide a separate answer key with brief
reasoning, a suggested marking rubric, and topic-to-question mapping. Ensure
there is only one best answer for each MCQ. Avoid ambiguous questions.
""",
        "Review": """
You are the Review Agent and quality auditor. Do not rewrite the study pack.
Audit the roadmap, content and assessment for: objective alignment, coverage,
level appropriateness, factual consistency, clarity, internal contradictions,
answer-key correctness, realistic workload and missing prerequisites.
Return (1) a quality score from 0-100 with a short rationale, (2) a table of
issues with severity and exact section, (3) corrections required, and
(4) items that are already strong. Be candid. If a claim cannot be verified
from supplied source material or reliable general knowledge, flag uncertainty.
""",
        "Refinement": """
You are the Refinement Agent and final editor. Use the review findings to
correct and improve the earlier outputs. Produce one complete, polished,
self-contained study pack in Markdown. Include: learner profile summary,
learning outcomes, study timetable, topic-by-topic notes, key vocabulary,
worked examples, revision checklist, assessment, answer key, marking rubric,
and a final self-study strategy. Remove duplication, fix contradictions and
make sure the pack matches the student's available time and level. Do not
claim that the material is guaranteed error-free. End with a brief note advising
the learner to verify high-stakes or syllabus-specific facts against their
official course materials.
""",
    }

    prior = "\n\n".join(
        f"===== {name.upper()} OUTPUT =====\n{content}"
        for name, content in previous_outputs.items()
    ) or "No previous stage outputs."

    context = f"""
STUDENT PROFILE (canonical context; preserve these constraints):
{student_context}

PREVIOUS WORKFLOW OUTPUTS (use these as context; do not silently discard them):
{prior}

TASK:
Complete the {stage_name} stage. Return the requested deliverable only, in
well-structured Markdown. Maintain consistency with all earlier stages.
"""
    return call_model(client, model, stage_name, prompts[stage_name], context)


def execute_workflow(
    client: OpenAI,
    model: str,
    student_context: str,
    progress_callback,
) -> dict[str, str]:
    """Execute stages in order and retain completed outputs if a later stage fails."""
    outputs: dict[str, str] = {}
    for index, (stage_name, _, _) in enumerate(STAGES):
        progress_callback(index, stage_name)
        outputs[stage_name] = run_stage(
            client=client,
            model=model,
            stage_index=index,
            student_context=student_context,
            previous_outputs=outputs.copy(),
        )
    return outputs


# ---------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
      <h1>📚 AI Study Pack Generator</h1>
      <p>A five-stage AI workflow that plans, teaches, tests, reviews and refines
      a study pack around the learner.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ AI settings")
    model_name = st.text_input(
        "OpenAI model",
        value=DEFAULT_MODEL,
        help="Must be a model available to your OpenAI API account. You can also set OPENAI_MODEL.",
    )
    st.caption("Your API key is read from Streamlit Secrets or OPENAI_API_KEY.")
    st.divider()
    st.markdown("**Workflow stages**")
    for name, emoji, description in STAGES:
        st.markdown(f"{emoji} **{name}**")
        st.caption(description)

api_key = get_api_key()
if not api_key:
    st.warning(
        "Add your OpenAI API key before generating a study pack. "
        "For local use, set OPENAI_API_KEY or create `.streamlit/secrets.toml`. "
        "For Streamlit Cloud, add OPENAI_API_KEY in the app's Secrets settings."
    )

st.subheader("1. Tell us about the learner")
with st.form("student_profile_form"):
    col1, col2 = st.columns(2)
    with col1:
        student_name = st.text_input("Student name (optional)")
        subject = st.text_input("Subject or course", placeholder="e.g. Biology, Contract Law, Python")
        level = st.selectbox(
            "Academic level",
            ["Middle school", "High school", "Undergraduate", "Postgraduate", "Professional", "Beginner / self-study"],
        )
        goal = st.text_area(
            "What should the learner be able to do?",
            placeholder="e.g. Understand cell division and confidently answer exam questions.",
            height=95,
        )
        duration = st.selectbox(
            "Study period",
            ["1 week", "2 weeks", "3 weeks", "4 weeks", "6 weeks", "8 weeks", "12 weeks"],
        )
    with col2:
        daily_time = st.selectbox(
            "Available study time",
            ["30 minutes per day", "1 hour per day", "1.5 hours per day", "2 hours per day", "3+ hours per day", "Weekends only"],
        )
        knowledge = st.selectbox(
            "Current knowledge",
            ["Complete beginner", "Basic understanding", "Intermediate", "Advanced", "Preparing for revision"],
        )
        learning_style = st.multiselect(
            "Preferred learning approaches",
            ["Simple explanations", "Worked examples", "Visual descriptions", "Real-world applications",
             "Flashcards", "Practice questions", "Step-by-step lessons", "Case studies"],
            default=["Simple explanations", "Worked examples", "Practice questions"],
        )
        topics = st.text_area(
            "Specific topics or syllabus (optional)",
            placeholder="Enter topics separated by commas, or paste a syllabus outline.",
            height=95,
        )

    source_material = st.text_area(
        "Reference material (optional)",
        placeholder="Paste notes, syllabus extracts, textbook passages or other material to guide the study pack.",
        height=120,
    )
    instructions = st.text_area(
        "Additional instructions (optional)",
        placeholder="e.g. Focus on the final exam, use British English, include practical examples.",
        height=75,
    )
    submitted = st.form_submit_button(
        "🚀 Generate personalized study pack",
        type="primary",
        use_container_width=True,
        disabled=not bool(api_key),
    )

if submitted:
    if not subject.strip() or not goal.strip():
        st.error("Please enter a subject and a learning goal.")
    elif not model_name.strip():
        st.error("Please enter an OpenAI model name.")
    else:
        profile = {
            "student_name": student_name.strip(),
            "subject": subject.strip(),
            "level": level,
            "goal": goal.strip(),
            "duration": duration,
            "daily_time": daily_time,
            "knowledge": knowledge,
            "learning_style": ", ".join(learning_style) if learning_style else "No preference specified",
            "topics": topics.strip(),
            "source_material": source_material.strip(),
            "instructions": instructions.strip(),
        }
        canonical_context = build_student_context(profile)
        st.session_state["student_profile_data"] = profile
        st.session_state["student_context"] = canonical_context
        st.session_state["workflow_outputs"] = {}
        st.session_state["workflow_error"] = None

        client = OpenAI(api_key=api_key)
        st.subheader("2. AI workflow execution")
        progress = st.progress(0, text="Preparing workflow...")
        status = st.empty()
        stage_area = st.container()

        try:
            outputs: dict[str, str] = {}
            for index, (stage_name, emoji, description) in enumerate(STAGES):
                status.info(f"{emoji} Running stage {index + 1}/5: {stage_name} — {description}")
                with stage_area.expander(f"{emoji} {stage_name}", expanded=True):
                    placeholder = st.empty()
                    placeholder.caption("Agent is working...")

                    try:
                        result = run_stage(
                            client=client,
                            model=model_name.strip(),
                            stage_index=index,
                            student_context=canonical_context,
                            previous_outputs=outputs.copy(),
                        )
                        outputs[stage_name] = result
                        st.session_state["workflow_outputs"] = outputs.copy()
                        placeholder.markdown(result)
                        st.success(f"{stage_name} completed.")
                    except Exception as stage_error:
                        st.session_state["workflow_error"] = str(stage_error)
                        placeholder.error(f"Stage failed: {stage_error}")
                        st.error(
                            "The workflow stopped safely. Outputs from completed stages "
                            "have been preserved in this session. Fix the issue and run again."
                        )
                        raise

                progress.progress((index + 1) / len(STAGES), text=f"{stage_name} completed")

            status.success("All five stages completed. Your study pack is ready.")
            st.session_state["workflow_complete"] = True
            st.session_state["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        except Exception:
            st.session_state["workflow_complete"] = False


# ---------------------------------------------------------------------------
# Results and downloads (persist across Streamlit reruns within the session)
# ---------------------------------------------------------------------------

outputs = st.session_state.get("workflow_outputs", {})
if outputs:
    st.divider()
    st.subheader("3. Workflow results")
    completed_count = len(outputs)
    st.metric("Stages completed", f"{completed_count} / 5")

    if "Review" in outputs:
        with st.expander("Quality review report", expanded=False):
            st.markdown(outputs["Review"])

    if "Refinement" in outputs:
        final_pack = outputs["Refinement"]
        st.subheader("🎓 Final personalized study pack")
        st.markdown(final_pack)

        safe_subject = "".join(
            char.lower() if char.isalnum() else "-"
            for char in st.session_state.get("student_profile_data", {}).get("subject", "study-pack")
        ).strip("-") or "study-pack"
        filename = f"{safe_subject}-study-pack.md"

        st.download_button(
            "⬇️ Download final study pack (Markdown)",
            data=final_pack.encode("utf-8"),
            file_name=filename,
            mime="text/markdown",
            type="primary",
            use_container_width=True,
        )
        st.download_button(
            "⬇️ Download final study pack (TXT)",
            data=final_pack.encode("utf-8"),
            file_name=f"{safe_subject}-study-pack.txt",
            mime="text/plain",
            use_container_width=True,
        )

        with st.expander("View individual agent outputs"):
            for stage_name, _, _ in STAGES:
                if stage_name in outputs and stage_name != "Refinement":
                    st.markdown(f"### {stage_name}")
                    st.markdown(outputs[stage_name])
    else:
        st.info(
            "A partial workflow result is available. Completed stages are shown above. "
            "The final study pack appears after the Refinement stage succeeds."
        )

st.divider()
st.caption(
    "Note: AI-generated educational content can contain errors. Review the pack against "
    "official syllabi, textbooks and instructor guidance before relying on it for examinations."
)
