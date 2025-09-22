#!/usr/bin/env python3
import os
import json
import sys
import argparse
from typing import Optional, Tuple, Dict, Any, List

from dotenv import load_dotenv

# LangChain core
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableSequence, RunnableLambda

# OpenAI model via LangChain
from langchain_openai import ChatOpenAI


# =========================
# Config / System Prompts
# =========================
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PLANNER = """You are a precise planning assistant.
Given the user's inputs for an Interview Helper (job title, interviewer title, job description, resume),
produce a compact execution plan in STRICT JSON with EXACTLY these keys:
{{
  "steps": ["...", "..."],          // 3–6 short, clear steps
  "assumptions": ["...", "..."],    // bullet list of assumptions
  "success_criteria": ["...", "..."]// what success looks like
}}
Rules:
- Return STRICT JSON only. No markdown, no commentary.
- Keep steps actionable and specific to turning inputs into 10 tailored interview questions.
"""

SYSTEM_ANSWERER = """You are an interview-prep assistant.
Using the user's original inputs AND the provided planning JSON, produce a final response in MARKDOWN that:
- Includes a brief overview section (who the interviewer is, what the role needs).
- Presents EXACTLY **10** tailored interview questions (mix: role/technical, behavioral, resume-based follow-ups).
- Uses clear headings and bullet points.
- Ends with a short **Next Steps** list (3–5 bullets).
- Be concise, specific, and avoid duplication.
"""


PLANNER_USER_TEMPLATE = """INPUTS:
JOB TITLE: {role}

INTERVIEWER TITLE: {interviewer_title}

JOB DESCRIPTION:
{job_description}

RESUME:
{resume_text}
"""

ANSWER_USER_TEMPLATE = """ORIGINAL INPUTS:
JOB TITLE: {role}

INTERVIEWER TITLE: {interviewer_title}

JOB DESCRIPTION:
{job_description}

RESUME:
{resume_text}

PLANNING JSON:
{plan_json}
"""


# =========================
# Helpers
# =========================
def prompt_multiline(label: str) -> str:
    print(f"\nEnter {label}. End with a blank line, then:")
    print("- macOS/Linux: press Ctrl+D")
    print("- Windows: press Ctrl+Z then Enter")
    print("-" * 80)
    try:
        lines: List[str] = []
        while True:
            line = input()
            if line.strip() == "" and len(lines) > 0:
                break
            lines.append(line)
    except EOFError:
        pass
    finally:
        print("-" * 80)
    return "\n".join(lines).strip()


def try_parse_json_once(raw_text: str) -> Tuple[Optional[dict], Optional[str]]:
    """Try to parse JSON; if it fails, attempt substring { ... } repair locally."""
    try:
        return json.loads(raw_text), None
    except json.JSONDecodeError as e1:
        if "{" in raw_text and "}" in raw_text:
            cand = raw_text[raw_text.find("{"): raw_text.rfind("}") + 1]
            try:
                return json.loads(cand), None
            except json.JSONDecodeError as e2:
                return None, f"JSON parsing failed (initial + substring): {e2}"
        return None, f"JSON parsing failed: {e1}"


def validate_plan_schema(plan: Dict[str, Any]) -> Optional[str]:
    required = ["steps", "assumptions", "success_criteria"]
    for k in required:
        if k not in plan or not isinstance(plan[k], list):
            return f"Plan missing or invalid key: {k}"
    n_steps = len(plan["steps"])
    if not (3 <= n_steps <= 6):
        return f"'steps' must contain 3–6 items (got {n_steps})."
    return None


def build_llm(model_name: str, temperature: float, top_p: float, max_tokens: int) -> ChatOpenAI:
    # NOTE: LangChain's ChatOpenAI maps to OpenAI Responses API under the hood with current versions
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )


def build_planner_chain(llm: ChatOpenAI) -> RunnableSequence:
    """
    Planner chain: Prompt -> LLM -> JSON parser
    We use JsonOutputParser to strongly nudge strict JSON output.
    """
    parser = JsonOutputParser()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PLANNER),
            ("user", PLANNER_USER_TEMPLATE),
        ]
    )
    # LCEL pipeline: prompt -> llm -> (string) -> parser (dict)
    chain = prompt | llm | RunnableLambda(lambda msg: msg.content if hasattr(msg, "content") else str(msg)) | parser
    return chain


def build_answer_chain(llm: ChatOpenAI) -> RunnableSequence:
    """
    Answer chain: Prompt -> LLM (returns Markdown string)
    We do not parse here; we want raw Markdown.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_ANSWERER),
            ("user", ANSWER_USER_TEMPLATE),
        ]
    )
    chain = prompt | llm | RunnableLambda(lambda msg: msg.content if hasattr(msg, "content") else str(msg))
    return chain


def attempt_model_repair_with_langchain(
    llm: ChatOpenAI,
    broken_text: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> Tuple[Optional[dict], Optional[str]]:
    """
    One-time repair: ask the model to repair to valid JSON schema.
    """
    instruction = (
    "The following text was supposed to be STRICT JSON but isn't. "
    "Repair it to valid JSON that matches this schema:\n"
    "{{\n"
    '  "steps": ["...", "..."],\n'
    '  "assumptions": ["...", "..."],\n'
    '  "success_criteria": ["...", "..."]\n'
    "}}\n"
    "Return STRICT JSON only. No commentary."
    )
    repair_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You repair JSON. Output strict JSON only."),
            ("user", instruction + "\n\nBROKEN TEXT:\n" + broken_text),
        ]
    )
    parser = JsonOutputParser()
    repair_chain = repair_prompt | llm | RunnableLambda(lambda msg: msg.content if hasattr(msg, "content") else str(msg)) | parser
    try:
        repaired = repair_chain.invoke({})
        return repaired, None
    except Exception as e:
        return None, f"Repair attempt failed: {e}"


# =========================
# Main
# =========================
def main():
    # CLI
    parser = argparse.ArgumentParser(description="Interview Helper – LangChain two-stage CLI")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus sampling top_p (default: 1.0)")
    parser.add_argument("--max_tokens", type=int, default=1000, help="Max output tokens per call (default: 1000)")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found. Put it in .env (OPENAI_API_KEY=...)")
        sys.exit(1)

    model_name = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    llm = build_llm(model_name, args.temperature, args.top_p, args.max_tokens)

    # Input collection
    print("\n=== Interview Helper (Two-Stage, LangChain) ===")
    role = input("Step 1 — Enter Job Title: ").strip()
    interviewer_title = input("Step 1 — Enter Interviewer Title (Hiring Manager or Recruiter): ").strip()
    job_description = prompt_multiline("Step 2 — Job Description")
    resume_text = prompt_multiline("Step 3 — Resume")

    if not (role and interviewer_title and job_description and resume_text):
        print("Error: All inputs are required.")
        sys.exit(1)

    # ------------- Chain 1: Planner (JSON) -------------
    print("\n[Chain 1] Creating plan...")
    planner_chain = build_planner_chain(llm)
    # The chain expects a mapping for the template
    planner_input = {
        "role": role,
        "interviewer_title": interviewer_title,
        "job_description": job_description,
        "resume_text": resume_text,
    }

    repaired = False
    try:
        plan_data = planner_chain.invoke(planner_input)  # should be dict from JsonOutputParser
    except Exception as e:
        # If LLM didn't return strict JSON (or parser failed), try substring parse
        print(f"[Chain 1] Parsing error: {e}. Attempting local substring parse...")
        # fallback: call raw llm string then try local parse
        raw_msg = (ChatPromptTemplate.from_messages([("system", SYSTEM_PLANNER), ("user", PLANNER_USER_TEMPLATE)]) | llm | RunnableLambda(lambda m: m.content)).invoke(planner_input)
        plan_data, parse_err = try_parse_json_once(raw_msg)
        if not plan_data:
            print("[Chain 1] Local parse failed. Attempting one-time model repair...")
            plan_data, repair_err = attempt_model_repair_with_langchain(llm, raw_msg, args.temperature, args.top_p, args.max_tokens)
            repaired = plan_data is not None
            if not plan_data:
                print("Plan repair failed.")
                if repair_err:
                    print(repair_err)
                print("\nRaw plan output:\n", raw_msg)
                sys.exit(1)

    # Validate schema (3–6 steps etc.)
    schema_err = validate_plan_schema(plan_data)
    if schema_err:
        print(f"[Chain 1] Plan schema error: {schema_err}")
        # Try one repair shot using the schema text
        print("[Chain 1] Attempting one-time model repair due to schema error...")
        plan_data, repair_err = attempt_model_repair_with_langchain(llm, json.dumps(plan_data, ensure_ascii=False), args.temperature, args.top_p, args.max_tokens)
        repaired = plan_data is not None or repaired
        if plan_data:
            schema_err = validate_plan_schema(plan_data)
        if schema_err:
            print(f"[Chain 1] Schema still invalid: {schema_err}")
            sys.exit(1)

    # Save plan
    with open("plan.json", "w", encoding="utf-8") as f:
        json.dump(plan_data, f, indent=2, ensure_ascii=False)
    print("[Chain 1] Plan ready. Saved to plan.json" + (" (repaired)" if repaired else ""))

    # ------------- Chain 2: Answer (Markdown) -------------
    print("[Chain 2] Generating final Markdown answer...")
    plan_json_compact = json.dumps(plan_data, ensure_ascii=False)
    answer_chain = build_answer_chain(llm)

    answer_input = {
        "role": role,
        "interviewer_title": interviewer_title,
        "job_description": job_description,
        "resume_text": resume_text,
        "plan_json": plan_json_compact,
    }

    try:
        final_md = answer_chain.invoke(answer_input)
    except Exception as e:
        print(f"[Chain 2] Error while generating final Markdown: {e}")
        sys.exit(1)

    # Display + Save
    print("\n========== FINAL ANSWER (Markdown) ==========\n")
    print(final_md)
    print("\n=============================================\n")

    with open("output.md", "w", encoding="utf-8") as f:
        f.write(final_md)
    print("Saved Markdown to output.md")


if __name__ == "__main__":
    main()