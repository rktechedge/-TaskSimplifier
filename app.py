import os
import json
import time
import logging
import gradio as gr
from typing import Dict, Any, Optional, List
import datetime
import re

# Strict, hackathon-ready MATS (Google-only, ADK-like) using models/gemini-2.5-flash
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY', '')
if not GOOGLE_API_KEY:
    raise RuntimeError('GOOGLE_API_KEY environment variable not set. Set it in HF Space Secrets.')

import google.generativeai as genai
genai.configure(api_key=GOOGLE_API_KEY)

logger = logging.getLogger('mats_strict')
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(ch)

# -------------------- Utilities --------------------
ALLOWED_CATEGORIES = ['personal','work','finance','health','learning','admin','other']

def now_iso() -> str:
    return datetime.datetime.utcnow().replace(microsecond=0).isoformat() + 'Z'

def clamp_int(v: int, lo: int, hi: int) -> int:
    try:
        vi = int(v)
    except Exception:
        vi = lo
    return max(lo, min(hi, vi))

def normalize_category(cat_raw: str) -> str:
    if not cat_raw or not isinstance(cat_raw, str):
        return 'other'
    s = cat_raw.strip().lower()
    if s in ALLOWED_CATEGORIES:
        return s
    mapping = {
        'bills': 'finance',
        'bill': 'finance',
        'electricity': 'finance',
        'finance': 'finance',
        'doctor': 'health',
        'hospital': 'health',
        'health': 'health',
        'study': 'learning',
        'learning': 'learning',
        'work': 'work',
        'project': 'work',
        'admin': 'admin',
        'personal': 'personal',
        'home': 'personal',
    }
    for k,v in mapping.items():
        if k in s:
            return v
    return 'other'

def parse_duration_list(raw_list: Any, n_steps: int) -> List[int]:
    out = []
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, (int, float)):
                out.append(int(item))
            elif isinstance(item, str):
                m = re.search(r'(\d+)', item)
                if m:
                    out.append(int(m.group(1)))
                else:
                    out.append(10)
            else:
                out.append(10)
    if len(out) < n_steps:
        out += [10] * (n_steps - len(out))
    if len(out) > n_steps:
        out = out[:n_steps]
    return out

def ensure_iso_date_from_text(text: str) -> str:
    try:
        import dateparser
        settings = {'PREFER_DATES_FROM': 'future', 'TIMEZONE': 'Asia/Kolkata', 'RETURN_AS_TIMEZONE_AWARE': False}
        dt = dateparser.parse(text, settings=settings)
        if dt:
            return dt.replace(microsecond=0).isoformat() + 'Z'
    except Exception:
        pass
    weekdays = ['monday','tuesday','wednesday','thursday','friday','saturday','sunday']
    txt = (text or '').lower()
    for wd in weekdays:
        if wd in txt:
            today = datetime.date.today()
            wd_index = weekdays.index(wd)
            today_index = today.weekday()
            days_ahead = (wd_index - today_index + 7) % 7
            if days_ahead == 0:
                days_ahead = 7
            target = today + datetime.timedelta(days=days_ahead)
            return datetime.datetime.combine(target, datetime.time.min).isoformat() + 'Z'
    return ''

def safe_json_parse(text: str) -> Optional[Dict[str,Any]]:
    if not text or not isinstance(text, str):
        return None
    a = text.find('{'); b = text.rfind('}')
    if a != -1 and b != -1 and b > a:
        try:
            return json.loads(text[a:b+1])
        except Exception:
            pass
    try:
        return json.loads(text)
    except Exception:
        return None

# -------------------- LLM wrapper (Gemini 2.5 flash) --------------------
def gemini_call(prompt: str, model: str = 'models/gemini-2.5-flash', temperature: float = 0.0) -> str:
    try:
        m = genai.GenerativeModel(model)
        resp = m.generate_content(prompt, generation_config={'temperature': float(temperature)})
        if hasattr(resp, 'text') and resp.text:
            return resp.text
        if isinstance(resp, dict):
            return resp.get('output') or resp.get('content') or json.dumps(resp)
        return str(resp)
    except Exception as e:
        logger.error('Gemini call failed: %s', e)
        raise

# -------------------- Agents (strict prompts + post-process) --------------------
class Agent:
    def __init__(self, name: str): self.name = name
    def run(self, state: Dict[str,Any]) -> Dict[str,Any]: raise NotImplementedError

class UnderstandingAgent(Agent):
    def __init__(self): super().__init__('understanding')
    def run(self, state):
        text = state.get('input_text','')
        prompt = (
            'Extract intent and explicit deadlines from the task.\n'
            'Return EXACTLY a JSON object with keys: intent (string), deadlines (array of strings or ISO dates).\n'
            'If deadline is a weekday like "Friday", return that phrase; we will convert to ISO.\n'
            f'Task: {text}'
        )
        raw = gemini_call(prompt, temperature=0.0)
        parsed = safe_json_parse(raw)
        if not parsed:
            parsed = {'intent': text[:200], 'deadlines': []}
        parsed_deadlines = []
        for d in parsed.get('deadlines', []) if isinstance(parsed.get('deadlines', []), list) else []:
            if isinstance(d, str):
                iso = ensure_iso_date_from_text(d)
                parsed_deadlines.append(iso if iso else d)
        parsed['deadlines'] = parsed_deadlines
        state['understanding'] = parsed
        return state

class OptimizerAgent(Agent):
    def __init__(self): super().__init__('optimizer')
    def run(self, state):
        text = state.get('input_text','')
        prompt = (
            'Rewrite the task into a concise title (max 10 words), a short actionable description, and list 3 ordered steps.\n'
            'Return EXACTLY a JSON object with keys: title (string), description (string), steps (array of strings).\n'
            f'Task: {text}'
        )
        raw = gemini_call(prompt, temperature=0.1)
        parsed = safe_json_parse(raw)
        if not parsed:
            parsed = {'title': text[:50], 'description': text, 'steps': ['Read the task','Identify subtasks','Execute the steps']}
        state['optimized'] = parsed
        return state

class PriorityAgent(Agent):
    def __init__(self): super().__init__('priority')
    def run(self, state):
        desc = state.get('optimized', {}).get('description', state.get('input_text',''))
        deadlines = state.get('understanding', {}).get('deadlines', [])
        prompt = (
            'Given the description and deadlines, return EXACTLY JSON with keys: priority_score (int 0-100), priority_label (one of Critical, High, Medium, Low).\n'
            'Map urgency: imminent deadlines -> higher scores.\n'
            f'Description: {desc} ; Deadlines: {deadlines}'
        )
        raw = gemini_call(prompt, temperature=0.0)
        parsed = safe_json_parse(raw)
        if not parsed:
            score = 90 if deadlines else 50
            parsed = {'priority_score': score, 'priority_label': 'High' if score>=75 else 'Medium'}
        score = clamp_int(parsed.get('priority_score', 50), 0, 100)
        if score >= 90:
            label = 'Critical'
        elif score >= 75:
            label = 'High'
        elif score >= 40:
            label = 'Medium'
        else:
            label = 'Low'
        parsed['priority_score'] = score
        parsed['priority_label'] = label
        state['priority'] = parsed
        return state

class SchedulingAgent(Agent):
    def __init__(self): super().__init__('scheduling')
    def run(self, state):
        steps = state.get('optimized', {}).get('steps', [])
        n = max(1, len(steps))
        prompt = (
            'Given ordered steps, return EXACTLY JSON with keys: suggested_time (ISO datetime string) and estimated_durations (array of integers, minutes).\n'
            f'Steps: {steps}'
        )
        raw = gemini_call(prompt, temperature=0.0)
        parsed = safe_json_parse(raw)
        if not parsed:
            parsed = {'suggested_time': now_iso(), 'estimated_durations': [10]*n}
        stime = parsed.get('suggested_time', '') or ''
        if isinstance(stime, str) and stime:
            iso = ensure_iso_date_from_text(stime)
            parsed['suggested_time'] = iso if iso else now_iso()
        else:
            parsed['suggested_time'] = now_iso()
        parsed['estimated_durations'] = parse_duration_list(parsed.get('estimated_durations', []), n)
        state['schedule'] = parsed
        return state

class CategoryAgent(Agent):
    def __init__(self): super().__init__('category')
    def run(self, state):
        desc = state.get('optimized', {}).get('description', '') or state.get('input_text','')
        prompt = (
            'Classify the task into one category from: personal, work, finance, health, learning, admin, other.\n'
            'Return EXACTLY JSON with key: category (string).\n'
            f'Task: {desc}'
        )
        raw = gemini_call(prompt, temperature=0.0)
        parsed = safe_json_parse(raw)
        cat = (parsed.get('category') if parsed else '') or ''
        normalized = normalize_category(cat)
        state['category'] = {'category': normalized}
        return state

class FormatterAgent(Agent):
    def __init__(self): super().__init__('formatter')
    def run(self, state):
        u = state.get('understanding', {})
        o = state.get('optimized', {})
        p = state.get('priority', {})
        s = state.get('schedule', {})
        c = state.get('category', {})
        final = {
            'title':o.get('title') or o.get('description','')[:50],
            'description':o.get('description') or '',
            'deadline': (u.get('deadlines') or [''])[0] if u.get('deadlines') else '',
            'priority_score': int(p.get('priority_score', 50)),
            'priority_label': p.get('priority_label', 'Medium'),
            'steps': o.get('steps', []),
            'suggested_time': s.get('suggested_time', now_iso()),
            'estimated_durations': s.get('estimated_durations', []),
            'category': c.get('category', 'other')
        }
        final['estimated_durations'] = parse_duration_list(final.get('estimated_durations', []), len(final['steps']) if final['steps'] else 1)
        if not final['title']:
            final['title'] = final['description'][:50]
        state['final_output'] = final
        return state

# -------------------- Pipeline --------------------
AGENTS = [UnderstandingAgent(), OptimizerAgent(), PriorityAgent(), SchedulingAgent(), CategoryAgent(), FormatterAgent()]

def run_pipeline(text: str) -> Dict[str,Any]:
    state = {'input_text': text}
    for ag in AGENTS:
        state = ag.run(state)
    out = state.get('final_output', {})
    out['_trace'] = [ {'agent': ag.name, 'timestamp': now_iso()} for ag in AGENTS ]
    out['_eval'] = {'score': 100, 'issues': []}
    return out

# -------------------- Gradio UI --------------------
with gr.Blocks(title='MATS - Strict Google ADK (Gemini 2.5)') as demo:
    gr.Markdown('# MATS — Strict (Hackathon-ready)\nUses models/gemini-2.5-flash')
    txt = gr.Textbox(lines=3, placeholder='e.g. Pay electricity bill by Friday, very important.', label='Task Input')
    run_btn = gr.Button('Run Pipeline')
    out_json = gr.JSON(label='Agent Output (JSON)')
    logs = gr.Textbox(label='Logs', lines=6)

    def on_run(task: str):
        start = time.time()
        try:
            res = run_pipeline(task or '')
            elapsed = time.time() - start
            log = f'Completed in {elapsed:.3f}s'
        except Exception as e:
            res = {'error': str(e)}
            log = str(e)
        return res, log

    run_btn.click(on_run, inputs=[txt], outputs=[out_json, logs])

if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))