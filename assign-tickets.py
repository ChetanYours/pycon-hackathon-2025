#!/usr/bin/env python3
"""
assign_tickets.py

PyCon25 Hackathon: Intelligent Support Ticket Assignment System
Reads 'dataset.json' with 'agents' and 'tickets', writes 'output_result.json'.
"""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# ---------------------------
# Config / Tunable parameters
# ---------------------------
STOPWORDS = {
    "the", "and", "is", "in", "to", "of", "for", "a", "an", "on", "at", "by", "with",
    "please", "thanks", "thank", "i", "we", "you", "our", "my", "me", "they", "their",
}
URGENCY_KEYWORDS = {"urgent", "immediately", "asap", "critical", "important", "priority", "now"}
HIGH_PRIORITY_KEYWORDS = {"error", "failure", "failed", "down", "not working", "unable", "can't", "cannot"}

# Weighting constants (tweak for different datasets)
WEIGHT_SKILL_MATCH = 1.0
WEIGHT_PRIORITY = 0.8
WEIGHT_AVAILABILITY = 0.5
LOAD_PENALTY_FACTOR = 0.25  # higher -> stronger preference for balancing
SOFT_CAP_MULTIPLIER = 1.2   # expected maximum load per agent * this multiplier is soft cap

# ---------------------------
# Utils
# ---------------------------

def load_json(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{path} not found")
    return json.loads(p.read_text(encoding="utf-8"))

def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def normalize_text(s):
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)  # remove punctuation
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize(s):
    s = normalize_text(s)
    tokens = [t for t in s.split() if t and t not in STOPWORDS and len(t) > 1]
    return tokens

def parse_timestamp(ts):
    # Attempt parsing common formats, fallback to None
    if not ts:
        return None
    formats = [
        "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d",
        "%d-%m-%Y", "%Y/%m/%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S"
    ]
    for fmt in formats:
        try:
            return datetime.strptime(ts, fmt)
        except Exception:
            pass
    # try ISO parse fallback
    try:
        return datetime.fromisoformat(ts)
    except Exception:
        return None

# ---------------------------
# Input normalization helpers
# ---------------------------

def normalize_agent(agent):
    """
    Normalize agent dict to contain:
      - id (agent_id)
      - skills: dict of skill_name -> proficiency (float, 0..1)
      - availability: bool
      - current_load: int
      - metadata: rest
    Accepts various shapes:
      skills can be list ['network','db'] or dict {'network':3,'db':5}
      availability can be 'available'/'busy', True/False, or omitted (assume available)
    """
    a = {}
    a["orig"] = agent
    a["agent_id"] = agent.get("id") or agent.get("agentId") or agent.get("agent_id") or agent.get("user_id") or agent.get("uid")
    # skills
    skills_field = agent.get("skills", {})
    skills = {}
    if isinstance(skills_field, dict):
        # numeric proficiencies -> normalize to 0..1
        max_val = max(skills_field.values()) if skills_field else 1
        max_val = max(max_val, 1)
        for k, v in skills_field.items():
            try:
                prof = float(v) / float(max_val)
            except Exception:
                try:
                    prof = float(v)
                except Exception:
                    prof = 1.0
            skills[normalize_text(str(k))] = max(0.0, min(1.0, prof))
    elif isinstance(skills_field, list):
        for s in skills_field:
            skills[normalize_text(str(s))] = 1.0
    else:
        # maybe comma separated string
        try:
            parts = str(skills_field).split(",")
            for p in parts:
                p = p.strip()
                if p:
                    skills[normalize_text(p)] = 1.0
        except Exception:
            pass
    a["skills"] = skills

    # availability
    av = agent.get("availability", agent.get("available", agent.get("is_available", True)))
    if isinstance(av, str):
        av_norm = av.lower() not in ("no", "false", "busy", "offline", "unavailable", "0")
    else:
        av_norm = bool(av)
    a["available"] = av_norm

    # current load
    try:
        a["current_load"] = int(agent.get("current_load", agent.get("assignments", agent.get("load", 0))))
    except Exception:
        a["current_load"] = 0

    # experience years (optional)
    try:
        a["experience_years"] = float(agent.get("experience_years", agent.get("experience", agent.get("years", 0))))
    except Exception:
        a["experience_years"] = 0.0

    a["name"] = agent.get("name", agent.get("full_name", ""))
    return a

def normalize_ticket(ticket):
    """
    Normalize ticket dict into:
      - id (ticket_id)
      - description (text)
      - timestamp (datetime or None)
      - explicit_priority (if present)
      - tokens (list)
    """
    t = {}
    t["orig"] = ticket
    t["ticket_id"] = ticket.get("id") or ticket.get("ticketId") or ticket.get("ticket_id") or ticket.get("tid")
    desc = ticket.get("description") or ticket.get("subject") or ticket.get("body") or ""
    t["description"] = str(desc)
    t["tokens"] = tokenize(t["description"])

    ts_raw = ticket.get("timestamp") or ticket.get("created_at") or ticket.get("createdAt") or ticket.get("date")
    t["timestamp"] = parse_timestamp(ts_raw) if ts_raw else None

    # explicit priority field mapping (if any)
    explicit_priority = ticket.get("priority") or ticket.get("urgency") or ticket.get("prio")
    if isinstance(explicit_priority, str):
        p = explicit_priority.lower()
        if p in ("high", "h", "1", "urgent", "critical"):
            explicit_priority = 3
        elif p in ("medium", "m", "2", "normal"):
            explicit_priority = 2
        elif p in ("low", "l", "3", "minor"):
            explicit_priority = 1
        else:
            try:
                explicit_priority = int(explicit_priority)
            except Exception:
                explicit_priority = None
    t["explicit_priority"] = int(explicit_priority) if isinstance(explicit_priority, (int, float)) else None

    return t

# ---------------------------
# Scoring functions
# ---------------------------

def compute_skill_match_score(agent, ticket_tokens):
    """
    Compute a normalized skill-match score between 0..1
    Basic approach: count overlaps between ticket tokens and agent skill names
      - exact token match
      - skill substring match
      - weight by skill proficiency if available
    """
    if not agent["skills"]:
        return 0.0
    tcount = Counter(ticket_tokens)
    total = 0.0
    matched = 0.0
    for skill_name, prof in agent["skills"].items():
        skill_tokens = skill_name.split()
        # if any token from skill in ticket tokens -> count it
        overlap = 0
        for st in skill_tokens:
            overlap += tcount.get(st, 0)
        # slight boost when skill name is fully inside ticket description (substring)
        if overlap > 0:
            matched += (1 + math.log(1 + overlap)) * prof
        else:
            # check substring occurrence in the original description words
            # (use simple substring check)
            # (we cannot access full desc here; this function expects tokens; keep it simple)
            pass
        total += (1.0 * prof)
    if total <= 0:
        return 0.0
    raw = matched / total
    # normalize to 0..1 via sigmoid-ish scaling
    score = 1 - math.exp(-raw)
    return max(0.0, min(1.0, score))

def compute_ticket_priority(ticket):
    """
    Returns a priority score (higher = more urgent). Range roughly 0..3
    Uses explicit priority if present, else uses keyword signals and age.
    """
    base = 0.0
    if ticket["explicit_priority"] is not None:
        # map explicit 1/2/3 -> scale 0.5..3.0
        base = float(ticket["explicit_priority"])
    # keyword boost
    text = ticket["description"].lower()
    if any(k in text for k in URGENCY_KEYWORDS):
        base += 1.5
    if any(k in text for k in HIGH_PRIORITY_KEYWORDS):
        base += 1.0
    # age: older tickets should get small boost
    if ticket["timestamp"]:
        age_days = (datetime.utcnow() - ticket["timestamp"]).total_seconds() / 86400.0
        # cap effect
        base += min(2.0, age_days * 0.02)
    # keep between 0..6, but we'll return as is for weighting
    return float(base)

# ---------------------------
# Assignment algorithm
# ---------------------------

def assign_tickets(agents_raw, tickets_raw):
    agents = [normalize_agent(a) for a in agents_raw]
    tickets = [normalize_ticket(t) for t in tickets_raw]

    # quick maps
    agent_by_id = {a["agent_id"]: a for a in agents}
    num_agents = len(agents)
    if num_agents == 0:
        raise RuntimeError("No agents provided")

    # compute expected load: naive average
    total_tickets = len(tickets)
    expected_per_agent = max(1, math.ceil(total_tickets / num_agents))

    # sort tickets by priority descending
    for t in tickets:
        t["priority_score"] = compute_ticket_priority(t)
    tickets.sort(key=lambda x: x["priority_score"], reverse=True)

    # maintain live assignment counts
    assignment_counts = {a["agent_id"]: a["current_load"] for a in agents}
    assignments = []

    # precompute skill match for each agent/ticket to speed up
    skill_cache = {}
    for t in tickets:
        t_tokens = t["tokens"]
        for a in agents:
            skill_cache[(t["ticket_id"], a["agent_id"])] = compute_skill_match_score(a, t_tokens)

    for ticket in tickets:
        best_agent = None
        best_score = -1e9
        best_rationale = ""
        for a in agents:
            aid = a["agent_id"]
            if not a["available"]:
                # skip unavailable agent (but could consider scheduled availability)
                continue
            # base skill
            skill_score = skill_cache.get((ticket["ticket_id"], aid), 0.0)
            # priority contribution
            pr = ticket["priority_score"]
            # availability bonus (if agent explicitly has 'available' True)
            av_bonus = 1.0 if a["available"] else 0.0
            # load factor: agents with higher current assignments should be penalized
            current = assignment_counts.get(aid, 0)
            load_penalty = (current / float(expected_per_agent * SOFT_CAP_MULTIPLIER))
            # compute combined score
            combined = (WEIGHT_SKILL_MATCH * skill_score) + \
                       (WEIGHT_PRIORITY * (pr / 3.0)) + \
                       (WEIGHT_AVAILABILITY * av_bonus) - \
                       (LOAD_PENALTY_FACTOR * load_penalty)
            # small adjustment: give a tiny boost if agent has years of experience
            if a.get("experience_years", 0):
                combined += min(0.2, 0.02 * a["experience_years"])

            # tie-breaker: prefer agent with fewer current assignments
            combined_tiebreak = combined + (0.001 * (1.0 / (1 + current)))

            if combined_tiebreak > best_score:
                best_score = combined_tiebreak
                best_agent = a
                # prepare rationale
                rationale = {
                    "skill_score": round(skill_score, 3),
                    "priority_score": round(pr, 3),
                    "availability": a["available"],
                    "current_load": current,
                    "experience_years": a.get("experience_years", 0),
                    "combined_raw": round(combined, 4)
                }
                best_rationale = rationale

        if best_agent is None:
            # no available agent found; produce unassigned ticket (agent None)
            assignments.append({
                "ticket_id": ticket["ticket_id"],
                "assigned_agent_id": None,
                "rationale": "No available agents to assign at this time."
            })
        else:
            aid = best_agent["agent_id"]
            assignment_counts[aid] = assignment_counts.get(aid, 0) + 1
            # friendly textual rationale
            text_rationale = (
                f"Assigned to agent {best_agent.get('name') or aid} "
                f"(skill_score={best_rationale['skill_score']}, "
                f"priority={best_rationale['priority_score']}, "
                f"current_load={best_rationale['current_load']})."
            )
            assignments.append({
                "ticket_id": ticket["ticket_id"],
                "assigned_agent_id": aid,
                "rationale": text_rationale,
                # optional structured payload for auditing
                "_rationale_struct": best_rationale
            })

    # produce a short summary (useful for logs)
    summary = {
        "total_tickets": total_tickets,
        "total_agents": num_agents,
        "assignments_per_agent": assignment_counts
    }
    return assignments, summary

# ---------------------------
# Main CLI
# ---------------------------

def main(input_path="dataset.json", output_path="output_result.json"):
    data = load_json(input_path)
    agents = data.get("agents") or data.get("Agents") or data.get("staff") or []
    tickets = data.get("tickets") or data.get("Tickets") or data.get("issues") or []

    assignments, summary = assign_tickets(agents, tickets)

    # write output_result.json (array)
    save_json({"assignments": assignments, "summary": summary}, output_path)
    print(f"Wrote {len(assignments)} assignments to {output_path}")
    print("Summary:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) >= 2 else "dataset.json"
    outp = sys.argv[2] if len(sys.argv) >= 3 else "output_result.json"
    main(inp, outp)
