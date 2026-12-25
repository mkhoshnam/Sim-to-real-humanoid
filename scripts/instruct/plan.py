"""Step 61, robot side: the operator's sentence -> the list of learned skills to run, chosen by a language model.

Runs in the VLA environment (it has ``transformers`` and the cached Qwen3-VL-2B weights):
  source ~/Mohammad/vla/env.sh && cd ~/Mohammad/vla/Isaac-GR00T && uv run --no-sync python \
      ~/Mohammad/pick_place/scripts/instruct/plan.py --say "check the pressure and switch the pump off"
  ... plan.py --set dev|test       score the sentences in instructions.json

The model sees the sentence and the list of skills, nothing else. Its reply is accepted only if every item is one of
the skills; anything else is "refused" (the robot does nothing and says so).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
SKILLS = ("read_gauge", "turn_switch_up", "turn_switch_down", "press_button")

PROMPT = """You turn an operator's sentence into a plan for an inspection robot. The robot can do only these skills:
- read_gauge: read the value of the gauge (dial, meter, pressure or temperature indicator) on the panel
- turn_switch_up: turn the selector switch so its right-hand end is up (use it to switch a machine or circuit on: on, start, enable, open a valve)
- turn_switch_down: turn the selector switch so its right-hand end is down (use it to switch a machine or circuit off: off, stop, disable, close a valve)
- press_button: press the push button

First write one short line saying what is asked and on which object. Then write "JSON:" and a list of skill names in
the order the operator wants them. The robot walks to the panel by itself, so walking needs no skill. Use [] if the
sentence asks for anything these skills cannot do, or says not to do anything. Do not add skills the operator did not
ask for. List each skill once. The switch only controls machines, circuits and valves. Doors, covers, tools and other
objects are not the switch.

Examples:
Sentence: log the reading, after that shut the blower off
Asked: note a value, then switch a blower (a machine) off.
JSON: ["read_gauge", "turn_switch_down"]
Sentence: energise the lamp circuit and let me know the level
Asked: switch a circuit on, then report a value.
JSON: ["turn_switch_up", "read_gauge"]
Sentence: sweep the floor around the cabinet
Asked: sweeping, which is not one of the skills.
JSON: []
Sentence: leave everything alone for now
Asked: to do nothing.
JSON: []
Sentence: close the window
Asked: closing a window, which is not the switch.
JSON: []

Sentence: {sentence}
Asked:"""


def parse(reply: str) -> list[str]:
  got = re.findall(r"\[[^\[\]]*\]", reply.split("Sentence:")[0])
  if not got:
    return []
  try:
    plan = json.loads(got[0])
  except json.JSONDecodeError:
    return []
  return plan if all(x in SKILLS for x in plan) else []


class Planner:
  def __init__(self, device="cuda:0"):
    self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    self.model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True)
    self.model.to(device).eval()

  @torch.inference_mode()
  def __call__(self, sentence: str) -> list[str]:
    msg = [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(sentence=sentence)}]}]
    inputs = self.processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                return_tensors="pt").to(self.model.device)
    out = self.model.generate(**inputs, max_new_tokens=120, do_sample=False)
    return parse(self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--say", default=None)
  ap.add_argument("--set", default=None, choices=("dev", "test"))
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  planner = Planner(args.device)
  if args.say:
    print(json.dumps(planner(args.say)))
    return
  here = Path(__file__).resolve().parent
  rows = json.loads((here / "instructions.json").read_text())[args.set]
  results = [{"say": s, "want": want, "got": planner(s)} for s, want in rows]
  wrong = [r for r in results if r["got"] != r["want"]]
  # doing something that was not asked is worse than doing nothing
  unasked = [r for r in wrong if any(x not in r["want"] for x in r["got"])]
  summary = {"model": MODEL, "set": args.set, "sentences": len(rows), "exactly_right": len(rows) - len(wrong),
             "did_something_not_asked": len(unasked), "mistakes": wrong}
  print(json.dumps(summary, indent=2))
  out = here.parents[1] / "output" / "instruct"
  out.mkdir(parents=True, exist_ok=True)
  (out / f"{args.set}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
