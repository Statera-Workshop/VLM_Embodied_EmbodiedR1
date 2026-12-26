"""point_vlm.py - Phase 5 embodied pointing model (registry R02), first-pass check (S-infer).

    python p5/point_vlm.py --model embodied_r1
100 synthetic table-top images (448 x 448) with 6 coloured objects. The model is asked, with the object-grounding prompt of
its repository, to point at one of them. Metric: share of the returned points that lie on the named object (the measure of
the paper), 0 if there is no readable point. Reference: pointing at a randomly chosen object (1/6). Pass: above the
reference and the same answers on a second run (first 5 images).
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import finish, make_run, seed  # noqa: E402

NAME = "IffYuan/Embodied-R1-3B-v1"
NOTE = "Embodied-R1 3B (Yuan et al. 2025), public weights, bfloat16, greedy decoding, up to 768 new tokens"
COL = {"red": (205, 40, 40), "green": (40, 150, 60), "blue": (50, 80, 210), "yellow": (235, 205, 40),
       "purple": (140, 60, 170), "white": (245, 245, 245)}
PROMPT = ("Provide one or more points coordinate of objects region {}. The results are presented in a format "
          "<point>[[x1,y1], [x2,y2], ...]</point>. You FIRST think about the reasoning process as an internal monologue and "
          "then provide the final answer. The reasoning process and answer are enclosed within <think> </think> and "
          "<answer> </answer> tags. The answer consists only of several coordinate points, with the overall format being: "
          "<think> reasoning process here </think><answer><point>[[x1, y1], [x2, y2], ...]</point></answer>")


def scenes(n, rng, s=448):
    from PIL import Image, ImageDraw
    out = []
    for _ in range(n):
        im = Image.new("RGB", (s, s), (168, 140, 110))
        d, pos, kinds = ImageDraw.Draw(im), [], rng.choice(["ball", "block"], 6)
        while len(pos) < 6:
            p = rng.uniform(45, s - 45, 2)
            if all(np.hypot(*(p - q)) > 85 for q in pos):
                pos.append(p)
        r = rng.uniform(20, 32, 6)
        for c, p, k, q in zip(COL.values(), pos, kinds, r):
            box = [p[0] - q, p[1] - q, p[0] + q, p[1] + q]
            (d.ellipse if k == "ball" else d.rectangle)(box, fill=c, outline=(60, 50, 40), width=2)
        i = int(rng.integers(6))
        out.append((im, f"the {list(COL)[i]} {kinds[i]}", pos, kinds, r, i))
    return out


def points(t):
    t = t.split("</think>")[-1]
    m = re.search(r"<point>(.*?)</point>", t, re.S)
    return [(float(x), float(y)) for x, y in re.findall(r"\[?\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]", m.group(1) if m else t)]


def on(p, c, k, r):
    dx, dy = p[0] - c[0], p[1] - c[1]
    return dx * dx + dy * dy <= r * r if k == "ball" else max(abs(dx), abs(dy)) <= r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["embodied_r1"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    rng = np.random.default_rng(seed())
    run = make_run(f"point_{a.model}", "VLM", "S-infer", a.max_min)
    S = scenes(a.n, rng)
    if os.environ.get("P5_NO_WEIGHTS") == "1":                                    # code test: perfect answers
        table = {id(x[0]): f"<think>[1, 2]</think><answer><point>[[{x[2][x[5]][0]:.0f}, {x[2][x[5]][1]:.0f}], [2, 3]]</point>"
                 "</answer>" for x in S}
        ask = lambda im, q: table[id(im)]
    else:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration as M
        proc, net = AutoProcessor.from_pretrained(NAME), M.from_pretrained(NAME, dtype=torch.bfloat16).to("cuda").eval()

        @torch.no_grad()
        def ask(im, q):
            m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(q)}]}]
            x = proc(text=[proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)], images=[im],
                     return_tensors="pt").to("cuda")
            o = net.generate(**x, max_new_tokens=768, do_sample=False)
            return proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    sc, wrong, none, same = [], 0, 0, True
    with open(run.dir / "answers.txt", "w") as log:
        for i, (im, q, pos, kinds, r, k) in enumerate(S):
            t = ask(im, q)
            log.write(f"--- {i} {q} at {np.round(pos[k]).tolist()}\n{t}\n")
            if i < 5:
                same &= ask(im, q) == t
            P = points(t)
            none += not P
            hit = [on(p, pos[k], kinds[k], r[k]) for p in P]
            wrong += any(on(p, pos[j], kinds[j], r[j]) for p in P for j in range(6) if j != k)
            sc.append(float(np.mean(hit)) if P else 0.0)
            run.log(i, share=float(np.mean(sc)))
    v = float(np.mean(sc))
    ok = v > 1 / 6 and same
    finish(run, "pass" if ok else "fail", "above pointing at a random object, repeatable" if ok else
           "not above pointing at a random object, or answers differ between two runs", "points on the named object",
           round(v, 4), 0.1667, f"{NOTE}; {NAME}; {len(S)} images, {none} without a readable point, {wrong} with a point on "
           "another object")
    print(f"point_{a.model}: {'pass' if ok else 'fail'} {v:.4f} (reference 0.1667), {none} unreadable, {wrong} on another object")


if __name__ == "__main__":
    main()
