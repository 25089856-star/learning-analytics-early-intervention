from __future__ import annotations

import csv
import math
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

BASE_DIR = Path("/workspace/outputs/learning_analytics_teacher_package")
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "python_generated_images"
BASE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE = font(36, True)
FONT_H2 = font(24, True)
FONT_BODY = font(18, False)
FONT_BODY_BOLD = font(18, True)
FONT_SMALL = font(14, False)
FONT_SMALL_BOLD = font(14, True)
FONT_TINY = font(12, False)


COLORS = {
    "bg": "#FCFBF7",
    "text": "#111827",
    "muted": "#5F6B75",
    "teal": "#008080",
    "teal_dark": "#007C80",
    "teal_light": "#E6F5F2",
    "amber": "#F9B233",
    "orange": "#FF7A3D",
    "red": "#EF5350",
    "blue": "#3B6FF5",
    "green": "#4E9F68",
    "line": "#D9D2C3",
    "panel": "#FFFFFF",
}


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.strip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def draw_round_rect(draw: ImageDraw.ImageDraw, xy, radius: int, fill, outline=None, width=1):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_wrapped_text(draw: ImageDraw.ImageDraw, text: str, xy, max_width: int, font_obj, fill, line_spacing=6):
    x, y = xy
    words = text.split()
    lines = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font_obj)
        if bbox[2] - bbox[0] <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    for line in lines:
        draw.text((x, y), line, font=font_obj, fill=fill)
        bbox = draw.textbbox((x, y), line, font=font_obj)
        y += bbox[3] - bbox[1] + line_spacing
    return y


# ---------------------------------------------------------------------------
# 1) Main simulated student-level dataset
# ---------------------------------------------------------------------------

semesters = ["Sem 1", "Sem 2", "Sem 3", "Sem 4"]

profile_to_engagement = {
    "Strong Foundation": {"Consistent": 28, "Recovering": 4, "Cramming": 2, "Silent": 1},
    "Moderate Foundation": {"Consistent": 16, "Recovering": 14, "Cramming": 18, "Silent": 12},
    "Weak Foundation": {"Consistent": 3, "Recovering": 5, "Cramming": 9, "Silent": 8},
}

engagement_to_outcome = {
    "Consistent": {"Distinction": 45, "Credit": 2, "Pass": 0, "Fail": 0},
    "Recovering": {"Distinction": 10, "Credit": 6, "Pass": 5, "Fail": 2},
    "Cramming": {"Distinction": 4, "Credit": 4, "Pass": 8, "Fail": 13},
    "Silent": {"Distinction": 0, "Credit": 0, "Pass": 2, "Fail": 19},
}

engagement_profiles: dict[str, list[str]] = {g: [] for g in engagement_to_outcome}
for profile, groups in profile_to_engagement.items():
    for group, n in groups.items():
        engagement_profiles[group].extend([profile] * n)
for group in engagement_profiles:
    random.shuffle(engagement_profiles[group])

mark_ranges = {
    "Distinction": (75, 96),
    "Credit": (65, 74),
    "Pass": (50, 64),
    "Fail": (22, 49),
}

indicator_profiles = {
    "Consistent": {"attendance": (82, 96), "lms": (70, 95), "quiz": (10, 14), "forum": (8, 20), "draft_prob": 0.95},
    "Recovering": {"attendance": (62, 86), "lms": (45, 78), "quiz": (6, 12), "forum": (4, 14), "draft_prob": 0.70},
    "Cramming": {"attendance": (48, 78), "lms": (30, 65), "quiz": (4, 10), "forum": (2, 10), "draft_prob": 0.45},
    "Silent": {"attendance": (25, 62), "lms": (8, 40), "quiz": (0, 7), "forum": (0, 4), "draft_prob": 0.20},
}

rows = []
student_no = 1
for group, outcomes in engagement_to_outcome.items():
    for outcome, count in outcomes.items():
        for _ in range(count):
            p = indicator_profiles[group]
            profile = engagement_profiles[group].pop()
            lo, hi = mark_ranges[outcome]
            mark = int(np.random.randint(lo, hi + 1))
            if group == "Consistent":
                mark = max(mark, int(np.random.normal(90, 5)))
            elif group == "Recovering":
                mark = max(min(int(np.random.normal(74, 12)), 95), 35)
            elif group == "Cramming":
                mark = max(min(int(np.random.normal(55, 12)), 82), 30)
            elif group == "Silent":
                mark = max(min(int(np.random.normal(38, 14)), 70), 22)
            # Keep outcome categories consistent with marks.
            if mark >= 75:
                outcome = "Distinction"
            elif mark >= 65:
                outcome = "Credit"
            elif mark >= 50:
                outcome = "Pass"
            else:
                outcome = "Fail"

            attendance = int(np.random.randint(*p["attendance"]))
            lms = int(np.random.randint(*p["lms"]))
            quiz = int(np.random.randint(*p["quiz"]))
            forum = int(np.random.randint(*p["forum"]))
            draft = "Yes" if random.random() < p["draft_prob"] else "No"

            risk_score = 0
            risk_score += 1 if attendance < 60 else 0
            risk_score += 1 if lms < 45 else 0
            risk_score += 1 if quiz < 6 else 0
            risk_score += 1 if forum < 4 else 0
            risk_score += 1 if draft == "No" else 0
            early_risk = "Yes" if risk_score >= 2 else "No"

            rows.append(
                {
                    "Student_ID": f"S{student_no:03d}",
                    "Semester": random.choice(semesters),
                    "Profile_Band": profile,
                    "Attendance_Rate_W1_to_W7": attendance,
                    "LMS_Views_W1_to_W7": lms,
                    "Quiz_Attempts_W1_to_W7": quiz,
                    "Forum_Interactions_W1_to_W7": forum,
                    "Draft_Submitted_W1_to_W7": draft,
                    "Engagement_Group": group,
                    "Early_Risk_Flag": early_risk,
                    "Final_Mark_Percent": mark,
                    "Final_Outcome": outcome,
                }
            )
            student_no += 1

main_df = pd.DataFrame(rows)

# Adjust final-mark distributions so the box plot source data matches the
# presentation labels exactly:
# Consistent n=47 median 94; Recovering n=23 median 75;
# Cramming n=29 median 54; Silent n=21 median 37.
def exact_median_values(n: int, median: int, low: int, high: int) -> list[int]:
    lower_n = n // 2
    upper_n = n // 2
    lower = np.linspace(low, median - 1, lower_n).round().astype(int).tolist()
    upper = np.linspace(median + 1, high, upper_n).round().astype(int).tolist()
    return lower + [median] + upper


target_marks = {
    "Consistent": exact_median_values(47, 94, 73, 96),
    "Recovering": exact_median_values(23, 75, 35, 95),
    "Cramming": exact_median_values(29, 54, 33, 76),
    "Silent": exact_median_values(21, 37, 22, 61),
}

for group, values in target_marks.items():
    indices = main_df.index[main_df["Engagement_Group"] == group].tolist()
    random.shuffle(values)
    for idx, mark in zip(indices, values):
        main_df.loc[idx, "Final_Mark_Percent"] = int(mark)
        if mark >= 75:
            outcome = "Distinction"
        elif mark >= 65:
            outcome = "Credit"
        elif mark >= 50:
            outcome = "Pass"
        else:
            outcome = "Fail"
        main_df.loc[idx, "Final_Outcome"] = outcome

main_df.to_csv(DATA_DIR / "main_simulated_student_dataset.csv", index=False)


# ---------------------------------------------------------------------------
# 2) Derived datasets
# ---------------------------------------------------------------------------

heatmap_rows = [
    ["Attendance", 88, 85, 79, 70, 64, 59, 54, 51, 50, 52, 55, 61, 68, 74],
    ["LMS Activity", 82, 80, 76, 65, 58, 52, 46, 44, 43, 45, 48, 55, 63, 70],
    ["Quiz Attempts", 86, 83, 77, 66, 58, 53, 47, 45, 44, 47, 50, 57, 64, 71],
    ["Forum Participation", 60, 58, 54, 47, 42, 38, 35, 34, 34, 36, 39, 44, 49, 55],
    ["Draft Submission", 92, 88, 80, 68, 57, 49, 43, 42, 44, 48, 54, 61, 70, 78],
]
heatmap_df = pd.DataFrame(heatmap_rows, columns=["Indicator"] + [f"W{i}" for i in range(1, 15)])
heatmap_df.to_csv(DATA_DIR / "ppt_heatmap_source_data.csv", index=False)

box_df = main_df[["Student_ID", "Engagement_Group", "Final_Mark_Percent", "Final_Outcome"]].copy()
box_df.to_csv(DATA_DIR / "ppt_boxplot_source_data.csv", index=False)

sankey_records = []
for profile, groups in profile_to_engagement.items():
    for target, value in groups.items():
        sankey_records.append({"Source": profile, "Target": target, "Value": value, "Stage": "Profile_to_Engagement"})
for group, outcomes in engagement_to_outcome.items():
    for target, value in outcomes.items():
        if value:
            sankey_records.append({"Source": group, "Target": target, "Value": value, "Stage": "Engagement_to_Outcome"})
sankey_df = pd.DataFrame(sankey_records)
sankey_df.to_csv(DATA_DIR / "ppt_sankey_source_data.csv", index=False)

nodes = [
    ("Tutor", "Tutor", 0.50, 0.50),
    ("111", "Explainer", 0.57, 0.18),
    ("037", "Explainer", 0.66, 0.28),
    ("089", "Explainer", 0.72, 0.43),
    ("053", "Collaborator", 0.74, 0.54),
    ("051", "Collaborator", 0.71, 0.62),
    ("085", "Collaborator", 0.68, 0.75),
    ("003", "Collaborator", 0.62, 0.78),
    ("090", "Collaborator", 0.58, 0.80),
    ("016", "Question asker", 0.32, 0.73),
    ("057", "Question asker", 0.36, 0.78),
    ("069", "Question asker", 0.39, 0.83),
    ("046", "Question asker", 0.43, 0.86),
    ("105", "Question asker", 0.47, 0.88),
    ("029", "Question asker", 0.51, 0.88),
    ("098", "Quiet observer", 0.24, 0.64),
    ("099", "Quiet observer", 0.22, 0.48),
    ("118", "Quiet observer", 0.23, 0.35),
    ("055", "Quiet observer", 0.27, 0.25),
    ("047", "Quiet observer", 0.33, 0.14),
]
nodes_df = pd.DataFrame(nodes, columns=["Student", "Role", "x", "y"])
nodes_df.to_csv(DATA_DIR / "ppt_network_nodes.csv", index=False)

edges = []
for node in ["111", "037", "089", "053", "051", "085", "003", "090", "016", "057", "069", "046", "105", "029"]:
    edges.append(("Tutor", node, 2))
edges += [
    ("037", "111", 2), ("037", "089", 2), ("089", "053", 2), ("053", "051", 2),
    ("051", "085", 2), ("085", "003", 2), ("003", "090", 2), ("016", "057", 3),
    ("057", "069", 3), ("069", "046", 3), ("046", "105", 2), ("105", "029", 2),
    ("098", "085", 1), ("099", "016", 3), ("118", "Tutor", 1), ("055", "Tutor", 1),
]
edges_df = pd.DataFrame(edges, columns=["Source", "Target", "Weight"])
edges_df.to_csv(DATA_DIR / "ppt_network_edges.csv", index=False)


# ---------------------------------------------------------------------------
# 3) Python-generated images
# ---------------------------------------------------------------------------

def image_canvas(title: str, subtitle: str = "", width: int = 1600, height: int = 900):
    img = Image.new("RGB", (width, height), hex_to_rgb(COLORS["bg"]))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width, 14), fill=hex_to_rgb(COLORS["teal"]))
    draw.text((80, 60), title, font=FONT_TITLE, fill=hex_to_rgb(COLORS["text"]))
    if subtitle:
        draw.text((82, 112), subtitle, font=FONT_BODY, fill=hex_to_rgb(COLORS["muted"]))
    draw.line((80, 155, 1520, 155), fill=hex_to_rgb(COLORS["line"]), width=2)
    return img, draw


def heat_color(value: int) -> str:
    if value >= 70:
        return "#35A19D"
    if value >= 55:
        return "#F9C74F"
    if value >= 43:
        return "#F8961E"
    return "#E76F51"


def draw_heatmap():
    img, draw = image_canvas("Engagement Risk Heatmap", "Week 4–7 warning window appears before the final examination")
    panel = (80, 210, 1190, 790)
    draw_round_rect(draw, panel, 8, hex_to_rgb(COLORS["panel"]), hex_to_rgb(COLORS["line"]), 1)

    left = 295
    top = 335
    cell_w = 53
    cell_h = 42
    gap = 5

    for c in range(14):
        draw.text((left + c * (cell_w + gap) + 14, top - 45), f"W{c+1}", font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))
    for r, row in heatmap_df.iterrows():
        y = top + r * (cell_h + gap)
        draw.text((135, y + 10), row["Indicator"], font=FONT_TINY, fill=hex_to_rgb(COLORS["text"]))
        for c in range(14):
            value = int(row[f"W{c+1}"])
            x = left + c * (cell_w + gap)
            draw_round_rect(draw, (x, y, x + cell_w, y + cell_h), 6, hex_to_rgb(heat_color(value)))
            txt = f"{value}%"
            bbox = draw.textbbox((0, 0), txt, font=FONT_TINY)
            draw.text((x + (cell_w - (bbox[2] - bbox[0])) / 2, y + 12), txt, font=FONT_TINY, fill=hex_to_rgb(COLORS["text"]))

    # Warning window rectangle: Week 4-7.
    x1 = left + 3 * (cell_w + gap) - 6
    x2 = left + 6 * (cell_w + gap) + cell_w + 6
    y1 = top - 10
    y2 = top + 5 * (cell_h + gap) - gap + 10
    draw.rounded_rectangle((x1, y1, x2, y2), radius=8, outline=hex_to_rgb(COLORS["orange"]), width=4)
    draw.text((x1 + 35, y2 + 16), "Week 4–7 warning window", font=FONT_SMALL_BOLD, fill=hex_to_rgb(COLORS["orange"]))

    legend_x, legend_y = 820, 690
    for label, col in [("Healthy", "#35A19D"), ("Watch", "#F9C74F"), ("Risk", "#E76F51")]:
        draw_round_rect(draw, (legend_x, legend_y, legend_x + 26, legend_y + 18), 4, hex_to_rgb(col))
        draw.text((legend_x + 34, legend_y - 1), label, font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))
        legend_x += 120

    story = "Data story: engagement does not collapse overnight. The first clear decline begins around Week 4–7."
    draw_round_rect(draw, (1215, 235, 1520, 505), 8, hex_to_rgb(COLORS["teal_light"]), "#A7E1DD")
    draw.text((1245, 270), "Data story", font=FONT_H2, fill=hex_to_rgb(COLORS["teal"]))
    draw_wrapped_text(draw, story, (1245, 325), 235, FONT_BODY_BOLD, hex_to_rgb(COLORS["text"]))

    img.save(IMG_DIR / "chart1_engagement_risk_heatmap.png", quality=95)


def draw_boxplot():
    img, draw = image_canvas("Box Plot of Final Marks", "Final performance differs across early engagement groups")
    panel = (80, 210, 1190, 790)
    draw_round_rect(draw, panel, 8, hex_to_rgb(COLORS["panel"]), hex_to_rgb(COLORS["line"]), 1)

    chart = (240, 310, 1060, 650)
    y_min, y_max = 20, 100
    def y_scale(v):
        return chart[3] - (v - y_min) / (y_max - y_min) * (chart[3] - chart[1])

    # axes/grid
    for tick in [20, 40, 60, 80, 100]:
        y = y_scale(tick)
        draw.line((chart[0], y, chart[2], y), fill="#E4DED4", width=1)
        draw.text((chart[0] - 42, y - 8), str(tick), font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))
    draw.line((chart[0], chart[1], chart[0], chart[3]), fill="#CFC8BA", width=2)
    draw.line((chart[0], chart[3], chart[2], chart[3]), fill="#CFC8BA", width=2)
    draw.text((135, 474), "Final Mark (%)", font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))

    groups = ["Consistent", "Recovering", "Cramming", "Silent"]
    cols = ["#35A19D", "#5B8FF9", "#FF8E57", "#EF5350"]
    x_positions = [350, 540, 730, 920]
    for group, x, col in zip(groups, x_positions, cols):
        vals = sorted(box_df.loc[box_df["Engagement_Group"] == group, "Final_Mark_Percent"].tolist())
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        vmin, vmax = min(vals), max(vals)
        box_w = 95
        draw.line((x, y_scale(vmin), x, y_scale(q1)), fill=hex_to_rgb(col), width=4)
        draw.line((x, y_scale(q3), x, y_scale(vmax)), fill=hex_to_rgb(col), width=4)
        draw.line((x - 34, y_scale(vmin), x + 34, y_scale(vmin)), fill=hex_to_rgb(col), width=4)
        draw.line((x - 34, y_scale(vmax), x + 34, y_scale(vmax)), fill=hex_to_rgb(col), width=4)
        draw_round_rect(draw, (x - box_w / 2, y_scale(q3), x + box_w / 2, y_scale(q1)), 7, hex_to_rgb(col), outline=hex_to_rgb(col), width=2)
        draw.line((x - box_w / 2, y_scale(med), x + box_w / 2, y_scale(med)), fill=hex_to_rgb(COLORS["text"]), width=4)
        draw.ellipse((x - 5, y_scale(np.mean(vals)) - 5, x + 5, y_scale(np.mean(vals)) + 5), fill="white", outline=hex_to_rgb(COLORS["text"]), width=2)
        draw.text((x - 42, chart[3] + 35), group, font=FONT_TINY, fill=hex_to_rgb(COLORS["text"]))
        draw.text((x - 48, chart[3] + 58), f"n={len(vals)} | median {int(round(med))}", font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))

    draw_round_rect(draw, (830, 330, 1040, 375), 5, None, hex_to_rgb(COLORS["amber"]), 2)
    draw.text((870, 345), "Silent = highest risk", font=FONT_SMALL_BOLD, fill="#B86E00")

    draw_round_rect(draw, (1225, 235, 1520, 490), 8, hex_to_rgb(COLORS["teal_light"]), "#A7E1DD")
    draw.text((1250, 270), "Data story", font=FONT_H2, fill=hex_to_rgb(COLORS["teal"]))
    draw_wrapped_text(draw, "Silent students show lower and more unstable final marks, while consistent students achieve stronger outcomes.", (1250, 325), 240, FONT_BODY_BOLD, hex_to_rgb(COLORS["text"]))
    img.save(IMG_DIR / "chart2_box_plot_final_marks.png", quality=95)


def draw_bezier(draw, p0, p1, p2, p3, fill, width):
    points = []
    for i in range(60):
        t = i / 59
        x = (1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t**2 * p2[0] + t**3 * p3[0]
        y = (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t**2 * p2[1] + t**3 * p3[1]
        points.append((x, y))
    draw.line(points, fill=fill, width=width, joint="curve")


def draw_sankey():
    img, draw = image_canvas("Student Journey Sankey Map", "Behaviour pathways move students toward success or academic risk")
    panel = (80, 210, 1190, 790)
    draw_round_rect(draw, panel, 8, hex_to_rgb(COLORS["panel"]), hex_to_rgb(COLORS["line"]), 1)

    x_profile, x_engage, x_outcome = 260, 630, 960
    profile_y = {"Strong Foundation": 350, "Moderate Foundation": 505, "Weak Foundation": 650}
    engage_y = {"Consistent": 345, "Recovering": 460, "Cramming": 575, "Silent": 690}
    outcome_y = {"Distinction": 350, "Credit": 485, "Pass": 610, "Fail": 735}

    color_map = {
        "Strong Foundation": "#35A19D",
        "Moderate Foundation": "#5B8FF9",
        "Weak Foundation": "#FF7A3D",
        "Consistent": "#35A19D",
        "Recovering": "#5B8FF9",
        "Cramming": "#FF7A3D",
        "Silent": "#EF5350",
    }

    def node(x, y, label, sub, outline):
        draw_round_rect(draw, (x - 68, y - 25, x + 68, y + 25), 6, "#FFFFFF", outline, 3)
        bbox = draw.textbbox((0, 0), label, font=FONT_TINY)
        draw.text((x - (bbox[2] - bbox[0]) / 2, y - 14), label, font=FONT_TINY, fill=hex_to_rgb(COLORS["text"]))
        bbox = draw.textbbox((0, 0), sub, font=FONT_TINY)
        draw.text((x - (bbox[2] - bbox[0]) / 2, y + 5), sub, font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))

    for profile, groups in profile_to_engagement.items():
        for group, v in groups.items():
            draw_bezier(draw, (x_profile + 70, profile_y[profile]), (420, profile_y[profile]), (460, engage_y[group]), (x_engage - 70, engage_y[group]), hex_to_rgb(color_map[profile]), max(2, v // 2))
    for group, outcomes in engagement_to_outcome.items():
        for outcome, v in outcomes.items():
            if v:
                draw_bezier(draw, (x_engage + 70, engage_y[group]), (745, engage_y[group]), (820, outcome_y[outcome]), (x_outcome - 70, outcome_y[outcome]), hex_to_rgb(color_map[group]), max(2, v // 2))

    for profile, y in profile_y.items():
        n = sum(profile_to_engagement[profile].values())
        node(x_profile, y, profile.replace(" Foundation", "\nFoundation"), f"n={n}", hex_to_rgb(color_map[profile]))
    for group, y in engage_y.items():
        n = sum(engagement_to_outcome[group].values())
        node(x_engage, y, group, f"n={n}", hex_to_rgb(color_map[group]))
    outcome_counts = {"Distinction": 59, "Credit": 12, "Pass": 15, "Fail": 34}
    outcome_cols = {"Distinction": COLORS["teal"], "Credit": COLORS["blue"], "Pass": COLORS["orange"], "Fail": COLORS["red"]}
    for outcome, y in outcome_y.items():
        node(x_outcome, y, outcome, f"n={outcome_counts[outcome]}", hex_to_rgb(outcome_cols[outcome]))

    draw_round_rect(draw, (1225, 235, 1520, 520), 8, "#FFF7EA", "#F0C987", 1)
    draw.text((1250, 270), "Data story", font=FONT_H2, fill="#B86E00")
    draw_wrapped_text(draw, "A weak foundation does not guarantee failure. The highest-risk path is weak foundation + silent / low LMS presence.", (1250, 325), 240, FONT_BODY_BOLD, hex_to_rgb(COLORS["text"]))
    img.save(IMG_DIR / "chart3_student_journey_sankey_map.png", quality=95)


def draw_network():
    img, draw = image_canvas("LMS Discussion Network Graph", "Isolated students need structured peer and lecturer support")
    panel = (80, 210, 1190, 790)
    draw_round_rect(draw, panel, 8, hex_to_rgb(COLORS["panel"]), hex_to_rgb(COLORS["line"]), 1)

    role_col = {
        "Tutor": "#111827",
        "Explainer": "#008080",
        "Collaborator": "#4E9F68",
        "Question asker": "#F9B233",
        "Quiet observer": "#EF5350",
    }
    coords = {row.Student: (180 + row.x * 830, 250 + row.y * 480) for _, row in nodes_df.iterrows()}
    roles = dict(zip(nodes_df["Student"], nodes_df["Role"]))

    for _, edge in edges_df.iterrows():
        p1, p2 = coords[edge["Source"]], coords[edge["Target"]]
        draw.line((p1[0], p1[1], p2[0], p2[1]), fill="#AAB4B9", width=int(edge["Weight"]))

    for _, row in nodes_df.iterrows():
        x, y = coords[row.Student]
        col = hex_to_rgb(role_col[row.Role])
        if row.Role == "Quiet observer":
            draw.ellipse((x - 26, y - 26, x + 26, y + 26), fill="#FFD6D1")
        radius = 18 if row.Student != "Tutor" else 20
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=col, outline="white", width=3)
        label = row.Student
        bbox = draw.textbbox((0, 0), label, font=FONT_TINY)
        draw.text((x - (bbox[2] - bbox[0]) / 2, y - 7), label, font=FONT_TINY, fill="white")

    # Legend
    draw_round_rect(draw, (880, 310, 1095, 500), 8, "#FFFFFF", "#D9D2C3", 1)
    draw.text((905, 340), "Node meaning", font=FONT_H2, fill=hex_to_rgb(COLORS["text"]))
    y = 385
    for role in ["Explainer", "Collaborator", "Question asker", "Quiet observer", "Tutor"]:
        draw.ellipse((908, y, 924, y + 16), fill=hex_to_rgb(role_col[role]))
        draw.text((935, y - 2), role, font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))
        y += 28

    draw_round_rect(draw, (1225, 235, 1520, 500), 8, hex_to_rgb(COLORS["teal_light"]), "#A7E1DD")
    draw.text((1250, 270), "Data story", font=FONT_H2, fill=hex_to_rgb(COLORS["teal"]))
    draw_wrapped_text(draw, "At-risk students may appear as isolated nodes, suggesting limited peer interaction and weak academic connection.", (1250, 325), 240, FONT_BODY_BOLD, hex_to_rgb(COLORS["text"]))
    img.save(IMG_DIR / "chart4_lms_discussion_network_graph.png", quality=95)


draw_heatmap()
draw_boxplot()
draw_sankey()
draw_network()


# ---------------------------------------------------------------------------
# 4) README and data dictionary
# ---------------------------------------------------------------------------

readme = """Learning Analytics for Early Intervention - Teacher Package

This package contains the simulated dataset and Python-generated images used for the presentation:
Learning Analytics for Early Intervention: Identifying At-Risk Students Before the Final Examination.

Project logic:
Past completed semesters:
Week 1-7 early indicators + final outcomes -> validate warning patterns

Current semester:
Week 1-7 early indicators only -> generate Early_Risk_Flag -> lecturer intervention

Important note:
Final_Mark_Percent and Final_Outcome are validation outcomes only. They are not used as early-warning inputs.

Files:
data/main_simulated_student_dataset.csv
data/ppt_heatmap_source_data.csv
data/ppt_boxplot_source_data.csv
data/ppt_sankey_source_data.csv
data/ppt_network_nodes.csv
data/ppt_network_edges.csv

python_generated_images/chart1_engagement_risk_heatmap.png
python_generated_images/chart2_box_plot_final_marks.png
python_generated_images/chart3_student_journey_sankey_map.png
python_generated_images/chart4_lms_discussion_network_graph.png

generate_learning_analytics_outputs.py
"""

data_dictionary = """Data Dictionary

main_simulated_student_dataset.csv
- Student_ID: anonymised student identifier.
- Semester: simulated semester label.
- Profile_Band: prior learning foundation group; Strong Foundation, Moderate Foundation, Weak Foundation.
- Attendance_Rate_W1_to_W7: early-semester attendance rate indicator.
- LMS_Views_W1_to_W7: early-semester LMS activity indicator.
- Quiz_Attempts_W1_to_W7: early-semester quiz participation indicator.
- Forum_Interactions_W1_to_W7: early-semester discussion activity indicator.
- Draft_Submitted_W1_to_W7: whether the student submitted an early assignment draft.
- Engagement_Group: Consistent, Recovering, Cramming, or Silent.
- Early_Risk_Flag: generated from Week 1-7 behavioural indicators only.
- Final_Mark_Percent: end-of-semester outcome used for validation only.
- Final_Outcome: Distinction, Credit, Pass, or Fail; used for validation only.

ppt_heatmap_source_data.csv
- Weekly engagement index by indicator from Week 1 to Week 14.

ppt_boxplot_source_data.csv
- Student-level final marks grouped by early engagement group.

ppt_sankey_source_data.csv
- Aggregated pathway counts from Profile -> Engagement Group -> Final Outcome.

ppt_network_nodes.csv
- LMS discussion network node list with role and chart coordinates.

ppt_network_edges.csv
- LMS discussion network edges and interaction weights.
"""

(BASE_DIR / "README.txt").write_text(readme, encoding="utf-8")
(BASE_DIR / "data_dictionary.txt").write_text(data_dictionary, encoding="utf-8")

# Copy the generator script into the final package.
script_source = Path(__file__)
(BASE_DIR / "generate_learning_analytics_outputs.py").write_text(script_source.read_text(encoding="utf-8"), encoding="utf-8")

zip_path = Path("/workspace/outputs/learning_analytics_teacher_package.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in BASE_DIR.rglob("*"):
        if path.is_file():
            zf.write(path, path.relative_to(BASE_DIR.parent))

print(f"Package created: {BASE_DIR}")
print(f"Zip file created: {zip_path}")
