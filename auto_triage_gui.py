import random
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT_ROOT = Path(r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA")
ROUTER_DIR = PROJECT_ROOT / "stage1_router"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ROUTER_DIR))

import final_classifier1 as backend
from auto_triage import triage

FAMILY_LABELS = {
    "obstructive": "Obstructive Airway Disease",
    "pleural": "Pleural Pathology",
    "restrictive_ild": "Restrictive / ILD",
    "vascular": "Pulmonary Vascular",
    "infectious": "Infectious Respiratory",
    "neoplastic": "Neoplastic (CSI Image)",
    "healthy": "Healthy / Normal",
}

MANUAL_SPECIALISTS = {
    "Obstructive Airway Disease": ("obstructive", backend.run_obstructive),
    "Pleural Pathology": ("pleural", backend.run_pleural),
    "Restrictive / ILD": ("restrictive_ild", backend.run_ild),
    "Pulmonary Vascular": ("vascular", backend.run_vascular),
    "Infectious Respiratory": ("infectious", backend.run_infectious),
    "Neoplastic (CSI Image)": ("neoplastic", backend.run_neoplastic),
}

MODE_OPTIONS = ["Auto-Triage (Automatic)"] + list(MANUAL_SPECIALISTS.keys())

# Projector-Friendly Bright Clinical Theme
BG_MAIN = "#eef6ff"
BG_CARD = "#ffffff"
BG_INNER = "#f8fafc"
BORDER = "#cbd5e1"
TEXT_PRIMARY = "#0f172a"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748b"
ACCENT_BLUE = "#0284c7"
ACCENT_BLUE_HOV = "#0369a1"
ACCENT_TEAL = "#0d9488"
ACCENT_GREEN = "#059669"
ACCENT_AMBER = "#d97706"
LUNG_CORAL = "#fb7185"
LUNG_OUTLINE = "#e11d48"
BAR_TRACK = "#e2e8f0"

READY_QUOTES = [
    "Take a deep breath â€” DeepRespire is ready to listen!",
    "Inhale confidence, exhale doubts. Pick a file to begin!",
    "Your lungs work 20,000 times a day â€” let's give them a quick check-up!",
]

ANALYZING_QUOTES = [
    "Listening closely to every inhale & exhale...",
    "Tuning into the respiratory rhythm â€” hold your breath (just kidding, keep breathing!)...",
    "Running two-stage acoustic & specialist screening...",
]

HEALTHY_QUOTES = [
    "Breathe easy! Clear skies and happy lungs.",
    "Looking breezy â€” specialist sees healthy airwaves!",
    "Smooth sailing through the airways!",
]

FLAGGED_QUOTES = [
    "Routed & flagged â€” early screening keeps lungs smiling!",
    "Caught it early! Specialist module completed the check.",
    "Screening complete â€” ready for clinical review.",
]


class AutoTriageApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("DeepRespire  |  Automatic Two-Stage Pulmonary Screening")
        self.root.geometry("1100x840")
        self.root.minsize(980, 740)
        self.root.configure(bg=BG_MAIN)
        self.file_path: Path | None = None

        self._build_header()
        self._build_file_bar()
        self._build_cards()
        self._build_footer()

    def _draw_lung_logo(self, parent: tk.Frame, size: int = 92) -> tk.Canvas:
        """Draws a crisp, large anatomical lung illustration with trachea and bronchi."""
        c = tk.Canvas(parent, width=size, height=size, bg=BG_CARD, highlightthickness=0)
        s = size / 72.0

        def pts(coords):
            return [v * s for v in coords]

        left_lobe = [
            30, 17, 24, 14, 16, 20, 10, 34, 8, 50,
            12, 60, 24, 59, 31, 53, 31, 32,
        ]
        right_lobe = [
            42, 17, 48, 14, 56, 20, 62, 34, 64, 50,
            60, 60, 49, 59, 44, 52, 41, 44, 41, 32,
        ]

        c.create_polygon(pts(left_lobe), smooth=True, fill=LUNG_CORAL, outline=LUNG_OUTLINE, width=2.0)
        c.create_polygon(pts(right_lobe), smooth=True, fill=LUNG_CORAL, outline=LUNG_OUTLINE, width=2.0)

        # Trachea
        c.create_rectangle(33 * s, 5 * s, 39 * s, 27 * s, fill="#e0f2fe", outline="#0284c7", width=1.8)
        for y in (9, 13, 17, 21):
            c.create_line(33.5 * s, y * s, 38.5 * s, y * s, fill="#38bdf8", width=1.4)

        # Bronchi branches
        c.create_line(36 * s, 25 * s, 24 * s, 34 * s, fill="#0284c7", width=3.0, capstyle="round")
        c.create_line(24 * s, 34 * s, 17 * s, 30 * s, fill="#fff1f2", width=2.0, capstyle="round")
        c.create_line(24 * s, 34 * s, 16 * s, 43 * s, fill="#fff1f2", width=2.0, capstyle="round")
        c.create_line(24 * s, 34 * s, 23 * s, 48 * s, fill="#fff1f2", width=2.0, capstyle="round")

        c.create_line(36 * s, 25 * s, 48 * s, 34 * s, fill="#0284c7", width=3.0, capstyle="round")
        c.create_line(48 * s, 34 * s, 55 * s, 30 * s, fill="#fff1f2", width=2.0, capstyle="round")
        c.create_line(48 * s, 34 * s, 56 * s, 43 * s, fill="#fff1f2", width=2.0, capstyle="round")
        c.create_line(48 * s, 34 * s, 49 * s, 48 * s, fill="#fff1f2", width=2.0, capstyle="round")

        return c

    def _build_header(self):
        hdr = tk.Frame(self.root, bg=BG_CARD, padx=26, pady=12, highlightbackground=BORDER, highlightthickness=1)
        hdr.pack(fill="x")

        logo = self._draw_lung_logo(hdr, size=92)
        logo.pack(side="left", padx=(0, 18))

        title_col = tk.Frame(hdr, bg=BG_CARD)
        title_col.pack(side="left", fill="x", expand=True)

        top_row = tk.Frame(title_col, bg=BG_CARD)
        top_row.pack(fill="x")

        tk.Label(
            top_row,
            text="DeepRespire",
            font=("Segoe UI", 26, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
        ).pack(side="left")

        tk.Label(
            top_row,
            text="  AUTO-TRIAGE SYSTEM  ",
            font=("Segoe UI", 11, "bold"),
            fg="#ffffff",
            bg=ACCENT_BLUE,
            padx=12,
            pady=4,
        ).pack(side="left", padx=(14, 0), pady=(6, 0))

        tk.Label(
            title_col,
            text="Stage 1: Modality Gate + Acoustic Triage Router   \u2192   Stage 2: Specialist Pulmonary Classifier",
            font=("Segoe UI", 12),
            fg=TEXT_SECONDARY,
            bg=BG_CARD,
        ).pack(anchor="w", pady=(4, 0))

        pill = tk.Frame(hdr, bg="#ecfdf5", padx=14, pady=8, highlightbackground="#a7f3d0", highlightthickness=1)
        pill.pack(side="right", padx=(12, 0))
        tk.Label(
            pill,
            text="Healthy Lungs,\nHappy Smiles!",
            font=("Segoe UI", 11, "bold"),
            fg=ACCENT_GREEN,
            bg="#ecfdf5",
            justify="center",
        ).pack()

    def _build_file_bar(self):
        wrap = tk.Frame(self.root, bg=BG_MAIN, padx=26, pady=12)
        wrap.pack(fill="x")

        bar = tk.Frame(wrap, bg=BG_CARD, padx=12, pady=10, highlightbackground=BORDER, highlightthickness=1)
        bar.pack(fill="x")

        self.path_var = tk.StringVar(value="Select a respiratory audio file (.wav) or CSI image (.png / .jpg)...")
        tk.Entry(
            bar,
            textvariable=self.path_var,
            state="readonly",
            font=("Segoe UI", 12),
            bg=BG_INNER,
            fg=TEXT_PRIMARY,
            readonlybackground=BG_INNER,
            relief="flat",
            bd=8,
        ).pack(side="left", fill="x", expand=True, padx=(0, 12))

        tk.Button(
            bar,
            text="Browse File",
            command=self.browse_file,
            font=("Segoe UI", 12, "bold"),
            bg="#e2e8f0",
            fg=TEXT_PRIMARY,
            activebackground="#cbd5e1",
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            padx=18,
            pady=8,
            cursor="hand2",
        ).pack(side="left", padx=(0, 10))

        self.run_btn = tk.Button(
            bar,
            text="Run Analysis",
            command=self.start_analysis,
            font=("Segoe UI", 12, "bold"),
            bg=ACCENT_BLUE,
            fg="#ffffff",
            activebackground=ACCENT_BLUE_HOV,
            activeforeground="#ffffff",
            relief="flat",
            padx=22,
            pady=8,
            cursor="hand2",
        )
        self.run_btn.pack(side="left")

        # Mode Selector + Status Row
        ctrl_row = tk.Frame(wrap, bg=BG_MAIN)
        ctrl_row.pack(fill="x", pady=(8, 0))

        tk.Label(
            ctrl_row,
            text="Routing Mode:",
            font=("Segoe UI", 11, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_MAIN,
        ).pack(side="left", padx=(0, 8))

        self.mode_var = tk.StringVar(value=MODE_OPTIONS[0])
        self.mode_combo = ttk.Combobox(
            ctrl_row,
            textvariable=self.mode_var,
            values=MODE_OPTIONS,
            state="readonly",
            width=28,
            font=("Segoe UI", 11),
        )
        self.mode_combo.pack(side="left", padx=(0, 18))

        self.status_var = tk.StringVar(value=random.choice(READY_QUOTES))
        tk.Label(
            ctrl_row,
            textvariable=self.status_var,
            font=("Segoe UI", 11, "italic"),
            fg=ACCENT_TEAL,
            bg=BG_MAIN,
        ).pack(side="left")

    def _build_cards(self):
        body = tk.Frame(self.root, bg=BG_MAIN, padx=26)
        body.pack(fill="both", expand=True)

        # --- STAGE 1 CARD ---
        s1 = tk.Frame(body, bg=BG_CARD, padx=22, pady=14, highlightbackground=BORDER, highlightthickness=1)
        s1.pack(fill="x", pady=(0, 12))

        s1_hdr = tk.Frame(s1, bg=BG_CARD)
        s1_hdr.pack(fill="x")
        tk.Label(
            s1_hdr,
            text="STAGE 1  \u2022  SPECIALIST MODULE ROUTER",
            font=("Segoe UI", 11, "bold"),
            fg=ACCENT_BLUE,
            bg=BG_CARD,
        ).pack(side="left")

        self.s1_badge = tk.Label(
            s1_hdr,
            text="WAITING",
            font=("Segoe UI", 10, "bold"),
            fg=TEXT_SECONDARY,
            bg=BAR_TRACK,
            padx=12,
            pady=3,
        )
        self.s1_badge.pack(side="right")

        self.s1_family = tk.Label(
            s1,
            text="\u2014",
            font=("Segoe UI", 20, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
        )
        self.s1_family.pack(anchor="w", pady=(4, 2))

        self.s1_meta = tk.Label(
            s1,
            text="Router Engine: \u2014",
            font=("Segoe UI", 11),
            fg=TEXT_SECONDARY,
            bg=BG_CARD,
        )
        self.s1_meta.pack(anchor="w", pady=(0, 8))

        self.s1_bars_frame = tk.Frame(s1, bg=BG_CARD)
        self.s1_bars_frame.pack(fill="x")

        # --- STAGE 2 CARD ---
        s2 = tk.Frame(body, bg=BG_CARD, padx=22, pady=14, highlightbackground=BORDER, highlightthickness=1)
        s2.pack(fill="both", expand=True, pady=(0, 10))

        s2_hdr = tk.Frame(s2, bg=BG_CARD)
        s2_hdr.pack(fill="x")
        tk.Label(
            s2_hdr,
            text="STAGE 2  \u2022  SPECIALIST DIAGNOSTIC OUTPUT",
            font=("Segoe UI", 11, "bold"),
            fg=ACCENT_GREEN,
            bg=BG_CARD,
        ).pack(side="left")

        self.s2_cal_badge = tk.Label(
            s2_hdr,
            text="STANDBY",
            font=("Segoe UI", 10, "bold"),
            fg=TEXT_SECONDARY,
            bg=BAR_TRACK,
            padx=12,
            pady=3,
        )
        self.s2_cal_badge.pack(side="right")

        # Headline row (Prediction + Confidence)
        s2_top = tk.Frame(s2, bg=BG_INNER, padx=20, pady=12, highlightbackground=BORDER, highlightthickness=1)
        s2_top.pack(fill="x", pady=(8, 10))

        left_col = tk.Frame(s2_top, bg=BG_INNER)
        left_col.pack(side="left", fill="x", expand=True)
        tk.Label(left_col, text="PREDICTED CLASS", font=("Segoe UI", 10, "bold"), fg=TEXT_MUTED, bg=BG_INNER).pack(anchor="w")
        self.s2_pred = tk.Label(left_col, text="\u2014", font=("Segoe UI", 26, "bold"), fg=TEXT_PRIMARY, bg=BG_INNER)
        self.s2_pred.pack(anchor="w", pady=(2, 0))

        right_col = tk.Frame(s2_top, bg=BG_INNER)
        right_col.pack(side="right")
        tk.Label(right_col, text="CONFIDENCE", font=("Segoe UI", 10, "bold"), fg=TEXT_MUTED, bg=BG_INNER).pack(anchor="e")
        self.s2_conf = tk.Label(right_col, text="\u2014", font=("Segoe UI", 26, "bold"), fg=ACCENT_GREEN, bg=BG_INNER)
        self.s2_conf.pack(anchor="e", pady=(2, 0))

        # Class Probability Bars
        self.s2_bars_frame = tk.Frame(s2, bg=BG_CARD)
        self.s2_bars_frame.pack(fill="x", pady=(0, 6))

        # Compact Metadata inside Stage 2
        self.s2_meta = tk.Label(
            s2,
            text="",
            font=("Segoe UI", 11),
            fg=TEXT_SECONDARY,
            bg=BG_CARD,
            justify="left",
        )
        self.s2_meta.pack(anchor="w", pady=(4, 0))

    def _build_footer(self):
        ftr = tk.Frame(self.root, bg=BG_MAIN, padx=26, pady=6)
        ftr.pack(fill="x")
        tk.Label(
            ftr,
            text="DeepRespire  |  Connected to final_classifier1.py  |  6-Module Specialist Backend (Obstructive, Pleural, Restrictive/ILD, Vascular, Infectious, Neoplastic)",
            font=("Segoe UI", 10),
            fg=TEXT_MUTED,
            bg=BG_MAIN,
        ).pack(anchor="w")

    def _draw_prob_bars(self, container: tk.Frame, items: list[tuple[str, float]], accent_color: str):
        for w in container.winfo_children():
            w.destroy()

        for idx, (label, pct) in enumerate(items):
            row = tk.Frame(container, bg=BG_CARD)
            row.pack(fill="x", pady=4)

            is_top = idx == 0
            lbl_fg = TEXT_PRIMARY if is_top else TEXT_SECONDARY
            lbl_font = ("Segoe UI", 12, "bold") if is_top else ("Segoe UI", 11)

            tk.Label(row, text=label, width=25, anchor="w", font=lbl_font, fg=lbl_fg, bg=BG_CARD).pack(side="left")

            bar_w = 460
            bar_h = 18
            canvas = tk.Canvas(row, width=bar_w, height=bar_h, bg=BAR_TRACK, highlightthickness=0)
            canvas.pack(side="left", padx=(8, 14))

            fill_w = max(4, int((max(0.0, min(100.0, pct)) / 100.0) * bar_w)) if pct > 0 else 0
            bar_color = accent_color if is_top else "#94a3b8"
            if fill_w > 0:
                canvas.create_rectangle(0, 0, fill_w, bar_h, fill=bar_color, width=0)

            tk.Label(
                row,
                text=f"{pct:5.1f}%",
                width=7,
                anchor="e",
                font=("Consolas", 12, "bold" if is_top else "normal"),
                fg=lbl_fg,
                bg=BG_CARD,
            ).pack(side="left")

    def browse_file(self):
        default_dir = Path(r"C:\Users\supri\Desktop\DeepRespire_Demo")
        if not default_dir.exists():
            default_dir = Path(r"C:\Users\supri\Desktop\Seminar_Demo_Cases")
        path = filedialog.askopenfilename(
            title="Select Respiratory Audio (.wav) or CSI Image (.png / .jpg)",
            initialdir=str(default_dir) if default_dir.exists() else str(Path.home() / "Desktop"),
            filetypes=[("Supported Inputs", "*.wav *.png *.jpg *.jpeg *.bmp"), ("All Files", "*.*")],
        )
        if path:
            self.file_path = Path(path)
            self.path_var.set(str(self.file_path))
            self.status_var.set(f"Loaded {self.file_path.name} â€” ready for DeepRespire screening!")

    def start_analysis(self):
        if not self.file_path or not self.file_path.exists():
            messagebox.showwarning("No File Selected", "Please select a valid .wav or .png/.jpg file first.")
            return
        self.run_btn.config(state="disabled", text="Analyzing...")
        self.status_var.set(random.choice(ANALYZING_QUOTES))
        selected_mode = self.mode_var.get()
        threading.Thread(target=self._worker, args=(selected_mode,), daemon=True).start()

    def _worker(self, selected_mode: str):
        try:
            if selected_mode == MODE_OPTIONS[0]:
                res = triage(self.file_path)
            else:
                fam_key, fn = MANUAL_SPECIALISTS[selected_mode]
                specialist_out = fn(self.file_path)
                res = {
                    "file": self.file_path.name,
                    "stage1_router": {
                        "model": "Manual Specialist Selection",
                        "routed_family": fam_key,
                        "confidence": 1.0,
                        "manual": True,
                    },
                    "stage2_specialist": specialist_out,
                }
            self.root.after(0, self._show_result, res)
        except Exception as exc:
            self.root.after(0, self._show_error, str(exc))

    def _show_result(self, res: dict):
        # --- Populate Stage 1 ---
        s1 = res["stage1_router"]
        fam = s1["routed_family"]
        s1_conf = s1["confidence"] * 100.0
        is_manual = bool(s1.get("manual", False))

        self.s1_family.config(text=FAMILY_LABELS.get(fam, fam))
        self.s1_meta.config(text=f"Router Engine: {s1['model']}   |   Input: {res['file']}")

        if is_manual:
            self.s1_badge.config(text="MANUAL OVERRIDE  100%", fg="#ffffff", bg=ACCENT_TEAL)
            self._draw_prob_bars(self.s1_bars_frame, [(FAMILY_LABELS.get(fam, fam), 100.0)], ACCENT_TEAL)
        else:
            self.s1_badge.config(text=f"AUTO-ROUTED  {s1_conf:.1f}%", fg="#ffffff", bg=ACCENT_BLUE)
            if "all_probabilities" in s1:
                ranked_s1 = sorted(
                    [(FAMILY_LABELS.get(k, k), v * 100.0) for k, v in s1["all_probabilities"].items()],
                    key=lambda kv: kv[1],
                    reverse=True,
                )
                self._draw_prob_bars(self.s1_bars_frame, ranked_s1, ACCENT_BLUE)
            else:
                self._draw_prob_bars(self.s1_bars_frame, [(FAMILY_LABELS.get(fam, fam), 100.0)], ACCENT_BLUE)

        # --- Populate Stage 2 ---
        s2 = res["stage2_specialist"]
        is_healthy_pred = False
        if isinstance(s2, dict):
            pred = s2.get("prediction") or s2.get("predicted_class") or s2.get("label") or s2.get("diagnosis") or "Unknown"
            is_healthy_pred = any(w in str(pred).lower() for w in ("healthy", "normal"))
            prob_pct = s2.get("probability_percent")
            if prob_pct is None and "confidence" in s2:
                c = float(s2["confidence"])
                prob_pct = c * 100.0 if c <= 1.0 else c

            self.s2_pred.config(text=str(pred), fg=ACCENT_GREEN if is_healthy_pred else TEXT_PRIMARY)
            self.s2_conf.config(text=f"{float(prob_pct):.1f}%" if prob_pct is not None else "\u2014")

            is_cal = bool(s2.get("calibrated", False))
            cal_method = s2.get("calibration_method")
            if is_cal:
                badge_txt = f"CALIBRATED ({cal_method})" if cal_method else "CALIBRATED"
                self.s2_cal_badge.config(text=badge_txt, fg="#ffffff", bg=ACCENT_GREEN)
            else:
                self.s2_cal_badge.config(text="ENSEMBLE PROBABILITY", fg="#ffffff", bg=ACCENT_AMBER)

            probs_dict = s2.get("probabilities_percent") or s2.get("probabilities") or {}
            if isinstance(probs_dict, dict) and probs_dict:
                vals = list(probs_dict.values())
                scale = 100.0 if max(vals) <= 1.0 else 1.0
                ranked_s2 = sorted(
                    [(str(k), float(v) * scale) for k, v in probs_dict.items()],
                    key=lambda kv: kv[1],
                    reverse=True,
                )
                self._draw_prob_bars(self.s2_bars_frame, ranked_s2, ACCENT_GREEN)
            else:
                for w in self.s2_bars_frame.winfo_children():
                    w.destroy()

            meta_parts = []
            if s2.get("ensemble"):
                meta_parts.append(f"Inference: {s2['ensemble']}")
            if s2.get("fold_count"):
                meta_parts.append(f"Folds: {s2['fold_count']}")
            if s2.get("temperature") is not None:
                meta_parts.append(f"Temperature: {s2['temperature']}")
            self.s2_meta.config(text="   |   ".join(meta_parts))
        else:
            self.s2_pred.config(text=str(s2))
            self.s2_conf.config(text="\u2014")

        cheer = random.choice(HEALTHY_QUOTES if is_healthy_pred else FLAGGED_QUOTES)
        self.status_var.set(f"{cheer}  ({res['file']})")
        self.run_btn.config(state="normal", text="Run Analysis")

    def _show_error(self, msg: str):
        self.status_var.set("Oops â€” hit a small snag during inference.")
        self.run_btn.config(state="normal", text="Run Analysis")
        messagebox.showerror("DeepRespire Error", msg)


if __name__ == "__main__":
    root = tk.Tk()
    AutoTriageApp(root)
    root.mainloop()
