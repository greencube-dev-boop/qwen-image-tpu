"""Desktop GUI for Multi-Account Google Colab TPU AI Studio."""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Optional

from PIL import Image, ImageOps, ImageTk

from catalog import ModelSpec, ParamSpec, get_model_spec, get_models_for_tab
from controller import StudioController


def get_app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


STAGE_LABELS: dict[str, str] = {
    "loading": "Session Loading",
    "session_loading": "Session Loading",
    "provisioning": "Session Loading",
    "installing_deps": "Installing Deps",
    "downloading_model": "Downloading Model",
    "converting_model": "Converting Model",
    "loading_model": "Loading Model",
    "testing_model": "Testing TPU",
    "ready": "Ready to Use",
    "busy": "Running Task",
    "error": "Error",
    "stopped": "Stopped",
}


def format_session_stage(sess: Any) -> str:
    label = STAGE_LABELS.get(getattr(sess, "state", ""), getattr(sess, "state", ""))
    task = getattr(sess, "current_job_label", "")
    detail = getattr(sess, "detail", "")
    if getattr(sess, "state", "") == "busy" and task:
        return f"{label}: {task}"
    if detail:
        return f"{label} ({detail[:48]})"
    return label


def _apply_dark_theme(root: tk.Tk) -> ttk.Style:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    bg = "#16181f"
    card = "#1f232d"
    field = "#282d39"
    fg = "#e8ecf4"
    muted = "#9aa4b8"
    accent = "#4c8bf5"
    accent_hover = "#629bff"
    border = "#333948"

    root.configure(bg=bg)
    style.configure(".", background=bg, foreground=fg, fieldbackground=field, bordercolor=border, font=("Segoe UI", 9))
    style.configure("TFrame", background=bg)
    style.configure("Card.TFrame", background=card, relief="flat")
    style.configure("TLabelframe", background=card, foreground=fg, bordercolor=border)
    style.configure("TLabelframe.Label", background=card, foreground=fg, font=("Segoe UI", 9, "bold"))
    style.configure("TLabel", background=bg, foreground=fg)
    style.configure("Card.TLabel", background=card, foreground=fg)
    style.configure("Muted.TLabel", background=card, foreground=muted)
    style.configure("TNotebook", background=bg, borderwidth=0)
    style.configure("TNotebook.Tab", background=card, foreground=muted, padding=(14, 7), font=("Segoe UI", 9, "bold"))
    style.map("TNotebook.Tab", background=[("selected", accent)], foreground=[("selected", "#ffffff")])
    style.configure("TButton", background=field, foreground=fg, padding=(10, 5), borderwidth=1)
    style.map("TButton", background=[("active", "#353c4d")])
    style.configure("Accent.TButton", background=accent, foreground="#ffffff", font=("Segoe UI", 9, "bold"), padding=(12, 6))
    style.map("Accent.TButton", background=[("active", accent_hover)])
    style.configure("TCheckbutton", background=card, foreground=fg)
    style.configure("Treeview", background=field, fieldbackground=field, foreground=fg, rowheight=24, borderwidth=0)
    style.configure("Treeview.Heading", background=card, foreground=fg, font=("Segoe UI", 9, "bold"))
    style.map("Treeview", background=[("selected", accent)], foreground=[("selected", "#ffffff")])
    style.configure("TEntry", fieldbackground=field, foreground=fg, insertcolor=fg)
    style.configure("TCombobox", fieldbackground=field, foreground=fg, background=card)
    style.map("TCombobox", fieldbackground=[("readonly", field)], selectbackground=[("readonly", accent)])
    return style


class TaskTabPanel(ttk.Frame):
    """Reusable task workspace tab (Image Creation, Image Edit, SVG Maker, or Enhancer)."""

    def __init__(
        self,
        parent: ttk.Notebook,
        app: "StudioApp",
        tab_key: str,
        show_prompts: bool = True,
        show_input_files: bool = False,
        multi_input: bool = False,
    ) -> None:
        super().__init__(parent)
        self.app = app
        self.controller = app.controller
        self.tab_key = tab_key
        self.show_prompts = show_prompts
        self.show_input_files = show_input_files
        self.multi_input = multi_input
        self.pool_key = "qwen_image" if tab_key in ("image_create", "image_edit") else (
            "svg" if tab_key == "svg_maker" else "enhancer"
        )

        self.models: list[ModelSpec] = get_models_for_tab(tab_key)
        self.model_var = tk.StringVar(value=self.models[0].id if self.models else "")
        self.model_spec_var = tk.StringVar(value="")
        self.target_session_var = tk.StringVar(value="Auto (any ready session)")
        self.session_status_var = tk.StringVar(value="Active Sessions: none")
        self.prompt_var = tk.StringVar()
        self.neg_prompt_var = tk.StringVar()
        self.param_vars: dict[str, tk.Variable] = {}
        self.param_specs: dict[str, ParamSpec] = {}
        self.input_files: list[str] = []
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._current_preview_path: str = ""
        self._current_output_paths: list[str] = []
        self._job_outputs: dict[str, tuple[str, list[str]]] = {}

        self._build_ui()
        self._rebuild_param_widgets()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=2)
        self.columnconfigure(1, weight=3)
        self.rowconfigure(1, weight=1)

        # Top Session & Model Bar
        top = ttk.LabelFrame(self, text="TPU Model & Session Control", padding=8)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=(8, 4))
        top.columnconfigure(1, weight=1)
        top.columnconfigure(4, weight=1)

        ttk.Label(top, text="Model (or HF Repo):", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, values=[m.id for m in self.models])
        self.model_combo.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.model_combo.bind("<<ComboboxSelected>>", lambda _e: self._rebuild_param_widgets())
        self.model_combo.bind("<FocusOut>", lambda _e: self._rebuild_param_widgets())

        ttk.Button(top, text="Start TPU Session", style="Accent.TButton", command=self.on_start_session).grid(
            row=0, column=2, padx=(0, 12)
        )

        ttk.Label(top, text="Target Active Session:", style="Card.TLabel").grid(row=0, column=3, sticky="w", padx=(0, 6))
        self.session_combo = ttk.Combobox(top, textvariable=self.target_session_var, state="readonly")
        self.session_combo.grid(row=0, column=4, sticky="ew")

        ttk.Label(top, textvariable=self.model_spec_var, style="Muted.TLabel").grid(
            row=1, column=0, columnspan=5, sticky="w", pady=(5, 0)
        )
        ttk.Label(top, textvariable=self.session_status_var, style="Muted.TLabel").grid(
            row=2, column=0, columnspan=5, sticky="w", pady=(2, 0)
        )

        # Left column: Prompts, Input Images, Dynamic Params
        left = ttk.Frame(self, style="Card.TFrame", padding=10)
        left.grid(row=1, column=0, sticky="nsew", padx=(8, 4), pady=(4, 8))
        left.columnconfigure(0, weight=1)

        row_idx = 0
        if self.show_prompts:
            ttk.Label(left, text="Prompt:", style="Card.TLabel").grid(row=row_idx, column=0, sticky="w")
            row_idx += 1
            self.prompt_entry = tk.Text(left, height=4, bg="#282d39", fg="#e8ecf4", insertbackground="#e8ecf4", relief="flat", wrap="word")
            self.prompt_entry.grid(row=row_idx, column=0, sticky="ew", pady=(2, 6))
            row_idx += 1

            ttk.Label(left, text="Negative Prompt:", style="Card.TLabel").grid(row=row_idx, column=0, sticky="w")
            row_idx += 1
            self.neg_entry = tk.Text(left, height=2, bg="#282d39", fg="#e8ecf4", insertbackground="#e8ecf4", relief="flat", wrap="word")
            self.neg_entry.grid(row=row_idx, column=0, sticky="ew", pady=(2, 8))
            row_idx += 1

        if self.show_input_files:
            inp_frame = ttk.LabelFrame(left, text="Input Image(s)", padding=6)
            inp_frame.grid(row=row_idx, column=0, sticky="ew", pady=(0, 8))
            inp_frame.columnconfigure(0, weight=1)
            row_idx += 1

            self.input_list = tk.Listbox(inp_frame, height=3, bg="#282d39", fg="#e8ecf4", relief="flat")
            self.input_list.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
            ttk.Button(inp_frame, text="Upload Image(s)...", command=self.on_add_inputs).grid(row=1, column=0, sticky="w")
            ttk.Button(inp_frame, text="Clear", command=self.on_clear_inputs).grid(row=1, column=1, sticky="e")

        self.params_frame = ttk.LabelFrame(left, text="Model Parameters", padding=8)
        self.params_frame.grid(row=row_idx, column=0, sticky="nsew", pady=(0, 10))
        left.rowconfigure(row_idx, weight=1)
        row_idx += 1

        ttk.Button(left, text="Generate on TPU (Enqueue)", style="Accent.TButton", command=self.on_generate).grid(
            row=row_idx, column=0, sticky="ew"
        )

        # Right column: Shared Queue + Generated List & Preview
        right = ttk.PanedWindow(self, orient=tk.VERTICAL)
        right.grid(row=1, column=1, sticky="nsew", padx=(4, 8), pady=(4, 8))

        q_frame = ttk.LabelFrame(right, text="TPU Generation Queue (Shared for Image Creation & Edit)" if self.pool_key == "qwen_image" else "TPU Generation Queue", padding=6)
        q_frame.columnconfigure(0, weight=1)
        q_frame.rowconfigure(0, weight=1)
        self.queue_tree = ttk.Treeview(
            q_frame,
            columns=("tab", "model", "session", "status", "progress"),
            show="headings",
            height=6,
        )
        for col, title, w in (
            ("tab", "Tab", 95),
            ("model", "Model", 170),
            ("session", "TPU Account", 140),
            ("status", "Status", 80),
            ("progress", "Progress", 90),
        ):
            self.queue_tree.heading(col, text=title)
            self.queue_tree.column(col, width=w, anchor="w")
        self.queue_tree.grid(row=0, column=0, sticky="nsew")

        q_btns = ttk.Frame(q_frame, style="Card.TFrame")
        q_btns.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(q_btns, text="Cancel Job", command=self.on_cancel_job).pack(side="left", padx=(0, 6))
        ttk.Button(q_btns, text="Clear Finished", command=self.on_clear_completed).pack(side="left")

        g_frame = ttk.LabelFrame(right, text="Generated Outputs (Click item to view)", padding=6)
        g_frame.columnconfigure(0, weight=2)
        g_frame.columnconfigure(1, weight=3)
        g_frame.rowconfigure(0, weight=1)

        self.gallery_tree = ttk.Treeview(g_frame, columns=("time", "model", "file"), show="headings", height=7)
        for col, title, w in (("time", "Time", 65), ("model", "Model", 130), ("file", "File", 130)):
            self.gallery_tree.heading(col, text=title)
            self.gallery_tree.column(col, width=w, anchor="w")
        self.gallery_tree.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.gallery_tree.bind("<<TreeviewSelect>>", self.on_gallery_select)

        prev_box = ttk.Frame(g_frame, style="Card.TFrame", padding=4)
        prev_box.grid(row=0, column=1, sticky="nsew")
        prev_box.columnconfigure(0, weight=1)
        prev_box.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(prev_box, text="Click a generated item\nto preview here", style="Muted.TLabel", anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        p_btns = ttk.Frame(prev_box, style="Card.TFrame")
        p_btns.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.preview_path_label = ttk.Label(p_btns, text="", style="Muted.TLabel")
        self.preview_path_label.pack(side="left", fill="x", expand=True)
        ttk.Button(p_btns, text="Open Folder", command=self.on_open_output_folder).pack(side="right")

        right.add(q_frame, weight=2)
        right.add(g_frame, weight=3)

    def select_model(self, model_id: str) -> None:
        self.model_var.set(model_id)
        self._rebuild_param_widgets()

    def _current_spec(self) -> ModelSpec:
        mid = self.model_var.get().strip()
        try:
            return get_model_spec(mid, tab=self.tab_key)
        except (KeyError, ValueError):
            return ModelSpec(id=mid or "custom", task_group=self.pool_key, source=mid or "custom")

    def _rebuild_param_widgets(self) -> None:
        for child in self.params_frame.winfo_children():
            child.destroy()
        self.param_vars.clear()
        self.param_specs.clear()

        spec = self._current_spec()
        self.model_spec_var.set(f"Model Spec: {spec.display_name}  |  Source: {spec.source}  |  Group: {spec.task_group}")
        self.params_frame.columnconfigure(1, weight=1)

        for idx, p in enumerate(spec.params):
            self.param_specs[p.name] = p
            label_text = p.name.replace("_", " ").title() + ":"
            ttk.Label(self.params_frame, text=label_text, style="Card.TLabel").grid(
                row=idx, column=0, sticky="w", padx=(0, 8), pady=2
            )
            if p.param_type is bool:
                var: tk.Variable = tk.BooleanVar(value=bool(p.default))
                ttk.Checkbutton(self.params_frame, variable=var).grid(row=idx, column=1, sticky="w", pady=2)
            elif p.choices:
                var = tk.StringVar(value=str(p.default if p.default is not None else p.choices[0]))
                ttk.Combobox(
                    self.params_frame,
                    textvariable=var,
                    values=[str(c) for c in p.choices],
                    state="readonly",
                ).grid(row=idx, column=1, sticky="ew", pady=2)
            elif p.param_type in (int, float) and p.min_val is not None and p.max_val is not None:
                var = tk.StringVar(value=str(p.default if p.default is not None else p.min_val))
                inc = p.step if p.step is not None else (0.5 if p.param_type is float else 1)
                ttk.Spinbox(
                    self.params_frame,
                    textvariable=var,
                    from_=p.min_val,
                    to=p.max_val,
                    increment=inc,
                ).grid(row=idx, column=1, sticky="ew", pady=2)
            else:
                var = tk.StringVar(value=str(p.default if p.default is not None else ""))
                ttk.Entry(self.params_frame, textvariable=var).grid(row=idx, column=1, sticky="ew", pady=2)
            self.param_vars[p.name] = var

    def _collect_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for name, var in self.param_vars.items():
            spec = self.param_specs.get(name)
            val = var.get()
            if spec and spec.param_type is int:
                try:
                    params[name] = int(float(val))
                except ValueError:
                    params[name] = spec.default
            elif spec and spec.param_type is float:
                try:
                    params[name] = float(val)
                except ValueError:
                    params[name] = spec.default
            elif spec and spec.param_type is bool:
                params[name] = bool(val)
            else:
                params[name] = val

        if self.show_prompts:
            prompt_txt = self.prompt_entry.get("1.0", "end-1c").strip()
            if not prompt_txt and self.prompt_var.get().strip():
                prompt_txt = self.prompt_var.get().strip()
            params["prompt"] = prompt_txt
            neg_txt = self.neg_entry.get("1.0", "end-1c").strip()
            if not neg_txt and self.neg_prompt_var.get().strip():
                neg_txt = self.neg_prompt_var.get().strip()
            params["negative_prompt"] = neg_txt
        return params

    def _selected_account(self) -> Optional[str]:
        sel = self.target_session_var.get().strip()
        if not sel or sel.startswith("Auto"):
            return None
        return sel.split(" | ")[0].strip()

    def on_start_session(self) -> None:
        model_id = self.model_var.get().strip()
        if not model_id:
            messagebox.showwarning("Model Required", "Select or enter a model ID first.")
            return
        try:
            acct = self.controller.start_session(model_id, tab=self.tab_key, init_params=self._collect_params())
            self.app.set_status(f"Starting TPU v5e1 session on {acct} for {model_id}...")
            self.app.refresh_now()
        except Exception as exc:
            messagebox.showerror("Cannot Start TPU Session", str(exc))

    def on_add_inputs(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select Input Image(s)",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")],
        )
        if not paths:
            return
        if not self.multi_input:
            self.input_files = [paths[0]]
        else:
            for p in paths:
                if p not in self.input_files:
                    self.input_files.append(p)
        self._refresh_input_listbox()

    def on_clear_inputs(self) -> None:
        self.input_files.clear()
        self._refresh_input_listbox()

    def _refresh_input_listbox(self) -> None:
        if not hasattr(self, "input_list"):
            return
        self.input_list.delete(0, tk.END)
        for p in self.input_files:
            self.input_list.insert(tk.END, Path(p).name)

    def on_generate(self) -> None:
        model_id = self.model_var.get().strip()
        params = self._collect_params()
        if self.show_input_files and not self.input_files and self.tab_key in ("svg_maker", "enhancer", "image_edit"):
            # Allow prompt-only image_edit tests if no image required explicitly, warn only interactively if desired
            pass
        job = self.controller.submit_job(
            tab=self.tab_key,
            model_id=model_id,
            params=params,
            input_files=list(self.input_files),
            preferred_account=self._selected_account(),
        )
        self.app.set_status(f"Queued {model_id} job {job.id[:8]}")
        self.app.refresh_now()

    def on_cancel_job(self) -> None:
        sel = self.queue_tree.selection()
        if not sel:
            return
        for jid in sel:
            self.controller.cancel_job(jid)
        self.app.refresh_now()

    def on_clear_completed(self) -> None:
        self.controller.job_queue.clear_completed()
        self.app.refresh_now()

    def on_gallery_select(self, _event: Any) -> None:
        sel = self.gallery_tree.selection()
        if not sel:
            return
        jid = sel[0]
        info = self._job_outputs.get(jid)
        if not info:
            return
        preview_path, outputs = info
        self._current_output_paths = list(outputs)
        target = preview_path if preview_path and Path(preview_path).exists() else (outputs[0] if outputs else "")
        self._current_preview_path = target
        if not target or not Path(target).exists():
            self.preview_label.configure(image="", text="Output file missing on disk")
            return
        try:
            with Image.open(target) as im:
                rgb = ImageOps.contain(im.convert("RGB"), (360, 280))
                self._preview_photo = ImageTk.PhotoImage(rgb)
            self.preview_label.configure(image=self._preview_photo, text="")
            names = ", ".join(Path(p).name for p in outputs)
            self.preview_path_label.configure(text=names)
        except Exception as exc:
            self.preview_label.configure(image="", text=f"Preview unavailable: {exc}")

    def on_open_output_folder(self) -> None:
        folder = Path(self.controller.settings.output_dir) / self.tab_key
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(folder)])

    def refresh(self) -> None:
        # Refresh matching active sessions dropdown + granular live session stage/task banner
        sessions = self.controller.session_pool.list_sessions(task_group=self.pool_key)
        opts = ["Auto (any ready session)"] + [
            f"{s.account} | {s.model_id} | {format_session_stage(s)}"
            for s in sessions
        ]
        prev_acct = self._selected_account()
        self.session_combo["values"] = opts
        if prev_acct:
            matched = next((o for o in opts if o.startswith(prev_acct + " | ")), opts[0])
            self.target_session_var.set(matched)
        elif self.target_session_var.get() not in opts:
            self.target_session_var.set(opts[0])

        if sessions:
            summary = " | ".join(f"{s.account}: {format_session_stage(s)}" for s in sessions)
            self.session_status_var.set(f"Active TPU Sessions: {summary}")
        else:
            self.session_status_var.set("Active TPU Sessions: none (click Start TPU Session)")

        # Refresh shared queue tree (image_create + image_edit share qwen_image pool)
        prev_q_sel = self.queue_tree.selection()
        self.queue_tree.delete(*self.queue_tree.get_children())
        jobs = self.controller.job_queue.list_jobs(pool=self.pool_key)
        for job in jobs:
            pct = f"{job.progress:.0f}%" if job.progress is not None else (job.detail[:14] if job.detail else "-")
            self.queue_tree.insert(
                "",
                tk.END,
                iid=job.id,
                values=(job.tab, job.model_id, job.assigned_account or "-", job.status, pct),
            )
        for iid in prev_q_sel:
            if self.queue_tree.exists(iid):
                self.queue_tree.selection_add(iid)

        # Refresh generated list for this tab (newest first)
        prev_g_sel = self.gallery_tree.selection()
        self.gallery_tree.delete(*self.gallery_tree.get_children())
        self._job_outputs.clear()
        completed = self.controller.list_generated(tab=self.tab_key)
        for job in completed:
            ts = datetime.fromtimestamp(job.completed_at or job.created_at).strftime("%H:%M:%S")
            fname = Path(job.output_paths[0]).name if job.output_paths else ""
            self._job_outputs[job.id] = (job.preview_path, job.output_paths)
            self.gallery_tree.insert("", tk.END, iid=job.id, values=(ts, job.model_id, fname))
        for iid in prev_g_sel:
            if self.gallery_tree.exists(iid):
                self.gallery_tree.selection_add(iid)


class AccountManagerPanel(ttk.Frame):
    """TPU-only Colab account & active session manager (modeled after anime-down)."""

    def __init__(self, parent: ttk.Notebook, app: "StudioApp") -> None:
        super().__init__(parent, padding=10)
        self.app = app
        self.controller = app.controller
        self._build_ui()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        info = ttk.Label(
            self,
            text="TPU-Only Runtime Policy (Colab v5e-1 / torch_tpu) — Track per-account loaded model & stop sessions anytime.",
        )
        info.grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.tree = ttk.Treeview(
            self,
            columns=("enabled", "account", "token", "model", "state", "task", "quota"),
            show="headings",
        )
        for col, title, w in (
            ("enabled", "On", 40),
            ("account", "Account", 175),
            ("token", "Availability", 125),
            ("model", "Loaded Model", 160),
            ("state", "TPU Session Stage", 210),
            ("task", "Running Queued Task", 190),
            ("quota", "TPU Quota / Last Check", 150),
        ):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=w, anchor="w")
        self.tree.grid(row=1, column=0, sticky="nsew")

        btns = ttk.Frame(self, padding=(0, 8, 0, 0))
        btns.grid(row=2, column=0, sticky="ew")
        ttk.Button(btns, text="Refresh", command=self.on_refresh).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Toggle Enabled", command=self.on_toggle).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Reset Unavailable", command=self.on_reset_unavailable).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Check TPU Quota", command=self.on_check_quota).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Add Account", command=self.on_add).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Remove Account", command=self.on_remove).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="View Debug Log", command=self.on_view_logs).pack(side="left", padx=(0, 12))
        ttk.Button(btns, text="Stop Active TPU Session", style="Accent.TButton", command=self.on_stop_session).pack(side="right")

    def _selected_email(self) -> Optional[str]:
        sel = self.tree.selection()
        return sel[0] if sel else None

    def on_refresh(self) -> None:
        self.controller.refresh_accounts()
        self.refresh()

    def on_toggle(self) -> None:
        email = self._selected_email()
        if email:
            self.controller.toggle_account(email)
            self.refresh()

    def on_check_quota(self) -> None:
        email = self._selected_email()
        if email:
            self.controller.check_tpu_quota(email)
            self.refresh()

    def on_add(self) -> None:
        email = simpledialog.askstring("Add Colab Account", "Enter Google account email:")
        if email and email.strip():
            self.controller.add_account(email.strip())

    def on_remove(self) -> None:
        email = self._selected_email()
        if email and messagebox.askyesno("Remove Account", f"Remove Colab account {email}?"):
            self.controller.remove_account(email)
            self.refresh()

    def on_reset_unavailable(self) -> None:
        self.controller.reset_unavailable_accounts()
        self.app.set_status("Cleared round-unavailable account markers.")
        self.refresh()

    def on_view_logs(self) -> None:
        win = tk.Toplevel(self)
        win.title("TPU Studio Debug Log (Local + Colab Worker)")
        win.geometry("960x560")
        win.configure(bg="#16181f")

        txt = tk.Text(win, bg="#111318", fg="#dce3f0", font=("Consolas", 9), wrap="none")
        txt.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        def _reload() -> None:
            txt.delete("1.0", tk.END)
            txt.insert("1.0", self.controller.read_recent_logs(500) or "(Log is empty)")
            txt.see(tk.END)

        bar = ttk.Frame(win, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="Refresh Log", command=_reload).pack(side="left", padx=(0, 6))
        ttk.Button(
            bar,
            text="Open Logs Folder",
            command=lambda: os.startfile(str(self.controller.log_path.parent)) if sys.platform == "win32" else None,
        ).pack(side="left")
        _reload()

    def on_stop_session(self) -> None:
        email = self._selected_email()
        if not email:
            messagebox.showinfo("No Selection", "Select an account whose active TPU session should be stopped.")
            return
        ok, msg = self.controller.stop_session(email)
        self.app.set_status(f"Stopped TPU session on {email}: {msg if ok else 'failed'}")
        self.app.refresh_now()

    def refresh(self) -> None:
        prev = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        for acct in self.controller.accounts:
            email = acct["email"]
            sess = self.controller.session_pool.get(email)
            on_mark = "[x]" if acct.get("enabled", True) else "[ ]"
            if acct.get("unavailable"):
                reason = acct.get("unavailable_reason") or "failed"
                avail_txt = f"Unavailable ({reason[:28]})"
            elif acct.get("has_token"):
                avail_txt = "Available"
            else:
                avail_txt = "No Token"
            model_txt = sess.model_id if sess else "-"
            stage_txt = format_session_stage(sess) if sess else "idle"
            task_txt = (sess.current_job_label if sess and sess.current_job_label else "-")
            quota_txt = acct.get("quota_text", "")
            self.tree.insert(
                "",
                tk.END,
                iid=email,
                values=(on_mark, email, avail_txt, model_txt, stage_txt, task_txt, quota_txt),
            )
        for iid in prev:
            if self.tree.exists(iid):
                self.tree.selection_add(iid)


class SettingsPanel(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: "StudioApp") -> None:
        super().__init__(parent, padding=16)
        self.app = app
        self.controller = app.controller
        s = self.controller.settings

        self.out_var = tk.StringVar(value=s.output_dir)
        self.auto_start_var = tk.BooleanVar(value=s.auto_start_on_generate)
        self.max_sess_var = tk.StringVar(value=str(s.max_active_sessions))
        self.hbm_var = tk.StringVar(value=s.default_hbm_mode)
        self.te_var = tk.StringVar(value=s.default_te_mode)

        self._build_ui()

    def _build_ui(self) -> None:
        card = ttk.LabelFrame(self, text="TPU Studio Settings", padding=12)
        card.pack(fill="x", anchor="n")
        card.columnconfigure(1, weight=1)

        ttk.Label(card, text="Output Folder:", style="Card.TLabel").grid(row=0, column=0, sticky="w", pady=4, padx=(0, 8))
        ttk.Entry(card, textvariable=self.out_var).grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Button(card, text="Browse...", command=self._browse_dir).grid(row=0, column=2, padx=(6, 0), pady=4)

        ttk.Label(card, text="Max Active TPU Sessions:", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Spinbox(card, textvariable=self.max_sess_var, from_=1, to=10).grid(row=1, column=1, sticky="w", pady=4)

        ttk.Label(card, text="Default TPU HBM Mode:", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(card, textvariable=self.hbm_var, values=["resident", "hybrid", "streaming"], state="readonly").grid(
            row=2, column=1, sticky="w", pady=4
        )

        ttk.Label(card, text="Default Text Encoder Mode:", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(card, textvariable=self.te_var, values=["qint8", "bf16", "remote"], state="readonly").grid(
            row=3, column=1, sticky="w", pady=4
        )

        ttk.Checkbutton(
            card,
            text="Auto-start idle TPU account when Generate is clicked (if no matching session is active)",
            variable=self.auto_start_var,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 12))

        ttk.Button(card, text="Save Settings", style="Accent.TButton", command=self.on_save).grid(row=5, column=0, sticky="w")

    def _browse_dir(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.out_var.get())
        if chosen:
            self.out_var.set(chosen)

    def on_save(self) -> None:
        try:
            max_sess = max(1, int(self.max_sess_var.get()))
        except ValueError:
            max_sess = 3
        self.controller.update_settings(
            output_dir=self.out_var.get().strip(),
            auto_start_on_generate=bool(self.auto_start_var.get()),
            max_active_sessions=max_sess,
            default_hbm_mode=self.hbm_var.get(),
            default_te_mode=self.te_var.get(),
        )
        self.app.set_status("Settings saved.")


class StudioApp:
    """Main Tkinter desktop window orchestrating all 6 tabs."""

    def __init__(self, root: tk.Tk, controller: StudioController, start_refresh_loop: bool = True) -> None:
        self.root = root
        self.controller = controller
        self.root.title("Colab TPU v5e-1 AI Studio")
        self.root.geometry("1260x820")
        self.root.minsize(1020, 680)
        _apply_dark_theme(self.root)

        self.status_var = tk.StringVar(value="Ready — Colab TPU v5e-1 only mode")
        self._last_seen_error: str = ""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=6, pady=(6, 0))

        self.task_panels: dict[str, TaskTabPanel] = {
            "image_create": TaskTabPanel(self.notebook, self, "image_create", show_prompts=True, show_input_files=False),
            "image_edit": TaskTabPanel(self.notebook, self, "image_edit", show_prompts=True, show_input_files=True, multi_input=True),
            "svg_maker": TaskTabPanel(self.notebook, self, "svg_maker", show_prompts=False, show_input_files=True, multi_input=False),
            "enhancer": TaskTabPanel(self.notebook, self, "enhancer", show_prompts=False, show_input_files=True, multi_input=False),
        }
        self.account_panel = AccountManagerPanel(self.notebook, self)
        self.settings_panel = SettingsPanel(self.notebook, self)

        self.notebook.add(self.task_panels["image_create"], text="Image Creation")
        self.notebook.add(self.task_panels["image_edit"], text="Image Edit")
        self.notebook.add(self.task_panels["svg_maker"], text="SVG Maker")
        self.notebook.add(self.task_panels["enhancer"], text="Enhancer")
        self.notebook.add(self.account_panel, text="Account Manager")
        self.notebook.add(self.settings_panel, text="Settings")

        status_bar = ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4))
        status_bar.pack(fill="x", side="bottom")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            self.controller.refresh_accounts()
        except Exception:
            pass
        self.refresh_now()
        if start_refresh_loop:
            self.root.after(400, self._refresh_loop)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def refresh_now(self) -> None:
        if self.controller.last_error and self.controller.last_error != self._last_seen_error:
            self._last_seen_error = self.controller.last_error
            self.set_status(self._last_seen_error)
        for panel in self.task_panels.values():
            panel.refresh()
        self.account_panel.refresh()

    def _refresh_loop(self) -> None:
        self.refresh_now()
        self.root.after(400, self._refresh_loop)

    def _on_close(self) -> None:
        self.set_status("Closing all active TPU sessions...")
        try:
            self.root.update_idletasks()
        except Exception:
            pass
        self.controller.shutdown(close_sessions=True)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    controller = StudioController(base_dir=get_app_base_dir(), start_dispatcher=True)
    atexit.register(controller.shutdown, True)
    StudioApp(root, controller, start_refresh_loop=True)
    root.mainloop()


if __name__ == "__main__":
    main()
