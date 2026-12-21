#!/usr/bin/env python
"""
DrugML Desktop GUI

A local Tkinter desktop interface for:
- Drug sensitivity prediction using trained models
- Background model training with live progress
- Model performance inspection
- Prediction history browsing/export/delete

This GUI uses the same Django settings, database, ML artifacts, and preprocessing
pipeline as the web application.

Run:
    python desktop_gui.py

Self-test (builds the UI and closes it):
    python desktop_gui.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import os
import queue
import sys
import threading
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'drugml.settings')

import django  # noqa: E402

django.setup()

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402
from tkinter.scrolledtext import ScrolledText  # noqa: E402

from django.contrib.auth.models import User  # noqa: E402
from django.db import connection  # noqa: E402
from django.db.models import Q  # noqa: E402

from dashboard.models import PredictionHistory  # noqa: E402
from ml_engine.model_loader import get_available_models, get_models_dir, load_metadata  # noqa: E402
from ml_engine.prediction import predict_drug_sensitivity  # noqa: E402
from ml_engine.train_models import train_and_save_all  # noqa: E402
from users.models import Profile  # noqa: E402


WEB_URL = 'http://127.0.0.1:8011/'

# Dark scientific theme
BG = '#070b1a'
PANEL = '#0f1636'
PANEL_LIGHT = '#141d46'
ACCENT = '#8b5cf6'
ACCENT_BRIGHT = '#a78bfa'
CYAN = '#06b6d4'
GREEN = '#22c55e'
AMBER = '#f59e0b'
RED = '#ef4444'
TEXT = '#e2e8f0'
MUTED = '#94a3b8'


def now_string() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def open_path(path: Path) -> None:
    """Open a folder/file using the OS default handler."""
    if not path.exists():
        return
    try:
        if os.name == 'nt':
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            webbrowser.open(path.as_uri())
    except Exception:
        pass


class DrugMLDesktop(tk.Tk):
    """Main Tkinter application window."""

    def __init__(self, selftest: bool = False) -> None:
        super().__init__()
        self.title('DrugML Desktop | Cancer Drug Sensitivity Research')
        self.geometry('1220x800')
        self.minsize(1000, 680)
        self.protocol('WM_DELETE_WINDOW', self._on_close)

        self.msg_queue: queue.Queue = queue.Queue()
        self.worker_busy = False
        self.selftest = selftest

        self._configure_style()
        self._build_ui()

        self._refresh_models()
        self._refresh_performance()
        self._refresh_history()

        self._set_status('Ready. Models and artifacts loaded from local project.', 0)
        self.after(120, self._poll_queue)

        if self.selftest:
            self.after(350, self.destroy)

    # ---------------- UI setup ----------------

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass

        style.configure('.', background=BG, foreground=TEXT, fieldbackground=PANEL, insertcolor=TEXT)
        style.configure('TFrame', background=BG)
        style.configure('Card.TFrame', background=PANEL, relief='flat', borderwidth=1)
        style.configure('Header.TFrame', background='#050817')

        style.configure('TLabel', background=BG, foreground=TEXT)
        style.configure('Card.TLabel', background=PANEL, foreground=TEXT)
        style.configure('Muted.TLabel', background=BG, foreground=MUTED)
        style.configure('CardMuted.TLabel', background=PANEL, foreground=MUTED)
        style.configure('Title.TLabel', background='#050817', foreground='#ffffff',
                        font=('Segoe UI', 21, 'bold'))
        style.configure('SubTitle.TLabel', background='#050817', foreground=MUTED,
                        font=('Segoe UI', 10))
        style.configure('Section.TLabel', background=PANEL, foreground=ACCENT_BRIGHT,
                        font=('Segoe UI', 12, 'bold'))
        style.configure('Score.TLabel', background=PANEL, foreground=GREEN,
                        font=('Segoe UI', 34, 'bold'))

        style.configure('TButton', background=PANEL_LIGHT, foreground=TEXT, borderwidth=1,
                        padding=(10, 7))
        style.map('TButton', background=[('active', ACCENT)], foreground=[('active', '#ffffff')])
        style.configure('Accent.TButton', background=ACCENT, foreground='#ffffff',
                        font=('Segoe UI', 10, 'bold'), padding=(12, 8))
        style.map('Accent.TButton', background=[('active', '#6d28d9')])
        style.configure('Danger.TButton', background='#3b1220', foreground='#fca5a5', padding=(10, 7))
        style.map('Danger.TButton', background=[('active', RED)])

        style.configure('TEntry', fieldbackground=PANEL, foreground=TEXT, borderwidth=1,
                        insertcolor=TEXT)
        style.configure('TCombobox', fieldbackground=PANEL, foreground=TEXT, borderwidth=1)
        style.configure('TCheckbutton', background=PANEL, foreground=TEXT)
        style.configure('TLabelframe', background=PANEL, foreground=TEXT, borderwidth=1)
        style.configure('TLabelframe.Label', background=PANEL, foreground=ACCENT_BRIGHT,
                        font=('Segoe UI', 10, 'bold'))

        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', background=PANEL_LIGHT, foreground=MUTED,
                        padding=(16, 9), font=('Segoe UI', 10, 'bold'))
        style.map('TNotebook.Tab',
                  background=[('selected', ACCENT)],
                  foreground=[('selected', '#ffffff')])

        style.configure('Treeview', background=PANEL, fieldbackground=PANEL, foreground=TEXT,
                        rowheight=26, borderwidth=0)
        style.configure('Treeview.Heading', background='#111a3a', foreground=ACCENT_BRIGHT,
                        font=('Segoe UI', 9, 'bold'))
        style.map('Treeview', background=[('selected', '#3b2f7a')])

        style.configure('TProgressbar', troughcolor=PANEL_LIGHT, background=CYAN, thickness=8)

    def _build_ui(self) -> None:
        # Header
        header = ttk.Frame(self, style='Header.TFrame', padding=(18, 12))
        header.pack(fill='x')

        title = ttk.Label(header, text='DrugML Desktop', style='Title.TLabel')
        title.pack(side='left')
        subtitle = ttk.Label(
            header,
            text='Local machine-learning console for cancer drug sensitivity research',
            style='SubTitle.TLabel',
        )
        subtitle.pack(side='left', padx=(16, 0), pady=(6, 0))

        actions = ttk.Frame(header, style='Header.TFrame')
        actions.pack(side='right')
        ttk.Button(actions, text='Open Web UI', command=self._open_web).pack(side='left', padx=4)
        ttk.Button(actions, text='Refresh Models', command=self._refresh_models).pack(side='left', padx=4)

        # Notebook
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill='both', expand=True, padx=14, pady=(10, 6))

        self.prediction_tab = ttk.Frame(self.notebook, padding=16)
        self.training_tab = ttk.Frame(self.notebook, padding=16)
        self.performance_tab = ttk.Frame(self.notebook, padding=16)
        self.history_tab = ttk.Frame(self.notebook, padding=16)
        self.about_tab = ttk.Frame(self.notebook, padding=16)

        self.notebook.add(self.prediction_tab, text='Prediction')
        self.notebook.add(self.training_tab, text='Model Training')
        self.notebook.add(self.performance_tab, text='Performance')
        self.notebook.add(self.history_tab, text='History')
        self.notebook.add(self.about_tab, text='About')

        self._build_prediction_tab()
        self._build_training_tab()
        self._build_performance_tab()
        self._build_history_tab()
        self._build_about_tab()

        # Status bar
        status_frame = ttk.Frame(self, padding=(14, 6))
        status_frame.pack(fill='x')
        self.status_var = tk.StringVar(value='Ready')
        ttk.Label(status_frame, textvariable=self.status_var, style='Muted.TLabel').pack(side='left')
        self.global_progress = ttk.Progressbar(status_frame, mode='determinate', length=220)
        self.global_progress.pack(side='right')

    def _build_prediction_tab(self) -> None:
        parent = self.prediction_tab
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        left = ttk.Frame(parent, style='Card.TFrame', padding=18)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        right = ttk.Frame(parent, style='Card.TFrame', padding=18)
        right.grid(row=0, column=1, sticky='nsew', padx=(10, 0))
        left.columnconfigure(1, weight=1)

        ttk.Label(left, text='Input Features', style='Section.TLabel').grid(
            row=0, column=0, columnspan=2, sticky='w', pady=(0, 12)
        )

        self.cosmic_var = tk.StringVar()
        self.drug_var = tk.StringVar()
        self.mutation_var = tk.StringVar(value='0')
        self.cnv_var = tk.StringVar(value='0')
        self.expression_var = tk.StringVar(value='5')
        self.interaction_var = tk.StringVar(value='0.5')
        self.model_var = tk.StringVar()
        self.username_var = tk.StringVar()
        self.save_var = tk.BooleanVar(value=False)

        fields = [
            ('COSMIC ID', self.cosmic_var, 1),
            ('Drug Name', self.drug_var, 2),
            ('Gene Mutation Level (0-1)', self.mutation_var, 3),
            ('Copy Number Variation (CNV)', self.cnv_var, 4),
            ('Gene Expression', self.expression_var, 5),
            ('Drug-Gene Interaction Score (0-1)', self.interaction_var, 6),
        ]
        for label, var, row in fields:
            ttk.Label(left, text=label, style='Card.TLabel').grid(row=row, column=0, sticky='w', pady=4)
            ttk.Entry(left, textvariable=var).grid(row=row, column=1, sticky='ew', pady=4, padx=(12, 0))

        ttk.Label(left, text='ML Model', style='Card.TLabel').grid(row=7, column=0, sticky='w', pady=4)
        self.model_combo = ttk.Combobox(left, textvariable=self.model_var, state='readonly')
        self.model_combo.grid(row=7, column=1, sticky='ew', pady=4, padx=(12, 0))

        ttk.Label(left, text='Django Username (for saving)', style='Card.TLabel').grid(
            row=8, column=0, sticky='w', pady=4
        )
        ttk.Entry(left, textvariable=self.username_var).grid(row=8, column=1, sticky='ew', pady=4, padx=(12, 0))
        ttk.Checkbutton(
            left, text='Save prediction to SQLite history', variable=self.save_var, style='TCheckbutton'
        ).grid(row=9, column=0, columnspan=2, sticky='w', pady=(8, 4))

        buttons = ttk.Frame(left, style='Card.TFrame')
        buttons.grid(row=10, column=0, columnspan=2, sticky='ew', pady=(16, 0))
        self.predict_button = ttk.Button(buttons, text='Predict Sensitivity', style='Accent.TButton',
                                         command=self._on_predict)
        self.predict_button.pack(side='left')
        ttk.Button(buttons, text='Clear', command=self._clear_prediction).pack(side='left', padx=8)

        ttk.Label(right, text='Prediction Result', style='Section.TLabel').pack(anchor='w')
        self.score_var = tk.StringVar(value='—')
        self.score_label = ttk.Label(right, textvariable=self.score_var, style='Score.TLabel')
        self.score_label.pack(anchor='w', pady=(12, 2))
        self.interpretation_var = tk.StringVar(value='Fill the form and click Predict Sensitivity.')
        ttk.Label(right, textvariable=self.interpretation_var, style='CardMuted.TLabel',
                  wraplength=470, justify='left').pack(anchor='w', pady=(0, 12))

        self.result_text = ScrolledText(
            right, height=17, wrap='word', bg=PANEL_LIGHT, fg=TEXT,
            insertbackground=TEXT, font=('Consolas', 10), relief='flat', padx=10, pady=10
        )
        self.result_text.pack(fill='both', expand=True)
        self.result_text.configure(state='disabled')
        self.result_text.tag_configure('label', foreground=ACCENT_BRIGHT)
        self.result_text.tag_configure('good', foreground=GREEN)
        self.result_text.tag_configure('poor', foreground='#fca5a5')
        self.result_text.tag_configure('avg', foreground=AMBER)
        self.result_text.tag_configure('muted', foreground=MUTED)

        ttk.Label(
            right,
            text='Research estimate only — not clinically validated. Do not use for prescribing treatment.',
            style='CardMuted.TLabel', wraplength=470, justify='left'
        ).pack(anchor='w', pady=(10, 0))

    def _build_training_tab(self) -> None:
        parent = self.training_tab
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        top = ttk.Frame(parent, style='Card.TFrame', padding=14)
        top.grid(row=0, column=0, sticky='ew')
        ttk.Label(top, text='Train all six regression models in a background thread.',
                  style='Card.TLabel').pack(side='left')
        self.train_button = ttk.Button(top, text='Train All Models', style='Accent.TButton',
                                       command=self._on_train)
        self.train_button.pack(side='right', padx=8)
        ttk.Button(top, text='Clear Log', command=self._clear_train_log).pack(side='right')

        self.train_progress = ttk.Progressbar(parent, mode='determinate')
        self.train_progress.grid(row=0, column=0, sticky='sew', pady=(72, 0), padx=14)

        log_card = ttk.Frame(parent, style='Card.TFrame', padding=14)
        log_card.grid(row=1, column=0, sticky='nsew', pady=(12, 0))
        log_card.columnconfigure(0, weight=1)
        log_card.rowconfigure(1, weight=1)
        ttk.Label(log_card, text='Training Log', style='Section.TLabel').grid(row=0, column=0, sticky='w')
        self.train_log = ScrolledText(
            log_card, height=22, wrap='word', bg=PANEL_LIGHT, fg=TEXT,
            insertbackground=TEXT, font=('Consolas', 10), relief='flat', padx=10, pady=10
        )
        self.train_log.grid(row=1, column=0, sticky='nsew', pady=(10, 0))
        self._log('Training console ready. Models currently stored in trained_models/.', 'train')

    def _build_performance_tab(self) -> None:
        parent = self.performance_tab
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        top = ttk.Frame(parent, style='Card.TFrame', padding=14)
        top.grid(row=0, column=0, sticky='ew')
        self.best_model_var = tk.StringVar(value='Best model: —')
        ttk.Label(top, textvariable=self.best_model_var, style='Section.TLabel').pack(side='left')
        ttk.Button(top, text='Refresh', command=self._refresh_performance).pack(side='right', padx=6)
        ttk.Button(top, text='Open Plots Folder', command=self._open_plots).pack(side='right')
        ttk.Button(top, text='Open Models Folder', command=self._open_models).pack(side='right', padx=6)

        table_card = ttk.Frame(parent, style='Card.TFrame', padding=14)
        table_card.grid(row=1, column=0, sticky='nsew', pady=(12, 0))
        table_card.columnconfigure(0, weight=1)
        table_card.rowconfigure(1, weight=1)

        columns = ('model', 'r2', 'mse', 'mae', 'rmse', 'time', 'best')
        self.perf_tree = ttk.Treeview(table_card, columns=columns, show='headings', height=14)
        headings = {
            'model': ('Model', 210),
            'r2': ('R² Score', 110),
            'mse': ('MSE', 110),
            'mae': ('MAE', 110),
            'rmse': ('RMSE', 110),
            'time': ('Time (s)', 100),
            'best': ('Best', 80),
        }
        for col, (text, width) in headings.items():
            self.perf_tree.heading(col, text=text)
            self.perf_tree.column(col, width=width, anchor='center')
        self.perf_tree.column('model', anchor='w')

        scrollbar = ttk.Scrollbar(table_card, orient='vertical', command=self.perf_tree.yview)
        self.perf_tree.configure(yscrollcommand=scrollbar.set)
        self.perf_tree.grid(row=1, column=0, sticky='nsew')
        scrollbar.grid(row=1, column=1, sticky='ns')

    def _build_history_tab(self) -> None:
        parent = self.history_tab
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        filters = ttk.Frame(parent, style='Card.TFrame', padding=14)
        filters.grid(row=0, column=0, sticky='ew')
        ttk.Label(filters, text='Username', style='Card.TLabel').pack(side='left')
        self.history_user_var = tk.StringVar()
        ttk.Entry(filters, textvariable=self.history_user_var, width=18).pack(side='left', padx=(6, 14))
        ttk.Label(filters, text='Search', style='Card.TLabel').pack(side='left')
        self.history_search_var = tk.StringVar()
        ttk.Entry(filters, textvariable=self.history_search_var, width=28).pack(side='left', padx=(6, 14))
        ttk.Button(filters, text='Refresh', command=self._refresh_history).pack(side='left', padx=4)
        ttk.Button(filters, text='Export CSV', command=self._export_history_csv).pack(side='left', padx=4)
        ttk.Button(filters, text='Delete Selected', style='Danger.TButton',
                   command=self._delete_selected_history).pack(side='left', padx=4)

        note = ttk.Label(
            parent,
            text='History is loaded directly from the local SQLite database used by the web app.',
            style='Muted.TLabel'
        )
        note.grid(row=1, column=0, sticky='w', pady=(10, 4))

        table_card = ttk.Frame(parent, style='Card.TFrame', padding=14)
        table_card.grid(row=2, column=0, sticky='nsew')
        table_card.columnconfigure(0, weight=1)
        table_card.rowconfigure(1, weight=1)

        columns = ('id', 'date', 'user', 'drug', 'cosmic', 'model', 'z', 'interpretation')
        self.history_tree = ttk.Treeview(table_card, columns=columns, show='headings', height=16)
        headings = {
            'id': ('ID', 60), 'date': ('Date', 150), 'user': ('User', 120),
            'drug': ('Drug', 140), 'cosmic': ('COSMIC ID', 130),
            'model': ('Model', 150), 'z': ('Z-score', 100),
            'interpretation': ('Interpretation', 220),
        }
        for col, (text, width) in headings.items():
            self.history_tree.heading(col, text=text)
            self.history_tree.column(col, width=width, anchor='center')
        self.history_tree.column('interpretation', anchor='w')
        self.history_tree.column('drug', anchor='w')

        scrollbar = ttk.Scrollbar(table_card, orient='vertical', command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=scrollbar.set)
        self.history_tree.grid(row=1, column=0, sticky='nsew')
        scrollbar.grid(row=1, column=1, sticky='ns')

    def _build_about_tab(self) -> None:
        parent = self.about_tab
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        card = ttk.Frame(parent, style='Card.TFrame', padding=18)
        card.grid(row=0, column=0, sticky='nsew')
        card.columnconfigure(0, weight=1)
        card.rowconfigure(1, weight=1)

        ttk.Label(card, text='About DrugML Desktop', style='Section.TLabel').grid(row=0, column=0, sticky='w')
        text = ScrolledText(
            card, wrap='word', bg=PANEL_LIGHT, fg=TEXT, insertbackground=TEXT,
            font=('Consolas', 10), relief='flat', padx=10, pady=10
        )
        text.grid(row=1, column=0, sticky='nsew', pady=(12, 0))
        text.insert('1.0', (
            'DrugML Desktop\n\n'
            'This desktop interface uses the same Django project, SQLite database, preprocessing '
            'pipelines, trained model artifacts, and metadata as the DrugML web application.\n\n'
            'Features\n'
            '  - Predict drug sensitivity Z-scores with any trained model\n'
            '  - Optionally save predictions to the Django database for a valid approved user\n'
            '  - Train all six models in a background thread with live progress\n'
            '  - Review performance metrics and generated evaluation plots\n'
            '  - Browse, export, and delete prediction history records\n\n'
            'Quick start\n'
            '  1. If models are missing, open the Model Training tab and train them.\n'
            '  2. On the Prediction tab, enter the six required feature values.\n'
            '  3. Choose a model and click Predict Sensitivity.\n'
            '  4. Optionally save to SQLite using an approved Django username.\n\n'
            'Data disclaimer\n'
            'The bundled dataset is synthetic demonstration data. It is NOT real COSMIC, DGIdb, '
            'or GDSC data. All predictions are computational research estimates only and are not '
            'clinically validated. Do not use these predictions for prescribing treatments.\n\n'
            'Web application\n'
            f'  {WEB_URL}\n'
        ))
        text.configure(state='disabled')

        buttons = ttk.Frame(card, style='Card.TFrame')
        buttons.grid(row=2, column=0, sticky='w', pady=(12, 0))
        ttk.Button(buttons, text='Open Web UI', command=self._open_web).pack(side='left', padx=4)
        ttk.Button(buttons, text='Open README', command=self._open_readme).pack(side='left', padx=4)
        ttk.Button(buttons, text='Open Models Folder', command=self._open_models).pack(side='left', padx=4)

    # ---------------- Helpers ----------------

    def _set_status(self, message: str, progress: int | None = None) -> None:
        self.status_var.set(message)
        if progress is not None:
            try:
                self.global_progress['value'] = int(progress)
            except Exception:
                pass

    def _log(self, message: str, target: str = 'train') -> None:
        widget = self.train_log if target == 'train' else self.result_text
        if widget is None:
            return
        widget.configure(state='normal')
        widget.insert('end', f'[{now_string()}] {message}\n')
        widget.see('end')
        if widget is self.result_text:
            widget.configure(state='disabled')

    def _clear_train_log(self) -> None:
        self.train_log.configure(state='normal')
        self.train_log.delete('1.0', 'end')
        self.train_log.configure(state='disabled')

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == 'status':
                    self._set_status(str(payload))
                elif kind == 'train_progress':
                    message, pct = payload
                    self._log(message, 'train')
                    self.train_progress['value'] = int(pct)
                    self._set_status(message, pct)
                elif kind == 'train_done':
                    best = payload.get('best_model', '—')
                    self._log(f'Training completed successfully. Best model: {best}', 'train')
                    self.train_progress['value'] = 100
                    self._set_status(f'Training complete. Best model: {best}', 100)
                    self.train_button.configure(state='normal')
                    self.worker_busy = False
                    self._refresh_models()
                    self._refresh_performance()
                elif kind == 'train_error':
                    self._log(f'Training failed: {payload}', 'train')
                    self._set_status('Training failed.', 0)
                    self.train_button.configure(state='normal')
                    self.worker_busy = False
                    messagebox.showerror('Training Failed', str(payload)[:1500])
                elif kind == 'prediction_result':
                    self._show_prediction_result(payload)
                    self.predict_button.configure(state='normal')
                    self.worker_busy = False
                    self._set_status('Prediction completed.', 100)
                elif kind == 'prediction_error':
                    self._set_status('Prediction failed.', 0)
                    self.predict_button.configure(state='normal')
                    self.worker_busy = False
                    messagebox.showerror('Prediction Failed', str(payload)[:1500])
        except queue.Empty:
            pass
        finally:
            self.after(120, self._poll_queue)

    def _refresh_models(self) -> None:
        try:
            metadata = load_metadata()
            models = get_available_models()
            names = [m['name'] for m in models]
            if not names:
                names = ['No trained models — train first']
            self.model_combo['values'] = names
            preferred = metadata.get('best_model') or (names[0] if names else '')
            if preferred in names:
                self.model_var.set(preferred)
            else:
                self.model_var.set(names[0])
        except Exception as e:
            self.model_combo['values'] = ['Model loader error']
            self.model_var.set('Model loader error')
            self._log(f'Model refresh failed: {e}', 'train')

    def _refresh_performance(self) -> None:
        try:
            for item in self.perf_tree.get_children():
                self.perf_tree.delete(item)
            metadata = load_metadata()
            results = metadata.get('results', [])
            best = metadata.get('best_model', '—')
            self.best_model_var.set(f'Best model: {best}')
            for r in results:
                m = r.get('metrics', {})
                self.perf_tree.insert('', 'end', values=(
                    r.get('model_name', '—'),
                    f"{m.get('r2_score', 0):.4f}",
                    f"{m.get('mse', 0):.4f}",
                    f"{m.get('mae', 0):.4f}",
                    f"{m.get('rmse', 0):.4f}",
                    f"{r.get('training_time_seconds', 0):.2f}",
                    'Yes' if r.get('model_name') == best else 'No',
                ))
        except Exception as e:
            self.best_model_var.set('Best model: unavailable')
            self._log(f'Performance refresh failed: {e}', 'train')

    def _history_queryset(self):
        qs = PredictionHistory.objects.select_related('user').order_by('-created_at')
        username = self.history_user_var.get().strip()
        search = self.history_search_var.get().strip()
        if username:
            qs = qs.filter(user__username__icontains=username)
        if search:
            qs = qs.filter(
                Q(drug_name__icontains=search) |
                Q(cosmic_id__icontains=search) |
                Q(selected_model__icontains=search)
            )
        return qs[:500]

    def _refresh_history(self) -> None:
        try:
            connection.close()
            for item in self.history_tree.get_children():
                self.history_tree.delete(item)
            for p in self._history_queryset():
                self.history_tree.insert('', 'end', iid=str(p.id), values=(
                    p.id,
                    p.created_at.strftime('%Y-%m-%d %H:%M'),
                    p.user.username,
                    p.drug_name,
                    p.cosmic_id,
                    p.selected_model,
                    f'{p.predicted_z_score:.4f}',
                    p.get_interpretation_display(),
                ))
        except Exception as e:
            self._log(f'History refresh failed: {e}', 'train')
        finally:
            connection.close()

    def _clear_prediction(self) -> None:
        self.cosmic_var.set('')
        self.drug_var.set('')
        self.mutation_var.set('0')
        self.cnv_var.set('0')
        self.expression_var.set('5')
        self.interaction_var.set('0.5')
        self.score_var.set('—')
        self.interpretation_var.set('Fill the form and click Predict Sensitivity.')
        self.result_text.configure(state='normal')
        self.result_text.delete('1.0', 'end')
        self.result_text.configure(state='disabled')
        self._refresh_models()

    def _validate_prediction_form(self) -> dict | None:
        vals = {
            'cosmic_id': self.cosmic_var.get().strip(),
            'drug_name': self.drug_var.get().strip(),
            'gene_mutation_level': self.mutation_var.get().strip(),
            'copy_number_variation': self.cnv_var.get().strip(),
            'gene_expression': self.expression_var.get().strip(),
            'drug_gene_interaction_score': self.interaction_var.get().strip(),
            'model_name': self.model_var.get().strip(),
            'username': self.username_var.get().strip(),
            'save': self.save_var.get(),
        }
        if not vals['cosmic_id']:
            messagebox.showerror('Validation', 'COSMIC ID is required.')
            return None
        if not vals['drug_name']:
            messagebox.showerror('Validation', 'Drug name is required.')
            return None
        if not vals['model_name'] or 'No trained models' in vals['model_name']:
            messagebox.showerror('Validation', 'No trained model selected. Train models first.')
            return None
        if vals['save'] and not vals['username']:
            messagebox.showerror('Validation', 'Enter a Django username to save this prediction.')
            return None

        numeric = [
            ('gene_mutation_level', 'Gene Mutation Level'),
            ('copy_number_variation', 'Copy Number Variation'),
            ('gene_expression', 'Gene Expression'),
            ('drug_gene_interaction_score', 'Drug-Gene Interaction Score'),
        ]
        for key, label in numeric:
            try:
                vals[key] = float(vals[key])
            except ValueError:
                messagebox.showerror('Validation', f'{label} must be a valid number.')
                return None

        if not 0 <= vals['gene_mutation_level'] <= 1:
            messagebox.showerror('Validation', 'Gene Mutation Level must be between 0 and 1.')
            return None
        if not 0 <= vals['drug_gene_interaction_score'] <= 1:
            messagebox.showerror('Validation', 'Drug-Gene Interaction Score must be between 0 and 1.')
            return None
        return vals

    # ---------------- Actions ----------------

    def _on_predict(self) -> None:
        if self.worker_busy:
            messagebox.showinfo('Busy', 'Another task is running. Please wait.')
            return
        vals = self._validate_prediction_form()
        if vals is None:
            return

        self.worker_busy = True
        self.predict_button.configure(state='disabled')
        self._set_status('Running prediction...', 30)

        def worker() -> None:
            connection.close()
            try:
                pred = predict_drug_sensitivity(
                    cosmic_id=vals['cosmic_id'],
                    drug_name=vals['drug_name'],
                    gene_mutation_level=vals['gene_mutation_level'],
                    copy_number_variation=vals['copy_number_variation'],
                    gene_expression=vals['gene_expression'],
                    drug_gene_interaction_score=vals['drug_gene_interaction_score'],
                    model_name=vals['model_name'],
                )
                saved = ''
                created_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                if vals['save']:
                    try:
                        user = User.objects.get(username__iexact=vals['username'])
                        profile = getattr(user, 'profile', None)
                        approved = user.is_staff or user.is_superuser or (
                            profile is not None and profile.status == Profile.Status.APPROVED
                        )
                        if not approved:
                            raise ValueError(
                                f"User '{user.username}' is not approved for saving predictions."
                            )
                        code, _ = PredictionHistory.interpret_z_score(pred['predicted_z_score'])
                        rec = PredictionHistory.objects.create(
                            user=user,
                            cosmic_id=vals['cosmic_id'],
                            drug_name=vals['drug_name'],
                            encoded_drug_name=pred['encoded_drug_name'],
                            gene_mutation_level=vals['gene_mutation_level'],
                            copy_number_variation=vals['copy_number_variation'],
                            gene_expression=vals['gene_expression'],
                            drug_gene_interaction_score=vals['drug_gene_interaction_score'],
                            selected_model=pred['model_name'],
                            predicted_z_score=pred['predicted_z_score'],
                            interpretation=code,
                        )
                        created_at = rec.created_at.strftime('%Y-%m-%d %H:%M:%S')
                        saved = f'Saved to SQLite history as record #{rec.id} for {user.username}.'
                    finally:
                        connection.close()
                self.msg_queue.put(('prediction_result', {
                    'prediction': pred,
                    'saved': saved,
                    'created_at': created_at,
                }))
            except Exception as exc:
                self.msg_queue.put(('prediction_error', f'{exc}'))
            finally:
                connection.close()

        threading.Thread(target=worker, daemon=True, name='drugml-desktop-predict').start()

    def _show_prediction_result(self, payload: dict) -> None:
        pred = payload['prediction']
        z = pred['predicted_z_score']
        code, label = PredictionHistory.interpret_z_score(z)
        tag = 'good' if code == PredictionHistory.Interpretation.BETTER else (
            'poor' if code == PredictionHistory.Interpretation.POORER else 'avg'
        )

        self.score_var.set(f'Z-score: {z:.4f}')
        self.score_label.configure(foreground=(GREEN if tag == 'good' else RED if tag == 'poor' else AMBER))
        self.interpretation_var.set(label)

        self.result_text.configure(state='normal')
        self.result_text.delete('1.0', 'end')
        self.result_text.insert('end', 'Prediction Details\n', 'label')
        self.result_text.insert('end', f"Predicted Z-score: {z:.6f}\n", tag)
        self.result_text.insert('end', f'Interpretation: {label}\n', tag)
        self.result_text.insert('end', f"Selected model: {pred['model_name']}\n")
        self.result_text.insert('end', f"Prediction date: {payload.get('created_at', '—')}\n")
        self.result_text.insert('end', f"Encoded drug name: {pred['encoded_drug_name']:.6f}\n\n")
        self.result_text.insert('end', 'Input Feature Summary\n', 'label')
        features = pred['features']
        self.result_text.insert('end', f"COSMIC ID: {features['cosmic_id']}\n")
        self.result_text.insert('end', f"Drug name: {features['drug_name']}\n")
        self.result_text.insert('end', f"Gene mutation level: {features['gene_mutation_level']}\n")
        self.result_text.insert('end', f"CNV: {features['copy_number_variation']}\n")
        self.result_text.insert('end', f"Gene expression: {features['gene_expression']}\n")
        self.result_text.insert('end', f"Interaction score: {features['drug_gene_interaction_score']}\n\n")
        if payload.get('saved'):
            self.result_text.insert('end', f"{payload['saved']}\n", 'good')
        self.result_text.insert(
            'end',
            'Disclaimer: computational research estimate only. Requires experimental and clinical validation.\n',
            'muted'
        )
        self.result_text.configure(state='disabled')
        self._refresh_history()

    def _on_train(self) -> None:
        if self.worker_busy:
            messagebox.showinfo('Busy', 'Another task is running. Please wait.')
            return
        if not messagebox.askyesno(
            'Confirm Training',
            'Train all six models now? This may take several minutes and will overwrite existing artifacts.'
        ):
            return

        self.worker_busy = True
        self.train_button.configure(state='disabled')
        self.train_progress['value'] = 0
        self._clear_train_log()
        self._log('Starting background training job...', 'train')

        def progress(message: str, pct: int) -> None:
            self.msg_queue.put(('train_progress', (message, pct)))

        def worker() -> None:
            connection.close()
            try:
                result = train_and_save_all(progress_callback=progress)
                self.msg_queue.put(('train_done', result))
            except Exception as exc:
                detail = f'{exc}\n{traceback.format_exc()}'
                self.msg_queue.put(('train_error', detail))
            finally:
                connection.close()

        threading.Thread(target=worker, daemon=True, name='drugml-desktop-train').start()

    def _export_history_csv(self) -> None:
        filename = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV files', '*.csv')],
            initialfile='drugml_prediction_history.csv'
        )
        if not filename:
            return
        try:
            connection.close()
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'ID', 'Date', 'Username', 'COSMIC ID', 'Drug Name', 'Encoded Drug Name',
                    'Gene Mutation Level', 'CNV', 'Gene Expression', 'Interaction Score',
                    'Model', 'Predicted Z-score', 'Interpretation'
                ])
                for p in self._history_queryset():
                    writer.writerow([
                        p.id, p.created_at.strftime('%Y-%m-%d %H:%M:%S'), p.user.username,
                        p.cosmic_id, p.drug_name, p.encoded_drug_name, p.gene_mutation_level,
                        p.copy_number_variation, p.gene_expression, p.drug_gene_interaction_score,
                        p.selected_model, f'{p.predicted_z_score:.6f}', p.get_interpretation_display()
                    ])
            self._set_status(f'History exported to {filename}')
        except Exception as exc:
            messagebox.showerror('Export Failed', str(exc))
        finally:
            connection.close()

    def _delete_selected_history(self) -> None:
        selected = self.history_tree.selection()
        if not selected:
            messagebox.showinfo('Delete', 'Select a prediction record first.')
            return
        if not messagebox.askyesno('Confirm Delete', f'Delete {len(selected)} prediction record(s)?'):
            return
        try:
            connection.close()
            ids = [int(i) for i in selected]
            PredictionHistory.objects.filter(id__in=ids).delete()
            self._refresh_history()
            self._set_status(f'Deleted {len(ids)} prediction record(s).')
        except Exception as exc:
            messagebox.showerror('Delete Failed', str(exc))
        finally:
            connection.close()

    def _open_web(self) -> None:
        webbrowser.open(WEB_URL)

    def _open_plots(self) -> None:
        plots = Path(self._static_dir()) / 'images' / 'plots'
        if not plots.exists():
            plots.mkdir(parents=True, exist_ok=True)
        open_path(plots)

    def _open_models(self) -> None:
        open_path(get_models_dir())

    def _open_readme(self) -> None:
        open_path(BASE_DIR / 'README.md')

    def _static_dir(self) -> Path:
        return Path(getattr(__import__('django').conf.settings, 'BASE_DIR')) / 'static'

    def _on_close(self) -> None:
        if self.worker_busy and not messagebox.askyesno(
            'Close DrugML Desktop', 'A background task is running. Close anyway?'
        ):
            return
        self.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description='DrugML Desktop GUI')
    parser.add_argument('--selftest', action='store_true', help='Build the UI, then close it')
    args = parser.parse_args()

    app = DrugMLDesktop(selftest=args.selftest)
    app.mainloop()
    if args.selftest:
        print('SELFTEST_OK')


if __name__ == '__main__':
    main()
