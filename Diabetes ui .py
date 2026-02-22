import customtkinter as ctk
from tkinter import messagebox
import pandas as pd
import numpy as np
import joblib
import os
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")


class DiabetesPredictorApp(ctk.CTk):
    """Smart Diabetes Prediction Application"""

    def __init__(self):
        super().__init__()

        self.title(" Smart Diabetes Predictor")
        self.geometry("960x750")
        self.resizable(False, False)

        self.colors = {
            'primary':    '#A8D5BA',   # mint green header
            'secondary':  '#5BAD8F',   # darker mint green buttons
            'accent':     '#1B5E3B',   # deep green accent
            'success':    '#1B5E20',   # dark green success
            'warning':    '#E65100',   # deep orange warning
            'danger':     '#B71C1C',   # dark red danger
            'dark':       '#E8F5E9',   # very light mint panel bg
            'darker':     '#F1FAF3',   # near-white mint entry bg
            'light':      '#FFFFFF',   # white
            'text':       '#000000',   # BLACK text
            'subtext':    '#1A1A1A',   # near-black subtext
            'border':     '#81C784',   # medium mint border
            'card_diab':  '#FFE8E8',   # light red for diabetic card
            'card_ok':    '#E8F5E9',   # light mint for non-diabetic card
            'divider':    '#81C784',   # mint divider
            'cell_bg':    '#F1FAF3',   # very light mint cell bg
            'btn_clear':  '#78909C',   # blue-grey clear button
        }

        self.model_info        = None
        self.ohe_cols          = []
        self.num_cols          = []
        self.animation_running = False
        self.loading_dots      = 0
        self._header_tick      = 0

        try:
            self.load_model()
        except Exception as e:
            print(f"Model load error: {e}")

        self.create_ui()
        self.center_window()

    def center_window(self):
        w, h = 960, 750
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")
        self.resizable(False, False)

    def load_model(self):
        model_path = os.path.join(BASE_DIR, 'diabetes_prediction_model.pkl')
        if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
            md = joblib.load(model_path)
            self.model_info = md
            self.ohe_cols   = md.get('ohe_cols', [])
            self.num_cols   = md.get('num_cols', [])
            print(f"✓ Model loaded from {model_path}")
        else:
            print("⚠  Model file not found. Run 'Diabetes prediction.py' first.")

    def create_ui(self):
        self.configure(fg_color="#E8F5E9")   
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=16, pady=14)

        self.create_header(main)
        self.create_input_section(main)
        self.create_results_section(main)
        self.create_footer(main)

    def create_header(self, parent):
        header = ctk.CTkFrame(parent,
                               fg_color=self.colors['primary'],
                               corner_radius=15, height=72)
        header.pack(fill="x", pady=(0, 10))
        header.pack_propagate(False)

        left = ctk.CTkFrame(header, fg_color="transparent")
        left.pack(side="left", padx=20, pady=8, fill="y")

        ctk.CTkLabel(left, text="🩺",
                     font=ctk.CTkFont(size=28)).pack(side="left", padx=(0, 12))

        title_stack = ctk.CTkFrame(left, fg_color="transparent")
        title_stack.pack(side="left", fill="y")

        ctk.CTkLabel(title_stack,
                     text="Smart Diabetes Predictor",
                     font=ctk.CTkFont(size=22, weight="bold"),
                     text_color=self.colors['text']).pack(anchor="w")

        ctk.CTkLabel(title_stack,
                     text="AI-powered diabetes risk assessment",
                     font=ctk.CTkFont(size=11),
                     text_color=self.colors['accent']).pack(anchor="w")

        self._animate_header(header)

    def _animate_header(self, frame):
        shades = ['#A8D5BA','#9ECFB0', '#A8D5BA', '#B2DBC2']

        def pulse():
            try:
                frame.configure(fg_color=shades[self._header_tick % 4])
            except Exception:
                pass
            self._header_tick += 1
            self.after(900, pulse)

        pulse()

    def create_input_section(self, parent):
        frame = ctk.CTkFrame(parent,
                              fg_color=self.colors['dark'],
                              corner_radius=15, border_width=2,
                              border_color=self.colors['border'])
        frame.pack(fill="x", pady=(0, 10))

        inner = ctk.CTkFrame(frame, fg_color="transparent")
        inner.pack(fill="both", padx=24, pady=14)

        r1 = ctk.CTkFrame(inner, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 10))
        self.preg_entry    = self._field(r1, "  Pregnancies",           "e.g. 2")
        self.gluc_entry    = self._field(r1, "  Glucose (mg/dL)",       "e.g. 120")
        self.bp_entry      = self._field(r1, "  Blood Pressure (mmHg)", "e.g. 70")

        r2 = ctk.CTkFrame(inner, fg_color="transparent")
        r2.pack(fill="x", pady=(0, 10))
        self.skin_entry    = self._field(r2, "  Skin Thickness (mm)",   "e.g. 20")
        self.insulin_entry = self._field(r2, "  Insulin (μU/mL)",       "e.g. 80")
        self.bmi_entry     = self._field(r2, "  BMI",                   "e.g. 25.0")

        r3 = ctk.CTkFrame(inner, fg_color="transparent")
        r3.pack(fill="x")
        self.dpf_entry     = self._field(r3, "  Diabetes Pedigree Fn",  "e.g. 0.5")
        self.age_entry     = self._field(r3, "  Age",                    "e.g. 35")

        btn_col = ctk.CTkFrame(r3, fg_color="transparent")
        btn_col.pack(side="left", padx=(18, 0), fill="y")

        ctk.CTkButton(btn_col, text="🔍  Predict",
                      command=self.run_prediction,
                      width=160, height=38,
                      font=ctk.CTkFont(size=14, weight="bold"),
                      fg_color=self.colors['secondary'],
                      hover_color=self.colors['accent'],
                      text_color="#FFFFFF",
                      corner_radius=12).pack(pady=(18, 6))

        ctk.CTkButton(btn_col, text="  Clear",
                      command=self.clear_inputs,
                      width=160, height=38,
                      font=ctk.CTkFont(size=13),
                      fg_color=self.colors['btn_clear'],
                      hover_color="#546E7A",
                      text_color="#FFFFFF",
                      corner_radius=12).pack()

    def _field(self, parent, label, placeholder):
        col = ctk.CTkFrame(parent, fg_color="transparent")
        col.pack(side="left", expand=True, fill="x", padx=(0, 12))

        ctk.CTkLabel(col, text=label,
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color=self.colors['accent']).pack(anchor="w", pady=(0, 3))

        entry = ctk.CTkEntry(col,
                              placeholder_text=placeholder,
                              height=34,
                              font=ctk.CTkFont(size=13),
                              fg_color=self.colors['darker'],
                              text_color=self.colors['text'],
                              placeholder_text_color="#555555",
                              border_color=self.colors['border'],
                              border_width=2,
                              corner_radius=10)
        entry.pack(fill="x")
        return entry

    def create_results_section(self, parent):
        frame = ctk.CTkFrame(parent,
                              fg_color=self.colors['dark'],
                              corner_radius=15, border_width=2,
                              border_color=self.colors['border'])
        frame.pack(fill="both", expand=True)

        hdr = ctk.CTkFrame(frame, fg_color="transparent", height=42)
        hdr.pack(fill="x", padx=20, pady=(10, 0))
        hdr.pack_propagate(False)

        ctk.CTkLabel(hdr, text="📊  Prediction Result",
                     font=ctk.CTkFont(size=20, weight="bold"),
                     text_color=self.colors['accent']).pack(side="left", anchor="center")

        self._status_lbl = ctk.CTkLabel(hdr, text="",
                                         font=ctk.CTkFont(size=12),
                                         text_color=self.colors['subtext'])
        self._status_lbl.pack(side="right", anchor="center")

        ctk.CTkFrame(frame, fg_color=self.colors['divider'],
                     height=2).pack(fill="x", padx=20)

        self.scroll = ctk.CTkScrollableFrame(
            frame, fg_color="transparent",
            scrollbar_button_color=self.colors['secondary'],
            scrollbar_button_hover_color=self.colors['accent'])
        self.scroll.pack(fill="both", expand=True, padx=20, pady=(10, 16))

        self._empty_state()

    def create_footer(self, parent):
        footer = ctk.CTkFrame(parent, fg_color="transparent", height=26)
        footer.pack(fill="x", pady=(6, 0))
        footer.pack_propagate(False)
        ctk.CTkLabel(footer,
                     text="💡  AI-powered diabetes risk assessment  |  © 2026 Smart Diabetes Predictor",
                     font=ctk.CTkFont(size=11),
                     text_color=self.colors['accent']).pack(expand=True)

    def _empty_state(self):
        f = ctk.CTkFrame(self.scroll, fg_color="transparent")
        f.pack(expand=True, fill="both", pady=40)
        ctk.CTkLabel(f, text="🔍",
                     font=ctk.CTkFont(size=58)).pack()
        ctk.CTkLabel(f, text="Enter patient details above to get a prediction",
                     font=ctk.CTkFont(size=14),
                     text_color=self.colors['text']).pack(pady=(8, 0))
        ctk.CTkLabel(f, text="Fill in all fields and click Predict",
                     font=ctk.CTkFont(size=12),
                     text_color=self.colors['subtext']).pack(pady=(4, 0))

    def _clear_scroll(self):
        for w in self.scroll.winfo_children():
            w.destroy()

    def clear_inputs(self):
        for e in [self.preg_entry, self.gluc_entry, self.bp_entry,
                  self.skin_entry, self.insulin_entry, self.bmi_entry,
                  self.dpf_entry, self.age_entry]:
            e.delete(0, 'end')
        self._clear_scroll()
        self._status_lbl.configure(text="")
        self._empty_state()

    def run_prediction(self):
        try:
            values = {
                'Pregnancies'             : float(self.preg_entry.get()),
                'Glucose'                 : float(self.gluc_entry.get()),
                'BloodPressure'           : float(self.bp_entry.get()),
                'SkinThickness'           : float(self.skin_entry.get()),
                'Insulin'                 : float(self.insulin_entry.get()),
                'BMI'                     : float(self.bmi_entry.get()),
                'DiabetesPedigreeFunction': float(self.dpf_entry.get()),
                'Age'                     : float(self.age_entry.get()),
            }
        except ValueError:
            messagebox.showwarning("Invalid Input",
                                   "Please fill in ALL fields with valid numbers!")
            return

        self._show_loading()
        threading.Thread(target=self._run_pred, args=(values,), daemon=True).start()

    def _show_loading(self):
        self._clear_scroll()
        self.animation_running = True
        self._status_lbl.configure(text="Analysing…")

        f = ctk.CTkFrame(self.scroll, fg_color="transparent")
        f.pack(expand=True, fill="both", pady=40)

        self.loading_label = ctk.CTkLabel(
            f, text="🩺  Analysing patient data",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=self.colors['accent'])
        self.loading_label.pack(pady=(0, 16))

        bar = ctk.CTkProgressBar(f, width=340, mode="indeterminate",
                                  fg_color=self.colors['border'],
                                  progress_color=self.colors['secondary'],
                                  corner_radius=6)
        bar.pack()
        bar.start()
        self._anim()

    def _anim(self):
        if self.animation_running:
            self.loading_dots = (self.loading_dots + 1) % 4
            try:
                self.loading_label.configure(
                    text=f"🩺  Analysing patient data{'.' * self.loading_dots}")
            except Exception:
                pass
            self.after(300, self._anim)

    def _run_pred(self, values):
        time.sleep(1.2)
        result = self._get_pred(values)
        self.after(0, lambda: self._show_result(result, values))

    def _get_pred(self, values):
        if self.model_info is None:
            risk = (3 * (values['Glucose'] > 126) +
                    2 * (values['BMI'] > 30) +
                    1 * (values['Age'] > 45) +
                    1 * (values['Insulin'] > 150))
            prob = min(risk / 7.0, 0.99)
            pred = 1 if prob >= 0.5 else 0
            return {'prediction': pred,
                    'label'      : 'Diabetic' if pred == 1 else 'Non-Diabetic',
                    'probability': prob,
                    'source'     : 'rule-based (run Diabetes prediction.py first)'}
        try:
            model    = self.model_info['model']
            ohe_cols = self.model_info.get('ohe_cols', [])
            num_cols = self.model_info.get('num_cols', [])

            v = values.copy()
            v['high_glucose']          = int(v['Glucose'] > 126)
            v['high_bmi']              = int(v['BMI'] > 30)
            v['high_insulin']          = int(v['Insulin'] > 150)
            v['older_patient']         = int(v['Age'] > 45)
            v['glucose_x_bmi']         = v['Glucose'] * v['BMI']
            v['age_x_bmi']             = v['Age'] * v['BMI']
            v['pregnancies_x_glucose'] = v['Pregnancies'] * v['Glucose']

            age = v['Age']
            v['age_group'] = ('young'  if age <= 30 else
                              'middle' if age <= 45 else
                              'senior' if age <= 60 else 'elderly')
            bmi = v['BMI']
            v['bmi_category'] = ('underweight' if bmi < 18.5 else
                                  'normal'      if bmi < 25   else
                                  'overweight'  if bmi < 30   else 'obese')
            glc = v['Glucose']
            v['glucose_risk'] = ('normal'      if glc <= 100 else
                                  'prediabetic' if glc <= 126  else 'diabetic')

            feat  = pd.DataFrame([{c: v.get(c, 0) for c in ohe_cols + num_cols}])
            pred  = model.predict(feat)[0]
            proba = model.predict_proba(feat)[0][1] \
                if hasattr(model, 'predict_proba') else None

            return {'prediction': int(pred),
                    'label'      : 'Diabetic' if pred == 1 else 'Non-Diabetic',
                    'probability': float(proba) if proba is not None else None,
                    'source'     : 'ML model (Random Forest)'}
        except Exception as e:
            print(f"Prediction error: {e}")
            return {'prediction': 0, 'label': 'Error — check console',
                    'probability': None, 'source': f'error: {e}'}

    def _show_result(self, result, values):
        self.animation_running = False
        self._clear_scroll()

        prob    = result['probability']
        is_diab = result['prediction'] == 1

        self._status_lbl.configure(
            text=f"Analysis complete  •  {result['source']}")

        border_col  = self.colors['danger']   if is_diab else self.colors['success']
        card_color  = self.colors['card_diab'] if is_diab else self.colors['card_ok']
        icon        = "⚠️" if is_diab else "✅"

        card = ctk.CTkFrame(self.scroll,
                             fg_color=card_color,
                             corner_radius=15,
                             border_width=2,
                             border_color=border_col)
        card.pack(fill="x", padx=6, pady=(0, 14))

        c = ctk.CTkFrame(card, fg_color="transparent")
        c.pack(fill="both", padx=24, pady=20)

        ctk.CTkLabel(c,
                     text=f"{icon}  Diagnosis: {result['label']}",
                     font=ctk.CTkFont(size=22, weight="bold"),
                     text_color=border_col).pack(anchor="w", pady=(0, 10))

        if prob is not None:
            pr = ctk.CTkFrame(c, fg_color="transparent")
            pr.pack(fill="x", pady=(0, 8))

            ctk.CTkLabel(pr,
                         text=f"  Risk Probability: {prob:.1%}",
                         font=ctk.CTkFont(size=15),
                         text_color=self.colors['text']).pack(side="left")

            risk_lbl   = ("High Risk"   if prob >= 0.7 else
                          "Medium Risk" if prob >= 0.4 else "Low Risk")
            risk_color = (self.colors['danger']  if prob >= 0.7 else
                          self.colors['warning'] if prob >= 0.4 else
                          self.colors['success'])

            chip = ctk.CTkFrame(pr, fg_color=self.colors['darker'], corner_radius=8,
                                 border_width=1, border_color=self.colors['border'])
            chip.pack(side="left", padx=12)
            ctk.CTkLabel(chip, text=f"  {risk_lbl}  ",
                         font=ctk.CTkFont(size=12, weight="bold"),
                         text_color=risk_color).pack(pady=4)

            br = ctk.CTkFrame(c, fg_color="transparent")
            br.pack(fill="x", pady=(0, 10))
            ctk.CTkLabel(br, text="Risk Level:",
                         font=ctk.CTkFont(size=12),
                         text_color=self.colors['text']).pack(side="left")
            pb = ctk.CTkProgressBar(br, width=300, height=12,
                                     fg_color=self.colors['border'],
                                     progress_color=border_col,
                                     corner_radius=6)
            pb.pack(side="left", padx=10)
            pb.set(prob)

        ctk.CTkFrame(c, fg_color=self.colors['divider'],
                     height=2).pack(fill="x", pady=(6, 10))

        ctk.CTkLabel(c, text="  Patient Summary",
                     font=ctk.CTkFont(size=14, weight="bold"),
                     text_color=self.colors['accent']).pack(anchor="w", pady=(0, 6))

        grid = ctk.CTkFrame(c, fg_color="transparent")
        grid.pack(fill="x")

        fields = [
            (" Pregnancies",       values['Pregnancies'],              ""),
            (" Glucose",           values['Glucose'],                  "mg/dL"),
            (" Blood Pressure",    values['BloodPressure'],            "mmHg"),
            (" Skin Thickness",    values['SkinThickness'],            "mm"),
            (" Insulin",           values['Insulin'],                  "μU/mL"),
            (" BMI",               values['BMI'],                      ""),
            (" Diabetes Pedigree", values['DiabetesPedigreeFunction'], ""),
            (" Age",               values['Age'],                      "yrs"),
        ]

        row_f = None
        for i, (lbl, val, unit) in enumerate(fields):
            if i % 2 == 0:
                row_f = ctk.CTkFrame(grid, fg_color="transparent")
                row_f.pack(fill="x", pady=2)
            cell = ctk.CTkFrame(row_f,
                                 fg_color=self.colors['cell_bg'],
                                 corner_radius=8,
                                 border_width=1,
                                 border_color=self.colors['border'])
            cell.pack(side="left", expand=True, fill="x",
                      padx=(0 if i % 2 == 0 else 8, 0))
            ctk.CTkLabel(cell, text=lbl,
                         font=ctk.CTkFont(size=11),
                         text_color=self.colors['subtext']).pack(anchor="w",
                                                                  padx=10, pady=(4, 0))
            ctk.CTkLabel(cell, text=f"{val:.1f} {unit}".strip(),
                         font=ctk.CTkFont(size=13, weight="bold"),
                         text_color=self.colors['text']).pack(anchor="w",
                                                               padx=10, pady=(0, 4))

        self._rec_card(is_diab)
        self.after(0, lambda cv=card: cv.pack_configure(pady=(0, 14)))

    def _rec_card(self, is_diab):
        rec = ctk.CTkFrame(self.scroll,
                            fg_color=self.colors['darker'],
                            corner_radius=13,
                            border_width=2,
                            border_color=self.colors['border'])
        rec.pack(fill="x", padx=6, pady=6)

        c = ctk.CTkFrame(rec, fg_color="transparent")
        c.pack(fill="both", padx=20, pady=14)

        ctk.CTkLabel(c, text="💡  Recommendations",
                     font=ctk.CTkFont(size=15, weight="bold"),
                     text_color=self.colors['accent']).pack(anchor="w", pady=(0, 8))

        recs = ([
            "  Please consult a healthcare professional immediately",
            "  Adopt a low-sugar, high-fibre diet",
            "  Engage in regular physical activity (30 min/day)",
            "  Monitor blood glucose levels regularly",
            "  Discuss medication options with your doctor",
        ] if is_diab else [
            "  Current risk level is low — maintain healthy habits",
            "  Continue balanced diet with vegetables & whole grains",
            "  Stay physically active to keep risk low",
            "  Schedule annual health check-ups",
            "  Stay hydrated and maintain healthy body weight",
        ])

        for r in recs:
            ctk.CTkLabel(c, text=r,
                         font=ctk.CTkFont(size=12),
                         text_color=self.colors['text'],
                         anchor="w").pack(anchor="w", pady=2)


def main():
    app = DiabetesPredictorApp()
    app.mainloop()


if __name__ == "__main__":
    main()