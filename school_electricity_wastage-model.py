# ================================================================
# SCHOOL ELECTRICITY WASTAGE MODEL
# COMPLETE VERSION - PYDROID 3
# Tkinter + Matplotlib + Cramer's Rule
# Dynamic Appliances + 88% Automatic Saturation
# ================================================================

import tkinter as tk
from tkinter import ttk, messagebox
import json
import os
import math

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk
)
from matplotlib.ticker import MultipleLocator
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk

# ================================================================
# DEFAULT DATA
# ================================================================

SAVE_FILE = os.path.join(
    os.path.expanduser("~"),
    "school_energy_model.json"
)

MAX_AUDIT_DAYS = 31

DEFAULT_DATA = {
    "school_name": "My School",
    "total_classrooms": 20,
    "electricity_rate": 7.50,
    "working_days": 22,
    "audit_days": 7,
    "judge_temp": 37,
    "saving_percentage": 45,

    "appliances": [
        {
            "name": "Fans",
            "total": 8,
            "watt": 75,
            "possible_hours": 10
        },
        {
            "name": "Lights",
            "total": 8,
            "watt": 20,
            "possible_hours": 10
        },
        {
            "name": "Projectors",
            "total": 2,
            "watt": 250,
            "possible_hours": 5
        }
    ],

    "daily_temperatures": [
        26, 28, 30, 33, 36, 39, 37
    ],

    # Each observation stores:
    # temperature + [quantity left ON, hours left ON] per appliance

    "observations": [
        {
            "temp": 25,
            "left_on": [[2, 1], [1, 1], [0, 0]]
        },
        {
            "temp": 30,
            "left_on": [[3, 2], [2, 2], [0, 0]]
        },
        {
            "temp": 35,
            "left_on": [[4, 3], [3, 3], [1, 1]]
        }
    ]
}


# ================================================================
# DATA HANDLING
# ================================================================

def copy_defaults():
    return json.loads(json.dumps(DEFAULT_DATA))


def load_data():
    data = copy_defaults()

    try:
        if os.path.exists(SAVE_FILE):
            with open(SAVE_FILE, "r") as file:
                saved = json.load(file)

            # Only accept data in the current format.
            if (
                isinstance(saved.get("appliances"), list)
                and isinstance(saved.get("observations"), list)
                and saved["observations"]
                and isinstance(saved["observations"][0], dict)
            ):
                data.update(saved)

    except Exception:
        pass

    # Repair appliance specifications.
    cleaned_appliances = []

    for app in data.get("appliances", []):
        try:
            cleaned_appliances.append({
                "name": str(app.get("name", "Appliance")),
                "total": int(app.get("total", 1)),
                "watt": float(app.get("watt", 100)),
                "possible_hours": float(
                    app.get("possible_hours", 1)
                )
            })
        except Exception:
            continue

    data["appliances"] = (
        cleaned_appliances
        or copy_defaults()["appliances"]
    )

    # Repair observations.
    cleaned_observations = []

    for i, obs in enumerate(data.get("observations", [])):
        try:
            pairs = list(obs.get("left_on", []))

            while len(pairs) < len(data["appliances"]):
                pairs.append([0, 0])

            cleaned_pairs = []

            for pair in pairs[:len(data["appliances"])]:
                cleaned_pairs.append([
                    float(pair[0]),
                    float(pair[1])
                ])

            cleaned_observations.append({
                "temp": float(obs.get("temp", 25 + i * 5)),
                "left_on": cleaned_pairs
            })

        except Exception:
            continue

    data["observations"] = (
        cleaned_observations
        or copy_defaults()["observations"]
    )

    return data


def save_data(data):
    try:
        with open(SAVE_FILE, "w") as file:
            json.dump(data, file, indent=4)

        return True

    except Exception as error:
        messagebox.showerror("Save Error", str(error))
        return False


# ================================================================
# CRAMER'S RULE
# ================================================================

def determinant(matrix):
    return (
        matrix[0][0] * (
            matrix[1][1] * matrix[2][2]
            - matrix[1][2] * matrix[2][1]
        )
        - matrix[0][1] * (
            matrix[1][0] * matrix[2][2]
            - matrix[1][2] * matrix[2][0]
        )
        + matrix[0][2] * (
            matrix[1][0] * matrix[2][1]
            - matrix[1][1] * matrix[2][0]
        )
    )


def cramer_quadratic(x, y):
    if len(x) < 3 or len(set(x)) < 3:
        raise ValueError(
            "At least 3 observations with different temperatures are required."
        )

    # Centering temperatures improves numerical stability.
    center = sum(x) / len(x)
    z = [value - center for value in x]

    n = len(z)

    s1 = sum(z)
    s2 = sum(value ** 2 for value in z)
    s3 = sum(value ** 3 for value in z)
    s4 = sum(value ** 4 for value in z)

    sy = sum(y)
    szy = sum(a * b for a, b in zip(z, y))
    sz2y = sum(a * a * b for a, b in zip(z, y))

    matrix = [
        [s4, s3, s2],
        [s3, s2, s1],
        [s2, s1, n]
    ]

    d = determinant(matrix)

    if abs(d) < 1e-12:
        raise ValueError(
            "These observations cannot form a quadratic model."
        )

    da = determinant([
        [sz2y, s3, s2],
        [szy, s2, s1],
        [sy, s1, n]
    ])

    db = determinant([
        [s4, sz2y, s2],
        [s3, szy, s1],
        [s2, sy, n]
    ])

    dc = determinant([
        [s4, s3, sz2y],
        [s3, s2, szy],
        [s2, s1, sy]
    ])

    return da / d, db / d, dc / d, center


# ================================================================
# ELECTRICITY MODEL
# ================================================================

class ElectricityModel:

    SATURATION_TRIGGER = 0.88

    def __init__(self, data):

        self.data = data
        self.appliances = data["appliances"]

        self.x = [
            float(obs["temp"])
            for obs in data["observations"]
        ]

        self.y = [
            self.calculate_observation_wastage(
                obs,
                self.appliances
            )
            for obs in data["observations"]
        ]

        self.a, self.b, self.c, self.center = cramer_quadratic(
            self.x,
            self.y
        )

        # Maximum possible energy per classroom.
        # This is the physical saturation ceiling.

        self.maximum_classroom_energy = sum(
            app["total"]
            * app["watt"]
            * app["possible_hours"]
            / 1000.0
            for app in self.appliances
        )

        if self.maximum_classroom_energy <= 0:
            raise ValueError(
                "The maximum possible classroom energy must be greater than zero."
            )

        self.saturation_trigger = (
            self.maximum_classroom_energy
            * self.SATURATION_TRIGGER
        )

        self.cap_temp = self.find_saturation_temperature()

        # Ensure the saturation curve begins exactly where
        # the quadratic curve ends.

        self.at_cap = self.bounded_quadratic(self.cap_temp)

        self.rate = self.estimate_rate()

    @staticmethod
    def calculate_observation_wastage(observation, appliances):

        total_energy = 0.0

        pairs = observation["left_on"]

        for i, app in enumerate(appliances):

            quantity = float(pairs[i][0])
            hours = float(pairs[i][1])

            total_energy += (
                quantity
                * app["watt"]
                * hours
                / 1000.0
            )

        return total_energy

    def raw_prediction(self, temp):

        z = temp - self.center

        return (
            self.a * z ** 2
            + self.b * z
            + self.c
        )

    def bounded_quadratic(self, temp):

        return max(
            0.0,
            min(
                self.raw_prediction(temp),
                self.maximum_classroom_energy
            )
        )

    def find_saturation_temperature(self):

        target = self.saturation_trigger
        start = max(self.x)

        previous_temp = start

        previous_value = (
            self.raw_prediction(start) - target
        )

        # If the model has already reached the trigger,
        # begin saturation at the highest training temperature.

        if previous_value >= 0:
            return start

        # Search automatically for the 88% crossing.
        # No fixed saturation temperature is required.

        for step in range(1, 20001):

            temp = start + step * 0.01

            value = self.raw_prediction(temp) - target

            if value >= 0 and previous_value < 0:

                fraction = (
                    -previous_value
                    / (value - previous_value)
                )

                return (
                    previous_temp
                    + fraction * (temp - previous_temp)
                )

            previous_temp = temp
            previous_value = value

        raise ValueError(
            "The quadratic model does not reach 88% of the "
            "maximum energy ceiling. Check your observations."
        )

    def estimate_rate(self):

        ceiling = self.maximum_classroom_energy
        gap = ceiling - self.at_cap

        if gap <= 1e-10:
            return 0.0

        # Derivative of the quadratic at the transition.
        # This helps the saturation curve join smoothly.

        slope = (
            2 * self.a * (self.cap_temp - self.center)
            + self.b
        )

        # Avoid a zero or negative exponential growth rate.
        slope = max(slope, 0.001)

        return slope / gap

    def predict_classroom_energy(self, temp):

        ceiling = self.maximum_classroom_energy

        # Before saturation: quadratic model.
        if temp <= self.cap_temp:
            return self.bounded_quadratic(temp)

        # After saturation: asymptotic approach to the ceiling.
        if self.at_cap >= ceiling:
            return ceiling

        value = ceiling - (
            ceiling - self.at_cap
        ) * math.exp(
            -self.rate * (temp - self.cap_temp)
        )

        # Absolute physical limit.
        return max(0.0, min(value, ceiling))

    def school_energy(self, temp):

        return (
            self.predict_classroom_energy(temp)
            * self.data["total_classrooms"]
        )

    def cost(self, energy):

        return energy * self.data["electricity_rate"]

    def savings(self, cost):

        return (
            cost
            * self.data["saving_percentage"]
            / 100.0
        )


# ================================================================
# SCROLLABLE FRAME
# ================================================================

class ScrollFrame(ttk.Frame):

    def __init__(self, parent):

        super().__init__(parent)

        canvas = tk.Canvas(
            self,
            highlightthickness=0,
            bg="#111111"
        )

        scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=canvas.yview
        )

        self.inner = ttk.Frame(canvas)

        self.inner.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window(
            (0, 0),
            window=self.inner,
            anchor="nw"
        )

        canvas.configure(
            yscrollcommand=scrollbar.set
        )

        canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )


# ================================================================
# MAIN APPLICATION
# ================================================================

class ElectricityApp:

    BG = "#111111"
    PANEL = "#1c1c1c"
    TEXT = "#eeeeee"
    MUTED = "#aaaaaa"

    def __init__(self, root):

        self.root = root

        self.root.title("School Electricity Wastage Model")
        self.root.geometry("1050x850")
        self.root.minsize(720, 650)

        self.data = load_data()
        self.model = None

        self.fields = {}
        self.appliance_vars = []
        self.observation_vars = []
        self.day_vars = []

        self.configure_style()
        self.build_header()
        self.build_tabs()

        self.load_to_widgets()
        self.refresh(show_message=False)

    # ============================================================
    # STYLE
    # ============================================================

    def configure_style(self):

        style = ttk.Style()

        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            ".",
            background=self.BG,
            foreground=self.TEXT,
            fieldbackground="#292929"
        )

        style.configure(
            "TFrame",
            background=self.BG
        )

        style.configure(
            "TLabelframe",
            background=self.PANEL,
            foreground=self.TEXT
        )

        style.configure(
            "TLabelframe.Label",
            background=self.PANEL,
            foreground=self.TEXT
        )

        style.configure(
            "TLabel",
            background=self.BG,
            foreground=self.TEXT
        )

        style.configure(
            "TButton",
            background="#333333",
            foreground=self.TEXT,
            padding=7
        )

        style.map(
            "TButton",
            background=[("active", "#555555")]
        )

        style.configure(
            "TNotebook",
            background=self.BG
        )

        style.configure(
            "TNotebook.Tab",
            background="#292929",
            foreground=self.TEXT,
            padding=(10, 7)
        )

        style.map(
            "TNotebook.Tab",
            background=[("selected", "#444444")]
        )

        style.configure(
            "Treeview",
            background=self.PANEL,
            foreground=self.TEXT,
            fieldbackground=self.PANEL,
            rowheight=28
        )

        style.configure(
            "Treeview.Heading",
            background="#333333",
            foreground=self.TEXT
        )

    # ============================================================
    # HEADER AND TABS
    # ============================================================
 
    def build_header(self):

        header = tk.Frame(
            self.root,
            bg=self.BG,
            padx=14,
            pady=10
        )

        header.pack(fill="x")

        tk.Label(
            header,
            text="SCHOOL ELECTRICITY WASTAGE MODEL",
            bg=self.BG,
            fg=self.TEXT,
            font=("Arial", 21, "bold")
        ).pack(anchor="w")

        tk.Label(
            header,
            text="Electricity wastage analysis and temperature prediction",
            bg=self.BG,
            fg=self.MUTED,
            font=("Arial", 10)
        ).pack(anchor="w", pady=(3, 0))

   
    def build_tabs(self):

        self.tabs = ttk.Notebook(self.root)

        self.tabs.pack(
            fill="both",
            expand=True,
            padx=8,
            pady=8
        )

        self.pages = {}

        tab_names = [
            ("settings", "Settings"),
            ("model", "Model"),
            ("audit", "Daily Audit"),
            ("finance", "Finance"),
            ("report", "Report"),
            ("graph", "Graph")
        ]

        for key, title in tab_names:

            page = ttk.Frame(self.tabs)

            self.tabs.add(
                page,
                text=title
            )

            self.pages[key] = page

        self.build_settings()
        self.build_model_page()
        self.build_audit_page()
        self.build_finance_page()
        self.build_report_page()
        self.build_graph_page()


    # ============================================================
    # GENERAL UI HELPERS
    # ============================================================

    def section(self, parent, title):

        box = ttk.LabelFrame(
            parent,
            text=title,
            padding=10
        )

        box.pack(
            fill="x",
            padx=10,
            pady=7
        )

        return box

    def add_entry(self, parent, key, label, value, row, col):

        cell = ttk.Frame(parent)

        cell.grid(
            row=row,
            column=col,
            sticky="ew",
            padx=6,
            pady=5
        )

        ttk.Label(
            cell,
            text=label
        ).pack(anchor="w")

        var = tk.StringVar(value=str(value))

        ttk.Entry(
            cell,
            textvariable=var
        ).pack(
            fill="x",
            pady=3
        )

        self.fields[key] = var

    # ============================================================
    # SETTINGS PAGE
    # ============================================================

    def build_settings(self):

        p = self.pages["settings"]

        school = self.section(
            p,
            "SCHOOL SETTINGS"
        )

        items = [
            ("school_name", "School name"),
            ("total_classrooms", "Total classrooms"),
            ("electricity_rate", "Electricity rate (₹/kWh)"),
            ("working_days", "Working days per month"),
            ("audit_days", "Number of audit days"),
            ("judge_temp", "Judge temperature (°C)"),
            ("saving_percentage", "Expected savings (%)")
        ]

        for i, (key, label) in enumerate(items):

            self.add_entry(
                school,
                key,
                label,
                self.data[key],
                i // 2,
                i % 2
            )

        school.columnconfigure(0, weight=1)
        school.columnconfigure(1, weight=1)

        appliance_box = self.section(
            p,
            "APPLIANCE SPECIFICATIONS"
        )

        ttk.Label(
            appliance_box,
            text=(
                "Set the total installed quantity, wattage and "
                "maximum possible operating hours for each appliance."
            ),
            wraplength=850
        ).pack(anchor="w", pady=(0, 8))

        self.appliance_container = ttk.Frame(
            appliance_box
        )

        self.appliance_container.pack(fill="x")

        headings = [
            "Appliance",
            "Installed",
            "Wattage (W)",
            "Possible hours",
            ""
        ]

        for col, heading in enumerate(headings):

            ttk.Label(
                self.appliance_container,
                text=heading,
                font=("Arial", 9, "bold")
            ).grid(
                row=0,
                column=col,
                padx=3,
                pady=4,
                sticky="w"
            )

        for app in self.data["appliances"]:
            self.add_appliance_row(app)

        ttk.Button(
            appliance_box,
            text="+ Add appliance",
            command=self.add_empty_appliance
        ).pack(anchor="w", pady=8)

        buttons = ttk.Frame(p)
        buttons.pack(fill="x", padx=10, pady=10)

        ttk.Button(
            buttons,
            text="SAVE AND UPDATE MODEL",
            command=self.refresh
        ).pack(side="left", padx=4)

        ttk.Button(
            buttons,
            text="Restore defaults",
            command=self.restore_defaults
        ).pack(side="left", padx=4)

    # ============================================================
    # APPLIANCE INPUTS
    # ============================================================

    def add_appliance_row(self, values=None):

        if values is None:
            values = {
                "name": "New appliance",
                "total": 1,
                "watt": 100,
                "possible_hours": 1
            }

        row = len(self.appliance_vars) + 1

        vars_list = []

        keys = [
            "name",
            "total",
            "watt",
            "possible_hours"
        ]

        widths = [15, 10, 10, 12]

        for col, key in enumerate(keys):

            var = tk.StringVar(
                value=str(values[key])
            )

            ttk.Entry(
                self.appliance_container,
                textvariable=var,
                width=widths[col]
            ).grid(
                row=row,
                column=col,
                padx=3,
                pady=4,
                sticky="ew"
            )

            vars_list.append(var)

        remove_button = ttk.Button(
            self.appliance_container,
            text="X",
            command=lambda v=vars_list: self.remove_appliance(v)
        )

        remove_button.grid(
            row=row,
            column=4,
            padx=3,
            pady=4
        )

        self.appliance_vars.append(
            (vars_list, remove_button)
        )

    def add_empty_appliance(self):

        self.add_appliance_row()

        self.rebuild_observation_inputs()

    def remove_appliance(self, vars_list):

        if len(self.appliance_vars) <= 1:

            messagebox.showwarning(
                "Appliances",
                "At least one appliance is required."
            )

            return

        self.appliance_vars = [
            item for item in self.appliance_vars
            if item[0] is not vars_list
        ]

        self.rebuild_appliance_rows()
        self.rebuild_observation_inputs()

    def rebuild_appliance_rows(self):

        for widget in self.appliance_container.grid_slaves():

            if int(widget.grid_info().get("row", 0)) > 0:
                widget.destroy()

        old = self.appliance_vars
        self.appliance_vars = []

        for vars_list, _ in old:

            values = [
                var.get()
                for var in vars_list
            ]

            app = dict(zip(
                ["name", "total", "watt", "possible_hours"],
                values
            ))

            self.add_appliance_row(app)

   
    # ============================================================
    # MODEL OBSERVATION PAGE
    # ============================================================

    def build_model_page(self):

        page = self.pages["model"]

        # SCROLLABLE PAGE

        container = ttk.Frame(page)
        container.pack(fill="both", expand=True)

        self.model_page_canvas = tk.Canvas(
            container,
            bg=self.BG,
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            container,
            orient="vertical",
            command=self.model_page_canvas.yview
        )

        self.model_page_canvas.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(side="right", fill="y")

        self.model_page_canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.model_page_inner = ttk.Frame(
            self.model_page_canvas
        )

        self.model_page_window = (
            self.model_page_canvas.create_window(
                (0, 0),
                window=self.model_page_inner,
                anchor="nw"
            )
        )

        self.model_page_inner.bind(
            "<Configure>",
            lambda event: self.model_page_canvas.configure(
                scrollregion=self.model_page_canvas.bbox("all")
            )
        )

        self.model_page_canvas.bind(
            "<Configure>",
            lambda event: self.model_page_canvas.itemconfigure(
                self.model_page_window,
                width=event.width
            )
        )

        # MOUSE WHEEL

        self.model_page_canvas.bind(
            "<MouseWheel>",
            lambda event: self.model_page_canvas.yview_scroll(
                int(-event.delta / 120),
                "units"
            )
        )

        self.model_page_canvas.bind(
            "<Button-4>",
            lambda event: self.model_page_canvas.yview_scroll(
                -1, "units"
            )
        )

        self.model_page_canvas.bind(
            "<Button-5>",
            lambda event: self.model_page_canvas.yview_scroll(
                1, "units"
            )
        )

        p = self.model_page_inner

        # TRAINING OBSERVATIONS

        box = self.section(
            p,
            "MODEL TRAINING OBSERVATIONS"
        )

        ttk.Label(
            box,
            text=(
                "For each temperature, enter how many appliances "
                "were left ON and how many hours they remained ON. "
                "Energy wastage is calculated automatically."
            ),
            wraplength=850
        ).pack(anchor="w", pady=(0, 8))

        self.observation_container = ttk.Frame(box)

        self.observation_container.pack(
            fill="both",
            expand=True
        )

        self.observation_container.columnconfigure(
            0, weight=1
        )

        self.observation_container.columnconfigure(
            1, weight=1
        )

        # BUTTONS

        self.observation_controls = ttk.Frame(box)

        self.observation_controls.pack(
            fill="x",
            pady=8
        )

        ttk.Button(
            self.observation_controls,
            text="+ Add observation",
            command=self.add_observation
        ).pack(side="left", padx=3)

        ttk.Button(
            self.observation_controls,
            text="Update model",
            command=self.refresh
        ).pack(side="left", padx=3)

        # COEFFICIENTS

        coef = self.section(
            p,
            "QUADRATIC MODEL COEFFICIENTS"
        )

        self.coefficient_label = ttk.Label(
            coef,
            text="Not calculated",
            font=("Arial", 12, "bold")
        )

        self.coefficient_label.pack(anchor="w")

        # OBSERVATION VARIABLES

        self.observation_vars = []

        for obs in self.data["observations"]:
            self.add_observation_vars(obs)

        self.draw_observations()

    # ============================================================
    # MODEL OBSERVATION CONTROLS
    # ============================================================

    def add_observation_vars(self, observation=None):

        if observation is None:

            observation = {
                "temp": "",
                "left_on": [
                    [0, 0]
                    for _ in self.appliance_vars
                ]
            }

        pairs = observation.get("left_on", [])

        while len(pairs) < len(self.appliance_vars):
            pairs.append([0, 0])

        obs_vars = {
            "temp": tk.StringVar(
                value=str(observation.get("temp", ""))
            ),
            "pairs": []
        }

        for pair in pairs[:len(self.appliance_vars)]:

            obs_vars["pairs"].append([
                tk.StringVar(value=str(pair[0])),
                tk.StringVar(value=str(pair[1]))
            ])

        self.observation_vars.append(obs_vars)

    def add_observation(self):

        self.add_observation_vars()

        self.draw_observations()

    def remove_observation(self, index):

        if len(self.observation_vars) <= 3:

            messagebox.showwarning(
                "Observations",
                "At least three observations are required."
            )

            return

        del self.observation_vars[index]

        self.draw_observations()

    def rebuild_observation_inputs(self):

        count = len(self.appliance_vars)

        for obs in self.observation_vars:

            while len(obs["pairs"]) < count:

                obs["pairs"].append([
                    tk.StringVar(value="0"),
                    tk.StringVar(value="0")
                ])

            obs["pairs"] = obs["pairs"][:count]

        self.draw_observations()

    # ============================================================
    # DRAW OBSERVATIONS - TWO COLUMNS
    # ============================================================

    def draw_observations(self):

        for widget in self.observation_container.winfo_children():
            widget.destroy()

        app_names = [
            vars_list[0].get().strip() or "Appliance"
            for vars_list, _ in self.appliance_vars
        ]

        for i, obs in enumerate(self.observation_vars):

            row = i // 2
            column = i % 2

            group = ttk.LabelFrame(
                self.observation_container,
                text="Observation " + str(i + 1),
                padding=8
            )

            group.grid(
                row=row,
                column=column,
                sticky="nsew",
                padx=5,
                pady=5
            )

            # TEMPERATURE

            ttk.Label(
                group,
                text="Temperature (°C)"
            ).grid(
                row=0,
                column=0,
                sticky="w",
                padx=3,
                pady=3
            )

            ttk.Entry(
                group,
                textvariable=obs["temp"],
                width=10
            ).grid(
                row=0,
                column=1,
                padx=3,
                pady=3
            )

            ttk.Button(
                group,
                text="Remove",
                command=lambda index=i: self.remove_observation(index)
            ).grid(
                row=0,
                column=2,
                padx=5
            )

            # HEADINGS

            ttk.Label(
                group,
                text="Appliance",
                font=("Arial", 9, "bold")
            ).grid(
                row=1,
                column=0,
                sticky="w",
                padx=3
            )

            ttk.Label(
                group,
                text="Count ON",
                font=("Arial", 9, "bold")
            ).grid(
                row=1,
                column=1,
                padx=3
            )

            ttk.Label(
                group,
                text="Hours ON",
                font=("Arial", 9, "bold")
            ).grid(
                row=1,
                column=2,
                padx=3
            )

            # APPLIANCE INPUTS

            for j, name in enumerate(app_names):

                ttk.Label(
                    group,
                    text=name
                ).grid(
                    row=j + 2,
                    column=0,
                    sticky="w",
                    padx=3,
                    pady=2
                )

                ttk.Entry(
                    group,
                    textvariable=obs["pairs"][j][0],
                    width=10
                ).grid(
                    row=j + 2,
                    column=1,
                    padx=3,
                    pady=2
                )

                ttk.Entry(
                    group,
                    textvariable=obs["pairs"][j][1],
                    width=10
                ).grid(
                    row=j + 2,
                    column=2,
                    padx=3,
                    pady=2
                )

        self.observation_container.update_idletasks()

        self.model_page_canvas.configure(
            scrollregion=self.model_page_canvas.bbox("all")
        )


    # ============================================================
    # DAILY AUDIT PAGE
    # ============================================================

    def build_audit_page(self):

        p = self.pages["audit"]

        box = self.section(
            p,
            "DAILY AUDIT TEMPERATURES"
        )

        ttk.Label(
            box,
            text=(
                "Enter the temperature recorded on each audit day. "
                "Leave unused days blank."
            )
        ).pack(anchor="w", pady=5)

        self.day_container = ttk.Frame(box)
        self.day_container.pack(fill="x")

        for i in range(MAX_AUDIT_DAYS):

            var = tk.StringVar()

            self.day_vars.append(var)

            cell = ttk.Frame(self.day_container)

            cell.grid(
                row=i // 2,
                column=i % 2,
                padx=6,
                pady=4,
                sticky="ew"
            )

            ttk.Label(
                cell,
                text="Day " + str(i + 1),
                width=8
            ).pack(side="left")

            ttk.Entry(
                cell,
                textvariable=var,
                width=12
            ).pack(side="left")

        self.day_container.columnconfigure(0, weight=1)
        self.day_container.columnconfigure(1, weight=1)

        ttk.Button(
            box,
            text="SAVE AND UPDATE MODEL",
            command=self.refresh
        ).pack(anchor="w", pady=10)

   
   
    # ============================================================
    # FINANCE PAGE - TWO COLUMNS + SCROLLING
    # ============================================================

    def build_finance_page(self):

        page = self.pages["finance"]

        # SCROLLABLE CONTAINER

        container = ttk.Frame(page)
        container.pack(fill="both", expand=True)

        self.finance_canvas = tk.Canvas(
            container,
            bg=self.BG,
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            container,
            orient="vertical",
            command=self.finance_canvas.yview
        )

        self.finance_canvas.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(side="right", fill="y")

        self.finance_canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.finance_inner = ttk.Frame(
            self.finance_canvas
        )

        self.finance_window = (
            self.finance_canvas.create_window(
                (0, 0),
                window=self.finance_inner,
                anchor="nw"
            )
        )

        # AUTOMATIC SCROLL REGION

        self.finance_inner.bind(
            "<Configure>",
            lambda event: self.finance_canvas.configure(
                scrollregion=self.finance_canvas.bbox("all")
            )
        )

        self.finance_canvas.bind(
            "<Configure>",
            lambda event: self.finance_canvas.itemconfigure(
                self.finance_window,
                width=event.width
            )
        )

        # MOUSE WHEEL

        self.finance_canvas.bind(
            "<MouseWheel>",
            lambda event: self.finance_canvas.yview_scroll(
                int(-event.delta / 120),
                "units"
            )
        )

        self.finance_canvas.bind(
            "<Button-4>",
            lambda event: self.finance_canvas.yview_scroll(
                -1, "units"
            )
        )

        self.finance_canvas.bind(
            "<Button-5>",
            lambda event: self.finance_canvas.yview_scroll(
                1, "units"
            )
        )

        p = self.finance_inner

        # FINANCIAL OVERVIEW

        box = self.section(
            p,
            "FINANCIAL OVERVIEW"
        )

        self.financial_labels = {}

        items = [
            ("audit_days", "Completed audit days"),
            ("average_energy", "Average daily energy loss"),
            ("average_cost", "Average daily electricity loss"),
            ("average_savings", "Average daily possible savings"),
            ("audit_energy", "Total audit-period energy loss"),
            ("audit_cost", "Total audit-period electricity loss"),
            ("audit_savings", "Total audit-period possible savings"),
            ("monthly_energy", "Estimated monthly energy loss"),
            ("monthly_cost", "Estimated monthly electricity loss"),
            ("monthly_savings", "Estimated monthly possible savings"),
            ("judge_energy", "Judge temperature daily energy"),
            ("judge_cost", "Judge temperature daily cost"),
            ("judge_monthly", "Judge temperature monthly cost")
        ]

        # TWO-COLUMN LAYOUT

        overview = ttk.Frame(box)
        overview.pack(fill="both", expand=True)

        overview.columnconfigure(0, weight=1)
        overview.columnconfigure(1, weight=1)

        for i, (key, label) in enumerate(items):

            row = i // 2
            column = i % 2

            cell = ttk.Frame(
                overview,
                padding=8,
                relief="groove"
            )

            cell.grid(
                row=row,
                column=column,
                sticky="nsew",
                padx=5,
                pady=5
            )

            cell.columnconfigure(0, weight=1)

            ttk.Label(
                cell,
                text=label,
                font=("Arial", 9, "bold"),
                wraplength=300
            ).grid(
                row=0,
                column=0,
                sticky="w"
            )

            value = ttk.Label(
                cell,
                text="--",
                font=("Arial", 11)
            )

            value.grid(
                row=1,
                column=0,
                sticky="e",
                pady=(5, 0)
            )

            self.financial_labels[key] = value

        # REFRESH BUTTON

        ttk.Button(
            box,
            text="Refresh Financial Overview",
            command=self.refresh
        ).pack(anchor="w", pady=10)

        self.finance_inner.update_idletasks()

        self.finance_canvas.configure(
            scrollregion=self.finance_canvas.bbox("all")
        )



    # ============================================================
    # REPORT PAGE
    # ============================================================

    def build_report_page(self):

        p = self.pages["report"]

        box = self.section(
            p,
            "DAILY ELECTRICITY AUDIT REPORT"
        )

        columns = (
            "day",
            "temp",
            "energy",
            "cost",
            "savings"
        )

        self.tree = ttk.Treeview(
            box,
            columns=columns,
            show="headings",
            height=18
        )

        headings = {
            "day": "Day",
            "temp": "Temperature °C",
            "energy": "Energy (kWh)",
            "cost": "Cost (₹)",
            "savings": "Possible savings (₹)"
        }

        for col in columns:

            self.tree.heading(
                col,
                text=headings[col]
            )

            self.tree.column(
                col,
                width=135,
                anchor="center"
            )

        self.tree.pack(
            fill="both",
            expand=True
        )

        ttk.Button(
            box,
            text="Refresh Report",
            command=self.refresh
        ).pack(anchor="w", pady=8)

       # ============================================================
    # GRAPH PAGE
    # ============================================================

    def build_graph_page(self):

        p = self.pages["graph"]

        box = ttk.LabelFrame(
            p,
            text="SCHOOL-WIDE ELECTRICITY WASTAGE GRAPH",
            padding=10
        )

        box.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=7
        )

        ttk.Label(
            box,
            text=(
                "Actual observations: solid line. "
                "Predicted wastage: dashed line. "
                "Use the toolbar to zoom, pan and reset the view."
            ),
            wraplength=850
        ).pack(anchor="w", pady=5)

        self.graph_container = ttk.Frame(box)

        self.graph_container.pack(
            fill="both",
            expand=True
        )

        self.graph_canvas = None
        self.graph_toolbar = None
        self.graph_figure = None
        self.graph_axes = None

        ttk.Button(
            box,
            text="Refresh Graph",
            command=self.draw_graph
        ).pack(anchor="w", pady=8)

    # ============================================================
    # LOAD WIDGET VALUES
    # ============================================================

    def load_to_widgets(self):

        for key, var in self.fields.items():

            var.set(str(self.data[key]))

        for i, var in enumerate(self.day_vars):

            if i < len(self.data["daily_temperatures"]):

                value = self.data["daily_temperatures"][i]

                var.set("" if value is None else str(value))

            else:
                var.set("")

        self.appliance_vars = []

        for widget in self.appliance_container.grid_slaves():

            if int(widget.grid_info().get("row", 0)) > 0:
                widget.destroy()

        for app in self.data["appliances"]:
            self.add_appliance_row(app)

        self.observation_vars = []

        for obs in self.data["observations"]:
            self.add_observation_vars(obs)

        self.draw_observations()

    # ============================================================
    # READ AND VALIDATE INPUTS
    # ============================================================

    def read_inputs(self):

        data = {}

        # School settings.
        data["school_name"] = self.fields["school_name"].get().strip()

        if not data["school_name"]:
            raise ValueError("School name cannot be empty.")

        try:

            data["total_classrooms"] = int(
                self.fields["total_classrooms"].get()
            )

            data["electricity_rate"] = float(
                self.fields["electricity_rate"].get()
            )

            data["working_days"] = int(
                self.fields["working_days"].get()
            )

            data["audit_days"] = int(
                self.fields["audit_days"].get()
            )

            data["judge_temp"] = float(
                self.fields["judge_temp"].get()
            )

            data["saving_percentage"] = float(
                self.fields["saving_percentage"].get()
            )

        except Exception:
            raise ValueError("Check the school settings values.")

        if data["total_classrooms"] <= 0:
            raise ValueError("Classrooms must be greater than zero.")

        if data["working_days"] <= 0:
            raise ValueError("Working days must be greater than zero.")

        if not 1 <= data["audit_days"] <= MAX_AUDIT_DAYS:
            raise ValueError("Audit days must be between 1 and 31.")

        if data["audit_days"] > data["working_days"]:
            raise ValueError("Audit days cannot exceed working days.")

        if data["electricity_rate"] < 0:
            raise ValueError("Electricity rate cannot be negative.")

        if not 0 <= data["saving_percentage"] <= 100:
            raise ValueError("Savings percentage must be between 0 and 100.")

        if not 0 <= data["judge_temp"] <= 60:
            raise ValueError("Judge temperature must be between 0 and 60.")

        # Appliance specifications.
        appliances = []

        for i, (vars_list, _) in enumerate(self.appliance_vars):

            name = vars_list[0].get().strip()

            if not name:
                raise ValueError(
                    "Enter a name for appliance " + str(i + 1)
                )

            try:

                total = int(vars_list[1].get())
                watt = float(vars_list[2].get())
                hours = float(vars_list[3].get())

            except Exception:
                raise ValueError(
                    "Invalid appliance specifications for " + name
                )

            if total < 0 or watt < 0 or hours < 0:
                raise ValueError(
                    "Appliance quantities, wattage and hours cannot be negative."
                )

            appliances.append({
                "name": name,
                "total": total,
                "watt": watt,
                "possible_hours": hours
            })

        if not appliances:
            raise ValueError("At least one appliance is required.")

        data["appliances"] = appliances

        # Daily audit temperatures.
        daily_temperatures = []

        for i in range(data["audit_days"]):

            value = self.day_vars[i].get().strip()

            if not value:
                daily_temperatures.append(None)
                continue

            try:
                temp = float(value)
            except Exception:
                raise ValueError(
                    "Invalid temperature on audit day " + str(i + 1)
                )

            if not math.isfinite(temp) or not 0 <= temp <= 60:
                raise ValueError(
                    "Audit temperatures must be between 0 and 60."
                )

            daily_temperatures.append(temp)

        data["daily_temperatures"] = daily_temperatures

        # Model observations.
        observations = []

        for i, obs in enumerate(self.observation_vars):

            try:
                temp = float(obs["temp"].get())
            except Exception:
                raise ValueError(
                    "Invalid temperature in observation " + str(i + 1)
                )

            if not math.isfinite(temp) or not 0 <= temp <= 60:
                raise ValueError(
                    "Observation temperatures must be between 0 and 60."
                )

            pairs = []

            for j, pair in enumerate(obs["pairs"]):

                try:
                    quantity = float(pair[0].get())
                    hours = float(pair[1].get())
                except Exception:
                    raise ValueError(
                        "Invalid appliance values in observation "
                        + str(i + 1)
                    )

                if (
                    not math.isfinite(quantity)
                    or not math.isfinite(hours)
                    or quantity < 0
                    or hours < 0
                ):
                    raise ValueError(
                        "Appliance counts and hours must be valid non-negative numbers."
                    )

                app = appliances[j]

                if quantity > app["total"]:
                    raise ValueError(
                        app["name"]
                        + " count left ON cannot exceed installed quantity "
                        + "in observation "
                        + str(i + 1)
                    )

                if hours > app["possible_hours"]:
                    raise ValueError(
                        app["name"]
                        + " hours left ON cannot exceed its possible hours "
                        + "in observation "
                        + str(i + 1)
                    )

                if quantity != int(quantity):
                    raise ValueError(
                        "Appliance counts must be whole numbers."
                    )

                pairs.append([int(quantity), hours])

            observations.append({
                "temp": temp,
                "left_on": pairs
            })

        if len(observations) < 3:
            raise ValueError("At least three observations are required.")

        if len(set(obs["temp"] for obs in observations)) < 3:
            raise ValueError(
                "At least three different observation temperatures are required."
            )

        data["observations"] = observations

        return data

    # ============================================================
    # REFRESH MODEL
    # ============================================================

    def refresh(self, show_message=True):

        try:

            new_data = self.read_inputs()

            new_model = ElectricityModel(new_data)

            self.data = new_data
            self.model = new_model

            save_data(self.data)

            self.update_finance()
            self.update_report()
            self.update_coefficients()
            self.draw_graph()

            if show_message:

                messagebox.showinfo(
                    "Updated",
                    "All values saved successfully.\n"
                    "The electricity model has been updated."
                )

        except Exception as error:

            messagebox.showerror(
                "Input or Model Error",
                str(error)
            )

    # ============================================================
    # COEFFICIENT DISPLAY
    # ============================================================

    def update_coefficients(self):

        if self.model is None:
            return

        m = self.model

        self.coefficient_label.config(
            text=(
                f"a = {m.a:.6f}     "
                f"b = {m.b:.6f}     "
                f"c = {m.c:.6f}\n"
                f"Center temperature = {m.center:.2f} °C\n"
                f"Saturation begins at = {m.cap_temp:.2f} °C\n"
                f"Saturation trigger = {m.saturation_trigger:.2f} kWh/classroom\n"
                f"Maximum energy = {m.maximum_classroom_energy:.2f} kWh/classroom"
            )
        )

    # ============================================================
    # FINANCIAL CALCULATIONS
    # ============================================================

    def update_finance(self):

        if self.model is None:
            return

        valid_temps = [
            temp for temp in self.data["daily_temperatures"]
            if temp is not None
        ]

        rows = []

        for temp in valid_temps:

            energy = self.model.school_energy(temp)
            cost = self.model.cost(energy)
            savings = self.model.savings(cost)

            rows.append((temp, energy, cost, savings))

        count = len(rows)

        if count:

            total_energy = sum(row[1] for row in rows)
            total_cost = sum(row[2] for row in rows)
            total_savings = sum(row[3] for row in rows)

            average_energy = total_energy / count
            average_cost = total_cost / count
            average_savings = total_savings / count

            monthly_energy = (
                average_energy * self.data["working_days"]
            )

            monthly_cost = (
                average_cost * self.data["working_days"]
            )

            monthly_savings = (
                average_savings * self.data["working_days"]
            )

        else:

            total_energy = 0
            total_cost = 0
            total_savings = 0

            average_energy = 0
            average_cost = 0
            average_savings = 0

            monthly_energy = 0
            monthly_cost = 0
            monthly_savings = 0

        judge_temp = self.data["judge_temp"]

        judge_energy = self.model.school_energy(judge_temp)
        judge_cost = self.model.cost(judge_energy)

        judge_monthly = (
            judge_cost * self.data["working_days"]
        )

        values = {
            "audit_days": str(count),

            "average_energy": f"{average_energy:.2f} kWh",
            "average_cost": f"₹{average_cost:.2f}",
            "average_savings": f"₹{average_savings:.2f}",

            "audit_energy": f"{total_energy:.2f} kWh",
            "audit_cost": f"₹{total_cost:.2f}",
            "audit_savings": f"₹{total_savings:.2f}",

            "monthly_energy": f"{monthly_energy:.2f} kWh",
            "monthly_cost": f"₹{monthly_cost:.2f}",
            "monthly_savings": f"₹{monthly_savings:.2f}",

            "judge_energy": f"{judge_energy:.2f} kWh",
            "judge_cost": f"₹{judge_cost:.2f}",
            "judge_monthly": f"₹{judge_monthly:.2f}"
        }

        for key, value in values.items():

            self.financial_labels[key].config(
                text=value
            )

    # ============================================================
    # REPORT TABLE
    # ============================================================

    def update_report(self):

        if self.model is None:
            return

        for item in self.tree.get_children():
            self.tree.delete(item)

        for i, temp in enumerate(
            self.data["daily_temperatures"]
        ):

            if temp is None:
                continue

            energy = self.model.school_energy(temp)
            cost = self.model.cost(energy)
            savings = self.model.savings(cost)

            self.tree.insert(
                "",
                "end",
                values=(
                    i + 1,
                    f"{temp:.1f}",
                    f"{energy:.2f}",
                    f"₹{cost:.2f}",
                    f"₹{savings:.2f}"
                )
            )

   
       # ============================================================
    # GRAPH
    # ============================================================

    def draw_graph(self):

        if self.model is None:
            return

        model = self.model

        # GET ENTERED TEMPERATURES

        all_temps = list(model.x)

        all_temps.extend([
            temp
            for temp in self.data["daily_temperatures"]
            if temp is not None
        ])

        all_temps.append(self.data["judge_temp"])

        minimum = min(all_temps)
        maximum = max(all_temps)

        if maximum <= minimum:
            minimum -= 2
            maximum += 2

        # PREDICTED CURVE

        graph_x = [
            minimum + i * (maximum - minimum) / 399
            for i in range(400)
        ]

        graph_y = [
            model.school_energy(temp)
            for temp in graph_x
        ]

        # ACTUAL OBSERVATIONS

        actual_y = [
            value * self.data["total_classrooms"]
            for value in model.y
        ]

        # DAILY AUDIT VALUES

        audit_temps = [
            temp
            for temp in self.data["daily_temperatures"]
            if temp is not None
        ]

        audit_energy = [
            model.school_energy(temp)
            for temp in audit_temps
        ]

        # REMOVE OLD GRAPH AND TOOLBAR

        if self.graph_toolbar is not None:
            self.graph_toolbar.destroy()
            self.graph_toolbar = None

        if self.graph_canvas is not None:
            self.graph_canvas.get_tk_widget().destroy()
            self.graph_canvas = None

        # CREATE FIGURE

        fig = Figure(
            figsize=(8, 5),
            dpi=100,
            facecolor="#111111"
        )

        ax = fig.add_subplot(111)
        ax.set_facecolor("#111111")

        self.graph_figure = fig
        self.graph_axes = ax

        # PREDICTED CURVE - GOLD

        ax.plot(
            graph_x,
            graph_y,
            color="#FFD700",
            linewidth=2.5,
            linestyle="--",
            label="Predicted wastage curve",
            zorder=2
        )

        # ACTUAL OBSERVATIONS - BLUE

        ax.plot(
            model.x,
            actual_y,
            color="#00BFFF",
            marker="o",
            markersize=6,
            markerfacecolor="#00BFFF",
            markeredgecolor="white",
            linewidth=2,
            linestyle="-",
            label="Actual observations",
            zorder=4
        )

        # DAILY AUDIT - GREEN

        if audit_temps:
            ax.scatter(
                audit_temps,
                audit_energy,
                color="#32CD32",
                marker="s",
                edgecolors="white",
                linewidths=0.7,
                s=55,
                label="Daily audit values",
                zorder=5
            )

        # JUDGE TEMPERATURE - RED

        judge_temp = self.data["judge_temp"]

        ax.axvline(
            judge_temp,
            color="#FF5555",
            linestyle=":",
            linewidth=2,
            label="Judge temperature",
            zorder=3
        )

        # SATURATION START - PURPLE

        if minimum <= model.cap_temp <= maximum:
            ax.axvline(
                model.cap_temp,
                color="#C77DFF",
                linestyle="-.",
                linewidth=2,
                label="88% saturation start",
                zorder=3
            )

        # TITLES AND LABELS

        ax.set_title(
            "School Electricity Wastage Prediction",
            color="white",
            fontsize=13,
            pad=12
        )

        ax.set_xlabel(
            "Temperature (°C)",
            color="white"
        )

        ax.set_ylabel(
            "School-wide energy loss (kWh)",
            color="white"
        )

        ax.tick_params(colors="white")

        for spine in ax.spines.values():
            spine.set_color("#777777")

        # AXIS LIMITS

        ax.set_xlim(minimum, maximum)

        all_energy = graph_y + actual_y + audit_energy

        highest_energy = max(all_energy) if all_energy else 1

        ax.set_ylim(
            0,
            max(5, highest_energy * 1.08)
        )

        # GRID

        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_major_locator(MultipleLocator(5))

        ax.grid(
            True,
            color="#555555",
            linewidth=0.5,
            alpha=0.4
        )

        # LEGEND

        legend = ax.legend(
            facecolor="#222222",
            edgecolor="#666666",
            fontsize=8
        )

        for item in legend.get_texts():
            item.set_color("white")

        fig.tight_layout()

        # EMBED GRAPH

        self.graph_canvas = FigureCanvasTkAgg(
            fig,
            master=self.graph_container
        )

        self.graph_canvas.draw()

        self.graph_canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        # NAVIGATION TOOLBAR

        self.graph_toolbar = NavigationToolbar2Tk(
            self.graph_canvas,
            self.graph_container
        )

        self.graph_toolbar.update()

        self.graph_toolbar.pack(
            side="bottom",
            fill="x"
        )
    # ============================================================
    # RESTORE DEFAULTS
    # ============================================================

    def restore_defaults(self):

        answer = messagebox.askyesno(
            "Restore defaults",
            "This will replace your current entries with the default values. Continue?"
        )

        if not answer:
            return

        self.data = copy_defaults()

        self.load_to_widgets()

        self.refresh(show_message=False)

        messagebox.showinfo(
            "Restored",
            "Default values restored."
        )

  
if __name__ == "__main__":

    root = tk.Tk()

    print("CLASS:", ElectricityApp)
    print("CONSTRUCTOR:", ElectricityApp.__init__)
    print("CLASS DICTIONARY:", ElectricityApp.__dict__.keys())

    app = ElectricityApp(root)

    root.mainloop()