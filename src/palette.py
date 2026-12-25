"""One palette for the canvas, the charts and the CSS."""
INK = "#05141b"
INK2 = "#0a2630"
TEXT = "#e8f1f2"
MUTED = "#93acb0"
LINE = "rgba(232,241,242,.14)"
MINT = "#6be3a1"
CORAL = "#ff6b6b"
AMBER = "#ffc857"

# slices (data order: surgery, VR, streaming, IoT, V2X)
SLICE_COLORS = ["#ff6b6b", "#b79cff", "#5bc8ff", "#6be3a1", "#ffc857"]
# lane order on the canvas, most critical first
LANE_ORDER = [0, 4, 1, 3, 2]

# allocators: canonical name -> (short label, colour, one-line description)
ALLOCATORS = {
    "Equal split": ("Equal", "#8aa4a8", "Every slice gets 10 of the 50 units, always."),
    "Best static split": ("Best static", "#c9b38a", "One fixed split chosen to minimise the average penalty. It never reacts."),
    "Strict priority": ("Priority", "#d98f6b", "Critical slices first, sized on last second's load plus headroom. Streaming gets what is left."),
    "Analytic M/G/1 + DP": ("Analytic", "#c4a3b8", "Textbook queueing formula on last second's load, then the exact optimiser."),
    "Learned latency, last load": ("Learned", "#7fb7a0", "Learned latency predictor and the exact optimiser, fed last second's load."),
    "AI allocator": ("AI", "#2ee6c8", "Forecasts the next second, predicts latency for every share, and solves for the best split."),
    "Oracle": ("Oracle", "#ffffff", "Sees what each split would really do in the coming second. The ceiling nobody can reach."),
}
CANVAS_ORDER = list(ALLOCATORS)
